"""Constrói a maqueta 3D da Fortaleza de Valença (estado atual) em Blender e exporta-a para
public/maquetas/valenca/valenca.glb (glTF binário com Draco).

Corre com o módulo bpy (Blender 5.2) instalado em Python 3.13:
    pip install bpy==5.2.3 numpy scipy shapely pillow
    python pipeline/maquetas/valenca/construir.py              # GLB publicado e saida/valenca-bruto.glb
    python pipeline/maquetas/valenca/construir.py --rascunho   # só o bruto, com texturas pequenas e malha mais larga
    python pipeline/maquetas/valenca/construir.py --sem-arvores --rascunho

Dados (dados/, ver LEIAME.md): lidar.npz (MDT e MDS de 50 cm da nuvem de 2025 da DGT), escarpas.json e
escarpas_novas.json, caminho_coberto.json, canhoneiras.json, guaritas.json, chao.json, solo.jpg, envolvente.json,
arvores.json, fontes.json (OSM) e casas.json; e src/data/maquetas/valenca.json, com a leitura das fontes.

A 0.8 está arrumada em módulos (pecas/, modelo de Almeida): cada peça diz ao terreno onde nivelar, que classe de chão
leva e onde há túneis, e faz a sua malha.
Coordenadas da cena: x para este, y para norte, z para cima, em metros (1:1). O glTF converte para y para
cima (-z é o norte no visor).
"""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import bpy  # noqa: I001 (o bpy tem de vir antes do bmesh)
import bmesh
import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # pipeline/, para o kit comum
from kit.geometria import unit, area, densificar, dentro, simplificar, _ang, _arred  # noqa: E402
from kit.fotos import fontes_fotos  # noqa: E402
from kit.materiais import MATS  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))  # para as peças (pecas/)
from pecas import base as pb  # noqa: E402

RASCUNHO = "--rascunho" in sys.argv
T0 = time.time()


def passo(nome):
    print(f"[{time.time() - T0:5.0f} s] {nome}…", flush=True)


AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]
F = json.loads((AQUI / "dados" / "fontes.json").read_text())
CFG = json.loads((RAIZ / "src" / "data" / "maquetas" / "valenca.json").read_text())
SAIDA = RAIZ / "public" / "maquetas" / "valenca"

LAT0, LON0 = CFG["origem"]["lat"], CFG["origem"]["lon"]
KX = 111320 * math.cos(math.radians(LAT0))
KY = 110574
CENTRO = np.array([-40.0, 10.0])  # centro da grelha do LiDAR (igual ao lidar.py e ao tracar.py)
ZREF = 0.0  # as cotas da cena são as altitudes (m)
rng = np.random.default_rng(1641)


# ---------------------------------------------------------------- geografia

def P(x, y):
    """Metros a partir da origem -> coordenadas da cena."""
    return np.array([x, y], dtype=float) - CENTRO


def ll(c):
    return np.array([(c[0] - LON0) * KX, (c[1] - LAT0) * KY]) - CENTRO


def geom(f):
    g = f["geometria"]
    if g["type"] == "Polygon":
        return np.array([ll(c) for c in g["coordinates"][0][:-1]])
    if g["type"] == "LineString":
        return np.array([ll(c) for c in g["coordinates"]])
    if g["type"] == "Point":
        return ll(g["coordinates"])
    return None


LID = np.load(AQUI / "dados" / "lidar.npz")
LPASSO = float(LID["passo"])
MDT = LID["mdt"] / 100.0 + float(LID["base"]) - ZREF
MDS = LID["mds"] / 100.0 + float(LID["base"]) - ZREF
CLS = LID["classe"]
VEG = (CLS >= 3) & (CLS <= 5)
LXS = np.linspace(-float(LID["meiox"]), float(LID["meiox"]), MDT.shape[1])
LYS = np.linspace(-float(LID["meioy"]), float(LID["meioy"]), MDT.shape[0])


def amostra(G, x, y):
    """Interpolação bilinear numa grelha do LiDAR."""
    c = (np.asarray(x, float) - LXS[0]) / LPASSO
    r = (np.asarray(y, float) - LYS[0]) / LPASSO
    c0 = np.clip(np.floor(c).astype(int), 0, G.shape[1] - 2)
    r0 = np.clip(np.floor(r).astype(int), 0, G.shape[0] - 2)
    fc, fr = np.clip(c - c0, 0, 1), np.clip(r - r0, 0, 1)
    return (G[r0, c0] * (1 - fc) * (1 - fr) + G[r0, c0 + 1] * fc * (1 - fr)
            + G[r0 + 1, c0] * (1 - fc) * fr + G[r0 + 1, c0 + 1] * fc * fr)


def cota(x, y):
    """Terreno: MDT LiDAR de 50 cm (solo sem edifícios nem vegetação)."""
    return amostra(MDT, x, y)


def celulas(poly=None, centro=None, raio=None, sem_veg=True, G=None):
    G = MDS if G is None else G
    if poly is not None:
        x0, y0 = poly.min(0) - 1
        x1, y1 = poly.max(0) + 1
    else:
        x0, y0 = np.asarray(centro) - raio - 1
        x1, y1 = np.asarray(centro) + raio + 1
    c0, c1 = np.searchsorted(LXS, [x0, x1])
    r0, r1 = np.searchsorted(LYS, [y0, y1])
    X, Y = np.meshgrid(LXS[c0:c1], LYS[r0:r1])
    ok = dentro(X, Y, poly) if poly is not None else np.hypot(X - centro[0], Y - centro[1]) <= raio
    if sem_veg:
        ok &= ~VEG[r0:r1, c0:c1]
    return G[r0:r1, c0:c1][ok]


def medir(poly=None, centro=None, raio=None, q=95, sem_veg=True):
    v = celulas(poly, centro, raio, sem_veg)
    return float(np.percentile(v, q)) if len(v) >= 3 else float("nan")


def distancia(px, py, linha, fechada=False):
    px, py = np.asarray(px, float), np.asarray(py, float)
    pts = np.vstack([linha, linha[:1]]) if fechada else linha
    best = np.full(px.shape, np.inf)
    qx, qy = np.zeros(px.shape), np.zeros(px.shape)
    for a, b in zip(pts[:-1], pts[1:]):
        d = b - a
        t = np.clip(((px - a[0]) * d[0] + (py - a[1]) * d[1]) / max(d @ d, 1e-9), 0, 1)
        cx, cy = a[0] + t * d[0], a[1] + t * d[1]
        dd = np.hypot(px - cx, py - cy)
        m = dd < best
        best[m], qx[m], qy[m] = dd[m], cx[m], cy[m]
    return best, qx, qy


def desvio(linha, d, fechada=False):
    """Polilinha paralela à distância d (positivo = à esquerda), com esquinas em mitra."""
    n = len(linha)
    out = []
    for i in range(n):
        if fechada or 0 < i < n - 1:
            t1 = unit(linha[i] - linha[i - 1])
            t2 = unit(linha[(i + 1) % n] - linha[i])
        elif i == 0:
            t1 = t2 = unit(linha[1] - linha[0])
        else:
            t1 = t2 = unit(linha[-1] - linha[-2])
        n1 = np.array([-t1[1], t1[0]])
        nm = unit(np.array([-(t1 + t2)[1], (t1 + t2)[0]]))
        if np.linalg.norm(nm) < 1e-6:
            nm = n1
        esc = 1.0 / max(0.5, float(nm @ n1))
        out.append(linha[i] + nm * (d[i] if np.ndim(d) else d) * esc)
    return np.array(out)


ZTER = [None]
GUARITAS, EVITAR, PONTOS_PORTA, MEDIDAS = [], [], {}, {}


def cota_t(x, y):
    """Terreno da maqueta, depois das edições das peças."""
    return amostra(ZTER[0], x, y)


# ---------------------------------------------------------------- malhas


def uv_mundo(ob, escala):
    """UV em metros do mundo: faces horizontais em planta, verticais ao longo da face (as fiadas não
    esticam nos panos oblíquos)."""
    me = ob.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    n_l = len(me.loops)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    vi = np.empty(n_l, int)
    me.loops.foreach_get("vertex_index", vi)
    nrm = np.empty(len(me.polygons) * 3)
    me.polygons.foreach_get("normal", nrm)
    nrm = nrm.reshape(-1, 3)
    ls = np.empty(len(me.polygons), int)
    me.polygons.foreach_get("loop_start", ls)
    lt = np.empty(len(me.polygons), int)
    me.polygons.foreach_get("loop_total", lt)
    pol = np.repeat(np.arange(len(me.polygons)), lt)
    n = nrm[pol]
    p = co[vi]
    hz = np.abs(n[:, 2]) > 0.7
    h = np.maximum(np.hypot(n[:, 0], n[:, 1]), 1e-6)
    u = np.where(hz, p[:, 0], (p[:, 0] * -n[:, 1] + p[:, 1] * n[:, 0]) / h)
    v = np.where(hz, p[:, 1], p[:, 2])
    me.uv_layers.active.data.foreach_set("uv", (np.stack([u, v], 1) / escala).ravel().astype(np.float32))


class Malha:
    """Acumula vértices e faces (com material por face) para um objeto."""

    def __init__(self):
        self.v, self.f, self.m = [], [], []
        self.fixas = {}   # face -> normal certa (panos com vãos e tampos: o recálculo das normais do Blender virava algumas)
        self.cor = {}     # face -> cor linear por vértice (0-1), multiplicada pela textura (pecas/pedra.py)
        self.uv = {}      # face -> UV em metros por vértice (panos corridos e peças redondas); as outras usam uv_mundo

    def face(self, pts, mat=0, uv=None):
        if uv is not None:
            self.uv[len(self.f)] = uv
        b = len(self.v)
        self.v.extend([tuple(map(float, p)) for p in pts])
        self.f.append(list(range(b, b + len(pts))))
        self.m.append(mat)

    def prisma(self, base, z0, z1, mat=0, topo=True, fundo=False, mat_topo=None):
        n = len(base)
        for i in range(n):
            a, b = base[i], base[(i + 1) % n]
            za0 = z0[i] if np.ndim(z0) else z0
            zb0 = z0[(i + 1) % n] if np.ndim(z0) else z0
            za1 = z1[i] if np.ndim(z1) else z1
            zb1 = z1[(i + 1) % n] if np.ndim(z1) else z1
            self.face([(a[0], a[1], za0), (b[0], b[1], zb0), (b[0], b[1], zb1), (a[0], a[1], za1)], mat)
        if topo:
            self.face([(p[0], p[1], z1[i] if np.ndim(z1) else z1) for i, p in enumerate(base)], mat if mat_topo is None else mat_topo)
        if fundo:
            self.face([(p[0], p[1], z0[i] if np.ndim(z0) else z0) for i, p in reversed(list(enumerate(base)))], mat)

    def caixa(self, c, u, largura, prof, z0, z1, mat=0, fundo=False):
        """Caixa centrada em c, com eixo u (unitário) no plano, largura ao longo de u."""
        u = unit(np.asarray(u, float))
        w = np.array([-u[1], u[0]])
        c = np.asarray(c, float)
        hl, hp = largura / 2, prof / 2
        q = [c - u * hl - w * hp, c + u * hl - w * hp, c + u * hl + w * hp, c - u * hl + w * hp]
        self.prisma(q, z0, z1, mat, topo=True, fundo=fundo)

    def cilindro(self, c, r, z0, z1, mat=0, k=12, topo=True, r1=None):
        """Cilindro (ou tronco de cone, com r1) vertical."""
        r1 = r if r1 is None else r1
        a = np.linspace(0, 2 * math.pi, k, endpoint=False)
        b0 = [(c[0] + r * math.cos(t), c[1] + r * math.sin(t), z0) for t in a]
        b1 = [(c[0] + r1 * math.cos(t), c[1] + r1 * math.sin(t), z1) for t in a]
        w = 2 * math.pi * max(r, r1) / k
        for i in range(k):
            j = (i + 1) % k
            self.face([b0[i], b0[j], b1[j], b1[i]], mat, uv=[(i * w, z0), ((i + 1) * w, z0), ((i + 1) * w, z1), (i * w, z1)])
        if topo and r1 > 0.01:
            self.face(b1, mat)

    def esfera(self, c, r, mat=0, k=10, achata=1.0):
        """Bola (pináculos e remates) por anéis."""
        anel = []
        for i in range(1, k // 2):
            fi = math.pi * i / (k // 2)
            anel.append([(c[0] + r * math.sin(fi) * math.cos(t), c[1] + r * math.sin(fi) * math.sin(t), c[2] + r * achata * math.cos(fi))
                         for t in np.linspace(0, 2 * math.pi, k, endpoint=False)])
        topo, fundo = (c[0], c[1], c[2] + r * achata), (c[0], c[1], c[2] - r * achata)
        for j in range(k):
            jj = (j + 1) % k
            self.face([anel[0][j], anel[0][jj], topo][::-1], mat)
            self.face([anel[-1][jj], anel[-1][j], fundo][::-1], mat)
            for a, b in zip(anel[:-1], anel[1:]):
                self.face([a[j], b[j], b[jj], a[jj]][::-1], mat)

    def objeto(self, nome, elemento, mats, pai=None, uv=3.0, liso=False):
        me = bpy.data.meshes.new(nome)
        me.from_pydata(self.v, [], self.f)
        me.update()
        for m in mats:
            me.materials.append(MATS[m])
        me.polygons.foreach_set("material_index", self.m)
        if self.uv:       # UV dada em metros: fica na camada "Corrida" (NaN onde não há), que o acabamento lê e tira
            cor = me.uv_layers.new(name="Corrida")
            q = np.full((len(me.loops), 2), np.nan, np.float32)
            k = 0
            for i, f in enumerate(self.f):
                if i in self.uv:
                    q[k:k + len(f)] = self.uv[i]
                k += len(f)
            cor.data.foreach_set("uv", q.ravel())
        if self.cor:
            ca = me.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
            q = np.ones((len(me.loops), 4), np.float32)
            k = 0
            for i, f in enumerate(self.f):
                if i in self.cor:
                    q[k:k + len(f), :3] = self.cor[i]
                k += len(f)
            ca.data.foreach_set("color", q.ravel())
        bm = bmesh.new()
        bm.from_mesh(me)
        cam = bm.faces.layers.float_vector.new("fixa")
        bm.faces.ensure_lookup_table()
        for i, n_ in self.fixas.items():
            bm.faces[i][cam] = n_
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.002)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        for f_ in bm.faces:
            if (f_[cam].length_squared > 0.5 and f_.normal.dot(f_[cam]) < 0) or (nome == "Escarpas" and f_.normal.z < -0.7 and mats[f_.material_index] != "cordao"):      # nas escarpas só o cordão olha para baixo
                f_.normal_flip()
        bm.faces.layers.float_vector.remove(cam)
        bm.to_mesh(me)
        bm.free()
        if liso:
            me.shade_smooth()
        ob = bpy.data.objects.new(nome, me)
        bpy.context.scene.collection.objects.link(ob)
        if elemento:
            ob["elemento"] = elemento
        ob.parent = pai or RAIZ_OB
        ob["_uv"] = float(uv or 1.0)       # metros por unidade de UV, para o acabamento (sai antes da exportação)
        if uv:
            if self.uv:
                me.uv_layers.active = me.uv_layers.new(name="UVMap")
            uv_mundo(ob, uv)
        return ob



# ================================================================ cena

pb.ligar(globals())
from pecas import acabamento, arvoredo, caminhos, canhoneiras, casamatas, escarpas, guaritas, igrejas, leves, portas, terreno  # noqa: E402

CONTORNO = terreno.CONTORNO

bpy.ops.wm.read_factory_settings(use_empty=True)
RAIZ_OB = bpy.data.objects.new("Fortaleza_Valenca", None)
bpy.context.scene.collection.objects.link(RAIZ_OB)
RAIZ_OB["origem_lat"], RAIZ_OB["origem_lon"] = LAT0, LON0
RAIZ_OB["centro_m"] = [float(CENTRO[0]), float(CENTRO[1])]
RAIZ_OB["cota_zero"] = ZREF
RAIZ_OB["variante"] = CFG["variante"]
RAIZ_OB["versao"] = CFG["versao"]
GRUPOS = {}
for g in ["Terreno", "Muralhas", "Guaritas", "Portas", "Igrejas", "Estatua", "Vila", "Vegetacao"]:
    e = bpy.data.objects.new(g + "_grupo", None)
    bpy.context.scene.collection.objects.link(e)
    e.parent = RAIZ_OB
    GRUPOS[g] = e

passo("materiais")
acabamento.materiais()

SO_CAMPO = "--so-campo" in sys.argv      # para afinar o relevo: pára depois do terreno
passo("escarpas")
terreno.preparar()
escarpas.preparar()
canhoneiras.preparar()
caminhos.preparar()
casamatas.preparar()
escarpas.construir()
portas.furos()
portas.adros()

passo("igrejas e estátua")
os.environ.setdefault("IGREJAS_CACHE", str(AQUI / "saida" / "cache" / "igrejas"))
_ig = igrejas.igrejas(dict(cota=lambda x, y: float(cota(x, y)) + ZREF, zref=ZREF, pai=GRUPOS["Igrejas"], pai_estatua=GRUPOS["Estatua"]))
EVITAR.extend(np.array(p, float) for p in _ig["plantas"])       # onde não vão casas nem árvores
pb.CHAO += [("lajeado", shapely.make_valid(shapely.Polygon(p))) for p in _ig["lajeados"]]
for p_, z_, k_ in _ig["terreno"]:                               # o chão respeita adros e degraus
    pb.nivelar(p_, z_, **k_)
pb.PONTOS += _ig["pontos"]
MEDIDAS.update(_ig["medidas"])
MEDIDAS.setdefault("ancoras", {}).update({k: [round(x, 1), round(z, 1), round(-y, 1)] for k, (x, y, z) in _ig["ancoras"].items()})

passo("terreno")
terreno.construir()
terreno.guarda_caminho()
if SO_CAMPO:
    import pickle
    pickle.dump(dict(C={k: v for k, v in terreno.campo.C.items() if k in ("Z", "maus")}, B=terreno.campo.BARREIRAS, FX=escarpas.FAIXAS, AF=escarpas.AFINS, SU=escarpas.SUBIDAS, LG=terreno.campo.LIGACOES, FRONT=portas.FRONT, VAOS=portas.VAOS, CHAO=pb.CHAO, CNH=[dict(id=p.id, o=p.o, d=p.d, w=p.w, um=p.um, h0=p.h0, ab=p.ab, fim=p.fim, zf=p.zf, alt=p.alt, alvo=p.alvo, reta=p.reta, pz=p.pz) for p in canhoneiras.PECAS]), open(AQUI / "saida" / "campo.pkl", "wb"))
    passo("fim")
    os._exit(0)

passo("portas, calçadas e guaritas")
portas.construir()
caminhos.construir()
casamatas.construir()
canhoneiras.construir()
escarpas.remates()
guaritas.construir()
(AQUI / "saida").mkdir(exist_ok=True)
(AQUI / "saida" / "passagens.json").write_text(json.dumps(pb.PASSAGENS))
(AQUI / "saida" / "panos.json").write_text(json.dumps([dict(id=e["id"], linha=np.round(np.array(e["linha"], float), 2).tolist(), topo=np.round(np.array(e["topo"], float), 2).tolist(), pe=np.round(np.array(e["pe"], float), 2).tolist()) for e in escarpas.ESC]))

passo("casario")
# 6951d651: o OSM desenha como "edifício" o patamar lajeado por cima da Porta da Coroada
leves.construir({"6951d651"})

if "--sem-arvores" not in sys.argv:
    passo("vegetação")
    from mathutils import Vector  # noqa: E402
    from mathutils.bvhtree import BVHTree  # noqa: E402
    _v, _f = [], []
    for o_ in [o for o in bpy.data.objects if o.name.startswith("Chao_")]:
        n0 = len(_v)
        _v += [v.co.copy() for v in o_.data.vertices]
        _f += [[n0 + i for i in p.vertices] for p in o_.data.polygons]
    _bvh = BVHTree.FromPolygons(_v, _f)

    def cota_malha(x, y):
        h = _bvh.ray_cast(Vector((x, y, 300.0)), Vector((0, 0, -1)))
        return float(h[0].z) if h[0] is not None else float(cota_t(x, y))
    arvoredo.construir(cota_malha, shapely.union_all([shapely.make_valid(shapely.Polygon(p)).buffer(0.6) for p in leves.PEGADAS] + [shapely.make_valid(shapely.Polygon(z)).buffer(0.6) for z in EVITAR]))


def ancora(x, y, acima=2.0):
    """Ponto de uma placa no visor (x este, y cota, z sul)."""
    return [round(float(x), 1), round(float(cota_t(x, y)) + acima, 1), round(-float(y), 1)]


passo("acabamento e placas")
acabamento.forro()
acabamento.vestir_tudo()
from kit import polyhaven  # noqa: E402
print("  Poly Haven:", polyhaven.aplicar(excluir={"chao_calcada"}))        # essa já é da Poly Haven (acabamento.cubos)
A = MEDIDAS.setdefault("ancoras", {})
for pid_, ch_ in {"porta_coroada": "coroada_fora", "porta_revelim": "revelim_fora", "porta_meio": "meio_fora", "portas_sol": "sol_fora", "porta_gaviarra": "gaviarra_fora"}.items():
    o_, n_, z_ = PONTOS_PORTA[ch_]
    A[pid_] = [round(float(o_[0] + n_[0] * 2), 1), round(float(z_) + 11, 1), round(-float(o_[1] + n_[1] * 2), 1)]
A["escarpas"] = ancora(-40, -300, 14.0)
g_ = min(GUARITAS, key=lambda g: np.hypot(g[0][0] - 60, g[0][1] + 395))[0]
A["guaritas"] = [round(float(g_[0]), 1), round(float(cota_t(*g_)) + 9, 1), round(-float(g_[1]), 1)]
A["vila"] = ancora(55, 200, 16.0)
MEDIDAS["escarpas_subidas"] = {k: v for k, v in escarpas.SUBIDAS.items() if v["m"] > 0}
MEDIDAS["texturas_foto"] = {**fontes_fotos(), **acabamento.FOTOS_LOCAIS}  # créditos das fotos do kit e da erva seca guardada em dados/
MEDIDAS["triangulos_por_objeto"] = {o.name: sum(len(p.vertices) - 2 for p in o.data.polygons) for o in bpy.data.objects if o.type == "MESH"}
(AQUI / ("saida/medidas-rascunho.json" if RASCUNHO else "dados/medidas.json")).write_text(json.dumps(_arred(MEDIDAS), ensure_ascii=False, indent=1))
print("  triângulos:", MEDIDAS["triangulos_por_objeto"])

# ---------------------------------------------------------------- exportação

passo("exportação")
SAIDA.mkdir(parents=True, exist_ok=True)
glb = AQUI / "saida" / ("valenca-rascunho.glb" if RASCUNHO else "valenca-bruto.glb")
opcoes = dict(
    filepath=str(glb), export_format="GLB", export_extras=True, export_yup=True, export_apply=True,
    export_image_format="JPEG", export_jpeg_quality=82, export_vertex_color="ACTIVE", export_active_vertex_color_when_no_material=True,
)
props = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
bpy.ops.export_scene.gltf(**{k: v for k, v in opcoes.items() if k in props})
print("GLB:", glb, round(glb.stat().st_size / 1e6, 2), "MB")
if RASCUNHO:       # a vitrina não abre GLB com mais de c. 80 MB
    subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "draco", "--quantize-position", "16", "--quantization-volume", "scene",
                    "--quantize-texcoord", "16", "--quantize-normal", "8", str(glb), str(glb.with_name("valenca-ver.glb"))], check=True, stdout=subprocess.DEVNULL)
else:
    final = SAIDA / "valenca.glb"
    # 16 bits numa grelha comum a toda a cena, para as classes de chão não abrirem frestas entre si (Almeida 0.9)
    subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "draco", "--quantize-position", "16", "--quantization-volume", "scene",
                    "--quantize-texcoord", "15", "--quantize-normal", "8", str(glb), str(final)], check=True)
    subprocess.run([sys.executable, str(Path(__file__).resolve().parents[2] / "kit" / "webp.py"), str(final), "--qualidade", "65"], check=True)
    print("GLB Draco:", final, round(final.stat().st_size / 1e6, 2), "MB")
passo("fim")
sys.stdout.flush()
os._exit(0)       # o Blender demora a fechar com malhas grandes
