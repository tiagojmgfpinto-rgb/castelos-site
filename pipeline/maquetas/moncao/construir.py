"""Constrói a maqueta 3D da Fortaleza de Monção (estado atual) em Blender e exporta-a para
public/maquetas/moncao/moncao.glb (glTF binário com Draco).

Corre com o módulo bpy (Blender 5.2) instalado em Python 3.13:
    pip install bpy==5.2.3 numpy scipy shapely pillow
    python pipeline/maquetas/moncao/construir.py            # GLB
    python pipeline/maquetas/moncao/construir.py --vistas   # GLB + capa + vistas de verificação

Dados: dados/fontes.json (recolher.py: OSM via Overture), dados/lidar.npz e dados/orto.jpg (lidar.py:
MDT, MDS, classes e cor da nuvem de pontos do LiDAR 2025 da DGT), dados/ortofoto.jpg (ortofoto.py:
ortofotomapa OrtoSat 2023 da DGT a 25 cm, acertado com o LiDAR, só para verificação), dados/chao.json (chao.py:
as classes do chão, metro a metro), dados/muralhas.json (tracado.py: as
muralhas traçadas à mão sobre a ortofoto e a nuvem) e src/data/maquetas/moncao.json, com a leitura das fontes.

Monção é uma vila medieval cercada no século XVII por uma fortificação abaluartada, num esporão sobre o
rio Minho. O relevo da maqueta é o MDT de 50 cm numa malha adaptativa, com o chão por classes nítidas (calçada, asfalto,
saibro, terra, relva, erva, mato, rocha, leito do rio; kit/chao.py); os panos de muralha são peças próprias (talude, cordão, parapeito, cunhais e guaritas), com a
alvenaria de granito cinzento e ferrugento das fotografias. As portas do Rosal e de Salvaterra, a ponte
da estrada nacional sobre a muralha e as igrejas Matriz e da Misericórdia levam o detalhe das
fotografias; o casario fica em volumes simples. O rio Minho é um plano de água à cota medida.
Coordenadas da cena: x para este, y para norte, z para cima, em metros (1:1). O glTF converte para y para
cima (-z é o norte no visor).
"""
import json
import math
import sys
from pathlib import Path

import bpy  # noqa: I001 (o bpy tem de vir antes do bmesh)
import bmesh
import numpy as np
import shapely
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # pipeline/, para o kit comum
from kit.geometria import unit, area, densificar, dentro, simplificar, mediana_movel, angulos, partir, _retangulo, _arred  # noqa: E402
from kit.texturas import ruido, fbm, imagem  # noqa: E402
from kit.fotos import textura_foto, fontes_fotos  # noqa: E402
from kit.silhares import textura_silhares  # noqa: E402
from kit import chao, solo  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))  # para as peças (pecas/)
from pecas import arvoredo, avenida, base as pb, muralhas, natural, pracas, solo_natural  # noqa: E402
from pecas import arq, pedra, guaritas as pecas_guaritas, igrejas as pecas_igrejas, portas as pecas_portas, en202 as pecas_en202  # noqa: E402
from kit.arquitetura import altura_telhado, barra, telhado_4aguas, telhado_generico  # noqa: E402

RASCUNHO = "--rascunho" in sys.argv  # texturas pequenas, sem Draco nem medidas.json: só saida/moncao-bruto.glb
if RASCUNHO:
    _foto_inteira, _silhares_inteira = textura_foto, textura_silhares

    def textura_foto(tid, **k):  # noqa: F811
        return _foto_inteira(tid, **{**k, "n": 64})

    def textura_silhares(**k):  # noqa: F811
        return _silhares_inteira(**{**k, "n": 256})

# Chão por classes (kit/chao.py, dados/chao.json, método "metro a metro" de novembro de 2026): cor média de cada
# classe pelo ortofotomapa e pelas fotografias. Granito cinzento-claro nas ruas da vila, asfalto cinzento nas de fora,
# terra batida no recinto da feira, cascalho e lodo no leito do Minho.
PALETA_CHAO = {
    "asfalto": {"cor": (0.47, 0.47, 0.475)},
    "calcada": {"cor": (0.68, 0.65, 0.60)},
    "saibro": {"cor": (0.80, 0.74, 0.62)},
    "terra": {"cor": (0.70, 0.60, 0.48)},
    "agua": {"cor": (0.36, 0.36, 0.30)},
    "lajeado": {"cor": (0.80, 0.755, 0.68), "textura": "lajes_retas", "metros": 3.6},
}

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]
F = json.loads((AQUI / "dados" / "fontes.json").read_text())
CFG = json.loads((RAIZ / "src" / "data" / "maquetas" / "moncao.json").read_text())
SAIDA = RAIZ / "public" / "maquetas" / "moncao"

LAT0, LON0 = CFG["origem"]["lat"], CFG["origem"]["lon"]
KX = 111320 * math.cos(math.radians(LAT0))
KY = 110574
CENTRO = np.array([0.0, 0.0])  # centro da grelha do LiDAR (igual ao lidar.py e ao tracar.py)
ZREF = 0.0  # as cotas da cena são as altitudes (m)
rng = np.random.default_rng(1656)


# ---------------------------------------------------------------- geografia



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


# tendas da feira junto ao rio (a nascente da vila): estão no ortofotomapa de 2023 e no LiDAR de 2025, mas são
# provisórias; não entram nem como casas, nem como terrapleno, nem na cor do chão (o Tiago confirmou)
FEIRA = shapely.Polygon([(222, 82), (332, 82), (332, 148), (222, 148)])


MDT, TERRAPLENO = pb.com_terraplenos(MDT)


def amostra(G, x, y):
    """Interpolação bilinear numa grelha do LiDAR."""
    c = (np.asarray(x, float) - LXS[0]) / LPASSO
    r = (np.asarray(y, float) - LYS[0]) / LPASSO
    c0 = np.clip(np.floor(c).astype(int), 0, G.shape[1] - 2)
    r0 = np.clip(np.floor(r).astype(int), 0, G.shape[0] - 2)
    fc, fr = np.clip(c - c0, 0, 1), np.clip(r - r0, 0, 1)
    return (G[r0, c0] * (1 - fc) * (1 - fr) + G[r0, c0 + 1] * fc * (1 - fr)
            + G[r0 + 1, c0] * (1 - fc) * fr + G[r0 + 1, c0 + 1] * fc * fr)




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


# ---------------------------------------------------------------- ruído


# ---------------------------------------------------------------- malhas

MATS = {}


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

    def face(self, pts, mat=0):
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
        for i in range(k):
            j = (i + 1) % k
            self.face([b0[i], b0[j], b1[j], b1[i]], mat)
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
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.002)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
        if liso:
            me.shade_smooth()
        ob = bpy.data.objects.new(nome, me)
        bpy.context.scene.collection.objects.link(ob)
        if elemento:
            ob["elemento"] = elemento
        ob.parent = pai or RAIZ_OB
        if uv:
            uv_mundo(ob, uv)
        return ob




# ---------------------------------------------------------------- materiais e texturas


def material(nome, cor, rug=0.9, tex=None, vcor=False, normal=None, forca=1.0, uv_nome=None, escala=None):
    mt = bpy.data.materials.new(nome)
    mt.use_nodes = True
    nt = mt.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    mapa = None
    if escala is not None:  # escala própria do material (sai no glTF como KHR_texture_transform)
        uvn = nt.nodes.new("ShaderNodeUVMap")
        mapa = nt.nodes.new("ShaderNodeMapping")
        mapa.inputs["Scale"].default_value = (escala, escala, 1.0)
        nt.links.new(uvn.outputs["UV"], mapa.inputs["Vector"])
    if normal is not None:
        normal.colorspace_settings.name = "Non-Color"
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = normal
        if mapa is not None:
            nt.links.new(mapa.outputs["Vector"], tn.inputs["Vector"])
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = forca
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Base Color"].default_value = (*[c ** 2.2 for c in cor], 1)
    bsdf.inputs["Roughness"].default_value = rug
    if tex is not None:
        ti = nt.nodes.new("ShaderNodeTexImage")
        ti.image = tex
        if mapa is not None:
            nt.links.new(mapa.outputs["Vector"], ti.inputs["Vector"])
        if vcor:
            va = nt.nodes.new("ShaderNodeVertexColor")
            va.layer_name = "Col"
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = 1.0
            nt.links.new(ti.outputs["Color"], mix.inputs[6])
            nt.links.new(va.outputs["Color"], mix.inputs[7])
            nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
        else:
            nt.links.new(ti.outputs["Color"], bsdf.inputs["Base Color"])
    elif vcor:
        va = nt.nodes.new("ShaderNodeVertexColor")
        va.layer_name = "Col"
        nt.links.new(va.outputs["Color"], bsdf.inputs["Base Color"])
    MATS[nome] = mt
    return mt


def normais(alt, forca):
    """Mapa de normais (espaço tangente, convenção do glTF) a partir de um mapa de alturas periódico."""
    gx = (np.roll(alt, -1, 1) - np.roll(alt, 1, 1)) * forca
    gy = (np.roll(alt, -1, 0) - np.roll(alt, 1, 0)) * forca
    nv = np.stack([-gx, -gy, np.ones_like(alt)], 2)
    nv /= np.linalg.norm(nv, axis=2, keepdims=True)
    return nv * 0.5 + 0.5










# ---------------------------------------------------------------- contorno da maqueta

CONTORNO = pb.contorno()  # base redonda, centro (-45, 0) e raio 465 m

# ---------------------------------------------------------------- rio Minho
# Sobre a água não há pontos do LiDAR (classe 0) e o MDT fica à cota da superfície, entre 2,7 e 3,1 m.
NIVEL = 3.0
AGUA, MDT = natural.agua(CLS, MDT, LXS, LYS, NIVEL)
D_AGUA = ndi.distance_transform_edt(AGUA) * LPASSO  # distância à margem, dentro de água
CONT_XY = np.array(CONTORNO.exterior.coords)[:-1]
if area(CONT_XY) < 0:
    CONT_XY = CONT_XY[::-1]


# ---------------------------------------------------------------- muralhas (pecas/muralhas.py)

PARAPEITO = 1.1  # do cordão ao topo, para as portas que não recebem a cota do cordão
ESC_DADOS = []   # pontos densificados de todas as muralhas, para as portas, as árvores e o casario
GUARITAS = []


def textura_ondas(n=256):
    """Ondulação miúda da água (mapa de alturas periódico para o mapa de normais)."""
    yy, xx = np.mgrid[0:n, 0:n] / n
    a = np.zeros((n, n))
    r = np.random.default_rng(5)
    for _ in range(14):
        kx, ky = r.integers(-6, 7, 2)
        if kx == 0 and ky == 0:
            continue
        a += np.sin(2 * math.pi * (kx * xx + ky * yy) + r.random() * 6.28) / math.hypot(kx, ky)
    return a / np.abs(a).max()


def construir_rio():
    """Plano de água do Minho à cota NIVEL sobre a área sem pontos do LiDAR (e 3 m por baixo das margens),
    com a cor pela fundura: verde-garrafa escuro no canal e castanho-esverdeado junto às margens, como
    nas fotografias aéreas, e um fio claro de corrente na margem."""
    passo = 1.0
    xs = np.arange(LXS[0] + 1, LXS[-1] - 1, passo)
    ys = np.arange(LYS[0] + 1, LYS[-1] - 1, passo)
    X, Y = np.meshgrid(xs, ys)
    agua_d = ndi.binary_dilation(AGUA, iterations=6)
    usa = (amostra(agua_d.astype(float), X, Y) > 0.01) & shapely.contains_xy(CONTORNO.buffer(0.3), X, Y)
    if usa.sum() < 10:
        return
    dcosta = amostra(D_AGUA, X, Y)
    idx = -np.ones(X.shape, int)
    idx[usa] = np.arange(usa.sum())
    V = np.stack([X[usa], Y[usa], np.full(usa.sum(), NIVEL)], 1)
    I, J = np.nonzero(usa[:-1, :-1] & usa[1:, :-1] & usa[:-1, 1:] & usa[1:, 1:])
    Fq = np.stack([idx[I, J], idx[I, J + 1], idx[I + 1, J + 1], idx[I + 1, J]], 1)
    t = np.clip(dcosta[usa] / 25.0, 0, 1)[:, None]
    raso, fundo = np.array([0.30, 0.34, 0.27]), np.array([0.06, 0.15, 0.18])
    cor = raso * (1 - t) + fundo * t
    ruido_ = fbm(X[usa] / 6, Y[usa] / 6, 1.0, 12)[:, None]
    cor = cor * (0.92 + 0.16 * ruido_)
    esp = np.clip((1.2 - dcosta[usa]) / 1.2, 0, 1)[:, None] * 0.35
    cor = cor * (1 - esp) + np.array([0.62, 0.66, 0.62]) * esp
    me = bpy.data.meshes.new("rio")
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(Fq.size)
    me.loops.foreach_set("vertex_index", Fq.astype(np.int32).ravel())
    me.polygons.add(len(Fq))
    me.polygons.foreach_set("loop_start", (np.arange(len(Fq)) * 4).astype(np.int32))
    me.update(calc_edges=True)
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.hstack([cor ** 2.2, np.ones((len(cor), 1))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca
    me.materials.append(MATS["rio"])
    ob = bpy.data.objects.new("Terreno_rio", me)
    bpy.context.scene.collection.objects.link(ob)
    ob["elemento"] = "rio"
    ob.parent = GRUPOS["Terreno"]
    bpy.context.view_layer.objects.active = ob
    mod = ob.modifiers.new("dec", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = min(1.0, 40000 / (2 * len(Fq)))
    mod.use_collapse_triangulate = True
    dg = bpy.context.evaluated_depsgraph_get()
    me2 = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    ob.modifiers.clear()
    ob.data = me2
    me2.materials.clear()
    me2.materials.append(MATS["rio"])
    uv_mundo(ob, 9.0)
    MEDIDAS["rio"] = {"nivel": NIVEL, "area_ha": round(float(usa.sum()) * passo * passo / 1e4, 2), "triangulos": len(me2.polygons)}

# ---------------------------------------------------------------- terreno

# encosta norte, entre a vila e o rio (socalcos e o passadiço de madeira; ortofotomapa da DGT)
ENCOSTA_N = shapely.Polygon([(-104, 192), (-50, 168), (-13, 180), (5, 170), (57, 152), (85, 143), (90, 150),
                             (90, 250), (-104, 250)])


def construir_terreno():
    nx, ny = len(LXS), len(LYS)
    X, Y = np.meshgrid(LXS, LYS)
    Z = MDT.copy()
    # leito do rio: desce com a distância à margem (o MDT sobre a água é só a superfície)
    Z = np.where(AGUA, np.minimum(Z, NIVEL - np.clip(0.4 + 0.12 * D_AGUA, 0.4, 5.0)), Z)
    Z = pb.assentar(Z, LXS, LYS, muralhas.para_terreno())
    classes = chao.ler(AQUI / "dados" / "chao.json")
    Z = natural.aplanar_ruas(Z, LXS, LYS, classes["asfalto"].union(classes["calcada"].intersection(natural.CALCADA_SV)).difference(natural.TERRAPLENOS))
    ZTER[:] = [Z]
    Z = pecas_portas.terreno(X, Y, muralhas.baixar_capas(Z, LXS, LYS))
    Z = pecas_portas.aparar(muralhas.baixar_capas(Z, LXS, LYS), LXS, LYS)
    ZTER[:] = [Z]

    # O chão já não é o ortofotomapa drapeado como textura (método "metro a metro", 25 nov. 2026): cada classe
    # (asfalto, calçada, saibro, terra, relva, erva, mato, rocha, leito do rio) é um objeto com material nítido, a partir
    # dos polígonos de dados/chao.json (chao.py: cor do LiDAR + classes + correções). Para 46 ha a malha é adaptativa
    # (uma só triangulação restrita: pontos a 8 m no plano e a 0,5 m nas escarpas e nos taludes, fronteiras exatas).
    dominio = CONTORNO.difference(pecas_portas.recortes())
    classes = natural.sem_ladeiras(classes, Z, LXS, LYS, ESC_DADOS)
    classes = solo.alisar(classes, CONTORNO)
    classes = avenida.marcar(classes, dominio)
    pecas = chao.malhas_adaptativas(classes, LXS, LYS, Z, dominio, pontos_extra=np.unique(np.round(np.vstack([muralhas.NOS_CAPA, pecas_portas.nos_passagem(LXS, LYS)]), 3), axis=0))
    ang, met = solo_natural.mosaico(512 if RASCUNHO else 1024)
    solo_natural.adro(512 if RASCUNHO else 1024)
    obs = solo.objetos(pecas, pai=GRUPOS["Terreno"], paleta={**PALETA_CHAO, "mosaico": {"cor": (1, 1, 1), "metros": met}, "marcas": {"cor": (0.90, 0.89, 0.86), "textura": "asfalto", "metros": 4.0, "px": 512, "px_normal": 256}, "adro": {"cor": (1, 1, 1), "metros": 7.0}})
    solo_natural.rodar_lajes(obs["lajeado"], natural.LAJEADOS, 3.6)
    solo_natural.rodar_uv(obs["adro"], math.radians(62), 7.0)
    solo_natural.rodar_uv(obs["mosaico"], ang, met)
    relvado = shapely.union_all([natural.TERRAPLENOS, natural.ESPORAO, natural.ILHA_ROSAL, *pracas.RELVADOS, *pracas.CANT_RELVA, *avenida.GOTAS, *avenida.VERDES, natural.CANTEIRO_SAL])
    casas = [shapely.Polygon(geom(f)) for f in F["edificios"] if f["geometria"]["type"] == "Polygon"]
    solo_natural.vestir(obs["relva"], classes, relvado, casas, 2048 if RASCUNHO else 4096)
    for n in ("asfalto", "calcada", "saibro", "terra", "lajeado", "mosaico", "adro", "marcas"):
        if n in obs:
            obs[n]["elemento"] = "caminhos"
    MEDIDAS["chao"] = {n: {"area_m2": round(float(classes[n].intersection(dominio).area), 1),
                           "triangulos": int(len(f))} for n, (_v, f) in pecas.items()}
    MEDIDAS["terreno"] = {"vertices": int(sum(len(v) for v, _f in pecas.values())),
                          "triangulos": int(sum(len(f) for _v, f in pecas.values())),
                          "area_ha": round(CONTORNO.area / 1e4, 1)}
    print("  chão:", MEDIDAS["terreno"]["triangulos"], "triângulos em", len(pecas), "classes")

    # base de maqueta de museu (saia e fundo) pelo contorno
    bxy = densificar(CONT_XY, 1.0, True)
    bz = amostra(Z, bxy[:, 0], bxy[:, 1]) - 0.05
    bz = np.where(amostra(AGUA.astype(float), bxy[:, 0], bxy[:, 1]) > 0.5, NIVEL, bz)  # a saia sobe até à água
    fundo = float(bz.min()) - 10.0
    kk = len(bxy)
    anel = np.column_stack([bxy, bz])
    verts = anel.tolist() + [[p[0], p[1], fundo] for p in anel] + [[*bxy.mean(0), fundo]]
    fs = [[i, (i + 1) % kk, kk + (i + 1) % kk, kk + i] for i in range(kk)]
    fs += [[kk + (i + 1) % kk, kk + i, 2 * kk] for i in range(kk)]     # fundo em leque: o polígono inteiro dava agulhas que a quantização virava
    mb = bpy.data.meshes.new("base")
    mb.from_pydata(verts, [], fs)
    mb.update()
    mb.materials.append(MATS["base"])
    obb = bpy.data.objects.new("Base", mb)
    bpy.context.scene.collection.objects.link(obb)
    obb.parent = GRUPOS["Terreno"]


ZTER = []


def cota_t(x, y):
    """Terreno da maqueta (o MDT já rebaixado à frente das escarpas)."""
    return amostra(ZTER[0], x, y)


# ---------------------------------------------------------------- casario (volumes simples)


def casa(m, poly, altura, mat=None):
    """Volume simples: paredes até à cornija (cume no MDS menos a altura do telhado) e telhado de quatro
    águas de telha vermelha. Sem eco no LiDAR, usa a altura dada."""
    if area(poly) < 0:
        poly = poly[::-1]
    zt = cota_t(poly[:, 0], poly[:, 1])
    z0 = float(zt.min()) - 1.0
    cume = medir(desvio(poly, 0.4, True) if abs(area(poly)) > 12 else poly)
    medido = not math.isnan(cume) and cume > float(np.median(zt)) + 2.0
    z1 = max(cume - altura_telhado(poly), float(np.median(zt)) + 2.6) if medido else float(np.median(zt)) + altura
    m.prisma(poly, z0, z1, 0 if mat is None else mat, topo=False)
    s = simplificar(poly)
    if len(s) == 4 and abs(area(s)) > 0.85 * abs(area(poly)):
        telhado_4aguas(m, s, z1, mat=1, beiral=0.26)
    else:
        telhado_generico(m, poly, z1, mat=1)
    return z1, medido


# ---------------------------------------------------------------- portas


PORTAS = pecas_portas.portas()  # posições medidas (pecas/portas.py); o vão é aberto no próprio pano
PONTOS_PORTA = {}


def quadro_porta(d_):
    """Eixo da porta na face da escarpa: (F0, normal, soleira, topo, cota do cordão) ou None."""
    pts = np.vstack([d["xy"] for d in ESC_DADOS])
    cat = lambda k: np.concatenate([np.broadcast_to(d[k], (len(d["xy"]),) + np.shape(d[k])[1:]) for d in ESC_DADOS])
    NR, A_, BT, TP, PE, ZC = cat("nr"), cat("a"), cat("bt"), cat("topo"), cat("pe"), cat("zc")
    p0, n0 = np.array(d_["ponto"], float), unit(np.array(d_["normal"], float))
    dist = np.hypot(*(pts - p0).T)
    ok = (dist < 7.0) & (NR @ n0 > (0.97 if d_.get("fixo") else 0.6))
    if not ok.any() and d_.get("fixo"):  # o vão já está aberto: procura o pano ao lado, mais longe
        ok = (dist < 12.0) & (NR @ n0 > 0.85)
        if not ok.any():  # vão entre dois panos de outra orientação: usa o mais perto para as cotas
            ok = dist < 12.0
    if not ok.any():
        return None
    k = int(np.nonzero(ok)[0][np.argmin(dist[ok])])
    n = n0 if d_.get("fixo") else NR[k]
    q = pts[k] + np.array([-n[1], n[0]]) * float((p0 - pts[k]) @ np.array([-n[1], n[0]])) if d_.get("fixo") else pts[k]
    sole = float(np.median([cota_t(*(q + n * (A_[k] + BT[k] * (ZC[k] - PE[k]) + dd))) for dd in (1.5, 2.5, 3.5)]))
    sole = min(max(sole, PE[k]), ZC[k] - 2.5)
    if "soleira" in d_:
        sole = d_["soleira"] - ZREF
    F0 = q + n * (A_[k] + BT[k] * (ZC[k] - sole) + 0.02)
    return F0, n, sole, float(TP[k]), float(ZC[k])


# ================================================================ cena

bpy.ops.wm.read_factory_settings(use_empty=True)
RAIZ_OB = bpy.data.objects.new("Fortaleza_Moncao", None)
bpy.context.scene.collection.objects.link(RAIZ_OB)
RAIZ_OB["origem_lat"], RAIZ_OB["origem_lon"] = LAT0, LON0
RAIZ_OB["centro_m"] = [float(CENTRO[0]), float(CENTRO[1])]
RAIZ_OB["cota_zero"] = ZREF
RAIZ_OB["variante"] = CFG["variante"]
RAIZ_OB["versao"] = CFG["versao"]
GRUPOS = {}
pb.ligar(globals())
for g in ["Terreno", "Muralhas", "Guaritas", "Portas", "Igrejas", "Vila", "Vegetacao"]:
    e = bpy.data.objects.new(g + "_grupo", None)
    bpy.context.scene.collection.objects.link(e)
    e.parent = RAIZ_OB
    GRUPOS[g] = e

# A pedra das muralhas está em pecas/pedra.py; a das portas, guaritas e igrejas em pecas/arq.py.
TEX_TELHA, ALT_TELHA = textura_foto("roof_09", n=512, metros=2.0, cor=(0.50, 0.50, 0.50), metros_foto=2.0, saturacao=0.3, variacao=0.06)
material("telha", (1, 1, 1), 0.8, imagem("telha", np.clip(TEX_TELHA * np.array([1.40, 0.80, 0.56]), 0, 1)),
         normal=imagem("telha_normal", normais(ALT_TELHA, 2.0)), forca=0.6)
material("madeira", (0.66, 0.60, 0.52), 0.9)      # pinho tratado já cinzento do tempo (fotografia 10)
material("bronze", (0.24, 0.30, 0.25), 0.5)
# casas da vila: um só cinzento claro, paredes e telhados, para o destaque ficar nas muralhas, portas e igrejas
material("cinza_viz", (0.74, 0.74, 0.73), 0.9)
material("laje_paiol", (0.55, 0.52, 0.47), 0.9)
material("agua_tanque", (0.12, 0.22, 0.18), 0.2)
material("base", (0.33, 0.26, 0.20), 0.95)
material("rio", (1, 1, 1), 0.1, None, vcor=True, normal=imagem("ondas_normal", normais(textura_ondas(), 1.2)), forca=0.12)
arq.ligar(globals())  # materiais e ferramentas das peças de arquitetura (pecas/)
arq.materiais()
pedra.materiais(1024 if RASCUNHO else 2048)
solo_natural.terrapleno()

MEDIDAS = {}

print("escarpas…")
ESC_DADOS += muralhas.dados_escarpa()
COMP_MUR = muralhas.construir(PORTAS)
GUARITAS += [g[1:] for g in muralhas.guaritas()]
alturas = np.concatenate([d["h"] for d in ESC_DADOS if d["alto"]])
MEDIDAS["escarpas"] = {"panos": len(muralhas.SEGS), "comprimento": round(sum(v for k, v in COMP_MUR.items() if k not in muralhas.SOCALCO), 1),
                       "por_tipo": COMP_MUR, "altura_p50": float(np.median(alturas)), "altura_p90": float(np.percentile(alturas, 90)),
                       "altura_max": float(alturas.max())}

print("guaritas…", len(GUARITAS))
m = arq.Peca()
for c, bis, zc, topo in GUARITAS:
    pecas_guaritas.guarita(m, c, bis, zc)
m.objeto("Guaritas", "guaritas", GRUPOS["Guaritas"])
MEDIDAS["guaritas"] = len(GUARITAS)

print("terreno…")
construir_terreno()
MEDIDAS["passadico"] = natural.passadico(ENCOSTA_N)
pracas.construir()


PROPRIOS = set()  # plantas do OSM que são modeladas à parte (igrejas, capelas)
EVITAR = list(pracas.EVITAR)  # plantas onde não vão casas nem árvores
print("portas…")


def quadro_medido(pid):
    PONTOS_PORTA[pid] = quadro_porta(PORTAS[pid])
    return PONTOS_PORTA[pid]


def por_pecas(modulo, pai, *mais):
    """Constrói um módulo de pecas/ e guarda as zonas onde não vão casas nem árvores."""
    for el_, zonas in modulo.construir(pai, *mais).items():
        EVITAR.extend(np.array(z_, float) for z_ in zonas)
        MEDIDAS[el_] = {"faces": sum(len(o.data.polygons) for o in bpy.data.objects if o.type == "MESH" and o.get("elemento") == el_)}


por_pecas(pecas_portas, GRUPOS["Portas"], GRUPOS["Guaritas"], quadro_medido)
for pid, (_f, _n, sole_, topo_, _c) in PONTOS_PORTA.items():
    MEDIDAS[pid].update(soleira=sole_ + ZREF, topo_muralha=topo_ + ZREF)
print("rio…")
construir_rio()
print("igrejas e ponte…")
por_pecas(pecas_igrejas, GRUPOS["Igrejas"])
por_pecas(pecas_en202, GRUPOS["Portas"])

print("casario…")
m = Malha()
n_med = 0
pegadas = []
linhas_alto = [d["xy"] for d in ESC_DADOS]
arv_esc = cKDTree(np.vstack(linhas_alto))


RECUSAS = {"fora": 0, "evitar": 0, "escarpa": 0}


def apoio(poly):
    """Fração da planta com construção no LiDAR (mais de 2 m acima do chão, sem ser copa): há plantas do OSM onde não há casa."""
    v = celulas(poly, G=MDS - MDT, sem_veg=False)
    c = celulas(poly, G=VEG.astype(float), sem_veg=False)
    return float(((v > 2.0) & (c < 0.5)).mean()) if len(v) else 0.0


SEM_APOIO = []


def livre(poly, folga=1.5, so_fora=False):
    c = poly.mean(0)
    if not CONTORNO.contains(shapely.Polygon(poly).buffer(-0.2)):
        RECUSAS["fora"] += 1
        return False
    if so_fora:
        return True
    for z in EVITAR:
        if dentro(c[0], c[1], z) or shapely.Polygon(z).intersection(shapely.Polygon(poly).buffer(0)).area > 0.3 * abs(area(poly)) or distancia(poly[:, 0], poly[:, 1], z, True)[0].min() < folga:
            RECUSAS["evitar"] += 1
            return False
    # casas encostadas às muralhas são normais; só se recusam as que o traçado atravessa
    if arv_esc.query(densificar(poly, 0.5, True))[0].min() < 0.25:
        RECUSAS["escarpa"] += 1
        return False
    return True


# a casa que se vê pelo vão de Salvaterra: volume cinzento como as outras (G23); na nuvem o beirado cai em cima da planta do OSM (a ortofoto inclina o telhado para norte)
DESLOCADAS = {"0ded5a76"}
# correnteza a poente da EN202 (foto 49 e nuvem): beirado da frente a 33,6, recuo de 2,3 m e corpo de cima até 36,6
CORRENTEZA = {"2211f1e9", "0888461a", "3033047e", "f54f84ec", "9bebc8c5"}
# vultos da nuvem que são copas e não casas (ortofoto de 2025): largo a sul da ponte da EN202
NAO_CASAS = shapely.box(-68, -178, -55, -163)


def casa_correnteza(poly):
    z0 = float(cota_t(poly[:, 0], poly[:, 1]).min()) - 1.0
    n = np.array([0.905, -0.425])                                   # frente, para a estrada
    f = float((poly @ n).max())
    corta = lambda a, b: np.array(shapely.Polygon(poly).intersection(shapely.Polygon([tuple(n * u + np.array([-n[1], n[0]]) * v) for u, v in ((a, -300), (b, -300), (b, 300), (a, 300))])).exterior.coords)[:-1]
    m.prisma(poly if area(poly) > 0 else poly[::-1], z0, 33.55, 0, topo=False)
    b = corta(f - 2.3, f + 0.3)
    b = b if area(b) > 0 else b[::-1]
    d = f - b @ n
    m.prisma(b + n * 0.35 * (d < 1.3)[:, None], 33.53, 33.60 + 0.42 * np.minimum(d, 2.3), 1)
    a = corta(f - 60, f - 2.3)
    a = a if area(a) > 0 else a[::-1]
    m.prisma(a, 33.4, 35.35, 0, topo=False)
    telhado_4aguas(m, simplificar(a), 35.35, inclinacao=17, mat=1, beiral=0.26)

for f in F["edificios"]:
    if f["geometria"]["type"] != "Polygon" or f["id"][:8] in PROPRIOS:
        continue
    poly = geom(f)
    if area(poly) < 0:
        poly = poly[::-1]
    if not livre(poly, so_fora=True):
        continue
    if apoio(poly) < 0.4:
        SEM_APOIO.append([round(float(v), 1) for v in poly.mean(0)])
        continue
    if f["id"][:8] in DESLOCADAS:
        n_med += casa(m, poly + np.array([0.0, -0.1]), 6.0)[1]
        pegadas.append(poly)
        continue
    if f["id"][:8] in CORRENTEZA:
        casa_correnteza(poly)
        pegadas.append(poly)
        continue
    h = f.get("altura") or ((f.get("pisos") or 2) * 3.0 + 0.6)
    # os quarteirões do OSM partem-se em casas; cada casa é recusada à parte junto às igrejas e portas
    partes = [pp for pp in partir(poly) if livre(pp, folga=0.4)]
    for pp in partes:
        n_med += casa(m, pp, h)[1]
    if partes:
        pegadas.append(poly)
n_osm = len(pegadas)
for c_ in json.loads((AQUI / "dados" / "casas.json").read_text()):
    poly = np.array(c_["planta"], float)
    if area(poly) < 0:
        poly = poly[::-1]
    if FEIRA.contains(shapely.Point(poly.mean(0))) or NAO_CASAS.contains(shapely.Point(poly.mean(0))):
        continue  # tendas da feira
    if not livre(poly):
        continue
    for pp in partir(poly):
        n_med += casa(m, pp, 6.0)[1]
    pegadas.append(poly)
m.objeto("Casario", "vila", ["cinza_viz", "cinza_viz"], GRUPOS["Vila"], uv=3.0)
MEDIDAS["vila"] = {"edificios": len(pegadas), "do_osm": n_osm, "do_lidar": len(pegadas) - n_osm, "medidos": n_med, "recusas": RECUSAS, "sem_apoio": len(SEM_APOIO)}

print("vegetação…")
pg_shp = shapely.union_all([shapely.Polygon(p).buffer(1.0) for p in pegadas] + [shapely.Polygon(z).buffer(1.5) for z in EVITAR])
_cl = chao.ler(AQUI / "dados" / "chao.json")
arvoredo.construir(pg_shp, _cl["asfalto"].union(_cl["calcada"].intersection(natural.CALCADA_SV)))


def ancora(x, y, acima=2.0):
    """Ponto de uma placa no visor (x este, y cota, z sul)."""
    return [round(float(x), 1), round(float(cota_t(x, y)) + acima, 1), round(-float(y), 1)]


MEDIDAS.setdefault("ancoras", {})
# pontos das placas (x este, y cota, z sul): portas à frente da frontaria, igrejas no alto da torre ou da
# empena, muralhas num baluarte da Coroada, guaritas na guarita mais próxima dele, vila no centro
for pid_ in ("porta_rosal", "porta_salvaterra"):
    if pid_ in PONTOS_PORTA:
        F0_, n_, sole_ = PONTOS_PORTA[pid_][:3]
        MEDIDAS["ancoras"][pid_] = [round(float(F0_[0] + n_[0] * 2), 1), round(float(sole_ + ZREF + 12), 1), round(-float(F0_[1] + n_[1] * 2), 1)]
for el_, (x_, y_, z_) in {"igreja_matriz": (10.5, 109.5, 56.0), "igreja_misericordia": (-78.5, 37.5, 50.0),
                         "ponte_en202": (-62.0, -129.0, 40.0)}.items():
    MEDIDAS["ancoras"][el_] = [x_, z_, -y_]
MEDIDAS["ancoras"]["escarpas"] = ancora(200, -230, 14.0)
if GUARITAS:
    g_ = min(GUARITAS, key=lambda g: np.hypot(g[0][0] - 330, g[0][1] + 230))[0]
    MEDIDAS["ancoras"]["guaritas"] = [round(float(g_[0]), 1), round(float(cota_t(*g_)) + 9, 1), round(-float(g_[1]), 1)]
MEDIDAS["ancoras"]["rio"] = [150.0, 10.0, -275.0]
MEDIDAS["ancoras"]["vila"] = ancora(-60, 60, 18.0)
(AQUI / "saida").mkdir(exist_ok=True)
# eixos das passagens (x, y, chão) para o verificar_chao.py
(AQUI / "saida" / "passagens.json").write_text(json.dumps(pecas_portas.eixos()))
MEDIDAS["texturas_foto"] = fontes_fotos()  # créditos das fotos de pedra e telha
if not RASCUNHO:
    (AQUI / "dados" / "medidas.json").write_text(json.dumps(_arred(MEDIDAS), ensure_ascii=False, indent=1))
print(json.dumps(_arred(MEDIDAS), ensure_ascii=False))

# ---------------------------------------------------------------- exportação

SAIDA.mkdir(parents=True, exist_ok=True)
glb = AQUI / "saida" / "moncao-bruto.glb"
print("bocados debaixo do chão retirados:", pb.podar_enterradas(("Chao_", "Terreno", "Base", "arvores", "Vegetacao", "Porta_", "Casario")), "faces")

props = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
opcoes = dict(
    filepath=str(glb), export_format="GLB", export_extras=True, export_yup=True, export_apply=True,
    export_image_format="JPEG", export_jpeg_quality=82,
)
if "export_vertex_color" in props:
    opcoes["export_vertex_color"] = "ACTIVE"
if "export_active_vertex_color_when_no_material" in props:
    opcoes["export_active_vertex_color_when_no_material"] = True
if "--sem-glb" not in sys.argv:
    bpy.ops.export_scene.gltf(**{k: v for k, v in opcoes.items() if k in props})
    print("GLB:", glb, round(glb.stat().st_size / 1e6, 2), "MB")
if "--sem-glb" not in sys.argv and not RASCUNHO:
    import subprocess  # noqa: E402
    final = SAIDA / "moncao.glb"
    subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "draco", "--quantize-position", "16", "--quantization-volume", "scene",
                    "--quantize-texcoord", "16", str(glb), str(final)], check=True)  # grelha comum: sem frestas entre as classes do chão
    # texturas JPEG -> WebP (pipeline/kit/webp.py), sem tocar na geometria Draco
    subprocess.run([sys.executable, str(Path(__file__).resolve().parents[2] / "kit" / "webp.py"), str(final), "--qualidade", "72"], check=True)
    print("GLB Draco:", final, round(final.stat().st_size / 1e3), "kB")
if "--blend" in sys.argv:
    bpy.ops.wm.save_as_mainfile(filepath=str(AQUI / "saida" / "moncao.blend"))

# ---------------------------------------------------------------- capa e vistas de verificação

if "--vistas" in sys.argv:
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--amostras=")), 24))
    sc.cycles.use_denoising = True
    sc.view_settings.view_transform = "AgX"
    w = bpy.data.worlds.new("mundo")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.80, 0.76, 0.68, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.65
    sol = bpy.data.lights.new("sol", "SUN")
    sol.energy = 3.6
    sol.angle = math.radians(3)
    so = bpy.data.objects.new("sol", sol)
    sc.collection.objects.link(so)
    from mathutils import Vector
    d = Vector((-math.sin(math.radians(45)), math.cos(math.radians(45)), 0)) * math.cos(math.radians(50))
    d.z = math.sin(math.radians(50))
    so.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    cam = bpy.data.cameras.new("cam")
    co = bpy.data.objects.new("cam", cam)
    sc.collection.objects.link(co)
    sc.camera = co
    pasta = AQUI / "vistas"
    pasta.mkdir(exist_ok=True)
    SO = next((a_.split("=")[1].split(",") for a_ in sys.argv if a_.startswith("--so=")), None)

    def vista(nome, azimute, elev, dist, lente=50, orto=None, res=(1200, 800), destino=None, alvo_xy=(0, 0), alvo_z=None,
              perto=0.1):
        if SO and nome not in SO:
            return
        a, e = math.radians(azimute), math.radians(elev)
        al = Vector((alvo_xy[0], alvo_xy[1], float(cota_t(*alvo_xy)) + 2 if alvo_z is None else alvo_z))
        co.location = al + Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))) * dist
        co.rotation_euler = (al - co.location).to_track_quat("-Z", "Y").to_euler()
        if orto:
            cam.type = "ORTHO"
            cam.ortho_scale = orto
        else:
            cam.type = "PERSP"
            cam.lens = lente
        cam.clip_end = 6000
        cam.clip_start = perto  # >0,1 para ver através das casas entre a câmara e o monumento
        sc.render.resolution_x, sc.render.resolution_y = res
        sc.render.filepath = str(destino or (pasta / f"{nome}.jpg"))
        bpy.ops.render.render(write_still=True)
        print("vista", nome)

    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 84
    VISTAS_EXTRA = list(globals().get("VISTAS_EXTRA", []))
    SUF = next((a_.split("=")[1] for a_ in sys.argv if a_.startswith("--sufixo=")), "")
    for nm_, az_, el_, di_, xy_, zz_ in [  # vistas das igrejas e da ponte, do lado das fotografias
        ("i_matriz_alto", 250, 35, 60, (20, 112), 40),
        ("i_miser", 338, 10, 36, (-82, 37), 38), ("f_passadico", 340, 30, 90, (-10, 185), 25), ("i_miser_alto", 330, 35, 60, (-78, 30), 38),
        ("f_ponte", 180, 6, 40, (-62, -129), 31), ("f_ponte_n", 0, 10, 45, (-62, -129), 31),
        ("f_rosal", 212, 8, 26, (-353, 83), 34), ("f_rosal_dentro", 30, 30, 32, (-343, 97), 36), ("f_rosal_alto", 30, 50, 70, (-345, 92), 36)]:
        VISTAS_EXTRA.append(((nm_ + SUF, az_, el_, di_), dict(lente=35, alvo_xy=xy_, alvo_z=zz_)))
    # a Matriz abre para uma rua estreita (c. 8 m, ortofotomapa): vista de perto e grande angular, como a fotografia
    # (a câmara fica dentro das casas do outro lado da rua: perto=4 corta-as, como se a fotografia fosse da rua)
    VISTAS_EXTRA.append((("i_matriz" + SUF, 289, 7, 11.0), dict(lente=15, alvo_xy=(9.5, 116.5), alvo_z=40.5, perto=4.5)))
    for pid_, (F0_, n_, sole_, *_) in PONTOS_PORTA.items():  # uma vista de frente, um pouco de lado, para cada porta
        az_ = math.degrees(math.atan2(n_[0], n_[1])) + 25
        VISTAS_EXTRA.append(((f"p_{pid_}{SUF}", az_, 22, 40), dict(lente=35, alvo_xy=tuple(F0_), alvo_z=sole_ + 4)))
    vista("capa", 18, 30, 1250, lente=50, res=(1280, 800), destino=SAIDA / "capa.jpg", alvo_xy=(-40, 30), alvo_z=30)  # do lado do rio
    if "--capa" not in sys.argv:
        vista("topo", 180, 89.9, 1500, orto=960, res=(1300, 800))
        vista("aereo_sul", 185, 40, 800, lente=50, alvo_xy=(-40, 20))      # como a 1.ª fotografia aérea
        vista("aereo_norte", 350, 38, 800, lente=50, alvo_xy=(-60, 60))    # do lado do rio, como a 2.ª
        vista("poente", 270, 28, 800, alvo_xy=(-150, 50))
        vista("nascente", 90, 28, 800, alvo_xy=(150, -50))
        for v_ in VISTAS_EXTRA:
            vista(*v_[0], **v_[1])
