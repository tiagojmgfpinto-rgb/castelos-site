"""Peniche: base comum das peças — geografia, LiDAR, malhas e exportação.

Coordenadas da cena: x para este, y para norte, z = altitude, em metros (1:1). O glTF converte para y para cima
(no visor, z é o sul). Tudo o que é partilhado pelos outros módulos (grupos, medidas, materiais) vive aqui.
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

AQUI = Path(__file__).resolve().parents[1]
RAIZ = AQUI.parents[2]
sys.path.insert(0, str(AQUI.parents[1]))  # pipeline/, para o kit comum
from kit.geometria import area, dentro, densificar, unit  # noqa: E402,F401

F = json.loads((AQUI / "dados" / "fontes.json").read_text())
CFG = json.loads((RAIZ / "src" / "data" / "maquetas" / "peniche.json").read_text())
SAIDA = RAIZ / "public" / "maquetas" / "peniche"
MEDIDAS = {}   # o que se mede ao construir: vai para dados/medidas.json (âncoras das placas do visor)
MATS = {}      # materiais por nome (materiais.py)
GRUPOS = {}    # vazios de cada grupo de peças

LAT0, LON0 = CFG["origem"]["lat"], CFG["origem"]["lon"]
KX = 111320 * math.cos(math.radians(LAT0))
KY = 110574
rng = np.random.default_rng(1557)
NIVEL = 0.4                       # cota do mar na maqueta
BASE_C, BASE_R = (-22.0, -6.0), 190.0  # base redonda: contém o bico NE, a fortaleza inteira e o passadiço
CONTORNO = shapely.Point(*BASE_C).buffer(BASE_R, quad_segs=60)


# ---------------------------------------------------------------- geografia

def ll(c):
    """Longitude e latitude -> metros da cena."""
    return np.array([(c[0] - LON0) * KX, (c[1] - LAT0) * KY])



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
MDT = LID["mdt"] / 100.0 + float(LID["base"])
MDS = LID["mds"] / 100.0 + float(LID["base"])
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


XG, YG = np.meshgrid(LXS, LYS)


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
    """Acumula vértices e faces, com o nome do material de cada face, para um objeto."""

    def __init__(self):
        self.v, self.f, self.m = [], [], []

    def face(self, pts, mat="cal"):
        b = len(self.v)
        self.v.extend([tuple(map(float, p)) for p in pts])
        self.f.append(list(range(b, b + len(pts))))
        self.m.append(mat)

    def prisma(self, base, z0, z1, mat="cal", topo=True, fundo=False, mat_topo=None):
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

    def caixa(self, c, u, largura, prof, z0, z1, mat="cal", fundo=False):
        """Caixa centrada em c, com eixo u (unitário) no plano, largura ao longo de u."""
        u = unit(np.asarray(u, float))
        w = np.array([-u[1], u[0]])
        c = np.asarray(c, float)
        hl, hp = largura / 2, prof / 2
        q = [c - u * hl - w * hp, c + u * hl - w * hp, c + u * hl + w * hp, c - u * hl + w * hp]
        self.prisma(q, z0, z1, mat, topo=True, fundo=fundo)

    def cilindro(self, c, r, z0, z1, mat="cal", k=12, topo=True, r1=None):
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

    def esfera(self, c, r, mat="cal", k=10, achata=1.0):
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

    def objeto(self, nome, elemento, grupo, uv=3.0, liso=False, recalc=True):
        """Fecha a malha num objeto do grupo dado. Os materiais das faces são nomes de MATS."""
        if not self.f:
            return None
        nomes = sorted(set(self.m))
        me = bpy.data.meshes.new(nome)
        me.from_pydata(self.v, [], self.f)
        me.update()
        for n in nomes:
            me.materials.append(MATS[n])
        me.polygons.foreach_set("material_index", [nomes.index(x) for x in self.m])
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.001)
        if recalc:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
        if liso:
            me.shade_smooth()
        ob = bpy.data.objects.new(nome, me)
        bpy.context.scene.collection.objects.link(ob)
        if elemento:
            ob["elemento"] = elemento
        ob.parent = GRUPOS[grupo]
        uv_mundo(ob, uv)
        return ob

    def coluna(self, aneis, mat, fechar=True):
        """Sólido feito de anéis com o mesmo número de pontos, de baixo para cima (corpos, talhas, volutas)."""
        k = len(aneis[0])
        for a, b in zip(aneis[:-1], aneis[1:]):
            for i in range(k):
                j = (i + 1) % k
                self.face([a[i], a[j], b[j], b[i]], mat)
        if fechar:
            self.face(aneis[0][::-1], mat)
            self.face(aneis[-1], mat)


def iniciar_cena(nome="Fortaleza_Peniche"):
    """Cena vazia, objeto-raiz com a origem e um vazio por grupo de peças."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    raiz = bpy.data.objects.new(nome, None)
    bpy.context.scene.collection.objects.link(raiz)
    raiz["origem_lat"], raiz["origem_lon"] = LAT0, LON0
    raiz["cota_zero"] = 0.0
    raiz["variante"], raiz["versao"] = CFG["variante"], CFG["versao"]
    for g in ["Terreno", "Muralhas", "Guaritas", "Portas", "Edificios", "Fortim", "Ponte", "Vila", "Vegetacao", "Rochedos"]:
        e = bpy.data.objects.new(g + "_grupo", None)
        bpy.context.scene.collection.objects.link(e)
        e.parent = raiz
        GRUPOS[g] = e
    return raiz


def ancora(x, y, z):
    """Ponto de uma placa no visor (x este, y cota, z sul)."""
    return [round(float(x), 1), round(float(z), 1), round(-float(y), 1)]


def arred(v):
    if isinstance(v, (float, np.floating)):
        return round(float(v), 2)
    if isinstance(v, (list, tuple, np.ndarray)):
        return [arred(x) for x in v]
    if isinstance(v, dict):
        return {k: arred(x) for k, x in v.items()}
    if isinstance(v, np.integer):
        return int(v)
    return v


# ---------------------------------------------------------------- linhas

def comprimentos(linha):
    """Distância acumulada ao longo de uma polilinha."""
    return np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.asarray(linha, float), axis=0).T))])


def ponto_em(linha, s):
    """Ponto e direção de uma polilinha à distância s do início."""
    linha = np.asarray(linha, float)
    ac = comprimentos(linha)
    i = int(np.clip(np.searchsorted(ac, s, side="right") - 1, 0, len(linha) - 2))
    t = unit(linha[i + 1] - linha[i])
    return linha[i] + t * (s - ac[i]), t


def lado_da_linha(px, py, linha, fechada=False):
    """Afastamento com sinal a uma polilinha (positivo à esquerda de quem a percorre) e o ponto mais próximo.
    Nas esquinas vale o troço de que o ponto está mais desviado, para o sinal não trocar."""
    px, py = np.asarray(px, float), np.asarray(py, float)
    pts = np.vstack([linha, linha[:1]]) if fechada else np.asarray(linha, float)
    best = np.full(px.shape, np.inf)
    perp = np.zeros(px.shape)
    qx, qy = np.zeros(px.shape), np.zeros(px.shape)
    for a, b in zip(pts[:-1], pts[1:]):
        d = b - a
        lg = np.hypot(*d)
        t = np.clip(((px - a[0]) * d[0] + (py - a[1]) * d[1]) / max(lg * lg, 1e-9), 0, 1)
        cx, cy = a[0] + t * d[0], a[1] + t * d[1]
        dd = np.hypot(px - cx, py - cy)
        pp = (d[0] * (py - a[1]) - d[1] * (px - a[0])) / lg
        m = (dd < best - 1e-6) | ((np.abs(dd - best) <= 1e-6) & (np.abs(pp) > np.abs(perp)))
        best[m], qx[m], qy[m], perp[m] = dd[m], cx[m], cy[m], pp[m]
    return np.where(perp >= 0, best, -best), qx, qy
