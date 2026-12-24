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
leva e onde há túneis, e faz a sua malha. As igrejas vêm de pecas/igrejas.py; enquanto esse módulo não está completo,
fica cada uma com a forma da 0.7, que está neste ficheiro.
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
from kit.materiais import MATS, material  # noqa: E402
from kit.arquitetura import Quadro, _vao_desloc, altura_telhado, barra, cupula, faixa_inclinada, oitavado, telhado_4aguas, telhado_generico  # noqa: E402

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
        bm = bmesh.new()
        bm.from_mesh(me)
        cam = bm.faces.layers.float_vector.new("fixa")
        bm.faces.ensure_lookup_table()
        for i, n_ in self.fixas.items():
            bm.faces[i][cam] = n_
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.002)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        for f_ in bm.faces:
            if (f_[cam].length_squared > 0.5 and f_.normal.dot(f_[cam]) < 0) or (nome == "Escarpas" and f_.normal.z < -0.7):      # nas escarpas nada olha para baixo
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
        if uv:
            if self.uv:
                me.uv_layers.active = me.uv_layers.new(name="UVMap")
            uv_mundo(ob, uv)
        return ob



# ---------------------------------------------------------------- igrejas e estátua
# Medidas tiradas do MDS de 50 cm (cumeeiras, torres, pegadas) e pormenores das fotografias cedidas.
# Cada igreja tem um referencial Quadro na fachada principal: s ao longo da fachada, d para fora; o
# corpo da igreja fica em d < 0.

CAL, CAN, TEL, SOM, MAD, FER, BRO, VID, LOU, LIS, FEV = range(11)
MAT_IGR = ["cal", "cantaria", "telha", "sombra", "madeira_verde", "ferro", "bronze", "vidro", "lousa", "cantaria_lisa", "ferro_verde"]


def cruz(Q, s, z, d, alt=1.2, mat=FER, esp=0.08):
    """Cruz latina de remate (ferro ou granito)."""
    Q.bloco(s - esp / 2, s + esp / 2, z, z + alt, d - esp / 2, d + esp / 2, mat)
    Q.bloco(s - alt * 0.3, s + alt * 0.3, z + alt * 0.62, z + alt * 0.62 + esp, d - esp / 2, d + esp / 2, mat)


def pinaculo(Q, s, z, d, esc=1.0, mat=CAN, tipo="bola"):
    """Pináculo de granito: plinto, dado, e bola (ou agulha piramidal)."""
    Q.bloco(s - 0.28 * esc, s + 0.28 * esc, z, z + 0.12 * esc, d - 0.28 * esc, d + 0.28 * esc, mat)
    Q.bloco(s - 0.2 * esc, s + 0.2 * esc, z + 0.12 * esc, z + 0.55 * esc, d - 0.2 * esc, d + 0.2 * esc, mat)
    Q.bloco(s - 0.25 * esc, s + 0.25 * esc, z + 0.55 * esc, z + 0.63 * esc, d - 0.25 * esc, d + 0.25 * esc, mat)
    if tipo == "bola":
        Q.esfera(s, z + 0.84 * esc, d, 0.21 * esc, mat)
        Q.m.cilindro(Q.p(s, 0, d)[:2], 0.03 * esc, z + 1.04 * esc, z + 1.25 * esc, mat, k=6, r1=0.005)
    else:
        piramide(Q.m, Q.p(s, 0, d)[:2], Q.t, 0.36 * esc, z + 0.63 * esc, z + 1.45 * esc, mat)
        Q.esfera(s, z + 1.5 * esc, d, 0.07 * esc, mat)


def piramide(m, c, u, lado, z0, z1, mat, lado1=0.0):
    """Pirâmide (ou tronco) de base quadrada alinhada com u."""
    u = unit(np.asarray(u, float))
    w = np.array([-u[1], u[0]])
    c = np.asarray(c, float)
    b = [c + (u * a + w * b_) * lado / 2 for a, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    t = [c + (u * a + w * b_) * lado1 / 2 for a, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for i in range(4):
        j = (i + 1) % 4
        if lado1 > 0.01:
            m.face([(*b[i], z0), (*b[j], z0), (*t[j], z1), (*t[i], z1)], mat)
        else:
            m.face([(*b[i], z0), (*b[j], z0), (*c, z1)], mat)
    if lado1 > 0.01:
        m.face([(*p, z1) for p in t], mat)


def corpo(Q, L, W, z0, ze, inc=30.0, mw=CAL, mr=TEL, beiral=0.32, cachorros=False, cunhais=True,
          cornija_frente=True, soco=True, d_ini=0.0):
    """Corpo de nave ou capela-mor: paredes com empena, cunhais e cornijas de granito, soco, telhado de
    duas águas com beiral e (opcional) cachorrada de modilhões sob as cornijas (românico)."""
    tg = math.tan(_ang(inc))
    zr = ze + W / 2 * tg
    a, b = d_ini - L, d_ini
    Q.placa([(-W / 2, z0 - 1.5), (W / 2, z0 - 1.5), (W / 2, ze), (0, zr), (-W / 2, ze)], a, b, mw)
    if soco:
        Q.bloco(-W / 2 - 0.07, W / 2 + 0.07, z0 - 1.5, z0 + 0.5, a - 0.07, b + 0.07, CAN)
    if cunhais:
        for sg in (-1, 1):
            for dd in (a, b):
                ss = sorted((sg * (W / 2 - 0.55), sg * (W / 2 + 0.08)))
                d_ = sorted((dd + (0.55 if dd == a else -0.55), dd + (-0.08 if dd == a else 0.08)))
                Q.bloco(ss[0], ss[1], z0 + 0.5, ze, d_[0], d_[1], CAN)
    # cornijas laterais em dois ressaltos
    for sg in (-1, 1):
        s1 = sorted((sg * (W / 2 - 0.05), sg * (W / 2 + 0.2)))
        Q.bloco(s1[0], s1[1], ze - 0.24, ze - 0.06, a - 0.12, b + 0.12, CAN)
        s2 = sorted((sg * (W / 2 - 0.05), sg * (W / 2 + 0.3)))
        Q.bloco(s2[0], s2[1], ze - 0.06, ze + 0.05, a - 0.18, b + 0.18, CAN)
        if cachorros:
            for dd in np.arange(a + 0.5, b - 0.3, 0.75):
                s3 = sorted((sg * W / 2, sg * (W / 2 + 0.24)))
                Q.bloco(s3[0], s3[1], ze - 0.52, ze - 0.24, dd - 0.1, dd + 0.1, CAN)
    # telhado de duas águas
    e = 0.16
    zb = ze + 0.05 - beiral * tg
    Q.placa([(-W / 2 - beiral, zb), (0, zr + 0.06), (W / 2 + beiral, zb), (W / 2 + beiral, zb + e),
             (0, zr + 0.06 + e / math.cos(_ang(inc))), (-W / 2 - beiral, zb + e)], a - 0.05, b - 0.05, mr)
    # cumeeira (fiada de telhões)
    Q.bloco(-0.12, 0.12, zr + 0.06 + e, zr + 0.06 + e + 0.12, a - 0.05, b - 0.05, mr)
    # cornijas das empenas (granito, por cima do telhado)
    for dd, sg in ((b, 1), (a, -1)):
        if dd == b and not cornija_frente:
            continue
        d0, d1 = (dd - 0.12, dd + 0.14) if sg > 0 else (dd - 0.14, dd + 0.12)
        faixa_inclinada(Q, [(-W / 2 - 0.18, ze - 0.05), (0, zr), (W / 2 + 0.18, ze - 0.05)], 0.38, d0, d1, CAN)
        if cachorros:
            for s_ in np.arange(-W / 2 + 0.5, W / 2 - 0.4, 0.7):
                zz = zr - abs(s_) * tg
                d2 = (dd, dd + 0.22) if sg > 0 else (dd - 0.22, dd)
                Q.bloco(s_ - 0.09, s_ + 0.09, zz - 0.32, zz - 0.05, d2[0], d2[1], CAN)
    return zr


def janela(Q, s0, z0, w, h, arco=True, mat_vidro=VID, moldura=0.18, d=0.0, grade=False):
    """Janela com moldura de cantaria saliente (arco pleno ou verga reta) e caixilho escuro."""
    hn = h - (w / 2 if arco else 0)
    Q.vao(w, z0, hn, d + 0.012, mat_vidro, reto=not arco)
    for sg in (-1, 1):
        ss = sorted((s0 + sg * w / 2, s0 + sg * (w / 2 + moldura)))
        Q.bloco(ss[0], ss[1], z0, z0 + hn, d, d + 0.07, CAN)
    Q.bloco(s0 - w / 2 - moldura - 0.06, s0 + w / 2 + moldura + 0.06, z0 - 0.14, z0, d, d + 0.12, CAN)  # peitoril
    if arco:
        Q.arco_sz(s0, w / 2, w / 2 + moldura, z0 + hn, d, d + 0.07, CAN, k=10, aduelas=True)
    else:
        Q.bloco(s0 - w / 2 - moldura, s0 + w / 2 + moldura, z0 + hn, z0 + hn + moldura + 0.04, d, d + 0.07, CAN)
    if grade:
        for k in range(1, 4):
            ss = s0 - w / 2 + w * k / 4
            Q.bloco(ss - 0.015, ss + 0.015, z0, z0 + hn, d + 0.02, d + 0.04, FER)


def porta_igreja(Q, s0, z0, w, hn, moldura=0.3, arco=True, d=0.0, folhas=MAD):
    """Porta com moldura de cantaria (arco pleno ou verga reta) e folhas de madeira verde almofadadas."""
    _vao_desloc(Q, s0, w, z0, hn, d + 0.012, folhas, reto=not arco)
    for k in (-1, 1):  # almofadas das folhas
        for zz in (z0 + 0.3, z0 + hn * 0.55):
            sa = s0 + k * w / 4
            Q.bloco(sa - w / 4 + 0.12, sa + w / 4 - 0.12, zz, zz + hn * 0.35, d + 0.012, d + 0.04, folhas)
    for sg in (-1, 1):
        ss = sorted((s0 + sg * w / 2, s0 + sg * (w / 2 + moldura)))
        Q.bloco(ss[0], ss[1], z0, z0 + hn, d, d + 0.1, CAN)
    if arco:
        Q.arco_sz(s0, w / 2, w / 2 + moldura, z0 + hn, d, d + 0.1, CAN, k=12, aduelas=True)
    else:
        Q.bloco(s0 - w / 2 - moldura, s0 + w / 2 + moldura, z0 + hn, z0 + hn + moldura, d, d + 0.1, CAN)


def portal_arquivoltas(Q, s0, z0, w, hn, n=3, passo=0.24, prof=0.5):
    """Portal românico (Santa Maria dos Anjos): arquivoltas de volta perfeita em degrau, cada uma sobre
    colunelos com capitel e base, tímpano liso e porta de madeira; num corpo ligeiramente saliente."""
    R = w / 2 + (n + 1) * passo
    # corpo saliente do portal, com remate em cornija
    for sg in (-1, 1):
        ss = sorted((s0 + sg * R, s0 + sg * (R + 0.45)))
        Q.bloco(ss[0], ss[1], z0, z0 + hn + R + 0.5, 0, prof, CAN)
    Q.bloco(s0 - R - 0.45, s0 + R + 0.45, z0 + hn + R, z0 + hn + R + 0.5, 0, prof, CAN)
    Q.bloco(s0 - R - 0.55, s0 + R + 0.55, z0 + hn + R + 0.5, z0 + hn + R + 0.68, 0, prof + 0.1, CAN)
    for i in range(n + 1):
        r0 = w / 2 + i * passo
        di = prof * (i + 1) / (n + 1)
        for sg in (-1, 1):
            ss = sorted((s0 + sg * r0, s0 + sg * (r0 + passo)))
            Q.bloco(ss[0], ss[1], z0, z0 + hn, 0, di, CAN)
        Q.arco_sz(s0, r0, r0 + passo, z0 + hn, 0, di, CAN, k=14, aduelas=True)
        # tímpano: ocupa por dentro da primeira arquivolta
        if i == 0:
            continue
        # o espaço entre o degrau i e o i-1, em planta, recebe um colunelo
        for sg in (-1, 1):
            sc = s0 + sg * (r0 + 0.02)
            c = Q.p(sc, 0, prof * i / (n + 1) + 0.1)[:2]
            Q.m.cilindro(c, 0.095, z0 + 0.35, z0 + hn - 0.3, CAN, k=8)
            Q.bloco(sc - 0.15, sc + 0.15, z0, z0 + 0.35, prof * i / (n + 1) - 0.05, prof * i / (n + 1) + 0.25, CAN)
            Q.bloco(sc - 0.17, sc + 0.17, z0 + hn - 0.3, z0 + hn, prof * i / (n + 1) - 0.07, prof * i / (n + 1) + 0.27, CAN)
    # porta e tímpano
    _vao_desloc(Q, s0, w, z0, hn - 0.15, 0.012, MAD, reto=True)
    Q.bloco(s0 - w / 2, s0 + w / 2, z0 + hn - 0.2, z0 + hn, 0.0, 0.08, CAN)  # lintel
    tp = [(s0 + w / 2 * math.cos(math.pi * k / 12), z0 + hn + w / 2 * math.sin(math.pi * k / 12)) for k in range(13)]
    Q.placa(tp, 0.0, 0.05, CAN)
    Q.bloco(s0 - R - 0.8, s0 + R + 0.8, z0 - 0.18, z0, -0.1, prof + 0.9, CAN)  # degrau


def rosacea(Q, s0, zc, r, d=0.0, raios=8):
    """Rosácea (Misericórdia): anel moldurado de granito, vitral escuro e raios de pedra."""
    k = 24
    Q.m.face([Q.p(s0 + r * math.cos(2 * math.pi * i / k), zc + r * math.sin(2 * math.pi * i / k), d + 0.012) for i in range(k)], VID)
    Q.arco_sz(s0, r, r + 0.22, zc, d, d + 0.12, CAN, a0=0, a1=2 * math.pi, k=k)
    Q.arco_sz(s0, r + 0.22, r + 0.32, zc, d, d + 0.06, CAN, a0=0, a1=2 * math.pi, k=k)
    Q.arco_sz(s0, 0.0, r * 0.18, zc, d, d + 0.08, CAN, a0=0, a1=2 * math.pi, k=10)
    for i in range(raios):
        t = 2 * math.pi * i / raios
        c, s_ = math.cos(t), math.sin(t)
        e = 0.035
        p0, p1 = r * 0.18, r
        Q.placa([(s0 + c * p0 - s_ * e, zc + s_ * p0 + c * e), (s0 + c * p1 - s_ * e, zc + s_ * p1 + c * e),
                 (s0 + c * p1 + s_ * e, zc + s_ * p1 - c * e), (s0 + c * p0 + s_ * e, zc + s_ * p0 - c * e)], d, d + 0.06, CAN)


def sino(m, c, z, r=0.32, mat=BRO):
    """Sino de bronze (sino, cabeça e jugo)."""
    m.cilindro(c, r, z, z + r * 0.35, mat, k=12, r1=r * 0.8)
    m.cilindro(c, r * 0.8, z + r * 0.35, z + r * 1.2, mat, k=12, r1=r * 0.5)
    m.esfera((c[0], c[1], z + r * 1.2), r * 0.5, mat, k=10, achata=0.6)


def torre(m, c, u, lado, z0, zcorpo, zsino, estilo, mw=CAL, faces_janela=(), zjanela=None, oculo=None):
    """Torre sineira: corpo caiado com cunhais de granito, cornija, sineira aberta com um arco por face e
    sino, cornija de remate e cobertura (agulha de pedra, agulha oitavada com pináculos, ou cúpula)."""
    u = unit(np.asarray(u, float))
    w = np.array([-u[1], u[0]])
    c = np.asarray(c, float)
    h = lado / 2
    m.caixa(c, u, lado, lado, z0 - 1.5, zcorpo, mw)
    m.caixa(c, u, lado + 0.14, lado + 0.14, z0 - 1.5, z0 + 0.9, CAN)  # soco
    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):  # cunhais
        cc = c + (u * a + w * b) * (h - 0.25)
        m.caixa(cc, u, 0.66, 0.66, z0 + 0.9, zsino, CAN)
    faces = [(u, w), (-u, -w), (w, -u), (-w, u)]
    QS = [Quadro(m, c + n_ * h, n_) for n_, _ in faces]
    for i, Qf in enumerate(QS):
        if i in faces_janela and zjanela is not None:
            janela(Qf, 0.0, zjanela, 0.5, 1.0, arco=False, mat_vidro=SOM)
    if oculo is not None:  # óculo (mostrador) numa face
        rosacea(QS[oculo[0]], 0.0, oculo[1], 0.42, raios=0)
    # cornija entre o corpo e a sineira
    m.caixa(c, u, lado + 0.3, lado + 0.3, zcorpo - 0.25, zcorpo, CAN)
    m.caixa(c, u, lado + 0.44, lado + 0.44, zcorpo, zcorpo + 0.16, CAN)
    # sineira oca: quatro pilares de canto, peitoris, arcos e piso
    za = zcorpo + 0.16
    wv = lado - 1.5  # largura do vão
    hn = (zsino - za) - wv / 2 - 0.55
    m.caixa(c, u, lado - 0.2, lado - 0.2, za - 0.2, za + 0.02, SOM)
    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        cc = c + (u * a + w * b) * (h - 0.375)
        m.caixa(cc, u, 0.75, 0.75, za, zsino, mw)
    for Qf in QS:
        Qf.bloco(-wv / 2, wv / 2, za, za + 0.75, -0.6, 0.0, mw)  # peitoril
        Qf.bloco(-wv / 2 - 0.05, wv / 2 + 0.05, za + 0.75, za + 0.85, -0.65, 0.05, CAN)
        top = [(wv / 2, za + hn), (wv / 2, zsino), (-wv / 2, zsino), (-wv / 2, za + hn)]
        top += [(wv / 2 * math.cos(math.pi - math.pi * k / 12), za + hn + wv / 2 * math.sin(math.pi - math.pi * k / 12)) for k in range(1, 12)]
        Qf.placa(top, -0.6, 0.0, mw)
        Qf.arco_sz(0.0, wv / 2, wv / 2 + 0.2, za + hn, 0.0, 0.07, CAN, k=12, aduelas=True)
        for sg in (-1, 1):
            ss = sorted((sg * wv / 2, sg * (wv / 2 + 0.2)))
            Qf.bloco(ss[0], ss[1], za + 0.85, za + hn, 0.0, 0.07, CAN)
        Qf.bloco(-wv / 2 - 0.25, wv / 2 + 0.25, za + hn - 0.14, za + hn, 0.0, 0.1, CAN)  # impostas
    m.caixa(c, u, lado - 1.4, lado - 1.4, zsino - 0.3, zsino, mw)  # tecto da sineira
    sino(m, c + u * 0.45, za + 0.95, r=0.4)
    sino(m, c - u * 0.5, za + 1.15, r=0.3)
    Qs = Quadro(m, c, u)
    Qs.bloco(-0.04, 0.04, za + 1.6, zsino - 0.3, -h + 0.4, h - 0.4, MAD)  # jugo de madeira
    # cornija de remate
    m.caixa(c, u, lado + 0.3, lado + 0.3, zsino, zsino + 0.22, CAN)
    m.caixa(c, u, lado + 0.5, lado + 0.5, zsino + 0.22, zsino + 0.4, CAN)
    zt = zsino + 0.4
    if estilo == "agulha_pedra":  # Misericórdia: cachorrada de remate e agulha piramidal alta
        for Qf in QS:
            for s_ in np.linspace(-h + 0.25, h - 0.25, 6):
                Qf.bloco(s_ - 0.12, s_ + 0.12, zsino - 0.45, zsino, 0.0, 0.26, CAN)
            Qf.bloco(-h - 0.25, h + 0.25, zt, zt + 0.35, 0.0, 0.25, CAN)  # platibanda
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            cc = c + (u * a + w * b) * (h + 0.05)
            Qc = Quadro(m, cc, u)
            pinaculo(Qc, 0, zt, 0, esc=0.7, tipo="agulha")
        piramide(m, c, u, lado - 0.3, zt, zt + 0.25, CAN, lado1=lado - 0.5)
        piramide(m, c, u, lado - 0.5, zt + 0.25, zt + 5.0, CAN)
        m.esfera((c[0], c[1], zt + 5.05), 0.14, CAN)
        return zt + 5.2
    if estilo == "agulha_pinaculos":  # Santa Maria dos Anjos: pináculos nos cantos e agulha oitavada curta
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            cc = c + (u * a + w * b) * (h - 0.1)
            pinaculo(Quadro(m, cc, u), 0, zt, 0, esc=0.95, tipo="bola")
        oitavado(m, c, lado * 0.32, lado * 0.26, zt, zt + 0.5, CAN)
        oitavado(m, c, lado * 0.24, 0.0, zt + 0.5, zt + 2.6, CAN)
        m.esfera((c[0], c[1], zt + 2.75), 0.18, CAN)
        cruz(Qs, 0, zt + 2.9, 0, alt=1.2, mat=FER, esp=0.06)
        return zt + 4.1
    if estilo == "cupula":  # Santo Estêvão: balaustrada, pináculos, tambor oitavado, cúpula, lanterna e cruz
        for Qf in QS:
            Qf.bloco(-h - 0.2, h + 0.2, zt, zt + 0.12, -0.2, 0.2, CAN)
            for s_ in np.arange(-h + 0.3, h - 0.2, 0.32):
                Qf.m.cilindro(Qf.p(s_, 0, 0.0)[:2], 0.07, zt + 0.12, zt + 0.72, CAN, k=6)
            Qf.bloco(-h - 0.2, h + 0.2, zt + 0.72, zt + 0.86, -0.2, 0.2, CAN)
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            cc = c + (u * a + w * b) * (h + 0.05)
            pinaculo(Quadro(m, cc, u), 0, zt + 0.86, 0, esc=1.1, tipo="bola")
        r = lado * 0.36
        oitavado(m, c, r, r, zt, zt + 1.5, CAL)
        oitavado(m, c, r + 0.1, r + 0.1, zt + 1.5, zt + 1.7, CAN)
        cupula(m, c, r + 0.05, zt + 1.7, CAN, alt=r * 1.05)
        zl = zt + 1.7 + r * 1.05
        oitavado(m, c, 0.32, 0.32, zl - 0.05, zl + 0.65, CAN)
        cupula(m, c, 0.36, zl + 0.65, CAN, k=8, aneis=3, alt=0.3)
        m.esfera((c[0], c[1], zl + 1.05), 0.12, CAN)
        cruz(Qs, 0, zl + 1.15, 0, alt=1.3, mat=FER, esp=0.07)
        return zl + 2.45
    if estilo == "coroa_ferro":  # Santo Estêvão (fotografia): pináculos de chama, cupulim e coroa de ferro
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            cc = c + (u * a + w * b) * (h - 0.05)
            pinaculo(Quadro(m, cc, u), 0, zt, 0, esc=1.0, tipo="agulha")
        m.caixa(c, u, lado * 0.55, lado * 0.55, zt, zt + 0.55, CAN)
        m.caixa(c, u, lado * 0.62, lado * 0.62, zt + 0.55, zt + 0.68, CAN)
        cupula(m, c, lado * 0.27, zt + 0.68, CAN, k=12, aneis=4, alt=0.6)
        zf = zt + 1.25
        anel = [np.array([c[0] + 0.55 * math.cos(t_), c[1] + 0.55 * math.sin(t_)]) for t_ in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
        topo_ = np.array([c[0], c[1], zf + 2.0])
        for p_ in anel:  # oito barras curvas que se juntam em cima
            p1 = np.array([*(c + (p_ - c) * 1.25), zf + 0.8])
            barra(m, [*p_, zf], p1, 0.03, FER)
            barra(m, p1, topo_, 0.03, FER)
        for zz, rr in ((zf, 0.55), (zf + 0.8, 0.69)):
            pts_ = [np.array([c[0] + rr * math.cos(t_), c[1] + rr * math.sin(t_), zz]) for t_ in np.linspace(0, 2 * math.pi, 9)]
            for p0_, p1_ in zip(pts_[:-1], pts_[1:]):
                barra(m, p0_, p1_, 0.025, FER)
        m.esfera(tuple(topo_ + [0, 0, 0.12]), 0.13, FER)
        barra(m, topo_ + [0, 0, 0.2], topo_ + [0, 0, 1.3], 0.03, FER)
        barra(m, topo_ + [*(w * -0.3), 0.95], topo_ + [*(w * 0.3), 0.95], 0.025, FER)
        return zf + 3.3
    return zt


def igreja_anjos(m):
    """Igreja de Santa Maria dos Anjos (românica, granito): fachada a poente com portal de arquivoltas,
    torre a sudoeste caiada com cunhais, cachorrada sob as cornijas, capela-mor mais baixa a nascente."""
    g = 64.9 - ZREF
    Q = Quadro(m, (17.2, 263.0), (-1.0, 0.0))
    corpo(Q, 17.8, 8.8, g, 72.75 - ZREF, inc=30, mw=CAN, cachorros=True)
    Qc = Quadro(m, (35.0, 263.0), (-1.0, 0.0))
    corpo(Qc, 6.2, 6.6, g, 70.5 - ZREF, inc=30, mw=CAN, cachorros=True, cornija_frente=False)
    portal_arquivoltas(Q, 0.8, g, 1.7, 2.5, n=3)
    janela(Q, 2.4, g + 5.6, 0.5, 0.7, arco=False, mat_vidro=SOM, grade=True)  # fresta com grade (fotografia)
    cruz(Q, 0, 72.75 - ZREF + 4.4 * math.tan(_ang(30)) + 0.35, 0.0, alt=1.3, mat=CAN, esp=0.16)
    # frestas na nave (lado sul)
    Qs = Quadro(m, (26.0, 258.6), (0.0, -1.0))
    for s_ in (-4.0, 0.5, 5.0):
        janela(Qs, s_, g + 4.2, 0.35, 1.3, arco=True, mat_vidro=SOM, moldura=0.14)
    torre(m, (18.2, 256.3), (-1.0, 0.0), 4.4, g, g + 11.3, g + 15.3, "agulha_pinaculos", faces_janela=(0, 2), zjanela=g + 8.0)
    return [[15.6, 253.7], [41.6, 253.7], [41.6, 268.0], [15.6, 268.0]]


def igreja_misericordia(m):
    """Igreja da Misericórdia (caiada, cunhais de granito): fachada a poente com rosácea e porta de arco,
    torre a noroeste com cachorrada e agulha de pedra, portal lateral a sul com o relevo da Misericórdia
    num nicho, sacristia mais baixa a nascente (fotografias)."""
    g = 63.9 - ZREF
    ze = 72.6 - ZREF
    Q = Quadro(m, (3.0, 272.0), (-1.0, 0.0))
    corpo(Q, 14.0, 6.8, g, ze, inc=30, cachorros=True)
    Qa = Quadro(m, (17.0, 272.0), (-1.0, 0.0))
    corpo(Qa, 6.5, 6.0, g, 70.0 - ZREF, inc=30, cornija_frente=False)
    porta_igreja(Q, 0.0, g + 0.5, 1.6, 2.5, arco=True)
    # Adro levantado a toda a largura da fachada e da torre (revisão do perito, 16 nov.; foto do Tiago ef877601 e Street
    # View 03/2021): muro de granito de c. 1 m sobre a rua, ao nível da soleira, com gradeamento de ferro verde de 1,0 m
    # (barras verticais a cada 0,12 m, corrimão e rodapé) à beira. Antes eram dois degraus soltos sobre uma rampa.
    za = g + 0.5
    Q.bloco(-3.6, 7.1, g - 1.6, za, 0.0, 1.9, CAN)
    Q.bloco(-3.7, 7.2, za - 0.04, za + 0.06, 1.75, 1.98, CAN)  # capeamento
    s_gr = np.arange(-3.55, 7.06, 0.12)
    for s_ in s_gr:
        barra(m, Q.p(s_, za + 0.06, 1.86), Q.p(s_, za + 1.0, 1.86), 0.009, FEV)
    for s_ in np.arange(-3.55, 7.06, 2.12):
        barra(m, Q.p(s_, za + 0.06, 1.86), Q.p(s_, za + 1.05, 1.86), 0.03, FEV)
    for h_ in (0.12, 0.95):
        barra(m, Q.p(-3.55, za + h_, 1.86), Q.p(7.05, za + h_, 1.86), 0.025 if h_ > 0.5 else 0.018, FEV)
    rosacea(Q, 0.0, g + 6.7, 0.85)
    cruz(Q, 0, ze + 3.4 * math.tan(_ang(30)) + 0.35, 0.0, alt=1.2, mat=CAN, esp=0.14)
    # portal lateral (sul): retábulo de granito com relevo num nicho, pináculos e cruz
    Ql = Quadro(m, (10.0, 268.6), (0.0, -1.0))
    porta_igreja(Ql, 0.0, g + 0.3, 1.5, 2.9, arco=False, moldura=0.28)
    for sg in (-1, 1):
        Ql.bloco(sg * 1.25 - 0.22, sg * 1.25 + 0.22, g + 0.3, g + 3.8, 0.0, 0.22, CAN)  # pilastras
    Ql.bloco(-1.6, 1.6, g + 3.8, g + 4.15, 0.0, 0.3, CAN)  # entablamento
    Ql.bloco(-0.85, 0.85, g + 4.15, g + 6.3, 0.0, 0.16, CAN)  # moldura do nicho
    _vao_desloc(Ql, 0.0, 1.05, g + 4.35, 1.1, 0.165, SOM)
    Ql.placa([(-0.4, g + 4.4), (0.4, g + 4.4), (0.3, g + 5.3), (0.0, g + 5.6), (-0.3, g + 5.3)], 0.12, 0.3, LIS)  # relevo
    Ql.esfera(0.0, g + 5.75, 0.24, 0.15, LIS)
    Ql.arco_sz(0.0, 0.85, 1.1, g + 6.3, 0.0, 0.2, CAN, k=12)  # frontão curvo
    Ql.bloco(-1.1, 1.1, g + 6.15, g + 6.32, 0.0, 0.24, CAN)
    for sg in (-1, 1):
        pinaculo(Ql, sg * 1.35, g + 4.15, 0.16, esc=0.8, tipo="agulha")
    cruz(Ql, 0.0, g + 7.4, 0.1, alt=1.1, mat=CAN, esp=0.13)
    janela(Ql, -4.4, g + 2.4, 0.7, 1.4, arco=False, mat_vidro=VID, grade=True)
    torre(m, (4.8, 277.2), (-1.0, 0.0), 3.6, g, g + 9.6, g + 12.6, "agulha_pedra", faces_janela=(0,), zjanela=g + 6.4)
    return [[1.8, 268.0], [24.0, 268.0], [24.0, 279.6], [1.8, 279.6]]


def igreja_estevao(m):
    """Igreja Matriz de Santo Estêvão (fotografias da fachada e da Rua de São Francisco): fachada a poente
    caiada, com quatro pilastras de granito, entablamento, frontão triangular sobre o tramo central com
    cruz, pináculos de chama, portal de verga reta com frontão, três janelas de arco por cima, janelas
    nos tramos laterais e escadaria; torre a sul caiada com cunhais, óculo, sineira, pináculos e coroa de
    ferro; nave alta com corpos laterais mais baixos (pegada do OSM, cumeeiras do MDS)."""
    g = 69.3 - ZREF
    ze = 80.3 - ZREF
    W = 13.4
    F = 0.6  # espessura da fachada, que se ergue à frente da empena da nave
    Q = Quadro(m, (83.0, 155.2), (-1.0, 0.0))
    corpo(Q, 21.4, W, g, ze, inc=31, cornija_frente=False, d_ini=-F)
    Qc = Quadro(m, (105.0, 155.0), (-1.0, 0.0))
    corpo(Qc, 7.0, 9.6, g, 79.6 - ZREF, inc=30, cornija_frente=False)
    Qn = Quadro(m, (88.0, 165.5), (-1.0, 0.0))  # corpos a norte (sacristia e capelas)
    corpo(Qn, 21.0, 6.0, g, 75.2 - ZREF, inc=26)
    Qs_ = Quadro(m, (97.5, 144.6), (-1.0, 0.0))  # corpo a sul, a nascente da torre
    corpo(Qs_, 9.0, 5.6, g, 75.0 - ZREF, inc=26)
    # fachada: pano caiado com o frontão sobre o tramo central (metade da largura)
    wp = W / 4 + 0.35
    hp = wp * 0.62
    Q.placa([(-W / 2, g - 1.5), (W / 2, g - 1.5), (W / 2, ze), (wp, ze), (0.0, ze + hp), (-wp, ze)], -F, 0.0, CAL)
    Q.bloco(-W / 2 - 0.08, W / 2 + 0.08, g - 1.5, g + 0.55, -F, 0.12, CAN)  # soco
    for s_ in (-W / 2 + 0.4, -W / 4, W / 4, W / 2 - 0.4):  # pilastras gigantes
        Q.bloco(s_ - 0.42, s_ + 0.42, g + 0.55, ze - 1.0, 0.0, 0.22, CAN)
        Q.bloco(s_ - 0.52, s_ + 0.52, g + 0.2, g + 0.75, 0.0, 0.32, CAN)  # base
        Q.bloco(s_ - 0.52, s_ + 0.52, ze - 1.25, ze - 1.0, 0.0, 0.3, CAN)  # capitel
        Q.bloco(s_ - 0.47, s_ + 0.47, ze - 1.4, ze - 1.25, 0.0, 0.26, CAN)
    Q.bloco(-W / 2 - 0.1, W / 2 + 0.1, ze - 1.0, ze - 0.35, 0.0, 0.26, CAN)  # arquitrave e friso
    Q.bloco(-W / 2 - 0.3, W / 2 + 0.3, ze - 0.35, ze, 0.0, 0.48, CAN)  # cornija
    faixa_inclinada(Q, [(-wp - 0.3, ze - 0.05), (0, ze + hp + 0.05), (wp + 0.3, ze - 0.05)], 0.4, -0.05, 0.48, CAN)
    janela(Q, 0.0, ze + 0.45, 0.6, 0.6, arco=False, mat_vidro=SOM, moldura=0.14)  # postigo do tímpano
    cruz(Q, 0.0, ze + hp + 0.4, 0.1, alt=1.5, mat=CAN, esp=0.17)
    Q.bloco(-0.3, 0.3, ze + hp + 0.1, ze + hp + 0.45, -0.1, 0.3, CAN)
    for s_ in (-W / 2 + 0.4, -wp, wp, W / 2 - 0.4):  # pináculos de chama
        pinaculo(Q, s_, ze, 0.2, esc=1.15, tipo="agulha")
    # tramo central: portal com frontão e três janelas de arco
    porta_igreja(Q, 0.0, g + 0.7, 1.8, 3.3, arco=False, moldura=0.32)
    Q.bloco(-1.5, 1.5, g + 4.32, g + 4.55, 0.0, 0.38, CAN)
    faixa_inclinada(Q, [(-1.6, g + 4.55), (0.0, g + 5.3), (1.6, g + 4.55)], 0.2, 0.0, 0.38, CAN)
    janela(Q, 0.0, g + 6.0, 1.15, 2.3, arco=True, mat_vidro=VID, moldura=0.26, grade=True)
    for sg in (-1, 1):
        janela(Q, sg * 1.95, g + 6.3, 0.75, 1.65, arco=True, mat_vidro=VID, moldura=0.2, grade=True)
        # tramos laterais: janela baixa e janela quadrada alta, de molduras de granito
        janela(Q, sg * 4.95, g + 2.3, 0.75, 1.1, arco=False, mat_vidro=VID, moldura=0.2, grade=True)
        janela(Q, sg * 4.95, g + 6.6, 0.85, 0.95, arco=False, mat_vidro=VID, moldura=0.2, grade=True)
    # escadaria e adro
    for k_ in range(5):
        Q.bloco(-W / 2 - 0.4, W / 2 + 0.4, g - 1.0, g - 0.15 + 0.17 * (k_ + 1), 0.0, 3.0 - 0.38 * k_, CAN)
    # janelas altas da nave (sul), acima dos corpos laterais
    Qs = Quadro(m, (94.5, 148.5), (0.0, -1.0))
    for s_ in (-9.0, -4.0, 5.5):
        janela(Qs, s_, g + 7.4, 0.9, 1.6, arco=True, mat_vidro=VID)
    torre(m, (93.2, 145.5), (-1.0, 0.0), 4.4, g, g + 12.2, g + 16.0, "coroa_ferro", faces_janela=(2,), zjanela=g + 6.0,
          oculo=(0, g + 10.6))
    return [[81.0, 141.0], [113.0, 141.0], [113.0, 172.0], [81.0, 172.0]]


def capela_bom_jesus(m):
    """Capela do Bom Jesus (fotografia): caiada, com largas pilastras de granito nos cunhais, cornijas e
    empena de granito com bolas sobre plintos nos cantos e cruz lavrada no vértice; portal de arco com
    pilastras, entablamento e frontão interrompido de enrolamentos, que sobe numa janela emoldurada com
    remate curvo; janelas de granito nas fachadas lateral e principal; capela-mor mais baixa a noroeste."""
    g = 73.3 - ZREF
    ze = 81.0 - ZREF
    W = 8.5
    u = unit(np.array([0.91, -0.41]))
    F = np.array([16.4, -207.6])
    Q = Quadro(m, F, u)
    zr = corpo(Q, 13.0, W, g, ze, inc=30, mr=LOU, cornija_frente=False)
    Qc = Quadro(m, F - u * 13.0, u)
    corpo(Qc, 5.5, 6.5, g, 79.1 - ZREF, inc=30, mr=LOU, cornija_frente=False)
    tg = math.tan(_ang(30))
    # pilastras largas nos cunhais e cornija da empena
    for sg in (-1, 1):
        ss = sorted((sg * (W / 2 - 0.85), sg * (W / 2 + 0.12)))
        Q.bloco(ss[0], ss[1], g, ze - 0.3, 0.0, 0.25, CAN)
        Q.bloco(ss[0] - 0.05, ss[1] + 0.05, ze - 0.55, ze - 0.3, 0.0, 0.32, CAN)
    Q.bloco(-W / 2 - 0.25, W / 2 + 0.25, ze - 0.3, ze + 0.1, 0.0, 0.45, CAN)
    faixa_inclinada(Q, [(-W / 2 - 0.25, ze + 0.0), (0, zr + 0.15), (W / 2 + 0.25, ze + 0.0)], 0.45, -0.15, 0.45, CAN)
    for sg in (-1, 1):  # bolas sobre plintos nos cantos da empena
        Q.bloco(sg * (W / 2 - 0.15) - 0.32, sg * (W / 2 - 0.15) + 0.32, ze + 0.1, ze + 0.75, 0.0, 0.5, CAN)
        Q.esfera(sg * (W / 2 - 0.15), ze + 1.12, 0.25, 0.36, CAN)
    # cruz lavrada sobre plinto com enrolamentos, no vértice
    zv = zr + 0.55
    Q.bloco(-0.45, 0.45, zv, zv + 0.55, -0.1, 0.4, CAN)
    for sg in (-1, 1):
        Q.arco_sz(sg * 0.45, 0.08, 0.25, zv + 0.2, 0.0, 0.3, CAN, a0=0, a1=2 * math.pi, k=8)
    Q.esfera(0.0, zv + 0.75, 0.15, 0.22, CAN)
    cruz(Q, 0.0, zv + 0.9, 0.15, alt=1.5, mat=CAN, esp=0.16)
    for k_ in range(4):  # remates da cruz em flor
        a_ = math.pi / 2 * k_
        Q.esfera(0.0 + 0.32 * math.cos(a_) * (k_ % 2 == 0), zv + 0.9 + 0.93 + 0.32 * math.sin(a_), 0.15, 0.07, CAN)
    # frontispício: portal de arco com pilastras, entablamento, frontão de enrolamentos e janela
    porta_igreja(Q, 0.0, g + 0.35, 1.6, 2.7, arco=True, moldura=0.3)
    for sg in (-1, 1):
        ss = sorted((sg * 1.25, sg * 1.7))
        Q.bloco(ss[0], ss[1], g + 0.35, g + 3.95, 0.0, 0.3, CAN)  # pilastras
        Q.bloco(ss[0] - 0.06, ss[1] + 0.06, g, g + 0.6, 0.0, 0.38, CAN)  # plintos
    Q.bloco(-1.9, 1.9, g + 3.95, g + 4.45, 0.0, 0.42, CAN)  # entablamento
    for sg in (-1, 1):  # frontão interrompido de enrolamentos
        Q.placa([(sg * 1.9, g + 4.45), (sg * 0.9, g + 4.45), (sg * 0.9, g + 4.9), (sg * 1.9, g + 4.75)], 0.0, 0.4, CAN)
        Q.arco_sz(sg * 0.95, 0.1, 0.3, g + 4.95, 0.0, 0.42, CAN, a0=0, a1=2 * math.pi, k=10)
    janela(Q, 0.0, g + 5.2, 0.85, 1.35, arco=False, mat_vidro=VID, moldura=0.24, grade=True)
    for sg in (-1, 1):  # orelhas e enrolamentos laterais da janela
        Q.placa([(sg * 0.67, g + 5.2), (sg * 1.05, g + 5.35), (sg * 1.0, g + 6.3), (sg * 0.67, g + 6.55)], 0.0, 0.2, CAN)
    Q.arco_sz(0.0, 0.55, 0.78, g + 6.75, 0.0, 0.3, CAN, k=9)  # remate curvo
    Q.bloco(-0.8, 0.8, g + 6.62, g + 6.8, 0.0, 0.32, CAN)
    for sg in (-1, 1):
        janela(Q, sg * 2.65, g + 1.6, 0.6, 1.3, arco=False, mat_vidro=VID, moldura=0.18, grade=True)
    Q.bloco(-2.6, 2.6, g - 0.4, g + 0.35, 0.0, 1.6, CAN)  # adro
    # janelas altas da fachada lateral (sudoeste e nordeste)
    for sg in (-1, 1):
        Ql = Quadro(m, F - u * 6.5 + np.array([-u[1], u[0]]) * sg * W / 2 * -1 * 0 + np.array([u[1], -u[0]]) * sg * W / 2,
                    np.array([u[1], -u[0]]) * sg)
        for s_ in (-3.0, 2.5):
            janela(Ql, s_, g + 3.2, 0.8, 1.9, arco=False, mat_vidro=VID, moldura=0.22, grade=True)
    return [[float(v) for v in F + u * a_ + np.array([-u[1], u[0]]) * b_] for a_, b_ in ((1.8, -5.6), (1.8, 5.6), (-19.6, 5.6), (-19.6, -5.6))]


def capela_encontro(m):
    """Capela do Senhor do Encontro: pequena, caiada, cunhais e cornijas de granito, porta e postigo,
    pináculos e cruz na empena."""
    g = 74.5 - ZREF
    ze = 78.9 - ZREF
    u = unit(np.array([0.92, -0.40]))
    F = np.array([27.5, -284.5]) - u * 5.5
    Q = Quadro(m, F, -u)
    zr = corpo(Q, 11.0, 6.0, g, ze, inc=30)
    porta_igreja(Q, 0.0, g + 0.3, 1.3, 2.3, arco=True, moldura=0.25)
    janela(Q, 0.0, g + 3.6, 0.5, 0.5, arco=False, mat_vidro=SOM, moldura=0.15)
    for sg in (-1, 1):
        pinaculo(Q, sg * 3.0, ze + 0.05, 0.1, esc=0.8, tipo="bola")
    cruz(Q, 0.0, zr + 0.4, 0.0, alt=1.0, mat=CAN, esp=0.13)
    Q.bloco(-1.3, 1.3, g - 0.4, g + 0.3, 0.0, 1.0, CAN)
    return [[float(v) for v in F + (-u) * a_ + np.array([u[1], -u[0]]) * b_] for a_, b_ in ((1.2, -3.6), (1.2, 3.6), (-11.6, 3.6), (-11.6, -3.6))]


def estatua_teotonio(m):
    """Estátua de São Teotónio (bronze sobre pedestal de granito): figura de pé, de hábito e capa, com o
    báculo na mão esquerda."""
    c = np.array([31.9, -215.0])
    g = float(cota_t(*c))
    u = np.array([0.0, -1.0])
    m.caixa(c, u, 3.2, 3.2, g - 0.6, g + 0.35, CAN)
    m.caixa(c, u, 2.6, 2.6, g + 0.35, g + 0.7, CAN)
    m.caixa(c, u, 1.7, 1.7, g + 0.7, g + 0.95, CAN)
    m.caixa(c, u, 1.4, 1.4, g + 0.95, g + 3.0, CAN)
    m.caixa(c, u, 1.7, 1.7, g + 3.0, g + 3.25, CAN)
    m.caixa(c, u, 1.5, 1.5, g + 3.25, g + 3.4, CAN)
    z = g + 3.4
    m.cilindro(c, 0.42, z, z + 1.0, BRO, k=10, r1=0.33)       # hábito
    m.cilindro(c, 0.33, z + 1.0, z + 1.65, BRO, k=10, r1=0.3)
    m.cilindro(c, 0.38, z + 1.15, z + 1.7, BRO, k=10, r1=0.26)  # capa
    m.esfera((c[0], c[1], z + 1.92), 0.15, BRO, k=10, achata=1.15)
    m.cilindro(c, 0.16, z + 2.0, z + 2.3, BRO, k=8, r1=0.06)    # mitra
    for sg in (-1, 1):  # braços
        cc = c + np.array([sg * 0.36, -0.08])
        m.cilindro(cc, 0.09, z + 1.05, z + 1.6, BRO, k=6)
    b = c + np.array([-0.48, -0.1])
    m.cilindro(b, 0.03, z, z + 2.5, BRO, k=6)                  # báculo
    m.esfera((b[0] + 0.08, b[1], z + 2.55), 0.1, BRO, k=8)
    return [[c[0] - 1.8, c[1] - 1.8], [c[0] + 1.8, c[1] - 1.8], [c[0] + 1.8, c[1] + 1.8], [c[0] - 1.8, c[1] + 1.8]]


IGREJAS = [
    ("Igreja_Santa_Maria_dos_Anjos", "igreja_anjos", igreja_anjos),
    ("Igreja_Misericordia", "igreja_misericordia", igreja_misericordia),
    ("Igreja_Santo_Estevao", "igreja_estevao", igreja_estevao),
    ("Capela_Bom_Jesus", "capela_bom_jesus", capela_bom_jesus),
    ("Capela_Senhor_do_Encontro", "capela_encontro", capela_encontro),
]


# ================================================================ cena

pb.ligar(globals())
from pecas import acabamento, arvoredo, caminhos, canhoneiras, casamatas, escarpas, guaritas, leves, portas, terreno  # noqa: E402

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
# materiais das igrejas da 0.7 (saem quando pecas/igrejas.py as fizer todas)
material("cal", (0.93, 0.92, 0.88), 0.85)
material("telha", (0.66, 0.36, 0.24), 0.85)
material("lousa", (0.42, 0.42, 0.43), 0.8)
material("cantaria_lisa", (0.70, 0.68, 0.63), 0.88)
material("ferro_verde", (0.18, 0.31, 0.27), 0.5)
material("bronze", (0.24, 0.30, 0.25), 0.5)
material("vidro", (0.20, 0.24, 0.32), 0.25)

passo("escarpas")
terreno.preparar()
escarpas.preparar()
canhoneiras.preparar()
caminhos.preparar()
casamatas.preparar()
escarpas.construir()
portas.furos()

passo("terreno")
terreno.construir()

passo("portas, calçadas e guaritas")
portas.construir()
caminhos.construir()
casamatas.construir()
canhoneiras.construir()
guaritas.construir()
(AQUI / "saida").mkdir(exist_ok=True)
(AQUI / "saida" / "passagens.json").write_text(json.dumps(pb.PASSAGENS))

passo("igrejas e estátua")


def igrejas():
    """As igrejas de pecas/igrejas.py; as que o módulo ainda não faz ficam com a forma da 0.7."""
    feitas = set()
    try:
        from pecas import igrejas as novas
        fazer = novas.igrejas
    except (ImportError, AttributeError) as err:
        print("  pecas/igrejas.py ainda não está pronto; formas da 0.7:", err)
    else:
        r = fazer(dict(cota=lambda x, y: float(cota_t(x, y)) + ZREF, zref=ZREF, pai=GRUPOS["Igrejas"], pai_estatua=GRUPOS["Estatua"]))
        EVITAR.extend(np.array(p, float) for p in r["plantas"])
        MEDIDAS.update(r["medidas"])
        MEDIDAS.setdefault("ancoras", {}).update(r["ancoras"])
        feitas = set(r["medidas"])
    for nome, el, fn in IGREJAS + [("Estatua_Sao_Teotonio", "estatua", estatua_teotonio)]:
        if el in feitas:
            continue
        m = Malha()
        planta = fn(m)
        m.objeto(nome, el, MAT_IGR, GRUPOS["Estatua" if el == "estatua" else "Igrejas"], uv=2.5)
        EVITAR.append(np.array(planta, float))
        MEDIDAS[el] = {"faces": len(m.f), "forma": "0.7"}


igrejas()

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
acabamento.vestir_tudo()
A = MEDIDAS.setdefault("ancoras", {})
for pid_, ch_ in {"porta_coroada": "coroada_fora", "porta_revelim": "revelim_fora", "porta_meio": "meio_fora", "portas_sol": "sol_fora", "porta_gaviarra": "gaviarra_fora"}.items():
    o_, n_, z_ = PONTOS_PORTA[ch_]
    A[pid_] = [round(float(o_[0] + n_[0] * 2), 1), round(float(z_) + 11, 1), round(-float(o_[1] + n_[1] * 2), 1)]
for el_, (x_, y_, z_) in {"igreja_anjos": (18.2, 256.3, 85.5), "igreja_misericordia": (4.8, 277.2, 82.0),
                         "igreja_estevao": (93.2, 145.5, 92.0), "capela_bom_jesus": (16.0, -207.6, 88.0),
                         "capela_encontro": (27.5, -284.5, 82.0), "estatua": (31.9, -215.0, 80.5)}.items():
    A.setdefault(el_, [x_, z_, -y_])
A["escarpas"] = ancora(-40, -300, 14.0)
g_ = min(GUARITAS, key=lambda g: np.hypot(g[0][0] - 60, g[0][1] + 395))[0]
A["guaritas"] = [round(float(g_[0]), 1), round(float(cota_t(*g_)) + 9, 1), round(-float(g_[1]), 1)]
A["vila"] = ancora(55, 200, 16.0)
MEDIDAS["texturas_foto"] = fontes_fotos()  # créditos das fotos de pedra e telha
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
if not RASCUNHO:
    final = SAIDA / "valenca.glb"
    # 16 bits numa grelha comum a toda a cena, para as classes de chão não abrirem frestas entre si (Almeida 0.9)
    subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "draco", "--quantize-position", "16", "--quantization-volume", "scene",
                    "--quantize-texcoord", "16", str(glb), str(final)], check=True)
    subprocess.run([sys.executable, str(Path(__file__).resolve().parents[2] / "kit" / "webp.py"), str(final), "--qualidade", "72"], check=True)
    print("GLB Draco:", final, round(final.stat().st_size / 1e6, 2), "MB")
passo("fim")
sys.stdout.flush()
os._exit(0)       # o Blender demora a fechar com malhas grandes
