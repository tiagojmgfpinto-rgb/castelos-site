"""Sé de Silves (dez. 2026, maqueta 0.4): só o exterior, à escala 1:1.

Referencial local (u, v): u ao longo do eixo da nave (para a cabeceira, a nascente), v para norte, rodado 5,8° em relação ao
mundo, com a origem em (−77; −112). A nuvem do LiDAR cai em esquadria neste referencial: as plantas e as cotas de todos os corpos
foram lidas nela, e as posições dos vãos em fotografias orientadas por mínimos quadrados sobre pontos da nuvem (se40, se27, se39, se44,
se01, se37, se16). O que não tem fotografia (resto da fachada sul das naves) fica liso.

Usa a Malha do construir.py (passada em `construir`), as peças de formas.py e normais explícitas (nada se recalcula)."""
import math

import numpy as np
import shapely
import shapely.affinity
from scipy import ndimage as ndi
from shapely.geometry import box

from formas import (Face, aduelas_arco, arco_quebrado, arco_redondo, caixa, face_n, laje, linha_quebrada, parede_furada, ret,
                    triangulos, tunel)

O = np.array([-77.0, -112.0])
_A = math.radians(5.8)
_C, _S = math.cos(_A), math.sin(_A)
Z0 = 35.9          # pé das paredes, sempre abaixo do chão


def xy(u, v):
    return (O[0] + u * _C - v * _S, O[1] + u * _S + v * _C)


def _mundo(g):
    return shapely.transform(g, lambda p: np.stack(xy(p[:, 0], p[:, 1]), 1))


class Loc:
    """Malha em coordenadas locais: roda cada face para o mundo."""

    def __init__(self, m):
        self.m = m

    def face(self, pts, mat=0, uv=None):
        self.m.face([(*xy(p[0], p[1]), p[2]) for p in pts], mat, uv)


# ---------------------------------------------------------------- planta (m, no referencial local)

TR = dict(SO=(12.25, -12.95), SE=(21.9, -13.15), NE=(21.2, 14.0), NO=(10.1, 13.5), K1=(10.2, 7.95), K0=(12.2, 7.95))   # transepto
ABS = [(21.6, 5.45), (28.75, 5.45), (31.8, 2.7), (31.8, -2.05), (29.05, -5.05), (21.6, -5.05)]                       # abside
AN = (21.4, 28.55, 5.45, 10.75)      # absidíolo norte: u0, u1, v0, v1
AS = (21.6, 28.95, -10.7, -5.05)     # absidíolo sul
TS_C, TS_H = (-9.4, -12.25), 3.55    # torre sineira: centro e meio lado (fora das pilastras)
TN = (-13.5, -7.9, 8.55, 13.95)      # torreão noroeste
FO_U = -13.25                        # plano da fachada
VN, VS = 9.85, -10.4                 # paredes das colaterais
CN, CS = 4.95, -5.3                  # paredes da nave central, por cima das colaterais
PS = (-0.2, 7.1, -15.6)              # Porta do Sol: u0, u1, v da face
SC = -0.45                           # eixo do portal


def corpos():
    """Plantas dos corpos (shapely, locais), para o chão, a vila, as árvores e a conferência."""
    return {
        "naves": box(FO_U, VS, 16, VN), "transepto": shapely.Polygon([TR[k] for k in ("SO", "SE", "NE", "NO", "K1", "K0")]),
        "abside": shapely.Polygon(ABS), "absidiolo_n": box(AN[0], AN[2], AN[1], AN[3]), "absidiolo_s": box(AS[0], AS[2], AS[1], AS[3]),
        "torre": box(TS_C[0] - TS_H, TS_C[1] - TS_H, TS_C[0] + TS_H, TS_C[1] + TS_H), "torreao": box(TN[0], TN[2], TN[1], TN[3]),
        "portal": box(-14.75, -5.4, FO_U, 4.5), "sul_a": box(-6, -15.5, -2.7, VS), "sul_b": box(-2.7, -15.5, -0.2, VS),
        "porta_sol": box(PS[0], PS[2], PS[1], VS), "sul_c": box(7.1, -11.1, 12.25, VS), "anexo_se": box(7.1, -18.9, 12.3, -11.1).union(box(12.2, -18.9, 13.9, -13.0)),
        "anexo_n": box(-7.95, VN, -4.75, 13.85).union(box(-4.8, VN, -0.35, 11.25))}


CORPOS = corpos()
PLANTA_L = shapely.union_all(list(CORPOS.values()))
N_POR, N_ADR, N_SOL = 10, 8, 13                              # degraus do portal, do adro e da Porta do Sol


def _deg_portal(i):
    return (-14.3 - 0.35 * i, -13.35, -2.95 - 0.36 * i, 2.15 + 0.36 * i, 39.93 - 0.185 * i)


def _deg_adro(i):
    return (-19.95 - 0.36 * i, -13.1, -11.2 - 0.36 * i, 2.6, 38.0 - 0.165 * i)


ADRO_L = box(_deg_adro(N_ADR - 1)[0], _deg_adro(N_ADR - 1)[2], -13.1, 2.6)
ESC_SOL_L = box(-4.75, -18.85, 7.1, PS[2])
N_NAS = 23                                                   # escadaria pública a nascente (se01, se07; LiDAR: 40,35 a 36,5 m)
NAS_V0, NAS_P, NAS_Z, NAS_H = -8.2, 0.395, 40.35, 0.167      # v do degrau de cima, passo, cota e espelho
NAS_L = shapely.Polygon([(39.75, NAS_V0), (49.9, NAS_V0), (49.9, NAS_V0 - N_NAS * NAS_P), (40.55, NAS_V0 - N_NAS * NAS_P)])
PALMEIRAS = [(8.5, 29.6, 6.2, 2.7), (8.1, 24.1, 5.6, 2.5), (0.9, 37.0, 8.4, 3.0), (1.3, 30.3, 6.6, 2.7), (-4.7, 27.8, 5.0, 2.2), (1.6, 25.2, 5.8, 2.4)]      # u, v, altura, copa: se16 e ortofoto
ARCO = [(6.1, 49.3), (10.7, 45.0), (14.6, 42.9), (18.6, 38.9), (22.4, 34.9), (28.6, 28.8), (32.1, 25.7), (34.6, 21.8), (36.1, 16.4), (36.6, 13.0), (37.4, 7.0), (38.4, 0.0), (38.9, -3.6)]   # muro branco da rua (ortofoto, cerca090)
PRACA = [(-8.6, 19.2), (22.5, 19.2), (20.2, 24.5), (19.3, 28.9), (13.2, 28.2), (12.0, 31.0), (9.4, 34.6), (5.8, 37.2), (3.4, 39.2), (-1.5, 39.2), (-4.0, 34.0), (-5.6, 28.5)]
PILARETES = [(-15.6, 13.3), (-16.3, 11.4), (-16.9, 9.3), (-17.6, 6.6), (-18.5, 3.9), (-19.6, 1.0), (-20.8, -1.9), (-22.0, -4.7), (-22.9, -7.4), (-23.4, -9.9), (-23.0, -12.3), (-21.6, -14.1),
             (-19.9, -14.9), (-18.2, -15.8)]                 # se40
# passeio a sul e a nascente da cabeceira: dezasseis pilaretes contados na fotografia noturna do Tiago, na linha do lancil da ortofoto
_LANCIL = shapely.LineString([(14.6, -19.6), (21.0, -17.0), (25.0, -15.7), (28.2, -12.8), (31.8, -8.6), (34.0, -4.4), (34.8, -0.6)])
PILARETES += [_LANCIL.interpolate(q, normalized=True).coords[0] for q in np.linspace(0, 1, 16)]
OBRA_PL = _mundo(PLANTA_L.union(ESC_SOL_L).union(ADRO_L).union(NAS_L.buffer(0.5)))    # tudo o que é obra da Sé, em coordenadas do mundo
PLANTA_PL = _mundo(PLANTA_L)


def buraco():
    """O chão não passa por baixo das paredes."""
    return _mundo(PLANTA_L.buffer(-0.3))


CALCADA = [(-13.4, 50), (-18, 30), (-21, 20), (-26, 9.5), (-31, -4), (-31, -6.5), (-32.4, -12), (-38.5, -26), (-35, -34), (-31, -44), (-22.0, -44), (-22.0, -24), (-3.6, -25), (-1.6, -29),
           (4.4, -29), (4.4, -28.6), (37, -28.6), (43, -32), (51, -32), (51.4, -5), (47.6, -4), (39.4, -3.6)]     # daqui segue pelo eixo do muro branco (ARCO), de sul para norte


def calcada():
    """Largo a poente, ruas a sul e a norte e largo da cabeceira: calçada de parede a parede, sem ervas pelo meio (ortofoto, se03,
    se07, se16). Passa um pouco por baixo das casas; a nascente e a norte acaba no muro branco da rua."""
    return _mundo(shapely.Polygon([*CALCADA, *curva(ARCO, k=4)[::-1]]).buffer(0)).difference(talude())


def canteiros():
    """Canteiro das sebes que fecha a praça a poente, a norte e a nordeste (se16, se33 e ortofoto)."""
    g = shapely.Polygon([(-10.4, 19.2), (-8.2, 26.5), (-5.6, 34), (-2.7, 41.4), (-0.6, 44.6), (1.6, 44.6), (5.6, 40.9), (9.6, 37.4), (13.2, 32.2), (13.4, 28.0), (0, 24)])
    return _mundo(g).difference(praca())


def praca():
    """Praça a norte: lajeado claro e rosado (se16, se37 e ortofoto)."""
    return _mundo(shapely.Polygon(PRACA))


def talude():
    """Encosta com árvores por cima do muro branco da rua, entre ela e a rua do castelo (ortofoto, cerca090)."""
    return _mundo(shapely.LineString(curva(ARCO, k=4)).buffer(5.0, single_sided=True))


def arbustos():
    """Sebes de zimbro que enchem o canteiro da praça (se16, se33 e ortofoto): x, y, altura e raio."""
    rng = np.random.default_rng(161)
    linhas = [([(-9.0, 20.4), (-6.6, 28.6), (-4.6, 34.6), (-2.2, 40.2)], 1.45), ([(-1.6, 40.6), (3.8, 40.4), (8.2, 36.9), (12.0, 32.0)], 1.45), ([(-1.6, 42.4), (3.6, 42.2)], 1.4), ([(-1.0, 44.0), (2.2, 43.9)], 1.4)]
    q = []
    for pts, passo in linhas:
        L = shapely.LineString(pts)
        for a in np.arange(0.3, L.length, passo):
            c = L.interpolate(a)
            q.append((*xy(c.x + rng.uniform(-0.2, 0.2), c.y + rng.uniform(-0.2, 0.2)), float(rng.uniform(1.75, 2.05)), float(rng.uniform(1.0, 1.35))))
    return q


def zimbros(Malha, pai, chao):
    """Zimbros rasteiros da praça: um corpo irregular escuro e ramos em pena, de pontas claras, a abrir para fora e para cima."""
    rng = np.random.default_rng(163)
    m = Malha(["zimbro", "zimbro_ramo"])
    na, nz = 14, 5
    for x, y, h, raio in arbustos():
        z0, h = chao(x, y), h * 0.32
        A = np.linspace(0, 2 * math.pi, na, endpoint=False) + rng.uniform(0, 1)
        an = [[(x + 0.8 * raio * math.cos(a) * c * k, y + 0.8 * raio * math.sin(a) * c * k, z0 - 0.12 + h * s * k2)
               for a, k, k2 in zip(A, rng.uniform(0.82, 1.2, na), rng.uniform(0.85, 1.15, na))]
              for c, s in ((math.cos(t), math.sin(t)) for t in np.linspace(0.0, 1.25, nz))]
        for i in range(nz - 1):
            for j in range(na):
                q = [an[i][j], an[i][(j + 1) % na], an[i + 1][(j + 1) % na], an[i + 1][j]]
                m.face([q[0], q[1], q[2]], "zimbro")
                m.face([q[0], q[2], q[3]], "zimbro")
        m.face(an[-1], "zimbro")
        for _ in range(300):
            a, t = rng.uniform(0, 2 * math.pi), rng.uniform(0.05, 1.2)
            d = np.array([math.cos(a), math.sin(a), 0.0])
            lado = np.array([-d[1], d[0], 0.0])
            b = np.array([x, y, z0]) + d * raio * 0.72 * math.cos(t) * math.sqrt(rng.uniform(0.35, 1.0)) + np.array([0, 0, h * 0.9 * math.sin(t)])
            L, w, sobe = rng.uniform(0.18, 0.38), rng.uniform(0.014, 0.028), rng.uniform(0.25, 0.9)
            v = d * math.cos(sobe) + np.array([0, 0, math.sin(sobe)]) + lado * rng.uniform(-0.5, 0.5)
            meio, ponta = b + v * L * 0.55, b + v * L + np.array([0, 0, -0.06])
            mat = "zimbro_ramo" if rng.random() < 0.6 else "zimbro"
            for q in ([b - lado * w * 0.6, b + lado * w * 0.6, meio + lado * w], [b - lado * w * 0.6, meio + lado * w, meio - lado * w], [meio - lado * w, meio + lado * w, ponta]):
                p = np.array(q)
                m.face(q if np.cross(p[1] - p[0], p[2] - p[0])[2] > 0 else q[::-1], mat)       # o material vê-se dos dois lados
    m.objeto("arvores_praca", "vegetacao", pai, uv=2.0, recalc=False)
    return {"plantadas": len(arbustos()), "triangulos": sum(len(f) - 2 for f in m.f)}


def palmeiras():
    return [(*xy(u, v), h, r) for u, v, h, r in PALMEIRAS]


def nos_terreno(passo=0.5):
    """Nós a mais na malha do chão junto às escadarias, onde ele muda depressa."""
    g = _mundo(shapely.union_all([ADRO_L.buffer(1.2), ESC_SOL_L.buffer(1.2), NAS_L.buffer(1.2)]).difference(PLANTA_L))
    x0, y0, x1, y1 = g.bounds
    X, Y = np.meshgrid(np.arange(x0, x1, passo), np.arange(y0, y1, passo))
    l_ = shapely.contains_xy(g, X, Y)
    return np.stack([X[l_], Y[l_]], 1)


def terreno(X, Y, Z):
    """O chão desce por baixo das escadarias (o LiDAR dá os próprios degraus); à volta fica o medido."""
    # a norte o corte passa 0,5 m além da ponta dos degraus: a grelha do chão tem 0,5 m e, sem isso, a calçada subia por cima deles
    a0, b0, a1, b1 = ADRO_L.bounds
    for g, z in ((box(a0 + 0.3, b0 + 0.3, a1 - 0.3, b1 + 0.5), None), (ESC_SOL_L.buffer(-0.3), 37.2)):
        g = _mundo(g)
        l_ = shapely.contains_xy(g, X, Y)
        if z is None:
            du, dv = X - O[0], Y - O[1]
            u, v = du * _C + dv * _S, -du * _S + dv * _C
            k = np.maximum(np.maximum(-19.95 - u, -11.2 - v), 0) / 0.36
            z = 37.80 - 0.165 * k            # logo abaixo da linha dos focinhos
        Z = np.where(l_, np.minimum(Z, z), Z)
    p0, _, _, p1, _ = _deg_portal(N_POR - 1)                      # ponta norte dos degraus do portal
    du, dv = X - O[0], Y - O[1]
    u, v = du * _C + dv * _S, -du * _S + dv * _C
    k = np.maximum(np.maximum((-14.3 - u) / 0.35, (v - 2.15) / 0.36), 0)
    Z = np.where(shapely.contains_xy(_mundo(box(p0 - 0.1, 0.0, -15.3, p1 - 0.1)), X, Y), np.minimum(Z, 39.72 - 0.185 * k), Z)
    l_ = shapely.contains_xy(_mundo(NAS_L.buffer(-0.3)), X, Y)
    v = -(X - O[0]) * _S + (Y - O[1]) * _C
    return np.where(l_, np.minimum(Z, NAS_Z - NAS_H * np.ceil(np.clip((NAS_V0 - v) / NAS_P + 0.5, 0, 99)) - 0.35), Z)


# ---------------------------------------------------------------- peças

def S_(v):          # faces viradas a sul, norte, poente e nascente: s é o próprio u (ou v)
    return Face((0, v), (1, v), (0, -1))


def N_(v):
    return Face((0, v), (1, v), (0, 1))


def O_(u):
    return Face((u, 0), (u, 1), (-1, 0))


def E_(u):
    return Face((u, 0), (u, 1), (1, 0))


def parede(m, F, cont, furos=(), zonas=(), mat="se_cal", d=0.0, quadro=None):
    """Parede plana com furos, partida em zonas [(polígono, material)] sem sobreposições. quadro = (s0, s1, z0, z1): o material
    `mat` é uma pintura única da parede inteira (escorrências no sítio), com a imagem esticada a esse retângulo."""
    pl = cont if hasattr(cont, "geom_type") else shapely.Polygon(cont)
    if furos:
        pl = pl.difference(shapely.union_all([shapely.Polygon(f) for f in furos]))
    for z, mt in zonas:
        for t in triangulos(pl.intersection(z)):
            face_n(m, F.pts(t, d), F.n3, mt)
        pl = pl.difference(z)
    for t in triangulos(pl):
        if quadro:
            a, b = t[1] - t[0], t[2] - t[0]
            sg = (a[0] * b[1] - a[1] * b[0]) * float(np.cross([*F.t, 0.0], [0, 0, 1.0]) @ F.n3)
            t = t if sg > 0 else t[::-1]
            q = quadro
            m.face(F.pts(t, d), mat, [(2 * (x - q[0]) / (q[1] - q[0]), 2 * (z - q[2]) / (q[3] - q[2])) for x, z in t])
        else:
            face_n(m, F.pts(t, d), F.n3, mat)


def placa(m, F, cont, d0, d1, mat, mat_lado=None):
    """Polígono (s, z), com buracos ou não, saliente da face entre as distâncias d0 e d1."""
    pl = cont if hasattr(cont, "geom_type") else shapely.Polygon(cont)
    for g in shapely.get_parts(pl.buffer(0)):
        if g.geom_type != "Polygon" or g.area < 1e-4:
            continue
        g = shapely.geometry.polygon.orient(g)
        for t in triangulos(g):
            face_n(m, F.pts(t, d1), F.n3, mat)
        t3 = np.array([*F.t, 0.0])
        for an in [g.exterior, *g.interiors]:
            c = np.array(an.coords)
            for a, b in zip(c[:-1], c[1:]):
                e = b - a
                face_n(m, [F.p(*a, d0), F.p(*b, d0), F.p(*b, d1), F.p(*a, d1)], t3 * e[1] - np.array([0, 0, e[0]]), mat_lado or mat)


def rec(m, F, s0, s1, z0, z1, d0, d1, mat):
    placa(m, F, box(min(s0, s1), z0, max(s0, s1), z1), d0, d1, mat)


def loft(m, secs, mat, topo=True, fundo=False):
    """Sólido por secções com o mesmo número de pontos, em sentido direto vistas de cima, de baixo para cima."""
    for a, b in zip(secs[:-1], secs[1:]):
        for i in range(len(a)):
            j = (i + 1) % len(a)
            q = [a[i], a[j], b[j], b[i]]
            if np.linalg.norm(np.subtract(b[i], b[j])) < 1e-4:
                q = q[:3]
            m.face(q, mat)
    if topo and np.ptp(np.array(secs[-1])[:, 0]) > 1e-3:
        m.face(secs[-1], mat)
    if fundo:
        m.face(secs[0][::-1], mat)


def torno(m, c, perfil, mat, k=12, topo=True, fundo=False, n=2.0, rot=0.0):
    """Sólido de revolução de perfil [(raio, z)]; n > 2 dá secção de superelipse (quadrada de cantos moles)."""
    ang = np.linspace(0, 2 * math.pi, k, endpoint=False) + rot
    secs = []
    for p in perfil:
        r, z = p[0], p[1]
        nn = p[2] if len(p) > 2 else n
        f = (np.abs(np.cos(ang)) ** nn + np.abs(np.sin(ang)) ** nn) ** (-1 / nn)
        secs.append([(c[0] + r * q * math.cos(a), c[1] + r * q * math.sin(a), z) for q, a in zip(f, ang)])
    loft(m, secs, mat, topo, fundo)


def quad(x0, x1, y0, y1, z):
    return [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]


def caixa_uv(m, u0, u1, v0, v1, z0, z1, mat, mat_topo=None, fundo=False):
    caixa(m, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], z0, z1, mat, mat_topo, fundo)


def barra(m, a, b, r, mat, k=6):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ax = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    p = np.cross(ax, [0, 0, 1] if abs(ax[2]) < 0.9 else [1, 0, 0])
    p /= np.linalg.norm(p)
    q = np.cross(ax, p)
    an = [math.cos(t) * p * r + math.sin(t) * q * r for t in np.linspace(0, 2 * math.pi, k, endpoint=False)]
    for i in range(k):
        j = (i + 1) % k
        m.face([a + an[i], a + an[j], b + an[j], b + an[i]], mat)
    m.face([a + x for x in an][::-1], mat)
    m.face([b + x for x in an], mat)


def tubo(m, pts, r, mat, k=6):
    """Toro ao longo de uma linha 3D contida num plano vertical."""
    P = np.asarray(pts, float)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    pl = np.cross(P[-1] - P[0], P[len(P) // 2] - P[0])
    pl /= np.linalg.norm(pl)
    an = []
    for p, t in zip(P, T):
        q = np.cross(pl, t)
        an.append([p + r * (math.cos(a) * pl + math.sin(a) * q) for a in np.linspace(0, 2 * math.pi, k, endpoint=False)])
    for a, b in zip(an[:-1], an[1:]):
        for i in range(k):
            j = (i + 1) % k
            f = [a[i], a[j], b[j], b[i]]
            c = (np.mean(a, 0) + np.mean(b, 0)) / 2
            face_n(m, f, np.mean(f, 0) - c, mat)


def agua(m, pts, mat="se_telha", esp=0.14, mat_lado="se_beirado"):
    """Uma água do telhado (3 ou 4 pontos): face de cima na telha e bordo com a espessura do beirado."""
    face_n(m, pts, (0, 0, 1), mat)
    c = np.mean(np.asarray(pts, float), 0)
    n = len(pts)
    for i in range(n):
        a, b = np.asarray(pts[i], float), np.asarray(pts[(i + 1) % n], float)
        f = (a + b) / 2 - c
        face_n(m, [a - [0, 0, esp], b - [0, 0, esp], b, a], (f[0], f[1], 0), mat_lado)
    face_n(m, [np.asarray(p, float) - [0, 0, esp] for p in pts], (0, 0, -1), mat_lado)


def cumeeira(m, a, b, mat="se_telha", r=0.13):
    from kit.telhas import cumeeira as fiada
    for q in fiada(a, b, r=r):
        m.face(q, mat)


def fiada_beirado(m, F, s0, s1, z, d, mat="se_beirado", passo=0.42):
    """Bicos das telhas do beirado: meias canas caiadas a espreitar na ponta da água."""
    n = max(int(round((s1 - s0) / passo)), 1)
    for i in range(n):
        s = s0 + (i + 0.5) * (s1 - s0) / n
        an = [(s + 0.11 * math.cos(a), z + 0.10 * math.sin(a)) for a in np.linspace(0, math.pi, 5)]
        placa(m, F, an, d - 0.16, d + 0.05, mat)


def circulo(sc, zc, rx, rz=None, k=24):
    rz = rx if rz is None else rz
    return [(sc + rx * math.cos(a), zc + rz * math.sin(a)) for a in np.linspace(0, 2 * math.pi, k, endpoint=False)]


FIADA = 0.32       # altura das fiadas do grés da cabeceira e dos cunhais: os dentes da malha caem nas juntas da textura


def dentes(s0, sg, z0, z1, a, b, h=FIADA, solto=False):
    """Cunhal em dentes: silhares alternados de comprimento a e b (com folga pedra a pedra), a contar da aresta s0 para o lado
    sg, em fiadas acertadas pela grelha da textura."""
    k0, k1 = int(round(z0 / h)), int(round(z1 / h))
    q = []
    rng = np.random.default_rng(int(abs(s0 * 97 + z0 * 13) + 500 * (sg > 0)))
    longo, resta = False, 0
    for k in range(k0, k1):
        if resta == 0:                                        # um silhar comprido vale às vezes duas fiadas (se37)
            longo, resta = not longo, 2 if solto and rng.random() < 0.35 else 1
        resta -= 1
        w = (b if longo else a) * (1 + rng.uniform(-0.22, 0.22) * (1.0 if solto else 0.5))
        q.append(box(min(s0, s0 + sg * w), max(k * h, z0) if k > k0 else z0, max(s0, s0 + sg * w), (k + 1) * h + 1e-6 if k < k1 - 1 else z1))
    return shapely.union_all(q)


def degraus(pts, z_pe, h=FIADA):
    """Mancha de grés por baixo da cal, de topo aos degraus: pts = [(s, z)] da esquerda para a direita."""
    s = [p[0] for p in pts]
    q = []
    n = max(int((s[-1] - s[0]) / 0.45), 1)
    for i in range(n):
        a, b = s[0] + (s[-1] - s[0]) * i / n, s[0] + (s[-1] - s[0]) * (i + 1) / n
        z = np.interp((a + b) / 2, s, [p[1] for p in pts]) + (0.18 if i % 3 == 1 else 0.0)
        q.append(box(a, z_pe, b + 1e-6, round(z / h) * h))
    return shapely.union_all(q)


def cruz(m, F, s, z0, z1, d, r=0.035, braco=0.45, raios=False):
    """Cruz de ferro no plano da face, com remates em botão."""
    zc = z0 + (z1 - z0) * 0.68
    rec(m, F, s - r, s + r, z0, z1, d - r, d + r, "se_ferro")
    rec(m, F, s - braco, s + braco, zc - r, zc + r, d - r * 0.9, d + r * 0.9, "se_ferro")
    for a, b in ((s - braco, zc), (s + braco, zc), (s, z1)):
        placa(m, F, circulo(a, b, r * 2.6, k=8), d - r * 0.8, d + r * 0.8, "se_ferro")
    if raios:
        for a in np.linspace(0, 2 * math.pi, 8, endpoint=False) + math.pi / 8:
            c, q = math.cos(a), math.sin(a)
            placa(m, F, [(s - q * 0.03, zc + c * 0.03), (s + q * 0.03, zc - c * 0.03), (s + c * braco * 0.55, zc + q * braco * 0.55)],
                  d - 0.012, d + 0.012, "se_ferro")


def espiral(m, F, sc, zc, r, d0, d1, sentido=1, voltas=2.4, mat="se_vinho", esp=0.16, inicio=math.pi / 2):
    """Voluta pintada: fita em espiral que nasce tangente ao filete (ângulo `inicio`) e afina até ao olho."""
    a = np.linspace(0, 2 * math.pi * voltas, int(20 * voltas))
    t = a / a[-1]
    fora = r * (1 - 0.86 * t)
    w = np.minimum(esp * (1 - 0.55 * t), 0.62 * r * 0.86 / voltas)
    ang = inicio + sentido * a
    p = lambda q: np.stack([sc + q * np.cos(ang), zc + q * np.sin(ang)], 1)      # noqa: E731
    A, B = p(fora), p(fora - w)
    qs = [shapely.Polygon([A[i], A[i + 1], B[i + 1], B[i]]).buffer(0.002) for i in range(len(a) - 1)]
    placa(m, F, shapely.union_all(qs + [shapely.Point(sc, zc).buffer(0.15 * r, 4)]).simplify(0.004), d0, d1, mat)


def curva(pts, bicos=(), k=5):
    """Linha suave (Catmull-Rom) pelos pontos (s, z), com cantos vivos nos índices de `bicos`."""
    P = np.asarray(pts, float)
    L = [0, *sorted(bicos), len(P) - 1]
    out = [P[:1]]
    for a, b in zip(L[:-1], L[1:]):
        q = P[a:b + 1]
        if len(q) < 3:
            out.append(q[1:])
            continue
        e = np.vstack([2 * q[0] - q[1], q, 2 * q[-1] - q[-2]])
        for i in range(1, len(e) - 2):
            t = np.linspace(0, 1, k + 1)[1:, None]
            p0, p1, p2, p3 = e[i - 1:i + 3]
            out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    return np.array(shapely.LineString(np.vstack(out)).simplify(0.006).coords)


def concha(m, F, sc, zc, r, d0, d1, mat, k=7, abre=2.6, para=-1, fundo="se_calcario_f", rz=None, r0=0.22):
    """Concha rococó: gomos separados, em leque a partir do umbigo (sc, zc), sobre um fundo com pátina que marca os sulcos."""
    rz = rz or r
    p = lambda a, q: (sc + q * r * math.sin(a), zc + para * q * rz * math.cos(a))      # noqa: E731
    cheio = abre > 6
    A = np.linspace(-abre / 2, abre / 2, k + 1)
    gomos, da = [], A[1] - A[0]
    for a in (A[:-1] + A[1:]) / 2:
        w = da * 0.36
        gomos.append(shapely.Polygon([p(a - w * 0.8, r0), p(a - w, 0.86), p(a - w * 0.5, 0.98), p(a, 1.02), p(a + w * 0.5, 0.98), p(a + w, 0.86), p(a + w * 0.8, r0)]))
    placa(m, F, shapely.union_all([g.buffer(0.022, quad_segs=1) for g in gomos]).buffer(0.004), d0, d0 + 0.008, fundo)
    for g in gomos:
        placa(m, F, g, d0 + 0.008, d1, mat)
    if not cheio:
        placa(m, F, circulo(sc, zc, 0.20 * r, k=8), d0 + 0.008, d1 + 0.02, mat)


def folhas(m, F, linha, n, w, d0, d1, mat, fundo="se_calcario_f"):
    """Grinalda: pares de folhas ao longo de uma linha (s, z), sobre um fundo com pátina."""
    g = shapely.LineString(linha)
    pas = g.length / n
    q = []
    for i in range(n):
        a, b = (np.array(g.interpolate(min((i + e) * pas, g.length)).coords[0]) for e in (0.1, 0.9))
        t = (b - a) / max(np.linalg.norm(b - a), 1e-6)
        nn = np.array([-t[1], t[0]])
        for lado in (-1, 1):
            q.append(shapely.Polygon([a, a + nn * lado * w * 0.75 + t * pas * 0.25, a + nn * lado * w + t * pas * 0.75, a + nn * lado * w * 0.35 + t * pas * 0.78, a + t * pas * 0.62]))
    placa(m, F, shapely.union_all([x.buffer(0.016, quad_segs=1) for x in q]), d0, d0 + 0.008, fundo)
    for x in q:
        placa(m, F, x, d0 + 0.008, d1, mat)


def cordao(m, F, pts, d0, d1, esp, mat):
    """Capeamento que segue uma linha (s, z), com `esp` para cima e a passar as duas faces da parede."""
    P = np.asarray(pts, float)
    placa(m, F, np.vstack([P, P[::-1] + [0, esp]]), d0, d1, mat)
    q = [F.p(*p, d0) for p in P]
    q2 = [F.p(p[0], p[1] + esp, d0) for p in P]
    for i in range(len(P) - 1):                       # face de trás
        face_n(m, [q[i], q[i + 1], q2[i + 1], q2[i]], -F.n3, mat)


# ---------------------------------------------------------------- fachada poente e portal

# recorte do topo da fachada, medido na nuvem (v, z) de sul para norte: curvas contínuas entre os bicos da se27
_FR = [(-9.0, 53.1), (-7.8, 53.12), (-7.2, 53.42), (-6.7, 53.92), (-6.1, 53.95), (-5.6, 54.38), (-5.25, 55.0), (-4.85, 55.25), (-4.3, 55.62), (-3.4, 55.82), (-2.9, 55.95),
       (-2.5, 56.62), (-2.1, 57.42), (-1.72, 57.72), (-1.45, 57.75), (-1.38, 58.10), (-1.10, 58.38), (-0.75, 58.5), (-0.15, 58.5), (0.22, 58.38), (0.50, 58.10), (0.58, 57.75),
       (0.86, 57.72), (1.25, 57.42), (1.70, 56.62), (2.1, 55.95), (2.7, 55.78), (3.4, 55.55), (4.0, 55.18), (4.45, 55.1), (4.8, 54.72), (5.15, 54.2), (5.65, 53.86), (6.05, 53.86),
       (6.5, 53.42), (7.0, 53.12), (7.6, 53.0), (8.6, 53.0)]
_FB = (3, 14, 21, 33)
FRONTAO = curva(_FR, _FB)
QUADRO_F = (-9.0, 8.6, 36.2, 58.7)         # a cal da fachada é uma pintura única, com as escorrências no sítio
QUADRO_A = (-18.85, -13.05, 36.2, 43.78)    # face nascente do anexo sudeste
QUADRO_T = (-3.43, 3.43, 36.0, 53.3)       # e a do fuste da torre outra, igual nas quatro faces


def fachada(m):
    F = O_(FO_U)
    top = np.array(FRONTAO)
    ocu = circulo(SC, 53.6, 1.42, k=36)
    jan = [(-3.2, 47.3), (-2.5, 47.3), (-2.5, 49.28), (-2.68, 49.38), (-2.85, 49.41), (-3.02, 49.38), (-3.2, 49.28)]
    parede(m, F, [(-9.0, 36.2), (8.6, 36.2), *[tuple(p) for p in top[::-1]]], [ocu, jan], mat="se_cal_fachada", quadro=QUADRO_F)
    esp = 0.55
    atras = Face((FO_U + esp, 0), (FO_U + esp, 1), (1, 0))
    parede(m, atras, [(-9.0, 50.5), (8.6, 50.5), *[tuple(p) for p in top[::-1]]])
    cordao(m, F, top, -esp - 0.06, 0.08, 0.10, "se_vinho")
    # filete vinho por baixo do recorte e volutas
    dentro_f = shapely.Polygon([(-9.0, 50), (8.6, 50), *top[::-1]])
    fio = shapely.LineString(top - [0, 0.06]).buffer(0.10, cap_style="flat", quad_segs=1)
    placa(m, F, fio.intersection(dentro_f), 0.0, 0.02, "se_vinho")
    for s, z, r, sg in ((-1.93, 57.16, 0.50, -1), (1.06, 57.16, 0.50, 1), (-5.02, 54.72, 0.44, 1), (4.42, 54.62, 0.44, -1), (-1.16, 58.12, 0.22, -1), (0.27, 58.12, 0.22, 1),
                        (8.05, 52.58, 0.36, 1), (-8.2, 52.62, 0.36, -1)):
        placa(m, F, shapely.Point(s, z).buffer(r + 0.02, 6).intersection(dentro_f).difference(shapely.Point(s, z).buffer(r - 0.03, 6)), 0.0, 0.022, "se_vinho")
        espiral(m, F, s, z, r, 0.0, 0.03, sg, voltas=2.4 if r > 0.3 else 1.6, esp=0.15 if r > 0.3 else 0.08)
    cruz(m, F, SC, 58.55, 60.95, -esp / 2, r=0.045, braco=0.62)
    # óculo: três anéis de cantaria a descer até ao vitral
    r = [1.42, 1.18, 0.96, 0.74]
    d = [0.0, -0.16, -0.34, -0.50]
    placa(m, F, shapely.Polygon(circulo(SC, 53.6, 1.52, k=36), [ocu]), -0.02, 0.07, "se_gres_portal")
    for i in range(3):
        a = circulo(SC, 53.6, r[i], k=36)
        b = circulo(SC, 53.6, r[i + 1], k=36)
        tunel(m, F.pts(a, d[i]), F.pts(a, d[i + 1]), "se_gres_portal")
        for k in range(36):
            j = (k + 1) % 36
            face_n(m, [F.p(*a[k], d[i + 1]), F.p(*a[j], d[i + 1]), F.p(*b[j], d[i + 1] - 0.03), F.p(*b[k], d[i + 1] - 0.03)], F.n3, "se_gres_portal")
    parede(m, F, circulo(SC, 53.6, r[3], k=36), mat="se_vidro", d=d[3] - 0.03)
    rec(m, F, SC - 0.74, SC + 0.74, 53.57, 53.63, d[3] - 0.03, d[3], "se_ferro")
    rec(m, F, SC - 0.03, SC + 0.03, 52.86, 54.34, d[3] - 0.03, d[3], "se_ferro")
    disco = shapely.Polygon(circulo(SC, 53.6, r[3], k=36))
    for k in np.arange(-1.0, 1.01, 0.25):                        # rede de losangos do vitral (se27)
        for sg in (-1, 1):
            placa(m, F, shapely.LineString([(SC + k - 0.8, 53.6 - sg * 0.8), (SC + k + 0.8, 53.6 + sg * 0.8)]).buffer(0.008, cap_style="flat").intersection(disco),
                  d[3] - 0.03, d[3] - 0.015, "se_ferro")
    # janela pequena com portada, a sul do eixo
    tunel(m, F.pts(jan), F.pts(jan, -0.22), "se_gres_portal")
    parede(m, F, jan, mat="se_madeira", d=-0.22)
    rec(m, F, -2.87, -2.83, 47.3, 49.4, -0.22, -0.19, "se_madeira_esc")
    placa(m, F, shapely.Polygon([(-3.45, 47.3), (-2.25, 47.3), (-2.25, 49.42), (-2.55, 49.62), (-2.85, 49.68), (-3.15, 49.62), (-3.45, 49.42)]).difference(shapely.Polygon(jan)), -0.01, 0.05, "se_gres_portal")


def portal(m):
    G, L = "se_gres_portal", "se_gres_moldura"
    F = O_(-14.6)
    H = [3.25, 2.90, 2.55, 2.20, 1.85, 1.50]
    AP = [46.70, 46.30, 45.89, 45.48, 45.07, 44.66]
    ZS, ZI = 39.95, 42.95
    prof = 1.28
    D = [-prof * i / 5 for i in range(6)]
    K = 20
    cont = [arco_quebrado(SC, 2 * h, ZS, ZI, a, K) for h, a in zip(H, AP)]
    b0, b1, zt = -5.22, 4.32, 46.95
    parede(m, F, ret(b0, b1, 36.2, zt), [cont[0]], mat=G)
    for v, n in ((b0, -1), (b1, 1)):
        face_n(m, [(-14.6, v, 36.2), (FO_U, v, 36.2), (FO_U, v, zt), (-14.6, v, zt)], (0, n, 0), G)
    # arquivoltas: cada ordem entra 26 cm e estreita 35 cm; toro na aresta de cada uma
    for i in range(5):
        a, b = cont[i], cont[i + 1]
        tunel(m, F.pts(a, D[i]), F.pts(a, D[i + 1]), L, "se_degrau")
        for k in range(1, len(a)):
            j = (k + 1) % len(a)
            face_n(m, [F.p(*a[k], D[i + 1]), F.p(*a[j], D[i + 1]), F.p(*b[j], D[i + 1]), F.p(*b[k], D[i + 1])], F.n3, L)
        lin = linha_quebrada(SC, H[i] - 0.055, ZI + 0.08, AP[i] - ZI - 0.14, K)
        tubo(m, F.pts(lin, D[i] - 0.02), 0.075, L)
        lin = linha_quebrada(SC, H[i] - 0.20, ZI + 0.08, AP[i] - ZI - 0.30, K)
        tubo(m, F.pts(lin, D[i + 1] + 0.02), 0.045, L, k=5)
    # guarda-chuva exterior do arco
    fora = linha_quebrada(SC, H[0] + 0.22, ZI, AP[0] - ZI + 0.24, K)
    dentro = linha_quebrada(SC, H[0] + 0.02, ZI, AP[0] - ZI + 0.02, K)
    placa(m, F, [*fora, *dentro[::-1]], 0.0, 0.11, L)
    # colunelos: quatro por lado, com base, fuste de calcário e capitel; ábaco corrido em degraus
    for sg in (-1, 1):
        for i in range(1, 5):
            s, d = SC + sg * (H[i] + 0.17), D[i] + 0.13
            c = F.p(s, 0, d)[:2]
            caixa(m, [(c[0] - 0.15, c[1] - 0.15), (c[0] + 0.15, c[1] - 0.15), (c[0] + 0.15, c[1] + 0.15), (c[0] - 0.15, c[1] + 0.15)], ZS - 0.02, ZS + 0.42, G)
            torno(m, c, [(0.145, ZS + 0.42), (0.145, ZS + 0.48), (0.105, ZS + 0.54), (0.125, ZS + 0.60), (0.09, ZS + 0.64)], L, 10, topo=False)
            torno(m, c, [(0.088, ZS + 0.62), (0.082, ZI - 0.48)], ("se_calcario_azul" if i < 4 else L) if sg > 0 else L, 10, topo=False)
            torno(m, c, [(0.115, ZI - 0.50), (0.115, ZI - 0.45), (0.09, ZI - 0.43), (0.12, ZI - 0.30), (0.17, ZI - 0.16), (0.155, ZI - 0.12), (0.19, ZI - 0.05)], L, 8,
                  fundo=True, rot=math.pi / 8)
        for i in range(0, 6):                                  # ábaco: uma laje por ordem
            s0 = SC + sg * (H[i] - 0.09)
            s1 = SC + sg * (H[i - 1] if i else 3.55)
            d0, d1 = D[i] - (0.26 if i < 5 else 0.0), D[i] + 0.09
            rec(m, F, s0, s1, ZI - 0.06, ZI + 0.08, d0 if i < 5 else D[5] - 0.02, d1, L)
    # portas: duas folhas almofadadas, recuadas 1,3 m
    porta = shapely.Polygon(cont[5])
    parede(m, F, porta, mat="se_madeira", d=D[5])
    for lado in (-1, 1):
        a, b = sorted((SC + lado * 0.05, SC + lado * 1.46))
        w = (b - a) / 3
        for z0, z1 in ((40.10, 40.62), (40.70, 41.30), (41.38, 41.98), (42.06, 42.72), (42.95, 43.50), (43.58, 44.05), (44.12, 44.6)):
            for c in range(3):
                q = box(a + c * w + 0.05, z0, a + (c + 1) * w - 0.05, z1).intersection(porta.buffer(-0.07))
                if q.area > 0.02:
                    placa(m, F, q.buffer(0.018, join_style="mitre"), D[5], D[5] + 0.004, "se_madeira_esc")
                    placa(m, F, q, D[5] + 0.004, D[5] + 0.035, "se_madeira")
    rec(m, F, SC - 0.03, SC + 0.03, ZS, 44.55, D[5], D[5] + 0.05, "se_madeira_esc")
    placa(m, F, box(SC - 1.6, 42.78, SC + 1.6, 42.90).intersection(porta), D[5], D[5] + 0.05, "se_madeira_esc")
    caixa_uv(m, -14.35, -13.2, SC - 1.6, SC + 1.6, 39.6, ZS, "se_degrau")
    # pés dos contrafortes, 14 cm mais largos até à imposta
    for v0, v1 in ((-5.4, -3.86), (2.98, 4.5)):
        fora_v = v0 if v0 < 0 else v1
        caixa_uv(m, -14.74, -14.59, v0, v1, 36.2, ZI, G)
        a, b = sorted((fora_v, b0 if v0 < 0 else b1))
        caixa_uv(m, -14.6, FO_U + 0.01, a, b, 36.2, ZI, G)
        # moldura da imposta
        caixa_uv(m, -14.82, FO_U + 0.01, min(v0, v1) - (0.08 if v0 < 0 else -0.0), max(v0, v1) + (0.08 if v0 > 0 else 0.0), ZI - 0.02, ZI + 0.12, "se_gres_escuro")
    # varandim sobre cachorros
    caixa_uv(m, -14.72, FO_U + 0.01, b0 - 0.12, b1 + 0.12, 46.95, 47.14, "se_gres_escuro", fundo=True)
    caixa_uv(m, -14.95, FO_U + 0.01, -4.25, 3.38, 47.02, 47.30, "se_gres_escuro", fundo=True)
    for v in np.linspace(-4.05, 3.18, 11):
        q = [(-14.93, 47.02), (-14.93, 46.86), (-14.80, 46.62), (-14.58, 46.62), (-14.58, 47.02)]
        P = Face((0, v - 0.12), (1, v - 0.12), (0, -1))
        placa(m, P, q, -0.24, 0.0, L)
        face_n(m, [(a, v + 0.12, z) for a, z in q], (0, 1, 0), L)
    # contrafortes por cima do varandim: dois andares, capa inclinada e pináculo com cogulhos
    for v0, v1, v2, v3 in ((-5.15, -3.55, -4.98, -3.62), (2.72, 4.25, 2.78, 4.08)):
        caixa_uv(m, -14.45, FO_U + 0.01, v0, v1, 47.13, 50.55, G)
        loft(m, [quad(-14.57, FO_U + 0.01, v0 - 0.12, v1 + 0.12, 50.55), quad(-14.57, FO_U + 0.01, v0 - 0.12, v1 + 0.12, 50.66),
                 quad(-14.20, FO_U + 0.01, v2, v3, 50.95)], "se_gres_escuro", fundo=True)
        caixa_uv(m, -14.20, -12.75, v2, v3, 50.9, 55.35, G)
        loft(m, [quad(-14.32, -12.63, v2 - 0.12, v3 + 0.12, 55.35), quad(-14.32, -12.63, v2 - 0.12, v3 + 0.12, 55.52)], "se_gres_escuro", fundo=True)
        c = ((v2 + v3) / 2)
        uc = -13.75
        # pináculo: pirâmide com uma fiada de cogulhos bojudos em cada aresta e bola achatada no topo
        loft(m, [quad(uc - 0.42, uc + 0.42, c - 0.45, c + 0.45, 55.5), quad(uc - 0.36, uc + 0.36, c - 0.38, c + 0.38, 55.72), quad(uc - 0.15, uc + 0.15, c - 0.16, c + 0.16, 56.84)], L)
        loft(m, [quad(uc - 0.17, uc + 0.17, c - 0.18, c + 0.18, 56.80), quad(uc - 0.23, uc + 0.23, c - 0.24, c + 0.24, 56.86), quad(uc - 0.23, uc + 0.23, c - 0.24, c + 0.24, 56.93),
                 quad(uc - 0.10, uc + 0.10, c - 0.10, c + 0.10, 56.98)], L, fundo=True)
        for i in range(6):
            z = 55.60 + 0.20 * i
            h = np.interp(z, [55.5, 55.72, 56.84], [0.44, 0.37, 0.155])
            rr = 0.105 - 0.006 * i
            for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                torno(m, (uc + su * h * 0.98, c + sv * h * 1.02), [(0.03, z - 0.07), (rr, z), (rr * 0.9, z + 0.05), (0.03, z + 0.12)], L, 6, fundo=True)


def escadaria_portal(m):
    for i in range(N_POR):
        u0, u1, v0, v1, z = _deg_portal(i)
        caixa_uv(m, u0, u1, v0, v1, z - (0.3 if i < N_POR - 1 else 0.9), z, "se_degrau")
    for i in range(N_ADR):
        u0, u1, v0, v1, z = _deg_adro(i)
        caixa_uv(m, u0, u1, v0, v1, z - (0.3 if i < N_ADR - 1 else 1.2), z, "se_degrau")


# ---------------------------------------------------------------- torre sineira

def torre(m):
    cx, cy = TS_C
    C, V = "se_cal", "se_vinho"

    def fc(nome, h):
        n = {"O": (-1, 0), "E": (1, 0), "S": (0, -1), "N": (0, 1)}[nome]
        A = (cx + n[0] * h, cy + n[1] * h)
        t = (0, 1) if n[0] else (1, 0)
        return Face(A, (A[0] + t[0], A[1] + t[1]), n)

    def cantos(secs, mat, fundo=True, topo=True):
        """Peça nos quatro cantos: secções (h, larg, z), do canto h para dentro."""
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            ss = []
            for h, w, z in secs:
                x = sorted((cx + a * h, cx + a * (h - w)))
                y = sorted((cy + b * h, cy + b * (h - w)))
                ss.append(quad(*x, *y, z))
            loft(m, ss, mat, topo, fundo)

    def anel(h, z0, z1, mat, larg=0.5):
        """Friso corrido a toda a volta (saliente do corpo)."""
        g = box(cx - h, cy - h, cx + h, cy + h).difference(box(cx - h + larg, cy - h + larg, cx + h - larg, cy + h - larg))
        laje(m, g, z0, z1, mat)
        for t in triangulos(g):
            face_n(m, [(*p, z0) for p in t], (0, 0, -1), mat)

    h = 3.43
    # fuste
    ocu = circulo(-0.05, 48.95, 0.44, 0.42, k=20)
    sac = ret(-0.72, 0.18, 47.0, 48.95)
    for n in "OESN":
        F = fc(n, h)
        furos = {"O": [ocu], "S": [sac]}.get(n, [])
        parede(m, F, ret(-h, h, 36.0, 53.3), furos, mat="se_cal_torre", quadro=QUADRO_T)
        rec(m, F, -h, h, 46.95, 47.22, 0.0, 0.05, V) if n != "S" else (rec(m, F, -h, -0.95, 46.95, 47.22, 0, 0.05, V), rec(m, F, 0.42, h, 46.95, 47.22, 0, 0.05, V))
        rec(m, F, -h, h, 51.88, 52.04, 0.0, 0.05, V)
        rec(m, F, -h, h, 52.72, 52.86, 0.0, 0.09, V)
        rec(m, F, -h, h, 52.86, 53.32, 0.0, 0.14, C)
        for s0, s1 in ((-2.10, -1.02), (1.02, 2.10)):
            rec(m, F, s0, s1, 47.2, 51.9, 0.0, 0.05, V)
            sm = (s0 + s1) / 2                               # pendente por baixo da faixa
            placa(m, F, [(s0, 46.96), (s0 + 0.12, 46.72), (s0 + 0.32, 46.62), (sm, 46.28), (s1 - 0.32, 46.62), (s1 - 0.12, 46.72), (s1, 46.96)], 0.0, 0.05, V)
    F = fc("O", h)
    tunel(m, F.pts(ocu), F.pts(ocu, -0.5), C)
    parede(m, F, ocu, mat="se_sombra", d=-0.5)
    F = fc("S", h)
    tunel(m, F.pts(sac), F.pts(sac, -0.25), "se_calcario")
    parede(m, F, sac, mat="se_vidro", d=-0.25)
    for s in (-0.72, -0.27, 0.18):
        rec(m, F, s - 0.035, s + 0.035, 47.0, 48.95, -0.25, -0.2, "se_madeira_esc")
    for z in (47.05, 47.7, 48.3, 48.9):
        rec(m, F, -0.72, 0.18, z - 0.03, z + 0.03, -0.25, -0.2, "se_madeira_esc")
    placa(m, F, box(-0.92, 47.0, 0.38, 49.2).difference(box(-0.72, 47.0, 0.18, 48.95)), 0.0, 0.07, "se_calcario")
    rec(m, F, -1.0, 0.46, 46.82, 47.0, -0.01, 0.62, "se_calcario")
    for a, b in (((-0.95, 0.58), (0.41, 0.58)), ((-0.95, 0.02), (-0.95, 0.58)), ((0.41, 0.02), (0.41, 0.58))):
        p, q = np.array(a), np.array(b)
        for z in (47.95, 47.1):
            barra(m, F.p(p[0], z, p[1]), F.p(q[0], z, q[1]), 0.018, "se_ferro", 4)
        nb = max(int(np.linalg.norm(q - p) / 0.13), 1)
        for i in range(nb + 1):
            r = p + (q - p) * i / nb
            barra(m, F.p(r[0], 47.0, r[1]), F.p(r[0], 47.95, r[1]), 0.010, "se_ferro", 4)
    # cunhais: soco, fuste, capitel de folhas e cornija
    cantos([(3.72, 1.32, 36.0), (3.72, 1.32, 40.55)], V, fundo=False, topo=False)
    cantos([(3.82, 1.52, 40.55), (3.82, 1.52, 40.72), (3.70, 1.30, 40.85), (3.70, 1.30, 40.95), (3.55, 1.08, 41.1)], V)
    cantos([(3.55, 1.08, 41.05), (3.55, 1.08, 51.95)], V, fundo=False, topo=False)
    cantos([(3.64, 1.24, 51.92), (3.64, 1.24, 52.02), (3.56, 1.08, 52.06), (3.58, 1.12, 52.30), (3.72, 1.38, 52.60), (3.86, 1.62, 52.78)], V)
    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):                                # volutas e folhas do capitel
        for h_, z, r in ((3.62, 52.28, 0.13), (3.74, 52.60, 0.15)):
            for t in (0.0, 0.55, 1.08):
                for p in ((cx + a * h_, cy + b * (3.60 - t)), (cx + a * (3.60 - t), cy + b * h_)):
                    torno(m, p, [(0.03, z - 0.2), (r * 0.8, z - 0.08), (r, z + 0.04), (0.04, z + 0.12)], V, 6, fundo=True)
    cantos([(3.80, 1.55, 52.78), (3.86, 1.62, 52.90), (3.95, 1.75, 53.0), (3.95, 1.75, 53.12), (4.06, 1.92, 53.2), (4.06, 1.92, 53.32)], V)
    laje(m, box(cx - 3.57, cy - 3.57, cx + 3.57, cy + 3.57), 53.2, 53.32, C)
    # falhas da pintura das pilastras, com a pedra à vista (se40)
    F = fc("O", 3.55)
    for cont, z in (([(-3.44, 41.3), (-2.92, 41.25), (-2.86, 42.0), (-2.72, 42.7), (-2.66, 43.9), (-2.78, 44.8), (-3.30, 44.95), (-3.46, 44.6), (-3.40, 43.2)], 0),
                    ([(2.66, 47.05), (3.42, 46.95), (3.46, 48.4), (3.36, 49.2), (2.86, 49.3), (2.70, 48.6)], 1)):
        g = shapely.segmentize(shapely.Polygon(cont), 0.22)
        r_ = np.random.default_rng(7 + z)
        g = shapely.Polygon(np.array(g.exterior.coords)[:-1] + r_.normal(0, 0.035, (len(g.exterior.coords) - 1, 2))).buffer(0)
        f_ = shapely.affinity.translate(g, 0.10, -0.06).union(g.buffer(0.035, quad_segs=1)).union(shapely.affinity.translate(g, -0.05, 0.08)).intersection(box(-3.54, 40, 3.54, 60))
        placa(m, F, f_, 0.0, 0.02, "se_calcario")
        placa(m, F, g, 0.02, 0.045, "se_gres_cunhal" if z == 0 else "se_gres_portal")
    placa(m, fc("S", 3.55), shapely.Polygon([(-3.05, 49.0), (-2.82, 48.9), (-2.78, 50.0), (-2.90, 50.6), (-3.02, 50.4)]), 0.0, 0.012, "se_calcario")
    F = fc("O", 3.72)
    placa(m, F, shapely.Polygon([(2.46, 37.0), (3.62, 37.0), (3.60, 38.3), (3.42, 38.62), (3.30, 38.5), (3.16, 38.95), (3.02, 38.9), (2.92, 39.2), (2.74, 39.12), (2.70, 38.7), (2.56, 38.6), (2.50, 38.2)]), 0.0, 0.010, "se_gres_portal_b")
    # andar dos relógios
    h = 3.13
    for n in "OESN":
        F = fc(n, h)
        parede(m, F, ret(-h, h, 53.3, 54.95), mat=C)
        placa(m, F, circulo(0, 53.98, 0.70, k=28), 0.0, 0.09, "se_relogio_aro")
        placa(m, F, circulo(0, 53.98, 0.62, k=28), 0.09, 0.11, "se_relogio")
        for k in range(12):
            a = k * math.pi / 6
            e, f = np.array([math.sin(a), math.cos(a)]), np.array([math.cos(a), -math.sin(a)]) * 0.022
            c = np.array([0, 53.98])
            placa(m, F, [c + e * 0.42 - f, c + e * 0.42 + f, c + e * 0.57 + f, c + e * 0.57 - f], 0.11, 0.12, "se_ferro")
        for a, L, w in ((math.radians(118), 0.34, 0.032), (math.radians(125) if n == "S" else math.radians(140), 0.48, 0.022)):
            a = -a if n in "ON" else a                        # nestas faces s corre para a esquerda de quem olha
            e, f = np.array([math.sin(a), math.cos(a)]), np.array([math.cos(a), -math.sin(a)]) * w
            c = np.array([0, 53.98])
            placa(m, F, [c - e * 0.08 - f, c - e * 0.08 + f, c + e * L + f * 0.4, c + e * L - f * 0.4], 0.12, 0.135, "se_ferro")
        rec(m, F, -h, h, 54.80, 54.97, 0.0, 0.10, C)
        rec(m, F, -h, h, 54.97, 55.12, 0.0, 0.17, C)
    cantos([(3.92, 1.70, 53.32), (3.92, 1.70, 53.40), (3.72, 1.50, 53.52), (3.52, 1.30, 53.80), (3.40, 1.18, 54.2), (3.36, 1.14, 54.6), (3.42, 1.22, 54.68),
            (3.42, 1.22, 54.76), (3.34, 1.12, 54.80), (3.34, 1.12, 54.94), (3.44, 1.24, 54.98), (3.44, 1.24, 55.06), (3.28, 1.06, 55.16)], V)
    # andar dos sinos: um vão em arco por face, câmara aberta, um sino em cada vão
    vao = arco_redondo(0, 1.42, 55.25, 57.88, k=14)
    h, e = 3.10, 0.85
    for n in "OESN":
        F = fc(n, h)
        parede(m, F, ret(-h, h, 54.95, 59.7), [vao], mat=C)
        tunel(m, F.pts(vao), F.pts(vao, -e), C)
        parede_furada(m, F, ret(-(h - e), h - e, 54.95, 59.2), [vao], C, -e, -1)
        placa(m, F, shapely.Polygon(arco_redondo(0, 1.86, 55.25, 57.88, k=14)).difference(shapely.Polygon(vao)), -0.01, 0.06, V)
        for s0, s1 in ((-2.24, -1.75), (1.75, 2.24)):
            rec(m, F, s0, s1, 55.1, 58.9, 0.0, 0.035, C)
        rec(m, F, -h, h, 58.88, 59.0, 0.0, 0.09, V)
        rec(m, F, -h, h, 59.0, 59.28, 0.0, 0.14, C)
        rec(m, F, -h, h, 59.28, 59.45, 0.0, 0.28, C)
        rec(m, F, -h, h, 59.45, 59.62, 0.0, 0.42, C)
        # sino e cabeçalho verde
        d = -0.50
        c = F.p(0, 0, d)[:2]
        torno(m, c, [(0.54, 55.52), (0.55, 55.58), (0.45, 55.78), (0.35, 56.08), (0.31, 56.42), (0.23, 56.56), (0.06, 56.62)], "se_bronze", 14, fundo=True)
        barra(m, (c[0], c[1], 55.45), (c[0], c[1], 55.9), 0.05, "se_ferro", 5)
        placa(m, F, [(-0.42, 56.62), (0.42, 56.62), (0.42, 56.80), (0.26, 56.88), (0.26, 57.05), (0.36, 57.18), (0.30, 57.36), (0.20, 57.42), (0.20, 57.80), (-0.20, 57.80),
                     (-0.20, 57.42), (-0.30, 57.36), (-0.36, 57.18), (-0.26, 57.05), (-0.26, 56.88), (-0.42, 56.80)], d - 0.12, d + 0.12, "se_verde")
        face_n(m, [F.p(s, z, d - 0.12) for s, z in ((-0.26, 56.62), (0.26, 56.62), (0.2, 57.8), (-0.2, 57.8))], -F.n3, "se_verde")
        barra(m, F.p(-0.74, 56.72, d), F.p(0.74, 56.72, d), 0.04, "se_ferro", 5)
    hi = h - e
    face_n(m, quad(cx - hi, cx + hi, cy - hi, cy + hi, 55.0), (0, 0, 1), C)
    face_n(m, quad(cx - hi, cx + hi, cy - hi, cy + hi, 59.2), (0, 0, -1), C)
    cantos([(3.24, 1.0, 55.1), (3.24, 1.0, 58.88)], V, fundo=False, topo=False)
    cantos([(3.32, 1.12, 58.86), (3.32, 1.12, 58.98), (3.28, 1.06, 59.0), (3.40, 1.22, 59.26), (3.52, 1.36, 59.30), (3.52, 1.36, 59.42), (3.68, 1.56, 59.50),
            (3.68, 1.56, 59.60), (3.74, 1.62, 59.64), (3.74, 1.62, 59.70)], V)
    laje(m, box(cx - 3.52, cy - 3.52, cx + 3.52, cy + 3.52), 59.58, 59.68, C)
    # ático e cúpula em sino, lanternim, figura e cruz
    torno(m, TS_C, [(3.02, 59.66, 24), (3.02, 60.22, 24), (2.78, 60.34, 12), (2.46, 60.52, 7), (2.22, 60.78, 4.6), (2.10, 61.10, 3.8), (1.97, 61.50, 3.4), (1.79, 61.92, 3.1),
                     (1.55, 62.32, 2.8), (1.20, 62.66, 2.6), (0.88, 62.88, 2.5), (0.72, 63.0, 2.5)], "se_cal_velha", 40)
    torno(m, TS_C, [(0.72, 62.98), (0.64, 63.12), (0.60, 63.70), (0.66, 63.74), (0.66, 63.80)], "se_cal_velha", 8, rot=math.pi / 8)
    torno(m, TS_C, [(0.72, 63.78), (0.72, 63.86), (0.62, 63.88), (0.55, 64.04), (0.36, 64.16), (0.12, 64.2)], V, 14, fundo=True)
    for n in "OESN":                                             # óculos ovais das quatro faces da cúpula
        F = fc(n, 0.0)
        zs, rs = (60.52, 60.78, 61.10, 61.50, 61.92), (2.46, 2.22, 2.10, 1.97, 1.79)
        an = np.linspace(0, 2 * math.pi, 24, endpoint=False)
        L = [[(0.0 + rx * math.cos(t), 61.02 + rz * math.sin(t)) for t in an] for rx, rz in ((0.60, 0.42), (0.46, 0.28))]
        P3 = lambda q, e: F.p(q[0], q[1], float(np.interp(q[1], zs, rs)) + e)      # noqa: E731, B023
        for i in range(24):                                     # aro pintado que segue a curva da cúpula
            j = (i + 1) % 24
            fo_, de_ = L
            c3 = np.array(F.p(0, 61.02, 2.05))
            face_n(m, [P3(fo_[i], 0.09), P3(fo_[j], 0.09), P3(de_[j], 0.09), P3(de_[i], 0.09)], F.n3, V)
            q = [P3(fo_[i], -0.12), P3(fo_[j], -0.12), P3(fo_[j], 0.09), P3(fo_[i], 0.09)]
            face_n(m, q, np.mean(q, 0) - c3, V)
            q = [P3(de_[i], -0.12), P3(de_[j], -0.12), P3(de_[j], 0.09), P3(de_[i], 0.09)]
            face_n(m, q, c3 - np.mean(q, 0), V)
    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):            # pináculos em urna
        p = (cx + a * 2.82, cy + b * 2.82)
        q = lambda r, z: quad(p[0] - r, p[0] + r, p[1] - r, p[1] + r, z)      # noqa: E731, B023
        loft(m, [q(0.50, 59.68), q(0.50, 59.98), q(0.44, 60.04), q(0.38, 60.22)], "se_pinaculo")
        torno(m, p, [(0.20, 60.20), (0.17, 60.36), (0.30, 60.52), (0.42, 60.70), (0.34, 60.78)], V, 10, topo=False)      # taça vinho; coroa de pedra gasta (se39)
        torno(m, p, [(0.34, 60.78), (0.38, 60.86), (0.50, 60.98), (0.42, 61.06), (0.30, 61.16), (0.36, 61.24),
                     (0.24, 61.36), (0.15, 61.50), (0.20, 61.62), (0.17, 61.78), (0.05, 61.90)], "se_pinaculo", 10)
    # figura de ferro, fina e espalmada: manto, asas caídas, cabeça e braço erguido (se39)
    f_ = "se_ferro"
    torno(m, TS_C, [(0.05, 64.18), (0.12, 64.30), (0.05, 64.42)], f_, 8)
    torno(m, TS_C, [(0.045, 64.40), (0.075, 64.75), (0.085, 65.20), (0.11, 65.58), (0.06, 65.78), (0.035, 65.84), (0.06, 65.92), (0.055, 66.02), (0.01, 66.10)], f_, 8)
    F = fc("O", 0.0)
    for sg in (-1, 1):
        placa(m, F, [(sg * 0.05, 65.62), (sg * 0.15, 65.70), (sg * 0.17, 65.30), (sg * 0.12, 64.92), (sg * 0.07, 65.15)], -0.02, 0.02, f_)
    barra(m, F.p(0.08, 65.60, 0), F.p(-0.30, 65.88, 0), 0.022, f_, 5)
    cruz(m, fc("S", 0.0), 0.0, 66.1, 67.35, 0.0, r=0.022, braco=0.30)


# ---------------------------------------------------------------- torreão noroeste

def torreao(m):
    u0, u1, v0, v1 = TN
    G = "se_gres_cunhal"
    faces = {"O": (O_(u0), v0, v1), "N": (N_(v1), u0, u1), "E": (E_(u1), v0, v1), "S": (S_(v0), u0, u1)}
    for k, (F, a, b) in faces.items():
        zb = 41.45 if k in "ON" else 40.0
        zon = []
        for s0, sg in ((a, 1), (b, -1)):
            if (k, s0) in (("S", u1), ("E", v0)):
                continue
            zon.append((dentes(s0, sg, zb, 48.35, 0.52, 0.95), G))
            zon.append((box(min(s0, s0 + sg * 0.95), 48.35, max(s0, s0 + sg * 0.95), 52.95), G))
        furos, oc, fr = [], None, None
        if k in "ON":
            sc = (a + b) / 2
            oc = circulo(sc, 49.45, 0.48, 0.32, k=20)
            fr = arco_redondo(sc + 0.1, 0.42, 42.6, 44.55, k=6) if k == "O" else ret(sc - 0.045, sc + 0.045, 46.5, 47.85)
            furos = [oc, fr]
        parede(m, F, ret(a, b, 36.2, 53.0), furos, zon)
        if oc:
            tunel(m, F.pts(oc), F.pts(oc, -0.55), G)
            parede(m, F, oc, mat="se_sombra", d=-0.55)
            placa(m, F, shapely.Polygon(circulo(sc, 49.45, 0.64, 0.47, k=20)).difference(shapely.Polygon(oc)), -0.01, 0.06, G)
            tunel(m, F.pts(fr), F.pts(fr, -0.4), "se_cal" if k == "N" else G)
            parede(m, F, fr, mat="se_sombra" if k == "N" else "se_gres_portal", d=-0.4 if k == "N" else -0.12)
            rec(m, F, a, b, 36.2, 41.40, 0.0, 0.12, "se_cal")
            rec(m, F, a - 0.02, b + 0.02, 41.38, 41.52, 0.0, 0.17, G)
    g = lambda e: box(u0 - e, v0 - e * 0, u1 + e, v1 + e)     # noqa: E731
    laje(m, g(0.13), 48.30, 48.46, G)
    for t in triangulos(g(0.13)):
        face_n(m, [(*p, 48.30) for p in t], (0, 0, -1), G)
    # capitéis de folhas nos cantos, com a cornija por cima
    for (a, su), (b, sv) in (((u0, -1), (v1, 1)), ((u1, 1), (v1, 1)), ((u0, -1), (v0, -1))):
        w = 0.95
        q = lambda e, z: quad(*sorted((a + su * e, a - su * (w + e))), *sorted((b + sv * e, b - sv * (w + e))), z)   # noqa: E731, B023
        loft(m, [q(0.03, 52.0), q(0.07, 52.06), q(0.03, 52.12), q(0.05, 52.35), q(0.20, 52.72)], G, fundo=True)
        loft(m, [q(0.28, 52.72), q(0.28, 52.82), q(0.38, 52.90), q(0.42, 53.04), q(0.42, 53.12)], G, fundo=True)
        for t in (0.05, 0.48, 0.90):
            for p in ((a + su * 0.10, b - sv * t), (a - su * t, b + sv * 0.10)):
                torno(m, p, [(0.03, 52.26), (0.13, 52.42), (0.16, 52.58), (0.04, 52.70)], G, 6, fundo=True)
    laje(m, box(u0 - 0.10, v0, u1 + 0.10, v1 + 0.10), 52.92, 53.06, "se_cal")
    c = ((u0 + u1) / 2, (v0 + v1) / 2)
    e = 0.12
    q = [(u0 - e, v0 - e), (u1 + e, v0 - e), (u1 + e, v1 + e), (u0 - e, v1 + e)]
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        agua(m, [(*a, 53.2), (*b, 53.2), (*c, 54.4)], "se_telha_velha")
        cumeeira(m, (*a, 53.24), (*c, 54.42), "se_telha_velha")


# ---------------------------------------------------------------- naves e transepto

def naves(m):
    N = N_(VN)
    jan = [ret(4.98, 5.44, 45.75, 47.65), ret(0.88, 1.33, 43.0, 44.45)]
    parede(m, N, ret(TN[1], 10.2, 36.2, 51.9), jan)
    for j in jan:
        tunel(m, N.pts(j), N.pts(j, -0.35), "se_gres_cunhal")
        parede(m, N, j, mat="se_vidro", d=-0.35)
    # vão antigo tapado e caiado, junto ao transepto (se16)
    arco = [(6.95, 40.6), (10.15, 40.6), (10.15, 46.0), (9.6, 46.55), (8.9, 46.8), (8.2, 46.8), (7.5, 46.5), (6.95, 46.0)]
    placa(m, N, arco, 0.0, 0.18, "se_cal")
    placa(m, N, [(6.88, 45.92), (7.5, 46.46), (8.2, 46.78), (8.9, 46.78), (9.6, 46.52), (10.15, 45.98), (10.15, 46.12), (9.6, 46.68), (8.9, 46.95), (8.2, 46.95), (7.5, 46.64), (6.88, 46.08)],
          0.0, 0.26, "se_gres_cunhal")
    S = S_(VS)
    parede(m, S, ret(-5.9, TR["SO"][0], 36.2, 51.8))
    # cimalha e beirado das colaterais e da nave central
    for F, a, b, z in ((N, TN[1], 10.2, 51.95), (S, -5.9, 12.25, 51.85)):
        rec(m, F, a, b, z - 0.55, z - 0.42, 0.0, 0.06, "se_cal")
        rec(m, F, a, b, z - 0.22, z - 0.08, 0.0, 0.14, "se_cal")
        rec(m, F, a, b, z - 0.08, z + 0.02, 0.0, 0.22, "se_cal")
        fiada_beirado(m, F, a, b, z, 0.26)
    rec(m, S, -5.9, TR["SO"][0], 50.86, 51.01, 0.0, 0.05, "se_vinho")      # faixa vinho por baixo da cimalha, só vista a sul (Street View, 2009 e 2014)
    for F, z in ((N_(CN), 54.3), (S_(CS), 54.3)):
        parede(m, F, ret(FO_U + 0.5, 16.0, 53.9, 55.45))
        rec(m, F, FO_U + 0.55, 12.3, 54.9, 55.02, 0.0, 0.06, "se_cal")
        rec(m, F, FO_U + 0.55, 12.3, 55.22, 55.42, 0.0, 0.14, "se_cal")
        fiada_beirado(m, F, FO_U + 0.55, 12.2, 55.38, 0.2)
    u0 = FO_U + 0.55
    zc, vc = 57.78, (CN + CS) / 2
    agua(m, [(u0, CN + 0.22, 55.52), (12.95, CN + 0.22, 55.52), (12.95, vc, zc), (u0, vc, zc)])
    agua(m, [(u0, CS - 0.22, 55.42), (12.95, CS - 0.22, 55.42), (12.95, vc, zc), (u0, vc, zc)])
    cumeeira(m, (u0, vc, zc + 0.03), (12.95, vc, zc + 0.03))
    face_n(m, [(12.94, CN, 55.6), (12.94, CS, 55.5), (12.94, vc, zc - 0.02)], (1, 0, 0), "se_beirado")
    agua(m, [(TN[1], VN + 0.25, 52.08), (10.2, VN + 0.25, 52.08), (10.2, CN, 54.42), (TN[1], CN, 54.42)])
    agua(m, [(u0, TN[2] + 0.02, 52.68), (TN[1], TN[2] + 0.02, 52.68), (TN[1], CN, 54.42), (u0, CN, 54.42)])
    agua(m, [(10.2, 7.95, 52.94), (12.3, 7.95, 52.94), (12.3, CN, 54.42), (10.2, CN, 54.42)])
    st = TS_C[1] + 3.43
    zt = 51.98 + (st - VS + 0.25) * (54.38 - 51.98) / (CS - VS + 0.25)
    agua(m, [(-5.97, VS - 0.25, 51.98), (12.3, VS - 0.25, 51.98), (12.3, CS, 54.38), (-5.97, CS, 54.38)])
    agua(m, [(u0, st, zt), (-5.97, st, zt), (-5.97, CS, 54.38), (u0, CS, 54.38)])


def _tr_face(a, b, n, ref):
    """Face entre dois cantos do transepto com s igual à coordenada `ref` (0 = u, 1 = v), apesar do pequeno desvio."""
    a, b = np.array(a, float), np.array(b, float)
    p0 = a + (b - a) * (0 - a[ref]) / (b[ref] - a[ref])
    p1 = a + (b - a) * (1 - a[ref]) / (b[ref] - a[ref])
    return Face(p0, p1, n)


def janela_gotica(m, F, sc, w_f, w_d, zs, zimp, zap, ze, prof, mat, lumes=2, rosa=True, aro=0.32, tapada=None):
    """Janelão ogival com o vão a afunilar por ordens e a rede de dois lumes. w_f/w_d: vão de fora e de dentro; zap: fecho do
    arco de fora; ze: altura a que a soleira sobe para dentro."""
    k = 14
    w2 = (w_f + w_d) / 2
    dz = (w_f - w_d) / 2
    mat_b = mat + "_b"
    c0 = arco_quebrado(sc, w_f, zs, zimp, zap, k)
    c1 = arco_quebrado(sc, w2, zs + ze / 2, zimp, zap - dz * 0.55, k)
    c2 = arco_quebrado(sc, w_d, zs + ze, zimp, zap - dz * 1.1, k)
    tunel(m, F.pts(c0), F.pts(c0, -prof * 0.35), mat_b)
    for a, b, d0, d1 in ((c0, c1, -prof * 0.35, -prof * 0.5), (c1, c2, -prof * 0.7, -prof)):
        for i in range(len(a)):
            j = (i + 1) % len(a)
            q = [F.p(*a[i], d0), F.p(*a[j], d0), F.p(*b[j], d1), F.p(*b[i], d1)]
            face_n(m, q, F.n3, mat_b)
    tunel(m, F.pts(c1, -prof * 0.5), F.pts(c1, -prof * 0.7), mat_b)
    for c, r, d in ((c0, 0.075, -0.07), (c1, 0.075, -prof * 0.5)):       # duas arquivoltas em toro, da soleira ao fecho (se01, se32)
        q = np.array([*c[1:], c[0]])
        q[:, 0] += np.sign(sc - q[:, 0]) * r * 0.55
        q[:, 1] -= np.where(q[:, 1] > zimp, r * 0.45, 0)
        tubo(m, F.pts(q, d), r, mat_b, k=6)
    if aro:
        k2 = 13
        dn = linha_quebrada(sc, w_f / 2, zimp, zap - zimp, k2)
        fo = linha_quebrada(sc, w_f / 2 + aro, zimp, zap - zimp + aro * 1.12, k2)
        aduelas_arco(m, F, dn, fo, [mat_b, mat_b, mat], saliencia=0.06)
    if tapada:
        parede(m, F, c2, mat=tapada, d=-prof)
        return c0
    lum = []
    zl = zimp - 0.05
    if lumes == 2:
        mai = 0.20 * w_d                                      # mainel largo e lumes estreitos (se01, se32)
        g = (w_d - 0.12 - mai) / 2
        for sg in (-1, 1):
            lum.append(arco_quebrado(sc + sg * (g + mai) / 2, g, zs + ze + 0.02, zl, zl + g * 0.95, 8))
    fur = list(lum)
    if rosa:
        fur.append(circulo(sc, (zl + (zap - dz * 1.1)) / 2 + 0.20, 0.20, k=12))
    parede(m, F, c2, fur, mat=mat_b, d=-prof)
    for q in fur:
        tunel(m, F.pts(q, -prof), F.pts(q, -prof - 0.14), mat_b)
    parede(m, F, c2, mat="se_vitral", d=-prof - 0.14)
    if lumes == 2:                                               # mainel com colunelo e remate ogival de cada lume
        barra(m, F.p(sc, zs + ze, -prof + 0.02), F.p(sc, zl + 0.05, -prof + 0.02), 0.055, mat_b, 6)
        for q in lum:
            placa(m, F, shapely.LineString([*q[1:], q[0]]).buffer(0.045, cap_style="flat").difference(shapely.Polygon(q)).intersection(shapely.Polygon(c2)), -prof - 0.01, -prof + 0.05, mat_b)
    for q in lum:                                                # caixilhos do vitral
        a, b = q[0][0], q[1][0]
        for z in np.arange(zs + ze + 0.7, zl, 0.75):
            rec(m, F, a, b, z - 0.02, z + 0.02, -prof - 0.14, -prof - 0.10, "se_ferro")
    return c0


def transepto(m):
    G = "se_gres_cab"
    SO, SE, NE, NO, K1 = (np.array(TR[k]) for k in ("SO", "SE", "NE", "NO", "K1"))
    ze = 56.45
    uc_s, uc_n = 16.95, 16.15
    zc = 57.92
    # face sul: empena, janelão tapado pelo vitral, soco de grés e cunhal nascente
    F = _tr_face(SO, SE, (0, -1), 0)
    c0 = arco_quebrado(16.1, 2.0, 43.9, 51.7, 53.5, 14)
    zon = [(degraus([(SO[0], 47.0), (16, 47.4), (SE[0], 48.0)], 36.0), G), (dentes(SE[0], -1, 47.0, 56.3, 0.95, 1.5, solto=True), G), (box(20, 56.29, 22, 57), G)]
    parede(m, F, [(SO[0], 36.2), (SE[0], 36.2), (SE[0], ze), (uc_s, zc - 0.1), (SO[0], ze)], [c0], zon)
    janela_gotica(m, F, 16.1, 2.0, 1.2, 43.9, 51.7, 53.5, 0.5, 0.75, "se_gres_portal", aro=0.3)
    # face norte: empena, faixa vertical de grés, porta tapada
    F = _tr_face(NO, NE, (0, 1), 0)
    porta = arco_redondo(14.75, 1.15, 40.7, 42.4, k=8)
    zon = [(degraus([(NO[0], 48.4), (11.0, 48.0), (11.4, 46.3), (14.5, 46.8), (17, 47.2), (19.6, 47.2), (NE[0], 47.6)], 36.0), G),
           (dentes(16.2, -1, 46.6, 49.6, 0.50, 0.85, solto=True).union(dentes(16.19, 1, 46.6, 49.6, 0.45, 0.75, solto=True)).union(dentes(16.2, -1, 49.6, 51.9, 0.30, 0.50, solto=True)).union(dentes(16.19, 1, 49.6, 51.9, 0.26, 0.45, solto=True)), G), (dentes(NE[0], -1, 47.0, 56.4, 1.05, 1.45, solto=True), G)]
    parede(m, F, [(NO[0], 36.2), (NE[0], 36.2), (NE[0], ze), (uc_n, zc - 0.1), (NO[0], ze)], [porta], zon)
    tunel(m, F.pts(porta), F.pts(porta, -0.12), G)
    parede(m, F, porta, mat="se_cal", d=-0.12)
    for a, b in ((11.45, 14.05), (15.45, NE[0])):
        rec(m, F, a, b, 36.2, 42.3, 0.0, 0.10, G)
    # contrafortes baixos dos cantos norte
    loft(m, [quad(NO[0] - 0.02, 11.45, 13.0, NO[1] + 0.62, 36.2), quad(NO[0] - 0.02, 11.45, 13.0, NO[1] + 0.62, 45.7), quad(NO[0] - 0.02, 11.45, 13.0, NO[1] + 0.07, 46.4)], G)
    loft(m, [quad(20.0, NE[0] + 0.55, 12.2, NE[1] + 0.45, 36.2), quad(20.0, NE[0] + 0.55, 12.2, NE[1] + 0.45, 46.0), quad(20.0, NE[0] + 0.05, 12.2, NE[1] + 0.05, 46.75)], G)
    # face nascente, por cima da abside e dos absidíolos
    F = _tr_face(SE, NE, (1, 0), 1)
    zon = [(degraus([(SE[1], 48.4), (-12.0, 49.0), (-10.7, 49.9), (-10.6, 50.6), (10.4, 50.6), (10.8, 49.9), (11.6, 48.4), (13.0, 47.4), (NE[1], 47.2)], 36.0), G),
           (dentes(SE[1], 1, 48.0, 56.4, 0.80, 1.3, solto=True), G), (dentes(NE[1], -1, 47.0, 56.4, 0.95, 1.35, solto=True), G)]
    parede(m, F, ret(SE[1], NE[1], 36.2, ze), [], zon)
    rec(m, F, SE[1], AS[2], 36.2, 41.3, 0.0, 0.12, G)
    Fs = _tr_face(SO, SE, (0, -1), 0)
    rec(m, Fs, 14.0, SE[0] + 0.12, 36.2, 41.3, 0.0, 0.12, G)
    # face poente: braço sul por cima da colateral e do anexo; braço norte livre
    F = _tr_face(SO, (12.2, 7.95), (-1, 0), 1)
    parede(m, F, ret(SO[1], 7.95, 36.2, ze), [], [(dentes(SO[1], 1, 47.0, 56.4, 0.6, 1.0), G)])
    F = _tr_face(K1, NO, (-1, 0), 1)
    parede(m, F, ret(K1[1], NO[1], 36.2, ze), [], [(box(9.85, 36, 14, 47.6), G)])
    F = Face((0, 7.95), (1, 7.95), (0, -1))
    parede(m, F, ret(10.2, 12.2, 50.0, ze + 0.1))
    # cimalhas e telhado de duas águas com o bico do braço norte mais largo
    for A, B, n, r in ((SE, NE, (1, 0), 1), (SO, (12.2, 7.95), (-1, 0), 1), (K1, NO, (-1, 0), 1)):
        F = _tr_face(A, B, n, r)
        rec(m, F, A[1], B[1], ze - 0.20, ze - 0.02, 0.0, 0.12, "se_cal")
        fiada_beirado(m, F, A[1], B[1], ze + 0.03, 0.22, "se_telha_velha")
    es, en = SO[1] - 0.12, NE[1] + 0.12
    cs, cn = (uc_s, es, zc), (uc_n, en, zc)
    ck = tuple(np.array(cs) + (np.array(cn) - cs) * (7.8 - es) / (en - es))
    zb = 56.58
    agua(m, [(SE[0] + 0.24, es - 0.2, zb), (NE[0] + 0.24, en, zb), cn, cs], "se_telha_velha")
    agua(m, [(SO[0] - 0.24, es, zb), cs, ck, (SO[0] - 0.24, 7.8, zb)], "se_telha_velha")
    agua(m, [(K1[0] - 0.24, 7.8, 56.40), ck, cn, (NO[0] - 0.24, NO[1] + 0.12, 56.40)], "se_telha_velha")
    cumeeira(m, (cs[0], cs[1], zc + 0.03), (cn[0], cn[1], zc + 0.03), "se_telha_velha")
    # sineta de grés no telhado, sobre o braço norte (se37)
    F = O_(12.35)
    arc = arco_redondo(9.1, 0.72, 57.35, 58.35, k=8)
    corpo = [(8.35, 56.4), (9.85, 56.4), (9.85, 58.95), (9.1, 59.45), (8.35, 58.95)]
    parede(m, F, corpo, [arc], mat="se_gres_cunhal")
    parede(m, E_(12.95), corpo, [arc], mat="se_gres_cunhal")
    tunel(m, F.pts(arc), F.pts(arc, -0.6), "se_gres_cunhal")
    for (a, b), n in ((((8.35, 56.4), (8.35, 58.95)), (0, -1, 0)), (((9.85, 56.4), (9.85, 58.95)), (0, 1, 0)), (((8.27, 58.92), (9.1, 59.47)), (0, -1, 1)),
                      (((9.93, 58.92), (9.1, 59.47)), (0, 1, 1))):
        face_n(m, [(12.33, *a), (12.97, *a), (12.97, *b), (12.33, *b)], n, "se_gres_cunhal")
    for v in (8.5, 9.7):
        torno(m, (12.65, v), [(0.12, 58.95), (0.17, 59.12), (0.09, 59.26), (0.11, 59.42), (0.02, 59.66)], "se_gres_cunhal", 8, fundo=True)


# ---------------------------------------------------------------- cabeceira

def cachorrada(m, F, a, b, z, passo=0.55, mat="se_gres_cab", h=0.30, d=0.24):
    n = max(int((b - a) / passo), 1)
    for i in range(n):
        s = a + (i + 0.5) * (b - a) / n
        P0, P1 = F.p(s - 0.10, 0, 0), F.p(s + 0.10, 0, 0)
        q = [(0.0, z), (0.0, z - h), (d * 0.45, z - h), (d, z - h * 0.35), (d, z)]
        for P, sg in ((P0, -1), (P1, 1)):
            face_n(m, [(P[0] + F.n[0] * e, P[1] + F.n[1] * e, zz) for e, zz in q], np.array([*F.t, 0]) * sg, mat)
        for (e0, z0), (e1, z1), nn in zip(q[1:-1], q[2:], ((0, -1), (1, -1), (1, 0))):
            face_n(m, [F.p(s - 0.10, z0, e0), F.p(s + 0.10, z0, e0), F.p(s + 0.10, z1, e1), F.p(s - 0.10, z1, e1)], F.n3 * nn[0] + np.array([0, 0, nn[1]]), mat)


def _fora(P, e):
    """Linha aberta P (sentido dos ponteiros) afastada e para fora, com cantos vivos."""
    P = np.asarray(P, float)
    T = np.diff(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    N = np.stack([-T[:, 1], T[:, 0]], 1)
    out = [P[0] + N[0] * e]
    for i in range(1, len(P) - 1):
        b = N[i - 1] + N[i]
        out.append(P[i] + b * (e / (1 + N[i - 1] @ N[i])))
    out.append(P[-1] + N[-1] * e)
    return np.array(out)


def fita(m, P, e0, e1, z0, z1, mat, z1b=None):
    """Friso ao longo da linha P: do afastamento e0 ao e1, de z0 a z1 (z1b: cota do lado da parede, para a pingadeira)."""
    a, b = _fora(P, e0), _fora(P, e1)
    z1b = z1 if z1b is None else z1b
    for i in range(len(P) - 1):
        n = np.array([*(b[i] - a[i] + b[i + 1] - a[i + 1]), 0.0])
        face_n(m, [(*b[i], z0), (*b[i + 1], z0), (*b[i + 1], z1), (*b[i], z1)], n, mat)
        face_n(m, [(*a[i], z1b), (*a[i + 1], z1b), (*b[i + 1], z1), (*b[i], z1)], (0, 0, 1), mat)
        face_n(m, [(*a[i], z0), (*a[i + 1], z0), (*b[i + 1], z0), (*b[i], z0)], (0, 0, -1), mat)


def contraforte(m, p, d, w, andares, mat="se_gres_cab"):
    """Contraforte num ângulo: p no canto, d para fora; andares = [(avanço, z0, z1)] com capa inclinada até ao andar seguinte."""
    p, d = np.asarray(p, float), np.asarray(d, float) / np.linalg.norm(d)
    t = np.array([-d[1], d[0]])

    def q(av, z, zb=None):
        a = [p - d * 0.4 - t * w / 2, p + d * av - t * w / 2, p + d * av + t * w / 2, p - d * 0.4 + t * w / 2]
        return [(*a[0], zb if zb is not None else z), (*a[1], z), (*a[2], z), (*a[3], zb if zb is not None else z)]
    for i, (av, z0, z1) in enumerate(andares):
        seg = andares[i + 1][0] if i + 1 < len(andares) else 0.05
        h = (av - seg) * 0.9
        loft(m, [q(av, z0), q(av, z1)], mat, topo=False)
        loft(m, [q(av + 0.07, z1), q(av + 0.07, z1 + 0.12), q(seg, z1 + 0.12 + h)], mat, fundo=True)


def abside(m):
    G = "se_gres_cab"
    P = np.array(ABS)
    for i in range(5):
        A, B = P[i], P[i + 1]
        t = (B - A) / np.linalg.norm(B - A)
        F = Face(A, B, (-t[1], t[0]))
        L = F.L
        furos = []
        if 0 < i < 4:
            sc = L / 2
            furos = [arco_quebrado(sc, 2.3, 43.95, 50.75, 52.55, 14)]
        parede(m, F, ret(0, L, 36.2, 54.05), furos, mat=G)
        if furos:
            janela_gotica(m, F, sc, 2.3, 1.42, 43.95, 50.75, 52.55, 0.55, 0.62, G, aro=0.28)
        cachorrada(m, F, 0.3 if i else 0.4, L - 0.3, 53.72, 0.5)
    fita(m, P, 0.0, 0.17, 36.2, 43.35, G, 43.62)
    fita(m, P, 0.0, 0.30, 53.70, 53.92, G)
    fita(m, P, 0.0, 0.22, 53.92, 54.42, G)
    dentro = _fora(P, -0.28)
    for i in range(5):                                     # parapeito por dentro
        a, b = dentro[i], dentro[i + 1]
        face_n(m, [(*a, 54.0), (*b, 54.0), (*b, 54.42), (*a, 54.42)], np.array([*(P[i:i + 2].mean(0) - (a + b) / 2), 0]) * -1, G)
        face_n(m, [(*a, 54.42), (*b, 54.42), (*P[i + 1], 54.42), (*P[i], 54.42)], (0, 0, 1), G)
    # ameias com remate piramidal: um merlão em cada ângulo e os outros a c. 1 m de eixo a eixo
    eixo = _fora(P, -0.02)
    for i in range(5):
        a, b = eixo[i], eixo[i + 1]
        L = np.linalg.norm(b - a)
        t = (b - a) / L
        n = np.array([-t[1], t[0]])
        k = {0: 7, 4: 7, 2: 5}.get(i, 4)
        for j in range(k + 1):
            if (j == k and i < 4) or (i == 0 and j == 0) or (i == 4 and j == k):
                continue
            c = a + t * L * j / k
            tt, nn = t, n
            if j == 0:
                nn = n + np.array([-(eixo[i] - eixo[i - 1])[1], (eixo[i] - eixo[i - 1])[0]]) / np.linalg.norm(eixo[i] - eixo[i - 1])
                nn /= np.linalg.norm(nn)
                tt = np.array([nn[1], -nn[0]])
            q = lambda r, z: [(*(c + tt * x * r - nn * y * r * 0.92), z) for x, y in ((-1, -1), (-1, 1), (1, 1), (1, -1))]   # noqa: E731, B023
            loft(m, [q(0.19, 54.40), q(0.19, 54.98), q(0.225, 54.99), q(0.225, 55.04), q(0.03, 55.22)], G)
    # cobertura baixa de telha velha
    r = [(*p, 54.2) for p in _fora(P, -0.25)]
    c0, c1 = (21.6, 0.2, 54.66), (28.4, 0.25, 54.62)
    for q in ([r[0], r[1], c1, c0], [r[1], r[2], c1], [r[2], r[3], c1], [r[3], r[4], c1], [r[4], r[5], c0, c1]):
        face_n(m, q, (0, 0, 1), "se_telha_velha")
    # contrafortes escalonados nos quatro ângulos
    for i in range(1, 5):
        a, b, c = P[i - 1], P[i], P[i + 1]
        n1, n2 = (np.array([-(q - p)[1], (q - p)[0]]) / np.linalg.norm(q - p) for p, q in ((a, b), (b, c)))
        contraforte(m, b, n1 + n2, 1.05, [(1.38, 36.2, 43.4), (1.22, 43.4, 47.6), (0.86, 47.9, 51.6), (0.62, 51.8, 53.0)])


def patina(ch):
    """O grés escurece com a humidade: os 2 m de baixo de toda a cabeceira e os contrafortes da abside, mais nas ilhargas (se01, se32, se37)."""
    eixos = []
    for a, b, c in zip(ABS[:-2], ABS[1:-1], ABS[2:]):
        n = sum(np.array([-(q[1] - p[1]), q[0] - p[0]]) / math.hypot(q[0] - p[0], q[1] - p[1]) for p, q in ((a, b), (b, c)))
        eixos.append(n / np.linalg.norm(n))
    eixos = np.array(eixos)
    ab = shapely.Polygon(ABS)

    def cor(co, nrm):
        u, v = (co[:, 0] - O[0]) * _C + (co[:, 1] - O[1]) * _S, -(co[:, 0] - O[0]) * _S + (co[:, 1] - O[1]) * _C
        q, inv = np.unique(np.round(co[:, :2], 1), axis=0, return_inverse=True)
        h = co[:, 2] - np.array([ch(*p) for p in q])[inv.ravel()]
        t = np.clip((h - 0.2) / 2.4, 0, 1)
        f = 0.62 + 0.38 * t * t * (3 - 2 * t)
        D = np.stack([np.hypot(u - a, v - b) for a, b in ABS[1:5]], 1)
        i = D.argmin(1)
        nl = np.stack([nrm[:, 0] * _C + nrm[:, 1] * _S, -nrm[:, 0] * _S + nrm[:, 1] * _C], 1)
        frente = (nl * eixos[i]).sum(1) > 0.6
        cf = (shapely.distance(ab, shapely.points(u - 0.03 * nl[:, 0], v - 0.03 * nl[:, 1])) > 0.02) & (D.min(1) < 1.9) & (co[:, 2] < 53.4)
        ilharga = cf & ~frente & (np.abs(nrm[:, 2]) < 0.5)
        f = f * np.where(ilharga, 0.60, np.where(cf, 0.84, 1.0))
        soco = np.clip((1.75 - h) / 0.12, 0, 1) * (np.abs(nrm[:, 2]) < 0.5)      # embasamento de grés mais vermelho (fotografia noturna do Tiago)
        f = f * (1 + 0.12 * soco)
        return np.clip(f[:, None] * (1 - soco[:, None] * np.array([0.0, 0.17, 0.20])) - ((1 - f) * 0.05)[:, None] * np.array([1.0, 0.0, 0.0]), 0, 1)
    return cor


def fatiar(m, mat, niveis):
    """Corta as faces do material `mat` por planos horizontais, para o escurecido do pé seguir a cota e não a triangulação."""
    k = m.i(mat)
    V, Fs, M, UV = m.v, m.f, m.m, m.uv
    m.v, m.f, m.m, m.uv = [], [], [], []
    for f, mt, uv in zip(Fs, M, UV):
        ps = [[V[i] for i in f]]
        if mt == k and uv is None:
            for z in niveis:
                novos = []
                for p in ps:
                    zz = [q[2] - z for q in p]
                    if min(zz) > -0.02 or max(zz) < 0.02:
                        novos.append(p)
                        continue
                    for sg in (1, -1):
                        r = []
                        for a, b, za, zb in zip(p, p[1:] + p[:1], zz, zz[1:] + zz[:1]):
                            if za * sg >= 0:
                                r.append(a)
                            if za * zb < 0:
                                t = za / (za - zb)
                                r.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, z))
                        if len(r) >= 3:
                            novos.append(r)
                ps = novos
        for p in ps:
            m.face(p, mt, uv)


def absidiolos(m):
    G = "se_gres_cab"
    for (u0, u1, v0, v1), sg, sc, zz in ((AN, 1, 8.15, 45.0), (AS, -1, -8.05, 43.7)):
        vf = v1 if sg > 0 else v0
        vi = v0 if sg > 0 else v1
        lado = N_(vf) if sg > 0 else S_(vf)
        parede(m, lado, ret(u0, u1, 36.2, 49.62), mat=G)
        F = E_(u1)
        zap = 49.0 if sg > 0 else 48.7
        fo = arco_quebrado(sc, 2.0, zz - 0.3, zap - 1.5, zap, 14)
        parede(m, F, ret(v0, v1, 36.2, 49.62), [fo], mat=G)
        janela_gotica(m, F, sc, 2.0, 1.0, zz - 0.3, zap - 1.5, zap, 0.4, 0.6, G, rosa=False, aro=0.26)
        P = [(u0, vf), (u1, vf), (u1, vi)] if sg > 0 else [(u1, vi), (u1, vf), (u0, vf)]
        fita(m, P, 0.0, 0.14, 36.2, 41.2, G, 41.45)
        if sg < 0:                                          # soco em degraus da face nascente (se01, se07)
            for i in range(4):
                e = 0.62 - 0.13 * i
                caixa_uv(m, u1 - 0.05, u1 + e, v0 + 0.9, v1 - 0.02, 36.2, 41.6 + 0.5 * i, G)
        cachorrada(m, lado, u0 + 0.3, u1, 49.62, 0.55, h=0.26, d=0.20)
        cachorrada(m, F, v0, v1, 49.62, 0.55, h=0.26, d=0.20)
        fita(m, P, 0.0, 0.26, 49.60, 49.80, G)
        # telhado de três águas
        e, zb, zt = 0.30, 49.98, 50.84 if sg > 0 else 50.62
        a, b, c, d = (u0, vf + sg * e, zb), (u1 + e, vf + sg * e, zb), (u1 + e, vi, zb), (u0, vi, zt)
        r = (u1 - 2.2, vi, zt)
        agua(m, [a, b, r, d], "se_telha_velha")
        agua(m, [b, c, r], "se_telha_velha")
        cumeeira(m, b, r, "se_telha_velha", r=0.11)
        fiada_beirado(m, lado, u0, u1 + 0.2, zb - 0.06, 0.32, "se_telha_velha")
        fiada_beirado(m, F, v0, v1, zb - 0.06, 0.32, "se_telha_velha")


# ---------------------------------------------------------------- corpos do lado sul e do lado norte

def corpos_sul(m):
    C = "se_cal"
    vf = -15.5
    # corpo encostado à torre (telhado a cair para nascente) e corpo seguinte (a cair para sul)
    F = S_(vf)
    jan = ret(-4.35, -4.0, 46.3, 47.5)                        # fresta da se39
    parede(m, F, [(-6.0, 36.2), (-2.7, 36.2), (-2.7, 49.1), (-6.0, 49.75)], [jan])
    tunel(m, F.pts(jan), F.pts(jan, -0.3), C)
    parede(m, F, jan, mat="se_sombra", d=-0.3)
    parede(m, E_(-2.7), ret(vf, VS, 36.2, 49.1))
    parede(m, F, ret(-2.7, PS[0], 36.2, 46.4))
    agua(m, [(-6.0, vf - 0.2, 49.95), (-2.5, vf - 0.2, 49.28), (-2.5, VS, 49.28), (-6.0, VS, 49.95)], "se_telha_velha")
    agua(m, [(-2.7, vf - 0.25, 46.52), (PS[0], vf - 0.25, 46.52), (PS[0], VS, 47.68), (-2.7, VS, 47.68)], "se_telha_velha")
    fiada_beirado(m, F, -5.9, -2.6, 49.15, 0.2)
    fiada_beirado(m, F, -2.6, PS[0], 46.45, 0.24)
    # corpo baixo a nascente da Porta do Sol e anexo sudeste
    parede(m, S_(-11.1), ret(7.1, 12.3, 44.0, 46.75))
    face_n(m, quad(7.1, 12.3, -11.1, VS, 46.8), (0, 0, 1), "se_telha_velha")
    rec(m, S_(-11.1), 7.1, 12.3, 46.62, 46.82, 0.0, 0.15, "se_beirado")
    u0, u1, v0 = 7.1, 13.75, -18.85
    ze = 43.78
    F = E_(u1)
    parede(m, F, ret(v0, -13.05, 36.2, ze), mat="se_cal_anexo", quadro=QUADRO_A)      # reboco caído (fotografia noturna do Tiago, se01)
    F = S_(v0)
    ja = [ret(u - 0.22, u + 0.22, 41.0, 41.9) for u in (9.1, 11.5)]          # duas janelas pequenas na face sul (se01, se07)
    parede(m, F, ret(u0, u1, 36.2, ze), ja)
    for j in ja:
        tunel(m, F.pts(j), F.pts(j, -0.2), C)
        parede(m, F, j, mat="se_vidro", d=-0.2)
    F = O_(u0)
    porta = ret(-17.45, -16.35, 39.95, 42.15)
    parede(m, F, ret(v0, PS[2], 36.2, ze), [porta])
    tunel(m, F.pts(porta), F.pts(porta, -0.25), "se_calcario")
    parede(m, F, porta, mat="se_madeira", d=-0.25)
    rec(m, F, -16.92, -16.88, 39.95, 42.15, -0.25, -0.21, "se_madeira_esc")
    placa(m, F, box(-17.72, 39.95, -16.08, 42.42).difference(box(-17.45, 39.0, -16.35, 42.15)), 0.0, 0.09, "se_calcario")
    rec(m, F, -17.85, -15.95, 42.42, 42.55, 0.0, 0.14, "se_calcario")
    e, zb, uc = 0.22, 43.96, 9.75
    zc = 45.18
    s0, s1 = (u0 - e, v0 - e), (u1 + e, v0 - e)
    vh = v0 + 2.5
    agua(m, [(*s0, zb), (*s1, zb), (uc, vh, zc)], "se_telha")
    agua(m, [(*s0, zb), (uc, vh, zc), (uc, -11.1, zc), (u0 - e, -11.1, zb)], "se_telha")
    zk = zb + (u1 + e - 12.3) * (zc - zb) / (u1 + e - uc)
    agua(m, [(*s1, zb), (u1 + e, -13.0, zb), (uc, -13.0, zc), (uc, vh, zc)], "se_telha")
    agua(m, [(12.3, -13.0, zk), (12.3, -11.1, zk), (uc, -11.1, zc), (uc, -13.0, zc)], "se_telha")
    cumeeira(m, (uc, vh, zc + 0.02), (uc, -11.1, zc + 0.02))
    for F, a, b in ((S_(v0), u0, u1), (E_(u1), v0, -13.05), (O_(u0), v0, PS[2])):
        rec(m, F, a, b, ze - 0.12, ze + 0.02, 0.0, 0.10, C)
        fiada_beirado(m, F, a, b, zb - 0.09, 0.22)


def porta_sol(m):
    C, V, K = "se_cal", "se_vinho", "se_calcario"
    u0, u1, vf = PS
    F = S_(vf)
    sc = 3.42
    vao = [(sc - 1.0, 39.95), (sc + 1.0, 39.95), (sc + 1.0, 44.0), (sc + 0.82, 44.13), (sc + 0.5, 44.24), (sc, 44.28), (sc - 0.5, 44.24), (sc - 0.82, 44.13), (sc - 1.0, 44.0)]
    parede(m, F, ret(u0, u1, 36.2, 47.4), [vao], mat=C)
    parede(m, O_(u0), ret(vf, VS, 36.2, 47.35), mat=C)
    parede(m, E_(u1), ret(vf, VS, 36.2, 47.35), mat=C)
    # corpo atrás: duas águas até à parede da colateral
    e = 0.12
    agua(m, [(u0 - e, vf + 0.45, 47.42), (sc, vf + 0.45, 49.32), (sc, VS, 49.32), (u0 - e, VS, 47.42)], "se_telha_velha")
    agua(m, [(u1 + e, vf + 0.45, 47.42), (sc, vf + 0.45, 49.32), (sc, VS, 49.32), (u1 + e, VS, 47.42)], "se_telha_velha")
    cumeeira(m, (sc, vf + 0.5, 49.35), (sc, VS, 49.35), "se_telha_velha")
    # pilastras, entablamento
    for a, b in ((u0 - 0.06, 0.72), (6.26, u1 + 0.06)):
        rec(m, F, a, b, 40.55, 47.4, 0.0, 0.10, V)
        rec(m, F, a - 0.08, b + 0.08, 36.2, 40.45, 0.0, 0.20, V)
        rec(m, F, a - 0.04, b + 0.04, 40.45, 40.6, 0.0, 0.15, V)
        rec(m, F, a - 0.05, b + 0.05, 46.62, 46.74, 0.0, 0.16, V)
        rec(m, F, a - 0.08, b + 0.08, 47.08, 47.22, 0.0, 0.26, V)
        rec(m, F, a - 0.14, b + 0.14, 47.22, 47.42, 0.0, 0.36, V)
    rec(m, F, 0.72, 6.26, 46.58, 46.74, 0.0, 0.07, V)
    rec(m, F, 0.72, 6.26, 46.94, 47.04, 0.0, 0.07, V)
    rec(m, F, 0.72, 6.26, 47.04, 47.24, 0.0, 0.16, C)
    rec(m, F, 0.72, 6.26, 47.24, 47.42, 0.0, 0.28, C)
    laje(m, box(u0 - 0.1, vf, u1 + 0.1, vf + 0.6), 47.30, 47.42, C)
    # frontão recortado (metade de poente; a outra é o espelho): curvas contínuas entre os bicos, medidas na se44
    meio = curva([(-2.46, 47.42), (-2.66, 47.60), (-2.84, 47.90), (-2.86, 48.20), (-2.66, 48.46), (-2.34, 48.56), (-1.95, 48.66), (-1.70, 48.92), (-1.60, 49.20), (-1.68, 49.36), (-1.57, 49.38),
                  (-1.46, 49.13), (-1.28, 49.06), (-1.00, 49.11), (-0.72, 49.30), (-0.66, 49.58), (-0.74, 49.62), (-0.74, 49.74), (-0.46, 49.75), (-0.30, 49.90), (0.0, 50.02)],
                 (9, 10, 16, 17, 18), k=5)
    perf = [(sc + s, z) for s, z in meio] + [(sc - s, z) for s, z in meio[-2::-1]]
    T = Face((0, vf + 0.05), (1, vf + 0.05), (0, -1))
    tri = shapely.union_all([shapely.Point(sc + a * 0.33, 48.32 + b * 0.30).buffer(0.30, 5) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))]).union(box(sc - 0.3, 48.05, sc + 0.3, 48.6))
    oc = list(shapely.geometry.polygon.orient(tri).exterior.coords)[:-1]
    parede(m, T, perf, [oc], mat=C)
    parede(m, N_(vf + 0.5), perf, [], mat=C)
    cordao(m, T, perf[1:-1], -0.50, 0.06, 0.07, V)
    placa(m, T, tri.buffer(0.20, quad_segs=4).difference(tri), 0.0, 0.08, K)
    placa(m, T, tri.buffer(0.08, quad_segs=4).difference(tri), 0.08, 0.13, K)
    n = len(oc)
    cen = np.array(T.p(sc, 48.32, -0.12))
    for i in range(n):
        a, b = oc[i], oc[(i + 1) % n]
        q = [T.p(*a), T.p(*b), T.p(*b, -0.25), T.p(*a, -0.25)]
        face_n(m, q, cen - np.mean(q, 0), K)
    parede(m, T, tri, mat="se_vidro", d=-0.25)
    for s in (-0.2, 0.2):
        rec(m, T, sc + s - 0.02, sc + s + 0.02, 47.75, 48.9, -0.25, -0.21, "se_madeira")
    rec(m, T, sc - 0.6, sc + 0.6, 48.42, 48.46, -0.25, -0.21, "se_madeira")
    pf = shapely.Polygon(perf)
    placa(m, T, shapely.LineString(np.asarray(perf)[1:-1]).buffer(0.03, cap_style="flat").intersection(pf), 0.0, 0.03, V)      # filete vinho do recorte
    for sg in (-1, 1):                                        # e o seu enrolamento, ligado à curva da base
        q = curva([(-2.66, 47.60), (-2.50, 47.53), (-2.34, 47.56), (-2.21, 47.68), (-2.18, 47.86), (-2.26, 47.98), (-2.38, 47.96), (-2.40, 47.86)], k=4)
        placa(m, T, shapely.LineString([(sc - sg * a, z) for a, z in q]).buffer(0.042, cap_style="flat").union(shapely.Point(sc - sg * 2.36, 47.87).buffer(0.085, 4)), 0.0, 0.035, V)
    # remate com cornija dupla, pedestal e cruz de ferro
    for z, w, d in ((49.64, 0.82, 0.14), (50.06, 0.90, 0.24)):
        q = [(-w, z), (-w * 0.62, z), (-w * 0.42, z - 0.02), (0, z + 0.30), (w * 0.42, z - 0.02), (w * 0.62, z), (w, z)]
        placa(m, T, [(sc + a, b) for a, b in q] + [(sc + a, b + 0.11) for a, b in q[::-1]], -0.55, d, V)
    placa(m, T, [(sc - 0.78, 49.74), (sc + 0.78, 49.74), (sc + 0.8, 50.08), (sc + 0.35, 50.08), (sc, 50.34), (sc - 0.35, 50.08), (sc - 0.8, 50.08)], -0.5, 0.10, C)
    loft(m, [quad(sc - 0.66, sc + 0.66, vf - 0.05, vf + 0.45, 50.14), quad(sc - 0.60, sc + 0.60, vf - 0.05, vf + 0.45, 50.32), quad(sc - 0.34, sc + 0.34, vf + 0.0, vf + 0.40, 50.50), quad(sc - 0.26, sc + 0.26, vf + 0.05, vf + 0.35, 50.78)], C)
    cruz(m, T, sc, 50.7, 52.35, -0.15, r=0.028, braco=0.52, raios=True)
    for sg in (-1, 1):                                        # enrolamentos de ferro no pé da cruz
        q = curva([(0.03, 51.22), (0.22, 51.10), (0.30, 50.96), (0.44, 50.94), (0.46, 50.80), (0.36, 50.78)], k=4)
        placa(m, T, shapely.LineString([(sc + sg * a, z) for a, z in q]).buffer(0.016), -0.165, -0.135, "se_ferro")
    # fogaréus sobre as pilastras
    for s in (0.24, 6.62):
        c = (s, vf + 0.12)
        caixa_uv(m, s - 0.30, s + 0.30, vf - 0.18, vf + 0.42, 47.42, 47.86, C)
        torno(m, c, [(0.16, 47.84), (0.12, 47.96), (0.16, 48.06)], V, 4, rot=math.pi / 4, topo=False)
        torno(m, c, [(0.18, 48.06), (0.40, 48.46), (0.42, 48.50)], C, 4, rot=math.pi / 4, fundo=True)
        torno(m, c, [(0.44, 48.48), (0.44, 48.55), (0.16, 48.60), (0.15, 48.72)], V, 4, rot=math.pi / 4, fundo=True)
        torno(m, c, [(0.15, 48.70), (0.13, 48.84), (0.03, 48.96)], C, 8)
    # portal rococó de calcário: contornos medidos na se44 (metade; a outra é o espelho)
    tunel(m, F.pts(vao), F.pts(vao, -0.32), K)
    parede(m, F, vao, mat="se_madeira", d=-0.32)
    dentro_p = [(-1.0, 39.95), (-1.0, 44.0), (-0.82, 44.13), (-0.5, 44.24), (0, 44.28)]
    fora = curva([(0, 45.86), (-0.34, 45.62), (-0.66, 45.46), (-0.84, 45.38), (-0.84, 45.22), (-0.92, 44.98), (-1.10, 44.81), (-1.38, 44.73), (-1.62, 44.72), (-1.87, 44.22), (-1.86, 43.94),
                  (-1.72, 43.82), (-1.70, 43.72), (-1.82, 43.60), (-1.80, 43.42), (-1.66, 43.24), (-1.58, 43.08), (-1.56, 41.55), (-1.70, 41.38), (-1.80, 41.15), (-1.80, 40.67), (-1.87, 40.38),
                  (-2.0, 40.12), (-2.04, 39.95)], (3, 8, 9, 10, 12, 16, 17), k=4)
    corn = curva([(0, 46.14), (-0.30, 45.92), (-0.62, 45.80), (-1.09, 45.77)], k=4)
    corn_b = curva([(-0.88, 45.44), (-0.62, 45.50), (-0.32, 45.64), (0, 45.88)], k=4)
    arq = curva([(-1.24, 44.02), (-1.0, 44.16), (-0.86, 44.34), (-0.5, 44.46), (0, 44.52)], (1, 2), k=4)
    for sg in (-1, 1):
        M = lambda q: [(sc - sg * a, z) for a, z in q]      # noqa: E731, B023
        placa(m, F, M([*dentro_p, *fora]), 0.0, 0.10, K)
        # moldura junto ao vão, com o arco, e painel da pilastra
        placa(m, F, shapely.LineString(M([(-1.055, 41.2), (-1.055, 43.98), (-0.85, 44.18), (-0.5, 44.30), (0, 44.34)])).buffer(0.05, cap_style="flat", join_style="mitre"), 0.10, 0.17, K)
        placa(m, F, shapely.LineString(M([(-1.50, 41.6), (-1.50, 43.9), *arq])).buffer(0.028, cap_style="flat", join_style="mitre"), 0.10, 0.145, K)
        # pedestal da pilastra com capa e almofada
        a, b = sorted((sc - sg * 1.02, sc - sg * 1.66))
        rec(m, F, a, b, 39.95, 40.98, 0.10, 0.21, K)
        rec(m, F, a - 0.03, b + 0.03, 40.98, 41.16, 0.10, 0.25, K)
        rec(m, F, a - 0.04, b + 0.04, 39.95, 40.14, 0.10, 0.26, K)
        placa(m, F, box(a + 0.07, 40.22, b - 0.07, 40.92).difference(box(a + 0.11, 40.26, b - 0.11, 40.88)), 0.21, 0.235, K)
        # voluta do ombro: o listel nasce na pilastra, sobe e enrola-se para dentro, ligado à moldura
        lis = curva([(-2.10, 44.42), (-1.97, 44.56), (-1.89, 44.78), (-1.86, 44.98), (-1.77, 45.09), (-1.64, 45.11), (-1.54, 45.02), (-1.52, 44.90), (-1.58, 44.80), (-1.67, 44.80), (-1.70, 44.87),
                     (-1.66, 44.92)], k=4)
        placa(m, F, shapely.LineString(M(lis)).buffer(0.052, cap_style="round", quad_segs=3), 0.0, 0.27, K)
        placa(m, F, M([(-2.08, 44.36), (-1.97, 44.52), (-1.88, 44.78), (-1.84, 45.0), (-1.62, 45.08), (-1.52, 44.92), (-1.55, 44.74), (-1.38, 44.72), (-1.62, 44.50), (-1.86, 44.24)]), 0.0, 0.17, K)
        placa(m, F, circulo(sc - sg * 1.655, 44.88, 0.075, k=10), 0.17, 0.30, K)
        # grinaldas de folhas: ombro, enrolamento de cima e ilharga de baixo
        folhas(m, F, M(curva([(-1.46, 44.60), (-1.12, 44.68), (-0.86, 44.86), (-0.73, 45.10), (-0.70, 45.34)], k=4)), 10, 0.085, 0.10, 0.17, K)
        folhas(m, F, M(curva([(-1.72, 43.56), (-1.66, 43.36), (-1.55, 43.12), (-1.52, 42.92)], k=4)), 5, 0.075, 0.10, 0.17, K)
        folhas(m, F, M(curva([(-1.66, 41.32), (-1.71, 41.10), (-1.72, 40.75), (-1.78, 40.45), (-1.90, 40.12)], k=4)), 9, 0.062, 0.10, 0.16, K)
        # conchas dos cantos e das pilastras, florões a meio
        concha(m, F, sc - sg * 1.27, 44.22, 0.25, 0.10, 0.17, K, k=7, abre=2.6)
        concha(m, F, sc - sg * 1.29, 41.36, 0.17, 0.10, 0.17, K, k=5, abre=3.0, para=1)
        concha(m, F, sc - sg * 1.34, 40.88, 0.23, 0.21, 0.28, K, k=7, abre=2.4)
        folhas(m, F, M([(-1.34, 40.62), (-1.34, 40.30)]), 3, 0.07, 0.21, 0.26, K)
        folhas(m, F, M([(-1.29, 42.90), (-1.29, 42.52)]), 3, 0.09, 0.10, 0.16, K)
        # cornija do remate, em bico, com três ressaltos
        for z_, d_ in ((0.0, 0.40), (-0.08, 0.32), (-0.17, 0.22)):
            q = [(a_, b_ + z_) for a_, b_ in corn]
            placa(m, F, M([*q, *[(a_ * (1.0 if z_ > -0.1 else 0.93), b_ - 0.10) for a_, b_ in q[::-1]]]), 0.0, d_, K)
        placa(m, F, M([*[(a_, b_ - 0.2) for a_, b_ in corn], *corn_b]), 0.0, 0.16, K)
    # medalhão: cartela oval com folhagem à volta e ramos dos lados, e cartela pequena por baixo
    concha(m, F, sc, 45.08, 0.34, 0.10, 0.17, K, k=16, abre=2 * math.pi, rz=0.41, r0=0.72)
    placa(m, F, circulo(sc, 45.08, 0.215, 0.27, k=20), 0.10, 0.17, K)
    placa(m, F, circulo(sc, 45.08, 0.165, 0.21, k=16), 0.17, 0.176, "se_calcario_f")
    placa(m, F, circulo(sc, 45.08, 0.12, 0.155, k=16), 0.176, 0.20, K)
    concha(m, F, sc, 44.66, 0.32, 0.10, 0.15, K, k=14, abre=2 * math.pi, rz=0.125, r0=0.66)
    placa(m, F, circulo(sc, 44.66, 0.19, 0.06, k=14), 0.10, 0.155, K)
    for sg in (-1, 1):
        folhas(m, F, [(sc + sg * 0.36, 44.98), (sc + sg * 0.50, 45.02), (sc + sg * 0.66, 45.12)], 4, 0.065, 0.10, 0.15, K)
    # folhas da porta com almofadas
    pv = shapely.Polygon(vao).buffer(-0.06)
    for sg in (-1, 1):
        a, b = sorted((sc + sg * 0.10, sc + sg * 0.94))
        for z0, z1 in ((40.10, 40.90), (41.02, 41.78), (41.90, 42.72), (43.10, 44.2)):
            g = box(a, z0, b, z1).intersection(pv)
            placa(m, F, g.buffer(-0.02), -0.32, -0.314, "se_madeira_esc")
            placa(m, F, g.buffer(-0.05), -0.314, -0.285, "se_madeira")
            placa(m, F, g.buffer(-0.10), -0.285, -0.279, "se_madeira_esc")
            placa(m, F, g.buffer(-0.125), -0.279, -0.255, "se_madeira")
    rec(m, F, sc - 0.05, sc + 0.05, 39.95, 44.2, -0.32, -0.27, "se_madeira")
    rec(m, F, sc - 1.0, sc + 1.0, 42.80, 42.98, -0.32, -0.265, "se_madeira")
    rec(m, F, 5.30, 6.08, 42.38, 42.92, 0.0, 0.03, "se_madeira_esc")       # placa de bronze
    rec(m, F, 5.40, 6.16, 40.52, 41.48, 0.0, 0.08, "se_ferro")             # vitrina de avisos
    rec(m, F, 5.47, 6.09, 40.60, 41.40, 0.08, 0.11, "se_relogio")
    # escadaria de poente para nascente, patamar e guarda maciça caiada
    # o patamar fica 0,28 m abaixo da soleira: visto da rua (se44) o pé da porta aparece inteiro; dois degraus de pedra levam às portas
    zp = 39.65
    caixa_uv(m, -0.2, u1, -18.35, vf + 0.02, 36.2, zp, "se_degrau")
    caixa_uv(m, sc - 2.1, sc + 2.1, vf - 0.42, vf + 0.02, zp - 0.05, 39.92, "se_degrau")
    caixa_uv(m, sc - 2.1, sc + 2.1, vf - 0.76, vf - 0.40, zp - 0.05, 39.785, "se_degrau")
    caixa_uv(m, u1 - 0.38, u1 + 0.02, -17.75, -16.05, zp - 0.05, 39.92, "se_degrau")
    zi = 37.62
    n, h = N_SOL, (zp - zi) / (N_SOL + 1)
    for i in range(n):
        a = -0.2 - (4.45) * (i + 1) / n
        caixa_uv(m, a, -0.2, -18.35, vf + 0.02, 36.2 if i == n - 1 else zp - h * (i + 1) - 0.3, zp - h * (i + 1), "se_degrau")
    g = [(-4.75, 36.2), (u1, 36.2), (u1, 39.62), (0.10, 39.62), (-0.30, 39.94), (-4.35, 38.32), (-4.75, 38.32)]
    P = S_(-18.75)
    placa(m, P, g, -0.42, 0.0, C)
    face_n(m, [P.p(s, z, -0.42) for s, z in g], (0, 1, 0), C)
    cap = [(-4.82, 38.32), (-4.33, 38.32), (-0.30, 39.94), (0.10, 39.62), (u1, 39.62)]
    cordao(m, P, cap, -0.48, 0.06, 0.13, "se_degrau")


def anexos_norte(m):
    C, G = "se_cal", "se_gres_cunhal"
    # corpo maior, encostado ao torreão, e corpo baixo a nascente: uma só água a cair para norte
    F = N_(13.85)
    parede(m, F, ret(TN[1], -4.75, 36.2, 45.4), mat=C)
    F = N_(11.25)
    parede(m, F, ret(-4.75, -0.35, 36.2, 46.2), [], [(dentes(-0.35, -1, 40.9, 46.0, 0.22, 0.55), G)])
    zi = lambda v: 46.72 - (v - 9.9) * 1.2 / 4.0           # noqa: E731
    for u, v0, v1 in ((-4.75, 11.25, 13.85), (-0.35, VN, 11.25)):
        parede(m, E_(u), [(v0, 36.2), (v1, 36.2), (v1, zi(v1) - 0.1), (v0, zi(v0) - 0.1)], [], [(dentes(v1, -1, 40.9, 45.9, 0.3, 0.6), G)] if u > -1 else [])
    agua(m, [(TN[1], 14.05, zi(14.05)), (-4.6, 14.05, zi(14.05)), (-4.6, VN, zi(VN)), (TN[1], VN, zi(VN))], "se_telha_velha")
    agua(m, [(-4.6, 11.48, zi(11.48)), (-0.2, 11.48, zi(11.48)), (-0.2, VN, zi(VN)), (-4.6, VN, zi(VN))], "se_telha_velha")
    fiada_beirado(m, N_(13.85), TN[1] + 0.1, -4.65, zi(14.05) - 0.08, 0.2)
    fiada_beirado(m, N_(11.25), -4.6, -0.25, zi(11.48) - 0.08, 0.23)


def adro(m, ch):
    """À volta da Sé: pilaretes a poente, bancos da praça a norte e a escadaria pública a nascente com o murete caiado."""
    c = lambda u, v: float(ch(*xy(u, v)))      # noqa: E731
    for u, v in PILARETES:
        z = c(u, v)
        torno(m, (u, v), [(0.055, z - 0.2), (0.055, z + 0.92), (0.045, z + 0.95)], "se_pilarete", 8)
    for pl in ([(9.6, 19.7), (16.3, 19.7), (16.3, 20.2), (9.6, 20.2)], [(-6.0, 21.4), (-0.2, 21.9), (-0.2, 22.4), (-6.0, 21.9)], [(-2.3, 26.9), (-0.6, 26.9), (-0.6, 27.5), (-2.3, 27.5)],
               [(-2.3, 25.6), (-0.6, 25.6), (-0.6, 26.2), (-2.3, 26.2)], [(-4.3, 30.2), (-3.2, 30.2), (-3.2, 30.8), (-4.3, 30.8)], [(15.2, 27.1), (19.3, 28.4), (19.1, 28.9), (15.0, 27.6)],
               [(13.9, 26.9), (15.0, 26.7), (14.0, 30.8), (13.0, 30.4)]):
        z = [c(*p) for p in pl]
        caixa(m, pl, min(z) - 0.2, max(z) + 0.42, "se_banco")
    for i in range(N_NAS + 1):
        v1, z = NAS_V0 - NAS_P * i, NAS_Z - NAS_H * i
        a, b = 39.75 + 0.8 * i / N_NAS, 49.9
        caixa_uv(m, a, b, v1 - (NAS_P if i < N_NAS else 0.6), v1 + (0.02 if i else 0.5), z - 0.5, z, "se_degrau")
    linha = [(39.05, -4.0, 41.0), (39.45, -6.6, 40.98), (39.70, -8.0, 40.92), (39.80, -9.4, 40.42), (39.98, -11.0, 39.78), (40.15, -12.6, 39.16), (40.32, -14.2, 38.58), (40.48, -15.8, 37.90), (40.56, -16.9, 37.45)]
    muro_caiado(m, linha, 0.29, c)
    arco = curva(ARCO, k=4)
    arco = np.array([shapely.LineString(arco).interpolate(q).coords[0] for q in np.arange(0, shapely.LineString(arco).length, 1.2)])
    t = np.gradient(arco, axis=0)
    n = np.stack([-t[:, 1], t[:, 0]], 1) / np.linalg.norm(t, axis=1)[:, None]
    rua, cima = (np.array([c(*p) for p in arco + n * e]) for e in (-1.2, 1.0))
    topo = ndi.gaussian_filter1d(np.clip(cima + 0.35, rua + 0.9, rua + 3.2), 2.0)
    muro_caiado(m, [(*p, z) for p, z in zip(arco, topo)], 0.22, c)


def muro_caiado(m, linha, w, c):
    """Muro caiado de topo boleado ao longo de [(u, v, cota do topo)], com o pé enterrado."""
    S = []
    for i, (u, v, zt) in enumerate(linha):
        a, b = np.array(linha[max(i - 1, 0)][:2]), np.array(linha[min(i + 1, len(linha) - 1)][:2])
        n = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a)
        zb = min(c(u - 0.5, v), c(u, v)) - 0.5
        S.append([(*(np.array([u, v]) + n * k), z) for k, z in ((-w, zb), (-w, zt - 0.16), (-w * 0.6, zt - 0.03), (0, zt), (w * 0.6, zt - 0.03), (w, zt - 0.16), (w, zb))])
    for a, b in zip(S[:-1], S[1:]):
        ce = np.mean([*a, *b], 0)
        for k in range(6):
            q = [a[k], a[k + 1], b[k + 1], b[k]]
            face_n(m, q, np.mean(q, 0) - ce + np.array([0, 0, 0.0 if k in (0, 5) else 5.0]), "se_cal")
    for q, sg in ((S[0], 1), (S[-1], -1)):
        face_n(m, q, (0, sg, 0), "se_cal")


# ---------------------------------------------------------------- materiais e construção

CORES = {   # os lisos; os que têm textura vêm de se_texturas.py
    "se_beirado": (0.90, 0.83, 0.77), "se_madeira_esc": (0.26, 0.11, 0.08), "se_calcario_azul": (0.64, 0.655, 0.665), "se_ferro": (0.14, 0.13, 0.13), "se_vidro": (0.27, 0.30, 0.33),
    "se_vitral": (0.36, 0.385, 0.40), "se_sombra": (0.10, 0.085, 0.075), "se_bronze": (0.30, 0.31, 0.26), "se_verde": (0.10, 0.27, 0.21), "se_relogio": (0.80, 0.77, 0.66),
    "se_relogio_aro": (0.30, 0.27, 0.22), "se_pilarete": (0.30, 0.31, 0.32), "se_banco": (0.85, 0.71, 0.61)}
COM_TEXTURA = ("se_cal", "se_cal_fachada", "se_cal_torre", "se_cal_anexo", "se_cal_norte", "se_gres_portal", "se_gres_portal_b", "se_gres_moldura", "se_gres_cab", "se_gres_cab_b", "se_gres_cunhal", "se_vinho",
               "se_telha", "se_telha_velha", "se_madeira", "se_calcario", "se_calcario_f", "se_gres_escuro", "se_cal_velha", "se_degrau", "se_pinaculo")


def materiais(material, px=lambda n: n):
    import se_texturas
    for n, c in CORES.items():
        material(n, c, 0.35 if n in ("se_vidro", "se_vitral") else 0.9)
    se_texturas.criar(px, QUADRO_F, QUADRO_T, QUADRO_A)


OBJETOS = {"se_fachada": (fachada, portal, escadaria_portal), "se_torre_sineira": (torre,), "se_torreao": (torreao,), "se_naves": (naves, corpos_sul, anexos_norte),
           "se_transepto": (transepto,), "se_cabeceira": (abside, absidiolos), "se_porta_sol": (porta_sol,), "se_adro": (adro,)}


def construir(Malha, grupo, chao, elemento="se"):
    """Constrói a Sé no grupo dado; devolve as medidas para o JSON."""
    from kit.telhas import METROS_TELHA, uv_pendente
    n = 0
    for nome, fs in OBJETOS.items():
        m = Malha([*CORES, *COM_TEXTURA])
        for f in fs:
            f(Loc(m), chao) if f is adro else f(Loc(m))
        kc, kn = m.i("se_cal"), m.i("se_cal_norte")
        for i_, f_ in enumerate(m.f):                  # cal virada a norte: recebe a claridade da praça (se16, se33)
            if m.m[i_] == kc:
                p = np.array([m.v[q] for q in f_[:3]])
                nn = np.cross(p[1] - p[0], p[2] - p[0])
                if nn[1] > 0.8 * np.linalg.norm(nn) > 0:
                    m.m[i_] = kn
        usados = sorted(set(m.m))
        m.mats = [m.mats[i] for i in usados]
        m.m = [usados.index(i) for i in m.m]
        cab = nome in ("se_cabeceira", "se_transepto")
        if cab:
            fatiar(m, "se_gres_cab", (36.6, 37.0, 37.8, 38.6, 39.4, 40.2, 41.0, 41.8, 42.6, 43.4))
        ob = m.objeto(nome, elemento, grupo, uv=2.0, recalc=False, vcor=patina(chao) if cab else None)
        uv_pendente(ob, materiais=("se_telha",), escala=METROS_TELHA)
        n += sum(len(f) - 2 for f in m.f)
    return dict(triangulos=n, comprimento=round(31.8 - FO_U + 0.62, 1), transepto=round(TR["NE"][1] - TR["SE"][1], 1), naves=round(VN - VS, 1), torre=2 * TS_H,
                cumeeira_nave=57.8, cumeeira_transepto=57.9, abside=54.4, cupula=64.2, cornija_sinos=59.7, varandim=47.3,
                ancora=[round(float(xy(-4, 0)[0]), 1), 66.0, round(-float(xy(-4, 0)[1]), 1)])
