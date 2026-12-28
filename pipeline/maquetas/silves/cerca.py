"""A cerca da vila de Silves (dez. 2026): panos, torres e restos, medidos na nuvem de pontos da DGT (medir_cerca.py, dados/cerca.json)
e lidos na fotografia de drone do Tiago e em cerca081–084, c090 e c093.

- Pano poente (de (−269; −221) a (−242; −258)): faces direitas, topo com a crista da nuvem, parapeitos finos na ponta sul.
- Torre de canto SO: albarrã, separada do pano por uma fenda de c. 1,2 m e presa a ele por um arco alto (082).
- oeste_1: 5,95 m de lado, merlões a 45,5 m com as aberturas lidas na foto e na nuvem; a NE o resto de muralha roto.
- norte_g: o pano da alcáçova até à norte_1, com adarve e merlões (nuvem, c090). Os outros panos do norte, do sul e do leste são
  muros de contenção com a crista medida, sem coroamento inventado.
- leste_b, leste_c, torre_leste e porta_poente (23 dez., pedido do Tiago): lidos na nuvem (degraus de 3 a 7 m) e na aérea c093.
- A pedra e o reboco (cv_*) estão no pedra_cerca.py: cada face tem um campo de reboco lido na fotografia reprojetada sobre o muro.
O arco e o pilar da norte_1 e o troço da Porta da Cidade ficam no construir.py, como estavam.
"""
import json
import math
from pathlib import Path

import bmesh
import numpy as np
import shapely
from scipy import ndimage as ndi

import pedra_cerca as PC
from formas import caixa, face_n, unit
from pedra_cerca import ruido

AQUI = Path(__file__).resolve().parent
D = json.loads((AQUI / "dados" / "cerca.json").read_text())
MATS = PC.MATS + ["calcada"]
CONTENCAO = ("norte_a", "norte_b", "norte_c", "norte_d", "norte_e", "norte_f", "oeste_b", "oeste_c", "sul_a", "sul_b", "leste", "leste_b", "leste_c", "leste_d", "leste_e", "porta_poente", "norte_bc")

# referencial do pano poente (o mesmo do medir_cerca.py)
O_P = np.array([-258.5, -235.0])
T_P = np.array([17.5, -22.5]) / math.hypot(17.5, 22.5)
N_P = np.array([T_P[1], -T_P[0]])


def sd(s, d):
    return O_P + T_P * s + N_P * d


def ccw(q):
    q = [np.asarray(p, float) for p in q]
    return q if shapely.Polygon(q).exterior.is_ccw else q[::-1]


# ---- troços que faltavam: face de fora com a cota da crista (nuvem DGT de 25 cm; c093), espessura e semente
NOVOS = {
    # da torre_leste para sul, muro de grés entre a ladeira e a rua
    "leste_b": ([(7.1, -173.3, 25.9), (6.9, -180.5, 25.4), (7.2, -187.0, 23.6), (7.0, -191.0, 23.0), (5.0, -194.5, 22.6), (4.3, -200.0, 22.5), (1.8, -205.0, 21.6), (-2.1, -210.0, 20.6), (-4.0, -214.5, 19.6), (-6.0, -219.0, 18.4)], 1.1),
    # muro de grés entre a rampa da torre_leste e a rua de baixo, até encostar ao leste_b
    # segue para NE até à ponta em bico onde as duas ruas se juntam (c093, ortofoto; crista no MDS de 50 cm do lidar.npz)
    "leste_d": ([(64.2, -56.6, 26.5), (63.8, -58.0, 26.8), (61.9, -61.0, 27.1), (60.4, -64.0, 27.2), (59.3, -67.0, 27.2), (58.5, -70.0, 27.1), (57.4, -73.0, 26.9), (56.1, -76.0, 26.7),
                 (54.5, -79.0, 26.4), (53.0, -82.0, 26.1), (50.5, -87.3, 25.8), (47.4, -94.7, 25.2), (44.4, -102.1, 24.7), (41.5, -109.5, 24.4), (38.7, -117.0, 23.8), (35.9, -124.5, 23.4),
                 (32.7, -131.9, 22.9), (30.9, -135.6, 22.5), (29.2, -139.2, 22.4), (28.0, -142.9, 22.3), (25.1, -150.3, 22.0), (22.3, -157.8, 21.6), (19.6, -163.0, 21.4), (18.5, -167.0, 21.4),
                 (17.3, -170.0, 21.2), (16.0, -173.0, 21.1), (14.0, -178.0, 20.7), (12.9, -180.5, 20.6), (9.8, -187.5, 20.6), (7.45, -191.2, 21.2)], 0.8),
    # muro de trás da rampa, entre o caminho e a encosta com árvores, do cotovelo até às copas (c093, MDS)
    "leste_e": ([(48.8, -87.0, 26.7), (47.2, -90.4, 26.6), (45.8, -94.1, 26.4), (42.8, -101.5, 26.1), (39.5, -108.8, 25.8), (36.5, -116.2, 25.5), (33.5, -123.6, 24.9), (30.6, -131.1, 24.6),
                 (29.4, -133.6, 24.2)], 0.6),
    # muro do quintal, da casa até à ponta nascente da sul_a
    "leste_c": ([(1.2, -195.3, 26.3), (-0.8, -198.0, 26.2), (-4.3, -202.5, 25.9), (-8.0, -206.3, 25.7), (-11.5, -209.6, 25.4), (-15.5, -213.0, 25.3), (-20.6, -216.4, 25.4)], 1.1),
    # do troço da Porta da Cidade para poente: 6,4 m de degrau entre o largo e a rua
    # começa 1,6 m a poente da ponta do murete da escada, em degraus (o degrau só é limpo na nuvem a partir de x −171) e acaba dentro da casa
    "porta_poente": ([(-167.3, -244.3, 22.1), (-172.0, -245.6, 22.75), (-178.9, -248.1, 23.2), (-188.8, -251.6, 23.2), (-205.4, -256.85, 23.2)], 1.1),
}


def _troco_novo(pts, esp, r, solto=0.35):
    P = np.array(pts, float)
    S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]
    s = np.linspace(0, S[-1], int(S[-1] / 0.5) + 1)
    q = np.stack([np.interp(s, S, P[:, k]) for k in range(3)], 1)
    t = ndi.gaussian_filter1d(np.gradient(q[:, :2], axis=0), 1.5, axis=0, mode="nearest")
    t /= np.linalg.norm(t, axis=1)[:, None]
    n = np.stack([-t[:, 1], t[:, 0]], 1)                       # todos correm com a rua à esquerda
    z = q[:, 2] + ndi.gaussian_filter1d(r.normal(size=len(s)), 3, mode="nearest") * solto
    return {"s": s.tolist(), "fora": q[:, :2].tolist(), "dentro": (q[:, :2] - n * esp).tolist(), "topo": np.tile(z, (4, 1)).tolist()}



for _i, (_k, (_p, _e)) in enumerate(NOVOS.items()):
    D["trocos"][_k] = _troco_novo(_p, _e, np.random.default_rng(700 + _i), 0.12 if _k in ("leste_d", "leste_e") else 0.35)


def _mansa(z, salto, larg):
    """Crista sem bicos: as quatro filas a menos de larg da média e, entre estações, saltos até `salto` (média dos dois envelopes)."""
    z = ndi.median_filter(np.asarray(z, float), (1, 7), mode="nearest")
    z = z.mean(0) + np.clip(z - z.mean(0), -larg, larg)
    d = np.abs(np.subtract.outer(np.arange(z.shape[1]), np.arange(z.shape[1]))) * salto
    return ((z[:, None, :] + d[None]).min(2) + (z[:, None, :] - d[None]).max(2)) / 2


for _k in CONTENCAO:
    if _k in D["trocos"] and _k not in NOVOS:
        _s, _l = (0.30, 0.25) if _k in ("oeste_b", "oeste_c", "norte_a") else (0.55, 0.50)
        D["trocos"][_k]["topo"] = _mansa(D["trocos"][_k]["topo"], _s, _l).tolist()
# oeste_c: a face seguia em ziguezague; linha suavizada e 1,5 m de espessura certos
_t = D["trocos"]["oeste_c"]
_f0 = ndi.gaussian_filter1d(np.array(_t["fora"]), 2.5, axis=0, mode="nearest")
_f0[[0, -1]] = np.array(_t["fora"])[[0, -1]]
_g = ndi.gaussian_filter1d(np.gradient(_f0, axis=0), 2.0, axis=0, mode="nearest")
_g /= np.linalg.norm(_g, axis=1)[:, None]
_lado = np.stack([-_g[:, 1], _g[:, 0]], 1)
_lado *= np.sign(((_f0 - np.array(_t["dentro"])) * _lado).sum())
_t["fora"], _t["dentro"] = _f0.tolist(), (_f0 - _lado * 1.5).tolist()
# por trás da norte_4 a crista não se interrompe (nuvem: 56,9 m): ligação entre a norte_b e a norte_c
_b, _c = D["trocos"]["norte_b"], D["trocos"]["norte_c"]
_x = np.linspace(-0.12, 1.12, 8)[:, None]
_fa, _de = (np.array(_b[k][-1]) * (1 - _x) + np.array(_c[k][0]) * _x for k in ("fora", "dentro"))
_n = _fa - _de
D["trocos"]["norte_bc"] = {"s": (_x[:, 0] * 3.4).tolist(), "fora": (_fa - _n * 0.03).tolist(), "dentro": (_de + _n * 0.03).tolist(), "topo": np.full((4, 8), 56.85).tolist()}
# torre redonda nos cantos, com o terreiro lajeado em cima (c093, nuvem: terreiro a 26,6 m, guarda a 27,0, pé a 20,3)
TORRE_LESTE = np.array(shapely.union(shapely.box(6.0, -173.6, 9.5, -165.5), shapely.box(6.0, -173.6, 12.25, -165.5).buffer(-1.7).buffer(1.7, quad_segs=5)).exterior.coords)[:-1]

# ---- plantas
_S1, _e, _f = np.array([-286.95, -211.0]), np.array([0.819, 0.574]), np.array([-0.574, 0.819])
OESTE_1 = [_S1, _S1 + 5.95 * _e, _S1 + 5.95 * (_e + _f), _S1 + 5.95 * _f]       # S, E, N, O
SUL_1 = [(-106.77, -251.9), (-101.21, -250.87), (-102.56, -243.55), (-108.13, -244.58)]
_c2 = np.array(D["torres"]["oeste_2"]["cantos"])
_u2, _v2 = unit(_c2[1] - _c2[0]), unit(_c2[3] - _c2[0])
_p2 = lambda u, v: _c2[0] + _u2 * u + _v2 * v  # noqa: E731
BRACO_2 = [_p2(7.9, 1.5), _p2(11.2, 1.5), _p2(13.8, 1.9), _p2(13.8, 6.1), _p2(11.2, 6.3), _p2(7.9, 6.3)]
# resto de muralha a NE da oeste_1: a laje alta, presa à torre, e o maciço roto mais baixo, até à rua
RESTO_ALTO = [(-283.9, -205.0), (-282.9, -206.6), (-278.4, -203.6), (-279.3, -200.8), (-281.0, -200.6), (-284.6, -203.3)]
RESTO_BAIXO = [(-281.0, -205.2), (-279.0, -205.9), (-275.6, -204.5), (-274.3, -202.4), (-274.2, -200.2), (-276.2, -199.4), (-280.8, -199.8), (-282.6, -201.6)]
PLATAFORMA = [sd(23.0, 1.3), sd(27.9, 1.6), (-250.9, -259.75), (-250.75, -258.3), sd(23.3, 6.0)]
SAPATA = [sd(5.3, 0.2), sd(12.0, 0.6), sd(11.6, 3.2), sd(9.4, 3.9), sd(6.3, 3.3), sd(5.0, 1.8)]
PILAR_N = [sd(-18.5, -0.9), sd(-17.0, -1.0), sd(-16.8, 0.2), sd(-18.3, 0.4)]
MURO_JARDIM = [(-240.35, -257.25), (-237.0, -256.35), (-234.0, -255.35), (-231.0, -254.4), (-228.3, -253.3), (-225.6, -252.2)]
MURO_RUA = [(-250.7, -260.1), (-252.4, -260.75), (-254.2, -261.3), (-255.9, -261.45)]
# muro baixo entre o baldio e as casas (linha clara na ortofoto; MDS 1,3 m acima do chão), só onde a nuvem o mostra
MURO_CASAS = [(-273.1, -244.1), (-271.6, -248.0), (-270.2, -251.4), (-269.1, -253.9)]
PONTAS_N2 = [([(-155.75, 42.3), (-153.95, 43.0), (-154.7, 45.6), (-156.5, 45.0)], 58.2), ([(-158.75, 42.95), (-157.15, 43.4), (-157.5, 44.6), (-158.9, 44.3)], 57.6)]


def _poligono(t):
    return shapely.make_valid(shapely.Polygon([tuple(p) for p in t["fora"]] + [tuple(p) for p in t["dentro"][::-1]]))


def planta():
    """Polígono de toda a cerca nova, para o terreno, a envolvente e as árvores."""
    g = [_poligono(t) for t in D["trocos"].values()] + [shapely.Polygon(t["cantos"]) for t in D["torres"].values()]
    g += [shapely.Polygon(q) for q in (OESTE_1, SUL_1, TORRE_LESTE, BRACO_2, RESTO_ALTO, RESTO_BAIXO, PLATAFORMA)]
    g += [shapely.Polygon(q) for q, _z in PONTAS_N2]
    g += [shapely.Polygon([sd(18.0, 1.0), sd(23.0, 1.2), sd(23.0, 3.2), sd(18.0, 3.0)])]
    g += [shapely.LineString(MURO_JARDIM).buffer(0.85, single_sided=True, cap_style="flat"), shapely.LineString(MURO_RUA).buffer(0.4), shapely.LineString(MURO_CASAS).buffer(0.2)]
    return shapely.union_all(g)


PLANTA = planta()


class Obra:
    """Ferramentas da cerca: cota do chão e ruído."""

    def __init__(self, cota, fbm):
        self.cota, self.fbm = cota, fbm

    def rug(self, x, y, z, amp, esc=1.6):
        """Relevo da face (m), para fora: fiadas gastas e falhas do reboco."""
        a = self.fbm(np.atleast_1d(x * 1.0 + 500), np.atleast_1d(y - z * 1.7 + 900), esc, 61)
        b = self.fbm(np.atleast_1d(y + 700 + z * 0.8), np.atleast_1d(x + z * 1.3 + 300), esc * 2.4, 62)
        return amp * (1.2 * a + 0.8 * b - 1.0)

    def pe(self, pts, fora, folga=1.0):
        """Cota de fundação: 1 m abaixo do chão mais baixo ali à volta."""
        pts, fora = np.asarray(pts, float), np.asarray(fora, float)
        z = np.min([np.atleast_1d(self.cota(*(pts + fora * k).T)) for k in (0.0, 0.5, 1.1, 1.8, 2.6)], axis=0)
        return ndi.minimum_filter1d(z, 5, mode="nearest") - folga


# ---- campos de reboco: o grau em cada ponto (s, z) da face. Limiares em GR: grés | juntas largas | reboco gasto | reboco inteiro
GR = (-0.5, 0.35, 1.0)
SEM_REBOCO = dict(graus=(-0.25,), nomes=PC.GRAUS[:2], fino=0.5, tol=0.20, dz=2)       # panos sem prova de reboco: só a argamassa a alargar


def limite(lim, larg=0.8, sem=1, man=1.5, manchas=()):
    """Reboco acima de lim(s), com o bordo comido e manchas (s, z, raio s, raio z, peso) onde a foto mostra a pedra (−) ou a argamassa (+)."""
    def f(s, z):
        g = np.clip((z - lim(s)) / larg, -1.9, 1.9)
        for s0, z0, rs, rz, w in manchas:
            g = g + w * np.exp(-(((s - s0) / rs) ** 2 + ((z - z0) / rz) ** 2))
        return g + 0.08 + man * 2 * (ruido(s, z, 2.6, sem) - 0.5) + man * 1.6 * (ruido(s, z, 0.7, sem + 1) - 0.5)
    return f


def solto(sem, base=-0.35, man=1.9):
    """Grés com a argamassa mais larga em manchas deitadas de 2 a 4 m."""
    return lambda s, z: base + man * 2 * (ruido(s, z, 3.4, sem) - 0.5) + man * 1.2 * (ruido(s, z, 0.8, sem + 1) - 0.5)


def fita(m, ob, fora, dentro, topo, campo_f, campo_d, amp=0.03, dentes=0.10, talude=0.0, semente=1, passo=1.4, rota=(0.0, 0.0), estilo=SEM_REBOCO, mat_topo="cv_topo"):
    """Pano corrido: faces de fora e de dentro com a pedra do pedra_cerca, topo com a crista medida (quatro filas de fora para
    dentro) e pontas fechadas. campo_*: função (s, z) do grau de reboco. rota: quanto a ponta (primeira, última) está desfeita, em metros."""
    fora, dentro = np.asarray(fora, float), np.asarray(dentro, float)
    topo = np.asarray(topo, float).copy()
    n = len(fora)
    r = np.random.default_rng(semente)
    # topo desdentado: pedras soltas a mais e a menos, mais nas arestas do que no miolo
    j = ndi.gaussian_filter1d(r.normal(size=(4, n)), 0.6, axis=1) * dentes * 1.5
    j[1:3] *= 0.5
    falha = (r.random((2, n)) < 0.16) * r.uniform(0.1, 0.35, (2, n)) * (dentes / 0.10)
    topo += j
    topo[0] -= falha[0]
    topo[3] -= falha[1]
    U = np.r_[0, np.cumsum(np.linalg.norm(np.diff((fora + dentro) / 2, axis=0), axis=1))]
    cai = []                                                    # pontas rotas: três ou quatro degraus desiguais de pedra arrancada
    for q, lado in zip(rota, (0, 1)):
        if q:
            k = 4 if q > 1.5 else 3
            w = np.cumsum(r.uniform(0.35, 1.0, k) * (0.55 + 0.25 * q))
            h = np.cumsum(r.uniform(0.6, 1.4, k)[::-1])[::-1]
            cai.append((lado, w, q * h / h[0]))
    if cai:
        cortes = np.concatenate([(w if lado == 0 else U[-1] - w)[:, None] + np.array([-0.03, 0.03]) for lado, w, _h in cai]).ravel()
        s2 = np.unique(np.r_[U, cortes[(cortes > 0.05) & (cortes < U[-1] - 0.05)]])
        fora, dentro = (np.stack([np.interp(s2, U, Q[:, k]) for k in (0, 1)], 1) for Q in (fora, dentro))
        topo = np.stack([np.interp(s2, U, x) for x in topo])
        U, n = s2, len(s2)
        for lado, w, h in cai:
            d = U if lado == 0 else U[-1] - U
            topo -= np.r_[h, 0.0][np.searchsorted(w, d)] * r.uniform(0.92, 1.08, 4)[:, None]
    topo[1:3] = np.maximum(topo[1:3], np.minimum(topo[0], topo[3]))       # o miolo não faz caleira abaixo das duas arestas
    N = (fora - dentro) / np.linalg.norm(fora - dentro, axis=1)[:, None]
    pes = []
    for linha, zt, sg, campo, sem in ((fora, topo[0], 1, campo_f, 0), (dentro, topo[3], -1, campo_d, 40)):
        pe = np.minimum(ob.pe(linha, N * sg), zt - 0.4)
        pes.append(pe)
        PC.parede(m, linha, N * sg, pe, zt, campo, amp=amp, talude=talude, passo=passo, semente=semente + sem, desloc=(sem * 0.13, 0.0), nfora=(N * sg)[n // 2], **estilo)
    F = np.array((0.0, 0.38, 0.62, 1.0))
    T = np.stack([fora + (dentro - fora) * f for f in F])
    for q in range(3):
        for i in range(n - 1):
            Q = [(*T[q, i], topo[q, i]), (*T[q, i + 1], topo[q, i + 1]), (*T[q + 1, i + 1], topo[q + 1, i + 1]), (*T[q + 1, i], topo[q + 1, i])]
            a, b = np.subtract(Q[2], Q[0]), np.subtract(Q[3], Q[1])
            nz = np.cross(a, b)
            if abs(nz[2]) > 0.72 * np.linalg.norm(nz) or np.ptp([v[2] for v in Q]) < 0.45:
                face_n(m, Q, (0, 0, 1), mat_topo)
            else:                                               # degrau da crista: é face de muro, com a UV ao alto
                uv = [(U[i], Q[0][2]), (U[i + 1], Q[1][2]), (U[i + 1], Q[2][2]), (U[i], Q[3][2])]
                m.face(Q if nz[2] > 0 else Q[::-1], estilo["nomes"][min(1, len(estilo["nomes"]) - 1)], uv if nz[2] > 0 else uv[::-1])
    for i, s0 in ((0, -1), (n - 1, 1)):                         # pontas
        d = unit((fora[1] - fora[0]) if i == 0 else (fora[-1] - fora[-2])) * s0
        V = N[i][None] * np.array([1.0, 0.24, -0.24, -1.0])[:, None]
        c = campo_f if i == 0 else (lambda s, z, L=U[-1]: campo_f(L + s, z))
        PC.parede(m, T[:, i], V, np.interp(F, [0, 1], [pes[0][i], pes[1][i]]), topo[:, i], c, amp=0, talude=talude, passo=passo, semente=semente + 90 + i, nfora=d, **estilo)
    return pes


def bloco(m, ob, q, topo, campo=None, amp=0.03, passo=1.2, talude=0.0, dentes=0.08, semente=3, mat_topo="cv_topo", pe=None, degrau=None, faixas=(), cunhais=None,
          aresta=0.06, furos=None, estilo=SEM_REBOCO):
    """Corpo de planta q (polígono) com a pedra do pedra_cerca, arestas gastas e topo irregular. topo: função (x, y) → cota, ou cota.
    campo(lado, s, z) → grau de reboco; cunhais: cota de baixo dos cunhais; furos: {lado: [(s, z, larg, alt)]}. Os cantos abertos
    (menos de 30°) alisam-se: a face segue curva."""
    q = ccw(q)
    r = np.random.default_rng(semente)
    ft = topo if callable(topo) else (lambda x, y: topo)
    P, nn, canto = [], [], []
    for a, b in zip(q, q[1:] + q[:1]):
        L = float(np.linalg.norm(b - a))
        k = max(int(round(L / 0.7)), 1)
        t = (b - a) / L
        for i in range(k):
            P.append(a + (b - a) * i / k)
            nn.append(np.array([t[1], -t[0]]))
            canto.append(i == 0)
    P, nn = np.array(P), np.array(nn)
    N = nn.copy()
    vivo = np.zeros(len(P), bool)
    for i in np.flatnonzero(canto):                 # bissetriz nos cantos, para as duas faces se encontrarem
        vivo[i] = nn[i] @ nn[i - 1] < 0.87
        b = nn[i] + nn[i - 1]
        b = b / max(np.linalg.norm(b), 1e-9)
        N[i] = b / max(float(b @ nn[i]), 0.45)
    if not vivo.any():
        vivo[0] = True
    zt = np.array([float(ft(*p)) for p in P]) + ndi.gaussian_filter1d(r.normal(size=len(P)), 0.5, mode="wrap") * dentes - (r.random(len(P)) < 0.15) * r.uniform(0.5, 2.5, len(P)) * dentes
    zp = float(ob.pe(P, N).min()) if pe is None else pe
    ks = np.flatnonzero(vivo)
    gasta = [PC._w(semente * 31 + i, aresta) if aresta else None for i in range(len(ks))]
    campo = campo or (lambda lado, s, z, g=solto(semente + 60): g(s + 9.0 * lado, z))
    U = 0.0
    for i, k in enumerate(ks):
        ix = np.arange(k, ks[(i + 1) % len(ks)] + (len(P) if i == len(ks) - 1 else 0) + 1) % len(P)
        V = N[ix]
        PC.parede(m, P[ix], V, np.full(len(ix), zp), zt[ix], lambda s, z, i=i: campo(i, s, z),
                  amp=amp, talude=talude, degrau=degrau, arestas=(gasta[i], gasta[(i + 1) % len(ks)]), passo=passo, cunhais=((cunhais,), (cunhais,)) if cunhais else (False, False),
                  faixas=faixas, furos=(furos or {}).get(i, ()), desloc=(U, 0.0), semente=semente * 7 + i, nfora=nn[ix[len(ix) // 2 if len(ix) > 2 else 0]], **estilo)
        U += float(np.linalg.norm(np.diff(P[ix], axis=0), axis=1).sum())
    # topo: triangulação dos bordos com pontos por dentro
    pl = shapely.Polygon(P)
    x0, y0, x1, y1 = pl.bounds
    gx, gy = np.meshgrid(np.arange(x0 + 0.3, x1, 0.8), np.arange(y0 + 0.3, y1, 0.8))
    k = shapely.contains_xy(pl.buffer(-0.35), gx, gy)
    I = np.stack([gx[k], gy[k]], 1)
    from scipy.spatial import Delaunay
    V = np.vstack([P, I])
    zi = np.r_[zt, [float(ft(*p)) + r.normal() * dentes * 0.5 for p in I]]
    for t in Delaunay(V).simplices:
        if pl.buffer(1e-6).contains(shapely.Point(V[t].mean(0))):
            face_n(m, [(*V[i], zi[i]) for i in t], (0, 0, 1), mat_topo)
    return zt


def _topo_grelha(t):
    """Cota do topo de uma torre a partir da grelha medida."""
    c, g = np.asarray(t["cantos"], float), np.asarray(t["topo"], float)
    u, v = c[1] - c[0], c[3] - c[0]
    Lu, Lv = np.linalg.norm(u), np.linalg.norm(v)

    def f(x, y):
        r = np.array([x, y]) - c[0]
        a, b = np.clip(r @ u / Lu**2, 0, 1) * (g.shape[1] - 1), np.clip(r @ v / Lv**2, 0, 1) * (g.shape[0] - 1)
        return float(ndi.map_coordinates(g, [[b], [a]], order=1)[0])
    return f


def parapeito(m, q, e, z0, z1, mat="cv_gres", aberturas=None, z_sol=None, semente=7, gasto=0.0):
    """Guarda de espessura e à volta do terraço (z0) de planta q; com aberturas = {face: [(s0, s1), …]} fica com merlões de z_sol a z1."""
    q = ccw(q)
    r = np.random.default_rng(semente)
    dentro = ccw(np.array(shapely.Polygon(q).buffer(-e, join_style="mitre").exterior.coords)[:-1])
    n = len(q)
    k0 = int(np.argmin([np.linalg.norm(p - q[0]) for p in dentro]))
    dentro = dentro[k0:] + dentro[:k0]
    zs = z1 if z_sol is None else z_sol
    for i in range(n):
        A, B, a, b = q[i], q[(i + 1) % n], dentro[i], dentro[(i + 1) % n]
        L = float(np.linalg.norm(B - A))
        t = (B - A) / L
        fora = np.array([t[1], -t[0]])
        cortes = [(0.0, L, True)]
        if aberturas is not None:
            v, x = [], 0.0
            for s0, s1 in aberturas.get(i, []):
                v += [(x, s0, True), (s0, s1, False)]
                x = s1
            cortes = v + [(x, L, True)]
        for s0, s1, cheio in cortes:
            # em esquadria nos cantos
            p = [A + t * s0, A + t * s1, b if s1 == L else A + t * s1 - fora * e, a if s0 == 0 else A + t * s0 - fora * e]
            z = (z1 + r.uniform(-0.10, 0.06) if aberturas is not None else z1 + r.uniform(-0.03, 0.03)) if cheio else zs
            if gasto:                               # sem merlões: pedras a mais e a menos, de 0,4 a 0,8 m, e bocados caídos
                k = max(int(L / 0.6), 2)
                f = np.r_[0, np.sort((np.arange(1, k) + r.uniform(-0.3, 0.3, k - 1)) / k), 1]
                zz = z1 + np.clip(ndi.gaussian_filter1d(r.normal(size=k), 0.8, mode="nearest") * gasto * 1.3 - gasto * 0.4 - (r.random(k) < 0.15) * gasto, -2.2 * gasto, 0.6 * gasto)
                p = np.array(p)
                for j in range(k):
                    a_, b_ = f[j], f[j + 1]
                    caixa(m, [tuple(p[0] + (p[1] - p[0]) * a_), tuple(p[0] + (p[1] - p[0]) * b_), tuple(p[3] + (p[2] - p[3]) * b_), tuple(p[3] + (p[2] - p[3]) * a_)], z0 - 0.05, float(zz[j]), mat, "cv_topo")
                continue
            caixa(m, [tuple(w) for w in p], z0 - 0.05, z, mat, "cv_topo")


def arco_so(m, ob):
    """Arco entre o pano e a torre de canto (082): abóbada de berço rebaixada na fenda, com o enchimento por cima."""
    f = lambda s: np.interp(s, [-17.4, 28.4], [-0.85, 1.85]) - 0.12       # noqa: E731  face do pano
    g = lambda s: np.interp(s, [18.3, 23.7], [2.42, 2.92]) + 0.14         # noqa: E731  face da torre
    s0, s1, zi, k = 19.0, 22.6, 32.0, 10
    P = []
    for s in (s0, s1):
        a, b = f(s), g(s)
        ang = np.linspace(math.pi, 0, k + 1)
        intra = [((a + b) / 2 + (b - a) / 2 * math.cos(x), zi + (b - a) / 2 * math.sin(x)) for x in ang]
        extra = [(d, float(np.interp((d - a) / (b - a), [0, 1], [34.35, 35.45]))) for d, _z in intra]
        P.append((s, intra, extra))
    p3 = lambda s, dz: (*sd(s, dz[0]), dz[1])                             # noqa: E731
    for i in range(k):
        (sa, ia, ea), (sb, ib, eb) = P
        face_n(m, [p3(sa, ia[i]), p3(sa, ia[i + 1]), p3(sb, ib[i + 1]), p3(sb, ib[i])], (0, 0, -1), "cv_misto")
        face_n(m, [p3(sa, ea[i]), p3(sa, ea[i + 1]), p3(sb, eb[i + 1]), p3(sb, eb[i])], (0, 0, 1), "cv_topo")
        for s, i_, e_, sg in ((sa, ia, ea, -1), (sb, ib, eb, 1)):
            face_n(m, [p3(s, i_[i]), p3(s, i_[i + 1]), p3(s, e_[i + 1]), p3(s, e_[i])], (*(T_P * sg), 0), "cv_misto")


OCRE = dict(graus=GR, nomes=PC.GRAUS, fino=0.15)
MIUDA = dict(graus=(), nomes=["cv_tosca"])


def poente(m, ob):
    t = D["trocos"]["poente"]
    s = np.array(t["s"])
    topo = np.array(t["topo"])
    topo[:, -2:] = topo[:, -3:-2]                  # a última estação já apanha a rua
    # face poente: a fotografia do Tiago reprojetada sobre o muro. Reboco na metade de cima, com o grés à vista entre s −0,5 e 5 e em
    # nódoas; por baixo do reboco, manchas de argamassa clara. Face nascente: 081 (para norte de s 13 não há fotografia: igual)
    s0 = s[0]
    lf = lambda q: np.interp(q + s0, [-17.4, -8, -1.5, 0.5, 4.8, 6.0, 10, 18, 22, 25, 28.4], [34.0, 33.9, 34.2, 34.9, 34.9, 32.7, 32.2, 31.9, 30.6, 29.0, 28.8])     # noqa: E731
    ld = lambda q: np.interp(q + s0, [-17.4, 10, 15.5, 19.4, 22.0, 22.8, 28.4], [34.5, 33.0, 32.2, 31.8, 31.0, 28.7, 28.4])                                    # noqa: E731
    mf = [(-6.0 - s0, 35.7, 4.0, 0.7, -2.0), (2.4 - s0, 34.4, 2.6, 1.8, -2.4), (17.4 - s0, 33.7, 0.8, 0.6, -2.2), (-12.0 - s0, 34.9, 1.6, 0.4, -1.4), (12.5 - s0, 34.6, 0.9, 0.35, -1.6),
          (4.8 - s0, 31.2, 2.4, 0.8, 1.7), (10.0 - s0, 30.7, 3.4, 0.7, 1.6), (-9.0 - s0, 32.4, 6.0, 0.7, 1.1)]
    md = [(16.5 - s0, 34.4, 1.6, 0.8, -1.5), (20.5 - s0, 33.2, 1.0, 0.7, -1.4), (13.0 - s0, 30.8, 2.5, 0.6, 1.0)]
    fita(m, ob, t["fora"], t["dentro"], topo, limite(lf, 0.75, 71, 1.3, mf), limite(ld, 0.75, 73, 1.2, md), amp=0.045, dentes=0.10, talude=0.10, semente=11, passo=1.2, estilo=OCRE)
    # parapeitos finos da ponta sul (nuvem: 34,0 m nas duas orlas; 081) e o pilarete a 35,5
    r = np.random.default_rng(5)
    for d0, a, b, zz in ((-1, 23.6, 28.1, 34.05), (1, 23.4, 27.6, 34.05)):
        ss = np.linspace(a, b, 10)
        for i in range(9):
            q = []
            for x, k in ((ss[i], 0), (ss[i + 1], 0), (ss[i + 1], 1), (ss[i], 1)):
                borda = np.interp(x, [10, 28.4], [-2.70, -1.0]) if d0 < 0 else np.interp(x, [-17.4, 28.4], [-0.85, 1.85])
                q.append(tuple(sd(x, borda - d0 * (0.04 + 0.33 * k))))
            caixa(m, q, 33.0, zz + r.uniform(-0.13, 0.06), "cv_reboco", "cv_topo")
    cheio = lambda lado, s, z: 1.4 + 2.2 * (ruido(s + lado * 7, z, 0.9, 77) - 0.5)       # noqa: E731
    bloco(m, ob, [sd(22.95, -1.2), sd(23.3, -1.2), sd(23.3, -0.2), sd(22.95, -0.2)], 35.5, cheio, pe=33.0, dentes=0.05, amp=0.0, aresta=0.03, semente=6, estilo=OCRE)
    _muro(m, ob, MURO_CASAS, 0.3, 28.95, dentes=0.03, amp=0.02, semente=24)
    # pilar roto da ponta norte e penedos de muralha caída ao pé
    lp = limite(lambda q: 0 * q + 32.0, 0.6, 79)
    bloco(m, ob, PILAR_N, 34.0, lambda lado, s, z: lp(s + lado * 5, z), dentes=0.2, amp=0.03, semente=8, estilo=OCRE)
    bloco(m, ob, SAPATA, lambda x, y: 29.75 - 0.25 * float((np.array([x, y]) - O_P) @ N_P - 0.5), dentes=0.28, amp=0.12, passo=0.7, semente=9, aresta=0.18, estilo=MIUDA)


def torre_so(m, ob):
    """Torre de canto SO: pé rosado liso até 26,4 m, grés até 29,1 m e o grande pano ocre até ao topo (36–37 m). Do lado da rua (lado 0) e da
    fenda o ocre acaba num cunhal de grés miúdo à vista de alto a baixo (082)."""
    t = D["torres"]["sudoeste"]

    def campo(lado, s, z):
        g = np.clip((z - 29.1 - 0.25 * np.sin(s * 1.1 + lado)) / 0.22, -2.5, 1.9) + 0.35 + 1.5 * (ruido(s + lado * 6, z, 1.3, 81) - 0.5)
        if lado == 0:                              # 082: falha comprida deitada por cima do grés, e o canto nascente à vista
            g = g - 3.0 * np.clip((s - 4.75) / 0.25, 0, 1) - 1.9 * np.exp(-(((s - 2.6) / 1.7) ** 2 + ((z - 30.3) / 0.28) ** 2)) - 1.2 * np.exp(-(((s - 3.4) / 1.2) ** 2 + ((z - 32.6) / 0.25) ** 2))
        elif lado == 1:
            g = g - 3.0 * np.clip((0.75 - s) / 0.25, 0, 1)
        return g
    bloco(m, ob, t["cantos"], _topo_grelha(t), campo, amp=0.035, dentes=0.12, talude=0.06, degrau=(25.7, 0.10), faixas=((0.0, lambda s: 26.4 + 1.1 * (ruido(s + 3.0, 0 * s, 1.5, 88) - 0.5) + 0.5 * (ruido(s, 0 * s, 0.4, 89) - 0.5), "cv_rosa"),), semente=21, aresta=0.05, estilo=OCRE)
    # terraço de alvenaria em que assentam a torre e a ponta do pano (082), com agulheiros, e o muro baixo que segue a rua (083)
    lp = limite(lambda q: 25.6 + 0 * q, 0.5, 83, 1.6)
    fu = {i: [(x, z, 0.16, 0.16) for x, z in ((0.9, 24.3), (2.5, 24.35), (1.6, 23.2))] for i in (1, 2)}
    bloco(m, ob, PLATAFORMA, 26.45, lambda lado, s, z: lp(s + lado * 5, z), amp=0.08, dentes=0.12, talude=0.25, passo=0.9, semente=22, aresta=0.12, furos=fu,
          estilo=dict(graus=(0.5, 1.1), nomes=["cv_tosca", "cv_gasto", "cv_reboco"]))
    arco_so(m, ob)
    _muro(m, ob, MURO_RUA, 0.7, 23.05, dentes=0.16, amp=0.07, semente=23)


def _muro(m, ob, linha, esp, topo, dentes, amp, semente, estilo=MIUDA):
    L = shapely.LineString(linha)
    k = max(int(L.length / 0.5), 2)
    p = np.array([L.interpolate(x).coords[0] for x in np.linspace(0, L.length, k + 1)])
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    if n.mean(0)[1] > 0:                            # a rua fica a sul
        n = -n
    g = solto(semente)
    fita(m, ob, p + n * esp / 2, p - n * esp / 2, np.full((4, k + 1), topo), g, g, amp=amp, dentes=dentes, semente=semente, estilo=estilo)
    return p, n


def oeste_1(m, ob):
    q = OESTE_1

    def campo(lado, s, z):                          # reprojeção da foto: miolo das faces com muita argamassa clara, bordos e topo em pedra
        w = np.clip((s - 0.55) / 0.5, 0, 1) * np.clip((5.4 - s) / 0.5, 0, 1) * np.clip((43.0 - z) / 0.6, 0, 1)
        return -1.0 + 1.2 * w + 1.5 * (ruido(s + lado * 8, z, 1.5, 85) - 0.5) + 1.3 * (ruido(s + lado * 8, z, 0.6, 86) - 0.5)
    bloco(m, ob, q, 43.8, campo, amp=0.03, dentes=0.0, talude=0.10, degrau=(36.2, 0.14), faixas=((0.0, 36.2, "cv_tosca"),), cunhais=36.2, semente=31, aresta=0.05, mat_topo="terraco",
          estilo=dict(graus=(-0.5, 0.35), nomes=PC.GRAUS[:3]))
    # aberturas entre merlões por face, a contar do primeiro canto (S→E, E→N, N→O, O→S)
    parapeito(m, q, 0.55, 43.8, 45.5, aberturas={0: [(0.75, 1.35), (4.05, 4.5)], 1: [(0.75, 1.2), (3.6, 4.05)], 2: [(4.05, 4.5)], 3: [(1.05, 1.65), (3.95, 4.55)]}, z_sol=44.45)
    alto = lambda x, y: 43.5 - 0.22 * float(np.linalg.norm(np.array([x, y]) - np.array([-284.0, -205.0])) > 4.0)   # noqa: E731
    bloco(m, ob, RESTO_ALTO, alto, amp=0.07, dentes=0.28, passo=0.9, semente=32, aresta=0.12)
    baixo = lambda x, y: float(np.interp(x, [-281, -278, -275.6, -274.2], [40.4, 40.2, 39.6, 38.6]))                # noqa: E731
    lb = limite(lambda q: 38.6 + 0 * q, 0.7, 87)
    bloco(m, ob, RESTO_BAIXO, baixo, lambda lado, s, z: lb(s + lado * 4, z), amp=0.14, dentes=0.32, passo=0.8, semente=33, aresta=0.18, estilo=OCRE)


def outras_torres(m, ob):
    for i, nome in enumerate(("norte_2", "norte_3", "norte_4", "norte_5", "oeste_2")):
        t = D["torres"][nome]
        ft = _topo_grelha(t)
        c = np.asarray(t["cantos"], float)
        bx = lambda x, y, c=c, ft=ft: ft(x, y) - 0.45 * float(np.clip(1 - np.linalg.norm(c - np.array([x, y]), axis=1).min() / 0.8, 0, 1))     # noqa: E731  cantos comidos
        bloco(m, ob, c, bx if nome != "oeste_2" else ft, amp=0.07, dentes=0.24 if nome != "oeste_2" else 0.08, talude=0.0, passo=1.6, semente=40 + i, aresta=0.20,
              estilo=SEM_REBOCO)
    for i, (q, z) in enumerate(PONTAS_N2):
        bloco(m, ob, q, z, amp=0.05, dentes=0.2, semente=50 + i, aresta=0.12)
    bloco(m, ob, BRACO_2, lambda x, y: float(np.interp((np.array([x, y]) - _c2[0]) @ _u2, [0, 11.2, 13.8], [46.4, 46.3, 44.4])), dentes=0.12, passo=1.6, semente=52)
    bloco(m, ob, SUL_1, 28.8, dentes=0.0, talude=0.05, passo=1.6, semente=53)
    # nuvem: guarda de 0,5 m a 30,0 m à volta do terraço de 28,8 m; o topo vai gasto, com pedras caídas
    parapeito(m, SUL_1, 0.5, 28.8, 30.0, mat="cv_misto", gasto=0.20)
    # torre redonda do lado nascente: terreiro de terra e pedra e guarda baixa gasta
    bloco(m, ob, TORRE_LESTE, 26.6, dentes=0.07, talude=0.08, passo=1.6, semente=54, aresta=0.12)
    p = shapely.Polygon(TORRE_LESTE)
    q = np.array(shapely.geometry.polygon.orient(p).exterior.coords)[:-1]
    f = [i for i in range(len(q)) if max(q[i][0], q[(i + 1) % len(q)][0]) > 6.5]        # aberta para a ladeira, a poente
    de = np.array([q[i] - 0.4 * unit(unit(q[(i + 1) % len(q)] - q[i]) @ np.array([[0, -1], [1, 0]]) + unit(q[i] - q[i - 1]) @ np.array([[0, -1], [1, 0]])) for i in range(len(q))])
    rl = np.random.default_rng(55)
    for i in f:
        k = (i + 1) % len(q)
        nk = max(int(np.linalg.norm(q[k] - q[i]) / 0.55), 1)
        for a, b in zip(np.arange(nk) / nk, np.arange(1, nk + 1) / nk):
            caixa(m, [tuple(q[i] + (q[k] - q[i]) * a), tuple(q[i] + (q[k] - q[i]) * b), tuple(de[i] + (de[k] - de[i]) * b), tuple(de[i] + (de[k] - de[i]) * a)], 26.4, 27.0 + rl.uniform(-0.2, 0.2), "cv_misto", "cv_topo")


def norte_merloado(m, ob):
    """Pano da alcáçova até à torre norte_1: adarve a 55,0 m, parapeito a 55,95 e merlões a 56,95; aberturas de 0,45 m lidas na nuvem."""
    t = D["trocos"]["norte_g"]
    s, fora, dentro = np.array(t["s"]), np.array(t["fora"]), np.array(t["dentro"])
    N = (fora - dentro) / np.linalg.norm(fora - dentro, axis=1)[:, None]
    fita(m, ob, fora, dentro, np.full((4, len(s)), 55.0), solto(61), solto(64), amp=0.035, dentes=0.0, semente=61, passo=2.0)
    vaos = [243.05, 245.3, 247.75, 250.15, 252.4, 254.85, 257.3, 259.8, 262.1, 268.75, 271.25, 273.65, 276.05, 278.5, 280.4, 282.55, 285.0, 287.35, 289.8]
    r = np.random.default_rng(62)
    p = lambda x, d: tuple(np.array([np.interp(x, s, (fora + N * d)[:, k]) for k in (0, 1)]))     # noqa: E731
    cortes = [240.7] + [b for v in vaos for b in (v - 0.23, v + 0.23)] + [290.7]
    for i in range(len(cortes) - 1):
        a, b = cortes[i], cortes[i + 1]
        n = max(int((b - a) / 1.3), 1)
        z = 56.95 + r.uniform(-0.06, 0.04) if i % 2 == 0 else 55.95
        for j in range(n if i % 2 else 1):
            caixa(m, [p(a, 0.02), p(b, 0.02), p(b, -0.72), p(a, -0.72)], 54.9, z, "cv_gres", "cv_topo")
    # guarita quadrada a meio do pano (nuvem: bordo a 57,0, interior a 55,9)
    q = [p(263.9, 0.62), p(267.6, 0.62), p(267.6, -1.0), p(263.9, -1.0)]
    bloco(m, ob, q, 55.9, dentes=0.0, amp=0.02, semente=63)
    parapeito(m, q, 0.5, 55.9, 57.0)
    return len(vaos) + 1


# pontas de cada troço de contenção que não encostam a nada (m de pano desfeito): a nuvem corta-as ali
ROTAS = {"norte_a": (0.8, 1.9), "norte_b": (2.4, 0.0), "leste_d": (0.4, 0.0), "leste_e": (0.7, 1.1), "oeste_b": (0.9, 0.5), "oeste_c": (0.5, 0.9), "sul_b": (0.0, 1.4), "leste": (0.0, 1.6),
         "leste_b": (0.0, 1.2), "leste_c": (0.3, 0.0), "porta_poente": (2.2, 0.0)}


CURVOS = ("oeste_c",)              # aqui a grelha larga cortava a curva e dobrava a face


def muro_jardim(m, ob):
    """Muro de suporte moderno do canteiro (081): pedra irregular alaranjada com capeamento de lajes."""
    p, n = _muro(m, ob, MURO_JARDIM, 0.45, 23.72, dentes=0.0, amp=0.0, semente=99, estilo=dict(graus=(), nomes=["cv_jardim"]))
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    f = lambda x, d: tuple(np.interp(x, L, (p + n * d)[:, k]) for k in (0, 1))          # noqa: E731
    r = np.random.default_rng(98)
    c = np.linspace(0, L[-1], int(L[-1] / 1.05) + 1)
    for a, b in zip(c[:-1], c[1:]):                 # uma laje de cada vez, com a junta aberta
        z = 23.86 + r.uniform(-0.01, 0.01)
        caixa(m, [f(a + 0.008, 0.29), f(b - 0.008, 0.29), f(b - 0.008, -0.27), f(a + 0.008, -0.27)], 23.70, z, "cv_capa", "cv_capa", fundo=True)


def _erva(ob, sitios, nome, pai, semente=5):
    """Tufos de erva seca e mato: folhas finas em triângulo, secas ou verdes. sitios = [(x, y, z, altura, seco 0..1)]."""
    import bpy
    from kit.materiais import MATS as MT, material
    for n_, c_ in (("erva_seca_cerca", (0.80, 0.67, 0.41)), ("erva_verde_cerca", (0.45, 0.50, 0.24))):
        if n_ not in MT:
            material(n_, c_, 0.95).use_backface_culling = False
    r = np.random.default_rng(semente)
    V, F, M = [], [], []
    for x, y, z, h, seco in sitios:
        for _ in range(int(r.integers(5, 8))):
            a, inc = r.uniform(0, 2 * math.pi), r.uniform(0.15, 0.75)
            d, p = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
            o = np.array([x, y]) + r.normal(0, 0.10, 2)
            hh = h * r.uniform(0.6, 1.15)
            b = len(V)
            for q, zz in ((-1, 0), (1, 0), (0, 1)):
                xy = o + p * q * 0.045 * (1 + h) + d * (hh * inc * zz)
                V.append((*xy, z - 0.05 + hh * zz))
            F.append((b, b + 1, b + 2))
            M.append(int(r.random() > seco))
    me = bpy.data.meshes.new(nome)
    me.from_pydata(V, [], F)
    me.update()
    me.materials.append(MT["erva_seca_cerca"])
    me.materials.append(MT["erva_verde_cerca"])
    me.polygons.foreach_set("material_index", M)
    o = bpy.data.objects.new(nome, me)
    bpy.context.scene.collection.objects.link(o)
    o["elemento"] = "vegetacao"
    o.parent = pai
    return len(F)


# baldio a poente (foto do Tiago: terra acastanhada) e canteiro a nascente (081): contornos no chão
BALDIO = shapely.Polygon([(-266.5, -217.0), (-256.0, -236.0), (-249.0, -250.0), (-253.5, -256.5), (-262.0, -252.5), (-272.0, -243.0), (-283.0, -232.0), (-291.0, -221.0), (-289.5, -211.0), (-282.0, -207.5),
                          (-275.0, -203.5), (-270.0, -210.0)])
CANTEIRO = shapely.Polygon([(-242.3, -257.0), (-240.35, -257.0), (-237.0, -256.1), (-234.0, -255.1), (-231.0, -254.15), (-228.3, -253.05), (-225.6, -251.95), (-229.0, -243.5), (-238.0, -238.0), (-251.0, -236.5)])


# arbustos e árvores pequenas do baldio: x, y, altura, raio
ARBUSTOS = [(-264.6, -232.9, 6.2, 3.3), (-267.8, -229.6, 3.6, 1.9), (-273.2, -227.4, 4.9, 2.7), (-270.6, -224.6, 3.0, 1.6), (-278.9, -210.4, 6.2, 2.9), (-276.6, -208.4, 5.4, 2.0), (-281.0, -213.4, 4.2, 1.9),
            (-273.6, -212.2, 5.0, 2.3), (-287.6, -216.8, 6.4, 3.3), (-284.0, -219.4, 3.6, 2.0), (-281.4, -217.0, 3.4, 1.7), (-279.4, -222.6, 4.0, 2.2), (-278.4, -227.4, 4.6, 2.4), (-274.6, -235.6, 4.0, 2.2),
            (-278.6, -232.6, 3.6, 1.9), (-276.2, -240.0, 4.6, 2.4), (-267.6, -247.4, 3.8, 2.1), (-263.6, -245.0, 3.0, 1.6), (-263.4, -240.2, 2.8, 1.5), (-274.8, -217.4, 3.2, 1.8), (-268.4, -219.4, 2.0, 1.1),
            (-259.4, -242.6, 2.2, 1.0), (-257.0, -246.4, 1.8, 0.9), (-270.4, -240.6, 2.4, 1.3), (-262.4, -249.6, 2.6, 1.4)]


def chao():
    """Classes de chão junto à cerca, por ordem: (nome, polígono)."""
    return [("canteiro_cerca", CANTEIRO.difference(PLANTA.buffer(-0.3))), ("baldio", BALDIO.difference(PLANTA.buffer(-0.3)))]


def terreno(X, Y, Z):
    """O chão de fora acaba no pé do muro: nos muros que seguram um degrau, a grelha não sobe para a face (o LiDAR de 0,5 m arredonda a aresta)."""
    Z = Z.copy()
    x0, y0, p = X[0, 0], Y[0, 0], X[0, 1] - X[0, 0]
    for nome in (*NOVOS, "oeste_c"):
        t = D["trocos"][nome]
        F, G = np.array(t["fora"]), np.array(t["dentro"])
        n = (F - G) / np.linalg.norm(F - G, axis=1)[:, None]
        alc = 0.9 if nome == "leste_e" else 2.4                 # à frente do leste_e só há o caminho de 1,5 m e depois a rua, 2 m abaixo
        q = F + n * alc
        ref = ndi.median_filter(ndi.map_coordinates(Z, [(q[:, 1] - y0) / p, (q[:, 0] - x0) / p], order=1), 7, mode="nearest")
        k = (np.abs(X - F[:, 0].mean()) < np.ptp(F[:, 0]) / 2 + 3) & (np.abs(Y - F[:, 1].mean()) < np.ptp(F[:, 1]) / 2 + 3)
        A = np.stack([X[k], Y[k]], 1)
        i = np.argmin(((A[:, None] - F[None]) ** 2).sum(2), 1)
        d = ((A - F[i]) * n[i]).sum(1)
        lado = np.abs((A - F[i]) @ np.array([1, 0]) * n[i][:, 1] - (A - F[i]) @ np.array([0, 1]) * n[i][:, 0]) < 0.6
        z = Z[k]
        m = lado & (d > -0.72 * np.linalg.norm(F - G, axis=1)[i]) & (d < alc)
        z[m] = np.minimum(z[m], ref[i][m] + 0.35)
        Z[k] = z
    return Z


PALETA = {"baldio": {"px": 384, "px_normal": 256, "cor": (0.56, 0.43, 0.32), "metros": 7.0, "textura": "terra"},
          "canteiro_cerca": {"px": 256, "px_normal": 256, "cor": (0.36, 0.40, 0.18), "metros": 6.0, "textura": "mato"}}


def vegetacao(cota, pai, pai_arb, casas=None):
    """Erva seca nos topos, mato ao pé dos panos, arbustos e ciprestes novos do canteiro (081) e os arbustos do baldio (foto do Tiago)."""
    from kit import arvores
    r = np.random.default_rng(17)
    S = []
    for nome, t in D["trocos"].items():
        if nome == "norte_g":
            continue
        F, G, Z, ss = np.array(t["fora"]), np.array(t["dentro"]), np.array(t["topo"]), np.array(t["s"])
        dens = 1.1 if nome == "poente" else 0.5
        ra, rb = (3.0 * q for q in ROTAS.get(nome, (0.0, 0.0)))     # nas pontas rotas o topo desce: sem erva em cima
        for s in np.arange(ss[0] + 0.5, ss[-1] - 0.5, 0.4):
            if ss[0] + ra < s < ss[-1] - rb and r.random() < dens * 0.6 and ruido(np.array([s]), np.array([0.0]), 4.0, 91)[0] > 0.45:      # topo
                f = r.uniform(0.2, 0.8)
                a, b = (np.array([np.interp(s, ss, Q[:, k]) for k in (0, 1)]) for Q in (F, G))
                S.append((*(a + (b - a) * f), float(np.interp(s, ss, Z[1 if f < 0.5 else 2])), r.uniform(0.25, 0.6), 0.85))
            if r.random() < 0.55:                                                                         # pé
                a, b = (np.array([np.interp(s, ss, Q[:, k]) for k in (0, 1)]) for Q in (F, G))
                p = a + unit(a - b) * r.uniform(0.35, 1.0)
                deg = np.ptp([float(cota(p[0] + dx, p[1] + dy)) for dx, dy in ((0, 0), (0.7, 0), (-0.7, 0), (0, 0.7), (0, -0.7))])   # num degrau o tufo ficava enterrado
                if deg < 0.8 and (casas is None or not casas.contains(shapely.Point(*p))):
                    S.append((*p, float(cota(*p)), r.uniform(0.25, 0.65), r.uniform(0.2, 0.9)))
    for nome, n in (("sudoeste", 75), ("norte_2", 26), ("norte_3", 26), ("norte_4", 20), ("norte_5", 18)):
        t = D["torres"][nome]
        c, f = np.asarray(t["cantos"], float), _topo_grelha(t)
        for _ in range(n):
            p = c[0] + (c[1] - c[0]) * r.uniform(0.08, 0.92) + (c[3] - c[0]) * r.uniform(0.08, 0.92)
            S.append((*p, f(*p), r.uniform(0.35, 0.95) if nome == "sudoeste" else r.uniform(0.2, 0.5), 0.95))
    for _ in range(14):                                                                                   # oeste_1 e o resto a NE
        p = OESTE_1[0] + 5.95 * (_e * r.uniform(0.15, 0.85) + _f * r.uniform(0.5, 0.85))
        S.append((*p, 43.8, r.uniform(0.4, 0.9), 0.5))
    for poli, n, h, seco in ((BALDIO, 260, (0.25, 0.8), (0.4, 1.0)), (CANTEIRO, 45, (0.3, 0.6), (0.0, 0.25))):
        x0, y0, x1, y1 = poli.bounds
        livre = poli.difference(PLANTA.buffer(0.2) if casas is None else PLANTA.buffer(0.2).union(casas))
        for x, y in zip(r.uniform(x0, x1, n * 2), r.uniform(y0, y1, n * 2)):
            if livre.contains(shapely.Point(x, y)):
                S.append((x, y, float(cota(x, y)), r.uniform(*h), r.uniform(*seco)))
    ob = Obra(cota, None)
    tri = _erva(ob, S, "erva_cerca", pai)
    arb = []

    def planta_arb(x, y, h, raio, tipo="folhosa", enterra=0.7):
        p = shapely.Point(x, y)
        if PLANTA.distance(p) > raio * 0.9 and shapely.Polygon(SAPATA).distance(p) > raio * 0.6 and (casas is None or casas.distance(p) > raio * 0.9):
            arb.append(dict(x=x, y=y, z=float(cota(x, y)) - enterra, h=h, raio=raio, tipo=tipo))
    # canteiro: maciço de arbustos junto ao muro e pela encosta acima, e os ciprestes novos em fila no alto
    x0, y0, x1, y1 = CANTEIRO.bounds
    for x in np.arange(x0, x1, 1.5):
        for y in np.arange(y0, y1, 1.5):
            q = shapely.Point(x + r.uniform(-0.4, 0.4), y + r.uniform(-0.4, 0.4))
            if CANTEIRO.buffer(-0.9).contains(q):
                planta_arb(q.x, q.y, r.uniform(1.8, 2.5), r.uniform(0.9, 1.2), enterra=0.85)
    for x, y in ((-243.0, -243.6), (-240.0, -244.2), (-237.2, -243.4), (-234.6, -244.6), (-232.0, -245.0), (-229.6, -246.0)):
        planta_arb(x, y, r.uniform(3.4, 4.4), 0.85, "conifera", 0.1)
    # baldio: copas da foto do Tiago (lugar e tamanho reprojetados) acertadas com as copas do MDS: grandes, e de tamanhos diferentes
    for x, y, h, raio in ARBUSTOS:
        planta_arb(x, y, h, raio, enterra=(0.42 if h > 5 else 0.34) * h)
    # mato encostado ao pé do pano poente (foto do Tiago): moitas baixas, de tamanhos diferentes, quase seguidas
    t = D["trocos"]["poente"]
    F, G, ss = np.array(t["fora"]), np.array(t["dentro"]), np.array(t["s"])
    r2, s = np.random.default_rng(23), ss[0] + 0.8
    while s < ss[-1] - 9.0:                                # nos últimos 9 m há o bloco caído
        rr = float(np.clip(r2.lognormal(-0.05, 0.35), 0.55, 1.8))
        a, b = (np.array([np.interp(s, ss, Q[:, k]) for k in (0, 1)]) for Q in (F, G))
        p = a + unit(a - b) * (rr * r2.uniform(0.95, 1.25) + 0.15)
        if r2.random() < 0.78 and all(math.hypot(q["x"] - p[0], q["y"] - p[1]) > 0.5 * (q["raio"] + rr) for q in arb):
            planta_arb(*p, rr * r2.uniform(1.5, 2.1), rr, enterra=0.6 * rr)
        s += rr * r2.uniform(1.0, 1.9)
    x0, y0, x1, y1 = BALDIO.bounds
    for x, y in zip(r.uniform(x0, x1, 220), r.uniform(y0, y1, 220)):
        rr = float(np.clip(r.lognormal(-0.25, 0.4), 0.5, 1.7))
        if BALDIO.buffer(-0.8).contains(shapely.Point(x, y)) and all(math.hypot(a["x"] - x, a["y"] - y) > 0.7 * (a["raio"] + rr) + 0.9 for a in arb):
            planta_arb(x, y, rr * r.uniform(1.5, 2.1), rr, enterra=0.55 * rr)
    fino = arvores._ICO[2] if 2 in arvores._ICO else arvores._ico(2)
    arvores._ICO[2] = arvores._ico(1)
    inf = arvores.plantar(arb, obra=None, pai=pai_arb, nome="arbustos_cerca", semente=19, tronco_frac=0.14)
    arvores._ICO[2] = fino
    import bpy
    tr = inf["objetos"].get("tronco")                          # copas até ao chão: os troncos ficavam enterrados
    if tr:
        inf["triangulos"] -= len(tr.data.polygons)
        bpy.data.objects.remove(tr)
    return {"tufos": len(S), "triangulos_erva": tri, "arbustos": inf["plantadas"], "triangulos_arbustos": inf["triangulos"]}


def _tirar_enterradas(me, cota):
    """Primeira passagem, ainda sem terreno: conta o chão mais baixo ali à volta (a grelha desce junto aos muros que seguram um degrau)."""
    viz = [(0, 0)] + [(r * math.cos(k * math.pi / 6), r * math.sin(k * math.pi / 6)) for r in (1.2, 2.4, 3.6) for k in range(12)]
    return _tirar_ilhas(me, lambda V: V[:, 2] - np.min([cota(V[:, 0] + a, V[:, 1] + b) for a, b in viz], axis=0) + 0.3)


def _tirar_ilhas(me, altura, fundir=False):
    """Tira as manchas de pedra (ilhas de um só material) que ficam inteiras debaixo do chão: não se veem e pesam no GLB."""
    n = len(me.vertices)
    V = np.empty(n * 3)
    me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3)
    chave = np.unique(np.round(V, 3), axis=0, return_inverse=True)[1].ravel()
    acima = altura(V)
    fundo = acima < 0
    pai = {}

    def raiz(a):
        while pai.setdefault(a, a) != a:
            pai[a] = pai[pai[a]]
            a = pai[a]
        return a
    faces = [(p.material_index, list(p.vertices)) for p in me.polygons]
    dona = {}
    for i, (k, vs) in enumerate(faces):                         # vizinhas são as que partilham uma aresta só entre as duas (como no tecnico.py)
        q = V[vs]
        # as lascas com menos de 1,2 cm de altura não ligam: a quantização do Draco (7 mm) desfá-las e a ilha solta-se
        if me.polygons[i].area * 2 > 0.012 * max(np.linalg.norm(q - np.roll(q, 1, 0), axis=1)):
            for a, b in zip(vs, vs[1:] + vs[:1]):
                dona.setdefault((k, *sorted((chave[a], chave[b]))), []).append(i)
    for fs in dona.values():
        if len(fs) == 2:
            pai[raiz(fs[0])] = raiz(fs[1])
    a_vista = {raiz(i) for i, (k, vs) in enumerate(faces) if not fundo[vs].all()}
    fora = [i for i in range(len(faces)) if raiz(i) not in a_vista]
    # manchas quase todas enterradas, com um bico de fora: passam para a pedra vizinha, para não abrir buracos
    ilhas, arestas = {}, {}
    for i, (_k, vs) in enumerate(faces):
        if raiz(i) in a_vista:
            ilhas.setdefault(raiz(i), []).append(i)
            for a, b in zip(vs, vs[1:] + vs[:1]):
                arestas.setdefault(tuple(sorted((chave[a], chave[b]))), []).append(i)
    quase = set()
    for q, fs in ilhas.items() if fundir else ():
        vs = np.unique([v for i in fs for v in faces[i][1]])
        if acima[vs[np.argmax(V[vs, 2])]] < 0.4 or fundo[vs].mean() > 0.85:
            quase.add(q)
    for q in quase:
        viz = {}
        for i in ilhas[q]:
            vs = faces[i][1]
            for a, b in zip(vs, vs[1:] + vs[:1]):
                for j in arestas[tuple(sorted((chave[a], chave[b])))]:
                    if raiz(j) != q and faces[j][0] != faces[i][0] and (raiz(j) not in quase or raiz(j) < q):
                        viz[faces[j][0]] = viz.get(faces[j][0], 0) + (1 if raiz(j) in quase else 100)
        if viz:
            novo = max(viz, key=viz.get)
            for i in ilhas[q]:
                me.polygons[i].material_index = novo
        elif fundo[np.unique([v for i in ilhas[q] for v in faces[i][1]])].mean() > 0.6:
            fora += ilhas[q]                                    # sem pedra à volta: é só o bico
    if fora:
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.faces[i] for i in fora], context="FACES")
        bm.to_mesh(me)
        bm.free()
    return len(fora)


def _tons(vcor):
    """Cor por vértice com um tom próprio por troço e por torre (± 4 L*), para a mesma pedra não se ler igual em toda a volta."""
    partes = [(D["trocos"][k], _poligono(D["trocos"][k])) for k in CONTENCAO + ("norte_g",)] + [(t, shapely.Polygon(t["cantos"])) for t in D["torres"].values()]
    pl = [p for _t, p in partes] + [shapely.Polygon(SUL_1), shapely.Polygon(TORRE_LESTE)]
    f = 1 + 0.17 * np.array([-0.9, 0.5, -0.2, 0.9, -0.6, 0.2])[np.arange(len(pl)) * 5 % 6 if len(pl) % 6 else np.arange(len(pl)) % 6]
    f = f * (1 + np.random.default_rng(12).uniform(-0.03, 0.03, len(pl)))

    def g(co, nrm):
        q = shapely.points(co[:, 0], co[:, 1])
        d = np.stack([shapely.distance(p, q) for p in pl])
        w = np.exp(-d / 0.5) + 1e-12                        # passagem de 1 a 2 m nas ligações
        return np.clip(vcor(co, nrm) * ((w * f[:, None]).sum(0) / w.sum(0))[:, None], 0, 1)
    return g


def limpar_enterradas(objetos, chao_obs):
    """Depois de haver terreno: tira as ilhas (por material) que ficam inteiras debaixo do chão final, medido na vertical de cada vértice."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    V, F = [], []
    for o in chao_obs:
        b = len(V)
        V += [tuple(o.matrix_world @ v.co) for v in o.data.vertices]
        F += [[b + i for i in p.vertices] for p in o.data.polygons]
    bvh = BVHTree.FromPolygons(V, F)

    def solo(x, y):
        h = bvh.ray_cast(Vector((float(x), float(y), 300.0)), Vector((0, 0, -1)))[0]
        return h.z if h else -1e9
    # primeiro as faces inteiras a mais de 15 cm de fundo: sem elas não há lascas que o Draco solte da ilha
    fundas = 0
    for o in objetos:
        me = o.data
        prof = [solo(*(o.matrix_world @ v.co)[:2]) - (o.matrix_world @ v.co).z for v in me.vertices]
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        fs = [f for f in bm.faces if all(prof[v.index] > 0.15 for v in f.verts)]
        fundas += len(fs)
        bmesh.ops.delete(bm, geom=fs, context="FACES")
        bm.to_mesh(me)
        bm.free()
    return fundas + sum(_tirar_ilhas(o.data, lambda W: W[:, 2] - np.array([solo(*w[:2]) for w in W]) + 0.02, fundir) for fundir in (True, True, True, False) for o in objetos)


def construir(Malha, cota, fbm, pai, vcor):
    ob = Obra(cota, fbm)
    info = {}
    n = 0
    tons = _tons(vcor)

    def objeto(nome, *partes):
        m = Malha(MATS)
        out = [p(m, ob) for p in partes]
        o = m.objeto(nome, "cerca", pai, uv=2.0, vcor=tons if nome in ("torres_vila", "cerca_vila") else vcor, recalc=False)
        _tirar_enterradas(o.data, cota)
        o.data.shade_smooth()                                  # relevo macio, com as arestas vivas
        o.data.set_sharp_from_angle(angle=math.radians(32))
        return out

    def contencao(m, ob):
        for i, nome in enumerate(CONTENCAO):
            t = D["trocos"][nome]
            fita(m, ob, t["fora"], t["dentro"], t["topo"], solto(200 + 3 * i, 0.15 if nome == "leste_c" else -0.35), solto(300 + 3 * i), amp=0.04, dentes=0.05 if nome in ("leste_d", "leste_e") else 0.09, semente=80 + i, passo=1.2 if nome in CURVOS else 3.6, estilo=dict(SEM_REBOCO, fino=0.8, tol=0.30, dz=2 if nome in CURVOS else 4),
                 rota=ROTAS.get(nome, (0.0, 0.0)))
    objeto("cerca_poente", poente)
    objeto("torre_sudoeste", torre_so)
    objeto("torre_oeste_1", oeste_1)
    objeto("torres_vila", outras_torres)
    n = objeto("cerca_vila", norte_merloado, contencao, muro_jardim)[0]
    for nome, t in D["trocos"].items():
        F = np.array(t["fora"])
        z = np.array(t["topo"])
        info[nome] = {"comprimento_m": round(float(np.linalg.norm(np.diff(F, axis=0), axis=1).sum()), 1), "topo_mediana": round(float(np.median(z)), 2)}
    torres = {k: {"topo": round(float(np.max(t["topo"])), 2)} for k, t in D["torres"].items()}
    torres.update(oeste_1={"topo": 45.5, "terraco": 43.8}, sul_1={"topo": 30.0, "terraco": 28.8}, torre_leste={"topo": 27.05, "terraco": 26.6})
    return info, torres, n
