"""A cerca da vila de Silves (dez. 2026): panos, torres e restos, medidos na nuvem de pontos da DGT (medir_cerca.py, dados/cerca.json)
e lidos na fotografia de drone do Tiago e em cerca081–084, c090 e c093.

- Pano poente (de (−269; −221) a (−242; −258)): faces direitas, topo com a crista da nuvem, parapeitos finos na ponta sul.
- Torre de canto SO: albarrã, separada do pano por uma fenda de c. 1,2 m e presa a ele por um arco alto (082).
- oeste_1: 5,95 m de lado, merlões a 45,5 m com as aberturas lidas na foto e na nuvem; a NE o resto de muralha roto.
- norte_g: o pano da alcáçova até à norte_1, com adarve e merlões (nuvem, c090). Os outros panos do norte, do sul e do leste são
  muros de contenção com a crista medida, sem coroamento inventado.
O arco e o pilar da norte_1 e o troço da Porta da Cidade ficam no construir.py, como estavam.
"""
import json
import math
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage as ndi

from formas import arco_redondo, caixa, face_n, unit

AQUI = Path(__file__).resolve().parent
D = json.loads((AQUI / "dados" / "cerca.json").read_text())
MATS = ["cerca", "taipa", "muro_topo", "reboco_rosa", "terraco"]
CONTENCAO = ("norte_a", "norte_b", "norte_c", "norte_d", "norte_e", "norte_f", "oeste_b", "oeste_c", "sul_a", "sul_b", "leste")

# referencial do pano poente (o mesmo do medir_cerca.py)
O_P = np.array([-258.5, -235.0])
T_P = np.array([17.5, -22.5]) / math.hypot(17.5, 22.5)
N_P = np.array([T_P[1], -T_P[0]])


def sd(s, d):
    return O_P + T_P * s + N_P * d


def ccw(q):
    q = [np.asarray(p, float) for p in q]
    return q if shapely.Polygon(q).exterior.is_ccw else q[::-1]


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
PONTAS_N2 = [([(-155.75, 42.3), (-153.95, 43.0), (-154.7, 45.6), (-156.5, 45.0)], 58.2), ([(-158.75, 42.95), (-157.15, 43.4), (-157.5, 44.6), (-158.9, 44.3)], 57.6)]


def _poligono(t):
    return shapely.make_valid(shapely.Polygon([tuple(p) for p in t["fora"]] + [tuple(p) for p in t["dentro"][::-1]]))


def planta():
    """Polígono de toda a cerca nova, para o terreno, a envolvente e as árvores."""
    g = [_poligono(t) for t in D["trocos"].values()] + [shapely.Polygon(t["cantos"]) for t in D["torres"].values()]
    g += [shapely.Polygon(q) for q in (OESTE_1, SUL_1, BRACO_2, RESTO_ALTO, RESTO_BAIXO, PLATAFORMA)]
    g += [shapely.Polygon(q) for q, _z in PONTAS_N2]
    g += [shapely.Polygon([sd(18.0, 1.0), sd(23.0, 1.2), sd(23.0, 3.2), sd(18.0, 3.0)])]
    g += [shapely.LineString(MURO_JARDIM).buffer(0.85, single_sided=True, cap_style="flat"), shapely.LineString(MURO_RUA).buffer(0.4)]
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
        z = np.min([np.atleast_1d(self.cota(*(pts + fora * k).T)) for k in (0.0, 0.5, 1.1)], axis=0)
        return ndi.minimum_filter1d(z, 5, mode="nearest") - folga


def _grelha(m, X, Z, U, N, mat):
    """Quadros de uma grelha de pontos X [fila, coluna, 2] e Z [fila, coluna]; N normal por coluna; mat(z, coluna)."""
    for j in range(X.shape[0] - 1):
        for i in range(X.shape[1] - 1):
            q = [(j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)]
            zc = np.mean([Z[k] for k in q])
            pts, uv = [(*X[k], Z[k]) for k in q], [(U[k[1]], Z[k]) for k in q]
            n = N[i] + N[i + 1]
            a = np.asarray(pts)
            nn = np.cross(a[2] - a[0], a[3] - a[1])
            if nn[:2] @ n < 0:
                pts, uv = pts[::-1], uv[::-1]
            m.face(pts, mat(zc, i), uv)


def fita(m, ob, fora, dentro, topo, faixa_f, faixa_d, amp=0.05, dentes=0.10, talude=0.0, semente=1, passo_z=1.4, pe_f=None):
    """Pano corrido: faces de fora e de dentro em grelha com relevo, topo com a crista medida (filas de fora para dentro) e pontas
    fechadas. faixa_f, faixa_d: para cada estação, cotas dos limites entre materiais, de baixo para cima, e os seus nomes."""
    fora, dentro = np.asarray(fora, float), np.asarray(dentro, float)
    topo = np.asarray(topo, float).copy()
    n = len(fora)
    r = np.random.default_rng(semente)
    w = unit(1.0 * (fora - dentro).mean(0))
    N = (fora - dentro) / np.linalg.norm(fora - dentro, axis=1)[:, None]
    del w
    # topo desdentado: pedras soltas a mais e a menos, mais nas arestas do que no miolo
    j = ndi.gaussian_filter1d(r.normal(size=(4, n)), 0.6, axis=1) * dentes * 1.5
    j[1:3] *= 0.5
    falha = (r.random((2, n)) < 0.16) * r.uniform(0.1, 0.35, (2, n)) * (dentes / 0.10)
    topo += j
    topo[0] -= falha[0]
    topo[3] -= falha[1]
    U = np.r_[0, np.cumsum(np.linalg.norm(np.diff((fora + dentro) / 2, axis=0), axis=1))]
    colunas = []
    for lado, linha, zt, faixa in ((1, fora, topo[0], faixa_f), (-1, dentro, topo[3], faixa_d)):
        pe = ob.pe(linha, N * lado) if lado < 0 or pe_f is None else np.minimum(ob.pe(linha, N * lado), pe_f)
        pe = np.minimum(pe, zt - 0.4)
        lim, mats = faixa
        nz = max(int(math.ceil((np.max(zt - pe)) / passo_z)), 2)
        # as filas seguem os limites entre materiais: cada faixa tem as suas
        cortes = [pe] + [np.clip(np.asarray(L, float), pe + 0.05 * (k + 1), zt - 0.05 * (len(lim) - k)) for k, L in enumerate(lim)] + [zt]
        Z, donos = [pe], []
        for k in range(len(cortes) - 1):
            a, b = cortes[k], cortes[k + 1]
            q = max(int(round(nz * np.median(b - a) / max(np.median(zt - pe), 0.1))), 1)
            for h in range(1, q + 1):
                Z.append(a + (b - a) * h / q)
                donos.append(mats[k])
        Z = np.array(Z)
        X = np.repeat(linha[None], len(Z), 0)
        for q in range(len(Z) - 1):
            g = ob.rug(X[q, :, 0], X[q, :, 1], Z[q], amp) + talude * np.clip(zt - Z[q], 0, 12) / 10
            X[q] += (N * lado) * g[:, None]
        for q in range(len(Z) - 1):
            _grelha(m, X[q:q + 2], Z[q:q + 2], U, N * lado, lambda _z, _i, q=q: donos[q])
        colunas.append((X, Z, donos))
    # topo
    F = np.array((0.0, 0.38, 0.62, 1.0))
    T = np.stack([fora + (dentro - fora) * f for f in F])
    for q in range(3):
        for i in range(n - 1):
            face_n(m, [(*T[q, i], topo[q, i]), (*T[q, i + 1], topo[q, i + 1]), (*T[q + 1, i + 1], topo[q + 1, i + 1]), (*T[q + 1, i], topo[q + 1, i])], (0, 0, 1), "muro_topo")
    # pontas: a face de topo entre a coluna de fora e a de dentro
    for i, s in ((0, -1), (n - 1, 1)):
        d = (fora[1] - fora[0]) if i == 0 else (fora[-1] - fora[-2])
        nrm = (*(unit(d) * s), 0.0)
        (Xf, Zf, df), (Xd, Zd, _) = colunas
        L = float(np.linalg.norm(fora[i] - dentro[i]))
        # os níveis da face de fora mandam; a de dentro interpola-se
        zi = np.interp(np.linspace(0, 1, len(Zf)), np.linspace(0, 1, len(Zd)), Zd[:, i])
        xi = np.stack([np.interp(zi, Zd[:, i], Xd[:, i, k]) for k in (0, 1)], 1)
        for q in range(len(Zf) - 1):
            a, b, c, e = (*Xf[q, i], Zf[q, i]), (*xi[q], zi[q]), (*xi[q + 1], zi[q + 1]), (*Xf[q + 1, i], Zf[q + 1, i])
            pts, uv = [a, b, c, e], [(0, a[2]), (L, b[2]), (L, c[2]), (0, e[2])]
            if np.cross(np.subtract(c, a), np.subtract(e, b)) @ np.array(nrm) < 0:
                pts, uv = pts[::-1], uv[::-1]
            m.face(pts, df[q], uv)
        # e o bico por cima da corda, até à crista
        face_n(m, [(*T[q, i], topo[q, i]) for q in range(4)], nrm, df[-1])
    return colunas


def bloco(m, ob, q, topo, faixas, amp=0.06, passo=0.7, passo_z=1.4, talude=0.0, dentes=0.08, semente=3, mat_topo="muro_topo", pe=None, base=None):
    """Corpo de planta q (polígono) com faces em grelha, relevo e topo irregular. topo: função (x, y) -> cota, ou cota.
    faixas: ([limites], [materiais]) de baixo para cima; base: (cota, saliência) de um pé mais largo."""
    q = ccw(q)
    r = np.random.default_rng(semente)
    ft = topo if callable(topo) else (lambda x, y: topo)
    P, nn, canto = [], [], []
    for a, b in zip(q, q[1:] + q[:1]):
        L = float(np.linalg.norm(b - a))
        k = max(int(round(L / passo)), 1)
        t = (b - a) / L
        for i in range(k):
            P.append(a + (b - a) * i / k)
            nn.append(np.array([t[1], -t[0]]))
            canto.append(i == 0)
    P, nn = np.array(P), np.array(nn)
    N = nn.copy()
    for i in np.flatnonzero(canto):                 # bissetriz nos cantos, para as duas faces se encontrarem
        b = nn[i] + nn[i - 1]
        b = b / max(np.linalg.norm(b), 1e-9)
        N[i] = b / max(float(b @ nn[i]), 0.45)
    zt = np.array([float(ft(*p)) for p in P]) + ndi.gaussian_filter1d(r.normal(size=len(P)), 0.5, mode="wrap") * dentes - (r.random(len(P)) < 0.15) * r.uniform(0.5, 2.5, len(P)) * dentes
    zp = (np.full(len(P), float(ob.pe(P, N).min())) if pe is None else np.full(len(P), pe))
    lim, mats = faixas
    cortes = [zp] + [np.minimum(np.maximum(L + ob.rug(P[:, 0], P[:, 1], zp * 0, 0.16, 1.1), zp + 0.05 * (k + 1)), zt - 0.1) for k, L in enumerate(lim)] + [zt]
    Z, donos = [zp], []
    for k in range(len(cortes) - 1):
        a, b = cortes[k], cortes[k + 1]
        h = max(int(math.ceil(np.median(b - a) / passo_z)), 1)
        for g in range(1, h + 1):
            Z.append(a + (b - a) * g / h)
            donos.append(mats[k])
    Z = np.array(Z)
    X = np.repeat(P[None], len(Z), 0)
    for j in range(len(Z) - 1):
        g = ob.rug(P[:, 0], P[:, 1], Z[j], amp) * np.where(canto, 0.4, 1.0) + talude * np.clip(zt - Z[j], 0, 14) / 10
        if base is not None:
            g = g + base[1] * np.clip((base[0] - Z[j]) / 0.12, 0, 1)
        X[j] += N * g[:, None]
    n = len(P)
    U = np.r_[0, np.cumsum(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1))]
    for j in range(len(Z) - 1):
        for i in range(n):
            k = (i + 1) % n
            pts = [(*X[j, i], Z[j, i]), (*X[j, k], Z[j, k]), (*X[j + 1, k], Z[j + 1, k]), (*X[j + 1, i], Z[j + 1, i])]
            m.face(pts, donos[j], [(U[i], pts[0][2]), (U[i + 1], pts[1][2]), (U[i + 1], pts[2][2]), (U[i], pts[3][2])])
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


def parapeito(m, q, e, z0, z1, mat="cerca", aberturas=None, z_sol=None, semente=7):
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
            caixa(m, [tuple(w) for w in p], z0 - 0.05, z, mat, "muro_topo")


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
        face_n(m, [p3(sa, ia[i]), p3(sa, ia[i + 1]), p3(sb, ib[i + 1]), p3(sb, ib[i])], (0, 0, -1), "cerca")
        face_n(m, [p3(sa, ea[i]), p3(sa, ea[i + 1]), p3(sb, eb[i + 1]), p3(sb, eb[i])], (0, 0, 1), "muro_topo")
        for s, i_, e_, sg in ((sa, ia, ea, -1), (sb, ib, eb, 1)):
            face_n(m, [p3(s, i_[i]), p3(s, i_[i + 1]), p3(s, e_[i + 1]), p3(s, e_[i])], (*(T_P * sg), 0), "cerca")


def poente(m, ob):
    t = D["trocos"]["poente"]
    s = np.array(t["s"])
    topo = np.array(t["topo"])
    topo[:, -2:] = topo[:, -3:-2]                  # a última estação já apanha a rua
    # limite entre o grés e o reboco, na face poente (foto do Tiago reprojetada) e na nascente (081)
    lim_f = np.interp(s, [-17.4, -10, -4, -1.5, 0, 3, 4.6, 5.6, 14, 18.7, 25, 28.4], [33.3, 33.2, 33.7, 35.4, 36.2, 36.0, 34.4, 32.4, 32.0, 31.8, 28.9, 28.7])
    lim_d = np.interp(s, [-17.4, 10, 15.5, 19.4, 22.0, 22.6, 28.4], [34.5, 33.0, 32.0, 31.6, 30.9, 28.6, 28.3])
    o = ob.fbm(s * 1.0 + 50, s * 0 + 3.0, 2.2, 71) - 0.5
    fita(m, ob, t["fora"], t["dentro"], topo, ([lim_f + 1.4 * o], ["cerca", "taipa"]), ([lim_d + 0.8 * o[::-1]], ["cerca", "taipa"]),
         amp=0.07, dentes=0.10, talude=0.10, semente=11, passo_z=1.2)
    # parapeitos finos da ponta sul (nuvem: 34,0 m nas duas orlas; 081) e o pilarete a 35,5
    r = np.random.default_rng(5)
    for d0, d1, a, b, zz in ((-0.05, -0.38, 23.6, 28.1, 34.05), (0.05, 0.36, 23.4, 27.6, 34.05)):
        ss = np.linspace(a, b, 10)
        for i in range(9):
            q = []
            for x, k in ((ss[i], 0), (ss[i + 1], 0), (ss[i + 1], 1), (ss[i], 1)):
                borda = np.interp(x, [10, 28.4], [-2.70, -1.0]) if d0 < 0 else np.interp(x, [-17.4, 28.4], [-0.85, 1.85])
                q.append(tuple(sd(x, borda + (0.04 + 0.33 * k) * (1 if d0 < 0 else -1))))
            caixa(m, q, 33.0, zz + r.uniform(-0.13, 0.06), "taipa", "muro_topo")
    bloco(m, ob, [sd(22.95, -1.2), sd(23.3, -1.2), sd(23.3, -0.2), sd(22.95, -0.2)], 35.5, ([], ["taipa"]), pe=33.0, dentes=0.05, amp=0.02, semente=6)
    # pilar roto da ponta norte e penedos de muralha caída ao pé
    bloco(m, ob, PILAR_N, 34.0, ([31.4], ["cerca", "taipa"]), dentes=0.2, amp=0.05, semente=8)
    bloco(m, ob, SAPATA, lambda x, y: 29.75 - 0.25 * float((np.array([x, y]) - O_P) @ N_P - 0.5), ([], ["cerca"]), dentes=0.28, amp=0.16, semente=9)


def torre_so(m, ob):
    """Torre de canto SO: pé rosado liso até 26,4 m, grés até 29,1 m e o grande pano ocre até ao topo (36–37 m)."""
    t = D["torres"]["sudoeste"]
    bloco(m, ob, t["cantos"], _topo_grelha(t), ([26.4, 29.05], ["reboco_rosa", "cerca", "taipa"]), amp=0.05, dentes=0.12, talude=0.06, base=(26.45, 0.10), semente=21)
    # terraço de alvenaria em que assentam a torre e a ponta do pano (082), e o muro baixo que segue a rua (083)
    bloco(m, ob, PLATAFORMA, 26.45, ([], ["cerca"]), amp=0.10, dentes=0.12, talude=0.25, semente=22)
    arco_so(m, ob)
    _muro(m, ob, MURO_RUA, 0.7, 23.05, dentes=0.16, amp=0.10, semente=23)


def _muro(m, ob, linha, esp, topo, dentes, amp, semente):
    L = shapely.LineString(linha)
    k = max(int(L.length / 0.5), 2)
    p = np.array([L.interpolate(x).coords[0] for x in np.linspace(0, L.length, k + 1)])
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    if n.mean(0)[1] > 0:                            # a rua fica a sul
        n = -n
    fita(m, ob, p + n * esp / 2, p - n * esp / 2, np.full((4, k + 1), topo), ([], ["cerca"]), ([], ["cerca"]), amp=amp, dentes=dentes, semente=semente)


def oeste_1(m, ob):
    q = OESTE_1
    bloco(m, ob, q, 43.8, ([], ["cerca"]), amp=0.05, dentes=0.0, talude=0.10, base=(36.2, 0.14), semente=31, mat_topo="terraco")
    # aberturas entre merlões por face, a contar do primeiro canto (S→E, E→N, N→O, O→S)
    parapeito(m, q, 0.55, 43.8, 45.5, aberturas={0: [(0.75, 1.35), (4.05, 4.5)], 1: [(0.75, 1.2), (3.6, 4.05)], 2: [(4.05, 4.5)], 3: [(1.05, 1.65), (3.95, 4.55)]}, z_sol=44.45)
    alto = lambda x, y: 43.5 - 0.22 * float(np.linalg.norm(np.array([x, y]) - np.array([-284.0, -205.0])) > 4.0)   # noqa: E731
    bloco(m, ob, RESTO_ALTO, alto, ([], ["cerca"]), amp=0.10, dentes=0.28, semente=32)
    baixo = lambda x, y: float(np.interp(x, [-281, -278, -275.6, -274.2], [40.4, 40.2, 39.6, 38.6]))                # noqa: E731
    bloco(m, ob, RESTO_BAIXO, baixo, ([38.4], ["cerca", "taipa"]), amp=0.22, dentes=0.32, semente=33)


def outras_torres(m, ob):
    for i, nome in enumerate(("norte_2", "norte_3", "norte_4", "norte_5", "oeste_2")):
        t = D["torres"][nome]
        bloco(m, ob, t["cantos"], _topo_grelha(t), ([], ["cerca"]), amp=0.05, dentes=0.12 if nome != "oeste_2" else 0.05, talude=0.05, semente=40 + i)
    for i, (q, z) in enumerate(PONTAS_N2):
        bloco(m, ob, q, z, ([], ["cerca"]), amp=0.06, dentes=0.2, semente=50 + i)
    bloco(m, ob, BRACO_2, lambda x, y: float(np.interp((np.array([x, y]) - _c2[0]) @ _u2, [0, 11.2, 13.8], [46.4, 46.3, 44.4])), ([], ["cerca"]), dentes=0.10, semente=52)
    bloco(m, ob, SUL_1, 28.8, ([], ["cerca"]), dentes=0.0, talude=0.05, semente=53)
    parapeito(m, SUL_1, 0.5, 28.8, 30.0)


def norte_merloado(m, ob):
    """Pano da alcáçova até à torre norte_1: adarve a 55,0 m, parapeito a 55,95 e merlões a 56,95; aberturas de 0,45 m lidas na nuvem."""
    t = D["trocos"]["norte_g"]
    s, fora, dentro = np.array(t["s"]), np.array(t["fora"]), np.array(t["dentro"])
    N = (fora - dentro) / np.linalg.norm(fora - dentro, axis=1)[:, None]
    fita(m, ob, fora, dentro, np.full((4, len(s)), 55.0), ([], ["cerca"]), ([], ["cerca"]), amp=0.05, dentes=0.0, semente=61)
    vaos = [243.05, 245.3, 247.75, 250.15, 252.4, 254.85, 257.3, 259.8, 262.1, 268.75, 271.25, 273.65, 276.05, 278.5, 280.4, 282.55, 285.0, 287.35, 289.8]
    r = np.random.default_rng(62)
    p = lambda x, d: tuple(np.array([np.interp(x, s, (fora + N * d)[:, k]) for k in (0, 1)]))     # noqa: E731
    cortes = [240.7] + [b for v in vaos for b in (v - 0.23, v + 0.23)] + [290.7]
    for i in range(len(cortes) - 1):
        a, b = cortes[i], cortes[i + 1]
        n = max(int((b - a) / 1.3), 1)
        z = 56.95 + r.uniform(-0.06, 0.04) if i % 2 == 0 else 55.95
        for j in range(n if i % 2 else 1):
            caixa(m, [p(a, 0.02), p(b, 0.02), p(b, -0.72), p(a, -0.72)], 54.9, z, "cerca", "muro_topo")
    # guarita quadrada a meio do pano (nuvem: bordo a 57,0, interior a 55,9)
    q = [p(263.9, 0.62), p(267.6, 0.62), p(267.6, -1.0), p(263.9, -1.0)]
    bloco(m, ob, q, 55.9, ([], ["cerca"]), dentes=0.0, amp=0.03, semente=63)
    parapeito(m, q, 0.5, 55.9, 57.0)
    return len(vaos) + 1


def construir(Malha, cota, fbm, pai, vcor):
    ob = Obra(cota, fbm)
    info = {}
    m = Malha(MATS)
    poente(m, ob)
    m.objeto("cerca_poente", "cerca", pai, uv=2.0, vcor=vcor, recalc=False)
    m = Malha(MATS)
    torre_so(m, ob)
    m.objeto("torre_sudoeste", "cerca", pai, uv=2.0, vcor=vcor, recalc=False)
    m = Malha(MATS)
    oeste_1(m, ob)
    m.objeto("torre_oeste_1", "cerca", pai, uv=2.0, vcor=vcor, recalc=False)
    m = Malha(MATS)
    outras_torres(m, ob)
    m.objeto("torres_vila", "cerca", pai, uv=2.0, vcor=vcor, recalc=False)
    m = Malha(MATS)
    n = norte_merloado(m, ob)
    for i, nome in enumerate(CONTENCAO):
        t = D["trocos"][nome]
        fita(m, ob, t["fora"], t["dentro"], t["topo"], ([], ["cerca"]), ([], ["cerca"]), amp=0.05, dentes=0.07, semente=80 + i, passo_z=2.2)
    _muro(m, ob, MURO_JARDIM, 0.45, 23.85, dentes=0.0, amp=0.0, semente=99)
    # canteiro atrás do muro de suporte: o salto do chão (malha de 0,5 m) não cabe na espessura do muro
    L = shapely.LineString(MURO_JARDIM)
    a, b = np.array(L.offset_curve(0.15).coords), np.array(L.offset_curve(1.15).coords)
    for i in range(len(a) - 1):
        caixa(m, [tuple(a[i]), tuple(a[i + 1]), tuple(b[i + 1]), tuple(b[i])], 21.6, 23.70, "cerca", "muro_topo")
    m.objeto("cerca_vila", "cerca", pai, uv=2.0, vcor=vcor, recalc=False)
    for nome, t in D["trocos"].items():
        F = np.array(t["fora"])
        z = np.array(t["topo"])
        info[nome] = {"comprimento_m": round(float(np.linalg.norm(np.diff(F, axis=0), axis=1).sum()), 1), "topo_mediana": round(float(np.median(z)), 2)}
    torres = {k: {"topo": round(float(np.max(t["topo"])), 2)} for k, t in D["torres"].items()}
    torres.update(oeste_1={"topo": 45.5, "terraco": 43.8}, sul_1={"topo": 30.0, "terraco": 28.8})
    return info, torres, n
