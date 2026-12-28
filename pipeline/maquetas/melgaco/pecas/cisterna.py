"""Cisterna do pátio: caixa de muros de silharia cheia de terra, com um dorso comprido de lajes em fiadas e o postigo
de grade; e os alicerces rasos do pátio. Medidas em dados/fotogrametria.json (c_cisterna); fotografias 33, 36, 38 e 40."""
import numpy as np
import shapely

from .comum import MED, Malha, unit
from .macicos import lado, superficie
from .pedra import MATERIAIS, MEDIA, METROS, Tons
from .soltas import laje, tufo

C = MED["c_cisterna"]
COR = (0.80, 0.755, 0.70)


def _bilinear(P, u, v):
    """P: SO, SE, NE, NO (u para nascente, v para norte)."""
    a, b, c, d = (np.asarray(p, float) for p in P)
    return (a * (1 - u) + b * u) * (1 - v) + (d * (1 - u) + c * u) * v


def cisterna(cota, MATS, pai):
    m = Malha(MATERIAIS)
    r = np.random.default_rng(1263)
    T = Tons(COR, desvio=0.07, mancha=0.16, semente=91, liquen=0.55, velho=0.35)
    k, e, zt = C["cantos"], C["espessura_muro"], C["topo_muros"]
    P = {n: np.array(k[n], float) for n in k}
    # lado (de a para b, com o pátio à direita), cotas do chão nas pontas e perfil do topo
    perfis = {
        # a N falta pedra a meio; a E o topo desce uma fiada ao meio (33); a S e a O os muros ficam quase rentes
        "E": ("SE", "NE", lambda f: zt - (0.27 if 0.40 < f < 0.66 else 0.0)),
        "N": ("NE", "NO", lambda f: zt - (0.42 if 0.42 < f < 0.58 else 0.0)),
        "O": ("NO", "SO", lambda f: zt),
        "S": ("SO", "SE", lambda f: zt),
    }
    for i, (nome, (a, b, topo)) in enumerate(perfis.items()):
        L = float(np.linalg.norm(P[b] - P[a]))
        n = unit(np.array([(P[b] - P[a])[1], -(P[b] - P[a])[0]]))

        def base(s, a=a, b=b, L=L, n=n):
            p = P[a] + (P[b] - P[a]) * s / L + n * 0.2
            return float(cota(*p)) - 0.10
        q = lado(m, r, T, P[a], P[b], base, lambda s, L=L, topo=topo: topo(s / L) - 0.01, fiada=(0.34, 0.42), comp=(0.6, 1.25), sem=40 + i, ancoras=(zt - 0.36, zt - 0.72))
        # a espessura do muro vista de cima
        s = 0.0
        while s < L - 1e-6:
            c = r.uniform(0.55, 1.2)
            s1 = L if L - s - c < 0.4 else s + c
            z = topo((s + s1) / 2 / L) + r.uniform(-0.015, 0.01)
            i0, i1 = max(s, 0.0) + (e if s == 0 else 0) * 0, s1
            X = q.pos(np.array([i0 + 0.006, i1 - 0.006, min(i1, L - e * (s1 == L)) - 0.006, max(i0, e * (s == 0)) + 0.006]), np.full(4, z), np.array([-0.012, -0.012, -e, -e]))
            kk, mt = T.pedra(r, X[0])
            m.juntar(X, (0, 0, 1), X[:, :2] / METROS, T.cor(X, kk), [(0, 1, 2, 3)], mt)
            X2 = np.vstack([X[[2, 3]], X[[3, 2]] - [0, 0, 0.45]])
            m.juntar(X2, np.array([*(-n), 0]), np.array([[0, 0], [1, 0], [1, 0.4], [0, 0.4]]) / METROS, T.cor(X2, kk) * 0.85, [(0, 1, 2, 3)], mt)
            if z < zt - 0.1:                              # a terra à vista na falta da pedra
                X3 = np.vstack([X[[3, 2]], X[[2, 3]]])
                X3[:2, 2], X3[2:, 2] = z - 0.02, zt - 0.05
                m.juntar(X3, np.array([*n, 0.3]), X3[:, [0, 2]] / METROS, np.array([0.55, 0.49, 0.38]) / MEDIA, [(0, 1, 2, 3)], "terra_topo")
            s = s1
    # terra por dentro, com alguma erva, e mais baixa junto às faltas
    dentro = shapely.Polygon([P[n] for n in ("SO", "SE", "NE", "NO")]).buffer(-e + 0.02, join_style=2)
    D = [np.array(c, float) for c in C["dorso"]["cantos"]]          # NO, NE, SE, SO
    DD = [D[3], D[2], D[1], D[0]]
    dorso = shapely.Polygon(DD)
    zb, ze = C["dorso"]["cota_borda"], C["dorso"]["cota_eixo"]
    terra = np.array([0.60, 0.545, 0.40])
    superficie(m, dentro, lambda x, y: C["terra_dentro"] - 0.07 + 0.05 * (dorso.distance(shapely.Point(x, y)) < 0.3), terra, semente=5)
    # dorso: dez fiadas de lajes compridas ao longo do eixo, mais altas ao meio, com as testas à vista a sul
    nf = 10
    CP = np.array([0.72, 0.69, 0.645]) / MEDIA
    vao = C["postigo"]
    cx, cy = vao["centro"]
    for i in range(nf):
        u = (i + 0.5) / nf
        arco = 1 - abs(2 * u - 1) ** 2.2
        z = zb + (ze - zb) * arco
        v = r.uniform(-0.03, 0.02)
        while v < 0.985:
            cm = r.uniform(0.55, 1.25) / 5.0
            v1 = 1.0 if 1 - v - cm < 0.07 else v + cm
            p0, p1 = _bilinear(DD, u, max(v, 0)), _bilinear(DD, u, v1)
            c = (p0 + p1) / 2
            a = float(np.linalg.norm(p1 - p0)) / 2
            v = v1
            if abs(c[0] - cx) < 0.42 and abs(c[1] - cy) < a + 0.20:       # deixa livre o postigo
                corta = [(p0, np.array([p0[0], cy - 0.24])), (np.array([p1[0], cy + 0.24]), p1)]
            else:
                corta = [(p0, p1)]
            for g0, g1 in corta:
                a = (g1[1] - g0[1]) / 2
                if a < 0.10:
                    continue
                cc = (g0 + g1) / 2
                laje(m, r, [*cc, z - 0.12], p1 - p0, a * 0.985, 0.143 * r.uniform(0.94, 1.06), 0.12 + r.uniform(-0.025, 0.03), CP * r.uniform(0.84, 1.10) * np.array([1, r.uniform(0.97, 1.0), r.uniform(0.92, 1.0)]),
                     quadrada=1.0, baixo=0.30, mat=("granito_liquen", "granito_velho", "granito")[r.choice(3, p=[0.5, 0.3, 0.2])])
    # postigo: aro de pedra e grade castanha quase quadrada
    w, h, z = vao["largura_x"] / 2, vao["comprimento_y"] / 2, vao["cota"]
    t = unit(_bilinear(DD, 0.6, 1) - _bilinear(DD, 0.6, 0))
    l_ = np.array([t[1], -t[0]])
    Q = lambda a, b, zz: np.array([*(np.array([cx, cy]) + l_ * a + t * b), zz])   # noqa: E731
    m.juntar([Q(-w, -h, z - 0.10), Q(w, -h, z - 0.10), Q(w, h, z - 0.10), Q(-w, h, z - 0.10)], (0, 0, 1), (0, 0), (0.05, 0.04, 0.035), [(0, 1, 2, 3)], "junta")
    fer = (0.30, 0.17, 0.11)
    barras = [(-w, -w + 0.05, -h, h), (w - 0.05, w, -h, h), (-w, w, -h, -h + 0.05), (-w, w, h - 0.05, h)]
    barras += [(x - 0.011, x + 0.011, -h, h) for x in np.linspace(-w, w, 9)[1:-1]]
    for x0, x1, y0, y1 in barras:
        zz = z + 0.01
        m.juntar([Q(x0, y0, zz), Q(x1, y0, zz), Q(x1, y1, zz), Q(x0, y1, zz)], (0, 0, 1), (0, 0), fer, [(0, 1, 2, 3)], "junta")
        for (ax, ay), (bx, by), n in (((x0, y0), (x1, y0), -t), ((x1, y0), (x1, y1), l_), ((x1, y1), (x0, y1), t), ((x0, y1), (x0, y0), -l_)):
            m.juntar([Q(ax, ay, zz - 0.03), Q(bx, by, zz - 0.03), Q(bx, by, zz), Q(ax, ay, zz)], (*n, 0), (0, 0), np.array(fer) * 0.7, [(0, 1, 2, 3)], "junta")
    for _ in range(90):
        x, y = r.uniform(*dentro.bounds[::2]), r.uniform(*dentro.bounds[1::2])
        if dentro.contains(shapely.Point(x, y)):
            em = dorso.contains(shapely.Point(x, y))
            tufo(m, r, [x, y, (zb if em else C["terra_dentro"]) - 0.06], r.uniform(0.08, 0.22), seca=0.55)
    _alicerces(m, r, T, cota)
    m.objeto("cisterna", MATS, "cisterna", pai)


# alicerces rasos de silhares no pátio (36: um retângulo rente ao chão a NNO da torre e um troço reto a poente da
# cisterna; 31). Posições tiradas da 36, a c. 0,5 m
ALICERCES = [[(-10.4, 9.0), (-7.0, 9.3), (-7.2, 11.6), (-10.6, 11.3), (-10.4, 9.0)], [(-14.2, 14.6), (-11.9, 16.9)]]


def _alicerces(m, r, T, cota):
    for linha in ALICERCES:
        for a, b in zip(linha[:-1], linha[1:]):
            a, b = np.asarray(a, float), np.asarray(b, float)
            L = float(np.linalg.norm(b - a))
            t = (b - a) / L
            s = 0.0
            while s < L - 0.2:
                c = min(r.uniform(0.45, 1.0), L - s)
                x = a + t * (s + c / 2)
                s += c + 0.015
                if r.random() < 0.18:
                    continue
                laje(m, r, [*x, float(cota(*x))], t, c * 0.5, r.uniform(0.19, 0.25), r.uniform(0.07, 0.20), np.array(COR) / MEDIA * r.uniform(0.80, 1.02), quadrada=1.0, baixo=0.30)
