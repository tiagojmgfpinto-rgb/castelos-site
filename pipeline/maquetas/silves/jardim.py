"""Jardim e esplanadas do recinto de Silves: tanques, poço, degraus de tijolo, canteiros em sebe, guarda-sóis e palmeiras, nas
posições da ortofoto DGT 2025 e da vista de cima c092 (alturas pelas fotografias 038, 064, 065). Só geometria: construir.py dá
a malha, a função da cota do chão e os materiais."""
import math

import numpy as np
import shapely

from formas import caixa, face_n, laje, triangulos, unit

# degraus: (linha de fora, linha de dentro, número de degraus)
DEGRAUS = [
    # anel curvo à volta do terreiro oval (o jardim fica por cima, a nascente)
    ([(-31.8, -27.6), (-29.0, -28.4), (-26.7, -31.0), (-25.4, -35.0), (-25.9, -41.0), (-26.6, -46.0)],
     [(-32.6, -29.0), (-29.9, -29.9), (-28.3, -32.2), (-27.4, -35.4), (-27.8, -41.0), (-28.5, -45.4)], 3),
    # escadaria em leque da ponta sul do oval
    ([(-27.6, -46.0), (-28.0, -48.4), (-29.6, -50.2), (-32.2, -50.6)], [(-31.2, -44.6), (-31.4, -45.4), (-32.0, -46.0), (-32.9, -46.2)], 6),
    # escadas da plataforma do tanque sul, a nascente e a sul
    ([(-4.1, -32.0), (-4.1, -36.0), (-4.1, -40.0)], [(-2.3, -32.0), (-2.3, -36.0), (-2.3, -40.0)], 5),
    # arco de degraus no caminho largo do jardim
    ([(-16.6, -24.4), (-16.0, -28.0), (-13.4, -32.4)], [(-18.2, -25.0), (-17.6, -28.6), (-14.9, -33.2)], 4),
    # recinto quadrado rebaixado a nascente do toldo (c092): degraus a norte e a nascente
    ([(-4.6, 15.8), (4.0, 15.8)], [(-4.6, 14.1), (4.0, 14.1)], 4), ([(4.0, 15.8), (4.0, 7.8)], [(2.3, 15.8), (2.3, 7.8)], 4)]
TANQUES = [(-6.6, -34.6, 2.6), (-6.8, -8.8, 2.8), (-6.7, 13.0, 1.7)]
POCO = (-31.6, -36.0, 3.0, 1.5)
MURETE = [(-7.5, -38.0), (-7.3, -44.0), (-10.0, -47.0), (-14.0, -49.4)]
MESAS = [(-7.7, 7.6, 1), (-4.9, 6.9, 0), (-7.6, 10.2, 1), (-17.7, 8.6, 1), (-17.8, 11.6, 0), (-17.6, 14.4, 1), (-14.2, 16.2, 1), (-11.4, 16.4, 0),
         (-8.6, 16.6, 1)]
# canteiro de quatro quadrantes em sebe, com cruz de caminhos e oval ao centro (064)
ISL_C, ISL_X, ISL_Y = (-38.0, -2.3), (-43.6, -32.4), (-6.7, 2.3)


def _oval(a, b):
    t = np.linspace(0, 2 * math.pi, 28, endpoint=False)
    return shapely.Polygon([(ISL_C[0] + a * math.cos(k), ISL_C[1] + b * math.sin(k)) for k in t])


ISL_CAIXA = shapely.box(ISL_X[0], ISL_Y[0], ISL_X[1], ISL_Y[1])
ISL_CRUZ = shapely.union_all([shapely.box(ISL_X[0] - 1, ISL_C[1] - 0.6, ISL_X[1] + 1, ISL_C[1] + 0.6),
                              shapely.box(ISL_C[0] - 0.6, ISL_Y[0] - 1, ISL_C[0] + 0.6, ISL_Y[1] + 1)]).intersection(ISL_CAIXA)
ISL_OVAL = _oval(2.1, 1.5)
ISL_QUAD = ISL_CAIXA.difference(ISL_CRUZ).difference(_oval(2.9, 2.2))
ISL_SEBES = shapely.union_all([q.difference(q.buffer(-0.75, join_style="mitre")) for q in shapely.get_parts(ISL_QUAD)])


def _reparte(linha, n):
    ln = shapely.LineString(linha)
    return np.array([ln.interpolate(k / n, normalized=True).coords[0] for k in range(n + 1)])


def fita(m, ch, linha, w, h, mat, saia=0.4):
    """Murete baixo de largura w ao longo de uma linha, a h do chão."""
    n = max(2, int(shapely.LineString(linha).length / 0.7))
    P = _reparte(linha, n)
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    N = np.stack([-T[:, 1], T[:, 0]], 1) * w / 2
    E, D = P + N, P - N
    z = np.array([max(ch(*a), ch(*b)) for a, b in zip(E, D)]) + h
    for i in range(n):
        j = i + 1
        face_n(m, [(*E[i], z[i]), (*E[j], z[j]), (*D[j], z[j]), (*D[i], z[i])], (0, 0, 1), mat)
        for S, sg in ((E, 1), (D, -1)):
            face_n(m, [(*S[i], z[i] - h - saia), (*S[j], z[j] - h - saia), (*S[j], z[j]), (*S[i], z[i])], (*(N[i] * sg), 0), mat)
    for i, sg in ((0, -1), (n, 1)):
        face_n(m, [(*E[i], z[i] - h - saia), (*D[i], z[i] - h - saia), (*D[i], z[i]), (*E[i], z[i])], (*(T[i] * sg), 0), mat)


def degraus(m, ch, fora, dentro, n, mat):
    """Degraus entre a linha de fora (em cima) e a de dentro (em baixo), pousados no chão."""
    k = max(2, int(shapely.LineString(fora).length / 0.8))
    A, B = _reparte(fora, k), _reparte(dentro, k)
    za, zb = np.array([ch(*p) for p in A]), np.array([ch(*p) for p in B])
    for v in (za, zb):
        v[:] = np.convolve(np.pad(v, 2, mode="edge"), np.ones(5) / 5, "valid")
    za = np.maximum(za, zb + 0.09 * n)
    L = [A + (B - A) * q / n for q in range(n + 1)]
    Z = [za + (zb - za) * q / n + 0.06 for q in range(n + 1)]
    pe = np.minimum(za, zb) - 0.5
    for q in range(n):
        for i in range(k):
            j = i + 1
            c = (B[i] - A[i], B[j] - A[j])
            f = np.append(unit(c[0] + c[1]), 0)
            face_n(m, [(*L[q][i], Z[q][i]), (*L[q][j], Z[q][j]), (*L[q + 1][j], Z[q][j]), (*L[q + 1][i], Z[q][i])], (0, 0, 1), mat)
            z1 = Z[q + 1] if q < n - 1 else pe
            face_n(m, [(*L[q + 1][i], z1[i]), (*L[q + 1][j], z1[j]), (*L[q + 1][j], Z[q][j]), (*L[q + 1][i], Z[q][i])], f, mat)
            if q == 0:
                face_n(m, [(*A[i], pe[i]), (*A[j], pe[j]), (*A[j], Z[0][j]), (*A[i], Z[0][i])], -f, mat)
        for i, sg in ((0, -1), (k, 1)):
            t = unit(A[min(i + 1, k)] - A[max(i - 1, 0)]) * sg
            face_n(m, [(*L[q][i], pe[i]), (*L[q + 1][i], pe[i]), (*L[q + 1][i], Z[q][i]), (*L[q][i], Z[q][i])], (*t, 0), mat)
    return float(np.median(za - zb))


def _disco(m, c, r, z0, z1, mat, k=14):
    laje(m, shapely.Point(*c).buffer(r, k // 4 + 1), z0, z1, mat)


def tanque(m, ch, x, y, lado):
    """Tanque quadrado de tijolo com água e taça branca ao centro (c092)."""
    a = lado / 2
    z = float(np.median([ch(x + i * a, y + j * a) for i in (-1, 0, 1) for j in (-1, 0, 1)]))
    q = shapely.box(x - a, y - a, x + a, y + a)
    d = q.buffer(-0.32, join_style="mitre")
    laje(m, q.difference(d), z - 0.6, z + 0.42, "tijolo_obra")
    for t in triangulos(d):
        face_n(m, [(*p, z + 0.26) for p in t], (0, 0, 1), "agua_fonte")
    _disco(m, (x, y), 0.14, z - 0.2, z + 0.62, "pedestal", 8)
    _disco(m, (x, y), 0.46, z + 0.62, z + 0.74, "pedestal", 16)


def poco(m, ch):
    x, y, a, b = POCO
    z = float(np.median([ch(x + i, y + j) for i in (-1.5, 0, 1.5) for j in (-1, 0, 1)]))
    r = math.radians(25)
    e, n = np.array([math.cos(r), math.sin(r)]), np.array([-math.sin(r), math.cos(r)])
    q = shapely.Polygon([np.array([x, y]) + e * i * a / 2 + n * j * b / 2 for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    d = q.buffer(-0.32, join_style="mitre")
    laje(m, q.difference(d), z - 0.6, z + 0.35, "muro", "muro_topo")
    for t in triangulos(d):
        face_n(m, [(*p, z + 0.03) for p in t], (0, 0, 1), "sombra")


def mesa(m, ch, x, y, sol):
    z = ch(x, y)
    _disco(m, (x, y), 0.42, z + 0.70, z + 0.74, "aco", 12)
    m.barra((x, y, z - 0.1), (x, y, z + (2.55 if sol else 0.70)), 0.03, "aco", k=6)
    for a in (0.6, 0.6 + math.pi):                                    # duas cadeiras
        c = np.array([x + 0.72 * math.cos(a), y + 0.72 * math.sin(a)])
        caixa(m, [c + d for d in ((-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2))], z - 0.05, z + 0.45, "cha_madeira")
    if sol:
        k = 8
        an = [(x + 1.35 * math.cos(2 * math.pi * i / k), y + 1.35 * math.sin(2 * math.pi * i / k), z + 2.15) for i in range(k)]
        for i in range(k):
            j = (i + 1) % k
            nn = (an[i][0] + an[j][0] - 2 * x, an[i][1] + an[j][1] - 2 * y, 2.0)
            face_n(m, [an[i], an[j], (x, y, z + 2.62)], nn, "toldo")
            face_n(m, [an[i], an[j], (x, y, z + 2.60)], tuple(-v for v in nn), "toldo")


def pecas(m, ch):
    """Junta tudo à malha m; devolve medidas."""
    med = dict(degraus=[round(degraus(m, ch, a, b, n, "tijolo_obra"), 2) for a, b, n in DEGRAUS])
    for t in TANQUES:
        tanque(m, ch, *t)
    poco(m, ch)
    fita(m, ch, MURETE, 0.42, 0.45, "tijolo_obra")
    for g in shapely.get_parts(ISL_SEBES):
        zs = [ch(*p) for p in np.array(g.exterior.coords)]
        laje(m, g, min(zs) - 0.25, float(np.median(zs)) + 0.85, "sebe")
    for x, y, s in MESAS:
        mesa(m, ch, x, y, s)
    med.update(tanques=len(TANQUES), mesas=len(MESAS))
    return med


def palmeira(V, Fc, C, x, y, z, h, R, rng):
    """Palmeira: tronco com cicatrizes e coroa de folhas arqueadas, cada uma com a nervura em V."""
    b = len(V)
    k, an = 8, 7
    for i in range(an):
        t = i / (an - 1)
        r = 0.26 * (1 - 0.35 * t) * (1.10 if i % 2 else 1.0)
        for j in range(k):
            a = 2 * math.pi * j / k
            V.append((x + r * math.cos(a), y + r * math.sin(a), z - 0.3 + (h - 0.2) * t))
            C.append(tuple(np.array((0.36, 0.29, 0.21)) * (0.75 if i % 2 else 1.0)))
    for i in range(an - 1):
        for j in range(k):
            jj = (j + 1) % k
            Fc.append([b + i * k + j, b + i * k + jj, b + (i + 1) * k + jj, b + (i + 1) * k + j])
    topo = np.array([x, y, z + h - 0.5])
    nf = 22
    for f in range(nf):
        a = 2 * math.pi * f / nf + rng.normal(0, 0.1)
        inc = (0.95, 0.45, 0.05)[f % 3] + rng.normal(0, 0.06)
        d, p = np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0])
        L = R * rng.uniform(0.9, 1.1)
        b = len(V)
        ns = 5
        cor = np.array((0.20, 0.31, 0.13)) * rng.uniform(0.85, 1.2)
        for i in range(ns + 1):
            t = i / ns
            c = topo + d * L * t * (0.75 + 0.25 * math.cos(inc)) + np.array([0, 0, L * (t * math.sin(inc) - 0.75 * t * t)])
            w = 0.42 * math.sin(math.pi * min(1, 0.12 + 0.86 * t)) * R / 2.6
            V.extend([tuple(c + p * w + (0, 0, -0.45 * w)), tuple(c + (0, 0, 0.02)), tuple(c - p * w + (0, 0, -0.45 * w))])
            C.extend([tuple(cor * 0.85), tuple(cor * 1.1), tuple(cor * 0.85)])
        for i in range(ns):
            q = b + 3 * i
            Fc.extend([[q, q + 1, q + 4, q + 3], [q + 1, q + 2, q + 5, q + 4]])


# árvores do jardim (x, y, raio da copa), pela ortofoto de 2025; palmeiras (038, 065) e ciprestes (065)
FOLHOSAS = [(-14, -6, 4.5), (-9, -8, 3.0), (-28, -11, 3.5), (-22, -11.5, 3), (-12, -14, 4), (-10, -19, 2.5), (-28, 1.5, 2.2), (-21, 1.5, 2.5), (-44, -17, 3.0),
            (-38, -17, 3.5), (-33, -18, 2.5), (-38, -27, 3.2), (-23, -30, 2), (-12, -26, 3), (-11, -30, 2.6), (-23, -42, 2.6), (-20, -45.5, 3.4),
            (-14.5, -47, 2.6), (2, -12.5, 2.0), (2.5, -37, 2.0), (9, -1, 3), (10, 5, 4)]
PALMEIRAS = [(3, -18, 7.5), (0, -21, 8.5), (4, -27, 7.0), (6, -23, 9.0), (-3.5, 17.2, 8.0), (5.2, 9.0, 7.5), (-0.5, 19.4, 7.0), (1.6, 17.6, 9.0)]
CIPRESTES = [(-45.0, 2.0, 7.5), (-44.6, 5.6, 6.5), (-31.6, 2.0, 8.0), (-30.6, -6.0, 6.0)]
# arbustos dos canteiros (baixos: vão no grupo do interior)
ARBUSTOS = [(-41.0, -11.4), (-37.3, -11.4), (-30.2, -2.2), (-24.5, -22.4), (-22.0, -22.7), (-20.8, -23.0), (-19.0, -10.0), (-17.0, -9.0), (-24.5, -8.8),
            (-31.0, -10.6), (-24.0, -16.6), (-27.4, -17.0), (-23.6, -34.6), (-21.8, -33.4), (-23.0, -37.0), (-24.4, -44.4), (-17.6, -43.6),
            (-10.6, -36.6), (-11.8, -35.4), (-9.6, -28.2), (-12.6, -29.4), (-10.4, -26.6), (-36.0, -22.6), (-40.0, -19.6), (-41.6, -30.0), (-40.4, -34.0),
            (-40.6, -38.4), (-39.6, -43.0), (-10.4, -11.4), (-11.0, -22.4), (-9.0, -15.8), (-22.6, -0.6), (-26.0, -0.8), (-28.6, -2.8)]
