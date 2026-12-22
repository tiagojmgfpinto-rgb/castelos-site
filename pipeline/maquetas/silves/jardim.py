"""Jardim e esplanadas do recinto de Silves: tanques, poço, degraus de tijolo, canteiros em sebe, guarda-sóis e palmeiras, nas
posições da ortofoto DGT 2025 e da vista de cima c092 (alturas pelas fotografias 038, 064, 065). Só geometria: construir.py dá
a malha, a função da cota do chão e os materiais."""
import math

import numpy as np
import shapely

from formas import caixa, face_n, laje, triangulos, unit

# degraus: (linha de fora, linha de dentro, número de degraus)
DEGRAUS = [
    # recinto quadrado rebaixado a nascente do toldo (c092): degraus a norte e a nascente
    ([(-4.6, 15.8), (4.0, 15.8)], [(-4.6, 14.1), (4.0, 14.1)], 4), ([(4.0, 15.8), (4.0, 7.8)], [(2.3, 15.8), (2.3, 7.8)], 4)]
TANQUES = [(-6.8, -8.8, 2.8), (-6.7, 13.0, 1.7)]
POCO = (-31.5, -34.5, 3.1, 1.8)

# --- jardim sul (volta 2): o anel curvo de tijolo entre o terreiro oval e o tanque quadrado. Traçado sobre a ortofoto de 2025, a c092 e a 038
# (as duas retificadas para a planta) e conferido na HlbA-e-MT8I; cotas do LiDAR de 25 cm: caminho de cima 53,37 m, anel e plataforma do
# tanque 52,76 m, terreiro oval 52,55 m, fonte 52,2–52,3 m
Z_ALTO, Z_ANEL = 53.38, 52.78
FONTE, R_FONTE = (-14.1, -42.4), 3.55
OVAL_BORDO = [(-36.2, -27.0), (-35.4, -28.1), (-33.0, -28.5), (-30.6, -28.8), (-28.9, -29.7), (-27.7, -31.2), (-27.1, -33.0), (-26.95, -36.0), (-27.1, -39.0),
              (-27.7, -41.4), (-28.9, -43.6), (-30.4, -45.6), (-31.7, -47.6), (-32.4, -49.9)]
# canteiro central, em amêndoa: o anel dá-lhe a volta
_CANT = [(-30.2, -27.3), (-28.2, -28.3), (-26.6, -29.9), (-25.5, -31.9), (-25.05, -34.2), (-25.0, -37.2), (-21.0, -38.3), (-17.3, -39.2), (-16.5, -37.8),
         (-16.5, -36.0), (-17.3, -33.9), (-18.4, -31.7), (-19.9, -29.8), (-21.8, -28.2), (-24.3, -27.2), (-27.0, -26.8), (-29.2, -26.8)]
# os três degraus concêntricos: linha de cima e linha de baixo (a ponta reta desce para sul e volta a norte, ao lado do tanque)
_CIMA = [(-25.9, -24.2), (-23.6, -24.6), (-21.2, -25.5), (-19.0, -26.9), (-17.3, -28.6), (-16.1, -30.6), (-15.3, -33.1), (-10.3, -33.1), (-10.3, -31.0)]
_BAIXO = [(-26.1, -25.4), (-24.0, -25.8), (-21.9, -26.6), (-19.9, -27.9), (-18.3, -29.4), (-17.1, -31.2), (-16.2, -34.5), (-8.9, -34.5), (-8.9, -31.0)]


def _curva(pts, reta=()):
    """Linha suave pelos pontos (Catmull-Rom centrípeta por troço); os troços cujo índice está em `reta` ficam direitos."""
    P = np.array(pts, float)
    out = [P[0]]
    for i in range(len(P) - 1):
        a, b = P[i], P[i + 1]
        if i in reta:
            out.append(b)
            continue
        m0 = (b - P[i - 1]) / 2 if i > 0 and i - 1 not in reta else (b - a)
        m1 = (P[i + 2] - a) / 2 if i + 2 < len(P) and i + 1 not in reta else (b - a)
        for t in (0.25, 0.5, 0.75, 1.0):
            out.append((2 * t ** 3 - 3 * t ** 2 + 1) * a + (t ** 3 - 2 * t ** 2 + t) * m0 + (3 * t ** 2 - 2 * t ** 3) * b + (t ** 3 - t ** 2) * m1)
    return np.array(out)


OVAL_LINHA = _curva(OVAL_BORDO)
CIMA, BAIXO = _curva(_CIMA, (6, 7)), _curva(_BAIXO, (6, 7))
CANTEIRO = shapely.Polygon(_curva(_CANT + _CANT[:1], (5, 6))).buffer(0)
_fonte = shapely.Point(*FONTE)
PLAT = shapely.box(-8.9, -37.4, -3.7, -31.2)                     # plataforma do tanque quadrado
AGUA = shapely.box(-8.15, -35.7, -5.05, -32.6)
FAIXA_DEGRAUS = shapely.Polygon(np.vstack([CIMA, BAIXO[::-1]])).buffer(0)
# leito de gravilha entre a fonte e o murete de nascente (038)
GRAVILHA = shapely.Polygon([(-13.4, -35.6), (-12.3, -35.6), (-8.9, -35.6), (-8.9, -37.4), (-7.7, -37.4), (-7.6, -43.4), (-8.1, -45.3), (-9.6, -46.7), (-13.0, -47.5),
                            (-17.4, -47.7), (-17.4, -44.0), (-13.2, -39.0)]).difference(_fonte.buffer(R_FONTE))
# anel e largo do lado do oval, à cota de baixo: tudo o que fica entre o oval, os degraus e a fonte, menos o canteiro
ANEL = shapely.Polygon(np.vstack([OVAL_LINHA, [(-29.9, -49.4), (-29.6, -46.6), (-28.4, -45.4), (-27.1, -43.6), (-26.2, -41.2), (-24.9, -39.4), (-20.5, -40.6),
                                                (-17.6, -41.6), (-15.0, -41.8), (-13.4, -39.4), (-13.4, -35.6), (-8.9, -35.6)], BAIXO[::-1], [(-36.2, -25.6)]]))
ANEL = ANEL.buffer(0).difference(CANTEIRO).difference(_fonte.buffer(R_FONTE - 0.05)).difference(FAIXA_DEGRAUS.buffer(0.01))
# canteiro a nascente do caminho curvo (sebes e arbustos), à cota de cima
CANT_E = shapely.Polygon(np.vstack([_curva([(-17.3, -23.3), (-17.2, -24.8), (-16.4, -26.4), (-15.2, -28.4), (-14.0, -31.0)]), [(-10.9, -31.0), (-10.9, -29.8), (-8.4, -28.6),
                                                                                                                  (-8.4, -23.3)]]))
LEQUE_L = ([(-29.3, -46.4), (-28.2, -45.3), (-26.9, -44.5), (-25.2, -44.0)], [(-28.3, -49.3), (-26.7, -48.1), (-25.3, -46.9), (-24.4, -45.6)])
# canteiro da árvore grande, a sul do anel, e o murete de tijolo que o segura do lado do átrio
CANT_S = shapely.Polygon([(-24.9, -39.6), (-20.5, -40.8), (-17.8, -41.7), (-17.5, -44.0), (-17.5, -47.7), (-20.0, -48.5), (-22.3, -47.6), (-24.3, -46.3), (-24.6, -45.0),
                          (-25.6, -43.8), (-26.9, -43.4), (-26.0, -41.2)]).difference(shapely.Polygon(LEQUE_L[0] + LEQUE_L[1][::-1]).buffer(0.1))
# degraus do extremo sul do anel para o átrio (LiDAR: de 52,7 a 51,7 m)
LEQUE = (*LEQUE_L, 52.72, 51.72, 6)
# muretes: linha com a cota do topo e largura
MURETES = [([(-25.3, -44.1, 52.95), (-24.45, -45.7, 52.95), (-23.4, -47.1, 52.95), (-21.6, -48.1, 52.95), (-19.8, -48.5, 52.95), (-17.5, -47.9, 52.95)], 0.50),
           ([(-17.5, -47.8, 51.95), (-13.0, -47.5, 51.95), (-10.6, -47.0, 51.95), (-9.0, -46.2, 51.95), (-8.0, -45.0, 51.95), (-7.6, -43.4, 51.95)], 0.50),
           ([(-7.6, -43.4, 52.30), (-7.6, -40.6, 52.30)], 0.50), ([(-7.6, -40.6, 52.65), (-7.6, -37.45, 52.65)], 0.50),
           ([(-28.5, -49.4, 53.05), (-29.45, -46.5, 53.05)], 0.40)]


def niveis():
    """Cotas do terreno do jardim sul: [(polígono, cota ou função(X, Y))], a aplicar por ordem. Debaixo das lajes de tijolo o terreno fica
    mais baixo (as lajes trazem o seu bordo), para os desníveis serem arestas vivas e não rampas da grelha."""
    alto = shapely.union_all([shapely.Polygon(np.vstack([CIMA, [(-5.2, -31.0), (-5.2, -21.0), (-26.0, -21.0)]])), CANT_E]).buffer(0)
    return [(alto, Z_ALTO - 0.02), (shapely.union_all([ANEL, FAIXA_DEGRAUS, CANTEIRO]).buffer(0.1), 52.50), (shapely.box(-9.2, -41.4, -2.0, -30.9), 51.60),
            (CANTEIRO.buffer(-0.45), 52.74), (CANT_S.buffer(-0.12), 52.74),
            (shapely.Polygon(LEQUE[0] + LEQUE[1][::-1]).buffer(0.35), 51.40), (GRAVILHA.buffer(-0.15), lambda X, Y: np.clip(52.30 + (Y + 36.0) * 0.068, 51.5, 52.4)),
            (_fonte.buffer(R_FONTE + 0.05), 51.50)]


def _degraus_nivel(m, cima, baixo, z0, z1, n, mat, pe=0.9, patamar=0.0):
    """Degraus entre duas linhas com o mesmo número de pontos, de z0 (em cima) a z1 (em baixo), com n espelhos iguais; patamar: largura da
    laje de chegada para trás da linha de cima."""
    A, B = np.asarray(cima, float), np.asarray(baixo, float)
    h = (z0 - z1) / n
    k = len(A) - 1
    L = [A + (B - A) * q / (n - 1) for q in range(n)] if n > 1 else [A]
    T = np.gradient(A, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    N = np.stack([-T[:, 1], T[:, 0]], 1)
    if float(np.sum(N * (A - B))) < 0:
        N = -N
    if patamar:
        # nos cantos vivos a laje segue a esquadria
        ln = shapely.LineString(A)
        lado = ln.buffer(patamar, single_sided=True, join_style="mitre") if float(np.sum(N[k // 3] * np.array([-T[k // 3][1], T[k // 3][0]]))) > 0 else ln.buffer(-patamar, single_sided=True, join_style="mitre")
        laje(m, lado, z0 - pe, z0, mat)
    zb = z1 - pe
    for q in range(n):
        zt, zs = z0 - h * q, z0 - h * (q + 1)
        for i in range(k):
            j = i + 1
            f = np.append(unit(B[i] + B[j] - A[i] - A[j]), 0)
            face_n(m, [(*L[q][i], zs if q < n - 1 else zb), (*L[q][j], zs if q < n - 1 else zb), (*L[q][j], zt), (*L[q][i], zt)], f, mat)
            if q < n - 1:
                face_n(m, [(*L[q][i], zs), (*L[q][j], zs), (*L[q + 1][j], zs), (*L[q + 1][i], zs)], (0, 0, 1), mat)
    for i, sg in ((0, -1), (k, 1)):                                   # topos
        for q in range(n - 1):
            a, b = L[q][i], L[q + 1][i]
            face_n(m, [(*a, zb), (*b, zb), (*b, z0 - h * (q + 1)), (*a, z0 - h * (q + 1))], (*(T[i] * sg), 0), mat)


def murete(m, pts, w, mat, pe):
    """Murete de tijolo ao longo de pts = [(x, y, topo)], de largura w, até à cota pe."""
    ln = shapely.LineString([p[:2] for p in pts])
    laje(m, ln.buffer(w / 2, cap_style="flat", join_style="round"), pe, pts[0][2], mat)


def caleira(m, linha, w, z, mat):
    """Caleira de seixo claro no pavimento (038): fita rasa de largura w, 2 cm acima do tijolo."""
    laje(m, shapely.LineString(linha).buffer(w / 2, cap_style="flat"), z - 0.06, z + 0.02, mat)


def jardim_sul(m, ch):
    """Anel curvo de tijolo com os três degraus concêntricos, plataforma do tanque com degraus a nascente e a sul, fonte e muretes."""
    t = "tijolo_obra"
    laje(m, ANEL.difference(PLAT), 51.9, Z_ANEL, t)
    _degraus_nivel(m, CIMA, BAIXO, Z_ALTO + 0.02, Z_ANEL, 3, t, patamar=0.8)
    laje(m, shapely.box(-8.9, -31.3, -5.2, -30.3), 52.0, Z_ALTO + 0.02, t)             # chegada do caminho de norte, por cima do tanque
    # plataforma e degraus que lhe dão a volta (4 espelhos de 0,17 m a nascente e a sul), e os dois patamares largos do lado da esplanada
    laje(m, PLAT.difference(AGUA), 51.3, Z_ANEL, t)
    antes = PLAT
    for k in (1, 2, 3):
        q = shapely.box(-7.4, -37.4 - 0.38 * k, -3.7 + 0.38 * k, -31.2)
        laje(m, q.difference(antes), 51.0, Z_ANEL - 0.17 * k, t)
        antes = shapely.union_all([antes, q])
    for q, z in ((shapely.box(-7.4, -40.0, -2.4, -37.0), 52.09), (shapely.box(-7.4, -41.3, -2.9, -37.0), 51.86)):
        laje(m, q.difference(antes), 50.9, z, t)
        antes = shapely.union_all([antes, q])
    for tr in triangulos(AGUA.buffer(0.02)):
        face_n(m, [(*p, Z_ANEL - 0.16) for p in tr], (0, 0, 1), "agua_fonte")
    x, y = AGUA.centroid.x, AGUA.centroid.y
    _disco(m, (x, y), 0.16, 51.6, Z_ANEL + 0.05, "pedestal", 8)
    _disco(m, (x, y), 0.50, Z_ANEL + 0.05, Z_ANEL + 0.17, "pedestal", 16)
    # fonte redonda: bordo largo de tijolo, um degrau por dentro e a água no fundo (038, c092)
    p = _fonte
    laje(m, p.buffer(R_FONTE, 20).difference(p.buffer(R_FONTE - 0.45, 20)), 51.2, 52.34, t)
    laje(m, p.buffer(R_FONTE - 0.45, 20).difference(p.buffer(2.35, 20)), 51.2, 52.17, t)
    for tr in triangulos(p.buffer(2.37, 20)):
        face_n(m, [(*v, 52.02) for v in tr], (0, 0, 1), "agua_fonte")
    a, b, z0, z1, n = LEQUE
    _degraus_nivel(m, _curva(a), _curva(b), z0, z1, n, t)
    ln, lq = shapely.LineString(_curva(a)), shapely.Polygon(a + b[::-1])
    laje(m, ln.buffer(0.55).difference(shapely.Polygon(_curva(a) + _curva(b)[::-1]).buffer(0.01)).difference(lq), 51.2, Z_ANEL + 0.006, t)   # chegada de cima
    laje(m, shapely.Polygon([(-29.9, -49.4), (-29.6, -46.3), (-29.3, -46.4), (-28.3, -49.4)]), 51.0, Z_ANEL + 0.003, t)
    for pts, w in MURETES:
        murete(m, pts, w, t, min(ch(*q[:2]) for q in pts) - 0.8)
    # caleiras de seixo: ao longo do bordo do oval e por fora do último degrau, até à fonte
    of = shapely.LineString(OVAL_LINHA[4:41]).parallel_offset(0.75, "left")
    caleira(m, of.coords, 0.20, Z_ANEL, "seixo")
    caleira(m, _curva([(-26.0, -25.75), (-24.0, -26.15), (-22.05, -26.95), (-20.15, -28.25), (-18.6, -29.75), (-17.45, -31.5), (-16.6, -33.9), (-15.7, -35.7), (-14.95, -37.2), (-14.7, -38.75)]),
            0.20, Z_ANEL, "seixo")
    caleira(m, [(-15.95, -34.85), (-8.95, -34.85)], 0.20, Z_ANEL + 0.004, "seixo")
    # passeio de tijolo entre a fonte e o canteiro da árvore
    laje(m, _fonte.buffer(R_FONTE + 0.6, 20).difference(_fonte.buffer(R_FONTE, 20)).intersection(CANT_S.buffer(0.15)).difference(ANEL), 51.4, Z_ANEL - 0.01, t)
    return dict(anel_largura=[round(float(shapely.LineString(OVAL_LINHA[16:33]).distance(CANTEIRO)), 2), round(float(shapely.LineString(BAIXO[8:22]).distance(CANTEIRO)), 2)],
                espelhos=3, espelho_m=round((Z_ALTO + 0.02 - Z_ANEL) / 3, 2), plataforma=[5.2, 6.2], degraus_plataforma=4, fonte=[*FONTE, R_FONTE])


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
    r = 0.0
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
            face_n(m, [an[i], an[j], (x, y, z + 2.12)], (0, 0, -1), "toldo")


def pecas(m, ch):
    """Junta tudo à malha m; devolve medidas."""
    med = dict(degraus=[round(degraus(m, ch, a, b, n, "tijolo_obra"), 2) for a, b, n in DEGRAUS])
    for t in TANQUES:
        tanque(m, ch, *t)
    poco(m, ch)
    med["jardim_sul"] = jardim_sul(m, ch)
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
            (-31.0, -10.6), (-24.0, -16.6), (-27.4, -17.0), (-23.6, -35.2), (-21.4, -33.6), (-19.4, -36.6), (-23.4, -43.2), (-19.6, -46.6),
            (-10.2, -38.6), (-9.4, -40.4), (-9.8, -27.0), (-12.6, -29.6), (-11.4, -25.2), (-27.2, -27.8), (-24.8, -28.2), (-22.6, -29.2), (-20.8, -30.6), (-19.3, -32.4), (-18.2, -34.4), (-36.0, -22.6), (-40.0, -19.6), (-41.6, -30.0), (-40.4, -34.0),
            (-40.6, -38.4), (-39.6, -43.0), (-10.4, -11.4), (-11.0, -22.4), (-9.0, -15.8), (-22.6, -0.6), (-26.0, -0.8), (-28.6, -2.8)]
