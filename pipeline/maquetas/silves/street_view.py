"""Correções lidas no Street View (29 dez. 2026) e medidas na nuvem do LiDAR de 2024: escadaria da rua da Porta do Sol e fossa ao lado
do passadiço norte das escavações. O arco de fora da Porta da Traição está no traicao.py e a faixa vinho da Sé no se.py."""
import numpy as np
import shapely

from formas import caixa, face_n

# escadaria da rua da Porta do Sol (jun. 2014): 25 degraus de calçada com cordão de pedra; a nuvem dá 31,33 a 35,27 m em 11,5 m
A = np.array([-0.3762, 0.9265])                 # sentido da subida
S0, Z_PE, N, PASSO, ESPELHO = -130.4, 31.30, 25, 0.46, 0.158
ESC_PL = shapely.Polygon([(-71.1, -170.5), (-65.5, -168.5), (-64.6, -160.0), (-65.6, -153.5), (-72.2, -155.5), (-71.2, -159.5)]).buffer(0.35, join_style="mitre")
_T = np.array([-A[1], A[0]])


def _faixa(s0, s1):
    return shapely.Polygon([A * s0 - _T * 200, A * s0 + _T * 200, A * s1 + _T * 200, A * s1 - _T * 200])


ESC_PL = ESC_PL.intersection(_faixa(S0, S0 + N * PASSO))

# fossa rebocada a nascente do passadiço norte (jul. 2014): na nuvem, fundo a 51,4 m e bordo a 52,2 m
FOSSA = shapely.Polygon([(26.62, -4.85), (27.68, -4.85), (27.72, 0.95), (27.55, 1.25), (26.95, 1.32), (26.66, 1.10)])
Z_FUNDO, ESP_BORDO, Z_BORDO = 51.42, 0.20, 52.25


FOSSA_VOLTA = FOSSA.buffer(0.9).union(shapely.box(26.4, -6.6, 31.6, -4.6))

# corredor do passadiço E e da fossa: a nuvem apanhou aí a guarda, que não é muro
SEM_MUROS = shapely.box(24.95, -6.6, 28.1, 1.9)
Z_PASSADICO = [(0.75, 52.24), (-0.8, 52.02), (-4.5, 51.55), (-6.3, 51.20)]
# rua de parede a parede, por cima e ao pé dos degraus
RUA = [shapely.Polygon([(-73.0, -156.5), (-64.0, -156.5), (-66.0, -150.5), (-67.6, -146.0), (-74.5, -146.0), (-74.0, -150.0)]),
       shapely.Polygon([(-72.5, -173.5), (-62.4, -173.5), (-62.4, -166.0), (-66.0, -166.0), (-70.0, -167.0), (-72.5, -169.5)])]
# muro de suporte entre a rua (31,3 a 29,4 m) e o terraço a nascente (33,8 m na nuvem), que a grelha do chão fazia em lomba
SUPORTE = np.array([(-65.7, -163.2), (-65.6, -166.4), (-63.5, -166.6), (-62.9, -169.6), (-61.3, -172.8), (-59.0, -176.2), (-57.8, -178.0)])
TOPO_SUPORTE = [33.8, 33.9, 33.95, 33.6, 33.35, 31.9, 31.6]
_LS = shapely.LineString(SUPORTE)
_MEIO = np.array(_LS.offset_curve(0.2, join_style="mitre", mitre_limit=10).coords)      # onde o chão salta
# os degraus acabam no muro
ESC_PL = max(shapely.get_parts(ESC_PL.difference(shapely.Polygon(np.vstack([SUPORTE, (SUPORTE + (6.0, 2.0))[::-1]])).buffer(0))), key=lambda g: g.area)
RUA.append(ESC_PL.buffer(1.5))
S1 = S0 + N * PASSO
# terraço por trás do muro: a nuvem dá o chão à cota do topo (a grelha vinha a subir desde a rua)
_TERRACO = shapely.Polygon(np.vstack([_MEIO, (_MEIO + (2.6, 0.9))[::-1]])).buffer(0)
_RUA = shapely.Polygon(np.vstack([_MEIO, [(-61.0, -178.0), (-66.0, -173.0), (-68.0, -166.0), (-67.5, -163.2)]])).buffer(0)


def buraco():
    return FOSSA.buffer(ESP_BORDO - 0.06, join_style="mitre")


def nos_terreno(passo=0.4):
    out = []
    for g in (ESC_PL.buffer(0.8), _LS.buffer(1.2), FOSSA_VOLTA):
        x0, y0, x1, y1 = g.bounds
        X, Y = np.meshgrid(np.arange(x0, x1, passo), np.arange(y0, y1, passo))
        k = shapely.contains_xy(g, X, Y)
        if g is not FOSSA_VOLTA:
            k &= shapely.distance(_LS, shapely.points(X, Y)) > 0.65
        out.append(np.stack([X[k], Y[k]], 1))
    # o chão desce logo à beira dos degraus
    for d in (0.05, 0.3):
        out.append(shapely.get_coordinates(shapely.segmentize(ESC_PL.buffer(d, join_style="mitre").exterior, 0.4)))
    # os dois lados do salto ficam por dentro do muro de suporte
    for d in (-0.1, 0.2, 0.5):
        out.append(shapely.get_coordinates(shapely.segmentize(_LS.offset_curve(d), 0.4)))
    return np.vstack(out)


def terreno(X, Y, Z):
    """O chão passa por baixo dos degraus (a nuvem dá a rampa que os une)."""
    s = X * A[0] + Y * A[1]
    Z = np.where(shapely.contains_xy(_RUA, X, Y) & (Y < -165.9), np.minimum(Z, 31.25 + np.minimum(Y + 167.0, 0) * 0.185), Z)
    k = shapely.contains_xy(_TERRACO, X, Y) & ~shapely.contains_xy(_RUA, X, Y)
    Z = np.where(k, np.maximum(Z, np.interp(-Y, -SUPORTE[:, 1], TOPO_SUPORTE) - 0.12), Z)
    cabeca = shapely.contains_xy(ESC_PL.buffer(1.2), X, Y) & (s > S1 - 0.6) & (s < S1 + 1.0)
    Z = np.where(cabeca, np.maximum(Z, Z_PE + N * ESPELHO - 0.02), Z)
    k = shapely.contains_xy(ESC_PL.buffer(0.1, join_style="mitre"), X, Y) & (s < S1 - 0.5)
    return np.where(k, np.minimum(Z, Z_PE + (s - S0) / PASSO * ESPELHO - 0.28), Z)


def terreno_dentro(X, Y, Z):
    """À volta da fossa a nuvem dá um patamar plano, a 52,24 m, até ao bordo das escavações."""
    k = shapely.contains_xy(shapely.box(26.4, -5.2, 28.2, 3.2).union(shapely.box(28.0, -5.8, 31.2, 3.2)).union(shapely.box(24.6, 0.6, 30.5, 3.2)), X, Y)
    Z = np.where(k, 52.22, Z)
    k = shapely.contains_xy(shapely.box(25.3, -6.4, 26.6, 0.6), X, Y)      # debaixo do tabuado
    z = np.array(Z_PASSADICO)[::-1]
    return np.where(k, np.minimum(Z, np.interp(Y, z[:, 0], z[:, 1]) - 0.35), Z)


def suporte(m):
    """Muro corrido de 0,8 m (a grelha do chão tem 0,5 m e o salto tem de caber dentro dele), com o topo a acompanhar o terraço."""
    e, d = (np.array(_LS.offset_curve(q, join_style="mitre", mitre_limit=10).coords) for q in (0.6, -0.2))
    z = TOPO_SUPORTE
    for i in range(len(z) - 1):
        n = np.append(e[i] - d[i], 0)
        for p, sg in ((e, 1), (d, -1)):
            face_n(m, [(*p[i], 28.8), (*p[i + 1], 28.8), (*p[i + 1], z[i + 1]), (*p[i], z[i])], n * sg, "cinza_viz")
        face_n(m, [(*d[i], z[i]), (*d[i + 1], z[i + 1]), (*e[i + 1], z[i + 1]), (*e[i], z[i])], (0, 0, 1), "cinza_viz")
    # a grelha do chão fecha em dentes contra o muro: uma tira de calçada, 10 cm abaixo do topo, tapa a junta
    a, b = (np.array(_LS.offset_curve(q, join_style="mitre", mitre_limit=10).coords) for q in (0.55, 1.45))
    for i in range(len(z) - 1):
        q = [(*a[i], z[i] - 0.10), (*a[i + 1], z[i + 1] - 0.10), (*b[i + 1], z[i + 1] - 0.10), (*b[i], z[i] - 0.10)]
        face_n(m, q, (0, 0, 1), "calcada")
        face_n(m, [q[3], q[2], (*b[i + 1], z[i + 1] - 0.6), (*b[i], z[i] - 0.6)], np.append(b[i] - a[i], 0), "calcada")
    for i, k in ((0, 1), (-1, -2)):
        face_n(m, [(*d[i], 28.8), (*e[i], 28.8), (*e[i], z[i]), (*d[i], z[i])], np.append(SUPORTE[i] - SUPORTE[k], 0), "cinza_viz")


def escadaria(m):
    for i in range(N):
        s, z = S0 + i * PASSO, Z_PE + (i + 1) * ESPELHO
        for a, b, mt, dz in ((s, s + 0.13, "degrau_rua", 0.0), (s + 0.13, s + PASSO + (0.02 if i < N - 1 else 0.0), "calcada", -0.008)):
            for g in shapely.get_parts(ESC_PL.intersection(_faixa(a, b))):
                if g.geom_type == "Polygon" and g.area > 0.01:
                    caixa(m, np.array(g.exterior.coords)[:-1], z - 0.45, z + dz, mt)


def fossa(m):
    """Paredes de terra rebocada, fundo de terra e bordo gasto, à cota do chão."""
    p = np.array(shapely.geometry.polygon.orient(FOSSA).exterior.coords)[:-1]
    q = np.array(shapely.geometry.polygon.orient(FOSSA.buffer(ESP_BORDO, join_style="mitre")).exterior.coords)[:-1]
    q = np.array([q[np.argmin(np.hypot(*(q - a).T))] for a in p])
    z = np.full(len(p), Z_BORDO)
    for i in range(len(p)):
        j = (i + 1) % len(p)
        t = p[j] - p[i]
        n = np.array([-t[1], t[0], 0.0])
        face_n(m, [(*p[i], Z_FUNDO), (*p[j], Z_FUNDO), (*p[j], z[j]), (*p[i], z[i])], n, "chao_terreiro")
        face_n(m, [(*p[i], z[i]), (*p[j], z[j]), (*q[j], z[j]), (*q[i], z[i])], (0, 0, 1), "chao_terreiro")
        face_n(m, [(*q[i], z[i] - 1.3), (*q[j], z[j] - 1.3), (*q[j], z[j]), (*q[i], z[i])], -n, "chao_terreiro")
    face_n(m, [(*a, Z_FUNDO) for a in p], (0, 0, 1), "terra_fossa")


def construir(Malha, pai_rua, pai_fossa):
    m = Malha(["degrau_rua", "calcada"])
    escadaria(m)
    m.objeto("escadaria_porta_sol", None, pai_rua, uv=2.0, recalc=False)
    m = Malha(["cinza_viz", "calcada"])
    suporte(m)
    m.objeto("muro_suporte_porta_sol", None, pai_rua, uv=2.0, recalc=False)
    m = Malha(["chao_terreiro", "terra_fossa"])
    fossa(m)
    m.objeto("fossa_escavacoes", "escavacoes", pai_fossa, uv=2.0, recalc=False)
    return {"escadaria": {"degraus": N, "de": Z_PE, "a": round(Z_PE + N * ESPELHO, 2)}, "fossa": {"fundo": Z_FUNDO, "planta_m2": round(FOSSA.area, 1)}}
