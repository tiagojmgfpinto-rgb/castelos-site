"""Chão do recinto da alcáçova e do jardim circular, traçado à mão sobre a ortofoto de 2025 da DGT (12,5 cm por píxel, grelha
de 2 m), em metros na cena. Só dados: construir.py resolve as sobreposições (a primeira classe manda) e faz a malha."""
import math

import numpy as np
import shapely

import jardim as JAR

P = shapely.Polygon
box = shapely.box


def faixa(pts, w):
    return shapely.LineString(pts).buffer(w / 2, cap_style="flat", join_style="mitre")


def elipse(cx, cy, a, b, rumo=0.0, k=32):
    r = math.radians(rumo)
    return P([(cx + a * math.cos(t) * math.cos(r) - b * math.sin(t) * math.sin(r),
               cy + a * math.cos(t) * math.sin(r) + b * math.sin(t) * math.cos(r)) for t in np.linspace(0, 2 * math.pi, k, endpoint=False)])


# casa de chá: quadrado de 14,4 m rodado 45° (LiDAR: beiras a 57,85 m) e espelho de água à volta
CHA_C = (-32.7, 16.85)
CHA_R = 10.2
CHA = P([(-42.9, 16.85), (-32.7, 6.65), (-22.5, 16.85), (-32.7, 27.05)])
ESPELHO = box(-43.75, 4.75, -21.25, 28.1)
CHA_TERRACO = P([(-32.7, 4.75), (-21.25, 4.75), (-21.25, 15.6), (-22.5, 16.85), (-32.7, 6.65)])   # terraço de tijolo a sudeste
TOLDO = box(-16.0, 7.5, -9.4, 14.0)

FONTE = (-14.1, -42.6)
R_FONTE = 3.4

RODA_C = (-65.3, 28.7)
RODA_R = 14.4
_c = shapely.Point(*RODA_C)
_raios = shapely.union_all([shapely.LineString([RODA_C, (RODA_C[0] + 14 * math.cos(math.radians(a)), RODA_C[1] + 14 * math.sin(math.radians(a)))])
                            .buffer(0.65, cap_style="flat") for a in range(13, 373, 45)])
RODA_CLARO = shapely.union_all([_c.buffer(RODA_R, 32).difference(_c.buffer(RODA_R - 1.7, 32)), _raios, _c.buffer(5.6, 32)])
RODA_CANTEIROS = _c.buffer(RODA_R - 1.7, 32).difference(RODA_CLARO)
RODA_CENTRO = _c.buffer(3.0, 32)
RODA_ACESSOS = shapely.union_all([faixa([(-61.6, 15.6), (-61.0, 12.0), (-59.0, 8.0), (-56.0, 3.0)], 2.2),
                                  faixa([(-73.0, 40.0), (-79.5, 42.8), (-86.0, 44.0)], 1.6),
                                  faixa([(-74.5, 17.8), (-79.0, 15.8), (-86.0, 14.0)], 1.6)])

# --- jardim sudoeste: caminhos de tijolo vermelho
TIJOLO = shapely.union_all([
    P([(-8.3, 6), (-5.8, 6), (-5.8, -12), (-5.2, -32), (-2.2, -32), (-2.2, -40.2), (-6.6, -41.6), (-8.0, -39), (-8.0, -10)]),
    P([(-46, 2.8), (-46, 4.75), (-21.2, 4.75), (-21.2, 6.2), (8, 6.2), (8, 4.1), (-8, 4.1), (-20, 3.2), (-33, 3.0)]),
    P([(-40.0, 28.1), (-21.25, 28.1), (-21.25, 6.2), (5.5, 6.2), (5.5, 18.0), (-7.5, 19.0), (-8.0, 28.0), (2.0, 29.5), (-8.0, 31.0),
       (-21.0, 31.0), (-40.0, 31.0)]).difference(shapely.union_all([box(-18.8, 18.2, -9.8, 28.0), box(-4.4, 8.0, 2.2, 14.0)])),
    box(-45.5, -14.0, -33.0, -8.0), box(-46.0, -7.9, -20.5, -6.9),
    P([(-42, -21), (-33, -21), (-29, -20), (-20.5, -20), (-19.5, -15.5), (-17, -14), (-14, -17.5), (-14, -20.7), (-5.4, -20.7),
       (-5.4, -24), (-16.5, -24), (-17, -28), (-14.5, -32), (-13.5, -34), (-8, -34), (-8, -39), (-11, -39.4), (-17.5, -39.4),
       (-20, -40.5), (-20.5, -38), (-17, -36), (-20, -31.5), (-20.5, -28.5), (-26, -24.5), (-30, -26.5), (-30, -28.3), (-33.2, -28.3),
       (-33.5, -26), (-42, -24)]),
    P([(-20, 3.2), (-8, 4.1), (-8, -1), (-20, -1)]),
    P([(-27.4, -39.2), (-27.0, -37.4), (-17, -37.4), (-16.5, -39.4)]),
    faixa([(-29.6, -28.6), (-27.6, -31), (-26.9, -35), (-27.5, -41), (-28.1, -46), (-30, -50)], 1.3),
    shapely.Point(*FONTE).buffer(R_FONTE + 1.2, 32).difference(shapely.Point(*FONTE).buffer(R_FONTE - 0.05, 32)),
    faixa([(-46.6, -14), (-45.6, 3)], 2.0)])
# largo oval e praças de saibro
OVAL = P([(-36, -30), (-33.2, -28.3), (-30, -28.3), (-27.6, -31), (-26.9, -35), (-27.5, -41), (-28.1, -46), (-30, -50), (-35, -50),
          (-35.6, -42), (-36.2, -36)])
SAIBRO = shapely.union_all([
    OVAL, box(-18.8, 18.2, -9.8, 28.0), box(-4.4, 8.0, 2.2, 14.0),
    P([(-5.8, 4.1), (8, 4.1), (4.4, -3.5), (10.4, -33), (11.2, -41), (-2.2, -40.2), (-2.2, -32), (-5.2, -32), (-5.8, -12)]),
    P([(2, 29.5), (4.5, 29.2), (9, 26), (13, 21), (20, 19.4), (41.3, 16.4), (43, 33), (47.5, 30), (46, 14), (40, 11.5), (20, 11),
       (8, 12), (5.5, 6), (5.5, 18), (-7.5, 19), (-8, 28)])])
# esplanada lisa a sul (laje clara) e calçada do átrio de entrada
ESPLANADA = P([(-7.6, -41.6), (-6.6, -41.6), (-2.2, -40.2), (11.2, -41), (14.8, -55.5), (14.6, -59.4), (-7.6, -62), (-8.4, -58), (-9.8, -51.2),
               (-10, -50), (-8, -46.5), (-6.6, -44.5)])
ATRIO = P([(-38.5, -50.2), (-30, -50), (-28, -49.5), (-16, -50), (-10, -50), (-9.8, -51.2), (-8.4, -58), (-7.6, -62), (-28, -62), (-42, -60)])
# canteiros: relvados do jardim geométrico e o resto do jardim
RELVADO = shapely.union_all([
    P([(-32.7, 1), (-25.5, 1), (-23, -1), (-23, -3.4), (-24, -4.6), (-32, -4.6)]),
    P([(-30, -14.5), (-26, -13.4), (-21, -14.4), (-21, -18), (-26, -19.8), (-28.6, -16.6)])])
JARDIM = box(-47, -50, -5.5, 4.5)
AREIA = P([(4.4, -3.5), (12, 1), (20, 1.5), (23, -6), (41, -9), (39, -23), (29, -47), (25, -58), (15.8, -55.5), (14.6, -55.5), (11.2, -41),
           (10.4, -33)])
FLOREIRA = elipse(-22.7, -22.6, 3.4, 0.75, -12)
CLASSES = [  # por ordem: a primeira manda
    ("agua", ESPELHO.difference(CHA.buffer(0.4)).difference(CHA_TERRACO)),
    ("claro", shapely.union_all([RODA_CLARO, RODA_ACESSOS])),
    ("relva", shapely.union_all([RODA_CANTEIROS, RELVADO])),
    ("canteiro", shapely.union_all([FLOREIRA, elipse(-41, -11.4, 1.6, 1.1), elipse(-37.3, -11.4, 1.5, 1.1), elipse(-30.2, -2.2, 1.1, 0.8)])),
    ("claro", JAR.ISL_OVAL), ("saibro", JAR.ISL_CRUZ.buffer(0)), ("canteiro", JAR.ISL_QUAD),
    ("tijolo", TIJOLO), ("saibro", SAIBRO), ("esplanada", ESPLANADA), ("calcada", ATRIO), ("areia", AREIA), ("canteiro", JARDIM)]

# sebes: eixo, largura, altura (ortofoto; alturas de c. 0,8–1,1 m na 064 e na 065)
# (o canteiro de quatro quadrantes junto à casa de chá está em jardim.py)
SEBES = [([(-31.4, -5.8), (-23.4, -5.8)], 1.2, 0.9), ([(-24.2, 2.0), (-21.9, 0.4), (-21.4, -2.0), (-21.9, -4.6)], 1.3, 1.0), ([(-30.6, -14.6), (-28.3, -18.6)], 1.2, 0.9),
         ([(-27.2, -20.2), (-24.0, -19.0), (-20.4, -18.0)], 0.9, 0.9), ([(-20.3, -17.0), (-20.3, -14.4)], 0.9, 0.9),
         ([(-29.4, -13.2), (-26.0, -12.4), (-21.4, -13.2)], 1.2, 0.9), ([(-25.6, -22.05), (-20.0, -23.2)], 0.9, 0.8),
         ([(-15.8, -24.6), (-15.8, -28.0), (-13.6, -32.6)], 0.8, 0.8), ([(-12.6, -33.4), (-8.7, -33.4)], 0.8, 0.8),
         ([(-15.6, -24.7), (-9.0, -24.7)], 0.8, 0.8), ([(-8.7, -25.5), (-8.7, -33.0)], 0.7, 0.8),
         ([(-29.2, -27.2), (-26.0, -25.6), (-21.6, -28.8), (-21.2, -31.0)], 0.8, 0.8),
         ([(-41.0, -24.8), (-34.6, -25.6)], 0.8, 0.8), ([(-25.2, -40.2), (-20.8, -40.6)], 0.8, 0.8)]
