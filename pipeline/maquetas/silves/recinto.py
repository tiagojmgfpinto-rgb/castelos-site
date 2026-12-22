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

FONTE, R_FONTE = JAR.FONTE, JAR.R_FONTE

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
    P([(-8.3, 6), (-5.8, 6), (-5.8, -12), (-5.2, -31.3), (-8.4, -31.3), (-8.0, -10)]),
    P([(-46, 2.8), (-46, 4.75), (-21.2, 4.75), (-21.2, 6.2), (8, 6.2), (8, 4.1), (-8, 4.1), (-20, 3.2), (-33, 3.0)]),
    P([(-40.0, 28.1), (-21.25, 28.1), (-21.25, 6.2), (5.5, 6.2), (5.5, 18.0), (-7.5, 19.0), (-8.0, 28.0), (2.0, 29.5), (-8.0, 31.0),
       (-21.0, 31.0), (-40.0, 31.0)]).difference(shapely.union_all([box(-18.8, 18.2, -9.8, 28.0), box(-4.4, 8.0, 2.2, 14.0)])),
    box(-45.5, -14.0, -33.0, -8.0), box(-46.0, -7.9, -20.5, -6.9),
    # caminho de cima do jardim sul, à volta do canteiro de nascente; o anel de baixo são lajes de jardim.py
    P([(-40.5, -21), (-33, -21), (-29, -20), (-20.5, -20), (-19.5, -15.5), (-17, -14), (-14, -17.5), (-14, -20.7), (-5.4, -20.7), (-5.4, -31.3), (-16, -34),
       (-26, -25.2), (-36.2, -25.6), (-36.6, -24), (-40.5, -23.4)]).difference(JAR.CANT_E),
    shapely.union_all([JAR.ANEL, JAR.FAIXA_DEGRAUS, box(-8.9, -41.3, -2.4, -31.2)]),
    P([(-20, 3.2), (-8, 4.1), (-8, -1), (-20, -1)]),
    faixa([(-46.6, -14), (-45.6, 3)], 2.0)]).difference(JAR.CANTEIRO)
# largo oval e praças de saibro
OVAL = P([*map(tuple, JAR.OVAL_LINHA), (-35, -50), (-37.6, -44), (-38.6, -36), (-38.0, -30)]).buffer(0)
SAIBRO = shapely.union_all([
    OVAL, JAR.GRAVILHA, box(-18.8, 18.2, -9.8, 28.0), box(-4.4, 8.0, 2.2, 14.0),
    P([(-5.8, 4.1), (8, 4.1), (4.4, -3.5), (10.4, -33), (11.2, -41), (-2.2, -40.2), (-2.2, -32), (-5.2, -32), (-5.8, -12)]),
    P([(2, 29.5), (4.5, 29.2), (9, 26), (13, 21), (20, 19.4), (41.3, 16.4), (43, 33), (47.5, 30), (46, 14), (40, 11.5), (20, 11),
       (8, 12), (5.5, 6), (5.5, 18), (-7.5, 19), (-8, 28)])])
# esplanada lisa a sul (laje clara) e calçada do átrio de entrada
ESPLANADA = P([(-7.4, -41.2), (-2.2, -41.2), (-2.2, -40.2), (11.2, -41), (14.8, -55.5), (14.6, -59.4), (-7.6, -62), (-8.4, -58), (-9.8, -51.2),
               (-10, -47.1), (-8.9, -46.3), (-7.9, -45.0), (-7.5, -43.4)])
ATRIO = P([(-38.5, -50.2), (-32.4, -49.9), (-29.4, -49.5), (-28.3, -49.2), (-26.7, -48.1), (-24.6, -46.1), (-23.4, -47.1), (-21.6, -48.1), (-19.8, -48.5), (-17.5, -47.9),
           (-13, -47.5), (-10, -47.1), (-9.8, -51.2), (-8.4, -58), (-7.6, -62), (-28, -62), (-42, -60)])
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
         # a sebe do canteiro de nascente acompanha a curva do caminho (038, c092)
         ([(-16.7, -23.8), (-16.6, -24.9), (-15.85, -26.5), (-14.75, -28.4), (-14.1, -29.8)], 0.8, 0.7), ([(-16.0, -23.75), (-8.9, -23.75)], 0.8, 0.7),
         ([(-8.85, -24.3), (-8.85, -28.2)], 0.7, 0.7)]
