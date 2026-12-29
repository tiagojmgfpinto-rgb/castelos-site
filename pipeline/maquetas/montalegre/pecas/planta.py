"""Traçados em planta (metros, x este, y norte), lidos na nuvem de pontos de 2024 e na ortofoto de 2025 e conferidos
nas fotografias com as câmaras resolvidas (refs/montalegre/camaras.json). Sem dependências do relevo."""
import math

import numpy as np
import shapely

import comum as C
import perfil as PF

CENTRO, RAIO = (-6.0, -14.0), 62.0
DISCO = shapely.Point(CENTRO).buffer(RAIO, 64)


def _recuar(v):
    return shapely.LineString(v)


# ---- cerca: o perfil por azimute, corrigido na zona da torre sueste (o pano passa rente à face da torre: pontos do
# topo a y = -41,5 e não -41,0) com a aresta de dentro lida ponto a ponto
_DENTRO_SE = [(10.1, -34.0), (9.75, -35.1), (9.35, -36.1), (8.75, -37.1), (8.0, -38.15), (7.2, -39.15), (6.2, -40.1), (4.9, -40.85), (3.2, -41.2), (1.0, -41.25), (-1.5, -41.2),
              (-3.2, -41.0)]


def _corrigir():
    cx, cy = C.CENTRO_PATIO
    az = np.array([(math.degrees(math.atan2(x - cx, y - cy)) + 360) % 360 for x, y in _DENTRO_SE])
    r = np.array([math.hypot(x - cx, y - cy) for x, y in _DENTRO_SE])
    k = (PF.A >= az.min()) & (PF.A <= az.max())
    PF.RIN[k] = np.interp(PF.A[k], az, r)


_corrigir()


def raio(az, col):
    return float(np.interp(min(max(az, 37.5), 345.0), PF.A, col))


def dentro(az, d=0.0):
    return PF.ponto(az, raio(az, PF.RIN) + d)


def fora(az, d=0.0):
    return PF.ponto(az, raio(az, PF.ROUT) + d)


def azimute(x, y):
    cx, cy = C.CENTRO_PATIO
    return (math.degrees(math.atan2(x - cx, y - cy)) + 360) % 360


AZ_FIM_CERCA = 263.0   # daqui para norte o muro é a ruína da escada do adarve (peça própria)


def setor(a0, a1, passo=1.0, col0=None, col1=None):
    """Troço da cerca entre dois azimutes, da aresta de dentro à de fora."""
    az = np.append(np.arange(a0, a1 - 1e-6, passo), a1)
    return shapely.Polygon([fora(a) for a in az] + [dentro(a) for a in az[::-1]])


CERCA = setor(27.0, AZ_FIM_CERCA)

# ---- torres
TORRES = {k: shapely.Polygon(C.planta_torre(k)) for k in C.TORRES}

# ---- ruína poente: muro de fora, escada do adarve e muro de dentro (nuvem: colunas de pontos de x = -23 a -19)
RUINA_FORA = [(-23.15, -25.3), (-23.2, -21.5), (-23.1, -19.0), (-22.75, -17.0), (-22.0, -15.2), (-21.0, -13.2), (-20.35, -12.0)]
RUINA_DENTRO = [(-18.95, -26.4), (-19.6, -24.0), (-19.85, -21.5), (-19.85, -18.0), (-19.35, -16.0), (-18.75, -14.2), (-18.3, -12.6)]
RUINA = shapely.Polygon(RUINA_FORA + RUINA_DENTRO[::-1])

# ---- corredor de aço: aresta de fora e de dentro da cobertura (nuvem), do cunhal da menagem à escada do adarve
CORTEN_FORA = [(-6.35, -0.85), (-12.45, -3.1), (-20.05, -11.45), (-22.45, -16.75)]
CORTEN_DENTRO = [(-6.75, -2.25), (-11.35, -4.25), (-18.45, -12.75), (-20.85, -17.35)]
CORTEN = shapely.Polygon(CORTEN_FORA + CORTEN_DENTRO[::-1])

# ---- barbacã: aresta de cima da face exterior, de nordeste para sul e até à ponta em V
BARBACA = [(8.0, 15.35), (12.1, 12.7), (16.9, 9.5), (16.3, 6.2), (15.6, 3.5), (15.25, 0.0), (15.4, -2.5), (15.85, -7.0), (16.5, -12.0),
           (17.2, -18.0), (17.95, -24.0), (18.5, -29.5), (19.0, -34.8), (19.3, -36.0), (20.9, -36.95), (22.4, -37.9), (22.2, -41.0), (21.6, -44.0),
           (20.9, -46.9), (20.1, -49.3), (19.2, -51.1), (18.0, -52.6), (16.1, -54.5), (14.2, -56.1), (12.0, -57.2), (9.9, -58.1),
           (7.0, -59.0), (3.0, -59.35), (0.3, -59.6), (-1.5, -60.9), (-4.35, -63.65), (-7.2, -66.3), (-10.45, -69.3), (-12.97, -64.75),
           (-15.9, -59.9)]
BARBACA_LARGURA = 1.3
BARBACA_POL = shapely.LineString(BARBACA).buffer(-BARBACA_LARGURA, single_sided=True, join_style="mitre")
BARBACA_PE = shapely.LineString(BARBACA).buffer(0.55, single_sided=True, join_style="mitre")   # talude da face
# remate em ruína do braço poente: arranca da aresta de dentro da barbacã e sobe para nordeste (ortofoto de 2025; foto 01)
BARBACA_RUINA = [(-15.15, -60.75), (-13.4, -59.2), (-12.2, -58.05), (-10.95, -56.9)]

# ---- muro tosco de baixo, onde a nuvem mostra o degrau do terreno (c. 1 m a nascente, 2 m a sueste)
MURO_BAIXO_E = [(26.4, -1.0), (27.3, -6.0), (27.4, -10.0), (28.1, -14.0), (28.2, -22.0), (28.2, -26.0), (29.1, -30.0), (29.8, -34.0), (30.6, -38.0)]
MURO_BAIXO_SE = [(28.2, -51.2), (26.2, -53.2), (24.6, -54.9), (23.2, -56.5), (21.3, -58.0), (19.4, -59.3), (17.9, -60.9), (16.0, -62.3), (14.6, -64.0),
                 (13.0, -65.4)]
MURO_BAIXO = [shapely.LineString(v).buffer(0.3, cap_style="flat", join_style="mitre") for v in (MURO_BAIXO_E, MURO_BAIXO_SE)]

# ---- rodas a norte (nuvem): anel de fora, miolo pavimentado e muretes
RODA_O = dict(fora=[(-23.3, 11.0), (-23.15, 12.6), (-22.3, 13.7), (-21.0, 14.4), (-19.6, 14.45), (-18.2, 13.95), (-17.4, 13.0), (-16.7, 12.3), (-15.25, 11.95),
                    (-15.2, 10.15), (-16.9, 9.95), (-17.35, 8.6), (-18.6, 7.9), (-19.3, 7.35), (-20.6, 7.35), (-21.8, 7.65), (-22.9, 8.6), (-23.25, 9.8)],
              miolo=[(-15.9, 11.5), (-17.0, 11.6), (-18.0, 12.4), (-19.3, 12.7), (-20.2, 12.1), (-21.1, 12.5), (-21.9, 12.5), (-22.45, 11.6), (-22.5, 10.3), (-22.2, 9.1),
                     (-21.4, 8.4), (-20.2, 8.1), (-19.2, 8.2), (-18.3, 8.7), (-17.4, 9.6), (-16.4, 10.6), (-15.9, 10.7)])
RODA_E = dict(fora=[(-13.5, 14.8), (-13.35, 16.4), (-12.5, 17.5), (-11.4, 18.3), (-10.0, 18.6), (-8.6, 18.1), (-7.5, 17.3), (-6.9, 16.0), (-6.9, 14.8),
                    (-7.6, 13.7), (-8.9, 13.2), (-9.9, 12.6), (-10.0, 13.6), (-10.9, 13.7), (-12.0, 14.0), (-13.4, 12.65), (-14.0, 12.8)],
              miolo=[(-12.0, 15.1), (-12.5, 16.1), (-11.7, 17.0), (-10.9, 17.5), (-9.9, 17.8), (-8.9, 17.4), (-8.1, 16.7), (-7.65, 15.8), (-7.7, 14.9), (-8.2, 14.4), (-9.2, 14.0),
                     (-10.4, 14.35), (-11.4, 14.7)])
# muretes contínuos entre as rodas (foto 21): da ponta da roda poente à nascente, dos dois lados da soleira do passadiço
MURETES_LIGA = [([(-15.6, 10.35), (-15.0, 10.75)], 0.62), ([(-13.75, 11.75), (-12.6, 13.2)], 0.62), ([(-13.75, 12.75), (-13.35, 14.2)], 0.5)]
# penedos e muro caído a poente da base norte da menagem (foto 27; ortofoto de 2025): (x, y, comprimento, largura, altura)
PENEDOS = [(-3.5, 15.0, 1.5, 0.9, 0.42), (-2.3, 14.3, 1.2, 1.0, 0.50), (-1.4, 14.9, 0.9, 0.7, 0.30), (-1.2, 13.6, 1.5, 0.8, 0.45), (-0.3, 13.2, 0.8, 0.7, 0.35), (-2.9, 13.5, 1.0, 0.6, 0.25),
           (-4.4, 14.4, 0.8, 0.6, 0.25), (-0.1, 11.7, 0.7, 0.9, 0.28)]
MURO_CAIDO = [(-0.35, 12.7), (-0.2, 11.6), (0.0, 10.4)]

# murete que liga a roda nascente à menagem (fotografias 13 e 21): blocos rasteiros, em curva
MURETE_E = [(-13.4, 12.2), (-11.5, 12.9), (-9.4, 12.7), (-7.4, 11.9), (-5.6, 10.8), (-4.0, 9.7), (-2.9, 8.6)]

# rampa de gravilha branca, em aro de corten, da roda poente ao corredor (ortofoto de 2025; nuvem: topo plano 1011,3 a 1011,7)
RAMPA = [(-18.95, 8.3), (-17.0, 8.7), (-16.55, 4.0), (-15.95, 0.0), (-17.35, -0.6), (-18.1, 3.6)]
RAMPA_PLACA = (-17.05, 2.45)

# passadiço de tábuas: do adro do estacionamento às ruínas (ortofoto de 2025, fotografias 04, 13, 27)
PASSADICO = [(-20.95, 38.9), (-14.95, 12.8)]
PASSADICO_LARG = 1.6

# ---- pátio
CISTERNA = [(-11.1, -25.45), (-7.0, -26.4), (-7.85, -30.5), (-11.85, -29.4)]
ALICERCES = {   # linhas de blocos: (pontos, largura, altura mínima, altura máxima)
    "sul": ([(-19.0, -17.3), (-15.5, -17.25), (-11.5, -17.35)], 0.75, 0.25, 0.75),
    "arco": ([(-17.8, -15.4), (-16.1, -12.7), (-14.7, -10.7), (-13.3, -9.35), (-12.1, -8.6), (-11.0, -8.1)], 0.7, 0.15, 0.55),
    "travessa": ([(-12.55, -9.5), (-11.7, -10.7), (-10.8, -11.8)], 0.6, 0.35, 0.6),
    "poco": ([(-11.45, -18.9), (-11.35, -21.0), (-11.2, -23.0)], 0.75, 0.3, 0.6),
    "interior": ([(-16.6, -18.3), (-16.4, -20.5), (-16.2, -23.0)], 0.4, 0.12, 0.3),
}
PILARES = [(-10.85, -17.1), (-10.35, -18.9)]
MURETE_ARCO = [(8.05, -37.95), (7.1, -36.75), (6.2, -35.75), (5.1, -35.25), (4.2, -35.9), (3.7, -37.2), (3.55, -38.6)]  # lajes baixas em arco; arranca ao lado da ombreira da poterna, sem lhe tapar o vão (foto 19)

# caixas de corten rentes ao chão: (x, y, lado, ângulo em graus, tampa). As três do pátio são as das fotos s04 e s05; das que a foto 10
# mostra fora da cerca ficam só as que também se veem na ortofoto de 2021 (a de poente também na de 2025)
CAIXAS = [(-6.1, -21.7, 0.92, -28, "escura"), (-3.2, -22.5, 0.92, -12, "escura"), (2.7, -24.2, 0.95, 4, "vidro"),
          (-31.8, -30.6, 0.95, 12, "funda"), (-19.8, -48.2, 0.95, 30, "funda"), (15.1, -45.9, 0.95, -30, "funda")]
# cercadura de madeira no bordo do relvado, sobre o Terreiro do Açougue (s10; ortofoto de 2025)
CERCADURA = [(-55.6, -47.9), (-51.7, -48.75), (-47.9, -50.0), (-43.5, -50.9), (-39.6, -51.4)]

PATIO = shapely.Polygon([dentro(a) for a in np.arange(27, 350, 1.0)]).buffer(0).difference(TORRES["menagem"])


def _p(d, k):
    return shapely.Polygon(d[k]).buffer(0)


OBRA_NO_SOLO = shapely.union_all([   # o que a nuvem classifica como solo ou esconde, a tirar do relevo
    CERCA, RUINA.buffer(0.3), CORTEN.buffer(0.2), BARBACA_POL, BARBACA_PE, *TORRES.values(),
    TORRES["menagem"].buffer(1.0),
    _p(RODA_O, "fora"), _p(RODA_E, "fora"), shapely.Polygon(RAMPA), shapely.Polygon(CISTERNA).buffer(0.4),
    shapely.LineString(BARBACA_RUINA).buffer(0.5), *[m.buffer(0.15) for m in MURO_BAIXO],
    shapely.LineString(MURETE_E).buffer(0.6), shapely.LineString(PASSADICO).buffer(0.5)]
    + [shapely.LineString(v[0]).buffer(v[1] / 2 + 0.2) for v in ALICERCES.values()])
