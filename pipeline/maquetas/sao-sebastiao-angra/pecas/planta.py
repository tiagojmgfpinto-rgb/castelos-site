"""A planta do forte: magistral, panos e cotas, medidos no LiDAR de 2024 (23 pontos/m²) e conferidos sobre a
aérea ortorretificada. É daqui que saem todas as outras peças."""
from .geo import *  # noqa: F403

CENTRO, RAIO, MAR = (0.0, -20.0), 114.0, 0.63
DISCO = circulo(CENTRO, RAIO, 360)

# Vértices da tabela de medidas (topo exterior) e desvio medido na nuvem, por pano (início, fim; + = para fora).
_T = {1: (-39.9, 63.34), 2: (-13.0, 45.13), 3: (-17.41, 35.73), 4: (17.23, 24.06), 5: (21.57, 34.15), 6: (61.84, 32.2),
      11: (1.0, -54.0), 12: (-7.53, -63.49), 13: (-20.73, -63.07), 14: (-41.56, -78.35), 15: (-46.0, -50.0),
      16: (-51.74, -21.69), 17: (-58.82, -22.87), 18: (-51.74, -0.93), 19: (-43.2, -2.71), 20: (-36.37, 41.14),
      21: (-41.49, 42.27)}
_D = {(11, 12): (.5, -.4), (12, 13): (0, .5), (13, 14): (-.15, -.3), (14, 15): (0, .8), (15, 16): (.85, .65), (16, 17): (0, 0),
      (17, 18): (0, 0), (18, 19): (-.45, -.2), (19, 20): (0, 0), (20, 21): (0, 0), (21, 1): (.1, 0), (1, 2): (-.62, -.62),
      (2, 3): (0, -.13), (3, 4): (-.5, -.7), (4, 5): (-.1, 0), (5, 6): (-.7, -.88)}


def _reta(i, j):
    a, b = np.array(_T[i]), np.array(_T[j])
    n = esq(unit(b - a))
    return a + n * _D[i, j][0], b + n * _D[i, j][1]


V = {}
_ord = [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 1, 2, 3, 4, 5, 6]
for _a, _b, _c in zip(_ord, _ord[1:], _ord[2:]):
    V[f"V{_b:02d}"] = cruz(*_reta(_a, _b), *_reta(_b, _c))
V["V06"] = np.array([61.35, 31.7])
V["V13"] = np.array([-21.15, -63.4])
V["V15"] = np.array([-46.8, -50.05])      # panos quase no mesmo alinhamento: o ponto é medido
# ponta nascente, terraço exterior e muralha do mar: o traçado real tem ressaltos que a tabela resume numa reta
V["V07"] = np.array([54.4, 23.6])
V["V07b"] = np.array([52.2, 24.6])
V["V08"] = np.array([48.2, 27.75])
V["T0"] = np.array([53.1, 24.96])      # o muro do terraço entra no maciço do baluarte
V["T1"] = np.array([35.8, 9.7])
V["V10"] = np.array([40.75, 5.2])
V["M1"] = np.array([20.35, -20.1])     # onde a muralha baixa (8 lajes) passa aos merlões
V["M2"] = np.array([-2.95, -49.65])
V["V11"] = np.array([0.95, -54.35])

# Panos no sentido dos ponteiros (o exterior fica à esquerda):
# nome, início, fim, cordão (i, f), topo (i, f), talude, espessura, entalhes [(s0, s1, soleira)], elemento
PANOS = [
    ("terraco", "T0", "T1", (29.25, 29.2), (30.6, 30.5), .1, 1.1,
     [(3.7, 4.8, 29.6), (8.5, 9.5, 29.6), (13.4, 14.0, 29.6), (17.8, 18.5, 29.6)], "muralha_mar"),
    ("ressalto_e", "T1", "V10", (26.9, 26.9), (28.2, 28.2), .14, 1.1, [(3.9, 4.6, 27.4)], "muralha_mar"),
    ("mar_norte", "V10", "M1", (26.9, 26.2), (28.2, 27.55), .157, 1.1,
     [(6.9, 7.4, 27.35), (11.9, 12.3, 27.3), (16.9, 17.2, 27.2), (21.5, 22.4, 26.9), (26.7, 27.2, 26.85), (31.6, 32.1, 26.8)], "muralha_mar"),
    ("mar_sul", "M1", "M2", (25.0, 24.8), None, .08, 3.1, [], "muralha_mar"),      # os panos e as nervuras deste troço são da mar.py
    ("flanco_se", "M2", "V11", (24.8, 24.8), (26.1, 26.1), .07, 1.1, [], "muralha_mar"),
    ("face_se", "V11", "V12", (24.8, 24.8), (26.1, 26.1), .11, 1.1, [(6.8, 7.4, 25.6)], "muralha_mar"),
    ("cortina_s", "V12", "V13", (24.8, 24.7), (26.1, 26.05), .11, 1.1, [(5.6, 6.4, 25.75)], "muralha_mar"),
    ("face_s", "V13", "V14", (24.7, 23.4), (26.0, 24.75), .11, 1.1, [], "muralha_mar"),
    ("poente_s", "V14", "V15", (23.4, 24.8), (24.75, 26.1), .13, 1.1, [], "frente_terra"),
    ("rampa", "V15", "V16", (24.8, 30.4), (26.1, 32.25), .13, 1.1, [], "frente_terra"),
    ("gola_so", "V16", "V17", (30.4, 30.4), None, .17, .9, [], "frente_terra"),
    ("face_so", "V17", "V18", (30.4, 30.9), (32.85, 33.15), .17, 1.15, [], "frente_terra"),
    ("flanco_so", "V18", "V19", (30.9, 31.1), (33.1, 33.2), .17, 2.0, [(2.3, 3.3, 31.65), (5.9, 7.0, 31.65)], "frente_terra"),
    ("cortina_o", "V19", "V20", (31.1, 33.1), (33.25, 35.6), .18, 1.15, [], "frente_terra"),
    ("flanco_no", "V20", "V21", (33.1, 33.1), (35.7, 35.7), .18, 1.15, [], "frente_terra"),
    ("face_no_o", "V21", "V01", (33.1, 33.1), (35.75, 35.85), .18, 1.15, [(5.1, 5.8, 34.75), (12.0, 12.7, 34.75)], "frente_terra"),
    ("face_no_n", "V01", "V02", (33.1, 33.1), (35.8, 35.5), .18, 1.15, [(10.4, 11.0, 34.9), (26.0, 26.9, 34.9)], "frente_terra"),
    ("flanco_no_n", "V02", "V03", (33.1, 33.07), (35.45, 35.45), .18, 1.15, [(4.0, 4.6, 34.75)], "frente_terra"),
    ("cortina_n", "V03", "V04", (33.07, 33.07), (35.5, 35.85), .18, 1.15, [], "frente_terra"),
    ("flanco_ne", "V04", "V05", (33.1, 33.5), (35.85, 36.35), .18, 1.15, [(8.0, 8.7, 35.0)], "frente_terra"),
    ("face_ne", "V05", "V06", (33.5, 33.5), (36.4, 36.25), .18, 1.15, [(5.9, 6.6, 35.0)], "frente_terra"),
    ("ponta_ne", "V06", "V07", (33.5, 33.3), (34.95, 34.95), .16, 1.15, [(6.8, 7.4, 34.1)], "muralha_mar"),
    ("gola_ne", "V07", "V07b", (33.3, 33.3), (34.95, 34.95), .1, 1.15, [], "muralha_mar"),
]
# degrau no topo do parapeito: (metros desde o início do pano, cota daí para a frente)
DEGRAU = {"face_ne": (29.5, 34.95)}
MAGISTRAL = [V[p[1]] for p in PANOS[1:]] + [V["V07b"], V["T0"]]
CONTORNO = pol([V[p[1]] for p in PANOS] + [V["V07b"]])


def comprimento(nome):
    p = next(p for p in PANOS if p[0] == nome)
    return float(np.linalg.norm(V[p[2]] - V[p[1]]))


# Poço do baluarte NE: a boca medida na nuvem (a aérea está desviada 0,5 a 1 m para nordeste, conforme a altura)
POCO = [(20.35, 28.6), (24.7, 27.25), (25.35, 26.75), (25.35, 26.0), (24.0, 21.5), (23.5, 20.6), (22.7, 20.35), (22.0, 20.7), (19.3, 23.1), (19.1, 23.9)]
# Escadinha semicircular que desce da plataforma NE para a porta em arco da gola
ESCADINHA = [(32.35, 19.35), (33.4, 19.55), (34.15, 19.25), (34.5, 18.75), (34.35, 17.6), (33.55, 17.75), (32.35, 18.2)]


# Guaritas: centro, raio do fuste, soleira e direção da porta (graus, 0 = este), na bissetriz do canto do parapeito
GUARITAS = {"NO": ((-38.82, 60.22), 1.15, 35.27, -64), "NE": ((59.48, 30.65), 1.12, 34.12, 204)}


def corte_guarita(k):
    """O que o parapeito deixa livre em cada guarita: o fuste e o corredor da porta. Os muros rematam nas ombreiras (fotos 51 e 52)."""
    c, r, _, porta = GUARITAS[k]
    u = np.array([math.cos(math.radians(porta)), math.sin(math.radians(porta))])
    return circulo(c, r - .08, 36).union(Polygon([np.array(c) + u * a + esq(u) * b for a, b in ((0, -.37), (2.6, -.37), (2.6, .37), (0, .37))]))
