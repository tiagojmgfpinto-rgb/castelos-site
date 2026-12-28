"""Planta dos muros: junta as tabelas medidas (dados/tracado.json) em estações (fora x, y, dentro x, y, topo).

Fora fica à direita de quem anda. Onde a tabela traz retornos da face ou pedra em falta (assinalados nas notas da
fotogrametria) usam-se as linhas vizinhas.
"""
import json
from pathlib import Path

import numpy as np
import shapely

T = json.loads((Path(__file__).resolve().parents[1] / "dados" / "tracado.json").read_text())


def _linhas(nome, fora_de=()):
    return [(*r["fora"], *r["dentro"], r["topo"], r["topo_dentro"], r["s"]) for r in T[nome] if r["s"] not in fora_de]


def _alisar(a, k=3):
    """Média móvel das bordas (a margem da medida em planta é de 0,3 m); as pontas ficam."""
    a = np.array(a, float)
    b = a.copy()
    for i in range(1, len(a) - 1):
        b[i, :4] = 0.25 * a[i - 1, :4] + 0.5 * a[i, :4] + 0.25 * a[i + 1, :4]
    return b


# ------------------------------------------------------------- pano E da cerca, com o retorno S até ao penedo
_c = [(x[0], x[1], x[2], x[3], x[5]) for x in _linhas("cerca_e", fora_de=(0.0, 30.0))]
_c = _alisar(_c)
# o pano entra 1,3 m no penedo, para não se ver vazio na junta
PONTA_S = [(-7.9, -70.1, -7.9, -67.8, 20.75), (-6.75, -70.1, -6.75, -67.8, 20.75), (-6.7, -70.1, -6.7, -67.8, 21.2), (-4.0, -70.15, -4.0, -67.75, 21.2), (0.1, -70.3, -1.6, -67.7, 21.15)]
CERCA_E = np.vstack([PONTA_S, _c])
# a linha y = 17,3 é a última da cerca; o muro entre recintos encosta a y = 21
_e = [(x[0], x[1], x[2], x[3], x[4]) for x in _linhas("castelo_e", fora_de=(0.0, 2.0, 10.0))]
for i, q in enumerate(_e):        # a copa tapa o pano entre y = 29 e y = 33: topo interpolado
    if q[1] < 30:
        _e[i] = (*q[:4], min(q[4], 28.0))
_e = [(22.2, 20.5, 20.0, 20.3, 26.9), (21.7, 23.0, 19.5, 22.7, 27.3)] + _e
_e = _alisar(_e)
_e[-1] = (17.4, 52.9, 15.1, 52.7, 30.6)
CASTELO_E = np.vstack([CERCA_E[-1], _e])

# ------------------------------------------------------------- muro estreito, bico e canto NE
ESTREITO = np.array([(17.35, 52.9, 16.7, 52.9, 31.2), (17.05, 55.0, 16.4, 55.0, 31.3), (17.13, 56.2, 16.38, 56.4, 31.35), (17.72, 57.5, 16.6, 57.8, 31.35),
                     (19.05, 59.25, 17.95, 59.25, 31.4), (17.1, 61.2, 16.6, 60.7, 31.1), (15.7, 62.7, 15.2, 62.2, 31.0),
                     (14.5, 64.1, 14.0, 63.8, 30.8), (13.4, 65.8, 12.9, 65.5, 30.9), (12.8, 67.6, 12.15, 67.4, 30.9),
                     (12.55, 68.9, 11.75, 68.8, 30.9)])

# o pano largo e o muro estreito são um só muro na face de fora: feitos em separado ficava uma costura de alto a baixo
CASTELO_E_TODO = np.vstack([CASTELO_E, ESTREITO + np.array([[0.0, 0.03, 0.0, 0.03, 0.0]] + [[0.0] * 5] * (len(ESTREITO) - 1))])

# ------------------------------------------------------------- pano N, de E para O (fora = N)
RESTO_N = np.array([(9.4, 68.6, 9.4, 67.7, 31.85), (8.1, 68.6, 8.1, 67.6, 31.7)])
PANO_N = np.array([(7.75, 68.65, 7.75, 67.6, 32.9), (6.0, 68.65, 6.0, 67.6, 32.95), (5.9, 68.65, 5.9, 67.6, 33.35),
                   (3.75, 68.65, 4.75, 67.6, 33.35), (2.7, 65.4, 3.7, 64.4, 33.9), (0.0, 65.4, 0.0, 64.4, 33.9),
                   (-3.3, 65.35, -3.3, 64.4, 33.8), (-3.4, 65.35, -3.4, 64.4, 33.1), (-4.4, 65.4, -4.4, 64.45, 33.0),
                   (-5.0, 65.5, -5.0, 64.55, 32.3), (-6.0, 65.7, -6.0, 64.75, 31.8), (-7.0, 66.0, -7.0, 65.05, 31.0),
                   (-8.0, 66.3, -8.0, 65.3, 30.4), (-9.0, 66.4, -9.0, 65.4, 30.0)])
# corpo da Porta da Traição e pano O (fora = N e depois O)
TRAICAO_O = np.array([(-7.3, 66.75, -7.3, 64.35, 28.9), (-9.5, 66.85, -9.5, 64.4, 28.85), (-9.7, 66.87, -9.7, 64.4, 28.65),
                      (-11.15, 66.93, -11.05, 64.4, 28.6), (-11.2, 66.93, -11.1, 64.4, 28.25), (-11.75, 66.95, -11.6, 64.4, 28.25), (-11.85, 66.95, -11.7, 64.4, 27.75), (-13.45, 67.0, -12.1, 64.4, 27.7),
                      (-13.5, 64.5, -12.1, 64.2, 27.3), (-13.55, 62.5, -12.1, 62.5, 26.85), (-13.6, 60.5, -12.1, 60.5, 26.85),
                      (-13.7, 58.5, -12.1, 58.5, 26.9), (-13.8, 56.5, -12.15, 56.5, 26.95), (-13.9, 54.5, -12.2, 54.5, 27.3),
                      (-14.0, 52.6, -12.3, 52.6, 27.7)])

# ------------------------------------------------------------- muro entre recintos, de O para E (fora = S)
# patamares horizontais (x, cota) medidos no LiDAR e na foto 59 (condição G12): degraus em 9,4; 11; 12,4; 13,5; 15,5 e 17
_pat = [(-10.4, -6.75, 32.25), (-6.75, -0.75, 32.6), (-0.75, 3.7, 32.25), (3.7, 6.75, 31.9), (6.75, 7.4, 31.45), (7.4, 9.15, 31.02),
        (9.15, 9.65, 30.66), (9.65, 10.7, 30.3), (10.7, 11.25, 29.9), (11.25, 12.4, 29.5), (12.4, 13.5, 29.05), (13.5, 15.5, 28.65),
        (15.5, 16.9, 28.28), (16.9, 17.35, 27.95), (17.35, 18.5, 27.62), (18.5, 20.1, 27.25)]
_cr = [q for a, b, z in _pat for q in ((a + 0.004, z), (b - 0.004, z))]
NIVEIS_RECINTOS = sorted({z for *_, z in _pat})
_m = np.array([(*r["fora"], *r["dentro"]) for r in T["muro_recintos"]])
_m = np.vstack([[-10.4, 19.6, -10.4, 21.55], _m, [20.4, 20.9, 20.0, 23.1]])
_xm = _m[:, 0]
_suave = lambda k: np.convolve(np.pad(_m[:, k], 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
RECINTOS = np.array([(x, np.interp(x, _xm, _suave(1)), x, np.interp(x, _m[:, 2], _suave(3)), z) for x, z in _cr])

# ------------------------------------------------------------- muro exterior alto, em cima do pano E
_a = np.array(T["muro_alto"])
_fora = np.array([(x[0], x[1]) for x in CERCA_E])
_ln = shapely.LineString(_fora[2:])


def _muro_alto():
    out = []
    for x, y, z in _a:
        s = _ln.project(shapely.Point(x, y))
        p, q = (np.array(_ln.interpolate(s + d).coords[0]) for d in (-0.3, 0.3))
        t = (q - p) / np.linalg.norm(q - p)
        n = np.array([t[1], -t[0]])
        c = np.array(_ln.interpolate(s).coords[0])
        out.append((*(c - n * 0.02), *(c - n * 1.02), z))
    return np.array(out)


MURO_ALTO = _muro_alto()

# ------------------------------------------------------------- troços poentes provados (fora = S e depois O)


def faixa(pts, larg, tras=0.5):
    """Estações a partir de uma linha do meio; larg: espessura."""
    p = np.asarray(pts, float)
    out = []
    for i in range(len(p)):
        ts = [(p[j + 1, :2] - p[j, :2]) / np.linalg.norm(p[j + 1, :2] - p[j, :2]) for j in (i - 1, i) if 0 <= j < len(p) - 1]
        n = sum(np.array([t[1], -t[0]]) for t in ts)
        n = n / (n @ n / len(ts))
        out.append((*(p[i, :2] + n * larg * tras), *(p[i, :2] - n * larg * (1 - tras)), p[i, 2]))
    return np.array(out)


POENTE = faixa(T["troco_a"][:-1] + [[-16.25, -29.05, 18.1]] + T["troco_b"][1:-1], 0.85)
PONTA_O = np.array([(-23.2, -69.4, -22.9, -68.2, 17.0), (-22.0, -69.7, -22.0, -68.5, 17.4), (-20.0, -69.9, -20.0, -68.7, 18.4),
                    (-18.0, -70.0, -18.0, -68.8, 18.8), (-16.0, -70.1, -16.0, -68.8, 19.4), (-14.0, -70.15, -14.0, -68.8, 20.4),
                    (-12.6, -70.15, -12.6, -68.8, 20.6)])

# ------------------------------------------------------------- alicerces e muros baixos (linha do meio, espessura)
ALICERCES = {
    "ne": ([(10.45, 23.2, 28.75), (10.1, 26.0, 28.7), (9.75, 28.7, 28.45)], 0.95),
    "ne_braco": ([(9.4, 28.75, 28.55), (12.0, 28.35, 28.4), (14.2, 28.0, 28.05)], 0.8),
    "no": ([(-12.2, 23.0, 30.2), (-13.1, 25.6, 30.25), (-14.2, 28.7, 30.1)], 1.35),
    "no_degrau": ([(-9.0, 29.6, 30.5), (-10.5, 29.5, 30.5), (-12.2, 29.35, 30.45)], 0.7),
    "no_nascente": ([(-7.0, 24.0, 30.0), (-7.7, 26.5, 30.15), (-8.7, 29.0, 30.4)], 0.6),
    "s": ([(17.4, -3.6, 0), (17.3, 0.0, 0), (17.2, 3.4, 0)], 0.75),
    "s_travessao_a": ([(17.5, -2.0, 0), (20.6, -1.9, 0)], 0.7),
    "s_travessao_b": ([(17.4, 3.2, 0), (20.3, 3.4, 0)], 0.7),
}

# ------------------------------------------------------------- capela (fora à direita: contra os ponteiros do relógio)
CAPELA = np.array([(7.0, 9.0), (12.55, 9.4), (12.1, 14.75), (6.75, 14.35)])
_ci = np.array([(8.0, 10.05), (11.5, 10.3), (11.1, 13.65), (7.8, 13.35)])
CAPELA_TAB = np.array([(9.0, 14.52, 9.0, 13.45, 27.2), (8.3, 14.47, 8.3, 13.39, 27.2), (8.2, 14.47, 8.2, 13.39, 26.75),
                       (*CAPELA[3], *_ci[3], 26.75), (*CAPELA[0], *_ci[0], 26.75), (*CAPELA[1], *_ci[1], 26.65),
                       (*CAPELA[2], *_ci[2], 26.75), (10.05, 14.6, 10.05, 13.55, 26.75)])


def poligono(tab):
    t = np.asarray(tab)
    return shapely.make_valid(shapely.Polygon(np.vstack([t[:, :2], t[::-1, 2:4]]))).buffer(0)


MUROS = {"cerca_e": CERCA_E, "castelo_e": CASTELO_E, "estreito": ESTREITO, "traicao_o": TRAICAO_O, "recintos": RECINTOS,
         "poente": POENTE, "ponta_o": PONTA_O}
MARCO = np.array([3.0, 44.5])   # como na 0.10.2 (não muda)
MARCO_BASE, MARCO_TOPO = 35.5, 37.5
TANQUES = [dict(pol=[(4.2, 57.6), (5.4, 56.2), (7.0, 56.5), (7.2, 58.4), (6.6, 59.8), (4.5, 59.6)], agua=30.0, bordo=30.55),
           dict(pol=[(0.3, 55.1), (2.3, 55.0), (2.35, 56.2), (0.4, 56.35)], agua=29.45, bordo=29.75)]
ARVORE = dict(x=16.0, y=30.4, topo=34.4, raio=3.5)
