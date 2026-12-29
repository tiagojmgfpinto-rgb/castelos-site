"""Plantas da envolvente (só geometria plana, sem Blender): afloramentos e carreiros do pátio, caminho ao pé da cerca,
escadarias, patamares, lago, parque, largo da porta norte e passeio da Porta de Baixo. Tudo de dados/fotogrametria.json;
o que aqui se desenha à mão é o que falta entre as medidas e diz de onde vem."""
import json
import math
from pathlib import Path

import numpy as np
import shapely

MED = json.loads((Path(__file__).resolve().parents[1] / "dados" / "fotogrametria.json").read_text())
EXT = MED["l_exterior"]
BASE_C, BASE_R = (-37.0, -9.0), 72.0
DISCO = shapely.Point(*BASE_C).buffer(BASE_R, 128)


def poli(p):
    return shapely.make_valid(shapely.Polygon(p)).buffer(0)


def faixa(eixo, larguras, passo=0.4):
    """Faixa de largura variável ao longo de um eixo suavizado (Catmull-Rom)."""
    P, L = np.asarray(eixo, float), np.asarray(larguras, float)
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    pts, ls = [], []
    for i in range(1, len(Q) - 2):
        n = max(int(np.linalg.norm(Q[i + 1] - Q[i]) / passo), 2)
        for t in np.linspace(0, 1, n, endpoint=False):
            a, b, c, d = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
            pts.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
            ls.append(L[i - 1] + (L[i] - L[i - 1]) * t)
    pts.append(P[-1])
    ls.append(L[-1])
    return shapely.union_all([shapely.convex_hull(shapely.union_all([shapely.Point(p).buffer(a / 2), shapely.Point(q).buffer(b / 2)]))
                              for p, q, a, b in zip(pts[:-1], pts[1:], ls[:-1], ls[1:])])


def ondular(g, amp=0.18, escala=1.1, semente=3):
    """Bordo natural: cada ponto do contorno desvia-se um pouco (a terra batida e a rocha não têm bordos direitos)."""
    r = np.random.default_rng(semente)
    f = r.uniform(0, 2 * math.pi, (4, 2))

    def desv(c):
        x, y = c[:, 0] / escala, c[:, 1] / escala
        dx = np.sin(1.9 * x + 1.1 * y + f[0, 0]) + 0.6 * np.sin(4.3 * y - 2.2 * x + f[1, 0])
        dy = np.sin(1.4 * y - 1.7 * x + f[2, 0]) + 0.6 * np.sin(3.9 * x + 2.6 * y + f[3, 0])
        return c + amp * np.column_stack([dx, dy]) / 1.6
    return shapely.make_valid(shapely.transform(shapely.segmentize(g, 0.4), desv)).buffer(0)


# ---------------------------------------------------------------- pátio
AFLORAMENTOS = [(a["id"].split()[0], poli(a["poligono"]), a) for a in MED["d_afloramentos"]]
ROCHA = shapely.union_all([p for _, p, _ in AFLORAMENTOS])
_c = {c["id"].split()[0]: c for c in MED["d_carreiros"]}
CARREIROS = ondular(shapely.union_all([faixa(_c["C1"]["eixo"], _c["C1"]["larguras"]), faixa(_c["C2"]["eixo"], _c["C2"]["larguras"]),
                                       poli(_c["C3"]["poligono"]), faixa(_c["C5"]["eixo"], _c["C5"]["larguras"]),
                                       # volta da torre: da frente da escada pelo pé da face ENE até à laje R4 (drone 09)
                                       faixa([[4.4, 9.4], [6.6, 4.9], [7.6, 2.4], [7.4, 0.2]], [1.8, 1.1, 0.9, 0.6]),
                                       # do alargamento da entrada para a face S da torre (drone 14, 09)
                                       faixa([[0.0, -19.4], [2.9, -15.8], [4.3, -12.4], [3.9, -9.8]], [1.6, 1.0, 0.9, 0.6]),
                                       # a terra gasta larga em frente do postigo NE, em leque (V07: lida no chão a 189,9)
                                       poli([[4.0, 27.6], [5.6, 27.8], [6.9, 26.0], [6.8, 24.0], [5.7, 21.8], [4.4, 20.2], [2.4, 19.6], [0.9, 20.4], [0.6, 22.2], [2.2, 24.4], [3.2, 26.1]])]), 0.30, 0.8)
# chão gasto, com a erva rala: o ramal de poente, a orla dos carreiros e das lajes (orto 2025, drone 14)
GASTO = ondular(shapely.union_all([faixa(_c["C4"]["eixo"], _c["C4"]["larguras"]), CARREIROS.buffer(0.7), ROCHA.buffer(0.35),
                                   poli([[-3.5, 9.0], [5.5, 7.5], [6.5, 15.5], [2.0, 19.5], [-3.0, 15.0]])]), 0.3, 1.6, 5)
CISTERNA = poli(list(MED["c_cisterna"]["cantos"].values()) if isinstance(MED["c_cisterna"]["cantos"], dict) else MED["c_cisterna"]["cantos"])

# ---------------------------------------------------------------- norte, nascente
ESC_NE, ESC_NO = EXT["escadaria_NE"], EXT["escadaria_NO"]
LANCOS = {  # nome: (de, para, largura, degraus)
    "NE1": (ESC_NE["lanco1"]["de"], ESC_NE["lanco1"]["para"], 3.5, 13), "NE2": (ESC_NE["lanco2"]["de"], ESC_NE["lanco2"]["para"], 2.6, 10),
    "NE3": (ESC_NE["lanco3"]["de"], ESC_NE["lanco3"]["para"], 3.2, 5),
    "NO1": (ESC_NO["lanco1"]["de"], ESC_NO["lanco1"]["para"], 2.6, 13), "NO2": (ESC_NO["lanco2"]["de"], ESC_NO["lanco2"]["para"], 3.4, 10),
    "NO3": (ESC_NO["lanco3"]["de"], ESC_NO["lanco3"]["para"], 3.4, 5), "NO4": (ESC_NO["lanco4"]["de"], ESC_NO["lanco4"]["para"], 2.8, 14),
    # a que sobe junto à muralha, do passeio de poente para o terreiro (fotografia 81; LiDAR)
    "O1": ([-80.06, 30.01, 178.7], [-76.58, 32.52, 181.2], 1.7, 14),
    # a que desce do parque para a rua, encostada ao muro de suporte (LiDAR, orto 2025)
    "P1": ([-36.2, 52.95, 175.85], [-30.2, 52.95, 179.7], 1.4, 20)}

# muros de suporte: onde o LiDAR dá uma queda a prumo (2 a 5 m em meio metro), o chão faz um degrau por baixo do muro em vez
# de descer em rampa. O lado de cima fica à direita de quem percorre a linha. (linha, altura do muro acima do chão de cima)
SUPORTES = {"parque_O": ([(-71, 57.0), (-67.2, 56.3), (-62, 55.45), (-58, 54.95), (-54, 54.2), (-50, 53.7), (-46, 53.15), (-42, 53.15), (-39, 53.4), (-37.0, 53.2), (-36.75, 51.98), (-30.0, 51.98)], 0.12),
            "parque_E": ([(-30.0, 54.0), (-26, 54.6), (-22, 55.1), (-18, 56.2), (-14, 57.1), (-11.5, 57.9), (-8, 59.2)], 0.12),
            "terreiro_O": ([(-80.75, 30.95), (-77.25, 33.45), (-76.2, 34.15), (-75.2, 34.7), (-74.2, 35.1), (-73.1, 35.45), (-72, 35.7), (-69, 36.0), (-66, 36.6), (-63, 36.7), (-60, 36.8)], 0.70),
            "terreiro": ([(-60, 36.8), (-52, 37.2)], None),            # o muro é o do terreiro (exterior.escadarias)
            "caminho_N": ([(-29.7, 31.7), (-26, 31.7), (-18, 32.5), (-14.5, 33.1)], 0.10)}


def lanco(nome, folga=0.0):
    a, b, larg, _ = LANCOS[nome]
    return shapely.LineString([a[:2], b[:2]]).buffer(larg / 2 + folga, cap_style="flat")


PATAMARES = {"NE1": (poli(ESC_NE["patamar"]["contorno"]), ESC_NE["patamar"]["cota"]),
             "NE2": (shapely.Point(*ESC_NE["patamar2"]["centro"]).buffer(1.9), ESC_NE["patamar2"]["cota"]),
             "NO1": (poli(ESC_NO["patamar1"]["contorno"]), ESC_NO["patamar1"]["cota"]),
             "NO2": (poli(ESC_NO["patamar2"]["contorno"]), ESC_NO["patamar2"]["cota"])}
TERREIRO = (poli(EXT["terreiro_porta_norte"]["contorno"]), EXT["terreiro_porta_norte"]["cota"])
CANTEIRO_NE = poli(ESC_NE["canteiro_no_meio"])
LAGO = shapely.make_valid(shapely.Polygon(EXT["lago"]["contorno"])).buffer(0.6).buffer(-0.6)
CANT_REDONDOS = EXT["parque"]["canteiros_redondos"]
CANT_COMPRIDO = poli(EXT["parque"]["canteiro_comprido"])
INFANTIL = poli(EXT["parque"]["parque_infantil"])
TALUDE_N, TALUDE_NE, TALUDE_E = (poli(EXT["taludes"][k]["contorno"]) for k in ("N", "NE", "E"))


def caminho(cerca):
    """Calçada entre a face de fora da cerca e o contorno medido, da plataforma NO ao mato junto da árvore seca."""
    f = EXT["caminho_ao_pe_da_cerca"]["contorno_fora"]
    dentro = [[24.4, 11.0], [20.5, 5.0], [0.0, 10.0], [-22.0, 18.0], [-30.0, 26.0]]
    g = poli(f + [[18.6, 20.6], [22.4, 15.6], [25.0, 11.2]] + dentro)
    return g.difference(cerca)


# largo da porta norte por dentro: cubos com quadrícula de faixas de laje de c. 2 m (fotografia 85)
LARGO_PN = poli([[-49.8, 29.3], [-42.3, 28.4], [-42.6, 26.4], [-44.8, 9.6], [-45.6, 11.5], [-50.2, 13.0], [-50.0, 19.6], [-49.7, 26.4]])


def quadricula_pn():
    # linhas lidas na V03 (câmara resolvida): as que vão para o arco inclinam-se 0,15 m por metro
    gs = [shapely.LineString([(x + 0.15 * 0.6, 29.2), (x - 0.15 * 6, 22.6), (x - 0.15 * 6 - 0.5, 8.0)]).buffer(0.13) for x in (-49.7, -47.96, -46.29, -44.55, -42.85)]
    gs += [shapely.LineString([(-52, y + 0.25), (-40, y - 0.45)]).buffer(0.13) for y in np.arange(28.5, 9.0, -1.95)]
    return shapely.union_all(gs).intersection(LARGO_PN)


# Porta de Baixo: passeio de lajes à esquerda, com guia (fotografias 71, 72, 68)
# a guia lê-se na V11: da ombreira esquerda do vão para poente
_GUIA = [[-95.9, -14.0], [-96.7, -13.95], [-100.95, -13.33], [-104.9, -12.7], [-107.3, -13.0], [-110.0, -13.4]]
PASSEIO_PB = poli(_GUIA + [[-110.0, 9.0], [-93.4, 9.0], [-90.6, -1.0], [-94.0, -9.9], [-95.0, -11.6]])
RUA_PB = poli(_GUIA + [[-114.0, -40.0], [-101.0, -40.0], [-98.6, -20.0]])
CANTEIRO_PB = poli([[-93.6, -9.0], [-97.6, -9.1], [-98.1, -7.1], [-96.9, -2.0], [-94.8, 5.0], [-93.2, 9.0], [-88.4, 8.0], [-89.9, 1.0], [-92.0, -4.0]])
FLOREIRA_PB = [(-102.7, -7.7), (-103.3, -6.3), (-106.4, -6.5), (-105.9, -8.0), (-102.7, -7.7)]
