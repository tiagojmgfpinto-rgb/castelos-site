"""Caminhos de terra batida do terrapleno (L11): o caminho de ronda por trás dos parapeitos e a rua do castelo, com o
eixo lido na ortofoto de 2025 (e em G-207 e G-009). São uma classe de chão com aresta nítida, não um desenho pintado."""
import shapely

from . import base as b

EIXOS = [
    ([(84, 203), (100, 200), (120, 187), (140, 174), (160, 162), (180, 152), (190, 149), (197, 151), (203, 157), (208, 164), (215, 169), (225, 171),
      (240, 168.5), (255, 164), (265, 158), (269, 151), (269, 142), (264, 130), (258, 114), (250, 104.5), (240, 101), (225, 102)], 1.5),
    ([(-160, 0), (-140, 45), (-110, 80), (-85, 115), (-65, 150), (-50, 168)], 1.7),
]


def preparar():
    g = shapely.union_all([shapely.LineString(e).segmentize(4).buffer(r, quad_segs=4).simplify(0.1) for e, r in EIXOS])
    # a rua velha e as peças que já lá estão ficam por cima: só se pinta o que é solo natural
    livre = lambda cl: g.intersection(shapely.union_all([cl[k] for k in ("relva", "erva", "mato", "terra") if k in cl]))
    b.CHAO.insert(0, ("saibro", livre))


def construir():
    pass
