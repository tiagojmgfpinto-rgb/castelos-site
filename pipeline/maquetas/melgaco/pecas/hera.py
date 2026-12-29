"""Hera da torre pentagonal: folhas de geometria (sem recorte por alfa) em três ramos, postos por instâncias.
O contorno do manto leu-se na face nascente retificada das fotografias drone/09 (2025) e 55 (2022)."""
import math

import numpy as np
import shapely

from .comum import MED, Malha, Quadro, unit

# (s, cota) na face E, com s a contar do cunhal SE
MANTO = [(0.20, 196.25), (0.60, 196.45), (1.50, 196.80), (2.50, 196.95), (3.40, 197.15), (4.60, 197.20), (5.60, 197.15), (6.15, 196.95),
         (5.95, 196.35), (5.45, 195.55), (4.85, 194.95), (4.70, 194.15), (4.45, 193.25), (4.05, 192.95), (3.55, 193.15), (3.35, 193.75),
         (3.75, 194.25), (3.05, 194.45), (2.95, 193.70), (2.60, 193.00), (2.25, 192.45), (2.10, 192.75), (2.40, 193.95), (1.70, 194.20),
         (0.75, 193.80), (0.45, 194.20), (0.75, 195.00), (0.35, 195.70)]
TUFO = [(2.35, 189.75), (2.95, 190.55), (3.10, 190.40), (2.75, 189.70)]                # o tufo claro a meia altura
FOLHA = np.array([(0, 1.0), (0.34, 0.42), (0.78, 0.42), (0.50, -0.42), (0, -0.30), (-0.50, -0.42), (-0.78, 0.42), (-0.34, 0.42)])
VERDE, CLARO, ESCURO = np.array([0.445, 0.535, 0.225]), np.array([0.66, 0.70, 0.33]), np.array([0.18, 0.215, 0.10])


def _ramo(r, n=30, raio=0.30):
    """Um tapete de folhas pendentes: x ao longo do muro, y para fora, z para cima."""
    m = Malha(["junta"])
    for j in range(n):
        g, q = r.uniform(0, 2 * math.pi), raio * math.sqrt(r.random())
        f = (j + r.random()) / n                                       # as de trás vão para a sombra
        c = np.array([q * math.cos(g), 0.015 + 0.13 * f * (1 - 0.6 * q / raio), q * math.sin(g)])
        t = r.uniform(0.052, 0.088)
        nor = unit(np.array([r.normal(0, 0.45), 1.0, 0.35 + r.normal(0, 0.35)]))
        baixo = np.array([r.normal(0, 0.55), 0, -1.0])
        v = unit(baixo - nor * (baixo @ nor))
        u = np.cross(v, nor)
        P = c + (np.outer(FOLHA[:, 0], u) + np.outer(FOLHA[:, 1], v)) * t
        P[[2, 6]] += nor * t * 0.18                                    # dobrada pela nervura
        k = ESCURO * (1 - f) + (VERDE * (1 - f) + CLARO * f if r.random() < 0.45 else VERDE) * f
        m.juntar(P, nor, (0, 0), k * r.uniform(0.82, 1.2), [(0, 1, 4), (1, 2, 3), (1, 3, 4), (0, 4, 7), (7, 5, 6), (7, 4, 5)], "junta")
    return m


def _semear(r, pol, passo):
    """Pontos bem espalhados dentro do contorno."""
    x0, y0, x1, y1 = pol.bounds
    out = []
    for _ in range(int(14 * pol.area / passo ** 2)):
        p = np.array([r.uniform(x0, x1), r.uniform(y0, y1)])
        if pol.contains(shapely.Point(p)) and all(np.hypot(*(p - o)) > passo for o in out):
            out.append(p)
    return out


def hera(MATS, pai):
    import bpy
    from mathutils import Matrix
    cun = MED["f_pentagonal"]["cunhais"]
    q = Quadro(cun["SE"], cun["NE"])
    r = np.random.default_rng(1400)
    malhas = []
    for i in range(3):
        m = _ramo(r)
        m.CHAO = None                                                  # modelo na origem, fora do sítio
        ob = m.objeto(f"hera_ramo{i}", MATS, "torres_cerca", pai)
        malhas.append(ob.data)
        bpy.data.objects.remove(ob)
    n = 0
    base = Matrix(((q.t[0], q.n[0], 0), (q.t[1], q.n[1], 0), (0, 0, 1))).to_4x4()
    for pol, passo, esc in ((shapely.Polygon(MANTO).buffer(-0.12), 0.215, (0.8, 1.2)), (shapely.Polygon(TUFO), 0.2, (0.45, 0.7))):
        for s, z in _semear(r, pol, passo):
            ob = bpy.data.objects.new(f"Vegetacao_hera_{n}", malhas[int(r.integers(3))])
            bpy.context.scene.collection.objects.link(ob)
            roda = Matrix.Rotation(r.normal(0, 0.5), 4, "Y")
            ob.matrix_world = Matrix.Translation((*(q.a + q.t * s + q.n * 0.01), z)) @ base @ roda @ Matrix.Scale(r.uniform(*esc), 4)
            ob["elemento"] = "torres_cerca"
            ob.parent = pai
            n += 1
    return {"ramos": n, "triangulos_por_ramo": 30 * 6}
