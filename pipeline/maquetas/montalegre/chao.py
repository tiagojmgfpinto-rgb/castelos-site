"""Classes do chão de Montalegre: polígonos em metros da cena, gravados em dados/chao.json.

O que é cada sítio foi traçado à mão sobre o ortofotomapa de 2025 (8 px/m) e sobre as fotografias 10 e 14 (drone, 14 mar. 2020)
retificadas pelo relevo com as câmaras resolvidas. As imagens dizem só o que é cada sítio; nunca entram como textura.

    python pipeline/maquetas/montalegre/chao.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import shapely

AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI.parents[1])]

# caminho calcetado a poente, da vila ao largo (bordo poente pela ortofoto a norte e pela foto 14 a sul)
CAMINHO = [(-42, 49.5), (-50, 31), (-56, 21.5), (-62, 13), (-66, 5), (-70, -4), (-74, -20), (-76, -46), (-67.4, -46), (-67.0, -38), (-65.8, -27), (-63.8, -18), (-61.2, -9), (-58.8, 0),
           (-54.5, 9), (-49.3, 19), (-43.3, 30), (-37.4, 40.0)]
LARGO_SO = [(-76, -45.6), (-66, -46.6), (-57.5, -49.4), (-50, -51.2), (-45, -52.6), (-51, -58), (-60, -72), (-76, -70)]
LARGO_NO = [(-37.4, 40.0), (-36.0, 39.9), (-28.5, 39.6), (-21.2, 38.5), (-17.6, 47.6), (-19, 53), (-43.5, 53), (-42, 49.5)]
# trilho de terra do fim do passadiço à entrada do corredor de aço (ortofoto de 2025)
TRILHO = ([(-14.4, 11.4), (-13.9, 8.6), (-12.9, 5.0), (-11.6, 2.4), (-9.8, 0.7), (-7.6, -0.3)], (0.55, 0.75, 0.85, 1.0, 1.15, 0.8))
# para lá do muro tosco de baixo a encosta tem erva rala e seca, não relva
ENCOSTA = [(18.5, 52), (19.5, 30), (21.5, 16), (24, 8), (26.4, -1), (27.4, -10), (28.2, -22), (29.8, -34), (30.6, -38), (30.6, -46), (28.2, -51.2), (24.6, -54.9), (21.3, -58), (16, -62.3), (13, -65.4),
           (5, -72), (-2, -79), (72, -82), (72, 52)]
QUINTAL = [(-37.4, -49.6), (-31.0, -47.9), (-20.2, -66.2), (-25.0, -68.8), (-34.6, -63.0)]
# pátio: carreiros de terra clara nus (linha, meia largura), lidos na ortofoto de 2025; à volta, relva rala em tufos sobre terra
CARREIROS = [([(-9.6, -4.6), (-8.4, -7.6), (-6.6, -10.8), (-5.7, -13.4)], (1.0, 1.2, 1.3, 1.9)), ([(-5.7, -13.4), (-2.6, -13.2), (1.4, -12.2), (3.8, -11.0), (5.8, -9.4)], (1.9, 0.9, 0.6, 0.55, 0.8)),
             ([(-5.7, -13.4), (-4.3, -17.2), (-2.3, -21.0), (-0.2, -25.9), (2.7, -29.4), (4.6, -31.6), (6.6, -33.9), (8.4, -35.5)], (1.9, 0.9, 0.5, 0.55, 1.0, 0.8, 0.6, 0.7)),
             ([(5.8, -9.4), (7.2, -13.5), (7.7, -19.0), (7.6, -24.5), (7.2, -29.0), (6.6, -33.9)], (0.8, 0.75, 0.7, 0.55, 0.45, 0.5)), ([(-5.7, -13.4), (-7.6, -15.6), (-9.0, -18.0), (-9.3, -20.6)], (1.6, 1.0, 0.7, 0.45)),
             ([(4.6, -31.6), (2.6, -34.6), (1.9, -38.6), (1.7, -40.6)], (0.8, 0.8, 0.7, 0.6))]
# onde a relva do pátio é mais cerrada (fotos 10 e s05): (centro, raio, quanto). Os números negativos são sítios mais pelados
DENSA = [((-14.5, -13.5), 3.4, 0.26), ((-14.0, -20.5), 3.0, 0.26), ((-10.5, -33.5), 4.5, 0.20), ((-4.0, -36.5), 4.0, 0.18), ((8.0, -37.3), 1.9, 0.45), ((-2.0, -8.0), 3.2, 0.12), ((-4.5, -22.0), 2.2, 0.14),
         ((2.5, -17.5), 4.0, -0.02), ((-1.5, -31.0), 3.5, -0.05)]


def desfeito(pol, zona, largura, semente, passo=0.2, manchas=1.0, tam=1.1):
    """Bordo roído e manchas nítidas de uma classe na outra, como a relva a entrar na terra: o sinal da distância ao traçado mais
    ruído, passado outra vez a polígonos."""
    from kit.texturas import fbm
    x0, y0, x1, y1 = zona.bounds
    xs, ys = np.arange(x0, x1, passo), np.arange(y0, y1, passo)
    X, Y = np.meshgrid(xs, ys)
    d = shapely.distance(pol.exterior, shapely.points(X, Y)) * np.where(shapely.contains_xy(pol, X, Y), 1, -1)
    n = (fbm(X.ravel(), Y.ravel(), tam, semente, 3) - 0.5).reshape(X.shape) * 2
    g = (fbm(X.ravel(), Y.ravel(), tam * 4, semente + 9, 2) - 0.5).reshape(X.shape) * 2
    f = np.clip(d / largura, -1.6, 1.0) + manchas * (2.6 * n + 0.9 * g)
    f = np.pad(np.where(shapely.contains_xy(zona.buffer(passo), X, Y), f, -1.0), 1, constant_values=-1.0)   # linha de nível zero: bordo curvo, sem degraus de píxel
    import contourpy
    xs, ys = x0 + passo * np.arange(-1, len(xs) + 1), y0 + passo * np.arange(-1, len(ys) + 1)
    pts, cod = contourpy.contour_generator(xs, ys, f, fill_type="OuterOffset").filled(0.0, 99.0)
    ps = [shapely.Polygon(p[o[0]:o[1]], [p[i:j] for i, j in zip(o[1:-1], o[2:])]).buffer(0) for p, o in zip(pts, cod)]
    ps = [shapely.Polygon(q.exterior, [i for i in q.interiors if shapely.Polygon(i).area > 0.2]) for p in ps for q in shapely.get_parts(p) if q.area > 0.2]
    return shapely.union_all(ps).buffer(-0.03).buffer(0.03).simplify(0.03).intersection(zona)


def tira(pts, r):
    """Faixa de largura variável ao longo de uma linha."""
    return shapely.union_all([shapely.union_all([shapely.Point(a).buffer(ra), shapely.Point(b).buffer(rb)]).convex_hull for a, b, ra, rb in zip(pts[:-1], pts[1:], r[:-1], r[1:])])


def tufos(zona, carreiros, semente=23, passo=0.06):
    """Relva rala do pátio: tufos nítidos de 0,15 a 0,8 m espalhados pela terra, mais cerrados ao pé dos muros e nenhuns nos carreiros."""
    import contourpy
    from kit.texturas import fbm
    x0, y0, x1, y1 = zona.bounds
    xs, ys = np.arange(x0 - passo, x1 + 2 * passo, passo), np.arange(y0 - passo, y1 + 2 * passo, passo)
    X, Y = np.meshgrid(xs, ys)
    P = shapely.points(X, Y)
    ruido = lambda t, k, o: fbm(X.ravel(), Y.ravel(), t, semente + k, o).reshape(X.shape)  # noqa: E731
    n = ruido(0.34, 0, 4) + 0.36 * ruido(1.9, 5, 2)
    dentro = shapely.contains_xy(zona, X, Y)
    n = np.argsort(np.argsort(np.where(dentro, n, -9).ravel())).reshape(X.shape).astype(float)
    n = 1 - (X.size - n) / dentro.sum()                              # posição do ruído, de 0 a 1: o limiar passa a ser a fração coberta
    cobre = 0.33 + 0.42 * np.clip(1 - shapely.distance(zona.exterior, P) / 1.5, 0, 1)
    for c, raio, q in DENSA:
        cobre = cobre + q * np.exp(-((X - c[0]) ** 2 + (Y - c[1]) ** 2) / raio ** 2)
    dc = shapely.distance(carreiros, P)
    cobre = np.minimum(cobre, 0.90) * np.clip(dc / 0.9, 0, 1) ** 0.7
    f = np.where(dentro & (dc > 0.02), n - (1 - cobre), -0.5)
    pts, cod = contourpy.contour_generator(xs, ys, f, fill_type="OuterOffset").filled(0.0, 99.0)
    ps = [shapely.Polygon(p[o[0]:o[1]], [p[i:j] for i, j in zip(o[1:-1], o[2:])]).buffer(0) for p, o in zip(pts, cod)]
    ps = [shapely.Polygon(q.exterior, [i for i in q.interiors if shapely.Polygon(i).area > 0.03]) for p in ps for q in shapely.get_parts(p) if q.area > 0.014]
    return shapely.union_all(ps).simplify(0.022).buffer(0).intersection(zona)


def classes():
    from pecas import planta as PL
    P = lambda p: shapely.Polygon(p).buffer(0)  # noqa: E731
    disco = PL.DISCO
    pts, r = TRILHO
    trilho = shapely.union_all([shapely.MultiPoint([a, b]).convex_hull.buffer((ra + rb) / 2) for a, b, ra, rb in zip(pts[:-1], pts[1:], r[:-1], r[1:])])
    cl = {"lajes": P(LARGO_NO), "calcada": shapely.union_all([P(CAMINHO), P(LARGO_SO), P(QUINTAL)])}
    cl["trilho"] = desfeito(trilho, trilho.buffer(1.2), 0.55, 5, passo=0.15, manchas=0.35, tam=0.8)
    patio = PL.PATIO.buffer(0.3)
    carr = shapely.union_all([tira(*c) for c in CARREIROS]).intersection(patio)
    carr = desfeito(carr, patio, 0.55, 7, passo=0.12, manchas=0.42, tam=0.45)
    cl["patio_relva"] = tufos(patio, carr)
    cl["patio_carreiro"] = carr
    cl["terra"] = patio
    oeste = shapely.Polygon([(-42, 49.5), (-50, 31), (-56, 21.5), (-62, 13), (-66, 5), (-70, -4), (-90, -4), (-90, 60), (-42, 60)])
    cl["encosta"] = shapely.union_all([P(ENCOSTA), oeste])
    feito, out = shapely.Polygon(), {}
    for n in ("lajes", "calcada", "trilho", "patio_carreiro", "patio_relva", "terra", "encosta"):
        out[n] = cl[n].intersection(disco).difference(feito).buffer(0)
        feito = shapely.union_all([feito, out[n]])
    out["relva"] = disco.difference(feito).buffer(0)
    return out


def main():
    cl = classes()
    r = lambda c: [[round(float(x), 2), round(float(y), 2)] for x, y in c.coords]  # noqa: E731
    d = {"nota": __doc__.split("\n\n")[1].replace("\n", " "), "classes": {n: [[r(p.exterior), *[r(i) for i in p.interiors]] for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area > 0.01]
                                                                                 for n, g in cl.items()}}
    (AQUI / "dados" / "chao.json").write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")))
    print({n: round(g.area) for n, g in cl.items()}, round((AQUI / "dados" / "chao.json").stat().st_size / 1e3), "kB")


def ler():
    d = json.loads((AQUI / "dados" / "chao.json").read_text())["classes"]
    return {n: shapely.union_all([shapely.make_valid(shapely.Polygon(p[0], p[1:])) for p in ps]) for n, ps in d.items()}


if __name__ == "__main__":
    main()
