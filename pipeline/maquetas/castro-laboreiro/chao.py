"""Classes do chão da maqueta de Castro Laboreiro -> dados/chao.json, a 25 cm.

1. A cor dos pontos de solo do LiDAR 2025 (dados/cor25.jpg, relevo.py) separa a rocha (cinzenta, clara, sem cor) da
   erva seca (ocre); a altura da vegetação dá o mato; o declive dá as faces de rocha à sombra. Só decide fronteiras: a
   cor da ortofoto não vai para a maqueta.
2. Trilhos traçados à mão sobre a ortofoto de 2025 da DGT (8 px/m), com a largura que lá têm (0,6 a 1,6 m).

    python pipeline/maquetas/castro-laboreiro/chao.py [--ver FICHEIRO.png]
"""
import sys
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))
sys.path.insert(0, str(AQUI))
from kit.solo import _alisar_pol
from kit import chao  # noqa: E402

# (largura, pontos): planta x este, y norte
TRILHOS = [
    # recinto sul: da porta entre recintos à Porta do Sol
    (1.5, [(-3.8, 19.6), (-4.9, 17.4), (-5.5, 15.2), (-4.4, 13.0), (-3.0, 10.1), (-1.5, 6.8), (-0.8, 3.4), (-0.5, -0.6), (-0.8, -4.0), (-0.9, -7.4), (-0.4, -10.8)]),
    (1.1, [(-0.4, -10.8), (0.6, -14.2), (1.4, -17.6), (2.1, -21.0), (3.6, -24.2), (4.9, -27.6), (5.7, -31.0), (6.8, -34.2)]),
    (1.5, [(6.8, -34.2), (7.0, -37.6), (7.0, -41.0), (6.3, -44.0), (4.4, -46.4), (2.0, -48.6), (0.4, -51.0), (0.3, -53.8), (1.6, -56.2), (3.9, -57.6)]),
    (1.0, [(0.3, -52.6), (-2.2, -52.9), (-5.0, -53.3), (-7.6, -54.2), (-10.0, -54.9), (-12.9, -55.0)]),
    # ramo de nascente, ao longo do pano E
    (0.9, [(-0.3, 15.0), (-0.5, 13.4), (-0.6, 11.8), (0.4, 10.6), (2.6, 10.0), (5.0, 8.9), (6.9, 7.6), (7.2, 5.2), (8.0, 2.6), (9.8, 0.4), (12.0, -1.0), (14.2, -2.8)]),
    (1.0, [(14.2, -2.8), (15.0, -5.6), (15.8, -9.0), (16.4, -12.6), (17.0, -16.0), (17.8, -19.0), (18.2, -21.6), (18.9, -24.2)]),
    (1.0, [(18.9, -24.2), (16.6, -25.0), (14.2, -26.4), (12.6, -28.8), (11.4, -31.4), (9.6, -33.6), (7.6, -35.0)]),
    (0.6, [(-5.8, -16.6), (-6.5, -20.4), (-7.4, -23.6), (-8.6, -26.8), (-8.7, -28.6)]),
    # castelo
    (1.4, [(-3.7, 22.4), (-4.2, 25.0), (-4.2, 28.4), (-3.9, 31.6), (-2.9, 34.4), (-1.4, 37.2), (0.2, 39.4)]),
    (1.2, [(-4.2, 25.0), (-6.0, 27.6), (-7.6, 30.4), (-8.4, 33.2), (-9.4, 35.8), (-11.4, 38.0), (-13.2, 39.4), (-13.9, 41.6), (-13.8, 44.6)]),
    (1.3, [(-13.8, 44.6), (-13.3, 48.0), (-13.1, 51.4)]),
    (0.8, [(-12.6, 39.8), (-10.4, 41.4), (-8.4, 43.4), (-6.0, 46.8), (-3.8, 49.8), (-1.2, 52.0), (1.6, 53.0)]),
    (0.8, [(-1.6, 38.4), (-2.6, 41.4), (-3.6, 44.0), (-3.2, 46.2)]),
    (0.8, [(-2.4, 42.6), (0.4, 42.2), (2.6, 41.0)]),
    (0.9, [(-10.2, 49.6), (-8.0, 49.7), (-5.6, 49.9), (-3.8, 50.8)]),
    (0.8, [(-11.6, 64.0), (-11.5, 61.0), (-10.6, 57.8), (-8.0, 58.2), (-5.2, 59.8), (-2.6, 61.2)]),
    (0.8, [(-0.4, 59.4), (1.8, 59.6), (3.6, 60.6), (6.0, 61.0), (7.6, 62.0), (8.6, 59.0), (9.2, 55.6), (11.0, 52.0), (12.8, 48.6), (14.6, 45.0), (15.0, 41.0), (14.8, 36.8)]),
    (0.5, [(-3.6, 31.2), (0.0, 31.1), (4.0, 31.2), (8.6, 31.3), (12.0, 30.2), (15.4, 27.2), (17.6, 25.4)]),
    # de fora, à volta da laje, até à Porta do Sol (condição G19)
    (1.0, [(6.6, -57.6), (8.2, -57.4), (9.9, -57.9), (11.4, -59.0), (12.4, -60.8), (12.5, -62.9), (11.4, -65.2), (9.0, -66.4)]),
    (2.0, [(9.0, -66.4), (6.6, -66.6), (4.9, -68.0)]),
    (1.2, [(4.9, -68.0), (4.2, -70.4), (3.6, -72.8), (1.6, -74.6), (-1.0, -75.6), (-3.4, -77.2), (-6.0, -78.2), (-9.4, -77.8), (-12.0, -76.4)]),
    # subida norte: patamar da Porta da Traição e carreiro da laje (foto 69)
    (1.0, [(-11.3, 67.4), (-10.6, 69.2), (-8.6, 70.8), (-6.0, 72.2), (-3.0, 74.0), (0.0, 75.6), (3.0, 76.6), (5.4, 78.4), (6.4, 81.6), (8.4, 84.6), (10.4, 88.0), (12.0, 91.5)]),
]


def linha(pts):
    """Curva suave pelos pontos (Catmull-Rom), para o carreiro serpentear sem quinas."""
    p = np.asarray(pts, float)
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(p) - 2):
        for t in np.linspace(0, 1, 7)[:-1]:
            a, b, c, d = p[i - 1:i + 3]
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out + [p[-2]])


# a laje corrida diante da porta entre recintos, com o contorno da foto 30 passado ao chão pela câmara da V04
LAJE_PORTA = [(-4.9, 19.65), (-4.75, 17.6), (-4.3, 15.9), (-4.15, 14.0), (-3.5, 13.0), (-2.9, 12.5), (-2.2, 13.5), (-1.5, 15.2), (-0.6, 16.6),
              (-0.3, 17.6), (-0.9, 18.5), (-1.7, 19.65)]
# os dois penedos da Porta do Sol, com o contorno do pé na foto 37 passado ao chão pela câmara da V05
PENEDOS_SOL = [[(5.2, -64.6), (8.4, -64.5), (9.0, -64.1), (9.2, -63.5), (9.7, -62.8), (10.6, -62.1), (11.4, -61.8), (11.6, -61.2), (11.2, -60.2), (9.4, -58.3), (7.6, -57.9), (6.0, -58.4)],
               [(7.0, -56.8), (8.8, -56.6), (10.9, -56.9), (12.6, -57.4), (13.4, -56.8), (13.7, -55.8), (13.7, -54.1), (13.0, -52.6), (11.5, -51.0), (9.9, -51.0), (8.0, -54.4)]]
# terra pisada mais larga nos encontros e diante das portas (ortofoto de 2025): x, y, raio
CLAROS = [(-0.6, -10.6, 0.75), (6.8, -34.2, 0.85), (6.9, -39.0, 0.7), (-3.9, 11.9, 0.7), (-1.3, 6.4, 0.55), (13.9, -2.7, 0.7), (18.6, -23.6, 1.0),
          (0.5, -52.8, 0.8), (3.0, -57.1, 0.6), (7.4, -57.8, 0.6), (8.0, -66.4, 1.0), (5.4, -67.0, 0.9), (-4.2, 25.2, 0.7), (-13.6, 42.5, 0.7),
          (-1.6, 37.4, 0.6), (-3.8, 50.6, 0.5)]


def trilhos():
    """Carreiros pisados: 0,4 a 1,3 m, a alargar e a apertar, com a orla desfeita."""
    from pecas.base import fbm3
    r = np.random.default_rng(12)
    out = []
    for larg, pts in TRILHOS:
        q = linha(pts)
        s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
        fase = r.uniform(0, 50)
        w = np.clip(0.60 * larg * (0.35 + 1.45 * fbm3(s + fase, 0 * s, 0 * s, 5.0, 61, 3)), 0.40, 1.30)
        out += [shapely.LineString(q[i:i + 2]).buffer((w[i] + w[i + 1]) / 4, quad_segs=3) for i in range(len(q) - 1)]
    out += [shapely.Point(x, y).buffer(c) for x, y, c in CLAROS]
    return roer(shapely.union_all(out).simplify(0.04), 0.42, 0.9, 63).buffer(-0.04).buffer(0.04).simplify(0.03).buffer(0)


def roer(g, quanto, onda, semente):
    """Orla desfeita: cada ponto do contorno anda até meio `quanto` (m), com ruído de `onda` metros."""
    from pecas.base import fbm3

    def f(c):
        d = np.stack([fbm3(c[:, 0], c[:, 1], 0 * c[:, 0], onda, s, 3) - 0.5 for s in (semente, semente + 4)], 1)
        return c + 2 * quanto * d
    return shapely.make_valid(shapely.transform(shapely.segmentize(g, 0.3), f)).buffer(0)


def classes():
    from pecas import terreno as T
    from kit.geometria import _arred  # noqa: F401
    A = np.asarray(Image.open(AQUI / "dados" / "cor25.jpg").convert("RGB")).astype(float)[::-1]
    A = ndi.uniform_filter(A, (3, 3, 1))
    lum, rb, vd = A.mean(2), A[..., 0] - A[..., 2], A[..., 1] - (A[..., 0] + A[..., 2]) / 2
    Z = ndi.gaussian_filter(T.Z_BRUTO, 1.0)
    gy, gx = np.gradient(Z, T.PASSO)
    decl = np.degrees(np.arctan(np.hypot(gx, gy)))
    veg = ndi.uniform_filter(np.minimum(T.VEG, 2.0), 5)
    sombra = (A[..., 2] > A[..., 0] + 4) & (lum < 170)
    rocha = (rb < 24) & (lum > 178) & (veg < 0.55) & ~sombra & (vd < 9)
    rocha |= (decl > 50) & (veg < 0.7)
    rocha |= sombra & (decl > 42) & (veg < 0.8)
    mato = (veg > 0.45) | (sombra & (veg > 0.2)) | ((vd > 9) & (rb > 10))
    # 0 erva, 1 mato, 2 rocha
    rot = np.where(rocha, 2, np.where(mato, 1, 0))
    # debaixo dos muros e a leste do castelo a classe vem dos vizinhos: maioria numa janela de 7 células, duas vezes
    for tam in (5, 5, 3):
        v = np.stack([ndi.uniform_filter((rot == k).astype(float), tam) for k in range(3)])
        v[2] *= 1.08
        rot = v.argmax(0)
    # bordos irregulares, como os da erva a entrar na rocha: a máscara é lida com um desvio de até 40 cm
    from pecas.base import fbm3
    i, j = np.mgrid[0:T.N, 0:T.N]
    d = [np.round(3.6 * (fbm3(T.X, T.Y, 0 * T.X, 1.6, s, 3) - 0.5) * 1.6).astype(int) for s in (71, 75)]
    rot = rot[np.clip(i + d[0], 0, T.N - 1), np.clip(j + d[1], 0, T.N - 1)]
    return rot, T


def poligonos(m, xs, passo, minimo):
    """Máscara -> polígonos com os degraus da grelha arredondados."""
    from skimage import measure
    g = ndi.gaussian_filter(np.pad(m.astype(float), 1), 0.9)
    aneis = [shapely.Polygon(np.column_stack([xs[0] + (c[:, 1] - 1) * passo, xs[0] + (c[:, 0] - 1) * passo])).buffer(0)
             for c in measure.find_contours(g, 0.5) if len(c) > 5]
    aneis = sorted([a for a in aneis if a.area > minimo], key=lambda a: -a.area)
    out = shapely.Polygon()
    for a in aneis:
        out = out.symmetric_difference(a)
    out = out.simplify(0.07).buffer(0)
    # dentro e à volta da cerca, onde se vê de perto, mais uma passagem de Chaikin
    zona = shapely.box(-32, -76, 32, 72)
    return shapely.union_all([_alisar_pol(p, 1, 0.012) if p.intersects(zona) and p.area < 4000 else p for p in shapely.get_parts(out)]).buffer(0)


def main():
    rot, T = classes()
    meio = shapely.box(-T.MEIO, -T.MEIO, T.MEIO, T.MEIO)
    rocha = poligonos(rot == 2, T.XS, T.PASSO, 0.8)
    rocha = shapely.union_all([rocha.difference(shapely.box(-6.5, 11.5, 1.5, 19.5)), shapely.Polygon(LAJE_PORTA).intersection(meio),
                               *[shapely.Polygon(q) for q in PENEDOS_SOL]])
    # a erva entra na rocha com a orla roída, não em curva lisa
    perto = shapely.box(-34, -78, 36, 80)
    rocha = shapely.union_all([rocha.difference(perto), roer(rocha.intersection(perto), 0.34, 1.0, 83)]).buffer(0)
    mato = poligonos(rot == 1, T.XS, T.PASSO, 1.5).difference(rocha)
    # dentro da cerca o mato são giestas soltas (peças próprias) sobre a erva; só ficam as manchas grandes
    recinto = shapely.box(-17, -55, 22, 63)
    frente_sol = shapely.box(3, -67, 13.5, -58)   # diante da Porta do Sol é erva (foto 37)
    mato = shapely.union_all([p for p in shapely.get_parts(mato) if (p.area > 25 or not recinto.contains(p)) and not frente_sol.contains(p.centroid)]).buffer(0)
    tri = trilhos()
    # o trilho passa por cima das lajes sem as tapar todas: só come 60 % da largura onde há rocha
    tri = shapely.union_all([tri.difference(rocha), tri.buffer(-0.12).intersection(rocha.difference(shapely.Polygon(LAJE_PORTA)))]).buffer(0)
    tri = shapely.union_all([g for g in shapely.get_parts(tri) if g.area > 0.25])
    rocha = rocha.difference(tri)
    mato = mato.difference(tri)
    limpar = lambda g, a: shapely.union_all([p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area > a]).buffer(0)
    rocha, mato = limpar(rocha, 0.25), limpar(mato, 0.4)
    erva = meio.difference(shapely.union_all([rocha, mato, tri])).buffer(0)
    # lascas de erva entre a rocha e o mato: passam para a rocha
    partes = shapely.get_parts(erva)
    lascas = [p for p in partes if p.area < 0.35 or p.buffer(-0.12).is_empty]
    erva = shapely.union_all([p for p in partes if not (p.area < 0.35 or p.buffer(-0.12).is_empty)]).buffer(0)
    rocha = shapely.union_all([rocha, *lascas]).difference(shapely.union_all([erva, mato, tri])).buffer(0)
    cl = {"erva": erva, "mato": mato, "rocha": rocha, "terra": tri}
    chao.gravar(AQUI / "dados" / "chao.json", cl, {"fonte": "cor, altura e declive da nuvem LiDAR DGT 2025 a 25 cm; trilhos traçados sobre a DGT Ortos2025"})
    for n, g in cl.items():
        print(f"{n:8s} {g.area:9.0f} m²  {len(shapely.get_parts(g)):4d} polígonos")
    if "--ver" in sys.argv:
        im = np.zeros((T.N, T.N, 3), np.uint8)
        for n, c in (("erva", (200, 165, 110)), ("mato", (90, 105, 60)), ("rocha", (150, 150, 155)), ("terra", (235, 225, 205))):
            im[shapely.contains_xy(cl[n], T.X, T.Y)] = c
        Image.fromarray(im[::-1]).resize((1490, 1490), 0).save(sys.argv[sys.argv.index("--ver") + 1])


if __name__ == "__main__":
    main()
