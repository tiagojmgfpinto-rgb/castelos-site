"""Classes do chão da maqueta de Peniche -> dados/chao.json (método "metro a metro", novembro de 2026).

Em Peniche a proposta genérica do kit não serve: a fortaleza inteira vem como edifício (classe 6) na nuvem de pontos
(os terraplenos, os adarves e os pátios são o topo das plataformas), o mar não tem pontos e a cor por cima dele é
uma interpolação, e o chão é quase todo claro (calcário, saibro, lajes). Por isso a proposta é feita aqui, a 0,5 m:

1. Proposta pela cor da nuvem de pontos (dados/orto.jpg), pela textura (desvio local da luminância) e pelo declive:
   - mar: o MDT abaixo do nível (0,4 m) em manchas grandes, como AGUA em construir.py -> "agua";
   - verde -> relva; castanho-amarelado (a erva seca dos terraplenos e dos fossos) -> erva;
   - claro e áspero (blocos, penedos) ou a pique, fora das plataformas -> rocha (o calcário da arriba);
   - claro e liso -> saibro (o terreiro do Campo da República e os largos de terra);
   - debaixo das casas da vila (classe 6 fora das plataformas) fica a classe vizinha; no topo das plataformas (os
     terraplenos e os pátios da fortaleza) fica a classe da cor.
2. Correções à mão (lista CORRECOES, por ordem; cada uma manda sobre as anteriores):
   - os pátios, as ruas e os adarves da fortaleza (áreas pedonais do OSM) e a praça: o chão não verde é lajeado;
   - os relvados do OSM dentro da fortaleza: o claro passa a erva (a relva seca e rapada dos baluartes);
   - as ruas e estradas de fora: asfalto, com o traçado do OSM assente na faixa cinzenta e a largura da classe;
   - os passeios e largos da vila (o claro até 10 m das casas do OSM, fora da fortaleza) são calçada;
   - o mar no fim (debaixo do plano de água).

    python pipeline/maquetas/peniche/chao.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))
from kit import chao  # noqa: E402

CFG = json.loads((AQUI.parents[2] / "src" / "data" / "maquetas" / "peniche.json").read_text())
F = json.loads((AQUI / "dados" / "fontes.json").read_text())
PLAT = json.loads((AQUI / "dados" / "plataformas.json").read_text())
LAT0, LON0 = CFG["origem"]["lat"], CFG["origem"]["lon"]
KX = 111320 * math.cos(math.radians(LAT0))
KY = 110574
NIVEL = 0.4  # o mesmo de construir.py
CONTORNO = shapely.Point(-22.0, -6.0).buffer(190.0, quad_segs=60)  # base redonda, a mesma de pecas/base.py
FORTIM = shapely.Point(-10.5, -62.2).buffer(12.5)  # o Fortim Redondo (FORTIM em construir.py, com 0,5 m de folga)


def ll(c):
    return np.array([(c[0] - LON0) * KX, (c[1] - LAT0) * KY])  # CENTRO = (0, 0), como em pecas/base.py


def geom(f):
    g = f["geometria"]
    if g["type"] == "Polygon":
        return shapely.Polygon([ll(c) for c in g["coordinates"][0]]).buffer(0)
    if g["type"] == "LineString":
        return shapely.LineString([ll(c) for c in g["coordinates"]])
    return None


PLATAFORMAS = shapely.union_all([shapely.Polygon(p["contorno"], p["buracos"]).buffer(0) for p in PLAT["plataformas"]]
                                + [FORTIM])
# a fortaleza: as plataformas e o que fica entre elas (pátios), pelo contorno das muralhas do OSM
_cw = [geom(f) for f in F["infraestrutura"] if f["classe"] == "city_wall" and f["geometria"]["type"] == "Polygon"]
FORTALEZA = shapely.union_all(_cw + [PLATAFORMAS]) if _cw else PLATAFORMAS
PEDONAL = shapely.union_all([geom(f) for f in F["usos"] if f["classe"] in ("pedestrian", "plaza")
                             and f["geometria"]["type"] == "Polygon"])
RELVADOS_OSM = shapely.union_all([geom(f) for f in F["usos"] if f["classe"] in ("grass", "meadow", "greenfield", "park",
                                                                               "garden", "flowerbed")
                                  and f["geometria"]["type"] == "Polygon"])
URBANO = shapely.union_all([geom(f).buffer(10.0) for f in F["edificios"]
                            if f["geometria"]["type"] == "Polygon"]).difference(FORTALEZA.buffer(3.0))
LARGURA = {"secondary": 8.0, "tertiary": 7.0, "unclassified": 6.0, "residential": 6.0, "service": 4.5}
# traçado à mão sobre a ortofoto de 2025 (as linhas são as de pecas/tracado.py)
ESPLANADA = shapely.Polygon([(-157.0, 39.0), (-83.6, 60.0), (-87.6, 85.0), (-66.4, 74.0), (-35.8, 139.0), (8.0, 114.0), (37.6, 97.4),
                             (79.0, 121.0), (70, 135), (55, 175), (-30, 178), (-38, 158), (-145, 66), (-162, 47)])
PASSEIO = shapely.LineString([(-26, 176), (-40, 160), (-145, 66)]).buffer(2.6, cap_style="flat")
FOSSO_SECO = shapely.Polygon([(-171.5, -34.5), (-131.6, 4.5), (-157.0, 39.0), (-83.6, 60.0), (-87.6, 85.0), (-66.4, 74.0), (-35.8, 139.0),
                              (8.0, 114.0), (31.6, 95.0), (25.8, 76.2), (-24.9, 104.6), (-44.9, 62.5), (-32.8, 47.6), (-64.4, 19.4),
                              (-79.3, 36.0), (-121.2, 23.5), (-104.3, 0.7), (-147.6, -34.8), (-160, -42)])
# por fora das muralhas do mar só há rocha e mato: nada de lajes nem saibro na arriba
ARRIBA = shapely.Polygon([(-230, -30), (-171.5, -34.5), (-160, -42), (-147.6, -35.5), (-130.5, -38.0), (-110.9, -24.0), (-99.5, -16.8), (-66, -20.5), (-62, -28),
                          (-22, -57.5), (-23, -68), (-14, -76.5), (-5, -76), (3.2, -66), (2.5, -55), (12, -46), (47, 8), (55, 18), (66, 28), (78, 33), (100, 24), (105, 0), (103, -7),
                          (122, -13), (156, 60), (108, 77), (103, 77), (69, 74), (62, 45), (96, 40), (97, 60), (149, 59.5), (170, 80), (230, 80), (230, -260), (-230, -260)]).buffer(0)
TERRAPLENOS = shapely.union_all([
    shapely.Polygon([(-99.5, -16), (-110.9, -23.2), (-130.5, -37.3), (-147.6, -34.8), (-117.3, -4.8), (-104.3, 0.7), (-121.2, 23.5),
                     (-79.3, 36), (-64.4, 19.4), (-32.8, 47.6), (-22, 52), (-36, 18.6), (-50, 14), (-60, 7.3), (-73.7, 10), (-84.5, 21.2),
                     (-99, 15.6), (-93.4, 7.4), (-92, -3), (-98, -12)]),
    shapely.Polygon([(-35.3, 52.2), (-44.9, 62.5), (-24.9, 104.6), (25.8, 76.2), (20.1, 59), (11.2, 64.2), (-14.3, 88.3), (-26.3, 56.8)])])
NOMES = ["agua", "relva", "erva", "rocha", "saibro", "mato"]
_CACHE = {}


def raster():
    """Proposta a 0,5 m: (rótulos, xs, ys, passo)."""
    if "r" in _CACHE:
        return _CACHE["r"]
    lid = np.load(AQUI / "dados" / "lidar.npz")
    xs, ys, passo = chao.grelha(lid)
    mdt, mds, cls = lid["mdt"] / 100.0 + float(lid["base"]), lid["mds"] / 100.0 + float(lid["base"]), lid["classe"]
    o = chao._orto(AQUI, len(xs), len(ys))
    lum, sat = o.mean(2), o.max(2) - o.min(2)
    verde = o[..., 1] - (o[..., 0] + o[..., 2]) / 2
    quente = o[..., 0] - o[..., 2]
    aspero = np.sqrt(np.maximum(ndi.uniform_filter(lum ** 2, 5) - ndi.uniform_filter(lum, 5) ** 2, 0))
    gy, gx = np.gradient(mdt, passo)
    decl = np.degrees(np.arctan(np.hypot(gx, gy)))
    X, Y = np.meshgrid(xs, ys)
    plat = shapely.contains_xy(PLATAFORMAS, X, Y)
    # mar: como AGUA em construir.py
    ag = mdt < NIVEL
    lab, k = ndi.label(ag)
    tam = ndi.sum(np.ones_like(lab), lab, np.arange(1, k + 1)) * passo * passo
    agua = np.isin(lab, np.nonzero(tam > 150)[0] + 1)
    ix = {n: i for i, n in enumerate(NOMES)}
    lum_s, asp_s = ndi.uniform_filter(lum, 5), ndi.uniform_filter(aspero, 5)
    rot = np.full(lum.shape, ix["saibro"])
    # a erva seca é mais escura e quente do que o calcário, as lajes e o saibro (que passam de 0,7)
    rot[(lum_s < 0.64) & (ndi.uniform_filter(quente, 5) > 0.03)] = ix["erva"]
    rot[verde > 0.02] = ix["relva"]
    # o calcário áspero só na faixa da costa (até 45 m do mar): no terreiro, as manchas ásperas são saibro remexido
    costa = ndi.distance_transform_edt(~agua) * passo < 45.0
    rocha = ((asp_s > 0.07) & (lum_s > 0.6) & (verde < 0.02) & costa) | (decl > 45)
    rot[rocha & ~plat] = ix["rocha"]
    copa = (cls >= 3) & (cls <= 5) & (mds - mdt > 1.2)
    rot[copa] = ix["mato"]
    casa = (cls == 6) & ~plat
    if casa.any():
        _, (ri, ci) = ndi.distance_transform_edt(casa, return_indices=True)
        rot = rot[ri, ci]
    rot = chao.maioria(rot, len(NOMES), raio=2)
    rot = chao.maioria(rot, len(NOMES), raio=1)
    rot[agua] = ix["agua"]
    _CACHE["r"] = (rot, xs, ys, passo, agua)
    return _CACHE["r"]


def proposta():
    rot, xs, ys, passo, _ = raster()
    return chao.raster_para_poligonos(rot, xs[0], ys[0], passo, NOMES, area_min=12.0, simplificar=0.4, alisar=0.6)


def mar():
    rot, xs, ys, passo, agua = raster()
    g = chao.raster_para_poligonos(np.where(agua, 0, -1), xs[0], ys[0], passo, ["agua"], area_min=50.0)
    return g.get("agua", shapely.Polygon())


def estradas():
    if "e" in _CACHE:
        return _CACHE["e"]
    fs = []
    for f in F["caminhos"]:
        if f["classe"] not in LARGURA or f["geometria"]["type"] != "LineString":
            continue
        for g in shapely.get_parts(geom(f).intersection(CONTORNO).difference(FORTALEZA)):
            if g.geom_type == "LineString" and g.length >= 8:
                # em Peniche o traçado do OSM assenta bem nas ruas (verificado na ortoimagem) e o chão é quase todo
                # claro: alinhar pela cor desviava-o; fica como está
                fs.append(g.buffer(LARGURA[f["classe"]] / 2, cap_style="flat"))
    _CACHE["e"] = shapely.union_all(fs).difference(FORTALEZA.buffer(1.0)) if fs else shapely.Polygon()
    return _CACHE["e"]


def asfalto(cl):
    return chao.pela_classe(estradas(), "saibro", "erva", "rocha")(cl)


def natural():
    """Zonas de solo natural: a ponta poente, o fosso seco, a crista das arribas e o fosso da ponte. Fora das muralhas, dos
    muros e do passadiço (por baixo deles fica erva)."""
    import ast
    src = ast.parse((AQUI / "pecas" / "tracado.py").read_text())
    env = {"np": np}
    exec(compile(src, "tracado", "exec"), env)
    muros = [shapely.LineString([p[:2] for p in w["pts"]]).buffer(1.3) for w in env["MURALHAS"]]
    muros += [shapely.LineString(g).buffer(1.0) for g in env["GLACIS"]] + [shapely.LineString(env["PASSADICO"]).buffer(2.4)]
    poente = shapely.box(-230, -120, -83, 70).difference(ESPLANADA)
    z = shapely.union_all([poente, FOSSO_SECO, ARRIBA, shapely.Polygon([(35, 72), (30, 58), (62, 47), (70, 74), (62, 79), (50, 78)])])
    return z.difference(shapely.union_all(muros + [TERRAPLENOS.buffer(0.5), PLATAFORMAS])).intersection(CONTORNO)


def lajes():
    """Afloramentos de laje calcária, pela ortofoto de 2025 a 25 cm: claros, pouco saturados, ou bem mais claros do que o
    chão a 4 m em volta (a sombra e a erva ficam de fora)."""
    from PIL import Image
    o = np.asarray(Image.open(AQUI / "dados" / "orto2025.jpg").convert("RGB"), float)[::-1] / 255
    lum, sat = ndi.gaussian_filter(o.mean(2), 1.2), o.max(2) - o.min(2)
    loc = ndi.gaussian_filter(lum, 16)
    m = ((lum > 0.60) | ((lum > loc + 0.045) & (lum > 0.52))) & (ndi.gaussian_filter(sat, 2) < 0.155)
    g = chao.raster_para_poligonos(np.where(m, 0, -1), -270 + 0.125, -215 + 0.125, 0.25, ["rocha"], area_min=1.6, simplificar=0.16, alisar=0.18)["rocha"]
    g = g.intersection(natural())
    return shapely.union_all([p for p in shapely.get_parts(g) if p.area > 1.2])


CORRECOES = [
    ("lajeado", chao.pela_classe(PEDONAL, "saibro", "rocha", "erva"),
     "pátios, ruas e adarves da fortaleza (áreas pedonais do OSM) e a praça: o chão sem verde é lajeado de calcário"),
    ("erva", chao.pela_classe(RELVADOS_OSM.intersection(FORTALEZA), "saibro", "rocha"),
     "relvados do OSM nos baluartes: o claro é a erva seca e rapada"),
    ("asfalto", asfalto,
     "ruas e estradas de fora da fortaleza: o traçado do OSM assente na faixa cinzenta da ortoimagem, com a largura "
     "da classe"),
    ("calcada", chao.pela_classe(URBANO, "saibro", "rocha"),
     "passeios e largos da vila: o chão claro até 10 m das casas, fora da fortaleza, é calçada"),
    ("asfalto", lambda cl: chao.pela_cor(AQUI, URBANO.difference(FORTALEZA.buffer(12.0)).difference(mar().buffer(15.0)), lum_min=0.40, lum_max=0.70, sat_max=0.06, verde_max=0.01,
                                          fechar=4, abrir=3, area_min=60.0, alisar=1.0),
     "parques de estacionamento e ruas da vila sem traçado no OSM: o cinzento médio (os carros ficam por baixo)"),
    ("saibro", chao.pela_classe(ESPLANADA, "erva", "relva", "rocha", "asfalto", "calcada", "mato"),
     "Campo da República: a esplanada clara em seta, toda de saibro (ortofoto 2025; os carrosséis da feira não contam)"),
    ("lajeado", PASSEIO, "o passeio claro que atravessa a esplanada e liga ao passadiço"),
    ("erva", chao.pela_classe(FOSSO_SECO, "saibro", "asfalto", "calcada", "mato"), "o fosso seco: erva rasteira e laje, nunca saibro"),
    ("erva", chao.pela_classe(TERRAPLENOS, "saibro", "rocha", "lajeado", "mato", "relva"),
     "os terraplenos dos baluartes poente e norte são de erva seca"),
    ("lajeado", chao.pela_classe(shapely.Point(36, 11).buffer(9), "relva", "erva", "mato"), "a sombra da palmeira e do memorial na praça não é relva"),
    ("erva", chao.pela_classe(shapely.Polygon([(35, 72), (30, 58), (62, 47), (70, 74), (62, 79), (50, 78)]), "saibro", "asfalto", "calcada", "lajeado"),
     "o fundo do fosso a poente da ponte é erva seca (c34)"),
    ("rocha", chao.pela_classe(ARRIBA, "saibro", "lajeado", "calcada", "asfalto"), "por fora das muralhas do lado do mar o claro é o calcário da arriba"),
    ("erva", chao.pela_classe(natural(), "saibro", "rocha", "lajeado", "calcada", "relva"), "solo natural: erva e terra com o desenho da ortofoto"),
    ("rocha", lajes(), "afloramentos de laje calcária da ortofoto de 2025, um a um"),
    ("agua", mar(), "o mar (o MDT abaixo de 0,4 m em manchas grandes), debaixo do plano de água"),
]


def main():
    cl = chao.aplicar(proposta(), CORRECOES, CONTORNO)
    chao.gravar(AQUI / "dados" / "chao.json", cl, {"fonte": "cor e textura do LiDAR DGT 2024 + classes e MDT + correções "
                                                            "à mão", "correcoes": [c[2] for c in CORRECOES]})
    for n, g in cl.items():
        print(f"{n:8s} {g.area:9.0f} m²  {len(shapely.get_parts(g)):4d} polígonos")


if __name__ == "__main__":
    main()
