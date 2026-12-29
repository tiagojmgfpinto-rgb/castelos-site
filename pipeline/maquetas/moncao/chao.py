"""Classes do chão da maqueta de Monção -> dados/chao.json, sobre a ortofoto de 2025 da DGT (dados/orto2025.jpg).

1. Tudo começa em solo natural ("relva"): a cor e o grão dessas zonas fazem-se em pecas/solo_natural.py com a ortofoto limpa.
2. Fora das muralhas, o chão pavimentado à volta das casas sai da cor da ortofoto (cinzento e claro ao sol, contra verde e
   castanho); telhados, copas, sombras e carros ficam com a classe do vizinho iluminado mais próximo, com filtro de maioria.
3. As ruas e estradas de fora são asfalto: o traçado do OSM, que na ortofoto de 2025 cai em cima delas.
4. A vila amuralhada é calçada de granito entre as casas, com os jardins do OSM em relva.
5. Por cima, as zonas traçadas à mão (pecas/natural.py, `correcoes`), por ordem; cada uma manda sobre as anteriores.
6. O leito do Minho é "agua", debaixo do plano de água, com as margens de natural.margens a norte do LiDAR.

    python pipeline/maquetas/moncao/chao.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))
sys.path.insert(0, str(AQUI))
from kit import chao  # noqa: E402
from pecas import natural  # noqa: E402

CFG = json.loads((AQUI.parents[2] / "src" / "data" / "maquetas" / "moncao.json").read_text())
F = json.loads((AQUI / "dados" / "fontes.json").read_text())
LAT0, LON0 = CFG["origem"]["lat"], CFG["origem"]["lon"]
KX = 111320 * math.cos(math.radians(LAT0))
KY = 110574


def ll(c):
    return np.array([(c[0] - LON0) * KX, (c[1] - LAT0) * KY])  # CENTRO = (0, 0), como em construir.py


def geom(f):
    g = f["geometria"]
    if g["type"] == "Polygon":
        return shapely.Polygon([ll(c) for c in g["coordinates"][0]])
    if g["type"] == "LineString":
        return shapely.LineString([ll(c) for c in g["coordinates"]])
    return None


INTRAMUROS = natural.INTRAMUROS  # pela aresta das muralhas (dados/muralhas.json)
VERDES = shapely.union_all([geom(f) for f in F["usos"] if f["classe"] in ("garden", "village_green", "park", "grass",
                                                                           "playground")]).intersection(INTRAMUROS)
CASAS = shapely.union_all([geom(f) for f in F["edificios"] if f["geometria"]["type"] == "Polygon"])
URBANO = CASAS.buffer(22.0).buffer(-6.0).difference(INTRAMUROS.buffer(2.0))   # quarteirões de fora das muralhas
NIVEL = 3.0  # o mesmo de construir.py
LARGURA = {"secondary": 8.0, "tertiary": 7.0, "unclassified": 5.5, "residential": 5.5, "service": 4.0}
_ESTRADAS = []


def estradas():
    """Ruas e estradas do OSM fora da vila amuralhada."""
    if _ESTRADAS:
        return _ESTRADAS[0]
    fora = shapely.box(-511, -467, 511, 467)
    fs = []
    for f in F["caminhos"]:
        if f["classe"] not in LARGURA or f["geometria"]["type"] != "LineString":
            continue
        for g in shapely.get_parts(geom(f).intersection(fora).difference(INTRAMUROS)):
            if g.geom_type == "LineString" and g.length >= 8:
                fs.append(g.buffer(LARGURA[f["classe"]] / 2))
    _ESTRADAS.append(shapely.union_all(fs).difference(INTRAMUROS))
    return _ESTRADAS[0]


def pavimentado(passo=0.5):
    """Chão pavimentado dos quarteirões de fora, pela cor da ortofoto de 2025."""
    x0, y1, L = -512.0, 467.0, 934.0
    n = int(L / passo)
    o = np.asarray(Image.open(AQUI / "dados" / "orto2025.jpg").resize((n, n), Image.BOX), np.float32)[::-1]
    xs, ys = x0 + (np.arange(n) + 0.5) * passo, y1 - L + (np.arange(n) + 0.5) * passo
    X, Y = np.meshgrid(xs, ys)
    lid = np.load(AQUI / "dados" / "lidar.npz")
    lx, ly, lp = chao.grelha(lid)
    copa = (lid["classe"] >= 3) & (lid["classe"] <= 5) & (lid["mds"] - lid["mdt"] > 120)
    casa = lid["classe"] == 6
    ic, ir = np.clip(((X - lx[0]) / lp).round().astype(int), 0, len(lx) - 1), np.clip(((Y - ly[0]) / lp).round().astype(int), 0, len(ly) - 1)
    lum, verde = o.mean(2), o[..., 1] - o[..., 0]
    telha = o[..., 0] > o[..., 1] + 14
    sabe = ~ndi.binary_dilation(copa[ir, ic] | casa[ir, ic] | shapely.contains_xy(CASAS, X, Y), iterations=2) & (lum > 88) & ~telha
    pav = sabe & (np.abs(verde) < 9) & (o[..., 2] - o[..., 0] > -14) & (lum > 118)
    _, (r, c) = ndi.distance_transform_edt(~sabe, return_indices=True)
    pav = ndi.uniform_filter(pav[r, c].astype(np.float32), 9) > 0.5
    pav &= shapely.contains_xy(URBANO, X, Y)
    rua = shapely.contains_xy(estradas(), X, Y)      # a tira entre a rua e o passeio não fica em erva
    pav = ndi.binary_opening(ndi.binary_closing(pav | rua, iterations=7) & (pav | sabe | rua) | pav, iterations=3) & ~rua
    pav = ndi.binary_opening(pav, iterations=2)
    return chao.raster_para_poligonos(np.where(pav, 0, -1), xs[0], ys[0], passo, ["p"], area_min=60.0, simplificar=0.4, alisar=0.8).get("p", shapely.Polygon())


def leito():
    """O rio: sem pontos do LiDAR e à cota da água (como AGUA em construir.py)."""
    lid = np.load(AQUI / "dados" / "lidar.npz")
    xs, ys, passo = chao.grelha(lid)
    mdt = lid["mdt"] / 100.0 + float(lid["base"])
    ag, _ = natural.agua(lid["classe"], mdt, xs, ys)
    g = chao.raster_para_poligonos(np.where(ag, 0, -1), xs[0], ys[0], passo, ["agua"], area_min=50.0)
    return g.get("agua", shapely.Polygon())


CORRECOES = [
    ("calcada", pavimentado(), "quarteirões de fora das muralhas: pavimento lido na cor da ortofoto de 2025"),
    ("asfalto", estradas(), "ruas e estradas de fora das muralhas: o traçado do OSM com a largura da classe"),
    ("calcada", INTRAMUROS, "vila amuralhada: ruas, praças e largos entre as casas em calçada de granito"),
    ("relva", VERDES, "jardins e largos verdes do OSM dentro da vila"),
    *natural.correcoes(chao),
    ("agua", leito(), "leito do rio Minho, debaixo do plano de água"),
]


def main():
    lid = np.load(AQUI / "dados" / "lidar.npz")
    xs, ys, _ = chao.grelha(lid)
    dom = shapely.box(xs[0], ys[0], xs[-1], ys[-1])
    cl = chao.aplicar({"relva": dom}, CORRECOES, dom)
    rua = cl["asfalto"].intersection(natural.CALCADA_SV)
    cl["asfalto"], cl["calcada"] = cl["asfalto"].difference(rua), cl["calcada"].union(rua)
    for n, zona in (("relva", natural.RELVA_SE), ("calcada", natural.PASSEIO_E), ("terra", natural.TALUDE_E)):
        zona = zona.difference(cl["relva"].intersection(natural.INTRAMUROS))
        cl = {k: g.difference(zona) for k, g in cl.items()}
        cl[n] = cl[n].union(zona)
    canteiros = shapely.union_all([*natural.pracas.CANT_RELVA, *natural.pracas.RELVADOS, natural.TALUDE_SAL, natural.CANTEIRO_SAL]).buffer(0.5)
    solta = shapely.union_all([p for p in shapely.get_parts(cl["relva"]) if p.area < 25 and not canteiros.contains(p)])   # retalhos entre pavimentos
    cl["relva"], cl["calcada"] = cl["relva"].difference(solta), cl["calcada"].union(solta)
    chao.gravar(AQUI / "dados" / "chao.json", cl, {"fonte": "ortofoto DGT 2025 (CC BY 4.0), OSM e LiDAR, com as zonas traçadas à mão",
                                                    "correcoes": [c[2] for c in CORRECOES]})
    for n, g in cl.items():
        print(f"{n:8s} {g.area:9.0f} m²  {len(shapely.get_parts(g)):4d} polígonos")


if __name__ == "__main__":
    main()
