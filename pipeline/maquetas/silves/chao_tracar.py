"""Chão da envolvente por classes nítidas, para dados/chao.json (construir.py lê-o; o recinto da alcáçova é traçado à mão
em recinto.py). Corre uma vez, com a ortofoto de 2025 da DGT (fora do git) em $REFS/silves/terreno/orto2025.png:

    REFS=/mnt/project-files/refs python pipeline/maquetas/silves/chao_tracar.py

Cada píxel de 50 cm recebe a classe da cor (verde = relva, castanho = terra, palha = erva, cinzento e claro = calçada ou
asfalto); as sombras e os telhados ficam com a classe do vizinho; filtra-se por maioria e passa-se a polígonos de bordos
limpos. A cor não distingue a erva seca da encosta do cinzento das ruas: na encosta (ENCOSTA, fora da cerca) o
cinzento é erva, e as estradas e os carreiros traçam-se à mão pelo eixo (ESTRADAS, CARREIROS)."""
import json
import os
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
from comum import CENTRO_BASE, RAIO_BASE  # noqa: E402

REFS = Path(os.environ.get("REFS", "/mnt/project-files/refs"))
X0, X1, Y0, Y1, P = -360.0, 140.0, -350.0, 150.0, 0.5
NOMES = ["erva", "relva", "terra", "calcada"]
# encosta fora da cerca (norte e nascente), estradas e carreiros, em metros na cena, traçados na ortofoto
ENCOSTA = [(-385, -100), (-285, -85), (-240, -35), (-195, 5), (-155, 47.5), (-110, 52.5), (-47.5, 50), (-20, 40), (20, 0),
           (20, -60), (10, -130), (0, -170), (20, -130), (65, -45), (97, 5), (110, 50), (110, 160), (-385, 160)]
ESTRADAS = [([(-362, -18), (-330, 0), (-300, 25), (-260, 67), (-230, 97), (-190, 117), (-150, 128), (-110, 138), (-70, 151)], 8.0),
            ([(110, 152), (110, 50), (97, 5), (65, -45), (25, -125), (1, -192), (-10, -232)], 7.5)]
CARREIROS = [([(-95, 90), (-50, 110), (-15, 124), (30, 128), (52, 118)], 2.2), ([(-95, 90), (-40, 89)], 2.0),
             ([(-60, 75), (10, 92.5), (40, 82), (20, 78), (12, 74)], 2.0)]


def main():
    im = Image.open(REFS / "silves" / "terreno" / "orto2025.png").convert("RGB").resize((1000, 1000), Image.BOX)
    o = np.asarray(im, float)[::-1] / 255.0           # linha 0 = sul
    o = ndi.uniform_filter(o, size=(3, 3, 1))
    xs, ys = X0 + P / 2 + np.arange(1000) * P, Y0 + P / 2 + np.arange(1000) * P
    lid = np.load(AQUI / "dados" / "lidar.npz")
    lp, lx, ly = float(lid["passo"]), float(lid["x0"]), float(lid["y0"])
    ci = np.clip(np.round((ys - ly) / lp).astype(int), 0, lid["classe"].shape[0] - 1)
    cj = np.clip(np.round((xs - lx) / lp).astype(int), 0, lid["classe"].shape[1] - 1)
    cls = lid["classe"][np.ix_(ci, cj)]
    alt = (lid["mds"] - lid["mdt"].astype(float))[np.ix_(ci, cj)] / 100.0
    r, g, b = o[..., 0], o[..., 1], o[..., 2]
    lum, sat = o.mean(2), o.max(2) - o.min(2)
    rot = np.zeros(lum.shape, int)                       # erva seca por omissão
    rot[(g > r * 0.99) & (g > b * 1.02)] = 1
    rot[(r > g * 1.14) & (sat > 0.10)] = 2
    rot[(sat < 0.095) & (lum > 0.36)] = 3
    rot[(lum > 0.78)] = 3
    casa = ndi.binary_dilation((cls == 6) & (alt > 2.0), iterations=2)
    copa = (cls >= 3) & (cls <= 5) & (alt > 1.5)
    rot[copa & ~casa] = 1
    ignora = casa | ((lum < 0.34) & ~copa)
    _, (ri, cj2) = ndi.distance_transform_edt(ignora, return_indices=True)
    rot = rot[ri, cj2]
    enc = shapely.contains_xy(shapely.Polygon(ENCOSTA), *np.meshgrid(xs, ys))
    rot[enc & (rot == 3)] = 0
    rot[~enc & ((rot == 0) | (rot == 2))] = 3
    rot = chao.maioria(rot, len(NOMES), raio=4)
    rot = chao.maioria(rot, len(NOMES), raio=2)
    cl = chao.raster_para_poligonos(rot, xs[0], ys[0], P, NOMES, area_min=60.0, simplificar=1.4, alisar=3.0)
    dom = shapely.Point(*CENTRO_BASE).buffer(RAIO_BASE, quad_segs=90)
    cl["asfalto"] = shapely.union_all([shapely.LineString(a).buffer(w / 2) for a, w in ESTRADAS])
    cl["calcada"] = cl["calcada"].union(shapely.union_all([shapely.LineString(a).buffer(w / 2) for a, w in CARREIROS]))
    cl = chao.preencher(chao.resolver(cl, ordem=["asfalto", "calcada", "terra", "relva", "erva"], dentro=dom), dom, omissao="erva")
    out = {n: [[np.round(np.array(q.exterior.coords), 2).tolist()] + [np.round(np.array(h.coords), 2).tolist() for h in q.interiors]
               for q in shapely.get_parts(gm) if q.area > 0.5] for n, gm in cl.items()}
    (AQUI / "dados" / "chao.json").write_text(json.dumps(dict(
        fonte="ortofoto DGT 2025 (25 cm) e classes do LiDAR 2024; chao_tracar.py", classes=out), separators=(",", ":")))
    print({n: (len(v), round(sum(shapely.Polygon(p[0], p[1:]).area for p in v))) for n, v in out.items()})


if __name__ == "__main__":
    main()
