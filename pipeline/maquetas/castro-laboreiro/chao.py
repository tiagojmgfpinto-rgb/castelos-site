"""Classes do chão da maqueta de Castro Laboreiro -> dados/chao.json (método "metro a metro", novembro de 2026).

1. Proposta automática a 0,5 m (kit/chao.py): cor da nuvem de pontos do LiDAR 2025 (dados/orto.jpg), classes e declive.
   No monte não há saibro (o claro e neutro são as lajes de granito); erva seca dourada no recinto e nas encostas,
   relva onde a cor é verde, mato debaixo das copas (carvalhal a poente).
2. Correções à mão (lista CORRECOES): os trilhos de terra do OSM (acesso pela Porta do Sol, carreiros do recinto,
   escadaria da porta norte).

As lajes e os penedos de granito não são classe do chão: ficam no objeto Afloramentos (construir.py), com a pedra
fotografada, e o chão é recortado por baixo deles.

    python pipeline/maquetas/castro-laboreiro/chao.py
    python pipeline/kit/quadricula.py castro-laboreiro --classes
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import shapely

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))
from kit import chao  # noqa: E402

CFG = json.loads((AQUI.parents[2] / "src" / "data" / "maquetas" / "castro-laboreiro.json").read_text())
F = json.loads((AQUI / "dados" / "fontes.json").read_text())
LAT0, LON0 = CFG["origem"]["lat"], CFG["origem"]["lon"]
KX = 111320 * math.cos(math.radians(LAT0))
KY = 110574
CENTRO = np.array([0.0, 0.0])  # o mesmo de construir.py


def ll(c):
    return np.array([(c[0] - LON0) * KX, (c[1] - LAT0) * KY]) - CENTRO


def osm_linha(i):
    return [tuple(ll(c)) for c in F["caminhos"][i]["geometria"]["coordinates"]]


# Volta 2 (revisão 1, item 1, G11/V04): à frente da porta do muro entre recintos a foto 30 mostra um trilho estreito
# (c. 1 m) que serpenteia entre a erva e pequenas lajes, e não a faixa direita do OSM. Nesta zona o trilho do OSM volta
# a erva e entra o trilho traçado na foto 30 (câmara da V04), com o ramal que vem de nascente (OSM n.º 5) e três lajes
# baixas (rocha, que o construir.py passa para os Afloramentos).
ZONA_V04 = shapely.box(-8.0, -1.5, 5.5, 20.9)
TRILHO_V04 = [(-2.0, 21.2), (-2.3, 18.5), (-2.4, 15.5), (-2.6, 12.8), (-0.7, 11.2), (-1.1, 10.5), (-2.65, 9.2),
              (-3.1, 7.8), (-3.4, 5.5), (-3.0, 2.0), (-2.0, -1.0), (-1.3, -2.5)]
RAMAL_V04 = [(7.2, 10.5), (4.2, 13.0), (1.5, 12.0), (-0.7, 11.2)]
LAJES_V04 = [[(0.6, 15.6), (2.4, 15.3), (3.4, 16.1), (2.9, 17.0), (1.1, 16.9)],
             [(-7.4, 8.4), (-6.0, 8.1), (-5.6, 9.0), (-6.6, 9.6), (-7.5, 9.2)],
             [(0.6, 6.0), (3.0, 5.6), (4.0, 6.8), (2.8, 7.9), (1.0, 7.5)]]

CORRECOES = [
    *[("terra", chao.faixa(osm_linha(i), 1.8 if f["classe"] == "steps" else 1.4, "round"),
       f"trilho de terra do OSM n.º {i} ({f['classe']}): faixa batida de c. 1,2–1,8 m na ortofoto")
      for i, f in enumerate(F["caminhos"]) if f["classe"] in ("path", "footway", "steps", "track")
      and f["geometria"]["type"] == "LineString"],
    ("erva", lambda cl: cl.get("terra", shapely.Polygon()).intersection(ZONA_V04),
     "volta 2: o trilho do OSM à frente do muro entre recintos volta a erva (fica o trilho da foto 30)"),
    ("terra", shapely.union_all([chao.faixa(TRILHO_V04, 0.7, "round"), chao.faixa(RAMAL_V04, 0.7, "round")]),
     "volta 2: trilho estreito (c. 0,7 m) a serpentear da porta do muro entre recintos para S, foto 30 (V04)"),
    ("rocha", shapely.union_all([chao.poligono(p) for p in LAJES_V04]),
     "volta 2: três lajes baixas de granito ao lado do trilho, foto 30 (V04)"),
]


def main():
    cl, meio = chao.proposta(AQUI, saibro=False)
    cl = chao.aplicar(cl, CORRECOES, meio)
    chao.gravar(AQUI / "dados" / "chao.json", cl, {"fonte": "cor do LiDAR DGT 2025 + classes e MDT + correções à mão",
                                                    "correcoes": [c[2] for c in CORRECOES]})
    for n, g in cl.items():
        print(f"{n:8s} {g.area:9.0f} m²  {len(shapely.get_parts(g)):4d} polígonos")


if __name__ == "__main__":
    main()
