"""Chão da envolvente, para dados/chao.json (construir.py lê-o; o recinto da alcáçova é traçado à mão em recinto.py).
Corre uma vez:

    python pipeline/maquetas/silves/chao_tracar.py

As ruas, os largos, as escadas e os caminhos são peças nítidas: o eixo é o do OSM (dados/ruas.json, recolher.py --ruas) e a
largura vai de fachada a fachada (kit.chao.sala_da_rua: LiDAR e ortofoto de 2025), com os bordos alisados. As duas estradas
de asfalto e os carreiros da encosta traçam-se à mão (ESTRADAS, CARREIROS). Tudo o resto é solo natural, que o construir.py
veste com a ortofoto limpa."""
import json
import sys
from pathlib import Path

import numpy as np
import shapely

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))
sys.path.insert(0, str(AQUI))
from kit import chao  # noqa: E402
from comum import CENTRO_BASE, RAIO_BASE  # noqa: E402

# estradas e carreiros, em metros na cena, traçados na ortofoto
ESTRADAS = [([(-362, -18), (-330, 0), (-300, 25), (-260, 67), (-230, 97), (-190, 117), (-150, 128), (-110, 138), (-70, 151)], 8.0),
            ([(110, 152), (110, 50), (97, 5), (66, -44)], 7.5)]
CARREIROS = [([(8, 125.5), (-58, 104.5), (-90, 93), (-103, 89.5)], 2.2), ([(-104, 89.5), (-40, 89.3)], 1.8), ([(-55, 75.5), (-28, 81.5), (20, 93), (42, 81)], 2.0),
             ([(-38, 58), (-30, 66), (-20, 71.5), (-5, 76), (20, 82.5), (43, 78.5)], 2.0), ([(-130, 105), (-100, 117), (-87, 121.5)], 2.0),
             ([(-50, 132), (-30, 135), (-10, 133)], 2.0)]
# as duas ruas de nascente (com a cortina de árvores a meio) são de asfalto, como na c092
ASFALTO_E = [(58, -34), (82, -30), (74, -75), (36, -150), (0, -238), (-19, -233), (2, -192), (-6, -170)]
# meia largura da faixa mínima e até onde se procura a fachada, por classe do OSM
LARGURA = {"residential": (2.3, 5.5), "unclassified": (2.3, 5.5), "service": (1.6, 3.5), "pedestrian": (2.0, 6.0), "footway": (1.0, 2.0),
           "steps": (1.2, 2.5)}
# sem eixo aqui: a alcáçova e o jardim da roda (recinto.py) e a encosta norte (CARREIROS)
SEM = [[(-116, -5), (-46, -5), (-44, -58), (18, -66), (62, 0), (62, 130), (-120, 130), (-116, 52)]]


def main():
    dom = shapely.Point(*CENTRO_BASE).buffer(RAIO_BASE, quad_segs=90)
    asf = shapely.union_all([shapely.LineString(a).buffer(w / 2) for a, w in ESTRADAS])
    sem = shapely.union_all([shapely.Polygon(p) for p in SEM] + [shapely.LineString(ESTRADAS[0][0]).buffer(6.0), shapely.LineString(ESTRADAS[1][0]).buffer(3.0), shapely.box(-120, 40, -100, 70),
                                                                        shapely.box(-53, -57, -40, 2), shapely.box(-235, 85, -212, 98)])
    pecas = []
    por = {}
    for r in json.loads((AQUI / "dados" / "ruas.json").read_text())["ruas"]:
        g = shapely.geometry.shape(r["geometria"]).intersection(dom.buffer(5)).difference(sem)
        for ln in shapely.get_parts(g):
            if ln.geom_type == "LineString" and ln.length > 1.0:
                por.setdefault(r["classe"], []).append(ln)
    for cl, linhas in por.items():
        w, meia = LARGURA.get(cl, (1.5, 3.0))
        pecas.append(shapely.union_all(linhas).buffer(w))
        pecas.append(chao.sala_da_rua(AQUI, linhas, meia=meia, verde_min=0.03, alisar=0.8))
    ruas = shapely.union_all(pecas)
    ruas = ruas.buffer(1.2).buffer(-2.2).buffer(1.0).union(shapely.union_all([p for p in pecas[::2]])).simplify(0.12)
    ruas = shapely.union_all([p for p in (shapely.Polygon(q.exterior, [h for h in q.interiors if shapely.Polygon(h).area > 12]) for q in shapely.get_parts(ruas)) if p.area > 60])
    aE = ruas.intersection(shapely.Polygon(ASFALTO_E))
    asf = shapely.union_all([asf, aE]).buffer(0.3).buffer(-0.3)
    carr = shapely.union_all([shapely.LineString(a).buffer(w / 2, join_style="mitre") for a, w in CARREIROS])
    cl = {"asfalto": asf, "calcada": ruas.difference(asf), "carreiro": carr.difference(asf)}
    cl = {n: chao._so_poligonos(g.intersection(dom)) for n, g in cl.items()}
    out = {n: [[np.round(np.array(q.exterior.coords), 2).tolist()] + [np.round(np.array(h.coords), 2).tolist() for h in q.interiors]
               for q in shapely.get_parts(gm) if q.area > 0.5] for n, gm in cl.items()}
    (AQUI / "dados" / "chao.json").write_text(json.dumps(dict(
        fonte="eixos do OSM (ODbL, via Overture 2026-12-16.0), ortofoto DGT 2025 e LiDAR 2024; chao_tracar.py", classes=out), separators=(",", ":")))
    print({n: (len(v), round(sum(shapely.Polygon(p[0], p[1:]).area for p in v))) for n, v in out.items()})


if __name__ == "__main__":
    main()
