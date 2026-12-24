"""Fortaleza de Valença: árvores dentro da base redonda, da nuvem de pontos -> dados/arvores.json.

Posição, chão, topo e raio da copa vêm de dados/lidar.npz (lidar.py e lidar_alargar.py). Aqui escolhem-se as que ficam
(fora de casas, de pavimento a direito, de muros e das passagens das portas) e dá-se a espécie provável:
- pinheiro: o pinhal a SE e o do sul do revelim da Coroada (zonas traçadas), nas copas que em abril estão escuras;
- platano: a alameda a nascente e o terreiro triangular (copas sem folha na ortofoto de abril, em agosto cheias);
- mata: o arvoredo denso a poente e à beira do Minho; folhosa: as outras (largos das vilas, encostas).
Cada árvore: [x, y, cota do chão, altura, raio da copa, espécie].

    python pipeline/maquetas/valenca/arvores.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from PIL import Image

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from chao import BASE_C, BASE_R, F, LID, VILAS, geom  # noqa: E402
from kit import chao as kchao  # noqa: E402

PINHAL = [shapely.Polygon(p) for p in (
    [(150, -120), (190, -160), (250, -262), (262, -300), (250, -420), (20, -440), (30, -395), (60, -372), (108, -365), (118, -300), (106, -250), (128, -185)],
    [(-110, -400), (-70, -385), (-45, -395), (-40, -420), (-70, -445), (-115, -430)], [(-200, -255), (-120, -270), (-130, -365), (-215, -365)])]
PLATANOS = shapely.Polygon([(215, 350), (240, 350), (300, 190), (332, 130), (332, -60), (318, -300), (285, -302), (212, -180), (250, -100), (255, 60),
                            (262, 180), (228, 270)])
PORTAS = [(-3, -325.6, 0, -1), (-3, -303, 0, 1), (-1.3, -379, .66, .75), (-12.8, -390.9, -.66, -.75), (78, -62.9, .38, .92), (73.5, -77.7, -.13, -.99),
          (152.1, -33.5, .87, -.5), (135.7, -24.8, -.86, .5), (71.5, 317.8, .84, .55), (51.2, 307.8, -.71, -.71)]


def main():
    A = LID["arvores"]
    dentro = np.hypot(A[:, 0] - BASE_C[0], A[:, 1] - BASE_C[1]) < BASE_R - 2.5
    A = A[dentro]
    casas = [shapely.Polygon(d["planta"]) for f in ("casas", "envolvente") for d in json.loads((AQUI / "dados" / f"{f}.json").read_text())]
    casas += [g for g in (geom(f) for f in F["edificios"]) if g is not None and g.geom_type == "Polygon"]
    casas = shapely.union_all(casas).buffer(0.8)
    muros = shapely.union_all([shapely.LineString(e["linha"]) for e in json.loads((AQUI / "dados" / "escarpas.json").read_text())]).buffer(2.2)
    C = kchao.ler(AQUI / "dados" / "chao.json")
    estrada = shapely.union_all([C[k].buffer(-1.8) for k in ("balastro", "agua", "lajeado")] + [C["asfalto"].buffer(-2.6)])
    livres = shapely.union_all([shapely.LineString([(x, y), (x + nx * 14, y + ny * 14)]).buffer(4.0) for x, y, nx, ny in PORTAS])
    o = np.asarray(Image.open(AQUI / "dados" / "orto2025.jpg").convert("RGB"), float)
    alameda = PLATANOS
    pinhal, vilas = shapely.union_all(PINHAL), VILAS.buffer(12)
    poente = shapely.Polygon([(-470, 470), (20, 470), (20, 432), (-50, 415), (-110, 345), (-133, 295), (-146, 250), (-84, 90), (-124, 7), (-141, -127),
                              (-247, -212), (-291, -322), (-470, -322)])
    out, fora = [], Counter()
    for x, y, topo, ch, r in A.astype(float):
        p, h = shapely.Point(x, y), topo - ch
        motivo = "baixa" if h < 2.5 else "casa" if casas.contains(p) else "muro" if muros.contains(p) else \
            "estrada" if estrada.contains(p) else "porta" if livres.contains(p) else None
        if motivo:
            fora[motivo] += 1
            continue
        c, l_ = int((x + 470) * 4), int((470 - y) * 4)
        k = o[max(l_ - 5, 0):l_ + 6, max(c - 5, 0):c + 6].reshape(-1, 3).mean(0)
        nua = k[1] < k[0] + 6                                             # sem verde em abril: caduca
        if pinhal.contains(p):
            e = "folhosa" if nua else "pinheiro"
        elif alameda.contains(p):
            e = "platano"
        elif poente.contains(p) and not vilas.contains(p):
            e = "mata"
        else:
            e = "folhosa"
        out.append([round(x, 1), round(y, 1), round(ch, 2), round(h, 1), round(float(np.clip(r, 0.8, 7.5)), 1), e])
    (AQUI / "dados" / "arvores.json").write_text(json.dumps(out, separators=(",", ":")))
    print(len(out), "árvores", dict(Counter(a[5] for a in out)), "| fora:", dict(fora))
    for e in sorted({a[5] for a in out}):
        h, r = np.array([(a[3], a[4]) for a in out if a[5] == e]).T
        print(f"  {e:8s} altura p10/50/90 {np.percentile(h, [10, 50, 90]).round(1)}  raio {np.percentile(r, [10, 50, 90]).round(1)}")


if __name__ == "__main__":
    main()
