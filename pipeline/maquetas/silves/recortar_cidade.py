"""Recorta da nuvem LiDAR da DGT os pontos à volta da cerca da vila e da Sé e grava-os em dados/cidade.npz (fora do git).

    python pipeline/maquetas/silves/recortar_cidade.py PASTA      # PASTA com os LO-17xxxx-04-2024_v01.laz

`p`: x, y, z (referencial da maqueta), classe, r, g, b. A classe 7 (ruído) fica de fora.
"""
import json
import sys
from pathlib import Path

import laspy
import numpy as np
import shapely

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from comum import E0, N0  # noqa: E402

SE = shapely.box(-108, -142, -34, -84)


def main():
    mur = json.loads((AQUI / "dados" / "muralhas.json").read_text())
    zona = shapely.union_all([shapely.LineString(c["eixo"]).buffer(14) for c in mur["cerca"].values()]
                             + [shapely.Polygon(t["cantos"]).buffer(8) for t in mur["cerca_torres"].values()] + [SE])
    shapely.prepare(zona)
    partes = []
    for folha in ("172025", "172026"):
        with laspy.open(Path(sys.argv[1]) / f"LO-{folha}-04-2024_v01.laz") as r:
            for c in r.chunk_iterator(3_000_000):
                x, y = np.asarray(c.x) - E0, np.asarray(c.y) - N0
                i = np.flatnonzero((x > -330) & (x < 60) & (y > -300) & (y < 80))
                i = i[shapely.contains_xy(zona, x[i], y[i])]
                if len(i):
                    partes.append(np.c_[x[i], y[i], np.asarray(c.z)[i], np.asarray(c.classification)[i],
                                        np.asarray(c.red)[i] / 256, np.asarray(c.green)[i] / 256, np.asarray(c.blue)[i] / 256].astype("f4"))
    p = np.concatenate(partes)
    p = p[p[:, 3] != 7]
    np.savez_compressed(AQUI / "dados" / "cidade.npz", p=p)
    print("dados/cidade.npz", p.shape)


if __name__ == "__main__":
    main()
