"""Castelo de Lindoso: alarga dados/lidar.npz para a base redonda (volta 1 do sistema, 17 dez. 2026).

A grelha antiga (x -130..80, y -160..70) não cabe num disco que leve o castelo e os 63 espigueiros (os do canto SO
ficam a x -120, y -153; G17): a base passa a ter o centro em (-42, -58) e 112 m de raio, por isso a grelha vai a
x -160..80 e y -176..70. Dentro da grelha antiga os valores ficam os mesmos (MDT e MDS oficiais da DGT de 50 cm);
fora dela, onde não há MDT/MDS da DGT nesta pasta, saem da nuvem de pontos da mesma folha (LO-194545-07-2025):
MDT = média dos pontos de solo (classe 2) de cada célula de 0,5 m, com os buracos tapados por convolução
normalizada; MDS = o ponto mais alto das classes 1–6; classe = a do ponto mais alto.

    pip install "laspy[lazrs]" numpy scipy
    python pipeline/maquetas/lindoso/lidar_alargar.py /mnt/project-files/LO-194545-07-2025_v05.laz
"""
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from comum import BASE, E0, N0  # noqa: E402

NX0, NX1, NY0, NY1 = -160.0, 80.0, -176.0, 70.0
PASSO = 0.5


def tapar(v, ok):
    """Buracos de v (onde ~ok) com a média alisada dos vizinhos, da escala fina à larga."""
    out = v.copy()
    falta = ~ok
    w = ok.astype(float)
    for s in (1.0, 2.0, 4.0, 8.0, 16.0):
        num = ndi.gaussian_filter(np.where(ok, v, 0.0), s)
        den = ndi.gaussian_filter(w, s)
        pega = falta & (den > 0.05)
        out[pega] = (num / np.maximum(den, 1e-9))[pega]
        falta &= ~pega
    if falta.any():
        _, (a, b) = ndi.distance_transform_edt(falta, return_indices=True)
        out[falta] = out[a, b][falta]
    return out


def main():
    import laspy
    velho = dict(np.load(AQUI / "dados" / "lidar.npz"))
    if float(velho["x0"]) == NX0 and float(velho["y0"]) == NY0:
        print("dados/lidar.npz já está alargado")
        return
    xs = np.arange(NX0, NX1 + 1e-6, PASSO)
    ys = np.arange(NY0, NY1 + 1e-6, PASSO)
    nx, ny = len(xs), len(ys)
    soma = np.zeros(ny * nx)
    cont = np.zeros(ny * nx)
    alto = np.full(ny * nx, -1e9)
    cls = np.zeros(ny * nx, np.uint8)
    with laspy.open(sys.argv[1]) as r:
        for ch in r.chunk_iterator(3_000_000):
            x, y, z = np.asarray(ch.x) - E0, np.asarray(ch.y) - N0, np.asarray(ch.z)
            c = np.asarray(ch.classification)
            gx = np.round((x - NX0) / PASSO).astype(int)
            gy = np.round((y - NY0) / PASSO).astype(int)
            ok = (gx >= 0) & (gx < nx) & (gy >= 0) & (gy < ny) & (c >= 1) & (c <= 6)
            i, zz, cc = gy[ok] * nx + gx[ok], z[ok], c[ok]
            s = cc == 2
            np.add.at(soma, i[s], zz[s])
            np.add.at(cont, i[s], 1)
            o = np.argsort(zz)
            i, zz, cc = i[o], zz[o], cc[o]
            np.maximum.at(alto, i, zz)
            cls[i] = cc
    mdt = (soma / np.maximum(cont, 1)).reshape(ny, nx)
    mdt = tapar(mdt, cont.reshape(ny, nx) > 0)
    mds = alto.reshape(ny, nx)
    mds = tapar(mds, mds > -1e8)
    mds = np.maximum(mds, mdt)
    cls = cls.reshape(ny, nx)
    # a grelha antiga fica como estava
    c0 = int(round((float(velho["x0"]) - NX0) / PASSO))
    r0 = int(round((float(velho["y0"]) - NY0) / PASSO))
    h, w = velho["mdt"].shape
    novo = {"mdt": np.round((mdt - BASE) * 100).astype(np.int16), "mds": np.round((mds - BASE) * 100).astype(np.int16),
            "classe": cls}
    for k in novo:
        novo[k][r0:r0 + h, c0:c0 + w] = velho[k]
    # costura: na faixa de 3 m à volta da grelha antiga, o MDT da nuvem encosta ao oficial (sem degrau)
    dent = np.zeros((ny, nx), bool)
    dent[r0:r0 + h, c0:c0 + w] = True
    d = ndi.distance_transform_edt(~dent) * PASSO
    faixa = (d > 0) & (d < 3.0)
    if faixa.any():
        _, (a, b) = ndi.distance_transform_edt(~dent, return_indices=True)
        for k in ("mdt", "mds"):
            v = novo[k].astype(float)
            t = np.clip(d / 3.0, 0, 1)
            v = np.where(faixa, v * t + v[a, b] * (1 - t), v)
            novo[k] = np.round(v).astype(np.int16)
    np.savez_compressed(AQUI / "dados" / "lidar.npz", passo=PASSO, x0=NX0, y0=NY0, base=velho["base"], e0=velho["e0"],
                        n0=velho["n0"], **novo,
                        fonte=str(velho["fonte"]) + "; alargado a x -160..80, y -176..70 com a nuvem de pontos "
                        "(lidar_alargar.py, 17 dez. 2026)")
    print("lidar.npz", novo["mdt"].shape, "pontos de solo em", int((cont > 0).sum()), "células")


if __name__ == "__main__":
    main()
