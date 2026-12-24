"""Alarga dados/lidar.npz para a base redonda de Monção (volta 1 da 1.0, 24 dez. 2026).

A grelha antiga (x ±500, y ±300; MDT e MDS oficiais da DGT) não cabe na base de centro (-45, 0) e raio 465 m: passa a
x ±512, y ±468. Dentro da grelha antiga os valores ficam os mesmos; fora dela saem da nuvem de pontos das mesmas folhas
(LO-170568 e LO-171568, 2025): MDT = média do solo (classe 2) por célula de 0,5 m com os buracos tapados, MDS = o ponto
mais alto das classes 1 a 6, classe = a desse ponto. A norte de y +353 não há folhas: é o Minho, à cota da água, e a
margem galega, que entra no círculo (visto na ortofoto da DGT de 2025): margem baixa e plana, com a linha de água
traçada à mão em GALIZA.

    pip install "laspy[lazrs]" numpy scipy pyproj shapely
    python pipeline/maquetas/moncao/lidar_alargar.py PASTA_DOS_LAZ
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
LAT0, LON0 = 42.07785, -8.48020
KX, KY = 111320 * math.cos(math.radians(LAT0)), 110574
MX, MY, PASSO = 512.0, 468.0, 0.5
NIVEL = 3.0
Y_LIDAR = 352.0   # fim das folhas a norte
# margem galega: linha de água vista na ortofoto (a mata ribeirinha tapa-a; erro de c. 5 m), fechada pelo norte
GALIZA = shapely.Polygon([(-215, 480), (-197, 465), (-175, 446), (-155, 432), (-135, 418), (-90, 405), (-40, 394), (5, 378),
                          (45, 368), (105, 362), (155, 357), (220, 356), (280, 349), (330, 338), (520, 320), (520, 480)])


def nuvem(pasta):
    """x, y (cena), z, classe de todos os pontos da área."""
    import laspy
    from pyproj import Transformer
    inv = Transformer.from_crs(3763, 4326, always_xy=True)
    e0, n0 = Transformer.from_crs(4326, 3763, always_xy=True).transform(LON0, LAT0)
    out = []
    for f in sorted(Path(pasta).glob("LO-*.laz")):
        with laspy.open(f) as r:
            for ch in r.chunk_iterator(4_000_000):
                x, y = np.asarray(ch.x), np.asarray(ch.y)
                k = (np.abs(x - e0) < 560) & (np.abs(y - n0) < 520)
                if k.any():
                    lon, lat = inv.transform(x[k], y[k])
                    out.append(np.column_stack([(lon - LON0) * KX, (lat - LAT0) * KY, np.asarray(ch.z)[k],
                                                np.asarray(ch.classification)[k]]).astype(np.float32))
    return np.concatenate(out)


def tapar(v, ok):
    """Buracos de v (onde ~ok) com a média alisada dos vizinhos, da escala fina à larga."""
    out, falta, w = v.copy(), ~ok, ok.astype(float)
    for s in (1.0, 2.0, 4.0, 8.0, 16.0):
        num, den = ndi.gaussian_filter(np.where(ok, v, 0.0), s), ndi.gaussian_filter(w, s)
        pega = falta & (den > 0.05)
        out[pega] = (num / np.maximum(den, 1e-9))[pega]
        falta &= ~pega
    if falta.any():
        _, (a, b) = ndi.distance_transform_edt(falta, return_indices=True)
        out[falta] = out[a, b][falta]
    return out


def main():
    velho = dict(np.load(AQUI / "dados" / "lidar.npz"))
    if float(velho["meiox"]) == MX:
        raise SystemExit("dados/lidar.npz já está alargado")
    A = np.load(sys.argv[1]) if sys.argv[1].endswith(".npy") else nuvem(sys.argv[1])
    nx, ny = int(2 * MX / PASSO) + 1, int(2 * MY / PASSO) + 1
    xs, ys = np.linspace(-MX, MX, nx), np.linspace(-MY, MY, ny)
    X, Y = np.meshgrid(xs, ys)
    gx, gy = np.round((A[:, 0] + MX) / PASSO).astype(int), np.round((A[:, 1] + MY) / PASSO).astype(int)
    c = A[:, 3].astype(int)
    k = (gx >= 0) & (gx < nx) & (gy >= 0) & (gy < ny) & (c >= 1) & (c <= 6)
    i, z, c = gy[k] * nx + gx[k], A[k, 2].astype(float), c[k]
    s = c == 2
    soma, cont = np.bincount(i[s], z[s], nx * ny).reshape(ny, nx), np.bincount(i[s], minlength=nx * ny).reshape(ny, nx)
    o = np.argsort(z)
    alto, cls = np.full(nx * ny, -1e9), np.zeros(nx * ny, np.uint8)
    np.maximum.at(alto, i, z)
    cls[i[o]] = c[o]
    alto, cls = alto.reshape(ny, nx), cls.reshape(ny, nx)
    tem = cont > 0
    mdt = tapar(soma / np.maximum(cont, 1), tem)
    # água: longe do solo e à cota do rio, ou a norte das folhas
    norte = Y > Y_LIDAR
    perto = ndi.distance_transform_edt(~tem) * PASSO
    agua = (perto > 4) & (mdt < NIVEL + 1.3) & (Y > 180)
    mdt = np.where(agua | norte, NIVEL, mdt)
    gal = shapely.contains_xy(GALIZA, X, Y)
    dg = ndi.distance_transform_edt(gal) * PASSO
    mdt = np.where(gal & norte, NIVEL - 0.3 + 2.6 * (1 - np.exp(-dg / 9.0)) + np.clip(dg - 20, 0, 60) * 0.012, mdt)
    # a ponta de margem portuguesa a poente que passa de y +352 continua a do LiDAR (x < -330)
    pt = norte & (X < -320 - (Y - 352) * 1.2)
    _, (ri, ci) = ndi.distance_transform_edt(norte, return_indices=True)
    mdt = np.where(pt, mdt[ri, ci], mdt)
    mds = np.maximum(np.where(alto > -1e8, alto, mdt), mdt)
    cls = np.where(norte, np.where(gal | pt, 2, 0), cls).astype(np.uint8)
    novo = {"mdt": np.round(mdt * 100).astype(np.int16), "mds": np.round(mds * 100).astype(np.int16), "classe": cls}
    h, w = velho["mdt"].shape
    c0, r0 = int(round((MX - float(velho["meiox"])) / PASSO)), int(round((MY - float(velho["meioy"])) / PASSO))
    dent = np.zeros((ny, nx), bool)
    dent[r0:r0 + h, c0:c0 + w] = True
    comum = tem & dent
    dif = (novo["mdt"][r0:r0 + h, c0:c0 + w] - velho["mdt"]) / 100.0
    print("nuvem contra MDT oficial na área comum: mediana %.2f m, |dif| p90 %.2f m" % (
        np.median(dif[comum[r0:r0 + h, c0:c0 + w]]), np.percentile(np.abs(dif[comum[r0:r0 + h, c0:c0 + w]]), 90)))
    for n in novo:
        novo[n][r0:r0 + h, c0:c0 + w] = velho[n]
    # costura de 3 m: o MDT da nuvem encosta ao oficial sem degrau
    d, (a, b) = ndi.distance_transform_edt(~dent, return_indices=True)
    d = d * PASSO
    t = np.clip(d / 3.0, 0, 1)
    f = (d > 0) & (d < 3.0)
    v = novo["mdt"].astype(float)
    novo["mdt"] = np.where(f, np.round(v * t + v[a, b] * (1 - t)), v).astype(np.int16)
    novo["mds"] = np.maximum(novo["mds"], novo["mdt"])
    # árvores e casas da área nova, com as funções do lidar.py; as antigas ficam
    import lidar
    arv = lidar.arvores(novo["mdt"] / 100.0, novo["mds"] / 100.0, cls, xs, ys)
    fora = (np.abs(arv[:, 0]) > 500) | (np.abs(arv[:, 1]) > 300)
    casas_v = json.loads((AQUI / "dados" / "casas.json").read_text())
    casas_n = [q for q in lidar.casas(novo["mdt"] / 100.0, novo["mds"] / 100.0, cls, xs, ys)
               if np.abs(np.mean(q["planta"], 0))[1] > 300 or np.abs(np.mean(q["planta"], 0))[0] > 500]
    (AQUI / "dados" / "casas.json").write_text(json.dumps(casas_v + casas_n, separators=(",", ":")))
    print("árvores novas", int(fora.sum()), "casas novas", len(casas_n))
    np.savez_compressed(AQUI / "dados" / "lidar.npz", passo=PASSO, meiox=MX, meioy=MY, base=velho["base"], **novo,
                        arvores=np.vstack([velho["arvores"], arv[fora]]).astype(np.float32),
                        fonte=str(velho["fonte"]) + "; alargado a x ±512, y ±468 com a nuvem de pontos (lidar_alargar.py)")


if __name__ == "__main__":
    main()
