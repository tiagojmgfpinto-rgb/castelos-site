"""Relevo de 25 cm da maqueta (dados/relevo25.npz), feito com os pontos de solo e rocha da nuvem LiDAR 2025 da DGT.

    python pipeline/maquetas/castro-laboreiro/relevo.py PONTOS.npy

PONTOS.npy: x, y, cota - 1000, classe, r, g, b (as folhas LO-197562-07-2025 e LO-198562-07-2025 já recortadas ao monte).
A nuvem tem c. 19 pontos/m2 no castelo: com 25 cm lêem-se as faces a pique e as fendas dos penedos, que o MDT de 50 cm
alisava. Triangulação dos pontos da classe 2 (solo e rocha); grava-se em centímetros (int16).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

MEIO, PASSO = 93.0, 0.25


def main(nuvem):
    p = np.load(nuvem)
    p = p[(np.abs(p[:, 0]) < MEIO + 4) & (np.abs(p[:, 1]) < MEIO + 4)].astype(float)
    solo = p[p[:, 3] == 2]
    xs = np.arange(-MEIO, MEIO + PASSO / 2, PASSO)
    X, Y = np.meshgrid(xs, xs)
    xy = solo[:, :2] + np.random.default_rng(0).normal(0, 1e-4, (len(solo), 2))
    Z = LinearNDInterpolator(xy, solo[:, 2])(X, Y)
    vazio = ~np.isfinite(Z)
    Z[vazio] = NearestNDInterpolator(xy, solo[:, 2])(X[vazio], Y[vazio])
    # distância ao ponto de solo mais próximo (dm): onde é grande, a cota é interpolada e não medida
    from scipy.spatial import cKDTree
    d = cKDTree(solo[:, :2]).query(np.column_stack([X.ravel(), Y.ravel()]))[0].reshape(X.shape)
    # vegetação: altura dos pontos das classes 3 a 5 acima do solo
    v = p[(p[:, 3] >= 3) & (p[:, 3] <= 5)]
    H = np.full(X.shape, -99.0)
    r, c = np.round((v[:, 1] + MEIO) / PASSO).astype(int), np.round((v[:, 0] + MEIO) / PASSO).astype(int)
    ok = (r >= 0) & (c >= 0) & (r < len(xs)) & (c < len(xs))
    np.maximum.at(H, (r[ok], c[ok]), v[ok, 2])
    veg = np.clip(np.where(H > -90, H - Z, 0), 0, 12)
    # cor dos pontos de solo e de muro (8 bits), para separar a rocha da erva em chao.py
    from PIL import Image
    from scipy import ndimage as ndi
    q = p[np.isin(p[:, 3], [2, 26])]
    r, c = np.round((q[:, 1] + MEIO) / PASSO).astype(int), np.round((q[:, 0] + MEIO) / PASSO).astype(int)
    ok = (r >= 0) & (c >= 0) & (r < len(xs)) & (c < len(xs))
    r, c, q = r[ok], c[ok], q[ok]
    S, N = np.zeros((*X.shape, 3)), np.zeros(X.shape)
    np.add.at(S, (r, c), q[:, 4:7])
    np.add.at(N, (r, c), 1)
    i = ndi.distance_transform_edt(N == 0, return_distances=False, return_indices=True)
    A = (S / np.maximum(N, 1)[..., None])[tuple(i)]
    Image.fromarray(A.clip(0, 255).astype(np.uint8)[::-1]).save(Path(__file__).resolve().parent / "dados" / "cor25.jpg", quality=88)
    np.savez_compressed(Path(__file__).resolve().parent / "dados" / "relevo25.npz", passo=PASSO, meio=MEIO,
                        z=np.round(Z * 100).astype(np.int16), dist=np.clip(np.round(d * 10), 0, 255).astype(np.uint8),
                        veg=np.round(veg * 10).astype(np.uint8))


if __name__ == "__main__":
    main(sys.argv[1])
