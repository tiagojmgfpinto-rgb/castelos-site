"""Chão do castelo a partir da nuvem de pontos da DGT (folha 228540, 2024): grava dados/solo.npz.

A nuvem (pontos110.npy: x, y, z, classe, r, g, b, ±110 m à volta da origem) fica fora do git. Guarda-se a média dos
pontos de solo (classe 2) em células de 50 cm, em centímetros, com as células vazias a -32768. As peças do castelo
que a DGT classificou como solo (capeamento da barbacã, rodas a norte, topo dos muros) são tiradas depois, em
pecas/base.py, com os polígonos de pecas/planta.py.

    python pipeline/maquetas/montalegre/terreno_dados.py /tmp/refs/montalegre/terreno/pontos110.npy
"""
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
PASSO, X0, Y0, N, BASE = 0.5, -72.0, -80.0, 264, 1000.0

P = np.load(sys.argv[1])
S = P[P[:, 3] == 2]
j = np.round((S[:, 0] - X0) / PASSO).astype(int)
i = np.round((S[:, 1] - Y0) / PASSO).astype(int)
k = (i >= 0) & (i < N) & (j >= 0) & (j < N)
soma, n = np.zeros((N, N)), np.zeros((N, N))
np.add.at(soma, (i[k], j[k]), S[k, 2])
np.add.at(n, (i[k], j[k]), 1)
z = np.full((N, N), -32768, np.int16)
z[n > 0] = np.round((soma[n > 0] / n[n > 0] - BASE) * 100).astype(np.int16)
np.savez_compressed(AQUI / "dados" / "solo.npz", z=z, passo=PASSO, x0=X0, y0=Y0, base=BASE)
print("células com solo", int((n > 0).sum()), "de", N * N)
