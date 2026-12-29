"""Mede o embasamento saliente (sapata) no pé das muralhas a sul e a nascente e grava dados/sapatas.json.

    python pipeline/maquetas/moncao/sapatas.py /caminho/nuvem.npy

O Street View de julho de 2026 mostra-o na cortina e no baluarte sul e na cortina sudeste (banco largo de pedra solta, com erva seca
em cima) e no baluarte sudeste (ressalto estreito a c. 2 m do chão). As medidas vêm da nuvem de pontos do LiDAR de 2025, já no
referencial da maqueta (x este, y norte, cota, classe): em cada estação, cota do topo junto ao muro e à beira, cota do chão e
afastamento da beira ao plano do cordão.
"""
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
# (linha, segmento): (de, até, tipo); banco = largo, ressalto = estreito
PANOS = {("S", 1): (13.5, None, "banco"), ("S", 4): (0.0, None, "banco"), ("S", 5): (0.0, None, "banco"), ("S", 6): (0.0, None, "banco"), ("S", 7): (0.0, None, "banco"),
         ("S", 8): (13.5, None, "ressalto"), ("S", 9): (0.0, None, "ressalto"), ("S", 10): (0.0, None, "ressalto"), ("S", 11): (0.0, None, "ressalto")}
# onde se lê o topo junto ao muro: na cortina sul o muro real está 0,5 m mais fora do que o traçado
JUNTO = {("S", 1): (1.4, 1.9), ("S", 4): (0.75, 1.15)}
ALTO_RESSALTO = 2.0     # nos panos em que o muro tapa a leitura do topo: o mesmo ressalto de S9, que se lê inteiro


def mediana(v, k=3):
    v = np.asarray(v, float)
    return np.array([np.nanmedian(v[max(0, i - k):i + k + 1]) for i in range(len(v))])      # janela de c. 35 m: tira carros e arbustos


def main(nuvem):
    P = np.asarray(np.load(nuvem, mmap_mode="r")[:, :3])
    M = json.loads((AQUI / "dados" / "muralhas.json").read_text())
    out = {}
    for (ln, i), (s0, s1, tipo) in PANOS.items():
        a, b = (np.array(p, float) for p in M[ln]["pts"][i:i + 2])
        L = float(np.hypot(*(b - a)))
        u = (b - a) / L
        n = np.array([u[1], -u[0]])
        d = P[:, :2] - a
        s, o = d @ u, d @ n
        q = (s > -1) & (s < L + 1) & (o > 0) & (o < 5)
        s, o, z = s[q], o[q], P[q, 2]
        g = M[ln]["segs"][i]
        alto = z - np.interp(s, g["s"], g["pe"])
        est = np.linspace(s0, s1 or L, max(2, int(round(((s1 or L) - s0) / 5)) + 1))
        R = []
        for c in est:
            w = (np.abs(s - np.clip(c, 3, L - 3)) < 3.0) & (alto < 5)
            H = lambda p, r: float(np.median(z[w & (o >= p) & (o < r)])) if (w & (o >= p) & (o < r)).sum() > 6 else np.nan
            chao = H(3.2, 4.2) if tipo == "banco" else H(1.9, 2.8)
            dentro = H(*JUNTO.get((ln, i), (0.75, 1.15))) if tipo == "banco" else H(0.75, 1.05) if i == 9 else chao + ALTO_RESSALTO
            meio = (dentro + chao) / 2
            oo = np.arange(0.7, 3.4 if tipo == "banco" else 1.6, 0.15)
            hh = np.array([H(p, p + 0.3) for p in oo])
            ac = np.nonzero((hh > meio) & (hh < dentro + 0.6))[0]
            beira = float(oo[ac[-1]] + 0.15) if len(ac) else np.nan
            R.append((dentro, H(beira - 0.65, beira - 0.25) if tipo == "banco" else dentro - 0.08, chao, beira))
        R = np.array(R).T
        R[2] = mediana(np.where(R[2] > np.nanmedian(R[2]) + 2.0, np.nan, R[2]))
        r = [mediana(v) for v in R]
        r[3] = np.where(np.isnan(r[3]), np.nanmedian(r[3]), r[3])
        if i == 11:                       # o ressalto morre no ângulo reentrante: a nuvem lê-o mais baixo e mais estreito (SV51)
            f = est / L
            r[3] = np.interp(f, [0, 0.45, 1], [1.6, 1.6, 1.0])
            r[0] = r[2] + np.interp(f, [0, 0.45, 1], [2.0, 1.9, 1.1])
            r[1] = r[0] - 0.08
        out[f"{ln}{i}"] = {"tipo": tipo, "s": np.round(est, 2).tolist(), "dentro": np.round(r[0], 2).tolist(), "fora": np.round(np.minimum(r[1], r[0] - 0.03), 2).tolist(),
                           "chao": np.round(r[2], 2).tolist(), "beira": np.round(r[3], 2).tolist()}
        print(ln, i, tipo, "alto", np.round(r[1] - r[2], 1), "beira", np.round(r[3], 1))
    for k, seg in (("S4", "S5"), ("S5", "S6"), ("S6", "S7"), ("S8", "S9"), ("S9", "S10"), ("S10", "S11")):      # nos ângulos as duas faces acabam à mesma cota
        for c in ("dentro", "fora", "chao"):
            out[k][c][-1] = out[seg][c][0] = round((out[k][c][-1] + out[seg][c][0]) / 2, 2)
    (AQUI / "dados" / "sapatas.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
