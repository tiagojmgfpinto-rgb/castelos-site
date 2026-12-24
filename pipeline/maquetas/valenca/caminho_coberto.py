"""Fortaleza de Valença: a crista do caminho coberto (o parapeito de terra onde a esplanada acaba, antes do
degrau para o caminho que corre por cima da contraescarpa). O degrau é baixo (0,3 a 1,6 m) e por isso não
aparece no tracar.py. O traçado foi lido à mão no relevo do MDT; cada metro ajusta-se à quebra mais forte até
3 m para cada lado e mede-se a cota da crista e a do caminho. Grava dados/caminho_coberto.json:
[{"nome", "linha": [[x, y, z da crista, z do caminho]]}] com o fosso do lado do caminho.

Uso:
    python pipeline/maquetas/valenca/caminho_coberto.py
"""
import json

import numpy as np
import shapely
from scipy import ndimage as ndi

import tracar as t

# o fosso fica do lado do centro da praça
TROCOS = {
    "Fonte da Vila NO": [(-46, 320), (-79, 297), (-106, 277), (-64, 211), (-78, 196), (-55, 181), (-54, 147), (-52, 115), (-45, 82)],
    "revelim da Fonte da Vila SO": [(-92, 22), (-47, -17), (-39, -27), (-37, -55), (-45, -79), (-95, -152)],
    "obra a poente O": [(-242, -217), (-187, -250), (-232, -345)],
    "obra a poente S": [(-210, -374), (-114, -381)],
    "revelim da Coroada": [(-46, -414), (-22, -409), (0, -425)],
    "Coroada SE": [(70, -377), (120, -378), (118, -268), (143, -256), (122, -238), (150, -165)],
    "Gaviarra e Faro E": [(152, 362), (152, 307), (167, 285), (210, 250), (201, 150)],
    "revelim do Sol E": [(226, -30), (235, -70)],
}


def main():
    M = ndi.gaussian_filter(t.MDT, 0.6)
    out = []
    for nome, pts in TROCOS.items():
        g = shapely.LineString(pts)
        n = max(3, int(g.length) + 1)
        p = np.array([g.interpolate(s, normalized=True).coords[0] for s in np.linspace(0, 1, n)])
        v = np.gradient(p, axis=0)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        nr = np.stack([-v[:, 1], v[:, 0]], 1)
        # o lado do fosso é o do centro da praça (o traçado contorna-a)
        nr *= np.sign(((np.array([0, -20.0]) - p) * nr).sum(1).mean())
        d = np.arange(-6, 7.01, 0.25)
        z = t.amostra(M, *(p[:, None] + nr[:, None] * d[None, :, None]).transpose(2, 0, 1))
        # quebra: a cota aqui menos a de 2 m mais para dentro, com o lado de fora sem subir
        k = np.arange(12, 37)
        q = np.stack([z[:, i] - z[:, i + 8] - 0.5 * np.maximum(z[:, i - 6] - z[:, i], 0) for i in k], 1) - 0.03 * np.abs(d[k])
        i = k[np.argmax(ndi.uniform_filter1d(q, 5, axis=0, mode="nearest"), 1)]
        s = ndi.median_filter(d[i], 9, mode="nearest")
        xy = p + nr * s[:, None]
        zc = ndi.median_filter(t.amostra(M, *xy.T), 5, mode="nearest")
        zi = ndi.median_filter(t.amostra(M, *(xy + nr * 2.0).T), 5, mode="nearest")
        fica = np.arange(0, n, 3).tolist() + [n - 1]
        out.append({"nome": nome, "linha": np.round(np.c_[xy, zc, zi][sorted(set(fica))], 2).tolist()})
        dg = zc - zi
        print(f"{nome}: {g.length:.0f} m, crista {np.median(zc):.1f}, degrau p25/50/75 {np.percentile(dg, [25, 50, 75]).round(2)}, com degrau > 0,25 m: {(dg > .25).mean():.0%}")
    (t.AQUI / "dados" / "caminho_coberto.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
