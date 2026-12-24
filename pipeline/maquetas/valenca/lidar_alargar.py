"""Fortaleza de Valença: alarga dados/lidar.npz para a base redonda (24 dez. 2026).

A grelha antiga (x ±290, y ±470, no referencial da maqueta) não leva o disco da base nova, com o centro em (-4, 0) e
440 m de raio (o de (8, 18) e 435 m deixava de fora o canto SO do caminho coberto, em (-247, -362)): passa a ±470 × ±470, com o mesmo passo, as mesmas linhas e o mesmo formato (meiox, meioy), por isso o
construir.py, o tracar.py e o kit/chao.py leem-na sem mudanças. Dentro da grelha antiga os valores são os mesmos,
célula a célula (MDT e MDS oficiais da DGT de 50 cm, classes e árvores); fora dela, onde não há MDT/MDS da DGT nesta
pasta, saem da nuvem de pontos das mesmas folhas (LO-157562 e LO-157563, voo de 2025), como no lidar_alargar.py do
Lindoso:
- MDT: média dos pontos de solo (classe 2) e de água (9) em cada célula, com os buracos (casas, copas)
  tapados por convolução normalizada
  (bate melhor com o MDT da DGT do que a triangulação: 92 % contra 89 % das células a menos de 0,25 m); na água, a cota é a mediana do rio (o laser dá o espelho com ruído);
- MDS: o ponto mais alto das classes 1–6 (e 9);
- classe: a do ponto mais alto, com a água em 9 (a grelha antiga não tem água);
- árvores: as copas novas só na zona nova, com a mesma conta do lidar.py.
A cor do ponto mais alto da zona nova junta-se a dados/orto.jpg (a parte antiga é a mesma imagem, recomprimida só se
a grelha crescer).

    pip install "laspy[lazrs]" pyproj numpy scipy pillow
    python pipeline/maquetas/valenca/lidar_alargar.py /mnt/project-files
"""
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
LAT0, LON0 = 42.030224, -8.645232
KX, KY = 111320 * math.cos(math.radians(LAT0)), 110574
CENTRO = (-40.0, 10.0)
MEIO = 470.0
PASSO = 0.5
BASE_C, BASE_R = (-4.0, 0.0), 440.0  # a base redonda
FOLHAS = ("LO-157562-07-2025_v05.laz", "LO-157563-07-2025_v05.laz")


def ler(pasta):
    """Pontos das duas folhas no referencial da maqueta (lê cada LAZ uma só vez; /tmp guarda a leitura)."""
    guarda = Path("/tmp/valenca-pontos.npz")
    if guarda.exists():
        d = np.load(guarda)
        return {k: d[k] for k in d.files}
    import laspy
    from pyproj import Transformer
    inv = Transformer.from_crs(3763, 4326, always_xy=True)
    e0, n0 = Transformer.from_crs(4326, 3763, always_xy=True).transform(LON0 + CENTRO[0] / KX, LAT0 + CENTRO[1] / KY)
    partes = []
    for f in FOLHAS:
        with laspy.open(Path(pasta) / f) as r:
            for ch in r.chunk_iterator(3_000_000):
                x, y, c = np.asarray(ch.x), np.asarray(ch.y), np.asarray(ch.classification)
                m = (abs(x - e0) < MEIO + 10) & (abs(y - n0) < MEIO + 10) & (((c >= 1) & (c <= 6)) | (c == 9))
                if not m.any():
                    continue
                lon, lat = inv.transform(x[m], y[m])
                cor = np.stack([np.asarray(ch[k])[m] // 256 for k in ("red", "green", "blue")], 1).astype(np.uint8)
                partes.append(((lon - LON0) * KX - CENTRO[0], (lat - LAT0) * KY - CENTRO[1],
                               np.asarray(ch.z)[m].astype(np.float32), c[m].astype(np.uint8), cor))
    d = dict(zip(("x", "y", "z", "c", "rgb"), (np.concatenate(p) for p in zip(*partes))))
    np.savez(guarda, **d)
    return d


def tapar(v, ok):
    """Buracos de v (onde ~ok) com a média alisada dos vizinhos, da escala fina à larga."""
    out, falta, w = v.copy(), ~ok, ok.astype(float)
    for s in (1.0, 2.0, 4.0, 8.0, 16.0):
        den = ndi.gaussian_filter(w, s)
        pega = falta & (den > 0.05)
        out[pega] = (ndi.gaussian_filter(np.where(ok, v, 0.0), s) / np.maximum(den, 1e-9))[pega]
        falta &= ~pega
    if falta.any():
        _, (a, b) = ndi.distance_transform_edt(falta, return_indices=True)
        out[falta] = out[a, b][falta]
    return out


def rasterizar(p):
    n = int(2 * MEIO / PASSO) + 1
    g = [np.round((p[k] + MEIO) / PASSO).astype(int) for k in ("x", "y")]
    ok = (g[0] >= 0) & (g[0] < n) & (g[1] >= 0) & (g[1] < n)
    i, z, c, rgb = g[1][ok] * n + g[0][ok], p["z"][ok].astype(float), p["c"][ok], p["rgb"][ok]
    solo = (c == 2) | (c == 9)
    cont = np.bincount(i[solo], minlength=n * n)
    mdt = (np.bincount(i[solo], z[solo], minlength=n * n) / np.maximum(cont, 1)).reshape(n, n)
    o = np.argsort(z, kind="stable")  # o último a escrever em cada célula é o mais alto
    mds, cls, cor = np.full(n * n, np.nan), np.zeros(n * n, np.uint8), np.zeros((n * n, 3), np.uint8)
    mds[i[o]], cls[i[o]], cor[i[o]] = z[o], c[o], rgb[o]
    mds, cls, cor = mds.reshape(n, n), cls.reshape(n, n), cor.reshape(n, n, 3)
    cheio = np.isfinite(mds)
    mdt = tapar(mdt, cont.reshape(n, n) > 0)
    mds = np.maximum(tapar(np.where(cheio, mds, 0.0), cheio), mdt)
    # água: a mancha do rio (classe 9, fechada), plana à cota da mediana
    agua = ndi.binary_closing(np.pad(cls == 9, 20, mode="edge"), iterations=12)[20:-20, 20:-20]
    agua = ndi.binary_opening(agua, iterations=4)
    lab, k = ndi.label(agua)
    for j in range(1, k + 1):
        m = lab == j
        if m.sum() * PASSO ** 2 < 400:
            continue
        cota = float(np.median(mdt[m & (cls == 9)]))
        baixo = m & (mdt < cota + 0.6)
        print(f"  água: {baixo.sum() * PASSO ** 2:.0f} m² à cota {cota:.2f}")
        mdt[baixo] = cota
        rasa = baixo & (cls != 6) & (mds < cota + 1.0)
        mds[rasa], cls[rasa] = cota, 9
    _, (a, b) = ndi.distance_transform_edt(~cheio, return_indices=True)
    return mdt, mds, cls, cor[a, b], cheio


def main():
    from PIL import Image
    from lidar import arvores
    velho = dict(np.load(AQUI / "dados" / "lidar.npz"))
    if float(velho["meiox"]) == MEIO:
        raise SystemExit("dados/lidar.npz já está alargado")
    base = float(velho["base"])
    mdt, mds, cls, cor, cheio = rasterizar(ler(sys.argv[1]))
    n = mdt.shape[0]
    h, w = velho["mdt"].shape
    c0 = int(round((MEIO - float(velho["meiox"])) / PASSO))
    r0 = int(round((MEIO - float(velho["meioy"])) / PASSO))
    dent = np.zeros((n, n), bool)
    dent[r0:r0 + h, c0:c0 + w] = True
    novo = {"mdt": np.round((mdt - base) * 100).astype(np.int16), "mds": np.round((mds - base) * 100).astype(np.int16), "classe": cls}
    # o método contra a DGT, dentro da grelha antiga (onde fica a da DGT)
    for k in ("mdt", "mds"):
        d = (novo[k][dent].astype(float) - velho[k].ravel()) / 100
        print(f"  {k} da nuvem - DGT: mediana {np.median(d):+.3f} m, p05 {np.percentile(d, 5):+.2f}, p95 "
              f"{np.percentile(d, 95):+.2f}, |d| < 0,25 m em {(abs(d) < 0.25).mean():.1%}")
    print(f"  classe igual em {(novo['classe'][dent] == velho['classe'].ravel()).mean():.1%}")
    for k in novo:
        novo[k][r0:r0 + h, c0:c0 + w] = velho[k]
    # costura: nos 8 m de fora da grelha antiga, a nuvem encosta ao valor oficial, sem degrau
    d, (a, b) = ndi.distance_transform_edt(~dent, return_indices=True)
    d = d * PASSO
    faixa = (d > 0) & (d < 8.0)
    for k in ("mdt", "mds"):
        v = novo[k].astype(float)
        dif = velho[k].reshape(h, w)[a - r0, b - c0] / 100.0 + base - (mdt if k == "mdt" else mds)[a, b]
        v += np.where(faixa, np.clip(dif, -3, 3) * 100 * (1 - d / 8.0), 0)
        novo[k] = np.round(v).astype(np.int16)
    novo["mds"] = np.where(dent, novo["mds"], np.maximum(novo["mds"], novo["mdt"]))
    # os cantos, para lá de 20 m da base redonda, não se usam: ficam lisos, para o ficheiro caber no git
    eixo = np.linspace(-MEIO, MEIO, n)
    X, Y = np.meshgrid(eixo, eixo)
    canto = (np.hypot(X - BASE_C[0], Y - BASE_C[1]) > BASE_R + 20) & ~dent
    for k in ("mdt", "mds"):
        novo[k][canto] = (np.round(ndi.gaussian_filter(novo["mdt"].astype(float), 4)[canto] / 10) * 10).astype(np.int16)
    novo["classe"][canto] = 2
    arv = arvores(novo["mdt"] / 100 + base, novo["mds"] / 100 + base, np.where(dent | canto, 0, novo["classe"]), eixo, eixo)
    arv = arv[~((abs(arv[:, 0]) <= float(velho["meiox"])) & (abs(arv[:, 1]) <= float(velho["meioy"])))]
    novo["arvores"] = np.vstack([velho["arvores"], arv]).astype(np.float32)
    for k in ("mdt", "mds", "classe"):
        assert (novo[k][r0:r0 + h, c0:c0 + w] == velho[k]).all(), k
    assert (novo["arvores"][:len(velho["arvores"])] == velho["arvores"]).all()
    dentro = np.hypot(X - BASE_C[0], Y - BASE_C[1]) < BASE_R
    print(f"  grelha antiga: diferença zero em {h * w} células; nova {n} x {n}; árvores {len(velho['arvores'])} + {len(arv)}")
    print(f"  no disco da base: {(cheio | dent)[dentro].mean():.2%} de células com pontos")
    np.savez_compressed(AQUI / "dados" / "lidar.npz", passo=PASSO, meiox=MEIO, meioy=MEIO, base=base, **novo,
                        fonte=str(velho["fonte"]) + "; alargado a x ±470 com a nuvem de pontos (lidar_alargar.py, 24 dez. 2026)")
    # ortoimagem da nuvem: a antiga (meia célula para dentro) no sítio, a zona nova à volta
    im = cor[:-1, :-1][::-1].copy()
    alvo = Image.open(AQUI / "dados" / "orto.jpg").convert("RGB")
    im[r0:r0 + alvo.height, c0:c0 + alvo.width] = np.asarray(alvo)
    Image.fromarray(im).save(AQUI / "dados" / "orto.jpg", quality=90)
    print("  lidar.npz", round((AQUI / "dados" / "lidar.npz").stat().st_size / 1e6, 1), "MB; orto.jpg",
          round((AQUI / "dados" / "orto.jpg").stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
