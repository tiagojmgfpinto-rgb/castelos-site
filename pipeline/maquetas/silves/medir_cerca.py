"""Mede a cerca da vila na nuvem de pontos (dados/cidade.npz, de recortar_cidade.py) e grava dados/cerca.json, que o cerca.py lê.

    python pipeline/maquetas/silves/medir_cerca.py

Cada troço é uma fita sobre o eixo do OSM (dados/muralhas.json): s ao longo, d para fora. A linha da face de fora foi lida no mapa
de alturas da nuvem e afina-se aqui sozinha (o maior degrau a menos de 0,9 m da linha traçada). O topo é a crista medida de 0,5 em
0,5 m, em quatro filas de fora para dentro, sem subir às casas nem às copas (tetos `z_max`).
"""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
P = np.load(AQUI / "dados" / "cidade.npz")["p"].astype(float)
MUR = json.loads((AQUI / "dados" / "muralhas.json").read_text())
SEM_VEG = np.isin(P[:, 3], (1, 2, 6))
FILAS = (0.12, 0.38, 0.62, 0.88)

# Pano poente: referencial próprio (s para sul-sueste desde (−258,5; −235), d para poente)
O_P, B_P = np.array([-258.5, -235.0]), np.array([-241.0, -257.5])
T_P = (B_P - O_P) / np.linalg.norm(B_P - O_P)
N_P = np.array([T_P[1], -T_P[0]])

# troço: (eixo, s0, s1, [(s, d da face de fora)], espessura, teto [(s, z)], merlões?)
TROCOS = {
    "norte_a": ("cerca_norte", 2.0, 72.0, [(2, 0.3), (5, 0.0), (10, -0.8), (15, -1.1), (30, -1.4), (45, -1.9), (55, -2.2), (72, -2.4)], 1.2, [(0, 47.8), (46, 48.0), (56, 50.3), (72, 50.3)], False),
    "norte_b": ("cerca_norte", 77.6, 100.0, [(77.6, -0.3), (100, -0.2)], 2.3, [(0, 55.0)], False),
    "norte_c": ("cerca_norte", 103.4, 126.0, [(103.4, -0.1), (120, 0.0), (126, 0.0)], 2.3, [(0, 57.3)], False),
    "norte_d": ("cerca_norte", 126.0, 186.2, [(126, -0.9), (140, -1.0), (150, -0.4), (155, -0.9), (160, -1.2), (186.2, -1.4)], 1.2, [(0, 54.2)], False),
    "norte_e": ("cerca_norte", 186.2, 207.4, [(186.2, 0.6), (207.4, 1.2)], 1.2, [(0, 53.6)], False),
    "norte_f": ("cerca_norte", 207.4, 239.3, [(207.4, 1.0), (209, 0.4), (223, 0.9), (224, 1.2), (232, 1.6), (239.3, 1.4)], 1.0, [(0, 55.2)], False),
    # até à alcáçova: adarve a 55,0 m e merlões a 57,0 m (nuvem e c090); a crista é regular e monta-se no cerca.py
    "norte_g": ("cerca_norte", 239.3, 290.8, [(239.3, 1.05), (264.7, -0.95), (290.8, 0.45)], 2.6, [(0, 55.0)], True),
    "oeste_b": ("cerca_oeste", 76.5, 107.4, [(76.5, 0.1), (107.4, 0.2)], 1.2, [(0, 40.0)], False),
    "oeste_c": ("cerca_oeste", 112.6, 155.8, [(112.6, 0.1), (128, 0.0), (140, 0.4), (142, 1.5), (147, 1.5), (149, 0.9), (155.8, 1.2)], 1.2, [(0, 44.3), (155.8, 45.0)], False),
    "sul_a": ("cerca_sul", 0.3, 87.4, [(0, 2), (18, 2), (25, 1.1), (32, 0.5), (45, 0.5), (50, 1), (56, 1.6), (62, 2.2), (66, 1.6), (68, 1), (75, -0.2), (80, -1.5), (87.4, -1.8)], 1.4,
              [(0, 28.6), (62, 29.6), (75, 28.8), (87.4, 28.6)], False),
    "sul_b": ("cerca_sul", 91.8, 97.3, [(91.8, -0.1), (95.5, 0.9), (97.3, 0.2)], 1.4, [(0, 28.8)], False),
    "leste": ("cerca_leste", 0.2, 33.0, [(0, 0.5), (33, 0.5)], 1.4, [(0, 46.8)], False),
}


def projetar(E):
    """s e d de toda a nuvem em relação à linha partida E (d à esquerda, isto é, para fora da vila)."""
    E = np.asarray(E, float)
    L = np.linalg.norm(np.diff(E, axis=0), axis=1)
    S = np.r_[0, np.cumsum(L)]
    melhor, s, d = np.full(len(P), 1e9), np.zeros(len(P)), np.zeros(len(P))
    for i in range(len(L)):
        t = (E[i + 1] - E[i]) / L[i]
        r = P[:, :2] - E[i]
        a, b = r @ t, r @ np.array([-t[1], t[0]])
        ac = np.clip(a, 0, L[i])
        q = np.hypot(a - ac, b)
        k = q < melhor
        melhor[k], s[k], d[k] = q[k], S[i] + ac[k], b[k]
    d = np.where(np.abs(melhor - np.abs(d)) < 0.35, d, 99.0)
    return s, d, S


def no_eixo(E, S, s, d):
    E = np.asarray(E, float)
    i = int(np.clip(np.searchsorted(S, s, side="right") - 1, 0, len(E) - 2))
    t = (E[i + 1] - E[i]) / np.linalg.norm(E[i + 1] - E[i])
    return E[i] + t * (s - S[i]) + np.array([-t[1], t[0]]) * d


def preencher(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    return np.interp(np.arange(len(v)), np.flatnonzero(ok), v[ok]) if ok.any() else v


def afinar(s, d, ss, linha):
    """d da face de fora em cada estação: o maior degrau da nuvem a menos de 0,9 m da linha traçada."""
    out = []
    for a, g in zip(ss, linha):
        k = (np.abs(s - a) < 0.5) & (np.abs(d - g) < 1.5)
        ds, zs = d[k], P[k, 2]
        best, val = np.nan, 1.0
        for x in np.arange(g - 0.9, g + 0.91, 0.15):
            dentro, fora = zs[(ds < x) & (ds > x - 0.5)], zs[(ds > x) & (ds < x + 0.5)]
            if len(dentro) > 3 and len(fora) > 3:
                h = np.median(dentro) - np.median(fora)
                if h > val:
                    best, val = x, h
        out.append(best)
    out = np.array(out)
    if np.isfinite(out).sum() < 0.3 * len(out):
        return np.asarray(linha, float)
    out = np.where(np.isfinite(out), out, linha)
    return ndi.gaussian_filter1d(ndi.median_filter(out, 9, mode="nearest"), 2.0, mode="nearest")


def crista(s, d, ss, df, dd, teto=None, veg=False, raio=0.3):
    """Topo (4 filas, de fora para dentro) em cada estação."""
    filas = []
    base = np.ones(len(P), bool) if veg else SEM_VEG
    for f in FILAS:
        v = []
        for a, x0, x1 in zip(ss, df, dd):
            x = x0 + (x1 - x0) * f
            k = base & (np.abs(s - a) < raio) & (np.abs(d - x) < 0.22)
            v.append(np.percentile(P[k, 2], 70) if k.sum() > 1 else np.nan)
        filas.append(ndi.median_filter(preencher(v), 3, mode="nearest"))
    z = np.array(filas)
    for j in range(4):
        if not np.isfinite(z[j]).all():
            z[j] = z[np.isfinite(z).all(1)][0]
    if teto is not None:
        z = np.minimum(z, teto)
    return z


def topo_torre(cantos, passo=0.5, z_min=0.0):
    """Alturas do topo de uma torre numa grelha u × v (u de cantos[0] para cantos[1])."""
    c = np.asarray(cantos, float)
    u, v = c[1] - c[0], c[3] - c[0]
    Lu, Lv = np.linalg.norm(u), np.linalg.norm(v)
    r = P[:, :2] - c[0]
    a, b = r @ (u / Lu), r @ (v / Lv)
    nu, nv = int(round(Lu / passo)), int(round(Lv / passo))
    g = np.full((nv + 1, nu + 1), np.nan)
    k = (a > -0.3) & (a < Lu + 0.3) & (b > -0.3) & (b < Lv + 0.3) & (P[:, 2] > z_min)
    A, B, Z = a[k], b[k], P[k, 2]
    for j in range(nv + 1):
        for i in range(nu + 1):
            q = (np.abs(A - np.clip(i * Lu / nu, 0.2, Lu - 0.2)) < 0.3) & (np.abs(B - np.clip(j * Lv / nv, 0.2, Lv - 0.2)) < 0.3)
            if q.sum():
                g[j, i] = np.percentile(Z[q], 60)
    falta = ~np.isfinite(g)
    idx = ndi.distance_transform_edt(falta, return_distances=False, return_indices=True)
    g = g[tuple(idx)]
    return np.round(g, 2).tolist()


def main():
    out = {"trocos": {}, "torres": {}}
    cache = {}
    for nome, (eixo, s0, s1, linha, esp, teto, merl) in TROCOS.items():
        E = np.array(MUR["cerca"][eixo]["eixo"], float)
        if eixo not in cache:
            cache[eixo] = projetar(E)
        s, d, S = cache[eixo]
        ss = np.linspace(s0, s1, max(int(round((s1 - s0) / 0.5)), 2) + 1)
        l0 = np.interp(ss, *zip(*linha))
        df = afinar(s, d, ss, l0) if nome != "leste" and not merl else l0
        z = ndi.median_filter(crista(s, d, ss, df, df - esp, np.interp(ss, *zip(*teto))), (1, 5), mode="nearest")
        # muro de contenção: a crista não desce do chão de dentro (percentil baixo da nuvem, 1 a 3 m para dentro), nem do de fora + 1 m
        chao = lambda a, x0, x1, q: (np.percentile(P[k, 2], q) if (k := SEM_VEG & (np.abs(s - a) < 0.8) & (d > x0) & (d < x1)).sum() > 3 else np.nan)   # noqa: B023, E731
        cd = ndi.median_filter(preencher([chao(a, x - esp - 2.0, x - esp, 15) for a, x in zip(ss, df)]), 5)
        cf = ndi.median_filter(preencher([chao(a, x + 0.4, x + 1.8, 30) for a, x in zip(ss, df)]), 5)
        z = np.maximum(z, np.minimum(np.maximum(cd + 0.15, cf + 1.0), np.interp(ss, *zip(*teto))))
        fora = np.array([no_eixo(E, S, a, x) for a, x in zip(ss, df)])
        dentro = np.array([no_eixo(E, S, a, x - esp) for a, x in zip(ss, df)])
        out["trocos"][nome] = dict(fora=np.round(fora, 2).tolist(), dentro=np.round(dentro, 2).tolist(), topo=np.round(z, 2).tolist(), s=np.round(ss, 2).tolist())
        print(f"{nome:8s} {s1 - s0:5.1f} m  face {np.abs(df - l0).max():.2f}  topo {np.percentile(z, 5):.1f}–{np.percentile(z, 95):.1f}")
    # pano poente: faces direitas (lidas na nuvem de 0,25 m), a afastarem-se ligeiramente do eixo, 2,8 a 3 m de largo
    r = P[:, :2] - O_P
    s, d = r @ T_P, r @ N_P
    ss = np.arange(-17.4, 28.41, 0.5)
    df = np.interp(ss, [-17.4, 28.4], [-0.85, 1.85])
    dd = np.interp(ss, [-17.4, 10.0, 28.4], [-2.95, -2.70, -1.0])
    dd = np.where((ss > -6.4) & (ss < 5.3), -1.15, dd)            # aqui a casa amarela assenta no muro: só se vê a orla
    z = crista(s, d, ss, df, dd, np.interp(ss, [-17.4, -6.5, 1.0, 2.0, 8.2, 28.4], [36.9, 36.9, 37.0, 37.9, 37.9, 37.2]), veg=True)
    fora, dentro = O_P + ss[:, None] * T_P + df[:, None] * N_P, O_P + ss[:, None] * T_P + dd[:, None] * N_P
    out["trocos"]["poente"] = dict(fora=np.round(fora, 2).tolist(), dentro=np.round(dentro, 2).tolist(), topo=np.round(z, 2).tolist(), s=np.round(ss, 2).tolist())
    print("poente", " ".join("%.1f" % x for x in z[1]))
    # torres: retângulo ajustado à nuvem (percentis 1–99) e topo em grelha
    T = {
        "sudoeste": ([[-250.83, -258.42], [-246.24, -255.49], [-249.14, -250.94], [-253.73, -253.87]], 33.0),
        "norte_2": ([[-158.3, 43.55], [-154.0, 45.75], [-156.35, 50.05], [-160.7, 47.85]], 56.5),
        "norte_3": ([[-204.13, 6.98], [-200.66, 10.51], [-204.05, 13.84], [-207.52, 10.31]], 56.0),
        "norte_4": ([[-219.6, -13.75], [-217.25, -10.9], [-220.2, -8.45], [-222.55, -11.2]], 56.0),
        "norte_5": ([[-239.6, -32.3], [-237.0, -29.8], [-239.4, -27.4], [-242.0, -29.9]], 50.0),
        "oeste_2": ([[-315.75, -177.24], [-309.2, -172.65], [-313.65, -166.3], [-320.2, -170.89]], 45.0),
    }
    for nome, (c, zmin) in T.items():
        g = topo_torre(c, z_min=zmin)
        out["torres"][nome] = dict(cantos=c, topo=g)
        a = np.array(g)
        print(nome, "lados", *(round(float(np.linalg.norm(np.subtract(c[1], c[k]))), 2) for k in (0, 2)), "topo", a.min(), np.median(a), a.max())
    (AQUI / "dados" / "cerca.json").write_text(json.dumps(out))
    print("dados/cerca.json", (AQUI / "dados" / "cerca.json").stat().st_size)


if __name__ == "__main__":
    main()
