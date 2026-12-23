"""Peniche: a arriba de calcário e os rochedos (c07, c08, c11, c57, c58, c62, c66).

A costa não cabe numa grelha de alturas: tem faces a prumo, fendas, consolas e grutas. O relevo passa a um volume (campo de
distâncias) e é talhado em células de 0,25 m como uma massa contínua: duas famílias de fraturas inclinadas, a espaços
desiguais de 2 a 7 m, separam panos que saem ou recuam 0,2 a 0,8 m; bancadas onduladas mal marcadas; lascas de faces planas e
rugosidade em duas escalas; e as grutas à cota da água nos sítios em que as fotografias as mostram.
Junto às muralhas e às bocas do túnel a rocha fica no sítio exato do relevo, e nas bordas mergulha por baixo do chão.
"""
import math

import numpy as np
import shapely
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, cKDTree

from kit.texturas import fbm

from .base import CONTORNO, GRUPOS, LPASSO, LXS, LYS, MATS, MEDIDAS, NIVEL, XG, YG, amostra, bpy

HG, H = 0.4, 0.25      # lado das células do relevo liso e do volume talhado
ZB, ZT_ = NIVEL - 1.6, 20.0
TRIANGULOS, ANGULO = 114000, 9      # malha final e ângulo (graus) a partir do qual uma aresta fica viva

# grutas à cota da água: (x, y da boca, largura, altura do teto, fundura, soleira), em metros. As três primeiras medem-se na c07
# (px 710, 795 e 875 da V03), as outras na c11 (px 735, 1040, 258 e 115 da V04)
GRUTAS = [(10.4, -63.5, 6.6, 5.6, 4.6, 0.0), (13.2, -55.7, 2.7, 6.4, 4.2, 0.0), (16.2, -48.7, 3.4, 5.0, 4.0, 0.0),
          (-50.4, -50.4, 11.0, 3.8, 5.0, 0.0), (-30.0, -64.7, 4.4, 3.0, 3.4, 1.8), (-80.5, -24.0, 7.6, 1.9, 3.6, 0.0), (-93.4, -23.2, 5.2, 2.1, 3.6, 0.0)]


def ruido3(P, escala, semente, oitavas=2):
    """Ruído de valor a três dimensões, de -1 a 1. `escala` em metros (um número ou três)."""
    g = np.random.default_rng(semente).uniform(-1, 1, (32, 32, 32))
    r, a, s = np.zeros(len(P)), 1.0, 0.0
    for o in range(oitavas):
        r += a * ndi.map_coordinates(g, (P / np.asarray(escala, float) * 2 ** o + 7.3 * o).T, order=1, mode="grid-wrap")
        s, a = s + a, a * 0.5
    return r / s


def _trocos(u, menor, maior, semente):
    """Divide uma direção em troços desiguais: índice, meio, distância à junta mais próxima e índice dela."""
    g = np.random.default_rng(semente)
    e = np.concatenate([[u.min() - maior], u.min() - maior + np.cumsum(g.uniform(menor, maior, int(np.ptp(u) / menor) + 8))])
    i = np.clip(np.searchsorted(e, u) - 1, 0, len(e) - 2)
    a, b = u - e[i], e[i + 1] - u
    return i, (e[i] + e[i + 1]) / 2, np.minimum(a, b), np.where(a < b, i, i + 1)


def _sorte(semente, *ind):
    """Valor ao acaso (0 a 1) por combinação de índices."""
    x = sum((k + 1.0) * c for k, c in zip(ind, (12.9898, 78.233, 37.719))) + semente * 4.137
    return np.modf(np.abs(np.sin(x) * 43758.5453))[0]


def _planos(base, P, up, grupo):
    """Troca o campo liso, em cada bloco, pelo plano que melhor o segue: as faces ficam direitas e as arestas vivas. Um bloco
    da beira tem dois planos, o da parede e o do topo, e fica com o que estiver mais para dentro."""
    n = grupo.max() + 1
    out = np.full(len(P), 9.0)
    c0 = np.stack([np.bincount(grupo, P[:, k], n) for k in range(3)], 1) / np.maximum(np.bincount(grupo, minlength=n), 1)[:, None]
    Q = P - c0[grupo]
    for parede, lado in ((True, up < 0.62), (False, up >= 0.62)):
        s = lado & (np.abs(base) < 0.7)
        g, q, y = grupo[s], Q[s], base[s]
        m = np.bincount(g, minlength=n).astype(float)
        med = np.stack([np.bincount(g, q[:, k], n) for k in range(3)], 1) / np.maximum(m, 1)[:, None]
        ym = np.bincount(g, y, n) / np.maximum(m, 1)
        d, e = q - med[g], y - ym[g]
        A = np.stack([[np.bincount(g, d[:, i] * d[:, j], n) for j in range(3)] for i in range(3)]).transpose(2, 0, 1)
        A += np.eye(3) * (0.02 * m + 1)[:, None, None]
        c = np.linalg.solve(A, np.stack([np.bincount(g, d[:, i] * e, n) for i in range(3)], 1)[..., None])[..., 0]
        if parede:
            c[:, 2] *= 0.25                   # as paredes quase a prumo
        tem = m > 60
        v = ym[grupo] + np.einsum("ij,ij->i", c[grupo], Q - med[grupo])
        out = np.where(tem[grupo], np.minimum(out, v), out)
    return np.where(out > 8, base, out)


# sítios onde as fendas finas e as lascas davam dentes: (x, y, raio) — a poente do Fortim e junto ao arco com mata-cães
CALMA = [(-25.0, -72.5, 9.5), (-61.5, -27.0, 8.5)]


def talhe(P, up, base):
    """O campo talhado: panos direitos entre fendas inclinadas, bancadas, lascas e rugosidade (metros; positivo é rocha)."""
    onda = np.stack([0.45 * ruido3(P, 8.0, 11 + q, 2) + 0.13 * ruido3(P, 1.4, 53 + q, 2) for q in (0, 1)], 1)
    x, y, z = P[:, 0] + onda[:, 0], P[:, 1] + onda[:, 1], P[:, 2]
    lon = np.column_stack([P[:, :2], np.zeros(len(P))])
    # as fendas inclinam-se 5 a 20 graus, para um lado ou para o outro conforme o sítio
    i1, i2 = 0.10 + 0.30 * ruido3(lon, 17.0, 13), -0.06 + 0.32 * ruido3(lon, 15.0, 14)
    a, b = 0.42, 0.42 + 1.25
    u = x * math.cos(a) + y * math.sin(a) + i1 * (z - 6)
    v = x * math.cos(b) + y * math.sin(b) + i2 * (z - 6)
    i, um, du, ju = _trocos(u, 2.0, 7.0, 21)
    j, vm, dv, jv = _trocos(v, 2.0, 7.0, 22)
    w = z + 0.07 * P[:, 0] + 0.04 * P[:, 1] + 0.45 * ruido3(P, 9.0, 15) + 0.12 * ruido3(P, 1.2, 55) + 1.6 * (_sorte(3, i, j) - 0.5)
    k, wm, dw, jw = _trocos(w, 2.0, 5.0, 23)
    _, g = np.unique(i * 1000003 + j * 1009 + k, return_inverse=True)
    f = _planos(base, P, up, g.ravel())
    D = 0.95 * (_sorte(5, i, j) - 0.5) + 0.50 * (_sorte(6, i, j, k) - 0.5)
    calma = np.max([np.clip((r_ - np.hypot(P[:, 0] - a_, P[:, 1] - b_)) / 2.5, 0, 1) for a_, b_, r_ in CALMA], axis=0)
    D += 0.12 * (_sorte(7, i, j) - 0.5) * (u - um) * 2 + 0.12 * (_sorte(8, i, j) - 0.5) * (v - vm) * 2 + 0.10 * (_sorte(9, i, j, k) - 0.6) * (w - wm) * 2
    # panos partidos em lascas altas (c58): segunda ordem de fendas, só nalgumas zonas
    zona = ruido3(P, (9, 9, 14), 16) > -0.02
    i_, _, d_, _ = _trocos(u * 0.8 + v * 0.6, 0.8, 2.6, 24)
    k_, _, dk_, _ = _trocos(w + 0.9 * _sorte(2, i_), 1.6, 4.6, 25)
    D += zona * (0.42 * (_sorte(10, i_, k_) - 0.5))
    # terceira ordem: degraus curtos ao longo das mesmas fendas, de arestas direitas
    zona = ruido3(P, (5, 5, 6), 26) > 0.08
    p_, _, d_, _ = _trocos(u - 0.25 * v, 0.5, 1.9, 27)
    q_, _, _, _ = _trocos(v + 0.3 * u, 0.5, 1.9, 28)
    k_, _, dk_, _ = _trocos(w + 1.3 * _sorte(4, p_, q_) + 0.1 * u, 0.9, 3.8, 29)
    D += zona * (1 - 0.8 * calma) * (0.34 * (_sorte(11, p_, q_, k_) - 0.5))
    # lascas de faces planas e arestas vivas
    for cel, inc, sem in ((1.9, 0.045, 31), (0.8, 0.05, 32)):
        g = np.random.default_rng(sem)
        lo, hi = P.min(0) - cel, P.max(0) + cel
        G = np.stack(np.meshgrid(*[np.arange(p, q, cel) for p, q in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3)
        G = G + g.uniform(-0.48, 0.48, G.shape) * cel
        _, q = cKDTree(G).query(P, workers=4)
        n = g.normal(0, inc, G.shape)
        D += (1 - 0.8 * calma) * np.einsum("ij,ij->i", n[q], P - G[q]) + 0.05 * cel * (g.random(len(G))[q] - 0.5)
    D += 0.04 * ruido3(P, 1.1, 17, 2) + 0.04 * ruido3(P, 0.5, 18, 1)
    # fendas de largura e fundura desiguais, que se perdem e voltam
    for d, jn, s_ in ((du, ju, 41), (dv, jv, 42)):
        abre = np.clip(ruido3(P + s_, (3, 3, 5), 19) * 2.2 + 0.30 + 0.6 * _sorte(s_ + 9, jn), 0, 1)
        lar, fun = 0.14 + 0.14 * _sorte(s_, jn) ** 2, 0.35 + 1.3 * _sorte(s_ + 5, jn) ** 2
        D -= abre * (1 - 0.9 * calma) * fun * np.clip(1.15 - d / lar, 0, 1)
    D -= 0.25 * np.clip(ruido3(P, (6, 6, 3), 20) * 2.2 + 0.1, 0, 1) * np.clip(1.1 - dw / 0.2, 0, 1)
    # nos topos a rocha segue o relevo
    f, D = f + (base - f) * 0.4 * calma, D * (1 - 0.4 * calma)
    return f + D * (1 - 0.6 * np.clip((up - 0.55) / 0.35, 0, 1))


def escavar(Z, ingreme, longe, chao_fica, penedos=()):
    """Malha da arriba. Z é o relevo (grelha do LiDAR), `ingreme` a máscara das encostas de rocha da costa e `longe` a
    distância (m) às muralhas, pontes e bocas do túnel; `chao_fica` marca o chão que continua para lá da rocha. Devolve
    (vértices, faces, função da sombra: 0 à vista, 1 no fundo de uma fenda ou gruta)."""
    zona = ndi.binary_dilation(ingreme, iterations=8) & (longe > 0)          # 4 m para cada lado
    for x, y, r_, _ in penedos:
        zona |= np.hypot(XG - x, YG - y) < r_ + 3
    zona &= shapely.contains_xy(CONTORNO.buffer(-0.05), XG, YG)
    borda = ndi.distance_transform_edt(zona) * LPASSO
    ao_chao = ndi.distance_transform_edt(~chao_fica) * LPASSO
    # o LiDAR a 0,5 m deita as faces: entre o pé e a beira a encosta endireita-se, longe dos muros
    fora = np.where(longe > 0.8, Z, -9.0)              # o terrapleno de dentro das muralhas não conta
    hi = np.maximum(ndi.gaussian_filter(ndi.maximum_filter(fora, 13), 1.5), NIVEL)
    ingr = np.hypot(*np.gradient(ndi.gaussian_filter(Z, 1.5), LPASSO))
    lo_ = np.maximum(ndi.gaussian_filter(ndi.minimum_filter(Z, 13), 2.0), NIVEL - 1.2)
    t = np.clip((Z - lo_) / np.maximum(hi - lo_, 0.5), 0, 1)
    k = np.clip((longe - 1.0) / 2.0, 0, 1) * np.clip((borda - 0.5) / 2.0, 0, 1) * np.clip((ao_chao - 0.3) / 1.5, 0, 1) * np.clip((hi - lo_ - 2.5) / 2.0, 0, 1) * np.clip((ingr - 0.6) / 0.5, 0, 1)
    Zp = Z + k * (lo_ + (hi - lo_) * np.clip((t - 0.46) * 2.4 + 0.5, 0, 1) - Z) * (Z > NIVEL - 1.2)
    r, c = np.nonzero(zona)

    def eixos(h):
        return np.arange(LXS[c.min()] - 1, LXS[c.max()] + 1, h), np.arange(LYS[r.min()] - 1, LYS[r.max()] + 1, h), np.arange(ZB, ZT_, h)
    xs, ys, zs = eixos(HG)
    X, Y = np.meshgrid(xs, ys)
    alt = amostra(Zp, X, Y).astype(np.float32)
    # distância com sinal (positiva dentro da rocha)
    ocup = zs[None, None, :] < alt[..., None]
    sdf = (ndi.distance_transform_edt(ocup) - ndi.distance_transform_edt(~ocup)).astype(np.float32) * HG
    # a distância vertical ao topo dá a cota certa nos sítios quase de nível
    vert = alt[..., None] - zs[None, None, :].astype(np.float32)
    k = np.abs(vert) < 1.2
    sdf[k] = np.where(np.abs(vert[k]) < np.abs(sdf[k]) + HG * 0.6, vert[k], sdf[k])
    del vert, ocup, k
    for x, y, r_, h_ in penedos:           # os penedos grandes saem do mesmo volume e levam a mesma fratura
        a, b = np.searchsorted(xs, [x - r_ - 3, x + r_ + 3]), np.searchsorted(ys, [y - r_ - 3, y + r_ + 3])
        q = np.sqrt((((X[b[0]:b[1], a[0]:a[1]] - x) / r_) ** 2 + ((Y[b[0]:b[1], a[0]:a[1]] - y) / (r_ * 0.8)) ** 2)[..., None]
                    + ((zs - NIVEL + 0.5) / (h_ + 0.5)) ** 2)
        s_ = sdf[b[0]:b[1], a[0]:a[1]]
        np.maximum(s_, (1 - q) * min(r_ * 0.8, h_), out=s_)
    liso, fino = ndi.gaussian_filter(sdf, 0.55 / HG), ndi.gaussian_filter(sdf, 0.35 / HG)
    grad = [ndi.sobel(ndi.gaussian_filter(sdf, 1.2 / HG), axis=a) for a in (1, 0, 2)]

    def ler(G, q):
        return ndi.map_coordinates(G, [(q[:, 1] - ys[0]) / HG, (q[:, 0] - xs[0]) / HG, (q[:, 2] - zs[0]) / HG], order=1, mode="nearest")
    # volume fino, só na faixa perto da superfície
    fx, fy, fz = eixos(H)
    XF, YF = np.meshgrid(fx, fy)
    bo, lo, ac = amostra(borda, XF, YF), amostra(longe, XF, YF), amostra(ao_chao, XF, YF)
    perto = bo > 0
    J, I = np.nonzero(perto)
    col = np.column_stack([fx[I], fy[J]])
    vol = np.full((len(fy), len(fx), len(fz)), -3.0, np.float32)
    grutas = _grutas(ler, grad)
    FAIXA = []
    for a in range(0, len(fz), 8):
        ks = np.arange(a, min(a + 8, len(fz)))
        P = np.column_stack([np.repeat(col, len(ks), 0), np.tile(fz[ks], len(col))])
        base = ler(liso, P)
        f = np.where(base > 0, 3.0, -3.0).astype(np.float32)
        m = np.nonzero(np.abs(base) < 2.6)[0]
        p, cj, ci = P[m], np.repeat(J, len(ks))[m], np.repeat(I, len(ks))[m]
        if len(m):
            n = np.stack([ler(G, p) for G in grad], 1)
            up = -n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-6)
            f[m] = base[m]
            FAIXA.append((p, up, a, m, len(P), cj, ci))
        vol[np.repeat(J, len(ks)), np.repeat(I, len(ks)), np.tile(ks, len(J))] = f
    # o talhe faz-se de uma vez, para as fendas terem continuidade de alto a baixo
    p, up = np.vstack([q[0] for q in FAIXA]), np.concatenate([q[1] for q in FAIXA])
    cj, ci = np.concatenate([q[5] for q in FAIXA]), np.concatenate([q[6] for q in FAIXA])
    FAIXA.clear()
    D = talhe(p, up, ler(liso, p))
    # consola na linha de maré: o mar come o pé
    z = p[:, 2] - NIVEL
    D -= (0.25 + 0.9 * np.clip(ruido3(p, (7, 7, 30), 51) + 0.35, 0, 1)) * np.clip((2.4 + 0.9 * ruido3(p, (5, 5, 30), 52) - z) / 0.7, 0, 1) * np.clip((bo[cj, ci] - 1.2) / 1.5, 0, 1) * (up < 0.7)
    l_, b_, a_ = lo[cj, ci], bo[cj, ci], ac[cj, ci]
    w = np.minimum(np.clip((l_ - 0.7) / 1.2, 0, 1), np.clip((a_ - 0.3) / 1.4, 0, 1))
    f = ler(fino, p) * (1 - w) + D * w - 0.4 * np.clip(1 - (b_ - 0.2) / 1.2, 0, 1) * (l_ > 1.5) - 0.03 * (1 - w)
    # junto aos muros a rocha não sobe acima do relevo: os panos e os cunhais ficam à vista até ao pé
    # (nos baluartes a poente o talude dos panos avança mais de 2 m)
    ate = np.where(p[:, 0] < -99, 2.8, 1.6)
    teto = amostra(Z, p[:, 0], p[:, 1]) - p[:, 2] + 4.0 * np.clip((l_ - ate) / 1.0, 0, 1)
    f = np.where(l_ < ate + 1.0, np.minimum(f, np.maximum(teto, -3.0)), f)
    vol[cj, ci, np.round((p[:, 2] - fz[0]) / H).astype(int)] = f
    for g in (*grutas, FENDA):             # as grutas e a fenda do arco abrem-se no fim, por dentro da massa
        ox, oy = np.searchsorted(fx, [g[0] - 13, g[0] + 13]), np.searchsorted(fy, [g[1] - 13, g[1] + 13])
        gx, gy, gz = np.meshgrid(fx[ox[0]:ox[1]], fy[oy[0]:oy[1]], fz)
        q = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        s_ = vol[oy[0]:oy[1], ox[0]:ox[1]]
        livre = np.minimum(np.clip((lo[oy[0]:oy[1], ox[0]:ox[1]] - 0.8) / 0.8, 0, 1), np.clip((bo[oy[0]:oy[1], ox[0]:ox[1]] - 0.8) / 0.8, 0, 1))[..., None]
        if g is FENDA:
            livre = 1.0
        np.minimum(s_, (_vazio(q, *g).reshape(s_.shape) + (1 - livre) * 6).astype(np.float32), out=s_)
    vol = ndi.gaussian_filter(vol, 0.22)
    from skimage.measure import marching_cubes
    mask = ndi.binary_erosion(perto)[..., None] & np.ones(len(fz), bool)
    V, F, _, _ = marching_cubes(vol, 0.0, mask=mask)
    V = np.column_stack([fx[0] + V[:, 1] * H, fy[0] + V[:, 0] * H, fz[0] + V[:, 2] * H])
    cen = V[F].mean(1)
    # fora o que não se vê: fundo do mar e o que ficou por baixo do chão que continua
    ing = ndi.binary_dilation(ingreme, iterations=1).astype(float)
    ch = amostra(Z, cen[:, 0], cen[:, 1])
    na_gruta = np.min([np.hypot(cen[:, 0] - g[0], cen[:, 1] - g[1]) for g in GRUTAS], axis=0) < 9
    mau = (cen[:, 2] < NIVEL - 0.6) | ((amostra(ing, cen[:, 0], cen[:, 1]) < 0.05) & (cen[:, 2] < ch - 0.3) & ~na_gruta)
    F = F[~mau]
    # bocados soltos pequenos saem
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ar = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    _, lab = connected_components(coo_matrix((np.ones(len(ar)), (ar[:, 0], ar[:, 1])), (len(V), len(V))), directed=False)
    F = F[np.bincount(lab[F[:, 0]])[lab[F[:, 0]]] > 400]
    us, inv = np.unique(F, return_inverse=True)
    V, F = V[us], inv.reshape(-1, 3)
    # sombra: quanta rocha há à volta de cada ponto (metade numa face lisa, quase toda no fundo de uma fenda)
    cheio = (vol > 0).astype(np.float32)
    perto_, larga = ndi.gaussian_filter(cheio, 0.30 / H), ndi.gaussian_filter(cheio[::2, ::2, ::2], 1.3 / H / 2)

    def sombra(q):
        i_ = [(q[:, 1] - fy[0]) / H, (q[:, 0] - fx[0]) / H, (q[:, 2] - fz[0]) / H]
        a_ = ndi.map_coordinates(perto_, i_, order=1, mode="nearest")
        b_ = ndi.map_coordinates(larga, [k / 2 for k in i_], order=1, mode="nearest")
        gr = np.zeros(len(q))
        for g in (*grutas, FENDA):         # o fundo das grutas e da fenda do arco não apanha luz
            k = np.nonzero(np.hypot(q[:, 0] - g[0], q[:, 1] - g[1]) < 12)[0]
            s_ = (q[k, :2] - g[:2]) @ g[2]
            gr[k] = np.maximum(gr[k], np.clip((0.7 - _vazio(q[k], *g[:5], 50.0, g[6])) / 0.5, 0, 1) * np.clip((s_ + 0.3) / 1.0, 0, 1))
        return np.clip((a_ - 0.52) / 0.30, 0, 1), np.maximum(np.clip((b_ - 0.62) / 0.30, 0, 1), 1.5 * gr), gr, np.clip((0.46 - a_) / 0.25, 0, 1)
    return V, F, sombra


FENDA = (-65.0, -19.9, np.array([-1.3, -3.8]) / -math.hypot(1.3, 3.8), 2.4, 40.0, 1.0, -9.0)      # por baixo do arco com mata-cães (c08, c11)


def _grutas(ler, grad):
    """As grutas com o rumo para dentro da rocha, tirado do volume liso."""
    out = []
    for x, y, larg, alto, fundo, soleira in GRUTAS:
        n = np.array([ler(G, np.array([[x, y, NIVEL + 2.5]]))[0] for G in grad[:2]])
        out.append((x, y, n / max(np.hypot(*n), 1e-6), larg, alto, fundo, soleira))
    return out


def _vazio(P, x, y, n, larg, alto, fundo, soleira):
    """Distância aproximada ao vazio de uma gruta (negativa lá dentro): boca irregular que afunila para dentro."""
    d = P[:, :2] - (x, y)
    s, l = d @ n, d @ np.array([-n[1], n[0]])
    z = P[:, 2] - NIVEL - soleira
    aperta = 1 - 0.45 * np.clip(s / max(fundo, 1), 0, 1)
    l = l + (0.18 * z if soleira >= 0 else 0) + 0.5 * ruido3(P, 2.2, 61, 2)
    c = (np.abs(2 * l / (larg * aperta)) ** 2.6 + np.abs(np.maximum(z + 0.7 * ruido3(P, 2.0, 62, 2), 0) / (alto * aperta)) ** 2.2) ** 0.42 - 1
    c = c * min(larg / 2, alto)
    c = np.maximum(c, s - fundo + 0.5 * ruido3(P, 1.5, 63))
    c = np.maximum(c, -7.0 - s)
    return np.maximum(c, -z) if soleira > 0 else c


# faixa de terra e erva seca entre o parapeito SE e a beira da arriba (V12, c62)
CRISTA_SE = shapely.Polygon([(8.9, -58.6), (14.6, -44.8), (12.4, -40.9), (13.1, -39.0), (61.8, 17.2), (64.5, 14.5), (17.5, -40.5), (15.0, -52.0), (12.0, -60.0)])


def cor_rocha(P, N, sombra=None, tom=None, baixo=0.0, topo=None):
    """Tom por vértice (multiplica a textura): creme lavado nos topos e no terço de cima, cinzento-castanho a meio, ocre logo
    acima da maré e quase preto junto à água; escorridos negros a prumo e escuro nas fendas, nas grutas e nas consolas."""
    z = P[:, 2] - NIVEL + baixo
    r1, r2 = ruido3(P, 6.0, 71, 3) * 0.5 + 0.5, ruido3(P, 1.3, 72, 2) * 0.5 + 0.5
    pano = ruido3(P, (13, 13, 30), 73, 2)                              # panos inteiros mais lavados ou mais escuros (c07, c11)
    h = np.clip(z / np.maximum(topo - NIVEL, 5.0), 0, 1.1) if topo is not None else np.clip(z / 10.0, 0, 1)
    h = h + 0.32 * (r1 - 0.5) + 0.26 * pano
    claro, meio, escuro = np.array([1.0, 0.945, 0.85]), np.array([0.53, 0.505, 0.468]), np.array([0.20, 0.187, 0.168])
    a = np.clip((h - 0.52) / 0.30, 0, 1)[:, None]
    c = meio * (1 - a) + claro * a
    c = c * (0.80 + 0.36 * r2)[:, None]
    if tom is not None:
        c = c * tom
    cima = (np.clip((N[:, 2] - 0.35) / 0.4, 0, 1) * np.clip((z - 2.2) / 2.5, 0, 1))[:, None] * 0.8
    c = c * (1 - cima) + claro * (0.82 + 0.26 * r2)[:, None] * cima
    # escorridos negros, a prumo, nas paredes
    prumo = np.clip((0.45 - np.abs(N[:, 2])) / 0.25, 0, 1)
    e = np.clip((ruido3(P, (1.0, 1.0, 13), 74, 2) + 0.55 * ruido3(P, (9, 9, 16), 75) - 0.10) / 0.22, 0, 1) * prumo * 0.62
    c = c * (1 - e)[:, None]
    # manchas de ferro
    fe = (np.clip((ruido3(P, (3.2, 3.2, 4.5), 76, 3) + 0.35 * ruido3(P, 12.0, 78) - 0.12) / 0.25, 0, 1) * prumo * 0.5)[:, None]
    c = c * (1 - fe) + c * np.array([1.12, 0.90, 0.62]) * fe
    # faixa ocre das cracas e, por baixo, a pedra molhada
    oc = np.clip(1 - np.abs(z - 3.0 - 1.6 * (r1 - 0.5)) / 1.2, 0, 1)[:, None] * 0.45
    c = c * (1 - oc) + c * np.array([1.12, 0.92, 0.60]) * oc
    mol = np.clip(1 - (z - 2.3 - 3.0 * (r1 - 0.5) - 1.6 * pano - 1.6 * ruido3(P, (1.6, 1.6, 5.0), 77, 2)) / 2.2, 0, 1)[:, None]
    c = c * (1 - mol) + escuro * (0.75 + 0.5 * r2)[:, None] * mol
    # crista de terra e erva seca junto ao parapeito SE
    dc = shapely.distance(CRISTA_SE, shapely.points(P[:, 0], P[:, 1]))
    terra = np.clip((N[:, 2] - 0.50) / 0.25, 0, 1) * np.clip((z - 5.0) / 1.5, 0, 1) * np.clip((r2 - 0.12) / 0.2, 0, 1) * np.clip(1.4 - dc / 2.2, 0, 1)
    vd = np.clip((ruido3(P, 2.4, 79, 3) - 0.02) / 0.16, 0, 1)[:, None]                 # manchas de erva entre a terra e a palha
    seca = np.array([0.66, 0.56, 0.35]) * (1 - vd) + np.array([0.46, 0.44, 0.25]) * vd
    c = c * (1 - 0.9 * terra[:, None]) + seca * (0.7 + 0.6 * r1)[:, None] * 0.9 * terra[:, None]
    c *= (1 - 0.55 * np.clip(-N[:, 2], 0, 1))[:, None]
    if sombra is not None:
        junto, larga, gruta, quina = sombra(P)
        c *= ((1 - 0.85 * junto) * (1 - 0.38 * larga - 0.42 * gruta) * (1 + 0.45 * quina))[:, None]
    return np.clip(c, 0, 1)


def _cores(me, cor):
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.hstack([cor ** 2.2, np.ones((len(cor), 1))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca


def _cores_face(me, P, sombra, tom, baixo):
    nl, nf = len(me.loops), len(me.polygons)
    vi, nr, lt = np.empty(nl, int), np.empty(nf * 3), np.empty(nf, int)
    me.loops.foreach_get("vertex_index", vi), me.polygons.foreach_get("normal", nr), me.polygons.foreach_get("loop_total", lt)
    n = np.repeat(nr.reshape(-1, 3), lt, axis=0)
    c = cor_rocha(P[vi], n, sombra, tom[vi], baixo)
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
    ca.data.foreach_set("color", np.hstack([c ** 2.2, np.ones((nl, 1))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca


def uv_caixa(me, metros):
    """UV pelo eixo dominante da normal, em metros / `metros`: nas faces a pique a textura fica de pé."""
    nl, nf = len(me.loops), len(me.polygons)
    co, vi, nr, lt = np.empty(len(me.vertices) * 3), np.empty(nl, int), np.empty(nf * 3), np.empty(nf, int)
    me.vertices.foreach_get("co", co), me.loops.foreach_get("vertex_index", vi), me.polygons.foreach_get("normal", nr), me.polygons.foreach_get("loop_total", lt)
    p, n = co.reshape(-1, 3)[vi], np.repeat(np.abs(nr.reshape(-1, 3)) * [1, 1, 0.9], lt, axis=0)
    e = n.argmax(1)
    uv = np.where((e == 2)[:, None], p[:, :2], np.where((e == 0)[:, None], p[:, [1, 2]], p[:, [0, 2]])) / metros
    (me.uv_layers.active or me.uv_layers.new(name="UVMap")).data.foreach_set("uv", uv.astype(np.float32).ravel())


def _normais(me):
    N = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("normal", N)
    return N.reshape(-1, 3)


def objeto(nome, V, F, mat, elemento, grupo, sombra=None, alvo=None, metros=7.0, angulo=9, tom=None, baixo=0.0, topo=None):
    me = bpy.data.meshes.new(nome)
    me.from_pydata(V.tolist(), [], F.tolist())
    me.update()
    ob = bpy.data.objects.new(nome, me)
    bpy.context.scene.collection.objects.link(ob)
    if alvo and len(F) > alvo:
        mod = ob.modifiers.new("dec", "DECIMATE")
        mod.ratio, mod.use_collapse_triangulate = alvo / len(F), True
        me2 = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        ob.modifiers.clear()
        ob.data = me = me2
        me.name = nome
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    P = co.reshape(-1, 3)
    if tom is None:
        _cores(me, cor_rocha(P, _normais(me), sombra, None, baixo, None if topo is None else amostra(topo, P[:, 0], P[:, 1])))
    else:            # blocos soltos: uma cor por face, para as arestas se lerem
        _cores_face(me, P, sombra, tom, baixo)
    me.materials.clear()
    me.materials.append(MATS[mat])
    uv_caixa(me, metros)
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(angulo))
    ob["elemento"], ob.parent = elemento, GRUPOS[grupo]
    return ob


def rolado(x, y, z, dims, rumo, semente):
    """Bloco caído e gasto pelo mar: faces planas de quinas partidas e boleadas, ásperas, sem ângulos retos."""
    g = np.random.default_rng(semente)
    d, F = _ico(2 if max(dims) > 3.4 else 1)
    n = g.normal(size=(9, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    r = np.min(g.uniform(0.55, 1.0, 9) / np.maximum(d @ n.T, 1e-3), axis=1)
    r = np.minimum(r, 1.3) * (1 + 0.04 * ruido3(d + g.uniform(0, 30, 3), 0.55, 81, 2))
    p = d * r[:, None] * np.array(dims) / 2
    a, b = rumo, g.normal(0, 0.25)
    p = p @ np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    p = p @ np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]]) + (x, y, z)
    F = F[p[F][:, :, 2].max(1) > NIVEL - 0.4]
    us, inv = np.unique(F, return_inverse=True)
    return p[us], inv.reshape(-1, 3)


_ICOS = {}


def _ico(n):
    """Esfera de triângulos (vértices unitários, faces)."""
    if n not in _ICOS:
        t = (1 + 5 ** 0.5) / 2
        V = np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)])
        F = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
                      (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
        for _ in range(n):
            m = [(V[F[:, i]] + V[F[:, j]]) / 2 for i, j in ((0, 1), (1, 2), (2, 0))]
            T = np.stack([V[F[:, 0]], m[0], m[2], m[0], V[F[:, 1]], m[1], m[2], m[1], V[F[:, 2]], m[0], m[1], m[2]], 1).reshape(-1, 3)
            _, i, inv = np.unique(np.round(T, 6), axis=0, return_index=True, return_inverse=True)
            V, F = T[i], inv.reshape(-1, 3)
        _ICOS[n] = V / np.linalg.norm(V, axis=1, keepdims=True), F
    return _ICOS[n]


def bloco_partido(x, y, z, dims, rumo, semente, inclina=0.09, cantos=0.55, lascas=0, justo=0.86):
    """Bloco de calcário fraturado: caixa de faces quase planas com os cantos cortados ao acaso. (x, y, z) é o centro."""
    g = np.random.default_rng(semente)
    p = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                c = np.array([sx, sy, sz]) * 0.5 * g.uniform(justo, 1.06, 3)
                if g.random() < cantos and (sz > 0 or g.random() < 0.4):       # canto partido: três vértices em vez de um
                    f = g.uniform(0.12, 0.38, 3)
                    p += [c * [1 - f[0], 1, 1], c * [1, 1 - f[1], 1], c * [1, 1, 1 - f[2]]]
                else:
                    p.append(c)
    for eixo, sinal in ((1, -1), (1, 1), (2, 1)):          # faces lascadas: um ou dois pontos saídos quebram o plano
        for _ in range(int(g.integers(0, 2 + lascas))):
            q = g.uniform(-0.36, 0.36, 3)
            q[eixo] = sinal * (0.5 + g.uniform(0.01, 0.07))
            p.append(q)
    p = np.array(p) * np.array(dims)
    a, b = g.normal(0, inclina), g.normal(0, inclina)
    p = p @ np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    p = p @ np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    p = p @ np.array([[math.cos(rumo), math.sin(rumo), 0], [-math.sin(rumo), math.cos(rumo), 0], [0, 0, 1]]) + (x, y, z)
    return _casco(p)


def _casco(p):
    h = ConvexHull(p)
    F = h.simplices.copy()
    n = np.cross(p[F[:, 1]] - p[F[:, 0]], p[F[:, 2]] - p[F[:, 0]])
    vira = np.einsum("ij,ij->i", n, h.equations[:, :3]) < 0
    F[vira] = F[vira][:, ::-1]
    us, inv = np.unique(F, return_inverse=True)
    return p[us], inv.reshape(-1, 3)


def juntar(lista):
    n, Vs, Fs = 0, [], []
    for V, F in lista:
        Vs.append(V), Fs.append(F + n)
        n += len(V)
    return np.vstack(Vs), np.vstack(Fs)
