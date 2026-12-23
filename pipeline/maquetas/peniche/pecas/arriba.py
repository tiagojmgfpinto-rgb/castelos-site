"""Peniche: a arriba de calcário e os rochedos (c07, c08, c57, c62, c64).

A costa não cabe numa grelha de alturas: tem faces a prumo, bancadas, lapas e fendas. Aqui o relevo da maqueta passa a um
volume (campo de distâncias, células de 0,4 m) com fendas e lapas junto à água, que é o miolo escuro; por cima assenta a pele,
blocos de faces planas e arestas vivas em bancadas desiguais que mergulham para nascente (blocos_da_face).
Junto às muralhas e às bocas do túnel a rocha fica no sítio exato do relevo, e nas bordas mergulha por baixo do chão.
"""
import math

import numpy as np
import shapely
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull

from kit.texturas import fbm

from .base import CONTORNO, GRUPOS, LPASSO, LXS, LYS, MATS, MEDIDAS, NIVEL, XG, YG, amostra, bpy

H = 0.4                # lado das células do volume
ZB, ZT_ = NIVEL - 1.6, 20.0


def _acaso(c, semente):
    return [np.modf(np.abs(np.sin(c @ np.array(v) + semente) * 43758.5453))[0] for v in
            ((12.9898, 78.233, 37.719), (39.346, 11.135, 83.155), (73.156, 52.235, 9.151), (26.651, 91.17, 45.33), (61.7, 17.31, 57.77), (5.391, 44.12, 71.93))]


def mosaico(P, celula, semente):
    """Bloco (Voronoi numa grelha tremida) de cada ponto: centro, valores ao acaso e distância à junta."""
    cel = np.array(celula)
    # as bancadas mergulham um pouco para nascente e as fiadas de blocos não ficam alinhadas com os eixos
    a = 0.5
    R = np.array([[math.cos(a), math.sin(a), 0.0], [-math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    M = np.array([[1, 0, 0], [0, 1, 0], [0.10, 0.06, 1.0]]) @ R
    Q = P @ M.T / cel
    base = np.floor(Q).astype(int)
    d1, d2 = np.full(len(P), 9.0), np.full(len(P), 9.0)
    C, val = np.zeros((len(P), 3)), np.zeros((len(P), 3))
    for i in range(-1, 2):
        for j in range(-1, 2):
            for k in range(-1, 2):
                c = base + (i, j, k)
                h = _acaso(c, semente)
                s = c + np.stack(h[:3], 1) * 0.76 + 0.12
                d = np.linalg.norm(Q - s, axis=1)
                perto = d < d1
                d2 = np.where(perto, d1, np.minimum(d2, d))
                C[perto], val[perto] = s[perto], np.stack(h[3:], 1)[perto]
                d1 = np.where(perto, d, d1)
    return (C * cel) @ np.linalg.inv(M).T, val, d2 - d1


def escavar(Z, ingreme, longe, chao_fica, penedos=()):
    """Malha da arriba. Z é o relevo (grelha do LiDAR), `ingreme` a máscara das encostas de rocha da costa e `longe` a
    distância (m) às muralhas, pontes e bocas do túnel; `chao_fica` marca o chão que continua para lá da rocha. Devolve (vértices, faces, distância metida para dentro)."""
    zona = ndi.binary_dilation(ingreme, iterations=8) & (longe > 0)          # 4 m para cada lado
    for x, y, r_, _ in penedos:
        zona |= np.hypot(XG - x, YG - y) < r_ + 3
    zona &= shapely.contains_xy(CONTORNO.buffer(-0.05), XG, YG)
    borda = ndi.distance_transform_edt(zona) * LPASSO
    ao_chao = ndi.distance_transform_edt(~chao_fica) * LPASSO
    r, c = np.nonzero(zona)
    xs = np.arange(LXS[c.min()] - 1, LXS[c.max()] + 1, H)
    ys = np.arange(LYS[r.min()] - 1, LYS[r.max()] + 1, H)
    zs = np.arange(ZB, ZT_, H)
    X, Y = np.meshgrid(xs, ys)
    alt = amostra(Z, X, Y).astype(np.float32)
    bo, lo, ac = amostra(borda, X, Y), amostra(longe, X, Y), amostra(ao_chao, X, Y)
    perto = bo > 0
    # distância com sinal (positiva dentro da rocha), em faixas para a memória não crescer
    ocup = zs[None, None, :] < alt[..., None]
    sdf = (ndi.distance_transform_edt(ocup) - ndi.distance_transform_edt(~ocup)).astype(np.float32) * H
    # a distância vertical ao topo dá a cota certa nos sítios quase de nível
    vert = alt[..., None] - zs[None, None, :].astype(np.float32)
    k = np.abs(vert) < 1.2
    sdf[k] = np.where(np.abs(vert[k]) < np.abs(sdf[k]) + H * 0.6, vert[k], sdf[k])
    del vert, ocup, k
    for x, y, r_, h_ in penedos:           # os penedos grandes saem do mesmo volume e levam a mesma fratura
        a, b = np.searchsorted(xs, [x - r_ - 3, x + r_ + 3]), np.searchsorted(ys, [y - r_ - 3, y + r_ + 3])
        q = np.sqrt((((X[b[0]:b[1], a[0]:a[1]] - x) / r_) ** 2 + ((Y[b[0]:b[1], a[0]:a[1]] - y) / (r_ * 0.8)) ** 2)[..., None]
                    + ((zs - NIVEL + 0.5) / (h_ + 0.5)) ** 2)
        s_ = sdf[b[0]:b[1], a[0]:a[1]]
        np.maximum(s_, (1 - q) * min(r_ * 0.8, h_), out=s_)
    liso = ndi.gaussian_filter(sdf, 1.0 / H)
    fino = ndi.gaussian_filter(sdf, 0.35 / H)
    grad = [ndi.sobel(liso, axis=a) for a in (1, 0, 2)]
    J, I, K = np.nonzero((np.abs(sdf) < 3.4) & perto[..., None])
    P = np.column_stack([xs[I], ys[J], zs[K]])
    f = np.empty(len(P), np.float32)
    for a in range(0, len(P), 400000):
        s = slice(a, a + 400000)
        p, col = P[s], (J[s], I[s])

        def ler(G, q):
            return ndi.map_coordinates(G, [(q[:, 1] - ys[0]) / H, (q[:, 0] - xs[0]) / H, (q[:, 2] - zs[0]) / H], order=1, mode="nearest")
        # o miolo fica 0,8 m para dentro dos blocos (blocos_da_face): é o fundo escuro das juntas; de nível quase não recua
        n = np.stack([ler(G, p) for G in grad], 1)
        up = -n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-6)
        b = ler(liso, p) - 0.8 + 0.6 * np.clip((up - 0.6) / 0.3, 0, 1)
        # fendas a prumo, de alto a baixo, de 6 em 6 a 10 em 10 m
        _, vf, jf = mosaico(np.column_stack([p[:, 0] + 0.35 * p[:, 2], p[:, 1] - 0.15 * p[:, 2], np.zeros(len(p))]), (8.0, 8.0, 50.0), 3.0)
        b -= 1.0 * np.clip(1 - jf / 0.05, 0, 1)
        # lapas junto à água
        m, teto = lapas(p[:, 0], p[:, 1])
        b -= 2.4 * np.clip((m - 0.50) / 0.05, 0, 1) * np.clip((teto - p[:, 2]) / 0.8, 0, 1) * np.clip((bo[col] - 1.2) / 1.5, 0, 1)      # sem furar até ao fim do volume
        w = np.minimum(np.clip((lo[col] - 0.7) / 1.2, 0, 1), np.clip((ac[col] - 0.3) / 1.4, 0, 1))
        f[s] = ler(fino, p) * (1 - w) + b * w - 0.4 * np.clip(1 - (bo[col] - 0.2) / 1.2, 0, 1) * (lo[col] > 1.5) - 0.03 * (1 - w)
    vol = np.where(sdf > 0, 3.0, -3.0).astype(np.float32)
    vol[J, I, K] = f
    vol = ndi.gaussian_filter(vol, 0.42)       # as juntas entre blocos são saltos no campo: sem isto os cubos fazem degraus
    topo_ = alt.copy()
    for x, y, r_, h_ in penedos:
        topo_ = np.maximum(topo_, NIVEL - 0.5 + (h_ + 0.5) * np.sqrt(np.clip(1 - ((X - x) / r_) ** 2 - ((Y - y) / (r_ * 0.8)) ** 2, 0, 1)))
    from skimage.measure import marching_cubes
    mask = np.broadcast_to(perto[..., None], vol.shape)
    V, F, _, _ = marching_cubes(vol, 0.0, mask=ndi.binary_erosion(mask, iterations=1))
    V = np.column_stack([xs[0] + V[:, 1] * H, ys[0] + V[:, 0] * H, zs[0] + V[:, 2] * H])
    cen = V[F].mean(1)
    # fora o que não se vê: fundo do mar e o que ficou por baixo do chão que continua
    ing = ndi.binary_dilation(ingreme, iterations=1).astype(float)
    ch = amostra(Z, cen[:, 0], cen[:, 1])
    mau = (cen[:, 2] < NIVEL - 0.9) | ((amostra(ing, cen[:, 0], cen[:, 1]) < 0.05) & (cen[:, 2] < ch - 0.3))
    F = F[~mau]
    # bocados soltos pequenos saem
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ar = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    _, lab = connected_components(coo_matrix((np.ones(len(ar)), (ar[:, 0], ar[:, 1])), (len(V), len(V))), directed=False)
    cont = np.bincount(lab[F[:, 0]])
    F = F[cont[lab[F[:, 0]]] > 150]
    us, inv = np.unique(F, return_inverse=True)
    V, F = V[us], inv.reshape(-1, 3)
    def dentro(q):
        return ndi.map_coordinates(liso, [(q[:, 1] - ys[0]) / H, (q[:, 0] - xs[0]) / H, (q[:, 2] - zs[0]) / H], order=1, mode="nearest")
    return V, F, dentro, blocos_da_face(xs, ys, zs, liso, grad, topo_, bo, lo, dentro)


def lapas(x, y):
    """Onde a arriba tem lapas junto à água (> 0,5) e a cota do teto delas."""
    m = fbm(x / 7.5, y / 7.5, 1.0, 31)
    return m, NIVEL + 1.0 + 22.0 * np.clip(m - 0.50, 0, 0.17)


def na_fenda(x, y):
    """A fenda por baixo do arco com mata-cães, que desce a prumo até à água (c08): sem blocos a tapá-la."""
    c, n = np.array([-65.0, -19.9]), np.array([-1.3, -3.8]) / math.hypot(1.3, 3.8)
    rx, ry = x - c[0], y - c[1]
    return abs(rx * n[1] - ry * n[0]) < 1.9 and -2.0 < rx * n[0] + ry * n[1] < 8.0


MERGULHO = (0.05, 0.03)       # as bancadas mergulham para nascente e norte


def blocos_da_face(xs, ys, zs, liso, grad, alt, bo, lo, dentro):
    """A pele da arriba: blocos de calcário de faces planas e arestas vivas, assentes em bancadas de espessura desigual que
    mergulham para nascente, cortados por fraturas inclinadas. Cada painel de c. 10 m sobe ou desce até 0,8 m e inclina-se à
    sua maneira, por isso nenhuma bancada corre a direito pela costa fora (c08, c57, c62, c66). Devolve (V, F, tom por vértice)."""
    from skimage.measure import find_contours
    g = np.random.default_rng(71)
    X, Y = np.meshgrid(xs, ys)
    inclin = MERGULHO[0] * X + MERGULHO[1] * Y + 1.1 * (fbm(X / 38, Y / 38, 1.0, 73) - 0.5) * 2

    def ler(G, x, y, z):
        return ndi.map_coordinates(G, [(np.atleast_1d(y) - ys[0]) / H, (np.atleast_1d(x) - xs[0]) / H, (np.atleast_1d(z) - zs[0]) / H], order=1, mode="nearest")

    def plano(G, x, y):
        return ndi.map_coordinates(G, [(np.atleast_1d(y) - ys[0]) / H, (np.atleast_1d(x) - xs[0]) / H], order=1, mode="nearest")
    pecas, tons = [], []

    def camada(h0, esp, comp, sai, salto, semente):
        Zp = h0 + inclin
        J, I = np.mgrid[0:len(ys), 0:len(xs)]
        campo = ndi.map_coordinates(liso, [J, I, (Zp - zs[0]) / H], order=1, mode="nearest")
        campo = np.where((Zp > zs[-1]) | (Zp < zs[0]), -3.0, campo)
        for c in find_contours(campo, 0.0):
            P = np.column_stack([np.interp(c[:, 1], np.arange(len(xs)), xs), np.interp(c[:, 0], np.arange(len(ys)), ys)])
            ac = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
            if ac[-1] < 2.5:
                continue
            s = -g.uniform(0, 1.0)
            while s < ac[-1]:
                L = g.uniform(*comp) * (1.0 if g.random() < 0.75 else 1.5)
                a, b = (np.array([np.interp(np.clip(q, 0, ac[-1]), ac, P[:, k]) for k in (0, 1)]) for q in (s, s + L))
                s += L * g.uniform(0.86, 1.0)
                m = (a + b) / 2
                lc = np.hypot(*(b - a))
                if lc < 0.5 or plano(bo, *m)[0] < 0.6 or plano(lo, *m)[0] < 0.5:
                    continue
                z = h0 + plano(inclin, *m)[0]
                n = np.array([ler(G, *m, z)[0] for G in grad])
                nh = np.hypot(n[0], n[1])
                if nh < 1e-3:
                    continue
                n2 = n[:2] / nh                       # para dentro da rocha
                up = np.clip(-n[2] / np.linalg.norm(n), 0, 0.97)
                # painel: Voronoi de c. 10 m, que dá o desvio, a inclinação e a grossura
                _, v, jp = mosaico(np.array([[m[0], m[1], 0.0]]), (10.0, 10.0, 50.0), 9.0)
                v = v[0]
                e = esp * g.uniform(0.92, 1.12)
                topo = z + esp / 2 + (v[0] - 0.5) * 2.4 + g.normal(0, 0.10)
                pe = topo - e
                if g.random() < salto * (0.3 + 1.6 * v[1]):     # bloco alto, que apanha a bancada de baixo
                    pe -= esp * g.uniform(0.6, 1.1) + (1.5 if v[1] > 0.6 else 0.0) * g.random()
                cai = [plano(alt, *(m + n2 * d))[0] for d in (-2.5, 2.5)]
                if up > 0.88 or cai[1] - max(cai[0], NIVEL) < 1.4:
                    continue
                fundo_ = np.clip(esp * up / math.sqrt(1 - up ** 2) + 1.3, 1.3, 3.6)
                qs = [m + n2 * d + (b - a) * o for d in (0.1, 0.8, 1.4, fundo_ - 0.4) for o in (-0.4, 0.0, 0.4)]
                qx, qy = np.array(qs).T
                junto = plano(lo, qx, qy).min() < 2.0
                livre = plano(lo, qx, qy) > 0.3       # dentro da alvenaria a cota é a do terrapleno, não a da rocha
                if livre.sum() < 3 or na_fenda(*m):
                    continue
                za = plano(alt, qx, qy)[livre]
                topo = min(topo, za.min() + 0.05 if junto else np.median(za) + 0.22)
                if topo - pe < 0.35 or topo < NIVEL - 0.2:
                    continue
                ml, teto = lapas(*m)
                if ml > 0.505 and (topo + pe) / 2 < teto and plano(bo, *m)[0] > 1.8 and v[2] > 0.25:
                    continue
                fora = g.uniform(-0.15, 0.28) * sai + (v[2] - 0.5) * 1.6 * sai
                if plano(lo, *m)[0] < 2.0:
                    fora = min(fora, 0.05)
                t = (b - a) / lc
                nf = np.array([-t[1], t[0]])
                nf = nf if nf @ n2 > 0 else -nf
                rumo = math.atan2(t[1], t[0]) + g.normal(0, 0.045)
                cen = m + nf * (fundo_ / 2 - fora)
                V, F = bloco_partido(*cen, (topo + pe) / 2, (lc * g.uniform(1.04, 1.16), fundo_ + 0.4 * g.random(), topo - pe), rumo, int(g.integers(1 << 30)), 0.03, 0.30, 1, 0.94)
                # o painel inclina-se: as juntas a prumo deixam de o ser e o topo mergulha com ele
                V[:, :2] += np.outer(V[:, 2] - z, t * (v[1] - 0.5) * 0.45)
                V[:, 2] += (V[:, :2] - m) @ np.array(MERGULHO) + (V[:, :2] - m) @ t * (v[1] - 0.5) * 0.30
                c3 = V[F].mean(1)
                nn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
                nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
                F = F[~((dentro(c3) > 1.1) & (nn[:, 2] < 0.75)) & (nn[:, :2] @ nf < 0.75) & (c3[:, 2] > NIVEL - 0.9)]
                if not len(F):
                    continue
                pecas.append((V, F))
                # tom do bloco: cinzento-castanho, com blocos lavados claros e outros quase negros (c57, c62)
                k = g.random()
                br = (g.normal(0.98, 0.06) if k < 0.8 else g.uniform(1.10, 1.22) if k < 0.91 else g.uniform(0.70, 0.82)) * (0.80 + 0.42 * v[2])
                quente = g.normal(0, 0.012) + 0.05 * (v[1] - 0.5)
                tons.append(np.tile([br * (1 + quente), br, br * (1 - 1.3 * quente)], (len(V), 1)))
    # bancadas grandes, e por cima blocos miúdos nas zonas mais partidas
    h, k = NIVEL - 12.0, 0
    while h < 34:
        e = g.choice([0.9, 1.3, 1.7, 2.3, 2.8], p=[0.18, 0.27, 0.27, 0.18, 0.10]) * g.uniform(0.9, 1.1)
        camada(h + e / 2, e, (1.5, 4.4), 0.8, 0.55, k)
        h, k = h + e * 0.97, k + 1
    h = NIVEL - 12.0
    n_ = len(pecas)
    while h < 34:
        e = g.uniform(0.45, 0.95)
        antes = len(pecas)
        camada(h + e / 2, e, (0.6, 1.7), 1.15, 0.2, k)
        fica = [i for i in range(antes, len(pecas)) if fbm(np.array([pecas[i][0][:, 0].mean() / 5.0]), np.array([pecas[i][0][:, 1].mean() / 5.0 + pecas[i][0][:, 2].mean() / 4.0]), 1.0, 77)[0] > 0.60]
        pecas[antes:], tons[antes:] = [pecas[i] for i in fica], [tons[i] for i in fica]
        h, k = h + e * 1.4, k + 1
    MEDIDAS["blocos_arriba"] = {"grandes": n_, "miudos": len(pecas) - n_}
    V, F = juntar(pecas)
    return V, F, np.vstack(tons)


# faixa de terra e erva seca entre o parapeito SE e a beira da arriba (V12, c62)
CRISTA_SE = shapely.Polygon([(8.9, -58.6), (14.6, -44.8), (12.4, -40.9), (13.1, -39.0), (61.8, 17.2), (64.5, 14.5), (17.5, -40.5), (15.0, -52.0), (12.0, -60.0)])


def cor_rocha(P, N, fundo=None, tom=None, baixo=0.0):
    """Tom por vértice (multiplica a textura): cinzento-castanho nas faces, claro e lavado nos topos, ocre logo acima da água e
    escuro e molhado junto dela; escuro nas fendas, nas lapas e por baixo das saliências."""
    z = P[:, 2] - NIVEL + baixo
    r1, r2 = fbm(P[:, 0] / 6, P[:, 1] / 6 + P[:, 2] / 5, 1.0, 21), fbm(P[:, 0] / 1.7, P[:, 1] / 1.7 + P[:, 2], 1.0, 22)
    c = np.array([0.80, 0.775, 0.735]) * (0.74 + 0.36 * r1 + 0.16 * r2)[:, None]
    c = c * (np.ones(3) if tom is None else tom)
    # zonas largas, de alto a baixo, de pedra escurecida e de pedra lavada (c08, c11)
    c = c * (0.72 + 0.52 * np.clip((fbm(P[:, 0] / 11 + 3, P[:, 1] / 11 + P[:, 2] / 40, 1.0, 23) - 0.3) / 0.4, 0, 1))[:, None]
    cima = np.clip((N[:, 2] - 0.45) / 0.35, 0, 1)[:, None] * np.clip((z - 2.0) / 3.0, 0.2, 1)[:, None]
    c = c * (1 - cima) + (np.array([1.0, 0.95, 0.86]) * (0.80 + 0.28 * r2)[:, None]) * cima
    terra = np.clip((N[:, 2] - 0.55) / 0.25, 0, 1) * np.clip((z - 5.0) / 1.5, 0, 1) * np.clip((r2 - 0.25) / 0.2, 0, 1) * np.clip(1 - shapely.distance(CRISTA_SE, shapely.points(P[:, 0], P[:, 1])) / 1.8, 0, 1)
    c = c * (1 - 0.8 * terra[:, None]) + np.array([0.74, 0.64, 0.42]) * (0.75 + 0.5 * r1)[:, None] * 0.8 * terra[:, None]
    ferro = np.clip((r1 * 0.5 + r2 * 0.5 - 0.58) / 0.08, 0, 1)[:, None] * 0.18
    c = c * (1 - ferro) + c * np.array([1.05, 0.82, 0.58]) * ferro                     # escorridos de ferro
    oc = np.clip(1 - np.abs(z - 2.0 - 1.6 * (r1 - 0.5)) / 1.1, 0, 1)[:, None] * 0.38
    c = c * (1 - oc) + c * np.array([1.12, 0.92, 0.60]) * oc                           # faixa ocre das cracas e líquenes
    mol = np.clip(1 - (z - 0.7 - 1.4 * (r1 - 0.4)) / 0.9, 0, 1)[:, None]
    c = c * (1 - mol) + np.array([0.33, 0.30, 0.25]) * (0.8 + 0.4 * r2)[:, None] * mol
    c *= (1 - 0.45 * np.clip(-N[:, 2], 0, 1))[:, None]
    if fundo is not None:
        c *= (1.0 - 0.80 * np.clip((fundo - 0.30) / 0.9, 0, 1))[:, None]
    return np.clip(c, 0, 1)


def _cores(me, cor):
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.hstack([cor ** 2.2, np.ones((len(cor), 1))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca


def _cores_face(me, P, fundo, tom, baixo):
    nl, nf = len(me.loops), len(me.polygons)
    vi, nr, lt = np.empty(nl, int), np.empty(nf * 3), np.empty(nf, int)
    me.loops.foreach_get("vertex_index", vi), me.polygons.foreach_get("normal", nr), me.polygons.foreach_get("loop_total", lt)
    n = np.repeat(nr.reshape(-1, 3), lt, axis=0)
    c = cor_rocha(P[vi], n, None if fundo is None else fundo(P[vi]), tom[vi], baixo)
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


def objeto(nome, V, F, mat, elemento, grupo, fundo=None, alvo=None, metros=7.0, angulo=9, tom=None, baixo=0.0):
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
        _cores(me, cor_rocha(P, _normais(me), None if fundo is None else fundo(P), None, baixo))
    else:            # blocos soltos: uma cor por face, para as arestas se lerem
        _cores_face(me, P, fundo, tom, baixo)
    me.materials.clear()
    me.materials.append(MATS[mat])
    uv_caixa(me, metros)
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(angulo))
    ob["elemento"], ob.parent = elemento, GRUPOS[grupo]
    return ob


def penedo(x, y, z, r, achata, semente):
    """Bloco caído: o invólucro convexo de poucos pontos, de faces planas e arestas vivas."""
    g = np.random.default_rng(semente)
    p = g.normal(size=(16, 3))
    p /= np.abs(p).max(axis=1, keepdims=True) ** 0.75 * np.linalg.norm(p, axis=1, keepdims=True) ** 0.25
    p *= np.array([r * g.uniform(0.85, 1.3), r * g.uniform(0.7, 1.0), r * achata])
    a, b = g.uniform(0, 2 * math.pi), g.normal(0, 0.22)
    p = p @ np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    p = p @ np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]]) + (x, y, z)
    h = ConvexHull(p)
    F = h.simplices.copy()
    n = np.cross(p[F[:, 1]] - p[F[:, 0]], p[F[:, 2]] - p[F[:, 0]])
    vira = np.einsum("ij,ij->i", n, h.equations[:, :3]) < 0
    F[vira] = F[vira][:, ::-1]
    us, inv = np.unique(F, return_inverse=True)
    return p[us], inv.reshape(-1, 3)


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
