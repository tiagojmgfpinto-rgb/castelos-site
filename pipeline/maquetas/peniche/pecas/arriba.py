"""Peniche: a arriba de calcário e os rochedos (c07, c08, c57, c62, c64).

A costa não cabe numa grelha de alturas: tem faces a prumo, bancadas, lapas e fendas. Aqui o relevo da maqueta passa a um
volume (campo de distâncias, células de 0,4 m) e cada célula de um aparelho de bancadas e juntas a prumo toma o plano da rocha no
seu centro, a prumo ou de nível, saído ou metido ao acaso: ficam faces planas, juntas e degraus, como no calcário partido.
Por cima abrem-se fendas a prumo e lapas junto à água. A superfície tira-se por cubos marchantes e simplifica-se.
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


def _fiada(q, chave, semente):
    """Divide uma direção em troços desiguais (0,6 a 1,4 da célula): índice, centro e distância à junta mais próxima."""
    def lim(i):
        return i + 0.42 * (np.modf(np.abs(np.sin(i * 12.9898 + chave * 78.233 + semente) * 43758.5453))[0] - 0.5)
    i = np.floor(q)
    i = np.where(q < lim(i), i - 1, i)
    i = np.where(q >= lim(i + 1), i + 1, i)
    a, b = lim(i), lim(i + 1)
    return i, (a + b) / 2, np.minimum(q - a, b - q)


ANG = 0.5      # rumo da família principal de fraturas


def caixotes(P, celula, semente):
    """Bloco de calcário de cada ponto: bancadas quase de nível, cortadas a prumo por duas famílias de juntas que mudam de
    sítio de bancada para bancada. Devolve centro, valores ao acaso e distância à junta (m)."""
    cel = np.array(celula)
    R = np.array([[math.cos(ANG), math.sin(ANG), 0.0], [-math.sin(ANG), math.cos(ANG), 0.0], [0.0, 0.0, 1.0]])
    M = np.array([[1, 0, 0], [0, 1, 0], [0.07, 0.04, 1.0]]) @ R
    Q = P @ M.T / cel
    k, cz, dz = _fiada(Q[:, 2], 0.0, semente)
    # de duas em duas bancadas as juntas continuam a direito: os blocos altos leem-se como pilares curtos
    kk = np.floor(k / 2)
    i, cx, dx = _fiada(Q[:, 0] + 0.37 * kk, kk, semente + 1)
    j, cy, dy = _fiada(Q[:, 1] + 0.61 * kk, kk + 0.3 * i, semente + 2)
    val = np.stack(_acaso(np.stack([i, j, k], 1), semente)[:3], 1)
    C = np.stack([cx - 0.37 * kk, cy - 0.61 * kk, cz], 1)
    junta = np.minimum(np.minimum(dx * cel[0], dy * cel[1]), dz * cel[2] * 1.6)
    return (C * cel) @ np.linalg.inv(M).T, val, junta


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
        g_ = [1.5, 1.5, 0.9]

        def ler(G, q):
            return ndi.map_coordinates(G, [(q[:, 1] - ys[0]) / H, (q[:, 0] - xs[0]) / H, (q[:, 2] - zs[0]) / H], order=1, mode="nearest")

        def planos(cel, semente, sai):
            C, v, junta = caixotes(p, cel, semente)
            C = np.clip(C, [xs[0], ys[0], zs[0]], [xs[-1], ys[-1], zs[-1]])
            n = np.stack([ler(G, C) for G in grad], 1)
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)       # aponta para dentro da rocha
            up = -n[:, 2]
            prumo, nivel = up < 0.74, up >= 0.74
            # as faces a prumo seguem as juntas (rumos de 45 em 45 graus), para os blocos terem quinas e não almofadas
            az = np.arctan2(n[:, 1], n[:, 0]) - ANG
            alvo_ = np.round(az / (math.pi / 4)) * (math.pi / 4)
            az = ANG + 0.8 * alvo_ + 0.2 * az + 0.16 * (v[:, 2] - 0.5)
            n[prumo] = np.stack([np.cos(az), np.sin(az), 0.20 * (v[:, 1] - 0.45)], 1)[prumo]
            n[nivel, :2] = 0.12 * (v[nivel, 1:] - 0.5)
            n[nivel, 2] = -1
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            return ler(liso, C) + np.einsum("ij,ij->i", n, p - C) + sai * (v[:, 0] - 0.42), junta, v
        f1, j1, _ = planos((4.6, 3.6, 2.6), 1.0, 1.7)
        f2, j2, v2 = planos((1.9, 1.6, 0.95), 7.0, 0.9)
        b = 0.62 * f1 + 0.38 * f2
        b -= 0.55 * np.clip(1 - j1 / 0.4, 0, 1) + 0.15 * np.clip(1 - j2 / 0.3, 0, 1)
        # fendas a prumo, de alto a baixo, de 6 em 6 a 10 em 10 m
        _, vf, jf = mosaico(np.column_stack([p[:, 0] + 0.5 * np.sin(p[:, 2] * 0.9), p[:, 1], np.zeros(len(p))]), (8.0, 8.0, 50.0), 3.0)
        b -= 1.3 * np.clip(1 - jf / 0.055, 0, 1)
        # lapas junto à água
        m = fbm(p[:, 0] / 7.5, p[:, 1] / 7.5, 1.0, 31)
        teto = NIVEL + 1.0 + 24.0 * np.clip(m - 0.50, 0, 0.17)
        b -= 3.0 * np.clip((m - 0.50) / 0.05, 0, 1) * np.clip((teto - p[:, 2]) / 0.8, 0, 1) * np.clip((bo[col] - 1.2) / 1.5, 0, 1)      # sem furar até ao fim do volume
        w = np.minimum(np.clip((lo[col] - 0.7) / 1.2, 0, 1), np.clip((ac[col] - 0.3) / 1.4, 0, 1))
        e = ler(fino, p) * 0.12 + 0.88 * b
        f[s] = ler(fino, p) * (1 - w) + e * w - 0.4 * np.clip(1 - (bo[col] - 0.2) / 1.2, 0, 1) * (lo[col] > 1.5) - 0.03 * (1 - w)
    vol = np.where(sdf > 0, 3.0, -3.0).astype(np.float32)
    vol[J, I, K] = f
    vol = ndi.gaussian_filter(vol, 0.42)       # as juntas entre blocos são saltos no campo: sem isto os cubos fazem degraus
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
    return V, F, lambda q: ndi.map_coordinates(liso, [(q[:, 1] - ys[0]) / H, (q[:, 0] - xs[0]) / H, (q[:, 2] - zs[0]) / H], order=1, mode="nearest")


def cor_rocha(P, N, fundo=None):
    """Tom por vértice (multiplica a textura): bege-claro em cima, cinzento a meio, escuro e molhado até 2 a 3 m da água, e
    escuro nas fendas, nas lapas e por baixo das saliências."""
    z = P[:, 2] - NIVEL
    r1, r2 = fbm(P[:, 0] / 5, P[:, 1] / 5 + P[:, 2] / 4, 1.0, 21), fbm(P[:, 0] / 1.7, P[:, 1] / 1.7 + P[:, 2], 1.0, 22)
    lim = 2.9 + 5.0 * (r1 - 0.5)
    t = np.clip((z - lim) / 2.4, 0, 1)[:, None]
    claro = np.array([1.0, 0.94, 0.84]) * (0.80 + 0.30 * r1 + 0.16 * r2)[:, None]
    molhado = np.array([0.36, 0.33, 0.29]) * (0.8 + 0.4 * r2)[:, None]
    c = molhado * (1 - t) + claro * t
    alga = np.clip(1 - np.abs(z - 0.45) / 0.5, 0, 1)[:, None] * np.clip((r2 - 0.4) * 4, 0, 1)[:, None]
    c = c * (1 - 0.6 * alga) + np.array([0.50, 0.43, 0.20]) * 0.6 * alga              # algas e cracas à linha de água
    ferro = np.clip((r1 * 0.5 + r2 * 0.5 - 0.60) / 0.08, 0, 1)[:, None] * t * 0.45
    c = c * (1 - ferro) + c * np.array([1.0, 0.76, 0.50]) * ferro                     # escorridos de ferro
    c *= (1 - 0.45 * np.clip(-N[:, 2], 0, 1))[:, None]
    if fundo is not None:
        c *= (1.08 - 0.86 * np.clip((fundo - 0.05) / 1.0, 0, 1))[:, None]
    return np.clip(c, 0, 1)


def _cores(me, cor):
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.hstack([cor ** 2.2, np.ones((len(cor), 1))]).astype(np.float32).ravel())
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


def objeto(nome, V, F, mat, elemento, grupo, fundo=None, alvo=None, metros=6.0, angulo=9):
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
    _cores(me, cor_rocha(P, _normais(me), None if fundo is None else fundo(P)))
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


def bloco_partido(x, y, z, dims, rumo, semente, inclina=0.09):
    """Bloco de calcário fraturado: caixa de faces quase planas com os cantos cortados ao acaso. (x, y, z) é o centro."""
    g = np.random.default_rng(semente)
    p = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                c = np.array([sx, sy, sz]) * 0.5 * g.uniform(0.86, 1.06, 3)
                if g.random() < 0.55 and sz > 0:       # canto partido: três vértices em vez de um
                    f = g.uniform(0.12, 0.38, 3)
                    p += [c * [1 - f[0], 1, 1], c * [1, 1 - f[1], 1], c * [1, 1, 1 - f[2]]]
                else:
                    p.append(c)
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
