"""Pedra e reboco da cerca da vila de Silves (acabamento da 0.4): as texturas e as paredes com o reboco gasto em manchas.

A parede é grés vermelho-escuro em fiadas miúdas (0,10–0,19 × 0,18–0,42 m, medidas na cerca082) metido em argamassa ocre. A mesma parede sai
em três graus de reboco (`cv_gres`, `cv_misto`, `cv_gasto`): o reboco avança das juntas para dentro de cada pedra, sempre sobre o mesmo
desenho, por isso as pedras continuam de um grau para o outro e o limite não se lê como recorte. O quarto grau é o reboco inteiro
(`cv_reboco`). Quem decide o grau em cada ponto é um campo contínuo (`campo`, no cerca.py) lido nas fotografias, e os limites são as curvas
de nível desse campo."""

import numpy as np
import shapely
from scipy import ndimage as ndi

import pedra as PED
from formas import face_n, triangulos
from kit.fotos import USADAS
from kit.silhares import _fbm_periodico, _grao
from kit.geometria import normais
from kit.texturas import fbm, imagem
from texturas import FIADA, METROS_CUNHAL, cunhal, _lin, _passo, taipa

METROS = 6.4
METROS_REB = 6.0
GRAUS = ["cv_gres", "cv_misto", "cv_gasto", "cv_reboco"]
MATS = GRAUS + ["cv_topo", "cv_rosa", "cv_tosca", "cv_cunhal", "cv_jardim", "cv_capa", "terraco", "penumbra"]

# albedos (sRGB) acertados na vitrina contra M01 (#8f674a) e M02 (#a38f70)
COR = {"pedra": (0.535, 0.318, 0.198), "junta": (0.575, 0.43, 0.285), "reboco": (0.93, 0.79, 0.555), "falha": (0.70, 0.50, 0.36), "rosa": (0.68, 0.485, 0.39),
       "jardim": (0.74, 0.43, 0.27), "jardim_junta": (0.80, 0.62, 0.45), "capa": (0.66, 0.42, 0.32), "topo": (0.60, 0.485, 0.335), "topo_pedra": (0.52, 0.385, 0.27)}


def _fiadas(rng, altura, comp):
    """Fiadas de altura e comprimento variáveis que enchem METROS nos dois sentidos."""
    hs = []
    while METROS - sum(hs) > altura[1]:
        hs.append(rng.uniform(*altura))
    hs = np.array(hs + [METROS - sum(hs)]) if METROS - sum(hs) > altura[0] * 0.7 else np.array(hs)
    hs *= METROS / hs.sum()
    linhas = []
    for h in hs:
        cs = []
        while sum(cs) < METROS:
            cs.append(rng.uniform(*comp))
        cs = np.array(cs) * METROS / sum(cs)
        linhas.append((h, cs, rng.uniform(0, comp[1])))
    return linhas


def _pedras(n, semente, altura, comp, tosco):
    """(índice da pedra, distância à junta em metros) de uma alvenaria em fiadas, com as juntas onduladas; tosco > 0 desencontra as fiadas."""
    rng = np.random.default_rng(semente)
    px = n / METROS
    cel = np.zeros((n, n), int)
    k, z = 0, 0.0
    for h, cs, o in _fiadas(rng, altura, comp):
        y0, y1 = int(round(z * px)), int(round((z + h) * px))
        b = np.r_[0, np.cumsum(cs)] + o
        for i in range(len(cs)):
            cel[y0:y1, np.arange(int(round(b[i] * px)), int(round(b[i + 1] * px))) % n] = k
            k += 1
        z += h
    yy, xx = np.mgrid[0:n, 0:n]
    on = lambda s, base, oit: _fbm_periodico(n, semente + s, base=int(METROS * base), oit=oit) - 0.5      # noqa: E731
    wy = (on(1, 0.9, 3) * (0.10 + 0.5 * tosco) + on(3, 9, 2) * (0.05 + 0.06 * tosco)) * px
    wx = (on(2, 2.0, 3) * (0.10 + 0.4 * tosco) + on(4, 9, 2) * (0.05 + 0.06 * tosco)) * px
    cel = cel[np.round(yy + wy).astype(int) % n, np.round(xx + wx).astype(int) % n]
    bor = np.zeros((n, n), bool)
    for ax in (0, 1):
        bor |= cel != np.roll(cel, 1, ax)
    d = (ndi.distance_transform_edt(np.pad(~bor, 40, mode="wrap")) / px)[40:-40, 40:-40]
    return cel, d, k


def alvenaria(n, graus, semente=301, altura=(0.10, 0.19), comp=(0.18, 0.42), tosco=0.0):
    """[(cor, relevo), …]: a mesma alvenaria com o reboco a avançar `D` metros das juntas para dentro (um D por grau)."""
    USADAS.add("rock_01")
    cel, d, k = _pedras(n, semente, altura, comp, tosco)
    rng = np.random.default_rng(semente + 9)
    px = n / METROS
    lado = int(round(1.5 * px))
    gl, _gc, gr = _grao(lado)
    yy, xx = np.mgrid[0:n, 0:n]
    oy, ox = rng.integers(0, lado, k)[cel], rng.integers(0, lado, k)[cel]
    g = 1 + (gl[(yy + oy) % lado, (xx + ox) % lado] - 1) * 1.1
    rel = gr[(yy + oy) % lado, (xx + ox) % lado]
    ruido = lambda s, base, oit: _fbm_periodico(n, semente + s, base=int(METROS * base), oit=oit)       # noqa: E731
    tom = np.exp(rng.normal(0, 0.25, k))[cel]
    pal = np.array([(1, 1, 1), (1, 1, 1), (1.06, 0.90, 0.90), (0.94, 0.96, 1.04), (1.12, 1.10, 1.0), (1.20, 1.32, 1.22)])
    tin = pal[rng.integers(0, len(pal), k)][cel]
    # estrias deitadas do grés e covas
    est = np.clip(0.5 + (lambda e: (e - e.mean()) / e.std() * 0.2)(ndi.gaussian_filter(ruido(5, 14, 3), (0.4, 0.05 * px), mode="wrap")), 0, 1)
    per = np.sqrt(np.clip((d - 0.004) / 0.022, 0, 1))
    pedra = _lin(COR["pedra"]) * (tom * g * (0.72 + 0.28 * per) * (0.80 + 0.40 * est))[..., None] * tin
    fino, larga, med = ruido(7, 14, 3), ruido(8, 0.7, 4) - 0.5, ruido(11, 3.0, 4) - 0.5
    arg = _lin(COR["junta"]) * ((0.70 + 0.60 * fino) * np.clip(0.4 + 0.6 * g, 0.7, 1.2) * (1 + 0.5 * larga))[..., None]
    reb = _lin(COR["reboco"]) * ((0.74 + 0.36 * fino) * np.clip(0.5 + 0.5 * g, 0.75, 1.2) * (1 + 0.45 * larga))[..., None]
    sai = rng.uniform(-0.5, 0.5, k)[cel]                            # umas pedras resistem mais do que outras
    out = []
    for D, var in graus:
        lim = D * (1 + 1.4 * larga * var + 1.1 * sai * var) + 0.045 * med * min(1.0, 0.35 + D / 0.03)
        a = 1 - _passo(d, lim - 0.005, lim + 0.007)
        q = np.clip(D / 0.05, 0, 1)
        cob = arg * (1 - q) * (0.84 + 0.16 * min(1.0, D / 0.024)) + reb * q       # juntas finas: fundas e sujas
        som = np.clip(1 - np.abs(d - lim - 0.008) / 0.010, 0, 1) * 0.30        # sombra da pedra por baixo do bordo da argamassa
        t = (pedra * (1 - a[..., None]) + cob * a[..., None]) * (1 - som * (1 - a))[..., None]
        r = (0.45 + 0.30 * per + 0.25 * rel + 0.15 * (est - 0.5)) * (1 - a) + a * (0.42 + 0.30 * q + 0.08 * fino)
        out.append((np.clip(t, 0, 1) ** (1 / 2.2), ndi.gaussian_filter(r, 0.6, mode="wrap")))
    return out


def reboco_inteiro(n, cor, semente=331, fissuras=0.5):
    """Reboco de cal e areia, liso e gasto: o `taipa` com menos falhas, mais fissuras finas compridas."""
    t, r = taipa(n, METROS_REB, cor, COR["falha"], semente=semente)
    px = n / METROS_REB
    f = _fbm_periodico(n, semente + 21, base=3, oit=5)
    fis = np.exp(-(np.abs(f - 0.5) / np.maximum(ndi.gaussian_gradient_magnitude(f, 1.0, mode="wrap"), 1e-5) / (0.006 * px)) ** 2)
    fis *= _passo(_fbm_periodico(n, semente + 22, base=4, oit=3), 0.52, 0.62)
    # escorrências ligeiras: riscas ao alto, cinzento-acastanhadas, só em cachos
    esc = ndi.gaussian_filter(np.random.default_rng(semente + 23).normal(size=(n, n)), (0.55 * px, 0.035 * px), mode="wrap")
    esc = _passo(esc / esc.std(), 0.3, 2.0) * _passo(_fbm_periodico(n, semente + 24, base=3, oit=3), 0.42, 0.62)
    t = t * (1 - esc[..., None] * np.array([0.12, 0.10, 0.07]))
    return np.clip(t * (1 - 0.45 * fissuras * fis)[..., None], 0, 1), r - 0.2 * fis


def muro_jardim(n, metros, semente=341):
    """Muro de suporte moderno (081): pedras poligonais de grés alaranjado, umas cor de vinho, com junta fina clara."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(semente)
    px = n / metros
    lado = int(round(metros / 0.27))
    P = (np.stack(np.meshgrid(np.arange(lado), np.arange(lado)), -1).reshape(-1, 2) + rng.uniform(-0.05, 1.05, (lado * lado, 2))) * n / lado
    m = len(P)
    Q = np.concatenate([P + (i * n, j * n) for i in (-1, 0, 1) for j in (-1, 0, 1)])
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    w = [(_fbm_periodico(n, semente + s, base=int(metros * 6), oit=3) - 0.5) * 0.06 * px for s in (1, 2)]
    d, i = cKDTree(Q).query(np.stack([yy + w[0], xx + w[1]], -1).reshape(-1, 2), k=2)
    b, i = ((d[:, 1] - d[:, 0]) / px / 2).reshape(n, n), (i[:, 0] % m).reshape(n, n)
    lg = int(round(1.5 * px))
    gl, _c, gr = _grao(lg)
    iy, ix = (yy.astype(int) + rng.integers(0, lg, m)[i]) % lg, (xx.astype(int) + rng.integers(0, lg, m)[i]) % lg
    pal = np.array([(1, 1, 1), (1.05, 1.02, 0.95), (0.92, 0.90, 0.92), (1.1, 1.12, 1.05), (0.62, 0.50, 0.55)])
    tin = pal[rng.choice(len(pal), m, p=[0.36, 0.26, 0.18, 0.13, 0.07])][i]
    man = _fbm_periodico(n, semente + 5, base=int(metros * 3), oit=4)
    t = _lin(COR["jardim"]) * (np.exp(rng.normal(0, 0.13, m))[i] * (0.3 + 0.7 * gl[iy, ix]) * (0.75 + 0.5 * man))[..., None] * tin
    a = (1 - _passo(b, 0.004, 0.010)) * _passo(man, 0.36, 0.56)       # a junta clara falha aqui e ali
    t = t * (1 - 0.25 * (1 - _passo(b, 0.0, 0.02)))[..., None]
    t = t * (1 - a[..., None]) + _lin(COR["jardim_junta"]) * a[..., None]
    return np.clip(t, 0, 1) ** (1 / 2.2), ndi.gaussian_filter(0.4 * _passo(b, 0, 0.02) + 0.35 * gr[iy, ix], 0.7, mode="wrap")


def materiais(material, px):
    """Cria os materiais da cerca. px: função que encolhe as texturas no rascunho."""
    def cria(nome, t, metros, nrm, forca):
        material(nome, (1, 1, 1), 0.94, imagem(nome, t), normal=nrm, forca=forca, escala=2.0 / metros, vcor=True)
    red = lambda a, k: ndi.zoom(a, 1 / k, order=1, mode="grid-wrap", grid_mode=True)      # noqa: E731
    g = alvenaria(px(720), [(0.009, 0.6), (0.0165, 0.9), (0.042, 1.0)])
    n1 = imagem("cv_gres_n", normais(red(g[0][1], 2), METROS))
    for nome, (t, _r), nn in zip(GRAUS, g, (n1, n1, n1)):
        cria(nome, t, METROS, nn, 0.31)
    t, r = reboco_inteiro(px(896), COR["reboco"])
    cria("cv_reboco", t, METROS_REB, imagem("cv_reboco_n", normais(red(r, 2), METROS_REB)), 0.35)
    t, r = alvenaria(px(512), [(0.012, 0.9)], semente=361, altura=(0.11, 0.20), comp=(0.18, 0.44), tosco=0.22)[0]
    cria("cv_tosca", t, METROS, imagem("cv_tosca_n", normais(red(r, 2), METROS)), 0.42)
    t, r = reboco_inteiro(px(512), COR["rosa"], semente=351, fissuras=1.6)          # pé rosado: escorrências, fendas e falhas com relevo
    cria("cv_rosa", t, METROS_REB, imagem("cv_rosa_n", normais(red(r, 2), METROS_REB)), 0.6)
    t, r = muro_jardim(px(448), 4.0)
    cria("cv_jardim", t, 4.0, imagem("cv_jardim_n", normais(red(r, 2), 4.0)), 0.5)
    material("cv_capa", COR["capa"], 0.92)
    # cunhais: silhares maiores e um pouco mais escuros do que o pano, sem fazerem moldura
    t, r = cunhal(px(384), tuple(c * 0.92 for c in COR["pedra"]), tuple(c * 0.90 for c in COR["junta"]), semente=381)
    cria("cv_cunhal", t, METROS_CUNHAL, imagem("cv_cunhal_n", normais(red(r, 2), METROS_CUNHAL)), 0.38)
    # topo gasto: a massa da taipa com terra e pó de pedra, sem pintas nem juntas desenhadas
    n = px(384)
    t, r = taipa(n, METROS_REB, COR["topo"], COR["topo_pedra"], semente=371)
    man = _fbm_periodico(n, 372, base=4, oit=5)[..., None] - 0.5
    med = t.mean((0, 1))
    t = np.clip((med + (t - med) * 0.75) * (1 + 0.55 * man * np.array([0.9, 1.0, 1.15])), 0, 1)
    cria("cv_topo", t, METROS_REB, imagem("cv_topo_n", normais(red(r, 2), METROS_REB)), 0.35)



# ---------------------------------------------------------------- paredes

DZ = 0.9        # filas da grelha: cotas múltiplas de 0,9 m, as mesmas em todas as faces (as arestas comuns batem certo)


def _w(sem, amp):
    """Desvio de uma aresta com a cota: linear entre as filas da grelha."""
    zz = np.arange(10, 70) * DZ
    v = np.random.default_rng(sem).uniform(-1.0, 0.25, len(zz)) * amp
    return lambda z: np.interp(z, zz, v)


def parede(m, linha, N, zb, zt, campo, graus=(-0.5, 0.35, 1.0), nomes=GRAUS, amp=0.03, talude=0.0, degrau=None, arestas=(None, None), passo=1.2, cunhais=(False, False),
           faixas=(), furos=(), desloc=(0.0, 0.0), semente=0, fino=0.12, tol=0.035, dz=1, nfora=None):
    """Face de um muro ao longo de `linha` (n, 2), do pé zb ao topo zt (por estação). N: normais para fora por estação; nas pontas o vetor em
    que a aresta se desloca (bissetriz). campo(s, z) → grau de reboco: abaixo de graus[0] é nomes[0], acima de graus[-1] é nomes[-1].
    degrau = (cota, saliência) do pé mais largo; arestas: funções da cota que gastam cada aresta; faixas = [(z0, z1, material)] corridas (z1 pode ser uma função de s);
    furos = [(s, z, largura, altura)]: agulheiros com fundo."""
    from contourpy import contour_generator
    linha, N, zb, zt = (np.asarray(a, float) for a in (linha, N, zb, zt))
    S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(linha, axis=0), axis=1))]
    L = S[-1]
    d_ = linha[-1] - linha[0]
    nrm = np.array([d_[1], -d_[0]]) / np.linalg.norm(d_)
    if nrm @ (N[len(N) // 2] if nfora is None else np.asarray(nfora, float)) < 0:
        nrm = -nrm

    def P(s, z, fundo=0.0):
        s, z = np.atleast_1d(s).astype(float), np.atleast_1d(z).astype(float)
        X = np.stack([np.interp(s, S, linha[:, k]) for k in (0, 1)], 1)
        V = np.stack([np.interp(s, S, N[:, k]) for k in (0, 1)], 1)
        t = np.interp(s, S, zt)
        e = talude * np.clip(t - z, 0, 14) / 10
        if degrau:
            e = e + degrau[1] * np.clip((degrau[0] - z) / 0.12, 0, 1)
        if amp:
            jan = np.clip(np.minimum(s, L - s) / 0.7, 0, 1) * np.clip((t - z) / 0.6, 0, 1)
            a = fbm(X[:, 0] + 500, X[:, 1] - z * 1.7 + 900, 1.6, 61)
            b = fbm(X[:, 1] + 700 + z * 0.8, X[:, 0] + z * 1.3 + 300, 3.8, 62)
            e = e + amp * jan * (1.2 * a + 0.8 * b - 1.0)
        for f, q in zip(arestas, (s, L - s)):
            if f is not None:
                e = e + f(z) * np.clip(1 - q / 0.45, 0, 1) * np.clip((t - z) / 0.05, 0, 1)
        X = X + V * (e - fundo)[:, None]
        return np.column_stack([X, z])

    face = shapely.make_valid(shapely.Polygon([*zip(S, zb), *zip(S[::-1], zt[::-1])]))
    z0, z1 = float(zb.min()), float(zt.max())
    resto = face
    zonas = []
    buracos = [shapely.box(s - w / 2, z, s + w / 2, z + h) for s, z, w, h in furos]
    if buracos:
        resto = resto.difference(shapely.union_all(buracos))
    for a, b, mt in faixas:
        if callable(b):                             # limite de cima irregular
            sb = np.linspace(-0.2, L + 0.2, max(int(L / 0.18), 4))
            g = shapely.Polygon([(-1, a), (L + 1, a), *zip(sb[::-1], b(sb)[::-1])])
        else:
            g = shapely.box(-1, a, L + 1, b)
        zonas.append((resto.intersection(g), mt, 0))
        resto = resto.difference(g)
    for k, tem in enumerate(cunhais):
        if tem:
            g = PED._dentes(L, tem[0], z1, -1 if k == 0 else 1, k, semente + k)
            zonas.append((resto.intersection(g), "cv_cunhal", -1 if k == 0 else 1))
            resto = resto.difference(g)
    amin = 0.06 * (tol / 0.035) ** 1.5
    ss = np.linspace(-0.3, L + 0.3, max(int(L / fino), 4))
    zz = np.linspace(z0 - 0.3, z1 + 0.3, max(int((z1 - z0) / fino), 4))
    C = campo(*np.meshgrid(ss, zz))
    cg = contour_generator(ss, zz, C, fill_type="OuterOffset")
    lim = [-1e9, *graus, 1e9]
    dentro = resto
    for k in range(len(nomes) - 1, 0, -1):
        ps = []
        for pts, off in zip(*cg.filled(lim[k], 1e9)):
            ps.append(shapely.Polygon(pts[off[0]:off[1]], [pts[off[j]:off[j + 1]] for j in range(1, len(off) - 1)]))
        g = shapely.union_all([shapely.make_valid(p.simplify(tol)) for p in ps if p.area > amin]) if ps else shapely.Polygon()
        g = shapely.union_all([shapely.Polygon(p.exterior, [h for h in p.interiors if shapely.Polygon(h).area > amin]) for p in shapely.get_parts(g) if p.geom_type == "Polygon"])
        zonas.append((dentro.intersection(g), nomes[k], 0))
        dentro = dentro.difference(g)
    zonas.append((dentro, nomes[0], 0))
    limpa = lambda g: shapely.union_all([p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area > 1e-4])     # noqa: E731
    zonas = [(limpa(g), mt, t) for g, mt, t in zonas]
    gs = np.unique(np.r_[np.arange(passo, L - passo * 0.4, passo), [x for x in (0.45, L - 0.45) if any(arestas) and L > 2]])
    gz = [k * DZ for k in range(int(z0 / DZ), int(z1 / DZ) + 1) if k % dz == 0] + ([degrau[0], degrau[0] - 0.12] if degrau else [])
    gr = [shapely.LineString([(x, z0 - 1), (x, z1 + 1)]) for x in gs] + [shapely.LineString([(-1, z), (L + 1, z)]) for z in gz]
    corpo = shapely.union_all([g for g, *_ in zonas])
    linhas = [g.boundary for g, *_ in zonas if not g.is_empty] + [shapely.intersection(shapely.MultiLineString(gr), corpo)]
    shapely.prepare([g for g, *_ in zonas])
    for p in shapely.get_parts(shapely.polygonize([shapely.union_all(linhas, grid_size=1e-3)])):
        c = p.representative_point()
        for g, mt, t in zonas:
            if not g.is_empty and g.distance(c) < 2e-3:
                break
        else:
            continue
        for tri in triangulos(p):
            ar = (tri[1][0] - tri[0][0]) * (tri[2][1] - tri[0][1]) - (tri[2][0] - tri[0][0]) * (tri[1][1] - tri[0][1])
            if abs(ar) < 1e-6:
                continue
            q = P(tri[:, 0], tri[:, 1])
            uv = ([(s, z) for s, z in tri] if t == -1 else [(L - s, z + FIADA) for s, z in tri] if t == 1 else [(s + desloc[0], z + desloc[1]) for s, z in tri])
            nf = np.cross(q[1] - q[0], q[2] - q[0])
            if nf[:2] @ nrm < 0:
                q, uv = q[::-1], uv[::-1]
            m.face([tuple(v) for v in q], mt, uv)
    for s, z, w, h in furos:
        c = [(s - w / 2, z), (s + w / 2, z), (s + w / 2, z + h), (s - w / 2, z + h)]
        a, b = P(*np.array(c).T), P(*np.array(c).T, fundo=0.35)
        o = P(s, z + h / 2, 0.17)[0]
        face_n(m, [tuple(v) for v in b], (*nrm, 0), "penumbra")
        for i in range(4):
            j = (i + 1) % 4
            q = [a[i], a[j], b[j], b[i]]
            face_n(m, [tuple(v) for v in q], o - np.mean(q, 0), "penumbra")


def ruido(s, z, esc, sem, alt=1.6):
    """Ruído 0..1 com manchas deitadas (alt vezes mais compridas do que altas)."""
    s, z = np.asarray(s, float), np.asarray(z, float)
    return fbm(s.ravel() + 300.0, z.ravel() * alt + 300.0, esc, sem, 5).reshape(s.shape)
