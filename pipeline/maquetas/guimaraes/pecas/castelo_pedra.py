"""Pedra do castelo de Guimarães 1.0: silharia por fiadas, pátina e coordenadas de textura (medidas-castelo.md §8;
fotografias 011, 012, 017, 022 a 028, 033, 036, 041, 052, 058).

Torres, panos e alcáçova têm a mesma silharia: fiadas de 0,36 a 0,49 m, blocos de 0,5 a 1,1 m, junta fina. Uma só imagem de
8 m serve a todos; o que a impede de se ver repetida é a pátina, que não está na imagem: cor por vértice sobre uma malha de
0,36 x 0,9 m nas paredes, calculada no espaço (escorridos a prumo, topos com líquen, pés húmidos), e um desvio da imagem por
face e por cada 8 m de altura. Só a face interior do pano SO é de pedra miúda (058)."""
import math

import numpy as np

PERIODO = 8.0  # m por imagem da silharia
FIADAS = [0.42, 0.38, 0.45, 0.40, 0.47, 0.37, 0.43, 0.49, 0.39, 0.44, 0.36, 0.46, 0.41, 0.48, 0.38, 0.43, 0.40, 0.45, 0.39]
FIADAS = [f * PERIODO / sum(FIADAS) for f in FIADAS]
COTAS = np.concatenate([[0], np.cumsum(FIADAS)])  # cotas das juntas horizontais dentro do período

SILHAR = ("pedra", "pedra_panos", "pedra_alcacova")
COM_PATINA = (*SILHAR, "pedra_miuda", "cunhal", "capa_merlao", "ponta_merlao", "cantaria_castelo", "lajes_adarve")
TOPOS = ("capa_merlao", "ponta_merlao")

# escorridos medidos (§8, 011, 041): (x, z) do GLB no eixo, meia largura, cota de cima, cota de baixo, força
ESCORRIDOS = [((50.7, -114.6), 0.75, 54.0, 36.0, 0.75), ((46.6, -93.8), 0.55, 65.9, 45.0, 0.6), ((58.7, -61.2), 0.7, 54.2, 43.0, 0.55),
              ((59.6, -99.1), 0.7, 51.0, 41.0, 0.5), ((61.7, -93.3), 0.7, 51.0, 41.0, 0.5), ((43.5, -113.6), 0.5, 53.6, 41.0, 0.85),
              ((23.2, -90.6), 1.3, 50.0, 42.5, 0.5), ((34.6, -66.8), 0.5, 55.0, 47.0, 0.4)]


def fiadas_entre(z0, z1):
    """Cotas das juntas horizontais da silharia entre z0 e z1, com as pontas."""
    k0, k1 = int(math.floor(z0 / PERIODO)), int(math.floor(z1 / PERIODO))
    cs = [k * PERIODO + c for k in range(k0, k1 + 1) for c in COTAS[:-1]]
    return [z0, *[c for c in cs if z0 + 0.12 < c < z1 - 0.12], z1]


def granitar(t, metros, semente, escuro=0.5, claro=0.012, grao=1.0, ganho=1.0):
    """Granito velho por cima da silharia do kit: grão grosso, líquen negro miúdo e a escorrer, pintas de líquen branco
    (028 e 024 de perto). Tudo de pequena escala (até 40 cm) e por igual, para a imagem repetida não se notar."""
    from scipy import ndimage as ndi
    n = t.shape[0]
    px = n / metros
    r = np.random.default_rng(semente)

    def campo(sx, sy=None):
        c = ndi.gaussian_filter(r.normal(size=(n, n)).astype(np.float32), (max(0.6, (sy or sx) * px), max(0.6, sx * px)), mode="wrap")
        return (c - c.mean()) / c.std()
    lin = np.clip(t, 0, 1) ** 2.2
    m0 = np.median(lin, (0, 1))
    fino, medio, largo = campo(0.004), campo(0.012), campo(0.035)
    f = np.exp(grao * (0.10 * fino + 0.11 * medio + 0.08 * largo))
    manchas = campo(0.07, 0.10) + 0.55 * largo + 0.35 * medio
    fios = campo(0.022, 0.28) + 0.35 * medio + 0.5 * campo(0.16, 0.30)
    a = np.maximum(np.clip((manchas - 0.75) / 1.1, 0, 1), np.clip((fios - 0.8) / 1.1, 0, 1)) * escuro
    lin = lin * f[..., None] * (1 - a[..., None] * (1 - np.array([0.30, 0.285, 0.26])))
    lin *= ganho * m0 / np.median(lin, (0, 1))
    pintas = campo(0.010) + 0.8 * campo(0.09)
    b = np.clip((pintas - np.quantile(pintas, 1 - claro)) / 0.15, 0, 1)[..., None] * 0.75
    lin = lin * (1 - b) + np.array([0.70, 0.69, 0.62]) * b
    return np.clip(lin, 0, 1) ** (1 / 2.2)


def materiais_pedra(g):
    """Substitui pedra, pedra_panos, pedra_alcacova, cunhal e capas pelos do 1.0."""
    from kit.fotos import textura_foto
    imagem, normais, mk, silh, MATS = g["imagem"], g["normais"], g["material_kit"], g["textura_silhares"], g["MATS"]
    # tons do granito: cinzento, com alguns blocos mais frios, mais quentes ou mais escuros (011); nenhum amarelo vivo
    pal = [((1.0, 1.0, 1.0), 0.62), ((1.0, 0.985, 0.95), 0.14), ((0.98, 0.985, 0.975), 0.14), ((0.93, 0.92, 0.90), 0.10)]
    t, a = silh(n=2048, metros=PERIODO, fiadas_fixas=FIADAS, comp=(0.5, 1.1), cor=(0.955, 0.905, 0.785), desvio=0.14, paleta=pal, junta_m=0.014,
                junta_cor=(0.40, 0.38, 0.33), gasto_m=0.028, grao=0.95, liquen=0.16, liquen_cor=(0.50, 0.50, 0.46), oxido=0.03, escorrencias=0.22, semente=101)
    t = granitar(t, PERIODO, 111, ganho=1.13)
    img, nor = imagem("silharia", t), imagem("silharia_n", normais(a, 3.2))
    nor.scale(1536, 1536)
    for nome, cor in (("pedra", (1, 1, 1)), ("pedra_panos", (1, 1, 1)), ("pedra_alcacova", (1, 1, 1))):
        MATS[nome] = mk(nome, cor, 0.93, img, vcor=True, normal=nor, forca=0.8, escala=3.0 / PERIODO)
    t, a = silh(n=1024, metros=5.0, fiada=(0.17, 0.30), comp=(0.2, 0.6), cor=(0.88, 0.835, 0.73), desvio=0.12, paleta=pal, junta_m=0.018,
                junta_cor=(0.55, 0.52, 0.46), grao=0.8, liquen=0.10, liquen_cor=(0.50, 0.50, 0.46), oxido=0.04, escorrencias=0.2, irregular=0.12, semente=102)
    t = granitar(t, 5.0, 112, ganho=1.13)
    img = imagem("pedra_miuda", t)
    img.scale(768, 768)
    MATS["pedra_miuda"] = mk("pedra_miuda", (1, 1, 1), 0.94, img, vcor=True, normal=imagem("pedra_miuda_n", normais(a, 3.0)), forca=0.8, escala=3.0 / 5.0)
    # granito sem juntas, para as peças talhadas uma a uma
    t, a = textura_foto("rock_01", n=512, metros=2.0, cor=(0.87, 0.83, 0.74), contraste=0.7, saturacao=0.3, liquen=0.12, liquen_cor=(0.55, 0.55, 0.50), semente=103)
    t = granitar(t, 2.0, 113, escuro=0.4)
    img, nor = imagem("granito_liso", t), imagem("granito_liso_n", normais(a, 3.0))
    for nome in ("cunhal", "capa_merlao", "ponta_merlao", "cantaria_castelo", "lajes_adarve"):
        MATS[nome] = mk(nome, (1, 1, 1), 0.92, img, vcor=True, normal=nor, forca=0.6, escala=1.5)
    t, a = g["textura_granito"]((0.60, 0.575, 0.52), n=512, musgo_=False, semente=104)  # penedos: o musgo vem na cor por vértice
    t = granitar(t, 3.0, 114, escuro=0.45, claro=0.05, grao=1.1)  # líquen branco em pintas (028)
    MATS["penedo_musgo"] = mk("penedo_musgo", (1, 1, 1), 0.96, imagem("penedo_musgo", t), vcor=True, normal=imagem("penedo_musgo_n", normais(a, 9.0)), forca=0.45)
    # hera do castelo: a folhagem comum, mais clara (à sombra as folhas de 10 cm davam quase preto)
    t, a = g["textura_hera"](n=256)
    MATS["hera_castelo"] = mk("hera_castelo", (1, 1, 1), 0.95, imagem("hera_castelo", np.clip(t * 1.55, 0, 1)), normal=imagem("hera_castelo_n", normais(a, 3.0)), forca=0.5)


# ------------------------------------------------------------------ ruído e pátina


def _hash(i, j, k, s):
    v = np.sin(i * 127.1 + j * 311.7 + k * 74.7 + s * 53.3) * 43758.5453
    return v - np.floor(v)


def ruido(x, y, z, s):
    """Ruído de valor 3D, 0..1."""
    i, j, k = np.floor(x), np.floor(y), np.floor(z)
    f = [t - q for t, q in ((x, i), (y, j), (z, k))]
    f = [t * t * (3 - 2 * t) for t in f]
    out = 0.0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                w = (f[0] if a else 1 - f[0]) * (f[1] if b else 1 - f[1]) * (f[2] if c else 1 - f[2])
                out = out + w * _hash(i + a, j + b, k + c, s)
    return out


def _deg(a, b, v):
    t = np.clip((v - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def patina(P, N, nomes, topo, cota):
    """Cor (linear, 0..1) que multiplica a imagem em cada canto. P, N: pontos e normais; nomes: material de cada canto;
    topo(x, y): cota do parapeito; cota: terreno."""
    x, y, z = P.T
    d = topo(x, y) - z  # abaixo do parapeito
    h = z - cota(x, y)
    parede = np.abs(N[:, 2]) < 0.5
    # escorridos: ruído só em planta, por isso correm a prumo; fortes sob o parapeito, alguns até ao chão
    r1, r2 = ruido(x / 0.55, y / 0.55, 0 * x, 1), ruido(x / 1.2, y / 1.2, 0 * x, 2)
    m = ruido(x / 1.3, y / 1.3, z / 2.6, 3)
    alc = 1.5 + 6.0 * ruido(x / 0.8, y / 0.8, 0 * x, 12)  # cada escorrido desce o seu tanto
    esc = 0.62 * _deg(0.42, 0.72, r1) * np.exp(-np.clip(d, 0, 99) / alc) + 0.34 * _deg(0.60, 0.80, r2) * np.exp(-np.clip(d, 0, 99) / 12.0)
    esc = esc * (0.6 + 0.8 * m) * parede
    for (ex, ez), w, y1, y0, f in ESCORRIDOS:
        q = np.hypot(x - ex, y + ez) / w
        fio = np.exp(-(q ** 2) * 0.8) * _deg(y0, y0 + 5, z) * _deg(y1 + 0.3, y1 - 0.4, z)
        esc = np.maximum(esc, f * fio * parede)
    grande = ruido(x / 6.0, y / 6.0, z / 5.0, 4)
    nodoa = 0.30 * _deg(0.55, 0.85, ruido(x / 0.6, y / 0.6, z / 2.4, 9)) * (0.4 + _deg(0.3, 0.7, grande)) * parede  # líquen negro em manchas
    k = np.clip(esc + nodoa + 0.10 * _deg(0.4, 0.8, grande) + 0.16 * np.exp(-np.clip(h, 0, 99) / 0.9) * parede, 0, 0.85)
    esc_cor = np.array([0.20, 0.185, 0.155])
    c = 1 - k[:, None] * (1 - esc_cor)
    # zonas mais quentes, abrigadas (011: torre NE; 024: face E da torre S)
    q = 0.55 * _deg(0.5, 0.8, ruido(x / 4.0, y / 4.0, z / 6.0, 5))
    c = c * (1 - q[:, None] * (1 - np.array([1.0, 0.93, 0.79])))
    # líquen e musgo nos topos: capas, pontas e faces viradas para cima
    ts = np.isin(nomes, TOPOS)
    cima = (N[:, 2] > 0.5) | ts
    v = np.where(ts, 0.35, 0.15) + 0.55 * _deg(0.35, 0.75, ruido(x / 0.7, y / 0.7, z / 0.7, 6))
    v = np.where(cima & (nomes != "lajes_adarve"), v, 0.0)
    c = c * (1 - v[:, None] * (1 - np.array([0.42, 0.44, 0.24])))
    c[nomes == "pedra_alcacova"] *= np.array([0.80, 0.83, 0.78])  # face norte, com líquen (041)
    c[nomes == "lajes_adarve"] *= (0.86 + 0.14 * m[nomes == "lajes_adarve"])[:, None]
    b = nomes == "cunhal"  # cada bloco com o seu tom
    c[b] *= (0.88 + 0.12 * _hash(np.floor(x[b] * 1.1), np.floor(y[b] * 1.1), np.round(z[b] / 0.42), 7))[:, None]
    c[~np.isin(nomes, COM_PATINA)] = 1.0
    return np.clip(c, 0, 1)


def patina_penedo(P, N, topo, laje, sem):
    """Penedos: musgo por cima e a escorrer pelo alto das faces a pique, líquen escuro em baixo (022, 023, 024, 026)."""
    x, y, z = P.T
    r = ruido(x / 0.8, y / 0.8, z / 0.8, sem)
    f = ruido(x / 0.3, y / 0.3, z / 0.3, sem + 1)
    g_ = ruido(x / 2.6, y / 2.6, z / 2.6, sem + 2)
    if laje:  # dorsos largos: musgo em línguas, com a rocha nua à vista
        m = _deg(0.50, 0.68, 0.55 * g_ + 0.3 * r + 0.15 * f) * 0.85
    else:
        alto = np.clip(1 - (topo - z) / 1.9, 0, 1)
        m = np.maximum(_deg(0.45, 0.85, N[:, 2] + 0.5 * (r - 0.5)), _deg(0.45, 0.8, alto * 0.75 + 0.45 * (r - 0.4) + 0.25 * (f - 0.5)))
        m = m * np.where(topo - z < 2.4, 1.0, 0.35)
    k = 0.42 * _deg(0.4, 0.8, ruido(x / 0.6, y / 0.6, z / 3.0, sem + 3)) + 0.25 * _deg(0.5, 0.8, f)
    c = 1 - np.clip(k, 0, 0.8)[:, None] * (1 - np.array([0.30, 0.29, 0.26]))
    verde = np.array([0.34, 0.37, 0.07]) * (0.65 + 0.7 * f)[:, None]
    return np.clip(c * (1 - m[:, None]) + verde * m[:, None], 0, 1)


# ------------------------------------------------------------------ malha das paredes e UV


def chao_visto(g):
    """Cota do chão tal como vai no GLB (o relevo do parque, que alisa o MDT)."""
    from kit import chao
    r = g["RELEVO"]
    return lambda x, y: np.asarray(chao._bilinear(r.xs, r.Z, np.asarray(x, float), np.asarray(y, float)))


def enterradas(pts, cota, folga=0.03):
    """A face (n x 3) está toda debaixo da terra? Ponto a ponto, com o chão mais baixo a 0,15 m à volta (as faces de baixo,
    que ninguém vê, só com o chão por cima delas)."""
    pts = np.asarray(pts, float)
    baixo = len(pts) >= 3 and np.ptp(pts[:, 2]) < 0.02 and sum(np.cross(pts[k] - pts[0], pts[k + 1] - pts[0])[2] for k in range(1, len(pts) - 1)) < 0
    q = np.vstack([pts, pts.mean(0)])
    viz = ((0, 0),) if baixo else ((0, 0), (0.15, 0), (-0.15, 0), (0, 0.15), (0, -0.15))
    zm = np.min([cota(q[:, 0] + a, q[:, 1] + b) for a, b in viz], 0)
    return bool(np.all(q[:, 2] < zm - (0.02 if baixo else folga)))


def quadricular(m, mats, ds=0.36, dz=0.9, cota=None):
    """Parte as faces grandes de parede (de silharia) numa quadrícula de ds x dz, para a pátina ter vértices onde assentar.
    As faces são convexas (triângulos e quadriláteros do Corpo)."""
    def partir(pts, val, passo):
        out = [pts]
        lo, hi = min(map(val, pts)), max(map(val, pts))
        for k in range(int(math.floor(lo / passo)) + 1, int(math.ceil(hi / passo))):
            c = k * passo
            novo = []
            for pl in out:
                a, b = [], []
                for p, q in zip(pl, pl[1:] + pl[:1]):
                    vp, vq = val(p) - c, val(q) - c
                    if vp <= 1e-6:
                        a.append(p)
                    if vp >= -1e-6:
                        b.append(p)
                    if (vp < -1e-6 and vq > 1e-6) or (vp > 1e-6 and vq < -1e-6):
                        r = p + (q - p) * (vp / (vp - vq))
                        a.append(r)
                        b.append(r)
                novo += [w for w in (a, b) if len(w) >= 3 and max(map(val, w)) - min(map(val, w)) > 1e-4]
            out = novo
        return out
    V, F, M, fx = [], [], [], set()
    for i, (f, mt) in enumerate(zip(m.f, m.m)):
        pts = [np.array(m.v[k]) for k in f]
        partes = [pts]
        if mats[mt] in SILHAR and len(pts) >= 3:
            n = sum(np.cross(pts[k] - pts[0], pts[k + 1] - pts[0]) for k in range(1, len(pts) - 1))
            A = np.linalg.norm(n) / 2
            if A > 0.45 and abs(n[2]) < 0.3 * 2 * A:
                t = np.array([-n[1], n[0]]) / np.hypot(n[0], n[1])
                if t[0] < 0 or (abs(t[0]) < 1e-9 and t[1] < 0):
                    t = -t
                partes = [w for q in partir(pts, lambda p: p[2], dz) for w in partir(q, lambda p: float(p[:2] @ t), ds)]
        for q in partes:
            if cota is not None and enterradas(q, cota):  # o que fica enterrado não se vê nem vai no GLB
                continue
            if i in m.fixas:
                fx.add(len(F))
            F.append(list(range(len(V), len(V) + len(q))))
            V += [tuple(map(float, p)) for p in q]
            M.append(mt)
    m.v, m.f, m.m, m.fixas = V, F, M, fx


def acabar(ob, mats, topo, cota, linha=None, metros=3.0):
    """UV em metros / 3 e cor por vértice. linha: Linha do paramento de fora (panos): a imagem corre ao longo dela, sem
    saltar nas curvas."""
    me = ob.data
    nl, nf = len(me.loops), len(me.polygons)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    vi, lt, mi = np.empty(nl, int), np.empty(nf, int), np.empty(nf, int)
    me.loops.foreach_get("vertex_index", vi)
    me.polygons.foreach_get("loop_total", lt)
    me.polygons.foreach_get("material_index", mi)
    nr, ce = np.empty(nf * 3), np.empty(nf * 3)
    me.polygons.foreach_get("normal", nr)
    me.polygons.foreach_get("center", ce)
    nr, ce = nr.reshape(-1, 3), ce.reshape(-1, 3)
    pol = np.repeat(np.arange(nf), lt)
    P, N = co.reshape(-1, 3)[vi], nr[pol]
    nomes = np.array([x.split(".")[0] for x in mats], dtype=object)[mi]
    hz = np.abs(nr[:, 2]) > 0.7
    h = np.maximum(np.hypot(nr[:, 0], nr[:, 1]), 1e-6)
    t = np.stack([-nr[:, 1], nr[:, 0]], 1) / h[:, None]
    org = np.zeros((nf, 2))
    s0 = np.zeros(nf)
    # desvio por orientação da parede e por período de altura: a mesma pedra não volta a aparecer por cima
    ang = np.round(np.arctan2(t[:, 1], t[:, 0]) / 0.35)
    # uma só direção por parede: um desvio de milésimos na normal, a 60 m da origem, saltava decímetros e partia as pedras
    area = np.empty(nf)
    me.polygons.foreach_get("area", area)
    cen = P[:, :2].mean(0)
    for k in np.unique(ang[~hz]):
        q = np.nonzero((~hz) & (np.abs(ang - k) <= 1))[0]
        r = t[q[ang[q] == k]]
        tm = (r * area[q[ang[q] == k], None]).sum(0)
        tm /= max(np.hypot(*tm), 1e-9)
        q = q[ang[q] == k]
        t[q[r @ tm > 0.998]] = tm
    org[:] = cen
    seg = np.full(nf, -1)
    if linha is not None:
        for i in np.nonzero(~hz)[0]:
            j = linha._i(linha.s_de(*ce[i, :2]))
            tl = linha.seg[j] / linha.L[j]
            k = float(t[i] @ tl)
            if abs(k) > 0.8:
                t[i], org[i], seg[i] = tl, linha.p[j], j
                s0[i] = np.sign(k)
                ang[i] = np.sign(k) * 50
    des = PERIODO * _hash(ang, np.floor(ce[:, 2] / PERIODO), 0 * ang, 8)
    p2 = P[:, :2] - org[pol]
    u = np.sum(p2 * t[pol], 1)
    if linha is not None:  # ao longo da linha, entre bissetrizes: as pedras dão a volta às curvas sem saltos, por fora e por dentro
        tg = linha.seg / linha.L[:, None]
        vira = np.arctan2(tg[:-1, 0] * tg[1:, 1] - tg[:-1, 1] * tg[1:, 0], np.sum(tg[:-1] * tg[1:], 1))
        meia = np.tan(np.concatenate([[0], vira, [0]]) / 2)
        j = seg[pol]
        d = p2[:, 1] * t[pol][:, 0] - p2[:, 0] * t[pol][:, 1]
        a0, a1 = d * meia[j], d * meia[j + 1]
        L_ = linha.L[j]
        u = np.where(j >= 0, (linha.ac[j] + L_ * (u - a0) / np.maximum(L_ - a0 - a1, 0.2)) * s0[pol], u)
    u = np.where(hz[pol], P[:, 0], u + des[pol])
    v = np.where(hz[pol], P[:, 1], P[:, 2])
    uv = me.uv_layers.active or me.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", (np.stack([u, v], 1) / metros).ravel().astype(np.float32))
    c = patina(P, N, nomes[pol], topo, cota)
    at = me.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="CORNER")
    at.data.foreach_set("color", np.concatenate([c, np.ones((nl, 1))], 1).ravel().astype(np.float32))
    me.color_attributes.active_color = at
