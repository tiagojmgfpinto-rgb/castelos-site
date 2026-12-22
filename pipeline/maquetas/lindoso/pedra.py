"""Pedra do Lindoso (volta 7, 0.12 piloto; ordem do Tiago, 22 dez. 2026): silharia gasta da torre e da cerca, alvenaria dos
baluartes com pedras fotografadas, lajes dos topos, penedos e granito dos espigueiros.

Só imagens: nenhuma forma, UV nem cor por vértice depende deste ficheiro. Cada função devolve (cor sRGB 0–1, relevo), com a
linha 0 em baixo (como kit.texturas.imagem), repete sem costura, e tem a cor média (linear) igual a `cor`."""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from kit.fotos import FONTES, PASTA, USADAS
from kit.silhares import _fbm_periodico, _grao

LUM = np.array([0.2126, 0.7152, 0.0722])


def fbm(n, semente, metros, tam, oit=4):
    """Ruído periódico normalizado (média 0, desvio 1) com manchas de c. `tam` metros."""
    m = _fbm_periodico(n, semente, base=max(1.0, 0.32 * metros / tam), oit=oit)
    return (m - m.mean()) / m.std()


def edt(m, orla):
    """Distância (px) ao falso mais próximo, periódica até `orla` px."""
    return ndi.distance_transform_edt(np.pad(m, orla, mode="wrap"))[orla:-orla, orla:-orla]


def media(t, cor):
    """Textura linear -> sRGB com a cor média (linear) pedida."""
    for _ in range(3):
        t = np.clip(t * (np.array(cor) ** 2.2 / t.reshape(-1, 3).mean(0)), 0, 1)
    return t ** (1 / 2.2)


def crosta(n, metros, semente, fr, tam, zona=2.0, pedra=None, fio=0.25, rend=0.6):
    """Máscara 0–1 de líquen: placas de c. `tam` m, de bordo nítido e recortado, juntas em zonas de c. `zona` m e (com
    `pedra`, um número ao acaso por pedra) mais numa pedra do que na do lado. `fr` = fração da área."""
    m = fbm(n, semente, metros, tam, 5) + 0.9 * fbm(n, semente + 1, metros, zona, 2)
    if pedra is not None:
        m = m + 0.7 * pedra
    a = np.clip((m - np.quantile(m, 1 - fr)) / fio + 0.5, 0, 1)
    fino = fbm(n, semente + 2, metros, 0.025, 2)               # a placa é rendilhada por dentro
    return a * np.clip(1 - rend * np.clip(0.45 * fino + 0.1, 0, 1), 0, 1)


def por(t, cor, a, gra=None):
    c = np.array(cor) ** 2.2 * (1 if gra is None else gra[..., None])
    return t * (1 - a[..., None]) + c * a[..., None]


def bordo_gasto(cel, d1, raio, orla, k_m):
    """Distância (m) ao bordo de cada pedra com os cantos arredondados pelo `raio` dela (negativa fora da pedra). `d1` é a
    distância ao limite da célula; o raio nunca passa de 45 % da meia largura da pedra."""
    larg = ndi.maximum(d1, cel, np.arange(len(raio)))
    ra = np.minimum(raio, 0.45 * larg)[cel]
    miolo = np.pad(d1 > ra, orla, mode="wrap")
    d2, (i, j) = ndi.distance_transform_edt(~miolo, return_indices=True)
    outra = np.pad(cel, orla, mode="wrap")[i, j][orla:-orla, orla:-orla] != cel
    d2 = d2[orla:-orla, orla:-orla] / k_m
    return np.where(d1 > ra, d1, np.where(outra, -0.05, ra - d2))


def grao_px(n, semente, sig):
    g = ndi.gaussian_filter(np.random.default_rng(semente).normal(0, 1, (n, n)), sig, mode="wrap")
    return g / g.std()


# ---------------------------------------------------------------- silharia (torre e cerca)

def silharia(n, metros, fiada, comp, cor, semente, desvio=0.13, junta=0.014, raio=0.045, onda=0.03, junta_cor=(0.22, 0.21, 0.19),
             branco=0.05, tam_branco=0.10, cor_branco=(0.90, 0.885, 0.84), preto=0.04, amarelo=0.01, ferrugem=0.03, manchas=0.12, escorr=0.25, calcos=0.06, almofada=0.05, bisel=0.028):
    """Silhares em fiadas como nas fotos 087 (torre) e 180 (cerca): fiadas de altura desigual, um pouco onduladas, silhares de
    cantos gastos (raio `raio`), junta escura e funda que abre nos cantos, face picada de grão grosso, tom e tinta próprios de
    cada pedra (algumas cor de ferrugem), manchas largas de tom e líquen. `calcos`: fração dos silhares partidos em dois na
    altura ou com uma pedra estreita ao lado."""
    r = np.random.default_rng(semente)
    k_m = n / metros
    hs = []
    while sum(hs) < metros - 0.5 * fiada[0]:
        hs.append(r.uniform(*fiada))
    ys = np.round(np.concatenate([[0], np.cumsum(hs)]) * n / sum(hs)).astype(int)
    cel, k = np.zeros((n, n), int), 0
    juntas_ant = np.array([-9.0])
    for y0, y1 in zip(ys[:-1], ys[1:]):
        melhor = None
        for _ in range(12):                                    # mata-juntas: a fiada de cima evita os prumos da de baixo
            ws = []
            while sum(ws) < metros - 0.5 * comp[0]:
                ws.append(comp[0] + (comp[1] - comp[0]) * r.beta(1.6, 2.2))
            xs = np.cumsum(ws) * metros / sum(ws) + r.uniform(0, metros)
            d = np.abs((xs[:, None] - juntas_ant[None] + metros / 2) % metros - metros / 2).min(1)
            s = np.minimum(d, 0.12).mean()
            if melhor is None or s > melhor[0]:
                melhor = (s, xs, ws)
        xs = melhor[1]
        juntas_ant = xs % metros
        px = np.round(xs * k_m).astype(int)
        for a, b in zip(np.concatenate([[px[-1] - n], px[:-1]]), px):
            ix = np.arange(a, b) % n
            cel[np.ix_(np.arange(y0, y1), ix)] = k
            q, larg = r.random(), b - a
            if q < calcos * 0.5 and larg > 0.45 * k_m:         # partido ao baixo
                cel[np.ix_(np.arange(y0 + int((y1 - y0) * r.uniform(0.4, 0.6)), y1), ix)] = k + 1
                k += 1
            elif q < calcos and larg > 0.45 * k_m:             # calço estreito
                cel[np.ix_(np.arange(y0, y1), ix[:int(r.uniform(0.11, 0.17) * k_m)])] = k + 1
                k += 1
            k += 1
    yy, xx = np.mgrid[0:n, 0:n]
    wy = (onda * 0.5 * fbm(n, semente + 1, metros, 1.3, 2) + 0.004 * fbm(n, semente + 2, metros, 0.12, 3)) * k_m
    wx = (onda * 0.3 * fbm(n, semente + 3, metros, 0.6, 2) + 0.004 * fbm(n, semente + 4, metros, 0.12, 3)) * k_m
    cel = cel[(yy + wy.astype(int)) % n, (xx + wx.astype(int)) % n]
    dentro = np.ones((n, n), bool)
    for ax in (0, 1):
        dentro &= (cel == np.roll(cel, 1, ax)) & (cel == np.roll(cel, -1, ax))
    orla = int(0.6 * k_m)
    d1 = edt(dentro, orla) / k_m
    ra = raio * np.clip(1 + 0.45 * r.normal(0, 1, k + 1), 0.35, 2.0)         # cada pedra com os cantos mais ou menos gastos
    s = bordo_gasto(cel, d1, ra, orla, k_m) - junta / 2 * np.clip(1 + 0.45 * fbm(n, semente + 11, metros, 0.35, 3), 0.3, 2.2)
    pedra = np.clip(s / 0.006 + 0.5, 0, 1)
    perfil = np.clip(s / bisel, 0, 1) ** 0.6
    # face picada: grão da foto de granito (um pedaço por pedra), cristais e covas do pico
    lado = int(round(1.5 * k_m))
    gl, gc, gr = _grao(lado)
    ox, oy = r.integers(0, lado, k + 1)[cel], r.integers(0, lado, k + 1)[cel]
    iy, ix = (yy + oy) % lado, (xx + ox) % lado
    g1, g2, g3 = grao_px(n, semente + 5, 0.8), grao_px(n, semente + 6, 0.009 * k_m), fbm(n, semente + 7, metros, 0.10, 3)
    covas = np.clip((g2 - 1.1) / 0.8, 0, 1)
    gra = (1 + 0.5 * (gl[iy, ix] - 1)) * (1 + 0.075 * g1) * (1 - 0.26 * covas) * (1 + 0.05 * g3)
    tom = np.exp(r.normal(0, desvio, k + 1))
    quente = np.clip(r.normal(0.004, 0.016, k + 1), -0.012, 0.045)
    tinta = np.stack([1 + quente, np.ones(k + 1), 1 - 1.7 * quente], 1)
    fer = r.random(k + 1) < ferrugem
    tinta[fer] = np.array([1.10, 0.95, 0.76])
    t = np.ones((n, n, 3)) * (np.array(cor) ** 2.2) * (tom[cel] * gra)[..., None] * tinta[cel] * (1 + 0.3 * (gc[iy, ix] - 1))
    larga, media_ = fbm(n, semente + 8, metros, 2.2, 2), fbm(n, semente + 9, metros, 0.7, 3)
    t *= np.exp(manchas * larga + 0.06 * media_)[..., None]
    if escorr:
        e = ndi.gaussian_filter1d(grao_px(n, semente + 10, 0.05 * k_m), 0.9 * k_m, axis=0, mode="wrap")
        t *= (1 - escorr * np.clip(e / e.std() - 0.7, 0, 1.5) / 1.5)[..., None]
    t *= (0.80 + 0.20 * np.clip(s / 0.022, 0, 1))[..., None]    # aresta gasta e suja
    lp = r.normal(0, 1, k + 1)[cel]
    for j, (fr, c, f, tam) in enumerate(((preto, (0.27, 0.26, 0.25), 0.60, 0.05), (amarelo, (0.66, 0.58, 0.33), 0.45, 0.06),
                                         (branco, cor_branco, 0.80, tam_branco))):
        if fr:
            t = por(t, c, crosta(n, metros, semente + 20 + 5 * j, fr, tam, 1.8, lp if j == 2 else None) * f, 0.6 + 0.4 * gra)
    jc = np.array(junta_cor) ** 2.2 * (1 + 0.35 * np.clip(g3, -1.5, 2))[..., None]
    t = t * pedra[..., None] + jc * (1 - pedra[..., None])
    alt = pedra * (0.72 * perfil + almofada * np.clip(s / 0.15, 0, 1) ** 0.6) + 0.045 * g1 - 0.13 * covas + 0.05 * g3 + 0.12 * gr[iy, ix]
    alt += pedra * 0.10 * r.normal(0, 1, k + 1)[cel]           # umas pedras um pouco mais salientes do que outras
    return media(t, cor), ndi.gaussian_filter(alt, 0.7, mode="wrap")


# ---------------------------------------------------------------- alvenaria miúda (baluartes)

def _pedras_da_foto(tid, px_m, metros_foto):
    """Recorta as pedras inteiras da foto: lista de (máscara, cor linear relativa, relevo), com px_m píxeis por metro."""
    USADAS.add(tid)
    lado = int(round(metros_foto * px_m))
    f = np.asarray(Image.open(PASTA / f"{tid}_cor.jpg").convert("RGB").resize((lado, lado), Image.LANCZOS), float)[::-1] / 255
    z = np.asarray(Image.open(PASTA / f"{tid}_relevo.png").convert("L").resize((lado, lado), Image.LANCZOS), float)[::-1] / 255
    f, z = np.tile(f, (2, 2, 1)), np.tile(z, (2, 2))
    loc = z - ndi.gaussian_filter(z, lado / 18, mode="wrap")
    if tid == "castle_wall_varriation":                        # argamassa branca
        sat = (f.max(2) - f.min(2)) / np.maximum(f.max(2), 1e-3)
        m = ~((ndi.gaussian_filter(f.mean(2), 0.8) > 0.50) & (sat < 0.30)) & (loc > np.quantile(loc, 0.06))
        cal = ndi.gaussian_filter(f.mean(2), 0.8) * (sat < 0.24) > 0.56
    else:
        m, cal = loc > np.quantile(loc, 0.27), np.zeros(z.shape, bool)
    m = ndi.binary_opening(m)
    d = ndi.distance_transform_edt(m)
    sem, q = ndi.label(d > 0.030 * px_m)                       # miolos separados; o resto da pedra vai para o miolo mais perto
    dist, (i, j) = ndi.distance_transform_edt(sem == 0, return_indices=True)
    lab = np.where(m & (dist < 0.06 * px_m), sem[i, j], 0)
    out = []
    fl = f ** 2.2
    for nn, sl in enumerate(ndi.find_objects(lab), 1):
        if sl is None or sl[0].start == 0 or sl[1].start == 0 or sl[0].stop == 2 * lado or sl[1].stop == 2 * lado:
            continue
        if sl[0].start >= lado or sl[1].start >= lado:
            continue
        sl = tuple(slice(s.start - 1, s.stop + 1) for s in sl)
        mk = ndi.gaussian_filter(ndi.binary_fill_holes(ndi.binary_opening(lab[sl] == nn, iterations=2)).astype(float), 0.012 * px_m) > 0.5
        a = mk.sum() / px_m ** 2
        if a < 0.004 or mk.mean() < 0.55 or cal[sl][mk].mean() > 0.02:   # lascas, formas partidas, argamassa apanhada
            continue
        c = fl[sl]
        c = c / c[mk].mean()
        zz = (z[sl] - z[sl][mk].mean()) / max(z.std(), 1e-6)
        out.append((mk, c, zz, (sl[0].start, sl[1].start)))
    return out, lado


def alvenaria(n, metros, cor, semente, fotos=(("castle_wall_varriation", 2.3), ("rustic_stone_wall", 1.52)), branco=0.18, preto=0.12,
              amarelo=0.015, musgo=0.10, contraste=1.25, vazio=(0.17, 0.16, 0.14)):
    """Alvenaria irregular dos baluartes (fotos 082 e 079) com pedras fotografadas: recortam-se uma a uma das fotos e
    assentam-se sem se sobrepor, primeiro na posição que tinham na foto (células de c. 1,9 m com deslocamento ao acaso), depois
    pedras miúdas nas folgas, como cunhas. Entre elas fica o vazio escuro. Cada pedra tem o seu tom e o seu líquen."""
    r = np.random.default_rng(semente)
    k_m = n / metros
    pol = [_pedras_da_foto(t, k_m, m) for t, m in fotos]
    ocup = np.zeros((n, n), int)
    T, Z = np.ones((n, n, 3)), np.zeros((n, n))
    k = 0

    def assentar(p, y, x, max_sob):
        nonlocal k
        mk, c, z, _ = p
        ij = np.ix_(np.arange(y, y + mk.shape[0]) % n, np.arange(x, x + mk.shape[1]) % n)
        viz = ocup[ij]
        livre = mk & (viz == 0)
        if livre.sum() < (1 - max_sob) * mk.sum():
            return
        if max_sob > 0.05:                                     # folga de c. 1 cm à pedra do lado
            livre = ndi.binary_opening(livre & ~ndi.binary_dilation(viz > 0, iterations=max(1, int(0.006 * k_m))), iterations=2)
            if livre.sum() < 0.003 * k_m ** 2:
                return
        k += 1
        o, tt, zz = ocup[ij], T[ij], Z[ij]
        o[livre], tt[livre], zz[livre] = k, c[livre], z[livre]
        ocup[ij], T[ij], Z[ij] = o, tt, zz
    cels = int(round(metros / 1.9))
    cp = n / cels
    for a in range(cels):
        for b in range(cels):
            ped, lado = pol[0]
            oy, ox = r.integers(lado, size=2)
            for p in ped:
                h, w = p[0].shape
                y, x = (p[3][0] - oy) % lado, (p[3][1] - ox) % lado
                if y + h / 2 < cp and x + w / 2 < cp:
                    assentar(p, int(a * cp) + y, int(b * cp) + x, 0.12)
    grandes = [p for ped, _ in pol for p in ped]
    area = np.array([p[0].sum() for p in grandes])
    for volta in range(9):                                     # folgas: a pedra maior que lá caiba
        d = edt(ocup == 0, int(0.4 * k_m))
        pic = (d == ndi.maximum_filter(d, size=int(0.10 * k_m), mode="wrap")) & (d > 0.018 * k_m)
        pts = np.argwhere(pic)
        if not len(pts):
            break
        r.shuffle(pts)
        for y, x in pts[np.argsort(-d[tuple(pts.T)], kind="stable")]:
            alvo = 3.14 * (d[y, x] * r.uniform(1.2, 2.3)) ** 2 * 1.3
            p = grandes[int(r.choice(np.argsort(np.abs(np.log(area / alvo)))[:14]))]
            e = float(np.clip(np.sqrt(alvo / p[0].sum()), 0.35, 1.3))
            h, w = max(5, int(p[0].shape[0] * e)), max(5, int(p[0].shape[1] * e))
            f = lambda a, o=1: ndi.zoom(a, (h / a.shape[0], w / a.shape[1]) + (1,) * (a.ndim - 2), order=o, mode="nearest", grid_mode=True)  # noqa: E731
            q = (f(p[0].astype(float)) > 0.5, f(p[1]), f(p[2]), None)
            assentar(q, int(y - h / 2), int(x - w / 2), 0.55)
    cel = ocup
    dentro = cel > 0
    for ax in (0, 1):
        dentro &= (cel == np.roll(cel, 1, ax)) & (cel == np.roll(cel, -1, ax))
    s = edt(dentro, int(0.4 * k_m)) / k_m
    pedra = np.clip(s / 0.007, 0, 1)
    perfil = np.clip(s / 0.055, 0, 1) ** 0.55
    lum = np.clip(T @ LUM, 0.25, 2.2)
    croma = 1 + (T / np.maximum(T @ LUM, 1e-3)[..., None] - 1) * 0.16      # granito: quase sem a cor das pedras da foto
    tom = np.exp(r.normal(0, 0.17, k + 1))
    g1, g2 = grao_px(n, semente + 5, 0.8), fbm(n, semente + 6, metros, 0.08, 3)
    gra = lum ** contraste * (1 + 0.07 * g1) * (1 + 0.07 * g2)
    base = np.array(cor) ** 2.2
    t = base * (tom[cel] * gra)[..., None] * croma * np.exp(0.10 * fbm(n, semente + 7, metros, 1.8, 2))[..., None]
    lp = r.normal(0, 1, k + 1)[cel]
    for j, (fr, c, f, tam) in enumerate(((branco, (0.80, 0.80, 0.77), 0.80, 0.11), (preto, (0.20, 0.19, 0.18), 0.72, 0.05),
                                         (amarelo, (0.62, 0.55, 0.27), 0.55, 0.05))):
        t = por(t, c, crosta(n, metros, semente + 30 + 5 * j, fr, tam, 1.4, lp if j == 0 else None) * f, 0.55 + 0.45 * np.clip(gra, 0, 1.8))
    t *= (0.42 + 0.58 * np.clip(s / 0.045, 0, 1) ** 0.7)[..., None]        # a sombra entra pela junta
    vz = np.array(vazio) ** 2.2 * (1 + 0.3 * np.clip(g2, -1.5, 2))[..., None]
    if musgo:
        mg = np.clip((fbm(n, semente + 50, metros, 0.9, 4) - np.quantile(fbm(n, semente + 50, metros, 0.9, 4), 1 - musgo)) / 0.3, 0, 1)
        vz = por(vz, (0.36, 0.36, 0.21), mg * 0.8, 1 + 0.2 * g1)
        t = por(t, (0.40, 0.40, 0.24), mg * np.clip(1 - s / 0.04, 0, 1) * 0.6, 1 + 0.2 * g1)
    t = t * pedra[..., None] + vz * (1 - pedra[..., None])
    alt = pedra * (0.35 + 0.8 * perfil + 0.10 * np.clip(Z, -2, 2) + 0.13 * r.normal(0, 1, k + 1)[cel]) + 0.04 * g1 + 0.05 * g2
    return media(t, cor), ndi.gaussian_filter(alt, 0.7, mode="wrap")


# ---------------------------------------------------------------- lajes dos topos

def lajes(n, metros, cor, semente, tam=0.66, folga=0.018, branco=0.26, preto=0.12, erva=0.09, cor_erva=(0.41, 0.40, 0.26), cor_terra=(0.47, 0.44, 0.37)):
    """Topo dos muros (fotos 084 e 096): lajes toscas de granito de 0,5–0,9 m, de contorno irregular e bordo boleado, com
    muito líquen branco e crosta negra; terra nas juntas e pouca erva."""
    r = np.random.default_rng(semente)
    k_m = n / metros
    q = int(round(metros / tam))
    gy, gx = np.mgrid[0:q, 0:q]
    P = (np.stack([gy + 0.5 + r.uniform(-0.45, 0.45, (q, q)), gx + 0.5 + r.uniform(-0.45, 0.45, (q, q)) + 0.5 * (gy % 2)], -1).reshape(-1, 2) * metros / q) % metros
    P = P[r.random(len(P)) > 0.16]                             # umas quantas lajes bem maiores
    yy, xx = np.mgrid[0:n, 0:n] / k_m
    wy = 0.035 * fbm(n, semente + 1, metros, 0.35, 3)
    wx = 0.035 * fbm(n, semente + 2, metros, 0.35, 3)
    esc = r.uniform(0.7, 1.3, (len(P), 2))
    melhor = np.full((n, n), 9e9)
    cel = np.zeros((n, n), int)
    peso = r.uniform(0, 0.05, len(P))
    for i, (py, px) in enumerate(P):
        dy = (yy + wy - py + metros / 2) % metros - metros / 2
        dx = (xx + wx - px + metros / 2) % metros - metros / 2
        d = (np.abs(dy) * esc[i, 0]) ** 2.6 + (np.abs(dx) * esc[i, 1]) ** 2.6 - peso[i]
        m = d < melhor
        melhor[m], cel[m] = d[m], i
    dentro = np.ones((n, n), bool)
    for ax in (0, 1):
        dentro &= (cel == np.roll(cel, 1, ax)) & (cel == np.roll(cel, -1, ax))
    orla = int(0.8 * k_m)
    d1 = edt(dentro, orla) / k_m
    s = bordo_gasto(cel, d1, r.uniform(0.05, 0.13, len(P)), orla, k_m) - folga * (1 + 0.9 * fbm(n, semente + 3, metros, 0.6, 3)).clip(0.15, 3.5)
    pedra = np.clip(s / 0.012 + 0.5, 0, 1)
    g1, g2, g3 = grao_px(n, semente + 4, 0.7), fbm(n, semente + 5, metros, 0.06, 3), fbm(n, semente + 6, metros, 0.30, 4)
    gra = (1 + 0.08 * g1) * (1 + 0.09 * g2) * (1 + 0.07 * g3)
    t = np.ones((n, n, 3)) * np.array(cor) ** 2.2 * (gra * np.exp(r.normal(0, 0.12, len(P)))[cel])[..., None]
    lp = r.normal(0, 1, len(P))[cel]
    t = por(t, (0.24, 0.23, 0.21), crosta(n, metros, semente + 20, preto, 0.07, 1.2) * 0.65, gra)
    t = por(t, (0.86, 0.86, 0.83), crosta(n, metros, semente + 25, branco, 0.12, 1.2, lp) * 0.75, gra)
    t *= (0.76 + 0.24 * np.clip(s / 0.05, 0, 1))[..., None]
    chao = np.ones((n, n, 3)) * np.array(cor_terra) ** 2.2 * (0.75 + 0.2 * g2 + 0.12 * g1).clip(0.3, 1.6)[..., None]
    m = fbm(n, semente + 40, metros, 0.5, 4) - 5.0 * np.clip(s, -0.05, 0.12)       # a erva nasce nas juntas e sobe às lajes
    ev = np.clip((m - np.quantile(m, 1 - erva)) / 0.25, 0, 1)
    t = t * pedra[..., None] + chao * (1 - pedra[..., None])
    t = por(t, cor_erva, ev * 0.9, (0.85 + 0.28 * g1 + 0.25 * g2).clip(0.3, 1.8))
    alt = pedra * (0.3 + 1.1 * np.clip(s / 0.11, 0, 1) ** 0.6 + 0.14 * r.normal(0, 1, len(P))[cel]) * (1 - 0.4 * ev) + 0.10 * g2 + 0.12 * g3 + 0.05 * g1 + 0.2 * ev * g1
    return media(t, cor), ndi.gaussian_filter(alt, 0.7, mode="wrap")


# ---------------------------------------------------------------- penedos e granito

def penedo(n, metros, cor, semente, branco=0.13, laranja=0.045, preto=0.10, musgo=0.05):
    """Granito dos penedos (fotos 073 e 205): grão grosso, manchas de meteorização, duas famílias de diaclases escuras com musgo,
    crosta branca-cinza com o desenho da foto lichen_rock e manchas de líquen laranja."""
    r = np.random.default_rng(semente)
    k_m = n / metros
    g1, g2 = grao_px(n, semente, 0.7), fbm(n, semente + 1, metros, 0.05, 3)
    m1, m2 = fbm(n, semente + 2, metros, 1.4, 4), fbm(n, semente + 3, metros, 0.35, 4)
    cr = r.random((n, n))
    gra = (1 + 0.09 * g1) * (1 + 0.09 * g2) * np.where(cr > 0.95, 1.22, np.where(cr < 0.06, 0.66, 1))
    t = np.ones((n, n, 3)) * np.array(cor) ** 2.2 * (gra * np.exp(0.12 * m1 + 0.10 * m2))[..., None]
    yy, xx = np.mgrid[0:n, 0:n] / n
    fen = np.zeros((n, n))
    for a, b, rep in ((1, 3, 2), (3, -1, 1), (2, 2, 1)):       # planos de diaclase quase direitos, a c. 0,7–1,2 m
        for j in range(rep):
            w = 0.10 * fbm(n, semente + 50 + a * 7 + j, metros, 2.2, 3) + 0.018 * fbm(n, semente + 60 + a * 7 + j, metros, 0.25, 3)
            q = np.abs((a * xx + b * yy + w + r.random()) % 1 - 0.5) * metros / np.hypot(a, b)       # m até ao plano
            larg = 0.016 * np.clip(1 + 0.6 * fbm(n, semente + 70 + a * 7 + j, metros, 0.6, 2), 0, 2.4)
            viva = np.clip((fbm(n, semente + 80 + a * 7 + j, metros, 1.8, 2) + 0.5) / 0.3, 0, 1)
            fen = np.maximum(fen, np.clip(1.4 - q / np.maximum(larg, 1e-4), 0, 1) * viva)
    USADAS.add("lichen_rock")
    rep = int(round(metros / FONTES["lichen_rock"]["metros"][0]))
    f = Image.open(PASTA / "lichen_rock_cor.jpg").convert("RGB").resize((n // rep, n // rep), Image.LANCZOS)
    f = np.tile((np.asarray(f, float)[::-1] / 255) @ LUM, (rep, rep))
    f = (f - ndi.gaussian_filter(f, n / rep / 8, mode="wrap")) / f.std()
    m = 0.8 * f + 1.0 * fbm(n, semente + 30, metros, 0.22, 4) + 0.8 * fbm(n, semente + 31, metros, 1.1, 2)
    br = np.clip((m - np.quantile(m, 1 - branco)) / 0.5 + 0.4, 0, 1)
    t = por(t, (0.22, 0.21, 0.20), crosta(n, metros, semente + 35, preto, 0.09, 1.2) * 0.60, gra)
    t = por(t, (0.82, 0.82, 0.78), br * 0.72, 0.4 + 0.6 * gra)
    t = por(t, (0.66, 0.45, 0.21), crosta(n, metros, semente + 40, laranja, 0.20, 1.6, rend=0.9) * 0.62, 0.4 + 0.6 * gra)
    larga = np.clip(ndi.gaussian_filter(fen, 0.035 * k_m, mode="wrap") * 2.2, 0, 1)
    mg = np.clip((fbm(n, semente + 45, metros, 0.5, 4) + 3.0 * larga - 2.0) / 0.5, 0, 1)
    t = t * (1 - 0.72 * fen)[..., None]
    t = por(t, (0.33, 0.35, 0.18), mg * 0.75 * np.clip(musgo / 0.05, 0, 1), 1 + 0.25 * g1)
    alt = 0.10 * g1 + 0.20 * g2 + 0.45 * m2 + 0.5 * m1 - 1.6 * fen - 0.5 * larga + 0.12 * br
    return media(t, cor), ndi.gaussian_filter(alt, 0.6, mode="wrap")


def granito(n, metros, cor, semente, grao=0.12, branco=0.05, preto=0.06, laranja=0.045, tam=0.06):
    """Granito aparelhado de grão grosso (espigueiros, fotos 138 e 149; cunhais): feldspato claro e rosado, quartzo cinzento e
    mica preta em cristais de 4–10 mm, manchas largas e líquen branco, negro e amarelo-alaranjado."""
    r = np.random.default_rng(semente)
    k_m = n / metros
    a, b = grao_px(n, semente, max(0.6, 0.0032 * k_m)), grao_px(n, semente + 1, max(0.6, 0.0026 * k_m))
    m1, m2 = fbm(n, semente + 2, metros, 0.9, 3), fbm(n, semente + 3, metros, 0.16, 3)
    t = np.ones((n, n, 3)) * np.array(cor) ** 2.2 * ((1 + grao * a) * np.exp(0.08 * m1 + 0.05 * m2))[..., None]
    t = por(t, (0.80, 0.68, 0.60), np.clip((a - 1.0) / 0.5, 0, 1) * 0.45)
    t = por(t, (0.20, 0.19, 0.19), np.clip((b - 1.35) / 0.4, 0, 1) * 4.0 * grao)
    fer = np.clip((fbm(n, semente + 4, metros, 0.5, 3) - 1.2) / 0.8, 0, 1)
    t *= 1 - fer[..., None] * np.array([0.0, 0.10, 0.22])
    gra = 1 + grao * a
    t = por(t, (0.24, 0.23, 0.22), crosta(n, metros, semente + 10, preto, tam, 0.8) * 0.55, gra)
    t = por(t, (0.84, 0.84, 0.80), crosta(n, metros, semente + 15, branco, tam, 0.8) * 0.60, gra)
    t = por(t, (0.72, 0.53, 0.27), crosta(n, metros, semente + 20, laranja, tam, 0.8, rend=0.9) * 0.45, gra)
    covas = np.clip((-a - 1.0) / 0.6, 0, 1)
    alt = 0.16 * a - 0.35 * covas + 0.5 * m2 + 0.08 * r.normal(0, 1, (n, n))
    return media(t, cor), ndi.gaussian_filter(alt, 0.6, mode="wrap")
