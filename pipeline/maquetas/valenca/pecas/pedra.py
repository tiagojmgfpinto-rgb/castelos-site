"""Pedra das muralhas de Valença (G18, L06): alvenaria irregular de uma fotografia cosida, sem quadrícula.

As fotografias (porta_coroada.png, porta-meio-sul.jpg, drones) mostram blocos de 30-60 x 20-35 cm toscamente aparelhados, em
fiadas irregulares, com juntas finas de terra, erva em algumas e líquen branco em pintas. A imagem cobre 9 x 4,5 m e não tem manchas maiores do que uma pedra: a variação larga (pano a pano, escorrências, topos claros) vai na cor por
vértice (`tons_pano`), que nunca se repete.
"""
import math

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from kit import fotos

LUM = np.array([0.2126, 0.7152, 0.0722])
lin = lambda c: np.asarray(c, float) ** 2.2  # noqa: E731
hexa = lambda c: tuple(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))  # noqa: E731
srgb = lambda t: np.clip(t, 0, 1) ** (1 / 2.2)  # noqa: E731


def ruido_p(ny, nx, cy, cx, semente, oit=3):
    """Ruído periódico 0-1 (média 0,5) numa imagem ny x nx, com cy x cx células."""
    out, amp, tot = np.zeros((ny, nx)), 1.0, 0.0
    for o in range(oit):
        g = np.random.default_rng(semente + 17 * o).random((cy * 2 ** o, cx * 2 ** o))
        y = (np.arange(ny) + 0.5) / ny * g.shape[0] - 0.5
        x = (np.arange(nx) + 0.5) / nx * g.shape[1] - 0.5
        out += amp * ndi.map_coordinates(g, np.meshgrid(y, x, indexing="ij"), order=3, mode="grid-wrap")
        tot += amp
        amp *= 0.5
    return out / tot


def _granito(mp):
    fotos.USADAS.add("rock_01")
    lado = int(round(1.5 * mp))
    c = lin(np.asarray(Image.open(fotos.PASTA / "rock_01_cor.jpg").convert("RGB").resize((lado, lado), Image.LANCZOS), float) / 255)
    r = np.asarray(Image.open(fotos.PASTA / "rock_01_relevo.png").convert("L").resize((lado, lado), Image.LANCZOS), float) / 255
    L = c @ LUM
    return L / ndi.gaussian_filter(L, lado / 9, mode="wrap"), r - ndi.gaussian_filter(r, lado / 9, mode="wrap")


def pintas(ny, nx, mp, num_m2, raio, semente, zonas=None):
    """Máscara 0-1 de pintas de líquen de contorno irregular (raio em metros: mínimo e máximo)."""
    r = np.random.default_rng(semente)
    M = np.zeros((ny, nx))
    n = int(num_m2 * ny * nx / mp ** 2)
    k = int(math.ceil(raio[1] * mp * 1.7)) + 1
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
    an, d = np.arctan2(yy, xx), np.hypot(yy, xx)
    for _ in range(n):
        y, x = int(r.integers(ny)), int(r.integers(nx))
        if zonas is not None and r.random() > zonas[y, x]:
            continue
        q = (raio[0] + (raio[1] - raio[0]) * r.random() ** 2.2) * mp
        a, f = r.uniform(0.06, 0.2, 3), r.uniform(0, 6.28, 3)
        borda = q * (1 + a[0] * np.sin(2 * an + f[0]) + a[1] * np.sin(3 * an + f[1]) + a[2] * np.sin(5 * an + f[2]))
        m = np.clip((borda - d) / 1.2 + 0.5, 0, 1) * r.uniform(0.55, 1.0)
        s = np.ix_((np.arange(-k, k + 1) + y) % ny, (np.arange(-k, k + 1) + x) % nx)
        M[s] = np.maximum(M[s], m)
    return M


def colcha(tid, nx, ny, mp, metros, lado=0.95, borda=0.24, semente=5, cand=600):
    """Colcha de Efros e Freeman: recortes de uma fotografia de `metros` de lado cosidos pelo caminho de menor diferença, que
    segue as juntas, num toro ny x nx. Devolve (cor linear, relevo 0-1)."""
    fotos.USADAS.add(tid)
    r = np.random.default_rng(semente)
    n = int(round(metros * mp))
    c = np.asarray(Image.open(fotos.PASTA / f"{tid}_cor.jpg").convert("RGB").resize((n, n), Image.LANCZOS), np.float32) / 255
    h = np.asarray(Image.open(fotos.PASTA / f"{tid}_relevo.png").convert("L").resize((n, n), Image.LANCZOS), np.float32)
    A = np.dstack([c ** 2.2, (h - h.min()) / np.ptp(h)])
    w, q = int(borda * mp), int(lado * mp)
    gx, gy = int(round(nx / (q - w))), int(round(ny / (q - w)))
    qx, qy = int(math.ceil(nx / gx)) + w, int(math.ceil(ny / gy)) + w
    O, M = np.zeros((ny, nx, 4), np.float32), np.zeros((ny, nx), bool)
    pes = np.array([1.5, 1.5, 1.5, 0.35], np.float32)
    I, J = np.mgrid[0:qy, 0:qx]

    def corte(e):
        D = e.copy()
        for i in range(1, len(D)):
            a = np.pad(D[i - 1], 1, constant_values=1e9)
            D[i] += np.minimum(np.minimum(a[:-2], a[1:-1]), a[2:])
        k = np.empty(len(D), int)
        k[-1] = D[-1].argmin()
        for i in range(len(D) - 2, -1, -1):
            lo = max(k[i + 1] - 1, 0)
            k[i] = lo + D[i, lo:k[i + 1] + 2].argmin()
        return k
    for y in (np.arange(gy) * ny / gy).round().astype(int):
        for x in (np.arange(gx) * nx / gx).round().astype(int):
            iy, ix = np.ix_((np.arange(qy) + y) % ny, (np.arange(qx) + x) % nx)
            V, m = O[iy, ix], M[iy, ix]
            pts = np.argwhere(m)
            ab = r.integers(0, n, (cand, 2))
            if len(pts):
                pts = pts[r.integers(len(pts), size=900)]
                alvo = V[pts[:, 0], pts[:, 1]]
                ab = ab[np.argmin([(((A[(a + pts[:, 0]) % n, (b + pts[:, 1]) % n] - alvo) * pes) ** 2).sum() for a, b in ab])]
            else:
                ab = ab[0]
            N = A[np.ix_((np.arange(qy) + ab[0]) % n, (np.arange(qx) + ab[1]) % n)]
            E = (((N - V) * pes) ** 2).sum(-1) * m
            K = np.ones((qy, qx), bool)
            if m[qy // 2, :w // 2].all():
                K &= J >= corte(E[:, :w])[:, None]
            if m[qy // 2, -w // 2:].all():
                K &= J < qx - corte(E[:, ::-1][:, :w])[:, None]
            if m[:w // 2, qx // 2].all():
                K &= I >= corte(E[:w].T)[None]
            if m[-w // 2:, qx // 2].all():
                K &= I < qy - corte(E[::-1][:w].T)[None]
            K |= ~m
            V[K] = N[K]
            O[iy, ix], M[iy, ix] = V, True
    return O[..., :3].astype(float), O[..., 3].astype(float)


def tufos(j, mp, alvo, semente):
    """Tufos de erva e musgo pousados nas juntas, até taparem `alvo` delas (L06: 5 a 10 %): cada um tem 4 a 14 cm, o bordo desfeito em
    fios, e nenhum chega às juntas direitas onde as bandas trocam de sítio."""
    r = np.random.default_rng(semente)
    ny, nx = j.shape
    M, js = np.zeros((ny, nx)), j > 0.5
    P = np.argwhere(js)
    z = P[:, 0] / mp % BANDA
    P = P[(z > 0.12) & (z < BANDA - 0.12)]
    lugar = ruido_p(ny, nx, 5, 9, semente + 1, 2)
    P = P[r.random(len(P)) < np.clip((lugar[P[:, 0], P[:, 1]] - 0.40) * 4, 0.05, 1)]
    fio = ruido_p(ny, nx, int(ny / mp * 22), int(nx / mp * 60), semente + 2, 2)
    k = int(0.11 * mp)
    yy, xx = np.mgrid[-k:k + 1, -k:k + 1] / mp
    for _ in range(4000):
        if (M[js] > 0.4).mean() >= alvo:
            break
        for y, x in P[r.integers(len(P), size=6)]:
            a, b = r.uniform(0.020, 0.070), r.uniform(0.014, 0.034)
            s = np.ix_((np.arange(-k, k + 1) + y) % ny, (np.arange(-k, k + 1) + x) % nx)
            d = np.hypot(xx / a, (yy - 0.25 * b) / b) + (fio[s] - 0.5) * 1.5
            M[s] = np.maximum(M[s], np.clip((1 - d) / 0.25, 0, 1) * r.uniform(0.6, 1.0))
    return M


JUNTAS = (75, 157, 200, 267, 328, 400)        # juntas de assentamento da rustic_stone_wall (em 450 px), lidas na fotografia


def _fiadas_foto(tid, metros, mp):
    """As fiadas da fotografia, uma a uma: segue-se cada junta de assentamento (caminho mais fundo do relevo) e endireita-se.
    Devolve [(altura em metros, tira (h, n, 4))], com a cor linear e o relevo, contínuas na horizontal."""
    fotos.USADAS.add(tid)
    n = int(round(metros * mp))
    c = np.asarray(Image.open(fotos.PASTA / f"{tid}_cor.jpg").convert("RGB").resize((n, n), Image.LANCZOS), np.float32) / 255
    h = np.asarray(Image.open(fotos.PASTA / f"{tid}_relevo.png").convert("L").resize((n, n), Image.LANCZOS), np.float32)
    A = np.dstack([c ** 2.2, (h - h.min()) / np.ptp(h)])
    f = ndi.gaussian_filter(A[..., 3], 1.5, mode="wrap")
    f = f - ndi.gaussian_filter(f, 0.12 * mp, mode="wrap")
    larg, C = int(0.045 * mp), []
    for y in JUNTAS:
        y0 = int(y / 450 * n)
        D = np.tile(f[(np.arange(-larg, larg + 1) + y0) % n], (1, 2)).T.copy()               # (2n, 2 larg + 1)
        E = D.copy()
        for i in range(1, len(D)):
            a = np.pad(D[i - 1], 1, constant_values=1e9)
            D[i] += np.minimum(np.minimum(a[:-2], a[1:-1]) + [0.01] * E.shape[1], np.minimum(a[1:-1], a[2:] + 0.01))
        k = np.empty(len(D), int)
        k[-1] = D[-1].argmin()
        for i in range(len(D) - 2, -1, -1):
            lo = max(k[i + 1] - 1, 0)
            k[i] = lo + D[i, lo:k[i + 1] + 2].argmin()
        C.append(y0 - larg + ndi.uniform_filter1d(k[n // 2:n // 2 + n][(np.arange(n) - n // 2) % n].astype(float), 5, mode="wrap"))
    out = []
    for a, b in zip(C, C[1:]):
        nh = int(round((b - a).mean()))
        t = (np.arange(nh) + 0.5) / nh
        yy = a + t[:, None] * (b - a)
        xx = np.broadcast_to(np.arange(n, dtype=float), yy.shape)
        out.append((nh / mp, np.dstack([ndi.map_coordinates(A[..., q], [yy, xx], order=1, mode="grid-wrap") for q in range(4)])))
    return out


def fiadas(tid, nx, ny, mp, metros, meia, semente=5):
    """Pano de fiadas direitas: cada fiada junta troços de 0,8 a 1,7 m das fiadas da fotografia (direitas ou espelhadas), cosidos pelo
    caminho de menor diferença, num toro ny x nx. Há sempre uma junta a direito em cada múltiplo de `meia` metros: aí o pano pode
    trocar de sítio na imagem sem se ver (escarpas.varrer). Devolve (cor linear, relevo)."""
    r = np.random.default_rng(semente)
    F = _fiadas_foto(tid, metros, mp)
    F = F + [(h, t[:, ::-1]) for h, t in F]
    O = np.zeros((ny, nx, 4), np.float32)
    nm = int(round(meia * mp))
    w = int(0.16 * mp)
    pes = np.array([1.5, 1.5, 1.5, 0.35], np.float32)

    def corte(E):
        D = E.copy()
        for i in range(1, len(D)):
            a = np.pad(D[i - 1], 1, constant_values=1e9)
            D[i] += np.minimum(np.minimum(a[:-2], a[1:-1]), a[2:])
        k = np.empty(len(D), int)
        k[-1] = D[-1].argmin()
        for i in range(len(D) - 2, -1, -1):
            lo = max(k[i + 1] - 1, 0)
            k[i] = lo + D[i, lo:k[i + 1] + 2].argmin()
        return k
    for m in range(ny // nm):
        hs = r.choice([h for h, _ in F], 40) * r.uniform(0.9, 1.1, 40)
        k = int(np.abs(np.cumsum(hs) - meia).argmin()) + 1
        ys = np.concatenate([[0], np.cumsum(hs[:k] * meia / hs[:k].sum())]) + m * meia
        ys = (ys * mp).round().astype(int)
        for y0, y1 in zip(ys, ys[1:]):
            h = (y1 - y0) / mp
            T = [ndi.zoom(t, (((y1 - y0) + 0.01) / t.shape[0], 1, 1), order=1) for ht, t in F if 0.78 < h / ht < 1.28]
            n = T[0].shape[1]
            L = np.zeros((y1 - y0, nx + w, 4), np.float32)
            x, ult = 0, None
            while x < nx:
                q = int(r.uniform(0.8, 1.7) * mp)
                if nx - x - q < 0.7 * mp:
                    q = nx - x
                fim = x + q >= nx
                melhor = None
                for _ in range(1 if ult is None else 260):
                    i, o = int(r.integers(len(T))), int(r.integers(n))
                    N = T[i][:, (np.arange(q + w) + o) % n]
                    e = 0.0
                    if ult is not None:
                        e = float((((N[::3, :w:2] - L[::3, x:x + w:2]) * pes) ** 2).sum())
                        if fim:
                            e += float((((N[::3, -w::2] - L[::3, :w:2]) * pes) ** 2).sum())
                    if melhor is None or e < melhor[0]:
                        melhor = (e, N)
                N = melhor[1].copy()
                J = np.arange(w)
                if ult is not None:
                    K = J >= corte((((N[:, :w] - L[:, x:x + w]) * pes) ** 2).sum(-1))[:, None]
                    N[:, :w] = np.where(K[..., None], N[:, :w], L[:, x:x + w])
                L[:, x:x + q + w] = N
                if fim:
                    K = J >= corte((((N[:, -w:] - L[:, :w]) * pes) ** 2).sum(-1))[:, None]
                    L[:, :w] = np.where(K[..., None], L[:, :w], N[:, -w:])
                x, ult = x + q, True
            O[y0:y1] = L[:, :nx]
    return O[..., :3].astype(float), O[..., 3].astype(float)


BANDA = 2.25           # metros entre juntas a direito na imagem da alvenaria


def alvenaria(nx=2048, ny=1024, mx=9.0, my=4.5, metros=1.9, croma=0.22, contraste=1.05, erva=0.075, liquen=8.0, semente=71):
    """Alvenaria das escarpas a partir da fotografia rustic_stone_wall da Poly Haven (CC0): blocos toscamente aparelhados de
    30-60 x 20-35 cm em fiadas direitas de altura irregular, juntas finas de terra, pouco relevo; a cor puxada ao granito queimado
    das fotos. Devolve (cor sRGB, relevo) de média neutra."""
    mp = nx / mx
    C, h = fiadas("rustic_stone_wall", nx, ny, mp, metros, BANDA, semente)
    # as fiadas intermédias não são régua: até 1,5 cm, em ondas de 2 m; nas juntas dos múltiplos de BANDA nada mexe
    iy, ix = np.mgrid[0:ny, 0:nx].astype(float)
    pr = np.sin(np.pi * (iy + 0.5) / mp / BANDA) ** 2
    onde = [np.clip(iy + (ruido_p(ny, nx, 3, 5, semente + 21, 2) - 0.5) * 0.06 * mp * pr, 0, ny - 1), (ix + (ruido_p(ny, nx, 9, 14, semente + 22, 1) - 0.5) * 0.03 * mp) % nx]
    C = np.dstack([ndi.map_coordinates(C[..., k], onde, order=1, mode="grid-wrap") for k in range(3)])
    h = ndi.map_coordinates(h, onde, order=1, mode="grid-wrap")
    L = C @ LUM
    # as nódoas escuras e as lascas claras de cada pedra da fotografia reconheciam-se de umas para as outras: ficam a um terço
    nodoa = np.clip(ndi.gaussian_filter(L, 0.035 * mp, mode="wrap") / ndi.gaussian_filter(L, 0.16 * mp, mode="wrap"), 0.4, 2.0) ** 0.7
    C, L = C / nodoa[..., None], L / nodoa
    local = ndi.gaussian_filter(L, 0.30 * mp, mode="wrap")
    tom = np.clip(L / local, 0.3, 1.9) ** contraste * np.clip(local / L.mean(), 0.6, 1.5) ** 0.6
    q = C / np.maximum(L[..., None], 1e-4)
    q = q / q.reshape(-1, 3).mean(0)
    q = np.clip(q, 0.6, 1.6) ** croma
    T = tom[..., None] * q * lin(hexa("#79706a")) / lin(hexa("#79706a")).mean()
    # pedra a pedra o granito varia de cinzento a castanho, em manchas do tamanho de uma ou duas pedras
    v = ruido_p(ny, nx, int(my * 3), int(mx * 2), semente + 1, 2) - 0.5
    u = ruido_p(ny, nx, int(my * 3), int(mx * 2), semente + 2, 2) - 0.5
    T *= np.exp(0.8 * v)[..., None] * (1 + u[..., None] * np.array([0.26, 0.0, -0.16]))
    g = _granito(mp)[0]
    T *= np.clip(np.tile(g, (ny // g.shape[0] + 1, nx // g.shape[1] + 1))[:ny, :nx], 0.4, 1.7)[..., None] ** 0.55       # grão do granito
    hh = h - ndi.gaussian_filter(h, 0.22 * mp, mode="wrap")
    j = np.clip((np.quantile(hh, 0.115) - hh) / (0.6 * hh.std()), 0, 1)                  # juntas: o fundo do relevo da fotografia
    med = T.reshape(-1, 3).mean(0)
    arg = 0.60 + 1.40 * ruido_p(ny, nx, int(my * 3), int(mx * 3), semente + 5, 4)          # argamassa de terra, lavada aqui e ali
    sombra = np.clip(ndi.gaussian_filter(j, 1.6, mode="wrap") * 1.6 - j, 0, 1)                       # o fio de sombra à volta de cada pedra
    T *= (1 - 0.45 * sombra)[..., None]
    T = T * (1 - 0.72 * j[..., None]) + med * np.array([1.16, 1.02, 0.80]) * (arg * 0.72 * j)[..., None]
    mg = tufos(j, mp, erva, semente + 11)
    vd = med * np.array([0.92, 1.12, 0.40]) * (0.45 + 1.1 * ruido_p(ny, nx, int(my * 45), int(mx * 60), semente + 12, 1))[..., None]
    T = T * (1 - 0.85 * mg[..., None]) + vd * 0.85 * mg[..., None]
    zona = np.clip((ruido_p(ny, nx, int(my * 1.2), int(mx * 1.2), semente + 8, 3) - 0.46) * 5.0, 0.03, 1)
    m = pintas(ny, nx, mp, liquen * 2.4, (0.010, 0.060), semente + 9, zona) * (1 - 0.7 * j) * np.clip(0.4 + 0.8 * tom, 0, 1)
    T = T * (1 - 0.78 * m[..., None]) + med * np.array([2.5, 2.6, 2.75]) * 0.78 * m[..., None] * np.clip(tom, 0.7, 1.3)[..., None]
    T = T * T.mean((0, 1)) / ndi.gaussian_filter(T, (0.9 * mp, 0.9 * mp, 0), mode="wrap")
    return srgb(T / T.reshape(-1, 3).mean(0) * 0.36), ndi.gaussian_filter(h, 0.6, mode="wrap")


def pedra_solta(nx=2048, ny=1024, mx=12.0, my=6.0, fiada=0.275, comp=0.46, junta=(0.008, 0.026), paleta=None, desvio=0.17, erva=0.07, liquen=19.0, bossa=0.5, solta=True, semente=71):
    """Pedra solta arredondada dos muros do caminho fundo da Gaviarra (V10): células de Voronoi em fiadas desencontradas, cada
    uma com o seu pedaço do granito rock_01. (cor sRGB, relevo) de média neutra 0,5 linear; a cor média põe-se no material."""
    r = np.random.default_rng(semente)
    mp = nx / mx
    paleta = paleta or [("#7a7066", .36), ("#716d68", .24), ("#7d7064", .20), ("#8a8276", .10), ("#66594e", .10)]
    # sementes em fiadas desencontradas, com o tamanho a variar de pedra para pedra
    nf = int(round(my / fiada))
    P, y = [], 0.0
    hs = r.uniform(0.72, 1.32, nf)
    hs *= my / hs.sum()
    for h in hs:
        ws = []
        while sum(ws) < mx:
            ws.append(comp * r.uniform(0.62, 1.42) * (h / fiada) ** 0.4)
        ws = np.array(ws) * mx / sum(ws)
        x = r.uniform(0, mx)
        for w in ws:
            yc = y + h / 2 + r.normal(0, 0.13) * h
            if h > fiada and r.random() < 0.16:          # duas pedras miúdas uma por cima da outra
                P += [(x + w / 2 + r.normal(0, .03), yc - h * 0.26), (x + w / 2 + r.normal(0, .03), yc + h * 0.26)]
            else:
                P.append((x + w / 2 + r.normal(0, 0.06) * w, yc))
            x += w
        y += h
    P = np.array(P) % [mx, my]
    n = len(P)
    rep = np.vstack([P + [i * mx, j * my] for i in (-1, 0, 1) for j in (-1, 0, 1)])
    e = np.array([1.0, comp / fiada * 0.86])               # as células esticam-se ao comprido
    arv = cKDTree(rep * e)
    X, Y = np.meshgrid((np.arange(nx) + 0.5) / nx * mx, (np.arange(ny) + 0.5) / ny * my)
    w1, w2 = (ruido_p(ny, nx, int(my * 4), int(mx * 4), semente + k, 3) - 0.5 for k in (1, 2))
    q = np.stack([X + w1 * 0.13, Y + w2 * 0.10], -1) * e
    d, k = arv.query(q.reshape(-1, 2), k=2, p=4.5, workers=-1)
    A, B = rep[k[:, 0]] * e, rep[k[:, 1]] * e
    J = ((d[:, 1] - d[:, 0]) / np.maximum(np.linalg.norm((A - B), axis=1), 1e-6) * np.linalg.norm((A - B) / e, axis=1) / 2).reshape(ny, nx)
    k = (k[:, 0] % n).reshape(ny, nx)
    larg = junta[0] + (junta[1] - junta[0]) * ruido_p(ny, nx, int(my * 2), int(mx * 2), semente + 3, 2)
    b = np.clip((J - larg / 2) / 0.008, 0, 1)                # 0 na junta, 1 na pedra
    gasto = np.clip((J - larg / 2) / (0.09 if solta else 0.045), 0, 1) ** 0.5
    G, R0 = _granito(mp)
    lado = G.shape[0]
    oy, ox, tr = r.integers(0, lado, n), r.integers(0, lado, n), r.random(n) < 0.5
    iy, ix = np.mgrid[0:ny, 0:nx]
    iy, ix = np.where(tr[k], ix, iy), np.where(tr[k], iy, ix)
    g, rr = G[(iy + oy[k]) % lado, (ix + ox[k]) % lado], R0[(iy + oy[k]) % lado, (ix + ox[k]) % lado]
    pc, pp = np.array([lin(hexa(p[0])) for p in paleta]), np.array([p[1] for p in paleta])
    cor = pc[r.choice(len(pc), n, p=pp / pp.sum())] * np.exp(r.normal(0, desvio, n))[:, None]
    T = cor[k] * np.clip(g, 0.35, 1.9)[..., None] * (0.74 + 0.26 * gasto)[..., None]
    # cada pedra com um lado mais sujo
    inc = r.normal(0, 0.9, (n, 2))
    dx, dy = (X - P[k, 0] + mx / 2) % mx - mx / 2, (Y - P[k, 1] + my / 2) % my - my / 2
    T *= np.clip(1 + inc[k, 0] * dx * 0.6 + inc[k, 1] * dy * 0.6, 0.72, 1.28)[..., None]
    med = (pc * pp[:, None]).sum(0) / pp.sum()
    sujo = np.clip((ruido_p(ny, nx, int(my * 5), int(mx * 5), semente + 6, 4) - 0.56) / 0.1, 0, 1)[..., None] * 0.35
    T = T * (1 - sujo) + T @ LUM[:, None] * np.array([0.62, 0.64, 0.62]) * sujo
    if liquen:
        zona = np.clip((ruido_p(ny, nx, int(my * 1.2), int(mx * 1.2), semente + 8, 3) - 0.38) * 3.0, 0.05, 1)
        m = pintas(ny, nx, mp, liquen * 2.2, (0.009, 0.034), semente + 9, zona) * b
        T = T * (1 - 0.78 * m[..., None]) + lin(hexa("#c4c2b8")) * 0.78 * m[..., None] * (0.8 + 0.2 * g)[..., None]
    jc = med * np.array([1.12, 1.0, 0.82]) * (0.55 if solta else 0.36) * (0.8 + 0.4 * ruido_p(ny, nx, int(my * 6), int(mx * 6), semente + 10, 3))[..., None]
    musgo = np.clip((ruido_p(ny, nx, int(my * 1.5), int(mx * 1.5), semente + 11, 4) - (0.5 + 0.16 - erva)) / 0.05, 0, 1)
    larga = np.clip(1 - (J - larg / 2 - 0.022 * ruido_p(ny, nx, int(my * 9), int(mx * 9), semente + 13, 3)) / 0.008, 0, 1) * musgo
    T = T * b[..., None] + jc * (1 - b[..., None])
    vd = lin(hexa("#5a5c38")) * (0.55 + 0.7 * ruido_p(ny, nx, int(my * 14), int(mx * 14), semente + 12, 2))[..., None]
    T = T * (1 - larga[..., None] * 0.7) + vd * larga[..., None] * 0.7
    # sem manchas maiores do que uma pedra e meia: de longe a imagem é lisa
    s = (0.8 * mp, 0.8 * mp, 0)
    T = T * T.mean((0, 1)) / ndi.gaussian_filter(T, s, mode="wrap")
    rel = b * (0.35 + bossa * (0.45 + 0.55 * r.random(n))[k] * gasto) + rr * 0.35 * b + 0.10 * larga
    return srgb(T / T.reshape(-1, 3).mean(0) * 0.40), ndi.gaussian_filter(rel, 0.7, mode="wrap")


def lavrada(n=1024, m=4.0, fiadas=True, media=0.50, liquen=6.0, sujo=0.30, semente=91):
    """Cantaria lavrada: granito com grão, juntas quase à face (só onde `fiadas`), líquen em pintas e escorrências."""
    r = np.random.default_rng(semente)
    mp = n / m
    G, R0 = _granito(mp)
    iy, ix = np.mgrid[0:n, 0:n]
    # o pedaço do granito é periódico a 1,5 m: junta-se em dois quadros com pesos de ruído, para repetir a 4 m
    pesos = np.clip((np.stack([ruido_p(n, n, 5, 5, semente + i, 2) for i in range(3)]) - 0.4) * 8, 0.01, None)
    pesos /= pesos.sum(0)
    of = r.integers(0, G.shape[0], (3, 2))
    f = lambda A: sum(pesos[i] * np.roll(np.tile(A, (3, 3))[:n, :n], (int(of[i, 0]), int(of[i, 1])), (0, 1)) for i in range(3))  # noqa: E731
    g, rr = f(G), f(R0)
    j, tom = np.zeros((n, n)), np.ones((n, n))
    if fiadas:
        nf = int(round(m / 0.46))
        for i in range(nf):
            y0, y1 = int(round(i * n / nf)), int(round((i + 1) * n / nf))
            cs = r.uniform(0.6, 1.2, 5)
            cs = np.cumsum(cs * m / cs.sum()) + r.uniform(0, m)
            x = np.sort((cs * mp).astype(int) % n)
            j[y0 % n:y0 % n + 2] = 1
            for a, c in zip(x, np.roll(x, -1)):
                j[y0:y1, a:a + 2] = 1
                s = np.arange(a, c if c > a else c + n) % n
                tom[y0:y1, s] = math.exp(r.normal(0, 0.05))
        j = ndi.gaussian_filter(j, 0.6, mode="wrap")
    T = (0.45 + 0.55 * np.clip(g, 0.3, 1.8))[..., None] * tom[..., None] * np.ones(3)
    q = ruido_p(n, n, 5, 5, semente + 5, 4)[..., None]
    T = T * (1 + (q - 0.5) * np.array([0.42, 0.30, 0.12]))
    # líquen escuro em pintas de palmo para baixo, sem manchas grandes que se leiam como camuflado
    s_ = np.clip((ruido_p(n, n, int(m * 9), int(m * 9), semente + 6, 3) - (0.5 + 0.13 - sujo * 0.3)) / 0.10, 0, 1)
    T = T * (1 - 0.40 * s_[..., None]) + T.mean(-1, keepdims=True) * np.array([0.52, 0.51, 0.48]) * 0.40 * s_[..., None]
    zona = np.clip((ruido_p(n, n, 4, 4, semente + 8, 3) - 0.40) * 3.2, 0.03, 1)
    pm = pintas(n, n, mp, liquen * 2.5, (0.008, 0.042), semente + 9, zona)
    T = T * (1 - 0.7 * pm[..., None]) + np.array([1.55, 1.58, 1.55]) * 0.7 * pm[..., None]
    T *= (1 - 0.45 * j)[..., None]
    s = (1.0 * mp, 1.0 * mp, 0)
    T = T * T.mean((0, 1)) / ndi.gaussian_filter(T, s, mode="wrap")
    return srgb(T / T.reshape(-1, 3).mean(0) * media), ndi.gaussian_filter(rr * 0.6 - 0.5 * j, 0.7, mode="wrap")


def lajedo(n=1024, m=4.0, media=0.50, fiada=0.42, comp=(0.5, 1.0), erva=0.45, junta=0.018, desvio=0.10, semente=131, cores=("#a39d93", "#8f8b84", "#aca79d")):
    """Lajes retangulares em fiadas direitas (u ao comprido, v através), com erva nas juntas (terraço e plataformas)."""
    r = np.random.default_rng(semente)
    mp = n / m
    nf = int(round(m / fiada))
    G, R0 = _granito(mp)
    L, D, C = np.ones((n, n)), np.zeros((n, n)), np.ones((n, n, 3))
    pc = np.array([lin(hexa(c)) for c in cores])
    for i in range(nf):
        y0, y1 = int(round(i * n / nf)), int(round((i + 1) * n / nf))
        cs = []
        while sum(cs) < m:
            cs.append(r.uniform(*comp))
        cs = np.array(cs) * m / sum(cs)
        x = r.uniform(0, m)
        for w in cs:
            a, c = int(round(x * mp)), int(round((x + w) * mp))
            s = np.ix_(np.arange(y0, y1), np.arange(a, c) % n)
            yy, xx = np.mgrid[0:y1 - y0, 0:c - a] + 0.5
            D[s] = np.minimum(np.minimum(xx, c - a - xx), np.minimum(yy, y1 - y0 - yy)) / mp
            o = r.integers(0, G.shape[0], 2)
            L[s] = math.exp(r.normal(0, desvio)) * (0.5 + 0.5 * np.clip(G[np.ix_((np.arange(y0, y1) + o[0]) % G.shape[0], (np.arange(a, c) + o[1]) % G.shape[0])], .4, 1.7))
            C[s] = pc[r.integers(len(pc))]
            x += w
    D += (ruido_p(n, n, int(m * 8), int(m * 8), semente + 1, 3) - 0.5) * 0.016
    j = np.clip(1 - (D - junta / 2) / 0.007, 0, 1)
    T = C * L[..., None]
    med = T.reshape(-1, 3).mean(0)
    mg = np.clip((ruido_p(n, n, int(m * 1.5), int(m * 1.5), semente + 3, 4) - (0.72 - 0.45 * erva)) / 0.08, 0, 1)
    vd = lin(hexa("#7a7c48")) * (0.7 + 0.6 * ruido_p(n, n, int(m * 14), int(m * 14), semente + 4, 2))[..., None]
    jj = np.clip(1 - (D - junta / 2 - 0.02 * mg) / 0.012, 0, 1)[..., None]
    T = T * (1 - jj) + (med * 0.42 * (1 - mg[..., None]) + vd * mg[..., None]) * jj
    return srgb(T / T.reshape(-1, 3).mean(0) * media), ndi.gaussian_filter(np.clip(D / 0.02, 0, 1) * 0.6 + 0.2 * L, 0.7, mode="wrap")


# ---------------------------------------------------------------- cor por vértice


def ruido(x, y, cel, semente):
    """Ruído suave 0-1 em pontos quaisquer (células de `cel` metros)."""
    g = np.random.default_rng(semente).random((257, 257))
    u, v = np.asarray(x, float) / cel + 1000.3, np.asarray(y, float) / cel + 1000.7
    i, k = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = u - i, v - k
    a, b = a * a * (3 - 2 * a), b * b * (3 - 2 * b)
    q = lambda di, dk: g[(i + di) % 257, (k + dk) % 257]  # noqa: E731
    return (q(0, 0) * (1 - a) + q(1, 0) * a) * (1 - b) + (q(0, 1) * (1 - a) + q(1, 1) * a) * b


def tons_pano(p, s, abaixo, pe, tipo, agua=1.0, norte=1.0):
    """Fator linear (0-1, média c. 0,72) de cada vértice de um pano: p (n,3), s = metros ao longo do pano, abaixo = metros
    abaixo do cordão (negativo no parapeito), pe = metros acima do pé, tipo = "face" | "topo" | "cordao"."""
    x, y, z = np.asarray(p, float).T
    l_ = 0.72 * (1 + 0.55 * (ruido(x, y, 31, 5) - 0.5) + 0.55 * (ruido(x + z, y - z, 7.5, 6) - 0.5) + 0.20 * (ruido(s, z * 2.2, 2.3, 7) - 0.5))
    quente = (ruido(x, y, 23, 8) - 0.5) * 0.9 + (ruido(s, z, 5.0, 9) - 0.5) * 0.7
    c = l_[:, None] * (1 + quente[:, None] * np.array([0.09, 0.0, -0.12]))
    if tipo == "face":
        # escorrência escura sob o cordão: largura, força e comprimento irregulares
        f = np.clip((ruido(s, s * 0, 1.8, 10) - 0.44) * 4.0, 0, 1) * (0.50 + 0.50 * ruido(s, s * 0, 13.0, 12))
        L = 2.0 + 8.0 * ruido(s, s * 0, 2.3, 11) ** 1.3
        q = 0.62 * agua * f * np.clip(1.15 - np.maximum(abaixo, 0) / L, 0, 1)
        c *= (1 - q)[:, None] * (1 - q[:, None] * np.array([0.05, 0.0, -0.05]))
        # humidade e musgo no pé
        m = np.clip(1 - np.maximum(pe, 0) / (0.7 + 2.2 * ruido(s, s * 0, 4.0, 13)), 0, 1) * (0.35 + 0.65 * ruido(s, s * 0, 6.0, 14))
        c *= 1 - m[:, None] * np.array([0.30, 0.20, 0.42])
        # musgo seco e erva nos panos virados a norte (V10: Gaviarra), em manchas de poucos metros
        t = np.stack([np.gradient(x), np.gradient(y)], 1)
        n = np.clip(-t[:, 0] / np.maximum(np.hypot(*t.T), 1e-9), 0, 1)           # exterior à direita do traçado
        n = np.maximum(n, np.clip(1 - (np.hypot(x - 45, y - 328) - 26) / 14, 0, 1))     # e na entrada funda da Gaviarra
        g = np.clip((ruido(s, z * 1.6, 3.4, 18) - 0.40) * 3.2, 0, 1) * (0.45 + 0.55 * np.clip(1 - np.maximum(abaixo, 0) / 9, 0, 1)) * n * norte
        c *= 1 - g[:, None] * np.array([0.38, 0.40, 0.74])
    else:
        t = np.clip((ruido(s, s * 0, 2.1, 15) - 0.38) * 2.6, 0, 1) * (0.4 + 0.6 * ruido(x, y, 17, 16))
        c = c * (1 + 0.42 * t[:, None])
        c = c * (1 - 0.18 * np.clip((ruido(s, s * 0 + 9, 2.7, 17) - 0.5) * 3, 0, 1))[:, None]
        if tipo == "cordao":                          # musgo e erva rala em cima do cordão, em troços de 1 a 3 m (L06)
            g = np.clip((ruido(s + x, y, 2.6, 19) - 0.60) * 5, 0, 1) * (0.5 + 0.5 * ruido(s, x, 1.1, 20))
            c = c * (1 - g[:, None] * np.array([0.46, 0.36, 0.72]))
    return np.clip(c, 0.05, 1.0)
