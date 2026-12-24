"""Pedra das muralhas de Monção (condição G20): alvenaria irregular de granito, desenhada pedra a pedra.

Nenhuma das alvenarias fotográficas do kit serve sozinha: as que têm pedras irregulares são de calhau (stone_wall,
medieval_blocks_02) ou de fiadas (rustic_stone_wall), e repetem a 2 m. O desenho é feito aqui: blocos poligonais de
tamanhos muito diferentes, encaixados sem fiadas corridas, com calços nos intervalos e juntas de terra e argamassa
gastas, como nas fotografias 21, 25, 40, 41 e 48. A face de cada pedra é um pedaço da fotografia de granito rock_01 da
Poly Haven (CC0), por isso o grão é verdadeiro.

Duas imagens de 7 m, periódicas: "rosal" (blocos maiores, salmão, bege e cinzento) e "norte" (blocos mais miúdos e
deitados, cinzentos, com líquen e musgo). A passagem de uma para a outra faz-se num cunhal, com a cor por vértice a
aproximar os tons (`tom`).
"""
import hashlib
import inspect
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from kit import fotos
from kit.chao_blender import pfbm

CACHE = Path(__file__).resolve().parents[1] / "saida" / "cache"
LUM = np.array([0.2126, 0.7152, 0.0722])
lin = lambda c: np.asarray(c, float) ** 2.2
hexa = lambda c: np.array([int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)])
METROS = 7.0

RECEITAS = {
    # tamanhos: (largura, altura, dispersão, passagens); paleta: (cor, peso) dos blocos; junta, musgo (fração), líquen
    "rosal": dict(tam=((0.80, 0.50, 0.24, 260), (0.52, 0.34, 0.25, 700), (0.28, 0.19, 0.25, 2500), (0.14, 0.09, 0.25, 3500)), calco=0.10,
                  paleta=(("#cfa98a", 20), ("#c4977a", 9), ("#d8be98", 31), ("#c0ab8e", 21), ("#9b8b76", 13), ("#e2d1b3", 6)),
                  junta="#b59d79", musgo=0.02, liquen=0.10, desvio=0.13, semente=21),
    "norte": dict(tam=((0.66, 0.36, 0.22, 330), (0.46, 0.28, 0.25, 900), (0.26, 0.16, 0.25, 2600), (0.13, 0.08, 0.25, 3500)), calco=0.09,
                  paleta=(("#9f9681", 36), ("#ad9f85", 22), ("#887e6b", 24), ("#b3ab97", 9), ("#a08a6c", 9)),
                  junta="#6c614e", musgo=0.06, liquen=0.16, desvio=0.14, semente=48),
}


def guardar(chave, faz):
    """(cor sRGB 0-1, relevo 0-1) da cache em saida/ ou acabados de fazer."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{hashlib.md5(repr(chave).encode()).hexdigest()[:16]}.npz"
    if f.exists():
        d = np.load(f)
        return d["cor"].astype(np.float32) / 255, d["rel"].astype(np.float32) / 65535
    cor, rel = faz()
    rel = (rel - rel.min()) / max(np.ptp(rel), 1e-6)
    np.savez_compressed(f, cor=(np.clip(cor, 0, 1) * 255).round().astype(np.uint8), rel=(rel * 65535).astype(np.uint16))
    return np.clip(cor, 0, 1).astype(np.float32), rel.astype(np.float32)


def rocha(px_m):
    """Fotografia rock_01 (1,5 m, periódica): luminância relativa, relevo fino e croma, a px_m píxeis por metro."""
    fotos.USADAS.add("rock_01")
    lado = int(round(1.5 * px_m))
    ab = lambda nome, modo: np.asarray(Image.open(fotos.PASTA / nome).convert(modo).resize((lado, lado), Image.LANCZOS), float) / 255
    c, g = lin(ab("rock_01_cor.jpg", "RGB")), ab("rock_01_relevo.png", "L")
    L = c @ LUM
    k = lado / 10
    return L / ndi.gaussian_filter(L, k, mode="wrap"), g - ndi.gaussian_filter(g, k, mode="wrap")


def _assentar(rc, r):
    """Pedras (x, y, meia largura, meia altura, giro) por lançamentos sucessivos, das grandes para os calços."""
    M = METROS
    P = []
    for i, (w, h, s, n) in enumerate(rc["tam"]):
        for _ in range(n):
            a, b = w / 2 * math.exp(r.normal(0, s)), h / 2 * math.exp(r.normal(0, s * 0.8))
            x, y = r.uniform(0, M, 2)
            if P:
                Q = np.array(P)
                dx, dy = (Q[:, 0] - x + M / 2) % M - M / 2, (Q[:, 1] - y + M / 2) % M - M / 2
                if (np.abs(dx / (Q[:, 2] + a)) ** 4 + np.abs(dy / (Q[:, 3] + b)) ** 4 < (0.72 if i < 2 else 0.60)).any():
                    continue
            P.append((x, y, a, b, r.normal(0, 0.09), r.normal(0, 0.20), r.normal(0, 0.14)))
    return np.array(P)


def alvenaria(nome, n=2048):
    rc = RECEITAS[nome]
    r = np.random.default_rng(rc["semente"])
    M, pxm = METROS, n / METROS
    P = _assentar(rc, r)
    # quadrícula de trabalho com as bordas tortas (ruído de 0,5 m e de 0,1 m)
    yy, xx = np.mgrid[0:n, 0:n] / pxm
    t1, t2 = pfbm(n, 14, 1 + rc["semente"], 5), pfbm(n, 14, 2 + rc["semente"], 5)
    t3, t4 = pfbm(n, 70, 3 + rc["semente"], 3), pfbm(n, 70, 4 + rc["semente"], 3)
    t1, t2, t3, t4 = [(t - t.mean()) / t.std() for t in (t1, t2, t3, t4)]
    q = np.column_stack([(xx + 0.014 * t1 + 0.004 * t3).ravel() % M, (yy + 0.012 * t2 + 0.004 * t4).ravel() % M])
    esc = 0.62                                         # métrica deitada: as pedras são mais largas do que altas
    arv = cKDTree(np.column_stack([P[:, 0] * esc, P[:, 1]]) % [M * esc, M], boxsize=[M * esc, M])
    K = 18
    _, ix = arv.query(np.column_stack([q[:, 0] * esc, q[:, 1]]) % [M * esc, M], k=K, workers=-1)
    d1, d2, i1 = np.full(len(q), 9.0), np.full(len(q), 9.0), np.zeros(len(q), int)
    for k in range(K):
        i = ix[:, k]
        p = P[i]
        dx, dy = (q[:, 0] - p[:, 0] + M / 2) % M - M / 2, (q[:, 1] - p[:, 1] + M / 2) % M - M / 2
        c, s = np.cos(p[:, 4]), np.sin(p[:, 4])
        u, v = (dx * c + dy * s) / p[:, 2], (-dx * s + dy * c) / p[:, 3]
        u, v = u + p[:, 5] * v + 0.10 * v * v * np.sign(p[:, 6]), v + p[:, 6] * u      # trapézios, não almofadas
        d = (np.abs(u) ** 7 + np.abs(v) ** 7) ** (1 / 7)
        m = d < d1
        d2 = np.where(m, d1, np.minimum(d2, d))
        i1 = np.where(m, i, i1)
        d1 = np.where(m, d, d1)
    d1, d2, i1 = (a.reshape(n, n) for a in (d1, d2, i1))
    tam = np.sqrt(P[:, 2] * P[:, 3])[i1]
    borda = np.minimum((d2 - d1) * tam * 0.55, (1.42 - d1) * tam)        # metros até à borda da pedra
    larg = 0.004 + 0.012 * np.clip(0.5 + 0.35 * t2, 0, 1)                 # meia junta
    face = np.clip((borda - larg) / 0.010, 0, 1)
    face = face * face * (3 - 2 * face)
    dome = np.clip((borda - larg) / (0.05 + 0.16 * tam), 0, 1)
    dome = 1 - (1 - dome) ** 2.2
    # face de cada pedra: pedaço da fotografia do granito, com o seu tom
    gl, gr = rocha(pxm)
    lado = gl.shape[0]
    N = len(P)
    ox, oy = r.integers(0, lado, N), r.integers(0, lado, N)
    ii, jj = np.mgrid[0:n, 0:n]
    a, b = (ii + oy[i1]) % lado, (jj + ox[i1]) % lado
    grao, rel = np.clip(gl[a, b], 0.35, 1.9), gr[a, b]
    pal = np.array([lin(hexa(c)) for c, _ in rc["paleta"]])
    pes = np.array([w for _, w in rc["paleta"]], float)
    cor_p = pal[r.choice(len(pal), N, p=pes / pes.sum())] * np.exp(np.clip(r.normal(0, rc["desvio"], N), -0.24, 0.15))[:, None]
    incl = r.normal(0, 1.0, (N, 2))
    ux = ((xx - P[i1, 0] + M / 2) % M - M / 2) / P[i1, 2]
    uy = ((yy - P[i1, 1] + M / 2) % M - M / 2) / P[i1, 3]                 # y para baixo na imagem
    plano = incl[i1, 0] * ux + incl[i1, 1] * uy
    man = pfbm(n, 40, 5 + rc["semente"], 4)
    man = (man - man.mean()) / man.std()
    med = pfbm(n, 130, 6 + rc["semente"], 3)                              # nódoas de palmo dentro de cada pedra
    med = (med - med.mean()) / med.std()
    cor = cor_p[i1] * (0.55 + 0.45 * grao ** 1.15)[..., None] * (1 + 0.07 * man + 0.07 * med - 0.07 * plano)[..., None]
    # o canto de cima apanha luz, o de baixo fica na sombra; a pátina escurece o meio
    cor *= (1 - 0.13 * np.clip(uy, 0, 1.2) * (1 - 0.6 * dome) - 0.10 * (1 - dome))[..., None]
    # ferrugem e líquen
    fer = np.clip((pfbm(n, 22, 9 + rc["semente"], 4) - 0.60) / 0.12, 0, 1)[..., None] * 0.35
    cor = cor * (1 - fer) + cor * np.array([1.18, 0.92, 0.70]) * fer
    lq = pfbm(n, 260, 7 + rc["semente"], 3) * 0.9 + pfbm(n, 40, 8 + rc["semente"], 3) * 0.6 + 0.10 * grao
    lq = np.clip((lq - np.quantile(lq, 1 - rc["liquen"])) / 0.12, 0, 1)[..., None] * 0.50
    cor = cor * (1 - lq) + np.array([0.62, 0.60, 0.52]) * (0.7 + 0.3 * grao[..., None]) * lq
    # junta: terra e argamassa gasta, escura debaixo de cada pedra
    fina = pfbm(n, 200, 11 + rc["semente"], 3)
    jun = lin(hexa(rc["junta"])) * (0.75 + 0.5 * fina)[..., None]
    fundo = np.clip(larg - borda, 0, 0.05) / 0.05
    som = ndi.shift(face, (int(0.020 * pxm), 0), order=0, mode="grid-wrap")            # pedra logo acima
    jun = jun * (0.72 - 0.40 * som - 0.15 * fundo)[..., None]
    mg = pfbm(n, 9, 13 + rc["semente"], 4) + 0.35 * fina
    mg = np.clip((mg - np.quantile(mg, 1 - rc["musgo"] * 2.2)) / 0.10, 0, 1)
    verde = lin(np.array([0.40, 0.41, 0.25]))
    jun = jun * (1 - 0.8 * mg[..., None]) + verde * (0.6 + 0.8 * fina[..., None]) * 0.8 * mg[..., None]
    k = (mg * np.clip(1.15 - dome, 0, 1) * 0.55)[..., None]
    cor = cor * (1 - k) + verde * (0.6 + 0.8 * fina[..., None]) * k
    cor = cor * face[..., None] + jun * (1 - face[..., None])
    # nenhuma mancha larga: tira-se a variação acima de 1,5 m, que se lia como faixas ao longe
    L = cor @ LUM
    larga = ndi.gaussian_filter(L, 0.8 * pxm, mode="wrap")
    cor = cor * (L.mean() / larga)[..., None] ** 0.85
    alt = 0.62 * dome * face + 0.10 * face + 0.05 * plano * face + 0.55 * rel * face + 0.04 * fina
    return np.clip(cor, 0, 1) ** (1 / 2.2), alt


def corrida(n=1024, metros=7.0, comp=(0.7, 1.25), junta=0.012, semente=5, desvio=0.09):
    """Fiada só com juntas ao alto (cordão, capa do parapeito). Quadrada, com a mesma escala na u e na v: a UV das capas está em
    metros nos dois eixos (com a imagem de n/8 de alto, que se lia em 7 m, o grão saía esticado oito vezes). Média neutra."""
    r = np.random.default_rng(semente)
    pxm = n / metros
    h = n
    xs = [0.0]
    while xs[-1] < metros - comp[1]:
        xs.append(xs[-1] + r.uniform(*comp))
    xs = np.array(xs)
    x = (np.arange(n) + 0.5) / pxm
    t = pfbm(n, 60, semente, 3)[:h]
    X = (x[None] + 0.03 * (t - 0.5)) % metros
    k = np.searchsorted(xs, X, side="right") - 1
    lim = np.r_[xs, metros]
    d = np.minimum(X - lim[k], lim[k + 1] - X)
    face = np.clip((d - junta / 2) / 0.012, 0, 1)
    gl, gr = rocha(pxm)
    L = gl.shape[0]
    ii, jj = np.mgrid[0:h, 0:n]
    g = np.clip(gl[(ii + r.integers(0, L, len(xs))[k]) % L, (jj + r.integers(0, L, len(xs))[k]) % L], 0.4, 1.8)
    tom = np.exp(r.normal(0, desvio, len(xs)))[k]
    man = pfbm(n, 30, semente + 3, 4)[:h]
    v = 0.80 * tom * (0.42 + 0.58 * g) * (0.85 + 0.3 * man)
    cor = patina(v[..., None] * np.array([1.0, 0.985, 0.96]), n, metros, semente + 60, 0.55)      # nódoas e líquen (fotos 40 e 41)
    cor = cor * face[..., None] + 0.30 * np.array([1.0, 0.985, 0.96]) * (1 - face[..., None])
    return np.clip(cor, 0, 1) ** (1 / 2.2), 0.6 * face + 0.3 * gr[ii % L, jj % L]


def patina(cor, n, metros, semente, forca=1.0):
    """Granito velho (fotos 31, 50 e 54): nódoas largas, água escura, líquen claro em pintas e covas do grão. A média de
    luminância fica igual à de entrada, para a cor continuar a ser a do material."""
    L0 = (cor @ LUM).mean()
    f = lambda m, s, o=4: (lambda t: (t - t.mean()) / t.std())(pfbm(n, min(max(2, int(round(metros * m))), n // 4), semente + s, o))
    cor = cor * np.exp(forca * (0.10 * f(1.6, 1) + 0.09 * f(7, 2) + 0.05 * f(40, 3, 2)))[..., None]
    q = lambda t, fr, r: np.clip((t - np.quantile(t, 1 - fr)) / r, 0, 1)[..., None]
    cor = cor * (1 - forca * 0.50 * q(f(2.2, 4, 6), 0.26, 0.9) * np.array([0.92, 1.0, 1.10]))          # água e fuligem
    oc = forca * 0.35 * q(f(2.6, 5, 5), 0.24, 1.0)
    cor = cor * (1 + oc * np.array([0.18, -0.04, -0.34]))                                               # ferrugem
    lq = forca * 0.55 * q(f(3.0, 6, 3) * 0.6 + f(24, 7, 4), 0.11, 0.5)
    cor = cor * (1 - lq) + np.array([0.80, 0.80, 0.72]) * lq * cor.mean() * 1.7                          # líquen
    cor = cor * (1 - forca * 0.42 * q(f(95, 8, 2), 0.06, 0.5))                                           # covas
    return np.clip(cor * L0 / (cor @ LUM).mean(), 0, 1)


def lajes_adro(n=1024, metros=7.0, semente=81):
    """Adro da Matriz (foto 81): lajes grandes de granito em panos com direções diferentes, cada pano com as suas fiadas."""
    r = np.random.default_rng(semente)
    pxm = n / metros
    X, Y = np.meshgrid((np.arange(n) + 0.5) / pxm, (np.arange(n) + 0.5) / pxm)
    c = r.uniform(0, metros, (6, 2))
    ang = np.radians([0, 38, 74, 112, 20, 145])
    D = np.stack([np.hypot((X - a + metros / 2) % metros - metros / 2, (Y - b + metros / 2) % metros - metros / 2) for a, b in c], -1)
    o = np.sort(D, -1)
    z = D.argmin(-1)
    lim = (o[..., 1] - o[..., 0]) / 2                                       # distância à junta entre panos
    dx, dy = [(V - c[z, k] + metros / 2) % metros - metros / 2 for k, V in enumerate((X, Y))]
    u, v = dx * np.cos(ang[z]) + dy * np.sin(ang[z]), -dx * np.sin(ang[z]) + dy * np.cos(ang[z])
    larg = np.array([0.62, 0.74, 0.56, 0.68, 0.80, 0.60])[z]
    j = np.floor(v / larg).astype(int)
    comp = 0.95 + 0.75 * r.random(97)[(j * 13 + z * 29) % 97]
    u2 = u + 2.0 * r.random(89)[(j * 7 + z * 31) % 89]
    i = np.floor(u2 / comp).astype(int)
    fv, fu = v - j * larg, u2 - i * comp
    d = np.minimum(np.minimum(np.minimum(fv, larg - fv), np.minimum(fu, comp - fu)), lim)
    d = d + 0.006 * (pfbm(n, 90, semente + 1, 3) - 0.5)
    face = np.clip((d - 0.006) / 0.008, 0, 1)
    k = (i * 37 + j * 101 + z * 53) % 211
    gl, gr = rocha(pxm)
    L = gl.shape[0]
    ii, jj = np.mgrid[0:n, 0:n]
    a = ((ii + r.integers(0, L, 211)[k]) % L, (jj + r.integers(0, L, 211)[k]) % L)
    tom, qu = np.exp(r.normal(0, 0.13, 211))[k], r.normal(0, 0.045, 211)[k]
    cor = (0.62 * tom * (0.55 + 0.45 * np.clip(gl[a], 0.4, 1.8)))[..., None] * np.stack([1 + qu, np.ones((n, n)), 1 - 1.4 * qu], -1)
    cor = patina(cor, n, metros, semente + 9, 0.7)
    cor = cor * face[..., None] + 0.13 * (1 - face[..., None])
    return np.clip(cor, 0, 1) ** (1 / 2.2), 0.6 * face + 0.3 * gr[a] * face


def escorrido(n=512, semente=80):
    """Escorridos de água por baixo das cornijas: RGBA com 8 × 1 (a u repete em 4 m; a v vai do pé, 0, à cornija, 1)."""
    r = np.random.default_rng(semente)
    m = n * 4
    x = np.arange(m) / m
    larga = lambda k, s: np.interp(x, np.linspace(0, 1, k + 1), (lambda t: np.r_[t, t[0]])(np.random.default_rng(semente + s).random(k)))
    comp = 0.10 + 0.50 * larga(17, 1) ** 1.5 + 0.55 * larga(90, 2) ** 3 + 0.12 * larga(400, 3)
    y = np.linspace(0, 1, n)[:, None]                                        # 0 junto à cornija
    a = np.clip(1 - y / comp[None], 0, 1) ** 0.9 * (0.45 + 0.55 * larga(260, 4))[None]
    a = a * (0.75 + 0.5 * ndi.zoom(pfbm(256, 24, semente, 4), (n / 256, m / 256), order=1))
    a[-2:] = 0
    cor = np.ones((n, m, 3)) * np.array([0.235, 0.21, 0.175])
    return np.dstack([cor, np.clip(a * 0.88, 0, 1)])


def silharia(n, metros, fiada, comp, desvio=0.10, junta=0.010, liquen=0.0, semente=81, cor_junta=0.50, matiz=0.035, velho=0.0):
    """Cantaria em fiadas de altura desigual, com o tom a mudar de pedra para pedra (foto 81: Matriz) e a face tirada da
    fotografia rock_01. Média neutra (a cor é a do material); periódica."""
    r = np.random.default_rng(semente)
    pxm = n / metros
    hs = []
    while sum(hs) < metros - 0.5 * fiada[0]:
        hs.append(r.uniform(*fiada))
    ys = np.r_[0, np.cumsum(hs)] * metros / sum(hs)
    gl, gr = rocha(pxm)
    L = gl.shape[0]
    X, Y = np.meshgrid((np.arange(n) + 0.5) / pxm, (np.arange(n) + 0.5) / pxm)
    t = pfbm(n, 40, semente + 1, 3) - 0.5
    X, Y = X + 0.02 * t, Y + 0.015 * (pfbm(n, 40, semente + 2, 3) - 0.5)
    cor, alt = np.zeros((n, n, 3)), np.zeros((n, n))
    ii, jj = np.mgrid[0:n, 0:n]
    k = np.clip(np.searchsorted(ys, Y % metros, side="right") - 1, 0, len(ys) - 2)
    for f in range(len(ys) - 1):
        ws = []
        while sum(ws) < metros - 0.5 * comp[0]:
            ws.append(r.uniform(*comp))
        xs = np.r_[0, np.cumsum(ws)] * metros / sum(ws)
        m = k == f
        x = (X[m] - r.uniform(0, 1)) % metros
        q = np.clip(np.searchsorted(xs, x, side="right") - 1, 0, len(ws) - 1)
        y = Y[m] % metros
        d = np.minimum(np.minimum(x - xs[q], xs[q + 1] - x), np.minimum(y - ys[f], ys[f + 1] - y))
        face = np.clip((d - junta / 2) / 0.007, 0, 1)
        o1, o2 = r.integers(0, L, len(ws)), r.integers(0, L, len(ws))
        g = np.clip(gl[(ii[m] + o1[q]) % L, (jj[m] + o2[q]) % L], 0.45, 1.7)
        tom = np.exp(r.normal(0, desvio, len(ws)))
        qu = r.normal(0, matiz, len(ws))
        c = (0.80 * tom[q] * (0.55 + 0.45 * g))[:, None] * np.column_stack([1 + qu[q], np.ones(len(q)), 1 - 1.3 * qu[q]])
        cor[m] = c * face[:, None] + cor_junta * np.array([1.0, 0.96, 0.9]) * (1 - face[:, None])
        alt[m] = 0.55 * face + 0.35 * gr[(ii[m] + o1[q]) % L, (jj[m] + o2[q]) % L] * face + 0.12 * tom[q]
    man = pfbm(n, 9, semente + 5, 5)
    cor *= (0.86 + 0.28 * man)[..., None]
    if liquen:
        fi = pfbm(n, 26, semente + 7, 5)
        for q_, c_ in ((liquen, (0.92, 0.91, 0.86)), (liquen * 0.7, (0.30, 0.29, 0.26))):
            fi = np.roll(fi, n // 3, 1)
            w = (np.clip((fi - np.quantile(fi, 1 - q_)) / 0.05, 0, 1) * 0.6)[..., None]
            cor = cor * (1 - w) + np.array(c_) * w
    if velho:
        cor = patina(cor, n, metros, semente + 40, velho)
    return np.clip(cor, 0, 1) ** (1 / 2.2), alt


def bloco(n, metros=2.0, semente=3):
    """Granito sem juntas, para as peças cortadas uma a uma."""
    gl, gr = rocha(n / metros)
    L = gl.shape[0]
    # a foto tem 1,5 m: cose-se a 2 m com duas amostras desencontradas
    i = np.arange(n)
    w = np.clip((pfbm(n, 6, semente, 4) - 0.42) / 0.16, 0, 1)
    a, b = np.ix_(i % L, i % L), np.ix_((i + L // 2) % L, (i + L // 3) % L)
    borda = np.clip(np.minimum(np.minimum(i, n - 1 - i) / (0.15 * n), 1), 0, 1)
    bo = np.minimum.outer(borda, borda)
    m = lambda T: (T[a] * w + T[b] * (1 - w)) * bo + T[np.ix_((i + n // 2) % n % L, (i + n // 2) % n % L)] * (1 - bo)
    gl, gr = (gl + gl.T[::-1]) / 2, (gr + gr.T[::-1]) / 2      # duas orientações: a fotografia tem veio e lia-se como riscas
    g, h = np.clip(m(gl), 0.5, 1.6), m(gr)
    man = pfbm(n, 5, semente + 1, 5)
    v = 0.86 * (0.66 + 0.34 * g) * (0.84 + 0.32 * man)
    esc = pfbm(n, 14, semente + 2, 5)
    w = np.clip((esc - np.quantile(esc, 0.88)) / 0.06, 0, 1) * 0.30
    v = v * (1 - w) + 0.34 * w
    return patina(v[..., None] * np.array([1.0, 0.985, 0.96]), n, metros, semente + 50) ** (1 / 2.2), h


def musgosa(n):
    """A alvenaria do Rosal com musgo (foto 23: contrafortes e muros laterais por dentro da porta)."""
    c, h = imagem_de("rosal", n)
    r = pfbm(n, 7, 91, 5) + 0.30 * pfbm(n, 60, 92, 3) - 0.35 * h
    w = (np.clip((r - np.quantile(r, 0.42)) / 0.14, 0, 1) * 0.86)[..., None]
    g = pfbm(n, 160, 93, 3)[..., None]
    verde = lin(np.array([0.33, 0.37, 0.15])) * (0.55 + 0.9 * g)
    return np.clip(lin(c) * 0.80 * (1 - w) + verde * w, 0, 1) ** (1 / 2.2), h * 0.8 + 0.3 * w[..., 0] * g[..., 0]


def imagem_de(nome, n):
    f = {"rosal": lambda: alvenaria("rosal", n), "norte": lambda: alvenaria("norte", n), "corrida": lambda: corrida(n), "musgo": lambda: musgosa(n),
         "aparelho": lambda: silharia(n, 5.0, (0.28, 0.42), (0.42, 1.05), 0.21, junta=0.016, semente=81, cor_junta=0.26, matiz=0.06, velho=0.75),
         "guarita": lambda: silharia(n, 4.0, (0.38, 0.48), (0.5, 1.0), 0.12, junta=0.013, liquen=0.12, semente=57, cor_junta=0.34, matiz=0.045, velho=0.9),
         "lajes": lambda: silharia(n, 4.0, (0.45, 0.68), (0.7, 1.35), 0.12, junta=0.012, semente=23, cor_junta=0.24, matiz=0.04, velho=0.8),
         "bloco": lambda: bloco(n)}[nome]
    fotos.USADAS.add("rock_01")
    return guardar([nome, n, inspect.getsource(alvenaria), inspect.getsource(_assentar), inspect.getsource(corrida), inspect.getsource(silharia), inspect.getsource(bloco), inspect.getsource(patina), inspect.getsource(musgosa) if nome == "musgo" else "", RECEITAS.get(nome)], f)


# ---------------------------------------------------------------- tom e UV das muralhas

PORTA_ROSAL = np.array([-351.45, 81.28])


def rosal(linha, i):
    """Panos com a alvenaria salmão: os da Porta do Rosal, de cunhal a cunhal."""
    return (linha == "N" and 39 <= i <= 42) or linha in ("RDw", "RDe")


def tom(V, eh_rosal, pe=None):
    """Cor por vértice (linear, multiplica a textura): aproxima os dois tons na passagem, com nódoas largas e suaves e o pé
    mais húmido e esverdeado."""
    V = np.asarray(V, float)
    from kit.texturas import fbm
    d = np.hypot(V[:, 0] - PORTA_ROSAL[0], V[:, 1] - PORTA_ROSAL[1])
    meio = np.array([0.97, 0.99, 0.98])
    if eh_rosal:
        t = np.clip((d - 14) / 42, 0, 1)
        t = (t * t * (3 - 2 * t))[:, None]
        c = np.ones((len(V), 3)) * (1 - t) + np.array([0.86, 0.94, 0.99]) * t
    else:
        t = np.clip((130 - d) / 80, 0, 1)
        t = (t * t * (3 - 2 * t))[:, None]
        c = meio * (1 - t) + np.array([1.06, 0.98, 0.88]) * t
    v = fbm(V[:, 0] + 3 * V[:, 2], V[:, 1] - 2 * V[:, 2], 26.0, 17)
    c = c * (0.93 + 0.14 * v)[:, None]
    if pe is not None:
        h = np.clip((1.3 - (V[:, 2] - pe)) / 1.3, 0, 1)[:, None]
        c = c * (1 - h * np.array([0.20, 0.14, 0.24]))
    return np.clip(c, 0, 1.0)


class Muro:
    """Acumula faces com o nome do material, a UV em metros (corrida ao longo do pano) e a cor."""

    def __init__(self):
        self.v, self.f, self.m, self.uv, self.c = [], [], [], [], []

    def face(self, pts, mat, uv=None, cor=None):
        P = np.asarray(pts, float)
        if uv is None:
            n = sum((np.cross(P[i] - P[0], P[i + 1] - P[0]) for i in range(1, len(P) - 1)), np.zeros(3))
            n = n / max(np.linalg.norm(n), 1e-9)
            h = math.hypot(n[0], n[1])
            uv = P[:, :2] if h < 0.7 else np.column_stack([(P[:, 0] * -n[1] + P[:, 1] * n[0]) / h, P[:, 2]])
        b = len(self.v)
        self.v.extend(map(tuple, P.tolist()))
        self.f.append(list(range(b, b + len(P))))
        self.m.append(mat)
        self.uv.extend(map(tuple, np.asarray(uv, float).tolist()))
        self.c.extend(map(tuple, (np.ones((len(P), 3)) if cor is None else np.asarray(cor, float)).tolist()))

    def objeto(self, nome, elemento, grupo):
        import bmesh
        import bpy
        from .base import K
        nomes = sorted(set(self.m))
        me = bpy.data.meshes.new(nome)
        me.from_pydata(self.v, [], self.f)
        me.update()
        for k in nomes:
            me.materials.append(K.MATS[k])
        me.polygons.foreach_set("material_index", [nomes.index(k) for k in self.m])
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(self.uv, np.float32).ravel())
        ca = me.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
        ca.data.foreach_set("color", np.column_stack([self.c, np.ones(len(self.c))]).astype(np.float32).ravel())
        me.color_attributes.active_color = ca
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.002)
        bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=0.001)
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new(nome, me)
        bpy.context.scene.collection.objects.link(ob)
        ob["elemento"] = elemento
        ob.parent = K.GRUPOS[grupo]
        return ob


def materiais(n=2048):
    """Um material por elemento das muralhas; UV em metros. As imagens têm a linha 0 em cima: viram-se para a v subir."""
    from . import arq
    from .base import K
    img = {}
    for k, px in (("rosal", n), ("norte", n), ("corrida", 3 * n // 8), ("musgo", 1024)):
        c, h = imagem_de(k, px)
        c, h = c[::-1], h[::-1]
        r = 2 if px >= 2048 else 1            # relevo a metade: o grão ao píxel não se vê e pesa
        h = ndi.gaussian_filter(h, 0.6 * r, mode="wrap")[::r, ::r]
        img[k] = K.imagem(f"pedra_{k}", c), K.imagem(f"pedra_{k}_normal", K.normais(h, 9.0 * h.shape[1] / 1024))
    a = lambda nome, cor, k, rug=0.95, forca=0.9: arq.material(nome, cor, rug, *img[k], METROS, forca)
    a("alvenaria_rosal", (1.0, 1.0, 1.0), "rosal")
    a("alvenaria_norte", (1.0, 1.0, 1.0), "norte")
    a("alvenaria_segunda", (0.93, 0.95, 0.88), "norte")        # segunda linha, mais musgosa (foto 47)
    a("socalco", (0.90, 0.88, 0.85), "norte")
    a("porta_alvenaria", (1.0, 1.0, 1.0), "rosal")
    a("porta_alvenaria_musgo", (1.0, 1.0, 1.0), "musgo")
    a("porta_alvenaria_norte", (0.98, 0.97, 0.95), "norte")
    a("cordao", (0.846, 0.810, 0.748), "corrida", forca=0.6)
    a("capa_parapeito", (0.81, 0.785, 0.735), "corrida", forca=0.7)
    a("socalco_capa", (0.78, 0.76, 0.71), "corrida", forca=0.7)
