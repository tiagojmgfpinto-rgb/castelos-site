"""Silharia das Portas do Sol (V13): blocos grandes em fiadas de 44 cm com junta fina, escorrências verticais claras e escuras e líquen
miúdo. O arco tem a sua imagem, um recorte da mesma pedra (a água escorre de uma para a outra) com as aduelas em vez dos blocos: as
juntas das aduelas são as dos silhares, à face, e morrem nas fiadas."""
import math

import numpy as np
from scipy import ndimage as ndi

from . import pedra
from .pedra import ruido_p, srgb

MX, MY, MP = 8.0, 4.0, 192                    # metros e píxeis por metro da imagem corrida
FIADA = MY / 9
Z0, Z1, W = 61.3333333, 64.0, 5.0             # recorte do arco: cotas e largura
# meia largura do conjunto das aduelas em cada fiada, de baixo para cima (de Z0 a Z1)
DEGRAUS = (2.05, 2.30, 2.12, 2.02, 1.72, 1.16)
N_ADU = 17
U0 = 80.866                                   # onde o eixo do arco cai na imagem corrida (o construir.py escreve-o e avisa se mudar)
_C = {}


def _campos():
    if _C:
        return _C
    nx, ny = int(MX * MP), int(MY * MP)
    r = np.random.default_rng(411)
    G, R0 = pedra._granito(MP)
    pesos = np.clip((np.stack([ruido_p(ny, nx, 5, 10, 412 + i, 2) for i in range(3)]) - 0.4) * 8, 0.01, None)
    pesos /= pesos.sum(0)
    of = r.integers(0, G.shape[0], (3, 2))
    f = lambda A: sum(pesos[i] * np.roll(np.tile(A, (ny // A.shape[0] + 2, nx // A.shape[1] + 2)), (int(of[i, 0]), int(of[i, 1])), (0, 1))[:ny, :nx] for i in range(3))  # noqa: E731
    g, rr = f(G), f(R0)
    T = (0.55 + 0.45 * np.clip(g, 0.35, 1.7))[..., None] * np.ones(3)
    # nuvens largas e fracas, e grão de palmo: nada que se leia como camuflado
    q = ruido_p(ny, nx, 3, 6, 415, 4)[..., None] - 0.5
    T *= 1 + q * np.array([0.30, 0.24, 0.20])
    T *= (1 + 0.22 * (ruido_p(ny, nx, 44, 88, 416, 2) - 0.5))[..., None]
    # escorrências: riscas quase verticais, com o comprimento a variar
    iy, ix = np.mgrid[0:ny, 0:nx].astype(float)
    ix = ix + (ruido_p(ny, nx, 3, 6, 417, 2) - 0.5) * 0.16 * MP
    risca = lambda cx, s: ndi.map_coordinates(ruido_p(ny, nx, 2, cx, s, 3), [iy, ix], order=1, mode="grid-wrap")  # noqa: E731
    esc = np.clip((risca(24, 418) - 0.54) / 0.16, 0, 1) * np.clip((ruido_p(ny, nx, 3, 11, 419, 2) - 0.38) * 3.0, 0, 1)
    cla = np.clip((risca(30, 420) - 0.57) / 0.15, 0, 1) * np.clip((ruido_p(ny, nx, 3, 10, 421, 2) - 0.40) * 3.0, 0, 1)
    T *= (1 - 0.38 * esc)[..., None] * (1 - esc[..., None] * np.array([0.0, 0.03, 0.02]))
    T = T * (1 + 0.50 * (cla * (1 - 0.6 * esc))[..., None] * np.array([0.98, 1.0, 1.02]))
    zona = np.clip((ruido_p(ny, nx, 3, 6, 422, 3) - 0.46) * 4.0, 0.02, 1)
    pm = pedra.pintas(ny, nx, MP, 16.0, (0.006, 0.030), 423, zona)
    T = T * (1 - 0.6 * pm[..., None]) + np.array([1.55, 1.57, 1.52]) * 0.6 * pm[..., None]
    _C.update(T=T, rr=rr, forca=0.75 + 0.5 * ruido_p(ny, nx, 12, 24, 424, 2), cal=np.clip((ruido_p(ny, nx, 7, 14, 425, 2) - 0.60) * 7, 0, 1), k=T.reshape(-1, 3).mean(0), nx=nx, ny=ny)
    return _C


def _compor(j, tom, y=None, x=None):
    c = _campos()
    s = (slice(None), slice(None)) if y is None else np.ix_(y, x)
    j = ndi.gaussian_filter(j, 0.6, mode="nearest") * c["forca"][s]
    T = c["T"][s] * tom[..., None]
    T = T * (1 - 0.46 * j * (1 - c["cal"][s]))[..., None] * (1 + 0.30 * j * c["cal"][s])[..., None]       # aqui e ali a argamassa é clara
    rel = np.clip(ndi.gaussian_filter(c["rr"][s] * 0.6 - 0.5 * j, 0.7, mode="nearest"), -0.6, 0.4) + 0.6      # escala fixa nas duas imagens
    return srgb(T / c["k"] * 0.50).astype(np.float32), rel.astype(np.float32)


def corrida():
    """A imagem dos panos, periódica: 8 x 4 m, com as juntas de assentamento nas cotas múltiplas de 44,4 cm."""
    c = _campos()
    nx, ny = c["nx"], c["ny"]
    r = np.random.default_rng(431)
    j, tom = np.zeros((ny, nx)), np.ones((ny, nx))
    for i in range(9):
        y0, y1 = int(round(i * ny / 9)), int(round((i + 1) * ny / 9))
        cs = r.uniform(0.62, 1.15, 9)
        x = np.sort(((np.cumsum(cs * MX / cs.sum()) + r.uniform(0, MX)) * MP).astype(int) % nx)
        if i * FIADA >= Z0 % MY - 0.01:           # ao lado das aduelas não fica uma lasca de pedra entre duas juntas a prumo
            w = DEGRAUS[int(round(i - Z0 % MY / FIADA))]
            x = x[[min(abs((v / MP - U0 - sg * w + MX / 2) % MX - MX / 2) for sg in (-1, 1)) > 0.36 for v in x]]
        for a, d in zip(x, np.roll(x, -1)):
            s = np.arange(a, d if d > a else d + nx) % nx
            tom[y0:y1, s] = math.exp(r.normal(0, 0.075))
            j[y0:y1, [a, (a + 1) % nx]] = 1
        j[[(y0 - 1) % ny, y0]] = 1
    return _compor(j, tom)


def dentro_arco(s, z):
    """Meia largura do conjunto das aduelas à cota z."""
    return np.asarray(DEGRAUS)[np.clip(((np.asarray(z) - Z0) / FIADA).astype(int), 0, len(DEGRAUS) - 1)]


def arco(u0, zn, r):
    """O recorte à volta do arco: u0 = posição do eixo na imagem corrida, zn = cota da nascença, r = raio."""
    c = _campos()
    n, m = int(round(W * MP)), int(round((Z1 - Z0) * MP))
    x = np.round((np.arange(n) + 0.5) + (u0 - W / 2) * MP - 0.5).astype(int) % c["nx"]
    y = np.round(Z0 % MY * MP).astype(int) + np.arange(m)                      # a linha 0 das imagens é a de baixo
    s, z = np.meshgrid((np.arange(n) + 0.5) / MP - W / 2, Z0 + (np.arange(m) + 0.5) / MP)
    R, t = np.hypot(s, z - zn), np.arctan2(z - zn, s)
    k = np.clip(np.floor(t / (math.pi / N_ADU)), 0, N_ADU - 1).astype(int)
    lado = np.minimum(k, N_ADU - 1 - k)                       # simétrico
    px = 1.05 / MP
    dentro = np.abs(s) <= dentro_arco(s, z)
    j = np.zeros((m, n))
    for i in range(1, N_ADU):
        a = math.pi * i / N_ADU
        j[(np.abs(-s * math.sin(a) + (z - zn) * math.cos(a)) < px) & (s * math.cos(a) + (z - zn) * math.sin(a) > 0)] = 1
    # as compridas são de duas pedras
    corte = np.array([9.0, 0.52, 9.0, 0.64, 9.0, 0.56, 0.80, 0.50, 0.66])[lado]
    j[np.abs(R - r - corte) < px] = 1
    tom = np.exp(np.random.default_rng(433).normal(0, 0.075, (N_ADU, 2)))[k, (R > r + corte).astype(int)]
    borda = dentro & ~ndi.binary_erosion(np.pad(dentro, 3), iterations=2, structure=np.ones((3, 3)))[3:-3, 3:-3]
    j[borda] = 1
    return _compor(j, tom, y % c["ny"], x)
