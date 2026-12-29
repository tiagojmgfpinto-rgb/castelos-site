"""Paço dos Duques (1.0): texturas próprias. Silharia (16 m por imagem, com as escorrências negras a descer do coroamento),
alvenaria grossa de pedra solta com junta larga, tijolo das chaminés e granito liso das peças de cantaria.

A linha 0 de cada imagem é o fundo (v = 0): v cresce com a cota.
"""
import numpy as np
from kit.silhares import textura_silhares
from scipy import ndimage as ndi

LADO_SILHARIA = 16.0  # m por imagem: do chão ao parapeito, para as escorrências caírem de cima
LADO_ALVENARIA = 6.0


def _ruido1(n, k, r):
    """Ruído periódico suave a uma dimensão, com k nós, entre 0 e 1."""
    a = r.random(k)
    x = np.arange(n) / n * k
    i = x.astype(int)
    f = x - i
    f = f * f * (3 - 2 * f)
    return a[i % k] * (1 - f) + a[(i + 1) % k] * f


def _ruido2(n, k, semente, oit=3):
    """Ruído periódico a duas dimensões (média 0,5)."""
    r = np.random.default_rng(semente)
    t, s, p = np.zeros((n, n)), 0.0, 1.0
    for o in range(oit):
        kk = k * 2 ** o
        g = np.pad(r.random((kk, kk)), ((0, 1), (0, 1)), mode="wrap")
        c = np.arange(n) / n * kk
        t += p * ndi.map_coordinates(g, np.meshgrid(c, c, indexing="ij"), order=1)
        s += p
        p *= 0.5
    return t / s


def silharia(cor, n=2048, semente=62):
    """Silhares de 0,3–0,48 m de alto e 0,35–1,2 m de comprido, pedra a pedra em cinzento-dourado, ocre e cinzento frio
    (094, 123, 125), com junta clara estreita e escorrências escuras a descer do parapeito."""
    pal = [((1.0, 1.0, 1.0), 0.50), ((1.03, 0.98, 0.89), 0.20), ((0.97, 0.98, 0.98), 0.14), ((0.87, 0.86, 0.82), 0.12), ((1.02, 0.94, 0.86), 0.04)]
    t, a = textura_silhares(n=n, metros=LADO_SILHARIA, fiada=(0.30, 0.48), comp=(0.38, 1.15), cor=cor, desvio=0.11, paleta=pal,
                            junta_m=0.018, junta_cor=(0.80, 0.77, 0.69), liquen=0.06, liquen_cor=(0.42, 0.42, 0.37), oxido=0.04,
                            escorrencias=0.0, irregular=0.10, grao=0.6, gasto_m=0.03, semente=semente)
    r = np.random.default_rng(semente + 7)
    fundo = (1 - np.arange(n) / n)[:, None] * LADO_SILHARIA  # m abaixo do parapeito
    fino, largo = _ruido1(n, 60, r), _ruido1(n, 9, r)
    forca = np.clip((0.65 * fino + 0.55 * largo - 0.55) / 0.35, 0, 1)
    comp = 0.5 + 6.0 * forca * (0.4 + 0.6 * _ruido1(n, 25, r))
    m = np.clip(1.1 - fundo / comp, 0, 1) * (0.25 + 0.75 * forca)
    m = np.maximum(m, 0.40 * np.clip(1 - fundo / 1.6, 0, 1))      # faixa suja debaixo das ameias
    m = m * (0.65 + 0.7 * _ruido2(n, 40, semente + 8))
    t = t * (1 - 0.50 * np.clip(m, 0, 1))[..., None] ** np.array([1.0, 0.98, 1.0])
    # manchas largas de tempo
    t = t * ((0.84 + 0.26 * _ruido2(n, 5, semente + 9)) * (0.86 + 0.26 * _ruido2(n, 48, semente + 10, 4)))[..., None]
    return np.clip(t, 0, 1), a


def alvenaria(cor, n=1536, semente=82):
    """Alvenaria grossa (125, 123): pedra de 0,2–0,5 m mal esquadrada, em fiadas que ondulam e se perdem, com junta clara de
    2–4 cm."""
    pal = [((1.0, 1.0, 1.0), 0.5), ((1.03, 0.97, 0.87), 0.2), ((0.95, 0.97, 0.98), 0.16), ((0.84, 0.82, 0.78), 0.14)]
    return textura_silhares(n=n, metros=LADO_ALVENARIA, fiada=(0.19, 0.36), comp=(0.22, 0.62), cor=cor, desvio=0.18, paleta=pal,
                            junta_m=0.030, junta_cor=tuple(min(1.0, c * 1.03) for c in cor), liquen=0.05, liquen_cor=(0.36, 0.36, 0.31),
                            oxido=0.05, escorrencias=0.15, irregular=0.42, grao=0.8, gasto_m=0.055, semente=semente)


def tijolo(n=512, fiadas=12, semente=81):
    """Tijolo das chaminés (131, 095, 097): 1 m por imagem na vertical, uma volta em três imagens; fiadas de c. 8 cm
    com a junta funda, em sombra."""
    r = np.random.default_rng(semente)
    yy, xx = np.mgrid[0:n, 0:n] / n
    f = np.floor(yy * fiadas).astype(int)
    fy = yy * fiadas - f
    por = 4
    t = (xx * por + r.uniform(0, 1, fiadas)[f]) % por
    k = np.floor(t).astype(int)
    fx = t - k
    tom = np.exp(r.normal(0, 0.10, (fiadas, por)))[f, k]
    quente = r.random((fiadas, por))[f, k]
    jy = np.clip(1 - np.minimum(fy, 1 - fy) / 0.15, 0, 1)
    jx = np.clip(1 - np.minimum(fx, 1 - fx) / 0.03, 0, 1) * 0.6
    junta = np.maximum(jy, jx)
    cor = np.where(quente[..., None] > 0.25, np.array([0.95, 0.63, 0.50]), np.array([0.97, 0.73, 0.60])) * tom[..., None]
    sombra = 1 - 0.45 * np.clip((fy - 0.62) / 0.15, 0, 1)   # sombra do tijolo de cima
    tex = cor * sombra[..., None] * (1 - junta[..., None]) + np.array([0.44, 0.32, 0.26]) * junta[..., None]
    tex = tex * (0.88 + 0.24 * _ruido2(n, 32, semente + 1))[..., None]
    return np.clip(tex, 0, 1), 1 - junta + 0.1 * _ruido2(n, 32, semente + 1)


def lajes(n=1024, semente=84):
    """Lajeado do pátio (097): lajes grandes de granito cinzento em fiadas de 0,5–0,7 m, junta escura."""
    return textura_silhares(n=n, metros=6.0, fiada=(0.50, 0.72), comp=(0.7, 1.5), cor=(0.66, 0.65, 0.62), desvio=0.08,
                            junta_m=0.018, junta_cor=(0.42, 0.41, 0.39), liquen=0.05, liquen_cor=(0.80, 0.80, 0.76), oxido=0.0,
                            escorrencias=0.0, irregular=0.0, grao=0.8, semente=semente)
