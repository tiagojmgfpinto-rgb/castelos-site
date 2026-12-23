"""Imagens dos materiais: fotos da Poly Haven (kit.fotos) recoloridas com a cor medida e desenhos periódicos (tijoleira, lajes,
ardósia, cortinas, mar). Cada função devolve (cor sRGB, altura); as imagens guardam-se em saida/cache para as iterações."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from kit import fotos, solo

CACHE = Path(__file__).resolve().parents[1] / "saida" / "cache"
USADAS = set()


def hexa(h):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])


def _guardar(f):
    """Guarda o resultado em disco (a chave inclui os argumentos e o texto deste ficheiro)."""
    def g(*a, **k):
        import inspect
        ch = hashlib.md5((f.__name__ + inspect.getsource(f) + repr(a) + json.dumps(k, sort_keys=True, default=str)).encode()).hexdigest()
        p = CACHE / f"{ch}.npz"
        if p.exists():
            z = np.load(p)
            fotos.USADAS.update(str(t) for t in z["ids"])
            return z["c"].astype(float) / 255, z["a"].astype(float)
        antes = set(fotos.USADAS)
        fotos.USADAS.clear()
        c, alt = f(*a, **k)
        ids = sorted(fotos.USADAS)
        fotos.USADAS.update(antes)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(p, c=(np.clip(c, 0, 1) * 255 + .5).astype(np.uint8), a=np.asarray(alt, np.float32), ids=np.array(ids, dtype=str))
        return np.clip(c, 0, 1), alt
    return g


def pf(n, cel, sem, oit=4):
    """Ruído fractal periódico (0 a 1), com `cel` células por lado na oitava maior."""
    s = np.zeros((n, n))
    for o in range(oit):
        g = np.random.default_rng(sem + o).random((cel * 2 ** o,) * 2)
        s += .5 ** o * ndi.zoom(g, n / g.shape[0], order=3, mode="grid-wrap", grid_mode=True)
    return s / (2 - .5 ** (oit - 1))


def media(t, cor):
    """Acerta a média (linear) da imagem à cor dada."""
    L = np.clip(t, 0, 1) ** 2.2
    for _ in range(3):
        L = np.clip(L * (np.asarray(cor) ** 2.2 / L.reshape(-1, 3).mean(0)), 0, 1)
    return L ** (1 / 2.2)


@_guardar
def foto(tid, cor, n=512, metros=4.0, **k):
    t, a = fotos.textura_foto(tid, n=n, metros=metros, cor=tuple(hexa(cor)), **k)
    return media(t, hexa(cor)), a


@_guardar
def pano(cor, n=2048, metros=12.0, liquen=.46, sem=5):
    """Pano de alvenaria argamassada das fotos 43, 46 e 47: fundo castanho-azeitona escuro, crosta de líquen e cal creme em pintas e
    recortes de 5 a 40 cm, zonas mais limpas e mais sujas, escorrências a pique. Sem manchas grandes de bordo liso."""
    t, a = foto("plastered_stone_wall", cor, n, metros, metros_foto=2.4, contraste=.95, saturacao=.6, variacao=.10, mosaico=2.0, mosaico_borda=.4, semente=sem)
    r, ra = foto("rustic_stone_wall", cor, n, metros, metros_foto=2.4, contraste=.8, saturacao=.5, variacao=0, mosaico=2.0, mosaico_borda=.4, semente=sem + 3)

    def nr(v):
        return (v - v.mean()) / v.std()
    mix = np.clip(nr(pf(n, 9, sem + 20, 6)) * 1.5 + .5, 0, 1)[..., None]
    t = t * (1 - mix) + r * mix
    a = a * (1 - mix[..., 0]) + ra * mix[..., 0]
    grao = nr(a - ndi.gaussian_filter(a, n / metros * .12, mode="wrap"))
    L = t ** 2.2
    lum = L.mean(-1, keepdims=True) / L.mean()
    fio = nr(ndi.gaussian_filter1d(pf(n, 40, sem + 31, 4), n / metros * .5, axis=0, mode="wrap"))
    zona = nr(pf(n, 4, sem + 41, 3))
    fino, medio = nr(pf(n, 150, sem + 11, 3)), nr(pf(n, 44, sem + 12, 4))
    esc = hexa("#6d6250") ** 2.2 * lum ** 1.1 * (1 + .16 * nr(pf(n, 30, sem + 61, 4)) + .10 * fio)[..., None]
    # castanho-azeitona e negro nas zonas húmidas
    neg = np.clip(.5 * nr(pf(n, 18, sem + 71, 5)) - .3 * zona - .25 + .25 * fio, 0, 1)[..., None]
    esc = esc * (1 - neg * np.array([.45, .47, .55]))
    cl = hexa("#c0b79f") ** 2.2 * (.75 + .25 * lum) * (1 + .10 * medio)[..., None]
    m = .30 * nr(pf(n, 420, sem + 13, 2)) + .62 * fino + .48 * medio + .22 * zona + .34 * grao + .24 * fio
    ml = np.clip((m - np.quantile(m, 1 - liquen)) / 1.25 + .45, 0, 1)[..., None] ** 1.2 * .68
    L = np.clip(esc, 0, 1) * (1 - ml) + cl * ml
    y = nr(pf(n, 70, sem + 51, 3))
    L = L * (1 - np.clip((y - 2.1) / .5, 0, 1)[..., None] * .45 * np.array([0, .25, .75]))
    return media(np.clip(L, 0, 1) ** (1 / 2.2), hexa(cor)), a


@_guardar
def ladrilho(cor, n=1024, metros=4.0, comp=.2, larg=.1, junta=.005, tom=.12, matiz=.03, manchas=.12, cor_junta="#4a3d3e", aparelho=.5, sem=3, erva=0.0,
             misturar=(), aleatorio=0.0):
    """Ladrilhos ou lajes iguais em fiadas: `aparelho` = desencontro entre fiadas; `misturar` = outras cores ao acaso, com o seu peso."""
    r = np.random.default_rng(sem)
    linhas, col = max(1, round(metros / larg)), max(1, round(metros / comp))
    y, x = np.mgrid[0:n, 0:n] + .5
    fl = np.floor(y / n * linhas).astype(int)
    des = np.arange(linhas) * aparelho + (r.uniform(-aleatorio, aleatorio, linhas) if aleatorio else 0)
    xx = (x / n * col + des[fl]) % col
    cl = np.floor(xx).astype(int) % col
    fx, fy = xx - np.floor(xx), y / n * linhas - fl
    d = np.minimum(np.minimum(fx, 1 - fx) * metros / col, np.minimum(fy, 1 - fy) * metros / linhas)
    base = np.array([hexa(cor)] + [hexa(c) for c, _ in misturar])
    pesos = np.array([1 - sum(p for _, p in misturar)] + [p for _, p in misturar])
    esc = r.choice(len(base), size=(linhas, col), p=pesos)
    C = base[esc] * np.exp(r.normal(0, tom, (linhas, col)))[..., None] * (1 + r.normal(0, matiz, (linhas, col, 3)))
    t = C[fl, cl]
    t = t * (1 + manchas * 2 * (pf(n, 3, sem + 1, 5) - .5) + .10 * (pf(n, 90, sem + 2, 2) - .5) * 2)[..., None]
    j = np.clip((d - junta / 2) / (metros / n) + .5, 0, 1)
    cj = hexa(cor_junta)
    if erva:
        v = pf(n, 8, sem + 7, 4)
        cj = np.where((v > np.quantile(v, 1 - erva))[..., None], hexa("#59662f"), cj)
    t = t * j[..., None] + cj * (1 - j[..., None])
    alt = np.clip(d / .012, 0, 1) * .6 + .1 * pf(n, 60, sem + 5, 3)
    return media(t, hexa(cor)) if not misturar else np.clip(t, 0, 1), alt


@_guardar
def chao(nome, cor, n=1024, metros=8.0, semente=7, contraste=1.0):
    t, a = getattr(solo, f"textura_{nome}")(n=n, metros=metros, semente=semente)
    t = 1 + (t - 1) * contraste
    return media(np.clip(t * hexa(cor), 0, 1), hexa(cor)), a


@_guardar
def cortina(vidro="#4f5f60", pano_="#a9b0a4", n=512, metros=2.0, sem=9, abre=.35):
    """Vidro com cortina clara de pregas por trás; `abre` = parte sem cortina."""
    x = np.arange(n) / n
    r = np.random.default_rng(sem)
    f = sum(np.sin(2 * np.pi * (k * x + r.random())) / (1 + abs(k - 13)) for k in range(7, 26))
    f = (f - f.min()) / np.ptp(f)
    q = ndi.gaussian_filter1d(r.random(n), n * .06, mode="wrap")
    c = ndi.gaussian_filter1d((q > np.quantile(q, abre)).astype(float), n * .012, mode="wrap")
    lin = hexa(vidro) * (1 - c)[:, None] * .75 + (hexa(pano_) * (.62 + .45 * f)[:, None]) * c[:, None]
    g = np.linspace(.92, 1.08, n)[:, None, None]
    return np.clip(np.tile(lin[None], (n, 1, 1)) * g, 0, 1), np.zeros((n, n))


@_guardar
def ondas(n=512, sem=4):
    """Relevo do mar: ondas curtas cruzadas."""
    r = np.random.default_rng(sem)
    y, x = np.mgrid[0:n, 0:n] / n
    a = np.zeros((n, n))
    for _ in range(46):
        k = r.uniform(3, 22)
        d = r.normal(.6, .55)
        kx, ky = round(k * np.cos(d)), round(k * np.sin(d))
        if kx or ky:
            a += np.sin(2 * np.pi * (kx * x + ky * y + r.random())) / (1 + (kx * kx + ky * ky) ** .5 * .28)
    a = np.sign(a) * np.abs(a) ** 1.2
    return np.repeat((a - a.min())[..., None] / np.ptp(a), 3, 2), a / np.abs(a).max()
