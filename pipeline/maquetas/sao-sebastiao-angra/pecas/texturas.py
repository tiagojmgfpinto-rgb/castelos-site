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


def pfr(h, w, cy, cx, sem, oit=4):
    """Ruído fractal periódico numa imagem h x w, com cy x cx células na oitava maior; média 0 e desvio 1."""
    s = np.zeros((h, w))
    for o in range(oit):
        g = np.random.default_rng(sem + o).random((cy * 2 ** o, cx * 2 ** o))
        s += .5 ** o * ndi.zoom(g, (h / g.shape[0], w / g.shape[1]), order=3 if g.shape[0] < h // 12 else 1, mode="grid-wrap", grid_mode=True)
    return (s - s.mean()) / s.std()


def _pedras(h, w, alto, comp, sem, pa=.27, pc=.36):
    """Alvenaria irregular: em cada pixel, a pedra mais próxima (id) e a distância (m) à junta. Fiadas tortas, pedras de tamanhos desiguais."""
    from scipy.spatial import cKDTree
    r = np.random.default_rng(sem)
    lin, col = round(alto / pa), round(comp / pc)
    i, j = np.mgrid[0:lin, 0:col]
    x = ((j + .5 * (i % 2) + r.uniform(-.36, .36, i.shape)) * comp / col).ravel()
    y = ((i + .5 + r.uniform(-.30, .30, i.shape)) * alto / lin).ravel()
    fica = r.random(len(x)) > .16                 # onde falta uma, as vizinhas são maiores
    x, y = x[fica], y[fica]
    n0, e = len(x), pa / pc
    X = np.concatenate([x + a * comp for a in (-1, 0, 1) for _ in range(3)])
    Y = np.concatenate([y + b * alto for _ in range(3) for b in (-1, 0, 1)])
    t = cKDTree(np.column_stack([X * e, Y]))
    gx, gy = np.meshgrid((np.arange(w) + .5) / w * comp, (np.arange(h) + .5) / h * alto)
    k = comp / w
    gx += (.045 * pfr(h, w, int(alto * 2.2), int(comp * 2.2), sem + 1, 3) + .010 * pfr(h, w, int(alto * 14), int(comp * 14), sem + 2, 2))
    gy += (.030 * pfr(h, w, int(alto * 2.2), int(comp * 2.2), sem + 5, 3) + .010 * pfr(h, w, int(alto * 14), int(comp * 14), sem + 6, 2))
    d, q = t.query(np.column_stack([gx.ravel() * e, gy.ravel()]), k=2, workers=-1)
    P = t.data[q]
    ent = np.linalg.norm(P[:, 0] - P[:, 1], axis=1)
    dist = (d[:, 1] ** 2 - d[:, 0] ** 2) / (2 * ent)          # distância à mediatriz: a junta
    return (q[:, 0] % n0).reshape(h, w), dist.reshape(h, w), n0


@_guardar
def pano(cor, n=2048, alto=10.0, sem=5, reboco=0.0, limpo=0.0, cal=0.0):
    """Pano das fotos 43, 44, 46 e 47 (2 n x n px = 20 x 10 m): alvenaria de basalto castanho-azeitona, com a argamassa clara a
    cobrir mais ou menos as pedras conforme a zona, líquen em pintas de 2 a 20 cm e escorrências a pique."""
    h, w, comp = n, 2 * n, 2 * alto
    px = alto / h
    ru = lambda met, s, oit=3, asp=1.0: pfr(h, w, max(1, round(alto / met * 1 / asp)), max(1, round(comp / met)), sem + s, oit)  # noqa: E731
    ident, d, n0 = _pedras(h, w, alto, comp, sem)
    r = np.random.default_rng(sem + 9)
    f, fa = foto("rock_face", cor, n, alto, metros_foto=2.5, contraste=1.0, saturacao=.3, variacao=0, mosaico=2.5, mosaico_borda=.5, semente=sem)
    p, pa_ = foto("plastered_stone_wall", cor, n, alto, metros_foto=2.5, contraste=1.0, saturacao=.3, variacao=0, mosaico=2.5, mosaico_borda=.5, semente=sem + 3)

    def grao(t):
        L = (t ** 2.2).mean(-1)
        L = np.concatenate([L, np.roll(L, n // 2, 0)], 1)         # as duas metades não ficam iguais
        return L / ndi.gaussian_filter(L, .25 / px, mode="wrap")
    gf, gp = np.clip(grao(f), .35, 2.0), np.clip(grao(p), .5, 1.6)
    zona, medio, fino, pinta, po = ru(6.7, 11, 2), ru(1.5, 21, 4), ru(.30, 31, 3), ru(.11, 41, 3), ru(.035, 51, 2)
    fio = pfr(h, w, 5, round(comp / .16), sem + 61, 2)                 # escorrências compridas
    fio2 = pfr(h, w, 12, round(comp / .05), sem + 71, 2)
    # pedra: cada uma com o seu tom
    tons = np.array([hexa(c) ** 2.2 for c in ("#6f6654", "#5f5747", "#7a705d", "#585042", "#746a56", "#6a614f")])
    C = tons[r.integers(len(tons), size=n0)] * np.exp(r.normal(0, .13, n0))[:, None]
    L = C[ident] * (gf ** 1.25 * (1 + .13 * fino + .10 * po + .07 * pinta))[..., None]
    # argamassa e reboco velho: fina nas juntas, larga até tapar as pedras nas zonas menos gastas
    larg = .016 + .034 * np.clip(.55 + .55 * zona + .38 * medio + .35 * fio + .4 * fino + reboco, 0, None)
    cheia = np.clip((larg - .020) / .035, 0, 1)                         # 0: junta comida e suja; 1: argamassa a cobrir
    larg = larg * np.exp(r.normal(0, .45, n0))[ident]
    m = np.clip((larg - d + .010 * pinta + .008 * po) / .026 + .5, 0, 1)
    arg = (hexa("#7a705f") ** 2.2 * (1 - cheia[..., None]) + hexa("#968c76") ** 2.2 * cheia[..., None]) * (gp * (1 + .07 * medio + .06 * fino + .05 * po))[..., None]
    L = L * (1 - m[..., None]) + arg * m[..., None]
    # crosta escura (musgo seco) nas zonas húmidas
    neg = ndi.gaussian_filter(np.clip(.16 * medio - .25 * zona + .35 * fio + .30 * fino - .30 - limpo, 0, 1), .03 / px, mode="wrap")
    L = L * (1 - neg[..., None] * np.array([.42, .44, .55]))
    # cal e líquen branco (foto 43): crosta quase branca sobre a argamassa, de bordo rasgado; o meio das pedras fica à vista
    if cal:
        k = .15 * zona + .22 * medio + .60 * fino + .55 * pinta + .35 * po + .40 * fio2 + 2.4 * (m - .75)
        k = np.clip((k - np.quantile(k, 1 - cal * 1.25)) / .95, 0, 1)
        k = (.35 * k + .65 * ndi.gaussian_filter(k, .035 / px, mode="wrap"))[..., None] * .95          # bordo esbatido em 5 a 10 cm
        L = L * (1 - k) + (hexa("#e4ded0") ** 2.2 * (gp ** .6 * (1 + .05 * po))[..., None]) * k
    # líquen: pintas com bordo quebrado, mais juntas onde há argamassa
    li = pinta + .55 * po + .45 * medio + .35 * fino + .25 * zona + .5 * m
    a = ndi.gaussian_filter(np.clip((li - 1.7) / .7, 0, 1), .02 / px, mode="wrap") * .45
    a = np.maximum(a, np.clip((po + .9 * pinta + .5 * fino + .25 * medio - 1.05) / .6, 0, 1) * .34)     # salpicado fino por todo o pano
    cl = hexa("#bdb5a2") ** 2.2 * (1 + .08 * po + .05 * fino)[..., None]
    L = L * (1 - a[..., None]) + cl * a[..., None]
    # pintas miúdas e nítidas, em colónias
    col = .20 * medio + .40 * fino + .12 * zona + .35 * (m - .5)
    for met, lim, forca, sm in ((.05, 1.20, .58, 81), (.10, 1.70, .50, 83), (.025, 1.15, .50, 85)):
        s = np.clip((ru(met, sm, 2) + col - lim) / .30, 0, 1) * forca
        L = L * (1 - s[..., None]) + (hexa("#c2bcaf") ** 2.2 * (1 + .10 * po)[..., None]) * s[..., None]
    am = np.clip((ru(.09, 91, 3) + .5 * ru(1.1, 95, 2) - 2.0) / .5, 0, 1)[..., None] * .5       # líquen ferrugem
    L = L * (1 - am * np.array([.0, .28, .75]))
    # escorrências: riscas estreitas mais escuras e algumas claras (cal lavada)
    L = L * (1 - .20 * np.clip(fio + .4 * fio2 - .5, 0, 1.6) / 1.6 * 1.4 + .07 * np.clip(-fio - .8, 0, 1))[..., None]
    alt = .5 * np.clip(d / .05, 0, 1) * (1 - m) + .30 * m + .10 * (gf - 1) * (1 - m) + .05 * a + .02 * po
    return media(np.clip(L, 0, 1) ** (1 / 2.2), hexa(cor)), ndi.gaussian_filter(alt, .8, mode="wrap")


def _riscas(h, w, larg, alto, passo, sem, comp=5):
    """Riscas a pique de `passo` metros de largura, quebradas ao longo da altura (média 0, desvio 1)."""
    return pfr(h, w, max(1, round(alto / comp)), round(larg / passo), sem, 2)


def _reboco_base(h, w, larg, alto, sem):
    ru = lambda met, s, oit=3: pfr(h, w, max(1, round(alto / met)), max(1, round(larg / met)), sem + s, oit)  # noqa: E731
    return ru, ru(4.5, 1), ru(1.2, 11, 4), ru(.25, 21), ru(.06, 31, 2)


@_guardar
def painel_sul(cor, h=900, w=1024, larg=16.6, alto=14.6, sem=310):
    """Pano sul da muralha do mar (z de 10,6 para cima): reboco liso castanho-rosado, com filetes claros tortos onde a pele estalou, juntas
    fracas da cofragem, sujidade que escorre do cordão e ferrugem por baixo de alguns furos."""
    ru, zona, medio, fino, po = _reboco_base(h, w, larg, alto, sem)
    y = (h - np.arange(h)[:, None] - .5) / h * alto                    # metros a contar de baixo
    x = (np.arange(w)[None] + .5) / w * larg
    L = hexa(cor)[None, None] ** 2.2 * np.exp(.10 * zona + .10 * medio + .05 * fino + .04 * po)[..., None]
    curta, fina = _riscas(h, w, larg, alto, .45, sem + 41, 1.3), _riscas(h, w, larg, alto, .13, sem + 43, 1.0)
    comp = _riscas(h, w, larg, alto, .30, sem + 47, 6)
    # cada betonagem tem 1,32 m de alto e o seu tom; as manchas quebram-se na junta
    camada = np.floor((y - 1.25 + .02 * medio) / 1.32).astype(int) - (-1)
    L = L * np.exp(np.random.default_rng(sem + 2).normal(0, .07, 14)[np.clip(camada, 0, 13)] + .06 * comp)[..., None]
    alt_ = np.clip((y - (alto - 6.5)) / 5.5, 0, 1)
    escuro = np.clip((.55 * medio + .35 * zona + .55 * curta + .35 * fina + .8 * alt_ - .45) / .8, 0, 1) * .80
    L = L * (1 - escuro[..., None]) + hexa("#5c4a43") ** 2.2 * escuro[..., None]
    # chapadas claras de bordo rasgado, onde a pele caiu, e a linha clara das juntas
    m2 = ru(1.6, 51, 5)
    chapa = np.clip((m2 + .45 * fino + .30 * curta - .95) / .20, 0, 1) * np.clip(.62 + .2 * fina, .2, .85)
    junta, sujo = np.zeros((h, w)), np.zeros((h, w))
    for z0 in np.arange(1.25, alto, 1.32):
        d = y - z0 - .03 * medio - .02 * fino
        junta = np.maximum(junta, np.clip(1 - np.abs(d) / .035, 0, 1) * np.clip(.25 + .6 * pfr(h, w, 6, 7, sem + 61, 3), 0, 1))
        sujo = np.maximum(sujo, np.clip(1 - np.abs(d + .03) / .03, 0, 1) * np.clip(.35 - .6 * pfr(h, w, 6, 7, sem + 61, 3), 0, 1))
    L = L * (1 - .45 * sujo)[..., None]
    claro = np.clip(np.maximum(chapa, .55 * junta), 0, .8)[..., None]
    L = L * (1 - claro) + hexa("#b9a895") ** 2.2 * np.exp(.07 * fino + .05 * po)[..., None] * claro
    # ferrugem e água por baixo dos furos
    r = np.random.default_rng(sem)
    from .mar import FUROS_AGUA, NERVURAS
    for s, z in FUROS_AGUA:
        a, b, c = r.uniform(.05, .10), r.uniform(1.2, 4.0), r.uniform(.25, .60)
        dy = (z - 10.6) - y
        k = np.exp(-((x - (s - NERVURAS[1][1]) - .04 * medio) / (a * (1 + .25 * np.clip(dy, 0, 9)))) ** 2) * (dy > 0) * np.clip(1 - dy / b, 0, 1) * c
        L = L * (1 - k[..., None] * np.array([.55, .75, .85]))
    L = L * (1 - np.clip(1 - y / 1.9 + .25 * medio, 0, 1)[..., None] * .22)          # pé húmido
    return media(np.clip(L, 0, 1) ** (1 / 2.2), hexa(cor)), .10 * medio + .10 * fino + .05 * po + .6 * claro[..., 0]


@_guardar
def painel_meio(cor, h=900, w=1024, larg=17.7, alto=14.6, sem=350):
    """Pano do meio: reboco escurecido pelo musgo seco, com riscas a pique, uma faixa clara de líquen ao longo do tubo e outra a sul."""
    from .mar import NERVURAS, TUBO
    ru, zona, medio, fino, po = _reboco_base(h, w, larg, alto, sem)
    y = (h - np.arange(h)[:, None] - .5) / h * alto
    x = (np.arange(w)[None] + .5) / w * larg + NERVURAS[0][1]
    ri, rf = _riscas(h, w, larg, alto, 1.1, sem + 41, 7), _riscas(h, w, larg, alto, .20, sem + 43, 3)
    L = hexa(cor)[None, None] ** 2.2 * np.exp(.13 * zona + .13 * medio + .20 * ri + .13 * rf + .06 * fino + .05 * po)[..., None]
    g = lambda c, l: np.exp(-((x - c - .12 * medio - .1 * ri) / l) ** 2)  # noqa: E731
    k = np.clip(.85 * g(TUBO + .75, .75) * np.clip(.45 + .5 * (1 - y / alto) + .25 * fino, 0, 1) + .55 * g(15.7, .9) * np.clip((y - 4) / 6 + .2 * medio, 0, 1) + .35 * g(TUBO - .35, .25)
                + .40 * np.clip(rf - 1.25, 0, 1), 0, .85)[..., None]
    L = L * (1 - k) + hexa("#a1977a") ** 2.2 * np.exp(.08 * fino + .06 * po)[..., None] * k
    L = L * (1 - .30 * np.clip((TUBO - .5 - x) / .5, 0, 1))[..., None]                        # a norte do tubo o pano é mais escuro
    m = np.clip((zona + .6 * medio + .5 * ri - .9) / .8, 0, 1)[..., None] * .45                 # manchas quase pretas
    L = L * (1 - m)
    p = np.clip((fino + .8 * po + .3 * medio - 2.0) / .5, 0, 1)[..., None] * .5                  # pintas claras
    L = L * (1 - p) + hexa("#aca48f") ** 2.2 * p
    return media(np.clip(L, 0, 1) ** (1 / 2.2), hexa(cor)), .12 * medio + .14 * fino + .06 * po


@_guardar
def nervura(cor, h=900, w=212, larg=3.4, alto=14.6, sem=390):
    """Nervuras: reboco cinzento com chapadas quase brancas, mais juntas a meia altura e em baixo."""
    ru, zona, medio, fino, po = _reboco_base(h, w, larg, alto, sem)
    y = (h - np.arange(h)[:, None] - .5) / h * alto
    rf = _riscas(h, w, larg, alto, .25, sem + 43, 3)
    L = hexa(cor)[None, None] ** 2.2 * np.exp(.12 * medio + .15 * rf + .07 * fino + .05 * po)[..., None]
    k = np.clip((.9 * zona + .7 * medio + .4 * fino + .5 * np.sin(y * .9 + 1.0) - .05) / .35, 0, 1)[..., None] * .8
    L = L * (1 - k) + hexa("#cdc8bb") ** 2.2 * np.exp(.06 * fino + .06 * po)[..., None] * k
    return media(np.clip(L, 0, 1) ** (1 / 2.2), hexa(cor)), .1 * medio + .12 * fino + .4 * k[..., 0]


@_guardar
def betao_mar(cor, h=256, w=1024, larg=18.0, alto=4.0, sem=420):
    """Base de betão claro: juntas de cofragem a prumo e escorrências escuras que descem da laje."""
    ru, zona, medio, fino, po = _reboco_base(h, w, larg, alto, sem)
    y = (h - np.arange(h)[:, None] - .5) / h * alto
    x = (np.arange(w)[None] + .5) / w * larg
    L = hexa(cor)[None, None] ** 2.2 * np.exp(.07 * medio + .05 * fino + .04 * po)[..., None]
    ri = _riscas(h, w, larg, alto, 1.3, sem + 41, 8)
    L = L * (1 - np.clip(.45 * ri - .25, 0, .55) * np.clip(.4 + y / alto, 0, 1))[..., None]
    j = np.clip(1 - np.abs((x + .75) % 1.5 - .75) / .02, 0, 1)
    L = L * (1 - .25 * j)[..., None]
    return media(np.clip(L, 0, 1) ** (1 / 2.2), hexa(cor)), .1 * medio + .1 * fino - .3 * j


@_guardar
def vista(cor, n=1024, sem=71):
    """Alvenaria miúda da muralha do mar: o pano comum, sem as manchas grandes de claro e escuro (nas fotos do lado do mar lê-se por igual)."""
    c, a = pano("#8d8471", n=n, sem=sem, cal=0)
    L = c ** 2.2
    lum = L.mean(-1, keepdims=True)
    px = 10.0 / n
    for met, k in ((1.1, .8), (.35, .35)):
        b = ndi.gaussian_filter(lum[..., 0], met / px, mode="wrap")[..., None]
        L = L * (b.mean() / b) ** k
    h, w = L.shape[:2]
    L = L * np.exp(.06 * pfr(h, w, 2, 4, sem + 3, 2) + .07 * _riscas(h, w, 20.0, 10.0, .8, sem + 4))[..., None]
    return media(np.clip(L, 0, 1) ** (1 / 2.2), hexa(cor)), a


@_guardar
def merlao(cor, h=512, w=1024, larg=16.0, alto=8.0, sem=470):
    """Reboco dos merlões do mar: liso, com escorrências a pique castanhas e cinzentas e chapadas claras onde a pele caiu."""
    ru, zona, medio, fino, po = _reboco_base(h, w, larg, alto, sem)
    ri, rf = _riscas(h, w, larg, alto, .7, sem + 41, 3), _riscas(h, w, larg, alto, .16, sem + 43, 2)
    L = hexa(cor)[None, None] ** 2.2 * np.exp(.10 * zona + .14 * medio + .19 * ri + .17 * rf + .08 * fino + .04 * po)[..., None]
    k = np.clip((.8 * medio + .6 * ri + .35 * fino - 1.0) / .40, 0, 1)[..., None] * .6
    L = L * (1 - k) + hexa("#b5a791") ** 2.2 * k
    return media(np.clip(L, 0, 1) ** (1 / 2.2), hexa(cor)), .1 * medio + .12 * fino + .05 * po + .2 * k[..., 0]


@_guardar
def escorrido(n=1024, larg=8.0, alto=2.6, sem=17):
    """Sujidade que escorre do cordão e do capeamento: transparente, com riscas a pique que começam no alto e se perdem para baixo."""
    h, w = n // 2, n
    y = (np.arange(h)[:, None] + .5) / h * alto
    a, b, c = (pfr(8, w, 1, round(larg / m), sem + i, 3).mean(0) for i, m in enumerate((.9, .22, .07)))
    a, b, c = ((v - v.mean()) / v.std() for v in (a, b, c))
    comp = np.clip(1.05 + .55 * a + .40 * b, .15, alto - .15)[None]
    f = np.clip(.42 + .30 * b + .22 * c + .20 * a, 0, 1)[None]
    t = f * np.clip(1 - y / comp, 0, 1) ** .8 + .45 * np.exp(-y / .10)
    t = t * (1 + .22 * pfr(h, w, round(alto / .12), round(larg / .12), sem + 9, 3))
    al = np.clip(t * .62, 0, .62) * np.clip((alto - y) / .3, 0, 1)
    cor = np.broadcast_to(hexa("#2f2a21"), (h, w, 3))
    return np.dstack([cor, al]), np.zeros((h, w))


@_guardar
def ceu_no_vidro(claro, n=512, sem=3):
    """Vidro grande do rés-do-chão (foto 28), 4 x 4 m: sala escura com vultos, céu e nuvens refletidos por cima do horizonte."""
    y = 1 - (np.arange(n)[:, None] + .5) / n          # 0 na soleira, 1 na verga
    nuv = pfr(n, n, 6, 3, sem, 5)
    sala = hexa("#30383a") * (1 + .10 * pfr(4, n, 1, 5, sem + 5, 3).mean(0))[None, :, None] * (.80 + .35 * y)[..., None]
    ceu = hexa("#5a8797") * (1 - y[..., None]) + hexa("#41697b") * y[..., None]
    ceu = np.broadcast_to(ceu, (n, n, 3)) + np.clip(nuv - .5 + 2.2 * np.exp(-((y - .38) / .10) ** 2), 0, 1.6)[..., None] * np.array([.17, .15, .13])
    ceu = np.where((y < .27)[..., None], hexa("#2c5870") * (1 + .05 * nuv)[..., None], ceu)       # o mar
    ceu = np.where((y < .16)[..., None], hexa("#2b3f47"), ceu)
    k = claro
    t = sala * (1 - k) + ceu * k
    return np.clip(t, 0, 1), np.zeros((n, n))


@_guardar
def musgo(cor, verde, n=1024, metros=8.0, cobre=.34, sem=23):
    """Terrapleno da bateria (foto 50): lajes escuras gastas, quase sem junta à vista, com musgo em manchas de bordo esfarelado."""
    t, a = foto("rock_01", cor, n, metros, metros_foto=2.6, contraste=.7, saturacao=.3, variacao=.25, mosaico=2.6, mosaico_borda=.4, semente=sem)
    j, ja = ladrilho("#808080", n, metros, comp=1.0, larg=.8, junta=.015, tom=.03, matiz=.0, manchas=0, cor_junta="#6a6a6a", aleatorio=.4, sem=sem)
    L = t ** 2.2 * (j / .5) ** 1.4
    v = pfr(n, n, 5, 5, sem + 1, 6) + .35 * pfr(n, n, 60, 60, sem + 2, 3)
    m = np.clip((v - np.quantile(v, 1 - cobre)) / 1.1, 0, 1)[..., None] ** .7 * .85
    L = L * (1 - m) + hexa(verde) ** 2.2 * (1 + .18 * pfr(n, n, 120, 120, sem + 3, 2))[..., None] * m
    return np.clip(L, 0, 1) ** (1 / 2.2), a * .7 + ja * .3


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
