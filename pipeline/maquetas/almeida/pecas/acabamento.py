"""Acabamento da 0.9: um material por elemento, com a pedra, a cor e as manchas das fotografias.

A silharia das muralhas (F08, F09, F42, F44, G-009) é de fiadas direitas de c. 0,45 m com juntas finas: o desenho das
fiadas é feito aqui, silhar a silhar, e a face de cada um é um pedaço da fotografia stone_brick_wall_001 da Poly Haven
(CC0), a mesma pedra da 0.8. Repetida inteira, como estava, essa fotografia (2,5 m, fiadas desencontradas, uma pedra
branca e buracos pretos) dava traços iguais de 4 em 4 m. A cor média de cada material mede-se nas fotografias
(condicoes.json) e acerta-se na vitrina; a variação larga e o líquen vão na cor por vértice.

`vestir_tudo()` corre no fim, antes do kit.polyhaven: lê a UV "Corrida" das peças varridas e redondas, escreve a UV em
metros nas outras faces e a cor por canto."""
import hashlib
import inspect
import json
import math
from pathlib import Path

import bpy
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from kit import fotos, solo
from kit.materiais import MATS, material
from kit.texturas import fbm, imagem
from kit.geometria import normais

from . import base as b
from .base import K

CACHE = Path(__file__).resolve().parents[1] / "saida" / "cache"
LUM = np.array([0.2126, 0.7152, 0.0722])
lin = lambda c: np.asarray(c, float) ** 2.2
hexa = lambda c: tuple(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))
ESC = 1        # divisor do tamanho das imagens (4 no rascunho)


def guardar(chave, faz):
    """Cor (sRGB 0-1) e relevo de uma imagem, da cache em saida/ ou acabados de fazer."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{hashlib.md5(json.dumps(chave, sort_keys=True).encode()).hexdigest()[:16]}.npz"
    if f.exists():
        d = np.load(f)
        fotos.USADAS.update(d["fotos"].tolist())
        return d["cor"].astype(np.float32) / 255, d["rel"].astype(np.float32) / 65535
    antes = set(fotos.USADAS)
    fotos.USADAS.clear()
    cor, rel = faz()
    usadas = sorted(fotos.USADAS)
    fotos.USADAS.update(antes)
    rel = (rel - rel.min()) / max(np.ptp(rel), 1e-6)
    np.savez_compressed(f, cor=(np.clip(cor, 0, 1) * 255).round().astype(np.uint8), rel=(rel * 65535).astype(np.uint16), fotos=np.array(usadas, dtype=str))
    return cor.astype(np.float32), rel.astype(np.float32)


def ruido_p(n, cel, semente, oit=4):
    """Ruído periódico 0-1 com média 0,5."""
    return solo._pf(n, cel, semente, oit) if hasattr(solo, "_pf") else fotos._fbm_periodico(n, semente, base=cel, oit=oit)


def quantil(m, frac, suave):
    """Máscara 0-1 com a fração `frac` mais alta de m."""
    return np.clip((m - np.quantile(m, 1 - frac)) / suave, 0, 1)


# ---------------------------------------------------------------- silharia

_PEDRAS = {}


def _faces_da_foto(m_px, minimo=(0.42, 0.20)):
    """Recortes sem juntas da fotografia (luminância relativa e relevo), um por pedra grande: a junta é o que está fundo
    no mapa de relevo."""
    k = round(m_px)
    if k in _PEDRAS:
        return _PEDRAS[k]
    fotos.USADAS.add("stone_brick_wall_001")
    lado = int(round(2.5 * m_px))
    c = np.asarray(Image.open(fotos.PASTA / "stone_brick_wall_001_cor.jpg").convert("RGB").resize((lado, lado), Image.LANCZOS), float) / 255
    r = np.asarray(Image.open(fotos.PASTA / "stone_brick_wall_001_relevo.png").convert("L").resize((lado, lado), Image.LANCZOS), float) / 255
    L = lin(c) @ LUM
    crom = lin(c) / np.maximum(L[..., None], 1e-4)
    # (x0, y0, x1, y1) das pedras grandes, lidos na fotografia em frações do lado
    caixas = [(.575, .09, .765, .235), (.225, .215, .455, .315), (.365, .365, .75, .53), (.17, .56, .44, .655), (.475, .565, .645, .72), (.41, .755, .735, .85),
              (.01, .815, .255, .855), (.40, .09, .54, .18), (.70, .565, .93, .645), (.57, .885, .735, .985), (.02, .465, .13, .655), (.36, .885, .54, .985)]
    out = []
    for x0, y0, x1, y1 in caixas:
        s = np.s_[int(y0 * lado):int(y1 * lado), int(x0 * lado):int(x1 * lado)]
        l_ = L[s]
        l_ = np.clip(l_ / np.median(l_), 0.45, 1.9)
        g = r[s] - ndi.gaussian_filter(r[s], 0.10 * m_px, mode="nearest")
        cc = crom[s] / crom[s].reshape(-1, 3).mean(0)
        out.append((l_, g, cc))
    _PEDRAS[k] = out
    return out


def _amostra(q, h, w, r):
    """Um pedaço (80 a 100 %) do recorte, à medida do silhar: esticado, sem repetir nem espelhar."""
    H, W = q[0].shape
    fh, fw = r.uniform(0.8, 1.0, 2)
    y0, x0 = int(r.uniform(0, 1 - fh) * H), int(r.uniform(0, 1 - fw) * W)
    s = np.s_[y0:y0 + int(fh * H), x0:x0 + int(fw * W)]
    f, e = r.random(2) < 0.5
    out = []
    for a in q:
        a = a[s][::-1 if f else 1, ::-1 if e else 1]
        im = lambda c: np.asarray(Image.fromarray(c.astype(np.float32)).resize((w, h), Image.BICUBIC), float)
        out.append(im(a) if a.ndim == 2 else np.stack([im(a[..., k]) for k in range(3)], -1))
    return out


_ROCHA = {}


def _rocha(m_px):
    """Grão do granito rock_01 (1,5 m, periódico), para as pedras maiores do que as da fotografia da parede."""
    k = round(m_px)
    if k not in _ROCHA:
        fotos.USADAS.add("rock_01")
        lado = int(round(1.5 * m_px))
        c = lin(np.asarray(Image.open(fotos.PASTA / "rock_01_cor.jpg").convert("RGB").resize((lado, lado), Image.LANCZOS), float) / 255)
        g = np.asarray(Image.open(fotos.PASTA / "rock_01_relevo.png").convert("L").resize((lado, lado), Image.LANCZOS), float) / 255
        L = c @ LUM
        _ROCHA[k] = L / ndi.gaussian_filter(L, lado / 12, mode="wrap"), g - ndi.gaussian_filter(g, lado / 12, mode="wrap"), c / L[..., None] / (c / L[..., None]).reshape(-1, 3).mean(0)
    return _ROCHA[k]


def silharia(n, fiadas, metros, comp, semente, paleta, desvio=0.13, junta=0.011, cor_junta=0.42, gasto=0.03, grao=0.8, bossa=0.35, sujo=0.25, claro=0.10,
             escorr=0.25, so_prumo=False, torto=0.012):
    """Silhares em fiadas (n x n px = metros x metros, repete sem costura), em cor linear de média c. 0,5."""
    r = np.random.default_rng(semente)
    mp = n / metros
    faces = _faces_da_foto(mp)
    esc = metros / sum(fiadas)
    L, C, R = np.zeros((n, n)), np.ones((n, n, 3)), np.zeros((n, n))
    D = np.full((n, n), 9.0)
    pc, pp = np.array([lin(hexa(p[0])) for p in paleta]), np.array([p[1] for p in paleta], float)
    media = (pc * (pp / pp.sum())[:, None]).sum(0)
    y = 0.0
    for h in fiadas:
        y0, y1 = int(round(y * esc * mp)), int(round((y + h) * esc * mp))
        cs = []
        while sum(cs) < metros:
            cs.append(r.uniform(*comp))
        cs = np.array(cs) * metros / sum(cs)
        x = r.uniform(0, metros)
        for w in cs:
            hh, ww = y1 - y0, int(round((x + w) * mp)) - int(round(x * mp))
            ix = (np.arange(ww) + int(round(x * mp))) % n
            if h > 0.8:
                l_, g, cc = _rocha(mp)
                iy, ix2 = (np.arange(hh) + r.integers(9999)) % l_.shape[0], (np.arange(ww) + r.integers(9999)) % l_.shape[0]
                q, rr, c3 = (z_[np.ix_(iy, ix2)] for z_ in (l_, g, cc))
            else:
                q, rr, c3 = _amostra(faces[r.integers(len(faces))], hh, ww, r)
            tom = math.exp(r.normal(0, desvio))
            s = np.ix_(np.arange(y0, y1), ix)
            L[s] = tom * (1 + (q - 1) * grao)
            C[s] = (pc[r.choice(len(pc), p=pp / pp.sum())] / media) ** 0.6 * (1 + (c3 - 1) * 0.35)
            # distância à junta, com as arestas um pouco tortas
            yy, xx = np.mgrid[0:hh, 0:ww].astype(float)
            t = [r.uniform(-torto, torto) * mp for _ in range(4)]
            dx = np.minimum(xx - t[0] * (yy / hh - 0.5) + 0.5, ww - xx - 0.5 + t[1] * (yy / hh - 0.5))
            dy = np.minimum(yy + 0.5 - t[2] * (xx / ww - 0.5), hh - yy - 0.5 + t[3] * (xx / ww - 0.5))
            d = dx if so_prumo else np.minimum(dx, dy)
            D[s] = d / mp
            R[s] = rr * 0.9 + bossa * (0.55 + 0.45 * r.random()) * np.clip(d / mp / max(gasto, 1e-3), 0, 1) ** 0.5
            x += w
        y += h
    D = D + (ruido_p(n, int(metros * 7), semente + 1, 3) - 0.5) * 0.022
    a = np.clip(D / gasto, 0, 1)
    j = np.clip(1 - (D - junta / 2) / 0.006, 0, 1)
    L = L * (0.72 + 0.28 * np.sqrt(a))
    m1, m2, m3 = ruido_p(n, 3, semente + 2, 5), ruido_p(n, 14, semente + 3, 5), ruido_p(n, 40, semente + 4, 4)
    T = L[..., None] * C * media / media.mean() * 0.5
    T *= (0.90 + 0.20 * m1 / max(m1.mean(), 1e-3))[..., None] / 1.1
    # sujidade cinzento-escura e líquen branco em pintas; escorrências curtas a partir das juntas
    s_ = quantil(m2 * 0.6 + m1 * 0.4, sujo, 0.10)[..., None] * 0.42
    T = T * (1 - s_) + T.mean(-1, keepdims=True) * np.array([0.60, 0.62, 0.62]) * s_
    c_ = quantil(m3 * 0.6 + ruido_p(n, 9, semente + 5, 4) * 0.4, claro, 0.05)[..., None] * 0.45
    T = T * (1 - c_) + np.array([0.60, 0.60, 0.56]) * c_
    if escorr:
        e = ndi.uniform_filter1d(ruido_p(n, int(metros * 6), semente + 6, 2), int(0.7 * mp), axis=0, mode="wrap")
        T *= (1 - 0.40 * escorr * quantil(e, 0.22, 0.06))[..., None]
    T = T * (1 - j[..., None]) + T.mean((0, 1)) * cor_junta * j[..., None]
    R = R * (1 - 0.9 * j) - 0.25 * j
    return np.clip(T, 0, 1) ** (1 / 2.2), ndi.gaussian_filter(R, 0.6, mode="wrap")


def com_liquen(t, r, frac, semente, forca=0.85, cel=26, cor=("#a06a1c", "#8f7a2c")):
    """A mesma silharia com líquen laranja em manchas pequenas, mais fundas ao correr da água (F09, F42, F44)."""
    n = t.shape[0]
    zona = ruido_p(n, 4, semente + 5, 3)
    m = ruido_p(n, cel, semente, 5)
    v = ndi.uniform_filter1d(ruido_p(n, cel, semente + 1, 3), n // 28, axis=0, mode="wrap")
    fino = ruido_p(n, 150, semente + 2, 3)
    a = quantil(m * 0.45 + v * 0.9 + zona * 0.6 + fino * 0.45, frac, 0.05)
    a = np.clip(a * (0.45 + 1.1 * fino), 0, 1) * forca
    T = lin(t)
    k = quantil(ruido_p(n, 7, semente + 3, 3), 0.45, 0.2)[..., None]
    c = (lin(hexa(cor[0])) * (1 - k) + lin(hexa(cor[1])) * k)
    lum = np.clip((T @ LUM) / (T @ LUM).mean(), 0.5, 1.5)[..., None]
    T = T * (1 - a[..., None]) + c * 1.05 * lum ** 0.6 * a[..., None]
    return np.clip(T, 0, 1) ** (1 / 2.2), r


GRANITO = [("#aaa598", 0.36), ("#b9b5a9", 0.22), ("#a89a80", 0.20), ("#98958c", 0.14), ("#a4886a", 0.08)]
QUENTE = [("#b0a48c", 0.40), ("#bdb29c", 0.25), ("#a99775", 0.22), ("#a19c90", 0.13)]


def img_muralha():
    # de longe não se pode ler a repetição de 6,3 m: tiram-se as manchas maiores do que dois silhares (ficam as do vértice)
    t, r = silharia(2048, [0.45] * 14, 6.3, (0.5, 1.1), 9, GRANITO, desvio=0.14)
    T = lin(t)
    larga = ndi.gaussian_filter(T, (230, 230, 0), mode="wrap")
    larga = larga + 0.6 * (ndi.gaussian_filter(T, (120, 120, 0), mode="wrap") - larga)
    return np.clip(T * T.mean((0, 1)) / larga, 0, 1) ** (1 / 2.2), r


def img_muralha_l():
    return com_liquen(*_brutas("muralha"), 0.20, 40, cel=34, forca=0.92)


def img_cantaria():
    return silharia(1024, [0.44] * 10, 4.4, (0.55, 1.15), 27, QUENTE, desvio=0.09, junta=0.009, gasto=0.018, sujo=0.14, claro=0.04, escorr=0.12, grao=0.6, bossa=0.2)


def img_cantaria_l():
    return com_liquen(*_brutas("cantaria"), 0.17, 44, cel=36)


def img_tosca():
    """Alvenaria tosca de pedra miúda (muros do castelo, taludes, muros baixos das canhoneiras)."""
    return silharia(1024, [0.26, 0.32, 0.22, 0.30, 0.28, 0.24, 0.33, 0.25, 0.30, 0.27, 0.23, 0.30, 0.30], 3.6, (0.25, 0.75), 33, GRANITO, desvio=0.20, junta=0.03,
                    cor_junta=0.32, gasto=0.07, sujo=0.30, claro=0.12, bossa=0.8, torto=0.05)


def img_bloco():
    """Pedra aparelhada sem fiadas: só juntas a prumo de metro a metro (capas, cordões, guardas, cornijas)."""
    return silharia(1024, [4.4], 4.4, (0.8, 1.3), 51, GRANITO, desvio=0.10, junta=0.010, gasto=0.03, sujo=0.25, claro=0.10, escorr=0.0, so_prumo=True)


def img_bloco_l():
    return com_liquen(*_brutas("bloco"), 0.20, 47, cel=44, forca=0.75)


def img_pedra():
    """Granito liso sem juntas (aduelas, colunas, molduras, pináculos)."""
    n = 512
    fotos.USADAS.add("rock_01")
    c = np.asarray(Image.open(fotos.PASTA / "rock_01_cor.jpg").convert("RGB").resize((n, n), Image.LANCZOS), float) / 255
    r = np.asarray(Image.open(fotos.PASTA / "rock_01_relevo.png").convert("L").resize((n, n), Image.LANCZOS), float) / 255
    T = lin(c)
    L = T @ LUM
    g = L / ndi.gaussian_filter(L, 40, mode="wrap")
    m = ruido_p(n, 6, 5, 4)
    T = (1 + (g - 1) * 0.6)[..., None] * (0.86 + 0.28 * m)[..., None] * 0.5 * np.array([1.03, 1.0, 0.93])
    return np.clip(T, 0, 1) ** (1 / 2.2), r


def img_lajes():
    """Coberturas lajeadas: fiadas de lajes de 0,45 m com a junta escura e musgo (G-009, G-015, F24)."""
    return silharia(1024, [0.45] * 12, 5.4, (0.6, 1.2), 61, [("#aba79c", 0.5), ("#b9b6ad", 0.3), ("#9c988c", 0.2)], desvio=0.12, junta=0.018, cor_junta=0.28, gasto=0.03,
                    sujo=0.34, claro=0.16, escorr=0.1, bossa=0.3)


def _foto(tid, n, metros, **kw):
    return lambda: fotos.textura_foto(tid, n=n, metros=metros, **kw)


def img_erva():
    t, r = solo.textura_erva_fina(1024, 8.0, 19)
    T = lin(np.clip(t / t.reshape(-1, 3).mean(0), 0.2, 2.2) * 0.62)
    l_ = T.mean(-1, keepdims=True) / T.mean()
    return np.clip(l_ ** 1.05 * 0.35 * (0.6 + 0.4 * T / T.reshape(-1, 3).mean(0) / np.maximum(l_, .2)), 0, 1) ** (1 / 2.2), np.asarray(r, float)


def img_encosta():
    """A mesma erva, clara e neutra: a cor vem toda do vértice (tirada do solo no sítio)."""
    t, r = img_erva()
    l_ = lin(t) @ LUM
    return np.repeat((np.clip(l_ / l_.mean(), 0.45, 1.8) ** 0.8 * 0.5)[..., None], 3, -1) ** (1 / 2.2), r


# imagem: (função, metros por repetição, força do relevo)
IMAGENS = {
    "muralha": (img_muralha, 6.3, 5.0), "muralha_l": (img_muralha_l, 6.3, 5.0), "cantaria": (img_cantaria, 4.4, 2.6), "cantaria_l": (img_cantaria_l, 4.4, 2.6),
    "tosca": (img_tosca, 3.6, 4.5), "bloco": (img_bloco, 4.4, 3.2), "bloco_l": (img_bloco_l, 4.4, 3.2), "pedra": (img_pedra, 1.8, 1.6), "lajes": (img_lajes, 5.4, 3.5),
    "calcada": (_foto("cobblestone_floor_08", 1024, 6.0, cor=(0.72, 0.71, 0.69), contraste=0.8, saturacao=0.22, metros_foto=2.0, mosaico=2.0, variacao=0.10, semente=5), 6.0, 3.5),
    "terra": (_foto("park_dirt", 1024, 6.0, cor=(0.70, 0.68, 0.64), contraste=0.9, saturacao=0.15, metros_foto=3.0, mosaico=2.0, semente=6), 6.0, 1.6),
    "saibro": (_foto("sandy_gravel", 1024, 8.0, cor=(0.74, 0.72, 0.68), contraste=0.9, saturacao=0.3, metros_foto=2.67, mosaico=2.67, variacao=0.10, semente=7), 8.0, 1.8),
    "asfalto": (lambda: (np.clip(np.asarray(solo.textura_asfalto_fino(512, 6.0)[0], float) * 0.62, 0, 1), np.asarray(solo.textura_asfalto_fino(512, 6.0)[1], float)), 6.0, 0.8),
    "erva": (img_erva, 8.0, 3.0), "encosta": (img_encosta, 8.0, 3.0),
}
MEDIAS, _FEITAS = {}, {}


def _brutas(nome):
    faz = IMAGENS[nome][0]
    fonte = inspect.getsource(silharia) + inspect.getsource(_faces_da_foto) + inspect.getsource(_amostra) + inspect.getsource(com_liquen) + str(GRANITO) + str(QUENTE)
    base_ = nome[:-2] if nome.endswith("_l") else nome
    chave = [nome, inspect.getsource(faz), [str(c.cell_contents) for c in faz.__closure__ or ()], inspect.getsource(IMAGENS[base_][0]), fonte if faz.__name__.startswith("img_") else ""]
    return guardar(chave, faz)


def _reduz(a, k):
    n = a.shape[0] // k
    return a[:n * k, :n * k].reshape(n, k, n, k, *a.shape[2:]).mean((1, 3))


def imagens(nome):
    if nome not in _FEITAS:
        _, metros, forca = IMAGENS[nome]
        t, r = _brutas(nome)
        MEDIAS[nome] = lin(t[::3, ::3]).reshape(-1, 3).mean(0)
        k = ESC * (2 if r.shape[0] >= 1024 else 1)
        rr = _reduz(r, k) if k > 1 else r
        if ESC > 1:
            t = _reduz(t, ESC)
        _FEITAS[nome] = imagem(f"t_{nome}", t[::-1]), imagem(f"t_{nome}_n", normais(rr[::-1], forca * rr.shape[0] / 1024)), metros
        _FEITAS[nome][1].colorspace_settings.name = "Non-Color"
    return _FEITAS[nome]


# ---------------------------------------------------------------- materiais: (imagem, cor média sRGB, rugosidade, tom por vértice)

ACABADOS = {
    # muralhas (M01)
    "alvenaria": ("muralha", "#aca695", 0.95, "pano"), "alvenaria_liquen": ("muralha_l", "#aca695", 0.95, "pano"),
    "cordao": ("bloco_l", "#a3957a", 0.95, "manchas"), "cordao_liquen": ("bloco_l", "#a48434", 0.95, "manchas"), "capa_pedra": ("bloco_l", "#a39b88", 0.95, "manchas"), "capa_muralha": ("bloco_l", "#a69d88", 0.95, "manchas"),
    "cunhal": ("pedra", "#b0a996", 0.93, "manchas"), "guarita_pedra": ("cantaria_l", "#a79f8c", 0.93, "manchas"),
    # portas (M02)
    "frontispicio": ("cantaria", "#b0a48e", 0.92, "manchas"), "frontispicio_liquen": ("cantaria_l", "#b0a48e", 0.92, "manchas"),
    "cantaria": ("cantaria", "#aea693", 0.92, "manchas"), "aduela": ("pedra", "#b9ae98", 0.92, "pedras"), "cantaria_lisa": ("pedra", "#a9a69e", 0.92, "manchas"),
    "armas_meio": ("pedra", "#857b67", 0.95, "manchas"), "armas_fundo": ("pedra", "#5f5747", 0.95, "manchas"),
    "tunel_pedra": ("cantaria", "#a39a88", 0.95, "tunel"), "tunel_chao": ("calcada", "#a09c97", 0.95, "tunel"),
    # pontes, muros toscos, castelo
    "guarda_ponte": ("muralha_l", "#9d9789", 0.95, "manchas"), "tosca": ("tosca", "#a59c89", 0.97, "manchas"), "pedra_solta": ("tosca", "#9d9482", 0.97, "manchas"),
    # coberturas e pisos (M05, M06)
    "laje": ("lajes", "#b1aca1", 0.95, "manchas"), "lajeado_peca": ("lajes", "#b0aa9d", 0.95, "manchas"), "calcada_peca": ("calcada", "#b4b0ab", 0.95, "manchas"),
    "chao_calcada": ("calcada", "#b4b0ab", 0.95, "manchas"), "chao_lajeado": ("lajes", "#b0aa9d", 0.95, "manchas"), "chao_asfalto": ("asfalto", "#77777a", 0.95, "manchas"),
    "chao_saibro": ("saibro", "#b3a68e", 0.97, "manchas"), "terra_peca": ("terra", "#8d8064", 0.98, "manchas"), "relva": ("encosta", "#77774f", 0.98, "solo"),
    "buxo": ("erva", "#4b5630", 0.98, "manchas"),
}
EIXO = {"laje", "lajeado_peca"}      # as fiadas das lajes correm segundo a pendente da cobertura


def tom(regra, P, N):
    n = len(P)
    q = P[:, 0] * 0.8 + P[:, 1] * 0.6, P[:, 1] * 0.8 - P[:, 0] * 0.6 + P[:, 2] * 1.3
    larga, media = fbm(q[0] / 11, q[1] / 11, 1.0, 41), fbm(q[0] / 3.3, q[1] / 3.3, 1.0, 42)
    t = (0.80 + 0.26 * larga + 0.14 * media)[:, None] * np.ones(3)
    if regra == "tunel":        # dentro das passagens a luz cai depressa: só a boca apanha dia
        bocas = np.array(b.BOCAS)
        d = np.full(n, 99.0)
        for c in bocas:
            d = np.minimum(d, np.sqrt(((P - (c + [0, 0, 1.6])) ** 2).sum(1)))
        f = 0.04 + 0.62 * np.exp(-np.maximum(d - 0.8, 0) / 1.3)
        return t * f[:, None]
    if regra in ("manchas", "pedras"):
        t = t * (1 + (np.clip(N[:, 0] * 0.35 + N[:, 1] * 0.93, 0, 1) * (np.abs(N[:, 2]) < 0.6))[:, None] * np.array([0.20, 0.21, 0.24]))
    if regra == "pano":         # líquen e terra por zonas, pés mais escuros e esverdeados, faces a norte mais cinzentas
        o = np.clip((fbm(q[0] / 15, q[1] / 6, 1.0, 43) - 0.48) / 0.16, 0, 1)[:, None]
        sombra = np.clip(N[:, 0] * 0.35 + N[:, 1] * 0.93, 0, 1)[:, None]
        t = t * (1 - 0.35 * o) + t * np.array([1.12, 0.97, 0.72]) * 0.35 * o
        t = t * (1 + sombra * np.array([0.24, 0.26, 0.31]))       # faces a norte: mais cinzentas, mas não mais escuras
        pe = np.clip(1 - (P[:, 2] - K.cota_t(P[:, 0], P[:, 1]) - 0.2) / (1.2 + 1.6 * media), 0, 1) * (np.abs(N[:, 2]) < 0.6)
        t = t * (1 - pe[:, None] * np.array([0.30, 0.24, 0.36]))
        # à volta da porta de dentro de Santo António o líquen amarelo-ocre toma o pé e o alto dos panos (F09)
        perto = np.clip(1.5 - np.hypot(P[:, 0] + 177.2, P[:, 1] + 44.0) / 14, 0, 1)
        alto = np.clip((754.2 - P[:, 2]) / 1.0, 0.12, 1)      # quase todo por baixo do cordão
        lq = perto * alto * np.clip((fbm(q[0] / 1.7, q[1] / 2.4, 1.0, 44) - 0.53) / 0.06, 0, 1)
        t = t * (1 - lq[:, None] * np.array([0.02, 0.14, 0.50]))
    return t


def _uv(p, n, ob):
    """UV em metros: a planta nas faces deitadas, ao longo da face e à cota nas outras."""
    hz = np.abs(n[:, 2]) > 0.7
    h = np.maximum(np.hypot(n[:, 0], n[:, 1]), 1e-6)
    u = np.where(hz, p[:, 0], (p[:, 0] * -n[:, 1] + p[:, 1] * n[:, 0]) / h)
    v = np.where(hz, p[:, 1], p[:, 2] / np.where(hz, 1, np.maximum(h, 0.5)))
    # coberturas em água: u ao longo da cumeeira, v pela pendente
    ag = hz & (h > 0.02)
    ux = np.where(ag, p[:, 0] * -n[:, 1] / h + p[:, 1] * n[:, 0] / h, u)
    vx = np.where(ag, p[:, 0] * n[:, 0] / h + p[:, 1] * n[:, 1] / h, v)
    return np.stack([u, v], 1), np.stack([ux, vx], 1)


def _pecas_soltas(me, vi):
    """Número da peça solta (vértices ligados por arestas) de cada canto."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.empty(len(me.edges) * 2, int)
    me.edges.foreach_get("vertices", e)
    e, nv = e.reshape(-1, 2), len(me.vertices)
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (nv, nv)), directed=False)[1][vi]


_r = np.random.default_rng(1661)
TONS_PEDRA = np.clip(_r.lognormal(0, 0.13, (257, 1)), 0.72, 1.3) * (1 + _r.normal(0, 0.025, (257, 3)))


def vestir(ob):
    me = ob.data
    nomes = [m.name if m else "" for m in me.materials]
    nl, nf = len(me.loops), len(me.polygons)
    corr = me.uv_layers.get("Corrida")
    if not nl or not any(x in ACABADOS for x in nomes):
        if corr:
            me.uv_layers.remove(corr)
        return
    co, vi, nr, lt, mi = np.empty(len(me.vertices) * 3), np.empty(nl, int), np.empty(nf * 3), np.empty(nf, int), np.empty(nf, int)
    me.vertices.foreach_get("co", co), me.loops.foreach_get("vertex_index", vi), me.polygons.foreach_get("normal", nr)
    me.polygons.foreach_get("loop_total", lt), me.polygons.foreach_get("material_index", mi)
    pol = np.repeat(np.arange(nf), lt)
    p, n, k = co.reshape(-1, 3)[vi], nr.reshape(-1, 3)[pol], mi[pol]
    plano, agua = _uv(p, n, ob)
    uvc = np.full((nl, 2), np.nan)
    if corr:
        q = np.empty(nl * 2, np.float32)
        corr.data.foreach_get("uv", q)
        uvc = q.reshape(-1, 2).astype(float)
    mapa = next((u for u in me.uv_layers if u.name != "Corrida"), None) or me.uv_layers.new(name="UVMap")
    q = np.empty(nl * 2, np.float32)
    mapa.data.foreach_get("uv", q)
    uv = q.reshape(-1, 2).astype(float)
    col = np.ones((nl, 3))
    tinha = me.color_attributes.get("Col")
    for i, nome in enumerate(nomes):
        if nome not in ACABADOS:
            continue
        img, cor, rug, regra = ACABADOS[nome]
        ti, tn, metros = imagens(img)
        novo = nome if nome.startswith("chao_") else f"{nome}_m"
        if novo not in FEITOS:
            FEITOS[novo] = material(novo, (1, 1, 1), rug, ti, vcor=True, normal=tn)
        me.materials[i] = FEITOS[novo]
        s = k == i
        if not s.any():
            continue
        w = np.where(np.isfinite(uvc), uvc, agua if nome in EIXO else plano)
        uv[s] = w[s] / metros
        t_ = tom(regra, p[s], n[s])
        if regra == "pedras":       # cada pedra (peça solta da malha) com o seu tom
            t_ = t_ * TONS_PEDRA[_pecas_soltas(me, vi)[s] % len(TONS_PEDRA)]
        cor_ = lin(hexa(cor))
        if regra == "solo":         # terra e relva das peças: a cor do solo natural nesse sítio
            from . import natural
            cor_, t_ = natural.cor_solo(p[s, 0], p[s, 1]), 1.0
        col[s] = np.clip(cor_ / MEDIAS[img] * t_, 0, 1)
    name = mapa.name
    mapa.data.foreach_set("uv", uv.astype(np.float32).ravel())
    if corr:
        me.uv_layers.remove(me.uv_layers["Corrida"])
    me.uv_layers.active = me.uv_layers[name]
    me.uv_layers[name].active_render = True
    if tinha is not None:
        me.color_attributes.remove(tinha)
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
    ca.data.foreach_set("color", np.hstack([col, np.ones((nl, 1))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca


FEITOS = {}


def vestir_tudo(rascunho=False):
    global ESC
    ESC = 4 if rascunho else 1
    for ob in list(bpy.data.objects):
        if ob.type == "MESH" and ob.name != "Chao_solo":
            vestir(ob)
