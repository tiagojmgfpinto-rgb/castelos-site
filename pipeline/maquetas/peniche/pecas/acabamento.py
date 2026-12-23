"""Peniche: o acabamento — texturas fotográficas, cor por vértice e UV em metros, um material por elemento.

Corre no fim, depois de todas as peças. As imagens são poucas e neutras (a pedra das muralhas, a pedra lisa, o reboco
ocre falhado, a cal, a ponte, a calçada, a rocha, a madeira, o ferro) e cada material dá-lhes a sua cor pelos vértices:
o tom medido nas fotografias, mais manchas largas de 5 a 15 m, o pé escuro dos panos, o líquen ocre e os escorridos.
Assim a repetição da imagem não se vê e o GLB não incha. As imagens ficam em cache em saida/texturas/.
"""
import hashlib
import json
import math

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from kit import fotos, solo
from kit import materiais as km
from kit.geometria import normais
from kit.texturas import fbm, imagem

from .base import AQUI, BASE_C, BASE_R, LXS, LYS, MATS, MDS, MDT, NIVEL, amostra, bpy
from .terreno import FORTIM, PONTE, cota_t

CACHE = AQUI / "saida" / "texturas"


# ---------------------------------------------------------------- imagens

def _guardar(chave, faz):
    """Imagem de cor (sRGB 0-1) e relevo, da cache ou acabadas de fazer."""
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


def _ruido(n, cel, semente, oit=4):
    from kit.chao_blender import pfbm      # o mesmo ruído periódico de kit.fotos, mais depressa
    m = min(n, 1024)
    r = pfbm(m, cel, semente, oit)
    return r if m == n else ndi.zoom(r, n / m, order=1, mode="grid-wrap", grid_mode=True)


def _escorridos(n, semente, num, comp=(0.1, 0.5), larg=(0.002, 0.012), do_topo=False):
    """Escorridos verticais (0-1), periódicos em x; com do_topo nascem todos na linha de cima (v = 1)."""
    g, M = np.random.default_rng(semente), np.zeros((n, n), np.float32)
    x = np.arange(n)
    for _ in range(num):
        cx, w, c = g.random() * n, g.uniform(*larg) * n, g.uniform(*comp) * n * (g.random() ** 1.3 + 0.15)
        y0 = 0 if do_topo else g.random() * n
        dx = np.abs((x - cx + n / 2) % n - n / 2)
        perfil = np.exp(-(dx / w) ** 2)
        ys = np.arange(int(c))
        cai = (1 - ys / max(c, 1)) ** 0.8 * g.uniform(0.3, 1.0)
        for y, f in zip(ys, cai):
            yy = int(y0 + y)
            if do_topo and yy >= n:
                break
            M[yy % n] = np.maximum(M[yy % n], perfil * f)
    onda = _ruido(n, 40, semente + 5, 3)
    return ndi.gaussian_filter(M, 0.8) * np.clip(onda * 2.2 - 0.3, 0, 1)


def _lin(c):
    return np.asarray(c, float) ** 2.2


def _alvenaria(semente):
    """Alvenaria de calcário (a foto de sempre), sem as filas de juntas claras: a foto tem faixas com a argamassa quase branca
    que se liam de 8 em 8 m. A luz fica por igual numa janela de 0,3 m e o branco das juntas desce até perto do tom da pedra."""
    n, m = 2048, 8.0
    t, r = fotos.textura_foto("old_stone_wall", n=n, metros=m, cor=(0.70, 0.665, 0.60), contraste=1.25, saturacao=0.9, variacao=0.0, mosaico=1.6,
                              mosaico_borda=0.14, semente=semente)
    L = _lin(t)
    lu = L.mean(-1)
    local = ndi.gaussian_filter(lu, (0.10 * n / m, 0.45 * n / m), mode="wrap")           # janela deitada: apaga filas, guarda pedras
    x = lu / local
    dp = np.sqrt(ndi.gaussian_filter((x - 1) ** 2, (0.16 * n / m, 0.45 * n / m), mode="wrap"))
    x = 1 + (x - 1) * np.clip(np.median(dp) / np.maximum(dp, 1e-3), 0.5, 1.5) ** 0.9     # o mesmo contraste em toda a imagem
    x = np.where(x > 1.12, 1.12 + (x - 1.12) * 0.42, x)                                  # argamassa mais baixa
    x = np.where(x < 0.5, 0.5 + (x - 0.5) * 0.5, x)
    cro = L / np.maximum(lu, 1e-4)[..., None]
    cro = cro / ndi.gaussian_filter(cro, (40, 90, 0), mode="wrap") * cro.reshape(-1, 3).mean(0)
    L = cro * (x * lu.mean() / x.mean())[..., None]
    # líquen ocre e negro em pintas pequenas, sem manchas que se reconheçam ao repetir
    lq, ng = _ruido(n, 44, semente + 56, 4), _ruido(n, 52, semente + 72, 4)
    a = np.clip((lq - np.quantile(lq, 0.80)) / 0.08, 0, 1)[..., None] * 0.34
    b = np.clip((ng - np.quantile(ng, 0.84)) / 0.07, 0, 1)[..., None] * 0.40
    L = L * (1 - a) + L.mean(-1, keepdims=True) * np.array([1.30, 0.92, 0.42]) * a
    return np.clip(L * (1 - b * 0.75), 0, 1) ** (1 / 2.2), r


def img_alvenaria():
    return _alvenaria(5)


def img_alvenaria2():
    return _alvenaria(23)


def img_pedra():
    n, m = 1024, 4.0
    t, r = fotos.textura_foto("plastered_stone_wall", n=n, metros=m, metros_foto=2.0, cor=(0.93, 0.885, 0.79), contraste=0.55, saturacao=0.4, variacao=0.16,
                              mosaico=1.33, semente=15)
    L = _lin(t)
    cz, oc = _ruido(n, 9, 31, 5), _ruido(n, 13, 47, 5)
    a = np.clip((cz - np.quantile(cz, 0.70)) / 0.20, 0, 1)[..., None] * 0.42
    b = np.clip((oc - np.quantile(oc, 0.80)) / 0.14, 0, 1)[..., None] * 0.35
    L = L * (1 - a * np.array([0.75, 0.78, 0.8]))
    L = L * (1 - b) + L * np.array([1.05, 0.84, 0.52]) * b
    e = _escorridos(n, 91, 40, (0.05, 0.3), (0.003, 0.012))[..., None]
    return (L * (1 - 0.4 * e)) ** (1 / 2.2), r


def img_ocre():
    """Caiação ocre falhada: o amarelo cai em placas de 0,2 a 1,5 m e deixa à vista o reboco cinzento (c54, c55)."""
    n, m = 2048, 9.0
    t, r = fotos.textura_foto("plastered_stone_wall", n=n, metros=m, metros_foto=2.25, cor=(0.80, 0.80, 0.80), contraste=0.5, saturacao=0.1, variacao=0.0,
                              mosaico=1.8, semente=25)
    g = _lin(t).mean(-1)
    g /= g.mean()
    v1, v2, v3 = _ruido(n, 9, 8, 6), _ruido(n, 5, 9, 3), _ruido(n, 30, 10, 4)
    campo = v1 + 0.45 * (v2 - 0.5) + 0.5 * (v3 - 0.5)
    lim = np.quantile(campo, 0.85)
    falha = np.clip((campo - lim) / 0.03, 0, 1)
    orla = np.clip(1 - np.abs(campo - lim + 0.012) / 0.02, 0, 1)
    am = np.array(_lin((0.84, 0.655, 0.32))) * (0.86 + 0.28 * _ruido(n, 6, 12, 5))[..., None] * (g ** 0.8)[..., None]
    lav = np.clip((_ruido(n, 7, 55, 5) - 0.52) / 0.12, 0, 1)[..., None] * 0.5         # zonas lavadas, mais claras e cremes
    am = am * (1 - lav) + np.array(_lin((0.86, 0.76, 0.54))) * g[..., None] * lav
    cz = np.array(_lin((0.70, 0.64, 0.54))) * (0.8 + 0.4 * v3)[..., None] * (g ** 1.4)[..., None]
    L = am * (1 - falha[..., None]) + cz * falha[..., None]
    L = L * (1 - 0.38 * orla[..., None])
    e = _escorridos(n, 17, 90, (0.05, 0.35), (0.0015, 0.008))[..., None]
    L = L * (1 - 0.42 * e)
    return L ** (1 / 2.2), r * 0.25 - ndi.gaussian_filter(falha, 1.5) * 0.35


def img_cal():
    """Cal branca: a foto do reboco, quase lisa, com sujidade larga muito leve e poucos escorridos."""
    n, m = 1024, 6.0
    t, r = fotos.textura_foto("white_stucco", n=n, metros=m, cor=(0.99, 0.985, 0.972), contraste=0.8, saturacao=0.3, variacao=0.0, semente=3)
    L = _lin(t) * (0.965 + 0.07 * _ruido(n, 4, 71, 5))[..., None]
    e = _escorridos(n, 23, 26, (0.05, 0.35), (0.002, 0.010))[..., None]
    return (L * (1 - 0.13 * e * np.array([0.9, 1.0, 1.15]))) ** (1 / 2.2), r


def img_ponte():
    """Reboco amarelo da ponte: escorridos escuros a cair da capa das guardas, falhas pequenas e o pé sujo (c30, c34).
    A linha de cima da imagem fica à cota da capa; 10 m de alto."""
    n, m = 1024, 10.0
    t, r = fotos.textura_foto("plastered_stone_wall", n=n, metros=m, metros_foto=2.5, cor=(0.8, 0.8, 0.8), contraste=0.35, saturacao=0.1, variacao=0.0,
                              mosaico=2.0, semente=35)
    g = _lin(t).mean(-1)
    g /= g.mean()
    L = np.array(_lin((0.92, 0.755, 0.46))) * ((0.88 + 0.24 * _ruido(n, 5, 14, 5)) * g)[..., None]
    e = _escorridos(n, 41, 170, (0.05, 0.42), (0.0012, 0.006), do_topo=True)[..., None]
    L = L * (1 - 0.72 * e * np.array([0.92, 1.0, 1.05]))
    c = _ruido(n, 16, 88, 5)
    f = np.clip((c - np.quantile(c, 0.965)) / 0.015, 0, 1)[..., None]
    L = L * (1 - f) + np.array(_lin((0.85, 0.70, 0.44))) * g[..., None] * f      # falhas pouco mais pálidas: em cinzento pareciam buracos
    v = np.linspace(0, 1, n)[:, None, None]
    L = L * (1 - 0.30 * np.clip((v - 0.62) / 0.3, 0, 1) * (0.5 + _ruido(n, 7, 19, 4))[..., None])
    L[:6] = L[:6].mean(1, keepdims=True)
    return L ** (1 / 2.2), r * 0.3 - ndi.gaussian_filter(f[..., 0], 2.5) * 0.05


def img_calcada():
    """Calçada irregular miúda de calcário claro (c48, c54): a foto do lajedo irregular reduzida a pedras de c. 12 a 20 cm."""
    n, m = 1024, 5.0
    t, r = fotos.textura_foto("stone_pathway", n=n, metros=m, metros_foto=0.834, cor=(0.90, 0.87, 0.82), contraste=0.62, saturacao=0.16, variacao=0.10,
                              mosaico=0.834, mosaico_borda=0.05, semente=45)
    L = _lin(t)
    s = _ruido(n, 5, 66, 4)
    a = np.clip((s - np.quantile(s, 0.75)) / 0.1, 0, 1)[..., None] * 0.22       # areia e erva seca nas juntas, por manchas
    return (L * (1 - a * np.array([0.6, 0.75, 1.1]))) ** (1 / 2.2), r


def img_rocha():
    """Calcário partido: a foto da rocha em duas escalas, com fendas finas por cima."""
    n, m = 1024, 7.0
    t1, r1 = fotos.textura_foto("rock_face", n=n, metros=m, metros_foto=3.5, cor=(0.80, 0.77, 0.71), contraste=0.85, saturacao=0.22, variacao=0.0,
                                mosaico=3.5, mosaico_borda=0.3, semente=51)
    t2, r2 = fotos.textura_foto("rock_face", n=n, metros=m, metros_foto=2.33, cor=(0.80, 0.77, 0.71), contraste=0.9, saturacao=0.25, variacao=0.0,
                                mosaico=2.33, mosaico_borda=0.2, semente=52)
    a = np.clip((_ruido(n, 5, 53, 4) - 0.44) / 0.12, 0, 1)[..., None]
    L, r = _lin(t1) * a + _lin(t2) * (1 - a), r1 * a[..., 0] + r2 * (1 - a[..., 0])
    # fendas finas: juntas de um mosaico partido, quase a prumo ou mergulhantes
    g = np.random.default_rng(54)
    pts = g.random((90, 2)) * n
    pts = np.vstack([pts + (i * n, j * n) for i in (-1, 0, 1) for j in (-1, 0, 1)])
    from scipy.spatial import cKDTree
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    onda = (_ruido(n, 14, 56, 4) - 0.5) * 45
    d, _ = cKDTree(pts * [1.25, 0.8]).query(np.column_stack([((xx + onda) * 1.25).ravel(), ((yy - onda) * 0.8).ravel()]), k=2, workers=3)
    j = (d[:, 1] - d[:, 0]).reshape(n, n)
    f = np.clip(1 - j / 4.0, 0, 1) * np.clip(_ruido(n, 10, 57, 3) * 3 - 0.8, 0, 1)
    L = L * (1 - 0.65 * f[..., None])
    # manchas largas: pedra lavada clara e pedra escurecida
    L = L * (0.72 + 0.56 * _ruido(n, 7, 59, 5))[..., None]
    lq = _ruido(n, 40, 58, 4)
    b = np.clip((lq - np.quantile(lq, 0.88)) / 0.04, 0, 1)[..., None] * 0.30
    L = L * (1 - b * 0.7)
    return L ** (1 / 2.2), r - 0.55 * ndi.gaussian_filter(f, 0.6)


def img_arriba():
    """A pedra da arriba: calcário rugoso, com estratos ténues e escorridos; as juntas e as arestas são da geometria (c08, c57)."""
    n, m = 1024, 7.0
    t1, r1 = fotos.textura_foto("rock_face", n=n, metros=m, metros_foto=7.0, cor=(0.80, 0.77, 0.71), contraste=1.6, saturacao=0.22, variacao=0.0, semente=61)
    t2, r2 = fotos.textura_foto("rock_face", n=n, metros=m, metros_foto=3.5, cor=(0.80, 0.77, 0.71), contraste=1.4, saturacao=0.25, variacao=0.0,
                                mosaico=3.5, mosaico_borda=0.4, semente=62)
    a = np.clip((_ruido(n, 4, 63, 4) - 0.42) / 0.16, 0, 1)[..., None]
    L, r = _lin(t1) * a + _lin(t2) * (1 - a), r1 * a[..., 0] + r2 * (1 - a[..., 0])
    y = np.arange(n)[:, None] / n + (_ruido(n, 4, 64, 4) - 0.5) * 0.12
    est = sum(np.sin(2 * np.pi * (k * y + f)) * w for k, f, w in ((9, 0.1, 0.4), (17, 0.4, 0.35), (31, 0.7, 0.25)))
    L = L * (1 + 0.20 * est * np.clip(_ruido(n, 6, 65, 3) * 2 - 0.5, 0, 1))[..., None]
    L = L * (0.74 + 0.52 * _ruido(n, 5, 66, 5))[..., None]
    e = _escorridos(n, 67, 70, (0.06, 0.45), (0.003, 0.014))[..., None]
    # fissuras finas e interrompidas, mais altas do que largas, sem quadrícula
    from scipy.spatial import cKDTree
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    fis = np.zeros((n, n))
    for k, (np_, ax, ay, larg, corte) in enumerate(((34, 1.9, 0.5, 3.0, 0.46),)):
        pts = np.random.default_rng(68 + k).random((np_, 2)) * n
        pts = np.vstack([pts + (i * n, j * n) for i in (-1, 0, 1) for j in (-1, 0, 1)])
        ond, on2 = (_ruido(n, 9, 80 + k, 5) - 0.5) * 60, (_ruido(n, 9, 84 + k, 5) - 0.5) * 60
        d, _ = cKDTree(pts * [ax, ay]).query(np.column_stack([((xx + ond) * ax).ravel(), ((yy + on2) * ay).ravel()]), k=2, workers=3)
        fis = np.maximum(fis, np.clip(1 - (d[:, 1] - d[:, 0]).reshape(n, n) / larg, 0, 1) * np.clip((_ruido(n, 6, 88 + k, 3) - corte) / 0.08, 0, 1))
    return np.clip(L * (1 - 0.55 * e) * (1 - 0.45 * fis[..., None]), 0, 1) ** (1 / 2.2), r - 0.6 * ndi.gaussian_filter(fis, 0.7)


def img_erva():
    """Erva seca e rapada dos merlões, dos canteiros e dos topos (c12, c47): palha, verde-oliva e terra."""
    n, m = 1024, 9.0
    t, r = solo.textura_erva_fina(n, m, 19)
    L = _lin(np.clip(t / t.reshape(-1, 3).mean(0), 0.2, 2.2) * 0.62)
    p, q = _ruido(n, 6, 101, 5), _ruido(n, 11, 102, 5)
    a, b = np.clip((p - 0.35) / 0.3, 0, 1)[..., None], np.clip((q - 0.56) / 0.1, 0, 1)[..., None] * 0.45
    lum = L.mean(-1, keepdims=True) / L.mean()
    L = lum ** 1.1 * (np.array(_lin((0.60, 0.53, 0.36))) * (1 - a) + np.array(_lin((0.55, 0.52, 0.34))) * a)
    L = L * (1 - b) + np.array(_lin((0.64, 0.56, 0.42))) * lum ** 0.6 * b
    return L ** (1 / 2.2), r


def _simples(tid, m, n, cor, **kw):
    return lambda: fotos.textura_foto(tid, n=n, metros=m, cor=cor, **kw)


def img_asfalto():
    t, r = solo.textura_asfalto_fino(512, 6.0)          # média 1
    return np.clip(np.asarray(t, float) * 0.62, 0, 1), np.asarray(r, float)


def img_betao():
    n, m = 1024, 5.0
    t, r = fotos.textura_foto("plastered_stone_wall", n=n, metros=m, metros_foto=2.5, cor=(0.80, 0.80, 0.79), contraste=0.35, saturacao=0.2, variacao=0.12,
                              mosaico=1.67, semente=65)
    e = _escorridos(n, 67, 60, (0.05, 0.4), (0.002, 0.014))[..., None]
    return (_lin(t) * (1 - 0.30 * e)) ** (1 / 2.2), r


def img_escamas():
    """Tronco da palmeira das Canárias: escamas em losango das bases das folhas cortadas."""
    n = 512
    y, x = np.mgrid[0:n, 0:n] / n
    k, l = 10, 14
    a, b = x * k + y * l, x * k - y * l
    fa, fb = np.abs(a % 1 - 0.5) * 2, np.abs(b % 1 - 0.5) * 2
    junta = np.maximum(fa, fb)
    sobe = ((a % 1) + (1 - b % 1)) / 2
    g = np.random.default_rng(5).random((64, 64))
    v = g[np.floor(a).astype(int) % 24, np.floor(b).astype(int) % 24]
    L = (0.35 + 0.75 * sobe) * (0.75 + 0.5 * v) * np.where(junta > 0.86, 0.35, 1.0) * (0.8 + 0.4 * _ruido(n, 40, 6, 3))
    return np.clip(L[..., None] * np.array([0.60, 0.50, 0.40]), 0, 1), sobe * (junta < 0.86)


# imagem: (função, metros por repetição, força do relevo, px do relevo)
IMAGENS = {
    "alvenaria": (img_alvenaria, 8.0, 7.0, 1024), "alvenaria2": (img_alvenaria2, 8.0, 7.0, 1024), "pedra": (img_pedra, 4.0, 2.0, 512), "ocre": (img_ocre, 9.0, 9.0, 1024),
    "cal": (img_cal, 6.0, 0.8, 512), "ponte": (img_ponte, 10.0, 2.2, 512), "calcada": (img_calcada, 5.0, 4.5, 1024),
    "rocha": (img_rocha, 7.0, 7.0, 1024), "arriba": (img_arriba, 7.0, 11.0, 1024), "erva": (img_erva, 9.0, 4.0, 512), "betao": (img_betao, 5.0, 1.2, 512), "escamas": (img_escamas, 1.0, 3.0, 256),
    "madeira": (_simples("dark_wooden_planks", 2.0, 512, (0.78, 0.76, 0.73), rodar=True, contraste=0.8, saturacao=0.5), 2.0, 2.0, 512),
    "deque": (_simples("wood_planks", 3.0, 512, (0.78, 0.77, 0.75), contraste=0.7, saturacao=0.3), 3.0, 1.5, 256),
    "ferrugem": (_simples("rusty_metal_02", 2.0, 512, (0.76, 0.60, 0.48), contraste=0.7, saturacao=0.3), 2.0, 1.0, 256),
    "cubos": (_simples("square_cobblestone", 4.0, 1024, (0.80, 0.78, 0.74), contraste=0.7, saturacao=0.3, mosaico=2.0), 4.0, 2.5, 512),
    "asfalto": (img_asfalto, 6.0, 1.0, 256), "saibro": (_simples("sandy_gravel", 8.0, 1024, (0.80, 0.77, 0.70), contraste=0.9, saturacao=0.5, variacao=0.0,
                                                                                              mosaico=2.67), 8.0, 2.0, 512),
    "telha": (_simples("clay_roof_tiles", 4.0, 512, (0.74, 0.66, 0.55), contraste=1.0, saturacao=0.6), 4.0, 3.0, 256),
}
MEDIAS = {}
_FEITAS = {}


def _imagens_brutas(nome):
    """Cor e relevo de uma imagem, da cache; a chave leva o código que a faz, para se refazer quando ele muda."""
    import inspect
    faz, metros = IMAGENS[nome][:2]
    return _guardar([nome, metros, inspect.getsource(faz) if inspect.isfunction(faz) and faz.__name__.startswith("img_") else str([IMAGENS[nome][1:], [str(c.cell_contents) for c in faz.__closure__ or ()]])
                     + inspect.getsource(_simples) + nome + (inspect.getsource(_alvenaria) if nome.startswith("alvenaria") else ""), 1], faz)


def _imagens(nome):
    if nome not in _FEITAS:
        _, metros, forca, npx = IMAGENS[nome]
        t, r = _imagens_brutas(nome)
        MEDIAS[nome] = (_lin(t[::4, ::4]).reshape(-1, 3).mean(0)) ** (1 / 2.2)
        n = r.shape[0]
        rr = r if n == npx else r.reshape(npx, n // npx, npx, n // npx).mean((1, 3))
        _FEITAS[nome] = imagem(f"t_{nome}", t[::-1]), imagem(f"t_{nome}_n", normais(rr[::-1], forca * npx / 1024)), metros
    return _FEITAS[nome]


# ---------------------------------------------------------------- materiais: (imagem, albedo médio sRGB, rugosidade, tom por vértice)
def hexa(c):
    return tuple(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))


ACABADOS = {
    # alvenaria de calcário (M01): uma imagem, uma cor por elemento
    "muralha": ("alvenaria", "#a08a68", 0.95, "pano"), "merlao": ("alvenaria", "#a7926f", 0.95, "pano"), "glacis": ("alvenaria", "#b0a48c", 0.95, "manchas"),
    "muro_pedra": ("alvenaria", "#b3a184", 0.95, "manchas"),
    # cantaria e pedra lisa (M04)
    "cordao": ("pedra", "#c3b291", 0.9, "manchas"), "cunhal": ("pedra", "#e6d6b2", 0.9, "manchas"), "cantaria_clara": ("pedra", "#e6d8b6", 0.88, "manchas"),
    "guarita_pedra": ("pedra", "#e3d4b2", 0.9, "manchas"), "guarita": ("pedra", "#d6c7a4", 0.9, "manchas"), "guarita_cupula": ("pedra", "#aa9e86", 0.92, "liquen"),
    "capa_ponte": ("pedra", "#b9ad95", 0.9, "manchas"), "ocre_pedra": ("pedra", "#a89a7c", 0.95, "manchas"), "degraus": ("pedra", "#cfc8ba", 0.9, "manchas"),
    "lancil": ("pedra", "#e6e2d8", 0.9, "leve"), "passagem": ("pedra", "#c4bcab", 0.95, "manchas"),
    # topos com erva seca
    "capa_merlao": ("erva", "#a39878", 0.97, "manchas"), "erva_merlao": ("erva", "#76794a", 0.98, "manchas"), "erva_relvado": ("erva", "#6f7a45", 0.98, "manchas"), "erva_canteiro": ("erva", "#a08c5c", 0.98, "manchas"),
    # reboco ocre (M02) e amarelo (M05)
    "ocre": ("ocre", "#c99d4e", 0.92, "fortim"), "canhoneira": ("ocre", "#cfa24a", 0.92, "manchas"), "ocre_muro": ("ocre", "#d6a94a", 0.92, "manchas"),
    "ponte": ("ponte", "#e2b057", 0.92, "manchas"), "amarelo_capela": ("cal", "#e0bb74", 0.9, "leve"), "ponte_base": ("ponte", "#b9ab8a", 0.95, "manchas"),
    # cal (M03)
    "cal": ("cal", "#ffffff", 0.88, None), "cal_torre": ("cal", "#ffffff", 0.88, None), "cal_capela": ("cal", "#ffffff", 0.88, None),
    "muro_branco": ("cal", "#eeece6", 0.9, None), "beiral": ("cal", "#dcdbd6", 0.85, None),
    # betão e coberturas (M06, M09)
    "betao": ("betao", "#abaaa6", 0.9, None), "betao_junta": ("betao", "#7d7b76", 0.92, None), "terraco": ("betao", "#8f9197", 0.92, "manchas"),
    # calçada e lajes (M10)
    "tabuleiro": ("calcada", "#e2d9cc", 0.95, "manchas"), "passadeira": ("betao", "#e0d8cb", 0.92, "leve"), "lajes_adarve": ("calcada", "#b9b2a4", 0.95, "manchas"), "lajes_fortim": ("calcada", "#c8bda8", 0.95, "manchas"),
    # madeira, ferro e telha
    "madeira": ("madeira", "#3e2e23", 0.75, None), "porta_cinza": ("madeira", "#b4babd", 0.7, None), "portao_azul": ("madeira", "#6f97bd", 0.65, None),
    "passadico": ("deque", "#8f8a83", 0.9, "manchas"), "ferrugem": ("ferrugem", "#5d493d", 0.85, None), "corten": ("ferrugem", "#8a4f2e", 0.85, None),
    "telha": ("telha", "#8a7152", 0.9, None),
    # chão por classes (as outras, naturais, vêm da ortofoto limpa: natural.py)
    "chao_lajeado": ("calcada", "#d8cfc1", 0.95, "manchas"), "chao_calcada": ("cubos", "#c3bcae", 0.95, "manchas"), "chao_asfalto": ("asfalto", "#716f6c", 0.95, "manchas"),
    "chao_saibro": ("saibro", "#beb4a2", 0.96, "manchas"), "chao_rocha": ("rocha", "#9f937f", 0.95, "manchas"),
    "chao_encosta": ("rocha", "#a99b84", 0.95, "manchas"),
    # rocha (M07): a cor por vértice vem de arriba.cor_rocha
    "arriba": ("arriba", "#ece0ca", 0.95, "rocha"), "rochedo": ("arriba", "#b3a48c", 0.95, "rocha"), "casca": ("escamas", "#5b4a3a", 0.95, None),
}


def _tom(regra, P, N):
    """Variação da cor por vértice (média c. 1), com as manchas do sítio."""
    n = len(P)
    if regra is None:
        return np.ones((n, 3))
    q = P[:, 0] * 0.8 + P[:, 1] * 0.6, P[:, 1] * 0.8 - P[:, 0] * 0.6 + P[:, 2] * 1.3
    larga, media = fbm(q[0] / 9, q[1] / 9, 1.0, 41), fbm(q[0] / 3.1, q[1] / 3.1, 1.0, 42)
    if regra == "leve":
        return (0.97 + 0.06 * larga)[:, None] * np.ones(3)
    t = (0.80 + 0.26 * larga + 0.14 * media)[:, None] * np.ones(3)
    if regra == "manchas":
        return t
    if regra == "fortim":       # do cordão para cima a cal caiu quase toda: o parapeito é mais cinzento (c62)
        a = np.clip((P[:, 2] - 17.0) / 0.4, 0, 1) * np.clip((media - 0.30) / 0.25, 0, 1) * (P[:, 2] < 19.4)
        a = a[:, None] * 0.75
        return t * (1 - a) + t * np.array([0.74, 0.86, 1.55]) * a
    if regra == "liquen":
        a = np.clip((media - 0.44) / 0.14, 0, 1)[:, None] * 0.75
        return t * (1 - a) + t * np.array([1.18, 0.93, 0.52]) * a
    if regra == "pano":
        # líquen ocre por zonas, o pé dos panos mais escuro e com verdete, mais cinzento nas faces a norte e a nascente
        o = np.clip((fbm(q[0] / 13, q[1] / 6, 1.0, 43) - 0.46) / 0.14, 0, 1)
        sombra = np.clip((N[:, 0] * 0.55 + N[:, 1] * 0.83), 0, 1)
        o = (o * (1 - 0.75 * sombra))[:, None]
        t = t * (1 - 0.5 * o) + t * np.array([1.16, 0.95, 0.62]) * 0.5 * o
        cz = np.clip(0.55 + 0.45 * (1 - larga), 0, 1)[:, None] * sombra[:, None]
        t = t * (0.92 + 0.16 * np.clip((fbm(q[0] / 17, q[1] / 11, 1.0, 47) - 0.3) / 0.4, 0, 1))[:, None]        # manchas largas de ±8 %
        t = t * (1 + 0.16 * (fbm(q[0] / 6.5, q[1] / 5.0, 1.0, 48) - 0.5) / 0.32)[:, None]        # e outras de 5 a 6 m, ±8 %
        t = t * (1 - cz) + t.mean(1, keepdims=True) * np.array([0.80, 0.88, 1.02]) * cz
        pe = np.clip(1 - (P[:, 2] - cota_t(P[:, 0], P[:, 1]) - 0.2) / (1.6 + 1.6 * media), 0, 1) * (np.abs(N[:, 2]) < 0.6)
        return t * (1 - 0.40 * pe[:, None] * np.array([1.0, 0.92, 1.05]))
    raise KeyError(regra)


def dividir(ob, mats, passo=1.6):
    """Parte os panos altos em faixas horizontais, para o tom por vértice ter onde mudar."""
    import bmesh
    me = ob.data
    ix = {i for i, m in enumerate(me.materials) if m.name in mats}
    if not ix:
        return
    bm = bmesh.new()
    bm.from_mesh(me)
    z = [v.co.z for v in bm.verts]
    for h in np.arange(math.floor(min(z)) + 0.37, max(z), passo):
        fs = [f for f in bm.faces if f.material_index in ix and min(v.co.z for v in f.verts) < h - 0.25 and max(v.co.z for v in f.verts) > h + 0.25]
        if fs:
            bmesh.ops.bisect_plane(bm, geom=fs + list({e for f in fs for e in f.edges}) + list({v for f in fs for v in f.verts}), dist=0.001,
                                   plane_co=(0, 0, h), plane_no=(0, 0, 1))
    bm.to_mesh(me)
    bm.free()


def _baralho(n, d):
    """Por pano (rumo da face e afastamento à origem, d): desvio em u e v (m), espelho, meia volta e qual das duas imagens."""
    a, b = np.round(np.arctan2(n[:, 1], n[:, 0]) / 0.12), np.round(d / 3.0)
    f = [np.modf(np.abs(np.sin(a * p + b * q + 0.7) * 43758.5453))[0] for p, q in ((12.9898, 78.233), (39.346, 11.135), (73.156, 52.235), (27.17, 91.7), (5.33, 33.91))]
    return f[0] * 8.0, f[1] * 8.0, np.where(f[2] < 0.5, -1.0, 1.0), np.where(f[3] < 0.5, -1.0, 1.0), f[4] < 0.5


def vestir(ob):
    """Troca os materiais lisos pelos acabados e escreve UV em metros e cor por vértice (por canto de face)."""
    me = ob.data
    nomes = [m.name if m else "" for m in me.materials]
    if not any(n in ACABADOS for n in nomes):
        return
    nl, nf = len(me.loops), len(me.polygons)
    if not nl:
        return
    co, vi, nr, lt, mi = np.empty(len(me.vertices) * 3), np.empty(nl, int), np.empty(nf * 3), np.empty(nf, int), np.empty(nf, int)
    me.vertices.foreach_get("co", co), me.loops.foreach_get("vertex_index", vi), me.polygons.foreach_get("normal", nr)
    me.polygons.foreach_get("loop_total", lt), me.polygons.foreach_get("material_index", mi)
    pol = np.repeat(np.arange(nf), lt)
    p, n, k = co.reshape(-1, 3)[vi], nr.reshape(-1, 3)[pol], mi[pol]
    ini = np.concatenate([[0], np.cumsum(lt)[:-1]])
    h = np.maximum(np.hypot(n[:, 0], n[:, 1]), 1e-6)
    hz = np.abs(n[:, 2]) > 0.7
    # nos panos: u ao longo da face e v à cota (corrigida do talude); em cima, a planta
    u = np.where(hz, p[:, 0], (p[:, 0] * -n[:, 1] + p[:, 1] * n[:, 0]) / h)
    v = np.where(hz, p[:, 1], p[:, 2] / np.where(hz, 1, h))
    if ob.name.startswith("Fortim_tambor"):        # no tambor a textura corre ao longo do arco, sem quebra de faceta em faceta
        c, R = FORTIM["c"], FORTIM["r"]
        d = p[:, :2] - c
        cen = np.zeros((nf, 2))
        np.add.at(cen, pol, d)
        cen /= lt[:, None]
        rad = np.abs((cen[pol] * n[:, :2]).sum(1)) / np.maximum(np.linalg.norm(cen[pol], axis=1), 1e-6)
        a0 = np.arctan2(cen[:, 1], cen[:, 0])[pol]
        a = np.arctan2(d[:, 1], d[:, 0])
        a = a0 + (a - a0 + math.pi) % (2 * math.pi) - math.pi
        voltas = round(2 * math.pi * R / 9.0) * 9.0 / (2 * math.pi)          # número inteiro de repetições à volta
        u = np.where(~hz & (rad > 0.8), a * voltas, u)
    uv = np.zeros((nl, 2))
    velho = me.uv_layers.active or me.uv_layers.new(name="UVMap")
    b = np.empty(nl * 2, np.float32)
    velho.data.foreach_get("uv", b)
    uv[:] = b.reshape(-1, 2)
    col = np.ones((nl, 3))
    tinha = me.color_attributes.get("Col")
    if tinha is not None and tinha.domain == "POINT":
        c4 = np.empty(len(me.vertices) * 4, np.float32)
        tinha.data.foreach_get("color", c4)
        col = c4.reshape(-1, 4)[vi, :3].astype(float)
    elif tinha is not None and all(x in ("arriba", "rochedo") for x in nomes):
        c4 = np.empty(nl * 4, np.float32)
        tinha.data.foreach_get("color", c4)
        col = c4.reshape(-1, 4)[:, :3].astype(float)
    for i, nome in enumerate(nomes):
        if nome not in ACABADOS:
            continue
        img, cor, rug, regra = ACABADOS[nome]
        ti, tn, metros = _imagens(img)
        novo = f"{nome}_m"
        if novo not in km.MATS:
            km.material(novo, (1, 1, 1), rug, ti, vcor=True, normal=tn, forca=1.0)
        me.materials[i] = km.MATS[novo]
        s = k == i
        if not s.any():
            continue
        alvo = _lin(hexa(cor)) / _lin(MEDIAS[img])
        if regra == "rocha":
            c_ = col[s] * alvo
            col[s] = c_ / np.maximum(c_.max(1, keepdims=True), 1)      # sem mudar de tom nos mais claros
            continue
        if img == "alvenaria":        # cada pano lê outro sítio da imagem, espelhada ou de cabeça para baixo, e metade deles a segunda imagem
            m_ = np.add.reduceat(p, ini)[pol] / lt[pol][:, None]
            du, dv, eu, ev, seg = _baralho(n, np.where(hz, 0, (m_[:, 0] * n[:, 0] + m_[:, 1] * n[:, 1]) / h))
            uv[s] = np.stack([u * eu + du, v * ev + dv], 1)[s] / metros
            seg = seg & s
            if seg.any():
                t2, n2, _ = _imagens("alvenaria2")
                if nome + "2_m" not in km.MATS:
                    km.material(nome + "2_m", (1, 1, 1), rug, t2, vcor=True, normal=n2, forca=1.0)
                me.materials.append(km.MATS[nome + "2_m"])
                mi[pol[seg]] = len(me.materials) - 1
                col[seg] = (_lin(MEDIAS[img]) / _lin(MEDIAS["alvenaria2"]))
        elif img not in ("rocha", "arriba") and nome != "casca":
            vv = v - (PONTE["deck"] + 1.05 if img == "ponte" else 0)
            uv[s] = np.stack([u, vv], 1)[s] / metros
        col[s] = np.clip(alvo * _tom(regra, p[s], n[s]) * np.where((k == i)[s][:, None] & (img == "alvenaria"), col[s], 1.0), 0, 1)
        if nome == "chao_rocha" and ob.name == "Chao_rocha":      # manchas de erva e de terra nas covas da laje (c14, c66)
            q = p[s]
            a = np.clip((fbm(q[:, 0] / 3.2, q[:, 1] / 1.9, 1.0, 91) - 0.50) / 0.07, 0, 1) * 0.8
            v = np.clip((fbm(q[:, 0] / 2.1, q[:, 1] / 2.1, 1.0, 92) - 0.42) / 0.15, 0, 1)[:, None]
            c_ = (_lin(hexa("#7a6845")) * (1 - v) + _lin(hexa("#666a3b")) * v) / _lin(MEDIAS[img])
            col[s] = col[s] * (1 - a[:, None]) + np.clip(c_, 0, 1) * a[:, None]
        if nome == "chao_rocha" and ob.name == "Chao_rocha":      # a laje morre na terra: os vértices do bordo tomam a cor dela
            ar = np.sort(np.array([e for q in me.polygons for e in q.edge_keys]), axis=1)
            us, ct = np.unique(ar, axis=0, return_counts=True)
            bordo = np.zeros(len(me.vertices), bool)
            bordo[us[ct == 1].ravel()] = True
            a = (bordo[vi] * 0.65)[s][:, None]
            col[s] = col[s] * (1 - a) + np.clip(_lin(hexa("#8d7f5c")) / _lin(MEDIAS[img]), 0, 1) * a
    if len(me.materials) > len(nomes):
        me.polygons.foreach_set("material_index", mi.astype(np.int32))
    cup = [i for i, x in enumerate(nomes) if x == "guarita_cupula"]
    if cup:             # cúpulas com normais suaves; os seis gomos das guaritas (60°) ficam vivos
        me.set_sharp_from_angle(angle=math.radians(50))
        me.polygons.foreach_set("use_smooth", np.isin(mi, cup))
    velho.data.foreach_set("uv", uv.astype(np.float32).ravel())
    if tinha is not None:
        me.color_attributes.remove(tinha)
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
    ca.data.foreach_set("color", np.hstack([col, np.ones((nl, 1))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca


PARTIR = {"muralha", "ocre", "ponte", "muro_pedra", "ocre_muro", "glacis"}


def acabar():
    """Veste todos os objetos da cena."""
    for ob in list(bpy.data.objects):
        if ob.type == "MESH":
            dividir(ob, PARTIR)
            vestir(ob)
    MATS["tufos"].node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.0     # sem brilho de céu nas lâminas
    # ondulação do mar
    from .natural import ondas
    mt = MATS["mar"]
    nt = mt.node_tree
    img = imagem("mar_n", normais(ondas(), 9.0))
    img.colorspace_settings.name = "Non-Color"
    tn, nm = nt.nodes.new("ShaderNodeTexImage"), nt.nodes.new("ShaderNodeNormalMap")
    tn.image = img
    nm.inputs["Strength"].default_value = 0.16
    nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], nt.nodes["Principled BSDF"].inputs["Normal"])
