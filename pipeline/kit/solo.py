"""Chão fino (dez. 2026): texturas procedimentais do solo com mapa de normais, bordos das classes sem escadinha e
afloramentos de rocha com relevo. Pedido do Tiago (9 dez. 2026): «agora temos que fazer alguma coisa em relação às
texturas do solo, das telhas e das próprias árvores».

Tudo opt-in: as maquetas que não chamam este módulo ficam iguais. Uso num construir.py, no lugar de
`chao_blender.objetos` (as classes, a paleta e a malha são as mesmas):

    from kit import chao, solo
    classes = solo.alisar(chao.ler("dados/chao.json"), dominio)            # bordos sem degraus (≤ 0,5 m)
    Z, extra = solo.relevo_rocha(xs, ys, Z, classes.get("rocha"))          # penedos com o relevo do MDT
    pecas = chao.malhas_adaptativas(classes, xs, ys, Z, dominio, pontos_extra=extra)
    solo.objetos(pecas, pai=GRUPOS["Terreno"], paleta=PALETA_CHAO)        # materiais "chao_<classe>" novos

Cada textura repete a 6–8 m (como o castillos.site), sem costura, com a média 1 por canal: a cor média continua a
da PALETA de cada maqueta (medida nas fotografias). As alturas dão o mapa de normais.
"""
import math

import numpy as np
import shapely
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from . import chao as _chao
from .chao_blender import PALETA_BASE, pfbm as _pf
from .geometria import normais

__all__ = ["textura_relva_fina", "textura_erva_fina", "textura_terra_fina", "textura_saibro_fino",
           "textura_granito_solo", "textura_asfalto_fino", "textura_calcada_fiadas", "textura_leque", "textura_lajeado_fino",
           "textura_mato_fino", "textura_lajes_retas", "textura_guia", "TEXTURAS", "PALETA_SOLO", "materiais", "objetos", "alisar", "relevo_rocha",
           "pontos_densos"]


# ---------------------------------------------------------------- ajudas periódicas

def _neutra(t):
    t = np.asarray(t, float)
    return np.clip(t / t.reshape(-1, 3).mean(0), 0, 2.5)


def _voronoi(n, pts):
    """Células de Voronoi periódicas (período n px): (índice da semente mais próxima, distância a ela,
    meia distância à fronteira com a segunda, aproximada por (d2 − d1) / 2)."""
    arv = cKDTree(np.mod(pts, n), boxsize=n)
    yy, xx = np.mgrid[0:n, 0:n]
    q = np.column_stack([xx.ravel() + 0.5, yy.ravel() + 0.5])
    d, i = arv.query(q, k=2)
    return i[:, 0].reshape(n, n), d[:, 0].reshape(n, n), ((d[:, 1] - d[:, 0]) / 2).reshape(n, n)


def _tracos(n, num, comp, ang, ang_desvio, rng, alt=None):
    """Folhas como traços curtos (periódicos): devolve (id do traço por píxel ou −1, posição ao longo 0-1).
    comp: (min, max) em px; ang em radianos (0 = ao longo de x)."""
    ident = np.full((n, n), -1, np.int64)
    ao_longo = np.zeros((n, n))
    x0, y0 = rng.uniform(0, n, num), rng.uniform(0, n, num)
    L = rng.uniform(*comp, num)
    a = ang + rng.normal(0, ang_desvio, num)
    passos = int(np.ceil(comp[1] / 0.7)) + 1
    ordem = np.argsort(rng.random(num) if alt is None else alt)  # os mais altos por cima
    for k in range(passos):
        t = np.minimum(k * 0.7, L)
        xs = np.mod(np.round(x0 + np.cos(a) * t), n).astype(int)
        ys = np.mod(np.round(y0 + np.sin(a) * t), n).astype(int)
        ident[ys[ordem], xs[ordem]] = ordem
        ao_longo[ys[ordem], xs[ordem]] = (t / L)[ordem]
    return ident, ao_longo


def _seixos(n, num, raio, rng, achatado=0.75):
    """Seixos como elipses periódicas: (id ou −1, altura em cúpula 0-1, luz de um lado: −1..1)."""
    ident = np.full((n, n), -1, np.int64)
    cup = np.zeros((n, n))
    luz = np.zeros((n, n))
    r = rng.uniform(*raio, num)
    cx, cy = rng.uniform(0, n, num), rng.uniform(0, n, num)
    ang = rng.uniform(0, math.pi, num)
    R = int(np.ceil(raio[1])) + 1
    oy, ox = np.mgrid[-R:R + 1, -R:R + 1]
    for i in np.argsort(r)[::-1]:  # os pequenos por cima
        dx, dy = ox + (cx[i] % 1), oy + (cy[i] % 1)
        u = (dx * math.cos(ang[i]) + dy * math.sin(ang[i])) / r[i]
        v = (-dx * math.sin(ang[i]) + dy * math.cos(ang[i])) / (r[i] * achatado)
        q = u * u + v * v
        m = q < 1
        ys = (int(cy[i]) + oy[m]) % n
        xs = (int(cx[i]) + ox[m]) % n
        ident[ys, xs] = i
        h = np.sqrt(1 - q[m])
        cup[ys, xs] = h
        luz[ys, xs] = -(dx[m] + dy[m]) / (r[i] * 1.41)
    return ident, cup, luz


def _grao(n, rng, sigma=0.6):
    g = ndi.gaussian_filter(rng.random((n, n)), sigma, mode="wrap")
    return (g - g.mean()) / (g.std() + 1e-9)


# ---------------------------------------------------------------- texturas (cor de média 1, altura)

def textura_relva_fina(n=1024, metros=8.0, semente=7):
    """Relva rasa (revisão de 14 dez. 2026: o Tiago achou o chão falso; a versão de 9 dez. tinha tufos de 22 cm em
    cúpula com ±16 % de tom e relevo forte, que de longe faziam um camuflado de manchas claras): folhas como traços de
    2–5 cm (o grão que se vê de perto), tom quase igual de tufo para tufo (±5 %), variação suave de 1,5–3 m (±14 %),
    poucos claros secos e pouca terra à vista, relevo baixo. Desvio do tom c. 10 % (era 28 %).
    Devolve (cor de média 1, altura)."""
    r = np.random.default_rng(semente)
    m_px = n / metros
    g0 = _pf(n, max(2, int(metros / 3)), semente, 4)
    g1 = _pf(n, max(3, int(metros / 1.5)), semente + 1, 4)
    # tufos: só um tom muito ligeiro, sem cúpula (a cúpula com o mapa de normais é que fazia o camuflado)
    nt = int((metros / 0.18) ** 2)
    idt, dt, _ = _voronoi(n, r.uniform(0, n, (nt, 2)))
    tom_t = ndi.gaussian_filter(r.lognormal(0, 0.05, nt)[idt], 0.03 * m_px, mode="wrap")
    # folhas
    nf = int(n * n / 6)
    idf, al = _tracos(n, nf, (0.02 * m_px, 0.05 * m_px), r.uniform(0, math.pi), 1.3, r)
    tom_f = np.where(idf >= 0, r.lognormal(0, 0.12, nf)[np.maximum(idf, 0)], 0.80)
    ponta = np.where(idf >= 0, 0.94 + 0.12 * al, 1.0)
    verde = np.array([0.36, 0.48, 0.20])
    amarelo = np.array([0.55, 0.56, 0.30])
    # manchas suaves de 1,5–3 m (relva mais e menos regada, pisada): de longe é isto que se vê, não o grão
    t = verde * (0.86 + 0.28 * g0)[..., None]
    t = t * tom_t[..., None] * (tom_f * ponta)[..., None]
    # claros secos: manchas largas e suaves, puxadas para o amarelo sem saltos
    claro = np.clip((g1 - 0.62) / 0.25, 0, 1) * 0.45
    t = t * (1 - claro[..., None]) + (amarelo * (tom_f * ponta)[..., None]) * claro[..., None]
    # um pouco de terra entre as folhas só nos claros mais fortes
    terra = (claro > 0.35) & (idf < 0) & (r.random((n, n)) < 0.25)
    t = np.where(terra[..., None], np.array([0.40, 0.36, 0.27]), t)
    alt = 0.35 * (idf >= 0) * (0.6 + 0.4 * al) + 0.15 * g0 - 0.1 * claro
    return _neutra(t), alt


def textura_erva_fina(n=1024, metros=8.0, semente=19):
    """Erva alta e rala, verde e seca misturadas: manchas de 0,5–2 m mais verdes ou mais palha, folhas como traços
    longos (5–12 cm) em duas cores, e terra entre os tufos. Devolve (cor de média 1, altura)."""
    r = np.random.default_rng(semente)
    m_px = n / metros
    mist = _pf(n, max(3, int(metros * 0.8)), semente, 4)
    g0 = _pf(n, max(2, int(metros / 2)), semente + 1, 4)
    verde = np.array([0.42, 0.48, 0.26])
    palha = np.array([0.64, 0.59, 0.40])
    terra = np.array([0.52, 0.46, 0.34])  # 14 dez. 2026: verde, palha e terra mais próximos (era ruído forte)
    t = terra * (0.85 + 0.3 * g0)[..., None] * np.ones((n, n, 3))
    alt = np.zeros((n, n)) + 0.1 * g0
    for camada, (num, cmp_, frac_seco) in enumerate(((n * n // 9, (0.04, 0.08), 0.25), (n * n // 14, (0.06, 0.12), 0.6))):
        idf, al = _tracos(n, num, (cmp_[0] * m_px, cmp_[1] * m_px), math.pi / 2, 0.9, r)
        tem = idf >= 0
        p_seco = np.clip(frac_seco + (mist - 0.5) * 1.6, 0, 1)
        seco = r.random(num)[np.maximum(idf, 0)] < p_seco
        tom = r.lognormal(0, 0.09, num)[np.maximum(idf, 0)] * (0.85 + 0.25 * al)
        c = np.where(seco[..., None], palha, verde) * tom[..., None]
        t = np.where(tem[..., None], c, t)
        alt = np.where(tem, 0.4 + 0.3 * camada + 0.3 * al, alt)
    return _neutra(t), alt


def textura_mato_fino(n=1024, metros=8.0, semente=11):
    """Mato e silvado: folhas pequenas escuras em montes de 0,3–0,8 m. Revisão de 14 dez. 2026: as folhas claras e as
    sombras fortes entre montes faziam pintas claras de camuflado; agora o contraste fica em ±10 % e a sombra entre
    montes é leve. Devolve (cor de média 1, altura)."""
    r = np.random.default_rng(semente)
    m_px = n / metros
    nm = int((metros / 0.45) ** 2)
    idm, dm, _ = _voronoi(n, r.uniform(0, n, (nm, 2)))
    raio_m = (0.22 + 0.16 * _pf(n, max(4, int(metros * 2)), semente + 1, 3)) * m_px
    monte = ndi.gaussian_filter(np.clip(1 - dm / raio_m, 0, 1), 0.05 * m_px, mode="wrap")
    ids, cs, luz = _seixos(n, int(n * n / 40), (0.012 * m_px, 0.025 * m_px), r, achatado=0.6)
    tom = r.lognormal(0, 0.08, int(n * n / 40))[np.maximum(ids, 0)]
    g0 = _pf(n, max(2, int(metros / 2)), semente + 2, 4)
    t = np.array([0.26, 0.33, 0.17]) * ((0.86 + 0.18 * monte) * (0.92 + 0.16 * g0))[..., None]
    t = np.where((ids >= 0)[..., None], t * (tom * (0.96 + 0.08 * luz))[..., None], t * 0.88)
    t = t * ndi.gaussian_filter(r.lognormal(0, 0.05, nm)[idm], 0.08 * m_px, mode="wrap")[..., None]
    alt = 0.4 * monte + 0.2 * cs
    return _neutra(t), alt


def _solo_pedregoso(n, metros, semente, base, seixos, grao_px, num_seixos, raio_m, cor_seixo, pedra_grande=0):
    r = np.random.default_rng(semente)
    m_px = n / metros
    g0 = _pf(n, max(2, int(metros / 1.5)), semente, 5)
    g1 = _pf(n, max(4, int(metros * 3)), semente + 1, 3)
    gr = _grao(n, r, grao_px)
    t = np.array(base) * ((0.90 + 0.20 * g0) * (0.92 + 0.16 * g1) * (1 + 0.10 * gr))[..., None]
    alt = 0.4 * g0 + 0.1 * gr
    for k, (num, raio) in enumerate(((num_seixos, raio_m), (pedra_grande, (raio_m[1], raio_m[1] * 2.5)))):
        if not num:
            continue
        ids, cup, luz = _seixos(n, num, (raio[0] * m_px, raio[1] * m_px), r)
        tem = ids >= 0
        tom = r.lognormal(0, 0.20, num)[np.maximum(ids, 0)]
        cs = np.array(cor_seixo)[None, None] * (tom * (0.80 + 0.22 * luz + 0.2 * cup))[..., None]
        # sombra à volta do seixo
        sombra = np.clip(ndi.uniform_filter(tem.astype(float), 5, mode="wrap") * 2, 0, 1) * (~tem)
        t = t * (1 - 0.35 * sombra[..., None])
        t = np.where(tem[..., None], cs, t)
        alt = np.where(tem, alt + 0.4 + 0.6 * cup, alt)
    return _neutra(t), alt


def textura_terra_fina(n=1024, metros=6.0, semente=23):
    """Terra batida castanha com grão fino, seixos de 1–3 cm e algumas pedras de 4–8 cm. Devolve (cor, altura)."""
    return _solo_pedregoso(n, metros, semente, (0.56, 0.47, 0.36), True, 0.8, int(n * n / 500), (0.006, 0.018),
                           (0.62, 0.58, 0.52), pedra_grande=int(n * n / 60000))


def textura_saibro_fino(n=1024, metros=6.0, semente=29):
    """Saibro claro (granito desfeito): grão miúdo e denso, seixos claros de 0,5–1,5 cm e alguns maiores.
    Devolve (cor, altura)."""
    return _solo_pedregoso(n, metros, semente, (0.80, 0.74, 0.62), True, 0.5, int(n * n / 160), (0.004, 0.010),
                           (0.86, 0.83, 0.77), pedra_grande=int(n * n / 90000))


def textura_granito_solo(n=1024, metros=6.0, semente=71, musgo=True):
    """Granito à vista dos afloramentos (generaliza a textura_granito de Guimarães, que cobria 3 m): cristais de
    feldspato claro e biotite escura, manchas de meteorização em três escalas, diaclases finas escuras, escorrências,
    líquen claro em manchas e musgo nas fendas. Devolve (cor de média 1, altura)."""
    r = np.random.default_rng(semente)
    s = metros / 3.0
    cr = r.random((n, n))
    cristal = np.where(cr > 0.93, 1.25, np.where(cr < 0.08, 0.62, 1.0))
    grao = _pf(n, min(n // 4, int(256 * s)), semente, 2)
    m1 = _pf(n, max(2, int(4 * s)), semente + 1, 4)
    m2 = _pf(n, max(4, int(16 * s)), semente + 2, 4)
    m3 = _pf(n, max(8, int(48 * s)), semente + 3, 4)
    cor = np.array([0.50, 0.49, 0.45])
    f = (0.70 + 0.60 * m1) * (0.82 + 0.36 * m2) * (0.86 + 0.28 * grao)
    t = cor[None, None] * f[..., None] * cristal[..., None]
    # diaclases: cristas finas de dois ruídos largos (fendas que atravessam o penedo)
    fen = np.zeros((n, n))
    yy, xx = np.mgrid[0:n, 0:n] / n
    for k in range(3):
        # planos de diaclase quase direitos: uma onda periódica (inteira na imagem) torcida por um ruído largo
        a, b = r.integers(-2, 3), r.integers(1, 3)
        q = np.mod(a * xx + b * yy + 0.08 * (_pf(n, 3, semente + 10 + k, 2) - 0.5) + r.random(), 1.0)
        larg = 0.0025 * (1 + 0.8 * _pf(n, 4, semente + 20 + k, 2))
        fen = np.maximum(fen, np.clip((larg - np.abs(q - 0.5)) / larg, 0, 1) * (_pf(n, 3, semente + 30 + k, 2) > 0.45))
    t = t * (1 - 0.55 * fen[..., None])
    lq = np.clip((m3 * (0.6 + 0.6 * m2) - 0.70) / 0.06, 0, 1) * 0.55
    t = t * (1 - lq[..., None]) + np.array([0.76, 0.76, 0.70])[None, None] * lq[..., None]
    lq2 = np.clip((_pf(n, max(8, int(40 * s)), semente + 5, 3) - 0.70) / 0.05, 0, 1) * 0.5  # líquen negro
    t = t * (1 - 0.5 * lq2[..., None])
    if musgo:
        mg = np.clip((m2 * (0.5 + m1) - 0.72) / 0.08, 0, 1) * 0.6 + 0.6 * ndi.uniform_filter(fen, 5, mode="wrap")
        mg = np.clip(mg, 0, 0.75)
        t = t * (1 - mg[..., None]) + np.array([0.34, 0.36, 0.26])[None, None] * mg[..., None]
    alt = 0.6 * m2 + 0.35 * grao + 0.6 * m1 + 0.25 * (cr > 0.93) - 0.25 * (cr < 0.08) - 1.0 * fen
    return _neutra(t), alt


def textura_asfalto_fino(n=1024, metros=6.0, semente=83):
    """Asfalto gasto (14 dez. 2026; antes era um cinzento liso): brita miúda clara e escura (3–8 mm) que dá o grão,
    manchas largas de 1–4 m (±9 %; sem remendos retangulares, que repetidos fazem xadrez), e poucas fissuras finas escuras ramificadas.
    Devolve (cor de média 1, altura)."""
    r = np.random.default_rng(semente)
    m_px = n / metros
    g0 = _pf(n, max(2, int(metros / 2)), semente, 4)
    g1 = _pf(n, max(4, int(metros * 2)), semente + 1, 3)
    gr = _grao(n, r, 0.5)
    t = np.ones((n, n)) * (0.91 + 0.18 * g0) * (0.95 + 0.10 * g1) * (1 + 0.06 * gr)
    # brita: pintas de 3–8 mm, umas mais claras (granito) e outras mais escuras (betume)
    nb = int(n * n / 90)
    ids, cup, luz = _seixos(n, nb, (0.0015 * m_px + 0.6, 0.004 * m_px + 0.8), r, achatado=0.8)
    tom = np.where(r.random(nb) < 0.6, r.uniform(1.12, 1.35, nb), r.uniform(0.70, 0.85, nb))[np.maximum(ids, 0)]
    t = np.where(ids >= 0, t * tom, t)
    # fissuras: cristas de ruído (|ruído − 0,5| pequeno) só em parte da imagem
    f = _pf(n, max(4, int(metros * 1.2)), semente + 5, 3)
    fis = np.clip(1 - np.abs(f - 0.5) / 0.004, 0, 1) * (_pf(n, 3, semente + 6, 2) > 0.68)
    t = t * (1 - 0.35 * fis)
    t = t[..., None] * np.array([1.0, 1.0, 1.02])
    alt = 0.4 * g0 + 0.25 * gr + 0.5 * (ids >= 0) * cup - 0.8 * fis
    return _neutra(t), alt


def textura_calcada_fiadas(n=1024, metros=4.0, lado=0.11, semente=31):
    """Calçada de cubos de granito irregulares em fiadas (foto 57 de Melgaço): cubos de 8–15 cm, fiadas onduladas de
    largura variável, juntas de areia escura de c. 1,2 cm, cada cubo com o seu tom, topo abaulado e arestas gastas
    e sujas. Devolve (cor de média 1, altura)."""
    r = np.random.default_rng(semente)
    m_px = n / metros
    linhas = max(2, int(round(metros / lado)))
    # fiadas e cubos (como kit.chao_blender._juntas), depois torcidos por um ruído periódico (as linhas ondulam e os
    # cubos ficam tortos)
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    alt_f = r.uniform(0.75, 1.3, linhas)
    yb = np.concatenate([[0], np.cumsum(alt_f / alt_f.sum() * n)])
    wx = (_pf(n, max(4, int(metros * 2)), semente + 1, 3) - 0.5) * 0.05 * m_px
    wy = (_pf(n, max(4, int(metros * 1.5)), semente + 2, 3) - 0.5) * 0.10 * m_px
    wx2 = (_pf(n, max(8, int(metros / lado)), semente + 3, 2) - 0.5) * 0.025 * m_px
    X = np.mod(xx + wx + wx2, n)
    Y = np.mod(yy + wy, n)
    fila = np.clip(np.searchsorted(yb, Y, side="right") - 1, 0, linhas - 1)
    dy = np.minimum(Y - yb[fila], yb[fila + 1] - Y)
    ident = np.zeros((n, n), np.int64)
    dx = np.zeros((n, n))
    for i in range(linhas):
        m = fila == i
        k = max(2, int(round(metros / (lado * r.uniform(0.85, 1.15)))))
        cs = r.uniform(0.7, 1.35, k)
        xb = np.concatenate([[0], np.cumsum(cs / cs.sum() * n)])
        x = np.mod(X[m] - r.uniform(0, n), n)
        col = np.clip(np.searchsorted(xb, x, side="right") - 1, 0, k - 1)
        dx[m] = np.minimum(x - xb[col], xb[col + 1] - x)
        ident[m] = i * 1000 + col
    # cantos arredondados: distância "suave" às duas juntas
    rr_ = 0.02 * m_px
    d = np.minimum(dx, dy)
    canto = np.clip(rr_ - np.hypot(np.clip(rr_ - dx, 0, None), np.clip(rr_ - dy, 0, None)), 0, None)
    d = np.where((dx < rr_) & (dy < rr_), canto, d)
    tom = r.lognormal(0, 0.13, ident.max() + 1)[ident]
    quente = r.normal(0, 0.008, (ident.max() + 1, 3))[ident]
    g = _pf(n, 8, semente + 4, 4)
    gr = _grao(n, r, 0.6)
    t = (tom * (0.90 + 0.18 * g) * (1 + 0.05 * gr))[..., None] * (1 + quente)
    t = t * (1 - 0.15 * np.exp(-d / (0.015 * m_px)))[..., None]  # sujidade nas arestas
    junta = d < 0.006 * m_px
    areia = np.array([0.46, 0.43, 0.38]) * float(np.mean(tom))
    t = np.where(junta[..., None], areia * (0.85 + 0.3 * g)[..., None], t)
    alt = np.sqrt(np.clip(d / (0.03 * m_px), 0, 1)) * (0.85 + 0.3 * tom) - 0.4 * junta + 0.03 * gr
    return _neutra(t), alt


def textura_leque(n=1024, metros=3.2, lado=0.11, semente=121):
    """Cubos de granito de c. 11 cm assentes em leque (escamas de arcos com metros/2 de corda), cada cubo com o seu
    tom e o topo abaulado, os cubos em cunha onde dois arcos se encontram, juntas de areia. Passada de Guimarães
    (volta 7, textura_leque) para o kit sem mudar o desenho. Média 1. Devolve (cor, altura)."""
    rr = np.random.default_rng(semente)
    W, H = metros / 2, metros / 4
    R = 1.25 * np.hypot(W / 2, H)
    jw = 0.006
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5) / n * metros
    dono = np.full((n, n), -1, int)
    fila_d = np.full((n, n), -99, int)
    r_d, a_d = np.zeros((n, n)), np.zeros((n, n))
    ids, centros = {}, []
    for j in range(-3, 9):  # os arcos de baixo para cima: cada fiada tapa a de trás
        for i in range(-2, 4):
            cx, cy = i * W + (j % 2) * W / 2, j * H
            centros.append((j, cx, cy))
            dx, dy = xx - cx, yy - cy
            d = np.hypot(dx, dy)
            m = d < R
            k_ = ids.setdefault((i % 2, j % 4), len(ids))
            dono = np.where(m, k_, dono)
            fila_d = np.where(m, j, fila_d)
            r_d = np.where(m, d, r_d)
            a_d = np.where(m, np.arctan2(dx, -dy), a_d)
    borda = (R - r_d) < jw
    for j, cx, cy in centros:
        d = np.hypot(xx - cx, yy - cy)
        borda |= (d >= R) & (d - R < jw) & (fila_d < j)
    k = np.floor(r_d / lado).astype(int)
    nk = int(R / lado) + 2
    kk = np.clip(k, 0, nk - 1)
    fr = r_d / lado - k
    desl = rr.uniform(0, 1, (len(ids), nk))
    larg = rr.uniform(0.85, 1.2, (len(ids), nk))
    al = a_d * np.maximum(r_d, lado * 0.5) / (lado * larg[dono, kk]) + desl[dono, kk]
    c = np.floor(al).astype(int)
    fa = al - c
    dist = np.minimum(np.minimum(fr, 1 - fr), np.minimum(fa, 1 - fa)) * lado
    dist = np.where(borda, 0.0, dist)
    h = (dono * 7919 + kk * 104729 + c * 1299709) % 4096
    tom = rr.lognormal(0, 0.13, 4096)[h]
    q = rr.normal(0, 0.010, (4096, 3))[h]
    g = _pf(n, 8, semente, 4)
    t = (tom * (0.92 + 0.16 * g))[..., None] * (1 + q)
    t = t * (1 - 0.08 * np.exp(-dist / 0.012))[..., None]
    junta = dist < 0.006
    areia = np.array([0.80, 0.77, 0.70]) * float(np.mean(tom))
    t = np.where(junta[..., None], areia, t)
    alt = np.sqrt(np.clip(dist / 0.025, 0, 1)) * (0.85 + 0.3 * tom) - 0.3 * junta
    return _neutra(t), alt


def textura_lajeado_fino(n=1024, metros=6.0, semente=37):
    """Lajeado irregular de granito: lajes de 0,4–0,9 m (Voronoi periódico esticado ao longo do carreiro), cada uma
    com o seu tom e grão, bordos gastos e escuros, juntas de terra com erva. Devolve (cor de média 1, altura)."""
    r = np.random.default_rng(semente)
    m_px = n / metros
    k = max(2, int(round(metros / 0.62)))
    gy, gx = np.mgrid[0:k, 0:k]
    pts = (np.column_stack([gx.ravel() * 1.0 + (gy.ravel() % 2) * 0.5, gy.ravel() * 1.0]) + 0.5
           + r.uniform(-0.32, 0.32, (k * k, 2))) * n / k
    nl = len(pts)
    idl, _, borda = _voronoi(n, pts)
    tom = r.lognormal(0, 0.12, nl)[idl]
    quente = r.normal(0, 0.015, (nl, 3))[idl]
    gr = _grao(n, r, 0.6)
    g = _pf(n, max(4, int(metros * 2)), semente + 1, 4)
    cr = r.random((n, n))
    t = (tom * (0.9 + 0.2 * g) * (1 + 0.05 * gr))[..., None] * (1 + quente)
    t = t * np.where(cr > 0.95, 1.12, np.where(cr < 0.05, 0.8, 1.0))[..., None]
    t = t * (1 - 0.18 * np.exp(-borda / (0.025 * m_px)))[..., None]
    junta = borda < 0.012 * m_px
    erva = junta & (_pf(n, max(4, int(metros * 3)), semente + 2, 3) > 0.55)
    t = np.where(junta[..., None], np.array([0.42, 0.38, 0.32]), t)
    t = np.where(erva[..., None], np.array([0.40, 0.46, 0.25]), t)
    alt = np.sqrt(np.clip(borda / (0.05 * m_px), 0, 1)) * (0.8 + 0.4 * tom) - 0.4 * junta + 0.05 * gr + 0.2 * g
    return _neutra(t), alt


def textura_lajes_retas(n=1024, metros=3.6, largura=0.45, comp=(0.55, 1.05), semente=43):
    """Lajes retangulares de granito em fiadas (0.8 de Melgaço, fotos 57 e 68): fiadas de `largura` m (a textura tem
    um número inteiro delas, a primeira junta em v = 0, para as guias de uma laje só ficarem certas), lajes de
    `comp` m de comprimento desencontradas de fiada para fiada, cada uma com o seu tom e grão, arestas gastas e juntas
    finas de argamassa escura. Devolve (cor de média 1, altura)."""
    r = np.random.default_rng(semente)
    m_px = n / metros
    filas = max(1, int(round(metros / largura)))
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    hf = n / filas
    fila = np.clip((yy // hf).astype(int), 0, filas - 1)
    dy = np.minimum(yy - fila * hf, (fila + 1) * hf - yy)
    ident = np.zeros((n, n), np.int64)
    dx = np.zeros((n, n))
    for i in range(filas):
        m = fila == i
        k = max(1, int(round(metros / r.uniform(*comp))))
        cs = r.uniform(0.8, 1.25, k)
        xb = np.concatenate([[0], np.cumsum(cs / cs.sum() * n)])
        x = np.mod(xx[m] - r.uniform(0, n), n)
        col = np.clip(np.searchsorted(xb, x, side="right") - 1, 0, k - 1)
        dx[m] = np.minimum(x - xb[col], xb[col + 1] - x)
        ident[m] = i * 1000 + col
    d = np.minimum(dx, dy)
    nl = ident.max() + 1
    tom = r.lognormal(0, 0.07, nl)[ident]
    quente = r.normal(0, 0.005, (nl, 3))[ident]
    g = _pf(n, max(4, int(metros * 3)), semente + 1, 4)
    gr = _grao(n, r, 0.6)
    t = (tom * (0.92 + 0.16 * g) * (1 + 0.06 * gr))[..., None] * (1 + quente)
    t = t * (1 - 0.14 * np.exp(-d / (0.02 * m_px)))[..., None]
    junta = d < 0.007 * m_px
    t = np.where(junta[..., None], np.array([0.30, 0.29, 0.27]) * float(np.mean(tom)), t)
    alt = np.sqrt(np.clip(d / (0.02 * m_px), 0, 1)) * (0.9 + 0.2 * tom) - 0.4 * junta + 0.04 * gr + 0.1 * g
    return _neutra(t), alt


def textura_guia(n=512, metros=3.6, semente=47):
    """Guias de lajes de 0,45 m (textura_lajes_retas com fiadas de 0,45 m e lajes de 0,7–1,2 m)."""
    return textura_lajes_retas(n=n, metros=metros, largura=0.45, comp=(0.7, 1.2), semente=semente)


# classe -> (função, metros por repetição, px da cor, px do mapa de normais, força do relevo, força da normal no material).
# Os px são o que cabe no GLB (Melgaço 0.7: c. +1,3 MB em todo o chão); a paleta pode pedir mais ("px", "px_normal").
TEXTURAS = {
    "relva": (textura_relva_fina, 8.0, 1024, 512, 1.2, 0.5),
    "erva": (textura_erva_fina, 8.0, 512, 512, 2.0, 0.6),
    "mato": (textura_mato_fino, 8.0, 512, 256, 1.5, 0.5),
    "terra": (textura_terra_fina, 6.0, 512, 512, 4.0, 0.8),
    "saibro": (textura_saibro_fino, 6.0, 512, 512, 4.0, 0.7),
    "rocha": (textura_granito_solo, 6.0, 512, 512, 5.0, 1.0),
    "calcada": (textura_calcada_fiadas, 4.0, 1024, 512, 4.0, 0.9),
    "escadas": (textura_calcada_fiadas, 4.0, 1024, 512, 4.0, 0.9),
    "calcada_leque": (textura_leque, 3.2, 1024, 512, 4.0, 0.9),
    "lajeado": (textura_lajeado_fino, 6.0, 512, 512, 4.0, 0.9),
    # dez. 2026 (Melgaço 0.8): lajes retangulares dos passeios e largos, e as guias ao longo das casas
    "lajes_retas": (textura_lajes_retas, 3.6, 1024, 512, 4.0, 0.9),
    "guia": (textura_guia, 3.6, 512, 512, 4.0, 0.9),
    # 14 dez. 2026: asfalto com grão (antes só o cinzento quase liso do kit.chao_blender)
    "asfalto": (textura_asfalto_fino, 6.0, 1024, 512, 2.0, 0.6),
}

# cores de partida (sRGB); a maqueta muda-as pela PALETA medida nas fotografias do sítio
PALETA_SOLO = {k: {"cor": v["cor"], "metros": TEXTURAS[k][1] if k in TEXTURAS else v["metros"]}
               for k, v in PALETA_BASE.items()}


def materiais(paleta=None, n=None, classes=None):
    """Cria os materiais "chao_<classe>" com as texturas finas (cor de média 1 × cor da paleta, mapa de normais) em
    kit.materiais.MATS, antes de kit.chao_blender.objetos (que usa os que já existem). `paleta`: {classe: {"cor":
    (r, g, b), "metros": m, "textura": "calcada_leque"...}}. `classes`: só estas. Devolve a paleta completa (com
    os metros de cada textura, para as UV)."""
    from .materiais import MATS, material
    from .texturas import imagem
    pal = {k: dict(v) for k, v in PALETA_SOLO.items()}
    for k, v in (paleta or {}).items():
        pal.setdefault(k, {}).update(v)
    for nome, p in pal.items():
        if classes is not None and nome not in classes:
            continue
        chave = f"chao_{nome}"
        tid = p.get("textura", nome)
        if chave in MATS or tid not in TEXTURAS:
            continue
        fn, metros, npx, nn, relevo, forca = TEXTURAS[tid]
        metros = float(p.get("metros", metros))
        npx = int(p.get("px", n or npx))
        nn = int(p.get("px_normal", nn))
        t, a = fn(n=npx, metros=metros)
        t = np.clip(t * np.array(p["cor"]), 0, 1)
        # o mapa de normais um pouco alisado: o grão de 1 px não se vê e incha o GLB
        a = ndi.gaussian_filter(a, 0.8 * npx / 1024, mode="wrap")
        if nn != npx:
            a = ndi.zoom(a, nn / npx, order=1, mode="grid-wrap", grid_mode=True)
        nm = imagem(f"{chave}_n", normais(a, relevo * nn / 1024))
        material(chave, (1, 1, 1), 0.95 if nome != "agua" else 0.2, imagem(chave, t), vcor=True, normal=nm,
                 forca=forca)
        MATS[chave]["metros"] = metros
        p["metros"] = metros
    return pal


def objetos(pecas, pai=None, elemento="terreno", semente=3, paleta=None, prefixo="Chao"):
    """Como kit.chao_blender.objetos (um objeto "<prefixo>_<classe>" por classe, UV do mundo, cor por vértice com
    variação larga), mas com os materiais finos deste módulo. Devolve {classe: objeto}."""
    from .chao_blender import objetos as _objetos
    pal = materiais(paleta, classes=set(pecas))
    return _objetos(pecas, pai=pai, elemento=elemento, semente=semente, paleta=pal, prefixo=prefixo)


# ---------------------------------------------------------------- bordos e relevo

def _chaikin(c, it):
    c = np.asarray(c, float)[:-1]
    for _ in range(it):
        q = 0.75 * c + 0.25 * np.roll(c, -1, 0)
        r = 0.25 * c + 0.75 * np.roll(c, -1, 0)
        c = np.empty((2 * len(q), 2))
        c[0::2], c[1::2] = q, r
    return np.vstack([c, c[:1]])


def _alisar_pol(p, it, simplificar):
    ext = _chaikin(p.exterior.coords, it)
    furos = [_chaikin(i.coords, it) for i in p.interiors if len(i.coords) >= 4]
    g = shapely.make_valid(shapely.Polygon(ext, furos))
    return g.simplify(simplificar) if simplificar else g


def alisar(classes, dominio, iteracoes=3, maximo=0.5, simplificar=0.03, ordem=None):
    """Bordos das classes sem escadinha: os polígonos que vêm da grelha de 0,5 m (raster_para_poligonos) têm degraus;
    cada anel passa por `iteracoes` cortes de Chaikin (curva B-spline quadrática), que arredondam os degraus sem
    mexer nos troços direitos. Um polígono que se afaste mais de `maximo` m do original (Hausdorff) fica como
    estava. Depois as classes voltam a ficar disjuntas pela ordem de prioridade (kit.chao.resolver) e as frestas
    vão para a classe vizinha (kit.chao.preencher), por isso a fronteira entre duas classes é uma só."""
    out = {}
    for nome, g in classes.items():
        ps = []
        for p in shapely.get_parts(g):
            q = _alisar_pol(p, iteracoes, simplificar)
            if q.is_empty or shapely.hausdorff_distance(p.exterior, shapely.get_exterior_ring(
                    max(shapely.get_parts(q), key=lambda a: a.area))) > maximo:
                q = p
            ps.append(q)
        out[nome] = shapely.union_all(ps)
    out = _chao.resolver(out, ordem=ordem or _chao.PRIORIDADE, dentro=dominio)
    return _chao.preencher(out, dominio)


def pontos_densos(xs, ys, geom, folga=0.5):
    """Todos os nós da grelha (xs, ys) dentro de `geom` alargado de `folga` m (para kit.chao.malhas_adaptativas,
    `pontos_extra`): o relevo dos penedos fica à resolução do MDT."""
    if geom is None or geom.is_empty:
        return np.zeros((0, 2))
    X, Y = np.meshgrid(xs, ys)
    m = shapely.contains_xy(geom.buffer(folga), X, Y)
    return np.column_stack([X[m], Y[m]])


def relevo_rocha(xs, ys, Z, rocha, exagero=1.4, rugosidade=0.10, orla=0.8, sigma_m=2.0, semente=5):
    """Afloramentos com relevo: dentro dos polígonos de rocha, o MDT acima do relevo alisado (gaussiano de `sigma_m`)
    cresce `exagero` vezes e ganha bossas de até `rugosidade` m (ruído de 1–2 m), as duas coisas a zero na orla
    (`orla` m para dentro do bordo), para o bordo não mexer e a relva à volta ficar igual. Devolve (Z novo, pontos
    densos para kit.chao.malhas_adaptativas)."""
    if rocha is None or rocha.is_empty:
        return Z, np.zeros((0, 2))
    from .texturas import fbm
    X, Y = np.meshgrid(xs, ys)
    p = xs[1] - xs[0]
    dentro = shapely.contains_xy(rocha, X, Y)
    dist = ndi.distance_transform_edt(dentro) * p
    w = np.clip(dist / orla, 0, 1)
    w = w * w * (3 - 2 * w)
    liso = ndi.gaussian_filter(Z, sigma_m / p, mode="nearest")
    res = np.clip(Z - liso, 0, None)
    bossa = (fbm(X, Y, 1.6, semente) - 0.35) * 2 * rugosidade
    Zn = Z + w * ((exagero - 1) * res + np.clip(bossa, -0.3 * rugosidade, rugosidade))
    return Zn, pontos_densos(xs, ys, rocha)


# ---------------------------------------------------------------- lancis

def linhas_lancil(classes, pares, dentro=None, minimo=1.0):
    """Fronteiras onde leva lancil: para cada par (a, b) de classes (ex. ("asfalto", "calcada")), as linhas de
    kit.chao.lancis, cortadas por `dentro` (o disco um pouco recolhido) e unidas. Devolve [LineString]."""
    lin = []
    for a, b in pares:
        for li in _chao.lancis(classes, a, b):
            g = li.intersection(dentro) if dentro is not None else li
            lin += [p for p in shapely.get_parts(g) if p.geom_type == "LineString"]
    if not lin:
        return []
    return [g for g in shapely.get_parts(shapely.line_merge(shapely.union_all(lin))) if g.length >= minimo]


def lancis(linhas, xs, ys, Z, pai=None, nome="Lancis", material="lancil", cor=(0.64, 0.62, 0.57), largura=0.15,
           altura=0.10, elemento="caminhos"):
    """Lancis em volume (14 dez. 2026, generaliza o da Porta de Baixo de Melgaço 0.8): tiras contínuas de `largura` m,
    `altura` m acima do chão do MDT (Z na grelha xs, ys), com as duas faces de lado até 0,1 m abaixo do chão. Material
    `material` (cor de granito por omissão), UV ao longo do lancil. Devolve o objeto (ou None) e o comprimento total."""
    import bpy
    from scipy.interpolate import RegularGridInterpolator
    from .materiais import MATS, material as _material
    if material not in MATS:
        _material(material, cor, 0.85)
    zi = RegularGridInterpolator((ys, xs), Z, bounds_error=False, fill_value=None)
    V, Fs, UV = [], [], []
    total = 0.0
    for li in linhas:
        co = shapely.get_coordinates(shapely.segmentize(li.simplify(0.08), 0.6))
        if len(co) < 2:
            continue
        t = np.array([co[min(i + 1, len(co) - 1)] - co[max(i - 1, 0)] for i in range(len(co))])
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
        nrm = np.stack([-t[:, 1], t[:, 0]], 1)
        e, d = co - nrm * largura / 2, co + nrm * largura / 2
        ze = zi(np.stack([e[:, 1], e[:, 0]], 1))
        zd = zi(np.stack([d[:, 1], d[:, 0]], 1))
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(co, axis=0), axis=1))])
        for i in range(len(co) - 1):
            quads = [
                ([*e[i], ze[i] + altura], [*e[i + 1], ze[i + 1] + altura], [*d[i + 1], zd[i + 1] + altura], [*d[i], zd[i] + altura]),
                ([*e[i], ze[i] - 0.1], [*e[i + 1], ze[i + 1] - 0.1], [*e[i + 1], ze[i + 1] + altura], [*e[i], ze[i] + altura]),
                ([*d[i + 1], zd[i + 1] - 0.1], [*d[i], zd[i] - 0.1], [*d[i], zd[i] + altura], [*d[i + 1], zd[i + 1] + altura]),
            ]
            for q in quads:
                k = len(V)
                V += q
                Fs.append((k, k + 1, k + 2, k + 3))
                UV += [(s[i], 0), (s[i + 1], 0), (s[i + 1], 0.25), (s[i], 0.25)]
        total += li.length
    if not Fs:
        return None, 0.0
    me = bpy.data.meshes.new(nome)
    me.from_pydata([tuple(map(float, v)) for v in V], [], Fs)
    uv = me.uv_layers.new(name="UVMap")
    for f in me.polygons:
        for li_, vi in zip(f.loop_indices, f.vertices):
            uv.data[li_].uv = UV[vi]
    me.materials.append(MATS[material])
    ob = bpy.data.objects.new(nome, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = pai
    if elemento:
        ob["elemento"] = elemento
    return ob, round(float(total), 1)


def _corda(poli, p, ang, alcance=20.0):
    """Troço da reta por `p` com o ângulo `ang` dentro de `poli` que contém `p` (ou None)."""
    d = np.array([np.cos(ang), np.sin(ang)])
    ln = shapely.LineString([p - d * alcance, p + d * alcance])
    corte = poli.intersection(ln)
    pt = shapely.Point(p)
    for g in getattr(corte, "geoms", [corte]):
        if isinstance(g, shapely.LineString) and g.distance(pt) < 1e-6:
            return g
    return None


def passadeiras(centros, asfalto, xs, ys, Z, pai=None, nome="Passadeiras", largura=4.0, faixa=0.5, folga=0.35,
                cor=(0.84, 0.84, 0.80), elemento="caminhos", sobre=0.03, dentro=None, maximo=5.5):
    """Passadeiras de peões em barras (14 dez. 2026, pedido do Tiago: "quero ver linhas, passadeiras onde existam"),
    só nos sítios onde a ortofoto as mostra (`centros`, [(x, y)] ou [(x, y, rumo em graus)] traçados à mão nas
    quadrículas). Sem rumo, a travessia segue o rumo mais curto através do `asfalto`; tem `folga` m livre junto a cada
    bordo e no máximo `maximo` m centrados no ponto traçado (o asfalto vai de fachada a fachada e inclui passeios);
    as barras têm `faixa` m de largo, `faixa` m de intervalo, e `largura` m ao longo da rua (norma: 0,5 m e 4 m).
    Ficam `sobre` m acima do chão do MDT (Z na grelha xs, ys); com `dentro` (o disco), as barras que saem dele não
    entram. Devolve (objeto, [{centro, rumo_graus, comprimento_m,
    barras}])."""
    import bpy
    from scipy.interpolate import RegularGridInterpolator
    from .materiais import MATS, material as _material
    if "marca_estrada" not in MATS:
        _material("marca_estrada", cor, 0.6)
    zi = RegularGridInterpolator((ys, xs), Z, bounds_error=False, fill_value=None)
    V, Fs, info = [], [], []
    for c in centros:
        p = np.asarray(c[:2], float)
        rumos = np.radians([c[2]]) if len(c) > 2 else np.radians(np.arange(0, 180, 2))
        cordas = [(a, _corda(asfalto, p, a)) for a in rumos]
        cordas = [(a, g) for a, g in cordas if g is not None]
        if not cordas:
            continue
        a, g = min(cordas, key=lambda t: t[1].length)
        d = np.array([np.cos(a), np.sin(a)])           # rumo da travessia
        e = np.array([-d[1], d[0]])                    # ao longo da rua
        s0, s1 = sorted(float(np.dot(np.asarray(q) - p, d)) for q in g.coords[:2])
        s0, s1 = max(s0 + folga, -maximo / 2), min(s1 - folga, maximo / 2)
        n = int((s1 - s0 + faixa) // (2 * faixa))
        if n < 2:
            continue
        ini = (s0 + s1) / 2 - (n * 2 - 1) * faixa / 2   # barras centradas na rua
        feitas = 0
        for i in range(n):
            a0 = ini + 2 * i * faixa
            cantos = [p + d * u + e * w for u, w in ((a0, -largura / 2), (a0 + faixa, -largura / 2),
                                                      (a0 + faixa, largura / 2), (a0, largura / 2))]
            if dentro is not None and not all(dentro.contains(shapely.Point(q)) for q in cantos):
                continue
            k = len(V)
            for q in cantos:
                V.append((float(q[0]), float(q[1]), float(zi([[q[1], q[0]]])[0]) + sobre))
            Fs.append((k, k + 1, k + 2, k + 3))
            feitas += 1
        if feitas:
            info.append({"centro": [round(float(p[0]), 1), round(float(p[1]), 1)],
                         "rumo_graus": round(float(np.degrees(a)), 0), "comprimento_m": round(s1 - s0, 1),
                         "barras": feitas})
    if not Fs:
        return None, info
    me = bpy.data.meshes.new(nome)
    me.from_pydata(V, [], Fs)
    me.materials.append(MATS["marca_estrada"])
    ob = bpy.data.objects.new(nome, me)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = pai
    if elemento:
        ob["elemento"] = elemento
    return ob, info


# ---------------------------------------------------------------- cor local da ortofoto

def orto_cena(pasta):
    """dados/orto.jpg em cor linear (0–1), com o seu enquadramento na cena: (imagem, x0, y1, px por metro), onde x0 é
    o bordo poente e y1 o bordo norte (linha 0 da imagem). Usa dados/orto.json (meio, centro) se existir, senão o meio
    de dados/lidar.npz à volta da origem (como kit.quadricula)."""
    import json
    from pathlib import Path
    from PIL import Image
    pasta = Path(pasta)
    meta = json.loads((pasta / "dados" / "orto.json").read_text()) if (pasta / "dados" / "orto.json").exists() else {}
    im = np.asarray(Image.open(pasta / "dados" / "orto.jpg").convert("RGB"), np.float32) / 255.0
    im = np.where(im <= 0.04045, im / 12.92, ((im + 0.055) / 1.055) ** 2.4)
    lid = np.load(pasta / "dados" / "lidar.npz")
    if "meio" not in meta and "meio" not in lid.files:
        # grelha fora do centro (Melgaço, Lanhoso: x0, y0): a ortofoto cobre a grelha do LiDAR (como chao._orto)
        xs, ys, passo = _chao.grelha(lid)
        return im, xs[0] - passo / 2, ys[-1] + passo / 2, im.shape[1] / (len(xs) * passo)
    meio = meta.get("meio") or float(lid["meio"])
    cx, cy = meta.get("centro", (0.0, 0.0))
    return im, cx - meio, cy + meio, im.shape[1] / (2 * meio)


def cor_orto(obs, pasta, classes, forca=0.8, sigma_m=0.8, limites=(0.55, 1.6), excluir=("rocha",)):
    """Chão "pela ortofoto" (pedido do Tiago, 14 dez. 2026: "baseia as tuas texturas em ortofotomapas"), sem a colar:
    cada classe continua com a sua textura nítida e a cor média da PALETA, mas a cor por vértice passa a seguir a
    ortofoto, como razão entre a cor do sítio (alisada a `sigma_m` m) e a mediana da classe na ortofoto. Assim um
    quintal mais verde, um passeio mais claro ou uma rua mais escura ficam como na fotografia. As sombras (píxeis
    escuros e azulados, mais as copas) não contam: tomam a cor do vizinho ao sol mais próximo. `forca` mistura a razão
    com 1; `limites` corta-a por canal. Muda o atributo "Col" dos objetos `obs` ({classe: objeto}), menos `excluir`."""
    im, x0, y1, k = orto_cena(pasta)
    lum = im.mean(2)
    azul = im[..., 2] - (im[..., 0] + im[..., 1]) / 2
    som = (lum < np.percentile(lum, 18)) & (azul > -0.01)
    # telhados que a maqueta não tem (laranja-avermelhados) também não dão a cor ao chão
    som |= (im[..., 0] - im[..., 1] > 0.06) & (im[..., 0] > im[..., 2] * 1.6)
    if som.any() and not som.all():
        _, (ri, ci) = ndi.distance_transform_edt(som, return_indices=True)
        im = im[ri, ci]
    s = sigma_m * k
    lis = np.stack([ndi.gaussian_filter(im[..., c], s, mode="nearest") for c in range(3)], -1)
    H, W = lum.shape
    Yi, Xi = np.mgrid[0:H, 0:W]
    out = {}
    for nome, ob in obs.items():
        if nome in excluir or nome not in classes or ob is None:
            continue
        g = classes[nome]
        # mediana da classe na ortofoto (amostra de até 40 mil píxeis dentro do polígono, sem as sombras)
        xa, ya = x0 + (Xi[::4, ::4] + 0.5) / k, y1 - (Yi[::4, ::4] + 0.5) / k
        m = shapely.contains_xy(g, xa, ya) & ~som[::4, ::4]
        if m.sum() < 50:
            continue
        med = np.median(im[::4, ::4][m], axis=0)
        me = ob.data
        V = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        c_ = np.clip(((V[:, 0] - x0) * k).astype(int), 0, W - 1)
        r_ = np.clip(((y1 - V[:, 1]) * k).astype(int), 0, H - 1)
        raz = np.clip(lis[r_, c_] / np.maximum(med, 1e-4), *limites)
        raz = 1 + forca * (raz - 1)
        ca = me.color_attributes.get("Col")
        if ca is None:
            continue
        cor = np.empty(len(me.vertices) * 4, np.float32)
        ca.data.foreach_get("color", cor)
        cor = cor.reshape(-1, 4)
        cor[:, :3] *= raz
        ca.data.foreach_set("color", cor.ravel())
        out[nome] = [round(float(v), 3) for v in med]
    return out


def quintais_pela_orto(pasta, classes, zona, alvo=("erva", "terra", "saibro"), verde_min=0.01, copa_m=1.5,
                       raio=3, area_min=4.0):
    """Chão entre as casas pela ortofoto (14 dez. 2026; o Tiago: "as ruas não se entendem"): dentro de `zona` (a vila
    à volta das casas), o que as classes `alvo` tinham (bege de erva e terra, em quadrados de 1 m, que se lia como
    mais ruas) passa a sair da ortofoto e do LiDAR, píxel a píxel (0,5 m): debaixo de copas (classes 3–5 a mais de
    `copa_m` m) mato de jardim, verde relva de quintal, castanho terra de horta, claro e neutro pátio calcetado
    ("calcada"); as sombras tomam a classe do vizinho ao sol. Filtro de maioria de
    `raio` células e polígonos alisados. Ruas, passeios e o resto do chão ficam como estavam. Devolve as classes."""
    from pathlib import Path
    lid = np.load(Path(pasta) / "dados" / "lidar.npz")
    xs, ys, passo = _chao.grelha(lid)
    mdt, mds, cls = lid["mdt"] / 100.0, lid["mds"] / 100.0, lid["classe"]
    o = _chao._orto(pasta, len(xs), len(ys))
    verde = o[..., 1] - (o[..., 0] + o[..., 2]) / 2
    copa = (cls >= 3) & (cls <= 5) & (mds - mdt > copa_m)
    nomes = ["calcada", "relva", "mato", "terra"]
    lum = o.mean(2)
    sat = o.max(2) - o.min(2)
    quente = o[..., 0] - o[..., 2]
    # sombra (escura e azulada) = −2: toma a classe do vizinho ao sol mais próximo
    rot = np.full(mdt.shape, -2, int)
    rot[(lum > 0.5) & (sat < 0.07)] = 0                       # pátio claro e neutro
    rot[(quente > 0.03) & (lum < 0.62)] = 3                   # horta ou terreno seco (castanho)
    rot[verde > verde_min] = 1                                # quintal verde
    rot[copa] = 2                                             # árvores de jardim
    rot[(cls == 6) & (mds - mdt > 2.0)] = 0                   # telhado do LiDAR: debaixo da casa, pátio neutro (não terra)
    sol = rot != -2
    if sol.any() and not sol.all():
        _, (ri, ci) = ndi.distance_transform_edt(~sol, return_indices=True)
        rot = rot[ri, ci]
    fix = lambda g: shapely.set_precision(shapely.make_valid(g), 0.01)  # noqa: E731 (as classes vêm de muitas operações)
    classes = {n: fix(g) for n, g in classes.items()}
    alvo_g = fix(shapely.union_all([classes[n] for n in alvo if n in classes]).intersection(fix(zona)))
    if alvo_g.is_empty:
        return classes
    X, Y = np.meshgrid(xs, ys)
    dentro = shapely.contains_xy(alvo_g.buffer(passo), X, Y)
    rot = _chao.maioria(np.where(dentro, rot, -1), len(nomes), raio=raio)
    rot[~dentro] = -1
    novos = _chao.raster_para_poligonos(rot, xs[0], ys[0], passo, nomes, area_min=area_min, simplificar=0.25, alisar=0.5)
    novos = {n: fix(g) for n, g in novos.items()}
    P = _chao._so_poligonos
    out = {n: P(g.difference(alvo_g)) for n, g in classes.items()}
    for n in nomes:
        g = P(novos.get(n, shapely.Polygon()).intersection(alvo_g))
        out[n] = P(out.get(n, shapely.Polygon()).union(g))
    # o que sobrar (bordos) fica pátio
    resto = alvo_g.difference(shapely.union_all([novos.get(n, shapely.Polygon()) for n in nomes]))
    out["calcada"] = P(out["calcada"].union(P(resto)))
    return {n: g for n, g in out.items() if not g.is_empty}


# ---------------------------------------------------------------- solo pela ortofoto (modelo do castillos.site)

def textura_solo_orto(pasta, raio, px=2048, copa_m=None, clarear=0.75, tom=(1.12, 1.0, 0.80), sat=1.15,
                      centro=(0.0, 0.0), copas_ficam=False):
    """Textura do solo natural à maneira do castillos.site (pedido do Tiago, 14 dez. 2026: "e se for como é no
    castillos.site?"): a ortofoto recortada ao quadrado do disco (±`raio` m), em sRGB, linha 0 = sul (para a UV de
    cima). Tira o que não é chão: os telhados do LiDAR (classe 6) e, se `copa_m`, as copas acima de `copa_m` m tomam a
    cor do chão vizinho mais próximo; as sombras (escuras e azuladas) clareiam até `clarear` da luminância do vizinho
    ao sol; por fim tira o azul da neblina (`tom`, `sat`). Devolve (imagem px×px×3, x0, y0, lado)."""
    from pathlib import Path
    from PIL import Image
    pasta = Path(pasta)
    im, X0, Y1, k = orto_cena(pasta)                       # linear, norte em cima
    lid = np.load(pasta / "dados" / "lidar.npz")
    xs, ys, passo = _chao.grelha(lid)
    H, W = im.shape[:2]
    # máscaras do LiDAR à resolução da ortofoto (linha 0 = norte)
    Yi, Xi = np.mgrid[0:H, 0:W]
    xa, ya = X0 + (Xi + 0.5) / k, Y1 - (Yi + 0.5) / k
    ci = np.clip(np.round((xa - xs[0]) / passo).astype(int), 0, len(xs) - 1)
    ri = np.clip(np.round((ya - ys[0]) / passo).astype(int), 0, len(ys) - 1)
    alt = (lid["mds"] - lid["mdt"]) / 100.0
    cls = lid["classe"]
    tira = (cls[ri, ci] == 6) & (alt[ri, ci] > 2.0)
    if copa_m is not None:
        tira |= (cls[ri, ci] >= 3) & (cls[ri, ci] <= 5) & (alt[ri, ci] > copa_m)
    tira = ndi.binary_dilation(tira, iterations=2)
    # com `copas_ficam`, as copas do LiDAR (3–5, acima de 2 m) não contam como sombra: ficam verde-escuras como na
    # ortofoto, em vez de cinzento malhado (Guimarães: o parque é quase todo arvoredo)
    copa_px = ((cls[ri, ci] >= 3) & (cls[ri, ci] <= 5) & (alt[ri, ci] > 2.0)) if copas_ficam else np.zeros_like(tira)
    if tira.any() and not tira.all():
        # convolução normalizada em várias escalas (sem os borrões em Voronoi do vizinho mais próximo):
        # cada buraco toma a média alisada do chão à volta, da escala fina à larga
        ok = (~tira).astype(np.float32)
        cheio = im.copy()
        falta = tira.copy()
        for sig in (0.8, 2.0, 5.0, 12.0, 30.0):
            s = sig * k
            num = np.stack([ndi.gaussian_filter(im[..., c] * ok, s) for c in range(3)], 2)
            den = ndi.gaussian_filter(ok, s)[..., None]
            pega = falta & (den[..., 0] > 0.15)
            cheio[pega] = (num / np.maximum(den, 1e-6))[pega]
            falta &= ~pega
        if falta.any():
            _, (a, b) = ndi.distance_transform_edt(falta, return_indices=True)
            cheio[falta] = cheio[a, b][falta]
        im = np.where(tira[..., None], cheio, im)
    # sombras: escuras face ao chão à volta (25 m) ou azuladas e escuras. Tomam a cor do chão ao sol mais perto
    # (convolução normalizada, 2–8 m) e só guardam o pormenor fino da própria sombra (razão à média local, ±20 %),
    # para não ficarem manchas azuis nem cinzentas onde o visor já desenha a sombra das casas e das árvores
    lum = im.mean(2)
    azul = im[..., 2] - (im[..., 0] + im[..., 1]) / 2
    med = ndi.median_filter(lum[::4, ::4], size=max(3, int(25 * k / 4)))
    med = ndi.zoom(med, (H / med.shape[0], W / med.shape[1]), order=1)[:H, :W]
    som = ((lum < 0.62 * med) | ((lum < np.percentile(lum, 30)) & (azul > 0.0))) & ~tira & ~copa_px
    som = ndi.binary_closing(ndi.binary_opening(som, iterations=1), iterations=2)
    if som.any() and not som.all():
        ok = (~som & ~tira & ~copa_px).astype(np.float32)
        viz = im.copy()
        falta = som.copy()
        for sig in (2.0, 4.0, 8.0, 20.0):
            sg = sig * k
            num = np.stack([ndi.gaussian_filter(im[..., c] * ok, sg) for c in range(3)], 2)
            den = ndi.gaussian_filter(ok, sg)[..., None]
            pega = falta & (den[..., 0] > 0.2)
            viz[pega] = (num / np.maximum(den, 1e-6))[pega]
            falta &= ~pega
        detalhe = np.clip(lum / np.maximum(ndi.gaussian_filter(lum, 1.0 * k), 1e-3), 0.8, 1.2)[..., None]
        alvo = viz * (clarear + (1 - clarear) * 0.85) * detalhe
        sm = np.clip(ndi.gaussian_filter(som.astype(np.float32), 0.6 * k), 0, 1)[..., None]
        im = im * (1 - sm) + alvo * sm
    # equilíbrio de cor: a ortofoto aérea vem azulada pela neblina (no disco de Penela, B/média 1,20 nos claros);
    # como albedo sob a luz do visor fica cinzento-azulado. Ganhos por canal para a razão `tom` (chão seco quente,
    # entre o neutro e a paleta das classes), com a mesma luminância média, e saturação `sat`
    lum = im.mean(2)
    claros = lum > np.percentile(lum, 40)
    razao = im[claros].mean(0) / im[claros].mean()
    im = im * (np.asarray(tom, np.float32) / razao)
    cinz = im.mean(2, keepdims=True)
    im = np.clip(cinz + (im - cinz) * sat, 0, None)
    if copa_px.any():
        # as copas que ficam vêm azuladas da ortofoto: tomam um verde-oliva de sombra de árvore com a mesma luminância
        # (no máximo 0,08 linear), para o chão debaixo das árvores do modelo não ficar azul-petróleo
        oliva = np.array([0.30, 0.34, 0.20], np.float32) ** 2.2
        oliva = oliva / oliva.mean()
        verde = np.minimum(im.mean(2, keepdims=True), 0.08) * oliva
        sc = ndi.binary_erosion(copa_px, iterations=1)
        sc = np.clip(ndi.gaussian_filter(sc.astype(np.float32), 0.3 * k), 0, 1)[..., None]
        im = im * (1 - sc) + verde * sc
    # recorte ao quadrado do disco e passagem a sRGB, linha 0 = sul
    cx, cy = centro
    l, r = int((cx - raio - X0) * k), int((cx + raio - X0) * k)
    t, b = int((Y1 - cy - raio) * k), int((Y1 - cy + raio) * k)
    if l < 0 or t < 0 or r > W or b > H:          # o quadrado do disco sai da ortofoto: borda com o pixel do bordo
        pad = max(-l, -t, r - W, b - H, 0)
        im = np.pad(im, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        l, r, t, b = l + pad, r + pad, t + pad, b + pad
    im = np.clip(im[t:b, l:r], 0, 1)
    srgb = np.where(im <= 0.0031308, im * 12.92, 1.055 * im ** (1 / 2.4) - 0.055)
    out = np.asarray(Image.fromarray((srgb * 255).astype(np.uint8)).resize((px, px), Image.LANCZOS), np.float32) / 255
    return out[::-1].copy(), cx - raio, cy - raio, 2 * raio


def solo_orto(obs, pasta, raio, nomes=("relva", "erva", "mato", "terra", "saibro"), px=2048, rug=0.95,
              centro=(0.0, 0.0), tingir=None, **kw):
    """Troca o material dos objetos do chão natural `nomes` ({classe: objeto} de solo.objetos) por um só material
    "chao_solo" com a ortofoto limpa (textura_solo_orto) e UV de cima no quadrado do disco. As ruas, calçadas, lajes e
    rocha continuam peças nítidas com as suas texturas. A cor por vértice dos objetos fica (variação larga ±5 %).
    No visor, o grão fino (detalheChao) vai por cima, como no castillos.site. `tingir` ({classe: cor sRGB}) leva a
    média dessa classe à cor dada pela cor por vértice, ficando o desenho da ortofoto (Melgaço: o pátio relvado das
    condições, G16, que a ortofoto de verão mostra seco). Devolve o nome do material."""
    from .materiais import MATS, material
    from .texturas import imagem
    t, x0, y0, L = textura_solo_orto(pasta, raio, px=px, centro=centro, **kw)
    if "chao_solo" not in MATS:
        material("chao_solo", (1, 1, 1), rug, imagem("chao_solo", t), vcor=True)
    tl = t ** 2.2
    for nome in nomes:
        ob = obs.get(nome)
        if ob is None:
            continue
        me = ob.data
        me.materials.clear()
        me.materials.append(MATS["chao_solo"])
        V = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        lv = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", lv)
        uv = np.stack([(V[lv, 0] - x0) / L, (V[lv, 1] - y0) / L], 1)
        me.uv_layers[0].data.foreach_set("uv", uv.astype(np.float32).ravel())
        if tingir and nome in tingir:
            n = tl.shape[0]
            vu = np.clip(((V[:, 0] - x0) / L * n).astype(int), 0, n - 1)
            vv = np.clip(((V[:, 1] - y0) / L * n).astype(int), 0, n - 1)
            media = tl[vv, vu].mean(0)
            ganho = np.clip(np.asarray(tingir[nome], float) ** 2.2 / np.maximum(media, 1e-4), 0.4, 2.5)
            ca = me.color_attributes["Col"]
            C = np.empty(len(ca.data) * 4, np.float32)
            ca.data.foreach_get("color", C)
            C = C.reshape(-1, 4)
            C[:, :3] *= ganho
            ca.data.foreach_set("color", C.ravel())
    return "chao_solo"
