"""Texturas próprias do Lanhoso (dezembro de 2026, pedido do Tiago: "texturas do solo, das telhas e das próprias
árvores"): telha de canudo com UV ao longo da pendente, folhagem das copas, erva, mato, terra, saibro e escorrências
do granito do monte. Ficam aqui e não no kit (o kit partilhado é mexido num só thread, para os PR não chocarem).

Todas as texturas repetem sem costura (ruído periódico) e devolvem (cor, altura); a média da cor fica na cor dada."""
import math

import mathutils
import numpy as np


def ruido_ciclico(n, g, semente):
    """Ruído de valor periódico (n px, grelha g x g): a textura repete-se sem costura."""
    r = np.random.default_rng(semente).random((g, g))
    t = np.arange(n) * g / n
    i = np.floor(t).astype(int)
    f = t - i
    f = f * f * (3 - 2 * f)
    i1 = (i + 1) % g
    a = r[i][:, i] * (1 - f)[None, :] + r[i][:, i1] * f[None, :]
    b = r[i1][:, i] * (1 - f)[None, :] + r[i1][:, i1] * f[None, :]
    return a * (1 - f)[:, None] + b * f[:, None]


def fbm_ciclico(n, g0, semente, oit=4):
    s, amp, tot, g = 0.0, 1.0, 0.0, g0
    for o in range(oit):
        if g > n:
            break
        s = s + amp * ruido_ciclico(n, g, semente + o)
        tot += amp
        amp *= 0.5
        g *= 2
    return s / tot


def _media(tex, cor):
    tex = tex * (np.array(cor) / tex.reshape(-1, 3).mean(0))[None, None]
    return np.clip(tex, 0, 1)


def textura_telha_canudo(cor, n=1024, canais=7, fiadas=8, semente=11, liquen=0.10, sujidade=0.35, escura=0.04,
                         liquen_cor=(0.70, 0.68, 0.58)):
    """Telha de canudo para 3 m por imagem (uv_telhas: u ao longo do beirado, v a subir a pendente): cobertores
    convexos e canais côncavos alternados, fiadas desencontradas, cada telha com o seu tom, sombra debaixo do bico da
    telha de cima, terra nos canais e líquen em manchas (igual à de Guimarães 0.13, fotos aéreas do santuário)."""
    rr = np.random.default_rng(semente)
    yy, xx = np.mgrid[0:n, 0:n] / n
    uu = xx * canais
    kc = np.round(uu).astype(int) % canais
    kk = np.floor(uu).astype(int) % canais
    xc = uu - np.round(uu)
    desl_c, desl_k = rr.uniform(0, 1, canais), rr.uniform(0, 1, canais)
    larg = 0.29
    em_cob = np.abs(xc) < larg
    col = np.where(em_cob, kc, kk + canais)
    vv = yy * fiadas + np.where(em_cob, desl_c[kc], desl_k[kk])
    fil = np.floor(vv).astype(int) % fiadas
    vp = vv - np.floor(vv)
    jit = rr.uniform(-0.03, 0.03, (2 * canais, fiadas))[col, fil]
    lg = larg * (1.0 - 0.10 * vp)
    x = np.clip((xc + jit) / lg, -1, 1)
    em_cob = np.abs(xc + jit) < lg
    xk = np.clip((np.abs(xc) - larg) / (0.5 - larg), 0, 1)
    nz = np.sqrt(np.clip(1 - x * x, 0, 1))
    alt = np.where(em_cob, 0.35 + 0.55 * nz, 0.30 - 0.20 * np.sin(np.pi / 2 * xk)) + 0.12 * vp
    luz_cob = 0.80 + 0.30 * nz - 0.16 * x - 0.35 * np.clip((np.abs(x) - 0.82) / 0.18, 0, 1)
    luz_can = 0.68 + 0.10 * xk - 0.25 * np.clip(1 - xk / 0.25, 0, 1)
    luz = np.where(em_cob, luz_cob, luz_can)
    sombra = 1 - np.where(em_cob, 0.35, 0.25) * np.clip((vp - 0.84) / 0.16, 0, 1) ** 1.4
    bico = 1 + 0.12 * np.clip(1 - vp / 0.06, 0, 1) * em_cob
    val = np.exp(rr.normal(0, 0.10, (2 * canais, fiadas)))
    mat = 1 + rr.normal(0, 0.025, (2 * canais, fiadas, 3))
    val[rr.random((2 * canais, fiadas)) < escura] *= 0.72
    f = (val[col, fil] * luz * sombra * bico)[..., None] * mat[col, fil]
    g1 = fbm_ciclico(n, 8, semente + 1)
    g2 = fbm_ciclico(n, 32, semente + 2)
    suj = np.clip((g1 - 0.42) / 0.25, 0, 1) * sujidade * np.where(em_cob, 0.5, 1.0)
    f = f * (1 - suj[..., None] * np.array([0.42, 0.40, 0.38]))
    g3 = fbm_ciclico(n, 64, semente + 3)
    lq = np.clip((g3 * (0.7 + 0.6 * g2) - (1 - liquen) * 0.95) / 0.06, 0, 1) * np.where(em_cob, 1.0, 0.5)
    tex = np.array(cor)[None, None] * f
    tex = tex * (1 - 0.55 * lq[..., None]) + np.array(liquen_cor)[None, None] * 0.55 * lq[..., None]
    grao = fbm_ciclico(n, 256, semente + 4, oit=2)
    tex = tex * (0.95 + 0.10 * grao)[..., None]
    return _media(tex, cor), alt + 0.02 * grao


def uv_telhas(ob, escala, prefixo="telha"):
    """Nas águas de telhado (materiais «telha*»), u ao longo do beirado e v a subir a pendente, para os canudos
    descerem a água; o resto do objeto fica com a UV que já tinha."""
    me = ob.data
    if not me.uv_layers:
        return
    nomes = [s.material.name if s.material else "" for s in ob.material_slots]
    if not any(nm.startswith(prefixo) for nm in nomes):
        return
    uv = me.uv_layers.active.data
    for poly in me.polygons:
        n = poly.normal
        if not (nomes[poly.material_index].startswith(prefixo) and 0.15 < abs(n.z) < 0.995):
            continue
        tg = mathutils.Vector((-n.y, n.x, 0.0)).normalized()
        bt = n.cross(tg)
        if bt.z < 0:
            bt = -bt
        for li in poly.loop_indices:
            co = ob.matrix_world @ me.vertices[me.loops[li].vertex_index].co
            uv[li].uv = (co.dot(tg) / escala, co.dot(bt) / escala)


def textura_folhagem(n=512, semente=5):
    """Folhagem das copas (c. 2,5 m por imagem): tufos de folhas claros ao sol e buracos escuros entre eles, sem cor
    (média 1; a cor vem da cor por vértice de cada árvore). Altura para o mapa de normais (os tufos em relevo)."""
    rr = np.random.default_rng(semente)
    tufos = fbm_ciclico(n, 16, semente, oit=3)
    folhas = fbm_ciclico(n, 64, semente + 7, oit=3)
    pontos = rr.random((n, n))
    alt = 0.6 * tufos + 0.4 * folhas
    luz = 0.72 + 0.65 * np.clip((alt - 0.35) / 0.35, 0, 1)
    luz = np.where(pontos > 0.985, luz * 1.25, luz)            # folhas soltas ao sol
    buraco = np.clip((0.36 - alt) / 0.08, 0, 1)
    luz = luz * (1 - 0.28 * buraco)                             # buracos entre os tufos (sem pintas pretas)
    hue = fbm_ciclico(n, 8, semente + 3)
    t = np.stack([luz * (0.92 + 0.14 * hue), luz, luz * (0.90 + 0.10 * (1 - hue))], -1)   # verdes variados
    return np.clip(t / t.reshape(-1, 3).mean(0), 0, 2.5), alt


def textura_erva(cor, n=512, metros=6.0, semente=19, seca=0.35):
    """Erva do monte: pés de erva em tufos (verde e palha), terra entre eles e pedrinhas."""
    rr = np.random.default_rng(semente)
    g = fbm_ciclico(n, int(metros), semente, oit=5)
    tufo = fbm_ciclico(n, int(metros * 10), semente + 1, oit=3)
    fio = ruido_ciclico(n, n // 2, semente + 2)
    palha = np.clip((g - (1 - seca)) / 0.18, 0, 1)
    verde = np.array([0.82, 1.06, 0.72])
    seco = np.array([1.12, 1.06, 0.86])
    t = verde[None, None] * (1 - palha[..., None]) + seco[None, None] * palha[..., None]
    tufo2 = fbm_ciclico(n, int(metros * 3), semente + 5, oit=3)
    t = t * (0.45 + 0.75 * tufo + 0.35 * tufo2 + 0.25 * fio)[..., None]   # dois tamanhos de tufo, mais contraste
    terra = np.clip((0.32 - tufo) / 0.10, 0, 1)
    t = t * (1 - terra[..., None]) + np.array([0.95, 0.85, 0.72])[None, None] * 0.85 * terra[..., None]
    pedra = rr.random((n, n)) > 0.996
    t = np.where(pedra[..., None], np.array([1.15, 1.13, 1.08]), t)
    return _media(t * np.array(cor), cor), 0.7 * tufo + 0.3 * fio


def textura_mato(cor, n=512, metros=8.0, semente=11):
    """Mato e chão do pinhal: tojo e urze em moitas escuras, caruma castanha entre elas."""
    g = fbm_ciclico(n, int(metros * 2), semente, oit=5)
    moita = fbm_ciclico(n, int(metros * 4), semente + 1, oit=4)
    fio = ruido_ciclico(n, n // 2, semente + 2)
    em_moita = np.clip((moita - 0.48) / 0.12, 0, 1)
    caruma = np.array([1.30, 1.05, 0.80])
    verde = np.array([0.80, 1.05, 0.75])
    t = caruma[None, None] * (1 - em_moita[..., None]) + verde[None, None] * em_moita[..., None]
    t = t * (0.70 + 0.35 * g + 0.25 * fio)[..., None]
    sombra = np.clip((moita - 0.62) / 0.12, 0, 1)
    t = t * (1 - 0.30 * sombra[..., None])
    return _media(t * np.array(cor), cor), 0.6 * moita + 0.4 * fio


def textura_terra(cor, n=512, metros=6.0, semente=23, pedras=0.006):
    """Terra batida e saibro: grão fino, manchas húmidas, pedrinhas claras com sombra."""
    rr = np.random.default_rng(semente)
    g = fbm_ciclico(n, int(metros * 1.5), semente, oit=6)
    grao = ruido_ciclico(n, n // 2, semente + 3)
    t = (0.82 + 0.30 * g + 0.10 * grao)[..., None] * np.ones(3)
    pedra = rr.random((n, n)) > 1 - pedras
    from scipy import ndimage as ndi
    pedra = ndi.binary_dilation(pedra, iterations=1)
    sombra = ndi.shift(pedra.astype(float), (1, 1), mode="grid-wrap") * (~pedra)
    t = np.where(pedra[..., None], t * 1.22, t) * (1 - 0.25 * sombra[..., None])
    return _media(t * np.array(cor), cor), 0.6 * g + 0.4 * pedra


def escorrencias(tex, semente=31, forca=0.16):
    """Riscas escuras e compridas no granito nu (água a escorrer pela laje, fotos aéreas 34–37): ruído esticado
    num dos eixos da imagem, e manchas claras de líquen."""
    n = tex.shape[0]
    risca = ruido_ciclico(n, 8, semente)[:, :1] * np.ones((1, n))      # constante ao longo de u, varia em v
    risca = 0.6 * risca + 0.4 * (ruido_ciclico(n, 32, semente + 1)[:, :1] * np.ones((1, n)))
    modula = fbm_ciclico(n, 4, semente + 2)
    esc = np.clip((risca - 0.55) / 0.18, 0, 1) * np.clip((modula - 0.35) / 0.3, 0, 1) * forca
    fenda = np.clip(1 - np.abs(ruido_ciclico(n, 6, semente + 3) - 0.5) / 0.010, 0, 1) * 0.15
    t = tex * (1 - esc[..., None]) * (1 - fenda[..., None])
    return np.clip(t, 0, 1)
