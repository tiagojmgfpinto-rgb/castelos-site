"""Ponte pedonal da EN202 e os dois encontros de cantaria (fotografia 49, Street View).

Tabuleiro medido no LiDAR: cota 35,1, 5,6 m de largura, rodado 6,3° em relação ao eixo este-oeste.
Na nuvem os muros dos dois lados estão a x −67,5 e −49 (18,5 m); pelas proporções da fotografia o vão entre encontros é de
9,5 m (condição da planta: 10,5 ± 1 m) e fica encostado ao passeio nascente.
"""
import math

import numpy as np

from . import portas
from .arq import K, Peca, Plano, ret

VAO = 9.6
CENTRO = (-58.4, -130.71)          # meio do vão, na face sul
NORMAL = (-0.11, -0.994)          # virada a sul, para quem vem pela estrada; s positivo = poente
LARG = 5.6
ZE, ZT = 27.7, 35.1               # estrada e tabuleiro
ESTE, OESTE = -48.3, -68.3        # até onde os encontros entram nos panos (x)


def _grade(p, P, s0, s1, d, alt=1.4):
    """Guarda de barras verticais finas, com prumos a 2,5 m."""
    for z in (ZT + 0.10, ZT + alt):
        p.barra(P.p(s0, z, d), P.p(s1, z, d), 0.045, "aco_ponte")
    n = int(round((s1 - s0) / 0.14))
    for i in range(n + 1):
        s = s0 + (s1 - s0) * i / n
        prumo = i % 18 == 0 or i == n
        p.barra(P.p(s, ZT - (0.05 if prumo else -0.10), d), P.p(s, ZT + alt, d), 0.055 if prumo else 0.018, "aco_ponte")


def _linha(p, P, pts, d, lado=0.075):
    for a, b in zip(pts[:-1], pts[1:]):
        p.barra(P.p(a[0], a[1], d), P.p(b[0], b[1], d), lado, "ferro_forjado")


def _torre(p, P, s, w, d, alt, remate):
    """Silhueta de torre em ferro: dois arcos para fora, ombros e o corpo do meio mais alto."""
    h = ZT + 1.95
    for sg in (-1, 1):
        arco = [(s + sg * w * (0.72 + 0.28 * math.sin(a)), ZT + 1.0 + (h - ZT - 1.0) * math.cos(a)) for a in np.linspace(0, math.pi / 2, 6)]
        _linha(p, P, arco + [(s + sg * w, ZT - 0.05)], d)
        _linha(p, P, [(s + sg * w * 0.72, h), (s + sg * w * 0.72, ZT - 0.05)], d, 0.055)
        _linha(p, P, [(s + sg * w * 0.72, h), (s + sg * w * 0.28, h), (s + sg * w * 0.28, ZT + alt)], d)
    r = 0.44 if remate else 0.28
    _linha(p, P, [(s - w * r, ZT + alt), (s + w * r, ZT + alt)], d)


def encontro(p, P, lado, s_fora):
    """Encontro de silharia; lado = −1 nascente, +1 poente. A face para a estrada fica em s = lado × VAO/2."""
    a = lado * VAO / 2
    s0, s1 = sorted((a, s_fora))
    sil, cor = "salva_silhar", "salva_cornija"
    corpo = ret(s0, s1, ZE - 1.0, ZT - 1.25)
    porta = None
    if lado > 0:  # porta alta e escura, virada a sul (foto 49)
        porta = ret(a + 1.95, a + 3.8, ZE - 0.02, ZE + 3.5)
        p.extr(P.face, corpo.difference(porta), -0.45, 0.0, sil)
        p.extr(P.face, corpo, -LARG, -0.45, sil)
        p.caixa(P, a + 1.95, a + 3.8, ZE + 0.02, ZE + 3.5, -0.44, -0.40, "vao_sombra")
        p.caixa(P, a + 2.8, a + 3.77, ZE + 0.04, ZE + 3.46, -0.36, -0.28, "madeira_porta")
        p.caixa(P, a + 1.75, a + 4.0, ZE + 3.5, ZE + 3.9, -0.3, 0.03, cor)
    else:
        p.extr(P.face, corpo, -LARG, 0.0, sil)
        for q, mat in ((a - 2.35, "vidro_escuro"), (a - 4.20, "reboco")):  # cartazes
            p.caixa(P, q, q + 1.75, ZE + 1.75, ZE + 5.6, -0.05, 0.06, "ferro_forjado")
            p.caixa(P, q + 0.06, q + 1.69, ZE + 1.81, ZE + 5.54, 0.05, 0.085, mat)
    # pilastra de canto em silhares e soco
    q = sorted((a - lado * 0.05, a + lado * 0.62))
    p.fiadas(P, q[0], q[1], ZE - 0.3, ZT - 1.25, -0.6, 0.06, cor, 0.45, junta=0.014)
    # moldura na base da cornija e o bloco corrido por cima, até à cota do tabuleiro
    b0, b1 = sorted((a - lado * 0.10, s_fora))
    p.extr(P.face, ret(b0, b1, ZT - 1.25, ZT - 1.05), -LARG - 0.16, 0.16, cor)
    b0, b1 = sorted((a - lado * 0.04, s_fora))
    p.escorridos(P, b0, b1, ZT - 1.25, 2.6, 0.082, 0.3 * lado)
    b0, b1 = sorted((a + lado * 0.02, s_fora))
    p.extr(P.face, ret(b0, b1, ZT - 1.05, ZT - 0.16), -LARG - 0.04, 0.04, cor)
    b0, b1 = sorted((a - lado * 0.06, s_fora))
    p.extr(P.face, ret(b0, b1, ZT - 0.16, ZT), -LARG - 0.12, 0.12, "lajeado_porta")


def construir(pai):
    if "salva_silhar" not in K.MATS:
        portas.materiais()
    p = Peca()
    P = Plano(CENTRO, NORMAL)
    v = VAO / 2
    leste, oeste = [(x - CENTRO[0]) / P.t[0] for x in (ESTE, OESTE)]
    encontro(p, P, -1, leste)
    encontro(p, P, 1, oeste)
    # vigas de alma cheia com banzos e reforços verticais, e a laje do tabuleiro
    for d, fora in ((-0.10, 1), (-LARG + 0.10, -1)):
        f = lambda a, b: sorted((d + fora * a, d + fora * b))
        x0, x1 = -v + 0.03, v - 0.03
        p.caixa(P, x0, x1, ZT - 1.50, ZT - 0.10, *f(-0.05, 0.0), "aco_ponte")
        for z0, z1 in ((ZT - 1.62, ZT - 1.50), (ZT - 0.10, ZT - 0.02)):
            p.caixa(P, x0, x1, z0, z1, *f(-0.16, 0.16), "aco_ponte")
        n = max(4, int(round(VAO / 2.2)))
        for i in range(1, n):
            s = -v + VAO * i / n
            p.caixa(P, s - 0.035, s + 0.035, ZT - 1.48, ZT - 0.12, *f(0.0, 0.12), "aco_ponte")
    p.caixa(P, -v + 0.03, v - 0.03, ZT - 0.42, ZT - 0.12, -LARG + 0.17, -0.17, "aco_ponte")
    p.caixa(P, -v - 0.02, v + 0.02, ZT - 0.10, ZT + 0.01, -LARG + 0.29, -0.29, "lajeado_porta")
    # guardas de barras a todo o comprimento, dos dois lados
    for d in (-0.42, -LARG + 0.42):
        _grade(p, P, -v - 5.0, v + 5.0, d)
    # guarda antiga de ferro com cruzes, por fora da viga sul (foto 49)
    d = 0.02
    for z in (ZT + 0.12, ZT + 1.05):
        p.barra(P.p(-v - 0.2, z, d), P.p(v + 0.6, z, d), 0.06, "ferro_forjado")
    n = max(4, int(round(VAO / 2.2)))
    for i in range(n + 1):
        s = -v + VAO * i / n
        p.barra(P.p(s, ZT - 0.05, d), P.p(s, ZT + 1.05, d), 0.06, "ferro_forjado")
        if i < n:
            s2 = s + VAO / n
            for a, b in (((s, ZT + 0.12), (s2, ZT + 0.95)), ((s, ZT + 0.95), (s2, ZT + 0.12))):
                p.barra(P.p(*a, d), P.p(*b, d), 0.022, "ferro_forjado")
    # três torres e a moldura escura; posições em fração do vão, como na fotografia (da esquerda para a direita)
    d = -0.24
    pos = lambda f: v - f * VAO
    _torre(p, P, pos(0.155), 0.86, d, 2.75, True)
    _torre(p, P, pos(0.40), 0.80, d, 2.2, False)
    _torre(p, P, pos(0.64), 0.62, d, 2.2, False)
    a, b, c = pos(0.705), pos(0.835), pos(1.03)
    for s in (a, b):
        _linha(p, P, [(s, ZT - 0.05), (s, ZT + 2.1), (s - 0.10, ZT + 2.5)], d, 0.085)
    for z in (1.15, 1.6):
        _linha(p, P, [(a, ZT + z), (b, ZT + z)], d)
    _linha(p, P, [(b, ZT + 1.45), (c, ZT + 1.38), (c, ZT + 0.02)], d, 0.085)
    # pilaretes de aço na berma do passeio, à direita (foto 49)
    for t in np.linspace(0, 1, 9):
        x, y = -55.1 - 2.1 * t, -133.5 - 13.5 * t
        zt = float(K.cota_t(x, y))
        p.torno((x, y, zt - 0.15), [(0.06, 0), (0.06, 1.0), (0.05, 1.03)], "pilarete", k=10)
    p.objeto("Ponte_EN202", "ponte_en202", pai)
    z = lambda s0, s1, d0, d1: np.array([P.p(s, 0, d)[:2] for s, d in ((s0, d0), (s1, d0), (s1, d1), (s0, d1))])
    return {"ponte_en202": [z(leste, oeste, 1.0, -LARG - 1.0), z(-v + 1, v - 1, -LARG - 14, 10)]}
