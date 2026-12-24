"""Igreja Matriz e igreja da Misericórdia.

As medidas saem das fotografias 80, 81 e 82 (câmara e cotas resolvidas em conjunto, erro médio de 1 a 2,5 px) com a
escala e as massas de trás do LiDAR de 2025. Cada igreja tem a origem numa ponta da fachada; s cresce para a
esquerda de quem a olha, d para fora, z é a altitude.
"""
import math

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Polygon

from .arq import Peca, Plano, arco, circ, ret, segmento

ELEMENTOS = {}


def perfil_cornija(z0, z1, sal, dentro=-0.05):
    """Perfil corrente: listel, meia-cana e pingadeira."""
    h = z1 - z0
    return [(dentro, z0), (0.25 * sal, z0), (0.28 * sal, z0 + 0.22 * h), (0.55 * sal, z0 + 0.42 * h), (0.92 * sal, z0 + 0.55 * h),
            (sal, z0 + 0.58 * h), (sal, z0 + 0.92 * h), (0.9 * sal, z1), (dentro, z1)]


def cruz(p, P, s, z, d, alt, meio, esp, mat="igreja_cornija", trave=0.68):
    p.caixa(P, s - esp / 2, s + esp / 2, z, z + alt, d - esp / 2, d + esp / 2, mat)
    zt = z + alt * trave
    p.caixa(P, s - meio, s - esp / 2, zt, zt + esp, d - esp / 2 + 0.005, d + esp / 2 - 0.005, mat)
    p.caixa(P, s + esp / 2, s + meio, zt, zt + esp, d - esp / 2 + 0.005, d + esp / 2 - 0.005, mat)


def pinaculo(p, c, z, r, base=0.5, alt=0.5, mat="igreja_cornija"):
    """Plinto quadrado, colo e bola. c = (x, y). Devolve a cota do topo."""
    e = lambda b: b * math.sqrt(2) / 2
    p.torno((*c, z), [(e(base), 0), (e(base), alt * 0.75), (e(base * 1.18), alt * 0.8), (e(base * 1.18), alt), (e(base * 0.5), alt + 0.04)], mat, k=4,
            liso=False, a0=math.pi / 4 + pinaculo.rot)
    p.torno((*c, z + alt + 0.02), [(r * 0.55, 0), (r * 0.32, 0.10), (r * 0.45, 0.2)], mat, k=12)
    p.bola((*c, z + alt + 0.17 + r * 0.92), r, mat, k=16)
    return z + alt + 0.17 + 1.92 * r


pinaculo.rot = 0.0


def fiada_grade(p, P, s, z, w, h, d, nv, nh, mat, esp=0.035):
    """Grelha de barras dentro de um retângulo (w × h) centrado em (s, z)."""
    for i in range(1, nv + 1):
        x = s - w / 2 + w * i / (nv + 1)
        p.caixa(P, x - esp / 2, x + esp / 2, z - h / 2, z + h / 2, d, d + esp, mat)
    for i in range(1, nh + 1):
        y = z - h / 2 + h * i / (nh + 1)
        p.caixa(P, s - w / 2, s + w / 2, y - esp / 2, y + esp / 2, d + 0.006, d + esp + 0.006, mat)


def grade_em(p, P, forma, d, passo, mat, esp=0.035):
    """Grelha recortada por uma forma (óculos): barras ao passo dado, dentro do polígono."""
    s0, z0, s1, z1 = forma.bounds
    for eixo in (0, 1):
        a, b = (s0, s1) if eixo == 0 else (z0, z1)
        n = max(2, round((b - a) / passo))
        for i in range(1, n):
            x = a + (b - a) * i / n
            f = ret(x - esp / 2, x + esp / 2, z0, z1) if eixo == 0 else ret(s0, s1, x - esp / 2, x + esp / 2)
            p.extr(P.face, f.intersection(forma), d + 0.006 * eixo, d + esp + 0.006 * eixo, mat)


# ================================================================ Matriz

M_ORIGEM, M_NORMAL = (6.32, 106.40), (-0.946, 0.325)
M_W, M_T = 13.65, 4.25          # largura da fachada (com a torre) e lado da torre
M_CHAO = 34.55
M_EMPENA = 8.60, 46.50, 43.35   # cume (s, z do capeamento) e cota do beiral no cunhal norte


def _matriz_portal(p, P, s, zc):
    """Portal de arquivoltas (foto 80): porta de 2,06 m, três arquivoltas de toro sobre fustes, em degraus, e o
    arco de fora dentado. Devolve o recorte a tirar à parede."""
    zi = 36.96
    zb = zc + 0.12
    r0, passo = 1.03, 0.19
    prof = [-0.62, -0.44, -0.26, -0.08]   # face de cada degrau, de dentro para fora
    fora = r0 + 3 * passo
    for k in range(3):
        ra, rb = r0 + k * passo, r0 + (k + 1) * passo
        d = prof[k]
        # degrau da ombreira e da volta
        for sg in (-1, 1):
            p.fiadas(P, s + sg * ra, s + sg * (rb + 0.02), zb, zi - 0.16, -1.0, d, "igreja_portal", 0.45, junta=0.008)
        p.aduelas(P, s, zi, ra, rb + 0.02, -1.0, d, 11, "igreja_portal", junta=0.008)
        # toro da arquivolta, na aresta do degrau
        rm, rt = rb - 0.085, 0.075
        cam = [(s + rm * math.cos(math.pi * i / 28), zi + rm * math.sin(math.pi * i / 28)) for i in range(29)]
        prf = [(rt * math.cos(2 * math.pi * j / 10), d + 0.035 + rt * math.sin(2 * math.pi * j / 10)) for j in range(10)]
        p.varrer(P.face, cam, prf, "igreja_portal", liso=True)
        for sg in (-1, 1):  # fuste, base e capitel
            c = P.p(s + sg * rm, 0, d + 0.045)
            p.torno((c[0], c[1], zb), [(0.115, 0), (0.115, 0.16), (0.10, 0.19), (0.112, 0.225), (0.085, 0.27), (0.072, 0.30),
                                       (0.072, zi - zb - 0.46), (0.088, zi - zb - 0.45), (0.088, zi - zb - 0.42), (0.074, zi - zb - 0.41),
                                       (0.125, zi - zb - 0.18), (0.125, zi - zb - 0.15)], "igreja_portal", k=12)
    # quarto fuste, por fora da parede, debaixo do arco dentado
    for sg in (-1, 1):
        c = P.p(s + sg * (fora + 0.13), 0, 0.06)
        p.torno((c[0], c[1], zb), [(0.125, 0), (0.125, 0.16), (0.105, 0.19), (0.118, 0.225), (0.09, 0.27), (0.078, 0.30),
                                   (0.078, zi - zb - 0.46), (0.093, zi - zb - 0.45), (0.093, zi - zb - 0.42), (0.08, zi - zb - 0.41),
                                   (0.13, zi - zb - 0.18), (0.13, zi - zb - 0.15)], "igreja_portal", k=12)
        # imposta corrida, em degraus com as arquivoltas
        a = lambda x: s + sg * x
        pl = [(a(r0 - 0.05), -1.0), (a(r0 - 0.05), -0.55), (a(r0 + passo - 0.02), -0.55), (a(r0 + passo - 0.02), -0.37), (a(r0 + 2 * passo - 0.02), -0.37),
              (a(r0 + 2 * passo - 0.02), -0.19), (a(r0 + 3 * passo - 0.05), -0.19), (a(r0 + 3 * passo - 0.05), 0.20), (a(fora + 0.36), 0.20), (a(fora + 0.36), -0.3), (a(fora + 0.36), -1.0)]
        p.extr(P.planta, pl, zi - 0.16, zi - 0.05, "igreja_cornija")
        p.extr(P.planta, Polygon(pl).buffer(-0.025, join_style=2), zi - 0.05, zi + 0.0, "igreja_cornija")
    # arco de fora, com os dentes
    p.aduelas(P, s, zi, fora + 0.0, fora + 0.17, -0.30, 0.05, 13, "igreja_portal", junta=0.008)
    r1, r2 = fora + 0.14, fora + 0.24
    p.aduelas(P, s, zi, r1, r2, -0.1, 0.15, 13, "coruchel_pedra", junta=0.006)
    nd = 34
    for i in range(nd):
        t = math.pi * (i + 0.5) / nd
        e = 0.030
        q = [(r2 - 0.02, t - e), (r2 - 0.02, t + e), (r2 + 0.11, t + e * 0.75), (r2 + 0.11, t - e * 0.75)]
        p.extr(P.face, [(s + r * math.cos(a), zi + r * math.sin(a)) for r, a in q], -0.03, 0.14, "coruchel_pedra")
    # porta verde: duas folhas de almofadas curvas e o leque da bandeira
    d = -0.86
    p.extr(P.face, arco(s, zb, zi, r0 + 0.03, 20), d - 0.08, d, "madeira_porta")
    p.caixa(P, s - 0.035, s + 0.035, zb, zi - 0.02, d, d + 0.05, "madeira_porta")
    p.caixa(P, s - r0, s + r0, zi - 0.05, zi + 0.05, d, d + 0.055, "madeira_porta")
    for sg in (-1, 1):
        for k in range(5):
            h = (zi - zb - 0.18) / 5
            z0 = zb + 0.08 + k * h
            a, b = sorted((s + sg * 0.12, s + sg * 0.90))
            m = (a + b) / 2
            c = [(a, z0), (b, z0), (b, z0 + h * 0.62)] + [(m + (b - m) * math.cos(math.pi * i / 8), z0 + h * 0.62 + h * 0.24 * math.sin(math.pi * i / 8)) for i in range(1, 8)] + [(a, z0 + h * 0.62)]
            anel = Polygon(c)
            p.extr(P.face, anel.difference(anel.buffer(-0.06, join_style=2)), d, d + 0.075, "madeira_porta")
            p.extr(P.face, anel.buffer(-0.14, join_style=2), d, d + 0.065, "madeira_porta")
    for i in range(9):
        t = math.pi * (i + 0.5) / 9
        q = [(0.24, t - 0.07), (0.24, t + 0.07), (0.88, t + 0.10), (0.88, t - 0.10)]
        p.extr(P.face, [(s + r * math.cos(a), zi + 0.05 + r * math.sin(a) * 0.95) for r, a in q], d, d + 0.04, "madeira_porta")
    # soleira e degrau semicircular
    p.extr(P.planta, [(s - fora - 0.36, -1.0), (s + fora + 0.36, -1.0), (s + fora + 0.36, 0.02), (s - fora - 0.36, 0.02)], zc - 0.3, zb, "igreja_portal")
    meia = [(s + 2.62 * math.cos(math.pi * i / 30), 0.02 + 2.62 * math.sin(math.pi * i / 30)) for i in range(31)]
    p.extr(P.planta, meia, zc - 0.3, zb - 0.012, "lajeado_porta", lado="igreja_cornija")
    return arco(s, zc - 1, zi, fora + 0.01, 28)


def _oculo_lobado(p, P, s, z):
    """Óculo de quatro lóbulos com moldura, soleira e grade branca (foto 80)."""
    lob = circ(s, z, 0.42, 20)
    for a, b in ((0.36, 0), (-0.36, 0), (0, 0.36), (0, -0.36)):
        lob = lob.union(circ(s + a, z + b, 0.31, 20))
    lob = lob.simplify(0.004)
    f1, f2 = lob.buffer(0.10, quad_segs=3).simplify(0.004), lob.buffer(0.21, quad_segs=3).simplify(0.004)
    p.extr(P.face, f1.difference(lob), -0.5, 0.0, "igreja_portal")
    p.extr(P.face, f2.difference(f1.buffer(-0.004)), -0.3, 0.06, "igreja_cornija")
    p.extr(P.face, lob.buffer(0.02), -0.42, -0.36, "vidro_escuro")
    grade_em(p, P, lob, -0.34, 0.25, "caixilho", 0.032)
    return f1


def _rosacea(p, P, s, z):
    """Rosácea: três anéis de pedra a recuar e o vitral claro com a grelha (foto 81)."""
    raios = ((1.45, 1.25, 0.06), (1.26, 1.09, -0.07), (1.10, 0.96, -0.17), (0.97, 0.83, -0.28))
    for i, (a, b, d) in enumerate(raios):
        p.extr(P.face, circ(s, z, a, 48).difference(circ(s, z, b, 48)), -0.55, d, "igreja_cornija" if i in (0, 2) else "igreja_portal")
    rm = 1.25
    cam = [(s + rm * math.cos(-2 * math.pi * i / 48), z + rm * math.sin(-2 * math.pi * i / 48)) for i in range(48)]
    p.varrer(P.face, cam, [(0.045 * math.cos(2 * math.pi * j / 8), 0.03 + 0.06 * math.sin(2 * math.pi * j / 8)) for j in range(8)], "igreja_portal", fechado=True, liso=True)
    v = circ(s, z, 0.85, 40)
    p.extr(P.face, v, -0.46, -0.40, "vidro_claro")
    grade_em(p, P, v, -0.40, 0.27, "caixilho", 0.03)
    for r in (0.30,):
        p.extr(P.face, circ(s, z, r + 0.02, 24).difference(circ(s, z, r - 0.02, 24)), -0.38, -0.355, "caixilho")
    p.extr(P.face, [(s - 0.10, z - 0.30), (s + 0.10, z - 0.30), (s + 0.07, z + 0.16), (s, z + 0.30), (s - 0.07, z + 0.16)], -0.385, -0.365, "bronze_sino")
    return circ(s, z, 1.27, 48)


def _sino(p, c, z, r, u, mat="bronze_sino", cabecal=True, k=1.3):
    """Sino com o cabeçalho recortado (a peça verde das fotos 80 e 81): z = boca do sino; u = eixo da fachada (x, y)."""
    p.torno((*c, z), [(r, 0), (r * 0.99, 0.05), (r * 0.84, r * 0.42), (r * 0.66, r * 0.95), (r * 0.60, r * 1.45), (r * 0.52, r * 1.68), (r * 0.2, r * 1.8)], mat, k=20)
    P = Plano(c, (-u[1], u[0]))
    zt = z + r * 1.8
    if cabecal:
        x = [(0.13, 0.0), (0.13, 0.10), (0.33, 0.14), (0.37, 0.24), (0.28, 0.32), (0.22, 0.38), (0.36, 0.44), (0.40, 0.56), (0.30, 0.64), (0.20, 0.68),
             (0.26, 0.76), (0.27, 0.88), (0.17, 0.96), (0.07, 0.98), (0.04, 1.06)]
        p.extr(P.face, [(a * k, zt + b * k * 0.86) for a, b in x] + [(-a * k, zt + b * k * 0.86) for a, b in x[::-1]], -0.09, 0.09, "cabecalho_sino")
        p.caixa(P, -0.72, 0.72, zt + 0.42, zt + 0.50, -0.04, 0.04, "ferro_forjado")
    return zt


def matriz(p):
    P = Plano(M_ORIGEM, M_NORMAL)
    pinaculo.rot = math.atan2(P.t[1], P.t[0])
    W, T, g = M_W, M_T, M_CHAO
    sc, zcum, zbe = M_EMPENA
    inc = (zcum - 0.05 - zbe) / (W - sc)
    zemp = lambda s: zcum - 0.30 - abs(s - sc) * inc  # face de baixo do capeamento
    b0 = g - 0.8
    # fachada: um pano só, da torre ao cunhal norte, com os vãos rasgados
    sp, so = 8.12, (5.42, 10.88)
    pano = Polygon([(T, b0), (W, b0), (W, zemp(W)), (sc, zemp(sc)), (T, zemp(T))])
    vaos = [_matriz_portal(p, P, sp, g), _rosacea(p, P, 8.27, 41.76)] + [_oculo_lobado(p, P, s, 37.66) for s in so]
    for v in vaos:
        pano = pano.difference(v)
    p.extr(P.face, pano, -0.62, 0.0, "matriz_aparelho")
    # fundo escuro por trás dos vãos, para não se ver a nave oca
    p.caixa(P, T + 0.3, W - 0.3, g, 43.0, -1.38, -1.2, "vao_sombra")
    p.extr(P.face, [(W - 0.4, b0), (W, b0), (W, zemp(W) - 0.1), (W - 0.4, zemp(W) - 0.1)], -1.45, -0.6, "matriz_aparelho")
    # capeamento da empena, com a gola por baixo
    ds = 0.24
    for esp, z0, d1 in ((0.17, 0.13, 0.17), (0.13, 0.0, 0.08)):
        cam = [(T - 0.02, zemp(T) + z0 + 0.02 * inc), (sc, zemp(sc) + z0), (W + ds, zemp(W + ds) + z0)]
        p.extr(P.face, cam + [(s, z + esp) for s, z in cam[::-1]], -0.72, d1, "igreja_cornija")
    # água escura por baixo da empena, das cornijas da torre e do portal (foto 81)
    for a, b in zip(np.linspace(T, W, 27)[:-1], np.linspace(T, W, 27)[1:]):
        p.escorridos(P, a, b, min(zemp(a), zemp(b)) + 0.02, 2.1, 0.02)
    # cruz no cume, em plinto
    p.caixa(P, sc - 0.28, sc + 0.28, zcum - 0.15, zcum + 0.12, -0.62, -0.04, "igreja_cornija")
    cruz(p, P, sc, zcum + 0.12, -0.33, 1.65, 0.50, 0.16)
    # carranca por cima da rosácea
    p.caixa(P, 8.45, 8.77, 43.42, 43.86, -0.1, 0.16, "igreja_portal")
    p.bola(P.p(8.61, 43.56, 0.16), 0.17, "igreja_portal", 10)
    # ---------------- torre
    z2, z3, z4 = 41.95, 45.0, 49.6
    p.extr(P.planta, ret(0, T, -T, -0.35), b0, z3 - 0.1, "matriz_aparelho")
    sj, zj = 2.05, 42.75
    frente = ret(0, T, b0, z3 - 0.1).difference(ret(sj - 0.19, sj + 0.19, zj - 0.31, zj + 0.31))
    p.extr(P.face, frente, -0.35, 0.0, "matriz_aparelho")
    p.caixa(P, sj - 0.19, sj + 0.19, zj - 0.31, zj + 0.31, -0.349, -0.33, "vao_sombra")
    volta = [(0, 0), (T, 0), (T, -T), (0, -T)]
    c2 = lambda z0, z1, sal: p.varrer(P.planta, volta, perfil_cornija(z0, z1, sal), "igreja_cornija", fechado=True)
    c2(z2 - 0.24, z2, 0.20)
    c2(z3 - 0.30, z3, 0.27)
    p.escorridos(P, 0.02, T - 0.02, z2 - 0.24, 3.4, 0.022, 0.1)
    p.escorridos(P, 0.02, 1.45, z3 - 0.30, 1.9, 0.022, 0.4)
    p.escorridos(P, 2.75, T - 0.02, z3 - 0.30, 1.9, 0.022, 0.7)
    # relógio: mostrador claro com aro de ferro
    zr, sr, rr = 44.10, 2.07, 0.47
    p.extr(P.face, circ(sr, zr, rr + 0.09, 32).difference(circ(sr, zr, rr + 0.02, 32)), -0.02, 0.07, "igreja_cornija")
    p.extr(P.face, circ(sr, zr, rr, 32), -0.02, 0.025, "igreja_portal")
    for i in range(12):
        a = math.pi * i / 6
        q = [(rr - 0.06, a - 0.05), (rr - 0.06, a + 0.05), (rr - 0.16, a + 0.06), (rr - 0.16, a - 0.06)]
        p.extr(P.face, [(sr + r * math.cos(b), zr + r * math.sin(b)) for r, b in q], 0.02, 0.035, "ferro_forjado")
    for a, r in ((math.radians(62), 0.24), (math.radians(-60), 0.33)):  # ponteiros
        u = np.array([math.cos(a), math.sin(a)])
        v = np.array([-u[1], u[0]]) * 0.022
        o = np.array([sr, zr])
        p.extr(P.face, [tuple(o - u * 0.06 - v), tuple(o + u * r - v * 0.4), tuple(o + u * r + v * 0.4), tuple(o - u * 0.06 + v)], 0.03, 0.045, "ferro_forjado")
    # sineira: quatro paredes com arco, vazada
    e, za, zn, wa = 0.62, 45.76, 47.70, 0.68
    p.extr(P.planta, ret(0.03, T - 0.03, -T + 0.03, -0.03), z3 - 0.05, za - 0.32, "matriz_aparelho")
    lados = [(Plano(P.p(T / 2, 0, 0), P.n), T), (Plano(P.p(T / 2, 0, -T), -P.n), T), (Plano(P.p(T, 0, -T / 2), P.t), T - 2 * e), (Plano(P.p(0, 0, -T / 2), -P.t), T - 2 * e)]
    for i, (L, w) in enumerate(lados):
        ds_ = 0.0
        h = arco(ds_, za, zn, wa, 16)
        p.extr(L.face, ret(-w / 2, w / 2, z3 - 0.06, z4 - 0.2).difference(h), -e, -0.03, "matriz_aparelho")
        p.escorridos(L, -w / 2 + 0.05, w / 2 - 0.05, z4 - 0.22, 0.8, -0.008, 0.3)
        # cunhais lisos, em faixa pouco saliente (foto 80)
        for sg in (-1, 1):
            a, b = sorted((sg * T / 2, sg * (T / 2 - 0.42)))
            p.fiadas(L, a, b, z3 + 0.01, z4 - 0.27, -0.1, 0.0, "igreja_cunhal", 0.38, junta=0.008)
            q = sorted((sg * (wa - 0.07), sg * (wa + 0.34)))
            p.caixa(L, q[0], q[1], zn - 0.16, zn, -e - 0.03, 0.05, "igreja_cornija")
        p.aduelas(L, ds_, zn, wa, wa + 0.32, -0.08, -0.005, 9, "igreja_portal", junta=0.008)
        p.caixa(L, -wa - 0.12, wa + 0.12, za - 0.14, za, -e - 0.02, 0.05, "igreja_cornija")
    c0 = P.p(T / 2, 0, -T / 2)[:2]
    _sino(p, P.p(T / 2 - 0.05, 0, -0.42)[:2], za + 0.05, 0.52, P.t)
    _sino(p, P.p(T - 0.45, 0, -T / 2)[:2], za + 0.05, 0.50, P.n)
    c2(z4 - 0.32, z4, 0.36)
    p.extr(P.planta, ret(-0.05, T + 0.05, -T - 0.05, 0.05), z4 - 0.22, z4 + 0.03, "igreja_cornija")
    # coruchéu baixo de quatro faces curvas, no meio, e as bolas nos cantos (vista de drone e LiDAR: 53,3 m no cata-vento)
    q = math.sqrt(2)
    p.torno((*c0, z4), [(1.50 * q, 0.02), (1.50 * q, 0.2), (1.38 * q, 0.27), (1.32 * q, 0.70), (1.14 * q, 1.22), (0.86 * q, 1.72), (0.56 * q, 2.12), (0.34 * q, 2.42),
                        (0.34 * q, 2.56), (0.44 * q, 2.61), (0.44 * q, 2.73), (0.14 * q, 2.8)], "coruchel_pedra", k=4, liso=False, a0=math.pi / 4 + pinaculo.rot)
    for s in (0.22, T - 0.22):
        for d in (-0.22, -T + 0.22):
            pinaculo(p, P.p(s, 0, d)[:2], z4 + 0.01, 0.25, 0.52, 0.62)
    p.bola((*c0, z4 + 2.93), 0.2, "coruchel_pedra", 12)
    c = np.array([*c0, z4 + 3.08])
    p.barra(c, c + (0, 0, 1.45), 0.05, "bronze_sino")
    ex, ey = np.array([*P.t, 0]), np.array([*P.n, 0])
    for v in (ex, ey):
        p.barra(c + (0, 0, 0.55) - v * 0.38, c + (0, 0, 0.55) + v * 0.38, 0.035, "bronze_sino")
    V = Plano(c0, P.n + P.t * 0.4)
    p.extr(V.face, [(-0.42, z4 + 3.93), (0.05, z4 + 3.86), (0.42, z4 + 4.00), (0.55, z4 + 4.20), (0.30, z4 + 4.18), (0.16, z4 + 4.36), (0.0, z4 + 4.20), (-0.30, z4 + 4.18)], -0.012, 0.012, "bronze_sino")
    # ---------------- corpos de trás (LiDAR): nave, capela-mor, capelas a norte e a sul
    zt = lambda s: 46.10 - abs(s - 8.85) * 0.575
    L0, L1 = -0.6, -20.4

    def corpo(s0, s1, sr, zr, zb0, zb1, d0, d1, mat, bei=0.3, recuo=0.0):
        """Volume de duas águas, cume em sr ao longo de d; zb0 e zb1 as cotas do beirado."""
        p.extr(P.face, [(s0, b0), (s1, b0), (s1, zb1 - 0.12), (sr, zr - 0.12), (s0, zb0 - 0.12)], d1, d0 - recuo, mat)
        for sa, za_, sg in ((s0, zb0, -1), (s1, zb1, 1)):
            k = (zr - za_) / abs(sr - sa)
            a, z_ = sa + sg * bei, za_ - k * bei
            p.agua(P.p(a, z_, d1), P.p(a, z_, d0), P.p(sr, zr, d0), P.p(sr, zr, d1))
        for dd in (np.arange(d1, d0 - 0.3, 0.45)):  # cumeeira em telhas
            p.extr(P.face, [(sr - 0.13, zr - 0.03), (sr + 0.13, zr - 0.03), (sr + 0.08, zr + 0.09), (sr, zr + 0.12), (sr - 0.08, zr + 0.09)], dd, dd + 0.43, "telha_canal")

    def meia_agua(s0, s1, z0, z1, d0, d1, mat, baixo):
        """Corpo encostado, com uma água só; z0 e z1 as cotas do telhado em s0 e s1; baixo = lado do beirado (−1: s0, 1: s1)."""
        p.extr(P.face, [(s0, b0), (s1, b0), (s1, z1 - 0.13), (s0, z0 - 0.13)], d1, d0, mat)
        k = (z1 - z0) / (s1 - s0)
        a, b = (s0 - 0.25, s1) if baixo < 0 else (s1 + 0.25, s0)
        z = lambda s: z0 + k * (s - s0)
        p.agua(P.p(a, z(a), d1 - 0.12), P.p(a, z(a), d0 + 0.12), P.p(b, z(b), d0 + 0.12), P.p(b, z(b), d1 - 0.12))

    corpo(T - 0.25, W, 8.85, 46.10, zt(T - 0.25), zt(W), L0, L1, "matriz_aparelho", recuo=0.8)
    # cachorrada da nave, a norte
    N = Plano(P.p(W, 0, 0), P.t)
    zb = zt(W) - 0.30
    p.varrer(P.planta, [(W, L0 - 0.1), (W, L1)], perfil_cornija(zb - 0.2, zb + 0.08, 0.2), "igreja_cornija")
    # empena de trás da nave, acima da capela-mor, com capeamento, bolas e cruz
    esp = 0.55
    R = [(T - 0.25, zt(T - 0.25)), (8.85, 46.10), (W, zt(W))]
    p.extr(P.face, [(T - 0.25, 40), (W, 40)] + [(s, z + 0.22) for s, z in R[::-1]], L1 - esp, L1, "matriz_aparelho")
    p.extr(P.face, [(s, z + 0.22) for s, z in R] + [(s, z + 0.42) for s, z in R[::-1]], L1 - esp - 0.08, L1 + 0.08, "igreja_cornija")
    cruz(p, P, 8.85, 46.45, L1 - esp / 2, 1.5, 0.42, 0.14)
    for s in (T + 0.05, W - 0.3):
        pinaculo(p, P.p(s, 0, L1 - esp / 2)[:2], zt(s) + 0.35, 0.2, 0.45, 0.45)
    corpo(4.3, 13.4, 8.9, 44.1, 42.6, 42.45, L1 - esp + 0.05, -33.0, "reboco")
    meia_agua(13.4, 18.4, 42.45, 40.8, L1 - esp + 0.05, -33.0, "reboco", 1)
    # casa caiada encostada ao cunhal norte (foto 81: beirado à frente, janela gradeada e postigo de moldura de granito)
    ec, zq, zm = 18.6, 40.35, 42.1
    C = Plano(P.p(0, 0, -0.55), P.n)
    casa = ret(W, ec, b0, zq - 0.1)
    vj = ((W + 1.10, 39.05, 0.36, 0.52), (W + 1.30, 36.75, 0.46, 0.17), (W + 3.6, 39.05, 0.36, 0.52), (W + 3.6, 36.75, 0.46, 0.17))
    for s, z, a, h in vj:
        casa = casa.difference(ret(s - a, s + a, z - h, z + h))
    p.extr(C.face, casa, -0.35, 0.0, "reboco")
    p.caixa(C, W, ec, b0, zq - 0.1, -7.45, -0.35, "reboco")
    p.caixa(C, W, ec, b0, g + 0.45, -0.3, 0.04, "igreja_cunhal")
    for s, z, a, h in vj:
        v = ret(s - a, s + a, z - h, z + h)
        p.extr(C.face, v.buffer(0.2, join_style=2).difference(v), -0.2, 0.05, "igreja_cunhal")
        p.extr(C.face, v, -0.34, -0.30, "vidro_escuro")
        fiada_grade(p, C, s, z, 2 * a, 2 * h, -0.1, 4, 3 if h > 0.3 else 1, "caixilho", 0.03)
    p.extr(P.face, [(W, zq - 0.1), (ec, zq - 0.1), (W, zm - 0.15)], -7.9, -3.6, "reboco")
    f0 = -0.55 + 0.35
    A = lambda s, z, d: P.p(s, z, d)
    p.agua(A(W, zq, f0), A(ec + 0.3, zq, f0), A(W, zm, -3.6), A(W, zm, -3.6))
    p.agua(A(ec + 0.3, zq, f0), A(ec + 0.3, zq, -8.0), A(W, zm, -8.0), A(W, zm, -3.6))
    p.beirado(A(W, zq + 0.02, f0), A(ec + 0.3, zq + 0.02, f0), np.array(A(0, -0.5, 1)) - np.array(A(0, 0, 0)))
    meia_agua(W - 0.1, 18.5, 42.6, 42.1, -8.3, -13.5, "matriz_aparelho", 1)
    meia_agua(W - 0.1, 19.5, 42.5, 41.7, -13.8, -20.4, "matriz_aparelho", 1)
    meia_agua(0.8, T - 0.2, 41.0, 43.0, -T - 0.7, -10.5, "reboco", -1)
    meia_agua(-0.8, T - 0.2, 41.6, 43.0, -11.4, -19.7, "reboco", -1)
    meia_agua(-0.7, T + 0.1, 38.3, 39.9, L1 - esp + 0.05, -32.0, "reboco", -1)
    # frestas da nave e janelas simples dos corpos caiados (sem fotografia; o tamanho é o corrente)
    for d in (-24.5, -29.0):
        S = Plano(P.p(18.4, 0, d), P.t)
        janela(p, S, 0.0, 37.6, 0.5, 1.3)
    for d in (-13.5, -17.5):
        S = Plano(P.p(-0.8, 0, d), -P.t)
        janela(p, S, 0.0, 38.4, 0.45, 1.1)
    return [P.p(s, 0, d)[:2] for s, d in ((-1.0, 7.0), (19.8, 7.0), (19.8, -33.5), (-1.0, -33.5))]


def janela(p, P, s, z, w, h, mold=0.16, mat="igreja_cunhal", vidro="vidro_escuro", nv=1, nh=3):
    """Janela aplicada numa parede sem rasgar: moldura saliente, vidro ao fundo dela e caixilhos."""
    f = ret(s - w, s + w, z, z + h)
    p.extr(P.face, f.buffer(mold, join_style=2).difference(f), -0.02, 0.09, mat)
    p.extr(P.face, f, -0.02, 0.012, vidro)
    fiada_grade(p, P, s, z + h / 2, 2 * w, h, 0.012, nv, nh, "caixilho", 0.04)


# ================================================================ Misericórdia

S_ORIGEM, S_NORMAL = (-73.6, 40.0), (-0.37, 0.93)
S_CHAO = 33.34


def misericordia(p):
    P = Plano(S_ORIGEM, S_NORMAL)
    pinaculo.rot = math.atan2(P.t[1], P.t[0])
    g, b0 = S_CHAO, S_CHAO - 0.8
    s0, s1, sm, cq = -10.17, 0.0, -5.085, 0.96
    zf, zc, zap = 42.06, 43.70, 46.36   # friso, cimo da cornija, vértice do frontão
    cun, cor, por = "igreja_cunhal", "igreja_cornija", "igreja_portal"
    D = -0.12  # o reboco recua em relação aos cunhais
    # portal: vão, nicho e óculo rasgados no pano caiado
    w, zi = 1.2, 36.73
    zo, so, ro = 40.87, -7.66, 0.51
    nicho = arco(sm, 38.95, 40.42, 0.56, 14)
    pano = ret(s0 + 0.5, s1 - 0.5, b0, zf + 0.05).difference(arco(sm, b0, zi, w + 0.02, 24)).difference(affinity.scale(circ(so, zo, ro + 0.12, 32), 1.14, 1.0)).difference(nicho.buffer(0.03))
    p.extr(P.face, pano, -0.7, D, "reboco")
    # cunhais com soco
    for a in (s0, s1 - cq):
        p.fiadas(P, a, a + cq, g + 0.55, zf - 0.02, -0.7, 0.0, cun, 0.46, junta=0.008)
        p.caixa(P, a - 0.06, a + cq + 0.06, b0, g + 0.42, -0.6, 0.07, cun)
        p.caixa(P, a - 0.03, a + cq + 0.03, g + 0.42, g + 0.55, -0.6, 0.04, cor)
    p.caixa(P, s0 + cq, s1 - cq, b0, g + 0.32, -0.6, D + 0.05, cun)
    # friso com tríglifos rasos e cornija a toda a volta da frente
    p.caixa(P, s0, s1, zf, zc - 0.48, -0.7, 0.03, cor)
    p.caixa(P, s0 - 0.05, s1 + 0.05, zf, zf + 0.16, -0.7, 0.09, cor)
    for i in range(11):
        x = s0 + 0.5 + (s1 - s0 - 1.0) * i / 10
        for k in (-0.17, -0.06, 0.05, 0.16):
            p.caixa(P, x + k - 0.035, x + k + 0.035, zf + 0.34, zc - 0.58, 0.02, 0.085, "igreja_portal")
    perf = perfil_cornija(zc - 0.50, zc, 0.55)
    p.varrer(P.planta, [(s0, -1.6), (s0, 0.0), (s1, 0.0), (s1, -1.6)], perf, cor)
    p.caixa(P, s0 + 0.01, s1 - 0.01, zc - 0.5, zc + 0.02, -0.7, 0.0, cor)
    # frontão: tímpano caiado e as duas cornijas inclinadas
    sal = 0.57
    a, b = s0 - sal, s1 + sal
    inc = (zap - zc - 0.18) / (b - sm)
    zr = lambda s: zap - abs(s - sm) * inc
    p.extr(P.face, [(s0 + 0.1, zc - 0.02), (s1 - 0.1, zc - 0.02), (sm, zr(sm) - 0.62)], -0.7, D, "reboco")
    for esp, dz, d1 in ((0.20, 0.0, sal - 0.02), (0.16, 0.20, sal * 0.72), (0.22, 0.36, 0.14)):
        q = [(a, zr(a) - dz), (sm, zap - dz), (b, zr(b) - dz)]
        f = Polygon(q + [(s, z - esp) for s, z in q[::-1]]).intersection(ret(a - 1, b + 1, zc + 0.005, zap + 1))
        p.extr(P.face, f, -0.75, d1, cor)
    # relógio do frontão
    zk, sk = 44.30, sm
    p.extr(P.face, circ(sk, zk, 0.86, 40).difference(circ(sk, zk, 0.47, 40)), D - 0.05, 0.02, cun)
    p.extr(P.face, circ(sk, zk, 0.56, 40).difference(circ(sk, zk, 0.45, 40)), D, 0.06, cor)
    p.extr(P.face, circ(sk, zk, 0.46, 32), D - 0.03, D + 0.05, "mostrador_escuro")
    for i in range(12):
        t = math.pi * i / 6
        p.extr(P.face, circ(sk + 0.37 * math.cos(t), zk + 0.37 * math.sin(t), 0.026, 6), D + 0.01, D + 0.08, "mostrador")
    for t, r in ((math.radians(200), 0.22), (math.radians(35), 0.33)):
        u, v = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)]) * 0.018
        o = np.array([sk, zk])
        p.extr(P.face, [tuple(o - v), tuple(o + u * r - v), tuple(o + u * r + v), tuple(o + v)], D + 0.01, D + 0.085, "mostrador")
    # cruz e bolas
    p.caixa(P, sm - 0.55, sm + 0.55, zap - 0.25, zap + 0.12, -0.72, 0.30, cor)
    p.caixa(P, sm - 0.38, sm + 0.38, zap + 0.12, zap + 0.40, -0.55, 0.13, cor)
    cruz(p, P, sm, zap + 0.40, -0.2, 1.88, 0.585, 0.15, "ferro_cruz", 0.80)
    for s in (s0 + 0.47, s1 - 0.47):
        pinaculo(p, P.p(s, 0, -0.35)[:2], zr(s) - 0.12, 0.33, 0.62, 0.62)
    # ---------------- portal
    zimp = 37.0
    for sg in (-1, 1):
        # pilastra dupla almofadada, com base e capitel, sobre um pano corrido
        p.caixa(P, *sorted((sm + sg * 1.42, sm + sg * 2.84)), g, 37.80, -0.3, 0.08, por)
        for i0, i1, d1 in ((1.42, 2.10, 0.20), (2.16, 2.86, 0.12)):
            x0, x1 = sorted((sm + sg * i0, sm + sg * i1))
            p.caixa(P, x0 - 0.05, x1 + 0.05, b0, g + 0.62, -0.3, d1 + 0.07, por)
            p.caixa(P, x0 - 0.02, x1 + 0.02, g + 0.62, g + 0.74, -0.3, d1 + 0.035, cor)
            p.fiadas(P, x0, x1, g + 0.74, 37.35, -0.3, d1, por, 0.62, junta=0.02)
            alm = ret(x0 + 0.14, x1 - 0.14, g + 0.95, 37.15)
            p.extr(P.face, alm.difference(alm.buffer(-0.05, join_style=2)), d1 - 0.02, d1 + 0.03, por)
            for z0, z1, sal_ in ((37.35, 37.45, 0.03), (37.45, 37.68, 0.0), (37.68, 37.83, 0.07)):
                p.caixa(P, x0 - sal_, x1 + sal_, z0, z1, -0.3, d1 + sal_, cor)
        x0, x1 = sorted((sm + sg * w, sm + sg * 1.42))  # ombreira do arco
        p.fiadas(P, x0, x1, b0 + 0.3, zi - 0.16, -0.7, 0.03, por, 0.5, junta=0.01)
        p.caixa(P, min(sm + sg * (w - 0.05), sm + sg * 1.45), max(sm + sg * (w - 0.05), sm + sg * 1.45), zi - 0.16, zi, -0.7, 0.09, cor)
    p.aduelas(P, sm, zi, w, w + 0.24, -0.7, 0.05, 13, por, junta=0.01)
    cunhas = ret(sm - 1.42, sm + 1.42, zi, 37.86).difference(circ(sm, zi, w + 0.23, 64)).difference(ret(sm - 9, sm + 9, 0, zi))
    p.extr(P.face, cunhas, -0.3, 0.015, por)
    fecho = [(sm - 0.13, zi + w - 0.03), (sm + 0.13, zi + w - 0.03), (sm + 0.2, 37.99), (sm - 0.2, 37.99)]
    p.extr(P.face, fecho, -0.3, 0.13, cor)
    # entablamento: arquitrave, friso e cornija
    ent = [(sm - 2.92, -0.3), (sm - 2.92, 0.14), (sm + 2.92, 0.14), (sm + 2.92, -0.3)]
    p.extr(P.planta, ent, 37.86, 38.44, por)
    p.varrer(P.planta, ent, perfil_cornija(38.36, 38.70, 0.24), cor)
    # nicho com a imagem
    p.extr(P.face, ret(sm - 0.88, sm + 0.88, 38.70, 41.25).difference(nicho), -0.62, 0.10, por)
    for sg in (-1, 1):  # pilastras finas do nicho
        x0, x1 = sorted((sm + sg * 0.62, sm + sg * 0.86))
        p.caixa(P, x0, x1, 38.72, 41.23, 0.09, 0.17, por)
    p.extr(P.face, nicho.buffer(0.05), -0.70, -0.60, por)
    p.caixa(P, sm - 0.60, sm + 0.60, 38.80, 38.95, -0.6, 0.22, cor)
    p.varrer(P.planta, [(sm - 0.88, -0.2), (sm - 0.88, 0.15), (sm + 0.88, 0.15), (sm + 0.88, -0.2)], perfil_cornija(41.22, 41.44, 0.22), cor)
    top = segmento(sm, 41.44, 1.12, 0.46, 12)
    p.extr(P.face, [(s, z) for s, z in top], -0.2, 0.18, por)
    p.extr(P.face, top + [(sm + (s - sm) * 1.09, z + 0.12) for s, z in top[::-1]], -0.2, 0.40, cor)
    c = P.p(sm, 0, -0.24)
    p.torno((c[0], c[1], 38.95), [(0.24, 0), (0.24, 0.12), (0.19, 0.14), (0.25, 0.2), (0.27, 0.45), (0.21, 0.85), (0.24, 1.05), (0.20, 1.18), (0.07, 1.26), (0.11, 1.33), (0.125, 1.42), (0.10, 1.52), (0.0, 1.57)],
            "imagem_nicho", k=14)
    # volutas de cada lado do nicho: braço curvo que enrola em cima, do nicho até à ponta do entablamento
    for sg in (-1, 1):
        c1, r1 = (sm + sg * 1.36, 39.52), 0.40
        esp1 = []
        for i in range(31):  # espiral a abrir de dentro para fora, até sair por cima na direção do braço
            f = i / 30
            t = math.radians(-520 + 590 * f)
            rr_ = 0.07 + (r1 - 0.07) * f ** 0.9
            esp1.append((c1[0] + sg * rr_ * math.cos(math.radians(140) - t - math.radians(0)) , c1[1] + rr_ * math.sin(math.radians(140) - t)))
        braco = [(sm + sg * x, z) for x, z in ((1.72, 39.84), (2.05, 39.70), (2.40, 39.45), (2.70, 39.15), (2.95, 38.92), (3.16, 38.78))]
        linha = esp1 + braco
        p.extr(P.face, LineString(linha).buffer(0.062, quad_segs=3).simplify(0.006), -0.05, 0.15, cor)
        cheio = Polygon([c1] + braco + [(sm + sg * 3.16, 38.70), (sm + sg * 0.88, 38.70), (sm + sg * 0.88, 39.4)]).buffer(0)
        p.extr(P.face, cheio.union(circ(*c1, r1, 24)), -0.05, 0.07, por)
    # porta verde de duas folhas, com almofadas
    d = -0.55
    p.extr(P.face, arco(sm, g + 0.05, zi, w + 0.02, 24), d - 0.08, d, "madeira_porta")
    p.caixa(P, sm - 0.03, sm + 0.03, g + 0.05, zi + w - 0.05, d, d + 0.05, "madeira_porta")
    for i in range(-5, 6):  # tábuas de cima a baixo da bandeira
        x = sm + i * 0.21
        if i:
            p.caixa(P, x - 0.012, x + 0.012, zi - 0.75, zi + math.sqrt(max(0.01, 1.44 - (i * 0.21) ** 2)) - 0.06, d, d + 0.02, "madeira_porta")
    p.caixa(P, sm - w, sm + w, zi - 0.86, zi - 0.75, d, d + 0.06, "madeira_porta")
    for sg in (-1, 1):
        for z0, z1 in ((g + 0.2, g + 1.2), (g + 1.32, zi - 0.95)):
            a_, b_ = sorted((sm + sg * 0.14, sm + sg * 1.06))
            f = ret(a_, b_, z0, z1)
            p.extr(P.face, f.difference(f.buffer(-0.07, join_style=2)), d, d + 0.045, "madeira_porta")
    p.extr(P.planta, ret(sm - 3.0, sm + 3.0, -0.7, 0.45), b0, g + 0.05, "lajeado_porta")
    # óculo gradeado, mais largo do que alto (foto 82)
    elip = lambda s, z, r, k: affinity.scale(circ(s, z, r, k), 1.14, 1.0)
    p.extr(P.face, elip(so, zo, 0.86, 40).difference(elip(so, zo, ro + 0.12, 40)), -0.3, -0.03, cun)
    p.extr(P.face, elip(so, zo, ro + 0.14, 40).difference(elip(so, zo, ro, 40)), -0.6, 0.0, cor)
    v = elip(so, zo, ro + 0.01, 32)
    p.extr(P.face, v, -0.5, -0.44, "vidro_escuro")
    grade_em(p, P, v, -0.43, 0.24, "caixilho", 0.035)
    # ---------------- corpo da igreja e capela-mor (LiDAR)
    def nave(a, b, zr_, zb_, d0, d1, sr):
        p.extr(P.face, [(a, b0), (b, b0), (b, zb_ - 0.12), (sr, zr_ - 0.12), (a, zb_ - 0.12)], d1, d0, "reboco")
        for sa, sg in ((a, -1), (b, 1)):
            k = (zr_ - zb_) / abs(sr - sa)
            x, z_ = sa + sg * 0.35, zb_ - k * 0.35
            p.agua(P.p(x, z_, d1), P.p(x, z_, d0), P.p(sr, zr_, d0), P.p(sr, zr_, d1))
            p.caixa(P, *sorted((sa, sa + sg * 0.16)), zb_ - 0.52, zb_ - 0.20, d1, d0 - 0.9, cor)
        p.extr(P.face, [(sr - 0.13, zr_ - 0.03), (sr + 0.13, zr_ - 0.03), (sr + 0.08, zr_ + 0.1), (sr - 0.08, zr_ + 0.1)], d1, d0, "telha_canal")
        for x in (a, b):  # cunhais de trás
            p.caixa(P, x - 0.03, x + 0.03, b0, zb_ - 0.2, d1 - 0.03, d1 + 0.7, cun)
        p.caixa(P, a, b, b0, g + 0.5, d1 - 0.05, d1 + 0.2, cun)

    nave(s0 + 0.05, s1 - 0.05, 45.1, 42.8, -0.68, -21.5, sm)
    nave(s0 + 1.6, s1 - 1.6, 43.0, 40.9, -21.45, -31.0, sm)
    S = Plano(P.p(s1 - 0.05, 0, 0), P.t)  # frestas do lado nascente
    for d_ in (-6.0, -12.0, -18.0):
        janela(p, S, -d_ * float(P.n @ -S.t) , 39.6, 0.45, 1.5)
    # ---------------- casa da Misericórdia (consistório), à direita: cumeeira PARALELA à fachada
    h0, h1, dh = -28.0, s0 - 0.02, -0.20
    H = Plano(P.p(0, 0, dh), P.n)
    zb_, zfr = 41.24, 40.23
    jan = [-11.40, -15.15, -18.79, -22.5, -26.2]
    portas = {-15.15: 0.67, -18.79: 0.67, -22.5: 0.67}
    pano = ret(h0, h1, b0, zfr + 0.03)
    for s in jan:
        pano = pano.difference(ret(s - 0.62, s + 0.62, 36.64, 38.84))
        if s in portas:
            pano = pano.difference(ret(s - 0.67, s + 0.67, b0, 35.48))
        else:
            pano = pano.difference(ret(s - 0.62, s + 0.62, 35.30, 35.74))
    p.extr(H.face, pano, -0.6, 0.0, "reboco")
    p.extr(P.corte, [(dh - 0.6, b0), (-8.7, b0), (-8.7, zb_ - 0.12), (-4.45, 42.28), (dh - 0.6, zb_ - 0.02)], h0, h1, "reboco")
    p.caixa(H, h0, h1, zfr, zb_ - 0.18, -0.6, 0.06, cor)                      # friso largo de granito
    p.varrer(H.planta, [(h0, 0.06), (h1, 0.06)], perfil_cornija(zb_ - 0.26, zb_, 0.28), cor)
    p.caixa(H, h0, h1, zfr, zfr + 0.1, -0.5, 0.11, cor)
    p.caixa(H, h0, h1, 36.36, 36.60, -0.5, 0.06, cor)                          # faixa das sacadas
    p.caixa(H, h0, h1, b0, g + 0.28, -0.5, 0.05, cun)
    p.fiadas(H, h0, h0 + 0.7, g + 0.28, zfr, -0.6, 0.03, cun, 0.46, junta=0.008)
    k = (42.4 - zb_ - 0.05) / 4.25
    f0, f1 = dh + 0.40, -8.7 - 0.35
    zz = lambda d_: 42.4 - abs(d_ + 4.45) * k
    p.agua(P.p(h0 - 0.1, zz(f0), f0), P.p(h1, zz(f0), f0), P.p(h1, 42.4, -4.45), P.p(h0 - 0.1, 42.4, -4.45))
    p.agua(P.p(h0 - 0.1, zz(f1), f1), P.p(h1, zz(f1), f1), P.p(h1, 42.4, -4.45), P.p(h0 - 0.1, 42.4, -4.45))
    p.beirado(P.p(h0, zz(f0) + 0.02, f0), P.p(h1, zz(f0) + 0.02, f0), np.array(P.p(0, -k, 1)) - np.array(P.p(0, 0, 0)))
    p.extr(P.corte, [(-4.58, 42.36), (-4.32, 42.36), (-4.37, 42.5), (-4.53, 42.5)], h0 - 0.1, h1, "telha_canal")
    for s in jan:
        # moldura, sobreverga com frontão triangular
        j = ret(s - 0.62, s + 0.62, 36.60, 38.84)
        p.extr(H.face, ret(s - 0.88, s + 0.88, 36.60, 39.12).difference(j), -0.35, 0.07, cun)
        p.caixa(H, s - 0.80, s + 0.80, 39.12, 39.50, -0.02, 0.05, cun)
        p.varrer(H.planta, [(s - 0.92, 0.0), (s + 0.92, 0.0)], perfil_cornija(39.48, 39.64, 0.24), cor)
        tri = [(s - 1.17, 39.64), (s, 40.05), (s + 1.17, 39.64)]
        p.extr(H.face, [(s - 0.95, 39.63), (s + 0.95, 39.63), (s, 39.98)], -0.02, 0.09, cun)
        p.extr(H.face, tri + [(x, z + 0.13) for x, z in tri[::-1]], -0.02, 0.26, cor)
        # janela de sacada: duas folhas envidraçadas
        p.caixa(H, s - 0.62, s + 0.62, 36.60, 38.84, -0.34, -0.30, "vidro_escuro")
        for x0, x1 in ((s - 0.62, s - 0.02), (s + 0.02, s + 0.62)):
            f = ret(x0, x1, 36.62, 38.82)
            p.extr(H.face, f.difference(ret(x0 + 0.07, x1 - 0.07, 37.32, 38.74)), -0.30, -0.24, "caixilho")
            fiada_grade(p, H, (x0 + x1) / 2, 38.03, x1 - x0 - 0.14, 1.42, -0.29, 1, 4, "caixilho", 0.03)
        # sacada: laje de granito e varanda de ferro
        p.caixa(H, s - 1.12, s + 1.12, 36.46, 36.62, 0.0, 0.50, cor)
        p.varrer(H.planta, [(s - 1.12, 0.0), (s - 1.12, 0.42), (s + 1.12, 0.42), (s + 1.12, 0.0)], perfil_cornija(36.34, 36.47, 0.07), cor)
        A = lambda x, z, d_: np.array(H.p(x, z, d_))
        cam = [(s - 1.07, 0.02), (s - 1.07, 0.45), (s + 1.07, 0.45), (s + 1.07, 0.02)]
        for (xa, da), (xb, db) in zip(cam[:-1], cam[1:]):
            for z, e in ((37.62, 0.05), (36.74, 0.03), (37.50, 0.022)):
                p.barra(A(xa, z, da), A(xb, z, db), e, "ferro_forjado")
            n = max(2, round(math.hypot(xb - xa, db - da) / 0.125))
            for i in range(n + 1):
                x, d_ = xa + (xb - xa) * i / n, da + (db - da) * i / n
                p.barra(A(x, 36.62, d_), A(x, 37.62, d_), 0.018, "ferro_forjado")
        for x in (s - 1.07, s + 1.07):
            p.barra(A(x, 36.62, 0.45), A(x, 37.72, 0.45), 0.045, "ferro_forjado")
            p.bola(A(x, 37.77, 0.45), 0.05, "ferro_forjado", 8)
        # rés do chão: porta verde, ou o postigo baixo por baixo da primeira
        if s in portas:
            v = ret(s - 0.67, s + 0.67, b0, 35.48)
            p.extr(H.face, ret(s - 0.94, s + 0.94, b0, 35.78).difference(v), -0.35, 0.07, cun)
            p.caixa(H, s - 0.67, s + 0.67, g + 0.05, 35.48, -0.36, -0.30, "madeira_porta")
            p.caixa(H, s - 0.02, s + 0.02, g + 0.05, 35.48, -0.30, -0.27, "madeira_porta")
            for sg in (-1, 1):
                a_, b_ = sorted((s + sg * 0.1, s + sg * 0.58))
                p.caixa(H, a_, b_, g + 0.25, g + 1.0, -0.30, -0.27, "madeira_porta")
                p.caixa(H, a_, b_, g + 1.15, 35.35, -0.30, -0.27, "madeira_porta")
            p.caixa(H, s - 0.94, s + 0.94, b0, g + 0.06, -0.4, 0.25, "lajeado_porta")
        else:
            v = ret(s - 0.62, s + 0.62, 35.30, 35.74)
            p.extr(H.face, ret(s - 0.88, s + 0.88, 35.02, 36.36).difference(v), -0.35, 0.05, cun)
            p.caixa(H, s - 0.62, s + 0.62, 35.30, 35.74, -0.36, -0.30, "vao_sombra")
    for s in (-13.3, -17.0, -20.65, -24.35):  # janelas do lado de trás, de verga reta (sem fotografia)
        T_ = Plano(P.p(s, 0, -8.7), -P.n)
        janela(p, T_, 0.0, 37.1, 0.5, 1.4)
    # ---------------- sineira no encontro da igreja com a casa
    ss, wv, wo_ = -11.93, 0.94, 0.44
    B = Plano(P.p(ss, 0, -0.30), P.n)
    zn = 43.33 - wo_
    pn = ret(-wv, wv, zb_ - 0.1, 43.60).difference(arco(0, zb_ + 0.62, zn, wo_, 14))
    p.extr(B.face, pn, -0.75, 0.0, cun)
    p.aduelas(B, 0, zn, wo_ + 0.0, wo_ + 0.18, -0.77, 0.03, 9, cor, junta=0.008)
    for sg in (-1, 1):
        x0, x1 = sorted((sg * (wo_ - 0.04), sg * (wv + 0.05)))
        p.caixa(B, x0, x1, zn - 0.14, zn, -0.79, 0.05, cor)
    p.varrer(B.planta, [(-wv, 0), (wv, 0), (wv, -0.75), (-wv, -0.75)], perfil_cornija(43.58, 43.93, 0.22), cor, fechado=True)
    p.extr(B.planta, ret(-wv, wv, -0.75, 0), 43.55, 43.95, cor)
    for sg in (-1, 1):
        c = B.p(sg * 0.70, 0, -0.37)[:2]
        p.torno((*c, 43.94), [(0.2, 0), (0.2, 0.14), (0.09, 0.22), (0.12, 0.3)], cor, k=12)
        p.bola((*c, 44.42), 0.19, cor, 12)
    c = B.p(0, 0, -0.37)[:2]
    p.torno((*c, 43.94), [(0.24, 0), (0.24, 0.12), (0.10, 0.22), (0.18, 0.36), (0.18, 0.46), (0.06, 0.55)], cor, k=12)
    cruz(p, B, 0, 44.45, -0.37, 0.80, 0.22, 0.07, "ferro_cruz", 0.62)
    _sino(p, B.p(0, 0, -0.37)[:2], 42.18, 0.29, P.t, cabecal=False)
    p.caixa(B, -wo_ - 0.05, wo_ + 0.05, 42.68, 42.80, -0.43, -0.31, "ferro_forjado")
    return [P.p(s, 0, d_)[:2] for s, d_ in ((s1 + 0.6, 3.0), (h0 - 0.4, 3.0), (h0 - 0.4, -9.4), (s0 - 0.4, -9.4), (s0 - 0.4, -31.6), (s1 + 0.6, -31.6))]


def construir(pai):
    """Faz os dois objetos e devolve as plantas a manter livres de casas e árvores: {elemento: [(x, y)…]}."""
    plantas = {}
    for nome, el, fn in (("Igreja_Matriz", "igreja_matriz", matriz), ("Igreja_Misericordia", "igreja_misericordia", misericordia)):
        p = Peca()
        plantas[el] = [np.asarray(fn(p), float)[:, :2]]
        p.objeto(nome, el, pai)
        ELEMENTOS[el] = len(p.f)
    return plantas
