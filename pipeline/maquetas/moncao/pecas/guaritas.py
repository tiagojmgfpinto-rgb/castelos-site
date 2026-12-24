"""Guaritas da fortaleza (fotografias 50 a 57 e 21).

Contadas nas fotos: seis lados, com um vértice a apontar para fora, por cima do cunhal. Janela quadrada em quatro
faces, porta de verga reta numa das duas de dentro (foto 51), cornija, cúpula de seis gomos, dois blocos de remate
(o de cima alarga no topo) e a mísula em anéis por baixo; o anel de cima é o próprio cordão, que dá a volta à peça.
"""
import math

import numpy as np

from .arq import Peca, Plano, ret, unit

LADO = 0.90   # lado do hexágono = raio aos vértices (1,56 m entre faces)
ESP = 0.20    # espessura das paredes
CORPO = 2.2   # do cordão à cornija


def guarita(p, centro, bis, zc, porta=1, ponta=False, piso=None):
    """Guarita com o centro em centro (x, y), o vértice virado para bis (bissetriz do ângulo, para fora) e o cordão à
    cota zc (eixo do cordão). porta = 1 ou −1 escolhe a face de dentro que tem a porta; ponta=True põe o quarto anel
    da do Rosal. piso = cota do adarve, se for diferente do cordão. Devolve a cota do topo do remate."""
    c = np.asarray(centro, float)[:2]
    u = unit(np.asarray(bis, float)[:2])
    t = np.array([-u[1], u[0]])
    eixo = (np.array([*u, 0.0]), np.array([*t, 0.0]), np.array([0, 0, 1.0]))
    R, ap = LADO, LADO * math.cos(math.pi / 6)
    hexa = lambda perfil, mat: p.torno((*c, zc), perfil, mat, k=6, liso=False, eixo=eixo)
    z0, zt = 0.13, CORPO
    # corpo: seis panos em meia-esquadria, com os vãos rasgados na parede toda
    for i in range(6):
        a = math.radians(30 + 60 * i)
        n = u * math.cos(a) + t * math.sin(a)
        P = Plano(c + n * ap, n)
        pano = ret(-R / 2, R / 2, zc + z0, zc + zt)
        eporta = i == (2 if porta > 0 else 3)
        if eporta:
            pi = (piso if piso is not None else zc) - 0.02
            pano = pano.difference(ret(-0.31, 0.31, zc + z0 - 1, max(pi, zc) + 1.72))
        elif i not in (2, 3):
            pano = pano.difference(ret(-0.15, 0.15, zc + zt - 0.60, zc + zt - 0.25))
        # meia-esquadria: a largura encolhe com a profundidade (só nas pontas; o vão fica direito)
        f3 = lambda s, z, d, P=P: P.p(s + (d * math.tan(math.pi / 6) * (1 if s > 0 else -1) if abs(s) > R / 2 - 1e-6 else 0.0), z, d)
        p.extr(f3, pano, -ESP, 0.0, "guarita_pedra")
        if i in (0, 5, 1, 4):
            p.escorridos(P, -R / 2 + 0.02, -0.17, zc + zt, 1.3, 0.022, 0.37 * i)
            p.escorridos(P, 0.17, R / 2 - 0.02, zc + zt, 1.3, 0.022, 0.37 * i + 0.21)
            p.escorridos(P, -0.17, 0.17, zc + zt - 0.60, 0.9, 0.022, 0.37 * i + 0.5)
    # chão da guarita
    hexa([(R - 0.12, z0 - 0.03), (R - 0.12, z0 + 0.02)], "guarita_moldura")
    # cornija: listel, meia-cana e pingadeira
    hexa([(R - 0.02, zt), (R + 0.05, zt), (R + 0.07, zt + 0.05), (R + 0.14, zt + 0.10), (R + 0.14, zt + 0.17), (R + 0.02, zt + 0.20)],
         "guarita_moldura")
    # cúpula facetada, com nervuras finas nas arestas
    zq = zt + 0.19
    H = 0.78
    prf = [((R + 0.03) * r, zq + H * h) for r, h in ((1.0, 0.0), (0.985, 0.14), (0.94, 0.30), (0.865, 0.47), (0.76, 0.64), (0.62, 0.80), (0.48, 0.92), (0.36, 1.0))]
    hexa(prf, "guarita_cupula")
    for i in range(6):
        a = math.radians(60 * i)
        e = u * math.cos(a) + t * math.sin(a)
        for (ra, za), (rb, zb) in zip(prf[:-1], prf[1:]):
            p.barra((*(c + e * ra), zc + za), (*(c + e * rb), zc + zb), 0.055, "guarita_cupula", 0.045)
    # remate: dois blocos escalonados, o de cima com colo e topo alargado
    zr = zq + H - 0.02
    quad = lambda perfil: p.torno((*c, zc), [(r * math.sqrt(2) / 2, h) for r, h in perfil], "guarita_moldura", k=4, liso=False, a0=math.pi / 4, eixo=eixo)
    quad([(0.62, zr - 0.06), (0.62, zr + 0.10), (0.52, zr + 0.19), (0.36, zr + 0.22)])
    quad([(0.27, zr + 0.21), (0.24, zr + 0.30), (0.25, zr + 0.34), (0.38, zr + 0.42), (0.38, zr + 0.49), (0.30, zr + 0.52)])
    # mísula: o cordão a dar a volta e três anéis para baixo, cada um com banda e gola
    hexa([(R - 0.05, -0.13), (R + 0.06, -0.12), (R + 0.15, -0.07), (R + 0.18, 0.0), (R + 0.15, 0.07), (R + 0.06, 0.12), (R - 0.05, 0.14)], "guarita_misula")
    if ponta:  # Porta do Rosal (foto 21): duas golas largas e a ponta
        aneis = ((0.93, 0.70, 0.36), (0.69, 0.45, 0.36), (0.43, 0.14, 0.34))
    else:      # fotos 50 e 54: três anéis baixos, a estreitar para o cunhal
        aneis = ((0.95, 0.83, 0.27), (0.82, 0.68, 0.27), (0.67, 0.48, 0.27))
    z = -0.12
    for ra, rb, h in aneis:  # cada anel: listel direito em cima e gola para o anel de baixo
        dr = ra - rb
        hexa([(rb - 0.02, z - h), (rb + 0.10 * dr, z - 0.94 * h), (rb + 0.45 * dr, z - 0.72 * h), (rb + 0.86 * dr, z - 0.52 * h),
              (ra, z - 0.44 * h), (ra, z - 0.03), (ra - 0.08, z)], "guarita_misula")
        z -= h
    return zc + zr + 0.52


def cunhal(p, topo, pe, n1, n2, fiada=0.45, salto=0.025):
    """Cunhal de silharia em dente de serra, do pé ao cordão, sobre a aresta topo–pe (pontos x, y, z) de dois panos de
    normais n1 e n2. É a peça que as fotos 50, 54 e 21 mostram por baixo da guarita; quem traça os panos chama-a."""
    a, b = np.asarray(pe, float), np.asarray(topo, float)
    n = max(1, round((b[2] - a[2]) / fiada))
    for k, nn in enumerate((n1, n2)):
        nn = unit(np.asarray(nn, float)[:2])
        o = unit(np.asarray((n1, n2)[1 - k], float)[:2])
        t = np.array([nn[1], -nn[0]])
        t = -t if t @ o > 0 else t  # para dentro do pano, a partir da aresta
        for i in range(n):
            q0, q1 = a + (b - a) * (i / n), a + (b - a) * ((i + 1) / n)
            L = 0.95 if (i + k) % 2 == 0 else 0.5
            f = lambda q, l, d, z: (*(q[:2] + t * l + nn * d), z)
            vs = [f(q0, 0, -0.1, q0[2] + 0.006), f(q0, L, -0.1, q0[2] + 0.006), f(q1, L, -0.1, q1[2] - 0.006), f(q1, 0, -0.1, q1[2] - 0.006),
                  f(q0, -salto, salto, q0[2] + 0.006), f(q0, L, salto, q0[2] + 0.006), f(q1, L, salto, q1[2] - 0.006), f(q1, -salto, salto, q1[2] - 0.006)]
            p.solido(vs, [[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]], "porta_cunhal")
