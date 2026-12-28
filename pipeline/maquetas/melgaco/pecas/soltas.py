"""Pedras soltas, lajes de bordo e tufos de erva do topo dos muros."""
import math

import numpy as np

from .comum import fbm3, unit
from .pedra import METROS


def laje(m, r, c, eixo, a, b, h, cor, quadrada=0.6, baixo=0.10, n=None, mat=None):
    """Pedra baixa de contorno irregular, pousada em c = (x, y, z): a ao longo do eixo, b de través, h acima de z e
    `baixo` metida para baixo. quadrada: 0 redonda, 1 quase retangular."""
    n = n or int(r.integers(6, 10) if max(a, b) > 0.3 else r.integers(5, 7))
    c, eixo = np.asarray(c, float), unit(np.asarray(eixo, float))
    lado = np.array([-eixo[1], eixo[0]])
    ang = np.linspace(0, 2 * math.pi, n, endpoint=False) + r.uniform(0, 1) + r.normal(0, 0.16, n)
    pw = 2 + 4.5 * quadrada
    raio = (np.abs(np.cos(ang)) ** pw + np.abs(np.sin(ang)) ** pw) ** (-1 / pw) * r.uniform(0.80, 1.06, n)
    u, v = a * raio * np.cos(ang), b * raio * np.sin(ang)
    if quadrada >= 1:                                   # retangular, de cantos partidos
        n = 8
        k = min(a, b) * 0.28
        u = np.array([a, a, a - k, k - a, -a, -a, k - a, a - k]) * r.uniform(0.94, 1.0, 8)
        v = np.array([k - b, b - k, b, b, b - k, k - b, -b, -b]) * r.uniform(0.92, 1.0, 8)
    inc = r.normal(0, 0.05, 2)
    mat = mat or ("granito_velho", "granito_liquen", "granito")[r.choice(3, p=[0.30, 0.15, 0.55])]
    aneis = []
    for f, z in ((1.02, -baixo), (1.0, h * 0.45), (0.94, h * 0.95), (0.45, h * 1.0)):
        zz = z + (inc[0] * u + inc[1] * v) * (z > 0) * f + r.normal(0, 0.16 * h, n) * (z > 0)
        xy = c[:2] + np.outer(u * f, eixo) + np.outer(v * f, lado)
        aneis.append(np.column_stack([xy, c[2] + zz]))
    P = np.vstack([*aneis, [[*c[:2], c[2] + h * 1.02]]])
    fora = unit(np.outer(u / a ** 2, eixo) + np.outer(v / b ** 2, lado))
    N = []
    for zn, k in ((0.05, 1.0), (0.30, 1.0), (1.0, 0.18), (1.0, 0.05)):
        N.append(np.column_stack([fora * k, np.full(n, zn)]))
    N = np.vstack([*N, [[0, 0, 1.0]]])
    F = [(k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i) for k in range(3) for i in range(n)]
    F += [(3 * n + i, 3 * n + (i + 1) % n, 4 * n) for i in range(n)]
    esc = np.concatenate([np.full(n, 0.62), np.full(n, 0.85), np.ones(2 * n + 1)])
    uv = P[:, :2] / METROS + np.column_stack([P[:, 2], P[:, 2]]) * 0.2 + r.uniform(0, 1, 2)
    # nódoas de musgo e líquen que não seguem a pedra
    g = fbm3(P[:, 0], P[:, 1], P[:, 2], 0.45, 977)[:, None]
    cor = np.asarray(cor) * esc[:, None] * (0.72 + 0.56 * g)
    m.juntar(P, N, uv, cor, F, mat)


def tufo(m, r, p, h, seca=0.5, fora=None, n=None):
    """Tufo de erva: folhas finas em leque. fora: direção (x, y) para onde pende, nas juntas dos panos."""
    n = n or int(r.integers(6, 11))
    p = np.asarray(p, float)
    verde, palha = np.array([0.36, 0.44, 0.20]), np.array([0.72, 0.62, 0.40])
    for _ in range(n):
        g = r.uniform(0, 2 * math.pi)
        d = np.array([math.cos(g), math.sin(g), 0])
        if fora is not None:
            d = unit(d * 0.7 + np.array([*fora, 0]))
        t = np.array([-d[1], d[0], 0])
        L, w = h * r.uniform(0.6, 1.2), r.uniform(0.008, 0.016)
        b = p + d * r.uniform(0, 0.03)
        k = L * r.uniform(0.25, 0.7)
        m1 = b + d * k * 0.45 + [0, 0, L * 0.6]
        pt = b + d * k + [0, 0, L * (0.9 if fora is None else r.uniform(0.1, 0.8))]
        c = (palha if r.random() < seca else verde) * r.uniform(0.8, 1.15)
        V = np.array([b - t * w, b + t * w, m1 + t * w * 0.8, m1 - t * w * 0.8, pt])
        m.juntar(V, d * 0.3 + np.array([0, 0, 1.0]), (0, 0), c * np.array([0.7, 0.7, 1, 1, 1.05])[:, None], [(0, 1, 2, 3), (3, 2, 4)], "junta")
