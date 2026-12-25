"""Peças pequenas: alicerces, capela, marco, tanques, patamar e corrimão da Porta da Traição, degraus talhados a N."""
import math

import numpy as np
import shapely

from . import planta
from .base import Malha
from .muros import MATERIAIS, Pano, niveis, tom_pedra


def alicerces(chao):
    m = Malha()
    for i, (nome, (pts, larg)) in enumerate(planta.ALICERCES.items()):
        p = np.array(pts, float)
        for q in p:
            if q[2] == 0:
                q[2] = chao(q[0], q[1] + 0.9) + 0.45
        zk = niveis(p[:, 2].min() - 5, p[:, 2].max() + 1.5, p[:, 2].max(), 60 + i)
        Pano(planta.faixa(p, larg), chao, zk, 160 + i, minimo=2, falta=0.12, lajes=0.3).construir(m)
    return m


def capela(chao):
    m = Malha()
    t = planta.CAPELA_TAB
    Pano(t, chao, niveis(20, 28, 26.75, 71), 171, minimo=2, falta=0.05, lajes=0.4).construir(m)
    return m


def marco():
    """Pilar cilíndrico branco sobre base quadrada; sítio, cota e forma da 0.10.2."""
    m = Malha()
    c, z = planta.MARCO, planta.MARCO_BASE
    m.prisma([c + np.array(q) * 0.55 for q in ((-1, -1), (1, -1), (1, 1), (-1, 1))], z - 0.4, z + 0.35)
    a = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    m.prisma([c + 0.32 * np.array([math.cos(t), math.sin(t)]) for t in a], z + 0.35, planta.MARCO_TOPO - 0.12)
    m.prisma([c + 0.38 * np.array([math.cos(t), math.sin(t)]) for t in a], planta.MARCO_TOPO - 0.12, planta.MARCO_TOPO, fundo=True)
    return m


def tanques():
    """Bordo de lajes à volta, paredes de pedra para dentro e a água escura (foto 40)."""
    bordo, agua = Malha(), Malha()
    r = np.random.default_rng(401)
    for t in planta.TANQUES:
        pol = shapely.geometry.polygon.orient(shapely.Polygon(t["pol"]), 1.0)
        c = np.array(pol.exterior.coords)
        for a, b in zip(c[:-1], c[1:]):
            L = np.linalg.norm(b - a)
            u = (b - a) / L
            n = np.array([u[1], -u[0]])
            k = max(1, int(round(L / 0.95)))
            q = np.concatenate([[0], np.sort(np.linspace(0, L, k + 1)[1:-1] + r.normal(0, 0.09, k - 1)), [L]])
            for s0, s1 in zip(q[:-1], q[1:]):
                esp, sobe = r.uniform(0.42, 0.62), r.normal(0, 0.035)
                P = [a + u * (s0 + 0.012) - n * 0.05, a + u * (s1 - 0.012) - n * r.uniform(0.02, 0.09),
                     a + u * (s1 + (0.25 if s1 == L else -0.012)) + n * esp, a + u * (s0 - (0.25 if s0 == 0 else -0.012)) + n * (esp + r.normal(0, 0.05))]
                z = t["bordo"] + sobe
                bordo.prisma(P, z - 0.26, z + r.normal(0, 0.02, 4), 0, tom_pedra(r), fundo=True)
            for z0, z1 in ((t["agua"] - 0.6, t["agua"] - 0.05), (t["agua"] - 0.05, t["bordo"] - 0.24)):   # paredes
                s = np.concatenate([[0], np.sort(r.uniform(0.3, L - 0.3, max(1, int(L / 0.9)))), [L]])
                for s0, s1 in zip(s[:-1], s[1:]):
                    d = r.uniform(0, 0.03)
                    P = [a + u * s0 - n * d, a + u * s0 + n * 0.3, a + u * s1 + n * 0.3, a + u * s1 - n * d]
                    bordo.prisma(P, z0, z1, 0, tuple(0.8 * np.array(tom_pedra(r))))
        agua.face([(*p, t["agua"]) for p in c[:-1]])
    return bordo, agua


def corrimao(chao, linha, alto=0.95):
    """Prumos e dois tubos ao longo da subida (foto 69)."""
    m = Malha()
    p = [np.array([x, y, chao(x, y)]) for x, y in linha]
    for q in p:
        m.viga(q - [0, 0, 0.25], q + [0, 0, alto], 0.055, 0.055)
    for a, b in zip(p[:-1], p[1:]):
        for h in (alto, alto * 0.52):
            m.viga(a + [0, 0, h], b + [0, 0, h], 0.045, 0.045)
    return m


def degraus(chao, linha, n, larg=1.25):
    """Degraus de pedra assentes na encosta, atravessados à linha da subida."""
    m = Malha()
    r = np.random.default_rng(431)
    ln = shapely.LineString(linha)
    for i in range(n):
        s = ln.length * (i + 0.5) / n
        c, d = np.array(ln.interpolate(s).coords[0]), np.array(ln.interpolate(min(s + 0.2, ln.length)).coords[0])
        u = (d - c) / np.linalg.norm(d - c)
        t = np.array([-u[1], u[0]])
        w, f = larg / 2 * r.uniform(0.85, 1.1), r.uniform(0.17, 0.22)
        P = [c - t * w - u * f, c + t * w * r.uniform(.9, 1.1) - u * f, c + t * w + u * f, c - t * w * r.uniform(.9, 1.1) + u * f]
        z = max(chao(*c), np.mean([chao(*q) for q in P])) + 0.09
        m.prisma(P, min(chao(*q) for q in P) - 0.3, z + r.normal(0, 0.012, 4), 0, tom_pedra(r))
    return m


def giestas(pontos, chao, semente=501):
    """Tufos de lâminas finas a abrir em leque (giesta, urze e carqueja): (x, y, altura)."""
    r = np.random.default_rng(semente)
    m = Malha()
    for x, y, h in pontos:
        z = chao(x, y)
        n = int(np.clip(26 * h, 16, 44))
        base = np.array([(0.33, 0.36, 0.20), (0.42, 0.41, 0.25), (0.28, 0.32, 0.19)][r.choice(3, p=[0.5, 0.3, 0.2])]) * r.uniform(0.85, 1.15)
        for _ in range(n):
            a, ab = r.uniform(0, 2 * math.pi), r.uniform(0.05, 0.85) ** 0.8
            d = np.array([math.cos(a), math.sin(a)])
            t = np.array([-d[1], d[0]])
            L = h * r.uniform(0.65, 1.08)
            p0 = np.array([x, y]) + d * r.uniform(0, 0.16) * h
            p1 = p0 + d * ab * 0.42 * h
            p2 = p0 + d * ab * 0.95 * h
            w = r.uniform(0.05, 0.10) * (0.6 + 0.6 * h)
            z1, z2 = z + L * 0.55, z + L * (1.0 - 0.35 * ab)
            b = len(m.v)
            m.v += [(*(p0 - t * w * .4), z - 0.06), (*(p0 + t * w * .4), z - 0.06), (*(p1 - t * w), z1), (*(p1 + t * w), z1), (*p2, z2)]
            tm = r.uniform(0.8, 1.2)
            m.c += [tuple(base * 0.55 * tm)] * 2 + [tuple(base * 0.95 * tm)] * 2 + [tuple(base * 1.2 * tm)]
            m.f += [(b, b + 1, b + 3, b + 2), (b + 2, b + 3, b + 4)]
            m.m += [0, 0]
            m.d += [(0.0, 0.0)] * 2
    return m


__all__ = ["alicerces", "capela", "marco", "tanques", "corrimao", "degraus", "giestas", "MATERIAIS"]
