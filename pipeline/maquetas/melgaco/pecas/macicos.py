"""Maciços de muro de contorno qualquer: panos de silharia nos lados à vista e, por cima, terra e pedra solta."""
import math

import numpy as np
import shapely
from scipy.spatial import Delaunay

from .comum import Quadro, degrau, fbm3, unit
from .pedra import MEDIA, METROS, fiadas, fundo_juntas, pano, silhar
from .soltas import laje

JUNTA = (0.25, 0.23, 0.205)


def ccw(pts):
    return np.array(shapely.geometry.polygon.orient(shapely.Polygon(pts), 1.0).exterior.coords)[:-1]


def superficie(m, pol, z, cor, mat="terra_topo", passo=0.45, ruido=0.05, semente=1, normais_de_cima=True, orla=None):
    """Chão de um polígono em planta, com a cota z(x, y) e um pouco de relevo; a orla fica certa. cor: cor ou função."""
    for g in getattr(pol, "geoms", [pol]):
        if g.geom_type != "Polygon" or g.area < 0.02:
            continue
        b = np.array(shapely.segmentize(g.exterior, passo).coords)[:-1]
        x0, y0, x1, y1 = g.bounds
        X, Y = np.meshgrid(np.arange(x0 + passo / 2, x1, passo), np.arange(y0 + passo / 2, y1, passo))
        d = g.buffer(-passo * 0.45)
        ok = shapely.contains_xy(d, X.ravel(), Y.ravel()) if not d.is_empty else np.zeros(X.size, bool)
        r = np.random.default_rng(semente)
        I = np.column_stack([X.ravel(), Y.ravel()])[ok]
        I = I + r.uniform(-0.12, 0.12, I.shape) * passo
        P = np.vstack([b, I])
        tri = Delaunay(P).simplices
        c = P[tri].mean(1)
        tri = tri[shapely.contains_xy(g.buffer(1e-4), c[:, 0], c[:, 1])]
        dist = np.array([g.exterior.distance(shapely.Point(p)) for p in P])
        zz = np.array([z(*p) for p in P]) + ruido * 2 * (fbm3(P[:, 0], P[:, 1], 0.0, 0.6, 940) - 0.5) * degrau(dist, 0, 0.3)
        V = np.column_stack([P, zz])
        N = np.zeros_like(V)
        n = np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]])
        n[n[:, 2] < 0] *= -1
        for k in range(3):
            np.add.at(N, tri[:, k], n)
        C = cor(V, dist) if callable(cor) else np.asarray(cor) * (0.84 + 0.32 * fbm3(P[:, 0], P[:, 1], 3.0, 1.3, 950))[:, None]
        N, C = unit(N), np.broadcast_to(C, V.shape) / MEDIA
        ing = unit(n)[:, 2] < 0.80                                    # os triângulos empinados levam a textura de lado, para não esticar
        m.juntar(V, N, (P + 0.7 * zz[:, None]) / METROS, C, [tuple(t) for t in tri[~ing]], mat)
        for t, nt in zip(tri[ing], n[ing]):
            e = unit(np.array([-nt[1], nt[0]]))
            f = np.array([-e[1], e[0]])
            m.juntar(V[t], N[t], np.column_stack([P[t] @ e, V[t, 2] + P[t] @ f * np.sign((P[t] - P[t].mean(0)) @ f @ (V[t, 2] - V[t, 2].mean()) or 1)]) / METROS, C[t], [(0, 1, 2)], mat)


def saia(m, pol, z, prof, cor, mat="granito_velho"):
    """Parede de pedra e terra à volta de uma superfície, da cota z para baixo: nenhum topo acaba no ar."""
    for g in getattr(pol, "geoms", [pol]):
        if g.geom_type != "Polygon":
            continue
        c = np.array(shapely.geometry.polygon.orient(shapely.segmentize(g, 0.6), 1.0).exterior.coords)
        ac = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
        h = np.array([z(*p) for p in c])
        for i in range(len(c) - 1):
            e = c[i + 1] - c[i]
            if np.hypot(*e) < 1e-4:
                continue
            X = np.array([[*c[i], h[i] - prof], [*c[i + 1], h[i + 1] - prof], [*c[i + 1], h[i + 1]], [*c[i], h[i]]])
            uv = np.array([[ac[i], 0], [ac[i + 1], 0], [ac[i + 1], prof], [ac[i], prof]]) / METROS
            m.juntar(X, (*unit(np.array([e[1], -e[0]])), 0), uv, np.asarray(cor) / MEDIA * np.array([0.7, 0.7, 0.95, 0.95])[:, None], [(0, 1, 2, 3)], mat)


def lado(m, r, T, a, b, base, topo, vaos=None, furos=None, fiada=(0.33, 0.45), comp=(0.5, 1.1), z0=None, sem=1, vivo=(True, True), salto=0.0, ancoras=()):
    """Um pano entre os pontos a e b (o lado de fora à direita). base e topo: cotas, números ou funções de s."""
    q = Quadro(a, b, 0.0, sem)
    fb = base if callable(base) else (lambda s: base)
    ft = topo if callable(topo) else (lambda s: topo)
    S = np.linspace(0, q.L, max(3, int(q.L / 0.3)))
    zt, zb = max(ft(s) for s in S), min(fb(s) for s in S)
    zs = fiadas(z0 if z0 is not None else zb - 0.3, zt + 0.25, *fiada, sem, ancoras)
    pano(m, q, r, T, zs, 0, q.L, *comp, vaos=vaos, base=fb, topo=ft, vivo=vivo, junta=0.014, aresta=0.018, calcos=0.02,
         saliencia=lambda r_: r_.normal(0, 0.010), hmin_topo=0.12)
    fundo_juntas(m, q, 0, q.L, 0, 0, vaos=furos, passo=0.4, cor=JUNTA, base=lambda s: fb(s) - 0.7,
                 topo=lambda s: min(ft(max(s - 0.4, 0)), ft(s), ft(min(s + 0.4, q.L))) - 0.03)
    return q


def entulho(m, r, pol, z, por_m2, tam, cor, altura=(0.3, 0.7), quadrada=0.45, evitar=None):
    """Pedra solta assente no topo de um maciço."""
    x0, y0, x1, y1 = pol.bounds
    for _ in range(r.poisson(por_m2 * (x1 - x0) * (y1 - y0))):
        x, y = r.uniform(x0, x1), r.uniform(y0, y1)
        t = r.uniform(*tam)
        p = shapely.Point(x, y)
        if not pol.contains(p) or pol.exterior.distance(p) < t * 0.75 or (evitar is not None and evitar.contains(p)):
            continue
        g = r.uniform(0, math.pi)
        laje(m, r, [x, y, z(x, y)], (math.cos(g), math.sin(g)), t, t * r.uniform(0.6, 0.95), t * r.uniform(*altura), cor(r), quadrada=quadrada, baixo=0.12)


def bordo(m, r, a, b, z, cor, comp=(0.45, 1.0), larg=(0.35, 0.6), alt=(0.02, 0.10), falta=0.08):
    """Lajes de bordo a seguir ao longo do lado a-b, por dentro (à esquerda de a para b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.linalg.norm(b - a))
    t = (b - a) / L
    n = np.array([-t[1], t[0]])
    s = 0.1
    while s < L - 0.3:
        c = min(r.uniform(*comp), L - s)
        w = r.uniform(*larg)
        if r.random() > falta:
            x = a + t * (s + c / 2) + n * (w / 2 + 0.03)
            if abs(z(*(x - t * c / 2)) - z(*(x + t * c / 2))) < 0.2:          # nenhuma laje a cavalo de um degrau
                laje(m, r, [*x, z(*x)], t, c * 0.51, w * 0.52, r.uniform(*alt), cor(r), quadrada=0.95, baixo=0.12)
        s += c + r.uniform(0, 0.04)


def mureta(m, r, T, a, b, esp, zs, comp=(0.6, 1.2), vaos=(), cor=None):
    """Parapeito de pedras inteiras, de a a b, com o lado de fora à direita e esp de grossura para dentro. vaos: (s0, s1) livres."""
    q = Quadro(a, b, 0.0, 7)
    lim = [0.0]
    for v0, v1 in sorted(vaos):
        lim += [v0, v1]
    lim.append(q.L)
    for t0, t1 in zip(lim[::2], lim[1::2]):
        if t1 - t0 < 0.12:
            continue
        for i in range(len(zs) - 1):
            s = t0
            while s < t1 - 1e-6:
                e = s + r.uniform(*comp)
                e = t1 if t1 - e < comp[0] * 0.8 else e
                silhar(m, q, r, T, s, e, zs[i], zs[i + 1], r.normal(0, 0.006), 0.012, (s == 0.0, e == q.L), esp, None, 0.018)
                s = e
    return q


def lajeado(m, r, pol, z, cor, comp=(0.9, 1.7), larg=(0.75, 1.1), quebras=(), eixo=(0, 1), mat="granito", fundo=(0.33, 0.30, 0.26)):
    """Lajes de peças grandes com juntas de 1 cm sobre um fundo escuro; o lado comprido segue o eixo."""
    e = unit(np.asarray(eixo, float))
    R = np.array([[e[1], -e[0]], [e[0], e[1]]])               # do mundo para o referencial em que o eixo é +y
    loc = shapely.transform(pol, lambda p: p @ R.T)
    x0, y0, x1, y1 = loc.bounds
    lim = [x0, *[q for q in quebras if x0 < q < x1], x1]
    for a, b in zip(lim[:-1], lim[1:]):
        x = a
        while x < b - 1e-6:                                  # colunas ao longo do eixo, com as juntas desencontradas
            w = r.uniform(*larg)
            xb = b if b - x - w < 0.4 else x + w
            y = y0 - r.uniform(0, comp[0] * 0.9)
            while y < y1:
                yb = y + r.uniform(*comp)
                g = shapely.box(x, y, xb, yb).intersection(loc).buffer(-0.006)
                y = yb
                for p in getattr(g, "geoms", [g]):
                    if p.geom_type != "Polygon" or p.area < 0.02:
                        continue
                    tri = shapely.constrained_delaunay_triangles(shapely.segmentize(p, 1.2))
                    V = np.array([np.array(k.exterior.coords)[:3] for k in tri.geoms]).reshape(-1, 2)
                    dz = r.uniform(-0.004, 0.004)
                    c0 = np.array(p.centroid.coords[0])
                    M, D = V @ R, (V * 0.999 + c0 * 0.001) @ R       # a cota lê-se um nada para dentro: os degraus não se misturam
                    X = np.column_stack([M, [z(*q) + dz for q in D]])
                    m.juntar(X, (0, 0, 1), V / METROS + r.uniform(0, 1, 2), np.asarray(cor) * r.uniform(0.90, 1.05) / MEDIA,
                             [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(V) // 3)], mat)
            x = xb
    superficie(m, pol, lambda x, y: z(x, y) - 0.022, fundo, passo=0.6, ruido=0.0)


def tom_pedra(r):
    """Cor de uma pedra solta: granito com líquen, umas com musgo."""
    c = np.array([0.67, 0.63, 0.575]) / MEDIA * r.uniform(0.82, 1.12)
    if r.random() < 0.30:
        f = r.uniform(0.3, 0.6)
        c = c * (1 - f) + np.array([0.40, 0.37, 0.24]) / MEDIA * f
    return c
