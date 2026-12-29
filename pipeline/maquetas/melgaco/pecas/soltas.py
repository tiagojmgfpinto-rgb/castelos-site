"""Pedras soltas, lajes de bordo e tufos de erva do topo dos muros."""
import math

import numpy as np
import shapely
import shapely.ops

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
        m.juntar(V, (0, 0, 1.0), (0, 0), c * np.array([0.7, 0.7, 1, 1, 1.05])[:, None], [(0, 1, 2, 3), (3, 2, 4)], "junta")


def bloco(m, r, xy, zt, zb, cor, mat, ponta=0.02, fundo=0.42):
    """Pedra angulosa: contorno xy (n x 2), cota de cima de cada canto e cota de baixo; faces planas, sem boleado."""
    xy, n = np.asarray(xy, float), len(xy)
    ce = xy.mean(0)
    meio = ce + (xy[int(r.integers(n))] - ce) * r.uniform(0, 0.4)
    T = np.column_stack([xy, zt])
    B = np.column_stack([ce + (xy - ce) * 1.03, np.full(n, zb) if np.isscalar(zb) else zb])
    C = np.array([*meio, float(np.mean(zt)) + r.uniform(0, ponta)])
    cor = np.asarray(cor, float)
    du = r.uniform(0, 1, 2)
    for i in range(n):
        j = (i + 1) % n
        V = np.array([T[i], T[j], C])
        nn = unit(np.cross(V[1] - V[0], V[2] - V[0]))
        nn = nn if nn[2] > 0 else -nn
        m.juntar(V, nn, V[:, :2] / METROS + du, cor * r.uniform(0.93, 1.05), [(0, 1, 2)], mat)
        e = xy[j] - xy[i]
        L = float(np.hypot(*e))
        if L < 0.02:
            continue
        f = np.array([e[1], -e[0], 0]) / L
        f = f if f[:2] @ ((xy[i] + xy[j]) / 2 - ce) > 0 else -f
        V = np.array([B[i], B[j], T[j], T[i]])
        uv = np.array([[0, B[i, 2]], [L, B[j, 2]], [L, T[j, 2]], [0, T[i, 2]]]) / METROS + du
        m.juntar(V, f + [0, 0, 0.12], uv, cor * np.array([fundo, fundo, 0.88, 0.88])[:, None], [(0, 1, 2, 3)], mat)


def lasca(m, r, c, eixo, a, b, h, cor, baixo=0.10):
    """Uma pedra angulosa solta, meio enterrada em c = (x, y, z)."""
    n = int(r.integers(4, 7))
    g = np.linspace(0, 2 * math.pi, n, endpoint=False) + r.uniform(0, 1) + r.uniform(-0.3, 0.3, n)
    eixo = unit(np.asarray(eixo, float))
    lado = np.array([-eixo[1], eixo[0]])
    xy = np.asarray(c[:2], float) + np.outer(a * np.cos(g), eixo) + np.outer(b * np.sin(g), lado)
    inc = r.normal(0, 0.12, 2)
    bloco(m, r, xy, c[2] + h * r.uniform(0.75, 1.1, n) + (xy - c[:2]) @ inc, c[2] - baixo, cor, MATS_PEDRA[r.choice(3, p=[0.35, 0.2, 0.45])], h * 0.15)


MATS_PEDRA = ("granito_velho", "granito_liquen", "granito")


def empedrado(m, r, pol, z, cor, tam=0.5, estica=1.3, alt=(0.02, 0.16), incl=0.12, junta=0.02, falta=0.08, parte=0.0, leva=None,
              baixo=0.12, mat=None, ponta=0.03, fica=None, fundo=0.42):
    """Pedra angulosa e encaixada, meio enterrada, a cobrir um polígono. O polígono pode estar em coordenadas próprias (ao
    longo, de través), que `leva` passa a planta; z(x, y) recebe as do polígono. parte: fração de pedras rachadas ao meio."""
    leva = leva or (lambda Q: Q)
    for g in getattr(pol, "geoms", [pol]):
        if g.geom_type != "Polygon" or g.area < 0.03:
            continue
        x0, y0, x1, y1 = g.bounds
        dx, dy = tam * estica, tam
        X, Y = np.meshgrid(np.arange(x0 - dx, x1 + 2 * dx, dx), np.arange(y0 - dy, y1 + 2 * dy, dy))
        X = X + (np.arange(X.shape[0])[:, None] % 2) * dx / 2
        Q = np.column_stack([X.ravel(), Y.ravel()]) + r.uniform(-0.42, 0.42, (X.size, 2)) * [dx, dy]
        Q = Q[r.random(len(Q)) > 0.22]                                # sem uma em cada cinco: pedras de tamanhos muito desiguais
        for c in shapely.voronoi_polygons(shapely.MultiPoint(Q), extend_to=g.envelope).geoms:
            if not c.intersects(g):
                continue
            c = c.intersection(g)
            if c.geom_type != "Polygon" or r.random() < falta:
                continue
            ce = np.array(c.centroid.coords[0])
            if fica is not None and not fica(*ce):
                continue
            h, tom, inc = r.uniform(*alt), cor(r), r.normal(0, incl, 2)
            mt = mat or MATS_PEDRA[r.choice(3, p=[0.40, 0.25, 0.35])]
            partes = [c]
            if r.random() < parte:                                    # rachada: as duas metades no mesmo plano
                a = r.uniform(0, math.pi)
                d = np.array([math.cos(a), math.sin(a)]) * 5
                partes = list(shapely.ops.split(c, shapely.LineString([ce - d, ce + d])).geoms)
            for k, p in enumerate(partes):
                p = p.buffer(-junta / 2 if len(partes) == 1 else -junta * 0.35, join_style="mitre").simplify(0.05)
                if p.geom_type != "Polygon" or p.area < 0.012:
                    continue
                q = np.array(shapely.geometry.polygon.orient(p, 1.0).exterior.coords)[:-1]
                base = np.array([z(*v) for v in q])
                if np.ptp(base) > 0.22:                               # nenhuma pedra empinada a cavalo de um desnível
                    base = np.clip(base, np.median(base) - 0.08, np.median(base) + 0.08)
                zt = base + np.maximum(h + (q - ce) @ inc, 0.005) + r.uniform(-0.012, 0.012, len(q)) - 0.015 * k
                bloco(m, r, leva(q), zt, base - baixo, tom, mt, ponta, fundo)


def pedra_rasa(m, r, q, z, h, cor, inc=(0.0, 0.0), leva=None, mat=None, fundo=0.70):
    """Pedra enterrada quase toda: só a cara de cima, plana e pouco inclinada, e um chanfro curto até à terra. q: contorno
    (n x 2) nas coordenadas do topo; z: cota da terra em cada canto; h: quanto sobe."""
    q = np.asarray(q, float)
    ce, n = q.mean(0), len(q)
    leva = leva or (lambda Q: Q)
    base = np.array([z(*v) for v in q])
    base = np.clip(base, np.median(base) - 0.05, np.median(base) + 0.05)
    d = q - ce
    T2 = ce + d * (1 - np.minimum(r.uniform(0.035, 0.075, n) / np.maximum(np.linalg.norm(d, axis=1), 1e-3), 0.35))[:, None]
    B = np.column_stack([leva(q), base - 0.09])
    T = np.column_stack([leva(T2), base + np.clip(h + (T2 - ce) @ np.asarray(inc) + r.uniform(-0.008, 0.008, n), 0.008, 0.14)])
    C = np.append(T[:, :2].mean(0), T[:, 2].mean() + 0.004)
    mt = mat or MATS_PEDRA[r.choice(3, p=[0.40, 0.25, 0.35])]
    du = r.uniform(0, 1, 2)
    cor = np.asarray(cor, float)
    nn = unit(np.cross(T[1] - C, T[n // 2 + 1] - C)) if n > 3 else np.array([0, 0, 1.0])
    nn = nn if nn[2] > 0 else -nn
    nn = unit(nn + [0, 0, 1.0])
    m.juntar(np.vstack([T, C]), nn, np.vstack([T, C])[:, :2] / METROS + du, cor, [(i, (i + 1) % n, n) for i in range(n)], mt)
    for i in range(n):
        j = (i + 1) % n
        e = B[j, :2] - B[i, :2]
        L = float(np.hypot(*e))
        if L < 0.02:
            continue
        f = np.array([e[1], -e[0]]) / L
        f = f if f @ ((B[i, :2] + B[j, :2]) / 2 - C[:2]) > 0 else -f
        uv = np.array([[0, 0], [L, 0], [L, 0.2], [0, 0.2]]) / METROS + du
        m.juntar(np.array([B[i], B[j], T[j], T[i]]), (*f, 0.75), uv, cor * np.array([fundo, fundo, 0.95, 0.95])[:, None], [(0, 1, 2, 3)], mt)


def enterradas(m, r, pol, z, cor, tam=0.40, estica=1.2, alt=(0.02, 0.10), incl=0.05, terra=0.35, leva=None, fica=None, fundo=0.70):
    """Topo de miolo: pedras de 0,3 a 0,5 m metidas na terra, que fica à vista em cerca de `terra` da área: em manchas onde
    não há pedra e nas juntas largas (48, m05 e drone 14)."""
    for g in getattr(pol, "geoms", [pol]):
        if g.geom_type != "Polygon" or g.area < 0.05:
            continue
        x0, y0, x1, y1 = g.bounds
        dx, dy = tam * estica, tam
        X, Y = np.meshgrid(np.arange(x0 - dx, x1 + 2 * dx, dx), np.arange(y0 - dy, y1 + 2 * dy, dy))
        X = X + (np.arange(X.shape[0])[:, None] % 2) * dx / 2
        Q = np.column_stack([X.ravel(), Y.ravel()]) + r.uniform(-0.34, 0.34, (X.size, 2)) * [dx, dy]
        cel = [c.intersection(g) for c in shapely.voronoi_polygons(shapely.MultiPoint(Q), extend_to=g.envelope).geoms if c.intersects(g)]
        cel = [c for c in cel if c.geom_type == "Polygon" and c.area > 0.03]
        if not cel:
            continue
        ce = np.array([c.centroid.coords[0] for c in cel])
        # as juntas largas já dão cerca de um quinto de terra; o resto são manchas
        n = fbm3(ce[:, 0], ce[:, 1], 7.0, 1.1, 961, 2) + r.uniform(-0.10, 0.10, len(ce))
        vazio = n < np.quantile(n, np.clip((terra - 0.20) / 0.80, 0, 1))
        for c, o, v in zip(cel, ce, vazio):
            if v or (fica is not None and not fica(*o)):
                continue
            p = c.buffer(-r.uniform(0.012, 0.045), join_style="mitre").simplify(0.05)
            if p.geom_type != "Polygon" or p.area < 0.02:
                continue
            q = np.array(shapely.geometry.polygon.orient(p, 1.0).exterior.coords)[:-1]
            pedra_rasa(m, r, q, z, r.uniform(*alt), cor(r), r.normal(0, incl, 2), leva, None, fundo)
