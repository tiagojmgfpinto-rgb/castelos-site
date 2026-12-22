"""Paredes das torres de Silves com materiais por elemento (G12): cunhais em silhar com dentes alternados, centro de pedra
miúda com argamassa e base rebocada, tudo com UV em metros ao longo da face (as juntas da imagem do cunhal caem nos dentes
da malha), e as escorrências por cor de vértice (G13)."""
import math

import numpy as np
import shapely

from formas import triangulos
from texturas import CUNHAL, FIADA

NF = len(CUNHAL)
ESCORR = []      # faces com escorrências: (Face, z de cima, z de baixo, [(abcissa, meia largura, fração da altura, força)])


def _dentes(L, z0, z1, lado, k0):
    """Polígono dos silhares do canto s = 0 (lado −1) ou s = L (lado 1)."""
    ps = []
    for k in range(math.floor(z0 / FIADA) - 1, math.ceil(z1 / FIADA) + 1):
        w = sum(CUNHAL[(k + k0) % NF])
        a, b = (0.0, w) if lado < 0 else (L - w, L)
        ps.append(shapely.box(a, k * FIADA, b, (k + 1) * FIADA))
    return shapely.union_all(ps)


def parede(m, F, contorno, furos, centro, canto="cunhal", base=None, lados=(True, True), desloc=(0.0, 0.0), malha=(1.6, 1.6), sentido=1):
    """Parede plana de contorno (s, z) com furos: dentes de cunhal nos lados pedidos, `centro` no resto e, com base =
    (cota, material), uma base sem cunhais. malha: passo da grelha de vértices do centro (para a cor por vértice)."""
    pl = shapely.Polygon(contorno)
    x0, z0, x1, z1 = pl.bounds
    if furos:
        pl = pl.difference(shapely.union_all([shapely.Polygon(f) for f in furos]))
    zonas = []
    resto = pl
    if base:
        b = resto.intersection(shapely.box(x0 - 1, z0 - 1, x1 + 1, base[0]))
        zonas.append((b, base[1], "centro"))
        resto = resto.difference(shapely.box(x0 - 1, z0 - 1, x1 + 1, base[0]))
    for lado, tem in zip((-1, 1), lados):
        if tem:
            d = _dentes(F.L, z0, z1, lado, 0 if lado < 0 else 1)
            zonas.append((resto.intersection(d), canto, lado))
            resto = resto.difference(d)
    zonas.append((resto, centro, "centro"))
    # só superfícies: as intersecções também dão linhas soltas nos bordos comuns
    zonas = [(shapely.union_all([p for p in shapely.get_parts(g) if p.geom_type == "Polygon"]), mt, t) for g, mt, t in zonas]
    linhas = [g.boundary for g, _m, _t in zonas if not g.is_empty]
    gr = []
    if malha:
        gr += [shapely.LineString([(x, z0 - 1), (x, z1 + 1)]) for x in np.arange(x0 + malha[0], x1 - 0.3 * malha[0], malha[0])]
        gr += [shapely.LineString([(x0 - 1, z), (x1 + 1, z)]) for z in np.arange(z0 + malha[1], z1 - 0.3 * malha[1], malha[1])]
        miolo = shapely.union_all([g for g, _m, t in zonas if t == "centro"])
        linhas.append(shapely.intersection(shapely.MultiLineString(gr), miolo) if gr else shapely.LineString())
    nos = shapely.union_all([g for g in linhas if not g.is_empty], grid_size=1e-4)
    for p in shapely.get_parts(shapely.polygonize([nos])):
        c = p.representative_point()
        for g, mat, t in zonas:
            if not g.is_empty and g.distance(c) < 1e-6:
                break
        else:
            continue
        for tri in triangulos(p):
            q = [F.p(s, z) for s, z in tri]
            if t == -1:
                uv = [(s, z) for s, z in tri]
            elif t == 1:
                uv = [(F.L - s, z + FIADA) for s, z in tri]
            else:
                uv = [(s + desloc[0], z + desloc[1]) for s, z in tri]
            area = (tri[1][0] - tri[0][0]) * (tri[2][1] - tri[0][1]) - (tri[2][0] - tri[0][0]) * (tri[1][1] - tri[0][1])
            # (s ao longo de t, z para cima): anti-horário em (s, z) tem a normal t × z = (t.y, −t.x)
            nf = np.array([F.t[1], -F.t[0]])
            ok = (area > 0) == (float(nf @ F.n) * sentido > 0)
            m.face(q if ok else q[::-1], mat, uv if ok else uv[::-1])


def escorrer(co, nrm, ruido):
    """Fator de cor (≤ 1) das escorrências nos vértices co com normal nrm."""
    f = np.ones(len(co))
    for F, zt, zb, faixas in ESCORR:
        d = np.abs((co[:, 0] - F.A[0]) * F.n[0] + (co[:, 1] - F.A[1]) * F.n[1]) < 0.08
        d &= (nrm[:, 0] * F.n[0] + nrm[:, 1] * F.n[1]) > 0.95
        if not d.any():
            continue
        s = (co[d, 0] - F.A[0]) * F.t[0] + (co[d, 1] - F.A[1]) * F.t[1]
        z = co[d, 2]
        r = ruido[d]
        g = np.ones(len(s))
        for sc, w, fr, forca in faixas:
            alt = (zt - zb) * fr
            h = np.clip((zt - z) / alt, 0, None)
            sc2 = sc + 0.16 * np.sin(z * 1.1 + sc * 3)
            ww = w * 1.15 * (1.0 - 0.30 * np.clip(h, 0, 1)) * (0.55 + 0.9 * r)
            per = np.exp(-((s - sc2) / ww) ** 4)
            g *= 1 - forca * per * np.clip((1.12 - h) / 0.35, 0, 1) * (0.55 + 0.85 * r)
        f[d] = np.minimum(f[d], g)
    return np.clip(f, 0.2, 1)
