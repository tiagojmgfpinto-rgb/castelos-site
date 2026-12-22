"""Paredes das torres de Silves com materiais por elemento (G12): cunhais em silhar com dentes alternados, centro de pedra
miúda com argamassa e base rebocada, tudo com UV em metros ao longo da face (as juntas da imagem do cunhal caem nos dentes
da malha), e as escorrências por cor de vértice (G13)."""
import math

import numpy as np
import shapely

from formas import triangulos
from texturas import FIADA, JUNTAS

NF = len(JUNTAS)
ESCORR = []      # faces com escorrências: (Face, z de cima, z de baixo, [(abcissa, meia largura, fração da altura, força)])


def _dentes(L, z0, z1, lado, k0, chave=0):
    """Polígono dos silhares do canto s = 0 (lado −1) ou s = L (lado 1): cada fiada entra um a três silhares na face, sem
    padrão certo (fa136, 023), mas nunca igual à de baixo."""
    ps = []
    rng = np.random.default_rng(1000 + int(chave) * 2 + (lado > 0))
    antes = 0
    for k in range(math.floor(z0 / FIADA) - 1, math.ceil(z1 / FIADA) + 1):
        nn = int(rng.choice([v for v in (1, 1, 1, 2, 2, 2, 2, 3) if v != antes or v == 2]))
        antes = nn
        w = min(float(JUNTAS[(k + k0) % NF][nn - 1]), 0.42 * L)
        a, b = (0.0, w) if lado < 0 else (L - w, L)
        ps.append(shapely.box(a, k * FIADA, b, (k + 1) * FIADA))
    return shapely.union_all(ps)


def parede(m, F, contorno, furos, centro, canto="cunhal", base=None, lados=(True, True), desloc=(0.0, 0.0), malha=(1.6, 1.6), sentido=1, uv_centro=None, chave=None, chao=None):
    """Parede plana de contorno (s, z) com furos: dentes de cunhal nos lados pedidos, `centro` no resto e, com base =
    (cota, material), uma base sem cunhais. malha: passo da grelha de vértices do centro (para a cor por vértice). uv_centro: função (s, z) → UV em
    metros do centro (sem ela, s e z mais desloc). chao: cota do chão em s; o que fica todo abaixo dele não se desenha."""
    pl = shapely.Polygon(contorno)
    chave = int(abs(desloc[0]) * 997 + abs(desloc[1]) * 131) if chave is None else chave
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
            d = _dentes(F.L, z0, z1, lado, 0 if lado < 0 else 1, chave)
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
        if chao is not None and p.bounds[3] < min(chao(p.bounds[0]), chao(c.x), chao(p.bounds[2])) - 0.7:
            continue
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
            elif uv_centro and mat == centro:
                uv = [uv_centro(s, z) for s, z in tri]
            else:
                uv = [(s + desloc[0], z + desloc[1]) for s, z in tri]
            area = (tri[1][0] - tri[0][0]) * (tri[2][1] - tri[0][1]) - (tri[2][0] - tri[0][0]) * (tri[1][1] - tri[0][1])
            # (s ao longo de t, z para cima): anti-horário em (s, z) tem a normal t × z = (t.y, −t.x)
            if abs(area) < 1e-7:                                      # pontos em linha
                continue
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
            sc2 = sc + 0.04 * np.sin(z * 1.1 + sc * 3)
            ww = w * 1.15 * (1.0 - 0.30 * np.clip(h, 0, 1)) * (0.55 + 0.9 * r)
            per = np.exp(-((s - sc2) / ww) ** 4)
            g *= 1 - forca * per * np.clip((1.12 - h) / 0.35, 0, 1) * (0.55 + 0.85 * r)
        f[d] = np.minimum(f[d], g)
    return np.clip(f, 0.2, 1)
