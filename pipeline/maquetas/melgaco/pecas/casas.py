"""Casas da envolvente em cinzento neutro e volumes simples: cada casa com a sua planta e as águas que o LiDAR 2025 mostra.

As plantas a nascente de x -68 vêm de dados/fotogrametria.json (m_casas); as de poente e sul foram traçadas da mesma maneira,
sobre o mapa de orientação das águas do LiDAR a 25 cm. Beirado e cumeeira medem-se no LiDAR, por casa."""
import numpy as np
import shapely
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt

from . import env_planta as ep
from . import vila
from .comum import AQUI, MED, Malha, unit

# id: (planta do beirado, [cumeeiras (de, para)]); sem cumeeira = cobertura plana ou quase
POENTE = {
    "O1a": ([(-97.4, -20.6), (-93.4, -20.4), (-88.4, -23.2), (-93.2, -31.0), (-99.2, -28.8)], [((-93.6, -24.2), (-94.6, -26.2))]),
    "O1b": ([(-88.4, -23.2), (-84.0, -25.6), (-89.2, -34.0), (-93.2, -31.0)], [((-86.4, -25.6), (-90.6, -32.0))]),
    "O2a": ([(-83.6, -26.8), (-78.0, -29.0), (-83.8, -43.7), (-89.6, -42.0)], [((-80.9, -30.6), (-86.4, -42.6))]),
    "O2b": ([(-78.0, -29.0), (-72.4, -31.0), (-77.3, -47.2), (-80.5, -44.6), (-83.8, -43.7)], [((-75.6, -32.6), (-81.0, -45.2))]),
    "O3": ([(-103.4, -38.4), (-96.0, -40.2), (-95.4, -43.6), (-93.0, -44.4), (-95.6, -51.4), (-108.0, -47.6)], [((-106.6, -44.6), (-96.6, -47.2))]),
    "O4": ([(-102.0, -37.0), (-97.0, -34.0), (-90.6, -36.2), (-91.8, -40.0), (-96.2, -38.6)], []),
    "O5": ([(-90.4, -47.6), (-81.2, -51.6), (-82.6, -58.0), (-93.4, -52.4)], [((-90.2, -50.8), (-82.0, -54.4))]),
    "O6": ([(-81.2, -51.4), (-77.8, -47.8), (-65.6, -52.3), (-67.4, -58.0), (-75.6, -61.8), (-82.6, -58.0)], [((-81.6, -53.2), (-66.8, -56.6))]),
    "O7": ([(-77.0, -44.4), (-70.2, -44.0), (-69.6, -48.6), (-66.0, -49.4), (-65.6, -52.3), (-77.8, -47.8)], []),
    "O8a": ([(-74.6, -58.4), (-70.4, -58.2), (-72.8, -65.6), (-76.4, -62.6)], [((-72.0, -58.4), (-74.8, -63.8))]),
    "O8b": ([(-70.4, -58.2), (-66.6, -58.2), (-68.4, -68.0), (-72.8, -65.6)], [((-68.6, -58.4), (-70.6, -66.4))]),
    "O8c": ([(-66.6, -58.2), (-61.8, -59.6), (-61.6, -67.0), (-66.4, -68.6), (-68.4, -68.0)], [((-64.2, -61.0), (-64.8, -65.6))]),
    "O9a": ([(-62.0, -53.4), (-46.2, -54.6), (-46.8, -62.4), (-57.8, -61.4), (-61.8, -61.0)], [((-51.6, -54.2), (-51.9, -62.0))]),
    "O9b": ([(-57.8, -61.4), (-46.8, -62.4), (-47.6, -74.0), (-57.6, -71.6)], [((-51.9, -62.0), (-52.5, -72.8))]),
    "O10a": ([(-43.2, -64.0), (-30.6, -65.6), (-30.4, -71.4), (-43.6, -69.6)], [((-43.4, -66.8), (-30.5, -68.6))]),
    "O10b": ([(-43.6, -69.6), (-30.4, -71.4), (-30.0, -79.6), (-43.4, -75.6)], [((-43.5, -71.4), (-30.3, -73.6))]),
    "O11": ([(-42.4, -58.4), (-32.0, -60.0), (-31.8, -64.6), (-43.0, -63.2)], []),
    "O12": ([(-82.6, 14.4), (-74.8, 13.8), (-75.6, 8.4), (-83.0, 9.4)], [((-82.8, 12.2), (-75.2, 12.0))]),
    "O13": ([(-83.0, 8.4), (-75.8, 8.2), (-77.6, 1.8), (-79.2, 0.2), (-85.6, 1.6), (-84.6, 5.4)], [((-82.2, 5.4), (-78.6, 5.0))]),
    "O14": ([(-75.4, 2.6), (-68.2, 0.6), (-70.6, -6.8), (-77.6, -3.4)], [((-72.0, 1.7), (-74.4, -4.9))]),
    "O15a": ([(-82.2, -2.6), (-74.0, -5.2), (-74.4, -9.4), (-79.0, -9.4), (-84.8, -6.4)], [((-81.6, -5.0), (-76.0, -7.2))]),
    "O15b": ([(-84.8, -6.4), (-80.8, -8.6), (-86.4, -20.6), (-91.8, -17.6)], [((-83.2, -8.6), (-88.6, -18.2))]),
    "O15c": ([(-80.8, -8.6), (-76.6, -9.8), (-82.0, -23.6), (-86.4, -20.6)], [((-78.8, -9.2), (-84.2, -22.1))]),
    "O16": ([(-84.2, 47.4), (-78.4, 48.8), (-77.4, 44.2), (-62.4, 45.4), (-62.6, 39.0), (-83.4, 36.6)], []),
}
MURO_QUINTAL = [(-70.4, -11.0), (-59.2, -13.4), (-62.8, -30.6), (-74.8, -27.0), (-70.4, -11.0)]

S = np.load(AQUI / "dados" / "superficie.npz")
_SUP, _p, _x0, _y0 = S["z"] / 100.0 + float(S["base"]), float(S["passo"]), float(S["x0"]), float(S["y0"])


def sup(x, y):
    i = np.clip(((np.asarray(y) - _y0) / _p).astype(int), 0, _SUP.shape[0] - 1)
    j = np.clip(((np.asarray(x) - _x0) / _p).astype(int), 0, _SUP.shape[1] - 1)
    return _SUP[i, j]


def _cota_beirado(g, cume):
    a = g.buffer(-0.45)
    if a.is_empty:
        return cume - 1.0
    q = np.array(shapely.segmentize(max(shapely.get_parts(a), key=lambda k: k.area).exterior, 0.4).coords)
    return float(np.percentile(sup(q[:, 0], q[:, 1]), 25))


def _partes(pol, cum):
    """Várias cumeeiras paralelas: cada uma a sua casa, partidas a meio entre elas."""
    if len(cum) < 2:
        return [(pol, cum)]
    pts, dono = [], []
    for i, (a, b, _) in enumerate(cum):
        L = shapely.LineString([a, b])
        for s in np.linspace(0, 1, 12):
            pts.append(L.interpolate(s, normalized=True))
            dono.append(i)
    cel = shapely.get_parts(shapely.voronoi_polygons(shapely.MultiPoint(pts), extend_to=pol.buffer(5)))
    out = []
    for i, c in enumerate(cum):
        g = shapely.union_all([q for q in cel if any(q.contains(p) for p, d in zip(pts, dono) if d == i)]).intersection(pol).simplify(0.25)
        g = max(shapely.get_parts(g), key=lambda k: k.area)
        out.append((g, [c]))
    return out


def casa(m, pol, cum, chao, beirado, cor):
    """Paredes até ao beirado e telhado com a cumeeira dada; se ela chega à parede, a empena sobe até lá."""
    pol = shapely.geometry.polygon.orient(pol.simplify(0.05), 1.0)
    c = [tuple(p) for p in np.array(pol.exterior.coords)[:-1]]
    alt = {i: beirado for i in range(len(c))}
    pontas = []
    if cum:
        (a, b, zc) = cum
        dentro = []
        for p in (a, b):
            P = shapely.Point(p)
            d = pol.exterior.distance(P)
            if d < 1.7 or not pol.contains(P):      # empena
                q = pol.exterior.interpolate(pol.exterior.project(P))
                k = min(range(len(c)), key=lambda i: shapely.LineString([c[i], c[(i + 1) % len(c)]]).distance(q))
                if min(np.hypot(c[k][0] - q.x, c[k][1] - q.y), np.hypot(c[(k + 1) % len(c)][0] - q.x, c[(k + 1) % len(c)][1] - q.y)) < 0.4:
                    k0 = k if np.hypot(c[k][0] - q.x, c[k][1] - q.y) < 0.4 else (k + 1) % len(c)
                    alt[k0] = zc
                    dentro.append(c[k0])
                    continue
                c.insert(k + 1, (q.x, q.y))
                alt = {i + (i > k): z for i, z in alt.items()}
                alt[k + 1] = zc
                dentro.append((q.x, q.y))
            else:
                dentro.append((float(p[0]), float(p[1])))
                pontas.append((float(p[0]), float(p[1])))
        cum = (dentro[0], dentro[1], zc)
    n = len(c)
    V2 = [Vector(p) for p in c] + [Vector(p) for p in pontas]
    zs = [alt[i] for i in range(n)] + [cum[2]] * len(pontas) if cum else [alt[i] for i in range(n)]
    ar = [(i, (i + 1) % n) for i in range(n)]
    if cum:
        idx = [min(range(len(V2)), key=lambda i: (V2[i] - Vector(p)).length) for p in cum[:2]]
        if idx[0] != idx[1]:
            ar.append(tuple(idx))
    vs, _, fs, ov, *_ = delaunay_2d_cdt(V2, ar, [], 0, 1e-4)
    z = []
    for i, v in enumerate(vs):
        if ov[i]:
            z.append(zs[ov[i][0]])
        else:
            z.append(cum[2] if cum else beirado)
    for f in fs:
        if not pol.buffer(1e-3).contains(shapely.Point(sum(vs[i][0] for i in f) / 3, sum(vs[i][1] for i in f) / 3)):
            continue
        P = np.array([(*vs[i][:], z[i]) for i in f])
        if np.cross(P[1] - P[0], P[2] - P[0])[2] < 0:
            P = P[::-1]
        m.plana(P, cor, "cinza_viz")
    pe = chao - 1.0
    for i in range(n):
        j = (i + 1) % n
        m.plana([(*c[i], pe), (*c[j], pe), (*c[j], alt[j]), (*c[i], alt[i])], cor, "cinza_viz")


def lista():
    out = []
    for c in MED["m_casas"]["lista"]:
        out.append((c["id"].split()[0], c["poligono"], [(q["de"], q["para"], q["cota"]) for q in c["cumeeiras"]], c["beirado"]))
    for k, (p, r) in POENTE.items():
        out.append((k, p, [(a, b, None) for a, b in r], None))
    return out


def construir(ctx):
    m = Malha(["cinza_viz"])
    corta = shapely.union_all([ctx.cerca.buffer(0.25), vila.planta(0.15), vila.corredor_pn(0.6), vila.corredor_pb(0.8),
                               shapely.Polygon(MED["f_pentagonal"]["planta_topo_fora"]).buffer(0.8),
                               shapely.Polygon([MED["f_plataforma_NO"]["planta_topo_fora"][k] for k in ("NO", "NE", "SE", "SO")]).buffer(0.8),
                               shapely.Polygon(MED["h_barbaca"]["muro_O"]["contorno"]).buffer(0.2), shapely.Polygon(MED["h_barbaca"]["muro_S"]["contorno"]).buffer(0.2)])
    dentro = ep.DISCO.buffer(-0.25)
    livres, plantas, n = shapely.Polygon(), [], 0
    for nome, p, cum, beir in lista():
        pol = shapely.make_valid(shapely.Polygon(p)).buffer(0).intersection(dentro).difference(corta).difference(livres.buffer(0.02))
        for g in shapely.get_parts(pol):
            if g.geom_type != "Polygon" or g.area < 5:
                continue
            for h, cs in _partes(g, [c for c in cum if shapely.LineString(c[:2]).intersects(g)]):
                h = max(shapely.get_parts(h.buffer(-0.02, join_style="mitre")), key=lambda k: k.area)
                q = np.array(shapely.segmentize(h.exterior, 1.0).coords)
                chao = float(np.min(ctx.chao(q[:, 0], q[:, 1])))
                cc = None
                if cs:
                    a, b, zc = cs[0]
                    if zc is None:
                        t = np.linspace(0.05, 0.95, 15)
                        r = np.asarray(a) + (np.asarray(b) - np.asarray(a)) * t[:, None]
                        zc = float(np.percentile(np.maximum.reduce([sup(r[:, 0] + dx, r[:, 1] + dy) for dx in (-0.25, 0, 0.25) for dy in (-0.25, 0, 0.25)]), 50))
                    cc = (a, b, zc)
                b_ = _cota_beirado(h, cc[2] if cc else 190.0) if beir is None or len(cum) > 1 else beir
                if not cc:
                    k = h.buffer(-0.6) if not h.buffer(-0.6).is_empty else h
                    gx, gy = np.meshgrid(np.arange(*k.bounds[::2], 0.5), np.arange(*k.bounds[1::2], 0.5))
                    ok = shapely.contains_xy(k, gx, gy)
                    b_ = float(np.median(sup(gx[ok], gy[ok]))) if ok.any() else b_
                if cc:
                    b_ = min(b_, cc[2] - 0.5)
                b_ = max(b_, chao + 2.2)
                casa(m, h, cc, chao, b_, (1, 1, 1))
                plantas.append(h)
                n += 1
        livres = shapely.union_all([livres, pol])
    # casa baixa encostada à cerca, a norte da pentagonal: uma só água a descer para nascente, em duas alas com tacaniças
    cb = MED["l_exterior"]["casa_baixa_cerca"]
    p = np.array(cb["contorno"], float)
    zc, zb, ch = cb["junto_a_cerca"], cb["beirado_E"], cb["chao"]
    # contorno: NO, NE, meio E, SE, SO, meio O
    # encosta mesmo à cerca: os três pontos de poente vão até à face dela
    for k in (0, 4, 5):
        q = shapely.shortest_line(shapely.Point(p[k]), ctx.cerca).coords[1]
        p[k] = np.array(q) + unit(np.array(q) - p[k]) * 0.12
    no, ne, me_, se, so, mo = p
    cor = (1, 1, 1)
    tN, tS = no + (mo - no) * 0.22, so + (mo - so) * 0.16
    for q in ([(*no, zb + 0.15), (*ne, zb), (*tN, zc)], [(*tN, zc), (*ne, zb), (*me_, zb), (*mo, zc)], [(*mo, zc), (*me_, zb), (*se, zb), (*tS, zc)],
              [(*tS, zc), (*se, zb), (*so, zb + 0.15)]):
        q = np.array(q)
        nn = np.cross(q[1] - q[0], q[2] - q[0])
        m.plana(q if nn[2] > 0 else q[::-1], cor, "cinza_viz")
    ring = [(no, zb + 0.15), (ne, zb), (me_, zb), (se, zb), (so, zb + 0.15), (tS, zc), (mo, zc), (tN, zc)]
    for (a, za), (b, zb_) in zip(ring, ring[1:] + ring[:1]):   # sentido dos ponteiros do relógio: vira-se
        m.plana([(*b, ch - 1.2), (*a, ch - 1.2), (*a, za), (*b, zb_)], cor, "cinza_viz")
    plantas.append(shapely.Polygon(p))
    # muro do quintal a sul da Rua Direita
    for a, b in zip(MURO_QUINTAL[:-1], MURO_QUINTAL[1:]):
        g = shapely.LineString([a, b]).buffer(0.2, cap_style="square")
        q = np.array(g.exterior.coords)[:-1]
        cz = float(np.max(ctx.chao(q[:, 0], q[:, 1])))
        casa(m, shapely.Polygon(q), None, cz - 1.0, min(cz + 2.0, 182.4), (1, 1, 1))
    ctx.casas = shapely.union_all(plantas)
    m.objeto("envolvente", ctx.MATS, "envolvente", ctx.GRUPOS["Envolvente"])
    ctx.anotar("casas", total=n + 1)
