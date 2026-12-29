"""Envolvente dentro da base: casas da vila em volumes simples de um só cinzento, o muro do caminho poente e o do quintal a sul.

Plantas do OpenStreetMap (dados/fontes.json); beirados e cumes da nuvem de 2024 (classe 6), lidos uma vez e escritos em CASAS."""
from pecas.base import *  # noqa: F401,F403

# id em fontes.json -> (beirado, cume)
CASAS = {31: (993.2, 997.6), 43: (1006.6, 1008.9), 60: (1005.0, 1007.3)}
MURO_CAMINHO = [(-42.3, 49.3), (-50.3, 30.9), (-56.3, 21.4), (-62.3, 12.9), (-66.3, 4.9)]
MURO_QUINTAL = [(-37.9, -49.9), (-30.6, -47.6), (-26.0, -55.6), (-19.7, -66.4)]


def casa(m, pol, zb, zc):
    """Duas águas segundo o lado maior; o que passa a base corta-se a prumo."""
    c = np.array(shapely.minimum_rotated_rectangle(pol).exterior.coords)[:4]
    a, b = c[1] - c[0], c[2] - c[1]
    d, lado = (unit(a), b) if np.hypot(*a) >= np.hypot(*b) else (unit(b), a)
    n = np.array([-d[1], d[0]])
    meia, o = float(np.hypot(*lado)) / 2, c.mean(0)
    dentro = pol.intersection(PL.DISCO.buffer(-0.4))
    eixo = shapely.Polygon([o - d * 60, o + d * 60, o + d * 60 + n * 60, o - d * 60 + n * 60])
    zt = lambda x, y: zc - (zc - zb) * min(abs((np.array([x, y]) - o) @ n) / meia, 1.0)  # noqa: E731
    for p in (dentro.intersection(eixo), dentro.difference(eixo)):
        for q in shapely.get_parts(p):
            if q.geom_type == "Polygon" and q.area > 1:
                b = np.array(q.exterior.coords)
                z0 = min(cota(x, y) for x, y in b) - 0.8
                prisma_z(m, q.simplify(0.02), lambda x, y: z0, zt, "envolvente", "envolvente_telhado")


def construir():
    from shapely.geometry import shape
    m = Malha([])
    for i, (zb, zc) in CASAS.items():
        casa(m, shape(F["edificios"][i]["geometria"]).buffer(0), zb, zc)
    g = shapely.LineString(MURO_QUINTAL).buffer(0.2, cap_style="flat", join_style="mitre").intersection(PL.DISCO.buffer(-0.4))
    prisma_z(m, shapely.segmentize(g, 2.0), lambda x, y: cota(x, y) - 0.8, lambda x, y: cota(x, y) + 1.0, "envolvente")
    m.objeto("Envolvente_casas", "envolvente", GRUPOS["Envolvente"], uv=None)
    w = Malha([])
    g = shapely.LineString(MURO_CAMINHO).buffer(0.22, cap_style="flat", join_style="mitre").intersection(PL.DISCO.buffer(-0.4))
    prisma_z(w, shapely.segmentize(g, 1.5), lambda x, y: cota(x, y) - 0.6, lambda x, y: cota(x, y) + 0.5, "murete_caminho")
    w.objeto("muro_caminho", "envolvente", GRUPOS["Envolvente"], linha=MURO_CAMINHO)
