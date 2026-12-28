"""Pátio: alicerces de pedra seca, pilaretes, cisterna com grade de ferro e o arco de lajes baixas junto às portas."""
from pecas.base import *  # noqa: F401,F403

CIST = shapely.Polygon(PL.CISTERNA)
Z_BOCA = 1011.24


def construir():
    r = np.random.default_rng(9)
    m = Malha([])
    for pts, w, h0, h1 in PL.ALICERCES.values():
        l = shapely.LineString(pts)
        g = l.buffer(w / 2, cap_style="flat").difference(PL.RUINA.buffer(0.05)).difference(CIST.buffer(0.3))
        for p in shapely.get_parts(g):
            a = math.atan2(pts[-1][1] - pts[0][1], pts[-1][0] - pts[0][0])
            empedrado(m, p, lambda x, y: cota(x, y) - 0.35, lambda x, y: cota(x, y) + r.uniform(h0, h1), 0.48, "alicerces_pedra", jz=0.04, falta=0.05, r=r, junta=0.02, ang=a)
    m.objeto("alicerces", "ruinas", GRUPOS["Muralhas"], uv=2.0)
    p = Malha([])
    for c in PL.PILARES:
        z = cota(*c)
        bloco(p, c, 0.3, 0.55, 0.55, z - 0.3, z + 0.28, "pilares_pedra", r=r)
        bloco(p, c, 0.3, 0.42, 0.42, z + 0.27, z + 1.05, "pilares_pedra", r=r, irr=0.03)
    p.objeto("pilaretes", "ruinas", GRUPOS["Muralhas"], uv=2.0)
    q = Malha([])
    l = shapely.LineString(PL.MURETE_ARCO)
    empedrado(q, l.buffer(0.2, cap_style="flat"), lambda x, y: cota(x, y) - 0.3, lambda x, y: cota(x, y) + 0.2, 0.5, "murete_arco", jz=0.03, r=r)
    q.objeto("murete_arco", "patio", GRUPOS["Muralhas"], uv=2.0)
    # cisterna: paredes de pedra, fundo e escada, e a grade quadrada de ferro por cima
    k = Malha([])
    fora = CIST.buffer(0.35, join_style="mitre")
    prisma_z(k, fora.difference(CIST), lambda x, y: Z_BOCA - 3.6, Z_BOCA, "cisterna_pedra")
    b = np.array(shapely.geometry.polygon.orient(CIST, 1).exterior.coords)[:-1]
    k.poli([(*v, Z_BOCA - 3.4) for v in b], (0, 0, 1), "cisterna_fundo")
    c0, c1, c3 = b[0], b[1], b[3]
    e1, e2 = unit(c1 - c0), unit(c3 - c0)
    for i in range(9):   # escada de pedra encostada a uma parede
        o = c0 + e1 * (0.05 + 0.38 * i)
        k.prisma([o, o + e1 * 0.4, o + e1 * 0.4 + e2 * 0.8, o + e2 * 0.8], Z_BOCA - 3.45, Z_BOCA - 0.4 - 0.32 * i, "cisterna_pedra")
    k.objeto("cisterna", "cisterna", GRUPOS["Muralhas"], uv=2.0)
    g = Malha([])
    zg = Z_BOCA + 0.12
    q_ = [c0, c1, b[2], c3]
    for a, c in zip(q_, q_[1:] + q_[:1]):
        g.barra((*a, zg), (*c, zg), 0.05, "cisterna_grade", k=4)
    L1, L2 = float(np.hypot(*(c1 - c0))), float(np.hypot(*(c3 - c0)))
    for i in range(1, int(L1 / 0.3)):
        t = i / int(L1 / 0.3)
        g.barra((*(c0 + (c1 - c0) * t), zg), (*(c3 + (b[2] - c3) * t), zg), 0.016, "cisterna_grade", k=4)
    for i in range(1, int(L2 / 0.3)):
        t = i / int(L2 / 0.3)
        g.barra((*(c0 + (c3 - c0) * t), zg + 0.02), (*(c1 + (b[2] - c1) * t), zg + 0.02), 0.016, "cisterna_grade", k=4)
    for v in q_:
        g.barra((*v, Z_BOCA - 0.05), (*v, zg), 0.05, "cisterna_grade", k=4)
    g.objeto("cisterna_grade", "cisterna", GRUPOS["Muralhas"], uv=None)
    MEDIDAS["cisterna"] = {"bocal": Z_BOCA}
