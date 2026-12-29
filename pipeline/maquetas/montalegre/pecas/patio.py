"""Pátio: alicerces de pedra seca, pilaretes, cisterna com grade de ferro e o arco de lajes baixas junto às portas."""
from pecas.base import *  # noqa: F401,F403

CIST = shapely.Polygon(PL.CISTERNA)
Z_BOCA = 1011.24


def construir():
    r = np.random.default_rng(9)
    m, ls = Malha([]), []
    for pts, w, h0, h1 in PL.ALICERCES.values():
        l = shapely.LineString(pts)
        g = l.buffer(w / 2, cap_style="flat").difference(PL.RUINA.buffer(0.05)).difference(CIST.buffer(0.3))
        for p in shapely.get_parts(g):
            a = math.atan2(pts[-1][1] - pts[0][1], pts[-1][0] - pts[0][0])
            _ = a
            ls += muro_seco(m, pts, w, lambda x, y: cota(x, y) - 0.45, lambda x, y: max(cota(x + a_, y + b_) for a_, b_ in ((0, 0), (0.35, 0), (-0.35, 0), (0, 0.35), (0, -0.35))) + r.uniform(h0, h1), "alicerces_pedra", "alicerces_topo", r, passo=(0.35, 0.8), filas=2 if w > 0.5 else 1,
                            dente=0.03, dentro=p)
    m.objeto("alicerces", "ruinas", GRUPOS["Muralhas"], linha=ls)
    p = Malha([])
    for c in PL.PILARES:
        z = cota(*c)
        bloco(p, c, 0.3, 0.55, 0.55, z - 0.3, z + 0.28, "pilares_pedra", r=r)
        bloco(p, c, 0.3, 0.42, 0.42, z + 0.27, z + 1.05, "pilares_pedra", r=r, irr=0.03)
    p.objeto("pilaretes", "ruinas", GRUPOS["Muralhas"])
    q = Malha([])
    l = shapely.LineString(PL.MURETE_ARCO)
    la = muro_seco(q, l, 0.42, lambda x, y: cota(x, y) - 0.3, lambda x, y: cota(x, y) + 0.2, "murete_arco", "murete_arco", r, passo=(0.45, 0.95), dente=0.025)
    q.objeto("murete_arco", "patio", GRUPOS["Muralhas"], linha=la)
    # cisterna: paredes de pedra, fundo e escada, e a grade quadrada de ferro por cima
    k = Malha([])
    fora = CIST.buffer(0.35, join_style="mitre")
    prisma_z(k, fora.difference(CIST), lambda x, y: Z_BOCA - 3.6, Z_BOCA, "cisterna_pedra")
    b = np.array(shapely.geometry.polygon.orient(CIST, 1).exterior.coords)[:-1]
    k.poli([(*v, Z_BOCA - 3.4) for v in b], (0, 0, 1), "cisterna_fundo")
    c0, c1, c3 = b[0], b[1], b[3]
    e1, e2 = unit(c1 - c0), unit(c3 - c0)
    for i in range(12):   # escada de pedra encostada a uma parede, clara, visível pela grade (fotos 38 e 42)
        o = c0 + e1 * (0.04 + 0.28 * i)
        f0 = len(k.f)
        k.prisma([o, o + e1 * 0.28, o + e1 * 0.28 + e2 * 0.95, o + e2 * 0.95], Z_BOCA - 3.45, Z_BOCA - 0.22 - 0.25 * i, "cisterna_pedra", mat_topo="cisterna_escada")
        k.tons[len(k.f) - 1] = 1.0 - 0.02 * i + 1e-4
        k.prisma([o - e1 * 0.03, o + e1 * 0.02, o + e1 * 0.02 + e2 * 0.97, o - e1 * 0.03 + e2 * 0.97], Z_BOCA - 0.32 - 0.25 * i, Z_BOCA - 0.215 - 0.25 * i, "cisterna_escada", fundo=True)
    k.objeto("cisterna", "cisterna", GRUPOS["Muralhas"])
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
