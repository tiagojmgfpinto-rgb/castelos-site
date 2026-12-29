"""Pátio: alicerces de pedra seca, pilaretes, cisterna com grade de ferro e o arco de lajes baixas junto às portas."""
from pecas.base import *  # noqa: F401,F403

CIST = shapely.Polygon(PL.CISTERNA)
Z_BOCA = 1011.24


def planta_caixa(x, y, lado, ang):
    a = math.radians(ang)
    return [np.array([x, y]) + np.array([math.cos(a) * u - math.sin(a) * v, math.sin(a) * u + math.cos(a) * v]) * lado / 2 for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def caixas():
    """Caixas de luz de corten rentes ao chão, a acompanhar a inclinação do terreno (que tem ali um buraco à medida)."""
    m = Malha([])
    for x, y, lado, ang, tampa in PL.CAIXAS:
        P = np.array(planta_caixa(x, y, lado * 1.15, ang) + [np.array([x, y])])
        co = np.linalg.lstsq(np.column_stack([P, np.ones(5)]), np.array([cota(*p) for p in P]), rcond=None)[0]
        zc = lambda p, dz: float(co[0] * p[0] + co[1] * p[1] + co[2]) + dz  # noqa: E731
        q = lambda l: planta_caixa(x, y, l, ang)  # noqa: E731
        lam = 0.10
        a, b = q(lado), q(lado - 2 * lam)
        for i in range(4):                                                               # aro
            j = (i + 1) % 4
            t = [a[i], a[j], b[j], b[i]]
            m.prisma(t, [zc(p, -0.35) for p in t], [zc(p, 0.055) for p in t], "corten")
        if tampa == "escura":
            m.prisma(b, [zc(p, -0.2) for p in b], [zc(p, 0.035) for p in b], "caixa_tampa")
            continue
        d = 0.0 if tampa == "vidro" else -0.10                                           # vidro com grelha; as de fora são mais fundas
        r1 = q(lado - 2 * lam - 0.22) if tampa == "vidro" else b
        if tampa == "vidro":                                                             # ripas de corten à volta do vidro (s04)
            m.prisma(b, [zc(p, -0.2) for p in b], [zc(p, 0.005) for p in b], "corten_escuro")
            u, v = np.array(b[1]) - b[0], np.array(b[3]) - b[0]
            for k in range(9):
                for w0, w1 in ((0.0, 0.14), (0.86, 1.0)):
                    p0, p1 = b[0] + u * (k + 0.5) / 9 + v * w0, b[0] + u * (k + 0.5) / 9 + v * w1
                    m.barra((*p0, zc(p0, 0.03)), (*p1, zc(p1, 0.03)), 0.022, "corten", k=4, pontas=True)
        m.prisma(r1, [zc(p, d - 0.15) for p in r1], [zc(p, d + 0.022) for p in r1], "caixa_vidro" if tampa == "vidro" else "caixa_vidro_escuro")
        for k in range(1, 6):
            p0, p1 = (np.array(r1[i]) + (np.array(r1[j]) - r1[i]) * k / 6 for i, j in ((0, 1), (3, 2)))
            m.barra((*p0, zc(p0, d + 0.03)), (*p1, zc(p1, d + 0.03)), 0.010, "ferro", k=4)
    m.objeto("caixas_corten", "patio", GRUPOS["Muralhas"])


def cercadura():
    """Cercadura de madeira no bordo do relvado a sudoeste: prumos redondos e duas travessas (s10 e s07)."""
    m = Malha([])
    l = shapely.LineString(PL.CERCADURA)
    n = int(round(l.length / 2.0))
    P = [np.array(l.interpolate(i / n, normalized=True).coords[0]) for i in range(n + 1)]
    for p in P:
        z = cota(*p)
        m.barra((*p, z - 0.3), (*p, z + 1.05), 0.06, "cercadura_madeira", k=8, pontas=True)
    for a, b in zip(P[:-1], P[1:]):
        for h in (0.45, 0.88):
            m.barra((*a, cota(*a) + h), (*b, cota(*b) + h), 0.04, "cercadura_madeira", k=6)
    m.objeto("cercadura", "terreno", GRUPOS["Terreno"])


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
        q = lambda l, a=0.3: [np.array(c) + np.array([math.cos(a) * u - math.sin(a) * v, math.sin(a) * u + math.cos(a) * v]) * l / 2 for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))]  # noqa: E731
        for k, (z0, z1, l) in enumerate(((-0.35, 0.44, 0.46), (0.45, 0.88, 0.45))):     # fuste quadrado, em dois blocos
            f0 = len(p.f)
            p.prisma(q(l), z + z0, z + z1, "pilares_pedra", fundo=k > 0)
            p.tom(f0, 0.97 + 0.05 * k + 1e-4)
        f0 = len(p.f)                                                                    # capa saliente com o topo em pirâmide baixa
        p.prisma(q(0.62), z + 0.88, z + 0.99, "pilares_pedra", topo=False, fundo=True)
        p.piramide(q(0.62), z + 0.99, z + 1.13, "pilares_pedra")
        p.tom(f0, 1.06)
        for _ in range(2):                                                               # gasta os números dos blocos da 1.0, para o murete a seguir sair igual
            bloco(Malha([]), c, 0.3, 0.5, 0.5, z, z + 1, "pilares_pedra", r=r)
    p.objeto("pilaretes", "ruinas", GRUPOS["Muralhas"])
    q = Malha([])
    l = shapely.LineString(PL.MURETE_ARCO)
    la = muro_seco(q, l, 0.42, lambda x, y: cota(x, y) - 0.3, lambda x, y: cota(x, y) + 0.2, "murete_arco", "murete_arco", r, passo=(0.45, 0.95), dente=0.025)
    q.objeto("murete_arco", "patio", GRUPOS["Muralhas"], linha=la)
    # cisterna: paredes de pedra, fundo e escada, e a grade quadrada de ferro por cima
    k = Malha([])
    fora = CIST.buffer(0.35, join_style="mitre")
    meio = CIST.buffer(0.12, join_style="mitre")                 # aro de betão claro liso (s05); o poço é de pedra
    prisma_z(k, fora.difference(meio), lambda x, y: Z_BOCA - 3.6, Z_BOCA, "cisterna_aro")
    prisma_z(k, meio.difference(CIST), lambda x, y: Z_BOCA - 0.28, Z_BOCA, "cisterna_aro")
    prisma_z(k, meio.difference(CIST), lambda x, y: Z_BOCA - 3.6, Z_BOCA - 0.27, "cisterna_pedra")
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
    caixas()
    cercadura()
