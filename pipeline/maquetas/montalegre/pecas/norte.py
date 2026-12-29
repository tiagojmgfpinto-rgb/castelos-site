"""Norte: as duas rodas baixas ligadas por muretes, com pavimento claro, a rampa de lajes com a placa e o passadiço de tábuas."""
from pecas.base import *  # noqa: F401,F403

Z_MIOLO = {"O": 1009.95, "E": 1010.85}
ZT_O = lambda x, y: float(np.interp(x, [-23, -17.6, -16.8, -15], [1010.85, 1010.9, 1011.4, 1011.3]))  # noqa: E731
ZT_E = lambda x, y: float(np.interp(y, [12.6, 13.5, 14.5, 18], [1011.6, 1011.62, 1011.55, 1011.5]))  # noqa: E731


def ztaipal(p0, z0, p1, z1):
    a, b = np.array(p0), np.array(p1)
    return lambda x, y: z0 + (z1 - z0) * float(np.clip((np.array([x, y]) - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1))


Z_RAMPA = ztaipal((-18, 8.5), 1011.05, (-16.65, -0.3), 1011.62)


def construir():
    r = np.random.default_rng(3)
    for k, R, zt in (("O", PL.RODA_O, ZT_O), ("E", PL.RODA_E, ZT_E)):
        m = Malha([])
        fora, miolo = shapely.Polygon(R["fora"]).buffer(0.3).buffer(-0.3), shapely.Polygon(R["miolo"]).buffer(0).buffer(-0.12).buffer(0.12)
        anel = fora.difference(miolo).difference(shapely.Polygon(PL.RAMPA).buffer(0.02))
        pe = lambda x, y: cota(x, y) - 0.7  # noqa: E731
        # muro de c. 0,75 m por fora; onde o anel é mais largo o meio está cheio de terra com relva (foto 21)
        largo = anel.difference(fora.exterior.buffer(0.78)).difference(miolo.buffer(0.42)).buffer(-0.1).buffer(0.1)
        muro = anel.difference(largo)
        prisma_z(m, shapely.segmentize(muro, 0.8), pe, lambda x, y: zt(x, y) - 0.12, "rodas_pedra")
        for g in shapely.get_parts(largo):
            if g.area > 0.4:
                prisma_z(m, shapely.segmentize(g, 0.6), pe, lambda x, y: zt(x, y) - 0.09, "rodas_relva")
        empedrado(m, muro.buffer(0.03), lambda x, y: zt(x, y) - 0.16, zt, 0.27, "rodas_topo", jz=0.032, r=r, junta=0.010, falta=0.04)
        pav = Malha([])                                    # à parte, para as lajes ficarem direitas e não seguirem a curva do anel
        prisma_z(pav, miolo.buffer(0.05).intersection(fora), lambda x, y: Z_MIOLO[k] - 0.5, lambda x, y: Z_MIOLO[k], "rodas_pavimento")
        pav.objeto("roda_pavimento_" + {"O": "poente", "E": "nascente"}[k], "ruinas", GRUPOS["Muralhas"])
        m.objeto("roda_" + {"O": "poente", "E": "nascente"}[k], "ruinas", GRUPOS["Muralhas"], linha=list(fora.exterior.coords))
    m = Malha([])
    # murete da roda nascente à menagem, em blocos rasteiros
    # mais largo e irregular do que os outros, com o meio mais baixo (foto 21)
    l = shapely.LineString(PL.MURETE_E)
    q0 = desviar(PL.MURETE_E, 0.55 + np.array([0.0, 0.18, 0.30, 0.12, 0.28, 0.10, 0.0]))
    q1 = desviar(PL.MURETE_E, -(0.55 + np.array([0.05, 0.05, 0.22, 0.34, 0.12, 0.22, 0.0])))
    g = shapely.Polygon([*q0, *q1[::-1]]).buffer(0)
    zmur = lambda x, y: cota(x, y) + 0.24 + 0.30 * min(1.0, l.distance(shapely.Point(x, y)) / 0.55)  # noqa: E731
    empedrado(m, g, lambda x, y: cota(x, y) - 0.5, zmur, 0.33, "murete_pedra", jz=0.075, falta=0.05, r=r)
    ocup = shapely.union_all([shapely.Polygon(PL.RODA_O["fora"]), shapely.Polygon(PL.RODA_E["fora"])]).buffer(0.05)
    for pts, w in PL.MURETES_LIGA:
        g = shapely.LineString(pts).buffer(w / 2, cap_style="flat").difference(ocup)
        empedrado(m, g, lambda x, y: cota(x, y) - 0.4, lambda x, y: cota(x, y) + 0.42, 0.30, "murete_pedra", jz=0.05, r=r)
    # soleira de lajes no fim das tábuas, entre as duas rodas
    sol = shapely.Polygon([(-15.6, 12.7), (-14.2, 12.9), (-13.6, 12.1), (-14.6, 11.1), (-15.3, 11.0)]).difference(ocup)
    prisma_z(m, sol, lambda x, y: cota(x, y) - 0.3, lambda x, y: cota(x, y) + 0.07, "rodas_pavimento")
    m.objeto("muretes_norte", "ruinas", GRUPOS["Muralhas"])
    q = Malha([])
    ram = shapely.Polygon(PL.RAMPA)
    prisma_z(q, ram, lambda x, y: cota(x, y) - 0.6, Z_RAMPA, "rodas_pedra", "rampa_lajes")
    a, b = np.array(PL.RAMPA[0]), np.array(PL.RAMPA[-1])   # chapa de corten do lado poente (foto 21)
    c = np.array(PL.RAMPA[-2])
    for p, s in ((a, b), (b, c)):
        f = Plano(p, s - p)
        L = float(np.hypot(*(s - p)))
        z0, z1 = Z_RAMPA(*p) + 0.06, Z_RAMPA(*s) + 0.06
        d = f.n * 0.02
        q.prisma([p - d, s - d, s + d, p + d], [cota(*p) - 0.4, cota(*s) - 0.4, cota(*s) - 0.4, cota(*p) - 0.4], [z0, z1, z1, z0], "corten")
    pl = np.array(PL.RAMPA_PLACA)
    zz = Z_RAMPA(*pl)
    q.prisma([pl + np.array(v) * 0.45 for v in ((-1, -1), (1, -1), (1, 1), (-1, 1))], zz - 0.02, zz + 0.04, "corten_escuro")
    q.prisma([pl + np.array(v) * 0.3 for v in ((-1, -1), (1, -1), (1, 1), (-1, 1))], zz, zz + 0.055, "rodas_pavimento")
    q.objeto("rampa", "passadico", GRUPOS["Muralhas"], linha=[(-18.0, 9.0), (-16.6, -1.0)])
    # passadiço de tábuas a direito, do adro às ruínas
    t = Malha([])
    a, b = np.array(PL.PASSADICO[0]), np.array(PL.PASSADICO[-1])
    L = float(np.hypot(*(b - a)))
    d, n = unit(b - a), None
    n = np.array([d[1], -d[0]])
    k = int(L / 0.15)                                      # tábuas de 14 cm com 1 cm de fresta
    r = np.random.default_rng(12)
    zs = np.array([cota(*(a + d * L * i / k)) for i in range(k + 1)])
    zs = np.interp(np.arange(k + 1), np.arange(0, k + 1, 6), zs[::6]) if k > 12 else zs

    w = PL.PASSADICO_LARG / 2
    for i in range(k):
        p0, p1 = a + d * (L * i / k + 0.006), a + d * (L * (i + 1) / k - 0.006)
        f0, sai, z0 = len(t.f), r.normal(0, 0.012), zs[i] + 0.12
        t.prisma([p0 - n * w, p1 - n * w, p1 + n * w, p0 + n * w], [zs[i] + 0.05, zs[i + 1] + 0.05, zs[i + 1] + 0.05, zs[i] + 0.05],
                 [zs[i] + 0.12, zs[i + 1] + 0.12, zs[i + 1] + 0.12, zs[i] + 0.12], "passadico_tabuas", topo=False)
        t.poli([(*(p0 - n * (w + sai)), z0), (*(p1 - n * (w + sai)), zs[i + 1] + 0.12), (*(p1 + n * w), zs[i + 1] + 0.12), (*(p0 + n * w), z0)], (0, 0, 1), "passadico_tabuas",
               uvf=lambda v, p0=p0, i=i: (float((v[:2] - p0) @ n) + 1.37 * i, float((v[:2] - p0) @ d) + 0.31 * i))
        t.tom(f0, float(np.exp(r.normal(0, 0.10))))
    for s in (-1, 1):   # longarinas
        for i in range(0, k, 6):
            j = min(i + 6, k)
            p0, p1 = a + d * L * i / k + n * s * (w - 0.06), a + d * L * j / k + n * s * (w - 0.06)
            t.prisma([p0 - n * 0.05, p1 - n * 0.05, p1 + n * 0.05, p0 + n * 0.05], [zs[i] - 0.3, zs[j] - 0.3, zs[j] - 0.3, zs[i] - 0.3],
                     [zs[i] + 0.05, zs[j] + 0.05, zs[j] + 0.05, zs[i] + 0.05], "passadico_tabuas")
    # soleira de lajes entre as rodas, do fim das tábuas à roda poente
    # balizadores baixos de corten, de um lado e do outro (foto 27)
    for i, s in enumerate(np.arange(1.2, L - 0.5, 3.4)):
        sg = 1 if i % 2 else -1
        p = a + d * s + n * sg * (w + 0.12)
        z = cota(*p)
        t.prisma([p + d * x * 0.05 + n * y * 0.05 for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))], z - 0.2, z + 0.62, "balizador")
    t.objeto("passadico", "passadico", GRUPOS["Muralhas"])
    MEDIDAS["passadico"] = {"comprimento": round(L, 1), "largura": PL.PASSADICO_LARG}
