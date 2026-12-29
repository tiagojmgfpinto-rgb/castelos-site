"""Norte: as duas rodas baixas ligadas por muretes, com pavimento claro, a rampa de lajes com a placa e o passadiço de tábuas."""
from pecas.base import *  # noqa: F401,F403

Z_MIOLO = {"O": 1009.95, "E": 1010.85}
ZT_O = lambda x, y: float(np.interp(x, [-23, -17.6, -16.8, -15], [1010.85, 1010.9, 1011.4, 1011.3]))  # noqa: E731
ZT_E = lambda x, y: float(np.interp(y, [12.6, 13.5, 14.5, 18], [1011.6, 1011.62, 1011.55, 1011.5]))  # noqa: E731


def ztaipal(p0, z0, p1, z1):
    a, b = np.array(p0), np.array(p1)
    return lambda x, y: z0 + (z1 - z0) * float(np.clip((np.array([x, y]) - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1))


Z_RAMPA = ztaipal((-18, 8.5), 1011.05, (-16.65, -0.3), 1011.62)


# passadiço: as tábuas acabam antes das rodas e quatro degraus de madeira sobem à soleira de lajes (foto 27)
Z_SOL = 1011.20
SOLEIRA = shapely.Polygon([(-15.45, 12.15), (-14.05, 12.62), (-13.15, 11.75), (-13.95, 10.75), (-15.2, 11.05)])
N_DEG, PISO_DEG, L_DEG = 4, 0.32, 0.75


def _eixo():
    a, b = np.array(PL.PASSADICO[0]), np.array(PL.PASSADICO[-1])
    L, d = float(np.hypot(*(b - a))), unit(b - a)
    n = np.array([d[1], -d[0]])
    Lt = L - L_DEG
    k = int(Lt / 0.15)                                      # tábuas de 14 cm com 1 cm de fresta
    s = np.linspace(0, Lt, k + 1)
    no = np.linspace(0, Lt, int(Lt / 0.9) + 1)              # apoios: sem ondas, por cima do terreno
    zn = np.array([max(cota(*(a + d * v + n * w)) for w in (-0.7, 0, 0.7)) for v in no])
    zn[-1] = min(zn[-1], zn[-2] + 0.06)
    return a, d, n, L, Lt, k, s, np.interp(s, no, zn)


def pisos():
    """Plantas pisadas ou com alvenaria e a cota de cima de cada uma: o terreno fica sempre por baixo delas."""
    a, d, n, L, Lt, k, s, zs = _eixo()
    w = PL.PASSADICO_LARG / 2
    eixo = lambda x, y: (np.asarray(x) - a[0]) * d[0] + (np.asarray(y) - a[1]) * d[1]  # noqa: E731
    q = lambda s0, s1: shapely.Polygon([a + d * s0 - n * w, a + d * s1 - n * w, a + d * s1 + n * w, a + d * s0 + n * w])  # noqa: E731
    F = np.vectorize
    out = [(q(0, Lt), lambda x, y: np.interp(eixo(x, y), s, zs) + 0.10),
           (q(Lt, Lt + N_DEG * PISO_DEG), lambda x, y: np.interp(eixo(x, y), [Lt, Lt + N_DEG * PISO_DEG], [zs[-1] + 0.1, Z_SOL - 0.18])),
           (SOLEIRA, lambda x, y: np.full(np.shape(x), Z_SOL)), (shapely.Polygon(PL.RAMPA), F(Z_RAMPA))]
    for R, zt in ((PL.RODA_O, ZT_O), (PL.RODA_E, ZT_E)):
        z = Z_MIOLO["O" if R is PL.RODA_O else "E"]
        out.append((shapely.Polygon(R["miolo"]).buffer(0.1), lambda x, y, z=z: np.full(np.shape(x), z)))
        out.append((shapely.Polygon(R["fora"]).buffer(-0.25), F(lambda x, y, zt=zt: zt(x, y) - 0.1)))
    return out


def roda(k, R, zt, r):
    """Anel de pedra seca: corpo contínuo e coroamento de pedras deitadas, encostadas umas às outras."""
    m = Malha([])
    fora, miolo = shapely.Polygon(R["fora"]).buffer(0.3).buffer(-0.3), shapely.Polygon(R["miolo"]).buffer(0).buffer(-0.12).buffer(0.12)
    anel = fora.difference(miolo).difference(shapely.Polygon(PL.RAMPA).buffer(0.02))
    prisma_z(m, shapely.segmentize(anel, 0.8), lambda x, y: min(cota(x, y), Z_MIOLO[k]) - 0.7, lambda x, y: zt(x, y) - 0.10, "rodas_pedra")
    c = np.array(miolo.centroid.coords[0])
    faixas, resto = [], anel
    for b in (0.42, 0.84, 1.26, 1.7, 2.3):                      # fiadas de pedras para dentro, a partir da face de fora
        g = fora.buffer(-b)
        faixas.append(resto.difference(g))
        resto = resto.intersection(g)
    faixas.append(resto)
    for j, fx in enumerate(faixas):
        raio = max(math.sqrt(fora.area / math.pi) - 0.42 * j, 0.8)
        ang = r.uniform(0, 1)
        fim = ang + 2 * math.pi
        while ang < fim - 1e-6:
            da = r.uniform(0.30, 0.72) / raio
            if fim - ang - da < 0.2 / raio:
                da = fim - ang
            sec = shapely.Polygon([c, *[c + 14 * np.array([math.cos(x), math.sin(x)]) for x in np.linspace(ang, ang + da, 3)]])
            for q in shapely.get_parts(fx.intersection(sec)):
                if q.geom_type != "Polygon" or q.area < 0.004:
                    continue
                p = np.array(q.simplify(0.015).exterior.coords)[:-1]
                z = zt(*q.centroid.coords[0]) + r.uniform(-0.035, 0.035)
                pedra_topo(m, p, [z - 0.16] * len(p), z, "rodas_pedra", "rodas_topo", r, bisel=0.028 if q.area > 0.04 else 0.012, tomb=0.025)
            ang += da
    m.objeto("roda_" + {"O": "poente", "E": "nascente"}[k], "ruinas", GRUPOS["Muralhas"], linha=[shapely.LineString(fora.exterior.coords), shapely.LineString(miolo.exterior.coords)])
    pav = Malha([])                                    # à parte, para as lajes ficarem direitas e não seguirem a curva do anel
    prisma_z(pav, miolo.buffer(0.05).intersection(fora), lambda x, y: Z_MIOLO[k] - 0.5, lambda x, y: Z_MIOLO[k], "rodas_pavimento")
    pav.objeto("roda_pavimento_" + {"O": "poente", "E": "nascente"}[k], "ruinas", GRUPOS["Muralhas"])


def penedo(m, x, y, comp, larg, alt, r):
    """Penedo de granito baixo e arredondado, meio enterrado: meia elipse de malha torta."""
    ang, na, nb = r.uniform(0, math.pi), 11, 4
    z0 = cota(x, y) - 0.25
    alt = alt + 0.25
    P = []
    for j in range(nb + 1):
        e = j / nb * math.pi / 2
        P.append([])
        for i in range(na):
            t = 2 * math.pi * i / na
            f = 1 + r.normal(0, 0.07)
            u, v = comp / 2 * math.cos(t) * math.cos(e) ** 0.6 * f, larg / 2 * math.sin(t) * math.cos(e) ** 0.6 * f
            P[-1].append((x + math.cos(ang) * u - math.sin(ang) * v, y + math.sin(ang) * u + math.cos(ang) * v, z0 + alt * math.sin(e) ** 0.8 * (1 + r.normal(0, 0.04))))
    f0 = len(m.f)
    for j in range(nb):
        for i in range(na):
            q = [P[j][i], P[j][(i + 1) % na], P[j + 1][(i + 1) % na], P[j + 1][i]]
            if j == nb - 1:
                q = [q[0], q[1], P[nb][0]]
            else:
                m.face([q[0], q[2], q[3]], "penedo")
                q = q[:3]
            m.face(q, "penedo")
    m.tom(f0, float(np.exp(r.normal(0, 0.12))) + 1e-4)


def construir():
    r = np.random.default_rng(3)
    for k, R, zt in (("O", PL.RODA_O, ZT_O), ("E", PL.RODA_E, ZT_E)):
        roda(k, R, zt, r)
    m, ls = Malha([]), []
    # murete da roda nascente à menagem: mais largo e irregular do que os outros (foto 21)
    ls += muro_seco(m, PL.MURETE_E, lambda s: 1.05 + 0.22 * math.sin(1.7 * s), lambda x, y: cota(x, y) - 0.5, lambda x, y: cota(x, y) + 0.40, "murete_pedra", "murete_topo", r,
                    passo=(0.32, 0.68), filas=3, dente=0.10, torto=0.045)
    for pts, w in PL.MURETES_LIGA:
        ls += muro_seco(m, pts, w, lambda x, y: cota(x, y) - 0.5, lambda x, y: max(cota(x, y), 1011.0) + 0.42, "murete_pedra", "murete_topo", r, passo=(0.3, 0.55), filas=2, dente=0.05)
    ls += muro_seco(m, PL.MURO_CAIDO, 0.6, lambda x, y: cota(x, y) - 0.4, lambda x, y: cota(x, y) + 0.22, "murete_pedra", "murete_topo", r, passo=(0.35, 0.7), filas=2, dente=0.09)
    # soleira de lajes no cimo dos degraus, entre as duas rodas
    prisma_z(m, SOLEIRA, lambda x, y: cota(x, y) - 0.6, lambda x, y: Z_SOL, "murete_pedra", "rodas_soleira")
    for p in PL.PENEDOS:
        penedo(m, *p, r)
    m.objeto("muretes_norte", "ruinas", GRUPOS["Muralhas"], linha=ls)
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
    a, d, n, L, Lt, k, _, zs = _eixo()
    r = np.random.default_rng(12)
    w = PL.PASSADICO_LARG / 2
    for i in range(k):
        p0, p1 = a + d * (Lt * i / k + 0.006), a + d * (Lt * (i + 1) / k - 0.006)
        f0, sai, z0 = len(t.f), r.normal(0, 0.012), zs[i] + 0.12
        t.prisma([p0 - n * w, p1 - n * w, p1 + n * w, p0 + n * w], [zs[i] + 0.05, zs[i + 1] + 0.05, zs[i + 1] + 0.05, zs[i] + 0.05],
                 [zs[i] + 0.12, zs[i + 1] + 0.12, zs[i + 1] + 0.12, zs[i] + 0.12], "passadico_tabuas", topo=False)
        t.poli([(*(p0 - n * (w + sai)), z0), (*(p1 - n * (w + sai)), zs[i + 1] + 0.12), (*(p1 + n * w), zs[i + 1] + 0.12), (*(p0 + n * w), z0)], (0, 0, 1), "passadico_tabuas",
               uvf=lambda v, p0=p0, i=i: (float((v[:2] - p0) @ n) + 1.37 * i, float((v[:2] - p0) @ d) + 0.31 * i))
        t.tom(f0, float(np.exp(r.normal(0, 0.10))))
    for s in (-1, 1):   # longarinas
        for i in range(0, k, 6):
            j = min(i + 6, k)
            p0, p1 = a + d * Lt * i / k + n * s * (w - 0.06), a + d * Lt * j / k + n * s * (w - 0.06)
            t.prisma([p0 - n * 0.05, p1 - n * 0.05, p1 + n * 0.05, p0 + n * 0.05], [zs[i] - 0.3, zs[j] - 0.3, zs[j] - 0.3, zs[i] - 0.3],
                     [zs[i] + 0.05, zs[j] + 0.05, zs[j] + 0.05, zs[i] + 0.05], "passadico_tabuas")
    z0 = zs[-1] + 0.12
    for i in range(N_DEG):                                  # degraus de madeira até à soleira
        q = [a + d * (Lt + PISO_DEG * (i + e)) + n * w * v for e, v in ((0, -1), (1, -1), (1, 1), (0, 1))]
        z = z0 + (Z_SOL - z0) * (i + 1) / (N_DEG + 0.0) - 0.005
        f0 = len(t.f)
        t.prisma(q, z0 - 0.5, z, "passadico_tabuas", topo=False)
        t.poli([(*v, z) for v in q], (0, 0, 1), "passadico_tabuas", uvf=lambda v, i=i: (float((v[:2] - a) @ n) + 0.7 * i, float((v[:2] - a) @ d)))
        t.tom(f0, 0.86 + 0.05 * i)
    # balizadores baixos e escuros na relva, só do lado nascente (foto 04)
    lado = 1.0 if n[0] > 0 else -1.0
    for s in np.arange(1.5, L - 1.5, 4.2):
        p = a + d * s + n * lado * (w + 1.0)
        z = cota(*p)
        t.prisma([p + d * x * 0.045 + n * y * 0.045 for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))], z - 0.2, z + 0.42, "balizador")
    t.objeto("passadico", "passadico", GRUPOS["Muralhas"])
    MEDIDAS["passadico"] = {"comprimento": round(L, 1), "largura": PL.PASSADICO_LARG}
