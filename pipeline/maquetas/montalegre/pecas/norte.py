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
    m, r = Malha([]), np.random.default_rng(3)
    for k, R, zt in (("O", PL.RODA_O, ZT_O), ("E", PL.RODA_E, ZT_E)):
        fora, miolo = shapely.Polygon(R["fora"]).buffer(0.3).buffer(-0.3), shapely.Polygon(R["miolo"]).buffer(0).buffer(-0.12).buffer(0.12)
        anel = fora.difference(miolo).difference(shapely.Polygon(PL.RAMPA).buffer(0.02))
        pe = lambda x, y: cota(x, y) - 0.7  # noqa: E731
        prisma_z(m, anel, pe, lambda x, y: zt(x, y) - 0.16, "rodas_pedra")
        empedrado(m, anel.buffer(0.03), lambda x, y: zt(x, y) - 0.2, zt, 0.62, "rodas_topo", jz=0.025, r=r, junta=0.012)
        prisma_z(m, miolo.buffer(0.05).intersection(fora), lambda x, y: Z_MIOLO[k] - 0.5, lambda x, y: Z_MIOLO[k], "rodas_pavimento")
    # murete da roda nascente à menagem, em blocos rasteiros
    l = shapely.LineString(PL.MURETE_E)
    empedrado(m, l.buffer(0.42, cap_style="flat"), lambda x, y: cota(x, y) - 0.5, lambda x, y: cota(x, y) + 0.34, 0.55, "murete_pedra", jz=0.09, falta=0.06, r=r)
    m.objeto("ruinas", "ruinas", GRUPOS["Muralhas"], uv=2.0)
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
    q.objeto("rampa", "passadico", GRUPOS["Muralhas"], uv=2.0)
    # passadiço de tábuas a direito, do adro às ruínas
    t = Malha([])
    a, b = np.array(PL.PASSADICO[0]), np.array(PL.PASSADICO[-1])
    L = float(np.hypot(*(b - a)))
    d, n = unit(b - a), None
    n = np.array([d[1], -d[0]])
    k = int(L / 0.2)
    zs = np.array([cota(*(a + d * L * i / k)) for i in range(k + 1)])
    zs = np.interp(np.arange(k + 1), np.arange(0, k + 1, 6), zs[::6]) if k > 12 else zs
    w = PL.PASSADICO_LARG / 2
    for i in range(k):
        p0, p1 = a + d * (L * i / k + 0.008), a + d * (L * (i + 1) / k - 0.008)
        t.prisma([p0 - n * w, p1 - n * w, p1 + n * w, p0 + n * w], [zs[i] + 0.05, zs[i + 1] + 0.05, zs[i + 1] + 0.05, zs[i] + 0.05],
                 [zs[i] + 0.12, zs[i + 1] + 0.12, zs[i + 1] + 0.12, zs[i] + 0.12], "passadico_tabuas")
    for s in (-1, 1):   # longarinas
        for i in range(0, k, 6):
            j = min(i + 6, k)
            p0, p1 = a + d * L * i / k + n * s * (w - 0.06), a + d * L * j / k + n * s * (w - 0.06)
            t.prisma([p0 - n * 0.05, p1 - n * 0.05, p1 + n * 0.05, p0 + n * 0.05], [zs[i] - 0.3, zs[j] - 0.3, zs[j] - 0.3, zs[i] - 0.3],
                     [zs[i] + 0.05, zs[j] + 0.05, zs[j] + 0.05, zs[i] + 0.05], "passadico_tabuas")
    # soleira de lajes entre as rodas, do fim das tábuas à roda poente
    t.objeto("passadico", "passadico", GRUPOS["Muralhas"], uv=1.0)
    MEDIDAS["passadico"] = {"comprimento": round(L, 1), "largura": PL.PASSADICO_LARG}
