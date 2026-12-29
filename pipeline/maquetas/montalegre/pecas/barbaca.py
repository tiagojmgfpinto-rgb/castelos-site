"""Barbacã: muro de suporte novo, poligonal, com talude ligeiro e capeamento liso de lajes claras até à ponta em V (nuvem e
ortofoto de 2025), o remate em ruína do braço poente e o muro tosco de baixo."""
from pecas.base import *  # noqa: F401,F403

# cota do capeamento por vértice de PL.BARBACA (nuvem, percentil 80 a 0,2 e 0,65 m da aresta)
ZT = [1012.55, 1013.0, 1013.38, 1013.85, 1014.2, 1014.53, 1014.63, 1014.75, 1014.79, 1014.65, 1014.19, 1013.68, 1013.08, 1012.92, 1012.61, 1012.26, 1011.85,
      1011.43, 1011.05, 1010.72, 1010.55, 1010.46, 1010.36, 1010.31, 1010.32, 1010.32, 1010.37, 1010.48, 1010.48, 1010.40, 1010.33, 1010.37, 1010.44, 1010.46, 1010.40]
LARG, SAL, CAPA = 1.05, 0.05, 0.2


def construir():
    p = np.array(PL.BARBACA)
    s = comprimentos(p)
    # mais vértices ao longo, para o pé seguir o terreno
    ts = np.unique(np.concatenate([s, np.arange(0, s[-1], 2.0)]))
    zt = np.interp(ts, s, ZT)
    def linha(d):
        q = desviar(PL.BARBACA, d)
        return np.stack([np.interp(ts, s, q[:, 0]), np.interp(ts, s, q[:, 1])], 1)
    topo, dentro = linha(0.0), linha(LARG)
    pe = linha(-0.5)
    cf, cd = linha(-SAL), linha(LARG + SAL)
    longe = linha(-1.4)
    m = Malha([])
    zp = np.array([min(cota(*a), cota(*b)) - 0.6 for a, b in zip(pe, longe)])
    zd = np.array([cota(*q) - 1.0 for q in linha(LARG + 0.6)])
    zf = zt - CAPA
    for i in range(len(ts) - 1):
        j = i + 1
        m.face([(*pe[i], zp[i]), (*pe[j], zp[j]), (*topo[j], zf[j]), (*topo[i], zf[i])][::-1], "barbaca_pedra")
        m.face([(*dentro[i], zd[i]), (*dentro[j], zd[j]), (*dentro[j], zf[j]), (*dentro[i], zf[i])], "barbaca_pedra")
        # capeamento: laje contínua e lisa, 5 cm saliente
        A = [(*cf[i], zt[i]), (*cf[j], zt[j]), (*cd[j], zt[j]), (*cd[i], zt[i])]
        m.poli(A, (0, 0, 1), "barbaca_capeamento")
        m.poli([(x, y, z - CAPA) for x, y, z in A], (0, 0, -1), "barbaca_capeamento")
        for a, b, r in ((cf, cd, 1), (cd, cf, 1)):
            m.poli([(*a[i], zf[i]), (*a[j], zf[j]), (*a[j], zt[j]), (*a[i], zt[i])], (*(a[i] - b[i]), 0), "barbaca_capeamento")
    for i, k in ((0, 1), (-1, -2)):   # topos
        n = (*(topo[i] - topo[k]), 0)
        m.poli([(*pe[i], zp[i]), (*dentro[i], min(zd[i], zf[i])), (*dentro[i], zf[i]), (*topo[i], zf[i])], n, "barbaca_pedra")
        m.poli([(*cf[i], zf[i]), (*cd[i], zf[i]), (*cd[i], zt[i]), (*cf[i], zt[i])], n, "barbaca_capeamento")
    m.objeto("barbaca", "barbaca", GRUPOS["Muralhas"], linha=PL.BARBACA, planos=[(("barbaca_pedra",), (0, 0, 0), (0, 0, 1), 1.0, 1003.5, 1015)], chao=True)
    r = np.random.default_rng(5)
    q = Malha([])
    g = shapely.LineString(PL.BARBACA_RUINA).buffer(0.4, cap_style="flat")
    t = shapely.LineString(PL.BARBACA_RUINA)
    empedrado(q, g, lambda x, y: cota(x, y) - 0.5, lambda x, y: cota(x, y) + 1.0 - 0.5 * t.project(shapely.Point(x, y), normalized=True), 0.42, "barbaca_ruina", jz=0.1, r=r)
    q.objeto("barbaca_ruina", "barbaca", GRUPOS["Muralhas"])
    # muro tosco de baixo: segura a encosta, do lado de cima quase à face da relva
    b = Malha([])
    for linha_, mu in zip((PL.MURO_BAIXO_E, PL.MURO_BAIXO_SE), PL.MURO_BAIXO):
        cima = shapely.LineString(desviar(linha_, 1.2))
        ls = shapely.LineString(linha_)
        def zt_(x, y, ls=ls, cima=cima):
            c = cima.interpolate(ls.project(shapely.Point(x, y), normalized=True), normalized=True)
            return max(cota(c.x, c.y), cota(x, y)) + 0.06
        mu = mu.intersection(PL.DISCO.buffer(-0.5))
        a = math.atan2(linha_[-1][1] - linha_[0][1], linha_[-1][0] - linha_[0][0])
        empedrado(b, mu, lambda x, y: cota(x, y) - 1.6, zt_, 0.6, "muro_baixo", jz=0.09, r=r, junta=0.01, ang=a)
    b.objeto("muro_baixo", "barbaca", GRUPOS["Muralhas"])
