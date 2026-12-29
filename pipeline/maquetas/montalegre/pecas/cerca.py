"""Cerca: pano nascente de topo tosco, adarves a sul e a poente com guarda de ferro, porta pequena, poterna e a ruína poente
em degraus com a escada de pedra. Cotas pelo perfil da nuvem; sem porta entre as torres sudoeste e sul (não existe)."""
from pecas.torre_comum import *  # noqa: F401,F403
from pecas.torres import porta_pequena

LINHA = [shapely.LineString([p(a) for a in np.arange(20.0, 275.1, 1.0)]) for p in (PL.fora, PL.dentro)]     # a textura corre ao longo de cada face
AZ_TOSCO = 150.0       # até aqui o topo é tosco (nuvem e fotografias 11 e 19); depois é adarve pisado
AZ_POT = 136.4
POT = {}


def zpe(x, y):
    return cota(x, y) - 0.8


def ztopo(x, y):
    return PF.ztopo(x, y)


def _poterna():
    """Passagem em arco no pano nascente, junto à torre sueste (V10 por dentro, foto 02 por fora)."""
    p, q = np.array(PL.dentro(AZ_POT)), np.array(PL.fora(AZ_POT))
    n = unit(p - q)
    f = Plano(p + n * 0.03, np.array([-n[1], n[0]]), n)
    prof = float(np.hypot(*(q - p))) + 0.07
    z = min(cota(*f.xy(0, 0.8)), cota(*f.xy(0, -prof - 0.8))) + 0.04
    return f, prof, z


def _bloco_porta(m, f, meia, prof, c, za):
    """Troço de muro de faces planas atravessado por um vão (contorno c), a encher o recorte da cerca."""
    zt = lambda s, d: ztopo(*f.xy(s, d)) - 0.3  # noqa: E731
    z0 = za - 1.0
    fr = Plano(f.xy(0, -prof), -f.t, -f.n)
    m.painel(f, [(-meia, z0), (meia, z0), (meia, zt(meia, 0)), (-meia, zt(-meia, 0))], [c], "cerca_pedra")
    m.painel(fr, [(-meia, z0), (meia, z0), (meia, zt(-meia, -prof)), (-meia, zt(meia, -prof))], [[(-s, z) for s, z in c]], "cerca_pedra")
    m.bordo(f, c, -prof, 0, "cerca_intradorso", dentro=True)
    m.poli([(*f.xy(s, d), zt(s, d)) for s, d in ((-meia, 0), (meia, 0), (meia, -prof), (-meia, -prof))], (0, 0, 1), "cerca_pedra")
    for s in (-meia, meia):
        m.poli([f.p(s, 0, z0), f.p(s, -prof, z0), f.p(s, -prof, zt(s, -prof)), f.p(s, 0, zt(s, 0))], (*(f.t * s), 0), "cerca_pedra")
    return fr


def pano():
    m = Malha([])
    tor = shapely.union_all([p.buffer(-0.05) for p in PL.TORRES.values()])
    f, prof, zp = _poterna()
    w, h = 1.55, 2.75
    corte = shapely.Polygon([f.xy(-1.5, 1.2), f.xy(1.5, 1.2), f.xy(1.5, -prof - 1.2), f.xy(-1.5, -prof - 1.2)])
    # porta pequena: o pano passa à frente da torre; vão aberto até à torre, onde o vão continua
    fs, sp, zs = porta_pequena()
    linha = PL.CERCA.exterior
    d = max(float(shapely.LineString([fs.xy(sp, 0.02), fs.xy(sp, 3)]).intersection(PL.CERCA).length), 0.3)
    fq = Plano(fs.xy(sp, d + 0.03), fs.t, fs.n)
    corte2 = shapely.Polygon([fs.xy(sp - 1.1, -0.4), fs.xy(sp + 1.1, -0.4), fs.xy(sp + 1.1, 2), fs.xy(sp - 1.1, 2)])
    pedra = PL.CERCA.buffer(0).difference(tor).difference(corte).difference(corte2)
    tosco = pedra.intersection(PL.setor(27.0, AZ_TOSCO).buffer(0.01))
    liso = pedra.difference(PL.setor(27.0, AZ_TOSCO).buffer(0.01))
    # adarve pisado: o topo do muro com beiras de pedra
    prisma_z(m, shapely.segmentize(liso, 1.5), zpe, ztopo, "cerca_pedra", "cerca_adarve")
    prisma_z(m, shapely.segmentize(tosco, 1.0), zpe, lambda x, y: ztopo(x, y) - 0.15, "cerca_pedra", "cerca_topo_vazio")
    c = quebrado(0.0, w, zp, zp + h - 0.95, zp + h)
    fr = _bloco_porta(m, f, 1.5, prof, c, zp)
    for g in (f, fr):
        aduelas_q(m, g, 0.0, w, zp + h - 0.95, zp + h, 0.5, 0.03, "cerca_aduelas", n=9)
    POT.update(f=f, prof=prof, z=zp, w=w)
    c = quebrado(0.0, 0.95, zs, zs + 1.9 - 0.68, zs + 1.9)
    za = ztopo(*fq.xy(0, -d / 2))
    m.painel(fq, [(-1.1, zs - 1), (1.1, zs - 1), (1.1, za), (-1.1, za)], [c], "cerca_pedra")
    m.bordo(fq, c, -d - 0.03, 0, "cerca_intradorso", dentro=True)
    m.poli([fq.p(-1.1, 0, za), fq.p(1.1, 0, za), fq.p(1.1, -d - 0.03, za), fq.p(-1.1, -d - 0.03, za)], (0, 0, 1), "cerca_adarve")
    for s in (-1.1, 1.1):
        m.poli([fq.p(s, 0, zs - 1), fq.p(s, -d, zs - 1), fq.p(s, -d, za), fq.p(s, 0, za)], (*(fq.t * s), 0), "cerca_pedra")
    aduelas_q(m, fq, 0.0, 0.95, zs + 1.9 - 0.68, zs + 1.9, 0.3, 0.03, "cerca_aduelas", n=7)
    m.caixa_face(fq, -0.75, 0.75, 0.0, 0.6, zs - 0.6, zs, "cerca_aduelas")   # degrau
    m.objeto("cerca", "cerca", GRUPOS["Muralhas"], linha=LINHA, planos=[(("cerca_pedra",), (0, 0, 0), (0, 0, 1), 1.1, 1008.5, 1024)], chao=True)
    topo_tosco(PL.CERCA.buffer(0).difference(tor).difference(corte2).intersection(PL.setor(27.0, AZ_TOSCO).buffer(0.01)))


AZ_MONTE = 114.0       # daqui para a torre sueste já não há fiadas: é um amontoado (foto 19)


def topo_tosco(zona):
    """Coroamento da cerca nascente (foto 19): de quando em quando uma fiada de pedras atravessada, saliente, e entre elas os
    vazios com pedra miúda mais baixa; faltam pedras e os cantos estão partidos. Perto da torre sueste é um amontoado."""
    t, r = Malha([]), np.random.default_rng(7)
    cola = zona.buffer(0.06)
    M = "cerca_topo_tosco"

    def pedra_(q, a, c, l, z, baixo=0.7, irr=0.075):
        if cola.contains(shapely.Point(q)):
            bloco(t, q, a, c, l, z - baixo, z, M, r=r, irr=irr, topo=r.uniform(0.86, 0.97))
    az = 27.3
    while az < AZ_TOSCO:
        monte = az > AZ_MONTE
        dente, folga = r.uniform(0.30, 0.52), r.uniform(0.38, 0.80)
        am = az + math.degrees(dente / 2 / 17.0)
        p0, p1 = np.array(PL.dentro(am, 0.04)), np.array(PL.fora(am, -0.04))
        d = unit(p1 - p0)
        n = np.array([-d[1], d[0]])
        L, a = float(np.hypot(*(p1 - p0))), math.atan2(d[1], d[0])
        if not monte:
            s, alto = 0.0, r.uniform(0.0, 0.07)
            skew = r.normal(0, 0.06)
            while s < L - 0.12:
                c = min(r.choice([r.uniform(0.28, 0.5), r.uniform(0.5, 0.95)]), L - s)
                if L - s - c < 0.22:
                    c = L - s
                q = p0 + d * (s + c / 2) + n * (skew * (s / L - 0.5) + r.normal(0, 0.035))
                if r.random() > 0.10:
                    pedra_(q, a + r.normal(0, 0.05), c * r.uniform(0.93, 1.03), dente * r.uniform(0.75, 1.15), ztopo(*q) + alto + r.normal(0, 0.022), irr=0.05)
                s += c
        # entre fiadas, e no amontoado, pedra miúda desarrumada
        larg = folga if not monte else dente + folga
        s, passo = 0.1, (0.24 if not monte else 0.34)
        while s < L:
            for k in range(max(1, int(larg / passo))):
                u = (dente if not monte else 0) + larg * (k + r.uniform(0.2, 0.8)) / max(1, int(larg / passo))
                q = p0 + d * (s + r.uniform(-0.08, 0.08)) + n * u
                if r.random() > (0.42 if not monte else 0.12):
                    tam = r.uniform(0.16, 0.34) if not monte else r.choice([r.uniform(0.26, 0.42), r.uniform(0.42, 0.75)])
                    dz = r.uniform(-0.13, -0.05) if not monte else r.uniform(-0.12, 0.03)
                    ang = a + r.normal(0, 0.30) + (math.pi / 2 if r.random() < 0.3 else 0) if monte else r.uniform(0, math.pi)
                    pedra_(q, ang, tam * r.uniform(0.9, 1.6), tam, ztopo(*q) + dz, baixo=0.45, irr=0.07)
            s += passo * r.uniform(0.9, 1.35)
        az += math.degrees((dente + folga) / 17.0)
    t.objeto("cerca_topo", "cerca", GRUPOS["Muralhas"])


def guardas():
    """Guardas de ferro: pelo lado de fora entre a sueste e a sul e entre a sul e a sudoeste (fotos 01, 10, 19 e 22), e do
    lado do pátio do adarve sul à escada (fotos 19 e 20)."""
    g = Malha([])
    tor = shapely.union_all([p.buffer(0.12) for p in PL.TORRES.values()])
    for a0, a1, lado in ((176.0, 200.0, "fora"), (217.0, 252.0, "fora"), (184.0, 262.0, "dentro")):
        pts = []
        for a in np.arange(a0, a1 + 1e-6, 2.0):
            p = PL.fora(a, -0.15) if lado == "fora" else PL.dentro(a, 0.15)
            if not tor.contains(shapely.Point(p)):
                pts.append((*p, ztopo(*p)))
        guarda_ferro(g, pts, "ferro")
    g.objeto("guardas", "cerca", GRUPOS["Muralhas"], uv=None)


# ---- ruína poente
_A, _B = shapely.LineString(PL.RUINA_FORA), shapely.LineString(PL.RUINA_DENTRO)
T_ESC0, T_ESC1, T_PAT, T_DESC = 0.05, 0.49, 0.57, 0.82   # escada, patamar e degraus que descem para o corredor
Z_ESC0, Z_PATAMAR = 1019.45, 1014.72
DEGRAUS = []           # (planta, cota) dos blocos de fora: a chapa do corredor assenta neles


def z_degrau(p):
    """Cota do degrau da ruína por baixo do ponto p (o mais alto a 12 cm), ou None."""
    q = shapely.Point(p).buffer(0.12)
    z = [c for g, c in DEGRAUS if g.intersects(q)]
    return max(z) if z else None


def pt(t, w):
    a, b = _A.interpolate(t, normalized=True), _B.interpolate(t, normalized=True)
    return np.array([a.x * (1 - w) + b.x * w, a.y * (1 - w) + b.y * w])


def _faixa(t0, t1, w0, w1, n=3):
    return shapely.Polygon([pt(t, w0) for t in np.linspace(t0, t1, n)] + [pt(t, w1) for t in np.linspace(t1, t0, n)])


def ruina():
    m = Malha([])
    so = PL.TORRES["so"].buffer(-0.05)
    cor = shapely.union_all([PL.TORRES["so"].buffer(-0.05), PL.CERCA.buffer(-0.02)])
    r = np.random.default_rng(11)
    # perfis da nuvem (t, cota): degraus de cantaria de fora, em duas filas, e a guarda baixa de pedra da escada
    FORA = ([0, .07, .14, .21, .29, .36, .43, .5, .64, .72, .82, .93, 1], [1018.2, 1017.9, 1017.4, 1016.5, 1015.4, 1014.9, 1014.5, 1014.2, 1013.6, 1013.0, 1012.2, 1011.4, 1010.9])
    MEIO = ([0, .07, .14, .21, .29, .36, .43, .5, .58, .7], [1019.7, 1019.3, 1018.7, 1017.9, 1016.9, 1016.2, 1015.7, 1015.3, 1015.0, 1014.0])
    GUARDA = ([0, .05, .40, .61], [1020.35, 1020.3, 1016.75, 1016.15])   # acaba à altura da cobertura do corredor (foto 18)
    fiada = 0.42
    for (ts, zs), w0, w1, tmax in ((FORA, 0.0, 0.15, 1.0), (MEIO, 0.13, 0.27, 0.62)):
        t = 0.0
        while t < tmax - 0.01:
            z = np.interp(t, ts, zs)
            # avança até a cota descer uma fiada: cada bloco de topo horizontal
            u = t + 0.02
            while u < tmax and np.interp(u, ts, zs) > z - fiada:
                u += 0.01
            u = min(u, tmax, t + 0.1)
            g = _faixa(t, u, w0, w1).buffer(0).difference(so)
            zd = 1009 + round((z - fiada * 0.4 - 1009) / fiada) * fiada + r.uniform(-0.03, 0.03)
            prisma_z(m, g, zpe, zd, "ruina_pedra", "ruina_degraus")
            DEGRAUS.append((g, zd))
            t = u
    # guarda baixa de pedra do lado de fora da escada, em rampa, com blocos de capa
    for i, (a, b) in enumerate(zip(np.linspace(0.0, 0.61, 14)[:-1], np.linspace(0.0, 0.61, 14)[1:])):
        g = _faixa(a, b - 0.002, 0.255, 0.37).buffer(0).difference(so)
        pa, pb = pt(a, 0.3), pt(b, 0.3)
        L = float(np.hypot(*(pb - pa)))
        za, zb = np.interp(a, *GUARDA), np.interp(b, *GUARDA)
        fz = lambda x, y, pa=pa, pb=pb, L=L, za=za, zb=zb: za + (zb - za) * float(np.clip(((x - pa[0]) * (pb[0] - pa[0]) + (y - pa[1]) * (pb[1] - pa[1])) / L ** 2, 0, 1))  # noqa: E731
        prisma_z(m, g, zpe, fz, "ruina_guarda_pedra")
    # escada de pedra e patamar; por baixo, o maciço até à face do pátio
    ti = np.linspace(T_ESC0, T_ESC1, 27)
    n = len(ti) - 1
    def lanco(t0, t1, w0, w1, z):
        g = _faixa(t0, t1, w0, w1, 2).buffer(0).difference(cor)
        prisma_z(m, g, zpe, z, "ruina_pedra", "ruina_escada")
    lanco(0.0, T_ESC0, 0.36, 1.0, Z_ESC0)
    for i in range(n):
        lanco(ti[i], ti[i + 1], 0.36, 1.0, Z_ESC0 + (Z_PATAMAR - Z_ESC0) * (i + 1) / n)
    lanco(T_ESC1, T_PAT, 0.14, 1.0, Z_PATAMAR)
    ti = np.linspace(T_PAT, T_DESC, 15)
    zf = Z_CHAO_S
    for i in range(14):
        lanco(ti[i], ti[i + 1], 0.14, 1.0, Z_PATAMAR + (zf - Z_PATAMAR) * (i + 1) / 14)
    lanco(T_DESC, 1.0, 0.14, 1.0, zf)
    m.objeto("ruina_poente", "cerca", GRUPOS["Muralhas"], linha=[[(-23.0, -30.0), *PL.RUINA_FORA, (-18.6, -7.8)], [(-18.4, -28.4), *PL.RUINA_DENTRO, (-17.0, -9.4)]], chao=True,
             planos=[(("ruina_pedra",), (0, 0, 0), (0, 0, 1), 1.1, 1008.5, 1021), (("ruina_degraus",), (0, 0, 0), (1, 0, 0), 0.22, -24, -18), (("ruina_degraus",), (0, 0, 0), (0, 1, 0), 0.22, -27, -11)])
    g = Malha([])
    pts = [(*pt(t, 0.93), Z_ESC0 + (Z_PATAMAR - Z_ESC0) * float(np.clip((t - T_ESC0) / (T_ESC1 - T_ESC0), 0, 1))) for t in np.linspace(0.06, 0.56, 9)]
    pts = [p for p in pts if not PL.TORRES["so"].buffer(0.1).contains(shapely.Point(p[:2]))]
    guarda_ferro(g, pts, "ferro")
    g.objeto("guarda_escada", "cerca", GRUPOS["Muralhas"], uv=None)


Z_CHAO_S = 1012.25     # piso do corredor de aço ao fundo dos degraus


def construir():
    pano()
    guardas()
    ruina()
    f, prof, z = POT["f"], POT["prof"], POT["z"]
    MEDIDAS["cerca"] = {"portas": {"poterna": [*[round(float(v), 2) for v in f.xy(0, -prof)], round(z, 2)],
                                   "poterna_dentro": [*[round(float(v), 2) for v in f.o], round(z, 2)]}}
