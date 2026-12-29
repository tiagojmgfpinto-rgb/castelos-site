"""Cerca: pano nascente de topo tosco, adarves a sul e a poente com guarda de ferro, porta pequena, poterna e a ruína poente
em degraus com a escada de pedra. Cotas pelo perfil da nuvem; sem porta entre as torres sudoeste e sul (não existe)."""
from pecas.torre_comum import *  # noqa: F401,F403
from pecas.torres import porta_pequena

LINHA = [shapely.LineString([p(a) for a in np.arange(20.0, 275.1, 1.0)]) for p in (PL.fora, PL.dentro)]     # a textura corre ao longo de cada face
AZ_TOSCO = 150.0       # até aqui o topo é tosco (nuvem e fotografias 11 e 19); depois é adarve pisado
AZ_POT = 136.4
AZ_DIREITO = 96.0      # da menagem até aqui a aresta de cima é direita (nuvem: 1016,45 a 1016,65; fotos s04, s11 e 05)
POT = {}


def zpe(x, y):
    return cota(x, y) - 0.8


def ztopo(x, y):
    """Topo da cerca: o perfil da nuvem; no troço direito, a reta que o ajusta (os desvios de 10 cm da nuvem são ervas e juntas)."""
    a = PL.azimute(x, y)
    if 15 < a < AZ_DIREITO + 4:
        reta = float(np.interp(a, [27.0, AZ_DIREITO], [1016.65, 1016.50]))
        return reta if a <= AZ_DIREITO else reta + (PF.ztopo(x, y) - reta) * (a - AZ_DIREITO) / 4
    return PF.ztopo(x, y)


def zvazio(x, y):
    """Fundo dos vazios entre as fiadas atravessadas do topo: no troço direito quase rente, para a aresta se ler lisa."""
    return ztopo(x, y) - (0.03 if PL.azimute(x, y) < AZ_DIREITO else 0.15)


def _poterna():
    """Passagem em arco no pano nascente, junto à torre sueste (V10 por dentro, foto 02 por fora)."""
    p, q = np.array(PL.dentro(AZ_POT)), np.array(PL.fora(AZ_POT))
    n = unit(p - q)
    f = Plano(p + n * 0.03, np.array([-n[1], n[0]]), n)
    prof = float(np.hypot(*(q - p))) + 0.07
    z = min(cota(*f.xy(0, 0.8)), cota(*f.xy(0, -prof - 0.8))) + 0.04
    return f, prof, z


W_FORA, H_FORA = 1.55, 2.75            # arco de fora
W_DENTRO, H_DENTRO, H_NASC = 2.55, 2.95, 2.20   # vão do lado do pátio: mais largo, de abóbada rebaixada (s06)
SOBE = 0.34           # o piso da passagem sobe de fora para o nível do pátio (nuvem: 1011,9 por fora, 1012,25 por dentro)
W_BATENTE, ESP_ARCO = 1.95, 0.75       # largura do vão encostado ao arco de fora e fundura do arco
MEIA_FORA, MEIA_DENTRO = 1.5, 2.0


def abatido(w, za, zi, zt, k=8):
    """Vão de arco abatido (um só segmento de círculo), com os pontos pela ordem de `quebrado`."""
    h, r0 = zt - zi, w / 2
    R = (h * h + r0 * r0) / (2 * h)
    am = math.asin(min(r0 / R, 1.0))
    return [(-r0, za), (r0, za)] + [(R * math.sin(a), zt - R + R * math.cos(a)) for a in np.linspace(am, -am, 2 * k + 1)]


def _face_patio(f):
    """Face do pano do lado do pátio, na direção em que o muro ali corre (20 graus enviesada em relação ao eixo da passagem)."""
    a, b = (np.array(PL.dentro(AZ_POT + k)) for k in (-5.5, 5.5))
    t = unit(b - a)
    t = t if t @ f.t > 0 else -t
    n = np.array([-t[1], t[0]])
    n = n if n @ f.n > 0 else -n
    return Plano(np.array(PL.dentro(AZ_POT)) + n * 0.02, t, n)


def _bloco_poterna(m, f, prof, za):
    """Troço do pano atravessado pela poterna: por fora o arco de aduelas; por dentro um vão mais largo, com as ombreiras a abrir em
    leque para o pátio e a abóbada rebaixada."""
    zt = lambda s, d: zvazio(*f.xy(s, d)) - 0.15  # noqa: E731
    z0 = za - 1.0
    zi = lambda s, d: zvazio(*fi.xy(s, d)) - 0.15  # noqa: E731
    fr, fi = Plano(f.xy(0, -prof), -f.t, -f.n), _face_patio(f)
    cf = quebrado(0.0, W_FORA, za, za + H_FORA - 0.95, za + H_FORA)
    c0, c1 = abatido(W_DENTRO, za + SOBE, za + H_NASC, za + H_DENTRO), abatido(W_BATENTE, za, za + H_NASC, za + H_DENTRO - 0.06)
    db, a, b = -prof + ESP_ARCO, MEIA_FORA, MEIA_DENTRO
    m.painel(fr, [(-a, z0), (a, z0), (a, zt(-a, -prof)), (-a, zt(a, -prof))], [cf], "cerca_pedra")
    m.bordo(f, cf, -prof, db, "cerca_intradorso", dentro=True)
    m.painel(f, c1, [cf], "cerca_intradorso", d=db)                  # batente do portão, nas costas do arco de fora
    for i in range(len(c0)):
        j = (i + 1) % len(c0)
        q = [fi.p(c0[i][0], 0, c0[i][1]), fi.p(c0[j][0], 0, c0[j][1]), f.p(c1[j][0], db, c1[j][1]), f.p(c1[i][0], db, c1[i][1])]
        m.poli(q, np.array(f.p(0, db / 2, za + 1.5)) - np.mean(q, 0), "cerca_adarve" if i == 0 else "poterna_leque")
    # face do pátio: plana à volta do vão e a encostar, de cada lado, à curva do pano
    w = W_DENTRO / 2 + 0.12
    m.painel(fi, [(-w, z0), (w, z0), (w, zi(w, 0)), (-w, zi(-w, 0))], [c0], "cerca_pedra")
    arco = shapely.LineString([PL.dentro(x) for x in np.arange(AZ_POT - 14, AZ_POT + 14, 0.5)])
    P = {}
    for s in (-b, b):
        x = shapely.LineString([fi.xy(s, -0.6), fi.xy(s, 0.6)]).intersection(arco)
        P[s] = np.array(x.coords[0])
        c, zc, e = fi.xy(math.copysign(w, s), 0), zi(math.copysign(w, s), 0), math.copysign(a, s)
        zp = zvazio(*P[s]) - 0.15
        m.poli([(*c, z0), (*P[s], z0), (*P[s], zp), (*c, zc)], (*fi.n, 0), "cerca_pedra")
        q = f.xy(e, -prof)
        m.poli([(*P[s], z0), (*q, z0), (*q, zt(e, -prof)), (*P[s], zp)], (*(f.t * s), 0), "cerca_pedra")
    planta = [P[-b], fi.xy(-w, 0), fi.xy(w, 0), P[b], f.xy(a, -prof), f.xy(-a, -prof)]
    prisma_z(m, shapely.Polygon(planta).buffer(0), 0.0, lambda x, y: zvazio(x, y) - 0.15, "cerca_topo_vazio", lados=False)
    esq, dir_ = ((P[k], f.xy(math.copysign(a, k), -prof)) for k in (-b, b))         # os dois lados do bloco, prolongados para lá das faces do pano
    corte = [v for p0, p1 in (esq, dir_[::-1]) for v in (p0 + (p0 - p1) * 0.5, p1 + (p1 - p0) * 0.5)]
    POT.update(fi=fi, corte=shapely.Polygon(corte).buffer(0),
               piso=shapely.Polygon([fi.xy(-W_DENTRO / 2, 0), fi.xy(W_DENTRO / 2, 0), f.xy(W_BATENTE / 2, db), f.xy(W_FORA / 2, -prof), f.xy(-W_FORA / 2, -prof), f.xy(-W_BATENTE / 2, db)]).buffer(0))
    return fr


def portao(f, prof, z):
    """Portão de duas folhas de madeira vermelho-escura, abertas para dentro e encostadas às ombreiras (s06, s07)."""
    m = Malha([])
    db, comp, esp = -prof + ESP_ARCO, 0.80, 0.06
    fi = POT["fi"]
    for sg in (-1, 1):
        o = f.xy(sg * (W_BATENTE / 2 - 0.05), db + 0.04)
        t = unit(fi.xy(sg * W_DENTRO / 2, 0) - f.xy(sg * W_BATENTE / 2, db))   # ao longo da ombreira, para o pátio
        n = np.array([t[1], -t[0]])
        if n @ f.t * sg > 0:                                         # a face da folha olha para o eixo da passagem
            n = -n
        g = Plano(o, t, n)
        topo = lambda u: 1.98 + 0.30 * math.sin(math.pi / 2 * min(u / comp, 1.0))  # noqa: E731
        baixo = lambda u: SOBE * (u + 0.04) / -db  # noqa: E731   # o pé acompanha o piso
        for k in range(5):                                           # tábuas ao alto
            u0, u1 = comp * k / 5 + 0.004, comp * (k + 1) / 5 - 0.004
            f0 = len(m.f)
            m.laje(g, [(u0, z + 0.05 + baixo(u0)), (u1, z + 0.05 + baixo(u1)), (u1, z + topo(u1)), (u0, z + topo(u0))], 0.0, esp - 0.012 * (k % 2), "portao_madeira", tras=True)
            m.tom(f0, 0.94 + 0.05 * (k % 3) + 1e-4)
        for h in (0.35, 1.65):                                       # ferragens
            m.laje(g, retangulo(0.0, comp - 0.05, z + h, z + h + 0.09), esp - 0.02, esp + 0.012, "ferro")
    m.objeto("poterna_portao", "cerca", GRUPOS["Muralhas"])


def pano():
    m = Malha([])
    tor = shapely.union_all([p.buffer(-0.05) for p in PL.TORRES.values()])
    f, prof, zp = _poterna()
    # porta pequena: o pano passa à frente da torre; vão aberto até à torre, onde o vão continua
    fs, sp, zs = porta_pequena()
    linha = PL.CERCA.exterior
    d = max(float(shapely.LineString([fs.xy(sp, 0.02), fs.xy(sp, 3)]).intersection(PL.CERCA).length), 0.3)
    fq = Plano(fs.xy(sp, d + 0.03), fs.t, fs.n)
    corte2 = shapely.Polygon([fs.xy(sp - 1.1, -0.4), fs.xy(sp + 1.1, -0.4), fs.xy(sp + 1.1, 2), fs.xy(sp - 1.1, 2)])
    fr = _bloco_poterna(m, f, prof, zp)
    POT.update(f=f, prof=prof, z=zp, w=W_FORA)
    pedra = PL.CERCA.buffer(0).difference(tor).difference(POT["corte"]).difference(corte2)
    tosco = pedra.intersection(PL.setor(27.0, AZ_TOSCO).buffer(0.01))
    liso = pedra.difference(PL.setor(27.0, AZ_TOSCO).buffer(0.01))
    # adarve pisado: o topo do muro com beiras de pedra
    prisma_z(m, shapely.segmentize(liso, 1.5), zpe, ztopo, "cerca_pedra", "cerca_adarve")
    prisma_z(m, shapely.segmentize(tosco, 1.0), zpe, zvazio, "cerca_pedra", "cerca_topo_vazio")
    aduelas_q(m, fr, 0.0, W_FORA, zp + H_FORA - 0.95, zp + H_FORA, 0.5, 0.03, "cerca_aduelas", n=9)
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


def fiadas_rentes(t, zona):
    """Topo do troço direito: as fiadas atravessadas da foto 19 e a pedra miúda entre elas, todas rentes à aresta (até 1 cm acima) e
    recolhidas das faces, para de lado não se lerem como merlões."""
    r = np.random.default_rng(71)
    M = "cerca_topo_tosco"
    zona = zona.buffer(-0.02)

    def pedra_(q, ang, c, l, dz):
        ca, sa = math.cos(ang), math.sin(ang)
        b = [np.array(q) + np.array([ca * u - sa * v, sa * u + ca * v]) + r.normal(0, 0.018, 2) for u, v in ((-c / 2, -l / 2), (c / 2, -l / 2), (c / 2, l / 2), (-c / 2, l / 2))]
        g = shapely.Polygon(b).buffer(0).intersection(zona)
        if g.geom_type == "Polygon" and g.area > 0.02:
            pedra_topo(t, np.array(g.simplify(0.01).exterior.coords)[:-1], [ztopo(*q) - 0.3] * (len(g.simplify(0.01).exterior.coords) - 1), ztopo(*q) + dz, M, M, r, bisel=0.018, tomb=0.008)
    az = 27.3
    while az < AZ_DIREITO - 1.2:
        dente, folga = r.uniform(0.34, 0.52), r.uniform(0.34, 0.66)
        am = az + math.degrees(dente / 2 / 17.0)
        p0, p1 = np.array(PL.dentro(am)), np.array(PL.fora(am))
        d = unit(p1 - p0)
        n, L, a = np.array([-d[1], d[0]]), float(np.hypot(*(p1 - p0))), math.atan2(d[1], d[0])
        s = 0.0
        while s < L - 0.1:
            c = min(r.uniform(0.45, 0.95), L - s)
            c = L - s if L - s - c < 0.25 else c
            pedra_(p0 + d * (s + c / 2), a + r.normal(0, 0.02), c - 0.015, dente * r.uniform(0.86, 1.06), r.uniform(-0.004, 0.010))
            s += c
        s = 0.0                                                      # entre fiadas: pedra miúda, 1 a 2 cm mais baixa
        while s < L - 0.1:
            c = min(r.uniform(0.22, 0.5), L - s)
            if r.random() < 0.72 or s < 0.05 or L - s - c < 0.05:
                pedra_(p0 + d * (s + c / 2) - n * (dente + folga) / 2, a + r.normal(0, 0.05), c - 0.03, folga * r.uniform(0.7, 0.95), r.uniform(-0.022, -0.012))
            s += c
        az += math.degrees((dente + folga) / 17.0)


def topo_tosco(zona):
    """Coroamento da cerca nascente (foto 19): de quando em quando uma fiada de pedras atravessada, saliente, e entre elas os
    vazios com pedra miúda mais baixa; faltam pedras e os cantos estão partidos. Perto da torre sueste é um amontoado."""
    t, r = Malha([]), np.random.default_rng(7)
    fiadas_rentes(t, zona)
    fora_ = Malha([])                                   # o troço direito gasta os mesmos números mas não se guarda: o amontoado fica igual
    cola = zona.buffer(0.06)
    M = "cerca_topo_tosco"

    def pedra_(q, a, c, l, z, baixo=0.7, irr=0.075):
        if cola.contains(shapely.Point(q)):
            bloco(t if PL.azimute(*q) >= AZ_DIREITO else fora_, q, a, c, l, z - baixo, z, M, r=r, irr=irr, topo=r.uniform(0.86, 0.97))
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
            s, alto = 0.0, r.uniform(0.05, 0.14)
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
                if r.random() > (0.60 if not monte else 0.12):
                    tam = r.uniform(0.16, 0.34) if not monte else r.choice([r.uniform(0.26, 0.42), r.uniform(0.42, 0.75)])
                    dz = r.uniform(-0.15, -0.08) if not monte else r.uniform(-0.12, 0.02)
                    ang = a + r.normal(0, 0.16) + (math.pi / 2 if r.random() < 0.3 else 0)
                    pedra_(q, ang, tam * r.uniform(0.9, 1.6), tam, ztopo(*q) + dz, baixo=0.45, irr=0.05)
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


def tubos():
    """Feixe de tubos claros na face nascente da menagem, a c. 2,4 m do encontro com a cerca (s11): peça à parte da torre."""
    f = Torre("menagem").faces()["+u"][0]
    s0 = float((np.array([5.73, -3.1]) - f.o) @ f.t)
    m = Malha([])
    z = cota(*f.xy(s0, 0.3))
    for k in range(5):
        s, zt = s0 + (k - 2) * 0.070, z + 3.15 + 0.05 * (k % 2)
        # os tubos passam por fora do soco (21 cm) e encostam à face por cima dele
        for (d0, z0), (d1, z1) in (((0.245, z - 0.15), (0.245, 1014.78)), ((0.245, 1014.78), (0.045, 1015.05)), ((0.045, 1015.05), (0.045, zt))):
            m.barra(f.p(s, d0, z0), f.p(s, d1, z1), 0.030, "tubo", k=8, pontas=True)
    a = f.xy(s0, 0.03)
    m.barra((*a, z + 3.1), (*a, z + 4.0), 0.018, "ferro", k=6, pontas=True)
    for h in (1.35, 2.15, 2.95):
        m.caixa_face(f, s0 - 0.15, s0 + 0.15, 0.0, 0.075, z + h, z + h + 0.03, "ferro", fundo=True)
    m.objeto("menagem_tubos", "torre", GRUPOS["Torre"], uv=None)


def construir():
    pano()
    guardas()
    ruina()
    tubos()
    portao(POT["f"], POT["prof"], POT["z"])
    f, prof, z = POT["f"], POT["prof"], POT["z"]
    MEDIDAS["cerca"] = {"portas": {"poterna": [*[round(float(v), 2) for v in f.xy(0, -prof)], round(z, 2)],
                                   "poterna_dentro": [*[round(float(v), 2) for v in f.o], round(z + SOBE, 2)], "poterna_larguras": [W_FORA, W_DENTRO]}}
