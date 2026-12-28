"""Casas antigas do recinto: casa da guarda, ala amarela do óculo, Casa do Governador e pátio entre as duas."""
from .geo import *  # noqa: F403
from .pisos import corte_n

VERGA = .22            # recuo das janelas


def vao(o, A, B, s0, s1, z0, z1, tipo="janela", mold=.18, forma=None, contorno=None, prof=VERGA, grelha=None, vidro="vidro_escuro", caix="caixilho_verde"):
    """Enche um vão já recortado na parede: ombreiras são da parede; aqui vão a moldura saliente, o vidro recuado e o
    caixilho. Devolve o recorte a tirar da parede."""
    g = forma or ret(s0, s1, z0, z1)
    m = contorno or (g.buffer(mold, join_style="mitre") if tipo != "porta" else ret(s0 - mold, s1 + mold, z0, z1 + mold))
    if mold:
        o.chapa(A, B, m, "moldura", off=.05, esp=.05, vaos=[g])
    o.chapa(A, B, g.buffer(.02), vidro if tipo != "folha" else "porta_verde", off=-prof + .01)
    if grelha:
        nx, nz = grelha
        e = .022
        o.chapa(A, B, g, caix, off=-prof + .05, vaos=[
            g.buffer(-.06, join_style="mitre").intersection(ret(s0 + (s1 - s0) * i / nx + e / 2, s0 + (s1 - s0) * (i + 1) / nx - e / 2,
                                                               z0 + (z1 - z0) * j / nz + e / 2, z0 + (z1 - z0) * (j + 1) / nz - e / 2))
            for i in range(nx) for j in range(nz)])
    return g


def parede(o, A, B, z0, zt, mat, vaos=(), mat_jamba="moldura", prof=VERGA, soco=None):
    """Parede de A a B (exterior à direita), com os vãos recortados e soco negro em baixo."""
    L = float(np.linalg.norm(v2(B) - v2(A)))
    topo = zt if np.ndim(zt) else (zt, zt)
    g = Polygon([(0, z0), (L, z0), (L, topo[1]), (0, topo[0])])
    o.chapa(A, B, g, mat, vaos=vaos)
    if soco:
        o.chapa(A, B, ret(0, L, z0, soco), "soco", off=.03, esp=.03, vaos=[v.buffer(.17, join_style="mitre") for v in vaos])
    for v in vaos:
        pts = list(shapely.geometry.polygon.orient(v).exterior.coords)
        u = unit(v2(B) - v2(A))
        n = dir_(u)
        c = v.centroid
        for a, b in zip(pts[:-1], pts[1:]):
            e = np.array([b[1] - a[1], -(b[0] - a[0])])
            if e @ np.array([c.x - (a[0] + b[0]) / 2, c.y - (a[1] + b[1]) / 2]) < 0:
                e = -e

            def p(s, z, k):
                q = v2(A) + u * s - n * k
                return (q[0], q[1], z)
            o.face([p(*a, 0), p(*b, 0), p(*b, prof), p(*a, prof)], mat_jamba, (u[0] * e[0], u[1] * e[0], e[1]))


def telhado(o, faces, esp=.14):
    """Águas de telha com espessura; `faces` = [[(x, y, z)...]], orientadas para cima. O beirado sai das arestas livres."""
    arestas = {}
    for f in faces:
        o.face(f, "telha", (0, 0, 1))
        o.face([(x, y, z - esp) for x, y, z in f], "moldura", (0, 0, -1))
        c = np.mean(np.array(f), 0)
        for a, b in zip(f, f[1:] + f[:1]):
            ch = tuple(sorted((tuple(np.round(a, 3)), tuple(np.round(b, 3)))))
            arestas.setdefault(ch, []).append((a, b, c))
    for v in arestas.values():
        if len(v) > 1:
            continue
        a, b, c = v[0]
        m = (np.array(a) + b) / 2 - c
        d = unit(np.array(b, float) - a)
        n = m - d * (m @ d)
        o.face([a, b, (b[0], b[1], b[2] - esp), (a[0], a[1], a[2] - esp)], "telha_beirado", (n[0], n[1], 0))


D0 = .62        # a casa começa 62 cm para dentro da origem das medidas da fachada


def casa_guarda(m):
    o = m("Casa_guarda", "Casas", "casa_guarda")
    t = m("Casa_guarda_telhado", "Casas", "casa_guarda")
    A0, B = np.array([-10.25, 20.75]), np.array([2.2, 16.35])
    A = A0 + unit(B - A0) * D0
    NE, NO = corte_n(24.4, 4.62), corte_n(11.0, 4.5)      # encosta ao murete do adarve
    L = float(np.linalg.norm(B - A))
    zb = 31.72
    vaos = [vao(o, A, B, 1.80, 2.76, 27.55, 29.0, grelha=(2, 3), caix="caixilho"),
            vao(o, A, B, 8.40, 9.24, 30.0, 31.25, mold=.14, grelha=(2, 3), caix="caixilho"),
            vao(o, A, B, 8.40, 9.24, 27.68, 29.0, mold=.14, grelha=(2, 3), caix="caixilho")]
    ar = arco(5.10, 7.70, 25.9, 30.40, 20)
    o.chapa(A, B, arco(4.84, 7.96, 26.0, 30.68, 20), "moldura", off=.05, esp=.05, vaos=[ar])
    parede(o, A, B, 26.0, (zb, zb), "ocre", vaos + [ar], soco=27.2)
    zN = 33.8
    pl = plano((*NO, zN), (*NE, zN), (*A, zb))
    o.chapa(NO, A, Polygon([(0, 26), (float(np.linalg.norm(NO - A)), 26), (float(np.linalg.norm(NO - A)), zb), (0, zN)]), "ocre")
    o.chapa(B, NE, Polygon([(0, 26), (float(np.linalg.norm(NE - B)), 26), (float(np.linalg.norm(NE - B)), zN), (0, pl(*B))]), "ocre")
    # pilastra saliente com capa inclinada, encostada à direita
    u, n = unit(B - A), dir_(unit(B - A))
    q = [A + u * s + n * k for s, k in ((9.33, .75), (10.48, .75), (10.48, -.05), (9.33, -.05))]
    o.prisma(q, 26.0, plano((*q[0], 30.75), (*q[1], 30.75), (*q[2], 31.35)), "ocre")
    o.prisma([A + u * s + n * k for s, k in ((9.30, .78), (10.51, .78), (10.51, .0), (9.30, .0))], 26.0, 27.2, "soco", topo=False)
    # telhado de uma água, com 35 cm de beirado
    a, b = A - u * .25 + n * .2, B + n * .2 + u * .12
    f = [(*a, pl(*a)), (*b, pl(*b)), (*NE, zN), (*(NO - u * .2), zN)]
    telhado(t, [f], .16)


def ala_amarela(m):
    o = m("Ala_amarela", "Casas", "casa_guarda")
    c = m("Ala_amarela_cobertura", "Casas", "casa_guarda")
    A, B, NE, N1, NO = (np.array(p) for p in ((2.2, 16.35), (16.65, 11.35), (19.15, 18.6), (17.5, 22.25), (5.65, 26.2)))
    vaos = []
    for s0, s1 in ((1.5, 2.95), (4.1, 5.6), (9.8, 11.24), (12.4, 13.8)):
        for z0, z1 in ((27.55, 29.27), (29.95, 31.63)):
            vaos.append(vao(o, A, B, s0 + .22, s1 - .22, z0 + .24, z1 - .24, mold=.22, grelha=(4, 5)))
    circ = Point(7.67, 31.87).buffer(.32, quad_segs=8)
    vaos.append(vao(o, A, B, 7.35, 7.99, 31.55, 32.19, forma=circ, contorno=Point(7.67, 31.87).buffer(.6, quad_segs=10), vidro="interior"))
    vaos.append(vao(o, A, B, 6.98, 8.45, 26.1, 29.0, tipo="porta", mold=.24, grelha=(2, 4)))
    parede(o, A, B, 26.0, 35.05, "ocre", vaos, soco=27.17)
    for P, Q in ((B, NE), (NE, N1), (N1, NO), (NO, A)):
        o.chapa(P, Q, ret(0, float(np.linalg.norm(Q - P)), 26.0, 35.05), "ocre")
    P = Polygon([A, B, NE, N1, NO])
    d = P.buffer(-.38, join_style="mitre")
    c.tampa(P.difference(d), 35.05, "moldura")
    c.lados(Polygon(P.exterior, [d.exterior.coords]), 34.6, 35.05, "ocre", so=lambda q, n: P.exterior.distance(Point(q)) > .1)
    c.tampa(d.buffer(.02), 34.7, "cobertura")


def avental(s0, s1, z0, z1):
    """Moldura larga com avental recortado por baixo do peitoril (foto 17)."""
    w = .3
    a, b, c = s0 - w, s1 + w, (s0 + s1) / 2
    h = (b - a) / 2
    pts = [(a, z1 + .22), (a, z0 - .34)]
    pts += [(c - h * k, z0 - d) for k, d in ((.97, .42), (.88, .49), (.74, .5), (.62, .47), (.54, .5), (.48, .58), (.4, .68), (.28, .74), (.16, .78), (.08, .88), (0, .93))]
    pts += [(2 * c - s, z) for s, z in pts[::-1]][1:]
    return Polygon(pts).buffer(0)


# beirado da Casa do Governador medido na nuvem (O, S, E, N2, canto do pátio, N1); as paredes ficam 32 cm para dentro
BEIRADO = [(9.3, -.1), (18.65, -6.85), (33.5, 12.9), (26.45, 14.75), (20.65, 5.95), (16.6, 9.4)]
_dentro = Polygon(BEIRADO).buffer(-.32, join_style="mitre")
GOV = [min((np.array(q) for q in _dentro.exterior.coords), key=lambda q, p=p: np.hypot(*(q - p))) for p in BEIRADO]


def casa_governador(m):
    el = "casa_governador"
    o = m("Casa_governador", "Casas", el)
    t = m("Casa_governador_telhado", "Casas", el)
    O, S, E, N2, NT, N1 = GOV
    zp, zb = 25.9, 32.0
    # SO: três janelas de avental no andar
    v = [vao(o, O, S, a, b, 30.35, 31.6, contorno=avental(a, b, 30.35, 31.6), grelha=(4, 4)) for a, b in ((1.5, 2.6), (3.95, 5.0), (7.75, 8.8))]
    parede(o, O, S, zp, zb, "ocre", v, soco=27.2)
    # NO: três janelas no andar e duas portas em baixo (s a contar de N1)
    L = float(np.linalg.norm(O - N1))
    v = [vao(o, N1, O, L - b, L - a, 30.35, 31.6, contorno=avental(L - b, L - a, 30.35, 31.6), grelha=(4, 4)) for a, b in ((2.1, 3.1), (5.05, 6.05), (7.95, 8.95))]
    v += [vao(o, N1, O, L - b, L - a, 26.6, 28.9, tipo="porta", mold=.18, grelha=(2, 4)) for a, b in ((2.05, 3.15), (7.95, 9.05))]
    parede(o, N1, O, zp, zb, "ocre", v, soco=27.2)
    # SE (mar), pelas fotografias do lado do mar e do baluarte: seis janelas no andar (a do canto com avental, a quarta mais estreita), três
    # vãos em baixo e dois contrafortes que nascem junto ao beirado
    Lm = float(np.linalg.norm(E - S))
    v = [vao(o, S, E, 2.7, 3.65, 30.35, 31.6, contorno=avental(2.7, 3.65, 30.35, 31.6), grelha=(4, 4))]
    v += [vao(o, S, E, a, a + b, 30.35, 31.6, mold=.18, grelha=(4, 4)) for a, b in ((6.7, 1.0), (9.95, 1.0), (14.15, .72), (16.75, 1.0), (21.3, 1.0))]
    v += [vao(o, S, E, 2.6, 3.6, 26.85, 28.5, mold=.18, grelha=(2, 4))]
    v += [vao(o, S, E, a, a + 1.0, 26.6, 28.8, tipo="porta", mold=.18, grelha=(2, 4)) for a in (9.3, 18.55)]
    parede(o, S, E, zp, zb, "ocre", v, soco=27.2)
    u, n = unit(E - S), dir_(unit(E - S))
    for s in (5.45, 15.62):
        perfil = [(zp, 1.45), (30.95, .42), (31.62, 0)]            # (cota, saída): talude comprido e remate mais deitado
        for (z0, k0), (z1, k1) in zip(perfil[:-1], perfil[1:]):
            a, b = S + u * (s - .5), S + u * (s + .5)
            o.face([(*(a + n * k0), z0), (*(b + n * k0), z0), (*(b + n * k1), z1), (*(a + n * k1), z1)], "ocre", (*n, .4))
            for c, d in ((a, -u), (b, u)):
                o.face([(*c, z0), (*(c + n * k0), z0), (*(c + n * k1), z1), (*c, z1)], "ocre", (*d, 0))
    # murete rebocado do canto e anexo gradeado das máquinas, entre o primeiro contraforte e a porta (fotos 20 e 40; medidas da nuvem)
    p = lambda s, t: S + u * s + n * t  # noqa: E731
    g = Polygon([p(.1, 0), p(1.4, 0), p(1.4, 1.25), p(.1, 1.25)])
    o.prisma(g, 26.95, 27.6, "ocre")
    o.prisma(g.buffer(-.02, join_style="mitre"), zp, 26.95, "soco", topo=False)
    a = m("Casa_anexo_gradeado", "Casas", el)
    s0, s1, t1, z0, z1 = 6.0, 8.15, 1.55, 26.45, 28.25
    P = lambda s, t, z: (*p(s, t), z)  # noqa: E731
    for q0 in ((s0, .05), (s0, t1), ((s0 + s1) / 2, t1), (s1, t1), (s1, .05)):
        a.tubo([P(*q0, z0), P(*q0, z1)], .035, "anexo_ferro", 4)
    for z in (z0 + .12, (z0 + z1) / 2, z1):
        for q0, q1 in (((s0, .05), (s0, t1)), ((s0, t1), (s1, t1)), ((s1, t1), (s1, .05))):
            a.tubo([P(*q0, z), P(*q1, z)], .025, "anexo_ferro", 4)
    r = m("Casa_anexo_rede", "Casas", el)
    for q0, q1, nn in (((s0, .05), (s0, t1), -u), ((s0, t1), (s1, t1), n), ((s1, t1), (s1, .05), u)):
        r.face([P(*q0, z0), P(*q1, z0), P(*q1, z1), P(*q0, z1)], "anexo_rede", (*nn, 0))
    for c, l in ((6.6, .8), (7.55, .8)):
        a.prisma(Polygon([p(c - l / 2, .25), p(c + l / 2, .25), p(c + l / 2, 1.05), p(c - l / 2, 1.05)]), z0, 27.75, "anexo_maquina")
    # pátio a NE
    parede(o, N2, NT, zp, zb, "ocre")
    parede(o, NT, N1, zp, zb, "ocre")
    Ln = float(np.linalg.norm(N2 - E))
    o.chapa(E, N2, Polygon([(0, zp), (Ln, zp), (Ln, 31.95), (Ln * .5, 33.3), (0, 31.95)]), "ocre")
    # cunhais brancos, cornija por baixo do beirado e tubo de queda
    for A, B in ((O, S), (N1, O), (S, E)):
        L = float(np.linalg.norm(B - A))
        for a, b in ((0, .85), (L - .85, L)):
            if (A is N1 and a == 0) or (A is S and a > 1):
                continue
            o.chapa(A, B, ret(a, b, 26.2, 31.75), "moldura", off=.05, esp=.05)
        o.caixa_s(A, B, -.06, L + .06, 31.75, 32.0, -.1, .14, "moldura")
    q = O + unit(S - O) * 5.95 + dir_(unit(S - O)) * .1
    o.tubo([(*q, 26.6), (*q, 31.8)], .05, "ocre", 6)
    # dois telhados a par, com a calha comum entre eles: s ao longo da fachada do mar, t para poente
    W, S0, E0, P2, PT, P1 = (np.array(p, float) for p in BEIRADO)
    u, w = unit(E0 - S0), esq(unit(E0 - S0))
    st = lambda p: (float((p - S0) @ u), float((p - S0) @ w))  # noqa: E731
    Q = lambda s, t, z: (*(S0 + u * s + w * t), z)  # noqa: E731
    ze, zc, zv = 31.98, 33.52, 32.2
    T = st(W)[1]
    tv, t1, t2 = 5.8, 3.15, 8.45
    pe = lambda t: st(S0 + (W - S0) * t / T)[0]  # noqa: E731    beirado SO, ligeiramente oblíquo
    s1, s2 = pe(t1) + 3.0, pe(t2) + 2.9
    fE = lambda t: st(cruz(S0 + w * t, S0 + w * t + u, E0, P2))[0]  # noqa: E731
    fN = lambda t: st(cruz(S0 + w * t, S0 + w * t + u, PT, P1))[0]  # noqa: E731
    sp, tp = st(PT)
    za = lambda t: zc - (zc - zv) * (t - t1) / (tv - t1)  # noqa: E731    água do pátio
    nos = {"S": Q(0, 0, ze), "C1": Q(s1, t1, zc), "M": Q(pe(tv), tv, ze), "V0": Q(pe(tv) + 3.0 * (zv - ze) / (zc - ze), tv, zv), "W": Q(*st(W), ze), "C2": Q(s2, t2, zc - .08),
           "E": Q(*st(E0), ze), "Ec": Q(fE(t1), t1, zc), "N2": Q(*st(P2), za(st(P2)[1])), "P": Q(sp, tp, za(tp)),
           "Vf": Q(fN(tv), tv, zv), "D2": Q(fN(t2) - 3.0, t2, zc - .08), "N1": Q(*st(P1), ze)}
    n = lambda *k: [nos[i] for i in k]  # noqa: E731
    telhado(t, [n("S", "M", "V0", "C1"), n("S", "C1", "Ec", "E"), n("V0", "Vf", "P", "N2", "Ec", "C1"),
                n("M", "W", "C2", "V0"), n("W", "N1", "D2", "C2"), n("N1", "Vf", "D2"), n("Vf", "V0", "C2", "D2")], .12)
    # cumeeiras e rincões
    c = m("Casa_governador_cumeeiras", "Casas", el, True)
    for a, b in (("C1", "Ec"), ("C2", "D2"), ("S", "C1"), ("V0", "C1"), ("V0", "C2"), ("W", "C2"), ("N1", "D2"), ("Vf", "D2")):
        c.tubo([np.array(nos[a]) + (0, 0, .02), np.array(nos[b]) + (0, 0, .02)], .09, "telha_beirado", 8)


def patio(m):
    """Pátio de serviço entre a ala amarela, a Casa e a muralha interior."""
    o = m("Patio_servico", "Casas", "casa_governador")
    A, B = np.array([22.15, 11.55]), np.array([19.95, 8.75])        # muro de frente, com a porta
    g = Polygon([(18.75, 17.4), (17.95, 14.3), (18.6, 13.75), A, (23.0, 12.6), (23.45, 15.9)])
    volume = [(g, 30.12, 30.4), (Polygon([A, B, (20.7, 6.2), (26.3, 14.6), (23.45, 15.9), (23.0, 12.6)]), 29.4, 29.5)]
    L = float(np.linalg.norm(B - A))
    p = ret(L * .3, L * .7, 25.9, 28.6)
    for k, (g, zc, zp) in enumerate(volume):
        naA = lambda q, n: LineString([A, B]).distance(Point(q)) > .1  # noqa: E731
        o.lados(g, 26.0, zp, "branco", so=naA if k else None)
        d = g.buffer(-.25, join_style="mitre")
        o.tampa(g.difference(d), zp, "branco")
        o.lados(Polygon(g.exterior, [d.exterior.coords]), zc - .1, zp, "branco", so=lambda q, n, g=g: g.exterior.distance(Point(q)) > .1)
        o.tampa(d.buffer(.02), zc, "cobertura")
    o.chapa(A, B, ret(0, L, 26.0, 29.5), "branco", vaos=[p], esp=.3, tras=True)
    o.chapa(A, B, p.buffer(.02), "porta_verde", off=-.25)
    for c in ((23.9, 13.0), (24.4, 14.4)):
        o.prisma(caixa(c, (1, -.35), 1.1, .9), 29.3, 31.0, "metal")
    # escada encostada à empena norte da Casa, a subir para o terraço
    a, b = np.array([17.3, 9.35]), np.array([20.05, 7.35])
    u, w = unit(b - a), esq(unit(b - a))
    L = float(np.linalg.norm(b - a))
    for i in range(10):
        o.prisma([a + u * L * i / 10 + w * k for k in (0, 1.1)][::1] + [a + u * L * (i + 1) / 10 + w * k for k in (1.1, 0)], 26.0, 27.0 + .25 * i, "cantaria")


def construir(m):
    casa_guarda(m)
    ala_amarela(m)
    casa_governador(m)
    patio(m)
