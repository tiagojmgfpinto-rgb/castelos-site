"""Guaritas cilíndricas dos baluartes NO e NE e sineira do baluarte SO."""
from .geo import *  # noqa: F403
from .planta import GUARITAS, V


def _cilindro(o, c, r, z0, z1, mat, vaos, k=36, dentro=False, a0=0.0):
    """Superfície cilíndrica com vãos [(ângulo central, meia-abertura em segmentos, za, zb)]."""
    d = 2 * math.pi / k
    for i in range(k):
        a, b = a0 + (i - .5) * d, a0 + (i + .5) * d
        cortes = [(za, zb) for ang, meia, za, zb in vaos if abs((a0 + i * d - ang + math.pi) % (2 * math.pi) - math.pi) < (meia + .01) * d]
        trechos, z = [], z0
        for za, zb in sorted(cortes):
            if za > z:
                trechos.append((z, za))
            z = max(z, zb)
        if z < z1:
            trechos.append((z, z1))
        m = (a + b) / 2
        n = np.array([math.cos(m), math.sin(m), 0]) * (-1 if dentro else 1)
        for za, zb in trechos:
            o.face([(c[0] + r * math.cos(a), c[1] + r * math.sin(a), za), (c[0] + r * math.cos(b), c[1] + r * math.sin(b), za),
                    (c[0] + r * math.cos(b), c[1] + r * math.sin(b), zb), (c[0] + r * math.cos(a), c[1] + r * math.sin(a), zb)], mat, n)


def guarita(m, nome, c, r, base, piso, zc, topo, porta, frestas, bico=False):
    """`zc`: cota da cornija; `r`: raio do fuste; `base`: alto do parapeito; `piso`: soleira da porta; `porta` e `frestas`: direções (graus, 0 = este)."""
    o = m(nome, "Guaritas", "guaritas", True)
    ri, k = r - .30, 36
    d = 2 * math.pi / k
    p = math.radians(porta)
    vaos = [(p, 2, piso, zc - .14)] + [(p + round((math.radians(f) - p) / d) * d, 0, zc - .75, zc - .32) for f in frestas]
    _cilindro(o, c, r, piso - .35, zc, "guarita", vaos, k, a0=p)
    _cilindro(o, c, ri, piso - .05, zc, "interior", vaos, k, dentro=True, a0=p)
    for ang, meia, za, zb in vaos:                  # ombreiras, soleira e verga
        a, b = ang - (meia + .5) * d, ang + (meia + .5) * d

        def q(t, rr, z):
            return (c[0] + rr * math.cos(t), c[1] + rr * math.sin(t), z)
        o.face([q(a, r, za), q(a, ri, za), q(a, ri, zb), q(a, r, zb)], "cantaria", (-math.sin(a), math.cos(a), 0))
        o.face([q(b, r, za), q(b, ri, za), q(b, ri, zb), q(b, r, zb)], "cantaria", (math.sin(b), -math.cos(b), 0))
        o.face([q(a, r, za), q(b, r, za), q(b, ri, za), q(a, ri, za)], "cantaria", (0, 0, 1))
        o.face([q(a, r, zb), q(b, r, zb), q(b, ri, zb), q(a, ri, zb)], "cantaria", (0, 0, -1))
    o.tampa(circulo(c, ri + .02, k), piso, "lajeado")
    # cornija, cúpula de volta perfeita, botão e bola
    # NO: meia laranja um pouco apontada, com bola (fotos 43 e 52); NE: capacete mais cónico, de beira saída, com pinha (foto 51)
    rc = r + (.1 if bico else .03)
    zt = topo - (.34 if bico else .24)
    h = zt - (zc + .17)
    if bico:
        cup = [(rc * a_, zc + .17 + h * k) for a_, k in ((1, 0), (.93, .14), (.84, .3), (.72, .47), (.58, .63), (.43, .77), (.3, .87), (.19, .95), (.13, 1))]
        fim = [(.11, zt + .1), (.13, zt + .16), (.09, zt + .26), (.04, zt + .32), (0, topo + .02)]
    else:
        cup = [(rc * a_, zc + .17 + h * (1 - a_ ** 1.85) ** .62) for a_ in (1, .985, .95, .88, .78, .65, .5, .33, .16)]
        fim = [(.1, zt + .02), (.06, zt + .05), (.1, zt + .1), (.115, zt + .15), (.09, zt + .2), (.03, zt + .235), (0, topo + .02)]
    perfil = [(r, zc - .02), (r + .06, zc + .02), (r + .125, zc + .06), (r + .125, zc + .13), (r + .06, zc + .17)] + cup + fim
    o.revolucao(c, perfil, "guarita", k)
    # intradorso da cúpula
    o.revolucao(c, [(ri, zc)] + [(ri * math.cos(t), zc + .8 * math.sin(t)) for t in np.linspace(.2, math.pi / 2, 6)], "interior", k)


def sineira(m):
    o = m("Sineira", "Sineira", "sineira")
    P = [np.array(q) for q in ((-58.82, -22.87), (-54.0, -22.05), (-54.0, -17.35), (-57.05, -17.35))]      # SO, SE, NE, NO
    esp, z0, zp, zt = .55, 30.4, 32.1, 35.15
    ls = [float(np.linalg.norm(P[(i + 1) % 4] - P[i])) for i in range(4)]
    s_ = [arco(1.85, 2.78, 33.05, 34.72, 12), arco(3.2, 4.13, 33.05, 34.72, 12)]            # S: dois arcos geminados
    e_ = [ret(1.75, 3.2, 32.15, 34.2)]                                                     # E: porta
    n_ = [arco(ls[2] / 2 - .5, ls[2] / 2 + .5, 33.0, 34.6, 12)]                            # N: um arco
    o_ = [arco(3.0, 3.75, 33.05, 34.6, 12), arco(4.15, 4.9, 33.05, 34.6, 12)]              # O: dois arcos, contados de N para S
    for i, vaos in enumerate((s_, e_, n_, o_)):
        A, B = P[i], P[(i + 1) % 4]
        o.chapa(A, B, ret(0, ls[i], z0, zt), "alvenaria_sineira", vaos=vaos, mat_jamba="cantaria")
        for v in vaos:                               # aro dos vãos, ombreiras fundas
            _jamba(o, A, B, v, esp)
        u = unit(B - A)
        n = dir_(u)
        a2, b2 = A - n * esp + u * esp * .9, B - n * esp - u * esp * .9
        off = float((a2 - A) @ u)
        vi = [shapely.affinity.translate(v, -off) for v in vaos]
        o.chapa(b2, a2, ret(0, float(np.linalg.norm(b2 - a2)), zp, zt), "alvenaria_sineira",
                vaos=[shapely.affinity.scale(shapely.affinity.translate(v, 0), -1, 1, origin=(float(np.linalg.norm(b2 - a2)) / 2, 0)) for v in vi])
    dentro_ = Polygon([P[i] for i in range(4)]).buffer(-esp, join_style="mitre")
    o.tampa(dentro_.buffer(.1), zp, "lajeado")
    c = m("Sineira_capeamento", "Sineira", "sineira")
    c.prisma(Polygon(P).buffer(.05, join_style="mitre").difference(dentro_.buffer(-.04)), zt - .02, zt + .12, "capeamento", fundo=True)
    # chaminé (tubo) no canto SO e cata-vento
    d = m("Sineira_chamine", "Sineira", "sineira", True)
    ch = P[0] + unit(P[1] - P[0]) * 1.1 + esq(unit(P[1] - P[0])) * .3
    d.revolucao(ch, [(.15, zt), (.15, 36.2), (.11, 36.2), (.11, 35.6)], "alvenaria_sineira", 16)
    v = P[0] + (P[2] - P[0]) * .55
    v = np.array([-55.0, -17.62])
    # cata-vento: haste, anel dos pontos cardeais a meio e seta horizontal com o galo (sem travessa alta, para não se ler uma cruz)
    d.tubo([(*v, zt), (*v, 36.02)], .02, "metal", 6)
    d.tubo([(v[0] + .11 * math.cos(t), v[1] + .11 * math.sin(t), 35.62) for t in np.linspace(0, 2 * math.pi, 13)[:-1]], .012, "metal", 5, fechado=True)
    e = unit((.8, .6))
    d.tubo([(*(v - e * .3), 36.03), (*(v + e * .3), 36.03)], .014, "metal", 6)
    for g_ in (Polygon([(.50, 35.96), (.64, 36.03), (.50, 36.10)]), Polygon([(0, 35.95), (.12, 36.0), (.12, 36.06), (0, 36.11)]),
               Polygon([(.20, 36.04), (.38, 36.04), (.46, 36.17), (.49, 36.27), (.42, 36.29), (.38, 36.2), (.28, 36.17), (.17, 36.28), (.13, 36.2)])):
        d.chapa(v - e * .3, v + e * .3, g_, "metal", off=.01, esp=.02, tras=True)
    # remate do parapeito entre a rampa e a torre
    q = m("Muralha_parapeito_gola_so", "Muralhas", "frente_terra")
    g = Polygon([V["V16"], (-54.2, -22.08), (-54.2, -21.05), (-52.2, -20.7)])
    q.prisma(g, 29.4, 32.2, "alvenaria", topo=False)
    q.prisma(g.buffer(.04, join_style="mitre"), 32.2, 32.38, "capeamento", fundo=True)


def _jamba(o, A, B, v, esp):
    """Ombreiras e intradorso de um vão (faces perpendiculares à parede, viradas para o vazio)."""
    A, B = v2(A), v2(B)
    u = unit(B - A)
    n = dir_(u)
    c = v.centroid
    pts = list(shapely.geometry.polygon.orient(v).exterior.coords)

    def p(s, z, k):
        q = A + u * s - n * k
        return (q[0], q[1], z)
    for a, b in zip(pts[:-1], pts[1:]):
        mx, mz = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        e = np.array([b[1] - a[1], -(b[0] - a[0])])
        if e @ np.array([c.x - mx, c.y - mz]) < 0:
            e = -e
        o.face([p(*a, 0), p(*b, 0), p(*b, esp), p(*a, esp)], "cantaria", (u[0] * e[0], u[1] * e[0], e[1]))


def construir(m):
    c, r, piso, porta = GUARITAS["NO"]
    guarita(m, "Guarita_NO", c, r, 35.85, piso, 37.33, 38.75, porta, (118, 60, 178))
    c, r, piso, porta = GUARITAS["NE"]
    guarita(m, "Guarita_NE", c, r, 34.95, piso, 35.85, 37.05, porta, (10, 70, 310), bico=True)
    sineira(m)
