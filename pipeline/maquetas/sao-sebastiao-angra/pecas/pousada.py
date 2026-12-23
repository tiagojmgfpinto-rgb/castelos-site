"""Alas novas da Pousada: ala branca comprida (9 vãos por piso, com palas) e bloco norte com o rés-do-chão envidraçado."""
from scipy.interpolate import splev, splprep

from .geo import *  # noqa: F403

EL = "pousada"


def curva(pts, n=28):
    p = np.array(pts, float)
    t, _ = splprep(p.T, s=0, k=min(3, len(p) - 1))
    return np.array(splev(np.linspace(0, 1, n), t)).T


MURO_N = curva([(-20.95, 9.8), (-18.2, 9.4), (-15.7, 9.5), (-12.6, 10.5), (-10.3, 12.1), (-8.2, 14.15), (-7.3, 16.2), (-6.95, 18.2)])
MURO_S = curva([(-21.2, 6.35), (-18.0, 6.1), (-15.9, 6.05), (-12.7, 6.85), (-9.8, 8.2), (-7.5, 9.35)], 20)
RAMPA_V = Polygon([*MURO_N[:23], (-6.6, 10.4), *MURO_S[::-1]]).buffer(0)

ALA = Polygon([(-34.8, 8.8), (-26.3, 7.8), (-30.5, -28.5), (-31.05, -28.6), (-31.0, -27.8), (-39.25, -27.6), (-39.45, -29.2), (-42.5, -29.0)])


def volume(o, g, z0, zc, zp, esp=.32, mat="branco", cob="cobertura", so=None):
    """Volume branco com platibanda: paredes até zp, cobertura a zc."""
    g = pol(g)
    d = g.buffer(-esp, join_style="mitre")
    o.lados(g, z0, zp, mat, so=so)
    o.tampa(g.difference(d), zp, mat)
    for p in partes(d):
        o.lados(Polygon(g.exterior.buffer(5).exterior, [p.exterior.coords]), zc - .02, zp, mat, so=lambda q, n, p=p: p.exterior.distance(Point(q)) < .01)
        o.tampa(p, zc, cob)


def envidracado(o, A, B, z0, z1, n, vidro="vidro", mont=.05, topo=True):
    """Pano de vidro com n módulos e montantes metálicos."""
    A, B = v2(A), v2(B)
    L = float(np.linalg.norm(B - A))
    o.chapa(A, B, ret(0, L, z0, z1), vidro)
    for i in range(n + 1):
        s = L * i / n
        o.caixa_s(A, B, max(s - mont / 2, 0), min(s + mont / 2, L), z0, z1, -.02, .05, "caixilho_metal")
    o.caixa_s(A, B, 0, L, z0, z0 + .06, -.02, .05, "caixilho_metal")
    if topo:
        o.caixa_s(A, B, 0, L, z1 - .06, z1, -.02, .05, "caixilho_metal")


def ala_branca(m):
    o = m("Ala_branca", "Pousada", EL)
    p = m("Ala_branca_palas", "Pousada", EL)
    A, B = np.array([-30.5, -28.5]), np.array([-26.3, 7.8])        # S → N; exterior a nascente
    L = float(np.linalg.norm(B - A))
    z0, zp, zc = 25.0, 31.8, 31.6
    inc = lambda z: -(zp - z) / (zp - 25.5) * 1.0  # noqa: E731   a fachada recua 1 m do topo ao pé
    volume(o, ALA, z0, zc, zp, so=lambda q, n: not (abs(n[0] - .99) < .03 and q[0] > -31 and -28 < q[1] < 8))
    # empena norte e topo sul: fecham a cunha da fachada inclinada (a parede vertical fica por trás)
    cs = [L - (2.4 + 3.79 * i) for i in range(9)]
    vaos = []
    for c in cs:
        vaos += [ret(c - 1.0, c + 1.0, 28.5, 30.75), ret(c - 1.0, c + 1.0, 25.35, 27.75)]
    o.chapa(A, B, ret(0, L, z0, zp), "branco", vaos=vaos, incl=inc)
    u, n = unit(B - A), dir_(unit(B - A))

    def P(s, z, k=0.0):
        q = A + u * s + n * (inc(z) + k)
        return (q[0], q[1], z)
    prof = 1.25
    for c in cs:
        for z1, z2, alto in ((28.5, 30.75, True), (25.35, 27.75, False)):
            a, b = c - 1.0, c + 1.0
            Kz = lambda z: -prof - inc(z) + inc(28.5 if alto else 25.5)  # noqa: E731   fundo a prumo
            f = [P(a, z1), P(b, z1), P(b, z2), P(a, z2)]
            g = [P(a, z1, Kz(z1)), P(b, z1, Kz(z1)), P(b, z2, Kz(z2)), P(a, z2, Kz(z2))]
            o.face([f[0], f[3], g[3], g[0]], "branco", (*u, 0))
            o.face([f[1], f[2], g[2], g[1]], "branco", (*-u, 0))
            o.face([f[0], f[1], g[1], g[0]], "lajeado", (0, 0, 1))
            o.face([f[3], f[2], g[2], g[3]], "branco", (0, 0, -1))
            q0, q1 = np.array(g[0][:2]), np.array(g[1][:2])
            envidracado(p, q0 + n * .02, q1 + n * .02, z1 + .02, z2 - .02, 2)
            if alto:                       # guarda metálica da varanda
                for h in (28.95, 29.2, 29.45):
                    q = [np.array(P(s, h, -.12)) for s in (a, b)]
                    p.tubo(q, .022, "metal", 6)
        # pala inclinada de betão, do peitoril do andar para fora e para baixo
        e = .09
        t0, t1 = [np.array(P(s, 28.62, .02)) for s in (c - 1.08, c + 1.08)]
        b0, b1 = [np.array(P(s, 27.72, .0)) + np.array([*n, 0]) * .78 for s in (c - 1.12, c + 1.12)]
        nn = np.cross(t1 - t0, b0 - t0)
        nn = unit(nn if nn[2] > 0 else -nn)
        lo = [k - nn * e for k in (t0, t1, b1, b0)]
        p.face([t0, t1, b1, b0], "betao", nn)
        p.face(lo, "betao", -nn)
        for (k0, k1), (l0, l1), d in (((t0, b0), (lo[0], lo[3]), (*-u, 0)), ((t1, b1), (lo[1], lo[2]), (*u, 0)), ((b0, b1), (lo[3], lo[2]), (*n, -.2)), ((t0, t1), (lo[0], lo[1]), (*-n, 0))):
            p.face([k0, k1, l1, l0], "betao", d)
    # muretes separadores e faixa lajeada ao pé
    pe = inc(25.5)
    lim = [0.35] + [(cs[i] + cs[i + 1]) / 2 for i in range(8)][::-1] + [L - .4]
    for s in lim[:-1]:
        o.prisma([A + u * a + n * (pe + k) for a, k in ((s - .15, 0), (s + .15, 0), (s + .15, 1.75), (s - .15, 1.75))], 25.0, 26.05, "branco")
    # muro transversal da cobertura e topo sul com varandas
    o.prisma(faixa([(-41.15, -19.05), (-29.6, -20.75)], -.22, .22), 31.5, 31.95, "branco")
    # topo sul: portas do rés e do andar recuadas no recorte
    a, b = np.array([-39.25, -27.6]), np.array([-31.0, -27.8])
    for k, (za, zb) in enumerate(((25.4, 27.7), (28.75, 30.9))):
        for s in (.9, 4.6):
            q = a + unit(b - a) * s
            envidracado(p, q + (0, -.03), q + unit(b - a) * 2.9 + (0, -.03), za, zb, 3)
    o.prisma(Polygon([(-39.3, -27.6), (-31.0, -27.8), (-31.05, -28.6), (-39.45, -29.2)]), 28.2, 28.5, "branco", fundo=True)
    p.tubo([(-39.4, -29.05, 29.5), (-31.1, -28.55, 29.5)], .025, "metal", 6)
    p.tubo([(-39.4, -29.05, 29.0), (-31.1, -28.55, 29.0)], .02, "metal", 6)
    # anexo branco a poente, com porta de vidro virada a sul
    an = Polygon([(-46.25, -20.75), (-42.0, -20.0), (-41.0, -20.2), (-42.45, -28.6), (-44.9, -28.5)])
    volume(o, an, 25.0, 28.3, 28.5, .25)
    envidracado(p, (-44.75, -28.53), (-42.75, -28.61), 25.3, 27.6, 2)


def bloco_norte(m):
    o = m("Bloco_norte", "Pousada", EL)
    v = m("Bloco_norte_vidros", "Pousada", EL)
    d = m("Chao_terracos_pousada", "Pousada", EL)
    # faixa de cobertura entre o adarve poente e a ala, e cobertura norte
    volume(o, [(-35.6, 9.2), (-31.7, 8.65), (-32.1, 15.55), (-31.7, 20.3), (-32.2, 23.4), (-31.85, 29.55), (-33.55, 29.75)], 25, 31.1, 31.25, .2)
    o.prisma(Polygon([(-38.55, -2.6), (-36.0, -2.9), (-34.85, 8.75), (-35.6, 9.3), (-36.9, 9.3)]), 25, 31.15, "branco", mat_topo="cobertura")
    o.prisma(Polygon([(-41.35, -18.7), (-40.0, -18.6), (-36.0, -2.7), (-38.95, -2.7)]), 25, 31.15, "branco", mat_topo="cobertura")
    norte = Polygon([(-33.45, 37.0), (-7.35, 28.1), (-8.5, 25.1), (-11.7, 26.3), (-12.3, 24.7), (-14.9, 25.7), (-26.0, 27.3), (-26.4, 24.0), (-32.0, 23.5), (-31.8, 29.6), (-33.6, 29.8)])
    o.prisma(norte, 25, 32.8, "branco", mat_topo="cobertura")
    # corpo alto recuado
    alto = Polygon([(-26.0, 27.2), (-14.9, 25.6), (-12.3, 24.6), (-13.85, 20.25), (-15.75, 20.6), (-18.1, 20.95), (-26.65, 21.7)])
    volume(o, alto, 29.8, 33.35, 33.6)
    o.lados(alto, 25, 29.9, "branco")
    # laje branca sobre a entrada, junto à casa da guarda
    o.prisma(Polygon([(-11.75, 26.35), (-8.35, 25.15), (-9.45, 22.2), (-12.75, 23.45)]), 25.5, 32.5, "branco")
    envidracado(v, (-11.6, 22.98), (-10.0, 22.38), 30.35, 31.6, 2)
    # caixa branca da escada, pátio de máquinas e sala poente
    volume(o, [(-31.95, 29.3), (-30.9, 29.4), (-30.7, 27.3), (-26.35, 27.1), (-26.65, 23.6), (-32.1, 23.4)], 30, 32.55, 33.0, .3)
    o.prisma(Polygon([(-31.7, 23.45), (-26.6, 23.6), (-26.9, 19.6), (-31.7, 20.3)]), 25, 30.3, "branco", mat_topo="cobertura")
    for c, a in (((-29.9, 20.9), 1.3), ((-28.4, 21.8), 1.3), ((-27.7, 20.5), 1.1), ((-29.6, 22.6), 1.0)):
        o.prisma(caixa(c, (1, -.1), a, a * .85), 30.3, 31.3, "metal")
    volume(o, [(-31.75, 20.4), (-26.9, 19.65), (-27.35, 16.0), (-26.85, 14.75), (-32.1, 15.6)], 25, 30.2, 30.6)
    # chaminé de vidro e claraboia piramidal
    o.prisma(Polygon([(-30.2, 31.9), (-27.45, 31.6), (-28.0, 27.2), (-30.5, 27.5)]), 32.7, 33.8, "branco", mat_topo="vidro_claro")
    cl = [(-32.4, 36.15, 33.0), (-28.95, 34.85, 33.0), (-33.1, 32.3, 33.0)]
    cg = (-31.75, 34.6, 34.0)
    for a, b in zip(cl, cl[1:] + cl[:1]):
        me = (np.array(a) + b) / 2 - cg
        v.face([a, b, cg], "vidro_claro", (me[0], me[1], .5))
        v.tubo([a, cg], .05, "caixilho", 6)
        v.tubo([a, b], .06, "caixilho", 6)
    o.prisma([p[:2] for p in cl], 32.7, 33.0, "branco")

    # terraço das varandas sobre o rés-do-chão envidraçado
    fora = [(-27.35, 16.0), (-22.9, 14.85), (-17.6, 16.6), (-13.25, 15.95), (-12.35, 18.2), (-11.55, 20.3), (-10.7, 21.95)]
    ter = Polygon([*fora, (-12.6, 23.5), (-13.85, 20.25), (-15.75, 20.6), (-18.1, 20.95), (-26.65, 21.7), (-26.9, 19.6)])
    d.tampa(ter, 30.2, "ardosia")
    o.tampa(ter, 29.55, "branco", cima=False)
    muro = faixa(fora, 0, .3)
    o.lados(muro, 29.5, 30.85, "branco")
    o.tampa(muro, 30.85, "branco")
    o.tampa(muro, 29.5, "branco", cima=False)
    # envidraçado do rés-do-chão, 60 cm recuado da consola, em curva aberta
    vid = curva([(-27.2, 16.7), (-24.5, 15.75), (-22.6, 15.5), (-20.0, 16.2), (-17.4, 17.2), (-15.2, 17.0), (-13.7, 16.8)], 11)
    for i, (a, b) in enumerate(zip(vid[:-1], vid[1:])):
        envidracado(v, a, b, 26.85, 29.55, 1, mont=.06)
    # paredes brancas do lado nascente, com o painel alto e a porta
    a, b = np.array([-13.7, 16.8]), np.array([-11.1, 22.2])
    L = float(np.linalg.norm(b - a))
    pt = ret(L * .42, L * .42 + 1.5, 26.0, 29.1)
    o.chapa(a, b, ret(0, L, 26.0, 29.55), "branco", vaos=[pt], esp=.25)
    q = a + unit(b - a) * L * .42
    envidracado(v, q - dir_(unit(b - a)) * .24, q + unit(b - a) * 1.5 - dir_(unit(b - a)) * .24, 26.0, 29.1, 2)
    # pala do terraço (chapa castanha, por baixo da guarda)
    pala = Polygon([(-26.9, 15.55), (-22.9, 14.45), (-17.5, 16.2), (-16.7, 15.35), (-22.0, 13.15), (-26.5, 14.1)])
    o.prisma(pala, 29.5, 29.62, "corten", fundo=True)
    for a in ((-26.3, 14.4), (-23.9, 13.8), (-21.6, 13.6), (-19.0, 14.6), (-17.2, 15.3)):
        o.tubo([(*a, 29.45), (a[0] - .15, a[1] + 1.3, 29.45)], .05, "metal", 6)

    # andar recuado: aletas, três varandas, frente branca, janela grande de canto
    fr = [np.array(p) for p in ((-26.65, 21.72), (-18.1, 20.97))]
    s0, s1 = fr
    ap = lambda x: s0[1] + (x - s0[0]) / (s1[0] - s0[0]) * (s1[1] - s0[1])  # noqa: E731
    for x0, x1 in ((-26.2, -21.75), (-21.35, -18.5)):
        envidracado(v, (x0, ap(x0) - .03), (x1, ap(x1) - .03), 30.25, 32.45, 3)
    o.prisma(Polygon([(-26.85, 21.75), (-26.3, 21.7), (-26.2, 19.35), (-24.65, 18.95), (-24.6, 18.5), (-26.7, 18.85)]), 30.2, 32.95, "branco")
    o.prisma(Polygon([(-21.75, 21.3), (-21.45, 21.3), (-21.2, 17.6), (-21.6, 17.55)]), 30.2, 32.95, "branco")
    o.prisma(Polygon([(-18.45, 21.0), (-18.1, 21.0), (-18.15, 18.3), (-16.1, 18.35), (-16.05, 17.75), (-18.55, 17.55)]), 30.2, 33.35, "branco")
    # lâminas castanhas sobre as varandas
    o.prisma(Polygon([(-26.4, 21.7), (-18.45, 20.95), (-18.45, 19.6), (-26.25, 20.4)]), 32.5, 32.62, "corten", fundo=True)
    o.prisma(Polygon([(-18.1, 20.9), (-15.85, 20.55), (-16.05, 18.4), (-18.1, 18.4)]), 32.5, 32.62, "corten", fundo=True)
    for a, b in (((-26.2, 18.45), (-24.6, 18.1)), ((-24.6, 18.1), (-21.6, 17.65)), ((-21.2, 17.65), (-18.5, 17.65))):
        L = float(np.linalg.norm(np.subtract(b, a)))
        v.chapa(a, b, ret(0, L, 30.3, 31.2), "vidro_claro", esp=.03, tras=True)
        v.tubo([(*a, 31.22), (*b, 31.22)], .025, "metal", 6)
    # janela de canto do corpo alto (faces S e E)
    c = np.array([-13.85, 20.25])
    e = np.array([-12.3, 24.6])
    k = np.array([-15.65, 20.58])
    envidracado(v, k + (0, -.05), c + (.05, -.05), 30.5, 32.85, 2)
    envidracado(v, c + (.05, -.05), c + (.05, -.05) + unit(e - c) * 2.2, 30.5, 32.85, 2)

    # terraço de ardósia ao nível do recinto, sobre a garagem
    at = Polygon([(-32.0, 15.7), (-31.75, 8.5), (-26.1, 7.8), (-26.2, 6.75), (-21.45, 6.3), *MURO_N, (-8.6, 19.9), (-10.2, 20.75), (-10.9, 22.2), (-12.8, 23.4), (-26.9, 21.0), (-27.0, 15.0)]).buffer(0)
    at = max(partes(at), key=lambda p: p.area)
    d.tampa(at.difference(ter.buffer(-1.2)), 26.8, "ardosia")
    d.lados(at, 23.5, 26.8, "branco")
    # guarda curva e muro exterior da rampa
    g = m("Muro_rampa", "Pousada", EL)
    g.prisma(faixa(MURO_N[:24], -.38, .38), 23.2, 27.38, "branco")
    g.prisma(Polygon([(-7.55, 14.9), (-6.75, 14.75), (-6.3, 18.3), (-8.0, 18.7), (-7.95, 16.6)]), 26.0, 27.2, "branco")
    g.prisma(faixa(MURO_S, -.33, .33), 23.2, rampa((-20, 6), (-7.5, 9.3), 27.2, 26.75), "branco")
    g.prisma(faixa([(-21.05, 6.1), (-20.95, 10.05)], -.33, .33), 26.7, 27.2, "branco")
    g.prisma(faixa([(-26.2, 7.3), (-21.0, 6.45)], -.36, .36), 25, 27.1, "branco")
    # rampa da garagem, com o portão debaixo do terraço
    ch = m("Chao_rampa_garagem", "Pousada", EL)
    alt = [(-22.0, 23.8), (-19.5, 23.85), (-14.0, 25.1), (-10.0, 25.95), (-6.6, 26.62)]
    for (x0, z0), (x1, z1) in zip(alt[:-1], alt[1:]):
        t = RAMPA_V.buffer(.1).intersection(shapely.box(x0, 0, x1, 20))
        if x0 < -21:
            t = shapely.box(-22, 6.4, -19.5, 9.6)
        ch.tampa(t, rampa((x0, 0), (x1, 0), z0, z1), "calcada")
    o.chapa((-20.7, 9.8), (-20.7, 6.2), ret(0, 3.6, 23.4, 26.8), "branco", vaos=[ret(.5, 3.1, 23, 26.1)], esp=.4) if False else None
    A, B = np.array([-20.75, 6.3]), np.array([-20.75, 9.7])
    g.chapa(A, B, ret(0, 3.4, 23.2, 26.8), "branco", vaos=[ret(.45, 2.95, 23, 26.0)], esp=.5)
    g.chapa(A - (.5, 0), B - (.5, 0), ret(.4, 3.0, 23.2, 26.05), "caixilho_metal")
    # vidro escuro e escada metálica junto à ala, parapeito de madeira
    envidracado(v, (-31.68, 14.9), (-31.62, 9.2), 26.85, 30.4, 4) if False else envidracado(v, (-31.62, 9.2), (-31.85, 15.0), 26.85, 30.4, 4)
    es = m("Escada_exterior", "Pousada", EL)
    x0, y0, n = -26.9, 9.75, 9
    for i in range(n):
        x = x0 - .34 * i
        es.prisma(caixa((x, y0), (1, 0), .34, 1.25), 26.92 + .19 * i, 26.98 + .19 * i, "metal", fundo=True)
    zf_ = 26.98 + .19 * n
    es.prisma(caixa((-30.75, y0), (1, 0), 1.7, 1.25), zf_ - .1, zf_, "metal", fundo=True)
    for dy in (-.6, .6):
        es.tubo([(x0 + .1, y0 + dy, 26.95), (x0 - .34 * n, y0 + dy, zf_ - .05), (-31.5, y0 + dy, zf_ - .05)], .05, "metal", 6)
        es.tubo([(x0 + .1, y0 + dy, 27.85), (x0 - .34 * n, y0 + dy, zf_ + .9), (-31.5, y0 + dy, zf_ + .9)], .025, "metal", 6)
        for i in range(0, n + 1, 3):
            es.tubo([(x0 - .34 * i, y0 + dy, 26.9 + .19 * i), (x0 - .34 * i, y0 + dy, 27.88 + .19 * i)], .02, "metal", 6)
    es.prisma(Polygon([(-31.4, 10.7), (-27.6, 10.6), (-27.4, 12.6), (-31.4, 12.9)]), 26.7, 27.9, "madeira")


PEGADA = shapely.union_all([ALA, Polygon([(-44.9, -28.5), (-46.25, -20.75), (-41, -20)])])


def construir(m):
    ala_branca(m)
    bloco_norte(m)
