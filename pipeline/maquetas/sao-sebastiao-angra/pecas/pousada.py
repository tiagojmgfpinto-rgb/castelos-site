"""Alas novas da Pousada: ala branca comprida (9 vãos por piso, com palas) e bloco norte com o rés-do-chão envidraçado."""
from scipy.interpolate import splev, splprep

from .geo import *  # noqa: F403
from .pisos import corte_n, lat_ox

EL = "pousada"


def curva(pts, n=28):
    p = np.array(pts, float)
    t, _ = splprep(p.T, s=0, k=min(3, len(p) - 1))
    return np.array(splev(np.linspace(0, 1, n), t)).T


MURO_N = curva([(-21.3, 9.35), (-19.0, 8.95), (-16.8, 8.9), (-14.9, 9.2), (-13.0, 9.9), (-11.0, 11.05), (-9.5, 12.3), (-8.55, 13.5), (-7.95, 15.4), (-7.5, 17.9)])
MURO_S = curva([(-21.3, 6.1), (-19.5, 5.75), (-17.5, 5.6), (-15.0, 5.75), (-13.0, 6.35), (-11.0, 7.3), (-9.0, 8.5), (-8.0, 9.2)], 20)
RAMPA_V = Polygon([*MURO_N[:22], (-7.4, 10.2), *MURO_S[::-1]]).buffer(0)

ALA = Polygon([(-35.35, 8.1), (-25.95, 7.0), (-31.0, -28.75), (-31.55, -29.0), (-31.5, -28.4), (-39.45, -27.9), (-39.65, -29.3), (-42.9, -28.9), (-41.75, -20.1), (-40.3, -19.9)])


def volume(o, g, z0, zc, zp, esp=.32, mat="branco", cob="cobertura", so=None, furos=None):
    """Volume branco com platibanda: paredes até zp, cobertura a zc."""
    g = pol(g)
    d = g.buffer(-esp, join_style="mitre")
    o.lados(g, z0, zp, mat, so=so)
    o.tampa(g.difference(d), zp, mat)
    for p in partes(d):
        o.lados(Polygon(g.exterior.buffer(5).exterior, [p.exterior.coords]), zc - .02, zp, mat, so=lambda q, n, p=p: p.exterior.distance(Point(q)) < .01)
        o.tampa(p.difference(furos) if furos else p, zc, cob)


def envidracado(o, A, B, z0, z1, n, vidro="vidro", mont=.05, topo=True, caix="caixilho_metal", reflexo=None):
    """Pano de vidro com n módulos e montantes metálicos. `reflexo`: metro da imagem em que começa o pano (vidros com reflexo desenhado)."""
    A, B = v2(A), v2(B)
    L = float(np.linalg.norm(B - A))
    if reflexo is None:
        o.chapa(A, B, ret(0, L, z0, z1), vidro)
    else:                                       # a imagem (4 m) assenta na soleira e acaba na verga
        o.face([(*A, z0), (*B, z0), (*B, z1), (*A, z1)], vidro, (*dir_(unit(B - A)), 0), [(reflexo, .02), (reflexo + L, .02), (reflexo + L, 3.98), (reflexo, 3.98)])
    for i in range(n + 1):
        s = L * i / n
        o.caixa_s(A, B, max(s - mont / 2, 0), min(s + mont / 2, L), z0, z1, -.02, .05, caix)
    o.caixa_s(A, B, 0, L, z0, z0 + .06, -.02, .05, caix)
    if topo:
        o.caixa_s(A, B, 0, L, z1 - .06, z1, -.02, .05, caix)


def guarda(o, a, b, z0, alt=1.0):
    """Guarda de vidro claro com montantes de 1,2 em 1,2 m e corrimão metálico."""
    a, b = v2(a), v2(b)
    L = float(np.linalg.norm(b - a))
    u = unit(b - a)
    o.chapa(a, b, ret(.03, L - .03, z0 + .08, z0 + alt - .06), "vidro_guarda", esp=.012, tras=True)
    o.tubo([(*a, z0 + alt), (*b, z0 + alt)], .028, "metal", 6)
    n = max(1, math.ceil(L / 1.2))
    for i in range(n + 1):
        q = a + u * min(max(L * i / n, .03), L - .03)
        o.tubo([(*q, z0 - .05), (*q, z0 + alt)], .02, "metal", 6)


def ala_branca(m):
    o = m("Ala_branca", "Pousada", EL)
    p = m("Ala_branca_palas", "Pousada", EL)
    A, B = np.array([-31.0, -28.75]), np.array([-25.95, 7.0])        # S → N; exterior a nascente
    L = float(np.linalg.norm(B - A))
    z0, zp, zc = 25.0, 31.78, 31.58
    inc = lambda z: -(zp - z) / (zp - 25.5) * 1.0  # noqa: E731   a fachada recua 1 m do topo ao pé
    u, n = unit(B - A), dir_(unit(B - A))
    cs = [L - (2.4 + 3.95 * i) for i in range(9)]
    # poços de luz: o topo da fachada é uma viga, e entre ela e a cobertura as varandas do andar são abertas
    K0, K1 = -.4, -.95
    pocos = [Polygon([A + u * (c + a) + n * k for a, k in ((-1, K0), (1, K0), (1, K1), (-1, K1))]) for c in cs]
    volume(o, ALA, z0, zc, zp, so=lambda q, nn: not (LineString([A, B]).distance(Point(q)) < .02 and nn[0] > .9), furos=shapely.union_all(pocos))
    for w_ in pocos:
        o.lados(Polygon(w_.buffer(1).exterior, [w_.exterior]), 30.74, zc, "branco", so=lambda q, nn, w_=w_: w_.exterior.distance(Point(q)) < .02)
    # empena norte e topo sul: fecham a cunha da fachada inclinada (a parede vertical fica por trás)
    vaos = []
    for c in cs:
        vaos += [ret(c - 1.0, c + 1.0, 28.5, 30.75), ret(c - 1.0, c + 1.0, 25.5, 27.75)]
    # a empena norte faz 1,4 graus com a fachada: o pé recuado acaba 3 cm antes, para a aresta não sair pela empena
    o.chapa(A, B, Polygon([(0, z0), (L - .03, z0), (L - .003, zp), (0, zp)]), "branco", vaos=vaos, incl=inc)

    def P(s, z, k=0.0):
        q = A + u * s + n * (inc(z) + k)
        return (q[0], q[1], z)
    for c in cs:
        for z1, z2, alto in ((28.5, 30.75, True), (25.5, 27.75, False)):
            a, b = c - 1.0, c + 1.0
            Kz = lambda z: (K1 - inc(z)) if alto else (-1.3 - inc(z))  # noqa: E731   fundo a prumo
            f = [P(a, z1), P(b, z1), P(b, z2), P(a, z2)]
            g = [P(a, z1, Kz(z1)), P(b, z1, Kz(z1)), P(b, z2, Kz(z2)), P(a, z2, Kz(z2))]
            o.face([f[0], f[3], g[3], g[0]], "branco", (*u, 0))
            o.face([f[1], f[2], g[2], g[1]], "branco", (*-u, 0))
            o.face([f[0], f[1], g[1], g[0]], "lajeado", (0, 0, 1))
            vg = [P(b, z2, K0 - inc(z2)), P(a, z2, K0 - inc(z2))] if alto else [g[2], g[3]]
            o.face([f[3], f[2], *vg], "branco", (0, 0, -1))
            q0, q1 = np.array(g[0][:2]), np.array(g[1][:2])
            envidracado(p, q0 + n * .02, q1 + n * .02, z1 + .02, z2 - .02, 2, "vidro_cortina")
            if alto:                       # guarda metálica da varanda
                for h in (28.95, 29.2, 29.45):
                    q = [np.array(P(s, h, -.12)) for s in (a, b)]
                    p.tubo(q, .022, "metal", 6)
        # pala inclinada de betão, do peitoril do andar para fora e para baixo
        e = .09
        t0, t1 = [np.array(P(s, 28.62, .02)) for s in (c - 1.0, c + 1.0)]
        b0, b1 = [np.array(P(s, 27.38, .0)) + np.array([*n, 0]) * .74 for s in (c - 1.0, c + 1.0)]
        nn = np.cross(t1 - t0, b0 - t0)
        nn = unit(nn if nn[2] > 0 else -nn)
        lo = [k - nn * e for k in (t0, t1, b1, b0)]
        p.face([t0, t1, b1, b0], "betao", nn)
        p.face(lo, "betao", -nn)
        for q in (b0, b1):                  # tirantes da pala até à parede
            p.tubo([q - nn * e * .5, q - np.array([*n, 0]) * .8 - (0, 0, .02)], .018, "metal", 6)
        for (k0, k1), (l0, l1), d in (((t0, b0), (lo[0], lo[3]), (*-u, 0)), ((t1, b1), (lo[1], lo[2]), (*u, 0)), ((b0, b1), (lo[3], lo[2]), (*n, -.2)), ((t0, t1), (lo[0], lo[1]), (*-n, 0))):
            p.face([k0, k1, l1, l0], "betao", d)
    # muretes separadores e faixa lajeada ao pé
    pe = inc(25.5)
    lim = [0.35] + [(cs[i] + cs[i + 1]) / 2 for i in range(8)][::-1] + [L - .4]
    for s in lim[:-1]:
        o.prisma([A + u * a + n * (pe + k) for a, k in ((s - .15, 0), (s + .15, 0), (s + .15, 1.75), (s - .15, 1.75))], 25.0, 26.05, "branco")
    # muro transversal da cobertura e topo sul com varandas
    o.prisma(faixa([(-41.65, -19.45), (-30.4, -21.15)], -.22, .22), 31.5, 31.92, "branco")
    # topo sul: portas do rés e do andar recuadas no recorte
    a, b = np.array([-39.45, -27.9]), np.array([-31.5, -28.4])
    for k, (za, zb) in enumerate(((25.4, 27.7), (28.75, 30.9))):
        for s in (.9, 4.6):
            q = a + unit(b - a) * s
            envidracado(p, q + (0, -.03), q + unit(b - a) * 2.9 + (0, -.03), za, zb, 3)
    o.prisma(Polygon([(-39.45, -27.9), (-31.5, -28.4), (-31.55, -29.0), (-39.65, -29.3)]), 28.2, 28.5, "branco", fundo=True)
    p.tubo([(-39.6, -29.2, 29.5), (-31.5, -28.92, 29.5)], .025, "metal", 6)
    p.tubo([(-39.6, -29.2, 29.0), (-31.5, -28.92, 29.0)], .02, "metal", 6)
    # anexo branco a poente, com porta de vidro virada a sul
    an = Polygon([(-46.5, -20.95), (-41.9, -20.2), (-41.6, -20.2), (-42.75, -28.95), (-45.1, -28.9)])
    volume(o, an, 25.0, 28.3, 28.5, .25)
    envidracado(p, (-44.95, -28.92), (-42.95, -28.97), 25.3, 27.6, 2, "vidro_cortina")


def bloco_norte(m):
    o = m("Bloco_norte", "Pousada", EL)
    v = m("Bloco_norte_vidros", "Pousada", EL)
    d = m("Terracos_pousada", "Pousada", EL, True)
    # Tudo medido na nuvem de 2024 (a aérea desvia estas coberturas até 1 m).
    # faixa de cobertura entre o adarve poente e a ala, e cobertura norte
    o.prisma(Polygon([lat_ox(.9, 4.1), lat_ox(12.25, 4.1), (-35.25, 8.1), (-40.2, -19.95), (-41.75, -20.0), (-41.7, -19.0)]), 25, 31.18, "branco", mat_topo="cobertura")
    volume(o, [lat_ox(12.2, 4.1), (-35.3, 8.15), (-32.15, 7.75), (-32.25, 15.0), (-31.95, 19.0), (-31.95, 22.1), (-29.3, 21.8), (-29.3, 23.12), (-31.4, 23.25), (-31.2, 28.85), lat_ox(32.0, 3.97)], 25, 31.2, 31.4, .18)
    norte = Polygon([corte_n(-13.9, 4.2), corte_n(11.05, 4.45), (-9.1, 24.6), (-13.05, 25.9), (-13.2, 24.1), (-14.8, 24.55), (-26.65, 26.2), (-26.9, 23.05), (-31.4, 23.2), (-31.2, 28.8), lat_ox(31.95, 3.97), lat_ox(39.4, 3.9)])
    o.prisma(norte, 25, 32.8, "branco", mat_topo="cobertura")
    o.prisma(faixa([(-31.2, 28.8), (-31.4, 23.2), (-26.95, 23.05)], 0, .3), 32.7, 33.05, "branco")
    # corpo alto recuado
    alto = Polygon([(-26.8, 26.35), (-14.7, 24.7), (-13.15, 24.0), (-14.45, 19.5), (-16.45, 19.65), (-18.6, 19.95), (-19.1, 19.3), (-27.3, 20.45)])
    # porta da terceira varanda: vão recuado de 1,15 x 2,2 m na frente sul do corpo alto (foto 28)
    vu = unit((-16.45 + 18.6, 19.65 - 19.95))
    va = np.array([-16.5, 19.657]) - vu * 1.25
    vao = Polygon([va, va + vu * 1.15, va + vu * 1.15 + esq(vu) * .6, va + esq(vu) * .6])
    fundo = va + esq(vu) * .58
    volume(o, alto.difference(vao.buffer(.001, join_style="mitre")), 29.8, 33.35, 33.55)
    o.prisma(vao, 32.45, 33.55, "branco", fundo=True)
    d.tampa(vao.buffer(.05), 30.19, "ardosia")
    envidracado(v, fundo, fundo + vu * 1.15, 30.22, 32.45, 2, "vidro_cortina", caix="caixilho")
    o.lados(alto, 25, 29.9, "branco")
    # laje branca sobre a entrada, junto à casa da guarda
    o.prisma(Polygon([(-13.05, 25.9), (-9.1, 24.6), (-10.1, 21.4), (-13.7, 22.55)]), 25.5, plano((-13, 25.9, 32.65), (-9.1, 24.6, 32.65), (-10.1, 21.4, 32.1)), "branco")
    envidracado(v, (-12.6, 22.18), (-11.0, 21.67), 30.35, 31.6, 2)
    # pátio de máquinas e sala poente
    o.prisma(Polygon([(-31.95, 22.1), (-29.3, 21.8), (-29.3, 23.1), (-27.0, 23.0), (-27.3, 19.0), (-31.95, 19.1)]), 25, 30.15, "branco", mat_topo="cobertura")
    for c, a in (((-29.0, 21.0), 1.2), ((-30.2, 19.75), 1.0), ((-28.9, 19.65), 1.1)):
        o.prisma(caixa(c, (1, -.1), a, a * .85), 30.15, 31.3, "metal")
    volume(o, [(-32.0, 19.1), (-27.35, 18.6), (-27.75, 15.2), (-27.3, 13.95), (-32.3, 14.9)], 25, 30.2, 30.5)
    # claraboia alta de vidro e claraboia piramidal
    o.prisma(Polygon([(-30.75, 30.85), (-28.1, 30.55), (-28.65, 26.45), (-31.0, 26.75)]), 32.7, 33.75, "branco", mat_topo="vidro_claro")
    cl = [(-33.3, 35.3, 32.95), (-29.9, 34.0, 32.95), (-33.35, 31.8, 32.95)]
    cg = (-32.35, 33.85, 33.7)
    for a, b in zip(cl, cl[1:] + cl[:1]):
        me = (np.array(a) + b) / 2 - cg
        v.face([a, b, cg], "vidro_claro", (me[0], me[1], .5))
        v.tubo([a, cg], .05, "caixilho", 6)
        v.tubo([a, b], .06, "caixilho", 6)
    o.prisma([p[:2] for p in cl], 32.7, 32.95, "branco")

    # terraço das varandas sobre o rés-do-chão envidraçado
    fora = [(-27.85, 15.28), (-23.40, 14.13), (-18.10, 15.88), (-13.75, 15.23), (-12.85, 17.48), (-12.05, 19.58), (-11.20, 21.23)]
    ter = Polygon([*fora, (-13.6, 22.5), (-14.5, 19.55), (-16.5, 19.75), (-18.6, 20.0), (-19.1, 19.4), (-27.25, 20.5), (-27.40, 18.6)])
    d.tampa(ter, 30.2, "ardosia")
    # guarda branca baixa (V12): deixa ver as portas das varandas, que estão 4 m mais atrás
    o.tampa(ter, 29.86, "branco", cima=False)
    muro = faixa(fora, 0, .3)
    o.lados(muro, 29.82, 30.47, "branco")
    o.tampa(muro, 30.47, "branco")
    o.tampa(muro, 29.82, "branco", cima=False)
    # envidraçado do rés-do-chão, 60 cm recuado da consola, em curva aberta
    vid = curva([(-27.70, 15.98), (-25.00, 15.03), (-23.10, 14.78), (-20.50, 15.48), (-17.90, 16.48), (-15.70, 16.28), (-14.20, 16.08)], 11)
    for i, (a, b) in enumerate(zip(vid[:-1], vid[1:])):
        ceu = i in (2, 4, 5)                # panos que na foto refletem o céu e o mar
        envidracado(v, a, b, 26.85, 29.33, 1, "vidro_ceu" if ceu else "vidro_res", mont=.08, caix="caixilho_alu", reflexo=1.7 * i)
    o.prisma(faixa(vid, -.12, .3), 29.33, 29.9, "branco", fundo=True)            # viga por cima do vidro
    # do lado nascente o vidro continua até ao pilar branco largo, que sobe do terraço à guarda (foto da V12)
    a, b = np.array([-14.2, 16.08]), np.array([-11.7, 21.55])
    L = float(np.linalg.norm(b - a))
    u = unit(b - a)
    envidracado(v, a, a + u * (L - 1.5), 26.85, 29.33, 3, "vidro_ceu", mont=.08, caix="caixilho_alu", reflexo=.6)
    o.prisma(faixa([a, a + u * (L - 1.5)], -.12, .3), 29.33, 29.9, "branco", fundo=True)
    o.prisma(faixa([a + u * (L - 1.5), b + u * .1], -.42, .3), 26.0, 29.9, "branco")
    # pala do terraço: laje cinzenta com frente direita de 19 cm, sempre à mesma cota, e por baixo escura; as consolas ficam na espessura
    fr_ = [np.array(k) for k in ((-27.00, 13.38), (-22.50, 12.43), (-17.20, 14.63))]
    tr_ = [np.array(k) for k in ((-27.40, 14.83), (-23.40, 13.73), (-18.00, 15.48))]
    zf0, zt0, e = 29.70, 29.80, .19
    pl = m("Bloco_norte_pala", "Pousada", EL)
    for i in range(2):
        q = [(*fr_[i], zf0), (*fr_[i + 1], zf0), (*tr_[i + 1], zt0), (*tr_[i], zt0)]
        b = [(x, y, z - e) for x, y, z in q]
        for a_, b_, c_ in ((0, 1, 2), (0, 2, 3)):
            pl.face([q[a_], q[b_], q[c_]], "pala_cinza", (0, 0, 1))
            pl.face([b[a_], b[b_], b[c_]], "pala_sombra", (0, 0, -1))
        for a_, b_ in ((0, 1), (2, 3)):
            u_ = unit(np.array(q[b_][:2]) - q[a_][:2])
            pl.face([q[a_], q[b_], b[b_], b[a_]], "pala_cinza", (*dir_(u_), 0))
        a_, b_ = ((3, 0), (1, 2))[i]
        u_ = unit(np.array(q[b_][:2]) - q[a_][:2])
        pl.face([q[a_], q[b_], b[b_], b[a_]], "pala_cinza", (*dir_(u_), 0))
    for k, s_ in ((0, .1), (0, .5), (0, .93), (1, .4), (1, .88)):
        a = tr_[k] + (tr_[k + 1] - tr_[k]) * s_
        n_ = esq(unit(tr_[k + 1] - tr_[k]))
        pl.prisma(caixa(a + n_ * .35, n_, .9, .07), 29.66, 29.74, "pala_sombra", fundo=True)

    # andar recuado: aletas, três varandas, frente branca, janela grande de canto
    fr = [np.array(p) for p in ((-27.3, 20.43), (-19.1, 19.28))]
    s0, s1 = fr
    ap = lambda x: s0[1] + (x - s0[0]) / (s1[0] - s0[0]) * (s1[1] - s0[1])  # noqa: E731
    for x0, x1 in ((-26.95, -22.45), (-22.1, -19.25)):
        envidracado(v, (x0, ap(x0) - .03), (x1, ap(x1) - .03), 30.25, 32.45, 3, "vidro_cortina", mont=.07, caix="caixilho")
    o.prisma(Polygon([(-27.57, 20.80), (-27.02, 20.75), (-26.92, 18.40), (-25.37, 18.00), (-25.32, 17.55), (-27.42, 17.90)]), 30.2, 32.95, "branco")
    o.prisma(Polygon([(-22.47, 20.35), (-22.12, 20.35), (-21.72, 16.65), (-22.32, 16.60)]), 30.2, 32.95, "branco")
    # pano cego entre a segunda e a terceira varanda: 1,8 m de frente (foto 28)
    o.prisma(Polygon([(-18.75, 20.05), (-18.42, 20.05), (-18.40, 17.35), (-16.95, 17.40), (-16.92, 16.80), (-18.72, 16.62)]), 30.2, 33.35, "branco")
    # lâminas finas de betão cinzento sobre as varandas
    o.prisma(Polygon([(-27.12, 20.75), (-18.70, 19.95), (-18.70, 18.2), (-26.97, 19.0)]), 32.5, 32.6, "pala_cinza", fundo=True)
    o.prisma(Polygon([(-18.42, 19.95), (-16.45, 19.66), (-16.6, 17.45), (-18.42, 17.45)]), 32.5, 32.6, "pala_cinza", fundo=True)
    for a, b in (((-25.32, 17.25), (-22.32, 16.75)), ((-21.72, 16.75), (-18.72, 16.75)), ((-16.93, 17.42), (-16.47, 19.6))):
        guarda(v, a, b, 30.22)
    # janela de canto do corpo alto (faces S e E)
    c = np.array([-14.45, 19.5])
    e = np.array([-13.15, 24.0])
    k = np.array([-16.4, 19.65])
    envidracado(v, k + (0, -.05), c + (.05, -.05), 30.5, 32.85, 2, "vidro_res", caix="caixilho_alu", reflexo=2.2)
    envidracado(v, c + (.05, -.05), c + (.05, -.05) + unit(e - c) * 2.2, 30.5, 32.85, 2, "vidro_res", caix="caixilho_alu", reflexo=.2)

    # terraço de ardósia ao nível do recinto, sobre a garagem
    at = Polygon([(-32.3, 15.0), (-32.2, 7.75), (-26.0, 7.0), (-26.0, 6.3), (-21.4, 5.95), *MURO_N, (-8.6, 19.9), (-10.3, 20.7), (-11.0, 21.9), (-13.6, 22.7), (-26.9, 20.4), (-27.3, 14.2)]).buffer(0)
    at = max(partes(at), key=lambda p: p.area)
    d.tampa(at.difference(ter.buffer(-1.2)), 26.8, "ardosia")
    d.lados(at, 23.5, 26.8, "branco")
    # guarda curva e muro exterior da rampa
    g = m("Muro_rampa", "Pousada", EL, True)
    g.prisma(faixa(MURO_N[:21], -.33, .33), 23.2, 27.2, "branco")
    g.prisma(faixa(MURO_N[:21], -.45, .45), 27.2, 27.4, "branco", fundo=True)      # capa saliente, com linha de sombra
    g.prisma(Polygon([(-9.05, 14.1), (-8.0, 13.7), (-7.35, 17.6), (-7.5, 18.2), (-8.35, 17.9)]), 26.0, 27.2, "branco")
    g.prisma(faixa(MURO_S, -.33, .33), 23.2, rampa((-20, 6), (-8, 9.3), 27.2, 26.6), "branco")
    g.prisma(faixa([(-21.35, 5.8), (-21.3, 9.7)], -.33, .33), 26.7, 27.2, "branco")
    g.prisma(faixa([(-26.3, 6.6), (-21.3, 6.0)], -.33, .33), 25, 27.1, "branco")
    # rampa da garagem, com o portão debaixo do terraço
    ch = m("Chao_rampa_garagem", "Pousada", EL)
    alt = [(-22.0, 23.8), (-19.5, 23.85), (-14.0, 25.1), (-10.0, 25.95), (-6.6, 26.62)]
    for (x0, z0), (x1, z1) in zip(alt[:-1], alt[1:]):
        t = RAMPA_V.buffer(.1).intersection(shapely.box(x0, 0, x1, 20))
        if x0 < -21:
            t = shapely.box(-22.2, 5.9, -19.5, 9.1)
        ch.tampa(t, rampa((x0, 0), (x1, 0), z0, z1), "calcada")
    A, B = np.array([-21.02, 5.9]), np.array([-21.02, 9.3])
    g.chapa(A, B, ret(0, 3.4, 23.2, 26.8), "branco", vaos=[ret(.45, 2.95, 23, 26.0)], esp=.5)
    g.chapa(A - (.5, 0), B - (.5, 0), ret(.4, 3.0, 23.2, 26.05), "caixilho_metal")
    # vidro escuro e escada metálica junto à ala
    envidracado(v, (-32.13, 9.2), (-32.21, 14.7), 26.85, 30.4, 4)
    es = m("Escada_exterior", "Pousada", EL)
    x0, y0, n = -30.2, 8.4, 6
    for i in range(n):
        x = x0 - .34 * i
        es.prisma(caixa((x, y0), (1, 0), .34, .95), 26.92 + .19 * i, 26.98 + .19 * i, "metal", fundo=True)
    zf_ = 26.98 + .19 * n
    es.prisma(caixa((-32.1, y0), (1, 0), .7, .95), zf_ - .1, zf_, "metal", fundo=True)
    for dy in (-.45, .45):
        es.tubo([(x0 + .1, y0 + dy, 26.95), (x0 - .34 * n, y0 + dy, zf_ - .05), (-32.4, y0 + dy, zf_ - .05)], .05, "metal", 6)
        es.tubo([(x0 + .1, y0 + dy, 27.85), (x0 - .34 * n, y0 + dy, zf_ + .9), (-32.4, y0 + dy, zf_ + .9)], .025, "metal", 6)
        for i in range(0, n + 1, 3):
            es.tubo([(x0 - .34 * i, y0 + dy, 26.9 + .19 * i), (x0 - .34 * i, y0 + dy, 27.88 + .19 * i)], .02, "metal", 6)


PEGADA = shapely.union_all([ALA, Polygon([(-45.1, -28.9), (-46.5, -20.95), (-41, -20)])])


def construir(m):
    ala_branca(m)
    bloco_norte(m)
