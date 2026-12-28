"""Muralha do mar (nuvem de 2024 e duas fotografias do lado do mar): dois panos rebocados, duas nervuras salientes, pano de
alvenaria, patamar com base de betão ao pé e a vegetação do sopé.

Coordenadas do pano sul: s em metros desde M1 para sudoeste, t para fora (para o mar), z em cota. Cada face é um plano
t = a + b s + c (24 - z), ajustado aos pontos da nuvem (desvio de 4 a 6 cm; tabela em medidas-mar.md)."""
from . import terreno
from .geo import *  # noqa: F403
from .planta import CENTRO, CONTORNO, RAIO, V

A = V["M1"]
U = unit(V["M2"] - V["M1"])
N = esq(U)
FIM = float(np.linalg.norm(V["M2"] - V["M1"]))

SUL, MEIO = (.538, -.0126, .08), (.54, -.0155, .095)
# nervuras: s de início e fim, plano da face de fora
NERVURAS = [(1.40, 2.50, (1.04, 0, .131)), (20.02, 21.15, (.744, 0, .116))]
# Sete recuos do pano norte (peitoril a 21,15 m, a cada c. 4,4 m) que só a nuvem mostra: nenhuma fotografia os confirma, por isso não se
# modelam. Se aparecer uma, voltar a pôr em NICHOS (s de início e fim):
# (-30.65, -29.4), (-26.4, -24.95), (-22.05, -20.55), (-17.6, -16.3), (-13.3, -11.75), (-8.8, -7.25), (-4.4, -2.75)
NICHOS = []
PEITORIL, VERGA_N = 21.15, 22.35
# patamar: bordo de fora, cota junto ao muro e cota no bordo; de s = 20 para sul é a laje de betão
BORDO = np.array([(-16, 4.65, 13.7, 11.9), (-12, 4.6, 13.7, 11.9), (-7, 4.45, 13.65, 11.9), (-3, 4.25, 13.55, 11.9), (0, 4.0, 12.7, 11.9), (2.5, 3.8, 12.3, 11.85), (6, 3.45, 12.3, 11.85),
                  (11, 3.35, 12.05, 11.8), (16, 3.0, 11.75, 11.35), (20, 2.95, 11.75, 11.4), (20.3, 3.12, 12, 12), (25, 2.85, 12, 12), (31, 2.75, 12, 12), (32.3, 2.85, 12, 12),
                  (33.5, 3.9, 12, 12), (35, 5.0, 12, 12), (36, 5.6, 12, 12), (37, 6.3, 12, 12), (38.7, 7.3, 12, 12)])
BETAO = 20.3
# furos de drenagem do pano sul (s, z): as filas e o passo leem-se na foto até s = 27; daí para sul repetem-se
FUROS_AGUA = [(23.7, 22.8), (26.5, 22.8), (29.3, 22.75), (32.1, 22.8), (34.9, 22.75), (23.65, 21.5), (26.45, 21.55), (29.2, 21.5), (32.0, 21.55), (34.8, 21.5),
              (21.8, 19.9), (22.95, 19.95), (24.55, 20.0), (27.3, 19.95), (30.1, 20.0), (32.9, 19.95), (35.7, 20.0)]
TUBO = 9.0


def q(s, t):
    return A + U * s + N * t


def P(s, t, z):
    return np.array([*q(s, t), z])


def plano_t(f, s, z):
    return f[0] + f[1] * s + f[2] * (24 - z)


def bordo(s, k):
    return float(np.interp(s, BORDO[:, 0], BORDO[:, k]))


def patamar_xy(folga=0.0):
    """Contorno do patamar em planta."""
    return Polygon([q(s, t + folga) for s, t in BORDO[:, :2]] + [q(38.7, -.5), q(-16, 1.0)])


def faixa_terra():
    """Terra castanha entre o patamar e os blocos negros."""
    s = [-13, -8, -3, 2, 8, 14, 20, 26, 31, 34, 36]
    f = [6.2, 7.6, 9.6, 10.4, 9.4, 9.9, 10.2, 9.0, 8.2, 8.4, 7.9]
    return Polygon([q(a, bordo(a, 1) - .6) for a in s] + [q(a, b) for a, b in zip(s[::-1], f[::-1])]).buffer(.8).buffer(-.8)


def zc(s):
    """Cota do cordão nos panos do sul."""
    return 25.05 - .2 * min(max(s / 20, 0), 1)


def face(o, f, s0, s1, z0, z1, mat, orig=(0, 0), furos=()):
    """Face plana entre s0 e s1; z0 e z1 são cotas ou funções de s. A imagem corre em (s, z)."""
    z0, z1 = (k if callable(k) else (lambda s, k=k: k) for k in (z0, z1))
    g = Polygon([(s0, z0(s0)), (s1, z0(s1)), (s1, z1(s1)), (s0, z1(s0))])
    for h in furos:
        g = g.difference(h)
    for p in partes(g):
        ts = [p] if not p.interiors and len(p.exterior.coords) == 5 else shapely.constrained_delaunay_triangles(p).geoms
        for t in ts:
            c = list(t.exterior.coords)[:-1]
            o.face([P(s, plano_t(f, s, z), z) for s, z in c], mat, (*N, f[2]), [(s - orig[0], z - orig[1]) for s, z in c])


def lado(o, s, f, g, z0, z1, mat, sentido):
    """Face lateral de uma nervura, entre o plano f (nervura) e o plano g (pano)."""
    c = [(plano_t(g, s, z0), z0), (plano_t(f, s, z0), z0), (plano_t(f, s, z1), z1), (plano_t(g, s, z1), z1)]
    o.face([P(s, t, z) for t, z in c], mat, (*(U * sentido), 0), [(t + s, z) for t, z in c])


def construir(m, POR, cordao, parapeito, cap):
    """Chamado por muralhas.construir: `cordao`, `parapeito` e `cap` são as malhas da muralha do mar."""
    pn = POR["mar_norte"]
    o = m("Muralha_mar_paineis", "Muralhas", "muralha_mar")
    ne = m("Muralha_mar_nervuras", "Muralhas", "muralha_mar")
    pe = 10.6
    (a2, b2, f2), (a1, b1, f1) = NERVURAS
    # panos rebocados; o do sul entra por trás do flanco do saliente
    face(o, MEIO, b2 - .05, a1 + .05, pe, lambda s: zc(s) + .02, "reboco_meio", (b2, pe))
    furos = [Point(s, z).buffer(.075, quad_segs=3) for s, z in FUROS_AGUA]
    face(o, SUL, b1 - .05, FIM, pe, lambda s: zc(s) + .02, "reboco_sul", (b1, pe), furos)
    n3 = np.array([*N, 0])
    for h in furos:                                   # tubos de drenagem: fundo escuro a 25 cm
        c = list(h.exterior.coords)
        for (s, z), (s_, z_) in zip(c[:-1], c[1:]):
            p, p_ = P(s, plano_t(SUL, s, z), z), P(s_, plano_t(SUL, s_, z_), z_)
            o.face([p, p_, p_ - n3 * .25, p - n3 * .25], "vao_escuro", (*(U * (h.centroid.x - (s + s_) / 2)), h.centroid.y - (z + z_) / 2))
        o.face([P(s, plano_t(SUL, s, z), z) - n3 * .25 for s, z in c[:-1]], "vao_escuro", n3)
    # o pano de alvenaria continua até à primeira nervura, com o cordão alto e o parapeito por cima
    L = pn.L
    s1 = a2 + .05
    for z0, z1 in ((pe, pn.cord[1]),):
        o.face([pn.fora(L, z0), pn.fora(L + s1, z0), pn.fora(L + s1, z1), pn.fora(L, z1)], "alvenaria_vista", (*pn.n, pn.k), [(s + pn.s0, z) for s, z in ((L, z0), (L + s1, z0), (L + s1, z1), (L, z1))])
    o.face([pn.fora(L + s1, 24.0), pn.fora(L + s1, 26.2), pn.fora(L + s1, 26.2) - np.array([*pn.n, 0]) * .9, pn.fora(L + s1, 24.0) - np.array([*pn.n, 0]) * .9], "alvenaria_vista", (*pn.u, 0))
    ext = Polygon([pn.A + pn.u * s + pn.n * t for s, t in ((L - .02, 0), (L + 2.15, 0), (L + 2.15, -pn.esp), (L - .02, -pn.esp))])
    parapeito.lados(ext, 25.0, 27.35, "alvenaria_vista", so=lambda c, n: n[:2] @ pn.u > -.5)
    cap.prisma(ext.buffer(.05, join_style="mitre"), 27.35, 27.55, "capeamento", fundo=True)
    # nervuras: face de fora, os dois lados e a laje de cima
    for a, b, f in NERVURAS:
        zt = zc(a) + .06
        face(ne, f, a, b, pe, zt - .12, "nervura", (a - 1.7 * (a > 10), pe))
        lado(ne, b, f, SUL if a > 10 else MEIO, pe, zt - .12, "nervura_lado", 1)
        lado(ne, a, f, MEIO if a > 10 else (.28, 0, .157), pe, zt - .12, "nervura_lado", -1)
        t = plano_t(f, a, zt) + .03
        cap.prisma([q(a - .03, t), q(b + .03, t), q(b + .03, -.6), q(a - .03, -.6)], zt - .12, zt + .005, "capeamento", fundo=True)
    # cordões: um troço por pano, que morre nas nervuras
    cordao.tubo([pn.fora(L - .02, pn.cord[1]), pn.fora(L + a2 + .1, pn.cord[1])], .17, "cordao_mar")
    for f, s0, s1 in ((MEIO, b2 - .1, a1 + .1), (SUL, b1 - .1, FIM)):
        cordao.tubo([P(s, plano_t(f, s, zc(s)) - .02, zc(s) - .06) for s in (s0, (s0 + s1) / 2, s1)], .17, "cordao_mar")
    # berma por cima do cordão, até aos merlões
    berma = [(s, plano_t(MEIO if s < 20.5 else SUL, s, zc(s))) for s in (b2 - .1, 10, 20.5)] + [(s, plano_t(SUL, s, zc(s))) for s in (20.51, 28, FIM + .2)]
    zb = lambda x, y: zc(float((np.array((x, y)) - A) @ U)) + .025 - .10 * float((np.array((x, y)) - A) @ N)  # noqa: E731
    parapeito.tampa(Polygon([q(*k) for k in berma] + [q(FIM + .2, -1.2), q(b2 - .1, -1.2)]), zb, "berma")
    # tubo de queda no pano do meio
    t = m("Muralha_mar_tubo", "Muralhas", "muralha_mar", True)
    pts = [P(TUBO, plano_t(MEIO, TUBO, z) + .07, z) for z in (24.7, 12.25)]
    t.tubo(pts, .055, "tubo_mar", 8)
    for z in np.arange(13.5, 24.5, 1.75):
        t.tubo([P(TUBO, plano_t(MEIO, TUBO, z + d) + .07, z + d) for d in (-.045, .045)], .08, "tubo_mar", 8)
    patamar(m)


def patamar(m):
    """Berma larga ao pé: laje e muro de betão a sul, muro de suporte de pedra a norte com erva em cima."""
    b = m("Muralha_mar_base_betao", "Muralhas", "muralha_mar")
    r = m("Muralha_mar_muro_suporte", "Muralhas", "muralha_mar")
    e = m("Terreno_patamar_mar", "Terreno")
    dentro = lambda s: .2 if s > 1.5 else .8  # noqa: E731
    ss = sorted(set(BORDO[:, 0]) | {-14.0, -9.5, 1.4, 4.2, 8.5, 13.5, 18.0})
    corrido = 0.0
    for s0, s1 in zip(ss[:-1], ss[1:]):
        betao = s0 >= BETAO - 1e-6
        if s0 == 20:                       # topo da laje: o degrau faz-se com a face lateral
            s1 = BETAO
        t0, t1, zi0, zi1, z0, z1 = bordo(s0, 1), bordo(s1, 1), bordo(s0, 2), bordo(s1, 2), bordo(s0, 3), bordo(s1, 3)
        if s0 == 20:
            zi1, z1, t1 = zi0, z0, t0
        k = [P(s0, dentro(s0), zi0), P(s0, t0, z0), P(s1, t1, z1), P(s1, dentro(s1), zi1)]
        for f in (k[:3], [k[0], k[2], k[3]]):
            (b if betao else e).face(f, "betao_mar" if betao else "relva_mar", (0, 0, 1))
        # muro: 2,9 m, com talude de 0,18
        l = float(np.linalg.norm(k[2] - k[1]))
        zf_ = 8.2
        w0, w1 = P(s0, t0 + .18 * (z0 - zf_), zf_), P(s1, t1 + .18 * (z1 - zf_), zf_)
        n = np.array([*dir_(unit(k[1][:2] - k[2][:2])), .18])
        n = n if n[:2] @ N > 0 or s0 > 32 else -n
        uv = [(corrido, z0 - zf_), (corrido + l, z1 - zf_), (corrido + l, 0), (corrido, 0)]
        (b if betao else r).face([k[1], k[2], w1, w0], "betao_mar" if betao else "muro_suporte", n, uv)
        corrido += l
        if not betao:                      # capa do muro, à face da erva
            c = [P(s0, t0 - .3, z0 + .05), P(s0, t0 + .03, z0 + .05), P(s1, t1 + .03, z1 + .05), P(s1, t1 - .3, z1 + .05)]
            r.face(c, "muro_suporte", (0, 0, 1))
            r.face([c[1], c[2], c[2] - (0, 0, .12), c[1] - (0, 0, .12)], "muro_suporte", (*N, 0))
            r.face([c[0], c[3], c[3] - (0, 0, .12), c[0] - (0, 0, .12)], "muro_suporte", (*-N, 0))
    # topos: o degrau da laje de betão e o fim do muro a norte
    t = bordo(BETAO, 1)
    b.face([P(BETAO, .2, 12), P(BETAO, t, 12), P(BETAO, t + .18 * 3.8, 8.2), P(BETAO, .2, 8.2)], "betao_mar", (*-U, 0))
    t = bordo(-16, 1)
    r.face([P(-16, .8, 13.7), P(-16, t, 11.9), P(-16, t + .18 * 3.7, 8.2), P(-16, .8, 8.2)], "muro_suporte", (*-U, 0))


def cota_patamar(s, t):
    zi, z, b = bordo(s, 2), bordo(s, 3), bordo(s, 1)
    d = .2 if s > 1.5 else .8
    return zi + (z - zi) * (t - d) / (b - d)


def arbusto(o, c, r, h, mats, rng, n=260, folha=.22, fino=.45):
    """Moita: folhas espetadas para fora numa casca irregular, mais escuras por dentro."""
    c = np.asarray(c, float)
    for i in range(n):
        d = unit(rng.normal(size=3) * (1, 1, .8))
        d[2] = abs(d[2])
        k = rng.uniform(.55, 1.0) ** .6 * (1 + .18 * math.sin(3 * math.atan2(d[1], d[0]) + c[0]))
        p = c + d * (r, r, h) * k
        v = unit(d + rng.normal(0, .55, 3) + (0, 0, .25)) * folha * rng.uniform(.7, 1.4)
        lat = np.cross(v, rng.normal(size=3))
        lat = lat / max(np.linalg.norm(lat), 1e-6) * folha * fino * .5
        o.face([p - lat, p + lat, p + v], mats[0] if k < .72 else mats[1 + i % (len(mats) - 1)], d + (0, 0, .4))


def vegetacao(m, tufo):
    """Ervas da berma, erva e moitas do patamar, arbustos da terra castanha (os lugares saem da câmara resolvida da foto)."""
    rng = np.random.default_rng(131)
    e = m("Muralha_ervas_mar", "Muralhas", "muralha_mar")
    x = lambda s, t: tuple(q(s, t))  # noqa: E731
    for s, t, h, r, n, mats in ((21.0, .12, .28, .30, 46, ("plantas", "folha")), (17.6, .05, .75, .55, 130, ("cana_seca", "palha", "palha")), (18.9, .1, .40, .4, 60, ("plantas", "folha")),
                                (14.6, .0, .30, .35, 40, ("cana_seca", "plantas")), (11.4, .02, .95, .62, 170, ("palha", "palha", "cana_seca")), (8.6, .08, .45, .4, 60, ("cana_seca", "plantas")),
                                (5.4, .1, .30, .45, 60, ("plantas", "folha")), (3.6, .12, .32, .4, 60, ("plantas", "cana")), (25.2, .02, .22, .22, 26, ("plantas", "cana_seca")), (30.6, .0, .20, .2, 22, ("cana_seca", "plantas"))):
        tufo(e, *x(s, t), zc(s) + .06, h, r, n, mats, rng, .035, .5)
    for _ in range(70):
        s = rng.uniform(2.8, 20) if rng.random() < .8 else rng.uniform(21.5, 36)
        tufo(e, *x(s, rng.uniform(.0, .2)), zc(s) + .06, rng.uniform(.07, .2), .13, 9, (("plantas", "folha"), ("cana_seca", "plantas"))[_ % 2], rng, .03, .6)
    p = m("Vegetacao_patamar_mar", "Vegetacao")
    for _ in range(1500):
        s = rng.uniform(-15.5, 19.8)
        t = rng.uniform(plano_t(MEIO if s > 1.4 else (.3, 0, .157), s, 12.5) + .15, bordo(s, 1) - .3)
        seca = 4.0 < s < 7.5
        tufo(p, *x(s, t), cota_patamar(s, t), rng.uniform(.12, .32), .3, 9, (("cana_seca", "palha"), ("plantas", "folha"), ("folha", "folha_escura"))[(0 if seca and _ % 2 else 1 + _ % 2)], rng, .05, .7)
    a = m("Vegetacao_arbustos_mar", "Vegetacao")
    def moita(s, t, r, h, mats, n=300, z=None, **k):  # noqa: E306
        c = q(s, t)
        zz = z if z is not None else cota_patamar(s, t) if t < bordo(s, 1) - .1 and s < 20 else terreno.z(*c)
        arbusto(a, (*c, zz - .1), r, h, mats, rng, n, **k)
    verde, claro, seco = ("folha_escura", "pinheiro", "folha_escura"), ("folha", "amarelada", "plantas"), ("tronco", "palha", "cana_seca")
    moita(1.0, 7.0, 1.55, 2.4, verde, 900, folha=.34, fino=.28)          # o arbusto grande, de agulhas, que a nuvem mostra (topo a 12 m)
    moita(-.9, 6.2, 1.1, 1.6, verde, 500, folha=.32, fino=.28)
    moita(2.4, 5.6, 1.15, .75, claro, 420)
    moita(3.9, 6.3, .8, .5, claro, 240)
    moita(-5.4, 5.6, .9, .7, claro, 260)
    moita(-8.0, 2.3, .8, .8, claro, 300)
    moita(-12.5, 5.7, 1.3, 1.5, verde, 420)
    for s, t, r, h in ((9.2, 2.2, .8, .9), (10.6, 2.6, .7, .8), (6.0, 2.2, .7, .7)):       # moita seca, de ramos, ao pé do pano escuro
        moita(s, t, r, h, seco, 260, folha=.42, fino=.09)
    # orla da encosta de nordeste: arbustos verdes ao pé das canas, e mato onde o patamar acaba
    for s, t, r, h, mats in ((-17.4, 3.4, 1.6, 1.7, verde), (-18.8, 1.9, 1.5, 2.0, claro), (-20.4, 3.6, 1.7, 1.6, seco), (-22.0, 2.0, 2.0, 2.7, verde), (-24.3, 3.6, 1.8, 1.9, claro),
                             (-26.6, 2.2, 1.9, 2.4, seco), (-29.5, 3.0, 2.0, 2.2, verde), (-32.0, 4.6, 1.9, 1.9, claro), (-19.5, 5.4, 1.4, 1.1, claro), (-23.0, 5.6, 1.7, 1.7, verde),
                             (-27.5, 6.0, 1.9, 2.2, verde), (-31.0, 7.4, 2.1, 2.4, verde), (-35.5, 7.0, 2.0, 2.1, claro), (-38.0, 9.4, 2.2, 2.6, verde), (-43.0, 11.0, 2.1, 2.3, verde),
                             (-41.0, 6.0, 1.9, 2.2, verde), (-47.0, 9.0, 2.0, 2.0, claro), (-52.0, 12.0, 2.2, 2.4, verde), (-49.0, 14.0, 1.9, 1.8, claro)):
        c = q(s, t)
        if terreno.z(*c) > 3.5 and np.hypot(*(c - CENTRO)) < RAIO - 3 and not CONTORNO.buffer(.6 * r).contains(Point(c)):
            moita(s, t, r, h, mats, int(330 * r), z=terreno.z(*c), folha=.42 if mats is not seco else .55, fino=.36 if mats is not seco else .08)
    for _ in range(46):
        s, t = rng.uniform(-12, 34), rng.uniform(4.2, 9.5)
        if t < bordo(s, 1) + .9:
            continue
        c = q(s, t)
        tufo(p, *c, terreno.z(*c), rng.uniform(.15, .4), .35, 14, ("cana_seca", "palha", "plantas"), rng, .05, .7)
