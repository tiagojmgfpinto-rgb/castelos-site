"""Portão de Armas: arco de aduelas, folhas verdes abertas, passagem abobadada até ao recinto, armas reais e ponte."""
from . import terreno
from .geo import *  # noqa: F403
from .muralhas import FUROS, POR
from .pisos import EIXO_P, PORTA

P = POR["cortina_n"]
S0 = float((cruz(PORTA, PORTA + EIXO_P, P.A, P.B) - P.A) @ P.u)          # posição do eixo no pano
Z0, FECHO = 27.53, 30.36            # arco de fora; o aro da porta, mais dentro, tem 2,1 m e fecho a 30,1 m
MEIO = 1.14
FUROS["cortina_n"] = [arco(S0 - MEIO, S0 + MEIO, 20, FECHO, 20)]
CP = P.A + P.u * S0                      # ponto da magistral no eixo
_A, _B = np.array([-10.25, 20.75]), np.array([2.2, 16.35])          # face sul da casa da guarda
FIM = float(np.linalg.norm(cruz(CP, CP + EIXO_P, _A, _B) - CP))


def piso(d):
    return Z0 if d < 1.5 else Z0 - (d - 1.5) / (FIM - 1.5) * (Z0 - 26.68)


def _perfil(meia, z0, fecho, k=20):
    zi = fecho - meia
    return [(-meia, z0), (-meia, zi)] + [(meia * math.cos(t), zi + meia * math.sin(t)) for t in np.linspace(math.pi, 0, k + 1)][1:-1] + [(meia, zi), (meia, z0)]


def incl(z):
    return P.k * max(P.cord[0] - z, 0)


def construir(m):
    el = "portao_armas"
    o = m("Portao_arco", "Portao", el)
    A, B = P.B, P.A                       # vista de fora: s conta de nascente para poente
    s0 = P.L - S0
    aro = arco(s0 - 1.65, s0 + 1.65, 25.6, 30.9, 26).difference(arco(s0 - 1.05, s0 + 1.05, 20, FECHO, 26))
    # aduelas: uma peça por pedra, com junta de 1,5 cm
    zi = FECHO - MEIO
    n = 13
    for i in range(n):
        t0, t1 = math.pi * i / n + .008, math.pi * (i + 1) / n - .008
        ts = np.linspace(t0, t1, 4)
        # a face de fora acompanha o arco de 3,3 m; os pés do aro são direitos
        ext = [(s0 + 1.65 * math.cos(t), zi + (30.9 - zi) * math.sin(t)) for t in ts]
        inn = [(s0 + MEIO * math.cos(t), zi + MEIO * math.sin(t)) for t in ts[::-1]]
        o.chapa(A, B, Polygon(ext + inn), "cantaria", off=.07, esp=.6, incl=incl)
    for lado in (-1, 1):
        z, j = zi, 0
        while z > 27.2:
            z1 = max(z - .42, 26.0)
            w = 1.65 if j % 2 else 1.55
            a, b = sorted((s0 + lado * MEIO, s0 + lado * w))
            o.chapa(A, B, ret(a, b, z1 + .012, z), "cantaria", off=.07, esp=.6, incl=incl)
            z, j = z1, j + 1
        a, b = sorted((s0 + lado * 1.0, s0 + lado * 1.8))
        o.chapa(A, B, ret(a, b, Z0 - .02, Z0 + .3), "cantaria", off=.2, esp=.5, incl=incl)
    # garganta exterior (até às folhas) e passagem abobadada mais larga
    g = m("Portao_passagem", "Portao", el, True)
    fora = -(P.k * (P.cord[0] - Z0) + .05)
    g.manga(CP, EIXO_P, _perfil(MEIO, 26.0, FECHO), fora, 1.0, "cantaria")
    # espelho entre a garganta e a abóbada (vira para dentro)
    q = CP + EIXO_P * 1.3
    w = esq(EIXO_P)
    g.chapa(q - w * 1.4, q + w * 1.4, arco(.18, 2.62, 26.0, 30.32, 20), "abobada_ocre", vaos=[arco(.35, 2.45, 25, 30.1, 20)])
    q0 = CP + EIXO_P * 1.0
    g.chapa(q0 + w * 1.4, q0 - w * 1.4, arco(.18, 2.62, 26.0, 30.45, 20), "cantaria", vaos=[arco(.35, 2.45, 25, 30.1, 20)])
    g.manga(CP, EIXO_P, _perfil(1.05, 26.0, 30.1), 1.0, 1.3, "cantaria")
    g.manga(CP, EIXO_P, _perfil(1.22, 26.0, 30.32), 1.3, FIM - .21, "abobada_ocre")
    # arco intermédio, no paramento de dentro da muralha
    q1, q2 = CP + EIXO_P * 6.6, CP + EIXO_P * 7.2
    for k, s_ in ((q1, 1), (q2, -1)):
        g.chapa(k + w * 1.4 * s_, k - w * 1.4 * s_, arco(.16, 2.64, 26.0, 30.36, 20), "abobada_ocre", vaos=[arco(.33, 2.47, 25, 30.02, 20)])
    g.manga(CP, EIXO_P, _perfil(1.07, 26.0, 30.02), 6.6, 7.2, "abobada_ocre")
    # piso contínuo: calçada da ponte até ao lajeado
    f = m("Chao_passagem", "Portao", el)
    for d0, d1 in ((fora - .3, 1.5), (1.5, FIM + .1)):
        a, b = CP + EIXO_P * d0, CP + EIXO_P * d1
        f.face([(*(a - w * 1.3), piso(d0)), (*(b - w * 1.3), piso(d1)), (*(b + w * 1.3), piso(d1)), (*(a + w * 1.3), piso(d0))], "calcada_ponte", (0, 0, 1))
    a = CP + EIXO_P * (fora - .3)          # testa do piso, para não se ver por baixo dele
    f.face([(*(a - w * 1.3), Z0), (*(a + w * 1.3), Z0), (*(a + w * 1.3), Z0 - .2), (*(a - w * 1.3), Z0 - .2)], "calcada_ponte", (*-EIXO_P, 0))
    # folhas verdes abertas contra as paredes
    p = m("Portao_folhas", "Portao", el)
    for lado in (-1, 1):
        a, b = CP + EIXO_P * 1.36 + w * lado * 1.12, CP + EIXO_P * 2.42 + w * lado * 1.15
        p.prisma(faixa([a, b], -.035, .035), Z0 - .15, 29.55, "porta_verde", fundo=True)
        for h in (27.9, 28.7, 29.3):
            p.prisma(faixa([a - w * lado * .05, b - w * lado * .05], -.02, .02), h, h + .12, "porta_verde", fundo=True)
    armas(m, A, B, s0)
    faixa_pousada(m, A, B, s0)
    ponte(m)


def armas(m, A, B, s0):
    """Edícula das armas reais: pilastras, entablamento, escudo com coroa, sobre o cordão. u + = nascente."""
    el = "portao_armas"
    o = m("Armas_reais", "Portao", el)
    c = s0 - .14                         # s conta para poente; o eixo da edícula fica 14 cm a nascente
    e0, e1 = c - .78, c + .78
    o.caixa_s(A, B, e0, e1, 33.24, 33.42, -.1, .24, "cantaria")                       # base
    for a, b in ((e0 + .04, e0 + .3), (e1 - .3, e1 - .04)):
        o.caixa_s(A, B, a, b, 33.42, 35.3, -.1, .16, "cantaria")
        o.caixa_s(A, B, a - .04, b + .04, 33.42, 33.54, -.1, .2, "cantaria")
        o.caixa_s(A, B, a - .04, b + .04, 35.3, 35.42, -.1, .2, "cantaria")
    o.caixa_s(A, B, e0, e1, 35.42, 35.66, -.1, .18, "cantaria")
    o.caixa_s(A, B, e0 - .07, e1 + .07, 35.66, 35.92, -1.0, .27, "cantaria")
    o.caixa_s(A, B, e0 + .3, e1 - .3, 33.42, 35.42, -.1, .05, "cantaria")             # fundo
    # escudo português (cantos redondos em baixo), bordadura e escudete
    def escudo(l, z0, z1):
        r = l / 2
        return Polygon([(c - r, z1), (c + r, z1)][::-1] + [(c - r * math.cos(t), z0 + r - r * math.sin(t)) for t in np.linspace(0, math.pi, 13)])
    o.chapa(A, B, escudo(.74, 34.2, 34.98), "capeamento", off=.17, esp=.14)
    o.chapa(A, B, escudo(.5, 34.32, 34.86), "cantaria", off=.21, esp=.05)
    for ds, dz in ((0, .27), (-.12, .27), (.12, .27), (0, .4), (0, .14)):
        o.caixa_s(A, B, c + ds - .04, c + ds + .04, 34.32 + dz - .045, 34.32 + dz + .045, .2, .245, "capeamento")
    # coroa: aro, cinco hastes e bola
    o.caixa_s(A, B, c - .34, c + .34, 34.99, 35.08, 0, .22, "cantaria")
    coroa = [(c - .4, 35.08)] + [(c + .4 * math.sin(t), 35.08 + .24 * math.cos(t)) for t in np.linspace(-1.35, 1.35, 11)] + [(c + .4, 35.08)]
    o.chapa(A, B, Polygon(coroa), "capeamento", off=.17, esp=.14)
    for k in (-.26, -.13, 0, .13, .26):
        o.caixa_s(A, B, c + k - .022, c + k + .022, 35.08, 35.27 - abs(k) * .3, .1, .21, "cantaria")
    o.caixa_s(A, B, c - .045, c + .045, 35.3, 35.4, .05, .2, "cantaria")


def faixa_pousada(m, A, B, s0):
    o = m("Portao_placas", "Portao", "portao_armas")
    o.chapa(A, B, ret(s0 + 3.6, s0 + 4.2, 27.4, 31.6), "metal", off=.1, esp=.05, incl=incl)
    o.chapa(A, B, ret(s0 + 1.85, s0 + 2.22, 28.95, 29.35), "branco", off=.06, esp=.04, incl=incl)
    o.chapa(A, B, ret(s0 + 2.4, s0 + 3.05, 28.95, 29.42), "porta_verde", off=.06, esp=.04, incl=incl)


def ponte(m):
    el = "portao_armas"
    o = m("Ponte", "Portao", el)
    cap = m("Ponte_capeamento", "Portao", el)
    ch = m("Ponte_tabuleiro", "Portao", el)
    esq_, dir0 = [np.array((2.55, 42.3)), np.array((-1.06, 31.9))], [np.array((6.3, 41.55)), np.array((2.55, 31.1))]
    # tabuleiro: entra até à cara do portão
    tab = Polygon([esq_[0], dir0[0], dir0[1] + (-.3, -.95), esq_[1] + (-.3, -.95)])     # vai até à testa do piso da passagem
    fora = CP - EIXO_P * (P.k * (P.cord[0] - Z0) + .32)
    lado = esq(EIXO_P) * 5
    tab = tab.intersection(Polygon([fora - lado, fora + lado, fora + lado - EIXO_P * 15, fora - lado - EIXO_P * 15]))
    ch.tampa(tab, plano((*esq_[0], 27.62), (*esq_[1], 27.53), (*dir0[1], 27.53)), "calcada_ponte")
    o.tampa(tab.buffer(-.05), 27.2, "cantaria", cima=False)
    zg = lambda x, y: 28.35  # noqa: E731
    for (a, b), fora in ((esq_, -1), (dir0, 1)):
        L = float(np.linalg.norm(b - a))
        # face exterior com 2 arcos e o vão junto à muralha (s a partir da muralha)
        k = (lambda s: s) if fora < 0 else (lambda s: L - s)
        def rr(s0, s1, z0, z1):
            return ret(*sorted((L - k(s0), L - k(s1))), z0, z1)

        def aa(s0, s1, z0, f):
            return arco(*sorted((L - k(s0), L - k(s1))), z0, f, 14)
        vv = [rr(.75, 1.75, 24.0, 26.95), rr(2.25, 3.0, 24.0, 26.75), aa(3.9, 6.1, 24.0, 26.65), aa(6.9, 9.1, 24.0, 26.65)]
        A2, B2 = (a, b) if fora < 0 else (b, a)      # a face olha para fora
        o.chapa(A2, B2, ret(0, L, 24.0, 27.42), "cantaria", vaos=vv, esp=1.62, mat_jamba="alvenaria_int")
        # guarda de pedra com capa
        s = 1 if fora < 0 else -1
        lin = [a, b + unit(b - a) * .25]
        g = faixa(lin, 0, .58 * s)
        o.prisma(g, 27.4, 28.22, "cantaria")
        cap.prisma(faixa(lin, -.05 * s, .63 * s), 28.22, 28.36, "capeamento", fundo=True)
    # encontro do lado de fora
    e = Polygon([esq_[0], dir0[0], dir0[0] + (.4, 1.3), esq_[0] + (.35, 1.2)])
    ch.tampa(e, 27.62, "calcada_ponte")
    ch.lados(e, 24.5, 27.62, "cantaria")
