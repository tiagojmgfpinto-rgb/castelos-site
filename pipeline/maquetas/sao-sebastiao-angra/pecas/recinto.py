"""Recinto: chão por classes traçadas na aérea a 5 cm, caminhos com lancis, praceta e pilar, escada vermelha, trincheira,
piscina, tanque e deck."""
from scipy import ndimage as ndi
from shapely.affinity import translate

from kit import chao as kchao

from . import pousada, terreno
from .geo import *  # noqa: F403
from .pisos import ALTO, TERRACO, r
from .muralhas import POR
from .planta import CONTORNO, V

# ---------------------------------------------------------------- traçado
PISCINA = Polygon([(-35, -36.4), (-30, -35.5), (-28, -39.8), (-32.2, -45.3), (-35.9, -43.1)])
TANQUE = Polygon([(-24.9, -46.7), (-22.7, -46.9), (-22, -49.2), (-24, -50.5), (-25.8, -49.3)])
DECK = Polygon([(-42.2, -28.0), (-30.2, -27.0), (-30.2, -29.3), (-24.2, -32.2), (-23.5, -35.5), (-25.4, -38.0), (-20.7, -49.7), (-24.1, -51.7), (-40.4, -41.6)])
TR_A, TR_B = np.array([-17.0, -20.7]), np.array([-24.15, -37.4])      # eixo da trincheira murada
TU = unit(TR_B - TR_A)
TN = esq(TU)                                                            # nascente
ESC_IN = Polygon([(-3.0, -15.7), (9.4, -15.7), (9.4, -13.4), (-3.0, -13.4)])
ESC_OUT = Polygon([(-3.7, -16.3), (10.4, -16.3), (10.4, -12.2), (-3.7, -12.2)])
GARAGEM = pousada.RAMPA_V

PRACETA = Polygon([(-15.8, -12.55), (-7.2, -12.55), (-3.2, -12.2), (-3.7, -12.2), (-3.7, -16.3), (-3.2, -16.3), (-3.2, -21.4), (-15.0, -21.4), (-18.7, -19.7)])
CAM_N = Polygon([(-6.5, 6.4), (-2.8, 6.4), (-3.2, -12.6), (-7.15, -12.6)])
CAM_S = Polygon([(-11.5, -21.3), (-7.7, -21.3), (-8.25, -46.3), (-12.1, -49.9)])
RELVA = {
    "nw": Polygon([(-6.7, 10.3), (-6.5, 6.4), (-7.15, -12.55), (-15.8, -12.55), (-18.7, -19.7), (-26.3, -37.3), (-26.0, -36.4), (-24.2, -32.2), (-30.2, -29.3), (-31.5, -29.0), (-24.4, 7.0), (-20.0, 6.6), (-9.0, 9.4)]).buffer(0),
    "ne": Polygon([(-2.8, 6.4), (20.8, -10.35), (17.1, -15.0), (10.4, -23.2), (-8.25, -46.3), (-7.7, -21.4), (-3.2, -21.4), (-3.2, -12.6)]),
    "so": Polygon([(-47.9, -28.0), (-44.2, -44.5), (-43.1, -44.6), (-42.0, -47.6), (-39.9, -58.0), (-32.2, -66.55), (-12.1, -49.85), (-11.5, -21.4), (-14.9, -21.4), (-22.3, -38.3), (-25.5, -38.0), (-30.0, -28.0), (-42.2, -28.0), (-42.5, -20.5), (-48.5, -20.5)]).buffer(0),
    "casa": Polygon([(20.2, -7.4), (24.4, -10.4), (35.1, 3.3), (30.5, 6.5)]),
}
LAJEADO = Polygon([(1.6, 18), (1.45, 16.1), (-2.8, 6.4), (-6.5, 6.4), (-6.0, 9.9), (-7.4, 9.6), (-9.2, 13.4), (-8.4, 14.0), (-7, 17.2), (-11, 24)])
FAIXA_ALA = Polygon([(-33.0, -28.9), (-30.2, -28.9), (-25.15, 7.0), (-29.0, 8.0)])      # terraços dos quartos ao pé da ala branca
BANCOS = [((-4.4, -18.8), (-3.2, -18.8), (-3.2, -21.3), (-5.7, -21.3), (-5.7, -20.35), (-4.4, -20.35)),
          ((-15.8, -12.5), (-13.2, -12.5), (-13.2, -13.45), (-16.2, -13.45))]
CUBOS = [((18.95, -9.75), 1.25, .8), ((14.6, -17.25), 2.6, 1.0), ((9.35, -23.8), 2.4, 1.0)]
MU = unit(V["M1"] - V["M2"])

# A aérea está desviada para nordeste ao nível do recinto; a nuvem (escada, trincheira, bancos, tanque) dá o acerto.
ACERTO = np.array([-.55, -.45])


def _ac(g):
    return translate(g, *ACERTO)


PISCINA, TANQUE, DECK, ESC_IN, ESC_OUT, PRACETA, CAM_N, CAM_S, LAJEADO = (_ac(g) for g in (PISCINA, TANQUE, DECK, ESC_IN, ESC_OUT, PRACETA, CAM_N, CAM_S, LAJEADO))
TR_A, TR_B = TR_A + ACERTO - TN * .15, TR_B + ACERTO - TN * .15
RELVA = {k: _ac(g) for k, g in RELVA.items()}
BANCOS = [[tuple(np.array(p) + ACERTO) for p in b] for b in BANCOS]
CUBOS = [(tuple(np.array(p) + ACERTO), a, b) for p, a, b in CUBOS]
PILAR = (-9.9, -17.3)


def sem_merloes(dom):
    """O chão acaba dentro do maciço dos merlões a sul: a face de fora deles recua até 0,9 m da magistral e o chão, que está mais alto
    do que a berma, saía por ela."""
    p = POR["mar_sul"]
    return dom.difference(Polygon([p.A + p.u * s + p.n * t for s, t in ((-.05, 3), (p.L + .6, 3), (p.L + .6, -1.6), (p.L - .5, -2.9), (.35, -2.9), (.35, -1.2), (-.05, -1.1))]))


def classes():
    """Polígonos disjuntos das classes do chão baixo do recinto."""
    dom = CONTORNO.buffer(-.45, join_style="mitre").difference(ALTO.buffer(-.25)).difference(TERRACO.buffer(-.25))
    dom = max(partes(dom), key=lambda p: p.area)
    furos = shapely.union_all([PISCINA, TANQUE, ESC_IN.buffer(.02), GARAGEM.buffer(-.05), _tr(-1.2, 1.2, 0, 17.0)])
    dom = dom.difference(furos)
    c = {"deck": DECK.difference(_tr(-2, 2, -1, 17.6)), "relva": shapely.union_all(list(RELVA.values())).difference(DECK), "lajeado": LAJEADO.union(FAIXA_ALA)}
    c["pavimento_roxo"] = dom
    c = kchao.resolver(c, ordem=["deck", "lajeado", "relva", "pavimento_roxo"], dentro=dom)
    return dom, c


def _tr(t0, t1, s0, s1):
    return Polygon([TR_A + TU * s + TN * t for s, t in ((s0, t0), (s1, t0), (s1, t1), (s0, t1))])


Zr = None


def preparar(dom, edificios):
    """Superfície do chão do recinto: LiDAR alisado a sério (o pátio é plano), sem muros nem casas."""
    global Zr
    ok = terreno.dentro(dom.buffer(-.8).difference(edificios.buffer(1.0))) & (terreno.MDS - terreno.MDT < .25)
    B = np.where(ok, terreno.MDT, 0.0)
    num, den = np.zeros_like(B), np.zeros_like(B)
    for s, w in ((4, 1), (10, .02), (30, .0004)):
        num += w * ndi.gaussian_filter(B, s)
        den += w * ndi.gaussian_filter(ok.astype(float), s)
    Zr = num / np.maximum(den, 1e-12)
    return Zr


def z(x, y):
    return float(terreno.bil(Zr, x, y))


def construir(m, el="recinto"):
    dom, c = classes()
    dom = sem_merloes(dom)
    c = {k: g.intersection(dom) for k, g in c.items()}
    g = m("Chao_recinto", "Recinto", el)
    for nome, (Vv, F) in kchao.malhas_adaptativas(c, terreno.XS, terreno.YS, Zr, dom, tol=.05, nivel_max=4, segmento=3.0, alisar=0).items():
        for f in F:
            g.face(Vv[f], nome, (0, 0, 1))

    lan = m("Chao_lancis", "Recinto", el)

    def lancil(linha, larg=.55, alt=.09, mat="lancil"):
        q = faixa([np.array(p) + ACERTO for p in linha], -larg / 2, larg / 2)
        lan.prisma(q, lambda x, y: z(x, y) - .3, lambda x, y: z(x, y) + alt, mat)
    lancil([(-6.25, 9.7), (-6.3, 6.4), (-6.92, -12.3)])
    lancil([(-3.05, 6.3), (-3.5, -12.2)])
    lancil([(-11.2, -21.45), (-11.8, -49.5)])
    lancil([(-7.95, -21.45), (-8.5, -46.2)])
    for ln in ([(-13.2, -12.5), (-7.2, -12.5)], [(-15.95, -12.9), (-18.6, -19.4)], [(-14.7, -21.35), (-11.5, -21.35)], [(-7.7, -21.4), (-5.7, -21.4)],
               [(-3.35, -16.4), (-3.35, -18.8)]):
        lancil(ln, .28, .08)
    # lancil curvo do pé da rampa da sineira, do muro direito à borda do relvado (V06)
    lancil([(-43.9, -43.9), (-43.35, -44.0), (-42.9, -44.35), (-42.55, -45.0), (-42.35, -46.4)], .3, .12, "capeamento_rampa")
    # o mesmo lancil escuro segue pela borda do relvado, com um degrau baixo (foto 16)
    lancil([(-42.35, -46.4), (-42.0, -47.6), (-39.9, -58.0)], .3, .12, "capeamento_rampa")
    # remate estreito dos relvados junto aos caminhos largos
    for ln in ([(-2.7, 6.2), (20.75, -10.4)], [(20.75, -10.4), (-8.2, -46.15)], [(-11.6, -49.45), (-32.2, -66.5), (-39.9, -58.0)],
               [(20.2, -7.4), (24.4, -10.4), (35.1, 3.3), (30.5, 6.5)]):
        lancil(ln, .14, .05)

    ob = m("Recinto_muretes", "Recinto", el)
    tz = lambda p: z(*p)  # noqa: E731
    for b in BANCOS:
        zz = z(*b[0])
        ob.prisma(Polygon(b), zz - .3, zz + .5, "cantaria")
    for c0, a, b in CUBOS:
        zz = z(*c0)
        ob.prisma(caixa(c0, MU if a > 2 else unit((23, -16)), a, b), zz - .3, zz + .55, "cantaria")
    # escultura triangular da plataforma sul
    zz = z(-10, -55)
    ob.prisma(Polygon([(-10.7, -54.0), (-8.5, -54.2), (-11.2, -56.2)]), zz - .2, plano((-10.7, -54, zz + .9), (-8.5, -54.2, zz + .25), (-11.2, -56.2, zz + .25)), "corten")

    # praceta: pilar metálico sobre base
    zz = z(*PILAR)
    pi = m("Pilar_metalico", "Recinto", el)
    pi.prisma(caixa(PILAR, (1, 0), 2.6, 2.6), zz - .3, zz + .3, "corten")
    pi.prisma(caixa(PILAR, (1, 0), 1.9, 1.9), zz + .3, zz + 1.1, "corten")
    for dx, dy in ((-.28, -.28), (.28, -.28), (.28, .28), (-.28, .28)):
        pi.prisma(caixa((PILAR[0] + dx, PILAR[1] + dy), (1, 0), .3, .3), zz + 1.1, 35.15, "pilar")
    for h in (28.5, 30.5, 32.5, 34.6):
        pi.prisma(caixa(PILAR, (1, 0), .84, .84).difference(caixa(PILAR, (1, 0), .5, .5)), h, h + .18, "pilar", fundo=True)

    # escada vermelha em trincheira
    X0, Y0, X1, Y1 = ESC_IN.buffer(.02, join_style="mitre").bounds
    e = m("Escada_vermelha", "Recinto", el)
    deg = m("Chao_escada_vermelha", "Recinto", el)
    mur = ESC_OUT.difference(ESC_IN)
    mur = mur.difference(Polygon([(X0 - 1, Y0 + .02), (X0 + .03, Y0 + .02), (X0 + .03, Y1 - .02), (X0 - 1, Y1 - .02)]))
    e.prisma(mur, 21.9, 26.8, "cantaria", topo=False)
    e.prisma(mur.buffer(.04, join_style="mitre"), 26.8, 26.95, "capeamento", fundo=True)
    n = 17
    zt = z(X0 - .2, Y0 + 1.2)
    for i in range(n):
        x0 = X0 + i * .62
        deg.prisma(Polygon([(x0, Y0), (x0 + .63, Y0), (x0 + .63, Y1), (x0, Y1)]), 21.9, zt - (i + 1) * (zt - 22.5) / n, "escada_vermelha")
    x0 = X0 + n * .62
    deg.prisma(Polygon([(x0, Y0), (X1, Y0), (X1, Y1), (x0, Y1)]), 21.9, 22.5, "escada_vermelha")
    e.chapa((X1 - .02, Y0 + .02), (X1 - .02, Y1 - .02), ret(.45, 1.85, 22.5, 24.7), "porta_verde", off=.04, esp=.04)

    # trincheira murada
    t = m("Trincheira", "Recinto", el)
    fundo = rampa(TR_A, TR_B, z(*TR_A) - .25, 22.0)
    m("Chao_trincheira", "Recinto", el).tampa(_tr(-1.25, 1.25, -.1, 17.2), fundo, "piso_trincheira")
    for lado in (_tr(-1.95, -1.2, -.3, 17.65), _tr(1.2, 1.95, -.3, 17.65), _tr(-1.2, 1.2, 16.95, 17.65)):
        t.prisma(lado, 21.4, 26.22, "cantaria", topo=False)
    aro = _tr(-1.98, 1.98, -.33, 17.68).difference(_tr(-1.17, 1.17, -1, 16.92))
    t.prisma(aro, 26.22, 26.36, "capeamento", fundo=True)

    # piscina e tanque
    q = m("Piscina", "Recinto", el)
    pf = m("Chao_fundo_piscina", "Recinto", el)
    zd = z(-33, -48) + .02
    for g0, prof in ((PISCINA, 1.5), (TANQUE, .7)):
        zd = max(z(x, y) for x, y in g0.buffer(.5).exterior.coords) + .03
        pf.lados(Polygon(g0.buffer(.4, join_style="mitre").exterior, [g0.exterior]), zd - prof, zd, "revest_piscina", so=lambda c_, n_, g0=g0: g0.exterior.distance(Point(c_)) < .05)
        q.tampa(g0.buffer(.35, join_style="mitre").difference(g0), zd, "lancil")
        q.lados(g0.buffer(.35, join_style="mitre"), zd - .3, zd, "lancil")
        pf.tampa(g0.buffer(.05), zd - prof, "revest_piscina")
        a = m("Agua_piscina" if prof > 1 else "Agua_tanque", "Recinto", el)
        a.tampa(g0, zd - .12, "agua_piscina")
