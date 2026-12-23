"""Pisos altos: plataformas, adarves e rampa da sineira. Cada piso é um maciço de topo plano (ou inclinado) com o
contorno exato; as paredes de suporte são os seus lados."""
from .geo import *  # noqa: F403
from .muralhas import POR
from .planta import CONTORNO, ESCADINHA, POCO, V, faixa

DENTRO = CONTORNO.buffer(-.45, join_style="mitre")   # os pisos entram por baixo do parapeito
L1, L2 = np.array([-18.9, 34.75]), np.array([-33.8, 40.4])   # lancil do baluarte NO

# rampa da sineira: eixo com s para sul e lateral para nascente
RA, RB = np.array([-51.0, -21.5]), np.array([-45.0, -50.0])
RU = unit(RB - RA)
RN = esq(RU)                        # nascente


def r(s, t):
    return RA + RU * s + RN * t


def lat_ox(s, t):
    """Cortina poente: s de V19 para norte, t para dentro."""
    p = POR["cortina_o"]
    return p.A + p.u * s - p.n * t


def corte_n(s, t):
    p = POR["cortina_n"]
    return p.A + p.u * s - p.n * t


ZO = ((0, 31.42), (20, 32.17), (40.6, 33.37))      # perfil medido do adarve poente


def zo(i, dz=0.0):
    (s0, z0), (s1, z1) = ZO[i], ZO[i + 1]
    return rampa(lat_ox(s0, 0), lat_ox(s1, 0), z0 + dz, z1 + dz)


def _zonas():
    Lo, Ln = POR["cortina_o"].L, POR["cortina_n"].L
    z = {}
    z["baluarte_no"] = (Polygon([V["V01"], V["V02"], V["V03"], L1, L2, V["V20"], V["V21"]]), plano((-38, 58, 34.26), (-16, 44, 34.22), (-33, 42, 33.95)))
    # adarve norte até à passagem para o baluarte NE
    z["adarve_n"] = (Polygon([L2, L1, V["V03"], corte_n(Ln + .5, 0), (19.0, 21.6), (17.45, 22.2), (5.7, 26.15), corte_n(24.5, 4.0), corte_n(-14, 3.6), corte_n(-14, 4.6), corte_n(-17.2, 4.6), (-35.6, 37.9), (-36.2, 41.3)]),
                     rampa((-34, 40), (17, 23), 33.45, 34.4))
    z["plataforma_ne"] = (Polygon([V["V04"], V["V05"], V["V06"], V["V07"], V["V07b"], V["V08"], (32.2, 15.1), (31.0, 13.9), (19.6, 17.8), (19.1, 18.6), (17.45, 22.2), (17.05, 23.0)])
                          .difference(pol(POCO).buffer(-.02)).difference(pol(ESCADINHA)), plano((27, 30, 34.55), (56, 30, 34.11), (30, 16, 34.08)))
    for i in (0, 1):
        s0, s1 = ZO[i][0], ZO[i + 1][0]
        z[f"adarve_o{i}"] = (Polygon([lat_ox(s0, 0), lat_ox(s0, 4.1), lat_ox(s1, 4.1), lat_ox(s1, 0)]), zo(i))
    b = Polygon([lat_ox(ZO[2][0], 0), lat_ox(ZO[2][0], 4.1), (-35.6, 37.9), (-36.2, 41.3), V["V20"]])
    z["adarve_no"] = (b, rampa(lat_ox(ZO[2][0], 0), lat_ox(Lo, 0), 33.37, 33.6, True))
    z["plataforma_so"] = (Polygon([V["V16"], V["V17"], V["V18"], V["V19"], lat_ox(0, 4.2), (-41.7, -19.9), r(-1.0, 3.6), r(-1.6, -1.3)]), plano((-55, -15, 31.22), (-43, -5, 31.3), (-50, -20, 31.16)))
    z["rampa_1"] = (Polygon([r(-1.7, -1.3), r(-1.7, 2.9), r(2.5, 2.9), r(2.5, -1.3)]), rampa(r(-1.6, 0), r(2.5, 0), 31.15, 30.24, True))
    z["rampa_2"] = (Polygon([r(2.5, -1.3), r(2.5, 2.9), r(25, 2.9), r(25, -1.3)]), rampa(r(2.5, 0), r(25, 0), 30.24, 25.2))
    return z


# passagem do Portão de Armas (eixo do portão ao arco da casa da guarda), com folga para as paredes da abóbada
_pn = POR["cortina_n"]
# o vão mede-se na nuvem: os pontos do paramento param em s = 17,36 e recomeçam em 19,73 (eixo em 18,54, largura 2,37 na face)
PORTA = _pn.A + _pn.u * 18.54 + _pn.n * .6
EIXO_P = unit(np.array([-10.25, 20.75]) + unit((12.45, -4.4)) * 7.02 - PORTA)
CORREDOR = Polygon([PORTA + EIXO_P * a + esq(EIXO_P) * b for a, b in ((-3, -1.7), (13, -1.7), (13, 1.7), (-3, 1.7))])
ZONAS = _zonas()
ALTO = shapely.union_all([g for g, _ in ZONAS.values()]).intersection(DENTRO)
TERRACO = Polygon([V["V08"], V["V07b"], V["T0"], V["T1"], (34.6, 11.6), (33.3, 12.4), (32.2, 15.1)])


def z_alto(x, y):
    for g, z in ZONAS.values():
        if g.buffer(.05).contains(Point(x, y)):
            return zf(z)(x, y)
    return None


def construir(m):
    p = m("Pisos_plataformas", "Muralhas", "frente_terra")
    s = m("Muralha_interior", "Muralhas", "frente_terra")
    cap = m("Muralha_capeamento_interior", "Muralhas", "frente_terra")
    feito = Polygon()
    for nome, (g, z) in ZONAS.items():
        g = g.intersection(DENTRO).difference(feito)
        feito = feito.union(g)
        fundo = 27.4 if nome == "plataforma_ne" else 24.4
        p.tampa(g, z, "pavimento_roxo")
        if g.intersects(CORREDOR):      # a passagem do Portão de Armas atravessa o maciço
            s.lados(g.difference(CORREDOR), fundo, 31.0, "alvenaria_int")
            s.lados(g, 31.0, z, "alvenaria_int")
        else:
            s.lados(g, fundo, z, "alvenaria_int")

    def murete(g, z0, z1, larg_cap=.05, mat="alvenaria_int", esp=.16):
        g = pol(g)
        s.prisma(g, z0, mais(z1, -esp), mat, topo=False)
        cap.prisma(g.buffer(larg_cap, join_style="mitre"), mais(z1, -esp), z1, "capeamento_rampa" if mat == "alvenaria_rampa" else "capeamento", fundo=True)

    # lancil do baluarte NO, 25 cm acima do adarve
    s.prisma(faixa([L2 + unit(L1 - L2) * .9, L1 - unit(L1 - L2) * .3], -.25, .25), 33.5, 34.32, "capeamento")
    # canto elevado junto à guarita NO, com dois degraus
    e = Polygon([(-41, 56.6), (-36.0, 58.6), (-35.2, 60.6), (-40, 63.5)]).intersection(DENTRO)
    s.prisma(e, 33.9, 35.25, "alvenaria_int", mat_topo="lajeado")
    for i, zt in enumerate((34.95, 34.6)):
        s.prisma(faixa([(-39.0, 57.42), (-36.6, 58.38)], -.35 * (i + 1), .05), 33.9, zt, "cantaria")
    # muretes interiores dos adarves (do lado da Pousada)
    a, b = corte_n(-13.8, 3.35), corte_n(24.4, 3.75)
    murete(Polygon([a, b, corte_n(24.4, 4.65), corte_n(-13.8, 4.25)]), 31, rampa(a, b, 34.42, 34.95))
    # adarve poente: murete do lado do recinto e banqueta encostada ao parapeito
    for i, (s0, s1) in enumerate(((1.0, 20), (20, 39.0))):
        murete(Polygon([lat_ox(s0, 3.6), lat_ox(s1, 3.6 - .15 * i), lat_ox(s1, 4.2 - .15 * i), lat_ox(s0, 4.2)]), 30.4, zo(i, (.4, .5)[i]))
        s.prisma(Polygon([lat_ox(s0 + .4 * (1 - i), 1.1), lat_ox(s1 + 1.0 * i, 1.1), lat_ox(s1 + 1.0 * i, 1.8), lat_ox(s0 + .4 * (1 - i), 1.8)]), 30.5,
                 zo(i, .78 if i else .76), "alvenaria_int", mat_topo="lajeado")
    # murete nascente da plataforma SO, contra a ala branca
    murete(Polygon([lat_ox(1.2, 3.55), lat_ox(1.2, 4.2), (-40.95, -18.75), (-41.6, -18.75)]), 30.4, 31.75)
    # parapeitos interiores do baluarte NE: gola sobre o terraço e parede sul sobre a Casa
    G0, G1 = np.array([32.2, 14.9]), V["V08"]
    gl = float(np.linalg.norm(G1 - G0))
    notch = [ret(gl - b, gl - a, 34.15, 36) for a, b in ((4, 4.6), (8.4, 9.3), (12.8, 13.7))]
    s.chapa(G0, G1, ret(0, gl, 28, 34.77), "reboco_gola", esp=1.0, vaos=notch, tras=True)
    gu, gn = unit(G1 - G0), dir_(unit(G1 - G0))
    fim = 0.0
    for a, b in sorted((gl - y, gl - x) for x, y in ((4, 4.6), (8.4, 9.3), (12.8, 13.7))) + [(gl + .05, 0)]:
        cap.prisma(Polygon([G0 + gu * k + gn * o for k, o in ((fim, .05), (a, .05), (a, -1.05), (fim, -1.05))]), 34.75, 34.95, "capeamento", fundo=True)
        fim = b
    murete(faixa([V["V07b"], V["V08"]], 0.02, -1.0), 28, 34.95, mat="reboco_gola")
    # porta em arco da gola, no canto junto à Casa (foto 40)
    s.chapa(G0, G1, arco(3.6, 5.2, 28.0, 31.1, 12), "cantaria", off=.1, esp=.1, vaos=[arco(3.85, 4.95, 28.0, 30.85, 12)])
    s.chapa(G0, G1, arco(3.8, 5.0, 28.0, 30.9, 12), "vao_escuro", off=.015)
    sul = Polygon([(19.1, 18.55), (18.9, 17.6), (31.3, 13.2), (32.75, 14.9), (32.2, 15.6), (31.0, 14.35)])
    murete(sul, 29.6, 34.9, mat="alvenaria_int")
    # escadinha semicircular: desce de poente para nascente e passa por baixo da gola até à porta em arco
    esc = pol(ESCADINHA)
    s.lados(esc.buffer(.5).difference(esc), 31.5, 34.0, "alvenaria_int", so=lambda q, n: esc.exterior.distance(Point(q)) < .05)
    murete(Polygon(esc.buffer(.42).exterior, [esc.exterior]).difference(Polygon([(30, 17.9), (32.4, 17.9), (32.4, 19.6), (30, 19.6)])), 33.6, 34.55, .02, esp=.12)
    for i in range(6):
        x0 = 32.3 + .38 * i
        s.prisma(esc.intersection(shapely.box(x0, 17, x0 + .385 if i < 5 else 36, 20)), 31.0, 33.85 - .28 * i, "cantaria")
    # poço triangular: paredes e bordo com capeamento
    poc = pol(POCO)
    s.lados(poc.buffer(.85).difference(poc), 27.6, 34.95, "alvenaria_int")
    cap.prisma(poc.buffer(.88).difference(poc.buffer(-.04)), 34.75, 34.95, "capeamento", fundo=True)
    s.tampa(poc.buffer(.3), 27.8, "lajeado")

    # rampa da sineira, com as cotas da nuvem: banqueta em degrau encostada ao parapeito, murete direito e degrau na base
    zs = rampa(r(.7, 0), r(27.7, 0), 30.95, 25.68)
    s.prisma(Polygon([r(.2, -.8), r(.2, .27), r(27.3, .27), r(27.3, -.8)]), 24.4, zs, "alvenaria_rampa", mat_topo="capeamento_rampa")
    s.prisma(Polygon([r(27.3, -.95), r(27.3, .27), r(27.75, .27), r(27.75, -.95)]), 24.4, 25.42, "alvenaria_rampa", mat_topo="capeamento_rampa")
    murete(Polygon([r(.4, 2.5), r(.4, 3.42), r(24.1, 3.42), r(24.1, 2.5)]), 24.4, rampa(r(2.2, 0), r(23.2, 0), 30.92, 25.78), .02, mat="alvenaria_rampa")
    murete(Polygon([(-48.3, -20.1), (-41.6, -18.9), (-41.6, -20.0), (-48.1, -21.1)]), 24.4, 31.45, mat="alvenaria_rampa")

    # terraço relvado exterior do baluarte NE
    t = m("Chao_terraco_ne", "Muralhas", "muralha_mar")
    T = TERRACO.buffer(.15, join_style="mitre").difference(LineString([V["T0"], V["T1"]]).buffer(.45, cap_style="square"))
    verde = Polygon([(47.7, 26.6), (51.2, 23.3), (37.9, 11.6), (37.2, 17.6)])
    zt = rampa((48, 25), (36, 11), 28.9, 28.3)
    t.prisma(T.intersection(verde), 24.5, zt, "alvenaria_mar", mat_topo="relva")
    t.prisma(T.difference(verde), 24.5, mais(zt, -.03), "alvenaria_mar", mat_topo="lajeado")
    # escada do terraço para o recinto, com muretes
    a, b = np.array([34.0, 12.0]), np.array([32.3, 9.6])
    u, w = unit(b - a), dir_(unit(b - a))
    for i in range(9):
        q = a + u * i * .33
        t.prisma([q - w * .95, q + u * .34 - w * .95, q + u * .34 + w * .95, q + w * .95], 26.0, 28.2 - .19 * i, "cantaria")
    for lado in (-1.15, 1.15):
        t.prisma(faixa([a + w * lado, a + w * lado + u * 3.0], -.2, .2), 26.0, rampa(a, a + u * 3, 28.75, 27.1), "cantaria")
