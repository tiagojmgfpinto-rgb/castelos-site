"""Bateria baixa: terrapleno lajeado, parapeito em seis blocos com canhoneiras, muro a norte e plataforma da ponta."""
from scipy.interpolate import splev, splprep

from .geo import *  # noqa: F403
from .muralhas import POR
from .planta import V

FORA = Polygon([(-52.3, -63.5), (-52.35, -96.5), (-52.9, -107.2), (-37.3, -108.0), (-36.6, -106.2), (-32.4, -98.0), (-30.0, -94.5), (-28.5, -90.9),
                (-24.1, -82.4), (-19.9, -75.1), (-19.6, -71.8), (-19.75, -62.4), V["V14"] + (1.0, 1.5), (-45.0, -76.5), (-45.5, -63.5)])


def _suave(pts, n=14):
    """Curva lisa pelos pontos medidos na nuvem."""
    p = np.array(pts, float)
    t, _ = splprep(p.T, s=0, k=min(3, len(p) - 1))
    return [tuple(q) for q in np.array(splev(np.linspace(0, 1, n), t)).T]


# face de dentro de cada bloco: côncava e lisa (item 8 do ponto de controlo)
FACE = {
    "W1": _suave([(-50.8, -80.1), (-49.6, -80.9), (-48.9, -82.2), (-48.75, -84.5), (-48.7, -86.8)]),
    "W2": _suave([(-49.0, -87.7), (-48.3, -90.0), (-47.0, -92.4), (-45.2, -95.0)]),
    "S1": _suave([(-44.8, -95.6), (-43.2, -97.6), (-41.2, -99.0)], 8),
    "S2": _suave([(-40.2, -99.0), (-38.3, -98.7), (-36.6, -97.3), (-34.8, -94.8)]),
    "E1": _suave([(-34.5, -93.9), (-33.2, -91.3), (-31.4, -88.0)], 8),
}
BLOCOS = {
    "W1": [*FACE["W1"], (-52.35, -85.3), (-52.35, -80.05)],
    "W2": [*FACE["W2"], (-50.0, -96.5), (-52.35, -94.5), (-52.35, -88.4)],
    "S1": [*FACE["S1"], (-42.9, -103.2), (-45.3, -102.1), (-47.5, -100.0), (-46.2, -97.3)],
    "S2": [*FACE["S2"], (-32.4, -98.0), (-33.3, -99.8), (-37.0, -106.2), (-40.0, -105.3)],
    "E1": [*FACE["E1"], (-28.5, -90.9), (-30.0, -94.5)],
    "E0": [(-22.7, -71.8), (-19.6, -71.8), (-19.9, -75.1), (-24.1, -82.4), (-27.0, -88.0), (-31.0, -87.3), (-24.8, -76.5)],
}
# interior do parapeito (contorno liso de um lado ao outro)
MIOLO = Polygon([*FACE["W1"], *FACE["W2"], *FACE["S1"], *FACE["S2"], *FACE["E1"], (-31.0, -87.3), (-24.8, -76.5), (-22.7, -71.8),
                 (-20.7, -71.8), (-20.7, -62.0), V["V14"] + (.8, 1.6), (-44.0, -76.5), (-44.2, -80.5)])
EIXO = np.array([-41.0, -88.0])


def topo(x, y):
    """Os blocos caem para fora: 15,9 na aresta de dentro, 15,3 na de fora."""
    d = max(0.0, MIOLO.distance(Point(x, y)))
    return 15.9 - min(d, 4.5) * .14


def construir(m):
    el = "bateria_baixa"
    c = m("Bateria_corpo", "Bateria", el)
    p = m("Bateria_parapeito", "Bateria", el, True)
    ch = m("Chao_bateria", "Bateria", el)
    # paramentos exteriores com ligeiro talude, do parapeito à rocha
    fo = shapely.geometry.polygon.orient(FORA, -1.0)     # ponteiros: exterior à esquerda
    a = np.array(fo.exterior.coords)[:-1]
    n = len(a)
    k, zt, zb = .1, 12.6, -1.8
    pe = []
    for i in range(n):
        u, w = unit(a[i] - a[i - 1]), unit(a[(i + 1) % n] - a[i])
        q = a[i - 1] + esq(u) * k * (zt - zb), a[i] + esq(w) * k * (zt - zb)
        pe.append(cruz(q[0], q[0] + u, q[1], q[1] + w) if abs(u[0] * w[1] - u[1] * w[0]) > .03 else a[i] + esq(u) * k * (zt - zb))
    norte = Polygon([V["V13"], V["V12"], (-10, -50), (-46.5, -50), (-46.5, -63)] + [V["V14"]]).buffer(.6)
    for i in range(n):
        j = (i + 1) % n
        meio = Point(*(a[i] + a[j]) / 2)
        if norte.contains(meio):
            continue
        u = unit(a[j] - a[i])
        c.face([(*a[i], zt), (*a[j], zt), (*pe[j], zb), (*pe[i], zb)], "bateria", (*esq(u), k))
    # parapeito: blocos e soleiras das canhoneiras
    blocos = {q: pol(b) for q, b in BLOCOS.items()}
    uni = shapely.union_all(list(blocos.values()))
    for b in blocos.values():
        dentro_ = lambda q, n: MIOLO.distance(Point(q[0] + n[0] * .08, q[1] + n[1] * .08)) < .02  # noqa: E731   faces de dentro: reboco liso e escuro
        p.lados(b, 12.0, topo, "bateria_int", so=dentro_)
        p.lados(b, 12.0, topo, "bateria", so=lambda q, n: not dentro_(q, n))
        p.tampa(b, topo, "capeamento")
    # canhoneiras: o espaço entre blocos seguidos
    for x, y in (("W1", "W2"), ("W2", "S1"), ("S1", "S2"), ("S2", "E1"), ("E1", "E0")):
        g = blocos[x].union(blocos[y]).convex_hull.difference(uni).difference(MIOLO).intersection(FORA)
        g = max(partes(g), key=lambda q: q.area)
        p.prisma(g.buffer(.02), 12.0, 13.1, "bateria", mat_topo="laje_bateria")
    # murete nascente a norte e guarda poente
    p.prisma(Polygon([(-20.65, -62.2), (-19.75, -62.2), (-19.65, -71.85), (-20.65, -71.85)]), 12, 15.4, "bateria", mat_topo="capeamento")
    p.prisma(Polygon([(-52.3, -63.5), (-51.0, -63.5), (-50.9, -80.1), (-52.35, -80.05)]), 12, 15.2, "bateria", mat_topo="capeamento")
    # muro transversal a norte (foto 50; no LiDAR está em y = -63) e os dois cotos da passagem para o terrapleno
    p.prisma(faixa([(-52.2, -63.9), (-45.6, -63.0)], -.35, .35), 11, 15.35, "bateria_int", mat_topo="capeamento")
    p.prisma(faixa([(-48.75, -81.9), (-46.4, -82.25)], -.3, .3), 12, 15.0, "bateria_int", mat_topo="capeamento")
    p.prisma(faixa([(-44.7, -80.6), (-41.8, -79.9)], -.3, .3), 12, 15.0, "bateria_int", mat_topo="capeamento")
    # chão: terrapleno nascente, terraço poente, plataforma da ponta e zona rebaixada
    oeste = Polygon([(-51.2, -63.76), (-51.2, -80.1), (-50.3, -80.2), (-48.7, -82.0), (-46.4, -82.3), (-44.6, -80.6), (-41.4, -79.9), (-42.0, -76.3), (-44.5, -62.85)])
    ch.prisma(oeste, 11.5, 13.9, "bateria", mat_topo="laje_bateria")
    leste = MIOLO.buffer(.3, join_style="mitre").union(Polygon([(-19.9, -62.3), V["V13"], V["V13"] + (-1, 3), V["V14"] + (.5, 2.2), (-22, -72), (-19.9, -71.8)]).buffer(0)).difference(oeste)
    ch.prisma(leste, 11.0, 12.9, "bateria", mat_topo="laje_bateria")
    ponta = Polygon([(-52.9, -103.4), (-45.4, -102.0), (-42.9, -103.1), (-40, -105.2), (-37.0, -106.1), (-36.65, -106.2), (-37.3, -108.0), (-52.9, -107.2)])
    ch.prisma(ponta, 9.0, 13.0, "bateria", mat_topo="laje_bateria")
    baixo = Polygon([(-52.3, -94.4), (-50.0, -96.4), (-45.2, -94.9), (-44.7, -95.7), (-46.2, -97.3), (-47.5, -100.0), (-45.3, -102.1), (-52.5, -103.5)])
    ch.prisma(baixo.buffer(.05), 9.0, 11.5, "bateria", mat_topo="laje_bateria")
    p.prisma(Polygon([(-52.9, -103.4), (-52.35, -94.5), (-51.7, -94.5), (-52.1, -103.4)]), 10, 12.75, "bateria", mat_topo="capeamento")
    ch.tampa(FORA.buffer(-.2), 11.0, "laje_bateria")       # fundo de segurança (nenhum raio passa)
