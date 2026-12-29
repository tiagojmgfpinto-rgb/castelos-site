"""Torre pentagonal a sudeste, plataforma do cunhal noroeste e a ruína do arranque da muralha da vila ao lado dela.
Medidas em dados/fotogrametria.json (f_pentagonal, f_plataforma_NO); fotografias 49, 51, 55, 56, 64, 65 e drone 09, 14."""
import numpy as np
import shapely

from .comum import MED, Malha, Quadro, degrau, fbm3, unit
from .macicos import JUNTA, bordo, ccw, entulho, lado, lajeado, mureta, superficie, tom_pedra
from .pedra import MATERIAIS, Tons
from .soltas import laje, tufo

P = MED["f_pentagonal"]
N = MED["f_plataforma_NO"]
TERRA = np.array([0.575, 0.53, 0.47])
LAJE = np.array([0.66, 0.625, 0.57])
DOURADA = (0.80, 0.715, 0.60)                 # silharia da face E ao sol (55 e 56)
RUINA = [(-31.6, 23.0), (-26.4, 22.6), (-25.4, 24.9), (-29.6, 27.4), (-31.6, 26.8)]
CINZA = (0.735, 0.705, 0.66)


def _terra(V, d):
    n = fbm3(V[:, 0], V[:, 1], 3.0, 1.1, 950)
    seca = np.array([0.52, 0.495, 0.395])
    g = np.clip((fbm3(V[:, 0], V[:, 1], 7.0, 0.8, 951) - 0.55) * 5, 0, 0.7)[:, None]
    return (TERRA * (1 - g) + seca * g) * (0.84 + 0.32 * n)[:, None]


class Topos:
    """Cota do chão da torre: plano na laje, a subir ou descer sem degrau até ao adarve da cerca."""

    def __init__(self, cerca, laje_z, corpo_cerca, rampa=1.6):
        self.c, self.z, self.corpo, self.rampa = cerca, laje_z, corpo_cerca, rampa

    def __call__(self, x, y):
        ponto = shapely.Point(x, y)
        d = self.corpo.distance(ponto)
        f = self.c.f
        za = self.c.topo(float(f.azs(f.q.de_xy((x, y)))), 2)
        if d == 0:                                           # por baixo do caminho da cerca: mergulha, e a junta fica tapada
            return za + 0.02 - 0.30 * float(degrau(self.corpo.exterior.distance(ponto), 0.05, 0.40))
        return za + 0.02 + (self.z - za - 0.02) * float(degrau(d, 0.0, self.rampa))


def _miolo(pol, corpo):
    """O chão de uma torre: a planta dela fora da cerca, mais uma aba de 0,4 m por baixo do caminho."""
    g = pol.difference(corpo).buffer(0)
    g = max(getattr(g, "geoms", [g]), key=lambda k: k.area)
    return g.buffer(0.40).intersection(pol.union(corpo)).intersection(pol.buffer(-0.02).union(corpo)).buffer(0)


def _chao(cota, a, b, zmax):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = unit(b - a)
    n = np.array([t[1], -t[0]])
    return lambda s: min(float(cota(*(a + t * s + n * 0.3))), zmax) - 0.15


def _pentagonal(m, r, cota, cerca, corpo):
    T = Tons(DOURADA, desvio=0.07, mancha=0.15, semente=131, liquen=0.22, velho=0.18,
             paleta=[((1, 1, 1), 5), ((1.03, 0.99, 0.92), 3), ((0.97, 0.985, 1.03), 2), ((1.04, 0.97, 0.92), 1)])
    Tn = Tons((0.655, 0.635, 0.605), desvio=0.075, mancha=0.18, semente=133, liquen=0.55, velho=0.45)
    no, ne, se, sc = (np.array(P["cunhais"][k], float) for k in ("NO", "NE", "SE", "S_junto_cerca"))
    pol = shapely.Polygon([sc, se, ne, no])
    zl = P["laje"]
    ts, te, tn = unit(se - sc), unit(ne - se), unit(no - ne)
    ds, de = np.array([-ts[1], ts[0]]), np.array([-te[1], te[0]])
    pe, ps, pn = P["parapeito_E"], P["parapeito_S"], P["parapeito_N"]
    ch = P["chao_fora"]
    # os três panos, com silhares grandes e regulares; o S acaba em ruína junto à cerca
    s_ini = float(np.linalg.norm(np.array([24.4, -16.6]) - sc))
    zs_topo = lambda s: zl if s > s_ini else 195.35 if s < 0.35 else 195.85   # noqa: E731
    k = dict(fiada=(0.36, 0.42), comp=(0.55, 1.05), z0=187.2)
    lado(m, r, T, sc, se, _chao(cota, sc, se, ch["S"] + 0.4), zs_topo, sem=140, ancoras=(zl,), **k)
    lado(m, r, T, se, ne, _chao(cota, se, ne, ch["E"] + 0.4), zl, sem=140, ancoras=(zl,), **k)
    lado(m, r, Tn, ne, no, _chao(cota, ne, no, ch["N"] + 0.4), zl, sem=140, ancoras=(zl,), **k)
    # parapeito nascente: a fiada de cima em três troços, com falhas a um e a dois terços
    L = float(np.linalg.norm(ne - se))
    zb = pe["banqueta_dentro"]["cota"]
    mureta(m, r, T, se, ne, pe["espessura"], [zl, zb], comp=(0.6, 1.1))
    mureta(m, r, T, se, ne, pe["espessura"], [zb, pe["topo"]], comp=(0.7, 1.15), vaos=[(L / 3 - 0.09, L / 3 + 0.09), (2 * L / 3 - 0.07, 2 * L / 3 + 0.07)])
    # parapeito S (menos o cunhal) e N
    a, b = sc + ts * s_ini, se - ts * pe["espessura"]
    mureta(m, r, T, a, b, ps["espessura"], [zl, zb, ps["topo"]], comp=(0.5, 1.0))
    a, b = ne + tn * pe["espessura"], no - tn * 0.75
    mureta(m, r, Tn, a, b, pn["espessura"], [zl, pn["topo"]], comp=(0.6, 1.1))
    mureta(m, r, Tn, b, no, pn["espessura"], [zl, 196.6], comp=(0.7, 0.8))
    # banquetas por dentro
    e = pe["espessura"] + 0.01
    w = pe["banqueta_dentro"]["largura"]
    mureta(m, r, T, se + de * e + te * (ps["espessura"] + 0.05), ne + de * e - te * (pn["espessura"] + 0.05), w, [zl - 0.1, zb], comp=(0.7, 1.3))
    q = Quadro(sc, se)
    s0, s1 = (float((np.array([x, sc[1] + (se - sc)[1] * (x - sc[0]) / (se - sc)[0]]) - sc) @ ts) for x in (ps["banqueta"]["de_x"], ps["banqueta"]["ate_x"]))
    s1 = min(s1, q.L - e - w - 0.02)
    es = ps["espessura"] + 0.01
    mureta(m, r, T, sc + ts * s0 + ds * es, sc + ts * s1 + ds * es, ps["banqueta"]["largura"], [zl - 0.1, zb], comp=(0.6, 1.1))
    # chão de terra até ao adarve
    z = Topos(cerca, zl, corpo)
    def zc(x, y):
        s = float((np.array([x, y]) - sc) @ ts)
        d = float((np.array([x, y]) - sc) @ ds)
        return min(z(x, y), zs_topo(s) + 0.45 * max(d, 0)) if s < s_ini else z(x, y)
    miolo = pol.difference(corpo).buffer(0)
    miolo = max(getattr(miolo, "geoms", [miolo]), key=lambda g: g.area)
    superficie(m, _miolo(pol, corpo), zc, _terra, passo=0.35, ruido=0.05, semente=11)
    livre = miolo.buffer(-1.25)
    entulho(m, r, livre, zc, 0.9, (0.08, 0.24), tom_pedra, (0.25, 0.5))
    canto = shapely.Polygon([sc, sc + ts * 1.4, sc + ts * 1.2 + ds * 2.2, sc + ds * 2.6 - ts * 0.4]).intersection(miolo).buffer(0)
    if canto.area > 0.3:                                     # a ruína do canto SO: pedras grandes soltas (drone 14)
        entulho(m, r, canto, zc, 4.0, (0.20, 0.42), tom_pedra, (0.35, 0.6))
    for _ in range(26):
        x, y = r.uniform(*miolo.bounds[::2]), r.uniform(*miolo.bounds[1::2])
        if miolo.buffer(-0.7).contains(shapely.Point(x, y)):
            tufo(m, r, [x, y, zc(x, y)], r.uniform(0.05, 0.16), seca=0.6)
    return {"laje": zl, "parapeito": pe["topo"]}


def _nucleo(m, pol, z0, z1):
    """Miolo escuro de um bloco de pedras: o que se vê pelas juntas."""
    c = ccw(np.array(pol.exterior.coords)[:-1])
    for i in range(len(c)):
        a, b = c[i], c[(i + 1) % len(c)]
        t = unit(b - a)
        X = np.array([[*a, z0], [*b, z0], [*b, z1], [*a, z1]])
        m.juntar(X, (t[1], -t[0], 0), np.zeros((4, 2)), JUNTA, [(0, 1, 2, 3)], "junta")


def _macico(m, r, T, pts, z0, z1, fora=()):
    """Bloco de parapeito (merlão largo) de contorno convexo: duas fiadas à volta e lajes por cima. fora: índices dos
    lados rentes ao pano da torre."""
    c = np.asarray(pts, float)
    pol = shapely.Polygon(c)
    assert pol.exterior.is_ccw, "contorno no sentido dos ponteiros"
    for i in range(len(c)):
        a, b = c[i], c[(i + 1) % len(c)]
        if np.linalg.norm(b - a) < 0.1:
            continue
        k = 0.0 if i in fora else 0.05                     # por dentro a primeira fiada arranca do chão de terra
        mureta(m, r, T, a, b, 0.05, [z0 - k, (z0 + z1) / 2 + 0.02, z1], comp=(0.55, 1.1))
    _nucleo(m, pol.buffer(-0.035, join_style="mitre"), z0 - 0.1, z1 - 0.03)
    comprido = max(range(len(c)), key=lambda i: np.linalg.norm(c[(i + 1) % len(c)] - c[i]))
    lajeado(m, r, pol.buffer(-0.052, join_style="mitre"), lambda x, y: z1 - 0.008, LAJE, comp=(0.7, 1.3), larg=(0.40, 0.55),
            eixo=c[(comprido + 1) % len(c)] - c[comprido], mat="granito_liquen")


def _ate(corpo, p, t, folga=0.10):
    """O ponto p levado na direção t até entrar `folga` no corpo da cerca."""
    for k in np.arange(0, 3, 0.05):
        q = p + t * k
        if corpo.contains(shapely.Point(q)):
            return q + t * folga
    return p


def _plataforma(m, r, cota, cerca, corpo):
    T = Tons(CINZA, desvio=0.075, mancha=0.18, semente=151, liquen=0.55, velho=0.40)
    pl = N["planta_topo_fora"]
    no, ne, so, se = (np.array(pl[k], float) for k in ("NO", "NE", "SO", "SE"))
    # a face da cerca não toca nos cantos medidos do topo: os lados N e S seguem até entrarem nela
    se, ne = (_ate(corpo, p, unit(p - q)) for p, q in ((se, so), (ne, no)))
    pol = shapely.Polygon([so, se, ne, no])
    zl = N["laje"]
    z = Topos(cerca, zl, corpo, 0.7)
    fins = [np.array([-24.6, 17.7]), np.array(pl["NE"], float), None]          # onde os parapeitos S e N acabam do lado da cerca
    for i, (a, b) in enumerate(((so, se), (ne, no), (no, so))):
        t = unit(b - a)
        d = np.array([-t[1], t[0]]) * 0.05                   # o pano acaba ao nível do chão, também onde este desce para o adarve
        sf = None if fins[i] is None else float((fins[i] - a) @ t)

        def topo(s, a=a, t=t, d=d, i=i, sf=sf):
            if sf is None or (s < sf + 0.4 if i == 0 else s > sf - 0.4):
                return zl
            return min(zl, z(*(a + t * s + d)) + 0.02)
        lado(m, r, T, a, b, _chao(cota, a, b, 999.0), topo, fiada=(0.33, 0.42), comp=(0.5, 1.0), sem=150, ancoras=(zl,))
    # parapeito poente: três merlões largos separados por duas ameias em cunha (0,15 m fora, 0,5 m dentro)
    O, S_, NN = N["parapeito_O"], N["parapeito_S"], N["parapeito_N"]
    t = unit(so - no)
    d = np.array([-t[1], t[0]])                              # para dentro
    L, e = float(np.linalg.norm(so - no)), O["espessura"]
    cortes = sorted(float((np.array(p) - no) @ t) for p in O["ameias"])
    ini = [0.0, *cortes]
    fim = [*cortes, L]
    for j, (s0, s1) in enumerate(zip(ini, fim)):
        f0, g0 = (0.0, 0.0) if j == 0 else (0.075, 0.25)
        f1, g1 = (0.0, 0.0) if j == 2 else (0.075, 0.25)
        pts = [no + t * (s0 + f0), no + t * (s1 - f1), no + t * (s1 - g1) + d * e, no + t * (s0 + g0) + d * e]
        _macico(m, r, T, pts, zl, O["topo"] + r.uniform(-0.03, 0.03), fora=(0, 3) if j == 0 else (0, 1) if j == 2 else (0,))
    # parapeito norte, com uma ameia, a começar no cunhal do poente
    t = unit(no - ne)
    d = np.array([-t[1], t[0]])
    L, e = float(np.linalg.norm(no - ne)), NN["espessura"]
    am = float((np.array(NN["ameia"]) - ne) @ t)
    ini = float((np.array(pl["NE"]) - ne) @ t)              # o parapeito acaba no canto medido
    for s0, s1, g0, g1, f0, f1 in ((ini, am, 0, 0.25, 0, 0.075), (am, L - O["espessura"] - 0.01, 0.25, 0, 0.075, 0)):
        pts = [ne + t * (s0 + f0), ne + t * (s1 - f1), ne + t * (s1 - g1) + d * e, ne + t * (s0 + g0) + d * e]
        _macico(m, r, T, pts, zl, NN["topo"] + r.uniform(-0.03, 0.03), fora=(0,))
    # parapeito sul: bloco curto e partido, com a falha no canto de dentro (drone 14)
    t = unit(se - so)
    d = np.array([-t[1], t[0]])
    a0, a1 = O["espessura"] + 0.02, float((np.array([-24.6, 17.7]) - so) @ t)
    zs = S_["topo"]
    _macico(m, r, T, [so + t * a0, so + t * a1, so + t * a1 + d * 0.5, so + t * a0 + d * 0.5], zl, zs, fora=(0,))
    _macico(m, r, T, [so + t * (a0 + 0.8) + d * 0.51, so + t * (a1 - 0.45) + d * 0.51, so + t * (a1 - 0.75) + d * 1.0, so + t * (a0 + 0.8) + d * 1.0], zl, zs - 0.12)
    # chão de terra (os degraus de laje para o adarve são os da cerca, nas mesmas cotas)
    miolo = pol.difference(corpo).buffer(0)
    miolo = max(getattr(miolo, "geoms", [miolo]), key=lambda g: g.area)
    superficie(m, _miolo(pol, corpo), z, _terra, passo=0.35, ruido=0.04, semente=12)
    for _ in range(30):
        x, y = r.uniform(*miolo.bounds[::2]), r.uniform(*miolo.bounds[1::2])
        if miolo.buffer(-1.0).contains(shapely.Point(x, y)):
            tufo(m, r, [x, y, z(x, y)], r.uniform(0.04, 0.12), seca=0.6)
    entulho(m, r, miolo.buffer(-1.1), z, 0.35, (0.08, 0.2), tom_pedra, (0.25, 0.5))
    return {"laje": zl, "parapeito": O["topo"], "ameias": 3}


def _ruina(m, r, cota, cerca, corpo):
    """O pico em ruína onde a muralha da vila arranca, por trás da plataforma (49, 51, 64, 65)."""
    T = Tons(CINZA, desvio=0.08, mancha=0.18, semente=171, liquen=0.55, velho=0.5)
    R = N["ruina_vizinha"]
    pico = np.array(R["centro"])
    plat = shapely.Polygon([N["planta_topo_fora"][k] for k in ("SO", "SE", "NE", "NO")])
    pol = shapely.Polygon(RUINA).difference(plat.buffer(0.02)).buffer(0)
    pol = max(getattr(pol, "geoms", [pol]), key=lambda g: g.area)

    def z(x, y):
        d = float(np.hypot(x - pico[0], y - pico[1]))
        quebra = 0.7 * (fbm3(x, y, 0.0, 0.9, 172) - 0.5)
        return max(193.1, R["topo"] - 0.35 * max(d - 0.6, 0) - 0.9 * max(pico[0] - x - 0.3, 0)) + quebra * min(d, 1.0)
    c = ccw(np.array(pol.exterior.coords)[:-1])
    for i in range(len(c)):
        a, b = c[i], c[(i + 1) % len(c)]
        if np.linalg.norm(b - a) < 0.2:
            continue
        t = unit(b - a)
        n = np.array([t[1], -t[0]])
        if plat.buffer(0.1).contains(shapely.Point(*((a + b) / 2 + n * 0.05))):
            continue
        lado(m, r, T, a, b, _chao(cota, a, b, 999.0), lambda s, a=a, t=t, n=n: z(*(a + t * s - n * 0.02)), sem=175 + i)
        bordo(m, r, a, b, lambda x, y: z(x, y) - 0.10, tom_pedra, alt=(0.10, 0.22), falta=0.15)
    borda = pol.exterior
    superficie(m, pol, lambda x, y: z(x, y) - 0.20 * (1 - float(degrau(borda.distance(shapely.Point(x, y)), 0.0, 0.35))), _terra, passo=0.3, ruido=0.10, semente=13)
    entulho(m, r, pol, z, 2.6, (0.16, 0.42), tom_pedra, (0.4, 0.8))


def torres_cerca(cota, cerca, MATS, pai):
    corpo = cerca.planta()
    m = Malha(MATERIAIS)
    r = np.random.default_rng(1300)
    med = {"torre_se": _pentagonal(m, r, cota, cerca, corpo), "plataforma_no": _plataforma(m, r, cota, cerca, corpo)}
    _ruina(m, r, cota, cerca, corpo)
    m.objeto("torres_cerca", MATS, "torres_cerca", pai)
    return med
