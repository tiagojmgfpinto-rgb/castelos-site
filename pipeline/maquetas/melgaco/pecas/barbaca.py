"""Entrada sul e barbacã: dois muros espessos de silharia com o topo em ruína, as duas câmaras abobadadas lado a lado, o
bloco nascente que engrossa a cerca, o pátio lajeado e as três lajes que sobem para o castelo. Medidas em
dados/fotogrametria.json (h_barbaca); fotografias 43 a 48 e drone 14."""
import numpy as np
import shapely

from .cerca import az_de
from .comum import MED, Malha, Quadro, fbm3, unit
from .macicos import ccw, lado, lajeado, saia, superficie, tom_pedra
from .pedra import MATERIAIS, MEDIA, METROS, Tons, _pol_plano, aduelas, arco, forro
from .soltas import enterradas, laje, tufo

B = MED["h_barbaca"]
COR = (0.76, 0.735, 0.70)
CLARA = np.array([0.80, 0.765, 0.71])          # lajes lisas do pátio
Z_PATIO = B["patio"]["cota"]
TERRA = np.array([0.52, 0.48, 0.42])


def _tom(r):
    """Pedra do topo em ruína: cinzento-acastanhada, umas com musgo."""
    c = np.array([0.62, 0.595, 0.56]) / MEDIA * r.uniform(0.70, 1.14)
    if r.random() < 0.22:
        f = r.uniform(0.25, 0.55)
        c = c * (1 - f) + np.array([0.37, 0.345, 0.27]) / MEDIA * f
    return c


def _cotas_lajeado(x, y):
    """O pátio é plano até x -0,3 e sai para nascente por dois degraus baixos e uma rampa suave, até 186,95."""
    if x < -0.3:
        return Z_PATIO
    if x < 0.1:
        return Z_PATIO - 0.17
    return float(np.interp(x, [0.1, 1.0, 3.5], [Z_PATIO - 0.34, 187.10, 186.95]))


def barbaca(cota, cerca, MATS, pai):
    m = Malha(MATERIAIS)
    r = np.random.default_rng(909)
    T = Tons(COR, desvio=0.075, mancha=0.18, semente=95, liquen=0.62, velho=0.45)
    dentro_cerca = cerca.planta().buffer(-0.15)
    # o braço poente encosta à cerca: o entulho dos dois é contínuo (drone 14 e V10)
    ligacao = shapely.Polygon([(-5.35, -29.0), B["passagem_cerca"]["face_O"][1], (-4.6, -26.6), (-8.2, -26.0), (-8.4, -27.6), (-8.6, -29.0)])
    corpo = shapely.union_all([shapely.Polygon(B["muro_O"]["contorno"]), shapely.Polygon(B["muro_S"]["contorno"]), ligacao]).buffer(0.001)
    corpo = shapely.Polygon(shapely.simplify(corpo, 0.02).exterior)
    cr = B["muro_S"]
    crista = shapely.LineString([(-8.5, -34), (-4.8, -36.7), (-1.4, -37.2), (-0.8, -36.4), (1.0, -35.5)])

    def topo(x, y):
        p = shapely.Point(x, y)
        n = 0.30 * (fbm3(x, y, 0.0, 1.5, 611) - 0.5)
        if x > -0.5:                                          # a ponta nascente desce por degraus de fiada
            z = 190.30 if x < 0.25 else 189.95 if x < 1.0 else 189.60 if x < 2.0 else 189.40
            return z if x < 1.5 else float(np.interp(y, [-36.0, -34.7], [188.5, z]))      # e a ponta sudeste cai para a rua
        if p.distance(crista) < 0.95:
            return cr["topo_fora"] - 0.08 + n * 0.5
        return B["muro_O"]["topo"] - 0.08 + n * 0.5

    def chao(p):
        return float(cota(*p))

    # os panos de fora e do pátio
    c = ccw(np.array(corpo.exterior.coords)[:-1])
    vaos_q = {}
    for i in range(len(c)):
        a, b = c[i], c[(i + 1) % len(c)]
        L = float(np.linalg.norm(b - a))
        if L < 0.15:
            continue
        t = (b - a) / L
        n = np.array([t[1], -t[0]])
        meio = (a + b) / 2
        if dentro_cerca.contains(shapely.Point(*(meio + n * 0.1))):
            continue
        no_patio = shapely.Polygon(B["patio"]["contorno"]).buffer(0.25).contains(shapely.Point(*(meio + n * 0.2)))
        base = (lambda s: Z_PATIO - 0.75) if no_patio else (lambda s, a=a, t=t, n=n: chao(a + t * s + n * 0.3) - 0.15)
        tp = lambda s, a=a, t=t, n=n: topo(*(a + t * s - n * 0.25))   # noqa: E731
        q = Quadro(a, b)
        cheio = furo = None
        for g in B["arcos"]:
            p = np.array(g["centro"])
            s, d = float((p - a) @ t), float((p - a) @ n)
            if no_patio and abs(d) < 0.45 and 0.3 < s < L - 0.3 and g["id"] not in vaos_q:
                w = g["largura"]
                s = float(np.clip(s, w / 2 + 0.25, L - w / 2 - 0.25))
                v = arco(s, w, g["soleira"], g["fecho"])
                ad = aduelas(m, q, r, T, s, w, g["fecho"], 0.44, 9)
                ad = ad.intersection(shapely.box(0, 0, L, 999))
                cheio, furo = shapely.union_all([v.buffer(0.003), ad]), v
                vaos_q[g["id"]] = True
                _camara(m, r, T, q, s, w, g, v)
        lado(m, r, T, a, b, base, tp, vaos=cheio, furos=furo, sem=60 + i, comp=(0.5, 1.15), ancoras=(188.0,))
    # o topo: terra e pedra, a crista a sul mais alta
    alto = corpo.difference(dentro_cerca)
    cima = lambda V, d: (TERRA * (0.82 + 0.40 * fbm3(V[:, 0], V[:, 1], 3.0, 1.2, 950))[:, None])   # noqa: E731
    superficie(m, alto, topo, cima, passo=0.30, ruido=0.05, semente=3)
    saia(m, alto.buffer(-0.06), lambda x, y: topo(x, y) - 0.03, 1.0, TERRA * 1.25)       # onde o braço encosta à cerca, mais baixa
    alto1 = max(getattr(alto, "geoms", [alto]), key=lambda g: g.area)
    # pedra meio enterrada, com terra à vista, maior na crista (48, m05); nenhuma pedra a cavalo dos degraus de fiada
    livre = alto1.buffer(-0.02).difference(shapely.union_all([shapely.box(x - 0.50, -40, x + 0.02, -30) for x in (-0.5, 0.25, 1.0, 2.0)]))
    alta = crista.buffer(1.0)
    enterradas(m, r, livre.difference(alta), topo, _tom, tam=0.44, alt=(0.01, 0.08), terra=0.36, fundo=0.8)
    enterradas(m, r, livre.intersection(alta), topo, _tom, tam=0.46, alt=(0.04, 0.13), incl=0.08, terra=0.30)
    for x, z0, z1 in ((-0.5, 190.30, 190.5), (0.25, 189.95, 190.3), (1.0, 189.6, 189.95), (2.0, 189.4, 189.6)):
        y0 = [p for p in np.arange(-37.2 if x < 1.9 else -34.4, -32.7, 0.1) if corpo.contains(shapely.box(x - 0.24, p - 0.1, x + 0.24, p + 0.1))]
        if not y0:
            continue
        y, yf = min(y0) - 0.1, max(y0) + 0.1
        while y < yf - 0.2:
            w = min(r.uniform(0.5, 0.9), yf - y)
            laje(m, r, [x - 0.24, y + w / 2, z1 - 0.03], (0, 1), w * 0.5, 0.25, 0.05, tom_pedra(r), quadrada=1.0, baixo=z1 - z0 + 0.06)
            y += w + 0.01
    _bloco(m, r, T, cota, dentro_cerca, cerca)
    # pátio lajeado e a passagem com as três lajes largas
    patio = shapely.Polygon(B["patio"]["contorno"]).buffer(0)
    saida = shapely.Polygon([(1.5, -30.5), (2.7, -31.0), (3.5, -30.9), (3.5, -33.3), (2.05, -33.1)])
    piso = shapely.union_all([patio.buffer(0.03), saida]).difference(corpo.buffer(-0.02)).buffer(0)
    piso = max(getattr(piso, "geoms", [piso]), key=lambda g: g.area)
    lajeado(m, r, piso, _cotas_lajeado, CLARA, quebras=(-0.3, 0.1))
    for x, z in ((-0.3, Z_PATIO), (0.1, Z_PATIO - 0.17)):          # espelhos dos dois degraus
        ln = shapely.LineString([(x, -40), (x, -20)]).intersection(piso)
        for g in getattr(ln, "geoms", [ln]):
            (_, ya), (_, yb) = g.coords[0], g.coords[-1]
            X = np.array([[x, ya, z - 0.20], [x, yb, z - 0.20], [x, yb, z], [x, ya, z]])
            m.juntar(X, (1, 0, 0), X[:, 1:] / METROS, CLARA / MEDIA * 0.85, [(0, 1, 2, 3)], "granito")
    _passagem(m, r, cota)
    m.objeto("barbaca", MATS, "porta_castelo", pai)
    return {"topo": cr["topo_fora"], "patio": Z_PATIO, "camaras": sorted(vaos_q)}


def _camara(m, r, T, q, s, w, g, v):
    """Câmara abobadada a estreitar para a seteira do fundo, com pedra solta no chão (44 e 45)."""
    prof = 2.3
    c = np.array(shapely.geometry.polygon.orient(v, 1.0).exterior.coords)[:-1]
    ce = np.array([s, (g["soleira"] + g["fecho"]) / 2 - 0.1])
    D = np.linspace(0, -prof, 6)
    F = np.linspace(1.0, 0.72, 6)
    E = np.array([0.88, 0.72, 0.58, 0.48, 0.40, 0.34])
    n = len(c)
    for i in range(n):
        j = (i + 1) % n
        L = float(np.hypot(*(c[j] - c[i])))
        for k in range(5):
            pts = [ce + (c[i] - ce) * F[k], ce + (c[j] - ce) * F[k], ce + (c[j] - ce) * F[k + 1], ce + (c[i] - ce) * F[k + 1]]
            pts = np.array(pts)
            X = q.pos(pts[:, 0], pts[:, 1], np.array([D[k], D[k], D[k + 1], D[k + 1]]))
            nn = unit(np.cross(X[1] - X[0], X[3] - X[0]))
            cc = q.pos(ce[:1], ce[1:], np.array([(D[k] + D[k + 1]) / 2]))[0]
            nn = -nn if nn @ (X.mean(0) - cc) > 0 else nn
            uv = np.array([[D[k], 0], [D[k], L], [D[k + 1], L], [D[k + 1], 0]]) / METROS + np.array([0, i * 0.17])
            esc = np.array([E[k], E[k], E[k + 1], E[k + 1]])[:, None]
            m.juntar(X, nn, uv, T.cor(X, r.normal(1, 0.05)) * esc, [(0, 1, 2, 3)], "granito_velho")
    fundo = shapely.Polygon([ce + (p - ce) * F[-1] for p in c])
    fr = shapely.box(s - 0.07, g["soleira"] + 0.75, s + 0.07, g["soleira"] + 1.25)
    X = q.pos(np.array([s]), np.array([189.0]), np.array([-prof]))
    _pol_plano(m, q, fundo.difference(fr), -prof, T.cor(X, 1.0)[0] * 0.36, "granito_velho")
    forro(m, q, fr, -prof, -prof - 0.35, T, escuro=(0.3, 0.15))
    for _ in range(9):
        a, d = r.uniform(-0.38, 0.38) * w, -r.uniform(0.35, 1.9)
        X = q.pos(np.array([s + a]), np.array([g["soleira"] + 0.06]), np.array([d]))[0]
        t = r.uniform(0.06, 0.17)
        laje(m, r, X, (1, r.uniform(-1, 1)), t, t * 0.75, t * 0.8, tom_pedra(r) * 0.75, quadrada=0.4)


def _bloco(m, r, T, cota, dentro_cerca, cerca):
    """O engrossamento da cerca a nascente da passagem: silharia por fora, terra e pedra por cima (189,65)."""
    pol = shapely.Polygon(B["bloco_E"]["contorno"])
    # encostado à cerca sem frestas: a cova entre o bloco e a curva da cerca é entulho (V02, V10)
    junto = shapely.union_all([pol, dentro_cerca]).buffer(1.2, join_style="mitre").buffer(-1.2, join_style="mitre")
    pol = shapely.union_all([pol, junto.intersection(shapely.box(0.5, -31.2, 4.2, -26.5)).difference(dentro_cerca)]).buffer(0.01).buffer(-0.01)
    pol = shapely.Polygon(shapely.simplify(max(getattr(pol, "geoms", [pol]), key=lambda g: g.area), 0.03).exterior)
    c = ccw(np.array(pol.exterior.coords)[:-1])
    planta, face_d, face_f = cerca.planta(), shapely.LineString(cerca.d.q.p), shapely.LineString(cerca.f.q.p)

    def z(x, y):
        """189,65; junto à cerca acompanha-lhe o topo, para não ficar uma fiada solta entre os dois."""
        z0 = B["bloco_E"]["topo"] + 0.22 * (fbm3(x, y, 0.0, 1.3, 613) - 0.5)
        k = float(np.clip(1.4 - planta.distance(shapely.Point(x, y)) / 0.5, 0, 1))
        a = az_de((x, y))
        pt = shapely.Point(x, y)
        u, v = face_d.distance(pt), face_f.distance(pt)
        cols = [cerca.topo(min(a, 180.9), q) for q in range(3)]
        return z0 * (1 - k) + k * (float(np.interp(u / max(u + v, 1e-6), [0, 0.5, 1], cols)) + 0.01)
    for i in range(len(c)):
        a, b = c[i], c[(i + 1) % len(c)]
        t = unit(b - a)
        n = np.array([t[1], -t[0]])
        meio = (a + b) / 2 + n * 0.1
        if np.linalg.norm(b - a) < 0.15 or dentro_cerca.buffer(0.05).contains(shapely.Point(*meio)) or meio[1] > -28.0 and meio[0] < -1.0:
            continue
        lado(m, r, T, a, b, lambda s, a=a, t=t, n=n: min(float(cota(*(a + t * s + n * 0.3))), 187.7) - 0.6,
             lambda s, a=a, t=t, n=n: z(*(a + t * s - n * 0.2)), sem=80 + i, ancoras=(189.30,))
    fora = pol.difference(dentro_cerca)
    for g in getattr(fora, "geoms", [fora]):
        superficie(m, g, z, lambda V, d: TERRA * (0.85 + 0.35 * fbm3(V[:, 0], V[:, 1], 3.0, 1.2, 950))[:, None], passo=0.35, ruido=0.05, semente=4)
        saia(m, g.buffer(-0.06), lambda x, y: z(x, y) - 0.03, 0.6, TERRA * 1.25)
        if g.area > 0.5:
            enterradas(m, r, g.buffer(-0.02), z, _tom, tam=0.44, alt=(0.01, 0.07), terra=0.36, fundo=0.8)


def _passagem(m, r, cota):
    """Terra batida e erva entre as jambas, a rocha a nascente da primeira laje e as três lajes largas."""
    p = B["passagem_cerca"]
    fO, fE = [np.array(x) for x in p["face_O"]], [np.array(x) for x in p["face_E"]]
    pol = shapely.Polygon([fO[1], fE[1], fE[0] + [0, 0.02], fO[0] + [0, 0.02]])
    cama = pol.buffer(0.14, join_style="mitre")                       # entra pelas jambas e por baixo do lajeado: sem frestas
    D = B["degraus"]
    zp = lambda x, y: float(np.interp(y, [-28.4, -27.7, -26.6, -25.0], [Z_PATIO - 0.012, 187.76, 187.92, 188.07])) + 0.10 * min(abs(x + 2.4) / 1.2, 1.0) * float(np.interp(y, [-28.2, -27.6], [0, 1]))   # noqa: E731

    patio = shapely.Polygon(B["patio"]["contorno"]).buffer(0.03)

    def zr(x, y):
        """A sair para o pátio a terra morre no chão, sem degrau."""
        k = float(np.clip((y + 26.0) / 0.6, 0, 1))
        q = float(np.clip(patio.distance(shapely.Point(x, y)) / 0.5, 0, 1))        # e encosta ao lajeado sem ressalto
        if q < 1:
            return zp(x, y) * q + (Z_PATIO - 0.012) * (1 - q)
        return zp(x, y) * (1 - k) + k * min(zp(x, y), float(cota(x, y)) - 0.02)
    erva = np.array([0.42, 0.43, 0.25])

    def cor(V, d):
        g = np.clip((fbm3(V[:, 0], V[:, 1], 2.0, 0.9, 615) - 0.42) * 5, 0, 1)[:, None]
        return (TERRA * 1.15) * (1 - g) + erva * g
    superficie(m, cama, zr, cor, passo=0.25, ruido=0.04, semente=6)
    saia(m, cama, zr, 0.6, TERRA * 1.4)
    w = p["lajes"]["largura"] / 2
    eixo = unit(np.array(p["lajes"]["eixo"][1]) - np.array(p["lajes"]["eixo"][0]))
    lat = np.array([-eixo[1], eixo[0]])
    fins = [0.78, 0.78, 0.55]
    for (x, z), rec in zip(zip([np.array(q) for q in D["posicoes"]], D["cotas"]), fins):
        q0, q1 = x - eixo * rec * 0.3, x + eixo * rec
        c = np.array([q0 - lat * w, q0 + lat * w, q1 + lat * w, q1 - lat * w])
        c = c + r.uniform(-0.03, 0.03, c.shape)
        zz = z + 0.02
        top = np.column_stack([c, np.full(4, zz)])
        k = CLARA * r.uniform(0.92, 1.03) / MEDIA
        m.juntar(top, (0, 0, 1), c / METROS, k, [(0, 1, 2, 3)], "granito")
        for i in range(4):
            j = (i + 1) % 4
            X = np.array([[*c[i], zz - 0.55], [*c[j], zz - 0.55], [*c[j], zz], [*c[i], zz]])
            n = (c[i] + c[j]) / 2 - c.mean(0)
            m.juntar(X, (*unit(n), 0), np.array([[0, 0], [1.2, 0], [1.2, 0.55], [0, 0.55]]) / METROS, k * 0.85, [(0, 1, 2, 3)], "granito")
    for x, y, a in ((-1.62, -25.75, 0.34), (-1.72, -26.5, 0.26), (-1.85, -27.2, 0.22), (-3.75, -27.0, 0.18), (-3.6, -25.9, 0.15)):
        if pol.buffer(-0.05).contains(shapely.Point(x, y)):
            laje(m, r, [x, y, zr(x, y)], (0.2, 1), a, a * 0.55, a * 0.5, tom_pedra(r), quadrada=0.5)
    for _ in range(45):
        x, y = r.uniform(*pol.bounds[::2]), r.uniform(*pol.bounds[1::2])
        if pol.contains(shapely.Point(x, y)) and abs((np.array([x, y]) - np.array(D["posicoes"][1])) @ lat) > w:
            tufo(m, r, [x, y, zr(x, y)], r.uniform(0.05, 0.14), seca=0.2)
