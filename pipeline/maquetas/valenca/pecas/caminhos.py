"""Calçadas entre muros, guardas e pontes (G11, G13): Coroada, Meio e a ponte do revelim da Coroada; caminho fundo da
Gaviarra. O tabuleiro é o próprio chão, nivelado entre as guardas e pavimentado por classes; os muros vão do fundo do
fosso ao alto da guarda. O traçado das bordas é o da ortofoto de 2025 (e o da nuvem)."""
import numpy as np
import shapely
import shapely.ops

from . import base as b, campo
from .base import K, ALV, CAN, CAP, FER, GTA, GUA

# bordas de fora, da porta para longe: (id, linha, lado do fosso: 1 = à direita de quem se afasta da porta)
COROADA = dict(
    O=[(-5.35, -326.1), (-5.05, -331.2), (-4.1, -336.8), (-1.7, -345.6), (0.6, -355.3)],
    E=[(-1.05, -325.3), (-0.55, -329.6), (1.9, -332.4), (4.4, -337.8), (7.6, -346.6), (10.9, -356.6)], soleira=73.45, guarda=0.95, esp=0.55)


def corrida(q, fixo=1.2, sig=2.4):
    """Borda sem cotovelos: os pontos da nuvem alisados ao longo da linha (pontas fixas, o primeiro troço a direito)."""
    q = np.array(shapely.segmentize(shapely.LineString(q), 0.4).coords)
    q = np.array([shapely.LineString(q).interpolate(d).coords[0] for d in np.linspace(0, shapely.LineString(q).length, 90)])
    h = shapely.LineString(q).length / 89
    n = int(3 * sig / h)
    k = np.exp(-0.5 * (np.arange(-n, n + 1) * h / sig) ** 2)
    e = np.vstack([2 * q[0] - q[n:0:-1], q, 2 * q[-1] - q[-2:-n - 2:-1]])          # prolongada por simetria: as pontas não encolhem
    s = np.column_stack([np.convolve(e[:, i], k / k.sum(), "valid") for i in (0, 1)])
    return [tuple(p) for p in s[np.unique(np.linspace(0, 89, 18).round().astype(int))]]


# bordas lidas na nuvem (degrau de 72 para 68): a calçada alarga logo a seguir à porta, em curva seguida (V09)
MEIO = dict(
    O=corrida([(71.6, -75.4), (71.3, -78.6), (69.4, -81.6), (67.2, -84.4), (65.4, -87.6), (63.6, -92.2), (61.0, -98.9)]),
    E=corrida([(75.9, -76.9), (75.2, -79.6), (74.8, -83.0), (74.1, -86.0), (72.9, -89.2), (70.5, -95.0), (68.2, -101.2), (67.6, -103.2)]), soleira=71.8, guarda=0.8, esp=0.5)
_n, _t = np.array([-0.661, -0.751]), np.array([0.751, -0.661])
_o = np.array([-12.109, -391.508])      # eixo da porta em t = 0 (medidas.md, 3); as guardas abrem da porta para fora (nuvem)
REVELIM = dict(O=[tuple(_o + _t * s + _n * d) for s, d in ((-1.93, -2.6), (-1.95, -1.2), (-2.17, 1.5), (-2.48, 8.0))],
               E=[tuple(_o + _t * s + _n * d) for s, d in ((1.93, -2.6), (1.95, -1.2), (1.98, 2.0), (2.15, 5.5), (2.3, 9.2))], soleira=69.95, guarda=0.97, esp=0.46)
OBRAS = {"coroada": COROADA, "meio": MEIO, "revelim": REVELIM}
FUNDO = {"coroada": 69.4, "meio": 68.0, "revelim": 67.4}


def muros():
    """Muros para o terreno: (id, linha, cota de cima, pé, lado)."""
    corta = lambda q, d: list(shapely.ops.substring(shapely.LineString(q), d, 1e3).coords)  # noqa: E731  (só fora do pano)
    for k, o in OBRAS.items():
        o = dict(o, **{x: corta(o[x], {"coroada": 0.0, "meio": 1.4, "revelim": 1.6}[k]) for x in "OE"})
        yield k + "O", o["O"], o["soleira"], FUNDO[k], 1
        yield k + "E", o["E"], o["soleira"], FUNDO[k], -1


def tabuleiro(o, dentro):
    """Polígono entre as bordas, recuado `dentro` metros da face de fora."""
    W = K.desvio(np.array(o["O"], float), dentro)
    E = K.desvio(np.array(o["E"], float), -dentro)
    return shapely.make_valid(shapely.Polygon(np.vstack([W, E[::-1]])))


ZT = {}
PASSEIO = []        # eixo da calçada do Meio, para a UV das lajes
PATIO = []          # pátio do revelim: (linha, meia largura) da faixa central e dos dois bordos, para a UV do empedrado e das lajes


def _cota_eixo(k, o):
    """Cota do tabuleiro ao longo do eixo: a da soleira junto à porta e a da nuvem daí para fora."""
    W, E = shapely.LineString(o["O"]), shapely.LineString(o["E"])
    t = np.linspace(0, 1, 13)
    eixo = np.array([(np.array(W.interpolate(x, True).coords[0]) + np.array(E.interpolate(x, True).coords[0])) / 2 for x in t])
    z = K.cota(eixo[:, 0], eixo[:, 1])
    z[:3] = o["soleira"]
    z = np.convolve(np.pad(z, 2, mode="edge"), np.ones(5) / 5, "valid")
    z[0] = o["soleira"]
    ln = shapely.LineString(eixo)
    s = np.array([ln.project(shapely.Point(p)) for p in eixo])

    def f(x, y):
        return np.interp(shapely.line_locate_point(ln, shapely.points(np.asarray(x, float), np.asarray(y, float))), s, z)
    ZT[k] = f
    return f, ln


def preparar():
    for k, o in OBRAS.items():
        f, ln = _cota_eixo(k, o)
        e = o["esp"]
        g = tabuleiro(o, e - 0.16)
        b.nivelar(g, f, 0.0)
        for ladoP, sg in (("O", 1), ("E", -1)):
            # o degrau para o fosso cabe todo na grossura da guarda
            L = np.array(shapely.segmentize(shapely.LineString(o[ladoP]), 1.0).coords)
            campo.barreira(k + ladoP, *(K.desvio(L, sg * x) for x in (e - 0.12, e * 0.5, 0.06)))
        larga = tabuleiro(o, e - 0.12)
        b.PONTOS += [tuple(p) for p in shapely.get_coordinates(tabuleiro(o, e).segmentize(0.8))]
        b.CHAO.append(("calcada", larga))
        if k == "meio":
            # dois passeios de lajes compridas junto às guardas, corridos, e cubos ao centro (V09)
            W, E = shapely.LineString(o["O"]), shapely.LineString(o["E"])
            fx = W.buffer(e + 1.45).union(E.buffer(e + 1.45)).intersection(larga).difference(ln.buffer(1.0))
            fx = shapely.union_all([p for p in shapely.get_parts(fx) if p.area > 1.5])
            # e uma terceira faixa de lajes, de c. 0,6 m, no eixo
            fx = fx.union(ln.buffer(0.32, cap_style="flat").intersection(larga))
            PASSEIO[:] = [ln] + PASSEIO
            b.CHAO.append(("passeio", fx))
        b.evitar(larga.buffer(0.5))
    # a rua chega calçada e direita ao muro da contraescarpa, a sul da alminha (MDT: 72,4 a 72,7 até ao muro)
    rua = shapely.Polygon([(64.0, -101.5), (66.7, -102.6), (67.2, -104.5), (71.1, -109.1), (75.4, -112.9), (73.6, -115.2), (66.0, -109.5), (63.0, -105.0)])
    b.nivelar(rua, lambda x, y: 72.38 + 0.022 * np.clip(-102 - np.asarray(y, float), 0, 14), 0.9)
    b.CHAO.append(("calcada", rua))
    # boca norte da Porta do Meio: a rua chega calçada ao pano (Street View e ortofoto), sem cunhas de erva
    b.CHAO.append(("calcada", shapely.Polygon([(71.7, -61.0), (73.6, -61.95), (77.9, -62.95), (81.2, -64.8), (83.9, -65.1), (88.4, -64.65), (91.0, -65.3), (92.2, -64.6), (83.0, -60.8), (76.4, -57.2), (72.4, -57.4)])))
    patio_revelim()
    meio_vila()
    # a rua do sul transbordava para o fosso por cima do muro e000: uma faixa de calçada ao pé dele, 4 m abaixo da rua
    b.CHAO.append(("erva", shapely.Polygon([(32.0, -101.9), (50.0, -99.85), (56.5, -100.6), (60.6, -98.9), (61.2, -99.3), (57.2, -103.55), (54.0, -103.3), (45.2, -102.95), (40.0, -102.4), (33.0, -102.15)])))
    # caminho fundo da Gaviarra: calçada de c. 4 m entre os dois muros
    cam = shapely.LineString([(71.9, 318.1), (69.6, 316.5), (65.6, 317.6), (58.6, 323.2), (52.4, 328.2)])
    fundo = shapely.Polygon([(72.5, 316.4), (66.4, 315.0), (60.2, 319.9), (56.2, 322.9), (52.0, 324.9), (52.8, 330.4), (57.3, 328.0), (65.9, 322.3), (70.7, 318.7)])
    # a faixa de erva entre o muro sul e a escarpa sobe do cimo do muro para o pé dela (V10)
    muro = shapely.LineString([(73.2, 314.6), (66.3, 314.7), (60.0, 319.6), (56.0, 322.6), (51.0, 324.4)])
    atras = shapely.difference(muro.buffer(4.5, single_sided=True), shapely.union_all([fundo, muro.buffer(0.30), shapely.box(72.4, 300, 90, 330), shapely.box(40, 300, 52.2, 330)]))
    atras = max(shapely.get_parts(atras), key=lambda g: -g.centroid.y)
    shapely.prepare(atras)

    def encosta(x, y, z):
        d = shapely.contains_xy(atras, x, y)
        if d.any():
            pt = shapely.points(x[d], y[d])
            q = shapely.get_coordinates(shapely.line_interpolate_point(muro, shapely.line_locate_point(muro, pt)))
            alto = np.interp(q[:, 0], [51.0, 56.0, 60.0, 66.3, 73.2], [46.75, 46.95, 47.4, 47.8, 47.9])
            z = z.copy()
            dd = shapely.distance(muro, pt)
            p = np.clip((4.3 - dd) / 2.5, 0, 1)                      # a desaparecer no terreno medido
            z[d] = np.where(z[d] < alto + 2.5, z[d] * (1 - p) + p * (alto - 0.04 + 0.32 * np.maximum(dd - 0.3, 0)), z[d])
        return z
    b.EDICOES.append(encosta)
    b.CHAO.append(("erva", fundo))
    b.CHAO.append(("calcada", cam.buffer(2.05, cap_style="flat").intersection(fundo.buffer(1.0))))
    b.evitar(fundo)


def patio_revelim():
    """Chão do pátio do revelim da Coroada (L13; medidas.md, 4): calçada em curva com empedrado escuro entre bordos de laje e faixa
    central, lajeado claro por fora, recanto de saibro a nascente e relva no espigão e na rampa."""
    Pg = shapely.Polygon
    muros = [(0.6, -355.6), (2.2, -358.5), (2.1, -362.2), (-7.35, -373.5), (5.15, -384.15), (7.0, -381.35), (6.0, -375.2)]
    b.CHAO.append(("erva", Pg([(0.3, -355.4), (-7.7, -373.4), (5.0, -384.6), (8.9, -388.8), (13.3, -377.9), (20.9, -361.7), (11.2, -356.4)])))
    nasc = [(10.5, -357.0), (10.3, -361.4), (9.7, -364.2), (9.0, -366.6), (8.0, -368.4), (6.4, -372.5), (5.8, -374.7)]
    b.CHAO.append(("patio", Pg([(0.8, -355.0), (10.4, -355.4)] + nasc + muros[::-1])))
    b.CHAO.append(("saibro", Pg([(10.25, -361.6), (11.5, -362.0), (15.4, -367.4), (14.7, -369.8), (13.0, -371.7), (8.1, -373.4), (6.2, -373.6), (6.4, -372.5), (8.0, -368.4), (9.0, -366.6), (9.7, -364.2)])))
    bordo = [(7.6, -354.8), (8.0, -356.5), (8.2, -359.2), (8.3, -361.8), (8.0, -364.7), (7.3, -367.6), (6.6, -370.3), (5.2, -372.5), (3.7, -375.1)]
    eixo = [(5.7, -354.8), (5.75, -356.2), (6.0, -358.9), (6.1, -362.3), (5.6, -365.1), (4.9, -367.5), (3.8, -369.5), (2.4, -373.3), (1.6, -374.7)]
    poente = [(3.8, -354.8), (3.9, -359.1), (3.9, -362.1), (3.5, -365.0), (2.8, -367.9), (1.4, -370.7), (0.0, -373.6)]
    from .armas import curva
    B, E, P = (curva(x, 5) for x in (bordo, eixo, poente))
    b.CHAO.append(("patio_cubos", shapely.make_valid(Pg(np.vstack([B, P[::-1]])))))
    linhas = [shapely.LineString(x) for x in (B, E, P)]
    b.CHAO.append(("patio_faixa", shapely.union_all([x.buffer(r, cap_style="flat") for x, r in zip(linhas, (0.15, 0.25, 0.12))])))
    # linhas da UV, prolongadas a direito nas pontas: aí a posição ao longo da linha parava e as lajes saíam em tábuas compridas
    longa = lambda q: shapely.LineString(np.vstack([q[0] + b.un(q[0] - q[1]) * 12, q, q[-1] + b.un(q[-1] - q[-2]) * 12]))  # noqa: E731
    PATIO[:] = [(longa(x), r) for x, r in zip((E, B, P), (0.25, 0.15, 0.12))]


VILA = b.Loc((78.71, -62.47), (0.3762, 0.9265))       # face da vila da Porta do Meio: s para poente, t para a rua
PLAT = [(4.45, 0.02), (4.7, 1.2), (5.0, 1.75), (5.6, 2.2), (6.4, 2.45), (7.6, 2.55), (9.9, 2.35), (10.4, 0.6), (9.6, -0.6), (8.95, -0.6), (8.92, 0.02)]
PASSEIO_N = [(3.0, 0.02), (4.45, 0.02), (4.7, 1.2), (5.0, 1.75), (5.6, 2.2), (6.3, 4.6), (4.95, 4.6), (4.3, 3.0)]


def z_vila(s, t):
    """A rua desce da soleira (71,28) para norte e para poente (nuvem)."""
    return 71.28 - 0.10 * np.clip(t, 0, 7) - 0.05 * np.clip(np.asarray(s) - 0.6, 0, 6) * np.clip(np.asarray(t) / 2, 0, 1)


def meio_vila():
    """Chão da face da vila da Porta do Meio (V14; medidas.md, 2): rua com faixa central de lajes e o sítio do passeio lajeado, que a
    encosta tapava."""
    g = VILA.poly([(-3.0, 0.07), (9.05, 0.07), (9.15, -0.4), (10.5, -0.4), (10.5, 3.2), (6.6, 5.0), (-3.0, 5.0)])
    b.nivelar(g, lambda x, y: z_vila(*VILA.st(x, y)), 1.4)

    def rente(x, y, z):
        """Na grossura do pano, logo atrás da face a prumo, o chão é o da rua: sem bicos de terra ao pé dele."""
        s, t = VILA.st(x, y)
        return np.where((s > -2.9) & (s < 8.85) & (t > -0.28) & (t < 0.10), z_vila(s, t), z)
    b.EDICOES.append(rente)

    def encostar(V):
        """A orla da rua entra 2 cm no pano (menos no vão): o salto para o terrapleno fica todo na grossura dele."""
        s, t = VILA.st(V[:, 0], V[:, 1])
        k = (s > -2.95) & (s < 9.0) & ((s < -0.6) | (s > 1.8)) & (t > -0.022) & (t < 0.10) & (V[:, 2] < 72)
        V = V.copy()
        V[k, :2] += VILA.n * (-0.022 - t[k])[:, None]
        return V
    b.ENCOSTAR.append(encostar)
    b.PONTOS += [tuple(p) for p in shapely.get_coordinates(shapely.segmentize(g, 0.8))] + [tuple(VILA.p(s, t)) for s in np.arange(-2.5, 9.6, 1.0) for t in (0.6, 1.6, 2.8, 4.0)]
    b.CHAO.append(("calcada", g))
    fx = [(0.22, 0.0), (0.24, 0.3), (0.75, 1.7), (1.35, 3.1), (2.2, 5.0), (3.1, 7.0)]
    ln = shapely.LineString(VILA.pts(fx))
    b.CHAO.append(("passeio", ln.buffer(0.28, cap_style="flat")))
    PASSEIO.append(ln)
    b.evitar(g)


def passeio_vila(m):
    """Passeio lajeado, patim, degrau e o murete baixo da plataforma à direita da porta, na face da vila."""
    zf = lambda x, y: z_vila(*VILA.st(x, y)) + 0.09  # noqa: E731
    b.solido(m, VILA.poly(PASSEIO_N), 70.3, zf, b.CCZ, topo=b.LAJ)
    p = VILA.poly(PLAT)
    b.solido(m, p, 70.2, 71.10, ALV, topo=b.LAJ)
    q = np.array(VILA.pts(PLAT[1:8]))
    b.murete(m, q, 0.34, 70.2, 71.17, ALV, capa=CAP, sal=0.0, hcapa=0.14)
    b.solido(m, VILA.poly([(3.05, 0.0), (6.6, 0.0), (6.6, 0.95), (4.6, 1.05), (3.4, 1.05)]), 70.6, 71.33, b.JUN, topo=b.LAJ)
    b.solido(m, VILA.poly([(4.2, 0.0), (6.25, 0.0), (6.25, 0.34), (4.2, 0.34)]), 71.2, 71.58, b.ADE, topo=b.LAJ)


def guarda(m, ln, k, o, sg, balaustres):
    """Muro do fosso até à guarda, seguido, com capa; junto à porta da Coroada, 4 m de balaústres entre soco e corrimão."""
    e = o["esp"]
    q = np.array(shapely.segmentize(shapely.LineString(ln), 2.0).coords)        # com os cantos da borda, como no terreno
    eixo = K.desvio(q, sg * e / 2)
    zt = ZT[k](eixo[:, 0], eixo[:, 1])
    fr = K.desvio(q, -sg * 0.9)
    pe = np.minimum(K.cota(fr[:, 0], fr[:, 1]), zt) - 1.2
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(eixo, axis=0), axis=1))])
    if not balaustres:
        b.murete(m, eixo, e, pe, zt + o["guarda"], GUA, capa=CAP, sal=0.06 if k == "revelim" else 0.04, hcapa=0.16)
        if k == "revelim" and sg > 0:            # pilar no topo da guarda poente (V15)
            c, u = eixo[-1], b.un(eixo[-1] - eixo[-2])
            m.caixa(c, u, 0.60, 0.60, float(pe[-1]), 71.16, GUA)
            m.caixa(c, u, 0.68, 0.68, 71.16, 71.22, CAP)
            m.caixa(c, u, 0.64, 0.64, 71.22, 71.40, CAP)
        return
    L0, L1 = 0.75, 4.3
    f = lambda x: np.array([np.interp(x, s, eixo[:, 0]), np.interp(x, s, eixo[:, 1])])  # noqa: E731
    i0 = np.unique(np.concatenate([[x for x in s if x < L1 - 0.1], [L1]]))
    p0 = np.array([f(x) for x in i0])
    zp = np.interp(i0, s, zt)
    b.murete(m, p0, e, np.interp(i0, s, pe), zp + 0.22, GUA)                                         # soco
    b.murete(m, p0, 0.42, zp + 0.74, zp + 0.95, CAN)                                                # corrimão
    n = int((L1 - L0) / 0.26)
    u = b.un(p0[-1] - p0[0])
    for i in range(n + 1):
        x = L0 + (L1 - L0 - 0.35) * i / n
        c, z = f(x), float(np.interp(x, s, zt))
        for r0, r1, a0, a1 in ((0.07, 0.10, 0.20, 0.40), (0.10, 0.06, 0.40, 0.66), (0.06, 0.09, 0.66, 0.76)):
            b.cilindro(m, c, r0, z + a0, z + a1, CAN, k=6, r1=r1, topo=False)
    m.caixa(f(0.35), u, 0.75, 0.46, float(zt[0]) + 0.1, float(zt[0]) + 0.90, CAN)
    c, z = f(L1 + 0.1), float(np.interp(L1, s, zt))
    m.caixa(c, u, 0.72, 0.72, float(np.interp(L1, s, pe)), z + 1.02, GUA)                            # pilar
    m.caixa(c, u, 0.80, 0.80, z + 1.02, z + 1.10, CAP)
    i1 = np.unique(np.concatenate([[L1 + 0.1], [x for x in s if x > L1 + 0.6]]))
    p1 = np.array([f(x) for x in i1])
    b.murete(m, p1, e, np.interp(i1, s, pe), np.interp(i1, s, zt) + o["guarda"], GUA, capa=CAP, sal=0.04, hcapa=0.16)


def alminha(m):
    """Nicho de granito com grade sobre a guarda nascente da calçada do Meio. Posição pela fotografia: as duas guaritas do
    fundo são G30 e G20, o que põe o olho e o nicho junto a (68,3, -101,5)."""
    E = shapely.LineString(MEIO["E"])
    c = np.array(E.interpolate(E.project(shapely.Point(68.28, -101.6))).coords[0]) + np.array([-0.2, 0.05])
    n = b.un((-0.96, 0.28))
    z = float(ZT["meio"](*c)) + MEIO["guarda"] - 0.02
    f = b.Face(m, c + n * 0.25 + np.array([0.24, 0]), n)
    g = shapely.box(-0.47, z, 0.47, z + 1.30)
    vao = b.arco(0, z + 0.10, 0.29, 0.62, k=12)
    f.extrudir(g.difference(vao), -0.50, 0.0, b.CUN, tras=True)
    f.extrudir(vao, -0.50, -0.42, GTA, tras=True)
    x0, z0, x1, z1 = vao.bounds
    for i in range(1, 7):
        x = x0 + (x1 - x0) * i / 7
        f.extrudir(shapely.box(x - 0.012, z0, x + 0.012, z1).intersection(vao), -0.06, -0.035, FER)
    f.extrudir(shapely.box(x0, z0 + 0.36, x1, z0 + 0.39), -0.065, -0.03, FER)
    f.extrudir(shapely.box(-0.10, z + 0.12, 0.10, z + 0.62).union(shapely.Point(0, z + 0.70).buffer(0.08)), -0.42, -0.30, GUA)
    f.bloco(-0.012, 0.012, z + 1.30, z + 1.50, -0.26, -0.235, FER)
    f.bloco(-0.07, 0.07, z + 1.40, z + 1.425, -0.26, -0.235, FER)


def construir():
    for k, o in OBRAS.items():
        m = K.Malha()
        guarda(m, o["O"], k, o, 1, k == "coroada")
        guarda(m, o["E"], k, o, -1, k == "coroada")
        if k == "meio":
            alminha(m)
            passeio_vila(m)
        if k == "revelim":                       # marco de pedra na ponta do muro poente do pátio
            c, u = np.array([0.6, -363.5]), b.un((9.45, 11.3))
            m.caixa(c, u, 0.60, 0.50, 71.6, 73.86, GUA)
            m.caixa(c, u, 0.52, 0.42, 73.86, 74.0, CAP)
        b.objeto(m, {"coroada": "Calcada_Coroada", "meio": "Calcada_Meio", "revelim": "Ponte_Revelim"}[k], "porta_" + k, "Portas", uv=2.5)
