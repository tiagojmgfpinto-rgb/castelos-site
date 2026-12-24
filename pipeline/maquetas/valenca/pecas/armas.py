"""Armas em alto-relevo das portas, com a silhueta das fotografias (porta_coroada.png, porta-meio-sul.jpg, porta-gaviarra.jpg):
escudo português de base redonda com bordadura de castelos e as quinas, coroa real aberta em leque e enrolamentos.

Medidas em metros, tiradas dos recortes das fotografias: px por metro pela largura do vão de cada porta. Origem no eixo e na
base do conjunto; `d` é o plano da parede; as peças entram `dentro` metros na parede, para nunca ficarem soltas."""
import math

import numpy as np
import shapely
import shapely.affinity

PI = math.pi


def curva(pts, n=6):
    """Catmull-Rom pelos pontos dados."""
    p = np.asarray(pts, float)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(q) - 2):
        a, b, c, d = q[i - 1:i + 3]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.array(out + [p[-1]])


def espiral(c, r0, r1, a0, voltas, n=22):
    """Pontos de fora (raio r0, ângulo a0) para dentro (r1); voltas > 0 roda ao contrário dos ponteiros."""
    t = np.linspace(0, 1, n)
    r = r0 + (r1 - r0) * t
    a = a0 + 2 * PI * voltas * t
    return np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])


def fita(pts, w0, w1=None):
    """Tira ao longo de uma linha, de largura w0 a w1."""
    p = np.asarray(pts, float)
    t = np.gradient(p, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
    w = np.linspace(w0, w0 if w1 is None else w1, len(p))[:, None] / 2
    nr = np.column_stack([-t[:, 1], t[:, 0]])
    e, d = p + nr * w, p - nr * w
    return shapely.union_all([shapely.Polygon([e[i], e[i + 1], d[i + 1], d[i]]).buffer(0.002) for i in range(len(p) - 1)] + [shapely.Point(p[k]).buffer(float(w[k, 0]), quad_segs=3) for k in (0, -1)])


class Relevo:
    def __init__(self, f, s, z, d, mat, fundo, dentro=0.12):
        self.f, self.s, self.z, self.d, self.mat, self.fundo, self.dentro = f, s, z, d, mat, fundo, dentro

    def por(self, g, alt, ate=None, chanfro=0.018, mat=None):
        """Forma g saída `alt` da parede, com a aresta quebrada; ate = de onde nasce (por omissão, dentro da parede)."""
        g = shapely.affinity.translate(shapely.make_valid(g).simplify(0.004), self.s, self.z)
        d0 = self.d - self.dentro if ate is None else self.d + ate
        mat = self.mat if mat is None else mat
        m = g.buffer(-chanfro, quad_segs=2) if chanfro else g
        if m.is_empty or not chanfro:
            self.f.extrudir(g, d0, self.d + alt, mat)
            return
        self.f.extrudir(g, d0, self.d + alt - chanfro * 1.6, mat)
        self.f.extrudir(m, self.d + alt - chanfro * 1.6, self.d + alt, mat)

    def bola(self, x, y, alt, r):
        self.f.m.esfera(self.f.p(self.s + x, self.z + y, self.d + alt), r, self.mat, k=8)

    def par(self, faz):
        for sg in (-1, 1):
            faz(lambda pts, sg=sg: np.asarray(pts, float) * [sg, 1])

    # ---------------------------------------------------------------- peças

    def escudo(self, y0, w, h, alt=0.10, castelos=True):
        """Escudo de base redonda com o canto de cima reto: aro, campo fundo, sete castelos, escudete e as quinas."""
        def forma(k):
            a = np.linspace(PI, 2 * PI, 17)
            hw, b = w / 2 - k, min(w * 0.62, h * 0.6) - k
            return shapely.Polygon([(-hw, y0 + h - k)] + [(hw * math.cos(t), y0 + k + b + b * math.sin(t)) for t in a] + [(hw, y0 + h - k)])
        aro = 0.055 * w / 0.7
        self.por(forma(0).difference(forma(aro)), alt + 0.05)
        self.por(forma(aro * 0.7), alt * 0.25, chanfro=0, mat=self.fundo)
        dentro = 0.19 * w                    # bordadura
        if castelos:
            c = 0.085 * w
            lug = [(sg * (w / 2 - 0.115 * w), y0 + h * f) for sg in (-1, 1) for f in (0.88, 0.62, 0.38)] + [(0, y0 + 0.115 * w), (0, y0 + h - 0.115 * w), (-0.30 * w, y0 + h * 0.165), (0.30 * w, y0 + h * 0.165)]
            for x, y in lug:
                self.por(shapely.union_all([shapely.box(x - c * .8, y - c * .8, x + c * .8, y + c * .3)] + [shapely.box(x + c * k - c * .28, y, x + c * k + c * .28, y + c) for k in (-.6, 0, .6)]), alt * 0.95, ate=0, chanfro=0)
        self.por(forma(dentro).difference(forma(dentro + 0.035 * w)), alt * 0.8, ate=0, chanfro=0)
        yc = y0 + h * 0.54
        for x, y in ((0, 0), (0, 0.2), (0, -0.2), (-0.17, 0), (0.17, 0)):
            x, y, r = x * w * 0.9, yc + y * h * 0.9, 0.062 * w
            self.por(shapely.Polygon([(x - r, y + r), (x - r, y - r * .3), (x, y - r * 1.3), (x + r, y - r * .3), (x + r, y + r)]), alt * 1.15, ate=0, chanfro=0.008)

    def coroa(self, y0, w0, w1, h, alt=0.22, pontas=5):
        """Coroa real: aro curvo, hastes que abrem em leque e se enrolam para fora, contas nas pontas e o orbe com a cruz."""
        a = np.linspace(-1, 1, 13)
        arco_ = lambda y, b: [(w0 / 2 * x * (1 + b), y + 0.10 * h * (1 - x * x)) for x in a]  # noqa: E731
        self.por(shapely.Polygon(arco_(y0, 0.0) + arco_(y0 + 0.20 * h, 0.05)[::-1]), alt)
        self.por(shapely.Polygon(arco_(y0 + 0.16 * h, 0.05) + arco_(y0 + 0.27 * h, 0.12)[::-1]), alt + 0.035, chanfro=0.012)
        # forro recuado, que enche os vazios entre as hastes
        self.por(shapely.Polygon(arco_(y0 + 0.1 * h, 0.0) + [(w1 / 2 * 0.86 * math.cos(t), y0 + 0.42 * h + 0.36 * h * math.sin(t)) for t in np.linspace(0, PI, 13)]), alt * 0.55, chanfro=0, mat=self.fundo)
        for k in range(pontas):
            x = -1 + 2 * k / (pontas - 1)
            xb, xt = x * w0 * 0.46, x * w1 / 2 * 0.90
            yt = y0 + h * (0.80 - 0.10 * abs(x) ** 1.5)
            haste = curva([(xb, y0 + 0.24 * h), (xb + (xt - xb) * 0.35, y0 + 0.45 * h), (xt * 1.03, yt - 0.10 * h), (xt * 0.97, yt)], 5)
            self.por(fita(haste, 0.15 * w0, 0.25 * w0), alt * (1.05 - 0.25 * abs(x)), chanfro=0.03)
            self.bola(xt * 1.04, yt - 0.02 * h, alt * (0.95 - 0.25 * abs(x)), 0.10 * w0)
            if k < pontas - 1:                        # florão entre as hastes
                xm = x + 1 / (pontas - 1)
                self.bola(xm * (w0 * 0.46 + w1 * 0.42) / 2, y0 + h * 0.42, alt * 0.85, 0.055 * w0)
        self.bola(0, y0 + h * 0.90, alt * 0.8, 0.075 * w0)
        self.por(shapely.box(-0.022 * w0, y0 + h * 0.90, 0.022 * w0, y0 + h * 1.05).union(shapely.box(-0.06 * w0, y0 + h * 0.965, 0.06 * w0, y0 + h * 1.0)), alt * 0.9, ate=alt * 0.4, chanfro=0)

    def enrolamento(self, topo, pescoco, meio, c, r, w0=0.11, w1=0.17, alt=0.13, ab=-0.4, pequeno=0.10):
        """Um enrolamento em S de cada lado: caracol pequeno em cima, haste côncava e caracol grande em baixo."""
        def faz(e):
            esp = espiral(c, r, r * 0.18, ab, -1.45, 26)
            haste = curva([topo, pescoco, meio, tuple(esp[0])], 8)
            corpo = shapely.union_all([fita(np.vstack([haste, esp[1:]]), w0, w1 * 0.55), shapely.Point(c).buffer(r * 0.95, quad_segs=6)])
            sm = shapely.Point(topo).buffer(pequeno, quad_segs=5)
            esc = lambda g: g if e([(1, 0)])[0][0] > 0 else shapely.affinity.scale(g, -1, 1, origin=(0, 0))  # noqa: E731
            self.por(esc(corpo.union(sm)), alt * 0.55)
            self.por(esc(fita(np.vstack([haste, esp[1:]]), w0 * 0.72, w1 * 0.36)), alt, ate=0)
            self.por(esc(fita(espiral(topo, pequeno * 0.8, pequeno * 0.15, -PI / 2, 1.2, 16), 0.045, 0.03)), alt, ate=0, chanfro=0.008)
            x, y = e([c])[0]
            self.bola(x, y, alt * 0.75, r * 0.2)
        self.par(faz)


def meio(f, s, z, d, mat, fundo):
    """Porta do Meio (30 px por metro): 2,35 m de alto, 2,55 de largo nos enrolamentos, sobre duas fiadas de plinto."""
    r = Relevo(f, s, z, d, mat, fundo, dentro=0.45)
    r.por(shapely.box(-1.22, 0.0, 1.22, 0.14), 0.24)
    r.por(shapely.box(-1.14, 0.13, 1.14, 0.27), 0.17)
    # corpo de pedra com o recorte do conjunto: sem moldura
    costas = shapely.Polygon([(-0.95, 0.26), (0.95, 0.26), (0.80, 0.62), (0.58, 1.0), (0.52, 1.62), (-0.52, 1.62), (-0.58, 1.0), (-0.80, 0.62)])
    r.por(costas, 0.05, chanfro=0)
    r.enrolamento((0.66, 1.46), (0.57, 1.22), (0.70, 0.86), (0.93, 0.55), 0.29, w0=0.13, w1=0.20, alt=0.20, ab=1.75, pequeno=0.12)
    r.escudo(0.30, 0.86, 1.26, alt=0.12)
    r.coroa(1.52, 1.00, 1.40, 0.80, alt=0.30)


def gaviarra(f, s, z, d, mat, fundo):
    """Porta da Gaviarra (54559233712: o escudo tem 0,76 m): escudo a cavalo do cordão entre dois enrolamentos grandes, de
    caracol cheio em baixo e pequeno em cima, dois pilaretes de pedra e a coroa saliente."""
    r = Relevo(f, s, z, d, mat, fundo, dentro=0.55)
    r.por(shapely.Polygon([(-0.40, 0.12), (0.0, -0.05), (0.40, 0.12), (0.70, 0.50), (0.50, 1.38), (-0.50, 1.38), (-0.70, 0.50)]), 0.07, chanfro=0.02)
    for sg in (-1, 1):
        r.por(shapely.box(min(sg * 0.74, sg * 1.04), 0.74, max(sg * 0.74, sg * 1.04), 1.52), 0.06, chanfro=0.02)
    r.enrolamento((0.66, 1.40), (0.52, 1.12), (0.62, 0.80), (0.93, 0.33), 0.30, w0=0.15, w1=0.24, alt=0.25, ab=1.75, pequeno=0.15)
    r.escudo(0.06, 0.78, 1.22, alt=0.13)
    r.coroa(1.30, 0.88, 1.26, 0.74, alt=0.32)


def coroada_reais(f, s, z, d, mat, fundo):
    """Armas reais do ático da Coroada (62 px por metro): escudo grande coroado, folhagem cheia a abrir de baixo do escudo e a
    cartela, com um C cheio de cada lado e caracóis em baixo. Enchem o corpo central, de 2 x 2,25 m."""
    r = Relevo(f, s, z, d, mat, fundo)
    r.escudo(0.80, 0.82, 0.98, alt=0.12)
    r.coroa(1.68, 0.76, 1.08, 0.52, alt=0.22)
    # corpo da cartela, em relevo baixo
    r.por(shapely.Polygon([(-0.74, 0.10), (0.74, 0.10), (0.80, 0.34), (0.66, 0.62), (0.38, 0.72), (-0.38, 0.72), (-0.66, 0.62), (-0.80, 0.34)]), 0.035, chanfro=0.01)
    esc = lambda g, sg: g if sg > 0 else shapely.affinity.scale(g, -1, 1, origin=(0, 0))  # noqa: E731
    for sg in (-1, 1):
        # folhas: três pontas cheias, a abrir do caracol para o canto
        for pts, w0, w1, alt in ((((0.30, 0.72), (0.50, 0.84), (0.68, 1.04), (0.74, 1.30)), 0.20, 0.04, 0.08), (((0.34, 0.70), (0.58, 0.76), (0.78, 0.92), (0.90, 1.14)), 0.20, 0.04, 0.095),
                                 (((0.34, 0.68), (0.60, 0.66), (0.80, 0.72), (0.94, 0.86)), 0.17, 0.04, 0.08)):
            r.por(esc(fita(curva(pts, 6), w0, w1), sg), alt, chanfro=0.02)
        # caracol junto à ponta do escudo
        r.por(esc(shapely.Point(0.27, 0.70).buffer(0.13, quad_segs=5), sg), 0.09, chanfro=0.02)
        r.por(esc(fita(espiral((0.27, 0.70), 0.11, 0.02, 0.4, 1.3, 16), 0.05, 0.03), sg), 0.13, chanfro=0.008)
        # o C cheio do lado da cartela
        c = curva([(0.72, 0.66), (0.90, 0.60), (0.95, 0.42), (0.90, 0.22), (0.72, 0.10)], 6)
        r.por(esc(fita(c, 0.20, 0.14), sg), 0.10, chanfro=0.03)
        r.por(esc(shapely.Point(0.74, 0.62).buffer(0.10, quad_segs=5), sg), 0.135, chanfro=0.03)
        r.por(esc(shapely.Point(0.72, 0.13).buffer(0.09, quad_segs=5), sg), 0.13, chanfro=0.03)
        r.por(esc(shapely.Point(0.34, 0.11).buffer(0.09, quad_segs=5), sg), 0.11, chanfro=0.03)


def coroada_fecho(f, s, z, d, mat, fundo):
    """Cartela coroada do fecho do arco da Coroada: escudo oval cheio com as quinas entre dois rolos, coroa de contas e dois
    pés em voluta."""
    r = Relevo(f, s, z, d, mat, fundo)
    oval = lambda k: shapely.affinity.scale(shapely.Point(0, 0.55).buffer(0.28 - k, quad_segs=6), 0.92, 1.12)  # noqa: E731
    r.por(oval(0.0), 0.22, chanfro=0.04)
    r.por(oval(0.04).difference(oval(0.09)), 0.25, ate=0.1, chanfro=0.008)
    for x, y in ((0, 0), (0, 0.12), (0, -0.12), (-0.10, 0), (0.10, 0)):
        r.por(shapely.box(x - 0.032, 0.55 + y - 0.036, x + 0.032, 0.55 + y + 0.036), 0.26, ate=0.1, chanfro=0.008)
    def faz(e):  # noqa: E306
        r.por(fita(e(curva([(0.22, 0.84), (0.34, 0.74), (0.34, 0.50), (0.22, 0.30)], 6)), 0.15, 0.11), 0.27, chanfro=0.03)
        r.por(fita(e(curva([(0.06, 0.32), (0.13, 0.19), (0.21, 0.05)], 5)), 0.17, 0.19), 0.24, chanfro=0.03)
    r.par(faz)
    r.por(shapely.Polygon([(-0.25, 0.82), (0.25, 0.82), (0.33, 0.99), (-0.33, 0.99)]), 0.31, chanfro=0.02)
    for k in range(5):
        x = -1 + k / 2
        r.bola(x * 0.27, 1.07 - 0.05 * abs(x), 0.27 - 0.09 * abs(x), 0.085)
    r.por(shapely.Polygon([(-0.29, 0.97), (0.29, 0.97), (0.22, 1.10), (-0.22, 1.10)]), 0.2, chanfro=0.02)
