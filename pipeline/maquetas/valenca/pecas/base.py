"""Base comum das peças da 0.8 de Valença: ligação ao construir.py, materiais e as formas que se repetem (modelo: Almeida).

O construir.py chama `ligar(globals())` antes de tudo; daí para a frente `K.Malha`, `K.cota`, `K.GRUPOS`... são os
nomes dele. Cada módulo de peça tem `preparar()` (antes das escarpas e do terreno) e `construir()` (a malha).

O que uma peça pode pedir ao terreno (terreno.py lê estas listas):
  EDICOES   funções f(x, y, z) -> z, ponto a ponto, aplicadas por ordem ao relevo (grelha e vértices da malha);
  BURACOS   polígonos que saem da malha do chão (só debaixo do maciço das escarpas, nas bocas dos túneis);
  CHAO      (classe, polígono): correções às classes do dados/chao.json;
  PONTOS    pontos soltos (x, y) que entram na malha.

Coordenadas: x este, y norte, z altitude. Nas fachadas (Face): s para a DIREITA de quem olha de fora, z para cima,
d para fora.
"""
import math

import numpy as np
import shapely
import shapely.affinity


class Contexto:
    def __getattr__(self, k):
        return self.__dict__["g"][k]


K = Contexto()
EDICOES, BURACOS, CHAO, PONTOS = [], [], [], []
PORTAO = []
PASSAGENS = []  # eixos (x, y, z do chão) dos túneis, para o verificar_chao.py

# materiais das peças, por índice (a mesma lista em todos os objetos; os que não se usam não entram no GLB)
MAT = ["cantaria", "alvenaria", "sombra", "madeira_verde", "ferro", "cordao", "capa", "cunhal", "guarita", "laje", "calcada",
       "tunel", "aduela", "relevo_fundo", "parapeito", "guarda", "cinza_viz", "madeira_azul", "muro_interior"]
CAN, ALV, SOM, MV, FER, COD, CAP, CUN, GTA, LAJ, CLC, TUN, ADU, ARF, PAR, GUA, VIZ, MAZ, MIN = range(len(MAT))
ARM = ARF
FRO = CAN


def ligar(g):
    K.__dict__["g"] = g


def v2(p):
    return np.asarray(p, float)[:2]


def un(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def objeto(m, nome, elemento, grupo, uv=2.5, liso=False):
    """Malha -> objeto só com os materiais que usa."""
    usados = sorted(set(m.m))
    mapa = {k: i for i, k in enumerate(usados)}
    m.m = [mapa[k] for k in m.m]
    return m.objeto(nome, elemento, [MAT[k] for k in usados], K.GRUPOS[grupo], uv=uv, liso=liso)


def triangulos(g):
    """Triângulos (n×3×2) de um polígono shapely, com buracos."""
    out = []
    for p in shapely.get_parts(shapely.make_valid(g)):
        if p.geom_type == "Polygon" and p.area > 1e-5:
            out += [np.array(t.exterior.coords)[:3] for t in shapely.get_parts(shapely.constrained_delaunay_triangles(p))]
    return out


def aneis(g):
    for p in shapely.get_parts(g):
        if p.geom_type != "Polygon":
            continue
        p = shapely.geometry.polygon.orient(p)
        yield np.array(p.exterior.coords)[:-1]
        for r in p.interiors:
            yield np.array(r.coords)[:-1]


def _f(z):
    return z if callable(z) else (lambda x, y: z)


def tampo(m, g, z, mat, baixo=False):
    """Superfície horizontal ou inclinada: z número ou função z(x, y)."""
    zf = _f(z)
    for t in triangulos(g):
        if (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[1][1] - t[0][1]) * (t[2][0] - t[0][0]) < 0:
            t = t[::-1]
        m.fixas[len(m.f)] = (0, 0, -1 if baixo else 1)
        m.face([(x, y, zf(x, y)) for x, y in (t[::-1] if baixo else t)], mat)


def lados(m, g, z0, z1, mat):
    z0f, z1f = _f(z0), _f(z1)
    for a in aneis(g):
        for p, q in zip(a, np.roll(a, -1, 0)):
            m.face([(*p, z0f(*p)), (*q, z0f(*q)), (*q, z1f(*q)), (*p, z1f(*p))], mat)


def solido(m, g, z0, z1, mat, topo=None, fundo=False):
    """Prisma de um polígono shapely entre z0 e z1 (números ou funções)."""
    g = shapely.Polygon(g) if not hasattr(g, "geom_type") else g
    lados(m, g, z0, z1, mat)
    tampo(m, g, z1, mat if topo is None else topo)
    if fundo:
        tampo(m, g, z0, mat, baixo=True)


def tira(pts, esq, dir_):
    """Polígono de uma tira ao longo de uma linha: esq metros à esquerda e dir_ à direita."""
    ln = shapely.LineString(pts)
    gs = []
    if esq:
        gs.append(ln.buffer(esq, single_sided=True, join_style="mitre", cap_style="flat"))
    if dir_:
        gs.append(ln.buffer(-dir_, single_sided=True, join_style="mitre", cap_style="flat"))
    return shapely.union_all(gs)


def murete(m, pts, esp, z0, z1, mat=CAN, capa=None, sal=0.05, hcapa=0.14, arredondado=False):
    """Murete ao longo de uma linha (x, y), centrado nela; z0 e z1 por vértice ou constantes. Com `arredondado`, o topo
    é abaulado (guardas de granito)."""
    pts = np.asarray(pts, float)
    n = len(pts)
    z0 = np.broadcast_to(np.asarray(z0, float), (n,))
    z1 = np.broadcast_to(np.asarray(z1, float), (n,))
    e = esp / 2
    if arredondado:
        r = min(0.16, e)
        per = [(e, 0), (e, 1), (e * 0.75, 1), (0, 1), (-e * 0.75, 1), (-e, 1), (-e, 0)]
        dz = [0, -r, -r * 0.35, 0, -r * 0.35, -r, 0]
    elif capa is not None:
        per = [(e, 0), (e, 1), (e + sal, 1), (e + sal, 1), (-e - sal, 1), (-e - sal, 1), (-e, 1), (-e, 0)]
        dz = [0, -hcapa, -hcapa, 0, 0, -hcapa, -hcapa, 0]
    else:
        per = [(e, 0), (e, 1), (-e, 1), (-e, 0)]
        dz = [0, 0, 0, 0]
    cols = [np.column_stack([K.desvio(pts, o), (z0 if t == 0 else z1) + d]) for (o, t), d in zip(per, dz)]
    U = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]) + pts[0][0] * 0.61
    V = [cols[0][:, 2]]      # à volta do perfil: a cota no pano de fora e o desenvolvimento daí para a frente
    for a_, b_ in zip(cols, cols[1:]):
        V.append(V[-1] + np.linalg.norm(b_ - a_, axis=1))
    for j in range(len(cols) - 1):
        mt = capa if (capa is not None and 1 <= j <= len(cols) - 3) else mat
        for i in range(n - 1):
            m.face([cols[j][i], cols[j][i + 1], cols[j + 1][i + 1], cols[j + 1][i]], mt,
                   uv=[(U[i], V[j][i]), (U[i + 1], V[j][i + 1]), (U[i + 1], V[j + 1][i + 1]), (U[i], V[j + 1][i])])
    m.face([c[0] for c in cols], mat)
    m.face([c[-1] for c in cols][::-1], mat)


class Face:
    """Fachada: origem o (x, y) na face, normal n para fora; s para a direita de quem olha de fora."""

    def __init__(self, m, o, n):
        self.m, self.o, self.n = m, v2(o), un(n)
        self.u = np.array([-self.n[1], self.n[0]])

    @classmethod
    def entre(cls, m, a, b):
        """Fachada de a (à esquerda de quem olha de fora) para b (à direita); s = 0 em a. Devolve (face, comprimento)."""
        a, b = v2(a), v2(b)
        u = un(b - a)
        f = cls(m, a, (u[1], -u[0]))
        return f, float(np.linalg.norm(b - a))

    def p(self, s, z, d=0.0):
        q = self.o + self.u * s + self.n * d
        return (q[0], q[1], z)

    def extrudir(self, g, d0, d1, mat, tras=False, frente=True, lado=None):
        """Polígono (s, z) extrudido de d0 a d1 (d1 é a frente)."""
        g = shapely.Polygon(g) if not hasattr(g, "geom_type") else g
        g = shapely.make_valid(g)
        for t in triangulos(g):
            if frente:
                self.m.face([self.p(s, z, d1) for s, z in t], mat)
            if tras:
                self.m.face([self.p(s, z, d0) for s, z in t][::-1], mat)
        for a in aneis(g):
            for p, q in zip(a, np.roll(a, -1, 0)):
                self.m.face([self.p(*p, d0), self.p(*q, d0), self.p(*q, d1), self.p(*p, d1)], mat if lado is None else lado)

    def bloco(self, s0, s1, z0, z1, d0, d1, mat):
        self.extrudir(shapely.box(min(s0, s1), z0, max(s0, s1), z1), min(d0, d1), max(d0, d1), mat, tras=True)

    def parede(self, g, vaos=(), mat=ALV, d=0.0):
        """Pano (s, z) com vãos abertos: cada vão é dict(g=polígono, prof=recuo, fundo=material ou None, lado=material)."""
        g = shapely.Polygon(g) if not hasattr(g, "geom_type") else g
        for v in vaos:
            g = g.difference(v["g"])
        for t in triangulos(g):
            self.m.fixas[len(self.m.f)] = (*self.n, 0)
            self.m.face([self.p(s, z, d) for s, z in t], mat)
        for v in vaos:
            pr = v.get("prof", 0.35)
            for a in aneis(v["g"]):
                for p, q in zip(a, np.roll(a, -1, 0)):
                    self.m.face([self.p(*p, d - pr), self.p(*q, d - pr), self.p(*q, d), self.p(*p, d)], v.get("lado", CAN))
            if v.get("fundo") is not None:
                for t in triangulos(v["g"]):
                    self.m.fixas[len(self.m.f)] = (*self.n, 0)
                    self.m.face([self.p(s, z, d - pr) for s, z in t], v["fundo"])

    def moldura(self, g, larg, d0, d1, mat=CAN, base=True):
        """Moldura de cantaria à volta de um vão (s, z); sem `base` não passa por baixo da soleira."""
        r = g.buffer(larg, join_style="mitre").difference(g)
        if not base:
            r = r.intersection(shapely.box(-1e4, g.bounds[1], 1e4, 1e4))
        self.extrudir(r, d0, d1, mat)

    def aduelas(self, s0, z0, r, omb, larg, d1, n=11, mat=ADU, ombreiras=True, fecho=0.05, d0=0.0):
        """Arco de cantaria com as aduelas e os silhares das ombreiras à vista: juntas abertas de 12 mm sobre um fundo
        recuado, para se lerem como na fotografia."""
        zn = z0 + omb
        a = np.linspace(0, math.pi, 25)
        fora_ = [(s0 + (r + larg - 0.02) * math.cos(t), zn + (r + larg - 0.02) * math.sin(t)) for t in a]
        den = [(s0 + r * math.cos(t), zn + r * math.sin(t)) for t in a]
        self.extrudir(shapely.Polygon(fora_ + den[::-1]), d0, d0 + (d1 - d0) * 0.45, ARF)
        j = 0.011
        for k in range(n):
            t0, t1 = math.pi * k / n, math.pi * (k + 1) / n
            R = r + larg + (fecho if k == n // 2 else 0.0)
            tt = np.linspace(t0, t1, 4)
            q = [(s0 + R * math.cos(t), zn + R * math.sin(t)) for t in np.linspace(t0 + j / R, t1 - j / R, 4)]
            q += [(s0 + r * math.cos(t), zn + r * math.sin(t)) for t in np.linspace(t1 - j / r, t0 + j / r, 4)]
            self.extrudir(shapely.Polygon(q), d0, d1, mat)
        if ombreiras:
            m_ = max(1, int(round(omb / 0.5)))
            for sg in (-1, 1):
                a0, a1 = sorted((s0 + sg * r, s0 + sg * (r + larg * 0.76)))
                self.extrudir(shapely.box(a0, z0, a1, zn), d0, d0 + (d1 - d0) * 0.45, ARF)
                for k in range(m_):
                    b0, b1 = sorted((s0 + sg * r, s0 + sg * (r + larg * (1.0 if k % 2 else 0.78))))
                    self.extrudir(shapely.box(b0, z0 + omb * k / m_ + j, b1, z0 + omb * (k + 1) / m_ - j), d0, d1, mat)

    def grade(self, g, d, passo=0.17, esp=0.03, mat=FER):
        """Grade de ferro (barras verticais e duas travessas) num vão retangular."""
        s0, z0, s1, z1 = g.bounds
        n = max(2, int(round((s1 - s0) / passo)))
        for k in range(1, n):
            s = s0 + (s1 - s0) * k / n
            self.extrudir(shapely.box(s - esp / 2, z0, s + esp / 2, z1), d - esp, d, mat)
        nh = max(2, int(round((z1 - z0) / (1.6 * passo))))
        for k in range(1, nh):
            z = z0 + (z1 - z0) * k / nh
            self.extrudir(shapely.box(s0, z - esp / 2, s1, z + esp / 2), d - esp, d + 0.01, mat)

    def janela(self, s, z0, w, h, mold=0.18, prof=0.35, fundo=SOM, grade=False, sal=0.06):
        """Vão retangular com moldura; devolve o dict para `parede`."""
        g = shapely.box(s - w / 2, z0, s + w / 2, z0 + h)
        if mold:
            self.moldura(g, mold, 0.0, sal)
        if grade:
            self.grade(g, -0.08)
        return dict(g=g, prof=prof, fundo=fundo)


def arco(s0, z0, r, omb, k=16, ry=None):
    """Polígono (s, z) de um vão em arco: meia largura r, nascença a omb acima de z0, flecha ry (r por omissão)."""
    ry = r if ry is None else ry
    a = np.linspace(0, math.pi, k + 1)
    return shapely.Polygon([(s0 - r, z0), (s0 + r, z0)] + [(s0 + r * math.cos(t), z0 + omb + ry * math.sin(t)) for t in a])


def varrer_perfil(m, perfil, caminho, mat, fechado=False, dentro=None):
    """Varre um perfil [(s, h)] ao longo de um caminho [(x, y, z)] (planos verticais em mitra): túneis e cordões.
    s para a direita de quem percorre o caminho. `dentro`: altura do eixo para onde as faces olham (túneis)."""
    C = np.asarray(caminho, float)
    n = len(C)
    cols = []
    for s, h in perfil:
        xy = K.desvio(C[:, :2], -s)
        cols.append(np.column_stack([xy, C[:, 2] + h]))
    k = len(cols)
    mats = mat if isinstance(mat, (list, tuple)) else [mat] * k
    U = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    V = np.concatenate([[0], np.cumsum([math.dist(p, q) for p, q in zip(perfil, perfil[1:] + perfil[:1])])])
    for j in range(k if fechado else k - 1):
        A, B = cols[j], cols[(j + 1) % k]
        for i in range(n - 1):
            if dentro is not None:
                eixo = (C[i] + C[i + 1]) / 2 + [0, 0, dentro]
                m.fixas[len(m.f)] = tuple(un(eixo - (A[i] + A[i + 1] + B[i + 1] + B[i]) / 4))
            m.face([A[i], A[i + 1], B[i + 1], B[i]], mats[j], uv=[(U[i], V[j]), (U[i + 1], V[j]), (U[i + 1], V[j + 1]), (U[i], V[j + 1])])
    return cols


def cilindro(m, c, r, z0, z1, mat, k=16, r1=None, topo=True):
    m.cilindro(c, r, z0, z1, mat, k=k, r1=r1, topo=topo)


def degraus(m, a, b, larg, n, z0, z1, zbase, mat=CAN):
    """Lanço de n degraus verdadeiros de a (em baixo, z0) para b (em cima, z1), centrado na linha a-b; cada degrau é um
    bloco até zbase."""
    a, b = v2(a), v2(b)
    u = un(b - a)
    w = np.array([-u[1], u[0]]) * larg / 2
    L = float(np.linalg.norm(b - a))
    for i in range(n):
        q0, q1 = a + u * L * i / n, a + u * L * (i + 1) / n
        z = z0 + (z1 - z0) * (i + 1) / n
        m.prisma([q0 - w, q1 - w, q1 + w, q0 + w], zbase, z, mat)


def nivelar(poly, z, margem=0.0, so_baixar=False, so_subir=False):
    """Pede ao terreno a cota z (número ou função z(x, y)) dentro do polígono, com transição de `margem` metros."""
    g = shapely.Polygon(poly) if not hasattr(poly, "geom_type") else poly
    x0, y0, x1, y1 = g.buffer(margem + 0.01).bounds

    def f(x, y, zz):
        k = np.nonzero((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))[0]
        if not len(k):
            return zz
        d = shapely.distance(g, shapely.points(x[k], y[k]))
        p = np.clip(1 - d / margem, 0, 1) if margem > 0 else (d <= 1e-6).astype(float)
        novo = zz[k] * (1 - p) + (z(x[k], y[k]) if callable(z) else z) * p
        if so_baixar:
            novo = np.minimum(novo, zz[k])
        if so_subir:
            novo = np.maximum(novo, zz[k])
        zz = zz.copy()
        zz[k] = np.where(p > 0, novo, zz[k])
        return zz
    EDICOES.append(f)


def plano3(p, q, r):
    """Função z(x, y) do plano que passa por três pontos (x, y, z)."""
    A = np.array([[*p[:2], 1], [*q[:2], 1], [*r[:2], 1]], float)
    a, b, c = np.linalg.solve(A, [p[2], q[2], r[2]])
    return lambda x, y: a * np.asarray(x) + b * np.asarray(y) + c


def evitar(poly):
    """Sem casas nem árvores aqui."""
    g = shapely.Polygon(poly) if not hasattr(poly, "geom_type") else poly
    for p in shapely.get_parts(g):
        K.EVITAR.append(np.array(p.exterior.coords)[:-1])


class Loc:
    """Referencial de uma peça: origem o, n para fora, s para a direita de quem olha de fora, t ao longo de n."""

    def __init__(self, o, n):
        self.o, self.n = v2(o), un(n)
        self.u = np.array([-self.n[1], self.n[0]])

    def p(self, s, t):
        return self.o + self.u * s + self.n * t

    def pts(self, q):
        return np.array([self.p(*c) for c in q])

    def poly(self, q):
        return shapely.Polygon(self.pts(q))

    def st(self, x, y):
        r = np.stack([np.asarray(x) - self.o[0], np.asarray(y) - self.o[1]], -1)
        return r @ self.u, r @ self.n


def interp_t(loc, ts, zs):
    """Cota que varia só ao longo de t num referencial Loc."""
    return lambda x, y: np.interp(loc.st(x, y)[1], ts, zs)


def armas(f, s, z, h, d, mat=FRO):
    """Armas em alto-relevo (F08, F11): cartela de volutas à volta de um campo fundo com o escudo, coroa fechada de
    arcos por cima e uma carranca com folhagem por baixo. h = altura total."""
    P = lambda pts: shapely.Polygon([(s + x * h, z + y * h) for x, y in pts])
    circ = lambda x, y, r, q=6: shapely.Point(s + x * h, z + y * h).buffer(r * h, quad_segs=q)
    caixa = lambda x0, y0, x1, y1: shapely.box(s + x0 * h, z + y0 * h, s + x1 * h, z + y1 * h)
    e = lambda g, d0, d1: f.extrudir(g, d + d0, d + d1, mat)
    cr = h / 2.0          # os relevos crescem com o tamanho
    campo = caixa(-0.19, 0.27, 0.19, 0.67)
    cart = shapely.union_all([caixa(-0.30, 0.14, 0.30, 0.70)] + [circ(sg * x, y, r) for sg in (-1, 1) for x, y, r in
                             ((0.29, 0.66, 0.085), (0.32, 0.52, 0.06), (0.30, 0.39, 0.075), (0.33, 0.25, 0.07), (0.24, 0.12, 0.10), (0.10, 0.07, 0.09))])
    e(cart.difference(campo), 0.0, 0.17 * cr)
    f.extrudir(shapely.union_all([cart, campo, caixa(-0.26, 0.6, 0.26, 0.98)]).buffer(0.035 * h, join_style="round"), d, d + 0.035 * cr, ARM)     # sujidade à volta do relevo: lê-se de frente
    for sg in (-1, 1):       # volutas e folhas em ressalto
        for x, y, r, k in ((0.29, 0.665, 0.062, 0.30), (0.265, 0.545, 0.05, 0.27), (0.27, 0.42, 0.058, 0.31), (0.29, 0.26, 0.055, 0.28), (0.235, 0.12, 0.072, 0.31), (0.11, 0.085, 0.055, 0.27)):
            e(circ(sg * x, y, r), 0.17 * cr, k * cr)
            e(circ(sg * x, y, r * 0.45, 4), k * cr, (k + 0.05) * cr)
    e(P([(-0.09, 0.02), (0.09, 0.02), (0.12, 0.13), (0.07, 0.21), (-0.07, 0.21), (-0.12, 0.13)]), 0.05 * cr, 0.34 * cr)
    a = np.linspace(0, math.pi, 9)
    esc = lambda w, y0, y1: P([(-w, y1), (-w, y0 + w)] + [(-w * math.cos(t), y0 + w - w * math.sin(t)) for t in a[1:-1]] + [(w, y0 + w), (w, y1)])
    e(esc(0.125, 0.31, 0.58), 0.05 * cr, 0.12 * cr)
    e(esc(0.09, 0.345, 0.555), 0.12 * cr, 0.16 * cr)
    # coroa: aro, cinco florões e os arcos que fecham em cima
    e(P([(-0.24, 0.70), (0.24, 0.70), (0.27, 0.78), (-0.27, 0.78)]), 0.0, 0.36 * cr)
    e(P([(-0.24, 0.78)] + [(-0.25 * math.cos(t), 0.78 + 0.17 * math.sin(t)) for t in a] + [(0.24, 0.78)]), 0.0, 0.22 * cr)
    for x, y in ((-0.23, 0.83), (-0.125, 0.89), (0.0, 0.92), (0.125, 0.89), (0.23, 0.83)):
        e(shapely.box(s + (x - 0.028) * h, z + 0.78 * h, s + (x + 0.028) * h, z + y * h), 0.22 * cr, 0.34 * cr)
        e(circ(x, y, 0.045, 3), 0.05 * cr, 0.38 * cr)
    e(circ(0, 0.965, 0.04, 4), 0.1 * cr, 0.3 * cr)
