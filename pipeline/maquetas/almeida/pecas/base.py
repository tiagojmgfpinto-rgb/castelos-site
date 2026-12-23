"""Base comum das peças da 0.9: ligação ao construir.py, materiais e as formas que se repetem.

O construir.py chama `ligar(globals())` antes de tudo; daí para a frente `K.Malha`, `K.cota`, `K.GRUPOS`... são os
nomes dele. Cada módulo de peça tem `preparar()` (antes do terreno: o que muda no chão) e `construir()` (a malha).

O que uma peça pode pedir ao terreno (construir_terreno lê estas listas):
  EDICOES   funções f(X, Y, Z) que mudam a grelha do relevo (0,5 m) antes da malha;
  BURACOS   polígonos que saem da malha do chão, porque a peça tem chão próprio por cima de toda essa área;
  CHAO      (classe, polígono): correções às classes do dados/chao.json;
  EXATOS    (polígono, f(x, y, z)): cota exata dos vértices da malha dentro do polígono, depois da triangulação;
  DENSOS    polígonos onde entram todos os nós da grelha; PONTOS, pontos soltos (x, y).

Coordenadas: x este, y norte, z altitude. Nas fachadas (Face): s para a DIREITA de quem olha de fora, z para cima,
d para fora.
"""
import math

import numpy as np
import shapely


class Contexto:
    def __getattr__(self, k):
        return self.__dict__["g"][k]


K = Contexto()
EDICOES, BURACOS, CHAO, EXATOS, DENSOS, PONTOS = [], [], [], [], [], []

# materiais das peças, por índice (a mesma lista em todos os objetos; os que não se usam não entram no GLB)
MAT = ["cantaria", "alvenaria", "sombra", "madeira_verde", "madeira", "cal", "ferro", "vidro", "laje", "telha_quartel",
       "relva", "cantaria_lisa", "corten", "metal", "lajeado_peca", "calcada_peca", "terra_peca", "buxo", "pedra_solta", "madeira_cinza"]
CAN, ALV, SOM, MV, MAD, CAL, FER, VID, LAJ, TEL, REL, LIS, COR, MET, LJD, CLC, TER, BUX, SOL, MDC = range(len(MAT))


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


def tampo(m, g, z, mat):
    """Superfície horizontal ou inclinada: z número ou função z(x, y)."""
    zf = _f(z)
    for t in triangulos(g):
        if (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[1][1] - t[0][1]) * (t[2][0] - t[0][0]) < 0:
            t = t[::-1]
        m.face([(x, y, zf(x, y)) for x, y in t], mat)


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
        tampo(m, g, z0, mat)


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
    for j in range(len(cols) - 1):
        mt = capa if (capa is not None and 1 <= j <= len(cols) - 3) else mat
        for i in range(n - 1):
            m.face([cols[j][i], cols[j][i + 1], cols[j + 1][i + 1], cols[j + 1][i]], mt)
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
            self.m.face([self.p(s, z, d) for s, z in t], mat)
        for v in vaos:
            pr = v.get("prof", 0.35)
            for a in aneis(v["g"]):
                for p, q in zip(a, np.roll(a, -1, 0)):
                    self.m.face([self.p(*p, d - pr), self.p(*q, d - pr), self.p(*q, d), self.p(*p, d)], v.get("lado", CAN))
            if v.get("fundo") is not None:
                for t in triangulos(v["g"]):
                    self.m.face([self.p(s, z, d - pr) for s, z in t], v["fundo"])

    def moldura(self, g, larg, d0, d1, mat=CAN, base=True):
        """Moldura de cantaria à volta de um vão (s, z); sem `base` não passa por baixo da soleira."""
        r = g.buffer(larg, join_style="mitre").difference(g)
        if not base:
            r = r.intersection(shapely.box(-1e4, g.bounds[1], 1e4, 1e4))
        self.extrudir(r, d0, d1, mat)

    def grade(self, g, d, passo=0.17, esp=0.03, mat=FER):
        """Grade de ferro (barras verticais e duas travessas) num vão retangular."""
        s0, z0, s1, z1 = g.bounds
        n = max(2, int(round((s1 - s0) / passo)))
        for k in range(1, n):
            s = s0 + (s1 - s0) * k / n
            self.extrudir(shapely.box(s - esp / 2, z0, s + esp / 2, z1), d - esp, d, mat)
        for f in (0.3, 0.7):
            z = z0 + (z1 - z0) * f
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


def varrer_perfil(m, perfil, caminho, mat, fechado=False):
    """Varre um perfil [(s, h)] ao longo de um caminho [(x, y, z)] (planos verticais em mitra): túneis e cordões.
    s para a direita de quem percorre o caminho."""
    C = np.asarray(caminho, float)
    n = len(C)
    cols = []
    for s, h in perfil:
        xy = K.desvio(C[:, :2], -s)
        cols.append(np.column_stack([xy, C[:, 2] + h]))
    k = len(cols)
    mats = mat if isinstance(mat, (list, tuple)) else [mat] * k
    for j in range(k if fechado else k - 1):
        A, B = cols[j], cols[(j + 1) % k]
        for i in range(n - 1):
            m.face([A[i], A[i + 1], B[i + 1], B[i]], mats[j])
    return cols


def tunel(m, caminho, r, omb, mat=ALV, chao=CLC, k=12):
    """Passagem abobadada ao longo de um caminho (x, y, z do chão): paredes, abóbada de volta perfeita e chão."""
    a = np.linspace(0, math.pi, k + 1)
    per = [(r, 0.0), (r, omb)] + [(r * math.cos(t), omb + r * math.sin(t)) for t in a[1:-1]] + [(-r, omb), (-r, 0.0)]
    varrer_perfil(m, per, caminho, mat)
    varrer_perfil(m, [(-r, 0.0), (r, 0.0)], caminho, chao)


def cilindro(m, c, r, z0, z1, mat, k=16, r1=None, topo=True):
    m.cilindro(c, r, z0, z1, mat, k=k, r1=r1, topo=topo)


def guarita(m, c, z0, frente, r=0.8, h=2.0, mat=CAN, misula=True, bola=True, k=20):
    """Guarita redonda de granito: mísula em anéis, fuste cilíndrico oco com porta aberta para o terrapleno (o lado
    contrário a `frente`) e três frestas, cornija saliente e cúpula. z0 = piso. Devolve a cota do remate."""
    c = v2(c)
    fr = un(frente)
    az = math.atan2(fr[1], fr[0])
    anel = lambda rr, z: [(c[0] + rr * math.cos(az + 2 * math.pi * (i + 0.5) / k), c[1] + rr * math.sin(az + 2 * math.pi * (i + 0.5) / k), z) for i in range(k)]

    def volta(r0, za, r1, zb, sectores=None):
        A, B = anel(r0, za), anel(r1, zb)
        for i in range(k):  # o sector i vai do vértice i ao i + 1
            if sectores is None or i in sectores:
                j = (i + 1) % k
                m.face([A[i], A[j], B[j], B[i]], mat)
    if misula:
        z, ant = z0 - 1.5, 0.12
        for rr, dz in ((0.30, 0.26), (0.36, 0.08), (0.56, 0.28), (0.62, 0.08), (0.80, 0.28), (0.86, 0.08), (1.0, 0.26), (1.12, 0.06), (1.12, 0.12)):
            volta(ant * r if ant < 0.2 else ant, z, rr * r, z + dz)
            ant, z = rr * r, z + dz
        volta(1.12 * r, z0, r, z0)
    else:
        volta(1.12 * r, z0 - 0.35, 1.12 * r, z0)
        volta(1.12 * r, z0, r, z0)
    m.face(anel(r, z0 + 0.02), mat)  # piso
    porta = {k // 2 - 1 - 1, k // 2 - 1, k // 2}  # sectores do lado de dentro
    todos = set(range(k))
    ri = r - 0.16
    hp = 1.7
    fresta = {k - 1, k // 4 - 1, (3 * k) // 4 - 1}
    for ra in (r, ri):
        volta(ra, z0, ra, z0 + 0.95, todos - porta)
        volta(ra, z0 + 0.95, ra, z0 + 1.5, todos - porta - fresta)
        volta(ra, z0 + 1.5, ra, z0 + hp, todos - porta)
        volta(ra, z0 + hp, ra, z0 + h)
    # fresta: só um terço da largura do sector fica aberto
    for i in fresta:
        for f0, f1 in ((0.0, 0.33), (0.67, 1.0)):
            A = [az + 2 * math.pi * (i + 0.5 + f) / k for f in (f0, f1)]
            for ra in (r, ri):
                m.face([(c[0] + ra * math.cos(A[0]), c[1] + ra * math.sin(A[0]), z0 + 0.95), (c[0] + ra * math.cos(A[1]), c[1] + ra * math.sin(A[1]), z0 + 0.95),
                        (c[0] + ra * math.cos(A[1]), c[1] + ra * math.sin(A[1]), z0 + 1.5), (c[0] + ra * math.cos(A[0]), c[1] + ra * math.sin(A[0]), z0 + 1.5)], mat)
    # ombreiras e verga da porta
    for i in (min(porta), max(porta) + 1):
        t = az + 2 * math.pi * (i + 0.5) / k
        m.face([(c[0] + ri * math.cos(t), c[1] + ri * math.sin(t), z0), (c[0] + r * math.cos(t), c[1] + r * math.sin(t), z0),
                (c[0] + r * math.cos(t), c[1] + r * math.sin(t), z0 + hp), (c[0] + ri * math.cos(t), c[1] + ri * math.sin(t), z0 + hp)], mat)
    volta(ri, z0 + hp, r, z0 + hp, porta)
    # cornija saliente
    z = z0 + h
    for ra, za, rb, zb in ((r, z - 0.14, r + 0.05, z - 0.14), (r + 0.05, z - 0.14, r + 0.05, z), (r + 0.05, z, r + 0.2, z + 0.1),
                           (r + 0.2, z + 0.1, r + 0.2, z + 0.2), (r + 0.2, z + 0.2, r + 0.02, z + 0.26)):
        volta(ra, za, rb, zb)
    zb, R, H = z + 0.26, r + 0.02, r * 1.0
    prev = (R, zb)
    for i in range(1, 7):
        f = math.pi / 2 * i / 6.4
        q = (R * math.cos(f), zb + H * math.sin(f))
        volta(*prev, *q)
        prev = q
    m.face(anel(*prev), mat)
    if bola:
        m.cilindro(c, 0.11, prev[1] - 0.02, prev[1] + 0.14, mat, k=8)
        m.esfera((c[0], c[1], prev[1] + 0.3), 0.19, mat, k=10)
        return prev[1] + 0.49
    return prev[1]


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


def nivelar(poly, z, margem=1.0, so_baixar=False, so_subir=False):
    """Pede ao terreno a cota z (número ou função z(X, Y)) dentro do polígono, com transição de `margem` metros."""
    g = shapely.Polygon(poly) if not hasattr(poly, "geom_type") else poly

    def f(X, Y, Z):
        x0, y0, x1, y1 = g.buffer(margem + 1).bounds
        c0, c1 = np.searchsorted(K.LXS, [x0, x1])
        r0, r1 = np.searchsorted(K.LYS, [y0, y1])
        Xs, Ys, Zs = X[r0:r1, c0:c1], Y[r0:r1, c0:c1], Z[r0:r1, c0:c1]
        d = shapely.distance(g, shapely.points(Xs.ravel(), Ys.ravel())).reshape(Xs.shape)
        p = np.clip(1 - d / max(margem, 1e-6), 0, 1) if margem > 0 else (d <= 0).astype(float)
        alvo = z(Xs, Ys) if callable(z) else z
        novo = Zs * (1 - p) + alvo * p
        if so_baixar:
            novo = np.minimum(novo, Zs)
        if so_subir:
            novo = np.maximum(novo, Zs)
        Zs[p > 0] = novo[p > 0]
    EDICOES.append(f)


def plano3(p, q, r):
    """Função z(x, y) do plano que passa por três pontos (x, y, z)."""
    A = np.array([[*p[:2], 1], [*q[:2], 1], [*r[:2], 1]], float)
    a, b, c = np.linalg.solve(A, [p[2], q[2], r[2]])
    return lambda x, y: a * np.asarray(x) + b * np.asarray(y) + c


def buraco(poly, folga=0.0):
    g = shapely.Polygon(poly) if not hasattr(poly, "geom_type") else poly
    BURACOS.append(g.buffer(-folga) if folga else g)
    return g


def evitar(poly):
    """Sem casas nem árvores aqui."""
    g = shapely.Polygon(poly) if not hasattr(poly, "geom_type") else poly
    for p in shapely.get_parts(g):
        K.EVITAR.append(np.array(p.exterior.coords)[:-1])
