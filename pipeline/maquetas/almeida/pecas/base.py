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
VAZADOS = []    # chão das passagens que furam as pontes
DIREITOS = []   # pavimentos das peças que ficam como estão, mesmo inclinados (rampas)
PASSAGENS = []  # eixos (x, y, z do chão) dos túneis, para o verificar_chao.py
CORTES = []  # polígonos onde as escarpas do tracar.py saem, porque a peça tem o seu próprio pano

# materiais das peças, por índice (a mesma lista em todos os objetos; os que não se usam não entram no GLB)
MAT = ["cantaria", "alvenaria", "sombra", "madeira_verde", "madeira", "cal", "ferro", "vidro", "laje", "telha_quartel",
       "relva", "cantaria_lisa", "corten", "metal", "lajeado_peca", "calcada_peca", "terra_peca", "buxo", "pedra_solta", "madeira_cinza",
       "aduela", "capa_pedra", "cordao", "guarda_ponte", "tunel_pedra", "tunel_chao", "azulejo", "azul", "tosca", "guarita_pedra", "frontispicio", "armas_fundo", "armas_meio", "reboco_quartel", "ferro_grade", "escuro_passagem"]
CAN, ALV, SOM, MV, MAD, CAL, FER, VID, LAJ, TEL, REL, LIS, COR, MET, LJD, CLC, TER, BUX, SOL, MDC, ADU, CAP, COD, GUA, TUN, TCH, AZU, AZL, TOS, GTA, FRO, ARF, ARM, RBQ, GRD, ESP = range(len(MAT))
BOCAS = []  # bocas (x, y, z) das passagens: a sombra dos túneis cresce com a distância a elas


def ligar(g):
    K.__dict__["g"] = g


# A ortofoto e a nuvem LO-*.laz estão na quadrícula PT-TM06; a cena (e o lidar.npz) está orientada ao norte verdadeiro.
# Em Almeida a convergência dos meridianos é de 0,816°: a 250 m da origem são 3,6 m. Medido por ajuste do solo da nuvem
# ao MDT da cena (mediana 5 cm).
_C, _S = math.cos(math.radians(0.8164)), math.sin(math.radians(0.8164))


def tm(p):
    """Ponto(s) (x, y) ou polígono medidos na ortofoto ou na nuvem -> cena."""
    if hasattr(p, "geom_type"):
        return shapely.transform(p, tm)
    p = np.asarray(p, float)
    x, y = p[..., 0], p[..., 1]
    return np.stack([x * _C + y * _S + 0.117, -x * _S + y * _C + 0.22], -1)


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
    U = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    V = np.concatenate([[0], np.cumsum([math.dist(p, q) for p, q in zip(perfil, perfil[1:] + perfil[:1])])])
    for j in range(k if fechado else k - 1):
        A, B = cols[j], cols[(j + 1) % k]
        for i in range(n - 1):
            m.face([A[i], A[i + 1], B[i + 1], B[i]], mats[j], uv=[(U[i], V[j]), (U[i + 1], V[j]), (U[i + 1], V[j + 1]), (U[i], V[j + 1])])
    return cols


def tunel(m, caminho, r, omb, mat=TUN, chao=TCH, k=12, bocas=(0, -1)):
    """Passagem abobadada ao longo de um caminho (x, y, z do chão): paredes, abóbada de volta perfeita e chão."""
    PASSAGENS.append([[float(v) for v in p] for p in caminho])
    BOCAS.extend([float(v) for v in caminho[i]] for i in bocas)
    c = np.asarray(caminho, float)       # troços de c. 1,2 m, para a sombra crescer para dentro
    q = [c[0]]
    for a_, b_ in zip(c, c[1:]):
        n = max(1, int(np.linalg.norm(b_ - a_) / 1.2))
        q += [a_ + (b_ - a_) * i / n for i in range(1, n + 1)]
    caminho = q
    a = np.linspace(0, math.pi, k + 1)
    per = [(r, 0.0), (r, omb)] + [(r * math.cos(t), omb + r * math.sin(t)) for t in a[1:-1]] + [(-r, omb), (-r, 0.0)]
    varrer_perfil(m, per, caminho, mat)
    varrer_perfil(m, [(-r, 0.0), (r, 0.0)], caminho, chao)


def cilindro(m, c, r, z0, z1, mat, k=16, r1=None, topo=True):
    m.cilindro(c, r, z0, z1, mat, k=k, r1=r1, topo=topo)


def guarita(m, c, z0, frente, r=0.8, h=2.0, mat=GTA, misula=True, bola=True, k=20, raiz=0.0):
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
                w = 2 * math.pi * r / k
                dv = zb - za if abs(zb - za) > 0.05 else abs(r1 - r0)
                m.face([A[i], A[j], B[j], B[i]], mat, uv=[(i * w, za), (i * w + w, za), (i * w + w, za + dv), (i * w, za + dv)])
    if misula:
        z, ant = z0 - 1.5, 0.12
        for rr, dz in ((0.30, 0.26), (0.36, 0.08), (0.56, 0.28), (0.62, 0.08), (0.80, 0.28), (0.86, 0.08), (1.0, 0.26), (1.12, 0.06), (1.12, 0.12)):
            volta(ant * r if ant < 0.2 else ant, z, rr * r, z + dz)
            ant, z = rr * r, z + dz
        volta(1.12 * r, z0, r, z0)
        if raiz:      # o bico da mísula entra na aresta do cunhal
            A = anel(0.12 * r, z0 - 1.5)
            bico = (c[0] - fr[0] * raiz, c[1] - fr[1] * raiz, z0 - 2.1)
            for i in range(k):
                m.face([bico, A[(i + 1) % k], A[i]], mat)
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


def talude(loc, ss, t0, t1, z0, z1, classe="relva", alem=1.2):
    """Talude direito num referencial Loc: pé em t0(s) à cota z0(s), aresta em t1(s) à cota z1(s) (arrays ao longo de ss),
    com as duas linhas marcadas na malha (sem dentes) e o relevo medido a retomar `alem` metros atrás da aresta."""
    ss, t0, t1, z0, z1 = (np.asarray(v, float) for v in (ss, t0, t1, z0, z1))
    faixa = lambda a, c: loc.poly(list(zip(ss, a)) + list(zip(ss, c))[::-1])
    corpo = faixa(t0, t1)

    def z(x, y):
        s, t = loc.st(x, y)
        a, c = np.interp(s, ss, t0), np.interp(s, ss, t1)
        return np.interp(s, ss, z0) + (np.interp(s, ss, z1) - np.interp(s, ss, z0)) * np.clip((t - a) / (c - a), 0, 1)
    nivelar(faixa(t0 - 0.5, t1), z, 0.0)
    nivelar(faixa(t1, t1 + 0.05), z, alem)
    CHAO.append((classe, faixa(t0, t1 + 0.6)))
    EXATOS.append((corpo.buffer(0.01), lambda x, y, z_: z(x, y)))
    for s in np.arange(ss[0], ss[-1], 0.7):
        a, c = np.interp(s, ss, t0), np.interp(s, ss, t1)
        PONTOS.extend(tuple(loc.p(s, t)) for t in (a, (a + c) / 2, c))
    return corpo


def degrau(faixa, baixo=None, zb=None, alto=None, za=None):
    """Degrau vivo do terreno debaixo de um muro: a `faixa` (dentro da grossura do muro) sai da malha e os vértices dos
    dois lados ficam à cota do pé e do coroamento, sem triângulos inclinados a espreitar pela face."""
    BURACOS.append(faixa)
    DENSOS.append(faixa.buffer(1.3))
    if baixo is not None:
        EXATOS.append((baixo.buffer(0.02), lambda x, y, z: np.minimum(z, zb(x, y) if callable(zb) else zb)))
    if alto is not None:
        EXATOS.append((alto.buffer(0.02), lambda x, y, z: np.maximum(z, za(x, y) if callable(za) else za)))


def vazar(poly, z):
    """Chão de uma passagem por baixo de uma peça: tapa os buracos do terreno que lá caiam e põe-no liso à cota z.
    Aplica-se por cima de todas as outras cotas exatas."""
    VAZADOS.append((poly, z))
    DENSOS.append(poly.buffer(0.6))


def degrau_muro(linha, zb, za, lado=1, larg=0.17, faixa=1.5):
    """degrau() ao longo do eixo de um muro; lado = 1 se o fosso fica à esquerda da linha."""
    ln = shapely.LineString(linha)
    if zb is None:                       # o pé é o do terreno a 1,4 m do eixo
        pt = np.array([ln.interpolate(d).coords[0] for d in np.arange(0, ln.length, 0.5)])
        tg = np.gradient(pt, axis=0)
        tg /= np.linalg.norm(tg, axis=1)[:, None]
        fora = pt + lado * 1.4 * np.column_stack([-tg[:, 1], tg[:, 0]])

        def zb_(x, y):
            k = np.argmin(np.hypot(np.asarray(x)[:, None] - pt[:, 0], np.asarray(y)[:, None] - pt[:, 1]), axis=1)
            z = K.amostra(K.ZTER[0], fora[:, 0], fora[:, 1])
            return np.minimum.reduce([np.roll(z, i) for i in (-1, 0, 1)])[k]
        zb = zb_
    lat = lambda sg: ln.buffer(sg * faixa, single_sided=True, join_style="mitre").difference(ln.buffer(larg - 0.01, cap_style="flat"))
    degrau(ln.buffer(larg, cap_style="flat", join_style="mitre"), lat(lado), zb, lat(-lado) if za is not None else None, za)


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


def cortar_escarpas(esc):
    """Tira das escarpas os troços dentro dos polígonos CORTES; os valores por vértice interpolam-se nas pontas."""
    if not CORTES:
        return esc
    fora, ch = shapely.union_all(CORTES), ("topo", "pe", "aresta", "fim")
    sai = []
    for e in esc:
        ln = shapely.LineString(e["linha"])
        if not ln.intersects(fora):
            sai.append(e)
            continue
        q = np.array(e["linha"], float)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        for k, g in enumerate(shapely.get_parts(ln.difference(fora))):
            if g.length < 1.0:
                continue
            c = np.array(g.coords)
            sc = np.array([ln.project(shapely.Point(p)) for p in c])
            sai.append({**e, "id": f"{e['id']}{'abcdef'[k]}", "linha": c.tolist(), "comprimento": g.length, **{h: np.interp(sc, s, np.array(e[h], float)).tolist() for h in ch}})
    return sai


def faixa_lajes(m, linha, zf, larg=0.9, comp=1.4, sobe=0.012):
    """Faixa central de lajes de granito ao longo de uma linha, seguida da ponte para a calçada do acesso."""
    q = K.densificar(np.asarray(linha, float), comp)
    q[1:-1] = (q[:-2] + 2 * q[1:-1] + q[2:]) / 4       # as curvas sem bicos
    e, d = K.desvio(q, larg / 2), K.desvio(q, -larg / 2)
    for i in range(len(q) - 1):
        c = [e[i] + (e[i + 1] - e[i]) * 0.008, d[i] + (d[i + 1] - d[i]) * 0.008, d[i + 1], e[i + 1]]
        z = [float(zf(*p)) for p in c]
        m.prisma(c, [v - 0.25 for v in z], [v + sobe for v in z], LIS)


def vao_ponte(m, g, A, B, zbase, ztab, loc, t0, t1, nasc, flecha, mat=ALV):
    """Muros de uma ponte maciça furada por uma passagem: ombreiras, tímpanos por cima do vão, intradorso e, nas duas
    faces, o arco de aduelas (ou a verga direita, com flecha 0)."""
    def muro(p, q, za, zb):
        d = un(np.subtract(q, p))
        m.fixas[len(m.f)] = (d[1], -d[0], 0)
        m.face([(*p, za), (*q, za), (*q, float(ztab(*q)) if zb is None else zb), (*p, float(ztab(*p)) if zb is None else zb)], ALV if zb is None else mat)
    for a in aneis(g.difference(loc.poly([(-9, t0), (9, t0), (9, t1), (-9, t1)]))):
        for p, q in zip(a, np.roll(a, -1, 0)):
            na_ombreira = all(min(abs(loc.st(*c)[1] - t) for t in (t0, t1)) < 0.01 for c in (p, q))
            muro(p, q, zbase, nasc if na_ombreira else None)
    corte = lambda linha, t: np.array(shapely.LineString(linha).intersection(loc.poly([(-9, t), (9, t), (9, t + 1e-4)]).exterior.intersection(
        shapely.LineString(loc.pts([(-9, t), (9, t)])))).centroid.coords[0])
    a0, a1, b0, b1 = corte(A, t0), corte(A, t1), corte(B, t0), corte(B, t1)
    larg = t1 - t0
    f_ = np.linspace(0.0, 1.0, 13 if flecha else 2)
    if flecha:
        R = (larg ** 2 / 4 + flecha ** 2) / (2 * flecha)
        z_ = nasc + np.sqrt(np.maximum(R ** 2 - ((f_ - 0.5) * larg) ** 2, 0)) - (R - flecha)
    else:
        z_ = np.full(2, nasc)
    for i in range(len(f_) - 1):
        q = [(*(p0 + (p1 - p0) * f_[k]), z_[k]) for p0, p1, k in ((a0, a1, i), (a0, a1, i + 1), (b0, b1, i + 1), (b0, b1, i))]
        m.fixas[len(m.f)] = (0, 0, -1)
        m.face(q, mat)
    meio = (a0 + a1 + b0 + b1) / 4
    for p0, p1 in ((a0, a1), (b0, b1)):
        f, L = Face.entre(m, p0, p1)
        if f.n @ (meio - f.o) > 0:
            p0, p1 = p1, p0
            f, L = Face.entre(m, p0, p1)
        zt = [float(ztab(*p0)), float(ztab(*p1))]
        f.parede(shapely.Polygon([(s * L, z) for s, z in zip(f_, z_)] + [(L, zt[1]), (0, zt[0])]), (), ALV)
        if not flecha:
            f.bloco(-0.28, L + 0.28, nasc, nasc + 0.34, -0.2, 0.035, ADU)
            continue
        esc, n, e = L / larg, 9, 0.42          # aduelas radiais, com juntas de 12 mm
        ang = math.asin(larg / 2 / R)
        zc = nasc - (R - flecha)
        for k in range(n):
            t_ = np.linspace(-ang + 2 * ang * k / n + 0.006 / R, -ang + 2 * ang * (k + 1) / n - 0.006 / R, 3)
            pt = lambda r, t: ((larg / 2 + r * math.sin(t)) * esc, zc + r * math.cos(t))
            f.extrudir(shapely.Polygon([pt(R, t) for t in t_] + [pt(R + e, t) for t in t_[::-1]]), -0.1, 0.035, ADU)
        for lado in (0, 1):                    # silhares das ombreiras, alternados
            z0, k = zbase, 0
            while z0 < nasc - 0.1:
                z1, w = min(z0 + 0.46, nasc), (0.62 if k % 2 else 0.36)
                s0, s1 = (-w, 0.0) if lado == 0 else (L, L + w)
                f.bloco(s0, s1, z0 + 0.006, z1 - 0.006, -0.1, 0.03, ADU)
                z0, k = z1, k + 1


def ponte(m, esq, dir_, ztab, zbase, guarda=0.85, esp=0.5, chao=CLC, faixa=0.9, folga=0.0, segue=(), zsegue=None, passagem=None):
    """Ponte ou calçada maciça: esq e dir_ são os eixos das duas guardas (listas de (x, y)), ztab(x, y) a cota do
    tabuleiro. Muros a prumo até zbase; guardas de granito de topo arredondado; faixa central de lajes. `passagem` =
    dict(loc, t0, t1, nasc, flecha): vão que atravessa o maciço de t0 a t1, com nascença a essa cota (flecha 0 = verga)."""
    esq, dir_ = np.asarray(esq, float), np.asarray(dir_, float)
    e_ = (esp / 2 - 0.025) * (-1 if shapely.LinearRing([esq[0], esq[-1], dir_[0]]).is_ccw else 1)   # para fora do tabuleiro
    A, B = K.desvio(esq, e_), K.desvio(dir_, -e_)
    g = shapely.Polygon(np.vstack([A, B[::-1]]))
    g = shapely.polygons(shapely.get_coordinates(shapely.segmentize(g.exterior, 3.0)))
    if passagem is None:
        lados(m, g, zbase, ztab, ALV)
    else:
        vao_ponte(m, g, A, B, zbase, ztab, **passagem)
    tampo(m, g, ztab, chao)
    for q in (esq, dir_):
        q = K.densificar(q, 3.0)
        z = np.array([float(ztab(*p)) for p in q])
        murete(m, q, esp, z - 0.15, z + guarda, GUA, capa=CAP, arredondado=True)
    if faixa:
        f = np.linspace(0.0, 1.0, 25)
        ao = lambda ln: np.array([shapely.LineString(ln).interpolate(t, normalized=True).coords[0] for t in f])
        c = (ao(esq) + ao(dir_)) / 2
        if len(segue):          # a faixa continua na calçada, para lá do fim da ponte
            seg_ = np.asarray(segue, float)      # direita da boca da porta até à saída da ponte
            c = np.vstack([c[0] + (seg_[0] - c[0]) * np.linspace(0, 1, 25)[:-1, None], seg_])
        dentro_ = lambda x, y: g.distance(shapely.Point(x, y)) < 0.05 or zsegue is None
        faixa_lajes(m, c, lambda x, y: float(ztab(x, y)) if dentro_(x, y) else float(zsegue(x, y)), faixa)
    return g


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


def folhas(f, r, z0, h, d, mat=MAD):
    """Duas folhas de porta chapeadas, abertas para dentro e encostadas às paredes da passagem."""
    for sg in (-1, 1):
        f.bloco(sg * (r - 0.02), sg * (r - 0.12), z0 + 0.03, z0 + h, d - r + 0.05, d, mat)
        for k in range(1, 6):
            f.bloco(sg * (r - 0.12), sg * (r - 0.14), z0 + k * h / 6 - 0.04, z0 + k * h / 6 + 0.04, d - r + 0.08, d - 0.03, FER)
