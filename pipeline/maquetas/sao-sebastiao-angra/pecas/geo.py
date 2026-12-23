"""Ferramentas de geometria da maqueta do Forte de São Sebastião.

Cena em metros: x para este, y para norte, z = altitude. Toda a obra é feita de polígonos com vértices medidos e
planos explícitos (nunca da malha do LiDAR), por isso as arestas saem retas por construção.
"""
import math

import bpy  # noqa: I001 (o bpy tem de vir antes do mathutils)
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

OBJETOS = []      # (nome, grupo) de tudo o que foi criado
GRUPOS = {}
MATS = {}
METROS = {}        # metros que a imagem de cada material cobre
RODAR = {}         # direção (graus) em que corre a imagem dos pisos de cada material
PENDENTE = set()   # materiais cuja imagem sobe sempre a pendente (telha)


# ---------------------------------------------------------------- vetores e planos

def v2(p):
    return np.asarray(p, float)[:2]


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def esq(u):
    """Normal à esquerda de u."""
    return np.array([-u[1], u[0]])


def dir_(u):
    """Normal à direita de u."""
    return np.array([u[1], -u[0]])


def cruz(a, b, c, d):
    """Interseção das retas ab e cd (2D)."""
    a, b, c, d = map(v2, (a, b, c, d))
    r, s = b - a, d - c
    k = r[0] * s[1] - r[1] * s[0]
    t = ((c - a)[0] * s[1] - (c - a)[1] * s[0]) / k
    return a + t * r


def plano(p, q, r):
    """Função z(x, y) do plano por três pontos (x, y, z)."""
    p, q, r = (np.asarray(k, float) for k in (p, q, r))
    n = np.cross(q - p, r - p)
    return lambda x, y: p[2] - (n[0] * (x - p[0]) + n[1] * (y - p[1])) / n[2]


def rampa(a, b, za, zb, fixo=False):
    """z linear ao longo de a→b (constante na transversal); fixo=True não extrapola."""
    a, b = v2(a), v2(b)
    d = b - a
    L2 = d @ d

    def f(x, y):
        t = ((x - a[0]) * d[0] + (y - a[1]) * d[1]) / L2
        if fixo:
            t = min(max(t, 0), 1)
        return za + (zb - za) * t
    return f


def zf(z):
    return z if callable(z) else (lambda x, y, z=float(z): z)


def mais(z, d):
    f = zf(z)
    return lambda x, y: f(x, y) + d


def pol(p):
    """Polígono shapely válido, a partir de pontos ou de outra geometria."""
    g = p if hasattr(p, "geom_type") else Polygon([tuple(v2(q)) for q in p])
    return g if g.is_valid else g.buffer(0)


def faixa(linha, d0, d1):
    """Polígono entre as paralelas a `linha` às distâncias d0 e d1 (positivo = à esquerda), esquinas em mitra."""
    a, b = paralela(linha, d0), paralela(linha, d1)
    return Polygon(np.vstack([a, b[::-1]])).buffer(0)


def paralela(linha, d):
    linha = [v2(p) for p in linha]
    n = len(linha)
    ds = d if np.ndim(d) else [d] * (n - 1)      # uma distância por troço
    out = []
    for i in range(n):
        if i == 0:
            out.append(linha[0] + esq(unit(linha[1] - linha[0])) * ds[0])
        elif i == n - 1:
            out.append(linha[-1] + esq(unit(linha[-1] - linha[-2])) * ds[-1])
        else:
            u, w = unit(linha[i] - linha[i - 1]), unit(linha[i + 1] - linha[i])
            if abs(u[0] * w[1] - u[1] * w[0]) < 1e-3:
                out.append(linha[i] + esq(u) * ds[i])
            else:
                a, b = linha[i - 1] + esq(u) * ds[i - 1], linha[i] + esq(w) * ds[i]
                out.append(cruz(a, a + u, b, b + w))
    return np.array(out)


def caixa(c, u, lu, lv):
    """Retângulo centrado em c, lado lu ao longo de u."""
    c, u = v2(c), unit(v2(u))
    w = esq(u)
    return Polygon([c + s * u * lu / 2 + t * w * lv / 2 for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def circulo(c, r, k=24, a0=0.0):
    return Polygon([(c[0] + r * math.cos(a0 + 2 * math.pi * i / k), c[1] + r * math.sin(a0 + 2 * math.pi * i / k)) for i in range(k)])


def partes(g):
    return [p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area > 1e-5]


def limpa(g, tol=0.004):
    """Tira vértices repetidos ou alinhados (as faces ficam sem lascas)."""
    return g.simplify(tol) if tol else g


def uv_metros(Q, mat):
    """Coordenadas da imagem em metros: nos pisos, a planta; nas paredes e nas águas, ao longo da horizontal e a subir. Todas as
    faces do mesmo plano ficam com a mesma origem, por isso a imagem corre sem costuras ao longo de um pano."""
    n = np.zeros(3)
    for i in range(1, len(Q) - 1):
        n += np.cross(Q[i] - Q[0], Q[i + 1] - Q[0])
    n = unit(n)
    h = math.hypot(n[0], n[1])
    if h < (0.02 if mat in PENDENTE else 0.69):
        a = math.radians(RODAR.get(mat, 0))
        c, s = math.cos(a), math.sin(a)
        return [(p[0] * c + p[1] * s, -p[0] * s + p[1] * c) for p in Q]
    t = np.array([-n[1], n[0], 0]) / h
    b = np.cross(n, t)
    b = b if b[2] > 0 else -b
    return [(float(p @ t), float(p @ b)) for p in Q]


# ---------------------------------------------------------------- malhas

class Malha:
    """Acumula faces com material; cada face é orientada pela normal pedida."""

    def __init__(self, nome, grupo, elemento=None, liso=False):
        self.nome, self.grupo, self.elemento, self.liso = nome, grupo, elemento, liso
        self.v, self.f, self.m, self.uv = [], [], [], []
        self.c, self.cor0 = [], None      # cor por vértice (linear), que multiplica a imagem; cor0 liga-a e é a das faces de alvenaria sem cor própria

    def face(self, pts, mat, n=None, uv=None, cor=None):
        """`uv`: coordenadas da imagem em metros, uma por ponto; por omissão, a projeção da face (ver `uv_metros`)."""
        P = [np.asarray(p, float) for p in pts]
        k = [i for i, p in enumerate(P) if np.linalg.norm(p - P[i - 1]) > 1e-4]
        Q = [P[i] for i in k]
        if len(Q) < 3:
            return
        if uv is not None:
            uv = [uv[i] for i in k]
        if cor is not None:
            cor = [cor[i] for i in k]
        if n is not None:
            nn = np.zeros(3)
            for i in range(1, len(Q) - 1):
                nn += np.cross(Q[i] - Q[0], Q[i + 1] - Q[0])
            if np.linalg.norm(nn) < 1e-9:
                return
            if nn @ np.asarray(n, float) < 0:
                Q = Q[::-1]
                uv = uv[::-1] if uv is not None else None
                cor = cor[::-1] if cor is not None else None
        b = len(self.v)
        self.v += [tuple(p) for p in Q]
        self.c += [tuple(k) for k in cor] if cor is not None else [self.cor0 if self.cor0 and mat.startswith("alvenaria_zonas") else (1, 1, 1)] * len(Q)
        self.f.append(tuple(range(b, b + len(Q))))
        self.m.append(mat)
        self.uv.append(uv_metros(Q, mat) if uv is None else [tuple(q) for q in uv])

    # --- polígonos horizontais ou inclinados
    def tampa(self, g, z, mat, cima=True):
        z = zf(z)
        for p in partes(pol(g)):
            p = limpa(p)
            if not p.interiors and p.convex_hull.area - p.area < 1e-6 and len(p.exterior.coords) < 40:
                tris = [list(p.exterior.coords)[:-1]]
            else:
                tris = [list(t.exterior.coords)[:-1] for t in shapely.constrained_delaunay_triangles(p).geoms]
            for t in tris:
                self.face([(x, y, z(x, y)) for x, y in t], mat, (0, 0, 1 if cima else -1))

    def lados(self, g, z0, z1, mat, so=None):
        """Paredes verticais do contorno (e dos buracos) de g. `so(meio, normal)` filtra as arestas."""
        z0, z1 = zf(z0), zf(z1)
        for p in partes(pol(g)):
            p = shapely.geometry.polygon.orient(limpa(p), 1.0)
            for anel in [p.exterior, *p.interiors]:
                c = list(anel.coords)
                ls = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(c[:-1], c[1:])]
                curva = sum(k < 1.0 for k in ls) >= 8        # paredes curvas: a imagem corre seguida ao longo do anel
                cum = np.concatenate([[0], np.cumsum(ls)])
                for i, (a, b) in enumerate(zip(c[:-1], c[1:])):
                    u = np.array([b[0] - a[0], b[1] - a[1]])
                    L = np.linalg.norm(u)
                    if L < 1e-4:
                        continue
                    n = np.array([u[1], -u[0], 0]) / L
                    if so is not None and not so(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2), n):
                        continue
                    q = [(*a, z0(*a)), (*b, z0(*b)), (*b, z1(*b)), (*a, z1(*a))]
                    if max(q[3][2] - q[0][2], q[2][2] - q[1][2]) < 1e-4:
                        continue
                    self.face(q, mat, n, [(cum[i], q[0][2]), (cum[i + 1], q[1][2]), (cum[i + 1], q[2][2]), (cum[i], q[3][2])] if curva else None)

    def prisma(self, g, z0, z1, mat, mat_topo=None, fundo=False, topo=True):
        self.lados(g, z0, z1, mat)
        if topo:
            self.tampa(g, z1, mat_topo or mat)
        if fundo:
            self.tampa(g, z0, mat, cima=False)

    # --- paredes com vãos
    def chapa(self, A, B, contorno, mat, off=0.0, esp=0.0, vaos=(), mat_jamba=None, tras=False, incl=None):
        """Placa vertical no plano A→B (normal à direita), dada em (s, z). `off` = afastamento para fora da face;
        `esp` = espessura para dentro (faz as jambas dos vãos e, no contorno, os topos); `incl(z)` = recuo da parede
        inclinada, a cada cota."""
        A, B = v2(A), v2(B)
        u = unit(B - A)
        n = dir_(u)
        o0 = float(A @ u)             # panos seguidos na mesma linha ficam com a imagem a correr
        g = pol(contorno)
        for f in vaos:
            g = g.difference(pol(f))

        def p3(s, z, o):
            q = A + u * s + n * (o + (incl(z) if incl else 0))
            return (q[0], q[1], z)
        n3 = np.array([n[0], n[1], 0])
        for p in partes(g):
            p = limpa(p, 0.001)
            tris = shapely.constrained_delaunay_triangles(p).geoms
            for t in tris:
                c = list(t.exterior.coords)[:-1]
                self.face([p3(s, z, off) for s, z in c], mat, n3, [(s + o0, z) for s, z in c])
                if tras:
                    self.face([p3(s, z, off - esp) for s, z in c], mat, -n3)
            if esp:
                p = shapely.geometry.polygon.orient(p, 1.0)
                for k, anel in enumerate([p.exterior, *p.interiors]):
                    c = list(anel.coords)
                    for a, b in zip(c[:-1], c[1:]):
                        ds, dz = b[0] - a[0], b[1] - a[1]
                        nn = u * dz
                        self.face([p3(*a, off), p3(*b, off), p3(*b, off - esp), p3(*a, off - esp)],
                                  mat_jamba if (mat_jamba and k) else mat, (nn[0], nn[1], -ds))

    def caixa_s(self, A, B, s0, s1, z0, z1, o0, o1, mat):
        """Caixa em coordenadas de fachada: s0..s1, z0..z1, do afastamento o0 (dentro) ao o1 (fora)."""
        A, B = v2(A), v2(B)
        u = unit(B - A)
        n = dir_(u)
        q = [A + u * s + n * o for s, o in ((s0, o1), (s1, o1), (s1, o0), (s0, o0))]
        self.prisma(q, z0, z1, mat, fundo=True)

    # --- corpos de revolução e tubos
    def revolucao(self, c, perfil, mat, k=32, a0=0.0, a1=2 * math.pi):
        """Perfil [(r, z)] de baixo para cima, rodado em torno do eixo vertical por c."""
        ang = np.linspace(a0, a1, k + 1)
        rm, v0 = max(r_ for r_, _ in perfil), 0.0
        for (r0, z0), (r1, z1) in zip(perfil[:-1], perfil[1:]):
            v1 = v0 + math.hypot(r1 - r0, z1 - z0)
            for a, b in zip(ang[:-1], ang[1:]):
                m = (a + b) / 2
                nr, nz = (z1 - z0), -(r1 - r0)
                n = (math.cos(m) * nr, math.sin(m) * nr, nz)
                self.face([(c[0] + r0 * math.cos(a), c[1] + r0 * math.sin(a), z0),
                           (c[0] + r0 * math.cos(b), c[1] + r0 * math.sin(b), z0),
                           (c[0] + r1 * math.cos(b), c[1] + r1 * math.sin(b), z1),
                           (c[0] + r1 * math.cos(a), c[1] + r1 * math.sin(a), z1)], mat, n, [(a * rm, v0), (b * rm, v0), (b * rm, v1), (a * rm, v1)])
            v0 = v1

    def tubo(self, pts, r, mat, k=8, fechado=False):
        """Tubo de secção redonda ao longo de uma linha (cordões, corrimãos), com mitras."""
        P = [np.asarray(p, float) for p in pts]
        n = len(P)
        aneis = []
        for i in range(n):
            if fechado:
                d0, d1 = unit(P[i] - P[i - 1]), unit(P[(i + 1) % n] - P[i])
            else:
                d0 = unit(P[max(i, 1)] - P[max(i, 1) - 1])
                d1 = unit(P[min(i, n - 2) + 1] - P[min(i, n - 2)])
            t = unit(d0 + d1)
            lado = np.cross(t, (0, 0, 1))
            lado = unit(lado) if np.linalg.norm(lado) > 1e-3 else np.array([1.0, 0, 0])
            cima = np.cross(lado, t)
            e = 1 / max(0.35, float(t @ d0))
            aneis.append([P[i] + lado * e * r * math.cos(2 * math.pi * j / k) + cima * r * math.sin(2 * math.pi * j / k) for j in range(k)])
        voltas = n if fechado else n - 1
        s = 0.0
        for i in range(voltas):
            a, b = aneis[i], aneis[(i + 1) % n]
            ca, cb = sum(a) / k, sum(b) / k
            s1 = s + float(np.linalg.norm(cb - ca))
            w = 2 * math.pi * r / k
            for j in range(k):
                q = [a[j], a[(j + 1) % k], b[(j + 1) % k], b[j]]
                self.face(q, mat, sum(q) / 4 - (ca + cb) / 2, [(s, j * w), (s, (j + 1) * w), (s1, (j + 1) * w), (s1, j * w)])
            s = s1
        if not fechado:
            self.face(aneis[0], mat, P[0] - P[1])
            self.face(aneis[-1], mat, P[-1] - P[-2])

    def manga(self, c, eixo, perfil, d0, d1, mat, z=None, fora=False):
        """Extrude um perfil aberto [(t, z)] ao longo de um eixo horizontal (abóbadas): t para a esquerda do eixo.
        `z(d)` soma-se às cotas. As faces olham para dentro (ou para fora)."""
        c, e = v2(c), unit(v2(eixo))
        w = esq(e)
        zd = z or (lambda d: 0.0)
        m = np.mean(np.array(perfil), 0)

        def p(t, h, d):
            q = c + e * d + w * t
            return (q[0], q[1], h + zd(d))
        v = 0.0
        for (t0, h0), (t1, h1) in zip(perfil[:-1], perfil[1:]):
            v0, v = v, v + math.hypot(t1 - t0, h1 - h0)
            nt, nh = m[0] - (t0 + t1) / 2, m[1] - (h0 + h1) / 2
            s = -1 if fora else 1
            self.face([p(t0, h0, d0), p(t1, h1, d0), p(t1, h1, d1), p(t0, h0, d1)], mat, (s * w[0] * nt, s * w[1] * nt, s * nh),
                      [(d0, v0), (d0, v), (d1, v), (d1, v0)])

    def objeto(self):
        """Cria o objeto no Blender (vértices iguais soldados; arestas vivas pelo ângulo se liso)."""
        if not self.f:
            return None
        V = np.round(np.array(self.v), 4)
        uniq, inv = np.unique(V, axis=0, return_inverse=True)
        inv = inv.ravel()
        faces, mats, uvs, cores = [], [], [], []
        ini = np.cumsum([0] + [len(f) for f in self.f])
        for f, m, uv, i0 in zip(self.f, self.m, self.uv, ini):
            g = [int(inv[i]) for i in f]
            k = [i for i, q in enumerate(g) if q != g[i - 1]]
            g = [g[i] for i in k]
            if len(set(g)) >= 3 and len(set(g)) == len(g):
                faces.append(g)
                mats.append(m)
                e = METROS.get(m, 1.0)
                eu, ev = e if isinstance(e, tuple) else (e, e)
                uvs += [(uv[i][0] / eu, uv[i][1] / ev) for i in k]
                cores += [(*self.c[i0 + i], 1.0) for i in k]
        nomes = sorted(set(mats))
        me = bpy.data.meshes.new(self.nome)
        me.from_pydata([tuple(p) for p in uniq], [], faces)
        for m in nomes:
            me.materials.append(MATS[m])
        me.polygons.foreach_set("material_index", [nomes.index(m) for m in mats])
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.array(uvs, np.float32).ravel())
        if self.cor0:
            me.color_attributes.new("Cor", "FLOAT_COLOR", "CORNER").data.foreach_set("color", np.array(cores, np.float32).ravel())
        if me.validate():
            print('  malha corrigida (faces repetidas):', self.nome, len(faces), '->', len(me.polygons))
        me.update()
        if self.liso:
            me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
            me.set_sharp_from_angle(angle=math.radians(38))
        ob = bpy.data.objects.new(self.nome, me)
        bpy.context.scene.collection.objects.link(ob)
        if self.elemento:
            ob["elemento"] = self.elemento
        ob.parent = grupo(self.grupo)
        OBJETOS.append(ob)
        return ob


def grupo(nome):
    if nome not in GRUPOS:
        g = bpy.data.objects.new(f"{nome}_grupo", None)
        bpy.context.scene.collection.objects.link(g)
        GRUPOS[nome] = g
    return GRUPOS[nome]


# ---------------------------------------------------------------- formas (s, z) para vãos

def ret(s0, s1, z0, z1):
    return Polygon([(s0, z0), (s1, z0), (s1, z1), (s0, z1)])


def arco(s0, s1, z0, fecho, k=16):
    """Vão de arco de volta perfeita (ou abatido, se a altura não chegar)."""
    c, r = (s0 + s1) / 2, (s1 - s0) / 2
    h = min(r, fecho - z0)
    zi = fecho - h
    pts = [(s0, z0), (s1, z0)] + [(c + r * math.cos(t), zi + h * math.sin(t)) for t in np.linspace(0, math.pi, k + 1)]
    return Polygon(pts).buffer(0)


__all__ = ["OBJETOS", "GRUPOS", "MATS", "METROS", "RODAR", "PENDENTE", "v2", "unit", "esq", "dir_", "cruz", "plano", "rampa", "zf", "mais", "pol", "faixa",
           "paralela", "caixa", "circulo", "partes", "limpa", "Malha", "grupo", "ret", "arco", "np", "math", "shapely",
           "Polygon", "Point", "LineString", "bpy"]
