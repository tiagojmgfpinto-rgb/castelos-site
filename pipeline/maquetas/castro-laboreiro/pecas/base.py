"""Ferramentas comuns das peças de Castro Laboreiro: ruído, acumulador de malhas e passagem para o Blender."""
import math

import numpy as np

rng_perm = {}


def _tabela(semente):
    if semente not in rng_perm:
        rng_perm[semente] = np.random.default_rng(semente).random((32, 32, 32)).astype(np.float32)
    return rng_perm[semente]


def ruido3(x, y, z, escala, semente):
    """Ruído de valor em 3D, 0 a 1, com interpolação suave."""
    g = _tabela(semente)
    out = 0.0
    u, v, w = (np.asarray(a, float) / escala for a in (x, y, z))
    i, j, k = np.floor(u).astype(int), np.floor(v).astype(int), np.floor(w).astype(int)
    f = [t - np.floor(t) for t in (u, v, w)]
    f = [t * t * (3 - 2 * t) for t in f]
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                p = (f[0] if a else 1 - f[0]) * (f[1] if b else 1 - f[1]) * (f[2] if c else 1 - f[2])
                out = out + p * g[(i + a) % 32, (j + b) % 32, (k + c) % 32]
    return out


def fbm3(x, y, z, escala, semente, oit=3):
    s, a, t = 0.0, 1.0, 0.0
    for o in range(oit):
        s = s + a * ruido3(x, y, z, escala / 2 ** o, semente + o)
        t += a
        a *= 0.5
    return s / t


class Malha:
    """Vértices, faces (polígonos), material por face e tom por vértice (multiplica a textura)."""

    def __init__(self):
        self.v, self.f, self.m, self.c = [], [], [], []
        self.s = []   # peças: (primeiro vértice, primeira face)
        self.d = []   # desvio da UV por face: cada pedra mostra outro bocado da textura
        self.n = []   # normal própria por vértice (None: a da malha)

    def face(self, pts, mat=0, tom=(1.0, 1.0, 1.0)):
        b = len(self.v)
        self.s.append((b, len(self.f)))
        self.v.extend((float(p[0]), float(p[1]), float(p[2])) for p in pts)
        self.c.extend([tuple(q) for q in tom] if np.ndim(tom) == 2 else [tom] * len(pts))
        self.n.extend([None] * len(pts))
        self.f.append(tuple(range(b, b + len(pts))))
        self.m.append(mat)
        self.d.append((0.0, 0.0))

    def solido(self, V, F, mat=0, tom=(1.0, 1.0, 1.0), N=None):
        """Malha indexada (vértices partilhados). tom: um para a peça ou um por vértice; N: normais por vértice."""
        b = len(self.v)
        self.s.append((b, len(self.f)))
        self.v.extend(tuple(map(float, p)) for p in V)
        self.c.extend([tuple(q) for q in tom] if np.ndim(tom) == 2 else [tom] * len(V))
        self.n.extend([tuple(q) for q in N] if N is not None else [None] * len(V))
        self.f.extend(tuple(b + i for i in f) for f in F)
        self.m.extend([mat] * len(F))
        self.d.extend([((b * 0.618) % 4.0, (b * 0.367) % 4.0)] * len(F))

    def prisma(self, base, z0, z1, mat=0, tom=(1.0, 1.0, 1.0), mat_topo=None, fundo=False):
        """Prisma sobre um polígono em planta; z0 e z1 podem ser um número ou um por vértice."""
        b = [np.asarray(p, float) for p in base]
        if sum(b[i][0] * b[(i + 1) % len(b)][1] - b[(i + 1) % len(b)][0] * b[i][1] for i in range(len(b))) < 0:
            b = b[::-1]
            z0 = z0[::-1] if np.ndim(z0) else z0
            z1 = z1[::-1] if np.ndim(z1) else z1
        n = len(b)
        z0 = list(z0) if np.ndim(z0) else [z0] * n
        z1 = list(z1) if np.ndim(z1) else [z1] * n
        V = [(p[0], p[1], z) for p, z in zip(b, z0)] + [(p[0], p[1], z) for p, z in zip(b, z1)]
        F = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
        self.solido(V, F, mat, tom)
        self.face(V[n:], mat if mat_topo is None else mat_topo, tom)
        if fundo:
            self.face(V[:n][::-1], mat, tom)

    def viga(self, a, b, larg, alt, mat=0, tom=(1.0, 1.0, 1.0)):
        """Barra de secção retangular entre dois pontos (eixo ao centro)."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        d = d / np.linalg.norm(d)
        r = np.cross(d, [0, 0, 1.0])
        r = np.array([1.0, 0, 0]) if np.linalg.norm(r) < 1e-3 else r / np.linalg.norm(r)
        u = np.cross(r, d)
        r, u = r * larg / 2, u * alt / 2
        V = [p + s * r + t * u for p in (a, b) for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        F = [(4, 5, 1, 0), (5, 6, 2, 1), (6, 7, 3, 2), (7, 4, 0, 3), (0, 1, 2, 3), (7, 6, 5, 4)]
        self.solido(V, F, mat, tom)


    def tirar_enterradas(self, chao, folga=-0.02, assente=None):
        """Tira as pedras que ficam inteiras debaixo do chão ou dentro dos penedos.
        assente(x, y): cota da superfície virada para cima (None se não houver), a regra do tecnico.py."""
        fim = self.s[1:] + [(len(self.v), len(self.f))]
        nova = [], [], [], [], [], []
        n = 0
        for (v0, f0), (v1, f1) in zip(self.s, fim):
            fundas = [q[2] < chao(q[0], q[1]) - folga for q in self.v[v0:v1]]
            pousa = [q[2] < c - 0.02 for q in self.v[v0:v1] if (c := assente(q[0], q[1])) is not None] if assente else []
            if all(fundas) or (len(fundas) > 8 and sum(fundas) > 0.9 * len(fundas)) or (len(pousa) > 3 and all(pousa)):
                n += 1
                continue
            d = len(nova[0]) - v0
            nova[0].extend(self.v[v0:v1])
            nova[1].extend(tuple(i + d for i in f) for f in self.f[f0:f1])
            nova[2].extend(self.m[f0:f1])
            nova[3].extend(self.c[v0:v1])
            nova[4].extend(self.d[f0:f1])
            nova[5].extend(self.n[v0:v1])
        self.v, self.f, self.m, self.c, self.d, self.n = nova
        return n

    def objeto(self, nome, mats, MATS, elemento, pai, metros=4.0, **k):
        # a textura da pedra tem folga para cima: as pedras mais claras do que a média cabem na cor de vértice
        from .materiais import FOLGA_PEDRA
        c = np.array(self.c, float)
        ped = [i for i, q in enumerate(mats) if q in ("pedra", "cantaria")]
        so = np.unique([i for f, q in zip(self.f, self.m) if q in ped for i in f]).astype(int)
        c[so] /= FOLGA_PEDRA
        return objeto(nome, self.v, self.f, mats, MATS, elemento, pai, self.m, c, metros, desvio=np.array(self.d),
                      normais=self.n if any(q is not None for q in self.n) else None, **k)


def uv_caixa(V, N, face_de_loop, lv, metros, desvio=None):
    """UV em metros pelo eixo dominante da normal de cada face, para o grão não esticar nas faces a pique."""
    n = N[face_de_loop]
    p = V[lv]
    ax = np.argmax(np.abs(n), 1)
    uv = np.where((ax == 2)[:, None], p[:, :2], np.where((ax == 0)[:, None], p[:, [1, 2]], p[:, [0, 2]]))
    if desvio is not None:
        uv = uv + desvio[face_de_loop]
    return uv / metros


def objeto(nome, V, F, mats, MATS, elemento, pai, mat_f=None, cor=None, metros=4.0, suave=False, desvio=None, normais=None,
           uv=None):
    """Cria o objeto no Blender. cor: tom por vértice (sRGB, multiplica a textura); mats: nomes em MATS."""
    import bpy
    me = bpy.data.meshes.new(nome)
    me.from_pydata([tuple(p) for p in V], [], [tuple(int(i) for i in f) for f in F])
    me.update()
    for m in mats:
        me.materials.append(MATS[m])
    nf = len(me.polygons)
    if mat_f is not None:
        me.polygons.foreach_set("material_index", np.asarray(mat_f, np.int32))
    if cor is not None:
        ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        c = np.clip(np.asarray(cor, float), 0, 2) ** 2.2
        ca.data.foreach_set("color", np.hstack([c, np.ones((len(c), 1))]).astype(np.float32).ravel())
        me.color_attributes.active_color = ca
    if metros:
        nl = len(me.loops)
        lv = np.empty(nl, np.int32)
        me.loops.foreach_get("vertex_index", lv)
        lt = np.empty(nf, np.int32)
        me.polygons.foreach_get("loop_total", lt)
        N = np.empty(nf * 3, np.float32)
        me.polygons.foreach_get("normal", N)
        if uv is None:
            uv = uv_caixa(np.asarray(V, float), N.reshape(-1, 3), np.repeat(np.arange(nf), lt), lv, metros, desvio)
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())
    if suave:   # suave=True alisa tudo; um número é o ângulo (graus) a partir do qual a aresta fica viva
        me.shade_smooth()
        if suave is not True:
            me.set_sharp_from_angle(angle=math.radians(suave))
    if normais is not None:   # normais próprias (arestas boleadas das pedras) onde as há; no resto as da malha
        nl = len(me.loops)
        lv, cn = np.empty(nl, np.int32), np.empty(nl * 3, np.float32)
        me.loops.foreach_get("vertex_index", lv)
        me.corner_normals.foreach_get("vector", cn)
        cn = cn.reshape(-1, 3)
        tem = np.array([q is not None for q in normais])
        P = np.array([q if q is not None else (0.0, 0.0, 1.0) for q in normais])
        P = P / np.linalg.norm(P, axis=1)[:, None]
        me.normals_split_custom_set(np.where(tem[lv][:, None], P[lv], cn).tolist())
    ob = bpy.data.objects.new(nome, me)
    bpy.context.scene.collection.objects.link(ob)
    if elemento:
        ob["elemento"] = elemento
    ob.parent = pai
    return ob


def densificar(pts, passo):
    pts = np.asarray(pts, float)
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b[:2] - a[:2]) / passo)))
        out.extend(a + (b - a) * k / n for k in range(1, n + 1))
    return np.array(out)


def comprimentos(pts):
    pts = np.asarray(pts, float)
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1))])
