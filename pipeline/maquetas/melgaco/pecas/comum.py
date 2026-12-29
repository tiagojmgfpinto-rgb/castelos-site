"""Ferramentas comuns das peças do castelo de Melgaço: medidas da fotogrametria, ruído, acumulador de malhas e quadros.

Um quadro é uma face de muro com coordenadas (s, z, d): s ao longo da face, z a cota e d para fora dela, em metros.
Coordenadas da cena: x este, y norte, z altitude, com a origem no centro da torre."""
import json
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parents[1]
MED = json.loads((AQUI / "dados" / "fotogrametria.json").read_text())

# ---------------------------------------------------------------- ruído
_tabelas = {}


def ruido3(x, y, z, escala, semente):
    """Ruído de valor em 3D, 0 a 1, com interpolação suave."""
    if semente not in _tabelas:
        _tabelas[semente] = np.random.default_rng(semente).random((32, 32, 32)).astype(np.float32)
    g = _tabelas[semente]
    u, v, w = np.broadcast_arrays(*(np.asarray(a, float) / escala for a in (x, y, z)))
    i, j, k = (np.floor(t).astype(int) for t in (u, v, w))
    f = [t - np.floor(t) for t in (u, v, w)]
    f = [t * t * (3 - 2 * t) for t in f]
    out = 0.0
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


def degrau(a, lo, hi):
    """Passagem suave de 0 a 1 entre lo e hi."""
    q = np.clip((np.asarray(a, float) - lo) / (hi - lo), 0, 1)
    return q * q * (3 - 2 * q)


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# ---------------------------------------------------------------- malhas


class ChaoFeito:
    """Cota do chão já construído, por raio de cima: serve para não gravar pedras que ficam todas debaixo da terra."""

    def __init__(self, grupo):
        import bpy
        from mathutils.bvhtree import BVHTree
        bpy.context.view_layer.update()
        V, F = [], []
        for ob in grupo.children_recursive:
            if ob.type == "MESH":
                b = len(V)
                V += [ob.matrix_world @ v.co for v in ob.data.vertices]
                F += [[b + i for i in p.vertices] for p in ob.data.polygons]
        self.bvh = BVHTree.FromPolygons(V, F) if F else None

    def _raio(self, x, y):
        p = self.bvh.ray_cast((x, y, 400.0), (0, 0, -1))[0]
        return np.nan if p is None else p.z

    def __call__(self, P):
        out = {}
        for x, y in {(round(float(a), 2), round(float(b), 2)) for a, b in P}:
            h = self._raio(x, y)
            if np.isnan(h):                              # encostado à obra o chão está recortado: vale o mais baixo ao lado
                viz = [self._raio(x + 0.3 * np.cos(g), y + 0.3 * np.sin(g)) for g in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
                h = min((v for v in viz if not np.isnan(v)), default=np.nan)
            out[x, y] = h
        return np.array([out[round(float(a), 2), round(float(b), 2)] for a, b in P])


class Malha:
    """Vértices com normal, UV e cor próprias (cor em sRGB, multiplica a textura) e faces com material."""

    CHAO = None       # ChaoFeito: se houver, as faces todas enterradas não se gravam
    ESCALA = {}       # material -> fator da cor por vértice (as texturas não têm todas a mesma média)

    def __init__(self, mats):
        self.mats = list(mats)
        self.V, self.N, self.UV, self.C, self.F, self.M = [], [], [], [], [], []
        self.n = 0

    def juntar(self, V, N, UV, C, F, mat):
        V = np.asarray(V, float).reshape(-1, 3)
        k = len(V)
        self.V.append(V)
        self.N.append(np.broadcast_to(np.asarray(N, float), (k, 3)))
        self.UV.append(np.broadcast_to(np.asarray(UV, float), (k, 2)))
        self.C.append(np.broadcast_to(np.asarray(C, float) * self.ESCALA.get(mat, 1.0), (k, 3)))
        b = self.n
        self.F.extend(tuple(b + int(i) for i in f) for f in F)
        self.M.extend([self.mats.index(mat)] * len(F))
        self.n += k

    def plana(self, P, cor, mat, uv=None, metros=4.0, desvio=(0.0, 0.0)):
        """Um polígono plano com a normal da face."""
        P = np.asarray(P, float)
        n = np.zeros(3)
        for i in range(len(P)):
            n += np.cross(P[i], P[(i + 1) % len(P)])
        n = unit(n)
        if uv is None:
            if abs(n[2]) > 0.7:
                uv = P[:, :2]
            else:
                t = unit(np.array([-n[1], n[0]]))
                uv = np.column_stack([P[:, :2] @ t, P[:, 2]])
            uv = (uv + np.asarray(desvio)) / metros
        self.juntar(P, n, uv, cor, [tuple(range(len(P)))], mat)

    def objeto(self, nome, MATS, elemento, pai):
        import bpy
        if not self.F:
            return None
        V, N, UV, C = (np.concatenate(a) for a in (self.V, self.N, self.UV, self.C))
        if self.CHAO is not None:
            enterra = self.CHAO(V[:, :2]) - V[:, 2]                         # sem chão (nan): fica
            # o pano escuro das juntas desce mais 0,2 m: uma junta aberta ao nível do chão não pode deixar ver através do muro
            margem = [0.25 if self.mats[q] == "junta" else 0.03 for q in self.M]
            fica = [not all(enterra[i] > g for i in f) for f, g in zip(self.F, margem)]
            self.F = [f for f, k in zip(self.F, fica) if k]
            self.M = [q for q, k in zip(self.M, fica) if k]
            usados = np.zeros(len(V), bool)
            usados[[i for f in self.F for i in f]] = True
            novo = np.cumsum(usados) - 1
            V, N, UV, C = V[usados], N[usados], UV[usados], C[usados]
            self.F = [tuple(int(novo[i]) for i in f) for f in self.F]
        # o sentido de cada face segue as normais dadas (o visor só desenha a frente)
        F0 = np.array([f[:3] for f in self.F])
        g = np.cross(V[F0[:, 1]] - V[F0[:, 0]], V[F0[:, 2]] - V[F0[:, 0]])
        vira = (g * N[F0].sum(1)).sum(1) < 0
        self.F = [f[::-1] if v else f for f, v in zip(self.F, vira)]
        me = bpy.data.meshes.new(nome)
        me.from_pydata(V.tolist(), [], self.F)
        me.update()
        for m in self.mats:
            me.materials.append(MATS[m])
        me.polygons.foreach_set("material_index", np.asarray(self.M, np.int32))
        ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        c = (np.maximum(C, 0) / np.maximum(C.max(1, keepdims=True), 1.0)) ** 2.2   # o que passa de 1 perde luz, não o tom
        ca.data.foreach_set("color", np.hstack([c, np.ones((len(c), 1))]).astype(np.float32).ravel())
        me.color_attributes.active_color = ca
        lv = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", lv)
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", UV[lv].astype(np.float32).ravel())
        me.normals_split_custom_set_from_vertices(unit(N).tolist())
        ob = bpy.data.objects.new(nome, me)
        bpy.context.scene.collection.objects.link(ob)
        if elemento:
            ob["elemento"] = elemento
        ob.parent = pai
        return ob


# ---------------------------------------------------------------- quadros


class Quadro:
    """Face plana e vertical: de a para b, com `fora` à direita de quem anda (os contornos correm no sentido
    contrário ao dos ponteiros do relógio com o muro à esquerda)."""

    onda = 0.0        # amplitude (m) da ondulação das fiadas
    semente = 0

    def __init__(self, a, b, onda=0.0, semente=0):
        self.a, self.b = np.asarray(a, float), np.asarray(b, float)
        self.L = float(np.linalg.norm(self.b - self.a))
        self.t = (self.b - self.a) / self.L
        self.n = np.array([self.t[1], -self.t[0]])
        self.onda, self.semente = onda, semente

    def base(self, S):
        S = np.asarray(S, float)
        return self.a + self.t * S[..., None], np.broadcast_to(self.n, (*S.shape, 2))

    def nivel(self, S, Z):
        """As fiadas não são direitas: ondulam um pouco, igual para as pedras vizinhas."""
        if not self.onda:
            return Z
        return Z + self.onda * 2 * (ruido3(S, Z, self.semente, 2.3, 919) - 0.5)

    def pos(self, S, Z, D):
        S, Z, D = np.broadcast_arrays(*(np.asarray(q, float) for q in (S, Z, D)))
        p, n = self.base(S)
        return np.concatenate([p + n * D[..., None], self.nivel(S, Z)[..., None]], -1)

    def nor(self, S):
        _, n = self.base(np.asarray(S, float))
        return np.concatenate([n, np.zeros((*n.shape[:-1], 1))], -1)

    def tan(self, S):
        n = self.nor(S)
        return np.stack([-n[..., 1], n[..., 0], n[..., 2]], -1)


class QuadroCurvo(Quadro):
    """Face ao longo de uma linha em planta (pontos xy), com o lado de fora à direita."""

    def __init__(self, pts, onda=0.0, semente=0, suave=3):
        self.p = np.asarray(pts, float)
        d = np.diff(self.p, axis=0)
        L = np.linalg.norm(d, axis=1)
        self.s = np.concatenate([[0], np.cumsum(L)])
        self.L = float(self.s[-1])
        t = d / L[:, None]
        n = np.stack([t[:, 1], -t[:, 0]], 1)
        nv = np.vstack([n[:1], (n[1:] + n[:-1]) / 2, n[-1:]])
        for _ in range(suave):
            nv[1:-1] = (nv[:-2] + 2 * nv[1:-1] + nv[2:]) / 4
        self.nv = unit(nv)
        self.onda, self.semente = onda, semente

    def base(self, S):
        S = np.asarray(S, float)
        p = np.stack([np.interp(S, self.s, self.p[:, i]) for i in (0, 1)], -1)
        n = unit(np.stack([np.interp(S, self.s, self.nv[:, i]) for i in (0, 1)], -1))
        return p, n

    def de_xy(self, xy):
        """s do ponto da linha mais perto de xy."""
        xy = np.asarray(xy, float)
        a, b = self.p[:-1], self.p[1:]
        u = np.clip(((xy - a) * (b - a)).sum(1) / ((b - a) ** 2).sum(1), 0, 1)
        q = a + (b - a) * u[:, None]
        i = int(np.argmin(((q - xy) ** 2).sum(1)))
        return float(self.s[i] + u[i] * (self.s[i + 1] - self.s[i]))


class QuadroTorre(Quadro):
    """Face da torre com talude: s de -A a A na base, a encolher com a cota."""

    def __init__(self, eixo_n, eixo_t, meia_fn, a_base, onda=0.004, semente=0):
        self.en, self.et = np.asarray(eixo_n, float), np.asarray(eixo_t, float)
        self.meia, self.A = meia_fn, a_base
        self.onda, self.semente = onda, semente
        self.L = 2 * a_base

    def pos(self, S, Z, D):
        S, Z, D = np.broadcast_arrays(*(np.asarray(q, float) for q in (S, Z, D)))
        m = self.meia(Z)
        xy = self.en * (m + D)[..., None] + self.et * (S * m / self.A)[..., None]
        return np.concatenate([xy, self.nivel(S, Z)[..., None]], -1)

    def nivel(self, S, Z):
        """A ondulação das fiadas morre nos cunhais, para as faces vizinhas casarem."""
        return Z + (super().nivel(S, Z) - Z) * (1 - np.clip(np.abs(S) / self.A, 0, 1) ** 4)

    def nor(self, S):
        S = np.asarray(S, float)
        return np.broadcast_to(np.array([*self.en, 0.012]), (*S.shape, 3))
