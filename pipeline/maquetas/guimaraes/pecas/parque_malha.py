"""Malha com várias matérias e UV em metros para as peças do parque de Guimarães 1.0 (igreja, estátua e muros).

As faces dão-se com a normal pretendida e orientam-se sozinhas; os panos com vãos são polígonos furados (shapely) com o
fundo recuado, por isso cada porta e cada fresta tem profundidade a sério."""
import math

import bpy
import numpy as np
import shapely

from kit.materiais import MATS


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


def arco(cx, cz, r, a0=0.0, a1=180.0, k=20):
    t = np.radians(np.linspace(a0, a1, k + 1))
    return [(cx + r * math.cos(a), cz + r * math.sin(a)) for a in t]


def porta_arco(cx, z0, zn, r, k=20):
    """Vão de volta perfeita: soleira z0, nascença zn, meia largura r."""
    return shapely.Polygon([(cx - r, z0), (cx + r, z0)] + arco(cx, zn, r, k=k))


def ret(x0, z0, x1, z1):
    return shapely.box(x0, z0, x1, z1)


class Quadro:
    """Plano vertical ou qualquer: ponto = o + s·eu + t·ev; en é a normal para fora."""

    def __init__(self, o, eu, ev=(0, 0, 1)):
        self.o, self.eu, self.ev = np.asarray(o, float), unit(eu), unit(ev)
        self.en = np.cross(self.eu, self.ev)

    def p(self, s, t, d=0.0):
        return self.o + self.eu * s + self.ev * t + self.en * d

    def fora(self, d):
        return Quadro(self.o + self.en * d, self.eu, self.ev)


class Malha:
    def __init__(self, mats, uv=None):
        """mats: [nome]; uv: {nome: metros por imagem} (3 m por omissão)."""
        self.mats, self.uvm = list(mats), uv or {}
        self.V, self.F, self.M, self.UV, self.S = [], [], [], [], []
        self.C = {}                                       # cor por vértice (linear), só onde se dá

    def face(self, pts, mat, n=None, uv=None, liso=False, cor=None):
        P = np.asarray(pts, float)
        nf = np.zeros(3)
        for i in range(1, len(P) - 1):
            nf += np.cross(P[i] - P[0], P[i + 1] - P[0])
        if np.linalg.norm(nf) < 1e-9:
            return
        if n is not None and nf @ np.asarray(n, float) < 0:
            P, nf = P[::-1], -nf
            uv = None if uv is None else list(uv)[::-1]
        nf = unit(nf)
        if uv is None:
            if abs(nf[2]) > 0.75:
                uv = P[:, :2]
            else:
                t = unit([-nf[1], nf[0], 0])
                uv = np.column_stack([P @ t, P[:, 2]])
        k = self.uvm.get(mat, 3.0)
        b = len(self.V)
        self.V.extend(P.tolist())
        if cor is not None:
            self.C[b] = np.tile(np.asarray(cor, float), (len(P), 1))
        self.F.append(list(range(b, b + len(P))))
        self.M.append(self.mats.index(mat))
        self.UV.extend((np.asarray(uv, float) / k).tolist())
        self.S.append(liso)

    def poli(self, g, q, mat, d=0.0, n=None):
        """Polígono shapely no quadro q, à distância d para fora."""
        for p in shapely.get_parts(g):
            if p.geom_type != "Polygon" or p.area < 1e-6:
                continue
            for t in shapely.get_parts(shapely.constrained_delaunay_triangles(p)):
                c = shapely.get_coordinates(t)[:3]
                self.face([q.p(s, z, d) for s, z in c], mat, q.en if n is None else n)

    def bordo(self, g, q, d0, d1, mat, dentro=False, sem_base=None):
        """Faces do contorno entre as distâncias d0 e d1. dentro=True: ombreiras de um vão (viradas para o vazio)."""
        for p in shapely.get_parts(g):
            if p.geom_type != "Polygon":
                continue
            p = shapely.geometry.polygon.orient(p)
            for r in (p.exterior, *p.interiors):
                c = np.asarray(r.coords)
                for a, b in zip(c[:-1], c[1:]):
                    if sem_base is not None and max(a[1], b[1]) < sem_base:
                        continue
                    n2 = np.array([b[1] - a[1], a[0] - b[0]])          # para fora do polígono orientado
                    n = q.eu * n2[0] + q.ev * n2[1]
                    self.face([q.p(*a, d0), q.p(*b, d0), q.p(*b, d1), q.p(*a, d1)], mat, -n if dentro else n)

    def extrusao(self, g, q, d0, d1, mat, topo=None):
        self.poli(g, q, topo or mat, d1)
        self.bordo(g, q, d0, d1, mat)

    def pano(self, g, q, mat, vaos=(), d=0.0):
        """Parede g com vãos: dict(p=polígono, prof, mat=ombreiras, fundo=material, vaos=[...] no fundo)."""
        furos = shapely.union_all([v["p"] for v in vaos]) if vaos else shapely.Polygon()
        self.poli(shapely.difference(g, furos), q, mat, d)
        for v in vaos:
            self.bordo(v["p"], q, d - v["prof"], d, v.get("mat", mat), dentro=True)
            self.pano(v["p"], q, v["fundo"], v.get("vaos", ()), d - v["prof"])

    def caixa(self, q, s0, s1, t0, t1, d0, d1, mat, costas=False):
        """Caixa no quadro q (s ao longo, t para cima, d para fora)."""
        self.extrusao(ret(s0, t0, s1, t1), q, d0, d1, mat)
        if costas:
            self.poli(ret(s0, t0, s1, t1), q, mat, d0, -q.en)

    def prisma(self, planta, z0, z1, mat, topo=None, fundo=False):
        """Prisma vertical sobre um polígono shapely na cena; z0 e z1 podem ser funções de (x, y)."""
        f0 = z0 if callable(z0) else lambda x, y: z0
        f1 = z1 if callable(z1) else lambda x, y: z1
        for p in shapely.get_parts(planta):
            if p.geom_type != "Polygon" or p.area < 1e-5:
                continue
            p = shapely.geometry.polygon.orient(p)
            for t in shapely.get_parts(shapely.constrained_delaunay_triangles(p)):
                c = shapely.get_coordinates(t)[:3]
                self.face([(x, y, f1(x, y)) for x, y in c], topo or mat, (0, 0, 1))
                if fundo:
                    self.face([(x, y, f0(x, y)) for x, y in c], mat, (0, 0, -1))
            for r in (p.exterior, *p.interiors):
                c = np.asarray(r.coords)
                s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
                for i, (a, b) in enumerate(zip(c[:-1], c[1:])):
                    P = [(*a, f0(*a)), (*b, f0(*b)), (*b, f1(*b)), (*a, f1(*a))]
                    self.face(P, mat, (b[1] - a[1], a[0] - b[0], 0), uv=[(s[i], P[0][2]), (s[i + 1], P[1][2]), (s[i + 1], P[2][2]), (s[i], P[3][2])])

    def junta(self, V, F, mat, liso=True, uv=None, cor=None):
        """Acrescenta uma malha já feita (triângulos bem orientados)."""
        b = len(self.V)
        V = np.asarray(V, float)
        self.V.extend(V.tolist())
        k = self.mats.index(mat)
        if cor is not None:
            self.C[b] = np.asarray(cor, float)
        for f in F:
            self.F.append([int(i) + b for i in f])
            self.M.append(k)
            self.S.append(liso)
            self.UV.extend([(0.0, 0.0)] * len(f) if uv is None else [tuple(uv[i]) for i in f])

    def objeto(self, nome, elemento, pai, sem_uv=False):
        me = bpy.data.meshes.new(nome)
        me.from_pydata(self.V, [], self.F)
        for m in self.mats:
            me.materials.append(MATS[m])
        me.polygons.foreach_set("material_index", self.M)
        me.polygons.foreach_set("use_smooth", self.S)
        if not sem_uv:
            me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(self.UV, np.float32).ravel())
        if self.C:
            c = np.ones((len(self.V), 4), np.float32)
            for b, q in self.C.items():
                c[b:b + len(q), :3] = q
            ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
            ca.data.foreach_set("color", c.ravel())
            me.color_attributes.active_color = ca
        me.update()
        ob = bpy.data.objects.new(nome, me)
        bpy.context.scene.collection.objects.link(ob)
        ob["elemento"], ob.parent = elemento, pai
        return ob


def lisas(V, F, dist=1e-4):
    """Funde vértices iguais de uma malha solta, para o sombreado sair liso."""
    V = np.asarray(V, float)
    _, i, inv = np.unique(np.round(V / dist).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    F = inv.ravel()[np.asarray(F)]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return V[i], F
