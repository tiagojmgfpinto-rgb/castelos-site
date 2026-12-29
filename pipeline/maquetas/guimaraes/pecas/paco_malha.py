"""Paço dos Duques (1.0): malha com materiais pelo nome e ajudas de desenho no plano de cada fachada.

Uma fachada é um segmento a→b em planta, no quadro (u, v) do Paço, com o exterior à direita de quem vai de a para b.
Nela trabalha-se em (s, z, d): s ao longo da fachada a partir de a, z a cota absoluta em metros, d para fora do pano.
(s, z, d) é um quadro direito: um contorno anti-horário em (s, z) fica virado para fora. Os vãos são buracos de verdade,
recortados com shapely e triangulados por Delaunay com restrições (sem juntas em T dentro de cada pano).
"""
import math

import bmesh
import bpy
import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import Polygon, box

ZREF = 200.0
MATS = {}  # os materiais do construir.py, dados por construir() antes de começar


def poligonos(g):
    """Os polígonos de uma geometria do shapely, sem restos (pontos, linhas e lascas abaixo de 1 cm²)."""
    if g.is_empty:
        return []
    if g.geom_type == "Polygon":
        return [g] if g.area > 1e-4 else []
    return [p for q in getattr(g, "geoms", []) for p in poligonos(q)]


def ogiva(c, a, z0, zn, h, k=8):
    """Contorno de um vão em arco quebrado: meio-vão a, pé em z0, nascença em zn e fecho em zn + h. Cada metade é um
    arco de círculo com centro na linha da nascença (h = a dá volta perfeita)."""
    h = max(h, a)
    r = (h * h + a * a) / (2 * a)
    am = math.asin(min(h / r, 1.0))
    dir_ = [(c + a - r + r * math.cos(t), zn + r * math.sin(t)) for t in np.linspace(0, am, k + 1)]
    esq = [(2 * c - x, z) for x, z in dir_[:-1]][::-1]
    pts = dir_ + esq
    return Polygon([(c - a, z0), (c + a, z0)] + pts) if zn - z0 > 1e-6 else Polygon(pts)


def linha_ogiva(c, a, zn, h, k=8):
    """Só a linha do arco, da nascença esquerda à direita."""
    h = max(h, a)
    r = (h * h + a * a) / (2 * a)
    am = math.asin(min(h / r, 1.0))
    dir_ = [(c + a - r + r * math.cos(t), zn + r * math.sin(t)) for t in np.linspace(0, am, k + 1)]
    return [(2 * c - x, z) for x, z in dir_[:-1]] + dir_[::-1]


def ret(c, w, z0, z1):
    return box(c - w / 2, z0, c + w / 2, z1)


class Fachada:
    """Plano vertical a→b (exterior à direita), com P(s, z, d) em coordenadas da cena."""

    def __init__(self, puv, a, b, nome=""):
        self.nome = nome
        self.auv, self.buv = np.array(a, float), np.array(b, float)
        self.a = np.asarray(puv(*a), float)
        self.b = np.asarray(puv(*b), float)
        self.L = float(np.linalg.norm(self.b - self.a))
        self.t = (self.b - self.a) / self.L
        self.n = np.array([self.t[1], -self.t[0]])

    def P(self, s, z, d=0.0):
        q = self.a + self.t * s + self.n * d
        return (float(q[0]), float(q[1]), float(z) - ZREF)

    def s(self, valor, eixo):
        """s do ponto da fachada com u (eixo 0) ou v (eixo 1) igual ao valor."""
        return float((valor - self.auv[eixo]) / (self.buv[eixo] - self.auv[eixo]) * self.L)


class Peca:
    """Acumula faces com material pelo nome e, se for caso disso, UV próprias (os cilindros)."""

    def __init__(self, U, V):
        self.v, self.f, self.m, self.uv = [], [], [], []
        self.mats = []
        self.topo, self.tz = 240.6, []  # cota do parapeito do pano: a silharia escorre a partir dela
        self.U, self.V = np.asarray(U, float), np.asarray(V, float)

    def face(self, pts, mat, fixa=True, uv=None):
        if mat not in self.mats:
            self.mats.append(mat)
        b = len(self.v)
        self.v.extend([tuple(map(float, p)) for p in pts])
        self.f.append(list(range(b, b + len(pts))))
        self.m.append(self.mats.index(mat))
        self.uv.append(uv)
        self.tz.append(self.topo)

    # ---- no plano de uma fachada
    def poli(self, F, g, mat, d=0.0, dentro=False):
        """Polígono (ou vários) no plano da fachada, à distância d; dentro=True vira-o para o interior."""
        for p in poligonos(shapely.set_precision(g, 0.001)):
            for t in shapely.constrained_delaunay_triangles(p).geoms:
                q = list(t.exterior.coords)[:3]
                if ((q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]) < 0) != dentro:
                    q = q[::-1]
                self.face([F.P(x, z, d) for x, z in q], mat)

    def lados(self, F, anel, d0, d1, mat, fora=True, saltar=None):
        """Faces entre d0 (atrás) e d1 (à frente) ao longo de um anel. fora=True: viradas para fora do anel
        (contorno de um corpo saliente); fora=False: para dentro (as ombreiras de um vão)."""
        c = list(anel.coords)
        if not anel.is_ccw:
            c = c[::-1]
        for (x0, z0), (x1, z1) in zip(c, c[1:]):
            if saltar and saltar(x0, z0, x1, z1):
                continue
            q = [F.P(x0, z0, d0), F.P(x0, z0, d1), F.P(x1, z1, d1), F.P(x1, z1, d0)]
            self.face(q[::-1] if fora else q, mat)

    def placa(self, F, g, d0, d1, mat, mat_lado=None, saltar=None):
        """Peça saliente de contorno g entre d0 e d1: face da frente, contorno e buracos."""
        for p in poligonos(shapely.set_precision(g, 0.001)):
            self.poli(F, p, mat, d1)
            self.lados(F, p.exterior, d0, d1, mat_lado or mat, True, saltar)
            for h in p.interiors:
                self.lados(F, h, d0, d1, mat_lado or mat, False)

    def bloco(self, F, s0, s1, z0, z1, d0, d1, mat, faces="fcbedt"):
        """Paralelepípedo no quadro da fachada. faces: f frente, t trás, c cima, b baixo, e esquerda, d direita."""
        P = F.P
        if "f" in faces:
            self.face([P(s0, z0, d1), P(s1, z0, d1), P(s1, z1, d1), P(s0, z1, d1)], mat)
        if "t" in faces:
            self.face([P(s1, z0, d0), P(s0, z0, d0), P(s0, z1, d0), P(s1, z1, d0)], mat)
        if "c" in faces:
            self.face([P(s0, z1, d1), P(s1, z1, d1), P(s1, z1, d0), P(s0, z1, d0)], mat)
        if "b" in faces:
            self.face([P(s0, z0, d0), P(s1, z0, d0), P(s1, z0, d1), P(s0, z0, d1)], mat)
        if "e" in faces:
            self.face([P(s0, z0, d0), P(s0, z0, d1), P(s0, z1, d1), P(s0, z1, d0)], mat)
        if "d" in faces:
            self.face([P(s1, z0, d1), P(s1, z0, d0), P(s1, z1, d0), P(s1, z1, d1)], mat)

    def perfil(self, F, s0, s1, pts, mat, mat_cima=None):
        """Sólido de perfil (d, z) fechado, corrido de s0 a s1 (telheiros, cachorros, cordões)."""
        ar = sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(pts, pts[1:] + pts[:1]))
        if ar < 0:
            pts = pts[::-1]
        for (d0, z0), (d1, z1) in zip(pts, pts[1:] + pts[:1]):
            if abs(d0) < 1e-6 and abs(d1) < 1e-6:
                continue  # encostada ao pano
            cima = mat_cima and d0 - d1 > 0.3 * abs(z1 - z0)
            self.face([F.P(s0, z0, d0), F.P(s0, z1, d1), F.P(s1, z1, d1), F.P(s1, z0, d0)][::-1], mat_cima if cima else mat)
        # topos: triangulados, que o perfil dos cachorros é côncavo
        for t in shapely.constrained_delaunay_triangles(Polygon(pts)).geoms:
            q = list(t.exterior.coords)[:3]
            if (q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]) < 0:
                q = q[::-1]
            self.face([F.P(s1, z, d) for d, z in q][::-1], mat)
            self.face([F.P(s0, z, d) for d, z in q], mat)

    def viga(self, p0, p1, larg, alt, mat, cima=(0, 0, 1)):
        """Barrote de secção larg x alt entre dois pontos da cena (com topos)."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        e = p1 - p0
        e /= np.linalg.norm(e)
        l_ = np.cross(e, np.asarray(cima, float))
        if np.linalg.norm(l_) < 1e-6:
            l_ = np.cross(e, [1.0, 0, 0])
        l_ /= np.linalg.norm(l_)
        c = np.cross(l_, e)
        k = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        A = [p0 + l_ * larg / 2 * i + c * alt / 2 * j for i, j in k]
        B = [p1 + l_ * larg / 2 * i + c * alt / 2 * j for i, j in k]
        for i in range(4):
            j = (i + 1) % 4
            self.face([A[i], B[i], B[j], A[j]][::-1], mat)
        self.face(A, mat)
        self.face(B[::-1], mat)

    # ---- peças de revolução
    def torno(self, c, perfil, mat, lados=16, voltas=None, fundo=False, rodar=0.0):
        """Superfície de revolução de eixo vertical em c (cena), perfil [(raio, cota)] de baixo para cima; mat pode ser
        uma lista (um por anel). UV próprias: voltas repetições à volta e 1 por metro na vertical."""
        an = [2 * math.pi * k / lados + rodar for k in range(lados + 1)]
        for i in range(len(perfil) - 1):
            (r0, z0), (r1, z1) = perfil[i], perfil[i + 1]
            mt = mat[i] if isinstance(mat, (list, tuple)) else mat
            esp0 = sum(math.hypot(perfil[k + 1][0] - perfil[k][0], perfil[k + 1][1] - perfil[k][1]) for k in range(i))
            esp1 = esp0 + math.hypot(r1 - r0, z1 - z0)
            for k in range(lados):
                a0, a1 = an[k], an[k + 1]
                q = lambda r, a, z: (c[0] + r * math.cos(a), c[1] + r * math.sin(a), z - ZREF)
                w = voltas or max(1.0, 2 * math.pi * max(r0, r1) / 1.0)
                uv = [(k / lados * w, esp0), ((k + 1) / lados * w, esp0), ((k + 1) / lados * w, esp1), (k / lados * w, esp1)]
                pts = [q(r0, a0, z0), q(r0, a1, z0), q(r1, a1, z1), q(r1, a0, z1)]
                if r1 < 1e-6:
                    pts, uv = pts[:3], uv[:3]
                elif r0 < 1e-6:
                    pts, uv = [pts[0], pts[2], pts[3]], [uv[0], uv[2], uv[3]]
                self.face(pts, mt, uv=uv)
        if fundo:
            r0, z0 = perfil[0]
            self.face([(c[0] + r0 * math.cos(a), c[1] + r0 * math.sin(a), z0 - ZREF) for a in an[:-1]][::-1],
                      mat[0] if isinstance(mat, (list, tuple)) else mat)

    def plano(self, puv, g, z, mat, baixo=False):
        """Polígono horizontal dado em (u, v)."""
        for p in poligonos(g):
            for t in shapely.constrained_delaunay_triangles(p).geoms:
                q = list(t.exterior.coords)[:3]
                if ((q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]) < 0) != baixo:
                    q = q[::-1]
                self.face([(*puv(x, y), z - ZREF) for x, y in q], mat)

    # ---- objeto do Blender
    def objeto(self, nome, elemento, pai, escalas=None):
        """UV em metros no quadro do Paço (3 m por imagem, ou escalas[mat]): nas telhas u corre ao longo do beirado
        e v sobe a pendente; as faces com UV próprias ficam como estão."""
        escalas = escalas or {}
        me = bpy.data.meshes.new(nome)
        me.from_pydata(self.v, [], self.f)
        me.update()
        for m in self.mats:
            me.materials.append(MATS[m])
        me.polygons.foreach_set("material_index", self.m)
        me.uv_layers.new(name="UVMap")
        uvl = me.uv_layers.active.data
        U, V = self.U, self.V
        for i, p in enumerate(me.polygons):
            if self.uv[i] is not None:
                for li, t in zip(p.loop_indices, self.uv[i]):
                    uvl[li].uv = t
                continue
            nm = self.mats[self.m[i]]
            e = escalas.get(nm, 3.0)
            n = np.array(p.normal)
            nu, nv = n[:2] @ U, n[:2] @ V
            telha = nm.startswith("telha") and 0.15 < abs(n[2]) < 0.995
            if telha:
                tg = np.array([-n[1], n[0], 0.0])
                tg /= np.linalg.norm(tg)
                bt = np.cross(n, tg)
                bt = -bt if bt[2] < 0 else bt
            for li in p.loop_indices:
                co = np.array(self.v[me.loops[li].vertex_index])
                pu, pv = co[:2] @ U, co[:2] @ V
                if telha:
                    q = (co @ tg, co @ bt)
                elif abs(n[2]) > 0.7:
                    q = (pu, pv)
                elif abs(nu) > abs(nv):
                    q = (pv, co[2])
                else:
                    q = (pu, co[2])
                if nm.startswith("paco_silharia") and abs(n[2]) <= 0.7:
                    q = (q[0], q[1] + ZREF - self.tz[i] - 0.02)
                uvl[li].uv = (q[0] / e, q[1] / e)
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0015)
        bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=0.0005)
        bm.to_mesh(me)
        bm.free()
        ob = bpy.data.objects.new(nome, me)
        bpy.context.scene.collection.objects.link(ob)
        ob["elemento"] = elemento
        ob.parent = pai
        return ob
