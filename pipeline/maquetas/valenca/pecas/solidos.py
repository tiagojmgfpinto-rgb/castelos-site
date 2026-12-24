"""Sólidos das igrejas de Valença: acumulador de faces, referencial de fachada e formas de cantaria.

Cada forma sai já com as normais para fora (o volume com sinal decide o lado, ou a direção dada nos panos), por isso
não é preciso nem se deve correr `recalc_face_normals` (nas paredes com vãos vira tiras; ver licoes.md, Guimarães).

Referencial `Q` de uma fachada: s ao longo dela, z a cota (altitude), d para fora da parede. `Q.lado(s0, sg)` dá a
parede lateral em s = s0 virada para sg: aí o «s» é o d da fachada e o «d» conta-se para fora da lateral.
"""
import math

import numpy as np
import shapely
from shapely.geometry import Polygon

PI = math.pi


def vol(faces):
    v = 0.0
    for f in faces:
        a = f[0]
        for b, c in zip(f[1:-1], f[2:]):
            v += np.dot(a, np.cross(b, c))
    return v


class Obra:
    """Faces com o nome do material; `liso` marca as faces de corpos torneados (sombreado suave)."""

    def __init__(self):
        self.f = []  # (pontos n×3, material, liso)

    def face(self, pts, mat, fora=None, liso=False):
        p = np.asarray(pts, float)
        if fora is not None:
            n = np.zeros(3)
            for i in range(len(p)):
                n += np.cross(p[i] - p[0], p[(i + 1) % len(p)] - p[0])
            if n @ np.asarray(fora, float) < 0:
                p = p[::-1]
        self.f.append((p, mat, liso))

    def solido(self, faces, mat, saltar=(), liso=False):
        """Sólido fechado: vira as faces todas para fora e só depois tira as de índice em `saltar` (encostadas)."""
        fs = [np.asarray(f, float) for f in faces]
        c = np.mean([f.mean(0) for f in fs], 0)
        sinal = vol([f - c for f in fs])
        for i, f in enumerate(fs):
            if i not in saltar:
                self.f.append((f if sinal > 0 else f[::-1], mat if isinstance(mat, str) else mat[i], liso))

    def barra(self, a, b, r, mat, k=4):
        """Barra fina (ferro), sem topos."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        e = b - a
        e /= np.linalg.norm(e)
        x = np.cross(e, [0, 0, 1.0] if abs(e[2]) < 0.9 else [1.0, 0, 0])
        x /= np.linalg.norm(x)
        y = np.cross(e, x)
        an = [x * math.cos(t) * r + y * math.sin(t) * r for t in np.linspace(PI / k, 2 * PI + PI / k, k, endpoint=False)]
        for i in range(k):
            j = (i + 1) % k
            self.face([a + an[i], a + an[j], b + an[j], b + an[i]], mat, fora=an[i] + an[j])


class Q:
    def __init__(self, m, o, eixo_s, eixo_d):
        self.m, self.o = m, np.asarray(o, float)
        self.es, self.ed = np.asarray(eixo_s, float), np.asarray(eixo_d, float)

    def p(self, s, z, d):
        q = self.o + self.es * s + self.ed * d
        return np.array([q[0], q[1], z])

    def lado(self, s0, sg):
        return Q(self.m, self.o + self.es * s0, self.ed, self.es * sg)

    def em(self, s0, d0, k=0):
        """Referencial da face k (0 frente, 1 trás, 2 s+, 3 s−) de um corpo centrado em (s0, d0), com origem no centro."""
        o = self.o + self.es * s0 + self.ed * d0
        es, ed = ((self.es, self.ed), (-self.es, -self.ed), (-self.ed, self.es), (self.ed, -self.es))[k]
        return Q(self.m, o, es, ed)

    # ------------------------------------------------ prismas
    def caixa(self, s0, s1, z0, z1, d0, d1, mat, sem=""):
        """Paralelepípedo; sem: letras das faces que não se desenham (t trás, b base, c cimo, e/d lados s0/s1, f frente)."""
        P = self.p
        a = [P(s, z, d) for d in (d0, d1) for z in (z0, z1) for s in (s0, s1)]
        fs = [[a[0], a[1], a[3], a[2]], [a[4], a[5], a[7], a[6]], [a[0], a[1], a[5], a[4]], [a[2], a[3], a[7], a[6]],
              [a[0], a[2], a[6], a[4]], [a[1], a[3], a[7], a[5]]]
        # orientação coerente dentro do sólido
        c = np.mean(a, 0)
        for i, (f, l) in enumerate(zip(fs, "tfbced")):
            if l not in sem:
                self.m.face(f, mat, fora=np.mean(f, 0) - c)

    def placa(self, sz, d0, d1, mat, tras=False, furos=(), mat_lado=None):
        """Polígono (s, z), com furos opcionais, extrudido de d0 (parede) a d1 (frente)."""
        pol = shapely.geometry.polygon.orient(Polygon(sz, furos))
        self._tampa(pol, d1, mat, self.ed)
        if tras:
            self._tampa(pol, d0, mat, -self.ed)
        for i, an in enumerate([pol.exterior, *pol.interiors]):  # mat_lado só nas ombreiras quando há furos
            ml = mat_lado if mat_lado and (i or not pol.interiors) else mat
            c = np.array(an.coords)
            for a, b in zip(c[:-1], c[1:]):
                e = b - a
                if np.hypot(*e) < 1e-6:
                    continue
                n = np.array([e[1], -e[0]])  # exterior do polígono orientado ccw (furos cw)
                fora = np.r_[self.es * n[0], n[1]]
                self.m.face([self.p(*a, d0), self.p(*b, d0), self.p(*b, d1), self.p(*a, d1)], ml, fora=fora)

    def _tampa(self, pol, d, mat, fora):
        fora = np.r_[fora, 0.0]
        if not pol.interiors:
            c = list(pol.exterior.coords)[:-1]
            if len(c) <= 4 or pol.convex_hull.area - pol.area < 1e-6:
                self.m.face([self.p(s, z, d) for s, z in c], mat, fora=fora)
                return
        for t in shapely.constrained_delaunay_triangles(pol).geoms:
            self.m.face([self.p(s, z, d) for s, z in list(t.exterior.coords)[:3]], mat, fora=fora)

    def pano(self, contorno, d, mat, vaos=()):
        """Pano de parede (só a face de fora) com vãos rasgados: cada vão é um dict com poly, prof, fundo (material do
        fundo, ou None se for aberto) e lado (material das ombreiras)."""
        pol = Polygon(contorno)
        for v in vaos:
            pol = pol.difference(Polygon(v["poly"]))
        for g in getattr(pol, "geoms", [pol]):
            self._tampa(shapely.geometry.polygon.orient(g), d, mat, self.ed)
        for v in vaos:
            if v.get("prof", 0.35) < 0.01:
                continue
            self.nicho(v["poly"], d, v.get("prof", 0.35), v.get("lado", mat), v.get("fundo"))

    def nicho(self, poly, d, prof, mat, fundo=None):
        """Ombreiras (e fundo) de um vão rasgado no plano d."""
        pol = shapely.geometry.polygon.orient(Polygon(poly))
        c = np.array(pol.exterior.coords)
        for a, b in zip(c[:-1], c[1:]):
            e = b - a
            if np.hypot(*e) < 1e-6:
                continue
            fora = np.r_[self.es * -e[1], e[0]]  # para dentro do vão
            self.m.face([self.p(*a, d), self.p(*b, d), self.p(*b, d - prof), self.p(*a, d - prof)], mat, fora=fora)
        if fundo:
            self._tampa(pol, d - prof, fundo, self.ed)

    def moldura(self, dentro, fora, d0, d1, mat):
        """Aro de cantaria entre dois contornos."""
        self.placa(fora, d0, d1, mat, furos=[dentro])

    def faixa(self, linha, esp, d0, d1, mat, topo=True):
        """Faixa de altura esp por baixo de uma linha quebrada (s, z), extrudida de d0 a d1 (cornijas de empena)."""
        l = [tuple(q) for q in linha]
        self.placa(l + [(s, z - esp) for s, z in reversed(l)], d0, d1, mat, tras=True)

    def perfil(self, pts, s0, s1, mat, sem=""):
        """Perfil (d, z) fechado corrido ao longo de s (telhados, cornijas); sem 'e'/'d' tira os topos."""
        P = self.p
        A, B = [P(s0, z, d) for d, z in pts], [P(s1, z, d) for d, z in pts]
        n = len(pts)
        fs = [[A[i], A[(i + 1) % n], B[(i + 1) % n], B[i]] for i in range(n)] + [A[::-1], B]
        s = [i for i, l in ((n, "e"), (n + 1, "d")) if l in sem]
        if vol([np.array(f) - A[0] for f in fs]) < 0:
            fs = [f[::-1] for f in fs]
        for i, f in enumerate(fs):
            if i in s:
                continue
            if i >= n and n > 4:  # topos côncavos: triangular
                e = self.es * (-1 if i == n else 1) * np.sign(s1 - s0)
                pol = Polygon(pts)
                for t in shapely.constrained_delaunay_triangles(pol).geoms:
                    self.m.face([P(s0 if i == n else s1, z, d) for d, z in list(t.exterior.coords)[:3]], mat, fora=np.r_[e, 0])
            else:
                self.m.f.append((np.array(f), mat, False))

    # ------------------------------------------------ corpos de revolução e quadrados
    def quadrado(self, s, d, perfil, mat, base=False, topo=True):
        """Corpo de planta retangular por níveis: perfil [(meia largura em s, meia em d, z)…] (plintos, capitéis, cornijas)."""
        an = [[self.p(s + a * hs, z, d + b * hd) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))] for hs, hd, z in perfil]
        fs = [[A[i], A[(i + 1) % 4], B[(i + 1) % 4], B[i]] for A, B in zip(an[:-1], an[1:]) for i in range(4)]
        k = len(fs)
        self.m.solido(fs + [an[0][::-1], an[-1]], mat, saltar={i for i, v in ((k, base), (k + 1, topo)) if not v})

    def torneado(self, s, d, perfil, mat, k=10, liso=True, topo=False, k0=0.0):
        """Corpo torneado: perfil [(raio, z)…] de baixo para cima; raio 0 fecha em bico."""
        c = self.p(s, 0, d)
        an = []
        for r, z in perfil:
            t = np.linspace(k0, k0 + 2 * PI, k, endpoint=False)
            an.append(np.c_[c[0] + r * np.cos(t), c[1] + r * np.sin(t), np.full(k, z)] if r > 1e-6 else np.array([[c[0], c[1], z]]))
        for A, B in zip(an[:-1], an[1:]):
            for i in range(k):
                j = (i + 1) % k
                f = [A[i], A[j], B[j], B[i]] if len(A) == len(B) == k else ([A[i], A[j], B[0]] if len(B) == 1 else [A[0], B[j], B[i]])
                self.m.f.append((np.array(f), mat, liso))
        if topo:
            self.m.f.append((np.array(an[-1]), mat, False))

    def esfera(self, s, z, d, r, mat, k=10, achata=1.0):
        n = max(k // 2, 4)
        self.torneado(s, d, [(r * math.sin(PI * i / n), z - r * achata * math.cos(PI * i / n)) for i in range(n + 1)], mat, k)

    def arco_tubo(self, s0, zn, R, r, d, mat, k=14, kt=5, a0=0.0, a1=PI):
        """Toro de um arco (molduras das arquivoltas): só a metade que se vê."""
        ang = np.linspace(a0, a1, k + 1)
        tt = np.linspace(-0.35 * PI, 1.05 * PI, kt + 1)
        g = [[self.p(s0 + (R - r * math.cos(t)) * math.cos(a), zn + (R - r * math.cos(t)) * math.sin(a), d + r * math.sin(t)) for t in tt] for a in ang]
        for i in range(k):
            for j in range(kt):
                a, t = (ang[i] + ang[i + 1]) / 2, (tt[j] + tt[j + 1]) / 2
                fora = np.r_[self.es * (-math.cos(t) * math.cos(a)) + self.ed * math.sin(t), -math.cos(t) * math.sin(a)]
                self.m.face([g[i][j], g[i][j + 1], g[i + 1][j + 1], g[i + 1][j]], mat, fora=fora, liso=True)

    def grade(self, s0, s1, z0, z1, d, ns, nz, mat, r=0.014, topo=None):
        """Grade de varões: ns verticais e nz horizontais; topo(s) dá a cota do fecho em arco."""
        for i in range(1, ns + 1):
            s = s0 + (s1 - s0) * i / (ns + 1)
            self.m.barra(self.p(s, z0, d), self.p(s, topo(s) if topo else z1, d), r, mat)
        for i in range(1, nz + 1):
            z = z0 + (z1 - z0) * i / (nz + 1)
            self.m.barra(self.p(s0, z, d + 0.01), self.p(s1, z, d + 0.01), r, mat)


def arco(sc, w, z0, zn, flecha=None, k=10):
    """Contorno de vão com arco (pleno, ou abatido com a flecha dada); flecha 0 = verga reta."""
    f = w / 2 if flecha is None else flecha
    b = [(sc - w / 2, z0), (sc + w / 2, z0)]
    if f <= 0:
        return b + [(sc + w / 2, zn), (sc - w / 2, zn)]
    return b + [(sc + w / 2 * math.cos(PI * i / k), zn + f * math.sin(PI * i / k)) for i in range(k + 1)]


def ret(s0, s1, z0, z1):
    return [(s0, z0), (s1, z0), (s1, z1), (s0, z1)]
