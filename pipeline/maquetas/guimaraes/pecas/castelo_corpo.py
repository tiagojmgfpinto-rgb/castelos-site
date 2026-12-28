"""Corpo de alvenaria por células (castelo de Guimarães 1.0).

Um corpo é uma região em planta partida em células; cada célula tem um ou mais intervalos de pedra em altura
[(z0, z1), ...]. Um vão é uma célula com dois intervalos (parapeito do vão e verga), um arco são tiras estreitas com o
fundo do intervalo de cima em curva, um degrau é uma célula com outro topo. As faces verticais entre células vizinhas só
existem onde uma tem pedra e a outra não: não há faces internas nem coplanares, e todos os vãos furam mesmo o muro.

Coordenadas da cena (x, y = -z do GLB); cotas z = y do GLB."""
import math

import numpy as np
import shapely
import shapely.ops
import shapely.prepared
from shapely import affinity  # noqa: F401  (usado pelas peças)
from shapely.geometry import LineString, Point, Polygon

GRELHA = 0.001  # m: todos os nós da partição caem nesta grelha, por isso as células vizinhas partilham vértices


def _val(f, p):
    return float(f(p[0], p[1])) if callable(f) else float(f)


class Corpo:
    def __init__(self, regiao, base, topo, mat=0, mat_topo=None):
        """base e topo: cotas ou funções (x, y) -> z da zona de fundo."""
        self.regiao = regiao
        self.base = base
        self.zonas = [(None, [(base, topo)], mat, mat if mat_topo is None else mat_topo, "topo")]
        self.recorte = []  # linhas a mais (divisões entre elementos)

    def zona(self, poly, intervalos, mat=None, mat_topo=None, nome=""):
        """Zona que substitui o que está por baixo dela na lista. intervalos: [(z0, z1), ...]; z0 None = base do corpo.
        Também pode ser uma função (intervalos de baixo) -> intervalos."""
        if not isinstance(poly, Polygon):
            poly = Polygon(poly)
        if not poly.is_valid:
            poly = poly.buffer(0)
        self.zonas.append((poly, intervalos, mat, mat_topo, nome))

    def cortar(self, a, b):
        self.recorte.append(LineString([a, b]))

    def _celulas(self):
        linhas = [self.regiao.boundary] + [z[0].boundary for z in self.zonas if z[0] is not None] + self.recorte
        nos = shapely.unary_union(linhas, grid_size=GRELHA)
        reg = shapely.prepared.prep(self.regiao.buffer(0.004))
        out = []
        for c in shapely.ops.polygonize(nos):
            p = c.representative_point()
            if not self.regiao.contains(p) or c.area < 2e-5 or not reg.contains(p):
                continue
            interv, mat, mt, nome = None, 0, 0, ""
            for zp, it, m_, mt_, nm in self.zonas:
                if zp is None or zp.contains(p):
                    interv = it(interv) if callable(it) else it
                    mat = mat if m_ is None else m_
                    mt = mt if mt_ is None else mt_
                    nome = nm or nome
            interv = [((self.base if a is None else a), b) for a, b in interv]
            c = shapely.geometry.polygon.orient(c, 1.0)
            out.append((c, interv, mat, mt, nome))
        return out

    def construir(self, malha_de, topo_cb=None):
        """malha_de(ponto) -> Malha onde a célula fica. topo_cb(malha, a, b, z_a, z_b, celula, vizinha) chama-se em
        cada aresta de topo sem vizinha à mesma cota (para o beiral das lajes)."""
        cels = self._celulas()
        chave = lambda p: (round(p[0] * 1000), round(p[1] * 1000))
        arestas = {}
        for k, (c, *_r) in enumerate(cels):
            for anel in [c.exterior, *c.interiors]:
                co = list(anel.coords)
                for a, b in zip(co[:-1], co[1:]):
                    arestas[(chave(a), chave(b))] = k
        for k, (c, interv, mat, mt, nome) in enumerate(cels):
            rp = c.representative_point()
            m = malha_de((rp.x, rp.y), nome)
            if m is None:
                continue
            for tri in shapely.constrained_delaunay_triangles(c).geoms:
                t = np.array(shapely.geometry.polygon.orient(tri, 1.0).exterior.coords)[:3]
                for i, (z0, z1) in enumerate(interv):
                    m.face([(*q, _val(z1, q)) for q in t], mt if i == len(interv) - 1 else mat, fixa=True)
                    if i > 0:  # o de baixo assenta no chão: sem fundo à vista
                        m.face([(*q, _val(z0, q)) for q in t[::-1]], mat, fixa=True)
            for anel in [c.exterior, *c.interiors]:
                co = list(anel.coords)
                for a, b in zip(co[:-1], co[1:]):
                    v = arestas.get((chave(b), chave(a)))
                    viz = [((_val(z0, a), _val(z0, b)), (_val(z1, a), _val(z1, b))) for z0, z1 in cels[v][1]] if v is not None else []
                    for z0, z1 in interv:
                        A = [((_val(z0, a), _val(z0, b)), (_val(z1, a), _val(z1, b)))]
                        for lo, hi in viz:
                            B = []
                            for (l0, l1), (h0, h1) in A:
                                B.append(((l0, l1), (min(h0, lo[0]), min(h1, lo[1]))))
                                B.append(((max(l0, hi[0]), max(l1, hi[1])), (h0, h1)))
                            A = [x for x in B if max(x[1][0] - x[0][0], x[1][1] - x[0][1]) > 0.003]
                        for (l0, l1), (h0, h1) in A:
                            h0, h1 = max(h0, l0), max(h1, l1)
                            pts = [(*a, l0), (*b, l1)]
                            if h1 - l1 > 0.002:
                                pts.append((*b, h1))
                            if h0 - l0 > 0.002:
                                pts.append((*a, h0))
                            if len(pts) >= 3:
                                m.face(pts, mat, fixa=True)
                    if topo_cb is not None:
                        topo_cb(m, a, b, _val(interv[-1][1], a), _val(interv[-1][1], b), nome, cels[v] if v is not None else None)
        return cels


# ------------------------------------------------------------------ ajudas de planta


def faixa(a, b, d0, d1, s0=0.0, s1=None):
    """Retângulo ao longo de a->b, de s0 a s1 (m), entre as distâncias d0 e d1 à esquerda da linha."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.hypot(*(b - a)))
    t = (b - a) / L
    n = np.array([-t[1], t[0]])
    s1 = L if s1 is None else s1
    return Polygon([a + t * s0 + n * d0, a + t * s1 + n * d0, a + t * s1 + n * d1, a + t * s0 + n * d1])


class Linha:
    """Polilinha com o comprimento seguido: ponto(s), tangente(s), s_de(ponto)."""

    def __init__(self, pts):
        self.p = np.asarray(pts, float)
        self.seg = np.diff(self.p, axis=0)
        self.L = np.hypot(*self.seg.T)
        self.ac = np.concatenate([[0], np.cumsum(self.L)])
        self.ls = LineString(self.p)

    def _i(self, s):
        return int(np.clip(np.searchsorted(self.ac, s, side="right") - 1, 0, len(self.L) - 1))

    def ponto(self, s):
        i = self._i(s)
        return self.p[i] + self.seg[i] / self.L[i] * (s - self.ac[i])

    def tang(self, s):
        i = self._i(s)
        return self.seg[i] / self.L[i]

    def s_de(self, x, y):
        return float(self.ls.project(Point(x, y)))


def tiras_arco(corpo, a, b, d0, d1, sc, larg, nasc, sole, fecho=None, k=10, mat=None, quebrado=False, por_cima=None):
    """Vão em arco aberto no corpo: eixo na distância sc de a->b, da face (d0) até d1 para dentro (à esquerda).
    nasc: cota da nascença; sole: cota do chão do vão (None: sem pedra por baixo). O intradorso sai em k tiras."""
    r = larg / 2
    if quebrado:  # dois arcos de raio = largura
        h = lambda u: math.sqrt(max(0.0, larg ** 2 - (abs(u) + r) ** 2))
    else:
        h = lambda u: math.sqrt(max(0.0, r ** 2 - u ** 2))
    fe = 1.0 if fecho is None else (fecho - nasc) / h(0.0)
    us = [-r * math.cos(math.pi * i / k) for i in range(k + 1)]
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = (b - a) / np.hypot(*(b - a))

    def ceu(x, y):
        u = float((np.array([x, y]) - a) @ t) - sc
        i = int(np.clip(np.searchsorted(us, u) - 1, 0, k - 1))
        f = float(np.clip((u - us[i]) / (us[i + 1] - us[i]), 0, 1))
        return nasc + fe * (h(us[i]) * (1 - f) + h(us[i + 1]) * f)
    for u0, u1 in zip(us[:-1], us[1:]):
        def interv(baixo):
            # só o intervalo de baixo se abre: uma fresta por cima do arco (torre S) continua lá
            return ([(None, sole)] if sole is not None else []) + [(ceu, baixo[0][1]), *baixo[1:]]
        corpo.zona(faixa(a, b, d0, d1, sc + u0, sc + u1), interv, mat=mat)
    return ceu


def vao_reto(corpo, a, b, d0, d1, s0, s1, z0, z1, mat=None):
    """Vão retangular (z1 pode ser função) que furta pedra às zonas de baixo, em qualquer intervalo que atravesse."""
    q = faixa(a, b, d0, d1, s0, s1)
    c = (q.centroid.x, q.centroid.y)

    def interv(baixo):
        out = []
        for lo, hi in baixo:
            lo_n, hi_n = -1e9 if lo is None else _val(lo, c), _val(hi, c)
            if lo_n < z0 < hi_n:
                out += [(lo, z0), (z1, hi)]
            else:
                out.append((lo, hi))
        return out
    corpo.zona(q, interv, mat=mat)
