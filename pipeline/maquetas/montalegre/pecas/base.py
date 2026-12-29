"""Base comum das peças: dados, relevo, malhas, planos, materiais e a torre retangular. Vem do construir.py da 0.8."""
import json
import math
import sys
from pathlib import Path

import bpy  # noqa: I001 (o bpy tem de vir antes do bmesh)
import bmesh
import numpy as np
import shapely
import shapely.affinity
from scipy import ndimage as ndi

MAQ = Path(__file__).resolve().parents[1]
RAIZ = MAQ.parents[2]
sys.path[:0] = [str(MAQ), str(RAIZ / "pipeline")]
import comum as C  # noqa: E402
import perfil as PF  # noqa: E402
from pecas import planta as PL  # noqa: E402
from kit.geometria import ccw, orientar, amostra  # noqa: E402
from kit.materiais import MATS  # noqa: E402
from pecas import materiais as MT  # noqa: E402
from kit.arquitetura import painel  # noqa: E402

RAPIDO = "--rapido" in sys.argv
_cfg = RAIZ / "src" / "data" / "maquetas" / "montalegre.json"
CFG = json.loads(_cfg.read_text())
F = json.loads((MAQ / "dados" / "fontes.json").read_text())
LID = np.load(MAQ / "dados" / "lidar.npz")
LP, LX0, LY0 = float(LID["passo"]), float(LID["x0"]), float(LID["y0"])
MDT = LID["mdt"] / 100.0 + float(LID["base"])
MDS = LID["mds"] / 100.0 + float(LID["base"])
CLS = LID["classe"]
MEDIDAS = {}
rng = np.random.default_rng(1273)  # 1273: foral de D. Afonso III


def _relevo():
    """Grelha de 50 cm do chão (nuvem, classe 2), sem as peças da obra: cada célula tapada ou vazia recebe a cota da
    célula livre mais próxima, por isso o degrau dos muros de suporte cai a meio do muro."""
    s = np.load(MAQ / "dados" / "solo.npz")
    p, x0, y0 = float(s["passo"]), float(s["x0"]), float(s["y0"])
    z = s["z"].astype(float)
    z[z < -32000] = np.nan
    z = z / 100.0 + float(s["base"])
    ny, nx = z.shape
    xs, ys = x0 + p * np.arange(nx), y0 + p * np.arange(ny)
    X, Y = np.meshgrid(xs, ys)
    obra = shapely.contains_xy(PL.OBRA_NO_SOLO.buffer(0.3), X, Y)
    livre = ~np.isnan(z) & ~obra
    # vazios pequenos longe da obra: MDT da DGT
    mdt = amostra(MDT, LX0, LY0, LP, X, Y)
    longe = np.isnan(z) & ~shapely.contains_xy(PL.OBRA_NO_SOLO.buffer(1.5), X, Y)
    z = np.where(longe, mdt, z)
    livre |= longe
    z = np.where(livre, z, 0.0)
    # tira o ruído (mediana de 3 × 3 só com células livres)
    k = ndi.distance_transform_edt(~livre, return_distances=False, return_indices=True)
    z = z[tuple(k)]
    zm = ndi.median_filter(z, size=3)
    z = np.where(livre & (np.abs(zm - z) < 0.6), 0.5 * z + 0.5 * zm, zm)
    # vincos do relevo (sobretudo a sudoeste, entre a cerca e o caminho): média só com células livres, a mais de 1 m da obra
    w = livre.astype(float)
    dl = ndi.distance_transform_edt(~obra) * p
    so = np.clip((-8.0 - X) / 8.0, 0, 1) * np.clip((-22.0 - Y) / 8.0, 0, 1)
    en = np.clip((X - 19.0) / 3.0, 0, 1)                       # a encosta nascente trazia ondas de mato
    so = np.maximum(so, en)
    for sig, f in ((1.6, np.clip((dl - 1.0) / 1.5, 0, 1)), (4.0, so * np.clip((dl - 1.5) / 3.0, 0, 1))):
        m = ndi.gaussian_filter(z * w, sig) / np.maximum(ndi.gaussian_filter(w, sig), 1e-3)
        z = z * (1 - f) + m * f
    return xs, ys, z


XS, YS, ZG = _relevo()


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


def cota(x, y):
    """Chão sem as peças da obra."""
    r = amostra(ZG, XS[0], YS[0], XS[1] - XS[0], x, y)
    return float(r) if np.ndim(r) == 0 or np.size(r) == 1 else r


class Malha:
    """Acumula vértices e faces (material e, se for preciso, UV em metros por face) para um objeto. As primitivas põem
    todas as normais para fora: não se recalculam no fim."""

    def __init__(self, mats):
        self.v, self.f, self.m, self.uv, self.tons = [], [], [], {}, {}
        self.mats = list(mats)

    def i(self, nome):
        if nome not in self.mats:
            self.mats.append(nome)
        return self.mats.index(nome)

    def tom(self, f0, t):
        """As faces desde f0 são uma pedra solta: tom próprio t (e outro bocado da textura)."""
        for i in range(f0, len(self.f)):
            self.tons[i] = t

    def face(self, pts, mat=0, uv=None):
        if isinstance(mat, str):
            mat = self.i(mat)
        b = len(self.v)
        self.v.extend([tuple(map(float, p)) for p in pts])
        if uv is not None:
            self.uv[len(self.f)] = uv
        self.f.append(list(range(b, b + len(pts))))
        self.m.append(mat)

    def poli(self, pts, ref, mat=0, uvf=None):
        """Face com a normal para o lado de ref; uvf(ponto) dá a UV em metros."""
        q = orientar(pts, np.asarray(ref, float))
        self.face(q, mat, None if uvf is None else [uvf(np.asarray(p, float)) for p in q])

    def prisma(self, base, z0, z1, mat=0, topo=True, fundo=False, mat_topo=None):
        n = len(base)
        z0 = list(z0) if np.ndim(z0) else [z0] * n
        z1 = list(z1) if np.ndim(z1) else [z1] * n
        base = [tuple(map(float, p[:2])) for p in base]
        if sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(base, base[1:] + base[:1])) < 0:
            base, z0, z1 = base[::-1], z0[::-1], z1[::-1]
        for i in range(n):
            j = (i + 1) % n
            a, b = base[i], base[j]
            if z1[i] - z0[i] < 1e-4 and z1[j] - z0[j] < 1e-4:
                continue
            self.face([(*a, z0[i]), (*b, z0[j]), (*b, z1[j]), (*a, z1[i])], mat)
        if topo:
            self.face([(*p, z1[i]) for i, p in enumerate(base)], mat if mat_topo is None else mat_topo)
        if fundo:
            self.face([(*p, z0[i]) for i, p in reversed(list(enumerate(base)))], mat)

    def caixa_face(self, f, s0, s1, d0, d1, z0, z1, mat=0, topo=True, fundo=False, mat_topo=None):
        """Caixa encostada a um plano f: de s0 a s1 ao longo, de d0 a d1 para fora."""
        self.prisma([f.xy(s0, d0), f.xy(s1, d0), f.xy(s1, d1), f.xy(s0, d1)], z0, z1, mat, topo=topo, fundo=fundo, mat_topo=mat_topo)

    def piramide(self, base, z0, zp, mat=0):
        base = ccw(base)
        c = np.mean(base, 0)
        n = len(base)
        for i in range(n):
            a, b = base[i], base[(i + 1) % n]
            self.face([(a[0], a[1], z0), (b[0], b[1], z0), (c[0], c[1], zp)], mat)

    def cilindro(self, c, r, z0, z1, mat=0, k=12, topo=True, r1=None):
        r1 = r if r1 is None else r1
        a = np.linspace(0, 2 * math.pi, k, endpoint=False)
        b0 = [(c[0] + r * math.cos(t), c[1] + r * math.sin(t), z0) for t in a]
        b1 = [(c[0] + r1 * math.cos(t), c[1] + r1 * math.sin(t), z1) for t in a]
        for i in range(k):
            j = (i + 1) % k
            self.face([b0[i], b0[j], b1[j], b1[i]], mat)
        if topo and r1 > 0.01:
            self.face(b1, mat)

    def barra(self, p0, p1, r, mat=0, k=6, pontas=False):
        """Barra (tubo) de p0 a p1 (3D), de secção poligonal."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        ax = unit(p1 - p0)
        a1 = unit(np.cross(ax, [0, 0, 1] if abs(ax[2]) < 0.9 else [1, 0, 0]))
        a2 = np.cross(ax, a1)
        ang = np.linspace(0, 2 * math.pi, k, endpoint=False) + (math.pi / 4 if k == 4 else 0)
        c0 = [p0 + r * (math.cos(t) * a1 + math.sin(t) * a2) for t in ang]
        c1 = [p1 + r * (math.cos(t) * a1 + math.sin(t) * a2) for t in ang]
        for i in range(k):
            j = (i + 1) % k
            self.face([c0[i], c0[j], c1[j], c1[i]], mat)
        if pontas:
            self.face(c1, mat)
            self.face(c0[::-1], mat)

    # ---- peças sobre um plano vertical f (s, z); o contorno pode vir em qualquer sentido
    def painel(self, f, contorno, furos=(), mat=0, d=0.0):
        """Face plana a d da face, com furos (Delaunay restringida)."""
        painel(self, f, contorno, furos, self.i(mat) if isinstance(mat, str) else mat, d=d)

    def bordo(self, f, contorno, d0, d1, mat, dentro=False):
        """Faces laterais entre d0 < d1; dentro=True dá o interior de um vão."""
        c = ccw(contorno)
        for (s1, z1), (s2, z2) in zip(c, c[1:] + c[:1]):
            q = [f.p(s1, d0, z1), f.p(s2, d0, z2), f.p(s2, d1, z2), f.p(s1, d1, z1)]
            self.face(q[::-1] if dentro else q, mat)

    def laje(self, f, contorno, d0, d1, mat, tras=False):
        """Peça de contorno (s, z) com a frente em d1 e encostada em d0."""
        self.painel(f, contorno, (), mat, d=d1)
        self.bordo(f, contorno, d0, d1, mat)
        if tras:
            self.painel(Plano(f.o, -f.t, n=-f.n), [(-s, z) for s, z in contorno], (), mat, d=-d0)

    def perfil(self, f, s0, s1, per, mat):
        """Perfil (d, z) extrudido ao longo da face de s0 a s1 (mísulas, cornijas), fechado nas pontas."""
        per = ccw(per)
        for (d1, z1), (d2, z2) in zip(per, per[1:] + per[:1]):
            self.face([f.p(s1, d1, z1), f.p(s1, d2, z2), f.p(s0, d2, z2), f.p(s0, d1, z1)], mat)
        t = np.array([f.t[0], f.t[1], 0.0])
        for s, ref in ((s0, -t), (s1, t)):
            pol = shapely.Polygon(per)
            for tr in shapely.constrained_delaunay_triangles(pol).geoms:
                self.poli([f.p(s, d, z) for d, z in np.array(tr.exterior.coords)[:3]], ref, mat)

    def objeto(self, nome, elemento, pai, uv=1.0, liso=False, linha=None, planos=(), chao=False):
        """Malha no Blender. UV em metros da textura de cada material (MT.METROS): as faces a pique seguem a direção da face, ou o
        comprimento ao longo de `linha` (muros em curva), com v = cota; as horizontais vão em planta, na direção da linha ou do
        mundo. `planos`: (materiais, ponto, normal, passo, de, até) corta as faces em grelha para a cor por vértice ter pormenor.
        chao=True escurece o pé dos muros."""
        me = bpy.data.meshes.new(nome)
        me.from_pydata(self.v, [], self.f)
        me.update()
        for m in self.mats:
            me.materials.append(MATS[m])
        me.polygons.foreach_set("material_index", self.m)
        ob = bpy.data.objects.new(nome, me)
        bpy.context.scene.collection.objects.link(ob)
        tons = np.ones(len(self.f), np.float32)
        for k, t in self.tons.items():
            tons[k] = t
        dada = np.zeros(len(self.f), np.int32)
        dada[list(self.uv)] = 1
        me.attributes.new("tom", "FLOAT", "FACE").data.foreach_set("value", tons)
        me.attributes.new("dada", "INT", "FACE").data.foreach_set("value", dada)
        if uv:
            lay = me.uv_layers.new(name="UVMap").data
            for k, q in self.uv.items():
                ini = me.polygons[k].loop_start
                for j, (a, b) in enumerate(q):
                    lay[ini + j].uv = (a, b)
        bm = bmesh.new()
        bm.from_mesh(me)
        for mats, co, no, passo, d0, d1 in planos:
            ids = {self.mats.index(x) for x in mats if x in self.mats}
            co, no = np.asarray(co, float), unit(no)
            for d in np.arange(d0, d1, passo):
                fs = [f for f in bm.faces if f.material_index in ids]
                g = list({e for f in fs for e in f.edges}) + fs + list({v for f in fs for v in f.verts})
                bmesh.ops.bisect_plane(bm, geom=g, plane_co=tuple(co + no * d), plane_no=tuple(no), dist=1e-4)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.001)
        bm.to_mesh(me)
        bm.free()
        if liso:
            me.shade_smooth()
        if uv:
            self._pintar(me, linha, chao)
        for a in ("tom", "dada"):
            me.attributes.remove(me.attributes[a])
        if elemento:
            ob["elemento"] = elemento
        ob.parent = pai
        return ob

    def _pintar(self, me, linha, chao):
        nl, nf = len(me.loops), len(me.polygons)
        get = lambda col, k, n, d: (lambda a: (col.foreach_get(k, a), a)[1])(np.empty(n, d))  # noqa: E731
        co = get(me.vertices, "co", len(me.vertices) * 3, np.float32).reshape(-1, 3).astype(float)
        vi, lt = get(me.loops, "vertex_index", nl, np.int32), get(me.polygons, "loop_total", nf, np.int32)
        nr = get(me.polygons, "normal", nf * 3, np.float32).reshape(-1, 3).astype(float)
        mi = get(me.polygons, "material_index", nf, np.int32)
        tom, dada = get(me.attributes["tom"].data, "value", nf, np.float32).astype(float), get(me.attributes["dada"].data, "value", nf, np.int32)
        pol = np.repeat(np.arange(nf), lt)
        ini = np.concatenate([[0], np.cumsum(lt)[:-1]])
        P, N = co[vi], nr[pol]
        C = np.add.reduceat(P, ini, axis=0) / lt[:, None]
        hz = np.abs(nr[:, 2]) > 0.72
        h = np.maximum(np.hypot(nr[:, 0], nr[:, 1]), 1e-6)
        t = np.stack([-nr[:, 1] / h, nr[:, 0] / h], 1)
        u = (P[:, :2] * t[pol]).sum(1) + 3.7 * np.round(np.arctan2(t[pol, 1], t[pol, 0]), 1)
        v = P[:, 2].copy()
        u, v = np.where(hz[pol], P[:, 0], u), np.where(hz[pol], P[:, 1], v)
        inc = ~hz & (h < 0.93)                    # faces inclinadas: v pela inclinação, à escala
        v = np.where(inc[pol], (P[:, 2] - 1010.0) / h[pol], v)
        if linha is not None:
            # uma linha ou várias (aresta de fora e de dentro): cada face segue a mais próxima que lhe seja paralela
            linhas = linha if isinstance(linha, list) and (isinstance(linha[0], shapely.LineString) or np.ndim(linha[0]) == 2) else [linha]
            melhor = np.full(nf, 1e9)
            pc, pp = shapely.points(C[:, :2]), shapely.points(P[:, :2])
            D = P[:, :2] - C[pol, :2]
            ext = lambda q: np.maximum.reduceat(q, ini) - np.minimum.reduceat(q, ini)  # noqa: E731
            et = ext((P[:, :2] * t[pol]).sum(1))
            for L in linhas:
                L = L if isinstance(L, shapely.LineString) else shapely.LineString(L)
                along, sc = shapely.line_locate_point(L, pp), shapely.line_locate_point(L, pc)
                if L.is_closed:                       # a face que passa a costura do anel fica contínua
                    along = along + L.length * np.round((sc[pol] - along) / L.length)
                a, b = (shapely.get_coordinates(shapely.line_interpolate_point(L, np.clip(sc + d, 0, L.length))) for d in (-0.15, 0.15))
                tg = (b - a) / np.maximum(np.hypot(*(b - a).T), 1e-6)[:, None]
                cs = (tg * t).sum(1)
                paral = (np.abs(cs) > 0.75) | hz
                dl = np.where(paral, shapely.distance(L, pc), 1e9)
                k = dl < melhor
                melhor = np.where(k, dl, melhor)
                # sem esticões: se o comprimento na linha não bate com o da face (pontas, esquinas), projeta-se a direito
                q = ext(along) / np.maximum(et, 1e-6)
                mau = (et > 0.03) & ((q < 0.87) | (q > 1.15))
                direito = sc[pol] + np.where(cs < 0, -1, 1)[pol] * (D * t[pol]).sum(1)
                uv_ = np.where(mau[pol], direito, along)
                lado = tg[:, 0] * (C[:, 1] - a[:, 1]) - tg[:, 1] * (C[:, 0] - a[:, 0])
                dc = shapely.distance(L, pc) * np.sign(lado)
                uh, vh = sc[pol] + (D * tg[pol]).sum(1), dc[pol] + (D * np.stack([-tg[:, 1], tg[:, 0]], 1)[pol]).sum(1)
                u = np.where(k[pol], np.where(hz[pol], uh, uv_), u)
                v = np.where((k & hz)[pol], vh, v)
        solta = tom != 1.0                        # cada pedra solta mostra outro bocado de textura
        u, v = u + np.where(solta, tom * 137.0, 0)[pol], v + np.where(solta, tom * 71.0, 0)[pol]
        lay = me.uv_layers.active.data
        uv = np.empty(nl * 2, np.float32)
        lay.foreach_get("uv", uv)
        uv = uv.reshape(-1, 2).astype(float)
        uv = np.where((dada[pol] == 1)[:, None], uv, np.stack([u, v], 1))
        met = np.array([MT.METROS.get(m, 1.0) for m in self.mats])[mi][pol]
        uv = uv / met[:, None]
        # a compressão arredonda as UV à escala da maior: tiram-se repetições inteiras (a textura repete, nada muda) às cotas de
        # mil metros e ao deslocamento das pedras soltas, senão as faces pequenas saem às riscas
        mf = met[ini]
        so = solta & (dada == 0)
        uv -= np.stack([np.where(so, np.floor(tom * 137.0 / mf), 0), np.where(so, np.floor(tom * 71.0 / mf), 0)], 1)[pol]
        alta = np.add.reduceat(uv[:, 1] * met, ini) / lt > 500
        uv[:, 1] -= np.where(alta, np.round(1010.0 / mf), 0)[pol]
        lay.foreach_set("uv", uv.astype(np.float32).ravel())
        cor = np.ones((nl, 4))
        alto = P[:, 2] - cota(P[:, 0], P[:, 1]) if chao else None
        for i, m in enumerate(self.mats):
            k = mi[pol] == i
            if k.any():
                c = MT.cor(m, P[k], N[k], tom[pol][k], None if alto is None else alto[k])
                if c is not None:
                    cor[k, :3] = c
        at = me.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
        at.data.foreach_set("color", np.clip(cor, 0, 1).astype(np.float32).ravel())


class Plano:
    """Plano vertical: ponto (o + t·s + n·d, z)."""

    def __init__(self, o, t, n=None):
        self.o = np.array(o, float)
        self.t = unit(t)
        self.n = np.array([self.t[1], -self.t[0]]) if n is None else unit(n)

    def xy(self, s, d):
        return self.o + self.t * s + self.n * d

    def p(self, s, d, z):
        q = self.xy(s, d)
        return (q[0], q[1], z)


def plano_por(a, b, para=None):
    """Plano pelos pontos a e b (planta), com s = 0 a meio; `para` é um ponto do lado de fora."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    f = Plano((a + b) / 2, b - a)
    if para is not None and (np.asarray(para, float) - f.o) @ f.n < 0:
        f = Plano((a + b) / 2, a - b)
    return f


# ---------------------------------------------------------------- contornos e peças de pedra

def quebrado(sc, w, za, zi, zt, k=7):
    """Vão em arco quebrado: ombreiras até zi e dois arcos até ao fecho zt. Anti-horário, a começar na soleira."""
    r0, h = w / 2, zt - zi
    if h <= r0 + 1e-6:
        c, R = 0.0, r0
        a = np.linspace(0, math.pi, 2 * k + 1)
        arco = [(sc + r0 * math.cos(x), zi + h * math.sin(x)) for x in a]
    else:
        c = (h * h - r0 * r0) / (2 * r0)
        R = r0 + c
        am = math.atan2(h, c)
        dir_ = [(sc - c + R * math.cos(x), zi + R * math.sin(x)) for x in np.linspace(0, am, k + 1)]
        arco = dir_ + [(2 * sc - s, z) for s, z in dir_[-2::-1]]
    return [(sc - r0, za), (sc + r0, za)] + arco


def retangulo(s0, s1, z0, z1):
    return [(s0, z0), (s1, z0), (s1, z1), (s0, z1)]


def aduelas(m, f, sc, w, zi, zt, larg, sal, mat, n=9, d0=0.0):
    """Aduelas à volta do arco quebrado (mesma curva de `quebrado`), em blocos separados por uma junta fina."""
    k = 6 * n
    dentro_ = np.array(quebrado(sc, w, zi, zi, zt, k // 2)[2:])
    ref = np.array([sc, zi - 0.0])
    for j in range(n):
        i0, i1 = int(round(j * (len(dentro_) - 1) / n)), int(round((j + 1) * (len(dentro_) - 1) / n))
        meio = (i0 + i1) // 2
        a = [dentro_[i0], dentro_[meio], dentro_[i1]]
        fora_ = [p + unit(p - ref) * larg for p in a]
        q = np.array(a + fora_[::-1])
        c = q.mean(0)
        q = c + (q - c) * 0.975
        m.laje(f, [tuple(p) for p in q], d0, d0 + sal, mat)


def ombreiras(m, f, sc, w, za, zi, sal, mat, n=4, d0=0.0):
    for sg in (-1, 1):
        for i in range(n):
            z0, z1 = za + i * (zi - za) / n, za + (i + 1) * (zi - za) / n - 0.012
            larg = 0.36 if (i + (sg > 0)) % 2 == 0 else 0.24
            sa, sb = sorted((sc + sg * w / 2, sc + sg * (w / 2 + larg)))
            m.laje(f, retangulo(sa, sb, z0, z1), d0, d0 + sal, mat)


def bloco(m, c, ang, comp, larg, z0, z1, mat, r=None, irr=0.05, topo=0.93):
    """Bloco de pedra anguloso: base retangular rodada, topo mais pequeno e torto."""
    r = rng if r is None else r
    ca, sa = math.cos(ang), math.sin(ang)
    f0 = len(m.f)
    b, t = [], []
    for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        du, dv = u * comp / 2 + r.normal(0, irr * comp / 2), v * larg / 2 + r.normal(0, irr * larg / 2)
        b.append((c[0] + ca * du - sa * dv, c[1] + sa * du + ca * dv, z0))
        du, dv = du * topo + r.normal(0, irr * comp / 3), dv * topo + r.normal(0, irr * larg / 3)
        t.append((c[0] + ca * du - sa * dv, c[1] + sa * du + ca * dv, z1 + r.normal(0, irr * 0.6)))
    for i in range(4):
        j = (i + 1) % 4
        m.face([b[i], b[j], t[j]], mat)
        m.face([b[i], t[j], t[i]], mat)
    m.face([t[0], t[1], t[2]], mat)
    m.face([t[0], t[2], t[3]], mat)
    m.tom(f0, float(np.exp(r.normal(-0.02, 0.13))))


def empedrado(m, pol, z0, z1, tam, mat, jz=0.08, falta=0.0, r=None, junta=0.012, along=1.0, ang=0.0, cota_falta=None):
    """Pedras irregulares que enchem um polígono (células de Voronoi de uma malha desencontrada), cada uma com a sua
    altura: topos toscos, muros secos rasteiros, lajes soltas. z0 e z1: cotas ou funções de (x, y)."""
    r = rng if r is None else r
    fz0 = z0 if callable(z0) else (lambda x, y: z0)
    fz1 = z1 if callable(z1) else (lambda x, y: z1)
    ca, sa = math.cos(ang), math.sin(ang)
    x0, y0, x1, y1 = shapely.affinity.rotate(pol, -math.degrees(ang), origin=(0, 0)).bounds
    pts = []
    tx, ty = tam * along, tam / along
    for i, y in enumerate(np.arange(y0 - 2 * ty, y1 + 2 * ty, ty)):
        for x in np.arange(x0 - 2 * tx, x1 + 2 * tx, tx):
            a, b = x + (i % 2) * tx / 2 + r.uniform(-0.3, 0.3) * tx, y + r.uniform(-0.28, 0.28) * ty
            pts.append((ca * a - sa * b, sa * a + ca * b))
    n = 0
    for c in shapely.get_parts(shapely.voronoi_polygons(shapely.MultiPoint(pts), extend_to=pol.buffer(3))):
        for q in shapely.get_parts(c.intersection(pol)):
            if q.geom_type != "Polygon" or q.area < 0.12 * tam * tam:
                continue
            q = q.buffer(-junta, join_style="mitre").simplify(0.03)
            if q.is_empty or q.geom_type != "Polygon" or q.area < 0.08 * tam * tam:
                continue
            if r.random() < falta:
                continue
            b = np.array(q.exterior.coords)[:-1]
            cx, cy = q.centroid.x, q.centroid.y
            zt = float(fz1(cx, cy)) + r.normal(0, jz)
            gx, gy = r.normal(0, 0.06, 2)
            bb = [min(float(fz0(*p)), zt - 0.03) for p in b]
            f0 = len(m.f)
            m.prisma(b, bb, [zt + gx * (p[0] - cx) + gy * (p[1] - cy) for p in b], mat)
            m.tom(f0, float(np.exp(r.normal(-0.02, 0.13))))
            n += 1
    return n


def pedra_topo(m, q, z0, z, mat, mat_topo, r, bisel=0.045, tomb=0.05):
    """Uma pedra de muro (planta q): lados de z0 a z, aresta boleada e topo próprio. Encostada às vizinhas, sem frinchas."""
    q = np.array(ccw([tuple(p) for p in q]), float)
    c = q.mean(0)
    d = np.maximum(np.hypot(*(q - c).T), 1e-6)
    t = c + (q - c) * (1 - np.minimum(bisel * 1.25 / d, 0.35))[:, None]
    gx, gy = r.normal(0, tomb, 2)
    zz = lambda p: z + gx * (p[0] - c[0]) + gy * (p[1] - c[1])  # noqa: E731
    n = len(q)
    z0 = [min(a, z - 0.1) for a in z0]
    cai = bisel * r.uniform(0.6, 1.3, n)
    for i in range(n):
        j = (i + 1) % n
        m.face([(*q[i], z0[i]), (*q[j], z0[j]), (*q[j], zz(q[j]) - cai[j]), (*q[i], zz(q[i]) - cai[i])], mat)
    f0 = len(m.f)
    for i in range(n):
        j = (i + 1) % n
        m.face([(*q[i], zz(q[i]) - cai[i]), (*q[j], zz(q[j]) - cai[j]), (*t[j], zz(t[j])), (*t[i], zz(t[i]))], mat_topo)
    m.face([(*p, zz(p)) for p in t], mat_topo)
    m.tom(f0, float(np.exp(r.normal(-0.02, 0.10))) + 1e-4)


def muro_seco(m, linha, larg, z0, zt, mat, mat_topo, r, passo=(0.35, 0.75), filas=1, dente=0.08, torto=0.035, bisel=0.045, dentro=None):
    """Muro contínuo de alvenaria tosca ao longo de uma linha: faces de fiadas deitadas (textura), topo de pedras encostadas, cada
    uma à sua altura. larg, z0 e zt: valores ou funções (larg de s; z de x, y). Devolve as duas arestas, para as UV."""
    L = shapely.LineString(linha)
    fl = larg if callable(larg) else (lambda s: larg)
    fz0, fzt = (f if callable(f) else (lambda x, y, f=f: f) for f in (z0, zt))
    ss = [0.0]
    while ss[-1] < L.length - passo[0]:
        ss.append(ss[-1] + r.uniform(*passo))
    ss[-1] = L.length
    G = []
    for s in ss:
        a, p, b = (np.array(L.interpolate(min(max(s + d, 0), L.length)).coords[0]) for d in (-0.2, 0, 0.2))
        n = unit([b[1] - a[1], a[0] - b[0]])
        e = np.linspace(-0.5, 0.5, filas + 1) * fl(s)
        G.append([p + n * (x + r.normal(0, torto * (1 if j in (0, filas) else 1.4))) for j, x in enumerate(e)])
    for i in range(len(ss) - 1):
        for j in range(filas):
            q = [G[i][j], G[i + 1][j], G[i + 1][j + 1], G[i][j + 1]]
            c = np.mean(q, 0)
            if dentro is not None and not dentro.contains(shapely.Point(c)):
                continue
            pedra_topo(m, q, [fz0(*p) for p in ccw([tuple(p) for p in q])], fzt(*c) + r.uniform(-dente, dente), mat, mat_topo, r, bisel)
    return [shapely.LineString([g[0] for g in G]), shapely.LineString([g[-1] for g in G])]


def prisma_z(m, pol, z0, z1, mat, mat_topo=None, lados=True):
    """Prisma de um polígono (com buracos) com o fundo e o topo por vértice (cotas ou funções de x, y)."""
    fz0 = z0 if callable(z0) else (lambda x, y: z0)
    fz1 = z1 if callable(z1) else (lambda x, y: z1)
    for pg in shapely.get_parts(pol):
        if pg.geom_type != "Polygon" or pg.area < 1e-4:
            continue
        pg = shapely.geometry.polygon.orient(pg, 1)
        if lados:
            for anel in [pg.exterior] + list(pg.interiors):
                b = np.array(anel.coords)
                for a, c in zip(b[:-1], b[1:]):
                    m.face([(*a, fz0(*a)), (*c, fz0(*c)), (*c, fz1(*c)), (*a, fz1(*a))], mat)
        for t in shapely.constrained_delaunay_triangles(pg).geoms:
            cs = np.array(t.exterior.coords)[:3]
            if shapely.Polygon(cs).area > 1e-5:
                m.poli([(x, y, fz1(x, y)) for x, y in cs], (0, 0, 1), mat if mat_topo is None else mat_topo)


def desviar(pts, d):
    """Linha paralela (d > 0 para a direita de quem anda), vértice a vértice, com as esquinas em mitra."""
    p = np.asarray(pts, float)
    t = np.diff(p, axis=0)
    t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
    nn = np.stack([t[:, 1], -t[:, 0]], 1)
    out = []
    dd = np.broadcast_to(np.asarray(d, float), (len(p),))
    for i in range(len(p)):
        a, b = nn[max(i - 1, 0)], nn[min(i, len(nn) - 1)]
        w = unit(a + b)
        out.append(p[i] + w * dd[i] / max(float(w @ a), 0.4))
    return np.array(out)


def comprimentos(pts):
    p = np.asarray(pts, float)[:, :2]
    return np.concatenate([[0], np.cumsum(np.hypot(*np.diff(p, axis=0).T))])


def guarda_ferro(m, pts3, mat, alt=1.0):
    """Guarda-corpo de ferro de barras verticais: prumos a 1,5 m, corrimão, travessa em baixo e barras a 0,13 m."""
    from kit.arquitetura import guarda
    guarda(m, pts3, mat, alt=alt, passo=1.6, r=0.018, travessas=(0.1,), ripas=0.14)


def srgb(*c):
    """Cor sRGB 0–255 para a convenção do kit (0–1)."""
    return tuple(v / 255 for v in c)


# ---------------------------------------------------------------- cena

GRUPOS = {}


def abrir_cena():
    for ob in list(bpy.data.objects):  # a cena de arranque do bpy traz um cubo, uma luz e uma câmara
        bpy.data.objects.remove(ob)
    raiz = bpy.data.objects.new("Castelo_Montalegre", None)
    bpy.context.scene.collection.objects.link(raiz)
    raiz["origem_lat"], raiz["origem_lon"] = CFG["origem"]["lat"], CFG["origem"]["lon"]
    raiz["variante"], raiz["versao"] = CFG["variante"], CFG["versao"]
    for g in ["Terreno", "Torre", "Torres", "Muralhas", "Envolvente", "Vegetacao"]:   # o visor enquadra "Muralhas_grupo"
        e = bpy.data.objects.new(g + "_grupo", None)
        bpy.context.scene.collection.objects.link(e)
        e.parent = raiz
        GRUPOS[g] = e


class Torre:
    """Torre retangular de comum.TORRES: centro c, eixos eu (azimute az) e ev (90° à esquerda), meias medidas."""

    def __init__(self, nome):
        t = C.TORRES[nome]
        self.nome = nome
        self.c = np.array(t["c"], float)
        eu, ev = C.eixos(t["az"])
        self.eu, self.ev = np.array(eu), np.array(ev)
        self.mu, self.mv = t["mu"], t["mv"]

    def W(self, u, v):
        return self.c + self.eu * u + self.ev * v

    def rect(self, ru, rv):
        return [self.W(-ru, -rv), self.W(ru, -rv), self.W(ru, rv), self.W(-ru, rv)]

    def faces(self, folga=0.0):
        """Planos das quatro faces: s ao longo da face, da esquerda para a direita de quem olha de fora."""
        mu, mv = self.mu + folga, self.mv + folga
        return {"+u": (Plano(self.W(mu, 0), self.ev, n=self.eu), mv),
                "+v": (Plano(self.W(0, mv), -self.eu, n=self.ev), mu),
                "-u": (Plano(self.W(-mu, 0), -self.ev, n=-self.eu), mv),
                "-v": (Plano(self.W(0, -mv), self.eu, n=-self.ev), mu)}

    def chao(self, d=1.2):
        """Chão (MDT) a d metros de cada face: o mínimo e o mediano."""
        zs = []
        for f, meia in self.faces().values():
            for s in np.linspace(-meia + 0.5, meia - 0.5, 9):
                zs.append(cota(*f.xy(s, d)))
        return float(np.min(zs)), float(np.median(zs))

    def pol(self, folga=0.0):
        return shapely.Polygon(self.rect(self.mu + folga, self.mv + folga))
