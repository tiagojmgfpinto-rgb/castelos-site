"""Peças da maqueta de Silves com vãos de profundidade real e normais explícitas (nada depende de recalcular normais).

Uma face vertical é uma Face(A, B, nfora): s ao longo de A→B, z a cota e d a distância para fora. As paredes com vãos são
o polígono da parede menos o contorno dos vãos, triangulado; cada vão é um túnel entre dois contornos com o mesmo número de
pontos (o de fora e o de dentro podem ser diferentes: uma fresta estreita por fora e uma janela larga por dentro)."""
import math

import numpy as np
import shapely


def unit(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def face_n(m, pts, n, mat):
    """Junta a face com a normal virada para n (inverte a ordem dos pontos, se preciso)."""
    p = np.asarray(pts, float)
    q = np.roll(p, -1, axis=0)
    nn = np.array([np.sum((p[:, 1] - q[:, 1]) * (p[:, 2] + q[:, 2])), np.sum((p[:, 2] - q[:, 2]) * (p[:, 0] + q[:, 0])),
                   np.sum((p[:, 0] - q[:, 0]) * (p[:, 1] + q[:, 1]))])
    m.face(p if float(nn @ np.asarray(n, float)) >= 0 else p[::-1], mat)


class Face:
    def __init__(self, A, B, nfora):
        self.A, self.B = np.asarray(A, float), np.asarray(B, float)
        self.L = float(np.linalg.norm(self.B - self.A))
        self.t = (self.B - self.A) / max(self.L, 1e-9)
        n = np.array([self.t[1], -self.t[0]])
        self.n = n if float(n @ np.asarray(nfora, float)[:2]) >= 0 else -n
        self.n3 = np.array([*self.n, 0.0])

    def p(self, s, z, d=0.0):
        q = self.A + self.t * s + self.n * d
        return (float(q[0]), float(q[1]), float(z))

    def pts(self, cont, d=0.0):
        return [self.p(s, z, d) for s, z in cont]

    def recuada(self, d):
        """A mesma face, d para fora (d < 0: para dentro)."""
        return Face(self.A + self.n * d, self.B + self.n * d, self.n)


def ret(s0, s1, z0, z1):
    return [(s0, z0), (s1, z0), (s1, z1), (s0, z1)]


def arco_redondo(sc, w, zs, zimp, k=12):
    """Contorno (anti-horário) de um vão em arco de volta perfeita: soleira zs, arranque zimp."""
    r = w / 2
    return [(sc - r, zs), (sc + r, zs)] + [(sc + r * math.cos(a), zimp + r * math.sin(a)) for a in np.linspace(0, math.pi, k + 1)]


def _quebrado(sc, a, zimp, h, k):
    """Meios arcos de um arco quebrado de meia largura a e flecha h, da direita para a esquerda."""
    R = (h * h + a * a) / (2 * a)
    f = math.atan2(h, R - a) if R > a else math.pi - math.atan2(h, a - R)
    d = [(sc + a - R + R * math.cos(x), zimp + R * math.sin(x)) for x in np.linspace(0, f, k // 2 + 1)]
    return d + [(2 * sc - s, z) for s, z in d[-2::-1]]


def arco_quebrado(sc, w, zs, zimp, zap, k=12):
    return [(sc - w / 2, zs), (sc + w / 2, zs)] + _quebrado(sc, w / 2, zimp, zap - zimp, k)


def triangulos(poly):
    out = []
    for g in shapely.get_parts(poly):
        if g.geom_type != "Polygon" or g.area < 1e-5:
            continue
        for t in shapely.constrained_delaunay_triangles(g).geoms:
            out.append(np.array(t.exterior.coords)[:3])
    return out


def parede_furada(m, F, contorno, furos, mat, d=0.0, sentido=1):
    """Parede plana de contorno (s, z) com furos (contornos): normal para fora (sentido 1) ou para dentro (−1)."""
    pl = shapely.Polygon(contorno)
    if not furos:
        return face_n(m, F.pts(contorno, d), F.n3 * sentido, mat)
    pl = pl.difference(shapely.union_all([shapely.Polygon(f) for f in furos]))
    for t in triangulos(pl):
        face_n(m, F.pts(t, d), F.n3 * sentido, mat)


def tunel(m, A, B, mat, mat_piso=None, sem=()):
    """Paredes do vão entre os contornos 3D A e B (mesmo número de pontos), viradas para o eixo. A primeira aresta de cada
    contorno (0→1) é a soleira (mat_piso)."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    ca, cb = (A.min(0) + A.max(0)) / 2, (B.min(0) + B.max(0)) / 2
    n = len(A)
    for i in range(n):
        if i in sem:
            continue
        j = (i + 1) % n
        q = [A[i], A[j], B[j], B[i]]
        if np.linalg.norm(A[i] - A[j]) < 1e-4 and np.linalg.norm(B[i] - B[j]) < 1e-4:
            continue
        meio = np.mean(q, 0)
        alvo = (ca + cb) / 2
        face_n(m, q, alvo - meio, mat_piso if (i == 0 and mat_piso) else mat)


def nicho(m, F, cont, prof, mat, mat_fundo, mat_piso=None, d=0.0):
    """Vão aberto na face F com fundo escuro a `prof` para dentro."""
    tunel(m, F.pts(cont, d), F.pts(cont, d - prof), mat, mat_piso)
    face_n(m, F.pts(cont, d - prof), F.n3, mat_fundo)


def aduelas_arco(m, F, dentro, fora, mats, saliencia=0.04, folga=0.012, d=0.0):
    """Aduelas entre as linhas (s, z) dentro e fora (mesmo número de pontos, de uma nascença à outra), uma peça por troço,
    salientes da parede, com junta aberta entre elas."""
    I, O = np.asarray(dentro, float), np.asarray(fora, float)
    for j in range(len(I) - 1):
        a, b, c, e = I[j], I[j + 1], O[j + 1], O[j]
        u1, u2 = unit(b - a) * folga, unit(c - e) * folga
        q = [a + u1, b - u1, c - u2, e + u2]
        mat = mats[j % len(mats)]
        face_n(m, F.pts(q, d + saliencia), F.n3, mat)
        cen = np.mean(q, 0)
        for k in range(4):
            p0, p1 = q[k], q[(k + 1) % 4]
            fora2 = (p0 + p1) / 2 - cen
            face_n(m, [F.p(*p0, d), F.p(*p1, d), F.p(*p1, d + saliencia), F.p(*p0, d + saliencia)],
                   np.array([*(F.t * fora2[0]), fora2[1]]), mat)


def linha_redonda(sc, r, zimp, k):
    return [(sc + r * math.cos(a), zimp + r * math.sin(a)) for a in np.linspace(0, math.pi, k + 1)]


def linha_quebrada(sc, a, zimp, h, k):
    return _quebrado(sc, a, zimp, h, k)


def caixa(m, q, z0, z1, mat, mat_topo=None, fundo=False):
    """Prisma de planta q (qualquer sentido) entre z0 e z1, faces para fora."""
    pl = shapely.Polygon(q)
    q = np.array(shapely.geometry.polygon.orient(pl).exterior.coords)[:-1]
    n = len(q)
    z0 = np.broadcast_to(np.asarray(z0, float), n)
    z1 = np.broadcast_to(np.asarray(z1, float), n)
    for i in range(n):
        j = (i + 1) % n
        m.face([(*q[i], z0[i]), (*q[j], z0[j]), (*q[j], z1[j]), (*q[i], z1[i])], mat)
    m.face([(*q[i], z1[i]) for i in range(n)], mat if mat_topo is None else mat_topo)
    if fundo:
        m.face([(*q[i], z0[i]) for i in range(n)][::-1], mat)


def laje(m, poly, z0, z1, mat, mat_topo=None):
    """Prisma de um polígono shapely (com buracos): topo triangulado e faces de lado."""
    for g in shapely.get_parts(poly):
        if g.geom_type != "Polygon" or g.area < 1e-3:
            continue
        g = shapely.geometry.polygon.orient(g)
        for t in triangulos(g):
            face_n(m, [(*p, z1) for p in t], (0, 0, 1), mat if mat_topo is None else mat_topo)
        for an in [g.exterior] + list(g.interiors):
            c = np.array(an.coords)
            for a, b in zip(c[:-1], c[1:]):
                m.face([(*a, z0), (*b, z0), (*b, z1), (*a, z1)], mat)


def merlao(m, F, s0, s1, z0, z1, esp, mat, janela=True, mat_vao=None, passante=False):
    """Merlão retangular de capa plana, de espessura esp para dentro da face F. Com janela: vão quadrado de 0,37 × 0,55 m
    por dentro, que afunila até uma fresta de 0,09 m por fora (c072). passante: o vão abre-se de lado a lado (0,35 × 0,50 m), como na 046."""
    sc = (s0 + s1) / 2
    zb = z0 - 0.02
    D = -esp
    if janela and s1 - s0 > 1.0:
        fo = ret(sc - 0.045, sc + 0.045, z0 + 0.10, z0 + 0.60)
        de = ret(sc - 0.185, sc + 0.185, z0 + 0.06, z0 + 0.62)
        if passante:
            fo = ret(sc - 0.175, sc + 0.175, z0 + 0.09, z0 + 0.59)
    else:
        fo = de = None
    parede_furada(m, F, ret(s0, s1, zb, z1), [fo] if fo else [], mat, 0.0)
    parede_furada(m, F, ret(s0, s1, zb, z1), [de] if de else [], mat, D, -1)
    if fo:
        janela_fresta(m, F, F, fo, de, D, mat, mat_vao or mat, passante=passante)
    t3 = np.array([*F.t, 0.0])
    for s, sg in ((s0, -1), (s1, 1)):
        face_n(m, [F.p(s, zb), F.p(s, zb, D), F.p(s, z1, D), F.p(s, z1)], t3 * sg, mat)
    face_n(m, [F.p(s0, z1), F.p(s1, z1), F.p(s1, z1, D), F.p(s0, z1, D)], (0, 0, 1), mat)


def janela_fresta(m, F, G, fo, de, D, mat, mat_fundo, prof=0.34, passante=False):
    """Vão que é uma janela larga por dentro (contorno de na face G, recuada D) e uma fresta por fora (contorno fo na face F):
    a janela entra direita `prof` m, tem um fundo em penumbra e só a fresta atravessa o resto do muro."""
    sg = 1.0 if G.n @ F.n > 0 else -1.0                     # G pode ser a face de dentro, com a normal ao contrário
    d0 = D if G is F else 0.0
    d1 = d0 + prof if sg > 0 else d0 - prof
    if passante:                                             # sem fundo: as ombreiras vão direitas de uma face à outra
        g2 = de if G is F else [(float((np.array(G.p(s, z)[:2]) - F.A) @ F.t), z) for s, z in de]
        a, b = np.array(F.pts(fo)), np.array(F.pts(g2, D if G is F else -float(abs((G.A - F.A) @ F.n))))
        if (np.array(fo[1]) - fo[0])[0] * (np.array(g2[1]) - g2[0])[0] < 0:
            b = b[[1, 0, *range(len(b) - 1, 1, -1)]]          # contorno da outra face corrido ao contrário
        return tunel(m, a, b, mat)
    tunel(m, G.pts(de, d0), G.pts(de, d1), mat)
    fo2 = fo if G is F else [(float((np.array(F.p(s, z)[:2]) - G.A) @ G.t), z) for s, z in fo]
    if G is not F:
        fo2 = [(s, z) for s, z in fo2]
    parede_furada(m, G, de, [fo2], mat_fundo, d1, -1 if sg > 0 else 1)
    tunel(m, F.pts(fo), G.pts(fo2, d1), mat)


def solto(m, secoes, mat, k=16):
    """Sólido por secções elípticas empilhadas: (cx, cy, z, rx, ry, rumo) — corpo e manto da estátua."""
    an = []
    for (cx, cy, z, rx, ry, rumo) in secoes:
        c, s = math.cos(rumo), math.sin(rumo)
        an.append([(cx + rx * math.cos(a) * c - ry * math.sin(a) * s, cy + rx * math.cos(a) * s + ry * math.sin(a) * c, z)
                   for a in np.linspace(0, 2 * math.pi, k, endpoint=False)])
    for A, B in zip(an[:-1], an[1:]):
        for i in range(k):
            j = (i + 1) % k
            m.face([A[i], A[j], B[j], B[i]], mat)
    m.face(an[-1], mat)
    m.face(an[0][::-1], mat)
