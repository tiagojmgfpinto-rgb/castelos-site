"""Peniche: fachadas com vãos abertos a sério (recorte, aduelas do recorte, vidro recuado e caixilho), coberturas planas com
platibanda e chaminés com capelo — as peças comuns aos pavilhões, à ala, ao bloco da capela e ao parlatório."""
import math

import numpy as np
import shapely

from kit.arquitetura import Quadro

from .base import Malha, comprimentos, desvio


class Face(Quadro):
    """Fachada de `a` (à esquerda de quem olha de fora) para `b` (à direita): s cresce para a direita, d para fora."""

    def __init__(self, m, a, b):
        a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
        self.m, self.o = m, a
        self.comp = float(np.linalg.norm(b - a))
        self.t = (b - a) / self.comp
        self.n = np.array([self.t[1], -self.t[0]])
        self.quebras = []


class FaceCurva(Face):
    """O mesmo ao longo de uma linha quebrada (a ala curva e o parlatório): a normal é a do vértice, interpolada."""

    def __init__(self, m, linha):
        self.m, self.linha = m, np.array(linha, float)
        self.ac = comprimentos(self.linha)
        self.comp = float(self.ac[-1])
        self.quebras = list(self.ac[1:-1])
        self.fora = desvio(self.linha, 1.0) - self.linha
        t = self.linha[1] - self.linha[0]
        if np.dot(self.fora[0], [t[1], -t[0]]) < 0:
            self.fora = -self.fora

    def p(self, s, z, d):
        i = int(np.clip(np.searchsorted(self.ac, s, side="right") - 1, 0, len(self.linha) - 2))
        f = (s - self.ac[i]) / (self.ac[i + 1] - self.ac[i])
        q = self.linha[i] * (1 - f) + self.linha[i + 1] * f + (self.fora[i] * (1 - f) + self.fora[i + 1] * f) * d
        return (q[0], q[1], z)

    def s_de_x(self, x, desde=0):
        """Posição ao longo da linha do primeiro ponto com a abcissa x, a partir do vértice `desde`."""
        for i in range(desde, len(self.linha) - 1):
            x0, x1 = self.linha[i][0], self.linha[i + 1][0]
            if min(x0, x1) - 1e-9 <= x <= max(x0, x1) + 1e-9 and abs(x1 - x0) > 1e-6:
                return self.ac[i] + (x - x0) / (x1 - x0) * (self.ac[i + 1] - self.ac[i])
        raise ValueError(x)


def janela(s, z0, z1, w=0.9, tipo="grade", **k):
    """Vão retangular: s é o eixo. Tipos: grade, vidro, fresta, porta, portao, persiana, aberto, escuro."""
    return dict(s=s, z0=z0, z1=z1, w=w, tipo=tipo, **k)


def fachada(m, md, Q, z0, z1, vaos=(), mat="cal", prof=0.22, s0=0.0, s1=None, d=None, borda=None):
    """Pano de parede com os vãos recortados. d(z): recuo do pano (talude); borda(z): (s inicial, s final) a cada altura.
    `m` recebe os panos (já virados para fora) e `md` as peças fechadas (caixilhos, folhas)."""
    s1 = Q.comp if s1 is None else s1
    d = d or (lambda z: 0.0)
    borda = borda or (lambda z: (s0, s1))
    niveis = sorted({round(z, 4) for z in [z0, z1] + [v[c] for v in vaos for c in ("z0", "z1")]})
    niveis = [z for z in niveis if z0 - 1e-6 <= z <= z1 + 1e-6]

    def quad(sa, sb, za, zb, A=None, B=None):
        a0 = sa if sa is not None else borda(za)[0]
        a1 = sa if sa is not None else borda(zb)[0]
        b0 = sb if sb is not None else borda(za)[1]
        b1 = sb if sb is not None else borda(zb)[1]
        m.face([Q.p(a0, za, d(za)), Q.p(b0, za, d(za)), Q.p(b1, zb, d(zb)), Q.p(a1, zb, d(zb))], mat)

    for za, zb in zip(niveis[:-1], niveis[1:]):
        zm = (za + zb) / 2
        furos = sorted((v["s"] - v["w"] / 2, v["s"] + v["w"] / 2) for v in vaos if v["z0"] < zm < v["z1"])
        lim = [None]
        for a, b in furos:
            lim += [a, b]
        lim.append(None)
        for a, b in zip(lim[::2], lim[1::2]):
            ini, fim = borda(zm)[0] if a is None else a, borda(zm)[1] if b is None else b
            meio = [q for q in Q.quebras if ini + 0.02 < q < fim - 0.02]
            pts = [a] + meio + [b]
            for p, q in zip(pts[:-1], pts[1:]):
                quad(p, q, za, zb)
    for v in vaos:
        _vao(m, md, Q, v, d, mat, prof)


def _vao(m, md, Q, v, d, mat, prof):
    a, b, z0, z1, tipo = v["s"] - v["w"] / 2, v["s"] + v["w"] / 2, v["z0"], v["z1"], v["tipo"]
    if v.get("arco"):
        return _vao_arco(m, md, Q, v, d, mat, prof)
    pf = v.get("prof", 0.9 if tipo in ("fresta", "escuro") else prof)
    la = v.get("lado", mat)
    da, db = d(z0), d(z1)
    di = min(da, db) - pf
    # as quatro faces do recorte
    m.face([Q.p(a, z0, da), Q.p(a, z1, db), Q.p(a, z1, di), Q.p(a, z0, di)], la)
    m.face([Q.p(b, z1, db), Q.p(b, z0, da), Q.p(b, z0, di), Q.p(b, z1, di)], la)
    m.face([Q.p(a, z1, db), Q.p(b, z1, db), Q.p(b, z1, di), Q.p(a, z1, di)], la)
    m.face([Q.p(b, z0, da), Q.p(a, z0, da), Q.p(a, z0, di), Q.p(b, z0, di)], la)
    if tipo != "aberto":
        fundo = {"grade": "vidro", "vidro": "vidro", "fresta": "sombra", "escuro": "sombra"}.get(tipo, "porta_cinza")
        fundo = v.get("folha", fundo)
        m.face([Q.p(a, z0, di), Q.p(b, z0, di), Q.p(b, z1, di), Q.p(a, z1, di)], fundo)
    w, h = b - a, z1 - z0
    if tipo in ("grade", "vidro"):
        cx = v.get("caixilho", "caixilho")
        e = 0.05
        for q in ((a, a + e, z0, z1), (b - e, b, z0, z1), (a + e, b - e, z0, z0 + e), (a + e, b - e, z1 - e, z1)):
            Q_bloco(md, Q, *q, di + 0.01, di + 0.07, cx)
        nv, nh = v.get("grelha", (max(1, round(w / 0.3) - 1), max(1, round(h / 0.32) - 1)) if tipo == "grade" else (1, 0))
        for i in range(nv):
            s = a + w * (i + 1) / (nv + 1)
            Q_bloco(md, Q, s - 0.017, s + 0.017, z0 + e, z1 - e, di + 0.02, di + 0.05, cx)
        for i in range(nh):
            z = z0 + h * (i + 1) / (nh + 1)
            Q_bloco(md, Q, a + e, b - e, z - 0.017, z + 0.017, di + 0.025, di + 0.055, cx)
    elif tipo in ("porta", "portao"):
        f = v.get("folha", "porta_cinza")
        n = 2 if w > 1.3 else 1
        for i in range(n):
            sa, sb = a + w * i / n, a + w * (i + 1) / n
            for k in range(3):   # almofadas
                zz0, zz1 = z0 + 0.12 + (h - 0.2) * k / 3, z0 + 0.02 + (h - 0.2) * (k + 1) / 3
                Q_bloco(md, Q, sa + 0.12, sb - 0.12, zz0, zz1, di, di + 0.035, f)
            if i:
                Q_bloco(md, Q, sa - 0.02, sa + 0.02, z0, z1, di, di + 0.04, f)
    elif tipo == "persiana":
        for i in range(3):
            s = a + w * (i + 0.5) / 3
            Q_bloco(md, Q, s - 0.1, s + 0.1, z0, z1, di, di + 0.05, "caixilho")
    mo = v.get("moldura")
    if mo:  # moldura de cantaria saliente à volta do vão
        lg, sal, mt = mo
        dm = max(da, db)
        for q in ((a - lg, a, z0, z1), (b, b + lg, z0, z1), (a - lg, b + lg, z1, z1 + lg), (a - lg, b + lg, z0 - lg * v.get("peitoril", 1), z0)):
            if q[3] - q[2] > 0.01:
                Q_bloco(md, Q, *q, min(da, db) - 0.1, dm + sal, mt)


def _vao_arco(m, md, Q, v, d, mat, prof):
    """Vão (ou nicho) de volta perfeita dentro do mesmo recorte retangular: os cantos de cima voltam a ser parede."""
    s0, r, z0, z1 = v["s"], v["w"] / 2, v["z0"], v["z1"]
    zn, pf, la = z1 - r, v.get("prof", prof), v.get("lado", mat)
    di = min(d(z0), d(z1)) - pf
    arco = [(s0 - r * math.cos(math.pi * k / 16), zn + r * math.sin(math.pi * k / 16)) for k in range(17)]
    P = lambda s, z: Q.p(s, z, d(z))
    for sg, meio in ((-1, arco[:9]), (1, arco[8:])):
        c = P(s0 + sg * r, z1)
        for (sa, za), (sb, zb) in zip(meio[:-1], meio[1:]):
            m.face([P(sa, za), P(sb, zb), c], mat)
    cont = [(s0 - r, z0)] + arco + [(s0 + r, z0)]
    for (sa, za), (sb, zb) in zip(cont, cont[1:] + cont[:1]):
        m.face([P(sa, za), Q.p(sa, za, di), Q.p(sb, zb, di), P(sb, zb)], la)
    if v["tipo"] != "aberto":
        m.face([Q.p(s, z, di) for s, z in cont][::-1], v.get("folha", {"nicho": mat}.get(v["tipo"], "sombra")))


def Q_bloco(md, Q, s0, s1, z0, z1, d0, d1, mat):
    """Paralelepípedo assente na fachada (acompanha as fachadas curvas)."""
    q = [Q.p(s0, 0, d1)[:2], Q.p(s1, 0, d1)[:2], Q.p(s1, 0, d0)[:2], Q.p(s0, 0, d0)[:2]]
    md.prisma(q, z0, z1, mat, fundo=True)


def anel_offset(poly, d):
    """Polígono desviado de d para fora, vértice a vértice (o mesmo número de pontos)."""
    P = np.array(poly, float)
    Q = desvio(P, d, True)
    if (shapely.Polygon(Q).area > shapely.Polygon(P).area) != (d > 0):
        Q = desvio(P, -d, True)
    return Q


def cobertura(m, poly, z, sal=0.25, esp=0.16, rim=0.24, fundo=0.2, borda="beiral", topo="terraco"):
    """Cobertura plana: laje com beiral fino saliente, platibanda baixa e o terraço cinzento recuado para dentro dela."""
    poly = np.array(poly, float)
    if not shapely.Polygon(poly).exterior.is_ccw:
        poly = poly[::-1]
    A, B = anel_offset(poly, sal), anel_offset(poly, sal - rim)
    n = len(A)
    zb, zt, zf = z - esp, z, z - fundo
    base = [(*p, zb) for p in A]
    cima = [(*p, zt) for p in A]
    di, fi = [(*p, zt) for p in B], [(*p, zf) for p in B]
    m.face(base[::-1], borda)
    for i in range(n):
        j = (i + 1) % n
        m.face([base[i], base[j], cima[j], cima[i]], borda)
        m.face([cima[i], cima[j], di[j], di[i]], borda)
        m.face([di[i], di[j], fi[j], fi[i]], borda)
    if zf < zb + 0.01:   # o terraço desce abaixo da laje: fecha-se por cima dela
        zf = zb + 0.02
    m.face([(*p, max(z - fundo, zb + 0.02)) for p in B], topo)


def edificio(m, md, poly, z0, topo, vaos=None, omitir=(), sal=0.25, mat="cal", planta_cobertura=None, **k):
    """Volume de paredes direitas com os vãos por aresta {i: [janela, ...]} (s a partir da esquerda de quem olha)."""
    P = [tuple(p) for p in poly]
    if shapely.Polygon(P).exterior.is_ccw is False:
        raise ValueError("a planta tem de ser anti-horária")
    for i in range(len(P)):
        if i in omitir:
            continue
        Q = Face(md, P[i], P[(i + 1) % len(P)])
        fachada(m, md, Q, z0, topo - 0.16, (vaos or {}).get(i, ()), mat)
    cobertura(m, planta_cobertura or P, topo, sal, **k)


def chamine(md, c, u, z0, z1, w=1.1, p=0.8):
    """Chaminé branca com capelo de fendas: fuste, laje, pilaretes e chapéu (c07, c43)."""
    md.caixa(c, u, w, p, z0, z1 - 0.72, "cal")
    md.caixa(c, u, w + 0.18, p + 0.18, z1 - 0.72, z1 - 0.62, "cal")
    md.caixa(c, u, w - 0.3, p - 0.3, z1 - 0.62, z1 - 0.12, "sombra")
    u = np.asarray(u, float) / np.linalg.norm(u)
    v = np.array([-u[1], u[0]])
    for a in np.linspace(-1, 1, 5):
        for b in (-1, 1):
            q = np.asarray(c) + u * a * (w / 2 - 0.05) + v * b * (p / 2 - 0.05)
            md.caixa(q, u, 0.09, 0.09, z1 - 0.62, z1 - 0.12, "cal")
    for b in (-1, 1):
        q = np.asarray(c) + u * b * (w / 2 - 0.05)
        md.caixa(q, u, 0.09, 0.09, z1 - 0.62, z1 - 0.12, "cal")
    md.caixa(c, u, w + 0.02, p + 0.02, z1 - 0.38, z1 - 0.33, "cal")
    md.caixa(c, u, w + 0.24, p + 0.24, z1 - 0.12, z1, "cal")
