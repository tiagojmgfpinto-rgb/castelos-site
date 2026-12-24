"""As 169 canhoneiras (G05, G06): cortes no parapeito de terra, de garganta estreita por dentro e a alargar para fora, com
merlões de terra dos dois lados e, onde o drone a mostra, plataforma lajeada atrás.

Posição, rumo, soleira, fundura e largura são de dados/canhoneiras.json (nuvem e ortofoto). O corte faz-se na cota do
próprio terreno (`limite`), com os nós da malha nas arestas; onde chega à escarpa, a capa baixa só um pouco (`entalhe`)."""
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import shapely

from . import base as b
from .base import K, CNH

DADOS = json.loads((Path(__file__).resolve().parents[1] / "dados" / "canhoneiras.json").read_text())
K_LADO = 3.0       # talude dos lados do corte (72°: nas fotografias são quase a pique, com sombra dura)
# plataformas que se veem no drone e na ortofoto
LAJEADAS = ("Baluarte de Santa Bárbara", "Baluarte de São Jerónimo", "Baluarte do Faro", "Revelim da Gaviarra", "Revelim da Coroada")


class Peca:
    def __init__(self, c):
        self.id, self.obra = c["id"], c["obra"]
        self.o = np.array([c["x"], c["y"]], float)
        az = math.radians(c["az"])
        self.d = np.array([math.sin(az), math.cos(az)])
        self.w = np.array([-self.d[1], self.d[0]])
        # (x, y) é o centro do rasgo. A garganta fica onde o parapeito se levanta para dentro (degrau de 0,6 a 1,2 m na nuvem,
        # mediana 2,4 m atrás do centro); daí o corte abre em leque até à aresta de fora, como nas ortofotos.
        us = np.arange(-4.0, -0.6, 0.25)
        lados = np.max([K.cota(*(self.o + np.outer(us, self.d) + self.w * sg * 2.4).T) for sg in (-1, 1)], axis=0)
        k = int(np.argmax(lados[3:] - lados[:-3]))
        self.garg = float(np.clip(us[k] + 0.4, -3.2, -1.2)) if lados[k + 3] - lados[k] > 0.35 else -2.4
        zc = float(K.cota(*self.o) if c["soleira"] is None else c["soleira"])
        self.o = self.o + self.d * self.garg
        self.zf = zc - 0.10 * self.garg
        self.alt = float(np.clip(c["fundura"] or 0.95, 0.88, 1.15))
        self.h0 = float(np.clip((c["largura"] or 2.0) * 0.2, 0.38, 0.55))     # meia largura da garganta
        self.um, self.alvo = 5.2, None

    def p(self, u, w):
        return self.o + self.d * u + self.w * w

    def h(self, u):
        return self.h0 + 0.30 * np.maximum(u, 0)

    def alcance(self, esc):
        """O corte acaba na aresta da escarpa que encontra pela frente (até 11 m)."""
        eixo = shapely.LineString([self.p(0.8, 0), self.p(11, 0)])
        for e in esc:
            ln = shapely.LineString(e["linha"])
            if not ln.intersects(eixo):
                continue
            for g in shapely.get_parts(ln.intersection(eixo)):
                u = float((np.array(g.coords[0]) - self.o) @ self.d) - 0.6
                if u < self.um or self.alvo is None:
                    q = np.array(e["linha"], float)
                    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
                    t = float(np.interp(ln.project(g), s, e["topo"]))
                    if t > self.zf - 0.4:         # um pano mais baixo não limita o corte
                        self.um, self.alvo = max(u, 1.6), max(t - 0.45, self.zf)

    def fundo(self, u):
        f = self.zf - 0.10 * np.maximum(u, 0)
        return f

    def uw(self, x, y):
        rx, ry = np.asarray(x) - self.o[0], np.asarray(y) - self.o[1]
        return rx * self.d[0] + ry * self.d[1], np.abs(rx * self.w[0] + ry * self.w[1])

    def limite(self, x, y):
        """Cota máxima do chão por causa do corte: fundo, lados a 72° e, para lá das pontas, uma rampa (nunca um salto)."""
        u, w = self.uw(x, y)
        return self.fundo(u) + K_LADO * np.maximum(w - self.h(u), 0) + 3.0 * np.maximum(np.maximum(-0.5 - u, u - self.um - 1.6), 0)

    def alto(self, u):
        """Alto liso do merlão ao longo do eixo: da crista de dentro, a descer direito até à aresta da escarpa (V01, V07)."""
        fora = self.zf + self.alt - 0.35 * self.um if self.alvo is None else self.alvo + 0.45
        fora = np.clip(fora, self.zf + 0.25, self.zf + self.alt)
        return self.zf + self.alt + (fora - self.zf - self.alt) * np.clip(u / self.um, 0, 1) - 3.5 * np.maximum(0.1 - u, 0)

    def larg_talude(self, u):
        return np.maximum(self.alto(np.maximum(u, 0.1)) - self.fundo(u), 0.2) / K_LADO

    def terra(self, x, y, z):
        """Merlões de terra lisos dos dois lados, a desaparecer aos poucos no terreno medido."""
        u, w = self.uw(x, y)
        m = np.maximum(self.alto(u), self.zf - 0.10)
        r = lambda v, a, c: np.clip((v - a) / (c - a), 0, 1)  # noqa: E731
        p = r(u, -1.3, -0.8) * r(u, self.um + 0.3, self.um - 0.5) * r(w - self.h(u), 4.2, 2.6) * np.where(m > z, r(m - z, 3.2, 2.2), r(z - m, 2.0, 1.2))
        return z + p * (m - z)

    def aneis(self):
        """Fundo, lados e ombro do corte, em planta: as arestas entram na malha do chão."""
        us = np.array([-0.5, 0.1, self.um * 0.5, self.um + 0.5])
        h = self.h(us)
        t = self.larg_talude(us)
        f = lambda d: shapely.Polygon([self.p(u, -x) for u, x in zip(us, d)] + [self.p(u, x) for u, x in zip(us[::-1], d[::-1])])  # noqa: E731
        dentro = shapely.Polygon([self.p(-0.32, -3.0), self.p(0.12, -3.0), self.p(0.12, 3.0), self.p(-0.32, 3.0)])
        return f(h), f(h + t).union(dentro), f(h + t + 0.45)

    def plataforma(self):
        return shapely.Polygon([self.p(-3.8, -1.7), self.p(-0.42, -1.45), self.p(-0.42, 1.45), self.p(-3.8, 1.7)])


PECAS = [Peca(c) for c in DADOS]
LINHAS = []          # arestas dos cortes em planta, para as faixas de terra (terreno.coser_faixas)


def _perto(x, y, p, r=14):
    return np.nonzero((np.abs(x - p.o[0]) < r) & (np.abs(y - p.o[1]) < r))[0]


def limite(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = np.full(x.shape, np.inf)
    for p in PECAS:
        k = _perto(x, y, p)
        if len(k):
            z[k] = np.minimum(z[k], p.limite(x[k], y[k]))
    return z


def vertices(lin):
    """Distâncias ao longo do pano onde os cortes o atravessam."""
    ln, out = shapely.LineString(lin), []
    for p in PECAS:
        g = ln.intersection(shapely.LineString([p.p(0.8, 0), p.p(p.um + 1.4, 0)]))
        if g.is_empty:
            continue
        s0 = float(ln.project(shapely.get_parts(g)[0]))
        h = float(p.h(p.um))
        out += [s0 + f * k for f in (-1, 1) for k in (h, h + 0.45)]
    return out


def entalhe(lin, topo, zmin, dmax=0.75):
    return np.minimum(topo, np.maximum(np.maximum(limite(lin[:, 0], lin[:, 1]), topo - dmax), zmin))


def preparar():
    from . import escarpas
    for p in PECAS:
        p.alcance(escarpas.ESC)
    plats = []
    for p in PECAS:
        pl = p.plataforma()
        if p.obra in LAJEADAS:
            plats.append(pl)
    # as arestas do corte são fronteiras de três classes que só existem para a malha (terreno.py veste-as como solo)
    an = [p.aneis() for p in PECAS]
    for k in (2, 1, 0):
        b.CHAO.append((f"canhoneira{k}", shapely.union_all([a[k] for a in an])))
    LINHAS[:] = [shapely.set_precision(p, 0.01).exterior for a in an for p in a]
    if plats:
        b.CHAO.append(("plataforma", shapely.union_all(plats)))

    def corte(x, y, z):
        z = z.copy()
        for p in PECAS:
            k = _perto(x, y, p)
            if not len(k):
                continue
            xx, yy = x[k], y[k]
            zz = p.terra(xx, yy, z[k])
            lm = p.limite(xx, yy)
            c = np.maximum(0.22 - np.abs(zz - lm), 0)
            zz = np.minimum(zz, lm) - np.where(lm - p.zf > 0.3, c * c / 0.88, 0)      # ombro boleado
            u, w = p.uw(xx, yy)
            fora = np.maximum(np.maximum(np.maximum(-3.95 - u, u + 0.45), w - 1.95), 0)       # plataforma nivelada, 5 cm abaixo da soleira
            zz = np.clip(zz, p.zf - 0.35 - 2.5 * fora, p.zf - 0.05 + 2.5 * fora)
            z[k] = zz
        return z
    b.EDICOES.append(corte)


def _ate(p, w_, us, arv, F):
    """Até onde pode ir o muro do rasgo sem sair da face da escarpa (nem furar a de um pano vizinho)."""
    q = np.array([p.p(u, w) for u, w in zip(us, w_)])
    dd, k = arv.query(q)
    d = np.einsum("ij,ij->i", q - F["xy"][k], F["nr"][k]) - F["a"][k]
    mau = (dd < 6) & (d > -0.32) & (F["topo"][k] > p.zf - 2.0)
    return float(us[max(int(mau.argmax()) - 1, 1)]) if mau.any() else float(us[-1])


def muros(m, p, arv, F, terreno):
    """Os dois muros direitos de alvenaria do rasgo (V07 perto 2, V02 perto 3): da garganta à aresta, a abrir para fora,
    com o alto à face do merlão de terra."""
    e = 0.32
    us = np.linspace(-0.5, p.um + 0.9, 60)
    P = lambda i, w, z: (*p.p(u[i], w), z)  # noqa: E731
    for sg in (-1, 1):
        fim = min(_ate(p, sg * (p.h(us) + x), us, arv, F) for x in (0.0, e))
        u = np.array([-0.5, 0.1, *np.linspace(0.1, fim, 5)[1:]]) if fim > 0.6 else np.array([-0.5, max(fim, 0.1)])
        h = p.h(u)
        z0, z1 = p.fundo(u) - 0.45, np.maximum(p.alto(np.maximum(u, 0.1)), p.fundo(u) + 0.22) + 0.05
        # nunca acima da terra que seguram: o alto do muro acompanha o merlão por trás dele (na Gaviarra os merlões são de
        # alvenaria e ficam por inteiro, V10)
        tr = np.array([p.p(x, sg * (y + e + 0.30)) for x, y in zip(u, h)])
        if p.id not in ("C004", "C005", "C006"):
            z1 = np.maximum(np.minimum(z1, terreno.relevo(tr[:, 0], tr[:, 1]) + 0.10), p.fundo(u) + 0.22)
        s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(u), np.diff(h)))])

        def face(q, uv, n):
            m.fixas[len(m.f)] = tuple(n)
            m.face(q, CNH, uv=uv)
        w3 = np.array([*(p.w * sg), 0.0])
        for i in range(len(u) - 1):
            j = i + 1
            a, c = sg * h[i], sg * h[j]
            a2, c2 = sg * (h[i] + e), sg * (h[j] + e)
            face([P(i, a, z0[i]), P(j, c, z0[j]), P(j, c, z1[j]), P(i, a, z1[i])], [(s[i], z0[i]), (s[j], z0[j]), (s[j], z1[j]), (s[i], z1[i])], -w3)
            face([P(i, a, z1[i]), P(j, c, z1[j]), P(j, c2, z1[j]), P(i, a2, z1[i])], [(s[i], 0), (s[j], 0), (s[j], e), (s[i], e)], (0, 0, 1))
            face([P(i, a2, z1[i]), P(j, c2, z1[j]), P(j, c2, z0[j]), P(i, a2, z0[i])], [(s[i], z1[i]), (s[j], z1[j]), (s[j], z0[j]), (s[i], z0[i])], w3)
        for i, d in ((0, -1), (len(u) - 1, 1)):
            a, a2 = sg * h[i], sg * (h[i] + e)
            face([P(i, a, z0[i]), P(i, a2, z0[i]), P(i, a2, z1[i]), P(i, a, z1[i])], [(0, z0[i]), (e, z0[i]), (e, z1[i]), (0, z1[i])], (*(p.d * d), 0))


def construir():
    from scipy.spatial import cKDTree

    from . import terreno
    from .escarpas import FAIXAS
    fx = [d for d in FAIXAS if not d.get("muro")]
    F = {k: np.concatenate([d[k] for d in fx]) for k in ("xy", "nr", "a", "topo")}
    arv = cKDTree(F["xy"])
    m = K.Malha()
    for p in PECAS:
        muros(m, p, arv, F, terreno)
    b.objeto(m, "Canhoneiras", "escarpas", "Muralhas", uv=3.0)
    K.MEDIDAS["canhoneiras"] = dict(Counter(p.obra for p in PECAS), total=len(PECAS))
    K.MEDIDAS["canhoneiras_pos"] = {p.id: [round(float(v), 2) for v in (*p.o, p.zf)] for p in PECAS}
    print("  canhoneiras:", len(PECAS), "sem escarpa à frente:", sum(p.alvo is None for p in PECAS))
