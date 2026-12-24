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
from .base import K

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
        self.alt = float(np.clip(c["fundura"] or 0.95, 0.7, 1.3))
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
        u, w = self.uw(x, y)
        z = self.fundo(u) + K_LADO * np.maximum(w - self.h(u), 0)
        return np.where((u > -0.5) & (u < self.um + 1.6) & (z < self.zf + self.alt + 0.7), z, np.inf)

    def merlao(self, x, y):
        """Cota dos merlões ao lado do corte: a crista medida por dentro, a descer com pouca pendente até à escarpa."""
        u, w = self.uw(x, y)
        f = np.maximum(np.maximum(self.h(u) + self.alt / K_LADO - w, w - self.h(u) - 2.4), np.maximum(3.5 * (0.1 - u), 0.35 * (u - 0.6)))
        return self.zf + self.alt - 0.75 * np.maximum(f, 0)

    def plataforma(self):
        return shapely.Polygon([self.p(-3.9, -1.9), self.p(-0.5, -1.5), self.p(-0.5, 1.5), self.p(-3.9, 1.9)])


PECAS = [Peca(c) for c in DADOS]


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


def entalhe(lin, topo, zmin):
    return np.minimum(topo, np.maximum(np.maximum(limite(lin[:, 0], lin[:, 1]), topo - 0.75), zmin))


def preparar():
    from . import escarpas
    for p in PECAS:
        p.alcance(escarpas.ESC)
    plats = []
    for p in PECAS:
        pl = p.plataforma()
        if p.obra in LAJEADAS:
            plats.append(pl)
        for u in np.arange(-0.4, p.um + 0.3, 0.6):
            h, al = float(p.h(u)), max(p.zf + p.alt - float(p.fundo(u)), 0.3)
            for w in (h * 0.98, h + al / K_LADO, h + al / K_LADO + 1.0):
                b.PONTOS += [tuple(p.p(u, w)), tuple(p.p(u, -w))]
        b.PONTOS += [tuple(p.p(-0.55, w)) for w in (-1.4, 0, 1.4)]
        b.PONTOS += [tuple(p.p(u, sg * w)) for u in (-0.32, 0.12) for w in (p.h0 + 0.35, 1.5, 2.3, 3.1) for sg in (-1, 1)]     # face de dentro
    if plats:
        b.CHAO.append(("lajeado", shapely.union_all(plats)))

    def corte(x, y, z):
        z = z.copy()
        for p in PECAS:
            k = _perto(x, y, p)
            if not len(k):
                continue
            xx, yy, zz = x[k], y[k], z[k]
            u, w = p.uw(xx, yy)
            m = p.merlao(xx, yy)
            zz = np.where((u > -0.3) & (u < p.um - 0.6) & (w < p.h(u) + 4.0) & (m > zz) & (m - zz < 1.2), m, zz)
            # o alto do merlão é liso: tira os altos de menos de 0,5 m que a nuvem traz do mato
            zz = np.where((u > 0.1) & (u < p.um - 1.0) & (w < p.h(u) + 2.4) & (zz > m) & (zz - m < 0.35), m, zz)
            lm = p.limite(xx, yy)
            zz = np.minimum(zz, lm)
            dentro = (u >= -3.95) & (u <= -0.45) & (w <= 1.95)       # plataforma nivelada, 5 cm abaixo da soleira
            zz = np.where(dentro, np.clip(zz, p.zf - 0.35, p.zf - 0.05), zz)
            z[k] = zz
        return z
    b.EDICOES.append(corte)


def construir():
    K.MEDIDAS["canhoneiras"] = dict(Counter(p.obra for p in PECAS), total=len(PECAS))
    K.MEDIDAS["canhoneiras_pos"] = {p.id: [round(float(v), 2) for v in (*p.o, p.zf)] for p in PECAS}
    print("  canhoneiras:", len(PECAS), "sem escarpa à frente:", sum(p.alvo is None for p in PECAS))
