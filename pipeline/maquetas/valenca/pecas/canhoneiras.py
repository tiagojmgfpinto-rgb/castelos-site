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
from scipy.spatial import cKDTree

from . import base as b, campo
from .base import K, CNH

DADOS = json.loads((Path(__file__).resolve().parents[1] / "dados" / "canhoneiras.json").read_text())
K_LADO = 3.0       # talude dos lados do corte (72°: nas fotografias são quase a pique, com sombra dura)
# plataformas que se veem no drone e na ortofoto
LAJEADAS = ("Baluarte de Santa Bárbara", "Baluarte de São Jerónimo", "Baluarte do Faro", "Revelim da Gaviarra", "Revelim da Coroada")


class Peca:
    def __init__(self, c):
        self.id, self.obra = c["id"], c["obra"]
        self.pedra = c["id"] in ("C004", "C005", "C006")      # Gaviarra: merlões retangulares de alvenaria por cima do cordão (V10)
        self.kl = 9.0 if self.pedra else K_LADO
        self.reta = None                                       # alto dos dois muros: (cota em u = 0, declive), de `retas`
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
        self.um, self.alvo, self.ab = 5.2, None, 0.30                        # ab: quanto abre o leque, por metro e de cada lado
        # o terrapleno logo atrás da garganta (mediana da nuvem): a plataforma fica à face dele e o fundo do rasgo sobe até à soleira
        uu, ww = np.meshgrid(np.arange(-3.6, -0.9, 0.4), np.arange(-1.6, 1.7, 0.4))
        t = float(np.median(K.cota(*(self.o + uu.reshape(-1, 1) * self.d + ww.reshape(-1, 1) * self.w).T)))
        self.pz = float(np.clip(t + 0.05, self.zf - 1.1, self.zf - 0.05))

    def p(self, u, w):
        return self.o + self.d * u + self.w * w

    def h(self, u):
        # o muro é uma só reta em planta, da ponta de trás (u = -0,62) à aresta: a dobra na garganta lia-se como topo em curva
        return self.h0 + self.ab * np.maximum(np.asarray(u) + 0.62, 0) * self.um / (self.um + 0.62)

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
        return np.minimum(self.zf - 0.10 * np.maximum(u, 0), self.pz + 0.05 + 0.45 * np.maximum(np.asarray(u) + 0.5, 0))

    def uw(self, x, y):
        rx, ry = np.asarray(x) - self.o[0], np.asarray(y) - self.o[1]
        return rx * self.d[0] + ry * self.d[1], np.abs(rx * self.w[0] + ry * self.w[1])

    def limite(self, x, y):
        """Cota da capa da escarpa à volta do rasgo: o fundo, e a pique para os lados."""
        u, w = self.uw(x, y)
        return self.fundo(u) + self.kl * np.maximum(w - self.h(u), 0) + 3.0 * np.maximum(np.maximum(-0.5 - u, u - self.um - 1.6), 0)

    def alto(self, u):
        """Alto liso do merlão ao longo do eixo: da crista de dentro, a descer direito até à aresta da escarpa (V01, V07)."""
        fora = self.zf + self.alt - 0.35 * self.um if self.alvo is None else self.alvo + 0.45
        fora = np.clip(fora, self.zf + 0.25, self.zf + self.alt)
        return self.zf + self.alt + (fora - self.zf - self.alt) * np.clip(u / self.um, 0, 1) - 3.5 * np.maximum(0.1 - u, 0)

    def cimo(self, u, i):
        """Cota do alto do muro i (0 ou 1): uma só linha, da garganta à aresta."""
        z0, m = self.reta[i]
        return z0 + m * np.asarray(u, float)

    def aneis(self):
        """Fundo do rasgo e grossura dos muros, em planta: as arestas entram na malha do chão, escondidas nos muros."""
        us = np.array([-0.5, 0.0, self.um * 0.5, self.um + 0.7])
        h = self.h(us)
        f = lambda d, us: shapely.Polygon([self.p(u, -x) for u, x in zip(us, d)] + [self.p(u, x) for u, x in zip(us[::-1], d[::-1])])  # noqa: E731
        return f(h + 0.06, us), f(h + 0.26, np.array([-0.42, *us[1:]]))

    def plataforma(self):
        return shapely.Polygon([self.p(-3.8, -1.7), self.p(-0.42, -1.45), self.p(-0.42, 1.45), self.p(-3.8, 1.7)])


PECAS = [Peca(c) for c in DADOS]
def _perto(x, y, p, r=14):
    return np.nonzero((np.abs(x - p.o[0]) < r) & (np.abs(y - p.o[1]) < r))[0]


def _so_perto(f):
    """Corre f só nos pontos a menos de 14 m de uma canhoneira (nas grelhas são 5 %)."""
    def g(x, y, *z):
        k = np.nonzero(cKDTree([p.o for p in PECAS]).query(np.column_stack([x, y]), distance_upper_bound=14)[0] < 14)[0]
        r = f(x[k], y[k], *(v[k] for v in z))
        if z:
            out = z[0].copy()
            out[k] = r
            return out
        out = []
        for v in r if isinstance(r, tuple) else (r,):
            q = np.zeros(len(x), v.dtype)
            q[k] = v
            out.append(q)
        return tuple(out) if isinstance(r, tuple) else out[0]
    return g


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
        out += [s0 + f * k for f in (-1, 1) for k in (h, h + (0.14 if p.pedra else 0.45))]
    return out


def entalhe(lin, topo, zmin, dmax=0.75):
    return np.minimum(topo, np.maximum(np.maximum(limite(lin[:, 0], lin[:, 1]), topo - dmax), zmin))


def preparar():
    print('  terrapleno atrás das gargantas, abaixo da soleira:', sorted((round(p.zf - p.pz, 2), p.id) for p in PECAS)[-30:])
    from . import escarpas
    for p in PECAS:
        p.alcance(escarpas.ESC)
    # canhoneiras vizinhas a menos de 5 m não abrem uma na outra: fica sempre um merlão de 0,7 m entre os dois muros
    for p in PECAS:
        for v in PECAS:
            if v is not p and p.d @ v.d > 0.8 and np.hypot(*(v.o - p.o)) < 7:
                r = v.p(v.um, 0) - p.o
                D = min(abs(float(r @ p.w)), float(np.hypot(*(v.p(v.um, 0) - p.p(p.um, 0)))))
                p.ab = min(p.ab, max(0.05, (D / 2 - 0.67 - p.h0) / p.um))
    print("  canhoneiras de leque estreitado:", [(p.id, round(p.ab, 2)) for p in PECAS if p.ab < 0.295])
    plats = []
    for p in PECAS:
        pl = p.plataforma()
        if p.obra in LAJEADAS:
            plats.append(pl)
    # as arestas do rasgo são fronteiras de duas classes que só existem para a malha (terreno.py veste-as como solo)
    an = [p.aneis() for p in PECAS]
    for k in (1, 0):
        b.CHAO.append((f"canhoneira{k}", shapely.union_all([a[k] for a in an])))
    if plats:
        b.CHAO.append(("plataforma", shapely.union_all(plats)))
        for p in PECAS:
            if p.obra in LAJEADAS:
                r = shapely.Polygon([p.p(-3.85, -1.75), p.p(-0.41, -1.75), p.p(-0.41, 1.75), p.p(-3.85, 1.75)])
                for t in (0.0, 0.8, 1.7):
                    b.PONTOS += [tuple(q) for q in shapely.get_coordinates(r.buffer(t).segmentize(0.8))]


@_so_perto
def no_rasgo(x, y):
    """Células do MDT dentro ou à beira de um rasgo: não contam para o alto dos merlões."""
    m = np.zeros(len(x), bool)
    for p in PECAS:
        k = _perto(x, y, p)
        u, w = p.uw(x[k], y[k])
        m[k] |= (u > -0.6) & (u < p.um + 0.9) & (w < p.h(u) + 0.8)
    return m


@_so_perto
def plataformas(x, y):
    """(cota, máscara): o chão nivelado atrás de cada garganta, 5 cm abaixo da soleira."""
    z, m = np.zeros(len(x)), np.zeros(len(x), bool)
    for p in PECAS:
        k = _perto(x, y, p)
        u, w = p.uw(x[k], y[k])
        s = (u > -4.3) & (u < -0.35) & (w < 2.15) if p.obra in LAJEADAS else (u > -1.8) & (u < -0.35) & (w < p.h0 + 0.45)
        z[k[s]], m[k[s]] = p.pz, True
    return z, m


@_so_perto
def subir(x, y, z):
    """Merlões dos dois lados do rasgo à cota da crista, a desaparecer aos poucos no terreno medido."""
    r = lambda v, a, c: np.clip((v - a) / (c - a), 0, 1)  # noqa: E731
    z = z.copy()
    for p in PECAS:
        k = _perto(x, y, p)
        u, w = p.uw(x[k], y[k])
        alto = p.alto(np.maximum(u, 0.1))
        q = r(u, -0.9, 0.5) * r(u, p.um + 0.5, p.um - 0.1) * r(w - p.h(u), 3.6, 1.9)
        z[k] += q * np.clip(alto - z[k], 0, 1.6)
    return z


@_so_perto
def rasgar(x, y, z):
    """O fundo do rasgo, entre os muros."""
    z = z.copy()
    for p in PECAS:
        k = _perto(x, y, p)
        if not len(k):
            continue
        u, w = p.uw(x[k], y[k])
        s = (u > -0.60) & (u < p.um + 1.2) & (w < p.h(u) + 0.16)
        fd = p.fundo(u) + 0.6 * np.maximum(u - p.um - 0.6, 0)
        z[k[s]] = np.minimum(z[k[s]], fd[s])
        if p.reta is not None:
            # a terra do merlão nunca passa do alto do muro que a segura; daí sobe em talude suave
            lado_ = (x[k] - p.o[0]) * p.w[0] + (y[k] - p.o[1]) * p.w[1]
            for i, sg in enumerate((-1, 1)):
                s = (lado_ * sg > 0) & (u > -0.3) & (u < p.fim[i] + 0.1) & (w >= p.h(u) + 0.16) & (w < p.h(u) + 2.6)
                z[k[s]] = np.minimum(z[k[s]], p.cimo(u[s], i) - 0.05 + 0.5 * np.maximum(w[s] - p.h(u[s]) - 0.34, 0))
        # onde o muro acaba antes da aresta (encontra outro pano ou outro rasgo), a terra desce para o corte em talude
        lado = (x[k] - p.o[0]) * p.w[0] + (y[k] - p.o[1]) * p.w[1]
        fim = np.where(lado < 0, *p.fim)
        s = (u > 0) & (u < p.um + 1.2) & (w >= p.h(u) + 0.16) & (w < p.h(u) + 3) & (fim < p.um - 0.3)
        z[k[s]] = np.minimum(z[k[s]], fd[s] + 0.93 * np.hypot(w[s] - p.h(u[s]), np.maximum(fim[s] - u[s], 0) * 1.3))
        if p.obra not in LAJEADAS:
            # atrás da garganta a terra sobe em talude para os lados e para o terrapleno: sem degrau na boca do corte
            d = np.hypot(np.maximum(-0.6 - u, 0), 1.6 * np.maximum(w - p.h0 - 0.16, 0))
            s = (u <= -0.6) & (u > -3.4) & (d < 2.6)
            z[k[s]] = np.minimum(z[k[s]], p.pz + 0.06 + 0.70 * d[s])
        else:
            # à volta da plataforma a terra sobe ou desce em talude (43°), sem degrau e sem passar para lá de uma muralha
            d = np.hypot(np.maximum(np.maximum(-3.85 - u, u + 0.41), 0), np.maximum(w - 1.75, 0))
            s = np.nonzero((d < 4) & ((w > p.h(u) + 0.10) | (u < -0.41)))[0]
            f = np.clip(z[k[s]], p.pz - 0.93 * d[s], p.pz + 0.93 * d[s])
            muda = np.abs(f - z[k[s]]) > 1e-4
            s, f = s[muda], f[muda]
            if len(s):
                q = p.o + np.outer(np.clip(u[s], -3.85, -0.41), p.d) + np.outer(np.clip(lado[s], -1.75, 1.75), p.w)
                ln = shapely.linestrings(np.stack([np.column_stack([x[k[s]], y[k[s]]]), q], 1))
                bom = np.ones(len(s), bool)
                bom[np.unique(campo.C["segs"].query(ln, predicate="intersects")[0])] = False
                z[k[s[bom]]] = f[bom]
    return z


def retas():
    """O alto de cada muro: uma linha direita, da aresta da escarpa à garganta, ajustada à terra lisa do merlão (depois do campo e
    antes da malha). A terra que passa dela apara-se em `rasgar`; à garganta, onde a terra desce em talude, o topo do muro fica à
    vista, como os blocos escuros da fotografia do revelim da Coroada."""
    inc, alt = [], []
    for p in PECAS:
        p.reta = []
        for i, sg in enumerate((-1, 1)):
            fim = max(p.fim[i], 0.3)
            us = np.linspace(min(0.1, fim), fim, 24)
            z = campo.cota(*np.array([p.p(u, sg * (p.h(u) + 0.42)) for u in us]).T)
            topo = np.inf if p.alvo is None else p.alvo + 0.45
            if p.pedra:                       # à cota da capa, de nível
                p.reta.append((topo + 0.02, 0.0))
                continue
            zo = float(np.clip(z[-3:].mean() + 0.06, p.fundo(fim) + 0.40, max(topo + 0.12, p.fundo(fim) + 0.45) if fim > p.um - 0.3 else np.inf))
            m = us < fim - 0.7
            k = float(np.clip(np.quantile((z[m] - zo) / (us[m] - fim), 0.25) if m.sum() > 3 else 0.0, -0.22, 0.06))
            # na garganta fica entre 0,55 e 0,90 m acima da soleira: mais alto, o topo do muro ficava em lâmina acima da terra
            zi = float(np.clip(zo - k * fim, p.fundo(0.1) + 0.55, p.fundo(0.1) + 0.90))
            p.reta.append((zi, (zo - zi) / fim))
            inc.append((zo - zi) / fim), alt.append(zi - float(p.fundo(0.1)))
    print("  muros das canhoneiras: declive do alto p5/p50/p95", np.percentile(inc, [5, 50, 95]).round(2), "altura na garganta", np.percentile(alt, [0, 50, 100]).round(2))


def _ate(p, w_, us, arv, F):
    """Até onde pode ir o muro do rasgo sem sair da face da escarpa (nem furar a de um pano vizinho)."""
    q = np.array([p.p(u, w) for u, w in zip(us, w_)])
    dd, k = arv.query(q)
    d = np.einsum("ij,ij->i", q - F["xy"][k], F["nr"][k]) - F["a"][k]
    mau = (dd < 6) & (d > -0.32) & (F["topo"][k] > p.zf - 2.0)
    # à garganta o pano mais perto pode ser o que fica por trás da plataforma (C003, C060): só conta depois de sair da frente dele
    mau &= np.cumsum(~mau) > 0
    return float(us[max(int(mau.argmax()) - 1, 1)]) if mau.any() else float(us[-1])


def fins():
    """Até onde vai o muro de cada lado do rasgo (antes do terreno, que precisa de o saber)."""
    from .escarpas import FAIXAS
    fx = [d for d in FAIXAS if not d.get("muro")]
    F = {k: np.concatenate([d[k] for d in fx]) for k in ("xy", "nr", "a", "topo")}
    arv = cKDTree(F["xy"])
    for p in PECAS:
        us = np.linspace(-0.5, p.um + 0.9, 60)
        p.fim = [min(_ate(p, sg * (p.h(us) + x), us, arv, F) for x in (0.0, 0.32)) for sg in (-1, 1)]
    # dois rasgos que se encontram à frente abrem um no outro: cada muro acaba onde entra no corte do vizinho
    for p in PECAS:
        us = np.linspace(0.0, p.um + 0.9, 60)
        for i, sg in enumerate((-1, 1)):
            q = np.array([p.p(u, sg * (p.h(u) + 0.16)) for u in us])
            for v in PECAS:
                if v is p or np.hypot(*(v.o - p.o)) > 14:
                    continue
                u, w = v.uw(q[:, 0], q[:, 1])
                den = (u > 0) & (u < v.um + 0.9) & (w < v.h(u) - 0.05)
                if den.any():
                    p.fim[i] = min(p.fim[i], max(float(us[int(den.argmax())]), 0.3))


def muros(m, p, arv, F, terreno):
    """Os dois muros direitos de alvenaria do rasgo (V07 perto 2, V02 perto 3): da garganta à aresta, a abrir para fora,
    com o alto à face do merlão de terra."""
    e = 0.32
    us = np.linspace(-0.5, p.um + 0.9, 60)
    P = lambda i, w, z: (*p.p(u[i], w), z)  # noqa: E731
    for sg in (-1, 1):
        fim = p.fim[int(sg > 0)]
        u = np.array([-0.62, 0.1, *np.linspace(0.1, fim, 9)[1:]]) if fim > 0.6 else np.array([-0.62, max(fim, 0.1)])
        h = p.h(u)
        z0, z1 = p.fundo(u) - 0.45, p.cimo(u, int(sg > 0))
        s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(u), np.diff(h)))])

        ou, ov = np.random.default_rng(int(p.id[1:]) * 2 + (sg > 0)).uniform(0, 9, 2)         # cada muro no seu sítio da imagem

        def face(q, uv, n):
            m.fixas[len(m.f)] = tuple(n)
            uv = [(a_ + ou, c_ + ov) for a_, c_ in uv]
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
