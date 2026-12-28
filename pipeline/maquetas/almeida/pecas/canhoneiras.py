"""Canhoneiras dos seis baluartes (G02): cortes no parapeito de terra, com merlões largos de terra entre eles, e uma
plataforma lajeada por peça, atrás de um murete baixo de pedra (fotografia F43, fotogramas G-207 e G-057).

As posições estão em dados/canhoneiras.json. O corte faz-se na própria malha do terreno (nós densos e cota analítica
depois da triangulação) e, onde chega à escarpa, o coroamento de alvenaria abre-se à mesma cota (`entalhe`)."""
import json
from pathlib import Path

import numpy as np
import shapely

from . import base as b
from .base import K, CAP, TOS

DADOS = json.loads((Path(__file__).resolve().parents[1] / "dados" / "canhoneiras.json").read_text())
W = 2.2      # meia largura da faixa de parapeito refeita à volta das ranhuras forradas a pedra (m)
COMPR = 9.5  # até onde vai o corte para fora da boca (m)


def _abre(tipo, u):
    """Meia largura do fundo do corte à distância u da boca."""
    return (0.80 + 0.15 * u) if tipo == "terra" else (0.38 + 0.11 * u)


class Peca:
    def __init__(self, c):
        self.tipo = c["tipo"]
        self.o = np.array([c["x"], c["y"]])
        self.d = b.un(c["d"])
        self.w = np.array([-self.d[1], self.d[0]])
        self.zp, self.zt = c["plataforma"], c["parapeito"]
        self.k = 1.4 if self.tipo == "terra" else 9.0   # talude dos lados do corte (54° na terra)
        # fundo a 0,3 m da plataforma, com os merlões 1,2 a 1,4 m acima dele (F43, G-207)
        self.zf = max(float(np.clip(self.zp + 0.30, self.zt - 1.40, self.zt - 1.20)), self.zp + 0.08)
        self.alt = max(self.zt - self.zf, 0.5)
        self.baluarte = c["baluarte"]
        self._um = None

    def p(self, u, w):
        return self.o + self.d * u + self.w * w

    def ate(self):
        """Distância da boca ao bordo de dentro do maciço da escarpa: o corte acaba aí, sem degrau contra a faixa de relva."""
        if self._um is None:
            self._um, self._alvo = 7.2, self.zt - 0.35
            eixo = shapely.LineString([self.p(0.5, 0), self.p(14, 0)])
            for e in K.ESC:
                ln = np.asarray(e["linha"], float)
                q = shapely.get_parts(eixo.intersection(shapely.LineString(ln)))
                for g in q:
                    if g.geom_type != "Point":
                        continue
                    c = np.array(g.coords[0])
                    i = int(np.argmin([shapely.LineString(ln[k:k + 2]).distance(g) for k in range(len(ln) - 1)]))
                    t = b.un(ln[i + 1] - ln[i])
                    um = float((c - self.o) @ self.d) - 4.2 / max(abs(float(t @ self.w)), 0.5)
                    if um < self._um:
                        f = float(np.linalg.norm(c - ln[i]) / max(np.linalg.norm(ln[i + 1] - ln[i]), 1e-6))
                        self._um, self._alvo = um, float(e["topo"][i] * (1 - f) + e["topo"][i + 1] * f) - 0.12
            self._um = max(self._um, 3.0)
        return self._um

    def fundo(self, u):
        """Fundo do corte. Nos de terra desce até meio do parapeito e volta a subir quase até ao alto da escarpa: em
        G-207 a aresta de fora corre lisa, sem ameias, e os cortes leem-se como bolsas no parapeito relvado."""
        u = np.asarray(u, float)
        if self.tipo == "terra":
            return self.zf + 0.06 * np.clip(u, 0, 4.2) + np.clip((u - self.ate() + 2.2) / 2.2, 0, 1.3) * max(self._alvo - self.zf - 0.25, 0)
        return self.zf + 0.02 * np.clip(u, 0, 3) + np.clip((u - 2.5) / 2.5, 0, 1) * max(self.zp + 0.70 - self.zf - 0.06, 0)

    def lado(self, d):
        """Altura do lado do corte à distância d da aresta do fundo: talude a direito e crista arredondada na terra."""
        d = np.maximum(d, 0)
        if self.tipo != "terra":        # a terra sobe escondida na grossura da alvenaria
            return self.k * np.maximum(d - 0.05, 0)
        d1, r = 0.62 * self.alt / self.k, 0.62 * self.alt
        e = np.maximum(d - d1, 0)
        return np.where(d < d1, self.k * d, r + r * (1 - np.exp(-e * self.k / r)) + 0.12 * e)

    def limite(self, x, y, folga=0.0):
        """Cota máxima do chão por causa do corte (inf fora dele)."""
        rx, ry = np.asarray(x) - self.o[0], np.asarray(y) - self.o[1]
        u = rx * self.d[0] + ry * self.d[1]
        w = np.abs(rx * self.w[0] + ry * self.w[1])
        z = self.fundo(u) + self.lado(w - _abre(self.tipo, np.maximum(u, 0)))
        return np.where((u > -0.45) & (u < COMPR), z, np.inf)

    def medir_crista(self, X, Y, Z):
        """Perfil do parapeito dos dois lados da ranhura (a W m do eixo), antes do corte: o MDT de 50 cm alisa a ranhura
        e deixava a alvenaria acima da terra, solta na relva (reparo do Tiago, 28 dez. 2026)."""
        from scipy.interpolate import RegularGridInterpolator
        f = RegularGridInterpolator((Y[:, 0], X[0]), Z)
        self.us = np.arange(-1.0, 7.01, 0.5)
        # o mais alto de cada lado: ao pé dos ângulos a ranhura vizinha cortava o perfil
        self.perfil = [np.max([[float(f(self.p(u, sg * w)[::-1])[0]) for u in self.us] for w in (1.7, W, 2.7)], 0) for sg in (-1, 1)]

    def crista(self, u, w):
        w = np.asarray(w, float)
        f = np.clip((w + 1.4) / 2.8, 0, 1)
        return np.interp(u, self.us, self.perfil[0]) * (1 - f) + np.interp(u, self.us, self.perfil[1]) * f - 0.6 * np.maximum(np.abs(w) - 1.4, 0)

    def terra(self, u, w):
        """A crista com a frente rebaixada: atrás do murete a terra fica escondida, e para os lados desce em rampa."""
        u, a = np.asarray(u, float), np.abs(w)
        return self.crista(u, w) - np.where(a < 1.75, 0.4 * (u < 0.0), 1.6 * np.maximum(0.45 - u, 0))

    def uw(self, x, y):
        rx, ry = np.asarray(x) - self.o[0], np.asarray(y) - self.o[1]
        return rx * self.d[0] + ry * self.d[1], rx * self.w[0] + ry * self.w[1]

    def merlao(self):
        return shapely.Polygon([self.p(-0.38, -W), self.p(6.5, -W), self.p(6.5, W), self.p(-0.38, W)])

    def plataforma(self):
        return shapely.Polygon([self.p(-3.7, -1.9), self.p(-0.4, -1.5), self.p(-0.4, 1.5), self.p(-3.7, 1.9)])

    def soleira(self):
        us = np.linspace(-0.4, COMPR, 6)
        return shapely.Polygon([self.p(u, -_abre(self.tipo, max(u, 0))) for u in us] + [self.p(u, _abre(self.tipo, max(u, 0))) for u in us[::-1]])


MACICO = [(188.6, 151.4), (192.4, 153.0), (195.6, 156.6)]
PECAS = [Peca(c) for c in DADOS["canhoneiras"]]


def limite(x, y):
    z = np.full(np.shape(x), np.inf)
    for p in PECAS:
        perto = (np.asarray(x) - p.o[0]) ** 2 + (np.asarray(y) - p.o[1]) ** 2 < (COMPR + 6) ** 2
        if np.any(perto):
            z = np.where(perto, np.minimum(z, p.limite(x, y)), z)
    return z


# ---------------------------------------------------------------- escarpas

def vertices(lin, *arr):
    """Junta à linha de uma escarpa os vértices onde os cortes a atravessam (as quatro arestas de cada um)."""
    seg = np.linalg.norm(np.diff(lin, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    ln = shapely.LineString(lin)
    novos = []
    for p in PECAS:
        eixo = shapely.LineString([p.p(0, 0), p.p(COMPR, 0)])
        q = ln.intersection(eixo)
        if q.is_empty:
            continue
        q = shapely.get_parts(q)[0]
        s0 = float(ln.project(q))
        i = int(np.clip(np.searchsorted(s, s0) - 1, 0, len(seg) - 1))
        t = (lin[i + 1] - lin[i]) / seg[i]
        esc = 1 / max(abs(float(t @ p.w)), 0.5)
        u = float((np.array(q.coords[0]) - p.o) @ p.d)
        h = _abre(p.tipo, u) * esc
        for f in (h, h + 0.5 / p.k * esc, h + 1.1 / p.k * esc, 0.0):
            novos += [s0 - f, s0 + f]
    novos = [x for x in novos if 0.05 < x < s[-1] - 0.05 and np.abs(s - x).min() > 0.05]
    if not novos:
        return (lin, *arr)
    ss = np.unique(np.round(np.concatenate([s, novos]), 4))
    itp = lambda v: np.interp(ss, s, v)
    return (np.column_stack([itp(lin[:, 0]), itp(lin[:, 1])]), *[itp(v) for v in arr])


def entalhe(lin, a, topo, zmin):
    """Topo da escarpa aberto nas canhoneiras (nunca abaixo de zmin, para o cordão seguir inteiro)."""
    return np.minimum(topo, np.maximum(np.maximum(limite(lin[:, 0], lin[:, 1]) + 0.12, topo - 0.3), zmin))


# ---------------------------------------------------------------- terreno

def preparar():
    from kit import chao
    plats, cortes = [], []
    rng = np.random.default_rng(1810)
    for p in PECAS:
        pl = p.plataforma()
        # a erva entra pelas lajes: dentadas na orla (F43)
        orla = pl.exterior
        dent = [orla.interpolate(rng.random(), normalized=True).buffer(rng.uniform(0.18, 0.55), quad_segs=2) for _ in range(6)]
        plats.append(pl.difference(shapely.union_all(dent)))
        b.EXATOS.append((pl.buffer(0.02), lambda x, y, z, zp=p.zp: np.full(np.shape(x), zp + 0.02)))
        cortes.append(p.soleira())
        for u in [0.02, *np.arange(-0.2, COMPR + 0.1, 0.7)] if p.tipo == "pedra" else np.arange(-0.2, COMPR + 0.1, 0.7):
            h = _abre(p.tipo, max(u, 0))
            alt = p.zt - float(p.fundo(u))
            if p.tipo == "pedra":
                for w in (0.0, h + 0.04, h + 0.05 + alt / p.k, h + 0.45, h + 0.8, 1.42, W - 0.05):
                    b.PONTOS += [tuple(p.p(u, w)), tuple(p.p(u, -w))]
                continue
            for w in (0.0, h + 0.45 * alt / p.k, h + 0.8 * alt / p.k, h + 1.2 * alt / p.k, h + 1.7 * alt / p.k + 0.2):
                b.PONTOS += [tuple(p.p(u, w)), tuple(p.p(u, -w))]
    for q in DADOS["barbetas"]:
        plats.append(shapely.Point(q["x"], q["y"]).buffer(3.2, quad_segs=2))
    b.CHAO.append(("lajeado", shapely.union_all(plats)))
    zona = shapely.union_all(cortes)
    classe = lambda cl: zona.difference(shapely.union_all([cl[n] for n in ("lajeado",) if n in cl]))
    b.CHAO.append(("terra", classe))
    from . import natural
    natural.TINTAS.append((shapely.union_all([p.soleira().buffer(0.4) for p in PECAS if p.tipo == "terra"]), "#5a5141", 0.65))     # bolsas em sombra (G-207)
    alcance = shapely.union_all([shapely.LineString([p.p(-0.4, 0), p.p(COMPR, 0)]).buffer(4.5, cap_style="flat") for p in PECAS])
    fora = shapely.union_all(plats)
    b.EXATOS.append((alcance.difference(fora.buffer(0.03)), lambda x, y, z: np.minimum(z, limite(x, y))))

    pedras = [p for p in PECAS if p.tipo == "pedra"]

    def merloes(x, y, z):
        melhor = np.full(np.shape(x), np.inf)
        z = np.array(z, float)
        for p in pedras:
            u, w = p.uw(x, y)
            s = (u > -0.4) & (u < 6.55) & (np.abs(w) < W + 0.02) & (np.abs(w) < melhor)
            z[s] = np.where(np.abs(w[s]) < 1.4, p.terra(u[s], w[s]), np.maximum(z[s], p.terra(u[s], w[s])))
            melhor[s] = np.abs(w)[s]
        return np.minimum(z, limite(x, y))
    b.EXATOS.append((shapely.union_all([p.merlao() for p in pedras]).difference(fora.buffer(0.03)), merloes))

    def grelha(X, Y, Z):
        for p in pedras:
            p.medir_crista(X, Y, Z)
        for p in pedras:
            u, w = p.uw(X, Y)
            s = (u > -0.38) & (u < 6.5) & (np.abs(w) < W)
            Z[s] = np.maximum(Z[s], p.terra(u[s], w[s]))
        for p in PECAS:
            sel = np.hypot(X - p.o[0], Y - p.o[1]) < COMPR + 5
            Z[sel] = np.minimum(Z[sel], p.limite(X[sel], Y[sel]))
    b.EDICOES.append(grelha)


# ---------------------------------------------------------------- pedra

def ranhura(m, p, rng):
    """Ranhura estreita forrada a pedra (fotografia T13): vala funda no parapeito com as duas faces de blocos grandes e
    toscos, cujo topo aflora na relva dos merlões, e a frente de alvenaria virada à plataforma."""
    for sg in (-1, 1):
        u, bl = -0.4, []
        while u < 5.4:
            u1 = u + rng.uniform(0.65, 1.05)
            bl.append((u, u1))
            u = u1
        for fi in range(3):
            for u0, u1 in bl:
                if fi % 2:                       # juntas desencontradas
                    u0, u1 = u0 + 0.35, u1 + 0.35
                um = (u0 + u1) / 2
                h0, h1 = _abre("pedra", max(u0, 0)), _abre("pedra", u1)
                topo = [float(p.crista(max(q, 0.1), sg * (h + 0.5))) for q, h in ((u0, h0), (u1, h1))]
                fd = float(p.fundo(um))
                if min(topo) - fd < 0.22:
                    continue
                alt = [(z - fd) / 3 for z in topo]
                z0 = [fd - 0.5] * 2 if fi == 0 else [fd + a * fi for a in alt]
                z1 = [fd + a * (fi + 1) for a in alt]
                if fi == 2:
                    af = rng.uniform(-0.05, 0.04)       # umas pedras afloram mais do que outras
                    z1 = [z + af for z in z1]
                e = rng.uniform(-0.05, 0.03)
                q = [p.p(u0 + 0.008, sg * (h0 + e)), p.p(u1 - 0.008, sg * (h1 + e)), p.p(u1 - 0.008, sg * (h1 + 0.36)), p.p(u0 + 0.008, sg * (h0 + 0.36))]
                a, t_ = [z0[0], z0[1], z0[1], z0[0]], [z1[0], z1[1], z1[1] - 0.09, z1[0] - 0.09]      # a relva cobre o bordo de fora
                if sg < 0:
                    q, a, t_ = q[::-1], a[::-1], t_[::-1]
                m.prisma(q, a, t_, TOS, mat_topo=CAP)
    f = b.Face(m, p.p(-0.42, 0), -p.d)
    h = _abre("pedra", 0)
    f.bloco(-h, h, p.zp - 0.5, float(p.fundo(-0.35)) - 0.03, -0.45, 0.02, TOS)
    for sg in (-1, 1):                           # a frente, dos dois lados da boca
        w0 = h
        while w0 < 1.75:
            w1 = w0 + rng.uniform(0.4, 0.65)
            topo = float(p.crista(0.0, -sg * (w0 + w1) / 2)) + rng.uniform(-0.04, 0.05)      # s da face corre ao contrário de w
            meio = shapely.Point(p.p(-0.5, -sg * (w0 + w1) / 2))
            qs = [(q_, -sg * w_) for q_ in (-0.55, -0.2, 0.0) for w_ in (w0, (w0 + w1) / 2, w1)]      # sem pedras enterradas
            chao = max([float(K.cota_t(*p.p(*q_))) for q_ in qs] + [float(p.terra(*q_)) for q_ in qs if abs(q_[1]) > 1.4])
            if topo - max(p.zp + 0.15, chao) > 0.05 and not any(o is not p and o.plataforma().buffer(0.25).contains(meio) for o in PECAS):
                zm = p.zp + (topo - p.zp) * rng.uniform(0.45, 0.6)
                for z0, z1 in ((p.zp - 0.5, zm - 0.006), (zm + 0.006, topo)):
                    d1, s1 = rng.uniform(-0.03, 0.05), w1 - 0.012
                    b.solido(m, shapely.Polygon([f.p(sg * s_, 0, d_)[:2] for s_, d_ in ((w0, -0.42), (s1, -0.42), (s1, d1), (w0, d1))]), z0, z1, TOS, topo=CAP)
            w0 = w1


def construir():
    m = K.Malha()
    rng = np.random.default_rng(43)
    for p in PECAS:
        if p.tipo == "pedra":
            ranhura(m, p, rng)
            continue
        # murete de alvenaria tosca ao fundo da plataforma (F43), meio enterrado: pedras de alturas desiguais, sempre
        # abaixo do fundo do corte, com a terra por cima
        zt = float(p.fundo(-0.35))
        f = b.Face(m, p.p(-0.42, 0), -p.d)
        s_ = -1.6
        while s_ < 1.5:
            w_ = rng.uniform(0.45, 0.85)
            e_ = min(s_ + w_, 1.6)
            lado_ = float(p.lado(max(abs((s_ + e_) / 2) - _abre(p.tipo, 0) - 0.1, 0)))      # sobe com os merlões, dos dois lados do corte
            topo_ = zt - rng.uniform(0.02, 0.12) + min(lado_, 0.30)
            meio_ = shapely.Point(f.p((s_ + e_) / 2, 0, -0.2)[:2])      # duas peças juntas no ângulo: sem murete em cima da outra plataforma
            if any(o_ is not p and o_.plataforma().buffer(0.25).contains(meio_) for o_ in PECAS):
                s_ = e_
                continue
            cantos = [float(K.cota_t(*f.p(q_, 0, d_)[:2])) for q_ in (s_, e_) for d_ in (0.0, -0.45)]
            if topo_ < max(float(K.cota_t(*f.p((s_ + e_) / 2, 0, 0.35)[:2])) + 0.08, min(cantos) + 0.12):   # sem pedras todas enterradas
                s_ = e_
                continue
            f.bloco(s_, e_, p.zp - 0.5, topo_, -0.45, rng.uniform(-0.05, 0.07), TOS)
            s_ = e_
    # maciço de pedra que remata o parapeito no ângulo do flanco noroeste de São João de Deus (G-207)
    for k, (q0, q1) in enumerate(zip(MACICO, MACICO[1:])):
        q0, q1 = np.array(q0), np.array(q1)
        nf = max(2, int(np.hypot(*(q1 - q0)) / 1.1))
        for i in range(nf):
            a_, c_ = q0 + (q1 - q0) * i / nf, q0 + (q1 - q0) * (i + 1) / nf
            tr = b.un(np.array([-(q1 - q0)[1], (q1 - q0)[0]]))
            alto = float(max(K.cota(*(a_ + tr * d_)) for d_ in (0.8, 1.6, 2.4)))
            pe_ = float(min(K.cota_t(*(w_ - tr * 0.4)) for w_ in (a_, c_)))
            if alto - pe_ > 0.5:
                b.solido(m, shapely.Polygon([a_ - tr * 0.1, c_ - tr * 0.1, c_ + tr * 1.3, a_ + tr * 1.3]), pe_ - 0.6, alto + rng.uniform(-0.1, 0.25), TOS)
    b.objeto(m, "Canhoneiras", "escarpas", "Muralhas", uv=3.0)
    cont = {}
    for p in PECAS:
        cont[p.baluarte] = cont.get(p.baluarte, 0) + 1
    K.MEDIDAS["canhoneiras"] = cont
    print("  canhoneiras:", cont)
