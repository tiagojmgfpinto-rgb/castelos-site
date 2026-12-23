"""Canhoneiras dos seis baluartes (G02): cortes no parapeito de terra, com merlões largos de terra entre eles, e uma
plataforma lajeada por peça, atrás de um murete baixo de pedra (fotografia F43, fotogramas G-207 e G-057).

As posições estão em dados/canhoneiras.json. O corte faz-se na própria malha do terreno (nós densos e cota analítica
depois da triangulação) e, onde chega à escarpa, o coroamento de alvenaria abre-se à mesma cota (`entalhe`)."""
import json
from pathlib import Path

import numpy as np
import shapely

from . import base as b
from .base import K, ALV, CAN, TOS

DADOS = json.loads((Path(__file__).resolve().parents[1] / "dados" / "canhoneiras.json").read_text())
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
        self.k = 1.1 if self.tipo == "terra" else 7.0   # talude dos lados do corte
        self.baluarte = c["baluarte"]

    def p(self, u, w):
        return self.o + self.d * u + self.w * w

    def fundo(self, u):
        """Fundo do corte. Nos de terra desce até meio do parapeito e volta a subir quase até ao alto da escarpa: em
        G-207 a aresta de fora corre lisa, sem ameias, e os cortes leem-se como bolsas no parapeito relvado."""
        u = np.asarray(u, float)
        if self.tipo == "terra":
            return self.zp + 0.80 + np.clip((u - 3.5) / 2.0, 0, 1.5) * max(self.zt - 0.3 - self.zp - 0.80, 0)
        return self.zp + 0.82 - 0.035 * u

    def limite(self, x, y, folga=0.0):
        """Cota máxima do chão por causa do corte (inf fora dele)."""
        rx, ry = np.asarray(x) - self.o[0], np.asarray(y) - self.o[1]
        u = rx * self.d[0] + ry * self.d[1]
        w = np.abs(rx * self.w[0] + ry * self.w[1])
        z = self.fundo(u) + self.k * np.maximum(w - _abre(self.tipo, np.maximum(u, 0)), 0)
        return np.where((u > -0.45) & (u < COMPR), z, np.inf)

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
        for u in np.arange(-0.2, COMPR + 0.1, 0.7):
            h = _abre(p.tipo, max(u, 0))
            alt = p.zt - float(p.fundo(u))
            for w in (0.0, h + 0.5 * alt / p.k + 0.1, h + alt / p.k + 0.3, h + alt / p.k + 1.0):
                b.PONTOS += [tuple(p.p(u, w)), tuple(p.p(u, -w))]
    for q in DADOS["barbetas"]:
        plats.append(shapely.Point(q["x"], q["y"]).buffer(3.2, quad_segs=2))
    b.CHAO.append(("lajeado", shapely.union_all(plats)))
    zona = shapely.union_all(cortes)
    classe = lambda cl: zona.difference(shapely.union_all([cl[n] for n in ("lajeado",) if n in cl]))
    b.CHAO.append(("terra", classe))
    alcance = shapely.union_all([shapely.LineString([p.p(-0.4, 0), p.p(COMPR, 0)]).buffer(4.5, cap_style="flat") for p in PECAS])
    fora = shapely.union_all(plats)
    b.EXATOS.append((alcance.difference(fora.buffer(0.03)), lambda x, y, z: np.minimum(z, limite(x, y))))

    def grelha(X, Y, Z):
        for p in PECAS:
            sel = np.hypot(X - p.o[0], Y - p.o[1]) < COMPR + 5
            Z[sel] = np.minimum(Z[sel], p.limite(X[sel], Y[sel]))
    b.EDICOES.append(grelha)


# ---------------------------------------------------------------- pedra

def construir():
    m = K.Malha()
    rng = np.random.default_rng(43)
    for p in PECAS:
        # murete de alvenaria tosca ao fundo da plataforma (F43), meio enterrado: pedras de alturas desiguais, sempre
        # abaixo do fundo do corte, com a terra por cima
        zt = float(p.fundo(-0.35))
        f = b.Face(m, p.p(-0.42, 0), -p.d)
        s_ = -1.6
        while s_ < 1.5:
            w_ = rng.uniform(0.45, 0.85)
            e_ = min(s_ + w_, 1.6)
            topo_ = zt - rng.uniform(0.10, 0.38) - 0.10 * abs(s_ + w_ / 2)
            if topo_ < float(K.cota_t(*f.p((s_ + e_) / 2, 0, 0.35)[:2])) + 0.08:
                s_ = e_
                continue
            f.bloco(s_, e_, p.zp - 0.5, topo_, -0.45, rng.uniform(-0.05, 0.07), TOS)
            s_ = e_
        if p.tipo == "terra":
            continue
        for sg in (-1, 1):  # faces de alvenaria das ranhuras estreitas
            for u0, u1 in zip(np.arange(-0.4, 5.0, 1.35), np.arange(-0.4, 5.0, 1.35) + 1.35):
                h0, h1 = _abre(p.tipo, max(u0, 0)), _abre(p.tipo, u1)
                q = [p.p(u0, sg * h0), p.p(u1, sg * h1), p.p(u1, sg * (h1 + 0.45)), p.p(u0, sg * (h0 + 0.45))]
                if sg < 0:
                    q = q[::-1]
                fora = [p.p(u, sg * (_abre(p.tipo, max(u, 0)) + 1.0)) for u in (u0, u1)]
                z0, z1 = (min(p.zt + 0.02, float(K.cota(*c)) + 0.06) for c in fora)
                zz = [z0, z1, z1, z0] if sg > 0 else [z0, z1, z1, z0][::-1]
                base = [float(p.fundo(u0)) - 0.6] * 4
                if min(z0, z1) > float(p.fundo(u0)) + 0.15:
                    m.prisma(q, base, zz, ALV, mat_topo=TOS)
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
