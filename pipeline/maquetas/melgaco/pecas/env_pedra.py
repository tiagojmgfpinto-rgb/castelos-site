"""Silharia da envolvente, pedra a pedra: fiadas com silhares de largura variável, junta funda e aresta gasta, topo que
acaba pedra a pedra (degraus miúdos), aduelas e túneis. Serve a muralha da vila, as duas portas, os muros e as escadarias."""
import math

import numpy as np
import shapely

from .comum import fbm3, ruido3, unit
from .env_materiais import PB_LADO

JUNTA = 0.005      # metade da junta entre pedras
FUNDO = 0.028      # fundura da junta


def fn(v):
    """Número ou função de s -> função de s."""
    return v if callable(v) else (lambda s: np.full(np.shape(s), float(v)) if np.ndim(s) else float(v))


class Tubo:
    """Interior de uma passagem: s = distância para dentro da face, z = perímetro (ombreira, arco, ombreira), d para o vão."""

    def __init__(self, Q, sc, raio, arranque, soleira, inclina=0.0):
        self.Q, self.sc, self.r, self.za, self.zs, self.inc = Q, sc, raio, arranque, soleira, inclina
        self.h = arranque - soleira
        self.per = 2 * self.h + math.pi * raio

    def pos(self, S, Z, D):
        S, Z, D = np.broadcast_arrays(*(np.asarray(q, float) for q in (S, Z, D)))
        a = np.clip((Z - self.h) / self.r, 0, math.pi)
        arco = (Z >= self.h) & (Z <= self.per - self.h)
        rr = self.r - D
        x = np.where(arco, -rr * np.cos(a), np.where(Z < self.h, -rr, rr))
        z = np.where(arco, self.za + rr * np.sin(a), np.where(Z < self.h, self.zs + Z, self.zs + self.per - Z))
        return self.Q.pos(self.sc + x, z, -S)


def de_canto(P):
    """Roda a lista de pontos (n, 3) para começar num canto convexo: quem olhar só para os três primeiros pontos acerta no
    sentido da face, mesmo numa pedra em L cortada por um arco. Devolve os índices."""
    A, B, C = P, np.roll(P, -1, 0), np.roll(P, -2, 0)
    c = np.cross(B - A, C - A)
    n = np.cross(P - P[0], B - P[0]).sum(0)
    return np.roll(np.arange(len(P)), -int(np.argmax(c @ n)))


def _emite(m, Q, P, mat, cor, rng, rel, ch, prof=None, metros=2.4, incl=0.012):
    """Uma pedra: P = contorno (s, z). Frente ligeiramente torta, aresta chanfrada até à junta; prof = pedra de corpo inteiro."""
    P = np.asarray(P, float)
    c = P.mean(0)
    ext = np.maximum(P.max(0) - P.min(0), 1e-3)
    k = 1 - 2 * np.minimum(ch / ext, 0.35)
    f = c + (P - c) * k
    d0 = rel * rng.uniform(-0.6, 1.0)
    gs, gz = rng.uniform(-incl, incl, 2) / ext.max()
    df = d0 + (f[:, 0] - c[0]) * gs + (f[:, 1] - c[1]) * gz
    n = len(P)
    A = Q.pos(f[:, 0], f[:, 1], df)
    B = Q.pos(P[:, 0], P[:, 1], np.full(n, -FUNDO))
    nf = unit(Q.pos(c[0], c[1], 0.5) - Q.pos(c[0], c[1], 0.0))
    N = np.zeros(3)
    for i in range(1, n - 1):
        N += np.cross(A[i] - A[0], A[i + 1] - A[0])
    vira = N @ nf < 0
    desv = np.zeros(2) if mat in ("liquen_env", "granito_pb") else rng.random(2) * metros
    if mat == "granito_pb":     # uma só imagem para a frente toda
        metros = PB_LADO
    uvA, uvB = (f + desv) / metros, (P + desv) / metros
    cor = np.asarray(cor, float)
    ordem = tuple(range(n)) if not vira else tuple(range(n))[::-1]
    ordem = tuple(np.array(ordem)[de_canto(A[list(ordem)])])
    # normais: a frente quase plana, com a orla virada para fora (aresta gasta)
    fora = unit(np.vstack([A[i] - A.mean(0) for i in range(n)]))
    m.juntar(A, unit(nf * 0.94 + fora * 0.20), uvA, cor * 1.0, [ordem], mat)
    m.juntar(np.vstack([A, B]), np.vstack([unit(nf * 0.8 + fora * 0.6), unit(nf * 0.25 + fora)]), np.vstack([uvA, uvB]),
             np.vstack([np.tile(cor * 0.96, (n, 1)), np.tile(cor * 0.70, (n, 1))]),
             [((i, i + n, (i + 1) % n + n, (i + 1) % n) if not vira else ((i + 1) % n, (i + 1) % n + n, i + n, i)) for i in range(n)], mat)
    if prof:   # pedra do coroamento: lados, topo e tardoz à vista
        T = Q.pos(P[:, 0], P[:, 1], np.full(n, -prof + rng.uniform(-0.05, 0.05)))
        ct = np.vstack([B, T]).mean(0)
        if mat == "granito_pb":
            mat, metros, cor = "granito_env", 2.4, cor * 0.85
        for i in range(n):
            j = (i + 1) % n
            q = np.array([B[i], B[j], T[j], T[i]])
            nn = np.cross(q[1] - q[0], q[2] - q[0])
            if nn @ (q.mean(0) - ct) < 0:
                q = q[::-1]
            m.plana(q, cor * 0.95, mat, metros=metros, desvio=desv)
        q = T[list(ordem)][::-1]
        q = q[de_canto(q)]
        m.plana(q, cor * 0.8, mat, metros=metros, desvio=desv)


def pano(m, Q, s0, s1, zb, zt, cor, rng, mat="granito_env", fiada=(0.32, 0.42), comp=(0.45, 0.95), vaos=(), coroa=0.45,
         rel=0.022, ch=0.016, junta_mat="junta_env", dentes=0.5, niveis=None, tardoz=True, falhas=0.0, gastas=True, ajusta=False, torto=None):
    """Pano de silharia entre s0 e s1, da cota zb(s) à cota zt(s). cor(s, z, rng) -> (rgb, material ou None). vaos: polígonos
    (s, z) a deixar livres. ajusta: a última fiada acaba mesmo à cota zt. torto(s, z): encolhimento desigual da pedra (m). Devolve a função da cota real do topo (as fiadas não se cortam: o topo faz degraus de pedra)."""
    am = np.linspace(s0, s1, max(int((s1 - s0) / 0.25), 2) + 1)
    tb, tt = np.broadcast_to(fn(zb)(am), am.shape).astype(float), np.broadcast_to(fn(zt)(am), am.shape).astype(float)
    zb, zt = (lambda s: float(np.interp(s, am, tb))), (lambda s: float(np.interp(s, am, tt)))
    lo, hi = float(tb.min()), float(tt.max())
    if niveis is None:
        niveis = [lo]
        while niveis[-1] < hi + 0.05:
            niveis.append(niveis[-1] + rng.uniform(*fiada))
    furo = shapely.union_all([shapely.Polygon(v) if not hasattr(v, "geom_type") else v for v in vaos]) if len(vaos) else None
    topo = np.full(len(am), lo)
    for z0, z1 in zip(niveis[:-1], niveis[1:]):
        h = z1 - z0
        s = s0
        # o cunhal alterna pedra comprida e curta
        larg = rng.uniform(*comp) * (1.0 if rng.random() < 0.5 else 0.6)
        while s < s1 - 1e-6:
            e = s + larg
            if s1 - e < comp[0] * 0.6:
                e = s1
            larg = rng.uniform(*comp)
            meio = (s + e) / 2
            a, b = s, e
            s = e
            if z1 < zb(meio) or z1 - dentes * h > zt(meio):
                continue
            if falhas and rng.random() < (falhas(meio) if callable(falhas) else falhas) and z1 + h - dentes * h > zt(meio):
                continue
            sel = (am >= a - 1e-6) & (am <= b + 1e-6)
            zc = z1
            if ajusta and z1 + h - dentes * h > zt(meio):
                zc = max(zt(meio), z0 + (0.45 if dentes < 1 else 0.20) * h)
            topo[sel] = np.maximum(topo[sel], zc)
            P = np.array([[a + JUNTA, z0 + JUNTA], [b - JUNTA, z0 + JUNTA], [b - JUNTA, zc - JUNTA], [a + JUNTA, zc - JUNTA]])
            if torto:
                q = torto(meio, (z0 + zc) / 2)
                if q > 0:
                    P = P + rng.uniform(0, q, (4, 2)) * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
            P = P + rng.uniform(-0.013, 0.013, (4, 2))
            if gastas:      # cantos comidos: a pedra velha não tem cantos vivos
                k = np.minimum(rng.uniform(0.006, 0.034, (4, 1)) * (3.0 if torto and torto((a + b) / 2, (z0 + zc) / 2) > 0.015 else 1.0), 0.2 * min(b - a, h))
                ant, seg = np.roll(P, 1, 0), np.roll(P, -1, 0)
                P = np.stack([P + unit(ant - P) * k, P + unit(seg - P) * k * rng.uniform(0.6, 1.2, (4, 1))], 1).reshape(-1, 2)
            topo_vivo = z1 + h - dentes * h > min(zt(a + 0.05), zt(b - 0.05))
            pecas = [P]
            if furo is not None:
                g = shapely.Polygon(P)
                if furo.intersects(g):
                    g = g.difference(furo)
                    pecas = [np.array(q.exterior.coords)[:-1] for q in shapely.get_parts(g) if q.geom_type == "Polygon" and q.area > 0.008]
            for q in pecas:
                c, mt = cor(float(q[:, 0].mean()), float(q[:, 1].mean()), rng)
                _emite(m, Q, q, mt or mat, c, rng, rel, ch, prof=coroa if (topo_vivo and coroa) else None)
    if tardoz:   # o fundo escuro das juntas
        for a, b, ta, tq in zip(am[:-1], am[1:], topo[:-1], topo[1:]):
            t = min(ta, tq) - 0.03
            zz = min(float(zb(a)), float(zb(b)))
            if t <= zz + 0.02:
                continue
            q = shapely.box(a, zz, b, t)
            if furo is not None:
                q = q.difference(furo)
            for g in shapely.get_parts(q):
                if g.geom_type != "Polygon" or g.area < 1e-4:
                    continue
                c = np.array(g.exterior.coords)[:-1]
                P3 = Q.pos(c[:, 0], c[:, 1], np.full(len(c), -FUNDO + (0.004 if not hasattr(Q, "nv") else -0.045)))      # numa curva a pedra corta a direito: o fundo recua
                nf = Q.pos(a, zz, 0.5) - Q.pos(a, zz, 0.0)
                nn = sum(np.cross(P3[i] - P3[0], P3[i + 1] - P3[0]) for i in range(1, len(P3) - 1))
                P3 = P3 if nn @ nf > 0 else P3[::-1]
                m.plana(P3[de_canto(P3)], (0.62, 0.60, 0.56), junta_mat)
    return lambda x: np.interp(x, am, topo)


def aduelas(m, Q, sc, zc, r, radial, n, cor, rng, mat="granito_env", rel=0.02, a0=0.0, a1=math.pi, sal=0.0, ch=0.014, prof=None):
    """Aduelas em leque, de raio r a r + radial. sal: saliência do anel inteiro."""
    larg = np.array([1.0 + rng.uniform(-0.12, 0.12) for _ in range(n)])
    ang = a0 + (a1 - a0) * np.concatenate([[0], np.cumsum(larg) / larg.sum()])
    for i in range(n):
        g = JUNTA * 0.6
        t0, t1 = ang[i], ang[i + 1]
        fi, fe = np.linspace(t0 + g / r, t1 - g / r, 4), np.linspace(t1 - g / (r + radial), t0 + g / (r + radial), 4)
        re = r + radial * (1 if prof is None else 1)
        P = np.vstack([np.column_stack([sc + r * np.cos(fi), zc + r * np.sin(fi)]), np.column_stack([sc + re * np.cos(fe), zc + re * np.sin(fe)])])
        c, mt = cor(float(P[:, 0].mean()), float(P[:, 1].mean()), rng)
        Q2 = Q if not sal else _Desvio(Q, sal)
        _emite(m, Q2, P, mt or mat, c, rng, rel, ch)


class _Desvio:
    def __init__(self, Q, d):
        self.Q, self.d = Q, d

    def pos(self, S, Z, D):
        return self.Q.pos(S, Z, np.asarray(D, float) + self.d)


def vao_arco(sc, r, za, zs, folga=0.0, extra=0.0):
    """Contorno (s, z) de um vão em arco, alargado: folga em toda a volta, extra só acima do arranque (as aduelas)."""
    arco = shapely.Point(sc, za).buffer(r + folga + extra, 24).intersection(shapely.box(sc - 9, za - 1e-6, sc + 9, za + 9))
    return shapely.union_all([shapely.box(sc - r - folga, zs - 3, sc + r + folga, za + 0.001), arco])


def bloco(m, P, mat, cor, metros=2.4, desvio=(0, 0)):
    """Prisma convexo de 8 vértices (4 em baixo, 4 em cima, em volta) com faces para fora."""
    P = np.asarray(P, float)
    ct = P.mean(0)
    for f in ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
        q = P[list(f)]
        if np.cross(q[1] - q[0], q[2] - q[0]) @ (q.mean(0) - ct) < 0:
            q = q[::-1]
        m.plana(q, cor, mat, metros=metros, desvio=desvio)


def caixa(m, c, t, comp, larg, z0, z1, mat, cor, chanfro=0.0):
    """Caixa vertical centrada em c, eixo t."""
    t = unit(t)
    n = np.array([-t[1], t[0]])
    b = [np.asarray(c) + t * a * comp / 2 + n * o * larg / 2 for a, o in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    k = 1 - chanfro
    b2 = [np.asarray(c) + (q - np.asarray(c)) * k for q in b]
    bloco(m, [(*q, z0) for q in b] + [(*q, z1) for q in b2], mat, cor)


def nucleo(m, QA, sA, QB, sB, zt, esp, mat="topo_env", cor=(0.8, 0.78, 0.74), semente=5, nd=5, folga=0.0):
    """O miolo do topo entre as duas faces: terra e pedra miúda, em patamares que seguem os degraus do coroamento."""
    n = len(sA)
    u = np.linspace(0, 1, nd)
    P = np.zeros((n, nd, 3))
    for i in range(n):
        a = QA.pos(sA[i], 0.0, -folga)[:2]
        b = QB.pos(sB[i], 0.0, -folga)[:2]
        for j in range(nd):
            q = a + (b - a) * u[j]
            P[i, j] = (*q, zt[i] - 0.13 + 0.20 * (fbm3(q[0], q[1], 0, 0.9, semente) - 0.5))
    V = P.reshape(-1, 3)
    F = []
    for i in range(n - 1):
        for j in range(nd - 1):
            a, b, c, d = i * nd + j, (i + 1) * nd + j, (i + 1) * nd + j + 1, i * nd + j + 1
            nn = np.cross(V[b] - V[a], V[c] - V[a])
            F.append((a, b, c, d) if nn[2] > 0 else (d, c, b, a))
    N = np.zeros_like(V)
    for f in F:
        nn = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
        for i in f:
            N[i] += nn
    tom = 0.85 + 0.3 * ruido3(V[:, 0], V[:, 1], 0, 0.6, 77)
    m.juntar(V, unit(N), V[:, :2] / 2.0, np.asarray(cor) * tom[:, None], F, mat)
