"""Peças pequenas: alicerces, capela, marco, tanques, patamar e corrimão da Porta da Traição, degraus talhados a N."""
import math

import numpy as np
import shapely

from . import planta
from .base import Malha, ruido3
from .muros import MATERIAIS, Pano, niveis, tom_pedra


def alicerces(chao):
    m = Malha()
    for i, (nome, (pts, larg)) in enumerate(planta.ALICERCES.items()):
        p = np.array(pts, float)
        for q in p:
            if q[2] == 0:
                q[2] = chao(q[0], q[1] + 0.9) + 0.28
        zk = niveis(p[:, 2].min() - 5, p[:, 2].max() + 1.5, p[:, 2].max(), 60 + i)
        Pano(planta.faixa(p, larg), chao, zk, 160 + i, minimo=2, lajes=0.3, miudo=True).construir(m)
    return m


def capela(chao):
    m = Malha()
    t = planta.CAPELA_TAB
    Pano(t, chao, niveis(20, 28, 26.75, 71), 173, minimo=2, lajes=0.4).construir(m)
    return m


def marco():
    """Pilar troncocónico caiado, com faixa preta, sobre base cilíndrica larga (foto 67); sítio e cota da 0.10.2."""
    m = Malha()
    c, z, topo = planta.MARCO, planta.MARCO_BASE, planta.MARCO_TOPO
    r = np.random.default_rng(67)
    k = 24
    a = np.linspace(0, 2 * math.pi, k, endpoint=False)
    d = np.column_stack([np.cos(a), np.sin(a)])

    def tronco(z0, z1, r0, r1, mat):
        V = [(*(c + q * r0), z0) for q in d] + [(*(c + q * r1), z1) for q in d]
        F = [(i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)]
        tom = [tuple(np.array([1.0, 1.0, 0.98]) * r.uniform(0.90, 1.03)) for _ in range(2 * k)]
        m.solido(V, F, mat, tom)

    def tampa(z_, r_, mat=0):
        m.face([(*(c + q * r_), z_) for q in d], mat)
    zb = z + 0.86
    tronco(z - 0.45, zb - 0.02, 0.60, 0.58, 0)
    tronco(zb - 0.02, zb, 0.58, 0.56, 0)
    tampa(zb, 0.56)
    r0, r1 = 0.30, 0.205
    zs = [zb, zb + 0.43 * (topo - zb), zb + 0.70 * (topo - zb), topo]
    rs = [r0 + (r1 - r0) * (q - zb) / (topo - zb) for q in zs]
    for i, mat in enumerate((0, 1, 0)):
        tronco(zs[i], zs[i + 1], rs[i], rs[i + 1], mat)
    tampa(topo, r1)
    return m


def tanques():
    """Bordo de lajes à volta, paredes de pedra para dentro e a água escura (foto 40)."""
    bordo, agua = Malha(), Malha()
    r = np.random.default_rng(401)
    for t in planta.TANQUES:
        pol = shapely.geometry.polygon.orient(shapely.Polygon(t["pol"]), 1.0)
        c = np.array(pol.exterior.coords)
        for a, b in zip(c[:-1], c[1:]):
            L = np.linalg.norm(b - a)
            u = (b - a) / L
            n = np.array([u[1], -u[0]])
            k = max(1, int(round(L / 0.95)))
            q = np.concatenate([[0], np.sort(np.linspace(0, L, k + 1)[1:-1] + r.normal(0, 0.09, k - 1)), [L]])
            for s0, s1 in zip(q[:-1], q[1:]):
                esp, sobe = r.uniform(0.42, 0.62), r.normal(0, 0.035)
                P = [a + u * (s0 + 0.012) - n * 0.05, a + u * (s1 - 0.012) - n * r.uniform(0.02, 0.09),
                     a + u * (s1 + (0.25 if s1 == L else -0.012)) + n * esp, a + u * (s0 - (0.25 if s0 == 0 else -0.012)) + n * (esp + r.normal(0, 0.05))]
                z = t["bordo"] + sobe
                bordo.prisma(P, z - 0.26, z + r.normal(0, 0.02, 4), 0, tom_pedra(r), fundo=True)
            for z0, z1 in ((t["agua"] - 0.1, t["bordo"] - 0.24),):   # paredes
                s = np.concatenate([[0], np.sort(r.uniform(0.3, L - 0.3, max(1, int(L / 0.9)))), [L]])
                for s0, s1 in zip(s[:-1], s[1:]):
                    d = r.uniform(0, 0.03)
                    P = [a + u * s0 - n * d, a + u * s0 + n * 0.3, a + u * s1 + n * 0.3, a + u * s1 - n * d]
                    bordo.prisma(P, z0, z1, 0, tuple(0.8 * np.array(tom_pedra(r))))
        agua.face([(*p, t["agua"]) for p in c[:-1]])
    return bordo, agua


def corrimao(chao, linha, alto=0.98):
    """Prumos direitos e uma barra de ferro ao longo da subida (foto 69)."""
    m = Malha()
    p = [np.array([x, y, chao(x, y)]) for x, y in linha]
    for q in p:
        m.viga(q - [0, 0, 0.30], q + [0, 0, alto], 0.055, 0.055)
    for a, b in zip(p[:-1], p[1:]):
        m.viga(a + [0, 0, alto], b + [0, 0, alto], 0.065, 0.045)
    return m


class Escada:
    """Sete degraus talhados na laje, a 0,8 m do corrimão do lado poente (foto 69): a rocha segue a inclinação da subida e
    os degraus são cortes nela, com o espelho de 0,21 m e a aresta gasta. O relevo ajusta-se com `relevo` e a malha fina
    dos cortes sai de `malha`."""
    A, B, Z0, N, ALTO, LARG = np.array([9.48, 88.06]), np.array([8.18, 85.46]), 21.20, 7, 0.21, 0.84

    def __init__(self):
        d = self.B - self.A
        self.L = float(np.linalg.norm(d))
        self.u = d / self.L
        self.n = np.array([-self.u[1], self.u[0]])

    def st(self, x, y):
        return (x - self.A[0]) * self.u[0] + (y - self.A[1]) * self.u[1], (x - self.A[0]) * self.n[0] + (y - self.A[1]) * self.n[1]

    def rampa(self, s):
        return self.Z0 + self.ALTO * (self.N * np.clip(s / self.L, 0, 1) + 0.9 * np.clip(1 + np.minimum(s, 0) / 0.35, 0, 1) * (1 - np.clip((s - self.L) / 0.3 + 1, 0, 1)))

    def relevo(self, Z, X, Y):
        s, t = self.st(X, Y)
        fora = np.hypot(np.maximum(np.maximum(-0.2 - s, s - self.L - 0.2), 0), np.maximum(np.abs(t) - 1.15, 0))
        w = np.clip(1 - fora / 1.7, 0, 1)
        w = w * w * (3 - 2 * w)
        Z = Z * (1 - w) + (self.rampa(s) + 0.05 * (ruido3(X, Y, 0 * X, 0.9, 433) - 0.5)) * w
        dentro = (s > -0.10) & (s < self.L + 0.10) & (np.abs(t) < 0.62)
        return np.where(dentro, Z - 0.40, Z)

    def malha(self, relevo):
        from .materiais import normais_v, tom_rocha
        r = np.random.default_rng(431)
        passo = self.L / self.N
        ss = [-0.42, -0.22]
        for i in range(self.N):
            a = i * passo
            ss += [a - 0.035, a - 0.012, a + 0.012, a + 0.035, a + 0.5 * passo]
        ss += [self.L - 0.03, self.L + 0.02, self.L + 0.22, self.L + 0.42]
        h = self.LARG / 2
        tt = np.array([-1.15, -0.82, -h - 0.10, -h - 0.02, -h + 0.03, -h + 0.16, -0.12, 0.10, h - 0.16, h - 0.03, h + 0.02, h + 0.10, 0.82, 1.15])
        S, T = np.meshgrid(ss, tt, indexing="ij")
        # cada espelho anda um pouco para a frente e para trás e não chega sempre à mesma largura
        onda = 0.13 * (ruido3(np.round(S / passo) * 3.1, T, 0 * T, 0.33, 434) - 0.5)
        S2 = S + onda * (np.abs(T) < h + 0.05) * ((S > 0.01 - 0.05) & (S < self.L))
        T2 = T + 0.10 * (ruido3(np.round(S / passo) * 2.3, 0 * T, np.sign(T), 0.5, 435) - 0.5) * (np.abs(np.abs(T) - h) < 0.12)
        i = np.clip(np.floor(S / passo + 1e-9), 0, self.N)
        gasta = 0.02 * (ruido3(S * 1.0, T, 0 * T, 0.12, 436) - 0.5) + 0.035 * (ruido3(S, T, 0 * T, 0.45, 437) - 0.5)
        pisa = self.Z0 + self.ALTO * (i + np.where(S < -0.001, -0.0, 0.0)) + gasta
        ramp = self.Z0 + self.ALTO * (np.clip(S / self.L, 0, 1) * self.N + 0.95 * np.clip((self.L - S) / passo, 0, 1) * np.clip(1 + S / 0.35, 0, 1)) + gasta
        k = np.clip((np.abs(T) - h + 0.03) / 0.06, 0, 1)          # corte vivo de lado
        Z = np.minimum(pisa, ramp) * (1 - k) + ramp * k
        X = self.A[0] + self.u[0] * S2 + self.n[0] * T2
        Y = self.A[1] + self.u[1] * S2 + self.n[1] * T2
        R = relevo(X.ravel(), Y.ravel()).reshape(X.shape)
        borda = np.zeros(X.shape, bool)
        borda[0], borda[-1], borda[:, 0], borda[:, -1] = True, True, True, True
        Z = np.where(borda, np.minimum(R, Z) - 0.12, Z)
        a, b = X.shape
        V = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
        F = []
        for p in range(a - 1):
            for q in range(b - 1):
                e = p * b + q
                F += [(e, e + b, e + b + 1), (e, e + b + 1, e + 1)]
        F = np.array(F)
        N = normais_v(V, F)
        if N[:, 2].mean() < 0:
            F, N = F[:, ::-1], -N
        fundo = np.clip((ramp - Z) / 0.2, 0, 1).ravel()
        cor = tom_rocha(V, N) * (1 - 0.22 * fundo - 0.25 * np.clip(0.75 - N[:, 2], 0, 1))[:, None]
        return V, F, np.clip(cor * r.uniform(0.97, 1.03, (len(V), 1)), 0, 1)


# muretes de pedra solta à frente do muro entre recintos: a linha da foto 30, passada ao chão pela câmara da V04
MURETES = [([(-1.0, 7.1), (-0.3, 6.85), (0.5, 6.6), (1.3, 6.35), (2.1, 6.15), (3.0, 6.1), (3.8, 6.2), (4.6, 6.1)], 0.42),
           ([(-7.0, 8.1), (-6.1, 7.8), (-5.2, 7.5), (-4.4, 7.25), (-3.1, 7.1)], 0.32)]


def muretes(chao):
    """Muro baixo derruído de pedra solta: calhaus angulosos de 8 a 35 cm, meio enterrados, sem fiadas."""
    from scipy.spatial import ConvexHull
    m = Malha()
    r = np.random.default_rng(808)
    for pts, alto in MURETES:
        ln = shapely.LineString(pts)
        for _ in range(int(ln.length * 17)):
            s = r.uniform(0, ln.length)
            c = np.array(ln.interpolate(s).coords[0])
            q = np.array(ln.interpolate(min(s + 0.3, ln.length)).coords[0]) - np.array(ln.interpolate(max(s - 0.3, 0)).coords[0])
            t = q / np.linalg.norm(q)
            n = np.array([-t[1], t[0]])
            alta = 0.55 * alto * (0.45 + 0.55 * float(ruido3(s, 3.0, alto, 1.4, 811)))      # derruído aos troços
            l_ = float(np.clip(r.normal(0, 0.20), -0.55, 0.55))
            h = max(alta * (1 - (abs(l_) / 0.42) ** 1.5), 0.0)                       # monte: alto a meio, a morrer para os lados
            e = r.uniform(0.055, 0.105) * np.array([r.uniform(1.0, 1.6), r.uniform(0.9, 1.25), r.uniform(0.65, 1.0)])
            if r.random() < 0.12:
                e *= 1.4
            p = c + n * l_
            # calhau de cantos gastos, a pender para a caixa
            k = np.array([[i, j, h_] for i in (-1, 1) for j in (-1, 1) for h_ in (-1, 1)], float)
            k = np.vstack([k * [0.62, 1, 0.66], k * [1, 0.60, 0.62], k * [0.60, 0.62, 1.0]]) * e * r.uniform(0.72, 1.08, (24, 1))
            g = math.atan2(t[1], t[0]) + r.normal(0, 0.8)
            k[:, 2] += k[:, 0] * r.normal(0, 0.25)
            k[:, :2] = k[:, :2] @ np.array([[math.cos(g), math.sin(g)], [-math.sin(g), math.cos(g)]])
            z = chao(*p) + r.uniform(-0.3, 0.9) * max(h - e[2], 0.0) - 0.15 * e[2]
            k += [p[0], p[1], z]
            hull = ConvexHull(k)
            cen = k.mean(0)
            us, inv = np.unique(hull.simplices, return_inverse=True)
            K = k[us]
            F = [(a, b, d) if np.cross(K[b] - K[a], K[d] - K[a]) @ (K[a] - cen) > 0 else (a, d, b) for a, b, d in inv.reshape(-1, 3)]
            m.solido(K, F, 0, tuple(1.15 * q for q in tom_pedra(r)))
    return m


__all__ = ["alicerces", "capela", "marco", "tanques", "corrimao", "Escada", "muretes", "MATERIAIS"]
