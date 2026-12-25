"""Muros de Castro Laboreiro, pedra a pedra: cada silhar das faces é um volume próprio, em fiadas horizontais de
0,34 a 0,46 m, e o coroamento sai em degraus do tamanho das fiadas, como nas fotografias 30, 35, 37, 59 e 71.

Um pano define-se por estações: borda de fora, borda de dentro e topo (tabelas da fotogrametria, dados/tracado.json).
Fora fica à direita de quem anda. O miolo é um volume recuado 5 cm (o fundo das juntas) com saibro em cima.
"""
import math

import numpy as np
import shapely

from .base import Malha, comprimentos, ruido3

PEDRA, JUNTA, SAIBRO, CANTARIA = 0, 1, 2, 3
MATERIAIS = ["pedra", "junta", "adarve", "cantaria"]
RECUO = 0.05


def niveis(z0, z1, ancora, semente):
    """Cotas das fiadas, com uma delas exatamente em `ancora` (um patamar medido)."""
    r = np.random.default_rng(semente)
    cima, baixo = [ancora], []
    while cima[-1] < z1:
        cima.append(cima[-1] + r.uniform(0.34, 0.45))
    z = ancora
    while z > z0:
        z -= r.uniform(0.34, 0.46)
        baixo.append(z)
    return np.array(baixo[::-1] + cima)


class Face:
    """Uma face de um muro: linha em planta (fora à direita), com arestas vivas onde ela dobra mais de 25 graus."""

    def __init__(self, pts):
        self.p = np.asarray(pts, float)
        self.s = comprimentos(self.p)
        d = np.diff(self.p, axis=0)
        L = np.linalg.norm(d, axis=1)
        self.ok = L > 1e-6
        self.t = d / np.maximum(L, 1e-9)[:, None]
        self.cantos = []
        ult = None
        for i in range(len(d)):
            if not self.ok[i]:
                continue
            if ult is not None and self.t[ult] @ self.t[i] < math.cos(math.radians(25)):
                self.cantos.append(float(self.s[i]))
            ult = i

    def xy(self, s):
        return np.array([np.interp(s, self.s, self.p[:, 0]), np.interp(s, self.s, self.p[:, 1])])

    def quadro(self, s0, s1):
        """Origem, direção e normal (para fora) da corda entre s0 e s1."""
        a, b = self.xy(s0 + 1e-4), self.xy(s1 - 1e-4)
        t = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        return a, b, np.array([t[1], -t[0]])


def tom_pedra(r):
    """Tom de cada silhar: cinzento-quente, com alguns mais rosados, mais escuros ou esverdeados (foto 30)."""
    b = np.array([(1.0, 0.99, 0.96), (1.03, 0.98, 0.92), (0.93, 0.95, 0.90), (0.98, 0.98, 0.99)][r.choice(4, p=[0.45, 0.25, 0.15, 0.15])])
    return tuple(b * r.normal(0.98, 0.075))


def pedra(m, r, face, pol, fundo=0.08, tampo=False, saliencia=None, mat=PEDRA, vivo=(False, False), chanfro=0.024,
          quadro=None, tom=None, rodar=True):
    """Um silhar a partir do contorno (s, z) na face. fundo: quanto entra no muro; tampo: a cara de cima vê-se.
    vivo: o lado de s menor / maior é a aresta de um cunhal (sem junta nem chanfro)."""
    if pol.is_empty or pol.area < 0.012:
        return
    c = np.array(shapely.geometry.polygon.orient(pol, 1.0).exterior.coords)[:-1]
    s0, s1 = c[:, 0].min(), c[:, 0].max()
    z0, z1 = c[:, 1].min(), c[:, 1].max()
    a, b, n = quadro or face.quadro(s0, s1)
    e = r.uniform(-0.012, 0.03) if saliencia is None else saliencia
    lado0 = np.isclose(c[:, 0], s0) if vivo[0] else np.zeros(len(c), bool)
    lado1 = np.isclose(c[:, 0], s1) if vivo[1] else np.zeros(len(c), bool)
    # encolher para a junta e cortar os cantos (arestas gastas)
    cen = c.mean(0)
    g = []
    k = len(c)
    corte = min(0.045, 0.20 * min(s1 - s0, z1 - z0))
    for i in range(k):
        p, pa, pb = c[i], c[i - 1], c[(i + 1) % k]
        la, lb = np.linalg.norm(pa - p), np.linalg.norm(pb - p)
        ua, ub = (pa - p) / max(la, 1e-9), (pb - p) / max(lb, 1e-9)
        reto = abs(ua @ ub + 1) < 0.15
        if reto or lado0[i] or lado1[i] or min(la, lb) < 2.2 * corte:
            g.append((p, lado0[i], lado1[i]))
        else:
            q = corte * r.uniform(0.5, 1.25)
            g += [(p + ua * q, False, False), (p + ub * q, False, False)]
    P = np.array([q[0] for q in g])
    lado0, lado1 = np.array([q[1] for q in g], bool), np.array([q[2] for q in g], bool)
    viva = lado0 | lado1
    dir_ = cen - P
    meia = np.array([s1 - s0, z1 - z0]) / 2
    J = 0.005
    jit = r.normal(0, 0.006, P.shape)
    tras = P + np.sign(dir_) * np.minimum(np.abs(dir_), J) + jit
    f_ = 1 - np.minimum(chanfro * r.uniform(0.8, 1.3), 0.3 * meia.min()) / meia
    frente = cen + (P - cen) * f_ + jit
    if vivo[0]:
        frente[lado0, 0] = tras[lado0, 0] = s0
    if vivo[1]:
        frente[lado1, 0] = tras[lado1, 0] = s1
    L = max(s1 - s0, 1e-6)
    inc = r.normal(0, 0.006, 2)  # caras um pouco desencontradas

    def mundo(q, d):
        f = ((q[:, 0] - s0) / L)[:, None]
        xy = a + (b - a) * f + n * np.broadcast_to(np.asarray(d, float), len(q))[:, None]
        return np.column_stack([xy, q[:, 1]])
    ef = e + inc[0] * (frente[:, 0] - cen[0]) / meia[0] + inc[1] * (frente[:, 1] - cen[1]) / meia[1]
    ef = np.where(viva, 0.0, ef)
    A = mundo(frente, ef)
    B = mundo(tras, np.where(viva, 0.0, min(e, 0.0) - 0.035))
    t = tom or tom_pedra(r)
    k = len(P)
    F = [tuple(range(k))] + [(k + i, k + (i + 1) % k, (i + 1) % k, i) for i in range(k)]
    if tampo or fundo > 0.1:
        C = mundo(tras, -fundo * np.ones(k))
        if tampo:  # a cara de cima não é um plano perfeito
            alto = tras[:, 1] > cen[1]
            C[alto, 2] += r.normal(-0.01, 0.015)
        F += [(2 * k + i, 2 * k + (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)]
        F += [tuple(range(3 * k - 1, 2 * k - 1, -1))]
        m.solido(np.vstack([A, B, C]), F, mat, t)
    else:
        C = mundo(tras, -np.full(k, RECUO + 0.02))
        F += [(2 * k + i, 2 * k + (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)]
        m.solido(np.vstack([A, B, C]), F, mat, t)


def intervalos(mask, s):
    """Troços [s_i, s_f] onde a máscara por intervalo de estação é verdadeira."""
    out, ini = [], None
    for i, v in enumerate(mask):
        if v and ini is None:
            ini = i
        if not v and ini is not None:
            out.append((s[ini], s[i]))
            ini = None
    if ini is not None:
        out.append((s[ini], s[len(mask)]))
    return out


def _onda(s, k):
    return 0.075 * (float(ruido3(s, k * 3.7, 0.0, 1.3, 919)) - 0.5)


def aparelhar(m, r, face, zk, topo_k, chao, vaos=(), comp=(0.42, 1.02), pontas=(False, False), fundo_coroa=(0.35, 0.62),
              falta=0.0, mat=PEDRA, base=0):
    """Enche uma face de silhares. topo_k: índice da última cota (em zk) em cada intervalo entre estações da face;
    chao: função (x, y) -> cota do chão à frente da face; vaos: polígonos (s, z) a deixar livres."""
    s = face.s
    livre = shapely.union_all(list(vaos)) if len(vaos) else None
    cantos = np.array(face.cantos)
    for k in range(base, len(zk) - 1):
        ativo = topo_k > k
        coroa = topo_k == k + 1
        for a, b in intervalos(ativo, s):
            quebras = [a] + [c for c in cantos if a + 0.05 < c < b - 0.05] + [b]
            for u, v in zip(quebras[:-1], quebras[1:]):
                if v - u < 0.08:
                    continue
                n = max(1, int(round((v - u) / r.uniform(0.58, 0.76))))
                l_ = r.uniform(comp[0], comp[1], n)
                l_ *= (v - u) / l_.sum()
                q = np.concatenate([[u], u + np.cumsum(l_)])
                for i in range(n):
                    s0, s1 = q[i], q[i + 1]
                    meio = (s0 + s1) / 2
                    p, _, nn = face.quadro(s0, s1)
                    pm = face.xy(meio) + nn * 0.12
                    if zk[k + 1] < chao(*pm) - 0.30 and zk[k + 1] < chao(*(face.xy(s0 + .02) + nn * .12)) - 0.30 \
                            and zk[k + 1] < chao(*(face.xy(s1 - .02) + nn * .12)) - 0.30:
                        continue
                    ic = min(max(np.searchsorted(s, meio) - 1, 0), len(topo_k) - 1)
                    tampo = bool(coroa[ic])
                    if tampo and falta and r.random() < falta:
                        continue
                    # as fiadas ondulam uns centímetros, iguais para as pedras vizinhas
                    z0, z1 = zk[k], zk[k + 1]
                    dz = np.array([_onda(s0, k), _onda(s1, k), _onda(s1, k + 1), _onda(s0, k + 1)]) + r.normal(0, 0.005, 4)
                    pol = shapely.Polygon([(s0, z0 + dz[0]), (s1, z0 + dz[1]), (s1, z1 + dz[2] + (r.normal(0, .02) if tampo else 0)),
                                           (s0, z1 + dz[3] + (r.normal(0, .02) if tampo else 0))])
                    vivo = (any(abs(s0 - c) < 1e-6 for c in cantos) or (pontas[0] and s0 == s[0]),
                            any(abs(s1 - c) < 1e-6 for c in cantos) or (pontas[1] and s1 == s[-1]))
                    fundo = r.uniform(*fundo_coroa) if tampo else 0.08
                    partes = [pol]
                    if livre is not None and livre.intersects(pol):
                        partes = [g.simplify(0.015) for g in shapely.get_parts(pol.difference(livre)) if g.geom_type == "Polygon"]
                        partes = [g for g in partes if g.area > 0.018]
                        vivo = (False, False)
                    for g in partes:
                        pedra(m, r, face, g, fundo, tampo, vivo=vivo, mat=mat)


def quantizar(topo, zk, minimo=3):
    """Índice da fiada de topo em cada intervalo, sem dentes mais curtos do que `minimo` intervalos."""
    t = (topo[:-1] + topo[1:]) / 2
    k = np.array([int(np.argmin(np.abs(zk - v))) for v in t])
    for _ in range(4):
        i = 0
        while i < len(k):
            j = i
            while j < len(k) and k[j] == k[i]:
                j += 1
            if j - i < minimo and 0 < i and j < len(k):
                k[i:j] = k[i - 1] if abs(k[i - 1] - k[i]) <= abs(k[j] - k[i]) else k[j]
            i = j
    return k


def estacoes(tab, passo=0.55):
    """tab: [(xe, ye, xi, yi, topo)] -> estações densas; repete a cota do troço (sem rampas) entre pontos dados."""
    tab = np.asarray(tab, float)
    out = []
    for a, b in zip(tab[:-1], tab[1:]):
        n = max(1, int(math.ceil(max(np.linalg.norm(b[:2] - a[:2]), np.linalg.norm(b[2:4] - a[2:4])) / passo)))
        out += [a + (b - a) * i / n for i in range(n)]
    return np.array(out + [tab[-1]])


class Pano:
    """Muro completo. tab: estações (fora x, y, dentro x, y, topo). portas: dicionários com 'face', 'vao', 'aro'."""

    def __init__(self, tab, chao, zk, semente, pontas=(True, True), minimo=3, base_z=None, falta=0.0, lajes=0.9, passo=0.55):
        self.e = estacoes(tab, passo)
        self.fora, self.dentro = Face(self.e[:, :2]), Face(self.e[:, 2:4][::1])
        self.zk, self.chao, self.r = zk, chao, np.random.default_rng(semente)
        self.k = quantizar(self.e[:, 4], zk, minimo)
        self.pontas, self.falta, self.lajes, self.base_z = pontas, falta, lajes, base_z
        self.vaos_f, self.vaos_d = [], []   # contornos dos vãos (s, z) em cada face
        self.aros_f, self.aros_d = [], []   # contornos com as aduelas

    def topo_em(self, s, face="fora"):
        f = self.fora if face == "fora" else self.dentro
        i = min(max(np.searchsorted(f.s, s) - 1, 0), len(self.k) - 1)
        return self.zk[self.k[i]]

    def construir(self, m):
        e, zk, k, r = self.e, self.zk, self.k, self.r
        # a face de dentro corre ao contrário, para o "fora" dela ficar também à direita
        dentro = Face(e[::-1, 2:4])
        L = dentro.s[-1]
        vira = lambda g: shapely.transform(g, lambda c: np.column_stack([L - c[:, 0], c[:, 1]]))
        n = len(e)
        base = 0
        if self.base_z is not None:
            base = int(np.argmin(np.abs(zk - self.base_z)))
        aparelhar(m, r, self.fora, zk, k, self.chao, self.aros_f, pontas=self.pontas, falta=0.0 if self.falta < 0 else self.falta, base=base)
        aparelhar(m, r, dentro, zk, k[::-1], self.chao, [vira(g) for g in self.aros_d], pontas=self.pontas[::-1],
                  falta=abs(self.falta), base=base)
        # miolo: planos das juntas, recuados, e o topo de saibro por patamares
        fr, dr = self._recuar(self.fora, +1), self._recuar(self.dentro, -1)
        pf = np.array([self.chao(*q) for q in self.fora.p])
        pd = np.array([self.chao(*q) for q in self.dentro.p])
        vf = shapely.union_all(self.vaos_f) if self.vaos_f else None
        vd = shapely.union_all(self.vaos_d) if self.vaos_d else None
        for i in range(n - 1):
            z1 = zk[k[i]] - 0.035
            zb = zk[base] if self.base_z is not None else None
            for face, rec, pe, v, sinal in ((self.fora, fr, pf, vf, 1), (self.dentro, dr, pd, vd, -1)):
                s0, s1 = face.s[i], face.s[i + 1]
                if s1 - s0 < 1e-4:
                    continue
                z0 = zb if zb is not None else min(pe[i], pe[i + 1]) - 1.2
                if z0 >= z1:
                    continue
                g = shapely.box(s0, z0, s1, z1)
                g = g.difference(v) if v is not None and v.intersects(g) else g
                for q in shapely.get_parts(g):
                    if q.geom_type != "Polygon" or q.area < 1e-4:
                        continue
                    c = np.array(shapely.geometry.polygon.orient(q, 1.0).exterior.coords)[:-1]
                    f = ((c[:, 0] - s0) / (s1 - s0))[:, None]
                    P = np.column_stack([rec[i] + (rec[i + 1] - rec[i]) * f, c[:, 1]])
                    m.face(P if sinal > 0 else P[::-1], JUNTA, (0.9,) * 3)
            m.face([(*fr[i], z1), (*fr[i + 1], z1), (*dr[i + 1], z1), (*dr[i], z1)], SAIBRO)
            if i and k[i] != k[i - 1]:  # espelho do degrau: uma fiada atravessada
                self._travessa(m, i, min(k[i], k[i - 1]), max(k[i], k[i - 1]), sobe=k[i] > k[i - 1])
        for ponta, i in ((0, 0), (1, n - 1)):
            if self.pontas[ponta]:
                self._travessa(m, i, base, k[0 if ponta == 0 else -1], sobe=ponta == 0, ponta=True)
        self._lajes(m, fr, dr)
        return m

    def _recuar(self, face, sinal):
        p = face.p
        out = []
        for i in range(len(p)):
            ts = [face.t[j] for j in (i - 1, i) if 0 <= j < len(face.t) and face.ok[j]]
            # em pontos repetidos (canto da outra face) procura o troço válido mais próximo
            if not ts:
                j = min((abs(j - i), j) for j in range(len(face.t)) if face.ok[j])[1]
                ts = [face.t[j]]
            t0, t1 = ts[0], ts[-1]
            n0, n1 = np.array([t0[1], -t0[0]]), np.array([t1[1], -t1[0]])
            b = n0 + n1
            b = b / max(b @ b / 2, 0.35)
            out.append(p[i] - sinal * b * RECUO)
        return np.array(out)

    def _travessa(self, m, i, k0, k1, sobe, ponta=False):
        a, b = self.e[i, :2], self.e[i, 2:4]
        if np.linalg.norm(a - b) < 0.15 or k1 <= k0:
            return
        # a face olha para o lado mais baixo; "fora à direita" dela
        f = Face([b, a] if sobe else [a, b])
        chao = self.chao if ponta else (lambda x, y: -1e9)
        aparelhar(m, self.r, f, self.zk, np.array([k1]), chao, base=k0, fundo_coroa=(0.3, 0.5),
                  pontas=(ponta, ponta))
        t, q = f.t[0], np.array([f.t[0][1], -f.t[0][0]])
        z0 = self.zk[k0] - 0.1
        if ponta and self.base_z is None:
            z0 = min(self.chao(*a), self.chao(*b)) - 1.2
        P = [f.p[0] - q * RECUO + t * RECUO, f.p[1] - q * RECUO - t * RECUO]
        z1 = self.zk[k1] - 0.035
        if z0 < z1:
            m.face([(*P[0], z0), (*P[1], z0), (*P[1], z1), (*P[0], z1)], JUNTA, (0.9,) * 3)

    def _lajes(self, m, fr, dr):
        """Lajes rasas e irregulares à cota do saibro, no meio do coroamento (fotos 02, 31, 68, 71)."""
        r = self.r
        for i in range(len(fr) - 1):
            A = shapely.Polygon([fr[i], fr[i + 1], dr[i + 1], dr[i]]).area
            larg = np.linalg.norm(fr[i] - dr[i])
            for _ in range(r.poisson(self.lajes * A)):
                u, v = r.uniform(0, 1), r.uniform(0.18, 0.82)
                p = (fr[i] * (1 - u) + fr[i + 1] * u) * (1 - v) + (dr[i] * (1 - u) + dr[i + 1] * u) * v
                raio = min(r.uniform(0.16, 0.42), 0.4 * larg)
                k_ = r.integers(5, 8)
                an = np.sort(r.uniform(0, 2 * np.pi / k_ * 0.6, k_) + np.arange(k_) * 2 * np.pi / k_)
                al, rot = r.uniform(0.6, 1.0), r.uniform(0, np.pi)
                q = np.column_stack([np.cos(an), al * np.sin(an)]) * raio
                q = q @ np.array([[np.cos(rot), np.sin(rot)], [-np.sin(rot), np.cos(rot)]]) + p
                z = self.zk[self.k[i]] - 0.035
                h = r.uniform(0.02, 0.075) + r.normal(0, 0.008, k_)
                V = np.vstack([np.column_stack([q, np.full(k_, z - 0.05)]), np.column_stack([p + (q - p) * 0.9, z + h])])
                m.solido(V, [(a, (a + 1) % k_, k_ + (a + 1) % k_, k_ + a) for a in range(k_)] + [tuple(range(k_, 2 * k_))], PEDRA, tom_pedra(r))
