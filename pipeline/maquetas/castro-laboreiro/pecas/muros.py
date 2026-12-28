"""Muros de Castro Laboreiro, pedra a pedra: cada silhar das faces é um volume próprio, em fiadas horizontais de
0,34 a 0,46 m, e o coroamento sai em degraus do tamanho das fiadas, como nas fotografias 30, 35, 37, 59 e 71.

Um pano define-se por estações: borda de fora, borda de dentro e topo (tabelas da fotogrametria, dados/tracado.json).
Fora fica à direita de quem anda. O miolo é um volume recuado 5 cm (o fundo das juntas) com saibro em cima.
"""
import math

import numpy as np
import shapely
import shapely.ops

from .base import Malha, comprimentos, fbm3, ruido3
from .materiais import COR_RONDA, MEDIA_SAIBRO

PEDRA, JUNTA, SAIBRO, CANTARIA = 0, 1, 2, 3
MATERIAIS = ["pedra", "junta", "adarve", "cantaria"]
RECUO = 0.05
SAIBRO_ABAIXO = 0.04   # o saibro fica 4 cm abaixo da cara das pedras do coroamento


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
    """Tom de cada silhar: cinzento-quente, com alguns rosados, castanhos, mais escuros ou esverdeados (fotos 30 e 36)."""
    b = np.array([(1.0, 0.985, 0.955), (1.04, 0.985, 0.92), (0.94, 0.95, 0.90), (0.98, 0.98, 0.985), (0.96, 0.91, 0.85)][r.choice(5, p=[0.42, 0.24, 0.13, 0.13, 0.08])])
    return tuple(b * np.clip(r.normal(0.99, 0.07), 0.80, 1.16))


def pedra(m, r, face, pol, fundo=0.08, tampo=False, saliencia=None, mat=PEDRA, vivo=(False, False), chanfro=None,
          quadro=None, tom=None, tosco=1.0):
    """Um silhar a partir do contorno (s, z) na face. fundo: quanto entra no muro; tampo: a cara de cima vê-se.
    vivo: o lado de s menor / maior é a aresta de um cunhal (sem junta nem chanfro). tosco: cantos mais comidos."""
    if pol.is_empty or pol.area < 0.008:
        return
    c = np.array(shapely.geometry.polygon.orient(pol, 1.0).exterior.coords)[:-1]
    s0, s1 = c[:, 0].min(), c[:, 0].max()
    z0, z1 = c[:, 1].min(), c[:, 1].max()
    a, b, n = quadro or face.quadro(s0, s1)
    e = r.uniform(-0.015, 0.03) if saliencia is None else saliencia
    chanfro = chanfro or (0.018 if tampo else 0.010)
    lado0 = np.isclose(c[:, 0], s0) if vivo[0] else np.zeros(len(c), bool)
    lado1 = np.isclose(c[:, 0], s1) if vivo[1] else np.zeros(len(c), bool)
    # cortar os cantos (arestas gastas), cada um à sua maneira
    cen = c.mean(0)
    g = []
    k = len(c)
    corte = min(0.036 * tosco, 0.22 * min(s1 - s0, z1 - z0))
    for i in range(k):
        p, pa, pb = c[i], c[i - 1], c[(i + 1) % k]
        la, lb = np.linalg.norm(pa - p), np.linalg.norm(pb - p)
        ua, ub = (pa - p) / max(la, 1e-9), (pb - p) / max(lb, 1e-9)
        reto = abs(ua @ ub + 1) < 0.15
        if reto or lado0[i] or lado1[i] or min(la, lb) < 2.2 * corte:
            g.append((p, lado0[i], lado1[i]))
        else:
            q0, q1 = corte * r.uniform(0.45, 1.35, 2)
            g += [(p + ua * q0, False, False), (p + ub * q1, False, False)]
    P = np.array([q[0] for q in g])
    lado0, lado1 = np.array([q[1] for q in g], bool), np.array([q[2] for q in g], bool)
    viva = lado0 | lado1
    dir_ = cen - P
    meia = np.array([s1 - s0, z1 - z0]) / 2
    jit = r.normal(0, 0.006, P.shape)
    tras = P + np.sign(dir_) * np.minimum(np.abs(dir_), 0.004) + jit
    f_ = 1 - np.minimum(chanfro * r.uniform(0.7, 1.5), 0.3 * meia.min()) / meia
    frente = cen + (P - cen) * f_ + jit
    if vivo[0]:
        frente[lado0, 0] = tras[lado0, 0] = s0
    if vivo[1]:
        frente[lado1, 0] = tras[lado1, 0] = s1
    L = max(s1 - s0, 1e-6)
    inc = r.normal(0, 0.008, 2)  # caras um pouco desencontradas

    def mundo(q, d):
        f = ((q[:, 0] - s0) / L)[:, None]
        xy = a + (b - a) * f + n * np.broadcast_to(np.asarray(d, float), len(q))[:, None]
        return np.column_stack([xy, q[:, 1]])
    ef = e + inc[0] * (frente[:, 0] - cen[0]) / meia[0] + inc[1] * (frente[:, 1] - cen[1]) / meia[1]
    ef = np.where(viva, 0.0, ef)
    A = mundo(frente, ef)
    t = tom or tom_pedra(r)
    k = len(P)
    bojo = 0.006 + r.uniform(0.0, 0.020)          # a cara incha um pouco para o meio
    M = mundo((cen + r.normal(0, 0.12, 2) * meia)[None], [ef.mean() + bojo])
    u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
    fora_ = (P - cen) / meia
    fora_[viva, 0] = 0.0                          # no cunhal a aresta fica viva para o lado
    fora_ = fora_ / np.maximum(np.linalg.norm(fora_, axis=1), 1e-6)[:, None]
    lat = np.column_stack([fora_[:, :1] * u, fora_[:, 1]])
    n3 = np.array([*n, 0.0])
    Na = n3 + 0.42 * lat
    cara = [(i, (i + 1) % k, 2 * k) for i in range(k)]
    if not (tampo or fundo > 0.1):
        # um só tronco de pirâmide até ao fundo da junta, com as normais boleadas na aresta
        B = mundo(tras, np.where(viva, 0.0, -(RECUO + 0.015)))
        F = cara + [(k + i, k + (i + 1) % k, (i + 1) % k, i) for i in range(k) if not (viva[i] and viva[(i + 1) % k])]
        N = np.vstack([Na, 0.45 * n3 + lat, n3[None]])
        m.solido(np.vstack([A, B, M]), F, mat, t, N)
        return
    B = mundo(tras, np.where(viva, 0.0, min(e, 0.0) - 0.03))
    C = mundo(tras, -fundo * np.ones(k) + r.normal(0, min(0.05, 0.12 * fundo), k))
    if tampo:  # a cara de cima não é um plano perfeito e o bordo de dentro entra no saibro de maneira desigual (foto 23)
        alto = tras[:, 1] > cen[1]
        C[alto, 2] += r.normal(-0.008, 0.008)   # a mesma cota para todos: torcidas, as caras ficavam pretas
        if fundo > 0.2:
            # função contínua da posição ao longo da pedra: com um sorteio por vértice os cantos trocavam de ordem e abriam furos
            f = (tras[:, 0] - cen[0]) / meia[0]
            d_ = r.normal(0, 0.07) + r.normal(0, 0.09) * f + r.normal(0, 0.07) * (1 - f ** 2)
            C[:, :2] += n * np.clip(d_, -0.18, 0.12)[:, None] + u * (-abs(r.normal(0, 0.03)) * f * meia[0])[:, None]
    F = [tuple(range(k))] + [(k + i, k + (i + 1) % k, (i + 1) % k, i) for i in range(k)]
    F += [(2 * k + i, 2 * k + (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)]
    F += [tuple(range(3 * k - 1, 2 * k - 1, -1))]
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
    """As fiadas não são direitas: ondulam até 6 cm, igual para as pedras vizinhas."""
    return 0.12 * (float(ruido3(s, k * 3.7, 0.0, 2.6, 919)) - 0.5)


def aparelhar(m, r, face, zk, topo_k, chao, vaos=(), comp=(0.40, 1.02), pontas=(False, False), fundo_coroa=(0.30, 0.72),
              falta=0.0, mat=PEDRA, base=0, miudo=False, rampa=None):
    """Enche uma face de silhares. topo_k: índice da última cota (em zk) em cada intervalo entre estações da face;
    chao: função (x, y) -> cota do chão à frente da face; vaos: polígonos (s, z) a deixar livres. Há pedras altas que
    apanham duas fiadas e fiadas partidas em duas pedras baixas; miudo: pedra miúda e irregular (pano N).
    rampa: cota do topo nas duas pontas de cada intervalo; as pedras do coroamento acompanham-na."""
    s = face.s
    livre = shapely.union_all(list(vaos)) if len(vaos) else None
    cantos = np.array(face.cantos)
    if miudo:
        comp = (0.20, 0.62)
    media = (0.33, 0.46) if miudo else (0.53, 0.70)
    p_alta, p_baixa = (0.10, 0.34) if miudo else (0.05, 0.015)
    ocupado = {}                                   # fiada -> troços já tapados por uma pedra alta da fiada de baixo
    for k in range(base, len(zk) - 1):
        ativo = topo_k > k
        coroa = topo_k == k + 1
        for a, b in intervalos(ativo, s):
            quebras = [a] + [c for c in cantos if a + 0.05 < c < b - 0.05] + [b]
            livres = []
            for u, v in zip(quebras[:-1], quebras[1:]):
                x = u
                for o0, o1 in sorted(ocupado.get(k, [])):
                    if o1 <= u or o0 >= v:
                        continue
                    if o0 - x > 0.05:
                        livres.append((x, o0))
                    x = max(x, o1)
                if v - x > 0.05:
                    livres.append((x, v))
            for u, v in livres:
                n = max(1, int(round((v - u) / r.uniform(*media))))
                l_ = r.uniform(comp[0], comp[1], n) ** 1.1
                l_ *= (v - u) / l_.sum()
                q = np.concatenate([[u], u + np.cumsum(l_)])
                q[-1] = v
                tl = np.where((np.arange(n + 1) == 0) | (np.arange(n + 1) == n), 0.0, r.normal(0, 0.030 if miudo else 0.014, n + 1))
                altas = []
                for i in range(n):
                    s0, s1 = q[i], q[i + 1]
                    meio = (s0 + s1) / 2
                    p, _, nn = face.quadro(s0, s1)
                    pm = face.xy(meio) + nn * 0.12
                    if zk[k + 1] < chao(*pm) - 0.30 and zk[k + 1] < chao(*(face.xy(s0 + .02) + nn * .12)) - 0.30 \
                            and zk[k + 1] < chao(*(face.xy(s1 - .02) + nn * .12)) - 0.30:
                        continue
                    ic = min(max(np.searchsorted(s, meio) - 1, 0), len(topo_k) - 1)
                    i0, i1 = max(np.searchsorted(s, s0 - 0.05) - 1, 0), min(np.searchsorted(s, s1 + 0.05), len(topo_k))
                    tampo = bool(coroa[ic])
                    if tampo and falta and r.random() < falta:
                        continue
                    alta = not tampo and k + 2 < len(zk) and 0.28 < s1 - s0 < 0.85 and topo_k[i0:i1].min() > k + 2 and r.random() < p_alta \
                        and not any(o0 - 0.12 < s1 and o1 + 0.12 > s0 for o0, o1 in ocupado.get(k + 1, [])) \
                        and not any(s0 - 0.1 < c < s1 + 0.1 for c in cantos) and zk[k + 2] - zk[k] < 1.0
                    # os vãos cortam as pedras em volta: ali não há pedras altas
                    if alta and livre is not None and livre.buffer(0.3).intersects(shapely.box(s0, zk[k], s1, zk[k + 2])):
                        alta = False
                    k1 = k + 2 if alta else k + 1
                    if alta:
                        altas.append((s0, s1))
                        ocupado.setdefault(k + 1, []).append((s0, s1))
                        tl[i] = tl[i + 1] = 0.0
                    z0, z1 = zk[k], zk[k1]
                    f1 = 0.3 if tampo else 1.0
                    dz = np.array([_onda(s0, k), _onda(s1, k), f1 * _onda(s1, k1), f1 * _onda(s0, k1)]) + r.normal(0, 0.005, 4)
                    cima = np.clip(r.normal(0, .018, 2), -.03, .035) if tampo else (0.0, 0.0)
                    b0, b1, c1, c0 = s0 - tl[i], s1 - tl[i + 1], s1 + tl[i + 1], s0 + tl[i]
                    zt0 = zt1 = z1
                    if tampo and rampa is not None:
                        # as pontas que entram no patamar vizinho ficam com a cota da borda do seu
                        ia = ib = ic
                        while ia > 0 and coroa[ia - 1]:
                            ia -= 1
                        while ib + 1 < len(coroa) and coroa[ib + 1]:
                            ib += 1
                        zt0, zt1 = (_na_rampa(s, rampa, min(max(x, s[ia] + 1e-3), s[ib + 1] - 1e-3)) for x in (s0, s1))
                    pol = shapely.Polygon([(b0, z0 + dz[0]), (b1, z0 + dz[1]), (c1, max(zt1 + dz[2] + cima[0], z0 + dz[1] + 0.07)),
                                           (c0, max(zt0 + dz[3] + cima[1], z0 + dz[0] + 0.07))])   # a cunha nunca se vira do avesso
                    vivo = (any(abs(s0 - c) < 1e-6 for c in cantos) or (pontas[0] and s0 == s[0]),
                            any(abs(s1 - c) < 1e-6 for c in cantos) or (pontas[1] and s1 == s[-1]))
                    fundo = r.uniform(*fundo_coroa) if tampo else 0.08
                    partes = [pol]
                    if not tampo and not alta and z1 - z0 > 0.33 and r.random() < p_baixa and not any(vivo):
                        # duas pedras baixas em vez de uma
                        zm = z0 + (z1 - z0) * r.uniform(0.36, 0.64)
                        corte = shapely.LineString([(b0 - 1, zm + r.normal(0, .02)), (b1 + 1, zm + r.normal(0, .02))])
                        partes = [g for g in shapely.get_parts(shapely.ops.split(pol, corte)) if g.geom_type == "Polygon"]
                    if livre is not None and livre.intersects(pol):
                        partes = [g.simplify(0.015) for g in shapely.get_parts(pol.difference(livre)) if g.geom_type == "Polygon"]
                        partes = [g for g in partes if g.area > 0.018]
                        vivo = (False, False)
                    for g in partes:
                        pedra(m, r, face, g, fundo, tampo, vivo=vivo, mat=mat, tosco=1.35 if miudo else 1.0)


def _na_rampa(s, rampa, x):
    i = min(max(int(np.searchsorted(s, x)) - 1, 0), len(rampa) - 1)
    f = min(max((x - s[i]) / max(s[i + 1] - s[i], 1e-9), 0.0), 1.0)
    return float(rampa[i, 0] * (1 - f) + rampa[i, 1] * f)


def rampas(k, zk, s, larg, minimo=0.9, maximo=4.0):
    """Coroamento em declive suave (fotos 02, 23, 68 e 71: o caminho de ronda é quase contínuo). Cada desnível de uma
    fiada desfaz-se dentro do patamar mais alto, ao longo de `minimo` a `maximo` metros; se não há comprimento fica degrau.
    Devolve as cotas nas duas pontas de cada intervalo e os degraus que ficam."""
    z = np.column_stack([zk[k], zk[k]]).astype(float)
    troco = [0, *(np.flatnonzero(np.diff(k)) + 1), len(k)]
    vivos = {i for i in troco[1:-1]}
    for a, b in zip(troco[:-1], troco[1:]):
        L = s[b] - s[a]
        baixo0, baixo1 = a > 0 and k[a - 1] == k[a] - 1, b < len(k) and k[b] == k[a] - 1
        alcance = min(maximo, L * (0.42 if baixo0 and baixo1 else 1.0))
        # onde o muro muda de largura de repente (canto nordeste) o topo fica de nível
        if alcance < minimo or np.abs(np.diff(larg[a:b + 1])).max() > 0.3:
            continue
        for ha, borda, sent in ((baixo0, a, 1), (baixo1, b, -1)):
            if not ha:
                continue
            vivos.discard(borda)
            z0 = zk[k[a] - 1]
            for i in range(a, b):
                for j in (0, 1):
                    d = sent * (s[i + j] - s[borda])
                    z[i, j] = min(z[i, j], z0 + (zk[k[a]] - z0) * min(d / alcance, 1.0))
    return z, vivos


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


def suavizar_degraus(k):
    """Um desnível de duas ou mais fiadas desce uma de cada vez: patamares de um intervalo do lado mais alto."""
    k = k.copy()
    for _ in range(6):
        for i in range(1, len(k)):
            if k[i] > k[i - 1] + 1:
                k[i] = k[i - 1] + 1
        for i in range(len(k) - 2, -1, -1):
            if k[i] > k[i + 1] + 1:
                k[i] = k[i + 1] + 1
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

    def __init__(self, tab, chao, zk, semente, pontas=(True, True), minimo=3, base_z=None, falta=0.0, lajes=0.55, passo=0.55, miudo=False,
                 degraus=False):
        self.e = estacoes(tab, passo)
        self.fora, self.dentro = Face(self.e[:, :2]), Face(self.e[:, 2:4][::1])
        self.zk, self.chao, self.r = zk, chao, np.random.default_rng(semente)
        # com rampas o topo médio fica meia fiada abaixo do patamar: compensa-se antes de escolher a fiada
        topo = self.e[:, 4]
        if degraus:
            s_ = self.fora.s
            decl = np.abs(np.interp(s_ + 1.5, s_, topo) - np.interp(s_ - 1.5, s_, topo)) / 3.0
            topo = topo + 0.18 * np.clip(decl / 0.08, 0, 1)
        self.k = quantizar(topo, zk, minimo)
        self.z = np.column_stack([zk[self.k], zk[self.k]])
        self.vivos = set(np.flatnonzero(np.diff(self.k)) + 1)
        if degraus:
            self.k = suavizar_degraus(self.k)
            # onde o muro estreita de repente (canto nordeste) o patamar largo acaba de nível e o degrau é só do muro estreito
            for i in range(1, len(self.k)):
                if abs(np.diff(np.linalg.norm(self.e[i:i + 2, :2] - self.e[i:i + 2, 2:4], axis=1))[0]) > 0.3:
                    self.k[i] = self.k[i - 1]
            self.z, self.vivos = rampas(self.k, zk, (self.fora.s + self.dentro.s) / 2, np.linalg.norm(self.e[:, :2] - self.e[:, 2:4], axis=1))
        self.miudo = miudo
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
        aparelhar(m, r, self.fora, zk, k, self.chao, self.aros_f, pontas=self.pontas, falta=0.0 if self.falta < 0 else self.falta, base=base,
                  miudo=self.miudo, rampa=self.z)
        aparelhar(m, r, dentro, zk, k[::-1], self.chao, [vira(g) for g in self.aros_d], pontas=self.pontas[::-1],
                  falta=abs(self.falta), base=base, miudo=self.miudo, rampa=self.z[::-1, ::-1])
        # miolo: planos das juntas, recuados, e o topo de saibro por patamares
        fr, dr = self._recuar(self.fora, +1), self._recuar(self.dentro, -1)
        pf = np.array([self.chao(*q) for q in self.fora.p])
        pd = np.array([self.chao(*q) for q in self.dentro.p])
        vf = shapely.union_all(self.vaos_f) if self.vaos_f else None
        vd = shapely.union_all(self.vaos_d) if self.vaos_d else None
        for i in range(n - 1):
            za, zd = self.z[i] - SAIBRO_ABAIXO
            zb = zk[base] if self.base_z is not None else None
            for face, rec, pe, v, sinal in ((self.fora, fr, pf, vf, 1), (self.dentro, dr, pd, vd, -1)):
                s0, s1 = face.s[i], face.s[i + 1]
                if s1 - s0 < 1e-4:
                    continue
                z0 = zb if zb is not None else min(pe[i], pe[i + 1]) - 1.2
                if z0 >= min(za, zd):
                    continue
                g = shapely.Polygon([(s0, z0), (s1, z0), (s1, zd), (s0, za)])
                g = g.difference(v) if v is not None and v.intersects(g) else g
                for q in shapely.get_parts(g):
                    if q.geom_type != "Polygon" or q.area < 1e-4:
                        continue
                    c = np.array(shapely.geometry.polygon.orient(q, 1.0).exterior.coords)[:-1]
                    f = ((c[:, 0] - s0) / (s1 - s0))[:, None]
                    P = np.column_stack([rec[i] + (rec[i + 1] - rec[i]) * f, c[:, 1]])
                    m.face(P if sinal > 0 else P[::-1], JUNTA, (0.9,) * 3)
            q = [(*(fr[j] + (dr[j] - fr[j]) * f), za if j == i else zd) for j, f in ((i, -0.02), (i + 1, -0.02), (i + 1, 1.02), (i, 1.02))]
            m.face(q, SAIBRO, [self._tom_saibro(p) for p in q])   # patamar ou declive suave
            if i in self.vivos:  # espelho do degrau: uma fiada atravessada
                self._travessa(m, i, min(k[i], k[i - 1]), max(k[i], k[i - 1]), sobe=k[i] > k[i - 1])
        for ponta, i in ((0, 0), (1, n - 1)):
            if self.pontas[ponta]:
                self._travessa(m, i, base, k[0 if ponta == 0 else -1], sobe=ponta == 0, ponta=True)
        self._lajes(m, fr, dr)
        return m

    @staticmethod
    def _tom_saibro(p):
        q = 0.90 + 0.22 * float(fbm3(p[0], p[1], 0.0, 1.8, 555))
        return tuple(q * c / MEDIA_SAIBRO for c in COR_RONDA)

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
        zk = self.zk.copy()
        if not ponta:
            zk[k0] -= 0.12   # o pé do degrau entra no saibro do patamar de baixo
        aparelhar(m, self.r, f, zk, np.array([k1]), chao, base=k0, fundo_coroa=(0.25, 0.5),
                  pontas=(ponta, ponta), miudo=self.miudo)
        t, q = f.t[0], np.array([f.t[0][1], -f.t[0][0]])
        z0 = self.zk[k0] - 0.1
        if ponta and self.base_z is None:
            z0 = min(self.chao(*a), self.chao(*b)) - 1.2
        P = [f.p[0] - q * RECUO + t * RECUO, f.p[1] - q * RECUO - t * RECUO]
        z1 = self.zk[k1] - SAIBRO_ABAIXO
        if z0 < z1:
            m.face([(*P[0], z0), (*P[1], z0), (*P[1], z1), (*P[0], z1)], JUNTA, (0.9,) * 3)

    def _lajes(self, m, fr, dr):
        """Lajes rasas e irregulares assentes no saibro, quase todas encostadas às pedras dos bordos (fotos 23, 31, 68, 71):
        saem 1 a 5 cm, de cara horizontal e aresta gasta. Nenhuma passa de um patamar para o outro."""
        r = self.r
        troco = np.flatnonzero(np.diff(self.k, prepend=self.k[0] - 1))
        for a, b in zip(troco, [*troco[1:], len(self.k)]):
            pol = shapely.Polygon(np.vstack([fr[a:b + 1], dr[a:b + 1][::-1]])).buffer(0)
            larg = np.median(np.linalg.norm(fr[a:b + 1] - dr[a:b + 1], axis=1))
            livre = pol.buffer(-0.07)
            postas = []
            for _ in range(r.poisson(self.lajes * pol.area)):
                i = int(r.integers(a, b))
                u = r.uniform(0, 1)
                v = 0.5 if larg < 0.9 else r.choice((r.uniform(0.20, 0.34), r.uniform(0.66, 0.80), r.uniform(0.35, 0.65)), p=(0.42, 0.42, 0.16))
                p = (fr[i] * (1 - u) + fr[i + 1] * u) * (1 - v) + (dr[i] * (1 - u) + dr[i + 1] * u) * v
                raio = min(r.uniform(0.17, 0.42), 0.32 * larg)
                k_ = int(r.integers(6, 9))
                an = (np.arange(k_) + r.uniform(-0.30, 0.30, k_)) * 2 * np.pi / k_
                d = fr[i + 1] - fr[i]
                rot = math.atan2(d[1], d[0]) + r.normal(0, 0.5)
                q = np.column_stack([np.cos(an), r.uniform(0.5, 0.85) * np.sin(an)]) * (raio * r.uniform(0.80, 1.12, k_))[:, None]
                q = q @ np.array([[np.cos(rot), np.sin(rot)], [-np.sin(rot), np.cos(rot)]]) + p
                g = shapely.Polygon(q).convex_hull
                if not livre.contains(g) or any(g.distance(o) < 0.03 for o in postas):
                    continue
                postas.append(g)
                q = np.array(shapely.geometry.polygon.orient(g, 1.0).exterior.coords)[:-1]
                k_, h = len(q), r.uniform(0.012, 0.045)
                p = q.mean(0)
                z = self.z[i, 0] - SAIBRO_ABAIXO
                decl = d / max(d @ d, 1e-9) * (self.z[i, 1] - self.z[i, 0])
                V = np.vstack([np.column_stack([q, np.full(k_, z - 0.05)]), np.column_stack([p + (q - p) * 0.97, np.full(k_, z + 0.55 * h)]),
                               np.column_stack([p + (q - p) * 0.86, z + h + r.normal(0, 0.004, k_)])])
                V[:, 2] += (V[:, :2] - (fr[i] + (dr[i] - fr[i]) * v)) @ decl   # assenta no declive
                F = [(c + e, c + (e + 1) % k_, c + k_ + (e + 1) % k_, c + k_ + e) for c in (0, k_) for e in range(k_)] + [tuple(range(2 * k_, 3 * k_))]
                m.solido(V, F, PEDRA, tom_pedra(r))
