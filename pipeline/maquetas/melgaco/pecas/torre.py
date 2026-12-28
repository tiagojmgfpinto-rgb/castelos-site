"""Torre de menagem de Melgaço: corpo com ligeiro talude em silharia de quatro tons, mísulas de três bojos, parapeito
de silhares grandes, sete merlões por face, porta alta e telhado. As medidas vêm de dados/fotogrametria.json (k_torre)."""
import math

import numpy as np
import shapely

from kit import telhas

from .comum import MED, Malha, QuadroTorre, degrau, fbm3, ruido3, unit
from .pedra import (FUNDO, MATERIAIS, METROS, PEDRAS, Tons, _pol_plano, fiadas, forro, fundo_juntas, pano, partir, recorte)

K = MED["k_torre"]
ROT = math.radians(26.7)
EU = np.array([math.cos(ROT), math.sin(ROT)])      # azimute 63,3 (ENE)
EV = np.array([-math.sin(ROT), math.cos(ROT)])     # azimute 333,3 (NNO)
A = K["geometria_medida"]["meia_largura_base"]
A_TOPO = K["geometria_medida"]["meia_largura_topo_corpo"]
R = K["geometria_medida"]["meia_largura_parapeito"]
Z_PE = 189.0
Z_MIS, Z_PAR = K["misulas"]["cota"][0], K["parapeito"]["cota_fundo"]
Z_AMEIA, Z_ADARVE = 208.55, 207.55
Z_BEIRAL, Z_CUME = 207.70, 208.90
ESP = 0.50
SAL = R - A_TOPO
Z_MERLAO, Z_PONTA, Z_PONTA_C = 208.90, 209.72, 209.98
PASSO = (2 * R - 0.85) / 6                          # sete merlões por face, contando os dos cunhais
MERLOES = [(PASSO * k - 0.41, PASSO * k + 0.41) for k in (-2, -1, 0, 1, 2)]
BRACO = 0.92
PORTA_W, PORTA_Z, PORTA_ALT = 1.0, 195.75, 2.20

NORMAIS = {"ENE": EU, "NNO": EV, "OSO": -EU, "SSE": -EV}
# o s das medidas é positivo para ENE (SSE, NNO) ou para NNO (ENE, OSO); o do quadro corre para a direita de quem olha
SINAL = {"SSE": 1, "ENE": 1, "NNO": -1, "OSO": -1}

# cor de cada face (sRGB do albedo), acertada na vitrina com a luz do visor para M01 a M05
COR = {"SSE": (0.93, 0.765, 0.575), "ENE": (0.77, 0.76, 0.785), "OSO": (0.77, 0.735, 0.69), "NNO": (0.70, 0.695, 0.71)}
COR_PAR = {"SSE": (0.57, 0.59, 0.62), "ENE": (0.74, 0.76, 0.80), "OSO": (0.62, 0.63, 0.65), "NNO": (0.72, 0.74, 0.78)}


def meia(z):
    return A + (A_TOPO - A) * np.clip((np.asarray(z, float) - 190.0) / (Z_MIS - 190.0), -0.1, 1)


def quadro(nome):
    n = NORMAIS[nome]
    return QuadroTorre(n, np.array([-n[1], n[0]]), meia, A, onda=0.02, semente=3)


def _ss(q, P):
    """s medido (metros de verdade) de um ponto da face."""
    return P[:, :2] @ q.et


def pintura(nome, q):
    """Manchas da face: líquen e humidade em cima e nos cunhais, pé mais escuro; na SSE a escorrência e a mancha amarela."""
    e, a = K["escorrencia_SSE"], K["mancha_amarela_SSE"]

    def f(P, c):
        s, z = _ss(q, P), P[:, 2]
        n1 = fbm3(P[:, 0], P[:, 1], P[:, 2], 1.1, 301)
        c = c * (1 - 0.13 * degrau(191.2 - z + 1.2 * (n1 - 0.5), 0, 1.4))[:, None]
        # o alto da face é mais cinzento e escuro (escorridos do coroamento)
        alto = degrau(z + 3.0 * (n1 - 0.5), 203.5, 206.6)[:, None]
        cinza = c.mean(1, keepdims=True) * np.array([0.98, 0.98, 0.99])
        c = c * (1 - 0.40 * alto) + cinza * 0.93 * 0.40 * alto
        if nome == "SSE":
            rosa = degrau(195.0 - z + 2.0 * (n1 - 0.5), 0, 3)[:, None] * 0.45      # em baixo a pedra puxa ao rosado (26 e 13)
            c = c * (1 - rosa) + c * np.array([1.02, 0.95, 0.99]) * rosa
            n2 = ruido3(P[:, 0] * 3, P[:, 1] * 3, P[:, 2], 0.45, 77) - 0.5
            m0, m1 = 0.5 * sum(e["s"]), 0.5 * (e["s"][1] - e["s"][0])
            w = degrau(m1 + 0.12 * n2 - np.abs(s - m0), -0.05, 0.05) * degrau(z + 0.8 * n2, e["cota"][0] - 0.3, e["cota"][0] + 0.7) * degrau(Z_PAR - z, -0.2, 0.1)
            w = (w * (0.62 + 0.30 * n2))[:, None]
            c = c * (1 - w) + np.array([0.22, 0.215, 0.20]) * w
            m0 = 0.5 * sum(a["s"]) - 0.02 + 0.05 * np.sin(z * 1.3)
            larg = 0.17 + 0.07 * degrau(z, 194.5, 196) * degrau(198.5 - z, 0, 1)
            y = degrau(larg + 0.16 * n2 - np.abs(s - m0), -0.06, 0.07) * degrau(z + 1.0 * n2, a["cota"][0], a["cota"][0] + 1.5) * degrau(a["cota"][1] + 0.3 - z, 0, 0.9)
            y = (y * (0.30 + 0.45 * degrau(z, 194.6, 195.6) * degrau(198.9 - z, 0, 1.2)))[:, None]
            c = c * (1 - y) + np.array([0.80, 0.56, 0.16]) * y
        if nome == "ENE":
            quente = degrau(200.5 - z + 5.0 * (n1 - 0.5), 0, 6)[:, None]         # acastanhada da meia altura para baixo (13 e drone 09)
            c = c * (1 + quente * np.array([0.055, 0.0, -0.085]))
            b = K["mancha_amarela_ENE"]
            y = degrau(0.17 + 0.2 * (n1 - 0.5) - np.abs(s - 0.5 * sum(b["s"])), -0.08, 0.08) * degrau(z, 197, 198.2) * degrau(202 - z, 0, 1.5)
            y = (0.22 * y)[:, None]
            c = c * (1 - y) + np.array([0.74, 0.60, 0.32]) * y
        return c
    return f


def tons(nome, q):
    paleta = {"SSE": [((1, 1, 1), 5), ((1.04, 0.99, 0.90), 3), ((0.95, 0.965, 1.02), 2), ((1.03, 0.96, 0.92), 1)]}.get(nome)
    liq = {"SSE": 0.10, "ENE": 0.35, "OSO": 0.52, "NNO": 0.30}[nome]
    return Tons(COR[nome], desvio=0.055, paleta=paleta, mancha=0.10, semente=11, liquen=liq, velho=0.10 if nome == "SSE" else 0.22,
                pintar=pintura(nome, q))


def bico(sc, w, z0, z1, alt=0.36):
    """Vão da porta alta: dois lintéis inclinados a fechar em bico (fotografias 01 e 04)."""
    return shapely.Polygon([(sc - w / 2, z0), (sc + w / 2, z0), (sc + w / 2, z1 - alt), (sc + 0.09, z1), (sc - 0.09, z1), (sc - w / 2, z1 - alt)])


def corpo():
    m = Malha(MATERIAIS)
    porta = Malha(MATERIAIS + ["madeira", "ferro"])
    zs = fiadas(Z_PE, Z_PAR + 0.30, 0.28, 0.35, 5, (PORTA_Z, Z_MIS, Z_PAR))
    for i, nome in enumerate(("SSE", "ENE", "NNO", "OSO")):
        q = quadro(nome)
        r = np.random.default_rng(100 + i)
        T = tons(nome, q)
        vaos = []
        for v in K["vaos"]:
            if v["face"] != nome or v.get("tipo"):
                continue
            s = v["s"] * SINAL[nome]
            vaos.append((shapely.box(s - v["largura"] / 2, v["cota"][0], s + v["largura"] / 2, v["cota"][1]), 0.45))
        if nome == "NNO":
            sp = [v for v in K["vaos"] if v.get("tipo")][0]["s"] * SINAL[nome]
            P = bico(sp, PORTA_W, PORTA_Z, PORTA_Z + PORTA_ALT)
            forro(porta, q, P, 0.0, -0.42, T, fechar=False, escuro=(0.85, 0.55))
            _folha(porta, q, P, -0.40)
            # os dois lintéis inclinados e, por cima, o arco cego de descarga à face do pano
            t0 = PORTA_Z + PORTA_ALT
            ocup = [P]
            for sg in (-1, 1):
                L = shapely.Polygon([(sp + sg * 0.012, t0), (sp + sg * 0.09, t0), (sp + sg * 0.5, t0 - 0.36), (sp + sg * 0.92, t0 - 0.36),
                                     (sp + sg * 0.92, t0 - 0.10), (sp + sg * 0.35, t0 + 0.36), (sp + sg * 0.012, t0 + 0.36)])
                recorte(m, q, r, T, L.buffer(-0.004), 0.012, 0.10)
                ocup.append(L)
            arr = t0 + 0.02
            anel = []
            for a0, a1 in zip(np.linspace(0, math.pi, 12)[:-1], np.linspace(0, math.pi, 12)[1:]):
                g = np.linspace(a0, a1, 4)
                r0, r1 = 1.0, 1.32
                p = shapely.Polygon([*zip(sp + r0 * np.cos(g), arr + 0.86 * r0 * np.sin(g)), *zip(sp + r1 * np.cos(g[::-1]), arr + 0.86 * r1 * np.sin(g[::-1]))])
                recorte(m, q, r, T, p.buffer(-0.006), 0.012, FUNDO)
                anel.append(p)
            ocup += anel
            # soleira de uma peça
            sol = shapely.box(sp - 0.68, PORTA_Z - 0.18, sp + 0.68, PORTA_Z)
            recorte(m, q, r, T, sol.buffer(-0.004), 0.05, 0.10)
            ocup.append(sol)
            V = shapely.union_all([shapely.union_all(ocup).buffer(0.001), *[v for v, _ in vaos]])
            furo = shapely.union_all([P, *[v for v, _ in vaos]])
        else:
            V = furo = shapely.union_all([v for v, _ in vaos]) if vaos else None
        for v, p in vaos:
            forro(m, q, v, 0.004, -p, T, escuro=(0.6, 0.2))
        f_malha = None
        if nome == "SSE":
            f_malha = lambda s, z: 0.085 if -0.35 < s < 1.55 and z > 193.0 else 0.35   # noqa: E731
        elif nome == "ENE":
            f_malha = lambda s, z: 0.16 if 2.3 < s < 3.7 and 196.5 < z < 202.5 else 0.45   # noqa: E731
        else:
            f_malha = 0.45
        pano(m, q, r, T, zs, -A, A, 0.50, 0.90, vaos=V, vivo=(True, True), malha=f_malha)
        fundo_juntas(m, q, -A, A, Z_PE, zs[-1], vaos=furo, cor=(0.42, 0.35, 0.27) if nome == "SSE" else (0.36, 0.35, 0.34))
    return m, porta


def _folha(m, q, P, d):
    """Folha de tábuas vermelho-escura, recuada, com ferragens e o aviso branco da fotografia 01."""
    s0, z0, s1, z1 = P.bounds
    n = 6
    for i in range(n):
        a, b = s0 + (s1 - s0) * i / n, s0 + (s1 - s0) * (i + 1) / n
        t = P.intersection(shapely.box(a + 0.004, z0 + 0.02, b - 0.004, z1))
        c = np.array([0.36, 0.13, 0.115]) * (0.94 + 0.03 * (i * 7 % 5))
        _pol_plano(m, q, t, d, c / 0.62, "madeira")
    _pol_plano(m, q, P, d - 0.03, (0.05, 0.03, 0.03), "junta")
    for z in (z0 + 0.45, z0 + 1.45):
        _pol_plano(m, q, shapely.box(s0 + 0.03, z, s1 - 0.12, z + 0.05), d + 0.008, (0.14, 0.13, 0.13), "junta")
    _pol_plano(m, q, shapely.box(s0 + 0.62, z0 + 1.02, s0 + 0.86, z0 + 1.34), d + 0.010, (0.80, 0.80, 0.78), "junta")


# ---------------------------------------------------------------- coroamento


class Face(QuadroTorre):
    """Quadro da face do parapeito: s em metros e d a partir da face do corpo no alto (4,2 m do eixo)."""

    def __init__(self, nome):
        n = NORMAIS[nome]
        super().__init__(n, np.array([-n[1], n[0]]), lambda z: np.full(np.shape(z), A_TOPO), A_TOPO, onda=0.0)


def _misula(m, q, r, T, sc, w, k=None):
    """Uma mísula: três fiadas boleadas, cada uma mais saliente, num só perfil de três bojos (23 e drone 05)."""
    h = (Z_PAR - Z_MIS) / 3
    D = [0.15, 0.28, SAL - 0.005]
    prof = []
    for i, d in enumerate(D):
        z0 = Z_MIS + h * i
        rb = 0.13                                    # raio do bojo de baixo
        d_ant = D[i - 1] - 0.03 if i else 0.0
        for a in np.linspace(0, math.pi / 2, 5):
            prof.append((max(d_ant, d - rb) + (d - max(d_ant, d - rb)) * math.sin(a), z0 + rb * (1 - math.cos(a)) * 1.25 + 0.006))
        prof += [(d, z0 + h - 0.035), (d - 0.03, z0 + h - 0.004)]
    prof = np.array(prof)
    tom = np.repeat([r.normal(1, 0.06) for _ in range(3)], 7)
    s0, s1 = sc - w / 2, sc + w / 2
    n3, t3 = np.array([*q.en, 0]), np.array([*q.et, 0])
    P = lambda s, d, z: q.pos(s, z, d)               # noqa: E731
    e = np.diff(prof, axis=0)
    ne = np.column_stack([e[:, 1], -e[:, 0]])
    ne = ne / np.maximum(np.linalg.norm(ne, axis=1), 1e-6)[:, None]
    nv = np.vstack([ne[:1], ne[1:] + ne[:-1], ne[-1:]])
    nv = nv / np.maximum(np.linalg.norm(nv, axis=1), 1e-6)[:, None]
    ch = 0.018
    N = len(prof)
    uvz = np.concatenate([[0], np.cumsum(np.linalg.norm(e, axis=1))])
    vs, F = [], []
    for s in (s0 + ch, s1 - ch):
        vs.append(P(np.full(N, s), prof[:, 0], prof[:, 1]))
    F = [(i, N + i, N + i + 1, i + 1) for i in range(N - 1)]
    V = np.vstack(vs)
    nn = np.vstack([n3 * nv[:, :1] + np.array([0, 0, 1.0]) * nv[:, 1:]] * 2)
    lado = np.repeat([[-1.0], [1.0]], N, 0) * 0.25
    uv = np.column_stack([np.repeat([s0, s1], N), np.tile(uvz + Z_MIS, 2)]) / METROS
    esc = np.tile(tom * (1 - 0.35 * np.clip(-nv[:, 1], 0, 1)), 2)[:, None]
    m.juntar(V, nn + t3 * lado, uv, T.cor(V, 1.0) * esc, F, "granito_liquen")
    # faces de lado: em leque por fiada, até à face do corpo
    for sg, s, sch in ((-1, s0, s0 + ch), (1, s1, s1 - ch)):
        Fx = P(np.full(N, s), np.maximum(prof[:, 0] - ch, 0), prof[:, 1])
        Tr = P(np.full(N, s), np.full(N, -0.02), prof[:, 1])
        Fr = P(np.full(N, sch), prof[:, 0], prof[:, 1])
        V = np.vstack([Fr, Fx, Tr])
        F = [(i, i + 1, N + i + 1, N + i) for i in range(N - 1)] + [(N + i, N + i + 1, 2 * N + i + 1, 2 * N + i) for i in range(N - 1)]
        nn = np.vstack([np.broadcast_to(t3 * sg + n3 * 0.6, (N, 3)), np.broadcast_to(t3 * sg, (2 * N, 3))])
        uv = np.column_stack([np.concatenate([prof[:, 0], prof[:, 0], np.zeros(N)]), np.tile(prof[:, 1], 3)]) / METROS
        m.juntar(V, nn, uv, T.cor(V, 1.0) * np.tile(tom, 3)[:, None] * 0.93, F, "granito")


def _misula_canto(m, su, sv, r, T):
    """Mísula de cunhal, na diagonal: três troncos sobrepostos, boleados por baixo."""
    h = (Z_PAR - Z_MIS) / 3
    e1, e2 = EU * su, EV * sv
    D = [0.15, 0.28, SAL - 0.005]
    w, n = 0.18, 9
    g = np.linspace(0, math.pi / 2, n)
    for i, d in enumerate(D):
        z0 = Z_MIS + h * i
        k = r.normal(1, 0.05)
        d_ant = D[i - 1] if i else 0.02
        aneis = []
        for z, dd in ((z0 + 0.004, max(d_ant - 0.03, d - 0.13)), (z0 + 0.04, d - 0.06), (z0 + 0.10, d - 0.015), (z0 + 0.17, d), (z0 + h - 0.03, d), (z0 + h - 0.004, d - 0.025)):
            # em planta: um quarto de círculo largo à volta do cunhal
            raio = w + dd
            c = A_TOPO - w
            pts = [e1 * (c + raio * math.sin(a)) + e2 * (c + raio * math.cos(a)) for a in g]
            aneis.append((np.column_stack([np.array(pts), np.full(n, z)]), dd, z))
        nh = np.array([[*(e1 * math.sin(a) + e2 * math.cos(a)), 0] for a in g])
        L = np.linspace(0, 1.0, n)
        for (P0, r0, za), (P1, r1, zb) in zip(aneis[:-1], aneis[1:]):
            V = np.vstack([P0, P1])
            inc = np.array([0, 0, -np.clip((r1 - r0) / (zb - za), -1.5, 1.5)])
            uv = np.column_stack([np.tile(L, 2), V[:, 2]]) / METROS
            m.juntar(V, np.vstack([nh, nh]) + inc, uv, T.cor(V, 1.0) * k * (1 + 0.25 * min(inc[2], 0)),
                     [(j, j + 1, n + j + 1, n + j) for j in range(n - 1)], "granito_liquen")
        for (P0, _, _), nz, esc in ((aneis[0], -1, 0.55), (aneis[-1], 1, 0.8)):
            V = np.vstack([P0, [[*(e1 * (A_TOPO - w) + e2 * (A_TOPO - w)), P0[0][2]]]])
            m.juntar(V, (0, 0, nz), V[:, :2] / METROS, T.cor(V, 1.0) * esc, [(j, j + 1, n) for j in range(n - 1)], "granito")


def _merlao(m, r, T, pts, z0, z1, zp, bico_xy, abre=0.0):
    """Merlão: um bloco baixo e a pirâmide, de arestas gastas. pts em planta, sentido contrário aos ponteiros."""
    pts = np.asarray(pts, float)
    n = len(pts)
    ce = np.asarray(bico_xy, float)
    k = r.normal(1, 0.07) * np.array([1, 1, r.uniform(0.96, 1.02)])
    mat = PEDRAS[r.choice(3, p=[0.25, 0.5, 0.25])]
    zm = z1 + r.uniform(-0.03, 0.04)
    top = ce + r.normal(0, 0.02, 2)
    zt = zp + r.uniform(-0.05, 0.03)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        L = float(np.linalg.norm(b - a))
        t = (b - a) / L
        nh = np.array([t[1], -t[0], 0])
        s0 = float(a @ t)
        uv = lambda P: np.column_stack([P[:, :2] @ t, P[:, 2]]) / METROS   # noqa: E731
        # bloco, com a junta marcada por baixo e por cima
        V = np.array([[*a, z0], [*b, z0], [*b, zm], [*a, zm]])
        m.juntar(V, nh, uv(V), T.cor(V, k), [(0, 1, 2, 3)], mat)
        # pirâmide de lados ligeiramente abaulados e bico rombo
        p1 = lambda p, f: p + (top - p) * f   # noqa: E731
        niv = [(0.012, zm + 0.0), (0.36, zm + (zt - zm) * 0.42), (0.74, zm + (zt - zm) * 0.80), (0.93, zt)]
        for (f0, za), (f1, zb) in zip(niv[:-1], niv[1:]):
            V = np.array([[*p1(a, f0), za], [*p1(b, f0), za], [*p1(b, f1), zb], [*p1(a, f1), zb]])
            g = np.cross(V[1] - V[0], V[3] - V[0])
            m.juntar(V, unit(g), uv(V) + 0.13, T.cor(V, k), [(0, 1, 2, 3)], mat)
        _ = s0
    P = np.array([[*(p + (top - p) * 0.93), zt] for p in pts])
    m.juntar(P, (0, 0, 1), P[:, :2] / METROS, T.cor(P, k), [tuple(range(n))], mat)


def coroamento():
    m = Malha(MATERIAIS)
    zs = [Z_PAR, Z_PAR + 0.56, Z_AMEIA]
    w = K["misulas"]["largura"]
    n_m = K["misulas"]["por_face"]
    S_M = (np.arange(n_m) - (n_m - 1) / 2) * K["misulas"]["intervalo"]
    for i, nome in enumerate(("SSE", "ENE", "NNO", "OSO")):
        q = Face(nome)
        r = np.random.default_rng(200 + i)
        T = Tons(COR_PAR[nome], desvio=0.07, mancha=0.12, semente=23, liquen=0.62, velho=0.30)
        Tm = Tons(np.asarray(COR_PAR[nome]) * 0.55 + np.asarray(COR[nome]) * 0.45, desvio=0.06, mancha=0.12, semente=23, liquen=0.4)
        n3 = np.array([*q.en, 0])
        # cara de fora: duas fiadas de silhares grandes; a de cima com as frestas estreitas entre pedras
        pano(m, q, r, T, zs, -R, R, 0.72, 1.20, vivo=(True, True), malha=0.4, d=SAL, aresta=0.012, junta=0.010)
        fundo_juntas(m, q, -R, R, Z_PAR + 0.01, Z_AMEIA - 0.01, d=SAL - FUNDO + 0.003)
        # cara de dentro e as pedras vistas de cima, nas ameias
        ri = R - ESP
        J = partir(-R, R, 0.7, 1.15, r)
        for a, b in zip(J[:-1], J[1:]):
            k, mt = T.pedra(r, q.pos(np.array([(a + b) / 2]), np.array([Z_AMEIA]), np.array([SAL]))[0])
            ia, ib = np.clip(a, -ri, ri), np.clip(b, -ri, ri)
            V = np.vstack([q.pos(np.array([a, b]), np.full(2, Z_AMEIA - 0.012), np.full(2, SAL - 0.015)),
                           q.pos(np.array([ib, ia]), np.full(2, Z_AMEIA - 0.004), np.full(2, SAL - ESP))])
            m.juntar(V, (0, 0, 1), np.array([[a, 0], [b, 0], [ib, ESP], [ia, ESP]]) / METROS, T.cor(V, k), [(0, 1, 2, 3)], mt)
        V = q.pos(np.array([-ri, ri, ri, -ri]), np.array([Z_ADARVE, Z_ADARVE, Z_AMEIA - 0.004, Z_AMEIA - 0.004]), np.full(4, SAL - ESP))
        m.juntar(V, -n3, np.array([[-ri, 0], [ri, 0], [ri, 1], [-ri, 1]]) / METROS, T.cor(V, 0.95), [(0, 1, 2, 3)], "granito_velho")
        # fundo do parapeito, aberto junto ao pano entre as mísulas (matacães): a fenda sobe, escura
        FENDA, SOBE = 0.20, 0.55
        bordas = [-A_TOPO] + [x for s in S_M for x in (s - w / 2, s + w / 2)] + [A_TOPO]
        for j in range(0, len(bordas) - 1, 2):
            a, b = bordas[j], bordas[j + 1]
            z = Z_PAR + 0.004
            quad = lambda S, Z, D, nn, esc, mat="granito": m.juntar(   # noqa: E731
                q.pos(np.array(S), np.array(Z), np.array(D)), nn, np.column_stack([S, np.array(D) + np.array(Z)]) / METROS,
                Tm.cor(q.pos(np.array(S), np.array(Z), np.array(D)), 1.0) * esc, [(0, 1, 2, 3)], mat)
            quad([a, b, b, a], [z] * 4, [FENDA, FENDA, SAL - 0.012, SAL - 0.012], (0, 0, -1), 0.62)
            quad([a, b, b, a], [z, z, z + SOBE, z + SOBE], [FENDA] * 4, -n3, 0.35)
            for s, sg in ((a, 1), (b, -1)):
                quad([s] * 4, [z, z, z + SOBE, z + SOBE], [-0.03, FENDA, FENDA, -0.03], np.array([*q.et, 0]) * sg, 0.30)
            quad([a, b, b, a], [z + SOBE - 0.3] * 4, [-0.05, -0.05, FENDA, FENDA], (0, 0, -1), 0.10, "sombra")
        for s in S_M:
            _misula(m, q, r, Tm, s, w * r.uniform(0.95, 1.05))
        for a, b in MERLOES:
            a, b = a + r.uniform(-0.03, 0.03), b + r.uniform(-0.03, 0.03)
            p = [q.pos(np.array([s]), np.array([0.0]), np.array([d]))[0][:2] for s, d in ((a, SAL - 0.01), (b, SAL - 0.01), (b, SAL - ESP + 0.02), (a, SAL - ESP + 0.02))]
            _merlao(m, r, T, p, Z_AMEIA - 0.02, Z_MERLAO, Z_PONTA, 0.62 * np.mean(p[:2], 0) + 0.38 * np.mean(p[2:], 0))
    r = np.random.default_rng(300)
    for su in (-1, 1):
        for sv in (-1, 1):
            Tc = Tons(np.mean([COR_PAR["SSE" if sv < 0 else "NNO"], COR_PAR["ENE" if su > 0 else "OSO"]], 0), desvio=0.06, mancha=0.12, semente=23, liquen=0.55, velho=0.3)
            Tm = Tons(np.asarray(Tc.base) * 0.78 * np.array([1.0, 0.96, 0.90]), desvio=0.06, mancha=0.12, semente=23, liquen=0.4)
            _misula_canto(m, su, sv, r, Tm)
            z = Z_PAR + 0.004
            for a0, a1, b0, b1 in ((A_TOPO - 0.2, R - 0.012, A_TOPO, R - 0.012), (A_TOPO, R - 0.012, A_TOPO - 0.2, A_TOPO)):
                V = np.array([[*(EU * su * u + EV * sv * v), z] for u, v in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))])
                m.juntar(V, (0, 0, -1), V[:, :2] / METROS, Tc.cor(V, 1.0) * 0.6, [(0, 1, 2, 3)], "granito")
            _merlao_cunhal(m, r, Tc, su, sv)
    return m


def _merlao_cunhal(m, r, T, su, sv):
    """Merlão de cunhal em L, de uma peça, com o bico perto do canto e mais alto do que os outros."""
    e, b, g = ESP - 0.02, BRACO, R - 0.01
    L = [(g, g), (g - b, g), (g - b, g - e), (g - e, g - e), (g - e, g - b), (g, g - b)]
    pts = [EU * su * u + EV * sv * v for u, v in L]
    if su * sv < 0:
        pts = pts[::-1]
    _merlao(m, r, T, pts, Z_AMEIA - 0.02, Z_MERLAO, Z_PONTA_C, EU * su * (g - e * 0.42) + EV * sv * (g - e * 0.42))


def telhado(MATS, pai):
    """Adarve estreito e telhado de quatro águas de telha de canudo, com cumeeiras de meia-cana (drone 05)."""
    m = Malha(["granito_velho", "telha"])
    ri = R - ESP
    W = lambda u, v, z: np.array([*(EU * u + EV * v), z])   # noqa: E731
    Q = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    P = np.array([W(a * (ri + 0.03), b * (ri + 0.03), Z_ADARVE) for a, b in Q])
    m.juntar(P, (0, 0, 1), P[:, :2] / METROS, (0.6, 0.58, 0.54), [(0, 1, 2, 3)], "granito_velho")
    c = 4.0
    B = [W(a * c, b * c, Z_BEIRAL) for a, b in Q]
    cume = np.array([0, 0, Z_CUME])
    for i in range(4):
        a, b = B[i], B[(i + 1) % 4]
        t = unit(b - a)
        n = np.array([t[1], -t[0], 0])
        V = np.array([[*a[:2], Z_ADARVE], [*b[:2], Z_ADARVE], b, a])
        m.juntar(V, n, np.column_stack([V @ t, V[:, 2]]) / METROS, (0.6, 0.58, 0.54), [(0, 1, 2, 3)], "granito_velho")
        V = np.array([a, b, cume])
        m.juntar(V, unit(np.cross(b - a, cume - a)), np.zeros((3, 2)), (1, 1, 1), [(0, 1, 2)], "telha")
    ob = m.objeto("torre_telhado", MATS, "torre", pai)
    telhas.uv_pendente(ob, ("telha",), prefixo=False)
    k = Malha(["telha_cumeeira"])
    for a in B:
        for f in telhas.cumeeira(a, a + (cume - a) * 0.97, r=0.11):
            f = np.asarray(f, float)
            meio = f.mean(0)
            eixo = a + (cume - a) * np.clip(((meio - a) @ (cume - a)) / ((cume - a) @ (cume - a)), 0, 1)
            n = np.cross(f[1] - f[0], f[2] - f[0])
            n = unit(n if n @ (meio - eixo) > 0 else -n)
            k.juntar(f, n, (0, 0), (1, 1, 1), [tuple(range(len(f)))], "telha_cumeeira")
    k.objeto("torre_cumeeiras", MATS, "torre", pai)


def torre(MATS, pai):
    c, p = corpo()
    c.objeto("torre", MATS, "torre", pai)
    p.objeto("porta_torre", MATS, "porta_torre", pai)
    coroamento().objeto("coroamento", MATS, "coroamento", pai)
    telhado(MATS, pai)
