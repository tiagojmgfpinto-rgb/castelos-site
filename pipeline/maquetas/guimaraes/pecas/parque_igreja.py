"""Igreja de São Miguel do Castelo (G25, L11, M05), pelas medidas de medidas-paco.md §6 e pelas fotografias 086 a 092 e 100.

Quadro da igreja: a ao longo do eixo (cresce para nascente, 23,5° a norte de este), b para norte; a frontaria está a a = −8,05.
Paredes com vãos fundos, duas voltas no portal (arco liso e friso de lóbulos), mísulas, soco irregular, cachorrada, goteira
com mísulas a sul, arcossólios a norte, telhado de canudo com beirado de telhas, adro de lajes e escadaria de degraus largos."""
import math

import numpy as np
import shapely
from shapely import affinity

from kit.chao_blender import pfbm
from kit.geometria import normais
from kit.materiais import MATS, material
from kit.silhares import textura_silhares
from kit.texturas import imagem

from . import parque_dados as D
from .parque_malha import Malha, Quadro, arco, porta_arco, ret, unit

AZ = math.radians(23.5)
U, V = np.array([math.cos(AZ), math.sin(AZ)]), np.array([-math.sin(AZ), math.cos(AZ)])
B0 = 18.99                                          # eixo da igreja (cumeeira do LiDAR)
A0, A1, A2 = -8.05, 7.95, 13.85                      # frontaria, arranque e cabeceira da capela-mor
MEIA, MEIA_C = 4.15, 3.20                            # meias larguras das paredes; o beirado sai 0,27 m
T = math.tan(math.radians(21.4))
ZC, ZCC = 39.40, 37.65                               # cumeeiras
CHAO, SOLEIRA = 31.65, 32.00


def pt(a, b):
    return U * a + V * (B0 + b)


def topo(b, zc=ZC):
    return zc - 0.13 - abs(b) * T


def materiais():
    pal = [((1.0, 1.0, 1.0), 0.62), ((1.05, 1.0, 0.91), 0.20), ((0.93, 0.95, 0.97), 0.14), ((0.90, 0.88, 0.86), 0.08)]
    t, a = textura_silhares(n=1536, metros=4.0, fiada=(0.32, 0.46), comp=(0.50, 1.25), cor=(0.655, 0.645, 0.595), desvio=0.10, paleta=pal, junta_m=0.013, gasto_m=0.022,
                            junta_cor=(0.70, 0.68, 0.62), liquen=0.09, liquen_cor=(0.36, 0.36, 0.34), oxido=0.015, escorrencias=0.45, irregular=0.03, grao=1.3, semente=88)
    MATS["pedra_smiguel"] = material("pedra_smiguel", (1, 1, 1), 0.92, imagem("pedra_smiguel", t), normal=imagem("pedra_smiguel_n", normais(a, 4.0)), forca=1.0)
    r = np.random.default_rng(90)
    g = 0.92 + 0.14 * pfbm(512, 6, 90, 5) + 0.12 * (r.random((512, 512)) - 0.5)
    for n, c in (("granito_claro", (0.80, 0.785, 0.715)), ("granito_escuro", (0.62, 0.615, 0.575))):
        MATS[n] = material(n, (1, 1, 1), 0.92, imagem(n, np.clip(g[..., None] * np.array(c), 0, 1)))
    MATS["laje_adro"] = material("laje_adro", (1, 1, 1), 0.94, imagem("laje_adro", np.clip(g[..., None] * np.array([0.70, 0.685, 0.64]), 0, 1)), vcor=True)
    material("junta_adro", (0.36, 0.40, 0.23), 1.0)
    material("rufo_zinco", (0.52, 0.56, 0.60), 0.5)
    material("vao_escuro", (0.07, 0.07, 0.065), 1.0)
    for n, c in (("madeira_verde", (0.20, 0.45, 0.35)), ("telha_igreja", (0.74, 0.36, 0.24))):
        if n not in MATS:                            # só quando a peça se constrói sozinha
            material(n, c, 0.8)


def _modilhao(m, q, s, zt, larg, alt, prof, mat, redondo=False):
    """Mísula: bloco com a frente cortada em curva por baixo. zt: cota do topo."""
    if redondo:
        perf = [(0, 0), (prof, 0), (prof, -0.35 * alt)] + [(prof * math.cos(a), -0.35 * alt - 0.65 * alt * math.sin(a)) for a in np.linspace(0.35, math.pi / 2, 5)] + [(0, -alt)]
    else:
        perf = [(0, 0), (prof, 0), (prof, -0.30 * alt), (0.45 * prof, -0.80 * alt), (0.40 * prof, -alt), (0, -alt)]
    for sg in (-1, 1):
        c = [q.p(s + sg * larg / 2, zt + z, d) for d, z in perf]
        for i in range(1, len(c) - 1):
            m.face([c[0], c[i], c[i + 1]], mat, q.eu * sg)
    for (d0, z0), (d1, z1) in zip(perf[:-1], perf[1:]):
        n = q.en * (z0 - z1) + q.ev * (d1 - d0)
        m.face([q.p(s - larg / 2, zt + z0, d0), q.p(s + larg / 2, zt + z0, d0), q.p(s + larg / 2, zt + z1, d1), q.p(s - larg / 2, zt + z1, d1)], mat, n)


def _soco(m, q, s0, s1, r, z0, livres=(), cota=lambda x, y: CHAO):
    """Soco irregular: pedras partidas de 0,3 a 0,5 m de altura, a sair 0,08 a 0,3 m."""
    s = s0
    while s < s1 - 0.2:
        L = min(r.uniform(0.45, 1.25), s1 - s)
        if s1 - s - L < 0.3:
            L = s1 - s
        if not any(s + L > a and s < b for a, b in livres):
            zt, pr = 32.03 + r.uniform(-0.10, 0.10), r.uniform(0.10, 0.26)
            x, y, _ = q.p(s + L / 2, 0.0, 0.3)
            if cota(x, y) > zt - 0.06:               # a norte o terreno sobe acima do soco: não se põe pedra enterrada
                s += L
                continue
            a, b = s + 0.012, s + L - 0.012
            f = [(a, z0), (b, z0), (b, zt - r.uniform(0.0, 0.035)), (a + (b - a) * r.uniform(0.3, 0.7), zt), (a, zt - r.uniform(0.0, 0.035))]
            P = [q.p(*c, pr + r.uniform(-0.03, 0.03)) for c in f]
            C = [q.p(c[0], c[1] + (0.05 if i > 1 else 0), 0) for i, c in enumerate(f)]
            o = np.mean(P, 0)
            for i in range(5):
                m.face([o, P[i], P[(i + 1) % 5]], "pedra_smiguel", q.en)
                m.face([P[i], P[(i + 1) % 5], C[(i + 1) % 5], C[i]], "pedra_smiguel", np.mean([P[i], P[(i + 1) % 5]], 0) - o)
        s += L


def _porta(m, q, s, larg, z0, z1, mat="pedra_smiguel", prof=0.28):
    """Porta verde de tábuas (vão) com duas folhas."""
    return dict(p=ret(s - larg / 2, z0, s + larg / 2, z1), prof=prof, mat=mat, fundo="madeira_verde")


def _tabuas(m, q, s, larg, z0, z1, prof, folhas=1):
    n = max(3, int(larg / 0.17))
    for i in range(1, n):
        x = s - larg / 2 + larg * i / n
        w = 0.012 if folhas > 1 and i == n // 2 else 0.005
        m.poli(ret(x - w, z0 + 0.03, x + w, z1 - 0.03), q, "vao_escuro", -prof + 0.004)
    for z in (z0 + 0.35, z1 - 0.4):
        m.caixa(q, s - larg / 2 + 0.05, s + larg / 2 - 0.05, z, z + 0.05, -prof, -prof + 0.015, "madeira_verde")


def _telhado(m, a0, a1, meia, zc, beira=0.27):
    zb = lambda b: zc - abs(b) * T
    B = meia + beira
    for sg in (-1, 1):
        L = math.hypot(B, B * T)
        n = np.array([*(V * sg * T), 1.0])
        P = [(*pt(a0, 0), zc), (*pt(a1, 0), zc), (*pt(a1, sg * B), zb(B)), (*pt(a0, sg * B), zb(B))]
        m.face(P, "telha_igreja", n, uv=[(a0, L), (a1, L), (a1, 0), (a0, 0)])
        Q = [np.array(p) - [0, 0, 0.10] for p in P]
        m.face(Q, "granito_escuro", -n)
        m.face([P[2], P[3], Q[3], Q[2]], "telha_igreja", (*(V * sg), 0))
        for i, j, s in ((0, 3, -1), (1, 2, 1)):      # rufo de zinco nas empenas
            o = np.array([*(U * s), 0]) * 0.03
            up = np.array([0, 0, 0.05])
            a, b, c, d = P[i] + up + o, P[j] + up + o, Q[j] + o, Q[i] + o
            m.face([a, b, c, d], "rufo_zinco", o)
            e = np.array([*(U * -s), 0]) * 0.16
            m.face([a, b, b + e, a + e], "rufo_zinco", n)
            m.face([d, c, c - o * 2, d - o * 2], "rufo_zinco", -n)
        # beirado: canudos à vista na ponta das águas
        k = int((a1 - a0) / 0.21)
        for a in a0 + (np.arange(k) + 0.5) * (a1 - a0) / k:
            t = np.linspace(0, math.pi, 5)
            c0 = [np.array([*pt(a + 0.085 * math.cos(x), sg * (B + 0.05)), zb(B + 0.05) + 0.075 * math.sin(x) - 0.01]) for x in t]
            c1 = [np.array([*pt(a + 0.075 * math.cos(x), sg * (B - 0.45)), zb(B - 0.45) + 0.070 * math.sin(x) - 0.01]) for x in t]
            for i in range(4):
                nn = np.array([*(U * math.cos((t[i] + t[i + 1]) / 2)), math.sin((t[i] + t[i + 1]) / 2)])
                m.face([c0[i], c0[i + 1], c1[i + 1], c1[i]], "telha_igreja", nn, liso=True, uv=[(a, 0), (a + 0.04, 0), (a + 0.04, 0.5), (a, 0.5)])
            m.face(c0, "vao_escuro", (*(V * sg), 0))
    # cumeeira
    k = max(2, int((a1 - a0) / 0.40))
    e = np.linspace(a0, a1, k + 1)
    t = np.linspace(-0.2, math.pi + 0.2, 7)
    for a, b in zip(e[:-1], e[1:]):
        f = lambda x, aa, r: np.array([*pt(aa, r * math.cos(x)), zc - 0.015 + r * 0.8 * math.sin(x)])
        for i in range(6):
            nn = np.array([*(V * math.cos((t[i] + t[i + 1]) / 2)), math.sin((t[i] + t[i + 1]) / 2)])
            m.face([f(t[i], a, 0.125), f(t[i + 1], a, 0.125), f(t[i + 1], b + 0.03, 0.110), f(t[i], b + 0.03, 0.110)], "telha_igreja", nn, liso=True, uv=[(a, 0), (a, 0.1), (b, 0.1), (b, 0)])
        m.face([f(x, a, 0.125) for x in t], "telha_igreja", (*-U, 0))


def _cruz(m, q, z, esc=0.55, d=0.0):
    """Cruz de pontas trilobadas sobre base de pedra (088, 092)."""
    k = esc / 0.55
    b = [ret(-0.045, 0.0, 0.045, 0.50), ret(-0.215, 0.255, 0.215, 0.345)]
    for x, y in ((0, 0.485), (-0.20, 0.30), (0.20, 0.30)):
        b.append(shapely.Point(x, y).buffer(0.052, 6))
        for dx, dy in ((0.055, 0), (-0.055, 0), (0, 0.055), (0, -0.055)):
            b.append(shapely.Point(x + dx, y + dy).buffer(0.040, 5))
    b.append(shapely.Point(0, 0.30).buffer(0.085, 8))
    g = affinity.scale(shapely.union_all(b).buffer(0), k, k, origin=(0, 0))
    q2 = Quadro(q.p(0, z + 0.14, d), q.eu)
    m.extrusao(g, q2, -0.06, 0.06, "granito_claro")
    m.poli(g, q2, "granito_claro", -0.06, -q.en)
    m.caixa(q, -0.17, 0.17, z - 0.25, z + 0.15, d - 0.16, d + 0.13, "granito_claro", costas=True)


def _lajes(m, zona, eixo, z, r, mat="laje_adro", fundo=0.14, prof=(0.50, 0.75), comp=(0.7, 1.35), folga=0.02, falta=0.0):
    """Lajes irregulares em fiadas ao longo de `eixo`, cortadas pela zona; z(x, y) é a cota do topo. Cada uma com o seu tom."""
    ex = unit(eixo)
    ey = np.array([-ex[1], ex[0]])
    c = shapely.get_coordinates(zona)
    s0, s1, t0, t1 = (c @ ex).min(), (c @ ex).max(), (c @ ey).min(), (c @ ey).max()
    t = t0
    while t < t1:
        h = min(r.uniform(*prof), t1 - t + 0.01)
        s = s0 - r.uniform(0, 1)
        while s < s1:
            L = r.uniform(*comp)
            q = np.array([(s, t), (s + L, t), (s + L, t + h), (s, t + h)]) + r.uniform(-0.03, 0.03, (4, 2))
            s += L
            if r.random() < falta:
                continue
            g = shapely.Polygon(q @ np.array([ex, ey])).buffer(-folga, join_style="mitre").intersection(zona)
            tom = np.clip(r.normal(0.80, 0.09), 0.5, 1.0) * np.array([1, r.uniform(0.96, 1.0), r.uniform(0.90, 1.0)])
            du = r.uniform(0, 3, 2)
            for p in shapely.get_parts(g):
                if p.geom_type != "Polygon" or p.area < 0.06:
                    continue
                p = shapely.geometry.polygon.orient(p.simplify(0.01))
                a = np.asarray(p.exterior.coords)[:-1]
                dz = r.uniform(-0.012, 0.012)
                P = [(*k, z(*k) + dz) for k in a]
                m.face(P, mat, (0, 0, 1), uv=a + du, cor=tom)
                for i in range(len(a)):
                    j = (i + 1) % len(a)
                    m.face([P[i], P[j], (*a[j], P[j][2] - fundo), (*a[i], P[i][2] - fundo)], mat, (a[j][1] - a[i][1], a[i][0] - a[j][0], 0), cor=tom * 0.75)
        t += h


ADRO = [(-10.15, -5.9), (-8.0, -5.75), (14.6, -4.5), (15.0, 5.0), (8.2, 5.9), (-8.0, 5.9), (-10.15, 6.0)]
ESC0, ESC1, DEGRAUS = D.cena((-17.6, -13.0)), D.cena((-32.4, -4.6)), 9


def planta_adro():
    return shapely.Polygon([pt(*p) for p in ADRO])


def corpo():
    return shapely.union_all([shapely.Polygon([pt(a, b) for a, b in ((A0, -MEIA), (A1, -MEIA), (A1, MEIA), (A0, MEIA))]),
                              shapely.Polygon([pt(a, b) for a, b in ((A1 - 0.3, -MEIA_C), (A2, -MEIA_C), (A2, MEIA_C), (A1 - 0.3, MEIA_C))])])


def planta_escadaria():
    d = unit(ESC1 - ESC0)
    n = np.array([-d[1], d[0]])
    return shapely.Polygon([ESC0 + n * 3.4, ESC0 - n * 6.2, ESC1 - n * 6.2, ESC1 + n * 3.4])


def escadaria(m, cota, r):
    """Nove degraus largos de laje a passo de c. 1,7 m, com o lancil de pedras compridas à frente e relva nas juntas."""
    d = unit(ESC1 - ESC0)
    n = np.array([-d[1], d[0]])
    L = np.linalg.norm(ESC1 - ESC0)
    passo = L / DEGRAUS
    for k in range(DEGRAUS):
        s0, s1 = k * passo, (k + 1) * passo
        w0, w1 = 2.9 + r.uniform(-0.3, 0.3), 5.7 + r.uniform(-0.4, 0.3)

        def z(x, y, s0=s0):
            s = (np.array([x, y]) - ESC0) @ d
            return cota(x, y) + 0.02 + 0.15 * np.clip((s - s0) / passo, 0, 1)
        zona = shapely.Polygon([ESC0 + d * s0 + n * w0, ESC0 + d * s0 - n * w1, ESC0 + d * (s1 - 0.42) - n * w1, ESC0 + d * (s1 - 0.42) + n * w0])
        m.prisma(zona.buffer(0.02), lambda x, y: z(x, y) - 0.20, lambda x, y: z(x, y) - 0.028, "junta_adro")
        _lajes(m, zona, n, z, r, folga=0.03, falta=0.16)
        lancil = shapely.Polygon([ESC0 + d * (s1 - 0.42) + n * w0, ESC0 + d * (s1 - 0.42) - n * w1, ESC0 + d * s1 - n * w1, ESC0 + d * s1 + n * w0])
        _lajes(m, lancil, n, lambda x, y: z(x, y) + 0.01, r, fundo=0.40, prof=(0.43, 0.44), comp=(1.1, 2.2), folga=0.012)


def construir(grupo, medidas, cota=lambda x, y: CHAO):
    materiais()
    r = np.random.default_rng(1239)
    m = Malha(["pedra_smiguel", "granito_claro", "granito_escuro", "madeira_verde", "telha_igreja", "rufo_zinco", "vao_escuro"],
              {"pedra_smiguel": 4.0, "granito_claro": 1.5, "granito_escuro": 1.5, "telha_igreja": 3.0})
    zf = 30.6
    O = Quadro((*pt(A0, 0), 0), (*-V, 0))            # frontaria: s = −b, para a direita de quem olha
    S = Quadro((*pt(0, -MEIA), 0), (*U, 0))          # s = a
    N = Quadro((*pt(0, MEIA), 0), (*-U, 0))          # s = −a
    Ec = Quadro((*pt(A2, 0), 0), (*V, 0))            # s = b
    En = Quadro((*pt(A1, 0), 0), (*V, 0))
    Sc, Nc = Quadro((*pt(0, -MEIA_C), 0), (*U, 0)), Quadro((*pt(0, MEIA_C), 0), (*-U, 0))

    # ---- frontaria (088, 092)
    zi, zn = 34.55, 34.68                            # impostas e nascença dos arcos
    emp = shapely.Polygon([(-MEIA, zf), (MEIA, zf), (MEIA, topo(MEIA)), (0, topo(0)), (-MEIA, topo(MEIA))])
    mis = 0.27                                       # mísulas de quarto de círculo nos cantos da porta
    porta = ret(-0.825, SOLEIRA, 0.825, 34.50)
    for sg in (-1, 1):
        canto = shapely.Polygon([(sg * 0.825, 34.50), (sg * (0.825 - mis), 34.50)] + [(sg * (0.825 - mis * math.cos(a)), 34.50 - mis * math.sin(a)) for a in np.linspace(0, math.pi / 2, 7)][::-1])
        canto = shapely.Polygon([(sg * 0.825, 34.505), (sg * (0.825 - mis), 34.505)] + [(sg * (0.825 - mis * math.cos(a)), 34.505 - mis * math.sin(a)) for a in np.linspace(0, math.pi / 2, 7)])
        porta = porta.difference(canto)
    folhas = dict(p=porta, prof=0.22, mat="granito_claro", fundo="madeira_verde")
    dentro = dict(p=porta_arco(0, SOLEIRA, zn, 1.10), prof=0.24, mat="granito_claro", fundo="granito_claro", vaos=[folhas])
    fresta = dict(p=ret(-0.10 - 0.10, 37.10, -0.10 + 0.10, 37.95), prof=0.40, mat="pedra_smiguel", fundo="vao_escuro")
    furos = [dict(p=ret(3.40 - 0.09, z, 3.40 + 0.09, z + 0.17), prof=0.25, fundo="vao_escuro") for z in (34.72, 35.12)]
    vol = dict(p=shapely.union_all([porta_arco(0, SOLEIRA, zn, 1.52)]), prof=0.07, mat="granito_claro", fundo="granito_claro", vaos=[dentro])
    m.pano(emp, O, "pedra_smiguel", [vol, fresta] + furos)
    _tabuas(m, O.fora(-0.07 - 0.24), 0.0, 1.65, SOLEIRA, 34.2, 0.22, folhas=2)
    # friso saliente de lóbulos: fecho a 236,55
    ext = 36.55 - zn
    k = 13
    ang = np.linspace(0, math.pi, k * 8 + 1)
    lob = lambda a, b0, b1: b0 + (b1 - b0) * np.abs(np.sin(k * a))
    fora = [(ext * math.cos(a), zn + ext * math.sin(a)) for a in ang]
    den = [(q * math.cos(a), zn + q * math.sin(a)) for a, q in zip(ang, lob(ang, 1.52, 1.62))]
    m.extrusao(shapely.Polygon(fora + den[::-1]).buffer(0), O, 0.0, 0.17, "granito_escuro")
    m.extrusao(shapely.Polygon([(p[0] * 0.98 / 1, zn + (p[1] - zn) * 0.98) for p in fora] + [(1.72 * math.cos(a), zn + 1.72 * math.sin(a)) for a in ang[::-1]]).buffer(0), O, 0.17, 0.23, "granito_escuro")
    # juntas das aduelas do arco liso
    for a in np.linspace(0, math.pi, 10)[1:-1]:
        c, s = math.cos(a), math.sin(a)
        g = shapely.LineString([(1.115 * c, zn + 1.115 * s), (1.505 * c, zn + 1.505 * s)]).buffer(0.006, cap_style="flat")
        m.poli(g, O, "granito_escuro", -0.066)
    # impostas até b ±2,0 e mísulas à cota 235,9
    for sg in (-1, 1):
        m.extrusao(ret(min(sg * 1.06, sg * 2.0), zi - 0.10, max(sg * 1.06, sg * 2.0), zi + 0.12), O, -0.05, 0.13, "granito_claro")
    for s, z in ((-1.98, 36.02), (1.98, 36.02), (-4.0, 36.05), (3.5, 36.05)):
        _modilhao(m, O, s, z, 0.24, 0.36, 0.34, "granito_escuro", redondo=True)
    # soleira e degrau de 0,2 m
    m.caixa(O, -1.05, 1.05, 31.3, SOLEIRA, -0.32, 0.16, "granito_claro")
    m.caixa(O, -1.45, 1.55, 31.3, SOLEIRA - 0.17, 0.0, 0.62, "granito_claro")
    _soco(m, O, -MEIA - 0.12, -1.2, r, zf, cota=cota)
    _soco(m, O, 1.2, MEIA + 0.2, r, zf, cota=cota)
    _cruz(m, O, ZC, d=-0.2)

    # ---- flanco sul (088, 087): porta, fresta, goteira com mísulas
    par = lambda a0, a1, meia, zc, sg: shapely.box(min(sg * a0, sg * a1), zf, max(sg * a0, sg * a1), topo(meia, zc))
    vs = [dict(p=ret(-0.9, 31.80, 0.1, 34.0), prof=0.30, mat="granito_claro", fundo="madeira_verde"), dict(p=ret(1.72, 35.2, 1.88, 36.0), prof=0.4, fundo="vao_escuro")]
    m.pano(par(A0, A1, MEIA, ZC, 1), S, "pedra_smiguel", vs)
    _tabuas(m, S, -0.4, 1.0, 31.80, 34.0, 0.30)
    m.caixa(S, A0 + 0.6, A1 - 0.5, 35.44, 35.53, 0.0, 0.10, "granito_claro")
    for a in np.linspace(A0 + 1.4, A1 - 1.6, 5):
        _modilhao(m, S, a, 35.44, 0.26, 0.38, 0.34, "granito_claro", redondo=True)
    _soco(m, S, A0 - 0.1, A1, r, zf, [(-1.05, 0.25)], cota=cota)

    # ---- flanco norte (100): duas frestas, porta e dois arcossólios
    vn = [dict(p=ret(-a - 0.08, 35.5, -a + 0.08, 36.7), prof=0.4, fundo="vao_escuro") for a in (3.4, -4.0)]
    vn.append(dict(p=ret(-0.2 - 0.375, 32.0, -0.2 + 0.375, 33.9), prof=0.30, mat="granito_claro", fundo="madeira_verde"))
    vn.append(dict(p=porta_arco(-2.7, 33.0, 33.85, 0.75, 14), prof=0.45, mat="granito_claro", fundo="pedra_smiguel"))
    vn.append(dict(p=porta_arco(2.6, 33.0, 33.75, 1.10, 14), prof=0.18, mat="granito_claro", fundo="pedra_smiguel",
                   vaos=[dict(p=porta_arco(2.35, 33.0, 33.70, 0.72, 14), prof=0.35, mat="granito_claro", fundo="pedra_smiguel")]))
    m.pano(par(A0, A1, MEIA, ZC, -1), N, "pedra_smiguel", vn)
    _tabuas(m, N, -0.2, 0.75, 32.0, 33.9, 0.30)
    m.caixa(N, 1.65, 3.05, 32.99, 33.35, -0.50, -0.20, "granito_escuro")   # arca do arcossólio duplo
    for a in np.arange(A0 + 1.2, A1 - 0.8, 1.9):
        _modilhao(m, N, -a, 35.98, 0.16, 0.22, 0.20, "granito_escuro")
    _soco(m, N, -A1, -A0 + 0.1, r, zf, [(-0.72, 0.32)], cota=cota)

    # ---- empena nascente da nave e capela-mor
    m.pano(shapely.Polygon([(-MEIA, zf), (MEIA, zf), (MEIA, topo(MEIA)), (0, topo(0)), (-MEIA, topo(MEIA))]), En, "pedra_smiguel")
    m.pano(shapely.Polygon([(-MEIA_C, zf), (MEIA_C, zf), (MEIA_C, topo(MEIA_C, ZCC)), (0, topo(0, ZCC)), (-MEIA_C, topo(MEIA_C, ZCC))]), Ec, "pedra_smiguel",
           [dict(p=ret(-0.26, 34.55, -0.14, 35.80), prof=0.35, fundo="vao_escuro")])
    m.pano(par(A1 - 0.1, A2, MEIA_C, ZCC, 1), Sc, "pedra_smiguel")
    m.pano(par(A1 - 0.1, A2, MEIA_C, ZCC, -1), Nc, "pedra_smiguel")
    _soco(m, Ec, -MEIA_C, MEIA_C, r, zf, cota=cota)
    _soco(m, Sc, A1, A2, r, zf, cota=cota)
    _soco(m, Nc, -A2, -A1, r, zf, cota=cota)
    # cachorrada sob os beirados, a passo de 0,95 m, com a tabela por cima
    for q, a0, a1, meia, zc, sg in ((S, A0, A1, MEIA, ZC, 1), (N, A0, A1, MEIA, ZC, -1), (Sc, A1, A2, MEIA_C, ZCC, 1), (Nc, A1, A2, MEIA_C, ZCC, -1)):
        zt = topo(meia, zc) - 0.13
        n = int(round((a1 - a0 - 0.5) / 0.95))
        for a in np.linspace(a0 + 0.30, a1 - 0.30, n + 1):
            _modilhao(m, q, sg * a, zt, 0.20, 0.30, 0.24, "granito_escuro")
        m.caixa(q, min(sg * a0, sg * a1), max(sg * a0, sg * a1), zt, zt + 0.12, 0.0, 0.25, "pedra_smiguel")
        m.poli(ret(min(sg * a0, sg * a1), 0, max(sg * a0, sg * a1), 0.25), Quadro(q.p(0, zt, 0), q.eu, q.en), "pedra_smiguel", n=(0, 0, -1))
    _telhado(m, A0 - 0.02, A1 + 0.02, MEIA, ZC)
    _telhado(m, A1 - 0.05, A2 + 0.02, MEIA_C, ZCC)
    m.objeto("Igreja_Sao_Miguel", "igreja", grupo)

    # ---- adro de lajes e escadaria para poente
    m = Malha(["laje_adro", "junta_adro"], {"laje_adro": 1.5})
    zona = planta_adro().difference(corpo().buffer(-0.05))
    za = lambda x, y: max(cota(x, y) + 0.05, CHAO + 0.02 if U @ [x, y] < A0 + 0.3 else 0)
    _lajes(m, zona, -V, za, r, fundo=0.30)
    m.prisma(zona, lambda x, y: za(x, y) - 0.30, lambda x, y: za(x, y) - 0.03, "junta_adro")
    escadaria(m, cota, r)
    m.objeto("Igreja_Adro", "igreja", grupo)
    medidas["igreja"] = {"cumeeira_nave": ZC + D.ZREF, "cumeeira_capela": ZCC + D.ZREF, "porta": [1.65, 232.0, 234.5], "fecho_friso": zn + ext + D.ZREF,
                         "adro": CHAO + D.ZREF, "soleira": SOLEIRA + D.ZREF, "degraus_escadaria": DEGRAUS}
