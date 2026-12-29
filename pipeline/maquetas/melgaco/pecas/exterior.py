"""Exterior a norte e nascente: escadarias de pedra larga com muros, muros de suporte, lago, canteiros, peças da
Porta de Baixo (canteiro, guia), mobiliário do pátio e os projetores de aço corten ao pé da cerca."""
import math

import numpy as np
import shapely
from scipy import ndimage as ndi
from scipy.spatial import Delaunay

from . import env_planta as ep
from .comum import MED, Malha, QuadroCurvo, unit
from .env_materiais import GRAO, criar
from .env_pedra import bloco, caixa, pano

EXT = MED["l_exterior"]


def cor_muro(tom=0.60, quente=1.0, liquen=0.35):
    def f(s, z, rng):
        c = np.array([1.0, 0.975 * quente, 0.94 * quente]) * tom * (1 + rng.normal(0, 0.07))
        return np.clip(c / GRAO, 0, 1), ("liquen_env" if rng.random() < liquen else None)
    return f


def murete(ctx, m, pts, esp, zt, rng, cor, capa=True, zb=None, fiada=(0.22, 0.34), comp=(0.35, 0.8), rel=0.03, so_esq=False, cheio=False):
    """Muro baixo de duas faces ao longo de pts (x, y), com o topo zt (lista de cotas nos pontos) e capa de lajes."""
    P = np.asarray(pts, float)
    zt = np.asarray(zt, float)
    t = unit(np.gradient(P, axis=0))
    n = np.stack([t[:, 1], -t[:, 0]], 1)
    A, B = P + n * esp / 2, P - n * esp / 2
    QA, QB = QuadroCurvo(A, suave=1), QuadroCurvo(B[::-1], suave=1)
    sA, sB = np.array([QA.de_xy(p) for p in A]), np.array([QB.de_xy(p) for p in B])
    hc = 0.14 if capa else 0.0

    def chao(Q):
        def f(s):
            s = np.asarray(s, float)
            q = [Q.pos(s, 0 * s, 0 * s + d) for d in (0.05, 0.35)]
            return np.minimum(*[ctx.chao(k[..., 0], k[..., 1]) for k in q]) - 0.35
        return f
    oA, oB = np.argsort(sA), np.argsort(sB)
    extra = {"ajusta": True, "dentes": 1.0} if cheio else {}      # cheio: a pedra chega à capa mesmo onde o topo desce
    if not so_esq:      # so_esq: muro de suporte, com a outra face enterrada
        pano(m, QA, 0, QA.L, zb or chao(QA), lambda s: np.interp(s, sA[oA], zt[oA]) - hc, cor, rng, fiada=fiada, comp=comp, rel=rel, coroa=None if capa else 0.3, **extra)
    pano(m, QB, 0, QB.L, zb or chao(QB), lambda s: np.interp(s, sB[oB], zt[oB]) - hc, cor, rng, fiada=fiada, comp=comp, rel=rel, coroa=None if capa else 0.3, **extra)
    # topos do muro
    for k, sg in ((0, -1), (-1, 1)):
        e = t[k] * sg
        a, b = (A[k], B[k]) if sg > 0 else (B[k], A[k])
        z0 = float(ctx.chao(*(P[k] + e * 0.1))) - 0.35
        q = np.array([(*b, z0), (*a, z0), (*a, zt[k] - hc), (*b, zt[k] - hc)])
        if np.cross(q[1] - q[0], q[2] - q[0])[:2] @ e < 0:
            q = q[::-1]
        c, mt = cor(0, 0, rng)
        m.plana(q, c, mt or "granito_env", metros=2.4)
    # capa: lajes compridas ao correr do muro
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    s = 0.0
    e = esp / 2 + 0.05
    while s < L[-1] - 0.05:
        s1 = min(s + (rng.uniform(0.7, 1.2) if capa else 0.4), L[-1])
        if L[-1] - s1 < 0.3:
            s1 = L[-1]
        a, b = (np.array([np.interp(x, L, P[:, 0]), np.interp(x, L, P[:, 1])]) for x in (s + 0.008, s1 - 0.008))
        za, zb_ = np.interp(s, L, zt), np.interp(s1, L, zt)
        u = unit(b - a)
        w = np.array([u[1], -u[0]])
        j = rng.uniform(-0.015, 0.015)
        c, mt = cor(0, 0, rng)
        h = 0.18 if capa else 0.10
        bloco(m, [(*(a + w * e), za - h + j), (*(b + w * e), zb_ - h + j), (*(b - w * e), zb_ - h + j), (*(a - w * e), za - h + j),
                  (*(a + w * (e - 0.02)), za + j), (*(b + w * (e - 0.02)), zb_ + j), (*(b - w * (e - 0.02)), zb_ + j), (*(a - w * (e - 0.02)), za + j)],
              mt or "granito_env", np.clip(c * 1.05, 0, 1), desvio=rng.random(2))
        s = s1


def degraus(m, a, b, larg, n, rng):
    """Lanço de n degraus de lajes inteiras de granito, entre a (x, y, z) em cima ou em baixo e b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a[2] > b[2]:
        a, b = b, a
    d = b[:2] - a[:2]
    L = float(np.linalg.norm(d))
    t = d / L
    w = np.array([t[1], -t[0]])
    p, h = L / n, (b[2] - a[2]) / n
    for i in range(n):
        z = a[2] + h * (i + 1)
        s0, s1 = i * p - 0.03, (i + 1) * p + (0.25 if i < n - 1 else 0.0)
        x = -larg / 2
        while x < larg / 2 - 1e-6:
            e = min(x + rng.uniform(0.9, 1.5), larg / 2)
            if larg / 2 - e < 0.4:
                e = larg / 2
            j = rng.uniform(-0.008, 0.008, 2)
            c = np.array([0.60, 0.585, 0.555]) * (1 + rng.normal(0, 0.05)) / GRAO
            q = [a[:2] + t * s + w * o for s, o in ((s0, x + 0.005), (s1, x + 0.005), (s1, e - 0.005), (s0, e - 0.005))]
            q2 = [k + t * (0.02 if i_ in (0, 3) else 0) for i_, k in enumerate(q)]
            bloco(m, [(*k, z - h - 0.35) for k in q] + [(*k, z + j[0]) for k in q2], "liquen_env" if rng.random() < 0.25 else "granito_env", c, desvio=rng.random(2))
            x = e


def _lado(nome, sg, folga=0.25, ext=(0.0, 0.0)):
    """Eixo do muro de um lado do lanço (sg = +1 à direita de quem vai de `de` para `para`)."""
    a, b, larg, _ = ep.LANCOS[nome]
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = unit(b[:2] - a[:2])
    w = np.array([t[1], -t[0]]) * sg * (larg / 2 + folga)
    return [a[:2] - t * ext[0] + w, b[:2] + t * ext[1] + w], [a[2], b[2]]


def escadarias(ctx):
    rng = np.random.default_rng(82)
    m = Malha(["granito_env", "liquen_env", "junta_env", "topo_env"])
    for nome, (a, b, larg, n) in ep.LANCOS.items():
        meio = (np.asarray(a[:2]) + np.asarray(b[:2])) / 2
        if not ep.DISCO.buffer(-0.6).contains(shapely.Point(meio)):
            continue
        if not ep.DISCO.buffer(-0.4).contains(ep.lanco(nome)):     # o lanço que a base corta fica até onde cabe
            continue
        degraus(m, a, b, larg, n, rng)
    C = cor_muro(0.62, 0.99, 0.45)

    def muro(pts, zs, esp=0.45):
        g = shapely.LineString(pts).segmentize(1.0).intersection(ep.DISCO.buffer(-0.45))     # a base corta-o a direito
        g = max((k for k in shapely.get_parts(g) if k.geom_type == "LineString"), key=lambda k: k.length, default=None)
        if g is None or g.length < 1.2:
            return
        q = np.array(g.coords)
        L = [shapely.LineString(pts).project(shapely.Point(p)) for p in pts]
        s = [shapely.LineString(pts).project(shapely.Point(p)) for p in q]
        murete(ctx, m, q, esp, np.interp(s, L, zs), rng, C)
    H = 0.80
    # NE: L do caminho ao parque, com o muro de nascente a contornar o patamar
    e1, z1 = _lado("NE1", -1)
    d1, _ = _lado("NE1", 1)
    muro([e1[0], e1[1], (26.2, 26.3)], [z1[0] + H, z1[1] + H, 185.7 + H])
    muro([(26.2, 26.3), (28.5, 21.2), (28.9, 18.0), (27.9, 16.9)], [185.7 + H] * 4)
    muro([d1[0], d1[1]], [z1[0] + H, z1[1] + H])
    e2, z2 = _lado("NE2", -1)
    d2, _ = _lado("NE2", 1)
    for q in (e2, d2):
        muro(q, [z2[0] + H, z2[1] + H])
    # NO: do lago ao terreiro da porta norte e daí à plataforma NO
    e, z = _lado("NO1", 1)                      # nascente: encosta ao lago e abre em curva no pé
    muro([(-27.6, 45.4), (-28.6, 44.6), e[0], e[1], (-28.2, 36.2), (-29.8, 35.6), (-31.2, 35.4)],
         [180.2, 180.7, z[0] + 0.9, z[1] + H, 182.6 + H, 183.0 + H, 183.2 + H])
    o, _ = _lado("NO1", -1)
    muro([o[0], o[1], (-31.3, 38.9)], [z[0] + 0.75, z[1] + H, 182.7 + H])
    a, z = _lado("NO2", 1)
    muro([a[0], a[1], (-36.6, 39.4), (-38.3, 37.8)], [z[0] + H, z[1] + H, 184.2 + H, 184.2 + H])
    b, _ = _lado("NO2", -1)
    muro([b[0], b[1]], [z[0] + H, z[1] + H])
    a, z = _lado("NO4", -1)                      # lado de fora; por dentro é a própria muralha
    muro([a[0], a[1]], [z[0] + 0.75, z[1] + 0.75], 0.5)
    # terreiro da porta norte: muro baixo a norte (85)
    c = np.array(EXT["terreiro_porta_norte"]["contorno"], float)
    muro([c[1], c[2], c[3], (-39.6, 35.3)], [185.75] * 4, 0.45)
    # caminho ao pé da cerca: muro de suporte baixo a norte e nascente (03, 09)
    muro([(5.4, 34.0), (8.7, 30.2), (12.1, 26.4), (15.6, 23.4)], [189.55, 189.35, 189.1, 188.9], 0.45)
    muro([(19.6, 20.1), (22.6, 15.8), (25.0, 11.4)], [188.55, 188.35, 188.15], 0.45)
    # E: muro de pedra a suster o jardim de baixo da pentagonal e o canto do jardim (03, 56, 77)
    muro([(25.4, 11.6), (28.6, 9.4), (31.4, 6.6)], [187.6, 186.6, 185.6], 0.55)
    # muros de suporte medidos no LiDAR (env_planta.SUPORTES): a face à vista é a do lado de baixo
    CS = cor_muro(0.55, 0.985, 0.30)
    for linha, alto in ep.SUPORTES.values():
        if alto is None:
            continue
        g = max(shapely.get_parts(shapely.LineString(linha).segmentize(0.9).intersection(ep.DISCO.buffer(-0.45))), key=lambda k: k.length)
        q = np.array(g.coords)
        t = unit(np.gradient(q, axis=0))
        cima = q + np.stack([t[:, 1], -t[:, 0]], 1) * 0.6
        zt = ndi.gaussian_filter1d(np.array([float(ctx.chao(*p)) for p in cima]), 1.2, mode="nearest") + alto
        # ao lado da escada O1 o chão está 45 cm abaixo dos degraus: a capa acompanha o lanço (81)
        zt = zt + 0.40 * shapely.contains_xy(ep.lanco("O1", 0.6), *cima.T)
        murete(ctx, m, q, 0.56, zt, rng, CS, fiada=(0.40, 0.52), comp=(0.6, 1.3), so_esq=alto < 0.2, cheio=True)
    # o lado de fora da escada do parque
    o, z = _lado("P1", -1, 0.25, (0.0, 0.3))
    q = np.array(shapely.LineString(o).segmentize(1.0).coords)
    murete(ctx, m, q, 0.4, np.linspace(z[0] + 0.7, z[1] + 0.5, len(q)), rng, CS, cheio=True)
    m.objeto("Escadarias", ctx.MATS, "caminhos", ctx.GRUPOS["Envolvente"])


def lago(ctx):
    m = Malha(["agua_env", "granito_env", "liquen_env", "lisa_env"])
    g = ep.LAGO
    zc = EXT["lago"]["cota_agua"]
    # água: malha de 1,2 m sem lascas, com pontos no meio (os do bordo ficam debaixo do lancil)
    ga = g.buffer(0.1).simplify(0.04)
    x0, y0, x1, y1 = ga.bounds
    gx, gy = (q.ravel() for q in np.meshgrid(np.arange(x0, x1, 1.2), np.arange(y0, y1, 1.2)))
    ok = shapely.contains_xy(ga.buffer(-0.5), gx, gy)
    pts = np.vstack([shapely.get_coordinates(shapely.segmentize(ga.exterior, 1.0))[:-1], np.column_stack([gx[ok], gy[ok]])])
    T = Delaunay(pts).simplices
    a, b, c = (pts[T[:, k]] for k in range(3))
    dobro = (b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0]
    T = np.where(dobro[:, None] > 0, T, T[:, ::-1])[(np.abs(dobro) > 0.01) & shapely.contains_xy(ga, *((a + b + c) / 3).T)]
    m.juntar(np.column_stack([pts, np.full(len(pts), zc)]), (0, 0, 1), pts / 4.0, (1, 1, 1), T.tolist(), "agua_env")
    rng = np.random.default_rng(5)
    q = np.array(shapely.segmentize(g.buffer(0.18, quad_segs=2).simplify(0.05).exterior, 0.9).coords)
    esc = shapely.union_all([ep.lanco("NO1", 0.6)])
    for a, b in zip(q[:-1], q[1:]):
        if np.linalg.norm(b - a) < 0.08 or esc.distance(shapely.LineString([a, b])) < 0.1:
            continue
        t = unit(b - a)
        n = np.array([t[1], -t[0]]) * EXT["lago"]["lancil"] / 2
        c = np.array([0.55, 0.54, 0.50]) * (1 + rng.normal(0, 0.06)) / GRAO
        bloco(m, [(*(p + s), z) for z in (179.0, 180.02) for p, s in ((a + t * 0.01, n), (b - t * 0.01, n), (b - t * 0.01, -n), (a + t * 0.01, -n))], "granito_env", c)
    # nenúfares
    x0, y0, x1, y1 = g.bounds
    for _ in range(60):
        x, y, r = rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(0.14, 0.30)
        if g.buffer(-0.5).contains(shapely.Point(x, y)) and math.sin(x * 0.8) + math.cos(y * 1.1) > 0.1:
            k = np.linspace(0.2, 6.1, 9)
            m.plana(np.column_stack([x + r * np.cos(k), y + r * np.sin(k), np.full(9, zc + 0.012)]), np.array([0.34, 0.45, 0.22]) * rng.uniform(0.85, 1.15), "lisa_env")
    m.objeto("Lago", ctx.MATS, "terreno", ctx.GRUPOS["Envolvente"])


def largo_porta_baixo(ctx):
    """Canteiro de pedra (floreira) ao pé da muralha à esquerda da porta e a floreira solta do passeio (68, 72, 73)."""
    rng = np.random.default_rng(68)
    m = Malha(["granito_env", "liquen_env", "junta_env", "topo_env", "lisa_env"])
    C = cor_muro(0.60, 0.98, 0.5)

    def muro(pts, z, esp=0.42):
        q = np.array(shapely.LineString(pts).segmentize(1.2).coords)
        murete(ctx, m, q, esp, np.full(len(q), z), rng, C, fiada=(0.18, 0.26), comp=(0.3, 0.6))
    z = float(ctx.chao(-98.4, -6.0))
    muro([(-93.9, -9.1), (-97.65, -9.25)], z + 0.90)          # a cabeça do canteiro, em L (V11)
    muro([(-97.75, -9.0), (-98.25, -7.05)], z + 0.90)
    muro([(-99.2, -20.2), (-100.4, -22.6), (-101.4, -25.4)], z + 0.62)       # a floreira dos ciprestes, a sul do bloco
    muro(ep.FLOREIRA_PB, float(ctx.chao(-103.0, -5.6)) + 0.85, 0.40)
    m.objeto("Floreiras", ctx.MATS, "caminhos", ctx.GRUPOS["Envolvente"])


def objetos(ctx):
    """Totem e projetores do pátio, caixas de aço corten ao pé da cerca, grade da porta norte, bancos do parque."""
    m = Malha(["lisa_env", "ferro_env", "corten_env"])
    z = lambda c: float(ctx.chao(*c))  # noqa: E731
    for o in MED["d_objetos_patio"]:
        c = np.array(o["centro"], float)
        if o["o"].startswith("totem"):
            caixa(m, c, (1, 0.25), 0.55, 0.12, z(c) - 0.1, z(c) + o["altura"], "lisa_env", (0.20, 0.20, 0.21), 0.05)
        elif o["o"].startswith("projetor"):
            caixa(m, c, (1, 0.4), 0.55, 0.40, z(c) - 0.1, z(c) + 0.38, "ferro_env", (1, 1, 1), 0.08)
        elif o["o"].startswith("tampa"):
            caixa(m, c, (1, 0.2), 0.7, 0.7, z(c) - 0.05, z(c) + 0.03, "corten_env", (1, 1, 1))
    cc = np.array(ctx.cerca.centroid.coords[0])
    for p in [[-13.5, 32.4], [9.2, 27.8], [12.5, 20.8], [1.5, 31.6], [16.6, 17.0]]:
        c = np.array(p, float)
        q = ctx.cerca.exterior.interpolate(ctx.cerca.exterior.project(shapely.Point(c)))
        c = np.array([q.x, q.y]) + unit(np.array([q.x, q.y]) - cc) * 0.75
        n = unit(c - cc)
        caixa(m, c, (-n[1], n[0]), 0.80, 0.60, z(c) - 0.1, z(c) + 0.62, "corten_env", (1, 1, 1), 0.06)
    # grade junto ao pano, à direita da porta norte por dentro (85)
    a, b = np.array([-42.0, 28.45]), np.array([-42.35, 26.55])
    za = z((a + b) / 2)
    caixa(m, (a + b) / 2, b - a, 2.1, 0.55, za - 0.3, za + 0.22, "lisa_env", (0.66, 0.655, 0.63))
    for k in np.linspace(0, 1, 15):
        p = a + (b - a) * k
        m_ = 0.03 if k in (0, 1) else 0.014
        caixa(m, p, b - a, 2 * m_, 2 * m_, za + 0.2, za + 2.35, "ferro_env", (1, 1, 1))
    for h in (0.35, 1.2, 2.3):
        caixa(m, (a + b) / 2, b - a, 1.95, 0.035, za + h, za + h + 0.045, "ferro_env", (1, 1, 1))
    # bancos do parque (azuis, em cinzento-azulado escuro)
    for x, y in EXT["parque"]["bancos_azuis"]:
        c = np.array([x, y])
        if ep.DISCO.buffer(-1.5).contains(shapely.Point(c)):
            caixa(m, c, (1, 0.05), 1.8, 0.45, z(c) + 0.36, z(c) + 0.44, "lisa_env", (0.16, 0.30, 0.52))
            for s in (-0.7, 0.7):
                caixa(m, c + [s, 0], (1, 0), 0.10, 0.40, z(c) - 0.05, z(c) + 0.36, "ferro_env", (1, 1, 1))
    m.objeto("Mobiliario", ctx.MATS, "caminhos", ctx.GRUPOS["Envolvente"])


def largo_porta_norte(ctx):
    """Muro de pedra miúda encostado à esquerda do arco, entre a casa térrea e a porta (85), e os degraus curvos à direita."""
    rng = np.random.default_rng(85)
    m = Malha(["granito_env", "liquen_env", "junta_env", "topo_env"])
    C = lambda s, z, r: (np.clip(np.array([0.43, 0.41, 0.375]) * (1 + r.normal(0, 0.12)) / GRAO, 0, 1), None)  # noqa: E731
    p = np.array([(-49.98, 29.3), (-49.95, 28.2), (-49.9, 26.9)])
    murete(ctx, m, p, 0.45, [188.0, 188.0, 187.8], rng, C, capa=False, fiada=(0.10, 0.20), comp=(0.12, 0.34), rel=0.05)
    # degraus curvos: três lajes em leque junto da grade
    c0 = np.array([-42.5, 25.6])
    for i, r in enumerate((1.25, 0.90)):
        z = float(ctx.chao(-44.2, 25.4)) + 0.13 * (i + 1)
        a = np.linspace(math.radians(95), math.radians(265), 9)
        for a0, a1 in zip(a[:-1], a[1:]):
            q = [c0, c0 + r * np.array([math.cos(a0), math.sin(a0)]), c0 + r * np.array([math.cos(a1), math.sin(a1)])]
            q = [q[0] + (q[1] - q[0]) * 0.05, q[1], q[2], q[0] + (q[2] - q[0]) * 0.05]
            bloco(m, [(*k, z - 0.4) for k in q] + [(*k, z) for k in q], "granito_env", np.array([0.62, 0.61, 0.58]) / GRAO)
    m.objeto("Largo_porta_norte", ctx.MATS, "caminhos", ctx.GRUPOS["Envolvente"])


def construir(ctx):
    criar()
    escadarias(ctx)
    lago(ctx)
    largo_porta_baixo(ctx)
    largo_porta_norte(ctx)
    objetos(ctx)
