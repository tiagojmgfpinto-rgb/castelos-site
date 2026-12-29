"""Árvores e arbustos da envolvente, por instâncias, com as formas de Castro Laboreiro (castro-laboreiro/pecas/plantas.py).

Árvores nas posições, alturas e copas do LiDAR 2025 (l_exterior.arvores); arbustos densos nos taludes, canteiros e ao pé da
muralha (fotografias 56, 64, 65, 66, 68, 78, 79)."""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import shapely

from . import env_planta as ep
from . import vila
from .afloramentos import FORA
from .comum import MED, unit


def _castro(modulo):
    pasta = Path(__file__).resolve().parents[2] / "castro-laboreiro" / "pecas"
    if "pecas_castro" not in sys.modules:
        e = importlib.util.spec_from_file_location("pecas_castro", pasta / "__init__.py", submodule_search_locations=[str(pasta)])
        sys.modules["pecas_castro"] = importlib.util.module_from_spec(e)
        e.loader.exec_module(sys.modules["pecas_castro"])
    return importlib.import_module(f"pecas_castro.{modulo}")


PL = _castro("plantas")

# (miolo, ponta) em sRGB
CORES = {"arbusto": [((0.24, 0.33, 0.13), (0.42, 0.52, 0.22)), ((0.29, 0.36, 0.15), (0.49, 0.56, 0.26)), ((0.20, 0.29, 0.13), (0.35, 0.45, 0.20))],
         "avermelhado": [((0.30, 0.22, 0.13), (0.46, 0.34, 0.20))],
         "violeta": [((0.22, 0.29, 0.13), (0.44, 0.38, 0.60))],
         "alfazema": [((0.25, 0.31, 0.19), (0.40, 0.46, 0.33))],
         "cipreste": [((0.19, 0.29, 0.13), (0.37, 0.50, 0.23))]}
COPAS = [((0.21, 0.28, 0.10), (0.36, 0.45, 0.18)), ((0.17, 0.24, 0.10), (0.31, 0.39, 0.16)), ((0.24, 0.31, 0.12), (0.42, 0.49, 0.21))]
PROPORCOES = (1.3, 1.9, 2.7)      # altura a dividir pelo raio da copa


def copa_cheia(r, cor, ponta, prop, n, conica=False):
    """Folhosa de copa redonda e cheia, quase até ao chão (drone 03 e 09; 56, 77). Modela-se já com a proporção da árvore, para
    as folhas não esticarem ao alto quando se escala, e devolve-se com 1 m de altura e 1 m de raio."""
    base = 0.16 * prop
    if conica:
        L = [((0.10 * math.cos(2.4 * k), 0.10 * math.sin(2.4 * k), q * prop), (e, e, 0.42)) for k, (q, e) in
             enumerate([(0.09, 0.72), (0.20, 0.88), (0.32, 0.90), (0.45, 0.80), (0.58, 0.66), (0.71, 0.48), (0.83, 0.32), (0.92, 0.17)])]
        return _fechar(r, L, cor, ponta, prop, n, (0.05, 0.12), 0.9, 0.5, base * 0.5)
    c0, e0 = np.array([0, 0, (prop + base) / 2]), np.array([0.70, 0.70, (prop - base) / 2 * 0.86])
    L = [(c0, e0)]
    k = 13
    for i in range(k):              # gomos à volta da pele do volume principal
        q = 1 - 2 * (i + 0.5) / k
        a = 2.4 * i + r.uniform(-0.3, 0.3)
        d = np.array([math.sqrt(1 - q * q) * math.cos(a), math.sqrt(1 - q * q) * math.sin(a), q])
        e = r.uniform(0.30, 0.42)
        L.append((c0 + d * (e0 * 0.92 - [0, 0, 0.12]), np.array([e, e, e * 0.9])))
    return _fechar(r, L, cor, ponta, prop, n, (0.085, 0.15), 0.25, 0.75, base)


def _fechar(r, L, cor, ponta, prop, n, folha, sobe, desvio, base):
    a = PL.miolo(r, L, np.array(cor) * 0.9, cor, 2, 0.88, -9)
    g = PL.junta(a, PL.pelo(r, a, n, cor, ponta, folha, sobe, desvio, 0.6))
    V, F, C, N = (list(q) for q in g)
    j = len(V)
    for z, q in ((-0.05, 0.075), (base + 0.35, 0.05)):       # tronco
        for w in range(5):
            t = 2 * math.pi * w / 5
            V.append((q * math.cos(t), q * math.sin(t), z))
            N.append((math.cos(t), math.sin(t), 0.0))
            C.append((0.33, 0.29, 0.24))
    for w in range(5):
        a0, a1 = j + w, j + (w + 1) % 5
        F += [(a0, a1, a1 + 5), (a0, a1 + 5, a0 + 5)]
    V = np.array(V, float)
    V[:, 2] /= prop
    N = np.array(N, float)
    N[:, 2] *= prop
    return len(a[1]), (V, F, C, N)


def modelos(MATS):
    from kit.materiais import material
    from kit.texturas import imagem
    if "folhagem" not in MATS:
        rm = _castro("materiais").textura_ramagem()
        material("folhagem", (1, 1, 1), 0.95, None, True).use_backface_culling = True
        material("ramagem", (1, 1, 1), 0.95, imagem("ramagem", np.repeat(rm[..., None], 3, 2)), True).use_backface_culling = True
    r = np.random.default_rng(79)
    out = {}
    for tipo, cores in CORES.items():
        out[tipo] = []
        for i, (c, p) in enumerate(cores):
            for j in range(2):
                if tipo == "alfazema":
                    n, g = PL.moita(r, 170, c, p, 5, (0.035, 0.42), 1.0)
                elif tipo == "cipreste":       # tuia em cone largo, de folhagem miúda até ao chão (foto 68)
                    n, g = copa_cheia(r, c, p, 3.2, 2600, conica=True)
                else:                          # arbusto podado pelo tempo: domo cheio, com raminhos curtos na pele
                    a = PL.miolo(r, PL.lobos_moita(r, 6, 0.55), np.array(c) * 0.9, c, 2, 0.90, 0.0)
                    n, g = len(a[1]), PL.junta(a, PL.pelo(r, a, 420, c, p, (0.075, 0.15), 0.35, 0.6, 0.75))
                out[tipo].append(PL._malha(f"env_{tipo}_{i}{j}", *g, (MATS["ramagem"], MATS["folhagem"]), n, 0.95))
    for q in PROPORCOES:
        out[q] = [PL._malha(f"env_copa_{int(q * 10)}_{i}", *g, (MATS["ramagem"], MATS["folhagem"]), n, 0.45)
                  for i, (c, p) in enumerate(COPAS) for n, g in [copa_cheia(r, c, p, q, 1500)]]
    return out


def semear(g, passo, r, borda=0.0):
    """Pontos espalhados dentro de g, a mais ou menos `passo` metros uns dos outros."""
    g = g.buffer(-borda) if borda else g
    if g.is_empty:
        return np.zeros((0, 2))
    x0, y0, x1, y1 = g.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1 + passo, passo), np.arange(y0, y1 + passo, passo * 0.87))
    gx[1::2] += passo / 2
    q = np.column_stack([gx.ravel(), gy.ravel()]) + r.uniform(-0.38, 0.38, (gx.size, 2)) * passo
    return q[shapely.contains_xy(g, q[:, 0], q[:, 1])]


def construir(ctx):
    r = np.random.default_rng(1388)
    M = modelos(ctx.MATS)
    pai = ctx.GRUPOS["Vegetacao"]
    dentro = ep.DISCO.buffer(-0.2)
    pisos = shapely.union_all([ctx.classes[c] for c in ("calcada", "lajeado", "guia", "escadas", "asfalto") if c in ctx.classes])
    lancos = shapely.union_all([ep.lanco(n, 0.6) for n in ep.LANCOS] + [p for p, _ in ep.PATAMARES.values()])
    muros = shapely.union_all([ctx.cerca, vila.planta(), getattr(ctx, "casas", shapely.Polygon())])
    ocupado = shapely.union_all([pisos.buffer(0.1), lancos, muros.buffer(0.35)] + [shapely.Polygon(q[1]).buffer(-0.35) for q in FORA])
    n = {}

    def plantar(nome, g, tipo, passo, h, larg, sem, folga=0.35):
        g = g.intersection(dentro.buffer(-folga)).difference(ocupado.buffer(folga - 0.35 if folga > 0.35 else 0.0))
        q = semear(g, passo, r)
        if not len(q):
            return
        pts = [(x, y, float(r.uniform(*h)), float(r.uniform(*larg))) for x, y in q]
        n[nome] = PL.plantar(f"Vegetacao_{nome}", pts, M[tipo], ctx.chao, pai, sem, afunda=0.10)
    # taludes: arbustos densos, de alturas diferentes, com manchas de outra cor
    N, NE, E = ep.TALUDE_N, ep.TALUDE_NE, ep.TALUDE_E
    poente_n = N.intersection(shapely.box(-14, 30, -2.6, 46))
    plantar("Talude_N", poente_n, "arbusto", 0.95, (1.1, 2.0), (1.3, 1.7), 901, 0.6)
    plantar("Talude_N2", N.difference(poente_n), "arbusto", 1.25, (0.6, 1.2), (1.4, 1.9), 902, 0.5)
    plantar("Talude_NE", NE, "arbusto", 0.95, (1.1, 2.2), (1.3, 1.7), 903, 0.6)
    plantar("Talude_E", E, "arbusto", 1.0, (0.8, 1.5), (1.4, 1.8), 904, 0.5)
    plantar("Canteiro_NE", ep.CANTEIRO_NE, "arbusto", 0.9, (1.0, 1.7), (1.3, 1.6), 905, 0.45)
    plantar("Avermelhado", shapely.union_all([NE, ep.CANTEIRO_NE, N]), "avermelhado", 4.2, (0.9, 1.5), (1.0, 1.4), 906, 0.6)
    plantar("Violeta", shapely.union_all([E, shapely.box(-13, 41, 4, 45)]).intersection(ctx.classes["mato"]), "violeta", 3.1, (0.9, 1.6), (1.0, 1.3), 907, 0.6)
    verde = ctx.classes["mato"].difference(shapely.union_all([N, NE, E, ep.CANTEIRO_NE, ep.CANTEIRO_PB, ep.CANT_COMPRIDO])).difference(ctx.cerca)
    plantar("Quintais", verde, "arbusto", 1.7, (0.7, 1.7), (1.0, 1.4), 908, 0.5)
    plantar("Sebe_N", shapely.Polygon([(-28.2, 36.4), (-27.2, 33.0), (-18, 33.4), (-12, 35.2), (-12.8, 41.6), (-15.0, 39.4), (-17, 37.9), (-22, 38.3), (-26, 37.8), (-28.1, 38.4)]), "arbusto", 0.95, (1.0, 1.8), (1.2, 1.6), 915, 0.5)
    # ao pé da muralha da vila, por fora (68, 73) e no canteiro da Porta de Baixo
    F, _, _ = vila.linhas()
    pe = shapely.LineString(F[12:-6]).buffer(1.5, single_sided=False).difference(vila.planta(0.35))
    plantar("Pe_muralha", pe.difference(shapely.box(-62, 28, -20, 45)), "alfazema", 1.35, (0.45, 0.95), (1.0, 1.3), 909, 0.35)
    pb = shapely.Polygon([(-97.4, -8.9), (-97.9, -7.1), (-96.9, -2.0), (-95.6, 2.6), (-91.8, 3.0), (-91.2, -2.6), (-93.4, -8.8)]).difference(vila.planta(0.4))
    pts = [(x, y, float(r.uniform(1.2, 1.9)), float(r.uniform(1.1, 1.4))) for x, y in semear(pb, 0.8, r, 0.35)]
    n["Canteiro_PB"] = PL.plantar("Vegetacao_Canteiro_PB", pts, M["alfazema"] + M["arbusto"][:2], ctx.chao, pai, 910, afunda=0.05)
    # canteiros do parque
    pts = []
    for x, y, rr in ep.CANT_REDONDOS:
        c = shapely.Point(x, y)
        if ep.DISCO.buffer(-rr).contains(c):
            pts += [(a, b, float(r.uniform(0.35, 0.55)), 1.5) for a, b in semear(c.buffer(rr - 0.35), 0.62, r)]
    pts += [(a, b, float(r.uniform(0.5, 0.9)), 1.3) for a, b in semear(ep.CANT_COMPRIDO.intersection(dentro), 0.8, r, 0.45)]
    n["Canteiros"] = PL.plantar("Vegetacao_Canteiros", pts, M["alfazema"], ctx.chao, pai, 911, afunda=0.05)
    # árvores do LiDAR
    lista = []
    # mais duas copas do maciço a norte da casa baixa, que o LiDAR junta numa só (drone 03 e 09)
    for x, y, raio, h, _ in MED["l_exterior"]["arvores"]["lista"] + [[29.9, 8.4, 3.0, 8.2, 0], [28.8, 3.9, 2.4, 6.4, 0]]:
        P = shapely.Point(x, y)
        if h < 4.6 or not dentro.contains(P) or muros.distance(P) < 0.5 or ctx.recinto.contains(P):
            continue
        # a copa mede-se no LiDAR, mas junto a um muro só apanha o que passa dele: afasta-se até caber redonda
        quer, p = min(max(raio * 1.15, h / 2.9), 0.75 * h), np.array([x, y], float)
        for _ in range(20):
            falta = quer * 0.95 - muros.distance(shapely.Point(p))
            if falta <= 0:
                break
            o = np.array(shapely.shortest_line(muros, shapely.Point(p)).coords)
            p = p + unit(o[1] - o[0]) * min(falta, 0.25)
        P = shapely.Point(p)
        raio = min(quer, muros.distance(P) + 0.1, ep.BASE_R - 0.25 - math.hypot(*(p - ep.BASE_C)))
        if raio < 0.3 * h or lancos.buffer(-0.3).contains(P):
            continue
        lista.append({"x": p[0], "y": p[1], "z": float(ctx.chao(*p)), "h": h, "raio": raio})
    # os dois ciprestes a sul da Porta de Baixo (68), com o pé lido na V11
    cip = [{"x": x, "y": y, "z": float(ctx.chao(x, y)), "h": h, "raio": q} for x, y, h, q in ((-99.5, -22.2, 5.4, 1.7), (-100.4, -25.1, 5.8, 1.6))]
    n["ciprestes"] = PL.arvores("arvores_cipreste", cip, M["cipreste"], pai, 914)
    n["arvores"] = 0
    for i, q in enumerate(PROPORCOES):
        deste = [a for a in lista if min(PROPORCOES, key=lambda k: abs(math.log(k * a["raio"] / a["h"]))) == q]
        n["arvores"] += PL.arvores(f"arvores_{i}", deste, M[q], pai, 912 + 7 * i)
    ctx.anotar("vegetacao", arvores=len(lista), triangulos=int(sum(n.values())))
    seca(ctx)


def seca(ctx):
    """A árvore seca encostada à cerca a nascente, debaixo do matacão (drone 03, 09)."""
    from .comum import Malha
    from .env_materiais import criar
    criar()
    m = Malha(["lisa_env"])
    r = np.random.default_rng(9)
    base = np.array([26.2, 8.4])
    if not ep.DISCO.buffer(-3).contains(shapely.Point(base)):
        return
    z0 = float(ctx.chao(*base))

    def ramo(p, d, comp, raio, nivel):
        d = unit(d)
        q = p + d * comp
        s = unit(np.cross(d, [0.3, 0.2, 0.93]))
        t = np.cross(d, s)
        a = [p + (s * math.cos(k) + t * math.sin(k)) * raio for k in (0, 2.1, 4.2)]
        b = [q + (s * math.cos(k) + t * math.sin(k)) * raio * 0.62 for k in (0, 2.1, 4.2)]
        for i in range(3):
            j = (i + 1) % 3
            f = np.array([a[i], a[j], b[j], b[i]])
            if np.cross(f[1] - f[0], f[2] - f[0]) @ (f.mean(0) - (p + q) / 2) < 0:
                f = f[::-1]
            m.plana(f, np.array([0.40, 0.36, 0.32]), "lisa_env")
        if nivel:
            for _ in range(3 if nivel > 1 else 2):
                e = d + r.normal(0, 0.55, 3) + [0, 0, 0.12]
                fim = q[:2] + unit(e)[:2] * comp * 0.7
                if ctx.cerca.buffer(0.15).contains(shapely.Point(fim)):
                    e[:2] = -e[:2]
                ramo(q, e, comp * r.uniform(0.6, 0.85), raio * 0.6, nivel - 1)
    ramo(np.array([*base, z0 - 0.2]), np.array([-0.05, 0.25, 1.0]), 2.6, 0.16, 4)
    m.objeto("Vegetacao_seca", ctx.MATS, "vegetacao", ctx.GRUPOS["Vegetacao"])
