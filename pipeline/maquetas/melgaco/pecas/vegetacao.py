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
from .comum import MED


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
         "cipreste": [((0.19, 0.29, 0.13), (0.37, 0.50, 0.23))],
         "copa": [((0.20, 0.27, 0.10), (0.35, 0.43, 0.17)), ((0.23, 0.30, 0.12), (0.40, 0.47, 0.20))],
         "copa_larga": [((0.17, 0.24, 0.10), (0.30, 0.38, 0.16)), ((0.20, 0.27, 0.11), (0.35, 0.43, 0.18))]}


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
                if tipo == "copa":
                    n, g = PL.copa(r, c, p, n=700, folha=(0.10, 0.17), lobos=11)
                elif tipo == "copa_larga":
                    n, g = PL.copa(r, c, p, n=1300, folha=(0.070, 0.12), lobos=14)
                elif tipo == "alfazema":
                    n, g = PL.moita(r, 170, c, p, 5, (0.035, 0.42), 1.0)
                elif tipo == "cipreste":       # folhagem até ao chão, em fuso (foto 68)
                    L = [((0.10 * math.cos(2.4 * k), 0.10 * math.sin(2.4 * k), q), (e, e, 0.16)) for k, (q, e) in
                         enumerate([(0.10, 0.62), (0.22, 0.80), (0.36, 0.84), (0.50, 0.74), (0.64, 0.60), (0.77, 0.42), (0.88, 0.24)])]
                    a = PL.miolo(r, L, np.array(c) * 0.9, c, 2, 0.84, -9)
                    n, g = len(a[1]), PL.junta(a, PL.pelo(r, a, 1500, c, p, (0.07, 0.17), 0.9, 0.5, 0.8))
                else:                          # arbusto podado pelo tempo: domo cheio, com raminhos curtos na pele
                    a = PL.miolo(r, PL.lobos_moita(r, 6, 0.55), np.array(c) * 0.9, c, 2, 0.90, 0.0)
                    n, g = len(a[1]), PL.junta(a, PL.pelo(r, a, 420, c, p, (0.075, 0.15), 0.35, 0.6, 0.75))
                out[tipo].append(PL._malha(f"env_{tipo}_{i}{j}", *g, (MATS["ramagem"], MATS["folhagem"]), n, 0.45 if tipo.startswith("copa") else 0.95))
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
        raio = min(raio * 1.15, muros.distance(P) + 0.1, ep.BASE_R - 0.25 - math.hypot(x - ep.BASE_C[0], y - ep.BASE_C[1]))
        if raio < 0.8 or lancos.buffer(-0.3).contains(P):
            continue
        lista.append({"x": x, "y": y, "z": float(ctx.chao(x, y)), "h": h, "raio": max(raio, 0.9)})
    # os dois ciprestes a sul da Porta de Baixo (68), com o pé lido na V11
    cip = [{"x": x, "y": y, "z": float(ctx.chao(x, y)), "h": h, "raio": q} for x, y, h, q in ((-99.4, -22.1, 5.4, 1.35), (-100.3, -24.7, 5.8, 1.3))]
    n["ciprestes"] = PL.arvores("arvores_cipreste", cip, M["cipreste"], pai, 914)
    largas = [a for a in lista if a["raio"] > 2.2]
    n["arvores"] = PL.arvores("arvores_env", [a for a in lista if a["raio"] <= 2.2], M["copa"], pai, 912)
    n["arvores"] += PL.arvores("arvores_largas", largas, M["copa_larga"], pai, 913)
    ctx.anotar("vegetacao", arvores=len(lista), triangulos=int(sum(n.values())))
    seca(ctx)


def seca(ctx):
    """A árvore seca encostada à cerca a nascente, debaixo do matacão (drone 03, 09)."""
    from .comum import Malha, unit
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
