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
        return _fechar(r, L, cor, ponta, prop, n, (0.020, 0.078), 1.0, 0.45, base * 0.5)
    c0, e0 = np.array([0, 0, (prop + base) / 2]), np.array([0.70, 0.70, (prop - base) / 2 * 0.86])
    L = [(c0, e0)]
    k = 13
    for i in range(k):              # gomos à volta da pele do volume principal
        q = 1 - 2 * (i + 0.5) / k
        a = 2.4 * i + r.uniform(-0.3, 0.3)
        d = np.array([math.sqrt(1 - q * q) * math.cos(a), math.sqrt(1 - q * q) * math.sin(a), q])
        e = r.uniform(0.30, 0.42)
        L.append((c0 + d * (e0 * 0.92 - [0, 0, 0.12]), np.array([e, e, e * 0.9])))
    return _fechar(r, L, cor, ponta, prop, n, (0.036, 0.062), 0.25, 0.85, base)


def _fechar(r, L, cor, ponta, prop, n, folha, sobe, desvio, base):
    a = PL.miolo(r, L, np.array(cor) * 0.9, cor, 3, 0.92, -9)
    # metade das folhas na pele e metade solta um pouco por fora: o contorno desfaz-se em folha miúda, sem picos grandes
    fora = PL.miolo(r, L, np.array(cor), cor, 2, 0.985, -9)
    g = PL.junta(a, PL.pelo(r, a, n // 2, cor, ponta, folha, sobe, desvio, 0.7), PL.pelo(r, fora, n - n // 2, cor, ponta, folha, sobe, desvio, 0.6))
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
                    n, g = copa_cheia(r, c, p, 3.2, 11000, conica=True)
                else:                          # arbusto podado pelo tempo: domo cheio, com raminhos curtos na pele
                    a = PL.miolo(r, PL.lobos_moita(r, 6, 0.55), np.array(c) * 0.9, c, 2, 0.90, 0.0)
                    n, g = len(a[1]), PL.junta(a, PL.pelo(r, a, 440, c, p, (0.044, 0.105), 0.35, 0.75, 0.75))
                out[tipo].append(PL._malha(f"Vegetacao_{tipo}_{i}{j}", *g, (MATS["ramagem"], MATS["folhagem"]), n, 0.50))
    # os do canteiro da Porta de Baixo veem-se de perto (68): folha de 3 cm
    out["perto"] = []
    for i, (c, p) in enumerate((CORES["alfazema"][0], CORES["arbusto"][0], CORES["arbusto"][2])):
        a = PL.miolo(r, PL.lobos_moita(r, 7, 0.55), np.array(c) * 0.9, c, 2, 0.90, 0.0)
        out["perto"].append(PL._malha(f"Vegetacao_perto_{i}", *PL.junta(a, PL.pelo(r, a, 1150, c, p, (0.027, 0.075), 0.7, 0.6, 0.75)), (MATS["ramagem"], MATS["folhagem"]), len(a[1]), 0.45))
    for q in PROPORCOES:
        out[q] = [PL._malha(f"Vegetacao_arvores_{int(q * 10)}_{i}", *g, (MATS["ramagem"], MATS["folhagem"]), n, 0.22)
                  for i, (c, p) in enumerate(COPAS[:2]) for n, g in [copa_cheia(r, c, p, q, 4800)]]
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
    muros = shapely.union_all([ctx.cerca, *[shapely.LineString(q).buffer(0.25) for q, _ in ep.SUPORTES.values()], vila.planta(), getattr(ctx, "casas", shapely.Polygon())])
    ocupado = shapely.union_all([pisos.buffer(0.1), lancos, muros.buffer(0.35)] + [ctx.penedos.buffer(-0.25)])
    n = {}

    def plantar(nome, g, tipo, passo, h, larg, sem, folga=0.35):
        g = g.intersection(dentro.buffer(-folga)).difference(ocupado.buffer(folga - 0.35 if folga > 0.35 else 0.0))
        q = semear(g, passo, r)
        if not len(q):
            return
        pts = [(x, y, float(r.uniform(*h)), float(r.uniform(*larg))) for x, y in q]
        # a copa não pode sair da base redonda: o centro fica a 1,5 m do bordo
        pts = [k for k in pts if math.hypot(k[0] - ep.BASE_C[0], k[1] - ep.BASE_C[1]) < ep.BASE_R - 1.5]
        if not pts:
            return
        n[nome] = PL.plantar(f"Vegetacao_{nome}", pts, M[tipo], ctx.chao, pai, sem, afunda=0.10)
    # taludes: arbustos densos, de alturas diferentes, com manchas de outra cor
    N, NE, E = ep.TALUDE_N, ep.TALUDE_NE, ep.TALUDE_E
    poente_n = N.intersection(shapely.box(-14, 30, -2.6, 46))
    plantar("Talude_N", poente_n, "arbusto", 1.15, (1.1, 2.0), (1.5, 1.9), 901, 0.6)
    plantar("Talude_N2", N.difference(poente_n), "arbusto", 1.35, (0.6, 1.2), (1.5, 2.0), 902, 0.5)
    plantar("Talude_NE", NE, "arbusto", 1.15, (1.1, 2.2), (1.5, 1.9), 903, 0.6)
    plantar("Talude_E", E, "arbusto", 1.0, (0.8, 1.5), (1.4, 1.8), 904, 0.5)
    plantar("Canteiro_NE", ep.CANTEIRO_NE, "arbusto", 0.9, (1.0, 1.7), (1.3, 1.6), 905, 0.45)
    plantar("Avermelhado", shapely.union_all([NE, ep.CANTEIRO_NE, N]), "avermelhado", 4.2, (0.9, 1.5), (1.0, 1.4), 906, 0.6)
    plantar("Violeta", shapely.union_all([E, shapely.box(-13, 41, 4, 45)]).intersection(ctx.classes["mato"]), "violeta", 3.1, (0.9, 1.6), (1.0, 1.3), 907, 0.6)
    verde = ctx.classes["mato"].difference(shapely.union_all([N, NE, E, ep.CANTEIRO_NE, ep.CANTEIRO_PB, ep.CANT_COMPRIDO])).difference(ctx.cerca)
    plantar("Quintais", verde, "arbusto", 2.3, (0.8, 1.7), (1.4, 1.9), 908, 0.5)
    plantar("Sebe_N", shapely.Polygon([(-28.2, 36.4), (-27.2, 33.0), (-18, 33.4), (-12, 35.2), (-12.8, 41.6), (-15.0, 39.4), (-17, 37.9), (-22, 38.3), (-26, 37.8), (-28.1, 38.4)]), "arbusto", 1.15, (1.0, 1.8), (1.5, 1.8), 915, 0.5)
    # no pé e entre os blocos dos penedos, a tapá-los a meio (66, 77)
    orla = ctx.penedos.buffer(0.75).difference(ctx.penedos.buffer(-0.1)).intersection(ctx.classes["mato"])
    plantar("Pe_penedos", orla.difference(shapely.box(-100, 0, -70, 34)), "arbusto", 1.0, (0.7, 1.4), (1.2, 1.6), 916, 0.35)
    encosta = shapely.box(-6, 27, 15, 43).intersection(ctx.classes["mato"]).difference(ctx.penedos.buffer(0.5))
    plantar("Encosta_N", encosta, "arbusto", 0.52, (1.0, 2.0), (1.5, 2.1), 918, 0.35)
    plantar("Pe_penedos_O", orla.intersection(shapely.box(-100, 0, -70, 34)), "alfazema", 1.7, (0.5, 0.9), (1.0, 1.3), 917, 0.35)
    # ao pé da muralha da vila, por fora (68, 73) e no canteiro da Porta de Baixo
    F, _, _ = vila.linhas()
    pe = shapely.LineString(F[12:-6]).buffer(1.5, single_sided=False).difference(vila.planta(0.35))
    plantar("Pe_muralha", pe.difference(shapely.box(-62, 28, -20, 45)), "alfazema", 1.35, (0.45, 0.95), (1.0, 1.3), 909, 0.35)
    pb = shapely.Polygon([(-97.4, -8.9), (-97.9, -7.1), (-96.9, -2.0), (-95.6, 2.6), (-91.8, 3.0), (-91.2, -2.6), (-93.4, -8.8)]).difference(vila.planta(0.4))
    pts = [(x, y, float(r.uniform(1.2, 1.9)), float(r.uniform(1.1, 1.4))) for x, y in semear(pb, 0.95, r, 0.35)]
    n["Canteiro_PB"] = PL.plantar("Vegetacao_Canteiro_PB", pts, M["perto"], ctx.chao, pai, 910, afunda=0.05)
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
    seca_matacao(ctx)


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


# a árvore seca da fotografia 55, em pixéis da V09: (raio no arranque, raio na ponta, linha). O tronco sai de trás dos arbustos.
SECA_55 = [(0.17, 0.13, [(1152, 625), (1139, 570), (1117, 542), (1097, 525), (1094, 512), (1110, 500)]),
           (0.12, 0.085, [(1110, 500), (1120, 485), (1126, 455), (1125, 420), (1125, 390)]),
           (0.07, 0.015, [(1125, 390), (1128, 372), (1143, 356), (1168, 342), (1200, 320), (1222, 293), (1214, 281), (1207, 275)]),
           (0.03, 0.010, [(1222, 293), (1229, 285), (1237, 279)]),
           (0.07, 0.015, [(1125, 390), (1140, 390), (1155, 385), (1185, 389), (1212, 370), (1228, 352), (1238, 336), (1238, 296)]),
           (0.03, 0.010, [(1155, 385), (1172, 376), (1205, 372)]),
           (0.04, 0.012, [(1140, 362), (1152, 340), (1157, 315), (1149, 300), (1138, 296)]),
           (0.09, 0.050, [(1110, 500), (1104, 475), (1097, 445), (1104, 415), (1111, 390)]),
           (0.05, 0.012, [(1111, 390), (1118, 368), (1125, 350), (1130, 322), (1136, 306)]),
           (0.04, 0.012, [(1111, 390), (1096, 373), (1087, 365), (1061, 352)]),
           (0.06, 0.014, [(1118, 490), (1150, 460), (1185, 440), (1200, 405), (1212, 380), (1231, 368)]),
           (0.07, 0.015, [(1094, 512), (1084, 495), (1065, 470), (1042, 462), (1029, 452)]),
           (0.05, 0.012, [(1084, 498), (1045, 485), (1027, 467)]),
           (0.04, 0.012, [(1084, 495), (1090, 475), (1085, 455), (1069, 437)]),
           (0.05, 0.012, [(1108, 502), (1135, 517), (1150, 531)])]


def seca_matacao(ctx):
    """A árvore seca à frente do matacão E (55). As linhas da V09 levam-se ao plano vertical da copa, achado cruzando seis pontos
    da 55 com o drone 09 (2025): passa em (27,2; 4,9), quase paralelo ao pano (erro 0,3 a 0,8 m)."""
    from .comum import Malha
    cam, alvo, fov, larg, alt = np.array([64.735, -17.646, 183.31]), np.array([4.927, 4.145, 200.098]), 18.96, 1280, 850
    d = unit(alvo - cam)
    e = unit(np.cross(d, [0, 0, 1]))
    c = np.cross(e, d)
    k = math.tan(math.radians(fov / 2))
    p0, n = np.array([27.25, 4.9, 195.0]), unit(np.array([1.0, 0.22, 0.0]))

    def ponto(q):
        v = d + e * (2 * q[0] / larg - 1) * k * larg / alt + c * (1 - 2 * q[1] / alt) * k
        return cam + v * ((p0 - cam) @ n) / (v @ n)
    m = Malha(["lisa_env"])
    r = np.random.default_rng(55)
    pano = ctx.cerca.buffer(0.22)
    for j, (r0, r1, px) in enumerate(SECA_55):
        P = np.array([ponto(q) for q in px])
        P += np.outer(np.sin(np.linspace(0, 2.2, len(P))) * r.uniform(-0.5, 0.5) * (j > 1), n)      # os ramos saem um pouco do plano
        if j == 0:
            pe = P[0] + (P[0] - P[1]) * 0.8
            pe[2] = float(ctx.chao(*pe[:2])) - 0.25
            P = np.vstack([pe, P])
        R = np.linspace(r0, r1, len(P))
        # curva suave pelos pontos, e nada dentro do pano: o que lá cairia vem para fora pela linha de vista da fotografia
        Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
        q = np.linspace(0, len(P) - 1, 3 * (len(P) - 1) + 1)
        i, u = np.minimum(q.astype(int), len(P) - 2), (q - np.minimum(q.astype(int), len(P) - 2))[:, None]
        a, b, c_, d_ = Q[i], Q[i + 1], Q[i + 2], Q[i + 3]
        P = 0.5 * (2 * b + (c_ - a) * u + (2 * a - 5 * b + 4 * c_ - d_) * u ** 2 + (3 * b - a - 3 * c_ + d_) * u ** 3)
        R = np.interp(q, np.arange(len(R)), R)
        for i in range(len(P)):
            while pano.contains(shapely.Point(P[i, :2])):
                P[i] += unit(cam - P[i]) * 0.1
        t = unit(np.gradient(P, axis=0))
        s = unit(np.cross(t, n))
        w = np.cross(t, s)
        nl = 6 if r0 > 0.08 else 4
        a = 2 * math.pi * np.arange(nl) / nl
        A = P[:, None] + (s[:, None] * np.cos(a)[None, :, None] + w[:, None] * np.sin(a)[None, :, None]) * R[:, None, None]
        for i in range(len(P) - 1):
            for g in range(nl):
                h = (g + 1) % nl
                f = np.array([A[i, g], A[i, h], A[i + 1, h], A[i + 1, g]])
                if np.cross(f[1] - f[0], f[2] - f[0]) @ (f.mean(0) - (P[i] + P[i + 1]) / 2) < 0:
                    f = f[::-1]
                m.plana(f, np.array([0.60, 0.575, 0.54]) * r.uniform(0.88, 1.08), "lisa_env")
    m.objeto("Vegetacao_seca_matacao", ctx.MATS, "vegetacao", ctx.GRUPOS["Vegetacao"])
