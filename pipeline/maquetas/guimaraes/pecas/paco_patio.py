"""Pátio do Paço dos Duques (1.0): arcaria térrea, galeria de colunas, telhados de uma água, alpendre e portal da capela,
e as paredes das alas por cima (medidas-paco.md, secção 5; fotografias 095, 096, 097 e 131).

Só a face nascente tem medida (097). Nas outras três usa-se o mesmo passo e as mesmas cotas: é suposição, dita nas medidas.
"""
import math

import numpy as np
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from . import paco_dados as D
from .paco_malha import ZREF, Fachada, Peca, linha_ogiva, ogiva, poligonos, ret

ZP = D.ZP
Z_EMB, Z_NASC, Z_FECHO = 223.5, 224.9, 226.8     # embasamento, nascença e fecho dos arcos
Z_TETO, Z_GAL, Z_PEI = 227.4, 228.1, 229.1       # teto da quadra, chão da galeria, peitoril
Z_CAP, Z_BEI, Z_ENC = 231.0, 231.5, 233.6        # alto dos capitéis, beirado e encontro do telhado com a parede
ESP = 0.85                                        # grossura da parede da arcaria
# arcos da face nascente (v do lado norte e do lado sul de cada vão)
ARCOS_E = [(43.1, 40.2), (39.3, 36.3), (35.4, 32.3), (31.5, 28.3), (27.6, 24.2), (23.5, 20.4)]
# alpendre: eixo, meia largura, beirado, vértice, frente (u)
ALP_V, ALP_M, ALP_B, ALP_T, ALP_U = 33.55, 4.75, 231.3, 239.0, 35.35


def patio(ns, med, evitar, n_merl):
    from . import paco_obra as O
    puv, pai = ns["puv"], ns["GRUPOS"]["Paco"]
    cumeeira = ns["cumeeira"]
    U, V = ns["PACO_U"], ns["PACO_V"]
    m, mv, mt = Peca(U, V), Peca(U, V), Peca(U, V)   # pedra; vãos, colunas e madeiras; telhados
    u0, u1, v0, v1 = D.FRENTE
    f0, f1, g0, g1 = D.FUNDO
    FR = {"E": Fachada(puv, (u1, v1), (u1, v0)), "N": Fachada(puv, (u0, v1), (u1, v1)),
          "O": Fachada(puv, (u0, v0), (u0, v1)), "S": Fachada(puv, (u1, v0), (u0, v0))}
    FU = {"E": Fachada(puv, (f1, g1), (f1, g0)), "N": Fachada(puv, (f0, g1), (f1, g1)),
          "O": Fachada(puv, (f0, 14.0), (f0, g1)), "S": Fachada(puv, (f1, g0), (f0, g0))}

    # ---- lajeado, uma só placa debaixo de tudo, e chão da galeria
    todo = box(f0, g0, f1, g1)
    vazio = box(u0, v0, u1, v1)
    m.plano(puv, vazio, ZP, "paco_patio_laje")
    m.plano(puv, todo.difference(vazio), ZP, "paco_lajeado")
    anel = todo.difference(box(u0 - 0.35, v0 - 0.35, u1 + 0.35, v1 + 0.35))
    m.plano(puv, anel, Z_GAL, "paco_lajeado")
    m.plano(puv, todo.difference(box(u0 - ESP, v0 - ESP, u1 + ESP, v1 + ESP)), Z_TETO, "paco_tabuado", baixo=True)

    # ---- arcaria térrea
    m.topo = Z_PEI + 6  # sem escorrências: a arcaria está abrigada pelo beirado
    n_arcos = {}
    for k, F in FR.items():
        if k == "E":
            vaos = [(v1 - a, v1 - b) for a, b in ARCOS_E]
        elif k == "O":  # frente a frente com a nascente
            vaos = [(b - v0, a - v0) for a, b in ARCOS_E]
        else:
            c = F.L / 2
            vaos = [(c + p - 1.55, c + p + 1.55) for p in (-5.85, -1.95, 1.95, 5.85)]
        n_arcos[k] = len(vaos)
        arcaria(m, mv, F, vaos, 2 if k == "E" else 3 if k == "O" else None)
    med["patio_arcos"] = n_arcos

    # ---- galeria
    alp = (v1 - (ALP_V + 2.85), v1 - (ALP_V - 2.85))
    for k, F in FR.items():
        P = F.P
        m.bloco(F, 0, F.L, Z_GAL - 0.02, Z_PEI - 0.12, -0.42, -0.35, "paco_silharia", "t")
        mv.bloco(F, 0, F.L, Z_PEI - 0.12, Z_PEI, -0.45, 0.04, "paco_moldura", "fctb")
        if k == "E":  # posições da 097
            macicos = [(0.0, 1.1), (v1 - 38.5, v1 - 36.8), (v1 - 30.6, v1 - 28.8), (F.L - 1.1, F.L)]
            cols = [v1 - v for v in (43.1, 40.8, 36.5, 30.95, 28.5, 26.45, 24.4, 22.35)] + [F.L - 1.3]
        else:
            macicos = [(0.0, 1.1), (F.L - 1.1, F.L)]
            n = round((F.L - 2.6) / 2.2)
            cols = list(np.linspace(1.3, F.L - 1.3, n + 1))
        for a, b in macicos:
            m.bloco(F, a, b, Z_PEI, Z_CAP, -0.42, 0.0, "paco_silharia", "fted")
        for s in cols:
            coluna(mv, F, s)
        # frechal de madeira por cima dos capitéis, interrompido no alpendre
        for a, b in ([(0, alp[0]), (alp[1], F.L)] if k == "E" else [(0, F.L)]):
            mv.bloco(F, a, b, Z_CAP, Z_CAP + 0.27, -0.38, -0.06, "paco_madeira", "ftbced")
    med["patio_colunas_E"] = 9

    # ---- telhado da galeria: uma água, com forro de tabuado e cachorros de madeira no beirado
    be = 0.45
    E0 = box(u0 + be, v0 + be, u1 - be, v1 - be)
    x0, y0, x1, y1 = E0.bounds
    ce, cf = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], [(f0, g0), (f1, g0), (f1, g1), (f0, g1)]
    Q = lambda p, z: (*puv(*p), z - ZREF)
    inc = (ALP_T - ALP_B) / ALP_M
    me_, mf_ = ALP_M - (Z_BEI - ALP_B) / inc, ALP_M - (Z_ENC - ALP_B) / inc  # onde o alpendre corta o beirado e o encontro
    for i in range(4):
        j = (i + 1) % 4
        partes = [(ce[i], ce[j], cf[i], cf[j])]
        if i == 1:
            partes = [(ce[1], (x1, ALP_V - me_), cf[1], (f1, ALP_V - mf_)), ((x1, ALP_V + me_), ce[2], (f1, ALP_V + mf_), cf[2])]
        for a, b, c, d in partes:
            mt.face([Q(a, Z_BEI), Q(b, Z_BEI), Q(d, Z_ENC), Q(c, Z_ENC)][::-1], "telha_patio")
            mt.face([Q(a, Z_BEI - 0.10), Q(b, Z_BEI - 0.10), Q(d, Z_ENC - 0.12), Q(c, Z_ENC - 0.12)], "paco_tabuado")
            mt.face([Q(a, Z_BEI - 0.10), Q(b, Z_BEI - 0.10), Q(b, Z_BEI), Q(a, Z_BEI)][::-1], "telha_patio")
            a_, b_ = np.array(a), np.array(b)
            L = np.linalg.norm(b_ - a_)
            dentro_ = np.array(cf[i]) - np.array(ce[i])
            dentro_ = np.array([np.sign(dentro_[0]) * (i in (1, 3)), np.sign(dentro_[1]) * (i in (0, 2))])
            k_ = (Z_ENC - Z_BEI) / (4.95 if i == 1 else 4.35 if i == 3 else 4.05 if i == 0 else 3.55)
            for s in np.arange(0.3, L - 0.2, 0.55):  # pontas das varas sob o beirado
                p = a_ + (b_ - a_) / L * s
                mv.viga(Q(p + dentro_ * 0.06, Z_BEI - 0.17 + 0.06 * k_), Q(p + dentro_ * 0.75, Z_BEI - 0.17 + 0.75 * k_), 0.09, 0.11, "paco_madeira")
        cumeeira(mt, np.array(Q(ce[i], Z_BEI)), np.array(Q(cf[i], Z_ENC)), "telha_patio", r=0.12)  # rincão entre dois lados
    med["galeria"] = {"beirado": Z_BEI, "encontro": Z_ENC, "chao_patio": ZP}

    alpendre(mv, mt, puv, cumeeira, me_, mf_, f1)
    med["alpendre"] = {"vertice": ALP_T, "beirado": ALP_B, "largura": 2 * ALP_M, "eixo_v": ALP_V}

    # ---- paredes das alas: fundo das duas galerias e pano por cima do telhado
    z0 = ZP - 1.2
    fresta = lambda s: ret(s, 0.2, 225.3, 226.1)
    # face nascente
    F = FU["E"]
    s_ = lambda v: g1 - v
    zdeg = 41.6
    furos = [portal(mv, F, s_(33.7))]
    for v in (41.3, 37.3, 31.2, 28.5, 26.5):
        g = fresta(s_(v))
        O.recuo(mv, F, g, 0.35, "paco_alvenaria", "paco_fundo_vao")
        furos.append(g)
    g = ret(s_(34.1), 1.1, ZP, 225.3)
    O.recuo(mv, F, g, 0.25, "paco_moldura", "madeira_dourada")
    for dx in (-0.28, 0.0, 0.28):
        mv.bloco(F, s_(34.1) + dx - 0.012, s_(34.1) + dx + 0.012, ZP, 225.3, -0.25, -0.235, "paco_fundo_vao", "fed")
    furos.append(g)
    furos.append(O.vao(mv, F, "funda_t", s_(40.3), 236.35, 238.1, 1.5))
    furos.append(O.vao(mv, F, "funda_t", s_(30.7), 236.0, 238.1, 1.7))
    furos.append(O.vao(mv, F, "funda_t", s_(23.0), 236.4, 238.3, 2.0))
    g = ret(s_(25.0), 0.7, 234.3, 235.3)
    O.recuo(mv, F, g, 0.35, "paco_moldura", "vidro_losangos")
    O.telheiro_laje(mv, F, s_(25.0), 235.55, 1.2, 0.3)
    furos.append(g)
    furos.append(varanda(mv, mt, F, s_(27.3)))
    pano = unary_union([box(0, z0, s_(zdeg), 239.4), box(s_(zdeg), z0, F.L, 240.2)]).difference(unary_union(furos))
    baixo = box(-1, z0 - 1, 99, 227.6)
    alp_ = Polygon([(s_(ALP_V + ALP_M), 228), (s_(ALP_V + ALP_M), ALP_B), (s_(ALP_V), ALP_T), (s_(ALP_V - ALP_M), ALP_B), (s_(ALP_V - ALP_M), 228)])
    gal = box(-1, 227.6, 99, Z_ENC).union(alp_).difference(baixo)
    m.topo = 240.2
    m.poli(F, pano.intersection(baixo), "paco_alvenaria_sombra")
    m.poli(F, pano.intersection(gal), "paco_silharia_sombra")
    m.poli(F, pano.difference(baixo).difference(gal), "paco_silharia")
    m.bloco(F, 0, s_(zdeg), 238.9, 239.4, -0.5, 0, "paco_terraco", "ct")
    m.bloco(F, s_(zdeg), F.L, 239.7, 240.2, -0.5, 0, "paco_terraco", "cte")
    a = O.fiada_ameias(mv, F, 239.4, 1.0, 0.1, s_(zdeg) - 0.35)
    a += O.fiada_ameias(mv, F, 240.2, 1.0, s_(zdeg), F.L)
    # brasão por cima do portal (097)
    sb = s_(33.7)
    esc = Polygon([(sb - 0.38, 235.75), (sb - 0.38, 235.3), (sb - 0.22, 234.98), (sb, 234.85), (sb + 0.22, 234.98), (sb + 0.38, 235.3), (sb + 0.38, 235.75)])
    mv.placa(F, esc, 0, 0.12, "paco_moldura")
    mv.placa(F, ret(sb, 0.55, 235.78, 236.05), 0, 0.14, "paco_misula")
    # faces norte, poente e sul (sem fotografia do fundo: parede lisa)
    for k, zt in (("N", 236.7), ("S", 236.7), ("O", 240.2)):
        F = FU[k]
        g = box(0, z0, F.L, zt)
        m.topo = zt
        m.poli(F, g.intersection(baixo), "paco_alvenaria_sombra")
        m.poli(F, g.intersection(box(-1, 227.6, 99, Z_ENC)), "paco_silharia_sombra")
        m.poli(F, g.difference(box(-1, 0, 99, Z_ENC)), "paco_silharia")
        if k == "O":
            a += O.fiada_ameias(mv, F, zt, 1.1, 1.5, F.L - 0.2)
            m.bloco(F, 0, F.L, zt - 0.4, zt, -0.5, 0, "paco_terraco", "ct")
        else:
            m.bloco(F, 0, F.L, 236.35, zt, -0.5, 0, "paco_terraco", "ct")
    med["merloes_patio"] = a
    # parapeito interior N, liso, saliente sobre cachorros, a dobrar para a face nascente até v 41,7 (131, 097)
    sai = 0.62
    N, E = FU["N"], FU["E"]
    dob = s_(41.7)
    m.bloco(N, 0, N.L - sai, 235.75, 236.7, 0, sai, "paco_silharia", "fb")
    m.bloco(N, 0, N.L, 236.7 - 0.01, 236.7, 0, sai, "paco_terraco", "c")
    m.bloco(E, sai, dob, 235.75, 236.7, 0, sai, "paco_silharia", "fbd")
    m.bloco(E, 0, dob, 236.7 - 0.01, 236.7, 0, sai, "paco_terraco", "c")
    n = round((N.L - 1.4) / 1.0)
    for x in np.linspace(0.5, N.L - 1.15, n + 1):
        O.cachorro(mv, N, x, 234.75, 235.75, sai - 0.06, 0.32, 2)
    for x in np.linspace(1.15, dob - 0.25, 5):
        O.cachorro(mv, E, x, 234.75, 235.75, sai - 0.06, 0.32, 2)
    med["cachorros_parapeito_patio"] = n + 1 + 5

    m.objeto("Paco_Patio", "paco", pai, O.ESCALAS)
    mv.objeto("Paco_Patio_Pormenor", "paco", pai, O.ESCALAS)
    mt.objeto("Paco_Patio_Telhados", "paco", pai, O.ESCALAS)


def arcaria(m, mv, F, vaos, livre):
    """Parede da arcaria: arcos quebrados com aduelas claras que se juntam nos pilares, sobre embasamento corrido, que
    só se interrompe no arco «livre» (o da passagem)."""
    MO = "paco_moldura"
    furos, claros = [], []
    for i, (a, b) in enumerate(vaos):
        c, r = (a + b) / 2, (b - a) / 2
        h = Z_FECHO - Z_NASC
        z0 = ZP - 0.4 if i == livre else Z_EMB
        g = ogiva(c, r, z0, Z_NASC, h, 10)
        furos.append(g)
        claros.append(ogiva(c, r + 0.38, Z_EMB, Z_NASC, h + 0.40, 10))
    fur = unary_union(furos)
    pano = box(0, ZP - 0.4, F.L, Z_PEI - 0.12)
    cl = unary_union(claros)
    cl = cl.union(unary_union([box(b, Z_EMB, a, Z_NASC) for (_, b), (a, _) in zip(vaos, vaos[1:])])).difference(fur)
    # juntas das aduelas: cortes radiais finos, mais escuros
    cortes = []
    for a, b in vaos:
        c, r = (a + b) / 2, (b - a) / 2
        for t in np.linspace(0, math.pi, 12)[1:-1]:
            if abs(t - math.pi / 2) > 0.05:
                q = np.array([math.cos(t), math.sin(t)])
                cortes.append(LineString([(c + q[0] * r * 0.8, Z_NASC + q[1] * r * 0.8), (c + q[0] * (r + 0.36), Z_NASC + q[1] * (r + 0.36) * 1.06)]))
        for z in (224.0, 224.55, Z_NASC):
            cortes.append(LineString([(a - 0.40, z), (a, z)]))
            cortes.append(LineString([(b, z), (b + 0.40, z)]))
    ju = unary_union(cortes).buffer(0.009)
    resto = pano.difference(fur).difference(cl)
    m.poli(F, resto.intersection(box(-1, 0, 99, Z_EMB)), "paco_alvenaria")
    m.poli(F, resto.difference(box(-1, 0, 99, Z_EMB)), "paco_silharia")
    mv.placa(F, cl.difference(ju), 0.0, 0.03, MO, saltar=lambda *q: False)
    mv.poli(F, cl.intersection(ju.buffer(0.01)), "paco_junta", 0.004)
    m.poli(F, pano.difference(fur).intersection(box(-1, 0, 99, Z_TETO)), "paco_alvenaria", -ESP, dentro=True)
    for p in poligonos(fur):
        mv.lados(F, p.exterior, -ESP, 0.0, MO, False, saltar=lambda x0, y0, x1, y1: max(y0, y1) < ZP)
    # embasamento saliente com capa
    a0, b0 = vaos[livre] if livre is not None else (F.L / 2, F.L / 2)
    for s0, s1 in ((0.0, a0), (b0, F.L)):
        m.bloco(F, s0, s1, ZP - 0.3, Z_EMB - 0.14, 0.0, 0.08, "paco_alvenaria", "fed")
        mv.bloco(F, s0, s1, Z_EMB - 0.14, Z_EMB + 0.004, -ESP - 0.02, 0.13, MO, "fcbted")


def coluna(mv, F, s, d=-0.21):
    """Coluna da galeria (096): plinto quadrado com garras, toro, fuste liso, colarinho, capitel a alargar e ábaco."""
    c = np.asarray(F.P(s, 0, d)[:2])
    mt = "paco_coluna"
    mv.bloco(F, s - 0.23, s + 0.23, Z_PEI, Z_PEI + 0.13, d - 0.23, d + 0.23, mt, "ftedc")
    for i in (-1, 1):
        for j in (-1, 1):
            x, y = s + i * 0.17, d + j * 0.17
            mv.bloco(F, x - 0.045, x + 0.045, Z_PEI + 0.13, Z_PEI + 0.18, y - 0.045, y + 0.045, mt, "ftedc")
    mv.torno(c, [(0.22, Z_PEI + 0.13), (0.235, Z_PEI + 0.17), (0.215, Z_PEI + 0.22), (0.175, Z_PEI + 0.25), (0.165, Z_PEI + 0.29),
                 (0.16, Z_CAP - 0.42), (0.195, Z_CAP - 0.40), (0.195, Z_CAP - 0.36), (0.165, Z_CAP - 0.34), (0.19, Z_CAP - 0.25), (0.25, Z_CAP - 0.14)],
             mt, 12)
    mv.bloco(F, s - 0.26, s + 0.26, Z_CAP - 0.14, Z_CAP, d - 0.23, d + 0.24, mt, "ftedcb")


def alpendre(mv, mt, puv, cumeeira, me_, mf_, uf):
    """Alpendre da capela: duas águas a 58°, forro de tabuado, asnas castanho-vermelhas com arco quebrado (095, 097)."""
    Q = lambda u, x, z: np.array((*puv(u, ALP_V + x), z - ZREF))
    inc = (ALP_T - ALP_B) / ALP_M
    zt = lambda x: ALP_T - abs(x) * inc
    ub = D.FRENTE[1] - 0.45
    MA, TE = "paco_madeira", "telha_patio"
    U3 = np.array([*(np.asarray(puv(1, 0)) - np.asarray(puv(0, 0))), 0.0])
    for sg in (-1, 1):
        # água: corta-se na linha onde encontra o telhado da galeria
        a = [Q(ALP_U, sg * ALP_M, ALP_B), Q(ub, sg * ALP_M, ALP_B), Q(ub, sg * me_, zt(me_)), Q(uf, sg * mf_, zt(mf_)), Q(uf, 0, ALP_T), Q(ALP_U, 0, ALP_T)]
        mt.face(a if sg < 0 else a[::-1], TE)
        dz = 0.16
        b = [p - np.array([0, 0, dz / 1.0]) for p in a]
        mt.face(b[::-1] if sg < 0 else b, "paco_tabuado")
        # espessura à vista na frente e no beirado
        for i, j in ((5, 0), (0, 1), (1, 2)):
            q = [a[i], a[j], b[j], b[i]]
            mt.face(q if sg < 0 else q[::-1], TE)
        cumeeira(mt, a[5], a[0], TE, r=0.11)
        # varas curtas à vista por baixo da ponta da água
        for x in np.arange(0.35, ALP_M - 0.1, 0.36):
            z = zt(x) - 0.27
            mv.viga(Q(ALP_U + 0.03, sg * x, z), Q(ALP_U + 0.62, sg * x, z), 0.12, 0.13, MA, cima=(0, 0, 1))
        # asnas
        for u, e in ((ALP_U + 0.55, 0.26), (38.3, 0.22)):
            z = lambda x: zt(x) - 0.52
            pe = ALP_M - 0.12 if u < 37 else 2.88  # a de trás apoia nos frechais, para não furar o telhado da galeria
            mv.viga(Q(u, sg * pe, z(pe) + 0.12), Q(u, 0, z(0)), e, 0.30, MA, cima=U3)
        u = ALP_U + 0.55
        mv.viga(Q(u, sg * 2.88, 231.1), Q(u, sg * 2.88, zt(2.88) - 0.6), 0.22, 0.22, MA, cima=U3)       # pé-direito
        mv.viga(Q(u, sg * 2.62, 231.13), Q(u, sg * 4.75, 231.13), 0.30, 0.24, MA)                          # linha cortada sobre o maciço
        # arco quebrado de madeira
        pts = [(x, z) for x, z in linha_ogiva(0, 2.80, 231.9, 3.15, 7)]
        pts = [p for p in pts if p[0] * sg >= -1e-6]
        for p, q in zip(pts, pts[1:]):
            mv.viga(Q(u, *p), Q(u, *q), 0.22, 0.26, MA, cima=U3)
        # frechal encostado à água, da frente à parede
        mv.viga(Q(ALP_U + 0.55, sg * 2.88, zt(2.88) - 0.42), Q(uf, sg * 2.88, zt(2.88) - 0.42), 0.18, 0.2, MA)
    cumeeira(mt, Q(ALP_U, 0, ALP_T), Q(uf, 0, ALP_T), TE, r=0.14)
    for u in (ALP_U + 0.55, 38.3):
        w = (ALP_T - 0.5 - 235.3) / inc
        mv.viga(Q(u, -w, 235.3), Q(u, w, 235.3), 0.2, 0.22, MA)
        mv.viga(Q(u, 0, 235.05), Q(u, 0, ALP_T - 0.6), 0.2, 0.2, MA, cima=U3)


def portal(mv, F, s):
    """Portal da capela (097, 095): seis arquivoltas em ressalto, friso de bolas por fora e quatro colunelos claros por
    lado; porta escura de 1,5 m."""
    from . import paco_obra as O
    MO = "paco_moldura"
    zi = 231.6
    rs = [2.62 - 0.31 * k for k in range(7)]   # 2,62 … 0,76
    alt = lambda r: r * 1.04 + 0.02
    cont = lambda r: ogiva(s, r, Z_GAL, zi, alt(r), 10)
    for k, (r0, r1) in enumerate(zip(rs, rs[1:])):
        d0, d1 = -0.20 * k, -0.20 * (k + 1)
        mv.lados(F, cont(r0).exterior, d1, d0, MO, False)
        mv.poli(F, cont(r0).difference(cont(r1)), MO, d1)
        x = r1 + 0.09
        O.corda(mv, F, linha_ogiva(s, x, zi + 0.02, alt(x), 10), 0.085, d1 + 0.05, "paco_coluna")
        for sg in (-1, 1):
            if 1 <= k <= 4:  # colunelos: base, fuste e capitel
                c = np.asarray(F.P(s + sg * (r1 + 0.15), 0, d1 + 0.12)[:2])
                mv.torno(c, [(0.13, Z_GAL), (0.13, Z_GAL + 0.55), (0.09, Z_GAL + 0.62), (0.085, zi - 0.42), (0.10, zi - 0.40), (0.15, zi - 0.12)],
                         ["paco_misula", "paco_misula", "paco_colunelo", "paco_misula", "paco_misula"], 8)
            a_, b_ = sorted((s + sg * (r1 - 0.02), s + sg * (r0 + 0.02)))
            mv.bloco(F, a_, b_, zi - 0.12, zi + 0.02, d1, d1 + 0.27, MO, "fcbed")
    luz = cont(rs[-1])
    mv.lados(F, luz.exterior, -2.0, -0.2 * 6, MO, False)
    mv.poli(F, luz, "paco_fundo_vao", -2.0)
    # arco exterior com as bolas
    fora = ogiva(s, 3.0, zi, zi + 1e-3, alt(2.62) + 0.36, 10).difference(ogiva(s, 2.62, zi - 1, zi, alt(2.62), 10))
    mv.placa(F, fora, 0.0, 0.09, MO)
    linha = LineString(linha_ogiva(s, 2.81, zi + 0.1, alt(2.62) + 0.08, 10))
    n = int(linha.length / 0.24)
    for i in range(n + 1):
        p = linha.interpolate(i / n, normalized=True)
        c = np.array(F.P(p.x, p.y, 0.10))
        r = 0.075
        ex, ez, en = np.array([*F.t, 0]), np.array([0, 0, 1.0]), np.array([*F.n, 0])
        base = [c + (ex * math.cos(t) + ez * math.sin(t)) * r for t in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
        for a, b in zip(base, base[1:] + base[:1]):
            mv.face([a, b, c + en * r], "paco_misula")
    for sg in (-1, 1):  # impostas prolongadas
        a_, b_ = sorted((s + sg * 2.6, s + sg * 3.15))
        mv.bloco(F, a_, b_, zi - 0.13, zi + 0.02, 0, 0.12, MO, "fcbed")
    return cont(rs[0])


def varanda(mv, mt, F, s):
    """Varanda de pedra com porta em arco, sobre duas mísulas, e telheiro de telha com escoras (097, 131)."""
    from . import paco_obra as O
    PE = "paco_silharia"
    g = ogiva(s, 0.62, 235.72, 237.45, 0.75)
    O.recuo(mv, F, g, 0.7, "paco_moldura", "paco_fundo_vao")
    sai, w = 0.85, 1.05
    mv.bloco(F, s - w, s + w, 235.5, 235.72, 0, sai, "paco_moldura", "fcbed")
    for q in ((s - w, s + w, sai - 0.16, sai, "fted"), (s - w, s - w + 0.16, 0, sai - 0.16, "ed"), (s + w - 0.16, s + w, 0, sai - 0.16, "ed")):
        mv.bloco(F, q[0], q[1], 235.72, 236.70, q[2], q[3], PE, q[4])
        mv.bloco(F, q[0] - 0.03, q[1] + 0.03, 236.70, 236.80, q[2], q[3] + (0.04 if q[4] == "fted" else 0), "paco_moldura", "ftedcb")
    for x in (-0.78, 0.78):
        O.cachorro(mv, F, s + x, 234.75, 235.5, sai - 0.08, 0.30, 2)
    # telheiro
    ww, zt, zb, t = 1.6, 239.75, 238.5, 1.15
    mt.perfil(F, s - ww, s + ww, [(0, zt - 0.12), (t, zb - 0.12), (t, zb), (0, zt)], "paco_tabuado", "telha_patio")
    for x in (-ww + 0.25, ww - 0.25):
        mv.viga(F.P(s + x, 237.2, 0.02), F.P(s + x, 238.42, 1.0), 0.13, 0.13, "paco_madeira", cima=(*F.t, 0))
        mv.viga(F.P(s + x, 239.48, 0.0), F.P(s + x, 238.33, 1.05), 0.11, 0.12, "paco_madeira")
    mv.viga(F.P(s - ww + 0.08, 238.36, 1.0), F.P(s + ww - 0.08, 238.36, 1.0), 0.12, 0.12, "paco_madeira")
    return g
