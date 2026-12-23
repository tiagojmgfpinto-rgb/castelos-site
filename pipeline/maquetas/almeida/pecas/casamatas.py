"""Casamatas de São João de Deus (G03, L07): recinto enterrado no terrapleno do baluarte nordeste, com cinco campos de
coberturas de granito em águas (as filas de telhões e as cumeeiras leem-se de cima), o pátio afundado com vãos, os
respiros redondos, a galeria de laje, o terraço de madeira triangular, a fachada sobre a rua e o jardim de buxo.
Medidas da nuvem de pontos (dados/casamatas.json) e da ortofoto, na quadrícula TM06 (b.tm passa-as para a cena);
formas de G-207, F55 e F56."""
import json
import math
from pathlib import Path

import numpy as np
import shapely

from . import base as b
from .base import K, CAN, ALV, SOM, MAD, VID, LAJ, LIS, TER, BUX, MDC

D = json.loads((Path(__file__).resolve().parents[1] / "dados" / "casamatas.json").read_text())
Pg = shapely.Polygon

# contorno interior do recinto (a aresta das paredes de suporte), no sentido direto a partir do canto noroeste
NO, NE, SE, SO = (215.4, 166.0), (261.9, 157.3), (242.2, 113.6), (197.9, 114.6)
OESTE = [(192.6, 122.6), (189.0, 128.8), (194.6, 131.6), (204.2, 148.2)]   # fachada, canto e terraço
CANTO_N = (210.0, 155.4)
RECINTO = Pg([NO, NE, SE, SO] + OESTE + [CANTO_N]).buffer(0)
PATIO = Pg([(217.4, 146.8), (236.1, 138.5), (231.3, 128.1), (216.9, 134.1), (212.4, 139.0)])
TERRACO = Pg([(195.4, 131.4), (204.6, 147.4), (212.6, 137.2), (198.8, 127.6)])
GALERIA = Pg([(193.4, 123.4), (198.8, 127.6), (212.6, 137.2), (216.6, 133.4), (205.2, 123.8), (197.3, 116.6)])
CHAO_EXT, ZTERRA, ZPATIO, ZDECK = 744.5, 741.75, 735.4, 744.3
RESPIROS = [(231.4, 161.3), (237.4, 160.2), (244.3, 159.2), (250.6, 157.5), (257.7, 156.3), (210.2, 153.4), (206.9, 148.6),
            (247.3, 127.7), (245.0, 122.0), (242.0, 116.3), (215.6, 115.4)]
# fachada sobre a rua (F56): da esquina norte à esquina sul, com o chão da entrada a 737,1
FACH = [(186.2, 127.2), (198.4, 111.6)]
ENTRADA_TM = Pg([(188.0, 107.0), (186.4, 113.0), (183.6, 119.0), (181.6, 124.5), (183.4, 127.8), (186.0, 127.6), (190.6, 121.8), (192.6, 119.0), (190.4, 112.0), (190.0, 107.0)])
JARDIM_TM = Pg([(176.5, 129.0), (183.0, 129.5), (186.4, 128.6), (192.8, 131.8), (193.4, 134.0), (188.6, 137.6), (183.0, 139.2), (174.5, 139.6)])
RAMPA_TM = Pg([(174.5, 140.6), (183.0, 140.2), (188.8, 138.6), (193.6, 135.2), (195.0, 137.0), (191.4, 142.6), (175.0, 144.6)])

SEM_ESCARPA = {"e021", "e036", "e055"}  # as paredes do recinto, do pátio e da fachada, agora modeladas à parte


def plano(a):
    n, d = np.array(a["n"]), np.array(a["d"])
    return lambda x, y: a["a"] * (np.asarray(x) * n[0] + np.asarray(y) * n[1]) + a["b"] * (np.asarray(x) * d[0] + np.asarray(y) * d[1]) + a["c"] - 0.12


def preparar():
    ENTRADA, JARDIM, RAMPA = (b.tm(g) for g in (ENTRADA_TM, JARDIM_TM, RAMPA_TM))
    fach = Pg([FACH[0], (189.4, 129.4), OESTE[1], OESTE[0], SO, (200.2, 112.8), FACH[1]])
    todo = b.tm(RECINTO.union(fach).buffer(0.4, join_style="mitre"))
    muros = shapely.LineString([OESTE[3], CANTO_N, NO, NE, SE, SO]).buffer(0.9, single_sided=True, join_style="mitre", cap_style="flat")
    b.buraco(b.tm(shapely.union_all([RECINTO.buffer(0.01), fach, muros]).buffer(-0.06, join_style="mitre")))
    fora = todo.buffer(9).difference(b.tm(Pg([(170, 100), (197.5, 100), (199.0, 112.6), (194.6, 131.6), (199, 140), (196, 150), (170, 150)])))
    # o MDT desce em rampa para dentro do recinto: à volta fica plano à cota medida
    b.nivelar(todo.buffer(6.0).intersection(fora), CHAO_EXT, 2.0)
    b.nivelar(b.tm(Pg([(190.6, 119.0), (197.8, 112.2), (199.5, 105.5), (190.2, 107.0)])),
              b.plano3(*[(*b.tm(q[:2]), q[2]) for q in ((191, 116, 737.3), (196, 110, 740.9), (192, 108, 739.5))]), 0.6)
    b.nivelar(ENTRADA, 737.15, 0.6)
    b.nivelar(JARDIM, lambda X, Y: 740.7 + 0 * X, 0.5)
    b.nivelar(RAMPA, lambda X, Y: np.clip(742.1 + (X - 178) * 0.125, 742.0, 744.4), 0.8)
    b.DENSOS.append(todo.buffer(4).union(ENTRADA.buffer(1.5)).union(JARDIM.buffer(1.5)).union(RAMPA.buffer(1)))
    zona = Pg([(186, 88), (203, 88), (201, 111), (186, 118)]).difference(ENTRADA.buffer(0.5))
    def alisar(X, Y, Z):      # a rampa de terra ao lado da entrada: a nuvem traz os arbustos, que davam dentes no chão
        from scipy import ndimage as ndi
        x0, y0, x1, y1 = zona.buffer(4).bounds
        c0, c1 = np.searchsorted(K.LXS, [x0, x1])
        r0, r1 = np.searchsorted(K.LYS, [y0, y1])
        s = np.s_[r0:r1, c0:c1]
        p = np.clip(1 - shapely.distance(zona, shapely.points(X[s].ravel(), Y[s].ravel())).reshape(X[s].shape) / 2, 0, 1)
        Z[s] = Z[s] * (1 - p) + ndi.gaussian_filter(Z[s], 3.0) * p
    b.EDICOES.append(alisar)
    b.CHAO.append(("calcada", ENTRADA.buffer(-0.5).intersection(b.tm(shapely.box(170, 109.5, 200, 140)))))
    b.CHAO.append(("relva", todo.buffer(6).difference(todo).difference(ENTRADA.buffer(1)).difference(RAMPA)))
    b.CHAO.append(("terra", JARDIM))
    b.CHAO.append(("lajeado", RAMPA))


def telhoes(m, a, passo):
    """Fiadas de telhões de granito de uma água, da cumeeira à caleira, em peças de c. 1,6 m sobrepostas."""
    pg = Pg(a["pol"]).buffer(-0.12)
    z = plano(a)
    n, d = np.array(a["n"]), np.array(a["d"])
    if a["a"] < 0:
        n = -n  # n aponta sempre para cima da água
    s = shapely.get_coordinates(pg) @ d
    per = [(-0.33, 0.0), (-0.23, 0.20), (0.0, 0.29), (0.23, 0.20), (0.33, 0.0)]
    for k in range(math.ceil((s.min() + 0.2) / passo), math.floor((s.max() - 0.2) / passo) + 1):
        corte = pg.intersection(shapely.LineString([d * (k * passo) - n * 900, d * (k * passo) + n * 900]))
        for g in shapely.get_parts(corte):
            if g.geom_type != "LineString" or g.length < 0.8:
                continue
            q = np.array(g.coords)
            q = q[np.argsort(q @ n)]
            L = g.length
            nt = max(1, int(round(L / 1.6)))
            for i in range(nt):
                p0, p1 = q[0] + n * L * i / nt, q[0] + n * L * (i + 1) / nt
                e0, e1 = 1.0, 0.86   # cada telhão assenta por cima do de baixo
                A = [(*(p0 + d * w * e0), float(z(*p0)) + h * e0 + 0.05) for w, h in per]
                B = [(*(p1 + d * w * e1), float(z(*p1)) + h * e1 - 0.02) for w, h in per]
                for j in range(4):
                    m.face([A[j], A[j + 1], B[j + 1], B[j]], LIS)
                m.face(A, LIS)
                if i == nt - 1:
                    m.face(B[::-1], LIS)


def construir():
    m = K.Malha()
    # fundo contínuo (nada se vê por baixo das águas) e o terrapleno rebaixado à volta do pátio
    b.tampo(m, RECINTO.difference(PATIO), ZTERRA - 1.5, TER)
    aguas = [Pg(a["pol"]) for a in D["aguas"]]
    cob = shapely.union_all(aguas)
    terra = RECINTO.difference(shapely.union_all([cob.buffer(0.02), PATIO, TERRACO, GALERIA]))
    b.solido(m, terra, ZTERRA - 1.6, ZTERRA, TER)
    for a, pg in zip(D["aguas"], aguas):
        z = plano(a)
        b.solido(m, pg, ZTERRA - 1.6, z, ALV, topo=LAJ)
        telhoes(m, a, D["passo_telhoes"])
    # capas de granito nas cumeeiras: a fronteira entre duas águas do mesmo campo que sobem uma para a outra
    for a1, a2, p1, p2 in zip(D["aguas"], D["aguas"][1:], aguas, aguas[1:]):
        if a1["campo"] != a2["campo"] or not (a1["a"] > 0 > a2["a"] or a1["a"] < 0 < a2["a"]):
            continue
        n, d = np.array(a1["n"]), np.array(a1["d"])
        c1, c2 = (p.centroid.coords[0] @ n for p in (p1, p2))
        lin = p1.buffer(0.05).intersection(p2.buffer(0.05))
        q = shapely.get_coordinates(lin)
        if len(q) < 3:
            continue
        t = float((q @ n).mean())
        s0, s1 = float((q @ d).min()), float((q @ d).max())
        e0, e1 = n * t + d * s0, n * t + d * s1
        z1, z2 = plano(a1), plano(a2)
        cume = (a1["a"] > 0) == (c1 < c2)
        zz = [max(float(z1(*e)), float(z2(*e))) if cume else min(float(z1(*e)), float(z2(*e))) for e in (e0, e1)]
        if cume:
            b.murete(m, [e0, e1], 0.72, [max(v - 1.0, ZTERRA - 1.5) for v in zz], [v + 0.34 for v in zz], CAN)
        else:
            b.murete(m, [e0, e1], 0.42, [max(v - 1.0, ZTERRA - 1.5) for v in zz], [v + 0.05 for v in zz], CAN)
    # paredes de suporte do recinto com o coroamento de lajes claras à cota do terrapleno
    muros = [([CANTO_N, NO, NE, SE, SO], 1.05), ([OESTE[3], CANTO_N], 0.95)]
    for pts, e in muros:
        g = b.tira(pts, e, 0.0) if False else shapely.LineString(pts).buffer(e, single_sided=True, join_style="mitre", cap_style="flat")
        g = g.difference(RECINTO)
        b.solido(m, g, ZPATIO + 3.5, CHAO_EXT + 0.22, ALV, topo=CAN)
    # pátio: chão, paredes com os vãos (F55) e capeamento
    b.tampo(m, PATIO, ZPATIO, TER)
    q = b.aneis(PATIO)
    q = next(q)
    for i, (p0, p1) in enumerate(zip(q, np.roll(q, -1, 0))):
        # o anel corre no sentido direto: quem está no pátio vê a parede da direita para a esquerda
        f, L = b.Face.entre(m, p1, p0)
        nv = {0: 2}.get(i, max(1, int(round(L / 3.5))))
        vaos = []
        for k in range(nv):
            s = L * (k + 0.5) / nv
            if k % 3 == 2:
                vaos.append(f.janela(s, ZPATIO + 0.9, 1.3, 1.1, prof=0.5))
            else:
                vaos.append(f.janela(s, ZPATIO + 0.01, 1.15, 2.05, mold=0.2, prof=0.6))
                f.bloco(s - 0.85, s + 0.85, ZPATIO + 2.25, ZPATIO + 2.75, 0.0, 0.05, CAN)
            f.bloco(s + 1.6, s + 1.95, ZPATIO + 4.1, ZPATIO + 4.35, 0.0, 0.45, CAN)  # gárgula
        topo = (ZDECK if i in () else ZTERRA) + 0.02
        f.parede(shapely.box(0, ZPATIO, L, topo), vaos, ALV)
        b.murete(m, [p0 + f.n * -0.3, p1 + f.n * -0.3], 0.6, topo - 0.35, topo + 0.12, CAN)
    b.solido(m, Pg([(222.0, 137.6), (228.0, 135.2), (228.4, 136.1), (222.4, 138.5)]), ZPATIO, ZPATIO + 0.35, CAN)  # floreira
    # galeria de laje inclinada e o terraço de madeira, com os muretes largos de granito
    zg = b.plano3((198, 122, 744.1), (212, 130, 742.95), (204, 120, 743.45))
    b.solido(m, GALERIA.difference(PATIO), ZTERRA - 1.6, zg, ALV, topo=LAJ)
    b.solido(m, TERRACO, ZTERRA - 1.6, ZDECK, ALV, topo=MDC)
    b.murete(m, [(194.4, 130.9), (204.3, 148.0)], 0.9, 740.0, 744.85, CAN)
    b.murete(m, [(204.3, 148.0), (212.9, 137.0)], 1.1, ZTERRA - 1.6, 744.95, CAN)
    b.murete(m, [(199.2, 127.7), (212.4, 136.9)], 0.35, 743.5, 744.75, CAN)
    f = b.Face(m, (208.9, 138.6), (0.77, 0.64))   # abrigo de madeira da escada do pátio (G-207)
    f.bloco(-1.0, 1.0, ZDECK - 0.5, ZDECK + 2.3, -1.6, 0.0, MDC)
    f.bloco(-1.2, 1.2, ZDECK + 2.3, ZDECK + 2.42, -1.8, 0.2, MDC)
    b.solido(m, Pg([(205.4, 146.0), (209.6, 140.6), (210.4, 141.2), (206.2, 146.6)]), 744.9, 745.6, BUX)  # sebe do lado do pátio
    # respiros redondos
    for x, y in RESPIROS:
        cel = [float(plano(a)(x, y)) for a, pg in zip(D["aguas"], aguas) if pg.buffer(0.4).contains(shapely.Point(x, y))]
        z0 = max(cel) if cel else ZTERRA
        b.cilindro(m, (x, y), 0.62, z0 - 0.6, z0 + 0.95, CAN, k=14)
        b.cilindro(m, (x, y), 0.80, z0 + 0.95, z0 + 1.25, CAN, k=14)
        b.cilindro(m, (x, y), 0.45, z0 + 1.25, z0 + 1.27, SOM, k=14)
    # fachada sobre a rua, com as janelas de portada escura, a porta e o retorno do lado do jardim (F56)
    f, L = b.Face.entre(m, FACH[0], FACH[1])
    zt = 745.0
    vaos = [f.janela(s, 740.9, 1.0, 1.5, prof=0.3, fundo=VID) for s in (3.2, 7.4, 12.6)]
    vaos += [f.janela(5.2, 738.7, 0.9, 0.7, prof=0.3, grade=True), f.janela(8.6, 737.15, 1.7, 2.5, prof=0.9, mold=0.0)]
    f.parede(shapely.box(0, 736.0, L, zt), vaos, ALV)
    corpo = Pg([FACH[0], (189.4, 129.4), OESTE[1], OESTE[0], SO, (200.2, 112.8), FACH[1]]).difference(RECINTO)
    for a in b.aneis(corpo):
        for p0, p1 in zip(a, np.roll(a, -1, 0)):
            meio = shapely.Point((p0 + p1) / 2)
            if meio.distance(shapely.LineString(FACH)) > 0.05 and meio.distance(shapely.LineString([(189.4, 129.4), OESTE[1]])) > 0.05:
                m.face([(*p0, 736.0), (*p1, 736.0), (*p1, zt), (*p0, zt)], ALV)
    b.tampo(m, corpo, zt, CAN)
    b.solido(m, Pg([(186.9, 127.2), (189.3, 128.9), (191.6, 125.4), (189.2, 123.4)]), zt, zt + 0.6, ALV, topo=LAJ)
    f2, L2 = b.Face.entre(m, OESTE[2], (189.4, 129.4))   # retorno do lado do jardim
    f2.parede(shapely.box(0, 739.0, L2, zt), [f2.janela(3.0, 741.6, 0.9, 1.1, prof=0.3, fundo=VID)], ALV)
    # poço da entrada (F56), muro do lado da rua, muros e degraus do jardim
    b.cilindro(m, (185.6, 124.6), 0.95, 737.0, 738.0, CAN, k=16)
    b.cilindro(m, (185.6, 124.6), 0.7, 738.0, 738.02, SOM, k=16)
    for dx in (-1.0, 1.0):
        b.cilindro(m, (185.6 + dx * 0.77, 124.6 - dx * 0.64), 0.07, 737.0, 739.5, MAD, k=6)
    K.barra(m, (184.7, 125.35, 739.45), (186.5, 123.85, 739.45), 0.08, MAD)
    b.murete(m, [(189.6, 106.6), (187.2, 107.0), (185.8, 113.0), (183.0, 119.0), (181.0, 124.6), (180.4, 128.4)], 0.55, 736.6, [740.6, 740.6, 740.7, 740.9, 741.0, 741.2], CAN)
    b.murete(m, [(174.4, 140.0), (183.0, 139.7), (188.7, 138.1), (193.7, 134.5), (194.5, 131.8)], 0.5, 740.0, [742.5, 743.0, 743.8, 744.6, 744.8], ALV, capa=CAN)
    b.murete(m, [(180.4, 128.4), (176.2, 128.6), (174.2, 140.0)], 0.4, 739.4, 741.1, ALV, capa=CAN)
    b.murete(m, [(180.4, 128.4), (183.4, 128.6), (186.4, 127.6)], 0.4, 736.6, 741.1, ALV, capa=CAN)
    # buxo em canteiros recortados (G-207: letras e volutas), aqui em linhas e círculos baixos
    jd = JARDIM_TM.buffer(-0.9)
    rng = np.random.default_rng(1733)
    for c, r in (((180.6, 134.0), 2.1), ((185.6, 134.2), 1.9), ((189.4, 133.4), 1.2)):
        anel = shapely.Point(c).buffer(r, quad_segs=5)
        for g in (anel.difference(anel.buffer(-0.4)), anel.buffer(-0.9).difference(anel.buffer(-1.25))):
            g = g.intersection(jd)
            if not g.is_empty:
                b.solido(m, g, 740.5, 741.25, BUX)
    livre = jd.difference(shapely.union_all([shapely.Point(c).buffer(r + 0.4) for c, r in (((180.6, 134.0), 2.1), ((185.6, 134.2), 1.9), ((189.4, 133.4), 1.2))]))
    for x in np.arange(176.5, 192.5, 1.15):
        for y in np.arange(129.5, 140.0, 1.3):
            g = shapely.box(x, y, x + rng.uniform(0.35, 0.95), y + rng.uniform(0.35, 1.0)).intersection(livre)
            if g.area > 0.12:
                b.solido(m, g, 740.5, 741.1 + rng.uniform(0, 0.15), BUX)
    # vedação de postes no terrapleno, a norte da rampa (G-207)
    linha = np.array([(196.4, 139.0), (201.8, 148.6), (207.6, 156.8), (213.0, 167.8)])
    for p in K.densificar(linha, 2.6):
        z = float(K.cota_t(*b.tm(p)))
        b.cilindro(m, p, 0.05, z - 0.2, z + 0.95, MAD, k=5)
    q = np.array(m.v)   # tudo o que está acima foi medido na quadrícula da nuvem e da ortofoto
    q[:, :2] = b.tm(q[:, :2])
    m.v = [tuple(p) for p in q]
    b.objeto(m, "Casamatas", "casamatas", "Muralhas", uv=2.5)
    b.evitar(b.tm(RECINTO.buffer(4)))
    b.evitar(Pg([(194, 103), (213, 103), (213, 112), (194, 112)]))  # um volume do casario que não existe na ortofoto
    b.evitar(b.tm(JARDIM_TM.union(ENTRADA_TM).union(RAMPA_TM).buffer(0.5)))
    K.MEDIDAS["casamatas"] = {"faces": len(m.f), "aguas": len(aguas), "area_m2": round(RECINTO.area)}
    print("  casamatas:", len(m.f), "faces")
