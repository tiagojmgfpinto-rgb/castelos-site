"""Quartel das Esquadras (G11, G12): arcaria com terraço corrido e guarda de granito dos dois lados, andar recuado,
cornija de granito, telhado de quatro águas com chaminés baixas e, no topo nordeste, dois lanços em V que descem para
uma escadaria em pirâmide. Medido na nuvem de pontos (cortes) e nas fotografias F27 a F33 e G-021.

Referencial: s ao longo da fachada sudeste (0 no canto nordeste do terraço), t para fora dela. O edifício é simétrico
em relação a t = TM."""
import math

import numpy as np
import shapely

from . import base as b
from .base import K, CAN, ALV, SOM, MV, RBQ as CAL, LAJ, TEL, VID

Q = b.Loc((100.6, -147.3), (0.55623, -0.83103))
TM = -6.38                       # eixo do edifício
SO, SN, SG = -105.5, -2.2, 0.42  # topo sudoeste, parede nordeste do andar, face da guarda do lado nordeste
DP, DA, DG = 6.28, 8.08, 8.28    # meia largura: paredes do andar, face da arcaria, face da guarda
ZT, ZGU, ZI, ZB = 748.27, 749.15, 745.9, 751.85   # terraço, topo da guarda, imposta, base da cornija
NAR, PAS = 21, 4.78
SARC = [-2.45 - PAS * (k + 0.5) for k in range(NAR)]
R, FL = 1.86, 1.76               # meia largura e flecha dos arcos
ZP, NDEG = 745.78, 12            # patamar do meio e degraus da pirâmide
CHAMINES = [-21.6, -31.2, -36.0, -40.8, -45.5, -55.1, -59.8, -64.4, -69.2, -74.0, -78.9, -88.2, -93.0, -97.7, -102.3]
zse = lambda s: np.interp(s, [-106, -97, -57, -27, -8, 0, 8], [743.65, 743.72, 744.08, 743.85, 743.52, 743.35, 743.15])
znw = lambda s: np.interp(s, [-106, -97, -57, -27, -8, 0, 8], [743.75, 743.75, 744.22, 743.97, 743.66, 743.4, 743.2])


def _pir(i, folga=0.0):
    """Contorno do degrau i da pirâmide (0 = patamar)."""
    h = 1.75 + 0.47 * i + folga
    return Q.poly([(SG - 0.3, TM - h), (2.6 + 0.42 * i + folga, TM - h), (2.6 + 0.42 * i + folga, TM + h), (SG - 0.3, TM + h)])


def preparar():
    corpo = Q.poly([(SO, TM - DA), (SG, TM - DA), (SG, TM + DA), (SO, TM + DA)])
    pir = _pir(NDEG, -0.42)
    b.buraco(corpo.union(pir).buffer(-0.06))
    fora = corpo.union(pir)
    for sg, z in ((1, zse), (-1, znw)):
        q = [(SO - 2, TM + sg * (DA - 0.5)), (10, TM + sg * (DA - 0.5)), (10, TM + sg * (DA + 3.2)), (SO - 2, TM + sg * (DA + 3.2))]
        b.nivelar(Q.poly(q), lambda X, Y, z=z: z(Q.st(X, Y)[0]), 1.2)
    b.nivelar(Q.poly([(0, TM - DA - 1), (10.5, TM - DA - 1), (10.5, TM + DA + 1), (0, TM + DA + 1)]),
              lambda X, Y: np.interp(Q.st(X, Y)[0], [0, 5, 8, 11], [743.38, 743.28, 743.2, 743.1]), 1.5)
    # topo sudoeste: calçada plana ao pé da parede (o relevo medido subia em ondas e tapava a base)
    b.nivelar(Q.poly([(SO - 3.4, TM - DA - 3), (SO + 0.5, TM - DA - 3), (SO + 0.5, TM + DA + 1.1), (SO - 3.4, TM + DA + 1.1)]), 743.66, 1.5)
    b.CHAO.append(("calcada", fora.buffer(9, join_style="mitre").intersection(Q.poly([(SO - 3, -40), (40, -40), (40, 9.4), (SO - 3, 9.4)]))))
    b.DENSOS.append(fora.buffer(1.6))
    # o talude do terrapleno ao longo da rua do Quartel é direito na nuvem (pé a t = 9,4, aresta 1,6 m atrás, 3 m de alto)
    ss = np.arange(-117, -27.9, 3.0)
    t0 = np.interp(ss, [-117, -110, -105, -99, -28], [13.3, 11.6, 10.7, 9.5, 9.4])
    p1 = np.array([Q.p(s, t + 2.2) for s, t in zip(ss, t0)])
    z1 = np.convolve(np.pad(K.cota(p1[:, 0], p1[:, 1]), 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
    b.talude(Q, ss, t0, t0 + 1.6, np.minimum(zse(ss) + 0.02, K.cota(*np.array([Q.p(s, t - 0.8) for s, t in zip(ss, t0)]).T) + 0.05), z1)


def _fachada(m, f, zchao):
    """Uma das duas fachadas compridas: f tem a origem no eixo (d conta-se a partir de TM); s para a direita."""
    sg = 1 if f.u @ Q.u > 0 else -1
    a, c = sorted((sg * SO, sg * SG))
    cs = [sg * s for s in SARC]
    base = 742.6
    pano = shapely.box(a, base, c, ZT - 0.02)
    arcos = [b.arco(s, base - 0.5, R, ZI - base + 0.5, ry=FL, k=14) for s in cs]
    g = pano.difference(shapely.union_all(arcos))
    f.extrudir(g.intersection(shapely.box(-200, ZI, 200, 760)), DP, DA, CAL)
    f.extrudir(g.intersection(shapely.box(-200, 0, 200, ZI)), DP, DA, CAN)
    # impostas, pilares salientes e o pano caiado das pontas até ao cunhal
    bord = sorted([a] + [s + e * R for s in cs for e in (-1, 1)] + [c])
    for s0, s1 in zip(bord[::2], bord[1::2]):
        if s1 - s0 < 1.6:
            f.bloco(s0 - 0.05, s1 + 0.05, base, ZI - 0.16, DA - 0.4, DA + 0.05, CAN)
            f.bloco(s0 - 0.1, s1 + 0.1, ZI - 0.16, ZI, DA - 0.4, DA + 0.1, CAN)
        else:
            x0, x1 = (s0 + 0.55, s1 - 0.1) if abs(s1 - c) < 0.1 else (s0 + 0.1, s1 - 0.55)
            f.bloco(x0, x1, base, ZI + 0.02, DA - 0.02, DA + 0.02, CAL)
    # parede do fundo com as portas verdes; o arco do meio é passante
    pz = lambda s: float(zchao(sg * s)) + 0.12
    vaos = []
    for k, s in enumerate(cs):
        if k == NAR // 2:
            vaos.append(dict(g=arcos[k].intersection(shapely.box(-200, base - 0.1, 200, 760)), prof=0.0, fundo=None))
            continue
        z = pz(s)
        p = shapely.box(s - 0.55, z, s + 0.55, z + 2.1)
        vaos.append(dict(g=p, prof=0.22, fundo=MV))
        f.extrudir(p.buffer(0.2, join_style="mitre").difference(p).intersection(shapely.box(-200, z, 200, 760)), DP, DP + 0.06, CAN)
        f.bloco(s - 0.03, s + 0.03, z, z + 2.1, DP - 0.21, DP - 0.17, SOM)
    f.parede(shapely.box(a, base, c, ZT), vaos, CAL, d=DP)
    # passeio lajeado dentro da arcaria e degrau para a rua
    q = lambda s0, s1, d0, d1: shapely.Polygon([f.p(s0, 0, d0)[:2], f.p(s1, 0, d0)[:2], f.p(s1, 0, d1)[:2], f.p(s0, 0, d1)[:2]])
    lin = np.linspace(a, c, 23)
    for s0, s1 in zip(lin, lin[1:]):
        b.solido(m, q(s0, s1, DP - 0.3, DA + 0.55), 742.6, lambda x, y: float(zchao(Q.st(x, y)[0])) + 0.12, LAJ)
    # terraço e guarda de granito
    b.tampo(m, q(a, c, DP, DG - 0.3), ZT, LAJ)
    f.bloco(a, c, ZT - 0.22, ZT - 0.02, DA - 0.1, DG + 0.06, CAN)
    f.bloco(a, c, ZT - 0.02, ZGU - 0.16, DG - 0.4, DG, CAN)
    f.bloco(a, c, ZGU - 0.16, ZGU, DG - 0.46, DG + 0.06, CAN)
    # andar de cima: janelas (só o vão de cima se vê por trás da guarda) e cunhais
    a2, c2 = sorted((sg * SO, sg * SN))
    jan = []
    for s in cs:
        s = min(max(s, a2 + 1.8), c2 - 1.8)
        p = shapely.box(s - 0.46, 749.1, s + 0.46, 750.45)
        jan.append(dict(g=p, prof=0.25, fundo=MV))
        f.extrudir(p.buffer(0.16, join_style="mitre").difference(p), DP, DP + 0.05, CAN)
        f.bloco(s - 0.34, s + 0.34, 749.75, 750.33, DP - 0.24, DP - 0.215, VID)
    f.parede(shapely.box(a2, ZT, c2, ZB + 0.05), jan, CAL, d=DP)
    for s0, s1 in ((a2, a2 + 0.95), (c2 - 0.95, c2)):
        f.bloco(s0, s1, ZT, ZB, DP - 0.2, DP + 0.05, CAN)
    # cunhais do corpo de baixo
    f.bloco(c - 1.15, c, base, ZT - 0.2, DA - 0.4, DA + 0.06, CAN) if sg > 0 else f.bloco(a, a + 1.15, base, ZT - 0.2, DA - 0.4, DA + 0.06, CAN)
    f.bloco(a, a + 0.9, base, ZT - 0.2, DA - 0.4, DA + 0.06, CAN) if sg > 0 else f.bloco(c - 0.9, c, base, ZT - 0.2, DA - 0.4, DA + 0.06, CAN)


def construir():
    m = K.Malha()
    o = Q.p(0, TM)
    fse, fnw = b.Face(m, o, Q.n), b.Face(m, o, -Q.n)
    _fachada(m, fse, zse)
    _fachada(m, fnw, znw)
    # passagem do meio, de lado a lado
    sm = SARC[NAR // 2]
    b.varrer_perfil(m, [(R, 0.0), (R, 2.6)] + [(R * math.cos(v), 2.6 + FL * math.sin(v)) for v in np.linspace(0, math.pi, 15)[1:-1]] + [(-R, 2.6), (-R, 0.0)],
                    [(*Q.p(sm, TM - DP), ZI - 2.6), (*Q.p(sm, TM + DP), ZI - 2.6)], CAL)
    b.tampo(m, Q.poly([(sm - R, TM - DP), (sm + R, TM - DP), (sm + R, TM + DP), (sm - R, TM + DP)]), 744.18, LAJ)
    for s0, s1 in ((SO + 0.5, sm - R - 0.3), (sm + R + 0.3, SN - 0.5)):   # miolo opaco: sem luz a atravessar os vãos
        b.solido(m, Q.poly([(s0, TM - DP + 0.6), (s1, TM - DP + 0.6), (s1, TM + DP - 0.6), (s0, TM + DP - 0.6)]), 743.0, 752.8, SOM)
    # topo sudoeste
    fs = b.Face(m, Q.p(SO, TM), -Q.u)
    fs.parede(shapely.union(shapely.box(-DA, 742.6, DA, ZT), shapely.box(-DP, ZT - 0.1, DP, ZB + 0.05)), (), CAL)
    for sg in (-1, 1):
        fs.bloco(sg * DP, sg * (DP - 0.95), ZT, ZB, -0.2, 0.05, CAN)
        fs.bloco(sg * DA, sg * (DA - 0.9), 742.6, ZT - 0.2, -0.2, 0.05, CAN)
        fs.bloco(sg * DP, sg * DG, ZT - 0.02, ZGU, -0.4, 0.0, CAN)
    # topo nordeste: andar recuado com as armas e os cunhais
    fa = b.Face(m, Q.p(SN, TM), Q.u)
    fa.parede(shapely.box(-DP, 743.0, DP, ZB + 0.05), (), CAL)
    for sg in (-1, 1):
        fa.bloco(sg * DP, sg * (DP - 0.95), ZT, ZB, -0.2, 0.05, CAN)
    b.armas(fa, 0.0, 748.75, 2.05, 0.05)
    # lanços em V: do patamar do meio para os cantos do terraço
    fn = b.Face(m, Q.p(SG, TM), Q.u)
    h0, h1, nd = 1.2, 5.2, 13
    base = 742.6
    b.solido(m, Q.poly([(SN, TM - h0), (SG - 0.38, TM - h0), (SG - 0.38, TM + h0), (SN, TM + h0)]), base, ZP, LAJ)
    b.solido(m, Q.poly([(SG - 0.38, TM - h0 + 0.02), (SG, TM - h0 + 0.02), (SG, TM + h0 - 0.02), (SG - 0.38, TM + h0 - 0.02)]), base, ZP, LAJ)
    for sg in (-1, 1):
        larg = SG - 0.4 - SN
        b.degraus(m, Q.p((SN + SG - 0.4) / 2, TM + sg * h0), Q.p((SN + SG - 0.4) / 2, TM + sg * h1), larg, nd, ZP, ZT, base, CAN)
        b.tampo(m, Q.poly([(SN, TM + sg * h1), (SG - 0.4, TM + sg * h1), (SG - 0.4, TM + sg * DP), (SN, TM + sg * DP)][::sg]), ZT, LAJ)
        b.tampo(m, Q.poly([(SN, TM + sg * DP), (SG - 0.4, TM + sg * DP), (SG - 0.4, TM + sg * (DG - 0.4)), (SN, TM + sg * (DG - 0.4))][::sg]), ZT + 0.004, LAJ)
        # pano caiado por fora e guarda de granito que acompanha os degraus
        rampa = [(sg * h0, ZP + 0.05), (sg * h1, ZT), (sg * DA, ZT)]
        fn.extrudir(shapely.Polygon([(sg * h0, base)] + rampa + [(sg * DA, base)]), -0.38, -0.02, CAL, tras=True)
        fn.extrudir(shapely.Polygon(rampa[:2] + [(sg * DG, ZT), (sg * DG, ZGU), (sg * (h1 - 0.1), ZGU), (sg * h0, ZP + 1.0)]), -0.4, 0.04, CAN, tras=True)
        fn.bloco(sg * DA, sg * (DA - 1.15), base, ZT - 0.02, -0.4, 0.06, CAN)
        fn.bloco(sg * (DA + 0.1), sg * (DA - 1.25), base, float((zse if sg < 0 else znw)(0)) + 0.55, -0.4, 0.12, CAN)
    # pirâmide de degraus
    for i in range(NDEG):
        z = ZP - 0.01 - i * 0.205
        sup = _pir(i) if i == 0 else _pir(i).difference(_pir(i - 1).buffer(-0.05))
        b.solido(m, sup, 742.6 if i == NDEG - 1 else z - 0.26, z, CAN, topo=LAJ)
    # cornija de granito e telhado
    cx = shapely.box(SO, TM - DP, SN, TM + DP)
    ring = lambda e: Q.poly(shapely.get_coordinates(cx.buffer(e, join_style="mitre"))[:-1])
    for z0, z1, e in ((ZB, ZB + 0.3, 0.09), (ZB + 0.3, ZB + 0.55, 0.2), (ZB + 0.55, ZB + 0.86, 0.38)):
        b.solido(m, ring(e).difference(ring(-0.3)), z0, z1, CAN, fundo=True)
    ez, eb = 752.92, 0.55
    n = [(cx.bounds[0] - eb, cx.bounds[2] + eb, DP + eb, ez), (cx.bounds[0] - eb + 3.45, cx.bounds[2] + eb - 3.45, DP + eb - 3.45, 753.83)]
    rt = (cx.bounds[0] - eb + 6.6, cx.bounds[2] + eb - 6.6, 755.03)
    cto = lambda q: [(*Q.p(q[0], TM - q[2]), q[3]), (*Q.p(q[1], TM - q[2]), q[3]), (*Q.p(q[1], TM + q[2]), q[3]), (*Q.p(q[0], TM + q[2]), q[3])]
    A0, A1 = cto(n[0]), cto(n[1])
    r0, r1 = (*Q.p(rt[0], TM), rt[2]), (*Q.p(rt[1], TM), rt[2])
    baixo = [(x, y, z - 0.16) for x, y, z in A0]
    for i in range(4):
        j = (i + 1) % 4
        m.face([A0[i], A0[j], A1[j], A1[i]], TEL)
        m.face([baixo[i], baixo[j], A0[j], A0[i]], TEL)
    m.face(baixo[::-1], TEL)
    m.face([A1[0], A1[1], r1, r0], TEL), m.face([A1[1], A1[2], r1], TEL), m.face([A1[2], A1[3], r0, r1], TEL), m.face([A1[3], A1[0], r0], TEL)
    b.murete(m, [r0[:2], r1[:2]], 0.3, rt[2] - 0.05, rt[2] + 0.09, TEL)
    # chaminés: quinze baixas na cumeeira (nuvem) e as duas grandes do topo nordeste (F27)
    for s in CHAMINES:
        c = Q.p(s, TM)
        m.caixa(c, Q.u, 1.5, 1.05, 754.4, 755.62, CAN)
        m.caixa(c, Q.u, 1.66, 1.2, 755.62, 755.76, CAN)
    for s, la, lb, z1 in ((-7.6, 1.7, 1.35, 756.35), (-12.4, 1.6, 1.2, 755.95)):
        c = Q.p(s, TM - 0.1)
        K.piramide(m, c, Q.u, la, 754.35, z1 - 0.14, CAN, lado1=la * 0.8)
        m.caixa(c, Q.u, la * 0.86, la * 0.86, z1 - 0.14, z1, CAN)
    b.objeto(m, "Quartel_Esquadras", "quartel_esquadras", "Igrejas", uv=2.5)
    b.evitar(Q.poly([(SO - 1, TM - DG - 1.5), (9, TM - DG - 1.5), (9, TM + DG + 1.5), (SO - 1, TM + DG + 1.5)]))
    K.MEDIDAS["quartel"] = {"arcos_por_fachada": NAR, "janelas_por_fachada": NAR, "chamines_baixas": len(CHAMINES), "chamines_grandes": 2, "degraus_escadaria": NDEG}
    print("  Quartel:", len(m.f), "faces")
