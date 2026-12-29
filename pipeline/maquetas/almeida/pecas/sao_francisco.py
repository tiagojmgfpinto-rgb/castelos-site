"""Portas de São Francisco (G04 a G06, L01): a porta de dentro com o corpo abobadado por trás, a ponte maciça, a porta
de fora com o seu corpo de duas naves, e os muros baixos do largo com os obeliscos.

Medidas da nuvem de pontos na cena (b.tm) e das fotografias F03, F06, F10, T10 e T03 à escala da nuvem: o vão da porta
de dentro tem 2,6 m (a 0.8 dava-lhe 3,2) e o frontispício 9,8 m, 3,8 vezes o vão."""
import math

import numpy as np
import shapely

from . import base as b
from .base import K, CAN, ALV, SOM, MAD, LAJ, LIS, CLC, TER, REL, ADU, CAP, COD, GUA, FRO, TCH

Pg = shapely.Polygon

# ---------------------------------------------------------------- porta de dentro
D = b.Loc((123.6, -175.95), (0.57, -0.8217))     # eixo da ponte e do corpo; t = 0 na face do frontispício
ND = D.n * math.cos(math.radians(3)) - D.u * math.sin(math.radians(3))   # a frontaria está 3° rodada em relação à ponte
SD, RD, OD = 742.42, 1.3, 2.37
ZTR = 743.25                                     # chão da rua, à saída
RUA = lambda s: -24.9 + (s + 11.4) * 0.1155      # muro da rua (a poente do corpo), em t
AGUAS = [(-12.6, 747.45), (-8.0, 748.75), (-4.0, 749.6), (0.0, 750.25), (4.0, 749.6), (8.0, 748.7), (10.6, 748.0)]
zagua = lambda s: np.interp(s, [a[0] for a in AGUAS], [a[1] for a in AGUAS])
TALUDE = [(-12.3, 0.3), (12.5, 0.9), (12.7, 4.6), (-12.1, 4.0)]
PD_E = [(-2.35, 0.75), (-2.35, 9), (-2.0, 16), (-2.1, 25), (-2.15, 37.0)]
PD_D = [(1.75, 0.95), (1.75, 9), (1.55, 16), (1.75, 26), (1.7, 30.6)]
# a porta do passadiço de madeira, que atravessa a ponte para lá do contraforte (T13 e ortofoto)
PASSA = dict(loc=D, t0=29.3, t1=30.5, nasc=740.05, flecha=0.0, mat=b.TUN)
zpd = b.interp_t(D, [0, 8, 24, 38], [742.45, 742.4, 742.2, 742.08])

# ---------------------------------------------------------------- porta de fora
F_ = b.Loc((147.6 - 0.75 * 0.9629, -263.7 + 0.75 * 0.27), (-0.27, -0.963))   # s = 0 no eixo do vão
SF, RF, OF = 741.0, 1.32, 2.3
TF = 0.45                                        # plano da frente
W0, W1, WA = -4.65, 12.65, 4.05                  # paredes de poente e nascente e parede da ala, em s
TR, TA = -16.5, -22.7                            # traseira do corpo e da ala
NAVES = [(W0, 745.75), (0.05, 746.85), (4.45, 745.9), (7.95, 746.9), (W1, 745.75)]
znave = lambda s: np.interp(s, [a[0] for a in NAVES], [a[1] for a in NAVES])
PF_E = [(-2.1, 0.7), (-2.1, 5), (-2.6, 9), (-2.75, 14.5), (-3.2, 17)]
PF_D = [(2.1, 0.7), (2.05, 5), (1.75, 9), (1.65, 14), (2.25, 17.3)]
zpf = b.interp_t(F_, [0, 5, 14, 20, 30], [741.0, 740.97, 740.8, 740.65, 740.4])
LARGO_O = [(133.8, -281.75), (127.0, -279.8), (119.3, -277.6), (113.0, -280.3), (109.3, -293.8), (102.2, -297.3), (99.8, -299.5), (96.2, -312.0)]
LARGO_E = [(144.4, -281.5), (147.45, -286.2), (160.85, -290.5), (164.5, -297.1), (160.15, -310.5), (163.2, -317.0)]
OBELISCOS = [((133.8, -281.75), 3.75), ((147.45, -286.2), 3.7)]
MARCOS = [((119.3, -277.6), 3.0), ((109.3, -293.8), 2.9), ((102.2, -297.3), 2.7), ((160.85, -290.5), 3.1), ((164.5, -297.1), 3.0), ((160.15, -310.5), 2.95)]


GUARDA_E = [D.p(1.7, 30.6), (147.0, -205.3), (149.6, -203.6), (152.0, -202.0), (153.6, -200.9)]
# escada da rua, a nascente do corpo (nuvem): patamar a 745,9, degraus para nascente e saída entre o muro e a escarpa
ER_PAT = [(125.95, -148.64), (127.38, -150.69), (129.3, -148.9), (128.3, -147.0), (129.7, -146.6), (129.7, -145.3), (128.9, -145.3)]
ER_A, ER_B = [(129.3, -148.9), (128.3, -147.0)], [(132.0, -147.1), (131.2, -145.9)]
ER_CHAO = [(129.72, -146.4), (131.2, -145.9), (132.0, -147.1), (132.6, -146.4), (132.6, -145.8), (131.3, -144.6), (131.1, -143.4), (130.2, -143.4), (129.72, -144.9)]
ER_MURO = [(126.75, -151.35), (129.5, -149.3), (132.2, -147.4), (132.95, -146.6), (132.95, -145.6), (131.65, -144.5), (131.45, -143.5), (132.1, -142.6)]
# o muro de suporte da rua para nascente (x, y, cota da rua), 0,8 a 3,5 m de altura: na 0.8 estava 2 m atrás e era um pano solto
RUA_L = [(134.42, -141.71, 743.2), (136.75, -139.75, 743.3), (139.27, -138.13, 743.3), (141.95, -136.77, 743.55), (144.38, -134.97, 743.7), (146.95, -133.44, 743.95), (149.63, -132.08, 744.2), (152.37, -130.8, 744.45), (155.05, -129.44, 744.75), (157.73, -128.07, 744.95), (160.36, -126.63, 745.25), (163.14, -125.44, 745.45), (165.97, -124.33, 745.7), (168.65, -122.97, 745.95), (171.48, -121.86, 746.15)]
ER_ESC = lambda: [D.p(13.6, RUA(13.6) + 0.45), D.p(17.5, -21.1), D.p(17.5, -18.6), D.p(13.6, -18.6)]
MURO_O = [D.p(-2.15, 36.8), (143.85, -209.2), (142.95, -210.65), (141.9, -211.6)]


def _corpo_d():
    return [(-13.3, -0.3), (13.5, 1.1), (13.6, RUA(13.6)), (-16.4, RUA(-16.4)), (-16.4, -7.4), (-12.6, -7.4), (-12.6, -3.0), (-13.3, -3.0)]


def _corpo_f():
    return [(W0, TF - 0.05), (W1, TF - 0.05), (W1, TA), (WA, TA), (WA, TR), (W0, TR)]


def cortar():
    b.CORTES.append(Pg([(124, -153), (138, -153), (150, -138), (146, -131), (124, -140)]))
    b.CORTES.append(shapely.Point(D.p(-2.15, 37.0)).buffer(4.0))   # o muro do revelim acaba na guarda da ponte
    b.CORTES.append(D.poly([(-12.2, -6), (12.6, -6), (12.6, 9), (-12.2, 9)]))
    b.CORTES.append(F_.poly([(-2.95, 0), (2.45, 0), (2.2, 22), (-4.0, 22)]))   # os lados da ponte, que o traçado tomou por escarpas
    b.CORTES.append(F_.poly([(W0 - 0.3, -9), (W1 + 0.2, -9), (W1 + 0.2, 5), (W0 - 0.3, 5)]))


PASSADICO = [[tuple(D.p(-2.75, 29.9)), (135.6, -204.2), (131.4, -208.0), (121.4, -218.3), (112.4, -229.0), (106.6, -241.0), (103.4, -253.5), (101.2, -260.8)],
             [(167.5, -191.7), (177.0, -189.6), (186.5, -188.0), (201.0, -187.0), (211.4, -188.5)]]
CAMINHO = [(147.0, -206.0), (149.8, -213.0), (151.8, -219.0), (153.4, -230.0), (153.4, -238.0), (150.6, -248.0)]


# a faixa de lajes segue da ponte até ao corpo da porta de fora (G-015, F03)
# direita ao longo da ponte; à saída dobra devagar para sul (eixo lido em F03 pela câmara de V07)
SEGUE_XY = [np.array(q) for q in ((142.4, -202.4), (143.9, -204.6), (145.6, -207.1), (147.0, -209.6), (148.2, -212.2), (149.3, -215.2), (150.4, -218.8), (151.5, -223.4), (152.4, -228.8), (152.9, -234.5),
                                  (152.7, -240.0), (152.0, -244.6), (151.35, -247.7))]


def zjunta(x, y):
    """Chão onde a ponte de dentro acaba na calçada: a mesma rasante, sem degrau."""
    return zpd(x, y)


def preparar():
    # classes do chão no fosso e no revelim: o caminho entre as duas portas é calçada e o fosso é relva (G-015, G-243)
    b.CHAO.append(("relva", D.poly([(-16, 4.6), (14, 5.2), (14, 29.5), (3, 31.5), (-3, 37.5), (-16, 34.0)])))
    b.CHAO.append(("relva", shapely.LineString(CAMINHO).buffer(11).difference(D.poly([(-20, -50), (30, -50), (30, 33), (-20, 39)]))))
    b.CHAO.append(("calcada", shapely.LineString(CAMINHO).buffer(2.9, cap_style="flat")))
    b.CHAO.append(("calcada", F_.poly([(W0 + 0.5, TR), (W1, TR), (W1, TA - 4), (W0 + 0.5, TA - 4)])))
    # porta de dentro: corpo, talude e ponte
    cd = D.poly(_corpo_d())
    # entre a escada de nascente e o muro da frente o terreno desce à vista (MDT 747 -> 742,4)
    b.buraco(cd.difference(D.poly([(10.65, -6.95), (13.9, -6.95), (13.9, -0.5), (10.65, -0.5)])).union(D.poly(TALUDE)).buffer(-0.05))
    b.nivelar(D.poly([(-26, -12.5), (-16.4, -7.5), (-16.4, -23.5), (-26, -23.5)]), lambda X, Y: np.clip(746.0 - (D.st(X, Y)[0] + 16.2) * 0.45, 745.9, 748.6), 1.5)
    b.nivelar(D.poly([(13.6, -8), (19, -8), (19, -20), (13.6, -20)]), 747.05, 1.5)
    b.nivelar(D.poly([(-12.0, 4.3), (12.6, 4.8), (12.6, 9), (-12.0, 9)]), 738.1, 1.0, so_baixar=True)
    b.DENSOS.append(cd.buffer(2.5).union(D.poly(TALUDE).buffer(1.5)))
    pd = D.poly(PD_E + PD_D[::-1])
    b.buraco(pd.buffer(-0.08).difference(D.poly([(-9, 37), (9, 30), (9, 60), (-9, 60)])))
    b.nivelar(pd.buffer(2.0).intersection(D.poly([(-9, 4.5), (9, 4.5), (9, 29), (-9, 35.0)])), 738.0, 1.5, so_baixar=True)
    b.nivelar(D.poly([(-2.6, 34.6), (1.9, 28.0), (4, 38), (1, 44), (-3, 44)]), lambda X, Y: zpd(X, Y) - 0.02, 0.4)
    b.CHAO.append(("calcada", D.poly([(-2.6, 36.5), (1.9, 30.0), (7.5, 36.5), (3.0, 41), (3.0, 46), (-2.2, 46)])))
    b.DENSOS.append(pd.buffer(1.5))
    junta = D.poly([(-2.15, 35.0), (1.7, 28.5), (2.25, 37.2), (6.0, 38.0), (2.5, 41.0), (-2.0, 41.0), (-2.25, 38.8)])
    b.nivelar(D.poly([(-2.0, 34.0), (1.6, 28.0), (2.2, 36.5), (6, 37.3), (6.5, 44), (-3, 44), (-2.0, 39.5)]), zjunta, 0.3)
    b.EXATOS.append((junta, lambda x, y, z: zjunta(x, y) + 0.004))
    b.DENSOS.append(junta.buffer(1.0))
    b.DIREITOS.append(junta.buffer(3.5))      # a calçada segue inteira para a ponte
    b.DENSOS.append(shapely.LineString(SEGUE_XY).buffer(1.1))
    rua = D.poly([(-15, RUA(-15) - 0.3), (25, RUA(25) - 0.3), (25, RUA(25) - 5), (-15, RUA(-15) - 5)])
    b.nivelar(rua, lambda X, Y: np.interp(D.st(X, Y)[0], [-16, -8, 0, 14], [743.55, 743.35, 743.2, 743.1]), 0.4)
    b.nivelar(D.poly([(13.6, RUA(13.6) + 0.8), (22, RUA(22) + 0.8), (22, -14), (13.6, -14)]), 747.0, 0.6)
    b.DENSOS.append(rua.buffer(1.5))
    b.DIREITOS.append(rua.buffer(1.5))
    b.CHAO.append(("calcada", rua))
    er = shapely.union_all([Pg(ER_PAT), Pg(ER_A + ER_B[::-1]), Pg(ER_CHAO), Pg(ER_ESC())])
    b.nivelar(shapely.LineString(ER_MURO).buffer(-1.0, single_sided=True, join_style="mitre").difference(er), 746.72, 1.0)
    b.buraco(shapely.union_all([er.buffer(-0.04), shapely.LineString(ER_MURO[:6]).buffer(0.21, cap_style="flat"), shapely.LineString([D.p(13.5, RUA(13.5) + 0.45), (128.8, -145.1)]).buffer(0.25, cap_style="flat")]))
    b.DENSOS.append(er.buffer(2.0))
    lr = ER_MURO[5:] + [q[:2] for q in RUA_L]
    xr, zr = [131.5] + [q[0] for q in RUA_L], [743.2] + [q[2] for q in RUA_L]
    zrua = lambda x, y: np.interp(x, xr, zr)
    ln = shapely.LineString(lr)
    b.nivelar(ln.buffer(3.0, single_sided=True).difference(er.buffer(0.3)), zrua, 0.5, so_baixar=True)
    b.nivelar(ln.buffer(-1.0, single_sided=True).difference(er.buffer(0.3)), 746.72, 0.6)
    b.degrau_muro(lr, zrua, 746.72)
    # muro da rua do corpo: a rua chega plana ao pé
    b.degrau_muro([D.p(-16.3, RUA(-16.3) + 0.35), D.p(13.6, RUA(13.6) + 0.4), (128.7, -145.15)], lambda x, y: np.interp(D.st(x, y)[0], [-16, -8, 0, 14, 21], [743.5, 743.33, 743.2, 743.15, 743.2]), None)
    fn = Pg([D.p(1.9, 24), D.p(1.9, 30.4), (147.0, -204.95), (149.7, -203.2), (153.3, -200.8), (152, -196.5), (143, -194)])
    b.nivelar(fn, 737.75, 0.3, so_baixar=True)
    b.CHAO.append(("relva", fn))
    b.nivelar(D.poly([(-3.6, 29.2), (3.0, 29.2), (3.0, 30.6), (-3.6, 30.6)]), 737.85, 0.5)
    b.CHAO.append(("terra", D.poly([(-3.4, 29.2), (3.0, 29.2), (3.0, 30.6), (-3.4, 30.6)])))
    # a guarda de nascente da ponte e a que abre para o largo do revelim
    b.degrau_muro([D.p(1.75, 1.8), D.p(1.75, 9), D.p(1.55, 16), D.p(1.75, 26), D.p(1.7, 30.6)], None, None)
    b.degrau_muro(GUARDA_E, None, lambda x, y: np.interp(x, [147.0, 149.6, 152.0, 153.6], [742.09, 741.75, 741.05, 740.55]))
    b.vazar(D.poly([(-2.75, PASSA["t0"] - 0.08), (2.3, PASSA["t0"] - 0.08), (2.3, PASSA["t1"] + 0.08), (-2.75, PASSA["t1"] + 0.08)]), 737.85)
    # porta de fora: corpo e ponte
    cf = F_.poly(_corpo_f())
    b.buraco(cf.buffer(-0.05))
    b.nivelar(F_.poly([(W0, TR + 0.2), (WA, TR + 0.2), (WA, TA), (W1, TA), (W1, TA - 6), (W0 - 0.3, TA - 6)]), 741.45, 1.2)
    b.nivelar(F_.poly([(W0 - 3.5, -1.6), (W0, -1.6), (W0, -10), (W0 - 3.5, -10)]), 745.25, 1.0)
    b.nivelar(F_.poly([(W1, -1.6), (W1 + 3, -1.6), (W1 + 3, -18), (W1, -18)]), 744.3, 1.0)
    b.DENSOS.append(cf.buffer(2.0))
    pf = F_.poly(PF_E[:3] + PF_D[:3][::-1])
    b.buraco(pf.buffer(-0.08))
    b.nivelar(F_.poly([(W0 - 5, TF - 0.5), (W1 + 3, TF - 0.5), (W1 + 3, 8.4), (W0 - 5, 8.4)]), 738.3, 0.6, so_baixar=True)
    b.DENSOS.append(pf.buffer(2.0))
    b.CHAO.append(("relva", F_.poly([(-11, 0.5), (15, 0.5), (15, 17), (2.4, 17), (2.4, 9), (-2.9, 9), (-3.4, 17), (-11, 17)])))
    # o muro baixo que continua a guarda de poente: fosso de um lado, rua do outro (nuvem)
    b.nivelar(Pg([D.p(-2.3, 29), D.p(-2.3, 37.0), (143.55, -209.15), (142.7, -210.45), (141.85, -211.25), (141.2, -211.55), (140.2, -210.9), (136, -207), (134, -200)]), 737.6, 0.35, so_baixar=True)
    b.nivelar(Pg([D.p(-1.9, 37.2), (144.2, -209.2), (143.25, -210.95), (142.4, -212.0), (145, -215), (149, -211), (146, -206)]), 742.1, 0.2, so_subir=True)
    b.degrau_muro([D.p(-2.35, 1.6), D.p(-2.35, 9), D.p(-2.0, 16), D.p(-2.1, 25)] + MURO_O, None, 742.05, lado=-1)
    b.CHAO.append(("calcada", F_.poly([(-2.6, 8.8), (1.7, 8.8), (1.6, 14), (2.2, 17.3), (1.8, 26), (-3.0, 26), (-2.7, 14)])))
    b.nivelar(F_.poly([(-2.6, 9), (1.7, 9), (2.2, 17.3), (-3.1, 17.3)]), zpf, 0.4)


def _passeio(m, loc, f, r, omb, z0, z1, t0, t1, chao=CLC):
    """Passagem abobadada de t0 a t1, com o chão a subir de z0 para z1."""
    q = [loc.p(0, t0), loc.p(0, t1)]
    b.tunel(m, [(*q[0], z0), (*q[1], z1)], r, omb)


def dentro():
    m = K.Malha()
    f = b.Face(m, D.p(0, 0), ND)
    z = lambda h: SD + h
    vao = b.arco(0, z(-0.4), RD, OD + 0.4)
    # muro da frente em ombros: ao meio quase horizontal, dos lados a descer, com o degrau vertical (F03)
    topo = [(-13.0, 4.35), (-10.75, 5.6), (-10.75, 7.0), (-9.2, 7.85), (-7.1, 8.45), (-3.7, 8.72), (0, 8.85), (3.3, 8.82), (7.45, 8.42), (9.2, 7.75), (10.8, 6.95), (10.8, 5.85), (13.2, 4.2)]
    muro = Pg([(-13.0, z(2.6))] + [(s, z(h)) for s, h in topo] + [(13.2, z(2.6))]).buffer(0)
    meio = shapely.box(-4.75, z(-1.0), 4.8, z(7.15))
    f.extrudir(muro.difference(meio), -2.3, -0.35, ALV, tras=True)
    f.extrudir(meio.difference(vao), -2.3, 0.0, FRO, tras=True)
    # capa do coroamento, saliente 6 cm
    t = [(s, z(h)) for s, h in topo]
    capa = shapely.LineString(t).buffer(0.14, cap_style="flat", join_style="mitre", mitre_limit=2)
    f.extrudir(capa, -2.36, -0.27, CAP, tras=True)
    # pano de baixo em talude, com as pontas a abrir (F03, G-015)
    zc = z(2.87)
    for a, c, e in ((-4.75, -13.2, -14.6), (4.8, 13.4, 15.0)):
        P = lambda s, zz: f.p(s, zz, -0.28 + (zc - zz) * 0.19)
        zb = z(-0.9)
        q = [P(a, zb), P(e, zb), P(c, zc), P(a, zc)]
        m.face(q if a > 0 else q[::-1], ALV)
        q2 = [P(e, zb), f.p(e * 0.93, zb, -2.6), f.p(c * 0.98, zc, -2.6), P(c, zc)]
        m.face(q2 if a > 0 else q2[::-1], ALV)
        # cordão grosso
        cam = [f.p(s, zc, -0.18) for s in np.linspace(a, c, 5)]
        k = 10
        per = [(0.27 * math.cos(v), 0.27 * math.sin(v)) for v in np.linspace(0, 2 * math.pi, k + 1)[:-1]]
        cols = b.varrer_perfil(m, per, cam, COD, fechado=True)
        m.face([c_[-1] for c_ in cols], COD)
    # frontispício: plintos, colunas de tambores, entablamento com ressaltos e frontão curvo aberto
    for sg in (-1, 1):
        lo, hi = 1.85, 4.75
        f.bloco(sg * lo, sg * hi, z(-0.8), z(0.32), 0.0, 0.92, FRO)
        f.bloco(sg * (lo + 0.06), sg * (hi - 0.06), z(0.32), z(1.84), 0.0, 0.80, FRO)
        f.bloco(sg * lo, sg * hi, z(1.84), z(2.05), 0.0, 0.92, FRO)
        for c in (2.25, 4.28):
            cc = f.p(sg * c, 0, 0.42)[:2]
            m.cilindro(cc, 0.42, z(2.05), z(2.24), FRO, k=16)
            n = 7
            for i in range(n):   # tambores: anéis salientes e fundos alternados
                h0, h1 = 2.24 + 3.36 * i / n, 2.24 + 3.36 * (i + 1) / n
                m.cilindro(cc, 0.345, z(h0), z(h1 - 0.06), FRO, k=16)
                m.cilindro(cc, 0.30, z(h1 - 0.06), z(h1), FRO, k=16, topo=False)
            m.cilindro(cc, 0.34, z(5.6), z(5.85), FRO, k=16, r1=0.43)
            f.bloco(sg * c - 0.46, sg * c + 0.46, z(5.85), z(6.1), 0.0, 0.88, FRO)
            f.bloco(sg * c - 0.36, sg * c + 0.36, z(6.1), z(6.85), 0.0, 0.76, FRO)
            f.bloco(sg * c - 0.50, sg * c + 0.50, z(6.85), z(7.12), 0.0, 0.92, FRO)
        f.bloco(sg * 2.75, sg * 3.8, z(2.05), z(5.85), 0.0, 0.06, FRO)   # almofada entre as colunas
        f.bloco(sg * 1.5 - 0.09, sg * 1.5 + 0.09, z(5.05), z(5.4), -0.0, 0.012, SOM)   # furos das correntes
    f.aduelas(0, z(0), RD, OD, 0.48, 0.14, n=13)
    b.armas(f, 0.0, z(4.75), 2.1, 0.02)
    f.bloco(-1.05, 1.05, z(4.55), z(4.68), 0.0, 0.22, FRO)
    f.bloco(-5.25, 5.3, z(7.12), z(7.3), -0.35, 1.02, FRO)
    f.bloco(-5.4, 5.45, z(7.3), z(7.46), -0.35, 1.16, FRO)
    R, zc2 = 8.35, z(9.05) - 8.35
    a0 = math.acos(4.95 / R)
    for lo, hi in ((a0, math.pi / 2 - 0.055), (math.pi / 2 + 0.055, math.pi - a0)):
        an = np.linspace(lo, hi, 12)
        for r0, r1, d1 in ((R - 0.42, R - 0.18, 0.72), (R - 0.18, R, 0.95)):
            q = [(r1 * math.cos(v), zc2 + r1 * math.sin(v)) for v in an] + [(r0 * math.cos(v), zc2 + r0 * math.sin(v)) for v in an[::-1]]
            f.extrudir(Pg(q).intersection(shapely.box(-9, z(7.46), 9, z(12))), -0.35, d1, FRO)
    an = np.linspace(a0, math.pi - a0, 25)
    f.extrudir(Pg([(R * math.cos(v), zc2 + R * math.sin(v) - 0.2) for v in an]).intersection(shapely.box(-9, z(7.3), 9, z(12))), -0.35, 0.06, FRO)
    # guarita ao meio, sobre a mísula que desce até à cornija (F03)
    ant = None
    for rr, h, d in ((0.10, 7.47, 0.55), (0.24, 7.75, 0.5), (0.30, 7.85, 0.48), (0.42, 8.3, 0.4), (0.50, 8.4, 0.38), (0.62, 8.85, 0.25), (0.74, 9.0, 0.15), (0.74, 9.12, 0.1)):
        an2 = [f.p(rr * math.cos(v), z(h), d - 0.55 + rr * math.sin(v)) for v in np.linspace(0, 2 * math.pi, 17)[:-1]]
        if ant:
            for i in range(16):
                m.face([ant[i], ant[(i + 1) % 16], an2[(i + 1) % 16], an2[i]], CAN)
        ant = an2
    b.guarita(m, f.p(0.0, 0, -0.62)[:2], SD + 8.0, ND, r=0.70, h=1.95, misula=False, bola=False)
    # passagem, folhas da porta e boca para a rua
    _passeio(m, D, f, 1.45, 2.35, SD + 0.03, ZTR, -2.2, RUA(0) - 0.05)
    b.folhas(f, 1.45, z(0.05), 2.9, -2.35)
    # em F03 o vão é preto: a luz da rua ao fundo não chega à fotografia. Uma face sem costas, a mais de 15 m da boca,
    # escurece a saída a quem olha do fosso; de quem vem da rua não tapa nada
    ms = K.Malha()
    fs = b.Face(ms, D.p(0, -18.2), ND)
    ms.fixas[0] = (*fs.n, 0)
    zs = SD + 0.03 + (ZTR - SD - 0.03) * 16.0 / (-2.2 - RUA(0) + 0.05)
    ms.face([fs.p(s, zz) for s, zz in list(shapely.get_coordinates(b.arco(0, zs - 0.05, 1.46, 2.41)))[:-1]], b.ESP)
    b.objeto(ms, "Sombra_passagem", "portas_sao_francisco", "Portas", uv=2.5)
    b.tampo(m, D.poly([(-1.4, 0.9), (1.4, 0.9), (1.4, -2.3), (-1.4, -2.3)]), SD + 0.02, TCH)
    # cobertura de laje em duas águas muito baixas
    lim = Pg([(-12.6, -2.2), (10.6, -1.0), (10.6, RUA(10.6)), (-12.6, RUA(-12.6))])
    for (s0, z0), (s1, z1) in zip(AGUAS, AGUAS[1:]):
        g = shapely.box(s0, -40, s1, 5).intersection(lim)
        b.tampo(m, D.poly(list(g.exterior.coords)[:-1]), lambda x, y: zagua(D.st(x, y)[0]), LAJ)
    zmdt = lambda s, t: 744.0
    m.face([(*D.p(-12.6, -2.2), 744.0), (*D.p(-12.6, -7.4), 744.0), (*D.p(-12.6, -7.4), zagua(-12.6)), (*D.p(-12.6, -2.2), zagua(-12.6))], ALV)
    m.face([(*D.p(10.6, -7.0), 744.0), (*D.p(10.6, -1.0), 744.0), (*D.p(10.6, -1.0), zagua(10.6)), (*D.p(10.6, -7.0), zagua(10.6))], ALV)
    # escadas laterais: a poente desce da cobertura ao rego (G-015, G-021); a nascente, larga e baixa (ortofoto)
    for (sa, za), (sb, zb), n, ta in (((-12.6, 747.45), (-16.4, 745.95), 8, -7.4), ((10.6, 748.0), (13.6, 747.05), 6, -7.0)):
        for i in range(n):
            s0, s1 = sa + (sb - sa) * i / n, sa + (sb - sa) * (i + 1) / n
            zt = za + (zb - za) * (i + 1) / n
            c = [(s0, ta), (s1, ta), (s1, RUA(s1)), (s0, RUA(s0))]
            g = D.poly(c)
            b.solido(m, g, 743.0, zt, CAN)
    # muro da rua, com a boca da passagem e o coroamento
    fr, L = b.Face.entre(m, D.p(13.6, RUA(13.6)), D.p(-16.4, RUA(-16.4)))
    sa = 13.6
    tz = [(-16.4, 747.2), (-12.6, 747.75), (-8, 749.0), (-1.6, 750.3), (2.4, 750.35), (9.4, 750.0), (10.2, 748.5), (13.6, 747.4)]
    pq = [(sa - s, zz) for s, zz in tz[::-1]]
    g = Pg([(0, 742.4)] + pq + [(L, 742.4)])
    bz = b.arco(sa, ZTR - 0.5, 1.45, 2.85)
    fr.extrudir(g.difference(bz), -0.9, 0.0, ALV, tras=True)
    fr.aduelas(sa, ZTR, 1.45, 2.35, 0.42, 0.09, n=13)
    fr.extrudir(shapely.LineString(pq).buffer(0.13, cap_style="flat", join_style="mitre"), -0.98, 0.08, CAP, tras=True)
    b.solido(m, D.poly([(2.2, RUA(2.2) + 0.8), (9.5, RUA(9.5) + 0.8), (9.5, RUA(9.5) + 3.0), (2.2, RUA(2.2) + 2.0)]), 748.0, lambda x, y: 750.1 - (D.st(x, y)[1] + 22.5) * 0.25, ALV, topo=LAJ)
    b.murete(m, [D.p(13.5, RUA(13.5) + 0.45), (128.9, -145.05)], 0.6, 742.2, [747.6, 746.65], ALV, capa=CAP)
    for i in range(6):
        s0, s1 = 13.6 + 3.9 * i / 6, 13.6 + 3.9 * (i + 1) / 6
        b.solido(m, D.poly([(s0, -18.6), (s1, -18.6), (s1, RUA(s1) + 0.4), (s0, RUA(s0) + 0.4)]), 742.6, 746.87 - 0.184 * i, CAN)
    b.solido(m, Pg(ER_PAT), 742.6, 745.9, ALV, topo=LAJ)
    A0, B0 = np.array(ER_A), np.array(ER_B)
    for i in range(10):
        e0, e1 = A0 + (B0 - A0) * i / 10, A0 + (B0 - A0) * (i + 1) / 10
        b.solido(m, Pg([*e0, *e1[::-1]]), 742.6, 745.73 - 0.175 * i, CAN)
    b.solido(m, Pg(ER_CHAO), 742.6, lambda x, y: float(np.interp(y, [-145.8, -143.5], [744.1, 743.26])), ALV, topo=CLC)
    b.murete(m, ER_MURO + [q[:2] for q in RUA_L], 0.62, 742.6, 746.85, ALV, capa=CAP)
    for sa, t0 in ((-12.6, -7.4), (10.6, -7.0)):    # espelho entre a cobertura e o primeiro degrau
        m.face([(*D.p(sa, t0), 745.0), (*D.p(sa, RUA(sa)), 745.0), (*D.p(sa, RUA(sa)), zagua(sa)), (*D.p(sa, t0), zagua(sa))], CAN)
    # chaminé de granito com as aberturas do capelo
    _chamine(m, (110.39, -168.1), D.u, 1.05, 0.95, 749.2, 751.76)
    # talude de pedra miúda entre as duas escarpas baixas
    a, b_, c, d = (D.p(*q) for q in TALUDE)
    n = 8
    for i in range(n):
        p0, p1 = a + (b_ - a) * i / n, a + (b_ - a) * (i + 1) / n
        q0, q1 = d + (c - d) * i / n, d + (c - d) * (i + 1) / n
        m.face([(*q0, 737.95), (*q1, 737.95), (*p1, z(-0.12)), (*p0, z(-0.12))], ALV)
    for s0, s1, t, sg in ((-12.1, -12.9, 4.2, -1), (12.5, 13.3, 4.8, 1)):   # pontas das escarpas baixas
        g = D.poly([(s0, 0.2), (s1, 0.0), (s1, t), (s0, t)])
        b.solido(m, g, 736.8, 742.25, ALV, topo=CAN)
    # ponte maciça com o contraforte a dois terços (G-015)
    b.ponte(m, D.pts(PD_E), D.pts(PD_D), zpd, 736.2, guarda=0.88, segue=SEGUE_XY, zsegue=lambda x, y: float(K.cota_t(x, y)) + 0.01, passagem=PASSA)
    for lado, s0, s1 in ((-1, -2.6, -4.1), (1, 2.05, 3.5)):
        q = [D.p(s0, 24.6), D.p(s0, 27.0), D.p(s1, 26.6), D.p(s1, 25.0)]
        if lado > 0:
            q = q[::-1]
        zt = [742.2, 742.2, 740.0, 740.0] if lado < 0 else [740.0, 740.0, 742.2, 742.2]
        m.prisma(q, 736.2, zt, ALV)
    # a guarda de poente dobra e segue como muro baixo do revelim (G-015)
    b.murete(m, MURO_O, 0.55, 736.8, [743.0, 742.95, 742.85, 742.5], GUA, arredondado=True)
    m.face([(140.46, -210.69, 736.2), (141.9, -211.87, 736.2), (141.9, -211.87, 742.1), (141.4, -211.46, 742.1), (141.3, -211.37, 741.2)], ALV)
    # guarda que abre para nascente e o pilar com capelo
    p = GUARDA_E
    b.murete(m, p[1:], 0.5, [738.0, 738.0, 737.6, 737.3], [742.95, 742.6, 741.9, 741.4], GUA, arredondado=True)
    b.murete(m, p[:2], 0.5, 737.5, 742.98, GUA, arredondado=True)
    m.caixa((154.0, -200.65), (0.83, 0.55), 0.8, 0.8, 736.8, 742.0, CAN)
    m.caixa((154.0, -200.65), (0.83, 0.55), 1.05, 1.05, 742.0, 742.22, CAN)
    m.caixa((154.0, -200.65), (0.83, 0.55), 0.7, 0.7, 742.22, 742.42, CAN)
    b.objeto(m, "Porta_Sao_Francisco_Dentro", "portas_sao_francisco", "Portas", uv=2.5)
    return len(m.f)


def _chamine(m, c, u, la, lb, z0, z1):
    m.caixa(c, u, la, lb, z0 - 0.6, z1 - 0.75, CAN)
    m.caixa(c, u, la + 0.2, lb + 0.2, z1 - 0.75, z1 - 0.62, CAN)
    u, w = b.un(u), np.array([-b.un(u)[1], b.un(u)[0]])
    m.caixa(c, u, la - 0.12, lb - 0.12, z1 - 0.62, z1 - 0.2, SOM)
    for i in (-1, 0, 1):
        for j in (-1, 1):
            m.caixa(np.array(c) + u * i * (la / 2 - 0.09) + w * j * (lb / 2 - 0.09), u, 0.18, 0.18, z1 - 0.62, z1 - 0.2, CAN)
    m.caixa(c, u, la + 0.24, lb + 0.24, z1 - 0.2, z1, CAN, fundo=True)


def fora():
    m = K.Malha()
    f = b.Face(m, F_.p(0, TF), F_.n)
    z = lambda h: SF + h
    vao = b.arco(0, z(-0.4), RF, OF + 0.4)
    # muro da frente: 747,7 ao meio e a descer para nascente; as frestas da casa da guarda
    q = [(W0, z(-3.6)), (W1, z(-3.6)), (W1, 746.45), (8.4, 747.65), (4.35, 747.65), (4.35, z(6.72)), (W0, z(6.72))]
    fre = [dict(g=shapely.box(s - 0.08, z(h), s + 0.08, z(h + 0.95)), prof=0.6, fundo=SOM, lado=CAN) for s, h in ((6.5, 1.9), (8.3, 1.6))]
    fre += [dict(g=shapely.box(4.75, z(4.3), 4.93, z(4.6)), prof=0.5, fundo=SOM, lado=CAN)]
    pano = Pg(q)
    f.parede(pano.difference(vao), fre, ALV)
    f.extrudir(pano.difference(vao), -2.1, -0.02, ALV, tras=True, frente=False)
    f.extrudir(shapely.LineString([(W0, z(6.72)), (4.35, z(6.72)), (8.4, 747.65), (W1, 746.45)]).buffer(0.12, cap_style="flat", join_style="mitre"), -2.18, 0.06, CAP, tras=True)
    # frontispício: duas pilastras largas e lisas, entablamento e cornija
    for sg in (-1, 1):
        f.bloco(sg * 1.62, sg * 2.95, z(-0.6), z(4.72), 0.0, 0.26, FRO)
        f.bloco(sg * 1.58, sg * 2.99, z(4.72), z(4.82), 0.0, 0.32, FRO)
        f.bloco(sg * 1.62, sg * 2.95, z(4.82), z(5.2), 0.0, 0.26, FRO)
        f.bloco(sg * 1.42 - 0.07, sg * 1.42 + 0.07, z(4.35), z(4.55), 0.0, 0.012, SOM)
    f.bloco(-1.62, 1.62, z(4.72), z(5.2), 0.0, 0.10, FRO)
    f.aduelas(0, z(0), RF, OF, 0.30, 0.08, n=13)
    f.bloco(-3.15, 3.15, z(5.2), z(5.38), -0.1, 0.5, FRO)
    f.bloco(-3.33, 3.33, z(5.38), z(5.62), -0.1, 0.72, FRO)
    # ático: as armas recortadas entre dois pilaretes e dois pedestais com pináculo (T10, F10)
    a = np.linspace(0, math.pi, 13)
    painel = Pg([(-0.86, z(5.62)), (0.86, z(5.62)), (0.86, z(6.55))] + [(0.80 * math.cos(t), z(6.55) + 0.78 * math.sin(t)) for t in a] + [(-0.86, z(6.55))])
    f.extrudir(painel, -0.25, 0.22, FRO, tras=True)
    f.extrudir(shapely.LineString([(0.80 * math.cos(t), z(6.55) + 0.78 * math.sin(t)) for t in a]).buffer(0.09, cap_style="flat"), -0.3, 0.34, FRO, tras=True)
    b.armas(f, 0.0, z(5.68), 1.5, 0.22)
    for sg in (-1, 1):
        f.bloco(sg * 0.88, sg * 1.2, z(5.62), z(6.72), -0.2, 0.34, FRO)
        f.bloco(sg * 0.84, sg * 1.24, z(6.72), z(6.86), -0.24, 0.40, FRO)
        c = f.p(sg * 2.26, 0, 0.12)[:2]
        m.caixa(c, f.u, 0.86, 0.80, z(5.62), z(5.78), FRO)
        m.caixa(c, f.u, 0.70, 0.64, z(5.78), z(6.98), FRO)
        m.caixa(c, f.u, 0.90, 0.84, z(6.98), z(7.1), FRO)
        K.piramide(m, c, f.u, 0.78, z(7.1), z(7.34), FRO, lado1=0.24)
        m.esfera((*c, z(7.46)), 0.17, FRO, k=8)
    b.guarita(m, f.p(0.0, 0, -0.98)[:2], SF + 5.92, F_.n, r=0.70, h=1.95, misula=False, bola=False)
    # passagem e folhas de madeira abertas
    _passeio(m, F_, f, 1.45, 2.35, SF + 0.02, 741.47, TF - 2.0, TR + 0.05)
    b.folhas(f, 1.45, z(0.04), 2.9, -2.15)
    b.tampo(m, F_.poly([(-1.4, TF + 0.4), (1.4, TF + 0.4), (1.4, TF - 2.1), (-1.4, TF - 2.1)]), SF + 0.015, TCH)
    # cobertura de laje de duas naves
    lim = Pg([(W0, TF - 2.05), (W1, TF - 2.05), (W1, TA + 0.5), (WA + 0.5, TA + 0.5), (WA + 0.5, TR + 0.5), (W0, TR + 0.5)])
    for (s0, _), (s1, _) in zip(NAVES, NAVES[1:]):
        g = shapely.box(s0, -40, s1, 5).intersection(lim)
        b.tampo(m, F_.poly(list(g.exterior.coords)[:-1]), lambda x, y: znave(F_.st(x, y)[0]), LAJ)
    for s, t0, t1 in ((W0, TF, TR), (W1, TA, TF)):   # paredes dos lados com o beirado de laje
        fa, L = b.Face.entre(m, F_.p(s, t0), F_.p(s, t1))
        fa.parede(shapely.box(0, 740.4, L, float(znave(s)) - 0.02), (), ALV)
        fa.bloco(0.1 if s == W0 else 1.0, L - (1.0 if s == W0 else 2.1), float(znave(s)) - 0.18, float(znave(s)) + 0.03, -0.3, 0.14, CAN)
    # traseira: empena baixa com o arco, parede da ala e empena da ala com a janela, todas com murete por cima
    fr, L = b.Face.entre(m, F_.p(WA, TR), F_.p(W0, TR))
    g = Pg([(0, 740.4), (L, 740.4), (L, 746.95), (WA, 747.95), (0, 747.05)])
    fr.extrudir(g.difference(b.arco(WA, 741.0, 1.45, 2.85)), -0.95, 0.0, ALV, tras=True)
    fr.aduelas(WA, 741.47, 1.45, 2.35, 0.45, 0.08, n=13)
    fr.extrudir(shapely.LineString([(0, 747.05), (WA, 747.95), (L, 746.95)]).buffer(0.11, cap_style="flat", join_style="mitre"), -1.02, 0.07, CAP, tras=True)
    fl, L = b.Face.entre(m, F_.p(WA, TA), F_.p(WA, TR))
    fl.extrudir(shapely.box(0, 740.4, L, 746.95), -0.9, 0.0, ALV, tras=True)
    fl.bloco(0.0, L, 746.95, 747.12, -0.96, 0.06, CAN)
    fa, L = b.Face.entre(m, F_.p(W1, TA), F_.p(WA, TA))
    c = W1 - 7.95
    g = Pg([(0, 740.4), (L, 740.4), (L, 747.1), (c, 748.0), (0, 746.9)])
    jan = shapely.box(L / 2 - 0.45, 742.9, L / 2 + 0.45, 744.0)
    fa.extrudir(g.difference(jan), -0.95, 0.0, ALV, tras=True)
    fa.moldura(jan, 0.2, 0.0, 0.05)
    fa.grade(jan, -0.1)
    fa.bloco(L / 2 - 0.45, L / 2 + 0.45, 742.9, 744.0, -0.95, -0.9, SOM)
    fa.extrudir(shapely.LineString([(0, 746.9), (c, 748.0), (L, 747.1)]).buffer(0.11, cap_style="flat", join_style="mitre"), -1.02, 0.07, CAP, tras=True)
    _chamine(m, (161.23, -249.03), F_.u, 0.95, 0.9, 746.7, 749.21)
    b.degraus(m, F_.p(W0 - 0.75, -9.2), F_.p(W0 - 0.75, -6.4), 1.3, 5, 744.9, 746.0, 744.0)
    # o pano do revelim encosta ao corpo dos dois lados
    f.bloco(W0 - 4.2, W0, 736.8, 745.28, -2.2, -0.08, ALV)
    f.bloco(W1, W1 + 1.6, 736.8, 745.0, -2.2, -0.08, ALV)
    # ponte curta: muros até ao fosso só no troço que o atravessa; as guardas seguem até ao largo
    e, d = F_.pts(PF_E[:3]), F_.pts(PF_D[:3])
    b.ponte(m, e, d, zpf, 737.0, guarda=0.72, esp=0.45)
    for q in (PF_E[2:], PF_D[2:]):
        p = F_.pts(q)
        zz = np.array([float(zpf(*c_)) for c_ in p])
        b.murete(m, p, 0.45, zz - 0.8, zz + np.linspace(0.72, 0.95, len(p)), GUA, arredondado=True)
    for q in (([(-1.62, 1.0), (-1.62, 7.0)]), ([(1.62, 1.0), (1.55, 5.5)])):   # degrau corrido junto às guardas (T10)
        p = F_.pts(q)
        zz = np.array([float(zpf(*c_)) for c_ in p])
        b.murete(m, p, 0.42, zz - 0.2, zz + 0.2, CAN)
    # muros do largo com os obeliscos e os marcos
    for ini, linha in ((F_.p(*PF_E[-1]), LARGO_O), (F_.p(*PF_D[-1]), LARGO_E)):
        p = K.densificar(np.array([ini] + linha), 4.0)
        zt = np.array([_zlargo(*c_) for c_ in p])
        b.murete(m, p, 0.45, zt - 0.7, zt + 0.98, GUA, arredondado=True)
    for c, h in OBELISCOS + MARCOS:
        z0 = _zlargo(*c)
        agudo = h > 3.4
        m.caixa(c, (0.96, -0.27), 0.95, 0.95, z0 - 0.6, z0 + 1.05, CAN)
        m.caixa(c, (0.96, -0.27), 0.68, 0.68, z0 + 1.05, z0 + 2.0, CAN)
        m.caixa(c, (0.96, -0.27), 0.86, 0.86, z0 + 2.0, z0 + 2.12, CAN)
        if agudo:
            K.piramide(m, c, np.array([0.96, -0.27]), 0.62, z0 + 2.12, z0 + h, CAN, lado1=0.12)
        else:
            K.piramide(m, c, np.array([0.96, -0.27]), 0.6, z0 + 2.12, z0 + h - 0.3, CAN, lado1=0.42)
            m.esfera((*c, z0 + h - 0.22), 0.26, CAN, k=8)
    for q in (((-2.0, 18.6)), ((1.1, 18.8))):   # balizas de granito à entrada da calçada
        c = F_.p(*q)
        m.cilindro(c, 0.2, 740.3, 741.5, CAN, k=12)
        m.esfera((*c, 741.5), 0.2, CAN, k=10)
    b.objeto(m, "Porta_Sao_Francisco_Fora", "portas_sao_francisco", "Portas", uv=2.5)
    return len(m.f)


def _zlargo(x, y):
    """Chão do largo ao pé dos muros (LiDAR: 740,6 junto à ponte e a descer 1 m em 35 m para sul)."""
    return 740.62 - 0.028 * max(-279.0 - y, 0.0)


def passadicos():
    """Passadiços de madeira do fosso (ortofoto e G-015): estrado de tábuas atravessadas sobre longarinas."""
    m = K.Malha()
    for q in PASSADICO:
        q = K.densificar(np.array(q), 0.5)
        z = np.array([float(K.cota_t(*p)) for p in q])
        z = np.convolve(np.pad(z, 6, mode="edge"), np.ones(13) / 13, mode="valid") + 0.32
        for i in range(len(q) - 1):
            t = b.un(q[i + 1] - q[i])
            w = np.array([-t[1], t[0]]) * 1.45
            c = [q[i] - w, q[i + 1] - w - t * 0.05, q[i + 1] + w - t * 0.05, q[i] + w]
            m.prisma(c, z[i] - 0.07, z[i], b.MDC)
        for o in (-1.2, 1.2):
            b.murete(m, K.desvio(q[::4], o), 0.14, z[::4] - 0.7, z[::4] - 0.08, b.MDC)
        b.evitar(shapely.LineString(q).buffer(1.8))
    b.objeto(m, "Passadicos_Fosso", "caminhos", "Portas", uv=2.0)


def construir():
    passadicos()
    n = dentro() + fora()
    for loc, q in ((D, _corpo_d()), (D, PD_E + PD_D[::-1]), (F_, _corpo_f()), (F_, PF_E + PF_D[::-1])):
        b.evitar(loc.poly(q).buffer(1.0))
    for g in (LARGO_O, LARGO_E):
        b.evitar(shapely.LineString(g).buffer(1.2))
    K.MEDIDAS["portas_sao_francisco"] = {"vao_dentro_m": 2 * RD, "frontispicio_m": 9.8, "razao": round(9.8 / (2 * RD), 2), "faces": n}
    print("  São Francisco:", n, "faces")
