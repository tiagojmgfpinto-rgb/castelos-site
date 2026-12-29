"""Portas de Santo António (G07, G09, G10): o corpo da porta de dentro virado à vila, o pelourinho, o corpo da porta de
fora no revelim e as duas pontes maciças. Os frontispícios virados ao fosso são os da 0.8 (construir.py), aprovados.

Medidas da nuvem de pontos na cena; vãos pelas fotografias T09, F19 e F20 (dentro) e F22 a F25 e F58 (revelim)."""
import math

import numpy as np
import shapely

from . import base as b
from .base import K, CAN, ALV, SOM, FER, VID, LAJ, REL, COR, CLC, ADU, CAP, COD, GUA, FRO, TCH, TUN, AZU, AZL, GRD

Pg = shapely.Polygon

# ---------------------------------------------------------------- corpo de dentro: s à direita de quem olha do pátio
A = b.Loc((-151.95, -64.4), (0.71, -0.704))
S0, SA, SB, S1 = -14.2, -3.3, 4.9, 10.85          # parede de poente, os dois lados do pátio, parede da rua
TC, TL, TRR, T0 = 1.1, 8.7, 8.9, -16.0            # panos do fundo, da ala esquerda e da direita; fim da peça para trás
AG = [(S0, 757.45), (-12.0, 757.88), (0.0, 759.8), (5.7, 758.9)]
zag = lambda s: np.interp(s, [a[0] for a in AG], [a[1] for a in AG])
zfaixa = lambda s: 758.35 - (np.asarray(s) - 5.7) * 0.11
ZP = [(-40, 752.4), (1.1, 752.45), (3, 752.6), (10, 753.18), (16, 753.72), (20, 754.1), (26, 754.68)]
zpatio = b.interp_t(A, [p[0] for p in ZP], [p[1] for p in ZP])
RE, OE = 1.5, 2.0                                 # arco para a vila
NG = np.array([-0.988, -0.154])                   # normal da porta de dentro
GP = np.array([-177.2, -44.0])
TUNEL = 3.6                                       # troço direito feito com o frontispício
PATIO_O = [(-13.6, 9.95), (-9.6, 9.95), (-8.4, 25.4)]     # muro de suporte a poente do pátio
JARDIM = [(-136.0, -72.8), (-130.4, -66.7), (-128.6, -69.0), (-127.7, -71.7), (-127.6, -74.5), (-128.3, -77.2), (-130.6, -80.0)]
PEL = (-130.6, -76.0)

# ---------------------------------------------------------------- revelim: s à direita de quem olha da vila, t para a vila
R = b.Loc((-326.6, -19.7), (0.6536, -0.7568))
RS0, RS1, RS2 = -14.2, 13.0, 16.3
TF, TW = 20.45, 18.5
RA = [(RS0, 751.35), (-13.0, 751.85), (0.0, 753.5), (13.0, 751.8), (RS2, 751.4)]
zra = lambda s: np.interp(s, [a[0] for a in RA], [a[1] for a in RA])
ASA = [(-18.3, 751.4), (-12, 753.25), (-1.0, 754.65), (1.0, 754.65), (12, 753.25), (18.3, 750.9)]

# ---------------------------------------------------------------- pontes
PA = b.Loc((-177.2, -44.0), (-0.988, -0.154))
# a passagem ao fosso junto ao revelim, medida na fotografia do lado norte (T12): 3,0 m de vão e 2,6 m de altura
PASSA = dict(loc=PA, t0=41.7, t1=44.7, nasc=746.95, flecha=0.55)
PA_E = [(-2.8, 0.7), (-2.85, 10), (-3.2, 16), (-3.3, 22), (-3.55, 28), (-3.7, 34), (-3.9, 42), (-4.0, 46)]
PA_D = [(2.0, 0.7), (2.0, 10), (1.6, 16), (1.6, 22), (1.5, 28), (1.2, 34), (0.9, 42), (1.1, 46)]
zpa = b.interp_t(PA, [0, 2, 10, 22, 34, 46, 52], [749.4, 749.75, 749.6, 749.3, 749.1, 748.9, 748.7])
PR = b.Loc((-326.6, -19.7), (-0.6536, 0.7568))
PR_E = [(-2.45, 0.5), (-2.5, 10), (-2.6, 18.6), (-2.9, 25)]
PR_D = [(2.15, 0.5), (2.25, 10), (2.4, 18.6), (2.6, 25)]
zpr = b.interp_t(PR, [0, 18, 24], [745.42, 745.32, 745.6])


MURO_S = [(-222.6, -52.0), (-223.25, -54.0), (-224.5, -56.6)]
MURO_R = [PR.p(2.4, 20.0), (-342.75, -7.0)]
MURO_N = [(-223.3, -47.2), (-224.2, -46.6), (-225.1, -45.6)]


def _corpo_a():
    return [(S0, T0), (S1, T0), (S1, TRR), (SB, TRR), (SB, TC), (SA, TC), (SA, TL), (S0, TL)]


def _corpo_r():
    return [(RS0, 0.45), (RS2, 0.45), (RS2, TW), (RS1, TW), (RS1, TF), (RS0, TF)]


def cortar():
    b.CORTES.append(R.poly([(-17.6, -3), (17.6, -3), (17.6, 4), (-17.6, 4)]))
    # a cortina da porta de dentro sobe em empena baixa até 760,85 por cima do frontispício (nuvem, F09)
    ch = ("topo", "pe", "aresta", "fim")
    for e in K.ESC:
        if e["id"] != "e007":
            continue
        ln = shapely.LineString(e["linha"])
        q = np.array(e["linha"], float)
        d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        c = ln.project(shapely.Point(GP))
        dd = np.unique(np.round(np.concatenate([d, [x for x in (c - 21, c - 2.8, c + 2.8, c + 21) if 0 < x < d[-1]]]), 3))
        for k in ch:
            e[k] = np.interp(dd, d, np.array(e[k], float)).tolist()
        e["linha"] = [list(ln.interpolate(x).coords[0]) for x in dd]
        e["topo"] = [max(t, 760.85 - 0.112 * abs(x - c)) if abs(x - c) < 21.5 else t for t, x in zip(e["topo"], dd)]


def preparar():
    # --- vila
    esp = A.poly([(S0, -33), (5.7, -33), (5.7, T0 + 0.6), (S0, T0 + 0.6)])
    esp = esp.intersection(Pg([GP - NG * 3.4 + np.array([-0.154, 0.988]) * 14, GP - NG * 60 + np.array([-0.154, 0.988]) * 14,
                               GP - NG * 60 - np.array([-0.154, 0.988]) * 30, GP - NG * 3.4 - np.array([-0.154, 0.988]) * 30]))
    b.nivelar(esp, lambda X, Y: zag(A.st(X, Y)[0]), 1.0)
    b.nivelar(A.poly([(5.9, -20), (S1, -20), (S1, T0 + 0.6), (5.9, T0 + 0.6)]), lambda X, Y: zfaixa(A.st(X, Y)[0]), 0.8)
    cor = A.poly(_corpo_a())
    b.CHAO.append(("lajeado", esp.union(cor)))
    b.CHAO.append(("relva", A.poly([(5.7, -26), (S1, -22), (S1, T0 + 1), (5.7, T0 + 1)])))
    b.buraco(cor.buffer(-0.05))
    pat = A.poly([(SA, TC - 0.2), (SB, TC - 0.2), (SB, 12.5), (4.4, 26), (-8.25, 26), (-9.6, 10.0), (-9.6, TL), (SA, TL)])
    b.nivelar(pat, zpatio, 0.35)
    lado = A.poly([(S0 - 5, TL), (-9.9, 10.2), (-8.7, 25.4), (-8.3, 30), (-14, 30), (S0 - 5, 12)])
    b.nivelar(lado, 756.25, 0.35, so_subir=True)
    b.nivelar(A.poly([(-13.6, TL), (-8.6, TL), (-8.6, 9.9), (-13.6, 9.9)]), 752.9, 0.1, so_baixar=True)
    b.nivelar(A.poly([(S0 - 2.5, -9), (S0, -9), (S0, TL), (S0 - 2.5, TL)]), lambda X, Y: np.interp(A.st(X, Y)[1], [-9, 0, 8.7], [757.35, 756.95, 756.2]), 1.2)
    # à direita: a rua junto à parede e o canteiro com o pelourinho
    b.nivelar(A.poly([(S1, -8), (S1 + 2, -8), (S1 + 2, TRR + 0.5), (S1, TRR + 0.5)]), lambda X, Y: np.interp(A.st(X, Y)[1], [-12, -3, 0, 5, 9, 12], [757.7, 757.15, 757.0, 756.65, 756.05, 755.8]), 0.8)
    b.nivelar(shapely.Point(PEL).buffer(2.3), 754.97, 1.5)
    b.DENSOS.append(shapely.Point(PEL).buffer(3.0))
    b.nivelar(A.poly([(SB, TRR), (S1 - 0.6, TRR), (S1 - 0.6, 12.8), (SB, 12.8)]), lambda X, Y: 753.75 + (A.st(X, Y)[0] - SB) * 0.08, 0.5)
    b.CHAO.append(("calcada", shapely.union_all([A.poly([(S0 + 0.6, TL + 0.1), (S1 + 2.5, TRR), (S1 + 2.5, 32), (-8.3, 32), (-8.8, 10)]), pat,
                                                 shapely.LineString([A.p(S1 + 7.2, -14), A.p(S1 + 7.0, 4), A.p(S1 + 5.0, 14)]).buffer(2.4, cap_style="flat")])))
    b.CHAO.append(("relva", A.poly([(S1, -14), (S1 + 4.8, -14), (S1 + 4.6, 4), (S1 + 2.4, 13.5), (S1, TRR + 0.5)])))   # talude de relva entre a parede e a rua
    # o caminho que atravessa o revelim é calçada (F22) e o pé da cortina, relva
    cl = K.chao.ler(K.AQUI / "dados" / "chao.json")
    b.CHAO.append(("calcada", cl["asfalto"].intersection(shapely.box(-322, -75, -221, -18))))
    ln = shapely.LineString(next(e["linha"] for e in K.ESC if e["id"].startswith("e007")))
    b.CHAO.append(("relva", ln.buffer(8).intersection(PA.poly([(-60, 0.8), (60, 0.8), (60, 12), (-60, 12)]))))
    b.CHAO.append(("terra", Pg(JARDIM)))
    from . import natural
    natural.TINTAS.append((Pg(JARDIM), "#6b5440", 0.85))          # canteiro cavado (F19)
    natural.TINTAS.append((A.poly([(S1, -14), (S1 + 6, -14), (S1 + 6, 14), (S1, 14)]), "#6b704d", 0.7))
    b.CHAO.append(("saibro", A.poly([(SB + 0.1, TRR), (S1 - 1.0, TRR), (S1 - 1.0, 13.0), (SB + 0.1, 13.0)])))
    b.CHAO.append(("relva", lado))
    b.CHAO.append(("relva", A.poly([(S0 - 8, -10), (S0, -14), (S0, TL + 0.2), (S0 - 8, 12)])))
    b.DENSOS.extend([cor.buffer(2.0), pat.buffer(1.5), Pg(JARDIM).buffer(1.0), lado.boundary.buffer(1.2)])
    # --- revelim
    cr = R.poly(_corpo_r()).union(R.poly([(RS2 - 0.1, 2.0), (16.9, 2.0), (16.9, 12.3), (RS2 - 0.1, 12.3)]))
    b.buraco(cr.buffer(-0.05))
    b.nivelar(R.poly([(-20, -7), (20, -7), (20, -0.55), (-20, -0.55)]), 741.5, 0.6, so_baixar=True)
    b.nivelar(R.poly([(-18.2, 0.9), (RS0, 0.9), (RS0, 14), (-18.2, 14)]), lambda X, Y: 749.75 + (R.st(X, Y)[0] + 17.5) * 0.45, 0.8)
    b.nivelar(R.poly([(16.9, 0.9), (18.4, 0.9), (18.4, 12), (16.9, 12)]), 749.8, 0.8)
    for s0, s1, q in ((-17.5, RS0, [(13, 749.8), (15, 749.1), (17, 748.6), (19, 747.7), (20.5, 746.1), (22, 745.8)]),
                      (RS2, 18.5, [(12, 749.7), (15, 748.9), (17, 748.3), (18.5, 747.0), (20.5, 746.4), (22, 746.2)])):
        b.nivelar(R.poly([(s0, 13), (s1, 13), (s1, 21.5), (s0, 21.5)]), b.interp_t(R, [a[0] for a in q], [a[1] for a in q]), 0.8)
    b.nivelar(R.poly([(RS0 - 0.5, TF), (RS1, TF), (RS1, TW), (RS2 + 0.4, TW), (RS2 + 0.4, 26), (RS0 - 0.5, 26)]),
              lambda X, Y: 745.78 + np.maximum(R.st(X, Y)[0] - 5, 0) * 0.05, 1.0)
    b.DENSOS.append(cr.buffer(2.2))
    b.CHAO.append(("relva", cr.buffer(6).difference(R.poly([(-3.4, TF), (2.6, TF), (2.6, 40), (-3.4, 40)]))))
    b.CHAO.append(("calcada", R.poly([(-3.4, TF - 0.3), (2.6, TF - 0.3), (3.2, 27.5), (-2.4, 27.5)])))
    for fosso, rua in (([(-222.2, -52.3), (-222.85, -54.0), (-223.9, -56.3), (-223.2, -57), (-219, -57), (-216, -51.3)], [(-223.2, -52), (-223.8, -54), (-225, -56.6), (-229, -57), (-229, -50)]),
                       ([(-223.0, -47.0), (-223.9, -46.3), (-224.5, -45.2), (-223.8, -44.2), (-219, -42), (-217, -46.4)], [(-223.6, -47.6), (-224.5, -47), (-225.6, -46), (-228.5, -47.5), (-228, -50), (-223.5, -50)])):
        b.nivelar(Pg(fosso), 744.8, 0.35, so_baixar=True)
        b.nivelar(Pg(rua), 748.85, 0.2, so_subir=True)
    b.degrau_muro(PA.pts([(2.0, 1.6), (2.0, 10), (1.6, 16), (1.6, 22), (1.5, 28), (1.2, 34), (0.9, 42)]).tolist() + MURO_S, None, 748.82, lado=1)
    b.degrau_muro(PA.pts([(-2.8, 1.6), (-2.85, 10), (-3.2, 16), (-3.3, 22), (-3.55, 28), (-3.7, 34), (-3.9, 42)]).tolist() + MURO_N, None, 748.82, lado=-1)
    # contraescarpa do revelim: os muros morrem nas guardas da ponte, que seguem para lá dela
    b.nivelar(Pg([PR.p(-2.7, 10), PR.p(-2.75, 19.6), (-337.3, -4.1), (-334, -1), (-329, -8)]), 741.6, 0.4, so_baixar=True)
    b.nivelar(Pg([PR.p(2.5, 10), PR.p(2.5, 19.4), (-341.4, -8.2), (-345, -11), (-338, -15)]), 741.6, 0.4, so_baixar=True)
    b.degrau_muro([PR.p(-2.45, 1.6), PR.p(-2.5, 10), PR.p(-2.7, 21.2)], None, 745.33, lado=-1)
    b.degrau_muro([PR.p(2.15, 1.6), PR.p(2.25, 10)] + MURO_R, None, 745.33, lado=1)
    b.CHAO.append(("calcada", PR.poly([(-2.6, 18), (2.4, 18), (2.6, 27), (-2.9, 27)])))
    # frente do revelim: o terreno acaba dentro da grossura do muro
    b.degrau(R.poly([(-18.25, 0.1), (18.25, 0.1), (18.25, 1.9), (-18.25, 1.9)]), R.poly([(-20, -6), (20, -6), (20, 0.1), (-20, 0.1)]), 741.5)
    # --- pontes
    for loc, e, d, z, fim in ((PA, PA_E, PA_D, zpa, 46), (PR, PR_E, PR_D, zpr, 24.6)):
        g = loc.poly(e + d[::-1])
        b.buraco(g.union(loc.poly([(-1.9, 1.2), (1.9, 1.2), (1.9, 0.0), (-1.9, 0.0)])).buffer(-0.08).difference(loc.poly([(-9, fim - 0.5), (9, fim - 0.5), (9, 99), (-9, 99)])))
        b.nivelar(loc.poly([(e[-1][0], fim - 0.6), (d[-1][0], fim - 0.6), (d[-1][0], fim + 3.5), (e[-1][0], fim + 3.5)]), lambda X, Y, z=z: z(X, Y) - 0.02, 0.5)
        b.CHAO.append(("calcada", loc.poly([(e[-1][0], fim - 0.6), (d[-1][0], fim - 0.6), (d[-1][0] + 0.4, fim + 5), (e[-1][0] - 0.4, fim + 5)])))
        b.CHAO.append(("relva", g.buffer(5).difference(loc.poly([(-15, fim - 1), (15, fim - 1), (15, 99), (-15, 99)])).difference(loc.poly([(-20, -20), (20, -20), (20, 0.3), (-20, 0.3)]))))
        b.DENSOS.append(g.buffer(1.5))
    b.nivelar(PA.poly([(-7, 1.6), (6, 1.6), (4, 42), (-7, 42)]), 745.6, 0.5, so_baixar=True)
    passa = PA.poly([(-5.6, 41.6), (2.9, 41.6), (2.9, 44.8), (-5.6, 44.8)])
    b.nivelar(passa, 745.0, 0.4)
    b.vazar(PA.poly([(-4.6, PASSA["t0"] - 0.08), (1.9, PASSA["t0"] - 0.08), (1.9, PASSA["t1"] + 0.08), (-4.6, PASSA["t1"] + 0.08)]), 745.0)
    b.CHAO.append(("terra", PA.poly([(-5.0, 41.6), (2.4, 41.6), (2.4, 44.8), (-5.0, 44.8)])))
    b.nivelar(PR.poly([(-6, 1.2), (6, 1.2), (6, 16.4), (-6, 16.4)]), 741.7, 0.5, so_baixar=True)


def _boca(m, o, n, r0, omb0, z, r1, omb1):
    """Coroa que fecha a diferença entre dois troços de passagem de secções diferentes."""
    f = b.Face(m, o, n)
    g = shapely.box(-r0 - 0.3, z - 0.3, r0 + 0.3, z + omb0 + r0 + 0.3)
    f.extrudir(g.difference(b.arco(0, z - 0.3, r1, omb1 + 0.3)), -0.12, 0.0, TUN, tras=True)


def _capa(f, pts, larg, d0, d1):
    f.extrudir(shapely.LineString(pts).buffer(larg, cap_style="flat", join_style="mitre"), d0, d1, CAN, tras=True)


def vila():
    m = K.Malha()
    base = 751.9
    # fundo do pátio com o arco e a janela gradeada
    f, L = b.Face.entre(m, A.p(SA, TC), A.p(SB, TC))
    e = -SA
    jan = shapely.box(e - 0.5, 757.15, e + 0.5, 758.4)
    topo = [(0, 759.82), (e, 760.3), (L, 759.65)]
    vao = b.arco(e, base, RE, OE + 0.55)
    f.parede(Pg([(0, base), (L, base)] + topo[::-1]).difference(vao), [dict(g=jan, prof=0.5, fundo=SOM)], CAN)
    f.moldura(jan, 0.2, 0.0, 0.05)
    f.grade(jan, -0.22, 0.15, 0.04, GRD)
    f.aduelas(e, 752.45, RE, OE, 0.5, 0.05, n=13)
    for a, c in zip(shapely.get_coordinates(vao), shapely.get_coordinates(vao)[1:]):
        m.face([f.p(*a, -0.9), f.p(*c, -0.9), f.p(*c, 0.0), f.p(*a, 0.0)], TUN)
    # panos laterais do pátio e frentes das duas alas
    def pano(p, q, zt, vs=(), base=base, esp=0.9):
        fa, L = b.Face.entre(m, A.p(*p), A.p(*q))
        t = [(s * L, z) for s, z in zt]
        fa.parede(Pg([(0, base), (L, base)] + t[::-1]), [dict(g=g, prof=0.5, fundo=SOM) for g in vs], CAN)
        for g in vs:
            fa.moldura(g, 0.2, 0.0, 0.04)
            fa.grade(g, -0.22, 0.15, 0.04, GRD)
        return fa, L, t
    jv = lambda s, z, w, h: shapely.box(s - w / 2, z, s + w / 2, z + h)
    fa, L, _ = pano((SA, TL), (SA, TC), [(0, 759.82), (1, 759.82)], [jv(TL - 4.0, 753.35, 0.85, 1.3)])
    fb, L, _ = pano((SB, TC), (SB, TRR), [(0, 759.65), (1, 759.6)], [jv(2.6, 753.2, 0.75, 1.55)])
    fe, LE, te = pano((S0, TL), (SA, TL), [(0, 758.5), (1, 759.82)], [jv(-9.7 - S0, 756.1, 1.2, 1.2), jv(-7.6 - S0, 753.35, 1.15, 1.45)])
    fd, LD, td = pano((SB, TRR), (S1, TRR), [(0, 759.6), (1, 758.8)], [jv(2.9, 754.7, 1.1, 1.15)], base=752.6)
    pano((S1, TRR), (S1, T0), [(0, 758.8), (0.03, 758.05), (1, 758.05)], base=755.2)
    pano((S0, T0), (S0, TL), [(0, 757.5), (0.97, 757.55), (1, 758.5)], base=755.2)
    # parapeitos: a espessura vista de cima e a face de dentro
    def parapeito(q, zt, para):
        """q: linha da face; zt cota do topo em cada ponta; para: deslocamento (s, t) da espessura."""
        g = [q[0], q[1], (q[1][0] + para[0], q[1][1] + para[1]), (q[0][0] + para[0], q[0][1] + para[1])]
        z1 = [zt[0], zt[1], zt[1], zt[0]]
        P = [A.p(*c) for c in g]
        m.fixas[len(m.f)] = (0, 0, 1)
        m.face([(*p, z) for p, z in zip(P, z1)], CAN)
        zi = [float(zag(c[0])) - 0.3 for c in g]
        for i in (1, 2, 3):
            j = (i + 1) % 4
            m.face([(*P[i], zi[i]), (*P[j], zi[j]), (*P[j], z1[j]), (*P[i], z1[i])], CAN)
    parapeito([(SA, TC), (0, TC)], (759.82, 760.3), (0, -0.9))
    parapeito([(0, TC), (SB, TC)], (760.3, 759.65), (0, -0.9))
    parapeito([(SA, TL), (SA, TC - 0.9)], (759.82, 759.82), (-0.95, 0))
    parapeito([(SB, TC - 0.9), (SB, TRR)], (759.65, 759.6), (0.8, 0))
    parapeito([(S0, TL), (SA - 0.95, TL)], (758.5, 759.70), (0, -0.8))
    parapeito([(SB + 0.8, TRR), (S1, TRR)], (759.48, 758.8), (0, -0.9))
    # cobertura lajeada e a faixa de relva junto à rua, um pouco mais baixa
    lim = Pg(_corpo_a())
    for (s0, _), (s1, _) in zip(AG, AG[1:]):
        b.tampo(m, A.poly(shapely.get_coordinates(shapely.box(s0, -40, min(s1, 5.7), 20).intersection(lim))[:-1]), lambda x, y: zag(A.st(x, y)[0]), LAJ)
    b.tampo(m, A.poly([(5.7, T0), (S1, T0), (S1, TRR), (5.7, TRR)]), lambda x, y: zfaixa(A.st(x, y)[0]), REL)
    m.face([(*A.p(5.7, T0), 757.9), (*A.p(5.7, TRR), 757.9), (*A.p(5.7, TRR), 758.9), (*A.p(5.7, T0), 758.9)], ALV)
    b.murete(m, [A.p(S1 - 0.25, TRR - 0.9), A.p(S1 - 0.25, T0), A.p(S1 - 0.1, T0 - 5)], 0.5, 756.8, [758.05, 758.05, 758.2], ALV, capa=CAP)
    # saia do lado do terrapleno
    for s0, s1 in ((S0, -12), (-12, 0), (0, 5.7)):
        m.face([(*A.p(s1, T0), zag(s1) - 1.5), (*A.p(s0, T0), zag(s0) - 1.5), (*A.p(s0, T0), zag(s0)), (*A.p(s1, T0), zag(s1))], CAN)
    # passagem: do frontispício, dobra e sai no pátio
    P = [GP - NG * (TUNEL - 0.05), GP - NG * 5.4, A.p(0.4, -25.8), A.p(0, -18), A.p(0, TC - 0.85)]
    d = np.concatenate([[0], np.cumsum([np.linalg.norm(q - p) for p, q in zip(P, P[1:])])])
    z = 749.40 + (752.44 - 749.40) * d / d[-1]
    b.tunel(PASSAGEM[0], [(*p, zz) for p, zz in zip(P, z)], RE, 2.55, bocas=())
    _boca(PASSAGEM[0], GP - NG * (TUNEL - 0.05), NG, 1.65, 2.9, 749.40, RE, 2.55)
    b.tampo(m, A.poly([(-RE, TC - 0.95), (RE, TC - 0.95), (RE, TC + 0.4), (-RE, TC + 0.4)]), 752.47, TCH)
    for tt in np.arange(TC + 0.1, 25.5, 1.4):     # faixa central de lajes (T09)
        c = A.pts([(-0.45, tt), (0.45, tt), (0.45, tt + 1.36), (-0.45, tt + 1.36)])
        b.solido(m, Pg(c), 752.0, lambda x, y: float(zpatio(x, y)) + 0.03, b.LIS)
    # escada entre o muro e a ala esquerda, e o muro de suporte
    b.degraus(m, A.p(-8.5, 9.3), A.p(-13.4, 9.3), 1.15, 14, 753.12, 756.2, 752.4)
    b.murete(m, [A.p(*q) for q in PATIO_O], 0.55, 752.4, [756.75, 756.6, 756.45], ALV, capa=CAP)
    # chaminé grande da casa da guarda
    c = (-155.3, -48.05)
    m.caixa(c, A.u, 1.65, 1.65, 757.5, 760.45, ALV)
    m.caixa(c, A.u, 1.95, 1.95, 760.45, 760.62, CAN)
    K.piramide(m, c, A.u, 1.95, 760.62, 761.1, CAN, lado1=0.5)
    # canteiros: lancil corrido e as pedras em arco para a rua
    g = np.array(JARDIM)
    zc = lambda q: np.array([float(K.cota_t(*p)) for p in q])
    q = K.densificar(np.array([g[-1], g[0], g[1]]), 2.0)
    b.murete(m, q, 0.22, zc(q) - 0.4, zc(q) + 0.12, CAN)
    q = K.densificar(g[1:], 1.8)
    for i in range(0, len(q) - 1, 2):      # F19: pedras soltas, com intervalos
        p = [q[i], q[i] + (q[i + 1] - q[i]) * 0.8]
        b.murete(m, p, 0.42, zc(p) - 0.4, zc(p) + 0.17, CAN)
    q = K.densificar(A.pts([(SB + 0.1, TRR + 0.1), (SB + 0.1, 13.0), (S1 - 1.0, 13.0), (S1 - 0.4, TRR + 0.2)]), 2.0)
    b.murete(m, q, 0.24, zc(q) - 0.4, zc(q) + 0.16, CAN)
    # pelourinho (F19): três degraus à vista, base, fuste oitavado de c. 1/9 da altura, capitel com escudos, bola e cruz
    z0 = 754.95
    f = lambda la, za, zb, mt=FRO: m.caixa(PEL, A.u, la, la, z0 + za, z0 + zb, mt)
    f(3.0, -0.8, 0.22, CAN), f(2.2, 0.22, 0.44, CAN), f(1.4, 0.44, 0.62, CAN)
    f(0.70, 0.62, 1.06), f(0.62, 1.06, 1.14), f(0.52, 1.14, 1.2)
    c = 0.22
    loc = b.Loc(PEL, A.n)
    b.solido(m, loc.poly([(-c, -c + 0.06), (-c + 0.06, -c), (c - 0.06, -c), (c, -c + 0.06), (c, c - 0.06), (c - 0.06, c), (-c + 0.06, c), (-c, c - 0.06)]), z0 + 1.2, z0 + 2.92, FRO)
    f(0.50, 2.92, 3.0), f(0.58, 3.0, 3.42), f(0.66, 3.42, 3.5)
    for n_ in (A.n, -A.n, A.u, -A.u):          # escudos nas quatro faces do capitel
        fe = b.Face(m, np.array(PEL) + n_ * 0.29, n_)
        fe.extrudir(Pg([(-0.17, z0 + 3.38), (-0.17, z0 + 3.12), (0, z0 + 2.94), (0.17, z0 + 3.12), (0.17, z0 + 3.38)]), 0.0, 0.05, FRO)
    m.cilindro(PEL, 0.12, z0 + 3.5, z0 + 3.58, FRO, k=12)
    m.esfera((*PEL, z0 + 3.77), 0.21, FRO, k=14)
    m.cilindro(PEL, 0.09, z0 + 3.95, z0 + 4.02, FRO, k=10)
    fp = b.Face(m, PEL, A.n)
    fp.bloco(-0.07, 0.07, z0 + 4.0, z0 + 4.36, -0.07, 0.07, FRO)
    fp.bloco(-0.18, 0.18, z0 + 4.12, z0 + 4.26, -0.065, 0.065, FRO)
    b.objeto(m, "Porta_Santo_Antonio_Vila", "portas_santo_antonio", "Portas", uv=2.5)
    return len(m.f)


def revelim():
    m = K.Malha()
    # muro da frente sobre o fosso: da esquerda à direita, a subir para o meio (F58)
    f = b.Face(m, R.p(0, 0.45), -R.n)              # s da face = -s do referencial
    q = [(-s, z) for s, z in ASA[::-1]]
    vao = b.arco(0, 745.0, 1.5, 3.0)
    g = Pg([(q[0][0], 745.4), (q[-1][0], 745.4)] + q[::-1]).difference(vao)
    f.extrudir(g, -1.65, 0.0, ALV, tras=True)
    f.extrudir(shapely.LineString(q).buffer(0.1, cap_style="flat", join_style="mitre"), -1.72, 0.06, CAP, tras=True)
    m.face([f.p(-18.3, 740.6, 0.75), f.p(18.3, 740.6, 0.75), f.p(18.3, 745.4, 0.0), f.p(-18.3, 745.4, 0.0)], ALV)
    for sg in (-1, 1):
        t = [f.p(sg * 18.3, 740.6, 0.75), f.p(sg * 18.3, 745.4, 0.0), f.p(sg * 18.3, 740.6, -1.6)], [f.p(sg * 18.3, 745.4, 0.0), f.p(sg * 18.3, 745.4, -1.6), f.p(sg * 18.3, 740.6, -1.6)]
        for x in t:
            m.face(x if sg < 0 else x[::-1], ALV)
    # frente para a vila: empena baixa, arco, janelas gradeadas
    fv, L = b.Face.entre(m, R.p(RS0, TF), R.p(RS1, TF))
    o = -RS0
    zt = [(0, 752.5), (o, 754.4), (L, 752.7)]
    jan = [shapely.box(o + s - w / 2, z, o + s + w / 2, z + h) for s, z, w, h in ((-7.9, 747.45, 1.0, 1.35), (6.1, 749.95, 1.05, 1.5), (6.1, 747.2, 1.05, 1.45))]
    arc = b.arco(o - 0.2, 745.2, 1.3, 2.45 + 0.6)
    pano = Pg([(0, 744.9), (L, 744.9)] + zt[::-1]).difference(arc)
    fv.parede(pano, [dict(g=g, prof=0.45, fundo=SOM) for g in jan], CAN)
    fv.extrudir(pano, -1.05, -0.5, CAN, tras=True, frente=False)
    for a, c in zip(shapely.get_coordinates(arc), shapely.get_coordinates(arc)[1:]):
        m.face([fv.p(*a, -1.05), fv.p(*c, -1.05), fv.p(*c, 0.0), fv.p(*a, 0.0)], TUN)
    for g in jan:
        fv.moldura(g, 0.2, 0.0, 0.05)
        fv.grade(g, -0.22, 0.15, 0.04, GRD)
    fv.aduelas(o - 0.2, 745.8, 1.3, 2.45, 0.42, 0.05, n=13)
    m.face([fv.p(s, z, d) for s, z, d in ((0, 752.5, 0), (o, 754.4, 0), (o, 754.4, -1.05), (0, 752.5, -1.05))], CAN)
    m.face([fv.p(s, z, d) for s, z, d in ((o, 754.4, 0), (L, 752.7, 0), (L, 752.7, -1.05), (o, 754.4, -1.05))], CAN)
    # recanto de nascente, mais recuado, e os lados do corpo
    fr, L2 = b.Face.entre(m, R.p(RS1, TW), R.p(RS2, TW))
    fresta = shapely.box(1.5, 748.0, 1.65, 748.8)
    fr.parede(shapely.box(0, 745.0, L2, 752.65), [dict(g=fresta, prof=0.5, fundo=SOM)], CAN)
    fr.bloco(0, L2, 751.0, 752.65, -0.9, -0.01, CAN)
    for p, q, z0, zz in (((RS1, TF), (RS1, TW), 745.0, (752.7, 752.7)), ((RS2, TW), (RS2, 12.2), 746.0, (751.42, 751.42)),
                         ((RS0, 2.1), (RS0, TF - 1.0), 746.0, (751.38, 751.38)), ((RS0, TF - 1.0), (RS0, TF), 744.9, (752.5, 752.5))):
        fa, La = b.Face.entre(m, R.p(*p), R.p(*q))
        fa.parede(Pg([(0, z0), (La, z0), (La, zz[1]), (0, zz[0])]), (), CAN)
        if zz[0] < 752:
            fa.bloco(0, La, zz[0] - 0.2, zz[0] + 0.03, -0.35, 0.08, CAN)
    m.face([(*R.p(RS1, TW - 0.9), 751.7), (*R.p(RS1, TF - 1.05), 751.7), (*R.p(RS1, TF - 1.05), 752.7), (*R.p(RS1, TW - 0.9), 752.7)], CAN)
    # cobertura lajeada
    lim = Pg([(RS0, 2.1), (12.2, 2.1), (12.2, 12.2), (RS2, 12.2), (RS2, TW - 0.9), (RS1, TW - 0.9), (RS1, TF - 1.05), (RS0, TF - 1.05)])
    for (s0, _), (s1, _) in zip(RA, RA[1:]):
        for g in shapely.get_parts(shapely.box(s0, 0, s1, 30).intersection(lim)):
            if g.geom_type != "Polygon" or g.area < 0.01:
                continue
            b.tampo(m, R.poly(shapely.get_coordinates(g)[:-1]), lambda x, y: zra(R.st(x, y)[0]), LAJ)
    # escadaria larga que sobe do revelim para o lajeado (F22, F25)
    b.degraus(m, R.p(16.9, 7.15), R.p(12.2, 7.15), 10.1, 9, 749.75, 751.9, 747.6)
    m.prisma([R.p(16.35, 12.25), R.p(17.0, 12.25), R.p(17.0, 19.2), R.p(16.35, 19.2)], 745.6, [751.0, 750.7, 748.0, 748.2], ALV)
    m.prisma([R.p(16.35, 19.2), R.p(17.6, 19.2), R.p(17.6, 20.3), R.p(16.35, 20.3)], 745.6, 747.5, ALV)
    for s0, t0, z in ((-16.8, 18.8, 747.3), (-15.5, 18.6, 748.3)):   # muro em degraus a poente da frente (F22)
        m.prisma([R.p(s0, t0), R.p(s0 + 1.35, t0), R.p(s0 + 1.35, t0 + 0.8), R.p(s0, t0 + 0.8)], 745.4, z, ALV)
    # chaminé de granito, lanternim de vidro e aço corten e o cone
    from .sao_francisco import _chamine
    _chamine(m, R.p(6.75, 2.95), R.u, 1.2, 1.2, 752.4, 755.55)
    lanternim(m)
    c, n = R.p(-8.0, 15.5), 10
    zb = float(zra(-8.0)) - 0.05
    m.cilindro(c, 0.42, zb, zb + 2.0, COR, k=n, r1=0.02)
    # guarita de chão com telhado em pirâmide (F23)
    c, la = R.p(7.2, TF + 0.62), 1.25
    fg = b.Face(m, R.p(7.2, TF + 1.25), R.n)
    z0 = 745.88
    fg.parede(shapely.box(-la / 2, z0 - 0.4, la / 2, z0 + 2.15), [dict(g=shapely.box(-0.1, z0 + 1.35, 0.1, z0 + 1.65), prof=0.12, fundo=SOM)], CAN)
    for sg in (-1, 1):
        fl, Lb = b.Face.entre(m, *((R.p(7.2 - la / 2, TF), R.p(7.2 - la / 2, TF + 1.25)) if sg < 0 else (R.p(7.2 + la / 2, TF + 1.25), R.p(7.2 + la / 2, TF))))
        g = shapely.box(0, z0 - 0.4, Lb, z0 + 2.15)
        vs = [dict(g=b.arco(Lb / 2, z0, 0.33, 1.45), prof=0.8, fundo=SOM)] if sg < 0 else [dict(g=shapely.box(Lb / 2 - 0.1, z0 + 1.35, Lb / 2 + 0.1, z0 + 1.65), prof=0.12, fundo=SOM)]
        fl.parede(g, vs, CAN)
    m.caixa(c, R.u, la + 0.16, 1.4, z0 + 2.15, z0 + 2.27, CAN)
    K.piramide(m, c, R.u, la + 0.12, z0 + 2.27, z0 + 3.3, CAN, lado1=0.05)
    b.objeto(m, "Porta_Santo_Antonio_Revelim", "portas_santo_antonio", "Portas", uv=2.5)
    return len(m.f)


def lanternim(m):
    """Lanternim: caixa alongada de vidro com o telhado de aço corten inclinado (F24, F25)."""
    s0, s1, t0, t1 = -1.5, 2.5, 11.1, 12.1
    z0, zm, z1 = 753.25, 754.75, 755.45
    e = 0.35
    base_ = [(s0, t0), (s1, t0), (s1, t1), (s0, t1)]
    meio = [(s0 + e * 0.65, t0 + 0.1), (s1 - e * 0.65, t0 + 0.1), (s1 - e * 0.65, t1 - 0.1), (s0 + e * 0.65, t1 - 0.1)]
    alto = [(s0 + e, t0 + 0.25), (s1 - e, t0 + 0.25), (s1 - e, t1 - 0.25), (s0 + e, t1 - 0.25)]
    P = lambda q, z: [(*R.p(*c), z) for c in q]
    A0, A1, A2 = P(base_, z0), P(meio, zm), P(alto, z1)
    for i in range(4):
        j = (i + 1) % 4
        m.face([A0[i], A0[j], A1[j], A1[i]], VID if i in (0, 2) else COR)
        m.face([A1[i], A1[j], A2[j], A2[i]], COR)
    m.face(A2, COR)
    fv, L = b.Face.entre(m, R.p(s0, t1), R.p(s1, t1))
    for k in range(6):
        s = 0.05 + (L - 0.1) * k / 5
        x = e * 0.65 * (1 - 2 * k / 5)
        m.face([fv.p(s - 0.04, z0, 0.03), fv.p(s + 0.04, z0, 0.03), fv.p(s + 0.04 + x, zm, -0.07), fv.p(s - 0.04 + x, zm, -0.07)], COR)


LETRAS = {"A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"], "L": ["10000"] * 6 + ["11111"], "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
          "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"], "I": ["111", "010", "010", "010", "010", "010", "111"], "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"]}


def frontaria_dentro():
    """Frontispício da porta de dentro, virado ao fosso (F09, à escala do vão de 3,3 m): duas pilastras de fuste
    direito sobre uma faixa recuada, capitéis moldurados, arquitrave, friso com tríglifos e rosetas, cornija com
    ressaltos e o frontão aberto, de cornijas grossas que saem dos lados, com a guarita sentada ao meio."""
    m = K.Malha()
    F0, n, sole = K.PONTOS_PORTA["sa_dentro"]
    f = b.Face(m, F0, n)
    v = K.PORTAS["sa_dentro"]["vao"]
    r, omb = v["r"], v["omb"]
    z = lambda h: sole + h
    dt = -2.3                                   # para trás, até dentro da cortina em talude
    vao = b.arco(0, z(-0.4), r, omb + 0.4, k=24)
    W, ze = 3.55, 7.4
    f.extrudir(shapely.box(-W, z(-0.5), W, z(ze)).difference(vao), dt, 0.12, FRO, tras=True, lado=FRO)
    f.aduelas(0, z(0), r, omb, 0.5, 0.22, n=13, d0=0.12)
    for sg in (-1, 1):
        x = lambda a, c: (sg * a, sg * c)
        f.bloco(*x(2.02, 3.55), z(-0.4), z(0.35), 0.0, 0.40, FRO)      # plinto corrido
        f.bloco(*x(2.38, 3.18), z(0.35), z(0.55), 0.0, 0.46, FRO)
        f.bloco(*x(2.08, 3.50), z(0.35), z(6.72), 0.0, 0.24, FRO)      # faixa recuada
        f.bloco(*x(2.42, 3.14), z(0.55), z(6.72), 0.0, 0.38, FRO)      # fuste, a prumo
        for h0, h1, e, d, mt in ((6.72, 6.80, 0.06, 0.44, CAP), (6.80, 6.98, 0.0, 0.38, FRO), (6.98, 7.10, 0.09, 0.47, FRO), (7.10, 7.24, 0.17, 0.56, CAP), (7.24, 7.40, 0.24, 0.64, CAP)):
            f.bloco(*x(2.42 - e, 3.14 + e), z(h0), z(h1), 0.0, d, mt)
        f.bloco(*x(2.08, 2.42), z(7.1), z(7.4), 0.0, 0.34, FRO), f.bloco(*x(3.14, 3.55), z(7.1), z(7.4), 0.0, 0.34, FRO)
        # juntas em sombra à volta do relevo (F09): a luz do visor não as escurece sozinha
        f.bloco(*x(2.35, 3.21), z(0.55), z(6.72), 0.0, 0.246, b.ARM), f.bloco(*x(2.02, 3.549), z(0.35), z(7.08), 0.0, 0.128, b.ARM)
        f.bloco(*x(2.43, 3.13), z(6.62), z(6.72), 0.3, 0.387, b.ARM), f.bloco(*x(2.21, 3.35), z(8.33), z(8.42), 0.3, 0.407, b.ARM)
        f.bloco(*x(2.21, 3.35), z(7.80), z(7.86), 0.3, 0.38, b.ARM)
        f.extrudir(shapely.Point(sg * 2.78, z(8.14)).buffer(0.21, quad_segs=6), 0.40, 0.407, b.ARM)
        # ressalto do entablamento por cima da pilastra
        f.bloco(*x(2.2, 3.36), z(7.4), z(7.82), 0.0, 0.40, FRO)
        f.bloco(*x(2.2, 3.36), z(7.86), z(8.42), 0.0, 0.40, FRO)
        c = f.p(sg * 2.78, 0, 0)
        f.extrudir(shapely.Point(sg * 2.78, z(8.14)).buffer(0.17, quad_segs=5), 0.40, 0.45, FRO)
        # seteiras com o rasgo das correntes
        f.bloco(*x(1.70, 1.84), z(5.95), z(6.28), 0.1, 0.13, SOM)
        f.bloco(*x(1.62, 2.0), z(5.1), z(5.75), 0.0, 0.135, FRO)
    f.bloco(-W, W, z(7.4), z(7.82), dt, 0.26, FRO)
    f.bloco(-W - 0.04, W + 0.04, z(7.82), z(7.88), dt, 0.34, FRO)
    f.bloco(-W, W, z(7.88), z(8.42), dt, 0.24, FRO)
    f.bloco(-2.2, 2.2, z(7.34), z(7.40), 0.0, 0.127, b.ARM)
    f.bloco(-2.2, 2.2, z(8.33), z(8.42), 0.0, 0.295, b.ARM)
    for c in np.linspace(-1.75, 1.75, 6):       # tríglifos
        for e in (-0.11, 0.0, 0.11):
            f.bloco(c + e - 0.04, c + e + 0.04, z(7.9), z(8.4), 0.24, 0.29, FRO)
        f.bloco(c - 0.17, c + 0.17, z(7.9), z(8.33), 0.2, 0.246, b.ARM)
    for h0, h1, e, d in ((8.42, 8.54, 0.08, 0.50), (8.54, 8.72, 0.22, 0.72), (8.72, 8.88, 0.32, 0.88), (8.88, 8.98, 0.38, 0.95)):
        f.bloco(-W - e, W + e, z(h0), z(h1), dt, d, COD if h0 > 8.7 else FRO)      # o alto da cornija com líquen (F09)
    # frontão: tímpano recuado, cornija de baixo e as duas cornijas inclinadas, abertas ao meio
    zc = 8.98
    f.extrudir(Pg([(-3.7, z(zc)), (3.7, z(zc)), (0.6, z(zc + 1.62)), (-0.6, z(zc + 1.62))]), dt, 0.05, FRO)
    for sg in (-1, 1):
        q = lambda a0, a1, h0, h1, k: Pg([(sg * a0, z(h0 + k)), (sg * a1, z(h1 + k)), (sg * a1, z(h1)), (sg * a0, z(h0))])
        f.extrudir(q(3.75, 0.92, zc + 0.0, zc + 1.42, 0.28), dt, 0.45, FRO)
        f.extrudir(q(4.12, 0.80, zc + 0.10, zc + 1.72, 0.17), dt, 0.86, FRO)
        f.extrudir(q(4.20, 0.76, zc + 0.24, zc + 1.90, 0.17), dt, 1.0, CAP)
    # guarita sobre o pedestal
    f.bloco(-1.0, 1.0, z(zc), z(zc + 0.32), dt, 0.62, COD)
    c = f.p(0.0, 0, -0.32)[:2]
    m.cilindro(c, 0.86, z(zc + 0.32), z(zc + 0.46), b.GTA, k=20, r1=0.80)
    zt = b.guarita(m, c, z(zc + 0.46 + 1.15), n, r=0.72, h=1.95, misula=False, bola=False)
    m.cilindro(c, 0.735, z(zc + 0.46), z(zc + 0.46 + 0.85), b.GTA, k=20, topo=False)
    # armas num painel sob uma cornijinha, logo por cima do arco
    zb = omb + r + 0.62
    f.bloco(-0.56, 0.56, z(zb), z(zb + 1.42), 0.0, 0.17, FRO)
    f.bloco(-0.62, 0.62, z(zb + 1.42), z(zb + 1.56), 0.0, 0.34, FRO)
    a = np.linspace(0, math.pi, 9)
    esc = lambda w, y0, y1: Pg([(-w, z(y1)), (-w, z(y0 + w))] + [(-w * math.cos(t), z(y0 + w - w * math.sin(t))) for t in a[1:-1]] + [(w, z(y0 + w)), (w, z(y1))])
    f.extrudir(shapely.box(-0.50, z(zb + 0.05), 0.50, z(zb + 1.36)), 0.17, 0.176, b.ARF)
    f.extrudir(shapely.Point(0, z(zb + 0.66)).buffer(0.46, quad_segs=6), 0.17, 0.24, FRO)
    f.extrudir(esc(0.37, zb + 0.22, zb + 1.10), 0.17, 0.245, b.ARF)
    f.extrudir(esc(0.33, zb + 0.26, zb + 1.07), 0.17, 0.32, FRO)
    f.extrudir(esc(0.18, zb + 0.42, zb + 0.92), 0.32, 0.36, FRO)
    # janela gradeada logo acima do cordão e a chaminé quadrada da casa da guarda, à direita de quem chega
    jan = shapely.box(7.2, z(omb + 1.5), 7.78, z(omb + 2.5))
    f.moldura(jan, 0.16, -0.05, 0.05), f.extrudir(jan, -0.1, 0.012, SOM), f.grade(jan, 0.08, passo=0.14)
    from .sao_francisco import _chamine
    _chamine(m, f.p(11.9, 0, -2.2)[:2], f.u, 1.25, 1.25, 758.4, 761.75)     # nuvem: (−173,2; −55,4), topo a 761,75
    # passagem até ao corpo de dentro; 3 cm mais larga do que o vão do frontispício, para as duas faces não se confundirem
    b.tunel(PASSAGEM[0], [(*f.p(0, 0, 0.1)[:2], sole + 0.02), (*f.p(0, 0, -TUNEL - 0.3)[:2], sole + 0.03)], r + 0.03, omb, bocas=(0,))
    b.objeto(m, "Porta_Santo_Antonio_Dentro", "portas_santo_antonio", "Portas", uv=2.5)
    return zt - sole


def frontaria_fora():
    """Frontispício da porta de fora, no revelim (F08, F11): retângulo de cantaria com duas faixas largas salientes,
    cornija com ressaltos, as armas em alto-relevo, a lápide de azulejo com o nome e as duas seteiras."""
    m = K.Malha()
    F0, n, sole = K.PONTOS_PORTA["sa_fora"]
    f = b.Face(m, F0, n)
    v = K.PORTAS["sa_fora"]["vao"]
    r, omb = v["r"], v["omb"]
    z = lambda h: sole + h
    W, ze = 4.1, 7.55
    vao = b.arco(0, z(-0.4), r, omb + 0.4, k=24)
    f.extrudir(shapely.box(-W + 0.05, z(-0.5), W - 0.05, z(ze)).difference(vao), -0.6, 0.12, FRO, tras=True)
    for sg in (-1, 1):
        f.bloco(sg * 2.1, sg * W, z(-0.4), z(ze - 0.12), -0.6, 0.34, FRO)
        f.bloco(sg * 2.06, sg * (W + 0.05), z(ze - 0.12), z(ze), -0.6, 0.40, FRO)
        f.bloco(sg * 1.62, sg * 1.79, z(5.95), z(6.42), 0.05, 0.132, SOM)
        for h in (0.75, 1.0, 1.25):
            f.bloco(sg * 1.78, sg * 1.9, z(h), z(h + 0.13), 0.05, 0.132, SOM)
    f.aduelas(0, z(0), r, omb, 0.42, 0.155, n=13, d0=0.10, fecho=0.0)
    for h0, h1, e, d in ((0.0, 0.12, 0.10, 0.30), (0.12, 0.30, 0.20, 0.46), (0.30, 0.44, 0.27, 0.58)):
        f.bloco(-W - e, W + e, z(ze + h0), z(ze + h1), -0.6, d, FRO)
        for sg in (-1, 1):
            f.bloco(sg * (2.1 - e), sg * (W + e), z(ze + h0), z(ze + h1), -0.6, d + 0.16, FRO)
    b.armas(f, 0.0, z(4.95), 1.95, 0.12)
    # lápide de azulejo branco com letras azuis
    f.bloco(-0.52, 0.52, z(4.58), z(4.80), 0.0, 0.15, AZU)
    px = 0.0215
    larg = sum(len(LETRAS[c][0]) + 1.4 for c in "ALMEIDA") - 1.4
    s0 = -larg * px / 2
    for c in "ALMEIDA":
        for j, lin in enumerate(LETRAS[c]):
            for g in shapely.get_parts(shapely.union_all([shapely.box(s0 + i * px, z(4.615) + (6 - j) * px, s0 + (i + 1) * px, z(4.615) + (7 - j) * px) for i, k in enumerate(lin) if k == "1"])):
                f.extrudir(g, 0.15, 0.156, AZL)
        s0 += (len(LETRAS[c][0]) + 1.4) * px
    c = f.p(0.0, 0.0, -0.42)[:2]
    m.cilindro(c, 0.82, z(ze + 0.44), z(ze + 0.62), b.GTA, k=20, r1=0.74)
    zt = b.guarita(m, c, z(ze + 0.62), n, r=0.68, h=1.95, misula=False, bola=False)
    # passagem direita até à frente da vila, em rampa de calçada
    L = v["tunel"]
    b.tunel(m, [(*f.p(0, 0, 0.1)[:2], sole + 0.02), (*f.p(0, 0, -L)[:2], sole + v["sobe"])], r, omb)
    b.objeto(m, "Porta_Santo_Antonio_Fora", "portas_santo_antonio", "Portas", uv=2.5)
    return zt - sole


def pontes():
    m = K.Malha()
    # os muros do revelim fecham contra as guardas da ponte (nuvem)
    for linha, zz, pe, alto in ((MURO_S, [749.68, 749.65, 749.6], (-223.3, -56.4), (-224.4, -56.25)), (MURO_N, [749.68, 749.3, 749.0], (-224.0, -45.2), (-224.85, -45.68))):
        b.murete(m, linha, 0.55, 743.7, zz, GUA, arredondado=True)
        m.face([(*pe, 743.7), (*alto, 743.7), (*alto, 748.8)], ALV)
    b.murete(m, MURO_R, 0.55, 740.4, 746.1, CAN)
    m.face([(-341.5, -8.1, 740.5), (-342.2, -7.3, 740.5), (-342.2, -7.3, 745.9)], ALV)
    b.ponte(m, PA.pts(PA_E), PA.pts(PA_D), zpa, 744.4, guarda=0.78, passagem=PASSA)
    b.ponte(m, PR.pts(PR_E), PR.pts(PR_D), zpr, 740.4, guarda=0.82)
    # o maciço da ponte chega ao talude da escarpa: sem isto ficava uma fenda com terra entre os dois (revisão 2)
    b.solido(m, PA.poly([(-2.99, -0.9), (2.19, -0.9), (2.19, 0.9), (-2.99, 0.9)]), 740.4, 749.33, ALV, topo=LAJ)
    for loc, z in ((PA, 749.43), (PR, 745.41)):   # soleira entre o tabuleiro e o frontispício
        b.solido(m, loc.poly([(-1.95, -0.9), (1.95, -0.9), (1.95, 1.0), (-1.95, 1.0)]), z - 0.35, z, LAJ)
    b.objeto(m, "Pontes_Santo_Antonio", "pontes", "Portas", uv=2.5)
    for nome, loc, e, d in (("ponte_santo_antonio", PA, PA_E, PA_D), ("ponte_santo_antonio_revelim", PR, PR_E, PR_D)):
        b.evitar(loc.poly(e + d[::-1]).buffer(1.2))
        K.MEDIDAS[nome] = {"comprimento": e[-1][1], "largura": round(d[0][0] - e[0][0], 1), "passagens": int(loc is PA)}
    return len(m.f)


PASSAGEM = [None]      # o forro da passagem, que corre todo debaixo do terrapleno: objeto à parte


def construir():
    PASSAGEM[0] = K.Malha()
    n = vila() + revelim() + pontes()
    for pid, fn in (("sa_dentro", frontaria_dentro), ("sa_fora", frontaria_fora)):
        K.MEDIDAS[pid]["altura_frontaria"] = float(fn())
    b.objeto(PASSAGEM[0], "Pavimento_Passagem_Santo_Antonio", "portas_santo_antonio", "Portas", uv=2.5)
    for loc, q in ((A, _corpo_a()), (R, _corpo_r())):
        b.evitar(loc.poly(q).buffer(1.2))
    b.evitar(A.poly([(-14, -33), (6, -33), (6, 0), (-14, 0)]))
    b.evitar(A.poly([(-9, 1), (13, 1), (13, 30), (-9, 30)]))
    b.evitar(Pg(JARDIM).buffer(1.5))
    print("  Santo António:", n, "faces")
