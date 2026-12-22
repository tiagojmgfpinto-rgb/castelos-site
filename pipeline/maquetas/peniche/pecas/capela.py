"""Peniche: bloco da capela de Santa Bárbara (fachada nascente), parlatório e memorial (c44, c48, c07, c52, c72, c76, c79).

A fachada mede-se em s, metros a partir do canto do segundo corpo (tracado.FN_A) para norte; d é para fora (nascente).
"""
import math

import numpy as np
import shapely

from kit.arquitetura import barra

from . import tracado as T
from .base import MEDIDAS, Malha, unit
from .fachadas import Face, FaceCurva, Q_bloco, cobertura, fachada, janela
from .terreno import cota_t

CAP = "cal_capela"
PORTAL = 49.05            # eixo do portal ao longo da fachada
AMA = "amarelo_capela"    # o pano da capela, o corpo baixo do portal e a guarda da escadaria (c45, c47)


def talude(z):
    """Afastamento do pano da capela: o pé sai 1,1 m e o topo recolhe 1 m."""
    return 1.1 - 2.1 * (z - 13.0) / 11.3


def pano_capela(m, md, Q):
    s0, s1, z1 = 16.4, 36.3, 24.3
    vaos = [
        janela(18.4, 17.7, 20.75, 1.9, "nicho", arco=True, prof=0.75, lado=CAP, folha=CAP),
        janela(23.6, 17.9, 19.5, 0.72, "nicho", arco=True, prof=0.7, lado=CAP, folha=CAP),
        janela(19.96, 15.9, 17.1, 0.72, "vidro", prof=0.35, grelha=(1, 0), caixilho="preto"),
        janela(32.8, 15.2, 18.35, 1.5, "escuro", prof=2.4, folha="sombra", lado="cantaria_clara"),
    ]
    # posições medidas em c48, com a câmara resolvida sobre os cantos do MDS
    fachada(m, md, Q, 11.6, z1 - 0.1, vaos, AMA, s0=s0, s1=s1, d=talude)
    Q_bloco(md, Q, s0, s1 - 0.3, z1 - 0.16, z1, -1.35, talude(z1) + 0.05, AMA)
    # rodapé caiado de branco, 0,5 m acima da calçada, até à escadaria (c45)
    zr = 13.55
    Q.placa([(s0, 11.8), (25.4, 11.8), (25.4, zr), (s0, zr)], talude(zr) - 0.3, talude(12.4) + 0.03, CAP)
    m.face([Q.p(s0, 11.6, 0), Q.p(s0, 11.6, talude(11.6)), Q.p(s0, 16.3, 0.45), Q.p(s0, 18.9, 0)], AMA)   # aresta viva do talude
    # nicho grande: soleira, moldura fina em ogiva, base curva por baixo e a janela de arco escura à direita
    c, zb = 18.4, 17.7
    dz = talude(zb)
    Q_bloco(md, Q, c - 1.1, c + 1.1, zb - 0.14, zb, dz - 0.5, dz + 0.1, CAP)
    og = [(c + a, zb + h) for a, h in ((-1.0, -0.14), (-0.7, -0.3), (-0.4, -0.36), (-0.2, -0.52), (0, -0.58), (0.2, -0.52), (0.4, -0.36), (0.7, -0.3), (1.0, -0.14))]
    Q.placa(og, dz - 0.3, dz + 0.06, CAP)
    for sg in (-1, 1):
        for za, zt in ((zb, 18.8), (18.8, 19.8)):    # os lados da moldura acompanham o talude
            x0, x1 = sorted((sg * 0.97, sg * 1.09))
            Q_bloco(md, Q, c + x0, c + x1, za, zt, talude(zt) - 0.2, talude(za) + 0.04, CAP)
    Q.arco_sz(c, 0.97, 1.09, 19.8, talude(20.9) - 0.1, talude(19.8) + 0.04, CAP, k=12)
    Q.placa([(c - 0.3, 20.83), (c + 0.3, 20.83), (c, 21.05)], talude(20.9) - 0.1, talude(20.8) + 0.05, CAP)
    # vidraça em arco de 0,62 por 1,25 m no fundo do nicho, inteira à vista em V09, com caixilho de ferro
    di = min(talude(zb), talude(20.75)) - 0.75
    cv, rv, zv = c + 0.08, 0.33, 18.95
    ar = [(cv - rv * math.cos(math.pi * k / 10), zv + rv * math.sin(math.pi * k / 10)) for k in range(11)]
    Q.placa([(cv - rv, zb + 0.02)] + ar + [(cv + rv, zb + 0.02)], di - 0.02, di + 0.03, "vidro")
    Q.arco_sz(cv, rv - 0.02, rv + 0.05, zv, di, di + 0.09, "preto", k=10)
    for x0, x1 in ((-rv - 0.05, -rv + 0.02), (rv - 0.02, rv + 0.05), (-0.018, 0.018)):
        Q_bloco(md, Q, cv + x0, cv + x1, zb + 0.02, zv + (rv - 0.02 if abs(x0) < 0.1 else 0.0), di, di + (0.055 if abs(x0) < 0.1 else 0.09), "preto")
    for h in (18.05, 18.38, 18.71, 18.98):
        Q_bloco(md, Q, cv - rv, cv + rv, h, h + 0.03, di, di + 0.05, "preto")
    # sineira da capela: nicho com sino, soleira de pedra, pilastras e frontão curvo
    c, zb = 23.6, 17.9
    ds = talude(zb)
    for a, b in ((-0.68, -0.36), (0.36, 0.68)):
        Q.placa([(c + a, zb), (c + b, zb), (c + b, 19.12), (c + a, 19.12)], ds - 0.55, ds + 0.06, CAP)
    Q.arco_sz(c, 0.44, 0.78, 19.14, talude(19.5) - 0.25, talude(19.5) + 0.16, CAP, k=12)
    Q_bloco(md, Q, c - 1.15, c + 1.15, zb - 0.38, zb, ds - 0.6, ds + 0.16, CAP)
    Q_bloco(md, Q, c - 1.22, c + 1.22, zb - 0.68, zb - 0.38, ds - 0.3, ds + 0.07, CAP)
    for sg in (-1, 1):      # as volutas dos lados
        Q.arco_sz(c + sg * 0.88, 0.0001, 0.18, zb + 0.18, ds - 0.4, ds + 0.05, CAP, a0=0, a1=2 * math.pi, k=10)
    o = Q.p(c, 0, ds - 0.42)
    md.cilindro(o, 0.24, 18.45, 18.55, "ferrugem", k=12, r1=0.19)
    md.cilindro(o, 0.19, 18.55, 18.9, "ferrugem", k=12, r1=0.1)
    barra(md, Q.p(c - 0.4, 18.95, ds - 0.42), Q.p(c + 0.4, 18.95, ds - 0.42), 0.04, "ferro")
    # janela pequena com moldura de pedra
    c, z0, zt = 19.96, 15.9, 17.1
    for q in ((c - 0.5, c - 0.36, z0 - 0.17, zt + 0.16), (c + 0.36, c + 0.5, z0 - 0.17, zt + 0.16), (c - 0.36, c + 0.36, zt, zt + 0.16), (c - 0.36, c + 0.36, z0 - 0.17, z0)):
        Q.placa([(q[0], q[2]), (q[1], q[2]), (q[1], q[3]), (q[0], q[3])], talude(zt) - 0.25, talude(z0) + 0.04, "cantaria_clara")
    # porta da capela: moldura direita de cantaria à frente do pano em talude
    for a, b, z0, z1_ in ((31.68, 32.05, 15.2, 18.35), (33.55, 33.92, 15.2, 18.35), (31.6, 34.0, 18.35, 18.78)):
        Q_bloco(md, Q, a, b, z0, z1_, talude(18.4) - 0.5, talude(15.2) + 0.1 if z0 < 16 else talude(18.4) + 0.35, "cantaria_clara")


def bloco_alto(m, md, Q):
    """Topo nascente do bloco alto, com a fila de janelas gradeadas por cima do corpo baixo."""
    alto = [janela(s, 24.85, 26.1, 1.0) for s in (38.7, 43.0, 47.2, 51.9)]
    alto += [janela(s, 20.45, 21.7, 1.0) for s in (38.8, 43.05)]
    alto += [janela(47.3, 19.65, 21.9, 1.0, "vidro"), janela(49.8, 19.65, 21.95, 0.8, "escuro", prof=1.2), janela(52.0, 19.65, 21.95, 1.0, "vidro")]
    fachada(m, md, Q, 13.2, 28.12, alto, CAP, s0=35.6, s1=54.43)
    Q_bloco(md, Q, 49.3, 49.36, 19.65, 21.95, -0.02, 0.85, "porta_cinza")     # portada aberta
    # a norte fica o muro branco do terrapleno (tracado.MUROS_DENTRO, Muro_socalco), com a porta cega
    N = Face(md, (28.35, 39.5), (31.4, 47.3))
    Q_bloco(md, N, 1.45, 2.5, 19.65, 22.0, -0.1, 0.05, CAP)
    # corpo baixo da frente (terraço a 19,6, com o parapeito a 20,3): porta pequena e o portal de pedra
    s0, s1, dd = 36.35, 58.0, 1.5
    F = Face(md, Q.p(s0, 0, dd)[:2], Q.p(s1, 0, dd)[:2])
    zp = 14.15
    vaos = [janela(39.8 - s0, 15.0, 16.85, 0.9, "vidro", prof=0.5, caixilho="preto"),
            janela(PORTAL - s0, zp, 17.95, 2.2, "escuro", arco=True, prof=1.35, lado="cantaria_clara")]
    # em dois troços: a fiada abaixo da soleira só fica à vista a meio, onde o terreno desce a 13,7
    fachada(m, md, F, 11.8, 20.2, vaos[:1], AMA, s0=0.0, s1=6.0)
    fachada(m, md, F, 11.8, 20.2, vaos[1:], AMA, s0=6.0, s1=s1 - s0)
    for a, b in ((Q.p(s0, 0, -1.2), Q.p(s0, 0, dd)), (Q.p(s1, 0, dd), Q.p(s1, 0, -0.1))):
        fachada(m, md, Face(md, a[:2], b[:2]), 11.8, 20.2, (), AMA)
    m.face([Q.p(s0, 19.5, dd), Q.p(s1, 19.5, dd), Q.p(s1, 19.5, -0.3), Q.p(s0, 19.5, -1.2)], "terraco")
    Q_bloco(md, Q, s0 - 0.02, s1 + 0.02, 20.1, 20.3, dd - 0.3, dd + 0.02, AMA)
    Q_bloco(md, Q, s0, s1, 19.3, 20.2, dd - 0.28, dd - 0.02, AMA)      # costas do parapeito
    # rodapé branco ao pé do corpo baixo, da escada pequena ao portal e daí ao canto
    for a, b in ((37.42, 39.58), (41.02, PORTAL - 2.32), (PORTAL + 2.32, s1)):
        zc = max(float(cota_t(*Q.p(q, 0, dd + 0.6)[:2])) for q in np.linspace(a, b, 7))
        Q_bloco(md, Q, a, b, 11.9, zc + 0.5, dd - 0.1, dd + 0.03, CAP)
    # degraus da porta pequena
    for k in range(4):
        Q_bloco(md, Q, 39.6, 41.0, 13.2, 15.0 - 0.27 * k, dd - 0.1, dd + 0.6 + 0.3 * k, "degraus")
    # portal: pilastras almofadadas, arco de aduelas, entablamento e o painel gasto por cima
    P, c = "cantaria_clara", PORTAL - s0
    for sg in (-1, 1):
        a, b = sorted((sg * 1.42, sg * 2.25))
        for k in range(10):
            z = zp + 0.42 * k
            F.bloco(c + a + (0.05 if k % 2 else 0), c + b - (0.05 if k % 2 else 0), z + 0.012, z + 0.408, -0.05, 0.2, P)
        F.bloco(c + a - 0.06, c + b + 0.06, zp + 4.2, zp + 4.4, -0.05, 0.26, P)
        F.bloco(c + a - 0.1, c + b + 0.1, zp + 4.4, zp + 4.62, -0.05, 0.34, P)
        a, b = sorted((sg * 1.1, sg * 1.42))
        F.bloco(c + a, c + b, zp, 16.85, -0.05, 0.1, P)
    F.arco_sz(c, 1.1, 1.42, 16.85, -0.05, 0.12, P, k=11, aduelas=True)
    # porta de madeira de duas folhas: a da esquerda fechada, a da direita entreaberta para dentro (c48)
    r = 1.08
    meio_arco = [(-r * math.cos(math.pi / 2 * k / 8), 16.85 + r * math.sin(math.pi / 2 * k / 8)) for k in range(9)]
    F.placa([(c + s, z) for s, z in [(-r, zp + 0.02)] + meio_arco + [(-0.02, zp + 0.02)]], -0.62, -0.55, "madeira")
    for z in (zp + 0.35, zp + 1.35, zp + 2.35):       # almofadas
        F.bloco(c - 0.92, c - 0.18, z, z + 0.75, -0.55, -0.52, "madeira")
    F.bloco(c - 0.13, c - 0.02, zp + 0.05, 17.8, -0.55, -0.5, "madeira")
    ang = math.radians(38)
    g_, t_, n_ = np.array(F.p(c + r, 0, -0.58)), np.array([*F.t, 0.0]), np.array([*F.n, 0.0])
    G = Face(md, (g_ - (t_ * math.cos(ang) + n_ * math.sin(ang)) * r)[:2], g_[:2])
    if G.n @ F.n < 0:
        G = Face(md, G.p(G.comp, 0, 0)[:2], G.p(0, 0, 0)[:2])
    G.placa([(0.0, zp + 0.02)] + [(r * math.sin(f), 16.85 + r * math.cos(f)) for f in np.linspace(0.0, math.pi / 2, 9)] + [(r, zp + 0.02)], -0.035, 0.035, "madeira")
    for z in (zp + 0.35, zp + 1.35, zp + 2.35):
        G.bloco(0.18, 0.92, z, z + 0.75, 0.035, 0.06, "madeira")
    F.bloco(c - 0.17, c + 0.17, 17.93, 18.55, -0.05, 0.22, P)                 # fecho saliente
    F.bloco(c - 2.25, c + 2.25, 18.75, 19.02, -0.05, 0.16, P)
    F.bloco(c - 2.25, c + 2.25, 19.02, 19.4, -0.05, 0.22, P)
    F.bloco(c - 2.32, c + 2.32, 19.4, 19.55, -0.05, 0.3, P)


def escadaria(m, md, Q):
    """Escadaria de 12 degraus paralela ao pano, patamar com cruz e a guarda branca de topo inclinado."""
    n, sa, sb, za, zb = 12, 26.0, 30.5, 12.75, 15.2
    d0, d1 = 0.2, 5.0
    for k in range(n):
        s = sa + (sb - sa) * k / n
        Q_bloco(md, Q, s, 37.4 if k == n - 1 else sb + 0.2, 12.0, za + (zb - za) * (k + 1) / n, d0, d1 - 0.0 if k < n - 1 else d1, "degraus")
    ext = [(25.3, 12.0), (25.3, 13.35), (30.9, 16.15), (32.6, 16.15), (35.6, 14.1), (35.6, 12.0)]
    Q.placa(ext, d1 - 0.02, d1 + 0.4, AMA)
    topo = [(25.3, 13.35), (30.9, 16.15), (32.6, 16.15), (35.6, 14.1)]
    Q.placa(topo + [(s, z + 0.14) for s, z in topo[::-1]], d1 - 0.06, d1 + 0.46, CAP)      # topo caiado de branco
    Q_bloco(md, Q, 35.6, 37.4, 12.0, 15.2, d1 - 0.02, d1 + 0.3, CAP)
    # cruz de pedra ao fundo do patamar
    c = Q.p(35.9, 0, 4.2)[:2]
    md.caixa(c, Q.t, 0.7, 0.7, 15.2, 15.6, "cantaria_clara")
    md.caixa(c, Q.t, 0.34, 0.34, 15.6, 18.6, "cantaria_clara")
    md.caixa(c, Q.t, 0.95, 0.3, 17.75, 18.08, "cantaria_clara")
    # patim com lajes entre a escada e a rampa da praça: muro baixo que acompanha a rampa até ao parlatório
    a, b = np.array(T.MURO_RAMPA[0][:2]), np.array(T.MURO_RAMPA[1][:2])
    L = np.linalg.norm(b - a)
    R = Face(md, a, b)
    # topo do muro medido em c48: sobe com a rampa e corre de nível no último terço
    crista = [(0.0, 12.62), (6.0, 13.15), (12.0, 13.85), (14.5, 14.0), (L, 14.05)]
    qs = np.linspace(0, L, 20)
    crista = [(float(q), float(np.interp(q, *zip(*crista)))) for q in qs]
    chao = [(q, min(float(cota_t(*R.p(q, 0, -1.7)[:2])) + 0.02, zc - 0.05)) for q, zc in crista]
    for (a0, z0), (a1, z1_), (_, g0), (_, g1) in zip(crista[:-1], crista[1:], chao[:-1], chao[1:]):
        R.placa([(a0, 11.2), (a1, 11.2), (a1, z1_), (a0, z0)], -0.32, 0.0, CAP)
        R.placa([(a0, z0), (a1, z1_), (a1, z1_ + 0.12), (a0, z0 + 0.12)], -0.36, 0.04, "cantaria_clara")
        # remate de lajes por trás do muro, onde o terreno da rampa sobe
        R.placa([(a0, 11.2), (a1, 11.2), (a1, g1), (a0, g0)], -1.6, -0.3, "lajes_adarve")


def parlatorio(m, md):
    """Parlatório: corpo baixo branco com o canto poente curvo, janelas em fita com moldura de pedra e porta azul-cinza."""
    P = T.PARLATORIO
    F = FaceCurva(md, P[:13])                                   # do norte, pela ponta redonda e pela frente, até ao canto nordeste
    ini = F.ac[8]
    zt, zv0, zv1 = 15.85, 12.95, 14.6
    G = "cantaria_clara"
    # vãos da frente, contados em c49: duas janelas, a porta e a fita de sete
    g1, g2, porta = (-1.55, 1.8, 2), (4.2, 13.5, 7), (2.1, 3.95)
    vaos, pilares = [], []
    for a, b, n in (g1, g2):
        passo = (b - a) / n
        vaos += [janela(ini + a + passo * (k + 0.5), zv0, zv1, passo - 0.4, "vidro", prof=0.35, lado=G) for k in range(n)]
        pilares += [ini + a + passo * k for k in range(n + 1)]
    vaos.append(janela(ini + sum(porta) / 2, 11.85, 14.35, 1.35, "porta", folha="portao_azul", prof=0.45, lado=G))
    e0 = F.ac[11]      # frente nascente: a fita de seis janelas (c51)
    vaos += [janela(e0 + 1.0 + 1.75 * k, 13.2, 14.6, 1.4, "vidro", prof=0.3) for k in range(6)]
    F.quebras = [q for q in F.quebras if all(abs(q - v["s"]) > v["w"] / 2 for v in vaos)]
    fachada(m, md, F, 10.4, zt, vaos, "cal")
    for a, b, _ in (g1, g2):
        Q_bloco(md, F, ini + a, ini + b, zv1, zv1 + 0.17, -0.1, 0.08, G)
        Q_bloco(md, F, ini + a, ini + b, zv0 - 0.17, zv0, -0.1, 0.08, G)
    for s in pilares:
        Q_bloco(md, F, s - (0.0 if s in (pilares[0], pilares[3]) else 0.2), s + (0.0 if s in (pilares[2], pilares[-1]) else 0.2), zv0, zv1, -0.1, 0.075, G)
    for a, b, za, zb in ((porta[0], porta[0] + 0.25, 11.6, 14.35), (porta[1] - 0.25, porta[1], 11.6, 14.35), (*porta, 14.35, 14.55)):
        Q_bloco(md, F, ini + a, ini + b, za, zb, -0.1, 0.1, G)
    Q_bloco(md, F, e0 + 0.1, e0 + 11.0, 14.6, 14.82, -0.1, 0.08, G)
    Q_bloco(md, F, e0 + 0.1, e0 + 11.0, 13.0, 13.2, -0.1, 0.08, G)
    for k in range(7):   # cunhal do canto sudeste
        z = 11.2 + 0.68 * k
        Q_bloco(md, F, F.ac[9] - (0.55 if k % 2 else 0.3), F.ac[9] - 0.02, z, z + 0.62, -0.1, 0.05, G)
    for a, b in zip(P[12:], P[13:] + P[:1]):
        fachada(m, md, Face(md, a, b), 10.8, zt, (), "cal")
    cobertura(m, P, 16.2, sal=0.12, esp=0.36, rim=0.42, fundo=0.34, borda="cantaria_clara")
    MEDIDAS["parlatorio"] = {"cobertura": 15.85, "platibanda": 16.2, "frente_m": 15.7}


def memorial(md):
    """Memorial: gaiola de varões de ferro oxidado sobre plinto e as gaivotas espalmadas no alto das hastes."""
    c, u = np.array([36.2, 13.8]), np.array([math.cos(0.44), math.sin(0.44)])     # planta pelo MDS e pelos três cantos de c48
    v = np.array([-u[1], u[0]])
    zc = float(cota_t(*c))
    M = 1.53                              # meio lado da gaiola

    def anel(w, z):
        return [(*(c + u * w * x + v * w * y), z) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    md.coluna([anel(M + 0.6, zc - 0.5), anel(M + 0.6, zc - 0.03), anel(M + 0.1, zc + 0.14)], "lajes_adarve")
    zb, h, r = zc + 0.14, 2.9, 0.025
    lados = np.linspace(-M, M, 8)

    def q(a, b, z):
        p = c + u * a + v * b
        return (p[0], p[1], z)
    for a in lados:
        for b in lados:
            if max(abs(a), abs(b)) > M - 0.05:
                barra(md, q(a, b, zb - 0.05), q(a, b, zb + h), r, "ferrugem")
    for z in np.linspace(zb + 0.1, zb + h, 8):      # malha horizontal aos pares
        for dz in (0.0, -0.09):
            for b in (-M, M):
                barra(md, q(-M - 0.05, b, z + dz), q(M + 0.05, b, z + dz), r * 0.8, "ferrugem")
                barra(md, q(b, -M - 0.05, z + dz), q(b, M + 0.05, z + dz), r * 0.8, "ferrugem")
    for b in lados[1:-1]:
        barra(md, q(-M, b, zb + h), q(M, b, zb + h), r * 0.8, "ferrugem")
        barra(md, q(b, -M, zb + h), q(b, M, zb + h), r * 0.8, "ferrugem")
    # as hastes saem do chão, por dentro da gaiola, e sobem até c. 2,6 vezes a altura dela; no alto, as gaivotas de chapa dobrada
    g = np.random.default_rng(8)
    n = 0
    for i in range(5):
        for j in range(5):
            a, b = -1.0 + 0.5 * i + g.uniform(-0.1, 0.1), -1.0 + 0.5 * j + g.uniform(-0.1, 0.1)
            z = zb + g.uniform(7.4, 8.35)      # c. 10 % acima da medida da fase da forma (ponto de controlo, V09)
            a1, b1 = a + g.uniform(-0.2, 0.2), b + g.uniform(-0.2, 0.2)
            barra(md, q(a, b, zb - 0.05), q(a1, b1, z), 0.018, "ferrugem")
            ang = g.uniform(-0.5, 0.5) + (math.pi if g.random() < 0.3 else 0)
            w = (u * math.cos(ang) + v * math.sin(ang)) * 0.42
            f = np.array([-w[1], w[0]]) * 0.32
            p = np.array(q(a1, b1, z))
            for sg in (-1, 1):     # cada asa sobe e depois cai um pouco na ponta
                raiz = [(p[0] - f[0], p[1] - f[1], z), (p[0] + f[0], p[1] + f[1], z)]
                cot = [(p[0] + sg * w[0] * 0.55 + k * f[0] * 0.8, p[1] + sg * w[1] * 0.55 + k * f[1] * 0.8, z + 0.2) for k in (1, -1)]
                pta = (p[0] + sg * w[0] * 1.15 - f[0] * 0.5, p[1] + sg * w[1] * 1.15 - f[1] * 0.5, z + 0.16)
                for fa in (raiz + cot, [cot[1], cot[0], pta]):
                    fb = [(x, y, zz - 0.025) for x, y, zz in fa]
                    md.face(fa, "ferrugem")
                    md.face(fb[::-1], "ferrugem")
                    for k in range(len(fa)):
                        k1 = (k + 1) % len(fa)
                        md.face([fb[k], fb[k1], fa[k1], fa[k]], "ferrugem")
            n += 1
    MEDIDAS["memorial"] = {"gaiola": h, "gaivotas": n}


def construir():
    m, md = Malha(), Malha()
    Q = Face(md, T.FN_A, T.FN_B)
    pano_capela(m, md, Q)
    bloco_alto(m, md, Q)
    escadaria(m, md, Q)
    m.objeto("Capela_panos", "prisao", "Edificios", uv=4.0, recalc=False)
    md.objeto("Capela_pecas", "prisao", "Edificios", uv=3.0)
    m, md = Malha(), Malha()
    parlatorio(m, md)
    m.objeto("Parlatorio_panos", "prisao", "Edificios", uv=4.0, recalc=False)
    md.objeto("Parlatorio_pecas", "prisao", "Edificios", uv=3.0)
    md = Malha()
    memorial(md)
    md.objeto("Memorial", "prisao", "Edificios", uv=3.0)
    MEDIDAS["capela"] = {"pano": 24.3, "degraus": 12, "portal_arco": 2.1}
