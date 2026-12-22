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


def talude(z):
    """Afastamento do pano da capela: o pé sai 1,1 m e o topo recolhe 1 m."""
    return 1.1 - 2.1 * (z - 13.0) / 11.3


def pano_capela(m, md, Q):
    s0, s1, z1 = 12.3, 36.3, 24.3
    vaos = [
        janela(15.5, 18.1, 21.25, 2.3, "nicho", arco=True, prof=0.75),
        janela(21.65, 18.35, 20.2, 0.86, "nicho", arco=True, prof=0.7),
        janela(17.35, 16.2, 17.65, 0.95, "vidro", prof=0.35, grelha=(1, 0), caixilho="preto"),
        janela(32.8, 15.2, 18.35, 1.5, "escuro", prof=2.4, folha="sombra", lado="cantaria_clara"),
    ]
    fachada(m, md, Q, 11.6, z1 - 0.1, vaos, CAP, s0=s0, s1=s1, d=talude)
    Q_bloco(md, Q, s0, s1 - 0.3, z1 - 0.16, z1, -1.35, talude(z1) + 0.05, CAP)
    m.face([Q.p(s0, 11.6, 0), Q.p(s0, 11.6, talude(11.6)), Q.p(s0, 16.3, 0.45), Q.p(s0, 18.9, 0)], CAP)   # aresta viva do talude
    # nicho grande: soleira em conversadeira, moldura curva por baixo e a janela de arco escura à direita
    dz = talude(18.1)
    Q_bloco(md, Q, 14.15, 16.85, 17.95, 18.1, dz - 0.5, dz + 0.12, CAP)
    og = [(14.3, 17.95), (14.55, 17.8), (15.0, 17.72), (15.25, 17.55), (15.5, 17.48), (15.75, 17.55), (16.0, 17.72), (16.45, 17.8), (16.7, 17.95)]
    Q.placa(og, dz - 0.3, dz + 0.07, CAP)
    di = min(talude(18.1), talude(21.25)) - 0.75
    ar = [(15.95 - 0.33 * math.cos(math.pi * k / 10), 19.75 + 0.33 * math.sin(math.pi * k / 10)) for k in range(11)]
    Q.placa([(15.62, 18.35)] + ar + [(16.28, 18.35)], di, di + 0.03, "sombra")
    Q.arco_sz(15.95, 0.33, 0.42, 19.75, di, di + 0.07, "cantaria_clara", k=8)
    # sineira da capela: nicho com sino, soleira de pedra, pilastras e frontão curvo
    ds = talude(18.35)
    for a, b in ((20.72, 21.06), (22.24, 22.58)):
        Q.placa([(a, 18.35), (b, 18.35), (b, 19.95), (a, 19.95)], ds - 0.55, ds + 0.06, CAP)
    Q_bloco(md, Q, 20.62, 22.68, 19.82, 19.95, talude(19.9) - 0.2, talude(19.9) + 0.16, CAP)
    Q.arco_sz(21.65, 0.52, 0.86, 19.95, talude(20.2) - 0.25, talude(20.2) + 0.12, CAP, k=12)
    Q_bloco(md, Q, 20.55, 22.75, 18.15, 18.35, ds - 0.6, ds + 0.2, CAP)
    Q_bloco(md, Q, 20.8, 22.5, 17.8, 18.15, ds - 0.3, ds + 0.08, CAP)
    c = Q.p(21.65, 0, ds - 0.42)
    md.cilindro(c, 0.27, 19.02, 19.12, "ferrugem", k=12, r1=0.22)
    md.cilindro(c, 0.22, 19.12, 19.5, "ferrugem", k=12, r1=0.12)
    barra(md, Q.p(21.2, 19.56, ds - 0.42), Q.p(22.1, 19.56, ds - 0.42), 0.04, "ferro")
    # janela pequena com moldura de pedra
    dj = talude(16.2)
    for q in ((16.68, 16.88, 16.05, 17.82), (17.82, 18.02, 16.05, 17.82), (16.88, 17.82, 17.65, 17.82), (16.88, 17.82, 16.05, 16.2)):
        zm = (q[2] + q[3]) / 2
        Q.placa([(q[0], q[2]), (q[1], q[2]), (q[1], q[3]), (q[0], q[3])], talude(17.8) - 0.25, dj + 0.04, "cantaria_clara")
    # porta da capela: moldura direita de cantaria à frente do pano em talude
    for a, b, z0, z1_ in ((31.68, 32.05, 15.2, 18.35), (33.55, 33.92, 15.2, 18.35), (31.6, 34.0, 18.35, 18.78)):
        Q_bloco(md, Q, a, b, z0, z1_, talude(18.4) - 0.5, talude(15.2) + 0.1 if z0 < 16 else talude(18.4) + 0.35, "cantaria_clara")


def bloco_alto(m, md, Q):
    """Topo nascente do bloco alto, com a fila de janelas gradeadas por cima do corpo baixo."""
    alto = [janela(s, 24.75, 26.0, 1.05) for s in (39.2, 43.6, 47.7, 52.2)]
    alto += [janela(s, 19.95, 21.15, 1.05) for s in (39.2, 43.6)]
    alto += [janela(47.8, 19.62, 21.45, 1.0, "vidro"), janela(50.1, 19.62, 21.45, 1.0, "escuro", prof=1.2), janela(52.2, 19.62, 21.45, 1.0, "vidro")]
    fachada(m, md, Q, 13.2, 28.12, alto, CAP, s0=35.6, s1=54.43)
    Q_bloco(md, Q, 51.0, 51.06, 19.62, 21.45, -0.02, 0.85, "porta_cinza")     # portada aberta
    # a norte fica o muro branco do terrapleno (tracado.MUROS_DENTRO, Muro_socalco), com a porta cega
    N = Face(md, (28.35, 39.5), (31.4, 47.3))
    Q_bloco(md, N, 2.2, 3.15, 19.65, 21.6, -0.1, 0.05, CAP)
    # corpo baixo da frente (19,6): porta pequena e o portal de pedra
    s0, s1, dd = 36.35, 58.0, 1.5
    F = Face(md, Q.p(s0, 0, dd)[:2], Q.p(s1, 0, dd)[:2])
    zp = 14.15
    vaos = [janela(40.3 - s0, 15.0, 17.2, 0.95, "vidro", prof=0.5, caixilho="preto"),
            janela(50.3 - s0, zp, 17.15, 2.1, "escuro", arco=True, prof=1.35, lado="cantaria_clara")]
    # em dois troços: a fiada abaixo da soleira só fica à vista a meio, onde o terreno desce a 13,7
    fachada(m, md, F, 11.8, 19.5, vaos[:1], CAP, s0=0.0, s1=6.0)
    fachada(m, md, F, 11.8, 19.5, vaos[1:], CAP, s0=6.0, s1=s1 - s0)
    for a, b in ((Q.p(s0, 0, -1.2), Q.p(s0, 0, dd)), (Q.p(s1, 0, dd), Q.p(s1, 0, -0.1))):
        fachada(m, md, Face(md, a[:2], b[:2]), 11.8, 19.5, (), CAP)
    m.face([Q.p(s0, 19.5, dd), Q.p(s1, 19.5, dd), Q.p(s1, 19.5, -0.3), Q.p(s0, 19.5, -1.2)], "terraco")
    Q_bloco(md, Q, s0 - 0.02, s1 + 0.02, 19.4, 19.62, dd - 0.22, dd + 0.02, CAP)
    # degraus da porta pequena
    for k in range(4):
        Q_bloco(md, Q, 39.6, 41.0, 13.2, 15.0 - 0.27 * k, dd - 0.1, dd + 0.6 + 0.3 * k, "degraus")
    # portal: pilastras almofadadas, arco de aduelas, entablamento e o painel gasto por cima
    P, c = "cantaria_clara", 50.3 - s0
    for sg in (-1, 1):
        a, b = sorted((sg * 1.35, sg * 2.25))
        for k in range(8):
            z = zp + 0.42 * k
            F.bloco(c + a + (0.05 if k % 2 else 0), c + b - (0.05 if k % 2 else 0), z + 0.012, z + 0.408, -0.05, 0.2, P)
        F.bloco(c + a - 0.06, c + b + 0.06, zp + 3.36, zp + 3.56, -0.05, 0.3, P)
        a, b = sorted((sg * 1.05, sg * 1.35))
        F.bloco(c + a, c + b, zp, 16.1, -0.05, 0.1, P)
    F.arco_sz(c, 1.05, 1.36, 16.1, -0.05, 0.12, P, k=11, aduelas=True)
    F.bloco(c - 2.3, c + 2.3, 17.71, 17.95, -0.05, 0.32, P)
    F.bloco(c - 2.2, c + 2.2, 17.95, 18.5, -0.05, 0.16, P)
    F.bloco(c - 2.4, c + 2.4, 18.5, 18.72, -0.05, 0.38, P)
    F.bloco(c - 2.25, c + 2.25, 18.72, 18.92, -0.05, 0.22, P)
    for k in range(5):
        F.bloco(c - 1.9 + 0.85 * k, c - 1.5 + 0.85 * k, 18.0, 18.45, 0.16, 0.24, P)


def escadaria(m, md, Q):
    """Escadaria de 12 degraus paralela ao pano, patamar com cruz e a guarda branca de topo inclinado."""
    n, sa, sb, za, zb = 12, 26.0, 30.5, 12.75, 15.2
    d0, d1 = 0.2, 5.0
    for k in range(n):
        s = sa + (sb - sa) * k / n
        Q_bloco(md, Q, s, 37.4 if k == n - 1 else sb + 0.2, 12.0, za + (zb - za) * (k + 1) / n, d0, d1 - 0.0 if k < n - 1 else d1, "degraus")
    ext = [(25.3, 12.0), (25.3, 13.35), (30.9, 16.15), (32.6, 16.15), (35.6, 14.1), (35.6, 12.0)]
    Q.placa(ext, d1 - 0.02, d1 + 0.4, CAP)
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
    R.placa([(0, 11.6), (L, 11.2), (L, 14.75), (L - 3.5, 14.75), (0.9, 12.95), (0, 12.95)], -0.32, 0.0, CAP)
    # remate de lajes por trás do muro, onde o terreno da rampa sobe
    R.placa([(0.3, 11.6), (L, 11.2), (L, float(cota_t(*R.p(L - 0.3, 0, -1.7)[:2])) + 0.02), (0.3, float(cota_t(*R.p(0.6, 0, -1.7)[:2])) + 0.02)], -1.6, -0.3, "lajes_adarve")
    R.placa([(-0.03, 12.95), (0.9, 12.95), (L - 3.5, 14.75), (L, 14.75), (L, 14.87), (L - 3.5, 14.87), (0.88, 13.07), (-0.03, 13.07)], -0.36, 0.04, "cantaria_clara")


def parlatorio(m, md):
    """Parlatório: corpo baixo branco com o canto poente curvo, janelas em fita com moldura de pedra e porta azul-cinza."""
    P = T.PARLATORIO
    F = FaceCurva(md, P[:8])                                    # do canto norte, pela curva, até ao canto sudeste
    ini = F.ac[5]
    zt, zv0, zv1 = 15.85, 12.95, 14.6
    G = "cantaria_clara"
    vaos = [janela(ini + s, zv0, zv1, 1.15, "vidro", prof=0.3) for s in (1.0, 2.5)]
    vaos.append(janela(ini + 4.5, 11.85, 14.35, 1.5, "porta", folha="portao_azul", prof=0.35))
    vaos += [janela(ini + 6.75 + 1.72 * k, zv0, zv1, 1.36, "vidro", prof=0.3) for k in range(5)]
    e0 = F.ac[6]
    vaos += [janela(e0 + 2.0 + 1.75 * k, 13.2, 14.6, 1.4, "vidro", prof=0.3) for k in range(6)]
    fachada(m, md, F, 10.4, zt, vaos, "cal")
    for a, b, za, zb in ((0.12, 3.38, zv0, zv1), (5.75, 14.6, zv0, zv1)):
        for q in ((a, b, zb, zb + 0.24), (a - 0.05, b + 0.05, za - 0.2, za)):
            Q_bloco(md, F, ini + q[0], ini + q[1], q[2], q[3], -0.1, 0.1, G)
    for s, w in ((0.27, 0.3), (1.75, 0.35), (3.23, 0.3), (5.9, 0.3), (7.61, 0.36), (9.33, 0.36), (11.05, 0.36), (12.77, 0.36), (14.46, 0.3)):
        Q_bloco(md, F, ini + s - w / 2, ini + s + w / 2, zv0, zv1, -0.1, 0.08, G)
    for a, b, za, zb in ((3.5, 3.75, 11.6, 14.35), (5.25, 5.5, 11.6, 14.35), (3.5, 5.5, 14.35, 14.6)):
        Q_bloco(md, F, ini + a, ini + b, za, zb, -0.1, 0.1, G)
    Q_bloco(md, F, e0 + 1.1, e0 + 12.0, 14.6, 14.82, -0.1, 0.08, G)
    Q_bloco(md, F, e0 + 1.1, e0 + 12.0, 13.0, 13.2, -0.1, 0.08, G)
    for k in range(7):   # cunhal do canto sudeste
        z = 11.2 + 0.68 * k
        Q_bloco(md, F, e0 - (0.75 if k % 2 else 0.5), e0 - 0.02, z, z + 0.62, -0.1, 0.05, G)
    for a, b in ((P[7], P[8]), (P[8], P[9]), (P[9], P[0])):
        fachada(m, md, Face(md, a, b), 10.8, zt, (), "cal")
    cobertura(m, P, 16.2, sal=0.12, esp=0.36, rim=0.42, fundo=0.34, borda="cantaria_clara")
    MEDIDAS["parlatorio"] = {"cobertura": 15.85, "platibanda": 16.2, "frente_m": 15.7}


def memorial(md):
    """Memorial: gaiola de varões de ferro oxidado sobre plinto e as gaivotas espalmadas no alto das hastes."""
    c, u = np.array([35.9, 13.4]), unit(np.array([0.94, 0.34]))
    v = np.array([-u[1], u[0]])
    zc = float(cota_t(*c))
    def anel(w, z):
        return [(*(c + u * w * x + v * w * y), z) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    md.coluna([anel(2.45, zc - 0.5), anel(2.45, zc - 0.08), anel(1.95, zc + 0.12)], "lajes_adarve")
    zb, h, r = zc + 0.12, 2.9, 0.032
    lados = np.linspace(-1.75, 1.75, 7)

    def q(a, b, z):
        p = c + u * a + v * b
        return (p[0], p[1], z)
    for a in lados:
        for b in lados:
            if max(abs(a), abs(b)) > 1.7:
                barra(md, q(a, b, zb), q(a, b, zb + h), r, "ferrugem")
    for z in np.linspace(zb + 0.12, zb + h, 9):
        for b in (-1.75, 1.75):
            barra(md, q(-1.82, b, z), q(1.82, b, z), r, "ferrugem")
            barra(md, q(b, -1.82, z), q(b, 1.82, z), r, "ferrugem")
    for b in lados[1:-1]:
        barra(md, q(-1.75, b, zb + h), q(1.75, b, zb + h), r, "ferrugem")
        barra(md, q(b, -1.75, zb + h), q(b, 1.75, zb + h), r, "ferrugem")
    g = np.random.default_rng(8)
    n = 0
    for i in range(5):
        for j in range(5):
            a, b = -1.4 + 0.7 * i + g.uniform(-0.12, 0.12), -1.3 + 0.65 * j + g.uniform(-0.12, 0.12)
            z = zb + g.uniform(6.6, 8.4)
            barra(md, q(a, b, zb + 0.1), q(a + 0.1, b, z), 0.024, "ferrugem")
            p, w = np.array(q(a + 0.1, b, z)), u * 0.62 + v * g.uniform(-0.2, 0.2)
            f = np.array([-w[1], w[0]]) * 0.35
            for sg in (-1, 1):     # duas asas dobradas, com espessura
                pt = [(p[0], p[1], z), (p[0] + f[0], p[1] + f[1], z), (p[0] + sg * w[0] + f[0] * 1.3, p[1] + sg * w[1] + f[1] * 1.3, z + 0.2)]
                md.face(pt, "ferrugem")
                md.face([(x, y, zz - 0.03) for x, y, zz in pt[::-1]], "ferrugem")
                for (x0, y0, z0), (x1, y1, z1) in zip(pt, pt[1:] + pt[:1]):
                    md.face([(x0, y0, z0 - 0.03), (x1, y1, z1 - 0.03), (x1, y1, z1), (x0, y0, z0)], "ferrugem")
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
