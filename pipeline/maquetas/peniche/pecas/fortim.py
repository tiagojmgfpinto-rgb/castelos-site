"""Peniche: o Fortim Redondo — tambor em talude com cordão, portal de frontão triangular, sineira e os blocos do parapeito.

Os blocos altos são os do MDS (ângulos medidos num anel de 0,5 em 0,5 m): cinco largos virados ao mar, irregulares, e a
nascente um muro alto e fino, partido em dois. A metade norte tem só o parapeito baixo e liso, sem nenhum vão.
"""
import math

import numpy as np

from kit.arquitetura import Quadro, barra, faixa_inclinada

from .base import MEDIDAS, Malha
from .terreno import FORTIM

C, R = FORTIM["c"], FORTIM["r"]
RI = R - 0.55                      # face de dentro do muro
TOPO, PATIO, CHORDA = FORTIM["topo"], FORTIM["chao"], -57.4
CORDAO = 16.9
PORTAL_X, PORTAL_MEIA = -10.6, 1.45
# blocos virados ao mar, lidos no MDS anel a anel: largos por dentro e estreitos por fora, porque as canhoneiras abrem para
# fora — (ângulos por dentro, ângulos por fora, cota por dentro, cota por fora, raio de dentro); 0 = nascente, 90 = norte
# Cotas e comprimentos tirados do MDS (perfis a 11,2 e 11,6 m) e de d094: não há dois iguais, e o quinto pega com o muro
# alto de nascente, num só bloco em L.
BLOCOS = [
    ((174.5, 187.0), (168.5, 183.0), 18.68, 18.62, 8.9), ((191.5, 212.5), (199.5, 212.0), 18.70, 18.38, 8.0),
    ((225.5, 246.5), (229.5, 243.5), 18.72, 18.44, 8.35), ((258.5, 281.0), (261.0, 272.5), 18.82, 18.14, 7.8),
    ((292.0, 306.0), (296.0, 313.9), 18.70, 18.52, 7.95)]
DEGRAUS_BLOCO = [((168.0, 175.5), (163.2, 169.0), 17.98, 17.86, 10.2), ((246.0, 250.5), (243.0, 246.5), 17.98, 17.80, 9.6)]   # d094: restos baixos encostados


def alto_nascente(a):
    """Topo gasto do muro alto e fino de nascente, lido no MDS grau a grau."""
    return float(np.interp(a, [310, 326, 334, 341, 344, 350, 356, 366, 374.0, 376, 385, 393], [18.52, 18.46, 18.52, 18.36, 18.06, 18.2, 18.12, 18.3, 18.34, 18.6, 18.75, 18.72]))


MUROS_ALTOS = [(314.0, 328.0, alto_nascente), (333.0, 393.0, alto_nascente), (146.5, 163.0, 18.55)]


def pol(r, a, z):
    a = math.radians(a)
    return (C[0] + r * math.cos(a), C[1] + r * math.sin(a), z)


def anel(m, a0, a1, r0, r1, z0, z1, lado="ocre", topo="ocre_pedra", dentro=None, passo=3.0, r1b=None):
    """Setor de anel maciço entre os ângulos a0 e a1 e os raios r0 e r1 (r1b: raio de fora em baixo, para o talude).
    z0 e z1 podem ser funções do ângulo."""
    n = max(1, int(math.ceil(abs(a1 - a0) / passo)))
    f0 = z0 if callable(z0) else (lambda a: z0)
    f1 = z1 if callable(z1) else (lambda a: z1)
    r1b = r1 if r1b is None else r1b
    secs = []
    for k in range(n + 1):
        a = a0 + (a1 - a0) * k / n
        secs.append([pol(r0, a, f0(a)), pol(r1b, a, f0(a)), pol(r1, a, f1(a)), pol(r0, a, f1(a))])
    mats = ["ocre_pedra", lado, topo, dentro or lado]
    for s, t in zip(secs[:-1], secs[1:]):
        for i in range(4):
            j = (i + 1) % 4
            m.face([s[i], s[j], t[j], t[i]], mats[i])
    m.face(secs[0][::-1], lado)
    m.face(secs[-1], lado)


def bloco(m, dentro, fora, zi, ze, ri, re=R - 0.02, zb=17.3):
    """Bloco do parapeito: planta em cunha entre o raio de dentro e o de fora, topo inclinado para o mar."""
    n = max(2, int(math.ceil((dentro[1] - dentro[0]) / 4)))
    secs = []
    for k in range(n + 1):
        a, b = dentro[0] + (dentro[1] - dentro[0]) * k / n, fora[0] + (fora[1] - fora[0]) * k / n
        secs.append([pol(ri, a, zb), pol(re, b, zb), pol(re, b, ze), pol(ri, a, zi)])
    mats = ["ocre_pedra", "ocre", "ocre_pedra", "ocre"]
    for s, t in zip(secs[:-1], secs[1:]):
        for i in range(4):
            j = (i + 1) % 4
            m.face([s[i], s[j], t[j], t[i]], mats[i])
    m.face(secs[0][::-1], "ocre")
    m.face(secs[-1], "ocre")


def candeeiro(m, a, r, z):
    """Braço metálico de candeeiro em cima de um bloco: prumo curto e braço para fora (c54)."""
    p, q = pol(r, a, z - 0.05), pol(r, a, z + 0.55)
    m.caixa(p[:2], (1, 0), 0.22, 0.22, z - 0.05, z + 0.06, "ferro")
    barra(m, p, q, 0.045, "ferro")
    f = pol(r + 0.75, a, z + 0.67)
    barra(m, q, f, 0.045, "ferro")


def corpo(m):
    alfa = math.degrees(math.asin(PORTAL_MEIA / R))
    a0, a1 = 90 + alfa, 450 - alfa          # tudo menos o portal
    pe = 11.6
    anel(m, a0, a1, RI, R, pe, CORDAO, r1b=R + (CORDAO - pe) * 0.16)
    # cordão
    n = 120
    perfil = [(R - 0.1, -0.17), (R + 0.1, -0.17), (R + 0.2, -0.07), (R + 0.2, 0.07), (R + 0.1, 0.17), (R - 0.1, 0.17)]
    secs = [[pol(r, a, CORDAO + h) for r, h in perfil] for a in np.linspace(a0, a1, n)]
    for s, t in zip(secs[:-1], secs[1:]):
        for i in range(6):
            j = (i + 1) % 6
            m.face([s[i], s[j], t[j], t[i]], "ocre_pedra")
    m.face(secs[0][::-1], "ocre_pedra")
    m.face(secs[-1], "ocre_pedra")
    # parapeito baixo e liso da metade norte (17,55), a subir um pouco junto ao portal
    anel(m, a0, 163.0, RI, R, CORDAO, lambda a: 17.55 + 0.12 * max(0.0, 1 - abs(a - a0) / 5))
    anel(m, 371.0, a1, RI, R, CORDAO, lambda a: 17.55 + 0.12 * max(0.0, 1 - abs(a - a1) / 5))
    # soleiras largas viradas ao mar, a cair para fora, e muro fino a nascente
    n = 50
    for k in range(n):
        a, b = 163.0 + 149.5 * k / n, 163.0 + 149.5 * (k + 1) / n
        sc = [[pol(8.3, x, CORDAO - 1), pol(R, x, CORDAO - 1), pol(R, x, 17.3), pol(8.3, x, 17.62)] for x in (a, b)]
        for i, mt in enumerate(("ocre_pedra", "ocre", "ocre_pedra", "ocre")):
            j = (i + 1) % 4
            m.face([sc[0][i], sc[0][j], sc[1][j], sc[1][i]], mt)
        if k == 0:
            m.face(sc[0][::-1], "ocre")
        if k == n - 1:
            m.face(sc[1], "ocre")
    anel(m, 312.5, 371.0, RI, R, CORDAO, 17.55)
    for b in BLOCOS + DEGRAUS_BLOCO:
        bloco(m, *b)
    for b0, b1, zt in MUROS_ALTOS:
        anel(m, b0, b1, RI, R - 0.02, 17.4, zt)
    candeeiro(m, 381.0, R - 0.3, 18.75)
    candeeiro(m, 154.0, R - 0.3, 18.55)


def chaos(m):
    """Pátio de entrada, terrapleno e as duas rampas em arco que os ligam (a poente e a nascente)."""
    f = [pol(RI + 0.05, a, 0)[:2] for a in np.arange(0, 360, 6)]
    m.prisma(f, 11.8, PATIO, "lajes_fortim")
    r = 8.5
    t = math.degrees(math.asin((CHORDA - C[1]) / r))
    arco = [pol(r, a, 0)[:2] for a in np.linspace(180 - t, 360 + t, 40)]
    m.prisma(arco, 12.0, TOPO, "ocre", mat_topo="lajes_fortim")
    anel(m, 150, 350, r - 0.02, RI + 0.02, 12.0, TOPO, topo="lajes_fortim")
    anel(m, 350, 435, r - 0.02, RI + 0.02, 12.0, lambda a: float(np.interp(a, [350, 360, 390, 420, 435], [TOPO, 16.5, 15.55, 14.65, PATIO + 0.02])), topo="lajes_fortim")
    anel(m, 100, 150, r - 0.02, RI + 0.02, 12.0, lambda a: float(np.interp(a, [100, 112, 125, 140, 150], [PATIO + 0.02, 14.5, 15.1, 16.1, TOPO])), topo="lajes_fortim")
    # muretes: ao longo da corda e das rampas
    x0, x1 = arco[0][0], arco[-1][0]
    m.caixa(((x0 + x1) / 2, CHORDA - 0.2), (1, 0), abs(x1 - x0), 0.4, TOPO - 0.3, 17.8, "ocre_pedra")
    anel(m, 345, 360 + t, r - 0.4, r, TOPO - 0.3, 17.6)
    anel(m, 180 - t, 150, r - 0.4, r, TOPO - 0.3, 17.6)


def portal(m):
    """Portal de cantaria à face do tambor: ombreiras, verga, frontão triangular com cartela e o portão de ferro."""
    P = "cantaria_clara"
    y = C[1] + math.sqrt(R * R - (PORTAL_X - C[0]) ** 2)
    Q = Quadro(m, (PORTAL_X, y), (0, 1))
    zs, zv, w = PATIO - 0.12, 16.72, 0.95
    for sg in (-1, 1):
        a, b = sorted((sg * w, sg * (PORTAL_MEIA + 0.03)))
        for k in range(5):  # ombreiras almofadadas
            h = (zv - zs) / 5
            Q.bloco(a - (0.0 if sg > 0 or k % 2 else 0.04), b + (0.0 if sg < 0 or k % 2 else 0.04), zs + h * k + 0.01, zs + h * (k + 1) - 0.01, -0.62, 0.32, P)
        Q.bloco(a, b, 11.8, zs, -0.62, 0.3, P)
    Q.bloco(-w, w, 11.8, zs, -0.62, 0.3, P)
    Q.bloco(-1.6, 1.6, zv, zv + 0.3, -0.62, 0.42, P)
    za = 18.82
    Q.placa([(-1.48, zv + 0.3), (1.48, zv + 0.3), (1.48, 17.62), (0, za - 0.1), (-1.48, 17.62)], -0.55, 0.24, P)
    for sg in (-1, 1):
        a, b = sorted((sg * 1.1, sg * 1.5))
        Q.bloco(a, b, zv + 0.3, 17.45, 0.24, 0.34, P)
    faixa_inclinada(Q, [(-1.62, 17.5), (0, za - 0.12), (1.62, 17.5)], 0.24, -0.55, 0.42, P)
    Q.bloco(-1.0, 1.0, 17.04, 17.66, 0.24, 0.27, P)
    # nicho da cartela, com o escudo já gasto
    for a, b, z0, z1 in ((-0.5, -0.4, 17.68, 18.36), (0.4, 0.5, 17.68, 18.36), (-0.5, 0.5, 18.32, 18.4)):
        Q.bloco(a, b, z0, z1, 0.24, 0.31, P)
    Q.bloco(-0.4, 0.4, 17.68, 18.32, 0.24, 0.25, "ocre_pedra")
    Q.escudo(0.0, 17.74, 0.44, 0.52, 0.24, 0.3, "ocre_pedra")
    # costas do frontão, em ocre
    Q.placa([(-1.6, 16.0), (-w, 16.0), (-w, zv), (w, zv), (w, 16.0), (1.6, 16.0), (1.6, 17.5), (0, za - 0.12), (-1.6, 17.5)], -0.66, -0.55, "ocre")
    # pináculo com bola, atrás do frontão, à direita
    c = Q.p(0.23 if Q.t[0] < 0 else -0.23, 0, -0.9)
    m.caixa(c[:2], (1, 0), 0.44, 0.44, 16.9, 19.35, "ocre_pedra")
    m.cilindro(c, 0.1, 19.35, 19.44, "ocre_pedra", k=8)
    m.esfera((c[0], c[1], 19.55), 0.13, "ocre_pedra", k=10)
    # portão de ferro em grade aberta: a folha da direita fechada, a outra aberta para dentro
    sg = 1 if Q.t[0] < 0 else -1      # à direita de quem olha da praça
    a, b = 0.0, w - 0.03
    for s in (a, (a + b) / 2, b):
        barra(m, Q.p(sg * s, zs + 0.05, -0.2), Q.p(sg * s, zv - 0.03, -0.2), 0.022, "ferro")
    for z in np.linspace(zs + 0.1, zv - 0.06, 9):
        barra(m, Q.p(sg * a, z, -0.2), Q.p(sg * b, z, -0.2), 0.016, "ferro")
    # lápide com moldura no tambor, à esquerda da porta (c54)
    for da, dz, e, mt in ((5.0, 0.0, 0.05, "ocre_pedra"), (4.3, 0.12, 0.08, "cantaria_clara")):
        z0, z1 = zs + 0.15 + dz, zs + 1.25 - dz
        anel(m, 73.8 - da, 73.8 + da, R - 0.2, R + (CORDAO - z1) * 0.16 + e, z0, z1, lado=mt, topo=mt, r1b=R + (CORDAO - z0) * 0.16 + e)
    MEDIDAS["fortim_portal"] = {"vao": 2 * w, "altura": round(zv - zs, 2), "frontao": za}


def sineira(m):
    """Sineira: corpo alto e estreito com um vão em arco que deixa ver o céu, varandim, ombros em curva, cornija e remate
    em volutas com pedestal e bola (c54, c59, c60)."""
    Q = Quadro(m, (-10.35, -57.2), (0, 1))
    # medidas tiradas de c54 com a câmara resolvida sobre o tambor, o portal e a sineira
    hw, d1, d0 = 1.86, 0.62, -0.33
    r, zs, zn = 0.58, 19.68, 21.38
    O, P, CC = "ocre", "ocre_pedra", "cantaria_clara"
    ombro, corn = 21.35, 22.28

    # meio contorno: corpo, ombro redondo, dorso do ombro, pescoço côncavo até à cornija
    esq = [(-hw, PATIO - 0.3), (-hw, ombro)]
    esq += [(-hw + 0.42 * (1 - math.cos(f)), ombro + 0.44 * math.sin(f)) for f in np.linspace(0.15, math.pi / 2, 7)]
    esq += [(-1.25, 21.86)] + [(-1.22 + 0.3 * math.sin(f), 22.22 - 0.3 * math.cos(f)) for f in np.linspace(0.2, math.pi / 2, 5)] + [(-0.92, corn)]
    Q.placa([(-hw, PATIO - 0.3), (hw, PATIO - 0.3), (hw, zs), (-hw, zs)], d0, d1, O)
    arco = [(-r * math.cos(math.pi * k / 14), zn + r * math.sin(math.pi * k / 14)) for k in range(15)]
    # metade esquerda e metade direita à volta do vão (juntas ao eixo por cima do arco)
    alto_e = [(-hw, zs)] + esq[1:] + [(0.0, corn), (0.0, zn + r)] + arco[7::-1][1:] + [(-r, zs)]
    Q.placa(alto_e, d0, d1, O)
    Q.placa([(-s, z) for s, z in alto_e[::-1]], d0, d1, O)
    # moldura do vão e impostas
    for dd in ((d1, d1 + 0.05), (d0 - 0.05, d0)):
        Q.arco_sz(0, r, r + 0.24, zn, *dd, CC, k=11, aduelas=True)
        for sg in (-1, 1):
            a, b = sorted((sg * r, sg * (r + 0.24)))
            Q.bloco(a, b, zs, zn - 0.1, *dd, CC)
            a, b = sorted((sg * (r - 0.05), sg * (r + 0.26)))
            Q.bloco(a, b, zn - 0.1, zn, min(dd) - 0.01, max(dd) + 0.01, CC)
    for sg in (-1, 1):  # friso à altura das impostas
        a, b = sorted((sg * 0.84, sg * (hw + 0.07)))
        Q.bloco(a, b, ombro - 0.06, ombro + 0.03, d0 - 0.05, d1 + 0.05, P)
    # soleira em dois degraus e painel por baixo, com a fresta em cruz
    Q.bloco(-1.0, 1.0, zs - 0.2, zs - 0.01, d1 - 0.1, d1 + 0.16, P)
    Q.bloco(-1.1, 1.1, zs - 0.36, zs - 0.2, d1 - 0.1, d1 + 0.28, P)
    Q.bloco(-1.05, 1.05, zs - 0.48, zs - 0.36, d1 - 0.1, d1 + 0.14, O)
    for a, b in ((-0.98, -0.82), (0.82, 0.98)):
        Q.bloco(a, b, 17.0, zs - 0.48, d1 - 0.05, d1 + 0.06, O)
    Q.bloco(-0.17, -0.11, 18.72, 19.05, d1, d1 + 0.012, "sombra")
    # cornija, friso e cimalha
    Q.bloco(-1.1, 1.1, corn, corn + 0.12, d0 - 0.14, d1 + 0.14, P)
    Q.bloco(-0.98, 0.98, corn + 0.12, corn + 0.36, d0 - 0.02, d1 + 0.02, P)
    # remate: empena de volutas com ressalto, plinto, pescoço e bola
    zc = corn + 0.36
    meia = [(1.0, zc), (1.03, zc + 0.12), (0.98, zc + 0.25), (0.86, zc + 0.36), (0.7, zc + 0.44), (0.56, zc + 0.5), (0.47, zc + 0.6), (0.42, zc + 0.75),
            (0.4, zc + 0.84), (0.46, zc + 0.9), (0.38, zc + 0.96), (0.32, zc + 1.06), (0.22, zc + 1.14)]
    Q.placa(meia + [(-s, z) for s, z in meia[::-1]], d0 + 0.22, d1 - 0.22, O)
    for sg in (-1, 1):
        for d_ in (d0 + 0.2, d1 - 0.22):
            Q.arco_sz(sg * 0.8, 0.0001, 0.17, zc + 0.19, d_, d_ + 0.04, P, a0=0, a1=2 * math.pi, k=12)
    Q.bloco(-0.22, 0.22, zc + 1.12, zc + 1.34, d0 + 0.27, d1 - 0.27, P)
    cc = Q.p(0, 0, (d0 + d1) / 2)
    m.cilindro(cc, 0.17, zc + 1.34, zc + 1.6, P, k=8, r1=0.09)
    m.esfera((cc[0], cc[1], zc + 1.77), 0.19, P, k=12)
    topo = zc + 1.96
    # porta baixa do lado do terrapleno
    Q.bloco(-0.42, 0.42, TOPO, TOPO + 1.95, d0 - 0.012, d0 + 0.05, "sombra")
    for a, b, z0, z1 in ((-0.56, -0.42, TOPO, TOPO + 2.05), (0.42, 0.56, TOPO, TOPO + 2.05), (-0.56, 0.56, TOPO + 1.95, TOPO + 2.1)):
        Q.bloco(a, b, z0, z1, d0 - 0.05, d0 + 0.05, "cantaria_clara")
    MEDIDAS["sineira"] = {"topo": round(topo, 2), "vao": 2 * r}


def construir():
    m = Malha()
    corpo(m)
    chaos(m)
    m.objeto("Fortim_tambor", "fortim", "Fortim", uv=4.0)
    m = Malha()
    portal(m)
    sineira(m)
    m.objeto("Fortim_portal_sineira", "fortim", "Fortim", uv=3.0)
    MEDIDAS["fortim"] = {"raio": R, "parapeito": 18.6, "terrapleno": TOPO, "patio": PATIO, "blocos": len(BLOCOS) + len(MUROS_ALTOS)}
