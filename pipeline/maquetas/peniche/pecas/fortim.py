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
BLOCOS = [  # (ângulo inicial, final, cota do topo, raio de dentro) — ângulos em graus, 0 = nascente, 90 = norte
    (166.5, 184.5, 18.62, 8.4), (193.5, 212.0, 18.6, 8.3), (227.0, 244.5, 18.72, 8.2), (258.5, 277.5, 18.68, 8.3), (297.0, 312.5, 18.7, 8.5)]
MUROS_ALTOS = [(312.6, 330.5, 18.45), (334.0, 371.0, 18.4)]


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
    # parapeito baixo e liso da metade norte, a subir um pouco junto ao portal
    anel(m, a0, 166.5, RI, R, CORDAO, lambda a: 17.4 + 0.25 * max(0.0, 1 - abs(a - a0) / 5))
    anel(m, 371.0, a1, RI, R, CORDAO, lambda a: 17.42 + 0.25 * max(0.0, 1 - abs(a - a1) / 5))
    # soleiras largas viradas ao mar e muro fino a nascente
    anel(m, 166.5, 312.5, 8.3, R, CORDAO - 1.0, 17.38, topo="ocre_pedra")
    anel(m, 312.5, 371.0, RI, R, CORDAO, 17.4)
    for b0, b1, zt, ri in BLOCOS:
        anel(m, b0, b1, ri, R - 0.02, 17.38, zt)
    for b0, b1, zt in MUROS_ALTOS:
        anel(m, b0, b1, RI, R - 0.02, 17.4, zt)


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
    Q.placa([(-1.48, zv + 0.3), (1.48, zv + 0.3), (1.48, 17.55), (0, za - 0.1), (-1.48, 17.55)], -0.55, 0.24, P)
    for sg in (-1, 1):
        a, b = sorted((sg * 1.1, sg * 1.5))
        Q.bloco(a, b, zv + 0.3, 17.45, 0.24, 0.34, P)
    faixa_inclinada(Q, [(-1.68, 17.42), (0, za - 0.12), (1.68, 17.42)], 0.24, -0.55, 0.42, P)
    Q.bloco(-1.0, 1.0, 17.04, 17.36, 0.24, 0.29, P)
    Q.bloco(-0.3, 0.3, 17.58, 18.2, 0.24, 0.3, P)                       # cartela com as armas, gastas
    Q.placa([(-0.22, 17.64), (0.22, 17.64), (0.22, 18.0), (0.1, 18.13), (-0.1, 18.13), (-0.22, 18.0)], 0.3, 0.33, "ocre_pedra")
    # costas do frontão, em ocre
    Q.placa([(-1.6, 16.0), (-w, 16.0), (-w, zv), (w, zv), (w, 16.0), (1.6, 16.0), (1.6, 17.5), (0, za - 0.12), (-1.6, 17.5)], -0.66, -0.55, "ocre")
    # pináculo com bola, atrás do frontão, à direita
    c = Q.p(0.55 if Q.t[0] < 0 else -0.55, 0, -0.9)
    m.caixa(c[:2], (1, 0), 0.42, 0.42, 16.9, 18.95, "ocre_pedra")
    m.caixa(c[:2], (1, 0), 0.5, 0.5, 18.95, 19.03, "ocre_pedra")
    m.cilindro(c, 0.1, 19.03, 19.18, "ocre_pedra", k=8)
    m.esfera((c[0], c[1], 19.3), 0.17, "ocre_pedra", k=10)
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
    Q = Quadro(m, (-10.4, -57.2), (0, 1))
    hw, d1, d0 = 1.68, 0.62, -0.68
    r, zs, zn = 0.45, 20.55, 22.02
    O = "ocre"
    ombro, corn = 22.05, 22.95
    # corpo com ombros em curva; o vão é recorte verdadeiro
    def contorno():
        e = [(-hw, PATIO - 0.3), (-hw, ombro)]
        for k in range(0, 7):
            f = math.pi / 2 * k / 6
            e.append((-hw + 0.42 * (1 - math.cos(f)), ombro + 0.44 * math.sin(f)))
        e += [(-0.98, 22.5), (-0.86, 22.62), (-0.8, 22.8), (-0.8, corn)]
        return e
    esq = contorno()
    dta = [(-s, z) for s, z in esq[::-1]]
    Q.placa([(-hw, PATIO - 0.3), (hw, PATIO - 0.3), (hw, zs), (-hw, zs)], d0, d1, O)
    arco = [(-r * math.cos(math.pi * k / 14), zn + r * math.sin(math.pi * k / 14)) for k in range(15)]
    # metade esquerda e metade direita à volta do vão (juntas ao eixo por cima do arco)
    alto_e = [(-hw, zs)] + esq[1:] + [(0.0, corn), (0.0, zn + r)] + arco[7::-1][1:] + [(-r, zs)]
    Q.placa(alto_e, d0, d1, O)
    Q.placa([(-s, z) for s, z in alto_e[::-1]], d0, d1, O)
    # moldura do vão e impostas
    for dd in ((d1, d1 + 0.05), (d0 - 0.05, d0)):
        Q.arco_sz(0, r, r + 0.17, zn, *dd, "cantaria_clara", k=11, aduelas=True)
        for sg in (-1, 1):
            a, b = sorted((sg * r, sg * (r + 0.17)))
            Q.bloco(a, b, zs, zn - 0.08, *dd, "cantaria_clara")
            a, b = sorted((sg * r, sg * (r + 0.24)))
            Q.bloco(a, b, zn - 0.08, zn + 0.02, *dd, "cantaria_clara")
    for sg in (-1, 1):  # friso dos ombros
        a, b = sorted((sg * 0.72, sg * (hw + 0.06)))
        Q.bloco(a, b, ombro - 0.06, ombro + 0.03, d0 - 0.05, d1 + 0.05, "ocre_pedra")
    # varandim e painel por baixo
    Q.bloco(-0.98, 0.98, 20.22, 20.36, d1 - 0.1, d1 + 0.45, "ocre_pedra")
    Q.bloco(-0.86, 0.86, 20.1, 20.22, d1 - 0.1, d1 + 0.25, "ocre_pedra")
    Q.bloco(-0.62, 0.62, zs - 0.06, zs + 0.02, d0 - 0.06, d1 + 0.1, "ocre_pedra")
    Q.bloco(-0.85, 0.85, 18.0, 19.9, d1, d1 + 0.05, O)
    Q.bloco(-0.05, 0.05, 19.4, 19.75, d1 + 0.05, d1 + 0.06, "sombra")
    # cornija
    Q.bloco(-0.86, 0.86, corn, corn + 0.1, d0 - 0.08, d1 + 0.08, "ocre_pedra")
    Q.bloco(-0.96, 0.96, corn + 0.1, corn + 0.2, d0 - 0.18, d1 + 0.18, "ocre_pedra")
    # remate: empena de volutas, pedestal e bola
    zc = corn + 0.2
    meia = [(0.88, zc), (0.9, zc + 0.12), (0.84, zc + 0.24), (0.72, zc + 0.3), (0.6, zc + 0.34), (0.5, zc + 0.46), (0.42, zc + 0.62), (0.36, zc + 0.78), (0.3, zc + 0.86), (0.2, zc + 0.92)]
    Q.placa(meia + [(-s, z) for s, z in meia[::-1]], d0 + 0.22, d1 - 0.22, O)
    for sg in (-1, 1):
        c = Q.p(sg * 0.74, zc + 0.15, 0)
        for dd in (d0 + 0.2, d1 - 0.2):
            Q.arco_sz(sg * 0.74, 0.0001, 0.15, zc + 0.15, min(dd, dd + 0.02), max(dd, dd + 0.02), "ocre_pedra", a0=0, a1=2 * math.pi, k=12)
    Q.bloco(-0.28, 0.28, zc + 0.9, zc + 0.99, d0 + 0.32, d1 - 0.32, "ocre_pedra")
    cc = Q.p(0, 0, (d0 + d1) / 2)
    m.cilindro(cc, 0.19, zc + 0.99, zc + 1.27, "ocre_pedra", k=8, r1=0.13)
    m.cilindro(cc, 0.09, zc + 1.27, zc + 1.42, "ocre_pedra", k=8)
    m.esfera((cc[0], cc[1], 24.9 - 0.2), 0.2, "ocre_pedra", k=12)
    # porta baixa do lado do terrapleno
    Q.bloco(-0.42, 0.42, TOPO, TOPO + 1.95, d0 - 0.012, d0 + 0.05, "sombra")
    for a, b, z0, z1 in ((-0.56, -0.42, TOPO, TOPO + 2.05), (0.42, 0.56, TOPO, TOPO + 2.05), (-0.56, 0.56, TOPO + 1.95, TOPO + 2.1)):
        Q.bloco(a, b, z0, z1, d0 - 0.05, d0 + 0.05, "cantaria_clara")
    MEDIDAS["sineira"] = {"topo": 24.9, "vao": 2 * r}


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
