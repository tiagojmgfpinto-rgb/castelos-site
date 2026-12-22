"""Peniche: os pavilhões da cadeia em degraus (21,4 / 23,8 / 28,0), a ala baixa curva, as galerias, as chaminés e a torre.

Os vãos estão contados nas fotografias: pavilhão sul 23 + 23 na face SSO e 2 + 2 no topo nascente (c07, c11, c43); segundo
corpo 14 por cima da cobertura do primeiro (8 largos + 6 juntos) e 3 pisos de 3 a nascente (c07); bloco alto 13 (c11, c42).
"""
import math

import numpy as np

from kit.arquitetura import Quadro

from . import tracado as T
from .base import MEDIDAS, Malha, desvio, unit
from .terreno import cota_t
from .fachadas import Face, FaceCurva, Q_bloco, chamine, cobertura, edificio, fachada, janela

TOPOS = {"pav_sul": 21.4, "corpo2": 23.82, "braco": 24.1, "alto": 27.9, "saliente": 28.28, "corpo20": 20.7}
Y_CANTO = (20.42, 44.25)          # onde a linha do corpo saliente encontra a fachada norte do bloco alto
ALTO_P = [T.ALTO[0], T.ALTO[1], T.ALTO[2], Y_CANTO, T.ALTO[6]]
SALIENTE = [T.ALTO[2], T.ALTO[3], T.ALTO[4], T.ALTO[5], Y_CANTO]


def pavilhoes(m, md):
    # pavilhão sul
    comp = float(np.hypot(*(np.array(T.PAV_SUL[1]) - T.PAV_SUL[0])))
    ss = np.linspace(1.15, comp - 1.15, 23)
    sul = [janela(s, z0, z1, 0.86) for s in ss for z0, z1 in ((16.45, 17.5), (19.15, 20.2))]
    nas = [janela(s, z0, z1, 0.9) for s in (1.85, 3.3) for z0, z1 in ((15.45, 16.65), (18.9, 20.15))]
    # grelha de respiro 3 x 4 no canto superior direito
    nas += [janela(10.0 + 0.36 * i, 18.75 + 0.42 * k, 19.05 + 0.42 * k, 0.24, "fresta", prof=0.4) for i in range(3) for k in range(4)]
    edificio(m, md, T.PAV_SUL, 12.6, TOPOS["pav_sul"], {0: sul, 1: nas}, sal=0.32)
    # soco a toda a volta
    for i, z in ((0, 15.05), (1, 14.7)):
        Q = Face(md, T.PAV_SUL[i], T.PAV_SUL[(i + 1) % 4])
        Q_bloco(md, Q, -0.04, Q.comp + 0.04, 12.6, z, -0.1, 0.05, "cal")
    # segundo corpo: 14 janelas sobre a cobertura do primeiro
    c2 = float(np.hypot(*(np.array(T.CORPO2[1]) - T.CORPO2[0])))
    s14 = [c2 - q for q in (3.6, 5.05, 6.5, 7.95, 9.4, 10.85)] + list(np.linspace(1.6, c2 - 13.4, 8))
    alt = [janela(s, 21.85, 22.95, 0.84) for s in s14]
    topo_n = [janela(s, z0, z0 + 1.2, 0.8) for s in (3.1, 4.2, 5.3) for z0 in (14.95, 18.1, 21.35)]
    edificio(m, md, T.CORPO2, 12.4, TOPOS["corpo2"], {0: alt, 1: topo_n}, sal=0.3)
    # braço nascente (a parede de fora é a da capela, em capela.py)
    nb = np.array([0.860, -0.509]) * 1.15                 # a cobertura acaba por trás do pano em talude da capela
    br = [tuple(np.array(T.BRACO[0]) - nb), tuple(np.array(T.BRACO[1]) - nb)] + T.BRACO[2:]
    edificio(m, md, br, 13.0, TOPOS["braco"], omitir=(0, 3), sal=0.0)
    # bloco alto: 13 janelas no topo, 13 a meio e o rés do chão para o pátio (c42)
    La = float(np.hypot(*(np.array(T.ALTO[2]) - T.ALTO[1])))
    s13 = np.linspace(1.3, La - 1.2, 13)
    v = [janela(s, 25.65, 26.75, 0.82) for s in s13] + [janela(s, 21.1, 22.25, 0.74) for s in s13]
    for k, s in enumerate(s13):
        if k in (4, 5, 6, 8, 9, 11, 12):
            v.append(janela(s, 16.65, 17.85, 0.74))
        elif k == 10:
            v.append(janela(s, 15.35, 17.85, 0.95, "porta", folha="portao_azul"))
    # a noroeste a cobertura acaba à face do pano (sem beiral: é aí que assentam a torre e o volume dos respiros)
    nw = unit(np.array(T.ALTO[0]) - np.array(T.ALTO[6]))
    nw = np.array([nw[1], -nw[0]]) * 0.33
    plana = [tuple(np.array(ALTO_P[0]) - nw)] + ALTO_P[1:4] + [tuple(np.array(ALTO_P[4]) - nw)]
    edificio(m, md, ALTO_P, 13.4, TOPOS["alto"], {1: v}, omitir=(2,), sal=0.3, planta_cobertura=plana)
    edificio(m, md, SALIENTE, 13.4, TOPOS["saliente"], {1: [janela(3.2, 25.2, 26.55, 1.0, "persiana")]}, omitir=(2, 4), sal=0.36)
    # volumes baixos
    edificio(m, md, T.CORPO20, 12.8, TOPOS["corpo20"], sal=0.25)
    edificio(m, md, T.GALERIA, 13.0, 19.22, sal=0.2)
    edificio(m, md, T.GALERIA_NAS, 13.4, 18.25, sal=0.15)
    edificio(m, md, T.GALERIA_SUL, 13.4, 18.2, sal=0.15)
    MEDIDAS["pavilhoes"] = {**TOPOS, "janelas_sul": [23, 23], "janelas_corpo2": 14, "janelas_alto": 13}


def ligacao(m, md):
    """Entre o pavilhão sul e o segundo corpo: muro com portão azul de duas folhas, guarda de betão e passagem recuada."""
    a, b = np.array(T.PAV_SUL[2]), np.array(T.CORPO2[1])
    Q = Face(md, a, b)
    ini, fim = -0.25, Q.comp + 0.25
    c = Q.comp / 2 + 0.6
    fachada(m, md, Q, 12.6, 18.35, [janela(c, 14.35, 16.85, 2.6, "portao", folha="portao_azul", prof=0.3)], s0=ini, s1=fim)
    m.face([Q.p(ini, 18.35, 0), Q.p(fim, 18.35, 0), Q.p(fim, 18.35, -4.0), Q.p(ini, 18.35, -4.0)], "terraco")
    Q_bloco(md, Q, ini, fim, 18.35, 19.5, -0.35, -0.12, "betao")
    fachada(m, md, _recuada(Q, -4.0), 18.35, 20.9, [janela(c, 18.4, 20.5, 1.4, "escuro")], s0=ini - 0.2, s1=fim + 0.2)
    m.face([Q.p(ini, 20.9, -4), Q.p(fim, 20.9, -4), Q.p(fim, 20.9, -5.2), Q.p(ini, 20.9, -5.2)], "terraco")


def _recuada(Q, d):
    a, b = np.array(Q.p(0, 0, d)[:2]), np.array(Q.p(Q.comp, 0, d)[:2])
    return Face(Q.m, a, b)


def ala(m, md):
    """Ala baixa em arco: grupos de três janelas de dois andares de caixilho entre portas cinzentas, e o troço reto."""
    F = FaceCurva(md, T.ALA)
    v = []
    for x, t in T.ALA_VAOS:
        s = F.s_de_x(x, 8)
        if t == "p":
            v.append(janela(s, 14.72, 17.25, 1.1, "porta"))
        else:
            v += [janela(s, 16.0, 17.12, 1.12), janela(s, 17.32, 17.82, 1.12, grelha=(3, 1))]
    for x, t in T.ALA_RETO:
        s = F.s_de_x(x, 8)
        v.append(janela(s, 15.9, 17.25, 0.8))
    for s in (15.2, 16.8, 18.4):
        v += [janela(s, 16.0, 17.12, 1.12), janela(s, 17.32, 17.82, 1.12, grelha=(3, 1))]
    fachada(m, md, F, 12.9, 19.09, v)
    # corpo de 7,5 m e cobertura com beiral fino
    tras = desvio(np.array(T.ALA, float), 7.5)
    if np.linalg.norm(tras[10] - (-66, 6)) > np.linalg.norm(desvio(np.array(T.ALA, float), -7.5)[10] - (-66, 6)):
        tras = desvio(np.array(T.ALA, float), -7.5)
    tras = np.array(tras)
    poli = [tuple(p) for p in T.ALA] + [tuple(p) for p in tras[::-1]]
    n = len(T.ALA)
    for a, b in [(poli[n - 1], poli[n]), (poli[-1], poli[0])] + list(zip(poli[n:-1], poli[n + 1:])):
        fachada(m, md, Face(md, a, b), 12.9, 19.09)
    cobertura(m, poli, 19.25, 0.3)
    # portão azul largo, recuado, a fechar o vão entre a ala e o pavilhão sul, encostado a este (V01)
    a, b = np.array([-39.55, -1.55]), np.array([-37.62, -2.92])
    Q = Face(md, a, b)
    fachada(m, md, Q, 12.9, 18.7, [janela(Q.comp / 2 + 0.05, 14.4, 17.1, Q.comp - 0.3, "portao", folha="portao_azul", prof=0.2)])
    m.face([Q.p(0, 18.7, 0), Q.p(Q.comp, 18.7, 0), Q.p(Q.comp, 18.7, -1.6), Q.p(0, 18.7, -1.6)], "terraco")
    MEDIDAS["ala"] = {"grupos": 5, "janelas_troco_reto": 5, "cobertura": 19.25}


# ---------------------------------------------------------------- torre
TORRE_C, TORRE_ANG = np.array([-9.75, 60.15]), math.radians(149.0)
BEIRAL = 35.05        # as células do MDS à volta do beirado dão 35,0–35,3 e o fecho do telhado 36,0


def torre():
    """Torre de vigia: fuste branco a afunilar com volutas a noroeste e sudeste, uma janela e duas frestas por face,
    beirado de telha e pináculo às riscas; ao lado o volume branco dos respiros e o prisma de betão."""
    m, md = Malha(), Malha()
    u = np.array([math.cos(TORRE_ANG), math.sin(TORRE_ANG)])
    zb, zt, hb, ht = 26.0, BEIRAL, 1.32, 1.17

    def meia(z):
        return hb + (ht - hb) * (z - zb) / (zt - zb)

    for k in range(4):
        a = TORRE_ANG + k * math.pi / 2
        n = np.array([math.cos(a), math.sin(a)])
        t = np.array([-n[1], n[0]])                    # para a direita de quem olha
        Q = Face(md, TORRE_C - t, TORRE_C + t)
        Q.o = TORRE_C.copy()                            # s medido a partir do eixo da torre
        vs = [janela(0, 33.8, 34.55, 0.56, "vidro", grelha=(0, 0), prof=0.16, moldura=(0.1, 0.025, "cantaria_clara")),
              janela(0, 31.85, 32.45, 0.16, "fresta", prof=0.4), janela(0, 28.6, 29.15, 0.15, "fresta", prof=0.4)]
        fachada(m, md, Q, zb, zt, vs, "cal_torre", d=meia, borda=lambda z: (-meia(z), meia(z)))
    # beirado de telha, em pirâmide baixa, e o assento do pináculo
    def quad(r, z):
        w = np.array([-u[1], u[0]])
        return [(*(TORRE_C + u * r * x + w * r * y), z) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    md.coluna([quad(ht + 0.02, zt - 0.14), quad(ht + 0.16, zt - 0.04), quad(ht + 0.16, zt)], "cal_torre")
    md.coluna([quad(ht - 0.05, zt - 0.02), quad(ht + 0.33, zt), quad(ht + 0.35, zt + 0.07), quad(0.42, zt + 0.44)], "telha")
    c = TORRE_C
    md.cilindro((*c, 0), 0.38, zt + 0.36, zt + 0.52, "cal_torre", k=16)
    z = zt + 0.52
    for h, mt in ((0.2, "cal_torre"), (0.24, "preto"), (0.26, "cal_torre"), (0.1, "preto")):
        md.cilindro((*c, 0), 0.115 if mt == "preto" else 0.095, z, z + h, mt, k=12)
        z += h
    md.esfera((*c, z + 0.0), 0.08, "preto", k=8)
    # volutas: nos lados noroeste e sudeste, encostadas à aresta norte
    norte = u if u[1] > 0 else -u
    w = np.array([-u[1], u[0]])
    w = w if w[1] > 0 else -w                            # transversal, para norte
    perfil = [(33.6, 0.0), (32.6, 0.04), (31.6, 0.11), (31.0, 0.21), (30.5, 0.35), (30.1, 0.55), (29.75, 0.83), (29.48, 1.12)]
    for sg in (1, -1):
        eixo = u * sg
        Q = Face(md, c, c + eixo)                         # s para fora do fuste, d transversal
        Q.o = c.copy()
        nd = 1.0 if np.dot(Q.n, w) > 0 else -1.0
        d0, d1 = sorted((nd * (ht - 0.42), nd * (ht + 0.04)))
        r, cs, cz = 0.42, 1.02, 28.98
        fora = [(meia(z_) + o, z_) for z_, o in perfil]
        ab = [math.radians(g) for g in range(58, -91, -18)]
        roda = [(meia(28.9) + cs + r * math.cos(a), cz + r * math.sin(a)) for a in ab]
        pol = fora + roda + [(meia(28.4) + 0.15, 28.56), (meia(28.4) - 0.3, 28.56), (meia(33.6) - 0.3, 33.6)]
        Q.placa(pol, d0, d1, "cal_torre")
        # risca preta que desce pela aresta e enrola em espiral, nas duas faces
        def traco(pts, e, da, db):
            for (sa, za), (sb, zb2) in zip(pts[:-1], pts[1:]):
                L = math.hypot(sb - sa, zb2 - za)
                nx, nz = -(zb2 - za) / L * e / 2, (sb - sa) / L * e / 2
                k = 0.12 * e / L
                ex, ez = (sb - sa) * k, (zb2 - za) * k
                Q.placa([(sa - ex + nx, za - ez + nz), (sb + ex + nx, zb2 + ez + nz), (sb + ex - nx, zb2 + ez - nz), (sa - ex - nx, za - ez - nz)], da, db, "preto")
        esp = []
        for i in range(31):
            f = i / 30
            a = math.radians(70) - f * math.radians(520)
            esp.append((meia(28.9) + cs + (0.34 - 0.27 * f) * math.cos(a), cz + (0.34 - 0.27 * f) * math.sin(a)))
        desce = [(meia(z_) + o * 0.8 - 0.09, z_ - 0.05) for z_, o in perfil[2:]]
        for da, db in ((d1, d1 + 0.02), (d0 - 0.02, d0)):
            traco(desce + esp, 0.075, da, db)
        # pedestal da voluta, assente na cobertura
        Q.bloco(meia(28.2) - 0.2, meia(28.2) + 1.36, 27.7, 28.5, d0 - 0.05, d1 + 0.05, "cal_torre")
        Q.bloco(meia(28.2) - 0.2, meia(28.2) + 1.46, 28.5, 28.56, d0 - 0.1, d1 + 0.1, "cal_torre")
    # volume branco dos respiros, na face noroeste do bloco alto, entre a torre e o prisma
    A, B = np.array(T.ALTO[6]), np.array(T.ALTO[0])       # aresta noroeste: da esquerda (norte) para a direita (sul)
    N = Face(md, A, B)
    N.bloco(4.15, N.comp - 0.02, 14.0, 28.12, -3.2, 0.06, "cal")
    N.bloco(4.1, N.comp + 0.03, 28.12, 28.22, -3.25, 0.12, "beiral")
    N.bloco(-0.3, 0.75, 27.74, 27.9, -0.6, 0.3, "beiral")
    for s in (5.35, 6.2):
        N.arco_sz(s, 0.0001, 0.33, 27.62, 0.06, 0.09, "caixilho", a0=0, a1=2 * math.pi, k=20)
        for k in range(6):
            zz = 27.62 - 0.24 + 0.095 * k
            h = math.sqrt(max(0.3 ** 2 - (zz - 27.62) ** 2, 0.01))
            N.bloco(s - h, s + h, zz - 0.018, zz + 0.018, 0.07, 0.125, "vidro")
    # prisma de betão, com a junta a meio e o óculo na face poente
    cp, ang = np.array([-12.45, 52.15]), math.radians(149.0)
    up = np.array([math.cos(ang), math.sin(ang)])
    md.caixa(cp, up, 2.5, 2.3, 17.5, 30.42, "betao")
    md.caixa(cp, up, 2.54, 2.34, 27.9, 27.94, "betao_junta")
    md.caixa(cp, up, 2.54, 2.34, 30.42, 30.5, "betao")
    P = Quadro(md, cp + up * 1.25, up)
    P.arco_sz(0.35, 0.0001, 0.17, 29.85, 0.0, 0.03, "cal", a0=0, a1=2 * math.pi, k=16)
    P.arco_sz(0.35, 0.0001, 0.11, 29.85, 0.03, 0.06, "sombra", a0=0, a1=2 * math.pi, k=12)
    m.objeto("Torre_panos", "torre", "Edificios", uv=3.0, recalc=False)
    md.objeto("Torre_pecas", "torre", "Edificios", uv=3.0)
    MEDIDAS["torre"] = {"centro": [-9.75, 60.15], "beiral": BEIRAL, "topo": round(z + 0.08, 2), "prisma_betao": 30.5, "volutas": 2}


def construir():
    m, md = Malha(), Malha()
    pavilhoes(m, md)
    ligacao(m, md)
    ala(m, md)
    # chaminés com capelo (c07, c43): cobertura do segundo corpo, corpo baixo a poente e topo poente da ala
    v = np.array(T.CORPO2[1]) - T.CORPO2[0]
    chamine(md, (-24.6, 15.2), v, 23.5, 25.95)
    chamine(md, (-43.4, 20.0), v, 20.4, 24.5)
    chamine(md, (-95.6, 6.9), (0.4, 1.0), 19.0, 21.4)
    # caixa branca da cisterna, no canteiro em frente do pavilhão (c43, ortofoto)
    zc = float(cota_t(-35.6, -18.0))
    md.caixa((-35.6, -18.0), v, 2.1, 1.7, zc - 0.4, zc + 0.75, "cal")
    m.objeto("Pavilhoes_panos", "prisao", "Edificios", uv=4.0, recalc=False)
    md.objeto("Pavilhoes_pecas", "prisao", "Edificios", uv=4.0)
