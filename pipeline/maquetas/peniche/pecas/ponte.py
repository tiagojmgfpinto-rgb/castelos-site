"""Peniche: a ponte de arcos, a porta da ponte com a guarita e a passagem até ao pátio, e o túnel da água.

A porta fica no pano norte e é perpendicular a ele (o eixo da ponte medido no MDS). Alturas e larguras do frontispício
tiradas da fotografia de frente (c33), com o vão de 2,3 m e a soleira a 10,75 m como escala, e conferidas com o MDS.
"""
import math

import numpy as np
import shapely

from kit.arquitetura import Quadro, guarda

from . import tracado as T
from .base import MEDIDAS, NIVEL, Malha, area, densificar, desvio, unit
from .terreno import PONTE, TUNEL, cota_t

N_PORTA = unit(PONTE["b"] - PONTE["a"])        # normal do pano, para o campo
SAIDA_S, SAIDA_MEIA = 3.15, 1.75               # onde a passagem sai no muro branco do adarve
_A, _B = np.array(T.MUROS_DENTRO[0]["pts"][0][:2]), np.array(T.MUROS_DENTRO[0]["pts"][1][:2])
SAIDA = _A + unit(_B - _A) * SAIDA_S
VAO = 1.12                                     # meia largura do vão da porta
PATAMAR = 4.4                                  # do pano ao primeiro pegão: o tabuleiro direito da antiga levadiça


def corredor(folga=0.0):
    """Planta da passagem abobadada, do vão da porta à saída no pátio (o terreno abre-se aqui)."""
    a = PONTE["a"] + N_PORTA * 0.1
    b = a - N_PORTA * float((a - SAIDA) @ N_PORTA + 0.3)
    t = np.array([N_PORTA[1], -N_PORTA[0]]) * (VAO + 0.25 + folga)
    return shapely.Polygon([a - t, a + t, b + t, b - t])


def buracos():
    """Aberturas do terreno: a passagem da porta e as bocas do túnel da água."""
    out = [corredor()]
    for b, n, _, _ in TUNEL["bocas"]:
        t = np.array([n[1], -n[0]]) * TUNEL["largura"] / 2
        out.append(shapely.Polygon([b - t - n * 1.7, b + t - n * 1.7, b + t + n * 0.25, b - t + n * 0.25]))
    return out


def ponte_arcos(m):
    """Ponte de quatro arcos desiguais, rebocada a amarelo, com guardas cheias e capa de pedra; junto à porta, um
    tabuleiro direito de 4,4 m com guardas de ferro (o sítio da antiga levadiça). As posições dos arcos e dos nichos
    saem do ajuste conjunto das três fotografias em que se veem (c30, c33 e c34), com erro mediano de 2 px."""
    A, B, zd, W = PONTE["a"], PONTE["b"], PONTE["deck"], PONTE["largura"]
    u = unit(B - A)
    L = float(np.linalg.norm(B - A))
    Q = Quadro(m, A, np.array([-u[1], u[0]]))      # s ao longo da ponte, d para um dos lados
    if (Q.t @ u) < 0:
        Q = Quadro(m, A, np.array([u[1], -u[0]]))
    PAT = PATAMAR
    # (início, fim, fecho) de cada arco, a contar do pano da porta
    arcos = [(4.9, 9.85, 9.65), (11.95, 16.5, 9.6), (18.45, 23.0, 9.5), (24.8, 28.2, 9.45)]
    vaos = [round(b_ - a_, 2) for a_, b_, _ in arcos]
    z0 = -1.6
    sil = [(PAT, z0), (PAT, zd), (L, zd), (L, z0)]
    for a_, b_, fe in reversed(arcos):
        r_ = (b_ - a_) / 2
        zn = fe - r_
        sil += [(b_, z0), (b_, zn)]
        sil += [((a_ + b_) / 2 + r_ * math.cos(math.pi * k / 16), zn + r_ * math.sin(math.pi * k / 16)) for k in range(1, 16)]
        sil += [(a_, zn), (a_, z0)]
    # nichos: abertos nos dois primeiros pegões, com 0,45 m de fundo, dois sobrepostos em cada
    p12, p23 = (arcos[0][1] + arcos[1][0]) / 2, (arcos[1][1] + arcos[2][0]) / 2
    nichos = [(p12, 0.62, 8.5, 9.55), (p12, 0.62, 6.4, 8.1), (p23, 0.84, 8.5, 9.5), (p23, 0.84, 4.4, 8.15)]
    meio = W / 2 - 0.45
    Q.placa(sil, -meio, meio, "ponte")
    corpo = shapely.Polygon(sil)
    furos = []
    for sn, w, za, zb in nichos:
        r = w / 2
        furos.append(shapely.Polygon([(sn - r, za), (sn + r, za), (sn + r, zb - r)]
                                     + [(sn + r * math.cos(math.pi * k / 8), zb - r + r * math.sin(math.pi * k / 8)) for k in range(1, 8)] + [(sn - r, zb - r)]))
    pele = corpo.difference(shapely.union_all(furos))
    for sg in (-1, 1):
        d0, d1 = sorted((sg * meio, sg * W / 2))
        _placa_furada(Q, pele, d0, d1, "ponte")
        # guardas com capa de pedra
        a0, a1 = sorted((sg * W / 2, sg * (W / 2 - 0.36)))
        Q.bloco(PAT + 0.0, L, zd, zd + 0.95, a0, a1, "ponte")
        c0, c1 = sorted((sg * (W / 2 + 0.05), sg * (W / 2 - 0.42)))
        Q.bloco(PAT - 0.04, L + 0.04, zd + 0.95, zd + 1.07, c0, c1, "capa_ponte")
        # guarda de ferro do patamar
        g0 = Q.p(0.12, zd + 0.02, sg * (W / 2 - 0.25))
        g1 = Q.p(PAT - 0.02, zd + 0.02, sg * (W / 2 - 0.25))
        guarda(m, [g0, g1], "ferro", alt=1.0, passo=0.8, r=0.03, travessas=(0.3, 0.6))
    Q.bloco(-0.35, PAT, zd - 0.3, zd, -W / 2 + 0.12, W / 2 - 0.12, "betao")
    Q.bloco(-0.35, L, zd, zd + 0.05, -W / 2 + 0.36, W / 2 - 0.36, "tabuleiro")
    Q.bloco(-0.35, L, zd + 0.05, zd + 0.06, -0.62, 0.62, "passadeira")   # passadeira de lajes ao eixo
    MEDIDAS["ponte"] = {"comprimento": L, "tabuleiro": zd + 0.05, "arcos": len(vaos), "vaos": vaos, "nichos_por_lado": len(nichos)}


def _placa_furada(Q, pol, d0, d1, mat):
    """Placa do plano (s, z) com furos: faces trianguladas e bordos extrudidos."""
    tri = [t for t in shapely.constrained_delaunay_triangles(pol).geoms if t.area > 1e-6]
    for d, sg in ((d1, 1), (d0, -1)):
        for t in tri:
            cs = np.array(t.exterior.coords)[:3]
            if (area(cs) > 0) == (sg > 0):
                cs = cs[::-1]
            Q.m.face([Q.p(s, z, d) for s, z in cs], mat)
    for anel in [pol.exterior] + list(pol.interiors):
        co = np.array(anel.coords)
        for a, b in zip(co[:-1], co[1:]):
            Q.m.face([Q.p(*a, d0), Q.p(*b, d0), Q.p(*b, d1), Q.p(*a, d1)], mat)


def _arco_segmento(R, zc, s0, s1, k=8):
    return [(s, zc + math.sqrt(R * R - s * s)) for s in np.linspace(s0, s1, k)]


def porta_ponte(m):
    """Frontispício de cantaria à face do pano, vão aberto, frontão curvo cortado pelas duas fendas da levadiça e a
    guarita oitavada grande por cima (c33, c34)."""
    CC, z = "cantaria_clara", PONTE["deck"] + 0.05
    crista = PONTE["a"] - N_PORTA * 0.95
    Q = Quadro(m, crista, N_PORTA)
    D, DF = 0.95, -2.6
    zn, ent = z + 2.2, 14.53               # nascença do arco e topo das pilastras
    f0, f1, pil = 1.1, 1.45, 2.11          # as fendas da levadiça e o limite de fora das pilastras
    # corpo com o vão
    corpo = [(-pil, z - 1.2), (-VAO, z - 1.2), (-VAO, zn)]
    corpo += [(-VAO * math.cos(math.pi * k / 16), zn + VAO * math.sin(math.pi * k / 16)) for k in range(1, 16)]
    corpo += [(VAO, zn), (VAO, z - 1.2), (pil, z - 1.2), (pil, ent), (-pil, ent)]
    Q.placa(corpo, DF, D - 0.1, CC)
    Q.bloco(-VAO, VAO, z - 1.2, z - 0.02, DF, D - 0.1, CC)
    Q.arco_sz(0.0, VAO, VAO + 0.42, zn, D - 0.1, D - 0.02, CC, k=11, aduelas=True)
    # pilastras de fora
    for sg in (-1, 1):
        a, b = sorted((sg * f1, sg * pil))
        for k, zz in enumerate(np.arange(z - 0.6, ent - 0.05, 0.55)):
            Q.bloco(a + (0.0 if k % 2 else 0.03), b - (0.03 if k % 2 else 0.0), zz + 0.01, min(zz + 0.54, ent), D - 0.1, D + 0.12, CC)
    # friso e frontão curvo, em três partes separadas pelas fendas; a do meio está um palmo mais abaixo
    R, zc = 2.64, 13.32
    for s0, s1, f in ((-2.42, -f1, ent), (-f0, f0, ent - 0.13), (f1, 2.42, ent)):
        topo_f = 14.7 if f == ent else 14.67
        # cornija da base em dois ressaltos, o de cima 0,25 m à frente do tímpano
        Q.bloco(s0 + 0.06, s1 - 0.06, f, f + (topo_f - f) * 0.45, DF, D + 0.19, CC)
        Q.bloco(s0, s1, f + (topo_f - f) * 0.45, topo_f, DF, D + 0.36, CC)
        a, b = max(s0, -2.25), min(s1, 2.25)
        arco = [(s, max(v, topo_f + 0.001)) for s, v in _arco_segmento(R, zc, a, b)]
        Q.placa([(a, topo_f), (b, topo_f)] + arco[::-1], DF, D + 0.02, CC)
        # arquivolta em dois ressaltos: a de fora avança 0,34 m e a de dentro 0,18 m (c33)
        meio_a, dentro = [(s, max(v - 0.11, topo_f)) for s, v in arco], [(s, max(v - 0.22, topo_f)) for s, v in arco]
        Q.placa(arco + meio_a[::-1], D + 0.02, D + 0.36, CC)
        Q.placa(meio_a + dentro[::-1], D + 0.02, D + 0.2, CC)
        # fundo dos tímpanos, de pedra mais escura e rebocada: é o que faz ler o arco, o escudo e a coroa (c33)
        for u0, u1 in (((a + 0.06, b - 0.06),) if f != ent else ((a + 0.12, b - 0.06),) if s0 < 0 else ((a + 0.06, b - 0.12),)):
            cima = [(q, v - 0.24) for q, v in _arco_segmento(R, zc, u0, u1) if v - 0.24 > 14.80]
            if len(cima) > 1:
                Q.placa([(cima[0][0], 14.78), (cima[-1][0], 14.78)] + cima[::-1], D + 0.02, D + 0.035, "ocre_pedra")
    # armas coroadas ao centro e a cartela gasta à direita
    Q.escudo(0.0, 14.76, 0.52, 0.62, D + 0.02, D + 0.14, CC)
    Q.bloco(-0.36, 0.36, 15.42, 15.52, D + 0.02, D + 0.20, CC)
    for k in range(5):
        c0 = -0.29 + 0.145 * k     # pontas da coroa
        Q.placa([(c0 - 0.06, 15.52), (c0 + 0.06, 15.52), (c0 + 0.075, 15.66), (c0, 15.6), (c0 - 0.075, 15.66)], D + 0.02, D + 0.16, CC)
    # painel entre o frontão e a guarita, com molduras; e os plintos com as bolas de pedra
    zg, zo = 16.99, 17.95                   # base do pano da janela; onde começam os chanfros da guarita, por cima das fendas
    Q.bloco(-f0, f0, 15.4, zg, DF, D - 0.04, CC)
    for zz, h, sal in ((16.11, 0.2, 0.06), (16.33, 0.2, 0.12), (16.55, 0.21, 0.2)):
        Q.bloco(-f0, f0, zz, zz + h, DF, D + sal, CC)
    for sg in (-1, 1):
        a, b = sorted((sg * f1, sg * 2.35))
        Q.bloco(a, b, 15.0, 17.0, DF, D - 0.1, CC)
        for zz, h, sal in ((16.11, 0.16, 0.05), (16.28, 0.16, 0.12), (16.45, 0.17, 0.2)):
            Q.bloco(a, b, zz, zz + h, DF, D + sal, CC)
        c = Q.p(sg * 1.73, 0, D - 0.3)
        m.cilindro(c, 0.24, 17.0, 17.08, CC, k=12)
        m.cilindro(c, 0.2, 17.08, 17.4, CC, k=12, r1=0.12)
        m.esfera((c[0], c[1], 17.61), 0.25, CC, k=14)
        # a alvenaria do pano por trás do plinto e da bola
        a, b = sorted((sg * f1, sg * 2.3))
        Q.bloco(a, b, 16.9, 17.97, DF, -0.02, "merlao")
        # a fenda: fundo escuro recuado, do frontão à guarita, aberta em cima
        s0, s1 = sorted((sg * f0, sg * f1))
        Q.bloco(s0, s1, ent - 0.13, zo + 0.05, DF, 0.15, "sombra")
    # guarita oitavada: caixa de cantos chanfrados, com a frente à face do frontispício
    hw, hf = 2.22, 1.15
    d1, d0 = D - 0.02, D - 0.02 - 2 * hw
    cd = (d0 + d1) / 2
    plan = [(-hf, d1), (hf, d1), (hw, cd + hf), (hw, cd - hf), (hf, d0), (-hf, d0), (-hw, cd - hf), (-hw, cd + hf)]

    def anel(f, zz):
        return [Q.p(s * f, zz, cd + (d - cd) * f) for s, d in plan]

    def saliente(o, zz):
        """Anel da planta com as faces todas afastadas o (molduras de saliência constante)."""
        P2 = np.array(plan, float)
        F2 = desvio(P2, o, True)
        if np.abs(F2).max() < np.abs(P2).max():
            F2 = desvio(P2, -o, True)
        return [Q.p(s, zz, d) for s, d in F2]
    zt = 19.17                              # cornija
    m.coluna([anel(1.0, zo), anel(1.0, zt)], "guarita")
    Q.bloco(-f0, f0, zg, zo + 0.02, DF, D - 0.021, CC)       # pano da janela, entre as fendas
    c_ = Q.p(0, 0, cd)[:2]
    lados = list(zip(plan, plan[1:] + plan[:1]))
    for (sa, da), (sb, db) in lados:
        pa, pb = np.array(Q.p(sa, 0, da)[:2]), np.array(Q.p(sb, 0, db)[:2])
        meio, t = (pa + pb) / 2, unit(pb - pa)
        n = np.array([-t[1], t[0]])
        if n @ (meio - np.array(c_)) < 0:
            n = -n
        q = Quadro(m, meio, n)
        lg = float(np.linalg.norm(pb - pa)) / 2
        for sg in (-1, 1):
            a, b = sorted((sg * (lg - 0.24), sg * (lg + 0.02)))
            q.bloco(a, b, zo + 0.01, zt - 0.01, -0.05, 0.06, CC)
        q.bloco(-lg, lg, zo, zo + 0.12, -0.05, 0.05, CC)
        q.bloco(-lg, lg, zt - 0.25, zt, -0.05, 0.07, CC)
        if n @ N_PORTA > 0.9:   # janela da frente, de duas folhas, com moldura saliente
            j0, j1 = 17.73, 18.73
            q.bloco(-0.84, 0.84, zg + 0.2, zt - 0.25, -0.05, 0.03, CC)
            for a, b, za, zb in ((-0.77, -0.54, j0, j1), (0.54, 0.77, j0, j1), (-0.77, 0.77, j0 - 0.12, j0), (-0.82, 0.82, j1, j1 + 0.24)):
                q.bloco(a, b, za, zb, 0.0, 0.1, CC)
            q.bloco(-0.54, 0.54, j0, j1, 0.0, 0.036, "vidro")
            for st in (-0.5, 0.0, 0.5):     # duas folhas de 2 por 4 vidros
                q.bloco(st - 0.04, st + 0.04, j0, j1, 0.03, 0.06, "caixilho_vermelho")
            for st in (-0.25, 0.25):
                q.bloco(st - 0.013, st + 0.013, j0, j1, 0.03, 0.052, "caixilho_vermelho")
            for hz in (0.0, 0.24, 0.48, 0.72, 0.95):
                q.bloco(-0.54, 0.54, j0 + hz, j0 + hz + 0.04, 0.03, 0.055, "caixilho_vermelho")
    m.coluna([saliente(0.02, zt - 0.02), saliente(0.1, zt + 0.1), saliente(0.25, zt + 0.24), saliente(0.25, zt + 0.36), saliente(0.03, zt + 0.42)], CC)
    # cúpula: um palmo a prumo e depois a calota (o fecho a 22,1 m)
    dom = [anel(0.96, zt + 0.38)] + [anel(0.96 * math.cos(f), zt + 0.66 + 2.18 * math.sin(f)) for f in np.linspace(0, math.pi / 2 * 0.95, 11)]
    m.coluna(dom, "guarita_cupula")
    zp = dom[-1][0][2]
    m.cilindro(c_, 0.26, zp - 0.05, zp + 0.1, CC, k=12)
    m.cilindro(c_, 0.2, zp + 0.1, zp + 0.2, CC, k=12)
    m.cilindro(c_, 0.24, zp + 0.2, zp + 0.9, CC, k=12, r1=0.1)
    m.cilindro(c_, 0.14, zp + 0.9, zp + 0.94, CC, k=12)
    m.esfera((c_[0], c_[1], zp + 1.06), 0.14, CC, k=12)
    # passagem abobadada aberta até ao pátio, com as folhas de madeira encostadas
    comp = float((np.array(crista) + N_PORTA * D - SAIDA) @ N_PORTA)
    zs1 = float(cota_t(*(SAIDA - N_PORTA * 1.6))) + 0.03
    Qt = Quadro(m, crista, N_PORTA)
    Qt.tunel_aberto, Qt.tunel_zs1 = True, zs1
    Qt.tunel(VAO, z, zn, D - 0.1, comp - 0.1, "passagem", None, None)
    for sg in (-1, 1):
        a, b = sorted((sg * (VAO - 0.1), sg * (VAO - 0.02)))
        Qt.bloco(a, b, z, zn + 0.55, DF - 1.4, DF - 0.2, "madeira")
    # saída no muro branco: arco de aduelas
    n2 = unit(np.array([(_B - _A)[1], -(_B - _A)[0]]))
    Qs = Quadro(m, SAIDA, n2)
    topo = float(np.interp(SAIDA_S, [0, 23.2], [T.MUROS_DENTRO[0]["pts"][0][2], T.MUROS_DENTRO[0]["pts"][1][2]]))
    zns = zs1 + 2.3
    Qs.pano_vao(-SAIDA_MEIA, SAIDA_MEIA, zs1 - 1.2, topo, -0.7, 0.0, "cal", VAO, zs1, zns)
    Qs.bloco(-SAIDA_MEIA, SAIDA_MEIA, topo, topo + 0.13, -0.74, 0.06, "capa_ponte")
    Qs.arco_sz(0.0, VAO, VAO + 0.42, zns, 0.0, 0.07, CC, k=11, aduelas=True)
    for sg in (-1, 1):
        a, b = sorted((sg * VAO, sg * (VAO + 0.42)))
        Qs.bloco(a, b, zs1 - 0.2, zns, 0.0, 0.07, CC)
    # três mastros finos, no adarve, à esquerda de quem chega
    for ds in (3.9, 5.0, 6.1):
        p = Q.p(-ds, 0, -2.6) if (Q.t @ np.array([1.0, 0])) < 0 else Q.p(ds, 0, -2.6)
        g = float(cota_t(p[0], p[1]))
        m.cilindro(p, 0.055, g - 0.2, 23.4, "aluminio", k=6, r1=0.035)
    MEDIDAS["porta"] = {"soleira": round(z, 2), "vao": 2 * VAO, "fecho": round(zn + VAO - z, 2), "largura": 4.48, "topo_muralha": 18.4,
                        "guarita_topo": round(zp + 1.2, 2), "passagem": round(comp, 1), "saida": [round(float(v), 1) for v in SAIDA]}


def tampa_do_corredor(m):
    """O chão do adarve por cima da passagem (o terreno abre-se aqui para a passagem ficar livre)."""
    pol = corredor(0.05)
    c = np.array(pol.exterior.coords)[:4]
    a, b, c2, d = c
    n = 14
    esq = [a + (d - a) * k / n for k in range(n + 1)]
    dta = [b + (c2 - b) * k / n for k in range(n + 1)]
    zc = [max(float(cota_t(*((p + q) / 2))), 0) for p, q in zip(esq, dta)]
    for k in range(1, n + 1):       # à saída o terreno cai para o pátio: a tampa segue de nível até às costas do muro
        if zc[k] < zc[k - 1] - 1.2:
            zc[k] = zc[k - 1]
    crista = PONTE["a"] - N_PORTA * 0.95
    for k in range(n):
        meio = (esq[k] + dta[k] + esq[k + 1] + dta[k + 1]) / 4
        if (meio - crista) @ N_PORTA > -2.5 or (meio - SAIDA) @ N_PORTA < 0.75:
            continue
        g = [(*esq[k], zc[k]), (*dta[k], zc[k]), (*dta[k + 1], zc[k + 1]), (*esq[k + 1], zc[k + 1])]
        m.coluna([[(x, y, z - 0.25) for x, y, z in g], [(x, y, z + 0.01) for x, y, z in g]], "lajes_adarve")


def tunel_agua(m):
    """O túnel da água do mar entre a baía e o fosso: abóbada de berço em alvenaria (só a face de dentro, que se vê
    pelas bocas), a água lá dentro à cota do mar e, em cada boca, um paramento de alvenaria com o arco de aduelas
    (fotografias). """
    w, zn, zf_ = TUNEL["largura"], TUNEL["nascenca"], TUNEL["fundo"]
    r = w / 2
    eixo = densificar(TUNEL["eixo"], 1.0)
    k = 12
    # perfil de dentro: (afastamento lateral, cota), do fundo de um lado ao fundo do outro, pela abóbada
    perf = [(-r, zf_), (-r, zn)] + [(-r * math.cos(math.pi * i / k), zn + r * math.sin(math.pi * i / k)) for i in range(1, k)] \
        + [(r, zn), (r, zf_)]
    n_ = len(eixo)
    tang = np.array([unit(eixo[min(i + 1, n_ - 1)] - eixo[max(i - 1, 0)]) for i in range(n_)])
    lado = np.column_stack([-tang[:, 1], tang[:, 0]])
    anel = [[(*(eixo[i] + lado[i] * o), z) for o, z in perf] for i in range(n_)]
    for i in range(n_ - 1):
        c_ax = np.array([*(eixo[i] + eixo[i + 1]) / 2, zn])
        for j in range(len(perf) - 1):
            f_ = [anel[i][j], anel[i + 1][j], anel[i + 1][j + 1], anel[i][j + 1]]
            P_ = np.array(f_)
            nn = np.cross(P_[1] - P_[0], P_[3] - P_[0])
            if nn @ (c_ax - P_.mean(0)) < 0:
                f_ = f_[::-1]
            m.face(f_, "muralha")
    # a água dentro do túnel
    for i in range(n_ - 1):
        q_ = [eixo[i] - lado[i] * r, eixo[i + 1] - lado[i + 1] * r, eixo[i + 1] + lado[i + 1] * r, eixo[i] + lado[i] * r]
        if area(np.array(q_)) < 0:
            q_ = q_[::-1]
        m.face([(*p, NIVEL - 0.03) for p in q_], "agua_tunel")
    # bocas: paramento com o vão em arco (furado), aduelas e pés-direitos de cantaria
    for b, n, comp, topo in TUNEL["bocas"]:
        Q = Quadro(m, b, n)
        largo, z_alto = r + 2.2, (topo or TUNEL["paramento"])
        # paramento à volta do arco, na face d = 0, virado para fora (normal n)
        arco = [(r * math.cos(math.pi * i / k), zn + r * math.sin(math.pi * i / k)) for i in range(k + 1)]  # de s=+r a s=-r
        pecas = [[(r, zf_), (largo, zf_), (largo, z_alto), (r + 0.0, zn)],
                 [(-largo, zf_), (-r, zf_), (-r, zn), (-largo, z_alto)]]
        for (sa, za), (sb, zb) in zip(arco[:-1], arco[1:]):
            pecas.append([(sa, za), (sb, zb), (sb, z_alto), (sa, z_alto)])
        pecas.append([(r, zn), (largo, z_alto), (r, z_alto)])
        pecas.append([(-largo, z_alto), (-r, zn), (-r, z_alto)])
        for pc in pecas:
            P_ = [Q.p(s_, z_, 0.0) for s_, z_ in pc]
            A_ = np.array(P_)
            nn = np.cross(A_[1] - A_[0], A_[2] - A_[0])
            if nn[:2] @ n < 0:
                P_ = P_[::-1]
            m.face(P_, "muralha")
        # o paramento entra 1,5 m pelo terreno dos lados e por cima (sem frestas para o escuro de dentro)
        for sg in (-1, 1):
            if any(cota_t(*Q.p(sg * (largo + a), 0, d)[:2]) < z_alto for a in (0.0, 0.75, 1.5) for d in (0.0, -2.5)):
                Q.bloco(sg * largo, sg * (largo + 1.5), zf_, z_alto, -2.5, 0.0, "muralha")
        Q.bloco(-largo - 1.5, largo + 1.5, z_alto, z_alto + 0.8, -2.5, 0.0, "muralha")
        # arco de aduelas e pés-direitos
        Q.arco_sz(0.0, r, r + 0.5, zn, 0.0, 0.18, "cunhal", k=13, aduelas=True)
        for sg in (-1, 1):
            s0, s1 = sorted((sg * r, sg * (r + 0.5)))
            Q.bloco(s0, s1, zf_ + 0.6, zn, 0.0, 0.18, "cunhal")
    # modilhões por cima da boca da baía (c51)
    b, n = TUNEL["bocas"][0][:2]
    Q = Quadro(m, b, n)
    for i in range(13):
        c = -5.4 + 0.9 * i
        Q.bloco(c - 0.16, c + 0.16, TUNEL["paramento"] + 0.55, TUNEL["paramento"] + 0.95, -0.2, 0.55, "cunhal")
        Q.bloco(c - 0.16, c + 0.16, TUNEL["paramento"] + 0.25, TUNEL["paramento"] + 0.55, -0.2, 0.28, "cunhal")
    Q.bloco(-5.7, 5.7, TUNEL["paramento"] + 0.95, TUNEL["paramento"] + 1.25, -0.9, 0.62, "cunhal")
    MEDIDAS["tunel"] = {"comprimento": float(np.sum(np.linalg.norm(np.diff(TUNEL["eixo"], axis=0), axis=1))),
                        "largura": w, "fecho": TUNEL["fecho"], "agua": NIVEL}


def construir():
    m = Malha()
    ponte_arcos(m)
    m.objeto("Ponte", "ponte", "Ponte", uv=3.0)
    m = Malha()
    porta_ponte(m)
    m.objeto("Porta_ponte", "porta", "Portas", uv=3.0)
    m = Malha()
    tampa_do_corredor(m)
    m.objeto("Porta_ponte_adarve", "porta", "Portas", uv=6.0)
    m = Malha()
    tunel_agua(m)
    m.objeto("Tunel_agua", "tunel", "Ponte", uv=4.0)
