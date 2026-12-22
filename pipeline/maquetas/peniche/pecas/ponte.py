"""Peniche: a ponte de arcos, a porta da ponte com a guarita e a passagem até ao pátio, e o túnel da água.

A porta fica no pano norte e é perpendicular a ele (o eixo da ponte medido no MDS). Alturas e larguras do frontispício
tiradas da fotografia de frente (c33), com o vão de 2,3 m e a soleira a 10,75 m como escala, e conferidas com o MDS.
"""
import math

import numpy as np
import shapely

from kit.arquitetura import Quadro, guarda

from . import tracado as T
from .base import MEDIDAS, NIVEL, Malha, area, densificar, unit
from .terreno import PONTE, TUNEL, cota_t

N_PORTA = unit(PONTE["b"] - PONTE["a"])        # normal do pano, para o campo
SAIDA_S, SAIDA_MEIA = 3.15, 1.75               # onde a passagem sai no muro branco do adarve
_A, _B = np.array(T.MUROS_DENTRO[0]["pts"][0][:2]), np.array(T.MUROS_DENTRO[0]["pts"][1][:2])
SAIDA = _A + unit(_B - _A) * SAIDA_S
VAO = 1.15                                     # meia largura do vão da porta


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
    """Ponte de quatro arcos desiguais, rebocada a branco-creme, com guardas cheias e capa de pedra; junto à porta,
    um tabuleiro direito de 2,2 m com guardas de ferro (o sítio da antiga levadiça)."""
    A, B, zd, W = PONTE["a"], PONTE["b"], PONTE["deck"], PONTE["largura"]
    u = unit(B - A)
    L = float(np.linalg.norm(B - A))
    Q = Quadro(m, A, np.array([-u[1], u[0]]))      # s ao longo da ponte, d para um dos lados
    if (Q.t @ u) < 0:
        Q = Quadro(m, A, np.array([u[1], -u[0]]))
    PAT = 2.3
    vaos, pilares, fechos = [3.6, 4.8, 6.4, 5.0], [1.8, 2.4, 1.8], [9.6, 9.4, 8.9, 8.9]
    arcos, s = [], PAT + 0.9
    for k, v in enumerate(vaos):
        arcos.append((s, s + v, fechos[k]))
        s += v + (pilares[k] if k < 3 else 0)
    z0 = -1.6
    sil = [(PAT, z0), (PAT, zd), (L, zd), (L, z0)]
    for a_, b_, fe in reversed(arcos):
        r_ = (b_ - a_) / 2
        zn = fe - r_
        sil += [(b_, z0), (b_, zn)]
        sil += [((a_ + b_) / 2 + r_ * math.cos(math.pi * k / 16), zn + r_ * math.sin(math.pi * k / 16)) for k in range(1, 16)]
        sil += [(a_, zn), (a_, z0)]
    # nichos: abertos no pegão, com 0,45 m de fundo (dois sobrepostos no do meio, um no do lado da porta)
    p12, p23 = (arcos[0][1] + arcos[1][0]) / 2, (arcos[1][1] + arcos[2][0]) / 2
    nichos = [(p12, 0.6, 8.0, 9.2), (p12, 0.6, 5.9, 7.5), (p23, 0.84, 7.5, 9.05), (p23, 0.84, 3.6, 6.9)]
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
    Q.bloco(-0.35, L, zd + 0.05, zd + 0.06, -0.62, 0.62, "cantaria_clara")   # passadeira de lajes ao eixo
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
    zn, ent = z + 2.3, z + 4.0             # nascença do arco e topo das pilastras
    f0, f1 = 1.15, 1.5                     # as fendas da levadiça
    # corpo com o vão
    corpo = [(-2.24, z - 1.2), (-VAO, z - 1.2), (-VAO, zn)]
    corpo += [(-VAO * math.cos(math.pi * k / 16), zn + VAO * math.sin(math.pi * k / 16)) for k in range(1, 16)]
    corpo += [(VAO, zn), (VAO, z - 1.2), (2.24, z - 1.2), (2.24, ent), (-2.24, ent)]
    Q.placa(corpo, DF, D - 0.1, CC)
    Q.bloco(-VAO, VAO, z - 1.2, z - 0.02, DF, D - 0.1, CC)
    Q.arco_sz(0.0, VAO, VAO + 0.5, zn, D - 0.1, D - 0.02, CC, k=11, aduelas=True)
    # pilastras de fora
    for sg in (-1, 1):
        a, b = sorted((sg * f1, sg * 2.24))
        for k, zz in enumerate(np.arange(z - 0.6, ent - 0.05, 0.56)):
            Q.bloco(a + (0.0 if k % 2 else 0.03), b - (0.03 if k % 2 else 0.0), zz + 0.01, min(zz + 0.55, ent), D - 0.1, D + 0.12, CC)
    # friso e frontão curvo, em três partes separadas pelas fendas
    R, meia, alt = 2.95, 2.5, 1.38
    zc = ent + 0.15 + alt - R
    for s0, s1 in ((-2.55, -f1), (-f0, f0), (f1, 2.55)):
        Q.bloco(s0, s1, ent, ent + 0.15, DF, D + 0.26, CC)
        a, b = max(s0, -meia + 0.02), min(s1, meia - 0.02)
        arco = _arco_segmento(R, zc, a, b)
        arco = [(s, max(v, ent + 0.151)) for s, v in arco]
        Q.placa([(a, ent + 0.15), (b, ent + 0.15)] + arco[::-1], DF, D + 0.02, CC)
        dentro = [(s, max(v - 0.2, ent + 0.15)) for s, v in arco]
        Q.placa(arco + dentro[::-1], D + 0.02, D + 0.24, CC)
    Q.escudo(-0.02, ent + 0.3, 0.52, 0.62, D + 0.02, D + 0.14, CC)
    Q.bloco(0.3, 0.92, ent + 0.35, ent + 0.98, D + 0.02, D + 0.05, CC)
    # painel entre o frontão e a guarita, com molduras; e os plintos com as bolas de pedra
    zg = z + 6.4                            # base da guarita
    Q.bloco(-f0, f0, ent + 0.6, zg, DF, D - 0.04, CC)
    for zz, sal in ((z + 5.62, 0.06), (z + 5.86, 0.12), (z + 6.16, 0.2)):
        Q.bloco(-f0, f0, zz, zz + 0.2, DF, D + sal, CC)
    for sg in (-1, 1):
        a, b = sorted((sg * f1, sg * 2.45))
        Q.bloco(a, b, ent + 0.6, z + 6.3, DF, D - 0.1, CC)
        for zz, sal in ((z + 5.5, 0.05), (z + 5.75, 0.14), (z + 6.02, 0.2)):
            Q.bloco(a, b, zz, zz + 0.2, DF, D + sal, CC)
        c = Q.p(sg * 1.8, 0, D - 0.2)
        m.cilindro(c, 0.2, z + 6.3, z + 6.55, CC, k=10, r1=0.12)
        m.esfera((c[0], c[1], z + 6.8), 0.27, CC, k=12)
        # a fenda: fundo escuro recuado, do frontão à guarita, aberta em cima
        s0, s1 = sorted((sg * f0, sg * f1))
        Q.bloco(s0, s1, ent + 0.0, z + 7.6, DF, 0.15, "sombra")
    # guarita oitavada: caixa de cantos chanfrados, com a frente à face do frontispício
    hw, hf = 2.2, 1.27
    d1, d0 = D - 0.02, D - 0.02 - 2 * hw
    cd = (d0 + d1) / 2
    plan = [(-hf, d1), (hf, d1), (hw, cd + hf), (hw, cd - hf), (hf, d0), (-hf, d0), (-hw, cd - hf), (-hw, cd + hf)]

    def anel(f, zz):
        return [Q.p(s * f, zz, cd + (d - cd) * f) for s, d in plan]
    zt = z + 8.8                            # cornija (19,6 m)
    m.coluna([anel(1.0, zg), anel(1.0, zt)], "guarita")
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
            q.bloco(a, b, zg + 0.01, zt - 0.01, -0.05, 0.06, CC)
        q.bloco(-lg, lg, zg, zg + 0.3, -0.05, 0.08, CC)
        q.bloco(-lg, lg, zt - 0.25, zt, -0.05, 0.07, CC)
        if n @ N_PORTA > 0.9:   # janela da frente, de duas folhas, com moldura saliente
            j0, j1 = z + 7.2, z + 8.25
            q.bloco(-0.86, 0.86, zg + 0.3, zt - 0.25, -0.05, 0.03, CC)
            for a, b, za, zb in ((-0.74, -0.54, j0, j1), (0.54, 0.74, j0, j1), (-0.74, 0.74, j0 - 0.2, j0), (-0.74, 0.74, j1, j1 + 0.2)):
                q.bloco(a, b, za, zb, 0.0, 0.1, CC)
            q.bloco(-0.54, 0.54, j0, j1, 0.0, 0.036, "vidro")
            for st in (-0.51, 0.0, 0.51):
                q.bloco(st - 0.03, st + 0.03, j0, j1, 0.03, 0.06, "caixilho_vermelho")
            for hz in (0.0, 0.26, 0.52, 0.78, 1.0):
                q.bloco(-0.54, 0.54, j0 + hz, j0 + hz + 0.04, 0.03, 0.055, "caixilho_vermelho")
    m.coluna([anel(1.01, zt - 0.02), anel(1.07, zt + 0.1), anel(1.14, zt + 0.24), anel(1.14, zt + 0.36), anel(0.98, zt + 0.4)], CC)
    dom = [anel(0.96 * math.cos(f), zt + 0.38 + 1.72 * math.sin(f)) for f in np.linspace(0, math.pi / 2 * 0.95, 9)]
    m.coluna(dom, "guarita_cupula")
    zp = dom[-1][0][2]
    m.cilindro(c_, 0.24, zp - 0.05, zp + 0.12, CC, k=10)
    m.cilindro(c_, 0.2, zp + 0.12, zp + 0.8, CC, k=10, r1=0.09)
    m.esfera((c_[0], c_[1], zp + 0.95), 0.16, CC, k=10)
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
                        "guarita_topo": round(zp + 1.11, 2), "passagem": round(comp, 1), "saida": [round(float(v), 1) for v in SAIDA]}


def tampa_do_corredor(m):
    """O chão do adarve por cima da passagem (o terreno abre-se aqui para a passagem ficar livre)."""
    pol = corredor(0.05)
    c = np.array(pol.exterior.coords)[:4]
    a, b, c2, d = c
    n = 14
    esq = [a + (d - a) * k / n for k in range(n + 1)]
    dta = [b + (c2 - b) * k / n for k in range(n + 1)]
    zc = [max(float(cota_t(*((p + q) / 2))), 0) for p, q in zip(esq, dta)]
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
