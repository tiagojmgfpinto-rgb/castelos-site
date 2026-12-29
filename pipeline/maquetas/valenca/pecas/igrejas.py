"""Igrejas da Fortaleza de Valença (0.9): Santo Estêvão, Santa Maria dos Anjos, Misericórdia, Bom Jesus, capela do
Senhor do Encontro e estátua de São Teotónio.

Integração no construir.py (depois de haver cena e terreno):

    from pecas.igrejas import igrejas
    r = igrejas(dict(cota=lambda x, y: cota_t(x, y) + ZREF, zref=ZREF, pai=GRUPOS["Igrejas"], pai_estatua=GRUPOS["Estatua"]))
    EVITAR += [np.array(p) for p in r["plantas"]]      # onde não vão casas nem árvores
    MEDIDAS.update(r["medidas"]); MEDIDAS["ancoras"].update(r["ancoras"])
    # r["lajeados"]: polígonos (x, y) do lajeado dos adros, para o chão por classes

- cota(x, y): altitude do terreno desenhado (fica no contrato; todas as peças têm as cotas da nuvem);
- zref: altitude que na cena vale z = 0;
- pai, pai_estatua: objetos-mãe (ou None);
- so: lista de nomes de elementos, para construir só alguns ("igreja_estevao", ...).

O módulo cria os seus materiais (prefixo `igr_`, um por elemento arquitetónico) e um objeto por igreja, com
`elemento` igual ao da 0.7. As peças trazem as normais certas: não lhes correr recalc_face_normals.

De onde vêm as medidas: planta, orientação e cotas da nuvem de pontos do LiDAR de 2025 (planos dos telhados com 3 cm
de desvio-padrão); vãos, molduras e remates das fotografias, retificadas no plano de cada fachada com câmaras
resolvidas sobre pontos da nuvem (r2_b, r2_c, r2_d, igreja_romanica_*, igreja_rosacea, igreja_lateral_relevo e o drone
topo-vila-para-N). A capela do Senhor do Encontro e a estátua (0.9) vêm das fotografias enviadas pelo Tiago. Todas as igrejas usam um referencial Q (ver solidos.py): s para a esquerda de quem olha para a
fachada (norte, nas viradas a poente), z a altitude, d para fora da fachada.
"""
import hashlib
import math
import os

import bpy
import numpy as np
import shapely
from shapely.geometry import Polygon

from .solidos import PI, Obra, Q, arco, ret

# materiais
CAN, GRA, GRE, CAL, CALV, TEL, TEC, MAV, MAA, MAE, FER, FEV, BRO, VID, SOM, MUR, LAJ, REL, CXL, GRV, CHU, GRT, GRM, BRE, GCI, GCL, PED, MAP, TES, BRV = (
    "igr_cantaria", "igr_granito_anjos", "igr_granito_escuro", "igr_cal", "igr_cal_velha", "igr_telha", "igr_telha_cinza",
    "igr_madeira_verde", "igr_madeira_azul", "igr_madeira_escura", "igr_ferro", "igr_ferro_verde", "igr_bronze",
    "igr_vidro", "igr_sombra", "igr_muro_adro", "igr_laje", "igr_relevo", "igr_caixilho", "igr_granito_cal", "igr_chumbo", "igr_granito_torre", "igr_granito_miser", "igr_bronze_estatua",
    "igr_granito_cinza", "igr_granito_liso", "igr_pedestal", "igr_porta_capela", "igr_telha_sombra", "igr_bronze_vara")
# metros por imagem de cada material com textura
ESCALA = {CAN: 4.0, GRA: 4.0, GRE: 4.0, CAL: 3.0, CALV: 4.0, TEL: 3.0, TEC: 3.0, MUR: 4.0, LAJ: 4.0, GRV: 4.0, GRT: 4.0, GRM: 4.0, GCI: 4.0, GCL: 2.5}
# cor de cada material (sRGB), acertada na vitrina com a luz do visor
CORES = {
    CAN: (0.73, 0.63, 0.45), GRA: (0.47, 0.44, 0.38), GRE: (0.63, 0.55, 0.41), CAL: (1.0, 0.99, 0.96), CALV: (0.96, 0.95, 0.91), GRV: (0.55, 0.54, 0.51),
    TEL: (0.64, 0.41, 0.28), TEC: (0.45, 0.43, 0.41), MAV: (0.15, 0.24, 0.20), MAA: (0.13, 0.155, 0.175), MAE: (0.18, 0.14, 0.11), FER: (0.13, 0.14, 0.15),
    FEV: (0.17, 0.30, 0.26), BRO: (0.25, 0.36, 0.32), VID: (0.33, 0.35, 0.38), SOM: (0.05, 0.05, 0.05), MUR: (0.50, 0.46, 0.40), LAJ: (0.74, 0.70, 0.63),
    REL: (0.66, 0.60, 0.52), CXL: (0.86, 0.85, 0.82), CHU: (0.55, 0.56, 0.56),
    GRT: (0.74, 0.65, 0.49), GRM: (0.50, 0.46, 0.40), BRE: (0.27, 0.27, 0.265),
    GCI: (0.60, 0.592, 0.56), GCL: (0.58, 0.57, 0.545), PED: (0.62, 0.565, 0.47), MAP: (0.15, 0.285, 0.23), TES: (0.30, 0.17, 0.11), BRV: (0.27, 0.31, 0.29)}


# ================================================================ peças comuns


def frame(m, ox, oy, az, s0=0.0):
    """Referencial de uma fachada com a normal no azimute az (graus) e a origem em (ox, oy), deslocada s0 ao longo dela."""
    a = math.radians(az)
    n = np.array([math.sin(a), math.cos(a)])
    t = np.array([n[1], -n[0]])
    return Q(m, np.array([ox, oy]) + t * s0, t, n)


def telhado(q, d0, d1, linha, mat=TEL, esp=0.13, cume=True):
    """Telhado de águas segundo a linha (s, z) da face de cima, de d0 a d1, com a espessura do beirado e a cumeeira."""
    q.placa(list(linha) + [(s, z - esp) for s, z in reversed(linha)], d0, d1, mat, tras=True)
    if cume:
        s, z = max(linha, key=lambda p: p[1])
        q.placa([(s - 0.15, z - 0.05), (s + 0.15, z - 0.05), (s + 0.08, z + 0.09), (s - 0.08, z + 0.09)], d0, d1, mat, tras=True)


def cornija(q, s0, s1, z0, z1, sal, mat=CAN, d=0.0, niveis=3, sem=""):
    """Cornija direita em ressaltos, de z0 a z1, com a saliência sal em cima."""
    pts = [(d - 0.05, z0)]
    for i in range(niveis):
        x = sal * (i + 1) / niveis
        za, zb = z0 + (z1 - z0) * i / niveis, z0 + (z1 - z0) * (i + 1) / niveis
        pts += [(d + x, za + (0.0 if i == 0 else 0.0)), (d + x, zb)]
    pts += [(d - 0.05, z1)]
    q.perfil(pts, s0, s1, mat, sem=sem)


def cachorros(q, posicoes, z, mat, d=0.0, w=0.22, h=0.32, sal=0.30):
    """Modilhões em quarto de cana sob uma cornija; posicoes = lista de s, ou de (s, z)."""
    for p in posicoes:
        s, zz = p if np.ndim(p) else (p, z)
        q.perfil([(d - 0.04, zz - h), (d + sal * 0.45, zz - h), (d + sal, zz - h * 0.45), (d + sal, zz), (d - 0.04, zz)],
                 s - w / 2, s + w / 2, mat)


def cruz(q, s, z, d, alt, mat=CAN, esp=0.16, braco=None, flor=False):
    """Cruz latina de pedra (ou ferro), com as pontas alargadas se flor."""
    b = braco or alt * 0.32
    zb = z + alt * 0.70
    q.caixa(s - esp / 2, s + esp / 2, z - 0.03, z + alt, d - esp / 2, d + esp / 2, mat)
    for sg in (-1, 1):
        q.caixa(*sorted((s + sg * (esp / 2 - 0.01), s + sg * b)), zb - esp / 2, zb + esp / 2, d - esp / 2 + 0.01, d + esp / 2 - 0.01, mat)
    if flor:
        e = esp * 0.75
        for ss, zz in ((s - b, zb), (s + b, zb), (s, z + alt)):
            q.caixa(ss - e, ss + e, zz - e, zz + e, d - e * 0.8, d + e * 0.8, mat)


def pinaculo_vaso(q, s, d, z, alt, mat=CAN, base=0.36):
    """Pináculo barroco de Santo Estêvão: plinto, vaso, gola, disco e bola (r2_b)."""
    zp = z + alt * 0.30
    q.quadrado(s, d, [(base, base, z - 0.05), (base, base, z + alt * 0.05), (base * 0.8, base * 0.8, z + alt * 0.08),
                      (base * 0.72, base * 0.72, zp - 0.05), (base * 0.8, base * 0.8, zp)], mat)
    r, a = base * 0.72, alt * 0.70
    q.torneado(s, d, [(r * v, zp - 0.02 + a * u) for v, u in ((0.55, 0), (0.95, 0.08), (1.0, 0.18), (0.78, 0.30), (0.45, 0.42), (0.30, 0.56),
                      (0.72, 0.62), (0.72, 0.68), (0.30, 0.72), (0.25, 0.79), (0.48, 0.87), (0.40, 0.95), (0, 1.0))], mat, k=10)


def bola_plinto(q, s, d, z, r, mat=CAN, lado=0.36, hp=0.65):
    """Bola sobre plinto moldurado (Bom Jesus)."""
    q.quadrado(s, d, [(lado, lado, z - 0.3), (lado, lado, z + hp * 0.65), (lado * 1.45, lado * 1.45, z + hp * 0.82), (lado * 1.45, lado * 1.45, z + hp)], mat)
    q.torneado(s, d, [(r * 0.55, z + hp - 0.03), (r * 0.45, z + hp + 0.1), (r * 0.62, z + hp + 0.16)], mat, k=10)
    q.esfera(s, z + hp + 0.12 + r, d, r, mat, k=12)


def base_pilastra(q, s, d, hs, hd, z, mat=CAN, h=1.0):
    """Pedestal e base ática de uma pilastra (hs, hd: meias dimensões do fuste)."""
    q.quadrado(s, d, [(hs + 0.20, hd + 0.20, z - 1.5), (hs + 0.20, hd + 0.20, z + h * 0.50), (hs + 0.14, hd + 0.14, z + h * 0.56),
                      (hs + 0.14, hd + 0.14, z + h * 0.70), (hs + 0.07, hd + 0.07, z + h * 0.76), (hs + 0.10, hd + 0.10, z + h * 0.84),
                      (hs + 0.03, hd + 0.03, z + h * 0.92), (hs - 0.01, hd - 0.01, z + h)], mat, topo=False)


def capitel_simples(q, s, d, hs, hd, z0, z1, mat=CAN):
    h = z1 - z0
    q.quadrado(s, d, [(hs - 0.01, hd - 0.01, z0 - 0.02), (hs + 0.05, hd + 0.05, z0 + h * 0.12), (hs + 0.05, hd + 0.05, z0 + h * 0.35),
                      (hs + 0.10, hd + 0.10, z0 + h * 0.6), (hs + 0.15, hd + 0.15, z0 + h * 0.72), (hs + 0.15, hd + 0.15, z1)], mat, base=True)


def voluta(q, s, z, r, d0, d1, mat=CAN, k=12):
    """Enrolamento visto de frente: aro, sulco e botão."""
    c = lambda x: [(s + x * math.cos(2 * PI * i / k), z + x * math.sin(2 * PI * i / k)) for i in range(k)]  # noqa: E731
    q.placa(c(r), d0, d1, mat, furos=[c(r * 0.68)])
    q.placa(c(r * 0.70), d0, d1 - 0.05, mat)
    q.placa(c(r * 0.32), d1 - 0.06, d1 + 0.01, mat)


def capitel_volutas(q, s, hw, z0, z1, d, prof, mat=CAN):
    """Capitel das pilastras gigantes de Santo Estêvão (r2_b): campânula canelada, ordem de folhas, duas volutas com
    florão ao meio e ábaco."""
    h = z1 - z0
    q.quadrado(s, d - prof / 2, [(hw - 0.01, prof / 2 - 0.01, z0 - 0.02), (hw + 0.05, prof / 2 + 0.05, z0 + 0.03), (hw + 0.05, prof / 2 + 0.05, z0 + 0.09),
                                 (hw, prof / 2, z0 + 0.12), (hw + 0.02, prof / 2 + 0.03, z0 + h * 0.45), (hw + 0.12, prof / 2 + 0.10, z1 - 0.13),
                                 (hw + 0.24, prof / 2 + 0.20, z1 - 0.12), (hw + 0.24, prof / 2 + 0.20, z1)], mat, topo=False)
    for sg in (-1, 1):
        voluta(q, s + sg * hw * 0.78, z0 + h * 0.66, h * 0.185, d - 0.02, d + 0.19, mat)
        # voluta de canto, na face lateral
        voluta(q.lado(s + sg * hw, sg), d - prof * 0.35, z0 + h * 0.66, h * 0.17, 0.0, 0.17, mat, k=10)
    n = 5
    for i in range(n):  # folhas
        ss = s + hw * 1.7 * ((i + 0.5) / n - 0.5) * 1.05
        w = hw * 0.17
        q.placa([(ss - w, z0 + h * 0.36), (ss + w, z0 + h * 0.36), (ss + w * 0.9, z0 + h * 0.50), (ss, z0 + h * 0.56), (ss - w * 0.9, z0 + h * 0.50)],
                d - 0.02, d + 0.14, mat)
    q.placa([(s - 0.09, z0 + h * 0.62), (s, z0 + h * 0.52), (s + 0.09, z0 + h * 0.62), (s + 0.07, z1 - 0.10), (s, z1 + 0.02), (s - 0.07, z1 - 0.10)],
            d - 0.02, d + 0.24, mat)


def janela(q, sc, w, z0, zn, flecha=0.0, mold=0.2, d=0.0, prof=0.35, mat=CAN, fundo=VID, sal=0.06, grade=None, orelha=0.0, k=8):
    """Vão de janela (dict para `pano`) e as peças à volta dele: moldura saliente (com orelhas se orelha > 0) e grade.
    A moldura é um aro à volta do vão, a ombreira tem a profundidade prof."""
    dentro = arco(sc, w, z0, zn, flecha, k)
    a = w / 2 + mold
    zt = zn + mold
    if flecha > 0:
        fora = [(sc - a, z0 - mold), (sc + a, z0 - mold)]
        topo = arco(sc, w + 2 * mold - (0.10 if orelha else 0.0), z0, zt - 0.02, flecha, k)[2:]
        fora += ([(sc + a + orelha, zt - 0.16), (sc + a + orelha, zt - 0.02)] if orelha else []) + topo
        fora += [(sc - a - orelha, zt - 0.02), (sc - a - orelha, zt - 0.16)] if orelha else []
        if orelha:
            fora.insert(2, (sc + a, zt - 0.16))
            fora.append((sc - a, zt - 0.16))
    else:
        fora = ret(sc - a, sc + a, z0 - mold, zt)
    if mold > 0.01:
        q.moldura(dentro, fora, d - 0.03, d + sal, mat)
    if grade:
        ns, nz, mg = grade
        f = (lambda s: zn + flecha * math.sqrt(max(0.0, 1 - ((s - sc) / (w / 2)) ** 2))) if flecha > 0 else None
        q.grade(sc - w / 2, sc + w / 2, z0, zn, d - 0.10, ns, nz, mg, topo=f)
    return dict(poly=dentro, prof=prof, fundo=fundo, lado=mat)


def folhas(q, s0, s1, z0, z1, d, mat, linhas=3, colunas=2, n=2):
    """Folhas de porta almofadadas, no fundo de um vão (à frente do plano d)."""
    w = (s1 - s0) / n
    for i in range(n):
        a, b = s0 + i * w + 0.012, s0 + (i + 1) * w - 0.012
        q.caixa(a, b, z0, z1, d, d + 0.05, mat, sem="tb")
        h = (z1 - z0) / linhas
        for j in range(linhas):
            q.caixa(a + 0.12, b - 0.12, z0 + j * h + 0.12, z0 + (j + 1) * h - 0.10, d + 0.045, d + 0.08, mat, sem="t")


def sino(q, s, d, z, r, mat=BRO):
    """Sino de bronze com boca, bojo e cabeça; z é a boca."""
    q.torneado(s, d, [(r * v, z + r * u) for v, u in ((0.86, 0.02), (1.0, 0), (0.86, 0.28), (0.66, 0.8), (0.58, 1.25), (0.45, 1.5), (0, 1.58))], mat, k=14)
    q.torneado(s, d, [(r * 0.86, z + 0.02), (0, z + r * 0.9)], SOM, k=14)
    q.torneado(s, d, [(0.02, z - 0.06), (0.05, z - 0.02), (0.03, z + 0.05), (0, z + 0.2)], FER, k=6)


def cabecalho(q, s, d, z, w, h, vao, mat=MAE):
    """Cabeçalho (contrapeso) recortado de madeira por cima do sino e o eixo que assenta nas ombreiras."""
    f = [(-0.5, 0), (0.5, 0), (0.5, 0.14), (0.34, 0.2), (0.42, 0.42), (0.26, 0.5), (0.34, 0.74), (0.18, 0.82), (0.16, 1), (-0.16, 1), (-0.18, 0.82),
         (-0.34, 0.74), (-0.26, 0.5), (-0.42, 0.42), (-0.34, 0.2), (-0.5, 0.14)]
    q.placa([(s + a * w, z + b * h) for a, b in f], d - 0.1, d + 0.1, mat, tras=True)
    q.caixa(s - vao / 2 - 0.05, s + vao / 2 + 0.05, z + 0.02, z + 0.12, d - 0.05, d + 0.05, FER, sem="ed")


def paredes_sineira(q, s, d, hs, hd, z0, z1, vaos, esp, mat, mold=0.2, mat_m=CAN, topo=None, sal=0.06, mat_dentro=SOM):
    """Andar oco de uma sineira: quatro paredes com um arco rasgado cada, chão e teto escuros.
    vaos[k] = (centro, largura, soleira, nascença) por face k; topo(x, meia) dá a linha de cima das faces (empena)."""
    for k in range(4):
        h, f = (hs, hd) if k < 2 else (hd, hs)
        F = q.em(s, d, k)
        c, w, zs, zn = vaos[k]
        a = arco(c, w, zs, zn, k=12)
        cima = topo(h) if topo else [(h, z1), (-h, z1)]
        cont = [(-h, z0), (h, z0)] + cima
        if k > 1:  # as paredes laterais cabem entre as da frente e de trás: nada de faces coplanares nos cantos
            cont = list(Polygon(cont).intersection(shapely.box(-h + esp, z0 - 1, h - esp, z1 + 5)).exterior.coords)[:-1]
        F.placa(cont, f - esp, f, mat[k] if isinstance(mat, (tuple, list)) else mat, furos=[a], tras=True, mat_lado=mat_m)
        F.moldura(a, arco(c, w + 2 * mold, zs - 0.015, zn, k=12), f - 0.03, f + sal, mat_m)
    q.caixa(s - hs + 0.05, s + hs - 0.05, z0 - 0.05, z0 + 0.02, d - hd + 0.05, d + hd - 0.05, mat_dentro)
    q.caixa(s - hs + 0.05, s + hs - 0.05, z1 - 0.12, z1 - 0.04, d - hd + 0.05, d + hd - 0.05, mat_dentro)


def anel_ferro(q, s, d, z, r, e, mat=FER, k=12):
    c = q.p(s, z, d)
    p = [c + np.array([r * math.cos(t), r * math.sin(t), 0]) for t in np.linspace(0, 2 * PI, k, endpoint=False)]
    for i in range(k):
        q.m.barra(p[i], p[(i + 1) % k], e, mat)


def esfera_armilar(q, s, d, z, r, e=0.022, mat=FER):
    """Esfera armilar de aros de ferro: três meridianos, equador e dois paralelos (igreja_romanica_capela.png)."""
    c = q.p(s, z, d)
    k = 14
    for a in (0.2, 0.2 + PI / 3, 0.2 + 2 * PI / 3):
        u = np.array([math.cos(a), math.sin(a), 0])
        p = [c + r * (u * math.cos(t) + np.array([0, 0, 1.0]) * math.sin(t)) for t in np.linspace(0, 2 * PI, k, endpoint=False)]
        for i in range(k):
            q.m.barra(p[i], p[(i + 1) % k], e, mat)
    anel_ferro(q, s, d, z, r * 1.01, e * 1.2, mat, k)
    for f in (-0.55, 0.55):
        anel_ferro(q, s, d, z + r * f, r * math.sqrt(1 - f * f), e, mat, k)


# ================================================================ Santo Estêvão


def igreja_estevao(m, cota):
    """Matriz de Santo Estêvão. Fachada a poente (azimute 276,7°) com 19,4 m na cornija: tramo central 1,4 m mais
    saliente, com frontão, e dois laterais; torre a sul, recuada 7,7 m; nave alta, colaterais e capelas baixas em
    três degraus de telhado (nuvem; r2_b, r2_c, drone)."""
    q = frame(m, 84.2, 156.85, 276.7, -0.2)
    g, z0 = 69.35, 67.6
    DC, DF = -0.25, -1.65  # planos do reboco: tramo central e laterais
    ENT, COR = 81.15, 81.80  # base do entablamento e cimo da cornija

    # ---- tramo central
    vaos = [dict(poly=ret(-1.05, 1.05, g + 0.05, 73.95), prof=1.1, fundo=SOM, lado=CAN)]
    vaos.append(janela(q, 0, 1.27, 77.25, 79.75, 0.36, 0.0001, DC, 0.4, sal=-0.02, grade=(5, 8, FER)))
    for sg in (-1, 1):
        vaos.append(janela(q, sg * 2.2, 0.97, 77.25, 78.95, 0.2, 0.24, DC, 0.4, grade=(4, 6, FER), orelha=0.05))
    q.pano(ret(-4.0, 4.0, z0, ENT + 0.05), DC, CAL, vaos)
    # moldura da janela central, com orelhas e remate curvo, sobre o painel de cantaria que nasce no frontão da porta
    dentro = arco(0, 1.27, 77.25, 79.75, 0.36, 8)
    q.moldura(dentro, [(-1.08, 77.0), (1.08, 77.0), (1.08, 80.05), (1.17, 80.05), (1.17, 80.25), (0.72, 80.25)]
              + [(0.72 * math.cos(PI * i / 8), 80.25 + 0.33 * math.sin(PI * i / 8)) for i in range(1, 8)]
              + [(-0.72, 80.25), (-1.17, 80.25), (-1.17, 80.05), (-1.08, 80.05)], DC - 0.03, DC + 0.12, CAN)
    q.placa([(-1.62, 75.0), (1.62, 75.0), (1.40, 75.45), (1.28, 76.05), (1.25, 76.45), (1.14, 76.55), (1.12, 77.02), (-1.12, 77.02), (-1.14, 76.55),
             (-1.25, 76.45), (-1.28, 76.05), (-1.40, 75.45)], DC - 0.03, DC + 0.08, CAN)
    # portal: ombreiras com orelhas, friso e cornija que sobe ao meio
    for sg in (-1, 1):
        q.caixa(*sorted((sg * 1.05, sg * 1.62)), g - 0.2, 74.42, DC - 0.03, DC + 0.16, CAN, sem="tb")
        q.caixa(*sorted((sg * 1.60, sg * 1.74)), 73.2, 74.42, DC - 0.03, DC + 0.13, CAN, sem="t")
        q.caixa(*sorted((sg * 1.02, sg * 1.78)), g - 0.2, g + 0.72, DC - 0.03, DC + 0.22, CAN, sem="tb")
    q.caixa(-1.05, 1.05, 73.95, 74.42, DC - 0.03, DC + 0.16, CAN, sem="ted")
    q.caixa(-1.62, 1.62, 74.42, 74.85, DC - 0.03, DC + 0.10, CAN, sem="t")
    linha = [(-2.1, 75.08), (-1.15, 75.08), (0, 75.58), (1.15, 75.08), (2.1, 75.08)]
    q.placa([(-1.74, 74.80), (1.74, 74.80), (1.15, 74.95), (0, 75.40), (-1.15, 74.95)], DC - 0.03, DC + 0.20, CAN)
    q.faixa(linha, 0.10, DC - 0.03, DC + 0.48, CAN)
    q.faixa([(s * 0.93, z - 0.09) for s, z in linha], 0.10, DC - 0.03, DC + 0.33, CAN)
    # bandeira de madeira almofadada e folhas abertas para dentro
    q.caixa(-1.05, 1.05, 73.0, 73.95, DC - 0.42, DC - 0.36, MAV, sem="tedc")
    for a in (-0.99, 0.03):
        q.caixa(a, a + 0.96, 73.12, 73.85, DC - 0.37, DC - 0.33, MAV, sem="t")
    for sg in (-1, 1):
        q.caixa(*sorted((sg * 0.97, sg * 1.03)), g + 0.06, 73.0, DC - 1.08, DC - 0.38, MAV, sem="tb")

    # ---- tramos laterais
    for sg in (-1, 1):
        v = [janela(q, sg * 6.6, 0.85, 76.35, 77.65, 0, 0.23, DF, 0.25, fundo=VID),
             janela(q, sg * 6.6, 1.08, 72.25, 73.45, 0.16, 0.20, DF, 0.4, grade=(4, 5, FER), orelha=0.05)]
        q.grade(sg * 6.6 - 0.425, sg * 6.6 + 0.425, 76.35, 77.65, DF - 0.18, 2, 3, CXL, r=0.022)
        q.caixa(sg * 6.6 - 0.425, sg * 6.6 + 0.425, 76.97, 77.05, DF - 0.24, DF - 0.13, CXL, sem="ted")
        a, b = sorted((sg * 4.7, sg * 9.1))
        q.pano(ret(a, b, z0, ENT + 0.05), DF, CAL, v)
        q.lado(sg * 4.72, sg).pano(ret(DF - 0.1, DC, z0, ENT + 0.05), 0, CAN)  # ressalto do tramo central

    # ---- soco, pilastras e capitéis
    q.caixa(-4.0, 4.0, z0, g + 0.45, DC - 0.03, DC + 0.07, CAN, sem="tbed")
    PIL = [(sg * 4.35, DC, 0.72) for sg in (-1, 1)] + [(sg * 8.95, DF, 1.05) for sg in (-1, 1)]
    for s, d, pr in PIL:
        q.caixa(s - 0.40, s + 0.40, g + 0.95, 80.32, d - pr, d + 0.18, CAN, sem="cb" + ("" if abs(s) > 5 else "t"))
        base_pilastra(q, s, d + 0.18 - (pr + 0.18) / 2, 0.40, (pr + 0.18) / 2, g)
        capitel_volutas(q, s, 0.40, 80.30, ENT + 0.02, d + 0.18, pr + 0.10)
    for sg in (-1, 1):
        a, b = sorted((sg * 4.75, sg * 8.6))
        q.caixa(a, b, z0, g + 0.45, DF - 0.03, DF + 0.07, CAN, sem="tbed")

    # ---- entablamento e cornija: um maciço por tramo, com a cornija em ressaltos
    def entablamento(s, d, hs, hd, cor=COR):
        q.quadrado(s, d, [(hs, hd, ENT), (hs, hd, ENT + 0.17), (hs + 0.035, hd + 0.035, ENT + 0.175), (hs + 0.035, hd + 0.035, ENT + 0.33),
                          (hs + 0.12, hd + 0.12, ENT + 0.40), (hs + 0.14, hd + 0.14, ENT + 0.47), (hs + 0.30, hd + 0.30, ENT + 0.49),
                          (hs + 0.30, hd + 0.30, cor - 0.07), (hs + 0.36, hd + 0.36, cor)], CAN, base=True)
    entablamento(0, (DC + 0.18 - 2.0) / 2, 4.78, (DC + 0.18 + 2.0) / 2, 81.90)
    for sg in (-1, 1):  # lateral: parapeito de 1,25 m de espessura que esconde o telhado
        entablamento(sg * 7.05, (DF + 0.18 - 2.62) / 2, 2.32, (DF + 0.18 + 2.62) / 2)
        q.lado(sg * 9.0, sg).pano(ret(-2.9, DF, z0, ENT), 0.3, CAN)
        # costas do parapeito, caiadas (r2_c)
        q.em(sg * 7.0, -2.60, 1).pano(ret(-2.3, 2.3, 79.0, ENT + 0.03), 0, CAL)

    # ---- frontão
    ap, bz, bs = 84.22, 81.92, 5.10
    q.pano([(-bs + 0.5, bz - 0.03), (bs - 0.5, bz - 0.03), (0, ap - 0.55)], DC + 0.02, CAL)
    q.faixa([(-bs, bz), (0, ap), (bs, bz)], 0.17, -1.0, DC + 0.52, CAN)
    q.placa([(-bs + 0.25, bz - 0.02), (0, ap - 0.15), (bs - 0.25, bz - 0.02), (bs - 0.95, bz - 0.02), (0, ap - 0.62), (-bs + 0.95, bz - 0.02)],
            -1.0, DC + 0.30, CAN)
    q.quadrado(0, -0.55, [(0.62, 0.42, ap - 0.25), (0.62, 0.42, ap + 0.05), (0.36, 0.34, ap + 0.35), (0.34, 0.33, ap + 0.72), (0.47, 0.44, ap + 0.80),
                          (0.47, 0.44, ap + 0.90)], CAN)
    cruz(q, 0, ap + 0.88, -0.55, 2.15, CAN, 0.17, 0.60, flor=False)
    for sg in (-1, 1):
        pinaculo_vaso(q, sg * 4.25, -0.45, 82.20, 2.05)
        pinaculo_vaso(q, sg * 8.90, -2.10, COR, 2.5, base=0.42)

    # ---- sineira de arco no remate norte (vazia nas fotografias)
    n = q.em(6.95, -2.10)
    n.placa(arco(0, 1.42, COR - 0.03, 83.05, k=12), -0.30, 0.0, CAN, furos=[arco(0, 0.78, COR - 0.02, 83.05, k=12)], tras=True)
    n.moldura(arco(0, 1.24, 83.03, 83.05, k=12), arco(0, 1.54, 82.98, 83.05, k=12), -0.36, 0.06, CAN)
    for sg in (-1, 1):
        n.caixa(sg * 0.55 - 0.24, sg * 0.55 + 0.24, 82.93, 83.03, -0.36, 0.06, CAN)
        n.caixa(sg * 0.55 - 0.22, sg * 0.55 + 0.22, COR - 0.03, COR + 0.12, -0.35, 0.05, CAN)

    # ---- nave e capela-mor
    def corpo(d0, d1, hs, zb, zt, ze, linha, altas, paredes=(-1, 1)):
        """Paredes laterais de d1 (frente) a d0 com friso e cornija de cantaria, janelas altas e telhado."""
        for sg in paredes:
            L = q.lado(sg * hs, sg)
            v = [janela(L, c, 1.25, 79.05, zt - 0.02, 0, 0.24, 0, 0.35, grade=(4, 6, FER)) for c in altas(sg)]
            L.pano(ret(d0, d1, 76.0, zb + 0.03), 0, CAL, v)
            L.caixa(d0, d1, zb, ze - 0.42, -0.05, 0.05, CAN, sem="t")
            cornija(L, d0, d1, ze - 0.44, ze - 0.06, 0.34)
        telhado(q, d0, d1, linha)
    corpo(-20.2, -0.95, 4.70, 81.12, 81.12, 82.0, [(-5.22, 82.0), (0, 84.5), (5.22, 82.0)], lambda sg: (-16.8, -11.55) if sg > 0 else (-16.8,))
    corpo(-28.55, -20.2, 4.35, 80.62, 80.62, 81.45, [(-4.85, 81.45), (0, 83.75), (4.85, 81.45)], lambda sg: (-25.4, -22.1))
    q.em(0, -20.2, 1).pano([(-4.7, 81.0), (4.7, 81.0), (4.7, 82.12), (0, 84.37), (-4.7, 82.12)], 0.0, CAL)  # empena da nave sobre a capela-mor
    for sg in (-1, 1):  # pilastra na passagem da nave à capela-mor
        q.lado(sg * 4.70, sg).caixa(-20.25, -19.4, 78.0, 81.6, -0.4, 0.14, CAN, sem="tb")
    # testeira nascente: cunhais, cornija, empena, cruz e pináculos
    E = q.em(0, -28.6, 1)
    E.pano([(-4.35, 66.6), (4.35, 66.6), (4.35, 81.52), (0, 83.6), (-4.35, 81.52)], 0, CAL)
    for sg in (-1, 1):
        q.lado(sg * 4.35, sg).pano(ret(-28.6, -26.2, 66.6, 80.7), 0, CAL)
        q.caixa(*sorted((sg * 3.65, sg * 4.45)), 66.6, 81.0, -28.70, -27.85, CAN, sem="bc")
        q.quadrado(sg * 4.05, -28.28, [(0.62, 0.62, 66.6), (0.62, 0.62, 69.5), (0.45, 0.47, 69.7)], CAN, topo=False)
        q.quadrado(sg * 4.05, -28.28, [(0.42, 0.44, 80.95), (0.55, 0.56, 81.05), (0.75, 0.62, 81.35), (0.75, 0.62, 81.55)], CAN, base=True)
        pinaculo_vaso(q, sg * 4.25, -28.2, 81.5, 2.25)
    E.caixa(-3.7, 3.7, 66.6, 69.5, -0.03, 0.08, CAN, sem="tbed")
    E.faixa([(-4.95, 81.62), (0, 84.0), (4.95, 81.62)], 0.45, -0.55, 0.28, CAN)
    cornija(E, -4.6, 4.6, 81.0, 81.35, 0.25)
    q.quadrado(0, -28.1, [(0.42, 0.34, 83.7), (0.40, 0.32, 84.5), (0.48, 0.40, 84.55), (0.48, 0.40, 84.65)], CAN)
    cruz(q, 0, 84.62, -28.1, 2.55, CAN, 0.2, 0.62, flor=True)

    # ---- colaterais em três degraus, dos dois lados (planos dos telhados da nuvem)
    def agua(L, d0, d1, x0, zi, x1, ze, mat=TEL):
        """Telhado de uma água: L é a lateral da nave; desce de zi (encostado, x0) a ze (beirado, x1)."""
        L.perfil([(x0, zi), (x1, ze), (x1, ze - 0.13), (x0, zi - 0.13)], d0, d1, mat)

    for sg in (-1, 1):
        L = q.lado(0, sg)
        # tramo alto junto à fachada: a sul acaba na torre
        fim = -9.8 if sg > 0 else -9.35
        agua(L, fim - 0.25, -2.88, 4.65, 81.02, 9.78, 79.42)
        if sg > 0:
            v = [janela(L, -3.75, 0.62, 72.2, 73.95, 0, 0.26, 9.3, 0.35, grade=(3, 6, FER))]
        else:
            v = [janela(L, -5.55, 0.66, 76.75, 77.75, 0, 0.27, 9.3, 0.3),
                 janela(L, -4.35, 0.95, 72.75, 74.1, 0, 0.27, 9.3, 0.35, grade=(4, 5, FER)),
                 dict(poly=arco(-6.95, 1.35, g + 0.1, 72.75, 0.3, 8), prof=0.5, fundo=MAE, lado=CAN)]
            # portal lateral sul: moldura e frontão curvo (drone)
            L.moldura(arco(-6.95, 1.35, g - 0.3, 72.75, 0.3, 8), arco(-6.95, 2.0, g - 0.3, 73.15, 0.35, 8), 9.27, 9.42, CAN)
            c = [(-6.95 + 1.45 * math.cos(PI * i / 8), 73.65 + 0.42 * math.sin(PI * i / 8)) for i in range(9)]
            L.faixa(c, 0.16, 9.27, 9.68, CAN)
            L.placa([(-7.95, 73.3), (-5.95, 73.3)] + [(-6.95 + 1.2 * math.cos(PI * i / 8), 73.6 + 0.3 * math.sin(PI * i / 8)) for i in range(9)], 9.27, 9.45, CAN)
        L.pano(ret(fim, -2.6, z0, 78.72), 9.3, CAL, v)
        L.caixa(fim, -2.6, 78.7, 79.05, 9.25, 9.35, CAN, sem="t")
        cornija(L, fim, -2.6, 79.03, 79.32, 0.32, d=9.3)
        L.caixa(fim, -2.6, z0, g + 0.45, 9.27, 9.37, CAN, sem="tbed")
        q.em(sg * 7.0, fim, 1).pano([(-2.35, 77.2), (2.35, 77.2)] + ([(2.35, 79.4), (-2.35, 80.85)] if sg < 0 else [(2.35, 80.85), (-2.35, 79.4)]), 0, CAL)
        if sg > 0:  # pilastra de canto do tramo alto, com o capitel que se vê por cima do anexo
            L.caixa(-9.85, -9.05, 74.0, 78.0, 9.0, 9.40, CAN, sem="tb")
            L.quadrado(-9.45, 9.15, [(0.40, 0.24, 77.95), (0.45, 0.30, 78.0), (0.45, 0.30, 78.1), (0.42, 0.28, 78.2), (0.62, 0.48, 78.62), (0.66, 0.50, 78.75)], CAN, base=True)
            for a in (-1, 1):
                voluta(L, -9.45 + a * 0.36, 78.48, 0.17, 9.3, 9.62, CAN, k=10)
        # colateral
        di = fim if sg > 0 else -13.9
        agua(L, -26.45, di, 4.65, 79.08, 9.78, 77.45)
        L.pano(ret(-26.2, di, z0 - 1, 76.72), 9.3, CAL,
               [janela(L, c, 0.85, 75.42, 76.6, 0, 0.22, 9.3, 0.35, grade=(3, 6, FER)) for c in (-23.75, -21.4, -16.7)])
        L.caixa(-26.2, di, 76.7, 77.05, 9.25, 9.35, CAN, sem="t")
        cornija(L, -26.2, di, 77.03, 77.36, 0.32, d=9.3)
        for dd in (-19.6, -25.85):
            L.caixa(dd - 0.38, dd + 0.38, 66.6 if dd < -25 else 74.0, 76.75, 9.2, 9.42, CAN, sem="tb")
        B = q.em(sg * 7.0, -26.2, 1)
        c = [(-2.7, 66.6), (2.35, 66.6), (2.35, 77.42), (-2.7, 79.0)] if sg < 0 else [(-2.35, 66.6), (2.7, 66.6), (2.7, 79.0), (-2.35, 77.42)]
        B.pano(c, 0, CAL, [janela(B, 0, 0.7, 74.6, 76.0, 0, 0.2, 0, 0.35, grade=(3, 5, FER))])
        B.caixa(-2.3, 2.3, 66.6, 69.6, -0.03, 0.07, CAN, sem="tbed")
        q.caixa(*sorted((sg * 8.6, sg * 9.40)), 66.6, 77.4, -26.32, -25.6, CAN, sem="bc")
        pinaculo_vaso(q, sg * 9.1, -25.9, 77.4, 2.15)

    # ---- capelas baixas do norte (r2_c)
    N = q.lado(9.3, 1)
    agua(N, -24.2, -15.0, -0.05, 75.2, 5.05, 73.95)
    N.pano(ret(-23.9, -15.0, 66.6, 73.22), 4.55, CAL,
           [janela(N, c, 0.95, 71.6, 72.95, 0.2, 0.22, 4.55, 0.4, grade=(4, 5, FER)) for c in (-22.1, -17.05)])
    N.caixa(-23.9, -14.75, 73.2, 73.58, 4.45, 4.62, CAN, sem="t")
    cornija(N, -24.1, -14.75, 73.56, 73.86, 0.34, d=4.57)
    N.caixa(-23.9, -15.2, 66.6, 69.85, 4.52, 4.64, CAN, sem="tbed")
    for dd in (-23.5, -15.05):
        N.caixa(dd - 0.36, dd + 0.36, 69.8, 73.25, 4.4, 4.68, CAN, sem="tb")
        N.quadrado(dd, 4.5, [(0.5, 0.32, 66.6), (0.5, 0.32, 69.7), (0.36, 0.18, 69.95)], CAN, topo=False)
    q.em(11.55, -23.9, 1).pano([(-2.3, 66.6), (2.3, 66.6), (2.3, 75.05), (-2.3, 73.95)], 0, CAL)
    # anexos do norte: o do meio, com porta e postigo, e o alto, em gaveto
    agua(N, -15.20, -9.45, -0.05, 76.6, 4.80, 75.03)        # beirado de 0,3 m
    N.pano(ret(-15.0, -9.4, z0, 74.9), 4.5, CAL, [janela(N, -12.05, 0.45, 74.05, 74.55, 0, 0.24, 4.5, 0.2), dict(poly=ret(-12.55, -11.6, g, 71.35), prof=0.3, fundo=MAE, lado=CAN)])
    N.moldura(ret(-12.55, -11.6, g - 0.3, 71.35), ret(-12.8, -11.35, g - 0.3, 71.62), 4.47, 4.56, CAN)
    q.em(11.55, -15.1, 1).pano([(-2.25, 73.0), (2.25, 73.0), (2.25, 76.45), (-2.25, 74.95)], 0, CAL)
    q.em(11.55, -9.4, 0).pano([(-2.25, z0), (2.25, z0), (2.25, 76.45), (-2.25, 74.95)], 0, CAL)      # sai 1 m à frente do anexo alto
    agua(N, -9.55, -5.55, -0.05, 77.95, 3.85, 76.5)
    N.pano(ret(-9.4, -5.85, z0, 76.45), 3.45, CAL, [janela(N, -7.35, 0.36, 75.45, 75.95, 0, 0.2, 3.45, 0.2)])
    q.em(11.0, -9.42, 1).pano([(-1.75, 74.5), (1.75, 74.5), (1.75, 77.8), (-1.75, 76.45)], 0, CAL)
    q.em(11.0, -5.85, 0).pano([(-1.75, z0), (1.75, z0), (1.75, 76.45), (-1.75, 77.8)], 0, CAL,
                              [janela(q.em(11.0, -5.85), 0.35, 0.5, 74.9, 75.45, 0, 0.2, 0, 0.2), dict(poly=ret(-1.3, -0.35, g, 71.4), prof=0.3, fundo=MAE, lado=CAN)])
    q.em(11.0, -5.85).moldura(ret(-1.3, -0.35, g - 0.3, 71.4), ret(-1.52, -0.13, g - 0.3, 71.65), -0.03, 0.06, CAN)
    q.caixa(12.32, 12.86, g - 1.7, 76.42, -6.35, -5.78, CAN, sem="bc")

    # ---- capela baixa do sul, atrás da torre (só o telhado se vê no drone)
    S = q.lado(-9.3, -1)
    agua(S, -24.2, -13.95, -0.05, 75.2, 5.75, 73.75)
    S.pano(ret(-23.9, -13.9, 66.6, 73.7), 5.35, CAL)
    cornija(S, -24.0, -13.9, 73.4, 73.66, 0.22, d=5.35)
    q.em(-11.95, -23.9, 1).pano([(-2.7, 66.6), (2.7, 66.6), (2.7, 73.7), (-2.7, 75.05)], 0, CAL)
    q.em(-12.0, -13.95, 0).pano([(-2.65, 66.6), (2.65, 66.6), (2.65, 75.0), (-2.65, 73.7)], 0, CAL)

    # ---- torre
    ts, td = -11.45, -11.65
    T = [q.em(ts, td, k) for k in range(4)]

    def cornija_torre(h, za, zb, sal):
        e = zb - za
        q.quadrado(ts, td, [(h, h, za), (h + 0.06, h + 0.06, za + e * 0.1), (h + 0.06, h + 0.06, za + e * 0.5), (h + sal * 0.6, h + sal * 0.6, za + e * 0.65),
                            (h + sal, h + sal, za + e * 0.75), (h + sal, h + sal, zb)], CAN, base=True)
    h1, h2, h3 = 2.33, 2.28, 2.20
    for k in range(4):
        F = T[k]
        v = []
        if k == 0:  # porta e mostrador
            v = [dict(poly=ret(-1.02, -0.14, g + 0.05, 71.62), prof=0.35, fundo=MAE, lado=CAN)]
            F.moldura(ret(-1.02, -0.14, g - 0.3, 71.62), ret(-1.27, 0.11, g - 0.3, 71.87), h1 - 0.03, h1 + 0.06, CAN)
        if k == 3:  # face sul: janela e fresta deitada (drone)
            v = [janela(F, 0, 0.7, 76.7, 77.6, 0, 0.2, h1, 0.35, grade=(3, 4, FER)), janela(F, 0, 0.75, 74.05, 74.3, 0, 0.12, h1, 0.3, fundo=SOM)]
        F.pano(ret(-h1, h1, z0 - 0.6, 78.9), h1, CAL, v)
        F.pano(ret(-h2, h2, 79.3, 82.3), h2, CAL)
        F.caixa(-1.65, 1.65, z0 - 0.6, g + 0.5, h1 - 0.03, h1 + 0.06, CAN, sem="tbed") if k != 0 else [
            F.caixa(a, b, z0 - 0.6, g + 0.5, h1 - 0.03, h1 + 0.06, CAN, sem="tb") for a, b in ((-1.65, -1.27), (0.11, 1.65))]
    for a in (-1, 1):
        for b in (-1, 1):
            for h, za, zb in ((h1, g + 0.6, 78.88), (h2, 79.3, 82.28), (h3, 82.7, 86.6)):
                w = 0.36 if h > h3 else 0.31
                c = h + 0.06 - w
                q.caixa(ts + a * c - w, ts + a * c + w, za, zb, td + b * c - w, td + b * c + w, CAN, sem="bc")
            c = h1 + 0.06 - 0.36
            q.quadrado(ts + a * c, td + b * c, [(0.50, 0.50, z0 - 0.6), (0.50, 0.50, g + 0.5), (0.42, 0.42, g + 0.6), (0.42, 0.42, g + 0.75), (0.35, 0.35, g + 0.9)], CAN, topo=False)
    cornija_torre(h1, 78.85, 79.35, 0.36)
    cornija_torre(h2, 82.25, 82.72, 0.32)
    F = T[0]  # mostrador redondo de pedra com florões
    circ = lambda r, k=20: [(-0.25 + r * math.cos(2 * PI * i / k), 81.0 + r * math.sin(2 * PI * i / k)) for i in range(k)]  # noqa: E731
    F.placa(circ(0.52), h2 - 0.02, h2 + 0.10, CAN, furos=[circ(0.42)])
    F.placa(circ(0.43), h2 - 0.02, h2 + 0.05, CAN)
    for sg in (-1, 1):
        F.placa([(-0.25 - 0.17, 81.0 + sg * 0.5), (-0.25 + 0.17, 81.0 + sg * 0.5), (-0.25 + 0.09, 81.0 + sg * 0.66), (-0.25, 81.0 + sg * 0.86), (-0.25 - 0.09, 81.0 + sg * 0.66)][::sg],
                h2 - 0.02, h2 + 0.08, CAN)
    for a in (0, 2.0):
        F.m.barra(F.p(-0.25, 81.0, h2 + 0.075), F.p(-0.25 + 0.3 * math.cos(a), 81.0 + 0.3 * math.sin(a), h2 + 0.075), 0.015, FER)
    # sineira aberta nas quatro faces, com cornija que sobe em empena
    lin = lambda h: [(h, 86.62), (h * 0.62, 86.62), (0, 87.2), (-h * 0.62, 86.62), (-h, 86.62)]  # noqa: E731
    paredes_sineira(q, ts, td, h3, h3, 82.70, 86.6, [(0, 1.22, 82.74, 85.8)] * 4, 0.55, CAL, topo=lin)
    for k in range(4):
        l2 = [(h3 + 0.36, 87.0), (1.45, 87.0), (0, 87.6), (-1.45, 87.0), (-h3 - 0.36, 87.0)]
        T[k].faixa(l2, 0.12, h3 - 0.6, h3 + 0.36, CAN)
        T[k].faixa([(s * 0.94, z - 0.11) for s, z in l2], 0.16, h3 - 0.6, h3 + 0.20, CAN)
        T[k].faixa([(s * 0.885, z - 0.26) for s, z in l2], 0.16, h3 - 0.6, h3 + 0.08, CAN)
    sino(q, ts, td + 1.5, 83.35, 0.42)
    cabecalho(q, ts, td + 1.5, 84.05, 1.05, 1.15, 1.6)
    sino(q.em(ts, td, 3), 0, 1.5, 83.45, 0.36)
    cabecalho(q.em(ts, td, 3), 0, 1.5, 84.05, 0.95, 1.05, 1.6)
    # cobertura em pirâmide côncava, colo caiado e capitel que serve de plataforma
    q.quadrado(ts, td, [(2.2, 2.2, 86.95), (1.95, 1.95, 87.2), (1.5, 1.5, 87.55), (1.15, 1.15, 88.05), (0.92, 0.92, 88.65), (0.84, 0.84, 89.1)], GRE, topo=False)
    q.quadrado(ts, td, [(0.80, 0.80, 89.0), (0.76, 0.76, 89.45)], CAL, topo=False)
    q.quadrado(ts, td, [(0.76, 0.76, 89.4), (0.86, 0.86, 89.44), (0.86, 0.86, 89.6), (0.78, 0.78, 89.7), (0.84, 0.84, 89.95), (1.0, 1.0, 90.2),
                        (1.0, 1.0, 90.35), (1.06, 1.06, 90.4), (1.06, 1.06, 90.53)], CAN, base=True)
    for a in (-1, 1):
        for b in (-1, 1):
            pinaculo_vaso(q, ts + a * 2.0, td + b * 2.0, 87.0, 2.2, base=0.34)
    # ferros: guardas entre pináculos e na plataforma, coroa e catavento
    for k in range(4):
        F = T[k]
        for zz in (87.75, 88.15):
            F.m.barra(F.p(-1.7, zz, 2.05), F.p(1.7, zz, 2.05), 0.014, FER)
        for s in np.linspace(-1.5, 1.5, 7):
            F.m.barra(F.p(s, 87.0 + 0.5 * (1 - abs(s) / 1.7), 2.05), F.p(s, 88.15, 2.05), 0.011, FER)
        for zz in (90.95, 91.45):
            F.m.barra(F.p(-1.0, zz, 1.0), F.p(1.0, zz, 1.0), 0.014, FER)
        F.m.barra(F.p(-1.0, 90.5, 1.0), F.p(-1.0, 91.48, 1.0), 0.02, FER)
        F.m.barra(F.p(0, 90.5, 1.0), F.p(0, 91.45, 1.0), 0.012, FER)
    c = q.p(ts, 0, td)
    for i in range(8):  # coroa: oito varões que abrem e se fecham em cima
        a = PI / 4 * i + PI / 8
        u = np.array([math.cos(a), math.sin(a), 0])
        at = lambda r, z: c + u * r + np.array([0, 0, z])  # noqa: E731,B023
        pts = [(0.55, 90.5), (0.55, 92.1), (0.72, 92.45), (0.60, 92.85), (0.30, 93.05), (0.10, 93.35)]
        for p0, p1 in zip(pts[:-1], pts[1:]):
            q.m.barra(at(*p0), at(*p1), 0.024, FER)
        q.m.barra(at(0.62, 92.1), at(0.62, 93.0), 0.018, FER)
        q.m.barra(at(0.42, 92.62), at(0.82, 92.62), 0.016, FER)
    for zz, r in ((92.1, 0.55), (92.45, 0.72)):
        anel_ferro(q, ts, td, zz, r, 0.02, k=8)
    q.torneado(ts, td, [(0.06, 93.3), (0.2, 93.45), (0.12, 93.6), (0.05, 93.7)], FER, k=8)
    V = q.em(ts, td)
    q.m.barra(q.p(ts, 90.5, td), q.p(ts, 95.7, td), 0.028, FER)
    V.caixa(-0.85, 0.75, 94.42, 94.47, -0.015, 0.015, FER)
    V.placa([(-0.85, 94.30), (-0.30, 94.30), (-0.12, 94.44), (-0.30, 94.62), (-1.05, 94.55), (-0.72, 94.45)], -0.012, 0.012, FER, tras=True)
    V.caixa(-0.30, 0.30, 95.35, 95.40, -0.02, 0.02, FER)

    # ---- escadaria do largo: 11 degraus oblíquos à fachada (nuvem: de 69,25 a 67,55, entre s = −12,5 e s = 1)
    a, b = np.array([-12.6, 4.7]), np.array([1.6, 8.75])
    e = (b - a) / np.linalg.norm(b - a)
    f = np.array([-e[1], e[0]])
    nd, esp = 11, 0.255
    for i in range(nd):
        zt = 69.27 - 0.155 * (i + 1)
        p0, p1 = a + f * (esp * i), b + f * (esp * i)
        p2, p3 = b + f * (esp * (i + 1)), a + f * (esp * (i + 1))
        pts = [p0 - f * 0.12, p1 - f * 0.12, p2, p3]
        base = [q.p(s, zt - 0.45, d) for s, d in pts]
        cimo = [q.p(s, zt, d) for s, d in pts]
        m.solido([[base[j], base[(j + 1) % 4], cimo[(j + 1) % 4], cimo[j]] for j in range(4)] + [base[::-1], cimo], LAJ, saltar={4, 0})
    m.solido([[q.p(*pp) for pp in fc] for fc in _caixa_livre(a - f * 0.55, b - f * 0.55, f * 0.57, 68.6, 69.29)], LAJ, saltar={4})
    planta = [q.p(s, 0, d)[:2] for s, d in ((-10.0, 0.6), (10.0, 0.6), (10.0, -5.3), (14.6, -5.3), (14.6, -24.3), (10.0, -24.3), (10.0, -29.2),
                                            (-10.0, -29.2), (-10.0, -24.3), (-15.3, -24.3), (-15.3, -14.0), (-14.4, -14.0), (-14.4, -8.8), (-10.0, -8.8))]
    lajeado = [q.p(s, 0, d)[:2] for s, d in ((-12.6, 4.2), (1.6, 8.2), (5.0, 9.6), (15.0, 9.6), (15.0, -5.3), (10.0, -5.3), (10.0, 0.0), (-10.0, 0.0),
                                             (-10.0, -8.8), (-15.0, -8.8), (-15.0, 4.2))]
    # o largo está à cota do primeiro degrau, e o chão passa por baixo dos degraus (o MDT tapava-os)
    pl = lambda *v: Polygon([q.p(s, 0, d)[:2] for s, d in v])  # noqa: E731
    orla = [a - f * 0.35, b - f * 0.35, b + f * (nd * esp), a + f * (nd * esp)]
    o2 = np.array(q.p(*[a[0], 0, a[1]])[:2])
    fx = np.array(q.p((a + f)[0], 0, (a + f)[1])[:2]) - o2
    descer = lambda x, y: 69.27 - 0.155 * (np.clip(np.floor(((np.asarray(x) - o2[0]) * fx[0] + (np.asarray(y) - o2[1]) * fx[1]) / esp), -1, nd - 1) + 1) - 0.17  # noqa: E731
    ter = [(pl((-12.6, 0.0), (1.6, 0.0), (b - f * 0.3), (a - f * 0.3)), 69.25, dict(margem=0.0)),
           (pl(*orla), descer, dict(margem=0.45, so_baixar=True)),
           (pl(a + f * (nd * esp), b + f * (nd * esp), b + f * (nd * esp + 1.2), a + f * (nd * esp + 1.2)), 67.55, dict(margem=0.6, so_baixar=True))]
    pts = [q.p(*[(a + (b - a) * t + f * v)[0], 0, (a + (b - a) * t + f * v)[1]])[:2] for t in np.linspace(0, 1, 15) for v in (-0.5, -0.3, 0.7, 1.4, 2.1, nd * esp + 0.05, nd * esp + 1.0)]
    return dict(planta=planta, lajeado=lajeado, ancora=q.p(ts, 96.5, td), terreno=ter, pontos=pts)


def _caixa_livre(p0, p1, v, z0, z1):
    """Faces (s, z, d) de uma caixa com a base no paralelogramo p0, p1, p1 + v, p0 + v."""
    r = [p0, p1, p1 + v, p0 + v]
    b, c = [(x[0], z0, x[1]) for x in r], [(x[0], z1, x[1]) for x in r]
    return [[b[i], b[(i + 1) % 4], c[(i + 1) % 4], c[i]] for i in range(4)] + [b[::-1], c]


# ================================================================ Santa Maria dos Anjos


def beira(L, x0, x1, z0, z1, aba, d, mat, passo=0.0, inicio=0.0, **k):
    """Cornija lateral e, com passo, a cachorrada por baixo dela."""
    cornija(L, x0, x1, z0, z1, aba, mat, d=d, niveis=2)
    if passo:
        cachorros(L, np.arange(x0 + inicio, x1 - 0.1, passo), z0 + 0.02, mat, d=d, **k)


def portal_romanico(q, sc, z0, zn, r0, ordens, passo, recuo, d, mat):
    """Portal rasgado na parede: arquivoltas em degrau para dentro, colunelos com base e capitel nos ângulos."""
    c = [arco(sc, 2 * (r0 + passo * (ordens - i)), z0, zn, k=16) for i in range(ordens + 1)]
    for i in range(ordens):
        dd = d - recuo * i
        q.nicho(c[i], dd, recuo, mat)
        anel = Polygon(c[i]).difference(Polygon(c[i + 1]))
        for g in getattr(anel, "geoms", [anel]):
            q._tampa(shapely.geometry.polygon.orient(g), dd - recuo, mat, q.ed)
        r = r0 + passo * (ordens - i)
        q.arco_tubo(sc, zn, r - 0.075, 0.075, dd - recuo + 0.07, mat, k=16, kt=3)
        for sg in (-1, 1):
            s = sc + sg * (r - 0.095)
            dc = dd - recuo + 0.095
            q.quadrado(s, dc, [(0.095, 0.095, z0 - 0.05), (0.095, 0.095, z0 + 0.72), (0.11, 0.11, z0 + 0.76), (0.08, 0.08, z0 + 0.86)], mat, topo=False)
            q.torneado(s, dc, [(0.072, z0 + 0.82), (0.066, zn - 0.36), (0.085, zn - 0.33), (0.07, zn - 0.30)], mat, k=8)
            q.quadrado(s, dc, [(0.065, 0.065, zn - 0.31), (0.11, 0.11, zn - 0.13), (0.12, 0.12, zn - 0.10), (0.12, 0.12, zn)], mat)
    return c[-1], d - recuo * ordens


def pinaculo_garrafa(q, s, d, z, alt, mat, base=0.36):
    """Pináculo de Santa Maria: plinto, corpo de garrafa, gola e bola com bico."""
    q.quadrado(s, d, [(base, base, z - 0.03), (base, base, z + alt * 0.12), (base * 0.8, base * 0.8, z + alt * 0.17), (base * 0.74, base * 0.74, z + alt * 0.30),
                      (base * 0.36, base * 0.36, z + alt * 0.56), (base * 0.30, base * 0.30, z + alt * 0.66)], mat)
    r = base * 0.62
    q.torneado(s, d, [(r * v, z + alt * u) for v, u in ((0.45, 0.65), (0.75, 0.68), (0.42, 0.71), (0.85, 0.78), (0.92, 0.84), (0.6, 0.91), (0.22, 0.95), (0, 1.0))], mat, k=10)


def igreja_anjos(m, cota):
    """Santa Maria dos Anjos: fachada românica a poente (azimute 262,5°), torre a sudoeste, capela-mor a nascente, capela
    caiada a sudeste com o oratório saliente (igreja_romanica_capela.png), sacristia a norte."""
    q = frame(m, 16.6, 262.25, 262.5)
    g, z0 = 66.05, 64.6
    # ---- fachada
    portal, W = arco(0.15, 2 * 1.62, g + 0.28, 69.35, k=16), 0.0
    fresta = janela(q, 0.13, 0.92, 72.68, 73.62, 0, 0.17, W, 0.4, GRA, sal=0.03, grade=(4, 4, FEV))
    q.pano([(-4.75, z0), (4.95, z0), (4.95, 73.65), (0, 75.95), (-4.75, 73.7)], W, GRA, [dict(poly=portal, prof=0.0, lado=GRA), fresta])
    dentro, dp = portal_romanico(q, 0.15, g + 0.28, 69.35, 0.90, 3, 0.24, 0.24, W, GRA)
    q.moldura(arco(0.15, 3.24, 69.3, 69.35, k=16), arco(0.15, 3.58, 69.3, 69.35, k=16), W - 0.02, W + 0.09, GRA)
    for sg in (-1, 1):  # impostas corridas
        q.caixa(*sorted((0.15 + sg * 1.58, 0.15 + sg * 1.92)), 69.22, 69.36, W - 0.02, W + 0.10, GRA)
    vao = ret(0.15 - 0.80, 0.15 + 0.80, g + 0.28, 69.18)
    q._tampa(Polygon(dentro).difference(Polygon(vao)), dp, GRA, q.ed)
    q.nicho(vao, dp, 0.30, GRA, SOM)
    folhas(q, 0.15 - 0.80, 0.15 + 0.80, g + 0.28, 69.18, dp - 0.26, MAA, linhas=3)
    q.caixa(-1.9, 2.5, g - 0.6, g + 0.29, -0.9, 1.35, LAJ, sem="tb")  # patim do portal
    q.faixa([(-5.0, 73.72), (0, 76.14), (5.25, 73.62)], 0.20, -0.45, 0.10, GRA)
    q.quadrado(0, -0.18, [(0.26, 0.24, 75.95), (0.26, 0.24, 76.25), (0.18, 0.17, 76.45), (0.22, 0.2, 76.52), (0.12, 0.12, 76.62)], GRA)
    cruz(q, 0, 76.6, -0.18, 1.40, GRA, 0.15, 0.50)

    # ---- nave
    linha = [(-5.12, 73.42), (0, 75.86), (5.32, 73.38)]
    telhado(q, -17.1, -0.40, linha)
    S, N = q.lado(-4.75, -1), q.lado(4.95, 1)
    vs = [janela(S, -10.55, 0.92, 71.12, 72.78, 0, 0.14, 0, 0.35, GRE, sal=0.03, grade=(3, 5, FEV)),
          dict(poly=ret(-5.98, -5.88, 71.6, 72.85), prof=0.4, fundo=SOM, lado=GRE)]
    zp = 66.72
    pta = [(-10.98, zp), (-10.12, zp), (-10.12, 68.85), (-10.25, 69.08), (-10.55, 69.24), (-10.85, 69.08), (-10.98, 68.85)]
    vs.append(dict(poly=pta, prof=0.35, fundo=SOM, lado=GRE))
    folhas(S, -10.98, -10.12, zp, 68.86, -0.32, MAA, linhas=1, n=1)
    for a in (-11.16, -10.12):
        S.caixa(a, a + 0.18, 68.72, 68.86, -0.02, 0.08, GRE)
    S.pano(ret(-17.4, 0.0, z0, 73.40), 0, GRE, vs)
    beira(S, -17.4, -4.0, 73.08, 73.32, 0.30, 0, GRE, passo=0.68, inicio=0.3, w=0.2, h=0.26, sal=0.26)
    vn = [janela(N, c, 0.30, 70.9, 72.3, 0, 0.12, 0, 0.4, GRE, sal=0.02, fundo=SOM) for c in (-4.5, -9.0)]
    N.pano(ret(-17.4, 0.0, z0, 73.36), 0, GRE, vn)
    beira(N, -17.4, -0.4, 73.04, 73.28, 0.30, 0, GRE, passo=0.68, inicio=0.3, w=0.2, h=0.26, sal=0.26)
    E = q.em(0, -17.4, 1)
    E.pano([(-4.95, z0), (4.75, z0), (4.75, 73.75), (0, 76.06), (-4.95, 73.68)], 0, GRE)
    E.faixa([(-5.25, 73.72), (0, 76.24), (5.05, 73.78)], 0.22, -0.40, 0.10, GRE)
    q.quadrado(0, -17.25, [(0.2, 0.18, 76.05), (0.2, 0.18, 76.4), (0.1, 0.1, 76.5)], GRE)
    q.torneado(0, -17.25, [(0.1, 76.45), (0.24, 76.62), (0.2, 76.8), (0, 76.92)], GRE)
    # ---- capela-mor
    telhado(q, -24.1, -17.35, [(-3.92, 72.0), (0, 73.72), (3.92, 72.0)])
    for sg in (-1, 1):
        L = q.lado(sg * 3.55, sg)
        L.pano(ret(-24.0, -17.4, 62.6, 71.98), 0, GRE, [janela(L, -21.4, 0.30, 69.4, 70.8, 0, 0.12, 0, 0.4, GRE, sal=0.02, fundo=SOM)])
        beira(L, -24.0, -17.4, 71.68, 71.90, 0.28, 0, GRE, passo=0.66, inicio=0.3, w=0.2, h=0.26, sal=0.24)
    E = q.em(0, -24.0, 1)
    E.pano([(-3.55, 62.6), (3.55, 62.6), (3.55, 72.18), (0, 73.87), (-3.55, 72.18)], 0, GRE)
    E.faixa([(-3.95, 72.16), (0, 74.05), (3.95, 72.16)], 0.22, -0.40, 0.10, GRE)
    cruz(q, 0, 74.0, -23.85, 0.85, GRE, 0.13, 0.28)
    # ---- sacristia norte (nuvem: água de 71,2 a 69,6)
    N8 = q.lado(8.0, 1)
    q.lado(0, 1).perfil([(4.93, 71.25), (8.32, 69.62), (8.32, 69.49), (4.93, 71.12)], -17.5, -11.0, TEL)
    N8.pano(ret(-17.3, -11.2, 63.6, 69.72), 0, CAL, [janela(N8, -14.2, 0.7, 67.2, 68.3, 0, 0.16, 0, 0.3, grade=(3, 4, FER))])
    q.em(6.5, -11.2, 0).pano([(-1.6, 63.6), (1.5, 63.6), (1.5, 69.68), (-1.6, 71.14)], 0, CAL)
    q.em(6.5, -17.3, 1).pano([(-1.5, 63.6), (1.6, 63.6), (1.6, 71.14), (-1.5, 69.68)], 0, CAL)

    # ---- torre: fuste caiado entre pilastras, sineira de granito
    ts, td = -5.42, -1.85
    T = [q.em(ts, td, k) for k in range(4)]
    h1, h2 = 2.10, 1.86
    for k, F in enumerate(T):
        v = [janela(F, 0.05, 0.36, 72.28, 72.93, 0, 0.18, h1, 0.4, GRT, sal=0.03, fundo=SOM)] if k == 3 else []
        F.pano(ret(-h1, h1, 65.0, 75.2), h1, CALV, v)
        F.caixa(-1.36, 1.36, 65.0, 66.72, h1 - 0.03, h1 + 0.07, GRE, sem="tbed")
    for a in (-1, 1):
        for b in (-1, 1):
            c, w = h1 + 0.09 - 0.42, 0.42
            s, d = ts + a * c, td + b * c
            q.caixa(s - w, s + w, 66.98, 74.84, d - w, d + w, GRT, sem="bc")
            q.quadrado(s, d, [(w + 0.16, w + 0.16, 65.0), (w + 0.16, w + 0.16, 66.48), (w + 0.12, w + 0.12, 66.56), (w + 0.12, w + 0.12, 66.70), (w + 0.05, w + 0.05, 66.78),
                              (w + 0.07, w + 0.07, 66.88), (w - 0.01, w - 0.01, 67.0)], GRT, topo=False)
            q.quadrado(s, d, [(w - 0.01, w - 0.01, 74.80), (w + 0.05, w + 0.05, 74.88), (w + 0.05, w + 0.05, 75.0), (w + 0.12, w + 0.12, 75.12), (w + 0.12, w + 0.12, 75.22)], GRT, base=True)
            c2, w2 = h2 + 0.08 - 0.33, 0.33
            q.caixa(ts + a * c2 - w2, ts + a * c2 + w2, 76.0, 79.12, td + b * c2 - w2, td + b * c2 + w2, GRT, sem="bc")
            pinaculo_garrafa(q, ts + a * 1.86, td + b * 1.86, 79.6, 1.62, GRT)
    h = h1 + 0.09
    q.quadrado(ts, td, [(h, h, 75.18), (h + 0.02, h + 0.02, 75.50), (h + 0.10, h + 0.10, 75.56), (h + 0.14, h + 0.14, 75.68), (h + 0.36, h + 0.36, 75.80),
                        (h + 0.38, h + 0.38, 75.93), (h2, h2, 76.06)], GRT, base=True)
    paredes_sineira(q, ts, td, h2, h2, 76.0, 79.15, [(0.0, 1.08, 76.05, 77.98), (0, 1.08, 76.05, 77.98), (0.0, 1.05, 76.05, 78.02), (0.0, 1.05, 76.05, 78.02)], 0.55,
                    [GRV, GRT, GRT, CALV], mold=0.17, mat_m=GRT)
    h = h2 + 0.08
    q.quadrado(ts, td, [(h, h, 79.08), (h + 0.07, h + 0.07, 79.18), (h + 0.09, h + 0.09, 79.30), (h + 0.30, h + 0.30, 79.40), (h + 0.32, h + 0.32, 79.53), (h - 0.2, h - 0.2, 79.62)], GRT, base=True)
    for k in (0, 3):
        F = q.em(ts, td, k)
        sino(F, 0, 1.45, 76.62, 0.36)
        cabecalho(F, 0, 1.45, 77.22, 0.86, 1.05, 1.3)
    # agulha oitavada com gola, esfera armilar de ferro de 0,8 m e catavento
    q.torneado(ts, td, [(1.08, 79.55), (1.0, 79.75), (0.27, 83.62)], GRA, k=8, liso=False, k0=PI / 8)
    q.torneado(ts, td, [(0.34, 83.58), (0.36, 83.70), (0.25, 83.76), (0.21, 84.18), (0.31, 84.24), (0.31, 84.34), (0.17, 84.42), (0.25, 84.55), (0.17, 84.70), (0, 84.76)], GRT, k=8)
    esfera_armilar(q, ts, td, 85.12, 0.42)
    q.m.barra(q.p(ts, 84.7, td), q.p(ts, 87.45, td), 0.022, FER)
    V = q.em(ts, td)
    V.placa([(-0.42, 85.98), (-0.1, 85.88), (0.25, 85.98), (0.32, 86.18), (0.1, 86.11), (-0.05, 86.26), (-0.22, 86.11), (-0.42, 86.20)], -0.012, 0.012, FER, tras=True)
    V.caixa(-0.24, 0.24, 86.90, 86.94, -0.015, 0.015, FER)

    # ---- capela caiada a sudeste: cumeeira norte-sul, empena caiada a sul com cunhais, pináculos e cruz
    dc, hc = -15.70, 4.15
    C = q.lado(-10.55, -1)  # face sul; o «s» de C é o d da fachada
    cz = lambda x: 73.18 - 0.475 * abs(x)  # noqa: E731
    C.placa([(dc - hc - 0.35, cz(hc + 0.35)), (dc, cz(0)), (dc + hc + 0.35, cz(hc + 0.35)), (dc + hc + 0.35, cz(hc + 0.35) - 0.13), (dc, cz(0) - 0.13), (dc - hc - 0.35, cz(hc + 0.35) - 0.13)],
            -6.0, -0.35, TEL, tras=True)
    C.placa([(dc - 0.15, 73.12), (dc + 0.15, 73.12), (dc + 0.08, 73.28), (dc - 0.08, 73.28)], -5.9, -0.35, TEL)
    C.pano([(dc - hc, 65.4), (dc + hc, 65.4), (dc + hc, 71.12), (dc, 73.1), (dc - hc, 71.12)], 0, CAL)
    C.faixa([(dc - hc - 0.42, 71.28), (dc, 73.52), (dc + hc + 0.42, 71.28)], 0.16, -0.60, 0.42, GRT)
    C.faixa([(dc - hc - 0.25, 71.20), (dc, 73.36), (dc + hc + 0.25, 71.20)], 0.30, -0.45, 0.20, GRT)
    C.placa([(dc - 0.05, 71.42), (dc + 0.05, 71.42), (dc + 0.05, 71.60), (dc + 0.2, 71.60), (dc + 0.2, 71.70), (dc + 0.05, 71.70), (dc + 0.05, 71.86), (dc - 0.05, 71.86), (dc - 0.05, 71.70),
             (dc - 0.2, 71.70), (dc - 0.2, 71.60), (dc - 0.05, 71.60)], -0.01, 0.03, GRE)  # cruz embutida na empena
    C.quadrado(dc, -0.2, [(0.50, 0.32, 73.2), (0.46, 0.30, 73.86), (0.62, 0.42, 73.95), (0.62, 0.42, 74.05)], GRT)
    cruz(C, dc, 74.02, -0.2, 1.62, GRT, 0.20, 0.44, flor=False)
    for x in (dc + hc, dc - hc):
        sg = 1 if x > dc else -1
        C.quadrado(x - sg * 0.32, -0.32, [(0.52, 0.52, 65.4), (0.52, 0.52, 67.0), (0.42, 0.42, 67.12), (0.42, 0.42, 70.72), (0.47, 0.47, 70.78), (0.47, 0.47, 70.88), (0.62, 0.62, 71.04),
                                          (0.62, 0.62, 71.2)], GRT)
        C.quadrado(x - sg * 0.30, -0.3, [(0.36, 0.36, 71.15), (0.34, 0.34, 71.72), (0.46, 0.46, 71.80), (0.46, 0.46, 71.90)], GRT)
        pinaculo_garrafa(C, x - sg * 0.30, -0.3, 71.9, 1.15, GRT, base=0.36)
    # paredes de granito a poente (com janela) e a nascente
    P = q.em(-7.65, dc + hc, 0)
    P.pano(ret(-2.9, 2.9, 65.4, 71.10), 0, GRE, [janela(P, -0.95, 0.55, 68.35, 69.35, 0, 0.17, 0, 0.35, GRE, sal=0.03, grade=(2, 4, FER))])
    cornija(P, -2.7, 2.9, 70.90, 71.12, 0.28, GRE, niveis=2)
    P = q.em(-7.65, dc - hc, 1)
    P.pano(ret(-2.9, 2.9, 64.0, 71.10), 0, GRE)
    cornija(P, -2.9, 2.7, 70.90, 71.12, 0.28, GRE, niveis=2)
    q.em(-4.8, dc, 2).pano([(-hc, 71.0), (hc, 71.0), (0, 73.0)], -0.0, GRE)
    # oratório saliente, com janela-montra verde e empena contracurvada
    O = C  # noqa: E741
    fo, ho = 1.75, 1.25
    for sg in (-1, 1):
        O.lado(dc + sg * ho, sg).pano(ret(-0.02, fo, 65.4, 70.12), 0, CAL)
    jan = arco(dc, 1.02, 68.02, 69.62, 0.2, 8)
    ogiva = [(1.62, 70.22), (1.25, 70.26), (0.85, 70.42), (0.52, 70.75), (0.28, 71.08), (0, 71.28)]
    cur = [(dc + x, z) for x, z in ogiva] + [(dc - x, z) for x, z in reversed(ogiva[:-1])]
    O.pano([(dc - ho, 65.4), (dc + ho, 65.4)] + [p for p in cur if abs(p[0] - dc) <= ho + 0.01], fo, CAL, [dict(poly=jan, prof=0.22, fundo=VID, lado=CAN)])
    O.moldura(jan, [(dc - 0.70, 67.98), (dc + 0.70, 67.98), (dc + 0.70, 69.95), (dc + 0.35, 70.12), (dc, 70.42), (dc - 0.35, 70.12), (dc - 0.70, 69.95)], fo - 0.02, fo + 0.10, CAN)
    O.placa([(dc - 0.14, 70.30), (dc + 0.14, 70.30), (dc + 0.10, 70.75), (dc, 70.95), (dc - 0.10, 70.75)], fo - 0.02, fo + 0.14, CAN)
    O.grade(dc - 0.51, dc + 0.51, 68.02, 69.62, fo - 0.12, 1, 4, FEV, r=0.03, topo=lambda s: 69.62 + 0.2 * math.sqrt(max(0, 1 - ((s - dc) / 0.51) ** 2)))
    O.grade(dc - 0.51, dc + 0.51, 68.02, 69.62, fo - 0.13, 5, 0, FEV, r=0.014, topo=lambda s: 69.62 + 0.2 * math.sqrt(max(0, 1 - ((s - dc) / 0.51) ** 2)))
    O.perfil([(fo - 0.02, 67.62), (fo + 0.10, 67.66), (fo + 0.22, 67.84), (fo + 0.26, 67.86), (fo + 0.26, 67.98), (fo - 0.02, 67.98)], dc - 0.82, dc + 0.82, CAN)
    O.placa([(dc - 0.62, 65.6), (dc + 0.62, 65.6), (dc + 0.72, 67.64), (dc - 0.72, 67.64)], fo - 0.02, fo + 0.10, CAN)
    O.faixa(cur, 0.17, fo - 0.5, fo + 0.36, GRT)
    ta = [(1.60, 70.24), (0.8, 70.62), (0, 71.02)]
    ta = [(dc + x, z) for x, z in ta] + [(dc - x, z) for x, z in ta[1::-1]]
    O.placa(ta + [(x, z - 0.13) for x, z in ta[::-1]], 0.0, fo - 0.45, TEL)
    O.faixa([(dc + (x - dc) * 0.93, z - 0.13) for x, z in cur], 0.13, fo - 0.3, fo + 0.18, GRT)
    for sg in (-1, 1):
        O.quadrado(dc + sg * (ho - 0.17), fo - 0.17, [(0.40, 0.40, 65.4), (0.40, 0.40, 66.98), (0.33, 0.33, 67.12), (0.25, 0.25, 67.24), (0.25, 0.25, 69.98), (0.34, 0.34, 70.06), (0.34, 0.34, 70.16)],
                   GRT)
        O.quadrado(dc + sg * 0.98, fo + 0.05, [(0.2, 0.2, 70.3), (0.2, 0.2, 70.72), (0.26, 0.26, 70.78)], GRT)
        O.torneado(dc + sg * 0.98, fo + 0.05, [(0.12, 70.76), (0.24, 70.92), (0.2, 71.05), (0, 71.12)], GRT)
    O.quadrado(dc, fo + 0.05, [(0.34, 0.26, 71.1), (0.30, 0.24, 71.55), (0.5, 0.34, 71.66), (0.5, 0.34, 71.78)], GRT)
    cruz(O, dc, 71.75, fo + 0.05, 1.12, GRT, 0.16, 0.34)

    a = lambda s, d: q.p(s, 0, d)[:2]  # noqa: E731
    planta = [a(*v) for v in ((-8.2, 0.9), (5.4, 0.9), (5.4, -11.0), (8.4, -11.0), (8.4, -17.6), (4.1, -17.6), (4.1, -24.5), (-4.1, -24.5), (-4.1, -20.4), (-11.2, -20.4), (-11.2, -17.2), (-12.8, -17.2),
                              (-12.8, -14.0), (-11.2, -14.0), (-11.2, -11.1), (-5.2, -11.1), (-5.2, -4.4), (-8.2, -4.4))]
    lajeado = [a(*v) for v in ((5.4, 0.3), (6.0, 5.5), (-8.5, 6.5), (-13.8, 1.0), (-14.0, -20.0), (-11.0, -20.0), (-11.0, -17.0), (-12.5, -17.0), (-12.5, -14.2), (-11.0, -14.2), (-11.0, -11.3), (-4.8, -11.3),
                               (-4.8, -4.2), (-7.9, -4.2), (-7.9, 0.3))]
    return dict(planta=planta, lajeado=lajeado, ancora=q.p(ts, 86.0, td))


# ================================================================ Misericórdia


def igreja_misericordia(m, cota):
    """Misericórdia: fachada a poente (azimute 259,7°) sobre o adro murado, torre a norte com cachorrada e agulha cónica,
    portal lateral a sul com o relevo da Misericórdia, anexo a sudeste e sacristia a norte (igreja_rosacea.png,
    igreja_lateral_relevo.png; planos dos telhados da nuvem)."""
    q = frame(m, 3.4, 271.75, 259.7)
    g, zb = 65.5, 61.4
    # ---- fachada
    ros = [(-0.22 + 0.86 * math.cos(2 * PI * i / 24), 71.42 + 0.86 * math.sin(2 * PI * i / 24)) for i in range(24)]
    por = arco(-0.24, 1.48, g + 0.02, 67.58, k=12)
    q.pano([(-3.6, 63.6), (3.6, 63.6), (3.6, 72.85), (0, 74.36), (-3.6, 72.85)], 0, CAL, [dict(poly=ros, prof=0.32, fundo=VID, lado=GRM), dict(poly=por, prof=0.45, fundo=SOM, lado=GRM)])
    c = lambda r, k=24: [(-0.22 + r * math.cos(2 * PI * i / k), 71.42 + r * math.sin(2 * PI * i / k)) for i in range(k)]  # noqa: E731
    q.moldura(ros, c(1.09), -0.02, 0.08, GRM)
    q.moldura(c(0.93), c(1.03), 0.07, 0.12, GRM)
    # vitral de doze pétalas (contadas na fotografia desenrolada) à volta de um óculo pequeno, em chumbo claro
    for i in range(12):
        t = 2 * PI * i / 12 + PI / 12
        u, v = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
        at = lambda r, x: q.p(-0.22 + u[0] * r + v[0] * x, 71.42 + u[1] * r + v[1] * x, -0.29)  # noqa: E731,B023
        m.barra(at(0.18, 0), at(0.62, 0), 0.013, CHU)
        for sg in (-1, 1):
            m.barra(at(0.62, 0), at(0.78, sg * 0.10), 0.012, CHU)
        w = np.array([math.cos(t + PI / 12), math.sin(t + PI / 12)])
        top = q.p(-0.22 + w[0] * 0.85, 71.42 + w[1] * 0.85, -0.29)
        for tt, sg in ((t, 1), (t + PI / 6, -1)):
            uu, vv = np.array([math.cos(tt), math.sin(tt)]), np.array([-math.sin(tt), math.cos(tt)])
            m.barra(q.p(-0.22 + uu[0] * 0.78 + sg * vv[0] * 0.10, 71.42 + uu[1] * 0.78 + sg * vv[1] * 0.10, -0.29), top, 0.012, CHU)
        t0, t1 = 2 * PI * i / 12, 2 * PI * (i + 1) / 12
        m.barra(q.p(-0.22 + 0.18 * math.cos(t0), 71.42 + 0.18 * math.sin(t0), -0.29), q.p(-0.22 + 0.18 * math.cos(t1), 71.42 + 0.18 * math.sin(t1), -0.29), 0.013, CHU)
    q.moldura(por, arco(-0.24, 2.06, g + 0.0, 67.58, k=12), -0.02, 0.09, GRM)
    folhas(q, -0.98, 0.50, g + 0.02, 67.55, -0.38, MAV, linhas=2)
    q.placa(arco(-0.24, 1.46, 67.56, 67.58, k=12), -0.40, -0.33, MAV)
    for a, b in ((-3.6, -1.27), (0.79, 3.6)):
        q.caixa(a, b, 63.6, 66.02, -0.02, 0.06, GRM, sem="tbed")
    for sg in (-1, 1):
        q.quadrado(sg * 3.55, -0.2, [(0.32, 0.36, 61.6), (0.32, 0.36, 66.15), (0.27, 0.31, 66.25), (0.27, 0.31, 71.98), (0.33, 0.37, 72.04), (0.33, 0.37, 72.12), (0.40, 0.44, 72.22), (0.40, 0.44, 72.34),
                                    (0.34, 0.38, 72.40), (0.34, 0.38, 72.85)], GRM, topo=False)
    emp = lambda s: 74.55 - 0.445 * abs(s)  # noqa: E731
    q.faixa([(-4.0, emp(4.0)), (0, 74.55), (4.0, emp(4.0))], 0.24, -0.55, 0.34, GRM)
    cachorros(q, [(s, emp(s) - 0.20 - 0.05) for s in (-3.6, -2.85, -1.9, -0.95, 0, 0.95, 1.9, 2.85, 3.6)], 0, GRM, w=0.22, h=0.36, sal=0.30)
    q.quadrado(0, -0.1, [(0.24, 0.24, 74.3), (0.24, 0.24, 74.72), (0.15, 0.15, 74.9)], GRM)
    cruz(q, 0, 74.85, -0.1, 1.22, GRM, 0.12, 0.42, flor=False)

    # ---- nave e capela-mor
    for a, b, bs in ((-13.95, -8.66, 4.05), (-8.66, -5.30, 3.42), (-5.30, -0.5, 4.05)):  # o beirado interrompe-se no portal lateral
        telhado(q, a, b, [(-bs, 74.08 - bs * 1.8 / 4.05), (0, 74.08), (4.05, 72.28)])
    telhado(q, -18.75, -13.9, [(-3.6, 71.25), (0, 72.85), (3.6, 71.25)])
    q.em(0, -13.95, 1).pano([(-3.6, 71.0), (3.6, 71.0), (3.6, 72.3), (0, 73.95), (-3.6, 72.3)], 0, CAL)
    E = q.em(0, -18.6, 1)
    E.pano([(-3.25, 62.4), (3.25, 62.4), (3.25, 71.4), (0, 72.9), (-3.25, 71.4)], 0, CAL)
    E.faixa([(-3.7, 71.32), (0, 73.05), (3.7, 71.32)], 0.2, -0.35, 0.14, GRM)
    dcp = -6.98
    for sg in (-1, 1):
        L = q.lado(sg * 3.6, sg)
        v = []
        if sg < 0:
            v = [dict(poly=ret(dcp - 0.93, dcp + 0.93, 66.0, 69.45), prof=0.30, fundo=SOM, lado=GRM), janela(L, -9.45, 0.56, 68.1, 69.85, 0, 0.14, 0, 0.35, grade=(3, 6, FER), mat=GRM)]
            v.append(dict(poly=arco(dcp, 1.0, 70.90, 72.28, k=12), prof=0.0))
        L.pano(ret(-13.95, 0, 64.8 if sg < 0 else zb, 72.3), 0, CAL, v)
        for a, b in ((-13.95, -8.66), (-5.30, -0.45)) if sg < 0 else ((-13.95, -0.45),):
            beira(L, a, b, 71.98, 72.22, 0.30, 0, GRM)
        cachorros(L, [d for d in (-0.85, -1.6, -2.35, -3.12, -3.9, -4.68, -5.35, -8.78, -9.45, -10.12, -10.85, -11.55, -12.22, -12.9, -13.6)], 72.0, GRM, w=0.2, h=0.3, sal=0.28)
        L2 = q.lado(sg * 3.25, sg)
        L2.pano(ret(-18.6, -13.95, 62.4, 71.25), 0, CAL, [janela(L2, -16.4, 0.7, 68.9, 70.0, 0, 0.15, 0, 0.3, grade=(3, 4, FER), mat=GRM)])
        beira(L2, -18.6, -13.95, 70.98, 71.2, 0.28, 0, GRM)
    L = q.lado(-3.6, -1)
    L.caixa(-8.5, -5.5, 64.8, 66.0, -0.02, 0.16, LAJ, sem="b")
    for a, b in ((-5.5, 0.0), (-10.0, -8.5)):
        L.caixa(a, b, 64.8, 66.06, -0.02, 0.06, GRM, sem="tbed")

    # ---- portal lateral, com o relevo no nicho de concha
    folhas(L, dcp - 0.93, dcp + 0.93, 66.0, 68.52, -0.27, MAV, linhas=3)
    folhas(L, dcp - 0.93, dcp + 0.93, 68.62, 69.45, -0.27, MAV, linhas=1)
    L.caixa(dcp - 0.93, dcp + 0.93, 68.50, 68.63, -0.29, -0.17, MAV, sem="ted")
    for sg in (-1, 1):
        s = dcp + sg * 1.27
        L.caixa(*sorted((dcp + sg * 0.93, dcp + sg * 1.06)), 65.6, 69.5, -0.02, 0.10, GRM, sem="tb")
        L.quadrado(s, 0.08, [(0.31, 0.20, 65.3), (0.31, 0.20, 66.28), (0.25, 0.14, 66.42), (0.23, 0.12, 69.60), (0.28, 0.17, 69.64), (0.28, 0.17, 69.72), (0.34, 0.23, 69.80), (0.34, 0.23, 69.90)], GRM)
        s = dcp + sg * 1.33
        L.quadrado(s, 0.06, [(0.22, 0.16, 70.72), (0.19, 0.13, 70.80), (0.19, 0.13, 72.52), (0.27, 0.22, 72.60), (0.27, 0.22, 72.68), (0.42, 0.32, 72.78), (0.42, 0.32, 72.90)], GRM)
        L.quadrado(s, 0.06, [(0.17, 0.17, 72.88), (0.17, 0.17, 73.06), (0.10, 0.10, 73.12), (0.19, 0.19, 73.26), (0.16, 0.16, 73.36), (0.03, 0.03, 73.86)], GRM)
        n = dcp + sg * 0.70  # colunelos do nicho
        L.quadrado(n, 0.05, [(0.15, 0.12, 70.72), (0.15, 0.12, 70.88), (0.10, 0.08, 70.96), (0.09, 0.07, 72.14), (0.15, 0.13, 72.22), (0.15, 0.13, 72.32)], GRM)
    L.caixa(dcp - 1.55, dcp + 1.55, 69.45, 69.62, -0.02, 0.10, GRM, sem="tb")
    L.caixa(dcp - 1.52, dcp + 1.52, 69.60, 70.42, -0.02, 0.13, GRM, sem="tb")
    L.caixa(dcp - 0.95, dcp + 0.95, 69.98, 70.30, 0.10, 0.16, GRM, sem="t")
    cornija(L, dcp - 1.72, dcp + 1.72, 70.42, 70.74, 0.42, mat=GRM)
    k = [(dcp + 1.10 * math.cos(PI * i / 14), 72.70 + 1.10 * math.sin(PI * i / 14)) for i in range(15)]
    nic = arco(dcp, 1.0, 70.90, 72.28, k=12)
    L.placa([(dcp - 1.10, 70.72), (dcp + 1.10, 70.72)] + k, -0.35, 0.02, CAL, furos=[nic], tras=True)
    L.nicho(nic, 0.02, 0.32, GRM, GRM)
    L.moldura(arco(dcp, 1.12, 72.26, 72.30, k=12), arco(dcp, 1.56, 72.26, 72.30, k=12), 0.0, 0.14, GRM)
    L.faixa([(dcp + (x - dcp) * 1.13, 72.70 + (z - 72.70) * 1.13) for x, z in k], 0.15, -0.45, 0.30, GRM)
    L.faixa([(dcp + (x - dcp) * 1.02, 72.70 + (z - 72.70) * 1.02) for x, z in k], 0.10, -0.2, 0.18, GRM)
    for i in range(9):  # concha
        t = PI * (i + 0.5) / 9
        m.barra(L.p(dcp, 72.25, -0.26), L.p(dcp + 0.46 * math.cos(t), 72.30 + 0.44 * math.sin(t), -0.18), 0.035, REL, k=5)
    # relevo: Virgem do manto com dois anjos e os protegidos (volumes torneados simples)
    d = -0.16
    L.torneado(dcp, d, [(0.30, 70.90), (0.26, 71.2), (0.17, 71.55), (0.20, 71.78), (0.09, 71.92), (0.07, 71.96)], REL, k=10)
    L.esfera(dcp, 72.06, d + 0.03, 0.11, REL)
    for sg in (-1, 1):
        L.torneado(dcp + sg * 0.31, d, [(0.16, 70.90), (0.15, 71.15), (0.08, 71.38), (0, 71.4)], REL, k=8)
        L.esfera(dcp + sg * 0.31, 71.46, d + 0.04, 0.09, REL, k=8)
        L.placa([(dcp + sg * 0.12, 71.80), (dcp + sg * 0.42, 71.40), (dcp + sg * 0.46, 71.72), (dcp + sg * 0.30, 72.05), (dcp + sg * 0.10, 71.95)], d - 0.12, d + 0.08, REL)
        L.esfera(dcp + sg * 0.29, 72.18, d + 0.03, 0.09, REL, k=8)
    L.quadrado(dcp, 0.05, [(0.20, 0.18, 73.85), (0.15, 0.14, 74.08), (0.28, 0.24, 74.16), (0.28, 0.24, 74.24), (0.12, 0.12, 74.34)], GRM)
    cruz(L, dcp, 74.3, 0.05, 1.05, GRM, 0.12, 0.32, flor=False)

    # ---- anexo a sudeste, com empena a sul
    A = q.lado(-5.55, -1)
    da = -11.95
    A.pano([(da - 2.1, 64.8), (da + 2.1, 64.8), (da + 2.1, 69.2), (da, 70.58), (da - 2.1, 69.2)], 0, CAL)
    A.placa([(da - 2.4, 69.05), (da, 70.62), (da + 2.4, 69.05), (da + 2.4, 68.92), (da, 70.49), (da - 2.4, 68.92)], -2.0, -0.1, TEL)
    A.faixa([(da - 2.5, 69.08), (da, 70.74), (da + 2.5, 69.08)], 0.2, -0.25, 0.16, GRM)
    q.em(-4.6, da + 2.1, 0).pano(ret(-0.95, 1.02, 64.8, 69.12), 0, CAL)
    q.em(-4.6, da - 2.1, 1).pano(ret(-1.02, 0.95, 64.8, 69.12), 0, CAL)
    A.caixa(da + 1.78, da + 2.14, 64.8, 69.12, -0.36, 0.04, GRM, sem="tbec")
    cruz(A, da, 70.68, -0.05, 0.92, GRM, 0.11, 0.26)
    # ---- sacristia norte (nuvem: água de 71,2 a 69,4)
    q.lado(0, 1).perfil([(3.58, 71.35), (10.0, 69.4), (10.0, 69.27), (3.58, 71.22)], -17.6, -9.0, TEL)
    B = q.lado(9.7, 1)
    B.pano(ret(-17.4, -9.2, 60.8, 69.4), 0, CAL, [janela(B, c_, 0.8, 66.4, 67.7, 0, 0.17, 0, 0.3, grade=(3, 4, FER), mat=GRM) for c_ in (-15.4, -11.4)])
    q.em(6.65, -9.2, 0).pano([(-3.05, 60.8), (3.05, 60.8), (3.05, 69.38), (-3.05, 71.2)], 0, CAL)
    q.em(6.65, -17.4, 1).pano([(-3.05, 60.8), (3.4, 60.8), (3.4, 71.3), (-3.05, 69.38)], 0, CAL)

    # ---- torre
    ts, td, h = 5.36, -1.80, 1.78
    T = [q.em(ts, td, k_) for k_ in range(4)]
    for k_, F in enumerate(T):
        v = [janela(F, -0.22, 0.66, 69.12, 69.62, 0.33, 0.19, h, 0.35, sal=0.04, mat=GRM)] if k_ == 0 else []
        F.pano(ret(-h, h, zb, 73.0), h, CAL, v)
        F.caixa(-h, h, zb, 66.68, h - 0.02, h + 0.06, GRM, sem="tb")
        F.caixa(-1.42, 1.42, 72.30, 72.46, h - 0.02, h + 0.06, GRM, sem="ted")
        cachorros(F, [i * (h - 0.09) / 2 for i in (-2, -1, 0, 1, 2)], 76.98, GRM, d=h, w=0.34, h=0.80, sal=0.52)  # 5 por face
    for a in (-1, 1):
        for b in (-1, 1):
            q.caixa(ts + a * 1.63 - 0.20, ts + a * 1.63 + 0.20, 66.65, 77.0, td + b * 1.63 - 0.20, td + b * 1.63 + 0.20, GRM, sem="bc")
            q.quadrado(ts + a * (h + 0.16), td + b * (h + 0.16), [(0.12, 0.12, 76.20), (0.22, 0.22, 76.45), (0.33, 0.33, 76.70), (0.33, 0.33, 76.97)], GRM, base=True, topo=False)
    paredes_sineira(q, ts, td, h, h, 73.0, 77.0, [(0.02, 0.96, 73.48, 74.78)] * 4, 0.5, CAL, mold=0.19, mat_m=GRM)
    for F in T:  # peitoril
        F.caixa(-0.62, 0.62, 73.30, 73.49, h - 0.03, h + 0.09, GRM, sem="t")
    q.quadrado(ts, td, [(2.28, 2.28, 76.95), (2.32, 2.32, 77.0), (2.32, 2.32, 77.17), (2.2, 2.2, 77.24)], GRM, base=True)
    q.torneado(ts, td, [(1.50, 77.2), (1.42, 77.45), (0.16, 81.75)], GRA, k=16)
    q.torneado(ts, td, [(0.18, 81.72), (0.2, 81.8), (0.11, 81.86), (0.17, 81.98), (0.12, 82.1), (0, 82.25)], GRM, k=8)
    for k_ in (0, 3):
        F = q.em(ts, td, k_)
        sino(F, 0.02, 1.38, 73.82, 0.34)
        cabecalho(F, 0.02, 1.38, 74.40, 0.72, 0.62, 1.1)

    # ---- adro: terrapleno murado, com capeamento e gradeamento verde
    d1 = 1.18
    q.caixa(-7.6, 7.35, zb, g - 0.13, -0.05, d1, MUR, sem="tbc")
    q.caixa(-7.6, 7.35, g - 0.14, g, -0.05, d1 + 0.05, LAJ, sem="tb")
    f0, f1, df = -3.75, 6.75, d1 - 0.12
    for z, r in ((g + 0.10, 0.016), (g + 0.66, 0.012), (g + 0.86, 0.022)):
        m.barra(q.p(f0, z, df), q.p(f1, z, df), r, FEV)
        m.barra(q.p(f1, z, df), q.p(f1, z, 0.1), r, FEV)
    n = 80
    for i in range(n + 1):
        s = f0 + (f1 - f0) * i / n
        m.barra(q.p(s, g if i % 16 == 0 else g + 0.10, df), q.p(s, g + 0.86, df), 0.024 if i % 16 == 0 else 0.013, FEV)
    a = lambda s, d: q.p(s, 0, d)[:2]  # noqa: E731
    planta = [a(*v) for v in ((-4.2, 1.3), (7.7, 1.3), (7.7, -4.2), (4.2, -4.2), (4.2, -9.0), (10.1, -9.0), (10.1, -17.7), (3.8, -17.7), (3.8, -19.0), (-3.9, -19.0), (-3.9, -14.4), (-5.9, -14.4), (-5.9, -9.6), (-4.2, -9.6))]
    lajeado = [a(*v) for v in ((-3.6, 1.1), (-7.6, 1.1), (-9.0, -4.0), (-8.0, -14.2), (-5.6, -14.2), (-5.6, -9.9), (-3.6, -9.9))]
    # a rua passa rente ao muro do adro (o MDT espalhava o terrapleno para a frente do muro, em picos)
    o2, tx = np.array(a(0, 0)), np.array(a(1, 0)) - np.array(a(0, 0))
    rua = lambda x, y: np.interp((np.asarray(x) - o2[0]) * tx[0] + (np.asarray(y) - o2[1]) * tx[1], np.arange(-9, 12, 2.0), [64.85, 64.6, 64.4, 64.15, 63.95, 63.7, 63.5, 63.2, 62.95, 62.7, 62.5])  # noqa: E731
    ter = [(Polygon([a(*v) for v in ((-7.55, 0.1), (7.3, 0.1), (7.3, 2.6), (-7.55, 2.6))]), rua, dict(margem=0.5, so_baixar=True))]
    pts = [a(s, d) for s in np.arange(-7.6, 7.5, 1.0) for d in (0.05, 1.0, 1.5, 2.6)]
    return dict(planta=planta, lajeado=lajeado, ancora=q.p(ts, 83.6, td), terreno=ter, pontos=pts)


# ================================================================ Bom Jesus


def capela_bom_jesus(m, cota):
    """Capela militar do Bom Jesus: fachada a sudeste (azimute 113°) com portal de pilastras jónicas, frontão quebrado de
    volutas, janela com edícula, coroa real sob a cruz e bolas nos cunhais (r2_d.png; cotas da nuvem)."""
    q = frame(m, 17.3, -207.85, 113.0)
    g, zb, W = 73.3, 72.2, -1.10
    emp = lambda s: 84.12 - 0.47 * abs(s)  # noqa: E731
    # ---- fachada
    por = arco(0, 1.76, g + 0.28, 76.74, k=14)
    v = [dict(poly=por, prof=1.0, fundo=SOM, lado=CAN), janela(q, 0, 0.92, 80.45, 82.35, 0, 0.0001, W, 0.45, sal=-0.02, grade=(5, 9, FER))]
    for sg in (-1, 1):
        v.append(janela(q, sg * 3.12, 0.84, 74.88, 76.55, 0, 0.0001, W, 0.40, sal=-0.02, grade=(5, 8, FER)))
    q.pano([(-4.6, zb), (4.6, zb), (4.6, 81.5), (0, 83.65), (-4.6, 81.5)], W, CAL, v)
    for sg in (-1, 1):  # janelas altas gradeadas, com moldura larga, friso e cornija
        s = sg * 3.12
        q.moldura(ret(s - 0.42, s + 0.42, 74.88, 76.55), ret(s - 0.74, s + 0.74, 74.42, 76.86), W - 0.03, W + 0.14, CAN)
        q.caixa(s - 0.70, s + 0.70, 76.84, 77.12, W - 0.03, W + 0.10, CAN, sem="tb")
        cornija(q, s - 0.95 if sg > 0 else s - 0.78, s + 0.78 if sg > 0 else s + 0.95, 77.10, 77.34, 0.30, d=W)
        q.caixa(s - 0.80, s + 0.80, 74.34, 74.50, W - 0.03, W + 0.20, CAN, sem="t")
    # portal
    q.moldura(por, [(-1.25, g), (1.25, g), (1.25, 78.36), (-1.25, 78.36)], W - 0.03, W + 0.16, CAN)
    q.moldura(arco(0, 1.76, 76.72, 76.74, k=14), arco(0, 2.36, 76.72, 76.74, k=14), W + 0.10, W + 0.26, CAN)
    q.placa([(-0.15, 77.55), (0.15, 77.55), (0.22, 78.30), (-0.22, 78.30)], W + 0.10, W + 0.40, CAN)
    for sg in (-1, 1):
        q.caixa(*sorted((sg * 0.86, sg * 1.25)), 76.56, 76.80, W - 0.4, W + 0.30, CAN)  # impostas
        q.caixa(*sorted((sg * 0.88, sg * 1.18)), g, g + 0.85, W + 0.1, W + 0.26, CAN, sem="tb")
        q.caixa(*sorted((sg * 0.78, sg * 0.86)), g + 0.2, 76.70, W - 0.98, W - 0.18, MAE, sem="b")  # folhas abertas
        for s, w, sal in ((sg * 1.50, 0.20, 0.36), (sg * 2.05, 0.26, 0.52)):  # pilastra recuada e pilastra principal, com capitel jónico
            q.caixa(s - w, s + w, g + 1.05, 78.42, W - 0.03, W + sal, CAN, sem="tbc")
            q.quadrado(s, W + sal / 2 - 0.05, [(w + 0.12, sal / 2 + 0.17, zb), (w + 0.12, sal / 2 + 0.17, g + 0.55), (w + 0.05, sal / 2 + 0.1, g + 0.66), (w + 0.08, sal / 2 + 0.13, g + 0.80),
                                               (w + 0.02, sal / 2 + 0.06, g + 0.92), (w, sal / 2 + 0.05, g + 1.07)], CAN, topo=False)
            q.caixa(s - w - 0.04, s + w + 0.04, 78.38, 78.46, W - 0.03, W + sal + 0.05, CAN)
            for a in (-1, 1):
                voluta(q, s + a * w * 0.86, 78.58, 0.13, W + sal - 0.1, W + sal + 0.10, k=10)
            q.caixa(s - w - 0.09, s + w + 0.09, 78.68, 78.76, W - 0.03, W + sal + 0.12, CAN)
            q.caixa(s - w - 0.03, s + w + 0.03, 78.74, 79.56, W - 0.03, W + sal + 0.06, CAN, sem="tb")
    q.caixa(-1.4, 1.4, 78.34, 79.56, W - 0.03, W + 0.26, CAN, sem="t")
    q.caixa(-1.3, 1.3, 79.02, 79.10, W + 0.2, W + 0.33, CAN, sem="t")
    cornija(q, -2.62, 2.62, 79.52, 80.0, 0.92, d=W)
    for sg in (-1, 1):  # frontão quebrado: rampa curva que acaba em voluta
        q.placa([(sg * x, z) for x, z in ((2.55, 79.98), (0.72, 79.98), (0.72, 80.40), (0.98, 81.05), (1.24, 80.96), (1.42, 80.50), (1.75, 80.30), (2.55, 80.14))], W - 0.03, W + 0.62, CAN)
        voluta(q, sg * 0.98, 80.66, 0.43, W + 0.4, W + 0.80, k=18)
        q.quadrado(sg * 1.92, W + 0.36, [(0.20, 0.20, 80.0), (0.20, 0.20, 80.42), (0.15, 0.15, 80.62), (0.12, 0.12, 80.98), (0.2, 0.2, 81.04)], CAN)
        q.torneado(sg * 1.92, W + 0.36, [(0.10, 81.02), (0.22, 81.14), (0.25, 81.30), (0.17, 81.46), (0.05, 81.52), (0, 81.55)], CAN)
    # edícula da janela: ombreiras-pilastra, entablamento e frontão curvo
    q.moldura(ret(-0.46, 0.46, 80.45, 82.35), ret(-0.72, 0.72, 80.2, 82.6), W - 0.03, W + 0.20, CAN)
    for sg in (-1, 1):
        q.caixa(*sorted((sg * 0.70, sg * 1.02)), 80.2, 82.62, W - 0.03, W + 0.30, CAN, sem="tb")
    q.caixa(-1.04, 1.04, 82.58, 82.80, W - 0.03, W + 0.26, CAN, sem="t")
    cornija(q, -1.12, 1.12, 82.78, 83.0, 0.44, d=W)
    seg = [(1.28 * math.cos(t), 82.32 + 1.42 * math.sin(t)) for t in np.linspace(math.asin(0.68 / 1.42), PI - math.asin(0.68 / 1.42), 11)]
    q.placa(seg, W - 0.03, W + 0.12, CAN)
    q.faixa(seg, 0.17, W - 0.03, W + 0.46, CAN)
    # ---- cunhais: pilastras jónico-toscanas, troço de entablamento e bolas
    for sg in (-1, 1):
        s, w, d = sg * 4.33, 0.43, W - 0.18
        q.quadrado(s, d, [(w + 0.16, 0.62, zb), (w + 0.16, 0.62, g + 0.45), (w + 0.09, 0.55, g + 0.56), (w + 0.12, 0.58, g + 0.72), (w + 0.05, 0.50, g + 0.84), (w, 0.45, g + 1.0), (w, 0.45, 79.86),
                          (w + 0.06, 0.51, 79.92), (w + 0.06, 0.51, 80.08), (w + 0.03, 0.48, 80.12), (w + 0.16, 0.61, 80.46), (w + 0.16, 0.61, 80.62), (w, 0.45, 80.66), (w, 0.45, 81.10)], CAN)
        for i in range(4):  # friso de tríglifos por cima do capitel
            a = s - w + 0.06 + i * (2 * w - 0.12) / 4 + 0.03
            q.caixa(a, a + 0.13, 80.95, 81.45, d + 0.43, d + 0.51, CAN, sem="t")
        q.quadrado(s, d, [(w + 0.02, 0.47, 81.05), (w + 0.02, 0.47, 81.72), (w + 0.12, 0.57, 81.80), (w + 0.12, 0.57, 82.05), (w - 0.02, 0.43, 82.15), (w - 0.02, 0.43, 82.62), (w + 0.14, 0.60, 82.75),
                          (w + 0.14, 0.60, 82.88), (0.2, 0.2, 83.0)], CAN)
        q.torneado(s, d, [(0.18, 82.96), (0.15, 83.06), (0.22, 83.14)], CAN)
        q.esfera(s, 83.42, d, 0.38, CAN, k=14)
    # ---- empena: friso, cornija saliente
    q.placa([(-4.6, emp(4.6) - 0.05), (0, emp(0) - 0.05), (4.6, emp(4.6) - 0.05), (4.6, emp(4.6) - 0.80), (0, emp(0) - 0.80), (-4.6, emp(4.6) - 0.80)], W - 0.03, W + 0.16, CAN)
    q.faixa([(-5.35, emp(5.35)), (0, emp(0)), (5.35, emp(5.35))], 0.17, W - 0.5, W + 0.62, CAN)
    q.faixa([(-5.15, emp(5.15) - 0.15), (0, emp(0) - 0.15), (5.15, emp(5.15) - 0.15)], 0.15, W - 0.4, W + 0.40, CAN)
    # ---- coroa real de pedra sobre volutas, com a cruz
    dk = W - 0.05
    q.placa([(-1.30, 83.62), (0, 84.05), (1.30, 83.62), (1.22, 83.95), (0.98, 84.35), (0.62, 84.62), (0.52, 85.02), (-0.52, 85.02), (-0.62, 84.62), (-0.98, 84.35), (-1.22, 83.95)], dk - 0.28, dk + 0.28, CAN, tras=True)
    for sg in (-1, 1):
        for F in (q.em(0, dk, 0), q.em(0, dk, 1)):
            voluta(F, sg * 0.82, 84.20, 0.30, 0.2, 0.38, k=14)
        q.torneado(sg * 0.80, dk, [(0.10, 84.38), (0.22, 84.55), (0.16, 84.72), (0, 84.78)], CAN, k=8)
    q.placa([(-0.22, 84.15), (0.22, 84.15), (0.30, 84.55), (0.0, 84.9), (-0.30, 84.55)], dk + 0.2, dk + 0.36, CAN)  # cartela
    q.torneado(0, dk, [(0.40, 84.98), (0.50, 85.02), (0.50, 85.16), (0.44, 85.20), (0.54, 85.34)], CAN, k=16, topo=True)
    for i in range(8):  # florões e arcos da coroa
        t = PI / 4 * i
        x, y = math.cos(t), math.sin(t)
        q.esfera(0.53 * x, 85.42, dk + 0.53 * y, 0.105, CAN, k=6)
        c = [(0.53, 85.40), (0.60, 85.55), (0.50, 85.70), (0.28, 85.74), (0.0, 85.68)]
        for (r0, z0), (r1, z1) in zip(c[:-1], c[1:]):
            m.barra(q.p(r0 * x, z0, dk + r0 * y), q.p(r1 * x, z1, dk + r1 * y), 0.055, CAN)
    q.torneado(0, dk, [(0.46, 85.30), (0.38, 85.52), (0.16, 85.66), (0, 85.68)], CAN, k=12)
    q.esfera(0, 85.86, dk, 0.19, CAN, k=10)
    cruz(q, 0, 86.0, dk, 0.98, CAN, 0.13, 0.36, flor=True)

    # ---- nave
    telhado(q, -15.9, W - 0.3, [(-5.1, 81.60), (0, 83.82), (5.1, 81.60)], TEC)
    for sg in (-1, 1):
        L = q.lado(sg * 4.6, sg)
        v = [janela(L, c, 1.06, 77.5, 80.2, 0, 0.12, 0, 0.85, sal=0.03) for c in (-5.6, -10.3)]
        L.pano(ret(-15.9, W, zb, 81.1), 0, CAL, v)
        L.caixa(-15.9, W, 80.85, 81.12, -0.03, 0.07, CAN, sem="t")
        cornija(L, -15.9, W - 0.5, 81.10, 81.52, 0.42, niveis=4)
        L.caixa(-15.9, W, zb, g + 0.35, -0.03, 0.07, CAN, sem="tbed")
        L.quadrado(-15.5, -0.15, [(0.45, 0.32, zb), (0.45, 0.32, g + 0.5), (0.38, 0.25, g + 0.62), (0.38, 0.25, 80.0), (0.46, 0.33, 80.1), (0.46, 0.33, 80.2), (0.52, 0.39, 80.4), (0.52, 0.39, 80.5), (0.38, 0.25, 80.55),
                                  (0.38, 0.25, 81.2)], CAN, topo=False)
        q.quadrado(sg * 4.42, -15.5, [(0.36, 0.36, 81.4), (0.36, 0.36, 82.0), (0.50, 0.50, 82.1), (0.50, 0.50, 82.22)], CAN)
        q.torneado(sg * 4.42, -15.5, [(0.16, 82.2), (0.13, 82.32), (0.2, 82.4)], CAN)
        q.esfera(sg * 4.42, 82.70, -15.5, 0.36, CAN, k=12)
    B = q.em(0, -15.9, 1)
    B.pano([(-4.6, 80.0), (4.6, 80.0), (4.6, 81.8), (0, 83.9), (-4.6, 81.8)], 0, CAL)
    B.faixa([(-5.2, 81.72), (0, 84.10), (5.2, 81.72)], 0.24, -0.45, 0.15, CAN)
    q.quadrado(0, -15.65, [(0.26, 0.22, 83.9), (0.26, 0.22, 84.35), (0.14, 0.14, 84.5)], CAN)
    cruz(q, 0, 84.45, -15.65, 0.85, CAN, 0.12, 0.28)
    # ---- capela-mor
    telhado(q, -22.6, -15.85, [(-4.2, 80.42), (0, 82.02), (4.2, 80.42)], TEC)
    for sg in (-1, 1):
        L = q.lado(sg * 3.7, sg)
        L.pano(ret(-22.5, -15.9, zb, 80.1), 0, CAL, [janela(L, -19.2, 0.75, 76.9, 78.1, 0, 0.14, 0, 0.5, grade=(3, 5, FER))])
        cornija(L, -22.5, -15.9, 80.0, 80.35, 0.36)
        L.quadrado(-22.15, -0.12, [(0.42, 0.28, zb), (0.42, 0.28, g + 0.5), (0.35, 0.21, g + 0.62), (0.35, 0.21, 79.3), (0.45, 0.31, 79.45), (0.45, 0.31, 79.6), (0.35, 0.21, 79.65), (0.35, 0.21, 80.1)], CAN, topo=False)
        q.quadrado(sg * 3.55, -22.2, [(0.32, 0.32, 80.2), (0.32, 0.32, 80.75), (0.43, 0.43, 80.84), (0.43, 0.43, 80.94)], CAN)
        q.esfera(sg * 3.55, 81.30, -22.2, 0.31, CAN, k=10)
        q.torneado(sg * 3.55, -22.2, [(0.14, 80.9), (0.17, 81.05)], CAN, k=8)
    B = q.em(0, -22.5, 1)
    B.pano([(-3.7, zb), (3.7, zb), (3.7, 80.55), (0, 82.1), (-3.7, 80.55)], 0, CAL)
    B.faixa([(-4.25, 80.52), (0, 82.30), (4.25, 80.52)], 0.24, -0.4, 0.15, CAN)
    B.caixa(-3.3, 3.3, zb, g + 0.35, -0.03, 0.07, CAN, sem="tbed")
    cruz(q, 0, 82.2, -22.3, 0.95, CAN, 0.13, 0.3)
    # reforço caiado do lado norte, com capeamento de granito (r2_d)
    L = q.lado(4.6, 1)
    L.caixa(-16.9, -7.75, zb, 77.02, 0.0, 0.36, CAL, sem="tb")
    L.caixa(-16.95, -7.62, 77.0, 77.12, 0.0, 0.42, CAN, sem="t")
    # patim do portal: dois degraus baixos
    q.caixa(-3.1, 3.1, zb, g + 0.14, W + 0.0, W + 2.25, LAJ, sem="tb")
    q.caixa(-2.7, 2.7, g + 0.12, g + 0.29, W - 1.0, W + 1.75, LAJ, sem="tb")
    a = lambda s, d: q.p(s, 0, d)[:2]  # noqa: E731
    planta = [a(*v) for v in ((-5.2, 0.0), (5.4, 0.0), (5.4, -17.2), (4.4, -17.2), (4.4, -23.0), (-4.4, -23.0), (-4.4, -16.4), (-5.2, -16.4))]
    lajeado = [a(*v) for v in ((-5.2, -0.4), (-6.0, 5.0), (7.5, 5.0), (7.5, -16.0), (5.0, -16.0), (5.0, -0.4))]
    return dict(planta=planta, lajeado=lajeado, ancora=q.p(0, 87.9, dk))


# ================================================================ Senhor do Encontro (fotografias do Tiago, 28 dez. 2026)

# Alçado da frontaria em (S, z), S ≥ 0 a contar do eixo, retificado da fotografia de perto no plano de cada elemento e
# feito simétrico: aresta de cima da cornija, linha onde ela assenta na faixa de cantaria e contorno da parede caiada.
ENC_CORN_T = [(3.16, 79.44), (2.95, 79.45), (2.68, 79.475), (2.42, 79.54), (2.2, 79.645), (2.0, 79.80), (1.83, 80.0), (1.7, 80.25), (1.58, 80.55), (1.48, 80.78), (1.38, 80.93), (1.28, 81.0), (1.18, 80.985), (1.10, 80.91)]
ENC_CORN_B = [(2.885, 79.195), (2.68, 79.21), (2.5, 79.245), (2.3, 79.30), (2.13, 79.37), (1.98, 79.48), (1.85, 79.61), (1.75, 79.73), (1.655, 79.86), (1.56, 80.02), (1.49, 80.17), (1.425, 80.34), (1.355, 80.50), (1.28, 80.645)]
ENC_CIM_T = [(0, 82.31), (0.11, 82.29), (0.23, 82.20), (0.36, 82.05), (0.50, 81.92), (0.66, 81.825), (0.82, 81.775), (1.0, 81.75)]
ENC_CIM_B = [(0, 82.04), (0.08, 82.005), (0.17, 81.93), (0.28, 81.82), (0.40, 81.72), (0.50, 81.65), (0.60, 81.595), (0.70, 81.56)]
ENC_COLO = [(0.70, 81.56), (0.635, 81.45), (0.60, 81.33), (0.60, 81.18), (0.63, 81.04), (0.69, 80.92), (0.77, 80.81), (0.86, 80.735), (0.97, 80.685), (1.08, 80.66), (1.18, 80.65), (1.28, 80.645)]
ENC_CAL = [(0, 81.75), (0.09, 81.62), (0.20, 81.51), (0.365, 81.385), (0.34, 81.26), (0.345, 81.12), (0.38, 80.93), (0.46, 80.76), (0.57, 80.62), (0.70, 80.505), (0.85, 80.42), (1.0, 80.36), (1.13, 80.32),
           (1.165, 80.12), (1.235, 79.92), (1.34, 79.72), (1.49, 79.52), (1.67, 79.35), (1.89, 79.17), (2.07, 79.07), (2.27, 78.99)]
# perfil das cornijas: fração entre as duas linhas e d (filete, gola direita, filete, quarto de círculo)
ENC_PERFIL = [(0.0, -0.335), (0.03, -0.32), (0.15, -0.32), (0.18, -0.35), (0.25, -0.355), (0.38, -0.385), (0.52, -0.44), (0.64, -0.495), (0.73, -0.52), (0.76, -0.54), (0.86, -0.545), (0.94, -0.565), (1.0, -0.585)]


def _curva(p, passo):
    """Linha suave (Catmull-Rom centrípeta) pelos pontos p, com pontos a cada `passo` metros; passo inteiro = n.º de troços."""
    p = np.asarray(p, float)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    fina = []
    for i in range(1, len(q) - 2):
        a, b, c, d = q[i - 1:i + 3]
        t = np.linspace(0, 1, 12, endpoint=False)[:, None]
        fina.append(0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    fina = np.vstack([*fina, p[-1:]])
    u = np.r_[0, np.cumsum(np.hypot(*np.diff(fina, axis=0).T))]
    n = passo if isinstance(passo, int) else max(2, int(round(u[-1] / passo)))
    v = np.linspace(0, u[-1], n + 1)
    return np.c_[np.interp(v, u, fina[:, 0]), np.interp(v, u, fina[:, 1])]


def fita(q, T, B, perfil, tras, mat, topos=(False, False), voltas=(None, None)):
    """Cornija que segue um recorte: varre `perfil` [(fração de T para B, d)…] ao longo das linhas T (aresta de cima) e B
    (assento), com as costas em d = tras. topos: tapar as pontas com o perfil; voltas: d até onde a cornija vira a esquina
    e corre para trás, em cada ponta (a meia-esquadria já vem das linhas, que se afastam enquanto o perfil sai)."""
    T, B = np.asarray(T, float), np.asarray(B, float)
    pf = list(perfil) + [(1.0, tras), (0.0, tras)]
    g = [[q.p(*(a + (b - a) * f), d) for f, d in pf] for a, b in zip(T, B)]
    n, m = len(g), len(pf)
    fs = [[g[i][j], g[i][(j + 1) % m], g[i + 1][(j + 1) % m], g[i + 1][j]] for i in range(n - 1) for j in range(m) if j != len(perfil) - 1]
    # sentido: a face da frente (j = 1) tem de olhar para +d
    a = fs[1]
    nrm = np.cross(a[1] - a[0], a[3] - a[0])
    if nrm[:2] @ q.ed < 0:
        fs = [f[::-1] for f in fs]
    q.m.f += [(np.array(f), mat, True) for f in fs]
    for i, ponta, volta in ((0, topos[0], voltas[0]), (n - 1, topos[1], voltas[1])):
        fora = np.r_[q.es * np.sign(T[i][0] - T[n - 1 - i][0]), 0.0]
        if ponta:
            pol = Polygon([(f, d) for f, d in pf])
            for t in shapely.constrained_delaunay_triangles(pol).geoms:
                q.m.face([q.p(*(T[i] + (B[i] - T[i]) * f), d) for f, d in list(t.exterior.coords)[:3]], mat, fora=fora)
        if volta is not None:
            e = [(*(T[i] + (B[i] - T[i]) * f), d) for f, d in perfil]
            for (s0, z0, d0), (s1, z1, d1) in zip(e[:-1], e[1:]):
                q.m.face([q.p(s0, z0, d0), q.p(s1, z1, d1), q.p(s1, z1, volta), q.p(s0, z0, volta)], mat, fora=fora + [0, 0, -0.3], liso=True)
            if volta < tras:  # o cimo da volta, para lá das costas da empena
                s0, z0 = T[i]
                q.m.face([q.p(s0, z0, tras), q.p(s0, z0, volta), q.p(s0 - 0.5 * np.sign(s0), z0, volta), q.p(s0 - 0.5 * np.sign(s0), z0, tras)], mat, fora=[0, 0, 1])


def laje_curva(q, pol, d0, d1, mat, tras=True):
    """Extrusão de um polígono de contorno curvo, com os lados em sombreado suave."""
    pol = shapely.geometry.polygon.orient(pol)
    q._tampa(pol, d1, mat, q.ed)
    if tras:
        q._tampa(pol, d0, mat, -q.ed)
    for an in (pol.exterior, *pol.interiors):
        c = np.array(an.coords)
        for a, b in zip(c[:-1], c[1:]):
            e = b - a
            if np.hypot(*e) > 1e-6:
                q.m.face([q.p(*a, d0), q.p(*b, d0), q.p(*b, d1), q.p(*a, d1)], mat, fora=np.r_[q.es * e[1], -e[0]], liso=True)


def aros(q, contornos, mat):
    """Moldura modelada entre contornos com o mesmo número de pontos: [(contorno, d)…], de fora para dentro."""
    n = len(contornos[0][0])
    c = np.mean(contornos[-1][0], 0)
    for (A, da), (B, db) in zip(contornos[:-1], contornos[1:]):
        for i in range(n):
            j = (i + 1) % n
            f = [q.p(*A[i], da), q.p(*A[j], da), q.p(*B[j], db), q.p(*B[i], db)]
            m = (np.array(A[i]) + A[j]) / 2 - (np.array(B[i]) + B[j]) / 2  # de dentro para fora
            if np.hypot(*m) < 1e-6:
                m = c - np.array(A[i])
            nrm = np.cross(f[1] - f[0], f[2] - f[0]) + np.cross(f[2] - f[0], f[3] - f[0])
            # a face olha para a frente e, conforme sobe ou desce, para fora ou para dentro do vão
            alvo = q.ed * np.hypot(*m) + q.es * m[0] * np.sign(db - da)
            k = np.r_[alvo, m[1] * np.sign(db - da)]
            q.m.f.append((np.array(f if nrm @ k > 0 else f[::-1]), mat, True))


def quadrilobo(c, h, v, e, w, k=8):
    """Contorno quadrilobado: lóbulos até à meia largura h e à meia altura v, com um canto reto em e entre eles; w é o
    recuo do canto até ao arranque de cada lóbulo (0 = lóbulos a encontrarem-se em bico)."""
    t = np.linspace(0, PI / 2, k)
    q1 = [(e[0] + (h - e[0]) * math.cos(a), (e[1] - w) * math.sin(a)) for a in t] + [e] + [((e[0] - w) * math.cos(a), e[1] + (v - e[1]) * math.sin(a)) for a in t]
    q1 = q1[:-1]
    q2 = [(-x, y) for x, y in [(0.0, v)] + q1[::-1]][:-1]
    m = q1 + q2                                           # meia volta de cima, da direita para a esquerda
    return [(c[0] + x, c[1] + y) for x, y in m + [(-x, -y) for x, y in m]]


def ovalado(c, a, za, zb, r, zt, zf, k=8):
    """Contorno das janelinhas: retângulo de meia largura a, de za a zb, com arcos de meia largura r até zf e zt."""
    s = c
    cima = [(s + r * math.cos(t), zb + (zt - zb) * math.sin(t)) for t in np.linspace(0, PI, k)]
    baixo = [(s + r * math.cos(t), za + (za - zf) * math.sin(t)) for t in np.linspace(PI, 2 * PI, k)]
    return [(s + a, za), (s + a, zb), *cima, (s - a, zb), (s - a, za), *baixo]


def janela_recortada(q, dentro, fora, d, mat, sal=0.045, prof=0.34, fundo=SOM):
    """Moldura chata de granito com as arestas boleadas e vão escuro. Devolve o vão para o `pano`."""
    f, g = np.array(fora), np.array(dentro)
    c = f.mean(0)
    aros(q, [(f, d - 0.03), (f, d + sal - 0.015), (c + (f - c) * 0.97, d + sal), (g + (g - c) * 0.05, d + sal), (g, d + sal - 0.012), (g, d - 0.02)], mat)
    return dict(poly=[tuple(p) for p in dentro], prof=prof, fundo=fundo, lado=mat)


def capela_encontro(m, cota):
    """Capela do Senhor do Encontro (0.9): empena recortada em curva e contracurva, pilastras, pináculos, óculo
    quadrilobado, portal de cornija quebrada, janelinhas e sino, pelas fotografias enviadas pelo Tiago; corpo, beirado,
    cumeeira e empena de trás pela nuvem. O s do referencial cresce para a esquerda de quem olha (o sino fica em s > 0)."""
    q = frame(m, 23.0, -280.8, 301.0, 0.28)
    g, zb, W = 74.25, 73.0, -0.65
    F, LS, TR, FIM = -0.60, 2.82, -1.09, -10.65  # face da faixa, parede lateral, costas da empena, fim do corpo
    esp = lambda p: [(-s, z) for s, z in p]  # noqa: E731
    # ------------------------------------------------ empena
    ct, cb = _curva(ENC_CORN_T, 46), _curva(ENC_CORN_B, 46)
    it, ib = _curva(ENC_CIM_T, 18), _curva(ENC_CIM_B, 18)
    colo = _curva(ENC_COLO, 16)
    cal = np.vstack([_curva(ENC_CAL[:4], 7)[:-1], _curva(ENC_CAL[3:13], 18)[:-1], _curva(ENC_CAL[12:], 18)])
    meia_fora = np.vstack([ib[:-1], colo[:-1], cb[::-1]])  # do ápice até ao canto
    fora = Polygon([*meia_fora, (2.885, 78.88), (-2.885, 78.88), *esp(meia_fora[1:][::-1])])
    dentro = Polygon([*cal, (2.27, 78.8), (-2.27, 78.8), *esp(cal[1:][::-1])])
    faixa = fora.difference(dentro)
    laje_curva(q, faixa, TR, F, GCL)
    laje_curva(q, fora.difference(fora.buffer(-0.05)).intersection(shapely.box(-1.34, 80.5, 1.34, 82)), F - 0.02, F + 0.028, GCL, tras=False)
    q._tampa(shapely.geometry.polygon.orient(dentro.buffer(0.03)), TR + 0.02, CAL, -q.ed)
    fita(q, np.vstack([esp(it[1:][::-1]), it]), np.vstack([esp(ib[1:][::-1]), ib]), ENC_PERFIL, TR, GCL, voltas=(TR, TR))
    for sg in (-1, 1):
        A = lambda p: np.asarray(p) * [sg, 1]  # noqa: E731
        fita(q, A(ct), A(cb), ENC_PERFIL, TR, GCL, topos=(False, True), voltas=(FIM - 0.2, None))
        # enrolamento na ponta da voluta, a correr para trás
        s, z = ct[-1] + (0.035, -0.045)
        k = 10
        a = [(sg * (s + 0.055 * math.cos(2 * PI * i / k)), z + 0.055 * math.sin(2 * PI * i / k)) for i in range(k)]
        laje_curva(q, Polygon(a), TR, -0.305, GCL)
        q.placa([(sg * (s + 0.022 * math.cos(2 * PI * i / k)), z + 0.022 * math.sin(2 * PI * i / k)) for i in range(k)], -0.31, -0.285, GCL)
    # ------------------------------------------------ parede da frente
    vao = [(-0.69, g + 0.2), (0.69, g + 0.2)] + [tuple(p) for p in np.vstack([_curva([(0.69, 77.055), (0.59, 77.065), (0.46, 77.14), (0.31, 77.235), (0.17, 77.283), (0, 77.30)], 10), esp(_curva([(0.69, 77.055), (0.59, 77.065), (0.46, 77.14), (0.31, 77.235), (0.17, 77.283), (0, 77.30)], 10)[:-1][::-1])])]
    oc = (0.0, 79.235)
    qo = quadrilobo(oc, 0.40, 0.425, (0.215, 0.235), 0.0)
    vaos = [dict(poly=[(s * 1.02, z) for s, z in vao], prof=0.0), dict(poly=qo, prof=0.36, fundo=VID, lado=GCL)]
    for sg in (-1, 1):
        c = sg * 1.66
        vaos.append(janela_recortada(q, ovalado(c, 0.173, 75.365, 75.93, 0.135, 76.055, 75.245), ovalado(c, 0.307, 75.24, 76.055, 0.235, 76.19, 75.107), W, GCL))
        for z in (75.52, 75.76):
            m.barra(q.p(c - 0.18, z, W - 0.12), q.p(c + 0.18, z, W - 0.12), 0.011, FEV)
    contorno = Polygon([(-2.6, zb), (2.6, zb), (2.6, 78.9), (-2.6, 78.9)]).union(dentro.buffer(0.03).intersection(shapely.box(-9, 78.7, 9, 90)))
    q.pano(list(contorno.exterior.coords)[:-1], W, CAL, vaos)
    # óculo: moldura em dois boleados e grade
    r = lambda e: quadrilobo(oc, 0.617 * e, 0.645 * e, (0.44 * e, 0.46 * e), 0.135 * e)  # noqa: E731
    r2 = lambda e, w: quadrilobo(oc, 0.40 + e, 0.425 + e, (0.215 + e * 0.9, 0.235 + e * 0.9), w)  # noqa: E731
    aros(q, [(r(1.0), W - 0.03), (r(1.0), W + 0.05), (r(0.975), W + 0.07), (r(0.91), W + 0.07), (r(0.88), W + 0.045), (r2(0.105, 0.05), W + 0.05), (r2(0.085, 0.045), W + 0.085), (r2(0.05, 0.025), W + 0.09), (r2(0.015, 0.0), W + 0.05), (qo, W - 0.02)], GCL)
    q.grade(-0.38, 0.38, oc[1] - 0.40, oc[1] + 0.40, W - 0.16, 3, 3, FEV, r=0.016)
    # ------------------------------------------------ portal
    P = W + 0.05  # face das ombreiras
    jamba = Polygon([(-1.07, g - 0.1), (1.07, g - 0.1), (1.07, 77.43), (0.99, 77.45), (0.955, 77.52), (0.97, 77.62), (1.02, 77.69), (1.075, 77.73), (1.075, 77.80), (0.60, 77.99), (0.43, 78.08), (0.35, 78.05), (0.27, 78.0), (0.18, 78.005), (0.09, 78.07), (0, 78.2),
                     (-0.09, 78.07), (-0.18, 78.005), (-0.27, 78.0), (-0.35, 78.05), (-0.43, 78.08), (-0.60, 77.99), (-1.075, 77.80), (-1.075, 77.73), (-1.02, 77.69), (-0.97, 77.62), (-0.955, 77.52), (-0.99, 77.45), (-1.07, 77.43)])
    q.placa(list(jamba.exterior.coords)[:-1], W - 0.42, P, GCL, furos=[vao])
    # filete corrido por cima da verga e almofada do tímpano
    lin = _curva([(1.0, 77.385), (0.78, 77.385), (0.70, 77.355), (0.62, 77.355), (0.50, 77.42), (0.34, 77.51), (0.17, 77.56), (0, 77.575)], 16)
    lin = np.vstack([lin, esp(lin[:-1][::-1])])
    tubo = [(0.0, P - 0.01), (0.0, P + 0.025), (0.35, P + 0.04), (0.7, P + 0.035), (1.0, P + 0.012), (1.0, P - 0.01)]
    fita(q, lin + [0, 0.025], lin - [0, 0.03], tubo[1:5], P - 0.01, GCL, topos=(True, True))
    alm = _curva([(0.58, 77.72), (0.42, 77.86), (0.27, 77.835), (0.14, 77.86), (0, 77.95)], 10)
    for sg in (-1, 1):
        laje_curva(q, Polygon([(sg * s, z) for s, z in np.vstack([alm, [(0.0, 77.66)], [(0.2, 77.65), (0.40, 77.615), (0.58, 77.54)]])]).buffer(-0.006), P - 0.01, P + 0.022, GCL, tras=False)
        q.placa([(sg * s, z) for s, z in ((0.70, 77.46), (0.88, 77.46), (0.88, 77.58), (0.93, 77.70), (0.80, 77.72), (0.72, 77.62))], P - 0.01, P + 0.02, GCL)
        q.placa([(sg * s, z) for s, z in ((0.96, g + 0.35), (1.0, g + 0.35), (1.0, 76.98), (0.96, 76.98))], P - 0.01, P + 0.018, GCL)
        # cornija quebrada em duas volutas
        t = _curva([(1.32, 77.965), (1.18, 77.975), (1.0, 78.02), (0.83, 78.095), (0.69, 78.205), (0.555, 78.34), (0.44, 78.46), (0.34, 78.54), (0.26, 78.55)], 20)
        b = _curva([(1.075, 77.755), (0.96, 77.775), (0.83, 77.82), (0.71, 77.875), (0.60, 77.95), (0.51, 78.03), (0.45, 78.12), (0.41, 78.22), (0.385, 78.32)], 20)
        pf = [(f, W + 0.29 + (d + 0.32) * 0.95) for f, d in ENC_PERFIL]
        A = lambda p: np.asarray(p) * [sg, 1]  # noqa: E731
        fita(q, A(t), A(b), pf, W - 0.02, GCL, topos=(False, True), voltas=(W - 0.02, None))
        s, z = t[-1] + (0.03, -0.035)
        k = 10
        laje_curva(q, Polygon([(sg * (s + 0.042 * math.cos(2 * PI * i / k)), z + 0.042 * math.sin(2 * PI * i / k)) for i in range(k)]), W - 0.02, W + 0.305, GCL, tras=False)
        q.quadrado(sg * 0.88, P, [(0.20, 0.035, g - 0.1), (0.20, 0.035, g + 0.42), (0.185, 0.02, g + 0.45)], GCL)
    # porta de duas folhas com bandeira
    D = W - 0.40
    q.pano(vao, D, MAP, [])
    for sg in (-1, 1):
        a, b = sorted((sg * 0.012, sg * 0.685))
        q.caixa(a, b, g + 0.21, 76.56, D + 0.02, D + 0.06, MAP, sem="t")
        for z0, z1 in ((g + 0.33, 75.42), (75.54, 76.44)):
            q.moldura(ret(a + 0.13, b - 0.13, z0 + 0.04, z1 - 0.04), ret(a + 0.09, b - 0.09, z0, z1), D + 0.05, D + 0.08, MAP)
            q.caixa(a + 0.17, b - 0.17, z0 + 0.08, z1 - 0.08, D + 0.05, D + 0.078, MAP, sem="t")
        c = [(sg * s, z) for s, z in ((0.14, 76.78), (0.56, 76.78), (0.52, 76.90), (0.38, 77.0), (0.14, 77.10))]
        q.placa(c, D - 0.01, D + 0.045, MAP)
        q.placa(list(Polygon(c).buffer(-0.05).exterior.coords)[:-1], D + 0.03, D + 0.065, MAP)
    q.caixa(-0.69, 0.69, 76.56, 76.68, D + 0.01, D + 0.11, MAP, sem="t")
    # ------------------------------------------------ pilastras, soco, corpo, cornija dos lados e pináculos
    for sg in (-1, 1):
        def pilastra(c, d, base=True):
            if base:                     # atrás o terreno chega a 74,8 e a base ficava toda debaixo dele
                q.quadrado(c, d, [(0.41, 0.41, zb), (0.41, 0.41, 74.46), (0.385, 0.385, 74.49), (0.345, 0.345, 74.53), (0.345, 0.345, 74.57), (0.375, 0.375, 74.59), (0.385, 0.385, 74.63), (0.37, 0.37, 74.67), (0.325, 0.325, 74.70), (0.325, 0.325, 74.75), (0.30, 0.30, 74.78)], GCL, topo=False)
            q.quadrado(c, d, [(0.30, 0.30, 74.77 if base else zb), (0.30, 0.30, 78.57)], GCI, topo=False)
            q.quadrado(c, d, [(0.30, 0.30, 78.56), (0.335, 0.335, 78.57), (0.335, 0.335, 78.605), (0.305, 0.305, 78.615), (0.31, 0.31, 78.67), (0.345, 0.345, 78.71), (0.395, 0.395, 78.75), (0.41, 0.41, 78.79), (0.41, 0.41, 78.815), (0.43, 0.43, 78.83), (0.43, 0.43, 78.905)], GCL, base=True)
        pilastra(sg * 2.57, W - 0.27)
        pilastra(sg * 2.57, FIM + 0.33, base=False)
        L = q.lado(sg * LS, sg)
        # janela de cada lado, de moldura recortada
        c = -8.2
        v = janela_recortada(L, ovalado(c, 0.42, 76.72, 77.84, 0.30, 78.05, 76.51, 10), ovalado(c, 0.66, 76.52, 78.04, 0.50, 78.30, 76.25, 10), 0, GCL, sal=0.05)
        L.grade(c - 0.42, c + 0.42, 76.7, 77.86, -0.12, 3, 4, FEV, r=0.014)
        L.pano(ret(FIM + 0.1, W - 0.3, zb, 79.25), 0, CAL, [v])
        q.caixa(*sorted((sg * (LS - 0.1), sg * (LS + 0.045))), zb, 74.42, FIM + 0.7, W - 0.65, GCL, sem="tb")
        q.caixa(*sorted((sg * (LS - 0.1), sg * 2.885)), 78.9, 79.21, FIM - 0.05, TR + 0.02, GCL, sem="tfc")
        q.caixa(*sorted((sg * 2.27, sg * 2.6)), zb, 74.42, W - 0.1, W + 0.03, GCL, sem="tb")
        for d, dz in ((-0.895, 0.0), (-10.2, -0.41)):  # pináculos: plinto com capa, gola e vaso quadrado de ponta
            c, z = sg * 2.603, 79.3 if d > -5 else 79.0
            niv = lambda *v: [(a, a, h + dz) for a, h in v]  # noqa: E731
            q.quadrado(c, d, [(0.242, 0.242, z)] + niv((0.242, 80.13), (0.265, 80.15), (0.275, 80.19), (0.325, 80.255), (0.35, 80.275), (0.35, 80.345), (0.33, 80.355)), GCL)
            q.quadrado(c, d, niv((0.232, 80.34), (0.232, 80.425), (0.215, 80.44), (0.15, 80.455), (0.118, 80.51), (0.105, 80.58), (0.105, 80.645), (0.135, 80.655), (0.135, 80.69), (0.155, 80.76), (0.19, 80.83), (0.225, 80.885), (0.246, 80.95),
                                 (0.25, 81.02), (0.243, 81.09), (0.215, 81.125), (0.125, 81.135), (0.085, 81.24), (0.05, 81.42), (0.012, 81.67)), GCL)
        q.caixa(*sorted((sg * 0.55, sg * 2.26)), zb, g + 0.05, W - 0.1, W + 0.03, GCL, sem="tb")
    # ------------------------------------------------ telhado, empena de trás e cruz
    R0, R1 = TR + 0.03, FIM + 0.55
    linha = [(-3.50, 79.52), (0, 81.18), (3.50, 79.52)]
    telhado(q, R1, R0, linha, esp=0.12)
    n = int((R0 - R1) / 0.235)
    for sg in (-1, 1):  # telhas de canudo, uma fila por calha
        e = np.array([sg * 3.55, 79.52 - 0.024])
        c = np.array([0.0, 81.18])
        a = (c - e) / np.hypot(*(c - e))
        nn = np.array([-a[1], a[0]]) * (1 if a[0] > 0 else -1)
        for i in range(n):
            d = R1 + (i + 0.5) * (R0 - R1) / n
            an = [(0.078 * math.cos(t), 0.078 * math.sin(t)) for t in np.linspace(0, PI, 5)]
            A, B = ([q.p(*(p + nn * (v - 0.012)), d + u) for u, v in an] for p in (e, c - a * 0.1))
            for j in range(4):
                m.face([A[j], A[j + 1], B[j + 1], B[j]], TEL, fora=np.r_[q.es * nn[0], nn[1]] * math.sin((j + 0.5) * PI / 4) + np.r_[q.ed, 0] * math.cos((j + 0.5) * PI / 4), liso=True)
            m.face(A, TES, fora=np.r_[q.es * sg, 0])
    q.placa([(-3.17, 79.38), (3.17, 79.38), (3.17, 79.56), (0, 81.10), (-3.17, 79.56)], R1 + 0.02, R0 - 0.04, SOM)  # escuro por baixo das telhas
    B = q.em(0, FIM, 1)
    B.pano([(-LS, zb), (LS, zb), (LS, 79.3), (0, 81.3), (-LS, 79.3)], 0, CAL)
    B.placa([(-3.1, 79.2), (3.1, 79.2), (3.1, 79.42), (0, 81.6), (-3.1, 79.42)], -0.62, -0.02, GCL, tras=True)
    B.faixa([(-3.16, 79.46), (0, 81.64), (3.16, 79.46)], 0.17, -0.70, 0.14, GCL)
    for sg in (-1, 1):  # topo de trás das cornijas laterais
        e = [(sg * (3.16 + (2.885 - 3.16) * f), 79.44 + (79.195 - 79.44) * f) for f, _ in ENC_PERFIL]
        q.placa([*e, (sg * 2.6, 79.195), (sg * 2.6, 79.44)], FIM - 0.2, FIM - 0.17, GCL, tras=True)
    # cruz latina sobre peanha
    d = -0.70
    q.quadrado(0, d, [(0.32, 0.23, 82.19), (0.32, 0.23, 82.34), (0.27, 0.21, 82.40), (0.17, 0.16, 82.50), (0.13, 0.13, 82.62), (0.13, 0.13, 82.70), (0.20, 0.19, 82.76), (0.20, 0.19, 82.83), (0.12, 0.12, 82.85), (0.10, 0.10, 82.92)], GCL)
    b = 0.06
    q.quadrado(0, d, [(b, b, 82.90), (b, b, 84.09), (b + 0.025, b + 0.02, 84.12), (b + 0.025, b + 0.02, 84.18)], GCL)
    for sg in (-1, 1):
        q.placa([(sg * s, 83.88 + z) for s, z in ((b - 0.01, -b), (0.31, -b), (0.325, -b - 0.025), (0.375, -b - 0.025), (0.375, b + 0.025), (0.325, b + 0.025), (0.31, b), (b - 0.01, b))], d - b + 0.004, d + b - 0.004, GCL, tras=True)
    # ------------------------------------------------ sino no braço de ferro, no canto esquerdo, e tubo de queda
    s, d, z = 3.42, -0.90, 78.27
    q.torneado(s, d, [(r_, z + h) for r_, h in ((0.105, 0.0), (0.125, 0.005), (0.118, 0.03), (0.088, 0.09), (0.074, 0.17), (0.07, 0.22), (0.05, 0.255), (0.018, 0.27), (0.018, 0.31))], FER, k=16)
    q.torneado(s, d, [(0.104, z + 0.004), (0.06, z + 0.16), (0, z + 0.2)], SOM, k=16)
    q.caixa(s - 0.035, s + 0.035, z + 0.29, z + 0.56, d - 0.055, d + 0.055, FER)
    for dd in (-0.13, 0.13):
        m.barra(q.p(s + 0.24 if dd > 0 else s, z + 0.33, d + dd), q.p(2.84, z + 0.33, d + dd), 0.012, FER)
        m.barra(q.p(s - 0.04, z + 0.33, d + dd), q.p(2.84, z + 0.02, d + dd), 0.010, FER)
    m.barra(q.p(s, z + 0.33, d - 0.15), q.p(s, z + 0.33, d + 0.15), 0.014, FER)
    m.barra(q.p(LS + 0.09, 79.1, -1.45), q.p(LS + 0.09, 74.3, -1.45), 0.035, CAL, k=8)
    # ------------------------------------------------ patamar do portal, com os cantos em contracurva
    pt = [(1.32, W - 0.4), (1.32, 0.12), (1.24, 0.14), (1.19, 0.20), (1.17, 0.29), (1.10, 0.37), (1.0, 0.40)]
    pt = pt + [(-s, d) for s, d in pt[::-1]]
    for i, (a, b) in enumerate(zip(pt[:-1], pt[1:])):
        x = np.array(b) - a
        m.face([q.p(a[0], zb, a[1]), q.p(b[0], zb, b[1]), q.p(b[0], g + 0.2, b[1]), q.p(a[0], g + 0.2, a[1])], GCL, fora=np.r_[q.es * x[1] - q.ed * x[0], 0], liso=True)
    m.face([q.p(s, g + 0.2, d) for s, d in pt], GCL, fora=[0, 0, 1])
    a = lambda s, d: q.p(s, 0, d)[:2]  # noqa: E731

    def lado(x, y):
        """Chão do lado sudoeste pela nuvem: 74,45 até quase às costas, onde sobe um degrau para 75,3 (junto à parede, 0,5 m mais atrás)."""
        v = np.stack([np.asarray(x, float), np.asarray(y, float)], -1) - a(0, 0)
        s, d = v @ q.es[:2], v @ q.ed[:2]
        dg = np.interp(-d - 0.55 * np.clip((s + 3.6) / 0.5, 0, 1), [5.0, 9.5, 10.5], [74.40, 74.46, 75.30])
        return dg
    return dict(planta=[a(-3.8, 0.6), a(3.8, 0.6), a(3.8, -11.0), a(-3.8, -11.0)], ancora=q.p(0, 84.6, W), aresta=30,
                terreno=[([a(-4.6, -6.0), a(-2.4, -6.0), a(-2.4, -11.0), a(-4.6, -11.0)], lado, dict(margem=0.6))])


def _reduzir(V, F, alvo):
    """Simplifica uma malha para c. `alvo` triângulos (modificador Decimate do Blender)."""
    me = bpy.data.meshes.new("_tmp")
    me.from_pydata(V.tolist(), [], F.tolist())
    ob = bpy.data.objects.new("_tmp", me)
    bpy.context.scene.collection.objects.link(ob)
    md = ob.modifiers.new("d", "DECIMATE")
    md.ratio = min(1.0, alvo / len(F))
    r = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    r.calc_loop_triangles()
    v, f = np.empty(len(r.vertices) * 3), np.empty(len(r.loop_triangles) * 3, int)
    r.vertices.foreach_get("co", v)
    r.loop_triangles.foreach_get("vertices", f)
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    return v.reshape(-1, 3), f.reshape(-1, 3)


class Campo:
    """Figura modelada por um campo de distâncias (negativo dentro) numa grelha: une formas com uniões suaves."""

    def __init__(self, lo, hi, p):
        self.lo, self.p = np.array(lo, float), p
        self.x, self.y, self.z = np.meshgrid(*[np.arange(a, b, p) for a, b in zip(lo, hi)], indexing="ij")
        self.f = np.full(self.x.shape, 9.0)

    def une(self, d, k=0.02):
        h = np.clip(0.5 + 0.5 * (self.f - d) / k, 0, 1)
        self.f = self.f * (1 - h) + d * h - k * h * (1 - h)

    def tira(self, d, k=0.01):
        h = np.clip(0.5 - 0.5 * (self.f + d) / k, 0, 1)
        self.f = self.f * (1 - h) - d * h + k * h * (1 - h)

    def elipsoide(self, c, r):
        k = np.sqrt(((self.x - c[0]) / r[0]) ** 2 + ((self.y - c[1]) / r[1]) ** 2 + ((self.z - c[2]) / r[2]) ** 2)
        return (k - 1) * min(r)

    def capsula(self, a, b, ra, rb=None):
        a, b, rb = np.array(a, float), np.array(b, float), ra if rb is None else rb
        e = b - a
        t = np.clip(((self.x - a[0]) * e[0] + (self.y - a[1]) * e[1] + (self.z - a[2]) * e[2]) / (e @ e), 0, 1)
        return np.sqrt((self.x - a[0] - t * e[0]) ** 2 + (self.y - a[1] - t * e[1]) ** 2 + (self.z - a[2] - t * e[2]) ** 2) - (ra + (rb - ra) * t)

    def seccoes(self, tab, n=2.3, desl=0.0):
        """Corpo por secções horizontais: tab = [(z, x esquerdo, x direito, y de trás, y da frente)…]."""
        t = np.array(tab, float)
        z = self.z[0, 0]
        e, d, a, b = (np.interp(z, t[:, 0], t[:, i]) for i in (1, 2, 3, 4))
        cx, rx, cy, ry = (e + d) / 2, (d - e) / 2, (a + b) / 2, (b - a) / 2
        k = (np.abs((self.x - cx) / rx) ** n + np.abs((self.y - cy) / ry) ** n) ** (1 / n)
        return np.maximum((k - 1) * np.minimum(rx, ry) - desl, np.maximum(t[0, 0] - self.z, self.z - t[-1, 0]))

    def malha(self, alvo):
        from skimage.measure import marching_cubes
        V, F, _, _ = marching_cubes(np.pad(self.f, 1, constant_values=1.0), 0.0)
        return _reduzir((V - 1) * self.p + self.lo, F, alvo)


def figura_teotonio():
    """São Teotónio em bronze: [(vértices, triângulos)…] com x para a direita de quem o olha, y para a frente e z a
    contar do cimo do plinto. Larguras e alturas da fotografia retificada pelo pedestal (estatua-teotonio.png)."""
    s = lambda a, b, x: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))  # noqa: E731
    # ---------------- túnica, casula, mangas e capuz
    c = Campo((-0.56, -0.36, -0.02), (0.66, 0.42, 2.42), 0.0125)
    x, y, z = c.x, c.y, c.z
    xc = 0.03
    ang = np.arctan2(x - xc, y)
    frente = s(-0.05, 0.10, y)
    # túnica: pregas verticais fundas, barra dupla junto à bainha
    preg = 0.013 * np.cos(17 * ang + 1.2 * np.sin(2.1 * z)) + 0.007 * np.cos(29 * ang + 2.0)
    barra = 0.016 * (np.exp(-((z - 0.27) / 0.022) ** 2) + 0.8 * np.exp(-((z - 0.21) / 0.018) ** 2))
    c.f = c.seccoes([(0.07, -0.29, 0.27, -0.24, 0.22), (0.2, -0.30, 0.285, -0.25, 0.23), (0.55, -0.295, 0.315, -0.24, 0.22), (1.0, -0.29, 0.34, -0.23, 0.20)], 2.4, preg * s(0.05, 0.12, z) + barra)
    # casula: bainha em V, pregas em V que descem das mãos para o eixo, peito liso
    u = np.sqrt((x - xc) ** 2 + 0.03 ** 2) - 0.03
    bainha = 0.36 + 0.95 * u + 1.3 * u ** 2
    fase = (z - 0.36 - (2.25 - 0.45 * z) * u) / (0.235 + 0.10 * np.clip(z - 0.5, 0, 1)) + 0.10 * np.sin(9 * x + 3 * z)
    vv = (0.5 + 0.5 * np.cos(2 * PI * fase)) ** 1.6 * (1 - 0.35 * np.sin(5.3 * z + 1.0) ** 2)
    # por baixo da mão da esfera as pregas caem a prumo (Street View, ago. 2019) e só junto à bainha correm para o eixo
    prumo = (1 - s(-0.12, 0.03, x + 0.16 * np.clip(0.9 - z, 0, 0.6))) * s(0.42, 0.62, z)
    vv = vv * (1 - prumo) + (0.5 + 0.5 * np.cos(2 * PI * (x + 0.012 * np.sin(2.6 * z)) / 0.088)) ** 1.5 * prumo
    ampl = 0.066 * (1 - s(1.30, 1.64, z)) * (1 - 0.6 * s(0.25, 0.36, u)) * frente
    costas = 0.012 * np.cos(13 * ang) * (1 - frente) * (1 - s(1.4, 1.9, z))
    fino = 0.005 * np.cos(2 * PI * (z - 2.1 * u) / 0.13 + 2 * np.sin(4 * x)) * (1 - s(1.2, 1.5, z)) * frente
    peito = 0.008 * np.cos(2 * PI * (z - 0.75 * u) / 0.19 + 1.5) * s(1.40, 1.55, z) * (1 - s(1.62, 1.80, z)) * frente + 0.004 * np.cos(2 * PI * x / 0.12 + 1) * s(1.7, 1.9, z)
    cas = c.seccoes([(0.30, -0.31, 0.335, -0.27, 0.235), (0.83, -0.315, 0.375, -0.265, 0.235), (1.1, -0.32, 0.39, -0.255, 0.235), (1.45, -0.335, 0.405, -0.24, 0.235), (1.7, -0.345, 0.42, -0.225, 0.225), (1.87, -0.36, 0.43, -0.205, 0.205),
                     (1.97, -0.335, 0.41, -0.19, 0.19), (2.04, -0.30, 0.375, -0.175, 0.175), (2.10, -0.245, 0.325, -0.155, 0.16), (2.16, -0.17, 0.25, -0.12, 0.13), (2.2, -0.08, 0.16, -0.08, 0.09)], 2.2, ampl * (vv - 0.45) + fino + peito + costas)
    # corte da bainha: à frente sobe em V, atrás é direita
    c.une(np.maximum(cas, (np.where(y > 0, bainha, 0.36 + 0.9 * u) - z) * 0.55), 0.008)
    # mangas largas, pendentes dos antebraços, abertas para a frente
    pm = 0.010 * np.cos(2 * PI * y / 0.105 + 0.8) + 0.006 * np.cos(2 * PI * y / 0.05)
    # lado da esfera: a capa cai do ombro por cima do braço num pano largo e quase liso, até ao joelho (Street View, ago. 2019)
    liso = 0.005 * np.cos(2 * PI * y / 0.21 + 0.6 + 0.8 * z) * (1 - s(1.3, 1.6, z))
    c.une(c.seccoes([(0.55, -0.395, -0.265, -0.235, 0.135), (0.85, -0.425, -0.275, -0.235, 0.165), (1.15, -0.450, -0.285, -0.225, 0.195), (1.38, -0.475, -0.29, -0.215, 0.215), (1.58, -0.485, -0.285, -0.20, 0.215), (1.69, -0.472, -0.28, -0.185, 0.165), (1.80, -0.425, -0.28, -0.165, 0.09), (1.92, -0.355, -0.27, -0.14, 0.05)], 3.0, liso), 0.05)
    c.une(c.seccoes([(1.11, 0.43, 0.555, -0.10, 0.19), (1.3, 0.425, 0.565, -0.12, 0.21), (1.55, 0.40, 0.575, -0.12, 0.23), (1.68, 0.38, 0.565, -0.11, 0.21), (1.80, 0.36, 0.52, -0.10, 0.13), (1.92, 0.33, 0.43, -0.08, 0.05)], 2.6, pm * (1 - s(1.5, 1.7, z))), 0.035)
    # aba da capa por trás da manga esquerda
    c.une(c.seccoes([(0.72, 0.27, 0.425, -0.20, 0.03), (1.0, 0.29, 0.445, -0.20, 0.05), (1.3, 0.30, 0.46, -0.19, 0.06), (1.5, 0.30, 0.46, -0.17, 0.05)], 2.5, 0.010 * np.cos(2 * PI * (x + y) / 0.07)), 0.03)
    for a, b in (((-0.36, 0.12, 1.60), (-0.29, 0.30, 1.60)), ((0.47, 0.12, 1.66), (0.43, 0.29, 1.66))):  # bocas das mangas
        c.tira(c.capsula(a, b, 0.052, 0.075), 0.012)
        c.une(c.capsula((a[0], 0.05, a[2]), (b[0], 0.24, b[2] + 0.02), 0.045, 0.037), 0.006)  # punho da túnica
    # capuz caído: gola grossa em duas pregas, aberta em V
    dz = z - 0.25 * np.clip(-y, 0, 0.14) + 0.35 * np.clip(y, 0, 0.2) * np.exp(-((x - 0.045) / 0.10) ** 2)
    c2, c.z = c.z, dz
    sulcos = -0.024 * np.exp(-((dz - 2.125) / 0.016) ** 2) - 0.022 * np.exp(-((dz - 2.205 - 0.25 * (x - 0.045)) / 0.016) ** 2)
    c.une(c.seccoes([(2.06, -0.215, 0.305, -0.195, 0.185), (2.11, -0.210, 0.30, -0.195, 0.185), (2.18, -0.180, 0.27, -0.18, 0.165), (2.26, -0.150, 0.24, -0.165, 0.135), (2.335, -0.130, 0.22, -0.15, 0.115)], 2.1, sulcos), 0.006)
    c.tira(c.seccoes([(2.13, 0.015, 0.075, 0.02, 0.24), (2.19, -0.025, 0.115, -0.06, 0.22), (2.26, -0.075, 0.165, -0.115, 0.17), (2.36, -0.108, 0.198, -0.13, 0.13), (2.6, -0.108, 0.198, -0.13, 0.13)], 2.0), 0.018)
    c.z = c2
    # pés
    for px, gx in ((-0.165, -0.035), (0.165, 0.035)):
        c.une(np.maximum(np.minimum(c.elipsoide((px + gx * 0.4, 0.17, 0.03), (0.078, 0.145, 0.075)), c.capsula((px, 0.08, 0.05), (px + gx, 0.255, 0.028), 0.055, 0.048)), -z), 0.012)
    from scipy.ndimage import gaussian_filter
    c.f = gaussian_filter(c.f, 0.9)
    corpo = c.malha(15500)
    # ---------------- pescoço, cabeça, cabelo e mitra
    c = Campo((-0.20, -0.20, 2.12), (0.29, 0.24, 3.07), 0.0068)
    x, y, z = c.x, c.y, c.z
    h = 0.045  # eixo da cabeça
    c.f = c.capsula((h, -0.01, 2.1), (h, 0.0, 2.36), 0.082, 0.070)
    c.une(c.elipsoide((h, 0.0, 2.535), (0.098, 0.122, 0.150)), 0.02)      # crânio e faces
    c.une(c.elipsoide((h, 0.050, 2.415), (0.062, 0.072, 0.075)), 0.03)    # queixada
    c.une(c.elipsoide((h, 0.112, 2.372), (0.027, 0.020, 0.020)), 0.015)   # queixo
    for sg in (-1, 1):
        c.une(c.elipsoide((h + sg * 0.056, 0.076, 2.485), (0.028, 0.022, 0.018)), 0.035)   # maçãs do rosto
        c.une(c.capsula((h + sg * 0.016, 0.121, 2.561), (h + sg * 0.072, 0.093, 2.553), 0.0125, 0.009), 0.008)  # sobrolho
        c.tira(c.elipsoide((h + sg * 0.040, 0.128, 2.527), (0.027, 0.022, 0.017)), 0.010)  # órbitas
        c.une(c.elipsoide((h + sg * 0.040, 0.099, 2.526), (0.018, 0.013, 0.010)), 0.004)   # olhos
        c.tira(c.capsula((h + sg * 0.030, 0.128, 2.468), (h + sg * 0.047, 0.112, 2.412), 0.005), 0.008)  # sulcos da face
        # cabelo até à gola, em madeixas
        ond = 0.0045 * np.sin(2 * PI * (z + 0.6 * y) / 0.055 + sg) + 0.004 * np.sin(2 * PI * (y + 0.3 * z) / 0.032)
        c.une(c.capsula((h + sg * 0.104, 0.012, 2.62), (h + sg * 0.112, -0.005, 2.37), 0.036, 0.036) - ond, 0.012)
    c.une(c.capsula((h, 0.128, 2.548), (h, 0.158, 2.478), 0.011, 0.017), 0.010)   # nariz
    for sg in (-1, 1):  # lábios, de cantos descaídos
        c.une(c.capsula((h, 0.121, 2.437), (h + sg * 0.031, 0.108, 2.428), 0.0075, 0.004), 0.004)
        c.une(c.capsula((h, 0.119, 2.421), (h + sg * 0.026, 0.108, 2.418), 0.0085, 0.004), 0.004)
    c.une(c.elipsoide((h, -0.075, 2.50), (0.125, 0.085, 0.17)) - 0.006 * np.sin(2 * PI * z / 0.06), 0.02)   # cabelo atrás
    # mitra: dois panos em ogiva unidos em baixo, com barra e galão ao meio
    zz = np.array([2.59, 2.625, 2.68, 2.755, 2.80, 2.85, 2.90, 2.95, 2.99, 3.025])
    a = np.interp(z, zz, [0.135, 0.137, 0.155, 0.181, 0.172, 0.146, 0.112, 0.073, 0.037, 0.004])
    b = np.interp(z, zz, [0.146, 0.149, 0.150, 0.142, 0.132, 0.117, 0.098, 0.077, 0.056, 0.036])
    xm = x - h + 0.16 * np.clip(z - 2.75, 0, 1) * 0.35
    k = ((np.abs(xm) / a) ** 2.2 + (np.abs(y) / b) ** 2.2) ** (1 / 2.2)
    mit = np.maximum((k - 1) * np.minimum(a, b) * 0.9 - 0.007 * ((z < 2.655) | ((np.abs(xm) < 0.024) & (z < 2.96))), np.maximum(2.592 - z, z - 3.025))
    mit = np.maximum(mit, np.where(z > 2.78, 0.042 * s(2.78, 3.02, z) - np.abs(y), -1.0))
    c.une(mit, 0.004)
    cabeca = c.malha(8200)
    # ---------------- mãos: a direita dele segura a esfera (à esquerda de quem olha), a outra fecha-se no báculo
    ob = np.array([-0.243, 0.35, 1.70])
    c = Campo((-0.40, 0.16, 1.44), (-0.09, 0.50, 1.86), 0.0062)
    c.f = c.capsula((-0.300, 0.20, 1.585), (-0.262, 0.315, 1.590), 0.040, 0.043)
    c.une(c.elipsoide((-0.245, 0.345, 1.598), (0.055, 0.058, 0.026)), 0.02)
    for i, fi in enumerate((0.05, 0.40, 0.75, 1.10)):  # quatro dedos a abraçar a esfera por baixo e pelo lado de dentro
        pts = [ob + 0.103 * np.array([math.cos(e) * math.sin(fi + 0.7), math.cos(e) * math.cos(fi + 0.7), math.sin(e)]) for e in (-1.25, -0.80, -0.50 + 0.17 * i)]
        c.une(c.capsula(pts[0], pts[1], 0.0165, 0.0155), 0.008)
        c.une(c.capsula(pts[1], pts[2], 0.0155, 0.0125), 0.004)
    pts = [ob + 0.103 * np.array([math.cos(e) * math.sin(-1.25), math.cos(e) * math.cos(-1.25), math.sin(e)]) for e in (-1.2, -0.55, 0.0)]
    c.une(c.capsula(pts[0], pts[1], 0.020, 0.018), 0.01)
    c.une(c.capsula(pts[1], pts[2], 0.018, 0.013), 0.004)
    mao_d = c.malha(2300)
    pe, ei = np.array([-0.122, 0.33, 0.0]), np.array([0.685, 0.0, 2.40])  # pé e direção do báculo
    ei = ei / np.linalg.norm(ei)
    g = pe + ei * 1.845                                                    # onde a mão o agarra
    c = Campo((0.26, 0.10, 1.44), (0.56, 0.46, 1.90), 0.0062)
    c.f = c.capsula((0.458, 0.15, 1.56), (0.430, 0.290, 1.715), 0.040, 0.036)
    c.une(c.elipsoide((g[0] + 0.030, 0.300, g[2] - 0.012), (0.042, 0.040, 0.066)), 0.02)
    lat = np.array([ei[2], 0, -ei[0]])
    for i in range(4):  # dedos por cima da vara
        o = g + ei * (0.052 - 0.034 * i)
        q = [o + lat * v + np.array([0, w, 0]) for v, w in ((0.052, 0.0), (0.030, 0.034), (-0.012, 0.036), (-0.034, 0.010))]
        for a, b in zip(q[:-1], q[1:]):
            c.une(c.capsula(a, b, 0.0175, 0.0165), 0.004)
    c.une(c.capsula(g + ei * 0.02 + [0.03, -0.04, 0], g + ei * 0.075 + [-0.012, -0.03, 0], 0.018, 0.015), 0.006)
    mao_e = c.malha(2300)
    return dict(corpo=corpo, cabeca=cabeca, mao_d=mao_d, mao_e=mao_e, esfera=ob, pe=pe, eixo=ei)


ESTATUA = dict(x=34.36, y=-215.43, az=115.0, topo=74.97, laje=73.77, plinto=75.07)
_FIGURA = {}


def estatua_teotonio(m, cota):
    """São Teotónio (0.9): bispo de bronze com mitra, casula, esfera e báculo, sobre um só bloco de granito e uma laje
    (estatua-teotonio.png). Olha para és-sueste, de costas para o Bom Jesus. O chão da praça está a 73,65."""
    E = ESTATUA
    a = math.radians(E["az"])
    n = np.array([math.sin(a), math.cos(a)])
    q = Q(m, (E["x"], E["y"]), np.array([-n[1], n[0]]), n)   # s para a direita de quem o olha
    if not _FIGURA:
        _FIGURA.update(figura_teotonio())
    G, z0 = _FIGURA, E["plinto"]
    q.quadrado(0, 0, [(1.40, 1.40, E["laje"] - 0.75), (1.40, 1.40, E["laje"] - 0.012), (1.388, 1.388, E["laje"])], GCL)
    h = 0.535
    q.quadrado(0, 0, [(h, h, E["laje"] - 0.02), (h, h, E["topo"] - 0.012), (h - 0.012, h - 0.012, E["topo"])], PED)
    q.quadrado(0.0, 0, [(0.35, 0.35, E["topo"] - 0.02), (0.35, 0.35, z0 - 0.008), (0.342, 0.342, z0)], BRE)
    for k in ("corpo", "cabeca", "mao_d", "mao_e"):
        V, F = G[k]
        P = np.array([q.p(x, z0 + z, y) for x, y, z in V])
        # (s, d, z) é um referencial direito ou esquerdo conforme os eixos: o volume decide o sentido
        T = P[F]
        c = P.mean(0)
        v = np.einsum("ij,ij->i", T[:, 0] - c, np.cross(T[:, 1] - c, T[:, 2] - c)).sum()
        T = T if v > 0 else T[:, ::-1]
        m.f += [(t, BRE, True) for t in T]
    x, y, z = G["esfera"]
    q.esfera(x, z0 + z, y, 0.095, BRE, k=20)
    pe, ei = G["pe"], G["eixo"]
    vara = [pe + ei * t for t in (0.0, 1.2, 2.50)]
    _tubo(q, z0, vara, [0.021, 0.021, 0.021], 8)
    no = pe + ei * 2.50
    _tubo(q, z0, [no - ei * 0.028, no - ei * 0.018, no + ei * 0.018, no + ei * 0.028], [0.020, 0.036, 0.036, 0.020], 10)
    # voluta: sai na direção da vara, dobra por cima para fora e enrola até ao meio
    cv = np.array([0.718, 0.33, 2.492])
    esp, raios = [no, no + ei * 0.030], [0.024, 0.030]
    for i in range(38):
        t = i / 37
        an = PI - 0.05 - t * 3.55 * PI
        r = 0.135 * (1 - t) ** 0.62 + 0.012
        esp.append(cv + np.array([r * math.cos(an), 0, r * 1.02 * math.sin(an)]))
        raios.append(0.033 - 0.015 * t)          # cabeça do báculo grossa (Street View)
    _tubo(q, z0, esp, raios, 7)
    z_ref = z0
    m.uv = {BRE: lambda P, nn: np.c_[((P[:, :2] - [E["x"], E["y"]]) @ q.es + 0.65) / 3.2 + (0.5 if nn[:2] @ q.ed < -0.05 else 0.0), (P[:, 2] + m.zref - z_ref + 0.12) / 3.2], PED: lambda P, nn: _uv_pedestal(P, nn, m.zref, q)}
    c = lambda s, d: q.p(s, 0, d)[:2]  # noqa: E731
    r = 1.45
    return dict(planta=[c(-r, -r), c(r, -r), c(r, r), c(-r, r)], ancora=(E["x"], E["y"], z0 + 3.5), aresta=50)


def _tubo(q, z0, pts, raios, k):
    """Tubo de raio variável ao longo de uma linha de pontos (x, y para a frente, z), com as pontas tapadas."""
    p = np.array(pts, float)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    f = np.array([0.0, 1.0, 0.0])
    an = []
    for o, e, r in zip(p, t, raios):
        a = np.cross(e, f)
        a /= np.linalg.norm(a)
        b = np.cross(e, a)
        an.append([o + r * (a * math.cos(2 * PI * i / k) + b * math.sin(2 * PI * i / k)) for i in range(k)])
    w = lambda v: q.p(v[0], z0 + v[2], v[1])  # noqa: E731
    for i in range(len(p) - 1):
        for j in range(k):
            g = (j + 1) % k
            fs = [an[i][j], an[i][g], an[i + 1][g], an[i + 1][j]]
            m = (p[i] + p[i + 1]) / 2
            q.m.face([w(v) for v in fs], BRV, fora=w(np.mean(fs, 0)) - w(m), liso=True)
    for i, sg in ((0, -1), (-1, 1)):
        q.m.face([w(v) for v in an[i]], BRV, fora=w(p[i] + sg * t[i]) - w(p[i]))


def _uv_pedestal(P, n, zref, q):
    """A frente do bloco usa a metade esquerda da imagem (com as letras); as outras faces, a direita."""
    z = (P[:, 2] + zref - ESTATUA["laje"] + 0.02) / 1.22
    d = P[:, :2] - [ESTATUA["x"], ESTATUA["y"]]
    if abs(n[2]) > 0.5:
        return np.c_[0.5 + (d @ q.es + 0.56) / 2.24, 0.90 + (d @ q.ed) * 0.12]
    fr = n[:2] @ q.ed > 0.7
    eixo = q.es if abs(n[:2] @ q.ed) > 0.7 else q.ed
    return np.c_[(0.0 if fr else 0.5) + (d @ eixo + 0.56) / 2.24, z]


def _ruido(n, m, base, semente, oit=4):
    """Ruído suave periódico n x m (linhas, colunas), de média 0 e desvio 1."""
    from scipy.ndimage import zoom
    g = np.random.default_rng(semente)
    r = np.zeros((n, m))
    for o in range(oit):
        a, b = max(1, base[0] * 2 ** o), max(1, base[1] * 2 ** o)
        if a > n or b > m:
            break
        t = np.pad(g.normal(size=(a, b)), 2, mode="wrap")
        big = zoom(t, (n / a, m / b), order=3, mode="grid-wrap", grid_mode=True)
        y, x = int(round(2 * n / a)), int(round(2 * m / b))
        r += big[y:y + n, x:x + m] * 0.55 ** o
    return (r - r.mean()) / r.std()


def _granito(cor, n=512, semente=71):
    """Granito cinzento liso, sem juntas (2,5 m por imagem): grão de feldspato e mica e manchas largas e fracas."""
    g = np.random.default_rng(semente)
    grao = g.normal(size=(n, n))
    pinta = _ruido(n, n, (128, 128), semente + 1, 2)
    t = 1 + 0.045 * _ruido(n, n, (3, 3), semente + 2) + 0.045 * grao + 0.03 * pinta - 0.07 * (pinta < -1.6)
    q = 0.012 * _ruido(n, n, (4, 4), semente + 3)
    return np.clip(np.dstack([cor[0] * (t + q), cor[1] * t, cor[2] * (t - 1.6 * q)]), 0, 1)


def _pedestal_img(cor, n=512):
    """Bloco do pedestal, 2 n x n: à esquerda a frente, com «S. TEOTÓNIO»; à direita as outras faces. Escorridos ligeiros."""
    from PIL import Image, ImageDraw, ImageFilter
    t = _granito(cor, n, 75)
    t = np.concatenate([t, t], 1)
    k = _ruido(n, 2 * n, (2, 44), 76, 3)
    alt = np.linspace(1.0, 0.25, n)[:, None]     # mais fortes em cima (a linha 0 é o topo)
    esc = np.clip(k - 0.5, 0, 1.6) * alt
    ocre = np.clip(_ruido(n, 2 * n, (3, 10), 77), 0, 2) * 0.05
    t = t * (1 - 0.20 * esc[..., None]) * (1 + ocre[..., None] * np.array([0.9, 0.3, -1.0]))
    t = t * (1 - 0.16 * np.clip(_ruido(n, 2 * n, (3, 30), 78) - 0.7, 0, 1)[..., None] * np.array([1.2, 0.5, 1.1]))
    e = 4                                      # letras desenhadas a traço, sem depender de fontes instaladas
    im = Image.new("L", (n * e, n * e), 0)
    d = ImageDraw.Draw(im)
    H, w, y0 = 39 * e, 7 * e, int(n * 0.335) * e
    lin = lambda *p: d.line([(x0 + a * H, y0 + H - b * H) for a, b in p], fill=255, width=w, joint="curve")  # noqa: E731
    arc = lambda cx, cy, rx, ry, a0, a1: d.arc([x0 + (cx - rx) * H - w / 2, y0 + H - (cy + ry) * H - w / 2, x0 + (cx + rx) * H + w / 2, y0 + H - (cy - ry) * H + w / 2], a0, a1, fill=255, width=w)  # noqa: E731
    larg = {"S": 0.62, ".": 0.25, " ": 0.32, "T": 0.74, "E": 0.62, "O": 0.92, "Ó": 0.92, "N": 0.80, "I": 0.16}
    txt, sp = "S. TEOTÓNIO", 0.17
    x0 = (n * e - sum(larg[c] + sp for c in txt) * H + sp * H) / 2
    for c in txt:
        L = larg[c]
        if c == "S":
            arc(0.31, 0.75, 0.27, 0.25, 95, 335)
            arc(0.31, 0.25, 0.27, 0.25, 275, 515)
        elif c == ".":
            lin((0.05, 0.0), (0.05, 0.13))
        elif c == "T":
            lin((0, 1), (L, 1)), lin((L / 2, 1), (L / 2, 0))
        elif c == "E":
            lin((L, 1), (0.05, 1), (0.05, 0), (L, 0)), lin((0.05, 0.5), (L * 0.85, 0.5))
        elif c in "OÓ":
            arc(L / 2, 0.5, L / 2, 0.5, 0, 360)
            if c == "Ó":
                lin((L * 0.45, 1.16), (L * 0.66, 1.36))
        elif c == "N":
            lin((0.03, 0), (0.03, 1), (L - 0.03, 0), (L - 0.03, 1))
        elif c == "I":
            lin((L / 2, 0), (L / 2, 1))
        x0 += (L + sp) * H
    a = np.asarray(im.resize((n, n), Image.LANCZOS).filter(ImageFilter.GaussianBlur(0.5))) / 255.0
    t[:, :n] = t[:, :n] * (1 - 0.72 * a[..., None])
    return np.clip(t, 0, 1)


def _patine(w=320, h=768):
    """Bronze com patine verde-acinzentada: à esquerda a figura vista de frente, à direita as costas (1,6 x 3,2 m cada): escuro na mitra, no rosto e no
    fundo das pregas, verde nas pregas ao de cima e nos escorridos."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter, median_filter
    if not _FIGURA:
        _FIGURA.update(figura_teotonio())
    return np.concatenate([_patine_lado(w, h, sg, distance_transform_edt, gaussian_filter, median_filter) for sg in (1, -1)], 1)


def _patine_lado(w, h, sg, distance_transform_edt, gaussian_filter, median_filter):
    H = np.full((h, w), -9.0)
    for k in ("corpo", "cabeca"):
        V, F = _FIGURA[k]
        T = V[F]
        g = np.random.default_rng(3)
        ar = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
        T = T[g.choice(len(T), 1500000 if k == "corpo" else 250000, p=ar / ar.sum())]
        a = g.dirichlet((1, 1, 1), len(T))
        p = np.einsum("na,nab->nb", a, T)
        i = np.clip(((1 - (p[:, 2] + 0.12) / 3.2) * h).astype(int), 0, h - 1)
        j = np.clip(((p[:, 0] + 0.65) / 1.6 * w).astype(int), 0, w - 1)
        np.maximum.at(H, (i, j), sg * p[:, 1])
    vazio = H < -8
    H = H[tuple(distance_transform_edt(vazio, return_distances=False, return_indices=True))]
    H = median_filter(H, 3)
    H[int((1 - 0.13 / 3.2) * h):] = 0.35                    # plinto de bronze: liso
    cav = np.clip((H - gaussian_filter(H, 5)) / 0.012, -2, 2) * 0.6 + np.clip((H - gaussian_filter(H, 11)) / 0.022, -2, 2) * 0.4
    z = (1 - (np.arange(h) + 0.5) / h)[:, None] * 3.2 - 0.12
    manchas = _ruido(h, w, (6, 5), 81)
    esc = _ruido(h, w, (5, 40), 82, 3)
    cab = np.clip((z - 2.25) / 0.12, 0, 1)
    p = np.clip(0.62 + 0.20 * manchas + 0.13 * esc + 0.20 * cav - 0.60 * cab, 0, 1)[..., None]
    bz, pt, vd = np.array(CORES[BRE]), np.array(CORES[BRE]) * [1.28, 1.42, 1.34], np.array(CORES[BRE]) * [1.15, 1.80, 1.58]
    cor = bz * (1 - p) + pt * p
    x = (np.arange(w) + 0.5) / w * 1.6 - 0.65
    eixo = np.exp(-((x - 0.03) / 0.13) ** 2)[None] * np.exp(-((z - 1.2) / 0.45) ** 2)
    v = np.clip(0.55 * np.clip(esc - 0.7, 0, 1) + 0.55 * eixo * np.clip(0.4 + 0.5 * esc - 0.25 * cav, 0, 1), 0, 0.8)[..., None] * (1 - cab[..., None])
    cor = cor * (1 - v) + vd * v
    return np.clip(cor * (1 + 0.20 * np.clip(1.4 * cav, -2.4, 1.0))[..., None] * (1 - 0.28 * cab)[..., None] * (1 + 0.03 * np.random.default_rng(5).normal(size=(h, w, 1))), 0, 1)


# ================================================================ materiais, malhas e entrada


def _foto(tid, n, metros, cor, contraste, semente, relevo=1.5, **k):
    from kit.fotos import textura_foto
    from kit.silhares import textura_silhares
    pasta = os.environ.get("IGREJAS_CACHE")  # só para os ensaios do ver_igrejas.py: as texturas levam mais de um minuto
    arq = pasta and f"{pasta}/{hashlib.md5(repr((tid, n, metros, cor, contraste, semente, k)).encode()).hexdigest()}.npz"
    if arq and os.path.exists(arq):
        tex, alt = (np.load(arq)[c] for c in ("tex", "alt"))
    else:
        tex, alt = textura_silhares(n=n, metros=metros, cor=cor, semente=semente, **k) if tid == "silhares" else textura_foto(tid, n=n, metros=metros, cor=cor, contraste=contraste, metros_foto=metros, semente=semente, **k)
        if arq:
            os.makedirs(pasta, exist_ok=True)
            np.savez(arq, tex=tex, alt=alt)
    gy, gx = np.gradient(alt)
    v = np.dstack([-gx * relevo * n / 128, gy * relevo * n / 128, np.ones_like(alt)])
    v /= np.linalg.norm(v, axis=2, keepdims=True)
    return tex, v * 0.5 + 0.5


def materiais():
    """Um material por elemento arquitetónico. Cores em sRGB; as texturas são fotografias CC0 da Poly Haven (kit/fotos.py)."""
    from kit.texturas import imagem
    T = {  # nome: (textura, píxeis, contraste, cor, rugosidade, semente, extras)
        CAN: ("silhares", 1024, None, CORES[CAN], 0.9, 51, dict(fiada=(0.40, 0.60), comp=(0.7, 1.4), desvio=0.07, junta_m=0.007, junta_cor=(0.45, 0.40, 0.32), grao=0.35, liquen=0.0)),
        GRA: ("silhares", 1024, None, CORES[GRA], 0.93, 52, dict(fiada=(0.28, 0.42), comp=(0.4, 0.95), desvio=0.14, junta_m=0.012, junta_cor=(0.24, 0.22, 0.19), liquen=0.05, irregular=0.03)),
        GRE: ("silhares", 1024, None, CORES[GRE], 0.93, 53, dict(fiada=(0.28, 0.42), comp=(0.4, 0.95), desvio=0.12, junta_m=0.010, junta_cor=(0.34, 0.30, 0.24), liquen=0.01, irregular=0.03)),
        GRT: ("silhares", 512, None, CORES[GRT], 0.93, 60, dict(fiada=(0.40, 0.60), comp=(0.7, 1.3), desvio=0.10, junta_m=0.010, junta_cor=(0.36, 0.32, 0.25), liquen=0.04)),
        GRM: ("silhares", 512, None, CORES[GRM], 0.93, 61, dict(fiada=(0.35, 0.55), comp=(0.6, 1.2), desvio=0.12, junta_m=0.010, junta_cor=(0.28, 0.25, 0.21), liquen=0.03)),
        MUR: ("old_stone_wall", 512, 1.5, CORES[MUR], 0.95, 54, dict(saturacao=0.5)),
        TEL: ("roof_09", 512, 0.9, CORES[TEL], 0.85, 55, dict(saturacao=0.5)),
        TEC: ("roof_09", 256, 0.8, CORES[TEC], 0.85, 56, dict(saturacao=0.1)),
        CALV: ("plastered_stone_wall", 512, 0.9, CORES[CALV], 0.92, 57, dict(saturacao=0.15)),
        GRV: ("plastered_stone_wall", 256, 1.2, CORES[GRV], 0.92, 58, dict(saturacao=0.15)),
        LAJ: ("large_sandstone_blocks", 512, 0.6, CORES[LAJ], 0.93, 59, dict(saturacao=0.2)),
        GCI: ("silhares", 512, None, CORES[GCI], 0.93, 62, dict(fiada=(0.42, 0.62), comp=(0.45, 0.9), desvio=0.07, junta_m=0.006, gasto_m=0.015, junta_cor=(0.42, 0.40, 0.37), grao=0.45, liquen=0.0)),
    }
    # imagens próprias, sem relevo: granito liso da capela e da laje, bloco com letras e patine da estátua
    PROPRIAS = {GCL: (lambda: _granito(CORES[GCL]), 0.93), PED: (lambda: _pedestal_img(CORES[PED])[::-1], 0.9), BRE: (lambda: _patine()[::-1], 0.55)}
    M = {}
    for nome, cor in CORES.items():
        mt = bpy.data.materials.get(nome)
        if mt:
            M[nome] = mt
            continue
        mt = bpy.data.materials.new(nome)
        mt.use_nodes = True
        mt.use_backface_culling = False
        nt = mt.node_tree
        b = nt.nodes["Principled BSDF"]
        b.inputs["Roughness"].default_value = {FER: 0.55, FEV: 0.5, BRO: 0.5, BRE: 0.5, BRV: 0.55, VID: 0.25}.get(nome, 0.9)
        b.inputs["Base Color"].default_value = (*[c ** 2.2 for c in cor], 1)
        if nome in T:
            tid, n, con, cor_, rug, sem, ex = T[nome]
            b.inputs["Roughness"].default_value = rug
            tex, nor = _foto(tid, n, ESCALA[nome], cor_, con, sem, **ex)
            ti = nt.nodes.new("ShaderNodeTexImage")
            ti.image = imagem(nome, tex)
            nt.links.new(ti.outputs["Color"], b.inputs["Base Color"])
            tn = nt.nodes.new("ShaderNodeTexImage")
            tn.image = imagem(nome + "_normal", nor)
            tn.image.colorspace_settings.name = "Non-Color"
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nm.inputs["Strength"].default_value = 0.6
            nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
        if nome in PROPRIAS:
            faz, b.inputs["Roughness"].default_value = PROPRIAS[nome]
            ti = nt.nodes.new("ShaderNodeTexImage")
            ti.image = imagem(nome, faz())
            nt.links.new(ti.outputs["Color"], b.inputs["Base Color"])
        M[nome] = mt
    return M


def _objeto(nome, obra, elemento, pai, M, aresta=None):
    """Junta as faces num objeto. aresta: ângulo (graus) acima do qual uma aresta entre faces lisas fica viva. UV em metros: as paredes ao longo do pano, os telhados ao longo da pendente, o chão em planta."""
    fs = [(p, mt, l) for p, mt, l in obra.f if len(p) > 2]
    P = np.concatenate([p for p, _, _ in fs])
    V, idx = np.unique(np.round(P, 4), axis=0, return_inverse=True)
    idx = idx.ravel()
    mats, faces, mi, liso, i = [], [], [], [], 0
    for p, mt, l in fs:
        f = [int(v) for v in idx[i:i + len(p)]]
        i += len(p)
        f = [v for j, v in enumerate(f) if v != f[j - 1]]
        if len(f) < 3 or len(set(f)) < len(f):
            continue
        a = np.zeros(3)
        for b, c in zip(f[1:-1], f[2:]):
            a += np.cross(V[b] - V[f[0]], V[c] - V[f[0]])
        if np.linalg.norm(a) < 2e-6:
            continue
        if mt not in mats:
            mats.append(mt)
        faces.append((f, a / np.linalg.norm(a)))
        mi.append(mats.index(mt))
        liso.append(l)
    me = bpy.data.meshes.new(nome)
    me.from_pydata(V.tolist(), [], [f for f, _ in faces])
    for mt in mats:
        me.materials.append(M[mt])
    me.polygons.foreach_set("material_index", mi)
    me.polygons.foreach_set("use_smooth", liso)
    uv = []
    for (f, n), k in zip(faces, mi):
        p = V[f]
        proprio = getattr(obra, "uv", {}).get(mats[k])  # materiais com imagem posta à medida
        if proprio:
            uv.append(proprio(p, n))
            continue
        h = math.hypot(n[0], n[1])
        if h < 0.17:
            u, v = p[:, 0], p[:, 1]
        else:
            u = (-n[1] * p[:, 0] + n[0] * p[:, 1]) / h
            v = p[:, 2] / h  # comprimento ao longo da pendente
        e = ESCALA.get(mats[k], 2.0)
        uv.append(np.c_[u, v] / e)
    me.uv_layers.new(name="UVMap")
    me.uv_layers.active.data.foreach_set("uv", np.concatenate(uv).ravel().astype(np.float32))
    me.update()
    if aresta:
        me.validate()
        me.set_sharp_from_angle(angle=math.radians(aresta))
    ob = bpy.data.objects.new(nome, me)
    ob["elemento"] = elemento
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = pai
    return ob, sum(len(f) - 2 for f, _ in faces)


LISTA = [
    ("Igreja_Santa_Maria_dos_Anjos", "igreja_anjos", igreja_anjos),
    ("Igreja_Misericordia", "igreja_misericordia", igreja_misericordia),
    ("Igreja_Santo_Estevao", "igreja_estevao", igreja_estevao),
    ("Capela_Bom_Jesus", "capela_bom_jesus", capela_bom_jesus),
    ("Capela_Senhor_do_Encontro", "capela_encontro", capela_encontro),
    ("Estatua_Sao_Teotonio", "estatua", estatua_teotonio),
]


def igrejas(ctx):
    """Constrói as igrejas. ctx: dict com `cota` (função (x, y) → altitude do terreno), `zref` (cota zero da cena, por
    omissão 0: as peças são desenhadas em altitude e descem zref), `pai`, `pai_estatua` e `so` (lista de elementos)."""
    M = materiais()
    r = dict(plantas=[], lajeados=[], ancoras={}, medidas={}, objetos=[], terreno=[], pontos=[])
    zref = ctx.get("zref", 0.0)
    for nome, el, fn in LISTA:
        if ctx.get("so") and el not in ctx["so"]:
            continue
        o = Obra()
        o.zref = zref
        d = fn(o, ctx["cota"])
        o.f = [(p - [0, 0, zref], mt, l) for p, mt, l in o.f]
        ob, tri = _objeto(nome, o, el, ctx.get("pai_estatua") if el == "estatua" else ctx.get("pai"), M, d.get("aresta"))
        r["objetos"].append(ob)
        r["plantas"].append([[float(a), float(b)] for a, b in d["planta"]])
        if d.get("lajeado"):
            r["lajeados"].append([[float(a), float(b)] for a, b in d["lajeado"]])
        r["terreno"] += [(p, z, k) for p, z, k in d.get("terreno", [])]
        r["pontos"] += [tuple(map(float, p)) for p in d.get("pontos", [])]
        x, y, z = (float(v) for v in d["ancora"])
        r["ancoras"][el] = [x, y, z - zref]
        r["medidas"][el] = {"triangulos": tri}
        print(f"  {nome}: {tri} triângulos")
    return r
