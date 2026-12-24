"""Igrejas da Fortaleza de Valença (0.8): Santo Estêvão, Santa Maria dos Anjos, Misericórdia, Bom Jesus, capela do
Senhor do Encontro e estátua de São Teotónio.

Integração no construir.py (depois de haver cena e terreno):

    from pecas.igrejas import igrejas
    r = igrejas(cota=cota_t, pai=GRUPOS["Igrejas"], pai_estatua=GRUPOS["Estatua"])
    EVITAR += [np.array(p) for p in r["plantas"]]      # onde não vão casas nem árvores
    MEDIDAS.update(r["medidas"]); MEDIDAS["ancoras"].update(r["ancoras"])
    # r["lajeados"]: polígonos (x, y) do lajeado dos adros, para o chão por classes

- cota(x, y): altitude do terreno desenhado (só a usam a estátua e a escadaria de Santo Estêvão);
- pai, pai_estatua: objetos-mãe (ou None);
- so: lista de nomes de elementos, para construir só alguns ("igreja_estevao", ...).

O módulo cria os seus materiais (prefixo `igr_`, um por elemento arquitetónico) e um objeto por igreja, com
`elemento` igual ao da 0.7. As peças trazem as normais certas: não lhes correr recalc_face_normals.

De onde vêm as medidas: planta, orientação e cotas da nuvem de pontos do LiDAR de 2025 (planos dos telhados com 3 cm
de desvio-padrão); vãos, molduras e remates das fotografias, retificadas no plano de cada fachada com câmaras
resolvidas sobre pontos da nuvem (r2_b, r2_c, r2_d, igreja_romanica_*, igreja_rosacea, igreja_lateral_relevo e o drone
topo-vila-para-N). Todas as igrejas usam um referencial Q (ver solidos.py): s para a esquerda de quem olha para a
fachada (norte, nas viradas a poente), z a altitude, d para fora da fachada.
"""
import math

import bpy
import numpy as np

from .solidos import PI, Obra, Q, arco, ret

# materiais
CAN, GRA, GRE, CAL, CALV, TEL, TEC, MAV, MAA, MAE, FER, FEV, BRO, VID, SOM, MUR, LAJ, REL, CXL = (
    "igr_cantaria", "igr_granito_anjos", "igr_granito_escuro", "igr_cal", "igr_cal_velha", "igr_telha", "igr_telha_cinza",
    "igr_madeira_verde", "igr_madeira_azul", "igr_madeira_escura", "igr_ferro", "igr_ferro_verde", "igr_bronze",
    "igr_vidro", "igr_sombra", "igr_muro_adro", "igr_laje", "igr_relevo", "igr_caixilho")
# metros por imagem de cada material com textura
ESCALA = {CAN: 3.0, GRA: 4.0, GRE: 3.0, CAL: 3.0, CALV: 4.0, TEL: 3.0, TEC: 3.0, MUR: 4.0, LAJ: 4.0}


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
    q.em(0, -20.2, 1).pano([(-4.7, 81.0), (4.7, 81.0), (4.7, 81.85), (0, 84.3), (-4.7, 81.85)], 0.0, CAL)  # empena da nave sobre a capela-mor
    for sg in (-1, 1):  # pilastra na passagem da nave à capela-mor
        q.lado(sg * 4.70, sg).caixa(-20.25, -19.4, 78.0, 81.6, -0.4, 0.14, CAN, sem="tb")
    # testeira nascente: cunhais, cornija, empena, cruz e pináculos
    E = q.em(0, -28.6, 1)
    E.pano([(-4.35, 66.6), (4.35, 66.6), (4.35, 81.3), (0, 83.4), (-4.35, 81.3)], 0, CAL)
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
        q.em(sg * 7.0, fim, 1).pano([(-2.35, 77.2), (2.35, 77.2)] + ([(2.35, 80.85), (-2.35, 79.4)] if sg < 0 else [(2.35, 79.4), (-2.35, 80.85)]), 0, CAL)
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
        c = [(-2.35, 66.6), (2.35, 66.6)] + ([(2.35, 78.85), (-2.35, 77.3)] if sg < 0 else [(2.35, 77.3), (-2.35, 78.85)])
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
    q.em(11.55, -23.9, 1).pano([(-2.3, 66.6), (2.3, 66.6), (2.3, 73.85), (-2.3, 75.05)], 0, CAL)
    # anexos do norte: o do meio, com porta e postigo, e o alto, em gaveto
    agua(N, -15.35, -9.45, -0.05, 76.6, 4.95, 74.98)
    N.pano(ret(-15.0, -9.4, z0, 74.9), 4.5, CAL, [janela(N, -12.05, 0.45, 74.05, 74.55, 0, 0.24, 4.5, 0.2), dict(poly=ret(-12.55, -11.6, g, 71.35), prof=0.3, fundo=MAE, lado=CAN)])
    N.moldura(ret(-12.55, -11.6, g - 0.3, 71.35), ret(-12.8, -11.35, g - 0.3, 71.62), 4.47, 4.56, CAN)
    q.em(11.55, -15.1, 1).pano([(-2.25, 73.0), (2.25, 73.0), (2.25, 74.85), (-2.25, 76.45)], 0, CAL)
    agua(N, -9.55, -5.55, -0.05, 77.95, 3.85, 76.5)
    N.pano(ret(-9.4, -5.85, z0, 76.45), 3.45, CAL, [janela(N, -7.35, 0.36, 75.45, 75.95, 0, 0.2, 3.45, 0.2)])
    q.em(11.0, -9.42, 1).pano([(-1.75, 74.5), (1.75, 74.5), (1.75, 76.45), (-1.75, 77.85)][::1], 0, CAL)
    q.em(11.0, -5.85, 0).pano([(-1.75, z0), (1.75, z0), (1.75, 76.45), (-1.75, 77.8)], 0, CAL,
                              [janela(q.em(11.0, -5.85), 0.35, 0.5, 74.9, 75.45, 0, 0.2, 0, 0.2), dict(poly=ret(-1.3, -0.35, g, 71.4), prof=0.3, fundo=MAE, lado=CAN)])
    q.em(11.0, -5.85).moldura(ret(-1.3, -0.35, g - 0.3, 71.4), ret(-1.52, -0.13, g - 0.3, 71.65), -0.03, 0.06, CAN)
    q.caixa(12.32, 12.86, g - 1.7, 76.42, -6.35, -5.78, CAN, sem="bc")

    # ---- capela baixa do sul, atrás da torre (só o telhado se vê no drone)
    S = q.lado(-9.3, -1)
    agua(S, -24.2, -13.95, -0.05, 75.2, 5.75, 73.75)
    S.pano(ret(-23.9, -13.9, 66.6, 73.7), 5.35, CAL)
    cornija(S, -24.0, -13.9, 73.4, 73.66, 0.22, d=5.35)
    q.em(-11.95, -23.9, 1).pano([(-2.7, 66.6), (2.7, 66.6), (2.7, 75.05), (-2.7, 73.7)], 0, CAL)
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
    return dict(planta=planta, lajeado=lajeado, ancora=q.p(ts, 96.5, td))


def _caixa_livre(p0, p1, v, z0, z1):
    """Faces (s, z, d) de uma caixa com a base no paralelogramo p0, p1, p1 + v, p0 + v."""
    r = [p0, p1, p1 + v, p0 + v]
    b, c = [(x[0], z0, x[1]) for x in r], [(x[0], z1, x[1]) for x in r]
    return [[b[i], b[(i + 1) % 4], c[(i + 1) % 4], c[i]] for i in range(4)] + [b[::-1], c]
