"""Porta do Rosal (por fora e por dentro) e Porta de Salvaterra.

Medidas: fotografias 20 a 24 e 83 (Rosal), 30 a 34 (Salvaterra), com o LiDAR de 2025 a dar a escala e as posições.

O que o construir.py chama, por ordem:
  portas(), eixos()      posição das portas e dos vãos; os panos são os de dados/muralhas.json (tracado.py)
  terreno(X, Y, Z)       chão plano à frente das portas e o degrau do terrapleno escondido dentro dos muros
  recortes()             bocas das passagens, a tirar ao terreno (o chão delas é feito aqui)
  construir(pai…)        as peças; devolve as zonas a manter livres de casas e árvores
Contrato com as muralhas: em cada porta o pano passa inteiro e liso, com o vão aberto por PORTAS[…]["vao"].
"""
import math

import bpy
import numpy as np
import shapely
import shapely.affinity
from shapely.geometry import LineString, Point, Polygon

from kit import solo

from . import arq, natural, pedra
from .arq import K, Peca, Plano, arco, circ, ret, unit
from .guaritas import guarita
from .igrejas import fiada_grade, perfil_cornija

# Rosal: a guarita está no LiDAR a (−351,3; 82,3) e as fotos 21, 22 e 83 mostram o arco quase por baixo dela.
ROSAL = dict(ponto=(-351.45, 81.28), normal=(-0.66, -0.75), soleira=30.85, r=1.05, omb=2.4)
# face de dentro: aresta do LiDAR de (−350,8; 104,9) a (−333,0; 93,8)
DENTRO = dict(ponto=(-342.09, 99.95), normal=(0.53, 0.848), soleira=31.30, r=1.05, omb=2.35, topo=41.62)
# Salvaterra: o pano fica em ponto + 0,6 n (aresta de cima); o frontispício avança até ponto + 2,0 n
SALVA = dict(ponto=(-232.6, 202.5), normal=(-0.99, -0.12), soleira=33.0, r=1.075, omb=2.34, frente=2.0, fundo=-1.95, topo=39.0,
             # por trás do arco a passagem alarga para dentro e tem teto direito (fotografia 35, câmara resolvida com a nuvem):
             # meia largura de cada lado (à direita e à esquerda de quem sai) em tras e na face de dentro, e cota da verga
             tras=1.05, dir0=1.10, dir1=1.50, esq0=1.15, esq1=2.15, verga=37.35)

quadro = lambda D: Plano(D["ponto"], D["normal"])


# ================================================================ ligação ao resto da maqueta


def portas():
    """Portas com o vão aberto no pano das muralhas (muralhas._arco) e as cotas para quadro_porta."""
    return {
        "porta_rosal": dict(ponto=ROSAL["ponto"], normal=ROSAL["normal"], elemento="porta_rosal", fixo=True, soleira=ROSAL["soleira"],
                            vao=dict(r=ROSAL["r"], omb=ROSAL["omb"])),
        "porta_salvaterra": dict(ponto=SALVA["ponto"], normal=SALVA["normal"], elemento="porta_salvaterra", fixo=True, soleira=SALVA["soleira"],
                                 vao=dict(de=-1.55, ate=2.0, verga=SALVA["verga"] + 0.05,
                                          dentro=(-SALVA["dir1"], SALVA["esq1"], SALVA["verga"]))),
    }


def eixos():
    """Eixo de cada passagem (x, y, chão), da boca de fora à de dentro."""
    R, I, S = quadro(ROSAL), quadro(DENTRO), quadro(SALVA)
    f = lambda P, d, z: [*P.p(0, 0, d)[:2], z]
    return [[f(R, 0, ROSAL["soleira"]), f(I, 0, DENTRO["soleira"])], [f(S, SALVA["frente"], SALVA["soleira"]), f(S, SALVA["fundo"] - 0.2, SALVA["soleira"])]]


def _local(D, X, Y):
    P = quadro(D)
    dx, dy = X - P.o[0], Y - P.o[1]
    return dx * P.t[0] + dy * P.t[1], dx * P.n[0] + dy * P.n[1]


def terreno(X, Y, Z):
    """Acertos do terreno junto às portas; corre depois de todos os outros. O degrau do terrapleno fica sempre
    dentro da espessura dos muros, e o chão das praças é o MDT, sem as lombas que a face das escarpas lhe dá."""
    Z = Z.copy()
    M = K.MDT
    # Rosal, por fora: praça plana e o terrapleno logo atrás da face
    s, d = _local(ROSAL, X, Y)
    m = (np.abs(s) < 5.0) & (d > -1.45) & (d < 9)
    Z[m] = np.minimum(M[m], 30.83)
    m = (s > -6.3) & (s < 5.6) & (d > -1.45) & (d < 5.8)   # lajeado: um só plano
    Z[m] = 30.83 - 0.012 * np.maximum(d[m], 0)
    m = (s > -12.3) & (s < -4.2) & (d > -0.4) & (d < 1.6)   # degrau de cantaria à direita
    Z[m] = np.minimum(Z[m], 30.95)
    m = (np.abs(s) < 2.7) & (d > -1.45) & (d < 3.6)
    Z[m] = 30.83
    m = (np.abs(s) < 5.0) & (d < -1.7) & (d > -7)
    Z[m] = np.maximum(Z[m], 39.7)
    # Rosal, por dentro
    s, d = _local(DENTRO, X, Y)
    m = (s > -10.0) & (s < 10.4) & (d > -1.35) & (d < 11)
    lado = np.where((np.abs(s) < 6.7) & (d < 5.2), 31.75, M)  # por baixo dos passeios, que são peças
    Z[m] = np.minimum(np.where((np.abs(s) < 2.3) | (d < 1.2), 31.27 + 0.055 * np.maximum(d, 0), lado), np.where(np.abs(s) < 6.7, 31.27 + 0.10 * np.maximum(d, 0), 32.75))[m]
    m = (s > -10.6) & (s < 11.6) & (d <= -1.35) & (d > -9)
    Z[m] = np.clip(Z, DENTRO["topo"] - 0.22, DENTRO["topo"] - 0.12 + 0.16 * np.maximum(-d - 0.9, 0))[m]
    # Salvaterra: praça, passagem e rua de dentro em planos seguidos
    s, d = _local(SALVA, X, Y)
    rampa = 32.99 - 0.045 * np.maximum(d - 2.0, 0) + 0.033 * np.maximum(-d - 1.0, 0)
    m = (s > -5.6) & (s < 6.6) & (d > 1.75) & (d < 24)
    Z[m] = np.clip(M, rampa - 0.02 - 0.05 * np.maximum(d - 12, 0), rampa + 0.02)[m]
    sm = np.interp(d, [a[1] for a in natural.MURO_CURVO], [a[0] for a in natural.MURO_CURVO])   # talude de erva por trás do muro curvo
    m = (s >= sm - 0.05) & (s < -5.0) & (d > 1.75) & (d < 30)
    Z[m] = np.minimum(Z, rampa + 0.02)[m]
    m = (s < sm - 0.05) & (s > sm - 1.6) & (d > 3.4) & (d < 30)
    Z[m] = np.maximum(Z, rampa + 0.70 * np.clip((33 - d) / 6, 0.4, 1))[m]
    dm = [-a[1] for a in MURETE]
    sm = np.interp(-d, dm, [a[0] for a in MURETE])                 # murete da relva por dentro (foto 35)
    sm = np.where(d < -9.6, -2.1, sm - 0.46)                       # o degrau do chão fica por trás do murete
    m = (s > sm) & (s < 2.4) & (d > -18) & (d <= 1.75)
    Z[m] = np.where(d > -2.3, 32.93, rampa)[m]            # por baixo do lajeado da passagem, que é uma peça e acaba numa soleira direita
    m = (s > -9.5) & (s <= sm) & (d > -9.6) & (d < -1.2)
    Z[m] = np.maximum(M, np.interp(-d, dm, [a[2] for a in MURETE]) - 0.10 + 0.10 * np.clip(-s - 3.4, 0, 7) * (d > -6))[m]
    # o MDT sobe em tenda encostado ao pano; na nuvem a relva e a calçada seguem num plano até ao talude (s = -10,5)
    m = (s <= sm) & (d < -0.6) & (((s > -10.4) & (d > -4.7)) | ((s > -9.0) & (d > -9.0)))
    Z[m] = np.minimum(Z, 33.93 + 0.11 * np.maximum(-s - 4.0, 0))[m]
    m = (s >= 2.4) & (s < 4.6) & (d >= -2.5) & (d < 0.3)
    Z[m] = rampa[m]
    m = (s >= 2.4) & (s < 4.6) & (d < -2.5) & (d > -5.6)
    Z[m] = np.maximum(Z, np.interp(-d, [2.0, 7.0, 14.5], [36.5, 36.4, 34.9]))[m]
    # corte da EN202: o passeio não sobe no canto entre o encontro nascente e o pano
    m = shapely.contains_xy(Polygon([(-53.4, -130.6), (-49.2, -131.2), (-49.9, -138.6), (-50.6, -139.6), (-54.5, -139.0)]), X, Y)
    Z[m] = np.minimum(Z[m], 27.80 + 0.045 * np.clip(-131 - Y[m], 0, 9))
    # baluarte nascente: as silvas ao pé do pano, que o MDT toma por chão (nuvem e ortofoto)
    m = (X > 248) & (X < 284) & (Y > 62.4) & (Y < 71.5)
    Z[m] = np.minimum(Z[m], 18.1)
    return Z


def _muro_curvo():
    """Eixo do muro curvo da praça de Salvaterra em 41 pontos (s, d do quadro da porta), comprimento, cota da praça e do topo."""
    cv = shapely.LineString(natural.MURO_CURVO)
    t, i = np.linspace(0, cv.length, 41), np.arange(41)
    q = np.array([cv.interpolate(v).coords[0] for v in t])
    z = 32.99 - 0.045 * np.maximum(q[:, 1] - SALVA["frente"], 0)
    return q, t, z, z + 0.80 * np.minimum(1.0, 0.45 + i / 9) * np.where(i < 30, 1, 1 - 0.07 * (i - 29))


def aparar(Z, xs, ys):
    """Acertos do chão depois de baixado à cota das capas: o talude não passa por cima do muro curvo de Salvaterra, e sai o
    monte em tenda (3 a 4 m) que o MDT traz encostado ao pano norte, ao lado do esporão."""
    X, Y = np.meshgrid(xs, ys)
    Z = Z.copy()
    q, t, _, alt = _muro_curvo()
    s, d = _local(SALVA, X, Y)
    k = (s > -13) & (s < -4) & (d > 2) & (d < 35)
    P, cv = shapely.points(s[k], d[k]), shapely.LineString(q)
    longe = np.maximum(shapely.distance(P, cv) - 0.75, 0)
    Z[k] = np.minimum(Z[k], np.interp(shapely.line_locate_point(cv, P), t, alt) - 0.08 + 0.62 * longe)
    from .muralhas import NOS_CAPA
    NOS_CAPA.extend(np.column_stack([X[k], Y[k]])[longe < 0.6].tolist())
    # rampa entre os dois muros abaixo do baluarte nascente (nuvem e ortofoto): enche a vala que ficava entre as capas
    k = shapely.contains_xy(natural.RAMPA_NE, X, Y)
    Z[k] = np.interp(X[k], *zip(*natural.RAMPA_COTA)) - 0.06
    # junto ao muro da estrada o chão fica por baixo da capa e sobe daí para dentro
    muro = shapely.LineString([(259.5, 79.6), (249.7, 76.4), (240.0, 73.2)])
    Pm = shapely.points(X[k], Y[k])
    capa = np.interp(shapely.line_locate_point(muro, Pm), [0.0, 10.262, 20.523], [14.3, 16.25, 17.975])
    Z[k] = np.minimum(Z[k], capa - 0.08 + 0.4 * np.maximum(shapely.distance(muro, Pm) - 0.75, 0.0))
    NOS_CAPA.extend(np.column_stack([X[k], Y[k]]).tolist())
    a, b = np.array([-159.99, 204.54]), np.array([-132.42, 195.74])
    u = (b - a) / np.hypot(*(b - a))
    fora = (X - a[0]) * -u[1] + (Y - a[1]) * u[0]
    k = (X > -164.5) & (X < -149) & (fora > 0) & (fora < 9)
    Z[k] = np.minimum(Z[k], 31.95 - 0.13 * (X[k] + 164.5) - 0.28 * fora[k])
    return Z


def nos_passagem(xs, ys):
    """Nós do chão a manter todos na malha: a passagem de Salvaterra, para a calçada não furar o lajeado."""
    X, Y = np.meshgrid(xs, ys)
    s, d = _local(SALVA, X, Y)
    m = ((np.abs(s) < 2.7) & (d > -5.0) & (d < 3.2)) | ((s > -11.6) & (s < 2.7) & (d > -10.4) & (d < -0.1))
    return np.column_stack([X[m], Y[m]])


def recortes():
    """Bocas das passagens por baixo do terrapleno (em planta): aí o terreno sai, e o chão e o teto são das peças."""
    R, I = quadro(ROSAL), quadro(DENTRO)
    f = lambda P, s0, s1, d0, d1: Polygon([P.p(s, 0, d)[:2] for s, d in ((s0, d0), (s1, d0), (s1, d1), (s0, d1))])
    z = [f(R, -1.3, 1.3, -2.0, -0.1), f(I, -1.3, 1.3, -1.75, -0.05)]
    z += [f(I, sg * 7.55, sg * 10.15, -1.75, -0.12) for sg in (-1, 1)]
    return shapely.union_all(z)


# ================================================================ peças comuns


def _passagem(p, A, B, r, omb, zA, zB, eA, eB, btA=0.0, passo=1.2, boca=0.9):
    """Passagem abobadada vista por dentro, de A a B (x, y no eixo). eA e eB: direção de s em cada boca; btA: talude da
    face em A, que a boca acompanha."""
    A, B = np.asarray(A, float)[:2], np.asarray(B, float)[:2]
    e = unit(B - A)
    k = 16
    prf = [(-r, 0.0)] + [(-r * math.cos(math.pi * i / k), omb + r * math.sin(math.pi * i / k)) for i in range(k + 1)] + [(r, 0.0)]
    L = float(np.hypot(*(B - A)))
    n = max(2, int(round(L / passo)))
    us = sorted({0.0, min(boca, L / 3), max(L - boca, 2 * L / 3), L} | {L * i / n for i in range(1, n) if boca < L * i / n < L - boca})
    lado = np.array([-e[1], e[0]])
    lado = lado if lado @ eA > 0 else -lado
    eA, eB = [np.asarray(v, float) * (1 if np.asarray(v, float) @ lado > 0 else -1) for v in (eA, eB)]

    def anel(u):
        f = u / L
        c = A + e * u
        t = eA if u == 0 else eB if u == L else lado
        z0 = zA + (zB - zA) * f
        return [np.array([*(c + t * s + (e * btA * h if u == 0 else 0)), z0 + h]) for s, h in prf]

    R = [anel(u) for u in us]
    for i in range(len(us) - 1):
        eixo = np.array([*(A + e * (us[i] + us[i + 1]) / 2), zA + 1.6])
        for j in range(len(prf) - 1):
            q = [R[i][j], R[i][j + 1], R[i + 1][j + 1], R[i + 1][j]]
            p.folha(q, "tunel_pedra", eixo - np.mean(q, 0))
        q = [R[i][0], R[i][-1], R[i + 1][-1], R[i + 1][0]]
        p.folha(q, "lajeado_porta", (0, 0, 1))


def _muro_corte(p, P, perfil, s0, s1, mat="porta_alvenaria", capa=None, esp=0.045):
    """Muro de perfil (d, z) entre s0 e s1; capa = material de uma camada fina por cima (musgo)."""
    p.extr(P.corte, perfil, s0, s1, mat)
    if capa:
        for (a, za), (b, zb) in zip(perfil[:-1], perfil[1:]):
            if abs(b - a) > 0.25 and min(za, zb) > 33.2:
                p.extr(P.corte, [(a, za - 0.02), (b, zb - 0.02), (b, zb + esp), (a, za + esp)], s0 + 0.02, s1 - 0.02, capa)


def materiais():
    """Materiais próprios das portas; a alvenaria é a dos panos (pecas/pedra.py)."""
    if "porta_alvenaria" not in K.MATS:
        pedra.materiais(1024)
    t, h = solo.textura_erva_fina(256, 1.5, 41)
    arq.material("musgo", (1, 1, 1), 1.0, K.imagem("musgo", np.clip(t * np.array([0.40, 0.44, 0.17]), 0, 1)), K.imagem("musgo_n", K.normais(np.asarray(h, float), 1.5)), 1.5, 0.8)
    arq.material("salva_silhar", (0.88, 0.81, 0.70), 0.93, bpy.data.images["aparelho_guarita"], bpy.data.images["aparelho_guarita_normal"], 4.0, 0.6)
    arq.material("salva_bloco", (0.88, 0.81, 0.70), 0.93, bpy.data.images["grao_granito"], bpy.data.images["grao_granito_normal"], 2.0, 0.7)
    arq.material("salva_cornija", (0.86, 0.775, 0.65), 0.93, bpy.data.images["grao_granito"], bpy.data.images["grao_granito_normal"], 2.0, 0.7)
    # por dentro de Salvaterra a cantaria está suja e húmida (foto 35)
    gr, grn = bpy.data.images["grao_granito"], bpy.data.images["grao_granito_normal"]
    arq.material("salva_passagem", (0.66, 0.60, 0.50), 0.95, gr, grn, 2.0, 0.7)
    arq.material("salva_teto", (0.40, 0.37, 0.32), 0.97, gr, grn, 2.0, 0.7)
    arq.material("piso_passagem", (0.60, 0.58, 0.55), 0.93, gr, grn, 2.0, 0.6)
    arq.material("placa_azul", (0.20, 0.36, 0.50), 0.5)
    arq.material("porta_verde", (0.10, 0.33, 0.32), 0.6)         # portas de dentro do Rosal, à sombra (foto 23: #032324)
    arq.material("vidro_loja", (0.10, 0.14, 0.18), 0.08)
    arq.material("vidro_reflexo", (0.74, 0.77, 0.76), 0.10)
    arq.material("vidro_dentro", (0.22, 0.33, 0.42), 0.08)
    arq.material("disco_salmao", (0.80, 0.42, 0.40), 0.6)
    arq.material("corten", (0.36, 0.23, 0.17), 0.85)
    arq.material("pilarete", (0.33, 0.34, 0.35), 0.5)


# ================================================================ Porta do Rosal


def rosal_fora(p, F0, n, sole, bt, zc, pg):
    """Arco de volta perfeita rente ao pano (foto 21): aduelas de meio metro, ombreiras de silhares desiguais, as impostas
    só marcadas para dentro do vão, e a guarita no cordão. F0 = ponto da face à cota da soleira; pg = Peca da guarita."""
    P = Plano(F0, n, bt, sole)
    r, omb = ROSAL["r"], ROSAL["omb"]
    zn = sole + omb
    p.aduelas(P, 0, zn, r, r + 0.50, -0.45, 0.035, 11, "porta_aduela", junta=0.016)
    larg = [(0.62, 0.40), (0.38, 0.66), (0.70, 0.42), (0.42, 0.58), (0.60, 0.36)]
    h = omb / 5
    for i, par in enumerate(larg):
        for sg, w in zip((-1, 1), par):
            q = sorted((sg * r, sg * (r + w)))
            z0 = sole - (0.5 if i == 0 else 0)
            p.extr(P.face, ret(q[0], q[1], z0 + 0.012, sole + (i + 1) * h - 0.012), -0.45, 0.035, "porta_cunhal")
            p.extr(P.face, ret(q[0] + 0.03, q[1] - 0.03, z0 + 0.1, sole + (i + 1) * h + (0.03 if i < 4 else -0.1)), -0.4, 0.018, "junta")
            if i == 4:  # imposta: ressalto de 5 cm para dentro do vão
                q = sorted((sg * (r - 0.05), sg * (r + 0.02)))
                p.extr(P.face, ret(q[0], q[1], zn - 0.24, zn), -0.6, 0.03, "porta_cunhal")
    # grelha de escoamento e, à direita de quem entra, o degrau de cantaria rente ao pano; o lajeado é do chão (natural.LAJES)
    H = Plano(F0, n)
    p.extr(H.planta, [(-4.4, -0.3), (-12.0, -0.3), (-12.0, 1.0), (-4.9, 1.25), (-4.4, 0.9)], sole - 0.8, sole + 0.24, "lajeado_porta", lado="porta_cunhal", tras="porta_cunhal")
    p.extr(H.planta, ret(-r + 0.02, r - 0.02, 0.03, 0.27), sole - 0.05, sole + 0.02, "ferro_forjado")
    p.caixa(H, -2.20, -1.85, sole + 1.25, sole + 1.48, -0.3, 0.05, "placa_metal")
    # ervas ralas no cordão e nas juntas do pano (fotos 20 e 21)
    r_ = np.random.default_rng(21)
    for _ in range(26):
        s_, z_ = r_.uniform(-9, 9), zc + 0.17 if r_.random() < 0.6 else r_.uniform(sole + 3.8, zc - 0.4)
        if abs(s_ - 0.45) < 1.3:
            continue
        for _k in range(3):
            p.bola(P.p(s_ + r_.uniform(-0.12, 0.12), z_ + r_.uniform(0, 0.05), 0.05), r_.uniform(0.035, 0.085), "musgo", 6, 0.8)
    # guarita: 0,45 m para a esquerda do eixo (condição G09)
    c = P.p(0.45, zc, 0.12)
    guarita(pg, c[:2], n, zc, ponta=True, porta=1)
    return P


def rosal_dentro(p):
    """Frente de dentro (fotos 23 e 24): pano com o arco ao meio entre dois contrafortes, duas portas, dois arcos altos
    nos cantos que dão para as escadas, muros laterais em rampa e o gradeamento no alto."""
    P = quadro(DENTRO)
    sole, r, omb, topo = DENTRO["soleira"], DENTRO["r"], DENTRO["omb"], DENTRO["topo"]
    zn = sole + omb
    alv = "porta_alvenaria"
    portas = ((4.30, 0.64, 32.30, 34.70), (-4.46, 0.56, 32.70, 34.76))  # (eixo, meia largura, soleira, verga)
    zpat = 37.62                                                         # patamar das escadas
    rc, znc = 1.16, 38.84                                                # arcos dos cantos
    pano = ret(-10.6, 11.4, 30.4, topo)
    pano = pano.difference(arco(0, 30.0, zn, r, 20))
    for s, w, z0, z1 in portas:
        pano = pano.difference(ret(s - w, s + w, z0, z1))
    for sg in (-1, 1):
        pano = pano.difference(arco(sg * 8.95, zpat - 0.05, znc, rc, 14))
    p.extr(P.face, pano, -1.9, 0.0, alv)
    # arco da passagem
    p.aduelas(P, 0, zn, r, r + 0.46, -0.5, 0.05, 11, "porta_aduela", junta=0.016)
    h = omb / 5
    for i, par in enumerate(((0.55, 0.62), (0.40, 0.36), (0.62, 0.50), (0.36, 0.42), (0.52, 0.56))):
        for sg, w in zip((-1, 1), par):
            q = sorted((sg * r, sg * (r + w)))
            p.extr(P.face, ret(q[0], q[1], sole - (0.5 if i == 0 else 0) + i * h + 0.012, sole + (i + 1) * h - 0.012), -0.5, 0.05, "porta_cunhal")
            p.extr(P.face, ret(q[0] + 0.03, q[1] - 0.03, sole + i * h + 0.1, sole + (i + 1) * h + (0.03 if i < 4 else -0.1)), -0.45, 0.032, "junta")
    # contrafortes em rampa, com o cimo musgoso
    for a, b in ((1.88, 3.22), (-3.26, -1.95)):
        _muro_corte(p, P, [(-0.3, 38.55), (0.0, 38.50), (0.75, 38.05), (2.05, 32.2), (2.35, 30.6), (-0.3, 30.6)], a, b, "porta_alvenaria_musgo", "musgo")
    # portas: lintel, ombreiras, folha envidraçada à esquerda e de tábuas verdes à direita
    for s, w, z0, z1 in portas:
        p.caixa(P, s - w - 0.5, s + w + 0.5, z1, z1 + 0.42, -0.4, 0.04, "porta_cunhal")
        for sg in (-1, 1):
            q = sorted((s + sg * w, s + sg * (w + 0.42)))
            p.fiadas(P, q[0], q[1], z0 - 0.1, z1, -0.4, 0.035, "porta_cunhal", 0.48, junta=0.014)
        p.caixa(P, s - w, s + w, z0 - 0.3, z0, -0.5, 0.10, "lajeado_porta")
    s, w, z0, z1 = portas[0]
    p.caixa(P, s - w, s + w, z0, z1, -0.38, -0.32, "vidro_loja")           # camadas a 2 cm umas das outras, para não tremerem
    v = ret(s - w, s + w, z0, z1)
    p.extr(P.face, v.difference(ret(s - w + 0.13, s + w - 0.13, z0 + 0.17, z1 - 0.13)), -0.32, -0.17, "porta_verde")
    # uma só folha de vidro (foto 23): o reflexo do céu e do largo em cima e à direita, o dístico claro com o círculo
    # salmão e a película de riscas finas em baixo
    x0, x1, y0, y1 = s - w + 0.13, s + w - 0.13, z0 + 0.17, z1 - 0.13
    vd = ret(x0, x1, y0, y1)
    ceu = Polygon([(x0, y1), (x1 - 0.32, y1), (x1 - 0.42, y1 - 0.50), (x0 + 0.26, y1 - 0.62), (x0, y1 - 0.12)]).intersection(vd)
    p.extr(P.face, ceu, -0.335, -0.30, "vidro_reflexo")
    p.extr(P.face, Polygon([(x0, y1 - 0.20), (x0 + 0.40, y1 - 0.70), (x0 + 0.40, y0), (x0, y0)]).intersection(vd).difference(ceu), -0.335, -0.30, "vidro_dentro")
    c = Point(s - 0.22, z0 + 1.50).buffer(0.15)
    p.extr(P.face, c, -0.355, -0.28, "disco_salmao")
    for zt, a, b, h in ((1.49, 0.03, 0.42, 0.07), (1.38, -0.05, 0.40, 0.07)):       # duas linhas de letras
        x = s + b
        for lt in (0.05, 0.03, 0.055, 0.05, 0.045, 0.055, 0.04, 0.05, 0.05):
            if x - lt < s + a:
                break
            p.caixa(P, x - lt, x, z0 + zt, z0 + zt + h, -0.355, -0.28, "caixilho")
            x -= lt + 0.016
    p.caixa(P, s - 0.08, s + 0.24, z0 + 1.28, z0 + 1.31, -0.355, -0.28, "disco_salmao")
    for i in range(14):
        p.caixa(P, s + 0.10, s + 0.34, z0 + 0.36 + i * 0.055, z0 + 0.375 + i * 0.055, -0.355, -0.28, "caixilho")
    s, w, z0, z1 = portas[1]
    p.caixa(P, s - w, s + w, z0, z1, -0.30, -0.20, "porta_verde")
    for i in range(1, 7):
        x = s - w + 2 * w * i / 7
        p.caixa(P, x - 0.012, x + 0.012, z0 + 0.03, z1 - 0.03, -0.20, -0.18, "porta_verde")
    p.caixa(P, s - w - 0.45, s + w + 0.45, z0 - 0.60, z0 - 0.30, -0.1, 0.50, "lajeado_porta")
    # arcos dos cantos: aduelas e nicho abobadado
    for sg in (-1, 1):
        c = sg * 8.95
        p.aduelas(P, c, znc, rc, rc + 0.38, -0.3, 0.04, 13, "porta_aduela", junta=0.014)
        for q in ((c - rc - 0.36, c - rc), (c + rc, c + rc + 0.36)):
            p.fiadas(P, q[0], q[1], zpat, znc, -0.3, 0.035, "porta_cunhal", 0.42, junta=0.012)
        k = 14
        prf = [(-rc, zpat)] + [(-rc * math.cos(math.pi * i / k), znc + rc * math.sin(math.pi * i / k)) for i in range(k + 1)] + [(rc, zpat)]
        eixo = np.array(P.p(c, 39.0, -2.4))
        for (sa, za), (sb, zb) in zip(prf, prf[1:] + prf[:1]):
            q = [np.array(P.p(c + x, z, d)) for x, z, d in ((sa, za, -0.02), (sb, zb, -0.02), (sb, zb, -4.2), (sa, za, -4.2))]
            p.folha(q, "tunel_pedra", eixo - np.mean(q, 0))
        p.folha([P.p(c + x, z, -4.2) for x, z in prf], "tunel_pedra", (*P.n, 0))
    # muros laterais em rampa e, por trás deles, as escadas para os arcos
    n_d, dz = 30, (zpat - 32.45) / 30
    dd = 0.27
    for sg in (-1, 1):
        a, b = sorted((sg * 6.62, sg * 7.42))
        _muro_corte(p, P, [(-0.3, 38.50), (0.0, 38.46), (4.55, 36.35), (4.75, 36.25), (4.75, 30.6), (-0.3, 30.6)], a, b, "porta_alvenaria_musgo", "musgo")
        _muro_corte(p, P, [(4.7, 35.05), (9.75, 34.35), (9.75, 30.6), (4.7, 30.6)], a, b, "porta_alvenaria_musgo", "musgo")
        a, b = sorted((sg * 7.42, sg * 10.05))
        perfil = [(-0.2, zpat), (1.6, zpat)]
        for i in range(1, n_d + 1):
            perfil += [(1.6 + (i - 1) * dd, zpat - i * dz), (1.6 + i * dd, zpat - i * dz)]
        fim = 1.6 + n_d * dd
        p.extr(P.corte, perfil + [(fim, 30.6), (-0.2, 30.6)], a, b, "lajeado_porta", lado="lajeado_porta")
        a, b = sorted((sg * 10.05, sg * 10.6))
        zf = 39.9 if sg > 0 else 38.6
        _muro_corte(p, P, [(-0.3, zf), (4.0, zf - 0.5), (fim, 35.4 if sg > 0 else 35.0), (fim, 30.6), (-0.3, 30.6)], a, b, "porta_alvenaria_musgo", "musgo")
    # corrimão de madeira junto ao arco da direita (foto 23)
    for h in (0.45, 0.95):
        p.barra(P.p(-7.75, zpat + h, 0.35), P.p(-7.75, zpat - 2.3 + h, 5.2), 0.09, "madeira_gradeamento", 0.05)
    for d in (0.35, 2.0, 3.6, 5.2):
        z = zpat - max(0.0, d - 1.6) * dz / dd
        p.barra(P.p(-7.75, z - 0.05, d), P.p(-7.75, z + 1.05, d), 0.09, "madeira_gradeamento")
    # passeios lajeados dos dois lados da calçada, com lancil
    zl = 32.03
    for pl in ([(3.2, 0), (6.64, 0), (6.64, 4.6), (5.4, 4.4), (3.6, 3.2), (1.80, 2.7), (1.80, 1.9), (3.2, 1.9)],
               [(-3.24, 0), (-6.64, 0), (-6.64, 4.8), (-4.4, 4.0), (-1.87, 2.8), (-1.87, 1.9), (-3.24, 1.9)]):
        p.extr(P.planta, pl, 30.8, zl, "lajeado_porta", lado="porta_cunhal", tras="porta_cunhal")
    # aparelho de ar condicionado com ripas, por baixo da porta envidraçada
    a, b, z0 = 5.35, 6.45, zl
    p.extr(P.planta, ret(a, b, 1.3, 2.9), z0, z0 + 1.0, "ferro_forjado")
    for i in range(7):
        z = z0 + 0.10 + i * 0.12
        p.caixa(P, a + 0.06, b - 0.06, z, z + 0.07, 2.88, 2.93, "madeira_gradeamento")
        p.extr(P.corte, ret(1.36, 2.84, z, z + 0.07), a - 0.03, a + 0.02, "madeira_gradeamento")
    # alminhas à direita (nicho pequeno com cruz)
    c = -7.0
    p.caixa(P, c - 0.55, c + 0.55, 30.8, 32.75, 4.8, 5.5, "igreja_cunhal")
    p.caixa(P, c - 0.65, c + 0.65, 32.75, 32.87, 4.75, 5.6, "igreja_cornija")
    p.caixa(P, c - 0.22, c + 0.22, 32.87, 33.35, 4.9, 5.4, "igreja_cunhal")
    p.caixa(P, c - 0.03, c + 0.03, 33.35, 34.0, 5.12, 5.18, "ferro_forjado")
    p.caixa(P, c - 0.17, c + 0.17, 33.72, 33.78, 5.125, 5.175, "ferro_forjado")
    p.caixa(P, c - 0.33, c + 0.33, 31.95, 32.6, 5.49, 5.515, "vao_sombra")
    # gradeamento fino no alto do pano
    for z in (topo + 0.50, topo + 0.93):
        p.barra(P.p(-10.4, z, -0.55), P.p(11.2, z, -0.55), 0.03, "aco_ponte")
    for i in range(15):
        s = -10.4 + i * 21.6 / 14
        p.barra(P.p(s, topo - 0.1, -0.55), P.p(s, topo + 0.93, -0.55), 0.035, "aco_ponte")
    return P


# ================================================================ Porta de Salvaterra


def _armas(p, P, s, z, w, d):
    """Escudo português com coroa, em relevo sobre o bloco central (desenho simplificado do que se lê nas fotos 31 e 34)."""
    h = 1.12 * w * 2
    f = lambda k: [(s - w * k, z + h / 2 * k), (s + w * k, z + h / 2 * k), (s + w * k, z - h * 0.12 * k)] + \
        [(s + w * k * math.cos(a), z - h * 0.12 * k - h * 0.38 * k * math.sin(a)) for a in np.linspace(0, math.pi, 13)[1:-1]] + [(s - w * k, z - h * 0.12 * k)]
    p.extr(P.face, Polygon(f(1.0)).difference(Polygon(f(0.88))), d - 0.05, d + 0.075, "porta_armas")
    p.extr(P.face, f(0.90), d - 0.05, d + 0.035, "porta_armas")
    for x in np.linspace(-0.62, 0.62, 3):  # castelos da bordadura
        for zz in (0.36, -0.30):
            p.caixa(P, s + x * w - 0.035, s + x * w + 0.035, z + zz * h - 0.04, z + zz * h + 0.05, d + 0.03, d + 0.065, "porta_armas")
    q = ret(s - 0.48 * w, s + 0.48 * w, z - 0.20 * h, z + 0.26 * h)
    p.extr(P.face, q, d + 0.03, d + 0.065, "porta_armas")
    for a, b in ((0, 0.03), (0.13, 0.03), (-0.13, 0.03), (0, 0.16), (0, -0.10)):  # quinas em cruz
        p.caixa(P, s + a - 0.036, s + a + 0.036, z + b - 0.045, z + b + 0.045, d + 0.06, d + 0.095, "porta_armas")
    # coroa fechada num bloco saliente
    z0 = z + h / 2 + 0.02
    p.extr(P.face, [(s - 0.24, z0), (s + 0.24, z0), (s + 0.29, z0 + 0.17), (s + 0.17, z0 + 0.25), (s - 0.17, z0 + 0.25), (s - 0.29, z0 + 0.17)], d - 0.05, d + 0.17, "porta_armas")
    for x in (-0.2, -0.1, 0, 0.1, 0.2):
        p.bola(P.p(s + x, z0 + 0.14, d + 0.17), 0.036, "porta_armas", 8)


def _cimalha(p, P, cv, sg, partes, tras, sal=0.46, pe=0.30, alt=0.37):
    """Pedras de cimalha ao longo da curva cv (em s, z; da esquerda para a direita, com o corpo por baixo): lábio de 6 cm e
    daí uma face inclinada contínua até pe, sem ressaltos."""
    prf = [(0.0, tras), (0.0, sal), (-0.06, sal), (-0.085, sal - 0.018), (-0.20, (sal + pe) / 2 + 0.012), (-alt + 0.03, pe), (-alt, pe), (-alt, tras)]
    for f0, f1 in partes:
        q = [cv.interpolate(f, normalized=True).coords[0] for f in np.linspace(f0, f1, 7)]
        if sg < 0:
            q = [(-s, z) for s, z in q[::-1]]
        p.varrer(P.face, q, prf, "salva_cornija")


def salvaterra(p, Pw, bt):
    """Frontispício de cantaria à frente do pano (fotos 30, 31, 33 e 34). Pw = quadro no ponto da porta, com d = 0 no eixo
    do pano. Remate em três peças soltas: dois meios frontões curvos e o bloco das armas, com um rasgo de cada lado
    aberto até ao pano da muralha."""
    P = Pw.sub(0, SALVA["frente"])
    sole, r, omb = SALVA["soleira"], SALVA["r"], SALVA["omb"]
    zn = sole + omb                      # 35,34: o fecho fica a 36,42, como na foto
    re, wi, wo, wb = r + 0.42, 1.44, 2.08, 2.34
    zr, zf, zl = 36.90, 37.24, 37.55     # fundo dos rasgos, cimo do friso, lábio da cornija
    cc, ri = 0.92, 1.22                  # meia largura do bloco central e bordo de dentro dos meios frontões
    tras = -0.95                         # fundo das peças da frente; por trás delas há o maciço
    sil, blo, cor = "salva_silhar", "salva_bloco", "salva_cornija"
    # corpo com o vão
    p.extr(P.face, ret(-wb, wb, sole - 0.7, zr).difference(arco(0, sole - 1, zn, r + 0.01, 24)), tras, 0.0, sil)
    p.aduelas(P, 0, zn, r, re, -0.6, 0.045, 13, blo, junta=0.016)
    # maciço que liga o frontispício ao pano; é o fundo dos rasgos
    p.extr(P.face, ret(-wb + 0.03, wb - 0.03, sole - 0.7, 38.88).difference(ret(-2.0, 1.45, sole - 1, SALVA["verga"])), -2.3, -0.93, "porta_alvenaria_norte")
    for sg in (-1, 1):
        x = lambda a, b: sorted((sg * a, sg * b))
        # ombreira do arco e imposta
        q = x(r, wi + 0.02)
        p.fiadas(P, q[0], q[1], sole - 0.4, zn - 0.30, -0.6, 0.045, blo, 0.52, junta=0.014)
        q = x(r - 0.06, wi + 0.02)
        p.caixa(P, q[0], q[1], zn - 0.30, zn - 0.22, -0.62, 0.075, cor)
        p.caixa(P, q[0], q[1], zn - 0.22, zn, -0.62, 0.105, cor)
        # contrapilastra atrás e pilastra à frente, em blocos almofadados
        q = x(wi, wb)
        p.fiadas(P, q[0], q[1], sole + 0.35, 36.28, tras, 0.10, blo, 0.55, junta=0.02)
        q = x(wi, wo)
        nb, z0, z1 = 5, sole + 0.80, 36.24
        hb = (z1 - z0) / nb
        p.caixa(P, q[0] + 0.02, q[1] - 0.02, z0 - 0.1, z1 + 0.05, 0.05, 0.21, "junta")
        for i in range(nb):  # cada bloco: corpo e almofada com chanfro
            b = ret(q[0], q[1], z0 + i * hb + 0.012, z0 + (i + 1) * hb - 0.012)
            p.extr(P.face, b, 0.05, 0.245, blo)
            p.extr(P.face, b.buffer(-0.045, join_style=2), 0.24, 0.275, blo)
        # base: plinto, degrau, toro e gola, a contornar a pilastra
        cam = lambda a, b, d: ([(a, -0.1), (a, d), (b, d), (b, -0.1)] if sg > 0 else [(-b, -0.1), (-b, d), (-a, d), (-a, -0.1)])
        p.extr(P.planta, [(q[0] - 0.24, tras), (q[0] - 0.24, 0.52), (q[1] + 0.24, 0.52), (q[1] + 0.24, tras)], sole - 0.7, sole + 0.17, blo)
        p.extr(P.planta, [(q[0] - 0.13, -0.3), (q[0] - 0.13, 0.41), (q[1] + 0.13, 0.41), (q[1] + 0.13, -0.3)], sole + 0.17, sole + 0.38, blo)
        z = sole + 0.38
        pb = [(-0.05, z), (0.10, z), (0.145, z + 0.04), (0.155, z + 0.09), (0.145, z + 0.14), (0.10, z + 0.18), (0.075, z + 0.19), (0.075, z + 0.23),
              (0.055, z + 0.26), (0.085, z + 0.30), (0.08, z + 0.35), (0.03, z + 0.40), (0.0, z + 0.44), (-0.05, z + 0.44)]
        p.varrer(P.planta, cam(wi, wo, 0.24), pb, cor)
        p.caixa(P, q[0], q[1], z, z + 0.45, -0.1, 0.24, blo)
        # capitel em molduras
        z = 36.28
        pc = [(-0.05, z), (0.03, z), (0.03, z + 0.07), (0.005, z + 0.09), (0.005, z + 0.20), (0.05, z + 0.24), (0.10, z + 0.33), (0.13, z + 0.36), (0.13, z + 0.47),
              (0.07, z + 0.50), (0.05, z + 0.60), (-0.05, z + 0.60)]
        p.varrer(P.planta, cam(wi, wo, 0.24), pc, cor)
        p.caixa(P, q[0], q[1], z, z + 0.6, -0.1, 0.24, blo)
        qb = x(wo - 0.05, wb)
        p.varrer(P.planta, ([(wo, 0.10), (wb, 0.10), (wb, tras)] if sg > 0 else [(-wb, tras), (-wb, 0.10), (-wo, 0.10)]), [(o * 0.8, z_) for o, z_ in pc], cor)
        # friso do lado e cornija grande, só até ao rasgo
        q = x(ri, wo)
        p.caixa(P, q[0], q[1], zr, zf + 0.02, tras, 0.24, blo)
        p.caixa(P, qb[0], qb[1], zr, zf + 0.02, tras, 0.10, blo)
        pk = [(-0.06, zf - 0.02), (0.03, zf - 0.02), (0.05, zf + 0.03), (0.16, zf + 0.09), (0.30, zf + 0.15), (0.42, zf + 0.20), (0.44, zf + 0.22), (0.44, zl), (-0.06, zl)]
        lado = [(ri, 0.24), (wo + 0.02, 0.24), (wo + 0.02, 0.10), (wb, 0.10), (wb, tras)]
        p.varrer(P.planta, lado if sg > 0 else [(-a, b) for a, b in lado[::-1]], pk, cor)
        p.extr(P.planta, [(sg * a, b) for a, b in ((ri, tras), (ri, 0.24), (wo, 0.24), (wo, 0.1), (wb, 0.1), (wb, tras))], zf - 0.03, zl, blo)
        # meio frontão curvo: tímpano e cornija em três ressaltos que segue o arco
        pts = [(ri, 38.66), (1.45, 38.60), (1.75, 38.47), (2.05, 38.28), (2.32, 38.04), (2.56, 37.76), (2.70, 37.56)]
        cv = LineString(pts)
        todo = Polygon(pts + [(ri, 37.56)])
        esp = lambda g: g if sg > 0 else shapely.affinity.scale(g, -1, 1, origin=(0, 0))
        p.extr(P.face, esp(todo.buffer(-0.02).intersection(ret(ri, 2.62, 37.0, 39.0))), tras + 0.02, 0.27, blo)
        # cimalha: na foto 31 é uma só face inclinada, com um lábio em cima; em três pedras com juntas ao raio
        _cimalha(p, P, cv, sg, ((0.0, 0.40), (0.415, 0.575), (0.59, 0.985)), tras + 0.03)
    # bloco central: friso, cornija e a tarja das armas com a cimalha curva
    p.caixa(P, -cc, cc, zr, zf + 0.02, tras, 0.10, blo)
    pk = [(-0.06, zf - 0.02), (0.03, zf - 0.02), (0.05, zf + 0.03), (0.16, zf + 0.09), (0.30, zf + 0.15), (0.42, zf + 0.20), (0.44, zf + 0.22), (0.44, zl), (-0.06, zl)]
    p.varrer(P.planta, [(-cc, 0.10), (cc, 0.10)], pk, cor)
    p.caixa(P, -cc, cc, zf - 0.03, zl, tras, 0.10, blo)
    top = lambda s: 38.98 - 0.20 * (s / cc) ** 2
    ss = np.linspace(-cc, cc, 13)
    p.extr(P.face, [(-cc, zl - 0.01), (cc, zl - 0.01)] + [(s, top(s) - 0.05) for s in ss[::-1]], tras + 0.02, 0.12, blo)
    for a, b, sob in ((-cc, -0.36, 0.0), (-0.35, 0.35, 0.05), (0.36, cc, 0.0)):  # três pedras; a do meio mais saliente
        _cimalha(p, P, LineString([(s, top(s) + sob) for s in np.linspace(a, b, 9)]), 1, ((0.0, 1.0),), tras + 0.02, 0.36 + sob, 0.24 + sob)
    _armas(p, P, 0, 37.96, 0.33, 0.12)
    for sg in (-1, 1):
        for a, b, z, h, d in ((ri, wo, zf, 0.32, 0.262), (wi, wo, zr - 0.02, 0.0, 0), (wi + 0.05, wo - 0.05, 36.22, 1.5, 0.297)):
            if h:
                q = sorted((sg * a, sg * b))
                p.escorridos(P, q[0], q[1], z, h, d, u0=0.31 * sg + z)
        q = sorted((sg * (ri + 0.02), sg * 2.5))
    p.escorridos(P, -cc, cc, zf, 0.33, 0.122, 0.2)
    p.escorridos(P, -cc + 0.02, -0.36, 38.45, 0.85, 0.142, 0.5)
    p.escorridos(P, 0.36, cc - 0.02, 38.45, 0.85, 0.142, 0.9)
    # placa metálica na pilastra direita
    p.caixa(P, -(wi + 0.52), -(wi + 0.12), 34.18, 34.44, 0.27, 0.29, "placa_metal")
    _salvaterra_dentro(p, Pw)
    return P


def _face_dentro(s):
    """Afastamento (d) da face de dentro do pano no quadro da porta: o pano faz 5,6° com o frontispício (nuvem)."""
    return SALVA["fundo"] - 0.0965 * s


def _salvaterra_dentro(p, P):
    """Passagem e boca de dentro (fotografia 35): ombreiras de cantaria a abrir para a vila, teto direito de lajes à cota
    da verga, imposta na ombreira norte e os dois rasgos do remate abertos para a passagem por cima do arco. A ombreira
    sul não se vê na fotografia: é igual à outra, sem imposta."""
    sole, zv, d0 = SALVA["soleira"], SALVA["verga"], SALVA["tras"]
    for sg, a, b in ((1, SALVA["dir0"], SALVA["dir1"]), (-1, SALVA["esq0"], SALVA["esq1"])):
        A, B = np.array([sg * a, d0]), np.array([sg * b, _face_dentro(sg * b)])
        e = unit(B - A)
        n = np.array([e[1], -e[0]]) * (-sg if e[1] < 0 else sg)
        n = n if n[0] * sg < 0 else -n                          # para dentro da passagem
        L = float(np.hypot(*(B - A)))
        Q = Plano(P.p(*[A[0]], 0, A[1])[:2], P.t * n[0] + P.n * n[1])
        fim = 1 if (np.array(P.p(B[0], 0, B[1])[:2]) - Q.o) @ Q.t > 0 else -1
        # muro de cantaria em fiadas de 0,42 m com as juntas desencontradas
        nf = 10
        h = (zv - sole + 0.3) / nf
        r = np.random.default_rng(35 + sg)
        lim = sorted((0.0, fim * L))
        p.extr(Q.face, ret(lim[0], lim[1], sole - 0.4, zv + 0.05), -0.42, -0.02, "junta")
        for i in range(nf):
            z0 = sole - 0.3 + i * h
            cs = [0.0]
            while cs[-1] < L - 0.35:
                cs.append(cs[-1] + r.uniform(0.55, 1.0))
            cs = np.array(cs) / cs[-1] * L
            for u, v in zip(cs[:-1], cs[1:]):
                x = sorted((fim * (L - u), fim * (L - v)))
                p.extr(Q.face, ret(x[0] + 0.006, x[1] - 0.006, z0 + 0.006, z0 + h - 0.006), -0.40, r.uniform(-0.008, 0.006), "salva_passagem")
        # cunhal: silhares a virar para a face da vila, uns compridos e outros curtos
        I = Plano(P.p(B[0], 0, B[1])[:2], (0.99971, 0.02415))
        s_ = 1 if (np.array(P.p(B[0] + sg, 0, B[1])[:2]) - I.o) @ I.t > 0 else -1
        for i in range(nf):
            z0 = sole - 0.3 + i * h
            x = sorted((0.0, s_ * (0.52 if i % 2 else 0.30)))
            p.extr(I.face, ret(x[0], x[1], z0 + 0.006, z0 + h - 0.006), -0.3, 0.012, "salva_passagem")
        if sg > 0:
            x = sorted((fim * (L + 0.05), fim * (L - 0.95)))
            p.caixa(Q, x[0], x[1], 36.34, 36.42, -0.1, 0.06, "salva_passagem")
            p.caixa(Q, x[0], x[1], 36.42, 36.50, -0.1, 0.10, "salva_passagem")
            x = sorted((fim * (L - 0.06), fim * (L - 0.40)))
            p.caixa(Q, x[0], x[1], 34.12, 34.44, 0.0, 0.022, "placa_azul")
    # teto: lajes atravessadas, da face de dentro ao maciço do frontispício
    larg = lambda f, lado: SALVA[lado + "0"] + (SALVA[lado + "1"] - SALVA[lado + "0"]) * f
    nl = 5
    for i in range(nl):
        q = []
        for f in (i / nl, (i + 1) / nl):
            q += [(f, larg(f, "dir") + 0.2), (f, -larg(f, "esq") - 0.2)]
        pl = [(s, d0 + (_face_dentro(s) - d0) * f) for f, s in (q[0], q[1], q[3], q[2])]
        g = 0.006 if i else 0.0
        pl = [(s, d - g if k < 2 else d + (0.006 if i < nl - 1 else 0.0)) for k, (s, d) in enumerate(pl)]
        p.extr(P.planta, pl, zv, zv + 0.40, "salva_teto")
    p.extr(P.planta, [(1.3, d0 - 0.05), (-1.4, d0 - 0.05), (-2.2, SALVA["fundo"] + 0.4), (1.6, SALVA["fundo"] + 0.1)], zv + 0.02, zv + 0.38, "junta")
    # chão: lajeado até uma soleira na face de dentro
    c = [(SALVA["dir0"] + 0.1, d0 + 0.1), (-SALVA["esq0"] - 0.1, d0 + 0.1), (-SALVA["esq1"] - 0.1, _face_dentro(-SALVA["esq1"])), (SALVA["dir1"] + 0.1, _face_dentro(SALVA["dir1"]))]
    p.extr(P.planta, c, sole - 0.5, sole + 0.02, "piso_passagem")
    p.extr(P.planta, ret(-SALVA["r"], SALVA["r"], d0 - 0.05, SALVA["frente"] + 0.6), sole - 0.5, sole + 0.004, "lajeado_porta")
    f = lambda s, d: (s, _face_dentro(s) + d)
    p.extr(P.planta, [f(SALVA["dir1"], 0.30), f(-SALVA["esq1"], 0.30), f(-SALVA["esq1"], -0.02), f(SALVA["dir1"], -0.02)], sole - 0.5, sole + 0.045, "piso_passagem")


# murete do canteiro de relva por dentro, à esquerda de quem sai (fotografia 35 e nuvem): (s, d, cota de cima)
MURETE = [(-2.15, -1.80, 33.84), (-3.55, -3.7, 33.88), (-4.8, -5.5, 33.92), (-6.2, -7.5, 33.94), (-7.6, -9.4, 33.72)]


def salvaterra_rua(p, P):
    """Rua por dentro da porta: muro do terrapleno e passeio de lajes de um lado, murete da relva do outro (fotografia 35)."""
    p.extr(P.planta, [(1.88, _face_dentro(1.88) + 0.1), (2.95, _face_dentro(2.95) + 0.1), (2.95, -5.3), (1.88, -5.3)], 32.4, 36.92, "porta_alvenaria_norte")
    rua = lambda d: 33.0 + 0.033 * max(-d - 1.0, 0)
    for (s0, d0, z0), (s1, d1, z1) in zip(MURETE[:-1], MURETE[1:]):
        e = unit(np.array([s1 - s0, d1 - d0]))
        n = np.array([-e[1], e[0]])
        n = n if n[0] < 0 else -n                               # para o lado da relva
        f = lambda s, d, w: (s + n[0] * w, d + n[1] * w)
        base = lambda a, b: [f(s0, d0, a), f(s1, d1, a), f(s1, d1, b), f(s0, d0, b)]
        zb = rua((d0 + d1) / 2)
        p.extr(P.planta, base(-0.28, 0.05), zb - 0.5, zb + 0.24, "porta_alvenaria_norte")      # sapata em degrau
        p.extr(P.planta, base(0.0, 0.46), zb - 0.5, min(z0, z1) - 0.10, "porta_alvenaria_norte")
        p.extr(P.planta, base(-0.03, 0.50), min(z0, z1) - 0.10, min(z0, z1), "socalco_capa")
    # passeio de lajes ao longo do muro e da casa, em troços porque a rua sobe
    fora = [(1.45, _face_dentro(1.45)), (1.17, -2.7), (-0.27, -5.23), (-1.58, -7.26), (-2.75, -9.1)]
    casa = [(1.90, _face_dentro(1.9)), (1.90, -2.7), (1.90, -5.23), (0.0, -7.26), (-1.3, -9.1)]
    for i in range(4):
        p.extr(P.planta, [fora[i], casa[i], casa[i + 1], fora[i + 1]], 32.5, rua((fora[i][1] + fora[i + 1][1]) / 2) + 0.13, "piso_passagem")


def salvaterra_praca(p, P):
    """Mobiliário da praça (foto 30; posições tiradas da câmara resolvida) e o muro de suporte à esquerda, por dentro."""
    ch = lambda d: 32.99 - 0.045 * max(d, 0)
    for s in (2.26, 0.90, -0.62, -2.18, -3.63):  # pilaretes
        c = P.p(s, 0, 8.45)
        p.torno((c[0], c[1], ch(8.45) - 0.15), [(0.055, 0), (0.055, 0.98), (0.045, 1.0)], "pilarete", k=12)
    for s, sg in ((3.75, -1), (-5.15, 1)):  # postes de luz
        z = ch(8.5)
        p.caixa(P, s - 0.17, s + 0.17, z - 0.2, z + 0.03, 8.35, 8.7, "ferro_forjado")
        p.caixa(P, s - 0.08, s + 0.08, z, z + 1.05, 8.44, 8.6, "pilarete")
        p.caixa(P, s - 0.085, s + 0.085, z + 1.05, z + 3.8, 8.435, 8.605, "corten")
        a, b = sorted((s + sg * 0.05, s + sg * 0.75))
        p.caixa(P, a, b, z + 3.60, z + 3.66, 8.44, 8.60, "pilarete")
    for s, d, h, w in ((2.74, 0.62, 0.95, 0.10), (-4.67, 2.09, 1.42, 0.15)):  # painéis de informação
        z = ch(d)
        p.caixa(P, s - w, s + w, z - 0.1, z + h * 0.62, d - 0.05, d + 0.05, "corten")
        p.caixa(P, s - w, s + w, z + h * 0.62, z + h, d - 0.05, d + 0.05, "caixilho")
    # gradeamento de ripas de madeira à esquerda
    A, B = np.array([6.20, 0.75]), np.array([4.75, 13.2])
    L = np.hypot(*(B - A))
    e = (B - A) / L
    n = int(L / 0.155)
    for i in range(n + 1):
        q = A + e * L * i / n
        z = ch(q[1])
        p.barra(P.p(q[0], z - 0.12, q[1]), P.p(q[0], z + 1.0, q[1]), 0.07, "madeira_gradeamento", 0.045)
    for h in (0.22, 0.80):
        n_ = np.array([e[1], -e[0]]) * 0.05
        a, b = A + n_, B + n_
        p.barra(P.p(a[0], ch(a[1]) + h, a[1]), P.p(b[0], ch(b[1]) + h, b[1]), 0.05, "corten")
    # muro curvo baixo de alvenaria à direita, a segurar o talude de erva
    f = SALVA["frente"]
    q, t, z, alt = _muro_curvo()
    q = q - [0, f]
    g = np.gradient(q, axis=0)
    g = np.column_stack([-g[:, 1], g[:, 0]]) / np.hypot(*g.T)[:, None] * 0.22
    m = pedra.Muro()
    for i in range(40):
        k = i + 1
        for sg in (-1, 1):
            a, b = q[i] + sg * g[i], q[k] + sg * g[k]
            f4 = [P.p(a[0], z[i] - 0.9, a[1]), P.p(b[0], z[k] - 0.9, b[1]), P.p(b[0], alt[k], b[1]), P.p(a[0], alt[i], a[1])]
            uv = [(t[i], z[i] - 0.9), (t[k], z[k] - 0.9), (t[k], alt[k]), (t[i], alt[i])]
            m.face(f4 if sg > 0 else f4[::-1], "porta_alvenaria_norte", uv if sg > 0 else uv[::-1])
        a, b, c, d = q[i] + g[i], q[k] + g[k], q[k] - g[k], q[i] - g[i]
        m.face([P.p(a[0], alt[i], a[1]), P.p(b[0], alt[k], b[1]), P.p(c[0], alt[k], c[1]), P.p(d[0], alt[i], d[1])][::-1], "socalco_capa",
               [(t[i], 0.0), (t[k], 0.0), (t[k], 0.44), (t[i], 0.44)][::-1])
    for i in (0, 40):
        a, b = q[i] + g[i], q[i] - g[i]
        m.face([P.p(a[0], z[i] - 0.9, a[1]), P.p(b[0], z[i] - 0.9, b[1]), P.p(b[0], alt[i], b[1]), P.p(a[0], alt[i], a[1])], "porta_alvenaria_norte")
    m.objeto("Muro_curvo_Salvaterra", "porta_salvaterra", "Portas")


# ================================================================ entrada


def _talude(ponto, normal):
    """Talude do pano da escarpa mais perto da porta (0,1 se não houver)."""
    best = (9.0, 0.1)
    for e in getattr(K, "ESC_DADOS", []):
        dd = np.hypot(*(e["xy"] - np.asarray(ponto)).T)
        i = int(np.argmin(dd))
        if dd[i] < best[0]:
            best = (float(dd[i]), float(np.broadcast_to(e["bt"], len(e["xy"]))[i]))
    return best[1]


def construir(pai, pai_guaritas, quadro_porta=None):
    """Faz as portas. quadro_porta(id) → (F0, normal, soleira, topo, cota do cordão), do construir.py."""
    if "salva_silhar" not in K.MATS:
        materiais()
    F0, n, sole, topo, zc = quadro_porta("porta_rosal")
    p, pg = Peca(), Peca()
    bt = _talude(ROSAL["ponto"], n)
    P = rosal_fora(p, F0, n, sole, bt, zc, pg)
    I = rosal_dentro(p)
    A = P.p(0, sole, -0.02)
    _passagem(p, A, I.p(0, 0, -0.02), ROSAL["r"] + 0.012, ROSAL["omb"], sole, DENTRO["soleira"], P.t, I.t, btA=bt)
    for Q, z in ((Plano(F0, n), sole), (I, DENTRO["soleira"])):  # chão da boca, até à face
        p.extr(Q.planta, ret(-ROSAL["r"], ROSAL["r"], -0.5, 0.04), z - 0.4, z + 0.003, "lajeado_porta")
    p.objeto("Porta_Rosal", "porta_rosal", pai)
    pg.objeto("Guarita_Rosal", "porta_rosal", pai_guaritas)
    S = quadro(SALVA)
    quadro_porta("porta_salvaterra")  # fica registada para as âncoras das placas
    p = Peca()
    salvaterra(p, S, _talude(SALVA["ponto"], S.n))
    p.objeto("Porta_Salvaterra", "porta_salvaterra", pai)
    p = Peca()
    salvaterra_praca(p, S.sub(0, SALVA["frente"]))
    salvaterra_rua(p, S)
    p.objeto("Praca_Salvaterra", "porta_salvaterra", pai)
    z = lambda Q, s0, s1, d0, d1: np.array([Q.p(s, 0, d)[:2] for s, d in ((s0, d0), (s1, d0), (s1, d1), (s0, d1))])
    return {"porta_rosal": [z(Plano(F0, n), -5, 5, 0.3, 14), z(I, -10.7, 10.7, -4, 14)],
            "porta_salvaterra": [z(S, -6.4, 6.6, 0.3, 18), z(S, -2.9, 2.4, -15, -2)]}


def prova(pai, chao, piso):
    """Portas de prova com panos lisos simples, para o ver_pecas.py."""
    n = unit(ROSAL["normal"])
    F0 = np.array(ROSAL["ponto"]) + n * 0.02
    construir(pai, pai, lambda _: (F0, n, ROSAL["soleira"], 40.3, 39.2))
    m = Peca()
    P = Plano(F0 - n * 0.02, n, 0.1, ROSAL["soleira"])
    m.extr(P.face, ret(-14, 14, 30, 40.3).difference(arco(0, 29, ROSAL["soleira"] + ROSAL["omb"], ROSAL["r"], 20)), -3.0, 0.0, "porta_alvenaria")
    m.extr(P.corte, circ(0, 39.2, 0.17, 10), -14, 14, "guarita_moldura")
    S = Plano(quadro(SALVA).p(0, 0, 0.6 + 0.16 * 5), SALVA["normal"], 0.16, SALVA["soleira"])
    m.extr(S.face, ret(-8.6, 8.5, 32, 39).difference(ret(-2.0, 1.45, 31, SALVA["verga"])), -3.0, 0.0, "porta_alvenaria_norte")
    m.extr(S.corte, circ(0, 37.9, 0.17, 10), -8.6, 8.5, "guarita_moldura")
    m.objeto("Panos_prova", "escarpas", pai)
    cx, cy = ROSAL["ponto"]
    piso(cx - 30, cy - 30, cx + 22, cy + 3, ROSAL["soleira"] - 0.05)
    piso(cx - 6, cy + 20, cx + 40, cy + 55, 31.6)
    piso(-262, 180, -205, 225, 32.9)
