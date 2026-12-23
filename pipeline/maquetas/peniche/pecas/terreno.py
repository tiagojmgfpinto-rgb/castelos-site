"""Peniche: o sítio — relevo composto, chão por classes, mar, rochedos, relvados e a base redonda.

O relevo junta duas leituras do LiDAR: fora da massa construída vale o MDT; em cima dos terraplenos (que o MDT
atravessa por baixo) vale o MDS. Junto a cada muralha o terreno é limpo dos dois lados: numa faixa à volta da linha
cada célula toma a cota do chão firme mais próximo do seu lado, para o pano nascer limpo, sem cunhas nem rampas.
"""
import math

import numpy as np
import shapely
from scipy import ndimage as ndi
from scipy.spatial import Delaunay

from kit import chao, chao_blender, solo
from kit.cena import arvore_modelo
from kit.geometria import area, densificar
from kit.texturas import fbm

from . import arriba
from . import tracado as T
from .base import (AQUI, BASE_C, BASE_R, CLS, CONTORNO, GRUPOS, LPASSO, LXS, LYS, MATS, MDS, MDT, MEDIDAS, NIVEL, VEG, XG, YG,
                   Malha, amostra, bpy, comprimentos, lado_da_linha, rng, unit, uv_mundo)

# eixo da ponte: perpendicular ao pano norte, no ponto PORTA_S dele (0,95 m à frente da crista); 30,1 m até ao campo
_p, _q = np.array(T.MURALHAS[1]["pts"][4][:2]), np.array(T.MURALHAS[1]["pts"][5][:2])
_t = unit(_q - _p)
_a = _p + _t * T.PORTA_S + np.array([-_t[1], _t[0]]) * 0.95
PONTE = dict(a=_a, b=_a + np.array([-_t[1], _t[0]]) * 30.1, deck=10.70, largura=3.6)
FORTIM = dict(c=np.array([-10.5, -62.2]), r=12.0, topo=17.05, chao=14.3)
ZT = []  # grelha do terreno, depois de compor()

# zona da fortaleza onde a massa construída do MDS é terrapleno (fora dela há casas da vila)
ZONA = shapely.Polygon([(-152, -42), (-126, 30), (-82, 42), (-50, 66), (-28, 110), (30, 100), (30, 94), (79, 122), (106, 78), (98, 62), (154, 62),
                        (140, 30), (130, 8), (126, -16), (100, -8), (86, 6), (62, 18), (20, -30), (5, -20), (-60, -14), (-100, -18)])
# fosso da ponte: rocha, menos o relvado a poente
GULLY = shapely.Polygon([(62.5, 45.0), (66.5, 74.5), (72.0, 76.0), (106.0, 76.5), (120.0, 64.0), (99.0, 60.0), (94.0, 38.0), (76.0, 41.0)])

# o túnel segue a direito de uma boca à outra (c37 vê o mar através dele); 7,6 m de vão e o fecho a c. 5 m da água (c36, c51)
TUNEL = dict(eixo=np.array([(75.7, 16.7), (86.95, 41.4)]),
             # (boca, normal para fora, comprimento do canal, topo do paramento ou None = 2,4 m acima do fecho)
             bocas=[(np.array([75.7, 16.7]), np.array([-0.338, -0.941]), 4.0, None),   # baía
                    (np.array([86.95, 41.4]), np.array([0.282, 0.959]), 5.0, None)],   # fosso, na face do pano em talude
             largura=7.6, nascenca=NIVEL + 1.0, fundo=NIVEL - 1.4)
TUNEL["fecho"] = TUNEL["nascenca"] + TUNEL["largura"] / 2
TUNEL["paramento"] = TUNEL["fecho"] + 2.4  # topo do paramento das bocas


def boca_perto(x, y):
    """Pontos à frente ou à volta de uma boca do túnel, onde os panos e as escarpas param acima do paramento."""
    k = np.zeros(np.shape(x), bool)
    for b, n, _, topo in TUNEL["bocas"]:
        if topo is not None:  # esta boca tem paramento próprio até cima: os panos não se cortam
            continue
        t = np.array([n[1], -n[0]])
        rs = (np.asarray(x) - b[0]) * t[0] + (np.asarray(y) - b[1]) * t[1]
        rd = (np.asarray(x) - b[0]) * n[0] + (np.asarray(y) - b[1]) * n[1]
        k |= (np.abs(rs) < TUNEL["largura"] / 2 + 3.4) & (rd > -4.0) & (rd < 3.0)
    return k


def canais_tunel(X, Y):
    """Células dos canais de água entre cada boca do túnel e o mar (ou o fosso)."""
    k = np.zeros(X.shape, bool)
    for b, n, comp, _ in TUNEL["bocas"]:
        t = np.array([n[1], -n[0]])
        rel_s = (X - b[0]) * t[0] + (Y - b[1]) * t[1]
        rel_d = (X - b[0]) * n[0] + (Y - b[1]) * n[1]
        k |= (np.abs(rel_s) < TUNEL["largura"] / 2 + 0.3) & (rel_d > -2.5) & (rel_d < comp)
    return k


# mar: células abaixo do nível, em manchas grandes (o mar aberto, o porto e o fosso da ponte, que enche com a maré)
_ag = MDT < NIVEL
_lab, _k = ndi.label(_ag)
_tam = ndi.sum(np.ones_like(_lab), _lab, np.arange(1, _k + 1)) * LPASSO ** 2
# no fosso da ponte a água está à altura das fotografias (maré cheia): enche até à cota 1,7 do fundo rochoso
FUNDO_FOSSO = shapely.contains_xy(shapely.Polygon([(66, 48), (69, 72), (88, 75), (97, 72), (97, 60), (94.5, 44), (92, 38), (76, 43)]), XG, YG) & (MDT < 1.7)
AGUA = np.isin(_lab, np.nonzero(_tam > 150)[0] + 1) | canais_tunel(XG, YG) | FUNDO_FOSSO
_maior = np.argmax(_tam) + 1
MAR_ABERTO = _lab == _maior
D_AGUA = ndi.distance_transform_edt(AGUA) * LPASSO        # distância à costa, dentro de água
D_MAR = ndi.distance_transform_edt(~MAR_ABERTO) * LPASSO  # distância ao mar aberto, em terra


def _fn(s, d):
    """Ponto da fachada nascente: s ao longo dela, d para fora."""
    t = unit(T.FN_B - T.FN_A)
    return tuple(T.FN_A + t * s + np.array([t[1], -t[0]]) * d)


FRENTE_CAPELA = [_fn(36.2, -2.0), _fn(36.2, 1.45), _fn(58.0, 1.45), _fn(58.0, -2.0)]   # corpo baixo com o portal


def edificios_shp():
    """Plantas de todos os edifícios da fortaleza (o chão por baixo deles é o que está à volta)."""
    ala = shapely.LineString(T.ALA).buffer(7.5, single_sided=True, cap_style="flat")   # corpo da ala, para dentro
    ps = [T.PAV_SUL, T.CORPO2, T.BRACO, T.ALTO, T.CORPO20, T.GALERIA, T.GALERIA_NAS, T.GALERIA_SUL, T.PARLATORIO, T.LIGACAO, T.PRISMA, FRENTE_CAPELA]
    return shapely.union_all([shapely.Polygon(p).buffer(0) for p in ps] + [ala])


def _preencher(Z, alvo, fonte, janela=None):
    """Dá às células `alvo` a cota da célula `fonte` mais próxima (dentro da janela r0:r1, c0:c1)."""
    r0, r1, c0, c1 = janela or (0, Z.shape[0], 0, Z.shape[1])
    f, a, z = fonte[r0:r1, c0:c1], alvo[r0:r1, c0:c1], Z[r0:r1, c0:c1]
    if not f.any() or not a.any():
        return
    ri, ci = ndi.distance_transform_edt(~f, return_distances=False, return_indices=True)
    z[a] = z[ri[a], ci[a]]


def _liso(Z, k):
    """Relevo sem cabeços dentro da máscara k (abertura de 5,5 m e alisamento só com as células de dentro)."""
    ab = np.where(k, ndi.grey_dilation(ndi.grey_erosion(np.where(k, Z, 99.0), size=11), size=11, mode="nearest"), 0.0)
    ab = np.where(k, np.minimum(ab, Z), 0.0)
    return ndi.gaussian_filter(ab, 2.5) / np.maximum(ndi.gaussian_filter(k.astype(float), 2.5), 1e-3)


def linhas_de_terra():
    """As linhas onde o terreno dá um salto: (pontos, fora, espessura, topo por vértice, alvenaria, faixa de fora)."""
    out = []
    for w in T.MURALHAS:
        p = np.array(w["pts"], float)
        out.append((p[:, :2], w["fora"], w["esp"], p[:, 2], w["alv"], 1.9))
    for w in T.MUROS_DENTRO:
        p = np.array(w["pts"], float)
        out.append((p[:, :2], w["fora"], w["esp"], p[:, 2], 99.0, 1.2))
    p = np.array(T.REVELIM_FORA, float)
    out.append((p[:, :2], 1, 1.5, p[:, 2], 98.0, 1.4))
    out.append((np.array(T.REVELIM_DENTRO, float), 1, 0.6, np.full(len(T.REVELIM_DENTRO), 14.0), 98.0, 1.2))
    p = np.array(T.MURO_RAMPA, float)
    out.append((p[:, :2], -1, 0.34, p[:, 2], 98.0, 1.0))
    p = np.array(T.MURO_FOSSO, float)
    out.append((p[:, :2], -1, 0.6, p[:, 2], 98.0, 1.2))
    return out


FOSSO_POENTE = shapely.Polygon([(50, 47), (71, 41), (68, 62), (69.5, 76), (52, 77), (46, 62)])   # chão do fosso a poente da ponte
SOCALCO = shapely.Polygon([(9.6, 60.2), (29.8, 47.2), (27.4, 41.0), (-4, 60.5), (-4, 66)])   # terraço plano a norte do bloco alto
PATIOS = [(shapely.Polygon([(-36, 5.5), (-28, 11.8), (-21.35, 21.7), (-9, 14), (0.4, 15.8), (12.4, 36.8), (-7.4, 50), (-13, 41)]).buffer(0.8), 15.35),
          (shapely.Polygon([(-32.4, 4.5), (-4.5, -13.7), (-9, -10.8), (-3.6, -4.6), (0, -7), (-27.6, 11.5), (-36, 4.5)]).buffer(1.4), 14.7),
          (shapely.Polygon(T.MUSEU).buffer(-0.2), 9.5),
          # por baixo da ala curva e do corpo que a liga aos pavilhões, até à face do muro branco
          (shapely.Polygon([p[:2] for p in [w for w in T.MUROS_DENTRO if w["nome"] == "Muro_ala"][0]["pts"][4:14]] + [(-31.5, 14.0), (-40.2, -2.6)]
                           + [p for p in T.ALA[::-1] if -73 < p[0] < -41]).buffer(-0.1), 13.6),
          # canto reentrante entre os panos poente e norte, por trás da figueira
          (shapely.Polygon([(-35.9, 51.9), (-34.2, 49.0), (-40, 47), (-43, 57), (-37.6, 54.4)]), 11.5), (shapely.Polygon(T.JARDIM_MUSEU).buffer(0.4), 9.9)]
SOB, JUNTO = [], []   # chão por baixo dos edifícios; nós da grelha junto dos muros (vão todos para a malha)


_r = ndi.gaussian_filter(np.random.default_rng(5).normal(size=XG.shape), 2.6)
RUIDO = np.clip(_r / (_r.std() * 2.0), -1, 1)   # ruído de c. 3 m para a beira da arriba


def compor():
    """Relevo da maqueta numa grelha de 0,5 m (a do LiDAR)."""
    X, Y = XG, YG
    ed = edificios_shp()
    zona = shapely.contains_xy(ZONA, X, Y)
    rev = shapely.contains_xy(shapely.Polygon([p[:2] for p in T.REVELIM_FORA] + T.REVELIM_DENTRO[1:-1]), X, Y)
    A, B = PONTE["a"], PONTE["b"]
    u = unit(B - A)
    nq = np.array([-u[1], u[0]])
    s_, d_ = (X - A[0]) * u[0] + (Y - A[1]) * u[1], (X - A[0]) * nq[0] + (Y - A[1]) * nq[1]
    Lp = np.linalg.norm(B - A)
    na_ponte = (s_ > -2.0) & (s_ < Lp + 0.5) & (np.abs(d_) < 2.6)
    c_f = FORTIM["c"]
    no_fortim = np.hypot(X - c_f[0], Y - c_f[1]) < FORTIM["r"] + 1.4
    massa = (zona | rev) & (CLS == 6) & (MDS - MDT > 0.9) & ~na_ponte & ~no_fortim
    # a abertura tira o que é estreito (parapeitos, guaritas, muretes) de cima dos terraplenos
    alto = np.where(massa, MDS, MDT)
    Z = np.where(massa, np.minimum(ndi.median_filter(alto, size=5), ndi.grey_opening(alto, size=9)), MDT)
    # células sem chão medido: debaixo dos edifícios (e 1,3 m à volta), das árvores em cima dos terraplenos e do Fortim
    nu = shapely.contains_xy(ed.buffer(1.3), X, Y) | (zona & VEG) | no_fortim
    faixas = np.zeros(X.shape, bool)
    lin = linhas_de_terra()
    dados = []
    for pts, fora, esp, topo, alv, fx in lin:
        x0, y0 = pts.min(0) - 10
        x1, y1 = pts.max(0) + 10
        c0, c1 = np.searchsorted(LXS, [x0, x1])
        r0, r1 = np.searchsorted(LYS, [y0, y1])
        d, qx, qy = lado_da_linha(X[r0:r1, c0:c1], Y[r0:r1, c0:c1], pts)
        d = d * fora
        # nas pontas a faixa acaba com a linha
        ok = np.ones(d.shape, bool)
        for e, o in ((0, 1), (-1, -2)):
            t = unit(pts[e] - pts[o])
            ex, ey = X[r0:r1, c0:c1] - pts[e][0], Y[r0:r1, c0:c1] - pts[e][1]
            ok &= (ex * t[0] + ey * t[1] < 0.6) | (np.hypot(ex, ey) > 9.0)
        d = np.where(ok, d, np.nan)
        dados.append(((r0, r1, c0, c1), d, qx, qy))
        with np.errstate(invalid="ignore"):
            faixas[r0:r1, c0:c1] |= (d > -esp - 2.2) & (d < fx)
    limpo = ~faixas & ~nu
    _preencher(Z, nu & ~faixas, limpo)
    # por baixo dos edifícios o chão desce: nenhuma encosta vizinha pode furar as paredes
    baixo = shapely.contains_xy(ed.buffer(-0.85), X, Y)
    parl = shapely.contains_xy(shapely.Polygon(T.PARLATORIO).buffer(-0.85), X, Y)
    limpo = ~faixas & ~shapely.contains_xy(ed, X, Y)
    SOB[:] = [(baixo, np.where(parl, 11.2, 13.0))]
    for (pts, fora, esp, topo, alv, fx), (jan, d, qx, qy) in zip(lin, dados):
        r0, r1, c0, c1 = jan
        z, lp = Z[r0:r1, c0:c1], limpo[r0:r1, c0:c1]
        # onde o terreno dá o salto: a meio do muro, ou debaixo da faixa de lajes que remata os muros finos dos pátios
        corte = -esp * 0.5 if esp >= 1.5 else -esp - 0.7 if alv == 99.0 else -esp - 0.4 if esp < 0.5 else -esp * 0.5 - 0.3
        with np.errstate(invalid="ignore"):
            JUNTO.append(np.column_stack([a[(d > corte - 0.8) & (d < (4.3 if alv < 8 else 2.2 if alv < 90 else corte + 0.8))] for a in (X[r0:r1, c0:c1], Y[r0:r1, c0:c1])]))
            dentro_f, fora_f = (d > -esp - 2.2) & (d <= corte), (d > corte) & (d < fx)
            _preencher(z, dentro_f, lp & (d <= -esp - 2.2) & (d > -esp - 8))
            _preencher(z, fora_f, lp & (d >= fx) & (d < fx + 7))
            # alisa o pé do pano sem misturar os dois lados: nada de dentes de rocha encostados à parede
            lado = d > corte
            peso = ndi.gaussian_filter(lado.astype(float), 2.0)
            alis = ndi.gaussian_filter(np.where(lado, z, 0.0), 2.0) / np.maximum(peso, 1e-3)
            k_ = lado & (d < fx + 1.5)
            f_ = np.clip((fx + 1.5 - d) / 1.5, 0, 1)
            z[k_] = (z * (1 - f_) + alis * f_)[k_]
            # por baixo da alvenaria é rocha: à frente do pano o terreno não desce mais do que a altura dela
            if alv < 90:
                ac = comprimentos(pts)
                best = np.full(d.shape, np.inf)
                zt = np.zeros(d.shape)
                for i in range(len(pts) - 1):
                    a, b = pts[i], pts[i + 1]
                    lg = ac[i + 1] - ac[i]
                    t = np.clip(((X[r0:r1, c0:c1] - a[0]) * (b - a)[0] + (Y[r0:r1, c0:c1] - a[1]) * (b - a)[1]) / lg ** 2, 0, 1)
                    dd = np.hypot(X[r0:r1, c0:c1] - a[0] - t * (b - a)[0], Y[r0:r1, c0:c1] - a[1] - t * (b - a)[1])
                    m = dd < best
                    best[m], zt[m] = dd[m], (topo[i] + (topo[i + 1] - topo[i]) * t)[m]
                # a beira da rocha é irregular e cai em rampa a pique, para a grelha não fazer caneluras na arriba
                beira = 1.5 + 0.6 * RUIDO[r0:r1, c0:c1]
                pe = zt - alv
                k = (d > corte) & (d < 4.2)
                rampa = pe - np.clip((d - beira) / 2.0, 0, 1) * (pe - NIVEL + 1.5)
                z[k] = np.maximum(z[k], rampa[k])
    # fosso a poente da ponte: sem os cabeços que o LiDAR apanhou dos arbustos e dos pegões
    k = shapely.contains_xy(FOSSO_POENTE, X, Y)
    f = np.clip(ndi.distance_transform_edt(k) * LPASSO / 2.0, 0, 1)
    Z = np.where(k, Z * (1 - f) + _liso(Z, k) * f, Z)
    # pátios interiores: o LiDAR esborrata para lá o beirado das galerias
    for pol, z in PATIOS:
        k = shapely.contains_xy(pol, X, Y)
        Z[k] = np.minimum(Z[k], z)
    # escadaria da capela: os degraus do LiDAR saem do terreno (a peça está em capela.py), fica só a rampa que lhe passa ao lado
    e_t = unit(T.FN_B - T.FN_A)
    e_s, e_d = (X - T.FN_A[0]) * e_t[0] + (Y - T.FN_A[1]) * e_t[1], (X - T.FN_A[0]) * e_t[1] - (Y - T.FN_A[1]) * e_t[0]
    k = (e_s > 24.5) & (e_s < 38.2) & (e_d > -0.5) & (e_d < 6.4)
    Z[k] = np.minimum(Z[k], np.interp(e_s[k], [24.5, 38.2], [12.65, 13.45]))
    k = shapely.contains_xy(SOCALCO, X, Y)
    Z[k] = 23.3
    ked = shapely.contains_xy(ed, X, Y) & ~shapely.contains_xy(shapely.Polygon(T.PARLATORIO), X, Y)
    for (jan, d, _, _), (_, _, esp, _, alv, fx) in zip(dados, lin):     # muros encostados a edifícios
        if alv > 90:
            r0, r1, c0, c1 = jan
            with np.errstate(invalid="ignore"):
                q = (d > -esp * 0.5 - 0.3) & (d < fx + 1.5) & ked[r0:r1, c0:c1]
            Z[r0:r1, c0:c1][q] = np.minimum(Z[r0:r1, c0:c1][q], 13.0)
    anel = shapely.contains_xy(ed.buffer(0.3), X, Y) & ~shapely.contains_xy(ed.buffer(-1.6), X, Y)   # degrau escondido nas paredes
    ponte_ = (s_ > -2.0) & (s_ < Lp + 2.0) & (np.abs(d_) < 5.0)
    JUNTO.append(np.column_stack([X[anel | ponte_], Y[anel | ponte_]]))
    k, zz = SOB[0]
    Z[k] = np.minimum(Z, zz)[k]
    # fundo do mar
    prof = np.clip(0.6 + 0.22 * D_AGUA, 0.6, 14.0)
    seco = Z > MDT + 1.5
    Z = np.where(AGUA & ~seco, np.minimum(Z, NIVEL - prof), Z)
    # debaixo da ponte o fosso continua de margem a margem
    za = amostra(Z, X + nq[0] * 3.8, Y + nq[1] * 3.8)
    zb = amostra(Z, X - nq[0] * 3.8, Y - nq[1] * 3.8)
    sob = (s_ > 0.3) & (s_ < Lp - 0.3) & (np.abs(d_) < 2.8)
    Z = np.where(sob, np.minimum((za + zb) / 2, PONTE["deck"] - 1.2), Z)
    Z = np.where((s_ > 21.0) & (s_ < 29.5) & (np.abs(d_) < 3.4), np.minimum(Z, 5.4), Z)     # o quarto arco fica desafogado
    # túnel: canais das bocas abaixo da água
    Z = np.where(canais_tunel(X, Y), np.minimum(Z, TUNEL["fundo"] - 0.3), Z)
    # fenda da arriba por baixo do arco com mata-cães, até ao mar
    c, n = np.array([-65.0, -19.9]), unit(np.array([-1.3, -3.8]))
    t = np.array([n[1], -n[0]])
    rs, rd = (X - c[0]) * t[0] + (Y - c[1]) * t[1], (X - c[0]) * n[0] + (Y - c[1]) * n[1]
    Z = np.where((np.abs(rs) < 7.5) & (rd > -8.0) & (rd < np.where(np.abs(rs) < 4.5, -1.4, -3.0)), np.maximum(Z, 13.45), Z)        # por trás do arco o adarve é de nível
    Z = np.where((np.abs(rs) < 1.25) & (rd > -1.4) & (rd < 9.0), np.minimum(Z, NIVEL - 0.8), Z)
    # revelim: a plataforma de erva chega certa aos muros, sem os dentes que o LiDAR deixa no degrau para o pátio
    plat = shapely.contains_xy(PLATAFORMA, X, Y)
    beira = plat & ~shapely.contains_xy(PLATAFORMA.buffer(-2.0), X, Y)
    _preencher(Z, beira, plat & ~beira)
    lis = _liso(Z, plat)
    Z = np.where(plat, lis, Z)
    muro_d = shapely.LineString(T.REVELIM_DENTRO[1:]).buffer(1.6)
    k = shapely.contains_xy(muro_d, X, Y) & ~plat & (Y > 77.0) & ~shapely.contains_xy(shapely.Polygon(T.MUSEU).buffer(0.1), X, Y) & ~rev_fora(X, Y)
    _preencher(Z, k, shapely.contains_xy(muro_d.buffer(3.0), X, Y) & ~k & ~plat & (Z < 13.5) & ~rev_fora(X, Y))
    # bicos de um ou dois metros que o LiDAR deixa na crista da arriba, junto aos parapeitos
    cr = (D_MAR < 16.0) & ~AGUA & (Z > NIVEL + 5.0) & ~shapely.contains_xy(GULLY.buffer(2.0), X, Y)
    baixa = np.minimum(Z, ndi.grey_opening(Z, size=7) + 0.15)
    Z = np.where(cr, ndi.gaussian_filter(np.where(cr, baixa, Z), 0.8), Z)
    Z = pes_regulares(Z, sob | AGUA | canais_tunel(X, Y))
    ZT[:] = [Z]
    return Z


REVELIM = shapely.Polygon([p[:2] for p in T.REVELIM_FORA] + T.REVELIM_DENTRO[1:-1]).buffer(0)
PLATAFORMA = REVELIM.difference(shapely.Polygon(T.MUSEU).buffer(-0.2)).difference(shapely.Polygon([(104, 77), (86.6, 77), (88.7, 92.3), (91.6, 94.6), (96, 92)])).difference(shapely.LineString([(96, 97.9), (86.5, 92.4)]).buffer(2.3))     # a passagem da porta do museu fica livre


def rev_fora(X, Y):
    """O lado de fora dos panos do revelim (glacis e fosso da vila)."""
    a = np.array([p[:2] for p in T.REVELIM_FORA], float)
    d, _, _ = lado_da_linha(X, Y, a)
    return d * (-1 if lado_da_linha(np.array([70.0]), np.array([92.0]), a)[0][0] > 0 else 1) > 0


def junto_glacis():
    """Nós do chão em filas paralelas ao muro baixo do glacis: a malha encontra-o a direito, sem dentes de serra no pé."""
    out = []
    for g in T.GLACIS:
        lin = shapely.LineString(g)
        for o in (0.0, 0.5, 1.1, 2.0):
            for s in ((1, -1) if o else (1,)):
                q = lin.offset_curve(o * s, join_style="mitre") if o else lin
                out.append(np.vstack([np.array(shapely.segmentize(p, 1.0).coords)[:, :2] for p in shapely.get_parts(q)]))
    return out


def pes_regulares(Z, fica):
    """O pé dos muros corre certo: numa faixa à frente de cada pano (e dos dois lados dos muros baixos) o chão toma a
    cota alisada ao longo do muro, com ±0,3 m de folga até 6 m dele. O LiDAR deixa aí restos do muro e dos arbustos, que
    faziam morros a trepar pela parede. A costa, a rocha do fosso da ponte e as bocas do túnel ficam como estão."""
    livre = fica | shapely.contains_xy(GULLY.buffer(2.0), XG, YG) | (D_MAR < 14.0) | (Z < NIVEL + 0.6)
    ponte_ = shapely.LineString([PONTE["a"], PONTE["b"]]).buffer(4.5)
    livre |= shapely.contains_xy(ponte_, XG, YG)
    linhas = [(np.array([p[:2] for p in w["pts"]], float), w["fora"], 1.4) for w in T.MURALHAS if w["nome"] in ("Poente_sul", "Baluarte_norte", "Porto")]
    linhas.append((np.array([p[:2] for p in T.REVELIM_FORA], float), 1, 1.0))
    linhas += [(np.array(g, float), s, 0.6) for g in T.GLACIS for s in (1, -1)]
    Z0, dmin = Z.copy(), np.full(Z.shape, np.inf)
    out = Z.copy()
    for pts, f, pe in linhas:
        ac = comprimentos(pts)
        ss = np.arange(0, ac[-1] + 0.5, 1.0)
        base = np.full((len(ss), 12), np.nan)
        for i in range(len(pts) - 1):
            t = unit(pts[i + 1] - pts[i])
            n = np.array([-t[1], t[0]]) * f
            k = np.nonzero((ss >= ac[i]) & (ss <= ac[i + 1]))[0]
            for j, o in enumerate(np.linspace(pe + 1.0, pe + 6.5, 12)):
                q = pts[i] + np.outer(ss[k] - ac[i], t) + n * o
                z = amostra(Z0, q[:, 0], q[:, 1])
                lv = amostra(livre.astype(float), q[:, 0], q[:, 1]) > 0.2
                # nos ângulos reentrantes o ponto cai do outro lado do muro seguinte
                d, _, _ = lado_da_linha(q[:, 0], q[:, 1], pts)
                base[k, j] = np.where(lv | (d * f < o * 0.7), np.nan, z)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            b = np.nanpercentile(base, 35, axis=1)
        ok = np.isfinite(b)
        if ok.sum() < 4:
            continue
        b = np.interp(ss, ss[ok], b[ok])
        b = ndi.gaussian_filter1d(ndi.median_filter(b, 9, mode="nearest"), 4.0, mode="nearest")
        x0, y0 = pts.min(0) - 9
        x1, y1 = pts.max(0) + 9
        c0, c1 = np.searchsorted(LXS, [x0, x1])
        r0, r1 = np.searchsorted(LYS, [y0, y1])
        X, Y = XG[r0:r1, c0:c1], YG[r0:r1, c0:c1]
        d, qx, qy = lado_da_linha(X, Y, pts)
        d = d * f
        s = np.zeros(X.shape)
        perto = (d > -0.6) & (d < 8.5)
        lin = shapely.LineString(pts)
        s[perto] = shapely.line_locate_point(lin, shapely.points(X[perto], Y[perto]))
        z_b = np.interp(s, ss, b)
        z = Z0[r0:r1, c0:c1]
        u = np.clip((d - pe - 1.0) / 5.5, 0, 1)
        u = u * u * (3 - 2 * u)
        alvo = z_b + np.clip(z - z_b, -0.3, 0.3) * np.clip((d - pe) / 2.5, 0, 1)
        novo = alvo * (1 - u) + z * u
        k = perto & ~livre[r0:r1, c0:c1] & (d < dmin[r0:r1, c0:c1]) & (np.abs(z - z_b) < 6.0)
        out[r0:r1, c0:c1][k], dmin[r0:r1, c0:c1][k] = novo[k], d[k]
    # terreiro do porto: pavimento alisado; enrocamento: talude corrido, os blocos vêm em rochedos()
    est = shapely.Polygon([*T.MURO_PORTO_BAIXO, (190, -30), (190, 70), (157, 70)]).buffer(0)
    mb = shapely.LineString(T.MURO_PORTO_BAIXO[1:])
    d_mb = np.full(XG.shape, 99.0)
    c_ = (XG > 135) & (YG > -15) & (YG < 65)
    d_mb[c_] = shapely.distance(mb, shapely.points(XG[c_], YG[c_]))
    ter_, enr_ = shapely.Polygon(T.TERREIRO).buffer(0), shapely.Polygon(T.ENROCAMENTO).buffer(0)
    # o desnível cai todo por trás do muro: por fora a rua chega de nível ao betão
    JUNTO.extend(junto_glacis())
    fora_ = est.difference(ter_).union(est.union(ter_).intersection(mb.buffer(0.8))).buffer(0)
    JUNTO.append(np.vstack([np.array(shapely.segmentize(mb.offset_curve(o), 0.8).coords)[:, :2] for o in (-1.4, -0.9, -0.4, 0.0, 0.4, 0.9, 1.4)]))
    for pol, sg, desce in ((ter_, 1.6, 0.0), (enr_, 2.2, 0.45), (fora_, 3.0, 0.0)):
        k = shapely.contains_xy(pol, XG, YG) & ~AGUA & (Z < 9.0)
        p = np.maximum(ndi.gaussian_filter(k.astype(float), sg / LPASSO), 1e-3)
        lis = ndi.gaussian_filter(np.where(k, out, 0.0), sg / LPASSO) / p
        f = np.clip(ndi.distance_transform_edt(k) * LPASSO / 0.8, 0, 1)
        if pol is not enr_:                # de cada lado do muro baixo o chão chega-lhe de nível, sem rampa: conta só o que está a mais de 2 m
            k2 = k & (d_mb > 2.0) & (shapely.contains_xy(est.difference(ter_), XG, YG) if pol is fora_ else True)
            p2 = ndi.gaussian_filter(k2.astype(float), 3.0 / LPASSO)
            l2 = ndi.gaussian_filter(np.where(k2, out, 0.0), 3.0 / LPASSO) / np.maximum(p2, 1e-4)
            a = np.clip((4.0 - d_mb) / 2.0, 0, 1) * (p2 > 1e-3)
            lis, f = lis * (1 - a) + l2 * a, np.maximum(f, a * (d_mb < 4.0))
        out = np.where(k, out * (1 - f) + (np.maximum(lis - desce, NIVEL + 0.1)) * f, out)
    return out


def _tremer(g, amp=0.32):
    """Contorno natural: arestas de 0,45 m deslocadas por ruído de 0,6 a 2,5 m (lajes sem cortes retos)."""
    g = shapely.segmentize(g.buffer(0.35).buffer(-0.7).buffer(0.35), 0.7)

    def t(P):
        x, y = P[:, 0], P[:, 1]
        dx = (fbm(x / 2.4, y / 2.4, 1.0, 81) - 0.5) * 2.2 + (fbm(x / 0.7, y / 0.7, 1.0, 82) - 0.5) * 0.9
        dy = (fbm(x / 2.4, y / 2.4, 1.0, 83) - 0.5) * 2.2 + (fbm(x / 0.7, y / 0.7, 1.0, 84) - 0.5) * 0.9
        return P + np.column_stack([dx, dy]) * amp * 2
    return shapely.make_valid(shapely.transform(g, t)).buffer(0)


def classes_do_chao():
    """As classes de dados/chao.json com as correções da volta 2: a rocha só onde a ortofoto e as fotografias a mostram (a
    classificação tomava por rocha a sombra dos muros e os pavimentos do porto e do revelim) e com o bordo irregular."""
    cl = chao.ler(AQUI / "dados" / "chao.json")
    U, P = shapely.union_all, shapely.Polygon
    rocha = cl["rocha"].buffer(0)
    tirar = {}      # destino -> zonas de onde a rocha sai
    revf = P([p[:2] for p in T.REVELIM_FORA] + T.REVELIM_DENTRO[1:-1]).buffer(0)
    talude_rev = P([p[:2] for p in T.REVELIM_FORA[:2]] + [(84.6, 113.0), (81.6, 106.4), (74.0, 101.6), (65.0, 96.7), (48.2, 86.6)]).buffer(0)
    glac = U([shapely.LineString(g).buffer(2.6) for g in T.GLACIS])
    porto = P([(97.0, 60.0), (97.0, 125.0), (190.0, 125.0), (190.0, -60.0), (124.0, -40.0), (118.0, -15.0), (112.0, 0.0), (117.0, 12.0), (126.0, 37.5), (133.0, 35.5), (148.0, 59.5)]).buffer(0)
    fosso_p = P([(20, 48), (20, 80), (44, 86), (66, 95), (69.5, 78), (65.5, 60), (61.0, 47)]).buffer(0)
    nas = P([(28, 78), (28, 125), (125, 125), (125, 77), (104, 77), (86, 77), (70, 77), (64, 86), (48, 82)]).buffer(0)
    quarteis = P([(-101, -14.5), (-96, 16), (-60, 10), (-36, 24), (-36, 0), (-100, -14.5)]).buffer(0)
    fortim_ = shapely.Point(*FORTIM["c"]).buffer(24).intersection(P([(-40, -40), (-26, -62), (-21, -76), (-6, -80), (2, -73), (8, -58), (12, -40)])).intersection(P([(-24.9, -64.4), (-21.2, -77.2), (-5.6, -81.0), (2.9, -73.9), (8.9, -58.6), (13.5, -40), (-35, -40), (-34.8, -56.6)]))
    tirar["erva"] = U([talude_rev, glac.difference(nas), fosso_p.difference(nas)])
    tirar["calcada"] = nas.intersection(P([(40, 78), (48, 86), (74, 101), (86, 78), (86, 70), (60, 74)]))
    tirar["lajeado"] = U([quarteis, fortim_])
    tirar["saibro"] = U([nas, porto])
    feito = shapely.Polygon()
    for k, z in tirar.items():
        g = rocha.intersection(z.difference(feito)).buffer(0)
        cl[k] = cl[k].union(g).buffer(0) if k in cl else g
        feito = feito.union(z)
    rocha = rocha.difference(feito)
    # à volta do Fortim e no revelim, as nesgas de erva que a classificação deixou na calçada
    nesgas = cl["erva"].intersection(fortim_.buffer(0.5)).buffer(0)
    cl["erva"], cl["lajeado"] = cl["erva"].difference(nesgas), cl["lajeado"].union(nesgas).buffer(0)
    # o porto: terreiro claro, estacionamento escuro, rocha ao pé dos panos e no enrocamento
    # a praça e o baluarte nascente são pavimento até ao parapeito (ortofoto de 2025; V09 mostra calçada, não rocha)
    beira = [p[:2] for w in T.MURALHAS if w["nome"] in ("Mar_SE2", "Baia") for p in w["pts"]]
    praca = P(beira + [(104, -7.0), (123.4, -12.6), (124, 8), (118, 11.6), (127, 36.5), (100, 58), (60, 45), (30, 35), (0, 0), (0, -39)]).buffer(0)
    for k in ("rocha", "asfalto"):
        g = (rocha if k == "rocha" else cl[k]).intersection(praca)
        cl["lajeado"] = cl["lajeado"].union(g).buffer(0)
        cl[k] = cl[k].difference(praca)
    rocha = rocha.difference(praca)
    feito = feito.union(praca)
    dentro_porto = P([p[:2] for w in T.MURALHAS if w["nome"] == "Porto" for p in w["pts"]] + [(90, 20)]).buffer(0)
    fora_porto = porto.difference(revf).difference(dentro_porto).intersection(P([(118, -40), (190, -60), (190, 60), (152, 60), (133, 35), (117, 12)]))
    terreiro, enroc = P(T.TERREIRO).buffer(0), P(T.ENROCAMENTO).buffer(0)
    for k in cl:
        if k != "agua":
            cl[k] = cl[k].difference(fora_porto)
    agua = cl["agua"]
    cl["saibro"] = cl["saibro"].union(terreiro.intersection(fora_porto)).buffer(0)
    cl["asfalto"] = cl["asfalto"].union(fora_porto.difference(terreiro).difference(enroc).difference(agua)).buffer(0)
    rocha = rocha.difference(fora_porto).union(enroc.intersection(fora_porto).difference(agua)).buffer(0)
    for k in ("saibro", "asfalto"):
        cl[k] = cl[k].difference(enroc)
    # revelim: plataforma toda em erva; por fora, 1,8 m de saibro ao pé dos panos; a poente da ponte só erva e rocha
    faixa = shapely.LineString([p[:2] for p in T.REVELIM_FORA]).buffer(1.8).difference(REVELIM)
    plat = PLATAFORMA.buffer(0.25)
    fosso_o = P([(50, 47), (71, 41), (68, 62), (69.3, 73), (52, 73)])
    for k in cl:
        if k != "agua":
            cl[k] = cl[k].difference(U([faixa, plat, fosso_o]) if k != "rocha" else faixa)
    cl["saibro"] = cl["saibro"].union(faixa).buffer(0)
    cl["erva"] = cl["erva"].union(plat).union(fosso_o.difference(cl["agua"]).difference(rocha)).buffer(0)
    rocha = rocha.difference(U([faixa, plat]))
    # do parapeito SE para fora não há pavimento: é a crista de erva seca (V12, c62)
    crista = P([(8.9, -58.6), (14.6, -44.8), (12.4, -40.9), (13.1, -39.0), (61.8, 17.2), (67, 12), (56, -4), (32, -30), (10, -63)])
    for k in cl:
        if k != "agua":
            cl[k] = cl[k].difference(crista)
    cl["erva"] = cl["erva"].union(crista.difference(cl["agua"])).buffer(0)
    rocha = rocha.difference(crista)
    # nesgas de erva que a classificação deixou na esquina do pátio com o porto e na rocha ao pé da água
    for k, z in (("lajeado", shapely.box(98, -5.4, 107, 0.5)), ("rocha", P([(90, -8), (99.5, -8), (101.5, -15.5), (90, -17)]))):
        g = cl["erva"].intersection(z)
        cl["erva"] = cl["erva"].difference(z)
        if k == "rocha":
            rocha = rocha.union(g).buffer(0)
        else:
            cl[k] = cl[k].union(g).buffer(0)
    # contorno irregular, sem ilhas de menos de 1,5 m2
    natural_ = U([p for p in shapely.get_parts(_tremer(rocha)) if p.area > 1.5])
    fixo = U([cl[k] for k in cl if k not in ("rocha", "erva", "relva", "mato", "terra")])
    natural_ = natural_.difference(fixo)
    largou = cl["rocha"].difference(natural_).difference(U([fixo, feito, fora_porto]))
    for k in ("erva", "relva", "mato", "terra"):
        if k in cl:
            cl[k] = cl[k].difference(natural_)
    cl["erva"] = cl["erva"].union(largou).buffer(0)
    cl["rocha"] = natural_.buffer(0)
    return cl


def cota_t(x, y):
    """Cota do terreno da maqueta."""
    return amostra(ZT[0], x, y)


PALETA_CHAO = {  # cor média de cada classe (condicoes.json M07, M08, M10 e as fotografias)
    "asfalto": {"cor": (0.47, 0.46, 0.45)},
    "calcada": {"cor": (0.74, 0.71, 0.66)},
    "lajeado": {"cor": (0.81, 0.77, 0.72)},
    "saibro": {"cor": (0.76, 0.72, 0.66)},
    "terra": {"cor": (0.68, 0.60, 0.47)},
    "relva": {"cor": (0.42, 0.47, 0.27)},
    "erva": {"cor": (0.55, 0.49, 0.35)},
    "mato": {"cor": (0.35, 0.37, 0.23)},
    "rocha": {"cor": (0.68, 0.63, 0.55)},
    "agua": {"cor": (0.30, 0.36, 0.36)},
}


def _maioria(Fc, sim, voltas=4):
    """Alisa a fronteira entre a rocha a pique e o chão: um triângulo com dois ou três vizinhos da outra classe muda para
    ela (sem isto a crista da arriba fica em dentes de serra)."""
    ar = np.sort(np.vstack([Fc[:, [0, 1]], Fc[:, [1, 2]], Fc[:, [2, 0]]]), axis=1)
    dono = np.tile(np.arange(len(Fc)), 3)
    o = np.lexsort((ar[:, 1], ar[:, 0]))
    ar, dono = ar[o], dono[o]
    par = np.nonzero((ar[1:] == ar[:-1]).all(axis=1))[0]
    a, b = dono[par], dono[par + 1]
    viz = np.bincount(np.r_[a, b], minlength=len(Fc))
    for _ in range(voltas):
        n = np.bincount(np.r_[a, b], weights=np.r_[sim[b], sim[a]].astype(float), minlength=len(Fc))
        sim = np.where(n >= 2, True, np.where(viz - n >= 2, False, sim))
    return sim


def costa_ingreme(Z):
    """(máscara das encostas de rocha da costa, distância aos muros, pontes, edifícios e bocas do túnel)."""
    gy_, gx_ = np.gradient(ndi.gaussian_filter(Z, 1.2), LPASSO)
    fora = shapely.contains_xy(shapely.union_all([GULLY.buffer(1), edificios_shp().buffer(1), shapely.LineString([PONTE["a"], PONTE["b"]]).buffer(5)]
                                                 + [shapely.Point(b[0]).buffer(7.0) for b in TUNEL["bocas"]]), XG, YG)
    dentro = np.zeros(Z.shape, bool)         # a rocha entra 0,4 m na alvenaria; do lado de dentro das muralhas não há arriba
    for pts, f, esp, *_ in linhas_de_terra():
        d, _, _ = lado_da_linha(XG, YG, pts)
        d_f = d * f
        for e, o in ((0, 1), (-1, -2)):      # nas pontas a faixa acaba com a linha
            t = unit(pts[e] - pts[o])
            d_f = np.where((XG - pts[e][0]) * t[0] + (YG - pts[e][1]) * t[1] > 0.1, 99.0, d_f) if np.hypot(*(pts[0] - pts[-1])) > 1 else d_f
        dentro |= (d_f < -min(0.4, esp * 0.45)) & (d_f > -esp - 1.5)
    longe = ndi.distance_transform_edt(~(fora | dentro)) * LPASSO
    ing = (np.hypot(gx_, gy_) > 0.9) & (D_MAR < 16.0) & (longe > 0) & shapely.contains_xy(CONTORNO.buffer(-0.3), XG, YG)
    return ndi.binary_opening(ing, iterations=1), longe


def recinto():
    """Células do lado de dentro das muralhas (e a meia espessura delas): aí o chão é sempre o das classes, corrido até ao muro."""
    p = [w["pts"] for w in T.MURALHAS]
    linhas = shapely.union_all([shapely.LineString([q[:2] for q in l]) for l in p] + [shapely.LineString(q) for q in
                                ([(-67.5, -19.1), (-63.1, -20.55)], [(102.8, -2.9), (102.6, -6.35)])])      # o arco com mata-cães e a esquina para o porto
    muro = ndi.binary_closing(shapely.contains_xy(linhas.buffer(0.45), XG, YG), iterations=1)
    lab, _ = ndi.label(~muro)
    k = lab == lab[np.searchsorted(LYS, -10.0), np.searchsorted(LXS, 20.0)]
    if k[0, 0] or k[-1, -1]:
        raise SystemExit("as muralhas não fecham: o recinto derrama para fora")
    k = ndi.binary_dilation(k, iterations=1)
    c, n = np.array([-65.0, -19.9]), unit(np.array([-1.3, -3.8]))        # debaixo do arco com mata-cães é a fenda
    s, d = (XG - c[0]) * n[1] - (YG - c[1]) * n[0], (XG - c[0]) * n[0] + (YG - c[1]) * n[1]
    return k & ~canais_tunel(XG, YG) & ~((np.abs(s) < 2.2) & (d > -2.2))


def recorte_arriba(ingreme, longe, dentro):
    """Polígono que a rocha da arriba ocupa: as encostas e 2 m à volta, sem deixar nesgas de chão até aos muros."""
    k = ndi.binary_dilation(ingreme, iterations=4)
    k = ndi.binary_closing(k | (longe <= 0), iterations=3) & ndi.binary_dilation(ingreme, iterations=6) & ~dentro
    from skimage.measure import find_contours
    g = ndi.gaussian_filter(np.pad(k.astype(float), 1), 0.9)
    pol = [shapely.Polygon(np.column_stack([LXS[0] + (c[:, 1] - 1) * LPASSO, LYS[0] + (c[:, 0] - 1) * LPASSO])).buffer(0) for c in find_contours(g, 0.5) if len(c) > 12]
    pol.sort(key=lambda p: -p.area)
    fora = shapely.Polygon()
    for p in pol:        # contornos dentro de contornos são ilhas de chão; as pequenas, fora do recinto, são rocha
        q = p.representative_point()
        if fora.contains(q) and p.area < 25 and not dentro[np.searchsorted(LYS, q.y), np.searchsorted(LXS, q.x)]:
            continue
        fora = fora.symmetric_difference(p)
    return fora.simplify(0.12)


def construir_chao(buracos=()):
    """Chão por classes (dados/chao.json) numa só malha adaptativa; as faces a pique passam a arriba. E a base."""
    Z = ZT[0]
    classes = classes_do_chao()
    # a crista nascente é erva seca até à beira da arriba (V12)
    from .natural import ZONA_SE
    classes["erva"] = classes["erva"].union(classes["rocha"].intersection(ZONA_SE)).buffer(0)
    classes["rocha"] = classes["rocha"].difference(ZONA_SE)
    # lajes calcárias com relevo próprio (V10): longe dos muros, para nada ficar no ar
    muros = shapely.union_all([shapely.LineString([p[:2] for p in w["pts"]]).buffer(3.0) for w in (*T.MURALHAS, *T.MUROS_DENTRO)] + [edificios_shp().buffer(2.0), GULLY])
    lajes = classes["rocha"].difference(muros).intersection(CONTORNO.buffer(-1.0))
    Z, densos = solo.relevo_rocha(LXS, LYS, Z, lajes, exagero=1.5, rugosidade=0.22, orla=0.7, semente=5)
    ZT[:] = [Z]
    densos = densos[amostra(D_MAR, densos[:, 0], densos[:, 1]) > 6.0]
    JUNTO.append(densos[np.random.default_rng(6).random(len(densos)) < 0.20])       # 20 % dos nós chegam para o relevo das lajes
    # o chão acaba numa linha corrida, 2 m para lá da beira da arriba, e daí para fora a rocha é a do volume
    ingreme, longe = costa_ingreme(Z)
    dentro = recinto() & ~shapely.contains_xy(shapely.LineString([PONTE["a"], PONTE["b"]]).buffer(5.0), XG, YG)
    corte = recorte_arriba(ingreme, longe, dentro)
    classes = {k: (g if k == "agua" else g.difference(corte)) for k, g in classes.items()}
    dominio = CONTORNO.difference(shapely.union_all(list(buracos))) if buracos else CONTORNO
    pecas = chao.malhas_adaptativas(classes, LXS, LYS, Z, dominio, pontos_extra=np.unique(np.vstack(JUNTO), axis=0))
    faces = shapely.union_all([shapely.LineString([p[:2] for p in w["pts"]]) for w in T.MURALHAS]).difference(shapely.Point(83.2, 15.3).buffer(6.0))      # na boca do túnel o corte é à vista
    rocha_v, rocha_f = [], []
    gy_, gx_ = np.gradient(ndi.gaussian_filter(Z, 2.0), LPASSO)
    NZ_S = 1.0 / np.sqrt(1.0 + gx_ ** 2 + gy_ ** 2)
    gyd, gxd = np.gradient(ndi.gaussian_filter(dentro.astype(float), 2.0), LPASSO)      # aponta para o lado de dentro das muralhas
    Zmin = ndi.minimum_filter(Z, 5)
    for nome in list(pecas):
        V, Fc = pecas[nome]
        if not len(Fc):
            continue
        if nome != "agua":      # os nós do chão que o muro segura ficam 0,3 m para dentro da face de fora, para a borda não furar a alvenaria
            V = V.copy()
            k = np.nonzero(shapely.dwithin(shapely.points(V[:, :2]), faces, 0.6) & (V[:, 2] > amostra(Zmin, V[:, 0], V[:, 1]) + 0.8))[0]
            p = shapely.get_coordinates(shapely.shortest_line(faces, shapely.points(V[k, :2])))[::2]
            n = np.column_stack([amostra(gxd, p[:, 0], p[:, 1]), amostra(gyd, p[:, 0], p[:, 1])])
            t = np.linalg.norm(n, axis=1)
            n /= np.maximum(t, 1e-9)[:, None]
            s = ((V[k, :2] - p) * n).sum(1)
            m = (t > 0.05) & (s < 0.3)
            V[k[m], :2] = p[m] + 0.3 * n[m]
            pecas[nome] = (V, Fc)
        if nome != "agua":      # o kit enche o recorte da arriba com a classe mais próxima: aí a rocha é a do volume, sem folhas de chão por cima
            c2 = V[Fc].mean(1)
            Fc = Fc[~(shapely.contains_xy(corte, c2[:, 0], c2[:, 1]) & (amostra(D_MAR, c2[:, 0], c2[:, 1]) < 18.0))]
            pecas[nome] = (V, Fc)
            if not len(Fc):
                continue
        a_, b_, c_ = V[Fc[:, 0]], V[Fc[:, 1]], V[Fc[:, 2]]
        nrm = np.cross(b_ - a_, c_ - a_)
        nz = nrm[:, 2] / np.maximum(np.linalg.norm(nrm, axis=1), 1e-12)
        cen = (a_ + b_ + c_) / 3
        ing = ((nz < 0.64) & (amostra(NZ_S, cen[:, 0], cen[:, 1]) < 0.72)) | shapely.contains_xy(GULLY, cen[:, 0], cen[:, 1])
        if nome == "agua":     # o fundo do mar fica como está; o que sobe acima da água é rocha
            ing = V[Fc][:, :, 2].max(axis=1) > NIVEL + 0.02
        ing = _maioria(Fc, ing) if nome != "agua" else ing
        ing &= (amostra(dentro.astype(float), cen[:, 0], cen[:, 1]) < 0.5) | shapely.contains_xy(GULLY, cen[:, 0], cen[:, 1])
        if nome != "agua":      # a face que cai a pique dentro da espessura do muro não é chão: via-se por fora, à frente da alvenaria
            cai = (nz < 0.5) & (amostra(dentro.astype(float), cen[:, 0], cen[:, 1]) > 0.02) & shapely.dwithin(shapely.points(cen[:, :2]), faces, 1.1)
            Fc, ing = Fc[~cai], ing[~cai]
            pecas[nome] = (V, Fc)
        if ing.any():
            rocha_v.append(V)
            rocha_f.append(Fc[ing])
            pecas[nome] = (V, Fc[~ing])
    V, Fa, sombra = arriba.escavar(Z, ingreme, longe, ~shapely.contains_xy(corte, XG, YG) & (Z > NIVEL + 0.3) & (longe > 0), [p for p in PENEDOS if p[2] > 2.5])
    ob = arriba.objeto("Terreno_arriba", V, Fa, "arriba", "terreno", "Terreno", sombra, alvo=arriba.TRIANGULOS, angulo=arriba.ANGULO, topo=ndi.maximum_filter(Z, 25))
    MEDIDAS["arriba_triangulos"] = len(ob.data.polygons)
    # saia de rocha por baixo da linha onde o chão acaba: tapa as frestas junto às fendas
    vs, fs = [], []
    for g in shapely.get_parts(corte.boundary):
        c = np.array(shapely.segmentize(g, 0.8).coords)[:, :2]
        c = c[shapely.contains_xy(CONTORNO.buffer(-0.3), c[:, 0], c[:, 1])] if not CONTORNO.contains(g) else c
        z = amostra(Z, c[:, 0], c[:, 1])
        for a, b, za, zb in zip(c[:-1], c[1:], z[:-1], z[1:]):
            if min(za, zb) > NIVEL + 0.5 and np.hypot(*(b - a)) < 1.0:
                k = len(vs)
                vs += [(*a, za - 0.02), (*b, zb - 0.02), (*b, zb - 1.6), (*a, za - 1.6)]
                fs += [(k, k + 1, k + 2), (k, k + 2, k + 3)]
    arriba.objeto("Terreno_saia", np.array(vs), np.array(fs), "arriba", "terreno", "Terreno")
    if rocha_f:      # o resto dos cortes a pique (fosso da ponte, bocas do túnel, junto aos muros) fica como o relevo o dá
        desl = np.cumsum([0] + [len(v) for v in rocha_v[:-1]])
        V, Fc = np.vstack(rocha_v), np.vstack([f + d for f, d in zip(rocha_f, desl)])
        cen = V[Fc].mean(1)
        feito = ndi.binary_dilation(ingreme, iterations=6) & ~dentro
        Fc = Fc[amostra(feito.astype(float), cen[:, 0], cen[:, 1]) < 0.5]
        us, inv = np.unique(Fc, return_inverse=True)
        ob = arriba.objeto("Terreno_cortes", V[us], inv.reshape(-1, 3), "arriba", "terreno", "Terreno")
    pecas = {k: v for k, v in pecas.items() if len(v[1])}
    obs = chao_blender.objetos(pecas, pai=GRUPOS["Terreno"], paleta=PALETA_CHAO)
    for nome, o2 in obs.items():
        if nome in ("asfalto", "calcada", "lajeado", "saibro"):
            o2["elemento"] = "caminhos"
    from .natural import vestir_solo
    vestir_solo(obs, classes)
    MEDIDAS["chao"] = {k: {"area_m2": round(float(g.area), 1), "triangulos": int(len(pecas[k][1])) if k in pecas else 0}
                       for k, g in classes.items()}
    MEDIDAS["terreno"] = {"triangulos": sum(len(f) for _, f in pecas.values()), "area_ha": round(CONTORNO.area / 1e4, 1),
                          "base_centro": list(BASE_C), "base_raio": BASE_R}
    # base de maqueta de museu: saia redonda e fundo
    bxy = densificar(np.array(CONTORNO.exterior.coords)[:-1], 1.0, True)
    if area(bxy) < 0:
        bxy = bxy[::-1]
    bz = np.maximum(amostra(Z, bxy[:, 0], bxy[:, 1]), NIVEL) - 0.05
    m = Malha()
    kk, fundo = len(bxy), -16.0
    for i in range(kk):
        j = (i + 1) % kk
        m.face([(*bxy[i], fundo), (*bxy[j], fundo), (*bxy[j], bz[j]), (*bxy[i], bz[i])], "base")
    m.face([(*p, fundo) for p in bxy[::-1]], "base")
    m.objeto("Base", None, "Terreno", uv=4.0, recalc=False)


def remendar():
    """Fecha o que ainda deixa ver o fundo da base entre a rocha talhada, os blocos e o mar (verificar_chao.py mede-o): em cada
    buraco uma rocha à cota do que está à volta, com as bordas metidas por baixo. Corre depois de todas as peças."""
    import verificar_chao as vc
    X, Y, dentro = vc.grelha()
    total, novos = 0, []
    for volta in range(4):
        pecas = []
        for ob in bpy.data.objects:
            if ob.type != "MESH":
                continue
            me = ob.data
            me.calc_loop_triangles()
            V, Fc = np.empty(len(me.vertices) * 3), np.empty(len(me.loop_triangles) * 3, int)
            me.vertices.foreach_get("co", V), me.loop_triangles.foreach_get("vertices", Fc)
            pecas.append((vc.BASE if ob.name == "Base" else vc.MAR if ob.name == "Terreno_mar" else vc.CHAO, V.reshape(-1, 3), Fc.reshape(-1, 3)))
        R, H = vc.primeiro(pecas, X, Y, dentro, cotas=True)
        B = vc.buracos(R, X, Y)
        if not B.any():
            break
        Zc = cota_t(X, Y)
        bom = ~B & dentro & (H < np.maximum(Zc, NIVEL) + 1.2)            # o cimo dos muros não conta
        peso = sum(ndi.gaussian_filter(bom.astype(float), s) * w for s, w in ((1.2, 1.0), (3.0, 0.05), (9.0, 1e-3))) + 1e-9
        viz = sum(ndi.gaussian_filter(np.where(bom, H, 0.0), s) * w for s, w in ((1.2, 1.0), (3.0, 0.05), (9.0, 1e-3))) / peso
        k = ndi.binary_dilation(B, iterations=2 + volta)
        z = np.where(B, viz, np.minimum(viz, np.where(bom, H, 99.0)) - 0.06)
        z = np.maximum(z, NIVEL + 0.03)
        i, j = np.nonzero(k[:-1, :-1] & k[1:, :-1] & k[:-1, 1:] & k[1:, 1:])
        idx = np.arange(X.size).reshape(X.shape)
        a, b, c, d = idx[i, j], idx[i, j + 1], idx[i + 1, j + 1], idx[i + 1, j]
        Fc = np.vstack([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
        us, inv = np.unique(Fc, return_inverse=True)
        V = np.column_stack([X.ravel()[us], Y.ravel()[us], z.ravel()[us]])
        novos.append(arriba.objeto(f"Terreno_remendo{volta}", V, inv.reshape(-1, 3), "arriba", "terreno", "Terreno", topo=ndi.maximum_filter(ZT[0], 25)))
        total += int(B.sum())
        print(f"remendo {volta}: {B.sum() * vc.PASSO ** 2:.1f} m2, {len(Fc)} triângulos")
    MEDIDAS["remendo_m2"] = round(total * vc.PASSO ** 2, 1)
    return novos


ICO = {k: arvore_modelo(k) for k in (0, 1, 2)}


def malha_vcor(nome, elemento, grupo, V, Fc, cores, mat, liso=False):
    """Objeto com cor por vértice (rochedos, árvores)."""
    me = bpy.data.meshes.new(nome)
    me.from_pydata(V, [], Fc)
    me.update()
    if liso:
        me.shade_smooth()
    cl = np.array(cores) ** 2.2
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.hstack([cl, np.ones((len(cl), 1))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca
    me.materials.append(MATS[mat])
    ob = bpy.data.objects.new(nome, me)
    bpy.context.scene.collection.objects.link(ob)
    ob["elemento"] = elemento
    ob.parent = GRUPOS[grupo]
    return ob


def construir_mar():
    """Plano do mar à cota NIVEL sobre a área com água (e 3 m para dentro da terra, por baixo das rochas),
    com a cor pela fundura (turquesa no baixio, azul-petróleo no largo) e espuma branca junto à costa."""
    passo = 1.0
    xs = np.arange(LXS[0] + 1, LXS[-1] - 1, passo)
    ys = np.arange(LYS[0] + 1, LYS[-1] - 1, passo)
    X, Y = np.meshgrid(xs, ys)
    agua_d = ndi.binary_dilation(AGUA, iterations=10)
    # o plano acaba no círculo da base: os vértices de fora do raio são puxados para a borda
    raio = np.hypot(X - BASE_C[0], Y - BASE_C[1])
    usa = (amostra(agua_d.astype(float), X, Y) > 0.01) & (raio < BASE_R + 1.45)
    f_ = np.minimum(1.0, (BASE_R - 0.02) / np.maximum(raio, 1e-6))
    X, Y = BASE_C[0] + (X - BASE_C[0]) * f_, BASE_C[1] + (Y - BASE_C[1]) * f_
    prof = NIVEL - amostra(ZT[0], X, Y)
    dcosta = amostra(D_AGUA, X, Y)
    idx = -np.ones(X.shape, int)
    idx[usa] = np.arange(usa.sum())
    V = np.stack([X[usa], Y[usa], np.full(usa.sum(), NIVEL)], 1)
    I, J = np.nonzero(usa[:-1, :-1] & usa[1:, :-1] & usa[:-1, 1:] & usa[1:, 1:])
    Fq = np.stack([idx[I, J], idx[I, J + 1], idx[I + 1, J + 1], idx[I + 1, J]], 1)
    from .natural import cor_mar
    p = np.clip(prof[usa], 0, 12)
    cor = cor_mar(X[usa], Y[usa])
    ruido_ = fbm(X[usa] / 3, Y[usa] / 3, 1.0, 12)
    esp = np.clip((1.3 - dcosta[usa]) / 1.3, 0, 1) * np.clip(ruido_ * 2.4 - 0.95, 0, 1)
    esp = np.clip(esp, 0, 0.85)[:, None]
    cor = cor * (1 - esp) + np.array([0.88, 0.93, 0.92]) * esp
    me = bpy.data.meshes.new("mar")
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(Fq.size)
    me.loops.foreach_set("vertex_index", Fq.astype(np.int32).ravel())
    me.polygons.add(len(Fq))
    me.polygons.foreach_set("loop_start", (np.arange(len(Fq)) * 4).astype(np.int32))
    me.update(calc_edges=True)
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.hstack([cor ** 2.2, np.ones((len(cor), 1))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca
    me.materials.append(MATS["mar"])
    ob = bpy.data.objects.new("Terreno_mar", me)
    bpy.context.scene.collection.objects.link(ob)
    ob["elemento"] = "mar"
    ob.parent = GRUPOS["Terreno"]
    # simplifica (as zonas fundas e lisas ficam com poucos triângulos)
    bpy.context.view_layer.objects.active = ob
    mod = ob.modifiers.new("dec", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = min(1.0, 32000 / (2 * len(Fq)))
    mod.use_collapse_triangulate = True
    dg = bpy.context.evaluated_depsgraph_get()
    me2 = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    ob.modifiers.clear()
    ob.data = me2
    me2.materials.clear()
    me2.materials.append(MATS["mar"])
    uv_mundo(ob, 14.0)
    MEDIDAS["mar"] = {"nivel": NIVEL, "triangulos": len(me2.polygons)}


# penedos grandes que a ortofoto de 2025 e as fotografias mostram: (x, y, raio, altura à tona)
PENEDOS = [(-29.5, -79.5, 4.6, 6.5), (-33.5, -84.0, 3.0, 3.6), (-25.5, -84.5, 2.6, 2.8), (-22.0, -95.0, 4.2, 2.6), (-68.0, -48.0, 2.6, 1.8), (-64.6, -30.5, 2.2, 1.6),
           (149.5, -63.0, 5.0, 2.8), (146.0, -68.0, 3.4, 2.0), (153.0, -61.0, 3.0, 1.9), (-31.0, -88.5, 2.0, 1.4), (-15.0, -88.5, 2.2, 1.5)]


def _solto(x, y, z, r, achata, semente):
    g = np.random.default_rng(semente)
    return arriba.rolado(x, y, z, (r * g.uniform(1.9, 2.8), r * g.uniform(1.4, 2.0), 2 * r * achata), g.uniform(0, 3.14), semente)


def rochedos():
    """Blocos caídos na linha de água e penedos no baixio, da mesma pedra da arriba."""
    pecas = []
    costa = AGUA & ~ndi.binary_erosion(AGUA)
    muros = shapely.union_all([shapely.LineString([p[:2] for p in w["pts"]]) for w in T.MURALHAS])
    cr, cc_ = np.nonzero(costa)

    def bocas(x, y, d):
        return any(np.hypot(x - b[0], y - b[1]) < d for b, *_ in TUNEL["bocas"])
    for i in rng.choice(len(cr), size=min(len(cr), 620), replace=False):
        x, y = LXS[cc_[i]], LYS[cr[i]]
        pt = shapely.Point(x, y)
        if not CONTORNO.contains(pt.buffer(4)) or muros.distance(pt) < 3.0 or bocas(x, y, 8.0):
            continue
        fosso = abs(x - 85) < 14 and abs(y - 58) < 18
        r_ = rng.uniform(0.5, 1.2) if fosso else 0.6 + 2.0 * rng.random() ** 2.2
        pecas.append(_solto(x + rng.normal(0, 1.0), y + rng.normal(0, 1.0), NIVEL + 0.05 * r_, r_, rng.uniform(0.5, 0.85), int(rng.integers(1e6))))
    ar, ac = np.nonzero(AGUA & (D_AGUA > 2.0) & (D_AGUA < 7))
    for i in rng.choice(len(ar), size=min(len(ar), 70), replace=False):
        x, y = LXS[ac[i]], LYS[ar[i]]
        if CONTORNO.contains(shapely.Point(x, y).buffer(4)) and not bocas(x, y, 9.0):
            r_ = rng.uniform(0.6, 1.8)
            pecas.append(_solto(x, y, NIVEL - 0.3 * r_, r_, rng.uniform(0.45, 0.75), int(rng.integers(1e6))))
    for k, (x, y, r_, h) in enumerate(PENEDOS):
        if r_ <= 2.5 and CONTORNO.contains(shapely.Point(x, y).buffer(r_ + 1)):
            pecas.append(_solto(x, y, NIVEL + h * 0.15, r_, h * 0.85 / r_, 900 + k))
    V, Fa = arriba.juntar(pecas)
    arriba.objeto("Rochedos", V, Fa, "rochedo", "mar", "Rochedos", angulo=14, tom=_tons(pecas), baixo=2.0)
    MEDIDAS["rochedos"] = len(pecas)
    afloramentos()


def _fila(pecas, g, a, b, esp, zt, l, alt, prof, fora=None):
    """Fiada de blocos de calcário ao longo de a-b, com topos desiguais à volta de zt (função da distância)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    L, t = np.linalg.norm(b - a), unit(b - a)
    n = np.array([-t[1], t[0]])
    s = 0.3
    while s < L:
        c = g.uniform(*l)
        q = a + t * min(s + c / 2, L) + n * g.uniform(-esp, esp)
        z0 = float(cota_t(*q))
        topo = zt(s / L) + g.uniform(-0.35, 0.3)
        h = max(topo - z0 + 0.7, alt)
        if fora is None or not fora.contains(shapely.Point(*q)):
            pecas.append(arriba.bloco_partido(q[0], q[1], topo - h / 2, (c * 1.12, prof * g.uniform(0.8, 1.2), h), math.atan2(t[1], t[0]) + g.normal(0, 0.12), int(g.integers(1e6))))
        s += c * g.uniform(0.82, 1.0)


def _tons(pecas):
    """Um tom por bloco."""
    g = np.random.default_rng(97)
    return np.vstack([np.tile(np.array([1.02, 1.0, 0.96]) * np.clip(g.normal(1.0, 0.13), 0.7, 1.3), (len(V), 1)) for V, _ in pecas])


def afloramentos():
    """Rocha com volume onde a ortofoto a mostra ao pé dos muros: bancadas ao longo da cortina do porto (c16, c24), o
    enrocamento atrás do muro de betão e o lajedo a poente da ponte (V06). Os blocos encostam aos panos sem lhes subir."""
    g = np.random.default_rng(91)
    P = {w["nome"]: np.array(w["pts"], float)[:, :2] for w in T.MURALHAS}["Porto"]
    pecas = []

    def fora_de(i, s, d):
        t = unit(P[i + 1] - P[i])
        return P[i] + t * s + np.array([-t[1], t[0]]) * d
    # baluarte norte do porto: só a ponta de baixo; ângulo e cortina; ressalto do baluarte sul
    for d, zt, prof, l in ((2.3, lambda u: 6.6 + 0.5 * u, 1.9, (1.6, 3.4)), (3.8, lambda u: 5.5 + 0.3 * u, 1.8, (1.4, 3.2)), (5.2, lambda u: 4.8, 1.5, (1.0, 2.4))):
        _fila(pecas, g, fora_de(1, 15.0 + 3 * d, d), fora_de(1, 27.6, d), 0.25, zt, l, 1.0, prof)
        _fila(pecas, g, fora_de(1, 31.0, d), fora_de(2, 5.8 - d * 0.55, d), 0.2, zt, l, 1.0, prof)
        _fila(pecas, g, fora_de(3, 1.0 + d, d), fora_de(3, 25.0 - d * 1.6, d), 0.25, lambda u, z=zt: z(1 - u) - 0.9 * u, l, 1.0, prof)
    # os cunhais ficam à vista até ao chão
    pecas = [q for q in pecas if min(np.hypot(*(q[0][:, :2] - c).T).min() for c in P) > 1.0]
    m = len(pecas)
    # enrocamento
    enr = shapely.Polygon(T.ENROCAMENTO).buffer(0).buffer(-0.9)
    muros = shapely.LineString(P).buffer(2.6)
    x0, y0, x1, y1 = enr.bounds
    postos = []
    for _ in range(4000):
        q = np.array([g.uniform(x0, x1), g.uniform(y0, y1)])
        r = g.uniform(0.75, 1.5)
        pt = shapely.Point(*q)
        if len(postos) >= 300 or not enr.contains(pt) or muros.contains(pt) or not CONTORNO.buffer(-r - 1.2).contains(pt) or any(np.hypot(*(q - p)) < 0.72 * (r + s) for p, s in postos):
            continue
        z = float(cota_t(*q))
        if z < NIVEL - 0.6:
            continue
        postos.append((q, r))
        pecas.append(arriba.bloco_partido(q[0], q[1], z + 0.28 * r, (r * 2.1, r * g.uniform(1.3, 1.9), r * g.uniform(1.1, 1.6)), g.uniform(0, 3.14), int(g.integers(1e6)), inclina=0.32))
    e = len(pecas)
    # lajedo da ponte: bancadas baixas que mergulham para nascente
    laj = shapely.Polygon(T.LAJEDO_PONTE)
    x0, y0, x1, y1 = laj.bounds
    postos = []
    for _ in range(2500):
        q = np.array([g.uniform(x0, x1), g.uniform(y0, y1)])
        l = g.uniform(0.7, 2.0)
        if not laj.contains(shapely.Point(*q)) or any(np.hypot(*(q - p)) < 0.47 * (l + s) for p, s in postos):
            continue
        postos.append((q, l))
        z = float(cota_t(*q))
        h = g.uniform(0.7, 1.3)
        pecas.append(arriba.bloco_partido(q[0], q[1], z + g.uniform(0.05, 0.30) - h / 2, (l * 1.2, l * g.uniform(0.65, 1.0), h), 0.35 + g.normal(0, 0.45), int(g.integers(1e6)), inclina=0.17, cantos=0.75))
    V, Fa = arriba.juntar(pecas)
    arriba.objeto("Afloramentos", V, Fa, "rochedo", "terreno", "Terreno", angulo=12, tom=_tons(pecas), baixo=9.0)
    MEDIDAS["afloramentos"] = {"porto": m, "enrocamento": e - m, "ponte": len(pecas) - e}


# canteiros de erva seca com lancil baixo entre a ala, o parapeito SO e o Fortim (ortofoto de 2025, c02 e c43)
RELVADOS = [shapely.Polygon(p) for p in (
    [(-63.0, -14.5), (-49.0, -8.8), (-44.5, -8.8), (-38.3, -14.0), (-44.0, -35.6), (-60.0, -33.6), (-60.5, -22.0)],
    [(-37.6, -17.5), (-35.0, -20.6), (-30.0, -18.6), (-14.0, -29.0), (-12.2, -33.0), (-12.2, -43.0), (-15.8, -47.3), (-23.0, -51.6), (-42.6, -35.4)],
    [(-74.0, -3.6), (-62.0, -2.6), (-51.5, -4.2), (-49.6, -7.0), (-62.0, -11.6), (-74.0, -8.0)])]


def relvados():
    """Canteiros: malha 6 cm acima do terreno e lancil de pedra à volta."""
    m = Malha()
    area_ = 0.0
    for poly in RELVADOS:
        poly = poly.buffer(0)
        if poly.geom_type != "Polygon":
            continue
        area_ += poly.area
        borda = densificar(np.array(poly.exterior.coords)[:-1], 1.0, True)
        x0, y0, x1, y1 = poly.bounds
        gx, gy = np.meshgrid(np.arange(x0, x1, 1.0), np.arange(y0, y1, 1.0))
        gx, gy = gx.ravel(), gy.ravel()
        k = shapely.contains_xy(poly.buffer(-0.4), gx, gy)
        pts = np.vstack([borda, np.column_stack([gx[k], gy[k]])])
        zz = cota_t(pts[:, 0], pts[:, 1]) + 0.06
        tri = Delaunay(pts).simplices
        cen = pts[tri].mean(1)
        tri = tri[shapely.contains_xy(poly, cen[:, 0], cen[:, 1])]
        for t in tri:
            a, b, c_ = pts[t]
            if (b - a)[0] * (c_ - a)[1] - (b - a)[1] * (c_ - a)[0] < 0:
                t = t[::-1]
            m.face([(*pts[i], zz[i]) for i in t], "erva_relvado")
        anel = np.vstack([borda, borda[:1]])
        for a, b in zip(anel[:-1], anel[1:]):
            c, t = (a + b) / 2, unit(b - a)
            z = float(cota_t(*c))
            m.caixa(c, t, float(np.hypot(*(b - a))) + 0.02, 0.16, z - 0.2, z + 0.13, "lancil")
    m.objeto("Relvados", "vegetacao", "Terreno", uv=4.0)
    MEDIDAS["relvados"] = round(area_)
