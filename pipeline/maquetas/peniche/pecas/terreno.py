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

from kit import chao, chao_blender
from kit.cena import arvore_modelo
from kit.geometria import area, densificar
from kit.texturas import fbm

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
          (shapely.Polygon(T.MUSEU), 9.5),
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
    Z = np.where((np.abs(rs) < 1.25) & (rd > -2.0) & (rd < 9.0), np.minimum(Z, NIVEL - 0.8), Z)
    ZT[:] = [Z]
    return Z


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
    "arriba": {"cor": (0.61, 0.557, 0.478), "metros": 8.0},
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


def _blocos(P, celula, semente):
    """Para cada ponto, o valor ao acaso (0 a 1) do bloco a que pertence e a distância à junta mais próxima: blocos de
    Voronoi com as sementes numa grelha tremida, mais largos do que altos, como as bancadas do calcário."""
    Q = P / np.array(celula)
    base = np.floor(Q).astype(int)
    d1, d2, val = np.full(len(P), 9.0), np.full(len(P), 9.0), np.zeros(len(P))
    for i in range(-1, 2):
        for j in range(-1, 2):
            for k in range(-1, 2):
                c = base + (i, j, k)
                h = [np.modf(np.abs(np.sin(c @ np.array(v) + semente) * 43758.5453))[0] for v in
                     ((12.9898, 78.233, 37.719), (39.346, 11.135, 83.155), (73.156, 52.235, 9.151), (26.651, 91.17, 45.33))]
                d = np.linalg.norm(Q - c - np.stack(h[:3], 1) * 0.8 - 0.1, axis=1)
                perto = d < d1
                d2 = np.where(perto, d1, np.minimum(d2, d))
                val, d1 = np.where(perto, h[3], val), np.where(perto, d, d1)
    return val, d2 - d1


def talhar_arriba(V, Fc, lado=1.25):
    """A arriba em blocos (c07, c11, c62): as faces a pique da grelha são partidas até arestas de `lado` metros e cada
    vértice anda na horizontal conforme o bloco a que pertence — bancadas salientes, juntas metidas para dentro e
    lapas baixas junto à água. Os vértices da borda e os que estão junto a muros e bocas do túnel ficam onde estavam."""
    _, prim, inv = np.unique(np.round(V, 3), axis=0, return_index=True, return_inverse=True)
    V, Fc = V[prim], inv.ravel()[Fc]
    Fc = Fc[(Fc[:, 0] != Fc[:, 1]) & (Fc[:, 1] != Fc[:, 2]) & (Fc[:, 2] != Fc[:, 0])]

    def arestas(F):
        e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        return np.unique(e, axis=0, return_inverse=True, return_counts=True)
    e, _, n = arestas(Fc)
    preso = np.zeros(len(V), bool)
    preso[e[n == 1].ravel()] = True
    # só se talha a costa: os degraus junto a muros, pontes, edifícios e bocas do túnel são cortes do terreno, não rocha à vista
    fora = shapely.union_all([GULLY.buffer(3), edificios_shp().buffer(2), shapely.LineString([PONTE["a"], PONTE["b"]]).buffer(6)]
                             + [shapely.LineString(l[0]).buffer(1.6) for l in linhas_de_terra()]
                             + [shapely.Point(b[0]).buffer(9.0) for b in TUNEL["bocas"]])

    def livre(P):
        return ~shapely.contains_xy(fora, P[:, 0], P[:, 1]) & (amostra(D_MAR, P[:, 0], P[:, 1]) < 16.0)
    for _ in range(6):                      # bisseção das arestas compridas, sempre igual dos dois lados
        e, qual, n = arestas(Fc)
        qual = qual.reshape(3, -1).T
        comp = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
        maior = comp[qual].argmax(axis=1)
        partir = np.zeros(len(e), bool)
        partir[qual[np.arange(len(Fc)), maior]] = True
        meio_ = (V[e[:, 0]] + V[e[:, 1]]) / 2
        partir &= (comp > lado) & (meio_[:, 2] > NIVEL - 1.2) & livre(meio_)
        if not partir.any():
            break
        novo = -np.ones(len(e), int)
        novo[partir] = len(V) + np.arange(partir.sum())
        V = np.vstack([V, meio_[partir]])
        preso = np.r_[preso, (n == 1)[partir]]
        saida = []
        for f, q in zip(Fc, novo[qual]):    # q: ponto novo nas arestas ab, bc, ca
            a, b, c = f
            k = (q >= 0).sum()
            if k == 0:
                saida.append((a, b, c))
            elif k == 3:
                saida += [(a, q[0], q[2]), (q[0], b, q[1]), (q[2], q[1], c), (q[0], q[1], q[2])]
            else:
                while q[0] < 0 or (k == 2 and q[1] < 0):    # roda até a primeira aresta (e a segunda) terem ponto novo
                    a, b, c, q = b, c, a, np.roll(q, -1)
                saida += [(a, q[0], c), (q[0], b, c)] if k == 1 else [(q[0], b, q[1]), (a, q[0], q[1]), (a, q[1], c)]
        Fc = np.array(saida)
    nf = np.cross(V[Fc[:, 1]] - V[Fc[:, 0]], V[Fc[:, 2]] - V[Fc[:, 0]])
    N = np.zeros(V.shape)
    for i in range(3):
        np.add.at(N, Fc[:, i], nf)
    e, _, _ = arestas(Fc)
    for _ in range(6):                      # normais alisadas: o bloco sai inteiro para o mesmo lado
        M = N.copy()
        np.add.at(M, e[:, 0], N[e[:, 1]])
        np.add.at(M, e[:, 1], N[e[:, 0]])
        N = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
    pino = np.clip((0.85 - N[:, 2]) / 0.35, 0, 1)
    h = N[:, :2] / np.maximum(np.linalg.norm(N[:, :2], axis=1, keepdims=True), 1e-9)
    P = V + np.column_stack([0.25 * V[:, 2], 0.15 * V[:, 2], 0.10 * V[:, 0]])      # bancadas um pouco inclinadas
    v1, j1 = _blocos(P, (4.6, 4.6, 2.3), 1.0)
    v2, j2 = _blocos(P, (1.9, 1.9, 1.0), 7.0)
    sai = 1.15 * (v1 - 0.35) + 0.34 * (v2 - 0.4) - 0.45 * np.clip(1 - j1 / 0.16, 0, 1) - 0.18 * np.clip(1 - j2 / 0.2, 0, 1)
    lapa = np.clip((fbm(V[:, 0] / 9, V[:, 1] / 9, 1.0, 31) - 0.52) / 0.12, 0, 1) * np.clip((NIVEL + 4.5 - V[:, 2]) / 1.5, 0, 1)
    sai -= 1.6 * lapa
    move = ~preso & livre(V) & (V[:, 2] > NIVEL - 1.2)
    V[:, :2] += h * (sai * pino * move)[:, None]
    return V, Fc


def construir_chao(buracos=()):
    """Chão por classes (dados/chao.json) numa só malha adaptativa; as faces a pique passam a arriba. E a base."""
    Z = ZT[0]
    classes = chao.ler(AQUI / "dados" / "chao.json")
    dominio = CONTORNO.difference(shapely.union_all(list(buracos))) if buracos else CONTORNO
    pecas = chao.malhas_adaptativas(classes, LXS, LYS, Z, dominio, pontos_extra=np.unique(np.vstack(JUNTO), axis=0))
    rocha_v, rocha_f = [], []
    gy_, gx_ = np.gradient(ndi.gaussian_filter(Z, 2.0), LPASSO)
    NZ_S = 1.0 / np.sqrt(1.0 + gx_ ** 2 + gy_ ** 2)
    for nome in list(pecas):
        V, Fc = pecas[nome]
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
        if ing.any():
            rocha_v.append(V)
            rocha_f.append(Fc[ing])
            pecas[nome] = (V, Fc[~ing])
    if rocha_f:
        desl = np.cumsum([0] + [len(v) for v in rocha_v[:-1]])
        pecas["arriba"] = talhar_arriba(np.vstack(rocha_v), np.vstack([f + d for f, d in zip(rocha_f, desl)]))
        MEDIDAS["arriba_triangulos"] = int(len(pecas["arriba"][1]))
    pecas = {k: v for k, v in pecas.items() if len(v[1])}
    obs = chao_blender.objetos(pecas, pai=GRUPOS["Terreno"], paleta=PALETA_CHAO)
    for nome, o2 in obs.items():
        if nome in ("asfalto", "calcada", "lajeado", "saibro"):
            o2["elemento"] = "caminhos"
        if nome == "arriba":
            o2.data.materials[0] = MATS["arriba"]
            uv_mundo(o2, 8.0)
            o2.data.set_sharp_from_angle(angle=math.radians(32))   # quinas vivas nos blocos, sem facetar as faces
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


ICO = {k: arvore_modelo(k) for k in (0, 1, 2)}
MV, MF, MC = [], [], []  # rochedos: vértices, faces e cores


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


def rochedo(x, y, z, r, achata, semente):
    """Penedo de calcário: icosaedro deformado, mais claro em cima e escuro e molhado abaixo da linha de água."""
    v0, f0 = ICO[2]
    g = np.random.default_rng(semente)
    b = len(MV)
    esc = np.array([r * g.uniform(0.8, 1.3), r * g.uniform(0.7, 1.1), r * achata])
    rot = g.uniform(0, 2 * math.pi)
    cr, sr = math.cos(rot), math.sin(rot)
    v = (v0 + g.normal(0, 0.07, v0.shape) + 0.12 * np.sin(v0 * g.uniform(2, 4, 3))) * esc
    v = np.column_stack([v[:, 0] * cr - v[:, 1] * sr, v[:, 0] * sr + v[:, 1] * cr, v[:, 2]])
    v[:, 2] = np.where(v[:, 2] > 0, v[:, 2] * g.uniform(0.6, 1.0), v[:, 2])
    v += [x, y, z]
    MV.extend(map(tuple, v))
    MF.extend([[b + i for i in fa] for fa in f0])
    tom = np.array((0.66, 0.62, 0.53)) * g.uniform(0.85, 1.08)
    for p in v:
        if p[2] < NIVEL + 0.15:
            MC.append(tuple(tom * 0.55 * np.array([0.9, 0.95, 0.82])))   # faixa molhada e das algas
        else:
            MC.append(tuple(np.clip(tom * (0.85 + 0.05 * (p[2] - z)), 0, 1)))


def construir_mar():
    """Plano do mar à cota NIVEL sobre a área com água (e 3 m para dentro da terra, por baixo das rochas),
    com a cor pela fundura (turquesa no baixio, azul-petróleo no largo) e espuma branca junto à costa."""
    passo = 1.0
    xs = np.arange(LXS[0] + 1, LXS[-1] - 1, passo)
    ys = np.arange(LYS[0] + 1, LYS[-1] - 1, passo)
    X, Y = np.meshgrid(xs, ys)
    agua_d = ndi.binary_dilation(AGUA, iterations=6)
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
    p = np.clip(prof[usa], 0, 12)
    t = np.clip(p / 6.0, 0, 1)[:, None]
    raso, fundo = np.array([0.42, 0.62, 0.56]), np.array([0.235, 0.373, 0.478])
    cor = raso * (1 - t) + fundo * t
    ruido_ = fbm(X[usa] / 3, Y[usa] / 3, 1.0, 12)
    esp = np.clip((1.6 - dcosta[usa]) / 1.6, 0, 1) * (0.6 + 0.6 * ruido_)
    esp = np.clip(esp + np.clip(0.4 - p, 0, 0.4), 0, 1)[:, None]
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
    mod.ratio = min(1.0, 70000 / (2 * len(Fq)))
    mod.use_collapse_triangulate = True
    dg = bpy.context.evaluated_depsgraph_get()
    me2 = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    ob.modifiers.clear()
    ob.data = me2
    me2.materials.clear()
    me2.materials.append(MATS["mar"])
    uv_mundo(ob, 9.0)
    MEDIDAS["mar"] = {"nivel": NIVEL, "triangulos": len(me2.polygons)}


def rochedos():
    """Rochedos soltos na linha de água e penedos no baixio, como nas fotografias aéreas."""
    MV.clear(), MF.clear(), MC.clear()
    costa = AGUA & ~ndi.binary_erosion(AGUA)
    muros = shapely.union_all([shapely.LineString([p[:2] for p in w["pts"]]) for w in T.MURALHAS])
    cr, cc_ = np.nonzero(costa)
    n_roc = 0
    for i in rng.choice(len(cr), size=min(len(cr), 900), replace=False):
        x, y = LXS[cc_[i]], LYS[cr[i]]
        pt = shapely.Point(x, y)
        if not CONTORNO.contains(pt.buffer(4)) or muros.distance(pt) < 4.0:
            continue
        if any(np.hypot(x - b[0], y - b[1]) < 7.0 for b, *_ in TUNEL["bocas"]):
            continue  # as bocas do túnel ficam desimpedidas
        r_ = rng.uniform(0.5, 1.3) if abs(x - 85) < 14 and abs(y - 58) < 18 else rng.uniform(0.7, 2.4)
        rochedo(x + rng.normal(0, 1.0), y + rng.normal(0, 1.0), NIVEL - 0.1 * r_, r_, rng.uniform(0.45, 0.8), int(rng.integers(1e6)))
        n_roc += 1
    ar, ac = np.nonzero(AGUA & (D_AGUA > 2.5) & (D_AGUA < 9))
    for i in rng.choice(len(ar), size=min(len(ar), 120), replace=False):
        x, y = LXS[ac[i]], LYS[ar[i]]
        if not CONTORNO.contains(shapely.Point(x, y).buffer(4)) or any(np.hypot(x - b[0], y - b[1]) < 9.0 for b, *_ in TUNEL["bocas"]):
            continue
        r_ = rng.uniform(0.6, 2.0)
        rochedo(x, y, NIVEL - 0.35 * r_, r_, rng.uniform(0.4, 0.7), int(rng.integers(1e6)))
        n_roc += 1
    malha_vcor("Rochedos", "mar", "Rochedos", MV, MF, MC, "rochedo")
    MEDIDAS["rochedos"] = n_roc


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
            m.face([(*pts[i], zz[i]) for i in t], "erva_canteiro")
        anel = np.vstack([borda, borda[:1]])
        for a, b in zip(anel[:-1], anel[1:]):
            c, t = (a + b) / 2, unit(b - a)
            z = float(cota_t(*c))
            m.caixa(c, t, float(np.hypot(*(b - a))) + 0.02, 0.16, z - 0.2, z + 0.13, "degraus")
    m.objeto("Relvados", "vegetacao", "Terreno", uv=4.0)
    MEDIDAS["relvados"] = round(area_)
