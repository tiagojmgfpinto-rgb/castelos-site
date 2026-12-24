"""Base redonda e chão (G02, G15, G21, L05): o relevo é a nuvem de pontos (MDT de 50 cm), acertado ponto a ponto.

`relevo(x, y)` dá a cota do chão em qualquer ponto: MDT, depois a regra das escarpas (o chão mergulha debaixo do maciço e à
frente da face, para nenhum triângulo atravessar o pano), depois as edições das peças (túneis, calçadas, canhoneiras, água).
A malha usa a grelha para decidir onde ser densa e recebe no fim a cota exata, sem dentes de 50 cm."""
import json
from pathlib import Path

import bpy
import numpy as np
import shapely
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from kit import chao, chao_blender

from . import acabamento, base as b
from .base import K

DADOS = Path(__file__).resolve().parents[1] / "dados"
CENTRO, RAIO = (-4.0, 0.0), 440.0
CONTORNO = shapely.Point(CENTRO).buffer(RAIO, quad_segs=120)
PALETA = {"asfalto": {"cor": (0.42, 0.42, 0.43)}, "calcada": {"cor": (0.64, 0.61, 0.57)}, "lajeado": {"cor": (0.62, 0.615, 0.61)}, "saibro": {"cor": (0.74, 0.69, 0.59)},
          "balastro": {"cor": (0.46, 0.43, 0.40), "metros": 5.0}, "agua": {"cor": (0.23, 0.33, 0.36)}}
NATURAIS = ("terra", "relva", "erva", "mato")
F = {}


def _juntar():
    from .escarpas import FAIXAS
    c = lambda k: np.concatenate([d[k] for d in FAIXAS])  # noqa: E731
    F.update(xy=c("xy"), nr=c("nr"), a=c("a"), pf=c("pf"), topo=c("topo"), pe=c("pe"), ob=c("ob"), fim=c("fim"))
    F["arv"] = cKDTree(F["xy"])


def faixa(x, y, dmax=12.0):
    """(índice, afastamento com sinal, desvio ao longo do pano) em relação à escarpa mais próxima."""
    q = np.column_stack([x, y])
    dist, k = F["arv"].query(q, distance_upper_bound=dmax)
    ok = np.isfinite(dist)
    k = np.where(ok, k, 0)
    r = q - F["xy"][k]
    dn = np.einsum("ij,ij->i", r, F["nr"][k])
    tn = np.abs(-r[:, 0] * F["nr"][k, 1] + r[:, 1] * F["nr"][k, 0])
    ok &= ~(F["fim"][k] & (tn > 0.3))
    return k, np.where(dn >= 0, dist, -dist), ok


def relevo(x, y):
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    z = K.amostra(ZB, x, y).copy()
    k, d, ok = faixa(x, y)
    # debaixo do maciço (a mais de 0,4 m da aresta de trás) e à frente da face o chão desce ao pé; para fora sobe a 27° até à
    # cota medida, para apagar o resto da face que o MDT espalha
    fr = ok & (d > F["ob"][k] + 0.4) & (d < F["pf"][k] + 5.0)
    lim = F["pe"][k] - 0.12 + 0.5 * np.maximum(d - F["pf"][k] - 0.5, 0)
    z = np.where(fr, np.minimum(z, lim), z)
    tras = ok & (d <= F["ob"][k] + 0.4) & (d > -7)
    z = np.where(tras, np.minimum(z, F["topo"][k] + 1.6), z)
    for f in b.EDICOES:
        z = f(x, y, z)
    return z


ZB = None


def pontos_escarpas():
    from .escarpas import FAIXAS
    P = []
    for d in FAIXAS:
        ss = np.arange(0.2, d["s"][-1], 1.1)
        i = np.unique(np.concatenate([np.searchsorted(d["s"], ss), [0, len(d["s"]) - 1]]))
        i = i[i < len(d["s"])]
        for off in (d["ob"] - 1.6, d["ob"] - 0.04, d["ob"] + 0.46, d["pf"] + 0.3, d["pf"] + 1.7):
            P.append((d["xy"] + d["nr"] * off[:, None])[i])
    return np.vstack(P)


def preparar():
    """Água do Minho plana e degrau do caminho coberto."""
    global ZB
    ZB = K.MDT
    agua = chao.ler(DADOS / "chao.json")["agua"]
    x, y = np.meshgrid(K.LXS, K.LYS)
    na = float(np.percentile(K.MDT[shapely.contains_xy(agua, x, y)], 20))
    b.nivelar(agua.buffer(0.3), na, 0.0)
    b.nivelar(agua.buffer(2.0).difference(agua.buffer(0.3)), na + 0.25, 1.0, so_subir=True)
    K.MEDIDAS["agua"] = {"cota": na, "area_m2": agua.area}
    # caminho coberto: crista viva da esplanada e o caminho atrás dela (dados/caminho_coberto.json)
    P, N, ZC, ZK = [], [], [], []
    for c in json.loads((DADOS / "caminho_coberto.json").read_text()):
        L = np.array(c["linha"], float)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(L[:, :2], axis=0), axis=1))])
        ss = np.arange(0, s[-1], 0.5)
        q = np.column_stack([np.interp(ss, s, L[:, i]) for i in range(4)])
        q[:, 2:] = ndi.uniform_filter1d(q[:, 2:], 9, axis=0, mode="nearest")
        t = np.gradient(q[:, :2], axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
        n = np.column_stack([t[:, 1], -t[:, 0]])
        if np.median(K.cota(*(q[:, :2] + 1.5 * n).T) - K.cota(*(q[:, :2] - 1.5 * n).T)) < 0:
            n = -n                                       # n aponta para a crista
        P.append(q[:, :2]), N.append(n), ZC.append(q[:, 2]), ZK.append(np.minimum(q[:, 3], q[:, 2] - 0.3))
        for off in (-0.45, 0.02, 0.9):
            b.PONTOS += [tuple(p) for p in (q[:, :2] + n * off)[::3]]
    P, N, ZC, ZK = np.vstack(P), np.vstack(N), np.concatenate(ZC), np.concatenate(ZK)
    arv = cKDTree(P)
    K.MEDIDAS["caminho_coberto_m"] = round(len(P) * 0.5)

    def degrau(x, y, z):
        dd, k = arv.query(np.column_stack([x, y]), distance_upper_bound=1.6)
        i = np.nonzero(np.isfinite(dd))[0]
        k = k[i]
        w = (x[i] - P[k, 0]) * N[k, 0] + (y[i] - P[k, 1]) * N[k, 1]
        z = z.copy()
        zi = z[i]
        zi = np.where((w >= 0) & (w < 1.0) & (np.abs(zi - ZC[k]) < 1.2), np.maximum(zi, ZC[k]), zi)
        zi = np.where((w < -0.4) & (w > -1.6) & (np.abs(zi - ZK[k]) < 1.5), np.minimum(zi, ZK[k]), zi)
        z[i] = zi
        return z
    b.EDICOES.append(degrau)


def construir():
    _juntar()
    X, Y = np.meshgrid(K.LXS, K.LYS)
    Z = relevo(X, Y).reshape(X.shape)
    dominio = CONTORNO.difference(shapely.union_all(b.BURACOS)) if b.BURACOS else CONTORNO
    classes = chao.ler(DADOS / "chao.json")
    # as correções das peças, por ordem; as lascas de milímetros que sobram ficam com a classe mais próxima na malha
    pol = lambda g: shapely.union_all([p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area > 0.02])  # noqa: E731
    for c, g in b.CHAO:
        g = shapely.set_precision(shapely.make_valid(g), 0.01)
        classes = {k: pol(shapely.difference(v, g, grid_size=0.01)) if v.intersects(g) else v for k, v in classes.items()}
        classes[c] = pol(shapely.union(classes.get(c, shapely.Polygon()), g, grid_size=0.01))
    pts = np.vstack([np.array(b.PONTOS, float).reshape(-1, 2), pontos_escarpas()])
    pecas = chao.malhas_adaptativas(classes, K.LXS, K.LYS, Z, dominio, tol=0.40 if K.RASCUNHO else 0.28, nivel_max=5, segmento=2.0, pontos_extra=pts)
    for V, _ in pecas.values():
        V[:, 2] = relevo(V[:, 0], V[:, 1])
    K.ZTER[:] = [Z]
    pav = {k: v for k, v in pecas.items() if k not in NATURAIS}
    obs = chao_blender.objetos(pav, pai=K.GRUPOS["Terreno"], paleta=PALETA)
    for n, o in obs.items():
        if n in ("asfalto", "calcada", "lajeado", "saibro", "balastro"):
            o["elemento"] = "caminhos"
    acabamento.solo_natural([pecas[k] for k in NATURAIS if k in pecas], K.TERRAPLENO)
    nf = sum(len(f) for _, f in pecas.values())
    K.MEDIDAS["terreno"] = {"triangulos": nf, "area_ha": round(CONTORNO.area / 1e4, 1), "buracos": len(b.BURACOS)}
    K.MEDIDAS["chao"] = {k: {"area_m2": round(float(g.area), 1), "triangulos": int(len(pecas[k][1])) if k in pecas else 0} for k, g in classes.items()}
    print("  chão por classes:", nf, "triângulos")
    # base de maqueta de museu: saia e fundo
    an = np.array(shapely.segmentize(CONTORNO.exterior, 2.0).coords)[:-1]
    ordem = shapely.LinearRing(an).is_ccw
    an = an if ordem else an[::-1]
    z = relevo(an[:, 0], an[:, 1])
    # a mesma cota da malha: os vértices do bordo do chão são os do anel; entre eles, o mínimo dos vizinhos tapa a diferença
    zc = np.minimum.reduce([z, np.roll(z, 1), np.roll(z, -1)]) - 0.02
    fundo = float(z.min()) - 10.0
    n = len(an)
    vs, fs = [], []
    for i in range(n):
        j = (i + 1) % n
        fs.append([len(vs) + q for q in range(4)])
        vs += [(*an[i], fundo), (*an[j], fundo), (*an[j], zc[j]), (*an[i], zc[i])]
    n0 = len(vs)
    vs += [(*p, fundo) for p in an] + [(*CENTRO, fundo)]
    fs += [[n0 + (i + 1) % n, n0 + i, n0 + n] for i in range(n)]
    me = bpy.data.meshes.new("base")
    me.from_pydata([tuple(map(float, v)) for v in vs], [], fs)
    me.update()
    me.materials.append(K.MATS["base"])
    ob = bpy.data.objects.new("Base", me)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = K.GRUPOS["Terreno"]
