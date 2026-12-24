"""Base das peças de forma de Monção 1.0 (muralhas, praças, natural): ligação ao construir.py e assento do terreno.

O construir.py chama `ligar(globals())` depois de definir a Malha; daí para a frente `K.Malha`, `K.GRUPOS`... são os
nomes dele. Coordenadas: x este, y norte, z altitude.
"""
import json
import math
from pathlib import Path

import numpy as np
import shapely
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import spsolve

DADOS = Path(__file__).resolve().parents[1] / "dados"
CENTRO, RAIO = (-45.0, 0.0), 465.0


class Contexto:
    def __getattr__(self, k):
        return self.__dict__["g"][k]


K = Contexto()


def ligar(g):
    K.__dict__["g"] = g


def un(v):
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def contorno():
    """Base redonda (condição G01)."""
    a = np.linspace(0, 2 * math.pi, 720, endpoint=False)
    return shapely.Polygon(np.column_stack([CENTRO[0] + RAIO * np.cos(a), CENTRO[1] + RAIO * np.sin(a)]))


def com_terraplenos(mdt):
    """O MDT oficial passa por baixo de três terraplenos (vieram noutra classe da nuvem): dados/terrapleno.npz (tracado.py)."""
    t = np.load(DADOS / "terrapleno.npz")
    return np.where(t["masc"], t["cm"] / 100.0, mdt), t["masc"]


BARREIRA = 0.35  # o degrau do chão fica dentro da parede, a 0,35 m da aresta


def assentar(Z, xs, ys, linhas, planos=()):
    """Terreno ao pé e por trás das muralhas. O MDT de 0,5 m espalha cada degrau por 1 a 3 m: na faixa de cada parede os
    nós são refeitos por interpolação harmónica a partir do chão bom de cada lado, sem atravessar a parede (as arestas
    da grelha que a cortam não contam). O degrau fica escondido dentro da espessura da parede.
    linhas: [(pontos, [(w, avanço do pé, topo0, topo1, limita)] por segmento, barreira?)]."""
    X, Y = np.meshgrid(xs, ys)
    passo = xs[1] - xs[0]
    faixas, barras, tetos = [], [], []
    for pts, segs, com_barreira in linhas:
        ln = [shapely.LineString([a, b]) for a, b in zip(pts[:-1], pts[1:])]
        for i, (g, (w, pe, z0, z1, lim)) in enumerate(zip(ln, segs)):
            a, b = np.array(g.coords[0]), np.array(g.coords[1])
            u = (b - a) / g.length
            n = np.array([u[1], -u[0]])
            faixas.append(shapely.Polygon([a + n * (pe + 0.45), b + n * (pe + 0.45), b - n * (w + 0.6), a - n * (w + 0.6)]))
            if i + 1 < len(segs):  # cunha do vértice, do lado de fora ou de dentro
                faixas.append(shapely.Point(b).buffer(max(pe, segs[i + 1][1]) + 0.45))
                faixas.append(shapely.Point(b).buffer(min(w, segs[i + 1][0], 1.5) + 0.6))
            if lim:
                tetos.append((shapely.Polygon([a - n * 0.36, b - n * 0.36, b - n * (w + 1.6), a - n * (w + 1.6)]), a, u, g.length, z0, z1))
        if com_barreira:
            # desvio à esquerda (para dentro) com cantos em mitra
            d = shapely.offset_curve(shapely.LineString(pts), BARREIRA, join_style="mitre", mitre_limit=5.0)
            barras += [p for p in shapely.get_parts(d) if p.length > 0.5]
    faixa = shapely.union_all(faixas)
    shapely.prepare(faixa)
    mau = shapely.contains_xy(faixa, X, Y)
    zona = np.zeros_like(mau)
    zona[1:-1, 1:-1] = mau[1:-1, 1:-1] | mau[:-2, 1:-1] | mau[2:, 1:-1] | mau[1:-1, :-2] | mau[1:-1, 2:]
    ny, nx = Z.shape
    idx = np.arange(ny * nx).reshape(ny, nx)
    ar = np.vstack([np.column_stack([idx[:, :-1][zona[:, :-1] & zona[:, 1:]], idx[:, 1:][zona[:, :-1] & zona[:, 1:]]]),
                    np.column_stack([idx[:-1][zona[:-1] & zona[1:]], idx[1:][zona[:-1] & zona[1:]]])])
    q = np.column_stack([X.ravel(), Y.ravel()])
    lns = shapely.linestrings(np.stack([q[ar[:, 0]], q[ar[:, 1]]], 1))
    arv = shapely.STRtree(lns)
    corta = np.zeros(len(ar), bool)
    for b in barras:
        corta[arv.query(b, predicate="intersects")] = True
    ar = ar[~corta]
    # nós sem saída para chão bom (cantos apertados): ficam com o MDT que tinham
    maur, zr = mau.ravel(), Z.ravel().copy()
    n = ny * nx
    G = sparse.coo_matrix((np.ones(len(ar)), (ar[:, 0], ar[:, 1])), shape=(n, n))
    _, comp = csgraph.connected_components(G, directed=False)
    bom = np.zeros(comp.max() + 1, bool)
    bom[comp[(zona.ravel()) & ~maur]] = True
    livres = np.nonzero(maur & bom[comp])[0]
    pos = -np.ones(n, int)
    pos[livres] = np.arange(len(livres))
    A2 = np.vstack([ar, ar[:, ::-1]])
    A2 = A2[pos[A2[:, 0]] >= 0]
    i, j = pos[A2[:, 0]], A2[:, 1]
    grau = np.bincount(i, minlength=len(livres)).astype(float)
    dentro = pos[j] >= 0
    M = sparse.coo_matrix((np.r_[grau, -np.ones(dentro.sum())], (np.r_[np.arange(len(livres)), i[dentro]], np.r_[np.arange(len(livres)), pos[j[dentro]]])),
                          shape=(len(livres),) * 2).tocsc()
    b = np.bincount(i[~dentro], weights=zr[j[~dentro]], minlength=len(livres))
    zr[livres] = spsolve(M, b)
    Z = zr.reshape(Z.shape)
    # por trás das paredes sem parapeito o chão não passa por cima da capa
    for pl, a, u, L, z0, z1 in tetos:
        x0, y0, x1, y1 = pl.bounds
        r = np.s_[int((y0 - ys[0]) / passo):int((y1 - ys[0]) / passo) + 2, int((x0 - xs[0]) / passo):int((x1 - xs[0]) / passo) + 2]
        k = shapely.contains_xy(pl, X[r], Y[r])
        s = np.clip(((X[r] - a[0]) * u[0] + (Y[r] - a[1]) * u[1]) / L, 0, 1)
        d = (X[r] - a[0]) * -u[1] + (Y[r] - a[1]) * u[0]          # metros para dentro
        lim = z0 + (z1 - z0) * s - 0.03 + 0.5 * np.maximum(d - 1.0, 0)  # daí para dentro sobe à vontade
        sub = Z[r]
        sub[k] = np.minimum(sub[k], lim[k])
    print(f"  chão refeito junto às muralhas: {len(livres)} nós, {int((maur & ~bom[comp]).sum())} sem saída")
    return Z


def amostra(xs, ys, Z, x, y):
    p = xs[1] - xs[0]
    c, r = (np.asarray(x, float) - xs[0]) / p, (np.asarray(y, float) - ys[0]) / p
    c0, r0 = np.clip(np.floor(c).astype(int), 0, len(xs) - 2), np.clip(np.floor(r).astype(int), 0, len(ys) - 2)
    fc, fr = c - c0, r - r0
    return Z[r0, c0] * (1 - fc) * (1 - fr) + Z[r0, c0 + 1] * fc * (1 - fr) + Z[r0 + 1, c0] * (1 - fc) * fr + Z[r0 + 1, c0 + 1] * fc * fr


def ler(nome):
    return json.loads((DADOS / nome).read_text())


def podar_enterradas(fora):
    """Tira os bocados soltos das peças que ficaram inteiros debaixo do chão (pedras de cunhal, pontas de socalco): não se
    veem e só pesam. `fora`: começos dos nomes que não se tocam. As portas ficam, porque as passagens são por baixo."""
    import bmesh
    import bpy
    n_ = 0
    for ob in list(bpy.data.objects):
        if ob.type != "MESH" or ob.name.startswith(fora) or not len(ob.data.vertices):
            continue
        me = ob.data
        V = np.array([v.co for v in me.vertices])
        _, inv = np.unique(np.round(V, 3), axis=0, return_inverse=True)
        inv = inv.ravel()
        P = [(p.material_index, list(p.vertices)) for p in me.polygons]
        nm = max(m for m, _ in P) + 1
        a = np.array([inv[k] * nm + m for m, v in P for k in v])
        b = np.array([inv[v[0]] * nm + m for m, v in P for _ in v])
        n = (inv.max() + 1) * nm
        _, lab = csgraph.connected_components(sparse.coo_matrix((np.ones(len(a)), (a, b)), (n, n)), directed=False)
        alto = V[:, 2] > K.cota_t(V[:, 0], V[:, 1]) + (0.25 if ob.name.startswith("Socalcos") else 0.02)
        vivos = {lab[inv[q] * nm + m] for m, v in P for q in v if alto[q]}
        morre = [k for k, (m, v) in enumerate(P) if lab[inv[v[0]] * nm + m] not in vivos]
        if ob.name.startswith(("Escarpas", "Socalcos")):     # quadriláteros das pontas dos panos, inteiros debaixo do chão
            feito, fundo = set(morre), V[:, 2] < K.cota_t(V[:, 0], V[:, 1]) + 0.03
            morre += [k for k, (_, v) in enumerate(P) if k not in feito and fundo[v].all()]
        if morre:
            bm = bmesh.new()
            bm.from_mesh(me)
            bm.faces.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.faces[k] for k in morre], context="FACES")
            bm.to_mesh(me)
            bm.free()
            n_ += len(morre)
    return n_
