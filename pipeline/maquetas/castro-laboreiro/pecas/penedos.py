"""Penedos esculpidos: cada bloco é um volume próprio (campo de distâncias), com faces quase planas, arestas gastas,
diaclases e fendas fundas; a malha sai por cubos marchantes e é simplificada no Blender.

Um bloco define-se pela planta (polígono), pelo topo (pontos x, y, cota) e pelo pé. As plantas e os topos vêm da
nuvem LiDAR 2025 e as faces, fendas e cotas intermédias das fotografias com a câmara resolvida (V04, V06, V08, V10).
"""
import numpy as np
import shapely
from skimage import measure

from .base import fbm3


def _smax(a, b, k):
    """Máximo suave: a aresta entre as duas faces fica gasta num raio de c. k metros."""
    h = np.clip(0.5 + 0.5 * (a - b) / k, 0, 1)
    return b + (a - b) * h + k * h * (1 - h)


def _plano(pts):
    """Superfície do topo pelos pontos dados: plano dos mínimos quadrados mais o resto por distância inversa."""
    p = np.asarray(pts, float)
    if len(p) == 1:
        return lambda x, y: np.full(np.shape(x), p[0, 2])
    if len(p) == 2:
        p = np.vstack([p, [(p[0, 0] + p[1, 0]) / 2 + (p[1, 1] - p[0, 1]), (p[0, 1] + p[1, 1]) / 2 - (p[1, 0] - p[0, 0]), (p[0, 2] + p[1, 2]) / 2]])
    A = np.column_stack([p[:, 0], p[:, 1], np.ones(len(p))])
    c, *_ = np.linalg.lstsq(A, p[:, 2], rcond=None)
    r = p[:, 2] - A @ c

    def f(x, y):
        z = c[0] * x + c[1] * y + c[2]
        w = [1 / (0.15 + (x - q[0]) ** 2 + (y - q[1]) ** 2) for q in p]
        return z + sum(wi * ri for wi, ri in zip(w, r)) / sum(w)
    return f


def bloco(planta, topo, pe, talude=0.12, aresta=0.35, facetas=5, semente=1, fendas=(), rugosidade=0.10, passo=0.16,
          cortes=(), vazios=(), ondas=0.22, teto=None):
    """Malha (V, F) de um penedo.

    planta: polígono (x, y) à cota do topo; topo: pontos (x, y, z); pe: cota do pé (o corte fica enterrado).
    talude: quanto a face avança por metro para baixo (número, ou função (nx, ny) da orientação da face).
    fendas: [(ponto, normal, largura, fundura)] planos de diaclase abertos; o ponto e a normal são 3D.
    cortes: [(ponto, normal)] meios-espaços a tirar (o lado para onde a normal aponta).
    vazios: funções (X, Y, Z) -> distância negativa no vazio (abrigos).
    """
    r = np.random.default_rng(semente)
    pol = shapely.Polygon(planta)
    alto = max(q[2] for q in topo)
    x0, y0, x1, y1 = pol.bounds
    t = talude if np.isscalar(talude) else 0.4
    m = 0.6 + max(t, 0) * min(alto - pe, 8.0)
    xs, ys = np.arange(x0 - m, x1 + m + passo, passo), np.arange(y0 - m, y1 + m + passo, passo)
    zs = np.arange(pe - passo, alto + 0.8, passo)
    X2, Y2 = np.meshgrid(xs, ys, indexing="ij")
    pts = shapely.points(X2.ravel(), Y2.ravel())
    d2 = shapely.distance(pol.exterior, pts).reshape(X2.shape)
    d2 = np.where(shapely.contains_xy(pol, X2, Y2), -d2, d2)
    h = _plano(topo)(X2, Y2)
    if teto is not None:
        h = np.minimum(h, teto(X2, Y2))
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    # ondulação larga: as faces não são cilindros perfeitos
    w1 = fbm3(X, Y, Z, 2.6, semente * 7 + 1, 2) - 0.5
    w2 = fbm3(X, Y, Z, 0.7, semente * 7 + 5, 2) - 0.5
    lado = (d2[..., None] - t * np.clip(alto - Z, 0, None)) / np.hypot(1, t) + 2 * ondas * w1
    cima = (Z - h[..., None]) + ondas * w1
    D = _smax(lado, cima, aresta)
    # facetas: planos que cortam os cantos, como as faces de quebra das fotografias
    c = np.array([*np.array(pol.centroid.coords[0]), (alto + pe) / 2])
    ext = np.array([x1 - x0, y1 - y0, alto - pe]) / 2
    for _ in range(facetas):
        a = r.uniform(0, 2 * np.pi)
        n = np.array([np.cos(a), np.sin(a), r.uniform(-0.15, 0.7)])
        n /= np.linalg.norm(n)
        sup = np.abs(n * ext).sum()
        D = _smax(D, (X - c[0]) * n[0] + (Y - c[1]) * n[1] + (Z - c[2]) * n[2] - sup * r.uniform(0.70, 0.84), 0.12)
    for p, n in cortes:
        n = np.asarray(n, float) / np.linalg.norm(n)
        D = _smax(D, (X - p[0]) * n[0] + (Y - p[1]) * n[1] + (Z - p[2]) * n[2], 0.10)
    # rugosidade da pele: só dentro de 1 m da superfície
    D = D + 2 * rugosidade * w2
    pele = D.copy()
    for p, n, larg, fundo in fendas:
        n = np.asarray(n, float) / np.linalg.norm(n)
        dp = np.abs((X - p[0]) * n[0] + (Y - p[1]) * n[1] + (Z - p[2]) * n[2] + 0.18 * w1 + 0.10 * w2)
        D = np.maximum(D, larg / 2 * np.clip(1.15 + pele / fundo, 0, 1.15) - dp)
    for f in vazios:
        D = np.maximum(D, -f(X, Y, Z))
    D[..., 0] = np.maximum(D[..., 0], 0.05)  # fecha por baixo
    D[0], D[-1], D[:, 0], D[:, -1], D[..., -1] = 1, 1, 1, 1, 1
    V, F, _, _ = measure.marching_cubes(D, 0.0, spacing=(passo,) * 3)
    return V + np.array([xs[0], ys[0], zs[0]]), F


def simplificar(V, F, razao):
    """Decimação do Blender (colapso de arestas): guarda as arestas e as fendas e tira triângulos das faces planas."""
    import bpy
    me = bpy.data.meshes.new("tmp")
    me.from_pydata(V.tolist(), [], F.tolist())
    me.update()
    ob = bpy.data.objects.new("tmp", me)
    bpy.context.scene.collection.objects.link(ob)
    md = ob.modifiers.new("d", "DECIMATE")
    md.ratio = razao
    dg = bpy.context.evaluated_depsgraph_get()
    m2 = ob.evaluated_get(dg).to_mesh()
    V2 = np.empty(len(m2.vertices) * 3, np.float32)
    m2.vertices.foreach_get("co", V2)
    F2 = [tuple(p.vertices) for p in m2.polygons]
    ob.evaluated_get(dg).to_mesh_clear()
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    return V2.reshape(-1, 3).astype(float), F2


def _sd2(pol, A, B):
    """Distância com sinal (negativa dentro) a um polígono no plano (A, B)."""
    p = shapely.points(A.ravel(), B.ravel())
    d = shapely.distance(pol.exterior, p)
    return np.where(shapely.contains_xy(pol, A.ravel(), B.ravel()), -d, d).reshape(A.shape)


def frontal(contorno, o, n, frente, tras, aresta=0.35, boleado=0.3, inclina=0.0, fendas=(), teto=None, cortes=(), vazios=(),
            semente=1, ondas=0.16, rugosidade=0.05, passo=0.14, facetas=0, base=None, bancos=None):
    """Malha de um penedo a partir da silhueta que uma fotografia mostra: o contorno (s, z) fica no plano vertical que
    passa por `o` com normal `n` (para quem olha) e o volume vai de `tras` a `frente` metros desse plano.

    boleado: quanto a silhueta encolhe junto às faces da frente e de trás (0 = laje, 1 = bola); inclina: avanço da frente
    por metro de altura; fendas: [(linha (s, z), largura, fundura)] abertas na frente; teto: função (x, y) -> cota máxima
    (o relevo medido); bancos: (altura, fundura, pendor) das bancadas da frente; base: prolonga o contorno para baixo até essa cota.
    """
    r = np.random.default_rng(semente)
    o, n = np.asarray(o, float), np.asarray(n, float)
    t = np.array([-n[1], n[0]])
    pol = shapely.Polygon(contorno).buffer(0)
    if base is not None:
        x0, z0, x1, _ = pol.bounds
        z = z0 + 0.25 * (pol.bounds[3] - z0)
        baixo = pol.intersection(shapely.box(x0, z0 - 1, x1, z))
        x0, _, x1, _ = baixo.bounds
        pol = shapely.union_all([pol, shapely.box(x0 + 0.05, base, x1 - 0.05, z)])
    s0, z0, s1, z1 = pol.bounds
    m = 0.5
    ss, dd, zs = np.arange(s0 - m, s1 + m, passo), np.arange(tras - m, frente + m + abs(inclina) * (z1 - z0), passo), np.arange(z0 - m, z1 + m, passo)
    A, B = np.meshgrid(ss, zs, indexing="ij")
    d2 = _sd2(pol, A, B)
    S, D_, Z = np.meshgrid(ss, dd, zs, indexing="ij")
    X, Y = o[0] + t[0] * S + n[0] * D_, o[1] + t[1] * S + n[1] * D_
    w1 = fbm3(X, Y, Z, 2.4, semente * 7 + 1, 2) - 0.5
    w2 = fbm3(X, Y, Z, 0.65, semente * 7 + 5, 2) - 0.5
    meio, hd = (frente + tras) / 2, (frente - tras) / 2
    q = np.clip(np.abs((D_ - meio) / hd), 0, 1.3)
    raio = max(-d2.min(), 0.3)
    lado = d2[:, None, :] + boleado * raio * q ** 3 + ondas * w1
    caras = np.maximum(D_ - frente - inclina * (z1 - Z), tras - D_) + 2.2 * ondas * w1
    if bancos:   # bancadas da face da frente: em cada banda a rocha recua para baixo e a de cima fica em beiral
        alt, fundo_b, pende = bancos
        f = (Z + pende * S + 1.3 * w1) / alt
        i, f = np.floor(f), f - np.floor(f)
        f = np.where(f < 0.12, 1 - f / 0.12, (f - 0.12) / 0.88)
        caras = caras + fundo_b * (0.45 + 0.55 * np.abs(np.sin(2.4 * i + 0.9 * np.floor((S + 0.8 * w1) / 1.7)))) * (1 - f) * (D_ > meio)
    D = _smax(lado, caras, aresta)
    if teto is not None:
        T = teto(X[:, :, 0], Y[:, :, 0])
        D = _smax(D, Z - T[:, :, None] + 0.5 * ondas * w1, 0.18)
    ext = np.array([(s1 - s0) / 2, hd, (z1 - z0) / 2])
    for _ in range(facetas):   # faces de quebra
        a, e = r.uniform(0, 2 * np.pi), r.uniform(-0.3, 0.7)
        v = np.array([np.cos(a), np.sin(a), e])
        v /= np.linalg.norm(v)
        D = _smax(D, (S - (s0 + s1) / 2) * v[0] + (D_ - meio) * v[1] + (Z - (z0 + z1) / 2) * v[2] - np.abs(v * ext).sum() * r.uniform(0.72, 0.86), 0.14)
    for p, v in cortes:
        v = np.asarray(v, float) / np.linalg.norm(v)
        D = _smax(D, (X - p[0]) * v[0] + (Y - p[1]) * v[1] + (Z - p[2]) * v[2] + ondas * w1, 0.14)
    D = D + 2 * rugosidade * w2
    pele = D.copy()
    for linha, larg, fundo in fendas:
        d = shapely.distance(shapely.LineString(linha), shapely.points(A.ravel(), B.ravel())).reshape(A.shape)
        d = d[:, None, :] + 0.10 * w2
        D = np.maximum(D, np.where(D_ > meio, larg / 2 * np.clip(1.2 + pele / fundo, 0, 1.2) - d, -9))
    for f in vazios:
        D = np.maximum(D, -f(X, Y, Z))
    D[0], D[-1], D[:, 0], D[:, -1], D[..., 0], D[..., -1] = 1, 1, 1, 1, 1, 1
    V, F, _, _ = measure.marching_cubes(D, 0.0, spacing=(passo,) * 3)
    s, d, z = V[:, 0] + ss[0], V[:, 1] + dd[0], V[:, 2] + zs[0]
    V = np.column_stack([o[0] + t[0] * s + n[0] * d, o[1] + t[1] * s + n[1] * d, z])
    # (s, d, z) é um triedro com a orientação contrária à de (x, y, z)
    return V, F[:, ::-1]
