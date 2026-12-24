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
PALETA = {"asfalto": {"cor": (0.75, 0.725, 0.685)}, "calcada": {"cor": (0.70, 0.67, 0.615), "metros": 2.0}, "lajeado": {"cor": (0.66, 0.645, 0.61)}, "saibro": {"cor": (0.77, 0.72, 0.62)},
          "balastro": {"cor": (0.46, 0.43, 0.40), "metros": 5.0}, "agua": {"cor": (0.23, 0.33, 0.36)}}
LAJES = ("terraco", "plataforma", "passeio")        # lajes com a UV ao longo da obra (acabamento.lajes)
NATURAIS = ("terra", "relva", "erva", "mato", "canhoneira0", "canhoneira1", "canhoneira2", "faixa")
F = {}


def _juntar():
    from .escarpas import FAIXAS
    c = lambda k: np.concatenate([d[k] for d in FAIXAS])  # noqa: E731
    F.update(xy=c("xy"), nr=c("nr"), a=c("a"), pf=c("pf"), topo=c("topo"), pe=c("pe"), ob=c("ob"), fim=c("fim"))
    F["terra"] = np.concatenate([np.full(len(d["xy"]), "zc" in d and not d.get("muro", False)) for d in FAIXAS])
    F["arv"] = cKDTree(F["xy"])
    F["id"] = np.concatenate([np.full(len(d["xy"]), i) for i, d in enumerate(FAIXAS)])


def faixa(x, y, dmax=12.0):
    """(índice, afastamento com sinal, desvio ao longo do pano) em relação à escarpa mais próxima."""
    q = np.column_stack([x, y])
    dist, k = F["arv"].query(q, distance_upper_bound=dmax)
    ok = np.isfinite(dist)
    k = np.where(ok, k, 0)
    r = q - F["xy"][k]
    dn = np.einsum("ij,ij->i", r, F["nr"][k])
    tn = np.abs(-r[:, 0] * F["nr"][k, 1] + r[:, 1] * F["nr"][k, 0])
    d = np.where(dn >= 0, dist, -dist)
    # para lá da ponta de um pano, vale o pano seguinte mais próximo (se houver): as pontas encostam a outras muralhas
    alem = np.nonzero(ok & F["fim"][k] & (tn > 0.3))[0]
    ok[alem] = False
    if len(alem):
        D2, K2 = F["arv"].query(q[alem], k=40, distance_upper_bound=5.0)
        bom = np.isfinite(D2)
        K2 = np.where(bom, K2, 0)
        r2 = q[alem][:, None] - F["xy"][K2]
        n2 = F["nr"][K2]
        t2 = np.abs(-r2[..., 0] * n2[..., 1] + r2[..., 1] * n2[..., 0])
        bom &= (F["id"][K2] != F["id"][k[alem]][:, None]) & ~(F["fim"][K2] & (t2 > 0.3))
        j = bom.argmax(1)
        lin = np.arange(len(alem))
        tem = bom[lin, j]
        i = alem[tem]
        k[i] = K2[lin, j][tem]
        s2 = np.einsum("ij,ij->i", q[i] - F["xy"][k[i]], F["nr"][k[i]])
        d[i] = np.where(s2 >= 0, 1, -1) * D2[lin, j][tem]
        ok[i] = True
    return k, d, ok


def relevo(x, y, mergulho=True):
    """Cota do chão; sem `mergulho`, a que teria se não descesse por baixo do maciço (para a faixa de terra, que o tapa)."""
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    z = K.amostra(ZB, x, y).copy()
    k, d, ok = faixa(x, y)
    # debaixo do maciço (a mais de 0,4 m da aresta de trás) e à frente da face o chão desce ao pé; para fora sobe a 27° até à
    # cota medida, para apagar o resto da face que o MDT espalha
    # (nos cunhais, onde a faixa de terra quase não tem largura, desce logo na aresta: senão as lascas saem pela face)
    lb = F["ob"][k] + np.where(F["ob"][k] > F["a"][k] - 1.0, 0.03, 0.4)
    fr = mergulho & ok & (d > lb) & (d < F["pf"][k] + 5.0)
    lim = F["pe"][k] - 0.12 + 0.5 * np.maximum(d - F["pf"][k] - 0.5, 0)
    # no primeiro palmo atrás da aresta basta passar 0,7 m por baixo: a descer logo ao pé, via-se um bico no fundo dos cunhais
    raso = F["terra"][k] & (d < np.minimum(F["ob"][k] + 0.75, F["a"][k] - 0.35))
    lim = np.where(raso, np.maximum(lim, np.minimum(F["topo"][k] - 0.7, z - 0.6)), lim)
    z = np.where(fr, np.minimum(z, lim), z)
    tras = ok & (d <= lb) & (d > -7) if mergulho else ok & (d > -7) & (d < F["pf"][k] - 0.3)
    z = np.where(tras, np.minimum(z, F["topo"][k] + 1.6), z)
    # logo para lá da aresta de trás já corre por baixo da faixa de terra
    z = np.where(mergulho & tras & (d > F["ob"][k] + 0.02), z - 0.08 - 0.8 * (d - F["ob"][k]), z)
    antes = z
    for f in b.EDICOES:
        z = f(x, y, z)
    # as edições não voltam a levantar o chão por cima da faixa de terra e do maciço das escarpas
    sob = mergulho & ok & F["terra"][k] & (d > F["ob"][k] + 0.02) & (d < F["pf"][k] - 0.1)
    z = np.where(sob, np.minimum(z, antes), z)
    if mergulho and "abertura" in F:
        i = np.unique(F["abertura"].query(shapely.points(x, y), predicate="intersects")[0])
        if len(i):
            z[i] = np.maximum(z[i], np.minimum(relevo(x[i], y[i], mergulho=False), F["topo"][k[i]] + 1.0) - 0.03)
    return z


ZB = None


def pontos_escarpas():
    from .escarpas import FAIXAS
    P = []
    for d in FAIXAS:
        ss = np.arange(0.2, d["s"][-1], 1.1)
        i = np.unique(np.concatenate([np.searchsorted(d["s"], ss), [0, len(d["s"]) - 1]]))
        i = i[i < len(d["s"])]
        for off in (d["ob"] - 1.6, d["ob"] + 0.46, d["pf"] + 0.3, d["pf"] + 1.7):
            P.append((d["xy"] + d["nr"] * off[:, None])[i])
    P += [K.desvio(lin, -ob) for lin, _, _, ob, *_ in K.TERRAPLENO]        # os nós da aresta de trás das faixas de terra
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
        CRISTAS.append((P[-1], N[-1], ZC[-1], ZK[-1]))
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


CRISTAS = []


def guarda_caminho():
    """O remate de pedra clara da crista da esplanada (drone NNO): murete em ziguezague de 0,5 m que segura o degrau do
    caminho coberto. A linha e as cotas são as da nuvem; só se faz onde o degrau existe e fora das estradas e das obras."""
    from .escarpas import FAIXAS, varrer
    vias = chao.ler(DADOS / "chao.json")
    vias = shapely.union_all([vias[k] for k in ("asfalto", "calcada", "saibro") if k in vias]).buffer(0.6)
    esc = cKDTree(np.vstack([d["xy"] for d in FAIXAS]))
    m, tot = K.Malha(), 0.0
    for L, n, zc, zk in CRISTAS:
        # cantos vivos: linha simplificada sem os bicos soltos da leitura
        q = [p for p in np.asarray(shapely.LineString(L).simplify(0.45).coords)]
        i = 1
        while i < len(q) - 1:
            a, c = q[i] - q[i - 1], q[i + 1] - q[i]
            la, lc = np.linalg.norm(a), np.linalg.norm(c)
            if min(la, lc) < 4.0 and np.dot(a, c) < -0.5 * la * lc:
                q.pop(i)
                i = max(1, i - 1)
            else:
                i += 1
        q = np.array(shapely.segmentize(shapely.LineString(q), 1.5).coords)
        t = np.gradient(q, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
        dr = np.column_stack([t[:, 1], -t[:, 0]])
        _, k = cKDTree(L).query(q)
        if np.median((dr * n[k]).sum(1)) > 0:            # o caminho fica à direita do traçado
            q, k, dr = q[::-1], k[::-1], -dr[::-1]
        cam, cri = relevo(*(q + 1.0 * dr).T), relevo(*(q - 0.4 * dr).T)
        topo = np.maximum(zc[k], cri) + 0.10
        bom = (cri - cam > 0.22) & (cri - cam < 1.8) & ~shapely.contains_xy(vias, *q.T) & (esc.query(q)[0] > 1.0) & shapely.contains_xy(CONTORNO.buffer(-2), *q.T)
        bom = ndi.binary_opening(ndi.binary_closing(bom, iterations=2) & (esc.query(q)[0] > 1.0) & ~shapely.contains_xy(vias, *q.T), iterations=2)
        g, ng = ndi.label(bom)
        for j in range(1, ng + 1):
            r = np.nonzero(g == j)[0]
            if len(r) < 4:
                continue
            tp = ndi.uniform_filter1d(topo[r], 3, mode="nearest")
            pe = np.minimum(cam[r], tp - 0.3) - 0.35
            varrer(m, q[r], [(0.40, pe), (0.40, tp), (-0.12, tp), (-0.12, tp - 0.45)], [b.SOL, b.CAP, b.CAP])
            tot += float(np.linalg.norm(np.diff(q[r], axis=0), axis=1).sum())
    if m.f:
        b.objeto(m, "Caminho_coberto", "escarpas", "Muralhas")
    K.MEDIDAS["guarda_caminho_m"] = round(tot)
    print("  remate do caminho coberto:", round(tot), "m")


def coser_faixas():
    """A aresta de trás de cada faixa de terra toma a cota do terreno nos mesmos pontos: sem degrau nem frincha."""
    from . import canhoneiras
    cortes = shapely.STRtree(canhoneiras.LINHAS)
    faixas_ = []
    for t in K.TERRAPLENO:
        # um nó em cada sítio onde a aresta de um corte passa a faixa: a terra e o chão partem-se nos mesmos pontos
        q = K.desvio(t[0], -t[3])
        ln = shapely.LineString(q)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        novos = [float(ln.project(shapely.Point(c))) for i in cortes.query(ln, predicate="intersects") for c in shapely.get_coordinates(ln.intersection(canhoneiras.LINHAS[i]))]
        novos = [x for x in sorted(novos) if np.abs(s - x).min() > 0.012]
        novos = [x for i, x in enumerate(novos) if i == 0 or x - novos[i - 1] > 0.012]
        if novos:
            k = np.clip(np.searchsorted(s, novos, side="right") - 1, 0, len(s) - 2)
            f = (np.array(novos) - s[k]) / np.maximum(s[k + 1] - s[k], 1e-9)
            t[:] = [np.insert(v, k + 1, (v[k].T + (v[k + 1] - v[k]).T * f).T, axis=0) for v in map(np.asarray, t)]
        lin, oc, zb, ob, zi, fundo, zbot = t
        q = K.desvio(lin, -ob)
        # a mesma linha é fronteira na malha do chão (uma tira escondida debaixo da faixa), para não haver ziguezague
        fr = K.desvio(lin, -np.minimum(ob + 0.3, oc - 0.02))
        faixas_ += [shapely.Polygon([q[i], q[i + 1], fr[i + 1], fr[i]]) for i in range(len(q) - 1) if np.linalg.norm(q[i + 1] - q[i]) > 1e-3]
        r = relevo(q[:, 0], q[:, 1], mergulho=False)
        r = np.where(r < zi - 1.2, zi, r)              # nos cunhais agudos o ponto já cai debaixo do outro pano
        r = np.where(oc - ob < 0.45, np.maximum(r, zb - 0.1), r)
        zi = np.maximum(r, zbot + 0.1)
        t[4], t[5] = zi, np.maximum(np.minimum(zb, zi) - 1.6, zbot + 0.02)
    g = shapely.make_valid(np.array(faixas_, dtype=object))
    b.CHAO.append(("faixa", shapely.union_all(g[shapely.area(g) > 1e-4], grid_size=0.001)))
    # no fundo dos cunhais agudos as duas faixas não se tocam: na abertura entre elas o chão fica à vista e não mergulha
    tiras = []
    for lin, oc, _, ob, *_ in K.TERRAPLENO:
        q, r = K.desvio(lin, -ob), K.desvio(lin, -oc)
        tiras += [shapely.Polygon([q[i], q[i + 1], r[i + 1], r[i]]) for i in range(len(q) - 1) if np.linalg.norm(q[i + 1] - q[i]) > 1e-3]
    t = shapely.make_valid(np.array(tiras, dtype=object))
    u = shapely.union_all(t[shapely.area(t) > 1e-4], grid_size=0.001)
    ab = u.buffer(0.7, join_style="mitre").buffer(-0.7, join_style="mitre").difference(u.buffer(0.005))
    ab = shapely.union_all([p for p in shapely.get_parts(ab) if p.area > 0.02])
    F["abertura"] = shapely.STRtree([p.buffer(0.02) for p in shapely.get_parts(ab)])


def construir():
    _juntar()
    coser_faixas()
    X, Y = np.meshgrid(K.LXS, K.LYS)
    Z = relevo(X, Y).reshape(X.shape)
    dominio = CONTORNO.difference(shapely.union_all(b.BURACOS)) if b.BURACOS else CONTORNO
    classes = chao.ler(DADOS / "chao.json")
    # as correções das peças, por ordem; as lascas de milímetros que sobram ficam com a classe mais próxima na malha
    pol = lambda g: shapely.union_all([p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area > 0.02])  # noqa: E731
    for c, g in b.CHAO:
        g = shapely.set_precision(shapely.make_valid(g), 0.002 if c == "faixa" else 0.01)
        gr = 0.002 if c == "faixa" else 0.01
        classes = {k: pol(shapely.difference(v, g, grid_size=gr)) if v.intersects(g) else v for k, v in classes.items()}
        classes[c] = pol(shapely.union(classes.get(c, shapely.Polygon()), g, grid_size=gr))
    pts = np.vstack([np.array(b.PONTOS, float).reshape(-1, 2), pontos_escarpas()])
    pecas = chao.malhas_adaptativas(classes, K.LXS, K.LYS, Z, dominio, tol=0.40 if K.RASCUNHO else 0.28, nivel_max=5, segmento=2.0, pontos_extra=pts)
    for V, _ in pecas.values():
        V[:, 2] = relevo(V[:, 0], V[:, 1])
    K.ZTER[:] = [Z]
    pav = {k: v for k, v in pecas.items() if k not in NATURAIS + LAJES}
    acabamento.lajes({k: pecas[k] for k in LAJES if k in pecas})
    obs = chao_blender.objetos(pav, pai=K.GRUPOS["Terreno"], paleta=PALETA)
    for n, o in obs.items():
        if n in ("asfalto", "calcada", "lajeado", "saibro", "balastro"):
            o["elemento"] = "caminhos"
    nat = [k for k in NATURAIS if k in pecas]
    acabamento.solo_natural([pecas[k] for k in nat], K.TERRAPLENO, {i for i, k in enumerate(nat) if k.startswith("canhoneira")})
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
