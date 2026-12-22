"""As muralhas como sólidos fechados (volta 4, 0.11; revisão da 0.10.2, P1-2 e P1-3).

Até à 0.10.2 cada muro era uma casca: o topo triangulado de lado a lado, com triângulos aplanados onde o nível mudava
(cunhas e "dentes" nos nós), panos sem fundo e taludes que se cruzavam. Aqui a mesma planta (tracar.py) e as mesmas
cotas do LiDAR dão um sólido fechado por muro, com a união exata do manifold3d:

- `niveis`: a planta parte-se em zonas de nível contínuo; onde o topo salta, um degrau a prumo por uma linha limpa;
- `solido`: um prisma por zona (topo com a cota medida em cada vértice), as cunhas do talude aresta a aresta (com o
  pé partilhado em cada vértice) e o miolo do topo rebaixado, deixando à volta uma beira de pedra de 15–25 cm, irregular.
O resultado não tem arestas soltas nem arestas com mais de duas faces.
"""
import math

import numpy as np
import shapely
import shapely.ops
from manifold3d import Manifold, Mesh64
from scipy.spatial import cKDTree


def _h(x, y, s=0):
    """Número pseudo-aleatório 0–1 fixo para um ponto (o mesmo vértice dá sempre o mesmo valor)."""
    v = math.sin(round(x, 2) * 127.1 + round(y, 2) * 311.7 + s * 74.7) * 43758.5453
    return v - math.floor(v)


def _dividir(a, b, passo):
    """Divide a aresta em troços até `passo` m, igual nos dois sentidos."""
    troca = tuple(a) > tuple(b)
    if troca:
        a, b = b, a
    a, b = np.asarray(a, float), np.asarray(b, float)
    k = max(1, math.ceil(float(np.linalg.norm(b - a)) / passo - 1e-9))
    p = [tuple(a + (b - a) * (i / k)) if 0 < i < k else (tuple(a) if i == 0 else tuple(b)) for i in range(k + 1)]
    return p[::-1] if troca else p


def densificar(pol, passo):
    pol = shapely.geometry.polygon.orient(pol, 1.0)

    def anel(r):
        c = list(r.coords)
        out = []
        for a, b in zip(c[:-1], c[1:]):
            out += _dividir(a[:2], b[:2], passo)[:-1]
        return out
    return shapely.Polygon(anel(pol.exterior), [anel(r) for r in pol.interiors])


def amostras(aneis, medir=None, degrau=0.5, declive=0.35, passo=0.3):
    """Pontos do contorno com a cota do topo e a normal para fora. Entre dois vértices do traçado a cota sobe a direito
    ou salta: a meio quando a diferença é um degrau (mais de `degrau` m e mais inclinada do que `declive`), ou, com
    `medir(pontos)` (cota do LiDAR), no sítio onde o LiDAR a mostra, se um degrau explica melhor a medida do que a rampa."""
    P, T, N, A = [], [], [], []
    for na, a in enumerate(aneis):
        c, t = np.asarray(a["contorno"], float), np.asarray(a["topo"], float)
        ccw = shapely.LinearRing(c).is_ccw
        sinal = 1.0 if ccw == (na == 0) else -1.0          # anel de fora anti-horário, furos ao contrário
        for i in range(len(c)):
            j = (i + 1) % len(c)
            L = float(np.linalg.norm(c[j] - c[i]))
            if L < 1e-6:
                continue
            d = (c[j] - c[i]) / L
            nr = np.array([d[1], -d[0]]) * sinal
            k = max(1, math.ceil(L / passo))
            f = (np.arange(k) + 0.5) / k
            q = c[i] + f[:, None] * (c[j] - c[i])
            dt = t[j] - t[i]
            corte = 0.5 if abs(dt) > degrau and abs(dt) / L > declive else None
            if medir is not None and abs(dt) > 0.6 and L > 1.5:
                z = medir(q - nr * 0.5)
                rampa = np.abs(z - (t[i] + f * dt)).mean()
                cus = [np.abs(z - np.where(f < x, t[i], t[j])).mean() for x in np.arange(0.1, 0.95, 0.05)]
                if min(cus) < rampa:
                    corte = 0.1 + 0.05 * int(np.argmin(cus))
            P.append(q)
            T.append(t[i] + f * dt if corte is None else np.where(f < corte, t[i], t[j]))
            N.append(np.tile(nr, (k, 1)))
            A.append(np.full(k, na))
    return np.vstack(P), np.concatenate(T), np.vstack(N), np.concatenate(A)


def parapeito(pol, P, T, N, A, dif=0.5, largura=0.65, largo_min=1.5, area_min=3.0):
    """Amostras do lado alto do muro: a cota medida do outro lado, em frente, é mais baixa (> `dif`). Antes o topo era um
    plano inclinado de um lado ao outro; agora é um parapeito de `largura` m à cota de fora e o adarve à cota de dentro."""
    borda = pol.boundary
    alto = np.zeros(len(P), bool)
    kd = cKDTree(P)
    for i in range(len(P)):
        r = shapely.LineString([P[i] - N[i] * 0.05, P[i] - N[i] * 7.0]).intersection(borda)
        if r.is_empty:
            continue
        q = shapely.ops.nearest_points(shapely.Point(P[i]), r)[1]
        if math.hypot(q.x - P[i][0], q.y - P[i][1]) < largo_min:
            continue
        j = kd.query((q.x, q.y))[1]
        alto[i] = T[i] - T[j] > dif
    out = alto.copy()
    for a in np.unique(A):
        ix = np.nonzero(A == a)[0]
        v = alto[ix].astype(float)
        m = sum(np.roll(v, s) for s in range(-4, 5)) / 9.0
        out[ix] = m > 0.5
    if not out.any():
        return out, None
    seg = []
    for a in np.unique(A):
        ix = np.nonzero(A == a)[0]
        for i, j in zip(ix, np.roll(ix, -1)):
            if out[i] and out[j] and np.linalg.norm(P[i] - P[j]) < 1.5:
                seg.append(shapely.LineString([P[i], P[j]]))
    if not seg:
        return np.zeros(len(P), bool), None
    faixa = shapely.ops.linemerge(shapely.union_all(seg)).simplify(0.05).buffer(largura, cap_style="flat", join_style="mitre", mitre_limit=2.0)
    faixa = faixa.intersection(pol).buffer(-0.12, join_style="mitre").buffer(0.12, join_style="mitre").intersection(pol)
    faixa = shapely.union_all([g for g in shapely.get_parts(faixa) if g.geom_type == "Polygon" and g.area > area_min])
    if faixa.is_empty:
        return np.zeros(len(P), bool), None
    return out & (shapely.distance(shapely.points(P), faixa) < 0.05), faixa


def niveis(pol, P, T, tol=0.6, area_min=1.2, simplificar=0.35):
    """Zonas de nível contínuo: as células de Voronoi das amostras do contorno, juntas quando a cota de duas vizinhas
    difere menos de `tol`. Devolve [(polígono, índices das amostras)]."""
    cel = [None] * len(P)
    v = shapely.voronoi_polygons(shapely.MultiPoint(P), extend_to=pol.envelope.buffer(5))
    kd = cKDTree(P)
    for g in v.geoms:
        # a amostra dona da célula é a mais perto do centro que ela contém
        c = np.array(g.representative_point().coords[0])
        for i in kd.query(c, k=min(6, len(P)))[1]:
            if g.covers(shapely.Point(P[i])):
                cel[i] = g
                break
    cel = [None if g is None else g.intersection(pol) for g in cel]
    pai = list(range(len(P)))

    def raiz(i):
        while pai[i] != i:
            pai[i] = pai[pai[i]]
            i = pai[i]
        return i
    ok = [i for i, g in enumerate(cel) if g is not None and g.area > 1e-6]
    arv = shapely.STRtree([cel[i] for i in ok])
    pares = arv.query([cel[i] for i in ok], predicate="intersects")
    for a, b in pares.T:
        i, j = ok[a], ok[b]
        if i < j and abs(T[i] - T[j]) < tol and cel[i].intersection(cel[j]).length > 0.03:
            pai[raiz(i)] = raiz(j)
    grupos = {}
    for i in ok:
        grupos.setdefault(raiz(i), []).append(i)
    zonas = []
    for ix in grupos.values():
        u = shapely.union_all([cel[i].buffer(1e-4, join_style="mitre") for i in ix])
        for g in shapely.get_parts(u):
            if g.geom_type == "Polygon":
                zonas.append([g, [i for i in ix if cel[i].intersects(g)]])
    # zonas pequenas passam para a vizinha com mais fronteira
    while len(zonas) > 1:
        k = min(range(len(zonas)), key=lambda i: zonas[i][0].area)
        if zonas[k][0].area >= area_min:
            break
        g, _ = zonas.pop(k)
        gb = g.buffer(0.01)
        m = max(range(len(zonas)), key=lambda i: gb.intersection(zonas[i][0]).area)
        zonas[m][0] = shapely.union_all([zonas[m][0], gb.intersection(pol)]).buffer(0)
    if len(zonas) == 1:
        return [(pol, zonas[0][1])]
    # fronteiras entre zonas a direito: linhas retas entre as pontas (a planta de fora fica igual)
    res, resto = [], pol
    ordem = sorted(range(len(zonas)), key=lambda i: zonas[i][0].area)
    for n, i in enumerate(ordem):
        g = zonas[i][0].intersection(resto)
        if n == len(ordem) - 1:
            g = resto
        else:
            g = _fronteira_reta(g, resto, simplificar)
            resto = resto.difference(g.buffer(1e-7)).buffer(0)
            resto = shapely.set_precision(resto, 1e-6)
        for q in shapely.get_parts(g):
            if q.geom_type == "Polygon" and q.area > 0.02:
                res.append((q, zonas[i][1]))
    return res


def _fronteira_reta(g, resto, tol):
    """`g` com os lados que não são do contorno de `resto` simplificados (o corte fica a direito)."""
    g = max(shapely.get_parts(g), key=lambda q: q.area)
    c = np.array(shapely.geometry.polygon.orient(g, 1.0).exterior.coords)[:-1]
    borda = resto.boundary
    dentro = np.array([borda.distance(shapely.Point(q)) > 2e-3 for q in c])
    if dentro.all() or not dentro.any():
        return g
    k0 = int(np.nonzero(~dentro)[0][0])
    c, dentro = np.roll(c, -k0, 0), np.roll(dentro, -k0)
    out, i, n = [], 0, len(c)
    while i < n:
        out.append(tuple(c[i]))
        if i + 1 < n and dentro[i + 1] or (i + 1 == n and False):
            j = i + 1
            while j < n and dentro[j]:
                j += 1
            troco = [tuple(q) for q in c[i:j]] + [tuple(c[j % n])]
            s = list(shapely.LineString(troco).simplify(tol).coords)
            out += s[1:-1]
            i = j
        else:
            i += 1
    q = shapely.Polygon(out)
    return q if q.is_valid else g


def _tri(pol):
    """Triangulação restrita da planta: vértices (n×2) e triângulos anti-horários, só com os vértices do contorno."""
    V, ix, F = [], {}, []

    def idx(p):
        k = (round(p[0], 7), round(p[1], 7))
        if k not in ix:
            ix[k] = len(V)
            V.append((float(p[0]), float(p[1])))
        return ix[k]
    for r in [pol.exterior] + list(pol.interiors):
        for p in list(r.coords)[:-1]:
            idx(p)
    for t in shapely.constrained_delaunay_triangles(pol).geoms:
        c = list(t.exterior.coords)[:3]
        a2 = (c[1][0] - c[0][0]) * (c[2][1] - c[0][1]) - (c[2][0] - c[0][0]) * (c[1][1] - c[0][1])
        f = [idx(p) for p in (c if a2 > 0 else c[::-1])]
        if len(set(f)) == 3:
            F.append(f)
    return np.array(V), np.array(F, int)


def prisma(pol, z0, z1):
    """Sólido da planta `pol`, de z0 a z1 (número ou função de x, y)."""
    pol = shapely.geometry.polygon.orient(pol, 1.0)
    V, F = _tri(pol)
    f = lambda z: np.array([z(*v) for v in V]) if callable(z) else np.full(len(V), float(z))  # noqa: E731
    n = len(V)
    v3 = np.vstack([np.column_stack([V, f(z0)]), np.column_stack([V, f(z1)])])
    # lados: as arestas da triangulação com um só triângulo
    e = {}
    for t in F:
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            e[(a, b)] = 1
    lados = [(a, b) for a, b in e if (b, a) not in e]
    f3 = [t[::-1] for t in F] + [t + n for t in F]
    for a, b in lados:
        f3 += [(a, b, b + n), (a, b + n, a + n)]
    m = Manifold(Mesh64(vert_properties=v3, tri_verts=np.array(f3, np.uint64)))
    if m.status().name != "NoError":
        raise RuntimeError(f"prisma inválido: {m.status()} (área {pol.area:.2f})")
    return m


def casco(pts):
    return Manifold.hull_points(np.asarray(pts, float))


def uniao(ms):
    ms = [m for m in ms if not m.is_empty()]
    return Manifold.batch_boolean(ms, __import__("manifold3d").OpType.Add) if ms else Manifold()


def escadas(zonas, pol, largura=1.0, espelho=0.18, cobertor=0.28, dz=(0.5, 3.5)):
    """Escadas de pedra nos degraus do adarve (fotos 096 e 101): onde duas zonas de adarve se encontram com `dz` m de
    desnível, um lanço encostado à face do degrau, dentro da zona baixa, com degraus retangulares de `espelho` m e
    largura constante. Devolve (sólidos, [descrição])."""
    ad = [z for z in zonas if z[2] == "adarve"]
    out, info = [], []
    for i in range(len(ad)):
        for j in range(i + 1, len(ad)):
            lin = ad[i][0].buffer(0.01).intersection(ad[j][0].buffer(0.01))
            if lin.is_empty or lin.area < 0.008:
                continue
            r = np.array(lin.minimum_rotated_rectangle.exterior.coords)[:4]
            e = [np.linalg.norm(r[1] - r[0]), np.linalg.norm(r[2] - r[1])]
            if max(e) < 0.9:
                continue
            k = int(np.argmax(e))
            t = (r[k + 1] - r[k]) / max(e)
            c0 = np.array(lin.centroid.coords[0])
            zi, zj = ad[i][3](*c0), ad[j][3](*c0)
            alta, baixa = (ad[i], ad[j]) if zi > zj else (ad[j], ad[i])
            z0, z1 = min(zi, zj), max(zi, zj)
            if not dz[0] < z1 - z0 < dz[1]:
                continue
            n = np.array([-t[1], t[0]])
            if not baixa[0].contains(shapely.Point(*(c0 + n * 0.4))):
                n = -n
            nd = max(2, int(round((z1 - z0) / espelho)))
            comp = (nd - 1) * cobertor
            melhor = None
            for s in np.arange(-max(e) / 2 + largura / 2, max(e) / 2 - largura / 2 + 1e-6, 0.1):
                for rot in np.radians(range(-50, 51, 10)):
                    d = np.array([n[0] * math.cos(rot) - n[1] * math.sin(rot), n[0] * math.sin(rot) + n[1] * math.cos(rot)])
                    l_ = np.array([-d[1], d[0]])
                    c = c0 + t * s
                    q = shapely.Polygon([c - d * 0.5 - l_ * largura / 2, c + d * comp - l_ * largura / 2, c + d * comp + l_ * largura / 2, c - d * 0.5 + l_ * largura / 2])
                    f = q.difference(pol).area + abs(rot) * 0.02
                    if melhor is None or f < melhor[0]:
                        melhor = (f, c, d, l_)
            if melhor is None or melhor[0] > 0.15 * comp:
                info.append({"sem_espaco": [round(float(v), 1) for v in c0], "dz": round(z1 - z0, 2)})
                continue
            _, c, d, l_ = melhor
            for m in range(nd - 1):
                zt = z1 - (m + 1) * (z1 - z0) / nd
                a, b = m * cobertor - (0.45 if m == 0 else 0.03), (m + 1) * cobertor
                q = shapely.Polygon([c + d * a - l_ * largura / 2, c + d * b - l_ * largura / 2, c + d * b + l_ * largura / 2, c + d * a + l_ * largura / 2])
                out.append(prisma(q, z0 - 0.4, zt))
            info.append({"em": [round(float(v), 1) for v in c], "dz": round(z1 - z0, 2), "degraus": nd - 1,
                         "planta": [[round(float(v), 2) for v in p] for p in (c - l_ * largura / 2, c + d * comp - l_ * largura / 2, c + d * comp + l_ * largura / 2, c + l_ * largura / 2)]})
    return out, info


def zonas_topo(reg_aneis, pol, medir=None, tol=0.6):
    """[(planta, cota(x, y), tipo)] do topo de um muro; tipo: "parapeito" ou "adarve"."""
    P, T, N, A = amostras(reg_aneis, medir)
    alto, faixa = parapeito(pol, P, T, N, A)
    partes = []
    if faixa is not None:
        partes += [(g, alto, "parapeito") for g in shapely.get_parts(faixa)]
        resto = shapely.set_precision(pol.difference(faixa), 1e-6)
    else:
        resto = pol
    partes += [(g, ~alto, "adarve") for g in shapely.get_parts(resto) if g.geom_type == "Polygon" and g.area > 0.05]
    out = []
    for g, sel, tipo in partes:
        d = shapely.distance(shapely.points(P), g)
        s_ = sel & (d < (0.05 if tipo == "parapeito" else 1.2))
        if s_.sum() < 2:
            s_ = d <= np.sort(d)[min(5, len(d) - 1)]
        for q, ix in niveis(g, P[s_], T[s_], tol=tol):
            out.append((q, P[s_][ix], T[s_][ix], tipo))
    return out


def solido(reg_aneis, pol, zb, pe=None, medir=None, passo=0.9, beira=(0.15, 0.25), rebaixo=0.07, irregular=0.035, tol=0.6, com_escadas=False):
    """O muro como um sólido. `zb`: cota do fundo; `pe(q, zt)`: desvio em planta do pé do talude no vértice q (ou None
    para panos a prumo). Devolve dict: solido, miolos (plantas do topo rebaixado), zonas, arestas (de fora: a, b, za, zb),
    cota (função do topo)."""
    zonas = zonas_topo(reg_aneis, pol, medir, tol)
    pecas, cortes, miolos, arestas, info = [], [], [], [], []
    alturas = []
    for g, Pz, Tz, tipo in zonas:
        gd = densificar(shapely.set_precision(g, 1e-6), passo)
        kd = cKDTree(Pz)

        def alt(x, y, kd=kd, t=Tz):
            d, j = kd.query((x, y), k=min(2, len(t)))
            d, j = np.atleast_1d(d), np.atleast_1d(j)
            w = 1.0 / np.maximum(d, 0.02) ** 2
            return float((w * t[j]).sum() / w.sum())
        alturas.append((gd, alt))
        info.append((g, float(np.median(Tz)), tipo, alt))
    borda = pol.boundary
    for k, (gd, alt) in enumerate(alturas):
        topo = lambda x, y, alt=alt: alt(x, y) + irregular * (2 * _h(x, y) - 1)  # noqa: E731
        pecas.append(prisma(gd, zb, topo))
        # beira: à volta, menos nos lados onde a zona vizinha é mais alta (aí é o pé de um degrau)
        livre = []
        for r in [gd.exterior] + list(gd.interiors):
            c = list(r.coords)
            for a, b in zip(c[:-1], c[1:]):
                mid = shapely.Point((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                de_fora = borda.distance(mid) < 5e-3
                if not de_fora:
                    viz = [alturas[i][1](mid.x, mid.y) for i in range(len(alturas)) if i != k and alturas[i][0].distance(mid) < 5e-3]
                    if viz and max(viz) > alt(mid.x, mid.y):
                        continue
                w = beira[0] + (beira[1] - beira[0]) * _h(mid.x, mid.y, 3)
                livre.append(shapely.LineString([a, b]).buffer(w, cap_style="square", join_style="mitre"))
                if de_fora:
                    arestas.append((np.array(a), np.array(b), topo(*a), topo(*b)))
        # 2 cm para dentro de tudo: o corte nunca encosta à face da zona vizinha (arestas partilhadas por quatro faces)
        mio = gd.buffer(-0.02, join_style="mitre").difference(shapely.union_all(livre)).buffer(-0.05).buffer(0.05, join_style="mitre")
        for q in shapely.get_parts(mio):
            if q.geom_type != "Polygon" or q.area < 0.15:
                continue
            q = shapely.set_precision(q.simplify(0.02), 1e-5)
            for q in shapely.get_parts(q):
                if q.geom_type != "Polygon" or q.area < 0.15:
                    continue
                q = densificar(q, 1.2)
                cortes.append(prisma(q, lambda x, y, alt=alt: alt(x, y) - rebaixo + 0.02 * (2 * _h(x, y, 5) - 1), 500.0))
                miolos.append(q)
    if pe is not None:
        for a, b, za, zb_ in arestas:
            fa, fb = pe(a, za - zb), pe(b, zb_ - zb)
            if np.linalg.norm(fa) < 1e-3 and np.linalg.norm(fb) < 1e-3:
                continue
            pecas.append(casco([(*a, za), (*b, zb_), (*a, zb), (*b, zb), (*(a + fa), zb), (*(b + fb), zb)]))
    s = uniao(pecas)
    if cortes:
        s = s - uniao(cortes)
    esc = []
    if com_escadas:
        ms, esc = escadas(info, pol)
        if ms:
            s = s + uniao(ms)

    def cota_topo(x, y):
        p = shapely.Point(x, y)
        gd, alt = min(alturas, key=lambda g: g[0].distance(p))
        return alt(x, y)
    return {"solido": s, "miolos": miolos, "zonas": info, "arestas": arestas, "escadas": esc, "cota": cota_topo}


def malha(s):
    """Vértices e triângulos do sólido, já com os vértices a menos de 2 mm fundidos."""
    m = s.to_mesh64()
    return np.array(m.vert_properties)[:, :3], np.array(m.tri_verts).astype(int)


def estado(V, F, casas=4):
    """Arestas abertas e com mais de duas faces, depois de fundir vértices iguais."""
    _, inv = np.unique(np.round(V, casas), axis=0, return_inverse=True)
    f = inv.reshape(-1)[F]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    _, n = np.unique(e, axis=0, return_counts=True)
    return {"faces": len(f), "abertas": int((n == 1).sum()), "mais_de_duas": int((n > 2).sum())}


def limpar(s, casas=3, voltas=8):
    """Tira as arestas onde o sólido se toca a si próprio (quatro faces numa aresta): enche cada uma com um prisma de
    4 cm, que solda os dois lados."""
    for _ in range(voltas):
        V, F = malha(s)
        _, prim, inv = np.unique(np.round(V, casas), axis=0, return_index=True, return_inverse=True)
        f = inv.reshape(-1)[F]
        f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
        e = np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
        u, n = np.unique(e, axis=0, return_counts=True)
        maus = u[n != 2]
        if not len(maus):
            break
        soldas = []
        for a, b in maus:
            p, q = V[prim[a]], V[prim[b]]
            d = (q - p) / max(np.linalg.norm(q - p), 1e-9)
            c1 = np.cross(d, [0.31, 0.52, 0.79])
            c1 /= np.linalg.norm(c1)
            c2 = np.cross(d, c1)
            r = 0.02
            soldas.append(casco([x + d * k + c1 * r * i + c2 * r * j for x, k in ((p, -0.013), (q, 0.013)) for i in (-1, 1) for j in (-1, 1)]))
        s = s + uniao(soldas)
    return s


def fundir(V, F, casas=3):
    """Vértices iguais (ao milímetro) fundidos e sem triângulos degenerados."""
    _, prim, inv = np.unique(np.round(V, casas), axis=0, return_index=True, return_inverse=True)
    f = inv.reshape(-1)[F]
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])]
    # barbatanas: dois triângulos com os mesmos três vértices (lascas com menos de 1 mm de espessura) saem os dois
    _, ip, n = np.unique(np.sort(f, 1), axis=0, return_inverse=True, return_counts=True)
    f = f[n[ip.reshape(-1)] == 1]
    return np.round(V[prim], casas), f                      # coordenadas arredondadas: quem fundir outra vez dá o mesmo


def sem_vazios(V, F):
    """Tira as cascas viradas para dentro (vazios fechados que a união deixa no meio do muro) e as lascas sem volume."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    E = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    _, c = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(len(V), len(V))), directed=False)
    cf = c[F[:, 0]]
    T = V[F] - V.mean(0)
    vol = np.bincount(cf, weights=np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])) / 6, minlength=c.max() + 1)
    return F[vol[cf] > 1e-4]
