"""Base redonda e chão (G02, G15, G21, L05): o relevo é a nuvem de pontos (MDT de 50 cm), acertado ponto a ponto.

`relevo(x, y)` dá a cota do chão em qualquer ponto: o campo liso de campo.py (com as muralhas como barreiras), as edições das
peças (túneis, calçadas, água) e o fundo dos rasgos das canhoneiras. A malha usa a grelha para decidir onde ser densa e recebe no
fim a cota exata, sem dentes de 50 cm."""
import json
from pathlib import Path

import bpy
import numpy as np
import shapely
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from kit import chao, chao_blender

from . import acabamento, base as b, campo, casamatas, portas
from .base import K

DADOS = Path(__file__).resolve().parents[1] / "dados"
CENTRO, RAIO = (-4.0, 0.0), 440.0
CONTORNO = shapely.Point(CENTRO).buffer(RAIO, quad_segs=120)
PALETA = {"asfalto": {"cor": (0.75, 0.725, 0.685)}, "calcada": {"cor": (0.70, 0.67, 0.615), "metros": 2.0}, "lajeado": {"cor": (0.66, 0.645, 0.61)}, "saibro": {"cor": (0.77, 0.72, 0.62)},
          "balastro": {"cor": (0.46, 0.43, 0.40), "metros": 5.0}, "agua": {"cor": (0.23, 0.33, 0.36)}}
LAJES = ("terraco", "plataforma", "passeio", "patio", "patio_faixa", "patio_cubos")        # lajes com a UV ao longo da obra (acabamento.lajes)
NATURAIS = ("terra", "relva", "erva", "mato", "canhoneira0", "canhoneira1", "faixa")
F = {}


def _juntar():
    from .escarpas import FAIXAS
    c = lambda k: np.concatenate([d[k] for d in FAIXAS])  # noqa: E731
    F.update({k: c(k) for k in ("xy", "nr", "a", "pf", "topo", "pe", "oc", "fim", "gp", "liso")})
    F["muro"] = np.concatenate([np.full(len(d["xy"]), bool(d.get("muro"))) for d in FAIXAS])
    F["arv"] = cKDTree(F["xy"])
    # numa ponta solta com muito desnível (mais de 5 m) o pé alisado acaba antes dela: aí a terra dá a volta em talude
    n0 = np.cumsum([0] + [len(d["xy"]) for d in FAIXAS])
    for i, d in enumerate(FAIXAS):
        outros = cKDTree(np.delete(F["xy"], np.s_[n0[i]:n0[i + 1]], 0))
        for j in (0, -1):
            solta = float(outros.query(d["xy"][j])[0]) > 1.9
            R = float(np.clip(d["topo"][j] - d["pe"][j] - 5.0, 0, 6)) if solta else 0.0
            F["liso"][n0[i]:n0[i + 1]] &= np.abs(d["s"] - d["s"][j]) >= R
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


def relevo(x, y):
    """Cota do chão em qualquer ponto: o campo liso (campo.py), as peças que mandam (soleiras, tabuleiros, água) e o fundo dos
    rasgos das canhoneiras."""
    from . import canhoneiras
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    z = campo.cota(x, y)
    for f in b.EDICOES:
        z = f(x, y, z)
    # junto à capa a terra nunca passa da cota dela
    k, d, ok = faixa(x, y, 2.5)
    den = ok & ~F["muro"][k] & (d < F["a"][k] - 0.3) & (d > F["a"][k] - 2.0)
    z = np.where(den, np.minimum(z, F["topo"][k] - 0.05 + 0.55 * np.maximum(F["oc"][k] - d, 0)), z)
    # e onde quase lá chega sobe à face dela no último palmo: sem rego entre a capa e a terra
    t, dd = F["topo"][k] - 0.03, np.maximum(F["oc"][k] - d, 0)
    lim = np.where(cKDTree([p.o for p in canhoneiras.PECAS]).query(np.column_stack([x, y]))[0] < 14, 0.9, 0.45)      # nos merlões; as ruas têm peito
    z = np.where(den & (z > t - lim) & (z < t), z + (t - z) * np.clip(1 - dd / np.maximum(0.9, 1.5 * (t - z)), 0, 1), z)
    return canhoneiras.rasgar(x, y, z)


def pontos_escarpas():
    """Nós da malha ao longo das barreiras, dos dois lados."""
    P = []
    for q in campo.BARREIRAS:
        i, o = q["dentro"], q["fora"]
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(i, axis=0), axis=1))])
        ss = np.arange(0.5, s[-1], 1.2)
        f = lambda v: np.column_stack([np.interp(ss, s, v[:, 0]), np.interp(ss, s, v[:, 1])])  # noqa: E731,B023
        a, c = f(i), f(o)
        n = a - c
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
        P += [a + n * t for t in (0.7, 1.6, 2.8)] + [c - n * t for t in (0.7, 1.7)]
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
    K.MEDIDAS["caminho_coberto_m"] = round(sum(map(len, P)) * 0.5)


CRISTAS, REMATES = [], []


def linhas_caminho():
    """O remate de pedra clara da crista da esplanada (drone NNO): murete em ziguezague de 0,5 m que segura o degrau do
    caminho coberto. A linha e as cotas são as da nuvem; só se faz onde o degrau existe e fora das estradas e das obras."""
    from .escarpas import FAIXAS
    vias = chao.ler(DADOS / "chao.json")
    vias = shapely.union_all([vias[k] for k in ("asfalto", "calcada", "saibro") if k in vias]).buffer(0.6)
    esc = cKDTree(np.vstack([d["xy"] for d in FAIXAS]))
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
        cam, cri = np.minimum(K.cota(*(q + 1.0 * dr).T), zk[k] + 0.2), np.maximum(K.cota(*(q - 0.6 * dr).T), zc[k])
        livre = lambda: (esc.query(q)[0] > 1.6) & ~shapely.contains_xy(vias, *q.T)  # noqa: E731,B023
        bom = (cri - cam > 0.22) & (cri - cam < 1.8) & livre() & shapely.contains_xy(CONTORNO.buffer(-2), *q.T)
        bom = ndi.binary_opening(ndi.binary_closing(bom, iterations=2) & livre(), iterations=2)
        g, ng = ndi.label(bom)
        for j in range(1, ng + 1):
            r = np.nonzero(g == j)[0]
            if len(r) < 4:
                continue
            REMATES.append((q[r], zc[k][r], zk[k][r]))
            campo.barreira("caminho", K.desvio(q[r], 0.05), K.desvio(q[r], -0.14), K.desvio(q[r], -0.32))
    P = np.vstack([K.densificar(q, 0.5) for q, *_ in REMATES])
    return dict(arv=cKDTree(P))


def degrau(x, y, z):
    """As cotas lidas da crista e do caminho, a menos de 1,6 m do remate."""
    z = z.copy()
    for q, zc, zk in REMATES:
        i = np.nonzero((np.abs(x - q[:, 0].mean()) < np.ptp(q[:, 0]) / 2 + 3) & (np.abs(y - q[:, 1].mean()) < np.ptp(q[:, 1]) / 2 + 3))[0]
        if not len(i):
            continue
        d, k = cKDTree(q).query(np.column_stack([x[i], y[i]]), distance_upper_bound=1.7)
        m = np.isfinite(d)
        i, k = i[m], k[m]
        t = np.gradient(q, axis=0)
        t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
        w = (x[i] - q[k, 0]) * t[k, 1] - (y[i] - q[k, 1]) * t[k, 0]          # > 0: lado do caminho
        zi = z[i]
        zi = np.where((w <= -0.1) & (w > -1.0) & (np.abs(zi - zc[k]) < 1.2), np.maximum(zi, zc[k]), zi)
        z[i] = np.where((w > 0.3) & (w < 1.6) & (np.abs(zi - zk[k]) < 1.5), np.minimum(zi, zk[k]), zi)
    return z


def guarda_caminho():
    from .escarpas import varrer
    m, tot = K.Malha(), 0.0
    for q, zc, zk in REMATES:
        cam, cri = relevo(*K.desvio(q, -0.9).T), relevo(*K.desvio(q, 0.4).T)
        tp = ndi.uniform_filter1d(cri + 0.10, 3, mode="nearest")
        varrer(m, q, [(0.40, np.minimum(cam, tp - 0.1) - 0.45), (0.40, tp), (-0.12, tp), (-0.12, np.minimum(cri, tp) - 0.5)], [b.SOL, b.CAP, b.CAP])
        tot += float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum())
    if m.f:
        b.objeto(m, "Caminho_coberto", "escarpas", "Muralhas")
    K.MEDIDAS["guarda_caminho_m"] = round(tot)
    print("  remate do caminho coberto:", round(tot), "m")


def limar(V, F, n=160):
    """Última lima, nó a nó: nas arestas do chão à vista (sem as escondidas na grossura dos muros) o declive não passa de 43° a menos de 12 m
    das obras e de 46° nas encostas naturais;
    o que sobra reparte-se pelos dois nós. As cotas impostas (soleiras, adros, plataformas) não mexem."""
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    L = np.linalg.norm(V[E[:, 0], :2] - V[E[:, 1], :2], axis=1)
    fixo = np.zeros(len(V), bool)
    fixo[np.unique(shapely.STRtree(b.FIXOS).query(shapely.points(V[:, :2]), predicate="intersects")[0])] = True
    longe = ~np.isfinite(campo.C["arv"].query(V[:, :2], distance_upper_bound=12.0)[0])
    m = np.where(longe[E].any(1), 1.05, 0.93)
    z, z0 = V[:, 2].copy(), V[:, 2]
    pa, pb = np.where(fixo[E[:, 0]], 0.0, 1.0), np.where(fixo[E[:, 1]], 0.0, 1.0)
    soma = np.maximum(pa + pb, 1e-9)
    # e nas faces estreitas o mesmo para o nó contra o pé dele na aresta comprida
    T = V[F][:, :, :2]
    La = np.linalg.norm(np.roll(T, -2, 1) - np.roll(T, -1, 1), axis=2)
    i, j = np.arange(len(F)), La.argmax(1)
    q, a, c_ = F[i, j], F[i, (j + 1) % 3], F[i, (j + 2) % 3]
    Lc = np.maximum(La[i, j], 1e-9)
    t = np.clip(((V[q, :2] - V[a, :2]) * (V[c_, :2] - V[a, :2])).sum(1) / Lc ** 2, 0, 1)
    dp = np.linalg.norm(V[q, :2] - V[a, :2] - (V[c_, :2] - V[a, :2]) * t[:, None], axis=1)
    mf = np.where(longe[F].any(1), 1.2, 1.0)
    pq, pp = np.where(fixo[q], 0.0, 1.0), np.where(fixo[a] | fixo[c_], 0.0, 1.0)
    for _ in range(n):
        d = z[E[:, 0]] - z[E[:, 1]]
        ex = np.sign(d) * np.maximum(np.abs(d) - m * L - 0.01, 0) * (pa + pb > 0)
        k = np.nonzero(ex)[0]
        if not len(k):
            break
        s, c = np.zeros(len(V)), np.zeros(len(V))
        np.add.at(s, E[k, 0], -ex[k] * pa[k] / soma[k]), np.add.at(s, E[k, 1], ex[k] * pb[k] / soma[k])
        np.add.at(c, E[k, 0], 1), np.add.at(c, E[k, 1], 1)
        d = z[q] - z[a] * (1 - t) - z[c_] * t
        ex = np.sign(d) * np.maximum(np.abs(d) - mf * dp - 0.02, 0) * (pq + pp > 0)
        k2 = np.nonzero(ex)[0]
        w = ex[k2] / np.maximum(pq[k2] + pp[k2], 1e-9)
        for no, val in ((q, -w * pq[k2]), (a, w * pp[k2]), (c_, w * pp[k2])):
            np.add.at(s, no[k2], val), np.add.at(c, no[k2], 1)
        z += s / np.maximum(c, 1)
    # as poucas faces pequenas que ficam a pique (nós presos de um lado, livres do outro) deitam-se para a média delas
    ar = np.abs((T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1]) - (T[:, 1, 1] - T[:, 0, 1]) * (T[:, 2, 0] - T[:, 0, 0]))
    for _ in range(25):
        q3 = np.column_stack([V[:, :2], z])[F]
        nz = np.linalg.norm(np.cross(q3[:, 1] - q3[:, 0], q3[:, 2] - q3[:, 0]), axis=1)
        k3 = np.nonzero((ar < 0.55 * nz) & (nz < 3.0) & (np.ptp(q3[:, :, 2], axis=1) > 0.1) & ~longe[F].any(1))[0]
        if not len(k3):
            break
        s, c = np.zeros(len(V)), np.zeros(len(V))
        dz = (q3[k3, :, 2].mean(1)[:, None] - q3[k3, :, 2]) * 0.35 * ~fixo[F[k3]]
        np.add.at(s, F[k3], dz), np.add.at(c, F[k3], 1)
        z += s / np.maximum(c, 1)
    print(f"  lima: {(np.abs(z - z0) > 0.01).sum()} nós mexidos, {(np.abs(z - z0) > 0.3).sum()} mais de 0,3 m; máx. {np.abs(z - z0).max():.2f} m; arestas ainda a mais: {len(k)}")
    return np.column_stack([V[:, :2], z])


def sem_lascas(pecas):
    """Triângulos sem área em planta (três nós quase em linha, com cotas diferentes) liam-se como dentes a pique. Troca-se a aresta
    comprida: o triângulo do outro lado dela passa a dois, com o nó do meio; na orla da base a lasca só sai."""
    ks = list(pecas)
    V = np.vstack([pecas[k][0] for k in ks])
    n0 = np.cumsum([0] + [len(pecas[k][0]) for k in ks])
    F = np.vstack([pecas[k][1] + n for k, n in zip(ks, n0)])
    cl = np.concatenate([np.full(len(pecas[k][1]), i) for i, k in enumerate(ks)])
    _, pri, inv = np.unique(np.round(V[:, :2] * 500).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    V, F, tot = V[pri], inv.ravel()[F], 0
    for _ in range(6):
        T = V[F][:, :, :2]
        L = np.linalg.norm(np.roll(T, -2, 1) - np.roll(T, -1, 1), axis=2)            # aresta oposta a cada vértice
        ar = np.abs((T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1]) - (T[:, 1, 1] - T[:, 0, 1]) * (T[:, 2, 0] - T[:, 0, 0]))
        m = L.argmax(1)
        i = np.arange(len(F))
        alt = ar / np.maximum(L[i, m], 1e-9)                                       # altura em planta
        lasca = (alt < 0.04) & (np.ptp(V[F][:, :, 2], axis=1) > np.maximum(1.5 * alt, 0.02))
        k = np.nonzero(lasca)[0]
        if not len(k):
            break
        ares = {}
        for f in np.unique(np.concatenate([np.nonzero(np.isin(F, F[k]).sum(1) >= 2)[0]])):
            for a, c in ((0, 1), (1, 2), (2, 0)):
                ares.setdefault((min(F[f, a], F[f, c]), max(F[f, a], F[f, c])), []).append(int(f))
        fora, novos, usados = [], [], set()
        for f in k:
            q, a, c = F[f, m[f]], F[f, (m[f] + 1) % 3], F[f, (m[f] + 2) % 3]
            viz = [g for g in ares.get((min(a, c), max(a, c)), []) if g != f]
            if f in usados or (viz and viz[0] in usados):
                continue
            if not viz:
                if np.hypot(*(V[F[f], :2] - CENTRO).T).min() > RAIO - 0.6:
                    fora.append(f), usados.add(f)
                continue
            g = viz[0]
            t = list(F[g])
            novos += [([q if v == a else v for v in t], cl[g]), ([q if v == c else v for v in t], cl[g])]
            fora += [f, g]
            usados |= {f, g}
        if not fora:
            break
        tot += len(fora)
        fica = np.ones(len(F), bool)
        fica[fora] = False
        F, cl = F[fica], cl[fica]
        if novos:
            F, cl = np.vstack([F, [t for t, _ in novos]]), np.concatenate([cl, [c for _, c in novos]])
        F_ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
        F, cl = F[F_ok], cl[F_ok]
    # a troca pode deixar um triângulo mínimo virado para baixo, que se via como um rasgo preto
    T = V[F][:, :, :2]
    neg = (T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1]) - (T[:, 1, 1] - T[:, 0, 1]) * (T[:, 2, 0] - T[:, 0, 0]) < 0
    F[neg] = F[neg][:, ::-1]
    print("  lascas do chão desfeitas:", tot, "triângulos virados:", int(neg.sum()))
    V = limar(V, F[~np.isin(cl, [i for i, k in enumerate(ks) if k.startswith(("faixa", "canhoneira"))])])
    out = {}
    for i, k in enumerate(ks):
        f = F[cl == i]
        if len(f):
            u, inv = np.unique(f, return_inverse=True)
            out[k] = (V[u], inv.reshape(-1, 3))
    return out


def construir():
    from . import canhoneiras
    from .guaritas import LISTA
    _juntar()
    canhoneiras.fins()
    coroas = linhas_caminho()
    campo.ligar()
    tiras = campo.tiras()
    casamatas.assentar(tiras)
    campo.calcular(ZB, lambda x, y: faixa(x, y), F, [degrau] + b.EDICOES, b.FIXOS,
                   dict(corte=canhoneiras.no_rasgo, plataforma=canhoneiras.plataformas, subir=canhoneiras.subir, coroa=portas.fechos),
                   [[g["x"], g["y"]] for g in LISTA], coroas, acabamento.CACHE)
    canhoneiras.retas()
    b.CHAO.append(("faixa", tiras))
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
    perto = campo.C["arv"].query(np.column_stack([X.ravel(), Y.ravel()]), distance_upper_bound=11)[0].reshape(X.shape) < 11
    fino = chao.pontos_quadtree(K.LXS, K.LYS, Z, tol=0.07, nivel_max=3, dentro=perto, alisar=0)
    tiras = tiras.buffer(0.02)
    pts = np.vstack([pts, fino])
    shapely.prepare(tiras)
    pts = pts[~shapely.contains_xy(tiras, *pts.T)]
    pecas = chao.malhas_adaptativas(classes, K.LXS, K.LYS, Z, dominio, tol=0.40 if K.RASCUNHO else 0.28, nivel_max=5, segmento=2.0, pontos_extra=pts)
    for V, _ in pecas.values():
        V[:, 2] = relevo(V[:, 0], V[:, 1])
    pecas = sem_lascas(pecas)
    for f in b.ENCOSTAR:
        pecas = {k: (f(V), t) for k, (V, t) in pecas.items()}
    K.ZTER[:] = [Z]
    pav = {k: v for k, v in pecas.items() if k not in NATURAIS + LAJES}
    acabamento.lajes({k: pecas[k] for k in LAJES if k in pecas})
    obs = chao_blender.objetos(pav, pai=K.GRUPOS["Terreno"], paleta=PALETA)
    for n, o in obs.items():
        if n in ("asfalto", "calcada", "lajeado", "saibro", "balastro"):
            o["elemento"] = "caminhos"
    nat = [k for k in NATURAIS if k in pecas]
    acabamento.solo_natural([pecas[k] for k in nat], {i for i, k in enumerate(nat) if k.startswith(("canhoneira", "faixa"))}, [i for i, k in enumerate(nat) if k == "terra"])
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
