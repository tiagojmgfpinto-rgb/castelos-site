"""O relevo da volta 2 (G16, G21): um só campo de cotas, liso, com as muralhas como barreiras.

A 0.8 da volta 1 somava ao MDT regras locais (o chão a mergulhar debaixo do maciço, faixas de terra cosidas, rampas dos cortes):
onde duas regras se encontravam ficavam bicos, lâminas e fossos triangulares. Aqui:

1. cada pano, guarda ou remate do caminho coberto é uma BARREIRA: uma linha a meio da grossura da capa. A vizinhança de uma
   célula nunca passa por cima dela, por isso o lado da praça e o lado do fosso são duas superfícies independentes;
2. o MDT junto às faces (onde os 50 cm misturam o alto e o pé), nos rasgos das canhoneiras e debaixo das guaritas não conta: enche-se
   a partir do terreno são do mesmo lado, ao longo do pano;
3. os merlões sobem à cota da crista, o campo alisa-se e nenhum declive junto às obras passa de c. 40° (limite por relaxação: metade
   sobe, metade desce);
4. junto à capa a terra nunca passa da cota dela e sobe suavemente para dentro (perfil: capa, subida suave, topo, descida).

Na malha, cada barreira é uma tira (`faixa`) entre duas arestas obrigatórias escondidas na grossura da capa: a de dentro com a
cota da praça, a de fora com a do fosso. Os rasgos têm as suas arestas dentro da grossura dos muros."""
import hashlib

import numpy as np
import shapely
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from . import base as b
from .base import K

BARREIRAS = []             # dict(id, dentro, meio, fora): polilinhas com os mesmos nós
C = {}                     # o campo calculado
TAN = 0.33                 # desnível máximo entre células de 0,5 m junto às obras (33° no eixo, 43° na diagonal)


def barreira(eid, dentro, meio, fora):
    BARREIRAS.append(dict(id=eid, dentro=np.asarray(dentro, float), meio=np.asarray(meio, float), fora=np.asarray(fora, float)))


LIGACOES = []              # (ponta, encontro): troços curtos de muro que fecham as fendas entre panos (escarpas.remates)


def _ligar_pontas(linhas, dmax=1.8):
    """Prolonga as pontas soltas até à barreira mais próxima: por uma fenda de palmo entre dois panos o campo não passa."""
    out = []
    arv = shapely.STRtree([shapely.LineString(q) for q in linhas])
    for i, q in enumerate(linhas):
        dm = 3.4 if BARREIRAS[i]["id"][:4] in ("coro", "meio", "reve", "e015") else dmax      # as guardas acabam na face, em talude
        for p, v in ((q[0], q[1]), (q[-1], q[-2])):
            pt = shapely.Point(p)
            c = [(float(arv.geometries[j].distance(pt)), j) for j in arv.query(pt.buffer(dm)) if j != i]
            c = [x for x in c if x[0] < dm]
            if c:
                d, j = min(c)
                if d > 1e-3:
                    s = shapely.shortest_line(pt, arv.geometries[j])
                    a, e = np.array(s.coords)
                    out.append(np.array([a, e + (e - a) / max(d, 1e-9) * 0.02]))
                    if d > 0.12:
                        LIGACOES.append((a, e))
    return out


def ligar():
    """As ligações passam a barreiras com grossura (o degrau do chão esconde-se no remate de alvenaria). Corre antes das tiras."""
    linhas = [q["meio"] for q in BARREIRAS]
    LIGACOES.clear()
    _ligar_pontas(linhas)
    # na Gaviarra o flanco da porta (e015) toca primeiro no muro do caminho; falta fechá-lo contra a cortina (e004), senão a
    # bateria escorre para o caminho fundo e destapa o túnel
    q = {x["id"]: x["meio"] for x in BARREIRAS}
    p = shapely.Point(q["e015"][0])
    LIGACOES.append((q["e015"][0], np.array(shapely.shortest_line(p, shapely.LineString(q["e004"])).coords[1])))
    for a, e in LIGACOES:
        u = (e - a) / np.linalg.norm(e - a)
        L = np.array([a - u * 0.25, (a + e) / 2, e + u * 0.15])
        barreira("liga", *(K.desvio(L, x) for x in (0.18, 0.0, -0.18)))


def _cortes(segs, xs, ys):
    """Ligações da grelha cortadas pelos segmentos: (horizontais [ny, nx-1], verticais [ny-1, nx])."""
    h = xs[1] - xs[0]
    H, V = np.zeros((len(ys), len(xs) - 1), bool), np.zeros((len(ys) - 1, len(xs)), bool)
    for (x0, y0), (x1, y1) in segs:
        a, c = sorted((y0, y1))
        r = np.arange(int(np.ceil((a - ys[0]) / h)), int(np.floor((c - ys[0]) / h)) + 1)
        if len(r) and y1 != y0:
            x = x0 + (x1 - x0) * (ys[0] + r * h - y0) / (y1 - y0)
            H[r, np.floor((x - xs[0]) / h).astype(int)] = True
        a, c = sorted((x0, x1))
        k = np.arange(int(np.ceil((a - xs[0]) / h)), int(np.floor((c - xs[0]) / h)) + 1)
        if len(k) and x1 != x0:
            y = y0 + (y1 - y0) * (xs[0] + k * h - x0) / (x1 - x0)
            V[np.floor((y - ys[0]) / h).astype(int), k] = True
    return H, V


def _vizinhos(Z, lh, lv, peso):
    """(soma pesada, soma dos pesos) dos quatro vizinhos por ligações abertas."""
    s, w = np.zeros_like(Z), np.zeros_like(Z)
    P = Z * peso
    s[:, :-1] += P[:, 1:] * lh
    w[:, :-1] += peso[:, 1:] * lh
    s[:, 1:] += P[:, :-1] * lh
    w[:, 1:] += peso[:, :-1] * lh
    s[:-1] += P[1:] * lv
    w[:-1] += peso[1:] * lv
    s[1:] += P[:-1] * lv
    w[1:] += peso[:-1] * lv
    return s, w


def _cone(Z, lh, lv, Mh, Mv, sinal):
    """Envolvente de declive limitado: a menor (sinal = 1) função acima da qual nada sobe mais depressa do que M, a partir de Z
    (min sobre q de Z(q) + distância x declive); com sinal = -1, a de baixo."""
    U = Z * sinal
    for _ in range(400):
        N = U.copy()
        np.minimum(N[:, :-1], np.where(lh, U[:, 1:] + Mh, np.inf), out=N[:, :-1])
        np.minimum(N[:, 1:], np.where(lh, U[:, :-1] + Mh, np.inf), out=N[:, 1:])
        np.minimum(N[:-1], np.where(lv, U[1:] + Mv, np.inf), out=N[:-1])
        np.minimum(N[1:], np.where(lv, U[:-1] + Mv, np.inf), out=N[1:])
        with np.errstate(invalid="ignore"):
            mx = np.nanmax(np.where(np.isfinite(U) & np.isfinite(N), U - N, 0))
        if mx < 1e-3 and np.isfinite(N).sum() == np.isfinite(U).sum():
            break
        U = N
    return U * sinal


def _limitar(Z, lh, lv, Mh, Mv, cb, cc):
    """A média das duas envolventes de declive limitado, dentro dos cones das cotas impostas (cb, cc): metade desce, metade sobe."""
    Z = np.clip(Z, np.minimum(cb, cc), cc)
    return (_cone(Z, lh, lv, Mh, Mv, 1) + _cone(Z, lh, lv, Mh, Mv, -1)) / 2


def _alisar(Z, lh, lv, w, livre, n):
    um = np.ones_like(Z)
    for _ in range(n):
        s, p = _vizinhos(Z, lh, lv, um)
        Z += (s / np.maximum(p, 1e-6) - Z) * np.where(p > 0, 0.6, 0) * w * livre
    return Z


def calcular(MDT, faixa, F, edicoes, fixos, merloes, guaritas, coroas, caches):
    """Enche C: Z (grelha), linhas das barreiras e a árvore delas. `faixa(x, y)` dá a escarpa mais próxima e o afastamento."""
    xs, ys = K.LXS, K.LYS
    linhas = [q["meio"] for q in BARREIRAS]
    linhas += [np.array(q) for q in _ligar_pontas([q["meio"] for q in BARREIRAS if q["id"] != "liga"])] if not LIGACOES else []
    segs = np.concatenate([np.stack([q[:-1], q[1:]], 1) for q in linhas])
    segs = segs[np.linalg.norm(segs[:, 1] - segs[:, 0], axis=1) > 1e-6]
    C["segs"] = shapely.STRtree(shapely.linestrings(segs))
    dens = np.vstack([K.densificar(np.asarray(q), 0.25) for q in linhas])
    C["arv"] = cKDTree(dens)
    X, Y = np.meshgrid(xs, ys)
    x, y = X.ravel(), Y.ravel()
    Z0 = np.asarray(MDT, float).ravel().copy()
    k, d, ok = faixa(x, y)
    a, pf, topo, pe, oc, muro = (F[c][k] for c in ("a", "pf", "topo", "pe", "oc", "muro"))
    # onde o MDT não presta: a face espalhada, de um lado e do outro
    mau = ok & np.where(muro, (d > -0.9) & (d < pf + 1.4), (d > a - 1.0) & (d < pf + 0.8))
    Z0 = np.where(ok & ~muro & (d > a) & (d < pf + 5), np.minimum(Z0, pe + 0.1 + 0.5 * np.maximum(d - pf - 0.5, 0)), Z0)
    q = np.column_stack([x, y])
    mau |= cKDTree(guaritas).query(q, distance_upper_bound=1.5)[0] < 1.5
    dc, kc = coroas["arv"].query(q, distance_upper_bound=0.45) if coroas else (np.full(len(x), np.inf), None)
    mau |= dc < 0.45
    tr = merloes["corte"](x, y)
    mau |= tr
    # o mesmo para os outros panos ali à volta: na ponta cosida de um pano, uma célula do alto do vizinho semeava o fosso
    fr = np.nonzero(~F["muro"])[0]
    dd, kk = cKDTree(F["xy"][fr]).query(q, k=24, distance_upper_bound=3.2)
    i, j = np.nonzero(np.isfinite(dd))
    kk = fr[kk[i, j]]
    v = q[i] - F["xy"][kk]
    dn = np.einsum("ij,ij->i", v, F["nr"][kk])
    tn = np.abs(-v[:, 0] * F["nr"][kk, 1] + v[:, 1] * F["nr"][kk, 0])
    mau[i[(tn < 0.3) & (dn > F["a"][kk] - 0.9) & (dn < F["pf"][kk] + 0.7)]] = True
    # o pé de cada pano: da face (por baixo do talude) até 1,5 m à frente, à cota lisa da nuvem (escarpas.pe_nuvem)
    perto_outro = np.zeros(len(x), bool)
    perto_outro[i[(F["id"][kk] != F["id"][k[i]]) & (dd[i, j] < 1.2)]] = True
    pe_liso = ok & F["liso"][k] & (d > a + 0.03) & (d < pf + 1.5) & ~perto_outro & (dc > 1.0)        # também por baixo da boca dos rasgos, que passa a face
    zf = Z0
    for f in edicoes:
        zf = f(x, y, zf)
    fx = np.zeros(len(x), bool)
    arvf = shapely.STRtree(fixos)
    fx[np.unique(arvf.query(shapely.points(q), predicate="intersects")[0])] = True
    zp, mp = merloes["plataforma"](x, y)
    mp &= ~(ok & (d > a - 0.9)) & ~fx
    zf = np.where(mp, zp, zf)
    fx |= mp
    pe_liso &= ~fx
    # só do lado de fora: sem barreira entre a célula e a frente do pano (nos cunhais o sinal do afastamento engana)
    j = np.nonzero(pe_liso)[0]
    fr = F["xy"][k[j]] + F["nr"][k[j]] * (pf[j] + 1.0)[:, None]
    pe_liso[j[np.unique(C["segs"].query(shapely.linestrings(np.stack([q[j], fr], 1)), predicate="intersects")[0])]] = False
    pe_liso[pe_liso] = shapely.distance(shapely.union_all(fixos), shapely.points(q[pe_liso])) > 1.2
    zf = np.where(pe_liso, pe + F["gp"][k] * np.maximum(d - pf - 1.2, -0.5), zf)
    # onde duas obras se encontram a cotas diferentes, os dois pés cedem a meio (declive máximo entre eles e as cotas impostas)
    sh = MDT.shape
    so = (pe_liso | fx).reshape(sh)
    M1 = np.float32(0.8 * TAN)
    env = [_cone(np.where(so, zf.reshape(sh), s_ * 1e6).astype(np.float32), ~_h, ~_v, M1, M1, s_) for s_ in (1, -1) for _h, _v in [_cortes(segs, xs, ys)]]
    zf = np.where(pe_liso, ((env[0] + env[1]) / 2).ravel(), zf)
    fx |= pe_liso
    print("  campo: células do pé dos panos:", int(pe_liso.sum()))
    mau &= ~fx
    sh = MDT.shape
    chave = hashlib.md5(b"".join(np.ascontiguousarray(v).tobytes() for v in (zf, mau, fx, segs, topo)) + open(__file__, "rb").read()).hexdigest()[:16]
    caches.mkdir(parents=True, exist_ok=True)
    fc = caches / f"campo-{chave}.npz"
    lh, lv = (~v for v in _cortes(segs, xs, ys))
    C["lh"], C["lv"] = lh, lv
    if fc.exists():
        C["Z"] = np.load(fc)["Z"].astype(float)
        return
    np.savez(caches / "campo-ver.npz", segs=segs, fx=fx.reshape(sh), mau=mau.reshape(sh))
    lh, lv = lh.astype(np.float32), lv.astype(np.float32)
    Z, bom, fx = zf.reshape(sh).astype(np.float32), (~mau).reshape(sh), fx.reshape(sh)
    # encher: em ondas a partir das células sãs do mesmo lado, depois a membrana (Laplace) só nas cheias
    P = bom.astype(np.float32)
    Z = np.where(bom, Z, 0).astype(np.float32)
    for _ in range(60):
        s, w = _vizinhos(Z, lh, lv, P)
        novo = (P == 0) & (w > 0)
        if not novo.any():
            break
        Z[novo] = s[novo] / w[novo]
        P[novo] = 1
    print("  campo: células sem terreno do mesmo lado:", int((P == 0).sum()))
    Z = np.where(P == 0, zf.reshape(sh), Z).astype(np.float32)
    Z = _alisar(Z, lh, lv, np.float32(1.6), (~bom).astype(np.float32), 80)
    # os merlões à cota da crista
    Z = merloes["subir"](x, y, Z.ravel().astype(float)).reshape(sh).astype(np.float32)
    Z = np.where(pe_liso.reshape(sh), zf.reshape(sh), Z).astype(np.float32)
    teto = np.where(ok & ~muro & (d < a - 0.2) & (d > a - 1.7), topo - 0.05 + 0.6 * np.maximum(oc - d, 0), np.inf).reshape(sh)
    ch = merloes["coroa"](x, y).reshape(sh)              # chão por cima do fecho dos túneis
    teto = np.maximum(teto, ch).astype(np.float32)
    dist = C["arv"].query(q, distance_upper_bound=20)[0].reshape(sh)
    perto = np.clip((13 - dist) / 4, 0, 1)
    lim = np.where(perto > 0, TAN + (1 - perto) * 0.2, TAN + 0.2).astype(np.float32)
    Mh, Mv = np.maximum(lim[:, 1:], lim[:, :-1]), np.maximum(lim[1:], lim[:-1])
    livre = (~fx).astype(np.float32)
    w = (0.35 + 0.65 * perto).astype(np.float32)
    # cones das cotas impostas: nada sobe nem desce delas mais depressa do que o declive máximo
    cc = _cone(np.where(fx, Z, teto).astype(np.float32), lh > 0, lv > 0, Mh, Mv, 1)
    cb = _cone(np.where(fx, Z, ch).astype(np.float32), lh > 0, lv > 0, Mh, Mv, -1)
    for n in (6, 4, 0):
        Z = np.where(fx, Z, _limitar(Z, lh > 0, lv > 0, Mh, Mv, cb, cc)).astype(np.float32)
        Z = _alisar(Z, lh, lv, w, livre, n)
    d1, d2 = np.abs(Z[:, 1:] - Z[:, :-1]) * lh - Mh, np.abs(Z[1:] - Z[:-1]) * lv - Mv
    m1, m2 = np.nonzero(d1 > 0.05), np.nonzero(d2 > 0.05)
    C["maus"] = np.vstack([np.column_stack([xs[c], ys[r]]) for r, c in (m1, m2)])
    print(f"  campo: ligações ainda acima do declive: {len(C['maus'])}, máx. {max(d1.max(), d2.max()):.2f} m")
    C["Z"] = Z.astype(float)
    np.savez_compressed(fc, Z=Z)


def cota(x, y):
    """Campo nos pontos (x, y): bilinear longe das barreiras; junto delas, plano de mínimos quadrados só com as células que se
    veem do ponto sem atravessar uma barreira."""
    x, y = np.asarray(x, float).ravel(), np.asarray(y, float).ravel()
    Z = C["Z"]
    z = K.amostra(Z, x, y).copy()
    i = np.nonzero(C["arv"].query(np.column_stack([x, y]), distance_upper_bound=0.95)[0] < 0.95)[0]
    for lote in np.array_split(i, max(1, len(i) // 20000)):
        if len(lote):
            z[lote] = _plano(x[lote], y[lote], Z, z[lote])
    return z


def _plano(x, y, Z, z0, raio=2):
    h = K.LXS[1] - K.LXS[0]
    c0, r0 = np.floor((x - K.LXS[0]) / h).astype(int), np.floor((y - K.LYS[0]) / h).astype(int)
    v = np.arange(1 - raio, raio + 1)
    dr, dc = (t.ravel() for t in np.meshgrid(v, v, indexing="ij"))
    r, c = np.clip(r0[:, None] + dr, 0, Z.shape[0] - 1), np.clip(c0[:, None] + dc, 0, Z.shape[1] - 1)
    px, py = K.LXS[c] - x[:, None], K.LYS[r] - y[:, None]
    n, m = px.shape
    A = np.broadcast_to(np.stack([x, y], 1)[:, None], (n, m, 2)).reshape(-1, 2)
    B = A + np.stack([px, py], -1).reshape(-1, 2)
    tapa = np.zeros(n * m, bool)
    tapa[np.unique(C["segs"].query(shapely.linestrings(np.stack([A, B], 1)), predicate="intersects")[0])] = True
    w = np.exp(-(px ** 2 + py ** 2) / (2 * 0.5 ** 2)) * ~tapa.reshape(n, m)
    f = Z[r, c]
    so = w.sum(1) < 1e-4
    M = np.stack([np.ones_like(px), px, py], -1)
    G = np.einsum("nk,nki,nkj->nij", w, M, M) + np.diag([1e-9, 2e-2, 2e-2])
    zm = (w * f).sum(1) / np.maximum(w.sum(1), 1e-9)
    R = np.einsum("nk,nki,nk->ni", w, M, f - zm[:, None])
    s = np.linalg.solve(G, R[..., None])[:, 0, 0]
    C["sos"] = C.get("sos", 0) + int(so.sum())
    if so.any() and raio < 4:
        zm = zm.copy()
        zm[so] = _plano(x[so], y[so], Z, z0[so], raio + 2)
        s[so] = 0
    elif so.any():
        zm, s = np.where(so, z0, zm), np.where(so, 0, s)
    return zm + np.clip(s, -0.5, 0.5)


def tiras():
    """A faixa escondida na grossura das capas e das guardas."""
    t = []
    for q in BARREIRAS:
        i, o = q["dentro"], q["fora"]
        t += [shapely.Polygon([i[k], i[k + 1], o[k + 1], o[k]]) for k in range(len(i) - 1) if np.linalg.norm(i[k + 1] - i[k]) + np.linalg.norm(o[k + 1] - o[k]) > 2e-3]
    t = shapely.make_valid(np.array(t, dtype=object))
    return shapely.union_all([p for g in t[shapely.area(t) > 1e-5] for p in shapely.get_parts(g) if p.geom_type == "Polygon"], grid_size=0.001)
