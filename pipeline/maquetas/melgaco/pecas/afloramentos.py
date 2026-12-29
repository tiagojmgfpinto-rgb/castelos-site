"""Afloramentos do pátio: 25 lajes de granito com relevo, medidas (d_afloramentos): contorno, altura do degrau e cotas do LiDAR.

Cada laje é uma superfície própria com 12 cm de malha, pousada no chão: patamares separados por diaclases, bordos a prumo do
lado do degrau e a morrer na terra do outro, e a orla enterrada."""
import math

import numpy as np
import shapely
import shapely.ops
from scipy.spatial import Delaunay

from . import env_planta as ep
from . import vila
from .comum import Malha, degrau, fbm3, ruido3, unit
from .env_materiais import criar
from .terreno import bilinear

COR = np.array([0.535, 0.505, 0.48])
FENDAS = {"R1": [((-3.9, -7.0), (-3.9, -16.0), 0.22), ((-9.0, -12.1), (-2.0, -12.9), 0.16), ((-7.4, -7.0), (-6.4, -15.0), 0.14)],
          "R4": [((2.0, -8.6), (12.0, -10.6), 0.14), ((6.2, -5.0), (7.4, -10.8), 0.14)], "R5": [((10.0, -4.2), (14.0, -3.4), 0.14)],
          "R2": [((-10.4, -11.0), (-10.2, -14.2), 0.18)], "R13": [((-16.0, 9.6), (-13.0, 8.4), 0.12)], "R17": [((-9.6, 16.2), (-2.4, 16.0), 0.10), ((-6.0, 13.0), (-5.6, 17.8), 0.10)]}


def _laje(ctx, nome, pol, d, passo, sem, rumo=-38, banda=1.15, cor0=COR):
    alt = d["altura"]
    borda = ep.ondular(pol, 0.26 if pol.area > 6 else 0.14 if pol.area > 3 else 0.06, 0.8, sem)
    borda = max(shapely.get_parts(borda), key=lambda g: g.area)
    ext = borda.buffer(0.22)
    x0, y0, x1, y1 = ext.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1 + passo, passo), np.arange(y0, y1 + passo, passo))
    gx[1::2] += passo / 2
    r = np.random.default_rng(sem)
    gx, gy = gx + r.uniform(-0.25, 0.25, gx.shape) * passo, gy + r.uniform(-0.25, 0.25, gx.shape) * passo
    ok = shapely.contains_xy(ext, gx, gy)
    x, y = gx[ok], gy[ok]
    anel = np.array(shapely.segmentize(ext.exterior, passo * 1.4).coords)[:-1]
    x, y = np.concatenate([x, anel[:, 0]]), np.concatenate([y, anel[:, 1]])
    pts = shapely.points(x, y)
    dist = np.where(shapely.contains_xy(borda, x, y), 1, -1) * shapely.distance(borda.exterior, pts)
    terra = ctx.chao(x, y)
    # topo: o relevo medido, mais as bancadas em que a rocha está partida: correm ao comprido das diaclases e inclinam para SO,
    # cada uma acaba num degrau vivo sobre a seguinte (fotografias 28, 42; drone 14)
    med = bilinear(ctx.rochas_medidas, x, y)
    rot = math.radians(rumo)
    u, v = x * math.cos(rot) + y * math.sin(rot), -x * math.sin(rot) + y * math.cos(rot)
    w = 0.9 * (fbm3(x, y, 0, 2.4, 300 + sem) - 0.5) + 0.22 * (fbm3(x, y, 0, 0.5, 305 + sem) - 0.5)
    vv = (v + w * 1.3) / banda
    faixa_ = np.floor(vv)
    frac = vv - faixa_
    ru = np.random.default_rng(900 + sem).uniform(0, 1, (400, 60))
    ii = faixa_.astype(int) % 400
    # travessas: cada bancada parte-se de comprido a comprido em sítios diferentes
    uu = (u + 0.5 * w) / (banda * 2.1) + ru[ii, 0] * 7
    tr = np.floor(uu)
    fu = uu - tr
    jj = tr.astype(int) % 59 + 1
    r2 = np.random.default_rng(1900 + sem).uniform(0, 1, (400, 60))
    # cada placa é um plano: inclina uns graus para SO e está um pouco mais acima ou abaixo do que as vizinhas
    dz = (ru[ii, jj] - 0.5) * min(0.22, 0.06 + alt * 0.20)
    passo_z = min(0.20, 0.07 + alt * 0.13)
    plano = dz + passo_z * (0.6 + 0.8 * r2[ii, jj]) * (0.5 - frac) + 0.10 * (r2[jj, ii % 60] - 0.5) * (fu - 0.5)
    junta = np.minimum(np.minimum(frac, 1 - frac) * banda, np.minimum(fu, 1 - fu) * banda * 2.1)
    acima = np.clip(med - terra, 0.0, 0.55)
    corpo = (0.20 if "cota_max" in d else 0.55) * alt * (0.5 + 1.0 * fbm3(x, y, 0, 3.2, 330 + sem)) + 0.75 * acima
    riscos = fbm3(u * 0.25, v, 0, 0.30, 365 + sem) - 0.5      # a pedra é estriada ao comprido das diaclases
    z = terra + corpo + plano + 0.05 * (fbm3(x, y, 0, 0.35, 360 + sem) - 0.5) + 0.04 * riscos
    z = np.minimum(z, max(d["cota_max"] + 0.15, terra.max() + 0.05)) if "cota_max" in d else z
    # as fendas
    z = z - np.clip(1 - junta / 0.07, 0, 1) * min(0.10, 0.05 + alt * 0.08) * degrau(fbm3(x, y, 0, 1.4, 370 + sem), 0.40, 0.50)
    for a, b, f in FENDAS.get(nome, []):
        df = shapely.distance(shapely.LineString([a, b]), pts) + 0.25 * np.abs(w)
        z = z - np.clip(1 - df / 0.20, 0, 1) * (f + 0.12)
    # bordo: a prumo onde o degrau é alto, a morrer na terra onde é baixo
    lado = fbm3(x, y, 0, 2.2, 390 + sem)
    larg = 0.15 + 0.95 * degrau(lado, 0.36, 0.60)
    b = np.clip(dist / larg, 0, 1)
    z = terra + np.maximum(z - terra, -0.05) * b - 0.02 * (1 - b)      # onde a laje mergulha, a terra passa por cima dela
    z = np.where(dist < 0, terra - np.clip(-dist / 0.22, 0, 1) * 0.30, z)
    T = Delaunay(np.column_stack([x, y])).simplices
    cen = np.column_stack([x[T].mean(1), y[T].mean(1)])
    T = T[shapely.contains_xy(ext.buffer(0.01), cen[:, 0], cen[:, 1])]
    V = np.column_stack([x, y, z])
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    inv = fn[:, 2] < 0
    T[inv] = T[inv][:, ::-1]
    fn[inv] *= -1
    N = np.zeros_like(V)
    for c in range(3):
        np.add.at(N, T[:, c], fn)
    N = unit(N)
    # cor: cinzento-acastanhado, placas claras de líquen, escuro nas fendas e musgo na orla
    g = fbm3(x, y, 0, 1.4, 420 + sem)
    fino = fbm3(x, y, z, 0.32, 425 + sem)
    cor = cor0 * (0.72 + 0.36 * g + 0.36 * (fino - 0.5))[:, None]
    fresta = np.clip(1 - junta / 0.06, 0, 1) * 0.28 * degrau(fbm3(x, y, 0, 1.4, 370 + sem), 0.40, 0.50) + (1 - N[:, 2]) * 0.42 - 0.5 * riscos
    cor = cor * (1 - np.clip(fresta, -0.15, 0.55))[:, None]
    li = degrau(ruido3(x, y, z, 0.42, 445 + sem), 0.70, 0.78) * degrau(N[:, 2], 0.6, 0.9)
    cor = cor * (1 - 0.45 * li[:, None]) + np.array([0.70, 0.70, 0.67]) * 0.45 * li[:, None]
    mu = degrau(ruido3(x, y, 0, 0.8, 440 + sem), 0.62, 0.78) * np.clip(1.2 - np.clip(z - terra, 0, 1) * 2, 0, 1)
    cor = cor * (1 - 0.6 * mu[:, None]) + np.array([0.36, 0.38, 0.23]) * 0.6 * mu[:, None]
    # arestas vivas: cada triângulo leva sobretudo a sua normal
    i = T.ravel()
    Nf = np.repeat(unit(fn), 3, 0)
    N = unit(0.30 * N[i] + 0.70 * Nf)
    V, cor, x, y, z = V[i], cor[i], x[i], y[i], z[i]
    T = np.arange(len(i)).reshape(-1, 3)
    uv = np.column_stack([u[i], v[i] + 0.8 * z]) / 3.2        # as fendas da textura correm com as diaclases
    return V, N, uv, np.clip(cor / 0.72, 0, 1), T


# penedos à vista fora do pátio: taludes N e E (taludes.nota da fotogrametria; drone 03, 14; 66, 77, 78). (zona, rumo dos blocos)
FORA = [("N1", [(-3.6, 36.9), (-0.5, 36.4), (3.0, 37.2), (3.4, 39.6), (0.6, 41.0), (-3.2, 40.0)], 10),
        ("N2", [(3.9, 38.9), (5.4, 36.4), (7.6, 34.0), (9.8, 33.0), (10.2, 35.2), (8.2, 38.4), (5.6, 41.2)], -50),
        ("N3", [(10.8, 30.4), (12.6, 28.0), (13.8, 28.4), (12.8, 31.0), (11.4, 32.0)], -50),
        ("E1", [(27.8, 7.0), (30.2, 6.0), (33.0, 5.0), (33.6, 7.4), (31.0, 8.6), (28.6, 8.9)], -20)]


def _pe_muralha():
    """Os penedos em que assenta a muralha da vila a poente (66, 68, 73): da face do pano até ao passeio, da curva norte ao
    canteiro da Porta de Baixo. Troços de 5 m, cada um com o rumo do pano."""
    F, _, _ = vila.linhas()
    F = np.asarray(F)
    F = F[(F[:, 0] < -76.5) & (F[:, 1] > 4.5)]
    L = shapely.LineString(F)
    out = []
    for k in range(int(L.length // 5.0)):
        t = shapely.ops.substring(L, k * 5.0, (k + 1) * 5.0)
        a, b = np.array(t.coords[0]), np.array(t.coords[-1])
        out.append((f"P{k}", t.buffer(3.9), math.degrees(math.atan2(*(b - a)[::-1]))))
    return out


def _esfera(n):
    """Cubo com as faces em n x n quadrados, esticado para esfera: malha sem polos."""
    V, T, ids = [], [], {}
    g = np.tan(np.linspace(-1, 1, n + 1) * math.pi / 4)
    for e in range(3):
        for sg in (-1, 1):
            k = np.empty((n + 1, n + 1), int)
            for i in range(n + 1):
                for j in range(n + 1):
                    p = np.roll([sg, g[i], g[j]], e)
                    c = tuple(np.round(p, 6))
                    if c not in ids:
                        ids[c] = len(V)
                        V.append(p)
                    k[i, j] = ids[c]
            for i in range(n):
                for j in range(n):
                    q = [k[i, j], k[i + 1, j], k[i + 1, j + 1], k[i, j + 1]]
                    q = q if sg > 0 else q[::-1]
                    T += [(q[0], q[1], q[2]), (q[0], q[2], q[3])] if (i + j) % 2 else [(q[1], q[2], q[3]), (q[1], q[3], q[0])]
    return unit(np.array(V)), np.array(T)


def _penedo(ctx, c, meia, rumo, sem):
    """Bloco de granito partido pelas diaclases e arredondado pelo tempo: caixa torta de arestas boleadas com um ou dois cantos
    lascados. UV por face (triplanar), à mesma escala em todos os lados, e só as faces que saem da terra."""
    r = np.random.default_rng(sem)
    D, T = _esfera(8 if max(meia) > 0.95 else 6)
    n = np.vstack([np.eye(3), -np.eye(3)]) + r.normal(0, 0.17, (6, 3))
    h = np.concatenate([meia, meia]) * r.uniform(0.86, 1.06, 6)
    k = 5
    cantos = unit(r.normal(0, 1, (k, 3)) * [1, 1, 0.7])
    n, h = np.vstack([unit(n), cantos]), np.concatenate([h, (np.abs(cantos) @ meia) * r.uniform(0.52, 0.74, k)])
    raio = (np.maximum(D @ n.T / h, 0) ** 20).sum(1) ** (-1 / 20)
    a = math.radians(rumo + r.normal(0, 7))
    ca, sa = math.cos(a), math.sin(a)
    roda = lambda p: np.column_stack([p[:, 0] * ca - p[:, 1] * sa, p[:, 0] * sa + p[:, 1] * ca, p[:, 2]])  # noqa: E731
    # o bloco deita-se a meio caminho entre o prumo e a encosta
    p, e = c[:2], 0.6
    g = np.array([ctx.chao(p[0] + e, p[1]) - ctx.chao(p[0] - e, p[1]), ctx.chao(p[0], p[1] + e) - ctx.chao(p[0], p[1] - e)]) / (2 * e)
    ez = unit(np.array([*(-0.5 * g), 1.0]))
    ex = unit(np.cross([0, 1, 0], ez))
    B = np.array([ex, np.cross(ez, ex), ez])
    V = roda(D * raio[:, None]) @ B + c
    d = roda(D) @ B
    x, y, z = V.T
    # barriga e covas largas, e dentes miúdos
    V = V + d * (0.30 * (fbm3(x, y, z, 1.1, 510) - 0.5) + 0.26 * (fbm3(x, y, z, 0.42, 511) - 0.5))[:, None]
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    N = np.zeros_like(V)
    for q in range(3):
        np.add.at(N, T[:, q], fn)
    N = unit(N)
    terra = ctx.chao(V[:, 0], V[:, 1])
    alto = V[:, 2] - terra
    desce = max(float(alto.max()) - 2.6, 0.0)        # na encosta, o bloco enterra-se até ter menos de 3 m à vista
    V, alto, c = V - [0, 0, desce], alto - desce, c - [0, 0, desce]
    if V[:, 2].max() < float(ctx.chao(*c[:2])) + 0.10:
        return None
    k = (alto[T] > -0.05).any(1)
    T, fn = T[k], fn[k]
    # cor (66): granito claro acinzentado, pardo onde a água escorre, musgo seco por cima e escuro junto à terra
    x, y, z = V.T
    g, fino = fbm3(x, y, z, 1.3, 520), fbm3(x, y, z, 0.35, 521)
    cor = np.array([0.60, 0.58, 0.55]) * (0.70 + 0.36 * g + 0.80 * (fino - 0.5) + r.normal(0, 0.04))[:, None]
    li = 0.42 * degrau(ruido3(x, y, z, 0.38, 523), 0.62, 0.74)[:, None]
    cor = cor * (1 - li) + np.array([0.73, 0.73, 0.69]) * li
    mu = (0.50 * degrau(N[:, 2] + 0.9 * (fbm3(x, y, z, 0.7, 522) - 0.5), 0.55, 0.95))[:, None]
    cor = cor * (1 - mu) + np.array([0.40, 0.355, 0.215]) * mu
    cor = cor * (0.60 + 0.40 * np.clip(alto / 0.5, 0, 1))[:, None]
    dentro = lambda p: (np.maximum(roda_inv((p - c) @ B.T) @ n.T / h, 0) ** 20).sum(1) < 0.80 ** 20  # noqa: E731
    roda_inv = lambda p: np.column_stack([p[:, 0] * ca + p[:, 1] * sa, -p[:, 0] * sa + p[:, 1] * ca, p[:, 2]])  # noqa: E731
    return {"V": V, "N": N, "cor": cor, "T": T, "fn": fn, "alto": float(alto.max()), "dentro": dentro, "uv": r.uniform(0, 1, 2)}


def _gravar(m, b, vizinhos):
    """Junta o bloco à malha, sem as faces metidas dentro dos vizinhos, com um lado por eixo dominante da face: a textura assenta
    de chapa em cada um."""
    V, N, cor, T, fn = (b[k] for k in ("V", "N", "cor", "T", "fn"))
    tapado = np.zeros(len(V), bool)
    for q in vizinhos:
        tapado |= q["dentro"](V)
    T, fn = T[~tapado[T].all(1)], fn[~tapado[T].all(1)]
    eixo = np.abs(fn).argmax(1)
    for e, (i, j) in enumerate(((1, 2), (0, 2), (0, 1))):
        t = T[eixo == e]
        if len(t):
            u, inv = np.unique(t.ravel(), return_inverse=True)
            m.juntar(V[u], N[u], V[u][:, [i, j]] / 1.8 + b["uv"], np.clip(cor[u] / 0.50, 0, 1.25), inv.reshape(-1, 3).tolist(), "pintas_env")


def penedos(ctx, m):
    """Cada zona parte-se em blocos encostados, em fiadas ao longo do rumo; devolve as plantas, para os arbustos ficarem à volta."""
    pisos = shapely.union_all([ctx.classes[c] for c in ("calcada", "lajeado", "guia", "escadas", "asfalto") if c in ctx.classes])
    obras = [ctx.cerca.buffer(0.05), vila.planta(-0.25), pisos.buffer(0.05)] + [ep.lanco(n, 0.45) for n in ep.LANCOS] + [p for p, _ in ep.PATAMARES.values()]
    livre = ep.DISCO.buffer(-0.3).difference(shapely.union_all(obras + [shapely.LineString(q).buffer(0.3) for q, _ in ep.SUPORTES.values()]))
    plantas, blocos = [], []
    for i, (nome, zona, rumo) in enumerate(FORA + _pe_muralha()):
        zona = (shapely.Polygon(zona) if isinstance(zona, list) else zona).buffer(0).intersection(livre)
        if zona.is_empty:
            continue
        r = np.random.default_rng(700 + i)
        a = math.radians(rumo)
        u, v = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        co = shapely.get_coordinates(zona)
        s0, s1, t0, t1 = (co @ u).min(), (co @ u).max(), (co @ v).min(), (co @ v).max()
        maior = 1.08 if nome[0] == "P" else 1.0
        t = t0 + 0.75 * maior
        # na encosta íngreme as fiadas apertam em planta, para os blocos se encostarem uns aos outros
        q = np.array([zona.centroid.x, zona.centroid.y])
        passo = 1.75 * maior / math.hypot(1, (float(ctx.chao(*(q + v))) - float(ctx.chao(*(q - v)))) / 2)
        while t < t1:
            s = s0 + r.uniform(0.3, 1.2)
            while s < s1:
                q = np.array([r.uniform(0.9, 1.5), r.uniform(0.85, 1.2), r.uniform(0.75, 1.1)]) * [maior, maior, 1.0]
                p = u * (s + r.uniform(-0.15, 0.15)) + v * (t + r.uniform(-0.25, 0.25))
                for k in (1.0, 0.85, 0.7, 0.55):         # encolhe até caber entre o pano, o passeio e as escadas
                    cx = np.array([p + u * x * q[0] * k + v * y * q[1] * k for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
                    pl = shapely.Polygon(cx).buffer(-0.12).buffer(0.10)
                    if pl.difference(livre).area < 0.04 * pl.area and zona.contains(shapely.Point(p)):
                        if nome[0] == "P" or r.random() > 0.10:
                            z = float(ctx.chao(*p)) + q[2] * k * r.uniform(-0.15, 0.25)
                            b = _penedo(ctx, np.array([*p, z]), q * k, rumo, 4000 + 37 * len(plantas))
                            if b:
                                blocos.append(b)
                                plantas.append(pl)
                        break
                s += q[0] * 2 * r.uniform(0.82, 0.98)
            t += passo
    for i, b in enumerate(blocos):
        _gravar(m, b, [q for j, q in enumerate(blocos) if j != i and plantas[j].distance(plantas[i]) < 0.6])
    ctx.dentro_penedos = [b["dentro"] for b in blocos]
    ctx.penedos = shapely.union_all(plantas)
    ctx.anotar("penedos", blocos=len(plantas), altura_max=round(max(b["alto"] for b in blocos), 2), triangulos=sum(len(b["T"]) for b in blocos))


def construir(ctx):
    criar()
    m = Malha(["rocha_env", "pintas_env"])
    for i, (nome, pol, d) in enumerate(ep.AFLORAMENTOS):
        passo = 0.15 if pol.area > 8 else 0.11 if pol.area > 2 else 0.08
        V, N, uv, c, T = _laje(ctx, nome, pol, d, passo, 11 + i)
        m.juntar(V, N, uv, c, T.tolist(), "rocha_env")
    penedos(ctx, m)
    m.objeto("Afloramentos", ctx.MATS, "terreno", ctx.GRUPOS["Terreno"])
    ctx.anotar("afloramentos", pecas=len(ep.AFLORAMENTOS), area_m2=round(float(ep.ROCHA.area), 1), triangulos=len(m.F))
