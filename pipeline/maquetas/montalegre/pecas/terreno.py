"""Terreno em disco (PL.DISCO) por classes nítidas (dados/chao.json, traçadas em chao.py), com a saia da base redonda."""
from pecas.base import *  # noqa: F401,F403
from kit import chao
from pecas import norte, cerca
import chao as CH

# zonas de relva mais seca ou pisada, traçadas nas fotografias 10 e 14 retificadas: (linha, meia largura, força). Só mudam o tom, com
# passagem suave: não são classe
SECAS = [([(-29, -3), (-33, -12), (-36, -22), (-39, -28)], 3.0, 0.75), ([(-45, 3), (-48, -8), (-53, -20), (-56, -33)], 5.0, 0.45), ([(-31, -32), (-24, -40), (-15, -48), (-4, -54), (8, -55.5)], 2.4, 0.6),
         ([(-28, -45), (-18, -54), (-8, -57)], 4.0, 0.45), ([(-12, 40), (-5, 37)], 4.0, 0.5), ([(-25, 13), (-26, 3)], 3.0, 0.35), ([(16, -44), (11, -53), (3, -56)], 2.5, 0.35),
         ([(-16, 6), (-13, -1)], 3.0, 0.45), ([(24, 4), (25.5, -20), (26, -36)], 1.6, 0.25)]


def _tom_chao(n, V):
    """Cor linear por vértice: a da classe com variação larga e, na relva, as zonas secas."""
    x, y = V[:, 0], V[:, 1]
    c = MT.cor("chao_" + n, V, np.tile([0.0, 0.0, 1.0], (len(V), 1)), np.ones(len(V)))
    if n == "relva":
        p = shapely.points(x, y)
        w = np.zeros(len(V))
        for l, larg, f in SECAS:
            d = shapely.distance(shapely.LineString(l), p)
            w = np.maximum(w, f * np.exp(-(d / larg) ** 2))
        dp = shapely.distance(PL.PATIO, p)
        w = np.maximum(w, 0.55 * np.clip(1 - dp / 0.5, 0, 1))
        w = np.clip(w * (1 + 0.9 * MT._fbm(x, y, 2.6, 31)) + 0.10 * np.clip(MT._fbm(x, y, 7.0, 33), 0, 1), 0, 1)[:, None]
        seco = MT._lin(MT.SECO) / MT.MEDIAS["relva"]
        c = c * (1 - w) + seco * w
    if n == "patio_relva":                       # mais verde onde a relva é mais cerrada e ao pé dos muros, mais pelada nos outros sítios
        p = shapely.points(x, y)
        w = 0.35 * np.clip(1 - shapely.distance(PL.PATIO.exterior, p) / 2.5, 0, 1)
        for o, raio, q in CH.DENSA:
            w = w + 1.5 * q * np.exp(-((x - o[0]) ** 2 + (y - o[1]) ** 2) / raio ** 2)
        w = np.clip(w + 0.12 * MT._fbm(x, y, 3.0, 35), 0, 0.75)[:, None]
        c = c * (1 - w) + c * np.array([0.72, 0.86, 0.60]) * w
    return np.clip(c, 0, 1)


def _retoques():
    """O chão desce sob o pavimento das rodas e dentro dos muros grossos, e à cota da soleira no vão da poterna."""
    X, Y = np.meshgrid(XS, YS)
    Z = ZG.copy()
    for k, R in (("O", PL.RODA_O), ("E", PL.RODA_E)):
        d = shapely.contains_xy(shapely.Polygon(R["fora"]).buffer(-0.25), X, Y)
        Z[d] = np.minimum(Z[d], norte.Z_MIOLO[k] - 0.12)
    # passadiço, soleira, rampa e rodas: o terreno passa sempre por baixo (pelo menos 12 cm nos nós da grelha)
    for g, fz in norte.pisos():
        rampa = g.equals(shapely.Polygon(PL.RAMPA))            # a rampa acaba rente ao terreno: não se cava à volta dela
        k = shapely.contains_xy(g.buffer(0.05 if rampa else 0.7), X, Y)
        Z[k] = np.minimum(Z[k], fz(X[k], Y[k]) - (0.06 if rampa else 0.14))
    # barbacã: o degrau do relevo fica todo dentro da espessura do muro. De cada lado, junto ao muro, o chão continua o que está
    # mais longe, para não subir pela face nem furar o capeamento
    from scipy.spatial import cKDTree
    l = shapely.LineString(PL.BARBACA)
    q = shapely.points(X, Y)
    dl = shapely.distance(l, q)
    lado = lambda s: shapely.contains(l.buffer(s * 5.0, single_sided=True, join_style="mitre"), q)  # noqa: E731
    dentro, fora = lado(-1), lado(1)
    for zona, perto, longe in ((fora | (dentro & (dl < 0.62)), 1.25, fora), (dentro & (dl >= 0.62), 1.5, dentro)):
        fonte = longe & (dl >= perto) & (dl < 4.5)
        alvo = zona & (dl < perto) & ~fonte
        d_, i = cKDTree(np.column_stack([X[fonte], Y[fonte]])).query(np.column_stack([X[alvo], Y[alvo]]), k=5)
        w = 1 / (d_ + 0.2) ** 2
        Z[alvo] = (Z[fonte][i] * w).sum(1) / w.sum(1)
    # muro tosco de baixo: do lado do vale o relevo só desce depois do muro e saía-lhe pela face; ali o chão continua o de mais longe
    for ln in (PL.MURO_BAIXO_E, PL.MURO_BAIXO_SE):
        l = shapely.LineString(ln)
        dl = shapely.distance(l, q)
        vale = shapely.contains(l.buffer(6.0, single_sided=True, join_style="mitre"), q)
        fonte, alvo = vale & (dl >= 1.9) & (dl < 5.0), vale & (dl < 1.9)
        d_, i = cKDTree(np.column_stack([X[fonte], Y[fonte]])).query(np.column_stack([X[alvo], Y[alvo]]), k=6)
        w = 1 / (d_ + 0.2) ** 2
        Z[alvo] = np.minimum(Z[alvo], (Z[fonte][i] * w).sum(1) / w.sum(1) + 0.05)
    f, prof, z = cerca.POT["f"], cerca.POT["prof"], cerca.POT["z"]
    dx, dy = X - f.o[0], Y - f.o[1]
    s, q = dx * f.t[0] + dy * f.t[1], dx * f.n[0] + dy * f.n[1]
    fora = np.maximum(np.maximum(q - 0.3, -prof - 0.3 - q), 0)
    piso = z - 0.03 + cerca.SOBE * np.clip((q + prof - cerca.ESP_ARCO) / (prof - cerca.ESP_ARCO), 0, 1)     # sobe para o pátio, como o piso da passagem
    lim = piso + 0.01 + 0.3 * fora + 0.6 * np.maximum(np.abs(s) - np.where(q > -prof / 2, 1.45, 1.0), 0)
    k = (np.abs(s) < 2.6) & (fora < 3)
    Z[k] = np.minimum(Z[k], lim[k])
    k = shapely.contains_xy(cerca.POT["piso"].buffer(0.45), X, Y)
    Z[k] = piso[k] - 0.09                                  # por baixo do piso da passagem, com folga para a malha do chão
    return Z


def construir():
    Z = _retoques()
    buraco = shapely.Polygon(PL.CISTERNA).buffer(0.2, join_style="mitre")
    from pecas.patio import planta_caixa
    buraco = shapely.union_all([buraco] + [shapely.Polygon(planta_caixa(x, y, lado - 0.08, a)) for x, y, lado, a, _ in PL.CAIXAS])
    dom = PL.DISCO.difference(buraco)
    cl = {n: g.difference(buraco) for n, g in CH.ler().items()}
    g = np.arange(-70, 60, 1.3)
    GX, GY = np.meshgrid(g, g)
    r = np.random.default_rng(4)
    extra = np.column_stack([GX.ravel(), GY.ravel()]) + r.uniform(-0.3, 0.3, (GX.size, 2))
    pecas = chao.malhas_adaptativas(cl, XS, YS, Z, dom, tol=0.05, nivel_max=4, segmento=1.0, pontos_extra=extra)
    for n, (V, F) in pecas.items():
        me = bpy.data.meshes.new("Chao_" + n)
        me.from_pydata(V.tolist(), [], F.tolist())
        me.update()
        me.materials.append(MATS["chao_" + n])
        ob = bpy.data.objects.new("Chao_" + n, me)
        bpy.context.scene.collection.objects.link(ob)
        ob["elemento"] = "patio" if n in ("terra", "patio_relva", "patio_carreiro") else "terreno"
        ob.parent = GRUPOS["Terreno"]
        lay = me.uv_layers.new(name="UVMap")
        lay.data.foreach_set("uv", (V[F.ravel(), :2] / MT.METROS["chao_" + n]).astype(np.float32).ravel())
        at = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        at.data.foreach_set("color", np.column_stack([_tom_chao(n, V), np.ones(len(V))]).astype(np.float32).ravel())
        me.color_attributes.active_color = at
        me.shade_smooth()
    m = Malha(["base"])
    b = np.array(shapely.segmentize(PL.DISCO.exterior, 1.0).coords)[:-1]
    z = amostra(Z, XS[0], YS[0], XS[1] - XS[0], b[:, 0], b[:, 1])
    z0 = float(Z[shapely.contains_xy(PL.DISCO, *np.meshgrid(XS, YS))].min()) - 2.0
    m.prisma(b, z0, z + 0.0, 0, topo=False, fundo=True)
    m.objeto("Base", None, GRUPOS["Terreno"], uv=None)
    MEDIDAS["terreno"] = {"centro": PL.CENTRO, "raio": PL.RAIO, "fundo": round(z0, 2)}
