"""Chão da maqueta: relevo do LiDAR limpo de muros, rochas e degraus, e as classes nítidas de dados/chao.json (chao.py).

O chão é uma só malha sem buracos: passa por baixo dos muros, das escadas e das rochas, que são peças próprias pousadas nele.
Dentro da cisterna e do pátio da barbacã desce, para dar lugar ao que o castelo lá mete."""
import json

import bpy
import numpy as np
import shapely
from scipy import ndimage as ndi

from kit import chao as kchao
from kit import solo

from . import env_planta as ep
from . import vila
from .comum import AQUI, MED, Malha, degrau, fbm3, unit
from .env_pedra import bloco

P = 0.25
XS = np.arange(ep.BASE_C[0] - ep.BASE_R - 0.5, ep.BASE_C[0] + ep.BASE_R + 0.5 + 1e-6, P)
YS = np.arange(ep.BASE_C[1] - ep.BASE_R - 0.5, ep.BASE_C[1] + ep.BASE_R + 0.5 + 1e-6, P)
X, Y = np.meshgrid(XS, YS)

# 1.0: relva, terra e rocha com as cores medidas (M10, M11); cubos das ruas em granito cinzento
PALETA = {
    "calcada": {"cor": (0.59, 0.575, 0.55), "metros": 4.8},
    "escadas": {"cor": (0.50, 0.49, 0.46), "metros": 4.8},
    "lajeado": {"cor": (0.565, 0.555, 0.525), "textura": "lajes_retas", "metros": 3.6},
    "guia": {"cor": (0.62, 0.61, 0.58), "textura": "guia", "metros": 3.6},
    "terra": {"cor": (0.80, 0.70, 0.60)},
    "relva": {"cor": (0.80, 0.70, 0.60)},
    "erva": {"cor": (0.80, 0.70, 0.60)},
    "mato": {"cor": (0.36, 0.41, 0.23)},
    "rocha": {"cor": (0.30, 0.31, 0.28), "px": 256, "px_normal": 128},       # só o fundo do lago, debaixo da água
    "asfalto": {"cor": (0.36, 0.36, 0.365), "px": 512},
}


def _dist(g):
    """Distância com sinal ao polígono (negativa dentro), só calculada à volta dele."""
    d = np.full(X.shape, 99.0)
    x0, y0, x1, y1 = g.bounds
    i = slice(*np.clip(np.searchsorted(YS, (y0 - 4, y1 + 4)), 0, len(YS)))
    j = slice(*np.clip(np.searchsorted(XS, (x0 - 4, x1 + 4)), 0, len(XS)))
    a, b = X[i, j], Y[i, j]
    q = shapely.distance(g.boundary, shapely.points(a.ravel(), b.ravel())).reshape(a.shape)
    d[i, j] = np.where(shapely.contains_xy(g, a, b), -q, q)
    return d


def _patamar(Z, g, cota, orla=0.6):
    """Chão à cota dada dentro de g, a voltar ao relevo em `orla` metros."""
    w = np.clip(1 - _dist(g) / orla, 0, 1)
    w = w * w * (3 - 2 * w)
    return Z * (1 - w) + cota * w


def _rampa(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = b[:2] - a[:2]
    u = np.clip(((X - a[0]) * t[0] + (Y - a[1]) * t[1]) / (t @ t), 0, 1)
    return a[2] + (b[2] - a[2]) * u


def _encher(Z, vazio, lado):
    """Enche cada célula vazia com a média das cotas medidas mais próximas do mesmo lado do muro."""
    out = Z.copy()
    for s in np.unique(lado[vazio]):
        bom = ~vazio & (lado == s)
        alvo = vazio & (lado == s)
        _, (i, j) = ndi.distance_transform_edt(~bom, return_indices=True)
        prox = Z[i, j]
        w = ndi.gaussian_filter(((lado == s)).astype(float), 3.0)
        liso = ndi.gaussian_filter(np.where(lado == s, np.where(bom, Z, prox), 0.0), 3.0) / np.maximum(w, 1e-6)
        out[alvo] = liso[alvo]
    return out


def relevo(ctx):
    lid = np.load(AQUI / "dados" / "lidar.npz")
    mdt = lid["mdt"] / 100.0 + float(lid["base"])
    p, x0, y0 = float(lid["passo"]), float(lid["x0"]), float(lid["y0"])
    am = lambda G, o=1: ndi.map_coordinates(G, [(Y - y0) / p, (X - x0) / p], order=o, mode="nearest")  # noqa: E731
    Z = am(ndi.gaussian_filter(mdt, 0.6))
    ab = am(ndi.gaussian_filter(ndi.grey_opening(mdt, size=(11, 11)), 1.0))
    # muros: a cota debaixo deles vem do chão de cada lado
    F, D, _ = vila.linhas()
    mur = vila.planta()
    perto = _dist(mur) < 5.0
    Z = np.where(perto, np.minimum(Z, ab + 0.15), Z)
    rin, rout = ctx.recinto, ctx.cerca
    meio = shapely.Polygon((np.asarray(rin.exterior.coords) + np.asarray(rout.exterior.coords)) / 2)
    B = vila.PB_B + (vila.PB_B - vila.PB_A) * 3.0
    eixo = np.vstack([(F + D) / 2, [vila.PB_B - vila.face_pb().n * 2.0], [B]])
    fora = shapely.make_valid(shapely.Polygon(np.vstack([eixo, [[-140, eixo[-1][1]], [-140, 90], [60, 90], [60, 26], eixo[0]]])))
    lado = np.ones(X.shape, int)
    lado[shapely.contains_xy(fora, X, Y)] = 2
    lado[shapely.contains_xy(meio, X, Y)] = 0
    lado[(Y < 24) & (X > -24) & (lado == 2)] = 1
    dr, do = _dist(rin), _dist(rout)
    vazio = ((dr > -0.6) & (do < 0.8)) | (_dist(mur) < 0.7)
    for k in ("f_pentagonal", "f_plataforma_NO"):
        q = MED[k]["planta_topo_fora"]
        q = [q[c] for c in ("NO", "NE", "SE", "SO")] if isinstance(q, dict) else q
        vazio |= _dist(shapely.Polygon(q)) < 0.8
    Z = _encher(Z, vazio, lado)
    # pátio: a terra entre as rochas e à volta da torre, sem o relevo delas
    ro = shapely.union_all([ep.ROCHA.buffer(0.35), ctx.torre.buffer(0.8), ep.CISTERNA.buffer(0.5)])
    m = shapely.contains_xy(ro, X, Y)
    G = Z.copy()
    _, (i, j) = ndi.distance_transform_edt(m, return_indices=True)
    G = np.where(m, Z[i, j], Z)
    for s in (12, 8, 5, 3, 2):
        G = np.where(m, ndi.gaussian_filter(G, s), Z)
    ctx.rochas_medidas = Z.copy()
    patio = np.clip(-dr / 1.0, 0, 1)
    liso = ndi.gaussian_filter(G, 2.6)
    Z = Z * (1 - patio) + liso * patio
    # carreiros pisados: 4 a 6 cm mais fundos
    c = ep.CARREIROS.intersection(rin)
    Z = Z - 0.05 * np.clip(-_dist(c) / 0.5, 0, 1) * (dr < 0)
    # ruas, largos e passeios não ondulam
    Z = kchao.aplanar(XS, Z, [ctx.classes.get(n) for n in ("calcada", "guia", "lajeado", "asfalto")], sigma=1.2, ys=YS)
    cru = ndi.gaussian_filter(am(mdt), 1.0)
    for linha, _ in ep.SUPORTES.values():
        Z = suportes(Z, cru, linha)
    antes = Z.copy()
    # norte e nascente: caminho, patamares, terreiro e lago às cotas medidas
    cam = ep.caminho(rout)
    q = np.array(ep.EXT["caminho_ao_pe_da_cerca"]["eixo_cotas"], float)
    dq = (X[..., None] - q[:, 0]) ** 2 + (Y[..., None] - q[:, 1]) ** 2
    seg = []
    for a, b in zip(q[:-1], q[1:]):
        t = b[:2] - a[:2]
        u = np.clip(((X - a[0]) * t[0] + (Y - a[1]) * t[1]) / (t @ t), 0, 1)
        seg.append((np.hypot(X - a[0] - t[0] * u, Y - a[1] - t[1] * u), a[2] + (b[2] - a[2]) * u))
    del dq
    k = np.argmin([s[0] for s in seg], 0)
    zc = ndi.gaussian_filter(np.take_along_axis(np.array([s[1] for s in seg]), k[None], 0)[0], 3.0)
    Z = _patamar(Z, cam, zc, 0.5)
    for g, cota in [ep.TERREIRO, *ep.PATAMARES.values()]:
        Z = _patamar(Z, g, cota, 0.7)
    for nome_ in ("terreiro", "caminho_N"):         # a orla do patamar não passa para o lado de baixo do muro
        L = np.array(ep.SUPORTES[nome_][0])
        t = unit(L[1:] - L[:-1])
        baixo = shapely.union_all([shapely.Polygon([a, b, b + [-u[1] * 2, u[0] * 2], a + [-u[1] * 2, u[0] * 2]]) for a, b, u in zip(L[:-1], L[1:], t)])
        Z = np.where(shapely.contains_xy(baixo, X, Y), antes, Z)
    for nome, (a, b, _, _) in ep.LANCOS.items():
        Z = _patamar(Z, ep.lanco(nome, 0.25), _rampa(a, b) - 0.45, 0.35)
    for g, cota in ep.PATAMARES.values():   # o patamar manda sobre a ponta dos lanços
        Z = np.where(_dist(g) < -0.05, cota, Z)
    dl = _dist(ep.LAGO)
    Z = np.where(dl < 0.9, 179.85, Z)
    Z = np.where(dl < 0.0, 179.85 - 0.75 * np.clip(-dl / 0.4, 0, 1), Z)
    # portas: soleira a direito de lado a lado
    dn = _dist(vila.corredor_pn(0.25))
    sole = _rampa((-48.35, 32.8, 185.02), (-48.45, 28.6, vila.PN_ZS))
    Z = np.where(dn < 1.0, np.where(dn < 0.3, sole, Z + (sole - Z) * np.clip((1.0 - dn) / 0.7, 0, 1)), Z)
    Q = vila.face_pb()
    f, d = Q.pos(vila.PB_CU, 0, 0)[:2], Q.pos(vila.PB_CU, 0, -vila.PB_PROF - 1.5)[:2]
    c, r = int((d[0] - XS[0]) / P), int((d[1] - YS[0]) / P)
    zd = float(np.median(Z[r - 1:r + 2, c - 1:c + 2]))
    fundo = _rampa((*f, vila.PB_ZS), (*d, zd))
    db = _dist(shapely.LineString([f + Q.n * 0.5, d]).buffer(1.6, cap_style="flat"))
    Z = np.where(db < 0.6, np.where(db < 0, fundo, Z + (fundo - Z) * (1 - db / 0.6)), Z)
    # largo de fora à cota medida (177,0 junto à face; o passeio 15 cm acima)
    S, Df = (X - Q.a[0]) * Q.t[0] + (Y - Q.a[1]) * Q.t[1], (X - Q.a[0]) * Q.n[0] + (Y - Q.a[1]) * Q.n[1]
    w = np.clip(1 - np.maximum(Df - 3.0, 0) / 4, 0, 1) * np.clip(1 - np.maximum(np.abs(S - 4.7) - 5.5, 0) / 3, 0, 1) * (Df > -0.4)
    Z = Z * (1 - w) + 177.0 * w
    Z = _patamar(Z, ep.PASSEIO_PB.buffer(-0.1), np.maximum(Z + 0.13, 177.13 * (Df > -1) * (np.abs(S) < 3)), 0.12)
    # o canteiro a sul do bloco fica ao nível do largo
    w = np.clip(1 - _dist(shapely.Polygon([(-98.9, -20.2), (-97.2, -20.4), (-99.0, -26.0), (-101.4, -25.6)])) / 0.8, 0, 1)
    Z = Z * (1 - w) + 177.2 * w
    # cisterna e barbacã: o chão desce para dar lugar às peças do castelo
    for g, alvo in ((ep.CISTERNA.buffer(-0.35), 190.55), (shapely.Polygon(MED["h_barbaca"]["patio"]["contorno"]).buffer(-0.1), 186.9)):
        w = np.clip(-_dist(g) / 0.4, 0, 1)
        Z = Z * (1 - w) + np.minimum(Z, alvo) * w
    pas = shapely.Polygon([*MED["h_barbaca"]["passagem_cerca"]["face_O"], *MED["h_barbaca"]["passagem_cerca"]["face_E"][::-1]]).buffer(0.2)
    w = np.clip(1 - _dist(pas) / 0.5, 0, 1)
    Z = Z * (1 - w) + np.minimum(Z, _rampa((-2.4, -24.9, 188.0), (-3.2, -28.4, 187.1))) * w
    # postigo NE: o chão desce até à laje da soleira (189,95 por dentro, 189,45 por fora) e abre em leque para o pátio
    pt = MED["a_postigos"][0]
    pd, pf = np.array(pt["dentro"]["centro"]), np.array(pt["fora"]["centro"])
    u = unit(pf - pd)
    alvo = _rampa((*pd, pt["dentro"]["soleira"] - 0.04), (*pf, pt["fora"]["soleira"] - 0.04))
    # (o centro da face de fora está na linha do pano: o vão prolonga-se 0,5 m para cada lado)
    d = _dist(shapely.LineString([pd - u * 0.7, pf + u * 0.6]).buffer(pt["dentro"]["largura"] / 2, cap_style="flat"))
    w = np.clip(1 - np.maximum(d - 0.1, 0) / 2.4, 0, 1)
    w = w * w * (3 - 2 * w)
    ctx.anotar("postigo_ne", chao_antes=round(float(bilinear(Z, *pd)), 2), soleira=pt["dentro"]["soleira"])
    Z = Z * (1 - w) + np.minimum(Z, alvo) * w
    return Z


def suportes(Z, cru, linha, folga=1.3, alcance=3.5):
    """Degrau a prumo por baixo de um muro de suporte: de cada lado, até `folga` metros, a cota é a que o LiDAR dá a essa
    distância da linha (mais perto o MDT vem esborratado) e volta ao relevo da maqueta em `alcance`."""
    L = shapely.LineString(linha)
    x0, y0, x1, y1 = L.buffer(alcance).bounds
    i, j = slice(*np.searchsorted(YS, (y0, y1))), slice(*np.searchsorted(XS, (x0, x1)))
    x, y = X[i, j], Y[i, j]
    pts = shapely.points(x, y)
    s = shapely.line_locate_point(L, pts)
    q = shapely.get_coordinates(shapely.line_interpolate_point(L, s)).reshape(x.shape + (2,))
    d = shapely.distance(L, pts)
    e = shapely.get_coordinates(shapely.line_interpolate_point(L, np.minimum(s + 0.4, L.length))) - shapely.get_coordinates(shapely.line_interpolate_point(L, np.maximum(s - 0.4, 0)))
    e = unit(e).reshape(x.shape + (2,))
    n = np.stack([e[..., 1], -e[..., 0]], -1)          # para a direita: o lado de cima
    sg = np.where(((x - q[..., 0]) * n[..., 0] + (y - q[..., 1]) * n[..., 1]) >= 0, 1.0, -1.0)
    dd = np.maximum(d, folga) * sg
    v = bilinear(cru, q[..., 0] + n[..., 0] * dd, q[..., 1] + n[..., 1] * dd)
    # à volta das pontas a linha já não separa nada: morre em meio metro
    ponta = np.hypot(x - q[..., 0], y - q[..., 1]) - np.abs((x - q[..., 0]) * n[..., 0] + (y - q[..., 1]) * n[..., 1])
    w = np.clip((alcance - d) / (alcance - folga), 0, 1) * np.clip(1 - ponta / 0.5, 0, 1)
    out = Z.copy()
    out[i, j] = Z[i, j] * (1 - w) + v * w
    return out


def bilinear(G, x, y):
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    v = ndi.map_coordinates(G, [(y.ravel() - YS[0]) / P, (x.ravel() - XS[0]) / P], order=1, mode="nearest")
    return v.reshape(x.shape) if x.ndim else float(v[0])


def ler_classes():
    cl = kchao.ler(AQUI / "dados" / "chao.json")
    ordem = [c for c in kchao.PRIORIDADE if c != "calcada"]
    ordem.insert(ordem.index("lajeado"), "guia")
    ordem.insert(ordem.index("guia") + 1, "calcada")
    cl = solo.alisar(cl, shapely.union_all(list(cl.values())), ordem=ordem)
    # lascas de lajeado soltas ao pé do pano da vila: são talude
    ps = shapely.get_parts(cl["lajeado"])
    pe = vila.planta(2.0)
    lascas = [p for p in ps if p.area < 3 and p.intersects(pe)]
    print("  chão: lascas de lajeado", [(round(p.centroid.x, 1), round(p.centroid.y, 1), round(p.area, 2)) for p in lascas])
    if lascas:
        cl["mato"] = shapely.union_all([cl["mato"], *lascas])
        cl["lajeado"] = shapely.union_all([p for p in ps if p not in lascas])
    faixas = ep.quadricula_pn().intersection(cl["calcada"])     # depois do alisamento, para a quadrícula ficar de cantos vivos
    cl["guia"], cl["calcada"] = shapely.union_all([cl["guia"], faixas]), cl["calcada"].difference(faixas)
    return cl


def construir(ctx):
    ctx.classes = cl = ler_classes()
    Z = ctx.Z = relevo(ctx)
    ctx.chao = lambda x, y: bilinear(Z, x, y)
    # nós de 0,75 em 0,75 m no pátio, para a cor passar aos poucos do verde ao gasto
    gx, gy = np.meshgrid(np.arange(-26, 24, 0.75), np.arange(-27, 32, 0.75))
    gx[1::2] += 0.375
    ok = shapely.contains_xy(ctx.recinto.buffer(1.0), gx, gy)
    extra = np.column_stack([gx[ok], gy[ok]])
    # e de 0,35 em 0,35 m na orla dos carreiros, onde a terra se esbate na erva gasta
    gx, gy = np.meshgrid(np.arange(-26, 24, 0.36), np.arange(-27, 32, 0.36))
    gx[1::2] += 0.18
    ok = shapely.contains_xy(ep.CARREIROS.buffer(1.0).intersection(ctx.recinto.buffer(0.6)), gx, gy)
    extra = np.vstack([extra, np.column_stack([gx[ok], gy[ok]])])
    # e de 0,6 em 0,6 m à volta das lajes e da torre
    gx, gy = np.meshgrid(np.arange(-26, 24, 0.6), np.arange(-27, 32, 0.6))
    gx[1::2] += 0.3
    volta = shapely.union_all([ep.ROCHA, ctx.torre]).buffer(0.7).difference(shapely.union_all([ep.CARREIROS.buffer(1.0), ctx.torre, ep.ROCHA.buffer(-0.5)]))
    ok = shapely.contains_xy(volta, gx, gy)
    extra = np.vstack([extra, np.column_stack([gx[ok], gy[ok]])])
    # duas filas rentes a cada muro de suporte: o degrau do chão fica escondido dentro da espessura do muro
    for linha, _ in ep.SUPORTES.values():
        for o in (-0.27, 0.27):
            k = shapely.LineString(linha).offset_curve(o)
            extra = np.vstack([extra, shapely.get_coordinates(shapely.segmentize(k, 0.4))])
    pecas = kchao.malhas_adaptativas(cl, XS, YS, Z, ep.DISCO, tol=0.05, nivel_max=4, segmento=1.0, alisar=0.6, pontos_extra=extra)
    pal = {k: v for k, v in PALETA.items() if k in cl}
    obs = solo.objetos(pecas, pai=ctx.GRUPOS["Terreno"], paleta=pal)
    verde_e_gasto(obs, ctx)
    normais(obs, Z)
    ruas_ao_longo(obs)
    uv_a_prumo(obs)
    lancis(ctx, cl, Z)
    base(ctx, Z)
    ctx.anotar("chao", **{k: {"area_m2": round(float(g.area), 1), "triangulos": int(len(pecas[k][1])) if k in pecas else 0} for k, g in cl.items()})
    ctx.anotar("terreno", vertices=int(sum(len(v) for v, _ in pecas.values())), triangulos=int(sum(len(f) for _, f in pecas.values())))
    return obs


VERDE, SECO = np.array([0.435, 0.455, 0.248]), np.array([0.560, 0.550, 0.325])
TERRA = np.array(PALETA["terra"]["cor"])


def verde_e_gasto(obs, ctx):
    """Cor da relva, da erva gasta e da terra dos carreiros: a mesma função nas três classes, para o verde passar ao seco e o
    seco à terra sem linha (orto 2025, 36). A terra só fica à vista nos carreiros, ao pé da torre e à volta das lajes."""
    lado = lambda g, x, y: shapely.distance(g.boundary, shapely.points(x, y)) * np.where(shapely.contains_xy(g, x, y), 1, -1)  # noqa: E731
    for nome in ("relva", "erva", "terra"):
        if nome not in obs:
            continue
        me = obs[nome].data
        V = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", V)
        x, y = V.reshape(-1, 3)[:, :2].T.astype(float)
        largo, medio, miudo = (fbm3(x, y, 0, e, k) - 0.5 for e, k in ((4.5, 821), (1.6, 824), (0.5, 825)))
        w = 0.45 + lado(ep.GASTO, x, y) / 3.2 + 2.2 * largo + 0.9 * medio
        w = np.where(shapely.contains_xy(ctx.recinto.buffer(1.0), x, y), degrau(w, 0.0, 1.0), 0.25)
        c = VERDE * (1 - w[:, None]) + SECO * w[:, None]
        c = c * (0.90 + 0.2 * fbm3(x, y, 0, 2.2, 823))[:, None]
        t = degrau(lado(ep.CARREIROS, x, y) + 0.9 * medio + 0.5 * miudo, -0.85, 0.50)
        # pisado à volta das lajes e da torre: mais ou menos largo conforme o sítio, nunca um anel certo
        for g, larg, forca in ((ep.ROCHA, -0.15, 0.65), (ctx.torre, 1.3, 0.85)):
            t = np.maximum(t, forca * degrau(lado(g, x, y) + larg * 0.6 + 2.6 * largo + 1.1 * medio + 0.5 * miudo, -0.55, 0.55))
        t = t[:, None]
        c = (c * (1 - t) + TERRA * t) / np.array(PALETA[nome]["cor"])
        me.color_attributes["Col"].data.foreach_set("color", np.column_stack([np.clip(c, 0, 1) ** 2.2, np.ones(len(x))]).astype(np.float32).ravel())


def uv_a_prumo(obs):
    """Onde o chão desce quase a prumo por trás dos muros de suporte, a textura mede-se na cota e não na planta, para não esticar."""
    for nome in ("lajeado", "asfalto", "mato"):
        if nome not in obs:
            continue
        me = obs[nome].data
        m = PALETA[nome].get("metros") or solo.TEXTURAS[nome][1]
        lay = me.uv_layers[0].data
        for f in me.polygons:
            n = f.normal
            if n.z > 0.55:
                continue
            t = unit(np.array([-n.y, n.x]))
            for li in f.loop_indices:
                p = me.vertices[me.loops[li].vertex_index].co
                lay[li].uv = ((p.x * t[0] + p.y * t[1]) / m, p.z / m)


def normais(obs, Z):
    """Normais do relevo alisado, iguais nos vértices partilhados entre classes: a relva não mostra as facetas da malha."""
    Zs = ndi.gaussian_filter(Z, 3.0)
    gy, gx = np.gradient(Zs, P)
    for ob in obs.values():
        me = ob.data
        V = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        N = np.column_stack([-bilinear(gx, V[:, 0], V[:, 1]), -bilinear(gy, V[:, 0], V[:, 1]), np.ones(len(V))])
        me.normals_split_custom_set_from_vertices(unit(N).tolist())


RUAS = json.loads((AQUI / "dados" / "ruas.json").read_text())["ruas"]


def ruas_ao_longo(obs):
    """UV por face pela rua medida mais perto: as fiadas de cubos atravessam a rua (foto 57) e as lajes das guias e dos passeios
    correm ao longo dela. Mais longe fica o UV do mundo."""
    linhas = [shapely.LineString(r["eixo"]) for r in RUAS if len(r["eixo"]) >= 2]
    larg = [np.array(r["largura"]) for r in RUAS if len(r["eixo"]) >= 2]
    arv = shapely.STRtree(linhas)
    largo = ep.LARGO_PN.buffer(0.3)
    for nome, ob in obs.items():
        if nome not in ("calcada", "escadas", "guia", "lajeado"):
            continue
        m = PALETA[nome]["metros"]
        me = ob.data
        V = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        lv = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", lv)
        cen = V[lv].reshape(-1, 3, 3).mean(1)[:, :2]
        idx, dist = arv.query_nearest(shapely.points(cen), return_distance=True, all_matches=False)
        uv = (V[lv, :2] / m).astype(np.float64)
        alcance = 3.0 if nome == "lajeado" else 5.0
        no_largo = shapely.contains_xy(largo, cen[:, 0], cen[:, 1])
        for k, i in zip(idx[0], idx[1]):
            if dist[k] > alcance or no_largo[k]:
                continue
            L = linhas[i]
            s0 = L.project(shapely.Point(*cen[k]))
            t = unit(np.array(L.interpolate(min(s0 + 1.0, L.length)).coords[0]) - np.array(L.interpolate(max(s0 - 1.0, 0)).coords[0]))
            n = np.array([-t[1], t[0]])
            o = np.array(L.interpolate(s0).coords[0])
            hw = float(larg[i][min(int(s0), len(larg[i]) - 1)]) / 2
            lado = 1.0 if np.dot(cen[k] - o, n) >= 0 else -1.0
            q = V[lv[k * 3:k * 3 + 3], :2] - o
            u_, v_ = s0 + q @ t, q @ n
            uv[k * 3:k * 3 + 3] = np.column_stack({"guia": (u_, lado * v_ - (hw - 0.45)), "lajeado": (u_, v_)}.get(nome, (v_, u_))) / m
        me.uv_layers[0].data.foreach_set("uv", uv.astype(np.float32).ravel())


def lancis(ctx, cl, Z):
    """Lancil de granito nas fronteiras entre cubos e lajeado, à volta dos canteiros e do asfalto do parque."""
    perto = ep.DISCO.buffer(-0.5)
    m = Malha(["lisa_env"])
    larg, alt, total = 0.16, 0.09, 0.0
    lin = []
    for a, b in (("calcada", "lajeado"), ("asfalto", "calcada")):
        lin += [g for g in shapely.get_parts(shapely.union_all([x.intersection(perto) for x in kchao.lancis(cl, a, b)] or [shapely.Point()])) if g.geom_type == "LineString"]
    lin = [g for g in shapely.get_parts(shapely.line_merge(shapely.union_all(lin))) if g.length > 1.0]
    lin += [shapely.Point(x, y).buffer(r).exterior for x, y, r in ep.CANT_REDONDOS if perto.contains(shapely.Point(x, y))]
    for g in shapely.get_parts(ep.CANT_COMPRIDO.intersection(perto)):
        lin.append(g.exterior)
    for li in lin:
        co = shapely.get_coordinates(shapely.segmentize(li.simplify(0.06), 0.8))
        co = co[np.concatenate([[True], np.linalg.norm(np.diff(co, axis=0), axis=1) > 0.10])]     # sem lascas nos cantos
        t = unit(np.gradient(co, axis=0))
        n = np.stack([-t[:, 1], t[:, 0]], 1)
        e, d = co - n * larg / 2, co + n * larg / 2
        zt = np.maximum(bilinear(Z, *e.T), bilinear(Z, *d.T)) + alt
        degrau_ = np.abs(bilinear(Z, *(co - n * 0.3).T) - bilinear(Z, *(co + n * 0.3).T)) > 0.6      # em cima de um muro de suporte não há lancil
        for i in range(len(co) - 1):
            if degrau_[i] or degrau_[i + 1]:
                continue
            q = np.array([e[i], e[i + 1], d[i + 1], d[i]])
            a, b = np.roll(q, -1, 0) - q, np.roll(q, -2, 0) - np.roll(q, -1, 0)
            c = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
            if np.abs(np.sign(c).sum()) < 4:
                continue        # canto apertado: os lados cruzavam-se
            bloco(m, [(*e[i], zt[i] - 0.4), (*e[i + 1], zt[i + 1] - 0.4), (*d[i + 1], zt[i + 1] - 0.4), (*d[i], zt[i] - 0.4),
                      (*e[i], zt[i]), (*e[i + 1], zt[i + 1]), (*d[i + 1], zt[i + 1]), (*d[i], zt[i])], "lisa_env", (0.62, 0.61, 0.57))
        total += li.length
    m.objeto("Lancis", ctx.MATS, "caminhos", ctx.GRUPOS["Terreno"])
    ctx.anotar("lancis", metros=round(total, 1))


def base(ctx, Z):
    """Saia da base redonda, com o bordo de cima à cota do chão."""
    zb = float(Z[shapely.contains_xy(ep.DISCO, X, Y)].min()) - 1.5
    c = np.array(shapely.segmentize(ep.DISCO.exterior, 1.0).coords)[:-1]
    if not ep.DISCO.exterior.is_ccw:
        c = c[::-1]
    z = bilinear(Z, *c.T)
    n = len(c)
    V = np.vstack([np.column_stack([c, np.full(n, zb)]), np.column_stack([c, z])])
    F = [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)] + [tuple(range(n))[::-1]]
    me = bpy.data.meshes.new("base")
    me.from_pydata(V.tolist(), [], F)
    me.materials.append(ctx.MATS["base"])
    ob = bpy.data.objects.new("base", me)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = ctx.GRUPOS["Terreno"]
