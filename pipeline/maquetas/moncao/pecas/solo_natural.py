"""Chão natural de Monção (relva, erva, terra dos caminhos, campo da feira) numa só textura, tirada da ortofoto de 2025 da
DGT limpa e recolorida, como em Almeida e Peniche: nada de ortofoto drapeada.

1. ficam de fora telhados, copas, carros, sombras e muros; esses sítios enchem-se com a cor do terreno vizinho ao sol;
2. a cor de cada sítio (mais verde, mais seca, mais terra) escolhe um tom de uma paleta curta, medida nas fotografias de
   dia (condicoes.json, M06); da ortofoto fica o desenho dos relvados, dos carreiros e da terra gasta;
3. por cima vai grão de erva e, no visor, o relevo de 3 m.
As faces a mais de 57° levam a textura pela face (`chao_encosta`): a planta não as pode vestir sem esticar."""
import inspect
import math

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from kit import solo
from kit.chao_blender import pfbm
from kit.geometria import normais
from kit.materiais import MATS, material
from kit.texturas import imagem

from .base import DADOS, K
from .pedra import LUM, guardar, hexa, lin

ORTO = DADOS / "orto2025.jpg"
X0, Y1, LADO = -512.0, 467.0, 934.0          # enquadramento da ortofoto na cena
# (vermelho − verde da ortofoto, em sRGB de 0 a 255; cor)
PAL = [(-22, "#5f7139"), (-14, "#708044"), (-7, "#848a50"), (0, "#978f60"), (9, "#a7936c"), (22, "#b39d78")]
CLARO = "#c9b996"
RELVA = "#7e9147"                            # relva tratada (terraplenos, praças), M06
SOLO = None


def quadro():
    x0, y0, x1, y1 = K.CONTORNO.bounds
    L = max(x1 - x0, y1 - y0) + 2
    return (x0 + x1 - L) / 2, (y0 + y1 - L) / 2, L


def raster(g, n, x0, y0, L):
    im = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(im)
    f = lambda c: [tuple(q) for q in np.column_stack([(np.asarray(c)[:, 0] - x0) / L * n, (1 - (np.asarray(c)[:, 1] - y0) / L) * n])]
    for p in shapely.get_parts(g):
        if p.geom_type != "Polygon" or p.area < 0.05:
            continue
        d.polygon(f(p.exterior.coords), fill=255)
        for r in p.interiors:
            d.polygon(f(r.coords), fill=0)
    return np.asarray(im) > 127


def solo_limpo(naturais, tapar, relvado, n):
    x0, y0, L = quadro()
    m = 2048
    gx, gy = np.meshgrid(x0 + (np.arange(m) + 0.5) / m * L, y0 + (1 - (np.arange(m) + 0.5) / m) * L)
    O = np.asarray(Image.open(ORTO).convert("RGB"), np.float32)
    k = O.shape[0] / LADO
    c, r = (gx - X0) * k - 0.5, (Y1 - gy) * k - 0.5
    A = np.stack([ndi.map_coordinates(ndi.gaussian_filter(O[..., j], 1.0), [r, c], order=1, mode="nearest") for j in range(3)], -1)
    lum = A.mean(-1)
    bom = raster(naturais.buffer(-0.7), m, x0, y0, L) & ~raster(tapar, m, x0, y0, L)
    peq = np.where(bom[::8, ::8], lum[::8, ::8], np.median(lum[bom]))
    med = ndi.zoom(ndi.percentile_filter(peq, 60, size=13), 8, order=1)[:m, :m]
    dif = A[..., 0] - A[..., 1]
    mau = (lum < 0.72 * med) | (lum < 62)                                                # sombras e copas
    mau = ndi.binary_dilation(ndi.binary_opening(mau), iterations=3)
    mau |= ndi.binary_dilation((lum > 212) | (dif > 34) | (A[..., 2] > A[..., 0] + 22) & (lum > 95), iterations=2)   # carros, telhas, plásticos
    bom &= ~mau
    val = np.stack([dif, lum], -1)
    cheio, falta = np.zeros_like(val), np.ones(lum.shape, bool)
    for s in (0.8, 3.0, 9.0, 30.0, 90.0):
        p = ndi.gaussian_filter(bom.astype(np.float32), s)
        q = np.stack([ndi.gaussian_filter(val[..., j] * bom, s) for j in range(2)], -1) / np.maximum(p, 1e-5)[..., None]
        z = falta & (p > (0.35 if s < 12 else 0.03))
        cheio[z], falta[z] = q[z], False
    cheio[falta] = val[bom].mean(0)
    w = np.clip(ndi.gaussian_filter((~bom).astype(np.float32), 3) * 1.3, 0, 1)[..., None]
    cheio = cheio * (1 - w) + np.stack([ndi.gaussian_filter(cheio[..., j], 6) for j in range(2)], -1) * w
    # nódoas largas nos sítios cheios, para não ficarem lisos
    cheio[..., 0] += w[..., 0] * (pfbm(m, 60, 5, 4) - 0.5) * 16
    cheio[..., 1] += w[..., 0] * (pfbm(m, 90, 6, 4) - 0.5) * 26
    x = cheio[..., 0]
    base = np.stack([np.interp(x, [p[0] for p in PAL], [lin(hexa(p[1]))[j] for p in PAL]) for j in range(3)], -1)
    lo, hi = np.quantile(cheio[..., 1][bom], [0.04, 0.97])
    t = np.clip((cheio[..., 1] - lo) / (hi - lo), 0, 1)
    base = base * (0.74 + 0.52 * t)[..., None]
    k_ = (np.clip((t - 0.78) / 0.22, 0, 1) * np.clip((x + 6) / 10, 0, 1) * 0.85)[..., None]
    base = base * (1 - k_) + lin(hexa(CLARO)) * k_
    # palha: manchas de erva seca de 10 a 40 m e, dentro delas, de palmo (ortofoto e fotografias 10 e 11)
    pa = np.clip((0.65 * pfbm(m, 34, 12, 4) + 0.35 * pfbm(m, 240, 13, 3) - 0.47) / 0.16, 0, 1)[..., None] * 0.27
    base = base * (1 - pa) + lin(hexa("#a89868")) * (0.80 + 0.4 * t)[..., None] * pa
    g_ = (ndi.gaussian_filter(raster(relvado, m, x0, y0, L).astype(np.float32), 1.2) * 0.60)[..., None]
    base = base * (1 - g_) + lin(hexa(RELVA)) * (0.86 + 0.28 * t)[..., None] * g_
    big = lambda a: np.asarray(Image.fromarray(a.astype(np.float32)).resize((n, n), Image.BICUBIC))  # noqa: E731
    base = np.stack([big(base[..., j]) for j in range(3)], -1)
    base = base * (0.90 + 0.20 * pfbm(n, 150, 3, 4))[..., None]
    tufo = np.clip((pfbm(n, 420, 4, 3) - 0.53) / 0.2, 0, 1)[..., None] * 0.30
    base = base * (1 - tufo) + base * np.array([1.18, 1.10, 0.90]) * tufo
    e = lin(solo.textura_erva_fina(1024, 8.0, 19)[0]).astype(np.float32)
    e /= e.reshape(-1, 3).mean(0)
    i = (np.arange(n) / (n / L * 8.0) * 1024).astype(int) % 1024
    base = base * (0.60 + 0.40 * np.clip(ndi.gaussian_filter(e, (0.9, 0.9, 0))[np.ix_(i, i)], 0.35, 2.0))
    g1 = ndi.gaussian_filter(np.random.default_rng(77).normal(0, 1, (n, n)).astype(np.float32), (0.7, 0.45), mode="wrap")
    base = base * np.clip(1 + 0.13 * g1 / g1.std(), 0.6, 1.5)[..., None]
    # relvados: mancha larga e tufos sem direção; o ruído em quadrícula e o grão fino,
    # que o WebP parte em blocos, liam-se como riscas na diagonal nos terraplenos (o grão de perto vem do relevo)
    def redondo(px, semente):
        m_ = n // 4 if px > 12 else n
        r_ = ndi.gaussian_filter(np.random.default_rng(semente).normal(0, 1, (m_, m_)).astype(np.float32), px * m_ / n, mode="wrap")
        return np.clip(big(r_ / r_.std()), -2.5, 2.5)
    rv = np.clip(big(ndi.gaussian_filter(raster(relvado, m, x0, y0, L).astype(np.float32), 1.2)), 0, 1)[..., None]
    liso = lin(hexa(RELVA)) * (1.0 + 0.09 * redondo(40, 31) + 0.09 * redondo(11, 32) + 0.10 * redondo(4.5, 33) + 0.13 * redondo(2, 34) + 0.13 * redondo(1.1, 37))[..., None]
    seca = np.clip(0.30 + 0.22 * redondo(24, 35) + 0.20 * redondo(6, 36), 0, 1)[..., None] * 0.35                # erva seca em nódoas
    liso = liso * (1 - seca) + lin(hexa("#a89868")) * seca
    liso = liso * (0.90 + 0.20 * big(ndi.gaussian_filter(t, 12)))[..., None]
    base = base * (1 - 0.92 * rv) + liso * 0.92 * rv
    return np.clip(base, 0, 1) ** (1 / 2.2), np.zeros((8, 8), np.float32)


def terrapleno():
    """Relva dos topos (capas de terra, canteiro da rotunda), UV em metros."""
    from . import arq
    n = 1024
    t, h = solo.textura_erva_fina(n, 6.0, 19)
    # sem manchas largas: repetidas de 3 em 3 metros liam-se como riscas na diagonal ao longo dos terraplenos
    med = np.stack([ndi.gaussian_filter(t[..., k], n / 6.0 * 0.22, mode="wrap") for k in range(3)], -1)
    t = t / np.maximum(med, 1e-3)
    t = 1 + (t / t.reshape(-1, 3).mean(0) - 1) * 0.8
    t = np.clip(t * np.array(hexa(RELVA)), 0, 1)
    arq.material("terrapleno", (1, 1, 1), 0.97, K.imagem("relva_topo", t), K.imagem("relva_topo_n", normais(np.asarray(h, float), 2.0)), 6.0, 0.5)


def mosaico(n=1024, sub=2):
    """Calçada portuguesa da Praça Deu-la-Deu (drone D-AP): leques em escama de 2,9 m, metade escura e metade clara, com os
    cubos de 11 cm marcados. A imagem cobre `sub` leques em cada sentido, com a v para cima."""
    r = np.random.default_rng(8)
    W = 2.9
    u, v = np.meshgrid((np.arange(n) + 0.5) / n * sub, (np.arange(n) + 0.5) / n * sub)     # em leques, v a subir
    # escama: disco de raio 0,5 com centro em (i + 0,5·(j mod 2), j/2); ganha a de baixo (o topo redondo fica à vista)
    lado = np.zeros((n, n))
    aro = np.zeros((n, n))
    feito = np.zeros((n, n), bool)
    for j in range(-2, 2 * sub + 2):
        cu = (u - 0.5 * (j % 2)) % 1.0
        du, dv = cu - np.round(cu), v - j / 2
        d = np.hypot(du, dv)
        k = (d <= 0.5) & ~feito
        lado[k], aro[k] = (du[k] > 0), d[k]
        feito |= k
    px = n / (sub * W)
    # cubos: Voronoi miúdo por grelha tremida
    q = int(sub * W / 0.115)
    pts = (np.stack(np.meshgrid(np.arange(q), np.arange(q)), -1).reshape(-1, 2) + 0.5 + r.uniform(-0.22, 0.22, (q * q, 2))) / q * n
    from scipy.spatial import cKDTree
    arv = cKDTree(pts, boxsize=n)
    yy, xx = np.mgrid[0:n, 0:n] + 0.5
    d2, id_ = arv.query(np.column_stack([xx.ravel(), yy.ravel()]), k=2)
    jun = np.clip(((d2[:, 1] - d2[:, 0]).reshape(n, n) - 0.012 * px) / (0.02 * px), 0, 1)
    c_ = pts[id_[:, 0]].astype(int) % n                     # cada cubo tem uma só cor
    esc = lado[c_[:, 1], c_[:, 0]].reshape(n, n) < 0.5
    tom = np.exp(r.normal(0, 0.10, q * q))[id_[:, 0]].reshape(n, n)
    borda = (np.abs(aro[c_[:, 1], c_[:, 0]].reshape(n, n) - 0.47) < 0.03)
    cor = np.where(esc[..., None], lin(hexa("#7f8483")), lin(hexa("#d8c5ae")))
    cor = np.where(borda[..., None], cor * 0.90, cor) * tom[..., None]
    cor = cor * (0.55 + 0.45 * jun)[..., None]
    from . import arq
    ang = math.atan2(53.0, -25.0) - math.pi / 2                     # os leques sobem para noroeste (eixo da fotografia)
    MATS["chao_mosaico"] = material("chao_mosaico", (1, 1, 1), 0.9, imagem("chao_mosaico", np.clip(cor, 0, 1) ** (1 / 2.2)), vcor=True,
                                    normal=imagem("chao_mosaico_n", normais(jun, 1.5)), forca=0.5)
    return ang, sub * W


def adro(n):
    """Lajes grandes de granito do adro da Matriz (foto 81), em panos de direções diferentes (pedra.lajes_adro)."""
    from . import pedra
    t, h = guardar(["adro", n, inspect.getsource(pedra.lajes_adro), inspect.getsource(pedra.patina)], lambda: pedra.lajes_adro(n))
    MATS["chao_adro"] = material("chao_adro", (1, 1, 1), 0.92, imagem("chao_adro", np.clip(t * np.array([0.76, 0.69, 0.61]), 0, 1)), vcor=True, normal=imagem("chao_adro_n", normais(h, 3.0)), forca=0.8)


def rodar_lajes(ob, zonas, metros):
    """UV do lajeado alinhada com cada porta: zonas = [(polígono, graus)]."""
    me = ob.data
    co, lv = np.empty(len(me.vertices) * 3), np.empty(len(me.loops), int)
    me.vertices.foreach_get("co", co), me.loops.foreach_get("vertex_index", lv)
    P = co.reshape(-1, 3)[lv]
    C = P.reshape(-1, 3, 3).mean(1)
    a = np.zeros(len(C))
    for g, graus in zonas:
        a[shapely.contains_xy(g.buffer(0.05), C[:, 0], C[:, 1])] = math.radians(graus)
    a = np.repeat(a, 3)
    u = np.column_stack([P[:, 0] * np.cos(a) + P[:, 1] * np.sin(a), -P[:, 0] * np.sin(a) + P[:, 1] * np.cos(a)]) / metros
    me.uv_layers[0].data.foreach_set("uv", u.astype(np.float32).ravel())


def rodar_uv(ob, ang, metros):
    me = ob.data
    co, lv = np.empty(len(me.vertices) * 3), np.empty(len(me.loops), int)
    me.vertices.foreach_get("co", co), me.loops.foreach_get("vertex_index", lv)
    P = co.reshape(-1, 3)[lv]
    u = np.column_stack([P[:, 0] * math.cos(ang) + P[:, 1] * math.sin(ang), -P[:, 0] * math.sin(ang) + P[:, 1] * math.cos(ang)]) / metros
    me.uv_layers[0].data.foreach_set("uv", u.astype(np.float32).ravel())


def vestir(ob, classes, relvado, casas, n):
    """Material chao_solo na classe natural; as faces a mais de 57° com a textura pela face."""
    esc = [shapely.LineString(d["xy"]).buffer(2.4) for d in K.ESC_DADOS]
    arv = [shapely.Point(a[0], a[1]).buffer(float(np.clip(a[4], 1, 6)) + 0.6, quad_segs=3) for a in K.LID["arvores"]]
    tapar = shapely.union_all(esc + arv + [c.buffer(2.0) for c in casas])
    nat = classes["relva"]
    chave = ["solo", n, inspect.getsource(solo_limpo), PAL, CLARO, RELVA, round(nat.area, 1), round(tapar.area, 1), round(relvado.area, 1), ORTO.stat().st_size]
    t, _ = guardar(chave, lambda: solo_limpo(nat, tapar, relvado, n))
    x0, y0, L = quadro()
    mt = material("chao_solo", (1, 1, 1), 0.97, imagem("chao_solo", t[::-1]), vcor=True)
    nt = mt.node_tree
    uvn, tn, nm = nt.nodes.new("ShaderNodeUVMap"), nt.nodes.new("ShaderNodeTexImage"), nt.nodes.new("ShaderNodeNormalMap")
    uvn.uv_map = nm.uv_map = "Pormenor"
    _, rel = solo.textura_erva_fina(512, 3.0, 19)
    tn.image = imagem("chao_solo_n", normais(np.asarray(rel, float), 2.2))
    tn.image.colorspace_settings.name = "Non-Color"
    nt.links.new(uvn.outputs["UV"], tn.inputs["Vector"])
    nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], nt.nodes["Principled BSDF"].inputs["Normal"])
    te, he = solo.textura_erva_fina(512, 4.0, 23)
    # sem as manchas largas: cada face tem a sua orientação de UV e as manchas saltavam de face para face (retalhos)
    te = np.asarray(te, float)
    te = te / ndi.gaussian_filter(te, (14, 14, 0), mode="wrap") * te.reshape(-1, 3).mean(0)
    te = np.clip(te * 0.52, 0, 1)
    mt2 = material("chao_encosta", (1, 1, 1), 0.98, imagem("chao_encosta", te), vcor=True, normal=imagem("chao_encosta_n", normais(np.asarray(he, float), 2.0)))
    media = lin(te).reshape(-1, 3).mean(0)
    me = ob.data
    nf, nl = len(me.polygons), len(me.loops)
    V, lv, nr = np.empty(len(me.vertices) * 3, np.float32), np.empty(nl, np.int32), np.empty(nf * 3, np.float32)
    me.vertices.foreach_get("co", V), me.loops.foreach_get("vertex_index", lv), me.polygons.foreach_get("normal", nr)
    nr = nr.reshape(-1, 3)
    ing = nr[:, 2] < math.cos(math.radians(57))
    me.materials.clear()
    me.materials.append(mt), me.materials.append(mt2)
    me.polygons.foreach_set("material_index", ing.astype(np.int32))
    pol = np.repeat(np.arange(nf), 3)
    P, N, i = V.reshape(-1, 3)[lv].astype(float), nr[pol].astype(float), ing[pol]
    uv = np.stack([(P[:, 0] - x0) / L, (P[:, 1] - y0) / L], 1)
    h = np.maximum(np.hypot(N[:, 0], N[:, 1]), 1e-6)
    uv[i] = np.stack([(P[:, 0] * -N[:, 1] + P[:, 1] * N[:, 0]) / h, P[:, 2] / np.maximum(h, 0.5)], 1)[i] / 4.0
    for u in list(me.uv_layers):
        me.uv_layers.remove(u)
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())
    me.uv_layers.new(name="Pormenor").data.foreach_set("uv", (P[:, :2] / 3.0).astype(np.float32).ravel())
    me.uv_layers.active = me.uv_layers["UVMap"]
    col = np.ones((nl, 3))
    r_ = ndi.gaussian_filter(lin(t[::4, ::4]), (3, 3, 0))
    q = r_.shape[0]
    s_ = r_[np.clip(((1 - (P[i, 1] - y0) / L) * q).astype(int), 0, q - 1), np.clip(((P[i, 0] - x0) / L * q).astype(int), 0, q - 1)]
    s_ = s_ / media
    col[i] = s_ / np.maximum(s_.max(1, keepdims=True), 1)      # cortar canal a canal deixava as faces inclinadas castanhas
    for a in list(me.color_attributes):
        me.color_attributes.remove(a)
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
    ca.data.foreach_set("color", np.hstack([col, np.ones((nl, 1))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca
    ob.name = "Chao_solo"
    print(f"  chão natural: {nf} triângulos, {int(ing.sum())} em encosta")
