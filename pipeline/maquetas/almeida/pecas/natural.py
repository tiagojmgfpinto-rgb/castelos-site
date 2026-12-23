"""Chão natural (erva, prado seco, lavrado, terra dos caminhos, rocha rasa) numa só textura, tirada da ortofoto de 2025
da DGT limpa e recolorida, como em Peniche e Lindoso: nada de ortofoto drapeada.

1. ficam de fora os telhados, as copas, os carros, as sombras compridas dos muros e a pedra; esses sítios enchem-se com
   a cor do terreno vizinho, cada vez mais longe até haver alguma;
2. a cor de cada sítio (mais verde, mais palha, mais terra, mais clara) escolhe um tom de uma paleta curta medida nas
   fotografias do drone (condicoes.json, M07); o contorno dos campos, dos caminhos e dos pés de posto é o da ortofoto;
3. por cima vai o grão de erva fina de 8 m e, no visor, o relevo de 3 m.
As faces a mais de 57° são `chao_encosta`: a planta não as pode vestir sem esticar."""
import inspect
import math
from pathlib import Path

import numpy as np
import shapely
from PIL import Image
from scipy import ndimage as ndi

from kit import solo
from kit.geometria import normais
from kit.materiais import MATS, material
from kit.texturas import imagem

from . import acabamento as ac
from . import base as b
from .base import K

ORTO = Path(__file__).resolve().parents[1] / "dados" / "orto2025.jpg"
NATURAIS = ("relva", "erva", "mato", "terra", "rocha")
PX = 4.0          # píxeis por metro da ortofoto
# cor do solo pela razão vermelho/verde da ortofoto (0 = erva dos fossos, 1 = campo lavrado), com os tons das
# fotografias aéreas (G-009, G-015, G-207): a ortofoto tem uma dominante azulada e não serve de cor
PAL = [(0.0, "#646a4e"), (0.30, "#707055"), (0.55, "#7b735a"), (0.78, "#7e715b"), (1.0, "#8b7a63")]
CLARO = "#ada087"
# campos lavrados a nascente, a nordeste e a sudoeste (contorno lido na ortofoto, em píxeis de 1500 = 960 m; o bordo fino é o
# da própria cor da ortofoto) e a direção dos regos, em graus a contar do norte da ortofoto
LAVRADOS = [([(1180, 378), (1300, 362), (1412, 390), (1436, 500), (1444, 722), (1345, 735), (1250, 665), (1230, 590), (1262, 480), (1225, 420)], 4),
            ([(1118, 92), (1200, 108), (1276, 190), (1284, 222), (1202, 354), (1128, 362), (1108, 200)], 8),
            ([(338, 1250), (400, 1188), (500, 1195), (552, 1300), (552, 1420), (520, 1395)], -48),
            ([(50, 915), (210, 985), (372, 1045), (345, 1185), (300, 1165), (190, 1075)], -60)]
LAVRADO = "#6d5a48"
TINTAS = []       # (polígono, cor, peso): zonas em que uma peça sabe a cor do chão melhor do que a ortofoto


SOLO = None


def cor_solo(x, y):
    """Cor (linear) do solo natural na planta, para as faixas de terra das outras peças não terem outro tom."""
    r, x0, y0, L = SOLO
    k = r.shape[0]
    return r[np.clip(((1 - (np.asarray(y) - y0) / L) * k).astype(int), 0, k - 1), np.clip(((np.asarray(x) - x0) / L * k).astype(int), 0, k - 1)]


def para_orto(x, y):
    """Cena -> (coluna, linha) da ortofoto (inversa de base.tm)."""
    x, y = np.asarray(x) - 0.117, np.asarray(y) - 0.22
    X, Y = x * b._C - y * b._S, x * b._S + y * b._C
    return (X + 480) * PX - 0.5, (480 - Y) * PX - 0.5


def quadro():
    x0, y0, x1, y1 = K.CONTORNO.bounds
    L = max(x1 - x0, y1 - y0) + 2
    return (x0 + x1 - L) / 2, (y0 + y1 - L) / 2, L


def _raster(g, n, x0, y0, L):
    """Máscara (n x n, norte em cima) de um polígono."""
    from PIL import ImageDraw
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


def solo_limpo(naturais, tapar, n):
    x0, y0, L = quadro()
    m = 2048
    gx, gy = np.meshgrid(x0 + (np.arange(m) + 0.5) / m * L, y0 + (1 - (np.arange(m) + 0.5) / m) * L)
    O = ac.lin(np.asarray(Image.open(ORTO).convert("RGB"), np.float32) / 255).astype(np.float32)
    c, l_ = para_orto(gx, gy)
    A = np.stack([ndi.map_coordinates(ndi.gaussian_filter(O[..., k], 0.8), [l_, c], order=1, mode="nearest") for k in range(3)], -1)
    lum = A @ ac.LUM
    bom = _raster(naturais.buffer(-0.5), m, x0, y0, L) & ~_raster(tapar, m, x0, y0, L)
    # sombras e copas: bem mais escuro do que o terreno à volta (mediana de c. 40 m); carros e pedra: bem mais claro
    peq = lum[::8, ::8]
    med = ndi.zoom(ndi.percentile_filter(np.where(bom[::8, ::8], peq, np.nan_to_num(np.median(peq[bom[::8, ::8]]))), 60, size=13), 8, order=1)[:m, :m]
    verde = A[..., 1] - (A[..., 0] + A[..., 2]) / 2
    mau = (lum < 0.62 * med) | (lum < 0.022)
    telha = (A[..., 0] > 1.9 * A[..., 1]) & (A[..., 0] > 0.15)
    mau = ndi.binary_dilation(ndi.binary_opening(mau, iterations=1), iterations=4) | ndi.binary_dilation(telha | (lum > 0.50), iterations=2)
    bom &= ~mau
    cor, falta = np.zeros_like(A), np.ones(lum.shape, bool)
    for s in (1.0, 3.0, 9.0, 30.0, 90.0):
        p = ndi.gaussian_filter(bom.astype(np.float32), s)
        q = np.stack([ndi.gaussian_filter(A[..., k] * bom, s) for k in range(3)], -1) / np.maximum(p, 1e-5)[..., None]
        k = falta & (p > (0.30 if s < 12 else 0.03))
        cor[k], falta[k] = q[k], False
    cor[falta] = A[bom].mean(0)
    # costura dos remendos: alisa-se só onde se encheu
    liso = np.stack([ndi.gaussian_filter(cor[..., k], 5) for k in range(3)], -1)
    w = np.clip(ndi.gaussian_filter((~bom).astype(np.float32), 3) * 1.3, 0, 1)[..., None]
    cor = cor * (1 - w) + liso * w
    det = np.where(bom, lum / np.maximum(cor @ ac.LUM, 1e-4), 1.0)
    det = 1 + (np.clip(det, 0.7, 1.45) - 1) * ndi.gaussian_filter(bom.astype(np.float32), 1.0)
    Lc = cor @ ac.LUM
    lo, hi = np.quantile(Lc[bom], [0.03, 0.97])
    t = np.clip((Lc - lo) / (hi - lo), 0, 1)
    x = np.clip((ndi.gaussian_filter(cor[..., 0] / np.maximum(cor[..., 1], 1e-4), 1.0) - 0.44) / 0.50, 0, 1)
    base = np.stack([np.interp(x, [p_[0] for p_ in PAL], [ac.lin(ac.hexa(p_[1]))[k] for p_ in PAL]) for k in range(3)], -1)
    base = base * (0.80 + 0.45 * t)[..., None]
    k = (np.clip((t - 0.80) / 0.20, 0, 1) * 0.85)[..., None]
    base = base * (1 - k) + ac.lin(ac.hexa(CLARO)) * k
    for g_, c_, w_ in TINTAS:
        k = (ndi.gaussian_filter(_raster(g_, m, x0, y0, L).astype(np.float32), 3.0) * w_)[..., None]
        lum_ = (base @ ac.LUM / max((ac.lin(ac.hexa(c_)) @ ac.LUM), 1e-4))[..., None]
        base = base * (1 - k) + ac.lin(ac.hexa(c_)) * np.clip(lum_, 0.7, 1.3) ** 0.5 * k
    # lavrados: castanho escuro e quente, onde a ortofoto não é verde, com regos de 1,6 m e as passadas da máquina
    pxm = lambda q: b.tm((q[0] * 0.64 - 480, 480 - q[1] * 0.64))      # noqa: E731
    lav = np.zeros((m, m), np.float32)
    regos = np.zeros((n, n), np.float32)
    for q_, ang in LAVRADOS:
        g_ = shapely.Polygon([pxm(c) for c in q_])
        k = ndi.gaussian_filter(_raster(g_.buffer(-1.5), m, x0, y0, L).astype(np.float32), 1.6) * np.clip((ndi.gaussian_filter(x, 2.0) - 0.40) / 0.35, 0, 1) * 0.9
        lav = np.maximum(lav, k)
        d = np.array(pxm((100 * math.sin(math.radians(ang)), -100 * math.cos(math.radians(ang))))) - np.array(pxm((0, 0)))
        d = d / np.linalg.norm(d)
        i0, i1 = (np.clip([(1 - (g_.bounds[3] - y0) / L) * n, (1 - (g_.bounds[1] - y0) / L) * n], 0, n)).astype(int)
        j0, j1 = (np.clip([(g_.bounds[0] - x0) / L * n, (g_.bounds[2] - x0) / L * n], 0, n)).astype(int)
        gx2, gy2 = np.meshgrid(x0 + (np.arange(j0, j1) + 0.5) / n * L, y0 + (1 - (np.arange(i0, i1) + 0.5) / n) * L)
        s_ = -gx2 * d[1] + gy2 * d[0]
        torto = 0.5 * np.sin((gx2 * d[0] + gy2 * d[1]) / 23.0) + 0.3 * np.sin((gx2 * d[0] + gy2 * d[1]) / 9.0)
        r_ = 0.30 * np.sin((s_ + torto) * 2 * math.pi / 1.6) + 0.14 * np.sin((s_ + torto) * 2 * math.pi / 9.6) + 0.10 * np.sin((s_ + torto) * 2 * math.pi / 3.2 + 1)
        dentro = _raster(g_, n, x0, y0, L)[i0:i1, j0:j1]
        regos[i0:i1, j0:j1] = np.where(dentro, r_, regos[i0:i1, j0:j1])
    lum_ = (base @ ac.LUM / (base @ ac.LUM)[lav > 0.5].mean())[..., None] if (lav > 0.5).any() else 1.0
    base = base * (1 - lav[..., None]) + ac.lin(ac.hexa(LAVRADO)) * np.clip(lum_, 0.7, 1.35) ** 0.8 * lav[..., None]
    big = lambda a: np.asarray(Image.fromarray(a.astype(np.float32)).resize((n, n), Image.BICUBIC))  # noqa: E731
    base = np.stack([big(base[..., k]) for k in range(3)], -1)
    det = big(det)
    mancha, fina = ac.ruido_p(n, 60, 3, 4), ac.ruido_p(n, 220, 4, 3)
    base = base * (0.86 + 0.28 * mancha)[..., None]
    k = np.clip((fina - 0.52) / 0.2, 0, 1)[..., None] * 0.25          # tufos secos, sem contorno
    base = base * (1 - k) + base * np.array([1.22, 1.12, 0.92]) * k
    e, _ = solo.textura_erva_fina(1024, 8.0, 19)
    e = ac.lin(e).astype(np.float32)
    e /= e.reshape(-1, 3).mean(0)
    i = (np.arange(n) / (n / L * 8.0) * 1024).astype(int) % 1024
    gr = ndi.gaussian_filter(e, (0.9, 0.9, 0))[np.ix_(i, i)]
    base = base * (0.60 + 0.40 * np.clip(gr, 0.35, 2.0)) * np.clip(det, 0.75, 1.35)[..., None] ** 0.8
    # grão ao píxel (c. 0,2 m): relva curta e palha, para o chão não se ler esborratado de perto
    rg = np.random.default_rng(77)
    g1 = ndi.gaussian_filter(rg.normal(0, 1, (n, n)).astype(np.float32), (0.7, 0.45), mode="wrap")
    g1 /= g1.std()
    palha = np.clip((g1 - 0.9) / 0.8, 0, 1)[..., None]
    base = base * np.clip(1 + 0.13 * g1, 0.6, 1.5)[..., None] * (1 + palha * np.array([0.22, 0.15, 0.02]))
    base = base * (1 + regos * np.clip(big(lav), 0, 1))[..., None]
    return np.clip(base, 0, 1) ** (1 / 2.2), np.zeros((8, 8))


def vestir_solo(obs, classes, n=4096):
    """Um só material (chao_solo) nas classes naturais e chao_encosta nas faces a mais de 57°."""
    nat = shapely.union_all([classes[k] for k in NATURAIS if k in classes])
    arv = [shapely.Point(x, y).buffer(float(np.clip(r, 1, 6.5)) + 0.7, quad_segs=3) for x, y, _, _, r in K.LID["arvores"]]
    esc = [shapely.LineString(d["xy"] + d["nr"] * (np.asarray(d["a"])[:, None] - 1.0)).buffer(2.8).union(shapely.LineString(d["xy"]).buffer(2.0)) for d in K.ESC_DADOS]
    casas = [shapely.Polygon(K.geom(f)).buffer(2.0) for f in K.F["edificios"] if f["geometria"]["type"] == "Polygon"]
    tapar = shapely.union_all(arv + esc + casas + [g.buffer(1.0) for g in b.BURACOS])
    chave = ["solo", n, inspect.getsource(solo_limpo), PAL, CLARO, [(round(g.area, 1), c, w) for g, c, w in TINTAS], round(nat.area, 1), round(tapar.area, 1), ORTO.stat().st_size, LAVRADOS, LAVRADO]
    t, _ = ac.guardar(chave, lambda: solo_limpo(nat, tapar, n))
    x0, y0, L = quadro()
    mt = material("chao_solo", (1, 1, 1), 0.97, imagem("chao_solo", t[::-1]), vcor=True)
    nt = mt.node_tree
    uvn, tn, nm = nt.nodes.new("ShaderNodeUVMap"), nt.nodes.new("ShaderNodeTexImage"), nt.nodes.new("ShaderNodeNormalMap")
    uvn.uv_map = nm.uv_map = "Pormenor"
    _, rel = solo.textura_erva_fina(1024, 3.0, 19)
    tn.image = imagem("chao_solo_n", normais(ac._reduz(np.asarray(rel, float), 2 * ac.ESC), 3.0))
    tn.image.colorspace_settings.name = "Non-Color"
    nt.links.new(uvn.outputs["UV"], tn.inputs["Vector"])
    nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], nt.nodes["Principled BSDF"].inputs["Normal"])
    if "chao_encosta" not in MATS:
        material("chao_encosta", ac.hexa("#7c7450"), 0.97)
    import bpy
    import bmesh
    # um só objeto: os bordos entre classes naturais deixam de existir
    alvo = [obs.pop(k) for k in NATURAIS if k in obs]
    bm = bmesh.new()
    for o in alvo:
        bm.from_mesh(o.data)
    me = bpy.data.meshes.new("chao_solo")
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.003)
    bm.to_mesh(me)
    bm.free()
    pai = alvo[0].parent
    for o in alvo:
        bpy.data.objects.remove(o, do_unlink=True)
    ob = bpy.data.objects.new("Chao_solo", me)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent, ob["elemento"] = pai, "terreno"
    me.materials.clear()
    me.materials.append(mt), me.materials.append(MATS["chao_encosta"])
    V, lv = np.empty(len(me.vertices) * 3, np.float32), np.empty(len(me.loops), np.int32)
    me.vertices.foreach_get("co", V), me.loops.foreach_get("vertex_index", lv)
    V = V.reshape(-1, 3)
    nf = len(me.polygons)
    nr = np.empty(nf * 3, np.float32)
    me.polygons.foreach_get("normal", nr)
    nr = nr.reshape(-1, 3)
    ing = nr[:, 2] < math.cos(math.radians(57))
    me.polygons.foreach_set("material_index", ing.astype(np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(nf, bool))
    pol = np.repeat(np.arange(nf), 3)
    P, N = V[lv].astype(float), nr[pol].astype(float)
    uv = np.stack([(P[:, 0] - x0) / L, (P[:, 1] - y0) / L], 1)
    h = np.maximum(np.hypot(N[:, 0], N[:, 1]), 1e-6)
    i = ing[pol]
    uv[i] = np.stack([(P[:, 0] * -N[:, 1] + P[:, 1] * N[:, 0]) / h, P[:, 2] / np.maximum(h, 0.5)], 1)[i] / 8.0
    for u in list(me.uv_layers):
        me.uv_layers.remove(u)
    u0 = me.uv_layers.new(name="UVMap")
    u0.data.foreach_set("uv", uv.astype(np.float32).ravel())
    me.uv_layers.new(name="Pormenor").data.foreach_set("uv", (P[:, :2] / 3.0).astype(np.float32).ravel())
    me.uv_layers.active = me.uv_layers["UVMap"]
    global SOLO
    SOLO = (ndi.gaussian_filter(ac.lin(t[::4, ::4]), (3, 3, 0)), x0, y0, L)
    # cor por vértice: nas encostas, a cor da textura no sítio, para o talude não mudar de tom no bordo
    col = np.ones((len(lv), 3))
    if i.any():
        k = t.shape[0]
        r_ = ndi.gaussian_filter(ac.lin(t[::4, ::4]), (3, 3, 0))
        k = r_.shape[0]
        s_ = r_[np.clip(((1 - (P[i, 1] - y0) / L) * k).astype(int), 0, k - 1), np.clip(((P[i, 0] - x0) / L * k).astype(int), 0, k - 1)]
        ac.imagens("encosta")
        col[i] = np.clip(s_ / ac.MEDIAS["encosta"], 0, 1)
    for a in list(me.color_attributes):
        me.color_attributes.remove(a)
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
    ca.data.foreach_set("color", np.hstack([col, np.ones((len(lv), 1))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca
    ti, tn2, _ = ac.imagens("encosta")
    MATS["chao_encosta"] = me.materials[1] = material("chao_encosta", (1, 1, 1), 0.98, ti, vcor=True, normal=tn2)
    print(f"  chão natural: {nf} triângulos, {int(ing.sum())} em encosta")
    return ob
