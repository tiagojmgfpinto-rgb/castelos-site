"""Peniche: o solo natural (erva seca, terra e tufos da ponta poente, dos fossos e da crista das arribas) e a cor do mar.

O desenho largo vem do ortofotomapa de 2025 da DGT, mas nunca cru: tiram-se as sombras, os muros, as copas, os carros e
as tendas, preenche-se com o chão limpo à volta e a luminância que sobra é passada a uma paleta de palha, oliva seca e
terra ocre (c12, c62), com o grão da erva por cima. De perto há um mapa de normais de erva de 3 m por repetição.
"""
import json
import math

import numpy as np
import shapely
from PIL import Image
from scipy import ndimage as ndi

from kit import chao, solo
from kit import materiais as km
from kit.geometria import normais
from kit.texturas import fbm, imagem

from . import acabamento as ac
from . import arriba
from . import tracado as T
from .base import AQUI, BASE_C, BASE_R, CONTORNO, GRUPOS, MEDIDAS, NIVEL, amostra, bpy, rng
from .terreno import AGUA, D_AGUA, RELVADOS, classes_do_chao, cota_t, edificios_shp, malha_vcor

L = 2 * BASE_R + 4.0
X0, Y0 = BASE_C[0] - L / 2, BASE_C[1] - L / 2
NATURAIS = ("erva", "relva", "mato", "terra")


def ortofoto():
    """Ortofoto de 2025 em cor linear; linha 0 a norte; 4 px por metro, x de -270 e y até 215."""
    return (np.asarray(Image.open(AQUI / "dados" / "orto2025.jpg"), np.float32) / 255) ** 2.2


def ler_orto(O, x, y, ordem=1):
    r, c = (215 - np.asarray(y)) * 4 - 0.5, (np.asarray(x) + 270) * 4 - 0.5
    return np.stack([ndi.map_coordinates(O[..., k], [r, c], order=ordem, mode="nearest") for k in range(3)], -1)


def _por_classe(classes, n):
    """Rasters (n x n, linha 0 a norte) das classes naturais."""
    from PIL import ImageDraw
    out = {}
    for k in NATURAIS:
        im = Image.new("L", (n, n), 0)
        d = ImageDraw.Draw(im)
        g = classes.get(k)
        for p in (shapely.get_parts(g) if g is not None else []):
            if p.geom_type != "Polygon":
                continue

            def px(r):
                q = np.array(r.coords)[:, :2]
                return [tuple(v) for v in np.column_stack([(q[:, 0] - X0) / L * n, (1 - (q[:, 1] - Y0) / L) * n])]
            d.polygon(px(p.exterior), fill=255)
            for h in p.interiors:
                d.polygon(px(h), fill=0)
        out[k] = np.asarray(im) > 127
    return out


def solo_limpo(classes, n=4096):
    """Textura do solo natural (n x n, sRGB, norte em cima)."""
    O = ortofoto()
    m4 = 4.0
    lum = O.mean(-1)
    h, w = lum.shape
    yy, xx = np.mgrid[0:h, 0:w]
    x, y = (xx + 0.5) / m4 - 270, 215 - (yy + 0.5) / m4
    nat = shapely.union_all([classes[k] for k in NATURAIS if k in classes])
    rocha = classes.get("rocha", shapely.Polygon())
    muros = shapely.union_all([shapely.LineString([p[:2] for p in w_["pts"]]).buffer(1.6) for w_ in (*T.MURALHAS, *T.MUROS_DENTRO)])
    bom = shapely.contains_xy(nat.buffer(-0.35), x, y) & ~shapely.contains_xy(shapely.union_all([muros, edificios_shp().buffer(2.0), rocha.buffer(0.15)]), x, y)
    ls = ndi.gaussian_filter(lum, 1.5)
    verde = O[..., 1] - (O[..., 0] + O[..., 2]) / 2
    sombra = (ls < 0.075) | (ndi.gaussian_filter(verde, 2) > 0.012)
    bom &= ~ndi.binary_dilation(sombra, iterations=5)
    bom &= ~ndi.binary_dilation((lum > 0.52) | (lum < 0.05), iterations=1)
    bom &= ~((x > -4) & (x < 20) & (y > 90) & (y < 112))             # carros estacionados junto à ponta da coroa
    # a cor limpa: média das células boas à volta, cada vez mais longe até haver alguma
    cor, falta = np.zeros_like(O), np.ones(lum.shape, bool)
    for s in (1.4, 4.0, 14.0, 60.0):
        p = ndi.gaussian_filter(bom.astype(np.float32), s)
        q = np.stack([ndi.gaussian_filter(O[..., k] * bom, s) for k in range(3)], -1) / np.maximum(p, 1e-5)[..., None]
        k = falta & (p > (0.25 if s < 10 else 0.02))
        cor[k], falta[k] = q[k], False
    med = O[bom].mean(0)
    cor[falta] = med
    det = np.where(bom, lum / np.maximum(cor.mean(-1), 1e-4), 1.0)              # pormenor de 25 cm, só onde a foto é boa
    peso = ndi.gaussian_filter(bom.astype(np.float32), 1.0)
    det = 1 + (np.clip(det, 0.6, 1.6) - 1) * peso
    # para a imagem da maqueta
    c = (np.arange(n) + 0.5) / n
    gx, gy = np.meshgrid(X0 + c * L, Y0 + (1 - c) * L)
    r_, c_ = (215 - gy) * m4 - 0.5, (gx + 270) * m4 - 0.5
    le = lambda A: ndi.map_coordinates(A, [r_, c_], order=1, mode="nearest").astype(np.float32)  # noqa: E731
    larga, D = np.stack([le(cor[..., k]) for k in range(3)], -1), le(det)
    lu = larga.mean(-1)
    ocre = np.clip(((larga[..., 0] / np.maximum(larga[..., 2], 1e-4)) - 1.25) / 0.9, 0, 1)      # terra ocre onde a foto é quente
    claro = np.clip((lu - np.quantile(lum[bom], 0.15)) / (np.quantile(lum[bom], 0.9) - np.quantile(lum[bom], 0.15)), 0, 1)
    pal = lambda s: np.array(ac.hexa(s)) ** 2.2  # noqa: E731
    base = pal("#5b5338") * (1 - claro[..., None]) + pal("#98834f") * claro[..., None]           # oliva seca a palha
    base = base * (1 - 0.75 * ocre[..., None]) + pal("#93714b") * (0.75 + 0.5 * claro[..., None]) * 0.75 * ocre[..., None]
    cls = _por_classe(classes, n)
    mancha = fotos_ruido(n, 48, 3)
    for k, cor_k, forca in (("relva", "#7b7f4f", 0.65), ("mato", "#5f6440", 0.75), ("terra", "#a48a63", 0.6)):
        a = (cls[k] * forca * (0.6 + 0.8 * mancha))[..., None].clip(0, 1)
        base = base * (1 - a) + pal(cor_k) * a
    # grão: a erva fina do kit, 8 m por repetição, e pintas de calcário miúdo
    e, _ = solo.textura_erva_fina(1024, 8.0, 19)
    e = np.asarray(e, np.float32) ** 2.2
    e = e / e.reshape(-1, 3).mean(0)
    px = n / L * 8.0
    iy, ix = (np.arange(n) / px * 1024).astype(int) % 1024, (np.arange(n) / px * 1024).astype(int) % 1024
    g = ndi.gaussian_filter(e, (0.8, 0.8, 0))[np.ix_(iy, ix)]
    base = base * (0.45 + 0.55 * np.clip(g, 0.3, 2.2)) * np.clip(D, 0.7, 1.45)[..., None] ** 0.85
    base *= (0.9 + 0.2 * mancha)[..., None]
    return np.clip(base, 0, 1) ** (1 / 2.2), np.zeros((8, 8))


def fotos_ruido(n, cel, semente):
    return ac._ruido(n, cel, semente)


def vestir_solo(obs, classes, n=4096):
    """Põe a textura limpa nas classes naturais; as faces a mais de 58° são rocha."""
    import inspect
    t, _ = ac._guardar(["solo", n, inspect.getsource(solo_limpo), hash_ficheiro(AQUI / "dados" / "chao.json")], lambda: solo_limpo(classes, n))
    mt = km.material("chao_solo", (1, 1, 1), 0.96, imagem("chao_solo", t[::-1]), vcor=True)
    nt = mt.node_tree
    uvn, tn, nm = nt.nodes.new("ShaderNodeUVMap"), nt.nodes.new("ShaderNodeTexImage"), nt.nodes.new("ShaderNodeNormalMap")
    uvn.uv_map = nm.uv_map = "Pormenor"
    _, rel = solo.textura_erva_fina(1024, 3.0, 19)
    tn.image = imagem("chao_solo_n", normais(np.asarray(rel, float).reshape(512, 2, 512, 2).mean((1, 3)), 1.75))
    tn.image.colorspace_settings.name = "Non-Color"
    nm.inputs["Strength"].default_value = 1.0
    nt.links.new(uvn.outputs["UV"], tn.inputs["Vector"])
    nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], nt.nodes["Principled BSDF"].inputs["Normal"])
    km.material("chao_encosta", ac.hexa("#a99b84"), 0.95)         # acabamento.vestir põe-lhe a textura da rocha
    for nome in NATURAIS:
        ob = obs.get(nome)
        if ob is None:
            continue
        me = ob.data
        me.materials.clear()
        me.materials.append(mt)
        me.materials.append(km.MATS["chao_encosta"])
        V, lv = np.empty(len(me.vertices) * 3, np.float32), np.empty(len(me.loops), np.int32)
        me.vertices.foreach_get("co", V), me.loops.foreach_get("vertex_index", lv)
        V = V.reshape(-1, 3)
        nf = len(me.polygons)
        nr = np.empty(nf * 3, np.float32)
        me.polygons.foreach_get("normal", nr)
        nr = nr.reshape(-1, 3)
        ing = nr[:, 2] < math.cos(math.radians(58))
        me.polygons.foreach_set("material_index", ing.astype(np.int32))
        me.polygons.foreach_set("use_smooth", ~ing)
        uv = np.stack([(V[lv, 0] - X0) / L, (V[lv, 1] - Y0) / L], 1)
        me.uv_layers[0].data.foreach_set("uv", uv.astype(np.float32).ravel())
        me.uv_layers.new(name="Pormenor").data.foreach_set("uv", (V[lv, :2] / 3.0).astype(np.float32).ravel())
        me.uv_layers.active_index = 0


def hash_ficheiro(p):
    import hashlib
    return hashlib.md5(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------- mar

def cor_mar(x, y):
    """Cor (sRGB) do mar: azul-petróleo, turquesa só nos baixios de areia que a ortofoto mostra, verde-claro no fosso."""
    global _BAIXIO
    if "_BAIXIO" not in globals():
        O = ortofoto()
        r_, c_ = np.mgrid[0:O.shape[0], 0:O.shape[1]]          # só píxeis de água, a mais de 4 m da costa
        k = (amostra(D_AGUA, (c_ + 0.5) / 4 - 270, 215 - (r_ + 0.5) / 4) > 4.0).astype(np.float32)
        p = np.maximum(ndi.gaussian_filter(k, 12), 1e-3)
        O = np.stack([ndi.gaussian_filter(O[..., q] * k, 12) / p for q in range(3)], -1)[::2, ::2]
        _BAIXIO = np.stack([np.clip((O[..., 1] / np.maximum(O[..., 2], 1e-4) - 0.66) / 0.16, 0, 1), np.clip((O.mean(-1) - 0.035) / 0.05, 0, 1)])
    r, c = ((215 - y) * 4 - 0.5) / 2, ((x + 270) * 4 - 0.5) / 2
    b, luz = (ndi.map_coordinates(q, [r, c], order=1, mode="nearest") for q in _BAIXIO)
    h = np.array(ac.hexa("#335672")), np.array(ac.hexa("#477f88")), np.array(ac.hexa("#4d8470"))
    larga = fbm(x / 22, y / 22, 1.0, 71)[:, None]
    cor = h[0] * (0.84 + 0.14 * larga + 0.12 * luz[:, None]) * (1 - b[:, None]) + h[1] * b[:, None]
    fosso = shapely.contains_xy(shapely.Polygon([(62, 44), (66, 80), (110, 80), (122, 62), (99, 58), (96, 38), (80, 40)]), x, y)
    return np.where(fosso[:, None], h[2] * (0.92 + 0.16 * larga), cor)


def ondas(n=512):
    """Relevo da ondulação miúda, periódico: soma de ondas de várias direções."""
    y, x = np.mgrid[0:n, 0:n] * 2 * math.pi / n
    g, s = np.random.default_rng(9), np.zeros((n, n))
    for _ in range(140):
        a, k = g.uniform(0, 6.28), g.uniform(4, 34)
        i, j = round(k * math.cos(a)), round(k * math.sin(a))
        s += np.sin(i * x + j * y + g.uniform(0, 6.28)) / max(math.hypot(i, j), 1) ** 1.1
    return (s - s.min()) / np.ptp(s)


# ---------------------------------------------------------------- tufos, arbustos secos e pedras soltas (L12, L13)

ZONA_SE = shapely.Polygon([(-2, -62), (6, -58), (30, -26), (52, 2), (64, 14), (60, 20), (40, -4), (18, -34), (2, -50)])


# para os tufos a faixa vai até à beira da rocha (c62)
FAIXA_SE = shapely.Polygon([(-2, -62), (9, -64), (36, -32), (58, -6), (69, 9), (60, 20), (40, -4), (18, -34), (2, -50)])


def _tufo(x, y, z, r, h, g, cor, folhas=(4, 8)):
    V, F, C = [], [], []
    e = g.choice([0.85, 1.0, 1.12])          # um tom por tufo: muitos tons diferentes pesam no Draco
    for _ in range(int(g.integers(*folhas))):
        a, d = g.uniform(0, 6.283), r * math.sqrt(g.random()) * 0.55
        p = np.array([x + d * math.cos(a), y + d * math.sin(a), z - 0.04])
        t = np.array([math.cos(a + 1.57), math.sin(a + 1.57), 0]) * r * g.uniform(0.05, 0.10)
        ponta = p + np.array([math.cos(a) * r * g.uniform(0.35, 1.0), math.sin(a) * r * g.uniform(0.35, 1.0), h * g.uniform(0.6, 1.1)])
        b = len(V)
        V += [p - t, p + t, ponta]
        F += [(b + 1, b, b + 2)]
        C += [cor * 0.7 * e, cor * 0.7 * e, np.clip(cor * 1.15 * e, 0, 1)]
    return V, F, C


def _arbusto(x, y, z, r, h, g, cor, folhas):
    """Arbusto seco: raminhos e folhas miúdas a encher uma cúpula irregular, escuros por dentro e claros por fora."""
    F, V, C = [], [], []
    lobos = g.normal(0, 0.45, (4, 3)) * [r, r, 0] + g.uniform(0.62, 1.0, (4, 1)) * [0, 0, h]          # três ou quatro cabeças
    for _ in range(folhas):
        lb = lobos[g.integers(4)]
        a, e, u = g.uniform(0, 6.283), math.asin(g.uniform(0.0, 0.98)), g.uniform(0.25, 1.0) ** 0.6
        n = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)])
        q = np.array([lb[0], lb[1], 0.0]) + n * [r * 0.62, r * 0.62, lb[2]] * u
        d = n + g.normal(0, 0.55, 3) + [0, 0, 0.4]
        d *= g.uniform(0.13, 0.26) * (0.5 + 0.5 * h) / np.linalg.norm(d)
        t = np.cross(d, g.normal(size=3))
        t *= g.uniform(0.028, 0.055) * (0.6 + 0.6 * h) / max(np.linalg.norm(t), 1e-6)
        luz = (0.40 + 0.75 * u * (0.45 + 0.55 * q[2] / h)) * g.choice([0.8, 1.0, 1.25])
        o = np.array([x, y, z - 0.03])
        F.append((len(V), len(V) + 1, len(V) + 2))
        V += [o + q - t, o + q + t, o + q + d]
        C += [np.clip(cor * luz * 0.75, 0, 1), np.clip(cor * luz * 0.75, 0, 1), np.clip(cor * luz * 1.1, 0, 1)]
    return V, F, C


def tufos():
    """Tufos de erva seca, arbustos rasteiros e pedras soltas na crista nascente e na ponta poente, sobre o chão."""
    classes = classes_do_chao()
    nat = shapely.union_all([classes[k] for k in ("erva", "rocha") if k in classes])
    fora = shapely.union_all([shapely.LineString([p[:2] for p in w["pts"]]).buffer(2.4) for w in (*T.MURALHAS, *T.MUROS_DENTRO)]
                             + [edificios_shp().buffer(1.0)] + [r.buffer(0.5) for r in RELVADOS])
    perto = shapely.union_all([shapely.LineString([p[:2] for p in w["pts"]]).buffer(1.1) for w in (*T.MURALHAS, *T.MUROS_DENTRO)])
    poente = shapely.Polygon([(-190, -60), (-190, 70), (-140, 60), (-118, 30), (-122, -20), (-100, -45), (-120, -70)])
    # a erva assenta na superfície que se vê: o chão por classes e o cimo da arriba
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    arv = [BVHTree.FromObject(bpy.data.objects[k], dg) for k in ("Chao_erva", "Chao_rocha", "Terreno_arriba") if k in bpy.data.objects]

    def poisa(x, y):
        t = [h for h in (a.ray_cast(Vector((x, y, 40.0)), Vector((0, 0, -1))) for a in arv) if h[0] is not None]
        if not t:
            return -9.0, 0.0
        h = max(t, key=lambda q: q[0].z)
        return h[0].z, abs(h[1].z)
    g = np.random.default_rng(77)
    V, F, C, pedras = [], [], [], []
    n = {"tufos": 0, "arbustos": 0, "pedras": 0}
    for zona, dens in ((FAIXA_SE, 28.0), (poente, 5.0)):
        z_ = (zona if zona is FAIXA_SE else zona.intersection(nat)).intersection(CONTORNO.buffer(-2)).difference(perto if zona is FAIXA_SE else fora)
        x0, y0, x1, y1 = z_.bounds
        k = int((x1 - x0) * (y1 - y0) * dens)
        P = np.column_stack([g.uniform(x0, x1, k), g.uniform(y0, y1, k)])
        P = P[shapely.contains_xy(z_, P[:, 0], P[:, 1])]
        # em manchas: cheias no meio, ralas para fora
        mancha = fbm(P[:, 0] / 2.6, P[:, 1] / 2.6, 1.0, 15)
        if zona is poente:         # nas mesmas manchas de erva que a cor da laje tem (acabamento.vestir)
            mancha = fbm(P[:, 0] / 3.2, P[:, 1] / 1.9, 1.0, 91)
        P = P[g.random(len(P)) < np.clip((mancha - 0.28) / 0.22 if zona is FAIXA_SE else (mancha - 0.50) / 0.08, 0.02, 1)]
        for x, y in P:
            z, nz = poisa(x, y)
            if z < NIVEL + 3 or nz < (0.55 if zona is FAIXA_SE else 0.74):
                continue
            q = g.random()
            if q < (0.89 if zona is FAIXA_SE else 0.93):
                v, f, c = _tufo(x, y, z, g.uniform(0.09, 0.26), 0.05 + 0.23 * g.random() ** 2, g, np.array(ac.hexa(g.choice(["#a08648", "#8f7840", "#75703a", "#5d6532"]))))
                n["tufos"] += 1
            elif q < (0.992 if zona is FAIXA_SE else 0.994):          # arbusto seco rasteiro: muitos ramos curtos
                v, f, c = [], [], []
                cor = np.array(ac.hexa(g.choice(["#56592f", "#4c5529", "#6b5f38"])))
                for _ in range(4):
                    a, b_, d = _tufo(x + g.normal(0, 0.14), y + g.normal(0, 0.14), z, g.uniform(0.2, 0.36), g.uniform(0.18, 0.34), g, cor)
                    f += [tuple(i + len(v) for i in t) for t in b_]
                    v, c = v + a, c + d
                n["arbustos"] += 1
            else:
                r = g.uniform(0.14, 0.42)
                pedras.append(arriba.rolado(x, y, z - r * 0.1, (r * 2, r * 1.5, r * 1.2), g.uniform(0, 3.14), int(g.integers(1e6))))
                n["pedras"] += 1
                continue
            b = len(V)
            V += v
            F += [tuple(i + b for i in t) for t in f]
            C += c

    def junta(v, f, c):
        b = len(V)
        V.extend(v), F.extend(tuple(i + b for i in t) for t in f), C.extend(c)

    # erva verde a sair dos merlões em caixa do parapeito SO (c03, c11, d088)
    from .muralhas import CAIXAS
    n["merloes"] = n["moitas"] = 0
    for planta, cota in CAIXAS:
        pol = shapely.Polygon(planta).buffer(0).buffer(-0.12)
        if pol.is_empty:
            continue
        x0, y0, x1, y1 = pol.bounds
        eixo = pol.minimum_rotated_rectangle.exterior.coords        # moitas baixas a sair do rebordo: veem-se do mar (V04)
        lados = sorted((np.array(eixo[i + 1]) - np.array(eixo[i]) for i in range(2)), key=lambda q: np.hypot(*q))
        meio, comp = np.array(pol.centroid.coords[0]), float(np.hypot(*lados[1]))
        for s in np.arange(0.35, comp - 0.2, 0.75):
            q = meio + lados[1] / comp * (s - comp / 2 + g.uniform(-0.2, 0.2)) + lados[0] * g.uniform(-0.15, 0.15)
            if g.random() < 0.8:
                junta(*_arbusto(*q, cota + 0.05, g.uniform(0.4, 0.62), g.uniform(0.5, 0.85), g, np.array(ac.hexa(g.choice(["#4f5a30", "#5a6236", "#6b6a3c"]))), 55))
                n["moitas"] += 1
        for _ in range(int(pol.envelope.area * 1.7)):
            x, y = g.uniform(x0, x1), g.uniform(y0, y1)
            if shapely.contains_xy(pol, x, y):
                junta(*_tufo(x, y, cota + 0.42, g.uniform(0.28, 0.5), g.uniform(0.34, 0.55), g, np.array(ac.hexa(g.choice(["#6f7a45", "#7a8248", "#616d3a"])))))
                n["merloes"] += 1
    # crista junto do parapeito SE (V12, c62): arbustos secos de 0,5 a 1,2 m e pedras à vista
    zona = FAIXA_SE.difference(perto).intersection(CONTORNO.buffer(-2))
    n["arbustos_se"], n["pedras_se"] = 0, 0
    # os arbustos grandes, à vista da V12: castanho-dourado e verde seco (c62)
    postos, n["arbustos_grandes"] = [], 0
    for _ in range(4000):
        x, y = g.uniform(13, 42), g.uniform(-50, -2)
        if n["arbustos_grandes"] >= 12 or not shapely.contains_xy(zona, x, y) or any(math.hypot(x - a, y - b) < 2.6 for a, b in postos):
            continue
        z, nz = poisa(x, y)
        if z < NIVEL + 7 or nz < 0.6:
            continue
        h = g.uniform(0.6, 1.2)
        junta(*_arbusto(x, y, z, h * g.uniform(0.75, 1.0), h, g, np.array(ac.hexa(["#b98d45", "#a07a3c", "#747a3c", "#c49a50"][n["arbustos_grandes"] % 4])), 380))
        n["arbustos_grandes"] += 1
        postos.append((x, y))
    for _ in range(3000):
        x, y = g.uniform(-2, 60), g.uniform(-62, 18)
        if (n["arbustos_se"] >= 34 and n["pedras_se"] >= 26) or not shapely.contains_xy(zona, x, y) or any(math.hypot(x - a, y - b) < 1.3 for a, b in postos):
            continue
        z, nz = poisa(x, y)
        if z < NIVEL + 6 or nz < 0.7:
            continue
        if n["arbustos_se"] < 34 and (g.random() < 0.6 or n["pedras_se"] >= 26):
            h = g.uniform(0.35, 0.8)
            junta(*_arbusto(x, y, z, h * g.uniform(0.7, 1.0), h, g, np.array(ac.hexa(g.choice(["#97783f", "#a5854a", "#6a6d3a", "#7d6a3c"]))), 52))
            n["arbustos_se"] += 1
        elif n["pedras_se"] < 26:
            r = g.uniform(0.25, 0.6)
            pedras.append(arriba.rolado(x, y, z - r * 0.12, (r * 2.2, r * 1.6, r * 1.3), g.uniform(0, 3.14), int(g.integers(1e6))))
            n["pedras_se"] += 1
        postos.append((x, y))
    # tufos no bordo das lajes: a rocha não acaba em corte
    for q in shapely.get_parts(classes["rocha"].intersection(poente.union(shapely.box(-160, 20, 60, 110)))):
        if q.geom_type != "Polygon" or q.distance(shapely.Point(75, 60)) < 12:
            continue
        s = 0.5
        while s < q.exterior.length:
            p = q.exterior.interpolate(s)
            s += g.uniform(0.9, 3.4)
            if fora.contains(p) or not CONTORNO.buffer(-2).contains(p):
                continue
            z, nz = poisa(p.x, p.y)
            if z > NIVEL + 3 and nz > 0.6:
                junta(*_tufo(p.x, p.y, z, g.uniform(0.10, 0.28), g.uniform(0.06, 0.20), g, np.array(ac.hexa(g.choice(["#8a7a46", "#7d7440", "#6a6a38"])))))
                n["tufos"] += 1
    ob = malha_vcor("Relvados_tufos", "vegetacao", "Terreno", np.array(V), F, np.array(C), "tufos")
    # a erva recebe a luz como o chão: normais ao alto dos dois lados (as folhas são lâminas de uma face só)
    me = ob.data
    me.shade_smooth()
    me.normals_split_custom_set_from_vertices([(0.0, 0.0, 1.0)] * len(me.vertices))
    vp, fp = arriba.juntar(pedras)
    arriba.objeto("Relvados_pedras", vp, fp, "rochedo", "terreno", "Terreno", angulo=12, tom=np.tile([1.02, 1.0, 0.96], (len(vp), 1)), baixo=9.0)
    MEDIDAS["tufos"] = n
