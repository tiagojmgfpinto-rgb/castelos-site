"""Constrói a maqueta 3D do Castelo de Castro Laboreiro (estado atual) em Blender e exporta-a para
public/maquetas/castro-laboreiro/castro-laboreiro.glb (glTF binário com Draco).

Corre com o módulo bpy (Blender 5.2) instalado em Python 3.13:
    pip install bpy==5.2.3 numpy scipy shapely scikit-image
    python pipeline/maquetas/castro-laboreiro/construir.py            # GLB
    python pipeline/maquetas/castro-laboreiro/construir.py --capa     # GLB + capa
    python pipeline/maquetas/castro-laboreiro/construir.py --rapido   # só o GLB bruto (para ver a forma)

Dados: dados/relevo25.npz (relevo.py: LiDAR 2025 da DGT a 25 cm), dados/tracado.json (tabelas dos muros medidas por
fotogrametria), dados/chao.json (chao.py: classes do chão), dados/lidar.npz (árvores) e
src/data/maquetas/castro-laboreiro.json. As peças estão em pecas/: planta, muros, portas, rochas, terreno, pequenas.
O castelo está em ruína: as muralhas não têm remate (SIPA), por isso não levam ameias nem parapeito.
Coordenadas da cena: x para este, y para norte, z = cota - 1000, em metros (1:1). O glTF converte para y para cima.
"""
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import bpy  # noqa: I001
import numpy as np
import shapely
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parent)]
from kit import chao, polyhaven  # noqa: E402
from kit.fotos import fontes_fotos  # noqa: E402
from kit.geometria import _arred  # noqa: E402
from pecas import materiais, pequenas, planta, plantas, portas, rochas, terreno  # noqa: E402
from pecas.base import Malha, fbm3, objeto  # noqa: E402
from pecas.muros import MATERIAIS, Pano, niveis  # noqa: E402

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]
CFG = json.loads((RAIZ / "src/data/maquetas/castro-laboreiro.json").read_text())
SAIDA = RAIZ / "public/maquetas/castro-laboreiro"
RAIO, ZREF = 92.0, 1000.0
RAPIDO = "--rapido" in sys.argv
MEDIDAS = {}
t0 = time.time()


def diz(*a):
    print(f"[{time.time() - t0:5.0f} s]", *a, flush=True)


bpy.ops.wm.read_factory_settings(use_empty=True)
RAIZ_OB = bpy.data.objects.new("Castelo_Castro_Laboreiro", None)
bpy.context.scene.collection.objects.link(RAIZ_OB)
RAIZ_OB["origem_lat"], RAIZ_OB["origem_lon"] = CFG["origem"]["lat"], CFG["origem"]["lon"]
RAIZ_OB["centro_m"], RAIZ_OB["cota_zero"] = [0.0, 0.0], ZREF
RAIZ_OB["variante"], RAIZ_OB["versao"] = CFG["variante"], CFG["versao"]
GRUPOS = {}
for g in ("Terreno", "Afloramentos", "Castelo", "Cerca", "Portas", "Vestigios", "Vegetacao"):
    GRUPOS[g] = bpy.data.objects.new(g + "_grupo", None)
    bpy.context.scene.collection.objects.link(GRUPOS[g])
    GRUPOS[g].parent = RAIZ_OB
MATS = materiais.criar()

# ---------------------------------------------------------------- portas (medidas das fotografias)
# fora/dentro: eixo do vão em cada face; sole: soleira; nasc: arranque do arco; sobe: flecha
SOL = dict(fora=dict(ponto=(6.5, -57.6), tipo="quebrado", w=1.05, sole=15.25, nasc=16.80, sobe=0.80),
           dentro=dict(ponto=(3.9, -57.7), tipo="pleno", w=1.35, sole=15.75, nasc=17.53, sobe=0.67))
FONTE = dict(dentro=dict(ponto=(9.6, -46.3), tipo="reto", w=0.90, sole=17.50, nasc=19.20, sobe=0.0))
RECINTOS = dict(fora=dict(ponto=(-3.7, 19.7), tipo="pleno", w=1.25, sole=29.0, nasc=30.82, sobe=0.625),
                dentro=dict(ponto=(-3.7, 21.6), tipo="pleno", w=1.25, sole=29.0, nasc=30.82, sobe=0.625))
TRAICAO = dict(fora=dict(ponto=(-11.3, 66.95), tipo="pleno", w=1.05, sole=24.5, nasc=26.30, sobe=0.525),
               dentro=dict(ponto=(-11.5, 64.4), tipo="pleno", w=1.10, sole=24.9, nasc=26.55, sobe=0.55))


def corredores():
    """[(ponto, direção para fora da boca, soleira, largura, comprimento, rampa)] para limpar o chão diante das bocas."""
    out = []
    for d, comp in ((SOL, (3.2, 3.0)), (RECINTOS, (2.0, 2.0)), (TRAICAO, (0.35, 2.0))):
        a, b = np.array(d["fora"]["ponto"]), np.array(d["dentro"]["ponto"])
        n = (a - b) / np.linalg.norm(a - b)
        out.append((a, n, d["fora"]["sole"], d["fora"]["w"], comp[0], -0.05))
        out.append((b, -n, d["dentro"]["sole"], d["dentro"]["w"], comp[1], 0.12))
    out.append((np.array(FONTE["dentro"]["ponto"]), np.array([-0.94, 0.34]), 17.5, 0.9, 1.6, 0.05))
    return out


# ---------------------------------------------------------------- penedos, relevo e chão
diz("penedos…")
BLOCOS = rochas.construir()
esculpidos = Malha()
na_ponta = []   # faces do penedo da ponta sul, que tem ficha própria
rebaixo = [(nome, planta_, fundo) for nome, _V, _F, planta_, fundo in BLOCOS]
rebaixo.append(("chapa", shapely.box(-12.4, 67.2, -10.9, 68.9).buffer(0.3), TRAICAO["fora"]["sole"] - 0.48))
for nome, V, F, _p, _z in BLOCOS:
    N = materiais.normais_v(V, F)
    b = len(esculpidos.v)
    na_ponta += [nome.startswith("ponta")] * len(F)
    esculpidos.v += [tuple(p) for p in V]
    esculpidos.c += [tuple(c) for c in materiais.tom_rocha(V, N)]
    esculpidos.f += [tuple(b + i for i in f) for f in F]
    erva = np.zeros(len(F), bool)
    if nome in rochas.COM_ERVA:   # erva seca na terra que há em cima do penedo
        c = V[np.array(F)].mean(1)
        erva = (N[np.array(F)].mean(1)[:, 2] > 0.90) & (fbm3(c[:, 0], c[:, 1], c[:, 2] * 0, 2.2, 88) > 0.46)
    esculpidos.m += [int(e) for e in erva]
MEDIDAS["penedos"] = {"blocos": len(BLOCOS), "triangulos": len(esculpidos.f)}

diz("terreno…")
PORTAS_CHAO = corredores()
Z = terreno.construir(rebaixo, PORTAS_CHAO)
xs = terreno.XS
# pé do pano E do castelo e do canto NE, por fora: o relevo medido traz ali lascas de parede tomadas por solo
fora_e = shapely.LineString(planta.CASTELO_E_TODO[1:, :2])
lado_f = shapely.Polygon(np.vstack([planta.CASTELO_E_TODO[1:, :2], [(12.6, 75.0), (40.0, 75.0), (40.0, 21.0)]])).buffer(0)
W_ = terreno.dentro(lado_f.buffer(-0.10)).astype(float)
liso = terreno.ndi.gaussian_filter(terreno.ndi.grey_opening(np.where(W_ > 0, Z, 99.0), 5) * W_, 2.0) / np.maximum(terreno.ndi.gaussian_filter(W_, 2.0), 1e-3)
i_, j_ = terreno.janela(fora_e.buffer(3.0))
d_ = np.full(Z.shape, 9.0)
d_[i_, j_] = shapely.distance(fora_e, shapely.points(terreno.X[i_, j_], terreno.Y[i_, j_]))
w_ = np.clip((2.6 - d_) / 1.1, 0, 1) * W_
Z = Z * (1 - w_) + np.minimum(liso, 99) * w_
# e ao pé do penedo da ponta sul: bicos do relevo entre os blocos (V08)
bico = shapely.box(-8.6, -74.2, -2.4, -72.4)
w_ = np.clip(1 - shapely.distance(bico, shapely.points(terreno.X.ravel(), terreno.Y.ravel())).reshape(Z.shape) / 0.9, 0, 1)
Z = Z * (1 - w_) + np.minimum(Z, terreno.ndi.gaussian_filter(terreno.ndi.grey_opening(Z, 11), 2.0)) * w_
ESCADA = pequenas.Escada()
disco = chao.disco(RAIO - 0.15)
classes = chao.ler(AQUI / "dados/chao.json")
classes = classes[0] if isinstance(classes, tuple) else classes
corr = []
for p, n, _s, larg, comp, _r in PORTAS_CHAO:
    corr.append(shapely.LineString([p - n * 1.6, p + n * min(comp, 0.8)]).buffer(larg / 2 + 0.12, cap_style="flat"))
corr = shapely.union_all(corr)
classes = {k: g.difference(corr) for k, g in classes.items()}
classes["terra"] = classes["terra"].union(corr)
subida = shapely.Polygon([(-12.4, 67.2), (-8.2, 67.2), (-5.6, 69.6), (-5.6, 70.8), (-8.2, 71.8), (-10.4, 70.4)])   # rocha talhada (foto T7)
classes = {k: (g.union(subida) if k == "rocha" else g.difference(subida)) for k, g in classes.items()}
# ponta fina de saibro que sobrava junto ao pé da subida
_perto = shapely.box(-9.5, 70.5, -4.0, 75.5)
_fino = classes["terra"].intersection(_perto).difference(classes["terra"].buffer(-0.3).buffer(0.35))
classes = {k: (g.union(_fino) if k == "rocha" else g.difference(_fino)) for k, g in classes.items()}
abrigo = shapely.Polygon([(-5.0, -68.4), (-4.9, -65.2), (-7.0, -62.2), (-9.2, -60.6), (-12.0, -60.4), (-12.3, -68.4)])
classes = {k: (g.union(abrigo) if k == "rocha" else g.difference(abrigo)) for k, g in classes.items()}
# encostas a pique não seguram erva nem mato: são rocha à vista
gy, gx = np.gradient(terreno.ndi.gaussian_filter(Z, 1.0), terreno.PASSO)
pique = (np.hypot(gx, gy) > 1.35) & (np.abs(terreno.X) < 34) & (np.abs(terreno.Y) < 84)
pique = terreno.ndi.binary_opening(pique, iterations=2)
rot, nr = terreno.ndi.label(pique)
grandes = np.isin(rot, 1 + np.nonzero(terreno.ndi.sum(pique, rot, range(1, nr + 1)) > 24)[0])
gx, gy = terreno.X[grandes], terreno.Y[grandes]
pique = shapely.union_all(shapely.box(gx - 0.13, gy - 0.13, gx + 0.13, gy + 0.13)).buffer(0.6).buffer(-0.35).simplify(0.12)
pique = pique.intersection(shapely.union_all([classes["erva"], classes["mato"]])).buffer(-0.02).buffer(0.02)
classes = {k: (g.union(pique) if k == "rocha" else g.difference(pique) if k != "terra" else g) for k, g in classes.items()}
laje = shapely.Polygon([(5.8, -72.0), (7.0, -70.4), (10.6, -70.2), (11.4, -73.5), (8.0, -74.6)]).buffer(0.4)   # a laje à direita da foto 04
classes = {k: (g.union(laje) if k == "rocha" else g.difference(laje) if k != "terra" else g) for k, g in classes.items()}
# a subida norte é laje nua à volta dos degraus talhados e do corrimão (foto 69)
subida_n = shapely.LineString([(9.4, 90.6), (9.2, 88.0), (8.0, 85.2), (7.0, 82.6)]).buffer(2.4)
classes = {k: (g.union(subida_n) if k == "rocha" else g.difference(subida_n)) for k, g in classes.items()}
MEDIDAS["encosta_a_pique_m2"] = round(float(pique.area), 1)
# a erva e os trilhos são chão corrido: sem os picos que as plantas deixam na nuvem
pe = terreno.ndi.gaussian_filter((terreno.dentro(classes["erva"]) | terreno.dentro(classes["terra"])).astype(float), 1.0)
Z = Z * (1 - pe) + terreno.ndi.gaussian_filter(terreno.ndi.grey_opening(Z, 7), 1.6) * pe
sol = np.clip(4 - np.hypot(terreno.X - 9, terreno.Y + 58) / 3, 0, 1) * terreno.dentro(classes["rocha"])
Z = Z * (1 - sol) + terreno.ndi.gaussian_filter(Z, 1.1) * sol
# na rocha acentuam-se as quebras do relevo (o LiDAR a 25 cm boleia as arestas e enche as fendas)
pr = terreno.ndi.gaussian_filter(terreno.dentro(classes["rocha"]).astype(float), 1.0) * np.clip(1.4 - terreno.DIST / 0.4, 0, 1)
pr = pr * np.clip(np.hypot(terreno.X - 9, terreno.Y + 58) / 3 - 3, 0, 1)   # os dois da Porta do Sol são lisos (foto 37)
pr = pr * np.clip(np.hypot(terreno.X + 2.6, (terreno.Y - 16) * 0.8) / 1.5 - 2, 0, 1)   # nem a laje corrida da porta entre recintos (foto 30)
lj = np.clip(3 - np.hypot(terreno.X + 2.6, (terreno.Y - 15.5) * 0.8) / 1.6, 0, 1) * (terreno.Y < 19.3)
Z = Z * (1 - lj) + terreno.ndi.gaussian_filter(Z, 2.6) * lj
Z = Z + pr * np.clip(0.9 * (Z - terreno.ndi.gaussian_filter(Z, 2.5)), -0.30, 0.18)
# o penedo à direita da Porta do Sol: dorso com aresta e uma canelura larga que desce para a direita (foto 37, pela câmara V05)
canelura = shapely.LineString([(9.3, -50.6), (9.8, -51.5), (11.2, -54.2), (12.0, -55.1), (12.6, -55.9), (13.2, -56.5)])
aresta_ = shapely.LineString([(8.6, -51.4), (9.9, -53.6), (11.0, -55.2), (12.0, -56.6)])
jan = (np.abs(terreno.X - 11) < 5) & (np.abs(terreno.Y + 54) < 5) & terreno.dentro(classes["rocha"])
pj = shapely.points(terreno.X[jan], terreno.Y[jan])
Z[jan] += 0.16 * np.exp(-(shapely.distance(aresta_, pj) / 0.55) ** 2) - 0.34 * np.exp(-(shapely.distance(canelura, pj) / 0.50) ** 2)
# debaixo do mato o relevo não se vê: alisado, para a malha não gastar triângulos nele
pm = terreno.ndi.gaussian_filter(terreno.dentro(classes["mato"]).astype(float), 1.5)
pm = np.clip((pm - 0.6) / 0.4, 0, 1)
Z = Z * (1 - pm) + terreno.ndi.gaussian_filter(terreno.ndi.grey_opening(Z, 9), 3.0) * pm
Z = ESCADA.relevo(Z, terreno.X, terreno.Y)
# pontos do relevo todos na rocha à vista dentro e à volta da cerca; mais longe basta a árvore quaternária
zona = shapely.box(-32, -78, 34, 90)
rocha = classes["rocha"].intersection(zona)
G2 = np.hypot(*np.gradient(np.gradient(Z)[0])) + np.hypot(*np.gradient(np.gradient(Z)[1]))
sel = shapely.contains_xy(rocha.buffer(0.2), terreno.X, terreno.Y) & (G2 > np.where(terreno.Y < -52, 0.15, 0.28))
extra = np.column_stack([terreno.X[sel], terreno.Y[sel]])
MATO = classes["mato"]
na_malha = {"erva": shapely.union_all([classes["erva"], MATO]).buffer(0), "rocha": classes["rocha"], "terra": classes["terra"]}
pecas_chao = chao.malhas_adaptativas(na_malha, xs, xs, Z, disco, tol=0.18, nivel_max=5, segmento=0.8, pontos_extra=extra)
V, F = pecas_chao.pop("rocha")
# erva seca e saibro: a cor é a mesma em todo o lado; por vértice só há uma variação larga e fraca, a terra que passa da
# borda dos trilhos para a erva e o tom mais escuro da sombra e da manta de folhas debaixo do mato
# fetos verdes diante do abrigo da ponta sul (fotos 03 e 49)
FETOS = shapely.MultiPolygon([shapely.Polygon(q) for q in ([(-12.8, -59.6), (-13.0, -57.5), (-11.6, -54.2), (-10.0, -55.8), (-9.4, -58.6)],
                                                          [(-8.2, -58.6), (-6.6, -55.6), (-3.8, -53.2), (-1.5, -52.6), (-1.9, -55.5), (-4.8, -58.5)])])   # os dois maciços da V01
m_mato = terreno.ndi.gaussian_filter(terreno.dentro(MATO).astype(float), 3.0)
m_feto = terreno.ndi.gaussian_filter(terreno.dentro(FETOS).astype(float), 1.2)
m_terra = terreno.ndi.gaussian_filter(terreno.dentro(classes["terra"].buffer(0.12)).astype(float), 1.5)


def tom_chao(P, classe):
    x, y = P[:, 0], P[:, 1]
    q = fbm3(x, y, 0 * x, 7.0, 401) - 0.5
    f = fbm3(x, y, 0 * x, 1.6, 411) - 0.5
    er = np.array(materiais.COR_ERVA) * (1 + 0.34 * q + 0.34 * f)[:, None] * (1 + np.outer(q, (0.14, 0.0, -0.24)))
    w = 0.62 * np.clip(terreno.amostra(m_mato, x, y) * 1.15, 0, 1)[:, None]
    er = er * (1 - w) + np.array(materiais.COR_MANTA) * (1 + 0.3 * f)[:, None] * w
    w = 0.85 * np.clip(terreno.amostra(m_feto, x, y), 0, 1)[:, None]        # chão coberto pelos fetos
    er = er * (1 - w) + np.array((0.27, 0.36, 0.13)) * (1 + 0.5 * f)[:, None] * w
    tr = np.array(materiais.COR_TRILHO) * (1 + 0.10 * q + 0.10 * f)[:, None]
    w = np.clip(terreno.amostra(m_terra, x, y) * (0.9 + 1.4 * f), 0, 0.8)[:, None]
    if classe == "terra":
        return (tr * 0.85 + er * 0.15) / materiais.MEDIA_SAIBRO
    return (er * (1 - w) + tr * 0.96 * w) / materiais.MEDIA_ERVA


for n, mat, elem in (("erva", "chao_erva", "terreno"), ("terra", "chao_trilho", "caminhos")):
    Vc, Fc = (np.asarray(q) for q in pecas_chao[n])
    objeto(f"Chao_{n}", Vc, Fc, [mat], MATS, elem, GRUPOS["Terreno"], cor=np.clip(tom_chao(Vc, n), 0, 1), metros=8.0 if n == "erva" else 6.0, suave=True)
MEDIDAS["chao"] = {n: {"area_m2": round(float(classes[n].intersection(disco).area), 1),
                       "triangulos": 0 if n == "mato" else len(F if n == "rocha" else pecas_chao[n][1])} for n in classes}
diz("chão", {k: v["triangulos"] for k, v in MEDIDAS["chao"].items()}, "penedos", len(esculpidos.f))
anel = chao.borda_disco(xs, Z, RAIO - 0.15)
fundo, k = float(anel[:, 2].min()) - 14.0, len(anel)
objeto("Base", np.vstack([anel, np.column_stack([anel[:, :2], np.full(k, fundo)])]),
       [(i, k + i, k + (i + 1) % k, (i + 1) % k) for i in range(k)] + [tuple(range(2 * k - 1, k - 1, -1))], ["base"], MATS, None,
       GRUPOS["Terreno"], metros=None)

# cota do chão à vista, penedos incluídos
_v, _f = [tuple(p) for p in esculpidos.v], list(esculpidos.f)
for Vc, Fc in (*pecas_chao.values(), (V, F)):
    b = len(_v)
    _v += [tuple(p) for p in Vc]
    _f += [tuple(int(b + i) for i in f) for f in Fc]
SOLO = BVHTree.FromPolygons(_v, _f)
_n = materiais.normais_f(np.array(_v), np.array(_f))
SOLO_CIMA = BVHTree.FromPolygons(_v, [f for f, n in zip(_f, _n) if n[2] > 0.1])
del _v, _f
# rocha: tom por vértice, mais escuro onde vê pouco céu
Ve = np.array(esculpidos.v)
Ne = materiais.normais_v(Ve, esculpidos.f)
luz = 0.38 + 0.62 * materiais.abertura(Ve, Ne, SOLO) ** 0.9
# a erva seca que há em cima de dois penedos tem a cor da do chão
_e = np.zeros(len(Ve))
np.maximum.at(_e, np.array(esculpidos.f)[np.array(esculpidos.m) == 1].ravel(), 1.0)
cor_pen = np.where(_e[:, None] > 0, tom_chao(Ve, "erva") * (0.5 + 0.5 * luz[:, None]), np.array(esculpidos.c) * luz[:, None])
for nome_, elem_, quais in (("Afloramentos_Penedos", "afloramentos", False), ("Afloramentos_Ponta_Sul", "reduto", True)):
    sel_ = [i for i, p in enumerate(na_ponta) if p == quais]
    F_ = np.array(esculpidos.f)[sel_]
    vs_, inv_ = np.unique(F_, return_inverse=True)
    objeto(nome_, Ve[vs_], inv_.reshape(F_.shape), ["rocha_aflora", "chao_erva"], MATS, elem_, GRUPOS["Afloramentos"],
           mat_f=np.array(esculpidos.m)[sel_].tolist(), cor=cor_pen[vs_], metros=8.0, suave=38)
Na = materiais.normais_v(V, F)
luz = np.ones(len(V))
perto = shapely.contains_xy(zona, V[:, 0], V[:, 1])
luz[perto] = 0.35 + 0.65 * materiais.abertura(V[perto], Na[perto], SOLO, raios=10) ** 0.9
# a nascente as lajes têm diaclases paralelas, no sentido da encosta (V02 e V09): textura própria, com a UV ao longo delas
LINHA_E = np.vstack([planta.CERCA_E[2:, :2], planta.CASTELO_E[1:, :2], planta.ESTREITO[:, :2]])
_o = np.argsort(LINHA_E[:, 1])
cf = np.asarray(V)[np.asarray(F)].mean(1)
laje_e = (cf[:, 0] > np.interp(cf[:, 1], LINHA_E[_o, 1], LINHA_E[_o, 0]) + 0.6) & ((cf[:, 1] > -49.5) | (cf[:, 0] > 15)) & (cf[:, 0] > 9) & (cf[:, 1] < 58)
# e o dorso liso do penedo do marco, com fissuras a descer para SE (foto 75)
laje_e |= shapely.contains_xy(shapely.LineString([(4.5, 43.5), (13.0, 31.5)]).buffer(5.0), cf[:, 0], cf[:, 1]) & (cf[:, 2] > 29)
ob = objeto("Afloramentos", V, F, ["rocha_aflora", "rocha_laje"], MATS, "afloramentos", GRUPOS["Afloramentos"], mat_f=laje_e.astype(int),
            cor=np.clip(materiais.tom_rocha(V, Na) * luz[:, None], 0, 1), metros=8.0, suave=32)
rumo = np.array([math.cos(math.radians(-22)), math.sin(math.radians(-22))])
Va = np.asarray(V)
_u = Va[:, :2] @ np.array([-rumo[1], rumo[0]]) + 1.6 * (fbm3(Va[:, 0], Va[:, 1], 0 * Va[:, 0], 14.0, 431) - 0.5)
_v = (Va[:, :2] @ rumo - Va[:, 2]) * 0.72
lv_ = np.empty(len(ob.data.loops), np.int32)
ob.data.loops.foreach_get("vertex_index", lv_)
uvs = np.empty(len(lv_) * 2, np.float32)
ob.data.uv_layers[0].data.foreach_get("uv", uvs)
uvs = np.where(np.repeat(laje_e, 3)[:, None], np.column_stack([_u, _v])[lv_] / 11.0, uvs.reshape(-1, 2))
ob.data.uv_layers[0].data.foreach_set("uv", uvs.astype(np.float32).ravel())


def cota(x, y):
    h = SOLO.ray_cast(Vector((x, y, 90.0)), Vector((0, 0, -1)))[0]
    return h.z if h is not None else float(terreno.amostra(Z, x, y))




def assente(x, y):
    h = SOLO_CIMA.ray_cast(Vector((x, y, 90.0)), Vector((0, 0, -1)))[0]
    return h.z if h is not None else None


# ---------------------------------------------------------------- muros e portas
diz("muros…")
ZE = niveis(4, 37, 21.2, 11)
ZR = np.array(sorted({*niveis(18, 27.25, 27.25, 12).round(3), *planta.NIVEIS_RECINTOS, *niveis(32.6, 36, 32.6, 12).round(3)}))
ZN = niveis(14, 37, 33.9, 13)
MP = MATERIAIS + ["fundo_escuro"]


def grava(m, nome, elemento, grupo, mats=MP):
    if m.v:
        MEDIDAS["pedras_enterradas_tiradas"] = MEDIDAS.get("pedras_enterradas_tiradas", 0) + m.tirar_enterradas(cota, assente=assente)
        m.objeto(nome, mats, MATS, elemento, GRUPOS[grupo], suave=40)
        MEDIDAS.setdefault("triangulos_obra", {})[nome] = sum(len(f) - 2 for f in m.f)


cerca = Pano(planta.CERCA_E, cota, ZE, 21, pontas=(True, False), degraus=True)
m = Malha()
b = portas.porta(m, cerca, SOL["fora"], SOL["dentro"], aro=0.68, k=7)
A, B = portas.tunel(m, cerca, b)
portas.soleira(m, cerca.r, A, 0.5, SOL["fora"]["sole"] + 0.02)
grava(m, "Porta_Sol", "porta_sol", "Portas")
m = Malha()
portas.folhas(m, A, B, 0.62, (88, 32), (0.40, 0.355, 0.36))
grava(m, "Porta_Sol_Folhas", "porta_sol", "Portas", ["madeira_porta_sol", "ferro"])
m = Malha()
b = portas.porta(m, cerca, None, FONTE["dentro"])
portas.tunel(m, cerca, b, fundo_cego=1.2)
grava(m, "Porta_Fonte", "porta_fonte", "Portas")
grava(cerca.construir(Malha()), "Cerca_Nascente", "cerca", "Cerca")
grava(Pano(planta.MURO_ALTO, cota, ZE, 22, minimo=2, base_z=20.8, passo=0.5).construir(Malha()),
      "Cerca_Muro_Alto", "cerca", "Cerca")
grava(Pano(planta.PONTA_O, cota, ZE, 23).construir(Malha()), "Cerca_Ponta_Oeste", "cerca", "Cerca")
grava(Pano(planta.POENTE, cota, ZE, 24, minimo=2).construir(Malha()), "Cerca_Poente", "cerca", "Cerca")

grava(Pano(planta.CASTELO_E_TODO, cota, ZE, 25, pontas=(False, True), minimo=2, degraus=True).construir(Malha()), "Castelo_Nascente", "castelo", "Castelo")

rec = Pano(planta.RECINTOS, cota, ZR, 34, minimo=1)
m = Malha()
b = portas.porta(m, rec, RECINTOS["fora"], RECINTOS["dentro"], aro=0.62, k=7)
A, _ = portas.tunel(m, rec, b)
portas.soleira(m, rec.r, A, 0.45, 29.02)
grava(m, "Porta_Recintos", "porta_recintos", "Portas")
grava(rec.construir(Malha()), "Muro_Recintos", "castelo", "Castelo")

grava(Pano(planta.RESTO_N, cota, ZN, 28, miudo=True).construir(Malha()), "Castelo_Norte_Resto", "castelo", "Castelo")
grava(Pano(planta.PANO_N, cota, ZN, 29, minimo=2, miudo=True).construir(Malha()), "Castelo_Norte", "castelo", "Castelo")
tra = Pano(planta.TRAICAO_O, cota, ZN, 30, minimo=2)
m = Malha()
b = portas.porta(m, tra, TRAICAO["fora"], TRAICAO["dentro"], aro=0.68, k=7)
A, B = portas.tunel(m, tra, b)
portas.soleira(m, tra.r, A, 0.5, TRAICAO["fora"]["sole"] + 0.02)
for x in (-10.65, -11.38):
    s = shapely.LineString(tra.fora.p).project(shapely.Point(x, 66.95))
    q = tra.fora.xy(s)
    portas.misula(m, tra.r, np.array(q), np.array([0.0, 1.0]), np.array([1.0, 0.0]), tra.topo_em(s) - 0.42)
m.prisma([(-12.0, 66.9), (-10.75, 66.9), (-10.8, 67.32), (-11.95, 67.3)], TRAICAO["fora"]["sole"] - 0.6, TRAICAO["fora"]["sole"] - 0.03)   # degrau da soleira
grava(m, "Porta_Traicao", "porta_traicao", "Portas")
m = Malha()
portas.folhas(m, A, B, 0.50, (30, 66), (0.56, 0.47, 0.45), verde=0.5, beiras=True)
grava(m, "Porta_Traicao_Folhas", "porta_traicao", "Portas", ["madeira_porta_traicao", "ferro"])
grava(tra.construir(Malha()), "Castelo_Poente", "castelo", "Castelo")

diz("peças pequenas…")
grava(pequenas.alicerces(cota), "Alicerces", "castelo", "Vestigios")
pequenas.muretes(cota).objeto("Muretes", ["pedra"], MATS, "cerca", GRUPOS["Vestigios"], suave=30)
grava(pequenas.capela(cota), "Capela", "capela", "Vestigios")
objeto_marco = pequenas.marco()
objeto_marco.objeto("Marco_Geodesico", ["cal", "faixa_preta"], MATS, "marco_geodesico", GRUPOS["Vestigios"], suave=40)
bordo, agua = pequenas.tanques()
bordo.tirar_enterradas(cota)
bordo.objeto("Tanques", ["pedra"], MATS, "castelo", GRUPOS["Vestigios"], suave=28)
agua.objeto("Tanques_Agua", ["agua"], MATS, "castelo", GRUPOS["Vestigios"])

# patamar de chapa à porta, corrimão castanho e degraus de pedra na subida N (fotos 64 e 69)
m = Malha()
s = TRAICAO["fora"]["sole"]
s -= 0.36   # a chapa fica um degrau abaixo da soleira (foto 64)
# assenta na rocha, sem pés à vista, e a beira de fora corta em diagonal por baixo do corrimão (fotos T7 e T8 e LiDAR)
m.prisma([(-12.02, 67.28), (-10.2, 67.28), (-9.95, 68.1), (-10.1, 68.95), (-11.72, 67.75)], s - 0.10, s - 0.01, fundo=True)
m.objeto("Escada_Norte_Patamar", ["chapa"], MATS, "escada_norte", GRUPOS["Portas"])
# o corrimão castanho e os degraus talhados na laje: a linha da foto 69, passada ao chão pela câmara da V10
CORRIMAO = [(11.75, 91.0), (11.35, 90.0), (10.8, 88.9), (10.2, 87.7), (9.55, 86.4), (8.9, 85.1), (8.35, 83.7), (7.8, 82.2)]
SUBIDA = [(9.9, 90.0), tuple(ESCADA.A), tuple(ESCADA.B), (7.0, 83.2)]
m = pequenas.corrimao(cota, CORRIMAO)
# corrimão do patamar: uma só barra; a linha em planta é a da nuvem LiDAR e a altura, 0,6 m, sai das fotos 64 e T8
BARRA = [(-11.95, 67.33, s + 0.60), (-10.25, 68.76, s + 0.62), (-9.10, 69.60, s + 0.62), (-8.70, 69.68, s + 0.58)]
for a, c in zip(BARRA[:-1], BARRA[1:]):
    m.viga(a, c, 0.055, 0.045)
for q in (BARRA[0], tuple(np.mean(BARRA[:2], axis=0)), BARRA[1], BARRA[3]):
    # os prumos da chapa acabam nela; o último, já fora dela, vai à rocha
    m.viga((q[0], q[1], s - 0.05 if q[0] < -10.0 else cota(q[0], q[1]) - 0.15), q, 0.05, 0.05)
m.objeto("Escada_Norte_Corrimao", ["corrimao"], MATS, "escada_norte", GRUPOS["Portas"])
Ve_, Fe_, Ce_ = ESCADA.malha(lambda x, y: terreno.amostra(Z, x, y))
objeto("Escada_Norte_Degraus", Ve_, Fe_, ["rocha_aflora"], MATS, "escada_norte", GRUPOS["Portas"], cor=Ce_, metros=8.0, suave=35)

# ---------------------------------------------------------------- vegetação
diz("vegetação…")
recinto = shapely.concave_hull(shapely.MultiPoint(np.vstack([
    planta.CERCA_E[:, :2], planta.CASTELO_E[:, :2], planta.ESTREITO[:, :2], planta.PANO_N[:, :2], planta.TRAICAO_O[:, :2],
    planta.PONTA_O[:, :2], planta.POENTE[:, :2], [(-14.2, 28.7), (-14.0, 20.0), (-20, 5.0), (-24, -10.0), (-23, -55.0)]])), 0.35)
pes = shapely.union_all([planta.poligono(t) for t in (*planta.MUROS.values(), planta.PANO_N, planta.RESTO_N)]
                        + [shapely.LineString([q[:2] for q in p]).buffer(l_ / 2) for p, l_ in planta.ALICERCES.values()]
                        + [shapely.LineString(p).buffer(0.35) for p, _h in pequenas.MURETES] + [shapely.Polygon(planta.CAPELA)])
rng = np.random.default_rng(1144)
lista = {"castanheiro": [], "sobreiro": []}
LID = np.load(AQUI / "dados/lidar.npz")
veg_largo = terreno.ndi.uniform_filter((terreno.VEG > 0.5).astype(float), 17)
for x, y, topo, _, r in LID["arvores"]:
    x, y, r = float(x), float(y), float(np.clip(r, 1.0, 5.5))
    p = shapely.Point(x, y)
    if math.hypot(x, y) > RAIO - 2 or recinto.buffer(1.0).contains(p):
        continue
    if math.hypot(x - 14.5, y + 66.9) < 6.5 or math.hypot(x - 8.5, y + 88) < 5:   # o carreiro donde se vê a Porta do Sol e a ponta sul está limpo
        continue
    r = min(r, pes.distance(p) - 1.0, recinto.distance(p) - 1.0, RAIO - 0.6 - math.hypot(x, y))
    sobra = float(np.clip(1 - terreno.amostra(veg_largo, x, y) * 1.4, 0, 1))
    especie = "sobreiro" if rng.random() < 0.2 + 0.6 * sobra else "castanheiro"
    a8 = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    zz = [cota(x + 0.4 * math.cos(q), y + 0.4 * math.sin(q)) for q in a8]
    z, h = min(zz), float(topo) - ZREF - min(zz)
    if r < 1.0 or h < 2.0 or max(zz) - min(zz) > 1.6 or cota(x, y) > z + 1.2:
        continue
    if math.hypot(x + 12, y + 70) < 9:   # à frente da ponta sul só há arbustos baixos (foto 35)
        r, h = min(r, 1.4), min(h, 2.8)
    if especie == "sobreiro":
        h = min(h, 2.2 * r + 1.2)
    lista[especie].append(dict(x=x, y=y, z=z, h=h, raio=r, tipo="folhosa"))
a = planta.ARVORE   # a única árvore grande do recinto, junto ao pano E do castelo (fotos 25 e 75)
za = cota(a["x"], a["y"])
# plantas e árvores por instâncias (pecas/plantas.py)
PL = plantas.modelos(MATS)
TRI = {}
for nome_, l_, sem_ in (("arvores_castanheiros", lista["castanheiro"], 21), ("arvores_sobreiros", lista["sobreiro"], 22)):
    TRI[nome_] = plantas.arvores(nome_, l_, PL["copa"], GRUPOS["Vegetacao"], sem_, PL["copa_larga"])
TRI["arvores_recinto"] = plantas.arvores("arvores_recinto", [dict(x=a["x"], y=a["y"], z=za, h=a["topo"] - za, raio=a["raio"])], PL["copa_perto"], GRUPOS["Vegetacao"], 25)
# plantas baixas
eixo = [np.array(d[k]["ponto"]) for d in (SOL, FONTE, RECINTOS, TRAICAO) for k in d]
tanq = shapely.union_all([shapely.Polygon(t["pol"]) for t in planta.TANQUES]).buffer(0.9)
penedos_pl = shapely.union_all([p for _, p, _ in rebaixo])
obras = shapely.union_all([pes.buffer(0.35), tanq, shapely.Point(planta.MARCO).buffer(1.2), shapely.LineString(SUBIDA).buffer(1.0), penedos_pl])
trilho = classes["terra"]


def sitio(x, y, pol):
    return shapely.contains_xy(pol, x, y)


def longe_das_portas(x, y, d=2.2):
    return np.min([np.hypot(x - e[0], y - e[1]) for e in eixo], 0) > d


def espalha(caixa, n, semente):
    """Pontos desencontrados (grelha com sorteio dentro da célula): nem buracos nem montes por acaso."""
    r = np.random.default_rng(semente)
    x0, y0, x1, y1 = caixa
    c = math.sqrt((x1 - x0) * (y1 - y0) / n)
    gx, gy = np.meshgrid(np.arange(x0, x1, c), np.arange(y0, y1, c))
    p = np.column_stack([gx.ravel(), gy.ravel()]) + r.uniform(0, c, (gx.size, 2))
    return p[:, 0], p[:, 1], r


# 1. mato das encostas: arbustos densos de 0,5 a 1,8 m por cima de erva seca, com a altura que a nuvem mediu
na_erva = shapely.union_all([classes["erva"], MATO]).difference(obras).difference(trilho.buffer(0.3)).buffer(-0.05)
x, y, r_ = espalha((-91, -91, 91, 91), 11000, 311)
PERTO = recinto.buffer(8).union(shapely.Point(7, -78).buffer(15))   # onde as vistas chegam ao pé das plantas
perto_ = shapely.contains_xy(PERTO, x, y)
gm = fbm3(x, y, 0 * x, 8.0, 97, 3)   # o mato junta-se em manchas; entre elas fica erva seca
moita_ = 1 + 0.75 * np.clip((gm - 0.42) * 5, 0, 1) * np.where(x > 12, 1.0, 0.4)   # nas manchas de nascente é mais alto (V02 e V09)
h_ = np.clip(terreno.amostra(terreno.ndi.maximum_filter(np.minimum(terreno.VEG, 2.4), 5), x, y), 0, 2.0)
sel = sitio(x, y, MATO.buffer(-0.15).intersection(na_erva)) & (np.hypot(x, y) < RAIO - 3.2) & longe_das_portas(x, y, 3.2)
sel &= r_.random(len(x)) < np.where((x > 14) & (y > -30) & (y < 60) & perto_, 1.0, np.clip((gm - 0.38) * 5.0, 0.15, 1.0)) * np.where(perto_, 0.95, np.where((np.hypot(x, y) > 55) & (x < 0), 0.42, 0.85))
sel &= ~((x > 5) & (x < 13) & (y > -68) & (y < -56)) & ~((x > -10) & (x < 12) & (y > 8) & (y < 19.5))
mato = [(a_, b_, float(np.clip((0.55 + 0.62 * c_) * k_ * e_, 0.5, 1.9)), float(l_)) for a_, b_, c_, e_, k_, l_ in
        zip(x[sel], y[sel], h_[sel], moita_[sel], r_.uniform(0.7, 1.25, sel.sum()), r_.uniform(1.1, 1.7, sel.sum()))]
# de onde se tiraram as fotografias do chão (V04 a V08, V10 a V12) não há arbustos altos à volta
FOTOGRAFOS = shapely.MultiPoint([(3.75, -17.96), (14.54, -66.93), (-6.44, 45.0), (18.44, -20.0), (8.5, -88.0), (17.6, 112.5), (-5.5, 17.9), (-9.44, 69.85)]).buffer(3.2)
mato = [q for q in mato if not FOTOGRAFOS.contains(shapely.Point(q[:2]))]
folga = shapely.union_all([pes, penedos_pl])
mato = [(a_, b_, h, min(l_, max(0.5, (folga.distance(shapely.Point(a_, b_)) + 0.30) / (0.75 * h)))) for a_, b_, h, l_ in mato]
# as moitas grandes em cima da ponta sul, a poente (V01 e V03)
CIMO = [(-15.6, -65.6, 1.5, 1.5), (-15.2, -64.3, 1.6, 1.5), (-15.6, -63.0, 1.5, 1.5), (-14.4, -62.4, 1.3, 1.4), (-14.2, -63.8, 1.2, 1.4)]
pt_ = [PERTO.contains(shapely.Point(q[:2])) for q in mato]
TRI["longe"] = plantas.plantar("Vegetacao_Longe", [q for q, e in zip(mato, pt_) if not e], PL["longe"], cota, GRUPOS["Vegetacao"], 701, 0.10)
TRI["longe"] += plantas.plantar("Vegetacao_Cimo", CIMO, PL["longe"], cota, GRUPOS["Vegetacao"], 709, 0.08)
# mato encostado: ao pé dos panos de nascente e na orla das lajes, em grupos (V02, V03 e V09)
x, y, r_ = espalha((-32, -84, 48, 76), 15000, 361)
FORA_E = shapely.LineString(LINHA_E[_o])
de_fora = x > np.interp(y, LINHA_E[_o, 1], LINHA_E[_o, 0]) + 0.3
P_ = shapely.points(x, y)
ao_muro, a_rocha = shapely.distance(FORA_E, P_), shapely.distance(shapely.boundary(classes["rocha"]), P_)
g_ = fbm3(x, y, 0 * x, 6.0, 363, 2)
prob = np.where(ao_muro < 7.5, np.where((y > 4) & (y < 56), 0.62, 0.30) * np.clip((g_ - 0.34) * 5, 0.15, 1), np.where(a_rocha < 1.3, 0.55 * np.clip((g_ - 0.40) * 6, 0, 1), 0.0))
sel = de_fora & (np.hypot(x, y) < RAIO - 3.2) & sitio(x, y, na_erva) & longe_das_portas(x, y, 3.0) & (r_.random(len(x)) < prob) & ~sitio(x, y, FOTOGRAFOS) & ~((x > 3) & (x < 13) & (y > -88) & (y < -56.5))
encostado = [(a_, b_, float(h), float(l_)) for a_, b_, h, l_ in zip(x[sel], y[sel], r_.uniform(0.7, 1.6, sel.sum()), r_.uniform(1.0, 1.5, sel.sum()))]
encostado = [(a_, b_, h, min(l_, max(0.5, (folga.distance(shapely.Point(a_, b_)) + 0.25) / (0.75 * h)))) for a_, b_, h, l_ in encostado]
TRI["encostado"] = plantas.plantar("Vegetacao_Encostado", [q for q in encostado if shapely.MultiPoint([(8.5, -88.0), (14.54, -66.93)]).distance(shapely.Point(q[:2])) >= 20], PL["longe"], cota, GRUPOS["Vegetacao"], 711, 0.10)
# ao pé da cerca, urzes e giestas misturadas
rg = np.random.default_rng(702)
gi = rg.random(len(mato)) < 0.30
# e à frente da V08 só giestas de hastes finas
CAMARAS = shapely.MultiPoint([(8.5, -88.0), (14.54, -66.93)])
v08 = np.array([CAMARAS.distance(shapely.Point(q[:2])) for q in mato]) < 20
FINAS = [(q[0], q[1], min(q[2], 1.3), min(q[3], 1.3)) for q, v in zip(mato, v08) if v]
FINAS += [(q[0], q[1], min(q[2], 1.3), min(q[3], 1.3)) for q in encostado if CAMARAS.distance(shapely.Point(q[:2])) < 20]
MEDIAS = [q for q in FINAS if CAMARAS.distance(shapely.Point(q[:2])) >= 6.5]
FINAS = [q for q in FINAS if q not in MEDIAS]
TRI["giesta_media"] = plantas.plantar("Vegetacao_Giesta_Media", MEDIAS, PL["giesta_media"], cota, GRUPOS["Vegetacao"], 712, 0.08)
gi, pt_ = gi & ~v08, [e and not v for e, v in zip(pt_, v08)]
TRI["urze"] = plantas.plantar("Vegetacao_Urze", [q for q, e, g in zip(mato, pt_, gi) if e and not g], PL["urze"], cota, GRUPOS["Vegetacao"], 703, 0.10)
giestas = [(q[0], q[1], q[2] * 1.05, q[3] * 0.85) for q, e, g in zip(mato, pt_, gi) if e and g]

# 2. giestas e tojos soltos no recinto, 0,3 a 0,8 m, por grupos, à volta dos trilhos e das rochas (V02, V11)
dentro_ = recinto.buffer(-0.6)
x, y, r_ = espalha((-30, -72, 24, 68), 5200, 321)
g_ = fbm3(x, y, 0 * x, 9.0, 91, 2)
beira = np.array([min(trilho.distance(p), classes["rocha"].distance(p)) for p in shapely.points(x, y)])
sel = sitio(x, y, classes["erva"].difference(obras).difference(trilho.buffer(0.30)).intersection(dentro_)) & longe_das_portas(x, y, 1.8)
sel &= r_.random(len(x)) < np.clip((g_ - 0.40) * 3.6, 0.07, 0.80) * np.where(beira < 1.6, 1.7, 0.8)
sel &= ~((np.abs(x + 1) < 6) & (y > 9) & (y < 19.5) & (r_.random(len(x)) < 0.8))
soltas = [(a_, b_, float(r_.uniform(0.40, 1.0)), float(r_.uniform(0.9, 1.5))) for a_, b_ in zip(x[sel], y[sel])]
gs = r_.random(len(soltas)) < 0.65
giestas += [q for q, g in zip(soltas, gs) if g]
TRI["urze"] += plantas.plantar("Vegetacao_Tojo", [q for q, g in zip(soltas, gs) if not g], PL["tojo"], cota, GRUPOS["Vegetacao"], 704, 0.10)

# 3. plantas que as fotografias mostram num sítio certo: (x, y, altura, largura)
CERTAS = [(-0.9, 18.75, 1.3, 0.8), (2.7, 17.4, 1.5, 0.9), (3.4, 17.9, 1.2, 0.9), (-7.0, 18.2, 0.8, 1.0),          # ao pé do muro entre recintos (30, 47, 59)
          (12.4, -54.6, 1.5, 1.0), (13.6, -56.0, 1.3, 1.2), (13.4, -53.4, 1.6, 1.0), (14.2, -58.0, 1.4, 1.1), (12.9, -57.4, 1.0, 1.2),   # à direita da Porta do Sol (37)
          (3.2, -63.6, 1.3, 1.1), (4.4, -62.4, 0.9, 1.1),                                                       # à esquerda (37)
          (4.8, -79.6, 1.3, 1.3), (5.8, -80.4, 1.2, 1.3), (3.4, -80.2, 1.1, 1.3), (6.6, -78.6, 1.0, 1.2), (7.6, -79.8, 1.2, 1.2), (4.2, -78.4, 0.9, 1.3),
          (4.0, -81.2, 1.3, 1.3), (5.0, -81.8, 1.2, 1.4), (6.0, -81.4, 1.3, 1.3), (5.4, -80.9, 1.3, 1.3), (6.6, -81.0, 1.1, 1.3),        # frente da V08 (35)
          (10.5, 70.3, 1.3, 1.3), (9.4, 71.0, 1.2, 1.3), (12.1, 70.4, 1.1, 1.3), (8.6, 71.3, 0.9, 1.3), (-3.1, 69.8, 1.3, 1.4), (-4.8, 70.0, 1.4, 1.3),
          (-6.6, 69.4, 1.2, 1.3), (-1.6, 70.3, 1.0, 1.3), (0.5, 69.8, 0.9, 1.2), (17.4, 60.6, 1.9, 1.1), (20.1, 66.8, 1.2, 1.4), (20.4, 69.9, 1.3, 1.4),
          (22.7, 67.6, 1.4, 1.4), (19.6, 68.4, 1.1, 1.4), (13.6, 70.6, 1.0, 1.3)]   # frente da V08 (35)
certas = [q for q in CERTAS if not obras.contains(shapely.Point(q[:2]))]
# ao alcance das câmaras do chão (V05, V08) as giestas são de hastes finas, às centenas
PERTISSIMO = shapely.MultiPoint([(5.4, -80.4), (13.2, -55.6), (3.8, -63.0)]).buffer(3.4)
fino = [q for q in certas if PERTISSIMO.contains(shapely.Point(q[:2]))]
giestas += [q for q in certas if q not in fino]
fino += FINAS
print("finas", len(fino), len(MEDIAS))
TRI["giesta_perto"] = plantas.plantar("Vegetacao_Giesta_Perto", fino, PL["giesta_perto"], cota, GRUPOS["Vegetacao"], 708, 0.06)
TRI["giesta"] = plantas.plantar("Vegetacao_Giesta", giestas, PL["giesta"], cota, GRUPOS["Vegetacao"], 705, 0.06)

# 4. fetos verdes diante do abrigo da ponta sul (fotos 03 e 49)
x, y, r_ = espalha(FETOS.bounds, 260, 331)
sel = sitio(x, y, FETOS.difference(obras).difference(trilho.buffer(0.2)))
TRI["feto"] = plantas.plantar("Vegetacao_Fetos", [(a_, b_, float(r_.uniform(0.8, 1.15)), float(r_.uniform(0.9, 1.25))) for a_, b_ in zip(x[sel], y[sel])],
                              PL["feto"], cota, GRUPOS["Vegetacao"], 706)

# 5. touceiras de erva seca, densas e baixas, no recinto e à volta
x, y, r_ = espalha((-34, -84, 34, 78), 20500, 341)
g_ = fbm3(x, y, 0 * x, 3.2, 95, 3)
sel = sitio(x, y, classes["erva"].difference(obras).difference(trilho.buffer(0.10))) & longe_das_portas(x, y, 0.9) & (np.hypot(x, y) < RAIO - 2)
sel &= shapely.contains_xy(recinto.buffer(6), x, y)
sel &= r_.random(len(x)) < np.clip((g_ - 0.30) * 3.0, 0.22, 0.95)
erva_ = [(a_, b_, float(np.clip(0.24 + 0.55 * (q_ - 0.3), 0.18, 0.46) * k_), float(l_)) for a_, b_, q_, k_, l_ in
         zip(x[sel], y[sel], g_[sel], r_.uniform(0.75, 1.3, sel.sum()), r_.uniform(1.0, 1.6, sel.sum()))]
TRI["erva"] = plantas.plantar("Vegetacao_Erva", erva_, PL["erva"], cota, GRUPOS["Vegetacao"], 707, 0.04)
diz("plantas", TRI, "mato", len(mato), "encostado", len(encostado), "soltas", len(soltas), "erva", len(erva_))
MEDIDAS["vegetacao"] = {"castanheiros": len(lista["castanheiro"]), "sobreiros": len(lista["sobreiro"]), "recinto": 1, "arbustos": len(mato) + len(encostado),
                        "giestas_soltas": len(soltas), "tufos_erva": len(erva_), "triangulos": TRI}

# ---------------------------------------------------------------- medidas e âncoras das placas
MEDIDAS["muros"] = {}
for nome, t in {**planta.MUROS, "muro_alto": planta.MURO_ALTO, "pano_n": planta.PANO_N}.items():
    MEDIDAS["muros"][nome] = {"comprimento": float(shapely.LineString(t[:, :2]).length), "topo": [float(t[:, 4].min() + ZREF), float(t[:, 4].max() + ZREF)]}
MEDIDAS["portas"] = {n: {k: {q: v for q, v in b.items() if q != "s"} for k, b in d.items()} for n, d in
                     (("porta_sol", SOL), ("porta_fonte", FONTE), ("porta_recintos", RECINTOS), ("porta_traicao", TRAICAO))}
MEDIDAS["marco_geodesico"] = {"chao": planta.MARCO_BASE + ZREF, "topo": planta.MARCO_TOPO + ZREF}
MEDIDAS["ancoras"] = {"porta_sol": [6.5, 22.6, 57.6], "porta_fonte": [9.6, 22.8, 46.3], "porta_recintos": [-3.7, 34.1, -20.6],
                      "porta_traicao": [-11.4, 30.2, -65.6]}
(AQUI / "saida").mkdir(exist_ok=True)
passagens = []
for d in (SOL, RECINTOS, TRAICAO):
    a, c = np.array(d["fora"]["ponto"]), np.array(d["dentro"]["ponto"])
    n = (a - c) / np.linalg.norm(a - c)
    passagens.append([[*(a + n * 1.0), d["fora"]["sole"]], [*a, d["fora"]["sole"]], [*c, d["dentro"]["sole"]], [*(c - n * 1.0), d["dentro"]["sole"]]])
(AQUI / "saida/passagens.json").write_text(json.dumps([[list(map(float, q)) for q in p] for p in passagens]))
if not RAPIDO:
    MEDIDAS["texturas_polyhaven"] = polyhaven.aplicar(excluir=("madeira_porta_sol", "madeira_porta_traicao", "adarve", "chao_trilho", "cal", "ferro"))
    MEDIDAS["texturas_foto"] = fontes_fotos()
    (AQUI / "dados/medidas.json").write_text(json.dumps(_arred(MEDIDAS), ensure_ascii=False, indent=1))
print(json.dumps(_arred(MEDIDAS), ensure_ascii=False))

# ---------------------------------------------------------------- exportação
diz("exporta…")
glb = AQUI / "saida/castro-laboreiro-bruto.glb"
bpy.ops.export_scene.gltf(filepath=str(glb), export_format="GLB", export_extras=True, export_yup=True, export_apply=True,
                          export_image_format="JPEG", export_jpeg_quality=82, export_vertex_color="ACTIVE",
                          export_active_vertex_color_when_no_material=True)
diz("GLB bruto", round(glb.stat().st_size / 1e6, 2), "MB")
# o -bruto (com cada planta no seu nó) é o que o tecnico.py e o verificar_chao.py medem
inst = AQUI / "saida/castro-laboreiro-instancias.glb"
diz("instâncias", plantas.instanciar(glb, inst))
if RAPIDO:
    sys.exit(0)
SAIDA.mkdir(parents=True, exist_ok=True)
final = SAIDA / "castro-laboreiro.glb"
# grelha de 16 bits comum a toda a cena: cada peça com a sua abria frestas entre as classes do chão
# o bpy do PyPI não traz o Draco: comprime-se com o glTF Transform; depois as texturas JPEG -> WebP
subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "draco", str(inst), str(final), "--quantize-position", "16", "--quantization-volume", "scene",
                "--quantize-texcoord", "14"], check=True)
subprocess.run([sys.executable, str(RAIZ / "pipeline/kit/webp.py"), str(final)], check=True)
diz("GLB Draco", round(final.stat().st_size / 1e6, 2), "MB")

if "--capa" in sys.argv:
    sc = bpy.context.scene
    sc.render.engine, sc.cycles.device, sc.cycles.samples, sc.cycles.use_denoising = "CYCLES", "CPU", 32, True
    sc.view_settings.view_transform = "AgX"
    w = bpy.data.worlds.new("mundo")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.80, 0.76, 0.68, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.65
    luz = bpy.data.lights.new("sol", "SUN")
    luz.energy, luz.angle = 3.6, math.radians(3)
    so = bpy.data.objects.new("sol", luz)
    sc.collection.objects.link(so)
    so.rotation_euler = Vector((-0.4545, 0.4545, 0.766)).to_track_quat("Z", "Y").to_euler()
    cam = bpy.data.cameras.new("cam")
    co = bpy.data.objects.new("cam", cam)
    sc.collection.objects.link(co)
    sc.camera = co
    cam.lens, cam.clip_end = 50, 5000
    a, e, alvo = math.radians(200), math.radians(34), Vector((0, -2, 18))
    co.location = alvo + Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))) * 300
    co.rotation_euler = (alvo - co.location).to_track_quat("-Z", "Y").to_euler()
    sc.render.resolution_x, sc.render.resolution_y = 1280, 800
    sc.render.image_settings.file_format, sc.render.image_settings.quality = "JPEG", 84
    sc.render.filepath = str(SAIDA / "capa.jpg")
    bpy.ops.render.render(write_still=True)
    diz("capa")
