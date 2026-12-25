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
from kit import arvores, chao, polyhaven, solo  # noqa: E402
from kit.cena import Obra  # noqa: E402
from kit.fotos import fontes_fotos  # noqa: E402
from kit.geometria import _arred  # noqa: E402
from kit.materiais import MATS as KMATS  # noqa: E402
from pecas import materiais, pequenas, planta, portas, rochas, terreno  # noqa: E402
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
disco = chao.disco(RAIO - 0.15)
classes = chao.ler(AQUI / "dados/chao.json")
classes = classes[0] if isinstance(classes, tuple) else classes
corr = []
for p, n, _s, larg, comp, _r in PORTAS_CHAO:
    corr.append(shapely.LineString([p - n * 1.6, p + n * min(comp, 0.8)]).buffer(larg / 2 + 0.12, cap_style="flat"))
corr = shapely.union_all(corr)
classes = {k: g.difference(corr) for k, g in classes.items()}
classes["terra"] = classes["terra"].union(corr)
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
MEDIDAS["encosta_a_pique_m2"] = round(float(pique.area), 1)
# a erva e os trilhos são chão corrido: sem os picos que as plantas deixam na nuvem
pe = terreno.ndi.gaussian_filter((terreno.dentro(classes["erva"]) | terreno.dentro(classes["terra"])).astype(float), 1.0)
Z = Z * (1 - pe) + terreno.ndi.gaussian_filter(terreno.ndi.grey_opening(Z, 7), 1.6) * pe
sol = np.clip(4 - np.hypot(terreno.X - 9, terreno.Y + 58) / 3, 0, 1) * terreno.dentro(classes["rocha"])
Z = Z * (1 - sol) + terreno.ndi.gaussian_filter(Z, 1.1) * sol
# na rocha acentuam-se as quebras do relevo (o LiDAR a 25 cm boleia as arestas e enche as fendas)
pr = terreno.ndi.gaussian_filter(terreno.dentro(classes["rocha"]).astype(float), 1.0) * np.clip(1.4 - terreno.DIST / 0.4, 0, 1)
pr = pr * np.clip(np.hypot(terreno.X - 9, terreno.Y + 58) / 3 - 3, 0, 1)   # os dois da Porta do Sol são lisos (foto 37)
Z = Z + pr * np.clip(0.9 * (Z - terreno.ndi.gaussian_filter(Z, 2.5)), -0.30, 0.18)
# debaixo do mato o relevo não se vê: alisado, para a malha não gastar triângulos nele
pm = terreno.ndi.gaussian_filter(terreno.dentro(classes["mato"]).astype(float), 1.5)
pm = np.clip((pm - 0.6) / 0.4, 0, 1)
Z = Z * (1 - pm) + terreno.ndi.gaussian_filter(terreno.ndi.grey_opening(Z, 9), 3.0) * pm
# pontos do relevo todos na rocha à vista dentro e à volta da cerca; mais longe basta a árvore quaternária
zona = shapely.box(-32, -78, 34, 90)
rocha = classes["rocha"].intersection(zona)
G2 = np.hypot(*np.gradient(np.gradient(Z)[0])) + np.hypot(*np.gradient(np.gradient(Z)[1]))
sel = shapely.contains_xy(rocha.buffer(0.2), terreno.X, terreno.Y) & (G2 > 0.05)
extra = np.column_stack([terreno.X[sel], terreno.Y[sel]])
pecas_chao = chao.malhas_adaptativas(classes, xs, xs, Z, disco, tol=0.09, nivel_max=5, segmento=0.8, pontos_extra=extra)
V, F = pecas_chao.pop("rocha")
obs = solo.objetos(pecas_chao, pai=GRUPOS["Terreno"], paleta=materiais.PALETA_CHAO)
obs["terra"]["elemento"] = "caminhos"
MEDIDAS["chao"] = {n: {"area_m2": round(float(classes[n].intersection(disco).area), 1),
                       "triangulos": len(F if n == "rocha" else pecas_chao[n][1])} for n in classes}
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
MATS["chao_erva"] = KMATS["chao_erva"]
for nome_, elem_, quais in (("Afloramentos_Penedos", "afloramentos", False), ("Afloramentos_Ponta_Sul", "reduto", True)):
    sel_ = [i for i, p in enumerate(na_ponta) if p == quais]
    F_ = np.array(esculpidos.f)[sel_]
    vs_, inv_ = np.unique(F_, return_inverse=True)
    objeto(nome_, Ve[vs_], inv_.reshape(F_.shape), ["rocha_aflora", "chao_erva"], MATS, elem_, GRUPOS["Afloramentos"],
           mat_f=np.array(esculpidos.m)[sel_].tolist(), cor=(np.array(esculpidos.c) * luz[:, None])[vs_], metros=8.0, suave=38)
Na = materiais.normais_v(V, F)
luz = np.ones(len(V))
perto = shapely.contains_xy(zona, V[:, 0], V[:, 1])
luz[perto] = 0.35 + 0.65 * materiais.abertura(V[perto], Na[perto], SOLO, raios=10) ** 0.9
objeto("Afloramentos", V, F, ["rocha_aflora"], MATS, "afloramentos", GRUPOS["Afloramentos"],
       cor=materiais.tom_rocha(V, Na) * luz[:, None], metros=8.0, suave=32)


def cota(x, y):
    h = SOLO.ray_cast(Vector((x, y, 90.0)), Vector((0, 0, -1)))[0]
    return h.z if h is not None else float(terreno.amostra(Z, x, y))




def assente(x, y):
    h = SOLO_CIMA.ray_cast(Vector((x, y, 90.0)), Vector((0, 0, -1)))[0]
    return h.z if h is not None else None


# ---------------------------------------------------------------- muros e portas
diz("muros…")
ZE = niveis(4, 37, 21.2, 11)
ZR = niveis(18, 36, 32.6, 12)
ZN = niveis(14, 37, 33.9, 13)
MP = MATERIAIS + ["fundo_escuro"]


def grava(m, nome, elemento, grupo, mats=MP):
    if m.v:
        MEDIDAS["pedras_enterradas_tiradas"] = MEDIDAS.get("pedras_enterradas_tiradas", 0) + m.tirar_enterradas(cota, assente=assente)
        m.objeto(nome, mats, MATS, elemento, GRUPOS[grupo], suave=28)
        MEDIDAS.setdefault("triangulos_obra", {})[nome] = sum(len(f) - 2 for f in m.f)


cerca = Pano(planta.CERCA_E, cota, ZE, 21, pontas=(True, False))
m = Malha()
b = portas.porta(m, cerca, SOL["fora"], SOL["dentro"], aro=0.68, k=7)
A, B = portas.tunel(m, cerca, b)
portas.soleira(m, cerca.r, A, 0.5, SOL["fora"]["sole"] + 0.02)
grava(m, "Porta_Sol", "porta_sol", "Portas")
m = Malha()
portas.folhas(m, A, B, 0.62, (88, 32), (0.36, 0.42, 0.40))
grava(m, "Porta_Sol_Folhas", "porta_sol", "Portas", ["madeira_porta_sol", "ferro"])
m = Malha()
b = portas.porta(m, cerca, None, FONTE["dentro"])
portas.tunel(m, cerca, b, fundo_cego=1.2)
grava(m, "Porta_Fonte", "porta_fonte", "Portas")
grava(cerca.construir(Malha()), "Cerca_Nascente", "cerca", "Cerca")
grava(Pano(planta.MURO_ALTO, cota, ZE, 22, minimo=2, base_z=20.8, falta=-0.05, lajes=0.4, passo=0.5).construir(Malha()),
      "Cerca_Muro_Alto", "cerca", "Cerca")
grava(Pano(planta.PONTA_O, cota, ZE, 23, falta=0.02).construir(Malha()), "Cerca_Ponta_Oeste", "cerca", "Cerca")
grava(Pano(planta.POENTE, cota, ZE, 24, minimo=2, falta=0.03, lajes=0.3).construir(Malha()), "Cerca_Poente", "cerca", "Cerca")

grava(Pano(planta.CASTELO_E, cota, ZE, 25, pontas=(False, True)).construir(Malha()), "Castelo_Nascente", "castelo", "Castelo")
grava(Pano(planta.ESTREITO, cota, ZE, 26, minimo=2, lajes=0.2).construir(Malha()), "Castelo_Muro_Estreito", "castelo", "Castelo")

rec = Pano(planta.RECINTOS, cota, ZR, 27)
m = Malha()
b = portas.porta(m, rec, RECINTOS["fora"], RECINTOS["dentro"], aro=0.62, k=7)
A, _ = portas.tunel(m, rec, b)
portas.soleira(m, rec.r, A, 0.45, 29.02)
grava(m, "Porta_Recintos", "porta_recintos", "Portas")
grava(rec.construir(Malha()), "Muro_Recintos", "castelo", "Castelo")

grava(Pano(planta.RESTO_N, cota, ZN, 28).construir(Malha()), "Castelo_Norte_Resto", "castelo", "Castelo")
grava(Pano(planta.PANO_N, cota, ZN, 29, minimo=2).construir(Malha()), "Castelo_Norte", "castelo", "Castelo")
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
portas.folhas(m, A, B, 0.50, (30, 66), (0.42, 0.36, 0.30))
grava(m, "Porta_Traicao_Folhas", "porta_traicao", "Portas", ["madeira_porta_traicao", "ferro"])
grava(tra.construir(Malha()), "Castelo_Poente", "castelo", "Castelo")

diz("peças pequenas…")
grava(pequenas.alicerces(cota), "Alicerces", "castelo", "Vestigios")
pequenas.muretes(cota).objeto("Muretes", ["pedra"], MATS, "cerca", GRUPOS["Vestigios"], suave=30)
grava(pequenas.capela(cota), "Capela", "capela", "Vestigios")
objeto_marco = pequenas.marco()
objeto_marco.objeto("Marco_Geodesico", ["cal"], MATS, "marco_geodesico", GRUPOS["Vestigios"])
bordo, agua = pequenas.tanques()
bordo.tirar_enterradas(cota)
bordo.objeto("Tanques", ["pedra"], MATS, "castelo", GRUPOS["Vestigios"], suave=28)
agua.objeto("Tanques_Agua", ["agua"], MATS, "castelo", GRUPOS["Vestigios"])

# patamar de chapa à porta, corrimão castanho e degraus de pedra na subida N (fotos 64 e 69)
m = Malha()
s = TRAICAO["fora"]["sole"]
s -= 0.36   # a chapa fica um degrau abaixo da soleira (foto 64)
m.prisma([(-12.25, 67.3), (-10.95, 67.3), (-10.75, 68.7), (-12.25, 68.7)], s - 0.07, s - 0.01, fundo=True)
for x, y in ((-12.2, 68.65), (-10.85, 68.65), (-11.0, 67.4), (-12.2, 67.4)):
    m.viga((x, y, min(cota(x, y), s) - 0.4), (x, y, s - 0.07), 0.07, 0.07)
m.objeto("Escada_Norte_Patamar", ["chapa"], MATS, "escada_norte", GRUPOS["Portas"])
SUBIDA = [(-11.15, 68.5), (-10.9, 70.0), (-10.1, 71.6), (-9.0, 73.2), (-7.8, 74.8), (-6.7, 76.6), (-5.8, 78.4)]
m = pequenas.corrimao(cota, [(x - 0.72, y - 0.25) for x, y in SUBIDA])
for a, c in (((-12.22, 67.35), (-12.22, 68.68)),):
    for h in (0.5, 0.95):
        m.viga((*a, s + h), (*c, s + h), 0.045, 0.045)
    for q in (a, c):
        m.viga((*q, s - 0.05), (*q, s + 0.95), 0.05, 0.05)
m.objeto("Escada_Norte_Corrimao", ["corrimao"], MATS, "escada_norte", GRUPOS["Portas"])
pequenas.degraus(cota, SUBIDA, 7).objeto("Escada_Norte_Degraus", ["pedra"], MATS, "escada_norte", GRUPOS["Portas"], suave=28)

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
obra = Obra(excluir=("Terreno", "Base", "Vegetacao", "Chao_", "Afloramentos"))
r1 = arvores.plantar(lista["castanheiro"], obra=obra, pai=GRUPOS["Vegetacao"], nome="arvores_castanheiros", semente=21,
                     cores={"folhosa": (0.33, 0.42, 0.17)}, tronco_frac=0.38)
r3 = arvores.plantar([dict(x=a["x"], y=a["y"], z=za, h=a["topo"] - za, raio=a["raio"], tipo="folhosa")],
                     pai=GRUPOS["Vegetacao"], nome="arvores_recinto", semente=25, cores={"folhosa": (0.33, 0.42, 0.17)}, tronco_frac=0.26)
KMATS.pop("arvore_copa_folhosa", None)   # outra cor de folhagem para os sobreiros
r2 = arvores.plantar(lista["sobreiro"], obra=obra, pai=GRUPOS["Vegetacao"], nome="arvores_sobreiros", semente=22,
                     cores={"folhosa": (0.25, 0.30, 0.18)}, tronco_frac=0.30)
for ob in r2["objetos"].values():
    for mt in ob.data.materials:
        if mt.name.startswith("arvore_copa_folhosa."):
            mt.name = "arvore_copa_sobreiro"
# mato baixo: máximos da altura da vegetação do LiDAR, entre 0,4 e 2,2 m
H = np.where((terreno.VEG > 0.4) & (terreno.VEG < 2.4), terreno.VEG, 0.0)
hs = terreno.ndi.gaussian_filter(H, 1.6)
pico = (hs == terreno.ndi.maximum_filter(hs, size=9)) & (hs > 0.30)
eixo = [np.array(d[k]["ponto"]) for d in (SOL, FONTE, RECINTOS, TRAICAO) for k in d]
tanq = shapely.union_all([shapely.Polygon(t["pol"]) for t in planta.TANQUES]).buffer(1.2)
fora_de = shapely.union_all([pes.buffer(0.8), tanq, classes["terra"].buffer(0.3), shapely.Point(planta.MARCO).buffer(2.5),
                             shapely.LineString(SUBIDA).buffer(1.5), shapely.union_all([p for _, p, _ in rebaixo]).buffer(0.2)])
matos = classes["mato"].intersection(shapely.box(-34, -80, 36, 80)).buffer(-0.1).difference(fora_de)
shapely.prepare(matos)
moitas = []
for r_, c_ in zip(*np.nonzero(pico)):
    x, y = float(xs[c_]), float(xs[r_])
    if math.hypot(x, y) > RAIO - 3 or min(math.hypot(x - e[0], y - e[1]) for e in eixo) < 5 or fora_de.contains(shapely.Point(x, y)):
        continue
    dentro = recinto.contains(shapely.Point(x, y))
    if rng.random() < (0.55 if dentro else 0.35):
        continue
    if -10 < x < 12 and 8 < y < 20 and dentro:   # a frente do muro entre recintos está limpa (foto 30)
        continue
    if 5 < x < 13 and -68 < y < -56:   # a frente da Porta do Sol também (foto 37)
        continue
    moitas.append((x, y, float(np.clip(H[r_, c_], 0.4, 1.0 if dentro else 1.7))))
# o mato das manchas à volta da cerca: giestas, urze e carqueja miúdas, desencontradas
for x, y in rng.uniform((-34, -80), (36, 80), (9000, 2)):
    if fbm3(x, y, 0.0, 4.0, 93) > 0.42 and matos.contains(shapely.Point(x, y)) and min(math.hypot(x - e[0], y - e[1]) for e in eixo) > 3.0 \
            and all(math.hypot(x - q[0], y - q[1]) > 0.8 for q in moitas[-60:]):
        moitas.append((float(x), float(y), float(rng.uniform(0.45, 1.05))))
perto = recinto.buffer(7)   # ao pé das muralhas, hastes finas; longe, menos e mais largas
shapely.prepare(perto)
eh = [perto.contains(shapely.Point(q[:2])) or (-6 < q[0] < 16 and q[1] < -60) for q in moitas]
pequenas.giestas([q for q, e in zip(moitas, eh) if e], cota, MATS, GRUPOS["Vegetacao"], laminas=85, largo=0.026)
pequenas.giestas([q for q, e in zip(moitas, eh) if not e], cota, MATS, GRUPOS["Vegetacao"], 503, "Vegetacao_Mato_Longe", laminas=22, largo=0.058)
diz("moitas", len(moitas), sum(eh))
# erva seca alta em tufos, por manchas (fotos 04, 30 e 59)
livre = classes["erva"].buffer(-0.15).difference(fora_de)
pt = rng.uniform((-30, -72), (24, 66), (14000, 2))
f_ = fbm3(pt[:, 0], pt[:, 1], 0 * pt[:, 0], 6.0, 91)
ok = shapely.contains_xy(livre, pt[:, 0], pt[:, 1]) & (rng.random(len(pt)) < np.clip((f_ - 0.36) * 3.2, 0.05, 1)) \
    & shapely.contains_xy(recinto.buffer(2), pt[:, 0], pt[:, 1])
tufos = [(float(x), float(y), float(rng.uniform(0.28, 0.62))) for x, y in pt[ok]]
pequenas.giestas(tufos, cota, MATS, GRUPOS["Vegetacao"], 502, "Vegetacao_Erva",
                 cores=((0.74, 0.64, 0.42), (0.80, 0.68, 0.42), (0.58, 0.60, 0.34)), laminas=30, largo=0.013, abre=0.42)
diz("tufos", len(tufos))
MEDIDAS["vegetacao"] = {"castanheiros": r1["plantadas"], "sobreiros": r2["plantadas"], "recinto": r3["plantadas"], "moitas": len(moitas), "tufos_erva": len(tufos)}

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
    MEDIDAS["texturas_polyhaven"] = polyhaven.aplicar(excluir=("madeira_porta_sol", "madeira_porta_traicao"))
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
if RAPIDO:
    sys.exit(0)
SAIDA.mkdir(parents=True, exist_ok=True)
final = SAIDA / "castro-laboreiro.glb"
# o bpy do PyPI não traz o Draco: comprime-se com o glTF Transform; depois as texturas JPEG -> WebP
subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "draco", str(glb), str(final), "--quantize-position", "15"], check=True)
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
