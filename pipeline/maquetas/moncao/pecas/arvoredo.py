"""Árvores (L01, L09, G23): posição, altura e copa da nuvem de pontos de 2025, com as copas do kit (kit/arvores.py).

Perto das muralhas e nas praças as copas são as do kit, por inteiro; ao longe são as mesmas, com menos tufos (são mais de
mil). A cor vem da ortofoto de fim de inverno: folha persistente, folha caduca (o Souto e a alameda a nascente, ainda sem
folhas) e as copas de outono da Praça Deu-la-Deu (fotografia de drone de setembro). Na margem galega, onde a nuvem não
chega, as árvores estão onde a ortofoto mostra mata e a altura é estimada."""
import math

import bpy
import numpy as np
import shapely
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

from kit import arvores as ka
from kit.cena import Obra
from kit.materiais import MATS

from . import natural, pracas
from . import solo_natural as sn
from .base import K

CORES = {"persistentes": (0.40, 0.45, 0.25), "caducas": (0.52, 0.48, 0.38), "mata": (0.44, 0.44, 0.28), "laranja": (0.55, 0.33, 0.14),
         "oliva": (0.45, 0.42, 0.15)}
# à frente das portas não se planta: nas fotografias 20, 21, 30 e 31 vê-se o pano inteiro
LIMPO = shapely.union_all([shapely.Point(-358, 74).buffer(24), shapely.Polygon([(-300, 200), (-228, 192), (-228, 212), (-300, 226)])])


# árvores de folha caduca sem folhas na ortofoto: a alameda e o Souto a nascente, o estacionamento a sul e o fosso
CADUCAS = shapely.union_all([shapely.box(215, 55, 430, 92), shapely.box(215, 150, 430, 232), shapely.Polygon([(60, -60), (90, -45), (240, 60), (225, 72), (150, 45), (70, -20)]),
                             shapely.Polygon([(-58, -140), (60, -165), (130, -265), (195, -230), (195, -262), (110, -285), (-60, -170)])])


def _arredonda(ac, c, rz):
    """Tufo de 80 faces sem bico: achata os polos e alarga os ombros (ao longe lia-se como um losango)."""
    V = ac.V[-1]
    t = (V[:, 2] - c[2]) / rz
    V[:, 2] = c[2] + rz * t * (1 - 0.20 * np.minimum(t * t, 1.4))
    V[:, :2] = c[:2] + (V[:, :2] - c[:2]) * (1 + 0.35 * np.clip(t * t, 0, 0.8))[:, None]


def _copa(ac, x, y, z, h, r, rng, sem):
    """Árvore leve: três a cinco tufos do kit de 80 triângulos, sem ramos."""
    b = z + max(0.16 * h, 0.4)
    alt = z + h - b
    ka._tufo(ac, np.array([x, y, b + alt * 0.56]), (r * 0.72, r * 0.72, alt * 0.44), 1, rng, sem, 1.0, 0, tom=rng.uniform(0.92, 1.08))
    _arredonda(ac, np.array([x, y, b + alt * 0.56]), alt * 0.44)
    ka._ramo(ac, (x, y, z - 0.25), (x, y, b + alt * 0.45), 0.10 + 0.017 * h, 0.05 + 0.010 * h, np.array([0.50, 0.42, 0.40]), 4)
    n = 2 if r < 2.2 else 3 if r < 3.6 else 4
    a0 = rng.uniform(0, 6.28)
    for k in range(n):
        a = a0 + 6.283 * k / n + rng.normal(0, 0.3)
        d, rr = r * rng.uniform(0.42, 0.58), r * rng.uniform(0.50, 0.66)
        d = min(d, 0.72 * rr)                                             # cada tufo agarra o tronco: nenhuma copa fica solta ao lado
        o, rz = np.array([x + d * math.cos(a), y + d * math.sin(a), b + alt * rng.uniform(0.32, 0.60)]), min(rr * 1.05, alt * 0.38)
        ka._tufo(ac, o, (rr, rr, rz), 1, rng, sem + k + 1, 1.0, 0,
                 tom=rng.uniform(0.86, 1.12))
        _arredonda(ac, o, rz)


def _malha(ac, nome, mat, uv=True):
    V, F, C, UV = np.vstack(ac.V), np.vstack(ac.F), np.vstack(ac.C), np.vstack(ac.UV)
    me = bpy.data.meshes.new(nome)
    me.from_pydata(V.tolist(), [], F.tolist())
    me.materials.append(mat)
    if uv:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", UV[F.ravel()].astype(np.float32).ravel())
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.column_stack([np.clip(C, 0, 1), np.ones(len(C))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca
    me.shade_smooth()
    ob = bpy.data.objects.new(nome, me)
    bpy.context.scene.collection.objects.link(ob)
    ob["elemento"], ob.parent = "vegetacao", K.GRUPOS["Vegetacao"]
    return len(F)


def _galiza(orto):
    """Mata da margem galega: pontos afastados 6 a 8 m onde a ortofoto é escura e verde."""
    rng = np.random.default_rng(36)
    zona = K.CONTORNO.buffer(-6).difference(natural.RIO_N.buffer(2.5)).intersection(shapely.box(-512, 338, 430, 467))
    esc = ndi.gaussian_filter(orto.mean(-1), 8)
    out = []
    for x, y in np.column_stack([rng.uniform(-200, 420, 9000), rng.uniform(338, 466, 9000)]):
        c, r = int((x - sn.X0) * 4), int((sn.Y1 - y) * 4)
        if not (0 <= r < esc.shape[0] and 0 <= c < esc.shape[1]) or esc[r, c] > 92 or not zona.contains(shapely.Point(x, y)):
            continue
        if out and min((x - a[0]) ** 2 + (y - a[1]) ** 2 for a in out) < 6.4 ** 2:
            continue
        out.append((x, y, rng.uniform(6.5, 11.0), rng.uniform(3.4, 4.8)))
    return out


def _silvado(orto, ja):
    """Silvas e arbustos entre o caminho do rio e a água (fotografia 10): a lista do LiDAR não traz vultos baixos; as manchas
    são as escuras da ortofoto e a altura, 1,6 a 3 m, é estimada."""
    rng = np.random.default_rng(10)
    esc = ndi.gaussian_filter(orto.mean(-1), 5)
    zona = natural.SILVADO.difference(natural.CAMINHO_RIO.buffer(4.0))
    x0, y0, x1, y1 = zona.bounds
    ja, out = [(a["x"], a["y"], a["raio"]) for a in ja], []
    for x, y in np.column_stack([rng.uniform(x0, x1, 6000), rng.uniform(y0, y1, 6000)]):
        c, l_ = int((x - sn.X0) * 4), int((sn.Y1 - y) * 4)
        if esc[l_, c] > 105 or not zona.contains(shapely.Point(x, y)) or K.cota_t(x, y) < 3.9:
            continue
        if any((x - a) ** 2 + (y - b) ** 2 < (2.6 + 0.6 * r) ** 2 for a, b, r in ja):
            continue
        r = rng.uniform(1.7, 2.6)
        ja.append((x, y, r))
        out.append(dict(x=x, y=y, z=float(K.cota_t(x, y)) - 0.35, h=rng.uniform(1.9, 3.2), raio=r))
    return out


def construir(tapado, rodado):
    """tapado: polígono onde não se planta (casas, monumentos, praças); rodado: asfalto, onde os vultos baixos são carros."""
    orto = np.asarray(Image.open(sn.ORTO).convert("RGB"), np.float32)
    dentro = K.CONTORNO.buffer(-2.5)
    esc = shapely.union_all([shapely.LineString(d["xy"]) for d in K.ESC_DADOS])
    ruas = shapely.union_all([natural.EN202, LIMPO])
    for g in (dentro, esc, tapado, ruas, rodado):
        shapely.prepare(g)
    miolo = pracas.MIOLO.union(pracas.POENTE).union(shapely.Point(pracas.ROTUNDA).buffer(9.0))
    lista = []
    for x, y, topo, _, r in K.LID["arvores"].astype(float):
        pt = shapely.Point(x, y)
        d = esc.distance(pt)
        if not dentro.contains(pt.buffer(min(r, 3.0))) or tapado.contains(pt) or ruas.contains(pt) or miolo.contains(pt) or d < 2.5:
            continue
        z = float(K.cota_t(x, y))
        h = topo - K.ZREF - z
        silva = natural.SILVADO.contains(pt)
        if h < (1.0 if silva else 2.5) or r < (0.8 if silva else 1.0 if d < 60 else 1.35):
            continue
        if h < 5 and r < 1.8 and rodado.contains(pt):      # carros, sinais e candeeiros
            continue
        lista.append([x, y, z, h, float(np.clip(r, 1.2, 5.5)), d])
    # as copas que a nuvem parte em duas ficam numa só: sai a mais baixa quando os centros quase se tocam
    lista.sort(key=lambda a: -a[3])
    P = np.array([a[:2] for a in lista])
    arv, fica = cKDTree(P), np.ones(len(P), bool)
    for i, a in enumerate(lista):
        if fica[i]:
            for j in arv.query_ball_point(P[i], 1.05 * a[4]):
                if j > i:
                    fica[j] = False
    lista = [a for a, k in zip(lista, fica) if k]
    grupos, leves = {k: [] for k in CORES}, {k: [] for k in CORES}
    for x, y, z, h, r, d in lista:
        c, l_ = int((x - sn.X0) * 4), int((sn.Y1 - y) * 4)
        q = orto[max(l_ - 5, 0):l_ + 6, max(c - 5, 0):c + 6].reshape(-1, 3)
        nome = "caducas" if (q[:, 1] - q[:, 0]).mean() < 6 or CADUCAS.contains(shapely.Point(x, y)) else "persistentes"
        if y > 195 and x < 20:
            nome = "mata"
            r = min(r * 1.25, 5.5)
        r = min(max(r * 1.1, h * 0.30), h * 0.60, 6.0)
        r = min(r, 0.8 * (464.0 - math.hypot(x + 45, y)))                # nenhuma copa sai da base
        if r < 0.9:
            continue
        perto = d < 22 or natural.INTRAMUROS.contains(shapely.Point(x, y))
        (grupos if perto and r > 1.5 else leves)[nome].append(dict(x=x, y=y, z=z, h=h, raio=r, tipo="folhosa"))
    for i, (x, y) in enumerate(pracas.ARVORES):
        z = float(K.cota_t(x, y))
        grupos["laranja" if i % 3 == 1 or i > 11 else "oliva"].append(dict(x=x, y=y, z=z, h=7.4 + 0.5 * math.sin(i * 2.1), raio=3.3, tipo="folhosa"))
    silvas = _silvado(orto, [a for g in (grupos, leves) for v in g.values() for a in v])
    leves["mata"] += silvas
    galiza = _galiza(orto)
    for x, y, h, r in galiza:
        leves["mata"].append(dict(x=x, y=y, z=float(K.cota_t(x, y)), h=h, raio=r))
    obra = Obra(excluir=("Terreno", "Base", "Vegetacao", "Chao_", "arvores"))
    med = {"arvores": 0, "triangulos": 0, "retiradas": 0, "galiza_pela_ortofoto": len(galiza), "silvas_do_rio": len(silvas)}
    rng = np.random.default_rng(1656)
    for i, nome in enumerate(CORES):
        MATS.pop("arvore_copa_folhosa", None), MATS.pop("arvore_copa_conifera", None)
        mat = ka.material_folhagem("folhosa", nome=f"arvore_copa_{nome}", cor=CORES[nome], n=512)
        if grupos[nome]:
            res = ka.plantar(grupos[nome], obra=obra, pai=K.GRUPOS["Vegetacao"], nome=f"arvores_{nome}", semente=31 + i, cores={"folhosa": CORES[nome]},
                             tronco_frac={"laranja": 0.30, "oliva": 0.30}.get(nome, 0.24))
            copa = res["objetos"].get("copa")
            if copa:
                copa.data.materials.clear()
                copa.data.materials.append(mat)
                copa.data.polygons.foreach_set("material_index", np.zeros(len(copa.data.polygons), np.int32))
            for k, v in (("arvores", "plantadas"), ("triangulos", "triangulos"), ("retiradas", "retiradas")):
                med[k] += res[v]
        ac = ka._Acum()
        for j, a in enumerate(leves[nome]):
            aj = obra.ajustar(a["x"], a["y"], a["z"], a["h"], a["raio"], a["h"] * 0.84, 2.6)
            if aj is None:
                med["retiradas"] += 1
                continue
            _copa(ac, a["x"], a["y"], a["z"], a["h"], aj[0], rng, 1000 * i + 7 * j)
            med["arvores"] += 1
        if ac.V:
            med["triangulos"] += _malha(ac, f"arvores_{nome}_longe", mat)
        med[nome] = len(grupos[nome]) + len(leves[nome])
    print("  árvores:", med)
    K.MEDIDAS["vegetacao"] = med
