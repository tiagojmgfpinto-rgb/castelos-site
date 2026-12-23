"""Árvores (G16, L06): posição, altura e copa da nuvem de pontos de 2024, com as copas do kit (kit/arvores.py).

A espécie sai da ortofoto de 2025 e das fotografias: os dois pinheiros mansos do revelim da Cruz (G-009, G-015), as
árvores novas de folha caduca à volta deles, os ciprestes do adro da Torre do Relógio e do cemitério, os cedros do
jardim ao pé do Quartel; no resto, folha caduca (acastanhada) ou persistente conforme a cor da copa na ortofoto."""
import math

import numpy as np
import shapely
from PIL import Image

from kit import arvores as ka
from kit.cena import Obra
from kit.materiais import MATS

from . import base as b
from . import natural
from .base import K

MANSOS = [(131.0, -237.5, 9.0, 5.3), (143.0, -234.0, 10.0, 6.0)]      # x, y, altura, raio (nuvem e sombra na ortofoto)
CRUZ = shapely.Polygon([(100, -265), (190, -285), (200, -188), (150, -195), (105, -250)])
JARDIM = shapely.box(84, -172, 140, -96)
CEDRO = (112.1, -139.3, 11.4, 3.9)     # o cedro da ponta do Quartel (F27, F28): altura da nuvem, copa estreita e afastada da escadaria
CORES = {"mansos": (0.28, 0.34, 0.16), "cruz": (0.37, 0.28, 0.19), "persistentes": (0.27, 0.32, 0.18), "caducas": (0.42, 0.36, 0.25), "ciprestes": (0.21, 0.27, 0.16), "cedro": (0.24, 0.30, 0.20)}


def _verdes(xy):
    """Verdura da copa na ortofoto (verde contra vermelho), para separar as persistentes das despidas."""
    o = np.asarray(Image.open(natural.ORTO).convert("RGB"), np.float32)
    out = []
    for x, y in xy:
        c, l_ = (int(v) for v in natural.para_orto(x, y))
        p = o[max(l_ - 4, 0):l_ + 5, max(c - 4, 0):c + 5].reshape(-1, 3)
        out.append(float((p[:, 1] - p[:, 0]).mean()) if len(p) else 0.0)
    return np.array(out)


def _uv_caixa(ob, metros):
    """UV por projeção na direção dominante de cada face: a UV esférica do kit estica a folhagem em riscas nos polos das
    copas largas (pinheiros mansos vistos de cima, V03)."""
    me = ob.data
    nl, nf = len(me.loops), len(me.polygons)
    co, vi, nr = np.empty(len(me.vertices) * 3), np.empty(nl, int), np.empty(nf * 3)
    me.vertices.foreach_get("co", co), me.loops.foreach_get("vertex_index", vi), me.polygons.foreach_get("normal", nr)
    p, n = co.reshape(-1, 3)[vi], np.repeat(nr.reshape(-1, 3), 3, 0)
    e = np.abs(n).argmax(1)
    uv = np.where((e == 2)[:, None], p[:, [0, 1]], np.where((e == 0)[:, None], p[:, [1, 2]], p[:, [0, 2]])) / metros
    me.uv_layers[0].data.foreach_set("uv", uv.astype(np.float32).ravel())


def _tufinhos(ob, nome, lista):
    """Pinheiros mansos e cedro: centenas de tufos pequenos à flor da copa, para o contorno sair recortado (G-015, F28)."""
    if nome not in ("mansos", "cedro"):
        return
    import bpy
    me = ob.data
    co, nr = np.empty(len(me.vertices) * 3), np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co), me.vertex_normals.foreach_get("vector", nr)
    co, nr = co.reshape(-1, 3), nr.reshape(-1, 3)
    rng = np.random.default_rng(615)
    if nome == "mansos":      # pontos também a meio das arestas, para os tufos não ficarem só nos vértices
        ar = np.empty(len(me.edges) * 2, int)
        me.edges.foreach_get("vertices", ar)
        ar = ar.reshape(-1, 2)
        co, nr = np.vstack([co, co[ar].mean(1)]), np.vstack([nr, nr[ar].mean(1)])
    ac = ka._Acum()
    esp = 0.40 if nome == "mansos" else 0.42
    # a copa do kit fica de miolo, mais escura; no cedro sobe um quarto da altura e encolhe, com os ramos em bandejas
    cores = np.empty(len(me.vertices) * 4, np.float32)
    ca = me.color_attributes["Col"]
    ca.data.foreach_get("color", cores)
    cores.reshape(-1, 4)[:, :3] *= 0.55
    ca.data.foreach_set("color", cores)
    if nome == "cedro":
        a = lista[0]
        zb, zt = co[:, 2].min(), co[:, 2].max()
        co[:, 2] = zb + 0.24 * (zt - zb) + (co[:, 2] - zb) * 0.76
        co[:, :2] = np.array([a["x"], a["y"]]) + (co[:, :2] - np.array([a["x"], a["y"]])) * 0.80
        me.vertices.foreach_set("co", co.astype(np.float32).ravel())
    for a in lista:
        d = np.hypot(co[:, 0] - a["x"], co[:, 1] - a["y"]) < a["raio"] * 1.6
        q, w = co[d], nr[d]
        livre = np.ones(len(q), bool)
        base = q[:, 2].min()
        topo = q[:, 2].max()
        # amostra das faces: pontos médios ao acaso entre vértices vizinhos
        idx = rng.permutation(len(q))
        feitos = []
        for i in idx:
            c = q[i]
            if w[i][2] < -0.35 or any(np.sum((c - f) ** 2) < (esp * 1.25) ** 2 for f in feitos):
                continue
            feitos.append(c)
            r = esp * rng.uniform(0.75, 1.25)
            t = 0.95 + 0.35 * (c[2] - base) / max(topo - base, 0.1) + rng.normal(0, 0.07)
            rs = (r, r, r * 1.3) if nome == "mansos" else (r * 2.1, r * 2.1, r * 0.55)
            v0, f0 = ka._ico(1)      # tufo de agulhas: pontas desiguais, não uma bola
            pico = rng.uniform(0.55, 1.40, len(v0)) if nome == "mansos" else rng.uniform(0.65, 1.25, len(v0))
            v = c - np.array([0, 0, 0.1]) + w[i] * 0.12 + v0 * np.array(rs) * pico[:, None]
            cor = np.ones((len(v), 3)) * (t * (0.42 + 0.30 * (v0[:, 2] + 1) / 2 + 0.38 * np.clip(pico - 0.55, 0, 1)))[:, None]
            ac.junta(v, f0.copy(), cor, None, 0)
    if not ac.V:
        return
    V, F, C = np.vstack(ac.V), np.vstack(ac.F), np.vstack(ac.C)
    m2 = bpy.data.meshes.new("tufinhos")
    m2.from_pydata(V.tolist(), [], F.tolist())
    m2.uv_layers.new(name=me.uv_layers[0].name)
    at = m2.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    at.data.foreach_set("color", np.column_stack([np.clip(C, 0, 1), np.ones(len(C))]).astype(np.float32).ravel())
    m2.shade_smooth()
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(me), bm.from_mesh(m2)
    bm.to_mesh(me)
    bm.free()
    bpy.data.meshes.remove(m2)
    print(f"  {nome}: {len(F)} triângulos em tufos pequenos")


def construir(cota_malha, tapado):
    """tapado: polígono onde não se planta (casas e monumentos)."""
    a = K.LID["arvores"]
    dentro = K.CONTORNO.buffer(-0.4)
    esc = shapely.union_all([shapely.LineString(d["xy"]) for d in K.ESC_DADOS])
    shapely.prepare(esc), shapely.prepare(tapado), shapely.prepare(dentro)
    grupos = {k: [] for k in CORES}
    verdes = _verdes(a[:, :2])
    ocup = [shapely.Point(p[:2]).buffer(p[3] - 0.5) for p in MANSOS]
    for x, y, h, r in MANSOS:
        z = float(K.cota_t(x, y))
        grupos["mansos"].append(dict(x=x, y=y, z=cota_malha(x, y, z), h=h, raio=r, tipo="folhosa"))
    x, y, h, r = CEDRO
    ocup.append(shapely.Point(x, y).buffer(4.5))
    grupos["cedro"].append(dict(x=x, y=y, z=cota_malha(x, y, float(K.cota_t(x, y))), h=h, raio=r, tipo="conifera"))
    for (x, y, topo, _, r), vd in zip(a.astype(float), verdes):
        pt = shapely.Point(x, y)
        r = float(np.clip(r, 1.0, 6.0))
        if not dentro.contains(pt.buffer(min(r, 3.0) * 1.15)) or tapado.contains(pt) or esc.distance(pt) < 1.6 or any(o.contains(pt) for o in ocup):
            continue
        zt = float(K.cota_t(x, y))
        h = topo - zt
        z = cota_malha(x, y, zt)
        if h < 2.5 or abs(z - zt) > 1.0:   # no bordo de um talude o tronco ficava no ar ou enterrado
            continue
        if max(abs(cota_malha(x + i_, y + j_, zt) - z) for i_, j_ in ((0.9, 0), (-0.9, 0), (0, 0.9), (0, -0.9))) > 1.1:   # ribanceira a pique
            continue
        r = min(r, dentro.exterior.distance(pt) / 1.15)
        torre = math.hypot(x + 56.2, y - 37.6) < 70
        d = dict(x=x, y=y, z=z, h=h, raio=r)
        if h > 6 and (h / r > 5.0 or (torre and h / r > 2.2)):
            grupos["ciprestes"].append({**d, "raio": float(np.clip(r * 0.6, 0.9, 1.5)), "tipo": "conifera"})
        elif JARDIM.contains(pt) and h > 7:
            grupos["ciprestes"].append({**d, "raio": float(np.clip(r, 1.6, 3.2)), "tipo": "conifera"})
        else:
            nome = "cruz" if CRUZ.contains(pt) else "caducas" if vd < 5.0 else "persistentes"
            grupos[nome].append({**d, "raio": min(r, h * 0.62) * (0.85 if nome == "cruz" else 1.0), "tipo": "folhosa"})
    obra = Obra(excluir=("Terreno", "Base", "Vegetacao", "Chao_", "arvores"))
    med = {"arvores": 0, "triangulos": 0, "retiradas": 0}
    for i, (nome, lista) in enumerate(grupos.items()):
        if not lista:
            continue
        tipo = "conifera" if nome in ("ciprestes", "cedro") else "folhosa"
        folha = "conifera" if nome == "mansos" else tipo     # os pinheiros mansos têm agulhas miúdas
        for t in ("folhosa", "conifera"):
            MATS.pop(f"arvore_copa_{t}", None)
        res = ka.plantar(lista, obra=obra, pai=K.GRUPOS["Vegetacao"], nome=f"arvores_{nome}", semente=31 + i, cores={tipo: CORES[nome]},
                         tronco_frac={"mansos": 0.42}.get(nome, 0.30))
        copa = res["objetos"].get("copa")
        if copa:
            _tufinhos(copa, nome, res["lista"])
            _uv_caixa(copa, 1.5 if nome in ("mansos", "cedro") else 1.7)
        if copa:   # só o material que se usa, com nome próprio
            me = copa.data
            m = ka.material_folhagem(folha, nome=f"arvore_copa_{nome}", cor=CORES[nome])
            me.materials.clear()
            me.materials.append(m)
            me.polygons.foreach_set("material_index", np.zeros(len(me.polygons), np.int32))
        med["arvores"] += res["plantadas"]
        med["triangulos"] += res["triangulos"]
        med["retiradas"] += res["retiradas"]
        med[nome] = res["plantadas"]
    print("  árvores:", med, {k: len(v) for k, v in grupos.items()})
    K.MEDIDAS["vegetacao"] = med
