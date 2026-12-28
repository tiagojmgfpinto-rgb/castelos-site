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
CORES = {"mansos": (0.17, 0.27, 0.055), "cruz": (0.37, 0.28, 0.19), "persistentes": (0.27, 0.32, 0.18), "caducas": (0.42, 0.36, 0.25), "ciprestes": (0.21, 0.27, 0.16), "cedro": (0.24, 0.30, 0.20)}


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


def _textura_agulhas(n=512):
    """Raminho de pinheiro manso (RGBA): feixes de agulhas a abrir em leque de vários nós, com o fundo recortado."""
    rng = np.random.default_rng(77)
    im = Image.new("RGBA", (n * 2, n * 2), (0, 0, 0, 0))
    from PIL import ImageDraw
    d = ImageDraw.Draw(im)
    base = np.array(CORES["mansos"])
    nos = []
    for _ in range(9):
        a_, r_ = rng.uniform(0, 2 * math.pi), n * 0.66 * math.sqrt(rng.random())
        nos.append((n + r_ * math.cos(a_), n + r_ * math.sin(a_)))
        d.line([(n, n), nos[-1]], fill=(74, 58, 42, 255), width=7)
    for k in range(3):                              # agulhas de trás escuras, da frente claras
        for x, y in nos:
            for _ in range(34):
                a_, c_ = rng.uniform(0, 2 * math.pi), n * rng.uniform(0.22, 0.42)
                cor = np.clip(base * (0.40 + 0.55 * k) * rng.uniform(0.65, 1.4), 0, 1)
                s = np.where(cor <= 0.0031308, cor * 12.92, 1.055 * cor ** (1 / 2.4) - 0.055)
                d.line([(x, y), (x + c_ * math.cos(a_), y + c_ * math.sin(a_))], fill=(*(int(v * 255) for v in s), 255), width=5)
    im = im.resize((n, n), Image.LANCZOS)
    arr = np.asarray(im, np.float32) / 255
    cheio = arr[..., 3] > 0.5                       # por baixo do recorte fica a cor média, para não haver orlas escuras
    arr = arr.copy()
    arr[~cheio, :3] = arr[cheio, :3].mean(0)
    return arr


def _raminhos(ob, lista):
    """Pinheiros mansos: a copa do kit fica de miolo escuro e encolhido; por cima, milhares de raminhos de agulhas
    recortados, virados para fora e em camadas. Os tufos de antes pareciam bolas ao perto."""
    import bpy
    me = ob.data
    co, nr = np.empty(len(me.vertices) * 3), np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co), me.vertex_normals.foreach_get("vector", nr)
    co, nr = co.reshape(-1, 3), nr.reshape(-1, 3)
    me.calc_loop_triangles()
    tri = np.array([t_.vertices[:] for t_ in me.loop_triangles])
    rng = np.random.default_rng(615)
    A, B, C = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
    area = np.linalg.norm(np.cross(B - A, C - A), axis=1) / 2
    n = int(area.sum() * 17)
    k = rng.choice(len(tri), n, p=area / area.sum())
    r1, r2 = np.sqrt(rng.random(n)), rng.random(n)
    P = A[k] * (1 - r1)[:, None] + B[k] * (r1 * (1 - r2))[:, None] + C[k] * (r1 * r2)[:, None]
    N = nr[tri[k]].mean(1)
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-6)[:, None]
    N[:, 2] += 0.25
    fundo = rng.uniform(0, 1, n)                    # 0 à flor da copa, 1 metido para dentro
    P = P + N * (0.12 - 0.45 * fundo)[:, None]
    F = N + rng.normal(0, 0.36, (n, 3))             # cada raminho com a sua inclinação, sempre virado para fora
    F /= np.linalg.norm(F, axis=1)[:, None]
    F = np.where((np.sum(F * N, 1) < 0.15)[:, None], N / np.linalg.norm(N, axis=1)[:, None], F)
    U = np.cross(F, rng.normal(0, 1, (n, 3)))
    U /= np.linalg.norm(U, axis=1)[:, None]
    V = np.cross(F, U)
    m_ = rng.uniform(0.19, 0.34, n)[:, None]
    Q = np.stack([P - U * m_ - V * m_, P + U * m_ - V * m_, P + U * m_ + V * m_, P - U * m_ + V * m_], 1).reshape(-1, 3)
    zb, zt = co[:, 2].min(), co[:, 2].max()
    tom = (0.40 + 0.32 * np.clip((P[:, 2] - zb) / (zt - zb), 0, 1)) * (1 - 0.45 * fundo) * rng.uniform(0.85, 1.15, n)
    m2 = bpy.data.meshes.new("arvores_mansos_raminhos")
    m2.from_pydata(Q.tolist(), [], np.arange(4 * n).reshape(-1, 4).tolist())
    uv = m2.uv_layers.new(name=me.uv_layers[0].name)
    uv.data.foreach_set("uv", np.tile(np.array([0, 0, 1, 0, 1, 1, 0, 1], np.float32), n))
    at = m2.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    cor = np.repeat(np.column_stack([tom, tom, tom, np.ones(n)]), 4, 0)
    at.data.foreach_set("color", np.clip(cor, 0, 1).astype(np.float32).ravel())
    m2.normals_split_custom_set_from_vertices(np.repeat(N / np.linalg.norm(N, axis=1)[:, None], 4, 0).tolist())
    textura, ka.textura_folhagem = ka.textura_folhagem, lambda tipo, n=512, cor=None: _textura_agulhas(n)
    try:
        mt = ka.material_folhagem("conifera", nome="arvore_raminho_mansos")
    finally:
        ka.textura_folhagem = textura
    mt.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.1      # sem brilho branco nas agulhas
    m2.materials.append(mt)
    o2 = bpy.data.objects.new("arvores_mansos_raminhos", m2)
    for c in ob.users_collection:
        c.objects.link(o2)
    o2.parent = ob.parent
    for q in ob.keys():
        o2[q] = ob[q]
    # miolo
    cores = np.empty(len(me.vertices) * 4, np.float32)
    ca = me.color_attributes["Col"]
    ca.data.foreach_get("color", cores)
    cores.reshape(-1, 4)[:, :3] *= 0.45
    ca.data.foreach_set("color", cores)
    me.vertices.foreach_set("co", (co - nr * 0.32).astype(np.float32).ravel())
    print(f"  mansos: {n} raminhos de agulhas")


def _tufinhos(ob, nome, lista):
    """Cedro: centenas de tufos pequenos à flor da copa, para o contorno sair recortado (G-015, F28)."""
    if nome == "mansos":
        return _raminhos(ob, lista)
    if nome != "cedro":
        return
    import bpy
    me = ob.data
    co, nr = np.empty(len(me.vertices) * 3), np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co), me.vertex_normals.foreach_get("vector", nr)
    co, nr = co.reshape(-1, 3), nr.reshape(-1, 3)
    rng = np.random.default_rng(615)
    ac = ka._Acum()
    esp = 0.42
    # a copa do kit fica de miolo, mais escura; no cedro sobe um quarto da altura e encolhe, com os ramos em bandejas
    cores = np.empty(len(me.vertices) * 4, np.float32)
    ca = me.color_attributes["Col"]
    ca.data.foreach_get("color", cores)
    cores.reshape(-1, 4)[:, :3] *= 0.55
    ca.data.foreach_set("color", cores)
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
            rs = (r * 2.1, r * 2.1, r * 0.55)
            v0, f0 = ka._ico(1)      # tufo de agulhas: pontas desiguais, não uma bola
            pico = rng.uniform(0.65, 1.25, len(v0))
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
