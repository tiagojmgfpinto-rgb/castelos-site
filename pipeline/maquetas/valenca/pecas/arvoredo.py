"""Árvores (L04, G23): posição, altura e copa da nuvem (dados/arvores.json, 2821), com a espécie provável por zona.

As copas são as do kit (kit/arvores.py). Fazem-se poucas árvores-tipo por espécie e cada árvore é uma cópia rodada e à
escala de uma delas; ficam fundidas numa malha por espécie, para o visor ter uma dúzia de objetos e não milhares."""
import json
from pathlib import Path

import bpy
import numpy as np
import shapely
from scipy.spatial import cKDTree

from kit import arvores as ka
from kit.materiais import MATS

from . import base as b
from .base import K

DADOS = Path(__file__).resolve().parents[1] / "dados"
TIPOS = {   # nome: (tipo do kit, cor, altura e raio do tipo, quantos tipos)
    "folhosa": ("folhosa", (0.33, 0.42, 0.20), 9.0, 3.4, 4), "platano": ("folhosa", (0.38, 0.47, 0.22), 13.0, 4.6, 3),
    "pinheiro": ("folhosa", (0.23, 0.31, 0.18), 12.0, 4.4, 4), "oliveira": ("folhosa", (0.50, 0.53, 0.40), 4.0, 2.2, 2), "mata": ("folhosa", (0.30, 0.38, 0.19), 9.0, 3.4, 3)}


def _tirar(ob):
    me = ob.data
    nv, nf = len(me.vertices), len(me.polygons)
    V, F, C, UV = np.empty(nv * 3), np.empty(nf * 3, int), np.empty(nv * 4, np.float32), None
    me.vertices.foreach_get("co", V), me.loops.foreach_get("vertex_index", F)
    me.color_attributes["Col"].data.foreach_get("color", C)
    if me.uv_layers:
        UV = np.empty(nf * 6, np.float32)
        me.uv_layers[0].data.foreach_get("uv", UV)
        UV = UV.reshape(-1, 2)
    bpy.data.objects.remove(ob, do_unlink=True)
    return V.reshape(-1, 3), F.reshape(-1, 3), C.reshape(-1, 4), UV


def _aligeirar(ob, razao):
    m = ob.modifiers.new("dec", "DECIMATE")
    m.ratio = razao
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    ob.modifiers.clear()
    ob.data = me


def _tronco(t, copa):
    """Um tronco simples de cinco faces, do chão até dentro da copa: o do kit tem ramos soltos e, aligeirado, perdia o pé."""
    v, _, c, _ = t
    alto = float(copa[:, 2].min() * 0.4 + copa[:, 2].max() * 0.6)
    pe = v[v[:, 2] < 0.6]
    r = float(np.clip(np.hypot(pe[:, 0], pe[:, 1]).max() if len(pe) else 0.25, 0.16, 0.38))
    a = np.arange(5) * 2 * np.pi / 5
    an = lambda q, z: np.column_stack([q * np.cos(a), q * np.sin(a), np.full(5, z)])  # noqa: E731
    V = np.vstack([an(r, 0.0), an(r * 0.55, alto)])
    F = np.array([f for i in range(5) for f in ((i, (i + 1) % 5, 5 + (i + 1) % 5), (i, 5 + (i + 1) % 5, 5 + i))])
    return V, F, np.tile(np.median(c, axis=0), (10, 1)), None


# onde começa a copa (fração da altura): nas folhosas quase no chão, nos pinheiros a um terço (V01, V06)
BASE_COPA = {"folhosa": 0.10, "mata": 0.06, "platano": 0.13, "pinheiro": 0.24, "oliveira": 0.30}


def _baixar(t, nome, H):
    """Estica a copa para baixo até BASE_COPA e enche-a: as copas das fotografias tapam o tronco."""
    v, f, c, u = t
    v = v.copy()
    z0, z1 = np.quantile(v[:, 2], 0.01), v[:, 2].max()
    alvo = BASE_COPA[nome] * H
    q = np.clip((v[:, 2] - z0) / (z1 - z0), 0, 1)
    v[:, 2] = alvo + q * (z1 - alvo)
    v[:, :2] *= (1 + 0.22 * np.sin(np.pi * np.clip(q, 0, 1)) * (q < 0.5) + 0.10)[:, None]
    # UV nova: em volta do tronco. A do kit, depois de aligeirada, esticava a folhagem em riscas
    t = v[f]
    R = float(np.hypot(v[:, 0], v[:, 1]).max()) * 0.72
    k = max(2, round(2 * np.pi * R / 2.2))
    a = np.arctan2(t[..., 1], t[..., 0]) / (2 * np.pi)
    a += (a.max(1, keepdims=True) - a > 0.5)                          # a face que cruza a costura fica contínua
    # no cimo a altura muda pouco: conta também a distância ao tronco, para não haver riscas
    u = np.stack([a * k, (t[..., 2] - 0.6 * np.hypot(t[..., 0], t[..., 1])) / 2.2], -1).reshape(-1, 2)
    if nome == "folhosa":                                             # as da vila veem-se de perto: a caixa de cada face, sem riscas
        n = np.abs(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
        e = np.array([[1, 2], [0, 2], [0, 1]])[n.argmax(1)]
        u = np.take_along_axis(t, np.repeat(e[:, None], 3, 1), 2).reshape(-1, 2) / 2.2
    return v, f, c, u


OLIVAL = (19.5, 250.5, 9.0)          # adro sul de Santa Maria dos Anjos (igreja_romanica_capela.png)


def _malha(nome, L, mats):
    n = np.cumsum([0] + [len(v) for v, *_ in L])
    V = np.vstack([v for v, *_ in L])
    F = np.vstack([f + k for (_, f, *_), k in zip(L, n)])
    C = np.vstack([c for _, _, c, _ in L])
    me = bpy.data.meshes.new(nome)
    me.vertices.add(len(V)), me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(F.size), me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(len(F)), me.polygons.foreach_set("loop_start", (np.arange(len(F)) * 3).astype(np.int32))
    me.update(calc_edges=True)
    if L[0][3] is not None:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.vstack([u for *_, u in L]).astype(np.float32).ravel())
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", C.astype(np.float32).ravel())
    me.color_attributes.active_color = ca
    me.materials.append(mats)
    me.shade_smooth()
    ob = bpy.data.objects.new(nome, me)
    bpy.context.scene.collection.objects.link(ob)
    ob["elemento"], ob.parent = "vegetacao", K.GRUPOS["Vegetacao"]
    return len(F)


def construir(cota_malha, tapado):
    from .escarpas import FAIXAS
    from .guaritas import POSICOES
    from .terreno import CONTORNO
    esc = cKDTree(np.vstack([d["xy"] + d["nr"] * np.asarray(d["a"])[:, None] for d in FAIXAS]))
    gta = np.array([p[:2] for p in POSICOES.values()])
    obra = shapely.STRtree([g.boundary for g in shapely.get_parts(tapado)])
    pol = list(shapely.get_parts(tapado))
    shapely.prepare(tapado)
    rng = np.random.default_rng(1661)
    grupos, fora = {k: [] for k in TIPOS}, {"obra": 0, "muro": 0, "baixa": 0, "bordo": 0}
    dados = json.loads((DADOS / "arvores.json").read_text())
    # G23: quatro copas da nuvem que tapavam a porta de Santo Estêvão, a canhoneira C102 e a boca norte da Porta do Meio,
    # recuadas e estreitadas (copa a mais de 2 m do vão e do corte)
    MEXIDAS = {(66.5, 160.5): (65.5, 165.4, 3.0), (70.0, 161.0): (70.8, 166.0, 2.8), (35.5, -36.0): (37.8, -39.8, 1.8), (72.0, -55.5): (69.5, -54.0, 2.4),
              # o mesmo nas canhoneiras C168, C171 e C114
              (84.5, -193.0): (81.5, -182.5, 2.0), (75.0, -185.5): (75.0, -185.5, 4.2), (88.5, -184.5): (88.5, -184.5, 3.7),
              (-39.0, -147.0): (-36.5, -148.5, 2.7), (-35.5, -145.5): (-35.5, -145.5, 2.9),
              (136.0, -90.5): (133.8, -91.0, 2.2), (136.0, -87.0): (134.0, -88.0, 2.0),
              # frente da capela do Senhor do Encontro livre, com as duas copas à esquerda de quem a olha (encontro-2 e encontro-3)
              (14.0, -272.5): (17.0, -267.5, 3.6), (3.0, -265.0): (4.3, -262.7, 2.5),
              # e a da estátua: as duas copas da praça, mais estreitas, ladeiam-na sem a tapar (estatua-teotonio.png)
              (40.5, -222.5): (40.5, -222.5, 2.5), (44.0, -215.0): (44.0, -215.0, 3.1)}
    for a in dados:
        if (a[0], a[1]) in MEXIDAS:
            a[0], a[1], a[4] = MEXIDAS.pop((a[0], a[1]))
    assert not MEXIDAS, MEXIDAS
    viz = {e: (cKDTree([a[:2] for a in dados if a[5] == e]), k) for e, k in (("pinheiro", 0.72), ("platano", 0.68))}
    for x, y, chao, h, r, esp in dados:
        pt = shapely.Point(x, y)
        db = CONTORNO.exterior.distance(pt) if CONTORNO.contains(pt) else -1
        if db < 1.5:
            fora["bordo"] += 1
            continue
        if tapado.intersects(pt):
            fora["obra"] += 1
            continue
        z = cota_malha(x, y)
        if h < 2.5 or abs(z - chao) > 1.5:
            fora["baixa"] += 1
            continue
        d = min(float(esc.query([x, y])[0]), float(pt.distance(obra.geometries[obra.nearest(pt)])) + 0.3, float(np.hypot(*(gta - [x, y]).T).min()) - 1.0, db)
        r = float(np.clip(r, 1.0, 6.5))
        if d < 1.3:
            fora["muro"] += 1
            continue
        # copas em fila e pinhal: tocam-se (V01, V06)
        if esp in viz:
            r = max(r, viz[esp][1] * float(np.sort(viz[esp][0].query([x, y], 4)[0])[2]))
        else:
            r *= 1.12
        r = min(r, d * 0.92, (0.62 if esp == "pinheiro" else 0.55) * h, 6.5)
        if h / r > 7:
            h = min(h, 7 * r + 2)
        nome = {"folhosa": "folhosa", "pinheiro": "pinheiro"}.get(esp, "platano" if esp.startswith("pl") else "mata")
        if np.hypot(x - OLIVAL[0], y - OLIVAL[1]) < OLIVAL[2]:
            nome = "oliveira"
        grupos[nome].append((x, y, z, h, r))
    med = {"retiradas": fora}
    tri = 0
    TR = []
    for i, (nome, lista) in enumerate(grupos.items()):
        if not lista:
            continue
        tipo, cor, H, R, nt = TIPOS[nome]
        for t in ("folhosa", "conifera"):
            MATS.pop(f"arvore_copa_{t}", None)
        T = []
        for k in range(nt):
            res = ka.plantar([dict(x=0, y=0, z=0, h=H, raio=R, tipo=tipo)], nome=f"tipo_{nome}_{k}", semente=31 + 7 * i + k, cores={tipo: cor}, tronco_frac=0.28)
            o = res["objetos"]
            nc = len(o["copa"].data.polygons)
            alvo = {"mata": 112, "folhosa": 260, "platano": 300, "pinheiro": 240, "oliveira": 300}[nome]
            if nc > alvo:
                _aligeirar(o["copa"], alvo / nc)
            copa = _tirar(o["copa"])
            copa = _baixar(copa, nome, H)
            T.append((_tronco(_tirar(o["tronco"]), copa[0]), copa))
        mat = ka.material_folhagem(tipo, nome=f"arvore_copa_{nome}", cor=cor)
        CP = []
        for x, y, z, h, r in lista:
            (v0, f0, c0, _), (v1, f1, c1, u1) = T[rng.integers(nt)]
            a = rng.uniform(0, 2 * np.pi)
            Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            ext = max(float(np.hypot(v1[:, 0], v1[:, 1]).max()), 0.1)
            S = np.array([r / ext, r / ext, h / H])
            if h / H > 1.6 * r / R:                 # árvore alta de copa estreita: a copa não estica, sobe
                S[2] = h / H
            p = lambda v: (v * S) @ Rz.T + [x, y, z]  # noqa: E731,B023
            tom = np.array([*(np.ones(3) * rng.uniform(0.86, 1.12)), 1])
            CP.append((p(v1), f1, np.clip(c1 * tom, 0, 1), u1))
            t_ = p(v0)
            t_[:, 2] -= 0.15
            TR.append((t_, f0, c0, None))
        tri += _malha(f"arvores_{nome}", CP, mat)
        med[nome] = len(lista)
    tri += _malha("arvores_troncos", TR, ka.material_tronco())
    med["arvores"], med["triangulos"] = sum(len(v) for v in grupos.values()), tri
    K.MEDIDAS["vegetacao"] = med
    print("  árvores:", med)
