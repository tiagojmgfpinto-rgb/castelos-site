"""Árvores do parque de Guimarães 1.0 (G28, L13), por instâncias (modelo: castro-laboreiro/pecas/plantas.py).

Posição, altura e raio vêm da nuvem de pontos; a espécie vem das zonas de medidas-paco.md §8: ciprestes atrás da estátua (145) e
junto à igreja (087, 100), oliveiras na clareira (005, 100), plátanos na praça SO (108, 100) e folhosas no resto. As copas são
folhagem solta sobre uma massa interior escura; cada modelo tem 1 m de altura e 1 m de raio e repete-se com outra volta."""
import json
import math
import struct

import numpy as np
import shapely

from kit.materiais import MATS, material
from kit.texturas import imagem

from . import parque_dados as D


def uv_caixa(V, N, face_de_loop, lv, metros, desvio=None):
    """UV em metros pelo eixo dominante da normal de cada face, para o grão não esticar nas faces a pique."""
    n = N[face_de_loop]
    p = V[lv]
    ax = np.argmax(np.abs(n), 1)
    uv = np.where((ax == 2)[:, None], p[:, :2], np.where((ax == 0)[:, None], p[:, [1, 2]], p[:, [0, 2]]))
    if desvio is not None:
        uv = uv + desvio[face_de_loop]
    return uv / metros


def textura_ramagem(n=512, semente=5):
    """Ramagem miúda para a massa interior dos arbustos: folhas estreitas sobrepostas, as de baixo quase pretas (repete)."""
    r = np.random.default_rng(semente)
    v, u = np.mgrid[0:n, 0:n].astype(np.float32)
    t = np.full((n, n), 0.20, np.float32)
    k = 5200
    for i in range(k):
        x, y, a, L, w = r.uniform(0, n), r.uniform(0, n), r.normal(math.pi / 2, 0.75), r.uniform(9, 24), r.uniform(1.6, 3.6)
        m = int(L) + 3
        ix, iy = np.arange(int(x) - m, int(x) + m) % n, np.arange(int(y) - m, int(y) + m) % n
        g, h = np.meshgrid(np.arange(-m, m), np.arange(-m, m))
        s, d = g * math.cos(a) + h * math.sin(a), -g * math.sin(a) + h * math.cos(a)
        folha = np.abs(d) < w * (1 - np.abs(s) / L)
        bloco = t[np.ix_(iy, ix)]
        tom = (0.22 + 0.72 * (i / k) ** 1.6) * r.uniform(0.75, 1.15)
        t[np.ix_(iy, ix)] = np.where(folha, tom * (0.85 + 0.15 * s / L), bloco)
    return np.clip(t, 0, 1)


def _malha(nome, V, F, C, N, materiais, n_miolo=0, metros=0.9):
    """n_miolo: as primeiras faces são a massa interior, com a textura da ramagem (a repetir de `metros` em `metros`)."""
    import bpy
    V, N = np.asarray(V, float), np.asarray(N, float)
    me = bpy.data.meshes.new(nome)
    me.from_pydata(V.tolist(), [], [tuple(int(i) for i in f) for f in F])
    if n_miolo:
        for q in materiais:
            me.materials.append(q)
        me.polygons.foreach_set("material_index", (np.arange(len(F)) >= n_miolo).astype(np.int32))
        T = np.array(F)
        nf = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        uv = uv_caixa(V, nf, np.repeat(np.arange(len(T)), 3), T.ravel(), metros)
        uv[3 * n_miolo:] = 0
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())
    else:
        me.materials.append(materiais[1])
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.column_stack([np.clip(C, 0, 2) ** 2.2, np.ones(len(C))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca
    me.shade_smooth()
    me.normals_split_custom_set_from_vertices((N / np.linalg.norm(N, axis=1)[:, None]).tolist())
    return me


def nuvem(r, n, cor, ponta, lobos, folha, sobe=0.8, fundo=0.35, oco=0.62, chao=0.0, desvio=0.30):
    """Folhagem sem miolo sólido: raminhos (triângulos estreitos, folha = (largura, comprimento)) semeados na pele de vários
    lobos (centro, raios) e virados para fora e para cima. O contorno é o das pontas, sempre desfeito."""
    lobos = [(np.asarray(c, float), np.asarray(e, float)) for c, e in lobos]
    peso = np.array([e[0] * (e[0] + e[2]) for _, e in lobos])
    qual = r.choice(len(lobos), n, p=peso / peso.sum())
    c, e = np.array([q[0] for q in lobos])[qual], np.array([q[1] for q in lobos])[qual]
    q = r.normal(size=(n, 3))
    q /= np.linalg.norm(q, axis=1)[:, None]
    q[:, 2] = np.where(q[:, 2] < -0.55, -q[:, 2], q[:, 2])
    p = c + q * e * r.uniform(oco, 1.0, (n, 1))
    p[:, 2] = np.maximum(p[:, 2], chao)
    eixo = q + [0, 0, sobe] + r.normal(0, desvio, (n, 3))
    eixo /= np.linalg.norm(eixo, axis=1)[:, None]
    lado = np.cross(eixo, q + r.normal(0, 0.45, (n, 3)))
    lado /= np.maximum(np.linalg.norm(lado, axis=1), 1e-6)[:, None]
    w, l_ = folha[0] * r.uniform(0.6, 1.4, (n, 1)), folha[1] * r.uniform(0.6, 1.4, (n, 1))
    A, B, T = p - eixo * l_ * 0.4 - lado * w / 2, p - eixo * l_ * 0.4 + lado * w / 2, p + eixo * l_ * 0.6
    nf = np.cross(B - A, T - A)
    cima = np.einsum("ij,ij->i", nf, q + [0, 0, 0.45]) > 0
    k = 3 * np.arange(n)
    F = np.where(cima[:, None], np.column_stack([k, k + 1, k + 2]), np.column_stack([k, k + 2, k + 1]))
    alto = max(float((c_ + e_)[2]) for c_, e_ in lobos)
    luz = fundo + (1.10 - fundo) * np.clip(p[:, 2] / alto, 0, 1) ** 0.8 * np.clip(0.80 + 0.35 * q[:, 2], 0.4, 1.1)
    m = r.uniform(0.0, 0.8, (n, 1))
    base = (np.array(cor) * (1 - m) + np.array(ponta) * m) * (luz * r.uniform(0.82, 1.18, n))[:, None]
    fim = np.array(ponta) * (luz * r.uniform(0.95, 1.20, n))[:, None]
    V = np.stack([A, B, T], 1).reshape(-1, 3)
    N = np.repeat(q + [0, 0, 0.55], 3, 0)
    return V.tolist(), F.tolist(), np.stack([0.82 * base, 0.82 * base, fim], 1).reshape(-1, 3).tolist(), N.tolist()


def miolo(r, lobos, cor, ponta, sub=2, escala=0.80, corta=-0.05):
    """Massa escura e irregular por baixo dos raminhos: uma casca só, com a forma do conjunto dos lobos."""
    from kit.arvores import _ico
    v0, f0 = _ico(sub)
    v0 = v0 / np.linalg.norm(v0, axis=1)[:, None]
    c0 = np.mean([c for c, _ in lobos], 0)
    raio = np.zeros(len(v0))
    for c, e in lobos:                         # distância do centro à pele de cada lobo, na direção de cada vértice
        c, e = np.asarray(c, float) - c0, np.asarray(e, float)
        a, b, g = ((v0 / e) ** 2).sum(1), (v0 / e) @ (c / e), ((c / e) ** 2).sum() - 1
        d = b * b - a * g
        raio = np.maximum(raio, np.where(d > 0, (b + np.sqrt(np.maximum(d, 0))) / a, 0))
    raio = np.maximum(raio, 0.35 * raio.max()) * escala * r.uniform(0.72, 1.12, len(v0))
    V = c0 + v0 * raio[:, None]
    f = f0[V[f0].mean(1)[:, 2] > corta]
    us, inv = np.unique(f, return_inverse=True)
    alto = V[:, 2].max()
    C = (0.35 * np.array(cor) + 0.65 * np.array(ponta)) * ((0.55 + 0.95 * np.clip(V[:, 2] / alto, 0, 1)) * r.uniform(0.82, 1.18, len(V)))[:, None]
    return V[us].tolist(), inv.reshape(-1, 3).tolist(), C[us].tolist(), (v0 + [0, 0, 0.45])[us].tolist()


def junta(*g):
    V, F, C, N = [], [], [], []
    for v, f, c, n in g:
        F += [tuple(int(i) + len(V) for i in q) for q in f]
        V, C, N = V + list(v), C + list(c), N + list(n)
    return V, F, C, N


def pelo(r, massa, n, cor, ponta, folha, sobe=0.8, desvio=0.35, sai=0.75):
    """Raminhos espetados na pele da massa interior, a sair para fora e para cima: são eles que fazem o contorno.
    folha = (largura, comprimento); sai: parte do comprimento que fica de fora."""
    V, F = np.array(massa[0]), np.array(massa[1])
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    nf = np.cross(b - a, c - a)
    area = np.linalg.norm(nf, axis=1)
    i = r.choice(len(F), n, p=area / area.sum())
    u, v = r.random((2, n, 1))
    u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
    p, q = a[i] + (b - a)[i] * u + (c - a)[i] * v, (nf / area[:, None])[i]
    eixo = q + [0, 0, sobe] + r.normal(0, desvio, (n, 3))
    eixo /= np.linalg.norm(eixo, axis=1)[:, None]
    lado = np.cross(eixo, q + r.normal(0, 0.5, (n, 3)))
    lado /= np.maximum(np.linalg.norm(lado, axis=1), 1e-6)[:, None]
    w, l_ = folha[0] * r.uniform(0.6, 1.4, (n, 1)), folha[1] * r.uniform(0.5, 1.4, (n, 1))
    A, B, T = p - eixo * l_ * (1 - sai) - lado * w / 2, p - eixo * l_ * (1 - sai) + lado * w / 2, p + eixo * l_ * sai
    cima = np.einsum("ij,ij->i", np.cross(B - A, T - A), q + [0, 0, 0.45]) > 0
    k = 3 * np.arange(n)
    Fp = np.where(cima[:, None], np.column_stack([k, k + 1, k + 2]), np.column_stack([k, k + 2, k + 1]))
    z0, z1 = V[:, 2].min(), V[:, 2].max()
    luz = (0.50 + 0.60 * np.clip((p[:, 2] - z0) / (z1 - z0), 0, 1)) * r.uniform(0.82, 1.18, n)
    m = r.uniform(0.0, 0.8, (n, 1))
    base = (np.array(cor) * (1 - m) + np.array(ponta) * m) * luz[:, None]
    return (np.stack([A, B, T], 1).reshape(-1, 3).tolist(), Fp.tolist(),
            np.stack([0.85 * base, 0.85 * base, np.array(ponta) * 1.05 * luz[:, None]], 1).reshape(-1, 3).tolist(), np.repeat(q + [0, 0, 0.55], 3, 0).tolist())


def instanciar(entrada, saida, prefixo=("Vegetacao_", "arvores_")):
    """Junta os nós repetidos (a mesma malha, com o nome a começar por `prefixo`) num nó por malha com
    EXT_mesh_gpu_instancing. A geometria e o resto do ficheiro ficam iguais."""
    from pathlib import Path
    b = Path(entrada).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    j, bi = json.loads(b[20:20 + n]), bytearray(b[28 + n:])
    grupos, tira = {}, set()
    for i, nd in enumerate(j["nodes"]):
        if "mesh" in nd and nd["name"].startswith(prefixo) and "children" not in nd:
            grupos.setdefault(nd["mesh"], []).append(i)
    novos = {}
    pai = {c: i for i, nd in enumerate(j["nodes"]) for c in nd.get("children", [])}
    for mesh, ids in grupos.items():
        if len(ids) < 2:
            continue
        nds = [j["nodes"][i] for i in ids]
        dados = {"TRANSLATION": ("VEC3", [q.get("translation", [0, 0, 0]) for q in nds]),
                 "ROTATION": ("VEC4", [q.get("rotation", [0, 0, 0, 1]) for q in nds]),
                 "SCALE": ("VEC3", [q.get("scale", [1, 1, 1]) for q in nds])}
        at = {}
        for k, (tipo, a) in dados.items():
            a = np.asarray(a, np.float32)
            bi += b"\0" * (-len(bi) % 4)
            j["bufferViews"].append({"buffer": 0, "byteOffset": len(bi), "byteLength": a.nbytes})
            bi += a.tobytes()
            j["accessors"].append({"bufferView": len(j["bufferViews"]) - 1, "componentType": 5126, "count": len(a), "type": tipo})
            at[k] = len(j["accessors"]) - 1
        novos.setdefault(pai[ids[0]], []).append({"name": prefixo[0] + j["meshes"][mesh]["name"], "mesh": mesh, "extras": {"elemento": "vegetacao"},
                                                 "extensions": {"EXT_mesh_gpu_instancing": {"attributes": at}}})
        tira |= set(ids)
    fica = [i for i in range(len(j["nodes"])) if i not in tira]
    mapa = {v: k for k, v in enumerate(fica)}
    nodes = [j["nodes"][i] for i in fica]
    for nd in nodes:
        if "children" in nd:
            nd["children"] = [mapa[c] for c in nd["children"] if c in mapa]
    for p, lista in novos.items():
        for nd in lista:
            nodes[mapa[p]].setdefault("children", []).append(len(nodes))
            nodes.append(nd)
    j["nodes"] = nodes
    for s in j["scenes"]:
        s["nodes"] = [mapa[i] for i in s["nodes"] if i in mapa]
    for k in ("extensionsUsed", "extensionsRequired"):
        j[k] = sorted(set(j.get(k, [])) | {"EXT_mesh_gpu_instancing"})
    bi += b"\0" * (-len(bi) % 4)
    j["buffers"][0]["byteLength"] = len(bi)
    js = json.dumps(j, separators=(",", ":"), ensure_ascii=False).encode()
    js += b" " * (-len(js) % 4)
    Path(saida).write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(bi)) + struct.pack("<II", len(js), 0x4E4F534A) + js
                            + struct.pack("<II", len(bi), 0x004E4942) + bytes(bi))
    return {j["meshes"][m]["name"]: len(i) for m, i in grupos.items()}


def _barra(g, a, b, ra, rb, k, cor=(0.36, 0.32, 0.27)):
    """Tronco ou pernada entre a e b, acrescentado à malha g = (V, F, C, N)."""
    V, F, C, N = g
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    s = np.cross(d, [0.31, 0.95, 0.05])
    s /= np.linalg.norm(s)
    t, j = np.cross(d, s), len(V)
    for p, q in ((a, ra), (b, rb)):
        for w in 2 * math.pi * np.arange(k) / k:
            o = s * math.cos(w) + t * math.sin(w)
            V.append(tuple(p + o * q)), N.append(tuple(o)), C.append(tuple(cor))
    for i in range(k):
        F += [(j + i, j + (i + 1) % k, j + k + (i + 1) % k), (j + i, j + k + (i + 1) % k, j + k + i)]


def _achata(g, k):
    """Folhas soltas (três vértices seguidos cada): encurta-as em altura k vezes, porque a árvore estica 3 a 4 vezes ao alto."""
    V = np.array(g[0]).reshape(-1, 3, 3)
    c = V.mean(1, keepdims=True)
    return ((V - c) * [1, 1, 1 / k] + c).reshape(-1, 3).tolist(), *g[1:]


def copa(r, cor, ponta, n, folha, tronco=0.28, lobos=9, grosso=0.045, torto=0.0, casca=(0.36, 0.32, 0.27), dentro=0.66, sobe=0.2):
    """Copa em lobos que se interpenetram sobre um tronco com pernadas. torto: desvio do tronco (oliveiras)."""
    t = ([], [], [], [])
    p0, p1 = np.array([0, 0, -0.06]), np.array([torto * 0.5, -torto * 0.3, tronco * 0.55])
    p2 = np.array([torto * -0.2, torto * 0.4, tronco + 0.12])
    _barra(t, p0, p1, grosso * 1.25, grosso, 7, casca), _barra(t, p1, p2, grosso, grosso * 0.7, 7, casca)
    ac = 1 - tronco
    L = [((0, 0, tronco + ac * 0.56), (0.60, 0.60, ac * 0.44))]
    for i in range(lobos - 1):
        a = 2.4 * i + r.uniform(-0.35, 0.35)
        d = 0.72 * math.sqrt((i + 0.6) / lobos) * r.uniform(0.9, 1.1)
        e = r.uniform(0.22, 0.38)
        z = tronco + ac * float(np.clip(0.30 + 0.50 * (1 - (d / 0.75) ** 2) + r.uniform(-0.14, 0.14), 0.22, 0.80))
        L.append(((d * math.cos(a), d * math.sin(a), z), (e, e, ac * e * r.uniform(0.62, 0.90))))
    for c, _ in L[2:6]:
        _barra(t, p1 + (p2 - p1) * 0.6, (0.75 * c[0], 0.75 * c[1], c[2]), grosso * 0.5, grosso * 0.15, 4, casca)
    a = miolo(r, L, np.array(cor) * 0.80, np.array(cor) * 0.95, 2, dentro, -9)
    meio = n // 3                                    # um terço das folhas solta-se em nuvem, para a silhueta abrir
    soltas = junta(pelo(r, a, n - meio, cor, ponta, folha, sobe, 0.80, 0.75), nuvem(r, meio, cor, ponta, L, folha, sobe=sobe, fundo=0.45, oco=0.80, chao=tronco * 0.9, desvio=0.75))
    g = junta(a, _achata(soltas, 2.8), t)
    return len(a[1]), g


def cipreste(r, cor, ponta, n=1500):
    """Cipreste colunar (145, 133): fuso cheio quase desde o chão, com a ponta aguda e raminhos encostados ao alto."""
    perfil = lambda z: 0.95 * np.clip((z - 0.03) / 0.10, 0.30, 1) * np.clip(1 - np.clip((z - 0.35) / 0.65, 0, 1) ** 1.9, 0.02, 1)
    k, nz = 12, 16
    V, F, C, N = [], [], [], []
    for i, z in enumerate(np.linspace(0.055, 0.97, nz)):
        for a in 2 * math.pi * np.arange(k) / k:
            q = 0.78 * perfil(z) * (1 + 0.10 * math.sin(3 * a + 9 * z) + r.uniform(-0.09, 0.09))
            V.append((q * math.cos(a), q * math.sin(a), z)), N.append((math.cos(a), math.sin(a), 0.15))
            C.append(tuple(np.array(cor) * (0.55 + 0.35 * z) * r.uniform(0.85, 1.15)))
    for i in range(nz - 1):
        for j in range(k):
            a, b = i * k + j, i * k + (j + 1) % k
            F += [(a, b, b + k), (a, b + k, a + k)]
    massa = len(F)
    z = 0.04 + 0.95 * r.random(n * 3) ** 1.15
    z = z[r.random(n * 3) < 0.15 + perfil(z)][:n]
    n = len(z)
    a = r.uniform(0, 2 * math.pi, n)
    e = np.column_stack([np.cos(a), np.sin(a), np.zeros(n)])
    p = e * (perfil(z) * r.uniform(0.76, 1.0, n))[:, None] + np.column_stack([np.zeros((n, 2)), z])
    t = np.column_stack([-e[:, 1], e[:, 0], np.zeros(n)])
    larg, comp = r.uniform(0.07, 0.14, n)[:, None], r.uniform(0.022, 0.050, n)[:, None]
    ponta_ = p + e * r.uniform(-0.02, 0.10, (n, 1)) + t * r.normal(0, 0.05, (n, 1)) + [0, 0, 1] * comp
    A, B = p - t * larg / 2 - [0, 0, 1] * comp * 0.3, p + t * larg / 2 - [0, 0, 1] * comp * 0.3
    tom = r.uniform(0.70, 1.15, n)[:, None] * (0.62 + 0.45 * z)[:, None]
    j = 3 * np.arange(n)
    g = (np.stack([A, B, ponta_], 1).reshape(-1, 3).tolist(), np.column_stack([j, j + 1, j + 2]).tolist(),
         np.stack([np.array(cor) * tom * 0.8, np.array(cor) * tom * 0.8, np.array(ponta) * tom], 1).reshape(-1, 3).tolist(), np.repeat(e + [0, 0, 0.35], 3, 0).tolist())
    tr = ([], [], [], [])
    _barra(tr, (0, 0, -0.03), (0, 0, 0.12), 0.16, 0.13, 6)
    return massa, junta((V, F, C, N), g, tr)


# verdes em sRGB (miolo, ponta das folhas), vistos nas fotografias 001, 005, 100, 145
VERDES = [((0.27, 0.36, 0.13), (0.45, 0.55, 0.21)), ((0.23, 0.33, 0.13), (0.38, 0.49, 0.19)), ((0.31, 0.38, 0.14), (0.52, 0.58, 0.24)), ((0.22, 0.30, 0.14), (0.35, 0.44, 0.20))]
OLIVA = [((0.36, 0.40, 0.27), (0.60, 0.64, 0.49)), ((0.33, 0.37, 0.25), (0.55, 0.60, 0.45))]


def materiais():
    material("folhagem", (1, 1, 1), 0.95, None, vcor=True).use_backface_culling = True
    rm = textura_ramagem()
    material("ramagem", (1, 1, 1), 0.95, imagem("ramagem", np.repeat(rm[..., None], 3, 2)), vcor=True).use_backface_culling = True


def modelos():
    r = np.random.default_rng(1128)
    par = (MATS["ramagem"], MATS["folhagem"])
    out = {"baixa": [], "media": [], "alta": [], "longe": [], "platano": [], "oliveira": [], "cipreste": []}

    def junta_modelo(tipo, massa_g):
        massa, g = massa_g
        out[tipo].append(_malha(f"arvore_{tipo}_{len(out[tipo])}", *g, par, massa, 0.45))
    for cor, ponta in VERDES:
        junta_modelo("baixa", copa(r, cor, ponta, 520, (0.105, 0.125), tronco=0.24, lobos=8))
        junta_modelo("media", copa(r, cor, ponta, 1500, (0.060, 0.070), tronco=0.25, lobos=12))
    for cor, ponta in VERDES[:3]:
        junta_modelo("alta", copa(r, cor, ponta, 2700, (0.044, 0.050), tronco=0.24, lobos=17, grosso=0.05))
    for cor, ponta in VERDES[:2]:
        junta_modelo("platano", copa(r, cor, ponta, 5200, (0.030, 0.034), tronco=0.20, lobos=24, grosso=0.06, casca=(0.50, 0.47, 0.38)))
    for cor, ponta in VERDES:                        # as altas fora do parque: a mesma forma com menos folhas
        junta_modelo("longe", copa(r, cor, ponta, 900, (0.078, 0.088), tronco=0.24, lobos=12, grosso=0.05))
    for cor, ponta in OLIVA:
        for _ in range(2):
            junta_modelo("oliveira", copa(r, cor, ponta, 1500, (0.042, 0.075), tronco=0.27, lobos=13, grosso=0.075, torto=0.16, dentro=0.52, casca=(0.38, 0.35, 0.31)))
    for _ in range(3):
        junta_modelo("cipreste", cipreste(r, (0.26, 0.35, 0.18), (0.43, 0.52, 0.28)))
    return out


# ---------------------------------------------------------------- onde está cada árvore
CIPRESTES_IGREJA = [(-11.0, -29.0, 8.6, 1.35), (-6.0, -6.0, 7.3, 1.25)]
CAM_145, ALVO_145, F_145 = np.array([-79.77, 35.51]), np.array([-41.99, -9.51]), 2125.0
# topo de cada cipreste na fotografia 145 (px, moldura de 1280 x 853) e metade da largura da copa
FILA_145 = [(36, 83, 32), (166, 19, 48), (301, 58, 46), (890, 128, 36), (1034, 58, 48), (1160, 150, 40), (1239, 236, 16)]
CLAREIRA = [(-1, -58), (30, -56), (48, -40), (44, -12), (30, 4), (10, 14), (-2, 16), (-1, -2), (4, -14), (2, -40)]
PRACA_SO = [(-112, 38), (-60, 38), (-54, 62), (-56, 112), (-112, 112)]
PERTO = [(-86, 20), (-78, -40), (-50, -72), (0, -112), (12, -88), (30, -52), (62, -44), (66, 0), (46, 70), (-30, 104), (-84, 96)]   # onde se passeia: copas com folha miúda
PLATANOS = [(-75.0, 55.0), (-68.0, 65.0)]


def ciprestes_da_estatua():
    """Cruza a direção de cada cipreste na 145 com a linha 1,9 m atrás do muro; a altura sai do topo na fotografia."""
    face = shapely.LineString(np.asarray(D.FACE_EXEDRA)[[2, 3, 6, 7]])
    fila = max((shapely.offset_curve(face, s * 2.0) for s in (1, -1)), key=lambda g: g.distance(shapely.Point(D.CENTRO_DEGRAUS)))
    c = np.asarray(fila.coords)
    fila = shapely.LineString([c[0] + (c[0] - c[1]) * 2, *c, c[-1] + (c[-1] - c[-2]) * 2])
    f = (ALVO_145 - CAM_145) / np.linalg.norm(ALVO_145 - CAM_145)
    d = np.array([-f[1], f[0]])                      # direita em (x, z) com z para sul
    out = []
    for px, py, meia in FILA_145:
        v = f * F_145 + d * (px - 640)
        v /= np.linalg.norm(v)
        g = shapely.LineString([CAM_145, CAM_145 + v * 45]).intersection(fila)
        if g.is_empty:
            continue
        p = np.array(shapely.get_coordinates(g)[0])
        if px == 1239:                               # o último da fila está bem mais para trás
            p = CAM_145 + v * 34.0
        L = np.linalg.norm(p - CAM_145)
        inc = math.radians(11.62) + math.atan((426.5 - py) / F_145)
        out.append((p[0], p[1], 19.99 + L * math.tan(inc), 1.12 * meia * L / F_145))
    return out


def lista(ARV, zref, cota, livre, obra, raio_base):
    """{tipo: [dict(x, y, z, h, raio)]} na cena. livre(x, y, r): raio de copa que cabe aqui (0 = nada)."""
    out = {k: [] for k in ("baixa", "media", "alta", "longe", "platano", "oliveira", "cipreste")}
    med = {"arvores": 0, "retiradas": 0}
    fixos = []
    for x, z, topo, r in ciprestes_da_estatua():
        zc = float(cota(x, -z))
        fixos.append((x, -z, zc, topo - zc, r))
    for x, z, h, r in CIPRESTES_IGREJA:
        fixos.append((x, -z, float(cota(x, -z)), h, r))
    for x, y, zc, h, r in fixos:
        out["cipreste"].append(dict(x=x, y=y, z=zc, h=h, raio=r))
    clareira, praca = shapely.Polygon(D.cena(CLAREIRA)), shapely.Polygon(D.cena(PRACA_SO))
    perto = shapely.Polygon(D.cena(PERTO))
    fila = shapely.MultiPoint([a[:2] for a in fixos])
    cand = []
    for x, y, topo, _, r in np.asarray(ARV, float):
        zc = cota(x, y)
        if zc is None:
            continue
        h = topo - zref - zc
        if h < 2.2 or math.hypot(x, y) > raio_base - 2.5 or fila.distance(shapely.Point(x, y)) < 2.2:
            continue
        cand.append([x, y, float(zc), h, float(np.clip(r, 1.0, 6.5))])
    cand.sort(key=lambda a: -a[3])
    postos = []
    for x, y, zc, h, r in cand:
        p = shapely.Point(x, y)
        plat = praca.contains(p) and min(math.dist((x, -y), q) for q in PLATANOS) < 8.0 and h > 14
        tipo = "oliveira" if clareira.contains(p) and h < 10 else "platano" if plat else "baixa" if r < 2.3 else "media" if r < 3.4 else "alta" if perto.contains(p) else "longe"
        if tipo == "oliveira":
            r = min(max(r, 0.36 * h), 3.4)
        else:                                        # as copas da nuvem saem partidas: nenhuma folhosa é um poste
            r = min(max(1.10 * r, 0.27 * h), 0.55 * h, 9.0 if plat else 6.5)
        if any((x - a) ** 2 + (y - b) ** 2 < (0.62 * max(r, c)) ** 2 for a, b, c in postos):
            continue                                 # a mesma copa medida duas vezes
        r = min(r, (raio_base - 0.8 - math.hypot(x, y)) / 1.18)
        r0 = r
        r = min(r, livre(x, y, r))
        if r < 1.0 or r < 0.5 * r0:
            med["retiradas"] += 1
            continue
        aj = obra.ajustar(x, y, zc, h, r, h * 0.76, 99.0)
        if aj is None or aj[0] < 0.55 * r:
            med["retiradas"] += 1
            continue
        r = aj[0]
        postos.append((x, y, r))
        out[tipo].append(dict(x=x, y=y, z=zc, h=h, raio=r))
    for k, v in out.items():
        med[k] = len(v)
        med["arvores"] += len(v)
    return out, med


def plantar(arvs, mods, pai, semente=28):
    import bpy
    r = np.random.default_rng(semente)
    tri = 0
    for tipo, l_ in arvs.items():
        for i, a in enumerate(l_):
            me = mods[tipo][int(r.integers(len(mods[tipo])))]
            ob = bpy.data.objects.new(f"arvores_{tipo}_{i}", me)
            ob.location = (a["x"], a["y"], a["z"] - 0.06)
            ob.rotation_euler = (0, 0, r.uniform(0, 2 * math.pi))
            ob.scale = (a["raio"], a["raio"], a["h"])
            ob["elemento"], ob.parent = "vegetacao", pai
            bpy.context.scene.collection.objects.link(ob)
            tri += len(me.polygons)
    return tri
