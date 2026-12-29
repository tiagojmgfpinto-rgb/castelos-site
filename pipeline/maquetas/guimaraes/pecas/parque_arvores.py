"""Árvores do parque de Guimarães 1.0 (G28, L13), por instâncias (modelo: castro-laboreiro/pecas/plantas.py).

Posição, altura e raio vêm da nuvem de pontos; a espécie vem das zonas de medidas-paco.md §8: ciprestes atrás da estátua (145) e
junto à igreja (087, 100), oliveiras na clareira (005, 100), plátanos na praça SO (108, 100) e folhosas no resto. As copas são
raminhos recortados (cartões com alfa) sobre uma massa interior escura; cada modelo tem 1 m de altura e 1 m de raio e repete-se com outra volta."""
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


def textura_raminhos(n=1024, semente=9):
    """Atlas de 2 x 2 raminhos recortados (RGBA, em tons de verde quase cinzento; o verde vem da cor por vértice): dois de
    folhosa, um de oliveira (folha estreita) e um de cipreste (escama ao alto). Cada folha tem a sua meia clara e a sua
    meia escura; as de baixo são mais escuras."""
    from PIL import Image, ImageDraw
    r = np.random.default_rng(semente)
    m, k = n // 2, 2
    out = np.zeros((n, n, 4), np.float32)
    for c, (num, comp, larg, raio) in enumerate(((620, 0.080, 0.50, 0.44), (700, 0.074, 0.56, 0.44), (800, 0.100, 0.17, 0.45), (620, 0.115, 0.22, 0.45))):
        L = m * k
        im = Image.new("RGBA", (L, L), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        # ramos do centro para fora
        pontas = []
        for i in range(13):
            a = 2 * math.pi * (i + r.uniform(-0.4, 0.4)) / 13
            e = raio * r.uniform(0.62, 1.0)
            pontas.append((a, e))
            if c < 3:
                d.line([(L * 0.5, L * 0.5), (L * (0.5 + 0.9 * e * math.cos(a)), L * (0.5 + 0.9 * e * math.sin(a)))], fill=(96, 84, 66, 255), width=int(L * 0.007))
        molhos = []
        while len(molhos) < 30:
            q, a = 0.39 * math.sqrt(r.random()), r.uniform(0, 2 * math.pi)
            molhos.append((0.5 + q * math.cos(a), 0.5 + q * math.sin(a)))
        for i in range(num):
            f = i / num
            if c == 3:                                # cipreste: leque de escamas
                a, e = pontas[int(r.integers(len(pontas)))]
                q, a = e * math.sqrt(r.uniform(0.0, 1.0)) * (1.0 - 0.10 * f), a + r.normal(0, 0.13)
                x, y = 0.5 + q * math.cos(a), 0.5 + q * math.sin(a)
            else:                                     # folhas em molhos à volta de pontos soltos: o recorte não lê como uma folha só
                mx, my = molhos[int(r.integers(len(molhos)))]
                x, y = mx + r.normal(0, 0.040), my + r.normal(0, 0.040)
                a = math.atan2(y - 0.5, x - 0.5) + r.normal(0, 0.5)
            g = a + r.normal(0, 0.9) if c < 3 else -math.pi / 2 + 0.55 * math.cos(a) + r.normal(0, 0.28)
            s, w = comp * r.uniform(0.70, 1.20), larg * r.uniform(0.8, 1.15)
            u, v = np.array([math.cos(g), math.sin(g)]) * s, np.array([-math.sin(g), math.cos(g)]) * s * w / 2
            o = np.array([x, y]) - u * 0.45
            perfil = ((0, 0), (0.18, 0.72), (0.42, 1.0), (0.70, 0.74), (1.0, 0.0))
            tom = (0.55 + 0.45 * f ** 0.8) * r.uniform(0.82, 1.12)
            cor = np.array([0.93, 1.0, 0.86]) * (1 + r.normal(0, 0.05, 3))
            for lado, luz in ((1, 1.0), (-1, 0.80)):
                p = [tuple((o + u * t + v * lado * z) * L) for t, z in perfil]
                t = np.clip(cor * tom * luz, 0, 1) * 255
                d.polygon(p, fill=(*(int(b) for b in t), 255))
        arr = np.asarray(im.resize((m, m), Image.LANCZOS), np.float32) / 255
        a = arr[..., 3:4]
        media = (arr[..., :3] * a).sum((0, 1)) / a.sum()
        arr = np.concatenate([np.where(a > 0.3, arr[..., :3], media), a], 2)      # sem orla escura à volta das folhas
        out[(c // 2) * m:(c // 2 + 1) * m, (c % 2) * m:(c % 2 + 1) * m] = arr
    return out


def material_raminhos():
    """Material dos cartões: textura x cor por vértice, com recorte (alphaMode MASK no glTF)."""
    import bpy
    arr = textura_raminhos()
    mt = material("folhagem", (1, 1, 1), 0.95, None, vcor=True)
    nt = mt.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    img = bpy.data.images.new("folhagem", arr.shape[1], arr.shape[0], alpha=True)
    img.pixels.foreach_set(arr.ravel())
    img.file_format = "PNG"
    img.pack()
    ti, mix, gt = nt.nodes.new("ShaderNodeTexImage"), nt.nodes.new("ShaderNodeMix"), nt.nodes.new("ShaderNodeMath")
    ti.image = img
    va = next(q for q in nt.nodes if q.type == "VERTEX_COLOR")
    mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0
    nt.links.new(ti.outputs["Color"], mix.inputs[6]), nt.links.new(va.outputs["Color"], mix.inputs[7])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = 0.42
    nt.links.new(ti.outputs["Alpha"], gt.inputs[0]), nt.links.new(gt.outputs[0], bsdf.inputs["Alpha"])
    mt.use_backface_culling = True            # cada cartão traz as suas costas (cartoes): com duas faces no material, a normal vira-se e fica preto
    return mt


def cartoes(r, p, fora, lado, cor, ponta, luz, celulas, inclina=0.45, estica=2.8, pe=False):
    """Um cartão quadrado com um raminho por ponto p, virado para `fora` com um desvio. estica: a árvore estica isto ao alto.
    pe: o raminho fica de pé (cipreste); senão roda à sorte. Devolve (V, F, C, N, UV)."""
    n = len(p)
    q = fora + r.normal(0, inclina, (n, 3)) * ([1, 1, 0.35] if pe else [1, 1, 1])
    q /= np.linalg.norm(q, axis=1)[:, None]
    u = np.cross([0, 0, 1.0], q) + 1e-6
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(q, u)
    a = r.uniform(-0.25, 0.25, (n, 1)) if pe else r.uniform(0, 2 * math.pi, (n, 1))
    u, v = u * np.cos(a) + v * np.sin(a), -u * np.sin(a) + v * np.cos(a)
    s = (lado * r.uniform(0.80, 1.20, n))[:, None] / 2
    e = np.array([1, 1, 1 / estica])
    quad = np.stack([p + (-u - v) * s * e, p + (u - v) * s * e, p + (u + v) * s * e, p + (-u + v) * s * e], 1)
    cel = np.asarray(celulas)[r.integers(len(celulas), size=n)]
    o = np.column_stack([cel % 2, cel // 2]) * 0.5
    canto = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * 0.49 + 0.005
    # a linha 0 da imagem do Blender é a de baixo e o raminho do cipreste foi desenhado com a ponta para a linha 0
    canto_ = canto[[3, 2, 1, 0]] if pe else canto
    k = 4 * np.arange(n)
    F = np.vstack([np.column_stack([k, k + 1, k + 2]), np.column_stack([k, k + 2, k + 3])])
    m = r.uniform(0.15, 1.0, (n, 1))
    c = (np.array(cor) * (1 - m) + np.array(ponta) * m) * (luz * r.uniform(0.88, 1.12, n))[:, None]
    # normais: a da chapa puxada para fora da copa e para cima, sem passar para o lado de lá (o visor pinta de preto o que
    # tem a normal de costas para quem olha); a multiplicação por `estica` desfaz a escala da árvore
    pe_ = fora + [0, 0, 0.6]
    desfaz = np.array([1, 1, estica])
    Nf, Nc = (q + 0.55 * pe_) * desfaz, (-q + [0, 0, 0.45]) * desfaz
    V, C, UV = quad.reshape(-1, 3), np.repeat(c, 4, 0), (o[:, None] + canto_[None]).reshape(-1, 2)
    # as costas: os mesmos cartões virados, com a sua normal e a cor um pouco mais viva (folha à contraluz)
    F = np.vstack([F, F[:, ::-1] + len(V)])
    return np.vstack([V, V]).tolist(), F.tolist(), np.vstack([C, 1.25 * C]).tolist(), np.vstack([np.repeat(Nf, 4, 0), np.repeat(Nc, 4, 0)]).tolist(), np.vstack([UV, UV]).tolist()


def _malha(nome, V, F, C, N, materiais, n_miolo, UV, metros=0.9):
    """n_miolo: as primeiras faces são a massa interior, com a textura da ramagem (a repetir de `metros` em `metros`); as
    seguintes têm UV por vértice (cartões na folha recortada; troncos sem folha, no canto opaco)."""
    import bpy
    V, N = np.asarray(V, float), np.asarray(N, float)
    me = bpy.data.meshes.new(nome)
    me.from_pydata(V.tolist(), [], [tuple(int(i) for i in f) for f in F])
    for q in materiais:
        me.materials.append(q)
    T, UV = np.array(F), np.asarray(UV, float)
    M = np.where(np.arange(len(F)) < n_miolo, 0, np.where(UV[T[:, 0], 0] < 0, 2, 1))
    me.polygons.foreach_set("material_index", M.astype(np.int32))
    nf = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    uv = uv_caixa(V, nf, np.repeat(np.arange(len(T)), 3), T.ravel(), metros)
    uv[3 * n_miolo:] = UV[T.ravel()][3 * n_miolo:]
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.column_stack([np.clip(C, 0, 2) ** 2.2, np.ones(len(C))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca
    me.shade_smooth()
    me.normals_split_custom_set_from_vertices((N / np.linalg.norm(N, axis=1)[:, None]).tolist())
    return me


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
    nz = np.cross(V[f0[:, 1]] - V[f0[:, 0]], V[f0[:, 2]] - V[f0[:, 0]])
    nz = nz[:, 2] / np.linalg.norm(nz, axis=1) * np.sign((nz * v0[f0].mean(1)).sum(1))
    f = f0[(V[f0].mean(1)[:, 2] > corta) & (nz > -0.25)]      # aberta por baixo: vistas do chão, as faces de baixo eram chapas pretas
    us, inv = np.unique(f, return_inverse=True)
    alto = V[:, 2].max()
    C = (0.35 * np.array(cor) + 0.65 * np.array(ponta)) * ((0.55 + 0.95 * np.clip(V[:, 2] / alto, 0, 1)) * r.uniform(0.82, 1.18, len(V)))[:, None]
    return V[us].tolist(), inv.reshape(-1, 3).tolist(), C[us].tolist(), (v0 + [0, 0, 0.30])[us].tolist()


def junta(*g):
    """Junta malhas (V, F, C, N[, UV]); as que não trazem UV ficam a (-1, -1): são tronco ou massa interior."""
    V, F, C, N, UV = [], [], [], [], []
    for v, f, c, n, *t in g:
        F += [tuple(int(i) + len(V) for i in q) for q in f]
        V, C, N, UV = V + list(v), C + list(c), N + list(n), UV + (list(t[0]) if t else [(-1.0, -1.0)] * len(v))
    return V, F, C, N, UV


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


def _barra(g, a, b, ra, rb, k, cor=(0.36, 0.32, 0.27), plano=False):
    """Tronco ou pernada entre a e b, acrescentado à malha g = (V, F, C, N). plano: anéis na horizontal, para dois troços
    seguidos fecharem um no outro."""
    V, F, C, N = g
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    if plano:
        d = np.array([0, 0, 1.0])
    s = np.cross(d, [0.31, 0.95, 0.05])
    s /= np.linalg.norm(s)
    t, j = np.cross(d, s), len(V)
    for p, q in ((a, ra), (b, rb)):
        for w in 2 * math.pi * np.arange(k) / k:
            o = s * math.cos(w) + t * math.sin(w)
            V.append(tuple(p + o * q)), N.append(tuple(o)), C.append(tuple(cor))
    for i in range(k):
        F += [(j + i, j + (i + 1) % k, j + k + (i + 1) % k), (j + i, j + k + (i + 1) % k, j + k + i)]


def copa(r, cor, ponta, n, lado, tronco=0.28, lobos=9, grosso=0.045, torto=0.0, casca=(0.36, 0.32, 0.27), dentro=0.38, celulas=(0, 1)):
    """Copa em lobos que se interpenetram sobre um tronco com pernadas. torto: desvio do tronco (oliveiras)."""
    t = ([], [], [], [])
    p0, p1 = np.array([0, 0, -0.03]), np.array([torto * 0.5, -torto * 0.3, tronco * 0.55])
    p2 = np.array([torto * -0.2, torto * 0.4, tronco + 0.12])
    _barra(t, p0, p1, grosso * 1.25, grosso, 7, casca, True), _barra(t, p1, p2, grosso, grosso * 0.7, 7, casca, True)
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
    a = miolo(r, L, np.array(cor) * 1.1, np.array(cor) * 1.35, 2, dentro, -9)
    # cartões na pele de cada lobo, virados para fora; os de baixo e os de dentro mais escuros
    peso = np.array([e[0] * (e[0] + e[2]) for _, e in L])
    qual = r.choice(len(L), n, p=peso / peso.sum())
    c, e = np.array([q[0] for q in L])[qual], np.array([q[1] for q in L])[qual]
    q = r.normal(size=(n, 3))
    q /= np.linalg.norm(q, axis=1)[:, None]
    q[:, 2] = np.where(q[:, 2] < -0.45, -q[:, 2], q[:, 2])
    p = c + q * e * r.uniform(0.70, 0.98, (n, 1))
    p[:, 2] = np.clip(p[:, 2], tronco * 0.95, 1 - lado / 5.6 * 0.7)
    d = np.linalg.norm(p[:, :2], axis=1)
    p[:, :2] *= np.minimum(1, (1.0 - 0.35 * lado) / np.maximum(d, 1e-6))[:, None]
    alto = np.clip((p[:, 2] - tronco) / ac, 0, 1)
    g = junta(a, cartoes(r, p, q, np.full(n, lado), cor, ponta, 0.92 + 0.42 * alto, celulas), t)
    return len(a[1]), g


def cipreste(r, cor, ponta, n=900):
    """Cipreste colunar (145, 133): fuso cheio quase desde o chão, com a ponta aguda e raminhos encostados ao alto."""
    perfil = lambda z: 0.95 * np.clip((z - 0.03) / 0.10, 0.30, 1) * np.clip(1 - np.clip((z - 0.35) / 0.65, 0, 1) ** 1.9, 0.02, 1)
    k, nz = 12, 16
    V, F, C, N = [], [], [], []
    for i, z in enumerate(np.linspace(0.055, 0.97, nz)):
        for a in 2 * math.pi * np.arange(k) / k:
            q = 0.78 * perfil(z) * (1 + 0.10 * math.sin(3 * a + 9 * z) + r.uniform(-0.09, 0.09))
            V.append((q * math.cos(a), q * math.sin(a), z)), N.append((math.cos(a), math.sin(a), 0.15))
            C.append(tuple(np.array(cor) * (1.25 + 0.45 * z) * r.uniform(0.85, 1.15)))
    for i in range(nz - 1):
        for j in range(k):
            a, b = i * k + j, i * k + (j + 1) % k
            F += [(a, b, b + k), (a, b + k, a + k)]
    massa = len(F)
    z = 0.06 + 0.90 * r.random(n * 3) ** 1.15
    z = z[r.random(n * 3) < 0.15 + perfil(z)][:n]
    n = len(z)
    a = r.uniform(0, 2 * math.pi, n)
    e = np.column_stack([np.cos(a), np.sin(a), np.zeros(n)])
    p = e * (perfil(z) * r.uniform(0.66, 0.94, n))[:, None] + np.column_stack([np.zeros((n, 2)), z])
    g = cartoes(r, p, e + [0, 0, 0.1], 0.16 + 0.34 * perfil(z), cor, ponta, 0.95 + 0.35 * z, (3,), inclina=0.42, estica=3.6, pe=True)
    tr = ([], [], [], [])
    _barra(tr, (0, 0, -0.03), (0, 0, 0.12), 0.16, 0.13, 6)
    return massa, junta((V, F, C, N), g, tr)


# verdes em sRGB (miolo, ponta das folhas), vistos nas fotografias 001, 005, 100, 145
VERDES = [((0.27, 0.36, 0.13), (0.45, 0.55, 0.21)), ((0.23, 0.33, 0.13), (0.38, 0.49, 0.19)), ((0.31, 0.38, 0.14), (0.52, 0.58, 0.24)), ((0.22, 0.30, 0.14), (0.35, 0.44, 0.20))]
OLIVA = [((0.36, 0.40, 0.27), (0.60, 0.64, 0.49)), ((0.33, 0.37, 0.25), (0.55, 0.60, 0.45))]


def materiais():
    material_raminhos()
    material("casca", (1, 1, 1), 0.95, None, vcor=True).use_backface_culling = True
    rm = textura_ramagem()
    material("ramagem", (1, 1, 1), 0.95, imagem("ramagem", np.repeat(rm[..., None], 3, 2)), vcor=True).use_backface_culling = True


def modelos():
    r = np.random.default_rng(1128)
    par = (MATS["ramagem"], MATS["folhagem"], MATS["casca"])
    out = {"baixa": [], "media": [], "alta": [], "longe": [], "platano": [], "oliveira": [], "cipreste": []}

    def junta_modelo(tipo, massa_g):
        massa, (V, F, C, N, UV) = massa_g
        out[tipo].append(_malha(f"arvore_{tipo}_{len(out[tipo])}", V, F, C, N, par, massa, UV, 0.45))
    for cor, ponta in VERDES:
        junta_modelo("baixa", copa(r, cor, ponta, 190, 0.50, tronco=0.24, lobos=8))
        junta_modelo("media", copa(r, cor, ponta, 360, 0.40, tronco=0.25, lobos=12))
    for cor, ponta in VERDES[:3]:
        junta_modelo("alta", copa(r, cor, ponta, 640, 0.32, tronco=0.24, lobos=17, grosso=0.05))
    for cor, ponta in VERDES[:2]:
        junta_modelo("platano", copa(r, cor, ponta, 1250, 0.235, tronco=0.20, lobos=24, grosso=0.06, casca=(0.50, 0.47, 0.38)))
    for cor, ponta in VERDES:                        # as altas fora do parque: a mesma forma com menos folhas
        junta_modelo("longe", copa(r, cor, ponta, 200, 0.50, tronco=0.24, lobos=12, grosso=0.05))
    for cor, ponta in OLIVA:
        for _ in range(2):
            junta_modelo("oliveira", copa(r, cor, ponta, 420, 0.36, tronco=0.27, lobos=13, grosso=0.075, torto=0.16, dentro=0.32, celulas=(2,), casca=(0.38, 0.35, 0.31)))
    for _ in range(3):
        junta_modelo("cipreste", cipreste(r, (0.19, 0.27, 0.145), (0.31, 0.39, 0.215)))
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
        out.append((p[0], p[1], 19.99 + L * math.tan(inc), 1.38 * meia * L / F_145))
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
    # um plátano por sítio medido: a árvore alta mais perto de cada um
    altas = [a for a in cand if a[3] > 14]
    plats = {tuple(min(altas, key=lambda a: math.dist((a[0], -a[1]), q))[:2]) for q in PLATANOS} if altas else set()
    postos = []
    for x, y, zc, h, r in cand:
        p = shapely.Point(x, y)
        plat = praca.contains(p) and (x, y) in plats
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
