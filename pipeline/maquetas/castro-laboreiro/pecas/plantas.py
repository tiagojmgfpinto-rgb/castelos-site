"""Erva, giestas, urzes, fetos e árvores de Castro Laboreiro, em geometria e por instâncias.

As plantas são malhas de hastes e raminhos (sem folhas recortadas por alfa, que a oclusão do visor desenha como retângulos
escuros) e há poucos modelos de cada tipo, postos muitas vezes com outra volta e outro tamanho. No GLB publicado as
cópias passam a EXT_mesh_gpu_instancing (instanciar), para o ficheiro e o telemóvel aguentarem milhares de tufos.
"""
import json
import math
import struct

import numpy as np


def _malha(nome, V, F, C, N, material):
    import bpy
    V, N = np.asarray(V, float), np.asarray(N, float)
    me = bpy.data.meshes.new(nome)
    me.from_pydata(V.tolist(), [], [tuple(int(i) for i in f) for f in F])
    me.materials.append(material)
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.column_stack([np.clip(C, 0, 2) ** 2.2, np.ones(len(C))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca
    me.shade_smooth()
    me.normals_split_custom_set_from_vertices((N / np.linalg.norm(N, axis=1)[:, None]).tolist())
    return me


def _hastes(r, V, F, C, N, P0, D, comp, larg, cor, ponta, verga=0.0):
    """Hastes de um só triângulo comprido. P0: pé; D: direção; a cara fica voltada para fora do tufo."""
    for p, d, c, l_ in zip(P0, D, comp, larg):
        fora = np.array([d[0], d[1], 0.0]) + 1e-3 * r.normal(size=3)
        fora /= max(np.linalg.norm(fora), 1e-6)
        t = np.array([-fora[1], fora[0], 0.0])
        a = r.normal(0, 0.5)                       # cada haste um pouco virada para o seu lado
        t = t * math.cos(a) + fora * math.sin(a)
        k = len(V)
        q = p + d * c + [0, 0, -verga * c * (d[0] ** 2 + d[1] ** 2)]
        V += [tuple(p - t * l_ / 2), tuple(p + t * l_ / 2), tuple(q)]
        tom = r.uniform(0.80, 1.20)
        C += [tuple(np.array(cor) * tom)] * 2 + [tuple(np.array(ponta) * tom)]
        N += [tuple(fora * 0.6 + [0, 0, 0.7])] * 2 + [tuple(fora * 0.45 + [0, 0, 1.0])]
        F.append((k, k + 1, k + 2))


def vassoura(r, n, raio, abre, cor, ponta, largo=0.016, verga=0.0, curto=0.62):
    """Tufo de hastes finas que saem do pé (erva seca, giesta, feto), para 1 m de altura."""
    V, F, C, N = [], [], [], []
    a = r.uniform(0, 2 * math.pi, n)
    q = np.sqrt(r.random(n))
    inc = abre * q * r.uniform(0.75, 1.2, n)
    D = np.column_stack([np.cos(a) * np.sin(inc), np.sin(a) * np.sin(inc), np.cos(inc)])
    P0 = np.column_stack([np.cos(a) * raio * q, np.sin(a) * raio * q, np.full(n, -0.10)])
    _hastes(r, V, F, C, N, P0, D, r.uniform(curto, 1.12, n), largo * r.uniform(0.7, 1.4, n), cor, ponta, verga)
    return V, F, C, N


def arbusto(r, n, cor, ponta, larg=0.62, raminho=0.20, largo=0.05, sobe=0.8, lobos=4, sub=1, escuro=0.62):
    """Arbusto denso de contorno desfeito (urze, tojo, silva): miolo escuro em lobos e raminhos finos por toda a pele."""
    from kit.arvores import _ico
    v0, f0 = _ico(sub)
    v0 = v0 / np.linalg.norm(v0, axis=1)[:, None]
    V, F, C, N = [], [], [], []
    cen = [(np.array([0.0, 0.0, 0.36]), np.array([larg * 0.62, larg * 0.62, 0.44]))]
    for i in range(lobos - 1):
        a = 2 * math.pi * (i + r.uniform(-0.25, 0.25)) / (lobos - 1)
        q = larg * r.uniform(0.38, 0.62)
        cen.append((np.array([math.cos(a) * q, math.sin(a) * q, r.uniform(0.16, 0.34)]), np.array([larg * 0.46, larg * 0.46, r.uniform(0.26, 0.42)])))
    for c, e in cen:
        B = c + v0 * e * r.uniform(0.80, 1.10, (len(v0), 1))
        f = f0[(B[f0].mean(1)[:, 2] > 0.02) & (v0[f0].mean(1)[:, 2] > -0.55)]
        k = len(V)
        V += [tuple(q) for q in B]
        N += [tuple(q + [0, 0, 0.3]) for q in v0]
        C += [tuple(np.array(cor) * (escuro + 0.40 * np.clip(q[2], 0, 1)) * r.uniform(0.9, 1.1)) for q in B]
        F += [tuple(int(i) + k for i in q) for q in f]
    # raminhos: na pele de cada lobo, para fora e para cima
    peso = np.array([e[0] * e[2] for _, e in cen])
    qual = r.choice(len(cen), n, p=peso / peso.sum())
    d = r.normal(size=(n, 3))
    d[:, 2] = np.abs(d[:, 2]) * 0.9 - 0.15
    d /= np.linalg.norm(d, axis=1)[:, None]
    P0 = np.array([cen[i][0] + q * cen[i][1] * 0.86 for i, q in zip(qual, d)])
    D = d + [0, 0, sobe] + r.normal(0, 0.35, (n, 3))
    D /= np.linalg.norm(D, axis=1)[:, None]
    claro = 0.72 + 0.38 * np.clip(P0[:, 2:], 0, 1)
    for i in range(n):
        _hastes(r, V, F, C, N, P0[i:i + 1], D[i:i + 1], [raminho * r.uniform(0.6, 1.4)], [largo * r.uniform(0.7, 1.4)],
                np.array(cor) * claro[i] * 1.05, np.array(ponta) * claro[i])
    return V, F, C, N


def copa(r, cor, ponta, n=150, tronco=0.30, lobos=7, folha=0.24):
    """Folhosa de 1 m de altura e 1 m de raio (escala-se à medida do LiDAR): tronco e copa irregular em lobos com a pele
    de ramagem miúda, sem recortes."""
    from kit.arvores import _ico
    v0, f0 = _ico(1)
    v0 = v0 / np.linalg.norm(v0, axis=1)[:, None]
    V, F, C, N = [], [], [], []
    k = 6
    a = 2 * math.pi * np.arange(k) / k
    for z, q in ((-0.06, 0.075), (tronco + 0.2, 0.045)):
        for t in a:
            V.append((q * math.cos(t), q * math.sin(t), z))
            N.append((math.cos(t), math.sin(t), 0))
            C.append((0.33, 0.29, 0.24))
    F += [(i, (i + 1) % k, k + (i + 1) % k, k + i) for i in range(k)]
    ac = 1 - tronco
    cen = [(np.array([0.0, 0.0, tronco + ac * 0.55]), np.array([0.58, 0.58, ac * 0.42]))]
    for i in range(lobos):
        t = 2.4 * i + r.uniform(-0.3, 0.3)
        q = r.uniform(0.40, 0.64)
        e = r.uniform(0.28, 0.42)
        cen.append((np.array([math.cos(t) * q, math.sin(t) * q, tronco + ac * r.uniform(0.28, 0.74)]), np.array([e, e, ac * r.uniform(0.20, 0.30)])))
    for c, e in cen:
        B = c + v0 * e * r.uniform(0.82, 1.08, (len(v0), 1))
        j = len(V)
        V += [tuple(q) for q in B]
        N += [tuple(q + [0, 0, 0.35]) for q in v0]
        C += [tuple(np.array(cor) * (0.50 + 0.45 * np.clip((q[2] - tronco) / ac, 0, 1)) * r.uniform(0.88, 1.12)) for q in B]
        F += [tuple(int(i) + j for i in q) for q in f0]
    peso = np.array([e[0] * e[2] for _, e in cen])
    qual = r.choice(len(cen), n, p=peso / peso.sum())
    d = r.normal(size=(n, 3))
    d[:, 2] = np.where(d[:, 2] < -0.4, -d[:, 2], d[:, 2])
    d /= np.linalg.norm(d, axis=1)[:, None]
    for i, q in zip(qual, d):
        c, e = cen[i]
        p = c + q * e * 0.90
        D = q + r.normal(0, 0.55, 3)
        D /= np.linalg.norm(D)
        claro = 0.66 + 0.46 * np.clip((p[2] - tronco) / ac, 0, 1)
        _hastes(r, V, F, C, N, p[None], D[None], [folha * r.uniform(0.6, 1.3)], [folha * r.uniform(0.5, 0.9)], np.array(cor) * claro, np.array(ponta) * claro)
    return V, F, C, N


# (verde ou castanho do miolo, ponta), em sRGB; afinados na vitrina contra a M08
TIPOS = {
    "erva": [((0.62, 0.50, 0.30), (0.86, 0.73, 0.47)), ((0.58, 0.46, 0.28), (0.80, 0.65, 0.40)), ((0.60, 0.50, 0.31), (0.90, 0.79, 0.55))],
    "giesta": [((0.27, 0.29, 0.13), (0.42, 0.44, 0.20)), ((0.30, 0.31, 0.14), (0.47, 0.47, 0.23))],
    "urze": [((0.27, 0.26, 0.13), (0.43, 0.41, 0.21)), ((0.31, 0.27, 0.15), (0.48, 0.41, 0.24)), ((0.25, 0.27, 0.12), (0.39, 0.41, 0.18))],
    "longe": [((0.26, 0.26, 0.13), (0.41, 0.40, 0.20)), ((0.30, 0.27, 0.15), (0.46, 0.41, 0.23)), ((0.24, 0.27, 0.12), (0.38, 0.41, 0.18))],
    "feto": [((0.24, 0.31, 0.11), (0.42, 0.50, 0.19))],
    "copa": [((0.21, 0.25, 0.13), (0.33, 0.38, 0.20)), ((0.23, 0.25, 0.14), (0.36, 0.38, 0.22)), ((0.19, 0.23, 0.13), (0.30, 0.34, 0.20))],
    "copa_perto": [((0.21, 0.26, 0.12), (0.36, 0.42, 0.20))],
}


def modelos(MATS):
    """{tipo: [malha, ...]} com 1 m de altura cada."""
    r = np.random.default_rng(77)
    out = {}
    for tipo, cores in TIPOS.items():
        out[tipo] = []
        for i, (cor, ponta) in enumerate(cores):
            for j in range({"feto": 3, "copa_perto": 1}.get(tipo, 2)):
                if tipo == "erva":
                    g = vassoura(r, 26, 0.34, 0.62, cor, ponta, 0.030, 0.25, 0.45)
                elif tipo == "giesta":
                    g = vassoura(r, 190, 0.24, 0.62, cor, ponta, 0.020, 0.0, 0.55)
                elif tipo == "feto":
                    g = vassoura(r, 70, 0.26, 1.05, cor, ponta, 0.085, 0.45, 0.6)
                elif tipo == "urze":
                    g = arbusto(r, 170, cor, ponta, raminho=0.20, largo=0.032, lobos=3)
                elif tipo == "copa":
                    g = copa(r, cor, ponta)
                elif tipo == "copa_perto":
                    g = copa(r, cor, ponta, n=1500, lobos=11, folha=0.095, tronco=0.26)
                else:
                    g = arbusto(r, 34, cor, ponta, raminho=0.30, largo=0.12, lobos=3, sub=1)
                out[tipo].append(_malha(f"planta_{tipo}_{i}{j}", *g, MATS["folhagem"]))
    return out


def plantar(nome, pontos, malhas, chao, pai, semente, afunda=0.05, inclina=0.07):
    """pontos: [(x, y, altura, largura relativa)]. Uma cópia da malha por ponto."""
    import bpy
    r = np.random.default_rng(semente)
    n = 0
    for i, (x, y, h, l_) in enumerate(pontos):
        z = min(chao(x + a, y + b) for a, b in ((0, 0), (0.25 * h * l_, 0), (-0.25 * h * l_, 0), (0, 0.25 * h * l_), (0, -0.25 * h * l_)))
        me = malhas[int(r.integers(len(malhas)))]
        ob = bpy.data.objects.new(f"{nome}_{i}", me)
        ob.location = (x, y, z - afunda * h)
        ob.rotation_euler = (r.normal(0, inclina), r.normal(0, inclina), r.uniform(0, 2 * math.pi))
        q = r.uniform(0.88, 1.14)
        ob.scale = (h * l_ * q, h * l_ / q, h)
        bpy.context.scene.collection.objects.link(ob)
        ob.parent = pai
        n += len(me.polygons)
    return n


def arvores(nome, lista, malhas, pai, semente):
    """lista: {x, y, z, h, raio} do LiDAR. As copas dos modelos têm 1 m de raio e as árvores 1 m de altura."""
    import bpy
    r = np.random.default_rng(semente)
    n = 0
    for i, a in enumerate(lista):
        me = malhas[int(r.integers(len(malhas)))]
        ob = bpy.data.objects.new(f"{nome}_{i}", me)
        ob.location = (a["x"], a["y"], a["z"] - 0.05)
        ob.rotation_euler = (0, 0, r.uniform(0, 2 * math.pi))
        ob.scale = (a["raio"], a["raio"], a["h"])
        bpy.context.scene.collection.objects.link(ob)
        ob.parent = pai
        n += len(me.polygons)
    return n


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
