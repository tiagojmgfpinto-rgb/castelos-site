"""Verificação do GLB para outros motores (Unreal, Unity): lê o GLB bruto (sem Draco) e conta, por objeto, triângulos,
arestas abertas, arestas com mais de duas faces, faces degeneradas, vizinhas com sentidos contrários e cascas fechadas viradas
do avesso (volume negativo); lista os materiais e os que são iguais entre si, as imagens, a escala e os eixos.

    python pipeline/maquetas/lindoso/motores.py [ficheiro.glb] [--json saida.json]
"""
import collections
import json
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

TIPO = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NUM = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def ler(caminho):
    b = Path(caminho).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    g = json.loads(b[20:20 + n])
    return g, b[20 + n + 8:]


def acessor(g, bi, i):
    a = g["accessors"][i]
    v = g["bufferViews"][a["bufferView"]]
    t, k = np.dtype(TIPO[a["componentType"]]), NUM[a["type"]]
    o, passo = v.get("byteOffset", 0) + a.get("byteOffset", 0), v.get("byteStride", t.itemsize * k)
    r = np.frombuffer(bi, np.uint8, count=passo * (a["count"] - 1) + t.itemsize * k, offset=o)
    ix = (np.arange(a["count"])[:, None] * passo + np.arange(t.itemsize * k)).ravel()
    return r[ix].tobytes() and np.frombuffer(r[ix].tobytes(), t).reshape(-1, k)


def analisar(caminho):
    g, bi = ler(caminho)
    obs, usados = [], collections.Counter()
    mi, ma = np.full(3, np.inf), np.full(3, -np.inf)
    for no in g["nodes"]:
        if "mesh" not in no:
            continue
        P, F, n0, nx = [], [], 0, 0
        for pr in g["meshes"][no["mesh"]]["primitives"]:
            p = acessor(g, bi, pr["attributes"]["POSITION"]).astype(float)
            f = acessor(g, bi, pr["indices"]).reshape(-1, 3).astype(np.int64)
            N = acessor(g, bi, pr["attributes"]["NORMAL"]).astype(float) if "NORMAL" in pr["attributes"] else None
            if N is not None:                                 # normais dos vértices contra o sentido da face
                nf = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
                ar = np.linalg.norm(nf, axis=1)
                nx += int((((nf * N[f].mean(1)).sum(1) < -0.2 * ar) & (ar > 1e-6)).sum())
            usados[g["materials"][pr["material"]]["name"]] += len(f)
            P.append(p)
            F.append(f + n0)
            n0 += len(p)
        P, F = np.vstack(P), np.vstack(F)
        mi, ma = np.minimum(mi, P.min(0)), np.maximum(ma, P.max(0))
        _, inv = np.unique(np.round(P, 4), axis=0, return_inverse=True)
        f = inv.reshape(-1)[F]
        deg = (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 2] == f[:, 0])
        f = f[~deg]
        E = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        lado = np.where(E[:, 0] < E[:, 1], 1, -1)
        u, ie, n = np.unique(np.sort(E, 1), axis=0, return_inverse=True, return_counts=True)
        soma = np.bincount(ie.ravel(), weights=lado)
        # cascas: componentes ligadas por vértices; volume com sinal das que são fechadas
        nv = f.max() + 1 if len(f) else 1
        _, comp = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), shape=(nv, nv)), directed=False)
        cf = comp[f[:, 0]] if len(f) else np.zeros(0, int)
        Q = np.zeros((nv, 3))
        Q[inv.reshape(-1)] = P
        cen = np.zeros((comp.max() + 1, 3))
        np.add.at(cen, comp, Q)
        cen /= np.maximum(np.bincount(comp), 1)[:, None]
        T = Q[f] - cen[cf][:, None]
        vol = np.bincount(cf, weights=np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])) / 6, minlength=comp.max() + 1)
        ab = np.bincount(comp[u[n == 1][:, 0]], minlength=comp.max() + 1) if (n == 1).any() else np.zeros(comp.max() + 1)
        tem = np.bincount(cf, minlength=comp.max() + 1) > 0
        obs.append({"objeto": no["name"], "triangulos": len(F), "arestas_abertas": int((n == 1).sum()), "arestas_mais_de_2_faces": int((n > 2).sum()),
                    "sentidos_contrarios": int(((n == 2) & (soma != 0)).sum()), "degenerados": int(deg.sum()), "normais_contra_a_face": nx,
                    "cascas": int(tem.sum()), "cascas_fechadas": int((tem & (ab == 0)).sum()), "do_avesso": int((tem & (ab == 0) & (vol < -1e-6)).sum())})
    nomes = [m["name"] for m in g.get("materials", [])]
    chave = collections.defaultdict(list)
    for m in g.get("materials", []):
        chave[json.dumps({k: v for k, v in m.items() if k != "name"}, sort_keys=True)].append(m["name"])
    trs = [no["name"] for no in g["nodes"] if any(k in no for k in ("scale", "rotation", "matrix", "translation"))]
    return {"ficheiro": str(caminho), "triangulos": sum(o["triangulos"] for o in obs), "objetos": obs, "materiais": len(nomes),
            "materiais_nomes": sorted(nomes), "materiais_iguais": [v for v in chave.values() if len(v) > 1],
            "nomes_com_sufixo": [n for n in nomes if n[-4:-3] == "." and n[-3:].isdigit()], "extensoes": g.get("extensionsUsed", []),
            "imagens": dict(collections.Counter(i.get("mimeType", "?") for i in g.get("images", []))),
            "caixa_m": [mi.round(2).tolist(), ma.round(2).tolist()], "nos_com_transformacao": trs,
            "asset": g["asset"], "triangulos_por_material": dict(usados.most_common())}


if __name__ == "__main__":
    arg = [a for a in sys.argv[1:] if not a.startswith("--")]
    d = analisar(arg[0] if arg else Path(__file__).resolve().parent / "saida" / "lindoso-bruto.glb")
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(d, ensure_ascii=False, indent=1))
    cab = ["triangulos", "arestas_abertas", "arestas_mais_de_2_faces", "sentidos_contrarios", "degenerados", "normais_contra_a_face", "cascas", "cascas_fechadas", "do_avesso"]
    print("objeto".ljust(28), *[c[:12].rjust(13) for c in cab])
    for o in sorted(d["objetos"], key=lambda o: -o["triangulos"]):
        print(o["objeto"][:28].ljust(28), *[str(o[c]).rjust(13) for c in cab])
    print({k: v for k, v in d.items() if k not in ("objetos", "triangulos_por_material", "materiais_nomes")})
