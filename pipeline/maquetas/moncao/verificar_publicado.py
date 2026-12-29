"""Monção: o GLB publicado (Draco, posições em grelha de 1,4 cm) é o mesmo que o bruto?

    npx -y @gltf-transform/cli@4.2.1 copy public/maquetas/moncao/moncao.glb /tmp/publicado.glb
    python pipeline/maquetas/moncao/verificar_publicado.py /tmp/publicado.glb

O tecnico.py separa as peças pelos vértices partilhados. No GLB descodificado os vértices repetidos das costuras trazem
normais e UV arredondadas de outra maneira, o trimesh já não os junta, e cada copa parte-se em bocados que ele toma por
árvores no ar. Aqui comparam-se as malhas peça a peça (faces, materiais, desvio das posições) e corre-se o mesmo técnico
nos dois ficheiros com os vértices soldados só pela posição. Sai com código 1 se o publicado tiver um defeito a mais.
"""
import collections
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1] / "sistema"))
import tecnico  # noqa: E402
import trimesh  # noqa: E402

GRELHA = 0.0143          # 936 m em 16 bits


def soldado(caminho):
    """tecnico.carregar com os vértices juntos pela posição e sem as agulhas mais finas do que a grelha."""
    s, partes = CARREGAR(caminho)
    out = collections.defaultdict(list)
    for nd, v in partes.items():
        for nome, m in v:
            k = trimesh.Trimesh(m.vertices, m.faces, vertex_normals=m.vertex_normals, process=False)
            n = k.vertex_normals[k.faces].mean(1)
            lado = np.linalg.norm(k.triangles - np.roll(k.triangles, 1, 1), axis=2).max(1)
            fina = 2 * k.area_faces / np.maximum(lado, 1e-9) < 2 * GRELHA
            VIRADAS[str(caminho)] += float(k.area_faces[(np.einsum("ij,ij->i", n, k.face_normals) < -0.3) & ~fina].sum())
            g = trimesh.Trimesh(m.vertices, m.faces, process=False)
            g.merge_vertices(digits_vertex=3)
            out[nd].append((nome, g))
    return s, out


CARREGAR, VIRADAS = tecnico.carregar, collections.Counter()


def main(pub):
    bruto = AQUI / "saida" / "moncao-bruto.glb"
    a, b = (CARREGAR(f)[1] for f in (bruto, pub))
    f = lambda p: {k: sum(len(m.faces) for _, m in v) for k, v in p.items()}
    desvio = max(cKDTree(np.vstack([m.vertices for _, m in a[k]])).query(np.vstack([m.vertices for _, m in b[k]]))[0].max() for k in a)
    print(f"peças iguais: {f(a) == f(b)} ({len(a)} e {len(b)}; {sum(f(b).values())} faces); maior desvio de posição {desvio * 100:.1f} cm")
    tecnico.carregar = soldado
    res, EX = {}, {}
    for nome, g in (("bruto", bruto), ("publicado", pub)):
        r = tecnico.analisar(g)
        EX[nome] = r["arvores"]["ex_flutuar"]
        r["normais_invertidas"] = VIRADAS[str(g)]
        res[nome] = {"arvores": r["arvores"]["n"], "a_flutuar": r["arvores"]["a_flutuar_>0.5m"], "a_atravessar": r["arvores"]["a_atravessar_obra"], "obra_a_flutuar": r["obra_a_flutuar"],
                     "obra_enterrada": r["obra_enterrada"], "zfighting": len(r["zfighting"]), "fora_da_peana": r["fora_da_peana"], "m2_virados": round(r["normais_invertidas"], 1)}
        print(nome, res[nome], r["arvores"]["ex_flutuar"], r["arvores"]["ex_atravessar"], r["ex_obra_enterrada"])
    # uma copa que a grelha do Draco despegou do seu tronco não é uma árvore no ar: conta-se só se não houver, por baixo dela,
    # um tronco a chegar à mesma cota (±2 cm) que tem no bruto, onde assenta no chão
    pe = lambda p, x, z: min((float(m.vertices[k, 1].min()) for n, v in p.items() if "tronco" in n for _, m in v
                              if (k := np.hypot(m.vertices[:, 0] - x, m.vertices[:, 2] - z) < 3.0).any()), default=np.inf)
    soltas = [e for e in EX["publicado"] if abs(pe(a, *e[:2]) - pe(b, *e[:2])) < 0.02]
    if res["bruto"]["a_flutuar"] == 0 and len(EX["publicado"]) == res["publicado"]["a_flutuar"]:
        res["publicado"]["a_flutuar"] -= len(soltas)
        print("copas despegadas do tronco pela grelha, com o tronco no chão:", [tuple(map(float, e)) for e in soltas])
    mau = [k for k, v in res["publicado"].items() if k != "arvores" and v > res["bruto"][k] + (0.5 if k == "m2_virados" else 0)]
    print("a mais no publicado:", mau or "nada")
    return int(f(a) != f(b) or desvio > GRELHA or bool(mau))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
