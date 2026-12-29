"""Valença: há bicos, lâminas ou faces de terra a pique à vista? (volta 2, G16 e G21)

    python pipeline/maquetas/valenca/verificar_agulhas.py [GLB sem Draco] [--json lista.json]

Só contam as faces do chão QUE SE VEEM: a tira escondida na grossura das capas e dos muros não conta (dela não
se chega ao céu em nenhuma de 40 direções). Três provas:
  1. pique: faces de terra com mais de 60° (fora dos rasgos, cujas paredes são muros de pedra);
  2. agulha: triângulos com altura > 0,5 m e base < 0,6 m, com mais de 45° e a mais de 25° do chão à volta;
  3. bico: vértices do chão > 0,3 m acima de todos os vizinhos da malha, a menos de 4 m de uma obra.
E, para as escarpas, raios horizontais de fora para dentro a 35, 60 e 85 % da altura de cada pano: quantos batem primeiro no chão,
e desses quantos têm a face do pano logo atrás (terra a tapar a pedra). Os outros passam por cima da capa e batem no parapeito de terra,
que faz parte do pano (`topo` é a crista da terra): são a maioria e não são erro.
Sai com código 1 se as três primeiras não derem zero."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from verificar_chao import AQUI, ler

LIN = int(sys.argv[sys.argv.index("--linhas") + 1]) if "--linhas" in sys.argv else 25
OBRA = ("Escarpas", "Cunhais", "Porta", "Calcada_", "Ponte_", "Casamatas", "Guarita", "Canhoneiras", "Caminho_coberto")


def grupos(P, r=1.2):
    """Junta achados a menos de r metros: devolve o rótulo de cada um."""
    pr = cKDTree(P).query_pairs(r, output_type="ndarray")
    return connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(P), len(P))), directed=False)[1]


def ve_ceu(malha, T, n, minimo=3):
    """A face vê-se se, pelo lado de fora, de quatro pontos dela se chega ao céu (40 direções acima de 5°) pelo menos `minimo`
    vezes sem bater em nada; menos do que isso é uma fenda por onde não se vê."""
    q_ = np.arange(40) + 0.5
    ez = 0.09 + 0.90 * q_ / 40
    ceu = np.column_stack([np.sqrt(1 - ez ** 2) * np.cos(q_ * 2.39996), np.sqrt(1 - ez ** 2) * np.sin(q_ * 2.39996), ez])
    d = n * np.where(n[:, 2:] < 0, -1, 1)
    v = np.zeros(len(T), int)
    for w in ((1 / 3, 1 / 3, 1 / 3), (.7, .15, .15), (.15, .7, .15), (.15, .15, .7)):
        q = np.einsum("j,ijk->ik", w, T)
        f, c = np.nonzero(d @ ceu.T > 0.1)
        bate = malha.ray.intersects_any(q[f] + d[f] * 0.01, ceu[c])
        v += np.bincount(f[~bate], minlength=len(T))
    return v >= minimo


def main():
    import trimesh
    a = [x for x in sys.argv[1:] if not x.startswith("--") and not x.isdigit()]
    saida = a.pop() if "--json" in sys.argv else None
    todas = [p for p in ler(a[0] if a else AQUI / "saida" / "valenca-bruto.glb") if not p[0].startswith("arvores_")]
    chao = [p for p in todas if p[0].startswith("Chao_")]
    obra = [p for p in todas if p[0].startswith(OBRA)]
    junta = lambda ps: trimesh.Trimesh(np.vstack([p[1] for p in ps]), np.vstack([p[2] + k for p, k in zip(ps, np.cumsum([0] + [len(p[1]) for p in ps]))]), process=False)  # noqa: E731
    mo, mt = junta(obra), junta(todas)
    mc = junta(chao)
    # soldar os vértices do chão (o GLB parte-os por normal e por UV)
    _, i, inv = np.unique(np.round(mc.vertices * 250).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    V, F = mc.vertices[i], inv.ravel()[mc.faces]
    T = V[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    ar = np.linalg.norm(n, axis=1)
    ok = ar > 1e-5
    F, T, n, ar = F[ok], T[ok], n[ok] / ar[ok][:, None], ar[ok]
    alt = np.ptp(T[:, :, 2], axis=1)
    arestas = np.linalg.norm(T - np.roll(T, -1, 1), axis=2)
    base = ar / np.maximum(arestas.max(1), 1e-9)                     # largura mais curta do triângulo
    base = np.minimum(base, arestas.min(1))
    sobra = np.degrees(np.arccos(np.clip(np.abs(n[:, 2]), 0, 1)))
    perto = cKDTree(np.vstack([p[1] for p in obra]))

    a_vista = lambda k: k[ve_ceu(mt, T[k], n[k])] if len(k) else k  # noqa: E731
    res = {}
    res["pique"] = a_vista(np.nonzero((sobra > 60) & (alt > 0.12))[0])
    # uma agulha destoa do que a rodeia: a normal dela desvia-se mais de 25° da média do chão a menos de 1,5 m (um triângulo
    # estreito num talude liso não é agulha)
    c_ = T.mean(1)
    k = np.nonzero((alt > 0.5) & (base < 0.6) & (sobra > 45))[0]
    arv, up = cKDTree(c_), n * np.where(n[:, 2:] < 0, -1, 1)
    desv = np.array([np.degrees(np.arccos(np.clip(up[i] @ (s_ := (up[j] * ar[j][:, None]).sum(0)) / np.linalg.norm(s_), -1, 1))) for i, j in zip(k, arv.query_ball_point(c_[k], 1.5))])
    res["agulha"] = a_vista(k[desv > 25] if len(k) else k)
    # bicos
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    E = np.concatenate([E, E[:, ::-1]])
    viz = np.full(len(V), -np.inf)
    np.maximum.at(viz, E[:, 0], V[E[:, 1], 2])
    b = np.nonzero(np.isfinite(viz) & (V[:, 2] - viz > 0.3))[0]
    b = b[perto.query(V[b])[0] < 4.0] if len(b) else b
    if len(b):
        b = np.array([j for j in b if len(a_vista(np.nonzero((F == j).any(1))[0]))], int)
    lista, normais = {}, []
    for c, k in res.items():
        P = T[k].mean(1) if len(k) else np.zeros((0, 3))
        lista[c] = []
        if len(k):
            g = grupos(P)
            for j in np.argsort(-np.bincount(g, ar[k] / 2)):
                m = g == j
                lista[c].append([round(float(v), 2) for v in (*P[m].mean(0), (ar[k][m] / 2).sum(), alt[k][m].max(), sobra[k][m].max())] + [int(m.sum())])
                normais.append((c, *T[k][m].mean((0, 1)), *(n[k][m] * np.where(n[k][m][:, 2:] < 0, -1, 1) * ar[k][m][:, None]).sum(0)))
    lista["bico"] = [[round(float(v), 2) for v in (*V[j], V[j, 2] - viz[j])] for j in b]
    for c, v in lista.items():
        print(f"{c}: {len(v)} sítios" + (f" ({len(res[c])} faces)" if c in res else ""))
        for x in v[:LIN]:
            print("   ", x)
    # raios de fora para dentro
    tot, terra, tapa = 0, [], []
    pedra = np.array([p[0].startswith("Escarpas") for p in obra])[np.concatenate([np.full(len(p[2]), i) for i, p in enumerate(obra)])]
    nomes = np.concatenate([np.full(len(p[2]), p[0].startswith("Chao_")) for p in todas])
    for e in json.loads((AQUI / "saida" / "panos.json").read_text()):
        L, tp, pe = (np.array(e[k], float) for k in ("linha", "topo", "pe"))
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))])
        ss = np.arange(0.75, s[-1] - 0.5, 0.75)
        q = np.column_stack([np.interp(ss, s, L[:, 0]), np.interp(ss, s, L[:, 1])])
        i = np.clip(np.searchsorted(s, ss) - 1, 0, len(L) - 2)
        t = (L[i + 1] - L[i]) / np.linalg.norm(L[i + 1] - L[i], axis=1)[:, None]
        nr = np.column_stack([t[:, 1], -t[:, 0]])
        for f in (0.35, 0.60, 0.85):
            z = np.interp(ss, s, pe) + f * (np.interp(ss, s, tp) - np.interp(ss, s, pe))
            o = np.column_stack([q + nr * 3.0, z])
            h = mt.ray.intersects_first(o, np.column_stack([-nr, np.zeros(len(q))]))
            c = (h >= 0) & nomes[np.maximum(h, 0)]
            tot += len(q)
            j = np.nonzero(c)[0]
            if len(j):
                loc, r, tr = mo.ray.intersects_location(o[j], np.column_stack([-nr[j], np.zeros(len(j))]), multiple_hits=False)
                bom = pedra[tr] & (np.linalg.norm(loc - o[j[r]], axis=1) < 4.2)
                tapa += [[e["id"], f, *np.round(o[x], 1).tolist()] for x in j[r[bom]]]
            terra += [[e["id"], f, *np.round(o[j], 1).tolist()] for j in np.nonzero(c)[0]]
    print(f"raios de fora: {len(terra)} de {tot} batem primeiro em terra:", {k: sum(x[0] == k for x in terra) for k in sorted({x[0] for x in terra})})
    print(f"  dos quais com a face tapada pela terra: {len(tapa)}", {k: sum(x[0] == k for x in tapa) for k in sorted({x[0] for x in tapa})})
    lista["raios_terra"], lista["face_tapada"] = terra, tapa
    lista["normais"] = [[c, *map(float, v)] for c, *v in normais]
    if saida:
        Path(saida).write_text(json.dumps(lista))
    return int(any(lista[c] for c in ("pique", "agulha", "bico")))


if __name__ == "__main__":
    sys.exit(main())
