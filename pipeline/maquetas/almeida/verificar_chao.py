"""Almeida: o chão tem buracos? Raios verticais numa grelha de 0,5 m, dentro da base redonda (modelo: Peniche).

    python pipeline/maquetas/almeida/verificar_chao.py [GLB sem Draco] [--planta mapa.png]

Um raio que bate primeiro na saia ou no fundo da base, ou que não bate em nada, é um buraco. Mede-se a base inteira e, à
parte, a faixa de 4 m à volta das escarpas, pontes, portas, casamatas, Quartel e castelo (condição G15). Conta também os
raios que batem nas costas do chão ou de uma parede (vê-se por baixo de uma peça) e percorre o eixo dos túneis das portas a
1,2 m do chão (G08). Sai com código 1 se houver buracos ou um túnel tapado.
"""
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
RAIO, PASSO, FAIXA = 466.0, 0.5, 4.0
PERTO = ("Escarpas", "Pontes_", "Porta_", "Sa_", "Casamatas", "Quartel", "Castelo", "Canhoneiras", "Cunhais")
TIPOS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
NUM = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}


def ler(glb):
    """[(nome, V (este, norte, cota), F)] de um GLB sem Draco."""
    b = Path(glb).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    j, bin_ = json.loads(b[20:20 + n]), b[28 + n:]

    def acc(i):
        a = j["accessors"][i]
        v = j["bufferViews"][a["bufferView"]]
        k = TIPOS[a["type"]]
        return np.frombuffer(bin_, NUM[a["componentType"]], a["count"] * k, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, k)
    out = []
    for nd in j["nodes"]:
        if "mesh" not in nd:
            continue
        assert not {"rotation", "scale", "matrix"} & set(nd), nd["name"]
        for p in j["meshes"][nd["mesh"]]["primitives"]:
            V = acc(p["attributes"]["POSITION"]).astype(float) + np.array(nd.get("translation", (0, 0, 0)))
            out.append((nd["name"], np.column_stack([V[:, 0], -V[:, 2], V[:, 1]]), acc(p["indices"]).reshape(-1, 3).astype(np.int64)))
    return out


def main():
    import trimesh
    t0 = time.time()
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    planta = a.pop() if "--planta" in sys.argv else None
    pecas = [p for p in ler(a[0] if a else AQUI / "saida" / "almeida-bruto.glb") if p[0] != "Vegetacao"]
    nomes = [p[0] for p in pecas]
    n = np.cumsum([0] + [len(p[1]) for p in pecas])
    C = np.concatenate([np.full(len(p[2]), i, np.int16) for i, p in enumerate(pecas)])
    m = trimesh.Trimesh(np.vstack([p[1] for p in pecas]), np.vstack([p[2] + k for p, k in zip(pecas, n)]), process=False)
    q = int(RAIO / PASSO)
    e = (np.arange(-q, q) + 0.5) * PASSO + 0.013           # fora das arestas alinhadas
    X, Y = np.meshgrid(e, e)
    dentro = np.hypot(X, Y) < RAIO - 1.0
    o = np.column_stack([X[dentro], Y[dentro], np.full(dentro.sum(), 1200.0)])
    t = np.concatenate([m.ray.intersects_first(p, np.tile([0.0, 0.0, -1.0], (len(p), 1))) for p in np.array_split(o, 8)])
    base = nomes.index("Base")
    H = np.full(X.shape, -2, np.int16)
    H[dentro] = np.where(t >= 0, C[t], -1)
    B = (H == -1) | (H == base)
    costas = np.zeros(X.shape, bool)
    costas[dentro] = (t >= 0) & (m.face_normals[t][:, 2] < -0.05)
    peca = np.isin(H, [i for i, k in enumerate(nomes) if k.startswith(PERTO)])
    perto = ndi.distance_transform_edt(~peca) * PASSO <= FAIXA
    print(f"{int(dentro.sum())} raios; {int(B.sum())} em buracos, {int((B & perto).sum())} dos {int((perto & dentro).sum())} da faixa de {FAIXA:.0f} m; {int(costas.sum())} em costas; {time.time() - t0:.0f} s")
    for rot, M in (("buraco", B), ("costas", costas)):
        lab, k = ndi.label(M, np.ones((3, 3)))
        ar = np.bincount(lab.ravel())[1:]
        for i in np.argsort(-ar)[:25 if rot == "buraco" else 5]:
            f = lab == i + 1
            print(f"  {rot} {ar[i] * PASSO ** 2:7.2f} m2  x {X[f].min():.2f}..{X[f].max():.2f}  y {Y[f].min():.2f}..{Y[f].max():.2f}  {nomes[H[f][0]]}")
    mau = 0
    # o fundo escuro da passagem de dentro de São Francisco só tem face para o fosso (material sem costas: o visor não a
    # desenha a quem vem da rua) e fica a mais de 15 m da boca (G08): tira-se antes de medir se o túnel está livre
    if "Sombra_passagem" in nomes:
        s_ = C == nomes.index("Sombra_passagem")
        c_ = m.triangles_center[s_].mean(0)
        boca = min((np.array(p) for c in json.loads((AQUI / "saida" / "passagens.json").read_text()) for p in (c[0], c[-1])),
                   key=lambda p: -float((p - c_)[:2] @ m.face_normals[s_][0][:2]) if np.hypot(*(p - c_)[:2]) < 25 else 99)
        dist = float(np.hypot(*(boca - c_)[:2]))
        print(f"  fundo escuro (face única) a {dist:.1f} m da boca do lado do fosso")
        mau += dist < 15
        m = trimesh.Trimesh(m.vertices, m.faces[~s_], process=False)
        C = C[~s_]
    for c in json.loads((AQUI / "saida" / "passagens.json").read_text()):
        c = np.array(c) + [0, 0, 1.2]
        for u, v in zip(c, c[1:]):
            d = v - u
            L = np.linalg.norm(d)
            loc, _, tr = m.ray.intersects_location([u], [d / L], multiple_hits=False)
            if len(loc) and np.linalg.norm(loc[0] - u) < L - 0.05:
                mau += 1
                print("  túnel tapado:", np.round(loc[0], 1), nomes[C[tr[0]]])
        for u, v in ((c[1], c[0]), (c[-2], c[-1])):         # para fora das duas bocas
            d = (v - u) / np.linalg.norm(v - u)
            loc, _, tr = m.ray.intersects_location([v], [d], multiple_hits=False)
            print(f"  boca {np.round(v, 1)}: livre " + (f"{np.linalg.norm(loc[0] - v):.1f} m, até {nomes[C[tr[0]]]}" if len(loc) else "sem fim"))
    if planta:
        from PIL import Image
        im = np.where(peca[..., None], [200, 195, 185], [110, 125, 90]).astype(np.uint8)
        im[~dentro] = 0
        im[costas] = (255, 160, 0)
        im[ndi.binary_dilation(B, iterations=2)] = (255, 0, 0)
        Image.fromarray(im[::-1]).save(planta)
    return int(bool(B.sum()) or mau > 0)


if __name__ == "__main__":
    sys.exit(main())
