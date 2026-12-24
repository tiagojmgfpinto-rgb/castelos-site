"""Monção: o chão tem buracos? Raios verticais numa grelha de 0,5 m, dentro da base redonda (modelo: Almeida).

    python pipeline/maquetas/moncao/verificar_chao.py [GLB sem Draco] [--planta mapa.png]

Um raio que bate primeiro na saia ou no fundo da base, ou que não bate em nada, é um buraco. Mede-se a base inteira e, à
parte, a faixa de 4 m dos dois lados das muralhas, socalcos, portas e ponte (condição G18). Conta também os raios que batem
nas costas do chão ou de uma parede (vê-se por baixo de uma peça) e percorre o eixo dos túneis das portas a 1,2 m do chão
(G12). Mede ainda o chão por cima dos muros (G18): dez pontos por metro quadrado no topo das capas, dos socalcos e da
segunda linha, e o chão não pode estar mais de 0,03 m acima de nenhum. Sai com código 1 se houver buracos, um túnel tapado ou
chão por cima de um muro.
"""
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
CENTRO, RAIO, PASSO, FAIXA = (-45.0, 0.0), 465.0, 0.5, 4.0
PERTO = ("Escarpas", "Socalcos", "Cunhais", "Porta_", "Galeria", "Ponte_", "Paiol")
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
        passo, t = v.get("byteStride", 0), NUM[a["componentType"]]
        o = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        if passo > k * np.dtype(t).itemsize:            # atributos entrelaçados (GLB descodificado pelo gltf-transform)
            q = np.frombuffer(bin_, np.uint8, passo * (a["count"] - 1) + k * np.dtype(t).itemsize, o)
            i = np.arange(a["count"])[:, None] * passo + np.arange(k * np.dtype(t).itemsize)
            return q[i].copy().view(t).reshape(-1, k)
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


TOPOS = ("capa_parapeito", "socalco_capa", "terrapleno", "alvenaria_segunda", "alvenaria_rosal", "alvenaria_norte")
ACIMA = 0.03
# sítios onde o chão está por cima de um topo de propósito: a ponta de um muro baixo entra na base de um muro mais alto e fica
# debaixo do terrapleno que esse segura. Não se vê; o traçado e as cotas são os medidos. (x, y, raio, razão)
JUSTIFICADOS = [
    (89.5, 134.0, 4.5, "NE: a ponta poente entra debaixo da encosta da frente N, 10 m mais alta"),
    (123.0, 78.6, 2.5, "NE: a ponta nascente entra na frente N"),
    (276.0, 58.5, 3.0, "Eb e E: canto comum das duas obras, a de trás 6 m mais alta"),
    (72.0, -203.5, 4.5, "St: o parapeito largo da obra baixa entra na base do baluarte S"),
    (-148.0, 201.2, 1.5, "EsN: o esporão morre no pé da frente N"),
]


def topos(glb, chao):
    """Chão por cima dos muros: (pontos medidos, [(excesso, x, y, cota do muro, material)] acima de ACIMA)."""
    import trimesh
    b = Path(glb).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + n])
    mat = [j["materials"][p["material"]]["name"] for nd in j["nodes"] if "mesh" in nd for p in j["meshes"][nd["mesh"]]["primitives"]]
    r = np.random.default_rng(18)
    Q, M = [], []
    for (nome, V, F), k in zip(ler(glb), mat):
        if nome not in ("Escarpas", "Socalcos", "Muro_curvo_Salvaterra") or not k.startswith(TOPOS):
            continue
        t = V[F]
        nn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        a = np.linalg.norm(nn, axis=1)
        f = (nn[:, 2] > 0.97 * a) & (a > 1e-6)              # só o plano de cima; o chanfro de trás pode ter terra
        t, a = t[f], a[f] / 2
        if not len(t):
            continue
        i = r.choice(len(t), int(a.sum() * 10) + 1, p=a / a.sum())
        u, v = r.random((2, len(i)))
        u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
        Q.append(t[i, 0] + (t[i, 1] - t[i, 0]) * u[:, None] + (t[i, 2] - t[i, 0]) * v[:, None])
        M += [k] * len(i)
    Q = np.vstack(Q)
    no = np.cumsum([0] + [len(p[1]) for p in chao])
    m = trimesh.Trimesh(np.vstack([p[1] for p in chao]), np.vstack([p[2] + k for p, k in zip(chao, no)]), process=False)
    o = np.column_stack([Q[:, :2], np.full(len(Q), 1200.0)])
    loc, ir, _ = m.ray.intersects_location(o, np.tile([0.0, 0.0, -1.0], (len(o), 1)), multiple_hits=False)
    e = np.full(len(Q), -99.0)
    e[ir] = loc[:, 2] - Q[ir, 2]
    return len(Q), [(float(e[i]), *Q[i].tolist(), M[i]) for i in np.argsort(-e) if e[i] > ACIMA]


def main():
    import trimesh
    t0 = time.time()
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    planta = a.pop() if "--planta" in sys.argv else None
    pecas = [p for p in ler(a[0] if a else AQUI / "saida" / "moncao-bruto.glb") if p[0] != "Vegetacao"]
    nomes = [p[0] for p in pecas]
    n = np.cumsum([0] + [len(p[1]) for p in pecas])
    C = np.concatenate([np.full(len(p[2]), i, np.int16) for i, p in enumerate(pecas)])
    m = trimesh.Trimesh(np.vstack([p[1] for p in pecas]), np.vstack([p[2] + k for p, k in zip(pecas, n)]), process=False)
    q = int(RAIO / PASSO)
    e = (np.arange(-q, q) + 0.5) * PASSO + 0.013           # fora das arestas alinhadas
    X, Y = np.meshgrid(e + CENTRO[0], e + CENTRO[1])
    dentro = np.hypot(X - CENTRO[0], Y - CENTRO[1]) < RAIO - 1.0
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
    glb = a[0] if a else AQUI / "saida" / "moncao-bruto.glb"
    nt, acima = topos(glb, [p for p in pecas if p[0].startswith(("Chao_", "Terreno"))])
    todos = acima
    acima = [d for d in todos if all(np.hypot(d[1] - x, d[2] - y) > r for x, y, r, _ in JUSTIFICADOS)]
    print(f"topos dos muros: {nt} pontos, {len(acima)} com chão mais de {ACIMA} m acima; fora esses, {len(todos) - len(acima)} justificados:")
    for x, y, r, porque in JUSTIFICADOS:
        print(f"  ({x}; {y}): {sum(np.hypot(d[1] - x, d[2] - y) <= r for d in todos)} pontos. {porque}")
    vistos = []
    for d in acima:                                        # um exemplo por cada 6 m
        if all(np.hypot(d[1] - v[1], d[2] - v[2]) > 6 for v in vistos):
            vistos.append(d)
            k = sum(np.hypot(d[1] - v[1], d[2] - v[2]) <= 6 for v in acima)
            print(f"  +{d[0]:.2f} m  x {d[1]:.1f}  y {d[2]:.1f}  topo {d[3]:.2f}  {d[4]}  ({k} pontos)")
    mau = 0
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
    return int(bool(B.sum()) or mau > 0 or bool(acima))


if __name__ == "__main__":
    sys.exit(main())
