"""Peniche: o chão tem buracos? Raios verticais numa grelha de 0,25 m, dentro da base redonda.

    python pipeline/maquetas/peniche/verificar_chao.py [GLB sem Draco] [--planta mapa.png]

Um raio que bate primeiro na saia ou no fundo da base, ou que não bate em nada, é um buraco no chão. O mar também conta:
uma mancha de água sem ligação à água do LiDAR (o mar, o porto, o fosso da ponte e o túnel) vê-se por um buraco da rocha
ou do pátio. Sai com código 1 se houver algum. O construir.py usa a mesma medida (`primeiro`) para remendar a rocha.
"""
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
CENTRO, RAIO, PASSO, NIVEL = (-22.0, -6.0), 190.0, 0.25, 0.4      # os de pecas/base.py
NADA, BASE, MAR, CHAO = 0, 1, 2, 3
TIPOS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
NUM = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}


def grelha(passo=PASSO):
    n = int(RAIO / passo)
    e = (np.arange(-n, n) + 0.5) * passo + 0.013           # fora das arestas alinhadas
    X, Y = np.meshgrid(CENTRO[0] + e, CENTRO[1] + e)
    return X, Y, np.hypot(X - CENTRO[0], Y - CENTRO[1]) < RAIO - 0.6


def ler(glb):
    """[(classe, V (este, norte, cota), F)] de um GLB sem Draco."""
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
        for p in j["meshes"][nd["mesh"]]["primitives"]:
            V = acc(p["attributes"]["POSITION"]).astype(float)
            assert not {"rotation", "scale", "matrix"} & set(nd), nd["name"]
            V = V + np.array(nd.get("translation", (0, 0, 0)))
            nome = nd["name"]
            out.append((BASE if nome == "Base" else MAR if nome == "Terreno_mar" else CHAO, np.column_stack([V[:, 0], -V[:, 2], V[:, 1]]), acc(p["indices"]).reshape(-1, 3).astype(np.int64)))
    return out


def primeiro(pecas, X, Y, dentro, cotas=False):
    """Classe da primeira superfície que cada raio vertical encontra (as duas faces de cada triângulo contam); com `cotas`,
    também a altura a que lhe toca."""
    import trimesh
    Vs, Fs, C, n = [], [], [], 0
    for c, V, F in pecas:
        Vs.append(V), Fs.append(F + n), C.append(np.full(len(F), c, np.uint8))
        n += len(V)
    m = trimesh.Trimesh(np.vstack(Vs), np.vstack(Fs), process=False)
    C = np.concatenate(C)
    o = np.column_stack([X[dentro], Y[dentro], np.full(dentro.sum(), 90.0)])
    t = m.ray.intersects_first(o, np.tile([0.0, 0.0, -1.0], (len(o), 1)))
    R = np.full(X.shape, 255, np.uint8)
    R[dentro] = np.where(t >= 0, C[t], NADA)
    if not cotas:
        return R
    p, q = m.triangles_center[t], m.face_normals[t]
    z = p[:, 2] - ((o[:, :2] - p[:, :2]) * q[:, :2]).sum(1) / np.where(np.abs(q[:, 2]) < 1e-3, 1e-3, q[:, 2])
    H = np.full(X.shape, -99.0)
    zs = m.triangles[t][:, :, 2]
    H[dentro] = np.where(t >= 0, np.clip(z, zs.min(1), zs.max(1)), -99.0)
    return R, H


def buracos(R, X, Y):
    """Máscara dos buracos: base ou vazio à vista, e poças de mar sem ligação à água do LiDAR."""
    L = np.load(AQUI / "dados" / "lidar.npz")
    p = float(L["passo"])
    mdt = L["mdt"] / 100.0 + float(L["base"])
    r = np.clip(np.round((Y + float(L["meioy"])) / p).astype(int), 0, mdt.shape[0] - 1)
    c = np.clip(np.round((X + float(L["meiox"])) / p).astype(int), 0, mdt.shape[1] - 1)
    mar = R == MAR
    lab, n = ndi.label(mar, np.ones((3, 3)))
    molhado = np.bincount(lab[mar & (mdt[r, c] < NIVEL + 0.1)], minlength=n + 1) > 0
    molhado[0] = False
    return (R == BASE) | (R == NADA) | (mar & ~molhado[lab])


def main():
    t0 = time.time()
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    planta = a.pop() if "--planta" in sys.argv else None
    X, Y, dentro = grelha()
    R = primeiro(ler(a[0] if a else AQUI / "saida" / "peniche-bruto.glb"), X, Y, dentro)
    B = buracos(R, X, Y)
    lab, n = ndi.label(B, np.ones((3, 3)))
    print(f"{int(dentro.sum())} raios, {int(B.sum())} em buracos ({B.sum() * PASSO ** 2:.1f} m2), {n} manchas; {time.time() - t0:.0f} s")
    ar = np.bincount(lab.ravel())[1:]
    for k in np.argsort(-ar)[:40]:
        q = lab == k + 1
        print(f"  {ar[k] * PASSO ** 2:6.2f} m2  x {X[q].min():.1f}..{X[q].max():.1f}  z {-Y[q].max():.1f}..{-Y[q].min():.1f}  mar {int((R[q] == MAR).sum())}")
    if planta:
        from PIL import Image
        im = np.array([[0, 0, 0], [90, 60, 40], [70, 110, 150], [200, 195, 185]], np.uint8)[np.minimum(R, 3)]
        im[R == 255] = 0
        im[ndi.binary_dilation(B, iterations=1)] = (255, 0, 0)
        Image.fromarray(im[::-1]).save(planta)
    return int(bool(B.sum()))


if __name__ == "__main__":
    sys.exit(main())
