"""Forte de São Sebastião: buracos no chão, passagem do portão e cotas contra o LiDAR.

    python pipeline/maquetas/sao-sebastiao-angra/verificar_chao.py [GLB sem Draco] [--mapa diferencas.png]

1. Raios verticais numa grelha de 0,25 m dentro da base: um raio que não bate em nada, que bate na saia ou no fundo da
   base, ou que bate no mar onde o LiDAR tem terra acima de 2 m, é um buraco.
2. Raios pelo eixo do Portão de Armas: têm de ir da ponte ao recinto sem tocar em nada.
3. Diferença entre a cota da maqueta e o MDS (só para ler; as árvores e os carros do LiDAR contam como diferença).
Sai com código 1 se 1 ou 2 falharem.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
CENTRO, RAIO, PASSO = (0.0, -20.0), 114.0, 0.25
NUM = {5123: np.uint16, 5125: np.uint32, 5126: np.float32}


def ler(glb):
    b = Path(glb).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    j, bin_ = json.loads(b[20:20 + n]), b[28 + n:]

    def acc(i, k):
        a = j["accessors"][i]
        v = j["bufferViews"][a["bufferView"]]
        return np.frombuffer(bin_, NUM[a["componentType"]], a["count"] * k, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, k)
    V, F, N, k = [], [], [], 0
    for nd in j["nodes"]:
        if "mesh" not in nd:
            continue
        for p in j["meshes"][nd["mesh"]]["primitives"]:
            v = acc(p["attributes"]["POSITION"], 3).astype(float) + np.array(nd.get("translation", (0, 0, 0)))
            f = acc(p["indices"], 1).reshape(-1, 3).astype(np.int64)
            V.append(np.column_stack([v[:, 0], -v[:, 2], v[:, 1]]))
            F.append(f + k)
            N += [nd["name"]] * len(f)
            k += len(v)
    return trimesh.Trimesh(np.vstack(V), np.vstack(F), process=False), np.array(N)


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    m, nome = ler(a[0] if a and a[0].endswith(".glb") else AQUI / "saida" / "sao-sebastiao-angra-bruto.glb")
    L = np.load(AQUI / "dados" / "lidar.npz")
    n = int(RAIO / PASSO)
    e = (np.arange(-n, n) + .5) * PASSO + .013
    X, Y = np.meshgrid(CENTRO[0] + e, CENTRO[1] + e)
    d = np.hypot(X - CENTRO[0], Y - CENTRO[1]) < RAIO - .6
    o = np.column_stack([X[d], Y[d], np.full(d.sum(), 90.0)])
    t = m.ray.intersects_first(o, np.tile([0., 0., -1.], (len(o), 1)))
    q, p = m.face_normals[t], m.triangles_center[t]
    z = p[:, 2] - ((o[:, :2] - p[:, :2]) * q[:, :2]).sum(1) / np.where(np.abs(q[:, 2]) < 1e-3, 1e-3, q[:, 2])
    lin, col = np.round((o[:, 1] + 168) / .5).astype(int), np.round((o[:, 0] + 200) / .5).astype(int)
    mds, mdt = L["mds"][lin, col] / 100, L["mdt"][lin, col] / 100
    mau = (t < 0) | (nome[t] == "Base") | ((nome[t] == "Terreno_mar") & (mdt > 2))
    M = np.zeros(X.shape, bool)
    M[d] = mau
    r, k = ndi.label(M)
    print(f"raios {len(o)}; buracos {mau.sum()} em {k} manchas")
    for i, (cy, cx) in enumerate(ndi.center_of_mass(M, r, range(1, min(k, 15) + 1))):
        print(f"   ({X[0, int(cx)]:.1f}; {Y[int(cy), 0]:.1f}) {(r == i + 1).sum()} raios")
    # portão
    porta = np.array([-.02, 29.87])         # centro do vão na face da cortina, medido na nuvem (pisos.PORTA)
    eixo = np.array([-10.25, 20.75]) + np.array([12.45, -4.4]) / np.hypot(12.45, 4.4) * 7.02 - porta
    eixo /= np.hypot(*eixo)
    w = np.array([-eixo[1], eixo[0]])
    og = [np.array([*(porta - eixo * 11 + w * t_), z_]) for t_ in (-.6, 0, .6) for z_ in (28.4, 29.0, 29.5)]
    loc, ri, tr = m.ray.intersects_location(np.array(og), np.tile([*eixo, 0], (len(og), 1)))
    toca = [(np.round(loc[i], 1), nome[tr[i]]) for i in range(len(loc)) if np.linalg.norm(loc[i] - og[ri[i]]) < 32]
    print(f"portão: {len(og)} raios da ponte ao recinto, {len(toca)} toques em 32 m", toca[:4])
    dif = z - mds
    F = np.full(X.shape, np.nan)
    F[d] = dif
    if "--mapa" in sys.argv:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig = plt.figure(figsize=(15, 15))
        plt.imshow(F, origin="lower", extent=(X[0, 0], X[0, -1], Y[0, 0], Y[-1, 0]), cmap="RdBu_r", vmin=-1.5, vmax=1.5)
        plt.xticks(range(-110, 115, 10)), plt.yticks(range(-130, 95, 10)), plt.grid(alpha=.3), plt.tight_layout()
        plt.xlim(-60, 65), plt.ylim(-110, 65)
        fig.savefig(sys.argv[sys.argv.index("--mapa") + 1], dpi=75)
    sys.exit(1 if mau.any() or toca else 0)


if __name__ == "__main__":
    main()
