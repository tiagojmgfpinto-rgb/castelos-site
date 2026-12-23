"""Forte de São Sebastião: buracos no chão, passagem do portão e cotas contra o LiDAR.

    python pipeline/maquetas/sao-sebastiao-angra/verificar_chao.py [GLB] [--mapa diferencas.png]

Por omissão mede o GLB publicado (public/maquetas/...), descodificado: a compressão pode abrir frestas que o bruto não tem.

1. Raios verticais numa grelha de 0,25 m dentro da base: um raio que não bate em nada, que bate na saia ou no fundo da
   base, ou que bate no mar onde o LiDAR tem terra acima de 2 m, é um buraco.
2. Raios pelo eixo do Portão de Armas: têm de ir da ponte ao recinto sem tocar em nada.
3. Diferença entre a cota da maqueta e o MDS (só para ler; as árvores e os carros do LiDAR contam como diferença).
4. Raios horizontais pelas portas das duas guaritas.
5. Chão do recinto dentro dos muros: distância de cada triângulo à face de fora dos muros à sua cota, e raios horizontais de fora para
   dentro, em todo o perímetro, que não podem bater primeiro no chão.
Sai com código 1 se 1, 2, 4 ou 5 falharem.
"""
import hashlib
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]
CENTRO, RAIO, PASSO = (0.0, -20.0), 114.0, 0.25
SITE = RAIZ / "public" / "maquetas" / "sao-sebastiao-angra" / "sao-sebastiao-angra.glb"
# guaritas: centro, direção da porta (graus) e soleira (planta.GUARITAS)
PORTAS = {"NO": ((-38.82, 60.22), -64, 35.27), "NE": ((59.48, 30.65), 204, 34.12)}


def descodificar(glb, pasta):
    """GLB sem Draco a partir do publicado: o mesmo descodificador que o visitante usa (o da vitrina)."""
    bruto, vazio = Path(pasta) / "bruto.glb", Path(pasta) / "vistas.json"
    vazio.write_text("[]")
    subprocess.run(["node", str(RAIZ / "pipeline/sistema/vitrina/vitrina.mjs"), "--maqueta", "sao-sebastiao-angra", "--glb", str(glb), "--vistas", str(vazio),
                    "--saida", str(pasta), "--bruto", str(bruto)], check=True, cwd=RAIZ)
    return bruto


def ler(glb):
    cena = trimesh.load(glb, force="scene", process=False, skip_materials=True)
    V, F, N, k = [], [], [], 0
    for no in cena.graph.nodes_geometry:
        T, g = cena.graph[no]
        v = trimesh.transform_points(cena.geometry[g].vertices, T)
        f = cena.geometry[g].faces
        V.append(np.column_stack([v[:, 0], -v[:, 2], v[:, 1]]))
        F.append(f + k)
        nome = next((x for x in (no, cena.graph.transforms.parents.get(no, "")) if x.startswith(("Base", "Terreno_mar"))), no)
        N += [nome] * len(f)
        k += len(v)
    return trimesh.Trimesh(np.vstack(V), np.vstack(F), process=False), np.array(N)


def chao_nos_muros(m, nome):
    """Devolve quantos triângulos do chão do recinto passam a face de fora e quantos raios de fora batem primeiro nele."""
    import shapely
    sys.path[:0] = [str(AQUI), str(AQUI.parents[1])]
    from pecas.planta import CONTORNO, V
    a, b = V["M1"], V["M2"]
    u = (b - a) / np.linalg.norm(b - a)
    n = np.array([-u[1], u[0]])
    L = np.linalg.norm(b - a)
    # nos merlões do sul, acima da berma (25 m), a face de fora recua de 0,5 a 0,9 m (muralhas.merloes)
    berma = shapely.Polygon([a + n * 3, b + u * .3 + n * 3, b + u * .3 - n * .9, a - n * .5])
    dentro = CONTORNO.difference(berma)
    k = np.char.startswith(nome, "Chao_recinto")
    T = shapely.polygons(m.triangles[k][:, :, :2])
    cota = m.triangles[k][:, :, 2].max(1)
    fora = np.where(cota > 24.8, ~shapely.covers(dentro, T), ~shapely.covers(CONTORNO, T))
    perto = shapely.distance(shapely.boundary(dentro), T).min()
    og, di = [], []
    c = np.array(CONTORNO.exterior.coords)
    for p, q in zip(c[:-1], c[1:]):
        w = (q - p) / np.linalg.norm(q - p)
        e = np.array([-w[1], w[0]])
        if CONTORNO.contains(shapely.Point((p + q) / 2 + e * .05)):
            e = -e
        for s in np.arange(.05, np.linalg.norm(q - p), .10):
            if CONTORNO.distance(shapely.Point(p + w * s + e * 3)) < 1.6:      # canto reentrante: o raio nascia dentro do talude vizinho
                continue
            for z in np.arange(24.0, 27.0, .02):
                og.append([*(p + w * s + e * 3), z])
                di.append([*-e, 0])
    t = m.ray.intersects_first(np.array(og), np.array(di))
    i = np.flatnonzero((t >= 0) & k[t])
    # pelas portas e canhoneiras vê-se o chão lá dentro: só conta o que sai na espessura do muro (até 1,1 m da magistral)
    v = 0
    if len(i):
        loc, r, _ = m.ray.intersects_location(np.array(og)[i], np.array(di)[i], multiple_hits=False)
        v = int((np.linalg.norm(loc - np.array(og)[i][r], axis=1) < 3 + 1.1).sum())
    print(f"chão do recinto: {k.sum()} triângulos, {int(fora.sum())} para fora da face exterior dos muros (o mais próximo fica a {perto:.2f} m para dentro); "
          f"{len(og)} raios de fora, {v} batem primeiro no chão à espessura do muro")
    return int(fora.sum()) + v


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    glb = Path(a[0]) if a and a[0].endswith(".glb") else SITE
    with tempfile.TemporaryDirectory() as t:
        m, nome = ler(descodificar(glb, t) if b"KHR_draco" in glb.read_bytes()[:4_000_000] else glb)
    print(f"{glb.name}: {len(m.faces)} triângulos, SHA-1 {hashlib.sha1(glb.read_bytes()).hexdigest()}")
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
    mau = (t < 0) | (np.char.startswith(nome[t], "Base")) | ((np.char.startswith(nome[t], "Terreno_mar")) & (mdt > 2))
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
    # portas das guaritas: raios horizontais do adarve para dentro, em 0,65 m de largura e 1,5 m de altura
    presas = 0
    for k, (c, ang, sol) in PORTAS.items():
        u = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        v = np.array([-u[1], u[0]])
        og = np.array([[*(np.array(c) + u * 3.0 + v * t_), sol + h] for t_ in np.linspace(-.325, .325, 7) for h in np.linspace(.04, 1.5, 9)])
        loc, ri, tr = m.ray.intersects_location(og, np.tile([*-u, 0], (len(og), 1)))
        mal = {int(i) for i, q_ in zip(ri, loc) if np.linalg.norm(q_ - og[i]) < 2.7}
        presas += len(mal)
        print(f"guarita {k}: vão de 0,65 x 1,5 m com {len(og)} raios, {len(mal)} tapados", sorted({str(nome[tr[j]]) for j in range(len(ri)) if int(ri[j]) in mal and np.linalg.norm(loc[j] - og[ri[j]]) < 2.7}))
    sai = chao_nos_muros(m, nome)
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
    sys.exit(1 if mau.any() or toca or presas or sai else 0)


if __name__ == "__main__":
    main()
