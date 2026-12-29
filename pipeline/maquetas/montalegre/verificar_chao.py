"""Montalegre: o chão tem buracos? (modelo: Castro Laboreiro)

    python pipeline/maquetas/montalegre/verificar_chao.py [GLB]

Sem argumento mede o GLB publicado (o Draco descodifica-se para uma pasta temporária).

1. Raios verticais numa grelha de 0,25 m dentro da base redonda: o que bate primeiro na base, ou em nada, é um buraco; o que bate
   nas costas de uma face é uma peça aberta por cima.
2. Túnel da poterna de 0,35 a 1,8 m acima do piso, e 2,5 m para dentro do pátio: livre de lado a lado.
3. Topos: o chão não está por cima do capeamento da barbacã, do adarve, do passadiço, das lajes nem dos muretes; e, com raios de
   cima a cada 5 cm na planta do passadiço, dos degraus, da soleira, da rampa e das rodas, nunca se vê terreno.
   Do lado do vale do muro tosco de baixo, o chão não sobe pela face.
4. Pé dos muros: rente às faces da barbacã, da cerca e das torres o chão está acima do fundo da peça (sem ar por baixo).
Sai com código 1 se alguma conta não for zero.
"""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import shapely
import trimesh
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI.parent / "moncao")]
PUBLICADO = AQUI.parents[2] / "public" / "maquetas" / "montalegre" / "montalegre.glb"
PASSO, ACIMA = 0.25, 0.03
PISADOS = ("passadico_tabuas", "rodas_soleira", "rodas_pavimento", "rampa_gravilha", "rodas_topo", "murete_topo", "alicerces_topo", "barbaca_ruina_topo", "muro_baixo_topo", "murete_arco")


def _ler():
    import importlib.util
    e = importlib.util.spec_from_file_location("chao_moncao", AQUI.parent / "moncao" / "verificar_chao.py")
    m = importlib.util.module_from_spec(e)
    e.loader.exec_module(m)
    return m.ler      # a leitura do GLB é a de Monção


def cabecalho(glb):
    b = Path(glb).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    return json.loads(b[20:20 + n]), b, n


def preparar(glb, pasta):
    """GLB sem Draco e sem as árvores."""
    if "KHR_draco_mesh_compression" in cabecalho(glb)[0].get("extensionsUsed", []):
        out = Path(pasta) / "descodificado.glb"
        subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "copy", str(glb), str(out)], check=True, stdout=subprocess.DEVNULL)
        glb = out
    j, b, n = cabecalho(glb)
    for nd in j["nodes"]:
        if nd.get("name", "").startswith("arvores"):
            nd.pop("mesh", None)
    q = json.dumps(j).encode()
    q += b" " * (-len(q) % 4)
    out = Path(pasta) / "sem-arvores.glb"
    out.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(q) + len(b) - 20 - n) + struct.pack("<I4s", len(q), b"JSON") + q + b[20 + n:])
    return out, [j["materials"][p["material"]]["name"].split(".")[0] for nd in j["nodes"] if "mesh" in nd for p in j["meshes"][nd["mesh"]]["primitives"]]


def junta(pecas):
    n = np.cumsum([0] + [len(p[1]) for p in pecas])
    return trimesh.Trimesh(np.vstack([p[1] for p in pecas]), np.vstack([p[2] + k for p, k in zip(pecas, n)]), process=False)


def queda(m, xy, z=1100.0):
    o = np.column_stack([xy, np.full(len(xy), z)])
    loc, ir, _ = m.ray.intersects_location(o, np.tile([0.0, 0.0, -1.0], (len(o), 1)), multiple_hits=False)
    h = np.full(len(xy), np.nan)
    h[ir] = loc[:, 2]
    return h


def main():
    from pecas import planta as PL
    glb = Path(sys.argv[1]) if len(sys.argv) > 1 else PUBLICADO
    print("a medir", glb, f"({glb.stat().st_size / 1e6:.1f} MB)")
    with tempfile.TemporaryDirectory() as pasta:
        g, mats = preparar(glb, pasta)
        pecas = _ler()(g)
    nomes = [p[0] for p in pecas]
    mau = 0
    m = junta(pecas)
    C = np.concatenate([np.full(len(p[2]), i) for i, p in enumerate(pecas)])
    e = np.arange(-PL.RAIO, PL.RAIO, PASSO) + 0.013
    X, Y = np.meshgrid(e + PL.CENTRO[0], e + PL.CENTRO[1])
    dentro = np.hypot(X - PL.CENTRO[0], Y - PL.CENTRO[1]) < PL.RAIO - 0.4
    o = np.column_stack([X[dentro], Y[dentro], np.full(dentro.sum(), 1100.0)])
    t = m.ray.intersects_first(o, np.tile([0.0, 0.0, -1.0], (len(o), 1)))
    base = np.array([n.startswith("Base") for n in nomes])
    chapa = np.array([x in ("corten_chapa", "tufo") or x.startswith("bandeira") for x in mats])     # faces simples, vistas dos dois lados
    for rot, mk in (("buraco", (t < 0) | base[C[t]]), ("costas", (t >= 0) & (m.face_normals[t][:, 2] < -0.05) & ~chapa[C[t]])):
        M, T = np.zeros(X.shape, bool), np.zeros(X.shape, int)
        M[dentro], T[dentro] = mk, t
        lab, k = ndi.label(M, np.ones((3, 3)))
        print(f"{rot}: {int(M.sum())} raios de {int(dentro.sum())}, {k} manchas")
        for i in np.argsort(-np.bincount(lab.ravel())[1:])[:12]:
            f = lab == i + 1
            print(f"   {f.sum() * PASSO ** 2:6.2f} m2  x {X[f].min():.1f}..{X[f].max():.1f}  y {Y[f].min():.1f}..{Y[f].max():.1f}  {nomes[C[T[f][0]]]} {mats[C[T[f][0]]]}")
        mau += int(M.sum())
    p = json.loads((AQUI / "dados" / "medidas.json").read_text())["cerca"]["portas"]
    a0, b0 = (np.array(p[k], float) for k in ("poterna_dentro", "poterna"))
    e = np.array([*(a0 - b0)[:2], 0.0]) / np.linalg.norm((a0 - b0)[:2])
    lado = np.array([-e[1], e[0], 0.0])
    bate = []
    for h in (0.35, 0.7, 1.1, 1.8):                                  # três raios por altura, de lado a lado e mais 2,5 m para o pátio
        for v in (-0.55, 0.0, 0.55):
            pts = [b0 - e * 0.8, b0, a0, a0 + e * 2.5]
            for p0, p1 in zip(pts[:-1], pts[1:]):
                p0, p1 = p0 + lado * v + [0, 0, h], p1 + lado * v + [0, 0, h]
                L = np.linalg.norm(p1 - p0)
                loc = m.ray.intersects_location([p0], [(p1 - p0) / L], multiple_hits=True)[0]
                bate += [(h, v, *np.round(q, 2).tolist()) for q in loc if np.linalg.norm(q - p0) < L]
    relva = []
    for t in np.linspace(0.06, 0.86, 21):                            # o piso fica por cima do chão em toda a largura (a face do pátio é enviesada: a partir daí já é pátio)
        for v in np.linspace(-0.7, 0.7, 15):
            q = b0 + (a0 - b0) * t + lado * v
            loc, _, tri = m.ray.intersects_location([q + [0, 0, 0.6]], [[0, 0, -1]], multiple_hits=False)
            if len(tri) and nomes[C[tri[0]]].startswith("Chao_"):
                relva.append((round(float(t), 2), round(float(v), 2)))
    print("piso da poterna:", len(relva), "pontos com o chão por cima", relva[:6])
    mau += len(relva)
    print("túnel da poterna:", "livre" if not bate else bate)
    mau += bool(bate)
    solo = junta([p for p in pecas if p[0].startswith("Chao_")])
    r, Q = np.random.default_rng(18), []
    for (_, V, F), mt in zip(pecas, mats):
        if mt in ("barbaca_capeamento", "cerca_adarve") or mt in PISADOS:
            nz = np.cross(V[F][:, 1] - V[F][:, 0], V[F][:, 2] - V[F][:, 0])
            k = nz[:, 2] > 0.7 * np.linalg.norm(nz, axis=1)
            q, ar = V[F][k], np.linalg.norm(nz[k], axis=1) / 2
            i = r.choice(len(q), int(ar.sum() * 12) + 1, p=ar / ar.sum())
            u, v = r.random((2, len(i)))
            u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
            Q.append(q[i, 0] + (q[i, 1] - q[i, 0]) * u[:, None] + (q[i, 2] - q[i, 0]) * v[:, None])
    Q = np.vstack(Q)
    exc = np.nan_to_num(queda(solo, Q[:, :2]) - Q[:, 2], nan=-9)
    ac = np.nonzero(exc > ACIMA)[0]
    print(f"topos: {len(Q)} pontos, {len(ac)} com chão por cima", [(round(float(exc[i]), 2), *Q[i, :2].round(1)) for i in ac[np.argsort(-exc[ac])][:6]])
    mau += len(ac)
    # raios de cima na planta do passadiço, dos degraus, da soleira, da rampa e das rodas: o primeiro que se vê nunca é o terreno
    from pecas import norte
    verde = np.array([n.startswith("Chao_") for n in nomes])
    pts, zp = [], []
    for g, fz in norte.pisos():
        x0, y0, x1, y1 = g.bounds
        GX, GY = np.meshgrid(np.arange(x0, x1, 0.05) + 0.007, np.arange(y0, y1, 0.05) + 0.011)
        k = shapely.contains_xy(g.buffer(-0.04), GX, GY)
        pts.append(np.column_stack([GX[k], GY[k]]))
        zp.append(np.asarray(fz(GX[k], GY[k]), float))
    pts = np.vstack(pts)
    zp = np.concatenate(zp)
    t = m.ray.intersects_first(np.column_stack([pts, np.full(len(pts), 1100.0)]), np.tile([0.0, 0.0, -1.0], (len(pts), 1)))
    hz = queda(solo, pts)
    v = verde[C[t]] & (t >= 0) & (np.nan_to_num(hz, nan=-9) > zp - 0.05)       # pelas frestas das tábuas vê-se o chão, mais abaixo
    print(f"passadiço, lajes e rodas: {len(pts)} raios, {int(v.sum())} com terreno por cima", pts[v][:6].round(2).tolist())
    mau += int(v.sum())
    # muro tosco de baixo: do lado do vale o chão encosta ao pé, não sobe pela face
    sobe = []
    for ln in (PL.MURO_BAIXO_E, PL.MURO_BAIXO_SE):
        l = shapely.LineString(ln)
        for k in np.arange(0.5, l.length - 0.5, 0.25):
            a, b = (np.array(l.interpolate(k + d).coords[0]) for d in (-0.2, 0.2))
            n = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a)
            h = queda(solo, np.array([(a + b) / 2 + n * d for d in (0.5, 2.2)]))
            if h[0] - h[1] > 0.7:
                sobe.append([*((a + b) / 2).round(1).tolist(), round(float(h[0] - h[1]), 2)])
    print(f"muro de baixo: {len(sobe)} pontos com o chão a subir pela face", sobe[:6])
    mau += len(sobe)
    muros = junta([p for p in pecas if p[0].startswith(("barbaca", "cerca", "torre_", "ruina", "corredor_muro", "roda_"))])
    ar = []
    linhas = {"barbacã": (shapely.LineString(PL.BARBACA), (0.75,)), **{k: (v.exterior, (0.4,)) for k, v in PL.TORRES.items()},
              "cerca fora": (shapely.LineString([PL.fora(a) for a in np.arange(42, 256, 2)]), (0.2,)), "cerca dentro": (shapely.LineString([PL.dentro(a) for a in np.arange(42, 262, 2)]), (0.2,))}
    obra = shapely.union_all([PL.CERCA, *PL.TORRES.values(), PL.RUINA])
    for nome, (ln, ds) in linhas.items():
        for s in np.arange(0.4, ln.length - 0.4, 0.5):
            a, b = (np.array(ln.interpolate(s + k).coords[0]) for k in (-0.2, 0.2))
            q = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            for sg in (1, -1):
                n = np.array([q[1], -q[0]]) * sg
                p_ = (a + b) / 2 + n * ds[0]
                if (nome != "barbacã" and obra.contains(shapely.Point(p_))) or (nome == "barbacã" and sg < 0) or np.hypot(*(p_ - np.array(p["poterna"][:2]))) < 2 or np.hypot(*(p_ - np.array(p["poterna_dentro"][:2]))) < 2:
                    continue
                z = queda(solo, p_[None])[0]
                if np.isnan(z):
                    continue
                loc = muros.ray.intersects_location([[*p_, z - k] for k in (0.03, 0.2)], [[*(-n), 0.0]] * 2, multiple_hits=False)[0]
                if len(loc) < 2 or np.linalg.norm(loc[:, :2] - p_, axis=1).max() > 1.6:
                    ar.append((nome, *p_.round(1).tolist(), round(float(z), 1)))
    print(f"pé dos muros: {len(ar)} pontos com fresta", ar[:12])
    mau += len(ar)
    return 1 if mau else 0


if __name__ == "__main__":
    sys.exit(main())
