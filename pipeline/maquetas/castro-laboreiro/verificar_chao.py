"""Castro Laboreiro: o chão tem buracos? (modelo: Monção)

    python pipeline/maquetas/castro-laboreiro/verificar_chao.py [GLB]

Sem argumento mede o GLB publicado, o que o visitante recebe: o Draco é descodificado pelo gltf-transform para uma pasta
temporária. A quantização pode abrir frestas que o bruto não tem.

1. Raios verticais numa grelha de 0,25 m dentro da base redonda: o que bate primeiro na base, ou em nada, é um buraco; o que
   bate nas costas do chão, de um penedo ou de um muro é uma peça aberta por cima.
2. Eixo dos túneis das três portas que atravessam (Sol, recintos, Traição), a 1,1 m da soleira: tem de estar livre.
3. Topo dos muros: o chão não pode estar por cima do saibro do coroamento.
4. Fresta no pé dos muros: de 0,5 em 0,5 m de cada face, a 15 cm dela, o chão tem de estar acima do fundo do muro (sem ar por
   baixo) e abaixo do topo.
Sai com código 1 se alguma conta não for zero.
"""
import importlib.util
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
sys.path.insert(0, str(AQUI))
_e = importlib.util.spec_from_file_location("chao_moncao", AQUI.parent / "moncao" / "verificar_chao.py")
_m = importlib.util.module_from_spec(_e)
_e.loader.exec_module(_m)
ler = _m.ler   # a leitura do GLB é a de Monção

RAIO, PASSO, ACIMA = 91.8, 0.25, 0.05
CHAO = ("Chao_", "Afloramentos")
MUROS = ("Cerca_", "Castelo_", "Muro_Recintos", "Capela", "Alicerces")
# sítios onde o penedo sobe acima do topo do muro de propósito (x, y, raio, razão)
JUSTIFICADOS = [
    (-7.6, 65.2, 1.4, "o corpo da Porta da Traição encosta ao penedo do pano N e entra nele"),
    (-6.0, -69.0, 1.6, "o muro S encosta ao penedo da ponta e entra nele"),
    (-7.3, -67.9, 0.9, "a cabeça do pano S entra 1,3 m no penedo da ponta, para não haver vazio entre os dois"),
    (-14.0, -69.2, 2.0, "o troço a poente da ponta morre no penedo"),
    (-10.6, 20.6, 1.6, "o muro entre recintos encosta ao penedo O"),
]


PUBLICADO = AQUI.parents[2] / "public" / "maquetas" / "castro-laboreiro" / "castro-laboreiro.glb"


def cabecalho(glb):
    b = Path(glb).read_bytes()
    return json.loads(b[20:20 + struct.unpack("<I", b[12:16])[0]])


def descodificado(glb, pasta):
    """O mesmo GLB sem Draco (o próprio, se já não o tiver)."""
    if "KHR_draco_mesh_compression" not in cabecalho(glb).get("extensionsUsed", []):
        return glb
    out = Path(pasta) / "descodificado.glb"
    subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "copy", str(glb), str(out)], check=True, stdout=subprocess.DEVNULL)
    assert "KHR_draco_mesh_compression" not in cabecalho(out).get("extensionsUsed", []), "o Draco não saiu"
    return out


def sem_plantas(glb):
    """Cópia do GLB sem as plantas (cada uma tem a sua rotação e escala, e não contam para o chão)."""
    b = Path(glb).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + n])
    for nd in j["nodes"]:
        if nd.get("name", "").startswith(("Vegetacao", "arvores")):
            nd.pop("mesh", None)
    q = json.dumps(j).encode()
    q += b" " * (-len(q) % 4)
    out = AQUI / "saida" / "castro-laboreiro-sem-plantas.glb"
    out.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(q) + len(b) - 20 - n) + struct.pack("<I4s", len(q), b"JSON") + q + b[20 + n:])
    return out


def materiais(glb):
    b = Path(glb).read_bytes()
    j = json.loads(b[20:20 + struct.unpack("<I", b[12:16])[0]])
    return [j["materials"][p["material"]]["name"] for nd in j["nodes"] if "mesh" in nd for p in j["meshes"][nd["mesh"]]["primitives"]]


def junta(pecas):
    n = np.cumsum([0] + [len(p[1]) for p in pecas])
    return trimesh.Trimesh(np.vstack([p[1] for p in pecas]), np.vstack([p[2] + k for p, k in zip(pecas, n)]), process=False)


def queda(m, xy, z=60.0):
    """Cota do primeiro toque de cima para baixo em cada ponto (-99 se não há)."""
    o = np.column_stack([xy, np.full(len(xy), z)])
    loc, ir, _ = m.ray.intersects_location(o, np.tile([0.0, 0.0, -1.0], (len(o), 1)), multiple_hits=False)
    h = np.full(len(xy), -99.0)
    h[ir] = loc[:, 2]
    return h


def main():
    glb = Path(sys.argv[1]) if len(sys.argv) > 1 else PUBLICADO
    print("a medir", glb, f"({glb.stat().st_size / 1e6:.1f} MB)")
    with tempfile.TemporaryDirectory() as pasta:
        glb = sem_plantas(descodificado(glb, pasta))
    todas = ler(glb)
    mats = materiais(glb)
    fora = ("Vegetacao", "arvores")
    pecas = [p for p in todas if not p[0].startswith(fora)]
    nomes = [p[0] for p in pecas]
    mau = 0
    # 1. buracos e costas
    m = junta(pecas)
    C = np.concatenate([np.full(len(p[2]), i) for i, p in enumerate(pecas)])
    e = np.arange(-RAIO, RAIO, PASSO) + 0.013
    X, Y = np.meshgrid(e, e)
    dentro = np.hypot(X, Y) < RAIO - 0.4
    o = np.column_stack([X[dentro], Y[dentro], np.full(dentro.sum(), 90.0)])
    t = m.ray.intersects_first(o, np.tile([0.0, 0.0, -1.0], (len(o), 1)))
    base = nomes.index("Base")
    for rot, mk in (("buraco", (t < 0) | (C[t] == base)), ("costas", (t >= 0) & (m.face_normals[t][:, 2] < -0.05))):
        M = np.zeros(X.shape, bool)
        M[dentro] = mk
        T = np.zeros(X.shape, int)
        T[dentro] = t
        lab, k = ndi.label(M, np.ones((3, 3)))
        print(f"{rot}: {int(M.sum())} raios de {int(dentro.sum())}, {k} manchas")
        for i in np.argsort(-np.bincount(lab.ravel())[1:])[:12]:
            f = lab == i + 1
            print(f"   {f.sum() * PASSO ** 2:6.2f} m2  x {X[f].min():.1f}..{X[f].max():.1f}  y {Y[f].min():.1f}..{Y[f].max():.1f}  {nomes[C[T[f][0]]]}")
        mau += int(M.sum())
    # 2. túneis
    for c in json.loads((AQUI / "saida" / "passagens.json").read_text()):
        c = np.array(c) + [0, 0, 1.1]
        for u, v in zip(c, c[1:]):
            d = v - u
            L = np.linalg.norm(d)
            loc, _, it = m.ray.intersects_location([u], [d / L], multiple_hits=True)
            b = [(round(float(np.linalg.norm(q - u)), 2), nomes[C[i]]) for q, i in zip(loc, it) if np.linalg.norm(q - u) < L]
            print(f"túnel ({u[0]:.1f}; {u[1]:.1f}) -> ({v[0]:.1f}; {v[1]:.1f}): {'livre' if not b else b}")
            mau += bool(b)
    # 3. chão por cima do coroamento
    solo = junta([p for p in pecas if p[0].startswith(CHAO)])
    r = np.random.default_rng(18)
    Q = []
    for (nome, V, F), mt in zip(todas, mats):
        if nome.startswith(MUROS) and mt.split(".")[0] in ("adarve", "ph_adarve"):
            q = V[F]
            a = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) / 2
            i = r.choice(len(q), int(a.sum() * 12) + 1, p=a / a.sum())
            u, v = r.random((2, len(i)))
            u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
            Q.append(q[i, 0] + (q[i, 1] - q[i, 0]) * u[:, None] + (q[i, 2] - q[i, 0]) * v[:, None])
    Q = np.vstack(Q)
    exc = queda(solo, Q[:, :2]) - Q[:, 2]
    just = np.zeros(len(Q), bool)
    for x, y, raio, _ in JUSTIFICADOS:
        just |= np.hypot(Q[:, 0] - x, Q[:, 1] - y) < raio
    acima = np.nonzero((exc > ACIMA) & ~just)[0]
    print(f"topos: {len(Q)} pontos, {len(acima)} com chão por cima ({int(((exc > ACIMA) & just).sum())} justificados)")
    vistos = []
    for i in acima[np.argsort(-exc[acima])]:
        if all(np.hypot(*(Q[i, :2] - q[:2])) > 2.5 for q in vistos):
            vistos.append(Q[i])
            print(f"   +{exc[i]:.2f} m em ({Q[i, 0]:.1f}; {Q[i, 1]:.1f}), topo {Q[i, 2]:.2f}")
    mau += len(acima)
    # 4. pé dos muros
    from pecas import planta
    # os penedos também fecham o pé (há muro assente neles)
    parede = junta([p for p in pecas if p[0].startswith(MUROS + ("Porta_", "Afloramentos_Penedos", "Afloramentos_Ponta"))])
    ar = []
    bocas = [(9.6, -46.3)] + [q[:2] for c in json.loads((AQUI / "saida" / "passagens.json").read_text()) for q in c[1:3]]
    for nome, tab in {**planta.MUROS, "pano_n": planta.PANO_N, "resto_n": planta.RESTO_N}.items():
        for ix, sinal in ((slice(0, 2), 1), (slice(2, 4), -1)):
            ln = shapely.LineString(np.asarray(tab)[:, ix])
            for s in np.arange(0.4, ln.length - 0.4, 0.5):
                a, b = (np.array(ln.interpolate(s + d).coords[0]) for d in (-0.2, 0.2))
                q = (b - a) / max(np.linalg.norm(b - a), 1e-9)
                n = np.array([q[1], -q[0]]) * sinal
                p = (a + b) / 2 + n * 0.15
                z = queda(solo, p[None])[0]
                if z > np.interp(s, [ln.project(shapely.Point(c)) for c in ln.coords], np.asarray(tab)[:, 4]) - 0.15:
                    continue   # muro rente ao chão deste lado: não há pé à vista
                if any(np.hypot(p[0] - x, p[1] - y) < 1.1 for x, y in bocas) or any(np.hypot(p[0] - x, p[1] - y) < k for x, y, k, _ in JUSTIFICADOS):
                    continue
                # raios horizontais logo abaixo do chão, contra o muro: um tem de bater nele a menos de 40 cm
                o = [[*p, z - k] for k in (0.04, 0.2, 0.35)]
                loc, _, _ = parede.ray.intersects_location(o, [[*(-n), 0.0]] * 3, multiple_hits=False)
                if not len(loc) or np.linalg.norm(loc[:, :2] - p, axis=1).min() > 0.40:
                    ar.append((nome, *p.round(1), round(float(z), 1)))
    print(f"pé dos muros: {len(ar)} pontos com fresta", ar[:12])
    mau += len(ar)
    return 1 if mau else 0


if __name__ == "__main__":
    sys.exit(main())
