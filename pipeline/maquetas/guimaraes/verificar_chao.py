"""Guimarães: o chão tem buracos? (modelo: Castro Laboreiro)

    python pipeline/maquetas/guimaraes/verificar_chao.py [GLB]

Sem argumento mede o GLB publicado, o que o visitante recebe: o Draco é descodificado pelo gltf-transform para uma pasta
temporária. A quantização pode abrir frestas que o bruto não tem.

1. Raios verticais numa grelha de 0,25 m dentro da base redonda: o que bate primeiro na base, ou em nada, é um buraco; o que
   bate nas costas do chão, dos muros do parque, da igreja ou da estátua é uma peça aberta por cima.
2. Dentes: de 0,25 em 0,25 m de cada muro de suporte do parque, o chão encostado à face não pode subir mais de 0,45 m em
   relação ao que está 1 m mais longe (era um bico do terreno a furar o muro).
3. Pé dos muros de suporte, da igreja e do recinto da estátua: sem ar por baixo.
4. Topo dos muros de suporte: o chão não pode estar por cima.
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
sys.path[:0] = [str(AQUI), str(AQUI.parents[1])]
_e = importlib.util.spec_from_file_location("chao_moncao", AQUI.parent / "moncao" / "verificar_chao.py")
_m = importlib.util.module_from_spec(_e)
_e.loader.exec_module(_m)

RAIO, PASSO = 165.0, 0.25
CHAO = ("Chao_", "Muros_Parque", "Estatua_", "Igreja_", "Lancis", "Estrada_", "Base")
FORA = ("Vegetacao", "arvores")
PUBLICADO = AQUI.parents[2] / "public" / "maquetas" / "guimaraes" / "guimaraes.glb"
_dados = importlib.util.spec_from_file_location("parque_dados", AQUI / "pecas" / "parque_dados.py")
D = importlib.util.module_from_spec(_dados)
_dados.loader.exec_module(D)


def cabecalho(glb):
    b = Path(glb).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    return json.loads(b[20:20 + n]), b[20 + n:]


def preparar(glb, pasta):
    """O mesmo GLB sem Draco e sem as plantas (cada uma tem a sua rotação e escala, e não contam para o chão)."""
    if "KHR_draco_mesh_compression" in cabecalho(glb)[0].get("extensionsUsed", []):
        out = Path(pasta) / "descodificado.glb"
        subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "copy", str(glb), str(out)], check=True, stdout=subprocess.DEVNULL)
        glb = out
    j, resto = cabecalho(glb)
    assert "KHR_draco_mesh_compression" not in j.get("extensionsUsed", []), "o Draco não saiu"
    for nd in j["nodes"]:
        if nd.get("name", "").startswith(FORA):
            nd.pop("mesh", None)
    q = json.dumps(j).encode()
    q += b" " * (-len(q) % 4)
    out = Path(pasta) / "sem_plantas.glb"
    out.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(q) + len(resto)) + struct.pack("<I4s", len(q), b"JSON") + q + resto)
    return out


def junta(pecas):
    n = np.cumsum([0] + [len(p[1]) for p in pecas])
    return trimesh.Trimesh(np.vstack([p[1] for p in pecas]), np.vstack([p[2] + k for p, k in zip(pecas, n)]), process=False)


def queda(m, xy, z=90.0):
    """Cota do primeiro toque de cima para baixo em cada ponto (-99 se não há)."""
    o = np.column_stack([xy, np.full(len(xy), z)])
    loc, ir, _ = m.ray.intersects_location(o, np.tile([0.0, 0.0, -1.0], (len(o), 1)), multiple_hits=False)
    h = np.full(len(xy), -99.0)
    h[ir] = loc[:, 2]
    return h


def ao_longo(linha, d, passo=0.25, folga=0.8):
    """Pontos a d metros para a esquerda da linha, e a normal desse lado."""
    s = np.arange(folga, linha.length - folga, passo)
    a, b = (shapely.get_coordinates(shapely.line_interpolate_point(linha, s + e)) for e in (-0.2, 0.2))
    t = (b - a) / np.maximum(np.linalg.norm(b - a, axis=1), 1e-9)[:, None]
    n = np.column_stack([-t[:, 1], t[:, 0]])
    return (a + b) / 2 + n * d, n


def listar(rotulo, P, max_=10):
    vistos = []
    for p in P:
        if all(np.hypot(p[0] - q[0], p[1] - q[1]) > 2.0 for q in vistos):
            vistos.append(p)
    print(f"{rotulo}: {len(P)}", [tuple(float(c) for c in np.round(p, 2)) for p in vistos[:max_]])
    return len(P)


def main():
    glb = Path(sys.argv[1]) if len(sys.argv) > 1 else PUBLICADO
    print("a medir", glb, f"({glb.stat().st_size / 1e6:.1f} MB)")
    with tempfile.TemporaryDirectory() as pasta:
        pecas = [p for p in _m.ler(preparar(glb, pasta)) if not p[0].startswith(FORA)]
    nomes = [p[0] for p in pecas]
    mau = 0
    # 1. buracos e costas
    m = junta(pecas)
    C = np.concatenate([np.full(len(p[2]), i) for i, p in enumerate(pecas)])
    e = np.arange(-RAIO, RAIO, PASSO) + 0.013
    X, Y = np.meshgrid(e, e)
    dentro = np.hypot(X, Y) < RAIO - 0.4
    o = np.column_stack([X[dentro], Y[dentro], np.full(dentro.sum(), 120.0)])
    t = m.ray.intersects_first(o, np.tile([0.0, 0.0, -1.0], (len(o), 1)))
    e_base = np.array([n == "Base" for n in nomes])
    minha = np.array([n.startswith(CHAO) for n in nomes])
    costas = (t >= 0) & (m.face_normals[t][:, 2] < -0.05)
    outras = np.unique([nomes[i] for i in C[t[costas & ~minha[C[t]]]]], return_counts=True)
    print("costas em peças que não são do chão (raios soltos nas arestas; não contam):", dict(zip(outras[0].tolist(), outras[1].tolist())))
    for rot, mk in (("buraco", (t < 0) | e_base[C[t]]), ("costas", costas & minha[C[t]])):
        M, T = np.zeros(X.shape, bool), np.zeros(X.shape, int)
        M[dentro], T[dentro] = mk, t
        lab, k = ndi.label(M, np.ones((3, 3)))
        print(f"{rot}: {int(M.sum())} raios de {int(dentro.sum())}, {k} manchas")
        for i in np.argsort(-np.bincount(lab.ravel())[1:])[:12]:
            f = lab == i + 1
            print(f"   {f.sum() * PASSO ** 2:6.2f} m2  x {X[f].min():.1f}..{X[f].max():.1f}  y {Y[f].min():.1f}..{Y[f].max():.1f}  {nomes[C[T[f][0]]]}")
        mau += int(M.sum())
    solo = junta([p for p in pecas if p[0].startswith("Chao_")])
    muros = junta([p for p in pecas if p[0] in ("Muros_Parque", "Estatua_Terreiro", "Estatua_Pedestal", "Igreja_Sao_Miguel", "Igreja_Adro")])
    # 2 e 3. dentes e pé dos muros de suporte
    dentes, ar = [], []
    for nome, pts in D.MUROS.items():
        ln = shapely.LineString(D.cena(pts)).simplify(0.05)
        for sinal in (1, -1):
            p, n = ao_longo(ln, 0.40 * sinal)
            q, _ = ao_longo(ln, 1.40 * sinal)
            cabe = np.hypot(*q.T) < RAIO - 1
            z, zl = queda(solo, p), queda(solo, q)
            dentes += [(*c, a - b) for c, a, b, k in zip(p, z, zl, cabe) if k and a - b > 0.45]
            # pé: raios horizontais logo abaixo do chão contra o muro (só onde há muro à vista deste lado)
            topo = queda(muros, p - n * sinal * 0.40)
            v = cabe & (topo > z + 0.15)
            if v.any():
                o = np.vstack([np.column_stack([p[v], z[v] - k]) for k in (0.04, 0.3)])
                bate = muros.ray.intersects_any(o, np.tile(np.column_stack([-n[v] * sinal, np.zeros(v.sum())]), (2, 1))).reshape(2, -1).all(0)
                ar += [(*c, nome) for c, b in zip(p[v], bate) if not b]
    mau += listar("dentes do chão", dentes)
    print(f"pé dos muros sem apoio: {len(ar)}", [(round(float(a), 1), round(float(b), 1), n) for a, b, n in ar[:8]])
    mau += len(ar)
    # 4. chão por cima dos muros
    cima = []
    for pts in D.MUROS.values():
        ln = shapely.LineString(D.cena(pts)).simplify(0.05)
        for d in (-0.2, 0.0, 0.2):
            p, _ = ao_longo(ln, d)
            a, b = queda(solo, p), queda(muros, p)
            cima += [(*c, u - v) for c, u, v in zip(p, a, b) if v > -50 and u - v > 0.05]
    mau += listar("chão por cima dos muros", cima)
    print("TOTAL", mau)
    return 1 if mau else 0


if __name__ == "__main__":
    sys.exit(main())
