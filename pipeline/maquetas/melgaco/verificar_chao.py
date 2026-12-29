"""Melgaço: o chão tem buracos? (modelo: Castro Laboreiro, de onde vêm a leitura e as contas comuns)

    python pipeline/maquetas/melgaco/verificar_chao.py [GLB]

Sem argumento mede o GLB publicado, descodificado do Draco: a quantização pode abrir frestas que o bruto não tem. As linhas dos
muros e das portas vêm de saida/verificar.json, que o construir.py escreve.

1. Raios verticais numa grelha de 0,25 m dentro da base redonda: o que bate primeiro na base, ou em nada, é um buraco; o que
   bate nas costas do chão, de uma laje ou de um muro é uma peça aberta por cima.
2. Eixo das duas portas da vila, a 1,1 m do chão: tem de estar livre.
3. Topo da muralha da vila: o chão não pode estar por cima dele.
4. Fresta no pé dos muros (cerca e muralha da vila, por dentro e por fora): a 15 cm de cada face, de 0,5 em 0,5 m, um raio
   horizontal 2 cm acima do chão tem de bater no muro: a pedra desce até ao chão que se vê (o castelo não grava pedra toda
   enterrada, por isso não se mede por baixo).
Sai com código 1 se alguma conta não for zero.
"""
import importlib.util
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
_e = importlib.util.spec_from_file_location("chao_castro", AQUI.parent / "castro-laboreiro" / "verificar_chao.py")
_c = importlib.util.module_from_spec(_e)
_e.loader.exec_module(_c)

CENTRO, RAIO, PASSO, ACIMA = (-37.0, -9.0), 72.0, 0.25, 0.05
PUBLICADO = AQUI.parents[2] / "public" / "maquetas" / "melgaco" / "melgaco.glb"
PLANTAS = ("Vegetacao", "arvores")
CHAO = ("Chao_", "Afloramentos")


def sem_plantas(glb, pasta):
    """Cópia do GLB sem as plantas (cada uma tem a sua rotação e escala, e não contam para o chão)."""
    b = Path(glb).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20:20 + n])
    for nd in j["nodes"]:
        if nd.get("name", "").startswith(PLANTAS):
            nd.pop("mesh", None)
    q = json.dumps(j).encode()
    q += b" " * (-len(q) % 4)
    out = Path(pasta) / "sem-plantas.glb"
    out.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(q) + len(b) - 20 - n) + struct.pack("<I4s", len(q), b"JSON") + q + b[20 + n:])
    return out


def main():
    glb = Path(sys.argv[1]) if len(sys.argv) > 1 else PUBLICADO
    print("a medir", glb, f"({glb.stat().st_size / 1e6:.1f} MB)")
    with tempfile.TemporaryDirectory() as pasta:
        limpo = sem_plantas(_c.descodificado(glb, pasta), pasta)
        pecas, mats = _c.ler(limpo), _c.materiais(limpo)
    nomes = [p[0] for p in pecas]
    dados = json.loads((AQUI / "saida" / "verificar.json").read_text())
    mau = 0
    # 1. buracos e costas
    m = _c.junta(pecas)
    C = np.concatenate([np.full(len(p[2]), i) for i, p in enumerate(pecas)])
    e = np.arange(-RAIO, RAIO, PASSO) + 0.013
    X, Y = np.meshgrid(e, e)
    dentro = np.hypot(X, Y) < RAIO - 0.4
    X, Y = X + CENTRO[0], Y + CENTRO[1]
    o = np.column_stack([X[dentro], Y[dentro], np.full(dentro.sum(), 260.0)])
    t = m.ray.intersects_first(o, np.tile([0.0, 0.0, -1.0], (len(o), 1)))
    base = [i for i, n in enumerate(nomes) if n == "base"]
    for rot, mk in (("buraco", (t < 0) | np.isin(C[t], base)), ("costas", (t >= 0) & (m.face_normals[t][:, 2] < -0.05))):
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
    # 2. portas
    for c in dados["passagens"]:
        c = np.array(c) + [0, 0, 1.1]
        b = []
        for u, v in zip(c, c[1:]):
            L = np.linalg.norm(v - u)
            loc, _, it = m.ray.intersects_location([u], [(v - u) / L], multiple_hits=True)
            b += [(np.round(q, 1).tolist(), nomes[C[i]]) for q, i in zip(loc, it) if np.linalg.norm(q - u) < L]
        print(f"porta ({c[0][0]:.1f}; {c[0][1]:.1f}): {'livre' if not b else b}")
        mau += bool(b)
    # 3. chão por cima do topo da muralha
    solo = _c.junta([p for p in pecas if p[0].startswith(CHAO)])
    r = np.random.default_rng(18)
    Q = []
    for (nome, V, F), mt in zip(pecas, mats):
        if nome.startswith(("muralha", "porta_baixo")) and mt.startswith("topo_env"):
            q = V[F]
            a = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) / 2
            i = r.choice(len(q), int(a.sum() * 12) + 1, p=a / a.sum())
            Q.append(q[i].mean(1))
    Q = np.vstack(Q)
    acima = _c.queda(solo, Q[:, :2], 260.0) - Q[:, 2] > ACIMA
    print(f"topos: {len(Q)} pontos, {int(acima.sum())} com chão por cima", Q[acima][:6].round(1).tolist())
    mau += int(acima.sum())
    # 4. pé dos muros
    parede = _c.junta([p for p in pecas if not p[0].startswith(CHAO + ("base", "Lancis"))])
    b = json.loads((AQUI / "dados" / "fotogrametria.json").read_text())
    b = b["h_barbaca"]["passagem_cerca"]
    vaos = [np.array(c)[:, :2] for c in dados["passagens"]] + [(np.array(b["face_O"])[:, :2] + np.array(b["face_E"])[:, :2]) / 2]    # a entrada S da cerca
    foto = json.loads((AQUI / "dados" / "fotogrametria.json").read_text())
    recuos = [np.array(p_["dentro"]["centro"]) for p_ in foto["a_postigos"]] + [np.array(v["pe"])[:2] for v in foto["b_escadas_em_V"].values() if isinstance(v, dict) and "pe" in v]
    for nome, linha in dados["pes"].items():
        ln, ar, n_ = shapely.LineString(linha), [], 0
        for s in np.arange(0.4, ln.length - 0.4, 0.5):
            a, b = (np.array(ln.interpolate(s + d).coords[0]) for d in (-0.2, 0.2))
            q = (b - a) / max(np.linalg.norm(b - a), 1e-9)
            n = np.array([q[1], -q[0]])
            p = (a + b) / 2 + n * 0.15
            if min(np.linalg.norm(v - p, axis=1).min() for v in vaos) < 2.0:
                continue   # vão
            if min(np.linalg.norm(v - p) for v in recuos) < 0.75:
                continue   # postigo aberto ou pé de uma escada em V (o pano recua 0,9 m atrás da soleira)
            z = _c.queda(solo, p[None], 260.0)[0]
            n_ += 1
            # o raio parte de 45 cm da face, para não nascer dentro de uma pedra saliente
            loc, _, _ = parede.ray.intersects_location([[*(p + n * 0.3), z + 0.02]], [[*(-n), 0.0]], multiple_hits=False)
            if not len(loc) or np.linalg.norm(loc[:, :2] - p, axis=1).min() > 0.55:
                # encoberto por outra peça que ali assenta (torre pentagonal, plataforma, barbacã)?
                if _c.queda(parede, p[None], 260.0)[0] < z + 0.3:
                    ar.append((*p.round(1).tolist(), round(float(z), 1)))
        print(f"pé, {nome}: {len(ar)} pontos com fresta em {n_}", ar[:12])
        mau += len(ar)
    return 1 if mau else 0


if __name__ == "__main__":
    sys.exit(main())
