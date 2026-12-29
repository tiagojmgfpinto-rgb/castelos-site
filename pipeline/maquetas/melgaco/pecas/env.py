"""Envolvente do castelo de Melgaço: chão, afloramentos, muralha da vila e portas, exterior, casas e vegetação."""
import time

import numpy as np

from . import afloramentos, casas, env_materiais, env_planta as ep, exterior, terreno, vegetacao, vila


class Contexto:
    """O que as peças da envolvente recebem do construir.py. `classes`, `Z`, `chao` e `rochas_medidas` são do terreno."""

    def __init__(self, MATS, GRUPOS, MEDIDAS, recinto, cerca, torre):
        self.MATS, self.GRUPOS, self.MEDIDAS = MATS, GRUPOS, MEDIDAS
        self.recinto, self.cerca, self.torre = recinto, cerca, torre

    def anotar(self, chave, **v):
        self.MEDIDAS.setdefault(chave, {}).update(v)


def construir(ctx, so=None):
    quer = lambda n: so is None or n in so  # noqa: E731
    env_materiais.criar()
    t = time.time()
    terreno.construir(ctx)
    print("  envolvente: terreno", round(time.time() - t, 1), "s")
    for nome, f in PECAS:
        if quer(nome):
            t = time.time()
            f(ctx)
            print("  envolvente:", nome, round(time.time() - t, 1), "s")


PECAS = [("afloramentos", afloramentos.construir), ("vila", vila.construir), ("casas", casas.construir), ("exterior", exterior.construir), ("vegetacao", vegetacao.construir)]


def ancoras():
    """Pontos (x, y, z) das placas da muralha e das duas portas da vila."""
    F, _, topo = vila.linhas()
    i = len(F) * 40 // 100
    pb, pn = vila.face_pb().pos(vila.PB_CU, 0.0, 0.3), vila.PN["centro_fora"]
    return {"muralha": (float(F[i][0]), float(F[i][1]), float(topo[i]) + 2.0), "porta_baixo": (float(pb[0]), float(pb[1]), 186.2),
            "porta_carvalho": (float(pn[0]), float(pn[1]), 192.2)}


def verificacao(ctx):
    """O que o verificar_chao.py precisa: os eixos das duas portas da vila (de fora para dentro, à cota do chão) e as linhas do
    pé dos muros com a normal para o lado de onde se vê."""
    a, b = (np.array(vila.PN[k], float) for k in ("centro_fora", "centro_dentro"))
    e = (a - b) / np.linalg.norm(a - b)
    Q = vila.face_pb()
    eixos = [(a + e * 1.0, b - e * 1.0), (Q.pos(vila.PB_CU, 0, 1.0)[:2], Q.pos(vila.PB_CU, 0, -vila.PB_PROF - 1.0)[:2])]
    F, D, _ = vila.linhas()
    linha = lambda g: np.asarray(g.exterior.coords if g.exterior.is_ccw else g.exterior.coords[::-1])[:, :2].tolist()  # noqa: E731
    return {"passagens": [[[float(p[0]), float(p[1]), float(ctx.chao(*p))] for p in (u + (v - u) * k / 8 for k in range(9))] for u, v in eixos],
            "pes": {"cerca_fora": linha(ctx.cerca), "cerca_dentro": linha(ctx.recinto)[::-1], "vila_fora": F.tolist(), "vila_dentro": D[::-1].tolist()}}
