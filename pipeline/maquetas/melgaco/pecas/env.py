"""Envolvente do castelo de Melgaço: chão, afloramentos, muralha da vila e portas, exterior, casas e vegetação."""
import time

import bmesh
import numpy as np
import shapely
from mathutils.bvhtree import BVHTree

from . import afloramentos, casas, env_materiais, env_planta as ep, exterior, terreno, vegetacao, vila


class Contexto:
    """O que as peças da envolvente recebem do construir.py. `classes`, `Z`, `chao` e `rochas_medidas` são do terreno."""

    def __init__(self, MATS, GRUPOS, MEDIDAS, recinto, cerca, torre):
        self.MATS, self.GRUPOS, self.MEDIDAS = MATS, GRUPOS, MEDIDAS
        self.recinto, self.cerca, self.torre = recinto, cerca, torre
        self.dentro_penedos = []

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
    tirar_enterrado(ctx)


def tirar_enterrado(ctx):
    """Apaga das peças da envolvente as pedras que ficaram inteiras debaixo do chão feito: não se veem e só pesam."""
    chao = [o for g in ctx.GRUPOS.values() for o in g.children_recursive if o.type == "MESH" and o.name.startswith(("Chao", "Afloramentos"))]
    V, F = [], []
    for o in chao:
        n = len(V)
        V += [tuple(o.matrix_world @ v.co) for v in o.data.vertices]
        F += [tuple(n + i for i in q.vertices) for q in o.data.polygons]
    arv = BVHTree.FromPolygons(V, F)
    tirados = 0
    for g in ctx.GRUPOS.values():
        for o in g.children_recursive:
            if o.type != "MESH" or o.name.split(".")[0] not in ("muralha", "porta_baixo", "Escadarias", "Floreiras", "Lancis", "Largo_porta_norte"):
                continue
            bm = bmesh.new()
            bm.from_mesh(o.data)
            baixo, cota = {}, {}
            for v in bm.verts:
                p = o.matrix_world @ v.co
                h = arv.ray_cast((p.x, p.y, 400.0), (0, 0, -1))[0]
                cota[v] = None if h is None else (o.matrix_world.inverted() @ h).z
                baixo[v] = None if h is None else p.z < h.z + 0.005      # sem chão por baixo (recorte dos muros): não conta
            # peças ligadas, com os vértices do mesmo sítio juntos (as faces planas não partilham vértices)
            pai = {}

            def raiz(a):
                while pai.setdefault(a, a) != a:
                    pai[a] = pai[pai[a]]
                    a = pai[a]
                return a
            ch = {v: tuple(round(c, 4) for c in v.co) for v in bm.verts}
            for f in bm.faces:
                k = [raiz(ch[v]) for v in f.verts]
                for b in k[1:]:
                    pai[raiz(b)] = raiz(k[0])
            vivo = {raiz(ch[v]) for v in bm.verts if baixo[v] is False}
            enterrado = {raiz(ch[v]) for v in bm.verts if baixo[v]} - vivo
            if o.name.startswith("Escadarias"):      # tardoz do muro do terreiro: a pedra quase toda na terra também sai
                terreiro = shapely.LineString(ep.SUPORTES["terreiro"][0]).buffer(1.0)
                conta = {}
                for v in bm.verts:
                    if baixo[v] is not None:
                        conta.setdefault(raiz(ch[v]), []).append(baixo[v])
                enterrado |= {k for k, b in conta.items() if np.mean(b) >= 0.6 and terreiro.contains(shapely.Point(k[:2]))}
            fora = {f for v in bm.verts if raiz(ch[v]) in enterrado for f in v.link_faces}
            # e as faces soltas com 25 cm de terra por cima em todos os cantos, mesmo que a pedra apareça mais acima
            fora |= {f for f in bm.faces if all(cota[v] is not None and v.co.z < cota[v] - 0.25 for v in f.verts)}
            # e as que ficam inteiras dentro de um penedo
            Q = np.array([o.matrix_world @ v.co for v in bm.verts])
            bm.verts.index_update()
            vs = list(bm.verts)
            for d in ctx.dentro_penedos:
                k = d(Q)
                if k.any():
                    fora |= {f for i in np.flatnonzero(k) for f in vs[i].link_faces if all(k[v.index] for v in f.verts)}
            tirados += len(fora)
            if fora:
                bmesh.ops.delete(bm, geom=list(fora), context="FACES")
                bm.to_mesh(o.data)
            bm.free()
    print("  envolvente: faces enterradas tiradas:", tirados)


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
