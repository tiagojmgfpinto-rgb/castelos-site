"""Acabamento da 0.8. Na fase da forma: pedra fotografada (kit.fotos) num material por elemento e o solo natural numa só
textura (dados/solo.jpg, a cor limpa por classe, sem ortofoto drapeada) com grão de erva por cima."""
import hashlib
import json
import math
from pathlib import Path

import bpy
import numpy as np
from PIL import Image

from kit import fotos, solo
from kit.geometria import normais
from kit.materiais import MATS, material
from kit.texturas import imagem

from . import base as b
from .base import K

AQUI = Path(__file__).resolve().parents[1]
CACHE = AQUI / "saida" / "cache"
MEIO = 470.0                 # solo.jpg cobre x e y de -470 a 470
hexa = lambda c: tuple(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))  # noqa: E731


def guardar(chave, faz):
    """Cor e relevo de uma imagem, da cache em saida/ ou acabados de fazer."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{hashlib.md5(json.dumps(chave, sort_keys=True, default=str).encode()).hexdigest()[:16]}.npz"
    if f.exists():
        d = np.load(f)
        fotos.USADAS.update(d["fotos"].tolist())
        return d["cor"].astype(np.float32) / 255, d["rel"].astype(np.float32) / 65535
    antes = set(fotos.USADAS)
    fotos.USADAS.clear()
    cor, rel = faz()
    usadas = sorted(fotos.USADAS)
    fotos.USADAS.update(antes)
    rel = (rel - rel.min()) / max(np.ptp(rel), 1e-6)
    np.savez_compressed(f, cor=(np.clip(cor, 0, 1) * 255).round().astype(np.uint8), rel=(rel * 65535).astype(np.uint16), fotos=np.array(usadas, dtype=str))
    return cor.astype(np.float32), rel.astype(np.float32)


def foto(nome, tid, n, metros, forca, **kw):
    n = 128 if K.RASCUNHO else n
    t, a = guardar([tid, n, metros, kw], lambda: fotos.textura_foto(tid, n=n, metros=metros, **kw))
    nm = imagem(f"{nome}_normal", normais(a, forca))
    nm.colorspace_settings.name = "Non-Color"
    return imagem(nome, t), nm


def materiais():
    """Um material por elemento (G18); as cores finas acertam-se na fase completa."""
    alv = foto("alvenaria", "old_stone_wall", 1024, 6.0, 2.5, cor=hexa("#7a6d5e"), contraste=0.85, metros_foto=3.0, mosaico=1.5, liquen=0.05,
               liquen_cor=(0.80, 0.79, 0.74), semente=31)
    can = foto("cantaria", "stone_brick_wall_001", 1024, 4.0, 2.5, cor=(0.62, 0.62, 0.62), contraste=0.8, saturacao=0.35, metros_foto=4.0, semente=32)

    def pedra(nome, par, cor, media):
        f = [min(c / media_, 1.0) for c, media_ in zip(hexa(cor), media)]
        mt = material(nome, (1, 1, 1), 0.93, par[0], normal=par[1])
        if max(abs(x - 1) for x in f) > 0.01:         # a mesma imagem tingida (baseColorFactor)
            nt = mt.node_tree
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
            mix.inputs["Factor"].default_value = 1.0
            mix.inputs[7].default_value = (*[c ** 2.2 for c in f], 1)
            tx = next(n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image == par[0])
            nt.links.new(tx.outputs["Color"], mix.inputs[6])
            nt.links.new(mix.outputs[2], nt.nodes["Principled BSDF"].inputs["Base Color"])
    ma, mc = hexa("#7a6d5e"), (0.62, 0.62, 0.62)
    for nome, cor in (("alvenaria", "#7a6d5e"), ("parapeito", "#73675a"), ("muro_interior", "#6f6457"), ("guarda", "#786d5f")):
        pedra(nome, alv, cor, ma)
    for nome, cor in (("cantaria", "#998463"), ("cordao", "#8a7f6e"), ("capa", "#8d8474"), ("cunhal", "#857a6a"), ("guarita", "#9e9a93"), ("tunel", "#6d6353"), ("laje", "#9b958c"),
                      ("aduela", "#9c8765"), ("relevo_fundo", "#6b5c45")):
        pedra(nome, can, cor, mc)
    # armas, bolas e remates: granito lavrado, claro de líquen, sem a textura dos silhares por cima do relevo
    material("relevo", hexa("#a39a88"), 0.95)
    material("calcada_peca", hexa("#8b837a"), 0.95)
    MATS["calcada"] = MATS["calcada_peca"]
    material("sombra", (0.07, 0.065, 0.06), 1.0)
    material("ferro", (0.16, 0.17, 0.18), 0.5)
    material("madeira_verde", (0.16, 0.33, 0.26), 0.7)
    material("madeira_azul", hexa("#4f7f88"), 0.7)
    material("cinza_viz", (0.74, 0.74, 0.73), 0.9)
    material("base", (0.33, 0.26, 0.20), 0.95)


def _solo_img():
    n = 1024 if K.RASCUNHO else 4096

    def faz():
        t = np.asarray(Image.open(AQUI / "dados" / "solo.jpg").convert("RGB").resize((n, n), Image.BICUBIC), np.float32) / 255
        e = np.asarray(solo.textura_erva_fina(512, 8.0, 19)[0], np.float32)
        g = e.mean(-1) / e.mean()
        px = n / (2 * MEIO)
        i = (np.arange(n) / px / 8.0 * 512).astype(int) % 512
        return np.clip(t * (1 + (g[np.ix_(i, i)][..., None] - 1) * 0.45), 0, 1), np.zeros((8, 8))
    return guardar(["solo", n, (AQUI / "dados" / "solo.jpg").stat().st_mtime], faz)[0]


def solo_natural(pecas, terraplenos, cortes=()):
    """As classes naturais e as faixas de terra atrás das capas num só objeto: `chao_solo` (planta) e `chao_encosta` nas
    faces a mais de 40° do lado de fora das muralhas, com a UV ao longo da encosta."""
    V, F, n0 = [], [], 0
    liso = []                    # os cortes das canhoneiras e as faixas de terra levam sempre o solo: sem riscas de outra cor
    for i, (v, f) in enumerate(pecas):
        liso.append(np.full(len(f), i in cortes))
        V.append(np.asarray(v, float)), F.append(np.asarray(f) + n0)
        n0 += len(v)
    for lin, oc, zb, ob, zi, fundo, _ in terraplenos:
        k = len(lin)
        A = np.column_stack([K.desvio(lin, -np.asarray(oc)), zb])
        B = np.column_stack([K.desvio(lin, -np.asarray(ob)), zi])
        C = np.column_stack([B[:, :2], fundo])
        V += [A, B, C]
        i = np.arange(k - 1)
        # o traçado corre com o exterior à direita: (A = capa, B = dentro) vira-se para cima
        a0, a1, b0, b1, c0, c1 = n0 + i, n0 + i + 1, n0 + k + i, n0 + k + i + 1, n0 + 2 * k + i, n0 + 2 * k + i + 1
        F += [np.stack(t, 1) for t in ((a0, a1, b1), (a0, b1, b0), (b0, b1, c1), (b0, c1, c0))]
        n0 += 3 * k
    liso.append(np.ones(sum(map(len, F)) - sum(map(len, liso)), bool))
    V, F, liso = np.vstack(V), np.vstack(F), np.concatenate(liso)
    # vértices iguais (bordos entre classes) unem-se
    u, inv = np.unique(np.round(V * 500).astype(np.int64), axis=0, return_inverse=True)
    P = np.zeros((len(u), 3))
    P[inv.ravel()] = V
    F = inv.ravel()[F]
    bom = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    F, liso = F[bom], liso[bom]
    me = bpy.data.meshes.new("chao_solo")
    me.vertices.add(len(P))
    me.vertices.foreach_set("co", P.astype(np.float32).ravel())
    me.loops.add(F.size)
    me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", (np.arange(len(F)) * 3).astype(np.int32))
    me.update(calc_edges=True)
    q = P[F]
    nr = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    nr /= np.maximum(np.linalg.norm(nr, axis=1), 1e-12)[:, None]
    pique = np.abs(nr[:, 2]) < math.cos(math.radians(50))
    ing = pique & ~liso
    t = _solo_img()
    material("chao_solo", (1, 1, 1), 0.97, imagem("chao_solo", t[::-1]))
    te = guardar(["encosta", 512], lambda: solo.textura_erva_fina(512, 8.0, 19))[0]
    k = np.array(hexa("#837858")) / te.reshape(-1, 3).mean(0)
    material("chao_encosta", (1, 1, 1), 0.98, imagem("chao_encosta", np.clip(te * k, 0, 1)))
    me.materials.append(MATS["chao_solo"]), me.materials.append(MATS["chao_encosta"])
    me.polygons.foreach_set("material_index", ing.astype(np.int32))
    me.polygons.foreach_set("use_smooth", (~pique).tolist())
    p, n3 = q.reshape(-1, 3), np.repeat(nr, 3, 0)
    uv = (p[:, :2] + MEIO) / (2 * MEIO)
    h = np.maximum(np.hypot(n3[:, 0], n3[:, 1]), 1e-6)
    i = np.repeat(ing, 3)
    uv[i] = np.column_stack([(p[:, 0] * -n3[:, 1] + p[:, 1] * n3[:, 0]) / h, p[:, 2] / h])[i] / 8.0
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())
    ob = bpy.data.objects.new("Chao_solo", me)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent, ob["elemento"] = K.GRUPOS["Terreno"], "terreno"
    print(f"  chão natural: {len(F)} triângulos, {int(ing.sum())} em encosta")


def vestir(ob):
    """A UV corrida dos panos varridos (camada "Corrida", em metros) entra na UV da textura."""
    me = ob.data
    c = me.uv_layers.get("Corrida")
    if c is None:
        return
    n = len(me.loops)
    q, u = np.empty(n * 2, np.float32), np.empty(n * 2, np.float32)
    c.data.foreach_get("uv", q)
    m = next(x for x in me.uv_layers if x.name != "Corrida")
    m.data.foreach_get("uv", u)
    esc = {"Escarpas": 6.0}.get(ob.name, 4.0)
    ok = np.isfinite(q)
    u[ok] = q[ok] / esc
    nome = m.name
    m.data.foreach_set("uv", u)
    me.uv_layers.remove(me.uv_layers["Corrida"])
    me.uv_layers.active = me.uv_layers[nome]
    me.uv_layers[nome].active_render = True


def vestir_tudo():
    for ob in list(bpy.data.objects):
        if ob.type == "MESH":
            vestir(ob)
