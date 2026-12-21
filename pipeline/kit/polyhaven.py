"""Texturas fotográficas da Poly Haven nos materiais que não são a pedra do monumento (21 dez. 2026).

Pedido do Tiago (21 dez. 2026): "colocar estas texturas nas maquetas atualizadas até ao momento, todas de uma vez",
só na madeira, ferro, telha, reboco e chão (calçada, terra e lancis; o asfalto e o saibro de 14 dez. ficam: a foto do asfalto tem fendas que se viam a repetir e a do saibro tem menos grão); a pedra das muralhas (silhares medidos em cada castelo) fica como está.

Corre-se no fim do construir.py, antes da exportação, e não mexe em geometria nenhuma:

    from kit import polyhaven
    polyhaven.aplicar(polyhaven.PADRAO)   # ou um dicionário próprio {material: textura}

Para cada material da lista que exista e esteja em uso:
- a cor média passa a ser a que o material já tinha (a cor lisa, ou a média da imagem que já tinha), por isso o tom
  medido nas fotografias do monumento não muda: a foto só dá o desenho (tábuas, telhas, cubos de granito);
- a rugosidade e a cor por vértice (sujidade, AO, variação do chão) ficam;
- as faces desse material ganham UV do mundo em metros (planta nas horizontais, ao longo da face nas verticais),
  com a escala real da foto (fotos/fontes.json); as outras faces do mesmo objeto não mudam.
"""
import bpy
import numpy as np
from PIL import Image

from .fotos import FONTES, PASTA, USADAS
from .geometria import normais
from .materiais import MATS, material
from .texturas import imagem

__all__ = ["aplicar", "PADRAO"]

# material -> (textura Poly Haven, px, saturação da foto, relevo, contraste)
MADEIRA = ("dark_wooden_planks", 512, 0.6, 2.0, 1.0)
PADRAO = {
    # madeira de portas, portões, postigos, escadas e tabuados
    "madeira": MADEIRA, "madeira_escura": MADEIRA, "madeira_porta": MADEIRA, "madeira_porta_canto": MADEIRA,
    "madeira_postigo": MADEIRA, "madeira_igreja": MADEIRA, "madeira_verde": MADEIRA, "madeira_azul": MADEIRA,
    "madeira_escada": MADEIRA, "tabuado": MADEIRA, "tabuado_traicao": MADEIRA, "folha_traicao": MADEIRA,
    "madeira_porta_fonte": MADEIRA, "madeira_porta_sol": MADEIRA, "madeira_porta_traicao": MADEIRA,
    # ferro velho
    "ferro_ferrugem": ("rusty_metal_02", 512, 0.5, 1.0, 0.8),
    # telha lisa que ainda não tinha textura (a de canudo desenhada fica)
    "telha": ("clay_roof_tiles", 512, 0.6, 3.0, 1.0), "telha_cone": ("clay_roof_tiles", 512, 0.6, 3.0, 1.0),
    "telha_cumeeira": ("clay_roof_tiles", 512, 0.6, 3.0, 1.0), "cumeeira_torre": ("clay_roof_tiles", 512, 0.6, 3.0, 1.0),
    "cumeeira_igreja": ("clay_roof_tiles", 512, 0.6, 3.0, 1.0),
    # cal e reboco
    "cal": ("white_stucco", 512, 0.3, 1.5, 1.0), "reboco": ("worn_plaster_wall", 512, 0.3, 1.5, 0.8),
    "lapa_reboco": ("worn_plaster_wall", 512, 0.3, 1.5, 0.8),
    # chão: calçada de cubos, terra batida e lancis de granito (o saibro desenhado tinha mais grão do que a foto)
    "chao_calcada": ("square_cobblestone", 1024, 0.4, 5.0, 1.7), "calcada": ("square_cobblestone", 1024, 0.4, 5.0, 1.7),
    "chao_terra": ("park_dirt", 1024, 0.4, 2.0, 1.0),
    "lancil": ("rock_01", 512, 0.3, 2.0, 1.0),
}


# materiais que já tinham textura desenhada e que passam à foto (os outros só mudam se eram lisos)
TROCAR_TEXTURA = {"chao_calcada", "calcada", "chao_terra", "lapa_reboco"}


def _bsdf(mt):
    return next((n for n in mt.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None) if mt.use_nodes else None


def _cor_media(mt):
    """Cor média sRGB do material: da imagem ligada à cor de base, ou a cor lisa."""
    bsdf = _bsdf(mt)
    img = next((n.image for n in mt.node_tree.nodes if n.type == "TEX_IMAGE" and n.image is not None
                and n.image.colorspace_settings.name != "Non-Color"), None) if mt.use_nodes else None
    if img is not None and img.size[0] > 0:
        px = np.empty(img.size[0] * img.size[1] * 4, np.float32)
        img.pixels.foreach_get(px)
        lin = np.clip(px.reshape(-1, 4)[:, :3], 0, 1) ** 2.2
        return tuple(float(c) for c in lin.mean(0) ** (1 / 2.2))
    c = bsdf.inputs["Base Color"].default_value if bsdf else mt.diffuse_color
    return tuple(float(max(x, 0.0)) ** (1 / 2.2) for x in c[:3])


def _uv_faces(ob, indices, metros):
    """UV do mundo em metros/`metros` só nas faces com o material de índice em `indices`."""
    me = ob.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    uv = next((u for u in me.uv_layers if u.active_render), me.uv_layers.active)
    nl, nf = len(me.loops), len(me.polygons)
    if nf == 0:
        return
    mi = np.empty(nf, int)
    me.polygons.foreach_get("material_index", mi)
    sel = np.isin(mi, list(indices))
    if not sel.any():
        return
    m = np.array(ob.matrix_world)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    vi = np.empty(nl, int)
    me.loops.foreach_get("vertex_index", vi)
    nrm = np.empty(nf * 3)
    me.polygons.foreach_get("normal", nrm)
    nrm = nrm.reshape(-1, 3) @ np.linalg.inv(m[:3, :3])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-9)
    lt = np.empty(nf, int)
    me.polygons.foreach_get("loop_total", lt)
    pol = np.repeat(np.arange(nf), lt)
    n, p = nrm[pol], co[vi]
    hz = np.abs(n[:, 2]) > 0.7
    h = np.maximum(np.hypot(n[:, 0], n[:, 1]), 1e-6)
    u = np.where(hz, p[:, 0], (p[:, 0] * -n[:, 1] + p[:, 1] * n[:, 0]) / h)
    v = np.where(hz, p[:, 1], p[:, 2])
    novo = np.stack([u, v], 1) / metros
    atual = np.empty(nl * 2, np.float32)
    uv.data.foreach_get("uv", atual)
    atual = atual.reshape(-1, 2)
    lsel = sel[pol]
    atual[lsel] = novo[lsel]
    uv.data.foreach_set("uv", atual.ravel().astype(np.float32))


_BASE = {}
VERTICAIS = {"dark_wooden_planks"}


def _foto(tid, px, metros, cor, contraste, sat):
    """A foto `tid` em px x px (uma repetição = o tamanho real da foto), recolorida para a cor média `cor` (sRGB):
    luminância relativa à média ** contraste, cor própria de cada pixel reduzida a `sat`. Mais simples e muito mais
    rápida do que fotos.textura_foto (sem limpeza de buracos por mediana: estas fotos não os têm)."""
    k = (tid, px, contraste, sat)
    if k not in _BASE:
        USADAS.add(tid)
        f = Image.open(PASTA / f"{tid}_cor.jpg").convert("RGB").resize((px, px), Image.LANCZOS)
        f = (np.asarray(f, float) / 255.0) ** 2.2
        r = np.asarray(Image.open(PASTA / f"{tid}_relevo.png").convert("L").resize((px, px), Image.LANCZOS), float) / 255
        lum = f @ np.array([0.2126, 0.7152, 0.0722])
        lo, hi = np.quantile(lum, [0.01, 0.99])
        f = f * (np.clip(lum, lo, hi) / np.maximum(lum, 1e-4))[..., None]
        lum = np.clip(lum, lo, hi)
        croma = f / np.maximum(lum[..., None], 1e-4)
        croma = 1 + (croma / croma.reshape(-1, 3).mean(0) - 1) * sat
        x = ((lum / lum.mean()) ** contraste)[..., None] * croma
        x, r = x / x.reshape(-1, 3).mean(0), r
        if tid in VERTICAIS:  # tábuas ao alto (portas e portões); nos soalhos tanto faz
            x, r = np.rot90(x).copy(), np.rot90(r).copy()
        _BASE[k] = (x, r)
    x, r = _BASE[k]
    return np.clip(x * np.array(cor, float) ** 2.2, 0, 1) ** (1 / 2.2), r


def _reescalar(ob, indices, fator):
    """Multiplica as UV das faces com o material por `fator` (o chão já tinha UV em metros, às vezes ao longo da
    rua: mantém-se a direção e muda só o tamanho)."""
    me = ob.data
    if not me.uv_layers:
        return False
    uv = next((u for u in me.uv_layers if u.active_render), me.uv_layers.active)
    nl, nf = len(me.loops), len(me.polygons)
    mi = np.empty(nf, int)
    me.polygons.foreach_get("material_index", mi)
    lt = np.empty(nf, int)
    me.polygons.foreach_get("loop_total", lt)
    lsel = np.repeat(np.isin(mi, list(indices)), lt)
    a = np.empty(nl * 2, np.float32)
    uv.data.foreach_get("uv", a)
    a = a.reshape(-1, 2)
    a[lsel] *= fator
    uv.data.foreach_set("uv", a.ravel())
    return True


def aplicar(lista=None, so=None, excluir=()):
    """Troca os materiais de `lista` ({material: (textura, px, saturação, relevo, contraste)}, por omissão PADRAO)
    pela foto recolorida com a cor média de cada um. `so`: só estes nomes; `excluir`: estes ficam (calçada em leque ou em fiadas desenhada pelas fotos). Devolve {material: textura} do que mudou."""
    lista = PADRAO if lista is None else lista
    feitos = {}
    for nome, (tid, px, sat, relevo, contraste) in lista.items():
        if (so is not None and nome not in so) or nome in excluir:
            continue
        mt = bpy.data.materials.get(nome)
        if mt is None or mt.users == 0 or tid not in FONTES:
            continue
        donos = [(ob, [i for i, s in enumerate(ob.material_slots) if s.material is mt])
                 for ob in bpy.data.objects if ob.type == "MESH"]
        donos = [(ob, ix) for ob, ix in donos if ix]
        if not donos:
            continue
        cor = _cor_media(mt)
        bsdf = _bsdf(mt)
        rug = float(bsdf.inputs["Roughness"].default_value) if bsdf else 0.9
        vcor = mt.use_nodes and any(n.type == "VERTEX_COLOR" for n in mt.node_tree.nodes)
        metros = float(FONTES[tid]["metros"][0])
        tinha = mt.use_nodes and any(n.type == "TEX_IMAGE" for n in mt.node_tree.nodes)
        if tinha and nome not in TROCAR_TEXTURA:
            continue  # textura própria já desenhada (telha de canudo, lajes...): fica
        faces = sum(sum(1 for f in ob.data.polygons if f.material_index in ix) for ob, ix in donos)
        if faces < 500:  # material pequeno (uma porta, um troço de calçada): imagem mais leve
            px = min(px, 512)
        t, a = _foto(tid, px, metros, cor, contraste, sat)
        # UV já em metros (chão do kit: material com "metros"): só se muda a escala, a direção fica
        m_antes = float(mt["metros"]) if "metros" in mt.keys() else None
        nm = imagem(f"ph_{nome}_n", normais(a, relevo * px / 1024))
        novo = material(f"ph_{nome}", (1, 1, 1), rug, imagem(f"ph_{nome}", t), vcor=vcor, normal=nm, forca=0.8)
        for k in [k for k in mt.keys() if not k.startswith("_")]:
            novo[k] = mt[k]
        novo["metros"] = metros
        vistos = set()
        for ob, ix in donos:
            if ob.data.name not in vistos:
                if not (m_antes and _reescalar(ob, ix, m_antes / metros)):
                    _uv_faces(ob, ix, metros)
                vistos.add(ob.data.name)
            for i in ix:
                ob.material_slots[i].material = novo
        for me in bpy.data.meshes:  # malhas sem objeto (ou com o material na malha e não no objeto)
            for i, m_ in enumerate(me.materials):
                if m_ is mt:
                    me.materials[i] = novo
        bpy.data.materials.remove(mt)
        novo.name = nome
        MATS[nome] = novo
        feitos[nome] = tid
    return feitos
