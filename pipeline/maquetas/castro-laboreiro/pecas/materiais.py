"""Materiais de Castro Laboreiro. Cada pedra é um volume próprio, por isso a textura da pedra é só o grão do granito:
as juntas são geometria. As cores são as medidas nas condições (M01 pedra, M02 rocha, M03 erva, M04 terra)."""

import math

import bpy
import numpy as np

from kit import solo
from kit.chao_blender import pfbm
from kit.fotos import textura_foto
from kit.texturas import fbm, imagem

MATS = {}
COR_PEDRA = (0.60, 0.60, 0.59)
COR_CANTARIA = (0.72, 0.71, 0.68)
PALETA_CHAO = {
    "erva": {"cor": (0.80, 0.61, 0.40), "textura": "erva_tufos"},
    "mato": {"cor": (0.36, 0.38, 0.25)},
    "terra": {"cor": (0.82, 0.77, 0.66)},
}


def normais(alt, forca):
    """Mapa de normais (espaço tangente, convenção do glTF) a partir de um mapa de alturas periódico."""
    gx = (np.roll(alt, -1, 1) - np.roll(alt, 1, 1)) * forca
    gy = (np.roll(alt, -1, 0) - np.roll(alt, 1, 0)) * forca
    nv = np.stack([-gx, -gy, np.ones_like(alt)], 2)
    nv /= np.linalg.norm(nv, axis=2, keepdims=True)
    return nv * 0.5 + 0.5


def material(nome, cor, rug=0.9, tex=None, vcor=False, normal=None, forca=1.0, metal=0.0):
    mt = bpy.data.materials.new(nome)
    mt.use_nodes = True
    nt = mt.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*[c ** 2.2 for c in cor], 1)
    bsdf.inputs["Roughness"].default_value = rug
    bsdf.inputs["Metallic"].default_value = metal
    if normal is not None:
        normal.colorspace_settings.name = "Non-Color"
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = normal
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = forca
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    fontes = []
    if tex is not None:
        ti = nt.nodes.new("ShaderNodeTexImage")
        ti.image = tex
        fontes.append(ti.outputs["Color"])
    if vcor:
        va = nt.nodes.new("ShaderNodeVertexColor")
        va.layer_name = "Col"
        fontes.append(va.outputs["Color"])
    if len(fontes) == 2:
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        nt.links.new(fontes[0], mix.inputs[6])
        nt.links.new(fontes[1], mix.inputs[7])
        nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    elif fontes:
        nt.links.new(fontes[0], bsdf.inputs["Base Color"])
    MATS[nome] = mt
    return mt


def textura_erva_tufos(n=1024, metros=8.0, semente=19):
    """Erva seca com tufos: a erva fina do kit com manchas de 0,3 a 1,2 m mais verdes e mais escuras, claros de palha
    e alguma terra à vista (foto 30). Média 1 por canal."""
    t, alt = solo.textura_erva_fina(n=n, metros=metros, semente=semente)
    tufo = pfbm(n, max(4, int(metros * 1.6)), semente + 40, 3)
    largo = pfbm(n, max(2, int(metros / 2.5)), semente + 41, 3)
    verde = np.clip((tufo - 0.50) / 0.12, 0, 1) * np.clip((largo - 0.30) / 0.3, 0.4, 1)
    seco = np.clip((0.42 - tufo) / 0.12, 0, 1)
    t = t * (1 - 0.8 * verde[..., None]) + t * np.array([0.72, 0.88, 0.62]) * 0.8 * verde[..., None]
    t = t * (1 - 0.35 * seco[..., None]) + t * np.array([1.10, 1.05, 0.95]) * 0.35 * seco[..., None]
    t = t * (0.90 + 0.20 * largo)[..., None]
    alt = alt + 0.4 * verde - 0.2 * seco
    return np.clip(t / t.reshape(-1, 3).mean(0), 0, 2.5), alt


def _material_tufo(nome, hastes, abre, cor, semente, n=256):
    """Raminho: hastes finas a abrir em leque, com recorte (alfa), multiplicadas pela cor por vértice."""
    r = np.random.default_rng(semente)
    im = np.zeros((n, n, 4), np.float32)
    im[..., :3] = cor
    for _ in range(hastes):
        x0, ab = 0.5 + r.normal(0, 0.05 + 0.5 * (0.3 - abre)), r.normal(0, abre)
        alto, tom = r.uniform(0.55, 0.98) * (1 - 0.25 * min(abs(ab), 1)), r.uniform(0.65, 1.25)
        for t in np.linspace(0, 1, 2 * n):
            x, y = x0 + ab * t ** 1.4 + 0.012 * math.sin(t * 9 + ab * 40), t * alto
            i, j = int(y * (n - 1)), int(x * (n - 1))
            e = 1 if t < 0.75 else 0
            if 0 <= j - e and j + e < n - 1:
                im[i, j - e:j + e + 1, :3] = np.array(cor) * tom * (0.75 + 0.35 * t)
                im[i, j - e:j + e + 1, 3] = 1.0
    img = bpy.data.images.new(nome, n, n, alpha=True)
    img.pixels.foreach_set(np.clip(im, 0, 1).ravel())
    img.file_format = "PNG"
    img.pack()
    mt = material(nome, (1, 1, 1), 0.95, img, True)
    nt = mt.node_tree
    ti = next(q for q in nt.nodes if q.type == "TEX_IMAGE")
    corte = nt.nodes.new("ShaderNodeMath")   # alfa > 0,5: o exportador grava alphaMode MASK
    corte.operation = "GREATER_THAN"
    corte.inputs[1].default_value = 0.5
    nt.links.new(ti.outputs["Alpha"], corte.inputs[0])
    nt.links.new(corte.outputs[0], nt.nodes["Principled BSDF"].inputs["Alpha"])
    mt.use_backface_culling = True   # cada raminho tem duas caras, para a luz ser a mesma dos dois lados
    return mt


def criar():
    solo.TEXTURAS["erva_tufos"] = (textura_erva_tufos, 8.0, 1024, 512, 2.2, 0.7)
    gran, alt_g = textura_foto("rock_01", n=1024, metros=4.0, cor=(0.86, 0.86, 0.86), contraste=0.9, saturacao=0.15,
                               liquen=0.10, liquen_cor=(0.95, 0.97, 0.92), semente=112)
    nrm = imagem("granito_normal", normais(alt_g, 5.0))
    material("pedra", (1, 1, 1), 0.92, imagem("pedra", np.clip(gran * np.array(COR_PEDRA) / 0.86, 0, 1)), True, nrm, 0.8)
    material("cantaria", (1, 1, 1), 0.9, imagem("cantaria", np.clip(gran * np.array(COR_CANTARIA) / 0.86, 0, 1)), True, nrm, 0.6)
    material("junta", (0.33, 0.32, 0.29), 1.0)
    ada, alt_a = solo.textura_saibro_fino(n=1024, metros=6.0)
    material("adarve", (1, 1, 1), 0.97, imagem("adarve", np.clip(ada * np.array((0.76, 0.72, 0.64)), 0, 1)), False,
             imagem("adarve_normal", normais(alt_a, 4.0)), 0.7)
    # o grão da foto de granito em mosaico, com manchas largas de líquen; as fendas são geometria, não desenho
    roc, alt_r = textura_foto("rock_01", n=1024, metros=8.0, cor=(0.72, 0.72, 0.71), contraste=1.0, saturacao=0.15,
                              variacao=0.12, liquen=0.05, liquen_cor=(0.86, 0.87, 0.82), semente=71, mosaico=1.6)
    manchas = pfbm(1024, 5, 73, 5)[..., None]
    fino = pfbm(1024, 40, 74, 4)[..., None]
    roc = roc * (0.82 + 0.36 * manchas) * (1 - 0.16 * np.clip((fino - 0.46) / 0.25, 0, 1) * np.clip((manchas - 0.35) / 0.3, 0, 1))
    roc = roc + 0.10 * np.clip((0.46 - fino) / 0.22, 0, 1) * np.clip((0.55 - manchas) / 0.2, 0, 1)
    material("rocha_aflora", (1, 1, 1), 0.9, imagem("rocha_aflora", np.clip(roc, 0, 1)), True,
             imagem("rocha_aflora_normal", normais(alt_r, 5.0)), 0.8)
    material("fundo_escuro", (0.07, 0.065, 0.06), 1.0)
    material("cal", (0.95, 0.95, 0.93), 0.8)
    material("base", (0.33, 0.26, 0.20), 0.95)
    material("agua", (0.10, 0.12, 0.11), 0.12)
    material("ferro", (0.24, 0.25, 0.26), 0.55)
    material("corrimao", (0.42, 0.29, 0.21), 0.7)       # tubo castanho da subida norte (fotos 64 e 69)
    material("chapa", (0.60, 0.63, 0.64), 0.4)
    material("madeira_porta_sol", (0.31, 0.50, 0.48), 0.85, vcor=True)
    material("madeira_porta_traicao", (0.18, 0.31, 0.27), 0.85, vcor=True)
    _material_tufo("giesta", 150, 0.30, (0.60, 0.62, 0.42), 61)
    _material_tufo("erva_alta", 90, 0.16, (0.80, 0.70, 0.48), 62)
    return MATS


def tom_rocha(V, N):
    """Tom da rocha por vértice: cinzento, mais claro em cima (líquen e sol), mais escuro nas faces que correm água."""
    x, y, z = V.T
    a = fbm(x + z * 0.7, y - z * 0.6, 5.0, 301)
    b = fbm(x * 1.0 + z, y + z * 1.3, 1.3, 311)
    v = 0.98 + 0.16 * (a - 0.5) + 0.22 * (b - 0.5) + 0.05 * np.clip(N[:, 2], -1, 1)
    esc = np.clip((0.36 - b) / 0.10, 0, 1) * np.clip(1.1 - N[:, 2], 0, 1)
    v = v * (1 - 0.16 * esc)
    q = 0.5 + 0.5 * np.sin(a * 9.0)
    return np.stack([v * (1.0 + 0.015 * q), v, v * (0.985 - 0.03 * q)], 1) * 0.86


def abertura(V, N, bvh, raios=14, alcance=5.0, semente=9):
    """Quanto céu vê cada vértice (0 a 1): escurece fendas, encostos e o abrigo da ponta sul."""
    from mathutils import Vector
    r = np.random.default_rng(semente)
    d = r.normal(size=(raios, 3))
    d /= np.linalg.norm(d, axis=1)[:, None]
    out = np.empty(len(V))
    for i, (p, n) in enumerate(zip(V, N)):
        q = d + n * 1.02
        o = Vector(p + n * 0.05)
        out[i] = sum(bvh.ray_cast(o, Vector(u), alcance)[0] is None for u in q) / raios
    return out


def normais_v(V, F):
    F = np.asarray(F)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], n)
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]


__all__ = ["MATS", "PALETA_CHAO", "criar", "tom_rocha", "normais_v", "abertura"]
