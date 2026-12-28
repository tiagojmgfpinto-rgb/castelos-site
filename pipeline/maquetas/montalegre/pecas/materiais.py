"""Materiais da forma: um por elemento arquitetónico, com cor provisória (texturas no passo do acabamento)."""
import bpy
import numpy as np

from kit.materiais import MATS, material

_H = {
    # menagem
    "menagem_pedra": "b1aba8", "menagem_pedra_norte": "60645e", "menagem_embasamento": "a59f9a", "menagem_patamar": "a9a29a", "menagem_cornija": "9d978f",
    "menagem_merloes": "a8a39e", "menagem_parapeito": "aea9a5", "menagem_balcoes": "a29d98", "menagem_misulas": "98938d", "menagem_guaritas": "a19c97",
    "menagem_salientes": "8f8a84", "menagem_aduelas": "aea79f", "menagem_adarve": "8d8880", "menagem_ripado": "9c948b", "menagem_intradorso": "77726c",
    "zinco": "4a4e52", "mastro": "d0d0cc",
    # torres do sul
    "se_pedra": "a9a5a0", "se_merloes": "9f9b95", "se_ressalto": "aca79f", "se_aduelas": "b0aaa1", "se_salientes": "8f8a84", "se_adarve": "8d8880",
    "s_pedra": "aeacab", "s_parapeito": "b2aeaa", "s_aduelas": "b0aaa1", "s_ombreiras": "cbc6bd", "s_salientes": "8f8a84",
    "so_pedra": "a8a4a0", "so_parapeito": "b0aca7", "so_aduelas": "b0aaa1", "so_salientes": "8f8a84",
    "torres_intradorso": "77726c", "gravilha": "a39c92", "rufo_corten": "8a5038",
    "telha_menagem": "dc8460", "telha_se": "dc8460", "telha_s": "d98260", "telha_so": "d67f5c", "telha_cumeeira": "cf8f73",
    # cerca
    "cerca_pedra": "8d8778", "cerca_topo_tosco": "97917f", "cerca_adarve": "a19a8d", "cerca_aduelas": "a8a194", "cerca_intradorso": "6d685e",
    "ruina_pedra": "918b7c", "ruina_degraus": "9a9485", "ruina_escada": "a39c90", "ruina_guarda_pedra": "a09a8d", "ferro": "4a4641",
    # corredor de aço
    "corten": "a56645", "corten_montantes": "8f5539", "corten_escada": "a56645", "corten_escuro": "7a4630", "corredor_muro": "8f897b", "corredor_chao": "b7b0a4",
    # barbacã
    "barbaca_pedra": "a49f97", "barbaca_capeamento": "ded8cf", "barbaca_ruina": "8a8578", "muro_baixo": "6f6a60",
    # norte
    "rodas_pedra": "8f8a80", "rodas_topo": "a29c91", "rodas_pavimento": "bdb9b2", "murete_pedra": "918b80", "rampa_lajes": "cfccc6", "passadico_tabuas": "b0a6a2",
    # pátio
    "alicerces_pedra": "9c9585", "pilares_pedra": "a49d90", "cisterna_pedra": "8b8678", "cisterna_fundo": "3d4434", "cisterna_grade": "5b4a3e", "murete_arco": "a59e90",
    # chão e outros
    "relva": "8b8a5f", "terra": "9a8d75", "base": "4d463d", "vao_fundo": "1b1917", "porta_madeira": "7a3b2c",
    "bandeira_verde": "1d6b3a", "bandeira_vermelha": "c2261f", "bandeira_amarela": "e6c52e",
}


def _chapa(nome, cor, metros=0.4, n=128):
    """Chapa perfurada: textura com furos redondos em quincôncio (39 % de vazio), alfa em BLEND. De perto veem-se os furos e
    de longe a média do alfa deixa ver através; com MASK a chapa fechava-se com a distância."""
    k = 8
    y, x = np.mgrid[0:n, 0:n] / n * k
    furo = np.zeros((n, n), bool)
    for dx, dy in ((0, 0), (0.5, 0.5)):
        a, b = (x + dx) % 1 - 0.5, (y + dy) % 1 - 0.5
        furo |= np.hypot(a, b) < 0.25
    im = bpy.data.images.new(nome, n, n, alpha=True)
    px = np.ones((n, n, 4), np.float32)
    px[..., :3] = cor
    px[..., 3] = np.where(furo, 0.0, 1.0)
    im.pixels.foreach_set(px.ravel())
    im.pack()
    mt = bpy.data.materials.new(nome)
    mt.use_nodes = True
    nt = mt.node_tree
    b = nt.nodes["Principled BSDF"]
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = im
    nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(t.outputs["Alpha"], b.inputs["Alpha"])
    b.inputs["Roughness"].default_value = 0.8
    mt.surface_render_method = "BLENDED"
    mt.use_backface_culling = False
    MATS[nome] = mt


def criar():
    for n, h in _H.items():
        material(n, tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)), 0.92 if n not in ("zinco", "ferro") else 0.6)
    _chapa("corten_chapa", (0.647, 0.40, 0.27))
    for n in ("bandeira_verde", "bandeira_vermelha", "bandeira_amarela"):
        MATS[n].use_backface_culling = False
