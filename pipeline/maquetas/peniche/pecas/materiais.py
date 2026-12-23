"""Peniche: um material por elemento arquitetónico.

Na volta 1, fase forma, são cores planas perto do alvo medido nas fotografias (condicoes.json, M01 a M10); as
texturas de pedra, reboco e betão entram na fase de acabamento, com os mesmos nomes de material.
"""
from .base import MATS, bpy

# nome: (cor sRGB, rugosidade)
CORES = {
    # fortaleza
    "muralha": ("#8f7b5c", 0.95),          # alvenaria de calcário dos panos (M01)
    "merlao": ("#94815f", 0.95),           # corpo dos merlões e parapeitos
    "capa_merlao": ("#8a8268", 0.95),      # topo dos merlões: pedra com líquen e erva seca
    "erva_merlao": ("#6f6a45", 0.98),      # erva seca em cima dos merlões em caixa
    "cordao": ("#a4947a", 0.9),            # cordão que corre os baluartes
    "cunhal": ("#bdb093", 0.9),            # cunhais aparelhados
    "canhoneira": ("#b68c45", 0.9),        # faces das canhoneiras e lado de dentro, caiadas de amarelo (M02)
    "glacis": ("#9c8d71", 0.95),           # muro baixo exterior
    "guarita": ("#a59b82", 0.9),           # painéis rebocados das guaritas
    "guarita_pedra": ("#bfb49a", 0.9),     # molduras, mísulas e cúpulas das guaritas
    "guarita_cupula": ("#a8997a", 0.9),
    # Fortim
    "ocre": ("#b68c45", 0.9),              # reboco ocre gasto (M02)
    "ocre_pedra": ("#a08a62", 0.95),       # topo e blocos do parapeito do Fortim, com o reboco caído
    "lajes_fortim": ("#b3a892", 0.95),
    "cantaria_clara": ("#c8bb9e", 0.88),   # portal, porta da ponte e molduras (M04)
    # antiga prisão
    "cal": ("#dddbd6", 0.88),              # paredes caiadas (M03)
    "cal_torre": ("#e0ded9", 0.88),        # torre de vigia (caiada como os pavilhões, em material próprio)
    "cal_capela": ("#dcdad4", 0.88),       # bloco da capela
    "betao_junta": ("#7d7b76", 0.92),
    "erva_relvado": ("#6f7a45", 0.95),     # relvados da praça (c03, c11)
    "erva_canteiro": ("#8d8062", 0.95),    # erva seca dos canteiros junto do Fortim
    "muro_pedra": ("#a3937a", 0.95),       # panos de pedra à vista dos quartéis
    "passadeira": ("#e0d8cb", 0.92),       # faixa clara ao eixo do tabuleiro da ponte (c33)
    "lancil": ("#d8d5cc", 0.9),            # lancil claro dos canteiros
    "degraus": ("#bdb6a8", 0.9),           # escadaria da capela
    "beiral": ("#b7b8b2", 0.85),           # beirais finos de betão
    "terraco": ("#8c8d92", 0.92),          # coberturas planas (M09)
    "betao": ("#9c9a95", 0.9),             # prisma ao lado da torre (M06)
    "telha": ("#7f6a4e", 0.9),             # beirado velho da torre
    "preto": ("#1d1c1b", 0.8),             # bandas do pináculo e espirais das volutas
    "caixilho": ("#cfceca", 0.7),          # grades e caixilhos claros das janelas
    "vidro": ("#3a3f45", 0.35),
    "porta_cinza": ("#a7adb0", 0.7),       # portas da ala curva
    "portao_azul": ("#8fa5b5", 0.6),
    "ocre_muro": ("#c79a3a", 0.9),         # muro amarelo da rampa
    # ponte e porta
    "ponte": ("#cba562", 0.9),             # reboco amarelo da ponte (M05, decisão do Tiago de 22 dez.)
    "amarelo_capela": ("#d2ad69", 0.9),    # reboco amarelo do corpo baixo da capela, mais limpo (M05)
    "ponte_base": ("#b9ab8a", 0.95),       # pé dos pegões, com o reboco gasto
    "capa_ponte": ("#a89b80", 0.9),        # capa de pedra das guardas
    "tabuleiro": ("#cfc5b8", 0.95),        # calçada do tabuleiro (M10)
    "passagem": ("#b9b1a2", 0.95),         # abóbada e paredes da passagem da porta
    "caixilho_vermelho": ("#46221e", 0.7),
    "lajes_adarve": ("#a89f8e", 0.95),
    "madeira": ("#3a2a20", 0.75),
    "sombra": ("#14120f", 1.0),
    "ferro": ("#2b2c2e", 0.55),
    "ferrugem": ("#6e4c36", 0.8),          # memorial
    "aluminio": ("#c9cccd", 0.4),
    "corten": ("#7b4a2d", 0.85),           # painel do revelim
    "muro_branco": ("#dcdad3", 0.9),       # muros novos do revelim
    "passadico": ("#6f6558", 0.9),
    # sítio
    "cinza_viz": ("#bdbdba", 0.92),        # casas da vila, todas iguais
    "base": ("#54422f", 0.95),
    "agua_tunel": ("#12302f", 0.15),
}


def _linear(c):
    return tuple(((v / 12.92) if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4) for v in c)


def material(nome, cor, rug=0.9, vcor=False):
    """Material liso; com vcor=True a cor vem dos vértices (camada "Col")."""
    mt = bpy.data.materials.new(nome)
    mt.use_nodes = True
    nt = mt.node_tree
    b = nt.nodes["Principled BSDF"]
    rgb = tuple(int(cor[i:i + 2], 16) / 255 for i in (1, 3, 5))
    b.inputs["Base Color"].default_value = (*_linear(rgb), 1)
    b.inputs["Roughness"].default_value = rug
    if vcor:
        va = nt.nodes.new("ShaderNodeVertexColor")
        va.layer_name = "Col"
        nt.links.new(va.outputs["Color"], b.inputs["Base Color"])
    MATS[nome] = mt
    return mt


def criar():
    for nome, (cor, rug) in CORES.items():
        material(nome, cor, rug)
    material("mar", "#ffffff", 0.40, vcor=True).node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.25
    material("vegetacao", "#ffffff", 0.95, vcor=True)
    material("tufos", "#ffffff", 0.98, vcor=True).use_backface_culling = True
    material("casca", "#ffffff", 0.95, vcor=True)
    material("rochedo", "#ffffff", 0.95, vcor=True)
    material("arriba", "#ffffff", 0.95, vcor=True)
