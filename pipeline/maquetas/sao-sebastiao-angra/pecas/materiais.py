"""Materiais: um por elemento. Na fase da forma são cores lisas próximas do alvo medido nas fotos (condicoes.json);
as texturas entram no acabamento, sem mexer nos nomes."""
from .geo import MATS, bpy

CORES = {
    # muralhas
    "alvenaria": ("#8a8371", 0.95), "alvenaria_int": ("#857d70", 0.95), "alvenaria_mar": ("#7b7567", 0.95),
    "cunhal": ("#a0978a", 0.9), "cordao": ("#8e867a", 0.9), "capeamento": ("#978f81", 0.9), "cantaria": ("#968d7f", 0.9),
    "guarita": ("#928a7b", 0.9), "murete": ("#8b8477", 0.95), "bateria": ("#857d6c", 0.95),
    # casas
    "ocre": ("#e8c47c", 0.9), "branco": ("#dddbd3", 0.9), "moldura": ("#e6e2d8", 0.85), "soco": ("#2c2a2a", 0.9),
    "telha": ("#9c6646", 0.9), "telha_beirado": ("#a8785a", 0.9), "cobertura": ("#6e6e6e", 0.95),
    "vidro": ("#39464c", 0.15), "vidro_claro": ("#8fb2bf", 0.12), "caixilho": ("#e9e6de", 0.6), "caixilho_metal": ("#54585a", 0.5),
    "porta_verde": ("#2f5540", 0.7), "madeira": ("#6e4a32", 0.8), "abobada_ocre": ("#c98a4c", 0.9), "betao": ("#a9a69c", 0.9),
    "metal": ("#5f6365", 0.45), "corten": ("#6a4636", 0.8), "pilar": ("#4a3f3a", 0.7), "interior": ("#b9ad98", 0.9),
    # chão
    "pavimento_roxo": ("#785c60", 0.95), "lancil": ("#beb391", 0.9), "lajeado": ("#a39c90", 0.9), "ardosia": ("#81878a", 0.85),
    "deck": ("#8d8980", 0.9), "relva": ("#48601a", 1.0), "escada_vermelha": ("#a3202c", 0.8), "piso_trincheira": ("#6b5a50", 0.95),
    "calcada_ponte": ("#837a70", 0.95), "laje_bateria": ("#8f8674", 0.95), "agua_piscina": ("#1f7f8c", 0.08), "revest_piscina": ("#5fa3a8", 0.6),
    # terreno
    "erva": ("#5b6a2c", 1.0), "plantacao": ("#4d6428", 1.0), "canas": ("#7d7a48", 1.0), "terra": ("#7d6a50", 1.0),
    "rocha": ("#353a3c", 0.95), "asfalto": ("#55565a", 0.95), "passeio": ("#a5a097", 0.95), "calcada": ("#77736d", 0.95),
    "tinta": ("#e4e4e0", 0.8), "estaleiro": ("#9a7565", 0.95), "betao_chao": ("#97938a", 0.95), "mar": ("#15456a", 0.25),
    "base": ("#4a4640", 0.9), "muro_caiado": ("#d9d6cd", 0.9), "envolvente": ("#a9a9a6", 0.95), "envolvente_topo": ("#949492", 0.95),
    "tronco": ("#5b4a3a", 1.0), "folha": ("#3e5a2a", 1.0), "araucaria": ("#2f4a22", 1.0),
}


def linear(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]


def criar():
    for nome, (cor, rug) in CORES.items():
        m = bpy.data.materials.new(nome)
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = (*linear(cor), 1)
        b.inputs["Roughness"].default_value = rug
        m.use_backface_culling = False
        MATS[nome] = m
