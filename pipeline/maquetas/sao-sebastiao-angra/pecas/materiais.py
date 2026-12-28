"""Materiais: um por elemento, com a cor medida nas fotos e conferida na vitrina (condicoes.json, M01 a M13).

A cor escrita aqui é o albedo que, com a luz do visor (AgX, sol e hemisfério), dá na vitrina a cor medida na foto; por isso é
mais clara ou mais saturada do que o alvo. `LISOS` são cores sem imagem; `IMAGENS` têm textura (ver texturas.py)."""
import numpy as np

from kit.geometria import normais
from kit.texturas import imagem

from . import texturas as tx
from .geo import MATS, METROS, PENDENTE, RODAR, bpy

LISOS = {
    "vidro_claro": ("#8fb2bf", 0.12), "caixilho": ("#efece4", 0.6), "caixilho_metal": ("#6a6e70", 0.5), "porta_verde": ("#0f5a44", 0.55),
    "metal": ("#6a6e70", 0.45), "corten": ("#6e4636", 0.85), "pala_cinza": ("#5f5d59", 0.8), "pala_sombra": ("#383633", 0.9), "caixilho_verde": ("#22352a", 0.5), "placa_bronze": ("#36584e", 0.5), "vao_escuro": ("#1d1a17", 0.95), "caixilho_alu": ("#8d9294", 0.4), "vidro_guarda": ("#a9c6cc", 0.08), "pilar": ("#5a5350", 0.6), "interior": ("#5b5348", 0.95), 
    "agua_piscina": ("#1b7f8f", 0.08), "revest_piscina": ("#4f9fa8", 0.6), "tinta": ("#e8e8e4", 0.8), "faixa_pousada": ("#b9bfc6", 0.6),
    "base": ("#4a4640", 0.9), "envolvente": ("#b4b4b1", 0.95), "envolvente_topo": ("#9d9d9a", 0.95), "tronco": ("#5b4a3a", 1.0),
    "mobiliario": ("#66788a", 0.7), "mobiliario_claro": ("#e6e6e2", 0.7), "bronze": ("#7a6a44", 0.45), "letra": ("#ffffff", 0.7),
    "folha": ("#4f6e2a", 1.0), "folha_escura": ("#2f4d22", 1.0), "araucaria": ("#35502a", 1.0), "araucaria_clara": ("#4c6b38", 1.0),
    "cana": ("#8f9a54", 1.0), "cana_seca": ("#b79f63", 1.0), "plantas": ("#557328", 1.0), "aloe": ("#7f9560", 1.0),
    "cana_ne": ("#5f623a", 1.0), "palha": ("#6e5d3f", 1.0), "pinheiro": ("#28381c", 1.0), "amarelada": ("#8a8a3e", 1.0), "tubo_mar": ("#7d7558", .7),
    "anexo_ferro": ("#6f675a", .6), "anexo_rede": ("#8b8474", .7), "anexo_maquina": ("#b9b6ac", .7),
}

# opacidade dos materiais transparentes sem imagem
OPACO = {"vidro_guarda": .38, "anexo_rede": .5}
# nome: (função que dá (cor, altura), metros que a imagem cobre (lado, ou largura e altura), rugosidade, força da normal, cor ou None)
# Com cor, a imagem é partilhada (primeiro elemento de PARTILHA) e o material multiplica-a para chegar a esse tom.
PANO, REBOCO, CUNHAL, MP = "#aca491", "#b9b6ab", "#94866f", (20.0, 10.0)
PARTILHA = {k: ("pano", PANO) for k in ("alvenaria", "alvenaria_parapeito", "alvenaria_int", "bateria", "alvenaria_zonas")}
PARTILHA.update({k: ("reboco_merlao", "#968a7a") for k in ("reboco_merlao", "berma", "topo_merlao", "nervura_lado")})
PARTILHA.update({k: ("alvenaria_vista", "#8d8471") for k in ("alvenaria_vista", "alvenaria_mar", "nicho_fundo", "muro_suporte")})
PARTILHA["relva_mar"] = ("relva", "#374f06")
PARTILHA.update({k: ("rochedo", "#4a5052") for k in ("rochedo", "rochedo_medio", "rochedo_claro")})
PARTILHA.update({k: ("reboco", REBOCO) for k in ("reboco_gola", "alvenaria_sineira", "alvenaria_rampa", "bateria_int")})
PARTILHA.update({k: ("cunhal", CUNHAL) for k in ("cunhal", "cunhal_escuro", "cunhal_torrado")})
PARTILHA.update({k: ("capeamento", "#7e7666") for k in ("capeamento", "capeamento_rampa")})
_cunhal = lambda: tx.foto("lichen_rock", CUNHAL, metros=4.0, contraste=.8, saturacao=.4)  # noqa: E731
_reboco = lambda: tx.pano(REBOCO, n=1024, sem=45, reboco=3.4, limpo=.4)  # noqa: E731
_vista = lambda: tx.vista("#8d8471")  # noqa: E731
_merlao = lambda: tx.merlao("#968a7a")  # noqa: E731
_rochedo = lambda: tx.foto("rock_face", "#4a5052", metros=4.7, contraste=1.0, saturacao=.2, variacao=.2)  # noqa: E731
_cape = lambda: tx.foto("lichen_rock", "#7e7666", n=1024, metros=5.0, metros_foto=1.7, contraste=.42, saturacao=.12, mosaico=1.4, semente=9, liquen=.16, liquen_cor=(.66, .62, .48))  # noqa: E731
IMAGENS = {
    "alvenaria": (lambda: tx.pano(PANO, cal=.20), MP, .95, .8, "#8d846e"),
    "alvenaria_parapeito": (lambda: tx.pano(PANO, cal=.20), MP, .95, .8, "#786e59"),      # mais húmido e escuro por cima do cordão (fotos 43 e 44)
    "alvenaria_zonas": (lambda: tx.pano(PANO, cal=.20), MP, .95, .8, "#ada289"),      # panos e parapeitos da frente de terra: a cor por vértice escurece-a por zonas (muralhas.zona)
    "alvenaria_int": (lambda: tx.pano(PANO, cal=.20), MP, .95, .8, "#857c6c"),
    "alvenaria_mar": (_vista, MP, .95, .9, "#6f6657"),
    # muralha do mar (foto do lado do mar): cada pano rebocado tem a sua imagem, do tamanho dele, que não se repete
    "reboco_sul": (lambda: tx.painel_sul("#a7988a"), (16.6, 14.6), .93, .35, None),
    "reboco_meio": (lambda: tx.painel_meio("#5e5548"), (17.7, 14.6), .93, .4, None),
    "nervura": (lambda: tx.nervura("#9a9486"), (3.4, 14.6), .93, .35, None),
    "reboco_merlao": (_merlao, (16.0, 8.0), .95, .4, "#968a7a"),
    "nervura_lado": (_merlao, (16.0, 8.0), .97, .4, "#26221e"),
    "topo_merlao": (_merlao, (16.0, 8.0), .95, .4, "#453e34"),
    "berma": (_merlao, (16.0, 8.0), .97, .4, "#4c4537"),
    "alvenaria_vista": (_vista, MP, .95, .9, "#7c725d"),
    "nicho_fundo": (_vista, MP, .95, .9, "#4a4337"),
    "muro_suporte": (_vista, MP, .95, .8, "#878173"),
    "betao_mar": (lambda: tx.betao_mar("#b3aca0"), (18.0, 4.0), .92, .3, None),
    "relva_mar": (lambda: tx.chao("relva_fina", "#374f06", metros=8.0), 8.0, 1.0, .35, "#465a1c"),
    "alvenaria_sineira": (_reboco, MP, .95, .45, "#60574a"),
    "alvenaria_rampa": (_reboco, MP, .95, .45, "#5a5245"),
    "reboco_gola": (_reboco, MP, .95, .4, REBOCO),
    "bateria_int": (_reboco, MP, .95, .35, "#625949"),
    "cantaria_escura": (lambda: tx.foto("rock_01", "#4a453e", metros=3.0, contraste=.8, saturacao=.3), 3.0, .95, .7, None),
    "pedra_armas": (lambda: tx.foto("lichen_rock", "#aaa292", n=512, metros=2.0, metros_foto=1.0, contraste=.7, saturacao=.25, liquen=.18, semente=6), 2.0, .92, .5, None),
    "fundo_armas": (lambda: tx.foto("lichen_rock", "#6d6456", n=512, metros=2.0, metros_foto=1.0, contraste=.8, saturacao=.4, semente=14), 2.0, .94, .5, None),
    "abobada_sombra": (lambda: tx.foto("worn_plaster_wall", "#5c4632", n=256, metros=4.0, contraste=.25, saturacao=.1), 4.0, .95, .25, None),
    "escorrido": (lambda: tx.escorrido(), (8.0, 2.6), 1.0, 0, None),
    "bateria": (lambda: tx.pano(PANO, cal=.20), MP, .95, .8, "#80745e"),
    "bloco_negro": (lambda: tx.foto("rock_face", "#403a30", metros=2.4, contraste=1.2, liquen=.14, liquen_cor=(.62, .59, .52)), 2.4, .95, .8, None),
    "cunhal": (_cunhal, 4.0, .92, .7, "#8f8069"),
    "cunhal_escuro": (_cunhal, 4.0, .92, .7, "#7e735f"),
    "cunhal_torrado": (_cunhal, 4.0, .92, .7, "#857459"),
    "cordao_mar": (lambda: tx.foto("lichen_rock", "#7a6d5b", metros=4.0, contraste=.5, saturacao=.25, semente=4), 4.0, .92, .6, None),
    "cordao": (lambda: tx.foto("lichen_rock", "#968c7c", metros=4.0, contraste=.65, saturacao=.2, semente=4), 4.0, .92, .8, None),
    "capeamento": (_cape, 5.0, .92, .8, "#7e7666"),
    "capeamento_rampa": (_cape, 5.0, .92, .8, "#756d5e"),
    "cantaria": (lambda: tx.foto("rock_01", "#a29988", metros=3.0, contraste=.7, saturacao=.3), 3.0, .92, .7, None),
    "guarita": (lambda: tx.foto("stone_brick_wall_001", "#93897a", metros=5.0, contraste=.8, saturacao=.4, liquen=.12), 5.0, .92, .8, None),
    "murete": (lambda: tx.foto("plastered_stone_wall", "#8b8477", metros=5.0, contraste=.9), 5.0, .95, .7, None),
    "ocre": (lambda: tx.foto("white_stucco", "#ffca4c", metros=6.0, contraste=.14, saturacao=.05, variacao=.05), 6.0, .93, .06, None),
    "branco": (lambda: tx.foto("white_stucco", "#fcfaf4", metros=6.0, contraste=.12, saturacao=.05, variacao=.03), 6.0, .92, .06, None),
    "moldura": (lambda: tx.foto("white_stucco", "#fbf9f3", n=256, metros=3.0, contraste=.2, saturacao=.05, variacao=.02), 3.0, .88, .15, None),
    "soco": (lambda: tx.foto("worn_plaster_wall", "#2c2a2a", n=256, metros=4.0, contraste=.4, saturacao=.1), 4.0, .9, .2, None),
    "telha": (lambda: _telha("#8e4b2b"), 3.0, .85, .9, None),
    "telha_beirado": (lambda: tx.foto("clay_roof_tiles", "#93522f", n=256, metros=4.0, contraste=.5), 4.0, .88, .3, None),
    "cobertura": (lambda: tx.ladrilho("#585858", n=512, metros=6.0, comp=.6, larg=.6, junta=.015, tom=.07, matiz=.01, manchas=.22, cor_junta="#4b4b4a", aparelho=0), 6.0, .95, .5, None),
    "vidro": (lambda: (np.tile(np.linspace(1, .72, 64)[:, None, None] * tx.hexa("#55636a"), (1, 64, 1)), np.zeros((64, 64))), 3.0, .12, 0, None),
    "vidro_escuro": (lambda: (np.tile(np.linspace(1, .75, 64)[:, None, None] * tx.hexa("#20272a"), (1, 64, 1)), np.zeros((64, 64))), 1.5, .15, 0, None),
    "vidro_res": (lambda: tx.ceu_no_vidro(.30), 4.0, .10, 0, None),
    "vidro_ceu": (lambda: tx.ceu_no_vidro(.95), 4.0, .10, 0, None),
    "vidro_cortina": (lambda: tx.cortina(), 2.0, .2, 0, None),
    "madeira": (lambda: tx.foto("dark_wooden_planks", "#6e4a32", n=256, metros=2.0, contraste=.7), 2.0, .85, .5, None),
    "abobada_ocre": (lambda: tx.foto("worn_plaster_wall", "#d9a066", n=256, metros=4.0, contraste=.25, saturacao=.1), 4.0, .93, .25, None),
    "betao": (lambda: tx.foto("worn_plaster_wall", "#a9a498", n=256, metros=3.0, contraste=.2, saturacao=.1), 3.0, .93, .3, None),
    # chão
    "pavimento_roxo": (lambda: tx.ladrilho("#674a50", metros=6.4, comp=.2, larg=.1, junta=.008, tom=.10, matiz=.03, manchas=.2, cor_junta="#54403f"), 6.4, .95, .6, None),
    "lancil": (lambda: tx.ladrilho("#b0a27a", n=512, metros=5.0, comp=1.0, larg=5.0, junta=.012, tom=.05, matiz=.01, manchas=.14, cor_junta="#6d6552"), 5.0, .92, .4, None),
    "lajeado": (lambda: tx.ladrilho("#b3aca0", metros=6.0, comp=.6, larg=.4, junta=.012, tom=.07, matiz=.015, manchas=.14, cor_junta="#6b655c", aleatorio=.3), 6.0, .93, .5, None),
    "ardosia": (lambda: tx.ladrilho("#6a7175", metros=6.0, comp=.6, larg=.6, junta=.014, tom=.07, matiz=.015, manchas=.12, cor_junta="#a9aca9", aparelho=0,
                                    misturar=(("#5f6b72", .3), ("#6b6b66", .15))), 6.0, .7, .4, None),
    "deck": (lambda: tx.ladrilho("#8b8478", metros=6.0, comp=.4, larg=.4, junta=.012, tom=.12, matiz=.02, manchas=.12, cor_junta="#55524c", aleatorio=.4,
                                 misturar=(("#7f7f80", .3), ("#8a7a6a", .15), ("#978f80", .15))), 6.0, .9, .5, None),
    "relva": (lambda: tx.chao("relva_fina", "#374f06", metros=8.0), 8.0, 1.0, .35, None),
    "escada_vermelha": (lambda: tx.foto("worn_plaster_wall", "#b3202c", n=256, metros=4.0, contraste=.35, saturacao=.1), 4.0, .85, .2, None),
    "piso_trincheira": (lambda: tx.chao("terra_fina", "#6b5a50", n=512, metros=6.0), 6.0, .97, .6, None),
    "calcada_ponte": (lambda: tx.ladrilho("#77716a", metros=4.0, comp=.1, larg=.1, junta=.012, tom=.13, matiz=.02, manchas=.3, cor_junta="#5b5650", aleatorio=.4), 4.0, .95, .5, None),
    "laje_bateria": (lambda: tx.musgo("#5c4d3f", "#5a6322"), 8.0, .97, .5, None),
    # terreno
    "erva": (lambda: tx.chao("erva_fina", "#535c14", metros=8.0, contraste=.8), 8.0, 1.0, .5, None),
    "plantacao": (lambda: tx.chao("relva_fina", "#46580c", metros=8.0, semente=12), 8.0, 1.0, .4, None),
    "canas": (lambda: tx.chao("mato_fino", "#474b22", metros=8.0), 8.0, 1.0, .6, None),
    "cascalho": (lambda: tx.chao("terra_fina", "#7c8083", n=512, metros=4.0, semente=15), 4.0, 1.0, .7, None),
    "terra": (lambda: tx.chao("terra_fina", "#33291f", n=512, metros=6.0), 6.0, 1.0, .6, None),
    "rocha": (lambda: tx.foto("rock_face", "#25292b", metros=7.0, mosaico=2.0, contraste=1.2, saturacao=.2), 7.0, .95, 1.0, None),
    "rochedo": (_rochedo, 4.7, .9, .9, "#212628"),
    "rochedo_medio": (_rochedo, 4.7, .9, .9, "#272c2e"),
    "rochedo_claro": (_rochedo, 4.7, .88, .9, "#363c3e"),
    "asfalto": (lambda: tx.chao("asfalto_fino", "#5a5b5f", metros=6.0), 6.0, .95, .5, None),
    "passeio": (lambda: tx.chao("calcada_fiadas", "#8d8a84", n=512, metros=3.0, semente=5), 3.0, .95, .6, None),
    "calcada": (lambda: tx.chao("calcada_fiadas", "#77736d", n=1024, metros=4.0, semente=8), 4.0, .95, .7, None),
    "estaleiro": (lambda: tx.chao("terra_fina", "#a27c6b", n=512, metros=8.0, semente=6), 8.0, .97, .5, None),
    "betao_chao": (lambda: tx.foto("worn_asphalt", "#97938a", metros=6.0, contraste=.5, saturacao=.05), 6.0, .95, .3, None),
    "muro_caiado": (lambda: tx.foto("worn_plaster_wall", "#e2dfd6", metros=6.0, contraste=.6, saturacao=.1), 6.0, .93, .3, None),
}
PENDENTE.add("telha")
RODAR.update(pavimento_roxo=17, lajeado=-18, ardosia=-9, deck=-33, laje_bateria=30, cobertura=-9, calcada_ponte=71)


def _telha(cor):
    from kit.telhas import textura_telha_canudo
    t, a = textura_telha_canudo(tuple(tx.hexa(cor)), n=1024, canais=12, fiadas=7, semente=11, liquen=.12)
    return tx.media(t, tx.hexa(cor)), a


def linear(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]


def _base(nome, rug):
    m = bpy.data.materials.new(nome)
    m.use_nodes = True
    m.use_backface_culling = False
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = rug
    MATS[nome] = m
    return m.node_tree, b


def _transparente(nome, c):
    """Imagem com canal alfa (o `imagem` do kit só faz opacas)."""
    h, w, _ = c.shape
    img = bpy.data.images.new(nome, w, h, alpha=True)
    img.alpha_mode = "STRAIGHT"
    img.pixels.foreach_set(c.astype(np.float32).ravel())
    img.file_format = "PNG"
    img.pack()
    return img


def _imagem(nt, img, dados=False):
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = img
    if dados:
        img.colorspace_settings.name = "Non-Color"
    return t


def criar():
    for nome, (cor, rug) in LISOS.items():
        _, b = _base(nome, rug)
        b.inputs["Base Color"].default_value = (*linear(cor), 1)
        if nome in OPACO:
            b.inputs["Alpha"].default_value = OPACO[nome]
    feitas = {}
    for nome, (f, metros, rug, forca, fator) in IMAGENS.items():
        METROS[nome] = metros
        chave, base = PARTILHA.get(nome, (nome, None))
        if chave not in feitas:
            c, a = f()
            c, a = c[::-1], a[::-1]           # o Blender guarda as linhas de baixo para cima
            n = None
            if forca:
                if a.shape[0] > 512:          # o relevo a metade da resolução da cor
                    a = a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean((1, 3))
                a = (a - a.min()) / max(np.ptp(a), 1e-6)
                n = imagem(chave + "_n", normais(a, 5.0))
            feitas[chave] = ((imagem if c.shape[2] == 3 else _transparente)(chave, c), n)
        ic, ir = feitas[chave]
        nt, b = _base(nome, rug)
        t = _imagem(nt, ic)
        if fator:
            mx = nt.nodes.new("ShaderNodeMix")
            mx.data_type, mx.blend_type = "RGBA", "MULTIPLY"
            mx.inputs["Factor"].default_value = 1.0
            nt.links.new(t.outputs["Color"], mx.inputs[6])
            mx.inputs[7].default_value = (*[min(1, x / y) for x, y in zip(linear(fator), linear(base))], 1)
            nt.links.new(mx.outputs[2], b.inputs["Base Color"])
        else:
            nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
        if nome == "escorrido":
            nt.links.new(t.outputs["Alpha"], b.inputs["Alpha"])
        if ir:
            nm = nt.nodes.new("ShaderNodeNormalMap")
            nm.inputs["Strength"].default_value = forca
            nt.links.new(_imagem(nt, ir, True).outputs["Color"], nm.inputs["Color"])
            nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])


def criar_mar(cor):
    """O mar tem a cor desenhada sobre a planta toda (verde nos baixios, espuma junto à rocha) e ondas que se repetem."""
    from .planta import RAIO
    METROS["mar"] = 2 * RAIO
    nt, b = _base("mar", .45)
    b.inputs["Specular IOR Level"].default_value = .3
    nt.links.new(_imagem(nt, imagem("mar", cor[::-1])).outputs["Color"], b.inputs["Base Color"])
    uv, mp = nt.nodes.new("ShaderNodeUVMap"), nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (2 * RAIO / 14,) * 2 + (1,)
    nt.links.new(uv.outputs["UV"], mp.inputs["Vector"])
    c, a = tx.ondas()
    t = _imagem(nt, imagem("mar_n", normais(a[::-1], 3.0)), True)
    nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = .5
    nt.links.new(t.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
