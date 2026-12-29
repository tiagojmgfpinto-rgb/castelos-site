"""Materiais: um por elemento arquitetónico, com a textura do seu grupo (TEX) e a cor própria (COR) aplicada por vértice.

A cor por vértice multiplica a textura (média neutra) e leva ainda: o tom de cada pedra solta, manchas largas de tom, a sujidade ao pé
dos muros e a pátina negra em escorridos das faces norte e poente da menagem. As cores foram afinadas na vitrina, com a luz do visor."""
import bpy
import numpy as np

from kit.geometria import normais
from kit.materiais import MATS, material
from kit.texturas import imagem
from pecas import pedra

# textura: (função de pedra.py, metros por repetição, força do relevo, px do mapa de normais)
TEX = {"torre": (pedra.torre, 8.0, 5.0, 1024), "miuda": (pedra.miuda, 7.0, 5.5, 1024), "poligonal": (pedra.poligonal, 6.0, 4.5, 768), "seca": (pedra.seca, 4.0, 5.0, 512),
       "grao": (pedra.grao, 3.0, 3.0, 512), "ferrugem": (pedra.ferrugem, 2.0, 1.5, 256), "madeira": (pedra.madeira, 2.0, 2.0, 256), "telha": (pedra.telha, 4.0, 9.0, 1024),
       "relva": (pedra.chao_relva, 8.0, 1.2, 512), "encosta": (pedra.chao_encosta, 8.0, 1.6, 512), "terra": (pedra.chao_terra, 6.0, 3.0, 512),
       "calcada": (pedra.chao_calcada, 4.0, 3.0, 512), "lajes": (pedra.chao_lajes, 3.6, 3.0, 512)}
RUG = {"ferrugem": 0.85, "telha": 0.85}

# elemento -> (textura, cor sRGB)
_E = {
    # menagem
    "menagem_pedra": ("torre", "b1aba8"), "menagem_pedra_norte": ("torre", "8f8c85"), "menagem_pedra_poente": ("torre", "a9a49e"), "menagem_embasamento": ("torre", "a59f9a"),
    "menagem_patamar": ("torre", "a9a29a"), "menagem_cornija": ("grao", "9d978f"), "menagem_merloes": ("grao", "a8a39e"), "menagem_parapeito": ("torre", "aea9a5"),
    "menagem_balcoes": ("grao", "a29d98"), "menagem_misulas": ("grao", "98938d"), "menagem_guaritas": ("grao", "a19c97"), "menagem_salientes": ("grao", "8f8a84"),
    "menagem_aduelas": ("grao", "aea79f"), "menagem_adarve": ("grao", "8d8880"), "menagem_ripado": ("madeira", "9c948b"), "menagem_intradorso": ("grao", "77726c"),
    # torres do sul
    "se_pedra": ("torre", "a9a5a0"), "se_merloes": ("grao", "9f9b95"), "se_ressalto": ("grao", "aca79f"), "se_aduelas": ("grao", "b4aea5"), "se_salientes": ("grao", "8f8a84"),
    "se_adarve": ("grao", "8d8880"), "s_pedra": ("miuda", "aeacab"), "s_parapeito": ("grao", "b2aeaa"), "s_aduelas": ("grao", "b0aaa1"), "s_ombreiras": ("grao", "cbc6bd"),
    "s_salientes": ("grao", "8f8a84"), "so_pedra": ("miuda", "a8a4a0"), "so_parapeito": ("grao", "b0aca7"), "so_aduelas": ("grao", "b0aaa1"), "so_salientes": ("grao", "8f8a84"),
    "torres_intradorso": ("grao", "77726c"), "gravilha": ("terra", "a39c92"), "rufo_corten": ("ferrugem", "8a5038"),
    "telha_menagem": ("telha", "dc8460"), "telha_se": ("telha", "dc8460"), "telha_s": ("telha", "d98260"), "telha_so": ("telha", "d67f5c"), "telha_cumeeira": ("grao", "cf9b80"),
    # cerca
    "cerca_pedra": ("miuda", "9a9484"), "cerca_topo_tosco": ("grao", "97917f"), "cerca_topo_vazio": ("seca", "7c7565"), "cerca_adarve": ("grao", "a19a8d"), "cerca_aduelas": ("grao", "a8a194"),
    "cerca_intradorso": ("grao", "6d685e"), "ruina_pedra": ("miuda", "918b7c"), "ruina_degraus": ("grao", "9a9485"), "ruina_escada": ("grao", "a39c90"), "ruina_guarda_pedra": ("miuda", "a09a8d"),
    # corredor de aço
    "corten": ("ferrugem", "a56645"), "corten_montantes": ("ferrugem", "8f5539"), "corten_escada": ("ferrugem", "a56645"), "corten_escuro": ("ferrugem", "7a4630"),
    "corredor_muro": ("seca", "8f897b"), "corredor_chao": ("terra", "b7b0a4"),
    # barbacã
    "barbaca_pedra": ("poligonal", "a49f97"), "barbaca_capeamento": ("grao", "ded8cf"), "barbaca_ruina": ("grao", "8a8578"), "muro_baixo": ("grao", "6f6a60"),
    # norte
    "rodas_pedra": ("seca", "8f8a80"), "rodas_topo": ("grao", "a29c91"), "rodas_pavimento": ("lajes", "bdb9b2"), "murete_pedra": ("grao", "918b80"), "rampa_lajes": ("lajes", "cfccc6"),
    "passadico_tabuas": ("madeira", "b0a6a2"), "balizador": ("ferrugem", "6a4634"), "murete_caminho": ("seca", "9a958b"),
    # pátio
    "alicerces_pedra": ("grao", "9c9585"), "pilares_pedra": ("grao", "a49d90"), "cisterna_pedra": ("seca", "7f8268"), "murete_arco": ("grao", "a59e90"),
    # chão
    "chao_relva": ("relva", "6f8a45"), "chao_encosta": ("encosta", "7f7d52"), "chao_terra": ("terra", "9a8d75"), "chao_trilho": ("terra", "b3a68e"), "chao_calcada": ("calcada", "cfc8bd"),
    "chao_lajes": ("lajes", "d6d0c6"), "rodas_relva": ("relva", "7f8a55"),
}
_LISOS = {"zinco": "5a5e63", "mastro": "d0d0cc", "ferro": "6e6056", "cisterna_grade": "5b4a3e", "cisterna_fundo": "3d4434", "vao_fundo": "1b1917", "porta_madeira": "7a3b2c", "base": "4d463d",
          "envolvente": "bdbdba", "envolvente_telhado": "adadaa", "bandeira_verde": "1d6b3a", "bandeira_vermelha": "c2261f", "bandeira_amarela": "e6c52e", "tufo": "7a8048"}
SECO = "9c9068"         # relva seca ou pisada
METROS = {n: TEX[t][1] for n, (t, _) in _E.items()} | {"corten_chapa": 0.4}
FATOR = {}
CHAPA = (0.62, 0.34, 0.20)
MEDIAS = {}


def _lin(h):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]) ** 2.2


def _chapa(nome, cor, metros=0.4, n=128):
    """Chapa perfurada: textura com furos redondos em quincôncio (39 % de vazio), alfa em BLEND. De perto veem-se os furos e
    de longe a média do alfa deixa ver através; com MASK a chapa fechava-se com a distância."""
    k = 8
    y, x = np.mgrid[0:n, 0:n] / n * k
    furo = np.zeros((n, n), bool)
    for dx, dy in ((0, 0), (0.5, 0.5)):
        a, b = (x + dx) % 1 - 0.5, (y + dy) % 1 - 0.5
        furo |= np.hypot(a, b) < 0.23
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


def _reduz(a, px):
    k = a.shape[0] // px
    return a if k <= 1 else a[:px * k, :px * k].reshape(px, k, px, k).mean((1, 3))


def criar():
    ims = {}
    for t, (fn, _, forca, npx) in TEX.items():
        cor, alt = pedra.guardado(t, fn)
        k = alt.shape[0] / npx
        ims[t] = (imagem("tex_" + t, cor), imagem("tex_" + t + "_n", normais(_reduz(alt, npx), forca / max(k, 1) ** 0.3)))
        MEDIAS[t] = (cor ** 2.2).reshape(-1, 3).mean(0)
    for n, (t, h) in _E.items():
        material(n, (1, 1, 1), RUG.get(t, 0.92), ims[t][0], vcor=True, normal=ims[t][1], forca=0.9)
        FATOR[n] = _lin(h) / MEDIAS[t]
    for n, h in _LISOS.items():
        material(n, tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)), 0.92 if n not in ("zinco", "ferro", "cisterna_grade") else 0.55)
    _chapa("corten_chapa", CHAPA)
    for n in ("bandeira_verde", "bandeira_vermelha", "bandeira_amarela", "tufo"):
        MATS[n].use_backface_culling = False


# ---------------------------------------------------------------- cor por vértice

def _fbm(x, y, t, sem):
    from kit.texturas import fbm
    return (fbm(np.asarray(x, float), np.asarray(y, float), t, sem) - 0.5) * 2


VARIA = {"torre": 0.10, "miuda": 0.12, "poligonal": 0.09, "seca": 0.10, "grao": 0.10, "relva": 0.10, "encosta": 0.16, "terra": 0.08, "calcada": 0.05, "lajes": 0.04}
# pátina em escorridos: elemento -> (quanto escurece no escorrido, quanto escurece em geral)
PATINA = {"menagem_pedra_norte": (0.62, 0.20), "menagem_pedra_poente": (0.30, 0.04)}


def escorrido(s, z, zt, sem=3):
    """0-1: escorridos verticais que nascem no alto (z = zt) e se desfazem para baixo, de larguras e comprimentos desiguais."""
    a = _fbm(s, z * 0.035, 0.75, sem) + 0.55 * _fbm(s, z * 0.05, 0.28, sem + 1)
    comp = 13 + 11 * _fbm(s, s * 0, 1.1, sem + 2)
    desce = np.clip(1.15 - np.maximum(zt - z, 0) / np.maximum(comp, 3.0), 0, 1)
    return np.clip((a + 0.12) / 0.55, 0, 1) * (0.25 + 0.75 * desce)


def cor(nome, P, N, tom, chao=None):
    """Cor linear por canto de face. P: pontos, N: normais das faces, tom: tom da pedra solta, chao: altura acima do chão."""
    if nome not in FATOR:
        return None
    t = _E[nome][0]
    x, y, z = P.T
    v = np.ones(len(P))
    a = VARIA.get(t, 0.0)
    if a:
        hz = np.abs(N[:, 2]) > 0.7
        s = np.where(hz, x, x * -N[:, 1] + y * N[:, 0])
        w = np.where(hz, y, z)
        v *= np.exp(a * _fbm(s, w, 4.5, 11) + 0.6 * a * _fbm(s, w, 1.5, 12))
    v *= tom
    c = FATOR[nome] * v[:, None]
    if nome in PATINA:
        f, g = PATINA[nome]
        s = x * -N[:, 1] + y * N[:, 0]
        e = escorrido(s, z, 1038.4)
        c = c * (1 - g - f * e * (1 - g))[:, None] * (1 + np.array([-0.01, 0.0, -0.03]) * e[:, None])
    if chao is not None and t in ("torre", "miuda", "seca", "poligonal"):
        k = np.clip(1 - chao / 0.9, 0, 1) * np.clip(0.6 + 0.8 * _fbm(x + y, z, 1.2, 21), 0, 1) * (np.abs(N[:, 2]) < 0.5)
        c = c * (1 - k[:, None] * np.array([0.30, 0.22, 0.40]))    # terra e musgo ao pé
    return c
