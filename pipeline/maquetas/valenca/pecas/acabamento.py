"""Acabamento da 0.8. Na fase da forma: pedra fotografada (kit.fotos) num material por elemento e o solo natural numa só
textura (dados/solo.jpg, a cor limpa por classe, sem ortofoto drapeada) com grão de erva por cima."""
import hashlib
import json
import math
from pathlib import Path

import bmesh
import bpy
import numpy as np
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from PIL import Image
from scipy import ndimage as ndi

from kit import fotos
from kit.geometria import normais
from kit.materiais import MATS, material
from kit.texturas import imagem

from . import base as b
from . import pedra, silhar
from .base import K

AQUI = Path(__file__).resolve().parents[1]
CACHE = AQUI / "saida" / "cache"
FOTOS_LOCAIS = json.loads((AQUI / "dados" / "withered_grass.json").read_text())       # fotos só desta maqueta, fora do kit (créditos)
MEIO = 470.0                 # solo.jpg cobre x e y de -470 a 470
hexa = lambda c: tuple(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5))  # noqa: E731


def guardar(chave, faz):
    """Cor e relevo de uma imagem, da cache em saida/ ou acabados de fazer."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{hashlib.md5(json.dumps(chave, sort_keys=True, default=str).encode()).hexdigest()[:16]}.npz"
    if f.exists():
        d = np.load(f)
        fotos.USADAS.update(set(d["fotos"].tolist()) - set(FOTOS_LOCAIS))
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


# material: (imagem, cor média sRGB com a luz do visor já descontada, rugosidade)
IMAGENS = {     # nome: (função, metros em u e v, força do relevo, argumentos)
    "alvenaria": (pedra.alvenaria, (9.0, 4.5), 5.0, {}),
    "solta": (pedra.pedra_solta, (5.0, 5.0), 7.0, dict(nx=1024, ny=1024, mx=5.0, my=5.0, fiada=0.24, comp=0.30, junta=(0.02, 0.05), solta=True, liquen=9.0, erva=0.0, bossa=0.35, semente=5)),
    "lavrada": (pedra.lavrada, (4.0, 4.0), 3.0, {}),
    "lisa": (pedra.lavrada, (3.0, 3.0), 3.0, dict(n=512, m=3.0, fiadas=False, liquen=16.0, sujo=0.55, semente=95)),
    "lajedo": (pedra.lajedo, (4.0, 4.0), 3.0, {}),
    "silhar": (silhar.corrida, (silhar.MX, silhar.MY), 3.0, {}),
    "passeio": (pedra.lajedo, (3.6, 3.6), 2.5, dict(n=512, m=3.6, fiada=0.45, comp=(0.7, 1.3), erva=0.0, junta=0.010, desvio=0.07, semente=137)),
}
ERVA = "#6e6548"               # erva seca da banqueta do Sol: a palha M07 com a luz do visor descontada
ACABADOS = {
    "alvenaria": ("alvenaria", "#6b6052", 0.95), "parapeito": ("alvenaria", "#716759", 0.95), "muro_interior": ("alvenaria", "#6c6152", 0.95),
    "guarda": ("alvenaria", "#7b7267", 0.95), "canhoneira": ("alvenaria", "#8a8174", 0.95), "solta": ("solta", "#6e6458", 0.95),
    "cantaria": ("lisa", "#a08a66", 0.92), "aduela": ("lisa", "#a38c67", 0.92), "relevo": ("lisa", "#aa9a7c", 0.93), "relevo_fundo": ("lisa", "#7c6a50", 0.95),
    "cordao": ("lavrada", "#8f887c", 0.93), "capa": ("lavrada", "#8b857a", 0.93), "cunhal": ("lavrada", "#857d72", 0.93), "guarita": ("lisa", "#c0bcb3", 0.92),
    # peças novas da 0.9, de granito cinzento (medidas.md, 7); as portas aprovadas ficam com a cantaria ocre
    "silharia": ("silhar", "#726f6c", 0.95), "silharia_arco": ("silhar_arco", "#726f6c", 0.95), "erva_junta": ("lisa", ERVA, 0.97), "cantaria_cinza": ("lisa", "#9a9384", 0.93), "relevo_cinza": ("lisa", "#a59f92", 0.93),
    "junta_escura": ("lisa", "#4b463e", 0.95), "aduela_escura": ("lisa", "#62594d", 0.95), "tijolo": ("lisa", "#6b594a", 0.95), "relevo_sombra": ("lisa", "#7b7366", 0.95),
    "tunel": ("lavrada", "#6d6353", 0.95), "laje": ("lavrada", "#9b958c", 0.93),
}
MEDIAS, FEITOS = {}, {}


def materiais():
    """Um material por elemento (G18); a cor de cada um vai na cor por vértice (tinta x variação), a imagem é partilhada."""
    div = 1
    for nome, (faz, _, forca, kw) in IMAGENS.items():
        t, a = guardar([nome, hashlib.md5((AQUI / "pecas" / "pedra.py").read_text().split("# ------", 1)[0].encode()).hexdigest(), kw] + ([(AQUI / "pecas" / "silhar.py").read_text()] if nome == "silhar" else []), lambda faz=faz, kw=kw: faz(**kw))
        MEDIAS[nome] = (t.astype(float) ** 2.2).reshape(-1, 3).mean(0)
        nm = imagem(f"{nome}_normal", normais(a, forca)[::div, ::div])
        nm.colorspace_settings.name = "Non-Color"
        FEITOS[nome] = imagem(nome, t[::div, ::div]), nm
    for nome, (img, _, rug) in ACABADOS.items():
        if img == "silhar_arco":
            continue                     # faz-se com a porta (silhar_arco), quando já se sabe onde a imagem corrida cai no pano
        material(nome, (1, 1, 1), rug, FEITOS[img][0], vcor=True, normal=FEITOS[img][1])
    material("calcada", hexa("#8b837a"), 0.95)
    cubos()
    material("sombra", (0.07, 0.065, 0.06), 1.0)
    material("ferro", (0.16, 0.17, 0.18), 0.5)
    material("madeira_verde", (0.16, 0.33, 0.26), 0.7)
    material("folha_verde", (0.17, 0.275, 0.25), 0.75)
    material("hera", (0.13, 0.19, 0.07), 0.9)
    material("madeira_azul", hexa("#4f7f88"), 0.7)
    material("cinza_viz", (0.74, 0.74, 0.73), 0.9)
    material("base", (0.33, 0.26, 0.20), 0.95)


def silhar_arco(u0, zn, r):
    """Imagem e material do arco das Portas do Sol, com a cor e o relevo na escala da silharia corrida."""
    t, a = silhar.arco(u0, zn, r)
    a = a / np.ptp(silhar.corrida()[1])             # o `guardar` põe o relevo da corrida entre 0 e 1
    nm = imagem("silhar_arco_normal", normais(a, IMAGENS["silhar"][2]))
    nm.colorspace_settings.name = "Non-Color"
    IMAGENS["silhar_arco"] = (silhar.arco, (silhar.W, silhar.Z1 - silhar.Z0), IMAGENS["silhar"][2], {})
    MEDIAS["silhar_arco"], FEITOS["silhar_arco"] = MEDIAS["silhar"], (imagem("silhar_arco", t), nm)
    material("silharia_arco", (1, 1, 1), ACABADOS["silharia_arco"][2], FEITOS["silhar_arco"][0], vcor=True, normal=nm)


def cubos():
    """Calçada de cubos da Poly Haven (square_cobblestone, 2 m) sem as manchas largas da fotografia, que de cima se liam como um
    xadrez de 2 m, e com as juntas mais escuras (V09)."""
    def faz():
        fotos.USADAS.add("square_cobblestone")
        n = 1024
        c = np.asarray(Image.open(fotos.PASTA / "square_cobblestone_cor.jpg").convert("RGB").resize((n, n), Image.LANCZOS), float) / 255
        r = np.asarray(Image.open(fotos.PASTA / "square_cobblestone_relevo.png").convert("L").resize((n, n), Image.LANCZOS), float) / 255
        r = r - ndi.gaussian_filter(r, (n / 14, 0), mode="wrap").mean(1, keepdims=True) + r.mean()       # a última fiada estava afundada: via-se uma barra escura de 2 em 2 m
        T = (c ** 2.2) @ np.array([0.2126, 0.7152, 0.0722])
        T = T / ndi.gaussian_filter(T, n / 14, mode="wrap") * (0.55 + 0.45 * np.clip((r - np.quantile(r, 0.08)) / np.ptp(np.quantile(r, [0.08, 0.5])), 0, 1.2))
        T = np.clip(T / ndi.gaussian_filter(T, n / 14, mode="wrap"), 0.25, 1.7)
        return np.clip(T[..., None] * 0.5, 0, 1).repeat(3, -1) ** (1 / 2.2), r
    t, a = guardar(["cubos", 3], faz)
    m = float((t.astype(float) ** 2.2).mean())
    nm = imagem("calcada_n", normais(a, 6.0))
    nm.colorspace_settings.name = "Non-Color"
    im = imagem("calcada", np.clip((t.astype(float) ** 2.2) / m * np.array(hexa("#9a9184")) ** 2.2, 0, 1) ** (1 / 2.2))
    mt = material("chao_calcada", (1, 1, 1), 0.95, im, vcor=True, normal=nm)
    mt["metros"] = 2.0


LAJES = {"terraco": ("lajedo", "#a3a099"), "plataforma": ("lajedo", "#a9a69a"), "passeio": ("passeio", "#a69e93"), "patio": ("passeio", "#a69e93"), "patio_faixa": ("passeio", "#a69e93"),
         "patio_cubos": ("cubos", None)}


def na_linha(ln, q):
    """(distância ao longo da linha, afastamento) de cada ponto."""
    s = shapely.line_locate_point(ln, shapely.points(q))
    e = np.array(shapely.get_coordinates(shapely.line_interpolate_point(ln, np.clip(s + 0.3, 0, ln.length)))) - shapely.get_coordinates(shapely.line_interpolate_point(ln, np.clip(s - 0.3, 0, ln.length)))
    e /= np.linalg.norm(e, axis=1)[:, None]
    r = q - shapely.get_coordinates(shapely.line_interpolate_point(ln, s))
    return np.column_stack([s, -r[:, 0] * e[:, 1] + r[:, 1] * e[:, 0]])


def lajes(pecas):
    """Terraço da Coroada, plataformas das canhoneiras e passeios da calçada do Meio: lajes em fiadas alinhadas com a obra
    (G12, G06, G13), cada triângulo com a UV no referencial da sua peça."""
    from . import caminhos, canhoneiras
    for nome, (V, F) in pecas.items():
        img, tinta = LAJES[nome]
        c = V[F].mean(1)
        if nome == "terraco":
            t = np.tile([0.9841, 0.1776], (len(F), 1))
            o = np.zeros((len(F), 2))
        elif nome == "plataforma":
            P = canhoneiras.PECAS
            k = np.argmin(np.linalg.norm(c[:, None, :2] - np.array([p.p(-2.1, 0) for p in P])[None], axis=2), axis=1)
            t, o = np.array([p.d for p in P])[k], np.array([p.o for p in P])[k]
        elif nome == "patio":                     # lajes a direito, no esquadro da porta de dentro do revelim
            t, o = np.tile([0.6606, 0.7507], (len(F), 1)), np.tile([-1.28, -378.6], (len(F), 1))
        q = V[F].reshape(-1, 3)[:, :2]
        if nome == "patio_faixa":                 # cada tira é uma só fiada de lajes, a seguir a sua linha
            uv = np.zeros((len(q), 2))
            perto = np.repeat(np.argmin([shapely.distance(shapely.points(c[:, :2]), x) for x, _ in caminhos.PATIO], axis=0), 3)
            for i_, (ln, w) in enumerate(caminhos.PATIO):
                k_ = perto == i_
                uv[k_] = na_linha(ln, q[k_]) * [1, 0.21 / w] + [0.7 * i_, 0.225 + 0.45 * i_]
        if nome == "patio_cubos":                 # fiadas atravessadas à rua, a virar com ela
            uv = na_linha(caminhos.PATIO[0][0], q)[:, ::-1]
        if nome == "passeio":
            # cada triângulo segue o eixo mais próximo (calçada do Meio, pátio do revelim, face da vila do Meio)
            uv = np.zeros((len(q), 2))
            perto = np.repeat(np.argmin([shapely.distance(shapely.points(c[:, :2]), x) for x in caminhos.PASSEIO], axis=0), 3)
        for i_, ln in enumerate(caminhos.PASSEIO if nome == "passeio" else ()):
            k_ = perto == i_
            if not k_.any():
                continue
            q_, q = q, q[k_]
            uv[k_] = na_linha(ln, q)
            q = q_
        if nome in ("terraco", "plataforma", "patio"):
            t, r = np.repeat(t, 3, 0), q - np.repeat(o, 3, 0)
            uv = np.column_stack([(r * t).sum(1), -r[:, 0] * t[:, 1] + r[:, 1] * t[:, 0]])
        me = bpy.data.meshes.new(f"chao_{nome}")
        me.vertices.add(len(V)), me.vertices.foreach_set("co", V.astype(np.float32).ravel())
        me.loops.add(F.size), me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
        me.polygons.add(len(F)), me.polygons.foreach_set("loop_start", (np.arange(len(F)) * 3).astype(np.int32))
        me.update(calc_edges=True)
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", (uv / (IMAGENS[img][1] if img != "cubos" else 2.0)).astype(np.float32).ravel())
        v = 0.80 * (1 + 0.22 * (pedra.ruido(V[:, 0], V[:, 1], 3.5, 31) - 0.5) + 0.2 * (pedra.ruido(V[:, 0], V[:, 1], 1.3, 32) - 0.5))
        if img == "cubos":                        # a cor é a da calçada, com a mesma variação larga
            cor = np.repeat((0.95 + 0.10 * pedra.ruido(V[:, 0], V[:, 1], 6.0, 33))[:, None] ** 2.2, 3, 1)
        else:
            cor = np.clip(np.array(hexa(tinta)) ** 2.2 / MEDIAS[img] / 0.80 * v[:, None], 0, 1)
        ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        ca.data.foreach_set("color", np.hstack([cor, np.ones((len(V), 1))]).astype(np.float32).ravel())
        me.color_attributes.active_color = ca
        mt = {"patio": "chao_passeio", "patio_faixa": "chao_passeio", "patio_cubos": "chao_calcada"}.get(nome, f"chao_{nome}")       # o pátio partilha os materiais
        me.materials.append(K.MATS[mt] if mt in K.MATS else material(mt, (1, 1, 1), 0.95, FEITOS[img][0], vcor=True, normal=FEITOS[img][1]))
        me.shade_smooth()
        ob = bpy.data.objects.new(f"Chao_{nome}", me)
        bpy.context.scene.collection.objects.link(ob)
        ob.parent, ob["elemento"] = K.GRUPOS["Terreno"], "caminhos"


def _ler_foto(tid, n):
    """(cor linear, relevo) de uma fotografia do kit ou da erva seca da Poly Haven guardada em dados/ (só serve Valença)."""
    d = AQUI / "dados" if tid in FOTOS_LOCAIS else fotos.PASTA
    if tid not in FOTOS_LOCAIS:
        fotos.USADAS.add(tid)
    c = np.asarray(Image.open(d / f"{tid}_cor.jpg").convert("RGB").resize((n, n), Image.LANCZOS), float) / 255
    r = np.asarray(Image.open(d / f"{tid}_relevo.png").convert("L").resize((n, n), Image.LANCZOS), float) / 255
    return c ** 2.2, r


# grão de perto do chão natural (L10): fotografias da Poly Haven repetidas de 2 em 2 ou de 4 em 4 m por cima da cor de solo.jpg
GRAOS = {"chao_palha": ("withered_grass", 2.0, 2.2), "chao_terra": ("dry_ground_rocks", 4.0, 3.0)}
AO_MEDIO = 0.60
GANHO = 1.15           # o que a oclusão do grão tira à luz do céu, reposto na cor (M07 e M08 medidas na vitrina)


def grao(nome, cor):
    """Material do chão natural: a cor da classe é a de solo.jpg (uma imagem para toda a base); o grão entra pelo relevo e pela
    oclusão da mesma fotografia, com escala própria (KHR_texture_transform), sem manchas largas para não se ver repetir."""
    tid, metros, forca = GRAOS[nome]
    n = 256 if nome == "chao_terra" else 512           # a terra é pouca

    def faz():
        c, r = _ler_foto(tid, n)
        L = c @ pedra.LUM
        L = L / ndi.gaussian_filter(L, n / 14, mode="wrap")
        r = r - ndi.gaussian_filter(r, n / 14, mode="wrap")
        L = np.clip(L, np.quantile(L, 0.01), np.quantile(L, 0.99))
        return np.repeat(np.clip(L / L.mean() * AO_MEDIO, 0, 1)[..., None], 3, -1), np.clip(r, *np.quantile(r, [0.005, 0.995])) + 0.10 * L
    t, a = guardar(["grao3", tid, metros] + [n] * (n != 512), faz)
    nm, ao = imagem(f"{nome}_n", normais(a, forca)), imagem(f"{nome}_ao", t)
    mt = material(nome, (1, 1, 1), 0.97, cor, normal=nm)
    nt = mt.node_tree
    ao.colorspace_settings.name = "Non-Color"
    uv, mp = nt.nodes.new("ShaderNodeUVMap"), nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (2 * MEIO / metros, 2 * MEIO / metros, 1)
    nt.links.new(uv.outputs["UV"], mp.inputs["Vector"])
    for no in [x for x in nt.nodes if x.type == "TEX_IMAGE" and x.image == nm]:
        nt.links.new(mp.outputs["Vector"], no.inputs["Vector"])
    g = bpy.data.node_groups.get("glTF Material Output")
    if g is None:
        g = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        g.interface.new_socket("Occlusion", in_out="INPUT", socket_type="NodeSocketFloat")
    gn, ti = nt.nodes.new("ShaderNodeGroup"), nt.nodes.new("ShaderNodeTexImage")
    gn.node_tree, ti.image = g, ao
    nt.links.new(mp.outputs["Vector"], ti.inputs["Vector"])
    nt.links.new(ti.outputs["Color"], gn.inputs["Occlusion"])
    return mt


def _solo_img():
    n = 2688

    def faz():
        t = np.asarray(Image.open(AQUI / "dados" / "solo.jpg").convert("RGB").resize((n, n), Image.BICUBIC), np.float32) / 255
        e = _ler_foto("withered_grass", 128)[0] @ pedra.LUM
        g = np.tile(e / ndi.gaussian_filter(e, 9, mode="wrap"), (4, 4)).astype(np.float32)          # 2 m por fotografia, 8 m por quadro
        px = n / (2 * MEIO)
        i = (np.arange(n) / px / 8.0 * 512).astype(int) % 512
        return np.clip(t * (1 + (g[np.ix_(i, i)][..., None] - 1) * 0.28), 0, 1), np.zeros((8, 8))
    return guardar(["solo4", n, (AQUI / "dados" / "solo.jpg").stat().st_mtime], faz)[0]


def coser_nos(P, F, tol=0.012, dz=0.12):
    """Une as juntas em T: um vértice de bordo pousado a meio de uma aresta de bordo passa a ser nó dela, senão a
    compressão das posições abre um fio de píxeis escuros entre as duas peças. Devolve (F, face de origem)."""
    orig = np.arange(len(F))
    for _ in range(8):
        E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        dono, lado = np.tile(np.arange(len(F)), 3), np.repeat([0, 1, 2], len(F))
        k = np.sort(E, 1)
        _, i, c = np.unique(k[:, 0].astype(np.int64) * len(P) + k[:, 1], return_index=True, return_counts=True)
        i = i[c == 1]
        vb = np.unique(E[i])
        seg = shapely.linestrings(np.stack([P[E[i, 0], :2], P[E[i, 1], :2]], 1))
        a, h = shapely.STRtree(shapely.points(P[vb, :2])).query(seg, predicate="dwithin", distance=tol)
        A, B, Q = P[E[i[a], 0]], P[E[i[a], 1]], P[vb[h]]
        d = B - A
        L = np.maximum(np.linalg.norm(d[:, :2], axis=1), 1e-9)
        t = ((Q - A)[:, :2] * d[:, :2]).sum(1) / L**2
        ok = (t * L > 0.02) & ((1 - t) * L > 0.02) & (np.abs(A[:, 2] + t * d[:, 2] - Q[:, 2]) < dz)
        a, h = a[ok], h[ok]
        if not len(a):
            break
        _, u = np.unique(dono[i[a]], return_index=True)          # um nó por face em cada passagem
        f, l_, q = dono[i[a[u]]], lado[i[a[u]]], vb[h[u]]
        T = F[f]
        r = np.arange(len(f))
        v0, v1, v2 = T[r, l_], T[r, (l_ + 1) % 3], T[r, (l_ + 2) % 3]
        F = F.copy()
        F[f] = np.column_stack([v0, q, v2])
        F, orig = np.vstack([F, np.column_stack([q, v1, v2])]), np.concatenate([orig, orig[f]])
    return F, orig


def solo_natural(pecas, cortes=(), terras=()):
    """As classes naturais num só objeto: `chao_solo` (planta) e `chao_encosta` nas faces a mais de 40° do lado de fora das
    muralhas, com a UV ao longo da encosta."""
    V, F, n0 = [], [], 0
    terra = np.concatenate([np.full(len(f), i in terras) for i, (_, f) in enumerate(pecas)])
    liso = []                    # os rasgos das canhoneiras e as faixas escondidas levam sempre o solo: sem riscas de outra cor
    for i, (v, f) in enumerate(pecas):
        liso.append(np.full(len(f), i in cortes))
        V.append(np.asarray(v, float)), F.append(np.asarray(f) + n0)
        n0 += len(v)
    V, F, liso = np.vstack(V), np.vstack(F), np.concatenate(liso)
    # vértices iguais (bordos entre classes) unem-se
    u, inv = np.unique(np.round(V * 500).astype(np.int64), axis=0, return_inverse=True)
    P = np.zeros((len(u), 3))
    P[inv.ravel()[::-1]] = V[::-1]              # fica a posição do chão (a mesma das calçadas), não a da faixa
    F = inv.ravel()[F]
    # os que ficaram a milímetros um do outro (o mesmo ponto lido de duas peças) também
    pr = cKDTree(P).query_pairs(0.0035, output_type="ndarray")
    _, g = connected_components(coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(P), len(P))), directed=False)
    o = np.argsort(g, kind="stable")
    um = o[np.unique(g[o], return_index=True)[1]]
    P, F = P[um], g[F]
    bom = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    F, liso, terra = F[bom], liso[bom], terra[bom]
    nf = len(F)
    F, orig = coser_nos(P, F)
    liso, terra = liso[orig], terra[orig]
    um = np.sort(np.unique(np.sort(F, 1), axis=0, return_index=True)[1])          # triângulos repetidos ou desfeitos pela união
    um = um[(F[um, 0] != F[um, 1]) & (F[um, 1] != F[um, 2]) & (F[um, 0] != F[um, 2])]
    F, liso, terra = F[um], liso[um], terra[um]
    print(f"  chão natural: {len(F) - nf} juntas em T cosidas")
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
    # a textura de encosta só em taludes a sério (mais de 6 m² seguidos): uma face solta lia-se como remendo
    k = np.nonzero(ing)[0]
    if len(k):
        from verificar_agulhas import grupos
        g = grupos(q[k].mean(1), 1.0)
        a = np.linalg.norm(np.cross(q[k, 1] - q[k, 0], q[k, 2] - q[k, 0]), axis=1) / 2
        ing[k[np.bincount(g, a)[g] < 6.0]] = False
    t = _solo_img()
    cor = imagem("chao_solo", np.clip((t[::-1].astype(float) ** 2.2) * GANHO, 0, 1) ** (1 / 2.2))
    grao("chao_palha", cor), grao("chao_terra", cor)
    te = guardar(["encosta4", 512], lambda: (np.clip(_ler_foto("withered_grass", 512)[0] ** (1 / 2.2), 0, 1), np.zeros((8, 8))))[0]
    k = np.array(hexa("#837858")) / te.reshape(-1, 3).mean(0)
    material("chao_encosta", (1, 1, 1), 0.98, imagem("chao_encosta", np.clip(te * k, 0, 1)))
    for x in ("chao_palha", "chao_encosta", "chao_terra"):
        me.materials.append(MATS[x])
    me.polygons.foreach_set("material_index", np.where(ing, 1, np.where(terra, 2, 0)).astype(np.int32))
    me.polygons.foreach_set("use_smooth", (~ing).tolist())
    p, n3 = q.reshape(-1, 3), np.repeat(nr, 3, 0)
    uv = (p[:, :2] + MEIO) / (2 * MEIO)
    h = np.maximum(np.hypot(n3[:, 0], n3[:, 1]), 1e-6)
    i = np.repeat(ing, 3)
    uv[i] = np.column_stack([(p[:, 0] * -n3[:, 1] + p[:, 1] * n3[:, 0]) / h, p[:, 2] / h])[i] / 2.0
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())
    ob = bpy.data.objects.new("Chao_solo", me)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent, ob["elemento"] = K.GRUPOS["Terreno"], "terreno"
    print(f"  chão natural: {len(F)} triângulos, {int(ing.sum())} em encosta")


def forro():
    """Remate de alvenaria: onde o chão ainda faz um degrau a pique À VISTA encostado a uma muralha ou ao muro de um rasgo (pontas de
    panos, fendas de palmo), esse degrau passa a ser do muro. Longe das obras não se mexe: aí o detetor tem de dar zero."""
    import trimesh

    from verificar_agulhas import grupos, ve_ceu

    from . import campo
    ob = bpy.data.objects["Chao_solo"]
    Vs, Fs, n0 = [], [], 0
    for o in bpy.data.objects:
        if o.type != "MESH" or o.name.startswith("arvores"):
            continue
        me = o.data
        me.calc_loop_triangles()
        v, t = np.empty(len(me.vertices) * 3), np.empty(len(me.loop_triangles) * 3, int)
        me.vertices.foreach_get("co", v), me.loop_triangles.foreach_get("vertices", t)
        Vs.append(v.reshape(-1, 3)), Fs.append(t.reshape(-1, 3) + n0)
        n0 += len(Vs[-1])
        if o is ob:
            V, F = Vs[-1], t.reshape(-1, 3)
    T = V[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    ar = np.linalg.norm(n, axis=1)
    n /= np.maximum(ar, 1e-12)[:, None]
    c = T.mean(1)
    from .canhoneiras import PECAS
    rasgo = np.zeros(len(F), bool)
    for p in PECAS:
        k = np.nonzero(np.hypot(*(c[:, :2] - p.o).T) < p.um + 2)[0]
        u, w = p.uw(c[k, 0], c[k, 1])
        rasgo[k] |= (u > -0.9) & (u < p.um + 1.3) & (np.abs(w - p.h(u) - 0.16) < 0.45)
    k = np.nonzero((np.abs(n[:, 2]) < math.cos(math.radians(59))) & (ar > 1e-5) & ((campo.C["arv"].query(c[:, :2])[0] < 1.9) | rasgo))[0]
    k = k[ve_ceu(trimesh.Trimesh(np.vstack(Vs), np.vstack(Fs), process=False), T[k], n[k], 1)]
    m = K.Malha()
    for i in k:
        t = np.array([-n[i, 1], n[i, 0]]) / max(np.hypot(*n[i, :2]), 1e-9)
        m.fixas[len(m.f)] = tuple(n[i])
        m.face(T[i], b.ALV, uv=[(q[:2] @ t, q[2]) for q in T[i]])
    g = grupos(c[k])
    lst = [["pique", *c[k][g == j].mean(0).tolist(), *(n[k][g == j] * ar[k][g == j][:, None]).sum(0).tolist(), float(ar[k][g == j].sum() / 2)] for j in np.argsort(-np.bincount(g, ar[k]))]
    (Path(__file__).resolve().parents[1] / "saida" / "forro.json").write_text(json.dumps({"normais": [x[:7] for x in lst], "areas": [round(x[7], 2) for x in lst]}))
    b.objeto(m, "Escarpas_forro", "escarpas", "Muralhas")
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in k], context="FACES_ONLY")
    bm.to_mesh(ob.data)
    bm.free()
    K.MEDIDAS["forro"] = {"faces": len(k), "area_m2": round(float(ar[k].sum() / 2), 1)}
    print("  degraus à vista encostados a muros, em alvenaria:", K.MEDIDAS["forro"])


def vestir(ob):
    """UV em metros (a corrida dos panos, camada "Corrida", ou a do mundo) à escala de cada imagem, e a cor por vértice."""
    me = ob.data
    esc = float(ob.pop("_uv", 1.0))
    nomes = [m.name if m else "" for m in me.materials]
    c = me.uv_layers.get("Corrida")
    if not any(x in ACABADOS for x in nomes):
        if c:
            me.uv_layers.remove(c)
        return
    nl, nf = len(me.loops), len(me.polygons)
    m = next(x for x in me.uv_layers if x.name != "Corrida")
    u = np.empty(nl * 2, np.float32)
    m.data.foreach_get("uv", u)
    w = u.reshape(-1, 2) * esc
    if c:
        q = np.empty(nl * 2, np.float32)
        c.data.foreach_get("uv", q)
        q = q.reshape(-1, 2)
        w = np.where(np.isfinite(q), q, w)
    co, vi, lt, mi = np.empty(len(me.vertices) * 3), np.empty(nl, int), np.empty(nf, int), np.empty(nf, int)
    me.vertices.foreach_get("co", co), me.loops.foreach_get("vertex_index", vi)
    me.polygons.foreach_get("loop_total", lt), me.polygons.foreach_get("material_index", mi)
    p, k = co.reshape(-1, 3)[vi], np.repeat(mi, lt)
    cor = np.ones((nl, 4), np.float32)
    ca = me.color_attributes.get("Col")
    if ca:
        ca.data.foreach_get("color", cor.reshape(-1))
        me.color_attributes.remove(ca)
    cor = cor[:, :3].astype(float)
    sem = (cor > 0.999).all(1)
    r1, r2 = pedra.ruido(p[:, 0] + p[:, 2], p[:, 1] - 0.6 * p[:, 2], 2.4, 21), pedra.ruido(p[:, 0] - p[:, 2], p[:, 1] + p[:, 2], 0.9, 22)
    t = 0.80 * (1 + 0.30 * (r1 - 0.5) + 0.16 * (r2 - 0.5))
    cor[sem] = (t[:, None] * (1 + (r1 - 0.5)[:, None] * np.array([0.10, 0, -0.12])))[sem]
    for i, nome in enumerate(nomes):
        if nome not in ACABADOS:
            continue
        img, tinta, _ = ACABADOS[nome]
        s = k == i
        w[s] = w[s] / IMAGENS[img][1]
        f = np.where(sem[s], 0.80, 0.72)[:, None]
        cor[s] = np.clip(np.array(hexa(tinta)) ** 2.2 / MEDIAS[img] / f * cor[s], 0, 1)
    for i, nome in enumerate(nomes):
        if nome not in ACABADOS:
            s = k == i
            w[s] = w[s] / esc
            cor[s] = 1.0
    nome = m.name
    m.data.foreach_set("uv", w.astype(np.float32).ravel())
    if c:
        me.uv_layers.remove(me.uv_layers["Corrida"])
    me.uv_layers.active = me.uv_layers[nome]
    me.uv_layers[nome].active_render = True
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
    ca.data.foreach_set("color", np.hstack([cor, np.ones((nl, 1))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca


def vestir_tudo():
    for ob in list(bpy.data.objects):
        if ob.type == "MESH":
            vestir(ob)
