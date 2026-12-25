"""Materiais de Castro Laboreiro. Cada pedra é um volume próprio, por isso a textura da pedra é só o grão do granito:
as juntas são geometria. As cores são as medidas nas condições (M01 pedra, M02 rocha, M03 erva, M04 terra)."""

import math

import bpy
import numpy as np

from kit import solo
from kit.chao_blender import pfbm
from kit.fotos import USADAS, textura_foto
from kit.texturas import fbm, imagem

MATS = {}
COR_PEDRA = (0.665, 0.655, 0.63)
COR_CANTARIA = (0.72, 0.71, 0.68)
TOM_ROCHA = 0.83
# média das texturas que se multiplicam por cor de vértice (que no glTF não passa de 1)
MEDIA_ERVA, MEDIA_SAIBRO, FOLGA_PEDRA = 0.80, 0.84, 1.25
# cor média do chão (sRGB), multiplicada pela textura e pelo tom por vértice; afinadas na vitrina
COR_ERVA = (0.75, 0.562, 0.335)
COR_MANTA = (0.47, 0.42, 0.26)      # chão debaixo do mato: erva e folhas secas, à sombra
COR_TRILHO = (0.84, 0.75, 0.625)
COR_RONDA = (0.74, 0.70, 0.64)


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


def degrau(a, lo, hi):
    """Passagem suave de 0 a 1 entre lo e hi."""
    q = np.clip((a - lo) / (hi - lo), 0, 1)
    return q * q * (3 - 2 * q)


def _quantil(a, q):
    return np.quantile(a[::4, ::4], q)


def roido(n, celulas, semente, oit=6, persistencia=0.68):
    """Ruído periódico com muito pormenor fino (contornos roídos, como os do líquen)."""
    s, tot, a = np.zeros((n, n)), 0.0, 1.0
    for o in range(oit):
        c = int(celulas * 2 ** o)
        if c > n // 2:
            break
        s, tot, a = s + a * (pfbm(n, c, semente + 97 * o, 1) - 0.5), tot + a, a * persistencia
    return s / tot + 0.5


def manchas(n, celulas, semente, parte, orla=0.05, oit=6):
    """Manchas de contorno roído (líquen): 0 a 1, com `parte` da área coberta."""
    a = roido(n, celulas, semente, oit)
    lim = _quantil(a, 1 - parte)
    return degrau(a, lim - orla * 0.6, lim + orla * 1.2)


def liquenes(t, n, metros, semente, claro=0.20, escuro=0.16, verde=0.05, tam=1.0, placas=0.85):
    """Granito com líquen: placas brancas e cinzento-escuras de 5 a 40 cm, pintas miúdas e algum verde-amarelado."""
    c = lambda m: max(3, int(round(metros / (m * tam))))
    onde = 0.35 + 0.9 * degrau(pfbm(n, c(1.7), semente + 9, 3), 0.35, 0.65)   # há zonas com mais líquen do que outras
    br = np.maximum(manchas(n, c(0.42), semente, claro * 0.55), manchas(n, c(0.13), semente + 1, claro * 0.6)) * onde
    pt = manchas(n, max(3, int(round(metros / (0.075 * max(tam, 0.55))))), semente + 2, claro * 0.40, 0.08, 4)
    pr = np.maximum(manchas(n, c(0.50), semente + 3, escuro * 0.7), manchas(n, c(0.11), semente + 4, escuro * 0.5))
    vd = manchas(n, c(0.30), semente + 5, verde)
    m = t.mean()
    for a, cor, f in ((pr, (0.62, 0.62, 0.60), 0.73 * placas), (vd, (0.98, 0.99, 0.80), 0.35), (br, (1.36, 1.37, 1.32), placas), (pt, (1.55, 1.55, 1.50), 0.95)):
        w = np.clip(a * f, 0, 1)[..., None]
        t = t * (1 - w) + (np.array(cor) * m * (0.7 + 0.3 * t / m)) * w
    return t


def textura_erva_seca(n=1024, metros=8.0, semente=19):
    """Erva seca de fim de verão: palha dourada e castanho em traços finos, quase igual de longe (sem manchas verdes)."""
    t, alt = solo.textura_erva_fina(n=n, metros=metros, semente=semente)
    lum = t.mean(2)
    lum = lum / fbm_largo(lum)                       # tira as manchas largas: ficam só as folhas
    lum = lum + 0.10 * (pfbm(n, int(metros / 0.22), semente + 3, 3) - 0.5) * 2
    q = degrau(lum, *(_quantil(lum, x) for x in (0.05, 0.97)))[..., None]
    cor = np.array([0.76, 0.71, 0.62]) * (1 - q) + np.array([1.20, 1.20, 1.16]) * q
    casta = manchas(n, int(metros / 0.55), semente + 7, 0.24, 0.12)[..., None]   # restos castanhos (fetos e urze secos)
    cor = cor * (1 - 0.50 * casta) + cor * np.array([0.80, 0.70, 0.60]) * 0.50 * casta
    # touceiras: cabeças de palha de um palmo com a sombra entre elas
    touca = 0.6 * roido(n, int(metros / 0.20), semente + 12, 4) + 0.8 * roido(n, int(metros / 0.62), semente + 14, 5)
    touca = (touca - fbm_largo(touca, n / metros * 0.7))
    touca = np.clip(touca / (touca.std() + 1e-9), -2, 2)
    cor = cor * (1 + 0.085 * touca)[..., None] * (1 - 0.10 * np.clip(-touca - 0.5, 0, 1.5))[..., None] ** np.array([0.6, 1.0, 1.5])
    alt = alt / (alt.std() + 1e-9) + 1.6 * touca
    alt = alt * 0.05
    return cor / cor.reshape(-1, 3).mean(0), alt


def fbm_largo(a, sig=30):
    """Média gaussiana periódica (por Fourier: com janelas largas é muito mais rápida)."""
    sy, sx = sig if np.ndim(sig) else (sig, sig)
    f = np.fft.rfft2(a)
    ky, kx = np.fft.fftfreq(a.shape[0])[:, None], np.fft.rfftfreq(a.shape[1])[None, :]
    return np.fft.irfft2(f * np.exp(-2 * np.pi ** 2 * ((ky * sy) ** 2 + (kx * sx) ** 2)), a.shape)


def textura_rocha(n, metros, semente, riscos=False):
    """Granito dos penedos. riscos: diaclases paralelas ao longo de v (as lajes de nascente, no sentido da encosta)."""
    # da foto só interessa o grão: um quarto da imagem, repetido, chega (as manchas são todas próprias)
    g, alt = textura_foto("rock_01", n=n // 2, metros=4.0, cor=(0.70, 0.70, 0.69), contraste=0.85, saturacao=0.12, variacao=0.0,
                          liquen=0.0, semente=semente)
    g, alt = np.tile(g, (2, 2, 1)), np.tile(alt, (2, 2))
    g = g / fbm_largo(g.mean(2), 9)[..., None]                       # sem as nuvens da foto, que se repetem
    g = np.clip(1 + 1.9 * (g - 1), 0.35, 1.8) * 0.70
    escuros = manchas(n, int(metros / 0.05), semente + 15, 0.16, 0.10, 3)[..., None]      # pintas de líquen preto
    g = g * (1 - 0.34 * escuros)
    g = g * (0.78 + 0.44 * pfbm(n, int(metros / 1.6), semente + 11, 5))[..., None]
    g = liquenes(g, n, metros, semente + 20, claro=0.20, escuro=0.30, verde=0.05, tam=0.42)
    alt = alt - fbm_largo(alt, n // 60)
    alt = alt / (alt.std() + 1e-9) * 0.05
    if riscos:
        r = np.random.default_rng(semente)
        u = np.arange(n) / n
        onda = (pfbm(n, 3, semente + 31, 3) - 0.5) * 0.03
        sulco = np.zeros((n, n))
        faixa = np.zeros((n, n))
        # diaclases: passo de 0,4 a 4 m, cada uma com o seu rumo, a sua ondulação e o seu comprimento (V01 e V03)
        v = u[:, None]
        c = np.cumsum(r.choice((0.45, 0.8, 1.6, 2.8, 4.0), 40, p=(0.24, 0.20, 0.22, 0.20, 0.14)) * r.uniform(0.7, 1.3, 40))
        c = c[c < metros - 0.4] / metros
        for i, ci in enumerate(c):
            foge = r.uniform(0.006, 0.050) * np.sin(2 * np.pi * (v + r.random())) + r.uniform(0.004, 0.014) * np.sin(2 * np.pi * (2 * v + r.random()))
            foge = foge + 0.05 * (pfbm(n, 6, semente + 60 + i, 4)[:, [n // 3]] - 0.5)
            d = np.abs((u[None, :] + 0.6 * onda - foge - ci + 0.5) % 1.0 - 0.5) * metros
            meio, comp = r.random(), r.uniform(0.10, 0.46)          # acaba nas pontas; as mais compridas interrompem-se
            f = degrau(comp - np.abs((v - meio + 0.5) % 1.0 - 0.5), 0.0, 0.07) * degrau(pfbm(n, 5, semente + 40 + i, 2)[:, [n // 2]], 0.24, 0.44)
            sulco = np.maximum(sulco, np.exp(-(d / (r.uniform(0.012, 0.055) * (0.5 + 0.5 * f))) ** 2) * f * r.uniform(0.35, 1.0))
            if r.random() < 0.3:
                faixa += r.choice((-1.6, 1)) * np.exp(-(d / r.uniform(0.12, 0.45)) ** 2) * f
        for i in range(7):      # quebras curtas, atravessadas às outras
            a, x0, y0, L = r.uniform(0.6, 1.3) * r.choice((-1, 1)), r.random(), r.random(), r.uniform(0.35, 1.3)
            du, dv = ((u[None, :] - x0 + 0.5) % 1 - 0.5) * metros, ((v - y0 + 0.5) % 1 - 0.5) * metros
            s_, d = du * np.sin(a) + dv * np.cos(a), np.abs(du * np.cos(a) - dv * np.sin(a) + 0.5 * onda * metros)
            sulco = np.maximum(sulco, np.exp(-(d / 0.022) ** 2) * degrau(L - np.abs(s_), 0, 0.3) * r.uniform(0.4, 0.8))
        esc = fbm_largo(r.random((n, n)), (n / 14, n / 340))   # escorrências finas
        esc = (esc - esc.mean()) / esc.std()
        g = g * (1 + 0.030 * esc + 0.07 * faixa)[..., None] * (1 - 0.58 * sulco)[..., None]
        alt = alt - 0.20 * sulco
    return np.clip(g, 0, 1), alt


def meia(a):
    """Metade da resolução, por média (mapas de normais mais leves)."""
    return (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4


def guardado(nome, faz):
    """Texturas procedimentais guardadas em saida/ enquanto este ficheiro não mudar (são o passo mais lento)."""
    import hashlib
    from pathlib import Path
    h = hashlib.md5(Path(__file__).read_bytes().split(b"def guardado")[0].split(b"def normais")[1]).hexdigest()[:10]
    p = Path(__file__).resolve().parents[1] / "saida" / f"tex-{nome}-{h}.npz"
    if not p.exists():
        for velho in p.parent.glob(f"tex-{nome}-*.npz"):
            velho.unlink()
        p.parent.mkdir(exist_ok=True)
        a, b = faz()
        np.savez(p, a=a.astype(np.float32), b=b.astype(np.float32))
    q = np.load(p)
    USADAS.add("rock_01")
    return q["a"].astype(float), q["b"].astype(float)


def textura_pedra():
    g, alt = textura_foto("rock_01", n=1024, metros=4.0, cor=(0.8, 0.8, 0.8), contraste=0.9, saturacao=0.15, variacao=0.0,
                          liquen=0.0, semente=112)
    g = g / fbm_largo(g.mean(2), 7)[..., None]        # só o grão: as estrias da foto lembravam xisto
    return np.clip(1 + 1.5 * (g - 1), 0.4, 1.7) * 0.8, alt - fbm_largo(alt, 9)


def textura_ramagem(n=512, semente=5):
    """Ramagem miúda para a massa interior dos arbustos: folhas estreitas sobrepostas, as de baixo quase pretas (repete)."""
    r = np.random.default_rng(semente)
    v, u = np.mgrid[0:n, 0:n].astype(np.float32)
    t = np.full((n, n), 0.20, np.float32)
    k = 5200
    for i in range(k):
        x, y, a, L, w = r.uniform(0, n), r.uniform(0, n), r.normal(math.pi / 2, 0.75), r.uniform(9, 24), r.uniform(1.6, 3.6)
        m = int(L) + 3
        ix, iy = np.arange(int(x) - m, int(x) + m) % n, np.arange(int(y) - m, int(y) + m) % n
        g, h = np.meshgrid(np.arange(-m, m), np.arange(-m, m))
        s, d = g * math.cos(a) + h * math.sin(a), -g * math.sin(a) + h * math.cos(a)
        folha = np.abs(d) < w * (1 - np.abs(s) / L)
        bloco = t[np.ix_(iy, ix)]
        tom = (0.22 + 0.72 * (i / k) ** 1.6) * r.uniform(0.75, 1.15)
        t[np.ix_(iy, ix)] = np.where(folha, tom * (0.85 + 0.15 * s / L), bloco)
    return np.clip(t, 0, 1)


def criar():
    # pedra: grão miúdo do granito com líquen; cada silhar mostra outro bocado (desvio da UV por pedra)
    g, alt_g = guardado("grao", textura_pedra)
    pd = guardado("pedra", lambda: (liquenes(g, 1024, 4.0, 500, claro=0.44, escuro=0.13, verde=0.03, tam=0.27, placas=0.66),) * 2)[0]
    nrm = imagem("granito_normal", normais(meia(alt_g), 4.0))
    material("pedra", (1, 1, 1), 0.92, imagem("pedra", np.clip(pd / pd.mean() * np.array(COR_PEDRA) * FOLGA_PEDRA, 0, 1)), True, nrm, 0.8)
    ct = guardado("cantaria", lambda: (liquenes(g, 1024, 4.0, 700, claro=0.24, escuro=0.08, verde=0.02, tam=0.24, placas=0.40),) * 2)[0]
    material("cantaria", (1, 1, 1), 0.9, imagem("cantaria", np.clip(ct / ct.mean() * np.array(COR_CANTARIA) * FOLGA_PEDRA, 0, 1)), True, nrm, 0.6)
    material("junta", (0.20, 0.19, 0.17), 1.0)
    ada, alt_a = solo.textura_saibro_fino(n=1024, metros=6.0)
    ada = ada / fbm_largo(ada.mean(2), 60)[..., None]
    ada = ada / ada.reshape(-1, 3).mean(0)
    saibro_n = imagem("saibro_normal", normais(meia(alt_a), 3.0))
    saibro = imagem("saibro", np.clip(ada * MEDIA_SAIBRO, 0, 1))
    material("adarve", (1, 1, 1), 0.97, saibro, True, saibro_n, 0.6)
    material("chao_trilho", (1, 1, 1), 0.97, saibro, True, saibro_n, 0.6)
    er, alt_e = guardado("erva", textura_erva_seca)
    material("chao_erva", (1, 1, 1), 0.97, imagem("chao_erva", np.clip(er * MEDIA_ERVA, 0, 1)), True,
             imagem("chao_erva_n", normais(meia(alt_e), 1.6)), 0.6)
    roc, alt_r = guardado("rocha", lambda: textura_rocha(2048, 8.0, 71))
    material("rocha_aflora", (1, 1, 1), 0.92, imagem("rocha_aflora", roc), True, imagem("rocha_aflora_normal", normais(meia(alt_r), 6.0)), 0.8)
    laj, alt_l = guardado("laje", lambda: textura_rocha(2048, 11.0, 83, riscos=True))
    material("rocha_laje", (1, 1, 1), 0.92, imagem("rocha_laje", laj), True, imagem("rocha_laje_normal", normais(meia(alt_l), 6.0)), 0.8)
    material("fundo_escuro", (0.07, 0.065, 0.06), 1.0)
    material("cal", (0.90, 0.90, 0.875), 0.85, vcor=True)
    material("faixa_preta", (0.13, 0.13, 0.135), 0.85)
    material("base", (0.33, 0.26, 0.20), 0.95)
    material("agua", (0.17, 0.19, 0.16), 0.12)
    material("ferro", (0.26, 0.42, 0.42), 0.6)           # ferragens pintadas de verde (M07: #42696a)
    material("corrimao", (0.42, 0.29, 0.21), 0.7)       # tubo castanho da subida norte (fotos 64 e 69)
    material("chapa", (0.60, 0.63, 0.64), 0.4)
    material("madeira_porta_sol", (1, 1, 1), 0.88, vcor=True)
    material("madeira_porta_traicao", (1, 1, 1), 0.88, vcor=True)
    material("folhagem", (1, 1, 1), 0.95, None, True).use_backface_culling = True   # cor por vértice, sem recortes
    rm = textura_ramagem()
    material("ramagem", (1, 1, 1), 0.95, imagem("ramagem", np.repeat(rm[..., None], 3, 2)), True).use_backface_culling = True
    return MATS


def tom_rocha(V, N):
    """Tom da rocha por vértice: mais claro em cima (líquen e sol), escorrências escuras nas faces a pique, no sentido da água."""
    x, y, z = V.T
    a = fbm(x + z * 0.7, y - z * 0.6, 5.0, 301)
    b = fbm(x * 1.0 + z, y + z * 1.3, 1.3, 311)
    v = 0.98 + 0.12 * (a - 0.5) + 0.16 * (b - 0.5) + 0.06 * np.clip(N[:, 2], -1, 1)
    # ao longo da face (horizontal) o ruído é fino; na vertical é comprido: riscos que descem
    s = x * N[:, 1] - y * N[:, 0]
    e = fbm(s, z * 0.12 + 0.05 * (x + y), 0.55, 331)
    pique = np.clip(1.15 - np.abs(N[:, 2]) * 1.35, 0, 1)
    v = v * (1 - 0.30 * np.clip((e - 0.54) / 0.16, 0, 1) * pique) * (1 + 0.10 * np.clip((0.40 - e) / 0.14, 0, 1) * pique)
    q = 0.5 + 0.5 * np.sin(a * 9.0)
    # granito sem líquen, rosado: às manchas largas e sobretudo no dorso ao pé da ponta sul (foto 35) e junto ao chão
    h = 0.55 * np.clip((fbm(x + 0.5 * z, y - 0.4 * z, 7.0, 341) - 0.50) / 0.12, 0, 1)
    h = np.maximum(h, np.clip(1.5 - np.hypot(x - 8.8, y + 72.0) / 3.4, 0, 1) * np.clip((15.4 - z + 1.2 * (b - 0.5)) / 0.8, 0.25, 1))[:, None]
    return np.stack([v * (1.0 + 0.02 * q), v, v * (0.985 - 0.035 * q)], 1) * TOM_ROCHA * (1 + h * np.array([0.24, 0.11, -0.02]))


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


def normais_f(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]


def normais_v(V, F):
    F = np.asarray(F)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], n)
    return N / np.maximum(np.linalg.norm(N, axis=1), 1e-12)[:, None]


__all__ = ["MATS", "criar", "tom_rocha", "normais_v", "abertura"]
