"""Materiais da Sé de Silves: um por elemento, com o desenho feito para as fotografias (se40, se27, se01, se37, se39, se44).

- grés em silhares de fiada 0,32 m (a dos dentes dos cunhais em se.py), com a cor sorteada pedra a pedra: ocre-alaranjado no corpo
  do portal, vinho, ocre e amarelado misturados na cabeceira, vinho nos cunhais;
- cal: branca, com manchas leves e picadas; a fachada poente e o fuste da torre são pinturas únicas, com as escorrências e as
  falhas de reboco no sítio;
- telha de canudo do kit (com relevo): laranja nas naves, parda e com líquen no transepto, na abside e nos corpos baixos."""
import bpy
import numpy as np
from scipy import ndimage as ndi

import texturas as TXT
from kit.fotos import _fbm_periodico
from kit.geometria import normais
from kit.materiais import material
from kit.telhas import material_telha
from kit.texturas import imagem

FIADA = 0.32
_lin, _passo = TXT._lin, TXT._passo

COR = {   # albedo sRGB, acertado na vitrina contra as medianas das fotografias (condicoes.json, M03–M08)
    "cal": (0.975, 1.0, 1.0), "portal": (0.74, 0.50, 0.32), "portal_junta": (0.52, 0.36, 0.24), "cab": (0.50, 0.33, 0.26), "cab_junta": (0.40, 0.30, 0.24),
    "cunhal": (0.45, 0.23, 0.17), "cunhal_junta": (0.62, 0.47, 0.36), "vinho": (0.52, 0.33, 0.27), "telha": (0.61, 0.255, 0.125), "telha_velha": (0.50, 0.38, 0.29),
    "madeira": (0.36, 0.135, 0.07), "calcario": (0.80, 0.72, 0.58), "degrau": (0.74, 0.65, 0.53)}


def _linhas(metros, comp, semente, varia=0.0):
    """Fiadas de 0,32 m; com `varia`, cada par de fiadas reparte os seus 0,64 m de forma desigual (cabeceira, se01 e se06)."""
    rng = np.random.default_rng(semente)
    out, h0 = [], FIADA
    for k in range(int(round(metros / FIADA))):
        h0 = FIADA * (1 + rng.uniform(-varia, varia)) if k % 2 == 0 else 2 * FIADA - h0
        c = []
        while metros - sum(c) > comp[1] + comp[0]:
            c.append(float(rng.uniform(*comp)))
        r = metros - sum(c)
        c += [r] if r <= comp[1] else [r * 0.45, r * 0.55]
        j = int(rng.integers(len(c)))
        out.append((h0, c[j:] + c[:j]))
    return out


def silhares(n, metros, cor, junta, comp, cores, semente, desvio=0.10, junta_m=0.012, rude=0.35, sujo=0.0, varia=0.0, manchas=0.0):
    """Silhares com a cor sorteada por pedra: cores = [(cor sRGB, peso)]. sujo: manchas escuras largas da humidade."""
    tin = []
    for c, p in cores:
        tin += [tuple(_lin(c) / _lin(cor))] * p
    t, a = TXT._silhares(n, metros, _linhas(metros, comp, semente, varia), cor, junta, junta_m, desvio, semente, gasto=0.014, grao=0.7, tintas=tin, rude=rude)
    if manchas:                    # zonas onde domina o ocre e zonas onde domina o vermelho (fotografia noturna do Tiago)
        s = (_passo(_fbm_periodico(n, semente + 47, base=2, oit=4), 0.36, 0.64)[..., None] - 0.5) * manchas
        t = (np.clip(t, 0, 1) ** 2.2 * (1 + s * np.array([0.55, 0.85, 0.80]))) ** (1 / 2.2)
    if sujo:
        s = _passo(_fbm_periodico(n, semente + 31, base=3, oit=5), 0.52, 0.72)[..., None]
        t = np.clip(t, 0, 1) ** 2.2 * (1 - sujo * s * np.array([0.92, 0.95, 0.95]))
        t = t ** (1 / 2.2)
    return t, a


def cal(n, metros, cor, semente=301):
    """Cal que se repete: manchas largas quase invisíveis, cinzento leve e picadas raras do reboco."""
    a, b, f = (_fbm_periodico(n, semente + k, base=max(2, int(metros * q)), oit=o) for k, q, o in ((0, 0.4, 5), (1, 1.5, 4), (2, 6, 4)))
    t = np.clip(_lin(cor) * (1.02 - 0.03 * _passo(a, 0.48, 0.75) - 0.03 * (b - 0.5))[..., None], 0, 1)
    c = 0.6 * f + 0.4 * b
    m = _passo(c, np.quantile(c, 0.9985), np.quantile(c, 0.9998))[..., None]
    return np.clip(t * (1 - m) + _lin((0.72, 0.62, 0.48)) * m, 0, 1) ** (1 / 2.2)


def cal_pintada(quadro, pxm, cor, faixas, falhas, semente):
    """Pintura única de uma parede: quadro (s0, s1, z0, z1) em metros, pxm px por metro. faixas = [(s, z de cima, comprimento, meia
    largura, força, cor)] escorrências; falhas = [(s, z, rs, rz, fração)] zonas onde a cal caiu."""
    s0, s1, z0, z1 = quadro
    w, h = int(round((s1 - s0) * pxm)), int(round((z1 - z0) * pxm))
    n = int(np.ceil(max(w, h) / 64) * 64)
    L = n / pxm
    ru = lambda k, m, o: _fbm_periodico(n, semente + k, base=max(2, int(L / m)), oit=o)[:h, :w]      # noqa: E731
    S, Z = np.meshgrid(s0 + (np.arange(w) + 0.5) / pxm, z0 + (np.arange(h) + 0.5) / pxm)
    larga, media, fina, ond = ru(0, 5.0, 5), ru(1, 1.0, 5), ru(2, 0.16, 3), ru(3, 2.0, 3)
    t = np.clip(_lin(cor) * (1.02 - 0.03 * _passo(larga, 0.48, 0.75) - 0.03 * (media - 0.5))[..., None], 0, 1)
    fio = ndi.gaussian_filter1d(np.random.default_rng(semente).normal(size=(h, w)), 0.55 * pxm, axis=0, mode="wrap")
    fio = ndi.gaussian_filter1d(fio, 0.8, axis=1)
    fio = np.clip(0.5 + fio / fio.std() * 0.22, 0, 1)                # fios verticais da água
    for s, zt, comp, mw, forca, c in faixas:
        k = (zt - Z) / comp
        ds = S - s - 0.25 * (ond - 0.5) * np.clip(k, 0, 1)
        q = np.exp(-(ds / (mw * (1.0 - 0.45 * np.clip(k, 0, 1)))) ** 2) * _passo(k, -0.01, 0.02) * (1 - _passo(k, 0.35, 1.0))
        q = np.clip(q * forca * (0.35 + 1.0 * fio) * (0.55 + 0.9 * media) * (0.45 + 1.1 * _passo(0.5 * fina + 0.5 * media, 0.44, 0.58)), 0, 0.92)[..., None]
        t = t * (1 - q) + _lin(c) * q
    c = 0.55 * media + 0.45 * fina                                   # falhas do reboco, de bordo picado
    lim = np.quantile(c, 0.9965)
    m = _passo(c, lim, lim + 0.01)
    for s, z, rs, rz, fr in falhas:
        d = np.sqrt(((S - s) / rs) ** 2 + ((Z - z) / rz) ** 2)
        z_ = d < 1
        if z_.any():
            q = c + 0.10 * (1 - d)
            m = np.maximum(m, _passo(q, np.quantile(q[z_], 1 - fr), np.quantile(q[z_], 1 - fr) + 0.012) * (d < 1.15))
    m = m[..., None]
    t = t * (1 - m) + _lin((0.70, 0.57, 0.42)) * (0.75 + 0.5 * fina)[..., None] * m
    g = np.abs(ru(5, 1.6, 4) - 0.5)                                  # fendas finas
    t = t * (1 - 0.20 * np.clip(1 - g / 0.0035, 0, 1) * _passo(larga, 0.42, 0.55))[..., None]
    return np.clip(t, 0, 1) ** (1 / 2.2)


CZ, OC = (0.38, 0.36, 0.33), (0.66, 0.50, 0.32)
FAIXAS_F = [(-6.35, 53.8, 7.5, 0.20, 0.80, CZ), (5.95, 53.75, 7.0, 0.20, 0.80, CZ), (-3.42, 55.3, 7.5, 0.17, 0.75, CZ), (2.55, 55.4, 6.5, 0.17, 0.80, CZ), (-1.95, 56.7, 2.8, 0.26, 0.42, CZ),
            (1.05, 56.7, 3.2, 0.26, 0.42, CZ), (-0.45, 52.0, 5.0, 0.22, 0.60, OC), (-0.45, 58.4, 2.6, 0.30, 0.35, CZ), (-8.3, 52.4, 9.0, 0.28, 0.45, CZ), (7.95, 52.3, 6.0, 0.26, 0.40, CZ),
            (-5.05, 54.2, 4.0, 0.20, 0.35, CZ), (4.45, 54.2, 4.0, 0.20, 0.35, CZ), (-7.4, 53.0, 5.0, 0.20, 0.35, CZ), (7.0, 52.9, 4.5, 0.20, 0.35, CZ)]
FALHAS_F = [(-5.9, 39.6, 0.8, 1.6, 0.16), (5.0, 39.6, 0.8, 1.4, 0.10), (2.4, 51.5, 0.35, 2.5, 0.12), (-3.3, 51.0, 0.3, 2.4, 0.10), (-7.3, 41.0, 1.0, 1.2, 0.06)]
FAIXAS_T = [(-0.55, 51.8, 3.6, 0.35, 0.50, CZ), (0.45, 51.8, 3.0, 0.30, 0.45, CZ), (0.0, 48.5, 2.2, 0.26, 0.45, OC), (1.55, 46.3, 3.2, 0.22, 0.35, CZ), (-1.55, 46.3, 4.0, 0.22, 0.40, CZ),
            (-2.15, 46.2, 6.0, 0.25, 0.35, CZ), (2.25, 46.0, 5.0, 0.22, 0.25, CZ), (0.4, 46.9, 3.0, 0.30, 0.22, CZ)]
FALHAS_T = [(-1.9, 43.2, 0.45, 1.6, 0.14), (0.1, 47.9, 0.6, 0.5, 0.18), (-1.2, 41.9, 0.4, 0.5, 0.12), (0.0, 38.4, 2.4, 0.7, 0.05)]


def calcada_miuda(n=640, metros=5.0, lado=0.10, semente=83):
    """Calçada miúda à volta da Sé (se03, se07): cubos de c. 10 cm com pouco contraste, para não desenhar uma quadrícula ao longe."""
    from kit.solo import textura_calcada_fiadas
    t, a = textura_calcada_fiadas(n=n, metros=metros, lado=lado, semente=semente)
    t = np.asarray(t, float)
    baixa = ndi.gaussian_filter(t, (n / 12, n / 12, 0), mode="wrap")             # sem manchas largas, que se repetiam de 5 em 5 m
    t = (t / np.maximum(baixa, 0.05)) ** 0.55
    return t / t.reshape(-1, 3).mean(0), 0.6 * a


# face nascente do anexo: placas de reboco caído em baixo e junto ao beirado, e a mancha de humidade ao longo do transepto
CA = (0.40, 0.33, 0.26)
FAIXAS_A = [(-13.30, 43.7, 7.6, 0.30, 0.95, CA), (-13.75, 42.6, 6.0, 0.35, 0.30, CZ), (-16.4, 43.7, 3.0, 0.5, 0.12, CZ)]
FALHAS_A = [(-13.95, 42.75, 0.50, 0.42, 0.62), (-15.35, 43.2, 0.17, 0.15, 0.9), (-18.6, 40.2, 0.45, 0.85, 0.55), (-18.0, 39.1, 0.7, 0.35, 0.5), (-16.9, 39.35, 0.75, 0.55, 0.6),
            (-16.0, 39.75, 0.55, 0.40, 0.6), (-15.2, 39.75, 0.3, 0.12, 0.5)]


def criar(px, quadro_f, quadro_t, quadro_a):
    from kit import solo
    solo.TEXTURAS["calcada_miuda"] = (calcada_miuda, 5.0, 640, 256, 3.0, 0.6)     # a classe calcada_se da PALETA_CHAO usa-a
    def pedra(nome, arr, metros, forca=0.7, relevo=None, vcor=False, pxn=None):
        t, a = arr
        n = pxn or t.shape[0] // 2
        a2 = ndi.zoom(a, n / a.shape[0], order=1, mode="grid-wrap", grid_mode=True)
        material(nome, (1, 1, 1), 0.93, imagem(nome, t), normal=imagem(nome + "_n", normais(a2, relevo or 4.5)), forca=forca, escala=2.0 / metros, vcor=vcor)

    C = COR
    pedra("se_gres_portal", silhares(px(768), 5.12, C["portal"], C["portal_junta"], (0.40, 0.72),
                                     [((0.75, 0.51, 0.30), 5), ((0.80, 0.59, 0.37), 3), ((0.70, 0.45, 0.26), 3), ((0.73, 0.48, 0.33), 1), ((0.63, 0.43, 0.27), 1)], 311, 0.06, junta_m=0.010, rude=0.18), 5.12, forca=0.4, relevo=3.4)
    # silhares da cabeceira: os tons das fotografias a 60 % da distância à média, para o xadrez não gritar
    cab = [((0.41, 0.25, 0.20), 5), ((0.46, 0.30, 0.235), 4), ((0.55, 0.42, 0.31), 5), ((0.61, 0.49, 0.36), 4), ((0.51, 0.38, 0.29), 4), ((0.36, 0.23, 0.19), 2)]
    med = np.average([c for c, _ in cab], axis=0, weights=[p for _, p in cab])
    cab = [(tuple(1.06 * np.array([0.98, 1.0, 0.94]) * (med + 0.85 * (np.array(c) - med))), p) for c, p in cab]
    pedra("se_gres_cab", silhares(px(1024), 7.68, C["cab"], C["cab_junta"], (0.38, 0.85), cab, 317, 0.05, junta_m=0.010, rude=0.35, sujo=0.35, varia=0.28, manchas=0.8), 7.68, forca=0.55, vcor=True, pxn=px(384), relevo=1.9)     # o relevo mede-se por píxel: baixa com o tamanho da imagem
    pedra("se_gres_cunhal", silhares(px(512), 2.56, C["cunhal"], C["cunhal_junta"], (0.50, 0.95),
                                     [((0.45, 0.23, 0.17), 4), ((0.40, 0.20, 0.16), 2), ((0.52, 0.29, 0.20), 2), ((0.56, 0.37, 0.25), 1)], 323, 0.08, rude=0.35), 2.56, forca=0.55)
    # molduras, colunelos e aduelas: a mesma pedra sem juntas
    for nome, c, s in (("se_gres_moldura", tuple(0.94 * v for v in C["portal"]), 331), ("se_gres_portal_b", (0.68, 0.43, 0.27), 332), ("se_gres_cab_b", (0.55, 0.41, 0.29), 333),
                       ("se_calcario", C["calcario"], 334), ("se_calcario_f", tuple(v * k for v, k in zip(C["calcario"], (0.83, 0.80, 0.74))), 335),
                       ("se_gres_escuro", (0.42, 0.31, 0.22), 336), ("se_pinaculo", (0.62, 0.52, 0.39), 337)):
        t, a = TXT.pedra_lisa(px(256), c, semente=s)
        t = (0.45 * t + 0.55 * ndi.gaussian_filter(t, (6, 6, 0), mode="wrap")) if "calcario" in nome else t      # o calcário tem o grão muito mais fino
        material(nome, (1, 1, 1), 0.92, imagem(nome, t), normal=imagem(nome + "_n", normais(a, 1.0)), forca=0.5, escala=2.0 / 1.5)
    t, a = TXT._silhares(px(256), 2.56, _linhas(2.56, (0.7, 1.3), 341), C["degrau"], (0.50, 0.43, 0.35), 0.010, 0.06, 341, gasto=0.02, grao=0.8)
    material("se_degrau", (1, 1, 1), 0.95, imagem("se_degrau", t), normal=imagem("se_degrau_n", normais(a[::2, ::2], 1.0)), forca=0.5, escala=2.0 / 2.56)
    material("se_cal", (1, 1, 1), 0.92, imagem("se_cal", cal(px(512), 8.0, C["cal"])), escala=2.0 / 8.0)
    # cal velha da cúpula, com líquen e humidade (se39)
    n = px(512)
    t = cal(n, 8.0, C["cal"], 305)
    a, b = _fbm_periodico(n, 306, base=5, oit=6), _fbm_periodico(n, 307, base=26, oit=4)
    q = (0.80 * _passo(0.45 * a + 0.55 * b, 0.44, 0.58))[..., None]
    material("se_cal_velha", (1, 1, 1), 0.95, imagem("se_cal_velha", (_lin(t) * (1 - q) + _lin((0.60, 0.52, 0.38)) * (0.6 + 0.8 * b)[..., None] * q) ** (1 / 2.2)), escala=2.0 / 8.0)
    material("se_cal_fachada", (1, 1, 1), 0.92, imagem("se_cal_fachada", cal_pintada(quadro_f, 60 if px(4) == 4 else 15, C["cal"], FAIXAS_F, FALHAS_F, 351)))
    material("se_cal_torre", (1, 1, 1), 0.92, imagem("se_cal_torre", cal_pintada(quadro_t, 70 if px(4) == 4 else 16, C["cal"], FAIXAS_T, FALHAS_T, 361)))
    material("se_cal_anexo", (1, 1, 1), 0.92, imagem("se_cal_anexo", cal_pintada(quadro_a, 64 if px(4) == 4 else 15, C["cal"], FAIXAS_A, FALHAS_A, 363)))
    # a cal virada a norte: branca nas fotografias (se16, se33), porque a praça clara a alumia; no visor não há essa luz refletida
    material("se_cal_norte", (1, 1, 1), 0.92, imagem("se_cal_norte", cal(px(512), 8.0, C["cal"])), escala=2.0 / 8.0)
    b = bpy.data.materials["se_cal_norte"].node_tree.nodes["Principled BSDF"]
    b.inputs["Emission Color"].default_value = (1.0, 0.97, 0.92, 1)
    b.inputs["Emission Strength"].default_value = 0.20
    # pintura vinho gasta: manchas de tom e lascas claras
    n = px(512)
    a, b = _fbm_periodico(n, 371, base=2, oit=5), _fbm_periodico(n, 372, base=20, oit=3)
    q = 0.5 * a + 0.5 * b
    m = _passo(q, np.quantile(q, 0.9990), np.quantile(q, 0.9999))[..., None]
    t = _lin(C["vinho"]) * (0.86 + 0.28 * a + 0.10 * (b - 0.5))[..., None]
    material("se_vinho", (1, 1, 1), 0.88, imagem("se_vinho", np.clip(t * (1 - m) + _lin((0.72, 0.58, 0.45)) * m, 0, 1) ** (1 / 2.2)), escala=2.0 / 4.0)
    # madeira pintada: veio vertical
    n = px(256)
    v = ndi.gaussian_filter1d(ndi.gaussian_filter1d(np.random.default_rng(381).normal(size=(n, n)), n / 9, axis=0, mode="wrap"), 0.7, axis=1, mode="wrap")
    t = _lin(C["madeira"]) * np.clip(1 + 0.16 * v / v.std(), 0.55, 1.5)[..., None]
    material("se_madeira", (1, 1, 1), 0.75, imagem("se_madeira", np.clip(t, 0, 1) ** (1 / 2.2)), escala=2.0 / 1.2)
    material_telha("se_telha", C["telha"], semente=391, n=max(256, px(512)), liquen=0.05, sujidade=0.20, escura=0.03)
    material_telha("se_telha_velha", C["telha_velha"], semente=391, n=max(256, px(512)), liquen=0.17, sujidade=0.55, escura=0.12, liquen_cor=(0.55, 0.50, 0.40))
