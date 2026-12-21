"""Constrói a maqueta 3D do Castelo de Guimarães (estado atual), com o Paço dos Duques de Bragança,
a Igreja de São Miguel do Castelo e a estátua de D. Afonso Henriques, em Blender, e exporta-a para
public/maquetas/guimaraes/guimaraes.glb (glTF binário com Draco).

Corre com o módulo bpy (Blender 5.2) instalado em Python 3.13:
    pip install bpy==5.2.3 numpy scipy shapely
    python pipeline/maquetas/guimaraes/construir.py            # GLB
    python pipeline/maquetas/guimaraes/construir.py --vistas   # GLB + capa + vistas de verificação

Dados: dados/fontes.json (recolher.py: plantas do OSM), dados/lidar.npz e dados/orto.jpg (lidar.py:
MDT, MDS, classes e cor da nuvem de pontos do LiDAR 2025 da DGT) e src/data/maquetas/guimaraes.json,
com a leitura das fontes e o estado de cada elemento. O castelo é traçado no próprio LiDAR (torres,
torre de menagem e panos), porque o OSM tem só o contorno exterior; as cotas e alturas medem-se no
LiDAR e o que ele não mede (espessuras, ameias, vãos, a estátua) vem do JSON e das fotografias.
Coordenadas da cena: x para este, y para norte, z para cima, em metros (1:1).
O glTF converte para y para cima (-z é o norte no visor).
"""
import json
import math
import sys
from pathlib import Path

import bpy  # noqa: I001 (o bpy tem de vir antes do bmesh)
import bmesh
import mathutils
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # pipeline/, para o kit comum
from kit.geometria import unit, area, densificar, dentro, distancia, desvio, mediana_movel, arco, arco_quebrado, _retangulo, _arred, normais  # noqa: E402
from kit.texturas import imagem  # noqa: E402
from kit.cena import Obra, limpar, arvore_modelo  # noqa: E402
from kit.fotos import fontes_fotos  # noqa: E402
from kit.silhares import textura_silhares  # noqa: E402
from kit.materiais import material as material_kit  # noqa: E402  (com mapa de normais)
from kit.arquitetura import barra, piramide, guarda  # noqa: E402
from kit import chao, chao_blender  # noqa: E402
from kit import solo  # noqa: E402  (14 dez. 2026: relva, erva, mato, terra, saibro e asfalto finos do kit)

# Chão por classes (kit/chao.py, dados/chao.json): cor média de cada classe tirada das fotografias e do Street View
# (25 nov. 2026). O granito de Guimarães é cinzento-claro e frio: cubos e lajes mais cinzentos que em Penela; o saibro
# dos carreiros do parque é claro e amarelado; a relva do parque é rasa, verde-amarelada no verão.
PALETA_CHAO = {
    "asfalto": {"cor": (0.43, 0.43, 0.44)},
    "calcada": {"cor": (0.57, 0.555, 0.52)},  # revisão 7: granito cinzento, abaixo da pedra do Paço (fotos 108 e 150)
    "lajeado": {"cor": (0.70, 0.69, 0.65), "metros": 6.0},
    "saibro": {"cor": (0.82, 0.77, 0.66)},
    "terra": {"cor": (0.64, 0.56, 0.43)},
    "relva": {"cor": (0.47, 0.53, 0.30)},
    "erva": {"cor": (0.60, 0.59, 0.41)},
    "mato": {"cor": (0.34, 0.38, 0.23)},
    "rocha": {"cor": (0.52, 0.51, 0.47)},  # volta 2: granito à vista mais escuro, como o afloramento da torre S em 005
}

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]
F = json.loads((AQUI / "dados" / "fontes.json").read_text())
CFG = json.loads((RAIZ / "src" / "data" / "maquetas" / "guimaraes.json").read_text())
EL = {e["id"]: e for e in CFG["elementos"]}
SAIDA = RAIZ / "public" / "maquetas" / "guimaraes"

LAT0, LON0 = CFG["origem"]["lat"], CFG["origem"]["lon"]
KX = 111320 * math.cos(math.radians(LAT0))
KY = 110574
# Centro da maqueta em metros a partir da origem (torre de menagem): entre o castelo, a Igreja de
# São Miguel, o Paço dos Duques e a estátua de D. Afonso Henriques, que ficam todos dentro do círculo
CENTRO = np.array([-40.0, -90.0])
RAIO = 165.0
ZREF = 200.0  # cota que fica em z = 0
rng = np.random.default_rng(1128)

MUR = CFG["muralha"]
PARAPEITO, MERLAO = MUR["parapeito"], MUR["merlao"]
# Os merlões de Guimarães são chanfrados (rematam em ponta, SIPA e fotografias): o topo medido no
# LiDAR fica a meio da ponta, porque a nuvem de pontos (c. 4 pontos/m²) raramente apanha o vértice.
ALT_MERLAO = MERLAO["altura"] + 0.5 * MERLAO.get("ponta", 0.0)
# Panos da cerca: o caminho de ronda é largo e fica à vista, pouco abaixo das ameias (foto do Tiago a4830001). Nos
# perfis transversais do MDS o lajeado do adarve está 1,3–1,9 m abaixo do topo medido (mediana 1,55 m), não os
# 2,8 m que davam o parapeito e os merlões das torres: o adarve ficava enterrado entre as ameias e não parecia
# caminhável (reparo do Tiago, 16 nov.). Nos panos o adarve passa a ser medido no LiDAR, com parapeito de 0,75 m e
# merlões de 1,0 m + ponta de 0,55 m; as torres mantêm as medidas de cima.
PARAPEITO_M = 0.75
MERLAO_M = {**MERLAO, "altura": 1.0, "ponta": 0.55}
ALT_MERLAO_M = MERLAO_M["altura"] + 0.5 * MERLAO_M["ponta"]
# O traçado do OSM está desviado c. 1 m para oeste em relação às plantas dos edifícios no LiDAR
# (melhor sobreposição das plantas do OSM com as células de classe edifício, medida no lidar.py)
DESVIO_OSM = np.array([1.0, 0.0])


# ---------------------------------------------------------------- geografia

def P(x, y):
    """Metros a partir da origem oficial -> coordenadas da cena."""
    return np.array([x, y], dtype=float) - CENTRO


def ll(c):
    return np.array([(c[0] - LON0) * KX, (c[1] - LAT0) * KY]) - CENTRO + DESVIO_OSM


def geom(f):
    g = f["geometria"]
    if g["type"] == "Polygon":
        return np.array([ll(c) for c in g["coordinates"][0][:-1]])
    if g["type"] == "LineString":
        return np.array([ll(c) for c in g["coordinates"]])
    if g["type"] == "Point":
        return ll(g["coordinates"])
    return None


def osm(prefixo, lista="infraestrutura"):
    return next(f for f in F[lista] if f["id"].startswith(prefixo))


def aneis(f):
    """Anéis de um polígono do OSM (exterior primeiro), em coordenadas da cena."""
    return [np.array([ll(c) for c in r[:-1]]) for r in f["geometria"]["coordinates"]]


# LiDAR da DGT reamostrado para a grelha da cena (lidar.py): linha 0 = sul, coluna 0 = oeste
LID = np.load(AQUI / "dados" / "lidar.npz")
LPASSO, LMEIO = float(LID["passo"]), float(LID["meio"])
MDT = LID["mdt"] / 100.0 + float(LID["base"]) - ZREF
MDS = LID["mds"] / 100.0 + float(LID["base"]) - ZREF
CLS = LID["classe"]
VEG = (CLS >= 3) & (CLS <= 5)
LXS = np.linspace(-LMEIO, LMEIO, MDT.shape[0])


def amostra(G, x, y):
    """Interpolação bilinear numa grelha do LiDAR, em z da cena."""
    c = (np.asarray(x, float) + LMEIO) / LPASSO
    r = (np.asarray(y, float) + LMEIO) / LPASSO
    c0 = np.clip(np.floor(c).astype(int), 0, G.shape[1] - 2)
    r0 = np.clip(np.floor(r).astype(int), 0, G.shape[0] - 2)
    fc, fr = np.clip(c - c0, 0, 1), np.clip(r - r0, 0, 1)
    return (G[r0, c0] * (1 - fc) * (1 - fr) + G[r0, c0 + 1] * fc * (1 - fr)
            + G[r0 + 1, c0] * (1 - fc) * fr + G[r0 + 1, c0 + 1] * fc * fr)


def cota(x, y):
    """Terreno: MDT LiDAR de 50 cm (solo sem edifícios nem vegetação)."""
    return amostra(MDT, x, y)


def celulas(poly=None, centro=None, raio=None, sem_veg=True):
    """Valores do MDS nas células dentro de um polígono ou de um círculo (sem copas de árvores)."""
    if poly is not None:
        x0, y0 = poly.min(0) - 1
        x1, y1 = poly.max(0) + 1
    else:
        x0, y0 = centro - raio - 1
        x1, y1 = centro + raio + 1
    c0, c1 = np.searchsorted(LXS, [x0, x1])
    r0, r1 = np.searchsorted(LXS, [y0, y1])
    X, Y = np.meshgrid(LXS[c0:c1], LXS[r0:r1])
    ok = dentro(X, Y, poly) if poly is not None else np.hypot(X - centro[0], Y - centro[1]) <= raio
    if sem_veg:
        ok &= ~VEG[r0:r1, c0:c1]
    return MDS[r0:r1, c0:c1][ok]


def medir(poly=None, centro=None, raio=None, q=95):
    v = celulas(poly, centro, raio)
    return float(np.percentile(v, q)) if len(v) >= 3 else float("nan")


# ---------------------------------------------------------------- terreno

# ---------------------------------------------------------------- terreno


def ruido(x, y, escala, semente):
    g = np.random.default_rng(semente).random((64, 64))
    u, v = x / escala, y / escala
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    fu, fv = u - i, v - j
    fu, fv = fu * fu * (3 - 2 * fu), fv * fv * (3 - 2 * fv)
    a, b = g[i % 64, j % 64], g[(i + 1) % 64, j % 64]
    c, d = g[i % 64, (j + 1) % 64], g[(i + 1) % 64, (j + 1) % 64]
    return (a * (1 - fu) + b * fu) * (1 - fv) + (c * (1 - fu) + d * fu) * fv


def fbm(x, y, escala, semente, oit=4):
    s, amp, tot = 0.0, 1.0, 0.0
    for o in range(oit):
        s = s + amp * ruido(x, y, escala / 2**o, semente + o)
        tot += amp
        amp *= 0.5
    return s / tot


# Volta 5 (7 dez. 2026, pedido do Tiago: «falta fazer o desenho e a textura dos caminhos e das estradas»): texturas
# próprias de Guimarães para o asfalto, o saibro dos carreiros e os cubos de granito, com mapa de normais. Criam-se antes
# do chão, com os nomes do kit ("chao_<classe>"), e o kit usa-as em vez das suas (nenhuma outra maqueta muda).
def _pf(n, celulas, semente, oit=4):
    return chao_blender.pfbm(n, celulas, semente, oit)


def textura_asfalto(n=1024, metros=4.0, semente=81):
    """Asfalto gasto: brita de 2 a 8 mm clara e escura no betume, manchas largas e suaves de desgaste, fissuras
    finas. Média 1 (a cor vem da paleta). Devolve (cor, altura)."""
    from scipy import ndimage as ndi
    rr = np.random.default_rng(semente)
    g1 = _pf(n, 3, semente, 5)
    g2 = _pf(n, int(metros * 6), semente + 1, 3)
    br = rr.random((n, n))
    brita = ndi.grey_dilation(br, size=(2, 2))
    claro = brita > 0.99  # revisão 6: menos brita clara e menos contraste (parecia granulado)
    escuro = brita < 0.02
    t = 0.92 + 0.10 * g1 + 0.08 * (g2 - 0.5)
    t = np.where(claro, t * 1.18, np.where(escuro, t * 0.75, t))
    # sem remendos retangulares: com a textura repetida a cada 4 m faziam um xadrez de quadrados escuros na rua
    # fissuras: cristas finas de um ruído largo
    f = _pf(n, 5, semente + 2, 4)
    # volta 6: mais finas, mais raras e menos escuras (a 0,35 pareciam minhocas pretas ao perto)
    fis = np.clip(1 - np.abs(f - 0.5) / 0.0025, 0, 1) * (_pf(n, 8, semente + 3, 2) > 0.64)
    t = t * (1 - 0.18 * fis)
    alt = 0.6 * claro + 0.3 * g2 - 0.8 * fis - 0.2 * escuro + 0.15 * br
    t = t / t.mean()
    return np.repeat(t[..., None], 3, 2) * np.array([1.0, 1.0, 1.02])[None, None], alt


def textura_saibro(n=1024, metros=4.0, semente=91):
    """Saibro compactado dos carreiros: areia granítica fina, seixos de 5 a 25 mm soltos (claros, com sombra do lado
    oposto ao sol), manchas mais escuras de terra húmida e marcas de passos. Média 1. Devolve (cor, altura)."""
    rr = np.random.default_rng(semente)
    px = n / metros
    g1 = _pf(n, 4, semente, 5)
    g2 = _pf(n, int(metros * 20), semente + 1, 2)
    t = np.ones((n, n, 3)) * (0.88 + 0.22 * g1 + 0.12 * (g2 - 0.5))[..., None]
    alt = 0.3 * g2
    yy, xx = np.mgrid[0:n, 0:n]
    for _ in range(int(metros * metros * 55)):
        cx, cy = rr.uniform(0, n, 2)
        r = rr.uniform(0.0025, 0.012) * px
        x0, x1, y0, y1 = int(cx - r - 2), int(cx + r + 3), int(cy - r - 2), int(cy + r + 3)
        ys_, xs_ = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(xs_ - cx, ys_ - cy) / r
        dsom = np.hypot(xs_ - cx + 0.5 * r, ys_ - cy + 0.5 * r) / r
        m = d < 1
        ms = (dsom < 1) & ~m
        tom = rr.uniform(0.85, 1.25)
        cor = np.array([1.0, 0.98, 0.94]) * tom if rr.random() > 0.3 else np.array([0.80, 0.76, 0.70]) * tom
        Y_, X_ = ys_ % n, xs_ % n
        t[Y_[ms], X_[ms]] *= 0.78
        t[Y_[m], X_[m]] = cor
        alt[Y_[m], X_[m]] += np.sqrt(np.clip(1 - d[m] ** 2, 0, 1))
    hum = np.clip((_pf(n, 2, semente + 2, 3) - 0.62) / 0.12, 0, 1)
    t = t * (1 - 0.18 * hum)[..., None] * np.array([1.0, 0.98, 0.95])[None, None]
    return t / t.reshape(-1, 3).mean(0), alt


def textura_cubos(n=1024, metros=3.0, lado=0.105, semente=101):
    """Cubos de granito de c. 10,5 cm em fiadas direitas e desencontradas (Rua Conde Dom Henrique, adro do Paço): cada
    cubo com o seu tom e o topo abaulado, juntas de areia escura de 1,5 cm. Média 1. Devolve (cor, altura)."""
    rr = np.random.default_rng(semente)
    px = n / metros
    k = int(round(metros / lado))
    yy, xx = np.mgrid[0:n, 0:n] / n * k
    fila = np.floor(yy).astype(int) % k
    desl = rr.uniform(0, 1, k)[fila]
    xs_ = xx + desl
    col = np.floor(xs_).astype(int) % k
    # cubos irregulares: cada um com largura própria (0,8 a 1,2 do lado)
    fx, fy = xs_ - np.floor(xs_), yy - np.floor(yy)
    jx = rr.uniform(-0.08, 0.08, (k, k))[fila, col]
    jy = rr.uniform(-0.06, 0.06, (k, k))[fila, col]
    dx = np.minimum(fx - jx * 0, 1 - fx) + jx
    dy = np.minimum(fy, 1 - fy) + jy
    d = np.minimum(dx, dy) * lado * px  # distância à junta em píxeis
    junta = d < 0.008 * px
    tom = rr.lognormal(0, 0.11, (k, k))[fila, col]
    quente = rr.normal(0, 0.012, (k, k, 3))[fila, col]  # volta 6: 0,03 dava confetes de cor ao longe
    g = _pf(n, 12, semente, 3)
    t = (tom * (0.92 + 0.16 * g))[..., None] * (1 + quente)
    t = np.where(junta[..., None], t * 0.55, t)
    cimo = np.clip(d / (0.03 * px), 0, 1)
    alt = np.sqrt(cimo) * (0.8 + 0.4 * tom) - 0.3 * junta
    return t / t.reshape(-1, 3).mean(0), alt


def textura_leque(n=1024, metros=3.2, lado=0.11, semente=121):
    """Volta 7 (Tiago: «as estradas de empedrado ainda não estão bem»): cubos de granito de c. 11 cm assentes em leque,
    escamas de arcos com 1,6 m de corda (fotos 108 e 150: Largo Martins Sarmento e ruas da colina), cada cubo com o seu
    tom e o topo abaulado, os cubos cortados em cunha onde dois arcos se encontram, juntas de areia escura de 1,2 cm.
    A textura repete a cada 3,2 m (2 arcos × 4 fiadas de arcos). Média 1. Devolve (cor, altura)."""
    rr = np.random.default_rng(semente)
    W, H = metros / 2, metros / 4
    R = 1.25 * np.hypot(W / 2, H)
    jw = 0.006
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5) / n * metros
    dono = np.full((n, n), -1, int)
    fila_d = np.full((n, n), -99, int)
    r_d, a_d = np.zeros((n, n)), np.zeros((n, n))
    ids, centros = {}, []
    for j in range(-3, 9):  # os arcos de baixo para cima: cada fiada tapa a de trás
        for i in range(-2, 4):
            cx, cy = i * W + (j % 2) * W / 2, j * H
            centros.append((j, cx, cy))
            dx, dy = xx - cx, yy - cy
            d = np.hypot(dx, dy)
            m = d < R
            k_ = ids.setdefault((i % 2, j % 4), len(ids))
            dono = np.where(m, k_, dono)
            fila_d = np.where(m, j, fila_d)
            r_d = np.where(m, d, r_d)
            a_d = np.where(m, np.arctan2(dx, -dy), a_d)
    borda = (R - r_d) < jw
    for j, cx, cy in centros:
        d = np.hypot(xx - cx, yy - cy)
        borda |= (d >= R) & (d - R < jw) & (fila_d < j)
    k = np.floor(r_d / lado).astype(int)
    nk = int(R / lado) + 2
    kk = np.clip(k, 0, nk - 1)
    fr = r_d / lado - k
    desl = rr.uniform(0, 1, (len(ids), nk))
    larg = rr.uniform(0.85, 1.2, (len(ids), nk))
    al = a_d * np.maximum(r_d, lado * 0.5) / (lado * larg[dono, kk]) + desl[dono, kk]
    c = np.floor(al).astype(int)
    fa = al - c
    dist = np.minimum(np.minimum(fr, 1 - fr), np.minimum(fa, 1 - fa)) * lado
    dist = np.where(borda, 0.0, dist)
    h = (dono * 7919 + kk * 104729 + c * 1299709) % 4096
    tom = rr.lognormal(0, 0.13, 4096)[h]  # revisão 7: mais variação de cubo para cubo
    q = rr.normal(0, 0.010, (4096, 3))[h]
    g = _pf(n, 8, semente, 4)
    t = (tom * (0.92 + 0.16 * g))[..., None] * (1 + q)
    t = t * (1 - 0.08 * np.exp(-dist / 0.012))[..., None]  # sujidade nas arestas
    junta = dist < 0.006
    # revisão 7: juntas de areia (foto 108), mais claras e quentes do que fendas pretas, para os arcos lerem discretos
    areia = np.array([0.80, 0.77, 0.70]) * float(np.mean(tom))
    t = np.where(junta[..., None], areia, t)
    alt = np.sqrt(np.clip(dist / 0.025, 0, 1)) * (0.85 + 0.3 * tom) - 0.3 * junta
    return t / t.reshape(-1, 3).mean(0), alt


def textura_lajes(n=1024, metros=4.8, comp=0.60, larg=0.40, semente=111):
    """Volta 6: lajes de granito dos passeios (0,60 × 0,40 m, fiadas ao longo da rua, juntas desencontradas a meio):
    cada laje com o seu tom, grão do granito (mica preta e feldspato claro), bordos gastos e sujos junto às juntas de
    6 mm, algumas manchas. Média 1. Devolve (cor, altura)."""
    rr = np.random.default_rng(semente)
    px = n / metros
    kc, kl = int(round(metros / comp)), int(round(metros / larg))
    yy, xx = np.mgrid[0:n, 0:n] / n
    fila = np.floor(yy * kl).astype(int) % kl
    xs_ = xx * kc + 0.5 * (fila % 2)
    col = np.floor(xs_).astype(int) % kc
    fx, fy = xs_ - np.floor(xs_), yy * kl - np.floor(yy * kl)
    d = np.minimum(np.minimum(fx, 1 - fx) * comp, np.minimum(fy, 1 - fy) * larg) * px  # px até à junta
    junta = d < 0.003 * px
    tom = rr.lognormal(0, 0.05, (kl, kc))[fila, col]
    quente = rr.normal(0, 0.008, (kl, kc, 3))[fila, col]
    g = _pf(n, 10, semente, 4)
    grao = rr.random((n, n))
    mica, feld = grao < 0.06, grao > 0.95
    t = (tom * (0.93 + 0.14 * g))[..., None] * (1 + quente)
    t = np.where(mica[..., None], t * 0.72, np.where(feld[..., None], t * 1.12, t))
    sujo = np.exp(-d / (0.02 * px))
    t = t * (1 - 0.18 * sujo)[..., None]
    t = np.where(junta[..., None], t * 0.45, t)
    mancha = _pf(n, 4, semente + 1, 3)
    t = t * (1 - 0.10 * np.clip((mancha - 0.62) * 6, 0, 1))[..., None]
    alt = np.clip(d / (0.01 * px), 0, 1) ** 0.5 * (0.9 + 0.2 * tom) + 0.15 * g - 0.4 * junta
    return t / t.reshape(-1, 3).mean(0), alt


def materiais_chao_guimaraes():
    from kit.materiais import MATS as MATS_KIT
    # 14 dez. 2026 (o Tiago: "problema nas texturas do chão, estradas, passeios, arruamentos e jardins"): o asfalto e o
    # saibro próprios saíam lisos e manchados; passam aos do kit (kit.solo), como a relva, a erva, o mato e a terra, que
    # tinham pintas amarelas repetidas. A calçada em leque e as lajes ficam as desta maqueta (voltas 6 e 7).
    _pal = solo.materiais(PALETA_CHAO, classes={"asfalto", "saibro", "relva", "erva", "mato", "terra"})
    for _n in ("asfalto", "saibro", "relva", "erva", "mato", "terra"):
        PALETA_CHAO[_n]["metros"] = _pal[_n]["metros"]
    for nome, fn, metros, forca in (("calcada", textura_leque, 3.2, 4.0), ("lajeado", textura_lajes, 4.8, 4.0)):
        t, a = fn(n=1024, metros=metros)
        t = np.clip(t * np.array(PALETA_CHAO[nome]["cor"]), 0, 1)
        mt = material_kit(f"chao_{nome}", (1, 1, 1), 0.95, imagem(f"chao_{nome}", t), vcor=True,
                          normal=imagem(f"chao_{nome}_n", normais(a, forca)), forca=0.8)
        mt["metros"] = metros
        MATS_KIT[f"chao_{nome}"] = mt
        PALETA_CHAO[nome]["metros"] = metros


def faixas_rodagem(meta):
    """Faixas de rodagem refeitas a partir dos eixos medidos em chao.py (meta "eixos_ruas"): [(eixo, largura, faixa)] e
    a união alisada, como FAIXA_RODAGEM em chao.py."""
    import shapely
    fx = []
    for e in meta.get("eixos_ruas", []):
        L = shapely.LineString(e["eixo"])
        fx.append((L, e["largura"], L.buffer(e["largura"] / 2, cap_style="flat", join_style="round", quad_segs=6)))
    uniao = shapely.union_all([f[2] for f in fx]).buffer(1.0, quad_segs=6).buffer(-1.0, quad_segs=6) if fx else shapely.Polygon()
    return fx, uniao


def estrada_marcas_lancis(classes, xs, Z):
    """Volta 5: lancis de granito entre a faixa de rodagem e os passeios (0,18 m de largura, 0,10 m acima do chão),
    linha descontínua no eixo das ruas com 6 m ou mais e passadeiras onde os passeios do OSM atravessam uma rua (barras
    de 0,5 m com intervalos de 0,5 m), como na ortofoto.
    Volta 6 (revisão 5): os lancis só seguem o bordo da faixa de rodagem (não o lado das casas), em tiras contínuas com
    as juntas em esquadria, sem degraus nem cantos salientes; o traço do eixo tem 0,15 m de largura e cadência certa
    (3 m de traço, 5 m de intervalo), e para a 4 m dos cruzamentos."""
    import shapely
    meta = json.loads((AQUI / "dados" / "chao.json").read_text())["meta"]
    zc = lambda x, y: float(chao._bilinear(xs, Z, np.array([x]), np.array([y]))[0])  # noqa: E731
    # nada de lancis nem marcas dentro das casas (as classes do chão continuam por baixo delas, onde não se veem)
    pl_ = [shapely.Polygon(geom(f)) for f in F["edificios"] if f["geometria"]["type"] == "Polygon"]
    pl_ += [shapely.Polygon(c_["planta"]) for c_ in json.loads((AQUI / "dados" / "casas.json").read_text())]
    casas_ = shapely.unary_union([q.buffer(0) for q in pl_]).buffer(0.3)
    asf = classes.get("asfalto", shapely.Polygon()).intersection(chao.disco(RAIO - 1.0)).difference(casas_)
    fxs, faixa = faixas_rodagem(meta)
    ml, mm = Malha(), Malha()

    def fita(m, a, b, larg, alt, mat):
        d = unit(b - a)
        nrm = np.array([-d[1], d[0]]) * larg / 2
        q = [a - nrm, b - nrm, b + nrm, a + nrm]
        z = [zc(*p_) for p_ in q]
        m.face([(*q[0], z[0] + alt), (*q[1], z[1] + alt), (*q[2], z[2] + alt), (*q[3], z[3] + alt)], mat, fixa=True)

    def tira(m, co, larg, alt, mat):
        """Tira contínua ao longo de uma polilinha: normais em esquadria nos vértices (limitadas a 2×), topo e lados."""
        co = np.asarray(co, float)
        t = np.array([unit(co[min(i + 1, len(co) - 1)] - co[max(i - 1, 0)]) for i in range(len(co))])
        nrm = np.stack([-t[:, 1], t[:, 0]], 1)
        if len(co) > 2:
            seg = np.array([unit(b_ - a_) for a_, b_ in zip(co[:-1], co[1:])])
            ns = np.stack([-seg[:, 1], seg[:, 0]], 1)
            for i in range(1, len(co) - 1):
                c_ = float(np.dot(nrm[i], ns[i]))
                nrm[i] = nrm[i] / max(c_, 0.5)
        e = co - nrm * larg / 2
        d = co + nrm * larg / 2
        ze = np.array([zc(*p_) for p_ in e])
        zd = np.array([zc(*p_) for p_ in d])
        for i in range(len(co) - 1):
            m.face([(*e[i], ze[i] + alt), (*e[i + 1], ze[i + 1] + alt), (*d[i + 1], zd[i + 1] + alt), (*d[i], zd[i] + alt)], mat)
            m.face([(*e[i], ze[i] - 0.05), (*e[i + 1], ze[i + 1] - 0.05), (*e[i + 1], ze[i + 1] + alt), (*e[i], ze[i] + alt)], mat)
            m.face([(*d[i + 1], zd[i + 1] - 0.05), (*d[i], zd[i] - 0.05), (*d[i], zd[i] + alt), (*d[i + 1], zd[i + 1] + alt)], mat)
        for j, k in ((0, 0), (len(co) - 1, len(co) - 1)):  # topos
            m.face([(*e[j], ze[j] - 0.05), (*d[k], zd[k] - 0.05), (*d[k], zd[k] + alt), (*e[j], ze[j] + alt)], mat)

    # lancis: fronteira asfalto | lajeado que corre sobre o bordo da faixa de rodagem
    bordo = faixa.boundary.buffer(0.35)
    lin = []
    for li in chao.lancis(classes, "asfalto", "lajeado"):
        g = li.intersection(bordo).difference(casas_).intersection(chao.disco(RAIO - 1.0))
        lin += [p_ for p_ in shapely.get_parts(g) if p_.geom_type == "LineString"]
    # volta 7: o empedrado da Conde Dom Henrique e do Largo Martins Sarmento remata com lancil de granito contra a
    # relva e a erva dos taludes (até 9 m do eixo; o adro do Paço fica sem lancil)
    perto_emp = shapely.union_all([shapely.LineString(e).buffer(9.0) for e in meta.get("eixos_calcada", [])] or [shapely.Polygon()])
    for verde in ("relva", "erva"):
        for li in chao.lancis(classes, "calcada", verde):
            g = li.intersection(perto_emp).difference(casas_).intersection(chao.disco(RAIO - 1.0))
            lin += [p_ for p_ in shapely.get_parts(g) if p_.geom_type == "LineString"]
    lin = shapely.get_parts(shapely.line_merge(shapely.union_all(lin))) if lin else []
    n_lancil = 0.0
    for li in lin:
        if li.length < 1.5:
            continue
        li = li.simplify(0.08)
        co = shapely.get_coordinates(shapely.segmentize(li, 0.8))
        tira(ml, co, 0.18, 0.10, 0)
        n_lancil += li.length
    # traço do eixo: só onde o eixo corre dentro do asfalto da sua faixa e a mais de 4 m das outras faixas
    n_tracos = 0
    for i, (L, w, fx) in enumerate(fxs):
        if w < 6.0:
            continue
        outras = shapely.union_all([f_[2] for j, f_ in enumerate(fxs) if j != i]).buffer(4.0) if len(fxs) > 1 else shapely.Polygon()
        ok = asf.intersection(fx.buffer(-0.5)).difference(outras).difference(casas_)
        s_ = 2.0
        while s_ + 3.0 < L.length:
            a = np.array(L.interpolate(s_).coords[0])
            b = np.array(L.interpolate(s_ + 3.0).coords[0])
            if ok.contains(shapely.LineString([a, b])):
                fita(mm, a, b, 0.15, 0.025, 0)
                n_tracos += 1
            s_ += 8.0
    n_pass = 0
    passeios = [shapely.LineString(geom(f)) for f in F["caminhos"]
                if f["classe"] in ("footway", "pedestrian") and f["geometria"]["type"] == "LineString"]
    for L, w, fx in fxs:
        feitos = []
        for P in passeios:
            x_ = L.intersection(P)
            for pt in shapely.get_parts(x_):
                if pt.geom_type != "Point" or not asf.contains(pt) or any(pt.distance(f_) < 8 for f_ in feitos):
                    continue
                feitos.append(pt)
                s0 = L.project(pt)
                a = np.array(L.interpolate(max(s0 - 1.5, 0)).coords[0])
                b = np.array(L.interpolate(min(s0 + 1.5, L.length)).coords[0])
                d = unit(b - a)
                c = np.array(pt.coords[0])
                nrm = np.array([-d[1], d[0]])
                meia = w / 2 - 0.3
                for k in range(-2, 3):  # 5 barras de 0,5 m ao longo da rua, cada uma de lado a lado da faixa
                    m0 = c + d * k * 1.0
                    fita(mm, m0 - nrm * meia, m0 + nrm * meia, 0.5, 0.025, 0)
                n_pass += 1
    if ml.f:
        ml.objeto("Lancis", "caminhos", ["lancil"], GRUPOS["Terreno"], uv=1.0)
    if mm.f:
        mm.objeto("Estrada_Marcas", "caminhos", ["tinta_estrada"], GRUPOS["Terreno"], uv=1.0)
    MEDIDAS["ruas"] = {"lancis_m": round(n_lancil), "tracos_eixo": n_tracos, "passadeiras": n_pass,
                       "eixos": [(e["nome"], e["largura"]) for e in meta.get("eixos_ruas", [])]}


def chao_ao_longo_das_ruas(obs):
    """Volta 6 (pedido do Tiago: texturas das ruas). Lajeado dos passeios com as lajes alinhadas com a rua mais perto
    (UV rodado por face, até 6 m do eixo; mais longe fica o UV do mundo). Asfalto com tom por vértice que não se repete:
    rodados mais escuros e polidos em cada via (0,8 m para cada lado do meio da via), poeira mais clara junto aos
    lancis e manchas largas de 15 a 30 m, ±6 %."""
    import shapely
    meta = json.loads((AQUI / "dados" / "chao.json").read_text())["meta"]
    fxs, _u = faixas_rodagem(meta)
    if not fxs:
        return
    eixos = [f_[0] for f_ in fxs]
    arv = shapely.STRtree(eixos)

    def mais_perto(px_, py_):
        pts = shapely.points(px_, py_)
        i_ = arv.query_nearest(pts, return_distance=False, all_matches=False)[1]
        return i_

    def uv_ao_longo(ob, linhas, m, alcance):
        """UV rodado por face: u ao longo da linha mais perto (até `alcance` m), v de través; mais longe, o do mundo."""
        if not linhas:
            return
        arv_ = shapely.STRtree(linhas)
        me = ob.data
        V = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        lv = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", lv)
        nf = len(me.polygons)
        if len(lv) != nf * 3:
            return
        cen = V[lv].reshape(nf, 3, 3).mean(1)[:, :2]
        idx = arv_.query_nearest(shapely.points(cen[:, 0], cen[:, 1]), return_distance=False, all_matches=False)[1]
        uv = (V[lv, :2] / m).astype(np.float64)
        for k in range(nf):
            L = linhas[idx[k]]
            pt = shapely.Point(*cen[k])
            if L.distance(pt) > alcance:
                continue
            s0 = L.project(pt)
            a = np.array(L.interpolate(max(s0 - 1.0, 0)).coords[0])
            b = np.array(L.interpolate(min(s0 + 1.0, L.length)).coords[0])
            t = unit(b - a)
            n = np.array([-t[1], t[0]])
            for j in range(3):
                p_ = V[lv[k * 3 + j], :2]
                uv[k * 3 + j] = (np.dot(p_, t) / m, np.dot(p_, n) / m)
        me.uv_layers[0].data.foreach_set("uv", uv.astype(np.float32).ravel())

    if "lajeado" in obs:
        uv_ao_longo(obs["lajeado"], eixos, PALETA_CHAO["lajeado"]["metros"], 6.0)
    # volta 7: os arcos do leque viram-se ao longo das ruas de empedrado (Conde Dom Henrique, Largo Martins Sarmento)
    if "calcada" in obs:
        uv_ao_longo(obs["calcada"], [shapely.LineString(e) for e in meta.get("eixos_calcada", [])],
                    PALETA_CHAO["calcada"]["metros"], 10.0)

    if "asfalto" in obs:
        me = obs["asfalto"].data
        V = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        idx = mais_perto(V[:, 0], V[:, 1])
        tom = 0.94 + 0.12 * fbm(V[:, 0], V[:, 1], 22.0, 61)
        for i, (L, w, fx) in enumerate(fxs):
            sel = np.where(idx == i)[0]
            if not len(sel):
                continue
            d = shapely.distance(L, shapely.points(V[sel, 0], V[sel, 1]))
            meio_via = w / 4 if w >= 6.0 else w / 2
            dv = np.abs(d - meio_via) if w >= 6.0 else d
            rod = np.exp(-((dv - 0.8) / 0.45) ** 2)  # rodados
            poeira = np.clip((d - (w / 2 - 0.7)) / 0.7, 0, 1) * (d < w / 2 + 0.3)
            tom[sel] *= (1 - 0.08 * rod) * (1 + 0.07 * poeira)
        ca = me.color_attributes.get("Col")
        if ca is not None:
            ca.data.foreach_set("color", np.column_stack([np.repeat(tom[:, None] ** 2.2, 3, 1), np.ones(len(V))])
                                .astype(np.float32).ravel())
    MEDIDAS["ruas_texturas"] = {"lajeado_uv_ao_longo": "lajeado" in obs, "asfalto_rodados": "asfalto" in obs}


def construir_terreno():
    passo = 1.0
    n = int(2 * RAIO / passo) + 1
    xs = np.linspace(-RAIO, RAIO, n)
    X, Y = np.meshgrid(xs, xs)
    Z = cota(X, Y)

    # O chão já não se pinta com a cor da ortofoto (método "metro a metro", 25 nov. 2026): cada classe (asfalto,
    # calçada, lajeado, saibro, relva, erva, mato) é um objeto com material nítido, a partir dos polígonos de
    # dados/chao.json (chao.py: cor do LiDAR + classes + correções vistas no Street View).
    classes = chao.ler(AQUI / "dados" / "chao.json")
    # Acabamento da volta 1 (ponto de controlo, item 3): os penedos assentam em rocha, sem relva a subir por cima deles.
    # Volta 2 (revisão 1, G11): a rocha fica só debaixo do penedo (85 % do raio); com 0,7 m de folga fazia discos claros
    import shapely
    from shapely import affinity
    roc = shapely.unary_union([affinity.rotate(affinity.scale(shapely.Point(*c_).buffer(1.0, 24), rx_ * 0.85, ry_ * 0.85),
                                               rot_, use_radians=True) for c_, rx_, ry_, _rz, rot_, *_b in lista_penedos()])
    # volta 2 (nota do coordenador): os penedos ao pé da torre S assentam num afloramento de granito à vista (005: rocha
    # escura debaixo da torre e da escada), que os junta num grupo em vez de seixos soltos no relvado
    M_, t_, n_ = arco_torre_sul()
    grupo_s = [(57.0, 56.8), (62.8, 52.6), tuple(M_ + t_ * 2.9 + n_ * 1.2), (63.3, 59.0), (71.1, 54.7), tuple(M_ - t_ * 1.2 + n_ * 1.0)]
    roc = roc.union(shapely.MultiPoint(grupo_s).convex_hull.buffer(1.2))
    for n_c in list(classes):
        if n_c != "rocha":
            classes[n_c] = classes[n_c].difference(roc)
    classes["rocha"] = classes["rocha"].union(roc) if "rocha" in classes else roc
    # 14 dez. 2026: bordos das classes sem os dentes da grelha de 0,5 m (kit.solo.alisar, ≤ 0,5 m)
    classes = solo.alisar(classes, shapely.union_all(list(classes.values())))
    # ruas, calçadas e lajes não ondulam com o ruído do MDT (carros, muretes): alisa-se o Z debaixo delas
    Z = chao.aplanar(xs, Z, [classes.get(n) for n in ("asfalto", "calcada", "lajeado", "saibro")], sigma=1.2)
    pecas = chao.malhas(classes, xs, Z, raio=RAIO)
    obs = chao_blender.objetos(pecas, pai=GRUPOS["Terreno"], paleta=PALETA_CHAO)
    # 0.15 (15 dez. 2026, Tiago: "faz isso nas restantes", depois de Penela 0.13): o chão natural (relva, erva, mato,
    # terra) à maneira do castillos.site, a ortofoto de 2025 a 25 cm (ortofoto.py) limpa por base, com as copas como na
    # ortofoto; a relva leva a cor da paleta (as fotografias mostram o monte verde), com o desenho da ortofoto. Ruas,
    # calçadas, lajes, saibro dos carreiros e rocha continuam peças nítidas, com as marcas e passadeiras de antes
    MEDIDAS["solo_orto"] = solo.solo_orto(obs, AQUI, RAIO, nomes=("relva", "erva", "mato", "terra"), copas_ficam=True,
                                          tingir={"relva": PALETA_CHAO["relva"]["cor"]})
    for n in ("asfalto", "calcada", "lajeado", "saibro", "escadas"):
        if n in obs:
            obs[n]["elemento"] = "caminhos"
    estrada_marcas_lancis(classes, xs, Z)
    chao_ao_longo_das_ruas(obs)
    MEDIDAS["chao"] = {n: {"area_m2": round(float(classes[n].intersection(chao.disco(RAIO)).area), 1),
                           "triangulos": int(len(f))} for n, (_v, f) in pecas.items()}
    anel_d = chao.borda_disco(xs, Z, RAIO)
    bxy, bz = anel_d[:, :2], anel_d[:, 2]

    # base de maqueta de museu: saia e fundo
    ang = np.arctan2(bxy[:, 1], bxy[:, 0])
    ordem = np.argsort(ang)
    anel = np.stack([bxy[ordem, 0], bxy[ordem, 1], bz[ordem]], 1)
    fundo = float(bz.min()) - 14.0
    k = len(anel)
    verts = anel.tolist() + [[p[0], p[1], fundo] for p in anel]
    fs = [[i, (i + 1) % k, k + (i + 1) % k, k + i] for i in range(k)]
    fs.append(list(range(2 * k - 1, k - 1, -1)))
    mb = bpy.data.meshes.new("base")
    mb.from_pydata(verts, [], fs)
    mb.update()
    novo_objeto("Base", mb, None, mat="base")
    return Z


# ---------------------------------------------------------------- utilitários de malha


MATS = {}


def novo_objeto(nome, me, elemento, mat="terreno", pai=None):
    ob = bpy.data.objects.new(nome, me)
    bpy.context.scene.collection.objects.link(ob)
    if mat:
        me.materials.append(MATS[mat])
    if elemento:
        ob["elemento"] = elemento
    ob.parent = pai or GRUPOS.get(nome) or RAIZ_OB
    return ob


def uv_mundo(ob, escala):
    me = ob.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    uv = me.uv_layers.active.data
    # Volta 4: nas águas de telhado (materiais «telha*») u corre ao longo do beirado e v sobe a pendente, para os
    # canudos descerem a água como nas fotografias (050, 010); o resto fica na projeção pelo eixo dominante
    nomes = [s_.material.name if s_.material else "" for s_ in ob.material_slots]
    for poly in me.polygons:
        n = poly.normal
        telha = bool(nomes) and nomes[poly.material_index].startswith("telha") and 0.15 < abs(n.z) < 0.995
        if telha:
            tg = mathutils.Vector((-n.y, n.x, 0.0)).normalized()
            bt = n.cross(tg)
            if bt.z < 0:
                bt = -bt
        for li in poly.loop_indices:
            co = ob.matrix_world @ me.vertices[me.loops[li].vertex_index].co
            if telha:
                uv[li].uv = (co.dot(tg) / escala, co.dot(bt) / escala)
            elif abs(n.z) > 0.7:
                uv[li].uv = (co.x / escala, co.y / escala)
            elif abs(n.x) > abs(n.y):
                uv[li].uv = (co.y / escala, co.z / escala)
            else:
                uv[li].uv = (co.x / escala, co.z / escala)


class Malha:
    """Acumula vértices e faces (com material por face) para um objeto."""

    def __init__(self):
        self.v, self.f, self.m = [], [], []
        self.fixas = set()  # faces já orientadas à mão (paredes com vãos): o recálculo das normais não lhes toca
        # G21 (volta 2): índices de material das capas e pontas dos merlões e dos cunhais (None: o da parede)
        self.mat_capa = self.mat_ponta = self.mat_cunhal = None

    def face(self, pts, mat=0, fixa=False):
        b = len(self.v)
        self.v.extend([tuple(map(float, p)) for p in pts])
        if fixa:
            self.fixas.add(len(self.f))
        self.f.append(list(range(b, b + len(pts))))
        self.m.append(mat)

    def prisma(self, base, z0, z1, mat=0, topo=True, fundo=False):
        """Prisma vertical sobre um polígono (anti-horário)."""
        n = len(base)
        for i in range(n):
            a, b = base[i], base[(i + 1) % n]
            za0 = z0[i] if np.ndim(z0) else z0
            zb0 = z0[(i + 1) % n] if np.ndim(z0) else z0
            za1 = z1[i] if np.ndim(z1) else z1
            zb1 = z1[(i + 1) % n] if np.ndim(z1) else z1
            self.face([(a[0], a[1], za0), (b[0], b[1], zb0), (b[0], b[1], zb1), (a[0], a[1], za1)], mat)
        if topo:
            self.face([(p[0], p[1], z1[i] if np.ndim(z1) else z1) for i, p in enumerate(base)], mat)
        if fundo:
            self.face([(p[0], p[1], z0[i] if np.ndim(z0) else z0) for i, p in reversed(list(enumerate(base)))], mat)

    def caixa(self, c, u, largura, prof, z0, z1, mat=0):
        """Caixa centrada em c, com eixo u (unitário) no plano, largura ao longo de u."""
        u = np.asarray(u, float)
        w = np.array([-u[1], u[0]])
        hl, hp = largura / 2, prof / 2
        q = [c - u * hl - w * hp, c + u * hl - w * hp, c + u * hl + w * hp, c - u * hl + w * hp]
        self.prisma(q, z0, z1, mat, topo=True, fundo=False)

    def objeto(self, nome, elemento, mats, pai=None, uv=3.0, liso=False):
        me = bpy.data.meshes.new(nome)
        me.from_pydata(self.v, [], self.f)
        me.update()
        for m in mats:
            me.materials.append(MATS[m])
        me.polygons.foreach_set("material_index", self.m)
        fx = me.attributes.new("fixa", "INT", "FACE")
        fx.data.foreach_set("value", [1 if i in self.fixas else 0 for i in range(len(self.f))])
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.002)
        # Volta 2 (revisão 1, G12): as faces das paredes com vãos ficam em tiras soltas (juntas em T) e o recálculo
        # virava algumas para dentro (faixa e manchas na menagem na V07); essas já vêm orientadas e não se recalculam
        lay = bm.faces.layers.int.get("fixa")
        bmesh.ops.recalc_face_normals(bm, faces=[f for f in bm.faces if not (lay and f[lay])])
        bm.to_mesh(me)
        bm.free()
        if "fixa" in me.attributes:
            me.attributes.remove(me.attributes["fixa"])
        if liso:
            me.shade_smooth()
        ob = bpy.data.objects.new(nome, me)
        bpy.context.scene.collection.objects.link(ob)
        if elemento:
            ob["elemento"] = elemento
        ob.parent = pai or RAIZ_OB
        if uv:
            uv_mundo(ob, uv)
        return ob


def perfil(linha, esp, fechada=False, raio=1.6, ajusta=True):
    """Mede uma muralha no LiDAR, vértice a vértice: topo das ameias no MDS (percentil 95 das células
    sem vegetação num raio de 1,6 m da linha, filtrado ao longo do pano), pé exterior e chão interior
    no MDT. Devolve a linha densificada, topo, pé exterior e chão interior (z da cena)."""
    linha, desl = ajustar(linha, fechada) if ajusta else (densificar(linha, 2.0, fechada), np.zeros(1))
    if np.abs(desl).max() > 0.5:
        print(f"  linha ajustada ao MDS: deslocamento máx. {np.abs(desl).max():.1f} m, mediano {np.median(np.abs(desl)):.1f} m")
    topo = np.array([medir(centro=p, raio=raio) for p in linha])
    if not fechada:  # junto às torres o círculo apanha o topo delas: o pano fica com o valor ao lado
        torres_ = list(globals().get("torres", {}).values()) + [globals().get("MENAGEM")]
        for i, p in enumerate(linha):
            for b in torres_:
                if b is not None and (dentro(p[0], p[1], b) or distancia(np.array([p[0]]), np.array([p[1]]), b, True)[0][0] < raio + 0.3):
                    topo[i] = np.nan
    ok = ~np.isnan(topo)
    idx = np.arange(len(linha))
    topo = np.interp(idx, idx[ok], topo[ok], period=len(linha) if fechada else None)
    topo = mediana_movel(topo, 5, fechada)
    fora = np.min([cota(*desvio(linha, -(esp / 2 + d), fechada).T) for d in (0.5, 1.0, 1.5)], axis=0)
    dentro_ = cota(*desvio(linha, esp / 2 + 1.0, fechada).T)
    return linha, topo, fora, dentro_


def ajustar(linha, fechada=False, maximo=4.5):
    """Encosta a linha do OSM à crista da muralha no MDS. Em cada vértice procura, na normal e até
    `maximo` metros, o ponto mais alto (sem vegetação); só desloca quando a crista está claramente
    acima (> 1 m) do que está sob a linha. Os deslocamentos são filtrados ao longo do pano."""
    linha = densificar(linha, 2.0, fechada)
    nrm = desvio(linha, 1.0, fechada) - linha
    ds = np.arange(-maximo, maximo + 0.01, 0.25)
    xy = linha[:, None, :] + nrm[:, None, :] * ds[None, :, None]
    z = amostra(MDS, xy[..., 0], xy[..., 1])
    ci = np.clip(np.round((xy[..., 0] + LMEIO) / LPASSO).astype(int), 0, VEG.shape[1] - 1)
    ri = np.clip(np.round((xy[..., 1] + LMEIO) / LPASSO).astype(int), 0, VEG.shape[0] - 1)
    z = np.where(VEG[ri, ci], -1e3, z) - 0.15 * np.abs(ds)[None, :]
    k = np.argmax(z, axis=1)
    z0 = z[:, len(ds) // 2]
    d = np.where(z[np.arange(len(linha)), k] - z0 > 1.0, ds[k], 0.0)
    if not fechada:
        d[0] = d[-1] = 0.0  # as pontas ligam a torres e a outros panos: ficam onde estão
    d = mediana_movel(d, 5, fechada)
    d = np.convolve(np.pad(d, 2, mode="wrap" if fechada else "edge"), np.ones(5) / 5, mode="valid")
    return linha + nrm * d[:, None], d


def adarve_lidar(linha, topo):
    """Cota do lajeado do adarve, medida no MDS numa faixa de 0,75 a 2,25 m para dentro da crista (a linha está
    encostada às ameias): mediana das células sem vegetação, filtrada ao longo do pano, entre 1,3 m e
    PARAPEITO_M + ALT_MERLAO_M abaixo do topo medido."""
    zs = []
    for d in np.arange(0.75, 2.26, 0.25):
        q = desvio(linha, d, False)
        ci = np.clip(np.round((q[:, 0] + LMEIO) / LPASSO).astype(int), 0, VEG.shape[1] - 1)
        ri = np.clip(np.round((q[:, 1] + LMEIO) / LPASSO).astype(int), 0, VEG.shape[0] - 1)
        zs.append(np.where(VEG[ri, ci], np.nan, amostra(MDS, q[:, 0], q[:, 1])))
    w = np.nanmedian(np.array(zs), axis=0)
    ok = ~np.isnan(w)
    w = np.interp(np.arange(len(w)), np.flatnonzero(ok), w[ok]) if ok.any() else topo - PARAPEITO_M - ALT_MERLAO_M
    w = mediana_movel(w, 7, False)
    return np.clip(w, topo - PARAPEITO_M - ALT_MERLAO_M, topo - 1.3)


def face_com_vaos(m, P0, P1, lo0, lo1, hi0, hi1, sa, sb, vaos, mat):
    """Face exterior de um troço de pano (P0 -> P1, exterior à direita) com vãos recuados: cada vão (s0, s1, z0, z1,
    recuo, mat_lado, mat_fundo), com s ao longo do paramento, abre um buraco com ombreiras, peitoril, verga e fundo.
    Vários vãos podem partilhar a mesma faixa de s a alturas diferentes. As faces saem já orientadas (fixas)."""
    t = unit(P1 - P0)
    nin = np.array([-t[1], t[0]])  # para dentro do pano
    cortes = sorted({sa, sb} | {x for v in vaos for x in (v[0], v[1]) if sa < x < sb})
    F = lambda pts, k: m.face(pts, k, fixa=True)
    for u0, u1 in zip(cortes[:-1], cortes[1:]):
        f0, f1 = (u0 - sa) / (sb - sa), (u1 - sa) / (sb - sa)
        Q0, Q1 = P0 + (P1 - P0) * f0, P0 + (P1 - P0) * f1
        b0, b1 = lo0 + (lo1 - lo0) * f0, lo0 + (lo1 - lo0) * f1
        c0, c1 = hi0 + (hi1 - hi0) * f0, hi0 + (hi1 - hi0) * f1
        aqui = sorted((v for v in vaos if v[0] <= (u0 + u1) / 2 <= v[1]), key=lambda v: v[2])
        fundo_a = (b0, b1)  # cota de cima do pano já feito, nas duas pontas da tira
        for v in aqui:
            z0, z1 = max(v[2], max(fundo_a) + 0.1), min(v[3], min(c0, c1) - 0.25)
            if z1 <= z0 + 0.1:
                continue
            D = nin * v[4]
            F([(*Q0, fundo_a[0]), (*Q1, fundo_a[1]), (*Q1, z0), (*Q0, z0)], mat)
            F([(*Q0, z0), (*Q1, z0), (*(Q1 + D), z0), (*(Q0 + D), z0)], v[5])  # peitoril
            F([(*(Q0 + D), z1), (*(Q1 + D), z1), (*Q1, z1), (*Q0, z1)], v[5])  # verga (intradorso)
            F([(*(Q0 + D), z0), (*(Q1 + D), z0), (*(Q1 + D), z1), (*(Q0 + D), z1)], v[6])  # fundo escuro
            if abs(u0 - v[0]) < 1e-6:
                F([(*Q0, z0), (*(Q0 + D), z0), (*(Q0 + D), z1), (*Q0, z1)], v[5])
            if abs(u1 - v[1]) < 1e-6:
                F([(*(Q1 + D), z0), (*Q1, z0), (*Q1, z1), (*(Q1 + D), z1)], v[5])
            fundo_a = (z1, z1)
        F([(*Q0, fundo_a[0]), (*Q1, fundo_a[1]), (*Q1, c1), (*Q0, c0)], mat)


def muralha(m, linha, esp, topo, fora, dentro_, fechada=False, ameias=True, mat=0, adarve=None, mat_lajes=None, vaos_ext=None,
            dims_ameias=None):
    """Pano de muralha ao longo da linha central (o exterior fica à direita), com o topo
    medido vértice a vértice. Os panos descem 1,5 m abaixo do terreno para não ficarem no ar.
    Com `adarve` (por vértice) o caminho de ronda fica a essa cota; com `mat_lajes` o caminho leva lajeado com juntas."""
    if adarve is None:
        adarve = topo - (PARAPEITO_M + ALT_MERLAO_M if ameias else PARAPEITO_M)
    adarve = np.maximum(adarve, dentro_)  # onde o chão de dentro chega ao adarve, o pano é só parapeito
    ext = desvio(linha, -esp / 2, fechada)
    inn = desvio(linha, esp / 2, fechada)
    n = len(linha)
    ze = np.minimum(fora, adarve) - 1.5
    zi = np.minimum(dentro_, adarve) - 1.5
    a = adarve
    seg = range(n) if fechada else range(n - 1)
    par_int = desvio(linha, -esp / 2 + 0.6, fechada)
    acum_e = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ext, axis=0), axis=1))])
    for i in seg:
        j = (i + 1) % n
        if vaos_ext and j > i:
            face_com_vaos(m, ext[i], ext[j], ze[i], ze[j], a[i], a[j], acum_e[i], acum_e[j], vaos_ext, mat)
        else:
            m.face([(*ext[i], ze[i]), (*ext[j], ze[j]), (*ext[j], a[j]), (*ext[i], a[i])], mat)
        m.face([(*inn[j], zi[j]), (*inn[i], zi[i]), (*inn[i], a[i]), (*inn[j], a[j])], mat)
        if mat_lajes is None:
            m.face([(*ext[i], a[i]), (*ext[j], a[j]), (*inn[j], a[j]), (*inn[i], a[i])], mat)
        else:
            m.face([(*ext[i], a[i]), (*ext[j], a[j]), (*par_int[j], a[j]), (*par_int[i], a[i])], mat)
            m.face([(*par_int[i], a[i]), (*par_int[j], a[j]), (*inn[j], a[j]), (*inn[i], a[i])], mat_lajes)
        m.face([(*ext[j], ze[j]), (*ext[i], ze[i]), (*inn[i], zi[i]), (*inn[j], zi[j])], mat)
    if not fechada:
        for i in (0, n - 1):
            m.face([(*ext[i], ze[i]), (*inn[i], zi[i]), (*inn[i], a[i]), (*ext[i], a[i])], mat)
    if mat_lajes is not None:
        lajeado(m, par_int, inn, a, mat_lajes + 1)
    # parapeito do lado exterior e ameias por cima
    for i in seg:
        j = (i + 1) % n
        q = [ext[i], ext[j], par_int[j], par_int[i]]
        m.prisma(q, [a[i], a[j], a[j], a[i]], [a[i] + PARAPEITO_M, a[j] + PARAPEITO_M, a[j] + PARAPEITO_M, a[i] + PARAPEITO_M], mat)
    if ameias:
        MERLOES_PANO[:] = ameias_ao_longo(m, desvio(linha, -esp / 2 + 0.3, fechada), a + PARAPEITO_M, fechada, mat, seteira=1,
                                          dims=dims_ameias or MERLAO_M)
    return adarve


def lajeado(m, b0, b1, z, mat, passo=0.95, larg=0.035):
    """Juntas do lajeado do adarve entre as bordas b0 (parapeito) e b1 (pátio): duas fiadas de lajes de c. 0,95 m,
    com as juntas transversais desencontradas e uma junta corrida a meio (foto do Tiago a4830001)."""
    mid = (b0 + b1) / 2
    seg = np.linalg.norm(np.diff(mid, axis=0), axis=1)
    acum = np.concatenate([[0], np.cumsum(seg)])
    zz = z + 0.02  # 2 cm acima das lajes: a 6 mm o técnico via z-fighting (amostras a menos de 1,5 cm)

    def em(s, f):
        j = int(np.clip(np.searchsorted(acum, s) - 1, 0, len(seg) - 1))
        t = (s - acum[j]) / max(seg[j], 1e-9)
        p0 = b0[j] + (b0[j + 1] - b0[j]) * t
        p1 = b1[j] + (b1[j + 1] - b1[j]) * t
        return p0 + (p1 - p0) * f, float(zz[j] + (zz[j + 1] - zz[j]) * t), unit(mid[j + 1] - mid[j])

    for f0, f1, off in ((0.0, 0.5, 0.0), (0.5, 1.0, 0.45)):
        s = 0.6 + off
        while s < acum[-1] - 0.4:
            pa, za, u = em(s, f0)
            pb, zb, _ = em(s, f1)
            w = u * larg / 2
            m.face([(*(pa - w), za), (*(pa + w), za), (*(pb + w), zb), (*(pb - w), zb)], mat)
            s += passo * (0.85 + 0.3 * ((s * 7.31) % 1))
    for i in range(len(mid) - 1):  # junta corrida entre as duas fiadas
        a_, c_ = em(acum[i] + 1e-6, 0.5)[0], em(acum[i + 1] - 1e-6, 0.5)[0]
        nrm = np.array([-unit(c_ - a_)[1], unit(c_ - a_)[0]]) * larg / 2
        m.face([(*(a_ - nrm), zz[i]), (*(c_ - nrm), zz[i + 1]), (*(c_ + nrm), zz[i + 1]), (*(a_ + nrm), zz[i])], mat)


def merlao_corpo(m, c, u, larg, prof, z0, z1, mat):
    """Corpo do merlão; com m.mat_capa, a fiada de cima (0,14 m) é a capa, de outro material (G21, volta 2)."""
    if m.mat_capa is None or z1 - z0 < 0.5:
        m.caixa(c, u, larg, prof, z0, z1, mat)
        return
    m.caixa(c, u, larg, prof, z0, z1 - 0.14, mat)
    m.caixa(c, u, larg, prof, z1 - 0.14, z1, m.mat_capa)


def cunhais(m, base, terraco, fiada=0.45, longo=0.7, curto=0.4):
    """Cunhais de silharia (G21, volta 2): em cada canto da torre, blocos alternados longo/curto nas duas faces, 2 cm
    salientes, do chão local do canto até ao terraço, no material m.mat_cunhal."""
    if m.mat_cunhal is None:
        return
    n_ = len(base)
    for i in range(n_):
        p = np.asarray(base[i], float)
        t_prev = unit(p - np.asarray(base[i - 1], float))
        t_next = unit(np.asarray(base[(i + 1) % n_], float) - p)
        n_prev = np.array([t_prev[1], -t_prev[0]])
        n_next = np.array([t_next[1], -t_next[0]])
        z = float(cota(*p)) - 0.3
        k = 0
        while z < terraco - 0.1:
            z1 = min(z + fiada, terraco)
            a_, b_ = (longo, curto) if k % 2 == 0 else (curto, longo)
            m.caixa(p + t_next * (a_ / 2) - n_next * 0.03, t_next, a_, 0.1, z, z1, m.mat_cunhal)
            m.caixa(p - t_prev * (b_ / 2) - n_prev * 0.03, t_prev, b_, 0.1, z, z1, m.mat_cunhal)
            z, k = z1, k + 1


def ameias_ao_longo(m, linha, z, fechada=False, mat=0, prof=0.6, dims=None, seteira=None):
    """Merlões ao longo de uma polilinha; z é a cota do parapeito (escalar ou por vértice).
    O ritmo segue o pano todo, não cada segmento, para a linha densificada não mudar o desenho.
    Com "ponta" nas medidas, cada merlão remata numa pirâmide (merlão chanfrado). Com seteira (o
    índice do material escuro), um merlão em cada três tem uma seteira na face de fora (SIPA)."""
    MERLAO = dims or globals()["MERLAO"]
    pts = np.vstack([linha, linha[:1]]) if fechada else linha
    zs = np.full(len(pts), z) if np.ndim(z) == 0 else (np.append(z, z[:1]) if fechada else np.asarray(z))
    passo = MERLAO["largura"] + MERLAO["intervalo"]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    acum = np.concatenate([[0], np.cumsum(seg)])
    L = acum[-1]
    k = max(1, int((L + MERLAO["intervalo"]) // passo))
    sobra = L - (k * passo - MERLAO["intervalo"])
    centros = []
    for i in range(k):
        s = sobra / 2 + i * passo + MERLAO["largura"] / 2
        j = min(int(np.searchsorted(acum, s)) - 1, len(seg) - 1)
        j = max(j, 0)
        t = (s - acum[j]) / max(seg[j], 1e-9)
        c = pts[j] + (pts[j + 1] - pts[j]) * t
        zc = zs[j] + (zs[j + 1] - zs[j]) * t
        u = unit(pts[j + 1] - pts[j])
        centros.append(c)
        merlao_corpo(m, c, u, MERLAO["largura"], prof, zc, zc + MERLAO["altura"], mat)
        if seteira is not None and i % 3 == 1:
            n_ = np.array([u[1], -u[0]])  # o exterior fica à direita da linha
            q = c + n_ * (prof / 2 + 0.02)
            m.face([(*(q - u * 0.07), zc + 0.12), (*(q + u * 0.07), zc + 0.12),
                    (*(q + u * 0.07), zc + MERLAO["altura"] - 0.1), (*(q - u * 0.07), zc + MERLAO["altura"] - 0.1)], seteira)
        if MERLAO.get("ponta"):
            w = np.array([-u[1], u[0]])
            hl, hp = MERLAO["largura"] / 2, prof / 2
            q = [c - u * hl - w * hp, c + u * hl - w * hp, c + u * hl + w * hp, c - u * hl + w * hp]
            zt = zc + MERLAO["altura"]
            for k in range(4):
                m.face([(*q[k], zt), (*q[(k + 1) % 4], zt), (*c, zt + MERLAO["ponta"])], mat if m.mat_ponta is None else m.mat_ponta)
    return centros


MERLOES_PANO = []  # centros dos merlões do último pano feito por muralha() (para contar os que ficam à vista)


def ameias_por_face(m, base, z, n, mat=0, prof=0.6, dims=None, seteira=None):
    """n merlões por face de uma planta retangular, contando os dos cunhais (o do cunhal serve as duas faces).
    n pode ser uma lista, um número por face (pela ordem das arestas da base). Com seteira (índice do material
    escuro), o segundo merlão de cada face (e depois um em cada três) tem a seteira na face de fora, como em
    ameias_ao_longo."""
    MERLAO = dims or globals()["MERLAO"]
    for i in range(len(base)):
        a, b = base[i], base[(i + 1) % len(base)]
        u = unit(b - a)
        L = float(np.linalg.norm(b - a))
        nf = n[i] if np.ndim(n) else n
        for j in range(nf - 1):
            c = a + u * (L * j / (nf - 1))
            larg = prof if j == 0 else MERLAO["largura"]
            merlao_corpo(m, c, u, larg, prof, z, z + MERLAO["altura"], mat)
            if seteira is not None and j % 3 == 1:
                n_ = np.array([u[1], -u[0]])  # anti-horário: o exterior fica à direita
                q = c + n_ * (prof / 2 + 0.02)
                m.face([(*(q - u * 0.07), z + 0.12), (*(q + u * 0.07), z + 0.12),
                        (*(q + u * 0.07), z + MERLAO["altura"] - 0.1), (*(q - u * 0.07), z + MERLAO["altura"] - 0.1)], seteira)
            if MERLAO.get("ponta"):
                w = np.array([-u[1], u[0]])
                hl, hp = larg / 2, prof / 2
                q = [c - u * hl - w * hp, c + u * hl - w * hp, c + u * hl + w * hp, c - u * hl + w * hp]
                zt = z + MERLAO["altura"]
                for k in range(4):
                    m.face([(*q[k], zt), (*q[(k + 1) % 4], zt), (*c, zt + MERLAO["ponta"])], mat if m.mat_ponta is None else m.mat_ponta)


def torre(m, base, pe, topo, mat=0, por_face=None, vaos_de=None, seteira=None):
    """Torre maciça com parapeito e ameias no topo (por_face: número de merlões por face, contando os dos cunhais).
    Com `vaos_de(a, c)` (lista de vãos de face_com_vaos para a face a -> c), as faces levam vãos recuados com fundo."""
    if area(base) < 0:
        base = base[::-1]
    terraco = topo - PARAPEITO - ALT_MERLAO
    if vaos_de is None:
        m.prisma(base, pe - 1.5, terraco, mat)
    else:
        for i in range(len(base)):
            a, c = np.asarray(base[i], float), np.asarray(base[(i + 1) % len(base)], float)
            L = float(np.linalg.norm(c - a))
            face_com_vaos(m, a, c, pe - 1.5, pe - 1.5, terraco, terraco, 0.0, L, vaos_de(a, c), mat)
        m.face([(p[0], p[1], terraco) for p in base], mat, fixa=True)
    cunhais(m, base, terraco + PARAPEITO)
    interior = desvio(base, 0.6, True)
    for i in range(len(base)):
        j = (i + 1) % len(base)
        m.prisma([base[i], base[j], interior[j], interior[i]], terraco, terraco + PARAPEITO, mat)
    if por_face:
        ameias_por_face(m, desvio(base, 0.3, True), terraco + PARAPEITO, por_face, mat, seteira=seteira)
    else:
        ameias_ao_longo(m, desvio(base, 0.3, True), terraco + PARAPEITO, True, mat, seteira=1)


# ---------------------------------------------------------------- edifícios


def altura_telhado(poly, inclinacao=24):
    s = simplificar(poly)
    if len(s) == 4 and abs(area(s)) > 0.85 * abs(area(poly)):
        return _retangulo(s)[2] / 2 * math.tan(math.radians(inclinacao))
    return min(2.2, 0.25 * math.sqrt(abs(area(poly))))


def cumeeira(m, a, b, mat, r=0.13):
    """Volta 4: fiada de telhas de cumeeira (meia cana de c. 0,26 m) sobre um cume ou uma tacaniça, de a até b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = np.linalg.norm(d)
    if L < 0.3:
        return
    d /= L
    up = np.array([0.0, 0.0, 1.0]) - d * d[2]
    up /= np.linalg.norm(up)
    lado = np.cross(d, up)
    ths = np.linspace(0, math.pi, 6)
    prof = [lado * r * math.cos(t) + up * (r * 0.75 * math.sin(t) + 0.02) for t in ths]
    for i in range(len(ths) - 1):
        m.face([tuple(a + prof[i]), tuple(b + prof[i]), tuple(b + prof[i + 1]), tuple(a + prof[i + 1])], mat, fixa=True)


def telhado_4aguas(m, base, z, inclinacao=24, mat=1, cumes=False):
    """Telhado de quatro águas sobre um polígono quase retangular de 4 vértices. Com cumes (volta 4), uma fiada de
    telhas de cumeeira sobre o cume e as quatro tacaniças, como nas fotografias (050)."""
    b, L, W = _retangulo(base)
    h = W / 2 * math.tan(math.radians(inclinacao))
    mid_a = (b[0] + b[3]) / 2
    mid_b = (b[1] + b[2]) / 2
    u = unit(mid_b - mid_a)
    r1 = mid_a + u * min(W / 2, L / 2)
    r2 = mid_b - u * min(W / 2, L / 2)
    R1, R2 = (*r1, z + h), (*r2, z + h)
    B = [(*p, z) for p in b]
    m.face([B[0], B[1], R2, R1], mat)
    m.face([B[2], B[3], R1, R2], mat)
    m.face([B[1], B[2], R2], mat)
    m.face([B[3], B[0], R1], mat)
    if cumes:
        cumeeira(m, R1, R2, mat)
        for bi, ri in ((B[0], R1), (B[3], R1), (B[1], R2), (B[2], R2)):
            cumeeira(m, bi, ri, mat)


def telhado_generico(m, base, z, mat=1):
    b = np.array(base)
    if area(b) < 0:
        b = b[::-1]
    c = b.mean(0)
    inset = c + (b - c) * 0.45
    h = min(2.2, 0.25 * math.sqrt(abs(area(b))))
    n = len(b)
    from scipy.spatial import ConvexHull
    if ConvexHull(b).volume > 1.04 * abs(area(b)):
        # planta côncava (em L, em U): as águas para o centro passavam por cima do recanto, em balanço sobre o
        # chão (técnico, volta 1: árvore debaixo de um telhado). Volume simples de cobertura plana.
        CASAS_GENERICO[0] += 1
        m.prisma(b, z, z + h * 0.5, mat, topo=True)
        return
    for i in range(n):
        j = (i + 1) % n
        m.face([(*b[i], z), (*b[j], z), (*inset[j], z + h), (*inset[i], z + h)], mat)
    m.face([(*p, z + h) for p in inset], mat)


def simplificar(poly, tol=0.6):
    """Remove vértices quase colineares (para reconhecer retângulos)."""
    pts = list(poly)
    mudou = True
    while mudou and len(pts) > 4:
        mudou = False
        for i in range(len(pts)):
            a, b, c = np.array(pts[i - 1]), np.array(pts[i]), np.array(pts[(i + 1) % len(pts)])
            d = abs((c - a)[0] * (b - a)[1] - (c - a)[1] * (b - a)[0]) / max(np.linalg.norm(c - a), 1e-9)
            if d < tol:
                pts.pop(i)
                mudou = True
                break
    return np.array(pts)


def casa(m, poly, altura, mat_par=0, mat_tel=1):
    """Volume simplificado com o cume à cota medida no MDS (percentil 95 do telhado dentro da planta).
    Sem medição (planta sem eco de edifício no LiDAR), usa a altura dada acima do terreno.
    Devolve a cota da cornija e se foi medida."""
    if area(poly) < 0:
        poly = poly[::-1]
    zt = cota(poly[:, 0], poly[:, 1])
    z0 = float(zt.min()) - 1.0
    cume = medir(desvio(poly, 0.4, True) if abs(area(poly)) > 12 else poly)
    medido = not math.isnan(cume) and cume > float(np.median(zt)) + 2.0
    z1 = max(cume - altura_telhado(poly), float(np.median(zt)) + 2.0) if medido else float(np.median(zt)) + altura
    m.prisma(poly, z0, z1, mat_par, topo=False)
    s = simplificar(poly)
    fora_ = len(s) == 4 and any(not dentro(q[0], q[1], poly) and distancia(np.array([q[0]]), np.array([q[1]]), poly, True)[0][0] > 0.5 for q in s)
    if len(s) == 4 and abs(area(s)) > 0.85 * abs(area(poly)) and not fora_:
        telhado_4aguas(m, s, z1, mat=mat_tel)
    else:  # também quando a planta simplificada sai da planta (técnico: telhado em balanço sobre uma árvore)
        telhado_generico(m, poly, z1, mat=mat_tel)
    return z1, medido


CASAS_GENERICO = [0]


# ---------------------------------------------------------------- materiais e texturas

# ---------------------------------------------------------------- materiais e texturas


def textura_pedra(n=512):
    """Cantaria de granito em fiadas regulares (3 m por repetição), como nas fotografias."""
    r = np.random.default_rng(1310)
    tex = np.zeros((n, n, 3))
    m_px = n / 3.0
    y = 0
    while y < n:
        hf = int(r.uniform(0.40, 0.55) * m_px)
        x = -int(r.uniform(0, 0.6) * m_px)
        while x < n:
            wf = int(r.uniform(0.60, 1.20) * m_px)
            # granito de tons variados, do cinzento ao ocre (fotografias do castelo)
            tom = r.choice(3, p=[0.55, 0.3, 0.15])
            base = np.array([(0.68, 0.66, 0.62), (0.70, 0.66, 0.60), (0.63, 0.61, 0.58)][tom]) * r.uniform(0.93, 1.05) + r.normal(0, 0.005, 3)
            x0, x1 = max(x, 0), min(x + wf, n)
            y1 = min(y + hf, n)
            if x1 > x0:
                tex[y:y1, x0:x1] = base
                tex[y:y1, x0:min(x0 + 3, x1)] *= 0.84
            x += wf
        tex[y:min(y + 3, n)] *= 0.82
        y += hf
    yy, xx = np.mgrid[0:n, 0:n] / n
    grao = fbm(xx * 40, yy * 40, 1.5, 21)[..., None]
    # escorrências e líquenes, mais escuros: senos de frequência inteira, para a textura repetir sem costura
    fase = r.uniform(0, 2 * math.pi, 6)
    manchas = sum(np.sin(2 * math.pi * (fx * xx + fy * yy) + ph) for (fx, fy), ph in zip(((3, 1), (5, 2), (2, 3), (7, 1), (4, 5), (1, 2)), fase))
    manchas = (0.5 + manchas / 6)[..., None]
    tex = tex * (0.92 + 0.12 * grao) * (0.92 + 0.09 * manchas)
    return np.clip(tex, 0, 1)


def textura_escamas(n=256, k=12):
    """Cota de escamas de bronze: fiadas desencontradas de escamas redondas, sobrepostas como telhas,
    claras ao centro e escuras na orla (fotografias da estátua). k escamas por repetição."""
    yy, xx = np.mgrid[0:n, 0:n] / n * k
    fy = yy * 1.5  # fiadas um pouco mais baixas do que largas
    fila = np.floor(fy)
    off = 0.5 * (fila % 2)
    cx = np.floor(xx - off) + 0.5 + off
    r = np.hypot(xx - cx, (fy - fila - 0.25) * 1.15)  # a escama arredonda em baixo e esconde-se em cima
    tex = np.clip(1 - r / 0.62, 0, 1) ** 0.7
    base = np.array([0.40, 0.48, 0.46])  # acabamento da volta 1: mais claro, como M08 (#546060)
    luz = 0.55 + 0.75 * tex
    return np.clip(base[None, None] * luz[..., None], 0, 1)


def textura_canudo(cor, n=512, canais=15, fiadas=8):
    """Telha de canudo (3 m por repetição): canais arredondados ao longo da pendente, com a sombra da sobreposição
    de cada fiada; a média fica na cor dada."""
    yy, xx = np.mgrid[0:n, 0:n] / n
    u = (xx * canais) % 1.0
    v = (yy * fiadas + 0.5 * (np.floor(xx * canais) % 2)) % 1.0
    lombo = 0.80 + 0.32 * np.sin(np.pi * u) ** 0.8
    sobre = 1.0 - 0.28 * np.clip(1 - v / 0.12, 0, 1)
    rr = np.random.default_rng(5)
    tom = 1 + 0.06 * rr.normal(size=(fiadas + 1, canais + 1))[np.floor(yy * fiadas).astype(int), np.floor(xx * canais).astype(int)]
    f = lombo * sobre * tom
    f = f / f.mean()
    return np.clip(np.array(cor)[None, None] * f[..., None], 0, 1)


# Volta 4 (7 dez. 2026, pedido do Tiago: «melhorar as texturas das telhas»): telha de canudo com relevo, granito dos
# penedos com cristais e mapa de normais, folhagem da hera. Ruído periódico para as texturas repetirem sem costura.
def ruido_ciclico(n, g, semente):
    """Ruído de valor periódico (n px, grelha g x g, g divide n): a textura repete-se sem costura."""
    r = np.random.default_rng(semente).random((g, g))
    t = np.arange(n) * g / n
    i = np.floor(t).astype(int)
    f = t - i
    f = f * f * (3 - 2 * f)
    i1 = (i + 1) % g
    a = r[i][:, i] * (1 - f)[None, :] + r[i][:, i1] * f[None, :]
    b = r[i1][:, i] * (1 - f)[None, :] + r[i1][:, i1] * f[None, :]
    return a * (1 - f)[:, None] + b * f[:, None]


def fbm_ciclico(n, g0, semente, oit=4):
    s, amp, tot, g = 0.0, 1.0, 0.0, g0
    for o in range(oit):
        if g > n:
            break
        s = s + amp * ruido_ciclico(n, g, semente + o)
        tot += amp
        amp *= 0.5
        g *= 2
    return s / tot


def textura_telha(cor, n=1024, canais=7, fiadas=8, semente=11, liquen=0.10, sujidade=0.35, escura=0.04,
                  liquen_cor=(0.70, 0.68, 0.58)):
    """Telha de canudo para 3 m por imagem (uv_telha: u ao longo do beirado, v a subir a pendente). Em cada passo
    (3/canais m) um cobertor convexo (centrado em u' = 0) e um canal côncavo (em u' = 0,5), fiadas de 3/fiadas m
    desencontradas por coluna; cada telha com o seu tom, sombra no encontro do cobertor com o canal e debaixo do bico
    da telha de cima, terra nos canais e líquen em manchas. Devolve (cor, altura); a média da cor fica na cor dada."""
    rr = np.random.default_rng(semente)
    yy, xx = np.mgrid[0:n, 0:n] / n
    uu = xx * canais
    # cobertores: coluna k centrada em u = k; canais: coluna k centrada em u = k + 0,5
    kc = np.round(uu).astype(int) % canais
    kk = np.floor(uu).astype(int) % canais
    xc = uu - np.round(uu)  # -0,5..0,5 em torno do eixo do cobertor
    desl_c, desl_k = rr.uniform(0, 1, canais), rr.uniform(0, 1, canais)
    larg = 0.29
    em_cob = np.abs(xc) < larg
    col = np.where(em_cob, kc, kk + canais)
    vv = yy * fiadas + np.where(em_cob, desl_c[kc], desl_k[kk])
    fil = np.floor(vv).astype(int) % fiadas
    vp = vv - np.floor(vv)  # 0 no bico (em baixo), 1 debaixo da telha de cima
    jit = rr.uniform(-0.03, 0.03, (2 * canais, fiadas))[col, fil]
    lg = larg * (1.0 - 0.10 * vp)  # o cobertor estreita para cima
    x = np.clip((xc + jit) / lg, -1, 1)
    em_cob = np.abs(xc + jit) < lg
    xk = np.clip((np.abs(xc) - larg) / (0.5 - larg), 0, 1)  # 0 na borda do cobertor, 1 no fundo do canal
    nz = np.sqrt(np.clip(1 - x * x, 0, 1))
    alt = np.where(em_cob, 0.35 + 0.55 * nz, 0.30 - 0.20 * np.sin(np.pi / 2 * xk)) + 0.12 * vp
    luz_cob = 0.80 + 0.30 * nz - 0.16 * x - 0.35 * np.clip((np.abs(x) - 0.82) / 0.18, 0, 1)
    luz_can = 0.68 + 0.10 * xk - 0.25 * np.clip(1 - xk / 0.25, 0, 1)
    luz = np.where(em_cob, luz_cob, luz_can)
    sombra = 1 - np.where(em_cob, 0.35, 0.25) * np.clip((vp - 0.84) / 0.16, 0, 1) ** 1.4
    bico = 1 + 0.12 * np.clip(1 - vp / 0.06, 0, 1) * em_cob
    # tom de cada telha: sobretudo claro/escuro, pouca mudança de matiz; algumas mais escuras (trocadas)
    val = np.exp(rr.normal(0, 0.10, (2 * canais, fiadas)))
    mat = 1 + rr.normal(0, 0.025, (2 * canais, fiadas, 3))
    val[rr.random((2 * canais, fiadas)) < escura] *= 0.72
    f = (val[col, fil] * luz * sombra * bico)[..., None] * mat[col, fil]
    g1 = fbm_ciclico(n, 8, semente + 1)
    g2 = fbm_ciclico(n, 32, semente + 2)
    suj = np.clip((g1 - 0.42) / 0.25, 0, 1) * sujidade * np.where(em_cob, 0.5, 1.0)
    f = f * (1 - suj[..., None] * np.array([0.42, 0.40, 0.38]))
    g3 = fbm_ciclico(n, 64, semente + 3)
    lq = np.clip((g3 * (0.7 + 0.6 * g2) - (1 - liquen) * 0.95) / 0.06, 0, 1) * np.where(em_cob, 1.0, 0.5)
    tex = np.array(cor)[None, None] * f
    tex = tex * (1 - 0.55 * lq[..., None]) + np.array(liquen_cor)[None, None] * 0.55 * lq[..., None]
    grao = fbm_ciclico(n, 256, semente + 4, oit=2)
    tex = tex * (0.95 + 0.10 * grao)[..., None]
    tex = tex * (np.array(cor) / tex.reshape(-1, 3).mean(0))[None, None]
    return np.clip(tex, 0, 1), alt + 0.02 * grao


def textura_granito(cor=(0.47, 0.46, 0.42), n=1024, musgo_=True, semente=71):
    """Granito dos penedos (3 m por imagem): cristais (feldspato claro, biotite escura), manchas de meteorização,
    escorrências escuras a descer, líquen claro em manchas e musgo; altura para o mapa de normais (grão, alvéolos e
    diaclases finas). A média fica na cor dada."""
    yy, xx = np.mgrid[0:n, 0:n] / n
    rr = np.random.default_rng(semente)
    cr = rr.random((n, n))
    cristal = np.where(cr > 0.93, 1.25, np.where(cr < 0.08, 0.62, 1.0))
    grao = fbm_ciclico(n, 256, semente, oit=2)
    m1 = fbm_ciclico(n, 4, semente + 1)
    m2 = fbm_ciclico(n, 16, semente + 2)
    m3 = fbm_ciclico(n, 48, semente + 3)
    f = (0.80 + 0.40 * m1) * (0.88 + 0.24 * m2) * (0.88 + 0.24 * grao)
    tex = np.array(cor)[None, None] * f[..., None] * cristal[..., None]
    # escorrências escuras verticais (v sobe)
    esc = fbm_ciclico(n, 64, semente + 4)
    faixa = np.clip((ruido_ciclico(n, 32, semente + 5).T - 0.62) / 0.15, 0, 1)
    escor = np.clip(faixa * (0.4 + 0.6 * esc), 0, 1) * 0.15
    tex = tex * (1 - escor[..., None])
    lq = np.clip((m3 * (0.6 + 0.6 * m2) - 0.70) / 0.06, 0, 1) * 0.55
    tex = tex * (1 - lq[..., None]) + np.array([0.74, 0.74, 0.68])[None, None] * lq[..., None]
    if musgo_:
        mg = np.clip((m2 * (0.5 + m1) - 0.72) / 0.08, 0, 1) * 0.7
        tex = tex * (1 - mg[..., None]) + np.array([0.33, 0.37, 0.24])[None, None] * mg[..., None]
    alt = 0.6 * m2 + 0.35 * grao + 0.25 * (cr > 0.93) - 0.25 * (cr < 0.08) - 0.8 * np.clip((0.04 - np.abs(m3 - 0.5)) / 0.04, 0, 1)
    tex = tex * (np.array(cor) / tex.reshape(-1, 3).mean(0))[None, None]
    return np.clip(tex, 0, 1), alt


def textura_hera(n=512, semente=52):
    """Folhagem da hera (1 m por imagem): folhas de 4 a 8 cm em três verdes, mais claras ao sol, buracos escuros entre
    elas; altura para o mapa de normais."""
    rr = np.random.default_rng(semente)
    tex = np.zeros((n, n, 3)) + np.array([0.12, 0.15, 0.08])
    alt = np.zeros((n, n))
    yy, xx = np.mgrid[0:n, 0:n]
    verdes = np.array([[0.28, 0.36, 0.17], [0.36, 0.45, 0.21], [0.22, 0.30, 0.14], [0.42, 0.48, 0.25]])
    for _ in range(int(n * n / 260)):
        cx, cy = rr.uniform(0, n, 2)
        r = rr.uniform(0.02, 0.04) * n
        a = rr.uniform(0, np.pi)
        dx = (xx - cx + n / 2) % n - n / 2
        dy = (yy - cy + n / 2) % n - n / 2
        x1, y1 = dx * np.cos(a) + dy * np.sin(a), -dx * np.sin(a) + dy * np.cos(a)
        rr_ = np.hypot(x1, y1)
        th = np.arctan2(y1, x1)
        lim = r * (0.75 + 0.25 * np.abs(np.cos(1.5 * th)))  # folha de três lóbulos
        dentro = rr_ < lim
        if not dentro.any():
            continue
        c = verdes[rr.integers(len(verdes))] * rr.uniform(0.85, 1.15)
        h = rr.uniform(0.5, 1.0)
        sh = 1 - 0.25 * (rr_ / lim)
        tex[dentro] = c * sh[dentro, None]
        alt[dentro] = h * (1 - 0.4 * (rr_ / lim)[dentro])
    return np.clip(tex, 0, 1), alt


def textura_grao(n=256):
    yy, xx = np.mgrid[0:n, 0:n] / n
    g = fbm(xx * 30, yy * 30, 2.0, 31)
    return np.repeat((0.84 + 0.22 * g)[..., None], 3, 2).clip(0, 1)


def textura_losangos(n=512, por_imagem=22):
    """Vidro verde em losangos com o caixilho de chumbo escuro (3 m por imagem: losangos de c. 0,14 m)."""
    yy, xx = np.mgrid[0:n, 0:n] / n * por_imagem
    d1 = np.abs(((xx + yy) % 1.0) - 0.5)
    d2 = np.abs(((xx - yy * 1.0) % 1.0) - 0.5)
    chumbo = np.clip((0.5 - np.minimum(d1, d2) - 0.44) / 0.03, 0, 1)[..., None]
    reflexo = 0.9 + 0.2 * ((np.floor(xx + yy) + np.floor(xx - yy)) % 3 == 0)[..., None]
    vidro = np.array([0.36, 0.44, 0.35])[None, None] * reflexo
    return np.clip(vidro * (1 - chumbo) + np.array([0.13, 0.13, 0.12])[None, None] * chumbo, 0, 1)


def textura_inscricao(w=660, h=360):
    """Lápide de granito com as letras de bronze da inscrição do pedestal (foto 136)."""
    from PIL import Image as _Im, ImageDraw as _Dr, ImageFont as _Ft
    fundo = (np.array([0.72, 0.70, 0.65]) * 255).astype(int)
    im = _Im.new("RGB", (w, h), tuple(int(x) for x in fundo))
    d = _Dr.Draw(im)
    linhas = ["A D. AFFONSO", "HENRIQUES", "A CIDADE DE", "GUIMARÃES", "MDCCCLXXXVII"]
    ft = _Ft.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 50)
    ft2 = _Ft.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", 38)
    y = 22
    for k, ln in enumerate(linhas):
        f_ = ft2 if k == 4 else ft
        bw = d.textlength(ln, font=f_)
        d.text(((w - bw) / 2 + 2, y + 2), ln, font=f_, fill=(70, 68, 62))  # sombra das letras em relevo
        d.text(((w - bw) / 2, y), ln, font=f_, fill=(48, 60, 56))
        y += 64 if k < 3 else 70
    arr = np.asarray(im, dtype=float) / 255.0
    rr = np.random.default_rng(9)
    arr = arr * (0.95 + 0.1 * rr.random((h, w, 1)))
    return np.clip(arr[::-1], 0, 1)  # as imagens do Blender começam em baixo


def textura_penedo(cor=(0.47, 0.46, 0.42), n=512, musgo_=True):
    """Granito dos penedos (3 m por imagem): grão miúdo de ±8 em torno da cor, manchas de musgo verde-escuro e
    líquen claro, como nas fotos 005 e 026; a média fica perto da cor dada."""
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    g = fbm(xx, yy, n / 60, 71)
    g2 = fbm(xx, yy, n / 5, 72)
    g3 = fbm(xx, yy, n / 14, 73)
    tex = np.array(cor)[None, None] * (0.94 + 0.12 * g[..., None])
    musgo = np.clip((g2 - np.quantile(g2, 0.72)) / 0.06, 0, 1)[..., None] * (0.75 if musgo_ else 0.0)
    tex = tex * (1 - musgo) + np.array([0.33, 0.36, 0.25])[None, None] * musgo
    liq = np.clip((g3 - np.quantile(g3, 0.93)) / 0.03, 0, 1)[..., None] * 0.35
    tex = tex * (1 - liq) + np.array([0.70, 0.70, 0.66])[None, None] * liq
    return np.clip(tex * (np.array(cor) / tex.reshape(-1, 3).mean(0))[None, None], 0, 1)


def material(nome, cor, rug=0.9, tex=None, vcor=False):
    mt = bpy.data.materials.new(nome)
    mt.use_nodes = True
    nt = mt.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*[c ** 2.2 for c in cor], 1)
    bsdf.inputs["Roughness"].default_value = rug
    if tex is not None:
        ti = nt.nodes.new("ShaderNodeTexImage")
        ti.image = tex
        if vcor:
            va = nt.nodes.new("ShaderNodeVertexColor")
            va.layer_name = "Col"
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = 1.0
            nt.links.new(ti.outputs["Color"], mix.inputs[6])
            nt.links.new(va.outputs["Color"], mix.inputs[7])
            nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
        else:
            nt.links.new(ti.outputs["Color"], bsdf.inputs["Base Color"])
    elif vcor:
        va = nt.nodes.new("ShaderNodeVertexColor")
        va.layer_name = "Col"
        nt.links.new(va.outputs["Color"], bsdf.inputs["Base Color"])
    MATS[nome] = mt
    return mt


# ---------------------------------------------------------------- planta do castelo (traçada no LiDAR)


def poligono_lidar(semente, raio, limiar, folga=0.25):
    """Planta retangular de uma torre: retângulo mínimo das células do MDS acima de `limiar` (cota
    absoluta), sem vegetação, ligadas à célula mais próxima da `semente` (metros a partir da origem)."""
    import shapely
    from scipy import ndimage as ndi
    s = P(*semente)
    X, Y = np.meshgrid(LXS, LXS)
    m = (np.hypot(X - s[0], Y - s[1]) < raio) & (MDS + ZREF > limiar) & ~VEG
    lab, _ = ndi.label(m)
    i = np.argmin(np.where(m, np.hypot(X - s[0], Y - s[1]), 1e9))
    q = lab == lab.ravel()[i]
    g = shapely.MultiPoint(np.stack([X[q], Y[q]], 1)).minimum_rotated_rectangle.buffer(folga, join_style="mitre")
    b = np.array(g.exterior.coords)[:-1]
    return b if area(b) > 0 else b[::-1]


def retangulo(centro, larg, prof, ang):
    """Retângulo (anti-horário) centrado num ponto (metros a partir da origem), rodado `ang` graus."""
    a = math.radians(ang)
    u, w = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    c = P(*centro)
    return np.array([c - u * larg / 2 - w * prof / 2, c + u * larg / 2 - w * prof / 2,
                     c + u * larg / 2 + w * prof / 2, c - u * larg / 2 + w * prof / 2])


# Torres que se destacam bem das muralhas no MDS: semente, raio de procura e cota mínima
# Panos que não se encostam à crista do MDS (a linha já vem da fotogrametria alinhada ao LiDAR)
SEM_AJUSTE = {"muralha_sudoeste"}
# Volta 3 (L18, L19; decisão do coordenador): o adarve do pano SO desce 0,5 m (fotogrametria: lajeado a c. 249,0, pontas
# dos merlões a 250,8 a 251,2), e o terraço da Traição com ele
BAIXAR_ADARVE = {"muralha_sudoeste": -0.5}  # (o terraço da Traição desce isto; o adarve do pano SO segue ADARVE_REF)
# L18 (volta 3): adarve do pano SO de 248,4 (junto da Traição) a 248,8 m (junto da torre SO, a 13,6 m), quase plano como
# na fotogrametria; o MDS dava 248,4 a 249,7 m (inclinado), e baixar tudo 0,5 m deixava as pontas a 250,2–251,5
ADARVE_REF = {"muralha_sudoeste": (248.4, 248.8, 13.6)}
# Volta 3 (L19, L20; autorizado pelo Tiago a 3 dez.): passo dos merlões contado na fotogrametria
PASSO_MERLOES = {"muralha_sudoeste": 1.45, "muralha_sul": 1.45, "muralha_nascente": 1.49}
TORRES_LIDAR = {
    "torre_nordeste": ((7.8, 21.3), 6, 254.5),
    "torre_sul": ((18.9, -25.4), 6, 254.5),
    "torre_sudoeste": ((-5.6, -19.9), 5, 254.5),
    "torre_noroeste": ((-16.5, 15.1), 5, 253.5),
}
torres = {k: poligono_lidar(*v) for k, v in TORRES_LIDAR.items()}
# volta 3 (L19): a torre SO tem 5,9 a 6,0 m de lado na fotogrametria (no MDS dava 6,5): 0,3 m para dentro em cada face
torres["torre_sudoeste"] = desvio(torres["torre_sudoeste"], 0.3 if area(torres["torre_sudoeste"]) > 0 else -0.3, True)
# As torres das duas portas quase não sobem acima do adarve: plantas desenhadas sobre o MDS
# (c. 4,5 m de lado, como no contorno do OSM) e topo medido.
torres["porta_principal_n"] = retangulo((18.0, 9.0), 4.2, 4.2, 20)
torres["porta_principal_s"] = retangulo((20.0, 2.8), 4.2, 4.2, 20)
# Volta 3 (G22, L18; fotogrametria do Sketchfab alinhada ao LiDAR): as duas torres da Traição desenhadas no quadro T
# da porta (origem no meio da parede da porta, s ao longo dela para norte, w para dentro). Frentes a w = -5,1 (S) e
# -4,6 (N), larguras 4,9 e 5,1 m, vão livre de 2,8 m entre elas (s -1,2 a 1,7); por dentro acabam rentes à face de
# dentro da parede da porta (w = 2,4), como na referência. Na 0.11 eram quadrados de 4,6 m com a porta quase à face.
T_ORIGEM, T_S, T_W = np.array([22.85, 90.35]), np.array([-0.564, 0.826]), np.array([0.826, 0.564])


def quadro_t(s, w):
    """Ponto da cena no quadro T da Porta da Traição."""
    return T_ORIGEM + T_S * s + T_W * w


def retangulo_t(s0, s1, w0, w1):
    return np.array([quadro_t(s0, w0), quadro_t(s0, w1), quadro_t(s1, w1), quadro_t(s1, w0)])  # anti-horário


T_PAREDE = 2.4  # espessura da parede da porta (face de dentro do pano a w = 2,4 na referência)
torres["porta_traicao_n"] = retangulo_t(1.7, 6.8, -4.6, T_PAREDE)
torres["porta_traicao_s"] = retangulo_t(-6.1, -1.2, -5.1, T_PAREDE)
MENAGEM = poligono_lidar((1.7, -0.3), 10, 262.0)

# Panos da cerca, linha do meio de cada um (metros a partir da origem), desenhada sobre o MDS de
# 50 cm de torre em torre, no sentido anti-horário (o exterior fica à direita); o perfil() encosta-a
# depois à crista medida.
PANOS = {
    "muralha_nascente": ([(19.3, -21.0), (19.4, -14.0), (19.2, -6.0), (19.2, 0.8)], 2.6),
    "muralha_nascente_norte": ([(17.4, 10.8), (15.0, 13.6), (12.3, 17.2)], 2.6),
    "alcacova": ([(4.0, 21.6), (-4.0, 19.5), (-12.6, 17.2)], 2.0),
    "muralha_noroeste": ([(-19.0, 12.4), (-21.6, 8.6), (-22.6, 5.0)], 2.6),
    # volta 3 (L19): o pano SO sai da fotogrametria (face de fora 1,2 a 1,8 m para dentro da da 0.11, 2,25 m de espessura,
    # direito de torre a torre); entra na torre SO por trás, onde encontra o pano S
    "muralha_sudoeste": ([(-12.39, -4.51), (-4.07, -15.26), (-4.13, -18.98)], 2.25),
    "muralha_sul": ([(-3.0, -21.2), (2.0, -23.3), (8.0, -25.3), (14.6, -26.5)], 2.6),
}
CONTORNO = np.array([ll(c) for c in osm("739e68f7")["geometria"]["coordinates"][0][:-1]])  # face exterior (OSM)
if area(CONTORNO) < 0:
    CONTORNO = CONTORNO[::-1]
PORTA_PRINCIPAL = (P(18.6, 6.0), 20)  # vão entre as duas torres, virado a nascente
PORTA_TRAICAO = (P(-19.3, -0.8), 33 + 90)
ESTATUA = P(-108.6, -112.4)  # pedestal e figura no MDS (5,5 m acima do chão), onde o Overture a situa

# Terreiro da estátua (revisão do perito, 13 nov. 2026; fotografia do Commons "Castelo de Guimarães e Estátua de
# Afonso Henriques" e foto do Tiago 4d65bf5e). No MDT: o terreiro lajeado a 220,15 m, c. 1 m acima da praça
# (219,2 m) a poente e a sul; atrás, o parque a 222 m, seguro por um muro de suporte de granito em U que passa
# c. 2 m a nascente do centro do pedestal (o pedestal encosta-lhe) e tem dois braços: a norte até x -7,2 e a sul
# até y -7,2 (coordenadas a partir da estátua). À frente, a sudoeste, a escadaria de 6 degraus desce à praça.
# Antes o MDT fazia disto um montículo com taludes de terra.
TERREIRO_Z, PRACA_Z, PARQUE_Z = 220.15 - ZREF, 219.2 - ZREF, 221.95 - ZREF  # cotas da cena
_MURO_E = [(-7.2, 4.4), (-2.5, 2.6), (0.0, 2.05), (1.45, 1.45), (2.05, 0.0), (2.45, -1.5), (3.3, -3.5), (3.3, -7.2)]
MURO_ESTATUA = np.array(_MURO_E) + ESTATUA
_cant = [(-3.2 + 4.0 * math.cos(a_), -3.2 + 4.0 * math.sin(a_)) for a_ in np.linspace(-math.pi / 2, -math.pi, 9)]
TERREIRO = np.array(_MURO_E + [(-3.2, -7.2)] + _cant[1:-1] + [(-7.2, -3.2)]) + ESTATUA  # o muro e a frente curva
N_DEGRAUS, PISO = 6, 0.42
ESP_MURO_E = 1.5  # muro de suporte (o parque fica c. 1,8 m acima do terreiro)


def _degraus_estatua():
    """Os 6 degraus: faixas à volta da frente do terreiro, cortadas onde acabam os braços do muro."""
    import shapely
    t_ = shapely.Polygon(TERREIRO)
    frente = shapely.box(ESTATUA[0] - 20, ESTATUA[1] - 20, ESTATUA[0] + 3.3, ESTATUA[1] + 4.4)
    out = []
    for i in range(N_DEGRAUS):
        g = (t_.buffer(PISO * (i + 1), quad_segs=6).difference(t_.buffer(PISO * i, quad_segs=6))).intersection(frente)
        polis = [q for q in getattr(g, "geoms", [g]) if q.geom_type == "Polygon"]
        g = max(polis, key=lambda q: q.area)
        out.append((np.array(g.exterior.coords)[:-1], TERREIRO_Z - (i + 1) * (TERREIRO_Z - PRACA_Z) / N_DEGRAUS))
    return out


def aplanar_terreiro():
    """Corrige o MDT no terreiro (plano), na escadaria (à cota da praça, os degraus vão por cima) e atrás do muro
    (à cota do parque, sem talude). Corre antes do terreno e da estátua, que leem o MDT."""
    import shapely
    X, Y = np.meshgrid(LXS, LXS)
    perto = np.hypot(X - ESTATUA[0], Y - ESTATUA[1]) < 16
    xs, ys = X[perto], Y[perto]
    t_ = shapely.Polygon(TERREIRO)
    muro = shapely.LineString(MURO_ESTATUA)
    # o lado do parque fica à esquerda do traçado. Debaixo do muro (1,5 m de espessura, mais 0,2 m) o chão fica à
    # cota do terreiro e só depois sobe ao parque: com a grelha de 1 m do terreno, nenhum triângulo vai do parque
    # ao terreiro por fora do muro (antes faziam dentes de terra à frente dele)
    sob = muro.buffer(ESP_MURO_E + 0.2, single_sided=True).difference(t_)
    tras = muro.buffer(ESP_MURO_E + 1.8, single_sided=True).difference(sob).difference(t_)
    esc = t_.buffer(PISO * N_DEGRAUS + 0.3).difference(t_).intersection(
        shapely.box(ESTATUA[0] - 20, ESTATUA[1] - 20, ESTATUA[0] + 3.3, ESTATUA[1] + 4.4))
    z = MDT[perto]
    z = np.where(shapely.contains_xy(t_.buffer(0.3), xs, ys), TERREIRO_Z, z)
    z = np.where(shapely.contains_xy(esc, xs, ys) & ~shapely.contains_xy(t_.buffer(0.3), xs, ys), np.minimum(z, PRACA_Z), z)
    z = np.where(shapely.contains_xy(sob, xs, ys), TERREIRO_Z - 0.05, z)
    z = np.where(shapely.contains_xy(tras, xs, ys), np.maximum(z, PARQUE_Z), z)
    MDT[perto] = z


def faces_retangulo(b):
    """Arestas de um retângulo com a normal exterior de cada uma."""
    out = []
    for i in range(len(b)):
        a, c = b[i], b[(i + 1) % len(b)]
        t = unit(c - a)
        out.append((a, c, t, np.array([t[1], -t[0]])))
    return out


def fresta(m, a, c, n, s, z, alt=1.4, larg=0.22, mat=1):
    """Fresta (seteira) escura numa face, a uma fração s da aresta a-c."""
    t = unit(c - a)
    p = a + (c - a) * s + n * 0.03
    m.face([(*(p - t * larg / 2), z), (*(p + t * larg / 2), z), (*(p + t * larg / 2), z + alt), (*(p - t * larg / 2), z + alt)], mat)


def telhado_ate(m, base, z, cume, mat=1, cumes=False):
    """Telhado de quatro águas com o cume à cota dada (medida no MDS)."""
    b, L, W = _retangulo(base)
    h = max(cume - z, 0.6)
    telhado_4aguas(m, b, z, math.degrees(math.atan(h / (W / 2))), mat, cumes=cumes)


def aduelas(m, centro, u, normal, largura, soleira, nascenca, mat, quebrado=False, esp=0.5, saliencia=0.06):
    """Moldura de cantaria de um vão: aduelas do arco (pleno ou quebrado) e ombreiras em fiadas
    alternadas, um pouco salientes da face (normal para fora)."""
    w = largura / 2
    zn = soleira + nascenca
    k = 11

    def ponto(r_extra, t):  # t de 0 (arranque direito) a 1 (arranque esquerdo)
        if quebrado:  # dois arcos de raio igual à largura, centrados nos arranques opostos
            r = largura + r_extra
            am = math.acos(w / r)  # os dois arcos encontram-se no eixo do vão
            if t <= 0.5:
                a = am * (t / 0.5)
                return (w - r * math.cos(a), zn + r * math.sin(a))
            a = am * ((1 - t) / 0.5)
            return (-w + r * math.cos(a), zn + r * math.sin(a))
        a = math.pi * (1 - t)
        return ((w + r_extra) * math.cos(a), zn + (w + r_extra) * math.sin(a))
    d = normal * saliencia
    for i in range(k):
        t0, t1 = i / k + 0.004, (i + 1) / k - 0.004  # junta fina entre aduelas
        a0, a1 = ponto(0, t0), ponto(0, t1)
        b0, b1 = ponto(esp, t0), ponto(esp, t1)
        P_ = lambda q: (*(centro + u * q[0] + d), q[1])
        m.face([P_(a0), P_(a1), P_(b1), P_(b0)][::-1], mat)
        for (q0, q1) in ((a0, a1), (b1, b0)):  # espessura da saliência
            m.face([(*(centro + u * q0[0]), q0[1]), (*(centro + u * q1[0]), q1[1]), P_(q1), P_(q0)], mat)
    zs = np.linspace(soleira, zn, max(2, int(round(nascenca / 0.45))) + 1)
    for j in range(len(zs) - 1):  # ombreiras: silhares alternadamente compridos e curtos
        e_ = esp if j % 2 == 0 else esp * 0.6
        for sg in (-1, 1):
            cc = centro + u * sg * (w + e_ / 2) + normal * (saliencia / 2)
            m.caixa(cc, u, e_, saliencia, zs[j] + 0.02, zs[j + 1] - 0.02, mat)


# ---------------------------------------------------------------- Paço dos Duques


def anel_ccw(a, ccw=True):
    return a if (area(a) > 0) == ccw else a[::-1]


# Referencial do Paço: u ao longo da fachada sul-sudoeste (rumo -23,7°), v para dentro do edifício,
# origem no cunhal sudoeste (metros a partir da origem, com o desvio do OSM). Os corpos de telhado
# e as paredes ameadas entre eles foram lidos no MDS rodado para este referencial (cada corpo é um
# telhado de quatro águas ou pirâmide, cercado por paredes com ameias, como nas fotografias aéreas).
PACO_ANG = math.radians(-23.72)
PACO_U = np.array([math.cos(PACO_ANG), math.sin(PACO_ANG)])
PACO_V = np.array([-PACO_U[1], PACO_U[0]])
PACO_O = P(-88.0, -178.0)


def puv(u, v):
    return PACO_O + PACO_U * u + PACO_V * v


# corpos de telhado (u0, u1, v0, v1), entre os eixos das paredes
PACO_CORPOS = {
    "cunhal_sudoeste": (0.9, 18.5, 0.4, 14.2),
    "ala_sul": (18.5, 42.5, 0.4, 15.5),
    "cunhal_sueste": (42.5, 61.4, 0.4, 14.2),
    "ala_poente": (5.8, 16.0, 14.2, 48.9),
    "cunhal_noroeste": (-1.7, 18.0, 48.9, 61.4),
    "ala_norte": (18.0, 40.5, 49.5, 61.4),
    "cunhal_nordeste": (40.5, 60.9, 49.8, 61.4),
    "nascente_sul": (42.0, 52.5, 14.2, 26.8),
    "capela": (42.0, 60.7, 26.8, 40.7),
    "nascente_norte": (42.0, 52.5, 40.7, 49.8),
}
# paredes ameadas entre corpos (u0, v0, u1, v1)
PACO_PAREDES = [(18.5, 0.4, 18.5, 15.5), (42.5, 0.4, 42.5, 15.5), (5.8, 14.2, 16.0, 14.2),
                (42.0, 14.6, 52.5, 14.6), (42.0, 26.8, 52.5, 26.8), (42.0, 40.7, 52.5, 40.7),
                (42.0, 49.6, 52.5, 49.6), (5.8, 48.9, 16.0, 48.9), (18.0, 49.5, 18.0, 61.4),
                (40.5, 49.5, 40.5, 61.4)]
PACO_INTERIOR = (16.0, 42.0, 15.5, 49.5)  # parede das alas virada à galeria do pátio


# Eixos das janelas de cruz da fachada principal do Paço na foto 094 (volta 2, L06/G13): o centro de cada janela na foto,
# lançado como raio contra o GLB na câmara congelada da V08 (scratchpad cam/plano.py); espaçamento irregular como na foto
JANELAS_094 = [(-25.07, -50.39), (-27.71, -56.46), (-29.63, -60.74), (-31.95, -65.96), (-33.77, -70.04), (-35.98, -75.02)]


def paco():
    """Paço dos Duques de Bragança: planta do OSM (corpo e pátio); fachadas, corpos de telhado,
    galeria do pátio e chaminés medidos no MDS; ameias, janelas, portas, arcarias e a capela pelas
    fotografias."""
    from matplotlib.path import Path as Caminho
    from scipy import ndimage as ndi
    ext, pat = aneis(osm("f4db2746", "edificios"))
    ext = anel_ccw(simplificar(ext, 0.3))
    pat = anel_ccw(simplificar(pat, 0.3), ccw=False)  # o pátio no sentido horário: o edifício à esquerda
    ESP, PAR = 1.2, 0.5  # largura do caminho de ronda junto às ameias e do parapeito (estimativas)
    m = Malha()  # 0 pedra, 1 telha, 2 sombra, 3 cantaria, 4 madeira, 5 telha da galeria
    med = {}
    sup = ndi.gaussian_filter(ndi.median_filter(MDS, size=5), 1.0)  # sem chaminés

    def z_quadro(u0, u1, v0, v1, q, grelha=None):
        uu, vv = np.meshgrid(np.arange(u0, u1, 0.4), np.arange(v0, v1, 0.4))
        p = PACO_O + np.outer(uu.ravel(), PACO_U) + np.outer(vv.ravel(), PACO_V)
        return float(np.percentile(amostra(sup if grelha is None else grelha, p[:, 0], p[:, 1]), q))

    def z_linha(a, b, q=60):
        pts = densificar(np.array([a, b]), 0.5)
        return float(np.percentile(amostra(sup, pts[:, 0], pts[:, 1]), q))

    # Fachadas exteriores: muro, caminho de ronda, parapeito e ameias, com o topo medido
    lin = densificar(ext, 1.5, True)
    topo = np.nanmax([[medir(centro=p, raio=0.8, q=90) for p in desvio(lin, d, True)] for d in (0.5, 1.0, 1.6)], axis=0)
    ok = ~np.isnan(topo)
    idx = np.arange(len(lin))
    topo = np.interp(idx, idx[ok], topo[ok], period=len(lin))
    mm = mediana_movel(topo, 9, True)
    topo = mediana_movel(np.where(topo < mm - 1.5, mm, topo), 5, True)
    chao = cota(*desvio(lin, -1.0, True).T)
    n = len(lin)
    z0 = float(chao.min()) - 1.5
    zm = topo - MERLAO_PACO["altura"]
    caminho = zm - PAR - 0.3
    inn = desvio(lin, ESP + PAR, True)
    fio = desvio(lin, -0.06, True)
    par = desvio(lin, PAR, True)
    for i in range(n):
        j = (i + 1) % n
        # muro até aos matacães, com uma fiada de 6 cm sob as mísulas (o muro, a fiada e o parapeito numa só
        # malha, e as mísulas assentes na fiada: o técnico dava mísulas soltas por amostragem)
        m.face([(*lin[i], z0), (*lin[j], z0), (*lin[j], zm[j] - 2.15), (*lin[i], zm[i] - 2.15)], 0)
        m.face([(*lin[j], zm[j] - 2.15), (*lin[i], zm[i] - 2.15), (*fio[i], zm[i] - 2.15), (*fio[j], zm[j] - 2.15)][::-1], 3)
        m.face([(*fio[i], zm[i] - 2.15), (*fio[j], zm[j] - 2.15), (*fio[j], zm[j] - 2.0), (*fio[i], zm[i] - 2.0)], 3)
        m.face([(*lin[i], zm[i] - 2.0), (*lin[j], zm[j] - 2.0), (*fio[j], zm[j] - 2.0), (*fio[i], zm[i] - 2.0)][::-1], 3)
        m.face([(*lin[i], zm[i] - 2.0), (*lin[j], zm[j] - 2.0), (*lin[j], zm[j] - 0.9), (*lin[i], zm[i] - 0.9)], 0)
        m.face([(*par[i], caminho[i]), (*par[j], caminho[j]), (*inn[j], caminho[j]), (*inn[i], caminho[i])], 0)
        m.face([(*par[j], caminho[j]), (*par[i], caminho[i]), (*par[i], zm[i]), (*par[j], zm[j])], 0)
        m.face([(*lin[i], zm[i]), (*lin[j], zm[j]), (*par[j], zm[j]), (*par[i], zm[i])], 0)
    ameias_ao_longo(m, desvio(lin, 0.22, True), zm, True, 0, prof=0.42, dims=MERLAO_PACO)
    # G13 (volta 1): parapeito ameado sobre matacães (094): parapeito de 0,9 m saliente 0,45 m sob as
    # ameias, assente numa cachorrada de mísulas de granito de 1,1 m de altura, de c. 0,75 m em 0,75 m.
    fora = desvio(lin, -0.45, True)
    for i in range(n):
        j = (i + 1) % n
        zb_, zt_, zbj, ztj = zm[i] - 0.9, zm[i], zm[j] - 0.9, zm[j]
        m.face([(*fora[i], zb_), (*fora[j], zbj), (*fora[j], ztj), (*fora[i], zt_)], 0)
        m.face([(*lin[i], zt_), (*lin[j], ztj), (*fora[j], ztj), (*fora[i], zt_)][::-1], 0)
        m.face([(*lin[j], zbj), (*lin[i], zb_), (*fora[i], zb_), (*fora[j], zbj)][::-1], 0)
        t_ = unit(lin[j] - lin[i])
        for q_, zq in ((lin[i], zm[i]), ((lin[i] + lin[j]) / 2, (zm[i] + zm[j]) / 2)):
            c_ = q_ + (fora[i] - lin[i]) * (0.44 / 0.45) / 2  # mísula de 0,42 m para fora, a 2 cm do muro
            w_ = np.array([-t_[1], t_[0]])
            m.prisma([c_ - t_ * 0.14 - w_ * 0.2, c_ + t_ * 0.14 - w_ * 0.2, c_ + t_ * 0.14 + w_ * 0.2, c_ - t_ * 0.14 + w_ * 0.2],
                     zq - 2.0, zq - 0.9, 3, topo=False, fundo=True)
    med["fachadas"] = {"topo": [float(topo.min() + ZREF), float(topo.max() + ZREF)],
                       "altura": [float(np.percentile(topo - chao, 10)), float(np.percentile(topo - chao, 90))]}
    z_ronda = float(np.median(caminho))

    # Corpos de telhado: quatro águas (ou pirâmide) dentro de cada quadro de paredes, cume medido
    corpos = {}
    apoios = []  # (planta, função da cota) onde as chaminés podem nascer
    for nome, (u0, u1, v0, v1) in PACO_CORPOS.items():
        # G13 (volta 1): na V08 o telhado da ala poente via-se pouco acima das ameias. O perfil do MDS
        # pela ala dá o beirado c. 1,6 m acima do caminho de ronda e a 1 m das paredes, e o filtro de
        # mediana baixava a cumeeira c. 0,5 m: conta também o MDS cru (sem as chaminés, q 95).
        cume = max(z_quadro(u0 + 1.5, u1 - 1.5, v0 + 1.5, v1 - 1.5, 97),
                   min(z_quadro(u0 + 1.5, u1 - 1.5, v0 + 1.5, v1 - 1.5, 95, MDS),
                       z_quadro(u0 + 1.5, u1 - 1.5, v0 + 1.5, v1 - 1.5, 97) + 0.8))
        beiral = min(z_ronda + 1.6, cume - 1.0)
        ins = 1.0
        r4 = np.array([puv(u0 + ins, v0 + ins), puv(u1 - ins, v0 + ins), puv(u1 - ins, v1 - ins), puv(u0 + ins, v1 - ins)])
        telhado_ate(m, r4, beiral, cume, mat=1, cumes=True)
        m.prisma(r4, z0, beiral, 0, topo=False)  # corpo cheio até ao chão (técnico: telhados soltos)
        Wc = min(u1 - u0, v1 - v0) - 2 * ins
        hc = max(cume - beiral, 0.6)
        apoios.append((r4, lambda q, r4=r4, b=beiral, h=hc, W=Wc: b + min(h, h / (W / 2) * float(distancia(np.array([q[0]]), np.array([q[1]]), r4, True)[0][0]))))
        corpos[nome] = round(cume + ZREF, 1)
    med["corpos_telhado"] = len(corpos)
    med["cumes"] = corpos

    # Paredes ameadas entre os corpos
    for u0, v0, u1, v1 in PACO_PAREDES:
        a, b = puv(u0, v0), puv(u1, v1)
        zt = max(z_linha(a, b), z_ronda + 1.2)
        t = unit(b - a)
        m.caixa((a + b) / 2, t, np.linalg.norm(b - a) + 0.8, 0.9, z_ronda - 2.0, zt - MERLAO_PACO["altura"], 0)
        ameias_ao_longo(m, np.array([a, b]), zt - MERLAO_PACO["altura"], False, 0, prof=0.4, dims=MERLAO_PACO)
        nn_ = np.array([-t[1], t[0]]) * 1.2
        apoios.append((np.array([a - t * 0.4 - nn_, b + t * 0.4 - nn_, b + t * 0.4 + nn_, a - t * 0.4 + nn_]), lambda q, z_=zt - MERLAO_PACO["altura"]: z_))

    # Pátio: arcaria de arcos quebrados no térreo, galeria com colunas no andar de cima e telhado de
    # uma água desde a parede das alas (ameada) até ao beirado sobre o pátio (fotografias, MDS).
    ui0, ui1, vi0, vi1 = PACO_INTERIOR
    anel_int = np.array([puv(ui0, vi0), puv(ui0, vi1), puv(ui1, vi1), puv(ui1, vi0)])  # horário, como o pátio
    zc = float(np.percentile(cota(*pat.T), 50))
    beirado_g = float(np.percentile([medir(centro=p, raio=0.8, q=50) for p in desvio(densificar(pat, 2.0, True), 1.0, True)], 25))
    beirado_g = min(max(beirado_g, zc + 8.0), zc + 9.5)
    alto_g = float(np.percentile([medir(centro=p, raio=0.8, q=60) for p in desvio(densificar(anel_int, 2.0, True), -1.2, True)], 50))
    alto_g = min(max(alto_g, beirado_g + 2.5), beirado_g + 5.5)
    topo_int = max(alto_g + 3.0, z_ronda)
    # parede das alas sobre a galeria, com ameias
    for i in range(4):
        a, b = anel_int[i], anel_int[(i + 1) % 4]
        t = unit(b - a)
        m.caixa((a + b) / 2, t, np.linalg.norm(b - a) + 0.9, 0.9, alto_g - 1.0, topo_int - MERLAO_PACO["altura"], 0)
        ameias_ao_longo(m, np.array([a, b]), topo_int - MERLAO_PACO["altura"], False, 0, prof=0.4, dims=MERLAO_PACO)
        nn_ = np.array([-t[1], t[0]]) * 0.45
        apoios.append((np.array([a - t * 0.45 - nn_, b + t * 0.45 - nn_, b + t * 0.45 + nn_, a - t * 0.45 + nn_]), lambda q, z_=topo_int - MERLAO_PACO["altura"]: z_))
    # cantos do pátio casados com os cantos da parede interior
    pc = np.array([pat[int(np.argmin(np.hypot(*(pat - q).T)))] for q in anel_int]) if len(pat) >= 4 else anel_int
    ext_g = desvio(pc, -0.5, True)  # o beirado sai meio metro sobre o pátio
    capela_v = ((PACO_CORPOS["capela"][2] + PACO_CORPOS["capela"][3]) / 2)
    vv_ = lambda q: float((q - PACO_O) @ PACO_V)
    for i in range(4):
        j = (i + 1) % 4
        A0, A1, B0, B1 = ext_g[i], ext_g[j], anel_int[i], anel_int[j]
        ta = lambda v_: (vv_(A0) - v_) / (vv_(A0) - vv_(A1))
        tb = lambda v_: (vv_(B0) - v_) / (vv_(B0) - vv_(B1))
        if i == 2:  # lado da capela: o telhado da galeria interrompe-se no alpendre
            cortes = [((0, 0), (ta(capela_v + 3.6), tb(capela_v + 3.6))), ((ta(capela_v - 3.6), tb(capela_v - 3.6)), (1, 1))]
        else:
            cortes = [((0, 0), (1, 1))]
        for (sa0, sb0), (sa1, sb1) in cortes:
            a0, a1 = A0 + (A1 - A0) * sa0, A0 + (A1 - A0) * sa1
            b0, b1 = B0 + (B1 - B0) * sb0, B0 + (B1 - B0) * sb1
            m.face([(*a0, beirado_g - 0.15), (*a1, beirado_g - 0.15), (*b1, alto_g), (*b0, alto_g)], 5)
            def z_gal(q, a0=a0, a1=a1, b0=b0, b1=b1):
                da = float(distancia(np.array([q[0]]), np.array([q[1]]), np.array([a0, a1]))[0][0])
                db = float(distancia(np.array([q[0]]), np.array([q[1]]), np.array([b0, b1]))[0][0])
                return beirado_g - 0.15 + (alto_g - beirado_g + 0.15) * da / max(da + db, 1e-6)
            apoios.append((np.array([a0, a1, b1, b0]), z_gal))
    # Claustro (fotografia do pátio): no térreo, arcaria de arcos quebrados sobre pilares, aberta para
    # uma quadra coberta; no andar nobre, galeria aberta com colunas sobre um peitoril, sob o telhado de
    # uma água. A parede do fundo das duas galerias fica 2,5 m para dentro, com portas e janelas.
    FUNDO = 2.5
    z1 = zc + 5.0  # teto da quadra térrea
    z2 = zc + 5.4  # chão da galeria de cima
    zn = zc + 1.6  # nascença dos arcos (pilares baixos na V09)
    fundo = desvio(pc, FUNDO, True)
    z_fundo = []
    for i in range(4):
        j = (i + 1) % 4
        D = np.linalg.norm((ext_g[i] + ext_g[j]) / 2 - (anel_int[i] + anel_int[j]) / 2)
        z_fundo.append(beirado_g - 0.15 + (alto_g - beirado_g + 0.15) * (FUNDO + 0.5) / max(D, FUNDO + 1.0))
    for i in range(4):
        j = (i + 1) % 4
        a, c = pc[i], pc[j]
        L = np.linalg.norm(c - a)
        t = unit(c - a)
        n_ = np.array([t[1], -t[0]])  # para o pátio
        fa, fc_ = fundo[i], fundo[j]
        zf = z_fundo[i]
        # parede do fundo, chão e teto das galerias
        # volta 2 (L15/G14): na quadra térrea o fundo, o teto e as paredes ficam na penumbra da foto 097 (#2a2622)
        m.face([(*fa, z0), (*fc_, z0), (*fc_, z1), (*fa, z1)], 10)
        m.face([(*fa, z1), (*fc_, z1), (*fc_, zf), (*fa, zf)], 0)
        m.face([(*a, z2), (*c, z2), (*fc_, z2), (*fa, z2)], 0)
        m.face([(*fa, z1), (*fc_, z1), (*c, z1), (*a, z1)], 10)
        m.face([(*a, zc + 0.02), (*c, zc + 0.02), (*fc_, zc + 0.02), (*fa, zc + 0.02)][::-1], 0)  # fora do chão (técnico)
        # arcaria térrea: pilares e tímpanos com o recorte dos arcos quebrados. G14 (volta 1): passo de
        # c. 3,1 m medido na V09 (raio contra o plano da face nascente), pilares baixos sobre um
        # embasamento corrido, que se interrompe no tramo do meio (no da capela, na face nascente).
        k = max(1, int(round(L / 3.1)))
        passo = L / k
        pil = 0.7
        mid = k // 2
        if i == 2:
            mid = int(np.argmin([abs(vv_(a + (c - a) * ((b_ + 0.5) / k)) - capela_v) for b_ in range(k)]))
        for s_ in np.arange(k + 1) / k:
            q = a + (c - a) * s_
            m.caixa(q, t, pil, 0.8, zc - 0.3, z1, 0)
        for b_ in range(k):
            q0 = a + t * (b_ * passo + pil / 2)
            q1 = a + t * ((b_ + 1) * passo - pil / 2)
            w = np.linalg.norm(q1 - q0)
            curva = []
            for kk in range(13):  # arco quebrado: cada metade com centro no arranque oposto
                if kk <= 6:
                    ang = math.radians(60) * kk / 6
                    x, zz = w - w * math.cos(ang), w * math.sin(ang)
                else:
                    ang = math.radians(60) * (12 - kk) / 6
                    x, zz = w * math.cos(ang), w * math.sin(ang)
                curva.append((x, zz))
            curva.sort(key=lambda p_: p_[0])
            for dn_, sg in ((0.4, 1), (-0.4, -1)):  # face para o pátio e face para a quadra
                poly = [(*(q0 + n_ * dn_ + t * x), zn + min(zz, z1 - zn - 0.25)) for x, zz in curva]
                poly += [(*(q1 + n_ * dn_), z1), (*(q0 + n_ * dn_), z1)]
                m.face(poly if sg > 0 else poly[::-1], 0)
            for kk in range(len(curva) - 1):  # intradorso do arco
                (x0_, z0_), (x1_, z1_) = curva[kk], curva[kk + 1]
                za_, zb_ = zn + min(z0_, z1 - zn - 0.25), zn + min(z1_, z1 - zn - 0.25)
                m.face([(*(q0 + t * x0_ + n_ * 0.4), za_), (*(q0 + t * x1_ + n_ * 0.4), zb_),
                        (*(q0 + t * x1_ - n_ * 0.4), zb_), (*(q0 + t * x0_ - n_ * 0.4), za_)], 3)
            # moldura clara do arco na face do pátio (aduelas de cantaria, 097) e embasamento
            aduelas(m, (q0 + q1) / 2 + n_ * 0.4, t, n_, w, zc + 0.6, zn - zc - 0.6, 3, quebrado=True, esp=0.32, saliencia=0.05)
            if b_ != mid:
                m.caixa((q0 + q1) / 2, t, w, 0.8, zc, zc + 0.6, 0)
            # fundo da quadra: vãos escuros pequenos (G14: sem portas vermelhas opacas nos arcos)
            qm = fa + (fc_ - fa) * ((b_ + 0.5) / k)
            if b_ == 3 and i == 2:  # volta 2 (L15): uma só porta de madeira, no 4.º arco da face da V09 (097)
                m.caixa(qm + n_ * 0.03, t, 1.1, 0.05, zc, zc + 2.3, 4)
            # janelas da galeria de cima. Volta 3 (L22): na penumbra da galeria (fundo de pedra clara em sombra), não pretas
            m.caixa(qm + n_ * 0.03, t, 1.0, 0.05, z2 + 1.0, z2 + 2.6, 11)
        m.caixa((a + c) / 2, t, L + 0.8, 0.9, z1, z2, 3)  # cornija entre os dois pisos
        # galeria de cima: peitoril, colunas com base e capitel, e trave de madeira no beirado
        m.caixa((a + c) / 2 + n_ * 0.2, t, L, 0.35, z2, z2 + 0.9, 0)
        ku = max(2, int(round(L / 2.4)))
        for s_ in np.arange(ku + 1) / ku:
            q = a + (c - a) * s_ + n_ * 0.2
            m.caixa(q, t, 0.36, 0.36, z2 + 0.9, z2 + 1.1, 3)
            m.prisma([q + 0.13 * np.array([math.cos(a_), math.sin(a_)]) for a_ in np.linspace(0, 2 * math.pi, 8, endpoint=False)],
                     z2 + 1.1, beirado_g - 0.55, 3)
            # capitel (volta 2, L15): colarinho, equino que alarga e ábaco quadrado, como nas colunas da galeria em 097
            m.prisma([q + 0.16 * np.array([math.cos(a_), math.sin(a_)]) for a_ in np.linspace(0, 2 * math.pi, 8, endpoint=False)],
                     beirado_g - 0.8, beirado_g - 0.74, 3)
            m.prisma([q + 0.2 * np.array([math.cos(a_), math.sin(a_)]) for a_ in np.linspace(0, 2 * math.pi, 8, endpoint=False)],
                     beirado_g - 0.74, beirado_g - 0.55, 3)
            m.caixa(q, t, 0.5, 0.5, beirado_g - 0.55, beirado_g - 0.35, 3)
        m.caixa((a + c) / 2 + n_ * 0.2, t, L + 0.4, 0.3, beirado_g - 0.35, beirado_g - 0.12, 4)

    # Capela (ala nascente): na galeria, diante do portal românico da capela, um alpendre de duas águas
    # com a armação de madeira em arco quebrado virada ao pátio (fotografia do pátio).
    vc = capela_v
    lw = 3.6  # meia largura do alpendre ao longo da galeria
    u_beir = float(np.median([(q - PACO_O) @ PACO_U for q in pat if abs((q - PACO_O) @ PACO_V - vc) < 20 and (q - PACO_O) @ PACO_U > 30]))
    u_fr = u_beir - 0.6
    ap = alto_g + 2.2  # vértice do alpendre
    z_alp = lambda q: (lambda uu_, vv2: ap + (beirado_g - 0.3 + (alto_g - beirado_g + 0.3) * (uu_ - u_fr) / (ui1 - u_fr) - ap) * min(abs(vv2 - vc) / lw, 1.0))(
        float((q - PACO_O) @ PACO_U), float((q - PACO_O) @ PACO_V))
    apoios.append((np.array([puv(u_fr, vc - lw), puv(ui1, vc - lw), puv(ui1, vc + lw), puv(u_fr, vc + lw)]), z_alp))
    for sgn in (-1, 1):
        m.face([(*puv(u_fr, vc + sgn * lw), beirado_g - 0.3), (*puv(ui1, vc + sgn * lw), alto_g),
                (*puv(ui1, vc), ap), (*puv(u_fr, vc), ap)][:: (1 if sgn > 0 else -1)], 5)
    # empena aberta: frechais, arco quebrado e pendural em madeira
    dn = -PACO_U  # para o pátio
    def viga(p0, z0_, p1, z1_, e=0.28):
        d = np.array([*(p1 - p0), z1_ - z0_])
        L_ = np.linalg.norm(d)
        lado = np.cross(d / L_, [*dn, 0])
        lado = lado / max(np.linalg.norm(lado), 1e-9) * e / 2
        frente = np.array([*dn, 0]) * e / 2
        A, B = np.array([*p0, z0_]), np.array([*p1, z1_])
        cs = [A - lado - frente, A + lado - frente, A + lado + frente, A - lado + frente]
        ce = [B - lado - frente, B + lado - frente, B + lado + frente, B - lado + frente]
        for k in range(4):
            m.face([cs[k], cs[(k + 1) % 4], ce[(k + 1) % 4], ce[k]], 4)
    for uu in (u_fr + 0.1, u_fr + 1.6):
        e0, e1, top = puv(uu, vc - lw), puv(uu, vc + lw), puv(uu, vc)
        zp_ = beirado_g - 0.3 + (alto_g - beirado_g + 0.3) * (uu - u_fr) / (ui1 - u_fr) - 0.12  # pé no beirado (técnico)
        viga(e0, zp_, top, ap)
        viga(e1, zp_, top, ap)
    # arco quebrado de madeira desde o topo das colunas até perto do vértice
    uu = u_fr + 0.4
    base_z = zc + 5.4 + 1.2
    hw = lw - 0.7
    rr = hw * 1.6
    for sgn in (-1, 1):
        cx = -sgn * (rr - hw)  # centro do arco do lado oposto
        ang1 = math.acos((rr - hw) / rr)
        prev = None
        for k in range(8):
            a_ = ang1 * k / 7
            x = cx + sgn * rr * math.cos(a_)
            z = base_z + rr * math.sin(a_)
            cur = (puv(uu, vc + x), z)
            if prev:
                viga(prev[0], prev[1], cur[0], cur[1], 0.24)
            prev = cur
    ztop_arco = base_z + rr * math.sin(math.acos((rr - hw) / rr))
    viga(puv(uu, vc), ztop_arco, puv(uu, vc), ap - 0.2, 0.22)  # pendural
    for sgn in (-1, 1):
        viga(puv(uu, vc + sgn * hw), zc + 5.4, puv(uu, vc + sgn * hw), base_z, 0.3)  # pés do arco
    # parede do fundo da galeria sob o alpendre, em empena, e o portal da capela nela
    u_fundo = float(np.median([(q - PACO_O) @ PACO_U for q in fundo if (q - PACO_O) @ PACO_U > 30]))
    zf = z_fundo[2]
    m.face([(*puv(u_fundo - 0.02, vc - lw), zf - 0.2), (*puv(u_fundo - 0.02, vc + lw), zf - 0.2), (*puv(u_fundo - 0.02, vc), ap - 0.1)], 0)
    pp = puv(u_fundo, vc)
    for k, (lg, mt) in enumerate(((3.4, 3), (2.7, 0), (2.1, 3), (1.5, 2))):
        arco(m, pp + dn * (0.02 + 0.02 * k), PACO_V, dn, lg, zc + 5.4, 2.4 - 0.1 * k, 0.1, mt)

    # Chaminés: picos do MDS que sobressaem mais de 4 m de uma abertura morfológica com um disco de
    # 1 m (o disco não cabe numa chaminé, mas cabe nas águas do telhado, pelo que os vértices das
    # pirâmides e as cumeeiras não contam). Fora do edifício, a grelha é preenchida com o valor do
    # telhado mais próximo, para que o parapeito e as ameias não pareçam altos ao lado do chão.
    # Revisto a 16 nov. contra a foto aérea de sul: 38 chaminés, nenhuma nos vértices das pirâmides.
    X, Y = np.meshgrid(LXS, LXS)
    corpo = Caminho(ext).contains_points(np.stack([X.ravel(), Y.ravel()], 1)).reshape(X.shape)
    corpo &= ~Caminho(pat).contains_points(np.stack([X.ravel(), Y.ravel()], 1)).reshape(X.shape)
    edif = ((MDS - MDT) > 8) & ndi.binary_dilation(corpo, iterations=3)
    _, (ir, ic) = ndi.distance_transform_edt(~ndi.binary_erosion(edif, iterations=2), return_indices=True)
    cheio = MDS[ir, ic]
    yy, xx = np.mgrid[-2:3, -2:3]
    saliencia = MDS - ndi.grey_opening(cheio, footprint=np.hypot(xx, yy) <= 2.01)
    pico = (saliencia == ndi.maximum_filter(saliencia, size=3)) & (saliencia > 4.0) & edif
    chamines = [(np.array([LXS[c_], LXS[r_]]), float(MDS[r_, c_])) for r_, c_ in zip(*np.nonzero(pico))]
    mc = Malha()
    CHAMINES_SEM_APOIO, CHAMINES_RECUADAS = [], []
    roda_c = lambda p, r: [p + r * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
    for p, topo_c in chamines:
        # fotografias aéreas: fustes cilíndricos de tijolo, com c. 0,9 m de diâmetro, que nascem do
        # telhado logo atrás do parapeito; no topo, um capelo curto de granito, pouco mais largo do
        # que o fuste, de remate boleado. O topo medido no MDS fica no alto do capelo.
        # nasce 0,3 m abaixo da superfície que a recebe (água do telhado, caminho de ronda ou topo de uma
        # parede entre corpos): antes nascia 2 m abaixo do MDS, solta dentro de volumes ocos (técnico)
        z0c = None
        k_ = int(np.argmin(np.hypot(*(lin - p).T)))
        d_ = float(np.hypot(*(lin[k_] - p)))
        if d_ < ESP + PAR + 0.45 or not dentro(p[0], p[1], ext):
            # chaminé em cima do muro da fachada (o pico do MDS cai no paramento): passa para o caminho de
            # ronda, atrás do parapeito, como em 094 (antes pendia meio fuste fora do muro, à frente das ameias)
            if d_ < PAR + 0.5 or not dentro(p[0], p[1], ext):
                p = lin[k_] + unit(inn[k_] - lin[k_]) * (PAR + 0.5)
                CHAMINES_RECUADAS.append(tuple(np.round(p, 1)))
            z0c = float(caminho[k_]) - 0.3
        for pl_, zf_ in apoios if z0c is None else []:
            if dentro(p[0], p[1], pl_):
                z0c = max(z0c or -1e9, zf_(p) - 0.3)
        if z0c is None:  # entre a fachada e o corpo (vão oco por trás do parapeito): desce até ao chão
            z0c = z0
            CHAMINES_SEM_APOIO.append(tuple(np.round(p, 1)))
        rc = 0.5  # raio do capelo
        zc_ = topo_c - 0.42  # base do capelo
        mc.prisma(roda_c(p, 0.45), z0c, zc_, 0, topo=False)
        mc.prisma(roda_c(p, rc), zc_, zc_ + 0.26, 1, topo=False, fundo=True)
        prev = roda_c(p, rc)
        zp_ = zc_ + 0.26
        for k in range(1, 5):
            a_ = math.pi / 2 * k / 5
            cur = roda_c(p, rc * math.cos(a_))
            zk = zc_ + 0.26 + 0.16 * math.sin(a_)
            for i in range(16):
                j = (i + 1) % 16
                mc.face([(*prev[i], zp_), (*prev[j], zp_), (*cur[j], zk), (*cur[i], zk)], 1)
            prev, zp_ = cur, zk
        for i in range(16):
            mc.face([(*prev[i], zp_), (*prev[(i + 1) % 16], zp_), (*p, topo_c)], 1)
    # Guaritas cónicas (foto aérea de sul e MDS, 16 nov.): não estão nos cantos de fora da fachada,
    # mas nos cunhais dos quatro corpos de canto que saem para fora das alas (a poente e a nascente).
    for uu, vv in ((0.9, 14.2), (-1.7, 48.9), (61.4, 14.2), (60.9, 49.8)):
        q0 = puv(uu, vv)
        k_ = int(np.argmin(np.hypot(*(lin - q0).T)))
        zg = float(zm[k_])
        cc = q0 + unit(np.array(lin.mean(0)) - q0) * 0.9
        circ = [cc + 0.95 * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
        # 094: corpo curto de pedra sobre um cone invertido de mísulas, no alto do cunhal (volta 1)
        mc.prisma(circ, zg - 0.9, zg + 1.6, 1)  # corpo de granito claro (094)
        base_ = [cc + 0.55 * (q_ - cc) / 0.95 for q_ in circ]
        for i in range(12):
            j = (i + 1) % 12
            mc.face([(*base_[i], zg - 2.2), (*base_[j], zg - 2.2), (*circ[j], zg - 0.9), (*circ[i], zg - 0.9)], 1)
        mc.face([(*q_, zg - 2.2) for q_ in base_][::-1], 1)
        for i in range(12):
            mc.face([(*circ[i], zg + 1.6), (*circ[(i + 1) % 12], zg + 1.6), (*cc, zg + 4.0)], 3)
    mc.objeto("Paco_Chamines", "paco", ["tijolo_chamine", "cantaria", "pedra_paco", "telha_cone"], GRUPOS["Paco"], uv=None)  # cones de telha nova, alaranjada (foto aérea)
    med["chamines"] = len(chamines)
    med["chamines_sem_apoio"] = CHAMINES_SEM_APOIO
    med["chamines_no_caminho_de_ronda"] = len(CHAMINES_RECUADAS)
    med["guaritas"] = 4
    med["cumeeiras"] = float(max(corpos.values()))
    med["galeria"] = {"beirado": beirado_g + ZREF, "encontro": alto_g + ZREF, "chao_patio": zc + ZREF}

    # Janelas das fachadas exteriores (fotografias): janelas de cruz com moldura de cantaria em dois
    # andares e frestas pequenas em baixo. A fachada SSO tem a sua própria composição (abaixo).
    def tira(q, t, n_, s0, s1, z0, z1, d, mat):
        m.face([(*(q + t * s0 + n_ * d), z0), (*(q + t * s1 + n_ * d), z0), (*(q + t * s1 + n_ * d), z1), (*(q + t * s0 + n_ * d), z1)], mat)

    def janela_cruz(q, t, n_, zz, lj, hj, fundo=2, cruz=True):
        tira(q, t, n_, -lj / 2 - 0.18, lj / 2 + 0.18, zz - 0.18, zz + hj + 0.18, 0.03, 3)  # moldura
        tira(q, t, n_, -lj / 2, lj / 2, zz, zz + hj, 0.05, fundo)
        if cruz:  # mainel e travessa de cantaria (janela de cruz)
            m.caixa(q + n_ * 0.08, t, 0.14, 0.06, zz, zz + hj, 3)
            m.caixa(q + n_ * 0.08, t, lj, 0.06, zz + hj * 0.62, zz + hj * 0.62 + 0.14, 3)
        m.caixa(q + n_ * 0.12, t, lj + 0.5, 0.14, zz - 0.3, zz - 0.18, 3)  # peitoril saliente

    def fachada_sso(a, c, t, n_, L, janela_cruz, tira):
        """Fachada SSO (revisão do perito, 16 nov.; foto do Tiago eca77b0f): três corpos, os dos cantos mais
        altos; janelas de cruz 3 + 5 + 3 no andar nobre e em cima (as 5 do meio mais pequenas, por cima), frestas
        no piso térreo, duas janelas grandes gradeadas nos corpos dos cantos e a porta de volta perfeita ao
        centro, sobre um patamar de pedra."""
        ss = np.linspace(0, 1, 61)
        ki = [int(np.argmin(np.hypot(*(lin - (a + (c - a) * f)).T))) for f in ss]
        tp, ch = topo[ki], chao[ki]
        zcc = float(np.median(ch))
        zc_meio = float(np.median(tp[25:36]))
        alto = tp > zc_meio + 1.0
        # limites dos corpos dos cantos: onde acaba a parte mais alta a contar de cada ponta (senão 27 % e 73 %)
        e_ = next((ss[j] for j in range(30) if not alto[j]), 0.27) if alto[0] else 0.27
        d_ = next((ss[60 - j] for j in range(30) if not alto[60 - j]), 0.73) if alto[60] else 0.73
        e_, d_ = float(np.clip(e_, 0.18, 0.34)), float(np.clip(d_, 0.66, 0.82))
        h = zc_meio - zcc
        P_ = lambda f: a + (c - a) * f
        zt_em = lambda f: float(topo[int(np.argmin(np.hypot(*(lin - P_(f)).T)))])
        corpo_e = [e_ * (k + 0.5) / 3 for k in range(3)]
        corpo_d = [d_ + (1 - d_) * (k + 0.5) / 3 for k in range(3)]
        meio = [e_ + (d_ - e_) * (k + 0.5) / 5 for k in range(5)]
        n_jan = 0
        for f in corpo_e + meio + corpo_d:  # andar nobre
            janela_cruz(P_(f), t, n_, zcc + 0.44 * h, 1.2, 1.8, fundo=6)
            n_jan += 1
        for f in corpo_e + corpo_d:  # andar de cima dos corpos dos cantos
            zz = zcc + 0.75 * h
            if zz + 1.8 < zt_em(f) - 1.4:
                janela_cruz(P_(f), t, n_, zz, 1.2, 1.8, fundo=6)
                n_jan += 1
        for f in meio:  # janelas pequenas do corpo do meio, por cima do andar nobre
            janela_cruz(P_(f), t, n_, zcc + 0.64 * h, 1.0, 0.8, fundo=6, cruz=False)
            n_jan += 1
        # frestas do piso térreo, no corpo do meio, deixando a porta
        fr = [f for f in np.linspace(e_ + 0.03, d_ - 0.03, 12) if abs(f - 0.5) > 0.04]
        for f in fr:
            tira(P_(f), t, n_, -0.18, 0.18, zcc + 0.22 * h, zcc + 0.22 * h + 0.65, 0.04, 2)
        # janelas grandes gradeadas (6 barras verticais e 3 horizontais), uma em cada corpo dos cantos
        for f in (e_ * 0.5, d_ + (1 - d_) * 0.5):
            q = P_(f)
            z0 = max(zcc + 0.10 * h, float(cota(*(q + n_ * 1.0))) + 1.2)
            tira(q, t, n_, -1.0, 1.0, z0 - 0.2, z0 + 2.2, 0.03, 3)
            tira(q, t, n_, -0.8, 0.8, z0, z0 + 2.0, 0.05, 6)
            for k in range(6):
                s_ = -0.8 + 1.6 * (k + 0.5) / 6
                barra(m, (*(q + t * s_ + n_ * 0.1), z0), (*(q + t * s_ + n_ * 0.1), z0 + 2.0), 0.015, 7)
            for k in range(3):
                z_ = z0 + 2.0 * (k + 1) / 4
                barra(m, (*(q - t * 0.8 + n_ * 0.12), z_), (*(q + t * 0.8 + n_ * 0.12), z_), 0.015, 7)
        # porta de volta perfeita ao centro, sobre um patamar de pedra com três degraus à frente
        q = P_(0.5)
        zg = float(cota(*(q + n_ * 2.5)))
        sole = zg + 1.0
        m.caixa(q + n_ * 1.0, t, 3.0, 2.0, zg - 0.5, sole, 3)
        for k in range(3):
            m.caixa(q + n_ * (2.17 + 0.34 * k), t, 2.4, 0.34, zg - 0.5, sole - 0.25 * (k + 1), 3)
        arco(m, q, t, n_, 1.9, sole, 1.65, 0.1, 3)  # moldura de cantaria
        arco(m, q + n_ * 0.03, t, n_, 1.4, sole, 1.9, 0.1, 8)  # folha de madeira dourada
        med["fachada_sso"] = {"comprimento": round(float(L), 1), "corpos": [round(e_, 2), round(d_, 2)], "janelas": n_jan,
                              "frestas": len(fr), "gradeadas": 2, "porta_soleira": round(sole + ZREF, 2)}

    pm_ = puv(PACO_CORPOS["ala_poente"][0], (PACO_CORPOS["ala_poente"][2] + PACO_CORPOS["ala_poente"][3]) / 2)
    sso_dir = np.array([-0.383, -0.924])
    cand = [i for i in range(len(ext)) if np.linalg.norm(ext[(i + 1) % len(ext)] - ext[i]) > 30]
    i_sso = max(cand, key=lambda i: np.array([unit(ext[(i + 1) % len(ext)] - ext[i])[1], -unit(ext[(i + 1) % len(ext)] - ext[i])[0]]) @ sso_dir)
    for i in range(len(ext)):
        a, c = ext[i], ext[(i + 1) % len(ext)]
        L = np.linalg.norm(c - a)
        if L < 6:
            continue
        t = unit(c - a)
        n_ = np.array([t[1], -t[0]])
        if i == i_sso:
            fachada_sso(a, c, t, n_, L, janela_cruz, tira)
            continue
        k = int((L - 3) // 4.6)
        # fachada principal (ONO): a fiada de baixo vai nas posições da foto 094 (abaixo), não a espaçamento igual
        principal = abs(float(((a + c) / 2 - pm_) @ PACO_U)) < 3.0
        zcc = float(np.median(chao[[int(np.argmin(np.hypot(*(lin - q).T))) for q in (a, c)]]))
        zt = float(np.median(topo[[int(np.argmin(np.hypot(*(lin - q).T))) for q in (a, (a + c) / 2, c)]]))
        h = zt - zcc
        ss_ = np.linspace(0, 1, k + 2)[1:-1] if k > 0 else []
        if principal:  # volta 2 (L06/G13): as 6 + 6 janelas nos eixos da foto 094 (retroprojetados na câmara da V08)
            ss_ = [float((np.array(Q_) - a) @ t / L) for Q_ in JANELAS_094
                   if 0.02 < float((np.array(Q_) - a) @ t / L) < 0.98 and abs(float((np.array(Q_) - a) @ n_)) < 2.0]
        for s in ss_:
            q = a + (c - a) * s
            for zz, lj, hj in ((zcc + h * 0.6, 1.3, 2.0), (zcc + h * 0.33, 1.1, 1.6), (zcc + h * 0.12, 0.45, 0.65)):
                if zz + hj > zt - 1.5 or (principal and lj < 1.0):
                    continue
                m.face([(*(q - t * (lj / 2 + 0.18) + n_ * 0.03), zz - 0.18), (*(q + t * (lj / 2 + 0.18) + n_ * 0.03), zz - 0.18),
                        (*(q + t * (lj / 2 + 0.18) + n_ * 0.03), zz + hj + 0.18), (*(q - t * (lj / 2 + 0.18) + n_ * 0.03), zz + hj + 0.18)], 3)
                m.face([(*(q - t * lj / 2 + n_ * 0.05), zz), (*(q + t * lj / 2 + n_ * 0.05), zz),
                        (*(q + t * lj / 2 + n_ * 0.05), zz + hj), (*(q - t * lj / 2 + n_ * 0.05), zz + hj)], 9 if principal else 2)
                if lj > 1.0:  # mainel e travessa de cantaria (janela de cruz)
                    m.caixa(q + n_ * 0.08, t, 0.14, 0.06, zz, zz + hj, 3)
                    m.caixa(q + n_ * 0.08, t, lj, 0.06, zz + hj * 0.62, zz + hj * 0.62 + 0.14, 3)
                    m.caixa(q + n_ * 0.12, t, lj + 0.5, 0.14, zz - 0.3, zz - 0.18, 3)  # peitoril saliente
    # Porta principal: a meio da fachada poente, entre os dois cunhais (fotografias)
    pm = puv(PACO_CORPOS["ala_poente"][0], (PACO_CORPOS["ala_poente"][2] + PACO_CORPOS["ala_poente"][3]) / 2)
    n_ = -PACO_U
    sole = float(cota(*(pm + n_ * 1.5)))
    # G13: arco quebrado (094), com moldura de cantaria e o vão escuro
    arco_quebrado(m, pm + n_ * 0.03, PACO_V, n_, 3.0, sole, 1.7, 3)
    arco_quebrado(m, pm + n_ * 0.06, PACO_V, n_, 2.3, sole, 1.7, 2)
    med["porta_principal_soleira"] = sole + ZREF
    # Fiada de baixo da fachada principal (acabamento da volta 1, ponto de controlo, item 2): só os dez vãos pequenos
    # gradeados que a foto 094 mostra, retroprojetados na câmara congelada da V08 sobre o plano da fachada (distância à
    # porta ao longo da fachada; o topo do vão à altura do fecho da porta), com moldura e grade.
    for s_ in (15.1, 11.2, 7.8, 3.9, -2.35, -5.1, -9.7, -13.2, -15.6, -18.9):
        q0 = pm + PACO_V * s_
        _, qx_, qy_ = distancia(np.array([q0[0]]), np.array([q0[1]]), ext, True)
        q = np.array([qx_[0], qy_[0]])
        zz = sole + 3.5  # o topo do vão à altura do fecho da porta, como em 094
        tira(q, -PACO_V, n_, -0.25 - 0.16, 0.25 + 0.16, zz - 0.16, zz + 0.75 + 0.16, 0.03, 3)  # moldura
        tira(q, -PACO_V, n_, -0.25, 0.25, zz, zz + 0.75, 0.05, 2)  # vão escuro
        for b_ in (-0.12, 0.0, 0.12):  # grade de ferro
            m.caixa(q + n_ * 0.07 + PACO_V * b_, PACO_V, 0.03, 0.03, zz, zz + 0.75, 7)
    med["fachada_principal_vaos_baixos"] = 10
    m.objeto("Paco_Corpo", "paco", ["pedra_paco", "telha_paco", "sombra", "cantaria", "madeira_escura", "telha_galeria", "vidro_paco", "ferro_grade", "madeira_dourada", "vidro_losangos", "sombra_claustro", "fundo_galeria"], GRUPOS["Paco"], uv=3.0)
    MEDIDAS["paco"] = med
    return ext, pat


# ---------------------------------------------------------------- Igreja de São Miguel do Castelo


def igreja():
    """Planta e cumeeiras no LiDAR (células de classe edifício): nave e capela-mor mais baixa a
    nascente. Portal, fresta, cruz e porta lateral pelas fotografias."""
    import shapely
    from scipy import ndimage as ndi
    X, Y = np.meshgrid(LXS, LXS)
    c0 = P(-46.0, -71.0)
    q = (np.hypot(X - c0[0], Y - c0[1]) < 14) & (MDS - MDT > 1.5) & (CLS == 6)
    lab, k = ndi.label(q)
    q = lab == (np.argmax(ndi.sum(q, lab, range(1, k + 1))) + 1)
    r_ = np.array(shapely.MultiPoint(np.stack([X[q], Y[q]], 1)).minimum_rotated_rectangle.exterior.coords)[:4]
    e = [np.linalg.norm(r_[(i + 1) % 4] - r_[i]) for i in range(4)]
    i0 = int(np.argmax(e))
    a0, a1 = r_[i0], r_[(i0 + 1) % 4]
    u = unit(a1 - a0)
    v = np.array([-u[1], u[0]])
    if (r_.mean(0) - a0) @ v < 0:
        a0, a1 = a0 + (r_.mean(0) - a0) @ v * 2 * v, a1 + (r_.mean(0) - a0) @ v * 2 * v
    # a capela-mor é a ponta mais baixa: fica em a0 (u cresce para a fachada)
    A = np.stack([X[q], Y[q]], 1) - a0
    Lr = np.linalg.norm(a1 - a0)
    if np.percentile(MDS[q][A @ u < 3], 95) > np.percentile(MDS[q][A @ u > Lr - 3], 95):
        a0, a1 = a1, a0
        u = -u
        v = -v
    if (r_.mean(0) - a0) @ v < 0:
        v = -v
    L = np.linalg.norm(a1 - a0)
    W = e[(i0 + 1) % 4]
    print("  igreja: planta", round(L, 1), "x", round(W, 1))
    p = lambda uu, vv, z: (*(a0 + u * uu + v * vv), z)
    A = np.stack([X[q], Y[q]], 1) - a0
    au, av, zz = A @ u, A @ v, MDS[q]

    def faixa(u0, u1, v0, v1, qq=90):
        s = (au >= u0) & (au < u1) & (av >= v0) & (av < v1)
        return float(np.percentile(zz[s], qq)) if s.sum() > 2 else float("nan")

    # capela-mor: onde o cume é mais baixo, do lado nascente
    perf = np.array([faixa(s, s + 1, 0, W, 98) for s in np.arange(0, L - 1, 1.0)])
    alta = np.nanmax(perf)
    cm = float(np.argmax(perf > alta - 0.8))  # comprimento da capela-mor
    chao = float(np.percentile(MDT[q], 10))
    z0 = chao - 1.0
    m = Malha()  # 0 pedra, 1 telha, 2 sombra, 3 cantaria, 4 madeira
    res = {}
    for nome, (u0, u1, v0, v1) in (("nave", (cm, L - 0.2, 0.35, W - 0.35)), ("capela_mor", (0.2, cm + 0.3, 1.6, W - 1.6))):
        cume = faixa(u0 + 0.5, u1 - 0.5, (v0 + v1) / 2 - 0.8, (v0 + v1) / 2 + 0.8, 95)
        beiral = min(faixa(u0 + 0.5, u1 - 0.5, v0, v0 + 0.8, 50), faixa(u0 + 0.5, u1 - 0.5, v1 - 0.8, v1, 50))
        if math.isnan(beiral) or beiral > cume - 1.0:
            beiral = cume - 0.32 * (v1 - v0)  # pendente de c. 33 %
        vm = (v0 + v1) / 2
        ins = 0.25  # o beirado sai um pouco das paredes
        m.prisma([np.array(p(u0, v0 + ins, 0)[:2]), np.array(p(u1, v0 + ins, 0)[:2]), np.array(p(u1, v1 - ins, 0)[:2]), np.array(p(u0, v1 - ins, 0)[:2])], z0, beiral, 0, topo=False)
        m.face([p(u0, v0, beiral), p(u1, v0, beiral), p(u1, vm, cume), p(u0, vm, cume)], 1)
        m.face([p(u0, vm, cume), p(u1, vm, cume), p(u1, v1, beiral), p(u0, v1, beiral)], 1)
        for uu in (u0, u1):  # empenas
            m.face([p(uu, v0 + ins, beiral), p(uu, v1 - ins, beiral), p(uu, vm, cume)], 0)
        res[nome] = {"cumeeira": cume + ZREF, "beirado": beiral + ZREF, "comprimento": u1 - u0, "largura": v1 - v0}
    # fachada poente (fotografias): portal românico de três arquivoltas sobre colunelos, com a porta
    # verde, fresta na empena e cruz no vértice; contrafortes nos cunhais; escadaria do adro.
    nf = u
    fc = a0 + u * (L - 0.2) + v * (W / 2)

    def anel_arco(centro, r0, r1, z_nasc, d0, d1, mat, t=None, n=None):
        """Arquivolta: meia coroa circular saliente da fachada, entre d0 e d1 à frente dela."""
        t = v if t is None else t
        n = nf if n is None else n
        ks = 12
        for k in range(ks):
            a1_, a2_ = math.pi * k / ks, math.pi * (k + 1) / ks
            q = lambda r, a, d: (*(centro + t * r * math.cos(a) + n * d), z_nasc + r * math.sin(a))
            m.face([q(r0, a1_, d1), q(r0, a2_, d1), q(r1, a2_, d1), q(r1, a1_, d1)], mat)  # face da frente
            m.face([q(r0, a2_, d0), q(r0, a1_, d0), q(r0, a1_, d1), q(r0, a2_, d1)], mat)  # intradorso
            m.face([q(r1, a1_, d0), q(r1, a2_, d0), q(r1, a2_, d1), q(r1, a1_, d1)], mat)
        for a_ in (0, math.pi):
            m.face([q(r0, a_, d0), q(r1, a_, d0), q(r1, a_, d1), q(r0, a_, d1)], mat)

    # G15 (volta 2, revisão 1): o portal fica dois degraus de lajes (0,2 m cada) acima do adro, como na 088; a soleira
    # sobe 0,4 m e o portal todo com ela
    cs = chao + 0.4  # soleira do portal
    zn = cs + 2.5  # nascença dos arcos
    vao = 0.85  # meia largura da porta
    m.caixa(fc + nf * 0.25, v, 2 * vao + 2.4, 0.5, zn + vao + 1.0, zn + vao + 1.2, 3)  # cornija sobre o portal
    for k in range(3):  # as arquivoltas maiores ficam mais à frente (portal em degraus)
        r0 = vao + 0.32 * k
        d = 0.2 + 0.1 * k
        anel_arco(fc, r0, r0 + 0.3, zn, d - 0.12, d + 0.02, 3)
        for sgn in (-1, 1):  # colunelos com capitel
            cc = fc + v * sgn * (r0 + 0.15) + nf * (d - 0.05)
            m.prisma([cc + 0.11 * np.array([math.cos(a_), math.sin(a_)]) for a_ in np.linspace(0, 2 * math.pi, 8, endpoint=False)], cs, zn - 0.25, 3)
            m.caixa(cc, v, 0.32, 0.3, zn - 0.25, zn, 3)
    arco(m, fc, v, nf, 2 * vao, cs, zn - cs, 0.1, 2)  # fundo do vão
    arco(m, fc + nf * 0.02, v, nf, 2 * vao - 0.06, cs, zn - cs - 0.03, 0.1, 3)  # tímpano liso, de cantaria
    m.caixa(fc + nf * 0.05, v, 2 * vao - 0.12, 0.04, cs, zn - 0.05, 4)  # porta verde, retangular, sob o tímpano
    m.caixa(fc + nf * 0.07, v, 0.04, 0.03, cs + 0.05, zn - 0.15, 3)  # junta das duas folhas
    for k, (prof_, larg_) in enumerate(((1.25, 3.8), (1.75, 4.4))):  # escadaria de lajes: patamar e um degrau
        m.caixa(fc + nf * (prof_ / 2), v, larg_, prof_, chao - 0.6, cs - 0.2 * k, 0)
    for sgn in (-1, 1):  # penedos a ladear o adro, fora do monumento (088)
        penedo(m, fc + v * sgn * (W / 2 + 2.6) + nf * 2.2, 1.5, 1.1, 1.3, 90 + sgn, 0.4 * sgn, 6)
    for sgn in (-1, 1):  # duas mísulas em bola de cada lado do portal, à altura das impostas
        cc = fc + v * sgn * (vao + 1.45) + nf * 0.2
        m.prisma([cc + 0.17 * np.array([math.cos(a_), math.sin(a_)]) for a_ in np.linspace(0, 2 * math.pi, 10, endpoint=False)], zn + 0.15, zn + 0.5, 3)
    m.caixa(fc + nf * 0.04, v, 0.18, 0.05, chao + 5.0, chao + 6.0, 2)  # fresta da empena
    ct = res["nave"]["cumeeira"] - ZREF
    for (pc_, zc_) in ((fc + nf * 0.1, ct), (a0 + u * 0.2 + v * (W / 2) - nf * 0.1, res["capela_mor"]["cumeeira"] - ZREF)):
        # cruzes das empenas, numa só peça (técnico: o braço solto contava como peça a flutuar); mesmas medidas
        # volta 2 (revisão 1, G15): cruz de c. 0,6 m, metade da anterior, com as pontas alargadas em trevo (088)
        perf = [(-0.05, -0.05), (0.05, -0.05), (0.05, 0.22), (0.12, 0.19), (0.17, 0.25), (0.17, 0.33), (0.12, 0.39),
                (0.05, 0.36), (0.05, 0.47), (0.09, 0.53), (0.0, 0.6), (-0.09, 0.53), (-0.05, 0.47), (-0.05, 0.36),
                (-0.12, 0.39), (-0.17, 0.33), (-0.17, 0.25), (-0.12, 0.19), (-0.05, 0.22)]
        w_ = np.array([-v[1], v[0]]) * 0.08
        fr = [(*(pc_ + v * a_ + w_), zc_ + b_) for a_, b_ in perf]
        tr = [(*(pc_ + v * a_ - w_), zc_ + b_) for a_, b_ in perf]
        m.face(fr[::-1], 3)
        m.face(tr, 3)
        for k in range(len(perf)):
            j = (k + 1) % len(perf)
            m.face([fr[k], fr[j], tr[j], tr[k]], 3)
    bn = res["nave"]["beirado"] - ZREF
    for vv in (0.35, W - 0.35):  # contrafortes nos cunhais da fachada
        m.caixa(a0 + u * (L - 0.6) + v * (vv + (0.1 if vv < 1 else -0.1)), u, 0.9, 0.8, chao - 0.5, bn - 1.2, 0)
    for k in range(5):  # escadaria do adro: degraus largos e fundos, mais largos que a fachada (fotografia)
        zt = chao - 0.16 * k - 0.01
        if k and zt < float(cota(*(fc + nf * (0.45 + 1.1 * (k + 1))))) + 0.05:
            break  # o terreno do adro já cobre este degrau
        m.caixa(fc + nf * (0.45 + 0.55 * (k + 1)), v, W + 1.2 + 0.9 * k, 1.1 * (k + 1), chao - 1.2, zt, 0)
    # cachorrada sob os beirados da nave e da capela-mor, frestas altas nas paredes laterais
    for nome, (u0, u1, v0, v1) in (("nave", (cm, L - 0.2, 0.35, W - 0.35)), ("capela_mor", (0.2, cm + 0.3, 1.6, W - 1.6))):
        bz = res[nome]["beirado"] - ZREF
        for vv, sg in ((v0 + 0.25, -1), (v1 - 0.25, 1)):
            for uu in np.arange(u0 + 0.5, u1 - 0.3, 0.85):
                m.caixa(a0 + u * uu + v * (vv + sg * 0.18), u, 0.2, 0.36, bz - 0.42, bz - 0.12, 3)
            m.caixa(a0 + u * ((u0 + u1) / 2) + v * (vv + sg * 0.12), u, u1 - u0, 0.24, bz - 0.12, bz, 3)  # cornija
            for s_ in ((0.35, 0.7) if nome == "nave" else (0.5,)):
                m.caixa(a0 + u * (u0 + (u1 - u0) * s_) + v * (vv + sg * 0.03), u, 0.2, 0.05, bz - 2.6, bz - 1.4, 2)
    m.caixa(a0 + u * 0.15 + v * (W / 2), v, 0.18, 0.05, chao + 2.6, chao + 3.8, 2)  # fresta da cabeceira
    ls = a0 + u * (cm + (L - cm) * 0.55) + v * 0.6
    # porta lateral a sul (revisão do perito, 16 nov.; foto do Tiago 716c0436): verga reta, folha de tábuas
    # verde-escura, ombreiras e lintel de cantaria, tímpano liso e arco de descarga por cima
    ns = -v
    q2 = lambda s_, d_, z_: (*(ls + u * s_ + ns * d_), z_)
    m.face([q2(-0.55, 0.02, chao), q2(0.55, 0.02, chao), q2(0.55, 0.02, chao + 2.1), q2(-0.55, 0.02, chao + 2.1)], 5)
    for s_ in (-0.2, 0.0, 0.2):  # juntas das tábuas
        m.caixa(ls + u * s_ + ns * 0.025, u, 0.025, 0.01, chao + 0.03, chao + 2.07, 2)
    for sg in (-1, 1):  # ombreiras
        m.caixa(ls + u * sg * 0.63 + ns * 0.04, u, 0.16, 0.08, chao, chao + 2.1, 0)
    m.caixa(ls + ns * 0.04, u, 1.42, 0.08, chao + 2.1, chao + 2.28, 0)  # lintel
    arco(m, ls, u, ns, 1.5, chao + 2.28, 0.01, 0.1, 0)  # tímpano liso
    anel_arco(ls, 0.75, 0.95, chao + 2.28, 0.0, 0.06, 0, t=u, n=ns)  # arco de descarga (da pedra da parede)
    m.objeto("Igreja_Sao_Miguel", "igreja", ["pedra_igreja", "telha_velha", "sombra", "cantaria", "madeira_verde", "madeira_porta", "penedo"], GRUPOS["Igreja"], uv=3.0)
    res["portal_soleira"] = cs + ZREF
    res["chao"] = chao + ZREF
    MEDIDAS["igreja"] = res
    return np.array([a0, a0 + u * L, a0 + u * L + v * W, a0 + v * W])


# ---------------------------------------------------------------- estátua de D. Afonso Henriques


def estatua():
    """Pedestal de granito e figura de bronze: posição e altura total no LiDAR (o MDS sobe 5,5 m acima
    do chão); a divisão entre pedestal e figura e a forma da figura seguem as fotografias: o rei de
    pé sobre um rochedo de bronze, com cota de escamas até meia perna, cinto, mangas curtas e
    antebraços nus, elmo com nasal sobre a coifa, barba, manto largo pelas costas até aos pés, o
    escudo de amêndoa encostado ao lado esquerdo e a espada longa na mão direita, de ponta para cima,
    com a bainha a assentar na base. O pedestal é um tambor cilíndrico de silhares de granito sobre
    degraus (fotografia)."""
    chao = float(cota(*ESTATUA))
    topo = float(np.max(celulas(centro=ESTATUA, raio=0.8, sem_veg=False)))  # a nuvem classifica-a como vegetação
    alt = topo - chao
    m = Malha()  # pedestal: 0 pedra, 1 bronze
    c = ESTATUA
    # de lado para o Paço: o rei dá a sua esquerda à fachada poente (normal -PACO_U), por isso olha
    # para a direita de quem vem do Paço, para sul-sudoeste
    frente = np.array([PACO_U[1], -PACO_U[0]])
    lado = np.array([frente[1], -frente[0]])  # direita da figura
    # pedestal: dois degraus quadrados, tambor cilíndrico com base e cornija molduradas, plinto
    zp = chao + alt * 0.54  # topo do pedestal
    for (lg, z0_, z1_) in ((3.4, chao - 0.5, chao + 0.22), (2.7, chao + 0.22, chao + 0.44)):
        m.caixa(c, frente, lg, lg, z0_, z1_, 0)
    roda = lambda r, k=32: [c + r * (lado * math.cos(a_) + frente * math.sin(a_)) for a_ in np.linspace(0, 2 * math.pi, k, endpoint=False)]
    for (r, z0_, z1_) in ((1.0, chao + 0.44, chao + 0.7), (0.9, chao + 0.7, chao + 0.82), (0.82, chao + 0.82, zp - 0.42),
                          (0.9, zp - 0.42, zp - 0.3), (0.98, zp - 0.3, zp - 0.16), (0.88, zp - 0.16, zp)):
        m.prisma(anel_ccw(np.array(roda(r))), z0_, z1_, 0)
    m.caixa(c + frente * 0.84, lado, 0.7, 0.04, chao + 1.5, chao + 1.9, 0)  # lápide de granito da inscrição
    m.objeto("Estatua_Pedestal", "estatua", ["pedestal", "bronze"], GRUPOS["Estatua"], uv=3.0)
    # L13 (volta 2): a inscrição em letras de bronze sobre a lápide (foto 136): "A D. AFFONSO / HENRIQUES / A CIDADE DE /
    # GUIMARÃES / MDCCCLXXXVII"; uma face 2 cm à frente da lápide com a imagem do texto, mapeada de canto a canto
    mi = Malha()
    q_ = c + frente * 0.88
    mi.face([(*(q_ + lado * 0.33), chao + 1.52), (*(q_ - lado * 0.33), chao + 1.52), (*(q_ - lado * 0.33), chao + 1.88),
             (*(q_ + lado * 0.33), chao + 1.88)], 0, fixa=True)
    ob_i = mi.objeto("Estatua_Inscricao", "estatua", ["inscricao"], GRUPOS["Estatua"], uv=None)
    uvl = ob_i.data.uv_layers.new(name="UVMap")
    for li, (u_, v_) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
        uvl.data[li].uv = (u_, v_)

    f = Malha()  # figura: 0 bronze liso, 1 bronze em escamas
    hf = topo - zp
    s = hf / 2.3  # medidas da figura pensadas para 2,3 m, até à ponta da espada
    W = lambda x, y, z: (*(c + lado * x * s + frente * y * s), zp + z * s)

    def anel(z, w, d, cx=0.0, cy=0.0, k=16, a0=0.0, a1=2 * math.pi, dobra=0.0):
        fech = abs(a1 - a0 - 2 * math.pi) < 1e-6
        an = np.linspace(a0, a1, k, endpoint=not fech)
        return [(cx + w * math.cos(a) * (1 + dobra * math.sin(9 * a)), cy + d * math.sin(a) * (1 + dobra * math.sin(9 * a)), z) for a in an], fech

    def loft(secoes, mat, tampa=True, inverter=False):
        an = [anel(*sec) if isinstance(sec, tuple) else anel(**sec) for sec in secoes]
        for (A, fe), (B, _) in zip(an[:-1], an[1:]):
            nseg = len(A) if fe else len(A) - 1
            for i in range(nseg):
                j = (i + 1) % len(A)
                q = [W(*A[i]), W(*A[j]), W(*B[j]), W(*B[i])]
                f.face(q[::-1] if inverter else q, mat)
        if tampa and an[0][1]:
            f.face([W(*p) for p in an[0][0]][::-1], mat)
            f.face([W(*p) for p in an[-1][0]], mat)

    def membro(p0, p1, r0, r1, mat=0, k=10):
        a, b = np.array(p0, float), np.array(p1, float)
        d = unit(b - a)
        e1 = unit(np.cross(d, [0, 0, 1]) if abs(d[2]) < 0.95 else np.cross(d, [1, 0, 0]))
        e2 = np.cross(d, e1)
        A = [a + (e1 * math.cos(t) + e2 * math.sin(t)) * r0 for t in np.linspace(0, 2 * math.pi, k, endpoint=False)]
        B = [b + (e1 * math.cos(t) + e2 * math.sin(t)) * r1 for t in np.linspace(0, 2 * math.pi, k, endpoint=False)]
        for i in range(k):
            j = (i + 1) % k
            f.face([W(*A[i]), W(*A[j]), W(*B[j]), W(*B[i])], mat)
        f.face([W(*q) for q in A][::-1], mat)
        f.face([W(*q) for q in B], mat)

    def bola(p, r, mat=0):
        membro((p[0], p[1], p[2] - r), (p[0], p[1], p[2] + r), r * 0.7, r * 0.7, mat, 8)

    def caixa_f(cx, cy, z0, z1, wx, wy, mat=0):
        q = [(cx - wx / 2, cy - wy / 2), (cx + wx / 2, cy - wy / 2), (cx + wx / 2, cy + wy / 2), (cx - wx / 2, cy + wy / 2)]
        for i in range(4):
            a, b = q[i], q[(i + 1) % 4]
            f.face([W(*a, z0), W(*b, z0), W(*b, z1), W(*a, z1)], mat)
        f.face([W(*p, z1) for p in q], mat)
        f.face([W(*p, z0) for p in q][::-1], mat)

    # base de bronze com o rochedo atrás do pé esquerdo (fotografia de trás)
    caixa_f(0, 0, 0, 0.07, 0.95, 0.75)
    loft([(0.07, 0.2, 0.16, -0.18, -0.14, 7), (0.2, 0.15, 0.12, -0.17, -0.15, 7), (0.3, 0.06, 0.05, -0.15, -0.16, 7)], 0)
    # pernas com botas, o pé direito um pouco à frente
    for x, y0 in ((0.11, 0.06), (-0.11, -0.02)):
        membro((x, y0, 0.1), (x, y0 * 0.5, 0.42), 0.068, 0.075)
        loft([(0.07, 0.07, 0.12, x, y0 + 0.08, 10), (0.13, 0.06, 0.1, x, y0 + 0.06, 10)], 0)  # pé
    # orla da túnica e cota de escamas até meia perna, alargada em baixo
    loft([(0.36, 0.32, 0.25), (0.40, 0.32, 0.25)], 0, tampa=False)
    loft([(0.40, 0.31, 0.245), (0.62, 0.28, 0.21), (0.85, 0.245, 0.175), (0.99, 0.225, 0.158),
          (1.05, 0.228, 0.16), (1.25, 0.25, 0.172), (1.40, 0.27, 0.175), (1.50, 0.29, 0.168),
          (1.56, 0.25, 0.15), (1.62, 0.13, 0.11), (1.66, 0.085, 0.085)], 1)
    loft([(0.985, 0.235, 0.168), (1.04, 0.238, 0.17)], 0, tampa=False)  # cinto
    caixa_f(0.0, 0.17, 0.98, 1.05, 0.07, 0.03)  # fivela
    # cabeça: coifa, rosto, barba e bigode, elmo cónico com aro e nasal
    loft([(1.64, 0.088, 0.09), (1.70, 0.094, 0.1), (1.80, 0.098, 0.108), (1.86, 0.1, 0.11)], 0)
    loft([(1.62, 0.07, 0.05, 0, 0.06, 10), (1.70, 0.085, 0.06, 0, 0.065, 10), (1.75, 0.07, 0.04, 0, 0.075, 10)], 0)  # barba
    caixa_f(0, 0.105, 1.745, 1.76, 0.1, 0.02)  # bigode
    loft([(1.84, 0.108, 0.118), (1.875, 0.108, 0.118), (1.92, 0.095, 0.105), (1.97, 0.065, 0.072), (2.0, 0.03, 0.033), (2.02, 0.005, 0.005)], 0)
    caixa_f(0, 0.118, 1.74, 1.86, 0.025, 0.02)  # nasal
    # mangas curtas de escamas e antebraços nus
    for sg in (1, -1):
        membro((sg * 0.25, 0, 1.53), (sg * 0.32, 0.01, 1.36), 0.08, 0.072, 1)
    membro((0.32, 0.01, 1.36), (0.31, 0.06, 1.22), 0.06, 0.055)   # braço direito, até ao cotovelo
    membro((0.31, 0.06, 1.22), (-0.13, 0.25, 1.04), 0.05, 0.04)   # antebraço cruzado até à espada
    bola((-0.15, 0.255, 1.03), 0.055)                             # mão no punho
    membro((-0.32, 0.01, 1.36), (-0.34, 0.03, 1.15), 0.06, 0.055)  # braço esquerdo, junto ao escudo
    membro((-0.34, 0.03, 1.15), (-0.33, 0.12, 0.98), 0.05, 0.042)
    # espada longa, de ponta para cima, com a bainha apoiada na base (fotografias)
    sx_, sy_ = -0.17, 0.27
    membro((sx_, sy_, 0.07), (sx_, sy_, 0.95), 0.028, 0.03)          # bainha
    membro((sx_, sy_, 0.95), (sx_, sy_, 1.1), 0.02, 0.02)            # punho
    caixa_f(sx_, sy_, 1.1, 1.135, 0.34, 0.04)                        # guarda
    for sg in (1, -1):
        bola((sx_ + sg * 0.17, sy_, 1.15), 0.025)                   # remates enrolados da guarda
    f.face([W(sx_ - 0.035, sy_ - 0.008, 1.135), W(sx_ + 0.035, sy_ - 0.008, 1.135), W(sx_ + 0.03, sy_ - 0.008, 2.2), W(sx_, sy_ - 0.008, 2.3), W(sx_ - 0.03, sy_ - 0.008, 2.2)], 0)
    f.face([W(sx_ - 0.035, sy_ + 0.008, 1.135), W(sx_ + 0.035, sy_ + 0.008, 1.135), W(sx_ + 0.03, sy_ + 0.008, 2.2), W(sx_, sy_ + 0.008, 2.3), W(sx_ - 0.03, sy_ + 0.008, 2.2)][::-1], 0)
    # escudo de amêndoa, abaulado, encostado ao lado esquerdo e virado para a frente-esquerda
    nrm = unit(np.array([-0.55, 0.83]))
    tg = np.array([nrm[1], -nrm[0]])
    cs_ = np.array([-0.36, 0.1])
    linhas = []
    for zz in np.linspace(0.28, 1.42, 9):
        t = (zz - 0.28) / 1.14
        hw = 0.26 * min(1.0, t / 0.7) ** 0.75 if t < 1 else 0.26
        hw = max(hw, 0.004)
        fila = []
        for a in np.linspace(-1, 1, 7):
            b = 0.07 * (1 - a * a) + 0.03 * (1 - t)  # abaulado
            p = cs_ + tg * a * hw + nrm * b
            fila.append((p[0], p[1], zz + (0.04 * (1 - a * a) if zz > 1.4 else 0)))
        linhas.append(fila)
    for esp, inv in ((0.0, False), (-0.035, True)):
        for i in range(len(linhas) - 1):
            for j in range(6):
                q = [linhas[i][j], linhas[i][j + 1], linhas[i + 1][j + 1], linhas[i + 1][j]]
                q = [(x + nrm[0] * esp, y + nrm[1] * esp, z) for x, y, z in q]
                f.face([W(*p) for p in (q[::-1] if inv else q)], 0)
    bola((cs_[0] + nrm[0] * 0.1, cs_[1] + nrm[1] * 0.1, 0.95), 0.05)  # umbo
    # manto largo pelas costas, dos ombros até aos pés, com pregas e duas camadas
    secoes = [dict(z=1.57, w=0.31, d=0.19, k=37, a0=-0.25, a1=math.pi + 0.35, dobra=0.0),
              dict(z=1.25, w=0.36, d=0.25, k=37, a0=-0.35, a1=math.pi + 0.45, dobra=0.04),
              dict(z=0.75, w=0.41, d=0.31, k=37, a0=-0.4, a1=math.pi + 0.5, dobra=0.08),
              dict(z=0.2, w=0.45, d=0.36, k=37, a0=-0.45, a1=math.pi + 0.55, dobra=0.11),
              dict(z=0.09, w=0.47, d=0.38, k=37, a0=-0.45, a1=math.pi + 0.55, dobra=0.12)]
    for sec in secoes:  # o manto vai por trás: ângulos de 0 a π passam pelas costas (y negativo)
        sec["d"] = -sec["d"]
    loft(secoes, 0, tampa=False)
    loft([dict(sec, w=sec["w"] - 0.025, d=sec["d"] + 0.02) for sec in secoes], 0, tampa=False, inverter=True)
    f.objeto("Estatua_Afonso_Henriques", "estatua", ["bronze", "bronze_escamas"], GRUPOS["Estatua"], uv=0.6, liso=True)
    MEDIDAS["estatua"] = {"chao": chao + ZREF, "topo": topo + ZREF, "altura_total": alt, "pedestal": zp - chao}


def terreiro_estatua():
    """Terreiro lajeado, muro de suporte em U de silharia com capeamento e placas de bronze, e a escadaria de
    6 degraus para a praça (ver TERREIRO; o MDT já foi aplanado em aplanar_terreiro())."""
    import shapely
    m = Malha()  # 0 lajeado, 1 pedra, 2 cantaria, 3 bronze
    m.prisma(anel_ccw(TERREIRO), TERREIRO_Z - 0.3, TERREIRO_Z + 0.03, 0)
    for anel, zt in _degraus_estatua():
        m.prisma(anel_ccw(anel), PRACA_Z - 0.4, zt + 0.03, 0)
    t_ = shapely.Polygon(TERREIRO)
    linha = shapely.LineString(MURO_ESTATUA)
    lado = 1.0 if not linha.buffer(0.7, single_sided=True).intersects(t_.buffer(-0.5)) else -1.0
    z_topo = TERREIRO_Z + 2.2
    muro = linha.buffer(lado * ESP_MURO_E, single_sided=True, join_style="mitre")
    m.prisma(anel_ccw(np.array(muro.exterior.coords)[:-1]), TERREIRO_Z - 0.4, z_topo, 1)
    capa = linha.buffer(lado * (ESP_MURO_E + 0.08), single_sided=True, join_style="mitre").union(
        linha.buffer(-lado * 0.06, single_sided=True, join_style="mitre"))
    capa = max(capa.geoms, key=lambda q: q.area) if capa.geom_type == "MultiPolygon" else capa
    m.prisma(anel_ccw(np.array(capa.exterior.coords)[:-1]), z_topo, z_topo + 0.3, 2)
    # placas de bronze na face do muro, uma de cada lado do pedestal (fotografia)
    for k in (1, 5):
        a_, b_ = MURO_ESTATUA[k], MURO_ESTATUA[k + 1]
        u_ = unit(b_ - a_)
        n_ = np.array([-u_[1], u_[0]])
        if (ESTATUA - (a_ + b_) / 2) @ n_ < 0:
            n_ = -n_
        m.caixa((a_ + b_) / 2 + n_ * 0.02, u_, 0.8, 0.04, TERREIRO_Z + 1.0, TERREIRO_Z + 1.6, 3)
    m.objeto("Estatua_Terreiro", "estatua", ["lajeado", "pedra", "cantaria", "bronze"], GRUPOS["Estatua"], uv=2.0)
    MEDIDAS["estatua_terreiro"] = {"terreiro": TERREIRO_Z + ZREF, "praca": PRACA_Z + ZREF, "degraus": N_DEGRAUS,
                                   "muro_altura": round(z_topo + 0.3 - TERREIRO_Z, 2),
                                   "muro_comprimento": round(linha.length, 1)}


# ---------------------------------------------------------------- cena


limpar()
RAIZ_OB = bpy.data.objects.new("Castelo_Guimaraes", None)
bpy.context.scene.collection.objects.link(RAIZ_OB)
RAIZ_OB["origem_lat"], RAIZ_OB["origem_lon"] = LAT0, LON0
RAIZ_OB["centro_m"] = [float(CENTRO[0]), float(CENTRO[1])]
RAIZ_OB["cota_zero"] = ZREF
RAIZ_OB["variante"] = CFG["variante"]
RAIZ_OB["versao"] = CFG["versao"]
GRUPOS = {}
for g in ["Terreno", "Muralhas", "Torres", "Torre_Menagem", "Portas", "Paco", "Igreja", "Estatua",
          "Caminhos", "Vegetacao", "Vila"]:
    e = bpy.data.objects.new(g + "_grupo", None)
    bpy.context.scene.collection.objects.link(e)
    e.parent = RAIZ_OB
    GRUPOS[g] = e

# merlões do Paço: retangulares, c. 1,0 m de alto e 0,8 m de largura, a espaço regular (revisão do perito, fotos 3c8175e3, db8f62ca)
MERLAO_PACO = {"altura": 1.0, "largura": 0.8, "intervalo": 0.7}

# Pedra: silhares desenhados um a um (kit.silhares, com o grão da foto de granito rock_01 da Poly Haven, CC0;
# créditos em medidas.json "texturas_foto"). Revisão do perito (13 nov.): a foto repetida dava faixas a cada 2,5 m e
# o castelo saía castanho e escuro, igual ao Paço. O granito do castelo é cinzento-claro e frio (#a79f8c ao sol,
# #8c8c85 à sombra, foto d461010f), com manchas ocre (#b58a4a), líquenes negros e escorrências escuras; silharia em
# fiadas de 0,45–0,5 m, blocos de 0,6–1,2 m, juntas finas. O granito do Paço e da igreja é mais dourado (#aa9c7d,
# foto eca77b0f). 3 m por imagem (os UV de 3 m).
PAL_GUIMARAES = [((1.0, 1.0, 1.0), 0.64), ((1.03, 0.99, 0.92), 0.16), ((0.97, 0.98, 1.0), 0.14), ((0.92, 0.91, 0.90), 0.06)]
# Acabamento da volta 1 (cores medidas na vitrina): a silharia (M01) media #9b968b contra #bcb6a6, mais clara.
_TEX_P, _ALT_P = textura_silhares(n=1024, metros=3.0, fiada=(0.42, 0.52), comp=(0.6, 1.2), cor=(0.78, 0.755, 0.685), desvio=0.10,
                                  paleta=PAL_GUIMARAES, junta_m=0.009, junta_cor=(0.42, 0.41, 0.38), liquen=0.06,
                                  liquen_cor=(0.30, 0.30, 0.28), oxido=0.05, escorrencias=0.40, semente=61)
pedra = imagem("pedra", _TEX_P)
# M02 (G21, L11): os panos são alvenaria mais irregular, fiadas de 0,25 a 0,40 m e peças curtas, um material à parte
# Volta 2 (L11): imagem de 6 m (a de 3 m via-se repetida em losangos na V04)
_TEX_PN, _ALT_PN = textura_silhares(n=1536, metros=6.0, fiada=(0.25, 0.40), comp=(0.3, 0.7), cor=(0.72, 0.66, 0.57), desvio=0.13,
                                    paleta=PAL_GUIMARAES, junta_m=0.012, junta_cor=(0.38, 0.36, 0.33), liquen=0.08,
                                    liquen_cor=(0.30, 0.30, 0.28), oxido=0.07, escorrencias=0.50, irregular=0.35, semente=63)
MATS["pedra_panos"] = material_kit("pedra_panos", (1, 1, 1), 0.93, imagem("pedra_panos", _TEX_PN),
                                   normal=imagem("pedra_panos_n", normais(_ALT_PN, 3.0)), forca=0.8, escala=0.5)
# Volta 2 (nota do coordenador): a alcáçova saía castanho-avermelhada na V04 e na 041 é cinzenta-esverdeada, de granito
# com líquen e escorrências (#31332c na foto, à sombra); material próprio, para não mexer na M02 dos panos
_TEX_PA, _ALT_PA = textura_silhares(n=1536, metros=6.0, fiada=(0.28, 0.42), comp=(0.35, 0.8), cor=(0.60, 0.61, 0.56), desvio=0.12,
                                    paleta=PAL_GUIMARAES, junta_m=0.011, junta_cor=(0.34, 0.35, 0.32), liquen=0.12,
                                    liquen_cor=(0.22, 0.24, 0.21), oxido=0.03, escorrencias=0.7, irregular=0.25, semente=66)
MATS["pedra_alcacova"] = material_kit("pedra_alcacova", (1, 1, 1), 0.93, imagem("pedra_alcacova", _TEX_PA),
                                      normal=imagem("pedra_alcacova_n", normais(_ALT_PA, 3.0)), forca=0.8, escala=0.5)
# Acabamento da volta 1 (G18): o Paço estava castanho (#6c5e48 na amostra da V08, alvo #b3b0a0). Granito
# cinzento-amarelado claro e juntas claras (094); a amostra da V08 fica na face ONO, à sombra do sol do visor (SE),
# por isso o albedo vai quase ao máximo.
_TEX_PP, _ALT_PP = textura_silhares(n=1024, metros=3.0, fiada=(0.38, 0.50), comp=(0.6, 1.3), cor=(1.0, 0.99, 0.89), desvio=0.03,
                                    paleta=None, junta_m=0.008, junta_cor=(0.86, 0.84, 0.76), liquen=0.0, oxido=0.0,
                                    escorrencias=0.0, grao=0.15, gasto_m=0.015, semente=62)
MATS["pedra_paco"] = material_kit("pedra_paco", (1, 1, 1), 0.9, imagem("pedra_paco", _TEX_PP),
                                  normal=imagem("pedra_paco_n", normais(_ALT_PP, 3.5)), forca=0.4)
# M04 (G21): a igreja de São Miguel tem o seu granito, mais escuro e menos amarelo que o do Paço (#939085)
_TEX_PI, _ALT_PI = textura_silhares(n=1024, metros=3.0, fiada=(0.35, 0.50), comp=(0.5, 1.1), cor=(0.64, 0.60, 0.52), desvio=0.09,
                                    paleta=PAL_GUIMARAES, junta_m=0.009, junta_cor=(0.42, 0.40, 0.36), liquen=0.05, oxido=0.03,
                                    escorrencias=0.30, semente=64)
MATS["pedra_igreja"] = material_kit("pedra_igreja", (1, 1, 1), 0.9, imagem("pedra_igreja", _TEX_PI),
                                    normal=imagem("pedra_igreja_n", normais(_ALT_PI, 3.5)), forca=0.7)
grao = imagem("grao", textura_grao())
MATS["pedra"] = material_kit("pedra", (1, 1, 1), 0.92, pedra, normal=imagem("pedra_n", normais(_ALT_P, 3.0)), forca=0.8)
material("sombra", (0.12, 0.11, 0.10), 1.0)
material("sombra_claustro", (0.165, 0.15, 0.135), 1.0)  # penumbra da quadra térrea do claustro (#2a2622, 097)
material("fundo_galeria", (0.52, 0.48, 0.43), 1.0)  # L22 (volta 3): vãos ao fundo da galeria do Paço, pedra clara em penumbra (luminância ≥ 30 na CH1)
# G21 (volta 2, revisão 1): materiais próprios para as capas e as pontas dos merlões, os cunhais e o pedestal
material("capa_merlao", (0.78, 0.76, 0.70), 0.9)  # a fiada de capa, de granito mais limpo
material("ponta_merlao", (0.70, 0.68, 0.63), 0.92)  # a pirâmide de remate, mais gasta e escura
_TEX_CU, _ALT_CU = textura_silhares(n=512, metros=3.0, fiadas_fixas=[0.45], comp=(0.4, 0.7), cor=(0.86, 0.83, 0.76), desvio=0.06,
                                    paleta=PAL_GUIMARAES, junta_m=0.008, junta_cor=(0.50, 0.48, 0.44), liquen=0.03,
                                    liquen_cor=(0.30, 0.30, 0.28), oxido=0.03, escorrencias=0.2, semente=65)
MATS["cunhal"] = material_kit("cunhal", (1, 1, 1), 0.9, imagem("cunhal", _TEX_CU), normal=imagem("cunhal_n", normais(_ALT_CU, 3.0)), forca=0.6)
# pedestal da estátua: silharia de granito (revisão 2: liso era regressão em relação à 0.10), fiadas de 0,38 a 0,50 m,
# junta de 8 mm, média alvo #9a9488
_TEX_PE, _ALT_PE = textura_silhares(n=512, metros=3.0, fiada=(0.38, 0.50), comp=(0.5, 1.0), cor=(0.64, 0.62, 0.56), desvio=0.07,
                                    paleta=PAL_GUIMARAES, junta_m=0.008, junta_cor=(0.42, 0.40, 0.37), liquen=0.03,
                                    liquen_cor=(0.30, 0.30, 0.28), oxido=0.02, escorrencias=0.2, semente=66)
MATS["pedestal"] = material_kit("pedestal", (1, 1, 1), 0.88, imagem("pedestal", _TEX_PE),
                                normal=imagem("pedestal_n", normais(_ALT_PE, 3.0)), forca=0.6)
material("inscricao", (1, 1, 1), 0.8, imagem("inscricao", textura_inscricao()))  # lápide com letras de bronze (L13)
# Volta 4 (revisão 3, lista item 3): granito com cristais, meteorização, líquen e mapa de normais; a média de cada um
# fica na de antes (#78756b, G11). «penedo_limpo», sem musgo, é a parte de cima dos penedos da face poente.
for _nm, _mg in (("penedo", True), ("penedo_limpo", False)):
    _tp = textura_penedo(musgo_=_mg)
    _tg, _ag = textura_granito(tuple(_tp.reshape(-1, 3).mean(0)), n=512, musgo_=_mg)
    MATS[_nm] = material_kit(_nm, (1, 1, 1), 0.95, imagem(_nm, _tg), normal=imagem(_nm + "_n", normais(_ag, 12.0)), forca=1.0)
material("cal", (0.94, 0.93, 0.89), 0.85)
# Volta 4: as telhas passam de cor lisa a telha de canudo com relevo (mapa de normais), com a média de cada uma na cor
# de antes (M05 e M06 medidos na vitrina); u ao longo do beirado e v a subir a pendente (uv_mundo).
def material_telha(nome, cor, semente, rug=0.8, **kw):
    t_, a_ = textura_telha(cor, n=512, semente=semente, **kw)
    MATS[nome] = material_kit(nome, (1, 1, 1), rug, imagem(nome, t_), normal=imagem(nome + "_n", normais(a_, 14.0)), forca=0.9)


material_telha("telha", (0.66, 0.36, 0.25), 11)  # menagem e torres: canudo laranja com líquen (050, 001)
material("telha_cone", (0.66, 0.36, 0.25), 0.8)  # cones das chaminés do Paço (sem UV): cor lisa, como antes
material("telha_viva", (0.80, 0.42, 0.24), 0.8)
material_telha("telha_paco", (0.34, 0.27, 0.24), 12, rug=0.85, liquen=0.05, sujidade=0.25)  # telha velha, escura, do Paço (094, 126, 010)
material_telha("telha_galeria", (0.66, 0.42, 0.31), 13, rug=0.85)  # canudo terracota das galerias do pátio (097, L09, L15)
material_telha("telha_velha", (0.50, 0.38, 0.32), 14, rug=0.85, liquen=0.14)  # telhado da igreja, escurecido (fotografia aérea)
material("madeira_escura", (0.23, 0.16, 0.12), 0.75)  # armação do alpendre da capela: madeira escura (097, L15)
material("cantaria", (0.80, 0.78, 0.73), 0.9)
material("lapide", (0.90, 0.89, 0.86), 0.8)  # volta 3 (L17): lápide clara da torre S da Traição (V12)
material("terreno", (1, 1, 1), 0.97, grao, vcor=True)
# casas da vila: um só cinzento claro, paredes e telhados, para o destaque ficar no castelo, Paço e igreja
material("cinza_viz", (0.74, 0.74, 0.73), 0.9)
material("base", (0.33, 0.26, 0.20), 0.95)
material("caminho", (0.80, 0.76, 0.67), 0.95)
material("asfalto", (0.33, 0.33, 0.34), 0.9)
material("lajeado", (0.70, 0.69, 0.66), 0.92)  # lajeado de granito, cinzento claro
material("lancil", (0.78, 0.77, 0.74), 0.9)
material("tinta_estrada", (0.90, 0.90, 0.87), 0.6)  # volta 5: marcas brancas das ruas (eixo e passadeiras)
material("arvore", (1, 1, 1), 0.9, None, vcor=True)
material("madeira", (0.42, 0.27, 0.15), 0.8)
material("madeira_verde", (0.20, 0.45, 0.35), 0.7)
material("madeira_porta", (0.19, 0.23, 0.20), 0.75)  # porta lateral de São Miguel (#2f3a33)
material("madeira_porta_canto", (0.20, 0.28, 0.25), 0.75)  # folhas das portas das torres de canto ao adarve (#324840, L05)
material("vidro_paco", (0.36, 0.44, 0.35), 0.25)  # vidro em losango das janelas do Paço (#5d6f5a)
material("vidro_losangos", (1, 1, 1), 0.3, imagem("losangos", textura_losangos()))  # caixilho de chumbo em losangos (094, 104, 105)
material("ferro_grade", (0.18, 0.18, 0.18), 0.6)  # grades de ferro das janelas do Paço (#2e2e2e)
material("madeira_dourada", (0.54, 0.42, 0.18), 0.7)  # porta da fachada SSO do Paço (#8a6a2e)
material("ceu_vao", (0.80, 0.85, 0.89), 1.0)  # o céu visto pelas janelas da alcáçova arruinada
material("fundo_quente", (0.66, 0.53, 0.38), 0.9)  # parede ao sol vista pelas janelas de baixo da alcáçova
material("lajes_adarve", (0.74, 0.72, 0.67), 0.9)  # lajeado de granito claro do caminho de ronda (foto a4830001)
material("junta_laje", (0.42, 0.40, 0.37), 0.95)  # juntas do lajeado
material("ferro_guarda", (0.64, 0.65, 0.66), 0.45)  # aço galvanizado das guardas (#a3a6a8)
material("tijolo", (0.62, 0.34, 0.24), 0.85)
material("tijolo_chamine", (0.93, 0.73, 0.60), 0.85)  # tijolo rosado das chaminés do Paço (M07 #ac866f)
_th, _ah = textura_hera(n=256)  # L01 (volta 4): folhagem da hera em três verdes, com relevo (fotos 052, 056)
MATS["hera"] = material_kit("hera", (1, 1, 1), 0.95, imagem("hera", _th), normal=imagem("hera_n", normais(_ah, 4.0)), forca=0.8)
material("bronze", (0.42, 0.50, 0.48), 0.55)  # bronze com pátina verde-acinzentada (M08 #546060)
material("bronze_escamas", (1, 1, 1), 0.5, imagem("escamas", textura_escamas()))
for _b in ("bronze", "bronze_escamas"):  # metal menos espelhado: sem mapa de ambiente, o 0,6 dava quase preto (M08)
    MATS[_b].node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 0.25

MEDIDAS = {}  # o que se mediu no LiDAR, para conferir e citar no guimaraes.json
PERFIS = {}  # perfis das muralhas (saida/perfis.npz), para conferência
PONTAS_ADARVE = []  # (pano, ponta, sentido para a torre, cota do adarve)
ADARVES = {}  # cota do adarve por vértice de cada pano (alinhada com PERFIS)

def arco_torre_sul():
    """Face sul da torre S (a de normal mais virada a sul): ponto médio, tangente e normal exterior."""
    bb = torres["torre_sul"] if area(torres["torre_sul"]) > 0 else torres["torre_sul"][::-1]
    fs_ = faces_retangulo(bb)
    a_, c_, t_, n_ = min(fs_, key=lambda f: f[3] @ np.array([0.0, 1.0]))
    return (a_ + c_) / 2, t_, n_


def lista_penedos():
    """Penedos de granito à vista (G11): (x, y) da cena, rx, ry, rz, rumo. Também servem ao chão (classe rocha à volta)."""
    PENEDOS = [  # (x, y) da cena, rx, ry, rz, rumo
        # Volta 2 (revisão 1, G11): blocos arredondados de 5 a 7 m na base da torre S (005, 026), nos sítios da foto
        # da V05 retroprojetados na câmara congelada (cam/plano.py), encostados à torre
        ((57.0, 56.8), 3.3, 2.6, 3.4, 1.1), ((62.8, 52.6), 3.6, 2.8, 0.7, 0.6),  # o segundo é o afloramento escuro de 005
        # o grupo ao pé do pano sul na V03 (foto 028 retroprojetada): o penedo alto encostado ao pano, os baixos à frente,
        # a laje grande do relvado e o penedo atrás da árvore
        ((45.9, 60.3), 2.2, 1.8, 4.4, 0.4), ((45.6, 56.9), 2.4, 1.9, 1.6, 0.9), ((51.0, 45.6), 4.2, 2.4, 0.6, 0.3), ((54.0, 61.6), 1.8, 1.5, 1.8, 0.5),
        # (o penedo de 55,2; 41,0 da volta 1 saiu: não aparece em nenhuma foto, era um seixo solto no relvado da V05)
        ((67.8, 69.4), 2.2, 1.7, 1.7, 0.2), ((66.6, 80.6), 1.9, 1.5, 1.4, 1.3),  # pé do pano E (V05)
        ((54.6, 80.8), 1.6, 1.4, 1.9, 0.3),  # penedo do pátio no MDS (bossa de 3,2 m a 57,5; 80,2)
        ((53.0, 92.2), 1.6, 1.5, 1.6, 0.7),  # o penedo redondo do pátio ao pé do pano E, à direita da menagem na V05 (005, 033)
    ]
    # o penedo grande onde assenta a face sul da torre S, ao lado do arco entaipado (022 a 025): ver arco_torre_sul()
    M_, t_, n_ = arco_torre_sul()
    PENEDOS.append(((M_ + t_ * 2.9 + n_ * 1.2).tolist(), 2.6, 2.0, 2.8, math.atan2(t_[1], t_[0])))
    _alc = np.array([P(*q) for q in PANOS["alcacova"][0]])
    for k, f_ in enumerate((0.1, 0.28, 0.47, 0.66, 0.85)):  # ao pé da alcáçova, do lado de fora (041): baixos e largos,
        s_ = f_ * (len(_alc) - 1)                            # a parede assenta neles (revisão 1: não a tapam)
        i_ = min(int(s_), len(_alc) - 2)
        q = _alc[i_] + (_alc[i_ + 1] - _alc[i_]) * (s_ - i_)
        d_ = unit(_alc[i_ + 1] - _alc[i_])
        n_ = np.array([d_[1], -d_[0]])  # o exterior fica à direita do traçado (anti-horário)
        PENEDOS.append(((q + n_ * (1.4 + 0.3 * (k % 2))).tolist(), 2.8 + 0.4 * (k % 3), 1.8, 1.0 + 0.3 * ((k + 1) % 2), math.atan2(d_[1], d_[0])))
    # Volta 3 (G24; fotogrametria do Sketchfab, V12 a V14): penedos ao pé das faces poente e sudoeste, dados pelo topo
    # medido na referência (o rz sai do chão em cada sítio). P1 entre a torre N da Traição e a torre NO; P2 ao pé do
    # flanco sul da torre S da Traição; P3, a laje de c. 6 x 4 m ao pé do pano SO, e dois blocos que, com ela e com o
    # P2, fazem o pano SO nascer de rocha a 242-244 m (6 a 8 m de pano à vista, não os 11 a 12 da 0.11). Os do pano SO
    # ficam c. 1,2 m para fora dos sítios da referência porque a face do pano da maqueta está c. 1,2 m mais para fora
    # (L19, por fazer): assim encostam à face. Posições em (x, z) do GLB.
    # Acabamento da volta 3 (revisão da forma, item 2; L19): granito partido, com faces e arestas, topo achatado e musgo
    # só em baixo, em vez de esferoides; com a face do pano SO no sítio da referência, os penedos dele voltam aos sítios
    # dela. P1 é um dorso que sobe contra o pano NO (ref.: x 16 a 21, z -96 a -106, topo 40 a 42).
    rumo_so, rumo_no = math.atan2(-0.791, 0.612), math.atan2(-0.96, -0.30)
    para_so, para_no = (0.791, 0.612), (1.0, 0.0)  # para a muralha (cena)
    for (gx, gz), rx, ry, topo_, rumo, sobe in (((18.3, -101.3), 5.5, 2.7, 42.1, rumo_no, para_no),  # P1
                                                ((26.0, -83.0), 2.2, 1.7, 43.3, rumo_so, para_so),  # P2
                                                ((30.0, -79.0), 3.0, 1.9, 43.5, rumo_so, para_so),  # P3 (laje)
                                                ((28.09, -81.06), 2.0, 1.6, 42.8, rumo_so, para_so),
                                                ((31.98, -75.72), 2.2, 1.6, 42.6, rumo_so, para_so)):
        c_ = np.array([gx, -gz])
        PENEDOS.append((c_.tolist(), rx, ry, topo_, rumo, {"partido": True, "sobe": sobe}))
    return PENEDOS


def aplanar_traicao():
    """Volta 3 (revisão da forma, item 1): no recuo da Porta da Traição o MDT sobe em rampa até à porta (a escada vista
    pelo LiDAR) e tapava os degraus. Debaixo da escada o chão desce à cota da frente das torres, menos 0,2 m; a escada
    vai por cima. Guarda a cota da frente (CHAO_TRAICAO), medida antes, fora do recuo."""
    import shapely
    global CHAO_TRAICAO
    CHAO_TRAICAO = float(np.median(cota(*np.array([quadro_t(s_, -5.9) for s_ in (-0.8, 0.25, 1.3)]).T)))
    X, Y = np.meshgrid(LXS, LXS)
    perto = np.hypot(X - T_ORIGEM[0], Y - T_ORIGEM[1]) < 10
    rec = shapely.Polygon(retangulo_t(-1.25, 1.75, -5.6, 0.3))
    dentro_ = shapely.contains_xy(rec, X[perto], Y[perto])
    MDT[perto] = np.where(dentro_, np.minimum(MDT[perto], CHAO_TRAICAO - 0.2), MDT[perto])


print("terreno…")
materiais_chao_guimaraes()
aplanar_terreiro()
aplanar_traicao()
construir_terreno()
for ob in bpy.data.objects:
    if ob.name in ("Terreno", "Base") or ob.name.startswith("Chao_"):
        ob.parent = GRUPOS["Terreno"]

print("muralhas…")
MG = Malha()  # guardas metálicas do adarve e das escadas
for s_, (pts, esp) in PANOS.items():
    m = Malha()
    m.mat_capa, m.mat_ponta = 8, 9
    lin = np.array([P(*p) for p in pts])
    lin = np.vstack([lin[0] + unit(lin[0] - lin[1]) * 1.8, lin[1:-1], lin[-1] + unit(lin[-1] - lin[-2]) * 1.8]) if len(lin) > 2 else lin
    lin, topo, fora, dentro_ = perfil(lin, esp, ajusta=s_ not in SEM_AJUSTE)  # as pontas entram 1,8 m nas torres
    dims_ = {**MERLAO_M, "intervalo": PASSO_MERLOES[s_] - MERLAO_M["largura"]} if s_ in PASSO_MERLOES else None
    # a alcáçova é a parede arruinada da residência: topo irregular sem merlões (revisão do perito, foto "Castelo de
    # Guimaraes (17)"); os merlões só existem na torre do canto
    if s_ == "alcacova":
        # G08 (volta 1): no troço a nascente da chaminé o MDS dá o topo 1,5 a 2,6 m acima do que a foto 041 mostra
        # (retroprojeção na câmara congelada da V04, que acerta o resto do pano a ±0,3 m); fica a cota da foto.
        # Acabamento da volta 1 (ponto de controlo, item 1): o topo de todo o pano segue a foto 041, medido na câmara
        # congelada da V04 coluna a coluna (borda céu/parede na foto contra a silhueta da maqueta, com a escala vertical
        # local tirada de dois pontos da maqueta na mesma coluna). Na ponta junto à torre a foto dá 254,4 a 254,8 m: fica
        # 254,9 m, o mínimo que a G02 aceita (255,2 ± 0,5).
        xs_ = np.array([27.2, 27.8, 28.5, 29.1, 29.7, 30.4, 31.1, 31.6, 32.2, 32.9, 33.5, 34.1, 34.7, 35.3, 35.9, 37.3, 38.3,
                        39.4, 40.2, 41.1, 42.8])
        zs_ = np.maximum(np.array([254.4, 254.64, 254.83, 255.03, 255.26, 255.24, 255.77, 255.71, 255.73, 255.72, 255.65, 255.61,
                                   255.54, 255.40, 255.41, 255.4, 255.0, 254.97, 254.81, 255.25, 256.6]), 254.9) - ZREF
        no_pano = (lin[:, 0] >= 25.0) & (lin[:, 0] <= 44.5)
        topo = np.where(no_pano, np.interp(lin[:, 0], xs_, zs_), topo)
        MEDIDAS["alcacova_topo_foto"] = {"x": [27.2, 42.8], "cota": [float(zs_.min() + ZREF), float(zs_.max() + ZREF)]}
        # G09 (acabamento da volta 1): os vãos da face norte nos sítios e tamanhos da foto 041, retroprojetados na câmara
        # congelada da V04 sobre o paramento: 2 grandes no topo e 3 geminados mais abaixo (o de nascente com travessa),
        # sem moldura, abertos 0,4 m para dentro com fundo escuro. Os dois vãos pequenos à esquerda na foto ficam na torre NE.
        ext_a = desvio(lin, -esp / 2, False)
        acum_a = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ext_a, axis=0), axis=1))])

        def s_de(x_, y_):
            q_ = np.array([x_, y_])
            best = (1e9, 0.0)
            for k_ in range(len(ext_a) - 1):
                d_ = ext_a[k_ + 1] - ext_a[k_]
                tt = float(np.clip((q_ - ext_a[k_]) @ d_ / (d_ @ d_), 0, 1))
                dist = float(np.linalg.norm(ext_a[k_] + d_ * tt - q_))
                if dist < best[0]:
                    best = (dist, acum_a[k_] + tt * np.linalg.norm(d_))
            return best[1]
        # (x, y) do centro, largura, cota de baixo e de cima (None: rente ao topo, com a altura dada), geminado, travessa
        # Volta 2 (revisão 1, G09): os 7 vãos da 041 (2 grandes e 5 pequenos: 3 geminados, o de poente com travessa, e 2
        # simples a nascente da chaminé), medidos de novo com a câmara congelada da V04: as bordas de cada vão na foto
        # (1280 x 960) lançadas como raios contra o GLB (cam/vaos041b.json). A medida da volta 1 punha os grandes c. 4 m a
        # nascente do sítio da foto. Cada vão: centro (x, y), largura, cota de baixo e de cima, geminado, travessa.
        VAOS_041 = [((32.31, 107.65), 1.6, 251.75, 254.9, False, False), ((29.08, 107.15), 1.55, 252.85, 254.3, False, False),
                    ((29.88, 107.22), 1.45, 247.85, 249.45, True, True), ((34.35, 108.78), 1.3, 248.15, 249.95, True, False),
                    ((37.82, 110.5), 1.25, 248.1, 249.5, True, False), ((40.5, 111.6), 0.75, 252.1, 253.35, False, False),
                    ((40.37, 111.55), 0.6, 248.0, 248.95, False, False)]
        a_loc = np.maximum(topo - PARAPEITO_M, dentro_)
        vaos_a, mainel = [], []
        for (x_, y_), w_, za_, zb_, gem, trav in VAOS_041:
            sc_ = s_de(x_, y_)
            if za_ is None:  # vão grande do topo: a verga fica logo abaixo do topo do paramento
                z1_ = float(np.interp(sc_, acum_a, a_loc)) - 0.3
                z0_ = z1_ - zb_
            else:
                z0_, z1_ = za_ - ZREF, zb_ - ZREF
            vaos_a.append((sc_ - w_ / 2, sc_ + w_ / 2, z0_, z1_, 0.4, 0, 1))
            if gem:
                k_ = int(np.clip(np.searchsorted(acum_a, sc_) - 1, 0, len(ext_a) - 2))
                d_ = ext_a[k_ + 1] - ext_a[k_]
                q_ = ext_a[k_] + d_ * (sc_ - acum_a[k_]) / np.linalg.norm(d_)
                mainel.append((q_, unit(d_), z0_, z1_, trav, w_))
        adarve = muralha(m, lin, esp, topo, fora, dentro_, ameias=False, vaos_ext=vaos_a)
        for q_, t_, z0_, z1_, trav, w_ in mainel:  # mainel de pedra (e travessa) dos vãos geminados
            nin_ = np.array([-t_[1], t_[0]])
            m.caixa(q_ + nin_ * 0.2, t_, 0.22, 0.4, z0_, z1_, 0)
            if trav:
                zt_ = z0_ + 0.62 * (z1_ - z0_)
                m.caixa(q_ + nin_ * 0.2, t_, w_ - 0.02, 0.4, zt_, zt_ + 0.18, 0)
        MEDIDAS["alcacova_vaos"] = {"grandes": 2, "geminados": 3, "simples": 2, "recuo_m": 0.4}
    else:
        ad_ = adarve_lidar(lin, topo) + BAIXAR_ADARVE.get(s_, 0.0)
        topo = topo + BAIXAR_ADARVE.get(s_, 0.0)
        if s_ in ADARVE_REF:  # L18: adarve quase plano, como na fotogrametria (pontas a 250,8–251,2)
            a0_, a1_, l1_ = ADARVE_REF[s_]
            _ds = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lin, axis=0), axis=1))])
            _novo = a0_ - ZREF + (a1_ - a0_) * np.clip(_ds / l1_, 0, 1)
            topo = topo + (_novo - ad_)
            ad_ = _novo
        adarve = muralha(m, lin, esp, topo, fora, dentro_, adarve=ad_, mat_lajes=5, dims_ameias=dims_)
    if s_ != "alcacova":
        # Guarda metálica do lado do pátio (revisão do perito, 16 nov.; foto "Castelo de Guimarães 2024"): tubo
        # galvanizado de 1,0 m, prumos a cada 1,5 m e uma travessa a meio, onde o adarve fica acima do chão.
        borda = desvio(lin, esp / 2 - 0.06, False)
        acum_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(borda, axis=0), axis=1))])
        ok_ = (acum_ > 2.4) & (acum_ < acum_[-1] - 2.4) & (adarve - dentro_ > 1.2)
        for ini, fim in zip(*[np.flatnonzero(np.diff(np.r_[0, ok_.astype(int), 0]) == v) for v in (1, -1)]):
            if fim - ini >= 2:
                guarda(MG, [(*borda[i], adarve[i]) for i in range(ini, fim)], 0)
    PERFIS[s_] = np.stack([lin[:, 0], lin[:, 1], topo, fora, dentro_], 1)
    ADARVES[s_] = adarve
    for k_, (q0, q1) in enumerate(((pts[1], pts[0]), (pts[-2], pts[-1]))):  # pontas do adarve, a entrar nas torres
        PONTAS_ADARVE.append((s_, P(*q1), unit(P(*q1) - P(*q0)), float(np.median(adarve[:4] if k_ == 0 else adarve[-4:]))))
    if s_ == "alcacova":
        # Alcáçova (SIPA): paredes rasgadas por grandes janelas e chaminés, em dois registos, viradas
        # ao pátio. Vãos esquemáticos na face interior do pano norte.
        inn = desvio(lin, esp / 2, False)
        for s in (0.22, 0.42, 0.62, 0.82):
            i = int(s * (len(lin) - 1))
            a, c = inn[max(i - 1, 0)], inn[min(i + 1, len(inn) - 1)]
            t = unit(a - c)
            n_ = np.array([t[1], -t[0]])
            for zz, h in ((dentro_[i] + 1.2, 2.0), (dentro_[i] + 4.6, 2.2)):
                if zz + h < adarve[i] - 0.4:
                    m.caixa(inn[i] + n_ * 0.03, t, 1.3, 0.05, zz, zz + h, 1)
        # Chaminé de granito com remate de tijolo sobre o topo, perto da ponta nascente (G08, foto 041; posição
        # tirada da foto com a câmara de V04 sobre o plano da face: c. 6 m da torre NE, 3 m acima do topo)
        pc_ = P(-1.34, 21.18)  # acabamento da volta 1: 1,1 m para nascente, ao sítio da foto 041 na V04
        i = int(np.argmin(np.hypot(*(lin - pc_).T)))
        t = unit(lin[min(i + 1, len(lin) - 1)] - lin[max(i - 1, 0)])
        zt_ = float(topo[i])
        # assente no topo do pano (cota do adarve, já com o chão de dentro): a 1,2 m abaixo do topo ficava no ar onde o
        # chão de dentro sobe acima do adarve (técnico: obra a flutuar)
        m.caixa(lin[i], t, 1.3, 1.0, float(adarve[i]) - 0.05, zt_ + 2.7, 0)
        m.caixa(lin[i], t, 1.36, 1.06, zt_ + 2.7, zt_ + 3.1, 7)
        MEDIDAS["alcacova_chamine"] = {"topo": zt_ + 3.1 + ZREF}
    m.objeto(s_, s_, ["pedra_alcacova" if s_ == "alcacova" else "pedra_panos", "sombra", "cantaria", "ceu_vao", "fundo_quente", "lajes_adarve", "junta_laje", "tijolo_chamine",
                      "capa_merlao", "ponta_merlao"], GRUPOS["Muralhas"])
    alt = topo - fora
    MEDIDAS[s_] = {"topo": [float(topo.min() + ZREF), float(topo.max() + ZREF)],
                   "altura_exterior": [float(np.percentile(alt, 10)), float(np.percentile(alt, 90))],
                   "acima_do_chao_interior": [float(np.percentile(topo - dentro_, 10)), float(np.percentile(topo - dentro_, 90))],
                   "adarve": [float(adarve.min() + ZREF), float(adarve.max() + ZREF)],
                   "adarve_mediano": float(np.median(adarve) + ZREF)}
    if s_ != "alcacova":
        _obst = list(torres.values()) + [MENAGEM]
        MEDIDAS[s_]["merloes_a_vista"] = int(sum(not any(dentro(c_[0], c_[1], b_) for b_ in _obst) for c_ in MERLOES_PANO))
        MEDIDAS[s_]["passo_merloes"] = PASSO_MERLOES.get(s_, MERLAO_M["largura"] + MERLAO_M["intervalo"])
        # contagem por troço, entre obras (L20: pano S entre a torre SO e a torre S, pano E-sul até à torre S)
        _nomes = list(torres.keys()) + ["menagem"]
        _trocos, _run, _antes = [], 0, None
        for c_ in MERLOES_PANO:
            _em = next((nm_ for nm_, b_ in zip(_nomes, _obst) if dentro(c_[0], c_[1], b_)), None)
            if _em is None:
                _run += 1
            else:
                if _run:
                    _trocos.append([_antes, _em, _run])
                _run, _antes = 0, _em
        if _run:
            _trocos.append([_antes, None, _run])
        MEDIDAS[s_]["merloes_por_troco"] = _trocos

print("torres…")


def por_face_torre(tid, b):
    """Merlões contados nas fotos (G05, foto 011 e o seu zoom): a torre NE tem 6 por face, contando os dos cunhais;
    a torre S tem 5 nas faces largas e 4 nas estreitas. As outras torres ficam com o ritmo da 0.10 (L12)."""
    if tid == "torre_nordeste":
        return 6
    if tid == "torre_sul":
        bb = b if area(b) > 0 else b[::-1]
        ls = [float(np.linalg.norm(bb[(i + 1) % len(bb)] - bb[i])) for i in range(len(bb))]
        return [5 if L_ >= float(np.median(ls)) else 4 for L_ in ls]
    if tid.startswith("porta_traicao"):
        # volta 3 (L18): 4 merlões na frente e nas costas, como na 0.11 e na fotogrametria; os flancos, agora com 7,5 m
        # (a torre vai até à face de dentro do pano), levam o mesmo passo: 6
        bb = b if area(b) > 0 else b[::-1]
        return [4 if float(np.linalg.norm(bb[(i + 1) % len(bb)] - bb[i])) < 6 else 6 for i in range(len(bb))]
    return None


TELHADOS = {"torre_nordeste", "torre_sul"}  # torres com telhado de quatro águas (SIPA, ortoimagem)
# Volta 3 (L18): na fotogrametria as pontas dos merlões das torres da Traição ficam 1,0 a 1,4 m acima das do pano SO;
# na 0.11 ficavam à mesma altura. Sobem até ao máximo que a G02 aceita (MDS 250,9 e 251,1 m, ±0,6): +0,55 m. O topo
# fica fixo porque a planta nova (mais funda, até à face de dentro do pano) mudava o percentil medido no MDS.
TOPO_FIXO = {"porta_traicao_n": 250.9 + 0.55 - ZREF, "porta_traicao_s": 251.1 + 0.55 - ZREF}
for tid, b in torres.items():
    m = Malha()
    m.mat_capa, m.mat_ponta, m.mat_cunhal = 3, 4, 5
    topo = TOPO_FIXO.get(tid) or medir(desvio(b, 0.3, True) if abs(area(b)) > 6 else b, q=95)
    pe = float(np.min(cota(*densificar(desvio(b, -1.0, True), 1.0, True).T)))
    torre(m, b, pe, topo, por_face=por_face_torre(tid, b), seteira=1 if tid.startswith("porta_traicao") else None)
    terraco = topo - PARAPEITO - ALT_MERLAO
    med = {"topo": topo + ZREF, "pe": pe + ZREF, "altura_exterior": topo - pe}
    if tid in TELHADOS:
        cume = float(np.max(celulas(desvio(b, 1.2, True))))
        if cume < terraco + 0.6:
            cume = terraco + 1.6
        telhado_ate(m, desvio(b, 0.6, True), terraco, cume, mat=2, cumes=True)
        med["cume_telhado"] = cume + ZREF
    for a, c, t, n_ in faces_retangulo(b):
        if np.linalg.norm(c - a) > 3.5:
            fresta(m, a, c, n_, 0.5, pe + (terraco - pe) * 0.62)
    PERFIS["torre_" + tid] = b
    MEDIDAS[tid] = med
    if tid.startswith("porta_"):
        nome, grupo, el = tid.title(), GRUPOS["Portas"], tid.rsplit("_", 1)[0]
    else:
        nome, grupo, el = tid.title(), GRUPOS["Torres"], tid
    m.objeto(nome, el, ["pedra", "sombra", "telha", "capa_merlao", "ponta_merlao", "cunhal"], grupo)

# Portas das torres para o caminho de ronda (fotografia do pátio): vão de volta perfeita com aduelas,
# na face da torre onde o adarve chega. Medidas estimadas.
import shapely
m = Malha()
n_portas = 0
for pano, q, d, z_ad in PONTAS_ADARVE:
    alvo_t = None
    for tid, b in torres.items():
        if shapely.Polygon(b).contains(shapely.Point(*(q + d * 2.5))):
            alvo_t = b
            break
    if alvo_t is None or tid.startswith("porta_"):
        continue
    raio_ = shapely.LineString([q - d * 4, q + d * 4]).intersection(shapely.Polygon(alvo_t).exterior)
    if raio_.is_empty:
        continue
    pi_ = np.array(min((g for g in getattr(raio_, "geoms", [raio_])), key=lambda g: np.hypot(g.x - (q - d * 4)[0], g.y - (q - d * 4)[1])).coords[0])
    # aresta da torre onde fica a porta e a sua normal exterior
    bb = anel_ccw(np.asarray(alvo_t, float))
    i_ = int(np.argmin([distancia(np.array([pi_[0]]), np.array([pi_[1]]), np.array([bb[i], bb[(i + 1) % len(bb)]]))[0][0] for i in range(len(bb))]))
    t_ = unit(bb[(i_ + 1) % len(bb)] - bb[i_])
    n_ = np.array([t_[1], -t_[0]])
    arco(m, pi_, t_, n_, 0.95, z_ad, 1.55, 0.1, 3)  # volta 2 (L05): folha verde (#324840) no vão, como nas fotos 067 a 076
    aduelas(m, pi_, t_, n_, 0.95, z_ad, 1.55, 2, esp=0.3, saliencia=0.05)
    n_portas += 1
m.objeto("Portas_Torres_Adarve", None, ["pedra", "sombra", "cantaria", "madeira_porta_canto"], GRUPOS["Torres"])
MEDIDAS["portas_torres_adarve"] = n_portas

print("torre de menagem…")
m = Malha()
m.mat_capa, m.mat_ponta, m.mat_cunhal = 3, 4, 5
b = MENAGEM
topo = medir(desvio(b, 0.3, True), q=95)
pe = float(np.min(cota(*densificar(desvio(b, -1.0, True), 1.0, True).T)))
chao_med = float(np.median(cota(*densificar(desvio(b, -2.0, True), 1.0, True).T)))
# G12 (volta 2, revisão 1): três frestas por face, de 0,15 x 1,2 m, recuadas 0,4 m com fundo escuro. Posições acertadas
# na mistura da V07 com a foto 059 (a lista da revisão dava 21,2, 16,5 e 7,7 m do pé e 0,39 a 0,47 da face; sobre a foto
# as três ficavam c. 1 m altas e as de cima e de baixo à esquerda): centros a 20,65, 14,8 e 6,3 m do pé
REG_FRESTAS = ((0.53, pe + 20.65), (0.47, pe + 14.8), (0.51, pe + 6.3))


def frestas_menagem(a, c):
    L = float(np.linalg.norm(c - a))
    return [(f * L - 0.075, f * L + 0.075, zz - 0.6, zz + 0.6, 0.4, 0, 1) for f, zz in REG_FRESTAS]


torre(m, b, pe, topo, por_face=8, vaos_de=frestas_menagem)  # 8 merlões por face, contando os dos cunhais (G03: contados nas fotos 056 e 059; a 0.10 tinha 7)
# G03 (volta 2, revisão 1): talude escalonado à base (056, 059): 3 degraus de 0,35 m de alto e 0,4 m de avanço, na
# silharia da torre, assentes no chão à volta (cota do MDT em cada cunhal)
_bb = b if area(b) > 0 else b[::-1]
for k_ in range(3):
    anel_ = desvio(_bb, -0.4 * (3 - k_), True)
    m.prisma(anel_, pe - 1.5, np.array([float(cota(*q)) for q in anel_]) + 0.35 * (k_ + 1), 0)
MEDIDAS["menagem_talude"] = {"degraus": 3, "altura_m": 0.35, "avanco_m": 0.4}
# L01 (volta 2): seteira vertical no parapeito em 4 dos 7 intervalos entre merlões de cada face (056, 059), 0,12 x 0,6 m
_terr = topo - PARAPEITO - ALT_MERLAO
for i_ in range(len(_bb)):
    a_, c_ = _bb[i_], _bb[(i_ + 1) % len(_bb)]
    t_ = unit(c_ - a_)
    nn_ = np.array([t_[1], -t_[0]])
    for j_ in (1, 3, 4, 6):
        q_ = a_ + (c_ - a_) * ((j_ + 0.5) / 7) + nn_ * 0.02
        z1_ = _terr + PARAPEITO - 0.06
        m.face([(*(q_ - t_ * 0.06), z1_ - 0.6), (*(q_ + t_ * 0.06), z1_ - 0.6), (*(q_ + t_ * 0.06), z1_), (*(q_ - t_ * 0.06), z1_)], 1, fixa=True)
MEDIDAS["menagem_seteiras_parapeito"] = 4
terraco = topo - PARAPEITO - ALT_MERLAO
cume = float(np.percentile(celulas(desvio(b, 2.0, True), sem_veg=False), 99))  # sem o mastro da bandeira
telhado_ate(m, desvio(b, 0.6, True), terraco, cume, mat=2, cumes=True)
# três registos de frestas (SIPA), uma por registo perto do eixo (revisão do perito: 2–3 por face), e a porta no
# segundo registo, na face virada ao adarve poente
fs = faces_retangulo(b)
MEDIDAS["menagem_frestas"] = {"por_face": len(REG_FRESTAS), "recuo_m": 0.4, "largura_m": 0.15, "altura_m": 1.2,
                              "centro_acima_do_pe_m": [20.65, 14.8, 6.3]}
# Passadiço (revisto a 16 nov. no MDS de 50 cm e na foto de drone DJI_0148): a faixa de c. 1,5 m a 48–49 m
# que liga a torre ao adarve não sai da face noroeste, mas da face sudoeste, perto do cunhal poente, e vai
# quase a direito para oés-sudoeste até ao terraço largo do lado de dentro da Porta da Traição.
PASS_D = unit(np.array([4.0, 2.0]))  # da muralha para a torre
PASS_C = P(-6.5, -6.0)  # um ponto da faixa no MDS
fp = max(fs, key=lambda f: f[3] @ -PASS_D)  # face sudoeste
_t = np.linalg.solve(np.column_stack([PASS_D, -fp[2]]), fp[0] - PASS_C)[0]
pm = PASS_C + PASS_D * _t  # onde a faixa encontra a face da torre
_ad = (np.abs(np.hypot(*(np.stack(np.meshgrid(LXS, LXS)) - P(-12.5, -4.5)[:, None, None]))) < 3.5) & (CLS == 6)
z_terraco = float(np.median(MDS[_ad & (MDS > 47.5) & (MDS < 50.5)]))  # chão do terraço, a 249,3 m
porta_z = z_terraco - 0.1
m.caixa(pm + fp[3] * 0.03, fp[2], 1.1, 0.05, porta_z, porta_z + 2.1, 1)
# L01 (volta 3): a hera das fotos 052 e 056 sobe em faixa estreita pelo cunhal esquerdo da face que a V07 vê (a face
# sudeste, cunhal sul), desde perto do topo até c. um terço da altura, em tufos que viram as duas faces do cunhal
_cam7 = np.array([58.0, 70.0])  # câmara da V07 em coordenadas da cena
_cb = np.mean(b, axis=0)
fh = max(fs, key=lambda f: f[3] @ unit(_cam7 - _cb))
_dv = unit(_cb - _cam7)
_esq = np.array([-_dv[1], _dv[0]])
_k = fh[0] if fh[0] @ _esq > fh[1] @ _esq else fh[1]
_rng = np.random.default_rng(52)
_n_hera = 0
for (_a, _c, _t, _n) in fs:
    if not (np.allclose(_a, _k) or np.allclose(_c, _k)):
        continue
    _ao = unit(_c - _a) if np.allclose(_a, _k) else unit(_a - _c)  # do cunhal para dentro da face
    # Volta 4 (revisão 3, lista item 2): nas fotos não é uma faixa contínua mas tufos pequenos e soltos nas juntas do
    # cunhal, com vazios entre eles; cada tufo são 2 a 4 molhos de folhas, de 0,15 a 0,5 m, a 0 a 0,6 m do cunhal
    z_ = pe + 0.36 * (topo - pe)
    while z_ < topo - 2.6:
        for _j in range(int(_rng.integers(2, 5))):
            h_ = _rng.uniform(0.15, 0.45)
            w_ = _rng.uniform(0.15, 0.5)
            d_ = _rng.uniform(0.0, 0.6) * _rng.uniform(0.3, 1.0)
            zj = z_ + _rng.uniform(-0.15, 0.25)
            m.caixa(_k + _ao * (d_ + w_ / 2 - 0.03) + _n * 0.07, _ao, w_, _rng.uniform(0.08, 0.2), zj, zj + h_, 6)
            _n_hera += 1
        z_ += _rng.uniform(0.35, 1.3)
MEDIDAS["menagem_hera"] = {"tufos": _n_hera, "cunhal": [round(float(x), 2) for x in _k], "de_m": round(0.36 * (topo - pe), 1), "ate_m": round(topo - 2.6 - pe, 1)}
m.objeto("Torre_Menagem", "torre_menagem", ["pedra", "sombra", "telha", "capa_merlao", "ponta_merlao", "cunhal", "hera"], GRUPOS["Torre_Menagem"])
MEDIDAS["torre_menagem"] = {"topo_ameias": topo + ZREF, "cume": cume + ZREF, "pe": pe + ZREF, "chao": chao_med + ZREF,
                            "altura": cume - chao_med, "altura_ameias": topo - chao_med,
                            "planta": [float(np.linalg.norm(b[1] - b[0])), float(np.linalg.norm(b[2] - b[1]))]}
# Passadiço de madeira, plano, da porta da torre ao terraço (foto de drone DJI_0148): estrado de 1,5 m sobre
# duas vigas, guardas de ripado vertical com corrimão de 1,05 m dos dois lados e dois pares de esteios até à rocha.
m = Malha()
d = -PASS_D
w = np.array([-d[1], d[0]])
alvo = PASS_C + d * 3.6  # borda do terraço no MDS (49 m a partir de x -9,6)
L = float(np.linalg.norm(alvo - pm)) + 0.6  # entra 0,6 m no terraço
zd = porta_z
q0, q1 = pm - d * 0.05, pm + d * L
m.prisma([q0 - w * 0.75, q1 - w * 0.75, q1 + w * 0.75, q0 + w * 0.75], zd - 0.12, zd, 0, fundo=True)  # estrado
for sg in (-1, 1):
    m.prisma([q0 + w * (sg * 0.6 - 0.1), q1 + w * (sg * 0.6 - 0.1), q1 + w * (sg * 0.6 + 0.1), q0 + w * (sg * 0.6 + 0.1)], zd - 0.45, zd - 0.12, 0, fundo=True)  # vigas
    lado = w * sg * 0.7
    m.caixa((q0 + q1) / 2 + lado, d, L, 0.08, zd + 0.97, zd + 1.05, 0)  # corrimão
    m.caixa((q0 + q1) / 2 + lado, d, L, 0.06, zd + 0.08, zd + 0.14, 0)  # travessa de baixo
    for s_ in np.arange(0.15, L - 0.6, 0.22):  # ripas
        m.caixa(q0 + d * s_ + lado, d, 0.07, 0.03, zd, zd + 0.97, 0)
    for s_ in (0.0, L - 0.6):  # prumos das pontas
        m.caixa(q0 + d * (s_ + 0.06) + lado, d, 0.12, 0.12, zd, zd + 1.12, 0)
for s_ in (L * 0.33, L * 0.66):
    for sg in (-1, 1):
        q = q0 + d * s_ + w * sg * 0.6
        m.caixa(q, d, 0.2, 0.2, float(cota(*q)) - 0.3, zd - 0.45, 0)
m.objeto("Passadico", "passadico", ["madeira"], GRUPOS["Torre_Menagem"], uv=None)
# Terraço largo do lado de dentro da Porta da Traição, onde o passadiço chega (MDS: plataforma a 249,3 m entre a
# torre sul da porta e a muralha sudoeste, com a borda de x -13,5 / y -1 a x -9,5 / y -7). Antes faltava, e o
# passadiço acabava no ar.
m = Malha()
ter = [P(-16.4, -6.9), P(-12.6, -9.6), P(-9.3, -7.4), P(-13.4, -0.8), P(-16.6, -0.6)]  # anti-horário
# volta 3: a torre S da Traição vai agora até à face de dentro do pano; o terraço acaba nela
import shapely
_so_o, _so_d, _so_n = np.array([28.0, 82.0]), np.array([0.612, -0.791]), np.array([-0.791, -0.612])  # pano SO (n: fora)
_fora_so = shapely.Polygon([_so_o + _so_d * a_ + _so_n * b_ for a_, b_ in ((-30, -1.2), (30, -1.2), (30, 30), (-30, 30))])
# volta 3 (L19): a face do pano SO recuou; o terraço não passa para lá dela
_ter = shapely.Polygon(ter).difference(shapely.Polygon(torres["porta_traicao_s"])).difference(_fora_so)
_ter = max(getattr(_ter, "geoms", [_ter]), key=lambda g: g.area)
ter = np.array(shapely.geometry.polygon.orient(_ter, 1.0).exterior.coords)[:-1]
m.prisma(ter, min(float(cota(*q)) for q in ter) - 0.5, z_terraco + BAIXAR_ADARVE["muralha_sudoeste"], 0)  # desce com o adarve SO
m.objeto("Terraco_Traicao", "muralha_sudoeste", ["pedra_panos"], GRUPOS["Muralhas"])
MEDIDAS["passadico"] = {"comprimento": L, "cota": zd + ZREF, "terraco": z_terraco + BAIXAR_ADARVE["muralha_sudoeste"] + ZREF}


print("portas…")
# Porta principal (SIPA): por fora, arco quebrado; por dentro, o vão é de volta perfeita. Escadaria
# semicircular à frente, entre as duas torres. Aduelas e ombreiras em cantaria (fotografias).
m = Malha()
c, ang = PORTA_PRINCIPAL
u = np.array([math.cos(math.radians(ang + 90)), math.sin(math.radians(ang + 90))])  # ao longo do pano
out = np.array([u[1], -u[0]])
if out @ np.array([1.0, 0]) < 0:
    out, u = -out, -u
sole = float(np.median(cota(*np.array([c - out * 1.5, c, c - out * 0.5]).T)))
fora_ = float(cota(*(c + out * 4.0)))
adarve = MEDIDAS["muralha_nascente"]["adarve_mediano"] - ZREF
vao = min(distancia(np.array([c[0]]), np.array([c[1]]), torres[t_], True)[0][0] for t_ in ("porta_principal_n", "porta_principal_s"))
m.caixa(c - out * 0.2, u, 2 * vao + 0.6, 2.4, sole - 1.0, adarve, 0)
arco_quebrado(m, c + out * 1.0, u, out, 2.2, sole, 2.0, 1)
# folha de madeira forrada a chapa verde, com travessas escuras (revisão do perito, foto do Tiago a6f343ba)
m.caixa(c + out * 1.0, u, 1.6, 0.1, sole, sole + 2.6, 3)
for zt_ in (0.35, 1.0, 1.65, 2.3):
    m.caixa(c + out * 1.06, u, 1.56, 0.04, sole + zt_, sole + zt_ + 0.09, 1)
aduelas(m, c + out * 1.0, u, out, 2.2, sole, 2.0, 2, quebrado=True)
arco(m, c - out * 1.42, u, -out, 2.6, sole, 2.2, 0.1, 1)
aduelas(m, c - out * 1.42, u, -out, 2.6, sole, 2.2, 2)
n_deg = max(2, int(round((sole - fora_) / 0.3)))
for k in range(n_deg):  # degraus em meia-lua, de granito como os panos
    r_ = 1.4 + (k + 1) * 0.55
    z1 = sole - k * (sole - fora_) / n_deg
    arc = [c + out * 1.1 + (u * math.cos(a) + out * math.sin(a)) * r_ for a in np.linspace(0, math.pi, 25)]
    m.prisma(arc, fora_ - 0.5, z1, 0)
m.objeto("Porta_Principal", "porta_principal", ["pedra", "sombra", "cantaria", "madeira_verde"], GRUPOS["Portas"])
MEDIDAS["porta_principal"] = {"soleira": sole + ZREF, "chao_fora": fora_ + ZREF, "degraus": n_deg}
# Duas escadas estreitas e divergentes, junto à porta principal, sobem ao caminho de ronda (SIPA):
# encostadas à face de dentro dos panos nascente, uma para sul e outra para noroeste. Largura e
# arranque estimados; os degraus seguem o chão medido e acabam à cota do adarve medida.
m = Malha()
esc = {}
for pano, do_fim in (("muralha_nascente", True), ("muralha_nascente_norte", False)):
    pf = PERFIS[pano]
    lin, topo_ = pf[:, :2], ADARVES[pano]  # as escadas acabam à cota do adarve do pano
    if do_fim:
        lin, topo_ = lin[::-1], topo_[::-1]
    esp = PANOS[pano][1]
    eixo = desvio(lin, (esp / 2 + 0.55) * (-1 if do_fim else 1), False)  # dentro fica à esquerda do sentido original
    seg = np.linalg.norm(np.diff(eixo, axis=0), axis=1)
    acum = np.concatenate([[0], np.cumsum(seg)])
    def em(sv):
        j = int(np.clip(np.searchsorted(acum, sv) - 1, 0, len(seg) - 1))
        t = (sv - acum[j]) / max(seg[j], 1e-9)
        return eixo[j] + (eixo[j + 1] - eixo[j]) * t, unit(eixo[j + 1] - eixo[j]), topo_[j] + (topo_[j + 1] - topo_[j]) * t
    sv = 5.2  # arranca para lá da torre da porta
    degs = []
    p0, t0, _ = em(sv)
    z = float(cota(*p0))
    n = 0
    while True:
        p, t, tp = em(sv)
        alvo = tp
        z = min(z + 0.3, alvo)
        m.caixa(p + t * 0.17, t, 0.36, 1.1, float(cota(*p)) - 0.6, z, 0)
        q_ = lin[int(np.argmin(np.hypot(*(lin - p).T)))]
        degs.append((*(p + t * 0.17 + unit(p - q_) * 0.5), z))
        n += 1
        sv += 0.27  # escada íngreme, como as do castelo
        if z >= alvo - 0.01 or sv > acum[-1] - 0.8:  # o adarve medido subiu c. 1 m (16 nov.): a escada vai mais longe
            break
    guarda(MG, degs[::2] + [degs[-1]], 0, passo=1.2)  # do lado de fora da escada
    esc[pano] = {"degraus": n, "comprimento": round(n * 0.27, 1), "chega_ao_adarve": bool(z >= alvo - 0.01)}
m.objeto("Escadas_Adarve", "porta_principal", ["pedra"], GRUPOS["Portas"])
MG.objeto("Guardas_Adarve", "muralha_nascente", ["ferro_guarda"], GRUPOS["Muralhas"], uv=None)
MEDIDAS["escadas_adarve"] = esc
# Porta da Traição: arco quebrado entre as duas torres do pano poente (SIPA). Volta 3 (G22, G23; fotogrametria do
# Sketchfab, V12): a parede da porta fica RECUADA entre as torres, à face do pano (w = 0 no quadro T), num recuo aberto
# ao céu de 5,1 m (S) e 4,6 m (N); topo a 249,8 m, abaixo das torres. O vão tem 2,2 m de largura (s -0,8 a 1,4) e
# 2,5 m de altura livre, com a soleira a 239,5 m; à frente, no recuo, uma escada de 5 degraus sobe do chão da frente
# das torres até à soleira. Na 0.11 a parede estava 3,8 m à frente, quase à face das torres, sem degraus.
m = Malha()
u_ = -T_S  # ao longo da parede (como na 0.11: o exterior fica à direita de u_)
fora_t = -T_W
SOLEIRA_T, TOPO_PAREDE_T = 239.5 - ZREF, 249.8 - ZREF
LARG_T, ALT_T, S_VAO_T = 2.2, 2.5, 0.3
nasc_t = ALT_T - LARG_T * math.sin(math.pi / 3)  # o arco quebrado tem raio = largura
W_FRENTE_T = -5.5  # a escada começa à frente das torres (a frente da torre S está a w = -5,1)
chao_t = CHAO_TRAICAO  # chão da frente das torres (aplanar_traicao)
m.caixa(quadro_t(0.25, T_PAREDE / 2), T_S, 3.7, T_PAREDE, min(chao_t, SOLEIRA_T) - 1.5, TOPO_PAREDE_T, 0)
c_vao = quadro_t(S_VAO_T, 0.0)
arco_quebrado(m, c_vao, u_, fora_t, LARG_T, SOLEIRA_T, nasc_t, 1)
aduelas(m, c_vao, u_, fora_t, LARG_T, SOLEIRA_T, nasc_t, 2, quebrado=True, esp=0.42)
dentro_t = float(cota(*quadro_t(S_VAO_T, T_PAREDE + 0.6)))  # do lado de dentro o chão é mais alto
sole_in = max(SOLEIRA_T, dentro_t)
arco_quebrado(m, quadro_t(S_VAO_T, T_PAREDE), u_, T_W, LARG_T, sole_in, nasc_t, 1)
# Escada no recuo, do chão da frente das torres à soleira, a toda a largura do vão livre. Acabamento da volta 3 (revisão
# da forma, item 1): na fotogrametria o chão sobe de 237,1 (w -6) a 239,2 m (w -0,5) em degraus de c. 0,22 m, sem salto
# à entrada; antes eram 5 degraus de 0,35 m a começar 0,6 a 0,9 m acima do chão.
# 9 degraus iguais, de espelho entre 0,22 e 0,25 m, do chão até c. 0,15 m abaixo da soleira (que fica como peitoril da porta)
ESPELHO_T = float(np.clip((SOLEIRA_T - 0.15 - chao_t) / 9, 0.22, 0.25))
N_DEG_T = int(np.clip(round((SOLEIRA_T - 0.15 - chao_t) / ESPELHO_T), 4, 12))
for k in range(N_DEG_T):
    w0 = W_FRENTE_T + (0.0 - W_FRENTE_T) * k / N_DEG_T
    z1 = min(chao_t + ESPELHO_T * (k + 1), SOLEIRA_T)
    m.prisma(retangulo_t(-1.2, 1.7, w0, 0.05), chao_t - 0.8, z1, 0)
TOPO_ESCADA_T = min(chao_t + ESPELHO_T * N_DEG_T, SOLEIRA_T)
# L17 (volta 3): lápide retangular clara na frente da torre S (3,3 x 1,5 m, base a 239,7 m) e nicho em arco de 1,4 x 1,8 m
# na base da frente da torre N, ao meio (fotogrametria, V12). Volta 4 (revisão 3, L17): um merlão de ponta sobre a parede
# da porta, à face de fora, do topo (249,8) a 251,5 m, como na referência (V12: a ponta vê-se entre as torres).
_cm = quadro_t(0.25, 0.30)
merlao_corpo(m, _cm, T_S, MERLAO_M["largura"], 0.6, TOPO_PAREDE_T, TOPO_PAREDE_T + 1.15, 0)
_wm = np.array([-T_S[1], T_S[0]])
_q = [_cm + s1 * T_S * MERLAO_M["largura"] / 2 + s2 * _wm * 0.3 for s1, s2 in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
for _i in range(4):
    m.face([(*_q[_i], TOPO_PAREDE_T + 1.15), (*_q[(_i + 1) % 4], TOPO_PAREDE_T + 1.15), (*_cm, TOPO_PAREDE_T + 1.7)], 0)
MEDIDAS["traicao_merlao"] = {"centro": [round(float(v), 2) for v in _cm], "z": [round(TOPO_PAREDE_T + ZREF, 2), round(TOPO_PAREDE_T + 1.7 + ZREF, 2)]}
W_FS, W_FN = -5.1, -4.6
m.prisma(retangulo_t(-3.78 - 1.65, -3.78 + 1.65, W_FS - 0.07, W_FS + 0.05), 239.7 - ZREF, 241.2 - ZREF, 3)
c_ni = quadro_t(4.25, W_FN)
sole_ni = float(cota(*quadro_t(4.25, W_FN - 0.4)))
arco(m, c_ni, u_, fora_t, 1.4, sole_ni, 1.1, 0.1, 1)
aduelas(m, c_ni, u_, fora_t, 1.4, sole_ni, 1.1, 2, esp=0.3)
m.objeto("Porta_Traicao", "porta_traicao", ["pedra", "sombra", "cantaria", "lapide"], GRUPOS["Portas"])
MEDIDAS["porta_traicao"] = {"soleira": SOLEIRA_T + ZREF, "topo_arco": SOLEIRA_T + ALT_T + ZREF, "largura_vao": LARG_T,
                            "topo_parede": TOPO_PAREDE_T + ZREF, "chao_frente": chao_t + ZREF, "degraus": N_DEG_T,
                            "espelho_degrau": round(ESPELHO_T, 3), "topo_escada": round(TOPO_ESCADA_T + ZREF, 2), "degrau_soleira": round(SOLEIRA_T - TOPO_ESCADA_T, 2), "lapide": [3.3, 1.5, 239.7], "nicho": [1.4, 1.8, sole_ni + ZREF],
                            "recuo_s": 5.1, "recuo_n": 4.6, "vao_entre_torres": 2.9, "chao_dentro": dentro_t + ZREF}
# Muro com arco a noroeste (fotografia do Street View no Caminho do Castelo; LiDAR): troço de muro de
# granito que sai da face norte da torre noroeste, sobe para norte c. 16 m e vira para poente. A nuvem
# vê-o coberto de hera (classe vegetação, 4 a 6 m acima do chão) e o traçado foi lido nessa faixa. É
# rasgado por um arco de volta perfeita com aduelas onde o caminho do OSM o atravessa. Provavelmente
# o arranque da antiga cerca da vila.
# Volta 3 (G25; fotogrametria do Sketchfab, V15 e V16), no quadro M (origem na torre NO, s para NNO, w para ENE): o
# troço que sobe para norte é direito, com a face de fora a w = 1,65 e 2,6 m de espessura (crista de 2,7 m com o
# capeamento), crista plana a 239,5 m de s = 3,5 a 17,2; o arco tem 1,8 m de vão e 2,0 m de altura livre, centrado em
# s = 14,4. Na 0.11 o troço ia torto (face de w = 0,5 a 2,3), com 1,3 m de espessura e um arco de 2,6 x 3,4 m.
M_ORIGEM, M_S, M_W = np.array([20.5, 106.0]), np.array([-0.423, 0.906]), np.array([0.906, 0.423])
quadro_m = lambda s_, w_: M_ORIGEM + M_S * s_ + M_W * w_
m = Malha()
_w0, _w1 = P(-22.7, 34.3), P(-33.0, 34.6)  # o troço que vira para poente (como na 0.11)
_dw = _w1 - _w0
_tq = float(((2.95 - (_w0 - M_ORIGEM) @ M_W) / (_dw @ M_W)))
canto_m = _w0 + _dw * _tq  # o troço norte, a w = 2,95, encontra o troço poente
lin_m = densificar(np.array([quadro_m(0.3, 2.95), canto_m, _w1]), 0.5)
ss = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lin_m, axis=0), axis=1))])
L_ = float(ss[-1])
s_canto = float(np.linalg.norm(canto_m - quadro_m(0.3, 2.95)))
s_arco = 14.4 - 0.3  # centro do arco a s = 14,4 do quadro M (o troço norte é paralelo a s)
chao_m = np.array([float(cota(*q)) for q in lin_m])
topo_m = np.array([float(np.percentile(v, 70)) if len(v := celulas(centro=q, raio=0.7, sem_veg=False)) else np.nan for q in lin_m])
topo_m = np.where(np.isnan(topo_m) | (topo_m - chao_m < 2.5), chao_m + 4.5, topo_m)
from scipy.ndimage import median_filter, uniform_filter1d
topo_m = uniform_filter1d(median_filter(topo_m, 9, mode="nearest"), 7, mode="nearest")
topo_m = np.clip(topo_m, chao_m + 3.5, chao_m + 6.5)  # a hera engrossa a copa: o muro fica dentro do medido
CAPA_M = 0.18
LA_ = 1.8  # vão do arco (fotogrametria)
s0_, s1_ = s_arco - LA_ / 2, s_arco + LA_ / 2
ss_n = np.unique(np.concatenate([ss, [s0_, s1_]]))
lin_m = np.array([np.interp(ss_n, ss, lin_m[:, 0]), np.interp(ss_n, ss, lin_m[:, 1])]).T
topo_m = np.interp(ss_n, ss, topo_m)
ss = ss_n
sm_ = (lin_m - M_ORIGEM) @ M_S  # s do quadro M em cada vértice
# crista plana a 239,5 m (topo do capeamento) de s = 3,5 a 17,2, com 1 m de transição para o medido
peso_ = np.clip(np.minimum(sm_ - 2.5, 18.2 - sm_), 0, 1) * (ss <= s_canto + 1e-6)
topo_m = topo_m * (1 - peso_) + (239.5 - ZREF - CAPA_M) * peso_
chao_m = np.array([float(cota(*q)) for q in lin_m])
# meia espessura por vértice: 1,3 m no troço norte, a afinar para 0,65 m (a da 0.11) nos 3 m depois do canto
hw_m = 1.3 - 0.65 * np.clip((ss - s_canto) / 3.0, 0, 1)
nrm_m = desvio(lin_m, 1.0) - lin_m  # normal à esquerda em cada vértice (com mitra)
pa_ = np.array([np.interp(s_arco, ss, lin_m[:, 0]), np.interp(s_arco, ss, lin_m[:, 1])])
i_a = int(np.searchsorted(ss, s_arco)) - 1
d_ = unit(lin_m[i_a + 1] - lin_m[i_a])
nm_ = np.array([-d_[1], d_[0]])
esp_m = 2 * float(np.interp(s_arco, ss, hw_m))
sole_a = float(cota(*pa_))
for i in range(len(ss) - 1):
    a, b = lin_m[i], lin_m[i + 1]
    na, nb = nrm_m[i], nrm_m[i + 1]
    ha, hb = hw_m[i], hw_m[i + 1]
    if not (s0_ - 1e-6 <= ss[i] and ss[i + 1] <= s1_ + 1e-6):  # sobre o vão, o muro só existe acima do arco
        m.prisma([a - na * ha, b - nb * hb, b + nb * hb, a + na * ha],
                 [chao_m[i] - 1.0, chao_m[i + 1] - 1.0, chao_m[i + 1] - 1.0, chao_m[i] - 1.0],
                 [topo_m[i], topo_m[i + 1], topo_m[i + 1], topo_m[i]], 0)
    ga, gb = ha + 0.06, hb + 0.06
    m.prisma([a - na * ga, b - nb * gb, b + nb * gb, a + na * ga],  # capeamento de lajes, um pouco saliente
             [topo_m[i], topo_m[i + 1], topo_m[i + 1], topo_m[i]], [topo_m[i] + CAPA_M, topo_m[i + 1] + CAPA_M, topo_m[i + 1] + CAPA_M, topo_m[i] + CAPA_M], 2)
# o arco vazado: tímpanos das duas faces (do arco até ao topo), intradorso e ombreiras até ao chão
NASC_A = 2.0 - LA_ / 2  # 2,0 m de altura livre
zn_a = sole_a + NASC_A
r_a = LA_ / 2
zt_a = float(np.interp(s_arco, ss, topo_m))
arcos_ = [(math.cos(math.pi * (1 - k / 16)), math.sin(math.pi * (1 - k / 16))) for k in range(17)]
for sg in (1, -1):
    o = pa_ + sg * nm_ * (esp_m / 2)
    for (c0_, s0__), (c1_, s1__) in zip(arcos_[:-1], arcos_[1:]):
        p0, p1 = o + d_ * r_a * c0_, o + d_ * r_a * c1_
        m.face([(*p0, zn_a + r_a * s0__), (*p1, zn_a + r_a * s1__), (*p1, zt_a), (*p0, zt_a)], 0)
for (c0_, s0__), (c1_, s1__) in zip(arcos_[:-1], arcos_[1:]):  # intradorso
    p0, p1 = pa_ + d_ * r_a * c0_, pa_ + d_ * r_a * c1_
    m.face([(*(p0 - nm_ * esp_m / 2), zn_a + r_a * s0__), (*(p1 - nm_ * esp_m / 2), zn_a + r_a * s1__),
            (*(p1 + nm_ * esp_m / 2), zn_a + r_a * s1__), (*(p0 + nm_ * esp_m / 2), zn_a + r_a * s0__)], 0)
for x_ in (-r_a, r_a):  # ombreiras: dos lados do vão, do chão à nascença
    q_ = pa_ + d_ * x_
    m.face([(*(q_ - nm_ * esp_m / 2), sole_a - 1.0), (*(q_ + nm_ * esp_m / 2), sole_a - 1.0),
            (*(q_ + nm_ * esp_m / 2), zn_a), (*(q_ - nm_ * esp_m / 2), zn_a)], 0)
for sg in (1, -1):
    aduelas(m, pa_ + sg * nm_ * (esp_m / 2), d_, sg * nm_, LA_, sole_a, NASC_A, 2, esp=0.36, saliencia=0.06)
m.objeto("Muro_Arco", "muro_arco", ["pedra_panos", "sombra", "cantaria"], GRUPOS["Muralhas"])
MEDIDAS["muro_arco"] = {"comprimento": L_, "altura": [float(np.min(topo_m - chao_m)), float(np.max(topo_m - chao_m))],
                        "soleira_arco": sole_a + ZREF, "arco_a_m_da_torre": s_arco, "vao_arco": LA_,
                        "altura_livre_arco": NASC_A + LA_ / 2, "espessura_troco_norte": 2.6,
                        "crista_troco_norte": 239.5}

# Penedos de granito à vista ao pé das muralhas e no pátio (G11; fotos 005/DJI_0148, 026, 033 e 041). Posições
# tiradas das fotos com as câmaras afinadas de V05 e V04 (raio da câmara contra o chão da 0.10); tamanhos pelas fotos.
# Cada penedo é uma esfera deformada, achatada, metida 0,5 m no chão.


def penedo(m, c, rx, ry, rz, semente, rot=0.0, mat=0, bojo=1.0):
    """Penedo de granito arredondado (volta 2, revisão 1: 'bolas' de granito, como nas fotos 005, 022 a 026): esferoide
    de 16 x 9 secções com ondulação suave de baixa frequência e uma diaclase (sulco) que o atravessa. Com bojo < 1 o
    perfil fica mais cheio (flancos a pique e topo largo e redondo), para os penedos altos e estreitos não parecerem ovos."""
    rr = np.random.default_rng(semente)
    zb = float(cota(*c))
    nu, nv = 16, 9
    ca, sa = math.cos(rot), math.sin(rot)
    fa, fb, fc = rr.uniform(0, 2 * math.pi, 3)
    ud = rr.uniform(0, 2 * math.pi)  # rumo da diaclase
    pts = []
    for iv in range(nv + 1):
        v = -0.30 * math.pi / 2 + (math.pi / 2 * 1.22) * iv / nv
        for iu in range(nu):
            u = 2 * math.pi * iu / nu
            f = 1 + 0.09 * math.sin(2 * u + fa) + 0.05 * math.sin(3 * u + fb + 0.6 * iv) + 0.03 * math.sin(5 * u + fc)
            f -= 0.07 * math.exp(-((math.sin((u - ud) / 1.0)) / 0.12) ** 2) * (iv > 2)  # sulco da diaclase
            x, y = rx * math.cos(v) * math.cos(u) * f, ry * math.cos(v) * math.sin(u) * f
            sv = math.sin(v) if bojo == 1.0 else math.copysign(abs(math.sin(v)) ** bojo, v)
            zz = rz * (sv + 0.32) / 1.32 * (1 + 0.04 * math.sin(2 * u + fb))
            pts.append((c[0] + ca * x - sa * y, c[1] + sa * x + ca * y, zb - 0.5 + zz))
    for iv in range(nv):
        for iu in range(nu):
            a, b = iv * nu + iu, iv * nu + (iu + 1) % nu
            m.face([pts[a], pts[b], pts[b + nu], pts[a + nu]], mat)
    m.face([pts[nv * nu + iu] for iu in range(nu)], mat)
    m.face([pts[iu] for iu in range(nu)][::-1], mat)


def penedo_partido(m, c, rx, ry, topo, semente, rot=0.0, sobe=None, fator=0.7, mat_cima=0, mat_baixo=1):
    """Penedo de granito partido (volta 3): casco convexo de anéis de pontos irregulares (faces e arestas), topo achatado,
    cortado em dois blocos por uma diaclase quase vertical (0,12 m de fenda). Com `sobe` (direção na cena), o topo desce
    para o lado contrário até `fator` da altura (dorso que sobe contra a muralha). Musgo (mat_baixo) só no metro de baixo."""
    from scipy.spatial import ConvexHull
    rr = np.random.default_rng(semente)
    ca, sa = math.cos(rot), math.sin(rot)
    ang = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    rim = np.stack([c[0] + ca * rx * np.cos(ang) - sa * ry * np.sin(ang), c[1] + sa * rx * np.cos(ang) + ca * ry * np.sin(ang)], 1)
    zb = float(np.min(cota(*rim.T)))  # o pé mais baixo à volta
    H = topo - zb
    pts = []
    # anéis com bastantes pontos: arestas e faces largas de granito gasto, não um poliedro de poucas faces (a lição da
    # volta 1: «penedos facetados»)
    for h, f, n_ in ((-0.6 / max(H, 1), 0.98, 12), (0.0, 1.0, 13), (0.3, 0.98, 13), (0.55, 0.92, 12), (0.75, 0.80, 11),
                     (0.9, 0.62, 9), (1.0, 0.36, 6)):
        a0 = rr.uniform(0, 2 * math.pi)
        for a in a0 + np.linspace(0, 2 * math.pi, n_, endpoint=False) + rr.uniform(-0.25, 0.25, n_):
            k_ = f * rr.uniform(0.86, 1.08)
            x, y = rx * k_ * math.cos(a), ry * k_ * math.sin(a)
            px, py = c[0] + ca * x - sa * y, c[1] + sa * x + ca * y
            g = 1.0
            if sobe is not None:
                u = ((px - c[0]) * sobe[0] + (py - c[1]) * sobe[1]) / max(rx, ry)
                g = fator + (1 - fator) * float(np.clip((u + 1) / 2, 0, 1))
            pts.append((px, py, zb + H * h * g + (rr.uniform(-0.08, 0.08) * H if 0 < h < 1 else 0)))
    pts = np.array(pts)
    a = rr.uniform(0, math.pi)
    nrm = np.array([math.cos(a), math.sin(a), rr.uniform(-0.15, 0.15)])
    nrm /= np.linalg.norm(nrm)
    off = rr.uniform(-0.2, 0.2) * min(rx, ry)  # a diaclase não passa exatamente pelo meio
    c3 = pts.mean(0) + nrm * off
    hull = ConvexHull(pts)
    corte = []
    for sx in hull.simplices:  # interseções das arestas do casco com o plano da diaclase
        for i, j in ((0, 1), (1, 2), (2, 0)):
            da, db = (pts[sx[i]] - c3) @ nrm, (pts[sx[j]] - c3) @ nrm
            if da * db < 0:
                corte.append(pts[sx[i]] + (pts[sx[j]] - pts[sx[i]]) * (da / (da - db)))
    for lado in (1, -1):
        q = [p_ for p_ in pts if lado * ((p_ - c3) @ nrm) > 0] + corte
        q = np.array(q) + nrm * lado * 0.06
        if len(q) < 4:
            continue
        hb = ConvexHull(q)
        cen = q.mean(0)
        for sx in hb.simplices:
            tri = q[sx]
            nf = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            if nf @ (tri.mean(0) - cen) < 0:
                tri = tri[::-1]
            m.face([tuple(v_) for v_ in tri], mat_baixo if tri[:, 2].mean() < zb + 1.0 else mat_cima, fixa=True)
    return zb


m = Malha()
mp = Malha()
PENEDOS = lista_penedos()
for k, (c_, rx_, ry_, rz_, rot_, *bojo_) in enumerate(PENEDOS):
    if bojo_ and isinstance(bojo_[0], dict):
        penedo_partido(mp, np.array(c_, float), rx_, ry_, rz_, 70 + k, rot_, sobe=bojo_[0]["sobe"])
    else:
        penedo(m, np.array(c_, float), rx_, ry_, rz_, 70 + k, rot_, bojo=bojo_[0] if bojo_ else 1.0)
mp.objeto("Penedos_Poente", "muralha_sudoeste", ["penedo_limpo", "penedo"], GRUPOS["Muralhas"])
# Escada exterior de pedra ao pé da torre S (005, 026): bloco de alvenaria em degraus que desce do pé da torre para
# sueste, pela rocha
e0, e1 = np.array([63.3, 59.0]), np.array([71.1, 54.7])
de_ = unit(e1 - e0)
z_top = float(cota(*e0)) + 0.2
L_e = float(np.linalg.norm(e1 - e0))
n_e = max(4, int(round((z_top - float(cota(*e1))) / 0.22)))
for k in range(n_e):
    q = e0 + de_ * (L_e * (k + 0.5) / n_e)
    m.caixa(q, de_, L_e / n_e + 0.02, 1.4, float(cota(*q)) - 0.6, z_top - k * (z_top - float(cota(*e1))) / n_e, 1)
# G11 (volta 2, revisão 1): arco entaipado ao pé da face sul da torre S, entre os penedos (022 a 025): arco de volta
# perfeita com aduelas, tapado por alvenaria recuada 0,12 m
M_, t_, n_ = arco_torre_sul()
c_arco = M_ - t_ * 1.2
z_arco = float(cota(*c_arco)) + 0.1
m.caixa(c_arco, t_, 1.7, 0.1, z_arco - 0.6, z_arco + 1.4 + 0.85, 2)  # o enchimento de alvenaria, 0,05 m fora da face
aduelas(m, c_arco, t_, n_, 1.7, z_arco, 1.4, 1, esp=0.32, saliencia=0.17)  # aduelas 0,17 m fora da face
m.objeto("Penedos", "muralha_sul", ["penedo", "pedra", "pedra_panos"], GRUPOS["Muralhas"])
MEDIDAS["arco_entaipado_torre_sul"] = {"centro": [round(float(c_arco[0]), 2), round(float(c_arco[1]), 2)], "soleira": z_arco + ZREF}
MEDIDAS["penedos"] = {"n": len(PENEDOS), "escada_torre_sul_degraus": n_e}

print("paço, igreja e estátua…")
PACO_EXT, PACO_PAT = paco()
IGREJA = igreja()
estatua()
terreiro_estatua()

print("vila…")
proprios = {"f4db2746", "cb136145", "0939c270", "739e68f7"}
CASTELO = CONTORNO
evitar = [CASTELO, PACO_EXT, IGREJA]
m = Malha()
pegadas = []
n_med = 0


def recortar(poly):
    """Corta pela borda da maqueta os edifícios que a atravessam (o centro tem de ficar dentro)."""
    import shapely
    if np.hypot(*poly.mean(0)) > RAIO - 4:
        return None
    if np.hypot(*poly.T).max() <= RAIO - 1:
        return poly
    g = shapely.Polygon(poly).intersection(shapely.Point(0, 0).buffer(RAIO - 1.0, 64))
    if g.geom_type != "Polygon" or g.area < 12:
        return None
    b = np.array(g.exterior.coords)[:-1]
    return b if area(b) > 0 else b[::-1]


def livre(poly):
    c = poly.mean(0)
    for z in evitar:
        if dentro(c[0], c[1], z) or distancia(poly[:, 0], poly[:, 1], z, True)[0].min() < 1.5:
            return False
    return np.linalg.norm(c - ESTATUA) > 4


for f in F["edificios"]:
    if f["id"][:8] in proprios or f["geometria"]["type"] != "Polygon":
        continue
    poly = recortar(geom(f))
    if poly is None or not livre(poly):
        continue
    h = f.get("altura") or ((f.get("pisos") or 2) * 3.0 + 0.6)
    n_med += casa(m, poly, h)[1]
    pegadas.append(poly)
n_osm = len(pegadas)
for c_ in json.loads((AQUI / "dados" / "casas.json").read_text()):
    poly = np.array(c_["planta"], float)
    if area(poly) < 0:
        poly = poly[::-1]
    poly = recortar(poly)
    if poly is None or not livre(poly):
        continue
    n_med += casa(m, poly, 6.0)[1]
    pegadas.append(poly)
m.objeto("Edificios_Vila", "vila", ["cinza_viz", "cinza_viz"], GRUPOS["Vila"], uv=None)
MEDIDAS["vila"] = {"edificios": len(pegadas), "do_osm": n_osm, "do_lidar": len(pegadas) - n_osm, "medidos": n_med, "cobertura_plana_concavas": int(CASAS_GENERICO[0])}

print("caminhos…")
# As ruas, os passeios e os carreiros são agora classes do chão (chao.py -> objetos Chao_<classe>), assentes no próprio
# terreno: já não há fitas por cima dele. Ficam só os eixos das ruas de automóveis do OSM, para tirar da faixa os
# troncos das árvores de arruamento (vegetação, abaixo).
LARG = {"primary": 7, "secondary": 7, "tertiary": 6, "residential": 5, "unclassified": 4.5, "service": 3.5}
RUAS = []  # troços de asfalto (eixo, largura): nenhuma árvore fica com o tronco na faixa
for f in F["caminhos"]:
    if f["subtipo"] != "road" or f["geometria"]["type"] != "LineString" or f["classe"] not in LARG:
        continue
    lw = LARG[f["classe"]]
    linha = geom(f)
    pts = [linha[0]]
    for a, b in zip(linha[:-1], linha[1:]):
        k = max(1, int(np.linalg.norm(b - a) / 2.0))
        pts += [a + (b - a) * t for t in np.linspace(0, 1, k + 1)[1:]]
    pts = np.array(pts)
    ok = np.hypot(*pts.T) < RAIO - 1.5
    for z in evitar:
        ok &= ~dentro(pts[:, 0], pts[:, 1], z) & (distancia(pts[:, 0], pts[:, 1], z, True)[0] > lw / 2 + 0.8)
    troco = []
    for i, (p, k) in enumerate(zip(pts, ok)):
        if k:
            troco.append(p)
        if (not k or i == len(pts) - 1) and len(troco) > 1:
            RUAS.append((np.array(troco), lw))
        if not k:
            troco = []

print("vegetação…")
print("vegetação…")


ico1, ico1f = arvore_modelo(1)
ico2, ico2f = arvore_modelo(2)
mv, mf, mc = [], [], []


def _lobo(cx, cy, cz, rx, rz, cor, base, topo, grande, irregular):
    """Um lobo da copa: esfera achatada e deformada, com a cor a escurecer para baixo (sombra própria)."""
    v0, f0 = (ico2, ico2f) if grande else (ico1, ico1f)
    b = len(mv)
    jit = rng.normal(0, irregular, v0.shape)
    pts = (v0 + jit) * np.array([rx, rx, rz]) + np.array([cx, cy, cz])
    mv.extend(map(tuple, pts))
    mf.extend([[b + i for i in fa] for fa in f0])
    t = np.clip((pts[:, 2] - base) / max(topo - base, 0.1), 0, 1)
    luz = 0.62 + 0.5 * t ** 0.8
    mc.extend(map(tuple, np.clip(np.array(cor)[None, :] * luz[:, None], 0, 1)))


def plantar(x, y, z, raio, alt, copa_cor, tronco=1.0, oliveira=False):
    """Árvore com a posição, o topo e o raio de copa medidos; a forma da copa é esquemática:
    um lobo principal e, nas maiores, dois a quatro lobos à volta, como nas maquetas de referência."""
    b = len(mv)
    rt = 0.12 + 0.035 * raio
    # tronco: prisma de 6 lados, a afinar para cima
    for k in range(6):
        a = 2 * math.pi * k / 6
        mv.append((x + rt * math.cos(a), y + rt * math.sin(a), z - 0.3))
        mv.append((x + 0.7 * rt * math.cos(a), y + 0.7 * rt * math.sin(a), z + tronco + alt * 0.4))
    for k in range(6):
        j = (k + 1) % 6
        mf.append([b + 2 * k, b + 2 * j, b + 2 * j + 1, b + 2 * k + 1])
    mc.extend([(0.36, 0.28, 0.2)] * 12)
    base, topo = z + tronco, z + tronco + alt
    sh = 0.88 + 0.24 * rng.random()
    cor = tuple(np.clip(np.array(copa_cor) * sh, 0, 1))
    irregular = 0.11 if oliveira else 0.06
    n = 1 if raio < 1.8 else (3 if raio < 3.2 else 4)
    if n == 1:
        _lobo(x, y, base + alt / 2, raio, alt / 2, cor, base, topo, False, irregular)
        return
    # lobo principal, um pouco abaixo do topo medido, e lobos menores à volta sem passar do raio medido
    _lobo(x, y, topo - alt * 0.42, raio * 0.68, alt * 0.42, cor, base, topo, raio > 3, irregular)
    a0 = rng.random() * 2 * math.pi
    for k in range(n):
        a = a0 + 2 * math.pi * k / n + rng.normal(0, 0.3)
        d = raio * (0.4 + 0.08 * rng.random())
        rl = raio * (0.5 + 0.08 * rng.random())
        zl = base + alt * (0.36 + 0.12 * rng.random())
        c2 = tuple(np.clip(np.array(cor) * (0.92 + 0.14 * rng.random()), 0, 1))
        _lobo(x + d * math.cos(a), y + d * math.sin(a), zl, rl, min(rl, alt * 0.36), c2, base, topo, False, irregular)


# Copas medidas no LiDAR (lidar.py): posição, topo e raio de cada árvore; a forma é esquemática.
ARV = LID["arvores"]
n_arv = 0
n_cruz = 0


def a_atravessar(vs, limite=0.05):
    """Como o técnico: fração de vértices da copa acima do chão e abaixo do topo da obra na mesma vertical."""
    from mathutils import Vector
    if OBRA.bvh is None or not vs:
        return False
    from matplotlib.path import Path as Caminho
    vs = vs[::max(1, len(vs) // 120)]
    xy = np.array([(vx, vy) for vx, vy, _ in vs])
    casa_ = np.zeros(len(vs), bool)
    for pg in pegadas:  # telhados da vila: o BVH de n-ágonos côncavos deixa buracos onde o GLB tem telhado
        if np.abs(xy - pg.mean(0)).min() < 40:
            casa_ |= Caminho(pg).contains_points(xy, radius=-0.3)
    n = 0
    for k, (vx, vy, vz) in enumerate(vs):
        if vz <= float(cota(vx, vy)) + 0.3:
            continue
        hit = OBRA.bvh.ray_cast(Vector((vx, vy, 600.0)), Vector((0, 0, -1)))
        if casa_[k] or (hit[0] is not None and vz < hit[0].z - 0.3):
            n += 1
    return n / len(vs) > limite
OBRA = Obra(excluir=("Terreno", "Base", "Vegetacao", "Caminhos", "Chao_"))  # copas fora de muros, casas e paço
n_rua = 0
for x, y, topo, _, r in ARV:
    if np.hypot(x, y) > RAIO - 2:
        continue
    z = float(cota(x, y))
    h = float(topo) - ZREF - z
    if h < 2.0:
        continue
    r = float(np.clip(r, 1.0, 6.0))
    alt = float(np.clip(h * 0.62, 1.4, 2.6 * r))
    if np.hypot(x - ESTATUA[0], y - ESTATUA[1]) < 3.5 or dentro(x, y, TERREIRO):
        continue  # a estátua é classificada como vegetação na nuvem de pontos: não é árvore; o terreiro é lajeado
    if any(dentro(x, y, z_) for z_ in evitar):
        continue  # copas sobre os telhados ou dentro do castelo: o LiDAR mede-as, mas são poucas e escondem o monumento
    # Árvores de arruamento: o LiDAR mede a copa, que pende sobre a estrada; o tronco fica no passeio, à
    # beira da faixa de asfalto (auditoria de novembro de 2026: troncos no meio da estrada, a norte).
    for t_, lw_ in RUAS:
        d_, _, _ = distancia(np.array([x]), np.array([y]), t_)
        if d_[0] < lw_ / 2 + 0.6:
            k_ = int(np.argmin(np.hypot(t_[:, 0] - x, t_[:, 1] - y)))
            a_, b_ = t_[max(k_ - 1, 0)], t_[min(k_ + 1, len(t_) - 1)]
            u_ = (b_ - a_) / (np.linalg.norm(b_ - a_) or 1.0)
            n_ = np.array([-u_[1], u_[0]])
            lado = 1.0 if (np.array([x, y]) - t_[k_]) @ n_ >= 0 else -1.0
            off = (np.array([x, y]) - t_[k_]) @ n_
            x, y = (np.array([x, y]) + n_ * (lado * (lw_ / 2 + 0.9) - off)).tolist()
            z = float(cota(x, y))
            h = float(topo) - ZREF - z
            n_rua += 1
            break
    if any(dentro(x, y, pg) for pg in pegadas):
        continue  # tronco dentro de uma casa da vila (técnico: árvore a atravessar obra)
    # Troncos nus de 15–20 m não batem com as fotografias do monte: o tronco fica no máximo a 35 % da altura,
    # e nunca acima de 5 m; a copa desce até lá
    tronco_ = min(max(h - alt, 0.6), 0.35 * h, 5.0)
    alt = max(h - tronco_, 1.4)
    aj = OBRA.ajustar(float(x), float(y), z, h, r, alt, 99.0)
    if aj is None:
        continue
    r, alt, tronco_ = aj
    r = min(r, RAIO - 0.6 - float(np.hypot(x, y)))  # a copa não sai da peana (técnico)
    if r < 1.0:
        continue
    cor = (0.30, 0.38, 0.22) if rng.random() < 0.65 else (0.42, 0.47, 0.30)
    n0_ = (len(mv), len(mf), len(mc))
    plantar(float(x), float(y), z, r, alt, cor, tronco=tronco_)
    if a_atravessar(mv[n0_[0]:]):  # copa debaixo de um beirado ou encostada a um muro: não se planta
        del mv[n0_[0]:], mf[n0_[1]:], mc[n0_[2]:]
        n_cruz += 1
        continue
    n_arv += 1
MEDIDAS["vegetacao"] = {"arvores": n_arv, "encolhidas": OBRA.encolhidas, "retiradas": OBRA.retiradas, "tiradas_da_estrada": n_rua, "a_atravessar_obra": n_cruz}

me = bpy.data.meshes.new("vegetacao")
me.from_pydata(mv, [], mf)
me.update()
me.shade_smooth()  # copas redondas, sem facetas
cl = np.array(mc) ** 2.2
ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
ca.data.foreach_set("color", np.hstack([cl, np.ones((len(cl), 1))]).astype(np.float32).ravel())
me.color_attributes.active_color = ca
novo_objeto("Vegetacao", me, "vegetacao", mat="arvore", pai=GRUPOS["Vegetacao"])


(AQUI / "saida").mkdir(exist_ok=True)
np.savez(AQUI / "saida" / "perfis.npz", **PERFIS)
from kit import polyhaven  # noqa: E402
MEDIDAS["texturas_polyhaven"] = polyhaven.aplicar(excluir={"chao_calcada"})  # a calçada fica (desenhada pelas fotos); madeira, ferro, telha, reboco e chão com fotos (21 dez. 2026)
MEDIDAS["texturas_foto"] = fontes_fotos()  # créditos da foto de pedra
(AQUI / "dados" / "medidas.json").write_text(json.dumps(_arred(MEDIDAS), ensure_ascii=False, indent=1))
print(json.dumps(_arred(MEDIDAS), ensure_ascii=False))

# ---------------------------------------------------------------- exportação

SAIDA.mkdir(parents=True, exist_ok=True)
(AQUI / "saida").mkdir(exist_ok=True)
glb = AQUI / "saida" / "guimaraes-bruto.glb"
props = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
opcoes = dict(
    filepath=str(glb), export_format="GLB", export_extras=True, export_yup=True, export_apply=True,
    export_draco_mesh_compression_enable=True, export_draco_mesh_compression_level=7,
    export_draco_position_quantization=15, export_draco_normal_quantization=10,
    export_draco_texcoord_quantization=12, export_draco_color_quantization=8,
    export_image_format="JPEG", export_jpeg_quality=82,
)
if "export_vertex_color" in props:
    opcoes["export_vertex_color"] = "ACTIVE"
if "export_active_vertex_color_when_no_material" in props:
    opcoes["export_active_vertex_color_when_no_material"] = True
bpy.ops.export_scene.gltf(**{k: v for k, v in opcoes.items() if k in props})
print("GLB:", glb, round(glb.stat().st_size / 1e6, 2), "MB")
# O bpy do PyPI não traz o Draco: comprime-se com o glTF Transform.
import subprocess  # noqa: E402

final = SAIDA / "guimaraes.glb"
subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "draco", str(glb), str(final)], check=True)
# texturas JPEG -> WebP (pipeline/kit/webp.py), sem tocar na geometria Draco
subprocess.run([sys.executable, str(Path(__file__).resolve().parents[2] / "kit" / "webp.py"), str(final)], check=True)
print("GLB Draco:", final, round(final.stat().st_size / 1e3), "kB")
if "--blend" in sys.argv:
    bpy.ops.wm.save_as_mainfile(filepath=str(AQUI / "guimaraes.blend"))

# ---------------------------------------------------------------- capa e vistas de verificação

if "--vistas" in sys.argv:
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--amostras=")), 24))
    sc.cycles.use_denoising = True
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Base Contrast" if "AgX - Base Contrast" in [l.identifier for l in sc.view_settings.bl_rna.properties["look"].enum_items] else "None"
    w = bpy.data.worlds.new("mundo")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.80, 0.76, 0.68, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.65
    sol = bpy.data.lights.new("sol", "SUN")
    sol.energy = 3.6
    sol.angle = math.radians(3)
    so = bpy.data.objects.new("sol", sol)
    sc.collection.objects.link(so)
    # sol a noroeste, como no relevo do atlas (azimute 315°, 50° de altura)
    from mathutils import Euler, Vector
    ALVO = float(cota(*P(0, 0)))
    alvo = Vector((0, 0, ALVO + 4))
    d = Vector((-math.sin(math.radians(45)), math.cos(math.radians(45)), 0)) * math.cos(math.radians(50))
    d.z = math.sin(math.radians(50))
    so.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    cam = bpy.data.cameras.new("cam")
    co = bpy.data.objects.new("cam", cam)
    sc.collection.objects.link(co)
    sc.camera = co
    pasta = AQUI / "vistas"
    pasta.mkdir(exist_ok=True)

    SO = next((a_.split("=")[1].split(",") for a_ in sys.argv if a_.startswith("--so=")), None)

    def vista(nome, azimute, elev, dist, lente=50, orto=None, res=(1200, 800), destino=None, alvo_z=None, alvo_xy=(0, 0)):
        if SO and nome not in SO:
            return
        a, e = math.radians(azimute), math.radians(elev)
        al = Vector((alvo_xy[0], alvo_xy[1], alvo.z if alvo_z is None else alvo_z))
        pos = al + Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))) * dist
        co.location = pos
        co.rotation_euler = (al - pos).to_track_quat("-Z", "Y").to_euler()
        if orto:
            cam.type = "ORTHO"
            cam.ortho_scale = orto
        else:
            cam.type = "PERSP"
            cam.lens = lente
        cam.clip_end = 5000
        sc.render.resolution_x, sc.render.resolution_y = res
        sc.render.filepath = str(destino or (pasta / f"{nome}.jpg"))
        bpy.ops.render.render(write_still=True)
        print("vista", nome)

    so_capa = "--capa" in sys.argv
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 84
    CAST = P(2, -2)
    zc = float(cota(*CAST))
    vista("capa", 215, 30, 470, lente=50, res=(1280, 800), destino=SAIDA / "capa.jpg", alvo_xy=tuple(CAST * 0.55 + P(-47, -150) * 0.45), alvo_z=zc - 22)
    if not so_capa:
        vista("topo", 180, 89.9, 400, orto=330, res=(1100, 1100))
        vista("norte", 0, 30, 380)
        vista("sul", 180, 30, 380)
        vista("nascente", 90, 30, 380)
        vista("poente", 270, 30, 380)
        vista("castelo_so", 200, 28, 150, lente=50, alvo_xy=tuple(CAST), alvo_z=zc + 6)
        vista("castelo_ne", 40, 25, 150, lente=50, alvo_xy=tuple(CAST), alvo_z=zc + 6)
        vista("castelo_rente", 245, 6, 90, lente=35, alvo_xy=tuple(CAST), alvo_z=zc + 8)
        vista("porta_principal", 75, 8, 45, lente=35, alvo_xy=tuple(P(20, 6)), alvo_z=zc + 6)
        vista("escadas_adarve", 185, 50, 30, lente=28, alvo_xy=tuple(P(15, 4)), alvo_z=zc + 3)
        vista("escada_sul", 200, 35, 16, lente=28, alvo_xy=tuple(P(16, -4)), alvo_z=zc + 3)
        zs_ = MEDIDAS["muralha_sul"]["adarve_mediano"] - ZREF
        vista("patio_adarve", 300, 4, 17, lente=28, alvo_xy=tuple(P(12, -24)), alvo_z=zs_ + 1.2)
        vista("muro_arco", 75, 6, 20, lente=28, alvo_xy=tuple(pa_), alvo_z=sole_a + 3.5)
        ze_ = MEDIDAS["estatua"]["chao"] - ZREF + MEDIDAS["estatua"]["pedestal"]
        az_e = math.degrees(math.atan2(PACO_U[1], -PACO_U[0]))  # para onde olha a figura (ver estatua())
        vista("estatua_perto", az_e + 25, 4, 6.5, lente=50, alvo_xy=tuple(ESTATUA), alvo_z=ze_ + 1.15)
        vista("estatua_tras", az_e + 200, 6, 6.5, lente=50, alvo_xy=tuple(ESTATUA), alvo_z=ze_ + 1.15)
        zt_ = MEDIDAS["paco"]["cumeeiras"] - ZREF
        vista("paco_chamines", 204, 40, 34, lente=50, alvo_xy=tuple(PACO_O + PACO_U * 30 + PACO_V * 6), alvo_z=zt_ - 3)
        vista("paco_cima", 204, 62, 150, lente=50, alvo_xy=tuple(PACO_O + PACO_U * 30 + PACO_V * 30), alvo_z=zt_ - 8)
        vista("paco_aereo", 200, 38, 170, lente=50, alvo_xy=tuple(P(-47, -162)), alvo_z=float(cota(*P(-47, -162))) + 10)
        vista("paco_estatua", 305, 10, 110, lente=35, alvo_xy=tuple(P(-60, -145)), alvo_z=float(cota(*P(-60, -145))) + 9)
        vista("igreja_fachada", 248, 10, 38, lente=35, alvo_xy=tuple(P(-52, -78)), alvo_z=float(cota(*P(-52, -78))) + 4)
        PC = puv(30, 31)
        zp_ = float(cota(*PC))
        vista("paco_frente", 294, 42, 150, lente=50, alvo_xy=tuple(PC), alvo_z=zp_ + 12)
        vista("paco_patio", 294, 24, 34, lente=24, alvo_xy=tuple(puv(41, 33.75)), alvo_z=zp_ + 10)
        vista("igreja_lado", 160, 12, 40, lente=35, alvo_xy=tuple(P(-46, -71)), alvo_z=float(cota(*P(-46, -71))) + 4)
        vista("estatua", 140, 8, 16, lente=50, alvo_xy=tuple(ESTATUA), alvo_z=float(cota(*ESTATUA)) + 3)
        vista("ruas", 200, 50, 260, lente=50, alvo_xy=tuple(P(-60, -120)), alvo_z=float(cota(*P(-60, -120))))
