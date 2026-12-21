"""Constrói a maqueta 3D do Castelo de Penela (estado atual) em Blender e exporta-a
para public/maquetas/penela/penela.glb (glTF binário com Draco).

Corre com o módulo bpy (Blender 5.2) instalado em Python 3.13:
    pip install bpy==5.2.3 numpy
    python pipeline/maquetas/penela/construir.py            # GLB
    python pipeline/maquetas/penela/construir.py --vistas   # GLB + capa + vistas de verificação

Dados: dados/fontes.json (recolher.py: traçado do OSM), dados/lidar.npz (lidar.py: MDT, MDS,
classes da nuvem de pontos e copas, do LiDAR 2024 da DGT) e src/data/maquetas/penela.json, que tem
a leitura das fontes e o estado de cada elemento. As cotas e alturas medem-se no LiDAR; o que
o LiDAR não mede (espessura, ameias, coruchéu, vãos) vem do JSON e das fotografias.
Coordenadas da cena: x para este, y para norte, z para cima, em metros (1:1).
O glTF converte para y para cima (-z é o norte no visor).
"""
import json
import math
import sys
from pathlib import Path

import bpy  # noqa: I001 (o bpy tem de vir antes do bmesh)
import bmesh
import numpy as np
import shapely
import shapely.ops  # noqa: E402
import shapely.geometry.polygon  # noqa: E402
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # pipeline/, para o kit comum
from kit.geometria import unit, area, densificar, dentro, distancia, desvio, mediana_movel, _retangulo, _arred, normais, ogiva  # noqa: E402
from kit.texturas import imagem  # noqa: E402
from kit.cena import limpar, arvore_modelo  # noqa: E402
from kit.fotos import textura_foto, fontes_fotos  # noqa: E402
from kit.materiais import material as material_kit  # noqa: E402  (com mapa de normais)
from kit.arquitetura import piramide, barra  # noqa: E402
from kit import passagens  # noqa: E402
from kit import chao, chao_blender  # noqa: E402
from kit import solo  # noqa: E402  (14 dez. 2026: texturas finas do chão, bordos alisados, lancis)

# cores médias do chão, por classe, medidas nas fotografias de Penela (Google Maps, mai. 2022 e 2023): calçada e
# lajes de calcário claro, saibro bege-claro, relva de primavera verde-amarelada
PALETA_CHAO = {
    "asfalto": {"cor": (0.40, 0.40, 0.41)},
    "calcada": {"cor": (0.72, 0.70, 0.65)},
    "lajeado": {"cor": (0.78, 0.75, 0.68), "metros": 6.0},
    "saibro": {"cor": (0.80, 0.76, 0.66)},
    "terra": {"cor": (0.64, 0.56, 0.43)},
    "relva": {"cor": (0.58, 0.55, 0.36)},  # erva seca de verão (G13, V06/V11: não relva verde)
    "erva": {"cor": (0.66, 0.58, 0.42)},  # palha
    "mato": {"cor": (0.33, 0.37, 0.22)},
    "rocha": {"cor": (0.66, 0.59, 0.50)},  # arenito nu (M03), na crista e no chão do castelejo
}

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]
F = json.loads((AQUI / "dados" / "fontes.json").read_text())
CFG = json.loads((RAIZ / "src" / "data" / "maquetas" / "penela.json").read_text())
EL = {e["id"]: e for e in CFG["elementos"]}
SAIDA = RAIZ / "public" / "maquetas" / "penela"

LAT0, LON0 = CFG["origem"]["lat"], CFG["origem"]["lon"]
KX = 111320 * math.cos(math.radians(LAT0))
KY = 110574
# Centro da maqueta em metros a partir da origem oficial (centro do recinto amuralhado)
CENTRO = np.array([-40.0, 0.0])
RAIO = 150.0
ZREF = 250.0  # cota que fica em z = 0
rng = np.random.default_rng(1064)

MUR = CFG["muralha"]
PARAPEITO, MERLAO = MUR["parapeito"], MUR["merlao"]


# ---------------------------------------------------------------- geografia

def P(x, y):
    """Metros a partir da origem oficial -> coordenadas da cena."""
    return np.array([x, y], dtype=float) - CENTRO


def ll(c):
    return np.array([(c[0] - LON0) * KX, (c[1] - LAT0) * KY]) - CENTRO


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


# ---------------------------------------------------------------- planta

TORRES = {
    "torreao_poente_1": "2536ee3e",
    "torreao_poente_2": "51630ee0",
    "torreao_poente_3": "79fb475c",
    "porta_traicao": "f2a8d2cb",
    "torre_quinaria": "507542ce",
}
torres = {k: geom(osm(v)) for k, v in TORRES.items()}

principal = geom(osm("e8b44ca9"))  # do castelejo, por norte, poente e sul, até à Brecha
sueste = geom(osm("06f1dca5"))  # da Brecha (torre quinária) até ao castelejo
castelejo_int = geom(osm("9501d9c4"))  # muro do castelejo virado ao recinto
# Face exterior do castelejo: não está no OSM; fecha-se pela planta do edifício 0de35856.
castelejo_ext = np.array([P(0.4, -2.0), P(0.6, 5.1)])
castelejo = np.vstack([castelejo_int, castelejo_ext])
if area(castelejo) < 0:
    castelejo = castelejo[::-1]


def sem_torres(linha):
    keep = []
    for p in linha:
        perto = any(distancia(np.array([p[0]]), np.array([p[1]]), t, True)[0][0] < 0.05 or dentro(p[0], p[1], t) for t in torres.values())
        keep.append(not perto)
    keep[0] = keep[-1] = True
    return linha[np.array(keep)]


def perto_de(linha, alvo):
    return int(np.argmin(np.hypot(*(linha - alvo).T)))


principal_l = sem_torres(principal)
sueste_l = sem_torres(sueste)
i_trai = perto_de(principal_l, P(-44, 54))
i_cub = perto_de(principal_l, P(-85.7, 30.4))
i_sw = perto_de(principal_l, P(-49.3, -42.7))
SECTORES = {
    "pano_norte": principal_l[: i_trai + 1],
    "pano_noroeste": principal_l[i_trai: i_cub + 1],
    "pano_poente": principal_l[i_cub: i_sw + 1],
    "pano_sul": principal_l[i_sw:],
    "pano_nascente": sueste_l,
}
perimetro = np.vstack([principal, sueste, castelejo_ext])
# eixo do muro do pátio (o mesmo de lin_mp, mais abaixo), para o chão da rampa
lin_mp_pre = np.array([[14.2, -21.0], [14.4, -30.0], [14.6, -40.0], [14.8, -47.0]])
if area(perimetro) < 0:
    raise SystemExit("perímetro devia estar no sentido anti-horário")

PORTA_VILA = geom(osm("1e35ebc6"))
BRECHA = geom(osm("28537527"))
CUBELO = P(-84.0, 31.4)

# Porta da Vila (do Cruzeiro): torre-porta com a passagem em arco quebrado aberta de lado a lado (revisão do
# perito, 13 nov. 2026; fotografias Commons de Threeohsix com GPS). Antes o vão era uma face preta no pano
# poente, sem passagem. Referencial da porta: s ao longo do pano (para a direita de quem olha de fora) e d para
# fora (sul-sudeste). Planta da torre e fundo da passagem medidos no MDS e na classe 6 da nuvem de pontos: corpo
# principal com c. 8 m de frente, a face de fora a d = +1,4 e a de dentro a d = -2,8 (a passagem tem 4,2 m de
# fundo; a face de dentro abre para uma rua estreita entre o pano e um muro de suporte); corpo da direita
# 1,2-1,6 m mais saliente, até ao pano que desce para sul. Vão de 3,0 m e fecho a 4,8 m acima da soleira (fotos).
_pp = SECTORES["pano_poente"]
_i = perto_de(_pp, PORTA_VILA)
PV_U = unit(_pp[min(_i + 1, len(_pp) - 1)] - _pp[max(_i - 1, 0)])
PV_OUT = np.array([PV_U[1], -PV_U[0]])
PV = {"s0": -5.6, "s1": 2.4, "d0": -2.8, "d1": 1.4, "vao": 3.0, "arranque": 2.6,
      "direita": (1.9, 4.4, 1.0, 2.6), "suporte": (2.0, 4.6, -5.5, -2.6), "cruzeiro": (0.9, 10.5)}


def pv_xy(s, d):
    return PORTA_VILA + PV_U * s + PV_OUT * d


def pv_sd(x, y):
    dx, dy = np.asarray(x, float) - PORTA_VILA[0], np.asarray(y, float) - PORTA_VILA[1]
    return dx * PV_U[0] + dy * PV_U[1], dx * PV_OUT[0] + dy * PV_OUT[1]


# chão da passagem: do MDT 0,8 m fora de cada boca, em rampa entre as duas (279,0 m fora, 279,9 m dentro)
PV_CHAO = (float(cota(*pv_xy(0.0, PV["d0"] - 0.8))), float(cota(*pv_xy(0.0, PV["d1"] + 0.8))))


def pv_chao(d):
    t = np.clip((np.asarray(d, float) - PV["d0"]) / (PV["d1"] - PV["d0"]), 0, 1)
    return PV_CHAO[0] + (PV_CHAO[1] - PV_CHAO[0]) * t

# Muro de suporte do terreiro da igreja (fotografia aérea 1; o degrau confere-se no MDT)
MURO_TERREIRO = np.array([P(-47, 46), P(-47, 24), P(-43, 8), P(-34, 0), P(-20, -3), P(-10.6, -1)])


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


def liquen_escuro(s, z, semente=48):
    """Fator de escurecimento das manchas de líquen escuro da rocha do castelejo (0,5 a 2 m, c. 20 % da área)."""
    mancha = np.clip((fbm(np.asarray(s, float), np.asarray(z, float) * 1.3, 1.6, semente) - 0.56) / 0.08, 0, 1)
    return 1 - 0.5 * mancha


def largo_porta_vila(S_, D_, Z):
    """Diante da Porta da Vila (volta 2, G13; V02): o chão não sobe acima da soleira (279,0 m) e desce devagar para o
    largo, para a base do arco se ver inteira (antes o MDT fazia um monte de saibro a tapá-la)."""
    dd = D_ - PV["d1"]
    cap = PV_CHAO[1] - 0.04 - 0.05 * np.clip(dd - 1.0, 0, None)
    w = np.clip((9.0 - np.abs(S_)) / 3.0, 0, 1) * np.clip((14.0 - dd) / 4.0, 0, 1) * (dd > -0.2)
    return Z - w * np.clip(Z - cap, 0, None)


def construir_terreno():
    passo = 1.0
    n = int(2 * RAIO / passo) + 1
    xs = np.linspace(-RAIO, RAIO, n)
    X, Y = np.meshgrid(xs, xs)
    Z = cota(X, Y)
    # faixa da rocha do pano poente (volta 2, G05): o chão baixa até à cota da rua, a rocha é malha à parte
    for tr in ROCHA_POENTE:
        ln_ = shapely.LineString(tr["e"])
        sl_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(tr["e"], axis=0), axis=1))])
        x0, y0, x1, y1 = ln_.buffer(9.0).bounds
        jj = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
        px, py = X[jj], Y[jj]
        pts_ = shapely.points(px, py)
        d_ = shapely.distance(ln_, pts_)
        sp = shapely.line_locate_point(ln_, pts_)
        # lado de fora pela própria linha da face (arranjo da revisão 2): o PERIM_POLY é a linha do OSM e o pano, encostado
        # à crista do MDS, chega a estar 1 m para fora dele; o chão entre os dois ficava alto e fazia uma falésia de 1 m
        # de largo à frente da rocha (a faixa esverdeada e a cunha ocre da V03). Por baixo do pano (até 0,9 m para
        # dentro da face) também baixa: a falésia que sobra fica escondida dentro da alvenaria e atrás da rocha.
        pa_ = np.array([ln_.interpolate(t_).coords[0] for t_ in np.clip(sp - 0.2, 0, None)])
        pb_ = np.array([ln_.interpolate(t_).coords[0] for t_ in np.clip(sp + 0.2, None, sl_[-1])])
        pr_ = np.array([ln_.interpolate(t_).coords[0] for t_ in sp])
        lado = (pb_[:, 0] - pa_[:, 0]) * (py - pr_[:, 1]) - (pb_[:, 1] - pa_[:, 1]) * (px - pr_[:, 0])
        fora_q = ((lado < 0) | (d_ < 0.9)) & (sp > 0.2) & (sp < sl_[-1] - 0.2) & (d_ < 9.0)
        zr_ = np.interp(sp, sl_, tr["zrua"])
        cap = np.where(d_ < 1.6, zr_ - 0.4, zr_ + 0.05 * (d_ - 1.6)) + 4.0 * np.clip(d_ - 7.0, 0, None)
        # o 3.º torreão assenta na escarpa (arranjo da revisão 2): o chão baixa também à volta dele
        torre_ = shapely.union_all([shapely.Polygon(b_) for k_, b_ in torres.items() if k_ != "torreao_poente_3"])
        w_ = np.clip((shapely.distance(torre_, pts_) - 0.8) / 1.5, 0, 1) * np.clip(np.minimum(sp, sl_[-1] - sp) / 1.0, 0, 1)
        zq = Z[jj]
        Z[jj] = np.where(fora_q, zq - w_ * np.clip(zq - cap, 0, None), zq)
    # o chão da Porta da Vila fica por cima do terreno em toda a passagem (o MDT sobe para a direita)
    S_, D_ = pv_sd(X, Y)
    tun = (np.abs(S_) < PV["vao"] / 2 + 1.0) & (D_ > PV["d0"] - 1.2) & (D_ < PV["d1"] + 1.2)
    Z = np.where(tun, np.minimum(Z, pv_chao(D_) - 0.05), Z)
    Z = largo_porta_vila(S_, D_, Z)
    # a câmara da Porta da Traição fica aberta: o terreno desce abaixo do chão dela (e das soleiras das portas)
    cam_pt = shapely.Polygon(PT["camara"]).buffer(0.5)
    Z = np.where(shapely.contains_xy(cam_pt, X, Y), np.minimum(Z, PT["zf"] - 0.45), Z)
    # Volta 4 (observações das revisões 2 e 3: picos de terreno em Y03, Y04, Y07): picos isolados de mais de 1,5 m
    # acima da mediana de 7 × 7 m, em manchas de até 12 células e a mais de 1,5 m da obra, descem à mediana (são
    # restos do LiDAR, de casas e muros tirados ou das bordas das zonas que sobem ou descem; a rocha ao pé das muralhas
    # fica de fora). Medido no GLB da volta 3 com scratchpad/picos.py: 42 manchas, até 4,6 m.
    obra_t = shapely.LineString(perimetro).buffer(MUR["espessura"] / 2 + 1.5).union(CAST_POLY.buffer(1.5)).union(
        shapely.union_all([shapely.Polygon(b_).buffer(1.5) for b_ in torres.values()])).union(ROCHEDO["pegada"])
    med_ = ndi.median_filter(Z, 7)
    pico_ = (Z - med_ > 1.5) & ~shapely.contains_xy(obra_t, X, Y)
    lab_, n_ = ndi.label(pico_)
    if n_:
        tam_ = ndi.sum(pico_, lab_, np.arange(1, n_ + 1))
        pico_ &= np.isin(lab_, np.nonzero(tam_ <= 12)[0] + 1)
    Z = np.where(pico_, med_, Z)
    MEDIDAS["terreno_picos_tirados"] = int(pico_.sum())
    gy, gx = np.gradient(Z, passo)
    decl = np.degrees(np.arctan(np.hypot(gx, gy)))

    centro_in = np.hypot(X[:-1, :-1] + passo / 2, Y[:-1, :-1] + passo / 2) < RAIO - passo * 0.3
    idx = -np.ones(X.shape, int)
    usados = np.zeros(X.shape, bool)
    usados[:-1, :-1] |= centro_in
    usados[1:, :-1] |= centro_in
    usados[:-1, 1:] |= centro_in
    usados[1:, 1:] |= centro_in
    idx[usados] = np.arange(usados.sum())
    V = np.stack([X[usados], Y[usados], Z[usados]], 1)
    I, J = np.nonzero(centro_in)
    faces = np.stack([idx[I, J], idx[I, J + 1], idx[I + 1, J + 1], idx[I + 1, J]], 1)

    # O chão já não se pinta com a cor da ortofoto (método "metro a metro", 24 nov. 2026): cada classe (asfalto,
    # calçada, lajeado, saibro, terra, relva, mato, rocha) é um objeto com material nítido, a partir dos polígonos de
    # dados/chao.json (chao.py: ortofoto + LiDAR + correções traçadas à mão). Aqui só ficam as falésias junto às
    # muralhas, que têm objeto próprio com a pedra fotografada.
    xv, yv = V[:, 0], V[:, 1]

    # faces íngremes (mais de 50°): falésias de rocha, objeto à parte com a pedra fotografada e a cor da rocha
    # (ocre; cinzenta à volta do castelejo, revisão do perito P1-1)
    zf = Z[np.stack([I, I, I + 1, I + 1], 1), np.stack([J, J + 1, J + 1, J], 1)]
    gxf = ((zf[:, 1] - zf[:, 0]) + (zf[:, 2] - zf[:, 3])) / (2 * passo)
    gyf = ((zf[:, 3] - zf[:, 0]) + (zf[:, 2] - zf[:, 1])) / (2 * passo)
    ingreme = np.hypot(gxf, gyf) > math.tan(math.radians(50))
    # só as falésias por fora das muralhas (até 12 m delas) e à volta do castelejo; dentro do recinto os
    # degraus do terreno são muros de suporte e taludes, não rocha. Volta 5 (fotografias do Tiago, 2 dez. 2026,
    # vista nascente do vale e aérea): a rocha à vista é só a faixa de calcário logo por baixo dos panos; mais abaixo a
    # encosta é mato e árvores. Com 25 m a falésia crescida cobria a encosta toda de ocre.
    cxf, cyf = X[I, J] + passo / 2, Y[I, J] + passo / 2
    perto = shapely.contains_xy(shapely.LineString(perimetro).buffer(12.0).difference(PERIM_POLY)
                                .union(CAST_POLY.buffer(8.0).difference(CAST_POLY)), cxf, cyf)
    mapa_i = np.zeros(X.shape, bool)
    mapa_i[I, J] = ingreme & perto
    mapa_i = ndi.binary_opening(ndi.binary_closing(mapa_i, np.ones((3, 3), bool)), np.ones((2, 2), bool))
    # Volta 4 (observações das revisões 2 e 3: dentes e cunhas ao pé das torres e dos panos, Y03, Y04, Y07, Y17): a
    # borda da falésia passava a meio da encosta (a 50°), e as células de 35° a 50° ao lado ficavam como chão, em
    # dentes de serra entre a rocha e a erva. A falésia cresce até 3 células para as células vizinhas com mais de 30°,
    # para a borda ficar onde a encosta já é suave.
    decl_c = np.zeros(X.shape)
    decl_c[I, J] = np.hypot(gxf, gyf)
    perto_c = np.zeros(X.shape, bool)
    perto_c[I, J] = perto
    # (não no largo da Porta da Vila: aí as bordas íngremes são as da calçada e da rua, e a falésia crescida via-se
    # como uma cunha castanha sobre a calçada na V02, revisão 4)
    longe_pv = np.hypot(X - PORTA_VILA[0], Y - PORTA_VILA[1]) > 20.0
    for _ in range(3):
        mapa_i |= ndi.binary_dilation(mapa_i) & (decl_c > math.tan(math.radians(30))) & perto_c & longe_pv
    mapa_i = ndi.binary_closing(mapa_i, np.ones((3, 3), bool)) & perto_c
    ingreme = mapa_i[I, J]
    # debaixo do rochedo do castelejo não há falésia do MDT (a célula que toca a pegada passa a chão, recortado)
    toca = shapely.intersects(ROCHEDO["pegada"], shapely.box(X[I, J], Y[I, J], X[I, J] + passo, Y[I, J] + passo))
    ingreme &= ~toca
    ocre = np.array([0.80, 0.70, 0.50]) * (0.9 + 0.2 * fbm(xv, yv, 4.0, 9)[:, None])
    cinza = np.array([0.62, 0.61, 0.56]) * (0.9 + 0.2 * fbm(xv, yv, 4.0, 9)[:, None])
    g_ = np.clip((np.hypot(xv - castelejo[:, 0].mean(), yv - castelejo[:, 1].mean()) - 14.0) / 6.0, 0, 1)[:, None]
    # Volta 5 (fotografia do Tiago do vale a nascente, 2 dez. 2026): por baixo dos panos o calcário é claro, creme a
    # cinzento, com patamares de mato verde agarrados; só o rochedo do castelejo é ocre-dourado
    calc = np.array([0.78, 0.75, 0.66]) * (0.88 + 0.24 * fbm(xv, V[:, 2] * 2.0, 3.0, 11)[:, None])
    ocre = ocre * 0.35 + calc * 0.65
    mato_f = np.clip((fbm(xv, yv + V[:, 2] * 1.5, 5.0, 23) - 0.52) / 0.06, 0, 1)[:, None]
    ocre = ocre * (1 - mato_f) + np.array([0.33, 0.37, 0.22]) * mato_f
    cor_roc = cinza * (1 - g_) + ocre * g_
    ingreme_cel = ingreme.copy()
    fr = faces[ingreme]
    usa = np.unique(fr)
    mapa = -np.ones(len(V), int)
    mapa[usa] = np.arange(len(usa))
    mr = bpy.data.meshes.new("rocha")
    mr.from_pydata(V[usa].tolist(), [], mapa[fr].tolist())
    mr.update()
    car = mr.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    car.data.foreach_set("color", np.hstack([np.clip(cor_roc[usa], 0, 1) ** 2.2, np.ones((len(usa), 1))]).astype(np.float32).ravel())
    mr.color_attributes.active_color = car
    mr.shade_smooth()
    obr = novo_objeto("Terreno_rocha", mr, "terreno", mat="rocha", pai=GRUPOS["Terreno"])
    uv_mundo(obr, M_ROCHA)
    faces = faces[~ingreme]

    # chão por classes, recortado onde ficam as falésias (as mesmas células, para não haver fendas)
    falesia = shapely.union_all(shapely.box(X[I[ingreme_cel], J[ingreme_cel]], Y[I[ingreme_cel], J[ingreme_cel]],
                                            X[I[ingreme_cel], J[ingreme_cel]] + passo, Y[I[ingreme_cel], J[ingreme_cel]] + passo))
    classes = chao.ler(AQUI / "dados" / "chao.json")
    # largo da Porta da Vila e Rua do Castelo em calçada de cubos (volta 2, G13; fotos V02 e V03): o saibro do traçado
    # que passa diante da porta, por fora da muralha, e uma faixa de 6 m até à soleira
    _sb = classes.get("saibro", shapely.Polygon())
    _pt = shapely.Point(*pv_xy(0.0, PV["d1"] + 2.0)).buffer(8.0)
    _lg = shapely.union_all([g for g in getattr(_sb, "geoms", [_sb]) if g.intersects(_pt)] or [shapely.Polygon()])
    _lg = _lg.union(shapely.Polygon([pv_xy(-3.0, PV["d1"] - 0.3), pv_xy(3.0, PV["d1"] - 0.3), pv_xy(3.5, PV["d1"] + 8.0),
                                     pv_xy(-3.5, PV["d1"] + 8.0)])).difference(PERIM_POLY)
    classes["calcada"] = classes.get("calcada", shapely.Polygon()).union(_lg)
    for _n in list(classes):
        if _n != "calcada":
            classes[_n] = classes[_n].difference(_lg)
    MEDIDAS["calcada_largo_porta_vila_m2"] = round(float(_lg.area), 1)
    # crista de rocha nua ao longo do pano nascente, do lado do terreiro (G13; V06 e V11): faixa de 1 a 3,5 m
    # junto ao muro, de borda irregular, por cima da erva (não entra nos caminhos calcetados nem no saibro)
    _ln = shapely.LineString(SECTORES["pano_nascente"])
    _cr = _ln.buffer(3.5).intersection(PERIM_POLY).difference(_ln.buffer(1.0)).difference(CAST_POLY.buffer(0.5))
    _cr = _cr.buffer(-0.8).buffer(0.8 + 0.0)
    # chão do castelejo: rocha nua inclinada (G03, sv04 a sv07)
    # (volta 4: até 1 m para fora da linha do OSM; a linha do muro ajustada ao MDS fica até 1 m fora dela e sobrava
    # uma faixa de relva amarela por dentro do muro, que nas fotosferas sv04 a sv07 não existe)
    _cr = _cr.union(CAST_POLY.buffer(1.0))
    # rampa calcetada larga a poente do muro do pátio, até ao murete do lado do jardim (V09, sv11)
    _rp = shapely.LineString(lin_mp_pre).buffer(-11.5, single_sided=True).difference(shapely.LineString(lin_mp_pre).buffer(0.9))
    _rp = _rp.intersection(shapely.box(-200, -200, 200, -24.0))  # longe do adro da igreja
    classes["calcada"] = classes.get("calcada", shapely.Polygon()).union(_rp)
    for _n in list(classes):
        if _n != "calcada":
            classes[_n] = classes[_n].difference(_rp)
    for _n in ("asfalto", "calcada", "lajeado", "saibro"):
        if _n in classes:
            _cr = _cr.difference(classes[_n])
    for _n in list(classes):
        if _n != "rocha":
            classes[_n] = classes[_n].difference(_cr)
    classes["rocha"] = classes.get("rocha", shapely.Polygon()).union(_cr)
    # Volta 5 (fotografias do Tiago de 2 dez. 2026, do vale a nascente e aérea de norte): as encostas por fora da
    # muralha, a nascente e a norte, são mato denso e verde até à estrada; a palha clara da ortofoto de verão saía
    # como uma encosta bege. A erva dessa coroa (3 a 60 m da muralha, fora do lado da vila) passa a mato.
    _enc = (shapely.LineString(perimetro).buffer(60.0).difference(PERIM_POLY.buffer(3.0))
            .difference(shapely.box(-400, -400, -15, 400)))
    if "erva" in classes:
        _em = classes["erva"].intersection(_enc)
        MEDIDAS["erva_para_mato_m2"] = round(float(_em.area), 1)
        classes["erva"] = classes["erva"].difference(_enc)
        classes["mato"] = classes.get("mato", shapely.Polygon()).union(_em)
    # 14 dez. 2026 (o Tiago: "problema nas texturas do chão, estradas, passeios, arruamentos e jardins"): os bordos das
    # classes vinham da grelha de 0,5 m em dentes; alisam-se (kit.solo.alisar, ≤ 0,5 m), sem mexer nas formas da obra
    classes = solo.alisar(classes, shapely.union_all(list(classes.values())))
    # ruas, calçadas e lajes não ondulam com o ruído do MDT (pedras, carros, muretes): alisa-se o Z debaixo delas
    Z = chao.aplanar(xs, Z, [classes.get(n) for n in ("asfalto", "calcada", "lajeado", "saibro")], sigma=1.2)
    Z = largo_porta_vila(S_, D_, Z)  # o alisamento não volta a subir o chão diante da porta
    # o chão da Brecha das Desaparecidas é calçada como a rampa, mas fica num objeto próprio (placa "brecha")
    a_, b_ = SECTORES["pano_sul"][-1], sueste[0]
    u_ = unit(b_ - a_)
    w_ = np.array([-u_[1], u_[0]])
    c_ = (a_ + b_) / 2
    L_ = np.linalg.norm(b_ - a_)
    BRECHA_Q = shapely.Polygon([c_ - u_ * L_ / 2 - w_ * 5, c_ + u_ * L_ / 2 - w_ * 5, c_ + u_ * L_ / 2 + w_ * 5,
                                c_ - u_ * L_ / 2 + w_ * 5])
    pecas = chao.malhas(classes, xs, Z, raio=RAIO, recorte=falesia.union(BRECHA_Q).union(ROCHEDO["pegada"]).union(CISTERNA))
    # 14 dez. 2026: texturas finas do kit (relva rasa, erva, terra e saibro com seixos, asfalto com brita e fissuras,
    # calçada de cubos), com a mesma PALETA medida nas fotografias
    obs = solo.objetos(pecas, pai=GRUPOS["Terreno"], paleta=PALETA_CHAO)
    ob_b = solo.objetos(chao.malhas({"calcada": BRECHA_Q}, xs, Z, recorte=falesia), pai=GRUPOS["Brecha_Desaparecidas"],
                        elemento="brecha", paleta=PALETA_CHAO)["calcada"]
    # lancis de calcário entre o asfalto e a calçada ou o lajeado (fotografia aérea T03 do Tiago: a estrada tem bordo claro)
    _lin = solo.linhas_lancil(classes, [("asfalto", "calcada"), ("asfalto", "lajeado")], dentro=chao.disco(RAIO - 0.8))
    _, MEDIDAS["lancis_m"] = solo.lancis(_lin, xs, xs, Z, pai=GRUPOS["Terreno"], cor=(0.70, 0.68, 0.63))
    # passadeiras (14 dez. 2026, pedido do Tiago): só as que a ortofoto de 2025 mostra, traçadas nas quadrículas
    # (a 25 cm/px). Linhas de eixo não há nas ruas da vila; as "linhas" claras da estrada a NE são lancis, não tinta
    _, MEDIDAS["passadeiras"] = solo.passadeiras(
        [(-120.0, 8.5),     # rua E–O a norte da vila
         (-150.0, -6.2, 35.0),  # saída SO da rotunda: rumo pela ortofoto, mas fica no bordo do disco e não entra
         (-127.0, -33.5),   # rua em diagonal para SE, junto à rotunda
         (-98.5, -78.5)],   # rua N–S do meio da vila (a de mais a sul, em (-92; -122,5), fica fora do disco)
        classes["asfalto"], xs, xs, Z, pai=GRUPOS["Terreno"], dentro=chao.disco(RAIO - 0.8))
    ob_b.name = "Brecha_Desaparecidas"
    # solo natural à maneira do castillos.site (14 dez. 2026): a ortofoto limpa por base, as ruas e calçadas por cima
    MEDIDAS["solo_orto"] = solo.solo_orto(obs, AQUI, RAIO)
    for n in ("asfalto", "calcada", "lajeado", "saibro", "escadas"):
        if n in obs:
            obs[n]["elemento"] = "caminhos"
    # chão do castelejo e crista de rocha (volta 2, G14): a mesma rocha do rochedo (textura e líquen), não a cor lisa
    if "rocha" in obs:
        ob_r = obs["rocha"]
        ob_r.data.materials[0] = MATS["rocha"]
        uv_mundo(ob_r, M_ROCHA)
        co_r = np.array([v.co[:] for v in ob_r.data.vertices])
        f_r = 0.92 * (0.92 + 0.16 * fbm(co_r[:, 0], co_r[:, 1], 2.5, 49)) * liquen_escuro(co_r[:, 0], co_r[:, 1])
        # Volta 4 (observação das revisões 2 e 3, V10): o chão de dentro do castelejo saía bege-claro e liso; nas
        # fotosferas sv04 a sv07 é rocha cinzento-acastanhada com líquen, mais escura do que a crista ao sol
        f_r = np.where(shapely.contains_xy(CAST_POLY.buffer(0.5), co_r[:, 0], co_r[:, 1]), f_r * 0.66, f_r)
        ob_r.data.color_attributes["Col"].data.foreach_set(
            "color", np.column_stack([np.repeat(f_r[:, None] ** 2.2, 3, 1), np.ones(len(f_r))]).astype(np.float32).ravel())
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
    for poly in me.polygons:
        n = poly.normal
        for li in poly.loop_indices:
            co = ob.matrix_world @ me.vertices[me.loops[li].vertex_index].co
            if abs(n.z) > 0.7:
                uv[li].uv = (co.x / escala, co.y / escala)
            elif abs(n.x) > abs(n.y):
                uv[li].uv = (co.y / escala, co.z / escala)
            else:
                uv[li].uv = (co.x / escala, co.z / escala)


def uv_cilindro(ob, i0, i1, centro, raio, escala, costura=(0.0, 1.0)):
    """UV contínua nas faces de lado dos vértices i0..i1-1: comprimento de arco à volta de `centro` (no raio `raio`)
    e altura. Numa forma redonda a projeção por caixa (uv_mundo) muda de x/z para y/z de face para face e a foto lia-se
    em células claras e escuras (G14); assim só há uma costura, virada para `costura`."""
    me = ob.data
    uv = me.uv_layers.active.data
    ref = -np.asarray(costura, float) / np.linalg.norm(costura)
    for poly in me.polygons:
        if abs(poly.normal.z) > 0.7:
            continue
        vs = [me.loops[li].vertex_index for li in poly.loop_indices]
        if min(vs) < i0 or max(vs) >= i1:
            continue
        th = []
        for v_ in vs:
            d_ = np.array(me.vertices[v_].co[:2]) - centro
            th.append(math.atan2(ref[0] * d_[1] - ref[1] * d_[0], ref @ d_))
        if max(th) - min(th) > math.pi:
            th = [t_ + 2 * math.pi if t_ < 0 else t_ for t_ in th]
        for li, t_, v_ in zip(poly.loop_indices, th, vs):
            uv[li].uv = (t_ * raio / escala, me.vertices[v_].co.z / escala)


class Malha:
    """Acumula vértices e faces (com material por face) para um objeto."""

    def __init__(self):
        self.v, self.f, self.m = [], [], []

    def face(self, pts, mat=0):
        b = len(self.v)
        self.v.extend([tuple(map(float, p)) for p in pts])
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

    def objeto(self, nome, elemento, mats, pai=None, uv="pedra", liso=False):
        me = bpy.data.meshes.new(nome)
        me.from_pydata(self.v, [], self.f)
        me.update()
        for m in mats:
            me.materials.append(MATS[m])
        me.polygons.foreach_set("material_index", self.m)
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.002)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
        if liso:
            me.shade_smooth()
        ob = bpy.data.objects.new(nome, me)
        bpy.context.scene.collection.objects.link(ob)
        if elemento:
            ob["elemento"] = elemento
        ob.parent = pai or RAIZ_OB
        if uv:
            uv_mundo(ob, M_PEDRA if uv == "pedra" else uv)
        return ob


def perfil(linha, esp, fechada=False, raio=1.6):
    """Mede uma muralha no LiDAR, vértice a vértice: topo das ameias no MDS (percentil 95 das células
    sem vegetação num raio de 1,6 m da linha, filtrado ao longo do pano), pé exterior e chão interior
    no MDT. Devolve a linha densificada, topo, pé exterior e chão interior (z da cena)."""
    linha, desl = ajustar(linha, fechada)
    if np.abs(desl).max() > 0.5:
        print(f"  linha ajustada ao MDS: deslocamento máx. {np.abs(desl).max():.1f} m, mediano {np.median(np.abs(desl)):.1f} m")
    topo = np.array([medir(centro=p, raio=raio) for p in linha])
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


def muralha(m, linha, esp, topo, fora, dentro_, fechada=False, ameias=True, mat=0, mat_capa=None, margem_fim=None,
            desenhar_ameias=True):
    """Pano de muralha ao longo da linha central (o exterior fica à direita), com o topo
    medido vértice a vértice. Os panos descem 1,5 m abaixo do terreno para não ficarem no ar."""
    adarve = topo - (PARAPEITO + MERLAO["altura"] if ameias else PARAPEITO)
    adarve = np.maximum(adarve, dentro_)  # onde o chão de dentro chega ao adarve, o pano é só parapeito
    ext = desvio(linha, -esp / 2, fechada)
    inn = desvio(linha, esp / 2, fechada)
    n = len(linha)
    ze = np.minimum(fora, adarve) - 1.5
    zi = np.minimum(dentro_, adarve) - 1.5
    a = adarve
    seg = range(n) if fechada else range(n - 1)
    for i in seg:
        j = (i + 1) % n
        m.face([(*ext[i], ze[i]), (*ext[j], ze[j]), (*ext[j], a[j]), (*ext[i], a[i])], mat)
        m.face([(*inn[j], zi[j]), (*inn[i], zi[i]), (*inn[i], a[i]), (*inn[j], a[j])], mat)
        m.face([(*ext[i], a[i]), (*ext[j], a[j]), (*inn[j], a[j]), (*inn[i], a[i])], mat)
        m.face([(*ext[j], ze[j]), (*ext[i], ze[i]), (*inn[i], zi[i]), (*inn[j], zi[j])], mat)
    if not fechada:
        for i in (0, n - 1):
            m.face([(*ext[i], ze[i]), (*inn[i], zi[i]), (*inn[i], a[i]), (*ext[i], a[i])], mat)
    # parapeito do lado exterior e ameias por cima
    par_int = desvio(linha, -esp / 2 + 0.6, fechada)
    for i in seg:
        j = (i + 1) % n
        q = [ext[i], ext[j], par_int[j], par_int[i]]
        m.prisma(q, [a[i], a[j], a[j], a[i]], [a[i] + PARAPEITO, a[j] + PARAPEITO, a[j] + PARAPEITO, a[i] + PARAPEITO], mat)
    if ameias and desenhar_ameias:
        ameias_ao_longo(m, desvio(linha, -esp / 2 + 0.3, fechada), a + PARAPEITO, fechada, mat, mat_capa=mat_capa,
                        margem_fim=margem_fim)
    return adarve


def ameias_ao_longo(m, linha, z, fechada=False, mat=0, prof=0.6, mat_capa=None, margem_fim=None, bico=False):
    """Merlões ao longo de uma polilinha; z é a cota do parapeito (escalar ou por vértice).
    O ritmo segue o pano todo, não cada segmento, para a linha densificada não mudar o desenho.
    margem_fim: o ritmo fica preso ao fim da linha (o último merlão acaba a margem_fim dele), para um pano cujo
    começo muda (aparado no rochedo) não mexer nas ameias já aprovadas."""
    pts = np.vstack([linha, linha[:1]]) if fechada else linha
    zs = np.full(len(pts), z) if np.ndim(z) == 0 else (np.append(z, z[:1]) if fechada else np.asarray(z))
    passo = MERLAO["largura"] + MERLAO["intervalo"]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    acum = np.concatenate([[0], np.cumsum(seg)])
    L = acum[-1]
    k = max(1, int((L + MERLAO["intervalo"]) // passo))
    sobra = L - (k * passo - MERLAO["intervalo"])
    centros = [sobra / 2 + i * passo + MERLAO["largura"] / 2 for i in range(k)]
    if margem_fim is not None:
        k = int((L - margem_fim + MERLAO["intervalo"]) // passo)
        centros = [L - margem_fim - MERLAO["largura"] / 2 - i * passo for i in range(k)][::-1]
    for s in centros:
        j = min(int(np.searchsorted(acum, s)) - 1, len(seg) - 1)
        j = max(j, 0)
        t = (s - acum[j]) / max(seg[j], 1e-9)
        c = pts[j] + (pts[j + 1] - pts[j]) * t
        zc = zs[j] + (zs[j + 1] - zs[j]) * t
        u = unit(pts[j + 1] - pts[j])
        if bico:  # remate em bico (L09)
            merlao_bico(m, c, u, MERLAO["largura"], prof, zc, zc + MERLAO["altura"], mat)
            continue
        m.caixa(c, u, MERLAO["largura"], prof, zc, zc + MERLAO["altura"], mat)
        if mat_capa is not None:  # capa clara do merlão (G15), 5 cm, a sair 3 cm para cada lado
            m.caixa(c, u, MERLAO["largura"] + 0.06, prof + 0.06, zc + MERLAO["altura"], zc + MERLAO["altura"] + 0.05, mat_capa)


def vao_fundo(m, c, u, n, pts, fundo, mat_fundo, mat_aro, aro=0.15):
    """Vão com profundidade (guia de fidelidade às fotos, 1 dez. 2026: nada de janelas pintadas). A parede não se
    recorta: o aro (ombreiras, peitoril e verga ou arco) sai fundo metros da face, com o intradorso à volta, e o
    fundo escuro (vidro, madeira ou sombra) fica colado à face, fundo metros atrás da boca do vão.
    c: ponto na face da parede; u: direção ao longo da face; n: normal para fora; pts: contorno (s, z) do vão.
    As faces vão nos dois sentidos, para o visor as pintar de qualquer lado."""
    pts = [tuple(p_) for p_ in pts]
    if sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts))) < 0:
        pts = pts[::-1]
    k = len(pts)
    P_ = lambda s_, z_, d_: (*(c + u * s_ + n * d_), z_)
    nrm = []
    for i in range(k):
        (s0_, z0_), (s1_, z1_) = pts[i], pts[(i + 1) % k]
        L_ = math.hypot(s1_ - s0_, z1_ - z0_) or 1e-9
        nrm.append(((z1_ - z0_) / L_, -(s1_ - s0_) / L_))
    ofs = []
    for i in range(k):
        a_, b_ = nrm[i - 1], nrm[i]
        f_ = 1.0 + a_[0] * b_[0] + a_[1] * b_[1]
        f_ = aro / max(f_, 0.3)
        ofs.append((pts[i][0] + (a_[0] + b_[0]) * f_, pts[i][1] + (a_[1] + b_[1]) * f_))

    def duas(q):
        m.face(q, mat_q[0])
        m.face(q[::-1], mat_q[0])

    mat_q = [mat_fundo]
    duas([P_(s_, z_, 0.01) for s_, z_ in pts])
    mat_q[0] = mat_aro
    for i in range(k):
        j = (i + 1) % k
        (si, zi), (sj, zj), (oi, wi), (oj, wj) = pts[i], pts[j], ofs[i], ofs[j]
        duas([P_(si, zi, 0.01), P_(sj, zj, 0.01), P_(sj, zj, fundo), P_(si, zi, fundo)])  # intradorso
        duas([P_(si, zi, fundo), P_(sj, zj, fundo), P_(oj, wj, fundo), P_(oi, wi, fundo)])  # boca do aro
        duas([P_(oi, wi, -0.02), P_(oj, wj, -0.02), P_(oj, wj, fundo), P_(oi, wi, fundo)])  # face de fora do aro


def contorno_ret(larg, z0, z1):
    return [(-larg / 2, z0), (larg / 2, z0), (larg / 2, z1), (-larg / 2, z1)]


def contorno_arco(larg, soleira, nascenca, k=12):
    r = larg / 2
    return [(-r, soleira), (r, soleira), (r, soleira + nascenca)] + \
        [(r * math.cos(math.pi * i / k), soleira + nascenca + r * math.sin(math.pi * i / k)) for i in range(1, k)] + \
        [(-r, soleira + nascenca)]


def merlao_bico(m, c, u, larg, prof, z0, z1, mat, bico=0.35):
    """Merlão de remate em bico (pirâmide de 4 águas por cima do corpo), como no cubelo e na Porta da Traição
    (L09; cp(38), CR20, Porta da Traição 06)."""
    m.caixa(c, u, larg, prof, z0, z1, mat)
    w = np.array([-u[1], u[0]])
    q = [c - u * larg / 2 - w * prof / 2, c + u * larg / 2 - w * prof / 2, c + u * larg / 2 + w * prof / 2,
         c - u * larg / 2 + w * prof / 2]
    p = (*c, z1 + bico)
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        m.face([(*a, z1), (*b, z1), p], mat)


def ameias_por_face(m, base, z, contagens=None, mat=0, mat_capa=None, largura=None, prof=0.6, bico=False):
    """Merlões face a face numa planta poligonal (guia de fidelidade às fotos, 1 dez. 2026): um merlão em cada canto
    e os outros repartidos por igual entre os cantos. contagens[i] = merlões da face i (base[i] a base[i+1]),
    contando os dois dos cantos; sem contagem, o número sai do ritmo medido (largura + intervalo do MERLAO).
    O merlão do canto é o primeiro de cada face e cobre o canto todo (sai 0,3 m para trás)."""
    larg = MERLAO["largura"] if largura is None else largura
    linha = desvio(base, 0.3, True)
    n = len(linha)
    for i in range(n):
        a, b = linha[i], linha[(i + 1) % n]
        t = unit(b - a)
        L = float(np.linalg.norm(b - a))
        s0, s1 = larg / 2 - 0.3, L - larg / 2 + 0.3  # centros dos merlões dos dois cantos
        k = contagens[i] if contagens is not None else max(2, round((s1 - s0) / (MERLAO["largura"] + MERLAO["intervalo"])) + 1)
        for j in range(k - 1):  # o último é o do canto seguinte, posto pela face seguinte
            c = a + t * (s0 + (s1 - s0) * j / (k - 1))
            if bico:
                merlao_bico(m, c, t, larg, prof, z, z + MERLAO["altura"], mat)
            else:
                m.caixa(c, t, larg, prof, z, z + MERLAO["altura"], mat)
                if mat_capa is not None:
                    m.caixa(c, t, larg + 0.06, prof + 0.06, z + MERLAO["altura"], z + MERLAO["altura"] + 0.05, mat_capa)


def torre(m, base, pe, topo, mat=0, mat_capa=None, mat_cunhal=None, bico=False):
    """Torre maciça com parapeito e ameias no topo; com mat_cunhal, cunhais de silharia clara (G15): em cada
    esquina, duas faixas de 0,5 m, 3 cm salientes, do pé ao terraço."""
    if area(base) < 0:
        base = base[::-1]
    terraco = topo - PARAPEITO - MERLAO["altura"]
    m.prisma(base, pe - 1.5, terraco, mat)
    interior = desvio(base, 0.6, True)
    for i in range(len(base)):
        j = (i + 1) % len(base)
        m.prisma([base[i], base[j], interior[j], interior[i]], terraco, terraco + PARAPEITO, mat)
    quina = np.array(shapely.Polygon(base).simplify(0.3).exterior.coords)[:-1]
    if len(quina) == 4:  # torre quadrada: merlão em cada canto (guia de fidelidade às fotos)
        quina = quina if area(quina) > 0 else quina[::-1]
        ameias_por_face(m, quina, terraco + PARAPEITO, None, mat, mat_capa=mat_capa, bico=bico)
    else:
        ameias_ao_longo(m, desvio(base, 0.3, True), terraco + PARAPEITO, True, mat, mat_capa=mat_capa, bico=bico)
    if mat_cunhal is not None:
        n_ = len(base)
        for i in range(n_):
            for j in ((i + 1) % n_, (i - 1) % n_):
                u = unit(base[j] - base[i])
                fora_ = np.array([u[1], -u[0]]) if j == (i + 1) % n_ else np.array([-u[1], u[0]])
                m.caixa(base[i] + u * 0.25 + fora_ * 0.015, u, 0.5, 0.03, pe - 0.3, terraco + PARAPEITO, mat_cunhal)


def torre_ruina(m, b, pe, topo):
    """Torre quinária (condição G07; Commons Castelo de Penela (31) e (32), Brecha 01): massa maciça de alvenaria sem
    ameias, com a crista de ruína inclinada e irregular. A crista mede-se no MDS ao longo da planta (percentil 90 num
    raio de 0,9 m, 0,6 m para dentro), entre o topo e 4,5 m abaixo dele."""
    rr = np.random.default_rng(1310)
    bd = densificar(b, 0.8, True)
    c = b.mean(0)
    zc = np.array([medir(centro=p_ + unit(c - p_) * 0.6, raio=0.9, q=90) for p_ in bd])
    zc = np.where(np.isnan(zc), topo - 2.0, zc)
    zc = np.clip(mediana_movel(zc, 3, True), topo - 4.5, topo) + rr.uniform(-0.25, 0.1, len(zc))
    zc[int(np.argmax(zc))] = topo
    n = len(bd)
    for i in range(n):
        j = (i + 1) % n
        m.face([(*bd[i], pe - 1.5), (*bd[j], pe - 1.5), (*bd[j], zc[j]), (*bd[i], zc[i])], 0)
    zm = float(np.median(zc)) - 0.3
    for i in range(n):
        j = (i + 1) % n
        m.face([(*bd[i], zc[i]), (*bd[j], zc[j]), (*c, zm)], 0)


# ---------------------------------------------------------------- edifícios


def altura_telhado(poly, inclinacao=24):
    s = simplificar(poly)
    if len(s) == 4 and abs(area(s)) > 0.85 * abs(area(poly)):
        return _retangulo(s)[2] / 2 * math.tan(math.radians(inclinacao))
    return min(2.2, 0.25 * math.sqrt(abs(area(poly))))


def telhado_4aguas(m, base, z, inclinacao=24, mat=1):
    """Telhado de quatro águas sobre um polígono quase retangular de 4 vértices."""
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


def telhado_generico(m, base, z, mat=1):
    b = np.array(base)
    if area(b) < 0:
        b = b[::-1]
    c = b.mean(0)
    inset = c + (b - c) * 0.45
    h = min(2.2, 0.25 * math.sqrt(abs(area(b))))
    n = len(b)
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
    if len(s) == 4 and abs(area(s)) > 0.85 * abs(area(poly)):
        telhado_4aguas(m, s, z1, mat=mat_tel)
    else:
        telhado_generico(m, poly, z1, mat=mat_tel)
    return z1, medido


MEDIDAS = {}  # o que se mediu no LiDAR, para conferir e citar no penela.json
PERFIS = {}  # perfis das muralhas (saida/perfis.npz), para conferência


def igreja():
    """Igreja de São Miguel: planta do OSM; cumeeiras e torre medidas no MDS; vãos e coruchéu
    pelas fotografias."""
    m = Malha()  # 0 cal, 1 telha, 2 sombra, 3 cantaria
    poly = geom(osm("3904babc", "edificios"))
    if area(poly) < 0:
        poly = poly[::-1]
    fa, fb = P(-30.6, 9.6), P(-39.5, 23.3)  # cunhais da fachada (sul e oeste)
    larg = np.linalg.norm(fb - fa)
    v = unit(fb - fa)  # ao longo da fachada, de sul para norte
    u = np.array([v[1], -v[0]])  # eixo da igreja, da fachada para a cabeceira
    if u @ (P(-11, 22) - fa) < 0:
        u = -u
    adro = float(cota(*np.array([fa, fb, (fa + fb) / 2]).T).mean())  # chão diante da fachada
    z0 = float(cota(*poly.T).min()) - 0.5
    uv = np.stack([(poly - fa) @ u, (poly - fa) @ v], 1)
    comp = 23.2  # corpo principal: u de 0 a 23,2 m e v de 0 à largura da fachada (planta OSM)

    def quad(v0, v1, u0, u1):
        c = np.array([fa + v * v0 + u * u0, fa + v * v0 + u * u1, fa + v * v1 + u * u1, fa + v * v1 + u * u0])
        return c if area(c) > 0 else c[::-1]

    def faixa(v0, v1, u0=1.0, u1=comp - 1.0, q=50):
        return medir(quad(v0, v1, u0, u1), q=q)

    # Telhado do corpo principal (três naves sob um só telhado, como mostra o MDS): cumeeira onde a
    # faixa ao longo do eixo é mais alta; beirados sul e norte medidos junto às paredes.
    vs = np.arange(2.0, larg - 1.5, 0.5)
    perfil_v = np.array([faixa(x - 0.25, x + 0.25, q=50) for x in vs])
    v_cume = float(vs[int(np.nanargmax(perfil_v))])
    cume = faixa(v_cume - 0.75, v_cume + 0.75, q=90)
    beiral_s = faixa(0.5, 1.5)
    beiral_n = faixa(larg - 1.5, larg - 0.5)
    p = lambda vv, uu, z: (*(fa + v * vv + u * uu), z)
    m.face([p(0, 0, beiral_s), p(0, comp, beiral_s), p(v_cume, comp, cume), p(v_cume, 0, cume)], 1)
    m.face([p(v_cume, 0, cume), p(v_cume, comp, cume), p(larg, comp, beiral_n), p(larg, 0, beiral_n)], 1)
    m.face([p(0, 0, beiral_s), p(v_cume, 0, cume), p(larg, 0, beiral_n)], 0)  # empena da fachada
    m.face([p(larg, comp, beiral_n), p(v_cume, comp, cume), p(0, comp, beiral_s)], 0)
    for vv, zz in ((0, beiral_s), (larg, beiral_n)):  # paredes laterais até ao beirado
        m.face([p(vv, 0, z0), p(vv, comp, z0), p(vv, comp, zz), p(vv, 0, zz)], 0)
    for uu in (0, comp):
        m.face([p(0, uu, z0), p(larg, uu, z0), p(larg, uu, beiral_n), p(0, uu, beiral_s)], 0)

    # anexo norte (u de 11 a 23,2 m, v até 20,7 m na planta OSM): telhado de uma água, medido
    v_max = float(uv[:, 1].max())
    an_in, an_out = faixa(larg + 0.3, larg + 1.3, 11.5, comp - 0.5), faixa(v_max - 1.2, v_max - 0.4, 11.5, comp - 0.5)
    an_in = min(an_in, beiral_n)
    m.face([p(larg, 11, z0), p(v_max, 11, z0), p(v_max, 11, an_out), p(larg, 11, an_in)], 0)
    m.face([p(v_max, comp, z0), p(larg, comp, z0), p(larg, comp, an_in), p(v_max, comp, an_out)], 0)
    m.face([p(v_max, 11, z0), p(v_max, comp, z0), p(v_max, comp, an_out), p(v_max, 11, an_out)], 0)
    m.face([p(larg, 11, an_in), p(v_max, 11, an_out), p(v_max, comp, an_out), p(larg, comp, an_in)], 1)

    # cabeceira (u de 23,2 a 25,5 m, v de 3,2 a 11,3 m): volume baixo com telhado medido
    cab = quad(3.2, 11.3, comp, float(uv[:, 0].max()))
    cab_topo = medir(desvio(cab, 0.3, True), q=90)
    if math.isnan(cab_topo) or cab_topo < adro + 2.5:
        cab_topo = adro + 4.0
    m.prisma(cab, z0, cab_topo - 1.0, 0, topo=False)
    telhado_generico(m, cab, cab_topo - 1.0, mat=1)

    # Fachada (fotografia da fachada, out. 2026): porta de madeira retangular com aro de cantaria no
    # eixo da nave, janela retangular por cima, friso a meia altura, cunhais e pináculos de cantaria
    # e cruz no vértice do frontão.
    nf = -u
    pc = fa + v * v_cume

    # porta e janela com fundo (guia de fidelidade às fotos): aro de cantaria de 0,25 m, a sair 0,25 m da face
    vao_fundo(m, pc, v, nf, contorno_ret(1.5, adro, adro + 3.0), 0.25, 4, 3, aro=0.25)  # porta de madeira
    vao_fundo(m, pc, v, nf, contorno_ret(1.0, adro + 4.4, adro + 5.6), 0.25, 2, 3, aro=0.25)  # janela
    m.caixa(fa + v * larg / 2 + nf * 0.12, v, larg + 0.3, 0.3, adro + 6.0, adro + 6.35, 3)  # friso
    for vv, zz in ((0.0, beiral_s), (larg, beiral_n)):
        cc_ = fa + v * vv + nf * 0.1 + v * (0.3 if vv == 0 else -0.3)
        m.caixa(cc_, v, 0.6, 0.3, z0, zz + 0.2, 3)  # cunhal
        m.caixa(cc_, v, 0.35, 0.35, zz + 0.2, zz + 0.5, 3)
        m.prisma([cc_ + np.array([math.cos(k * math.pi / 2 + math.pi / 4), math.sin(k * math.pi / 2 + math.pi / 4)]) * 0.16 for k in range(4)],
                 zz + 0.5, zz + 0.6, 3)
        piramide(m, cc_, 0.15, zz + 0.6, zz + 1.5, 3)
    # Frontão (volta 1 da 1.0, condição G08; foto Castelo de penela (57)): o corpo central da fachada sobe acima do
    # friso num pano de c. 0,6 da largura com cornija e frontão triangular de cantaria, pináculos nos dois cantos e a
    # cruz no vértice, um pouco acima da cumeeira; os lados ficam com o beirado e os pináculos dos cunhais.
    wc = min(0.62 * larg, 9.0)
    c0f, c1f = v_cume - wc / 2, v_cume + wc / 2
    zf0, zf1, zap = adro + 6.35, cume - 2.3, cume + 0.35
    extrudir(m, [(c0f, zf0), (c1f, zf0), (c1f, zf1), (v_cume, zap), (c0f, zf1)], fa + nf * 0.22, v, -nf, 0.22, 0)
    m.caixa(fa + v * v_cume + nf * 0.3, v, wc + 0.4, 0.3, zf1 - 0.25, zf1, 3)  # cornija do frontão
    for (va, za), (vb, zb_) in (((c0f - 0.2, zf1), (v_cume, zap + 0.2)), ((v_cume, zap + 0.2), (c1f + 0.2, zf1))):
        barra(m, np.array([*(fa + v * va + nf * 0.3), za]), np.array([*(fa + v * vb + nf * 0.3), zb_]), 0.13, 3)
    for vv in (c0f, c1f):  # pilastras e pináculos
        m.caixa(fa + v * vv + nf * 0.3, v, 0.45, 0.2, zf0, zf1, 3)
        cc_ = fa + v * vv + nf * 0.3
        m.caixa(cc_, v, 0.32, 0.32, zf1, zf1 + 0.3, 3)
        piramide(m, cc_, 0.13, zf1 + 0.3, zf1 + 1.2, 3)
    # cruz no vértice do frontão
    topo = fa + v * v_cume + nf * 0.2
    m.caixa(topo, v, 0.18, 0.18, zap, zap + 1.3, 3)
    m.caixa(topo, v, 0.75, 0.18, zap + 0.75, zap + 0.93, 3)

    # Torre sineira (planta OSM). No MDS o topo das paredes é um patamar e o vértice do coruchéu o
    # ponto mais alto; sineiras, relógio, janela, pináculos e cata-vento pela fotografia da fachada.
    t = geom(osm("1d555fe5"))
    t = simplificar(t, 0.8)
    if area(t) < 0:
        t = t[::-1]
    vt = celulas(t)
    vertice = float(vt.max())
    cornija = float(np.percentile(vt, 30))
    if not (vertice - 7 < cornija < vertice - 2):
        cornija = vertice - 4.5
    m.prisma(t, z0, cornija, 0, topo=True)
    ct = t.mean(0)
    face_fr = min(range(len(t)), key=lambda i: ((t[i] + t[(i + 1) % len(t)]) / 2 - ct) @ u)
    a, b = t[face_fr], t[(face_fr + 1) % len(t)]
    ft = unit(b - a)
    out = unit(np.array([(b - a)[1], -(b - a)[0]]))
    mid = (a + b) / 2
    alt_t = cornija - adro
    for dx in (-0.8, 0.8):  # duas sineiras lado a lado, cada uma com o seu sino (G08)
        vao_fundo(m, mid + ft * dx, ft, out, contorno_arco(0.9, adro + 0.48 * alt_t, 0.9), 0.3, 2, 3, aro=0.12)  # sineira
        zs_ = adro + 0.48 * alt_t + 0.35
        cs_ = mid + ft * dx + out * 0.05
        for k_ in range(6):
            r0_, r1_ = 0.32 - 0.025 * k_, 0.32 - 0.025 * (k_ + 1)
            m.prisma([cs_ + ft * r0_ * math.cos(a_) + out * 0.1 * math.sin(a_) for a_ in np.linspace(0, math.pi, 7)],
                     zs_ + 0.09 * k_, zs_ + 0.09 * (k_ + 1), 4)
    vao_fundo(m, mid, ft, out, contorno_arco(0.5, adro + 0.66 * alt_t, 0.6), 0.25, 2, 3, aro=0.1)  # janela pequena
    cc = mid + out * 0.04
    zr = cornija - 0.06 * alt_t - 0.1
    m.face([(*(cc + ft * 0.62 * math.cos(k * math.pi / 8)), zr + 0.62 * math.sin(k * math.pi / 8)) for k in range(16)], 3)  # relógio
    # cornija, coruchéu caiado, pináculos nos cunhais e cata-vento
    m.prisma(desvio(t, -0.15, True), cornija, cornija + 0.4, 3)
    ap = (*ct, vertice)
    tt = desvio(t, 0.35, True)
    for i in range(len(tt)):
        m.face([(*tt[i], cornija + 0.4), (*tt[(i + 1) % len(tt)], cornija + 0.4), ap], 0)
    for p_ in t:
        piramide(m, p_ + unit(ct - p_) * 0.25, 0.18, cornija + 0.4, cornija + 1.6, 3)
    m.caixa(ct, ft, 0.08, 0.08, vertice, vertice + 1.5, 3)
    m.caixa(ct, ft, 0.6, 0.08, vertice + 1.0, vertice + 1.1, 3)
    m.objeto("Igreja_Sao_Miguel", "igreja", ["cal", "telha", "sombra", "cantaria", "madeira"], GRUPOS["Igreja_Sao_Miguel"], uv=2.0)
    # adro (volta 2, L08; V07): mosaico xadrez preto e branco de 3 x 2 m diante da porta e duas tiras de lajes na
    # calçada, da fachada para o muro do adro; cada peça assenta no chão medido (sem tampos no ar)
    ma = Malha()
    muro_ = shapely.LineString(MURO_TERREIRO)

    def peca(c, larg_, prof_, mat_):
        q_ = [c + v * a_ * larg_ / 2 + nf * b_ * prof_ / 2 for a_, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        zq = cota(*np.array(q_).T)
        ma.caixa(c, v, larg_, prof_, float(zq.min()) - 0.15, float(zq.max()) + 0.03, mat_)

    for i_ in range(6):
        for j_ in range(4):
            peca(pc + v * (-1.25 + 0.5 * i_) + nf * (0.55 + 0.5 * j_), 0.5, 0.5, 1 + (i_ + j_) % 2)
    for lado_ in (-1, 1):
        for k_ in range(9):
            c_ = pc + v * (lado_ * 2.4) + nf * (2.8 + 0.7 * k_)
            if muro_.distance(shapely.Point(*c_)) > 1.4:
                peca(c_, 0.6, 0.68, 0)
    ma.objeto("Adro_Igreja", "igreja", ["laje", "xadrez_preto", "xadrez_branco"], GRUPOS["Igreja_Sao_Miguel"])
    MEDIDAS["igreja"] = {"adro": adro + ZREF, "cumeeira": cume + ZREF, "beirado_sul": beiral_s + ZREF,
                         "beirado_norte": beiral_n + ZREF, "anexo_norte": [an_out + ZREF, an_in + ZREF],
                         "cabeceira": cab_topo + ZREF, "torre_cornija": cornija + ZREF, "torre_vertice": vertice + ZREF,
                         "cumeeira_acima_adro": cume - adro, "torre_acima_adro": vertice - adro}


# ---------------------------------------------------------------- materiais e texturas


def textura_pedra(n=512):
    """Aparelho irregular de calcário/arenito em fiadas (3 m por repetição)."""
    r = np.random.default_rng(1310)
    tex = np.zeros((n, n, 3))
    m_px = n / 3.0
    y = 0
    while y < n:
        hf = int(r.uniform(0.22, 0.42) * m_px)
        x = -int(r.uniform(0, 0.6) * m_px)
        while x < n:
            wf = int(r.uniform(0.35, 0.95) * m_px)
            base = np.array([0.72, 0.66, 0.54]) * r.uniform(0.86, 1.10) + r.normal(0, 0.015, 3)
            x0, x1 = max(x, 0), min(x + wf, n)
            y1 = min(y + hf, n)
            if x1 > x0:
                tex[y:y1, x0:x1] = base
                tex[y:y1, x0:min(x0 + 2, x1)] *= 0.82
            x += wf
        tex[y:min(y + 2, n)] *= 0.8
        y += hf
    yy, xx = np.mgrid[0:n, 0:n] / n
    grao = fbm(xx * 40, yy * 40, 1.5, 21)[..., None]
    tex = tex * (0.86 + 0.24 * grao)
    return np.clip(tex, 0, 1)


def textura_grao(n=256):
    yy, xx = np.mgrid[0:n, 0:n] / n
    g = fbm(xx * 30, yy * 30, 2.0, 31)
    return np.repeat((0.84 + 0.22 * g)[..., None], 3, 2).clip(0, 1)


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


# ---------------------------------------------------------------- cena


limpar()
RAIZ_OB = bpy.data.objects.new("Castelo_Penela", None)
bpy.context.scene.collection.objects.link(RAIZ_OB)
RAIZ_OB["origem_lat"], RAIZ_OB["origem_lon"] = LAT0, LON0
RAIZ_OB["centro_m"] = [float(CENTRO[0]), float(CENTRO[1])]
RAIZ_OB["cota_zero"] = ZREF
RAIZ_OB["variante"] = CFG["variante"]
RAIZ_OB["versao"] = CFG["versao"]
GRUPOS = {}
for g in ["Terreno", "Muralhas", "Castelejo", "Torreoes", "Porta_Vila", "Porta_Traicao", "Brecha_Desaparecidas",
          "Igreja_Sao_Miguel", "Recinto", "Caminhos", "Vegetacao", "Vila"]:
    e = bpy.data.objects.new(g + "_grupo", None)
    bpy.context.scene.collection.objects.link(e)
    e.parent = RAIZ_OB
    GRUPOS[g] = e

# Pedra fotografada (kit.fotos, foto CC0 da Poly Haven; créditos em medidas.json "texturas_foto"): alvenaria
# irregular em fiadas baixas, com relevo nas juntas. Volta 1 da 1.0 (condição G14, piloto da PR #133): a imagem
# cobre 7,2 m (2048 px) e é um mosaico de recortes da foto em células de 1,2 m, para a mesma pedra não voltar a
# aparecer a cada 3 m; cor recolorida para a M01 medida (#887c6f: média das faces ao sol e à sombra).
M_PEDRA = 7.2
_TEX_P, _ALT_P = textura_foto("old_stone_wall", n=2048, metros=M_PEDRA, cor=(0.59, 0.525, 0.42), contraste=0.9,
                              metros_foto=3.0, saturacao=0.7, liquen=0.04, semente=71, mosaico=1.2, variacao=0.16)
pedra = imagem("pedra", _TEX_P)
grao = imagem("grao", textura_grao())
MATS["pedra"] = material_kit("pedra", (1, 1, 1), 0.92, pedra, normal=imagem("pedra_n", normais(_ALT_P, M_PEDRA)), forca=0.8,
                             vcor=True)
# muro de suporte do adro (M06): calcário creme em cubos, mais claro do que a alvenaria dos panos (V07)
_TEX_A, _ALT_A = textura_foto("old_stone_wall", n=1024, metros=M_PEDRA, cor=(0.76, 0.64, 0.48), contraste=0.8,
                              metros_foto=3.0, saturacao=0.6, liquen=0.03, semente=73, mosaico=1.2, variacao=0.12)
MATS["pedra_adro"] = material_kit("pedra_adro", (1, 1, 1), 0.92, imagem("pedra_adro", _TEX_A),
                                  normal=imagem("pedra_adro_n", normais(_ALT_A, M_PEDRA)), forca=0.8, vcor=True)
material("sombra", (0.13, 0.11, 0.09), 1.0)
# M04 #e8e7e7 medido na vitrina (a luz do visor é quente); volta 2 (G09): albedo 1,0 e menos rugoso, sem mexer na luz
material("cal", (1.0, 1.0, 1.0), 0.4)
material("laje", (0.80, 0.78, 0.73), 0.9)  # lajes de granito/calcário claro (adro, terreiro, remate do muro do adro)
material("xadrez_preto", (0.14, 0.14, 0.15), 0.8)
material("xadrez_branco", (0.90, 0.89, 0.86), 0.8)
material("tronco_palmeira", (0.48, 0.40, 0.31), 0.95)
material("folha_palmeira", (0.33, 0.42, 0.20), 0.85)
material("moldura_ocre", (0.79, 0.66, 0.42), 0.8)  # molduras das janelas da casa paroquial (#c9a86a)
material("vidro_casa", (0.16, 0.19, 0.22), 0.2)
material("caixilho_casa", (0.90, 0.90, 0.88), 0.6)
material("pala_metal", (0.24, 0.25, 0.26), 0.5)  # pala da casa paroquial (#3c3f42)
material("tabuado_traicao", (0.54, 0.48, 0.40), 0.85)  # passadiço da Porta da Traição (#8a7a66)
material("portao_casa", (0.55, 0.55, 0.53), 0.6)  # portão de chapa da casa paroquial
material("telha", (0.88, 0.46, 0.29), 0.8)  # M05 #d68867
material("cantaria", (0.82, 0.79, 0.72), 0.9)
material("capa", (0.80, 0.76, 0.68), 0.9)  # capas claras dos merlões (G15)
material("metal_guarda", (0.30, 0.31, 0.32), 0.45)  # guardas de tubo e cabo de aço do castelejo (G03)
material("bandeira_verde", (0.0, 0.40, 0.0), 0.8)
material("bandeira_vermelho", (0.80, 0.05, 0.05), 0.8)
material("agua", (0.10, 0.12, 0.11), 0.15)
material("poste_preto", (0.06, 0.06, 0.06), 0.6)  # vedações de postes pretos com corda do terreiro (G10)
# silharia da torre-porta: fiadas regulares de silhares de 30-40 cm, mais clara e lisa do que a alvenaria dos
# panos (foto 05 da revisão; cor #b8ab8e). A foto cobre 2,5 m, como os UV deste objeto.
# Volta 1 da 1.0: 5 m por imagem, mosaico só na horizontal (as fiadas mantêm a cota); cor para a M02 (#c9bba9)
M_SILH = 5.0
_TEX_S, _ALT_S = textura_foto("stone_brick_wall_001", n=1024, metros=M_SILH, cor=(0.79, 0.74, 0.64), contraste=0.8,
                              metros_foto=2.5, saturacao=0.5, liquen=0.03, semente=72, mosaico=1.25,
                              mosaico_vertical=False, variacao=0.14)
MATS["silharia"] = material_kit("silharia", (1, 1, 1), 0.88, imagem("silharia", _TEX_S),
                                normal=imagem("silharia_n", normais(_ALT_S, M_SILH)), forca=0.7)
material("calcada", (0.71, 0.69, 0.65), 0.95)
material("terreno", (1, 1, 1), 0.97, grao, vcor=True)
# falésias de arenito e calcário: foto de arriba em estratos (CC0), clara e neutra; a cor vem dos vértices
# Volta 1 da 1.0: 8 m por imagem em mosaico de recortes de 2 m e contraste baixo (os estratos da foto liam-se como
# riscas castanhas a 4 m; o arenito de Penela é liso, com manchas de líquen e fendas fundas)
# Volta 2 (revisão 1, G14 e nota do coordenador): o arenito do castelejo é cinzento-acastanhado (M03), de grão grosso,
# com manchas de líquen escuro; a foto de arriba em mosaico dava creme-rosado liso e células à vista nos degraus e
# nos penedos. Passa a foto de rocha granulosa (rock_01, CC0) sem mosaico (sem costuras), 6 m por imagem, contraste
# alto e líquen escuro em pintas; as manchas grandes de líquen vêm da cor dos vértices.
M_ROCHA = 6.0
_TEX_R, _ALT_R = textura_foto("rock_01", n=1024, metros=M_ROCHA, cor=(0.90, 0.81, 0.70), contraste=1.5, saturacao=0.35,
                              semente=73, variacao=0.05, liquen=0.16, liquen_cor=(0.20, 0.20, 0.22))
# (variação larga quase nula: nas faces chanfradas dos degraus a projeção muda de face para face e as manchas de 2 m
# da textura liam-se como células claras e escuras; o tom largo vem da cor dos vértices, que é contínua)
MATS["rocha"] = material_kit("rocha", (1, 1, 1), 0.93, imagem("rocha", _TEX_R), vcor=True,
                             normal=imagem("rocha_n", normais(_ALT_R, M_ROCHA)), forca=1.0)
# casas da vila: um só cinzento claro, paredes e telhados, para o destaque ficar no castelo e na igreja
material("cinza_viz", (0.74, 0.74, 0.73), 0.9)
material("base", (0.33, 0.26, 0.20), 0.95)
material("caminho", (0.74, 0.72, 0.67), 0.95)
material("arvore", (1, 1, 1), 0.9, None, vcor=True)
material("madeira", (0.42, 0.25, 0.13), 0.8)
material("madeira_escada", (0.29, 0.23, 0.18), 0.85)  # escada de madeira do castelejo (#4a3a2e)
material("corda", (0.79, 0.71, 0.54), 0.95)  # corrimãos de corda (#c9b48a)

# ---------------------------------------------------------------- rocha por baixo das muralhas
# Revisão do perito (13 nov. 2026, P1-1 e P1-2): quase toda a cerca assenta em bancadas e falésias de arenito e
# calcário ocre; a alvenaria só começa na crista da rocha (5–8 m de pano por cima). Os panos desciam até ao pé
# da encosta do MDT, que debaixo das muralhas é interpolado. Aqui, antes de tudo, o MDT sobe (só sobe) numa
# faixa de 1,6 m à frente de cada pano e à volta de cada torre até ALV_MAX abaixo do topo: a alvenaria acaba aí
# e por baixo fica a falésia (as faces íngremes do terreno passam a rocha). E o castelejo não é um poço: o
# LiDAR dá-o todo como edifício e o MDT interpola o chão a c. 291 m, mas o MDS mostra a plataforma de rocha a
# c. 300,6 m; dentro dele o chão passa a ser o MDS filtrado.
ALV_MAX = 8.0     # alvenaria abaixo do topo das ameias, nos panos (fotografias: 5–8 m sobre a rocha)
ALV_MAX_T = 9.0   # nas torres e no cubelo
_LX, _LY = np.meshgrid(LXS, LXS)


TALUDE_ROCHA = 2.5  # declive da falésia que desce do pé da alvenaria até encontrar o MDT (c. 68°)
PERIM_POLY = shapely.Polygon(perimetro)
# nem à volta do 1.º torreão à direita da porta (ponto de controlo da volta 1, V02: a rocha subida ao pé dele
# ficava como uma laje bege à frente do pano; nas fotos Porta da vila 02 e Vistas 08 é calçada até à alvenaria)
SEM_ROCHA_PV = shapely.Polygon(torres["torreao_poente_2"]).buffer(7.0)
CAST_POLY = shapely.Polygon(castelejo)


def subir_ao_pe(linha, pe, fora_de, alcance=12.0, patamar=0.6):
    """MDT = max(MDT, pé − TALUDE_ROCHA × (d − 0,6)) do lado de fora da linha (fora do polígono fora_de), com d a
    distância à linha (plana até `patamar`) e o pé interpolado ao longo dela: a rocha chega ao pé da alvenaria e desce em falésia,
    com bordos contínuos (sem os degraus da grelha)."""
    ln = shapely.LineString(linha)
    s_lin = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(linha, axis=0), axis=1))])
    x0, y0, x1, y1 = ln.buffer(alcance).bounds
    c0, c1 = np.searchsorted(LXS, [x0, x1])
    r0, r1 = np.searchsorted(LXS, [y0, y1])
    sx, sy = _LX[r0:r1 + 1, c0:c1 + 1], _LY[r0:r1 + 1, c0:c1 + 1]
    pts = shapely.points(sx, sy)
    d = shapely.distance(ln, pts)
    alvo = np.interp(shapely.line_locate_point(ln, pts), s_lin, pe) - TALUDE_ROCHA * np.clip(d - patamar, 0, None)
    S_, D_ = pv_sd(sx, sy)
    k = (d < alcance) & ~shapely.contains_xy(fora_de, sx, sy) \
        & ~((S_ > PV["s0"] - 6.0) & (S_ < PV["direita"][1] + 4.5) & (D_ > PV["d0"] - 4.0) & (D_ < PV["d1"] + 8.0))\
        & ~shapely.contains_xy(SEM_ROCHA_PV, sx, sy)
    blk = MDT[r0:r1 + 1, c0:c1 + 1]
    n = int((k & (blk < alvo)).sum())
    blk[k] = np.maximum(blk[k], alvo[k])
    return n


def assentar_na_rocha():
    sub = 0
    # Porta da Vila (ponto de controlo da volta 1, G05/V02): à direita da torre o MDT sobe em rampa por baixo do
    # 1.º torreão (o LiDAR dá-o como edifício maior do que a planta do OSM e o MDT interpola-o), e a rampa ficava
    # fora da obra como uma laje de rocha à frente do pano. Na foto, a calçada e o saibro chegam à alvenaria: fora
    # dos panos e das torres, a menos de 16 m da porta, o chão desce ao mínimo local (3,5 m) do MDT.
    r_pv = 16.0
    c0, c1 = np.searchsorted(LXS, [PORTA_VILA[0] - r_pv - 4, PORTA_VILA[0] + r_pv + 4])
    r0, r1 = np.searchsorted(LXS, [PORTA_VILA[1] - r_pv - 4, PORTA_VILA[1] + r_pv + 4])
    sx, sy = _LX[r0:r1 + 1, c0:c1 + 1], _LY[r0:r1 + 1, c0:c1 + 1]
    obra = PERIM_POLY.union(shapely.union_all([shapely.Polygon(b).buffer(0) for b in torres.values()])).buffer(1.2)
    _, D_ = pv_sd(sx, sy)
    zona = (np.hypot(sx - PORTA_VILA[0], sy - PORTA_VILA[1]) < r_pv) & ~shapely.contains_xy(obra, sx, sy) \
        & (D_ > PV["d1"] - 0.5)
    blk = MDT[r0:r1 + 1, c0:c1 + 1]
    baixo = ndi.minimum_filter(blk, size=7)
    blk[zona] = np.minimum(blk[zona], baixo[zona] + 0.25)
    # O castelejo (volta 1 da 1.0, condições G01/G02): o chão de dentro é a rocha nua inclinada que o MDS mede
    # (fotosferas sv04 a sv07: c. 301 m, 3 a 4 m abaixo dos merlões). O LiDAR dá o castelejo todo como edifício e o
    # MDT interpola-o a c. 294 m, por isso dentro da linha do muro (a do OSM encostada à crista do MDS) o chão passa a
    # ser o MDS das células longe dos muros, estendido até eles e alisado. Por fora já não se sobe o MDT: o rochedo
    # é uma malha própria (rochedo_castelejo).
    lin_c, _ = ajustar(castelejo, True)
    cast_in = shapely.Polygon(lin_c).buffer(-0.4)
    nucleo = shapely.Polygon(lin_c).buffer(-1.9)  # sem as células dos muros (1,8 m) nem das ameias
    x0, y0, x1, y1 = cast_in.bounds
    c0, c1 = np.searchsorted(LXS, [x0 - 2, x1 + 2])
    r0, r1 = np.searchsorted(LXS, [y0 - 2, y1 + 2])
    sx, sy = _LX[r0:r1 + 1, c0:c1 + 1], _LY[r0:r1 + 1, c0:c1 + 1]
    nuc = shapely.contains_xy(nucleo, sx, sy) & ~VEG[r0:r1 + 1, c0:c1 + 1]
    _, (ri, ci) = ndi.distance_transform_edt(~nuc, return_indices=True)
    plat = ndi.gaussian_filter(MDS[r0:r1 + 1, c0:c1 + 1][ri, ci], 1.2)
    k = shapely.contains_xy(cast_in, sx, sy)
    blk = MDT[r0:r1 + 1, c0:c1 + 1]
    blk[k] = plat[k]
    chao_cast = float(np.median(blk[k]))
    # à frente dos panos (o exterior é fora do perímetro). Ao pé da Porta da Vila e do pano a cada lado não há rocha
    # (Commons Porta da vila 02 e Vistas 08: calçada e saibro até à silharia; a rocha só começa depois do 2.º torreão)
    # (volta 4, Y17: junto ao castelejo os panos nascente e norte chegam aos 305 m da coroa, e a rocha subida até 8 m
    # abaixo deles fazia cunhas fora do rochedo, que já é malha própria; ali fica o MDT do LiDAR)
    for linha, esp, fech, fora_de in [(l_, MUR["espessura"], False, PERIM_POLY.union(CAST_POLY.buffer(6.0)))
                                      for l_ in SECTORES.values()]:
        lin, topo, _, _ = perfil(linha, esp, fechada=fech)
        if fech:
            lin, topo = np.vstack([lin, lin[:1]]), np.append(topo, topo[0])
        sub += subir_ao_pe(lin, topo - ALV_MAX, fora_de, patamar=esp / 2 + 0.5)
    # à volta das torres e do cubelo
    bases = [b if area(b) > 0 else b[::-1] for b in torres.values()]
    bases.append(np.array([CUBELO + 2.8 * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, 2 * math.pi, 18, endpoint=False)]))
    for b in bases:
        tp = medir(desvio(b, 0.3, True) if abs(area(b)) > 6 else b, q=95)
        anel = np.vstack([b, b[:1]])
        # (volta 4, Y07: sem tirar a planta da torre; tirá-la deixava, ao longo das faces oblíquas à grelha, uma
        # escada de células baixas e altas que se via como dentes ao pé da torre; debaixo da torre não se vê)
        sub += subir_ao_pe(anel, np.full(len(anel), tp - ALV_MAX_T), PERIM_POLY.difference(shapely.Polygon(b).buffer(1.0)),
                           alcance=10.0, patamar=0.5)
    MEDIDAS["rocha"] = {"alvenaria_max": ALV_MAX, "alvenaria_max_torres": ALV_MAX_T, "celulas_subidas": sub,
                        "chao_castelejo": round(chao_cast + ZREF, 1)}


def rochedo_castelejo():
    """Rochedo de arenito do castelejo (condição G01; fotos Commons H(15), H(17), H(21), H(25), H(38) e Street View
    sv08). A muralha com os merlões fica só na coroa: por baixo dela é rocha nua até ao chão, com bancadas
    horizontais, fendas verticais e lobos arredondados que se debruçam para fora, e a sul uma plataforma com 7 degraus
    largos talhados na rocha e um penedo enorme encostado. A alvenaria tem 3,5 m de altura no bico sul (H15: só as
    ameias e o parapeito) e cresce para norte até 5,7 m (H21, H25: no canto nordeste o muro é mais alto do que a
    rocha). A malha sai da linha do muro (a do OSM encostada à crista do MDS) em raios para fora, a descer até ao MDT.
    Devolve a cota da rocha debaixo do muro em cada vértice da linha (o muro acaba aí) e a pegada a tirar ao chão."""
    lin, topo, _, _ = perfil(castelejo, 1.8, fechada=True)
    if area(lin) < 0:
        raise SystemExit("castelejo devia estar no sentido anti-horário")
    tns = (lin[:, 1] - lin[:, 1].min()) / np.ptp(lin[:, 1])
    # ponto de controlo da volta 1: a rocha ocupa mais de metade da altura (H15, H38); a alvenaria fica nos 3,0 m
    # de cima no bico sul e cresce para norte até 4,5 m (só o parapeito e as ameias têm 1,95 m)
    alv = 3.0 + 1.5 * tns
    # penedo enorme da face sul-poente (H15: massa arredondada e lisa, com uma fenda vertical, que sobe até perto
    # dos merlões): faz parte do rochedo, a c. 4 m do bico sul para poente; por cima dele só parapeito e ameias
    fl = np.vstack([lin, lin[:1]])
    sl_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(fl, axis=0), axis=1))])
    L_ = sl_[-1]
    s_bico = sl_[int(np.argmin(lin[:, 1]))]
    # volta 2 (nota do coordenador, V05/H15): a fenda vertical fica a 1,4 m do bico para poente; à esquerda dela
    # (poente) a face é vertical em bancadas, à direita (nascente) é o penedo único, centrado 3 m para lá da fenda
    s_fenda = (s_bico - 1.4) % L_
    s_pen = (s_fenda + 3.0) % L_

    def junto_penedo(s_, larg=3.5):
        dd = np.abs(s_ - s_pen)
        dd = np.minimum(dd, L_ - dd)
        return np.exp(-(dd / larg) ** 2)

    alv = alv - (alv - 2.2) * junto_penedo(sl_[:-1])
    # linha fina (0,33 m) para as fendas e as bancadas
    fech = np.vstack([lin, lin[:1]])
    sl = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(fech, axis=0), axis=1))])
    ss = np.arange(0, sl[-1], 0.33)
    lf = np.stack([np.interp(ss, sl, fech[:, 0]), np.interp(ss, sl, fech[:, 1])], 1)
    ztop_f = np.interp(ss, sl, np.append(topo - alv, topo[0] - alv[0]))
    nf = len(lf)
    # normais para fora, alisadas ao longo de c. 2 m (nas esquinas reentrantes os raios não se cruzam)
    nr = lf - desvio(lf, 1.0, True)
    ker = np.ones(7) / 7
    nr = np.stack([np.convolve(np.pad(nr[:, k], 3, mode="wrap"), ker, mode="valid") for k in range(2)], 1)
    nr /= np.linalg.norm(nr, axis=1)[:, None]
    # chão por fora: o mais baixo do MDT entre 1,2 e 4 m da linha
    g = np.min([cota(*(lf + nr * r).T) for r in np.arange(1.2, 4.01, 0.4)], axis=0)
    H = np.clip(ztop_f - g, 0, None)
    # volta 2 (revisão 1, item 1; nota do coordenador): a massa segue a pegada do muro. A face exterior do muro está a
    # 0,9 m da linha; a rocha sai só 0,1 a 0,4 m dela, com bancadas horizontais de 0,6 a 1,2 m que se debruçam (balanços)
    # e poucas fendas, e só o penedo sul-poente (H15) sai 1,3 m mais, redondo, com uma fenda vertical a separá-lo
    pen = junto_penedo(ss)
    r_ = np.random.default_rng(1087)
    # fendas: a cada 4-8 m, 0,25-0,5 m de fundo, estreitas, só num troço da altura (não fazem colunas)
    fendas_ = []
    s_k = 0.0
    while s_k < sl[-1] - 2.0:
        s_k += r_.uniform(4.0, 8.0)
        fendas_.append((s_k, r_.uniform(0.25, 0.5), r_.uniform(0.0, 0.3), r_.uniform(0.6, 1.0)))
    K = 44
    t = np.linspace(0, 1, K)
    fenda2 = np.zeros((nf, K))
    for s_k, dp, ta, tb in fendas_:
        dd = np.minimum(np.abs(ss - s_k), sl[-1] - np.abs(ss - s_k))
        janela = np.clip((t - ta) / 0.08, 0, 1) * np.clip((tb - t) / 0.08, 0, 1)
        fenda2 = np.maximum(fenda2, dp * np.exp(-(dd / 0.15) ** 2)[:, None] * janela[None, :])
    # a fenda vertical do penedo do bico (H15), entre ele e o resto do rochedo, de cima a baixo
    dd = np.abs(ss - s_fenda)
    dd = np.minimum(dd, sl[-1] - dd)
    fenda2 = np.maximum(fenda2, 1.0 * np.exp(-(dd / 0.3) ** 2)[:, None] * np.clip(t / 0.06, 0, 1)[None, :])
    fenda = fenda2.max(axis=1)
    R = np.zeros((nf, K))
    Zr = np.zeros((nf, K))
    for it in range(2):  # o pé do rochedo procura o MDT onde a rocha acaba
        gz = g if it == 0 else cota(*(lf + nr * R[:, -1:]).T)
        Zr = ztop_f[:, None] - t[None, :] * np.clip(ztop_f - gz, 0, None)[:, None]
        S2 = ss[:, None] + 0 * t
        prof = np.clip(t / 0.12, 0, 1) ** 0.7
        sal = 0.12 + 0.18 * np.clip(fbm(S2, 0 * S2, 9.0, 41), 0, 1)  # 0,1 a 0,3 m além da face do muro
        # bancadas com balanço: cada camada sai mais em cima e recolhe em baixo (dente de serra), 0,6-1,2 m de alto
        fase = Zr / 0.9 + 0.15 * fbm(S2, Zr * 0.3, 6.0, 43)
        dente = (fase - np.floor(fase)) ** 1.5
        banc = 0.22 * dente * (fbm(S2, Zr, 4.0, 47) > 0.3)
        R = (0.92 + sal * prof[None, :] + banc * prof[None, :] - fenda2 + 0.04 * fbm(S2, Zr, 1.2, 44)
             + 1.4 * pen[:, None] * np.sin(math.pi * np.clip((t - 0.03) / 0.92, 0, 1))[None, :] ** 0.45)
        R[:, 0] = 0.92
    # anéis: rebordo debaixo do muro (0,5 m: fica dentro da alvenaria), rocha e saia 0,7 m abaixo do chão
    r_saia = R[:, -1] + 0.5
    z_saia = cota(*(lf + nr * r_saia[:, None]).T) - 0.7
    R = np.hstack([np.full((nf, 1), 0.5), R, r_saia[:, None]])
    Zr = np.hstack([ztop_f[:, None], Zr, z_saia[:, None]])
    Kt = R.shape[1]
    V = np.concatenate([lf[:, None, :] + nr[:, None, :] * R[..., None], Zr[..., None]], 2).reshape(-1, 3)
    idx = np.arange(nf * Kt).reshape(nf, Kt)
    fs = []
    for i in range(nf):
        j = (i + 1) % nf
        for k in range(Kt - 1):
            fs.append([idx[i, k], idx[i, k + 1], idx[j, k + 1], idx[j, k]])
    # cor de arenito (M03, #988774), mais escura nas fendas, nas bancadas e para baixo; manchas de líquen
    tt = np.hstack([np.zeros((nf, 1)), np.tile(t, (nf, 1)), np.ones((nf, 1))]).ravel()
    sv = np.repeat(ss, Kt)
    # (acabamento: sem faixas; só as fendas escurecem, e o pé um pouco)
    escuro = (1 - 0.55 * np.clip(np.repeat(fenda / 1.2, Kt), 0, 1) * (tt > 0.04)) * (0.98 - 0.10 * tt)
    liq = 0.90 + 0.16 * fbm(sv, V[:, 2], 2.5, 45)
    # cinzento-acastanhado neutro (a cor vem da textura) e manchas de líquen escuro de 0,5 a 2 m (foto H15)
    COR_ROCHA = np.array([0.96, 0.95, 0.93])
    cor = COR_ROCHA[None, :] * (escuro * liq * liquen_escuro(sv, V[:, 2]))[:, None]
    # degraus talhados a sul (H15: 6 a 7 degraus largos, 0,3-0,4 m de alto e 1-1,5 m de piso), da plataforma ao pé
    # do rochedo, e o penedo enorme encostado ao bico sul
    m = Malha()
    i_s = int(np.argmin(lf[:, 1]))
    bico = lf[i_s]
    eixo = np.array([0.15, 1.0]) / np.hypot(0.15, 1.0)
    ld = np.array([eixo[1], -eixo[0]])
    pe0 = bico - eixo * 9.0
    z0 = float(cota(*pe0))
    degraus = []

    def bancada(q, base, ztop, chanfro=0.12):
        """Bancada talhada na rocha e gasta (acabamento da volta 1, nota b): contorno redondo e torto, a aresta de cima
        comida em dois lanços (0,2 m de alto, 0,3 m para dentro) e o piso um pouco ondulado, sem arestas vivas."""
        rr = np.random.default_rng(int(abs(ztop) * 1000) % 9973)
        q1 = desvio(q, 0.04 + chanfro * 0.3, True)
        q2 = desvio(q, chanfro * 2.5, True)
        n_ = len(q)
        z1 = ztop - 0.12 - chanfro * 0.6 + rr.normal(0, 0.025, n_)
        z2 = ztop - 0.03 + rr.normal(0, 0.012, n_)
        aneis = [[(*q[i], base) for i in range(n_)],
                 [(*q[i], z1[i] - 0.06) for i in range(n_)],
                 [(*q1[i], z1[i] + 0.06) for i in range(n_)],
                 [(*q2[i], z2[i]) for i in range(n_)]]
        for a0, a1 in zip(aneis[:-1], aneis[1:]):
            for i in range(n_):
                j = (i + 1) % n_
                m.face([a0[i], a0[j], a1[j], a1[i]])
        m.face(aneis[-1])
        degraus.append(shapely.Polygon(q))

    def contorno(c, u, larg, prof, rr):
        """Bancada de cantos redondos e bordos tortos (c. 30 pontos), como as lajes gastas cortadas na rocha."""
        w = np.array([-u[1], u[0]])
        pts = []
        for k_, (fx, fy) in enumerate(((1, -1), (1, 1), (-1, 1), (-1, -1))):
            rc = rr.uniform(0.25, 0.6)
            cc = c + u * fx * (larg / 2 - rc) + w * fy * (prof / 2 - rc)
            a0 = (-0.5 + k_ * 0.5) * math.pi
            for f_ in np.linspace(0, 1, 5):
                an = a0 + f_ * math.pi / 2
                pts.append(cc + rc * (u * math.cos(an) + w * math.sin(an)))
            # pontos a meio do lado seguinte, tortos
            nxt = (((1, 1), (-1, 1), (-1, -1), (1, -1))[k_])
            p0 = pts[-1]
            ccn = c + u * nxt[0] * (larg / 2 - rc) + w * nxt[1] * (prof / 2 - rc)
            p1 = ccn + rc * (u * math.cos(a0 + math.pi / 2) + w * math.sin(a0 + math.pi / 2))
            nm = max(1, int(np.linalg.norm(p1 - p0) / 0.7))
            for f_ in np.linspace(0, 1, nm + 1)[1:-1]:
                pts.append(p0 + (p1 - p0) * f_ + rr.normal(0, 0.07, 2))
        q = np.array(pts) + rr.normal(0, 0.03, (len(pts), 2))
        return q if area(q) > 0 else q[::-1]

    # volta 2 (revisão 1, item 2): 7 lanços contíguos e largos (9 m a sul, H15), cada um uma laje que entra por baixo
    # do de cima até à plataforma (sem frestas entre eles), com o espelho gasto e o contorno torto
    # a ponta do pano nascente chega aos degraus (foto H15: a escada fica ao lado do pano): os degraus de cima
    # passavam por cima do adarve uns 8 cm e, com as normais certas (G14), o técnico dava a ponta do pano como
    # enterrada; cada degrau acaba agora na face do pano em vez de o cobrir
    pano_ne = shapely.LineString(ajustar(SECTORES["pano_nascente"])[0]).buffer(MUR["espessura"] / 2 + 0.03, cap_style=2,
                                                                               join_style=2)

    def sem_pano(q):
        P = shapely.Polygon(q)
        if not P.intersects(pano_ne):
            return q
        D = P.difference(pano_ne)
        if D.geom_type != "Polygon":
            D = max(D.geoms, key=lambda g_: g_.area)
        r = np.array(D.simplify(0.02).exterior.coords)[:-1]
        return r if area(r) > 0 else r[::-1]

    pisos = [r_.uniform(0.95, 1.45) for _ in range(7)]
    altos = [r_.uniform(0.28, 0.40) for _ in range(7)]
    s_fim = sum(pisos) + 2.8
    s_ = 0.0
    zk = z0
    for k in range(7):
        larg = 9.0 - 0.25 * k + r_.uniform(-0.3, 0.3)
        ang = r_.uniform(-0.04, 0.04)
        u_ = np.array([math.cos(ang) * ld[0] - math.sin(ang) * ld[1], math.sin(ang) * ld[0] + math.cos(ang) * ld[1]])
        prof_k = s_fim - s_
        c_ = pe0 + eixo * (s_ + prof_k / 2) + ld * r_.uniform(-0.2, 0.2)
        zk += altos[k]
        q = contorno(c_, u_, larg, prof_k, r_)
        q = sem_pano(q)
        bancada(q, float(np.min(cota(*q.T))) - 0.6, zk)
        s_ += pisos[k]
    # plataforma de cima, entre o último degrau e o pé do rochedo (a última laje já chega lá)
    zp = zk

    def penedo(c, rx, ry, rz, zb, semente, rot=0.0):
        """Penedo arredondado: esfera deformada pelo ruído, assente (e 0,5 m metida) no chão em zb."""
        rr = np.random.default_rng(semente)
        nu, nv = 28, 16
        ca, sa = math.cos(rot), math.sin(rot)
        pts = []
        for iv in range(nv + 1):
            v = -0.35 * math.pi / 2 + (math.pi / 2 * 1.30) * iv / nv
            for iu in range(nu):
                u = 2 * math.pi * iu / nu
                f = 1 + 0.07 * math.sin(2 * u + 1.3) + 0.05 * math.sin(5 * u + 0.4 * iv) + rr.normal(0, 0.012)
                x, y = rx * math.cos(v) * math.cos(u) * f, ry * math.cos(v) * math.sin(u) * f
                pts.append((c[0] + ca * x - sa * y, c[1] + sa * x + ca * y, zb - 0.5 + rz * (math.sin(v) + 0.35) / 1.35))
        for iv in range(nv):
            for iu in range(nu):
                a, b = iv * nu + iu, iv * nu + (iu + 1) % nu
                m.face([pts[a], pts[b], pts[b + nu], pts[a + nu]])
        m.face([pts[nv * nu + iu] for iu in range(nu)])
        m.face([pts[iu] for iu in range(nu)][::-1])
        return shapely.Polygon([(c[0] + ca * rx * math.cos(2 * math.pi * k / 16) * 0.8 - sa * ry * math.sin(2 * math.pi * k / 16) * 0.8,
                                 c[1] + sa * rx * math.cos(2 * math.pi * k / 16) * 0.8 + ca * ry * math.sin(2 * math.pi * k / 16) * 0.8) for k in range(16)])

    n_degraus = len(m.f)
    nv_degraus = len(m.v)
    # o penedo enorme do bico sul já não é uma esfera à parte: é um lobo do próprio rochedo (junto_penedo)
    # dois penedos soltos dentro do castelejo (sv04 a sv07), no chão de rocha
    cen = lin.mean(0)
    for k, (dy, rx, ry, rz) in enumerate(((-4.5, 2.4, 1.6, 1.1), (3.5, 1.8, 1.2, 0.8))):  # lajes baixas (sv da V10)
        p_ = cen + np.array([0.0, dy])
        if shapely.Polygon(lin).buffer(-2.4).contains(shapely.Point(p_)):
            penedo(p_, rx, ry, rz, float(cota(*p_)), 52 + k, rot=0.5 * k)
    v2 = np.array(m.v)
    # vértices partilhados nos degraus e nos penedos (volta 2, G14): a Malha faz vértices novos em cada face, o
    # sombreado saía face a face e as faces dos chanfros liam-se como células claras e escuras
    lab = np.r_[np.zeros(nv_degraus, int), np.ones(len(v2) - nv_degraus, int)]
    _, first, inv = np.unique(np.column_stack([np.round(v2, 3), lab]), axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).ravel()
    ordem = np.argsort(lab[first], kind="stable")  # degraus primeiro, como antes
    first = first[ordem]
    rank = np.empty(len(ordem), int)
    rank[ordem] = np.arange(len(ordem))
    inv = rank[inv]
    fs2 = []
    for f in m.f:
        gg = [int(inv[i]) for i in f]
        gg = [gg[k] for k in range(len(gg)) if gg[k] != gg[k - 1]]
        if len(set(gg)) >= 3:
            fs2.append(gg)
    nv_degraus = int((lab[first] == 0).sum())
    v2 = v2[first]
    n_saia = len(fs)
    base_i = len(V)
    V = np.vstack([V, v2])
    fs += [[base_i + i for i in f] for f in fs2]
    zrel = (v2[:, 2] - v2[:, 2].min()) / max(np.ptp(v2[:, 2]), 1)
    cor2 = COR_ROCHA[None, :] * (0.88 + 0.16 * fbm(v2[:, 0], v2[:, 1] + v2[:, 2], 2.0, 46))[:, None] * (0.9 + 0.1 * zrel)[:, None]
    cor2 *= liquen_escuro(v2[:, 0] + v2[:, 1], v2[:, 2])[:, None]
    # degraus gastos: a mesma rocha, um pouco mais clara onde se pisa
    cor2[:nv_degraus] *= 1.06
    cor = np.vstack([cor, cor2])
    # volta 4 (V10; revisões 2 e 3): por dentro do muro, o chão de rocha e os penedos saíam bege-claros; nas
    # fotosferas sv04 a sv07 são rocha cinzento-acastanhada com líquen, à sombra do muro: mais escuros
    dentro_c = shapely.contains_xy(CAST_POLY.buffer(-1.0), V[:, 0], V[:, 1])
    cor[dentro_c] *= np.array([0.62, 0.62, 0.64])
    me = bpy.data.meshes.new("rochedo_castelejo")
    me.from_pydata(V.tolist(), [], fs)
    me.update()
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(me)
    bm.free()
    liso = np.ones(len(fs), bool)
    # degraus gastos (nota b): tudo liso, como a rocha
    me.polygons.foreach_set("use_smooth", liso)
    ca_ = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca_.data.foreach_set("color", np.hstack([np.clip(cor, 0, 1) ** 2.2, np.ones((len(cor), 1))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca_
    ob = novo_objeto("Rochedos_Castelejo", me, "castelejo", mat="rocha", pai=GRUPOS["Castelejo"])
    uv_mundo(ob, M_ROCHA)
    # faces de lado do rochedo e dos degraus em UV cilíndrica (sem células; costura para norte, contra o pano)
    c_r = lin.mean(0)
    uv_cilindro(ob, 0, base_i, c_r, float(np.mean(np.linalg.norm(lf - c_r, axis=1))), M_ROCHA, (0.0, 1.0))
    c_d = v2[:nv_degraus, :2].mean(0)
    uv_cilindro(ob, base_i, base_i + nv_degraus, c_d, float(np.mean(np.linalg.norm(v2[:nv_degraus, :2] - c_d, axis=1))),
                M_ROCHA, (0.0, 1.0))
    # pegada a tirar ao chão: o anel do pé do rochedo, sem o miolo (o chão de dentro fica), e os degraus
    pe_anel = shapely.Polygon(lf + nr * R[:, -2:-1]).buffer(0)
    pegada = pe_anel.difference(shapely.Polygon(desvio(lin, 0.5, True)).buffer(0)).union(shapely.union_all(degraus))
    zt_lin = topo - alv
    g_lin = np.interp(sl[:-1], ss, g, period=sl[-1])
    MEDIDAS["rochedo_castelejo"] = {"alvenaria_sobre_a_rocha": [round(float(alv.min()), 1), round(float(alv.max()), 1)],
                                    "rocha_topo": [round(float(zt_lin.min()) + ZREF, 1), round(float(zt_lin.max()) + ZREF, 1)],
                                    "rocha_altura": [round(float(np.percentile(H, 10)), 1), round(float(np.percentile(H, 90)), 1)],
                                    "degraus": 7, "degrau_alto": 0.36}
    # o contorno mais saliente da rocha (as massas debruçam-se para fora do pé): é onde os panos acabam
    saliente = shapely.Polygon(lf + nr * R[:, 1:-1].max(axis=1)[:, None]).buffer(0)
    return {"lin": lin, "z_rocha": np.maximum(zt_lin, g_lin), "pegada": pegada, "corpo": pe_anel, "saliente": saliente}


def porta_traicao_geo():
    """Porta da Traição (condição G06; Commons Porta da Traição 03, 04 e 06): torre quadrangular de c. 4 x 4 m com a
    passagem em cotovelo aberta ao nível do caminho: arco quebrado na face de fora (nordeste), câmara abobadada
    e segundo arco na face de dentro (sueste). Até à 0.8 era uma torre maciça com dois vãos pretos em arco pleno
    (e as duas peças do arco ficavam enterradas). Planta: o retângulo mínimo da planta do OSM."""
    b = torres["porta_traicao"]
    q = np.array(shapely.Polygon(b).minimum_rotated_rectangle.exterior.coords)[:4]
    if area(q) < 0:
        q = q[::-1]
    lados = [(q[i], q[(i + 1) % 4]) for i in range(4)]
    nrm = [unit(np.array([(b_ - a)[1], -(b_ - a)[0]])) for a, b_ in lados]
    i_ext = int(np.argmax([n @ unit(np.array([0.7, 0.7])) for n in nrm]))
    i_int = int(np.argmax([n @ unit(np.array([0.7, -0.7])) for n in nrm]))
    sol = {}
    for i in (i_ext, i_int):
        a, b_ = lados[i]
        sol[i] = float(np.median(cota(*np.array([(a + b_) / 2 + nrm[i] * d for d in (0.8, 1.2, 1.6)]).T)))
    zf = min(sol.values())
    cam = desvio(q, 0.85, True)  # câmara (paredes de 0,85 m)
    return {"q": q, "lados": lados, "nrm": nrm, "i_ext": i_ext, "i_int": i_int, "sol": sol, "zf": zf, "camara": cam,
            "vao": 1.35, "arranque": 1.55, "esp": 0.85}


def extrudir(m, P, origem, t, n_in, esp, mat=0, mat_lado=None, mat_dentro=None):
    """Prisma de contorno P (pontos (s, z)) no plano da face (origem + t·s, z), com espessura esp para n_in.
    mat_lado: material das faces de lado (o intradorso de um arco), se for outro, ou {índice da aresta: material}
    para só algumas; mat_dentro: o da face de trás."""
    A = [(*(origem + t * s_), z) for s_, z in P]
    B = [(*(origem + t * s_ + n_in * esp), z) for s_, z in P]
    m.face(A, mat)
    m.face(B[::-1], mat if mat_dentro is None else mat_dentro)
    for i in range(len(P)):
        j = (i + 1) % len(P)
        ml_ = mat_lado.get(i, mat) if isinstance(mat_lado, dict) else mat_lado
        m.face([A[i], A[j], B[j], B[i]], mat if ml_ is None else ml_)


def torre_porta_traicao(m, pe, topo):
    g = PT
    q, esp, hv = g["q"], g["esp"], g["vao"] / 2
    zf = g["zf"]
    terraco = topo - PARAPEITO - MERLAO["altura"]
    za_max = max(g["sol"].values())
    zv = za_max + g["arranque"] + g["vao"] + 0.6  # tecto da câmara, acima do fecho mais alto
    zb = pe - 1.5
    m.prisma(q, zv, terraco, 0, topo=True, fundo=True)  # corpo maciço por cima da câmara
    m.prisma(g["camara"], zf - 0.4, zf, 1)  # chão da câmara, escuro (volta 2, G06: abertura escura e funda)
    m.prisma(desvio(g["camara"], 0.01, True), zv - 0.03, zv - 0.01, 1)  # tecto escuro da câmara
    for i, (a, b_) in enumerate(g["lados"]):
        L = float(np.linalg.norm(b_ - a))
        t = unit(b_ - a)
        n_in = -g["nrm"][i]
        if i not in g["sol"]:
            extrudir(m, [(0, zb), (L, zb), (L, zv), (0, zv)], a, t, n_in, esp, mat_dentro=1)
            continue
        sc, zs = L / 2, g["sol"][i]
        # volta 2 (revisão 1, item 4): arco quebrado de terço (raio = vão), alto (fecho a 2,7 m da soleira)
        arco_ = ogiva(sc, g["vao"], zs, g["arranque"], k=6, raio=1.0)
        extrudir(m, [(0, zb), (sc - hv, zb), (sc - hv, zv), (0, zv)], a, t, n_in, esp, mat_dentro=1)
        extrudir(m, [(sc + hv, zb), (L, zb), (L, zv), (sc + hv, zv)], a, t, n_in, esp, mat_dentro=1)
        extrudir(m, [(sc - hv, zb), (sc + hv, zb), (sc + hv, zs), (sc - hv, zs)], a, t, n_in, esp, mat_dentro=1)  # soleira
        # pano por cima do vão, com o intradorso em arco quebrado (em sombra, material 1)
        # (em colunas convexas: o polígono côncavo de uma peça era triangulado por cima do vão e tapava o arco)
        ac_ = list(arco_[2:])
        for k_ in range(len(ac_) - 1):
            (s0_, z0_), (s1_, z1_) = ac_[k_], ac_[k_ + 1]
            if abs(s1_ - s0_) < 1e-4:
                continue
            # só a aresta de baixo (intradorso) em sombra; as juntas entre colunas em pedra (riscas escuras na face)
            extrudir(m, [(s0_, z0_), (s0_, zv), (s1_, zv), (s1_, z1_)], a, t, n_in, esp, 0, {3: 1}, mat_dentro=1)
        # aduelas de cantaria clara (silharia, material 4) à volta do arco, salientes 6 cm na face
        fol = 0.32
        ar_out = ogiva(sc, g["vao"] + 2 * fol, zs, g["arranque"], k=6, raio=(g["vao"] + fol) / (g["vao"] + 2 * fol))
        ai, ae = list(arco_[2:]), list(ar_out[2:])
        ai = [ai[0]] + [p_ for k_, p_ in enumerate(ai[1:], 1) if np.hypot(p_[0] - ai[k_ - 1][0], p_[1] - ai[k_ - 1][1]) > 1e-4]
        ae = [ae[0]] + [p_ for k_, p_ in enumerate(ae[1:], 1) if np.hypot(p_[0] - ae[k_ - 1][0], p_[1] - ae[k_ - 1][1]) > 1e-4]
        nrm_out = -n_in
        for k_ in range(min(len(ai), len(ae)) - 1):
            quad = np.array([ai[k_], ai[k_ + 1], ae[k_ + 1], ae[k_]])
            cq_ = quad.mean(0)
            quad = cq_ + (quad - cq_) * np.array([0.94, 0.97])
            extrudir(m, [tuple(p_) for p_ in quad], a + nrm_out * 0.06, t, n_in, 0.07, 4)
        for lado in (-1, 1):  # ombreiras em três pedras
            for k_ in range(3):
                za_ = zs + g["arranque"] * k_ / 3
                zb2 = zs + g["arranque"] * (k_ + 1) / 3 - 0.02
                x0_, x1_ = sorted((sc + lado * hv, sc + lado * (hv + (fol if k_ != 1 else 0.22))))
                extrudir(m, [(x0_, za_), (x1_, za_), (x1_, zb2), (x0_, zb2)], a + nrm_out * 0.06, t, n_in, 0.07, 4)
        if zs > zf + 0.15:  # degrau para o chão da câmara
            c_ = a + t * sc + n_in * (esp + 0.35)
            m.caixa(c_, t, g["vao"], 0.7, zf - 0.2, zs - 0.18 if zs - zf > 0.4 else zs, 0)
        g.setdefault("portas", []).append((a + t * sc, -n_in, zs))
        if i == g["i_ext"]:  # passadiço de tábuas até à porta de fora (Commons Porta da Traição 06)
            pc, out = a + t * sc, -n_in
            for k_ in range(10):
                q_ = pc + out * (0.2 + 0.3 * k_ + 0.15)
                zk = max(zs - 0.05, float(cota(*q_)) + 0.08)
                m.caixa(q_, t, 1.5, 0.28, zk - 0.3, zk, 2)
    # parapeito e 5 merlões por face (Commons Porta da Traição 06), os dos cantos partilhados
    interior = desvio(q, 0.6, True)
    for i in range(4):
        j = (i + 1) % 4
        m.prisma([q[i], q[j], interior[j], interior[i]], terraco, terraco + PARAPEITO, 0)
    linha = desvio(q, 0.3, True)
    for i in range(4):
        a, b_ = linha[i], linha[(i + 1) % 4]
        t = unit(b_ - a)
        L = float(np.linalg.norm(b_ - a))
        for k in range(4):
            c_ = a + t * (0.05 + (L - 0.1) * k / 4)
            # remate em bico (L09; Porta da Traição 06)
            merlao_bico(m, c_, t, 0.55, 0.6, terraco + PARAPEITO, terraco + PARAPEITO + MERLAO["altura"], 0)


assentar_na_rocha()


def sem_picos_castelejo():
    """Volta 2 (revisão 1, item 1, Y17): à volta do rochedo, por fora da cerca, o MDT tinha picos de 2 a 4 m (as células
    do LiDAR que tocam o castelejo, que ele dá como edifício). Uma abertura morfológica de 5 m tira os picos estreitos
    (só desce, nunca sobe), até 10 m do castelejo e longe dos panos (3 m), antes de se fazer o rochedo."""
    zona_ = CAST_POLY.buffer(10.0).difference(PERIM_POLY).difference(shapely.LineString(perimetro).buffer(3.0))
    x0, y0, x1, y1 = zona_.bounds
    c0, c1 = np.searchsorted(LXS, [x0 - 3, x1 + 3])
    r0, r1 = np.searchsorted(LXS, [y0 - 3, y1 + 3])
    sx, sy = _LX[r0:r1 + 1, c0:c1 + 1], _LY[r0:r1 + 1, c0:c1 + 1]
    global MDT_ARV
    MDT_ARV = MDT.copy()  # as árvores escolhem-se com o MDT de antes (mesmas árvores e mesma sequência do rng)
    blk = MDT[r0:r1 + 1, c0:c1 + 1]
    k = shapely.contains_xy(zona_, sx, sy)
    n_pix = int(round(5.0 / LPASSO))
    aberto = ndi.grey_opening(blk, size=(n_pix, n_pix))
    n = int((k & (aberto < blk - 0.3)).sum())
    blk[k] = np.minimum(blk[k], aberto[k])
    MEDIDAS["picos_castelejo_tirados"] = n


sem_picos_castelejo()


def preparar_rocha_poente():
    """Volta 2 (revisão 1, item 3; G05, foto V03): por baixo do pano poente, depois das duas torres da Porta da Vila,
    e no começo do pano sul, a muralha assenta num penedo estratificado de 5 a 8 m a prumo, com a Rua do Castelo ao
    pé. O MDT (interpolado debaixo da muralha) dava uma rampa lisa de 10 m. Aqui marca-se esse troço: a linha da face
    de fora do pano (a mesma do perfil), a cota do pé da alvenaria (fora) e a da rua (percentil 30 do MDT de 2,5 a
    7 m da face). O terreno baixa até à rua nessa faixa (construir_terreno) e a rocha é uma malha à parte."""
    partes = []
    # arranjo da revisão 2 (G05): a escarpa começa logo a sul do 2.º torreão (antes só a sul do 3.º, e o MDT em
    # rampa entre os dois ficava como picos e uma cunha ocre encostada ao 3.º)
    y_t2 = float(np.min(torres["torreao_poente_2"][:, 1]))
    for nome, filtro in (("pano_poente", lambda p_: p_[:, 1] < y_t2 - 0.3), ("pano_sul", None)):
        lin_, topo_, fora_, _ = perfil(SECTORES[nome], MUR["espessura"])
        ext_ = desvio(lin_, -MUR["espessura"] / 2)
        sl_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ext_, axis=0), axis=1))])
        ss_ = np.arange(0, sl_[-1], 0.4)
        e2 = np.stack([np.interp(ss_, sl_, ext_[:, 0]), np.interp(ss_, sl_, ext_[:, 1])], 1)
        f2 = np.interp(ss_, sl_, fora_)
        k_ = filtro(e2) if filtro is not None else ss_ < 12.0
        partes.append((e2[k_], f2[k_]))
    # um só troço (sem frincha na esquina sudoeste): o pano poente acaba onde começa o sul
    e2 = np.vstack([p_[0] for p_ in partes])
    f2 = np.concatenate([p_[1] for p_ in partes])
    keep = np.concatenate([[True], np.linalg.norm(np.diff(e2, axis=0), axis=1) > 0.05])
    e2, f2 = e2[keep], f2[keep]
    # a escarpa contorna o 3.º torreão (foto V03: a torre assenta na mesma rocha); a linha passa a ser o contorno de
    # fora do pano mais a torre, e o topo da rocha ao pé da torre é o pé dela (o mesmo da construção das torres)
    t3 = torres["torreao_poente_3"]
    t3 = t3 if area(t3) > 0 else t3[::-1]
    pe_t3 = float(np.min(cota(*densificar(desvio(t3, -1.0, True), 1.0, True).T)))
    faixa = shapely.Polygon(np.vstack([e2, desvio(e2, MUR["espessura"])[::-1]])).buffer(0)
    P3 = shapely.geometry.polygon.orient(shapely.union_all([faixa, shapely.Polygon(t3).buffer(0)]), 1)
    if P3.geom_type != "Polygon":
        P3 = shapely.geometry.polygon.orient(max(P3.geoms, key=lambda g_: g_.area), 1)
    anel = shapely.LineString(P3.exterior.coords)
    s0_, s1_ = anel.project(shapely.Point(e2[0])), anel.project(shapely.Point(e2[-1]))
    if s1_ > s0_:
        arco_ = shapely.ops.substring(anel, s0_, s1_)
        cc = np.array(arco_.coords)
    else:
        cc = np.vstack([np.array(shapely.ops.substring(anel, s0_, anel.length).coords),
                        np.array(shapely.ops.substring(anel, 0, s1_).coords)[1:]])
    arco_ = shapely.LineString(cc)
    ss3 = np.arange(0, arco_.length, 0.4)
    e3 = np.array([arco_.interpolate(t_).coords[0] for t_ in ss3])
    # topo: o pé do pano no ponto da linha antiga mais perto; junto à torre, o pé dela
    j_ = np.argmin(np.linalg.norm(e3[:, None, :] - e2[None, :, :], axis=2), axis=1)
    f3 = f2[j_]
    na_t3 = shapely.distance(shapely.Polygon(t3), shapely.points(e3)) < 0.3
    f3 = np.where(na_t3, pe_t3, f3)
    e2, f2 = e3, mediana_movel(f3, 3)
    MEDIDAS["rocha_pano_poente"] = {"comprimento_m": round(float(arco_.length), 1), "pe_torreao_3": round(pe_t3 + ZREF, 2)}
    n2 = e2 - desvio(e2, 1.0)  # para fora (a direita da linha é o exterior)
    n2 = n2 / np.linalg.norm(n2, axis=1)[:, None]
    ker = np.ones(5) / 5
    n2 = np.stack([np.convolve(np.pad(n2[:, k], 2, mode="edge"), ker, mode="valid") for k in range(2)], 1)
    n2 = n2 / np.linalg.norm(n2, axis=1)[:, None]
    zr = np.percentile([cota(*(e2 + n2 * d_).T) for d_ in np.arange(2.5, 9.01, 0.5)], 15, axis=0)
    zr = mediana_movel(zr, 9)
    trocos = [{"e": e2, "n": n2, "ztop": f2, "zrua": np.minimum(zr, f2 - 0.5), "nome": "pano_poente_e_sul"}]
    return trocos


ROCHA_POENTE = preparar_rocha_poente()
ROCHEDO = rochedo_castelejo()
# cisterna escavada na rocha do castelejo (L07): o chão por classes leva um buraco de 1,94 m onde ela fica
CEN_CISTERNA = ROCHEDO["lin"].mean(0) + np.array([0.5, -0.2])
CISTERNA = shapely.box(*(CEN_CISTERNA - 0.97), *(CEN_CISTERNA + 0.97))
PT = porta_traicao_geo()
print("terreno…")
Z_TER = construir_terreno()
_XS_TER = np.linspace(-RAIO, RAIO, Z_TER.shape[1])


def cota_final(x, y):
    """Cota do chão tal como ficou na malha (depois de baixar ruas, alisar calçadas e subir a rocha), bilinear na
    grelha de 1 m do construir_terreno; as árvores assentam nela (tecnico.py da volta 3: 27 árvores a flutuar onde o
    chão desceu abaixo do MDT)."""
    c = np.clip(np.interp(x, _XS_TER, np.arange(len(_XS_TER))), 0, len(_XS_TER) - 1.001)
    r = np.clip(np.interp(y, _XS_TER, np.arange(len(_XS_TER))), 0, len(_XS_TER) - 1.001)
    c0, r0 = int(c), int(r)
    fc, fr = c - c0, r - r0
    return float(Z_TER[r0, c0] * (1 - fc) * (1 - fr) + Z_TER[r0, c0 + 1] * fc * (1 - fr)
                 + Z_TER[r0 + 1, c0] * (1 - fc) * fr + Z_TER[r0 + 1, c0 + 1] * fc * fr)


for ob in bpy.data.objects:
    if ob.name in ("Terreno", "Base") or ob.name.startswith("Chao_"):
        ob.parent = GRUPOS["Terreno"]

def cortar_na_porta(lin, *vals, folga=0.6):
    """Troços da linha (e dos valores por vértice) fora da planta da torre-porta reduzida de `folga`; cada troço
    acaba no contorno dessa planta, com os valores interpolados."""
    def dentro_torre(p):
        s, d = pv_sd(*p)
        return PV["s0"] + folga < s < PV["s1"] - folga and PV["d0"] + folga < d < PV["d1"] - folga

    def corte(i, j):  # ponto entre o vértice i (fora) e o j (dentro), por bissecção
        a, b = 0.0, 1.0
        for _ in range(30):
            t = (a + b) / 2
            a, b = (t, b) if not dentro_torre(lin[i] + (lin[j] - lin[i]) * t) else (a, t)
        t = (a + b) / 2
        return [lin[i] + (lin[j] - lin[i]) * t] + [v[i] + (v[j] - v[i]) * t for v in vals]

    den = [dentro_torre(p) for p in lin]
    trocos, cur = [], []
    for i, k in enumerate(den):
        if not k:
            if not cur and i > 0 and den[i - 1]:
                cur.append(corte(i, i - 1))
            cur.append([lin[i]] + [v[i] for v in vals])
        elif cur:
            cur.append(corte(i - 1, i))
            trocos.append(cur)
            cur = []
    if cur:
        trocos.append(cur)
    return [[np.array([c[k] for c in tr]) for k in range(len(vals) + 1)] for tr in trocos if len(tr) >= 2]


print("muralhas…")
def aparar_no_rochedo(lin, topo, fora, dentro_, baixar=False):
    """Os panos que chegam ao castelejo acabam na face do rochedo (ponto de controlo da volta 1, V05/V11): a linha do
    OSM seguia até ao muro do castelejo e o pano, com o topo medido no MDS do castelejo, subia por cima da rocha nova
    e lia-se como uma cúpula de blocos. O pano acaba 0,2 m antes do contorno mais saliente da rocha (por baixo da
    rocha debruçada o parapeito ficava enterrado).
    Com baixar (pano nascente, foto H15: chega baixo à rocha, com a escada ao lado), o topo até 6 m da rocha não
    passa o do pano de 6 a 14 m dela (+0,5 m), porque o MDS ali é o do rochedo."""
    lim = ROCHEDO["saliente"].buffer(0.2)  # o pé da rocha fica a 7 % do contorno mais saliente: sem frincha
    dentro_r = shapely.contains_xy(lim, lin[:, 0], lin[:, 1])
    if dentro_r.any() and not dentro_r.all():
        if dentro_r[-1]:
            k = int(np.argmax(dentro_r))  # primeiro vértice dentro; o pano acaba entre k-1 e k
            a_, b_, sel = k - 1, k, slice(0, k)
        else:
            k = len(lin) - 1 - int(np.argmax(dentro_r[::-1]))  # último vértice dentro
            a_, b_, sel = k + 1, k, slice(k + 1, None)
        t0, t1 = 0.0, 1.0  # bissecção: o ponto do segmento (fora -> dentro) que cai no contorno
        for _ in range(20):
            tm = (t0 + t1) / 2
            q_ = lin[a_] + (lin[b_] - lin[a_]) * tm
            t0, t1 = (t0, tm) if lim.contains(shapely.Point(q_)) else (tm, t1)
        ponta = [lin[a_] + (lin[b_] - lin[a_]) * t0]
        vals = [np.array([v[a_] + (v[b_] - v[a_]) * t0]) for v in (topo, fora, dentro_)]
        if dentro_r[-1]:
            lin = np.vstack([lin[sel], ponta])
            topo, fora, dentro_ = [np.concatenate([v[sel], w]) for v, w in zip((topo, fora, dentro_), vals)]
        else:
            lin = np.vstack([ponta, lin[sel]])
            topo, fora, dentro_ = [np.concatenate([w, v[sel]]) for v, w in zip((topo, fora, dentro_), vals)]
    topo = topo.copy()
    if baixar:
        dist = shapely.distance(ROCHEDO["corpo"], shapely.points(lin))
        ref = topo[(dist > 6) & (dist < 14)]
        if len(ref):
            perto = dist < 6
            topo[perto] = np.minimum(topo[perto], float(np.median(ref)) + 0.5)
    return lin, topo, fora, dentro_


for s_, linha in SECTORES.items():
    m = Malha()
    lin, topo, fora, dentro_ = aparar_no_rochedo(*perfil(linha, MUR["espessura"]), baixar=s_ == "pano_nascente")
    if s_ == "pano_poente":
        # o pano interrompe-se dentro da torre-porta (as pontas ficam 0,6 m para dentro das faces da torre)
        for troco in cortar_na_porta(lin, topo, fora, dentro_):
            muralha(m, *troco[:1], MUR["espessura"], *troco[1:], mat_capa=2)
    else:
        # pano norte: aparado no rochedo do lado do castelejo, que a volta 2 estreitou (G01), o pano cresce para lá e o
        # ritmo centrado mudava os merlões todos; preso à Porta da Traição com a margem da volta 1 (0,76 m, medida no
        # GLB aprovado: os merlões ficam onde estavam e os novos só na ponta nova)
        muralha(m, lin, MUR["espessura"], topo, fora, dentro_, mat_capa=2,
                margem_fim=0.76 if s_ == "pano_norte" else None)
    PERFIS[s_] = np.stack([lin[:, 0], lin[:, 1], topo, fora, dentro_], 1)
    m.objeto(s_, s_, ["pedra", "sombra", "capa"], GRUPOS["Muralhas"])
    alt = topo - fora
    MEDIDAS[s_] = {"topo": [float(topo.min() + ZREF), float(topo.max() + ZREF)],
                   "altura_exterior": [float(np.percentile(alt, 10)), float(np.percentile(alt, 90))],
                   "acima_do_chao_interior": [float(np.percentile(topo - dentro_, 10)), float(np.percentile(topo - dentro_, 90))]}

# penedo estratificado por baixo do pano poente e do começo do pano sul (volta 2, G05; foto V03): do pé da
# alvenaria até à rua, quase a prumo, em bancadas de 0,4 a 1 m que se debruçam umas sobre as outras
m_rp = Malha()
cor_rp = []
for tr in ROCHA_POENTE:
    e2, n2, zt, zb_ = tr["e"], tr["n"], tr["ztop"], tr["zrua"]
    n_ = len(e2)
    s2 = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(e2, axis=0), axis=1))])
    Kp = 32
    tq = np.linspace(0, 1, Kp)
    Zq = zt[:, None] - tq[None, :] * (zt - zb_)[:, None]
    S2 = s2[:, None] + 0 * tq
    fase = Zq / 0.7 + 0.4 * fbm(S2, Zq * 0.3, 5.0, 61)
    dente = (fase - np.floor(fase)) ** 1.6
    Rq = 0.05 + 0.45 * tq[None, :] ** 1.3 + 0.28 * dente * (fbm(S2, Zq, 3.0, 62) > 0.25) + 0.05 * fbm(S2, Zq, 1.0, 63)
    Rq[:, 0] = -0.25  # metida na alvenaria
    Rq = np.hstack([Rq, Rq[:, -1:] + 0.3])
    Zq = np.hstack([Zq, zb_[:, None] - 0.8])
    Kt_ = Rq.shape[1]
    Vq = np.concatenate([e2[:, None, :] + n2[:, None, :] * Rq[..., None], Zq[..., None]], 2)
    for i in range(n_ - 1):
        for k in range(Kt_ - 1):
            m_rp.face([Vq[i, k], Vq[i, k + 1], Vq[i + 1, k + 1], Vq[i + 1, k]], 0)
    # pontas fechadas contra o chão
    for i in (0, n_ - 1):
        m_rp.face([Vq[i, k] for k in range(Kt_)] + [(*e2[i], zb_[i] - 0.8)], 0)
    MEDIDAS.setdefault("rocha_poente", {})[tr["nome"]] = {"altura": [round(float(np.percentile(zt - zb_, 10)), 1),
                                                                   round(float(np.percentile(zt - zb_, 90)), 1)],
                                                         "comprimento": round(float(s2[-1]), 1)}
if m_rp.f:
    ob_rp = m_rp.objeto("Rocha_Pano_Poente", "pano_poente", ["rocha"], GRUPOS["Muralhas"], uv=M_ROCHA, liso=True)
    me_ = ob_rp.data
    co_ = np.array([v.co[:] for v in me_.vertices])
    estr = 0.86 + 0.10 * np.sin(2 * math.pi * co_[:, 2] / 0.7 + 2.0 * fbm(co_[:, 0], co_[:, 1], 6.0, 64)) \
        + 0.08 * fbm(co_[:, 0] + co_[:, 2], co_[:, 1], 2.0, 65)
    cr_ = np.array([0.98, 0.88, 0.76])[None, :] * estr[:, None]
    ca2 = me_.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca2.data.foreach_set("color", np.hstack([np.clip(cr_, 0, 1) ** 2.2, np.ones((len(cr_), 1))]).astype(np.float32).ravel())
    me_.color_attributes.active_color = ca2

print("castelejo…")
m = Malha()
lin, topo, fora, dentro_ = perfil(castelejo, 1.8, fechada=True)
# a alvenaria por fora acaba na rocha (rochedo_castelejo): só a coroa é muro
fora = ROCHEDO["z_rocha"]
adarve_c = muralha(m, lin, 1.8, topo, fora, dentro_, fechada=True, mat_capa=2, desenhar_ameias=False)


def merloes_castelejo(m, lin, z, mat=0, mat_capa=2):
    """Merlões do castelejo contados nas fotos (volta 4, L01 e L02; investigacao-volta4.md): face sul (as duas faces
    do bico sul, H15 e Vistas 01) 8 merlões com os dois cantos; face poente (do canto sudoeste ao noroeste, CT01, H21
    e Castelejo_002) 16; merlões de 0,7 m com capa plana clara. As faces norte e nascente não têm foto de fora que
    dê para contar: ficam no ritmo das de dentro (sv05), 0,7 m de merlão e 0,45 m de vão. Os cantos são os vértices da
    planta simplificada a 1 m mais perto de (28,7; 14,3) [noroeste], (28,2; −0,5) [sudoeste] e (36,5; −8,7) [sudeste]."""
    larg = 0.7
    linha = desvio(lin, -1.8 / 2 + 0.3, True)
    pts = np.vstack([linha, linha[:1]])
    zs = np.append(z, z[:1])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    acum = np.concatenate([[0], np.cumsum(seg)])
    L = acum[-1]
    ln = shapely.LineString(pts)
    simp = np.array(shapely.Polygon(lin).simplify(1.0).exterior.coords)[:-1]
    s_c = {}
    for nome, alvo in (("NO", (28.7, 14.3)), ("SO", (28.2, -0.5)), ("SE", (36.5, -8.7))):
        v = simp[int(np.argmin(np.hypot(*(simp - np.array(alvo)).T)))]
        s_c[nome] = float(ln.line_locate_point(shapely.Point(v)))

    def arco(a, b):  # comprimento de a até b no sentido da linha (anti-horário)
        return (b - a) % L

    centros = []
    for a, b, k in (("NO", "SO", 16), ("SO", "SE", 8)):
        sa, comp = s_c[a] + larg / 2 - 0.3, arco(s_c[a], s_c[b]) - larg + 0.6
        centros += [sa + comp * i / (k - 1) for i in range(k - 1)]  # o último é o primeiro do grupo seguinte
    sa, comp = s_c["SE"] + larg / 2 - 0.3, arco(s_c["SE"], s_c["NO"]) - larg + 0.6
    k = max(2, round(comp / (larg + 0.45)) + 1)
    centros += [sa + comp * i / (k - 1) for i in range(k - 1)]
    for s_ in centros:
        s_ %= L
        j = int(np.clip(np.searchsorted(acum, s_) - 1, 0, len(seg) - 1))
        t = (s_ - acum[j]) / max(seg[j], 1e-9)
        c = pts[j] + (pts[j + 1] - pts[j]) * t
        zc = zs[j] + (zs[j + 1] - zs[j]) * t
        u = unit(pts[j + 1] - pts[j])
        m.caixa(c, u, larg, 0.6, zc, zc + MERLAO["altura"], mat)
        m.caixa(c, u, larg + 0.06, 0.66, zc + MERLAO["altura"], zc + MERLAO["altura"] + 0.05, mat_capa)
    return len(centros)


MEDIDAS["castelejo_merloes"] = merloes_castelejo(m, lin, adarve_c + PARAPEITO)


def seteiras_castelejo(m, lin, fora, dentro_):
    """Seteiras e troneiras do castelejo (volta 4, L09; investigacao-volta4.md). Por dentro, câmaras abobadadas de
    c. 1,3 × 1,7 m com soleira (CT24 a CT26, cp(69), cp(75), sv04, sv06, sv07), cada uma com uma seteira em fenda
    (0,1 × 0,5 m) por cima de uma troneira redonda (ø 0,3 m), 0,45 m abaixo. Por fora, as aberturas que se veem:
    uma na face sul (H15), duas na face poente (CT01) e o par no pé do bloco alto, junto ao canto sudoeste (H21, CT01,
    Castelejo_002). Cada abertura de fora é a de uma câmara de dentro (quatro câmaras, como nas fotos)."""
    pts = np.vstack([lin, lin[:1]])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    acum = np.concatenate([[0], np.cumsum(seg)])
    L = acum[-1]
    ln = shapely.LineString(pts)
    simp = np.array(shapely.Polygon(lin).simplify(1.0).exterior.coords)[:-1]
    s_c = {}
    for nome, alvo in (("NO", (28.7, 14.3)), ("SO", (28.2, -0.5)), ("SE", (36.5, -8.7))):
        v = simp[int(np.argmin(np.hypot(*(simp - np.array(alvo)).T)))]
        s_c[nome] = float(ln.line_locate_point(shapely.Point(v)))
    poente = (s_c["SO"] - s_c["NO"]) % L
    sul = (s_c["SE"] - s_c["SO"]) % L
    posicoes = [s_c["NO"] + poente / 3, s_c["NO"] + 2 * poente / 3, s_c["SO"] - 1.6, s_c["SO"] + sul / 2]
    fo = np.append(fora, fora[:1]) if np.ndim(fora) else np.full(len(pts), fora)
    de = np.append(dentro_, dentro_[:1])
    circ = [(0.15 * math.cos(2 * math.pi * k / 12), 0.15 * math.sin(2 * math.pi * k / 12)) for k in range(12)]
    n_ = 0
    for s_ in posicoes:
        s_ %= L
        j = int(np.clip(np.searchsorted(acum, s_) - 1, 0, len(seg) - 1))
        t = (s_ - acum[j]) / max(seg[j], 1e-9)
        c = pts[j] + (pts[j + 1] - pts[j]) * t
        u = unit(pts[j + 1] - pts[j])
        fora_n = np.array([u[1], -u[0]])  # o exterior fica à direita da linha
        z_f = fo[j] + (fo[j + 1] - fo[j]) * t
        z_d = de[j] + (de[j + 1] - de[j]) * t
        zc = max(z_d, z_f + 0.2)  # soleira da câmara; a troneira nunca fica dentro da rocha de fora
        # câmara abobadada na face de dentro: aro de pedra e fundo em sombra
        vao_fundo(m, c - fora_n * 0.9, u, -fora_n, contorno_arco(1.3, zc, 1.05), 0.35, 1, 0, aro=0.25)
        # por fora: seteira em fenda e troneira redonda por baixo
        vao_fundo(m, c + fora_n * 0.9, u, fora_n, contorno_ret(0.1, zc + 0.95, zc + 1.45), 0.15, 1, 0, aro=0.06)
        vao_fundo(m, c + fora_n * 0.9, u, fora_n, [(x_, zc + 0.5 + z_) for x_, z_ in circ], 0.15, 1, 0, aro=0.06)
        n_ += 1
    return n_


MEDIDAS["castelejo_seteiras"] = seteiras_castelejo(m, lin, fora, dentro_)
PERFIS["castelejo"] = np.stack([lin[:, 0], lin[:, 1], topo, fora, dentro_], 1)
m.objeto("Castelejo", "castelejo", ["pedra", "sombra", "capa"], GRUPOS["Castelejo"])
MEDIDAS["castelejo"] = {"topo": [float(topo.min() + ZREF), float(topo.max() + ZREF)],
                        "chao_interior": float(np.median(cota(*densificar(desvio(castelejo, 3.0, True), 2, True).T)) + ZREF),
                        "altura_exterior": [float(np.percentile(topo - fora, 10)), float(np.percentile(topo - fora, 90))],
                        "acima_do_chao_interior": [float(np.percentile(topo - dentro_, 10)), float(np.percentile(topo - dentro_, 90))]}

# Interior do castelejo (G03, L07; fotosferas sv04 a sv07, acabamento da volta 1): escada de pedra encostada à face
# de dentro do muro poente até ao adarve, portal de arco quebrado no muro poente (onde chega o carreiro), porta
# estreita de volta inteira no muro nascente, guardas de tubo e cabo de aço na borda de dentro do adarve, cisterna
# quadrada escavada na rocha e a bandeira no canto nordeste. O chão de rocha nua e os penedos são o rochedo.
m = Malha()
fl_c = np.vstack([lin, lin[:1]])
sl_c = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(fl_c, axis=0), axis=1))])
L_c = sl_c[-1]
inn_c = desvio(lin, 0.9, True)
ad_c = np.append(adarve_c, adarve_c[:1])


def em_s(arr, s_):
    """Ponto (ou valor) ao longo da linha do castelejo, à distância s_ (com volta)."""
    s_ = s_ % L_c
    a2 = np.vstack([arr, arr[:1]]) if np.ndim(arr) == 2 else np.append(arr, arr[:1])
    if np.ndim(a2) == 1:
        return float(np.interp(s_, sl_c, a2))
    return np.array([np.interp(s_, sl_c, a2[:, 0]), np.interp(s_, sl_c, a2[:, 1])])


def tang_s(s_):
    return unit(em_s(lin, s_ + 0.3) - em_s(lin, s_ - 0.3))


def s_mais_perto(p_):
    d_ = np.linalg.norm(lin - np.asarray(p_), axis=1)
    return float(sl_c[int(np.argmin(d_))])


# portal quebrado no muro poente, em frente ao fim do carreiro (sv06: vão c. 1,3 m, aduelas de cantaria)
s_portal = s_mais_perto((27.9, 2.6))
# porta estreita de volta inteira (c. 1 m) no muro nascente, à esquerda de quem olha para sul (sv04)
s_porta = s_mais_perto((36.9, 0.5))


def vao_dentro(s_, larg, alt_arr, quebrado, prof=0.06):
    """Vão na face de dentro do muro: fundo escuro (sombra) e aduelas de cantaria salientes à volta."""
    u_ = tang_s(s_)
    n_ = np.array([-u_[1], u_[0]])  # para dentro do castelejo
    c_ = em_s(inn_c, s_)
    zs = float(cota(*(c_ + n_ * 0.8))) - 0.05
    if quebrado:
        ci = ogiva(0.0, larg, zs, alt_arr, k=6)
        ce = ogiva(0.0, larg + 0.56, zs, alt_arr, k=6)
    else:
        r_i, r_e = larg / 2, larg / 2 + 0.28
        ci = [(-r_i, zs), (r_i, zs)] + [(r_i * math.cos(a), zs + alt_arr + r_i * math.sin(a)) for a in np.linspace(0, math.pi, 9)]
        ce = [(-r_e, zs), (r_e, zs)] + [(r_e * math.cos(a), zs + alt_arr + r_e * math.sin(a)) for a in np.linspace(0, math.pi, 9)]
    def P3(sz, d):
        return (*(c_ + u_ * sz[0] + n_ * d), sz[1])
    # fundo escuro: placa de 4 cm metida no muro
    m.face([P3(q, 0.02) for q in ci], 1)
    m.face([P3(q, -0.02) for q in ci][::-1], 1)
    # aduelas e ombreiras: anel entre os dois contornos (sem a soleira), saliente prof
    for a_ in range(1, len(ci)):
        b_ = (a_ + 1) % len(ci)
        qi0, qi1, qe0, qe1 = ci[a_], ci[b_], ce[a_], ce[b_]
        m.face([P3(qi0, prof), P3(qe0, prof), P3(qe1, prof), P3(qi1, prof)], 2)
        m.face([P3(qi0, -0.02), P3(qi0, prof), P3(qi1, prof), P3(qi1, -0.02)], 2)
        m.face([P3(qe1, -0.02), P3(qe1, prof), P3(qe0, prof), P3(qe0, -0.02)], 2)
    return zs


z_portal = vao_dentro(s_portal, 1.3, 1.45, True)
vao_dentro(s_porta, 1.0, 1.55, False)

# escada de pedra encostada ao muro poente (sv05: degraus de c. 0,3 m de piso e 0,2 m de espelho, 0,9 m de largo,
# sobem para norte a partir do portal até ao adarve)
s_a = s_portal - 1.0
n_esc = 0
z_ch = float(cota(*em_s(desvio(lin, 1.35, True), s_a)))
for _ in range(3):
    alvo = em_s(adarve_c, s_a - 0.31 * max(n_esc, 8))
    n_esc = int(np.clip(round((alvo - z_ch) / 0.21), 4, 16))
esp_c = (em_s(adarve_c, s_a - 0.31 * n_esc) - z_ch) / n_esc
lin_esc = desvio(lin, 0.9 + 0.45, True)
for k in range(n_esc):
    sk = s_a - 0.31 * (k + 0.5)
    c_ = em_s(lin_esc, sk)
    u_ = tang_s(sk)
    zt = z_ch + esp_c * (k + 1)
    m.caixa(c_, u_, 0.33, 0.92, float(cota(*c_)) - 0.3, zt, 0)
# guarda da escada, do lado de fora (tubo e cabo, como no adarve)
ks_g = sorted(set(list(range(0, n_esc + 1, 2)) + [n_esc]))  # prumo a cada 2 degraus
gq = [em_s(desvio(lin, 0.9 + 0.95, True), s_a - 0.31 * k) for k in ks_g]
gz = [z_ch + esp_c * k for k in ks_g]
for q_, z_ in zip(gq, gz):
    # pé fundo (o chão do castelejo fica abaixo do MDT) e topo 4 cm acima do eixo do tubo, que assim entra no prumo
    m.caixa(q_, tang_s(s_a), 0.06, 0.06, min(z_, float(cota(*q_))) - 0.9, z_ + 1.04, 3)
    m.caixa(q_, tang_s(s_a), 0.09, 0.09, z_ + 0.44, z_ + 0.475, 3)  # abraçadeira do cabo
for (q0, z0_), (q1, z1_) in zip(zip(gq, gz), list(zip(gq, gz))[1:]):
    barra(m, np.array([*q0, z0_ + 1.0]), np.array([*q1, z1_ + 1.0]), 0.025, 3)
    # (na escada só o tubo: o cabo baixo, colinear, saía como peça solta no técnico)

# guardas na borda de dentro do adarve: prumos a cada 2 m, tubo a 1,0 m e cabo a 0,5 m (sv04 a sv07)
borda = desvio(lin, 0.9 - 0.07, True)
ns_g = max(8, int(L_c / 2.0))
pg = [(em_s(borda, L_c * k / ns_g), em_s(adarve_c, L_c * k / ns_g)) for k in range(ns_g)]
for q_, z_ in pg:
    m.caixa(q_, np.array([1.0, 0.0]), 0.05, 0.05, z_ - 0.05, z_ + 1.0, 3)
    m.caixa(q_, np.array([1.0, 0.0]), 0.09, 0.09, z_ + 0.44, z_ + 0.475, 3)  # abraçadeira do cabo
for k in range(ns_g):
    (q0, z0_), (q1, z1_) = pg[k], pg[(k + 1) % ns_g]
    barra(m, np.array([*q0, z0_ + 1.0]), np.array([*q1, z1_ + 1.0]), 0.022, 3)
    barra(m, np.array([*q0, z0_ + 0.5]), np.array([*q1, z1_ + 0.5]), 0.007, 3)

# cisterna quadrada escavada na rocha (L07): 2,5 m de lado, bordo de pedra rente ao chão e água escura
cen_c = CEN_CISTERNA
cq = np.array([[-1.25, -1.25], [1.25, -1.25], [1.25, 1.25], [-1.25, 1.25]]) + cen_c
zc_ = float(np.max(cota(*cq.T))) + 0.08
zb_ = float(np.min(cota(*cq.T))) - 0.4
ue = np.array([1.0, 0.0])
for c_, u_, lg in ((cen_c + [0, -1.1], ue, 2.5), (cen_c + [0, 1.1], ue, 2.5),
                   (cen_c + [-1.1, 0], np.array([0.0, 1.0]), 1.9), (cen_c + [1.1, 0], np.array([0.0, 1.0]), 1.9)):
    _ex = np.array([c_ + u_ * lg / 2, c_ - u_ * lg / 2])
    m.caixa(c_, u_, lg, 0.3, zb_, float(np.max(cota(*cq.T))) + 0.15, 0)  # bordo rente ao chão de cada lado
m.prisma([cen_c + [-0.95, -0.95], cen_c + [0.95, -0.95], cen_c + [0.95, 0.95], cen_c + [-0.95, 0.95]], zb_,
         float(np.min(cota(*cq.T))) - 0.2, 6)

# bandeira nacional no canto nordeste (L07; foto V06): mastro de 6 m e pano de 1,2 × 0,8 m (verde 2/5, vermelho 3/5)
i_ne = int(np.argmax(lin[:, 0] + lin[:, 1]))
pm = desvio(lin, 1.4, True)[i_ne]
zm = float(adarve_c[i_ne])
m.caixa(pm, np.array([1.0, 0.0]), 0.07, 0.07, zm - 0.3, zm + 6.0, 3)
ub = unit(np.array([0.3, -1.0]))
# o verde vai de ponta a ponta (fino) e o vermelho veste-o nos 3/5 de fora, 2 cm mais grosso e mais alto: as faces
# não ficam no mesmo plano (z-fighting no técnico) e o vermelho assenta no verde (sem peça solta)
for c0, c1, mat_, e_, d_ in ((0.0, 1.18, 4, 0.02, 0.0), (0.48, 1.2, 5, 0.056, 0.02)):
    m.caixa(pm + ub * (0.04 + (c0 + c1) / 2), ub, c1 - c0, e_, zm + 5.1 - d_, zm + 5.9 + d_, mat_)
m.objeto("Castelejo_Interior", "castelejo", ["pedra", "sombra", "cantaria", "metal_guarda", "bandeira_verde",
                                             "bandeira_vermelho", "agua"], GRUPOS["Castelejo"])
MEDIDAS["castelejo_interior"] = {"escada_degraus": n_esc, "escada_espelho": round(float(esp_c), 2),
                                 "portal_soleira": round(z_portal + ZREF, 1), "guardas_prumos": ns_g}

# Subida ao castelejo (revisão do perito, 16 nov.; Commons "Castelejo ou Torre de Menagem do Castelo de Penela 01"):
# do terreiro sobe uma escada de madeira de 1,2 m, com prumos de 8 × 8 cm a cada 1,5 m e corrimão de corda em duas
# fiadas dos dois lados; no alto, o carreiro ao pé do castelejo tem uma vedação igual do lado da encosta. Traçado pelo
# talude do MDT (de 40,6 m no terreiro a 43,2 m em 5 m).
m = Malha()
e0, e1 = np.array([13.0, -2.3]), np.array([17.6, 0.4])
te = unit(e1 - e0)
we = np.array([-te[1], te[0]])
z0e, z1e = float(cota(*e0)), float(cota(*e1))
n_e = max(4, int(round((z1e - z0e) / 0.17)))
Le = float(np.linalg.norm(e1 - e0))
for k in range(n_e):
    q = e0 + te * Le * (k + 0.5) / n_e
    zt = z0e + (z1e - z0e) * (k + 1) / n_e
    m.caixa(q, te, Le / n_e + 0.02, 1.2, min(float(cota(*q)), zt) - 0.25, zt, 0)
for sg in (-1, 1):
    barra(m, np.array([*(e0 + we * sg * 0.63), z0e - 0.1]), np.array([*(e1 + we * sg * 0.63), z1e - 0.1]), 0.08, 0)  # banzo
    lado = [(*(e0 + we * sg * 0.66 + te * Le * f), z0e + (z1e - z0e) * f) for f in np.linspace(0, 1, 5)]
    for i_, f in enumerate(np.linspace(0, 1, 5)):
        q = e0 + we * sg * 0.66 + te * Le * f
        zq = z0e + (z1e - z0e) * f
        m.caixa(q, te, 0.08, 0.08, zq - 0.2, zq + 1.0, 0)
    for h_ in (0.5, 0.95):
        for a_, b_ in zip(lado[:-1], lado[1:]):
            barra(m, np.array(a_) + [0, 0, h_], np.array(b_) + [0, 0, h_ - 0.06], 0.015, 1)
# vedação de prumos e corda ao longo do carreiro, do alto da escada ao pé da face oeste
cam = [e1 + we * 0.9, np.array([20.0, 1.9]) + we * 0.9, np.array([23.0, 3.6]) + we * 0.9]
cam = np.array([q for a_, b_ in zip(cam[:-1], cam[1:]) for q in [a_ + (b_ - a_) * f for f in np.linspace(0, 1, 4)[:-1]]] + [cam[-1]])
for q in cam:
    m.caixa(q, te, 0.08, 0.08, float(cota(*q)) - 0.2, float(cota(*q)) + 1.0, 0)
for h_ in (0.5, 0.95):
    for a_, b_ in zip(cam[:-1], cam[1:]):
        barra(m, np.array([*a_, float(cota(*a_)) + h_]), np.array([*b_, float(cota(*b_)) + h_ - 0.06]), 0.015, 1)
m.objeto("Escada_Castelejo", "castelejo", ["madeira_escada", "corda"], GRUPOS["Castelejo"], uv=None)
MEDIDAS["escada_castelejo"] = {"degraus": n_e, "desnivel": round(z1e - z0e, 2), "comprimento": round(Le, 1)}

print("torres…")
for tid, base in torres.items():
    m = Malha()
    b = base if area(base) > 0 else base[::-1]
    topo = medir(desvio(b, 0.3, True) if abs(area(b)) > 6 else b, q=95)
    pe = float(np.min(cota(*densificar(desvio(b, -1.0, True), 1.0, True).T)))
    if tid == "porta_traicao":
        torre_porta_traicao(m, pe, topo)
    elif tid == "torre_quinaria":
        torre_ruina(m, b, pe, topo)
    else:
        torre(m, b, pe, topo, mat_capa=3, mat_cunhal=4)
    PERFIS["torre_" + tid] = b
    MEDIDAS[tid] = {"topo": topo + ZREF, "pe": pe + ZREF, "altura_exterior": topo - pe}
    if tid == "porta_traicao":
        nome, grupo = "Porta_Traicao", GRUPOS["Porta_Traicao"]
    elif tid == "torre_quinaria":
        nome, grupo = "Torre_Quinaria", GRUPOS["Torreoes"]
    else:
        nome, grupo = tid.replace("torreao_poente_", "Torreao_Poente_"), GRUPOS["Torreoes"]
    m.objeto(nome, tid, ["pedra", "sombra", "tabuado_traicao", "capa", "silharia"], grupo)

m = Malha()
circ = np.array([CUBELO + 2.8 * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, 2 * math.pi, 18, endpoint=False)])
topo = medir(centro=CUBELO, raio=2.4)
pe = float(np.min(cota(*desvio(circ, -1.0, True).T)))
torre(m, circ, pe, topo, mat_capa=1, bico=True)  # merlões do cubelo em bico (L09; cp(38), CR20)
MEDIDAS["cubelo_noroeste"] = {"topo": topo + ZREF, "pe": pe + ZREF, "altura_exterior": topo - pe}
m.objeto("Cubelo_Noroeste", "cubelo_noroeste", ["pedra", "capa"], GRUPOS["Torreoes"])

# Porta da Vila: torre-porta em silharia com a passagem aberta de lado a lado (arco quebrado nas duas faces,
# abóbada de berço quebrado e chão em rampa), aro de aduelas de cantaria e o cruzeiro do largo
def P3(s, d, z):
    return (*pv_xy(s, d), z)


def pv_arco(za, folga=0.0):
    """Contorno do arco quebrado (s, z) com o chão a za, das nascenças para cima: da direita (s > 0) para a
    esquerda. folga > 0 dá o contorno paralelo por fora (mesmos centros, raio maior)."""
    w = PV["vao"] + 2 * folga
    return ogiva(0.0, w, za, PV["arranque"], k=8, raio=(0.8 * PV["vao"] + folga) / w)[2:]


def placa(m, pts, d, sinal, esp, mat):
    """Bloco fino de contorno pts (s, z) assente na face d, saliente esp para fora dela (sinal +1 face de fora)."""
    a = [P3(s_, d, z) for s_, z in pts]
    b = [P3(s_, d + sinal * esp, z) for s_, z in pts]
    m.face(b, mat)
    m.face(a[::-1], mat)
    for i in range(len(pts)):
        j = (i + 1) % len(pts)
        m.face([a[i], a[j], b[j], b[i]], mat)


s0, s1, d0, d1 = PV["s0"], PV["s1"], PV["d0"], PV["d1"]
hv = PV["vao"] / 2
planta = np.array([pv_xy(s0, d0), pv_xy(s1, d0), pv_xy(s1, d1), pv_xy(s0, d1)])
topo_pv = medir(planta, q=95)
pe_pv = float(np.min(cota(*densificar(desvio(planta if area(planta) > 0 else planta[::-1], -1.0, True), 1.0, True).T)))
zb = pe_pv - 1.5
terraco = topo_pv - PARAPEITO - MERLAO["altura"]
m = Malha()
faces_pv = {}
for d, zf in ((d1, PV_CHAO[1]), (d0, PV_CHAO[0])):
    arc = pv_arco(zf)
    # face com o vão recortado de baixo: o rasgo abaixo do chão fica tapado pelo alicerce da passagem
    contorno = [(s0, zb), (-hv, zb), (-hv, zf)] + arc[::-1] + [(hv, zf), (hv, zb), (s1, zb), (s1, terraco), (s0, terraco)]
    m.face([P3(s_, d, z) for s_, z in contorno], 0)
    faces_pv[d] = arc
for s_ in (s0, s1):
    m.face([P3(s_, d0, zb), P3(s_, d1, zb), P3(s_, d1, terraco), P3(s_, d0, terraco)], 0)
m.face([P3(s0, d0, terraco), P3(s1, d0, terraco), P3(s1, d1, terraco), P3(s0, d1, terraco)], 0)
# intradorso: ombreiras e abóbada em cantaria, de boca a boca
anel = lambda d, zf: np.array([P3(s_, d, z) for s_, z in [(hv, zf)] + pv_arco(zf) + [(-hv, zf)]])
fundo_pv = passagens.tubo(m, anel(d1, PV_CHAO[1]), anel(d0, PV_CHAO[0]), 1)
# chão em calçada sobre o alicerce, com 1 m de patamar diante de cada boca
for da, db, z0_ in ((d0 - 1.0, d0, PV_CHAO[0] - 0.6), (d0, d1, zb), (d1, d1 + 1.0, PV_CHAO[1] - 0.6)):
    q = [pv_xy(-hv, da), pv_xy(hv, da), pv_xy(hv, db), pv_xy(-hv, db)]
    zq = [float(pv_chao(da)), float(pv_chao(da)), float(pv_chao(db)), float(pv_chao(db))]
    if area(np.array(q)) < 0:
        q, zq = q[::-1], zq[::-1]
    m.prisma(q, z0_, zq, 2)
# parapeito e ameias no topo
base_pv = planta if area(planta) > 0 else planta[::-1]
interior = desvio(base_pv, 0.6, True)
for i in range(4):
    j = (i + 1) % 4
    m.prisma([base_pv[i], base_pv[j], interior[j], interior[i]], terraco, terraco + PARAPEITO, 0)
# merlões contados na foto (L03; PV02 e EN): 7 na face da porta (8 m) e 4 na face poente (4,2 m), um em cada
# canto; mais estreitos do que os dos panos (0,7 m), como na silharia da foto
ameias_por_face(m, base_pv, terraco + PARAPEITO,
                [7 if np.linalg.norm(base_pv[(i + 1) % 4] - base_pv[i]) > 6 else 4 for i in range(4)], 0, mat_capa=1,
                largura=0.7)
# corpo da direita, mais saliente (ressalto vertical na frontaria)
ra, rb, rc, rd = PV["direita"]
base_d = np.array([pv_xy(ra, rc), pv_xy(rb, rc), pv_xy(rb, rd), pv_xy(ra, rd)])
base_d = base_d if area(base_d) > 0 else base_d[::-1]
topo_d = medir(desvio(base_d, 0.3, True), q=95)
torre(m, base_d, float(np.min(cota(*base_d.T))), topo_d, mat_capa=1)
m.objeto("Torre_Porta_Vila", "porta_vila", ["silharia", "cantaria", "calcada"], GRUPOS["Porta_Vila"], uv=M_SILH)

# do lado de dentro, à esquerda de quem sai, o muro de suporte do terraço que ladeia a rua da porta (classe 6 do
# LiDAR, 5-6 m acima do chão da rua; foto 06 da revisão, com hera no topo)
m = Malha()
ra, rb, rc, rd = PV["suporte"]
base_s = np.array([pv_xy(ra, rc), pv_xy(rb, rc), pv_xy(rb, rd), pv_xy(ra, rd)])
base_s = base_s if area(base_s) > 0 else base_s[::-1]
topo_s = medir(desvio(base_s, 0.3, True), q=90)
m.prisma(base_s, float(np.min(cota(*base_s.T))) - 1.5, topo_s, 0)
m.objeto("Muro_Porta_Vila", "porta_vila", ["pedra"], GRUPOS["Porta_Vila"])

# aro de cantaria nas duas faces: ombreiras em três pedras e 16 aduelas, salientes 6 cm
m = Malha()
for d, zf, sg in ((d1, PV_CHAO[1], 1), (d0, PV_CHAO[0], -1)):
    dentro_a, fora_a = pv_arco(zf), pv_arco(zf, 0.45)
    zs = zf + PV["arranque"]
    for lado in (1, -1):
        for k in range(3):
            za_, zb_ = zf + (zs - zf) * k / 3, zf + (zs - zf) * (k + 1) / 3 - 0.02
            x0, x1 = sorted((lado * hv, lado * (hv + (0.45 if k != 1 else 0.32))))
            placa(m, [(x0, za_), (x1, za_), (x1, zb_), (x0, zb_)], d, sg, 0.06, 0)
    for k in range(len(dentro_a) - 1):
        quad = np.array([dentro_a[k], dentro_a[k + 1], fora_a[k + 1], fora_a[k]])
        c = quad.mean(0)
        quad = c + (quad - c) * np.array([0.93, 0.97])
        placa(m, [tuple(p) for p in quad], d, sg, 0.06, 0)
# cruzeiro (fuste cilíndrico com cruz sobre três degraus circulares), no largo diante da porta
cz = pv_xy(*PV["cruzeiro"])
zc = float(cota(*cz))
circ = lambda r, n=20: np.array([cz + r * np.array([math.cos(t), math.sin(t)]) for t in np.linspace(0, 2 * math.pi, n, endpoint=False)])
for k, r_ in enumerate((1.2, 0.9, 0.6)):
    m.prisma(circ(r_), zc - 0.4 if k == 0 else zc + 0.22 * k, zc + 0.22 * (k + 1), 0)
z_ = zc + 0.66
m.prisma(circ(0.25, 12), z_, z_ + 0.3, 0)
m.prisma(circ(0.175, 12), z_ + 0.3, z_ + 3.5, 0)
m.caixa(cz, PV_U, 0.16, 0.16, z_ + 3.5, z_ + 4.3, 0)
m.caixa(cz, PV_U, 0.55, 0.16, z_ + 3.9, z_ + 4.06, 0)
m.objeto("Porta_Vila", "porta_vila", ["cantaria"], GRUPOS["Porta_Vila"])
SOLEIRA_VILA = PV_CHAO[1]
MEDIDAS["porta_vila"] = {"soleira": SOLEIRA_VILA + ZREF, "chao_interior": PV_CHAO[0] + ZREF, "vao": PV["vao"],
                         "fecho": float(max(z for _, z in pv_arco(0.0))), "fundo_passagem": float(fundo_pv),
                         "topo_torre": topo_pv + ZREF, "topo_corpo_direito": topo_d + ZREF, "topo_muro_suporte": topo_s + ZREF, "cruzeiro": zc + ZREF}

# Brecha: o chão (calçada) já está feito com o terreno, em construir_terreno (objeto Brecha_Desaparecidas)
a_ = SECTORES["pano_sul"][-1]
b_ = sueste[0]
c = (a_ + b_) / 2
L = np.linalg.norm(b_ - a_)
MEDIDAS["brecha"] = {"chao": float(cota(*c)) + ZREF, "abertura": float(L)}

print("igreja e recinto…")
igreja()
m = Malha()
pc_ = geom(osm("69a1ea12", "edificios"))
z1, med = casa(m, pc_, 7.0)
# vãos da casa paroquial (revisão do perito, 16 nov.; Commons «Casa Paroquial de Penela 01»): dois pisos de janelas
# de 0,9 × 1,2 m com moldura ocre; na fachada principal (a comprida virada a sul), 5 janelas em cima e, no
# rés-do-chão, o portão e a montra debaixo de uma pala metálica escura
pq = pc_ if area(pc_) > 0 else pc_[::-1]
arestas = [(pq[i], pq[(i + 1) % len(pq)]) for i in range(len(pq))]
fora_ = lambda a, b: np.array([(b - a)[1], -(b - a)[0]]) / max(np.linalg.norm(b - a), 1e-9)
sul = [e for e in arestas if fora_(*e) @ np.array([0, -1.0]) > 0.3]
fachada_cp = max(sul or arestas, key=lambda e: np.linalg.norm(e[1] - e[0]))
n_jan = 0
for a, b in arestas:
    L = float(np.linalg.norm(b - a))
    if L < 3.0:
        continue
    u, n_ = unit(b - a), fora_(a, b)
    zg = float(np.median(cota(*np.array([a + (b - a) * f + n_ * 1.0 for f in (0.2, 0.5, 0.8)]).T)))
    e_princ = a is fachada_cp[0]
    k = 5 if e_princ else max(1, int((L - 1.0) // 3.2))
    zpala = min(zg + 2.5, z1 - 2.95)  # onde o terreno sobe à frente, a pala desce para caber o andar de cima
    zsup = z1 - 2.6 if e_princ else max(z1 - 2.6, zg + 2.95)  # janelas de cima: abaixo do beiral
    linhas = [zsup] if e_princ else [zsup, zg + 1.0]
    for zz in linhas:
        if (zz < zg + 0.8 and not e_princ) or zz + 1.2 > z1 - 0.3:
            continue
        for f in np.linspace(0, 1, k + 2)[1:-1]:
            q = a + (b - a) * f
            # janela com fundo: moldura ocre de 0,15 m a sair 0,22 m, vidro escuro 0,21 m atrás da boca
            vao_fundo(m, q, u, n_, contorno_ret(0.9, zz, zz + 1.2), 0.22, 3, 2, aro=0.15)
            m.caixa(q + n_ * 0.035, u, 0.05, 0.03, zz, zz + 1.2, 4)  # junta das folhas
            n_jan += 1
    if e_princ:
        for f, w, h, mat in ((0.24, 3.0, 2.3, 6), (0.58, 5.0, 2.4, 3)):  # portão e montra
            q = a + (b - a) * f
            h = min(h, zpala - zg - 0.05)
            vao_fundo(m, q, u, n_, contorno_ret(w, zg - 0.3, zg + h), 0.18, mat, 0, aro=0.12)
            m.caixa(q + n_ * 0.035, u, 0.06, 0.03, zg - 0.3, zg + h, 4)
        q = a + (b - a) * 0.42
        m.caixa(q + n_ * 0.3, u, 0.72 * L, 0.6, zpala, zpala + 0.12, 5)  # pala
m.objeto("Casa_Paroquial", "casa_paroquial", ["cal", "telha", "moldura_ocre", "vidro_casa", "caixilho_casa", "pala_metal", "portao_casa"], GRUPOS["Recinto"], uv=None)

# palmeira ao lado da casa paroquial (volta 2, L05; V11): a c. 3 m da empena poente, tronco de 7 m e copa de 12 folhas
m = Malha()
i_w = int(np.argmin(pq[:, 0]))
pp_ = np.array([pq[i_w, 0] - 3.0, pq[i_w, 1]])
z_p = float(cota(*pp_))
h_p = 7.0
for k_ in range(8):
    a0_, a1_ = 2 * math.pi * k_ / 8, 2 * math.pi * (k_ + 1) / 8
    r0_, r1_ = 0.24, 0.17
    m.face([(pp_[0] + r0_ * math.cos(a0_), pp_[1] + r0_ * math.sin(a0_), z_p - 0.3),
            (pp_[0] + r0_ * math.cos(a1_), pp_[1] + r0_ * math.sin(a1_), z_p - 0.3),
            (pp_[0] + r1_ * math.cos(a1_), pp_[1] + r1_ * math.sin(a1_), z_p + h_p),
            (pp_[0] + r1_ * math.cos(a0_), pp_[1] + r1_ * math.sin(a0_), z_p + h_p)], 0)
m.face([(pp_[0] + 0.17 * math.cos(2 * math.pi * k_ / 8), pp_[1] + 0.17 * math.sin(2 * math.pi * k_ / 8), z_p + h_p)
        for k_ in range(8)], 0)
for k_ in range(12):
    a_ = 2 * math.pi * k_ / 12 + 0.2 * math.sin(k_)
    d_ = np.array([math.cos(a_), math.sin(a_)])
    w_ = np.array([-d_[1], d_[0]])
    topo_ = np.array([*pp_, z_p + h_p])
    # folha arqueada: sobe 0,4 m e cai 1,6 m em 2,8 m, larga ao meio
    pts_ = [topo_ + np.array([*(d_ * r_), dz_]) for r_, dz_ in ((0.0, 0.0), (1.2, 0.35), (2.2, -0.3), (2.9, -1.3))]
    lg_ = [0.05, 0.38, 0.30, 0.02]
    for j_ in range(3):
        qa = [pts_[j_] + np.array([*(-w_ * lg_[j_]), 0]), pts_[j_ + 1] + np.array([*(-w_ * lg_[j_ + 1]), 0]),
              pts_[j_ + 1] + np.array([*(w_ * lg_[j_ + 1]), 0]), pts_[j_] + np.array([*(w_ * lg_[j_]), 0])]
        qb = [q - np.array([0, 0, 0.03]) for q in qa]  # lâmina fechada de 3 cm (vê-se dos dois lados)
        m.face(qa, 1)
        m.face(qb[::-1], 1)
        for i2 in range(4):
            j2 = (i2 + 1) % 4
            m.face([qa[j2], qa[i2], qb[i2], qb[j2]], 1)
m.objeto("Vegetacao_Palmeira", "vegetacao", ["tronco_palmeira", "folha_palmeira"], GRUPOS["Recinto"])
MEDIDAS["palmeira"] = {"x": round(float(pp_[0]), 1), "y": round(float(pp_[1]), 1), "altura": h_p}

# caminho de lajes de granito claro no terreiro (volta 2, L10; V06 e V11): faixa de c. 0,95 m de lajes soltas, entre a
# vedação do passadiço e a crista de rocha do pano nascente, da torre quinária para os trabucos
m = Malha()
_ln_n = shapely.LineString(SECTORES["pano_nascente"])
ys_c = np.arange(-50.0, -23.0, 0.68)
for y_ in ys_c:
    # x do pano nascente a esta cota y (linha do OSM)
    cut_ = _ln_n.intersection(shapely.LineString([(-50, y_), (80, y_)]))
    if cut_.is_empty:
        continue
    x_w = float(np.min([g.x for g in getattr(cut_, "geoms", [cut_])]))
    x_c = max(18.7, (17.0 + x_w - 2.6) / 2) + 0.4 * math.sin(y_ / 4.0)
    c_ = np.array([x_c, y_])
    if not PERIM_POLY.buffer(-2.0).contains(shapely.Point(*c_)):
        continue
    u_c = unit(np.array([0.08 * math.cos(y_ / 4.0), 1.0]))
    q_ = [c_ + u_c * a_ * 0.3 + np.array([u_c[1], -u_c[0]]) * b_ * 0.47 for a_, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    zq = cota(*np.array(q_).T)
    m.caixa(c_, u_c, 0.6, 0.95, float(zq.min()) - 0.15, float(zq.max()) + 0.03, 0)
m.objeto("Caminhos_Terreiro", "caminhos", ["laje"], GRUPOS["Recinto"])
MEDIDAS.setdefault("casa_paroquial_vaos", {})["janelas"] = n_jan
MEDIDAS["casa_paroquial"] = {"cornija": z1 + ZREF, "cume": medir(desvio(pc_ if area(pc_) > 0 else pc_[::-1], 0.4, True)) + ZREF,
                             "chao": float(np.median(cota(*pc_.T))) + ZREF, "medido": med}
# Dois polígonos que o OSM marca como edifícios no recinto. O LiDAR de 2024 não tem lá nada acima de 0,6 m
# (90 % das células são chão, classe 2) e a ortofoto de 2025 mostra um murete e um canteiro lajeado, não
# casas: ficam como restos baixos de alvenaria à altura medida. Antes eram caixas castanhas de 3 m
# (auditoria de novembro de 2026).
m = Malha()
for pid in ("9ed07352", "dc7a9b83"):
    poly = geom(osm(pid, "edificios"))
    if area(poly) < 0:
        poly = poly[::-1]
    z = cota(poly[:, 0], poly[:, 1])
    tp = medir(poly, q=90)
    alt_ = float(np.clip(tp - float(np.median(z)), 0.3, 1.0)) if not math.isnan(tp) else 0.5
    m.prisma(poly, float(z.min()) - 0.5, float(np.median(z)) + alt_, 0)
m.objeto("Restos_Recinto", None, ["pedra"], GRUPOS["Recinto"])
m = Malha()
lin = densificar(MURO_TERREIRO, 2.0)
dentro_ = mediana_movel(cota(*desvio(lin, 1.2).T), 5)  # terreiro (à esquerda da linha), sem picos nas esquinas
fora = cota(*desvio(lin, -1.2).T)  # pátio
# só onde o MDT mostra o degrau (> 0,6 m); no resto do traçado o terreiro e o pátio estão ao mesmo nível
degrau = mediana_movel(dentro_ - fora, 3) > 0.6
for i in range(1, len(degrau) - 2):  # fecha falhas de um ou dois vértices
    if not degrau[i] and degrau[i - 1] and (degrau[i + 1] or degrau[i + 2]):
        degrau[i] = True
ini = None
escada_mt = False
for i, k in enumerate(list(degrau) + [False]):
    if k and ini is None:
        ini = i
    if not k and ini is not None:
        if i - ini >= 2:
            sl = slice(ini, i)
            a_mt = muralha(m, lin[sl], 0.9, dentro_[sl] + 0.9, fora[sl], dentro_[sl], ameias=False)
            # remate em laje do parapeito (volta 2, L11; V07): 7 cm, a sair 4 cm de cada lado
            e_mt, p_mt = desvio(lin[sl], -0.45 - 0.04), desvio(lin[sl], -0.45 + 0.6 + 0.04)
            for k_ in range(len(e_mt) - 1):
                m.prisma([e_mt[k_], e_mt[k_ + 1], p_mt[k_ + 1], p_mt[k_]],
                         [a_mt[k_] + PARAPEITO, a_mt[k_ + 1] + PARAPEITO, a_mt[k_ + 1] + PARAPEITO, a_mt[k_] + PARAPEITO],
                         [a_mt[k_] + PARAPEITO + 0.07, a_mt[k_ + 1] + PARAPEITO + 0.07,
                          a_mt[k_ + 1] + PARAPEITO + 0.07, a_mt[k_] + PARAPEITO + 0.07], 1, fundo=True)
            if not escada_mt:
                # escadas à esquerda (ponta norte, V07): lanço de 1,2 m de largo encostado à face de fora, a subir
                # para a ponta do muro, do chão do pátio ao adro
                escada_mt = True
                i0 = sl.start
                dirb = unit(lin[i0 + 1] - lin[i0])
                nout = desvio(lin[i0:i0 + 2], -1.0)[0] - lin[i0]
                h_ = float(dentro_[i0] - fora[i0])
                n_d = max(3, int(math.ceil(h_ / 0.18)))
                for k_ in range(n_d):
                    c_ = lin[i0] + dirb * (0.16 + 0.3 * k_) + nout * (0.45 + 0.62)
                    zt_ = float(dentro_[i0]) - h_ / n_d * k_
                    m.caixa(c_, dirb, 0.32, 1.2, min(float(cota(*c_)), zt_ - 0.2) - 0.3, zt_, 0)
                MEDIDAS["escada_adro"] = {"degraus": n_d, "desnivel": round(h_, 2)}
        ini = None
m.objeto("Muro_Terreiro", "muro_terreiro", ["pedra_adro", "laje"], GRUPOS["Recinto"])
PERFIS["muro_terreiro"] = np.stack([lin[:, 0], lin[:, 1], dentro_ - fora], 1)
MEDIDAS["muro_terreiro"] = {"desnivel_max": float((dentro_ - fora).max()), "comprimento": float(degrau.sum() * 2.0)}

# Muro ameado entre a rampa calcetada e o pátio nascente (revisão "metro a metro", nov. 2026). Faltava na maqueta:
# vê-se na fotografia do alto da torre quinária para norte (Google Maps, mai. 2022: merlões e adarve do lado do pátio)
# e no LiDAR 2024 como uma faixa de c. 2,2 m acima do MDT e 3 m de largura, de y ≈ −46 a −22 (x ≈ 13–16); a ortofoto
# mostra-o como linha escura com sombra para nascente. É muro de suporte: a rampa fica 2,5 m abaixo e o pátio quase à
# altura do adarve. A norte de y ≈ −20 o LiDAR já não o mostra, por isso não se desenha.
m = Malha()
lin_mp = densificar(np.array([[14.2, -21.0], [14.4, -30.0], [14.6, -40.0], [14.8, -47.0]]), 1.5)
fora_mp = cota(*desvio(lin_mp, -2.2).T)  # rampa (poente: exterior, à direita de quem vai para sul)
dentro_mp = cota(*desvio(lin_mp, 2.2).T)  # pátio
topo_mp = mediana_movel(np.array([medir(centro=p_, raio=1.4, q=95) for p_ in lin_mp]), 3)
topo_mp = np.where(np.isnan(topo_mp), np.nanmedian(topo_mp), topo_mp)
topo_mp = np.maximum(topo_mp, dentro_mp + PARAPEITO + MERLAO["altura"])
muralha(m, lin_mp, 1.4, topo_mp, fora_mp, dentro_mp, ameias=True, mat_capa=1)
m.objeto("Muro_Patio", "muro_patio", ["pedra", "capa"], GRUPOS["Recinto"])
MEDIDAS["muro_patio"] = {"topo": [round(float(topo_mp.min()) + ZREF, 2), round(float(topo_mp.max()) + ZREF, 2)],
                         "rampa": [round(float(fora_mp.min()) + ZREF, 2), round(float(fora_mp.max()) + ZREF, 2)],
                         "patio": [round(float(dentro_mp.min()) + ZREF, 2), round(float(dentro_mp.max()) + ZREF, 2)],
                         "comprimento": round(float(np.linalg.norm(np.diff(lin_mp, axis=0), axis=1).sum()), 1)}

# Terreiro (G10; foto V06, Street View sv08 e sv11; acabamento da volta 1): trabucos de madeira (pirâmide de ripas
# com rede, braço alto com contrapeso), passadiço de madeira coberto ao longo do muro do pátio, do lado da rampa, e
# vedações de postes pretos com corda na borda do terreiro.
print("terreiro…")
m = Malha()


def trabuco(c, ang, sem):
    """Trabuco de madeira: base de vigas, duas pirâmides de ripas com rede de corda, eixo a 3 m e braço alto com
    o contrapeso em caixa na ponta curta."""
    rr = np.random.default_rng(sem)
    c = np.asarray(c, float)
    u_ = np.array([math.cos(ang), math.sin(ang)])
    w_ = np.array([-u_[1], u_[0]])
    z0 = float(cota(*c))

    def ch(p2, h=0.1):  # ponto sobre o chão local (o terreiro inclina)
        return np.array([*p2, float(cota(*p2)) + h])

    for sg in (-1, 1):
        barra(m, ch(c - u_ * 1.6 + w_ * sg * 0.8), ch(c + u_ * 1.6 + w_ * sg * 0.8), 0.09, 0)
        barra(m, ch(c + u_ * sg * 1.4 - w_ * 0.9), ch(c + u_ * sg * 1.4 + w_ * 0.9), 0.08, 0)
    topo_ = z0 + 3.0
    for sg in (-1, 1):
        cima = np.array([*(c + w_ * sg * 0.7), topo_])
        pes = [ch(c + u_ * f * 1.35 + w_ * sg * 0.8, 0.0) for f in (-1, 1)]
        for pe_ in pes:
            barra(m, pe_, cima, 0.06, 0)
        barra(m, ch(c + w_ * sg * 0.8, 0.0), cima, 0.05, 0)  # ripa do meio
        for f_ in (0.3, 0.55, 0.78):  # rede: cordas de perna a perna
            a_ = pes[0] + (cima - pes[0]) * f_
            b_ = pes[1] + (cima - pes[1]) * f_
            barra(m, a_, b_, 0.012, 1)
    barra(m, np.array([*(c - w_ * 0.85), topo_]), np.array([*(c + w_ * 0.85), topo_]), 0.06, 0)  # eixo
    # braço alto: a ponta curta (2,2 m) baixa até o contrapeso ficar a 0,2 m do chão; a comprida sobe 4,4 m
    piv = np.array([*c, topo_])
    inc = math.radians(55.0)
    for _ in range(3):
        cp_ = c + u_ * math.cos(inc) * 2.2
        sn = (topo_ - (float(cota(*cp_)) + 0.2 + 0.9)) / 2.2
        inc = math.asin(float(np.clip(sn, 0.35, 0.97)))
    d_ = np.array([*(-u_ * math.cos(inc)), math.sin(inc)])
    longa, curta = piv + d_ * 4.4, piv - d_ * 2.2
    barra(m, curta, longa, 0.08, 0)  # braço
    m.caixa(curta[:2], u_, 0.9, 0.9, curta[2] - 0.9, curta[2] + 0.1, 0)  # contrapeso


for c_, ang_, sem_ in (((17.0, -14.0), 0.4, 1), ((21.0, -6.0), -0.3, 2), ((25.0, -17.0), 1.2, 3)):
    trabuco(c_, ang_, sem_)
m.objeto("Trabucos", "caminhos", ["madeira_escada", "corda"], GRUPOS["Recinto"], uv=None)

# passadiço coberto (V06: telhado escuro de uma água encostado ao muro, tabuado de madeira e prumos), y -44 a -24
m = Malha()
sel = lin_mp[(lin_mp[:, 1] <= -24.0) & (lin_mp[:, 1] >= -44.0)]
if len(sel) >= 2:
    em_ = desvio(sel, -0.72)
    fo_ = desvio(sel, -(0.7 + 2.0))
    be_ = desvio(sel, -(0.7 + 2.25))
    zf_ = cota(*desvio(sel, -(0.7 + 1.0)).T)
    for i in range(len(sel) - 1):
        j = i + 1
        q = [em_[i], em_[j], be_[j], be_[i]]
        zb = [zf_[i] + 2.75, zf_[j] + 2.75, zf_[j] + 2.3, zf_[i] + 2.3]
        m.prisma(q, zb, [z_ + 0.08 for z_ in zb], 1)
        # tabuado baixo do lado da rampa
        q2 = [fo_[i], fo_[j], desvio(sel, -(0.7 + 2.05))[j], desvio(sel, -(0.7 + 2.05))[i]]
        m.prisma(q2, [zf_[i] - 0.2, zf_[j] - 0.2, zf_[j] - 0.2, zf_[i] - 0.2], [zf_[i] + 1.0, zf_[j] + 1.0, zf_[j] + 1.0, zf_[i] + 1.0], 0)
    Ls = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(sel, axis=0), axis=1))])
    for sk in np.arange(0, Ls[-1] + 0.01, 2.0):
        q_ = np.array([np.interp(sk, Ls, fo_[:, 0]), np.interp(sk, Ls, fo_[:, 1])])
        zq = float(np.interp(sk, Ls, zf_))
        m.caixa(q_, unit(sel[-1] - sel[0]), 0.12, 0.12, zq - 0.2, zq + 2.32, 0)
    # prumos em cada vértice, dos dois lados, até à face de baixo do telhado (o telhado assenta neles)
    for i in range(len(sel)):
        m.caixa(desvio(sel, -(0.7 + 2.18))[i], unit(sel[-1] - sel[0]), 0.12, 0.12, zf_[i] - 0.2, zf_[i] + 2.33, 0)
        m.caixa(em_[i] - (em_[i] - fo_[i]) / np.linalg.norm(em_[i] - fo_[i]) * 0.08, unit(sel[-1] - sel[0]), 0.12, 0.12,
                zf_[i] - 0.2, zf_[i] + 2.73, 0)
    # empenas de tábuas nas duas pontas
    for i in (0, len(sel) - 1):
        m.prisma([em_[i], fo_[i], fo_[i] + unit(sel[-1] - sel[0]) * 0.05, em_[i] + unit(sel[-1] - sel[0]) * 0.05],
                 zf_[i] - 0.2, zf_[i] + 2.4, 0)
m.objeto("Passadico_Coberto", "caminhos", ["madeira_escada", "pala_metal"], GRUPOS["Recinto"], uv=None)

# vedação de postes pretos com corda, na borda do terreiro ao longo do muro do pátio
m = Malha()
ved = densificar(desvio(lin_mp[(lin_mp[:, 1] <= -22.0) & (lin_mp[:, 1] >= -45.0)], 2.6), 2.5)
for q_ in ved:
    m.caixa(q_, np.array([1.0, 0.0]), 0.09, 0.09, float(cota(*q_)) - 0.2, float(cota(*q_)) + 0.9, 0)
for h_ in (0.45, 0.8):
    for a_, b_ in zip(ved[:-1], ved[1:]):
        barra(m, np.array([*a_, float(cota(*a_)) + h_]), np.array([*b_, float(cota(*b_)) + h_ - 0.05]), 0.014, 1)
m.objeto("Vedacoes_Terreiro", "caminhos", ["poste_preto", "corda"], GRUPOS["Recinto"], uv=None)
MEDIDAS["terreiro"] = {"trabucos": 3, "passadico_m": round(float(np.linalg.norm(np.diff(sel, axis=0), axis=1).sum()), 1),
                       "vedacao_postes": int(len(ved))}

print("vila…")
proprios = {"3904babc", "69a1ea12", "9ed07352", "dc7a9b83", "0de35856"}
m = Malha()
pegadas = []
n_med = 0
for f in F["edificios"]:
    if f["id"][:8] in proprios or f["geometria"]["type"] != "Polygon":
        continue
    poly = geom(f)
    c = poly.mean(0)
    if np.hypot(*c) > RAIO - 6 or np.hypot(*poly.T).max() > RAIO - 1:
        continue
    if dentro(c[0], c[1], perimetro) or any(np.linalg.norm(c - t.mean(0)) < 4 for t in torres.values()):
        continue
    if distancia(np.array([c[0]]), np.array([c[1]]), principal)[0][0] < 2.0:
        continue
    h = f.get("altura") or ((f.get("pisos") or 2) * 3.0 + 0.6)
    n_med += casa(m, poly, h)[1]
    pegadas.append(poly)
n_osm = len(pegadas)
# Casas que o OSM não tem: plantas tiradas da nuvem de pontos (lidar.py -> dados/casas.json)
muros = [principal, sueste, castelejo]
for c_ in json.loads((AQUI / "dados" / "casas.json").read_text()):
    poly = np.array(c_["planta"], float)
    if area(poly) < 0:
        poly = poly[::-1]
    c = poly.mean(0)
    if np.hypot(*poly.T).max() > RAIO - 1 or dentro(c[0], c[1], perimetro):
        continue
    if min(distancia(poly[:, 0], poly[:, 1], w_)[0].min() for w_ in muros) < 1.5:
        continue  # o que encosta às muralhas é a própria muralha
    if any(np.linalg.norm(c - t.mean(0)) < 5 for t in torres.values()):
        continue
    n_med += casa(m, poly, 6.0)[1]
    pegadas.append(poly)
m.objeto("Edificios_Vila", "vila", ["cinza_viz", "cinza_viz"], GRUPOS["Vila"], uv=None)
MEDIDAS["vila"] = {"edificios": len(pegadas), "do_osm": n_osm, "do_lidar": len(pegadas) - n_osm, "medidos": n_med}

# (as ruas e os caminhos já não são fitas a 15 cm do chão: são as classes asfalto, calçada, saibro e terra do chão)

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


def plantar(x, y, z, raio, alt, copa_cor, tronco=1.0, oliveira=False, cipreste=False):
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
    if cipreste:
        # fuso estreito e alto, verde-escuro (fotografia aérea: ciprestes ao lado da igreja)
        _lobo(x, y, base + alt * 0.42, raio, alt * 0.42, cor, base, topo, False, 0.04)
        _lobo(x, y, base + alt * 0.78, raio * 0.6, alt * 0.24, cor, base, topo, False, 0.04)
        return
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


# Construções já feitas (tudo menos o terreno): as copas não podem entrar nelas (auditoria de novembro de
# 2026: 28 árvores tocavam em casas ou muros). O raio encolhe até à construção mais próxima e, se não
# couber uma copa de 0,9 m ou o tronco bater na obra, a árvore não se planta.
from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402
_ov, _of = [], []
for _ob in bpy.data.objects:
    if _ob.type != "MESH" or _ob.name in ("Terreno", "Base") or _ob.name.startswith("Chao_"):
        continue
    _mw = _ob.matrix_world
    _b = len(_ov)
    _ov.extend([tuple(_mw @ v.co) for v in _ob.data.vertices])
    _of.extend([[_b + i for i in p_.vertices] for p_ in _ob.data.polygons])
OBRA = BVHTree.FromPolygons(_ov, _of)


def folga_obra(pts):
    d = [OBRA.find_nearest(Vector(p_))[3] for p_ in pts]
    return min([x for x in d if x is not None] or [99.0])


PEGADAS = [shapely.Polygon(p_) for p_ in pegadas]
PEG_ARV = shapely.STRtree(PEGADAS)
ARV = LID["arvores"]
n_arv = 0
n_afastadas = {"encolhidas": 0, "retiradas": 0}
for x, y, topo, _, r in ARV:
    if np.hypot(x, y) > RAIO - 2:
        continue
    z = min(float(cota(x, y)), cota_final(x, y))
    h = float(topo) - ZREF - float(amostra(MDT_ARV, x, y))  # altura medida no MDT original (ver sem_picos_castelejo)
    if h < 2.0:
        continue
    r = float(np.clip(r, 1.0, 6.0))
    # a copa (lobos até c. 1,25 r) fica dentro da peana e fora das casas da vila (tecnico.py da 0.8: uma copa
    # 2,2 m fora da peana e uma árvore metida numa casa)
    r = min(r, (RAIO - 0.4 - float(np.hypot(x, y))) / 1.25)
    d_casa = float(PEGADAS[PEG_ARV.nearest(shapely.Point(x, y))].distance(shapely.Point(x, y)))
    r = min(r, (d_casa - 0.3) / 1.25)
    if r < 0.9:
        n_afastadas["retiradas"] += 1
        continue
    alt = float(np.clip(h * 0.62, 1.4, 2.6 * r))
    tronco_ = max(h - alt, 0.6)
    if folga_obra([(x, y, z + k) for k in (0.5, tronco_ * 0.5, tronco_)]) < 0.35:
        n_afastadas["retiradas"] += 1
        continue
    zc_ = [z + tronco_ + alt * f for f in (0.15, 0.5, 0.85)]
    folga = folga_obra([(x, y, zz) for zz in zc_])
    if folga < r * 1.08 + 0.2:
        if folga < 1.2:
            n_afastadas["retiradas"] += 1
            continue
        r = (folga - 0.2) / 1.08
        alt = min(alt, 2.6 * r)
        tronco_ = max(h - alt, 0.6)
        if folga_obra([(x, y, z + tronco_ + alt * f) for f in (0.15, 0.5, 0.85)]) < r * 1.08 + 0.1:
            n_afastadas["retiradas"] += 1
            continue
        n_afastadas["encolhidas"] += 1
    no_recinto = bool(dentro(x, y, perimetro))
    if no_recinto and h >= 7 and r <= 2.2:
        # árvore alta e estreita no recinto: cipreste (fotografia aérea do castelo)
        rc_ = min(r * 0.55, 1.1)
        plantar(float(x), float(y), z, rc_, h * 0.88, (0.20, 0.29, 0.17), tronco=h * 0.12, cipreste=True)
        n_arv += 1
        MEDIDAS.setdefault("ciprestes", 0)
        MEDIDAS["ciprestes"] += 1
        continue
    if no_recinto and h < 8:
        cor = (0.48, 0.52, 0.38)  # oliveiras (fotografias aéreas 1 e 2)
    else:
        cor = (0.30, 0.38, 0.22) if rng.random() < 0.65 else (0.42, 0.47, 0.30)
    plantar(float(x), float(y), z, r, alt, cor, tronco=max(h - alt, 0.6), oliveira=no_recinto and h < 8)
    n_arv += 1
MEDIDAS["vegetacao"] = {"arvores": n_arv, **n_afastadas}

me = bpy.data.meshes.new("vegetacao")
me.from_pydata(mv, [], mf)
me.update()
me.shade_smooth()  # copas redondas, sem facetas
cl = np.array(mc) ** 2.2
ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
ca.data.foreach_set("color", np.hstack([cl, np.ones((len(cl), 1))]).astype(np.float32).ravel())
me.color_attributes.active_color = ca
novo_objeto("Vegetacao", me, "vegetacao", mat="arvore", pai=GRUPOS["Vegetacao"])




def sujidade(ob, passo=0.6):
    """Sujidade da pedra (piloto da PR #133, modelo do castillos.site): as faces partem-se numa grelha de c. 0,6 m só
    para levar cor por vértice (pé mais escuro, manchas largas). Nenhum vértice sai do sítio: a forma fica igual."""
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    for _ in range(2):
        longas = [e for e in bm.edges if e.calc_length() > passo * 1.2]
        grupos = {}
        for e in longas:
            grupos.setdefault(min(int(np.ceil(e.calc_length() / passo)) - 1, 24), []).append(e)
        for k, grupo in sorted(grupos.items()):
            grupo = [e for e in grupo if e.is_valid]
            if grupo and k > 0:
                bmesh.ops.subdivide_edges(bm, edges=grupo, cuts=k, use_grid_fill=True)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    bm.to_mesh(me)
    bm.free()
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    h = np.maximum(co[:, 2] - cota(co[:, 0], co[:, 1]), 0.0)
    pe = 1 - 0.20 * np.exp(-h / 0.8)
    x, y, z = co.T
    manchas = 1 + 0.07 * (np.sin(x * 0.53 + 1.3 * np.sin(y * 0.31)) * np.sin(y * 0.47 + z * 0.29 + 0.7)
                          + 0.5 * np.sin((x + y) * 1.7 + z * 0.9) * np.sin(x * 1.1 - y * 1.3))
    v = np.clip(pe * manchas, 0, 1.1)
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.column_stack([np.repeat((v ** 2.2)[:, None], 3, 1), np.ones(len(v))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca
    return len(me.polygons)


_n_suj = 0
for ob in list(bpy.data.objects):
    if ob.type == "MESH" and ob.data.materials and ob.data.materials[0] and ob.data.materials[0].name in ("pedra", "pedra_adro") \
            and not ob.data.color_attributes:
        _n_suj += sujidade(ob)
MEDIDAS["sujidade_faces"] = _n_suj

(AQUI / "saida").mkdir(exist_ok=True)
np.savez(AQUI / "saida" / "perfis.npz", **PERFIS)
from kit import polyhaven  # noqa: E402
MEDIDAS["texturas_polyhaven"] = polyhaven.aplicar()  # madeira, ferro, telha, reboco e chão com fotos (21 dez. 2026)
MEDIDAS["texturas_foto"] = fontes_fotos()  # créditos da foto de pedra
(AQUI / "dados" / "medidas.json").write_text(json.dumps(_arred(MEDIDAS), ensure_ascii=False, indent=1))
print(json.dumps(_arred(MEDIDAS), ensure_ascii=False))

# ---------------------------------------------------------------- exportação

SAIDA.mkdir(parents=True, exist_ok=True)
(AQUI / "saida").mkdir(exist_ok=True)
glb = AQUI / "saida" / "penela-bruto.glb"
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

final = SAIDA / "penela.glb"
subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "draco", str(glb), str(final)], check=True)
# texturas JPEG -> WebP (pipeline/kit/webp.py), sem tocar na geometria Draco
subprocess.run([sys.executable, str(Path(__file__).resolve().parents[2] / "kit" / "webp.py"), str(final)], check=True)
print("GLB Draco:", final, round(final.stat().st_size / 1e3), "kB")
if "--blend" in sys.argv:
    bpy.ops.wm.save_as_mainfile(filepath=str(AQUI / "penela.blend"))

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
    ALVO = float(cota(0, 0))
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

    def vista(nome, azimute, elev, dist, lente=50, orto=None, res=(1200, 800), destino=None, alvo_z=None, alvo_xy=(0, 0)):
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
    vista("capa", 225, 33, 540, lente=50, res=(1280, 800), destino=SAIDA / "capa.jpg", alvo_z=ALVO - 34)
    if not so_capa:
        vista("topo", 180, 89.9, 400, orto=200, res=(1000, 1000))
        vista("norte", 0, 30, 330)
        vista("sul", 180, 30, 330)
        vista("nascente", 90, 30, 330)
        vista("poente", 270, 30, 330)
        vista("obliqua_foto1", 268, 38, 220, lente=50)
        vista("obliqua_foto2", 312, 32, 230, lente=50)
        vista("muro_poente", 262, 12, 120, lente=40)
        vista("igreja_fachada", 228, 14, 48, lente=35, alvo_xy=tuple(P(-30, 10)), alvo_z=float(cota(*P(-30, 10))) + 8)

    def camara(nome, pos, alvo_, lente=24, res=(1200, 900)):
        """Vista com a câmara num ponto dado (para repetir o enquadramento de uma fotografia)."""
        co.location = Vector(pos)
        co.rotation_euler = (Vector(alvo_) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
        cam.type = "PERSP"
        cam.lens = lente
        cam.clip_end = 5000
        sc.render.resolution_x, sc.render.resolution_y = res
        sc.render.filepath = str(pasta / f"{nome}.jpg")
        bpy.ops.render.render(write_still=True)
        print("vista", nome)

    if not so_capa:
        # as duas fotografias do Google Maps usadas para o chão: do castelejo para noroeste (igreja e pátio com o
        # trabuco) e da rampa calcetada para norte (torre quinária à direita)
        _c = castelejo.mean(0)
        _zc = MEDIDAS["castelejo"]["topo"][1] - ZREF + 1.7
        # (a fotografia "do castelejo" é afinal do alto da torre quinária, para norte: igreja ao fundo à esquerda)
        _tq = bpy.data.objects["Torre_Quinaria"]
        _vt = np.array([_tq.matrix_world @ v.co for v in _tq.data.vertices])
        _pt = (*_vt[:, :2].mean(0), float(_vt[:, 2].max()) + 1.7)
        camara("foto_torre_quinaria_n", _pt, (8.0, 0.0, _pt[2] - 22), lente=20)
        _z0 = float(cota(5.0, -66.0)) + 1.6
        camara("foto_rampa", (5.0, -66.0, _z0), (20.0, -45.0, _z0 + 2.0), lente=26)
