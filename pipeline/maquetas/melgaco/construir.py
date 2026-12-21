"""Constrói a maqueta 3D do Castelo de Melgaço e da muralha da vila (estado atual) em Blender e exporta-a para
public/maquetas/melgaco/melgaco.glb (glTF binário com Draco).

Corre com o módulo bpy (Blender 5.2) instalado em Python 3.13:
    pip install bpy==5.2.3 numpy scipy shapely pillow
    python pipeline/maquetas/melgaco/construir.py            # GLB
    python pipeline/maquetas/melgaco/construir.py --vistas   # GLB + capa + vistas de verificação

Dados (em dados/): lidar.npz e superficie.npz (lidar.py: LiDAR 2025 da DGT, folha 189572), muralhas.json
(tracar.py: estações medidas na cerca e na muralha da vila), orto.jpg (ortofoto.py: ortofotomapa 2021 da DGT),
fontes.json (recolher.py: plantas, ruas e elementos do OSM via Overture).

O que se modela, e de onde vem:
- a torre de menagem, rodada 26,7° (as faces olham a ENE, NNO, OSO e SSE), com a planta e as cotas do LiDAR e o
  coroamento das fotografias: parapeito saliente sobre uma cachorrada corrida com matacães, sete merlões de
  remate piramidal por face, telhado de quatro águas por dentro, porta alta em arco na face NNO com a escada
  metálica encostada, e as seteiras;
- a cerca oval do castelo, estação a estação (a cada grau): faces de dentro e de fora, adarve com os degraus,
  parapeito a norte, as escadas em V encostadas à face de dentro com a porta da traição ao pé de cada V, a
  torre pentagonal a sudeste, a plataforma do cunhal noroeste e a cisterna;
- a entrada a sul, aberta na cerca, e a barbacã em U com as duas arcadas no muro sul;
- a muralha da vila, do cunhal noroeste do castelo para poente e depois para sul, até à Porta de Baixo (arco de
  volta perfeita com duas arquivoltas, impostas e as mísulas dos matacães), e a Porta da Rua do Carvalho;
- as casas à volta em volumes simples de um só cinzento, as ruas, o relvado e as lajes de granito do recinto,
  e as árvores do LiDAR (nenhuma sobre o monumento).
Refeita com o sistema das maquetas (versão 1.0, volta 1, dez. 2026; refs/melgaco/condicoes.json): cachorrada de
quatro fiadas mais alta e parapeito de 1 m, merlões de 0,5 m de espessura com os de cunhal em L, seteiras e rasgo
vertical das fotos, portas da traição abertas, escada norte em V, barbacã com o muro das câmaras curvo e o matacão do
pano E da cerca.
Coordenadas da cena: x para este, y para norte (PT-TM06 menos a origem), z = altitude, em metros (1:1).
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
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # pipeline/, para o kit comum
from kit.geometria import normais, amostra, quad, arco_pts, _sd, _anc  # noqa: E402
from kit.texturas import ruido, fbm, textura_cubos, textura_relva, imagem  # noqa: E402
from kit.cena import cor_vertices, uv_mundo  # noqa: E402
from kit.fotos import textura_foto, fontes_fotos  # noqa: E402
from kit.silhares import textura_silhares, _fbm_periodico  # noqa: E402
from kit.materiais import MATS, material  # noqa: E402
from kit.arquitetura import aduelas, contorno_vao, parede, passagem, vao  # noqa: E402
from kit import chao, chao_blender  # noqa: E402
from kit import solo, telhas, arvores  # noqa: E402  (0.7: chão fino, telha de canudo e árvores com folhagem)
from kit.cena import Obra  # noqa: E402

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]
CFG = json.loads((RAIZ / "src" / "data" / "maquetas" / "melgaco.json").read_text())
F = json.loads((AQUI / "dados" / "fontes.json").read_text())
MUR = json.loads((AQUI / "dados" / "muralhas.json").read_text())
SAIDA = RAIZ / "public" / "maquetas" / "melgaco"
LID = np.load(AQUI / "dados" / "lidar.npz")
LP, LX0, LY0 = float(LID["passo"]), float(LID["x0"]), float(LID["y0"])
MDT = LID["mdt"] / 100.0 + float(LID["base"])
MDS = LID["mds"] / 100.0 + float(LID["base"])
CLS = LID["classe"]
SUPF = np.load(AQUI / "dados" / "superficie.npz")
SP, SX0, SY0 = float(SUPF["passo"]), float(SUPF["x0"]), float(SUPF["y0"])
SUP = SUPF["z"] / 100.0 + float(SUPF["base"])

# 1.0 (volta 1, condição G16): base redonda, como manda o Tiago (Almeida, 10 nov. 2026), em vez do retângulo de
# 158 × 86 m da 0.5. O disco tem o castelo, a muralha da vila e a Porta de Baixo dentro, e cabe na grelha do
# LiDAR e da ortofoto (x -140..60, y -80..60).
BASE_C, BASE_R = (-37.0, -9.0), 72.0
X0, X1, Y0, Y1 = BASE_C[0] - BASE_R, BASE_C[0] + BASE_R, BASE_C[1] - BASE_R, BASE_C[1] + BASE_R
DISCO = shapely.Point(*BASE_C).buffer(BASE_R, 128)
rng = np.random.default_rng(1170)


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


def cota(x, y):
    """Chão (MDT de 50 cm)."""
    return amostra(MDT, LX0, LY0, LP, x, y)


# MDT sem as cristas estreitas (abertura morfológica de 5,5 m): o chão junto à muralha da vila (ver construir_terreno)
MDT_AB = ndi.gaussian_filter(ndi.grey_opening(MDT, size=(11, 11)), 1.0)


def cota_ab(x, y):
    return amostra(MDT_AB, LX0, LY0, LP, x, y)


def superficie(x, y):
    """O ponto mais alto das classes solo, edifícios e muros (sem vegetação), em células de 25 cm."""
    return amostra(SUP, SX0, SY0, SP, x, y, ordem=0)


# ---------------------------------------------------------------- referencial da torre (medido no LiDAR)
# O retângulo mínimo dos pontos do topo dá as faces a 63,3° e 153,3° de azimute: u = ao longo do azimute 63,3°
# (ENE), v = azimute 333,3° (NNO). O centro da torre é a origem da cena.
ROT = math.radians(26.7)
EU = np.array([math.cos(ROT), math.sin(ROT)])
EV = np.array([-math.sin(ROT), math.cos(ROT)])
A = 4.40                 # meia largura do corpo da torre (8,8 m entre faces; o parapeito tem 9,6 m)
SAL = 0.40               # saliência do parapeito sobre a cachorrada (LiDAR: topo de 9,6 × 9,5 m)
CHAO_T = {"NNO": 191.1, "OSO": 190.3, "ENE": 190.5, "SSE": 190.2}  # chão junto a cada face (LiDAR)
Z_SOCO = 191.40          # topo do soco saliente (fotografia de baixo da face SSE)
# 1.0 (volta 1): a cachorrada sobe 0,55-0,65 m. Nas fotos 04, 09 e 23 o parapeito tem c. 1,0 m (e não 1,55) e as
# mísulas c. 1,05 m, de quatro fiadas boleadas; o pé das mísulas reprojetado na foto 09 com a câmara da V04 dá
# 206,6 m. O fundo do parapeito fica à cota do adarve de dentro (207,55).
Z_MISULA = 206.50        # pé da cachorrada (quatro fiadas de mísulas; fotos 09, 23)
N_FIADAS = 4             # fiadas de cada mísula (fotos 09 e 23: quatro, boleadas)
Z_PAR = 207.55           # fundo do parapeito saliente, por cima das mísulas
Z_AMEIA = 208.55         # soleira das ameias (LiDAR)
Z_ADARVE_T = 207.55      # chão do adarve da torre, por dentro do parapeito
Z_BEIRAL = 207.70        # beiral do telhado de quatro águas (LiDAR)
Z_CUME = 208.90          # cume do telhado (LiDAR)
ESP_PAR = 0.80           # espessura do parapeito (o telhado começa a 4,0 m do centro; LiDAR)


def W(u, v):
    """Ponto do referencial da torre (u, v) para a cena (x este, y norte)."""
    return EU * u + EV * v


# ---------------------------------------------------------------- ruído


# ---------------------------------------------------------------- malhas


class Malha:
    """Acumula vértices e faces (com material por face) para um objeto."""

    def __init__(self, mats):
        self.v, self.f, self.m = [], [], []
        self.mats = list(mats)

    def i(self, nome):
        return self.mats.index(nome)

    def face(self, pts, mat=0):
        if isinstance(mat, str):
            mat = self.i(mat)
        b = len(self.v)
        self.v.extend([tuple(map(float, p)) for p in pts])
        self.f.append(list(range(b, b + len(pts))))
        self.m.append(mat)

    def prisma(self, base, z0, z1, mat=0, topo=True, fundo=False, mat_topo=None):
        n = len(base)
        for i in range(n):
            a, b = base[i], base[(i + 1) % n]
            za0 = z0[i] if np.ndim(z0) else z0
            zb0 = z0[(i + 1) % n] if np.ndim(z0) else z0
            za1 = z1[i] if np.ndim(z1) else z1
            zb1 = z1[(i + 1) % n] if np.ndim(z1) else z1
            self.face([(a[0], a[1], za0), (b[0], b[1], zb0), (b[0], b[1], zb1), (a[0], a[1], za1)], mat)
        if topo:
            self.face([(p[0], p[1], z1[i] if np.ndim(z1) else z1) for i, p in enumerate(base)], mat if mat_topo is None else mat_topo)
        if fundo:
            self.face([(p[0], p[1], z0[i] if np.ndim(z0) else z0) for i, p in reversed(list(enumerate(base)))], mat)

    def caixa_uv(self, u0, u1, v0, v1, z0, z1, mat=0, topo=True, fundo=False):
        """Caixa alinhada com a torre (limites em u e v)."""
        q = [W(u0, v0), W(u1, v0), W(u1, v1), W(u0, v1)]
        self.prisma(q, z0, z1, mat, topo=topo, fundo=fundo)

    def caixa_face(self, f, s0, s1, d0, d1, z0, z1, mat=0, topo=True, fundo=False):
        """Caixa encostada a um plano f: de s0 a s1 ao longo, de d0 a d1 para fora."""
        q = [f.xy(s0, d0), f.xy(s1, d0), f.xy(s1, d1), f.xy(s0, d1)]
        self.prisma(q, z0, z1, mat, topo=topo, fundo=fundo)

    def piramide(self, base, z0, zp, mat=0):
        c = np.mean(base, 0)
        n = len(base)
        for i in range(n):
            a, b = base[i], base[(i + 1) % n]
            self.face([(a[0], a[1], z0), (b[0], b[1], z0), (c[0], c[1], zp)], mat)

    def cilindro(self, c, r, z0, z1, mat=0, k=12, topo=True, r1=None):
        r1 = r if r1 is None else r1
        a = np.linspace(0, 2 * math.pi, k, endpoint=False)
        b0 = [(c[0] + r * math.cos(t), c[1] + r * math.sin(t), z0) for t in a]
        b1 = [(c[0] + r1 * math.cos(t), c[1] + r1 * math.sin(t), z1) for t in a]
        for i in range(k):
            j = (i + 1) % k
            self.face([b0[i], b0[j], b1[j], b1[i]], mat)
        if topo and r1 > 0.01:
            self.face(b1, mat)

    def barra(self, p0, p1, r, mat=0, k=6):
        """Barra (tubo) de p0 a p1 (3D), de secção poligonal."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        ax = unit(p1 - p0)
        a1 = unit(np.cross(ax, [0, 0, 1] if abs(ax[2]) < 0.9 else [1, 0, 0]))
        a2 = np.cross(ax, a1)
        ang = np.linspace(0, 2 * math.pi, k, endpoint=False)
        c0 = [p0 + r * (math.cos(t) * a1 + math.sin(t) * a2) for t in ang]
        c1 = [p1 + r * (math.cos(t) * a1 + math.sin(t) * a2) for t in ang]
        for i in range(k):
            j = (i + 1) % k
            self.face([c0[i], c0[j], c1[j], c1[i]], mat)

    def objeto(self, nome, elemento, pai, uv=3.0, liso=False, vcor=None, recalc=True):
        me = bpy.data.meshes.new(nome)
        me.from_pydata(self.v, [], self.f)
        me.update()
        for m in self.mats:
            me.materials.append(MATS[m])
        me.polygons.foreach_set("material_index", self.m)
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.002)
        if recalc:
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(me)
        bm.free()
        if liso:
            me.shade_smooth()
        ob = bpy.data.objects.new(nome, me)
        bpy.context.scene.collection.objects.link(ob)
        if elemento:
            ob["elemento"] = elemento
        ob.parent = pai
        if uv:
            uv_mundo(ob, uv)
        if vcor is not None:
            cor_vertices(me, vcor)
        return ob


# ---------------------------------------------------------------- materiais e texturas


# ---------------------------------------------------------------- cena

for _ob in list(bpy.data.objects):  # a cena de arranque do bpy traz um cubo, uma luz e uma câmara
    bpy.data.objects.remove(_ob)
RAIZ_OB = bpy.data.objects.new("Castelo_Melgaco", None)
bpy.context.scene.collection.objects.link(RAIZ_OB)
RAIZ_OB["origem_lat"], RAIZ_OB["origem_lon"] = CFG["origem"]["lat"], CFG["origem"]["lon"]
RAIZ_OB["variante"] = CFG["variante"]
RAIZ_OB["versao"] = CFG["versao"]
GRUPOS = {}
# "Muralhas_grupo" é o que o visor enquadra ao abrir (com os elementos com placa); o terreno chama-se "Terreno"
for g in ["Terreno", "Torre", "Muralhas", "Muralha_vila", "Envolvente", "Vegetacao"]:
    e = bpy.data.objects.new(g + "_grupo", None)
    bpy.context.scene.collection.objects.link(e)
    e.parent = RAIZ_OB
    GRUPOS[g] = e

# Pedra: silhares desenhados um a um (kit.silhares, com o grão da foto de granito rock_01 da Poly Haven, CC0), em
# vez das fotos stone_brick_wall_001/old_stone_wall (revisão do perito, 13 nov.: a cerca saía em "seixos" e a torre
# fria e igual). Com uv=2.0 e escala=0.5 cada imagem cobre 4 m de parede.
# Paleta por pedra: a maioria cinzenta, umas douradas/ocre e algumas rosadas (fotos c29, m09, c42).
PAL_MELGACO = [((1.0, 1.0, 1.0), 0.62), ((1.025, 1.0, 0.95), 0.20), ((1.02, 0.99, 0.97), 0.10), ((0.98, 0.99, 1.01), 0.08)]
# torre: cantaria pseudo-isódoma, fiadas de 0,40–0,55 m e silhares de 0,7–1,2 m, juntas finas; o tom de cada face
# vem da patine (patine_torre: SSE e ENE douradas, NNO e OSO cinzento-escuras)
TEX, ALT = textura_silhares(n=1024, metros=4.0, fiada=(0.28, 0.35), comp=(0.5, 0.9), cor=(0.86, 0.80, 0.70), desvio=0.07,
                            paleta=PAL_MELGACO, junta_m=0.009, junta_cor=(0.40, 0.37, 0.33), liquen=0.12, oxido=0.06,
                            escorrencias=0.5, semente=21)
material("cantaria_torre", (1, 1, 1), 0.9, imagem("cantaria_torre", TEX), normal=imagem("cantaria_torre_n", normais(ALT, 4.0)),
         forca=0.8, escala=0.5, vcor=True)
# volta 2 (item 9 da revisão, L06): nas faces ao sol (SSE e ENE) o granito tem manchas grandes de líquen laranja
# (fotos 09 e 26: placas de 0,3-1 m, sobretudo a meia altura). A mesma cantaria (mesma semente, as fiadas casam nos
# cunhais), com manchas laranja por cima; a cor média continua a do M01, medida na vitrina.
_m = _fbm_periodico(1024, 77, base=6)
_a = np.clip((_m - np.quantile(_m, 0.80)) / 0.035, 0, 1)[..., None] * 0.55
_lum = (TEX @ np.array([0.2126, 0.7152, 0.0722]))[..., None]
TEX_SOL = np.clip(TEX * (1 - _a) + np.array([0.86, 0.56, 0.24]) * (0.55 + 0.6 * _lum) * _a, 0, 1)
material("cantaria_torre_sol", (1, 1, 1), 0.9, imagem("cantaria_torre_sol", TEX_SOL), normal=imagem("cantaria_torre_sol_n", normais(ALT, 4.0)),
         forca=0.8, escala=0.5, vcor=True)
# cerca e muralha: a mesma cantaria em fiadas regulares, por dentro e por fora (fotos c05, c10, "Muralhas de
# Melgaço (2)"): cinzento-claro ao sol (#b0b1aa), mais líquen branco e negro, juntas escuras
# volta 2 (item 5 da revisão, G14): o pano lia-se em grelha regular (repetição de 4 m e juntas a prumo). A imagem
# passa a cobrir 6 m (uv 2,0 × escala 1/3; o castillos usa 6-8 m por repetição), as fiadas ondulam e as juntas
# inclinam (irregular 0,07), juntas mais largas e escuras (fotos 30 e 32), tom por pedra a ±8 %; a cor sobe 2 %
# para a média ficar onde estava (M03).
TEX, ALT = textura_silhares(n=1536, metros=6.0, fiada=(0.32, 0.45), comp=(0.5, 1.1), cor=(0.625, 0.605, 0.574), desvio=0.08,
                            paleta=PAL_MELGACO, junta_m=0.015, junta_cor=(0.22, 0.21, 0.20), liquen=0.15, escorrencias=0.5,
                            irregular=0.07, semente=22)
material("muro", (1, 1, 1), 0.92, imagem("muro", TEX), normal=imagem("muro_n", normais(ALT, 6.0)), forca=1.0, escala=2.0 / 6.0, vcor=True)
TEX, ALT = textura_silhares(n=1024, metros=4.0, fiada=(0.45, 0.70), comp=(0.6, 1.1), cor=(0.64, 0.64, 0.60), desvio=0.10,
                            paleta=PAL_MELGACO, liquen=0.16, irregular=0.05, semente=23)
material("muro_topo", (1, 1, 1), 0.95, imagem("muro_topo", TEX), normal=imagem("muro_topo_n", normais(ALT, 4.0)), forca=1.0, escala=0.5, vcor=True)
# Porta de Baixo: cantaria de fiadas de c. 0,4 m, granito escuro com líquenes e musgo (#6e6861; fotos 409367ef, b1644ebe)
TEX, ALT = textura_silhares(n=1024, metros=4.0, fiada=(0.32, 0.40), comp=(0.6, 1.0), cor=(0.36, 0.345, 0.32), desvio=0.10,
                            paleta=PAL_MELGACO, liquen=0.08, escorrencias=0.4, semente=24)
material("cantaria_porta", (1, 1, 1), 0.9, imagem("cantaria_porta", TEX), normal=imagem("cantaria_porta_n", normais(ALT, 4.0)),
         forca=0.8, escala=0.5, vcor=True)
# volta 2 (item 2 da revisão, G12): passagem coberta da Porta de Baixo em sombra (foto 74: abóbada e paredes quase
# pretas); a mesma cantaria, muito escura, para se lerem as fiadas sem clarear o vão
TEX, ALT = textura_silhares(n=512, metros=4.0, fiada=(0.32, 0.40), comp=(0.6, 1.0), cor=(0.15, 0.143, 0.133), desvio=0.10,
                            paleta=PAL_MELGACO, junta_cor=(0.07, 0.065, 0.06), liquen=0.0, semente=26)
material("intradorso_pb", (1, 1, 1), 0.95, imagem("intradorso_pb", TEX), normal=imagem("intradorso_pb_n", normais(ALT, 4.0)),
         forca=0.6, escala=0.5)
material("cantaria_lisa", (0.63, 0.61, 0.56), 0.85)
material("intradorso", (0.34, 0.33, 0.31), 0.95)
material("sombra", (0.06, 0.055, 0.05), 1.0)
# folha da porta alta da torre: vermelho vivo (fotografia c38, "Melgaço Castle (12163275254)"; revisão do perito)
material("madeira", (0.64, 0.15, 0.16), 0.75)
material("madeira_postigo", (0.35, 0.23, 0.15), 0.8)  # folhas das portas da traição (#5a3a26, fotografias)
material("ferro", (0.16, 0.16, 0.17), 0.5)
# 0.7 (9 dez. 2026, pedido do Tiago sobre as telhas): telha de canudo com relevo do kit (kit/telhas.py, a de Guimarães)
# no lugar da foto plana roof_09, com a mesma cor média (#b06a4c, a que a roof_09 dava; L03: canudo vermelho); u ao
# longo do beirado e v a subir a água (telhas.uv_pendente), 3 m por imagem; cumeeiras de meia-cana nas tacaniças
telhas.material_telha("telha", (0.69, 0.415, 0.296), semente=11, liquen=0.06)
material("telha_cumeeira", (0.62, 0.38, 0.28), 0.8)
TEX, ALT = textura_cubos()
material("calcada", (1, 1, 1), 0.92, imagem("calcada", TEX), normal=imagem("calcada_n", normais(ALT, 1.5)), forca=0.5)
TEX, ALT = textura_relva()
material("relva", (1, 1, 1), 0.95, imagem("relva", TEX), normal=imagem("relva_n", normais(ALT, 1.0)), forca=0.4)
TEX, ALT = textura_foto("rock_01", n=512, metros=2.0, cor=(0.66, 0.65, 0.61), contraste=1.2, liquen=0.12, semente=25)
material("rocha", (1, 1, 1), 0.85, imagem("rocha", TEX), normal=imagem("rocha_n", normais(ALT, 2.0)), forca=0.6)
# chão por classes (chao.py -> dados/chao.json; kit/chao_blender.py): granito do Minho, mais cinzento do que o da Beira
# 0.8 (pedido do Tiago, 9 dez. 2026: «não consigo perceber as ruas nem os passeios. a pedra do chão»): os cubos
# das ruas passam ao cinzento do granito molhado de sombra da foto 57 (c. #57585a na foto, a meia-luz; na 0.7 eram
# quase brancos), as guias e os passeios ficam de lajes retangulares mais claras e quentes (fotos 57 e 68), para a
# rua se ler entre as guias
PALETA_CHAO = {
    # revisão (0.8): cubos de c. 13 cm (a textura de 4,8 m em vez de 4 m), guias cinzento-granito e não bege, o
    # terreiro e os passeios menos brancos
    "calcada": {"cor": (0.43, 0.425, 0.405), "metros": 4.8},
    "escadas": {"cor": (0.50, 0.49, 0.46), "metros": 4.8},
    "lajeado": {"cor": (0.565, 0.555, 0.525), "textura": "lajes_retas", "metros": 3.6},
    "guia": {"cor": (0.60, 0.59, 0.56), "textura": "guia", "metros": 3.6},
    "saibro": {"cor": (0.76, 0.71, 0.61)},
    "relva": {"cor": (0.44, 0.52, 0.30)},
    "erva": {"cor": (0.60, 0.58, 0.40)},
    "mato": {"cor": (0.30, 0.36, 0.21)},
    "rocha": {"cor": (0.60, 0.59, 0.55)},
}
material("asfalto", (0.33, 0.33, 0.34), 0.95)
# casas vizinhas: um só cinzento claro, sem cor nem textura, para o destaque ficar todo no castelo
material("cinza_viz", (0.74, 0.74, 0.73), 0.9)
material("base", (0.33, 0.26, 0.20), 0.95)
material("arvore", (1, 1, 1), 0.9, None, vcor=True)

MEDIDAS = {}


TOM_OSO = (0.072, 0.070, 0.074)


def patine_torre(co, nrm):
    """Tom de cada face: SSE e ENE douradas-ocre, NNO e OSO cinzento-escuras (condições M01 e M02). A cantaria escurece um pouco para o alto (líquenes) e junto ao chão."""
    z = co[:, 2]
    t = np.clip((z - 198.0) / 12.0, 0, 1) ** 1.3
    base = np.stack([1.0 - 0.10 * t, 1.0 - 0.07 * t, 1.0 - 0.09 * t], 1)
    pe = np.clip(1 - (z - 190.3) / 1.6, 0, 1)[:, None] * 0.15
    # quanto a face olha a sul/poente (SSE: -v; OSO: -u) contra norte/nascente
    du, dv = nrm[:, :2] @ EU, nrm[:, :2] @ EV
    # 1.0 (volta 1, M01/M02 congeladas): faces ao sol SSE e ENE ocre-douradas (#ba9d6f), NNO e OSO em cinzento-escuro
    # frio (#494746), medidas na vitrina; a 0.5 tinha a OSO dourada e a ENE cinzenta
    sol = np.clip(np.maximum(-dv, du), 0, 1)[:, None]
    # tom forte nas faces ao sol: o tone mapping AgX do visor tira saturação (revisão da cor, 15 nov.)
    tom = sol * np.array([1.0, 0.80, 0.47]) + (1 - sol) * np.array([0.27, 0.30, 0.40])
    # volta 2 (item 12 da revisão, G13): a face OSO, que na luz do visor apanha o sol de poente, ficava clara e azulada
    # na V07; com um albedo mais baixo e neutro a cor medida nela fica igual à da NNO na V02 (M02, em sombra)
    # (só no lado OSO da torre: as ombreiras viradas a OSO dos vãos das outras faces ficam como estavam)
    lado_oso = (co[:, :2] @ EU) < -A + 0.6
    oso = (np.clip(-du, 0, 1) * (1 - sol[:, 0]) * lado_oso)[:, None]
    tom = (1 - oso) * tom + oso * np.array(TOM_OSO)
    # faces horizontais e inclinadas (topos, capas, fundos das mísulas): tom intermédio, não o da face norte
    vert = (1 - np.abs(nrm[:, 2:3])) ** 2
    tom = vert * tom + (1 - vert) * np.array([0.62, 0.58, 0.52])
    return np.clip(base * tom * (1 - pe), 0, 1)


def patine_muro(co):
    """Os muros têm manchas grandes mais claras e mais escuras (pedra reposta e pedra velha, musgo) e são mais
    escuros ao pé."""
    x, y, z = co[:, 0], co[:, 1], co[:, 2]
    g = fbm(x + 500, y + 500 + z * 0.7, 7.0, 31)
    v = 0.88 + 0.24 * g
    pe = np.clip(1 - (z - cota(x, y)) / 1.4, 0, 1) * 0.12
    c = np.stack([v, v * (1.0 + 0.02 * (g - 0.5)), v * 0.99], 1)
    return np.clip(c * (1 - pe)[:, None], 0, 1)


# ---------------------------------------------------------------- planos e vãos

class Plano:
    """Plano vertical: o = ponto de origem (x, y), t = eixo ao longo, n = normal para fora (por omissão, à
    esquerda de t). p(s, d, z): s ao longo, d para fora (negativo = para dentro da parede)."""

    def __init__(self, o, t, n=None, meia=None):
        self.o = np.asarray(o, float)
        self.t = unit(t)
        self.n = unit(n) if n is not None else np.array([-self.t[1], self.t[0]])
        self.meia = meia

    def xy(self, s, d):
        return self.o + self.t * s + self.n * d

    def p(self, s, d, z):
        q = self.xy(s, d)
        return (q[0], q[1], z)


def face_torre(nuv, off):
    nuv = np.array(nuv, float)
    tuv = np.array([nuv[1], -nuv[0]])
    return Plano(W(*(nuv * off)), W(*tuv), W(*nuv), meia=A)


FACES = {"ENE": face_torre((1, 0), A), "NNO": face_torre((0, 1), A), "OSO": face_torre((-1, 0), A), "SSE": face_torre((0, -1), A)}


# ---------------------------------------------------------------- torre de menagem

MAT_T = ["cantaria_torre", "cantaria_lisa", "sombra", "madeira", "ferro", "telha", "cantaria_torre_sol"]

# vãos por face (s ao longo da face: na NNO s = u, na SSE s = -u, na OSO s = v, na ENE s = -v)
# NNO: a porta alta em arco de volta perfeita, ao cimo da escada metálica (patamar do LiDAR a 195,6 m, de u -1,3
# a 0,2; fotografia do recinto a olhar para SSE); por cima, uma fresta (estimativa).
PORTA_S, PORTA_W, PORTA_Z, PORTA_ALT = -0.55, 1.00, 195.75, 2.20
# 1.0 (volta 1, condição G05): sem a fresta por cima da porta (nenhuma foto a mostra); na NNO uma seteira 2,4 m à
# esquerda da porta, vista de fora, quase à altura da soleira (foto 01, a 82 px/m); na SSE o rasgo vertical
# contínuo e uma seteira à esquerda dele (foto 09, reprojetados no plano da face com a câmara da V04: rasgo em
# s = -0,85 de 197,4 a 206,6 m, seteira em s = -0,33 de 201,5 a 202,4 m); na ENE e na OSO uma seteira a c. 2/3
# da altura.
RASGO_SSE = (-0.85, 0.07, 197.40, Z_MISULA - 0.05)   # s, largura, de, até
VAOS = {
    "NNO": [(PORTA_S - PORTA_W / 2, PORTA_S + PORTA_W / 2, PORTA_Z, PORTA_Z + PORTA_ALT, True),
            (1.80, 1.90, 195.95, 196.75, False)],
    "SSE": [(-0.38, -0.28, 201.50, 202.40, False),
            (RASGO_SSE[0] - RASGO_SSE[1] / 2, RASGO_SSE[0] + RASGO_SSE[1] / 2, RASGO_SSE[2], RASGO_SSE[3], False)],
    "OSO": [(-0.05, 0.05, 202.10, 203.00, False)],
    "ENE": [(-0.05, 0.05, 202.10, 203.00, False)],
}
# merlões: sete por face, contando os dos cunhais (revisão do perito, contados nas fotos c29, m09, m02, m03 e c42):
# os dos cunhais com 0,95 m por face, em L, e c. 0,3 m mais altos; cinco intermédios de 0,75 m com seis ameias
# de c. 0,66 m (9,6 m de parapeito).
# 1.0 (volta 1, forma): na foto 23 (V05, a 112 px/m no parapeito) os intermédios têm c. 0,85 m de largo, um corpo
# baixo (c. 0,3 m, uma fiada) e o remate em pirâmide alto e em bico; os de cunhal são uma peça só em L, sem corpo
# à vista, com a pirâmide mais alta a nascer quase do parapeito e o bico perto do canto.
MERLOES = [(c - 0.425, c + 0.425) for c in np.arange(-2, 3) * 1.408]
ESP_MERLAO = 0.50
L_BRACO, L_ESP = 0.95, ESP_MERLAO
# pontas: na V04 e na V05 (câmaras afinadas) as de 210,05/210,30 passavam c. 0,4 m acima da foto; ficam no
# limite de baixo da tolerância da condição G01 (210,05 ± 0,4), com corpo de 0,4 m e pirâmide de 0,75 m
# volta 2 (item 11 da revisão, G02/L02): pirâmides 15 % mais altas e de ponta mais aguda (fotos 23 e 07): 0,75 →
# 0,86 m nos intermédios e 1,00 → 1,15 m nos cunhais; as pontas ficam em 209,81 e 210,10 (210,05 ± 0,4)
Z_MERLAO, Z_PONTA = 208.95, 208.95 + 0.75 * 1.15     # intermédios
Z_MERLAO_C, Z_PONTA_C = 208.95, 208.95 + 1.00 * 1.15  # cunhais, mais altos
# mísulas: dez por face entre os cunhais, a c. 0,8 m de entre-eixo, mais a do cunhal (mesmas fotos)
MISULAS = np.linspace(-3.60, 3.60, 10)


def torre():
    m = Malha(MAT_T)
    mc = Malha(MAT_T)  # coroamento (mísulas, matacães, parapeito, merlões): elemento próprio no visor
    mp = Malha(MAT_T)  # porta
    zb = 189.4
    R = A + SAL
    # piso interior escondido à altura das seteiras da OSO e da ENE (o fundo escuro delas ficava "a flutuar" no
    # oco da torre para as comprovações técnicas)
    m.caixa_uv(-A + 0.6, A - 0.6, -A + 0.6, A - 0.6, 201.90, 202.05, "cantaria_lisa")
    # e quatro pilares escondidos que o assentam no chão da torre (sem eles o piso ficava "a flutuar"; a torre é oca
    # e fechada, nada disto se vê de fora)
    for sx in (-1, 1):
        for sy in (-1, 1):
            cx, cy = sx * (A - 0.75), sy * (A - 0.75)
            m.caixa_uv(cx - 0.15, cx + 0.15, cy - 0.15, cy + 0.15, Z_SOCO, 201.90, "cantaria_lisa")
    # soco saliente junto ao chão (fotografia de baixo: c. 1 m acima do chão a SSE)
    m.caixa_uv(-A - 0.12, A + 0.12, -A - 0.12, A + 0.12, zb, Z_SOCO, "cantaria_torre")
    m.caixa_uv(-A - 0.12, A + 0.12, -A - 0.12, A + 0.12, Z_SOCO - 0.06, Z_SOCO, "cantaria_lisa", topo=False)
    for nome, f in FACES.items():
        # volta 2 (item 9, L06): as faces ao sol com o líquen laranja
        parede(m, f, -A, A, Z_SOCO, Z_PAR, VAOS[nome], "cantaria_torre_sol" if nome in ("SSE", "ENE") else "cantaria_torre")
        for sa, sb, za, zb_, arco in VAOS[nome]:
            w = sb - sa
            sc = (sa + sb) / 2
            if arco:
                vao(mp, f, sc, w, za, zb_, 0.55, True, "cantaria_torre", "madeira")
                aduelas(mp, f, sc, w, za, zb_, 0.34, 0.03, n=11)
                mp.caixa_face(f, sa - 0.2, sb + 0.2, -0.02, 0.10, za - 0.12, za, "cantaria_lisa")
            else:
                vao(m, f, sc, w, za, zb_, 0.7, False, "cantaria_torre", "sombra")  # seteira: só a fresta escura
        # parapeito saliente: face de fora (de cunhal a cunhal), fundo com os matacães, face de dentro e soleira
        quad(mc, f, -R, R, Z_PAR, Z_AMEIA, d=SAL, mat="cantaria_torre")
        quad(mc, f, R - ESP_PAR, -(R - ESP_PAR), Z_ADARVE_T, Z_AMEIA, d=SAL - ESP_PAR, mat="cantaria_torre")
        mc.face([f.p(-R, SAL, Z_AMEIA), f.p(R, SAL, Z_AMEIA), f.p(R - ESP_PAR, SAL - ESP_PAR, Z_AMEIA),
                 f.p(-(R - ESP_PAR), SAL - ESP_PAR, Z_AMEIA)], "cantaria_torre")
        # fundo do parapeito entre a face e a saliência: laje de pedra por baixo, com os matacães como fendas
        # junto ao pano (0,18 m) entre as mísulas, recuadas para cima com o fundo escuro; a face de fora do
        # parapeito é contínua por cima (fotos 23 e 02: de baixo só se vê a fenda, nunca um buraco na fachada)
        ms = list(MISULAS)
        bordas = [-A] + [x for s_ in ms for x in (s_ - 0.18, s_ + 0.18)] + [A]
        FENDA, FUNDO = 0.18, 0.30
        for i in range(0, len(bordas) - 1):
            a_, b_ = bordas[i], bordas[i + 1]
            if i % 2 == 0:
                mc.face([f.p(a_, FENDA, Z_PAR), f.p(b_, FENDA, Z_PAR), f.p(b_, SAL, Z_PAR), f.p(a_, SAL, Z_PAR)], "cantaria_torre")
                zf = Z_PAR + FUNDO
                # paredes da fenda (pedra) e o fundo (sombra), viradas para baixo/para dentro da fenda
                mc.face([f.p(a_, FENDA, Z_PAR), f.p(a_, FENDA, zf), f.p(b_, FENDA, zf), f.p(b_, FENDA, Z_PAR)], "cantaria_torre")
                mc.face([f.p(a_, 0.0, Z_PAR), f.p(a_, 0.0, zf), f.p(a_, FENDA, zf), f.p(a_, FENDA, Z_PAR)], "cantaria_torre")
                mc.face([f.p(b_, FENDA, Z_PAR), f.p(b_, FENDA, zf), f.p(b_, 0.0, zf), f.p(b_, 0.0, Z_PAR)], "cantaria_torre")
                mc.face([f.p(a_, 0.0, zf), f.p(b_, 0.0, zf), f.p(b_, FENDA, zf), f.p(a_, FENDA, zf)], "sombra")
            else:
                mc.face([f.p(a_, 0.0, Z_PAR), f.p(b_, 0.0, Z_PAR), f.p(b_, SAL, Z_PAR), f.p(a_, SAL, Z_PAR)], "cantaria_torre")
        # um friso de pedra (a laje do parapeito) à frente dos matacães
        mc.caixa_face(f, -R, R, SAL - 0.02, SAL + 0.03, Z_PAR - 0.02, Z_PAR + 0.16, "cantaria_lisa")
        # mísulas: três fiadas, cada uma mais saliente, de frente arredondada
        for s_ in ms:
            misula(mc, f, s_)
        # merlões do meio, com remate piramidal
        for a_, b_ in MERLOES:
            merlao(mc, f, a_, b_, SAL, SAL - ESP_MERLAO)
    # cunhais: mísula de canto (em diagonal), fundo do parapeito e merlão do cunhal (0,95 × 0,95 m)
    for su in (-1, 1):
        for sv in (-1, 1):
            alt_f = (Z_PAR - Z_MISULA) / N_FIADAS
            for k in range(N_FIADAS):
                z0, z1 = Z_MISULA + alt_f * k + 0.01, Z_MISULA + alt_f * (k + 1) - 0.01
                s = 0.12 + (SAL - 0.12) * k / (N_FIADAS - 1)
                mc.caixa_uv(*sorted((su * (A - 0.25), su * (A + s))), *sorted((sv * (A - 0.25), sv * (A + s))), z0, z1, "cantaria_torre", fundo=True)
            mc.caixa_uv(*sorted((su * A, su * R)), *sorted((sv * A, sv * R)), Z_PAR - 0.01, Z_PAR + 0.01, "cantaria_torre", fundo=True)
            merlao_cunhal(mc, su, sv, R)
    # adarve e telhado de quatro águas por dentro do parapeito (LiDAR: beiral 207,7, cume 208,9)
    ri = R - ESP_PAR
    m.caixa_uv(-ri, ri, -ri, ri, Z_ADARVE_T - 0.2, Z_ADARVE_T, "cantaria_lisa", topo=True)
    q = [W(-ri + 0.05, -ri + 0.05), W(ri - 0.05, -ri + 0.05), W(ri - 0.05, ri - 0.05), W(-ri + 0.05, ri - 0.05)]
    m.prisma(q, Z_ADARVE_T, Z_BEIRAL, "cantaria_torre", topo=False)
    m.piramide(q, Z_BEIRAL, Z_CUME, "telha")
    ob_t = m.objeto("torre", "torre", GRUPOS["Torre"], uv=2.0, vcor=patine_torre)
    telhas.uv_pendente(ob_t, ("telha",), prefixo=False)
    # cumeeiras: uma fiada de meia-cana em cada tacaniça, do canto do beiral ao vértice (drone 05)
    mk = Malha(["telha_cumeeira"])
    topo = (0.0, 0.0, Z_CUME)
    for c_ in q:
        a_ = np.array([c_[0], c_[1], Z_BEIRAL])
        for f_ in telhas.cumeeira(a_, a_ + (np.array(topo) - a_) * 0.97, r=0.11):
            mk.face(f_, 0)
    mk.objeto("torre_cumeeiras", "torre", GRUPOS["Torre"], uv=None, recalc=False)
    mc.objeto("coroamento", "coroamento", GRUPOS["Torre"], uv=2.0, vcor=patine_torre)
    mp.objeto("porta_torre", "porta_torre", GRUPOS["Torre"], uv=2.0, vcor=patine_torre)


def merlao_cunhal(m, su, sv, R):
    """Merlão de cunhal em L, de uma peça: corpo baixo em L (dois braços de L_BRACO ao longo das faces, L_ESP de
    espessura) e um remate piramidal único sobre o L, com o bico sobre o quadrado do canto, mais alto que os
    intermédios (foto 23: o bico fica perto do canto)."""
    e, b = L_ESP, L_BRACO
    uv = [(R, R), (R - b, R), (R - b, R - e), (R - e, R - e), (R - e, R - b), (R, R - b)]
    q = [W(su * u, sv * v) for u, v in uv]
    if su * sv < 0:
        q = q[::-1]
    m.prisma(q, Z_AMEIA, Z_MERLAO_C, "cantaria_torre", topo=False)
    c = W(su * (R - e / 2), sv * (R - e / 2))
    for i in range(len(q)):
        a, bb = q[i], q[(i + 1) % len(q)]
        m.face([(a[0], a[1], Z_MERLAO_C), (bb[0], bb[1], Z_MERLAO_C), (c[0], c[1], Z_PONTA_C)], "cantaria_torre")


def misula(m, f, s, larg=0.36):
    """Mísula de quatro fiadas por baixo do parapeito, cada uma mais saliente que a de baixo (0,13 a 0,40 m; fotos
    09 e 23), de frente reta e cantos chanfrados."""
    alt = (Z_PAR - Z_MISULA) / N_FIADAS
    for k in range(N_FIADAS):
        z0, z1 = Z_MISULA + alt * k + 0.01, Z_MISULA + alt * (k + 1) - 0.01
        sal = 0.13 + (SAL - 0.13) * k / (N_FIADAS - 1)
        # 1.0 (volta 1, item 4 do ponto de controlo): frente reta com os cantos só chanfrados (foto 23: blocos
        # retangulares sobrepostos, não boleados)
        ch = 0.035
        pts = [f.xy(s - larg / 2, -0.02), f.xy(s - larg / 2, sal - ch), f.xy(s - larg / 2 + ch, sal),
               f.xy(s + larg / 2 - ch, sal), f.xy(s + larg / 2, sal - ch), f.xy(s + larg / 2, -0.02)]
        m.prisma(pts, z0, z1, "cantaria_torre", fundo=True)


def merlao(m, f, sa, sb, d_fora, d_dentro):
    q = [f.xy(sa, d_fora), f.xy(sb, d_fora), f.xy(sb, d_dentro), f.xy(sa, d_dentro)]
    m.prisma(q, Z_AMEIA, Z_MERLAO, "cantaria_torre", topo=False)
    m.piramide(q, Z_MERLAO, Z_PONTA, "cantaria_torre")


def escada_metalica():
    """Escada metálica moderna encostada à face NNO (LiDAR: sobe de u 5,3, a 191,5 m, até ao patamar de u 0,2 a
    -1,35, a 195,65 m; fotografia do recinto): degraus de chapa entre duas vigas, guarda do lado de fora e no
    patamar, prumos por baixo do patamar."""
    m = Malha(["ferro"])
    f = FACES["NNO"]
    s_pe, s_top, s_fim = 5.35, 0.25, -1.40
    z_pe, z_top = 191.25, 195.65
    d0, d1 = 0.06, 0.92
    n = 22
    run = (s_pe - s_top) / n
    rise = (z_top - z_pe) / n
    for i in range(n):
        s_a = s_pe - run * (i + 1)
        z = z_pe + rise * (i + 1)
        m.caixa_face(f, s_a, s_a + run + 0.02, d0 + 0.03, d1 - 0.03, z - 0.035, z, 0)
    # vigas laterais inclinadas
    for d_ in (d0, d1):
        for dd in (0.0, 0.012):
            # o pé da viga assenta no chão (a viga acabava 0,4-0,7 m acima dele e ficava a flutuar)
            z_ch = cota(*f.xy(s_pe + 0.1, d_)) - 0.05
            m.face([f.p(s_pe + 0.1, d_ + dd, z_ch), f.p(s_top, d_ + dd, z_top - 0.3), f.p(s_top, d_ + dd, z_top + 0.02),
                    f.p(s_pe + 0.1, d_ + dd, z_pe + 0.02)], 0)
    # patamar
    m.caixa_face(f, s_fim, s_top, 0.0, d1, z_top - 0.06, z_top, 0)
    # 1.0 (volta 1, item 4 do ponto de controlo): na foto 02 o patamar não tem prumos até ao chão nem a escada um
    # prumo a meio; o patamar está preso ao pano por duas mãos-francesas (escoras inclinadas) e uma viga
    for s_ in (s_fim + 0.10, s_top - 0.10):
        m.barra(f.p(s_, 0.0, z_top - 0.95), f.p(s_, d1 - 0.08, z_top - 0.07), 0.03, 0)
        m.caixa_face(f, s_ - 0.05, s_ + 0.05, -0.02, 0.06, z_top - 1.05, z_top - 0.85, 0)
    m.caixa_face(f, s_fim, s_top, d1 - 0.10, d1, z_top - 0.18, z_top - 0.06, 0)
    # guarda de fora: prumos, corrimão e travessa a meia altura, ao longo da escada e do patamar
    pts = [(s_pe, z_pe), (s_top, z_top), (s_fim, z_top)]
    for (sa, za), (sb, zb) in zip(pts[:-1], pts[1:]):
        L = abs(sb - sa)
        k = max(1, int(round(L / 1.1)))
        for j in range(k + 1):
            s_ = sa + (sb - sa) * j / k
            z_ = za + (zb - za) * j / k
            m.barra(f.p(s_, d1, z_), f.p(s_, d1, z_ + 1.0), 0.02, 0, k=5)
        for h in (0.5, 1.0):
            m.barra(f.p(sa, d1, za + h), f.p(sb, d1, zb + h), 0.022, 0, k=5)
    # guarda na ponta do patamar (contra a face) e corrimão encostado à parede
    m.barra(f.p(s_fim, d1, z_top + 1.0), f.p(s_fim, 0.05, z_top + 1.0), 0.022, 0, k=5)
    m.barra(f.p(s_fim, 0.05, z_top), f.p(s_fim, 0.05, z_top + 1.0), 0.02, 0, k=5)
    m.barra(f.p(s_pe, 0.08, z_pe + 0.95), f.p(s_top, 0.08, z_top + 0.95), 0.02, 0, k=5)
    # o corrimão da parede preso ao pano por braçadeiras e assente num prumo ao pé (não fica a flutuar)
    for j in range(5):
        s_ = s_pe + (s_top - s_pe) * (j + 0.5) / 5
        z_ = z_pe + (z_top - z_pe) * (j + 0.5) / 5 + 0.95
        m.barra(f.p(s_, -0.03, z_), f.p(s_, 0.08, z_), 0.015, 0, k=4)
    # pilaretes de chapa no pé da escada, do chão ao corrimão, onde os corrimãos e as travessas começam
    for d_, zt_ in ((d1, z_pe + 1.06), (0.08, z_pe + 1.0)):
        m.caixa_face(f, s_pe - 0.05, s_pe + 0.05, d_ - 0.05, d_ + 0.05, cota(*f.xy(s_pe, d_)) - 0.05, zt_, 0)
    m.objeto("escada_metalica", "porta_torre", GRUPOS["Torre"], uv=None)


# ---------------------------------------------------------------- cerca do castelo

CENTRO = np.array([-0.56, -1.09])  # centro aproximado do recinto (tracar.py)


def _circ_interp(az, vals):
    """Preenche os None por interpolação circular e reamostra a cada grau."""
    a = np.asarray(az, float)
    v = np.array([np.nan if x is None else x for x in vals], float)
    ok = ~np.isnan(v)
    aa = np.concatenate([a[ok] - 360, a[ok], a[ok] + 360])
    vv = np.concatenate([v[ok], v[ok], v[ok]])
    return np.interp(np.arange(0, 360, 1.0), aa, vv)


def _circ_med(v, k):
    return ndi.median_filter(v, size=k, mode="wrap")


def _circ_suave(v, s):
    return ndi.gaussian_filter1d(v, s, mode="wrap")


def estacoes_cerca():
    est = MUR["cerca"]
    az = [i * 2.0 for i in range(len(est))]
    get = lambda k: [None if e is None else e[k] for e in est]  # noqa: E731
    rin = _circ_interp(az, get("rin"))
    rout = _circ_interp(az, get("rout"))
    # nas escadas em V o traçado mede os degraus em vez do adarve: tiram-se essas estações (LiDAR: degraus de
    # 191 a 195,5 m numa faixa de c. 1 m encostada à face de dentro)
    escada = [(38.5, 47.5), (55.5, 70.5), (336.5, 343.5), (349.5, 357.5)]
    adv = [None if (v is None or any(a0 < a_ < a1 for a0, a1 in escada)) else v for a_, v in zip(az, get("adarve"))]
    adarve = _circ_interp(az, adv)
    parap = _circ_interp(az, get("parapeito"))
    # espessura: limitada a 2,1–3,1 m (onde a torre SE, a plataforma NO e a barbacã se colam ao muro, o traçado
    # dá espessuras falsas)
    esp = _circ_med(np.clip(rout - rin, 2.1, 3.1), 9)
    rin = _circ_suave(_circ_med(rin, 5), 1.2)
    esp = _circ_suave(esp, 1.5)
    # adarve: a mediana tira as escadas em V encostadas à face de dentro (que contaminam az 42, 60, 66, 342, 354)
    adarve = _circ_med(adarve, 5)
    ap = np.clip(_circ_med(parap - adarve, 9), 0, None)
    graus = np.arange(360)
    ap[(graus > 30) & (graus < 330)] = 0.0  # parapeito só a norte (az 354–0 no LiDAR; prolonga-se um pouco)
    ap = np.where(ap > 0.25, np.maximum(ap, 0.55), 0.0)
    ap = _circ_suave(ap, 2.0)
    ap[ap < 0.08] = 0.0
    rout = rin + esp
    # volta 2 (item 1 da revisão, G09): entre 178° e 198° o traçado seguia as faces do pátio da barbacã e fazia
    # entrar a cerca no pátio em S, como uma lâmina que tapava a câmara poente na V10. Ali a cerca passa reta (por
    # interpolação entre as estações de 178° e 198°, no raio e na cota do adarve), como na m05 e na foto 48.
    a0_, a1_ = 178, 198
    for v_ in (rin, rout, adarve):
        v_[a0_ + 1:a1_] = v_[a0_] + (v_[a1_] - v_[a0_]) * (graus[a0_ + 1:a1_] - a0_) / (a1_ - a0_)
    # volta 2 (item 4 da revisão, G06/G08): as faces de dentro e de fora tinham cantos vivos de 5 a 17° entre troços
    # (V06, V02, V01), herdados das estações medidas. Alisam-se só os vértices onde a viragem passa de 4,5°, até
    # nenhum passar (cordas de 0,47-0,53 m, um grau): o raio médio, os diâmetros e as cotas não mudam (mudança média
    # 3 cm). Entre 176° e 200° (a cerca reta da barbacã, item 1) nada muda.
    fixo = (graus >= 176) & (graus <= 200)
    rin = _alisar_cantos(rin, fixo)
    rout = np.maximum(_alisar_cantos(rout, fixo), rin + 2.1)
    return graus.astype(float), rin, rout, adarve, ap


def _viragem(r):
    """Ângulo (graus) entre o troço que chega a cada estação e o que sai dela, no traçado polar r(az)."""
    a = np.radians(np.arange(len(r)))
    P = np.stack([r * np.sin(a), r * np.cos(a)], 1)
    t = np.roll(P, -1, 0) - P
    h = np.degrees(np.arctan2(t[:, 1], t[:, 0]))
    return np.abs((h - np.roll(h, 1) + 180) % 360 - 180)


def _alisar_cantos(r, fixo, lim=4.5):
    r = r.copy()
    for _ in range(3000):
        v = (_viragem(r) > lim) & ~fixo
        if not v.any():
            break
        w = (v | np.roll(v, 1) | np.roll(v, -1)) & ~fixo
        r[w] += 0.5 * ((np.roll(r, 1) + np.roll(r, -1)) / 2 - r)[w]
    return r


AZ_C, RIN_C, ROUT_C, ADARVE_C, PARAP_C = estacoes_cerca()


def pt_cerca(az, r):
    a = math.radians(az)
    return CENTRO + r * np.array([math.sin(a), math.cos(a)])


def rin_az(az):
    return float(np.interp(az % 360, np.append(AZ_C, 360), np.append(RIN_C, RIN_C[0])))


def rout_az(az):
    return float(np.interp(az % 360, np.append(AZ_C, 360), np.append(ROUT_C, ROUT_C[0])))


def adarve_az(az):
    return float(np.interp(az % 360, np.append(AZ_C, 360), np.append(ADARVE_C, ADARVE_C[0])))


# cortes na cerca: a entrada a sul (passagem aberta, LiDAR) e as duas portas da traição ao pé das escadas em V
# volta 2 (item 1, G09): com a cerca reta, a entrada abre-se entre x -2,4 e -4,8 m (m05: blocos da cerca de um e
# outro lado do carreiro, de 2,4 m), à frente do pátio da barbacã
ENTRADA = (184.0, 189.5)
# Porta da traição norte: 4-5 m a nascente da cisterna, ao nível do pátio, e não atrás dela (Commons "Castle of
# Melgaco 09": a escada desce da esquerda para a direita até à cisterna e a porta fica à direita, separada;
# revisão do perito, 13 nov. 2026). Antes estava a 346,5°, tapada pela cisterna.
POSTIGOS = {"ne": (53.5, 50.8, 56.2), "n": (3.6, 1.4, 5.8)}
# vão (largura, altura ao fecho), aduelas da face de dentro e folha de madeira: recuo a partir da face de dentro e
# abertura em graus (a norte aberta para fora, encostada à parede da passagem; a nordeste fechada)
# 1.0 (volta 1, condição G07): as duas abertas, com a folha encostada à parede da passagem
POSTIGO_VAO = {"ne": (1.20, 2.30, 13, 0.4, 90), "n": (1.20, 2.10, 12, 0.3, 90)}


def cerca():
    m = Malha(["muro", "muro_topo", "intradorso", "calcada", "sombra"])
    cortes = [ENTRADA] + [(a, b) for _, a, b in POSTIGOS.values()]

    def cortado(a):
        return any(c0 < a < c1 for c0, c1 in cortes)

    passo = 1.0
    segs = []
    a = 0.0
    while a < 360 - 1e-6:
        b = a + passo
        # quebra nos limites dos cortes
        for c0, c1 in cortes:
            for c in (c0, c1):
                if a < c < b:
                    b = c
        segs.append((a, b))
        a = b
    for a, b in segs:
        am = (a + b) / 2
        if cortado(am):
            continue
        z_top = adarve_az(am)       # topo plano em cada segmento: as escadas do adarve ficam em degraus
        ri0, ri1 = rin_az(a), rin_az(b)
        ro0, ro1 = rout_az(a), rout_az(b)
        pi0, pi1 = pt_cerca(a, ri0), pt_cerca(b, ri1)
        po0, po1 = pt_cerca(a, ro0), pt_cerca(b, ro1)
        zi = min(cota(*pt_cerca(am, (ri0 + ri1) / 2 - 1.0)), cota(*pt_cerca(am, (ri0 + ri1) / 2 - 0.3))) - 0.4
        zo = min(cota(*pt_cerca(am, (ro0 + ro1) / 2 + 1.0)), cota(*pt_cerca(am, (ro0 + ro1) / 2 + 0.3))) - 0.4
        ap = float(np.interp(am, np.append(AZ_C, 360), np.append(PARAP_C, PARAP_C[0])))
        # face de dentro e de fora
        m.face([(*pi1, zi), (*pi0, zi), (*pi0, z_top), (*pi1, z_top)], "muro")
        z_po = z_top + ap
        m.face([(*po0, zo), (*po1, zo), (*po1, z_po), (*po0, z_po)], "muro")
        if ap > 0:
            # parapeito de 0,6 m de espessura do lado de fora
            pp0, pp1 = pt_cerca(a, ro0 - 0.6), pt_cerca(b, ro1 - 0.6)
            m.face([(*pi0, z_top), (*pi1, z_top), (*pp1, z_top), (*pp0, z_top)], "muro_topo")
            m.face([(*pp0, z_top), (*pp1, z_top), (*pp1, z_po), (*pp0, z_po)], "muro")
            m.face([(*pp0, z_po), (*pp1, z_po), (*po1, z_po), (*po0, z_po)], "muro_topo")
        else:
            m.face([(*pi0, z_top), (*pi1, z_top), (*po1, z_top), (*po0, z_top)], "muro_topo")
        # espelhos dos degraus (e as faces dos cortes): fecham o segmento nas duas pontas
        for az_, pi_, po_, ri_ in ((a, pi0, po0, ri0), (b, pi1, po1, ri1)):
            viz = am - passo if az_ == a else am + passo
            z_viz = -1e9 if cortado(viz % 360) else adarve_az(viz)
            if z_viz < z_top + ap - 0.02:
                zb_ = max(z_viz, min(zi, zo)) if z_viz > -1e8 else min(zi, zo)
                m.face([(*pi_, zb_), (*po_, zb_), (*po_, z_top + (ap if ap > 0 else 0)), (*pi_, z_top)], "muro")
    buracos_andaime(m)
    m.objeto("cerca", "cerca", GRUPOS["Muralhas"], uv=2.0, vcor=patine_muro)


# volta 2 (item 8 da revisão, L05): buracos de andaime de c. 0,2 × 0,2 m no pano de dentro (fotos 30, 32 e 36: uma
# fiada a meia altura e, em troços, outra c. 1,2 m acima, a c. 4 m uns dos outros), também entre as escadas em V
# (fotos 30 e 32). Fora dos degraus, dos postigos, da entrada e da barbacã. Cada buraco é uma caixa
# escura de 2 cm encostada ao pano (o pano não se fura).
BURACOS_AZ = [a_ for a_ in np.arange(0.5, 360.0, 9.0) if not 172.0 < a_ < 206.0]


def _degrau_em(az, z, folga=0.45):
    """Se a altura z, no azimute az, cai em cima de um lanço das escadas em V (pé, topo e cotas como em escadas())."""
    for _, pe, a_esq, a_dir in ESCADAS_V:
        for topo_az in (a_esq, a_dir):
            a_ini = pe + np.sign(topo_az - pe) * 2.6
            lo, hi = sorted((a_ini, topo_az))
            if lo - 0.8 <= az <= hi + 0.8:
                z0, z1 = cota(*pt_cerca(pe, rin_az(pe) - 1.5)), adarve_az(topo_az)
                zs = z0 + (z1 - z0) * float(np.clip((az - a_ini) / (topo_az - a_ini), 0, 1))
                if zs - 0.6 - folga < z < zs + folga + 0.35:
                    return True
    return False


def buracos_andaime(m):
    n = 0
    for k, az in enumerate(BURACOS_AZ):
        a, b = math.floor(az), math.floor(az) + 1
        pa, pb = pt_cerca(a, rin_az(a)), pt_cerca(b, rin_az(b))
        t = unit(pb - pa)
        nrm = np.array([-t[1], t[0]])
        if np.dot(nrm, CENTRO - pa) < 0:
            nrm = -nrm                                   # para dentro do recinto
        c = (pa + pb) / 2
        chao = cota(*(c + nrm * 1.0))
        zt = adarve_az(az)
        if any(c0 - 0.5 < az < c1 + 0.5 for _, c0, c1 in POSTIGOS.values()):
            continue
        alturas = [(chao + zt) / 2] + ([(chao + zt) / 2 + 1.2] if k % 3 == 1 and zt - chao > 3.6 else [])
        for zc in alturas:
            if _degrau_em(az, zc):
                continue
            q = [c - t * 0.1, c + t * 0.1, c + t * 0.1 + nrm * 0.02, c - t * 0.1 + nrm * 0.02]
            m.prisma(q, zc - 0.1, zc + 0.1, "sombra", fundo=True)
            n += 1
    MEDIDAS["buracos_andaime"] = n


def postigos():
    """Portas da traição ao pé das escadas em V: arco de volta perfeita de c. 1,2 × 2,3 m, de lado a lado do muro
    (fotografias do recinto e de cima; a de norte é provável, não certa)."""
    m = Malha(["muro", "muro_topo", "intradorso", "calcada", "cantaria_lisa", "madeira_postigo"])
    for nome, (az, a0, a1) in POSTIGOS.items():
        # plano da face de fora, centrado no azimute do postigo
        po = pt_cerca(az, rout_az(az))
        pi = pt_cerca(az, rin_az(az))
        nrm = unit(po - pi)
        t = np.array([nrm[1], -nrm[0]])
        f = Plano(po, t, nrm)
        prof = float(np.linalg.norm(po - pi))
        # largura do bloco: a corda do corte, à face de fora
        wb = float(np.linalg.norm(pt_cerca(a1, rout_az(a1)) - pt_cerca(a0, rout_az(a0)))) / 2
        wbi = float(np.linalg.norm(pt_cerca(a1, rin_az(a1)) - pt_cerca(a0, rin_az(a0)))) / 2
        z_top = adarve_az(az)
        chao_d = cota(*pt_cerca(az, rin_az(az) - 0.8))
        chao_f = cota(*pt_cerca(az, rout_az(az) + 0.8))
        zb = min(chao_d, chao_f) - 0.4
        ap = float(np.interp(az, np.append(AZ_C, 360), np.append(PARAP_C, PARAP_C[0])))
        w_v, h_v, n_ad, recuo, abre = POSTIGO_VAO[nome]
        # o bloco da passagem começa no chão de fora; por baixo, um alicerce único de lado a lado (que sobe 5 cm
        # acima do chão de fora, como soleira): o pedaço solto de pano por baixo da soleira ficava todo enterrado
        zp = min(chao_d, chao_f) - 0.005
        passagem(m, f, -max(wb, wbi), max(wb, wbi), prof, zp, z_top, w_v, h_v, chao_f, chao_d)
        m.caixa_face(f, -max(wb, wbi), max(wb, wbi), -prof, 0.0, zb, zp + 0.05, "muro", topo=False)
        if ap > 0:
            m.caixa_face(f, -wb, wb, -0.6, 0.0, z_top, z_top + ap, "muro")
        # aduelas compridas da face de dentro, da mesma pedra do pano, com ligeira moldura (fotografias)
        fi = Plano(pi, -t, -nrm)
        aduelas(m, fi, 0.0, w_v, chao_d, chao_d + h_v, 0.45, 0.04, n=n_ad, mat="muro")
        # folha de madeira de tábuas, com o contorno do vão, recuada da face de dentro
        d_f = -prof + recuo
        chao_ = chao_f + (chao_d - chao_f) * (-d_f) / prof
        cont = contorno_vao(0.0, w_v - 0.04, chao_ + 0.02, chao_ + h_v - 0.02, True, 14)
        th = math.radians(abre)
        dob = w_v / 2 - 0.02  # dobradiça na ombreira de s > 0
        def pf(s_, z_, e_):
            # roda em torno da dobradiça: a 90° a folha encosta à parede da passagem, virada para fora
            x_ = dob - s_
            return f.p(dob - x_ * math.cos(th) - e_ * math.sin(th), d_f + x_ * math.sin(th) + e_ * math.cos(th), z_)
        mf = [pf(s_, z_, 0.03) for s_, z_ in cont]
        mb = [pf(s_, z_, -0.03) for s_, z_ in cont]
        m.face(mf, "madeira_postigo")
        m.face(mb[::-1], "madeira_postigo")
        for k_ in range(len(cont)):
            j_ = (k_ + 1) % len(cont)
            m.face([mf[k_], mf[j_], mb[j_], mb[k_]], "madeira_postigo")
        MEDIDAS[f"postigo_{nome}"] = {"az": az, "chao_dentro": round(chao_d, 2), "chao_fora": round(chao_f, 2),
                                      "vao": [w_v, h_v], "aduelas": n_ad}
    m.objeto("postigos", "escadas", GRUPOS["Muralhas"], uv=2.0, vcor=patine_muro)


# escadas em V encostadas à face de dentro: pé no meio, dois lanços a subir para os lados até ao adarve (LiDAR)
ESCADAS_V = [
    ("ne", 53.5, 39.0, 71.0),
    # 1.0 (volta 1): a norte também em V, com dois lanços (fotos 35, 36, 38 e 46; o LiDAR já dava degraus de az
    # 336,5 a 343,5 e de 349,5 a 357,5); a 0.5 tinha só o lanço de poente
    ("n", 346.5, 337.0, 357.0),
]


def escadas():
    m = Malha(["muro", "muro_topo"])
    larg = 1.0
    for nome, pe, a_esq, a_dir in ESCADAS_V:
        for topo_az in (a_esq, a_dir):
            if topo_az is None:
                continue
            sg = np.sign(topo_az - pe)
            com_postigo = any(abs((az_p - pe + 180) % 360 - 180) < 3 for az_p, _, _ in POSTIGOS.values())
            a_ini = pe + sg * (2.6 if com_postigo else 0.5)  # o primeiro degrau começa ao lado do postigo
            z0 = cota(*pt_cerca(pe, rin_az(pe) - 1.5))
            z1 = adarve_az(topo_az)
            n = max(6, int(round((z1 - z0) / 0.28)))
            for i in range(n):
                aa = a_ini + (topo_az - a_ini) * i / n
                ab = a_ini + (topo_az - a_ini) * (i + 1) / n
                if sg < 0:
                    aa, ab = ab, aa
                z = z0 + (z1 - z0) * (i + 1) / n
                q = [pt_cerca(aa, rin_az(aa) + 0.05), pt_cerca(ab, rin_az(ab) + 0.05),
                     pt_cerca(ab, rin_az(ab) - larg), pt_cerca(aa, rin_az(aa) - larg)]
                # 1.0 (volta 1, item 3 do ponto de controlo): na V06 (foto 30) os degraus são pedras encastradas no
                # pano, em consola, cada uma com a sua sombra por baixo; não há maciço triangular até ao chão. Cada
                # degrau é um bloco de 0,32 m de alto metido 0,05 m no pano (os primeiros, perto do chão, vão até ele).
                zb = max(min(cota(*q[2]), cota(*q[3])) - 0.3, z - 0.32)
                m.prisma(q, zb, z, "muro", mat_topo="muro_topo", fundo=True)
            MEDIDAS[f"escada_{nome}_{int(topo_az)}"] = {"pe": round(z0, 2), "topo": round(z1, 2), "degraus": n}
    m.objeto("escadas", "escadas", GRUPOS["Muralhas"], uv=2.0, vcor=patine_muro)


# torre pentagonal a sudeste (LiDAR: topo a 196,3 m, parapeitos a 197,3 m nos lados de fora) e plataforma do
# cunhal noroeste (topo a 195,5 m, parapeito a 196,6 m a poente)
TORRE_SE = [(25.0, -17.7), (29.5, -18.5), (31.7, -15.8), (31.6, -10.6), (23.8, -10.6), (21.8, -16.2)]  # anti-horário
TORRE_SE_PARAP = [((25.0, -17.7), (29.5, -18.5)), ((29.5, -18.5), (31.7, -15.8)), ((31.7, -15.8), (31.6, -10.6)),
                  ((31.6, -10.6), (27.8, -10.6))]  # parapeito a sul, sueste, nascente e na ponta nascente do lado norte
PLAT_NO = [(-29.4, 16.6), (-20.5, 16.6), (-20.5, 22.4), (-29.4, 22.4)]
JUNTA_NO = [(-31.6, 22.4), (-26.0, 22.0), (-24.0, 25.6), (-29.6, 27.4), (-31.6, 26.8)]


def _parapeito_lado(m, a, b, z0, z1, esp, mat="muro", mat_topo="muro_topo"):
    """Parapeito ao longo do lado a→b (por dentro do polígono, à esquerda de a→b se for anti-horário)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = unit(b - a)
    n_in = np.array([-t[1], t[0]])
    q = [a, b, b + n_in * esp, a + n_in * esp]
    m.prisma(q, z0, z1, mat, mat_topo=mat_topo)


def torres_cerca():
    m = Malha(["muro", "muro_topo"])
    # torre SE
    pol = shapely.Polygon(TORRE_SE)
    base = np.array(pol.exterior.coords)[:-1]
    if not pol.exterior.is_ccw:
        base = base[::-1]
    zb = float(min(cota(*p) for p in base)) - 0.5
    m.prisma(base, zb, 196.30, "muro", mat_topo="muro_topo")
    # parapeito contínuo, com os cantos em meia-esquadria (sem cunhas abertas entre os lados)
    cad = [np.asarray(TORRE_SE_PARAP[0][0], float)] + [np.asarray(b_, float) for _, b_ in TORRE_SE_PARAP]
    esp = 0.9
    dentro = []
    for i, v in enumerate(cad):
        ns = []
        if i > 0:
            t = unit(v - cad[i - 1]); ns.append(np.array([-t[1], t[0]]))
        if i < len(cad) - 1:
            t = unit(cad[i + 1] - v); ns.append(np.array([-t[1], t[0]]))
        nm = unit(sum(ns))
        dentro.append(v + nm * esp / max(0.3, float(np.dot(nm, ns[0]))))
    m.prisma(cad + dentro[::-1], 196.30, 197.30, "muro", mat_topo="muro_topo")
    MEDIDAS["torre_se"] = {"topo": 196.3, "parapeito": 197.3, "chao_fora": round(float(cota(31.0, -14.0)), 2)}
    # plataforma NO e junção com a muralha da vila
    for pl, z in ((PLAT_NO, 195.50), (JUNTA_NO, 195.80)):
        p = shapely.Polygon(pl)
        b = np.array(p.exterior.coords)[:-1]
        if not p.exterior.is_ccw:
            b = b[::-1]
        zb = float(min(cota(*q) for q in b)) - 0.5
        m.prisma(b, zb, z, "muro", mat_topo="muro_topo")
    # parapeito a poente da plataforma (LiDAR: 196,5–196,6)
    _parapeito_lado(m, (-29.4, 22.4), (-29.4, 16.6), 195.50, 196.55, 2.6)
    m.objeto("torres_cerca", "torres_cerca", GRUPOS["Muralhas"], uv=2.0, vcor=patine_muro)


def cisterna():
    """Cisterna retangular a norte da torre (OSM storage_tank; LiDAR: bordos a 191,8 m, c. 0,8–1,2 m acima do
    recinto): caixa de silhares grandes de topo plano, com lajes e 8 blocos soltos por cima (Commons "Castle of
    Melgaco 09", c13, c15; revisão do perito). Antes tinha uma cobertura em duas águas que não existe."""
    g = next(i for i in F["infraestrutura"] if i["classe"] == "storage_tank")
    p = shapely.geometry.shape(g["geometria"])
    b = np.array(p.exterior.coords)[:-1]
    if not shapely.Polygon(b).exterior.is_ccw:
        b = b[::-1]
    m = Malha(["muro", "muro_topo", "cantaria_lisa", "rocha"])
    zb = float(min(cota(*q) for q in b)) - 0.3
    m.prisma(b, zb, 191.80, "muro", mat_topo="muro_topo")
    # volta 2 (item 7 da revisão, L04): não é uma laje com blocos soltos; é um recinto de muretes de silhares cheio de
    # pedras (fotos 36, 38 e V06): mureta de 0,40 m de largo e 0,35 m de alto à volta (topo a 192,15 m, o cume de
    # 192,2 do LiDAR) e, por dentro, pedras miúdas amontoadas, mais altas numa faixa ao meio, como na foto 36.
    rng_c = np.random.default_rng(1263)
    c0 = b.mean(0)
    i0 = int(np.argmax([np.linalg.norm(b[(i + 1) % 4] - b[i]) for i in range(4)]))
    u_ = (b[(i0 + 1) % 4] - b[i0]) / np.linalg.norm(b[(i0 + 1) % 4] - b[i0])
    L_ = np.linalg.norm(b[(i0 + 1) % 4] - b[i0]) / 2
    W_ = np.linalg.norm(b[(i0 + 2) % 4] - b[(i0 + 1) % 4]) / 2
    v_ = np.array([-u_[1], u_[0]])
    ESP_M, Z_M = 0.40, 192.15
    for i in range(4):
        pa_, pb_ = b[i], b[(i + 1) % 4]
        t_ = unit(pb_ - pa_)
        n_in = unit(c0 - (pa_ + pb_) / 2)
        Lm = float(np.linalg.norm(pb_ - pa_))
        s_ = 0.0
        while s_ < Lm - 0.05:  # silhares de 0,5-0,9 m, com juntas de 1 cm e alturas um pouco desencontradas
            s1 = min(s_ + float(rng_c.uniform(0.5, 0.9)), Lm)
            if Lm - s1 < 0.3:
                s1 = Lm
            q = [pa_ + t_ * (s_ + 0.005), pa_ + t_ * (s1 - 0.005), pa_ + t_ * (s1 - 0.005) + n_in * ESP_M, pa_ + t_ * (s_ + 0.005) + n_in * ESP_M]
            m.prisma(q, 191.78, Z_M + float(rng_c.uniform(-0.04, 0.02)), "muro", mat_topo="muro_topo")
            s_ = s1
    # enchimento de pedras miúdas (0,15-0,4 m), mais cheio e mais alto na faixa do meio
    for _ in range(800):
        x_, y_ = rng_c.uniform(-L_ + ESP_M + 0.15, L_ - ESP_M - 0.15), rng_c.uniform(-W_ + ESP_M + 0.15, W_ - ESP_M - 0.15)
        meio = abs(y_) < W_ * 0.35
        if not meio and rng_c.random() < 0.25:
            continue
        c_ = c0 + u_ * x_ + v_ * y_
        a_ = rng_c.uniform(0, math.pi)
        e_ = np.array([math.cos(a_), math.sin(a_)])
        n_ = np.array([-e_[1], e_[0]])
        lw, lp = rng_c.uniform(0.18, 0.42), rng_c.uniform(0.15, 0.32)
        lh = rng_c.uniform(0.10, 0.22) + (0.12 if meio else 0.0)
        q = [c_ - e_ * lw / 2 - n_ * lp / 2, c_ + e_ * lw / 2 - n_ * lp / 2, c_ + e_ * lw / 2 + n_ * lp / 2, c_ - e_ * lw / 2 + n_ * lp / 2]
        m.prisma(q, 191.78, 191.80 + lh, "rocha" if rng_c.random() < 0.5 else "muro")
    m.objeto("cisterna", "cisterna", GRUPOS["Muralhas"], uv=2.0, vcor=patine_muro)
    MEDIDAS["cisterna"] = {"mureta": [ESP_M, round(Z_M - 191.80, 2)], "topo": Z_M}


# volta 2 (item 8 da revisão, L05): alicerces rasos de silhares no pátio (foto 36, do alto da torre: um retângulo de
# silhares rente ao chão junto à torre, a NNO, e um troço reto a poente da cisterna; foto 31). Posições e medidas
# estimadas na foto 36 (sem escala melhor do que c. 0,5 m): uma fiada de 0,2-0,3 m acima do chão, 0,45 m de largo.
ALICERCES = [
    [(-10.4, 9.0), (-7.0, 9.3), (-7.2, 11.6), (-10.6, 11.3), (-10.4, 9.0)],   # retângulo junto à torre (fechado)
    [(-14.2, 14.6), (-11.9, 16.9)],                                            # troço a poente da cisterna
]


def alicerces():
    m = Malha(["muro", "muro_topo"])
    rng_a = np.random.default_rng(424)
    for linha in ALICERCES:
        for pa_, pb_ in zip(linha[:-1], linha[1:]):
            pa_, pb_ = np.asarray(pa_, float), np.asarray(pb_, float)
            t_ = unit(pb_ - pa_)
            n_ = np.array([-t_[1], t_[0]])
            Lm = float(np.linalg.norm(pb_ - pa_))
            s_ = 0.0
            while s_ < Lm - 0.1:
                s1 = min(s_ + float(rng_a.uniform(0.5, 0.95)), Lm)
                if rng_a.random() < 0.15:     # faltas
                    s_ = s1
                    continue
                q = [pa_ + t_ * (s_ + 0.01) - n_ * 0.225, pa_ + t_ * (s1 - 0.01) - n_ * 0.225,
                     pa_ + t_ * (s1 - 0.01) + n_ * 0.225, pa_ + t_ * (s_ + 0.01) + n_ * 0.225]
                z0 = float(min(cota(*x_) for x_ in q))
                m.prisma(q, z0 - 0.25, float(max(cota(*x_) for x_ in q)) + float(rng_a.uniform(0.18, 0.30)), "muro", mat_topo="muro_topo")
                s_ = s1
    m.objeto("alicerces", "cerca", GRUPOS["Muralhas"], uv=2.0, vcor=patine_muro)


# barbacã a sul (LiDAR): muro poente (x -10,5 a -5,5) e muro sul (y -32,6 a -34,8), pátio a 187,7 m, saída a nascente
Z_BARB = 190.85
# volta 2 (item 1 da revisão, G09). Na m05 do Tiago e nas fotos 43 e 48 a barbacã é um U de muros em ruína: o
# braço poente (LiDAR, x -10,6 a -5,6) encostado à cerca, o muro do fundo com as duas câmaras abobadadas e um braço
# nascente de 1,3 m de espessura que sai da cerca e fecha o U, com a saída a nascente entre ele e o muro do fundo
# (LiDAR: 187,1-187,5 m em y -31 a -32,5). O topo não é laje: é ruína de silharia, com o núcleo a 190,3 m e
# silhares soltos e desencontrados por cima até c. 190,85 m. As câmaras ficam onde a volta 1 as pôs (reprojetadas
# na m05: eixos a 504 e 576 px), a poente numa face virada a NE e a nascente no muro do fundo, virada a N.
BARB_FACE1 = [(-5.6, -29.9), (-3.9, -32.2)]
BARB_FACE2 = [(-3.9, -32.2), (-1.6, -32.7)]
# largura, altura ao fecho, fundo, eixo (x da cena)
BARB_CAMARAS = {1: (1.30, 2.05, 1.40, -4.37), 2: (1.30, 2.05, 1.40, -2.86)}
Z_RUINA = 190.30
# braço nascente (de dentro para fora, anti-horário)
BARB_NASC = [(-2.45, -28.6), (-2.15, -29.9), (-1.85, -30.85), (-0.6, -30.85), (-0.75, -29.6), (-1.0, -29.0)]


def _barb_poligono():
    """Planta do muro poente e do fundo, anti-horária; a norte encosta-se à cerca (0,5 m para dentro da face de fora)."""
    norte = [tuple(pt_cerca(a_, rout_az(a_) - 0.5)) for a_ in (191.0, 194.0, 198.0, 202.0)]
    return ([(-10.8, -34.8), (1.3, -34.8), (1.3, -32.6), BARB_FACE2[1], BARB_FACE2[0], BARB_FACE1[0], (-5.6, -28.2)]
            + norte + [(-10.6, norte[-1][1]), (-10.6, -32.6), (-10.8, -32.6)])


def _crista(m, pol, rng_b):
    """Topo em ruína: silhares desencontrados sobre o núcleo (Z_RUINA), duas fiadas encostadas a cada face (o recorte
    da crista), pedras miúdas pelo meio e faltas aqui e ali; topos um pouco inclinados, nada de laje."""
    P = shapely.Polygon(pol)
    Pb = P.buffer(0.05)
    n = len(pol)

    def pedra(q, h):
        z1 = [Z_RUINA + max(0.06, h + float(rng_b.uniform(-0.07, 0.07))) for _ in q]
        m.prisma(q, Z_RUINA - 0.03, z1, "muro")

    for i in range(n):
        pa, pb = np.asarray(pol[i], float), np.asarray(pol[(i + 1) % n], float)
        t = pb - pa
        L = float(np.linalg.norm(t))
        if L < 0.4:
            continue
        f = Plano(pa, t, np.array([t[1], -t[0]]))     # normal para fora do muro (polígono anti-horário)
        for fila, (d0, d1) in enumerate(((0.0, 0.0), (0.5, 0.75))):
            s = float(rng_b.uniform(0.0, 0.4))
            # onde a crista está mais caída as pedras são mais baixas (ruína por troços)
            while s < L - 0.3:
                c = float(rng_b.uniform(0.4, 1.0))
                s1 = min(s + c, L - 0.05)
                caida = 0.5 + 0.5 * math.sin(0.9 * (pa[0] + pa[1]) + 1.7 * s)
                if rng_b.random() > (0.18 if fila == 0 else 0.35):
                    da = -0.02 - float(rng_b.uniform(d0, d1))
                    dd = da - float(rng_b.uniform(0.35, 0.65))
                    h = float(rng_b.uniform(0.12, 0.55)) * (0.45 + 0.55 * caida) * (1.0 if fila == 0 else 0.75)
                    q = [f.xy(s + 0.03, da), f.xy(s1 - 0.03, da), f.xy(s1 - 0.03, dd), f.xy(s + 0.03, dd)]
                    if Pb.contains(shapely.Polygon(q)):
                        pedra(q, h)
                s = s1 + float(rng_b.uniform(0.02, 0.1))
    dentro = P.buffer(-1.2)
    if dentro.is_empty:
        return
    x0_, y0_, x1_, y1_ = dentro.bounds
    for _ in range(int(dentro.area / 0.3)):
        c_ = np.array([rng_b.uniform(x0_, x1_), rng_b.uniform(y0_, y1_)])
        if not dentro.contains(shapely.Point(*c_)):
            continue
        a_ = rng_b.uniform(0, math.pi)
        e_ = np.array([math.cos(a_), math.sin(a_)])
        n_ = np.array([-e_[1], e_[0]])
        lw, lp = rng_b.uniform(0.3, 0.8), rng_b.uniform(0.25, 0.55)
        q = [c_ - e_ * lw / 2 - n_ * lp / 2, c_ + e_ * lw / 2 - n_ * lp / 2, c_ + e_ * lw / 2 + n_ * lp / 2, c_ - e_ * lw / 2 + n_ * lp / 2]
        pedra(q, float(rng_b.uniform(0.05, 0.3)))


def barbaca():
    m = Malha(["muro", "muro_topo", "intradorso", "calcada", "sombra", "rocha"])
    rng_b = np.random.default_rng(909)
    z_patio = 187.70
    camaras = []
    for pol in (_barb_poligono(), BARB_NASC):
        n = len(pol)
        zb = float(min(cota(*q) for q in pol)) - 0.5
        for i in range(n):
            pa, pb = np.asarray(pol[i], float), np.asarray(pol[(i + 1) % n], float)
            t = pb - pa
            L = float(np.linalg.norm(t))
            nrm = np.array([t[1], -t[0]]) / L          # à direita do sentido anti-horário: para fora do muro
            f = Plano(pa, t, nrm)
            kf = next((k for k, fc in ((1, BARB_FACE1), (2, BARB_FACE2)) if pol is not BARB_NASC
                       and {tuple(pa), tuple(pb)} == {tuple(map(float, fc[0])), tuple(map(float, fc[1]))}), None)
            if kf is None:
                m.face([(*pa, zb), (*pb, zb), (*pb, Z_RUINA), (*pa, Z_RUINA)], "muro")
                continue
            w, h, fundo, xc = BARB_CAMARAS[kf]
            sc = (xc - pa[0]) / (pb[0] - pa[0]) * L
            vaos = [(sc - w / 2, sc + w / 2, z_patio, z_patio + h, True)]
            parede(m, f, 0.0, L, zb, Z_RUINA, vaos, "muro")
            vao(m, f, sc, w, z_patio, z_patio + h, fundo, True, "intradorso", "intradorso")
            # seteira ao fundo da câmara (fotos 43-45): fresta escura no fundo
            m.face([f.p(sc - 0.06, -fundo + 0.01, z_patio + 0.6), f.p(sc + 0.06, -fundo + 0.01, z_patio + 0.6),
                    f.p(sc + 0.06, -fundo + 0.01, z_patio + 1.5), f.p(sc - 0.06, -fundo + 0.01, z_patio + 1.5)], "sombra")
            aduelas(m, f, sc, w, z_patio, z_patio + h, 0.32, 0.03, n=9, mat="muro", ombreiras=False)
            camaras.append([w, h, fundo])
        # núcleo do topo, de pedra miúda (não laje) e a crista de silhares por cima
        m.face([(*q, Z_RUINA) for q in pol], "muro")
        _crista(m, pol, rng_b)
    MEDIDAS["barbaca"] = {"topo": Z_BARB, "nucleo": Z_RUINA, "patio": round(float(cota(-3.0, -30.5)), 2),
                          "entrada": round(float(cota(-3.6, -27.0)), 2), "camaras": camaras,
                          "braco_nascente_esp": 1.3}
    m.objeto("barbaca", "porta_castelo", GRUPOS["Muralhas"], uv=2.0, vcor=patine_muro)


# matacão do pano E da cerca (condição G08): cinco mísulas de duas fiadas no alto da face de fora, como as da Porta
# de Baixo (fotos 60, 64, 65 e drone 03); azimute 86° (reprojetado na drone 03 com a câmara da V01: x 555-612 px)
MATACAO_E = 86.0


def matacao_cerca():
    m = Malha(["muro", "muro_topo"])
    az = MATACAO_E
    po = pt_cerca(az, rout_az(az))
    nrm = unit(po - pt_cerca(az, rin_az(az)))
    f = Plano(po, np.array([nrm[1], -nrm[0]]), nrm)
    zt = adarve_az(az)
    for k in range(5):
        sc = -1.0 + 0.5 * k
        # na drone 03 as mísulas ficam logo abaixo do topo do pano (de cima vê-se o adarve por trás); de baixo (fotos
        # 60, 64) parecem subir acima dele porque saem c. 0,8 m para fora
        for z0, z1, sal in ((zt - 0.95, zt - 0.45, 0.40), (zt - 0.45, zt - 0.05, 0.80)):
            m.caixa_face(f, sc - 0.15, sc + 0.15, -0.3, sal, z0, z1, "muro", fundo=True)
    MEDIDAS["matacao_cerca"] = {"az": az, "topo": round(zt - 0.05, 2), "misulas": 5}
    m.objeto("matacao_cerca", "cerca", GRUPOS["Muralhas"], uv=2.0, vcor=patine_muro)


# ---------------------------------------------------------------- muralha da vila

def estacoes_vila():
    est = MUR["vila"]
    s = np.array([e["s"] for e in est])
    x = np.array([e["x"] for e in est])
    y = np.array([e["y"] for e in est])
    larg = np.array([e["largura"] for e in est])
    topo = np.array([e["topo"] for e in est])
    topo = ndi.gaussian_filter1d(ndi.median_filter(topo, 5, mode="nearest"), 1.0, mode="nearest")
    larg = ndi.gaussian_filter1d(ndi.median_filter(larg, 5, mode="nearest"), 1.5, mode="nearest")
    # direções suavizadas (o eixo desenhado à mão tem cantos a cada 4 m)
    xs = ndi.gaussian_filter1d(x, 1.5, mode="nearest")
    ys = ndi.gaussian_filter1d(y, 1.5, mode="nearest")
    xs[0], ys[0] = x[0], y[0]
    return s, xs, ys, larg, topo


S_V, X_V, Y_V, L_V, T_V = estacoes_vila()
# Porta de Baixo (LiDAR: passagem a 177,4 m entre x -99 e -97, a y -21,5; topo do bloco a 184,0–184,6 m; fotografias
# de fora): face de fora a poente, eixo da passagem para ESE
PB_O = np.array([-97.75, -21.45])
PB_N = unit((-1.0, -0.08))           # normal da face de fora (para fora da vila)
PB_T = np.array([PB_N[1], -PB_N[0]])  # ao longo da face (para norte)
PB_S0, PB_S1, PB_PROF = -5.05, 4.75, 4.5  # bloco de 9,8 m, com o arco 4,75 m do cunhal norte (fotografia de frente)
PB_TOPO, PB_CHAO_F, PB_CHAO_D = 184.40, 177.40, 178.00
# 1.0 (volta 1, item 2 do ponto de controlo): na foto 68 (V11) o topo do pano a poente da porta fica claramente
# abaixo do bloco da porta, com um degrau junto ao bloco; o LiDAR dá-o nas duas últimas estações (184,06 e 183,65)
# mas a mediana e o alisamento apagavam-no. Nos 4 m do pano junto ao bloco o topo fica 1,1 m abaixo do do bloco.
_bloco = shapely.Polygon([PB_O + PB_T * s_ + PB_N * d_ for s_, d_ in ((PB_S0, 0.6), (PB_S1, 0.6), (PB_S1, -PB_PROF), (PB_S0, -PB_PROF))])
_d_bloco = np.array([_bloco.distance(shapely.Point(x_, y_)) for x_, y_ in zip(X_V, Y_V)])
# Sem rampa, o pano voltava logo aos 184,4 m a 4 m do bloco e fazia um entalhe seguido de uma bossa (V11 com a câmara
# reafinada pela muralha: na foto o topo segue liso para poente, sem voltar a subir junto à porta). O teto sobe em
# rampa dos 4 aos 14 m do bloco até reencontrar a cota medida.
_teto = PB_TOPO - 1.1 + np.clip((_d_bloco - 4.0) / 10.0, 0, 1) * 3.0
T_V = np.minimum(T_V, _teto)
# volta 2 (item 3 da revisão, G11/V11): na foto 68, com a câmara nova da V11, o topo do pano a poente da porta não sobe
# em rampa: sobe em degraus de silharia (três, a x 490-565 px da foto). Entre os 4,5 e os 7,6 m do bloco o topo fica
# em patamares (183,30 → 183,62 → 183,94 → a cota medida, 184,24): degraus de 0,30-0,32 m, com o espelho vertical
# (cada degrau tem duas estações a 2 cm uma da outra).
DEGRAUS_VILA = [(4.5, 183.62), (6.0, 183.94), (7.6, None)]


def _degraus_vila(S, X, Y, L, T, d):
    cols = [np.asarray(v, float) for v in (S, X, Y, L, T, d)]
    novos = []
    for dk, _ in DEGRAUS_VILA:
        i = next(i for i in range(len(d) - 1) if d[i] >= dk > d[i + 1])
        f = (d[i] - dk) / (d[i] - d[i + 1])
        for g in (f - 0.01, f + 0.01):
            g = min(max(g, 0.02), 0.98)
            novos.append([c[i] + g * (c[i + 1] - c[i]) for c in cols])
    tab = np.vstack([np.stack(cols, 1), np.array(novos)])
    tab = tab[np.argsort(tab[:, 0], kind="stable")]
    S, X, Y, L, T, d = (tab[:, k].copy() for k in range(6))
    # patamares, do bloco para fora; depois do último degrau fica a cota medida
    lim0, z = 0.0, PB_TOPO - 1.1
    for dk, z_seg in DEGRAUS_VILA:
        T[(d > max(lim0, 1e-6)) & (d < dk)] = z
        lim0, z = dk, z_seg
    return S, X, Y, L, T, d


S_V, X_V, Y_V, L_V, T_V, _d_bloco = _degraus_vila(S_V, X_V, Y_V, L_V, T_V, _d_bloco)
# Porta da Rua do Carvalho (OSM; sem fotografia nem vão no LiDAR): na muralha norte, a s 18,5–22,5 m
PC_S = (18.0, 22.0)


def muralha():
    """Muralha da vila: faixa contínua de estação em estação (uma por metro), com as duas faces até ao chão de cada
    lado e o topo a acompanhar a cota medida. Interrompe-se na Porta da Rua do Carvalho e acaba dentro do bloco da
    Porta de Baixo."""
    m = Malha(["muro", "muro_topo"])
    ok = np.ones(len(S_V), bool)
    for i in range(len(S_V)):
        q = np.array([X_V[i], Y_V[i]]) - PB_O
        if PB_S0 < q @ PB_T < PB_S1 and -PB_PROF < q @ PB_N < 0.5:
            ok[i] = False
    fora = np.where(~ok)[0]
    if len(fora):
        ok[fora[0]] = True  # o último troço entra no bloco da porta
    P = np.stack([X_V, Y_V], 1)
    tg = np.gradient(P, axis=0)
    tg /= np.linalg.norm(tg, axis=1, keepdims=True)
    nr = np.stack([-tg[:, 1], tg[:, 0]], 1)
    E = P + nr * (L_V / 2)[:, None]
    D = P - nr * (L_V / 2)[:, None]
    zE = np.minimum(cota(*(E + nr * 0.8).T), cota(*(E + nr * 0.25).T)) - 0.4
    zD = np.minimum(cota(*(D - nr * 0.8).T), cota(*(D - nr * 0.25).T)) - 0.4
    # o chão junto às faces foi rebaixado (construir_terreno): o pé do muro desce com ele
    zE = np.minimum(zE, np.minimum(cota_ab(*(E + nr * 0.8).T), cota_ab(*(E + nr * 0.25).T)) + 0.15 - 0.4)
    zD = np.minimum(zD, np.minimum(cota_ab(*(D - nr * 0.8).T), cota_ab(*(D - nr * 0.25).T)) + 0.15 - 0.4)
    zE, zD = np.minimum(zE, T_V - 0.8), np.minimum(zD, T_V - 0.8)
    T = T_V
    for i in range(len(S_V) - 1):
        j = i + 1
        if not (ok[i] and ok[j]):
            continue
        if PC_S[0] < (S_V[i] + S_V[j]) / 2 < PC_S[1]:
            continue
        m.face([(*E[i], zE[i]), (*E[j], zE[j]), (*E[j], T[j]), (*E[i], T[i])], "muro")
        m.face([(*D[j], zD[j]), (*D[i], zD[i]), (*D[i], T[i]), (*D[j], T[j])], "muro")
        m.face([(*E[i], T[i]), (*E[j], T[j]), (*D[j], T[j]), (*D[i], T[i])], "muro_topo")
    # pontas (no castelo, dos dois lados da Porta da Rua do Carvalho e dentro da Porta de Baixo)
    for i in range(len(S_V)):
        if not ok[i]:
            continue
        ant = i > 0 and ok[i - 1] and not (PC_S[0] < (S_V[i - 1] + S_V[i]) / 2 < PC_S[1])
        seg = i < len(S_V) - 1 and ok[i + 1] and not (PC_S[0] < (S_V[i] + S_V[i + 1]) / 2 < PC_S[1])
        if ant != seg:
            zb = min(zE[i], zD[i])
            m.face([(*E[i], zb), (*D[i], zb), (*D[i], T[i]), (*E[i], T[i])], "muro")
    n_ok = np.where(ok)[0]
    m.objeto("muralha", "muralha", GRUPOS["Muralha_vila"], uv=2.0, vcor=patine_muro)
    MEDIDAS["muralha"] = {"topo_inicio": round(float(T_V[1]), 2), "topo_fim": round(float(T_V[n_ok[-1]]), 2),
                          "comprimento": round(float(S_V[n_ok[-1]] - S_V[0]), 1)}


def porta_carvalho():
    """Porta da Rua do Carvalho: arco de volta perfeita simples por baixo da muralha norte (só o OSM a dá; o
    LiDAR não vê a passagem, que fica coberta, e não há fotografia). Estimativa: 2,6 m de largura e 3,4 m de
    altura, à cota da rua (185,0 m dos dois lados)."""
    m = Malha(["muro", "muro_topo", "intradorso", "calcada", "cantaria_lisa"])
    i0 = int(np.argmin(np.abs(S_V - PC_S[0])))
    i1 = int(np.argmin(np.abs(S_V - PC_S[1])))
    pa, pb = np.array([X_V[i0], Y_V[i0]]), np.array([X_V[i1], Y_V[i1]])
    c = (pa + pb) / 2
    t = unit(pb - pa)
    nrm_dentro = np.array([-t[1], t[0]])  # o lado esquerdo do eixo, que vai de nascente para poente: sul (vila)
    larg = float(np.mean(L_V[i0:i1 + 1]))
    zt = float(np.mean(T_V[i0:i1 + 1]))
    # face de fora: a norte (para fora da vila), normal -nrm_dentro
    nf = -nrm_dentro
    f = Plano(c + nf * larg / 2, -t, nf)
    h = float(np.linalg.norm(pb - pa)) / 2
    chao = float(cota(*(c + nf * (larg / 2 + 1.0))))
    chao_d = float(cota(*(c - nf * (larg / 2 + 1.0))))
    passagem(m, f, -h, h, larg, min(chao, chao_d) - 0.4, zt, 2.6, 3.4, chao, chao_d)
    aduelas(m, f, 0.0, 2.6, chao, chao + 3.4, 0.36, 0.03, n=11, mat="cantaria_lisa")
    fi = Plano(c - nf * larg / 2, t, -nf)
    aduelas(m, fi, 0.0, 2.6, chao_d, chao_d + 3.4, 0.36, 0.03, n=11, mat="cantaria_lisa")
    m.objeto("porta_carvalho", "porta_carvalho", GRUPOS["Muralha_vila"], uv=2.0, vcor=patine_muro)
    MEDIDAS["porta_carvalho"] = {"chao_fora": round(chao, 2), "chao_dentro": round(chao_d, 2), "topo": round(zt, 2),
                                 "centro": [round(float(c[0]), 1), round(float(c[1]), 1)]}
    return c, zt


def porta_baixo():
    """Porta de Baixo (fotografias de fora; LiDAR): bloco de cantaria regular mais largo que a muralha, com a
    passagem coberta de c. 5 m. Por fora: arco de volta perfeita com duas arquivoltas (a de fora mais larga e
    recuada 0,3 m), impostas salientes no arranque e, no alto, as cinco mísulas dos matacães, que sobem um pouco
    acima do topo. Por dentro: arco simples."""
    m = Malha(["cantaria_porta", "muro_topo", "intradorso", "calcada", "cantaria_lisa", "intradorso_pb"])
    f = Plano(PB_O, PB_T, PB_N)
    zb = min(cota(*f.xy(0, 1.0)), cota(*f.xy(0, -PB_PROF - 1.0))) - 0.6
    # fotografia de frente, à escala da altura do LiDAR (7,0 m do chão de fora ao topo: 40,7 px/m)
    W1, H1 = 2.30, 3.70   # vão
    W2, H2 = 2.90, 4.00   # arquivolta de fora, recuada; as aduelas chegam a 3,9 m de extradorso
    # volta 2 (item 2, G12): abóbada de berço e paredes da passagem em cantaria escura (intradorso_pb)
    passagem(m, f, PB_S0, PB_S1, PB_PROF, zb, PB_TOPO, W1, H1, PB_CHAO_F, PB_CHAO_D, mat="cantaria_porta",
             degrau=(W2, H2, 0.30), arco_dentro=(2.30, 3.90), mat_intra="intradorso_pb")
    # laje de soleira de granito sob o arco (foto 74: lajes claras gastas à entrada), 0,9 m de fundo, 8 cm acima da
    # calçada da passagem, que sobe para dentro
    def chao_pb(d_):
        return PB_CHAO_F + (PB_CHAO_D - PB_CHAO_F) * min(max(-d_, 0.0), PB_PROF) / PB_PROF
    q = [f.xy(-W1 / 2 + 0.01, -0.32), f.xy(W1 / 2 - 0.01, -0.32), f.xy(W1 / 2 - 0.01, -1.22), f.xy(-W1 / 2 + 0.01, -1.22)]
    m.prisma(q, PB_CHAO_F - 0.25, [chao_pb(-0.32) + 0.08, chao_pb(-0.32) + 0.08, chao_pb(-1.22) + 0.08, chao_pb(-1.22) + 0.08],
             "cantaria_lisa")
    # aduelas da arquivolta de fora, ligeiramente salientes (extradorso de c. 3,5 m)
    aduelas(m, f, 0.0, W2, PB_CHAO_F, PB_CHAO_F + H2, 0.50, 0.06, n=15, mat="cantaria_lisa", ombreiras=False)
    # aduelas do vão, na face do degrau
    aduelas(m, f, 0.0, W1, PB_CHAO_F, PB_CHAO_F + H1, 0.30, 0.02, n=11, mat="cantaria_lisa", ombreiras=False, d0=-0.30)
    # impostas: friso saliente no arranque dos arcos, sobre as ombreiras
    z_imp = PB_CHAO_F + H1 - W1 / 2
    for sg in (-1, 1):
        m.caixa_face(f, *sorted((sg * (W1 / 2), sg * (W2 / 2 + 0.50))), -0.30, 0.10, z_imp - 0.20, z_imp, "cantaria_lisa")
    # mísulas dos matacães: cinco, de duas fiadas, em 2,3 m, um pouco a sul do eixo do arco (fotografias); sobem
    # c. 0,6 m acima do topo
    # volta 2 (item 10 da revisão, L08): na foto 74 cada mísula é uma pedra inclinada (c. 35° para cima e para fora),
    # de ponta boleada, em fila; não dois blocos retos em degrau. Perfil no plano (d, z): eixo a 35° a partir do pano
    # (d 0, 2 cm acima do topo), 0,80 m de comprido e 0,38 m de grosso, com a ponta em meia-volta; a parte de trás
    # fica metida 0,35 m no bloco.
    ang = math.radians(35)
    ax, nx = np.array([math.cos(ang), math.sin(ang)]), np.array([-math.sin(ang), math.cos(ang)])
    o, L_m, t_m = np.array([0.0, PB_TOPO + 0.02]), 0.80, 0.19
    c_p = o + ax * (L_m - t_m)
    perfil = [o - nx * t_m - ax * 0.35] + [c_p + t_m * (math.cos(b_) * ax + math.sin(b_) * nx)
                                           for b_ in np.linspace(-math.pi / 2, math.pi / 2, 9)] + [o + nx * t_m - ax * 0.35]
    for k in range(5):
        sc = -0.15 - 1.0 + 0.5 * k
        lados = [[f.p(sc + sg * 0.15, d_, z_) for d_, z_ in perfil] for sg in (-1, 1)]
        m.face(lados[0][::-1], "cantaria_porta")
        m.face(lados[1], "cantaria_porta")
        for i in range(len(perfil)):
            j = (i + 1) % len(perfil)
            m.face([lados[0][i], lados[0][j], lados[1][j], lados[1][i]], "cantaria_porta")
    m.objeto("porta_baixo", "porta_baixo", GRUPOS["Muralha_vila"], uv=2.0, vcor=patine_muro)
    MEDIDAS["porta_baixo"] = {"chao_fora": PB_CHAO_F, "topo": PB_TOPO, "vao": [W1, H1], "arquivolta": [W2, H2],
                              "altura_fora": round(PB_TOPO - PB_CHAO_F, 2)}


# ---------------------------------------------------------------- terreno e envolvente

def poligono_recinto(r_menos=0.0):
    return shapely.Polygon([pt_cerca(a, rin_az(a) - r_menos) for a in AZ_C])


def poligono_castelo():
    return shapely.Polygon([pt_cerca(a, rout_az(a)) for a in AZ_C])


def poligono_muralha(folga=0.0):
    pts = []
    for i in range(len(S_V)):
        pts.append(shapely.Point(X_V[i], Y_V[i]).buffer(L_V[i] / 2 + folga, 8))
    return shapely.union_all(pts)


def construir_terreno():
    passo = 0.5
    xs = np.arange(X0, X1 + 1e-6, passo)
    ys = np.arange(Y0, Y1 + 1e-6, passo)
    X, Y = np.meshgrid(xs, ys)
    Z = cota(X, Y)
    # na Porta de Baixo o MDT tem pontos do muro classificados como solo: o chão da passagem e da rua à frente
    # segue a soleira (177,4 m fora, 178,0 m dentro)
    q = np.stack([X - PB_O[0], Y - PB_O[1]], -1)
    s_, d_ = q @ PB_T, q @ PB_N
    zona = (s_ > PB_S0 + 0.3) & (s_ < PB_S1 - 0.3) & (d_ > -PB_PROF - 1.0) & (d_ < 4.0)
    plano = PB_CHAO_F + (PB_CHAO_D - PB_CHAO_F) * np.clip(-d_ / PB_PROF, 0, 1)
    Z = np.where(zona & (np.abs(s_) < 3.0), np.minimum(Z, plano), Z)
    # 1.0 (volta 1, item 2 do ponto de controlo): ao longo da muralha da vila o MDT tem pontos do muro tomados como
    # solo e fazia uma crista de "rochedos" serrilhados encostada às faces, que tapava o pano na V11 e se via por
    # cima dele. Numa faixa de 5 m de cada lado, o chão passa a ser a abertura morfológica do MDT (tira tudo o
    # que é mais estreito do que 5 m, como o muro de 3,4 m) e nunca sobe acima do topo do muro menos 0,4 m.
    faixa = poligono_muralha(5.0).difference(poligono_muralha(0.0))
    perto = shapely.contains_xy(faixa, X, Y)
    Zab = cota_ab(X, Y)
    iv = cKDTree(np.stack([X_V, Y_V], 1)).query(np.stack([X[perto], Y[perto]], 1))[1]
    Z[perto] = np.minimum(np.minimum(Z[perto], Zab[perto] + 0.15), T_V[iv] - 0.4)
    ny, nx = X.shape
    # O chão já não é a grelha de 50 cm com o material escolhido face a face pela cor do ortofotomapa (saía aos
    # quadrados): método "metro a metro" (25 nov. 2026), cada classe de dados/chao.json (chao.py) é um objeto com o
    # seu material nítido, numa só malha adaptativa com as fronteiras das classes como arestas.
    classes = chao.ler(AQUI / "dados" / "chao.json")
    # 0.7 (9 dez. 2026, pedido do Tiago sobre o solo): bordos das classes sem escadinha (kit.solo.alisar, ≤ 0,5 m),
    # afloramentos do pátio com o relevo do MDT (todos os nós da grelha dentro deles e o relevo um pouco acentuado)
    # e as texturas finas do kit (relva com tufos, folhas e trevos, calçada de cubos irregulares, granito com
    # relevo, lajeado), com a mesma PALETA
    # 0.8: as guias (lajes ao longo das casas) mandam sobre a calçada quando o alisamento as sobrepõe
    ordem = [c_ for c_ in chao.PRIORIDADE if c_ != "calcada"]
    ordem.insert(ordem.index("lajeado"), "guia")
    ordem.insert(ordem.index("guia") + 1, "calcada")
    classes = solo.alisar(classes, shapely.union_all(list(classes.values())), ordem=ordem)
    Z, extra = solo.relevo_rocha(xs, ys, Z, classes.get("rocha"), exagero=1.25, rugosidade=0.08)
    # 0.8: as ruas, as guias e os passeios não ondulam com o ruído do MDT (carros, pedras, muretes): o Z debaixo
    # deles é o Z alisado (gaussiano de 1,2 m), com 1 m de transição; as escadas ficam como estão
    Z = chao.aplanar(xs, Z, [classes.get(n) for n in ("calcada", "guia", "lajeado")], sigma=1.2, ys=ys)
    pecas = chao.malhas_adaptativas(classes, xs, ys, Z, DISCO, pontos_extra=extra)
    obs = solo.objetos(pecas, pai=GRUPOS["Terreno"], paleta=PALETA_CHAO)
    # 0.10 (15 dez. 2026, Tiago: "faz isso nas restantes", depois de Penela 0.13): o chão natural (relva, erva, mato)
    # à maneira do castillos.site, a ortofoto limpa por base; as ruas de granito, guias e lajes continuam peças nítidas.
    # Passadeiras e linhas não há: as ruas da vila são de cubos de granito (ortofoto de 2025)
    # o pátio relvado (G16, fotografias de inverno) fica verde: a relva leva a cor da paleta, com o desenho da ortofoto
    MEDIDAS["solo_orto"] = solo.solo_orto(obs, AQUI, BASE_R, centro=BASE_C,
                                          tingir={"relva": PALETA_CHAO["relva"]["cor"]})
    ruas_ao_longo(obs)
    lancis_porta_baixo(classes, xs, ys, Z)
    MEDIDAS["chao"] = {k: {"area_m2": round(float(g.area), 1), "triangulos": int(len(pecas[k][1])) if k in pecas else 0}
                       for k, g in classes.items()}
    MEDIDAS["terreno"] = {"vertices": int(sum(len(v) for v, _ in pecas.values())),
                          "triangulos": int(sum(len(f) for _, f in pecas.values()))}
    print("  chão por classes:", MEDIDAS["terreno"]["triangulos"], "triângulos")
    # lados da maqueta
    # lado da base redonda: os pontos do contorno do disco com a cota da grelha Z (bilinear, como o chão)
    m = Malha(["base"])
    zb = float(Z.min()) - 1.5
    from scipy.interpolate import RegularGridInterpolator
    zi = RegularGridInterpolator((ys, xs), Z, bounds_error=False, fill_value=None)
    anel = np.array(DISCO.exterior.coords)[:-1]
    anel = np.array(shapely.segmentize(DISCO.exterior, 1.0).coords)[:-1]
    za = zi(np.stack([anel[:, 1], anel[:, 0]], 1))
    borda = [(float(a[0]), float(a[1]), float(z)) for a, z in zip(anel, za)]
    if not DISCO.exterior.is_ccw:
        borda = borda[::-1]
    for a, b in zip(borda, borda[1:] + borda[:1]):
        m.face([(a[0], a[1], zb), (b[0], b[1], zb), b, a], 0)
    m.face([(a[0], a[1], zb) for a in borda[::-1]], 0)
    m.objeto("base", None, GRUPOS["Terreno"], uv=None)


# ---------------------------------------------------------------- 0.8: ruas e passeios

RUAS = json.loads((AQUI / "dados" / "ruas.json").read_text())["ruas"]


def corredores_ruas():
    """Os corredores das ruas medidas no LiDAR (ruas.py), para abrir as ruas nas casas."""
    sys.path.insert(0, str(AQUI))
    from ruas import corredor
    return shapely.union_all([corredor(r) for r in RUAS])


def ruas_ao_longo(obs):
    """0.8: as fiadas de cubos atravessam a rua (foto 57) e as lajes das guias e dos passeios correm ao longo dela.
    UV por face pela rua medida mais perto (até 8 m do eixo): na calçada e nas escadas u de través e v ao longo; nas
    guias u ao longo e v a contar do bordo da laje (a fiada de 0,45 m da textura cai certa na faixa); no lajeado u ao
    longo e v de través. Mais longe fica o UV do mundo."""
    linhas = [shapely.LineString(r["eixo"]) for r in RUAS if len(r["eixo"]) >= 2]
    larg = [np.array(r["largura"]) for r in RUAS if len(r["eixo"]) >= 2]
    arv = shapely.STRtree(linhas)
    for nome, ob in obs.items():
        if nome not in ("calcada", "escadas", "guia", "lajeado"):
            continue
        m = PALETA_CHAO[nome].get("metros", 4.0)
        me = ob.data
        V = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        lv = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", lv)
        nf = len(me.polygons)
        if len(lv) != nf * 3:
            continue
        cen = V[lv].reshape(nf, 3, 3).mean(1)[:, :2]
        idx, dist = arv.query_nearest(shapely.points(cen[:, 0], cen[:, 1]), return_distance=True, all_matches=False)
        uv = (V[lv, :2] / m).astype(np.float64)
        alcance = 8.0 if nome != "lajeado" else 3.0
        for k, i in zip(idx[0], idx[1]):
            if dist[k] > alcance:
                continue
            L = linhas[i]
            pt = shapely.Point(*cen[k])
            s0 = L.project(pt)
            a = np.array(L.interpolate(max(s0 - 1.0, 0)).coords[0])
            b = np.array(L.interpolate(min(s0 + 1.0, L.length)).coords[0])
            t = unit(b - a)
            n = np.array([-t[1], t[0]])
            o = np.array(L.interpolate(s0).coords[0])
            hw = float(larg[i][min(int(s0), len(larg[i]) - 1)]) / 2
            lado = 1.0 if np.dot(cen[k] - o, n) >= 0 else -1.0
            for j in range(3):
                q = V[lv[k * 3 + j], :2] - o
                u_, v_ = s0 + float(np.dot(q, t)), float(np.dot(q, n))
                if nome == "guia":  # v = distância ao bordo de dentro da guia
                    uv[k * 3 + j] = (u_ / m, (lado * v_ - (hw - 0.45)) / m)
                elif nome == "lajeado":
                    uv[k * 3 + j] = (u_ / m, v_ / m)
                else:
                    uv[k * 3 + j] = (v_ / m, u_ / m)
        me.uv_layers[0].data.foreach_set("uv", uv.astype(np.float32).ravel())
    MEDIDAS["ruas"] = {"ruas_medidas": len(linhas), "uv_ao_longo": sorted(n_ for n_ in obs if n_ in
                                                                          ("calcada", "escadas", "guia", "lajeado"))}


material("lancil", (0.64, 0.62, 0.57), 0.85)


def lancis_porta_baixo(classes, xs, ys, Z):
    """0.8: o lancil de granito entre a rua de cubos e o passeio de lajes, no largo à frente da Porta de Baixo (foto
    68: lancil claro de c. 15 cm, a rua mais baixa): tiras contínuas de 0,16 m de largo e 0,10 m acima do chão ao
    longo de toda a fronteira calçada | lajeado (o largo da porta, o terreiro e os passeios; revisão: o lancil não
    pode parar a meio do passeio)."""
    from scipy.interpolate import RegularGridInterpolator
    zi = RegularGridInterpolator((ys, xs), Z, bounds_error=False, fill_value=None)
    perto = DISCO.buffer(-0.8)
    lin = []
    for li in chao.lancis(classes, "calcada", "lajeado"):
        g = li.intersection(perto)
        lin += [p_ for p_ in shapely.get_parts(g) if p_.geom_type == "LineString"]
    lin = shapely.get_parts(shapely.line_merge(shapely.union_all(lin))) if lin else []
    m = Malha(["lancil"])
    total = 0.0
    larg, alt = 0.16, 0.10
    for li in lin:
        if li.length < 1.0:
            continue
        co = shapely.get_coordinates(shapely.segmentize(li.simplify(0.08), 0.6))
        t = np.array([unit(co[min(i + 1, len(co) - 1)] - co[max(i - 1, 0)]) for i in range(len(co))])
        nrm = np.stack([-t[:, 1], t[:, 0]], 1)
        e, d = co - nrm * larg / 2, co + nrm * larg / 2
        ze = zi(np.stack([e[:, 1], e[:, 0]], 1))
        zd = zi(np.stack([d[:, 1], d[:, 0]], 1))
        for i in range(len(co) - 1):
            m.face([(*e[i], ze[i] + alt), (*e[i + 1], ze[i + 1] + alt), (*d[i + 1], zd[i + 1] + alt), (*d[i], zd[i] + alt)])
            m.face([(*e[i], ze[i] - 0.1), (*e[i + 1], ze[i + 1] - 0.1), (*e[i + 1], ze[i + 1] + alt), (*e[i], ze[i] + alt)])
            m.face([(*d[i + 1], zd[i + 1] - 0.1), (*d[i], zd[i] - 0.1), (*d[i], zd[i] + alt), (*d[i + 1], zd[i + 1] + alt)])
        total += li.length
    if m.f:
        m.objeto("Lancis", "caminhos", GRUPOS["Terreno"], uv=1.0)
    MEDIDAS.setdefault("ruas", {})["lancis_m"] = round(total, 1)


def monumento_pl():
    """Planta de tudo o que é monumento (para tirar as casas e as árvores de cima dele)."""
    torre_pl = shapely.Polygon([W(-A - 1, -A - 1), W(A + 1, -A - 1), W(A + 1, A + 1), W(-A - 1, A + 1)])
    pb = shapely.Polygon([Plano(PB_O, PB_T, PB_N).xy(s, d) for s, d in ((PB_S0, 0.6), (PB_S1, 0.6), (PB_S1, -PB_PROF), (PB_S0, -PB_PROF))])
    return shapely.union_all([poligono_castelo().buffer(0.5), torre_pl, poligono_muralha(0.3), pb,
                              shapely.Polygon(TORRE_SE).buffer(0.3), shapely.Polygon(PLAT_NO).buffer(0.3),
                              shapely.Polygon(JUNTA_NO).buffer(0.3), shapely.Polygon(_barb_poligono()).buffer(0.3),
                              shapely.Polygon(BARB_NASC).buffer(0.3)])


def casas_lidar(mon, osm):
    """Plantas das casas que o OSM não tem (à volta do castelo faltam muitas): manchas da classe 6 do LiDAR (edifícios)
    com mais de 2,5 m acima do chão, partidas onde o telhado salta mais de 1,5 m (casas de alturas diferentes)."""
    from rasterio import features
    from rasterio.transform import Affine
    h = MDS - MDT
    ed = (CLS == 6) & (h > 2.5)
    ed = ndi.binary_opening(ed, iterations=1)
    salto = (ndi.maximum_filter(MDS, 3) - ndi.minimum_filter(MDS, 3)) > 1.5
    nucleo = ed & ~salto
    lab, k = ndi.label(nucleo)
    # as células de salto vão para a casa vizinha mais próxima
    _, (ii, jj) = ndi.distance_transform_edt(lab == 0, return_indices=True)
    lab = np.where(ed, lab[ii, jj], 0)
    tr = Affine(LP, 0, LX0 - LP / 2, 0, LP, LY0 - LP / 2)
    out = []
    excl = shapely.union_all([mon.buffer(0.8), osm.buffer(0.6), RUAS_C])
    caixa = DISCO.buffer(-0.3)
    for geo, val in features.shapes(lab.astype(np.int32), mask=lab > 0, transform=tr):
        p = shapely.geometry.shape(geo).buffer(0)
        p = p.intersection(caixa).difference(excl).difference(RECUO_PB)
        for q in (p.geoms if p.geom_type in ("MultiPolygon", "GeometryCollection") else [p]):
            if q.geom_type != "Polygon" or q.area < 12:
                continue
            q = q.buffer(0.4, join_style="mitre").buffer(-0.4, join_style="mitre").simplify(0.45)
            if q.geom_type == "Polygon" and q.area >= 12:
                out.append(q)
    return out


def _casa(m, p):
    interior = p.buffer(-0.6)
    if interior.is_empty:
        return False
    minx, miny, maxx, maxy = interior.bounds
    gx, gy = np.meshgrid(np.arange(minx, maxx, 0.5), np.arange(miny, maxy, 0.5))
    dentro = shapely.contains_xy(interior, gx.ravel(), gy.ravel())
    if dentro.sum() < 4:
        return False
    zs = amostra(MDS, LX0, LY0, LP, gx.ravel()[dentro], gy.ravel()[dentro])
    zt = amostra(MDT, LX0, LY0, LP, gx.ravel()[dentro], gy.ravel()[dentro])
    chao = float(np.percentile(zt, 10))
    cume = float(np.percentile(zs, 92))
    cornija = float(np.percentile(zs, 25))
    if cume - chao < 2.5:
        return False
    cornija = min(max(cornija, chao + 2.6), cume - 0.4)
    base = np.array(p.exterior.coords)[:-1]
    if shapely.Polygon(base).exterior.is_ccw is False:
        base = base[::-1]
    rec = (cume - cornija) / math.tan(math.radians(28))
    top = p.buffer(-rec, join_style="mitre")
    if top.is_empty or top.geom_type != "Polygon" or rec < 0.3 or p.convex_hull.area > 1.25 * p.area or len(base) > 14:
        # plantas recortadas ou muito irregulares: volume de cobertura plana a meia altura do telhado
        zc = cornija + 0.5 * (cume - cornija)
        m.prisma(base, chao - 0.8, zc, 0, topo=False)
        m.face([(*q, zc) for q in base], 0)
        return True
    m.prisma(base, chao - 0.8, cornija, 0, topo=False)
    tb = np.array(top.exterior.coords)[:-1]
    if not shapely.Polygon(tb).exterior.is_ccw:
        tb = tb[::-1]
    kd = cKDTree(tb)
    _, j = kd.query(base)
    for i in range(len(base)):
        a, b = base[i], base[(i + 1) % len(base)]
        ja, jb = j[i], j[(i + 1) % len(base)]
        seq = [ja]
        k = ja
        while k != jb and len(seq) < len(tb) + 1:
            k = (k + 1) % len(tb)
            seq.append(k)
        if len(seq) > len(tb):
            seq = [ja, jb]
        m.face([(*a, cornija), (*b, cornija)] + [(*tb[s], cume) for s in seq[::-1]], 0)
    m.face([(*q, cume) for q in tb], 0)
    return True


CASAS = []  # plantas das casas (para as copas das árvores não lhes entrarem)


# 1.0 (volta 1): a casa do OSM encostada a sul da Porta de Baixo chegava à face de fora do bloco e tapava-lhe a
# metade sul na V12 (onde se mede o M04) e na V11; nas fotos 68 e 72 o bloco tem silharia à vista até ao cunhal
# sul e a casa fica recuada. Tira-se às casas uma faixa de 3 m a sul do bloco, da rua até 3 m para dentro.
RECUO_PB = shapely.Polygon([PB_O + PB_T * s_ + PB_N * d_ for s_, d_ in
                            ((PB_S0 - 3.0, 8.0), (PB_S0 + 0.1, 8.0), (PB_S0 + 0.1, -PB_PROF - 3.0), (PB_S0 - 3.0, -PB_PROF - 3.0))])


# 0.8 (pedido do Tiago sobre as ruas): as casas não entram nas ruas medidas no LiDAR (ruas.py). Na 0.7 as manchas
# da classe 6 juntavam as casas dos dois lados das ruelas por cima dos beirados e tapavam a Rua Direita.
RUAS_C = corredores_ruas()


def construir_envolvente(mon):
    """Casas à volta em volumes simples: plantas do OSM e, onde o OSM não as tem, do LiDAR; recortadas pela maqueta,
    pelo monumento e pelas ruas; cornija e cume medidos no MDS, telhado de águas por recuo da planta. Um só cinzento."""
    caixa = DISCO.buffer(-0.3)
    m = Malha(["cinza_viz"])
    plantas = []
    for f in F["edificios"]:
        g = shapely.geometry.shape(f["geometria"])
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda x: x.area)
        if g.geom_type != "Polygon" or g.area < 6:
            continue
        g = g.buffer(0)
        if g.intersection(mon).area > 0.5 * g.area:
            continue  # a torre, a cerca e a muralha também estão no OSM como edifícios
        g = g.intersection(caixa).difference(mon).difference(RECUO_PB).difference(RUAS_C)
        for p in (g.geoms if g.geom_type in ("MultiPolygon", "GeometryCollection") else [g]):
            if p.geom_type == "Polygon" and p.area >= 6:
                plantas.append(p.simplify(0.3))
    osm = shapely.union_all(plantas) if plantas else shapely.Polygon()
    n_osm = len(plantas)
    plantas += casas_lidar(mon, osm)
    n = sum(_casa(m, p) for p in plantas)
    CASAS.extend(plantas)
    print("casas", n, "(OSM", n_osm, ")")
    MEDIDAS["casas"] = {"total": n, "osm": n_osm}
    m.objeto("envolvente", "envolvente", GRUPOS["Envolvente"], uv=2.0, recalc=False)  # faces já orientadas para fora


def construir_arvores(mon):
    """Árvores: máximos locais da vegetação (classes 3 a 5) dentro da maqueta, fora do monumento, com a altura e o raio
    da copa do LiDAR. 0.7 (9 dez. 2026, pedido do Tiago sobre as árvores): já não são bolas lisas, são as árvores do
    kit (kit/arvores.py): tronco e ramos à vista e copa de tufos com folhagem recortada; as copas muito mais altas do
    que largas como coníferas estreitas (ciprestes). A folga à obra é a de
    kit.cena.Obra (encolhe ou retira as copas que entrariam nos muros e nas casas), além da folga em planta de antes."""
    h = MDS - MDT
    veg = (CLS >= 3) & (CLS <= 5) & (h > 2.0)
    veg = ndi.binary_opening(veg, iterations=1)
    hs = ndi.gaussian_filter(np.where(veg, h, 0.0), 1.2)
    # 0.7: as copas de fora da base já não apagam os máximos de dentro (três árvores junto à borda ficavam debaixo do
    # arvoredo alto de fora do disco)
    yy_, xx_ = np.mgrid[0:hs.shape[0], 0:hs.shape[1]]
    hs = np.where(np.hypot(LX0 + xx_ * LP - BASE_C[0], LY0 + yy_ * LP - BASE_C[1]) <= BASE_R - 2, hs, 0.0)
    topo = (hs == ndi.maximum_filter(hs, size=13)) & veg & (hs > 3.0)
    lab, k = ndi.label(topo)
    mon_l = mon.buffer(1.0)
    obst = shapely.union_all([mon] + CASAS)
    lista = []
    for (r, c) in ndi.center_of_mass(topo, lab, range(1, k + 1)):
        r, c = int(round(r)), int(round(c))
        x, y = LX0 + c * LP, LY0 + r * LP
        if math.hypot(x - BASE_C[0], y - BASE_C[1]) > BASE_R - 2:
            continue
        if mon_l.contains(shapely.Point(x, y)):
            continue  # pontos de vegetação sobre o monumento (muros com ervas, a torre): não são árvores
        zt, zc = MDT[r, c], MDS[r, c]
        alt = zc - zt
        rad = float(np.clip(np.sqrt(veg[max(r - 10, 0):r + 11, max(c - 10, 0):c + 11].sum() * 0.25 / math.pi), 1.3, 5.5))
        # a copa (até 1,1 raios do centro) não entra no monumento nem nas casas
        dist = obst.distance(shapely.Point(x, y))
        rad = min(rad, (dist - 0.3) / 1.1)
        rad = min(rad, (BASE_R - 0.3 - math.hypot(x - BASE_C[0], y - BASE_C[1])) / 1.1)  # a copa não sai da base
        if rad < 1.0:
            continue
        # ciprestes: as copas muito mais altas do que largas (os dois ciprestes de Leyland da foto 68, a sul da Porta
        # de Baixo, ficam a 71-73 m do centro, já na borda da base, e não entram; ver o LEIAME)
        cipreste = math.hypot(x - PB_O[0], y - PB_O[1]) < 14.0
        tipo = "conifera" if cipreste else arvores.tipo_pela_forma(alt, rad)
        if tipo == "conifera":
            rad = min(rad, max(1.1, alt * 0.2))
        lista.append({"x": x, "y": y, "z": float(zt), "h": float(alt), "raio": rad, "tipo": tipo})
    info = arvores.plantar(lista, obra=Obra(), pai=GRUPOS["Vegetacao"], semente=1170)
    print("árvores", info["plantadas"], "retiradas", info["retiradas"], "encolhidas", info["encolhidas"],
          "triângulos", info["triangulos"])
    MEDIDAS["arvores"] = info["plantadas"]
    MEDIDAS["arvores_kit"] = {k_: info[k_] for k_ in ("plantadas", "retiradas", "encolhidas", "triangulos", "lista")}


# ---------------------------------------------------------------- construção

print("terreno…")
construir_terreno()
print("torre…")
torre()
escada_metalica()
print("cerca…")
cerca()
postigos()
escadas()
torres_cerca()
cisterna()
alicerces()
barbaca()
matacao_cerca()
print("muralha…")
muralha()
PC_C, PC_Z = porta_carvalho()
porta_baixo()
print("envolvente…")
MON = monumento_pl()
construir_envolvente(MON)
construir_arvores(MON)

# medidas de conferência
PT = np.load(AQUI / "dados" / "torre.npz")["pontos"]
uvp = np.stack([PT[:, :2] @ EU, PT[:, :2] @ EV], 1)
dentro = (np.abs(uvp[:, 0]) < A + 0.8) & (np.abs(uvp[:, 1]) < A + 0.8) & ~np.isin(PT[:, 3], (3, 4, 5))  # sem pontos soltos de 'vegetação'
MEDIDAS["torre"] = {"ponto_mais_alto": round(float(PT[dentro, 2].max()), 2), "planta_corpo": 2 * A, "planta_parapeito": 2 * (A + SAL),
                    "chao": CHAO_T, "altura_ate_ameias_sse": round(Z_AMEIA - CHAO_T["SSE"], 2),
                    "altura_ate_pontas_sse": round(Z_PONTA - CHAO_T["SSE"], 2), "azimute_faces": [63.3, 153.3]}
MEDIDAS["cerca"] = {"adarve_norte": round(adarve_az(0), 2), "adarve_sul": round(adarve_az(230), 2),
                    "diametro_ns": round(rout_az(0) + rout_az(180), 1), "diametro_eo": round(rout_az(90) + rout_az(270), 1),
                    "recinto_m2": round(poligono_recinto().area),
                    "viragem_max_dentro": round(float(_viragem(RIN_C)[(AZ_C < 176) | (AZ_C > 200)].max()), 2),
                    "viragem_max_fora": round(float(_viragem(ROUT_C)[(AZ_C < 176) | (AZ_C > 200)].max()), 2)}


def _olhar(x, y, up=0.35):
    d = unit((x, y))
    return [round(float(d[0]), 2), up, round(float(-d[1]), 2)]


_pb = Plano(PB_O, PB_T, PB_N)
_pne, _pn = pt_cerca(55, rin_az(55) - 1.0), pt_cerca(345, rin_az(345) - 1.0)
_porta = FACES["NNO"].xy(PORTA_S, 0.6)
MEDIDAS["ancoras"] = {
    "torre": _anc(0, 0, 212.5),
    "coroamento": _anc(*W(-A - 0.6, -A - 0.6), 210.6),
    "porta_torre": _anc(*_porta, 199.0),
    "cerca": _anc(*pt_cerca(300, rout_az(300) + 0.5), 196.0),
    "escadas": _anc(*_pne, 197.5),
    "torres_cerca": _anc(28.0, -14.5, 199.0),
    "cisterna": _anc(-6.2, 21.5, 193.6),
    "porta_castelo": _anc(-3.0, -31.0, 192.8),
    "muralha": _anc(X_V[40], Y_V[40], T_V[40] + 2.0),
    "porta_baixo": _anc(*_pb.xy(0, 0.3), PB_TOPO + 1.8),
    "porta_carvalho": _anc(PC_C[0], PC_C[1], PC_Z + 1.8),
}
MEDIDAS["olhar"] = {
    "coroamento": _olhar(*(W(-1, -1)), 0.2),
    "porta_torre": _olhar(*FACES["NNO"].n, 0.3),
    "escadas": _olhar(*(CENTRO - _pne), 0.3),
    "torres_cerca": _olhar(1, -0.6, 0.35),
    "porta_castelo": _olhar(0, 1, 0.8),
    "muralha": _olhar(0.2, 1, 0.35),
    "porta_baixo": _olhar(*PB_N, 0.2),
    "porta_carvalho": _olhar(0, 1, 0.3),
}
from kit import polyhaven  # noqa: E402
MEDIDAS["texturas_polyhaven"] = polyhaven.aplicar()  # madeira, ferro, telha, reboco e chão com fotos (21 dez. 2026)
MEDIDAS["texturas_foto"] = fontes_fotos()  # créditos das fotos de pedra, telha e rocha
(AQUI / "dados" / "medidas.json").write_text(json.dumps(MEDIDAS, ensure_ascii=False, indent=1))
print(json.dumps({k: v for k, v in MEDIDAS.items() if k not in ("ancoras", "olhar")}, ensure_ascii=False))

# ---------------------------------------------------------------- exportação

SAIDA.mkdir(parents=True, exist_ok=True)
(AQUI / "saida").mkdir(exist_ok=True)
glb = AQUI / "saida" / "melgaco-bruto.glb"
props = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
opcoes = dict(filepath=str(glb), export_format="GLB", export_extras=True, export_yup=True, export_apply=True,
              export_image_format="JPEG", export_jpeg_quality=85)
if "export_vertex_color" in props:
    opcoes["export_vertex_color"] = "ACTIVE"
if "export_active_vertex_color_when_no_material" in props:
    opcoes["export_active_vertex_color_when_no_material"] = True
if "--sem-glb" not in sys.argv:
    bpy.ops.export_scene.gltf(**{k: v for k, v in opcoes.items() if k in props})
    print("GLB:", glb, round(glb.stat().st_size / 1e6, 2), "MB")
    import subprocess  # noqa: E402
    final = SAIDA / "melgaco.glb"
    subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "draco", str(glb), str(final)], check=True)
    # texturas JPEG -> WebP (pipeline/kit/webp.py), sem tocar na geometria Draco
    subprocess.run([sys.executable, str(Path(__file__).resolve().parents[2] / "kit" / "webp.py"), str(final)], check=True)
    print("GLB Draco:", final, round(final.stat().st_size / 1e3), "kB")
if "--blend" in sys.argv:
    bpy.ops.wm.save_as_mainfile(filepath=str(AQUI / "saida" / "melgaco.blend"))

# ---------------------------------------------------------------- capa e vistas de verificação

if "--vistas" in sys.argv:
    from mathutils import Vector
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--amostras=")), 32))
    sc.cycles.use_denoising = True
    sc.view_settings.view_transform = "AgX"
    w = bpy.data.worlds.new("mundo")
    sc.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.62, 0.72, 0.86, 1)
    w.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.9
    sol = bpy.data.lights.new("sol", "SUN")
    sol.energy = 3.4
    sol.angle = math.radians(2)
    so = bpy.data.objects.new("sol", sol)
    sc.collection.objects.link(so)
    AZ_SOL = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--sol=")), 215))
    d = Vector((math.sin(math.radians(AZ_SOL)), math.cos(math.radians(AZ_SOL)), 0)) * math.cos(math.radians(48))
    d.z = math.sin(math.radians(48))
    so.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    cam = bpy.data.cameras.new("cam")
    co = bpy.data.objects.new("cam", cam)
    sc.collection.objects.link(co)
    sc.camera = co
    pasta = AQUI / "vistas"
    pasta.mkdir(exist_ok=True)
    SO = next((a_.split("=")[1].split(",") for a_ in sys.argv if a_.startswith("--so=")), None)
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 86

    def vista(nome, cam_xy, cam_z, alvo_xy, alvo_z, lente=35, res=(1000, 1000), destino=None, perto=0.1, orto=None):
        if SO and nome not in SO:
            return
        co.location = Vector((cam_xy[0], cam_xy[1], cam_z))
        alvo = Vector((alvo_xy[0], alvo_xy[1], alvo_z))
        co.rotation_euler = (alvo - co.location).to_track_quat("-Z", "Y").to_euler()
        if orto:
            cam.type = "ORTHO"
            cam.ortho_scale = orto
        else:
            cam.type = "PERSP"
            cam.lens = lente
        cam.clip_start = perto
        cam.clip_end = 3000
        sc.render.resolution_x, sc.render.resolution_y = res
        sc.render.filepath = str(destino or (pasta / f"{nome}.jpg"))
        bpy.ops.render.render(write_still=True)
        print("vista", nome)

    # capa: de sueste, do alto, com o castelo à frente e a muralha da vila atrás
    vista("capa", (75, -85), 258, (-22, 2), 188, lente=36, res=(1280, 800), destino=SAIDA / "capa.jpg")
    if "--capa" not in sys.argv:
        # m12: do alto, de sudoeste, com a torre no meio do recinto
        vista("m12_sudoeste", (-48, -62), 232, (2, 0), 194, lente=40, res=(1000, 615))
        # m11: drone a sul (um pouco a nascente), a olhar para norte
        vista("m11_sul", (14, -58), 238, (0, 2), 191, lente=30, res=(1110, 610))
        # m09: torre de baixo, do sueste do recinto (faces SSE à esquerda e ENE à direita)
        vista("m09_torre", tuple(W(5.5, -11.5)), 191.6, tuple(W(-0.5, 0)), 203.0, lente=17, res=(730, 1300), perto=0.3)
        # m03: do recinto a norte, a olhar para SSE (porta e escada metálica na face NNO)
        vista("m03_norte", (-4.0, 24.5), 197.6, (1.0, -2.0), 197.0, lente=24, res=(1264, 632), perto=0.3)
        # m02: de sul-sudoeste, do alto da muralha a sul, a olhar para NNE
        vista("m02_sul", (-14.0, -28.0), 197.0, (2.0, 4.0), 197.0, lente=24, res=(1000, 628), perto=0.3)
        # m05: do alto da torre a olhar para sul (entrada e barbacã)
        vista("m05_entrada", tuple(W(0.0, -4.55)), 209.1, (-3.0, -31.0), 188.0, lente=26, res=(730, 1300), perto=0.3)
        # m06: Porta de Baixo de fora (poente)
        vista("m06_porta_baixo", tuple(PB_O + PB_N * 9.5 + PB_T * 0.6), 178.9, tuple(PB_O), 180.6, lente=28, res=(800, 920), perto=0.3)
        # muralha da vila, de noroeste, do alto
        vista("vila_noroeste", (-112, 62), 222, (-62, 8), 184, lente=34, res=(1200, 800))
        vista("porta_carvalho", (PC_C[0] - 1, PC_C[1] + 8), 186.8, (PC_C[0], PC_C[1]), 187.0, lente=28, res=(900, 700), perto=0.3)
        vista("barbaca", (-2.0, -46.0), 199.0, (-3.0, -31.0), 189.0, lente=30, res=(1000, 750), perto=0.3)
        vista("torre_se", (45.0, -30.0), 203.0, (27.0, -14.0), 192.0, lente=30, res=(1000, 750), perto=0.3)
        # planta (ortográfica, norte para cima), para comparar com o ortofotomapa
        co.location = Vector(((X0 + X1) / 2, (Y0 + Y1) / 2, 400))
        co.rotation_euler = (0, 0, 0)
        cam.type = "ORTHO"
        cam.ortho_scale = X1 - X0
        sc.render.resolution_x, sc.render.resolution_y = 1580, 860
        sc.render.filepath = str(pasta / "topo.jpg")
        if not SO or "topo" in SO:
            bpy.ops.render.render(write_still=True)
