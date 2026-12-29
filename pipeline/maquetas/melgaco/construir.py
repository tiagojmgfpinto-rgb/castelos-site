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
- a envolvente (pecas/env.py): o chão por classes, os afloramentos do pátio, a muralha da vila com a porta norte (Rua do
  Carvalho) e a Porta de Baixo pedra a pedra, o caminho e as escadarias a norte e nascente, as casas em volumes simples de
  um só cinzento e as plantas por instâncias.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # pipeline/, para o kit comum
from kit.geometria import normais, amostra, quad, _anc  # noqa: E402
from kit.texturas import fbm, textura_cubos, imagem  # noqa: E402
from kit.cena import cor_vertices, uv_mundo  # noqa: E402
from kit.fotos import textura_foto, fontes_fotos  # noqa: E402
from kit.silhares import textura_silhares, _fbm_periodico  # noqa: E402
from kit.materiais import MATS, material  # noqa: E402
from kit.arquitetura import aduelas, contorno_vao, parede, passagem, vao  # noqa: E402
from kit import telhas  # noqa: E402  (telha de canudo da torre)
from pecas import env  # noqa: E402  (chão, muralha da vila e portas, casas, exterior e plantas)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pecas.comum import MED, ChaoFeito, Malha as MalhaCastelo  # noqa: E402
from pecas import barbaca as pecas_barbaca, cerca as pecas_cerca, cisterna as pecas_cisterna, hera as pecas_hera, pedra as pedra_castelo, torre as torre_menagem, torres_cerca as pecas_torres_cerca  # noqa: E402

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]
CFG = json.loads((RAIZ / "src" / "data" / "maquetas" / "melgaco.json").read_text())
F = json.loads((AQUI / "dados" / "fontes.json").read_text())
MUR = json.loads((AQUI / "dados" / "muralhas.json").read_text())
SAIDA = RAIZ / "public" / "maquetas" / "melgaco"
LID = np.load(AQUI / "dados" / "lidar.npz")
LP, LX0, LY0 = float(LID["passo"]), float(LID["x0"]), float(LID["y0"])
MDT = LID["mdt"] / 100.0 + float(LID["base"])
# 1.0 (volta 1, condição G16): base redonda, como manda o Tiago (Almeida, 10 nov. 2026), em vez do retângulo de
# 158 × 86 m da 0.5. O disco tem o castelo, a muralha da vila e a Porta de Baixo dentro, e cabe na grelha do
# LiDAR e da ortofoto (x -140..60, y -80..60).
BASE_C, BASE_R = env.ep.BASE_C, env.ep.BASE_R
X0, X1, Y0, Y1 = BASE_C[0] - BASE_R, BASE_C[0] + BASE_R, BASE_C[1] - BASE_R, BASE_C[1] + BASE_R


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


def cota(x, y):
    """Chão (MDT de 50 cm)."""
    return amostra(MDT, LX0, LY0, LP, x, y)


# ---------------------------------------------------------------- referencial da torre (medido no LiDAR)
# O retângulo mínimo dos pontos do topo dá as faces a 63,3° e 153,3° de azimute: u = ao longo do azimute 63,3°
# (ENE), v = azimute 333,3° (NNO). O centro da torre é a origem da cena.
ROT = math.radians(26.7)
EU = np.array([math.cos(ROT), math.sin(ROT)])
EV = np.array([-math.sin(ROT), math.cos(ROT)])
CHAO_T = {"NNO": 191.1, "OSO": 190.3, "ENE": 190.5, "SSE": 190.2}  # chão junto a cada face (LiDAR)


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
material("cantaria_lisa", (0.63, 0.61, 0.56), 0.85)
material("intradorso", (0.34, 0.33, 0.31), 0.95)
material("sombra", (0.06, 0.055, 0.05), 1.0)
# folha da porta alta da torre: vermelho vivo (fotografia c38, "Melgaço Castle (12163275254)"; revisão do perito)
material("madeira", (0.42, 0.17, 0.16), 0.75)
material("madeira_postigo", (0.35, 0.23, 0.15), 0.8)  # folhas das portas da traição (#5a3a26, fotografias)
material("ferro", (0.16, 0.16, 0.17), 0.5)
# 0.7 (9 dez. 2026, pedido do Tiago sobre as telhas): telha de canudo com relevo do kit (kit/telhas.py, a de Guimarães)
# no lugar da foto plana roof_09, com a mesma cor média (#b06a4c, a que a roof_09 dava; L03: canudo vermelho); u ao
# longo do beirado e v a subir a água (telhas.uv_pendente), 3 m por imagem; cumeeiras de meia-cana nas tacaniças
telhas.material_telha("telha", (0.69, 0.415, 0.296), semente=11, liquen=0.06)
material("telha_cumeeira", (0.62, 0.38, 0.28), 0.8)
TEX, ALT = textura_cubos()
material("calcada", (1, 1, 1), 0.92, imagem("calcada", TEX), normal=imagem("calcada_n", normais(ALT, 1.5)), forca=0.5)
TEX, ALT = textura_foto("rock_01", n=512, metros=2.0, cor=(0.66, 0.65, 0.61), contraste=1.2, liquen=0.12, semente=25)
material("rocha", (1, 1, 1), 0.85, imagem("rocha", TEX), normal=imagem("rocha_n", normais(ALT, 2.0)), forca=0.6)
# casas vizinhas: um só cinzento claro, sem cor nem textura, para o destaque ficar todo no castelo
material("cinza_viz", (0.74, 0.74, 0.73), 0.9)
material("base", (0.33, 0.26, 0.20), 0.95)

MEDIDAS = {}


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
    return Plano(W(*(nuv * off)), W(*tuv), W(*nuv))


# face NNO à altura do patamar da escada metálica (o corpo tem um ligeiro talude: pecas/torre.py)
FACES = {"NNO": face_torre((0, 1), 4.335)}


# ---------------------------------------------------------------- torre de menagem

PORTA_S = 0.45           # eixo da porta alta (s da face NNO, para poente do eixo da torre)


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



def poligono_recinto(r_menos=0.0):
    return shapely.Polygon([pt_cerca(a, rin_az(a) - r_menos) for a in AZ_C])


def poligono_castelo():
    return shapely.Polygon([pt_cerca(a, rout_az(a)) for a in AZ_C])


# ---------------------------------------------------------------- construção

# --pecas=torre,cerca,…: só essas peças, para ver depressa (grava saida/melgaco-bruto.glb e não toca no publicado)
PECAS = next((a_.split("=")[1].split(",") for a_ in sys.argv if a_.startswith("--pecas=")), None)


def fazer(nome, *funcoes):
    if PECAS is None or nome in PECAS:
        print(nome + "…", flush=True)
        for fn in funcoes:
            fn()


pedra_castelo.fazer_materiais()
ENV = env.Contexto(MATS, GRUPOS, MEDIDAS, poligono_recinto(), poligono_castelo(),
                   shapely.Polygon([W(a_ * torre_menagem.A, b_ * torre_menagem.A) for a_, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
fazer("terreno", lambda: env.construir(ENV))
if PECAS is None or "terreno" in PECAS:
    cota = ENV.chao   # o pé das peças do castelo assenta no chão que se vê, não no MDT cru (até 1,3 m mais alto)
    MalhaCastelo.CHAO = ChaoFeito(GRUPOS["Terreno"])       # o castelo não grava pedra toda debaixo da terra
fazer("torre", lambda: torre_menagem.torre(MATS, GRUPOS["Torre"]), escada_metalica)
CERCA = pecas_cerca.Cerca(cota, rin_az, rout_az, MATS, GRUPOS["Muralhas"])
fazer("cerca", lambda: MEDIDAS.update(cerca_pecas=CERCA.fazer()))
fazer("torres_cerca", lambda: MEDIDAS.update(pecas_torres_cerca.torres_cerca(cota, CERCA, MATS, GRUPOS["Muralhas"])))
# no grupo da vegetação: o visor lê as instâncias na origem e, no grupo das muralhas, a câmara abria longe de mais
fazer("hera", lambda: MEDIDAS.update(hera=pecas_hera.hera(MATS, GRUPOS["Vegetacao"])))
fazer("cisterna", lambda: pecas_cisterna.cisterna(cota, MATS, GRUPOS["Muralhas"]))
fazer("barbaca", lambda: MEDIDAS.update(barbaca=pecas_barbaca.barbaca(cota, CERCA, MATS, GRUPOS["Muralhas"])))

# medidas de conferência
PT = np.load(AQUI / "dados" / "torre.npz")["pontos"]
uvp = np.stack([PT[:, :2] @ EU, PT[:, :2] @ EV], 1)
dentro = (np.abs(uvp[:, 0]) < 5.2) & (np.abs(uvp[:, 1]) < 5.2) & ~np.isin(PT[:, 3], (3, 4, 5))  # sem pontos soltos de 'vegetação'
MEDIDAS["torre"] = {"ponto_mais_alto": round(float(PT[dentro, 2].max()), 2), "planta_corpo": 2 * torre_menagem.A, "planta_parapeito": 2 * torre_menagem.R,
                    "chao": CHAO_T, "altura_ate_ameias_sse": round(torre_menagem.Z_AMEIA - CHAO_T["SSE"], 2),
                    "altura_ate_pontas_sse": round(torre_menagem.Z_PONTA - CHAO_T["SSE"], 2), "azimute_faces": [63.3, 153.3]}
MEDIDAS["cerca"] = {"adarve_norte": round(adarve_az(0), 2), "adarve_sul": round(adarve_az(230), 2),
                    "diametro_ns": round(rout_az(0) + rout_az(180), 1), "diametro_eo": round(rout_az(90) + rout_az(270), 1),
                    "recinto_m2": round(poligono_recinto().area),
                    "viragem_max_dentro": round(float(_viragem(RIN_C)[(AZ_C < 176) | (AZ_C > 200)].max()), 2),
                    "viragem_max_fora": round(float(_viragem(ROUT_C)[(AZ_C < 176) | (AZ_C > 200)].max()), 2)}


def _olhar(x, y, up=0.35):
    d = unit((x, y))
    return [round(float(d[0]), 2), up, round(float(-d[1]), 2)]


_pne, _pn = pt_cerca(55, rin_az(55) - 1.0), pt_cerca(345, rin_az(345) - 1.0)
_porta = FACES["NNO"].xy(PORTA_S, 0.6)
MEDIDAS["ancoras"] = {
    "torre": _anc(0, 0, 212.5),
    "coroamento": _anc(*W(-5.0, -5.0), 210.6),
    "porta_torre": _anc(*_porta, 199.0),
    "cerca": _anc(*pt_cerca(300, rout_az(300) + 0.5), 196.0),
    "escadas": _anc(*_pne, 197.5),
    "torres_cerca": _anc(28.0, -14.5, 199.0),
    "cisterna": _anc(-6.2, 21.5, 193.6),
    "porta_castelo": _anc(-3.0, -31.0, 192.8),
    **{k_: _anc(*p_) for k_, p_ in env.ancoras().items()},
}
MEDIDAS["olhar"] = {
    "coroamento": _olhar(*(W(-1, -1)), 0.2),
    "porta_torre": _olhar(*FACES["NNO"].n, 0.3),
    "escadas": _olhar(*(CENTRO - _pne), 0.3),
    "torres_cerca": _olhar(1, -0.6, 0.35),
    "porta_castelo": _olhar(0, 1, 0.8),
    "muralha": _olhar(0.2, 1, 0.35),
    "porta_baixo": _olhar(*env.vila.face_pb().n, 0.2),
    "porta_carvalho": _olhar(0, 1, 0.3),
}
from kit import polyhaven  # noqa: E402
MEDIDAS["texturas_polyhaven"] = polyhaven.aplicar(excluir=("chao_calcada", "chao_terra"))  # madeira, ferro e telha com fotos; o chão tem as cores medidas
MEDIDAS["texturas_foto"] = fontes_fotos()  # créditos das fotos de pedra, telha e rocha
if PECAS is None:
    (AQUI / "dados" / "medidas.json").write_text(json.dumps(MEDIDAS, ensure_ascii=False, indent=1))
print(json.dumps({k: v for k, v in MEDIDAS.items() if k not in ("ancoras", "olhar")}, ensure_ascii=False))

# ---------------------------------------------------------------- exportação

SAIDA.mkdir(parents=True, exist_ok=True)
(AQUI / "saida").mkdir(exist_ok=True)
(AQUI / "saida" / "verificar.json").write_text(json.dumps(env.verificacao(ENV)) if hasattr(ENV, "chao") else "{}")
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
    if PECAS is not None:
        sys.exit()
    import subprocess  # noqa: E402
    final = SAIDA / "melgaco.glb"
    # as plantas repetidas passam a instâncias; o bruto, com cada planta no seu nó, é o que o tecnico.py mede
    inst = AQUI / "saida" / "melgaco-instancias.glb"
    print("instâncias:", env.vegetacao.PL.instanciar(glb, inst))
    # grelha de 16 bits comum a toda a cena: cada peça com a sua abria frestas entre as classes do chão
    subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "draco", str(inst), str(final), "--quantize-position", "16",
                    "--quantization-volume", "scene", "--quantize-texcoord", "14"], check=True)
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
        vista("m06_porta_baixo", tuple(env.vila.face_pb().pos(env.vila.PB_CU + 0.6, 0, 9.5)[:2]), 178.9, tuple(env.vila.face_pb().pos(env.vila.PB_CU, 0, 0)[:2]), 180.6, lente=28, res=(800, 920), perto=0.3)
        # muralha da vila, de noroeste, do alto
        vista("vila_noroeste", (-112, 62), 222, (-62, 8), 184, lente=34, res=(1200, 800))
        vista("porta_carvalho", (-49.4, 38.7), 186.8, (-48.4, 30.7), 187.0, lente=28, res=(900, 700), perto=0.3)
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
