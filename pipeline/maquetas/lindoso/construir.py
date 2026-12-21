"""Constrói a maqueta 3D do Castelo de Lindoso e dos espigueiros (estado atual) em Blender e exporta-a para
public/maquetas/lindoso/lindoso.glb (glTF binário com Draco).

Corre com o módulo bpy (Blender 5.2) instalado em Python 3.13:
    pip install bpy==5.2.3 numpy scipy shapely pillow rasterio
    python pipeline/maquetas/lindoso/construir.py            # GLB
    python pipeline/maquetas/lindoso/construir.py --vistas   # GLB + capa + vistas de verificação

Dados (em dados/): lidar.npz, superficie.npz e torre.npz (lidar.py: LiDAR 2025 da DGT, folha 194545),
muralhas.json (tracar.py: os muros traçados no LiDAR), orto.jpg (ortofoto.py: ortofotomapa 2021 da DGT),
fontes.json (recolher.py: plantas, ruas e espigueiros do OSM via Overture).

O que se modela, e de onde vem:
- a torre de menagem, rodada 64,25° (as faces olham a ENE, NNO, OSO e SSE), com a planta e as cotas do LiDAR e o
  coroamento das fotografias: sete merlões de remate piramidal por face, contando os dos cunhais, telhado de
  quatro águas de telha por dentro do parapeito, a janela da face SSE, a porta e as seteiras;
- os muros do castelo como o LiDAR os mede (tracar.py): a cerca medieval, com c. 6 m acima do pátio, a muralha
  abaluartada do século XVII à volta, com os baluartes e as lices, e o revelim a norte; faces a prumo do chão de
  fora ao topo medido, em cantaria na cerca e em alvenaria na muralha abaluartada;
- a torre da porta, a sul, com a passagem em arco de volta perfeita, a Porta Norte na ponta poente da cortina
  norte, o postigo ao pé da torre, as guaritas e os edifícios do museu no pátio;
- os espigueiros (c. 60, do LiDAR e do OSM), cada um com os pés e as mesas de granito, o corpo de esteios e
  grades, as empenas, o telhado de lajes e a cruz ou o pináculo nos topos;
- as casas à volta em volumes simples de um só cinzento, as ruas, os afloramentos de granito e as árvores do
  LiDAR (nenhuma sobre o monumento).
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
import shapely.ops
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]
sys.path.insert(0, str(AQUI))
from comum import (ALA_OESTE, ALA_SUL, CORREDOR, EIXO_PORTA_SUL, EXCLUIR_MUROS, LAT0, LON0, MEIA_TORRE, PASSAGEM_SUL, PORTA_CERCA_SUL,  # noqa: E402
                   PORTA_NORTE, POSTIGO, ROT_TORRE, TORRE_DA_PORTA, ZONA_CASTELO, _bloco)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # pipeline/, para o kit comum
from degraus import topo_degraus  # noqa: E402
from kit.geometria import normais, amostra, quad, arco_pts, ogiva, orientar, _sd, _anc  # noqa: E402
from kit.texturas import ruido, fbm, textura_cantaria, textura_cubos, textura_rocha, textura_telha, textura_terra, imagem  # noqa: E402
from kit.fotos import textura_foto, fontes_fotos  # noqa: E402
from kit.silhares import textura_silhares  # noqa: E402
from kit.cena import Obra, uv_mundo  # noqa: E402
from kit.materiais import MATS, malha_rapida, material  # noqa: E402
from kit.arquitetura import aduelas, contorno_vao, guarda, parede, passagem, vao  # noqa: E402

_cfg = RAIZ / "src" / "data" / "maquetas" / "lindoso.json"
CFG = json.loads(_cfg.read_text()) if _cfg.exists() else {"origem": {"lat": LAT0, "lon": LON0}, "variante": "estado-atual", "versao": "0.1"}
F = json.loads((AQUI / "dados" / "fontes.json").read_text())
MUR = json.loads((AQUI / "dados" / "muralhas.json").read_text())
SAIDA = RAIZ / "public" / "maquetas" / "lindoso"
LID = np.load(AQUI / "dados" / "lidar.npz")
LP, LX0, LY0 = float(LID["passo"]), float(LID["x0"]), float(LID["y0"])
MDT = LID["mdt"] / 100.0 + float(LID["base"])
MDS = LID["mds"] / 100.0 + float(LID["base"])
CLS = LID["classe"]
SUPF = np.load(AQUI / "dados" / "superficie.npz")
SP, SX0, SY0 = float(SUPF["passo"]), float(SUPF["x0"]), float(SUPF["y0"])
SUP = SUPF["z"] / 100.0 + float(SUPF["base"])
ORTO = np.asarray(Image.open(AQUI / "dados" / "orto.jpg").convert("RGB"), float) / 255.0  # 25 cm, norte em cima
OX0, OY1, OP = -130.0, 70.0, 0.25

X0, X1, Y0, Y1 = -124.0, 74.0, -156.0, 64.0  # a maqueta: 198 × 220 m, do castelo aos espigueiros
rng = np.random.default_rng(1258)

# ---------------------------------------------------------------- referencial da torre (medido no LiDAR)
# As faces da torre olham a 64,25° (ENE), 334,25° (NNO), 244,25° (OSO) e 154,25° (SSE): u = azimute 64,25°,
# v = azimute 334,25°. O centro da torre é a origem da cena.
_r = math.radians(ROT_TORRE)
EU = np.array([math.sin(_r), math.cos(_r)])
EV = np.array([-math.cos(_r), math.sin(_r)])
A = MEIA_TORRE


def W(u, v):
    """Ponto do referencial da torre (u, v) para a cena (x este, y norte)."""
    return EU * u + EV * v


# ---------------------------------------------------------------- utilidades
def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


def cota(x, y):
    """Chão (MDT de 50 cm)."""
    return amostra(MDT, LX0, LY0, LP, x, y)


def superficie(x, y):
    """O ponto mais alto das classes solo, edifícios e muros (sem vegetação), em células de 25 cm."""
    return amostra(SUP, SX0, SY0, SP, x, y, ordem=0)


# ---------------------------------------------------------------- ruído
# ---------------------------------------------------------------- ruído


# ---------------------------------------------------------------- malhas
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
        if vcor is not None:  # cor por vértice (patine da pedra), multiplicada pela textura
            co = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", co)
            cv = vcor(co.reshape(-1, 3))
            at = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
            at.data.foreach_set("color", np.concatenate([cv, np.ones((len(cv), 1))], 1).astype(np.float32).ravel())
        return ob


# ---------------------------------------------------------------- materiais e texturas


# ---------------------------------------------------------------- materiais e texturas


def textura_relva(n=512, metros=8.0, semente=7):
    """Relvado do recinto (fotografias: verde médio, com manchas amareladas e terra à vista nos carreiros)."""
    m_px = n / metros
    yy, xx = np.mgrid[0:n, 0:n]
    g = fbm(xx, yy, 1.2 * m_px, semente)
    g2 = fbm(xx, yy, 0.15 * m_px, semente + 5)
    base = np.array([0.36, 0.46, 0.22])
    amarelo = np.array([0.47, 0.52, 0.27])
    t = np.clip((g - 0.45) * 2.5, 0, 1)[..., None]
    tex = base * (1 - t) + amarelo * t
    tex = tex * (0.85 + 0.3 * g2[..., None])
    pinta = np.random.default_rng(semente).random((n, n))
    tex = np.where((pinta > 0.9)[..., None], tex * 1.15, tex)
    return np.clip(tex, 0, 1), g2


# ---------------------------------------------------------------- planos e vãos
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


def textura_tabuas(n=512, metros=2.0, semente=21):
    """Grades de madeira dos espigueiros: ripas verticais de c. 6 cm com frestas, madeira velha acinzentada."""
    r = np.random.default_rng(semente)
    m_px = n / metros
    yy, xx = np.mgrid[0:n, 0:n]
    larg = 0.085 * m_px
    k = (xx // larg).astype(int)
    f = (xx % larg) / larg
    tom = r.uniform(0.82, 1.15, k.max() + 1)[k]
    veio = fbm(xx * 0.3, yy * 4.0, 0.5 * m_px, semente + 2)
    base = np.array([0.50, 0.47, 0.42])
    tex = base * (tom * (0.85 + 0.3 * veio))[..., None]
    fresta = f > 0.72
    tex = np.where(fresta[..., None], np.array([0.06, 0.05, 0.045]), tex)
    liq = fbm(xx, yy, 0.2 * m_px, semente + 5)
    tex = np.where((liq > 0.7)[..., None], tex * 0.7 + 0.22, tex)
    return np.clip(tex, 0, 1), (~fresta).astype(float) * (0.8 + 0.2 * veio)


def textura_lajes(n=512, metros=2.0, semente=31):
    """Telhado de lajes de granito dos espigueiros: lajes em fiadas que descem a água, cinzentas, com musgo e
    líquenes (fotografias)."""
    r = np.random.default_rng(semente)
    m_px = n / metros
    yy, xx = np.mgrid[0:n, 0:n]
    alt_f = 0.42 * m_px
    fi = (yy // alt_f).astype(int)
    desl = (fi % 2) * 0.3 * m_px
    larg = 0.6 * m_px
    ci = ((xx + desl) // larg).astype(int)
    cel = fi * 1000 + ci
    tom = r.uniform(0.80, 1.12, cel.max() + 1)[cel]
    fy = (yy % alt_f) / alt_f
    fx = ((xx + desl) % larg) / larg
    base = np.array([0.50, 0.50, 0.47])
    tex = base * tom[..., None] * (0.86 + 0.28 * fbm(xx, yy, 0.4 * m_px, semente + 1))[..., None]
    borda = (fy > 0.9) | (fx < 0.03)
    tex = np.where(borda[..., None], tex * 0.45, tex)
    musgo = fbm(xx, yy, 0.5 * m_px, semente + 3)
    tex = np.where((musgo > 0.58)[..., None], tex * 0.55 + np.array([0.30, 0.34, 0.16]) * 0.45, tex)
    liq = fbm(xx, yy, 0.12 * m_px, semente + 6)
    tex = np.where((liq > 0.72)[..., None], tex * 0.5 + 0.40, tex)
    alt = (1 - fy) * (~borda)
    return np.clip(tex, 0, 1), alt


def textura_erva(n=512, metros=8.0, semente=17):
    """Erva do monte dos espigueiros: verde vivo com manchas mais amareladas (Street View e fotografias de drone)."""
    m_px = n / metros
    yy, xx = np.mgrid[0:n, 0:n]
    g = fbm(xx, yy, 1.5 * m_px, semente)
    g2 = fbm(xx, yy, 0.12 * m_px, semente + 5)
    palha = np.array([0.47, 0.50, 0.29])  # manchas amareladas
    verde = np.array([0.30, 0.45, 0.19])
    t = np.clip((g - 0.30) * 2.2, 0, 1)[..., None]
    tex = palha * (1 - t) + verde * t
    tex = tex * (0.82 + 0.36 * g2[..., None])
    return np.clip(tex, 0, 1), g2


# ---------------------------------------------------------------- cena

for _ob in list(bpy.data.objects):  # a cena de arranque do bpy traz um cubo, uma luz e uma câmara
    bpy.data.objects.remove(_ob)
RAIZ_OB = bpy.data.objects.new("Castelo_Lindoso", None)
bpy.context.scene.collection.objects.link(RAIZ_OB)
RAIZ_OB["origem_lat"], RAIZ_OB["origem_lon"] = CFG["origem"]["lat"], CFG["origem"]["lon"]
RAIZ_OB["variante"] = CFG["variante"]
RAIZ_OB["versao"] = CFG["versao"]
GRUPOS = {}
# "Muralhas_grupo" é o que o visor enquadra ao abrir (com os elementos com placa); o terreno chama-se "Terreno"
for g in ["Terreno", "Torre", "Muralhas", "Museu", "Espigueiros", "Envolvente", "Vegetacao"]:
    e = bpy.data.objects.new(g + "_grupo", None)
    bpy.context.scene.collection.objects.link(e)
    e.parent = RAIZ_OB
    GRUPOS[g] = e

# Granito de Lindoso nas fotografias: cinzento claro, um pouco quente ao sol, com muitos líquenes brancos e
# manchas escuras de musgo nas juntas. A torre e a cerca medieval são de silhares grandes em fiadas (0,35 a
# 0,55 m); a muralha abaluartada é de alvenaria miúda, mais cinzenta e com mais líquenes.
PAL_T = np.array([(0.615, 0.600, 0.565), (0.670, 0.655, 0.620), (0.545, 0.530, 0.500), (0.640, 0.605, 0.535),
                  (0.590, 0.585, 0.570)])
# Pedra: silhares desenhados um a um (kit.silhares, com o grão da foto de granito rock_01 da Poly Haven, CC0;
# créditos em medidas.json "texturas_foto"). Revisão do perito (13 nov.): a foto rodada punha as fiadas da cerca a
# prumo; o granito real é cinzento-claro neutro (#bebdb7–#cac5b9 nas fotos de sudoeste) com líquenes brancos e negros,
# aparelho pseudo-isódomo de juntas muito estreitas, sem argamassa (L. Fontes, p. 95), fiadas de 0,40–0,70 m e
# silhares de 0,6–1,4 m. Com uv=3,0 e escala=0,5 cada imagem cobre 6 m.
PAL_LINDOSO = [((1.0, 1.0, 1.0), 0.66), ((1.025, 1.0, 0.96), 0.16), ((0.97, 0.98, 1.0), 0.18)]
TEX, ALT = textura_silhares(n=1536, metros=6.0, fiada=(0.38, 0.60), comp=(0.6, 1.3), cor=(0.72, 0.705, 0.665), desvio=0.10,
                            paleta=PAL_LINDOSO, junta_m=0.008, junta_cor=(0.36, 0.35, 0.33), liquen=0.14,
                            escorrencias=0.35, semente=91)
material("cantaria_torre", (1, 1, 1), 0.9, imagem("cantaria_torre", TEX), normal=imagem("cantaria_torre_n", normais(ALT, 4.0)),
         forca=0.8, escala=0.5, vcor=True)
# cerca medieval: mais quente e um pouco mais clara que a torre (M02 #b6aa98, fotos 180 e 189 ao sol da tarde)
TEX, ALT = textura_silhares(n=1536, metros=6.0, fiada=(0.40, 0.70), comp=(0.6, 1.4), cor=(0.77, 0.73, 0.65), desvio=0.12,
                            paleta=PAL_LINDOSO, junta_m=0.008, junta_cor=(0.32, 0.34, 0.27), liquen=0.15,
                            escorrencias=0.35, irregular=0.02, semente=92)   # volta 2 (L11): musgo nas juntas
material("ferro_guarda", (0.62, 0.64, 0.64), 0.45)  # guardas galvanizadas do adarve (#9fa3a4)
material("muro_medieval", (1, 1, 1), 0.92, imagem("muro_medieval", TEX), normal=imagem("muro_medieval_n", normais(ALT, 4.0)),
         forca=0.9, escala=0.5, vcor=True)
PAL_M = np.array([(0.575, 0.565, 0.540), (0.650, 0.640, 0.610), (0.460, 0.450, 0.430), (0.600, 0.570, 0.510),
                  (0.530, 0.525, 0.510)])
TEX, ALT = textura_foto("old_stone_wall", metros=3.75, cor=(0.68, 0.66, 0.61), contraste=1.0, metros_foto=3.75,
                        liquen=0.12, semente=93)
material("alvenaria", (1, 1, 1), 0.95, imagem("alvenaria", TEX), normal=imagem("alvenaria_n", normais(ALT, 4.0)), forca=1.0, escala=0.8, vcor=True)
TEX, ALT = textura_silhares(n=1536, metros=6.0, fiada=(0.5, 0.9), comp=(0.6, 1.1), cor=(0.70, 0.69, 0.65), desvio=0.12,
                            paleta=PAL_LINDOSO, liquen=0.15, irregular=0.06, semente=94)
material("muro_topo", (1, 1, 1), 0.95, imagem("muro_topo", TEX), normal=imagem("muro_topo_n", normais(ALT, 3.5)), forca=1.0, escala=0.5, vcor=True)
# espigueiros: granito mais claro e liso (cantaria fina dos esteios, das mesas e das empenas), muito liquenado
# volta 1 do sistema (17 dez. 2026): mais claro e menos amarelo (M05 #a19a97, fotos 138 e 149; a vitrina dava #6c665c)
PAL_E = np.array([(0.800, 0.775, 0.760), (0.845, 0.820, 0.805), (0.720, 0.700, 0.690), (0.780, 0.750, 0.720)])
TEX, ALT = textura_cantaria(n=512, metros=3.0, semente=1700, fiada=(0.5, 0.9), comp=(0.8, 2.0), liquen=0.62, paleta=PAL_E,
                            prob=[0.4, 0.25, 0.2, 0.15], junta_m=0.004, var=(0.95, 1.05), liq_forca=0.5)
material("granito_esp", (1, 1, 1), 0.9, imagem("granito_esp", TEX), normal=imagem("granito_esp_n", normais(ALT, 2.0)), forca=0.5, escala=1.0, vcor=True)
TEX, ALT = textura_tabuas()
material("grade_esp", (1, 1, 1), 0.9, imagem("grade_esp", TEX), normal=imagem("grade_esp_n", normais(ALT, 2.5)), forca=0.8)
TEX, ALT = textura_lajes()
material("lajes_esp", (1, 1, 1), 0.95, imagem("lajes_esp", TEX), normal=imagem("lajes_esp_n", normais(ALT, 2.0)), forca=0.8)
material("cantaria_lisa", (0.60, 0.585, 0.55), 0.85)
# intradorso (abóbada da passagem sul e fundos dos vãos): silhares escuros com musgo (L08, foto 088), não um cinzento liso
TEX, ALT = textura_silhares(n=768, metros=6.0, fiada=(0.35, 0.55), comp=(0.5, 0.9), cor=(0.40, 0.41, 0.34), desvio=0.12,
                            paleta=PAL_LINDOSO, junta_m=0.010, junta_cor=(0.20, 0.21, 0.17), liquen=0.30,
                            escorrencias=0.5, semente=95)
material("intradorso", (1, 1, 1), 0.95, imagem("intradorso", TEX), normal=imagem("intradorso_n", normais(ALT, 3.0)), forca=0.8)
material("sombra", (0.06, 0.055, 0.05), 1.0)
material("madeira", (0.30, 0.22, 0.15), 0.8)
# tabuleiro da Porta Norte: pranchas velhas, cinzento-claras ao sol (L14 #cebfac, fotos 182 e 184; volta 2)
material("tabuleiro", (0.70, 0.66, 0.60), 0.9)
material("cordao", (0.68, 0.66, 0.62), 0.9)   # cordão da muralha abaluartada (granito claro; volta 2)
material("folha_traicao", (0.353, 0.227, 0.196), 0.8)   # folha da porta da traição (#5a3a32, foto 180, G06; volta 2)
material("madeira_verde", (0.16, 0.30, 0.22), 0.7)   # portadas da janela da torre (fotografia)
material("madeira_porta", (0.35, 0.16, 0.14), 0.7)   # portas do museu (#5a2a24)
material("porta_sul", (0.44, 0.45, 0.53), 0.75)   # folhas da porta sul: pintura gasta azul-acinzentada (#6f7486, fotografias)
material("ferro", (0.30, 0.30, 0.31), 0.5)  # volta 1: ferro pintado cinzento (G22: nada abaixo de #3A3A3A)
material("reboco", (0.90, 0.89, 0.86), 0.9)
material("vidro", (0.20, 0.25, 0.28), 0.15)
material("caixilho", (0.48, 0.17, 0.14), 0.6)   # caixilhos e aro da porta do museu (#7a2a24)
material("vidro_galeria", (0.72, 0.80, 0.85), 0.1)  # vidro da galeria do museu, transparente (revisão do perito, 16 nov.)
_vg = bpy.data.materials["vidro_galeria"]
_vg.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = 0.35
_vg.surface_render_method = "BLENDED"
material("metal", (0.38, 0.39, 0.40), 0.5)
material("bandeira_verde", (0.0, 0.40, 0.18), 0.8)
material("bandeira_vermelha", (0.80, 0.08, 0.10), 0.8)
material("bandeira_vc", (1, 1, 1), 0.8, None, vcor=True)   # mastro e bandeira numa peça (volta 2)
# telha de canudo do kit (kit.telhas, volta 1 do sistema): canudos ao longo da pendente, líquen; cor de M04
# (#d38567, fotos 024 e 091), afinada na vitrina
from kit import telhas  # noqa: E402
telhas.material_telha("telha", (0.86, 0.50, 0.36))
TEX, ALT = textura_cubos()
material("calcada", (1, 1, 1), 0.92, imagem("calcada", TEX), normal=imagem("calcada_n", normais(ALT, 1.5)), forca=0.5)
TEX, ALT = textura_relva()
material("relva", (1, 1, 1), 0.95, imagem("relva", TEX), normal=imagem("relva_n", normais(ALT, 1.0)), forca=0.4)
TEX, ALT = textura_erva()
material("erva", (1, 1, 1), 0.95, imagem("erva", TEX), normal=imagem("erva_n", normais(ALT, 1.0)), forca=0.4)
TEX, ALT = textura_terra()
material("terra", (1, 1, 1), 0.95, imagem("terra", TEX), normal=imagem("terra_n", normais(ALT, 1.0)), forca=0.4)
TEX, ALT = textura_rocha()
material("rocha", (1, 1, 1), 0.85, imagem("rocha", TEX), normal=imagem("rocha_n", normais(ALT, 2.0)), forca=0.6)
material("terreiro", (0.62, 0.60, 0.55), 0.95)
material("verde_viz", (0.48, 0.54, 0.38), 0.95)
material("hera", (0.20, 0.34, 0.12), 0.9)   # volta 2: mais clara (foto 182)
material("chapa", (0.30, 0.31, 0.32), 0.55)
material("asfalto", (0.33, 0.33, 0.34), 0.95)
material("tinta_estrada", (0.90, 0.90, 0.87), 0.6)  # linha central da estrada a NO
# casas vizinhas: um só cinzento claro, sem cor nem textura, para o destaque ficar todo no castelo e nos espigueiros
material("cinza_viz", (0.74, 0.74, 0.73), 0.9)
material("base", (0.33, 0.26, 0.20), 0.95)
material("arvore", (1, 1, 1), 0.9, None, vcor=True)

MEDIDAS = {}


def patine_torre(co):
    """A cantaria da torre escurece para o alto (líquenes e musgo) e junto ao chão (salpicos)."""
    z = co[:, 2]
    t = np.clip((z - 466.0) / 9.0, 0, 1) ** 1.3
    base = np.stack([1.0 - 0.08 * t, 1.0 - 0.06 * t, 1.0 - 0.07 * t], 1)
    pe = np.clip(1 - (z - 461.8) / 1.5, 0, 1)[:, None] * 0.15
    return np.clip(base * (1 - pe), 0, 1)


def patine_muro(co):
    """Os muros têm manchas grandes mais claras e mais escuras (pedra reposta e pedra velha, musgo) e são mais
    escuros ao pé."""
    x, y, z = co[:, 0], co[:, 1], co[:, 2]
    g = fbm(x + 500, y + 500 + z * 0.7, 7.0, 31)
    v = 0.86 + 0.26 * g
    h = z - cota(x, y)
    pe = np.clip(1 - h / 1.4, 0, 1) * 0.14
    c = np.stack([v, v * (1.0 + 0.02 * (g - 0.5)), v * 0.99], 1)
    # volta 2 (lista 9, L11): líquen amarelo-esverdeado e musgo no soco (até c. 1,5 m) e em manchas soltas no pano
    # (fotos 079, 082, 180): tira azul e um pouco de vermelho, sem escurecer
    lq = fbm(x * 1.7 + 900, y * 1.7 + z * 1.3, 2.5, 57)
    soco = np.clip(1 - h / 1.5, 0, 1) * np.clip((lq - 0.30) / 0.25, 0, 1)
    manchas = np.clip((lq - 0.66) / 0.12, 0, 1) * 0.6
    w = np.clip(np.maximum(soco, manchas), 0, 1)[:, None]
    c = c * (1 - w * np.array([0.07, 0.02, 0.20]))
    return np.clip(c * (1 - pe)[:, None], 0, 1)


def patine_esp(co):
    x, y, z = co[:, 0], co[:, 1], co[:, 2]
    g = fbm(x * 3 + 100, y * 3 + z, 2.0, 41)
    v = 0.86 + 0.24 * g
    return np.clip(np.stack([v, v, v * 0.98], 1), 0, 1)


FACES = {"ENE": face_torre((1, 0), A), "NNO": face_torre((0, 1), A), "OSO": face_torre((-1, 0), A), "SSE": face_torre((0, -1), A)}


# ---------------------------------------------------------------- torre de menagem

PT = np.load(AQUI / "dados" / "torre.npz")["pontos"]
_uv = np.stack([PT[:, :2] @ EU, PT[:, :2] @ EV], 1)
_dentro = (np.abs(_uv[:, 0]) < A + 0.3) & (np.abs(_uv[:, 1]) < A + 0.3) & ~np.isin(PT[:, 3], (3, 4, 5, 7))
_anel = _dentro & ((np.abs(_uv[:, 0]) > A - 0.9) | (np.abs(_uv[:, 1]) > A - 0.9))
_cent = _dentro & (np.abs(_uv[:, 0]) < 0.7) & (np.abs(_uv[:, 1]) < 0.7)
_chao = {}
for _nm, (_a, _b) in {"ENE": (1, 0), "NNO": (0, 1), "OSO": (-1, 0), "SSE": (0, -1)}.items():
    _s = (PT[:, 3] == 2) & ((_a * _uv[:, 0] > A + 0.4) & (_a * _uv[:, 0] < A + 2.5) & (np.abs(_uv[:, 1]) < A - 1) if _a else
                            (_b * _uv[:, 1] > A + 0.4) & (_b * _uv[:, 1] < A + 2.5) & (np.abs(_uv[:, 0]) < A - 1))
    _chao[_nm] = round(float(np.percentile(PT[_s, 2], 30)), 2)
CHAO_T = _chao                                   # chão junto a cada face (LiDAR)
Z_PONTA = round(float(np.percentile(PT[_anel & (PT[:, 2] < 476.5), 2], 98.5)), 2)   # pontas dos merlões (sem o mastro)
Z_CUME = round(float(np.percentile(PT[_cent, 2], 90)), 2)      # vértice do telhado de quatro águas
Z_AMEIA = 473.45         # soleira das ameias (LiDAR: o anel tem o modo a 473,1–473,5 entre os merlões)
Z_MERLAO = Z_PONTA - 0.50  # corpo dos merlões; remate tronco-piramidal de 0,5 m (revisão do perito, fotos 8a3e e 0632)
Z_BEIRAL = 473.05        # beiral do telhado, por dentro do parapeito (LiDAR: 473,1 a 4 m do centro)
Z_ADARVE_T = 472.55      # chão do adarve da torre, por dentro do parapeito
ESP_PAR = 0.75           # espessura do parapeito
N_MERL = 7               # merlões por face, contando os dos cunhais (fotografias)
# merlões intermédios de 0,70 m com ameias de c. 0,87 m; os dos cunhais mais largos (0,9 m) e mais altos (+0,25 m), com
# o remate de uma só água para dentro (revisão do perito, fotos 8a3e e 0632)
LM, LC = 0.70, 0.90      # largura dos merlões
Z_CUNHAL = Z_PONTA + 0.25  # topo dos merlões dos cunhais, do lado de fora
print("torre: chão", CHAO_T, "pontas", Z_PONTA, "cume", Z_CUME)

# vãos por face (s ao longo da face: o eixo t de face_torre aponta para a ESQUERDA de quem olha a face de fora)
# SSE (para o pátio): janela retangular a meia altura, à direita do eixo, com portadas verdes (fotografia do pátio:
#      centro a 60 % da largura e a 52 % da altura até às ameias); sem seteira por cima
# OSO: a porta, ao rés do pátio, perto do cunhal sul (estimativa: a fotografia do pátio mostra uma porta em arco à
#      esquerda da torre, onde encosta a ala poente do museu)
# NNO e ENE (para as lices): seteiras
VAOS = {
    "SSE": [(-1.55, -0.55, 467.45, 469.0, False, "janela")],
    "OSO": [(-3.55, -2.55, CHAO_T["OSO"] + 0.05, CHAO_T["OSO"] + 2.35, True, "porta"), (0.5, 0.62, 468.8, 469.9, False, "seteira")],
    "NNO": [(-0.06, 0.06, 466.4, 467.4, False, "seteira"), (-0.06, 0.06, 470.2, 471.2, False, "seteira")],
    "ENE": [(-0.06, 0.06, 467.0, 468.0, False, "seteira"), (-0.06, 0.06, 470.4, 471.4, False, "seteira")],
}


def merloes_pos():
    """Posições dos merlões ao longo de uma face (s de -A a A): sete, os dos cunhais a encostar à esquina."""
    vao = (2 * A - 2 * LC - (N_MERL - 2) * LM) / (N_MERL - 1)
    out = [(-A, -A + LC)]
    s = -A + LC + vao
    for _ in range(N_MERL - 2):
        out.append((s, s + LM))
        s += LM + vao
    out.append((A - LC, A))
    return out, vao


def torre():
    m = Malha(["cantaria_torre", "cantaria_lisa", "sombra", "madeira", "ferro", "telha", "madeira_verde"])
    z0 = min(CHAO_T.values()) - 0.8
    for nome, f in FACES.items():
        vaos = [(a, b, za, zb, arco) for a, b, za, zb, arco, _ in VAOS[nome]]
        parede(m, f, -A, A, z0, Z_AMEIA, vaos, mat=0)
        for a, b, za, zb, arco, tipo in VAOS[nome]:
            w = b - a
            sc = (a + b) / 2
            if tipo == "porta":
                vao(m, f, sc, w, za, zb, 0.55, arco=True, mat_lado="cantaria_lisa", mat_fundo="madeira")
                aduelas(m, f, sc, w, za, zb, 0.28, 0.05, n=11)
            elif tipo == "janela":
                vao(m, f, sc, w, za, zb, 0.25, arco=False, mat_lado="cantaria_lisa", mat_fundo="madeira_verde")
                # moldura de cantaria e peitoril
                m.caixa_face(f, a - 0.14, b + 0.14, 0.0, 0.05, zb, zb + 0.14, 1)
                m.caixa_face(f, a - 0.18, b + 0.18, 0.0, 0.09, za - 0.12, za, 1)
                for s0_, s1_ in ((a - 0.14, a), (b, b + 0.14)):
                    m.caixa_face(f, s0_, s1_, 0.0, 0.05, za, zb, 1)
                # as duas portadas e a junta entre elas
                m.caixa_face(f, sc - 0.015, sc + 0.015, -0.24, -0.20, za, zb, 2)
            else:
                vao(m, f, sc, w, za, zb, 0.6, arco=False, mat_lado="cantaria_lisa", mat_fundo="sombra")
    # parapeito: face de fora já vem de parede() até à soleira das ameias; aqui o adarve, a face de dentro e os merlões
    r = A - ESP_PAR
    q_in = [W(-r, -r), W(r, -r), W(r, r), W(-r, r)]
    q_out = [W(-A, -A), W(A, -A), W(A, A), W(-A, A)]
    for i in range(4):  # topo do parapeito entre os merlões (soleira das ameias)
        a, b, c, d = q_out[i], q_out[(i + 1) % 4], q_in[(i + 1) % 4], q_in[i]
        m.face([(*a, Z_AMEIA), (*b, Z_AMEIA), (*c, Z_AMEIA), (*d, Z_AMEIA)], 1)
        # face de dentro do parapeito até ao pé da torre (parede com espessura, não se vê): antes parava no adarve e o
        # anel do parapeito ficava solto por cima do vazio da torre (técnico: a flutuar; volta 1, 16 dez. 2026)
        m.face([(*d, z0), (*c, z0), (*c, Z_AMEIA), (*d, Z_AMEIA)], 0)
    pos, _ = merloes_pos()
    for nome, f in FACES.items():
        for sa, sb in pos[1:-1]:
            merlao(m, f, sa, sb)
    for nuv in ((1, 1), (1, -1), (-1, -1), (-1, 1)):  # merlões dos cunhais, em L
        c = W(nuv[0] * A, nuv[1] * A)
        du, dv = -nuv[0] * LC, -nuv[1] * LC
        base = [c, c + EU * du, c + EU * du + EV * dv * (ESP_PAR / LC), c + EU * du * (ESP_PAR / LC) + EV * dv * (ESP_PAR / LC),
                c + EU * du * (ESP_PAR / LC) + EV * dv, c + EV * dv]
        base = np.array(base)
        if shapely.Polygon(base).exterior.is_ccw is False:
            base = base[::-1]
        merlao_cunhal(m, base, c, nuv)
    # telhado de quatro águas por dentro do parapeito
    rt = r - 0.01  # o beiral encosta à face de dentro do parapeito (antes 5 cm de folga: a flutuar)
    beiral = [W(-rt, -rt), W(rt, -rt), W(rt, rt), W(-rt, rt)]
    m.piramide(beiral, Z_BEIRAL, Z_CUME, 5)
    m.face([(*p, Z_BEIRAL - 0.02) for p in beiral[::-1]], 1)
    ob = m.objeto("torre_menagem", "torre", GRUPOS["Torre"], uv=3.0, vcor=patine_torre)
    telhas.uv_pendente(ob, ("telha",), prefixo=False)
    MEDIDAS["torre"] = {"lado": 2 * A, "azimute_faces": [ROT_TORRE, (ROT_TORRE + 90) % 360], "chao": CHAO_T,
                        "soleira_ameias": Z_AMEIA, "pontas_merloes": Z_PONTA, "cume_telhado": Z_CUME,
                        "altura_sse": round(Z_PONTA - CHAO_T["SSE"], 2), "merloes_por_face": N_MERL}
    return ob


def _remate(m, base, z0, z1, topo=0.12):
    """Remate tronco-piramidal de um merlão (fotografias: quatro águas que acabam numa pequena face plana)."""
    base = [np.asarray(p, float) for p in base]
    c = np.mean(base, axis=0)
    cima = [c + (p - c) * topo / max(np.linalg.norm(p - c), 1e-6) for p in base]
    for i in range(len(base)):
        j = (i + 1) % len(base)
        m.face(orientar([(*base[i], z0), (*base[j], z0), (*cima[j], z1), (*cima[i], z1)],
                        np.array([*(((base[i] + base[j]) / 2 - c)), 0.3])), 0)
    m.face(orientar([(*p, z1) for p in cima], np.array([0, 0, 1.0])), 0)


def merlao_cunhal(m, base, c, nuv):
    """Merlão do cunhal, em L, com o topo de uma só água a descer para dentro: Z_CUNHAL no lado de fora e 0,3 m abaixo
    no de dentro (o parapeito tem ESP_PAR de espessura)."""
    base = [np.asarray(p, float) for p in base]
    cc = np.asarray(c, float)

    def h(p):
        d = min(abs(float(np.dot(p - cc, EU))), abs(float(np.dot(p - cc, EV))))  # distância às faces de fora
        return Z_CUNHAL - 0.30 * min(d / ESP_PAR, 1.0)
    n = len(base)
    for i in range(n):
        j = (i + 1) % n
        e = base[j] - base[i]
        nn = np.array([e[1], -e[0], 0.0])
        m.face(orientar([(*base[i], Z_AMEIA), (*base[j], Z_AMEIA), (*base[j], h(base[j])), (*base[i], h(base[i]))], nn), 0)
    # topo: leque a partir do canto de dentro (o único reentrante do L; a base é anti-horária)
    def reentrante(i):
        a, b = base[i] - base[i - 1], base[(i + 1) % n] - base[i]
        return a[0] * b[1] - a[1] * b[0] < 0
    k = next(i for i in range(n) if reentrante(i))
    for t in range(1, n - 1):
        a, b = base[(k + t) % n], base[(k + t + 1) % n]
        m.face(orientar([(*base[k], h(base[k])), (*a, h(a)), (*b, h(b))], np.array([0, 0, 1.0])), 0)


def merlao(m, f, sa, sb):
    base = [f.xy(sa, 0.0), f.xy(sb, 0.0), f.xy(sb, -ESP_PAR), f.xy(sa, -ESP_PAR)]
    if shapely.Polygon(base).exterior.is_ccw is False:
        base = base[::-1]
    m.prisma(base, Z_AMEIA, Z_MERLAO, 0, topo=False)
    _remate(m, base, Z_MERLAO, Z_PONTA)


def bandeira():
    """Mastro com a bandeira nacional no parapeito NNO (o LiDAR tem pontos até 479 m em u -1,9 e as fotografias
    mostram a bandeira)."""
    # volta 2 (técnico): mastro e pano numa só malha e num só material com cor por vértice (cinzento do ferro, verde,
    # vermelho), com o pano preso a um vértice do mastro e tiras de 1 cm nas mudanças de cor: o GLB guarda uma só
    # primitiva e o pano fica a mesma peça que o mastro (com três materiais o Draco separava-os e o técnico dava o
    # pano vermelho a flutuar, ao acaso da amostragem)
    m = Malha(["bandeira_vc"])
    p = W(-1.9, A - 0.4)
    d = unit(W(-1, 0))
    h0, h1 = 477.9, 478.9
    L = 1.5
    m.cilindro(p, 0.04, Z_ADARVE_T, h0, 0, k=8, topo=False)
    m.cilindro(p, 0.04, h1, 479.0, 0, k=8, topo=True)
    ang_ = np.linspace(0, 2 * math.pi, 8, endpoint=False)
    rg = [np.array([p[0] + 0.04 * math.cos(t), p[1] + 0.04 * math.sin(t)]) for t in ang_]
    k_ = int(np.argmax(np.cos(ang_ + math.pi / 8) * d[0] + np.sin(ang_ + math.pi / 8) * d[1]))
    k1_ = (k_ + 1) % 8
    # troço do mastro à altura do pano, sem a face entre os vértices k e k+1: o pano sai daí como uma cunha fina (face
    # da frente presa à aresta k, de trás à aresta k+1, as duas a fechar na ponta), para cada aresta ter duas faces
    for i in range(8):
        if i == k_:
            continue
        j = (i + 1) % 8
        m.face([(*rg[i], h0), (*rg[j], h0), (*rg[j], h1), (*rg[i], h1)], 0)
    cols = [0.0, 0.01, 0.4 * L, 0.4 * L + 0.01]
    ponta = (rg[k_] + rg[k1_]) / 2 + d * L
    for base_, sinal in ((rg[k_], 1), (rg[k1_], -1)):
        vs = [base_ + d * c_ for c_ in cols] + [ponta]
        for va, vb in zip(vs[:-1], vs[1:]):
            q = [(*va, h0), (*vb, h0), (*vb, h1), (*va, h1)]
            m.face(q if sinal > 0 else q[::-1], 0)
    p0_ = (rg[k_] + rg[k1_]) / 2

    def cor(co):
        s_ = (co[:, :2] - p0_) @ d
        out = np.tile(np.array([0.30, 0.30, 0.31]), (len(co), 1))
        out[s_ > 0.005] = (0.0, 0.40, 0.18)
        out[s_ > 0.4 * L + 0.005] = (0.80, 0.08, 0.10)
        return out
    m.objeto("bandeira", "torre", GRUPOS["Torre"], uv=None, recalc=False, vcor=cor)


# ---------------------------------------------------------------- muros (tracar.py)

ALTO_MEDIEVAL = 465.8  # acima disto o muro é da cerca medieval (cantaria); abaixo, muralha abaluartada (alvenaria)


def poligono_muro(reg):
    a = reg["aneis"]
    return shapely.Polygon(a[0]["contorno"], [r["contorno"] for r in a[1:]])


DEGRAUS = {}
POL_MUROS = shapely.union_all([poligono_muro(r).buffer(0) for r in MUR])
BALUARTE_SO = ("m09", "m14", "m17")   # pedaços do baluarte SO que o tracar.py marca como cerca (topo > 465,8 m)


def _medieval(reg):
    if reg["id"] in BALUARTE_SO:
        return False   # volta 2 (lista 5, G10): faces do baluarte SO em alvenaria, como nas fotos 079 e 024
    return bool(reg.get("medieval", np.mean(reg["aneis"][0]["topo"]) > ALTO_MEDIEVAL))


def muralha_unida(fecho=0.8):
    """Volta 3 (queixa do Tiago, 17 dez. 2026: "as muralhas parecem quebradas"). O tracar.py traça a muralha
    abaluartada em 14 manchas e cada uma era um sólido à parte: onde duas se tocavam, os panos de uma entravam na
    outra (com talude, fatias inclinadas a sair do topo da vizinha), e onde ficava uma fenda de 0,2–1,6 m a volta 1
    metia uma "ponte" (prisma redondo: o "dente" entre duas paredes). Agora a muralha abaluartada é um sólido só: a
    união das manchas, com as fendas de menos de 2·`fecho` m fechadas (fecho morfológico, sem a cerca medieval, as
    portas, a torre e o museu), e o topo de cada vértice tirado do traçado mais perto (cota interpolada no lado do
    contorno original). O traçado não muda: só se fecha o que as pontes já fechavam."""
    meds = [poligono_muro(r).buffer(0) for r in MUR if _medieval(r)]
    bals = [r for r in MUR if not _medieval(r)]
    pm = shapely.union_all(meds)
    pb0 = shapely.union_all([poligono_muro(r).buffer(0) for r in bals])
    tudo = shapely.union_all([pm, pb0])
    fech = tudo.buffer(fecho, join_style="mitre").buffer(-fecho, join_style="mitre")
    excl = shapely.union_all([shapely.Polygon(e) for e in EXCLUIR_MUROS])
    # manchas que se olham de ponta (o fecho não as liga: a ligação fica mais fina que o raio e a erosão corta-a): um
    # troço de lados retos, a envolvente convexa das partes de cada mancha a menos de fenda + 0,6 m da outra, só
    # até 1 m do sítio onde estão mais perto (as pontes da volta 1 eram a lente de dois círculos: o "dente" redondo)
    todas = [poligono_muro(r).buffer(0) for r in MUR]
    pontes = []
    for i in range(len(todas)):
        for j in range(i + 1, len(todas)):
            pa, pb_ = todas[i], todas[j]
            d = pa.distance(pb_)
            if d <= 0.02 or d > 2 * fecho:
                continue
            na, nb = shapely.ops.nearest_points(pa, pb_)
            perto = shapely.Point((na.x + nb.x) / 2, (na.y + nb.y) / 2).buffer(d / 2 + 1.0)
            ponte = shapely.union_all([pa.intersection(pb_.buffer(d + 0.6, join_style="mitre")),
                                       pb_.intersection(pa.buffer(d + 0.6, join_style="mitre"))]).intersection(perto).convex_hull
            pontes.append(ponte)
    pb = shapely.union_all([pb0, fech.difference(tudo)] + pontes).difference(pm).difference(excl).buffer(0)
    partes = [g.simplify(0.04) for g in shapely.get_parts(pb) if g.area > 0.5]
    # lados do traçado original, com topo e chão nas pontas (para interpolar)
    segs = []
    for r in bals:
        for a in r["aneis"]:
            c, t, ch = np.asarray(a["contorno"], float), np.asarray(a["topo"], float), np.asarray(a["chao"], float)
            for i in range(len(c)):
                j = (i + 1) % len(c)
                segs.append((c[i], c[j], t[i], t[j], ch[i], ch[j]))
    P0 = np.array([s[0] for s in segs])
    D = np.array([s[1] - s[0] for s in segs])
    T0, T1 = np.array([s[2] for s in segs]), np.array([s[3] for s in segs])
    C0, C1 = np.array([s[4] for s in segs]), np.array([s[5] for s in segs])

    def cotas(q):
        tt = np.clip(np.einsum("ij,ij->i", q - P0, D) / np.maximum(np.einsum("ij,ij->i", D, D), 1e-12), 0, 1)
        d = np.linalg.norm(P0 + D * tt[:, None] - q, axis=1)
        k = int(np.argmin(d))
        f = tt[k]
        # um lado com degrau (mais de 2,5 m entre as pontas) não se interpola: fica a cota da ponta mais perto
        zt = T0[k] + f * (T1[k] - T0[k]) if abs(T1[k] - T0[k]) <= 2.5 else (T0[k] if f < 0.5 else T1[k])
        return float(zt), float(C0[k] + f * (C1[k] - C0[k]))
    regs = []
    for i, g in enumerate(partes):
        g = shapely.geometry.polygon.orient(g, 1.0)
        aneis = []
        for ring in [g.exterior] + list(g.interiors):
            cs = np.array(ring.coords)[:-1]
            zz = [cotas(q) for q in cs]
            aneis.append({"contorno": cs.tolist(), "topo": [z[0] for z in zz], "chao": [z[1] for z in zz]})
        regs.append({"id": f"b{i:02d}", "aneis": aneis, "medieval": False})
    info = {"manchas": len(bals), "solidos": len(regs), "area_tracada_m2": round(pb0.area, 1),
            "area_unida_m2": round(sum(g.area for g in partes), 1)}
    return regs, pm, excl, info


ABALUARTADA, POL_MEDIEVAL, POL_EXCL, INFO_UNIDA = muralha_unida()
POL_MUROS = shapely.union_all([POL_MUROS] + [poligono_muro(r).buffer(0) for r in ABALUARTADA])
POL_TUDO = shapely.union_all([POL_MUROS, POL_EXCL])
POL_TRACADA_B = shapely.union_all([poligono_muro(r).buffer(0) for r in MUR if not _medieval(r)])   # sem as fendas fechadas


TALUDE = 0.18  # c. 10° de inclinação dos panos dos baluartes


def _chave_v(q):
    return (round(float(q[0]), 2), round(float(q[1]), 2))


def talude_offsets(pol):
    """Direção para fora em cada vértice da planta (bissetriz em esquadria, limitada), para o pé do talude."""
    out = {}
    pol = shapely.geometry.polygon.orient(pol, 1.0)
    for ring, sinal in [(pol.exterior, 1.0)] + [(r, 1.0) for r in pol.interiors]:
        c = np.array(ring.coords)[:-1]
        n = len(c)
        for i in range(n):
            p0, p1, p2 = c[i - 1], c[i], c[(i + 1) % n]
            e1, e2 = unit(p1 - p0), unit(p2 - p1)
            n1, n2 = np.array([e1[1], -e1[0]]), np.array([e2[1], -e2[0]])  # para fora (anel CCW; buracos CW)
            b = n1 + n2
            if np.linalg.norm(b) < 1e-6:
                b = n1
            b = unit(b)
            esc = 1.0 / max(float(np.dot(b, n1)), 0.77)   # volta 2: até 1,3 (antes 2: bicos nos ângulos agudos)
            out[_chave_v(p1)] = b * sinal * esc
    # volta 2 (lista 5, G10): o topo_degraus parte as arestas onde o topo muda de nível, e esses vértices novos não
    # tinham desvio, por isso só c. 20 panos levavam talude e os outros ficavam a prumo ao lado (facetas). Agora um
    # vértice a meio de uma aresta leva a normal dessa aresta.
    segs = []
    for ring in [pol.exterior] + list(pol.interiors):
        c = np.array(ring.coords)
        for i in range(len(c) - 1):
            e = unit(c[i + 1] - c[i])
            segs.append((c[i], c[i + 1], np.array([e[1], -e[0]])))
    return out, segs


def desvio_talude(off, q):
    """Desvio do pé do talude no vértice q (os do contorno, ou a normal da aresta onde q está)."""
    k = _chave_v(q)
    if k in off[0]:
        return off[0][k]
    q = np.asarray(q, float)
    best, nb = 1e9, None
    for p0, p1, nn in off[1]:
        d_ = p1 - p0
        tt = float(np.clip(np.dot(q - p0, d_) / max(np.dot(d_, d_), 1e-12), 0, 1))
        dist = float(np.linalg.norm(p0 + d_ * tt - q))
        if dist < best:
            best, nb = dist, nn
    return nb if best < 0.05 else None


CENTRO_CASTELO = np.array([2.0, -8.0])


def _alvenaria_cerca(pol, a, b):
    """Panos de fora da cerca sul, entre o cunhal SO e a torre da porta, e a cauda da cerca que desce ao baluarte
    SO: na foto 079 (V09) e na aérea 024 (V01) são de alvenaria miúda, não de silharia (volta 2, lista 5, G10). Os
    cunhais (1,5 m do canto SO) ficam em silharia."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    mid = (a + b) / 2
    t_ = unit(b - a)
    nr = np.array([t_[1], -t_[0]])
    if pol.contains(shapely.Point(*(mid + nr * 0.3))):
        nr = -nr
    if mid[1] < -33.0 and mid[0] < -10.0:
        return nr[0] < -0.5 or nr[1] < -0.5          # cauda SO: faces a poente e a sul
    return mid[1] < -26.0 and -13.5 < mid[0] < 10.0 and nr[1] < -0.6   # cerca sul, face de fora


def cordao_pedra(segs, abaixo=0.9):
    """Cordão de pedra da muralha abaluartada (G10, fotos 044, 081, 082; volta 2, lista 5): toro de c. 0,2 m de
    alto, saliente 0,09 m do pano, a `abaixo` m do topo, nos panos de fora com mais de 2,5 m de queda e virados
    para fora do castelo. Segue o pano vértice a vértice: em cada ponta, o mesmo pé do talude que o pano usa (volta 3:
    o pé pode ser mais curto que TALUDE·altura onde o pano não tem espaço, e o cordão acompanha-o)."""
    m = Malha(["cordao"])
    perfil = [(-0.03, -0.10), (0.05, -0.08), (0.09, -0.03), (0.09, 0.03), (0.05, 0.08), (-0.03, 0.10)]
    usados = []
    for a, b, za, zb, fa, fb, oa, ob, pol in segs:
        mid = (a + b) / 2
        t_ = unit(b - a)
        nr = np.array([t_[1], -t_[0]])
        if pol.contains(shapely.Point(*(mid + nr * 0.3))):
            nr = -nr
        if np.dot(nr, unit(mid - CENTRO_CASTELO)) < 0.2:
            continue
        if min(za, zb) - float(cota(*(mid + nr * 1.5))) < 2.5:
            continue
        if np.linalg.norm(mid - np.array(PORTA_NORTE["c"])) < 12.0:
            continue   # sem cordão no revelim e na cortina da Porta Norte (fotos 066, 182: panos lisos)
        usados.append((a, b, za, zb, fa, fb, oa, ob))
    cont = {}
    for a, b, *_ in usados:
        for q in (a, b):
            cont[_chave_v(q)] = cont.get(_chave_v(q), 0) + 1
    tot = 0.0
    for a, b, za, zb, fa, fb, oa, ob in usados:
        def anel(p, z, f, o):
            # f = (pé − topo) em planta por metro de altura; o = direção para fora no vértice
            on = unit(o)
            c = p + f * abaixo
            return [(*(c + on * d_), z - abaixo + h_) for d_, h_ in perfil]
        ra, rb = anel(a, za, fa, oa), anel(b, zb, fb, ob)
        for i in range(len(perfil) - 1):
            m.face([ra[i], rb[i], rb[i + 1], ra[i + 1]])
        if cont[_chave_v(a)] == 1:
            m.face(ra[::-1])
        if cont[_chave_v(b)] == 1:
            m.face(rb)
        tot += float(np.linalg.norm(b - a))
    if usados:
        ob_ = m.objeto("cordao", "baluartes", GRUPOS["Muralhas"], uv=0, vcor=patine_muro)   # sem textura: sem UV
        ob_.data.shade_smooth()
        ob_.data.set_sharp_from_angle(angle=math.radians(50))
    return round(tot, 1)


PE_TALUDE = {}


def pe_talude(off, q, h):
    """Volta 3: desvio do pé do talude no vértice q (em planta, por metro de altura), o mesmo para os dois panos
    que lá se encontram (calculado uma vez por vértice: antes cada pano usava a sua altura e os pés não coincidiam,
    deixando cunhas nos cantos). Sem talude onde o pano encosta à cerca medieval, às portas ou à torre (aí o pano
    inclinado entrava no outro muro) e encurtado onde o pé ia cair em cima de outro muro (reentrantes estreitos:
    os panos dos dois lados cruzavam-se)."""
    k = _chave_v(q)
    if k in PE_TALUDE:
        return PE_TALUDE[k]
    o = desvio_talude(off, q)
    f = np.zeros(2)
    pq = shapely.Point(*q)
    if o is not None and POL_MEDIEVAL.distance(pq) > 0.15 and POL_EXCL.distance(pq) > 0.15 and h > 0.3:
        s = TALUDE
        for _ in range(4):
            pe = np.asarray(q, float) + o * s * h
            # o pé tem de ficar fora de todos os muros, a c. s·h do pano (num lado reto é exatamente s·h)
            if POL_TUDO.distance(shapely.Point(*pe)) > 0.6 * s * h:
                f = o * s
                break
            s *= 0.5
    PE_TALUDE[k] = (f, o if o is not None else np.zeros(2))
    return PE_TALUDE[k]


def muros():
    """Os muros como o LiDAR os mede: topo triangulado (Delaunay restringida à planta) com a cota medida em cada
    vértice, em degraus a prumo onde o nível muda (degraus.py: sem rampas nem panos inclinados), faces até
    abaixo do chão de fora. Dois objetos: a cerca medieval (as manchas do tracar.py com topo acima de 466 m) e a
    muralha abaluartada, que desde a volta 3 é um sólido só (muralha_unida), com os panos de fora em talude."""
    DEGRAUS.clear()
    BORDO_ADARVE.clear()
    PE_TALUDE.clear()
    mm = {True: Malha(["muro_medieval", "alvenaria", "muro_topo", "erva"]), False: Malha(["muro_medieval", "alvenaria", "muro_topo", "erva"])}
    cordao = []
    for reg in [r for r in MUR if _medieval(r)] + ABALUARTADA:
        med = _medieval(reg)
        pol = poligono_muro(reg).buffer(0)
        if pol.geom_type != "Polygon":
            continue
        # na muralha abaluartada o topo desce de propósito do parapeito (fora) para o terrapleno (dentro): degraus só
        # acima de 2,5 m; na cerca, 1,5 m (o cunhal SE a 471 m, o canto SO sobre os baluartes, o canto do museu)
        r = topo_degraus(reg["aneis"], T=1.5 if med else 2.5)
        if r is None:
            continue
        topos, paredes, info = r
        for k in info:
            DEGRAUS[k] = DEGRAUS.get(k, 0) + info[k]
        for cs, zt in topos:
            mm[med].face([(x, y, z) for (x, y), z in zip(cs, zt)], 2)
        if med:
            c_med = np.array(shapely.Polygon(pol.exterior).centroid.coords[0])
        else:
            off = talude_offsets(pol)
        for a, b, za0, zb0, za1, zb1, fora in paredes:
            if med and fora:  # bordo de dentro do adarve (face virada ao pátio, com queda de mais de 1,2 m)
                a_, b_ = np.asarray(a, float), np.asarray(b, float)
                t_ = unit(b_ - a_) if np.linalg.norm(b_ - a_) > 1e-6 else np.array([1.0, 0])
                nr = np.array([t_[1], -t_[0]])
                mid = (a_ + b_) / 2
                if pol.contains(shapely.Point(*(mid + nr * 0.4))):
                    nr = -nr
                po = mid + nr * 0.8
                if (np.linalg.norm(po - c_med) < np.linalg.norm(mid - c_med) and not pol.contains(shapely.Point(*po))
                        and min(za1, zb1) - float(cota(*po)) > 1.2):
                    BORDO_ADARVE.append((a_ - nr * 0.06, b_ - nr * 0.06, za1, zb1, nr))
            if fora:
                za0 = min(za0, cota(*a)) - 0.6
                zb0 = min(zb0, cota(*b)) - 0.6
            a0, b0 = a, b
            if fora and not med:
                # panos em talude na muralha abaluartada (G10, fotos 044, 079, 081; volta 1): o pé sai para fora
                # TALUDE m por metro de altura (ou menos, ver pe_talude); o topo fica no traçado do LiDAR
                fa, oa_ = pe_talude(off, a, za1 - za0)
                fb, ob_ = pe_talude(off, b, zb1 - zb0)
                a0 = tuple(np.asarray(a, float) + fa * max(za1 - za0, 0.0))
                b0 = tuple(np.asarray(b, float) + fb * max(zb1 - zb0, 0.0))
                cordao.append((np.asarray(a, float), np.asarray(b, float), za1, zb1, fa, fb, oa_, ob_, pol))
            mat_ = 0 if med else 1
            if med and fora and _alvenaria_cerca(pol, a, b):
                mat_ = 1
            mm[med].face([(*a0, za0), (*b0, zb0), (*b, zb1), (*a, za1)], mat_)
    MEDIDAS["muralha_unida"] = INFO_UNIDA
    MEDIDAS["cordao_m"] = cordao_pedra([c for c in cordao if np.linalg.norm(c[6]) > 0 and np.linalg.norm(c[7]) > 0])
    ob = mm[True].objeto("cerca_medieval", "cerca", GRUPOS["Muralhas"], uv=3.0, vcor=patine_muro)
    guardas_adarve()
    ob_b = mm[False].objeto("muralha_abaluartada", "baluartes", GRUPOS["Muralhas"], uv=3.0, vcor=patine_muro)
    # talude contínuo (volta 2, lista 5, G10): normais suaves entre panos vizinhos que viram menos de 35°, para o
    # contorno traçado no LiDAR não se ler em facetas planas vértice a vértice; arestas vivas nos cunhais e no topo
    ob_b.data.shade_smooth()
    ob_b.data.set_sharp_from_angle(angle=math.radians(35))
    MEDIDAS["muros"] = {"regioes": len(MUR), "area_m2": round(POL_MUROS.area),
                        "topo_max": round(max(max(a["topo"]) for r in MUR for a in r["aneis"]), 2),
                        "topo_em_degraus": dict(DEGRAUS)}
    return ob


BORDO_ADARVE = []


def guardas_adarve():
    """Guarda metálica em todo o adarve da cerca medieval, do lado do pátio, e a escada de pedra encostada à face de
    dentro a nascente do arco interior da porta (revisão do perito, 16 nov.; foto da galeria "patio-e-museu"):
    galvanizado, 1,0 m, prumos a cada 1,5 m, corrimão e uma travessa a meia altura."""
    g = Malha(["ferro_guarda", "muro_medieval"])
    # junta os troços pelas pontas (a ordem em que o topo_degraus os devolve não é a do contorno)
    chave = lambda q: (round(float(q[0]) * 10), round(float(q[1]) * 10))
    seg = [(np.array([*a, za]), np.array([*b, zb])) for a, b, za, zb, nr in BORDO_ADARVE]
    por_ponta = {}
    for i, (p0, p1) in enumerate(seg):
        for q in (p0, p1):
            por_ponta.setdefault(chave(q), []).append(i)
    usado = set()
    cadeias = []
    for i in range(len(seg)):
        if i in usado:
            continue
        usado.add(i)
        cad = [seg[i][0], seg[i][1]]
        for frente in (True, False):
            while True:
                q = cad[-1] if frente else cad[0]
                nxt = [j for j in por_ponta.get(chave(q), []) if j not in usado]
                if not nxt:
                    break
                j = nxt[0]
                usado.add(j)
                o = seg[j][1] if chave(seg[j][0]) == chave(q) else seg[j][0]
                if frente:
                    cad.append(o)
                else:
                    cad.insert(0, o)
        cadeias.append(cad)
    comp = 0.0
    for c in cadeias:
        L = float(np.sum(np.linalg.norm(np.diff(np.array(c)[:, :2], axis=0), axis=1)))
        if L > 2.0:
            guarda(g, c, 0, alt=1.0, passo=1.5, r=0.022, travessas=(0.5,))
            comp += L
    # escada de pedra (degraus em consola de 0,9 m, espelho de 0,2 m) a subir ao adarve, encostada ao bordo mais perto
    # do ponto que o perito marcou (GLB x 16, z -24,5)
    # Volta 1 (16 dez. 2026): com o alvo em (16, -24,5) a escada descia por dentro do arco interior da porta sul (V08,
    # G08); na foto 091 (V04) sobe ao longo da cerca nascente, com o pé a sul e o topo a norte, longe do arco
    alvo = np.array([18.0, -14.0])
    if BORDO_ADARVE:
        a, b, za, zb, nr = min(BORDO_ADARVE, key=lambda e: np.linalg.norm((e[0] + e[1]) / 2 - alvo))
        t_ = unit(b - a)
        topo_ = (za + zb) / 2
        desce = t_ if t_[1] < 0 else -t_  # desce para sul, para o arco da porta (foto da galeria)
        p_c = (a + b) / 2 + nr * 0.51
        chao_ = float(cota(*(p_c + desce * 3.0 + nr * 0.5)))
        n = max(3, int(round((topo_ - chao_) / 0.2)))
        Ls = n * 0.27
        pts_g = []
        for k in range(n):
            q = p_c - desce * Ls / 2 + desce * 0.27 * (k + 0.5)
            zt = topo_ - k * (topo_ - chao_) / n
            base = [q - desce * 0.135 - nr * 0.45, q + desce * 0.135 - nr * 0.45, q + desce * 0.135 + nr * 0.45, q - desce * 0.135 + nr * 0.45]
            g.prisma(orientar_ccw(base), zt - 0.25, zt, 1)
            pts_g.append((*(q + nr * 0.42), zt))
        guarda(g, pts_g[::3] + [pts_g[-1]], 0, alt=1.0, passo=1.2, r=0.022, travessas=(0.5,))
    g.objeto("guardas_adarve", "cerca", GRUPOS["Muralhas"], uv=2.0)
    MEDIDAS["guardas_adarve"] = {"comprimento_m": round(comp, 1), "troços": len(cadeias)}


def orientar_ccw(base):
    b = [np.asarray(q, float) for q in base]
    a2 = sum(b[i][0] * b[(i + 1) % 4][1] - b[(i + 1) % 4][0] * b[i][1] for i in range(4))
    return b if a2 > 0 else b[::-1]


def topo_em(pol, pct=90):
    """Cota do LiDAR (classes solo, edifícios e muros) dentro de um polígono."""
    minx, miny, maxx, maxy = pol.bounds
    gx, gy = np.meshgrid(np.arange(minx, maxx, 0.25), np.arange(miny, maxy, 0.25))
    d = shapely.contains_xy(pol, gx.ravel(), gy.ravel())
    return float(np.percentile(superficie(gx.ravel()[d], gy.ravel()[d]), pct))


# ---------------------------------------------------------------- portas

def _eixo(p, q):
    return unit(np.asarray(q, float) - np.asarray(p, float))


def torre_porta():
    """Porta sul (porta de armas): o arco quebrado de c. 16 aduelas largas, com o brasão no fecho e portas de duas
    folhas fechadas, abre-se recuado no reentrante entre dois cubelos; a passagem segue a direito pela cerca e sai no
    pátio por um arco de volta perfeita com grade de ferro (Wikipédia: "arco quebrado por fora e de volta perfeita
    por dentro"; Commons, Hugo Ferreira; L. Fontes 2013, p. 96; LiDAR). O cubelo poente é o bloco maciço do LiDAR."""
    tp = np.array(TORRE_DA_PORTA)
    z_topo = topo_em(shapely.Polygon(tp).buffer(-0.4), 80)
    chao_f, chao_d = 461.3, 461.7
    m = Malha(["muro_medieval", "muro_topo", "intradorso", "terra", "cantaria_lisa", "porta_sul", "ferro"])
    # cubelo poente, maciço, com o murete à volta do topo (fotografia: topo plano)
    base_c = tp if shapely.Polygon(tp).exterior.is_ccw else tp[::-1]
    m.prisma(base_c, chao_f - 1.0, z_topo - 0.05, 0, mat_topo=1)
    for i in range(4):
        p, q = tp[i], tp[(i + 1) % 4]
        d = unit(q - p)
        nn = np.array([-d[1], d[0]])
        if np.dot(nn, shapely.Polygon(tp).centroid.coords[0] - p) < 0:
            nn = -nn
        base = [p, q, q + nn * 0.45, p + nn * 0.45]
        if not shapely.Polygon(base).exterior.is_ccw:
            base = base[::-1]
        m.prisma(base, z_topo - 0.05, z_topo + 0.55, 0, mat_topo=1)
    # bloco da passagem: face de fora a sul (normal para sul), origem no eixo
    ps = np.array(PASSAGEM_SUL)
    t = _eixo(ps[0], ps[1])
    o = ps[0] + t * (EIXO_PORTA_SUL - ps[0][0]) / t[0]
    f = Plano(o, t, n=np.array([t[1], -t[0]]))
    s0, s1 = float(np.dot(ps[0] - o, t)), float(np.dot(ps[1] - o, t))
    prof = float(np.linalg.norm(ps[3] - ps[0]))
    z_bl = topo_em(shapely.Polygon(ps).buffer(-0.4), 80)
    zb = chao_f - 1.0
    wf, hf = 2.2, 3.6   # arco de fora: quebrado, vão × altura ao fecho
    wd, hd = 2.4, 3.4   # arco de dentro: volta perfeita
    k = 8
    zs_f = chao_f + hf - 0.8 * wf * math.sin(math.acos((0.8 * wf - wf / 2) / (0.8 * wf)))
    arco_f = ogiva(0.0, wf, chao_f, zs_f - chao_f, k=k, raio=0.8)[2:]            # da nascença direita à esquerda
    arco_d = arco_pts(0.0, chao_d + hd - wd / 2, wd / 2, 2 * k)                  # idem, 2k + 1 pontos
    for d, arc, w_, chao in ((0.0, arco_f, wf, chao_f), (-prof, arco_d, wd, chao_d)):
        cont = [(s0, zb), (-w_ / 2, zb), (-w_ / 2, chao)] + arc[::-1] + [(w_ / 2, chao), (w_ / 2, zb), (s1, zb), (s1, z_bl), (s0, z_bl)]
        m.face([f.p(s_, d, z_) for s_, z_ in cont], 0)
    for s_ in (s0, s1):
        m.face([f.p(s_, 0.0, zb), f.p(s_, -prof, zb), f.p(s_, -prof, z_bl), f.p(s_, 0.0, z_bl)], 0)
    m.face([f.p(s0, 0.0, z_bl), f.p(s1, 0.0, z_bl), f.p(s1, -prof, z_bl), f.p(s0, -prof, z_bl)], 1)
    # ombreiras e abóbada: do quebrado de fora ao pleno de dentro, em troços de 1 m
    anel_f = [(wf / 2, chao_f)] + arco_f + [(-wf / 2, chao_f)]
    anel_d = [(wd / 2, chao_d)] + arco_d + [(-wd / 2, chao_d)]
    nseg = int(math.ceil(prof))
    for j in range(nseg):
        t0, t1 = j / nseg, (j + 1) / nseg
        for i in range(len(anel_f) - 1):
            P_ = lambda tt, ii: f.p(anel_f[ii][0] + (anel_d[ii][0] - anel_f[ii][0]) * tt, -prof * tt,
                                    anel_f[ii][1] + (anel_d[ii][1] - anel_f[ii][1]) * tt)
            m.face([P_(t0, i), P_(t0, i + 1), P_(t1, i + 1), P_(t1, i)], 2 if 0 < i < len(anel_f) - 2 else 0)
    # chão de terra batida com duas lajes, rente ao pátio (foto 088, V08, G08; volta 2, lista 10: antes cubos e um
    # degrau): o chão da passagem continua 0,8 m para dentro do pátio, a descer até 12 cm abaixo do MDT, para o terreno
    # o cobrir sem degrau; o alicerce tapa o rasgo das faces
    def _ccw(q, zq):
        return (q[::-1], zq[::-1]) if not shapely.Polygon(q).exterior.is_ccw else (q, zq)
    q, zq = _ccw([f.xy(-wf / 2, 0.0), f.xy(wf / 2, 0.0), f.xy(wd / 2, -prof), f.xy(-wd / 2, -prof)],
                 [chao_f, chao_f, chao_d, chao_d])
    m.prisma(q, zb, zq, 3)
    z_ap = [min(chao_d, float(cota(*f.xy(s_, -prof - 0.8))) - 0.12) for s_ in (wd / 2, -wd / 2)]
    q, zq = _ccw([f.xy(-wd / 2, -prof), f.xy(wd / 2, -prof), f.xy(wd / 2, -prof - 0.8), f.xy(-wd / 2, -prof - 0.8)],
                 [chao_d, chao_d, z_ap[0], z_ap[1]])
    m.prisma(q, zb, zq, 3)

    def _laje(sc, dc, a_, b_, rot, sem):
        rr = np.random.default_rng(sem)
        cs = [(-a_, -b_), (a_, -b_), (a_, b_), (-a_, b_)]
        q = []
        for (u_, v_) in cs:
            u_, v_ = u_ * (0.85 + 0.3 * rr.random()), v_ * (0.85 + 0.3 * rr.random())
            q.append(f.xy(sc + u_ * math.cos(rot) - v_ * math.sin(rot), dc + u_ * math.sin(rot) + v_ * math.cos(rot)))
        tt_ = min(max(-dc / prof, 0.0), 1.0)
        z_ = chao_f + (chao_d - chao_f) * tt_
        if not shapely.Polygon(q).exterior.is_ccw:
            q = q[::-1]
        m.prisma(q, z_ - 0.04, z_ + 0.02, 4)
    _laje(0.25, -2.6, 0.45, 0.32, 0.15, 71)
    _laje(-0.35, -4.4, 0.38, 0.28, -0.2, 72)
    # aduelas largas do arco de fora (16, salientes 4 cm) e ombreiras de silhares
    arco_o = ogiva(0.0, wf + 0.8, chao_f, zs_f - chao_f, k=k, raio=(0.8 * wf + 0.4) / (wf + 0.8))[2:]
    for i in range(len(arco_f) - 1):
        quad4 = np.array([arco_f[i], arco_f[i + 1], arco_o[i + 1], arco_o[i]])
        c_ = quad4.mean(0)
        quad4 = c_ + (quad4 - c_) * np.array([0.95, 0.97])
        a_ = [f.p(s_, 0.0, z_) for s_, z_ in quad4]
        b_ = [f.p(s_, 0.04, z_) for s_, z_ in quad4]
        m.face(b_, 0)
        for ii in range(4):
            jj = (ii + 1) % 4
            m.face([a_[ii], a_[jj], b_[jj], b_[ii]], 0)
    for lado in (-1, 1):
        for jz in range(4):
            z0_, z1_ = chao_f + (zs_f - chao_f) * jz / 4 + 0.01, chao_f + (zs_f - chao_f) * (jz + 1) / 4 - 0.01
            e_ = 0.45 if jz % 2 == 0 else 0.32
            sa_, sb_ = sorted((lado * wf / 2, lado * (wf / 2 + e_)))
            m.caixa_face(f, sa_, sb_, 0.0, 0.04, z0_, z1_, 0)
    # brasão em relevo na aduela de fecho (alçado de L. Fontes: escudo de c. 0,5 × 0,6 m)
    z_fecho = chao_f + hf
    m.caixa_face(f, -0.25, 0.25, 0.0, 0.1, z_fecho + 0.05, z_fecho + 0.65, 4)
    # arco de dentro: aduelas, sem grade (foto 088, V08: a passagem está livre do lado do pátio)
    fi = Plano(f.xy(0.0, -prof), -t, -f.n)
    aduelas(m, fi, 0.0, wd, chao_d, chao_d + hd, 0.38, 0.03, n=13)
    # grade de ferro de quadrícula no extremo de fora da passagem (foto 088, V08, G08; L08): um portão retangular de
    # duas folhas, recuado 1,0 m da face de fora, de 3 m de alto; vê-se o arco quebrado de fora através dela. Antes eram portas de tábuas fechadas (volta 1, 16 dez. 2026).
    dg = -1.0
    tt = -dg / prof
    wg = wf + (wd - wf) * tt - 0.04                      # largura da passagem a essa profundidade
    zg0 = chao_f + (chao_d - chao_f) * tt
    zg1 = zg0 + 3.0                                      # na foto 088 a grade é retangular, c. 1,4 vezes mais alta do que larga,
    #                                                      metida num caixilho de cantaria; os cantos de cima entram na abóbada
    for sx in np.arange(-wg / 2, wg / 2 + 1e-6, wg / 14):  # prumos a c. 0,16 m e o caixilho
        e_ = 0.025 if abs(abs(sx) - wg / 2) < 1e-6 or abs(sx) < 1e-6 else 0.008
        m.caixa_face(f, sx - e_, sx + e_, dg - 0.02, dg + 0.02, zg0, zg1, 6)
    for zz in np.arange(zg0, zg1 + 1e-6, (zg1 - zg0) / 14):  # travessas
        e_ = 0.025 if abs(zz - zg0) < 1e-6 or abs(zz - zg1) < 1e-3 else 0.008
        m.caixa_face(f, -wg / 2, wg / 2, dg - 0.015, dg + 0.015, zz - e_, zz + e_, 6)
    m.objeto("torre_porta", "porta_sul", GRUPOS["Muralhas"], uv=3.0, vcor=patine_muro)
    MEDIDAS["torre_porta"] = {"topo": round(z_topo, 2), "topo_cerca_na_porta": round(z_bl, 2), "vao": [wf, hf],
                              "vao_dentro": [wd, hd], "passagem": round(prof, 2), "chao_fora": chao_f, "chao_dentro": chao_d}
    return f, z_topo


def porta_norte():
    """Porta Norte (fotografia e Street View, de dentro do revelim): vão em arco de 1,5 × 2,4 m aberto num rebaixo
    da cantaria onde a ponte levadiça encaixa quando sobe, entre duas pilastras e com um lintel por cima; os dois
    braços de madeira da levadiça saem por rasgos acima do arco e as correntes descem às pontas do tabuleiro, que
    está baixado sobre o fosso. Atravessa a cortina norte da muralha abaluartada, que segue dos dois lados."""
    c = np.array(PORTA_NORTE["c"])
    az = math.radians(PORTA_NORTE["az"])
    t = np.array([math.sin(az), math.cos(az)])
    n = np.array([-t[1], t[0]])  # para fora (norte)
    meia = PORTA_NORTE["meia"]
    f = Plano(c + n * meia, t, n=n)
    s0, s1 = PORTA_NORTE["s0"], PORTA_NORTE["s1"]
    blk = shapely.Polygon([f.xy(s0, 0), f.xy(s1, 0), f.xy(s1, -2 * meia), f.xy(s0, -2 * meia)])
    # topo do bloco: 466,2 m (condições, LiDAR); na posição nova a planta cai sobre a passagem e a hera, que o LiDAR sem
    # vegetação não mede (volta 1, 16 dez. 2026)
    z_topo = max(topo_em(blk.buffer(-0.2), 85), 466.2)
    # chão de fora e de dentro do MDT na posição nova (volta 1): antes 461,0 e 461,8 fixos, e o terreno (461,8 m à frente)
    # tapava o tabuleiro
    chao_f = round(float(cota(*f.xy(0.0, 3.3))), 2)
    chao_d = max(chao_f + 0.1, round(float(cota(*f.xy(0.0, -2 * meia - 1.0))), 2))
    soleira = chao_f + 0.25
    W_V, H_V = 1.5, 2.4                      # vão
    R0, R1, H_R, P_R = -0.95, 0.95, 2.65, 0.18  # rebaixo da levadiça (largura, altura, fundo)
    z_b = soleira + 3.25                     # braços da levadiça
    m = Malha(["alvenaria", "muro_topo", "intradorso", "calcada", "cantaria_lisa", "madeira", "ferro", "sombra", "tabuleiro"])
    fr = Plano(f.xy(0, -P_R), t, n=n)       # face do rebaixo
    passagem(m, fr, s0, s1, 2 * meia - P_R, chao_f - 1.0, z_topo, W_V, H_V, soleira, chao_d, mat="alvenaria",
             mat_topo="muro_topo")
    aduelas(m, fr, 0.0, W_V, soleira, soleira + H_V, 0.26, 0.04, n=11)
    # pilastras e lintel de cantaria à volta do rebaixo, rentes à face do muro
    for a_, b_ in ((s0, R0), (R1, s1)):
        m.caixa_face(f, a_, b_, -P_R, 0.0, chao_f - 1.0, z_topo, "alvenaria", topo=False)
    # por cima do rebaixo: o vão retangular de cima, com ombreiras e padieira de granito salientes (foto 184 e 182,
    # V05, G05; volta 2, lista 1): abertura de 1,0 × 0,7 m logo acima dos rasgos dos braços, recuada 0,17 m da face
    # (0,30 m da face das ombreiras), moldura de 1,4 × 1,05 m que sai 0,13 m
    VA, Z_V0, Z_V1 = 0.5, z_b + 0.17, z_b + 0.87          # meia largura e cotas do vão de cima
    PAD0, PAD1 = Z_V1, min(Z_V1 + 0.3, z_topo - 0.06)      # padieira
    m.caixa_face(f, R0, R1, -P_R, 0.0, soleira + H_R, Z_V0, "alvenaria", topo=False)
    for a_, b_ in ((R0, -VA), (VA, R1)):
        m.caixa_face(f, a_, b_, -P_R, 0.0, Z_V0, z_topo, "alvenaria", topo=False)
    m.caixa_face(f, -VA, VA, -P_R, 0.0, Z_V1, z_topo, "alvenaria", topo=False)
    # fundo do vão (escuro, com musgo: intradorso) e os lados, até à face do bloco da passagem
    m.face([f.p(-VA, -P_R + 0.01, Z_V0), f.p(VA, -P_R + 0.01, Z_V0), f.p(VA, -P_R + 0.01, Z_V1), f.p(-VA, -P_R + 0.01, Z_V1)], "intradorso")
    m.caixa_face(f, -VA, VA, -P_R + 0.01, 0.0, Z_V0 - 0.02, Z_V0, "cantaria_lisa", topo=True)   # peitoril
    for s_ in (-VA - 0.2, VA):                            # ombreiras
        m.caixa_face(f, s_, s_ + 0.2, 0.0, 0.13, Z_V0 - 0.04, PAD0, "cantaria_lisa", fundo=True)
    m.caixa_face(f, -VA - 0.2, VA + 0.2, 0.0, 0.13, PAD0, PAD1, "cantaria_lisa", fundo=True)    # padieira
    m.caixa_face(f, R0, R1, -P_R, 0.0, chao_f - 1.0, soleira, "cantaria_lisa", topo=False)
    # remate do lintel: cornija saliente por cima da porta (a caixa de cima na fotografia)
    m.caixa_face(f, s0 - 0.08, s1 + 0.08, -0.1, 0.12, z_topo - 0.05, z_topo + 0.22, "muro_topo")
    # braços da levadiça: saem por dois rasgos do lintel e avançam 1,6 m; correntes às pontas do tabuleiro
    L_T = 2.5                                # tabuleiro (= altura do rebaixo menos a soleira)
    for sb in (-0.72, 0.72):
        m.caixa_face(f, sb - 0.11, sb + 0.11, -0.02, 0.005, z_b - 0.13, z_b + 0.13, "sombra", topo=False)
        # metidos 0,3 m no muro (antes 0,6: a ponta de dentro ficava a mais de 0,4 m de tudo; técnico, volta 1)
        m.caixa_face(f, sb - 0.08, sb + 0.08, -0.3, 1.6, z_b - 0.09, z_b + 0.09, "madeira", fundo=True)
        m.barra(f.p(sb, 1.52, z_b - 0.09), f.p(sb * 1.15, L_T - 0.08, soleira + 0.12), 0.018, "ferro", k=4)
    # sem grade no vão: na foto 184 (V05, G05) o arco está aberto e vê-se a rocha do pátio (volta 1, 16 dez. 2026)
    # fosso por baixo do tabuleiro, com as paredes de cantaria, e o tabuleiro de pranchas baixado sobre ele
    F0, F1, FD = -1.0, 1.0, chao_f - 1.1
    # sem face de fundo: o terreno rebaixado é o fundo (classe terra, construir_terreno); a face "sombra" ficava 0,2–0,6 m
    # por baixo do MDT nos cantos e coplanar com ele no meio (técnico: enterrada; volta 1, 16 dez. 2026)
    for sf in (F0, F1):
        m.face([f.p(sf, 0.0, FD), f.p(sf, L_T + 0.1, FD), f.p(sf, L_T + 0.1, chao_f), f.p(sf, 0.0, chao_f)][:: 1 if sf < 0 else -1], "cantaria_lisa")
    m.face([f.p(F0, L_T + 0.1, FD), f.p(F1, L_T + 0.1, FD), f.p(F1, L_T + 0.1, chao_f), f.p(F0, L_T + 0.1, chao_f)][::-1], "cantaria_lisa")
    for k_ in range(9):
        a_ = -0.9 + k_ * 0.2
        m.caixa_face(f, a_ + 0.01, a_ + 0.19, 0.0, L_T, soleira - 0.08, soleira, "tabuleiro", fundo=True)
    for d_ in (0.25, L_T - 0.25):
        m.caixa_face(f, -0.95, 0.95, d_ - 0.07, d_ + 0.07, soleira - 0.2, soleira - 0.08, "tabuleiro", fundo=True)
    m.objeto("porta_norte", "porta_norte", GRUPOS["Muralhas"], uv=3.0, vcor=patine_muro)
    MEDIDAS["porta_norte"] = {"topo": round(z_topo, 2), "vao": [W_V, H_V], "chao_fora": chao_f, "chao_dentro": chao_d,
                              "levadica": {"tabuleiro": [1.8, L_T], "fosso_fundo": round(FD, 2)}}
    return f


def _tufo(m, c, r, achat, mat, k=7, seed=0):
    """Tufo de folhagem: esfera grosseira (anéis × segmentos) achatada segundo o vetor achat (3D, |achat| = fator)."""
    rng = np.random.default_rng(seed)
    c = np.asarray(c, float)
    na = unit(achat)
    fa = float(np.linalg.norm(achat))
    aneis = []
    for i in range(1, 4):
        th = math.pi * i / 4
        an = []
        for j in range(k):
            ph = 2 * math.pi * (j + 0.5 * (i % 2)) / k
            v = np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)])
            v = v - na * np.dot(v, na) * (1 - fa)
            an.append(c + v * r * (0.85 + 0.3 * rng.random()))
        aneis.append(an)
    topo = c + np.array([0, 0, 1.0]) * r * (1 - (1 - fa) * abs(na[2]))
    fundo = c - np.array([0, 0, 1.0]) * r * (1 - (1 - fa) * abs(na[2]))
    for j in range(k):
        jj = (j + 1) % k
        m.face([topo, aneis[0][j], aneis[0][jj]][::-1], mat)
        for i in range(2):
            m.face([aneis[i][j], aneis[i + 1][j], aneis[i + 1][jj], aneis[i][jj]], mat)
        m.face([fundo, aneis[2][jj], aneis[2][j]][::-1], mat)


def hera():
    """A hera que cobre a cortina a sudoeste da Porta Norte (Street View): tufos de folhagem verde-escura pela face de
    fora e por cima do muro, a descer mais junto à porta."""
    reg = next((r for r in MUR if r.get("hera")), None)
    if reg is None:
        return
    m = Malha(["hera"])
    c = np.array(PORTA_NORTE["c"])
    az = math.radians(PORTA_NORTE["az"])
    t = np.array([math.sin(az), math.cos(az)])
    n = np.array([-t[1], t[0]])
    z_t = float(np.median(reg["aneis"][0]["topo"]))
    f = Plano(c + n * 1.0, t, n=n)
    rng = np.random.default_rng(5)
    k = 0
    from mathutils import Vector
    bpy.context.view_layer.update()
    dg_h = bpy.context.evaluated_depsgraph_get()
    vs_h = np.concatenate([np.array(a["contorno"]) for r in MUR for a in r["aneis"]])
    ts_h = np.concatenate([np.array(a["topo"]) for r in MUR for a in r["aneis"]])
    kd_h = cKDTree(vs_h)
    # volta 2 (lista 8 e 9, G19/L05): os tufos param 0,7 m antes do bloco da porta (na vista de N a hera tapava o
    # lado da porta e lia-se como uma árvore à frente dela) e são um verde de hera mais vivo (foto 182, 066)
    for sv in np.arange(-6.8, PORTA_NORTE["s0"] - 0.95, 0.45):
        desce = 1.0 + 2.2 * max(0.0, 1 - (PORTA_NORTE["s0"] - sv) / 5.0)   # mais densa junto à porta
        for zv in np.arange(z_t + 0.2, z_t - desce, -0.5):
            if rng.random() < 0.15:
                continue
            # volta 2 (técnico): o centro do tufo a 0–8 cm da face (antes 5–20 cm), para o tufo tocar sempre o muro
            p_ = f.p(sv + rng.uniform(-0.2, 0.2), 0.08 * rng.random(), zv + rng.uniform(-0.2, 0.2))
            # encostado à face do muro que lá está (raio horizontal de fora para dentro): o pano não está sempre no
            # plano da porta e um tufo ficava a 0,4 m dele
            o_ = Vector((p_[0] + n[0] * 3.0, p_[1] + n[1] * 3.0, p_[2]))
            hit_, loc_, *_ = bpy.context.scene.ray_cast(dg_h, o_, Vector((-n[0], -n[1], 0.0)))
            if hit_ and (o_ - loc_).length < 4.5:
                p_ = (loc_.x + n[0] * 0.04, loc_.y + n[1] * 0.04, p_[2])
            _tufo(m, p_, 0.32 + 0.22 * rng.random(), np.array([*n, 0.0]) * 0.55, 0, seed=k)
            k += 1
        for dv in (-0.6, -1.4):
            p_ = f.p(sv + rng.uniform(-0.2, 0.2), dv, z_t + 0.1)
            r_ = 0.35 + 0.2 * rng.random()
            # volta 2 (técnico): o tufo de cima assenta no topo do muro onde está (cota do vértice do traçado mais
            # perto) e só se o sítio cai em cima do muro; antes ia à cota mediana e um ficava 1,6 m no ar
            if POL_MUROS.buffer(-0.2).contains(shapely.Point(p_[0], p_[1])):
                _, j_ = kd_h.query(p_[:2])
                _tufo(m, (p_[0], p_[1], float(ts_h[j_]) + 0.05), r_, np.array([0, 0, 0.6]), 0, seed=k)
            k += 1
    m.objeto("hera_porta_norte", "vegetacao", GRUPOS["Vegetacao"], uv=1.0)


def face_muro(o, nrm):
    """Ponto da face de fora do muro traçado (POL_MUROS) na normal que passa por o."""
    d_ = np.arange(-2.5, 2.5, 0.02)
    q = np.asarray(o) + np.outer(d_, nrm)
    dentro = shapely.contains_xy(POL_MUROS, q[:, 0], q[:, 1])
    return q[np.nonzero(dentro)[0].max()] + np.asarray(nrm) * 0.01 if dentro.any() else np.asarray(o, float)


def postigo():
    """Porta da traição (Street View e fotografia): arco estreito de 0,9 × 2,2 m na face de fora do troço noroeste da
    cerca, a 1,5 m do cunhal oeste da torre, emparedado ao fundo, e a rampa metálica com guarda que sobe até ele da
    lice, encostada à face (o LiDAR mostra-a como uma faixa 0,3–0,6 m acima da lice)."""
    o = np.array(POSTIGO["o"])
    t = unit(POSTIGO["t"])
    nrm = np.array([t[1], -t[0]])  # para fora (noroeste)
    w, h = POSTIGO["vao"]
    o = face_muro(o, nrm)
    f = Plano(o, -t, n=nrm)                 # s cresce para a torre
    ch_l = float(cota(*(o + nrm * 1.8)))    # chão da lice
    ch = ch_l + 0.55                         # soleira, no topo da rampa
    m = Malha(["cantaria_lisa", "sombra", "madeira", "ferro", "chapa", "muro_medieval", "folha_traicao"])
    # o muro traçado é maciço: o vão desenha-se para fora da face (ombreiras de 0,3 m) com o fundo escuro rente a ela
    vao(m, f, 0.0, w, ch, ch + h, 0.3, arco=True, mat_lado="muro_medieval", mat_fundo="sombra", d0=0.31)
    aduelas(m, f, 0.0, w, ch, ch + h, 0.24, 0.04, n=7, d0=0.31)
    m.caixa_face(f, -w / 2 - 0.24, w / 2 + 0.24, 0.0, 0.31, ch - 0.1, ch, "cantaria_lisa", topo=True)
    # folha de madeira castanho-avermelhada no fundo do vão, recuada 0,25 m da face das ombreiras (foto 180, V07,
    # G06; volta 2, lista 2): seis tábuas a prumo com juntas de 1 cm, recortadas pelo arco
    r_ = w / 2 - 0.005
    zc_ = ch + h - w / 2
    nt_ = 6
    lt_ = (2 * r_) / nt_
    for k_ in range(nt_):
        a_, b_ = -r_ + k_ * lt_ + 0.005, -r_ + (k_ + 1) * lt_ - 0.005
        za_ = zc_ + math.sqrt(max(r_ ** 2 - a_ ** 2, 0.0)) - 0.01
        zb_ = zc_ + math.sqrt(max(r_ ** 2 - b_ ** 2, 0.0)) - 0.01
        q_ = [f.xy(a_, 0.035), f.xy(b_, 0.035), f.xy(b_, 0.065), f.xy(a_, 0.065)]
        zz_ = [za_, zb_, zb_, za_]
        if not shapely.Polygon(q_).exterior.is_ccw:
            q_ = q_[::-1]                        # [A1, B1, B0, A0]: as cotas ficam na mesma ordem
        m.prisma(q_, ch + 0.005, zz_, "folha_traicao")
    # rampa: patamar à porta e um lanço que desce ao longo da face, para longe da torre
    L, Lp, Wr = POSTIGO["rampa"], 1.2, 1.2
    D0 = 0.34                                # a rampa fica à frente das ombreiras
    z_fim = float(cota(*(o + t * (L + Lp) + nrm * 1.8)))
    z_p = ch - 0.05
    m.caixa_face(f, -0.7, 0.7, D0, D0 + Wr, z_p - 0.06, z_p, "chapa", fundo=True)                 # patamar
    p0, p1 = -0.7, -0.7 - L
    m.face([f.p(p0, D0, z_p), f.p(p1, D0, z_fim), f.p(p1, D0 + Wr, z_fim), f.p(p0, D0 + Wr, z_p)][::-1], "chapa")
    m.face([f.p(p0, D0, z_p - 0.06), f.p(p1, D0, z_fim - 0.06), f.p(p1, D0 + Wr, z_fim - 0.06), f.p(p0, D0 + Wr, z_p - 0.06)], "chapa")
    m.face([f.p(p0, D0 + Wr, z_p - 0.06), f.p(p1, D0 + Wr, z_fim - 0.06), f.p(p1, D0 + Wr, z_fim), f.p(p0, D0 + Wr, z_p)][::-1], "chapa")
    # guarda: prumos, corrimão e duas travessas do lado de fora
    for sk in [0.7, p0] + list(np.linspace(p0, p1, int(L / 1.1) + 2)[1:]):
        zk = z_p if sk >= p0 else z_p + (z_fim - z_p) * (p0 - sk) / L
        m.barra(f.p(sk, D0 + Wr - 0.03, zk), f.p(sk, D0 + Wr - 0.03, zk + 1.0), 0.02, "ferro", k=4)
    for zz in (1.0, 0.55):
        m.barra(f.p(0.7, D0 + Wr - 0.03, z_p + zz), f.p(p0, D0 + Wr - 0.03, z_p + zz), 0.018, "ferro", k=4)
        m.barra(f.p(p0, D0 + Wr - 0.03, z_p + zz), f.p(p1, D0 + Wr - 0.03, z_fim + zz), 0.018, "ferro", k=4)
    # três mísulas (canhoeiras) de pedra junto ao topo da face de fora (foto 180, V07, G07; volta 1, 16 dez. 2026):
    # blocos de 0,45 × 0,5 m que saem 0,5 m, a c. 1,3 m abaixo do adarve, a meio do pano, longe da torre
    for sm in (5.6, 6.5, 7.4):
        q = face_muro(o + t * sm, nrm) - nrm * 0.02
        z_m = 468.0 - 1.3
        base = [q - t * 0.22, q + t * 0.22, q + t * 0.22 + nrm * 0.5, q - t * 0.22 + nrm * 0.5]
        a2 = sum(base[i][0] * base[(i + 1) % 4][1] - base[(i + 1) % 4][0] * base[i][1] for i in range(4))
        m.prisma(base if a2 > 0 else base[::-1], z_m - 0.5, z_m, "muro_medieval", fundo=True)
    m.objeto("postigo", "postigo", GRUPOS["Muralhas"], uv=3.0, vcor=patine_muro)
    MEDIDAS["postigo"] = {"centro": [round(float(o[0]), 2), round(float(o[1]), 2)], "chao": round(ch, 2), "vao": [w, h],
                          "rampa_m": L}
    return o, ch


def porta_cerca_sul():
    """Porta pequena na base da cerca sul, a c. 4,5 m do cunhal sudoeste, ao lado da ala sul do museu (fotografia de
    drone de sul e Street View): vão retangular de 0,9 × 1,7 m com ombreiras e padieira de granito, porta de
    madeira recuada."""
    o0 = np.array(PORTA_CERCA_SUL["o"])
    t = unit(PORTA_CERCA_SUL["t"])
    nrm = np.array([t[1], -t[0]])            # para fora (sul)
    o = face_muro(o0, nrm)
    f = Plano(o, t, n=nrm)
    w, h = PORTA_CERCA_SUL["vao"]
    ch = float(cota(*(o + nrm * 1.0))) + 0.05
    m = Malha(["cantaria_lisa", "sombra", "madeira", "muro_medieval"])
    # o muro traçado é maciço: o vão desenha-se para fora da face (0,3 m) com o fundo escuro rente a ela
    vao(m, f, 0.0, w, ch, ch + h, 0.3, arco=False, mat_lado="muro_medieval", mat_fundo="sombra", d0=0.31)
    for a_, b_ in ((-w / 2 - 0.3, -w / 2), (w / 2, w / 2 + 0.3)):
        m.caixa_face(f, a_, b_, 0.0, 0.33, ch, ch + h, "muro_medieval")                                # ombreiras
    m.caixa_face(f, -w / 2 - 0.35, w / 2 + 0.35, 0.0, 0.35, ch + h, ch + h + 0.42, "muro_medieval")   # padieira
    m.caixa_face(f, -w / 2 - 0.1, w / 2 + 0.1, 0.0, 0.45, ch - 0.15, ch, "cantaria_lisa")             # soleira
    m.objeto("porta_cerca_sul", "cerca", GRUPOS["Muralhas"], uv=3.0, vcor=patine_muro)
    MEDIDAS["porta_cerca_sul"] = {"centro": [round(float(o[0]), 2), round(float(o[1]), 2)], "chao": round(ch, 2), "vao": [w, h]}
    return o, ch


def guarita(m, c, z0, dir_fora, r=0.62, alt=2.1):
    """Guarita redonda (fotografia do cunhal SE): mísula em cone invertido com gárgula, corpo cilíndrico com
    seteiras, cornija, cúpula de pedra e pináculo."""
    dfo = unit(dir_fora)
    m.cilindro(c, 0.15, z0 - 1.25, z0 - 0.05, 0, k=14, topo=False, r1=r)
    m.cilindro(c, r, z0 - 0.05, z0 + 0.12, 0, k=16, r1=r + 0.06)                     # cordão
    m.cilindro(c, r, z0 + 0.12, z0 + alt, 0, k=16, topo=False)                       # corpo
    m.cilindro(c, r + 0.07, z0 + alt, z0 + alt + 0.14, 0, k=16, topo=False)          # cornija
    m.face([(c[0] + (r + 0.07) * math.cos(a), c[1] + (r + 0.07) * math.sin(a), z0 + alt) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)][::-1], 0)
    # cúpula em três anéis
    zz = z0 + alt + 0.14
    rs = [r + 0.03, r * 0.85, r * 0.55, 0.12]
    hs = [0.0, 0.2, 0.38, 0.5]
    for i in range(3):
        m.cilindro(c, rs[i], zz + hs[i], zz + hs[i + 1], 0, k=16, topo=False, r1=rs[i + 1])
    m.cilindro(c, 0.12, zz + 0.5, zz + 0.62, 0, k=8, r1=0.0)                         # pináculo
    m.cilindro(c, 0.06, zz + 0.62, zz + 0.74, 0, k=8)
    # seteiras (frestas escuras) para fora e para os lados
    for ang in (-60, 0, 60):
        a = math.atan2(dfo[1], dfo[0]) + math.radians(ang)
        p = c + np.array([math.cos(a), math.sin(a)]) * (r + 0.005)
        tt = np.array([-math.sin(a), math.cos(a)])
        w = 0.11 if ang else 0.16
        z_a, z_b = (z0 + 1.15, z0 + 1.55) if ang else (z0 + 1.2, z0 + 1.6)
        q0, q1 = p - tt * w, p + tt * w
        m.face([(*q0, z_a), (*q1, z_a), (*q1, z_b), (*q0, z_b)], 1)
    # gárgula de pedra por baixo, para fora (fotografia)
    # nasce no eixo da mísula (metida na pedra) e cai só 3 cm: antes começava a 0,25 m do eixo e descia 10 cm, e a
    # ponta solta ficava a mais de 0,4 m de tudo (técnico: a flutuar; volta 1, 16 dez. 2026)
    m.barra((*c, z0 - 0.80), (*(c + dfo * (r * 0.4 + 0.75)), z0 - 0.83), 0.11, 0, k=6)


def guaritas():
    m = Malha(["muro_medieval", "sombra"])
    out = []
    # cunhal SE do bloco alto da cerca (fotografia): no canto (19,8, -30,2), por cima do topo
    vs = np.concatenate([np.array(a["contorno"]) for r in MUR for a in r["aneis"]])
    ts = np.concatenate([np.array(a["topo"]) for r in MUR for a in r["aneis"]])
    kd = cKDTree(vs)
    # Volta 1 (16 dez. 2026, G10): também nas pontas dos baluartes SO, SE e NE (fotos V01/024, V09/079, 041, 081,
    # 043; pontas lidas na ortofoto 2025 sobre o traçado do LiDAR)
    # A do cunhal da porta sul vai para o canto SO da massa a nascente, encostada ao arco (fotos 054 e 112: c. 2,5 m do
    # eixo do arco; G09); antes estava no canto SE, a 6 m (volta 1, 16 dez. 2026)
    for c, dfo in (((15.9, -30.6), (-0.6, -0.8)), ((-31.0, 3.0), (-1.0, 0.25)), ((-14.6, -47.0), (-0.3, -1.0)),
                   ((28.8, -41.0), (0.6, -0.8)), ((37.0, -1.6), (1.0, 0.1))):
        # assenta no vértice do muro mais próximo do cunhal, recuada 0,35 m para dentro; cota do topo medido
        _, j = kd.query(c)
        c = vs[j] - unit(dfo) * 0.35
        z0 = float(np.max(ts[kd.query_ball_point(vs[j], 1.5)])) + 0.1
        guarita(m, c, z0, dfo)
        out.append([round(float(c[0]), 2), round(float(c[1]), 2), round(z0, 2)])
    m.objeto("guaritas", "guaritas", GRUPOS["Muralhas"], uv=2.0, vcor=patine_muro)
    MEDIDAS["guaritas"] = out


def canhoes():
    """Três canhões de ferro em reparos de madeira nos terraplenos dos baluartes SO, SE e NE (L06, fotos 042, 043,
    085; volta 2, lista 9), em cima da muralha abaluartada, a 2,5–12 m das guaritas ao longo do pano de fora, junto à
    aresta e apontados para fora (volta 3). A cota sai do topo construído (raio de cima para baixo nos muros)."""
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    from mathutils import Vector
    m = Malha(["ferro", "madeira"])
    out = []

    def tambor(p0, p1, r, mat, k):
        """Cilindro fechado de p0 a p1 (rodas e cano)."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        ax = unit(p1 - p0)
        a1 = unit(np.cross(ax, [0, 0, 1] if abs(ax[2]) < 0.9 else [1, 0, 0]))
        a2 = np.cross(ax, a1)
        ang = np.linspace(0, 2 * math.pi, k, endpoint=False)
        c0 = [tuple(p0 + r * (math.cos(t) * a1 + math.sin(t) * a2)) for t in ang]
        c1 = [tuple(p1 + r * (math.cos(t) * a1 + math.sin(t) * a2)) for t in ang]
        for i in range(k):
            j = (i + 1) % k
            m.face([c0[i], c0[j], c1[j], c1[i]], mat)
        m.face(c0[::-1], mat)
        m.face(c1, mat)
    gu = MEDIDAS["guaritas"]   # [x, y, z0] na ordem de guaritas(): SE da porta, NO, SO, SE, NE

    def chao_em(q):
        hit, loc, _n, _i, ob, _m = bpy.context.scene.ray_cast(dg, Vector((float(q[0]), float(q[1]), 500.0)), Vector((0, 0, -1)))
        return (loc.z, ob.name) if hit else (float(cota(*q)), "")
    # Volta 3 (queixa do Tiago, 17 dez.: "os canhões estão em partes baixas"): a procura recuava da guarita para
    # dentro e caía no fundo dos recintos dos baluartes. Nas fotos 042, 043, 068 e 085 os canhões estão em cima, no
    # terrapleno junto ao parapeito, apontados para fora. Agora corre-se o pano de fora da muralha abaluartada a partir
    # da guarita (2,5 a 12 m), e o canhão fica no topo, perpendicular ao pano, com a boca a 0,15 m da aresta, onde o
    # topo tem largura para o reparo e o cano (plano a 0,12 m) e por fora há mais de 2 m de queda.
    pols_b = [poligono_muro(r).buffer(0) for r in ABALUARTADA]
    for k in (2, 3, 4):
        g0 = np.array(gu[k][:2])
        cands = []
        for pol in pols_b:
            if pol.distance(shapely.Point(*g0)) > 14.0:
                continue
            dentro = pol.buffer(-0.12)
            for anel in [pol.exterior] + list(pol.interiors):
                for s_ in np.arange(0.0, anel.length, 0.25):
                    q = np.array(anel.interpolate(s_).coords[0])
                    dist = float(np.linalg.norm(q - g0))
                    if not 2.5 < dist < 14.0:
                        continue
                    q2 = np.array(anel.interpolate((s_ + 0.3) % anel.length).coords[0])
                    t_ = unit(q2 - q)
                    dn = np.array([t_[1], -t_[0]])
                    if pol.contains(shapely.Point(*(q + dn * 0.3))):
                        dn = -dn          # dn: para fora do pano
                    if np.dot(dn, unit(q - CENTRO_CASTELO)) < 0.3 or shapely.LineString(
                            [tuple(q + dn * 0.5), tuple(q + dn * 30.0)]).intersects(POL_TUDO):
                        continue          # só panos virados para fora do castelo (nada de muro à frente: não para um recinto)
                    # 1.º o canhão inteiro em cima (boca a 0,2 m da aresta); se não cabe (topos estreitos do baluarte
                    # SO), o cano a sair 0,35 m por cima da aresta, como na foto 068 (cano pousado no parapeito)
                    for modo, recuo, filas, angs in ((0, 1.75, (-0.7, 0.0, 0.7, 1.45), (0, 25, -25, 45, -45)),
                                                     (1, 1.2, (-0.7, 0.0, 0.7), (0, 25, -25, 45, -45, 60, -60))):
                        feito = False
                        for ang in angs:
                            a_r = math.radians(ang)
                            d = np.array([dn[0] * math.cos(a_r) - dn[1] * math.sin(a_r), dn[0] * math.sin(a_r) + dn[1] * math.cos(a_r)])
                            n = np.array([-d[1], d[0]])
                            p = q - d * recuo / math.cos(a_r)
                            pts = [p + d * a_ + n * b_ for a_ in filas for b_ in (-0.35, 0.0, 0.35)]
                            # em cima do traçado do LiDAR (não nas fendas fechadas pela muralha_unida)
                            if all(dentro.contains(shapely.Point(*x)) and POL_TRACADA_B.contains(shapely.Point(*x)) for x in pts):
                                cands.append((modo, dist, p, d, n, pts, q, dn))
                                feito = True
                                break
                        if feito:
                            break
        cands.sort(key=lambda c: (c[0], c[1]))
        melhor, reserva = None, None
        for _modo, dist, p, d, n, pts, q, dn in cands:
            hs = [chao_em(x) for x in pts]
            zz = [h[0] for h in hs]
            if any(not h[1].startswith("muralha_abaluartada") for h in hs):
                continue
            if max(zz) - float(cota(*(q + dn * 1.5))) < 1.8:
                continue
            if max(zz) - min(zz) <= 0.12:
                melhor = (p, min(zz), d, n)
                break
            if reserva is None and max(zz) - min(zz) <= 0.3:
                reserva = (p, min(zz), d, n)
        melhor = melhor or reserva
        if melhor is None:
            continue
        p, z0, d, n = melhor
        # reparo: caixa de 1,3 x 0,5 m, 0,4 m de alto; rodas de 0,28 m no eixo da frente e de trás
        caixa = [tuple(p + d * a_ + n * b_) for a_, b_ in ((-0.65, -0.25), (0.65, -0.25), (0.65, 0.25), (-0.65, 0.25))]
        if not shapely.Polygon(caixa).exterior.is_ccw:
            caixa = caixa[::-1]
        m.prisma(caixa, z0 - 0.03, z0 + 0.4, 1, fundo=True)
        for a_ in (-0.4, 0.4):
            for s_ in (-1, 1):
                w0 = p + d * a_ + n * s_ * 0.25
                tambor((*w0, z0 + 0.28), (*(w0 + n * s_ * 0.08), z0 + 0.28), 0.28, 1, 12)
        # cano de ferro, um pouco levantado, a sair 0,9 m para a frente do reparo
        tambor((*(p - d * 0.6), z0 + 0.5), (*(p + d * 1.55), z0 + 0.58), 0.13, 0, 10)
        out.append([round(float(p[0]), 2), round(float(p[1]), 2), round(z0, 2)])
    m.objeto("canhoes", "baluartes", GRUPOS["Muralhas"], uv=None)
    MEDIDAS["canhoes"] = out


# ---------------------------------------------------------------- museu (no pátio)

def _hip(m, quad, z_beiral, z_cume, beiral=0.45, mat=0, mat_sob=None):
    """Telhado de quatro águas sobre um quadrilátero (cume ao longo dos lados maiores), com beiral."""
    q = shapely.Polygon(quad)
    if not q.exterior.is_ccw:
        quad = quad[::-1]
    q = np.array(shapely.Polygon(quad).buffer(beiral, join_style="mitre").exterior.coords)[:-1]
    if len(q) != 4:
        q = np.array(quad, float)
    if not shapely.Polygon(q).exterior.is_ccw:
        q = q[::-1]
    l01 = np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[3] - q[2])
    l12 = np.linalg.norm(q[2] - q[1]) + np.linalg.norm(q[0] - q[3])
    if l12 > l01:
        q = np.roll(q, -1, 0)
    # p0p1 e p2p3 são os lados compridos; p1p2 e p3p0 os topos
    m_a = (q[3] + q[0]) / 2
    m_b = (q[1] + q[2]) / 2
    ax = unit(m_b - m_a)
    hw = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    L = np.linalg.norm(m_b - m_a)
    k = min(hw, 0.45 * L)
    ra, rb = m_a + ax * k, m_b - ax * k
    zb = z_beiral - 0.0
    P = lambda p, z: (p[0], p[1], z)  # noqa: E731
    m.face([P(q[0], zb), P(q[1], zb), P(rb, z_cume), P(ra, z_cume)], mat)
    m.face([P(q[1], zb), P(q[2], zb), P(rb, z_cume)], mat)
    m.face([P(q[2], zb), P(q[3], zb), P(ra, z_cume), P(rb, z_cume)], mat)
    m.face([P(q[3], zb), P(q[0], zb), P(ra, z_cume)], mat)
    m.face([P(p, zb - 0.02) for p in q[::-1]], mat if mat_sob is None else mat_sob)
    # beirado (testa do beiral)
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        m.face([P(a, zb - 0.12), P(b, zb - 0.12), P(b, zb), P(a, zb)], mat if mat_sob is None else mat_sob)


def _janelas(m, a, b, z0, z1, passo, w, h, z_peit, porta=None, so=None):
    """Janelas (vidro em caixilho vermelho-escuro) e uma porta, numa fachada de a para b (vista de fora). A parede
    rebocada fica 2 cm para dentro da planta, por isso a folha, o caixilho e o vidro ficam à face, um pouco salientes
    (antes ficavam por trás da parede e não se viam; revisão do perito, 16 nov.)."""
    t = unit(np.asarray(b) - np.asarray(a))
    f = Plano(a, t, n=np.array([t[1], -t[0]]))
    L = float(np.linalg.norm(np.asarray(b) - np.asarray(a)))
    n = max(1, int((L - 1.5) // passo))
    ss = np.linspace(-(n - 1) / 2 * passo, (n - 1) / 2 * passo, n) + L / 2
    for k, s in enumerate(ss):
        if so is not None and k not in so:
            continue
        if porta is not None and k == porta:
            m.caixa_face(f, s - 0.45, s + 0.45, 0.0, 0.03, z0 + 0.02, z0 + 2.12, "madeira_porta")
            m.caixa_face(f, s - 0.52, s + 0.52, 0.0, 0.02, z0 + 0.02, z0 + 2.19, "caixilho")
            continue
        m.caixa_face(f, s - w / 2 - 0.05, s + w / 2 + 0.05, 0.0, 0.025, z_peit - 0.05, z_peit + h + 0.05, "caixilho")
        m.caixa_face(f, s - w / 2, s + w / 2, 0.0, 0.035, z_peit, z_peit + h, "vidro")
        m.caixa_face(f, s - 0.025, s + 0.025, 0.0, 0.045, z_peit, z_peit + h, "caixilho")  # junta das folhas
        m.caixa_face(f, s - w / 2 - 0.08, s + w / 2 + 0.08, 0.0, 0.06, z_peit - 0.08, z_peit - 0.05, "cantaria_lisa")


def museu():
    """Os edifícios do museu no pátio (fotografias de drone e satélite): duas alas de paredes rebocadas a branco
    com soco de granito e telhados de quatro águas de telha, e entre elas a galeria envidraçada de cobertura plana.
    Planta do LiDAR e do satélite; cornijas e cumes do LiDAR."""
    m = Malha(["reboco", "telha", "cantaria_lisa", "vidro_galeria", "madeira_porta", "metal", "sombra", "vidro", "caixilho"])
    out = {}
    for nome, quad in (("ala_oeste", ALA_OESTE), ("ala_sul", ALA_SUL)):
        q = np.array(quad, float)
        if not shapely.Polygon(q).exterior.is_ccw:
            q = q[::-1]
        pol = shapely.Polygon(q)
        chao = float(np.percentile(cota(*np.array(pol.buffer(1.0).exterior.coords).T), 15))
        z_cume = topo_em(pol.buffer(-0.5), 97)
        anel = pol.buffer(-0.3).difference(pol.buffer(-1.2))
        z_beir = topo_em(anel, 15)
        z_beir = min(max(z_beir, chao + 2.7), z_cume - 0.8)
        m.prisma(list(q), chao - 0.8, chao + 0.45, 2, topo=False)      # soco de granito
        b = list(np.array(pol.buffer(-0.02, join_style="mitre").exterior.coords)[:-1])
        if not shapely.Polygon(b).exterior.is_ccw:
            b = b[::-1]
        m.prisma(b, chao + 0.45, z_beir, 0, topo=False)
        _hip(m, list(q), z_beir, z_cume, beiral=0.45, mat=1, mat_sob=0)
        out[nome] = {"chao": round(chao, 2), "beiral": round(z_beir, 2), "cume": round(z_cume, 2)}
    # fachadas para o pátio: ala oeste a nascente, ala sul a norte (fotografia: janelas e portas)
    qo = np.array(ALA_OESTE)
    ch = out["ala_oeste"]["chao"]
    _janelas(m, qo[1], qo[2], ch, out["ala_oeste"]["beiral"], 2.8, 0.9, 1.2, ch + 1.0, porta=1)
    qs = np.array(ALA_SUL)
    ch = out["ala_sul"]["chao"]
    # ala sul (foto da galeria da ficha): só a porta vermelho-escura e uma janela pequena de 0,6 × 0,7 m
    _janelas(m, qs[1], qs[0], ch, out["ala_sul"]["beiral"], 2.8, 0.6, 0.7, ch + 1.3, porta=0, so=(0, 1))
    # galeria envidraçada
    q = np.array(CORREDOR, float)
    if not shapely.Polygon(q).exterior.is_ccw:
        q = q[::-1]
    pol = shapely.Polygon(q)
    chao = float(np.percentile(cota(*np.array(pol.exterior.coords).T), 20))
    zt = min(topo_em(pol.buffer(-0.4), 60), chao + 3.4)
    m.prisma(list(q), chao - 0.5, chao + 0.3, 2, topo=False)
    m.prisma(list(q), chao + 0.3, zt - 0.35, 3, topo=False)
    tt = list(np.array(pol.buffer(0.25, join_style="mitre").exterior.coords)[:-1])
    if not shapely.Polygon(tt).exterior.is_ccw:
        tt = tt[::-1]
    m.prisma(tt, zt - 0.35, zt - 0.1, 5)
    m.face([(*p, zt - 0.1) for p in tt], 3)
    # montantes de metal da galeria
    for i in range(4):
        a_, b_ = q[i], q[(i + 1) % 4]
        L = np.linalg.norm(b_ - a_)
        for s in np.arange(0, L + 1e-6, max(L / max(1, round(L / 1.8)), 0.5)):  # montantes de 6 cm a cada 1,8 m
            p = a_ + (b_ - a_) * (s / L)
            m.barra((*p, chao + 0.3), (*p, zt - 0.35), 0.03, 5, k=4)
    out["galeria"] = {"chao": round(chao, 2), "cobertura": round(zt, 2)}
    ob_m = m.objeto("museu", "museu", GRUPOS["Museu"], uv=2.0)
    telhas.uv_pendente(ob_m, ("telha",), prefixo=False)
    MEDIDAS["museu"] = out


# ---------------------------------------------------------------- espigueiros

def lista_espigueiros():
    """Espigueiros: as plantas estreitas do OSM (c. 5 × 2 m) na eira a sul e sudoeste do castelo, e as manchas do
    LiDAR com a forma de um espigueiro que o OSM não tem. Comprimento, largura e orientação da planta; cume do
    LiDAR (o ponto mais alto da classe 6 dentro da planta)."""
    lst = []
    for f in F["edificios"]:
        g = shapely.geometry.shape(f["geometria"])
        if g.geom_type != "Polygon":
            continue
        c = g.centroid
        if not (c.y < -45 and c.x < 25 and X0 + 2.5 < c.x < X1 - 2.5 and Y0 + 2.5 < c.y < Y1 - 2.5):
            continue
        r = np.array(g.minimum_rotated_rectangle.exterior.coords)[:4]
        e = [np.linalg.norm(r[1] - r[0]), np.linalg.norm(r[2] - r[1])]
        if min(e) > 2.9 or g.area > 40 or max(e) < 3.4:  # o que é mais curto ou mais largo são arrumos
            continue
        k = int(np.argmax(e))
        d = r[k + 1] - r[k]
        lst.append({"c": (c.x, c.y), "L": max(e), "W": min(e), "az": math.degrees(math.atan2(d[0], d[1])) % 180, "fonte": "OSM"})
    pts = np.array([e["c"] for e in lst]) if lst else np.zeros((0, 2))
    for e in json.loads((AQUI / "dados" / "espigueiros_lidar.json").read_text()):
        c = np.array(e["c"])
        if len(pts) and np.min(np.linalg.norm(pts - c, axis=1)) < 3.0:
            continue
        if not (1.6 <= e["W"] <= 3.4 and 3.0 <= e["L"] <= 9.0 and e["hmax"] > 2.2 and e["cls6"] > 0.5):
            continue
        if not (c[1] < -45 and c[0] < 25 and X0 + 2.5 < c[0] < X1 - 2.5 and Y0 + 2.5 < c[1] < Y1 - 2.5):
            continue
        lst.append({"c": tuple(c), "L": e["L"], "W": max(e["W"] - 0.4, 1.8), "az": e["az"] % 180, "fonte": "LiDAR"})
    for e in lst:
        c = np.array(e["c"])
        t = np.array([math.sin(math.radians(e["az"])), math.cos(math.radians(e["az"]))])
        n = np.array([-t[1], t[0]])
        ss, dd = np.meshgrid(np.linspace(-e["L"] / 2 + 0.3, e["L"] / 2 - 0.3, 9), np.linspace(-0.5, 0.5, 5))
        p = c + t * ss.ravel()[:, None] + n * dd.ravel()[:, None]
        e["cume"] = float(np.percentile(amostra(MDS, LX0, LY0, LP, p[:, 0], p[:, 1], 0), 95))
        pc = c + t * np.linspace(-e["L"] / 2, e["L"] / 2, 7)[:, None]
        zc = cota(pc[:, 0], pc[:, 1])
        e["chao_min"], e["chao_max"] = float(zc.min()), float(zc.max())
        # o cume dos espigueiros fica a 3,3–3,8 m do chão; onde o MDS dá mais é uma árvore ou uma casa por cima
        if not (2.9 <= e["cume"] - e["chao_max"] <= 4.3):
            e["cume"] = e["chao_max"] + 3.55
    return lst


def espigueiro(m, e, i):
    """Um espigueiro de Lindoso (fotografias): pés de granito aos pares com as mesas (discos) por cima, a soleira de
    lajes, o corpo de esteios de granito com grades de ripas de madeira nos lados compridos, as empenas de granito
    (numa delas a porta de madeira em arco), o telhado de lajes de duas águas e a cruz e o pináculo nos topos."""
    c = np.array(e["c"])
    t = np.array([math.sin(math.radians(e["az"])), math.cos(math.radians(e["az"]))])
    f = Plano(c, t)
    L = float(np.clip(e["L"], 3.0, 12.0))
    Wt = float(np.clip(e["W"], 1.7, 2.6))                     # largura do telhado (a planta do OSM)
    wb = float(np.clip(Wt - 0.7, 1.0, 1.6)) / 2               # meia largura do corpo
    lb = L / 2 - 0.25                                         # meio comprimento do corpo
    cume = e["cume"]
    alt_t = (wb + 0.3) * math.tan(math.radians(27))           # altura do telhado (lajes a 27°)
    z_mesa = e["chao_max"] + 0.95                             # face de cima das mesas
    z_sol = z_mesa + 0.2                                      # soleira
    z_beir = max(cume - alt_t, z_sol + 1.35)
    cume = z_beir + alt_t
    G, GR, LJ, MD, SB = 0, 1, 2, 3, 4                         # granito, grade, lajes, madeira, sombra
    # pés e mesas aos pares
    npar = max(2, int(round(2 * lb / 1.7)) + 1)
    for s in np.linspace(-lb + 0.3, lb - 0.3, npar):
        for d in (-wb + 0.18, wb - 0.18):
            p = f.xy(s, d)
            zc = float(cota(*p))
            m.caixa_face(f, s - 0.15, s + 0.15, d - 0.15, d + 0.15, zc - 0.4, z_mesa - 0.2, G)
            m.cilindro(p, 0.38, z_mesa - 0.2, z_mesa - 0.08, G, k=8, r1=0.46)
            m.cilindro(p, 0.46, z_mesa - 0.08, z_mesa, G, k=8)
            m.caixa_face(f, s - 0.14, s + 0.14, d - 0.14, d + 0.14, z_mesa, z_sol - 0.18, G)  # calço
    # soleira (lajes do fundo) a todo o comprimento
    m.caixa_face(f, -lb - 0.08, lb + 0.08, -wb - 0.08, wb + 0.08, z_sol - 0.2, z_sol, G)
    # lados compridos: esteios e grades
    nst = max(2, int(math.ceil(2 * lb / 0.95)))
    ss = np.linspace(-lb, lb, nst + 1)
    lp = 0.17
    for lado in (-1, 1):
        d0, d1 = (wb - 0.16, wb) if lado > 0 else (-wb, -wb + 0.16)
        for k_, s in enumerate(ss):
            a_ = max(s - lp / 2, -lb)
            b_ = min(s + lp / 2, lb)
            m.caixa_face(f, a_, b_, d0, d1, z_sol, z_beir - 0.2, G)
        for a_, b_ in zip(ss[:-1], ss[1:]):
            # grade recuada 4 cm, com a moldura de cima e de baixo em granito
            dd = (wb - 0.14, wb - 0.04) if lado > 0 else (-wb + 0.04, -wb + 0.14)
            m.caixa_face(f, a_ + lp / 2, b_ - lp / 2, dd[0], dd[1], z_sol + 0.12, z_beir - 0.32, GR)
            m.caixa_face(f, a_ + lp / 2, b_ - lp / 2, d0, d1, z_sol, z_sol + 0.12, G)
            m.caixa_face(f, a_ + lp / 2, b_ - lp / 2, d0, d1, z_beir - 0.32, z_beir - 0.2, G)
    # interior escuro (vê-se pelas frestas)
    m.caixa_face(f, -lb + 0.15, lb - 0.15, -wb + 0.14, wb - 0.14, z_sol, z_beir - 0.2, SB)
    # padieira (viga de cima) a todo o comprimento
    m.caixa_face(f, -lb, lb, -wb, wb, z_beir - 0.2, z_beir, G)
    # empenas de granito nos topos, com a porta em arco numa delas
    porta = 1 if i % 2 else -1
    for topo in (-1, 1):
        s0, s1 = (lb - 0.2, lb) if topo > 0 else (-lb, -lb + 0.2)
        m.caixa_face(f, s0, s1, -wb, wb, z_sol, z_beir, G)
        sf = s1 if topo > 0 else s0
        # topo das empenas 1 cm por baixo da face de baixo do telhado (antes ficava uma fresta de 0,05–0,15 m)
        z_e = cume - (wb + 0.02) * math.tan(math.radians(27)) - 0.01
        pts = [(-wb - 0.02, z_e), (wb + 0.02, z_e), (0.0, cume - 0.01)]
        for sx in (s0, s1):
            m.face([(*f.xy(sx, d), z) for d, z in (pts if (sx == s1) == (topo > 0) else pts[::-1])], G)
        for (d1_, z1_), (d2_, z2_) in ((pts[1], pts[2]), (pts[2], pts[0])):
            m.face([(*f.xy(s0, d1_), z1_), (*f.xy(s1, d1_), z1_), (*f.xy(s1, d2_), z2_), (*f.xy(s0, d2_), z2_)], G)
        if topo == porta:
            fe = Plano(f.xy(sf, 0), (f.n if topo > 0 else -f.n), n=(t if topo > 0 else -t))
            wd = min(0.62, 2 * wb - 0.45)
            zb_ = z_sol + 0.08
            zt_ = min(z_beir - 0.12, zb_ + 1.15)
            m.face([fe.p(s_, 0.012, z_) for s_, z_ in contorno_vao(0.0, wd, zb_, zt_, True, 10)], MD)
            for s_ in np.linspace(-wd / 2 + 0.1, wd / 2 - 0.1, 4):
                m.face([fe.p(s_ - 0.008, 0.016, zb_ + 0.05), fe.p(s_ + 0.008, 0.016, zb_ + 0.05),
                        fe.p(s_ + 0.008, 0.016, zt_ - wd / 2 - 0.02), fe.p(s_ - 0.008, 0.016, zt_ - wd / 2 - 0.02)], SB)
    # telhado de lajes: duas águas com beiral de 0,3 m nos lados e 0,15 m nos topos, e o cume
    ov, ot, esp = 0.3, 0.15, 0.09
    for lado in (-1, 1):
        d_b = lado * (wb + ov)
        z_b = cume - (wb + ov) * math.tan(math.radians(27))
        a = [f.p(-lb - ot, 0.0, cume), f.p(lb + ot, 0.0, cume), f.p(lb + ot, d_b, z_b), f.p(-lb - ot, d_b, z_b)]
        b = [(p[0], p[1], p[2] + esp) for p in a]
        if lado < 0:
            a, b = a[::-1], b[::-1]
        m.face(b, LJ)
        m.face(a[::-1], LJ)
        for k_ in range(4):
            p, q = k_, (k_ + 1) % 4
            m.face([a[p], a[q], b[q], b[p]], LJ)
        # forro por baixo do beiral, da aba do telhado à padieira (z_beir = cota da aba): fecha a fresta de 0,15 m
        # entre o telhado e o muro e assenta o telhado (técnico: a flutuar; volta 1, 16 dez. 2026)
        # (1 cm por baixo da aba e 1 cm para lá dela: o teste do tecnico.py só liga peças por arestas de duas faces, e a
        # aresta da aba já tem três; assim a aba assenta no forro e o forro na padieira)
        ea, eb = f.p(lb + ot + 0.01, lado * (wb + ov + 0.01), z_b - 0.01), f.p(-lb - ot - 0.01, lado * (wb + ov + 0.01), z_b - 0.01)
        ia, ib = f.p(lb - 0.05, lado * (wb - 0.03), z_b + 0.01), f.p(-lb + 0.05, lado * (wb - 0.03), z_b + 0.01)
        q = [eb, ea, ia, ib] if lado > 0 else [ea, eb, ib, ia]
        m.face(q, LJ)  # virada para baixo
    m.caixa_face(f, -lb - ot - 0.02, lb + ot + 0.02, -0.08, 0.08, cume + esp - 0.02, cume + esp + 0.08, G)  # cumeeira
    # cruz num topo e pináculo no outro
    zc_ = cume + esp + 0.08
    sc_ = -porta * (lb + ot - 0.08)
    m.caixa_face(f, sc_ - 0.05, sc_ + 0.05, -0.05, 0.05, zc_, zc_ + 0.55, G)
    m.caixa_face(f, sc_ - 0.05, sc_ + 0.05, -0.17, 0.17, zc_ + 0.30, zc_ + 0.40, G)
    sp_ = porta * (lb + ot - 0.1)
    m.caixa_face(f, sp_ - 0.09, sp_ + 0.09, -0.09, 0.09, zc_, zc_ + 0.2, G)
    m.piramide([f.xy(sp_ - 0.09, -0.09), f.xy(sp_ + 0.09, -0.09), f.xy(sp_ + 0.09, 0.09), f.xy(sp_ - 0.09, 0.09)],
               zc_ + 0.2, zc_ + 0.48, G)
    return {"c": [round(float(c[0]), 2), round(float(c[1]), 2)], "L": round(L, 2), "W": round(Wt, 2),
            "az": round(float(e["az"]), 1), "cume": round(cume, 2), "fonte": e["fonte"]}


def espigueiros():
    lst = lista_espigueiros()
    m = Malha(["granito_esp", "grade_esp", "lajes_esp", "madeira", "sombra"])
    out = [espigueiro(m, e, i) for i, e in enumerate(lst)]
    m.objeto("espigueiros", "espigueiros", GRUPOS["Espigueiros"], uv=1.5, vcor=patine_esp)
    print("espigueiros", len(out), "(OSM", sum(1 for e in out if e["fonte"] == "OSM"), ")")
    MEDIDAS["espigueiros"] = {"total": len(out), "osm": sum(1 for e in out if e["fonte"] == "OSM"), "lista": out}
    return lst


CRUZEIRO = (12.5, -117.6)  # centro dos degraus na ortofoto 2025 (plataforma quadrada com a sombra longa para nascente)


def cruzeiro():
    """Cruzeiro do largo a sul da eira (fotos 039 e 225; G24, volta 1, 16 dez. 2026): quatro degraus quadrados de
    granito (o de baixo com c. 3,2 m de lado, espelhos de 0,25 m), o plinto, a coluna e a cruz, c. 5,6 m ao todo."""
    c = np.array(CRUZEIRO)
    a = math.radians(30.0)  # alinhado com a rua (ortofoto)
    t = np.array([math.sin(a), math.cos(a)]); n = np.array([-t[1], t[0]])
    def quadrado(h):
        return [c + t * sx * h + n * sy * h for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    m = Malha(["granito_esp"])
    z = float(np.min(cota(*np.array(quadrado(1.6)).T))) - 0.1
    for k in range(4):
        m.prisma(orientar_ccw(quadrado(1.6 - 0.3 * k)), z + 0.25 * k - (0.3 if k == 0 else 0.0), z + 0.25 * (k + 1), 0)
    z += 1.0
    m.prisma(orientar_ccw(quadrado(0.38)), z, z + 1.15, 0)            # plinto
    z += 1.15
    m.prisma(orientar_ccw(quadrado(0.16)), z, z + 3.0, 0)             # coluna
    z += 3.0
    m.prisma(orientar_ccw(quadrado(0.09)), z, z + 0.75, 0)            # haste da cruz
    m.prisma(orientar_ccw([c + t * sx * 0.34 + n * sy * 0.09 for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]),
             z + 0.38, z + 0.56, 0)                                      # braços
    m.objeto("cruzeiro", "espigueiros", GRUPOS["Espigueiros"], uv=1.5, vcor=patine_esp)
    MEDIDAS["cruzeiro"] = {"centro": list(CRUZEIRO), "topo": round(z + 0.75, 2)}


# ---------------------------------------------------------------- terreno e envolvente

def caminhos():
    out_a, out_t = [], []
    for f in F["caminhos"]:
        if f["geometria"]["type"] != "LineString":
            continue
        cl = f["classe"]
        larg = {"residential": 5.0, "tertiary": 6.0, "secondary": 6.5, "unclassified": 5.0, "service": 3.5,
                "living_street": 4.0, "pedestrian": 3.0, "unknown": 3.0, "track": 2.5}.get(cl, 1.8)
        g = shapely.LineString(f["geometria"]["coordinates"]).buffer(larg / 2, cap_style="flat")
        (out_a if cl in ("residential", "tertiary", "secondary", "unclassified", "living_street", "service") else out_t).append(g)
    return (shapely.union_all(out_a) if out_a else shapely.Polygon()), (shapely.union_all(out_t) if out_t else shapely.Polygon())


def monumento_pl():
    """Planta de tudo o que é monumento (para tirar casas e árvores de cima dele)."""
    torre_pl = shapely.Polygon([W(-A - 1, -A - 1), W(A + 1, -A - 1), W(A + 1, A + 1), W(-A - 1, A + 1)])
    return shapely.union_all([POL_MUROS.buffer(0.6), torre_pl, shapely.Polygon(ZONA_CASTELO).buffer(0.0),
                              shapely.Polygon(TORRE_DA_PORTA).buffer(0.5)])


# ---------------------------------------------------------------- chão (volta 1 do sistema, 17 dez. 2026)
# Base redonda (G20; regra do Tiago): disco de raio BASE_R à volta de BASE_C, do castelo aos espigueiros e ao largo
# do cruzeiro (o mesmo de chao.py). Chão por classes (dados/chao.json, chao.py): o solo natural (erva e mato) é a
# ortofoto DGT 2025 limpa à maneira do castillos.site (aprovado pelo Tiago a 14 dez. 2026), tingida para junho
# (G21); por cima, nítidos, o asfalto, o caminho cinzento ("betao"), a calçada do largo, a laje e o saibro da eira,
# a rocha à vista e, dentro do castelo, a relva rala, a terra e a rocha do pátio (G12; nunca a ortofoto).
BASE_C = (-42.0, -58.0)
BASE_R = 112.0
DISCO = shapely.Point(BASE_C).buffer(BASE_R, quad_segs=90)
# cores sRGB das classes nítidas: medidas nas fotografias de junho (M06 saibro #cfb897 na V11, M07 relva rala do
# pátio #8c8960 na V04; calçada e laje do granito claro do largo, fotos 018 e 039) e afinadas na vitrina
PALETA_CHAO = {
    "relva": {"cor": (0.47, 0.47, 0.27)},
    "terra": {"cor": (0.70, 0.64, 0.52)},
    "saibro": {"cor": (0.92, 0.79, 0.63)},
    "rocha": {"cor": (0.64, 0.62, 0.58)},
    "calcada": {"cor": (0.62, 0.60, 0.56), "metros": 4.8},
    "lajeado": {"cor": (0.58, 0.57, 0.54), "textura": "lajes_retas", "metros": 3.6},
    "asfalto": {"cor": (0.50, 0.50, 0.50)},  # gasto e claro (foto 018)
    "betao": {"cor": (0.64, 0.63, 0.60), "textura": "asfalto"},
    "erva": {"cor": (0.50, 0.51, 0.31)},
    "mato": {"cor": (0.30, 0.36, 0.21)},
}
# junho (G21): verde-oliva das fotografias de drone de junho de 2023 (018, 024: mediana da erva #7c804c) com manchas
# douradas (#b4a07a, as zonas mais claras e secas da ortofoto de verão); nunca o bege-palha nem o verde-vivo liso
JUNHO_VERDE = np.array([0.39, 0.46, 0.19])   # volta 2 (lista 7, G21): c. 12 % mais verde, menos dourado
JUNHO_DOURADO = np.array([0.62, 0.55, 0.33])


def textura_junho(t):
    """A ortofoto limpa (sRGB, 0–1) de verão passa a junho: cada píxel toma a cor entre o verde-oliva e o dourado
    conforme é escuro/verde ou claro/seco na ortofoto, com manchas largas (fbm de 12 m) e o desenho fino do píxel
    (a sua luminância contra a média local de 1,5 m). As copas (escuras) ficam como estão."""
    n = t.shape[0]
    k = n / (2 * BASE_R)                     # píxeis por metro
    lum = t.mean(2)
    loc = ndi.gaussian_filter(lum, 1.5 * k)
    detalhe = np.clip(lum / np.maximum(loc, 1e-3), 0.75, 1.25)
    larga = ndi.gaussian_filter(lum, 6.0 * k)
    yy, xx = np.mgrid[0:n, 0:n] / k
    manchas = fbm(xx + 300.0, yy + 300.0, 12.0, 77)
    s = 0.85 * np.clip(0.80 * (larga - 0.62) / 0.30 + 0.40 * (manchas - 0.5), 0.0, 0.72)
    cor = JUNHO_VERDE[None, None] * (1 - s[..., None]) + JUNHO_DOURADO[None, None] * s[..., None]
    novo = np.clip(cor * detalhe[..., None], 0, 1)
    w = np.clip((lum - 0.22) / 0.15, 0, 1)[..., None]     # copas e sombras de árvore ficam
    return t * (1 - w) + novo * w


def solo_junho(obs, nomes=("erva", "mato")):
    """kit.solo.solo_orto com a textura passada a junho e, nas encostas a mais de 40°, sem a ortofoto esticada:
    a UV de cima estica 1/cos do declive (1,3× a 40°, 2× a 60°). Essas faces (c. 3 % do solo natural: taludes
    das estradas a E e a NO, a encosta a SE do castelo) levam a erva fina do kit com UV ao longo da encosta e a cor
    média da ortofoto de junho à volta. Devolve medidas."""
    from kit import solo
    t, x0, y0, L = solo.textura_solo_orto(AQUI, BASE_R, px=2048, centro=BASE_C, copas_ficam=True)
    t = textura_junho(t)
    material("chao_solo", (1, 1, 1), 0.95, imagem("chao_solo", t), vcor=True)
    tl = t ** 2.2
    n = tl.shape[0]
    med = {}
    # encosta: erva fina do kit (média 1) com a cor média do solo de junho
    media = tl.reshape(-1, 3)[tl.reshape(-1, 3).mean(1) > 0.05].mean(0)
    cor_enc = tuple(float(c) for c in media ** (1 / 2.2))
    solo.materiais({"encosta": {"cor": cor_enc, "textura": "erva"}}, classes={"encosta"})
    m_enc = MATS["chao_encosta"]
    for nome in nomes:
        ob = obs.get(nome)
        if ob is None:
            continue
        me = ob.data
        me.materials.clear()
        me.materials.append(MATS["chao_solo"])
        me.materials.append(m_enc)
        V = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        lv = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", lv)
        uv = np.stack([(V[lv, 0] - x0) / L, (V[lv, 1] - y0) / L], 1)
        nf = len(me.polygons)
        nr = np.empty(nf * 3, np.float32)
        me.polygons.foreach_get("normal", nr)
        nr = nr.reshape(-1, 3)
        lt = np.empty(nf, np.int32)
        me.polygons.foreach_get("loop_total", lt)
        pol = np.repeat(np.arange(nf), lt)
        ingreme = nr[:, 2] < math.cos(math.radians(40))
        mi = ingreme.astype(np.int32)
        me.polygons.foreach_set("material_index", mi)
        # UV ao longo da encosta: u na horizontal da face, v a subir por ela (metros / tamanho da textura)
        mt = float(MATS["chao_encosta"].get("metros", 8.0))
        sel = ingreme[pol]
        if sel.any():
            nn = nr[pol[sel]]
            hz = np.stack([-nn[:, 1], nn[:, 0]], 1)
            hz /= np.maximum(np.linalg.norm(hz, axis=1), 1e-6)[:, None]
            P = V[lv[sel]]
            u = (P[:, 0] * hz[:, 0] + P[:, 1] * hz[:, 1]) / mt
            cosd = np.clip(nn[:, 2], 0.05, 1)
            sind = np.sqrt(1 - cosd ** 2)
            v = P[:, 2] / np.maximum(sind, 0.3) / mt
            uv[sel] = np.stack([u, v], 1)
        me.uv_layers[0].data.foreach_set("uv", uv.astype(np.float32).ravel())
        med[nome] = {"faces": int(nf), "encosta_40": int(ingreme.sum()),
                     "area_encosta_m2": round(float(sum(me.polygons[i].area for i in np.where(ingreme)[0])), 1)}
    med["cor_encosta"] = [round(c, 3) for c in cor_enc]
    med["textura"] = "ortofoto DGT 2025 limpa (kit.solo.textura_solo_orto) passada a junho (textura_junho)"
    return med


def marcas_estrada(Zi):
    """Linha central branca descontínua na estrada a NO (a única que a ortofoto mostra pintada; G20): traços de 3 m
    com 6 m de intervalo, 12 cm de largura, 2 cm acima do asfalto. Passadeiras não há a 100 m do castelo."""
    m = Malha(["tinta_estrada"])
    n = 0
    dentro = DISCO.buffer(-1.0)
    for f in F["caminhos"]:
        if f["classe"] != "primary" or f["geometria"]["type"] != "LineString":
            continue
        L = shapely.LineString(f["geometria"]["coordinates"]).intersection(dentro)
        for p in shapely.get_parts(L):
            if p.geom_type != "LineString" or p.length < 4:
                continue
            s = 1.0
            while s + 3.0 < p.length:
                a = np.array(p.interpolate(s).coords[0])
                b = np.array(p.interpolate(s + 3.0).coords[0])
                t = unit(b - a)
                nn = np.array([-t[1], t[0]]) * 0.06
                q = [a - nn, b - nn, b + nn, a + nn]
                m.face([(x, y, float(Zi(x, y)) + 0.02) for x, y in q], 0)
                n += 1
                s += 9.0
    if n:
        m.objeto("Chao_marcas", "caminhos", GRUPOS["Terreno"], uv=None, recalc=False)
    return n


def construir_terreno(esp):
    from kit import chao, solo
    from scipy.interpolate import RegularGridInterpolator
    passo = LP
    xs = LX0 + passo * np.arange(MDT.shape[1])
    ys = LY0 + passo * np.arange(MDT.shape[0])
    X, Y = np.meshgrid(xs, ys)
    Z = cota(X, Y)
    pts_all = shapely.points(X.ravel(), Y.ravel())
    zona = shapely.contains(shapely.Polygon(ZONA_CASTELO), pts_all).reshape(X.shape)
    mur = shapely.contains(POL_MUROS, pts_all).reshape(X.shape)
    bloco_pn = _bloco(PORTA_NORTE["c"], PORTA_NORTE["az"], PORTA_NORTE["s0"], PORTA_NORTE["s1"], PORTA_NORTE["meia"], 0.6)
    excl = shapely.union_all([shapely.Polygon(p) for p in (ALA_OESTE, ALA_SUL, CORREDOR, TORRE_DA_PORTA, PASSAGEM_SUL, bloco_pn)] +
                             [shapely.Polygon([W(-A - 0.5, -A - 0.5), W(A + 0.5, -A - 0.5), W(A + 0.5, A + 0.5), W(-A - 0.5, A + 0.5)])])
    exc = shapely.contains(excl.buffer(0.5), pts_all).reshape(X.shape)
    # plataformas dos baluartes (terraplenos que o MDT não tem como chão): o LiDAR das classes solo e muros
    zs = ndi.median_filter(superficie(X, Y), 3)
    # junto aos muros, o LiDAR apanha o topo do muro: aí fica o mais baixo à volta (faz dentes de erva pelas faces acima)
    perto = ndi.binary_dilation(mur, iterations=3)
    zs = np.where(perto, ndi.minimum_filter(np.where(mur, 1e4, zs), size=5), zs)
    plat = zona & ~mur & ~exc & (zs - Z > 0.6)
    plat = ndi.binary_opening(plat, iterations=1)
    Z = np.where(plat, zs, Z)
    # junto às faces dos muros, o MDT sobe para o topo (interpolação por baixo do muro): baixa-se o chão até
    # 1,25 m dos muros para o mínimo das células à volta que não são muro
    banda = ndi.binary_dilation(mur, iterations=3) & ~mur & ~plat
    zl = np.where(mur, 1e4, Z)
    zmin = ndi.minimum_filter(zl, size=5)
    Z = np.where(banda, np.minimum(Z, np.maximum(zmin, Z - 1.2)), Z)
    # debaixo dos muros finos o MDT também sobe: as quadrículas que os atravessam espetavam erva pelas faces
    Z = np.where(mur, np.minimum(Z, ndi.minimum_filter(zl, size=9)), Z)
    # fosso da ponte levadiça, à frente da Porta Norte (o tabuleiro está por cima)
    fosso = shapely.Polygon([F_PN.xy(-1.0, 0.0), F_PN.xy(1.0, 0.0), F_PN.xy(1.0, 2.6), F_PN.xy(-1.0, 2.6)]).buffer(0.2)
    Z = np.where(shapely.contains(fosso, pts_all).reshape(X.shape), np.minimum(Z, MEDIDAS["porta_norte"]["levadica"]["fosso_fundo"]), Z)
    # largo empedrado à frente do tabuleiro, ao nível dele (foto 184; volta 1: na posição nova o MDT subia por cima da ponta)
    largo = shapely.Polygon([F_PN.xy(-2.2, 2.6), F_PN.xy(2.2, 2.6), F_PN.xy(3.0, 7.0), F_PN.xy(-3.0, 7.0)])
    Z = np.where(shapely.contains(largo, pts_all).reshape(X.shape), np.minimum(Z, MEDIDAS["porta_norte"]["chao_fora"]), Z)

    classes = chao.ler(AQUI / "dados" / "chao.json")
    # o fundo do fosso da Porta Norte é terra (volta 1, 16 dez. 2026)
    for k_ in list(classes):
        classes[k_] = classes[k_].difference(fosso)
    classes["terra"] = classes.get("terra", shapely.Polygon()).union(fosso)
    ordem = list(chao.PRIORIDADE)
    ordem.insert(ordem.index("asfalto") + 1, "betao")
    classes = solo.alisar(classes, DISCO, ordem=ordem)
    Z, extra = solo.relevo_rocha(xs, ys, Z, classes.get("rocha"), exagero=1.2, rugosidade=0.06)
    Z = chao.aplanar(xs, Z, [classes.get(n) for n in ("asfalto", "betao", "calcada", "lajeado")], sigma=1.2, ys=ys)
    pecas = chao.malhas_adaptativas(classes, xs, ys, Z, DISCO, pontos_extra=extra)
    obs = solo.objetos(pecas, pai=GRUPOS["Terreno"], paleta=PALETA_CHAO)
    MEDIDAS["solo_orto"] = solo_junho(obs)
    for n in ("asfalto", "betao", "calcada", "lajeado"):
        if n in obs:
            obs[n]["elemento"] = "caminhos"
    zi = RegularGridInterpolator((ys, xs), Z, bounds_error=False, fill_value=None)
    Zi = lambda x, y: zi([[y, x]])[0]  # noqa: E731
    # lancis de granito entre a estrada e o largo do cruzeiro (foto 039: o largo tem bordo de pedra)
    lin = solo.linhas_lancil(classes, [("asfalto", "calcada")], dentro=DISCO.buffer(-0.5), minimo=2.0)
    _, MEDIDAS["lancis_m"] = solo.lancis(lin, xs, ys, Z, pai=GRUPOS["Terreno"], cor=(0.66, 0.64, 0.60))
    MEDIDAS["marcas_eixo"] = marcas_estrada(Zi)
    MEDIDAS["passadeiras"] = 0
    MEDIDAS["chao"] = {k: {"area_m2": round(float(g.area), 1), "triangulos": int(len(pecas[k][1])) if k in pecas else 0}
                       for k, g in classes.items()}
    MEDIDAS["terreno"] = {"plataformas_m2": round(float(plat.sum()) * passo * passo), "base": {"centro": list(BASE_C), "raio": BASE_R},
                          "triangulos": int(sum(len(f) for _, f in pecas.values()))}
    print("  chão por classes:", MEDIDAS["terreno"]["triangulos"], "triângulos")
    # base redonda: lado e fundo, com a cota da grelha Z no contorno do disco
    m = Malha(["base"])
    zb = float(Z.min()) - 1.5
    anel = np.array(shapely.segmentize(DISCO.exterior, 1.0).coords)[:-1]
    za = zi(np.stack([anel[:, 1], anel[:, 0]], 1))
    borda = [(float(a[0]), float(a[1]), float(z)) for a, z in zip(anel, za)]
    if not DISCO.exterior.is_ccw:
        borda = borda[::-1]
    for a, b in zip(borda, borda[1:] + borda[:1]):
        m.face([(a[0], a[1], zb), (b[0], b[1], zb), b, a], 0)
    m.face([(a[0], a[1], zb) for a in borda[::-1]], 0)
    m.objeto("Base", None, GRUPOS["Terreno"], uv=None, recalc=False)
    return Zi


# o pátio, por dentro da cerca medieval (relvado)
PATIO = [(-12.8, 2.0), (-2.5, 9.0), (13.5, 7.5), (17.5, -6.0), (14.0, -19.5), (8.0, -25.5), (-6.5, -28.0), (-12.5, -10.0)]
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
    excl = shapely.union_all([mon.buffer(0.8), osm.buffer(0.6)])
    caixa = DISCO.buffer(-0.3)  # base redonda: nenhuma casa fora da peana
    for geo, val in features.shapes(lab.astype(np.int32), mask=lab > 0, transform=tr):
        p = shapely.geometry.shape(geo).buffer(0)
        p = p.intersection(caixa).difference(excl)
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
    # onde há uma árvore por cima o MDS dá a copa: os arrumos pequenos ficam com 4 m e nenhum telhado passa de 4 m
    if p.area < 20:
        cume, cornija = min(cume, chao + 4.0), min(cornija, chao + 2.8)
    cume = min(cume, cornija + 4.0)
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


def construir_envolvente(mon, esp_pl):
    """Casas à volta em volumes simples: plantas do OSM e, onde o OSM não as tem, do LiDAR; recortadas pela maqueta
    e pelo monumento; cornija e cume medidos no MDS, telhado de águas por recuo da planta. Um só cinzento."""
    caixa = DISCO.buffer(-0.3)  # base redonda: nenhuma casa fora da peana
    m = Malha(["cinza_viz"])
    plantas = []
    tirar = shapely.union_all([mon, esp_pl])
    for f in F["edificios"]:
        g = shapely.geometry.shape(f["geometria"])
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda x: x.area)
        if g.geom_type != "Polygon" or g.area < 6:
            continue
        g = g.buffer(0)
        if g.intersection(tirar).area > 0.4 * g.area:
            continue  # a torre, os muros e os espigueiros também estão no OSM como edifícios
        g = g.intersection(caixa).difference(tirar)
        for p in (g.geoms if g.geom_type in ("MultiPolygon", "GeometryCollection") else [g]):
            if p.geom_type == "Polygon" and p.area >= 6:
                plantas.append(p.simplify(0.3))
    osm = shapely.union_all(plantas) if plantas else shapely.Polygon()
    n_osm = len(plantas)
    plantas += casas_lidar(tirar, osm)
    n = sum(_casa(m, p) for p in plantas)
    print("casas", n, "(OSM", n_osm, ")")
    MEDIDAS["casas"] = {"total": n, "osm": n_osm}
    m.objeto("envolvente", "envolvente", GRUPOS["Envolvente"], uv=2.0, recalc=False)


def construir_arvores(mon):
    """Árvores do LiDAR (máximos locais da vegetação, classes 3 a 5), dentro da base redonda e fora do monumento, com
    tronco, ramos e copa de folhagem recortada (kit.arvores, volta 1 do sistema: antes eram bolas lisas). Com a
    Obra, cada copa encolhe até ficar a ≥ 0,3 m das muralhas, da torre, do museu e dos espigueiros, ou não se
    planta (G19)."""
    from kit import arvores
    h = MDS - MDT
    veg = (CLS >= 3) & (CLS <= 5) & (h > 2.0)
    veg = ndi.binary_opening(veg, iterations=1)
    hs = ndi.gaussian_filter(np.where(veg, h, 0.0), 1.2)
    topo = (hs == ndi.maximum_filter(hs, size=13)) & veg & (hs > 3.0)
    lab, k = ndi.label(topo)
    mon_l = mon.buffer(1.0)
    dentro = DISCO.buffer(-1.5)
    lista = []
    for (r, c) in ndi.center_of_mass(topo, lab, range(1, k + 1)):
        r, c = int(round(r)), int(round(c))
        x, y = LX0 + c * LP, LY0 + r * LP
        if not dentro.contains(shapely.Point(x, y)) or mon_l.contains(shapely.Point(x, y)):
            continue  # fora da peana, ou vegetação sobre o monumento (muros com ervas, a torre): não são árvores
        zt, zc = float(MDT[r, c]), float(MDS[r, c])
        rad = float(np.clip(np.sqrt(veg[max(r - 10, 0):r + 11, max(c - 10, 0):c + 11].sum() * 0.25 / math.pi), 1.3, 5.5))
        rad = min(rad, dentro.exterior.distance(shapely.Point(x, y)) + 1.2)
        lista.append({"x": x, "y": y, "z": zt, "h": zc - zt, "raio": rad})
    obra = Obra(excluir=("Terreno", "Base", "Vegetacao", "Chao_", "Lancis", "arvores"))
    res = arvores.plantar(lista, obra=obra, pai=GRUPOS["Vegetacao"], nome="arvores", semente=12)
    print("árvores", res["plantadas"], "retiradas", res["retiradas"], "encolhidas", res["encolhidas"])
    MEDIDAS["arvores"] = {"plantadas": res["plantadas"], "retiradas": res["retiradas"], "encolhidas": res["encolhidas"],
                          "triangulos": res["triangulos"]}


def pedras_patio():
    """Pátio (G12, foto 091 e V04; volta 2, lista 6 e L12): em vez de manchas redondas de rocha no chão, 3
    afloramentos de granito de contorno irregular nos sítios onde o MDT tem relevo local e a ortofoto 2025 pedra
    (os mesmos da classe rocha da volta 1, que o chao.py deixou de pôr no pátio), em domo baixo de 0,3–0,6 m, e 10
    lajes soltas de 0,6–1,5 m, achatadas e um pouco inclinadas com o chão, longe da torre, do museu e dos muros."""
    rr = np.random.default_rng(2112)
    mt = Malha(["rocha", "muro_topo"])
    patio = shapely.Polygon(PATIO)
    livre = patio.difference(shapely.union_all([
        shapely.Polygon([W(-A - 1.4, -A - 1.4), W(A + 1.4, -A - 1.4), W(A + 1.4, A + 1.4), W(-A - 1.4, A + 1.4)]),
        shapely.union_all([shapely.Polygon(p) for p in (ALA_OESTE, ALA_SUL, CORREDOR)]).buffer(1.2),
        POL_MUROS.buffer(1.3), shapely.box(9.0, -30.0, 20.0, -17.0)]))   # escada de pedra junto ao arco da porta sul

    def contorno(c, r, k, irr):
        ang = np.sort(rr.uniform(0, 2 * math.pi, k))
        rad = r * (1 - irr + 2 * irr * rr.random(k))
        return [np.array(c) + rad[i] * np.array([math.cos(ang[i]), math.sin(ang[i])]) for i in range(k)]

    afl = [((9.6, -9.6), 1.6, 0.55), ((-2.3, -7.0), 1.0, 0.35), ((5.5, -13.8), 1.2, 0.4)]
    n_afl = 0
    for c, r, h in afl:
        if not livre.buffer(0.3).contains(shapely.Point(c).buffer(r * 0.8)):
            continue
        ext = contorno(c, r, 11, 0.32)
        if not shapely.Polygon(ext).is_valid:
            continue
        mid = [np.array(c) + (q - np.array(c)) * 0.62 for q in ext]
        zb = [float(cota(*q)) - 0.25 for q in ext]
        ze = [float(cota(*q)) + 0.06 for q in ext]
        zm = [float(cota(*q)) + h * (0.65 + 0.3 * rr.random()) for q in mid]
        zt = float(cota(*c)) + h
        k = len(ext)
        for i in range(k):
            j = (i + 1) % k
            mt.face([(*ext[i], zb[i]), (*ext[j], zb[j]), (*ext[j], ze[j]), (*ext[i], ze[i])], 0)
            mt.face([(*ext[i], ze[i]), (*ext[j], ze[j]), (*mid[j], zm[j]), (*mid[i], zm[i])], 0)
            mt.face([(*mid[i], zm[i]), (*mid[j], zm[j]), (c[0], c[1], zt)], 0)
        n_afl += 1
    lajes = []
    tent = 0
    while len(lajes) < 10 and tent < 4000:
        tent += 1
        b = livre.bounds
        c = (rr.uniform(b[0], b[2]), rr.uniform(b[1], b[3]))
        r = rr.uniform(0.35, 0.75)
        ext = contorno(c, r, 7, 0.25)
        pg = shapely.Polygon(ext)
        if not pg.is_valid or not livre.contains(pg) or any(pg.distance(o) < 1.2 for o in lajes):
            continue
        if any(shapely.Point(a[0]).distance(pg) < a[1] + 0.6 for a in afl):
            continue
        lajes.append(pg)
        if not pg.exterior.is_ccw:
            ext = ext[::-1]
        h = rr.uniform(0.05, 0.10)
        mt.prisma([tuple(q) for q in ext], [float(cota(*q)) - 0.10 for q in ext], [float(cota(*q)) + h for q in ext], 1)
    mt.objeto("pedras_patio", "patio", GRUPOS["Muralhas"], uv=3.0, vcor=patine_muro)
    MEDIDAS["pedras_patio"] = {"afloramentos": n_afl, "lajes": len(lajes)}


# ---------------------------------------------------------------- construção

print("muros…")
muros()
print("torre…")
torre()
bandeira()
F_PORTA, Z_PORTA = torre_porta()
F_PN = porta_norte()
hera()
pedras_patio()
PG_O, PG_Z = postigo()
porta_cerca_sul()
guaritas()
print("museu…")
museu()
print("espigueiros…")
ESP = espigueiros()
cruzeiro()
ESP_PL = shapely.union_all([shapely.Point(e["c"]).buffer(max(e["L"], 3.0) / 2 + 1.0) for e in ESP]
                           + [shapely.Point(CRUZEIRO).buffer(2.5)]) if ESP else shapely.Polygon()
print("terreno…")
construir_terreno(ESP)
canhoes()   # depois do terreno: a cota dos terraplenos sai do chão já feito (volta 2)
print("envolvente…")
MON = monumento_pl()
construir_envolvente(MON, ESP_PL)
construir_arvores(shapely.union_all([MON, ESP_PL]))


def _olhar(x, y, up=0.35):
    d = unit((x, y))
    return [round(float(d[0]), 2), up, round(float(-d[1]), 2)]


_le = MEDIDAS["espigueiros"]["lista"]
_ce = np.mean([e["c"] for e in _le], 0) if _le else np.array([-50.0, -110.0])
_esp1 = min(_le, key=lambda e: np.hypot(e["c"][0] - _ce[0], e["c"][1] - _ce[1])) if _le else {"c": list(_ce), "cume": 450.0}
MEDIDAS["ancoras"] = {
    "torre": _anc(0, 0, Z_PONTA + 1.2),
    "coroamento": _anc(*W(A + 0.6, -A - 0.6), Z_PONTA - 0.3),
    "cerca": _anc(-13.5, -14.0, 469.0),
    "porta_sul": _anc(*F_PORTA.xy(0, 1.0), Z_PORTA + 1.0),
    "porta_norte": _anc(*F_PN.xy(0, 0.8), MEDIDAS["porta_norte"]["topo"] + 1.0),
    "postigo": _anc(*PG_O, PG_Z + 2.6),
    "guaritas": _anc(*MEDIDAS["guaritas"][0][:2], MEDIDAS["guaritas"][0][2] + 3.4),
    "baluartes": _anc(32.0, 0.0, 466.0),
    "museu": _anc(-4.0, -24.0, MEDIDAS["museu"]["ala_sul"]["cume"] + 1.0),
    "espigueiros": _anc(_esp1["c"][0], _esp1["c"][1], _esp1["cume"] + 1.2),
}
MEDIDAS["olhar"] = {
    "coroamento": _olhar(*W(1, -1), 0.25),
    "cerca": _olhar(-1, 0.1, 0.35),
    "porta_sul": _olhar(*F_PORTA.n, 0.25),
    "porta_norte": _olhar(*F_PN.n, 0.2),
    "postigo": _olhar(-0.57, 0.82, 0.2),
    "guaritas": _olhar(0.7, -0.7, 0.3),
    "baluartes": _olhar(1, 0.2, 0.5),
    "museu": _olhar(0.3, 1, 0.6),
    "espigueiros": _olhar(0.2, -1, 0.45),
}
from kit import polyhaven  # noqa: E402
MEDIDAS["texturas_polyhaven"] = polyhaven.aplicar()  # madeira, ferro, telha, reboco e chão com fotos (21 dez. 2026)
MEDIDAS["texturas_foto"] = fontes_fotos()  # créditos das fotos de pedra
(AQUI / "dados" / "medidas.json").write_text(json.dumps(MEDIDAS, ensure_ascii=False, indent=1))
print(json.dumps({k: v for k, v in MEDIDAS.items() if k not in ("ancoras", "olhar", "espigueiros")}, ensure_ascii=False))

# ---------------------------------------------------------------- exportação

SAIDA.mkdir(parents=True, exist_ok=True)
(AQUI / "saida").mkdir(exist_ok=True)
glb = AQUI / "saida" / "lindoso-bruto.glb"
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
    final = SAIDA / "lindoso.glb"
    subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "draco", str(glb), str(final)], check=True)
    # texturas JPEG -> WebP (pipeline/kit/webp.py), sem tocar na geometria Draco
    subprocess.run([sys.executable, str(Path(__file__).resolve().parents[2] / "kit" / "webp.py"), str(final)], check=True)
    print("GLB Draco:", final, round(final.stat().st_size / 1e3), "kB")
if "--blend" in sys.argv:
    bpy.ops.wm.save_as_mainfile(filepath=str(AQUI / "saida" / "lindoso.blend"))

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
    AZ_SOL = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--sol=")), 200))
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

    def vista(nome, cam_xy, cam_z, alvo_xy, alvo_z, lente=35, res=(1000, 1000), destino=None, perto=0.1):
        if SO and nome not in SO:
            return
        co.location = Vector((cam_xy[0], cam_xy[1], cam_z))
        alvo = Vector((alvo_xy[0], alvo_xy[1], alvo_z))
        co.rotation_euler = (alvo - co.location).to_track_quat("-Z", "Y").to_euler()
        cam.type = "PERSP"
        cam.lens = lente
        cam.clip_start = perto
        cam.clip_end = 3000
        sc.render.resolution_x, sc.render.resolution_y = res
        sc.render.filepath = str(destino or (pasta / f"{nome}.jpg"))
        bpy.ops.render.render(write_still=True)
        print("vista", nome)

    # capa: de sudoeste, do alto, com o castelo atrás e os espigueiros à frente
    vista("capa", (-95, -150), 512, (-12, -40), 458, lente=34, res=(1280, 800), destino=SAIDA / "capa.jpg")
    if "--capa" not in sys.argv:
        # f296: drone a sul, a olhar para norte
        vista("f296_sul", (2, -72), 496, (2, -8), 462, lente=30, res=(1030, 776))
        # 73c31f43: drone de norte-nordeste, a olhar para sul (espigueiros ao fundo)
        vista("73c3_norte", (22, 58), 505, (-8, -22), 458, lente=30, res=(1356, 904))
        # 5a85: do alto, de sudoeste
        vista("5a85_sudoeste", (-60, -60), 495, (0, -8), 463, lente=34, res=(1200, 800))
        # 26f57b11: a torre do pátio (face SSE com a janela)
        vista("26f5_torre", tuple(W(1.0, -16.0)), 463.4, tuple(W(0.0, 0.0)), 469.0, lente=22, res=(800, 1100), perto=0.3)
        # d0492f83: Porta Norte de frente, com a torre por trás
        _pn = F_PN.xy(0.0, 0.0)
        _ln = unit(_pn)
        vista("d049_porta_norte", tuple(_pn + _ln * 6.5), 462.8, tuple(_pn - _ln * 2.0), 467.2, lente=24, res=(780, 1040), perto=0.3)
        # Street View do Tiago: a Porta Norte de dentro do revelim, a rampa da porta da traição e a cerca sul
        vista("sv_porta_norte", tuple(F_PN.xy(0.0, 7.0)), 463.4, tuple(F_PN.xy(0.0, -8.0)), 466.0, lente=16, res=(1400, 660), perto=0.3)
        vista("sv_postigo", (-22.0, 13.0), 472.0, (-9.0, 0.5), 464.0, lente=22, res=(1400, 620), perto=0.3)
        vista("sv_cerca_sul", (-12.0, -50.0), 471.0, (-3.0, -31.5), 464.0, lente=22, res=(1400, 630), perto=0.3)
        vista("perto_postigo", (-12.4, 3.4), 464.6, (-7.6, 1.6), 463.6, lente=18, res=(1000, 700), perto=0.2)
        vista("perto_porta_sul", (-5.2, -34.6), 464.6, (-7.0, -31.8), 463.4, lente=18, res=(1000, 700), perto=0.2)
        vista("ar_oeste", (-48.0, -2.0), 485.0, (-4.0, -6.0), 463.0, lente=30, res=(1300, 800))
        # image 8: cunhal SE com a guarita, de baixo
        g0 = MEDIDAS["guaritas"][0]
        vista("guarita_se", (g0[0] - 3.0, g0[1] - 12.0), 462.5, (g0[0] - 2.0, g0[1]), 468.0, lente=24, res=(1000, 700), perto=0.3)
        # torre da porta, de sul
        vista("porta_sul", tuple(F_PORTA.xy(0.0, 16.0)), 468.5, tuple(F_PORTA.xy(0.0, 0.0)), 464.5, lente=26, res=(1000, 750), perto=0.3)
        # espigueiros (33d8 e d8462)
        e0 = _esp1
        vista("33d8_espigueiro", (e0["c"][0] - 6.0, e0["c"][1] + 5.0), e0["cume"] - 2.2, tuple(e0["c"]), e0["cume"] - 1.4, lente=24, res=(900, 500), perto=0.3)
        vista("d846_espigueiros", (_ce[0] + 4, _ce[1] + 38), _esp1["cume"] + 14, (_ce[0], _ce[1] - 5), _esp1["cume"] - 3, lente=30, res=(1280, 960))
        # planta (ortográfica, norte para cima), para comparar com o ortofotomapa
        co.location = Vector(((X0 + X1) / 2, (Y0 + Y1) / 2, 900))
        co.rotation_euler = (0, 0, 0)
        cam.type = "ORTHO"
        cam.ortho_scale = Y1 - Y0
        sc.render.resolution_x, sc.render.resolution_y = int(1100 * (X1 - X0) / (Y1 - Y0)), 1100
        sc.render.filepath = str(pasta / "topo.jpg")
        if not SO or "topo" in SO:
            bpy.ops.render.render(write_still=True)
