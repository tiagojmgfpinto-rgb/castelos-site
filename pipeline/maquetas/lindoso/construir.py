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
import collections
import json
import math
import sys
from pathlib import Path

import bpy  # noqa: I001 (o bpy tem de vir antes do bmesh)
import bmesh
import numpy as np
import shapely
import shapely.affinity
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
import muralha as mu  # noqa: E402 (sólidos fechados das muralhas, volta 4)
from kit.geometria import normais, amostra, quad, arco_pts, ogiva, orientar, _sd, _anc  # noqa: E402
from kit.texturas import ruido, fbm, textura_cantaria, textura_cubos, textura_rocha, textura_telha, textura_terra, imagem  # noqa: E402
from kit.fotos import fontes_fotos  # noqa: E402
from kit.silhares import textura_silhares  # noqa: E402
from kit.cena import Obra, uv_mundo  # noqa: E402
from kit.materiais import MATS, malha_rapida, material  # noqa: E402
import texturas_lindoso as tl  # noqa: E402
import pedra  # noqa: E402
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
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.002 if recalc else 2e-5)   # os sólidos já vêm soldados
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
# Volta 7 (0.12 piloto, ordem do Tiago de 22 dez. 2026 «Toda a pedra, como piloto»): as pedras passam a pedra.py; só mudam as
# imagens, nunca as formas. Medidas nas fotos: torre com fiadas de 0,28–0,40 m (087), cerca de 0,30–0,46 m com muito líquen
# branco (180); imagens de 8 m, em vez de 6, para as fiadas não se verem a repetir.


def pedra_mat(nome, par, relevo, escala, rug=0.92, forca=1.0, n_rel=None, nrm=None):
    """Material de pedra com cor por vértice a partir do par (cor, relevo) de pedra.py; devolve (cor, normais) para outro
    material poder usar as mesmas imagens. `n_rel`: lado (px) do mapa de normais, se for menor do que o da cor (peso do GLB);
    `nrm`: mapa de normais já feito."""
    alt = par[1]
    if n_rel:
        relevo *= n_rel / alt.shape[0]
        alt = np.asarray(Image.fromarray(alt.astype(np.float32), mode="F").resize((n_rel, n_rel), Image.LANCZOS), float)
    ims = imagem(nome, par[0]), nrm or imagem(nome + "_n", normais(alt, relevo))
    material(nome, (1, 1, 1), rug, ims[0], normal=ims[1], forca=forca, escala=escala, vcor=True)
    return ims


pedra_mat("cantaria_torre", pedra.silharia(2048, 8.0, (0.28, 0.40), (0.35, 1.05), (0.705, 0.688, 0.632), 701, junta=0.007,
                                           junta_cor=(0.29, 0.28, 0.26)), 3.5, 3 / 8, 0.9, n_rel=1024)
material("ferro_guarda", (0.40, 0.41, 0.42), 0.75)  # guardas do adarve: cinzento-escuro mate (volta 4, P2-10; foto 096)
# cerca medieval: mais quente e um pouco mais clara que a torre (M02 #b6aa98, fotos 180 e 189 ao sol da tarde)
pedra_mat("muro_medieval", pedra.silharia(2048, 8.0, (0.30, 0.46), (0.40, 1.15), (0.75, 0.708, 0.626), 712, raio=0.055, onda=0.045,
                                          junta=0.007, junta_cor=(0.31, 0.29, 0.25), bisel=0.035, branco=0.09, tam_branco=0.05,
                                          miudo=0.13, preto=0.05, amarelo=0.05, ferrugem=0.05, soco=(-3.0, 1.6)), 4.0, 3 / 8, n_rel=1024)
# volta 8: líquen branco em salpicos (a 13 cm liam-se placas de tinta) e L11 de volta: a imagem vai à cota (8 m por repetição, linha 0
# aos 464 m), por isso o verde-amarelado fica dos 461 aos 465,6 m, o soco da cerca
# baluartes: pedras recortadas das fotos castle_wall_varriation e rustic_stone_wall (0,1–0,45 m), com vazios escuros (foto 082)
pedra_mat("alvenaria", pedra.alvenaria(1536, 7.5, (0.565, 0.548, 0.51), 721, branco=0.30, preto=0.20), 3.8, 0.4, 0.95, n_rel=1024)
# topos (fotos 084 e 096; volta 8): blocos de todos os tamanhos com terra e erva pelo meio; a mesma imagem nos dois (peso do GLB)
TOPO = pedra_mat("topo_baluarte", pedra.lajes(1024, 6.0, (0.605, 0.583, 0.53), 731), 5.0, 0.5, 0.95)
material("muro_topo", (1, 1, 1), 0.95, TOPO[0], normal=TOPO[1], forca=1.0, escala=0.5, vcor=True)
# espigueiros: granito mais claro e liso (cantaria fina dos esteios, das mesas e das empenas), muito liquenado
# volta 1 do sistema (17 dez. 2026): mais claro e menos amarelo (M05 #a19a97, fotos 138 e 149; a vitrina dava #6c665c)
# volta 4 (P1-5): mais escuro (#8a8478 a #968f84, dentro da tolerância da M05)
# volta 7: granito mais quente, de grão grosso à vista e com líquen alaranjado (foto 138); a imagem cobre 1,5 m (uv=1,5)
pedra_mat("granito_esp", pedra.granito(1024, 1.5, (0.715, 0.655, 0.612), 751, laranja=0.012, preto=0.018, tam=0.035), 2.5, 1.0, 0.9, 0.7, n_rel=512)
TEX, ALT = textura_tabuas()
material("grade_esp", (1, 1, 1), 0.9, imagem("grade_esp", TEX), normal=imagem("grade_esp_n", normais(ALT, 2.5)), forca=0.8)
TEX, ALT = tl.granito(n=512, metros=2.0, semente=33, cor=(0.47, 0.46, 0.43), branco=0.12, preto=0.12, amarelo=0.05)
material("lajes_esp", (1, 1, 1), 0.95, imagem("lajes_esp", TEX), normal=imagem("lajes_esp_n", normais(ALT, 2.0)), forca=0.8)
TEX, ALT = pedra.granito(768, 3.0, (0.625, 0.605, 0.555), 771, grao=0.08, branco=0.07, preto=0.06, laranja=0.006, tam=0.08)
GRANITO_N = imagem("granito_liso_n", normais(ALT, 2.5))   # volta 8: o mesmo grão na cantaria lisa, nos cunhais e no cordão (peso do GLB)
material("cantaria_lisa", (1, 1, 1), 0.9, imagem("cantaria_lisa", TEX), normal=GRANITO_N, forca=0.55)
material("fresta_esp", (0.21, 0.195, 0.18), 1.0)       # fundo das frestas (sombra; vão recuado)
TEX, ALT = tl.pranchas()
material("madeira_esp", (1, 1, 1), 0.85, imagem("madeira_esp", TEX), normal=imagem("madeira_esp_n", normais(ALT, 2.0)), forca=0.8)      # portas dos espigueiros: tábuas velhas cinzentas (fotos 138, 152)
material("ferro_canhao", (0.36, 0.29, 0.25), 0.6)      # ferro velho castanho dos canhões (#5b4a40, fotos 042, 068, 085)
material("madeira_escura", (0.38, 0.29, 0.20), 0.85)   # reparos dos canhões


def material_recortado(nome, arr, rug=0.9):
    """Material de folhas em cartão: textura RGBA × cor por vértice, recorte (alphaMode MASK) e as duas faces visíveis."""
    from kit import arvores
    guarda_ = arvores.textura_folhagem
    arvores.textura_folhagem = lambda *a, **k: arr
    try:
        mt = arvores.material_folhagem("folhosa", nome=nome, n=arr.shape[0])
    finally:
        arvores.textura_folhagem = guarda_
    mt.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = rug
    return mt


material_recortado("folhas_hera", tl.folhas_hera()[::-1].copy(), 0.75)
material_recortado("folhas_arvore", tl.folhas_hera(semente=83, cor=(0.40, 0.47, 0.22), oval=True, num=80)[::-1].copy(), 0.85)
material_recortado("tufos", tl.tufos()[::-1].copy()).use_backface_culling = True   # frente e verso são faces próprias
# intradorso (abóbada da passagem sul e fundos dos vãos): silhares escuros com musgo (L08, foto 088), não um cinzento liso
TEX, ALT = textura_silhares(n=768, metros=6.0, fiada=(0.35, 0.55), comp=(0.5, 0.9), cor=(0.42, 0.41, 0.37), desvio=0.12,
                            paleta=PAL_LINDOSO, junta_m=0.010, junta_cor=(0.20, 0.21, 0.17), liquen=0.30,
                            escorrencias=0.5, semente=95)
TEX = tl.liquen(TEX, ALT, 6.0, 361, amarelo=0.0, preto=0.05, branco=0.03, musgo=0.9)   # P2-4: musgo nas juntas (foto 088)
material("intradorso", (1, 1, 1), 0.95, imagem("intradorso", TEX), normal=imagem("intradorso_n", normais(ALT, 3.0)), forca=0.8)
material("sombra", (0.06, 0.055, 0.05), 1.0)
material("madeira", (0.30, 0.22, 0.15), 0.8)
# tabuleiro da Porta Norte: pranchas velhas, cinzento-claras ao sol (L14 #cebfac, fotos 182 e 184; volta 2)
material("tabuleiro", (0.70, 0.66, 0.60), 0.9)
CUNHAL = pedra_mat("cunhal", pedra.granito(768, 3.0, (0.585, 0.57, 0.525), 761, grao=0.08, branco=0.22, preto=0.14, laranja=0.006, tam=0.10),
                   2.5, 1.0, forca=0.6, nrm=GRANITO_N)
# remate da Porta Norte (a capa por cima da padieira): uma pedra só, sem as lajes do topo (volta 7: antes tinha manchas de terra
# e erva cortadas a direito, que se liam como um remendo amarelo; foto 184)
material("remate_norte", (1, 1, 1), 0.92, CUNHAL[0], normal=CUNHAL[1], forca=0.55, escala=1.0, vcor=True)
TEX, ALT = pedra.granito(768, 3.0, (0.59, 0.575, 0.53), 781, grao=0.08, branco=0.18, preto=0.12, laranja=0.006, tam=0.09)
material("cordao", (1, 1, 1), 0.9, imagem("cordao", TEX), normal=GRANITO_N, forca=0.65)   # cordão da muralha abaluartada (granito claro; volta 2)
material("folha_traicao", (0.353, 0.227, 0.196), 0.8)   # folha da porta da traição (#5a3a32, foto 180, G06; volta 2)
material("madeira_verde", (0.16, 0.30, 0.22), 0.7)   # portadas da janela da torre (fotografia)
material("madeira_porta", (0.35, 0.16, 0.14), 0.7)   # portas do museu (#5a2a24)
material("porta_sul", (0.44, 0.45, 0.53), 0.75)   # folhas da porta sul: pintura gasta azul-acinzentada (#6f7486, fotografias)
material("ferro", (0.30, 0.30, 0.31), 0.5)  # volta 1: ferro pintado cinzento (G22: nada abaixo de #3A3A3A)
material("reboco", (0.90, 0.89, 0.86), 0.9)
material("vidro", (0.27, 0.31, 0.33), 0.1)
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
# penedos (volta 7, fotos 073 e 205): granito com diaclases, crosta branca e líquen laranja; imagem de 8 m. As mesmas imagens na
# rocha do chão (UV de 6 m) e nas pedras do pátio (UV de 3 m), sempre à escala real
PENEDO = pedra_mat("penedo", pedra.penedo(1024, 8.0, (0.55, 0.53, 0.485), 741), 3.0, 1 / 8, 0.95)
for nome_, esc_ in (("penedo_patio", 3 / 8), ("laje_patio", 3 / 8), ("chao_rocha", 6 / 8)):
    material(nome_, (1, 1, 1), 0.95, PENEDO[0], normal=PENEDO[1], forca=1.0, escala=esc_, vcor=True)
MATS["chao_rocha"]["metros"] = 6.0
material("terreiro", (0.62, 0.60, 0.55), 0.95)
material("verde_viz", (0.48, 0.54, 0.38), 0.95)
material("chapa", (0.30, 0.31, 0.32), 0.55)
material("asfalto", (0.33, 0.33, 0.34), 0.95)
material("tinta_estrada", (0.90, 0.90, 0.87), 0.6)  # linha central da estrada a NO
# casas vizinhas: um só cinzento claro, sem cor nem textura, para o destaque ficar todo no castelo e nos espigueiros
material("cinza_viz", (0.74, 0.74, 0.73), 0.9)
TEX, ALT = tl.estratos()
material("base", (1, 1, 1), 0.95, imagem("base", TEX[::-1]), normal=imagem("base_n", normais(ALT[::-1], 3.0)), forca=0.8)
TEX, ALT = tl.granito(n=512, metros=8.0, semente=77, cor=(0.45, 0.42, 0.37), branco=0.0, preto=0.10, amarelo=0.0)
material("base_rocha", (1, 1, 1), 0.95, imagem("base_rocha", TEX))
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
    c[:, 2] *= 1 - 0.10 * np.clip(soco, 0, 1)   # volta 5 (L11): o soco um pouco mais amarelo-esverdeado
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


def _alvenaria_face(mid, nr):
    """Panos de fora da cerca sul, entre o cunhal SO e a torre da porta, e a cauda da cerca que desce ao baluarte
    SO: na foto 079 (V09) e na aérea 024 (V01) são de alvenaria miúda, não de silharia (volta 2, lista 5, G10). Os
    cunhais (1,5 m do canto SO) ficam em silharia. `mid`: centro da face; `nr`: normal para fora (planta)."""
    if mid[1] < -33.0 and mid[0] < -10.0:
        return nr[0] < -0.5 or nr[1] < -0.5          # cauda SO: faces a poente e a sul
    return mid[1] < -26.0 and -13.5 < mid[0] < 10.0 and nr[1] < -0.6   # cerca sul, face de fora


def juntar(m, solidos, mat):
    """Acrescenta à Malha a união de vários sólidos (uma casca fechada, sem faces escondidas lá dentro)."""
    mat = m.i(mat) if isinstance(mat, str) else mat
    V, F = mu.fundir(*mu.malha(mu.uniao(solidos) if isinstance(solidos, (list, tuple)) else solidos), casas=4)
    b = len(m.v)
    m.v.extend([tuple(map(float, q)) for q in V])
    m.f.extend([[b + int(i) for i in f] for f in F])
    if callable(mat):                                        # material por face: mat(centros, normais) -> índices
        nr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-12)
        m.m.extend([int(i) for i in mat(V[F].mean(1), nr)])
    else:
        m.m.extend([mat] * len(F))


def tronco(p0, p1, r0, r1, k=12):
    """Tronco de cone fechado entre dois pontos 3D."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    ax = unit(p1 - p0)
    a1 = unit(np.cross(ax, [0, 0, 1] if abs(ax[2]) < 0.9 else [1, 0, 0]))
    a2 = np.cross(ax, a1)
    ang = np.linspace(0, 2 * math.pi, k, endpoint=False)
    return mu.casco([c + r * (math.cos(t) * a1 + math.sin(t) * a2) for c, r in ((p0, r0), (p1, r1)) for t in ang])


def bloco(f, s0, s1, d0, d1, z0, z1):
    """Caixa fechada no referencial de um Plano."""
    return mu.casco([(*f.xy(s, d), z) for s in (s0, s1) for d in (d0, d1) for z in (z0, z1)])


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
    tot, ms = 0.0, []
    for a, b, za, zb, fa, fb, oa, ob in usados:
        def anel(p, z, f, o):
            # f = (pé − topo) em planta por metro de altura; o = direção para fora no vértice
            on = unit(o)
            c = p + f * abaixo
            return [(*(c + on * d_), z - abaixo + h_) for d_, h_ in perfil]
        ms.append(mu.casco(anel(a, za, fa, oa) + anel(b, zb, fb, ob)))   # troços fechados que partilham a face do vértice
        tot += float(np.linalg.norm(b - a))
    if ms:
        V, F = mu.fundir(*mu.malha(mu.limpar(mu.uniao(ms))))
        MEDIDAS.setdefault("solidos", {})["cordao"] = mu.estado(V, F, 3)
        m.v, m.f, m.m = [tuple(p) for p in V], [list(map(int, f)) for f in F], [0] * len(F)
        ob_ = m.objeto("cordao", "baluartes", GRUPOS["Muralhas"], uv=3.0, vcor=patine_muro)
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


# canhoeiras (volta 4, P1-4; fotos 042, 068, 085): sítio no pano de fora, com canhão ou sem; duas por baluarte
CANHOEIRAS = [((-7.3, -43.75), True), ((-9.4, -44.35), False),      # baluarte SO, pano sul (à vista na V09)
              ((19.0, -38.55), True), ((21.2, -38.45), False),      # baluarte SE, pano sul
              ((37.3, -2.2), True), ((35.9, -3.8), False)]          # baluarte NE, pano sueste
CANHOEIRA = (0.9, 0.6)                                              # largura e altura da abertura (m)
BOCAS = []


def medir_topo(q):
    return superficie(np.asarray(q)[:, 0], np.asarray(q)[:, 1])


def _caixa(o, d, n, s0, s1, w, z0, z1):
    """Caixa (sólido) de s0 a s1 ao longo de d, com ±w ao longo de n."""
    return mu.prisma(shapely.Polygon([o + d * s0 - n * w, o + d * s1 - n * w, o + d * s1 + n * w, o + d * s0 + n * w]), z0, z1)


def abrir_canhoeiras(pecas):
    """Corta as canhoeiras no muro (sólido e cota do topo por muro) e, onde há canhão, assenta-o numa plataforma de
    pedra à cota da soleira (foto 068), para o reparo nunca ficar sobre o recinto mais baixo."""
    for (p, canhao) in CANHOEIRAS:
        pt = shapely.Point(p)
        k = min(range(len(pecas)), key=lambda i: pecas[i]["pol"].exterior.distance(pt))
        r = shapely.geometry.polygon.orient(pecas[k]["pol"], 1.0).exterior
        s_ = r.project(pt)
        q = np.array(r.interpolate(s_).coords[0])
        t_ = unit(np.array(r.interpolate(s_ + 0.25).coords[0]) - np.array(r.interpolate(max(s_ - 0.25, 0)).coords[0]))
        fora = np.array([t_[1], -t_[0]])
        z = min(pecas[k]["cota"](*(q + t_ * v - fora * 0.3)) for v in (-0.45, 0.0, 0.45)) - CANHOEIRA[1]
        s = pecas[k]["solido"]
        if canhao:
            s = s + _caixa(q, -fora, t_, 0.3, 2.45, 0.75, z - 1.6, z)
            BOCAS.append((q, fora, t_, z))
        pecas[k]["solido"] = s - _caixa(q, -fora, t_, -1.2, 2.6, CANHOEIRA[0] / 2, z, z + 6.0)
        print("  canhoeira", np.round(q, 1), "soleira", round(z, 2), "queda", round(z - float(cota(*(q + fora * 1.5))), 2))


def objeto_solido(nome, elemento, pecas, mats, material_de, vcor):
    """Um objeto com vários sólidos fechados. UV em metros/3: nos panos, o comprimento ao longo do contorno (contínuo de
    aresta para aresta: as fiadas não saltam em cada vértice) e a cota; nos topos, a planta."""
    VV, FF, MM, UU, n0 = [], [], [], [], 0
    est = []
    for pc in pecas:
        V, F = mu.fundir(*mu.malha(pc["solido"]))
        F = mu.sem_vazios(V, F)
        est.append(mu.estado(V, F, 3))
        c = V[F]
        nr = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
        nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-12)
        cen = c.mean(1)
        # lados do contorno com o comprimento acumulado
        sg = []
        for r in [pc["pol"].exterior] + list(pc["pol"].interiors):
            q = np.array(shapely.geometry.polygon.orient(pc["pol"], 1.0).exterior.coords if r is pc["pol"].exterior else r.coords)
            s0 = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
            for i in range(len(q) - 1):
                e = q[i + 1] - q[i]
                if np.linalg.norm(e) > 1e-6:
                    sg.append((*q[i], *unit(e), np.linalg.norm(e), s0[i]))
        sg = np.array(sg)
        lado = np.abs(nr[:, 2]) < 0.7
        uv = c[:, :, :2].copy()
        ix = np.nonzero(lado)[0]
        for lote in np.array_split(ix, max(1, len(ix) // 2000)):
            d = cen[lote][:, None, :2] - sg[None, :, :2]
            s = np.clip((d * sg[None, :, 2:4]).sum(2), 0, sg[None, :, 4])
            dist = np.linalg.norm(d - s[..., None] * sg[None, :, 2:4], axis=2)
            h = nr[lote][:, :2] / np.maximum(np.linalg.norm(nr[lote][:, :2], axis=1, keepdims=True), 1e-9)
            par = np.abs((h[:, None] * np.stack([sg[:, 3], -sg[:, 2]], 1)[None]).sum(2))
            k = np.argmin(dist + 3.0 * (1 - par), axis=1)
            bom = (dist[np.arange(len(lote)), k] < 2.5) & (par[np.arange(len(lote)), k] > 0.8)
            g = sg[k]
            u1 = ((c[lote][:, :, :2] - g[:, None, :2]) * g[:, None, 2:4]).sum(2) + g[:, None, 5]
            u2 = (c[lote][:, :, :2] * np.stack([-h[:, 1], h[:, 0]], 1)[:, None]).sum(2)
            uv[lote, :, 0] = np.where(bom[:, None], u1, u2)
            uv[lote, :, 1] = c[lote][:, :, 2]
        VV.append(V)
        FF.append(F + n0)
        UU.append(uv / 3.0)
        MM.append(material_de(pc, cen, nr))
        n0 += len(V)
    V, F, U, M = np.vstack(VV), np.vstack(FF), np.vstack(UU), np.concatenate(MM)
    me = bpy.data.meshes.new(nome)
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(F.size)
    me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", (np.arange(len(F)) * 3).astype(np.int32))
    me.update(calc_edges=True)
    for m_ in mats:
        me.materials.append(MATS[m_])
    me.polygons.foreach_set("material_index", M.astype(np.int32))
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", U.reshape(-1, 2).astype(np.float32).ravel())
    cv = vcor(V)
    at = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    at.data.foreach_set("color", np.concatenate([cv, np.ones((len(cv), 1))], 1).astype(np.float32).ravel())
    ob = bpy.data.objects.new(nome, me)
    bpy.context.scene.collection.objects.link(ob)
    ob["elemento"] = elemento
    ob.parent = GRUPOS["Muralhas"]
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(35))
    MEDIDAS.setdefault("solidos", {})[nome] = {"pecas": len(est), "triangulos": int(sum(e["faces"] for e in est)),
                                               "arestas_abertas": sum(e["abertas"] for e in est),
                                               "arestas_com_mais_de_2_faces": sum(e["mais_de_duas"] for e in est)}
    return ob


def patine_cunhal(co):
    """A pátina do muro com um tom por silhar (fiadas de 0,38 m): uns mais escuros, outros mais claros."""
    k = np.sin(np.floor(co[:, 2] / 0.38) * 12.9898 + np.round(co[:, 0] / 1.5) * 78.233 + np.round(co[:, 1] / 1.5) * 37.719) * 43758.5453
    return np.clip(patine_muro(co) * (0.80 + 0.26 * (k - np.floor(k)))[:, None], 0, 1)


def cunhais(pecas):
    """Cunhais de silharia nos cantos dos baluartes (P2-2; fotos 079, 080, 081): pedras de 0,38 m de fiada, alternadamente
    compridas e curtas para cada lado, 3,5 cm salientes do pano, com juntas de 3 cm e deitadas com o talude."""
    ms, n = [], 0
    for pc in pecas:
        pol = pc["pol"]
        c = np.array(pol.exterior.coords)[:-1]
        k = len(c)
        an = np.array(shapely.segmentize(pol.exterior.buffer(1.6).exterior, 1.0).coords)
        zb = float(np.min(cota(an[:, 0], an[:, 1]))) - 0.8
        off = talude_offsets(pol)
        for i in range(k):
            q = c[i]
            e1, e2 = c[i - 1] - q, c[(i + 1) % k] - q
            l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
            if min(l1, l2) < 1.3:
                continue
            e1, e2 = e1 / l1, e2 / l2
            n1, n2 = np.array([-e1[1], e1[0]]), np.array([e2[1], -e2[0]])
            if e1[0] * e2[1] - e1[1] * e2[0] > -0.35 or np.dot(e1, e2) < -0.75:      # só cantos salientes, até c. 140°
                continue
            zt = pc["cota"](*(q + (e1 + e2) * 0.2)) - 0.12
            fora = unit(n1 + n2)
            chao_ = float(cota(*(q + fora * 1.6)))
            if zt - chao_ < 2.2 or POL_MEDIEVAL.distance(shapely.Point(*q)) < 0.6 or POL_EXCL.distance(shapely.Point(*q)) < 0.6:
                continue
            f = pe_talude(off, q, zt - zb + zb - float(cota(*q)) + 0.6)[0]
            fia = 0.38
            nf = int((zt - chao_ + 0.4) / fia)
            canto = fora * 0.035 / max(float(np.dot(fora, n1)), 0.4)
            for j in range(nf):
                z1 = zt - j * fia
                z0 = z1 - fia + 0.03
                a, b = (0.82, 0.46) if j % 2 else (0.46, 0.82)
                a, b = a + 0.12 * (mu._h(*q, j) - 0.5), b + 0.12 * (mu._h(*q, j + 50) - 0.5)
                pts = []
                for z in (z0, z1):
                    o = q + f * (zt - z)
                    for p in (o + canto, o + e1 * a + n1 * 0.035, o + e1 * a - n1 * 0.10, o + e2 * b + n2 * 0.035, o + e2 * b - n2 * 0.10):
                        pts.append((*p, z))
                ms.append(mu.casco(pts))
            n += 1
    if ms:
        m = Malha(["cunhal"])
        juntar(m, mu.limpar(mu.uniao(ms)), "cunhal")
        m.objeto("cunhais_baluartes", "baluartes", GRUPOS["Muralhas"], uv=3.0, vcor=patine_cunhal, recalc=False)
    MEDIDAS["cunhais_baluartes"] = {"cunhais": n, "silhares": len(ms)}


def muros():
    """Os muros como o LiDAR os mede, em sólidos fechados (muralha.py, volta 4): a cerca medieval e a muralha
    abaluartada (muralha_unida), com o topo partido em níveis por degraus a direito, parapeito e adarve onde o LiDAR dá
    os dois lados do muro a cotas diferentes, beira de pedra irregular à volta e panos em talude nos baluartes."""
    BORDO_ADARVE.clear()
    PE_TALUDE.clear()
    BOCAS.clear()
    med, bal, cordao = [], [], []
    for reg in [r for r in MUR if _medieval(r)] + ABALUARTADA:
        eh_med = _medieval(reg)
        pol = shapely.geometry.polygon.orient(poligono_muro(reg).buffer(0), 1.0)
        if pol.geom_type != "Polygon":
            continue
        an = np.array(shapely.segmentize(pol.exterior.buffer(1.6).exterior, 1.0).coords)
        zb = float(np.min(cota(an[:, 0], an[:, 1]))) - 0.8
        off = None if eh_med else talude_offsets(pol)
        # pe_talude(): desvio por metro de altura, contada desde o chão de fora menos 0,6 m (como até à 0.10.2)
        # (o fundo do sólido é plano e fica mais abaixo: o pano segue com a mesma inclinação)
        alt_ = lambda q, h, zb=zb: h + zb - float(cota(*q)) + 0.6  # noqa: E731
        pe = None if eh_med else (lambda q, h, off=off, alt_=alt_: pe_talude(off, q, alt_(q, h))[0] * h)
        d = mu.solido(reg["aneis"], pol, zb, pe=pe, medir=medir_topo, com_escadas=eh_med)
        d["pol"], d["id"], d["med"] = pol, reg["id"], eh_med
        (med if eh_med else bal).append(d)
        cm = np.array(pol.exterior.centroid.coords[0])
        for a, b, za, zb_ in d["arestas"]:
            t_ = unit(b - a)
            nr = np.array([t_[1], -t_[0]])
            mid = (a + b) / 2
            if eh_med:                      # bordo de dentro do adarve, com queda de mais de 1,2 m: leva guarda
                po = mid + nr * 0.8
                if (np.linalg.norm(po - cm) < np.linalg.norm(mid - cm) and not pol.contains(shapely.Point(*po))
                        and min(za, zb_) - float(cota(*po)) > 1.2):
                    BORDO_ADARVE.append((a - nr * 0.10, b - nr * 0.10, za, zb_, nr))
            else:
                fa, oa_ = pe_talude(off, a, alt_(a, za - zb))
                fb, ob_ = pe_talude(off, b, alt_(b, zb_ - zb))
                if np.linalg.norm(oa_) > 0 and np.linalg.norm(ob_) > 0:
                    cordao.append((a, b, za, zb_, fa, fb, oa_, ob_, pol))
    abrir_canhoeiras(bal)
    # soldadura: a muralha abaluartada encosta à cerca face com face (menos a parte comum), nunca uma dentro da outra
    cerca = mu.uniao([d["solido"] for d in med])
    for d in bal:
        d["solido"] = mu.limpar(d["solido"] - cerca)
    for d in med:
        d["solido"] = mu.limpar(d["solido"])

    def topo_de(pc, cen, nr):
        t = np.zeros(len(cen), bool)
        ix = np.nonzero(nr[:, 2] > 0.6)[0]
        if len(ix) and pc["miolos"]:
            zona = shapely.union_all(pc["miolos"])
            esc = [shapely.Polygon(e["planta"]).buffer(0.05) for e in pc["escadas"] if "planta" in e]
            t[ix] = shapely.contains_xy(zona.difference(shapely.union_all(esc)) if esc else zona, cen[ix, 0], cen[ix, 1])
        return t

    def mat_med(pc, cen, nr):
        m_ = np.zeros(len(cen), int)
        for i in np.nonzero(np.abs(nr[:, 2]) < 0.7)[0]:
            h = unit(nr[i, :2])
            if _alvenaria_face(cen[i, :2], h):
                m_[i] = 1
        m_[topo_de(pc, cen, nr)] = 2
        return m_

    def mat_bal(pc, cen, nr):
        m_ = np.zeros(len(cen), int)
        m_[topo_de(pc, cen, nr)] = 1
        return m_
    cunhais(bal)
    MEDIDAS["muralha_unida"] = INFO_UNIDA
    MEDIDAS["escadas_adarve"] = [e for d in med for e in d["escadas"]]
    MEDIDAS["cordao_m"] = cordao_pedra(cordao)
    ob = objeto_solido("cerca_medieval", "cerca", med, ["muro_medieval", "alvenaria", "muro_topo"], mat_med, patine_muro)
    guardas_adarve()
    objeto_solido("muralha_abaluartada", "baluartes", bal, ["alvenaria", "topo_baluarte"], mat_bal, patine_muro)
    MEDIDAS["muros"] = {"regioes": len(MUR), "area_m2": round(POL_MUROS.area),
                        "topo_max": round(max(max(a["topo"]) for r in MUR for a in r["aneis"]), 2),
                        "zonas_do_topo": sum(len(d["zonas"]) for d in med + bal)}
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
        n = max(3, int(round((topo_ - chao_) / 0.18)))   # volta 4: espelho de 18 cm
        Ls = n * 0.27
        pts_g = []
        for k in range(n):
            q = p_c - desce * Ls / 2 + desce * 0.27 * (k + 0.5)
            zt = topo_ - k * (topo_ - chao_) / n
            base = [q - desce * 0.135 - nr * 0.45, q + desce * 0.135 - nr * 0.45, q + desce * 0.135 + nr * 0.45, q - desce * 0.135 + nr * 0.45]
            zc_ = float(cota(*q))                             # os degraus de baixo assentam no chão
            g.prisma(orientar_ccw(base), min(zt - 0.25, zc_ - 0.3) if zt - zc_ < 0.9 else zt - 0.25, zt, 1, fundo=True)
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
    m = Malha(["alvenaria", "remate_norte", "intradorso", "calcada", "cantaria_lisa", "madeira", "ferro", "sombra", "tabuleiro"])
    fr = Plano(f.xy(0, -P_R), t, n=n)       # face do rebaixo
    passagem(m, fr, s0, s1, 2 * meia - P_R, chao_f - 1.0, z_topo, W_V, H_V, soleira, chao_d, mat="alvenaria",
             mat_topo="remate_norte")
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
    m.caixa_face(f, s0 - 0.08, s1 + 0.08, -0.1, 0.12, z_topo - 0.05, z_topo + 0.22, "remate_norte")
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


class Folhagem:
    """Cartões de folhas (quadrados com a textura recortada) colados às superfícies construídas: cada um assenta num
    ponto tocado por um raio, a 2–5 cm da pedra, com inclinação e rotação ao acaso. Nada fica no ar: sem superfície
    não há cartão."""

    def __init__(self, semente):
        self.r = np.random.default_rng(semente)
        self.V, self.C, self.U = [], [], []
        bpy.context.view_layer.update()
        self.dg = bpy.context.evaluated_depsgraph_get()

    def raio(self, o, d, alcance=60.0, so=None):
        from mathutils import Vector
        hit, loc, n, _i, ob, _m = bpy.context.scene.ray_cast(self.dg, Vector(tuple(map(float, o))), Vector(tuple(map(float, d))), distance=alcance)
        if not hit or (so and not ob.name.startswith(so)):
            return None
        n = np.array(n)
        return np.array(loc), (n if np.dot(n, d) < 0 else -n)

    def cartao(self, p, n, lado, afastar=(0.02, 0.05), inclinar=0.35, tom=1.0, u=(0.0, 0.0, 0.5)):
        r = self.r
        n = unit(np.asarray(n) + r.normal(0, inclinar, 3) * 0.5)
        a = unit(np.cross(n, [0, 0, 1] if abs(n[2]) < 0.9 else [1, 0, 0]))
        b = np.cross(n, a)
        g = r.uniform(0, 2 * math.pi)
        x, y = a * math.cos(g) + b * math.sin(g), -a * math.sin(g) + b * math.cos(g)
        c = np.asarray(p) + np.asarray(n) * (r.uniform(*afastar))
        h = lado / 2
        self.V += [c - x * h - y * h, c + x * h - y * h, c + x * h + y * h, c - x * h + y * h]
        u0, v0, w = u
        self.U += [(u0, v0), (u0 + w, v0), (u0 + w, v0 + w), (u0, v0 + w)]
        self.C += [np.array([tom, tom, tom])] * 4

    def objeto(self, nome, mat, pai, elemento="vegetacao"):
        if not self.V:
            return 0
        n = len(self.V) // 4
        me = bpy.data.meshes.new(nome)
        me.from_pydata([tuple(map(float, v)) for v in self.V], [], [(4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3) for i in range(n)])
        me.materials.append(MATS[mat])
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.array(self.U, np.float32).ravel())
        at = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        at.data.foreach_set("color", np.column_stack([np.clip(self.C, 0, 1), np.ones(4 * n)]).astype(np.float32).ravel())
        ob = bpy.data.objects.new(nome, me)
        bpy.context.scene.collection.objects.link(ob)
        ob["elemento"] = elemento
        ob.parent = pai
        return n


def hera():
    """Hera em manto de folhas colado à pedra (L05; volta 4, P1-1; fotos 184, 182, 079, 082): a cortina a SO da Porta
    Norte, do topo quase ao chão junto à ombreira, a cair para o lado de fora do bloco da porta, e os mantos da muralha
    sul (V09) e da cerca. Até à 0.10.2 eram icosaedros."""
    fo = Folhagem(5)
    r = fo.r
    f = F_PN
    s0 = PORTA_NORTE["s0"]
    quadros = [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.5, 0.5)]

    def manto(raios, lado=(0.24, 0.38), tom=(0.70, 1.0)):
        k = 0
        for o, d in raios:
            h = fo.raio(o, d, 9.0, ("cerca", "muralha", "porta_norte", "torre_porta", "cordao"))
            if h is None:
                continue
            q = quadros[r.integers(4)]
            fo.cartao(h[0], h[1], r.uniform(*lado), tom=r.uniform(*tom), u=(*q, 0.5))
            k += 1
        return k
    n3 = np.array([*f.n, 0.0])
    # cortina SO da Porta Norte: o manto desce de 4,6 m ao pé (junto à ombreira) para 1 m (na ponta)
    topo = 466.0
    raios = []
    for _ in range(2300):
        s = s0 + 0.12 - 5.2 * r.random() ** 1.35
        x = (s0 - s) / 5.2
        ondas = 0.5 * math.sin(3.1 * s) + 0.35 * math.sin(7.3 * s + 1.0)
        fundo = 4.1 * (1 - max(x, 0.0)) ** 1.2 + 0.5 + 0.5 * ondas
        z = topo + 0.15 - fundo * r.random() ** 0.9
        raios.append(((*f.xy(s, 3.0), z), -n3))
    n1 = manto(raios)
    # lado do bloco da porta (a espessura da ombreira) e por cima do muro
    raios = []
    for _ in range(260):
        raios.append(((*f.xy(s0 - 2.0, r.uniform(-0.5, 0.0)), topo - 3.2 * r.random() ** 1.2), (*f.t, 0.0)))
    for _ in range(520):
        raios.append(((*f.xy(s0 + 0.1 - 5.0 * r.random(), r.uniform(-1.3, 0.05)), 480.0), (0, 0, -1.0)))
    for o, d in raios:
        h = fo.raio(o, d, 25.0, ("muralha", "porta_norte"))
        if h is not None and h[0][2] > 461.9:
            fo.cartao(h[0], h[1], r.uniform(0.24, 0.36), tom=r.uniform(0.75, 1.0), u=(*quadros[r.integers(4)], 0.5))
            n1 += 1
    # muralha sul (foto 079, V09): o manto cai do topo do pano entre x 0 e 7; e a cerca junto ao cubelo (foto 079)
    n2 = 0

    def topo_pano(x):
        """Cota do topo e y do pano sul em x: o primeiro raio horizontal que toca na muralha, de cima para baixo."""
        for z in np.arange(467.0, 460.0, -0.1):
            h = fo.raio((x, -46.0, z), (0, 1.0, 0), 14.0, ("muralha", "cordao", "cunhais"))
            if h is not None:
                return z, h[0][1]
        return None
    # (x0, x1, queda, cartões, espessura): a moita grossa por baixo do cubelo e o manto que segue para nascente
    for (x0, x1, queda, num, vol) in ((8.0, 11.6, 2.0, 900, 0.45), (11.6, 16.2, 0.9, 520, 0.12)):
        perfil = {round(x, 1): topo_pano(x) for x in np.arange(x0, x1 + 0.05, 0.2)}
        for _ in range(num):
            x = r.uniform(x0, x1)
            t_ = perfil[min(perfil, key=lambda k: abs(k - x))]
            if t_ is None:
                continue
            m_ = math.sin(math.pi * (x - x0) / (x1 - x0)) ** 0.5
            q = quadros[r.integers(4)]
            if r.random() < 0.3:                              # por cima do muro
                h = fo.raio((x, t_[1] + r.uniform(0.0, 0.8), 480.0), (0, 0, -1.0), 25.0, ("muralha", "cunhais"))
            else:
                h = fo.raio((x, -46.0, t_[0] + 0.05 - (0.4 + 0.6 * m_) * queda * r.random() ** 1.2), (0, 1.0, 0), 14.0, ("muralha", "cordao", "cunhais"))
            if h is None or h[0][2] < t_[0] - queda - 0.3:
                continue
            fo.cartao(h[0], h[1], r.uniform(0.28, 0.46), afastar=(0.02, 0.05 + vol * m_), tom=r.uniform(0.7, 1.05), u=(*q, 0.5))
            n2 += 1
    fo.objeto("hera_porta_norte", "folhas_hera", GRUPOS["Muralhas"])   # no grupo das muralhas: vê-se nas vistas de controlo (L05)
    MEDIDAS["hera"] = {"cartoes_porta_norte": n1, "cartoes_muralha_sul": n2}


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
    """Um canhão por baluarte com canhoeira (L06; volta 4, P1-4; fotos 042, 068, 085): cano de 2,4 m com faixas, moldura
    da boca e cascavel, em reparo de madeira de falcas com quatro rodas, sobre a plataforma de pedra da canhoeira
    (abrir_canhoeiras). A boca sai 0,3 m do pano."""
    m = Malha(["ferro_canhao", "madeira_escura", "ferro"])
    out = []
    for q, fora, t_, z in BOCAS:
        f = Plano(q, fora, n=t_)                 # s: para fora; d: ao longo do pano
        el = math.radians(1.5)
        zc = z + 0.47
        P3 = lambda s, dz=0.0: np.array([*f.xy(s, 0.0), zc + (s + 1.2) * math.tan(el) + dz])  # noqa: E731
        # perfil do cano (s, raio): culatra a −2,1 m, boca a +0,3 m
        perfil = [(-2.10, 0.150), (-2.02, 0.185), (-1.94, 0.185), (-1.92, 0.165), (-1.30, 0.155), (-1.28, 0.172), (-1.20, 0.172),
                  (-1.18, 0.145), (-0.60, 0.128), (-0.58, 0.143), (-0.52, 0.143), (-0.50, 0.120), (0.12, 0.103), (0.20, 0.138),
                  (0.28, 0.138), (0.30, 0.120)]
        cano = [tronco(P3(a_), P3(b_), ra, rb, 14) for (a_, ra), (b_, rb) in zip(perfil[:-1], perfil[1:])]
        cano += [tronco(P3(-2.20), P3(-2.08), 0.045, 0.07, 10), tronco(P3(-2.30), P3(-2.19), 0.055, 0.075, 10)]
        mz = P3(-0.95, -0.03)
        cano.append(tronco(mz - np.array([*t_, 0]) * 0.33, mz + np.array([*t_, 0]) * 0.33, 0.055, 0.055, 10))   # munhões
        s_ = mu.uniao(cano) - tronco(P3(0.0), P3(0.45), 0.055, 0.055, 10)                                     # alma
        juntar(m, s_, "ferro_canhao")
        # reparo: duas falcas em degraus, fundo, eixos e rodas
        rep = []
        for lado in (-1, 1):
            d0, d1 = sorted((lado * 0.19, lado * 0.28))
            rep.append(bloco(f, -1.75, -0.45, d0, d1, z + 0.13, z + 0.32))
            rep.append(bloco(f, -1.45, -0.50, d0, d1, z + 0.30, z + 0.42))
            rep.append(bloco(f, -1.15, -0.55, d0, d1, z + 0.40, z + 0.51))
        rep.append(bloco(f, -1.70, -0.52, -0.20, 0.20, z + 0.15, z + 0.24))
        rep.append(bloco(f, -1.62, -1.50, -0.20, 0.20, z + 0.22, z + 0.33))      # cunha da culatra
        for a_ in (-1.52, -0.68):
            c0, c1 = f.xy(a_, -0.42), f.xy(a_, 0.42)
            rep.append(tronco((*c0, z + 0.165), (*c1, z + 0.165), 0.05, 0.05, 8))
            for lado in (-1, 1):
                w0, w1 = f.xy(a_, lado * 0.30), f.xy(a_, lado * 0.38)
                rep.append(tronco((*w0, z + 0.165), (*w1, z + 0.165), 0.17, 0.17, 14))
        juntar(m, rep, "madeira_escura")
        out.append([round(float(v), 2) for v in (*q, z)])
    m.objeto("canhoes", "baluartes", GRUPOS["Muralhas"], uv=2.0, recalc=False)
    MEDIDAS["canhoes"] = {"soleiras": out, "cano_m": 2.4, "canhoeiras": len(CANHOEIRAS)}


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
    """Um espigueiro de Lindoso (volta 4, P1-5; fotos 138, 149, 151, 152, 122): pés cilíndricos aos pares, um pouco mais
    largos em baixo, com o disco do "torna-ratos" por cima, a soleira de lajes, o corpo de granito com as frestas a prumo de
    topo em lanceta, recuadas 9 cm (ou, em cada quarto espigueiro, os caixilhos de tábuas das fotos 138 e 149), a porta em
    arco numa empena, o telhado de lajes de granito desencontradas e as cruzes nos topos. As medidas gerais (planta, cotas
    da mesa, da soleira, da aba e do cume) são as da 0.10.2."""
    rr = np.random.default_rng(4100 + i)
    c = np.array(e["c"])
    t = np.array([math.sin(math.radians(e["az"])), math.cos(math.radians(e["az"]))])
    f = Plano(c, t)
    L = float(np.clip(e["L"], 3.0, 12.0))
    Wt = float(np.clip(e["W"], 1.7, 2.6))                     # largura do telhado (a planta do OSM)
    wb = float(np.clip(Wt - 0.7, 1.0, 1.6)) / 2               # meia largura do corpo
    lb = L / 2 - 0.25                                         # meio comprimento do corpo
    cume = e["cume"]
    inc = math.tan(math.radians(27))
    alt_t = (wb + 0.3) * inc                                  # altura do telhado (lajes a 27°)
    z_mesa = e["chao_max"] + 0.95                             # face de cima dos discos
    z_sol = z_mesa + 0.2                                      # soleira
    z_beir = max(cume - alt_t, z_sol + 1.35)
    cume = z_beir + alt_t
    G = []
    # pés e discos aos pares
    npar = max(2, int(round(2 * lb / 1.7)) + 1)
    for s in np.linspace(-lb + 0.3, lb - 0.3, npar):
        for d in (-wb + 0.18, wb - 0.18):
            p = f.xy(s, d)
            zc = float(cota(*p))
            # pé, disco e soleira são cascas fechadas metidas 1–2 cm umas nas outras (sem união: metade dos triângulos)
            for q in (tronco((*p, zc - 0.4), (*p, z_mesa - 0.14), 0.20, 0.125, 12), tronco((*p, z_mesa - 0.16), (*p, z_mesa + 0.015), 0.40, 0.42, 12)):
                juntar(m, q, "granito_esp")
    G.append(bloco(f, -lb - 0.08, lb + 0.08, -wb - 0.08, wb + 0.08, z_sol - 0.2, z_sol))
    # corpo com as empenas: um pentágono extrudido
    z_e = cume - wb * inc + 0.02
    corpo = mu.casco([(*f.xy(s, d), z) for s in (-lb, lb) for d, z in ((-wb, z_sol - 0.05), (wb, z_sol - 0.05), (wb, z_e), (-wb, z_e), (0.0, cume + 0.02))])
    cortes = []
    z0, z1 = z_sol + 0.10, z_beir - 0.20
    PF = 0.09                                                # recuo das frestas
    ripas = i % 4 == 1
    for lado in (-1, 1):
        d_f = lado * wb
        ext, den = d_f + lado * 0.05, d_f - lado * PF
        if ripas:
            nv = max(2, int(round((2 * lb - 0.3) / 1.05)))
            passo = (2 * lb - 0.24) / nv
            for k in range(nv):
                a_ = -lb + 0.12 + passo * k + 0.11
                b_ = a_ + passo - 0.22
                cortes.append(bloco(f, a_, b_, *sorted((ext, d_f - lado * 0.07)), z0 + 0.03, z1))
        else:
            nv = max(6, int(round((2 * lb - 0.5) / 0.26)))
            passo = (2 * lb - 0.5) / nv
            for k in range(nv):
                if k % 9 == 8:
                    continue                                  # montante cheio entre lajes do corpo (foto 138)
                sc = -lb + 0.25 + passo * (k + 0.5)
                h = 0.055
                pts = [(sc - h, z0), (sc + h, z0), (sc + h, z1 - 0.14), (sc, z1), (sc - h, z1 - 0.14)]
                cortes.append(mu.casco([(*f.xy(s, d), z) for s, z in pts for d in (ext, den)]))
    # porta em arco recuada 6 cm numa empena
    porta = 1 if i % 2 else -1
    fe = Plano(f.xy(porta * lb, 0), (f.n if porta > 0 else -f.n), n=t * porta)
    wd = min(0.62, 2 * wb - 0.45)
    zb_, zt_ = z_sol + 0.08, min(z_beir - 0.12, z_sol + 1.23)
    cont = contorno_vao(0.0, wd, zb_, zt_, True, 8)
    cortes.append(mu.casco([fe.p(s_, d, z_) for s_, z_ in cont for d in (0.05, -0.06)]))
    G.append(corpo - mu.uniao(cortes))
    rec = 0.07 if ripas else PF

    def mat_corpo(cen, nr):
        """O fundo das frestas, das tábuas e da porta são faces do próprio corpo (nada pousado à frente)."""
        q = cen[:, :2] - c
        s_, d_ = q @ t, q @ f.n
        z_ = cen[:, 2]
        k_ = np.full(len(cen), m.i("granito_esp"))
        lado_ = (np.abs(np.abs(d_) - (wb - rec)) < 0.004) & (np.abs(nr[:, :2] @ f.n) > 0.95) & (z_ > z0 - 0.02) & (z_ < z1 + 0.02) & (np.abs(s_) < lb - 0.1)
        k_[lado_] = m.i("grade_esp" if ripas else "fresta_esp")
        k_[(np.abs(s_ * porta - (lb - 0.06)) < 0.004) & (np.abs(nr[:, :2] @ t) > 0.95) & (z_ > zb_ - 0.02) & (z_ < zt_ + 0.02)] = m.i("madeira_esp")
        return k_
    # cumeeira, cruz num topo e cruz mais baixa ou pináculo no outro, sobre um pedestal de duas peças (foto 138)
    esp = 0.09
    zc_ = cume + esp + 0.02
    ot = 0.15
    for lado_, cruz in ((porta, True), (-porta, i % 3 != 0)):
        sc_ = lado_ * (lb + ot - 0.16)
        G.append(tronco((*f.xy(sc_, 0), cume - 0.05), (*f.xy(sc_, 0), zc_ + 0.12), 0.13, 0.10, 8))
        G.append(tronco((*f.xy(sc_, 0), zc_ + 0.09), (*f.xy(sc_, 0), zc_ + 0.17), 0.11, 0.17, 8))
        if cruz:
            hc = 0.62 if lado_ == porta else 0.46
            G.append(bloco(f, sc_ - 0.045, sc_ + 0.045, -0.05, 0.05, zc_ + 0.12, zc_ + 0.17 + hc))
            G.append(bloco(f, sc_ - 0.043, sc_ + 0.043, -0.17, 0.17, zc_ + 0.17 + hc * 0.58, zc_ + 0.17 + hc * 0.58 + 0.10))
        else:
            G.append(tronco((*f.xy(sc_, 0), zc_ + 0.12), (*f.xy(sc_, 0), zc_ + 0.48), 0.10, 0.02, 8))
    juntar(m, G, mat_corpo)
    # telhado: lajes de granito em cada água, encostadas, de cota e saliência desencontradas; mata-juntas nas uniões
    nl = max(3, int(round(2 * (lb + ot) / 1.05)))
    cs = np.linspace(-lb - ot, lb + ot, nl + 1)
    cs[1:-1] += rr.uniform(-0.12, 0.12, nl - 1)
    lajes = []
    for lado in (-1, 1):
        for k in range(nl):
            db = lado * (wb + 0.3 + rr.uniform(-0.03, 0.05))
            dz = rr.uniform(0.0, 0.025)
            z_a, z_b = cume + dz, cume - abs(db) * inc + dz
            dc = -lado * 0.03
            pts = [(*f.xy(s, d), z) for s in (cs[k] - 0.006, cs[k + 1] + 0.006)
                   for d, z in ((dc, z_a), (dc, z_a + esp), (db, z_b), (db, z_b + esp))]
            lajes.append(mu.casco(pts))
        for k in range(1, nl):                                # mata-junta: laje estreita por cima da união
            if rr.random() < 0.75:
                db = lado * (wb + 0.26)
                pts = [(*f.xy(s, d), z) for s in (cs[k] - 0.13, cs[k] + 0.13)
                       for d, z in ((0.0, cume + 0.03), (0.0, cume + esp + 0.075), (db, cume - abs(db) * inc + 0.03), (db, cume - abs(db) * inc + esp + 0.07))]
                lajes.append(mu.casco(pts))
    lajes.append(mu.casco([(*f.xy(s, d), z) for s in (-lb - ot, lb + ot) for d, z in ((-0.14, cume + 0.02), (0.14, cume + 0.02), (0.0, cume + esp + 0.05))]))
    juntar(m, lajes, "lajes_esp")
    return {"c": [round(float(c[0]), 2), round(float(c[1]), 2)], "L": round(L, 2), "W": round(Wt, 2),
            "az": round(float(e["az"]), 1), "cume": round(cume, 2), "fonte": e["fonte"], "ventilacao": "tábuas" if ripas else "frestas"}


def uv_espigueiros(ob, lst, metros=1.5):
    """UV em metros no referencial de cada espigueiro (s ao longo, d de través, z): cada face projeta-se no plano do
    corpo mais parecido com ela, por isso as agulhas que a subtração das frestas deixa não torcem a pedra."""
    me = ob.data
    n_l = len(me.loops)
    cen = np.empty(len(me.polygons) * 3)
    me.polygons.foreach_get("center", cen)
    cen = cen.reshape(-1, 3)[:, None, :2] - np.array([e["c"] for e in lst])[None]
    az0 = np.radians([e["az"] for e in lst])
    s0 = np.abs(cen[..., 0] * np.sin(az0) + cen[..., 1] * np.cos(az0)) / np.array([e["L"] for e in lst])
    d0 = np.abs(-cen[..., 0] * np.cos(az0) + cen[..., 1] * np.sin(az0)) / np.array([e["W"] for e in lst])
    dono = np.argmin(np.maximum(s0, d0), 1)               # o espigueiro a que cada face pertence
    co, vi = np.empty(len(me.vertices) * 3), np.empty(n_l, int)
    me.vertices.foreach_get("co", co)
    me.loops.foreach_get("vertex_index", vi)
    lt = np.empty(len(dono), int)
    me.polygons.foreach_get("loop_total", lt)
    nr = np.empty(len(dono) * 3)
    me.polygons.foreach_get("normal", nr)
    nr = nr.reshape(-1, 3)
    p = co.reshape(-1, 3)[vi]
    d_ = np.repeat(dono, lt)
    az = np.radians([e["az"] for e in lst])[d_]
    c = np.array([e["c"] for e in lst])[d_]
    t = np.stack([np.sin(az), np.cos(az)], 1)
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    q = p[:, :2] - c
    s, d, z = (q * t).sum(1), (q * n).sum(1), p[:, 2]
    N = np.repeat(nr, lt, axis=0)
    a = np.abs(np.stack([(N[:, :2] * t).sum(1), (N[:, :2] * n).sum(1), N[:, 2] * 0.9], 1))
    k = np.argmax(a, 1)
    fase = d_ * 0.73                                       # cada espigueiro com a sua zona da textura
    u = np.where(k == 0, d, s) + fase
    v = np.where(k == 2, d, z)
    me.uv_layers[0].data.foreach_set("uv", (np.stack([u, v], 1) / metros).astype(np.float32).ravel())


def espigueiros():
    lst = lista_espigueiros()
    m = Malha(["granito_esp", "grade_esp", "lajes_esp", "madeira_esp", "fresta_esp"])
    out = [espigueiro(m, e, i) for i, e in enumerate(lst)]
    ob = m.objeto("espigueiros", "espigueiros", GRUPOS["Espigueiros"], uv=1.5, vcor=patine_esp, recalc=False)
    uv_espigueiros(ob, out)
    print("espigueiros", len(out), "(OSM", sum(1 for e in out if e["fonte"] == "OSM"), ")")
    MEDIDAS["espigueiros"] = {"total": len(out), "osm": sum(1 for e in out if e["fonte"] == "OSM"),
                              "de_frestas": sum(1 for e in out if e["ventilacao"] == "frestas"), "lista": out}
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
    "rocha": {"cor": (0.55, 0.53, 0.49), "metros": 6.0},   # a imagem vem de pedra.penedo (volta 7)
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


TERREIRO_V11 = ([(-80.0, -73.0), (-65.0, -66.0)], 6.0)   # eixo e meia largura (m) do chão dourado da foto V11


def eira_seca(n):
    """0–1 por píxel da textura do solo (linha 0 = sul): 1 na eira dos espigueiros, dourada e seca (foto 250, V11), a cair
    em 12 m para a encosta verde do castelo (fotos 079 e 018)."""
    from chao import EIRA
    m = 256
    c = (np.arange(m) + 0.5) / m * 2 * BASE_R
    X, Y = np.meshgrid(c + BASE_C[0] - BASE_R, c + BASE_C[1] - BASE_R)
    d = shapely.distance(EIRA.intersection(shapely.box(-200, -200, 200, -56)), shapely.points(X, Y))
    w = np.clip(1 - d / 12.0, 0, 1).astype(np.float32)
    return np.asarray(Image.fromarray(w, mode="F").resize((n, n), Image.BICUBIC), np.float32)


def encosta_verde(n):
    """(encosta, natural) por píxel da textura do solo (linha 0 = sul), para tl.solo_classes (volta 5, G21): 1 na encosta
    verde, 0 na eira e no terreiro dourado da V10, com 3 m de passagem irregular; e onde há solo natural (erva e mato)."""
    from chao import EIRA
    m = 1024
    c = (np.arange(m) + 0.5) / m * 2 * BASE_R
    X, Y = np.meshgrid(c + BASE_C[0] - BASE_R, c + BASE_C[1] - BASE_R)
    P = shapely.points(X, Y)
    seca = shapely.union_all([EIRA, shapely.Point(-9.0, -113.5).buffer(7.5)])
    d = shapely.distance(seca, P).astype(np.float32)
    w = np.clip((d + 6.0 * (tl._ruido(m, m / (2 * BASE_R), 5.0, 401, 3) - 0.5) - 0.8) / 2.0, 0, 1) * (d > 0)
    ch = json.loads((AQUI / "dados" / "chao.json").read_text())["classes"]
    nat = shapely.union_all([shapely.make_valid(shapely.geometry.shape(ch[k])) for k in ("erva", "mato") if k in ch])
    shapely.prepare(nat)
    g = Image.fromarray(shapely.contains(nat, P).astype(np.uint8)).resize((n, n), Image.NEAREST)
    return np.asarray(Image.fromarray(w, mode="F").resize((n, n), Image.BILINEAR), np.float32), np.asarray(g) > 0


def erva_da_eira(n):
    """0–1 por píxel da textura do solo (linha 0 = sul), para tl.solo_classes (volta 6): 1 onde a eira tem erva, 0 nos dois
    terreiros dourados que as fotos mostram de perto: o da V10 (o disco de encosta_verde) e o da V11 (o chão à frente da
    câmara, de (-80; -73) para NE). Passagem irregular de c. 3 m, por fora dos terreiros."""
    m = 1024
    c = (np.arange(m) + 0.5) / m * 2 * BASE_R
    X, Y = np.meshgrid(c + BASE_C[0] - BASE_R, c + BASE_C[1] - BASE_R)
    v11 = shapely.LineString(TERREIRO_V11[0]).buffer(TERREIRO_V11[1])
    d = shapely.distance(shapely.union_all([v11, shapely.Point(-9.0, -113.5).buffer(7.5)]), shapely.points(X, Y)).astype(np.float32)
    w = np.clip((d + 5.0 * (tl._ruido(m, m / (2 * BASE_R), 4.0, 409, 3) - 0.5) - 0.6) / 1.5, 0, 1) * (d > 0)
    return np.asarray(Image.fromarray(w, mode="F").resize((n, n), Image.BILINEAR), np.float32)


def solo_junho(obs, nomes=("erva", "mato")):
    """kit.solo.solo_orto com a textura passada a junho e, nas encostas a mais de 40°, sem a ortofoto esticada:
    a UV de cima estica 1/cos do declive (1,3× a 40°, 2× a 60°). Essas faces (c. 3 % do solo natural: taludes
    das estradas a E e a NO, a encosta a SE do castelo) levam a erva fina do kit com UV ao longo da encosta e a cor
    média da ortofoto de junho à volta. Devolve medidas."""
    from kit import solo
    n_px = 4096                                             # 5,5 cm por píxel (volta 4; antes 11 cm, borrado de perto)
    t, x0, y0, L = solo.textura_solo_orto(AQUI, BASE_R, px=n_px, centro=BASE_C, copas_ficam=True)
    enc, nat = encosta_verde(n_px)
    t, _ = tl.solo_classes(t.astype(np.float32), n_px / L, eira_seca(n_px), encosta=enc, natural=nat,
                           erva_eira=erva_da_eira(n_px))
    mt_s = material("chao_solo", (1, 1, 1), 0.95, imagem("chao_solo", t), vcor=True)
    # pormenor de perto: mapa de normais de erva, 3 m por repetição, no segundo mapa UV ("Pormenor")
    nt = mt_s.node_tree
    uvn, tn, nm = nt.nodes.new("ShaderNodeUVMap"), nt.nodes.new("ShaderNodeTexImage"), nt.nodes.new("ShaderNodeNormalMap")
    uvn.uv_map = nm.uv_map = "Pormenor"
    tn.image = imagem("chao_solo_n", normais(tl.relevo_erva(), 5.0))
    tn.image.colorspace_settings.name = "Non-Color"
    nm.inputs["Strength"].default_value = 1.3
    nt.links.new(uvn.outputs["UV"], tn.inputs["Vector"])
    nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], nt.nodes["Principled BSDF"].inputs["Normal"])
    lin = t[::4, ::4] ** 2.2
    med = {}
    # encosta: erva fina do kit (média 1) com a cor média do solo de junho
    media = lin[(lin.mean(2) > 0.05) & (enc[::4, ::4] > 0.5)].mean(0)   # volta 5: a cor da encosta, sem a eira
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
        ingreme = nr[:, 2] < math.cos(math.radians(58))   # volta 4: a 40° viam-se triângulos de outra textura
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
        me.uv_layers.new(name="Pormenor").data.foreach_set("uv", (V[lv, :2] / 3.0).astype(np.float32).ravel())
        me.uv_layers.active_index = 0
        med[nome] = {"faces": int(nf), "encosta_40": int(ingreme.sum()),
                     "area_encosta_m2": round(float(sum(me.polygons[i].area for i in np.where(ingreme)[0])), 1)}
    med["cor_encosta"] = [round(c, 3) for c in cor_enc]
    med["textura"] = "ortofoto DGT 2025 limpa (kit.solo.textura_solo_orto) passada a classes nítidas de junho (texturas_lindoso.solo_classes)"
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


def contorno_irregular(g, amp):
    """Arredonda os cantos de uma classe do chão e desloca o contorno até ±amp m com ondas de 0,8 a 5 m."""
    out = []
    for p in shapely.get_parts(shapely.make_valid(g)):
        if p.geom_type != "Polygon":
            continue
        q = p.buffer(-0.35).buffer(0.8).buffer(-0.45)
        for q in shapely.get_parts(q):
            if q.geom_type != "Polygon" or q.area < 0.8:
                continue
            an = []
            for rg in [q.exterior] + list(q.interiors):
                c = np.array(shapely.segmentize(rg, 0.45).coords)[:-1]
                t_ = np.roll(c, -1, 0) - np.roll(c, 1, 0)
                t_ /= np.maximum(np.linalg.norm(t_, axis=1, keepdims=True), 1e-9)
                d = (fbm(c[:, 0] + 700, c[:, 1] + 700, 4.5, 61) - 0.5) * 1.4 + (fbm(c[:, 0] + 100, c[:, 1] + 300, 1.3, 62) - 0.5) * 1.1
                an.append(c + np.stack([t_[:, 1], -t_[:, 0]], 1) * np.clip(d * amp * 2, -amp, amp)[:, None])
            out.append(shapely.Polygon(an[0], [a for a in an[1:] if len(a) > 3]).buffer(0))
    return shapely.union_all(out)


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
    for k_, amp in (("saibro", 0.55), ("rocha", 0.35), ("terra", 0.18)):       # volta 4 (P1-6): sem ângulos retos
        if k_ in classes:
            novo = contorno_irregular(classes[k_], amp)
            dono = "relva" if k_ == "terra" else "erva"
            classes[dono] = classes.get(dono, shapely.Polygon()).union(classes[k_].difference(novo))
            classes[k_] = novo
    classes = solo.alisar(classes, DISCO, ordem=ordem)
    Z, extra = solo.relevo_rocha(xs, ys, Z, classes.get("rocha"), exagero=1.5, rugosidade=0.16)
    Z = chao.aplanar(xs, Z, [classes.get(n) for n in ("asfalto", "betao", "calcada", "lajeado")], sigma=1.2, ys=ys)
    pecas = chao.malhas_adaptativas(classes, xs, ys, Z, DISCO, pontos_extra=extra)
    global CLASSES_CHAO
    CLASSES_CHAO = classes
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
    m = Malha(["base", "base_rocha"])
    zb = float(Z.min()) - 1.5
    anel = np.array(shapely.segmentize(DISCO.exterior, 1.0).coords)[:-1]
    za = zi(np.stack([anel[:, 1], anel[:, 0]], 1))
    borda = [(float(a[0]), float(a[1]), float(z)) for a, z in zip(anel, za)]
    if not DISCO.exterior.is_ccw:
        borda = borda[::-1]
    # volta 4 (P2-8): 4 m de estratos que seguem o terreno (terra, saibro, blocos, rocha alterada) e rocha por baixo
    nb = len(borda)
    voltas = max(1, round(2 * math.pi * BASE_R / 24.0))
    UVB = []
    for i, (a, b) in enumerate(zip(borda, borda[1:] + borda[:1])):
        ua, ub = i / nb * voltas, (i + 1) / nb * voltas
        ea, eb = max(a[2] - 4.0, zb + 0.2), max(b[2] - 4.0, zb + 0.2)
        m.face([(a[0], a[1], ea), (b[0], b[1], eb), b, a], 0)
        UVB += [(ua, 1 - (a[2] - ea) / 4.0), (ub, 1 - (b[2] - eb) / 4.0), (ub, 1.0), (ua, 1.0)]
        m.face([(a[0], a[1], zb), (b[0], b[1], zb), (b[0], b[1], eb), (a[0], a[1], ea)], 1)
        UVB += [(ua * 3, zb / 8), (ub * 3, zb / 8), (ub * 3, eb / 8), (ua * 3, ea / 8)]
    m.face([(a[0], a[1], zb) for a in borda[::-1]], 1)
    UVB += [(a[0] / 8, a[1] / 8) for a in borda[::-1]]
    ob = m.objeto("Base", None, GRUPOS["Terreno"], uv=None, recalc=False)
    if not ob.data.uv_layers:
        ob.data.uv_layers.new(name="UVMap")
    ob.data.uv_layers[0].data.foreach_set("uv", np.array(UVB, np.float32).ravel())
    construir_terreno.zi = zi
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


def ramos_copa(la, lb, mon):
    """Ramos de folhas em cartão à superfície das copas (P2-9): partem a silhueta de poliedro. Só a mais de 0,9 m da obra."""
    fo = Folhagem(37)
    r = fo.r
    longe = mon.buffer(0.9)
    shapely.prepare(longe)
    tot = 0
    for lista, pref, cor in ((la, "arvores_copa", (0.80, 0.86, 0.80)), (lb, "arvores_castanheiros_copa", (1.0, 1.0, 0.95))):
        for a in lista:
            if a["tipo"] != "folhosa":
                continue
            for _ in range(int(np.clip(14 * a["raio"] ** 1.3, 18, 90))):
                d = r.normal(0, 1, 3)
                d[2] = abs(d[2]) * 0.9 - 0.25
                d = unit(d)
                c = np.array([a["x"], a["y"], float(cota(a["x"], a["y"])) + a["h"] * 0.66])
                h = fo.raio(c + d * (a["raio"] * 1.6 + a["h"] * 0.5), -d, 60.0, (pref,))
                if h is None or longe.contains(shapely.Point(*h[0][:2])) or np.hypot(h[0][0] - a["x"], h[0][1] - a["y"]) > a["raio"] * 1.1:
                    continue
                if any(fo.raio(h[0] + np.array([a_, b_, -0.3]), (0, 0, -1.0), 60.0, ('envolvente', 'espigueiros')) is not None
                       for a_ in (-0.5, 0.5) for b_ in (-0.5, 0.5)):
                    continue                                  # nada de ramos por cima dos telhados
                q = (r.integers(2) * 0.5, r.integers(2) * 0.5)
                fo.cartao(h[0], h[1], r.uniform(0.55, 0.95) * (0.7 + 0.12 * a["raio"]), afastar=(-0.08, 0.02), inclinar=1.0, tom=r.uniform(0.75, 1.1), u=(*q, 0.5))
                fo.C[-4:] = [x * np.array(cor) for x in fo.C[-4:]]
                tot += 1
    fo.objeto("arvores_ramos", "folhas_arvore", GRUPOS["Vegetacao"])
    return tot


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
    # volta 4 (P2-9): três espécies: carvalho, castanheiro (copa mais larga e clara) e pinheiro (as copas estreitas)
    rr = np.random.default_rng(64)
    grupo = {"carvalho": [], "castanheiro": []}
    for a in lista:
        cast = arvores.tipo_pela_forma(a["h"], a["raio"]) == "folhosa" and rr.random() < 0.4
        if cast:
            a = {**a, "raio": a["raio"] * 1.08, "tipo": "folhosa"}
        grupo["castanheiro" if cast else "carvalho"].append(a)
    res = arvores.plantar(grupo["carvalho"], obra=obra, pai=GRUPOS["Vegetacao"], nome="arvores", semente=12,
                          cores={"folhosa": (0.33, 0.41, 0.20), "conifera": (0.25, 0.34, 0.20)})
    mt = MATS.pop("arvore_copa_folhosa")
    mt.name = "arvore_copa_carvalho"
    r2 = arvores.plantar(grupo["castanheiro"], obra=obra, pai=GRUPOS["Vegetacao"], nome="arvores_castanheiros", semente=13,
                         cores={"folhosa": (0.43, 0.49, 0.23)}, tronco_frac=0.33)
    MATS["arvore_copa_folhosa"].name = "arvore_copa_castanheiro"
    for k_ in ("plantadas", "retiradas", "triangulos"):
        res[k_] += r2[k_]
    res["encolhidas"] = r2["encolhidas"]
    res["ramos_em_cartao"] = ramos_copa(res["lista"], r2["lista"], mon)
    print("árvores", res["plantadas"], "retiradas", res["retiradas"], "encolhidas", res["encolhidas"])
    MEDIDAS["arvores"] = {"plantadas": res["plantadas"], "retiradas": res["retiradas"], "encolhidas": res["encolhidas"],
                          "triangulos": res["triangulos"], "ramos_em_cartao": res["ramos_em_cartao"],
                          "especies": {"carvalhos_e_pinheiros": len(res["lista"]), "castanheiros": len(r2["lista"])}}


def penedo(m, c, rx, ry, h, az=0.0, semente=1, sub=3, mat="penedo", fundo=0.45, fendas=1):
    """Penedo de granito em volume (P1-6; fotos 079, 138, 250): domo arredondado de meias larguras rx × ry e altura h acima
    do chão, semienterrado e deitado com a encosta, com bossas e fendas abertas. Malha fechada."""
    r = np.random.default_rng(semente)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1.0)
    V = np.array([v.co[:] for v in bm.verts])
    F_ = [[v.index for v in f.verts] for f in bm.faces]
    bm.free()
    V = np.sign(V) * np.abs(V) ** 0.80                      # mais cheio que um elipsoide
    g = np.ones(len(V))
    for _ in range(14):
        w = r.normal(0, 1, 3)
        k_ = r.uniform(1.6, 7.0)
        g += 0.16 / k_ * np.sin(V @ (w * k_ / np.linalg.norm(w)) + r.uniform(0, 6.3))
    for _ in range(5):                                      # planos de fratura: cortam a barriga e dão arestas
        w = r.normal(0, 1, 3)
        w /= np.linalg.norm(w)
        lim = r.uniform(0.72, 0.95)
        p_ = (V * g[:, None]) @ w
        g = np.where(p_ > lim, g * (lim + 0.15 * (p_ - lim)) / np.maximum(p_, 1e-6), g)
    for _ in range(fendas):                                 # fenda: sulco ao longo de um plano quase a prumo
        a_ = r.uniform(0, math.pi)
        d = V[:, 0] * math.cos(a_) + V[:, 1] * math.sin(a_) + 0.10 * V[:, 2] + 0.05 * np.sin(5 * V[:, 0] + a_) - r.uniform(-0.35, 0.35)
        g -= 0.12 * np.exp(-(d / (0.10 if sub > 3 else 0.16)) ** 2)
    V = V * g[:, None]
    eq = np.linalg.norm(V[:, :2], axis=1)                   # da cinta para baixo alarga (saia enterrada): nunca se vê por baixo
    ang = np.arctan2(V[:, 1], V[:, 0])
    cinta = np.abs(V[:, 2]) < 0.25
    raio_c = np.array([eq[cinta & (np.abs((ang - a_ + math.pi) % (2 * math.pi) - math.pi) < 0.35)].max(initial=0.5) for a_ in ang])
    baixo = np.clip((0.12 - V[:, 2]) / 0.25, 0, 1)
    pol_ = np.clip(eq / 0.25, 0, 1)                         # o polo de baixo fica no sítio
    novo_r = np.maximum(eq, raio_c * 1.06 * pol_)
    V[:, :2] *= (1 + baixo * (novo_r / np.maximum(eq, 1e-6) - 1))[:, None]
    ca, sa = math.cos(math.radians(az)), math.sin(math.radians(az))
    x, y = V[:, 0] * rx, V[:, 1] * ry
    P = np.stack([c[0] + x * ca - y * sa, c[1] + x * sa + y * ca], 1)
    zt = np.array([cota(*c), cota(c[0] + 0.8 * rx * ca, c[1] + 0.8 * rx * sa), cota(c[0] - 0.8 * rx * ca, c[1] - 0.8 * rx * sa),
                   cota(c[0] - 0.8 * ry * sa, c[1] + 0.8 * ry * ca), cota(c[0] + 0.8 * ry * sa, c[1] - 0.8 * ry * ca)], float)
    gx, gy = (zt[1] - zt[2]) / (1.6 * rx), (zt[3] - zt[4]) / (1.6 * ry)
    chao_ = zt.mean() + gx * x + gy * y - 0.04 - 0.06 * h
    Z_ = np.where(V[:, 2] > 0, V[:, 2] * h, V[:, 2] * fundo) + chao_
    # a saia desce até ao chão verdadeiro em cada ponto (numa quebra da encosta via-se a barriga do penedo)
    zc = cota(P[:, 0], P[:, 1])
    w = np.clip((0.25 - V[:, 2]) / 0.3, 0, 1)
    Z_ = np.where(w > 0, Z_ * (1 - w) + np.minimum(Z_, zc + V[:, 2] * fundo - 0.12) * w, Z_)
    b = len(m.v)
    P, Z_ = np.round(P, 3), np.round(Z_, 3)
    m.v.extend([(float(p[0]), float(p[1]), float(z)) for p, z in zip(P, Z_)])
    m.f.extend([[b + i for i in f] for f in F_])
    m.m.extend([m.i(mat)] * len(F_))


# penedos das fotografias, por raio a partir do píxel (V09 ← foto 079, V10 ← 138, V11 ← 250): centro, meias larguras,
# altura, azimute
PENEDOS_FOTO = [((17.9, -58.9), 0.95, 0.75, 0.50, 25), ((16.9, -60.9), 0.9, 0.6, 0.35, 20), 
                ((-7.9, -115.0), 2.2, 1.15, 0.75, -48), ((-4.3, -117.6), 1.35, 0.8, 0.5, -70), ((-10.2, -109.4), 0.5, 0.35, 0.25, 10),
                ((-68.2, -73.7), 0.75, 0.5, 0.45, -85), ((-58.7, -62.6), 2.4, 1.1, 0.40, 40), ((-70.0, -69.1), 0.4, 0.3, 0.18, 0)]


def penedos(classes, evitar):
    """Os penedos das fotografias e, em cada mancha de rocha da encosta e da eira que a ortofoto mostra, um domo de
    granito a sair da laje (volta 4, P1-6): a rocha deixa de ser uma bolacha pousada na erva."""
    m = Malha(["penedo"])
    lst = []
    for i, (c, rx, ry, h, az) in enumerate(PENEDOS_FOTO):
        penedo(m, c, rx, ry, h, az, 500 + i, 4 if rx > 0.8 else 3, fendas=2 if rx > 1 else 1)
        lst.append(shapely.Point(c).buffer(rx))
    r = np.random.default_rng(808)
    partes = sorted((p for p in shapely.get_parts(classes.get("rocha", shapely.Polygon())) if p.area > 5.0), key=lambda p: -p.area)
    n = 0
    for p in partes:
        for _ in range(1 + int(p.area > 40) + int(p.area > 120)):
            dentro = p.buffer(-0.5)
            if dentro.is_empty:
                continue
            for _t in range(30):
                b = dentro.bounds
                q = shapely.Point(r.uniform(b[0], b[2]), r.uniform(b[1], b[3]))
                if not dentro.contains(q):
                    continue
                rx = min(r.uniform(0.7, 1.9), 0.42 * math.sqrt(p.area))
                pg = q.buffer(rx * 1.05)
                if evitar.distance(pg) < 0.35 or any(pg.distance(o) < 0.8 for o in lst):
                    continue
                ob = p.minimum_rotated_rectangle.exterior.coords
                lados = [(ob[k + 1][0] - ob[k][0], ob[k + 1][1] - ob[k][1]) for k in range(2)]
                l_ = max(lados, key=lambda v: math.hypot(*v))
                penedo(m, (q.x, q.y), rx, rx * r.uniform(0.5, 0.8), rx * r.uniform(0.28, 0.42), math.degrees(math.atan2(l_[1], l_[0])) + r.normal(0, 12),
                       900 + n, 3, fendas=1)
                lst.append(pg)
                n += 1
                break
        if n >= 26:
            break
    ob = m.objeto("Rochedos", "terreno", GRUPOS["Terreno"], uv=1.0, vcor=patine_penedo, recalc=False, liso=True)
    MEDIDAS["penedos"] = {"das_fotografias": len(PENEDOS_FOTO), "nas_manchas_de_rocha": n, "triangulos": len(m.f)}
    print("penedos", MEDIDAS["penedos"])
    return shapely.union_all(lst), ob


def remendos_enterrados(zi):
    """Nos muros, as manchas de outro material que ficam todas debaixo do chão (topo de muro que o terreno cobre, pontas de
    alvenaria) tomam o material do pano: não há peças de material soltas enterradas."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = 0
    for nome in ("cerca_medieval", "muralha_abaluartada"):
        me = bpy.data.objects[nome].data
        nf = len(me.polygons)
        co, vi, mi = np.empty(len(me.vertices) * 3), np.empty(nf * 3, int), np.empty(nf, int)
        me.vertices.foreach_get("co", co)
        me.loops.foreach_get("vertex_index", vi)
        me.polygons.foreach_get("material_index", mi)
        co, F_ = co.reshape(-1, 3), vi.reshape(-1, 3)
        E = np.sort(np.vstack([F_[:, [0, 1]], F_[:, [1, 2]], F_[:, [2, 0]]]), 1)
        fa = np.tile(np.arange(nf), 3)
        o = np.lexsort((E[:, 1], E[:, 0]))
        E, fa = E[o], fa[o]
        ig = np.nonzero((E[1:] == E[:-1]).all(1))[0]
        a, b = fa[ig], fa[ig + 1]
        k = mi[a] == mi[b]
        _, c = connected_components(coo_matrix((np.ones(k.sum()), (a[k], b[k])), shape=(nf, nf)), directed=False)
        z = zi(co[:, [1, 0]])
        alto = np.maximum.reduceat((co[F_, 2] - z[F_]).max(1)[np.argsort(c, kind="stable")], np.concatenate([[0], np.cumsum(np.bincount(c))[:-1]]))
        T = co[F_]
        area = np.bincount(c, weights=0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1))
        # e as tiras de alvenaria com menos de 0,6 m² soltas no meio da cantaria da cerca
        sel = ((alto[c] < 0.12) & (mi != 0)) | ((area[c] < 0.6) & (mi == 1) & (nome == "cerca_medieval"))
        mi[sel] = 0
        n += int(sel.sum())
        me.polygons.foreach_set("material_index", mi.astype(np.int32))
        me.update()
    print("remendos enterrados:", n, "faces")


def patine_penedo(co):
    """Penedos: mais escuros e com terra ao pé, mais claros no alto (líquen)."""
    x, y, z = co[:, 0], co[:, 1], co[:, 2]
    h = z - cota(x, y)
    v = 0.74 + 0.26 * np.clip(h / 0.35, 0, 1)
    return np.clip(np.stack([v, v * 0.985, v * 0.95], 1), 0, 1)


def normais_para_cima(nome):
    """Cartões de erva com as normais a prumo: apanham a mesma luz do chão onde estão (senão liam-se como manchas pretas)."""
    me = bpy.data.objects[nome].data
    me.normals_split_custom_set_from_vertices([(0.0, 0.0, 1.0)] * len(me.vertices))


def tufos(classes, pen, evitar):
    """Vegetação rasteira em cartões cruzados, de pé no chão (P1-6, fotos 079 e 250): fetos e mato ao pé dos muros de fora e
    na encosta, erva alta à volta dos penedos e erva seca na eira. Só na zona natural (erva e mato), a mais de 0,45 m da obra."""
    fo = Folhagem(23)
    r = fo.r
    natural = shapely.union_all([g for k, g in classes.items() if k in ("erva", "mato")]).buffer(-0.3)
    shapely.prepare(natural)
    evitar = evitar.buffer(0.45)
    shapely.prepare(evitar)
    LIN = {"erva": (0.0, 0.5), "seca": (0.5, 0.5), "feto": (0.0, 0.0), "mato": (0.5, 0.0)}   # quadros (v para cima)
    n = collections.Counter()

    def tufo(x0, y0, tipo, larg, alt):
        x, y = x0, y0
        if evitar.contains(shapely.Point(x, y)) or not natural.contains(shapely.Point(x, y)):
            return
        h = fo.raio((x, y, 520.0), (0, 0, -1.0), 120.0, ("Chao_",))
        if h is None or any(fo.raio((x + a * larg * 0.6, y + b * larg * 0.6, 520.0), (0, 0, -1.0), 120.0, ("Chao_",)) is None
                            for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1))):
            return                                             # algum canto por baixo ou dentro da obra (pé do talude)
        z = h[0][2] - 0.04
        a0 = r.uniform(0, math.pi)
        tom = r.uniform(0.75, 1.0)
        u0, v0 = LIN[tipo]
        for k in range(4):                                  # dois cartões cruzados, cada um com frente e verso a 5 mm
            a_ = a0 + k * math.pi / 2
            d = np.array([math.cos(a_), math.sin(a_)]) * larg / 2
            x, y = x0 + 0.0025 * math.sin(a_), y0 - 0.0025 * math.cos(a_)
            fo.V += [np.array([x - d[0], y - d[1], z]), np.array([x + d[0], y + d[1], z]), np.array([x + d[0], y + d[1], z + alt]), np.array([x - d[0], y - d[1], z + alt])]
            fo.U += [(u0, v0), (u0 + 0.5, v0), (u0 + 0.5, v0 + 0.5), (u0, v0 + 0.5)]
            fo.C += [np.full(3, 0.70 * tom)] * 2 + [np.full(3, tom)] * 2
        n[tipo] += 1
    # ao pé dos muros de fora, do lado sul e nascente (foto 079: fetos e silvas encostados ao soco)
    pe = shapely.Polygon(POL_MUROS.buffer(1.1).exterior if POL_MUROS.buffer(1.1).geom_type == "Polygon" else max(shapely.get_parts(POL_MUROS.buffer(1.1)), key=lambda g: g.area).exterior).exterior
    for _ in range(420):
        p = pe.interpolate(r.uniform(0, pe.length))
        x, y = p.x + r.normal(0, 0.35), p.y + r.normal(0, 0.35)
        if y > -4 and r.random() < 0.6:
            continue
        t = "feto" if r.random() < 0.55 else ("mato" if r.random() < 0.4 else "erva")
        e = r.uniform(0.7, 1.25)
        tufo(x, y, t, e, e * 0.8)
    # encosta sul e sueste: manchas (o mesmo ruído decide onde o mato se junta)
    from chao import ENCOSTA_S
    b = ENCOSTA_S.bounds
    for _ in range(2600):
        x, y = r.uniform(b[0], b[2]), r.uniform(b[1], b[3])
        if not ENCOSTA_S.contains(shapely.Point(x, y)):
            continue
        f_ = float(fbm(np.array([x + 400.0]), np.array([y + 400.0]), 6.0, 19)[0])
        if f_ < 0.52:
            continue
        t = "feto" if f_ > 0.60 else ("mato" if r.random() < 0.35 else ("erva" if r.random() < 0.6 else "seca"))
        e = r.uniform(0.45, 0.95)
        tufo(x, y, t, e, e * (0.8 if t != "seca" else 0.6))
    # à volta dos penedos
    for g in shapely.get_parts(pen):
        an = g.buffer(0.12).exterior
        for _ in range(int(3 + an.length * 0.9)):
            p = an.interpolate(r.uniform(0, an.length))
            e = r.uniform(0.3, 0.6)
            tufo(p.x, p.y, "seca" if p.y < -62 and r.random() < 0.7 else ("erva" if r.random() < 0.7 else "feto"), e, e * 0.7)
    # eira: erva seca rala
    from chao import EIRA
    b = EIRA.bounds
    for _ in range(900):
        x, y = r.uniform(b[0], b[2]), r.uniform(b[1], b[3])
        if EIRA.contains(shapely.Point(x, y)) and float(fbm(np.array([x + 90.0]), np.array([y + 90.0]), 5.0, 29)[0]) > 0.5:
            e = r.uniform(0.25, 0.5)
            tufo(x, y, "seca" if r.random() < 0.75 else "erva", e, e * 0.6)
    ob = fo.objeto("terreno_tufos", "tufos", GRUPOS["Terreno"])
    normais_para_cima("terreno_tufos")
    # mato e erva nos topos da muralha abaluartada (P2-7; fotos 079, 094, 184): assentes na pedra por raio
    ft = Folhagem(29)
    b = POL_MUROS.bounds
    k = 0
    while k < 260:
        x, y = r.uniform(b[0], b[2]), r.uniform(b[1], b[3])
        if POL_MEDIEVAL.distance(shapely.Point(x, y)) < 0.4 or not POL_MUROS.buffer(-0.12).contains(shapely.Point(x, y)):
            continue
        k += 1
        h = ft.raio((x, y, 520.0), (0, 0, -1.0), 120.0)
        if h is None or h[1][2] < 0.95 or any(np.hypot(x - q[0], y - q[1]) < 2.2 for q, _f, _t, _z in BOCAS):
            continue
        fo = ft
        larg = r.uniform(0.22, 0.45)
        tipo = ("erva", "seca", "feto")[int(r.integers(3))]
        for j in range(4):
            a_ = x + j * math.pi / 2
            d = np.array([math.cos(a_), math.sin(a_)]) * larg / 2
            xx, yy, z, alt = x + 0.0025 * math.sin(a_), y - 0.0025 * math.cos(a_), h[0][2] - 0.02, larg * 0.75
            u0, v0 = LIN[tipo]
            ft.V += [np.array([xx - d[0], yy - d[1], z]), np.array([xx + d[0], yy + d[1], z]), np.array([xx + d[0], yy + d[1], z + alt]), np.array([xx - d[0], yy - d[1], z + alt])]
            ft.U += [(u0, v0), (u0 + 0.5, v0), (u0 + 0.5, v0 + 0.5), (u0, v0 + 0.5)]
            ft.C += [np.full(3, 0.7)] * 2 + [np.full(3, 0.95)] * 2
        n["topos"] += 1
    ft.objeto("mato_topos", "tufos", GRUPOS["Muralhas"])
    normais_para_cima("mato_topos")
    MEDIDAS["tufos"] = dict(n)
    print("tufos", dict(n), ob)


def pedras_patio():
    """Pátio (G12, foto 091 e V04; volta 2, lista 6 e L12): em vez de manchas redondas de rocha no chão, 3
    afloramentos de granito de contorno irregular nos sítios onde o MDT tem relevo local e a ortofoto 2025 pedra
    (os mesmos da classe rocha da volta 1, que o chao.py deixou de pôr no pátio), em domo baixo de 0,3–0,6 m, e 10
    lajes soltas de 0,6–1,5 m, achatadas e um pouco inclinadas com o chão, longe da torre, do museu e dos muros."""
    rr = np.random.default_rng(2112)
    mt = Malha(["penedo_patio", "laje_patio"])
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
    for c, r, h in afl:                                     # volta 4: domos com bossas e fendas (penedo)
        if not livre.buffer(0.3).contains(shapely.Point(c).buffer(r * 0.8)):
            continue
        penedo(mt, c, r, r * 0.62, h * 0.62, rr.uniform(0, 180), 700 + n_afl, 3, mat="penedo_patio", fundo=0.3)
        n_afl += 1
    lajes = []
    tent = 0
    while len(lajes) < 14 and tent < 4000:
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
        h = rr.uniform(0.08, 0.15)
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
OBRA_PL = shapely.union_all([POL_MUROS, shapely.Polygon(TORRE_DA_PORTA)] + [shapely.affinity.translate(shapely.affinity.rotate(
    shapely.box(-e["W"] / 2, -e["L"] / 2, e["W"] / 2, e["L"] / 2), -e["az"], origin=(0, 0)), *e["c"]) for e in MEDIDAS["espigueiros"]["lista"]])
remendos_enterrados(construir_terreno.zi)
PEN_PL, _ = penedos(CLASSES_CHAO, OBRA_PL)
canhoes()
hera()       # depois de tudo o que é pedra: cada folha assenta num raio
print("envolvente…")
MON = monumento_pl()
construir_envolvente(MON, ESP_PL)
tufos(CLASSES_CHAO, PEN_PL, OBRA_PL)     # depois das casas: o raio tem de as ver, senão nascem tufos debaixo delas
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
MEDIDAS["texturas_polyhaven"] = polyhaven.aplicar(excluir=("reboco", "madeira_verde"))  # madeira, ferro, telha, reboco e chão com fotos (21 dez. 2026)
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
    subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "draco", str(glb), str(final),
                    "--quantize-texcoord", "16"], check=True)   # volta 7: as UV vão à cota (460 m / 3); com os 12 bits de origem
    # cada vértice saltava até 6 cm e as fiadas partiam-se por cima e por baixo da janela e das seteiras
    # volta 8 (peso do GLB): as imagens onde a compressão não se nota levam uma qualidade menor do que a comum (80)
    from kit import webp  # noqa: E402
    pedra.comprimir(final, webp, {r".*_n$": 66, r"^(cantaria_torre|muro_medieval|alvenaria)$": 74, r"^chao_solo$": 74, r"^(ph_)?chao_": 72})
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
