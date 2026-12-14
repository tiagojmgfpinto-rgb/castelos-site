"""Constrói a maqueta 3D do Castelo de Lanhoso e do Santuário de Nossa Senhora do Pilar (estado atual) em Blender
e exporta-a para public/maquetas/lanhoso/lanhoso.glb (glTF binário com Draco).

Corre com o módulo bpy (Blender 5.2) instalado em Python 3.13:
    pip install bpy==5.2.3 numpy scipy shapely pillow rasterio
    python pipeline/maquetas/lanhoso/construir.py            # GLB
    python pipeline/maquetas/lanhoso/construir.py --vistas   # GLB + capa + vistas de verificação

Dados (em dados/): lidar.npz, superficie.npz e torre.npz (lidar.py: LiDAR 2025 da DGT, folha 187514),
orto.jpg (ortofoto.py: ortofotomapa 2021 da DGT), fontes.json (recolher.py: OSM via Overture).
As plantas da torre, da cerca, da porta e do santuário estão em comum.py (medidas no LiDAR, ver o LEIAME).

O que se modela, e de onde vem:
- a torre de menagem (10,45 × 10,3 m, faces a 73,25° e 343,25°), com as cotas do LiDAR e o coroamento das
  fotografias: oito merlões de remate piramidal alto por face, contando os dos cunhais, alguns com seteira em
  arco; o adarve de tábuas por dentro do parapeito e o telhado de quatro águas de telha; a porta alta em arco de
  volta perfeita na face NNO, a 387,7 m, com a escada de pedra encostada à face e o corrimão de ferro; seteiras;
- a porta do castelo a poente: dois torreões com merlões e, entre eles, recuado, o muro com o arco ogival e as
  portas de madeira verde, a escadaria de granito que sobe da encosta e o penedo encostado ao torreão sul;
- a cerca: a muralha poente com merlões, o canto noroeste, a muralha norte com parapeito, o baluarte nordeste, a
  muralha nascente com o banco por dentro, o terraço do pátio e as escadas para os adarves; o muro fino a sudeste;
- o santuário de Nossa Senhora do Pilar (1680) a sul: nave, capela-mor e sacristia com as cotas do LiDAR, a
  fachada das fotografias (frontão, cruz, pináculos, nicho com a imagem, janelas e porta), cornijas ameadas,
  telhados de telha, o adro e as escadas;
- o terreno do LiDAR com o grande afloramento de granito do Monte de Lanhoso, o terreiro, a relva e as árvores
  (nenhuma a atravessar o monumento); as casas à volta (poucas) em volumes simples de um só cinzento.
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
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]
sys.path.insert(0, str(AQUI))
import comum as C  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # pipeline/, para o kit comum
from kit.geometria import ccw, orientar, normais, amostra, quad, arco_pts, ogiva, redondo, reto, _sd, _anc  # noqa: E402
from kit.texturas import ruido, fbm, textura_cantaria, textura_cubos, textura_relva, textura_rocha, textura_telha, textura_terra, imagem  # noqa: E402
from kit.fotos import textura_foto, fontes_fotos  # noqa: E402
from kit.silhares import textura_silhares, _fbm_periodico  # noqa: E402
from kit.cena import uv_mundo as _uv_mundo_kit  # noqa: E402
import texturas_lanhoso as TL  # noqa: E402


def uv_mundo(ob, escala):
    """UV do kit e, nas águas de telhado, u ao longo do beirado e v pela pendente (texturas de dez. 2026)."""
    _uv_mundo_kit(ob, escala)
    telhas.uv_pendente(ob, ("telha",), escala=3.0, prefixo=True)   # kit (dez. 2026): u no beirado, v pela água
from kit.materiais import MATS, malha_rapida, material  # noqa: E402
from kit import chao, chao_blender, solo, telhas, arvores  # noqa: E402
from kit.arquitetura import aduelas, barra, contorno_vao, corrimao, guarda, merlao, painel, parede, passagem, tunel, vao  # noqa: E402

_cfg = RAIZ / "src" / "data" / "maquetas" / "lanhoso.json"
CFG = json.loads(_cfg.read_text()) if _cfg.exists() else {"origem": {"lat": C.LAT0, "lon": C.LON0}, "variante": "estado-atual", "versao": "0.1"}
F = json.loads((AQUI / "dados" / "fontes.json").read_text())
SAIDA = RAIZ / "public" / "maquetas" / "lanhoso"
LID = np.load(AQUI / "dados" / "lidar.npz")
LP, LX0, LY0 = float(LID["passo"]), float(LID["x0"]), float(LID["y0"])
MDT = LID["mdt"] / 100.0 + float(LID["base"])
MDS = LID["mds"] / 100.0 + float(LID["base"])
CLS = LID["classe"]
SUPF = np.load(AQUI / "dados" / "superficie.npz")
SP, SX0, SY0 = float(SUPF["passo"]), float(SUPF["x0"]), float(SUPF["y0"])
SUP = SUPF["z"] / 100.0 + float(SUPF["base"])
ORTO = np.asarray(Image.open(AQUI / "dados" / "orto.jpg").convert("RGB"), float) / 255.0  # 25 cm, norte em cima
OX0, OY1, OP = C.X0, C.Y1, 0.25

# a maqueta: 150 × 120 m, do castelo ao adro do santuário (a sul acaba no limite da folha do LiDAR)
# volta 1 de 2026 (G19): base REDONDA, um disco de 69 m de raio centrado entre o castelo e o santuário; a sul toca o
# limite da folha 187514 do LiDAR (y = -63,5)
DISCO_C, DISCO_R = (-3.0, 6.5), 69.0
X0, X1, Y0, Y1 = DISCO_C[0] - DISCO_R - 0.5, DISCO_C[0] + DISCO_R + 0.5, DISCO_C[1] - DISCO_R - 0.5, DISCO_C[1] + DISCO_R + 0.5
DISCO = shapely.Point(*DISCO_C).buffer(DISCO_R, quad_segs=90)
rng = np.random.default_rng(1121)  # 1121: Tratado de Lanhoso

EU = np.array(C.EU)
EV = np.array(C.EV)
AU, AV = C.MEIA_U, C.MEIA_V


def W(u, v):
    """Ponto do referencial da torre (u, v) para a cena (x este, y norte)."""
    return EU * u + EV * v


def WL(pts):
    return [tuple(W(*p)) for p in pts]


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


def textura_erva(n=512, metros=8.0, semente=17):
    """Erva seca do monte dos espigueiros (julho): palha, verde apagado e terra."""
    m_px = n / metros
    yy, xx = np.mgrid[0:n, 0:n]
    g = fbm(xx, yy, 1.5 * m_px, semente)
    g2 = fbm(xx, yy, 0.12 * m_px, semente + 5)
    palha = np.array([0.55, 0.50, 0.37])  # ortofotomapa: monte de erva seca, castanho-azeitona
    verde = np.array([0.40, 0.42, 0.27])
    t = np.clip((g - 0.42) * 2.2, 0, 1)[..., None]
    tex = palha * (1 - t) + verde * t
    tex = tex * (0.82 + 0.36 * g2[..., None])
    return np.clip(tex, 0, 1), g2


# ---------------------------------------------------------------- utilidades de Lanhoso


def anel_aduelas(m, f, contorno_arco, larg, sal, mat, d0=0.0, n=None):
    """Aduelas à volta da parte curva de um vão: blocos entre o contorno e o contorno afastado larg para fora."""
    c = np.array(contorno_arco, float)
    cen = c.mean(0)
    seg = []
    for i in range(len(c) - 1):
        a, b = c[i], c[i + 1]
        t = unit(b - a)
        nn = np.array([t[1], -t[0]])
        if np.dot(nn, (a + b) / 2 - cen) < 0:
            nn = -nn
        seg.append((a, b, nn))
    for i, (a, b, nn) in enumerate(seg):
        na = nn if i == 0 else unit(nn + seg[i - 1][2])
        nb = nn if i == len(seg) - 1 else unit(nn + seg[i + 1][2])
        g = 0.006
        a2, b2 = a + (b - a) * g / max(np.linalg.norm(b - a), 1e-6) * 2, b - (b - a) * g / max(np.linalg.norm(b - a), 1e-6) * 2
        q = [a2, b2, b2 + nb * larg, a2 + na * larg]
        m.face(orientar([f.p(s, d0 + sal, z) for s, z in q], np.array([f.n[0], f.n[1], 0])), mat)
        for p1, p2 in zip(q, q[1:] + q[:1]):
            m.face([f.p(p1[0], d0, p1[1]), f.p(p2[0], d0, p2[1]), f.p(p2[0], d0 + sal, p2[1]), f.p(p1[0], d0 + sal, p1[1])], mat)


def degraus(m, p0, p1, larg, z0, z1, n, mat, mat_espelho=None, fundo=None, lado=0.0):
    """Escada reta de p0 (cota z0) a p1 (z1), com n degraus de largura larg (eixo p0-p1). Cada degrau é um bloco
    do fundo (fundo, ou z0 - 0,5) ao cobertor."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    t = unit(p1 - p0)
    nn = np.array([-t[1], t[0]])
    L = float(np.linalg.norm(p1 - p0))
    zf = (min(z0, z1) - 0.6) if fundo is None else fundo
    for i in range(n):
        a = p0 + t * L * i / n
        b = p0 + t * L * (i + 1) / n
        zt = z0 + (z1 - z0) * (i + 1) / n
        base = [a - nn * larg / 2 + nn * lado, b - nn * larg / 2 + nn * lado, b + nn * larg / 2 + nn * lado, a + nn * larg / 2 + nn * lado]
        m.prisma(ccw(base), zf, zt, mat, mat_topo=mat)


def parapeito(m, linha, pol, z0, z_sill, esp, mat, mat_topo, ameias=None, fechado=False):
    """Parapeito ao longo de uma linha (x, y) do bordo de fora de um muro (pol), para dentro com a espessura esp, do
    adarve z0 ao peitoril z_sill; ameias = dict(larg, passo, z1, zp, seteiras) põe os merlões por cima."""
    pts = [np.asarray(p, float) for p in linha]
    if fechado:
        pts = pts + [pts[0]]
    segs = []
    for a, b in zip(pts[:-1], pts[1:]):
        t = unit(b - a)
        nn = np.array([-t[1], t[0]])
        if not pol.buffer(0.05).contains(shapely.Point(*((a + b) / 2 + nn * 0.3))):
            nn = -nn
        segs.append((a, b, t, nn))
    for i, (a, b, t, nn) in enumerate(segs):
        na = nn if i == 0 and not fechado else unit(nn + segs[i - 1][2 + 1]) if True else nn
        # junta em esquadria com o troço anterior e o seguinte
        n_ant = segs[i - 1][3] if (i > 0 or fechado) else nn
        n_seg = segs[(i + 1) % len(segs)][3] if (i < len(segs) - 1 or fechado) else nn
        ma = unit(nn + n_ant)
        mb = unit(nn + n_seg)
        ka = esp / max(np.dot(ma, nn), 0.3)
        kb = esp / max(np.dot(mb, nn), 0.3)
        q = [a, b, b + mb * kb, a + ma * ka]
        m.prisma(ccw(q), z0, z_sill, mat, mat_topo=mat_topo)
    if not ameias:
        return 0
    # merlões: os dos cantos e, entre eles, ao passo dado
    w, passo = ameias["larg"], ameias["passo"]
    wc = ameias.get("canto")          # merlão do cunhal maior, quadrado no canto (volta 1 de 2026: fotos 30, 32)
    n_m = 0
    cantos = [pts[0]] + [s[1] for s in segs]
    for i, (a, b, t, nn) in enumerate(segs):
        L = float(np.linalg.norm(b - a))
        k = ameias.get("n", {}).get(i) or max(1, int(round((L - w) / passo)))
        # com merlões de cunhal maiores, os centros dos dos cantos ficam a wc/2 do canto (senão as ameias junto aos
        # cunhais fechavam numa frincha)
        c0 = wc / 2 if (wc and (i > 0 or fechado)) else w / 2
        c1 = L - (wc / 2 if (wc and (i < len(segs) - 1 or fechado)) else w / 2)
        ss = np.linspace(c0, c1, k + 1)
        if i > 0 or fechado:
            ss = ss[1:]  # o do canto já vem do troço anterior
        for j, s in enumerate(ss):
            c = a + t * s
            base = [c - t * w / 2, c + t * w / 2, c + t * w / 2 + nn * esp, c - t * w / 2 + nn * esp]
            canto = wc and j == len(ss) - 1 and (i < len(segs) - 1 or fechado)
            if canto:   # no cunhal: quadrado de wc × wc encostado ao canto
                base = [b - t * wc, b, b + nn * wc, b - t * wc + nn * wc]
            merlao(m, base, z_sill, ameias["z1"], ameias["zp"] + (0.12 if canto else 0.0), ameias.get("mat", mat))
            n_m += 1
            st = ameias.get("seteiras")
            if st and (j % st == 1) and 0.2 < s < L - 0.2:
                # abertura em arco na base do merlão, para fora (foto 13: c. 0,45 × 0,55 m)
                f = Plano(c, t, n=-nn)
                sw_, sh_ = ameias.get("seteira", (0.45, 0.32))
                cont = redondo(0.0, sw_, z_sill, sh_, k=8)
                m.face(orientar([f.p(s_, 0.01, z_) for s_, z_ in cont], np.array([-nn[0], -nn[1], 0])), "sombra")
    return n_m


# ---------------------------------------------------------------- materiais

for _ob in list(bpy.data.objects):  # a cena de arranque do bpy traz um cubo, uma luz e uma câmara
    bpy.data.objects.remove(_ob)
RAIZ_OB = bpy.data.objects.new("Castelo_Lanhoso", None)
bpy.context.scene.collection.objects.link(RAIZ_OB)
RAIZ_OB["origem_lat"], RAIZ_OB["origem_lon"] = CFG["origem"]["lat"], CFG["origem"]["lon"]
RAIZ_OB["variante"] = CFG["variante"]
RAIZ_OB["versao"] = CFG["versao"]
GRUPOS = {}
# "Muralhas_grupo" é o que o visor enquadra ao abrir; o terreno chama-se "Terreno"
for g in ["Terreno", "Torre", "Muralhas", "Santuario", "Envolvente", "Vegetacao"]:
    e = bpy.data.objects.new(g + "_grupo", None)
    bpy.context.scene.collection.objects.link(e)
    e.parent = RAIZ_OB
    GRUPOS[g] = e

# Granito de Lanhoso nas fotografias (drone de 2018 ao sol, porta ao sol, pátio com tempo encoberto): cinzento
# claro e frio, de grão médio, com muitos líquenes brancos e cinzentos e manchas verdes de musgo nas juntas baixas;
# silhares grandes em fiadas de 0,30 a 0,45 m na torre; a cerca e os torreões em silhares mais irregulares.
# Pedra (volta 1 de 2026, G15 e G20): silhares desenhados um a um (kit.silhares) com o grão da foto de granito
# rock_01 da Poly Haven (CC0; créditos em medidas.json "texturas_foto"); com uv=3,0 e escala=0,5 cada imagem cobre
# 6 m (nada de faixas: 6 m por repetição). Cores medidas na vitrina contra os alvos das condições (M01 #96928F,
# M02 #A79F90, M06 #989793): o granito de Lanhoso é cinzento claro quase neutro, com líquen amarelo-esverdeado.
PAL_LANHOSO = [((1.0, 1.0, 1.0), 0.70), ((1.03, 1.02, 0.96), 0.12), ((0.97, 0.98, 1.0), 0.18)]
LIQ = (0.72, 0.72, 0.52)          # líquen amarelo-esverdeado (fotos 01, 07, 22)


def mosqueado(tex, semente, forca, metros=6.0):
    """Volta 2 de 2026 (revisão 1, G15): o granito das fotos é muito mais contrastado do que o da volta 1: manchas
    escuras de líquen negro e musgo (c. 0,5–1 m) e pintas claras sobre a pedra. Multiplica a textura por um
    mosqueado periódico de média 1 (não muda a cor média, que se mede na vitrina)."""
    n = tex.shape[0]
    lin = np.clip(tex, 0, 1) ** 2.2
    grande = _fbm_periodico(n, semente + 21, base=int(metros * 1.5), oit=3)
    medio = _fbm_periodico(n, semente + 22, base=int(metros * 5), oit=3)
    fino = _fbm_periodico(n, semente + 23, base=int(metros * 30), oit=2)
    escuro = np.clip((grande - np.quantile(grande, 0.62)) / 0.07, 0, 1)
    f = 1 - forca * (0.50 * escuro - 0.55 * (medio - 0.5) - 0.45 * (fino - 0.5))
    f = np.clip(f, 0.25, 2.0)
    f = f / f.mean()
    verde = np.array([0.98, 1.0, 0.95]) ** escuro[..., None]   # as manchas escuras puxam ao verde-azeitona do musgo
    lin = lin * f[..., None] * verde
    return np.clip(lin, 0, 1) ** (1 / 2.2)


def silhares(nome, n, cor, fiada=(0.33, 0.42), comp=(0.45, 0.95), desvio=0.10, liquen=0.07, irregular=0.0,
             escorrencias=0.3, semente=81, forca=0.8, rug=0.9, contraste=0.0, **kw):
    tex, alt = textura_silhares(n=n, metros=6.0, fiada=fiada, comp=comp, cor=cor, desvio=desvio, paleta=PAL_LANHOSO,
                                liquen=liquen, liquen_cor=LIQ, oxido=0.02, escorrencias=escorrencias, irregular=irregular,
                                semente=semente, **kw)
    if contraste:
        tex = mosqueado(tex, semente, contraste)
    material(nome, (1, 1, 1), rug, imagem(nome, tex), normal=imagem(nome + "_n", normais(alt, 4.0)), forca=forca,
             escala=0.5, vcor=True)


# M01, torre: fiadas regulares de c. 0,37 m, silhares de 0,4–0,9 m, juntas finas e escuras
silhares("cantaria_torre", 1536, (0.640, 0.632, 0.605), fiada=(0.33, 0.41), comp=(0.40, 0.90), junta_m=0.014,
         junta_cor=(0.24, 0.23, 0.22), desvio=0.20, liquen=0.12, semente=81, contraste=0.8)
silhares("cunhais_torre", 768, (0.665, 0.655, 0.625), fiada=(0.36, 0.38), comp=(0.55, 0.95), desvio=0.10, liquen=0.05,
         semente=85, contraste=0.6)
silhares("merloes_torre", 768, (0.615, 0.610, 0.585), fiada=(0.30, 0.40), comp=(0.35, 0.65), liquen=0.12, semente=86, contraste=0.8)
silhares("soco_torre", 768, (0.560, 0.565, 0.520), fiada=(0.40, 0.50), comp=(0.7, 1.2), liquen=0.10, escorrencias=0.5,
         semente=87, contraste=0.8)   # embasamento de cantaria, mais escuro de musgo e salpicos (foto 08)
# M02, torreões e cerca: alvenaria de pedras grandes e irregulares, juntas largas, musgo
# volta 2 de 2026 (revisão 1, G20): a alvenaria dos torreões e da cerca lia-se como silharia de fiadas certas; nas
# fotos 30, 32 e 19 as pedras são de tamanhos muito desiguais (0,25–1,1 m), as fiadas ondulam e desencontram-se e as
# juntas inclinam: fiadas de 0,18–0,50 m, juntas tortas (irregular 0,28) e mais desvio de tom de pedra para pedra
# arranjo do coordenador depois da revisão 2 (G20): na V08 liam-se c. 10 fiadas na face do torreão contra c. 24 na
# foto 30 e as juntas escuras e tortas davam um "puzzle"; fiadas e pedras para menos de metade, juntas mais finas e
# mais rentes (cor próxima da pedra), menos ondulação, musgo nas juntas baixas (escorrências)
silhares("muro", 2048, (0.690, 0.660, 0.595), fiada=(0.16, 0.27), comp=(0.22, 0.65), desvio=0.22, liquen=0.16,
         irregular=0.10, junta_m=0.008, junta_cor=(0.40, 0.39, 0.34), escorrencias=0.6, semente=82, forca=0.9,
         contraste=0.9)
silhares("merloes_cerca", 768, (0.680, 0.655, 0.595), fiada=(0.25, 0.45), comp=(0.40, 0.80), desvio=0.20, liquen=0.16,
         irregular=0.20, semente=88, contraste=0.9)
# topo dos muros e adarve: lajeado de pedras grandes (0,6–1,0 m; foto 25 do adarve poente)
silhares("muro_topo", 1024, (0.640, 0.625, 0.580), fiada=(0.55, 0.95), comp=(0.6, 1.0), liquen=0.10, irregular=0.08,
         semente=83, forca=1.0, rug=0.95, contraste=0.6)
silhares("degraus", 512, (0.660, 0.650, 0.615), fiada=(0.28, 0.40), comp=(0.8, 1.6), desvio=0.08, liquen=0.05, semente=89, contraste=0.5)
silhares("aduelas", 512, (0.690, 0.680, 0.650), fiada=(0.30, 0.40), comp=(0.30, 0.55), desvio=0.07, liquen=0.05,
         semente=90, contraste=0.5)   # aduelas, ombreiras e impostas dos arcos (cantaria mais clara e mais fina)
# M06, santuário: cantaria regular de 1680, fiadas de 0,45 m, juntas finas
silhares("cantaria_igreja", 1536, (0.755, 0.755, 0.735), fiada=None, fiadas_fixas=[0.45], comp=(0.7, 1.3), desvio=0.07,
         liquen=0.04, junta_m=0.008, junta_cor=(0.45, 0.44, 0.42), semente=84, forca=0.5, escorrencias=0.2, contraste=0.35)
silhares("molduras_igreja", 512, (0.815, 0.810, 0.785), fiada=None, fiadas_fixas=[0.35], comp=(0.6, 1.0), desvio=0.05,
         liquen=0.06, semente=91, forca=0.4)
silhares("cunhais_igreja", 512, (0.805, 0.800, 0.775), fiada=None, fiadas_fixas=[0.45], comp=(0.5, 0.9), desvio=0.06,
         liquen=0.05, semente=92, forca=0.4)
# retábulo do nicho, volutas e concha: manchas laranja de líquen nos remates (L13; fotos 46 e 47)
TEX, ALT = textura_silhares(n=512, metros=6.0, fiadas_fixas=[0.40], comp=(0.5, 0.9), cor=(0.760, 0.745, 0.705), desvio=0.06,
                            paleta=PAL_LANHOSO, liquen=0.08, liquen_cor=LIQ, oxido=0.10, semente=93)
material("retabulo", (1, 1, 1), 0.88, imagem("retabulo", TEX), normal=imagem("retabulo_n", normais(ALT, 2.0)), forca=0.4,
         escala=0.5, vcor=True)
material("fundo_nicho", (0.50, 0.49, 0.47), 0.95)    # fundo do nicho, à sombra mas de pedra (não preto)
material("cantaria_lisa", (0.66, 0.655, 0.63), 0.85)  # peitoris, capeamentos, ombreiras lisas
material("peitoril_torre", (0.64, 0.635, 0.61), 0.85)
# brasão (volta 2, G11): granito com grão (antes cor lisa, que se lia como uma chapa) e o campo do escudo mais
# escuro (rebaixado, à sombra e com líquen, foto 28)
TEX, ALT = textura_foto("rock_01", n=512, metros=1.5, cor=(0.66, 0.655, 0.625), contraste=1.3, saturacao=0.2, semente=28)
material("brasao", (1, 1, 1), 0.85, imagem("brasao", TEX), normal=imagem("brasao_n", normais(ALT, 2.0)), forca=0.5)
material("brasao_fundo", (1, 1, 1), 0.9, imagem("brasao_fundo", np.clip(TEX * 0.62, 0, 1)), normal=imagem("brasao_n2", normais(ALT, 2.0)), forca=0.5)
material("intradorso", (0.42, 0.415, 0.40), 0.95)
material("sombra", (0.05, 0.05, 0.05), 1.0)            # só no fundo dos vãos recuados (seteiras, frestas)
material("madeira", (0.30, 0.22, 0.15), 0.8)
material("madeira_verde", (0.25, 0.34, 0.30), 0.7)     # M03: verde-garrafa escuro (#283833 à sombra do arco, fotos 30 e 32; #5D6856 ao sol, foto 20)
material("madeira_igreja", (0.235, 0.190, 0.180), 0.7)  # M08: castanho escuro (#38302F, fotos 45 e 47)
material("inox", (0.56, 0.57, 0.57), 0.35)
material("inox_claro", (0.78, 0.78, 0.77), 0.35)      # guarda da escada da torre
material("tabuado", (0.52, 0.48, 0.42), 0.85)         # adarve da torre (fotografia de drone: tábuas cinzentas)
material("ferro", (0.25, 0.25, 0.26), 0.5)            # ferro pintado escuro, sem ser preto (G16)
material("vidro", (0.20, 0.23, 0.25), 0.2)
material("imagem", (0.80, 0.78, 0.72), 0.6)           # imagem de Nossa Senhora no nicho
material("bandeira", (1, 1, 1), 0.8, None, vcor=True)   # verde e vermelho por cor de vértice (volta 2)
TEX, ALT = textura_foto("roof_09", n=512, metros=2.0, cor=(0.5, 0.5, 0.5), metros_foto=2.0, saturacao=0.3, variacao=0.06)
# telhado da torre: telha castanho-avermelhada (M04 #A4817A, drone); santuário: telha laranja (M05 #D0A48E)
# dez. 2026 (texturas): telha de canudo desenhada telha a telha (cobertores e canais, fiadas desencontradas,
# sombra debaixo dos bicos, líquen; kit/telhas.py), com u ao longo do beirado e v pela pendente (telhas.uv_pendente), 3 m por imagem;
# a cor média fica a que estava medida contra M04 e M05
_c_torre = tuple(np.clip(TEX * np.array([1.22, 0.81, 0.71]), 0, 1).reshape(-1, 3).mean(0))
_c_igreja = (1.0, 0.68, 0.50)   # laranja da telha do santuário (fotos aéreas 34–37), mais vivo que o antigo
_t, _a = telhas.textura_telha_canudo(_c_torre, semente=12, liquen=0.14, sujidade=0.45)
_m = _t.reshape(-1, 3).mean(0)
_t = np.clip(_m + (_t - _m) * 1.6, 0, 1)
material("telha_torre", (1, 1, 1), 0.8, imagem("telha_torre", _t), normal=imagem("telha_n", normais(_a, 3.0)), forca=1.4)
_t, _a = telhas.textura_telha_canudo(_c_igreja, semente=11, liquen=0.10, sujidade=0.35)
_m = _t.reshape(-1, 3).mean(0)
_t = np.clip(_m + (_t - _m) * 1.7, 0, 1)   # revisor v3: mais contraste entre cobertores e canais (foto 37)
material("telha", (1, 1, 1), 0.8, imagem("telha", _t), normal=imagem("telha_n2", normais(_a, 3.0)), forca=1.4)
material("cumeeira_torre", (0.56, 0.42, 0.37), 0.8)   # telhões das arestas
material("cumeeira_igreja", (0.74, 0.55, 0.44), 0.8)
TEX, ALT = textura_silhares(n=1024, metros=6.0, fiada=(0.55, 0.90), comp=(0.7, 1.4), cor=(0.68, 0.665, 0.635), desvio=0.06,
                            paleta=PAL_LANHOSO, liquen=0.03, junta_m=0.008, junta_cor=(0.42, 0.41, 0.39), semente=94)
material("lajeado_adro", (1, 1, 1), 0.92, imagem("lajeado_adro", TEX), normal=imagem("lajeado_adro_n", normais(ALT, 2.0)),
         forca=0.5, escala=0.5, vcor=True)   # adro do santuário: lajes grandes (foto 46)
TEX, ALT = textura_relva()
material("relva", (1, 1, 1), 0.95, imagem("relva", TEX), normal=imagem("relva_n", normais(ALT, 1.0)), forca=0.4)
# penedo da porta: granito e musgo (cor por vértice, grão da foto de granito)
TEX, ALT = textura_foto("rock_01", n=512, metros=3.0, cor=(0.62, 0.62, 0.60), contraste=1.9, saturacao=0.2, semente=26)   # arranjo pós-revisão 2 (G07): mais escuro, como na foto 30
# arranjo pós-revisão 2 (G07, fecho 3): as pintas de líquen na cor por vértice não se viam (malha lisa e
# interpolada); vão na própria textura, que repete sem costura (ruído alisado com mode="wrap"): líquen branco
# em c. 18 % e manchas negras em c. 12 % da superfície, como no penedo da foto 30
from scipy.ndimage import gaussian_filter as _gf
_rg = np.random.default_rng(2612)
def _manchas(sig):
    z = _gf(_rg.random(TEX.shape[:2]), sig, mode="wrap")
    return (z - z.mean()) / z.std()
_z1 = _manchas(5) + 0.5 * _manchas(2)
_z2 = _manchas(9) + 0.4 * _manchas(3)
_w1 = np.clip((_z1 - 0.55) / 0.45, 0, 1)[..., None]            # passagens suaves: na malha de faces planas a
_w2 = np.clip((-1.0 - _z2) / 0.6, 0, 1)[..., None]             # projeção por face tornava as pintas em cacos
TEX = TEX * (1 - _w1) + np.clip(TEX * 0.45 + np.array([0.55, 0.55, 0.50]), 0, 1) * _w1
TEX = TEX * (1 - 0.5 * _w2)
material("penedo", (1, 1, 1), 0.9, imagem("penedo", TEX), normal=imagem("penedo_n", normais(ALT, 2.0)), forca=0.6, vcor=True)
# chão por classes (chao.py -> dados/chao.json; kit/chao_blender.py). A rocha (o terreiro e o granito nu do monte,
# M07 #A8A29F) tem textura fotográfica própria (rock_01 em mosaico, 6 m por repetição, com fendas e líquen), feita
# antes para o kit não a substituir pela de ruído
TEX, ALT = textura_foto("rock_01", n=1024, metros=6.0, cor=(0.645, 0.625, 0.605), contraste=1.25, saturacao=0.25,
                        liquen=0.06, liquen_cor=(0.82, 0.82, 0.76), mosaico=1.5, semente=27)
TEX = TL._media(TL.escorrencias(TEX), tuple(TEX.reshape(-1, 3).mean(0)))   # dez. 2026: riscas de água e fendas
material("chao_rocha", (1, 1, 1), 0.85, imagem("chao_rocha", TEX), normal=imagem("chao_rocha_n", normais(ALT, 2.0)),
         forca=0.7, vcor=True)
MATS["chao_rocha"]["metros"] = 6.0
PALETA_CHAO = {
    "rocha": {"cor": (0.645, 0.625, 0.605), "metros": 6.0},
    "relva": {"cor": (0.44, 0.52, 0.28)},
    "erva": {"cor": (0.60, 0.57, 0.40)},     # erva seca do monte (ortofotomapa de verão)
    "mato": {"cor": (0.30, 0.35, 0.21)},     # chão debaixo do pinhal e do carvalhal
    "saibro": {"cor": (0.66, 0.60, 0.50)},
    "terra": {"cor": (0.52, 0.48, 0.43)},     # pátio (terra e saibro cinzentos, fotos 27 e V10) e carreiros
    "calcada": {"cor": (0.52, 0.52, 0.47)},   # volta 2 (G19): cubos escuros com musgo, fotos 55 (#8C918E) e 57 (#75735B)
    "asfalto": {"cor": (0.34, 0.34, 0.35)},
}
# dez. 2026 (texturas do solo): relva, erva, mato, terra, saibro e calçada com as texturas finas do kit
# (kit/solo.py, criadas por solo.objetos com as cores da PALETA_CHAO). A rocha fica com a textura fotográfica
# acima (rock_01 com escorrências, medida contra M07), que o solo.materiais não substitui
material("cinza_viz", (0.74, 0.74, 0.73), 0.9)       # casas vizinhas: um só cinzento claro
material("base", (0.33, 0.26, 0.20), 0.95)
material("arvore", (1, 1, 1), 0.9, None, vcor=True)   # troncos e ramos
# dez. 2026 (texturas das árvores): copas com folhagem em tufos e relevo; a cor de cada árvore vem da cor por vértice
_t, _a = TL.textura_folhagem()
material("folhagem", (1, 1, 1), 0.95, imagem("folhagem", _t), normal=imagem("folhagem_n", normais(_a, 2.5)), forca=1.0,
         vcor=True)

MEDIDAS = {}


def patine_torre(co):
    """A cantaria escurece um pouco para o alto (líquenes) e junto ao chão (musgo e salpicos)."""
    z = co[:, 2]
    x, y = co[:, 0], co[:, 1]
    g = fbm(x * 0.7 + 300, y * 0.7 + z * 0.6, 4.0, 77)
    v = 0.92 + 0.16 * g
    t = np.clip((z - 386.0) / 9.0, 0, 1)
    pe = np.clip(1 - (z - 383.0) / 1.6, 0, 1) * 0.16
    c = np.stack([v * (1 - 0.05 * t), v * (1 - 0.04 * t), v * (1 - 0.05 * t)], 1)
    return np.clip(c * (1 - pe)[:, None] * np.array([0.97, 1.0, 0.96])[None, :] ** pe[:, None], 0, 1)


def patine_muro(co):
    x, y, z = co[:, 0], co[:, 1], co[:, 2]
    g = fbm(x + 500, y + 500 + z * 0.7, 6.0, 31)
    v = 0.86 + 0.26 * g
    pe = np.clip(1 - (z - cota(x, y)) / 1.4, 0, 1) * 0.16
    c = np.stack([v * 0.99, v * (1.0 + 0.015 * (g - 0.5)), v * 0.97], 1)
    return np.clip(c * (1 - pe)[:, None], 0, 1)


def patine_igreja(co):
    x, y, z = co[:, 0], co[:, 1], co[:, 2]
    g = fbm(x * 0.5 + 900, y * 0.5 + z * 0.5, 5.0, 53)
    v = 0.94 + 0.12 * g
    pe = np.clip(1 - (z - 377.0) / 1.5, 0, 1) * 0.12
    return np.clip(np.stack([v, v, v * 0.98], 1) * (1 - pe)[:, None], 0, 1)


# ---------------------------------------------------------------- torre de menagem

PT = np.load(AQUI / "dados" / "torre.npz")["pontos"]
_u, _v = PT[:, :2] @ EU, PT[:, :2] @ EV
_alto = (PT[:, 2] > 392.5) & ~np.isin(PT[:, 3], (3, 4, 5, 7))
_anel = _alto & ((np.abs(_u) > AU - 0.75) | (np.abs(_v) > AV - 0.75)) & (np.abs(_u) < AU + 0.1) & (np.abs(_v) < AV + 0.1)
_cent = _alto & (np.abs(_u) < 0.6) & (np.abs(_v) < 0.6)
_zs = PT[_anel, 2]
Z_ADARVE = round(float(np.median(_zs[(_zs > 393.5) & (_zs < 394.1)])), 2)    # tábuas do adarve (moda a 393,75)
Z_SILL = round(float(np.median(_zs[(_zs > 394.4) & (_zs < 395.0)])), 2)      # peitoril das ameias (394,7)
Z_PONTA = round(float(np.percentile(_zs, 98.5)), 2)                            # pontas dos merlões (396,3)
Z_MERLAO = round(float(np.median(_zs[(_zs > 395.4) & (_zs < 395.85)])), 2)    # alto do corpo dos merlões
Z_CUME = round(float(np.percentile(PT[_cent, 2], 90)), 2)                      # vértice do telhado (395,6)
CHAO_T = {}
for _nm, (_a, _b) in {"ENE": (1, 0), "NNO": (0, 1), "OSO": (-1, 0), "SSE": (0, -1)}.items():
    _s = (PT[:, 3] == 2) & ((_a * _u > AU + 0.4) & (_a * _u < AU + 2.0) & (np.abs(_v) < AV - 1) if _a else
                            (_b * _v > AV + 0.4) & (_b * _v < AV + 2.0) & (np.abs(_u) < AU - 1))
    CHAO_T[_nm] = round(float(np.percentile(PT[_s, 2], 30)), 2)
ESP_PAR = 0.70           # espessura do parapeito (fotografia de drone)
N_MERL = 8               # merlões por face, contando os dos cunhais (fotografia de drone)
# merlões esguios de bico agudo (revisão do perito, fotos 07 e 04): 0,70 m de largura, pirâmide de c. 0,52 m (3/4 da
# largura) até às pontas do LiDAR; o corpo vai do peitoril ao arranque da pirâmide (c. 1,0 m)
LM = 0.60                # largura (e fundo) dos merlões: corpo prismático quadrado (ponto de controlo, G02)
LC = 0.82                # merlões dos cunhais, maiores (G02; fotos 01, 17)
# volta 1 de 2026 (G02): remate em pirâmide alta e fina, c. 0,70 m, sobre um corpo de c. 0,85 m (fotos 01, 17, 21)
Z_MERLAO = round(Z_PONTA - 0.70, 2)
# ponto de controlo (G02, recorte V03_perto1 contra a foto 01, à mesma escala): os merlões da foto são c. 1,2 vezes
# mais altos que os da maqueta, com o peitoril no sítio; o percentil 98,5 do LiDAR fica abaixo do bico (poucos
# pontos no vértice), por isso os bicos sobem 0,25 m (dentro dos ±0,4 m da G01) e a pirâmide fica com 0,95 m
Z_BICO = round(Z_PONTA + 0.25, 2)
# ponto de controlo da volta 1 (8 dez. 2026, G02, V03_perto1 contra a foto 01): o merlão da maqueta lia-se
# atarracado, com a pirâmide a c. 1/3; corpo mais estreito (0,60 × 0,60 m em vez de 0,70 × 0,70) e mais baixo
# (0,80 m acima do peitoril), pirâmide de c. 1,0 m (55 % do merlão), com o bico onde estava (396,54 m)
Z_MERLAO = round(Z_SILL + 0.80, 2)
Z_SOL_PORTA = 383.1      # soleira da porta do castelo (LiDAR)
Z_PORTA = 387.73         # soleira da porta da face NNO = patamar da escada (LiDAR)
print("torre: adarve", Z_ADARVE, "peitoril", Z_SILL, "merlões", Z_MERLAO, Z_PONTA, "cume", Z_CUME, "chão", CHAO_T)


def faces_torre():
    """Planos das quatro faces: s ao longo da face, da esquerda para a direita de quem olha de fora."""
    return {
        "NNO": (Plano(W(0, AV), -EU, n=EV), AU, lambda u, v: -u),
        "SSE": (Plano(W(0, -AV), EU, n=-EV), AU, lambda u, v: u),
        "ENE": (Plano(W(AU, 0), EV, n=EU), AV, lambda u, v: v),
        "OSO": (Plano(W(-AU, 0), -EV, n=-EU), AV, lambda u, v: -v),
    }


# vãos da torre (posição ao longo da face em u ou v; cotas absolutas)
# NNO: porta alta em arco de volta perfeita no meio da face (fotografias de norte e de nascente; LiDAR: patamar
#      de 387,73 m entre u -1,0 e 1,0), seteira alta por cima
# ENE, SSE, OSO: seteiras estreitas e altas (desenho do Município e fotografias), posições estimadas
VAOS_T = {
    # volta 1 de 2026 (G08): a porta a c. 4,7 m do cunhal NNE (u = +0,5; foto 17), vão de 0,95 × 2,2 m
    "NNO": [("porta", 0.5, 0.95, Z_PORTA, 1.72), ("seteira", 0.5, 0.14, 391.2, 1.05)],
    "ENE": [("seteira", 1.2, 0.14, 388.6, 1.1), ("seteira", -1.6, 0.16, 391.0, 1.2)],
    "SSE": [("seteira", -0.3, 0.14, 391.0, 1.1)],  # só uma fresta alta (revisão do perito, 16 nov.: a janela não existe)
    "OSO": [("seteira", 0.6, 0.14, 389.6, 1.2)],
}


def torre():
    m = Malha(["cantaria_torre", "peitoril_torre", "sombra", "madeira_verde", "tabuado", "telha_torre", "ferro", "intradorso",
               "aduelas", "merloes_torre", "cumeeira_torre", "brasao", "cunhais_torre", "soco_torre", "brasao_fundo"])
    z0 = min(CHAO_T.values()) - 1.0
    fs = faces_torre()
    for nome, (f, meia, s_de) in fs.items():
        furos, extra = [], []
        for tipo, pos, w, za, h in VAOS_T[nome]:
            s = s_de(pos, pos) if nome in ("NNO", "SSE") else s_de(pos, pos)
            s = -pos if nome == "NNO" else (pos if nome in ("SSE", "ENE") else -pos)
            if tipo == "porta":
                c = redondo(s, w, za, h, k=12)
            elif tipo == "janela":
                c = reto(s, w, za, za + h)
            else:
                c = redondo(s, w, za, h - w / 2, k=4)
            furos.append(c)
            extra.append((tipo, s, w, za, h, c))
        painel(m, f, [(-meia, z0), (meia, z0), (meia, Z_SILL), (-meia, Z_SILL)], furos, 0)
        for tipo, s, w, za, h, c in extra:
            prof = 0.9 if tipo == "porta" else 0.7
            tunel(m, f, c, 0.0, -prof - 0.01, "aduelas" if tipo != "seteira" else "intradorso")
            # volta 2 de 2026 (técnico): o fundo escuro (outro nó do GLB) tinha os cantos sobre as arestas do
            # peitoril do vão e o tecnico.py dava-o às vezes "a flutuar" (a seteira por cima da porta alta, 1,28 m);
            # agora fica 3 mm para dentro do contorno, assente no peitoril, que passa 1 cm para lá dele
            c_f = shapely.Polygon(c).buffer(-0.003, join_style="mitre")
            painel(m, f, [tuple(q) for q in np.array(c_f.exterior.coords)[:-1]], (), "sombra", d=-prof)
            if tipo == "porta":
                # grade de ferro a 0,15 m da face (foto 17): varões verticais e duas travessas
                for sv in np.arange(s - w / 2 + 0.12, s + w / 2 - 0.05, 0.12):
                    m.caixa_face(f, sv - 0.012, sv + 0.012, -0.17, -0.14, za, za + h + w / 2 * math.sqrt(max(0.0, 1 - ((sv - s) / (w / 2)) ** 2)) - 0.02, 6)
                for zz in (za + 0.9, za + 1.6):
                    m.caixa_face(f, s - w / 2, s + w / 2, -0.18, -0.13, zz, zz + 0.04, 6)
                arco = [p for p in c if p[1] >= za + h - 1e-6]
                anel_aduelas(m, f, arco, 0.34, 0.04, "aduelas")
                # ombreiras de cantaria
                for s0_, s1_ in ((s - w / 2 - 0.30, s - w / 2), (s + w / 2, s + w / 2 + 0.30)):
                    for j in range(3):
                        za_, zb_ = za + h * j / 3 + 0.01, za + h * (j + 1) / 3 - 0.01
                        m.caixa_face(f, s0_, s1_, 0.0, 0.04, za_, zb_, 8)
                # soleira saliente
                m.caixa_face(f, s - w / 2 - 0.2, s + w / 2 + 0.2, 0.0, 0.12, za - 0.12, za, 8)
        if nome == "SSE":  # escudo esculpido à direita da fresta, 0,8 × 0,9 m (revisão do perito, 16 nov.; Commons)
            # volta 1 de 2026 (G11): brasão de 0,6 × 0,7 m com o centro a 390,3 m e 0,9 m para ENE do eixo da face
            # volta 2 de 2026 (revisão 1, G11, brasão legível; fotos 28 e 29): era uma laje lisa em forma de escudo.
            # Na foto 28 é uma pedra rectangular (c. 1,0 × 0,65 m) com o escudo de ponta redonda ao meio, de orla
            # saliente e campo rebaixado, as cinco quinas em cruz (bossas) e, de cada lado, uma faixa vertical com
            # os castelos. O escudo continua com 0,55 × 0,64 m e o centro a 390,3 m, 0,9 m para ENE do eixo.
            sc_, z1_ = 0.9, 390.62

            def escudo(meia, z_top, h_reto, k=11):
                return ([(sc_ - meia, z_top), (sc_ - meia, z_top - h_reto)]
                        + [(sc_ - meia * math.cos(a_), z_top - h_reto - meia * math.sin(a_)) for a_ in np.linspace(0.15, math.pi - 0.15, k)]
                        + [(sc_ + meia, z_top - h_reto), (sc_ + meia, z_top)])
            m.caixa_face(f, sc_ - 0.50, sc_ + 0.50, 0.0, 0.025, 389.97, 390.66, 11)       # pedra do brasão
            esc_o = escudo(0.275, z1_, 0.36)
            esc_i = escudo(0.235, z1_ - 0.04, 0.32)
            painel(m, f, esc_o, [esc_i[::-1]], 11, d=0.075)                                # orla saliente
            tunel(m, f, esc_o[::-1], 0.025, 0.075, 11)
            painel(m, f, esc_i, (), 14, d=0.05)                                           # campo rebaixado
            # parede de dentro da orla com o material da orla (volta 2: com o do campo, o bordo da frente, a 0,075 m,
            # encostava ao anel da orla noutro objeto e o tecnico.py dava-o às vezes como faces coplanares)
            tunel(m, f, esc_i, 0.05, 0.075, 11)
            # (as peças em relevo começam dentro da que têm atrás: sem faces coplanares, que piscam)
            for ds_, dz_ in ((0, 0), (0, 0.125), (0, -0.125), (-0.11, 0), (0.11, 0)):     # as cinco quinas
                zc_ = 390.36 + dz_
                m.caixa_face(f, sc_ + ds_ - 0.042, sc_ + ds_ + 0.042, 0.04, 0.095, zc_ - 0.05, zc_ + 0.05, 11)
            for lado_ in (-1, 1):                                                          # faixas com os castelos
                s0_, s1_ = sorted((sc_ + lado_ * 0.33, sc_ + lado_ * 0.46))
                m.caixa_face(f, s0_, s1_, 0.015, 0.05, 390.0, 390.63, 11)
                for zc_ in (390.12, 390.31, 390.50):
                    m.caixa_face(f, s0_ + 0.025, s1_ - 0.025, 0.04, 0.07, zc_ - 0.05, zc_ + 0.05, 11)
    # volta 1 de 2026 (G20, L04): embasamento de cantaria à volta da base, 0,12 m saliente, c. 0,5 m acima do chão
    # de cada face (foto 08), e os cunhais em silhares maiores, alternados (longo 0,9 m e curto 0,5 m) e 1,5 cm
    # salientes, do embasamento ao peitoril (fotos 01, 02, 17)
    for nome, (f, meia, _) in fs.items():
        ext = 0.12 if nome in ("NNO", "SSE") else 0.0
        m.caixa_face(f, -meia - ext, meia + ext, 0.0, 0.12, z0, CHAO_T[nome] + 0.5, 13)
        for k, za in enumerate(np.arange(384.6, Z_SILL - 0.3, 0.37)):
            zb_ = min(za + 0.37, Z_SILL - 0.05) - 0.006
            ld, le = (0.9, 0.5) if k % 2 == 0 else (0.5, 0.9)
            # (volta 2: 2 cm salientes em vez de 1,5 cm; a 1,5 cm o tecnico.py dava-os às vezes como faces coplanares)
            m.caixa_face(f, meia - ld, meia + 0.02, 0.0, 0.02, za + 0.006, zb_, 12)
            m.caixa_face(f, -meia, -meia + le, 0.0, 0.02, za + 0.006, zb_, 12)
    # matacão de pedra saliente no alto da face NNO, junto ao cunhal NNE (L14; foto 18), sobre duas mísulas, e a bica
    # de pedra no alto da face OSO (foto 01)
    fN = fs["NNO"][0]
    s_m = -AU + 0.75
    m.caixa_face(fN, s_m - 0.4, s_m + 0.4, 0.015, 0.55, 393.25, 393.75, 12)
    for ds in (-0.28, 0.28):
        m.caixa_face(fN, s_m + ds - 0.1, s_m + ds + 0.1, 0.015, 0.5, 392.85, 393.25, 12)
    fO = fs["OSO"][0]
    m.caixa_face(fO, -0.1, 0.1, 0.0, 0.45, Z_SILL - 0.28, Z_SILL - 0.12, 12)
    # parapeito: face de dentro, peitoril, adarve de tábuas
    ri_u, ri_v = AU - ESP_PAR, AV - ESP_PAR
    q_in = [W(-ri_u, -ri_v), W(ri_u, -ri_v), W(ri_u, ri_v), W(-ri_u, ri_v)]
    q_out = [W(-AU, -AV), W(AU, -AV), W(AU, AV), W(-AU, AV)]
    for i in range(4):
        a, b, c_, d = q_out[i], q_out[(i + 1) % 4], q_in[(i + 1) % 4], q_in[i]
        m.face(orientar([(*a, Z_SILL), (*b, Z_SILL), (*c_, Z_SILL), (*d, Z_SILL)], np.array([0, 0, 1.0])), 1)
        m.face(orientar([(*d, Z_ADARVE), (*c_, Z_ADARVE), (*c_, Z_SILL), (*d, Z_SILL)], -np.array([*unit((a + b) / 2), 0])), 0)
    # adarve de tábuas (anel entre o parapeito e o beiral do telhado)
    rb_u, rb_v = ri_u - 0.95, ri_v - 0.95
    q_b = [W(-rb_u, -rb_v), W(rb_u, -rb_v), W(rb_u, rb_v), W(-rb_u, rb_v)]
    for i in range(4):
        a, b, c_, d = q_in[i], q_in[(i + 1) % 4], q_b[(i + 1) % 4], q_b[i]
        m.face(orientar([(*a, Z_ADARVE), (*b, Z_ADARVE), (*c_, Z_ADARVE), (*d, Z_ADARVE)], np.array([0, 0, 1.0])), 4)
    # merlões: oito por face, os dos cunhais no canto
    nm = 0
    for nome, (f, meia, _) in fs.items():
        L = 2 * meia
        passo = (L - LC) / (N_MERL - 1)
        for k in range(N_MERL):
            if k == N_MERL - 1:
                continue  # o do cunhal da direita é o da esquerda da face seguinte
            s0 = -meia + LC / 2 + k * passo - LM / 2
            base = [f.xy(s0, 0.0), f.xy(s0 + LM, 0.0), f.xy(s0 + LM, -LM), f.xy(s0, -LM)]
            zp = Z_BICO
            if k == 0:  # cunhal: merlão quadrado maior e mais alto
                base = [f.xy(-meia, 0.0), f.xy(-meia + LC, 0.0), f.xy(-meia + LC, -LC), f.xy(-meia, -LC)]
                zp = Z_BICO + 0.1
            merlao(m, base, Z_SILL, Z_MERLAO, zp, 9)
            nm += 1  # sem seteiras: as fotos da torre não as mostram (revisão do perito)
    # telhado de quatro águas de telha por dentro do adarve, com o rufo de cumeeira
    beiral = [W(-rb_u, -rb_v), W(rb_u, -rb_v), W(rb_u, rb_v), W(-rb_u, rb_v)]
    zb = Z_ADARVE + 0.08
    m.piramide([np.array(p) for p in beiral], zb, Z_CUME, 5)
    for p in beiral:
        m.barra((*p, zb + 0.05), (0.0, 0.0, Z_CUME + 0.05), 0.07, 10, k=5)   # telhões das arestas
    m.cilindro((W(1.4, -1.2)[0], W(1.4, -1.2)[1]), 0.18, zb + 0.6, zb + 0.95, 10, k=10)  # chaminé de ventilação
    ob = m.objeto("torre_menagem", "torre", GRUPOS["Torre"], uv=3.0, vcor=patine_torre)
    MEDIDAS["torre"] = {"lado_u": round(2 * AU, 2), "lado_v": round(2 * AV, 2), "azimute_faces": [C.ROT_TORRE, (C.ROT_TORRE + 270) % 360],
                        "chao": CHAO_T, "adarve": Z_ADARVE, "peitoril": Z_SILL, "merlao": Z_MERLAO, "pontas": Z_BICO, "pontas_lidar": Z_PONTA,
                        "cume": Z_CUME, "porta": Z_PORTA, "merloes_por_face": N_MERL, "merloes": nm,
                        "altura_nno": round(Z_PONTA - CHAO_T["NNO"], 2)}
    return ob


def bandeira():
    """Mastro com a bandeira nacional junto ao parapeito SSE, à direita do meio (fotografia de drone)."""
    # volta 2 de 2026 (técnico): no GLB cada material é um nó, e o tecnico.py juntava a mastro e bandeira só por
    # amostragem aleatória (a bandeira "a flutuar 4,9 m" numa corrida em três). Agora a bandeira é um só material
    # (verde e vermelho por cor de vértice, com uma faixa de 1 cm entre os dois) e o mastro tem um anel de ferro logo
    # por baixo da tralha, onde a bandeira assenta
    m = Malha(["ferro", "bandeira"])
    p = W(2.6, -AV + ESP_PAR + 0.25)
    d = unit(W(1, 0))
    h0, h1 = 399.6, 400.7
    # mastro em três troços, com anéis às cotas da bandeira (volta 1 de 2026)
    for za_, zb_ in ((Z_ADARVE, h0), (h0, h1), (h1, 400.8)):
        m.cilindro(p, 0.04, za_, zb_, 0, k=8, topo=zb_ > 400.0)
    m.cilindro(p, 0.075, h0 - 0.04, h0 - 0.005, 0, k=8)   # anel por baixo da bandeira
    q0 = p + 0.04 * np.array([1.0, 0.0])          # vértice do anel (ângulo 0, o mais perto da direção da bandeira)
    Lb = 1.65
    for (a, b) in ((0.0, 0.4), (0.4, 0.406), (0.406, 1.0)):
        pa, pb = q0 + d * Lb * a, q0 + d * Lb * b
        m.face([(*pa, h0), (*pb, h0), (*pb, h1), (*pa, h1)], 1)
        m.face([(*pa, h1), (*pb, h1), (*pb, h0), (*pa, h0)], 1)

    def cores(co):
        t = (co[:, :2] - q0) @ d
        verde = np.array([0.0, 0.133, 0.023])     # (0,00; 0,40; 0,18) em sRGB, como na volta 1
        vermelho = np.array([0.612, 0.004, 0.006])  # (0,80; 0,08; 0,10)
        return np.where((t < Lb * 0.403)[:, None], verde[None, :], vermelho[None, :])
    m.objeto("bandeira", "torre", GRUPOS["Torre"], uv=None, recalc=False, vcor=cores)


def escada_torre():
    """Escada de pedra encostada à face NNO, a subir de nascente para poente até ao patamar da porta (LiDAR: do
    pátio a 382,9 m em u 6,0 ao patamar de 387,73 m em u 1,0; patamar até u -1,0), com corrimão de ferro."""
    m = Malha(["degraus", "muro", "ferro"])
    v0, v1 = AV, AV + 0.92
    vc = (v0 + v1) / 2
    z_pe = CHAO_T["NNO"] - 0.25
    n = 19
    degraus(m, W(6.05, vc), W(1.0, vc), v1 - v0, z_pe + (Z_PORTA - z_pe) / n * 0, Z_PORTA, n, 0, fundo=z_pe - 0.8)
    # patamar
    m.prisma(ccw([W(-1.0, v0), W(1.0, v0), W(1.0, v1), W(-1.0, v1)]), z_pe - 0.8, Z_PORTA, 1, mat_topo=0)
    # corrimão pelo lado de fora (fotografia do pátio)
    # guarda de inox claro com 4 cabos, prumos a cada 1,2 m, a virar no patamar (revisão do perito, 16 nov.; image 12)
    pts = [(*W(6.0, v1 - 0.06), z_pe + 0.3), (*W(1.0, v1 - 0.06), Z_PORTA), (*W(-1.0, v1 - 0.06), Z_PORTA), (*W(-1.0, v0 + 0.06), Z_PORTA)]
    m.objeto("escada_torre", "escada_torre", GRUPOS["Torre"], uv=1.5, vcor=patine_muro)
    g = Malha(["inox_claro"])
    guarda(g, pts, 0, alt=1.0, passo=1.2, r=0.02, travessas=(), cabos=4)
    g.objeto("guarda_escada_torre", "escada_torre", GRUPOS["Torre"], uv=None)
    MEDIDAS["escada_torre"] = {"degraus": n, "pe": round(z_pe, 2), "patamar": Z_PORTA, "largura": round(v1 - v0, 2)}


# ---------------------------------------------------------------- cerca

POL = {k: shapely.Polygon(WL(v)).buffer(0) for k, v in (("torreao_sul", C.TORREAO_SUL), ("torreao_norte", C.TORREAO_NORTE),
                                                         ("muro_porta", C.MURO_PORTA), ("cerca", C.CERCA), ("muro_se", C.MURO_SE))}
POL_TORRE = shapely.Polygon(WL([(-AU, -AV), (AU, -AV), (AU, AV), (-AU, AV)]))
POL_MON = shapely.union_all(list(POL.values()) + [POL_TORRE])


def chao_min(pol, folga=1.5):
    b = pol.buffer(folga)
    xs, ys = np.array(b.exterior.coords).T
    return float(np.min(cota(xs, ys)))


def prisma_pol(m, pol, z0, z1, mat, mat_topo):
    pol = shapely.geometry.polygon.orient(pol, 1)
    m.prisma(list(np.array(pol.exterior.coords)[:-1]), z0, z1, mat, mat_topo=mat_topo)


Z_PEIT_TORREOES = 388.25   # peitoril das ameias dos torreões da porta


def cerca():
    """A cerca como prismas das plantas do LiDAR até ao adarve, e os parapeitos e merlões por cima:
    - torreões da porta e muro da porta: topo a 387,58 m, merlões nos três lados de fora (fotografias da porta);
    - muralha poente: adarve a 386,95 m, merlões pelo lado de fora (fotografias do adarve e de norte);
    - muralha norte e baluarte NE: adarve a 386,35 m e parapeito liso de 0,9 m pelo lado de fora (LiDAR: 387,3);
    - muralha nascente: adarve a 386,0 m e rebordo baixo (LiDAR: 386,4)."""
    m = Malha(["muro", "muro_topo", "cantaria_lisa", "sombra", "merloes_cerca", "aduelas"])
    # merlões da cerca e dos torreões (revisão do perito, fotos 13, 14 e 20): 0,65 m de largura, corpo de c. 1,1 m
    # (2–3 silhares) e pirâmide aguda de 0,6 m; ameias de 0,45 m (passo de c. 1,1 m); nos torreões sem seteiras, no
    # pano poente uma abertura em arco na base em 1 de cada 4 merlões (c. 0,45 × 0,55 m)
    # volta 1 de 2026 (G06; fotos 30 e 32): merlões dos torreões de c. 1,1 m de alto por 0,8 m de largo (altura
    # = 1,3–1,35 × a largura nas duas fotos), corpo de 0,55 m e pirâmide de 0,55 m, ameias estreitas (c. 0,4 m),
    # sobre um peitoril a 388,25 m, c. 0,3 m acima do do muro da porta (comparados à mesma distância na foto 30)
    amei_torreoes = {"larg": 0.80, "passo": 1.20, "z1": 388.80, "zp": 389.35, "canto": 0.95, "mat": "merloes_cerca"}
    # volta 2 de 2026 (revisão 1, G12; foto 25 = V11): os merlões do adarve poente são grossos e altos, com as ameias
    # estreitas: na foto o corpo tem c. 1,5 vezes a largura, a pirâmide c. 1 vez, e a ameia c. metade da largura; na
    # volta 1 eram 0,65 m de largo, corpo de 0,75 m e ameias de 0,45 m (atarracados e ralos). Agora 0,80 m de largo,
    # corpo de 1,20 m, pirâmide de 0,85 m e passo de 1,20 m (ameias de 0,40 m); um em cada 4 com a seteira em arco
    amei_poente = {"larg": 0.80, "passo": 1.20, "z1": 389.30, "zp": 390.15, "seteiras": 4, "seteira": (0.50, 0.40), "mat": "merloes_cerca"}
    zb = {}
    for k in POL:
        zb[k] = chao_min(POL[k]) - 0.8
    # ---- torreões e muro da porta
    for k in ("torreao_sul", "torreao_norte"):
        prisma_pol(m, POL[k], zb[k], C.Z_TORREOES, 0, 1)
    # o muro da porta: as faces de fora e de dentro (com o vão) são da porta(); aqui só o alicerce e o topo
    # (volta 1 de 2026: sem o prisma de alicerce, que ficava todo enterrado debaixo da passagem; as faces da porta()
    # descem até 1,2 m abaixo da soleira)
    mp = shapely.geometry.polygon.orient(POL["muro_porta"], 1)
    m.face([(x_, y_, C.Z_TORREOES) for x_, y_ in np.array(mp.exterior.coords)[:-1]], 1)
    n_m = 0
    # torreão sul: merlões a poente, a sul e a norte (para a passagem)
    ts = C.TORREAO_SUL
    n_m += parapeito(m, WL([(-5.22, 2.55), (-11.75, 2.55), (-11.75, 6.1), (-7.3, 6.1)]), POL["torreao_sul"], C.Z_TORREOES, Z_PEIT_TORREOES, 0.62, 0, 1, dict(amei_torreoes, n={1: 2}))
    n_m += parapeito(m, WL([(-7.3, 8.3), (-11.35, 8.45), (-11.35, 11.2), (-10.6, 12.05), (-6.85, 12.0)]), POL["torreao_norte"], C.Z_TORREOES, Z_PEIT_TORREOES, 0.62, 0, 1, dict(amei_torreoes, larg=0.62, canto=0.75))  # frente curta (2,75 m): merlões mais estreitos para as ameias terem c. 0,33 m (foto 30)
    # muro da porta: um merlão a meio, por cima do arco, e o parapeito. Revisão do perito (fotos 09, 10 e 12): prisma
    # de 0,7 m com remate piramidal de 4 faces (c. 1,5 m ao todo)
    # volta 1 de 2026 (G04; fotos 30, 32 e 19): nas duas fotos de fora o fecho do arco fica a 0,59 da altura do
    # peitoril acima da soleira; peitoril a 387,95 m (na 0.8, 388,55 m) e merlão de c. 1,65 m (corpo de 0,9 m e
    # remate de 0,75 m) com a ponta a 389,6 m, como na câmara V08 e na foto 19 de dentro
    n_m += parapeito(m, WL([(-7.3, 6.1), (-7.3, 8.3)]), POL["muro_porta"], C.Z_TORREOES, 387.95, 0.62, 0, 1, None)
    fpm = Plano(W(-7.3, 7.2), EV, n=-EU)
    merlao(m, [fpm.xy(-0.35, 0), fpm.xy(0.35, 0), fpm.xy(0.35, -0.62), fpm.xy(-0.35, -0.62)], 387.95, 388.85, 389.6, 4)
    # seteira na base do merlão: quadrada por fora (fotos 30, 32) e em arco por dentro (foto 19), escura e recuada
    nf = np.array([-EU[0], -EU[1], 0])
    z_s = 387.95
    m.face(orientar([fpm.p(-0.07, 0.02, z_s + 0.02), fpm.p(0.07, 0.02, z_s + 0.02), fpm.p(0.07, 0.02, z_s + 0.2), fpm.p(-0.07, 0.02, z_s + 0.2)], nf), 3)  # (volta 2: 2 cm, a 1,2 cm o tecnico.py dava faces coplanares)
    arco_s = [(-0.16, z_s + 0.02), (0.16, z_s + 0.02)] + [(0.16 * math.cos(a_), z_s + 0.26 + 0.16 * math.sin(a_)) for a_ in np.linspace(0, math.pi, 9)]
    m.face(orientar([fpm.p(s_, -0.62 - 0.02, z_) for s_, z_ in arco_s], -nf), 3)
    n_m += 1
    # ---- cerca (muralhas poente, norte, nascente e baluarte), em troços com o adarve de cada um
    cer = POL["cerca"]
    troco = {
        "poente": (shapely.Polygon(WL([(-8, 11.9), (-3.0, 11.9), (-3.0, 20.6), (-8, 20.6)])), C.Z_POENTE),
        "norte": (shapely.Polygon(WL([(-8, 20.6), (-3.0, 20.6), (-3.0, 18.5), (11.0, 18.5), (11.0, 24.4), (17, 18.0), (17, 31), (-8, 31)])), C.Z_NORTE),
        "nascente": (shapely.Polygon(WL([(8.0, 18.5), (11.0, 18.5), (11.0, 24.4), (17, 18.0), (17, 2.0), (8.0, 2.0)])), C.Z_NASCENTE),
    }
    for nome, (corte, z) in troco.items():
        g = cer.intersection(corte)
        for p in (g.geoms if hasattr(g, "geoms") else [g]):
            if p.geom_type == "Polygon" and p.area > 0.3:
                prisma_pol(m, p, zb["cerca"], z, 0, 1)
    # degraus entre os adarves: poente (386,95) -> norte (386,35) no canto NO
    # parapeitos
    n_m += parapeito(m, WL([(-6.85, 12.0), (-6.85, 15.3), (-6.45, 17.0), (-6.5, 18.4), (-6.2, 20.1)]), cer, C.Z_POENTE, 388.1, 0.65, 0, 1, amei_poente)
    parapeito(m, WL([(-6.2, 20.1), (-4.5, 22.1), (-3.7, 22.2), (-2.3, 23.3), (0.3, 24.0), (3.5, 25.1), (6.7, 26.3), (9.0, 26.9), (10.5, 27.8), (12.3, 28.3)]),
              cer, C.Z_NORTE, 387.25, 0.55, 0, 1, None)
    parapeito(m, WL([(12.3, 28.3), (14.3, 24.7), (15.9, 22.7), (14.7, 21.1), (13.7, 20.9), (11.7, 18.9)]), cer, C.Z_NORTE, 386.75, 0.5, 0, 1, None)
    parapeito(m, WL([(11.15, 18.9), (11.4, 15.2), (11.8, 13.0), (12.0, 10.7), (12.7, 8.9), (12.75, 6.1), (13.1, 5.3), (13.4, 4.2)]), cer, C.Z_NASCENTE, 386.4, 0.45, 0, 1, None)
    # degraus do torreão norte (387,58) para o adarve poente (386,95) (fotografia do adarve)
    for i in range(4):
        v0 = 12.0 + i * 0.3
        m.prisma(ccw(WL([(-6.2, v0), (-4.9, v0), (-4.9, v0 + 0.3), (-6.2, v0 + 0.3)])), C.Z_POENTE - 0.3, C.Z_TORREOES - (i + 1) * 0.63 / 4.2, 1, mat_topo=1)
    # muro fino a sudeste, do cunhal NE da torre ao cunhal SE da cerca, com o capeamento
    # (volta 2: sem a ponta que entrava na muralha nascente, cujo adarve está à mesma cota: os dois topos coplanares
    # piscavam, cantaria_lisa contra muro_topo)
    prisma_pol(m, POL["muro_se"].difference(cer), zb["muro_se"], C.Z_MURO_SE, 0, 2)
    ob = m.objeto("cerca", "cerca", GRUPOS["Muralhas"], uv=3.0, vcor=patine_muro)
    MEDIDAS["cerca"] = {"area_m2": round(POL_MON.area - POL_TORRE.area, 1), "merloes": n_m,
                        "adarves": {"torreoes": C.Z_TORREOES, "poente": C.Z_POENTE, "norte": C.Z_NORTE, "nascente": C.Z_NASCENTE}}
    return ob


def terraco():
    """Terraço de 384,1 m por dentro da muralha norte e banco ao longo da nascente; plataforma de lajes ao pé da
    face OSO da torre (384,0) e os alicerces a sul da torre (383,3), todos do LiDAR; e as escadas do pátio."""
    m = Malha(["muro", "muro_topo", "relva", "degraus", "ferro"])
    p = shapely.Polygon(WL(C.TERRACO)).buffer(0).difference(POL["cerca"].buffer(-0.02))
    for g in (p.geoms if hasattr(p, "geoms") else [p]):
        if g.area > 0.5:
            prisma_pol(m, g, chao_min(g, 0.5) - 0.6, C.Z_TERRACO, 0, 2)
    oso = shapely.Polygon(WL(C.TERRACO_OSO))
    prisma_pol(m, oso, chao_min(oso, 0.8) - 0.6, 384.0, 0, 1)
    al = shapely.Polygon(WL(C.ALICERCES))
    prisma_pol(m, al, chao_min(al, 0.8) - 0.4, 383.3, 0, 1)
    # muretes dos alicerces (fotografias de nascente: compartimentos de pedra a sul da torre)
    for a, b in (((-1.2, -7.6), (6.6, -7.6)), ((2.6, -9.3), (2.6, -5.9))):
        pa, pb = np.array(W(*a)), np.array(W(*b))
        t = unit(pb - pa)
        nn = np.array([-t[1], t[0]]) * 0.25
        m.prisma(ccw([pa - nn, pb - nn, pb + nn, pa + nn]), 383.0, 383.75, 0, mat_topo=1)
    # escadas (posições estimadas onde o LiDAR mostra os degraus ou os patamares)
    # pátio -> terraço norte (degraus com corrimão nas fotografias de norte)
    degraus(m, W(3.0, 16.9), W(3.0, 19.45), 1.1, 382.3, C.Z_TERRACO, 10, 3, fundo=380.8)
    # terraço -> adarve norte, encostada à face de dentro da muralha (LiDAR: degraus a 385,6–386,0 em u -2)
    degraus(m, W(0.6, 19.15), W(-3.0, 19.15), 0.85, C.Z_TERRACO, C.Z_NORTE, 13, 3)
    # pátio -> banco nascente -> adarve nascente (LiDAR: rampa de degraus a v 6 entre 384,1 e 386,0)
    degraus(m, W(7.1, 4.95), W(8.6, 4.95), 0.8, 382.85, C.Z_TERRACO, 7, 3)
    degraus(m, W(9.1, 5.55), W(11.25, 5.55), 0.8, C.Z_TERRACO, C.Z_NASCENTE, 10, 3)
    # pátio -> terraço, ao longo da muralha poente (LiDAR: patamar de 383,8 m em u -4)
    degraus(m, W(-3.8, 12.6), W(-3.8, 17.4), 0.9, 382.95, C.Z_TERRACO, 7, 3)
    # (volta 1 de 2026: o corrimão assenta no bordo dos degraus, u = 3,45, e passa a guarda de cabos como as outras
    # escadas do pátio: as barras soltas do corrimão davam peças a flutuar no técnico)
    guarda(m, [(*W(3.45, 17.05), 382.45), (*W(3.45, 19.3), C.Z_TERRACO - 0.02)], 4, alt=0.9, passo=1.1, r=0.02, travessas=(), cabos=3)
    m.objeto("terracos", "cerca", GRUPOS["Muralhas"], uv=2.0, vcor=patine_muro)
    # Guarda de cabos do adarve poente, do lado do pátio, e das duas escadas de pedra que lhe dão acesso (revisão do
    # perito, 16 nov.; foto do Tiago 6c4dba03): prumos finos de inox a cada 2 m, corrimão a 1,0 m e 3 cabos.
    g = Malha(["inox"])
    cer = POL["cerca"]
    borda = []
    for v in np.arange(12.9, 20.31, 0.4):  # bordo de dentro do adarve poente: o último u dentro da cerca
        us = [u for u in np.arange(-8.0, -2.99, 0.05) if cer.contains(shapely.Point(*W(u, v)))]
        if us:
            borda.append((*W(max(us) - 0.06, v), C.Z_POENTE))
    if len(borda) > 2:
        guarda(g, borda, 0, alt=1.0, passo=2.0, r=0.02, travessas=(), cabos=3)
    guarda(g, [(*W(-3.3, 12.6), 382.95), (*W(-3.3, 17.4), C.Z_TERRACO)], 0, alt=1.0, passo=1.6, r=0.02, travessas=(), cabos=3)
    guarda(g, [(*W(0.6, 18.68), C.Z_TERRACO), (*W(-3.0, 18.68), C.Z_NORTE)], 0, alt=1.0, passo=1.6, r=0.02, travessas=(), cabos=3)
    g.objeto("guardas_adarve", "cerca", GRUPOS["Muralhas"], uv=None)
    MEDIDAS["guardas_adarve"] = {"poente_m": round(float(np.sum(np.linalg.norm(np.diff(np.array(borda)[:, :2], axis=0), axis=1))), 1) if len(borda) > 1 else 0}


# ---------------------------------------------------------------- porta do castelo

def porta():
    """A porta, entre os torreões, no muro recuado (u -7,3 a -5,1): arco quebrado de 1,55 m de vão com aduelas, a
    porta de duas folhas de madeira verde abertas para dentro, e por dentro um arco mais largo (fotografias de fora
    e de dentro). Soleira a 383,1 m (LiDAR)."""
    m = Malha(["muro", "aduelas", "intradorso", "madeira_verde", "ferro", "sombra", "muro_topo"])
    z_sol = Z_SOL_PORTA
    fo = Plano(W(-7.3, 7.2), EV, n=-EU)           # face de fora do muro da porta (s = v - 7,2)
    fi = Plano(W(-5.1, 7.2), -EV, n=EU)           # face de dentro (s = -(v - 7,2))
    # volta 1 de 2026 (G03, G04; fotos 30, 32, 19, 20): vão de fora de 1,70 × 2,64 m (o arco enche quase toda a
    # largura da passagem, com o anel de aduelas estreito); por dentro um arco de 2,15 m, alto e de volta mais
    # aberta (quase de volta perfeita), com o fecho a c. 386,8 m
    # (ponto de controlo: fecho a 2,8 m da soleira, 0,59 da altura do peitoril nas fotos 30 e 32; arco quebrado
    # bem marcado, arranque a 1,6 m)
    w_o, h_o, r_o = 1.70, 1.60, 0.75               # vão de fora: largura, arranque do arco e raio (× largura)
    w_i, h_i, r_i = 2.15, 2.50, 0.55               # arco de dentro
    c_o = ogiva(0.0, w_o, z_sol, h_o, k=8, raio=r_o)
    c_i = ogiva(0.0, w_i, z_sol, h_i, k=8, raio=r_i)
    meia = 1.1
    zt = C.Z_TORREOES
    painel(m, fo, [(-meia, z_sol - 1.2), (meia, z_sol - 1.2), (meia, zt), (-meia, zt)], [c_o], 0)
    painel(m, fi, [(-meia, z_sol - 1.2), (meia, z_sol - 1.2), (meia, zt), (-meia, zt)], [c_i], 0)
    # o vão de fora tem 0,7 m de fundo; a seguir abre para o arco de dentro (derrame)
    prof = 2.2
    tunel(m, fo, c_o, 0.0, -0.7, 2)
    # degrau entre os dois contornos, a 0,7 m: face de muro com o furo do vão de fora
    c_i_espelho = [(-s, z) for s, z in c_i]
    c_i_fo = [(s, z) for s, z in c_i]  # o mesmo contorno visto da face de fora (simétrico)
    painel(m, Plano(fo.xy(0, -0.7), -fo.t, n=fo.n * -1.0), [(s, z) for s, z in c_i_espelho], [[(-s, z) for s, z in c_o]], 0)
    tunel(m, fo, c_i_fo, -0.7, -prof, 2)
    # chão da passagem (lajes)
    m.face(orientar([(*fo.xy(-w_i / 2, -0.7), z_sol), (*fo.xy(w_i / 2, -0.7), z_sol), (*fo.xy(w_i / 2, -prof), z_sol), (*fo.xy(-w_i / 2, -prof), z_sol)], np.array([0, 0, 1.0])), 6)
    m.face(orientar([(*fo.xy(-w_o / 2, 0), z_sol), (*fo.xy(w_o / 2, 0), z_sol), (*fo.xy(w_o / 2, -0.7), z_sol), (*fo.xy(-w_o / 2, -0.7), z_sol)], np.array([0, 0, 1.0])), 6)
    # aduelas do arco de fora
    arco_o = [p for p in c_o if p[1] >= z_sol + h_o - 1e-6]
    ANEL = 0.24
    anel_aduelas(m, fo, arco_o, ANEL, 0.05, 1)
    # arco de descarga rente, por cima do anel (foto 30): mesmos centros, raio maior
    r_d = r_o * w_o + ANEL + 0.02
    c_d = ogiva(0.0, w_o + 2 * (ANEL + 0.02), z_sol, h_o, k=8, raio=r_d / (w_o + 2 * (ANEL + 0.02)))
    anel_aduelas(m, fo, [p for p in c_d if p[1] >= z_sol + h_o - 1e-6], 0.22, 0.03, 1)
    for s0_, s1_ in ((-w_o / 2 - ANEL, -w_o / 2), (w_o / 2, w_o / 2 + ANEL)):
        for j in range(4):
            za_, zb_ = z_sol + h_o * j / 4 + 0.01, z_sol + h_o * (j + 1) / 4 - 0.01
            m.caixa_face(fo, s0_, s1_, 0.0, 0.05, za_, zb_, 1)
    # impostas
    for s_ in (-w_o / 2 - ANEL, w_o / 2):
        m.caixa_face(fo, s_, s_ + ANEL, 0.0, 0.09, z_sol + h_o - 0.14, z_sol + h_o, 1)
    # portas de duas folhas de madeira verde, abertas para dentro e encostadas às paredes da passagem (fotografia de
    # frente fa66: vê-se a folha norte aberta e o céu pelo vão): perfil de cada folha = meio arco quebrado; ferragens
    arco_dir = [(s_, z_) for s_, z_ in c_o if s_ > -1e-6 and z_ >= z_sol + h_o - 1e-6]
    arco_dir.sort(key=lambda q: -q[0])
    ss_, zz_ = np.array([q[0] for q in arco_dir])[::-1], np.array([q[1] for q in arco_dir])[::-1]
    # volta 2 de 2026 (revisão 1, G05): as folhas abrem mais 20° (110° em vez de 90°), encostadas às paredes do arco
    # de dentro como na foto 19; para caberem na passagem de 2,15 m sem lhe entrar, as dobradiças passam para o
    # degrau entre o vão de fora e o arco de dentro (a 0,72 m da face, antes a 0,30 m, onde a folha aberta para lá
    # dos 90° entrava na ombreira do vão de 1,70 m) e as folhas ficam com 0,73 m (antes 0,78 m)
    dp, folga, esp = -0.72, 0.10, 0.06
    abre = math.radians(20.0)                 # para lá dos 90°, para a parede
    lw = w_o / 2 - folga - 0.02
    for lado in (-1, 1):
        dobr = fo.xy(lado * (w_o / 2 - folga), dp)
        nc = -lado * fo.t                     # para o meio da passagem
        t_fl = math.cos(abre) * -fo.n + math.sin(abre) * lado * fo.t
        n_fl = math.cos(abre) * nc + math.sin(abre) * -fo.n
        fl = Plano(dobr, t_fl, n=n_fl)        # s' = da dobradiça para dentro do castelo
        sp = np.linspace(0, lw, 9)
        topo = np.interp(w_o / 2 - folga - sp, ss_, zz_) - 0.03
        cont = [(0.0, z_sol + 0.02)] + [(float(sp[-1]), z_sol + 0.02)] + [(float(a_), float(b_)) for a_, b_ in zip(sp[::-1], topo[::-1])]
        painel(m, fl, cont, (), 3)
        fl_b = Plano(fl.xy(0, -esp), t_fl, n=-n_fl)
        painel(m, fl_b, cont, (), 3)
        tunel(m, fl, cont, 0.0, -esp, 3)
        # ferragens: duas barras, a fechadura junto ao bordo livre, a junta das tábuas
        for z_ in (z_sol + 0.45, z_sol + 1.45):
            m.caixa_face(fl, 0.03, lw - 0.03, 0.003, 0.025, z_, z_ + 0.07, 4)
        for sv in (0.2, 0.4, 0.6):
            if sv < lw - 0.05:
                m.caixa_face(fl, sv - 0.01, sv + 0.01, 0.003, 0.013, z_sol + 0.05, float(np.interp(sv, sp, topo)) - 0.06, 5)
        # travejamento: três cruzes de Santo André por folha, em travessas de 12 cm salientes nas duas faces
        # (revisão do perito, 16 nov.; image 12)
        za_, zt_ = z_sol + 0.1, float(np.min(topo)) - 0.08
        for k in range(3):
            z0_, z1_ = za_ + (zt_ - za_) * k / 3, za_ + (zt_ - za_) * (k + 1) / 3
            for (s0_, q0_), (s1_, q1_) in (((0.06, z0_), (lw - 0.06, z1_)), ((0.06, z1_), (lw - 0.06, z0_))):
                barra(m, (*fl.xy(s0_, -esp / 2), q0_), (*fl.xy(s1_, -esp / 2), q1_), 0.05, 3)
        if lado > 0:
            m.caixa_face(fl, lw - 0.2, lw - 0.04, 0.003, 0.038, z_sol + 1.0, z_sol + 1.3, 4)
        # gonzos: chumbados no topo da ombreira do vão de fora (s = ±0,85 m, até 0,70 m de fundo), com o pião no
        # bordo da folha (volta 2: as dobradiças mudaram de sítio)
        sa_, sb_ = sorted((lado * (w_o / 2 - folga - 0.01), lado * (w_o / 2 + 0.01)))
        for z_ in (z_sol + 0.4, z_sol + 1.5):
            m.caixa_face(fo, sa_, sb_, dp - 0.025, -0.66, z_, z_ + 0.08, 4)
    m.objeto("porta", "porta", GRUPOS["Muralhas"], uv=2.5, vcor=patine_muro)
    MEDIDAS["porta"] = {"soleira": z_sol, "vao_fora": [w_o, round(c_o[len(c_o) // 2 + 4][1] - z_sol, 2)], "vao_dentro": w_i}
    return fo, z_sol


def escadaria_porta(z_sol):
    """Escadaria de granito da encosta para a porta, entre os torreões (LiDAR: de 380,55 m em u -15,5 a 383,1 m na
    soleira; fotografias: lanço de baixo mais largo, patamar e lanço de cima), e o penedo arredondado encostado ao
    torreão sul (fotografias; LiDAR: o alto do penedo a 385,9 m)."""
    m = Malha(["degraus"])
    vc = 7.35
    degraus(m, W(-15.6, vc), W(-12.4, vc), 2.4, 380.55, 381.65, 5, 0, fundo=379.6)
    m.prisma(ccw(WL([(-12.4, vc - 1.2), (-11.0, vc - 1.2), (-11.0, vc + 1.2), (-12.4, vc + 1.2)])), 379.8, 381.65, 0, mat_topo=0)
    degraus(m, W(-11.0, vc), W(-7.3, vc), 1.7, 381.65, z_sol, 8, 0, fundo=380.8)
    m.objeto("escadaria_porta", "porta", GRUPOS["Muralhas"], uv=1.5, vcor=patine_muro)
    # penedo: bola de granito (tor) encostada à frente do torreão sul, à direita da escadaria vista de fora
    # volta 2 de 2026 (revisão 1, G07): na volta 1 era um ovo liso e baixo (alto a 383,9 m, abaixo dos 384,6–385,9
    # m da condição) com o meio a 0,9 m do chão e a barriga por cima do chão. Agora: 3,2 × 4,3 m, alto a c. 385,0 m
    # do lado sul (LiDAR: 384,5–385,6 m em u -12,5…-13, v 2,5–3,5), um pouco mais baixo junto à escada, com o bordo
    # norte encostado ao flanco da escadaria (foto 30);
    # assenta largo no chão (sem barriga), com faces achatadas e uma fenda, como os penedos das fotos 30, 31 e 32
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=5, radius=1.0)
    c = np.array([*W(-11.5, 4.6), 382.35])
    ang = math.radians(90 - C.ROT_TORRE)
    # cortes planos (faces achatadas do granito) e a fenda: (normal em (u, v, z), distância, força)
    cortes = [((-0.55, -0.35, 0.76), 0.80, 0.65), ((-0.85, 0.30, 0.20), 0.86, 0.55), ((0.10, 0.75, 0.45), 0.84, 0.60),
              ((-0.30, -0.90, 0.10), 0.88, 0.50)]
    fenda_n = unit(np.array([0.15, 0.95, -0.25]))
    for vt in bm.verts:
        p = np.array(vt.co[:])
        r = (1.0 + 0.09 * math.sin(3 * p[0] + 1.3) * math.cos(2 * p[1]) + 0.06 * math.sin(5 * p[2] + p[0])
             + 0.035 * math.cos(9 * p[1] - 2 * p[2] + 0.7) + 0.02 * math.sin(14 * p[0] + 11 * p[2]))
        p = p * r
        for n_, d_, f_ in cortes:
            n_ = unit(np.array(n_))
            e_ = float(np.dot(p, n_)) - d_
            if e_ > 0:
                p = p - n_ * e_ * f_
        # fenda: sulco estreito, mais fundo em cima
        dd = abs(float(np.dot(p, fenda_n)) + 0.18)
        if dd < 0.07 and p[2] > -0.2:
            p = p * (1 - 0.06 * (1 - dd / 0.07))
        q = p * np.array([1.6, 2.1, 2.4])
        if q[2] < 0:   # assenta largo: sem barriga por cima do chão
            q[:2] *= min(1.25, (1 - min(p[2] ** 2, 0.9)) ** -0.35)
        if q[2] > 1.9:   # alto arredondado e achatado (fotos 30, 32)
            q[2] = 1.9 + 0.35 * (q[2] - 1.9)
        # sobe para sul e para o torreão; desce para a escada e para fora (o alto da foto 30 fica por trás)
        q[2] += (-0.40 * q[1] + 0.10 * q[0]) * float(np.clip((q[2] + 1.0) / 3.0, 0, 1))
        x_ = q[0] * math.cos(ang) - q[1] * math.sin(ang)
        y_ = q[0] * math.sin(ang) + q[1] * math.cos(ang)
        vt.co = (c[0] + x_, c[1] + y_, c[2] + max(q[2], -2.0))
    me = bpy.data.meshes.new("penedo")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(MATS["penedo"])
    me.shade_smooth()
    ob = bpy.data.objects.new("penedo", me)
    bpy.context.scene.collection.objects.link(ob)
    ob["elemento"] = "porta"
    ob.parent = GRUPOS["Muralhas"]
    # UV contínua (arranjo pós-revisão 2, G07): a projeção por face (uv_mundo) partia a textura em triângulos
    # nas faces da icosfera; agora cilíndrica à volta do centro do penedo (perímetro e altura em metros / 3 m)
    lv = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", lv)
    cv_ = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", cv_)
    cv_ = cv_.reshape(-1, 3)[lv]
    ang_ = np.arctan2(cv_[:, 1] - c[1], cv_[:, 0] - c[0])
    uvl = me.uv_layers.new(name="UVMap")
    uv_ = np.stack([ang_ * 2.3 / 3.0, (cv_[:, 2] - c[2]) / 3.0], 1)
    # a costura em ±180°: as faces que a atravessam levam o ângulo para o mesmo lado
    pi_ = np.empty(len(me.polygons), dtype=np.int64); me.polygons.foreach_get("loop_start", pi_)
    pt_ = np.empty(len(me.polygons), dtype=np.int64); me.polygons.foreach_get("loop_total", pt_)
    for i0, nt in zip(pi_, pt_):
        a_ = ang_[i0:i0 + nt]
        if a_.max() - a_.min() > math.pi:
            uv_[i0:i0 + nt, 0] = np.where(a_ < 0, a_ + 2 * math.pi, a_) * 2.3 / 3.0
    uvl.data.foreach_set("uv", uv_.astype(np.float32).ravel())
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    g = fbm(co[:, 0] * 2 + 50, co[:, 1] * 2 + co[:, 2], 1.5, 9)
    g2 = fbm(co[:, 0] * 6 + 9, co[:, 1] * 6 - co[:, 2] * 3, 1.0, 21)
    # volta 1 de 2026 (G07): granito cinzento (M07 escurecida) com líquen claro e manchas de musgo, menos verde
    # volta 2 (G07, G15): mais contraste, como nas fotos 30 e 32: manchas de líquen negro e pintas brancas
    g3 = fbm(co[:, 0] * 3 - 40, co[:, 1] * 3 + co[:, 2] * 2, 1.0, 33)
    cv = np.array([0.175, 0.172, 0.160])[None, :] * (0.70 + 0.60 * g)[:, None]   # arranjo pós-revisão 2 (G07): mais escuro              # granito cinzento (× textura)
    g4 = fbm(co[:, 0] * 9 + 3, co[:, 1] * 9 + co[:, 2] * 7, 1.0, 45)
    cv = np.where((g2 > 0.60)[:, None], cv * 2.0, cv)
    cv = np.where((g4 > 0.66)[:, None], np.array([0.62, 0.62, 0.56])[None, :], cv)   # pintas de líquen branco (foto 30)
    cv = np.where((g4 < 0.30)[:, None], cv * 0.45, cv)                                 # líquen negro                                    # manchas de líquen claro
    cv = cv * (1 - 0.55 * np.clip((0.45 - g3) / 0.08, 0, 1))[:, None]                     # líquen negro e escorrências
    musgo = np.clip(np.clip((co[:, 2] - (c[2] - 0.6)) / 1.2, 0, 1) * 0.35 + (0.42 - g2) * 1.6, 0, 0.5)  # musgo por cima (fotos 30, 31)
    cv = cv * (1 - musgo)[:, None] + np.array([0.24, 0.27, 0.14])[None, :] * (0.8 + 0.4 * g2)[:, None] * musgo[:, None]
    at = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    at.data.foreach_set("color", np.concatenate([np.clip(cv, 0, 1), np.ones((len(cv), 1))], 1).astype(np.float32).ravel())


# ---------------------------------------------------------------- santuário

_ai = math.radians(C.IGREJA_AZ)
ES = np.array([math.sin(_ai), math.cos(_ai)])     # ao longo da nave, para norte (altar-mor)
EQ = np.array([math.cos(_ai), -math.sin(_ai)])    # para ENE
IC = np.array(C.IGREJA_C)


def S(s, q):
    return IC + ES * s + EQ * q


def SL(pts):
    return [tuple(S(*p)) for p in pts]


def telhado_2aguas(m, s0, s1, q_meia, z_beir, z_cume, mat, beir=0.35, empena=(True, True)):
    """Duas águas ao longo de s, com beiral; e os oitões (empenas) nas pontas."""
    for lado in (-1, 1):
        a = S(s0 - 0.15, 0.0)
        b = S(s1 + 0.15, 0.0)
        c_ = S(s1 + 0.15, lado * (q_meia + beir))
        d = S(s0 - 0.15, lado * (q_meia + beir))
        zb = z_beir - beir * (z_cume - z_beir) / q_meia
        m.face(orientar([(*a, z_cume), (*b, z_cume), (*c_, zb), (*d, zb)], np.array([0, 0, 1.0])), mat)
        m.face(orientar([(*a, z_cume - 0.12), (*b, z_cume - 0.12), (*c_, zb - 0.12), (*d, zb - 0.12)], np.array([0, 0, -1.0])), mat)
        m.face([(*d, zb - 0.12), (*c_, zb - 0.12), (*c_, zb), (*d, zb)], mat)
    m.barra((*S(s0 - 0.15, 0), z_cume + 0.04), (*S(s1 + 0.15, 0), z_cume + 0.04), 0.09, "cumeeira_igreja", k=5)


def orientar2(cont):
    """Contorno (s, z) no sentido anti-horário (para painel e tunel)."""
    c = list(cont)
    a = sum(x0 * z1 - x1 * z0 for (x0, z0), (x1, z1) in zip(c, c[1:] + c[:1]))
    return c if a > 0 else c[::-1]


def relevo(m, f, cont, d0, d1, mat):
    """Peça em relevo na fachada: o contorno (s, z) extrudido de d0 a d1 para fora, com a face da frente."""
    painel(m, f, cont, (), mat, d=d1)
    tunel(m, f, cont, d0, d1, mat)


def faixa_arco(m, f, arco, alt, d0, d1, mat):
    """Moldura ao longo de uma linha (s, z) (arco de frontão): faixa de altura alt por cima da linha, de d0 a d1."""
    for (sa, za), (sb, zb) in zip(arco[:-1], arco[1:]):
        relevo(m, f, orientar2([(sa, za), (sb, zb), (sb, zb + alt), (sa, za + alt)]), d0, d1, mat)


def disco_f(m, f, s, z, r, d0, d1, mat, k=12):
    """Disco de eixo normal à fachada (volutas, rosetas), de d0 a d1, com a face da frente."""
    a = np.linspace(0, 2 * math.pi, k, endpoint=False)
    relevo(m, f, [(s + r * math.cos(t), z + r * math.sin(t)) for t in a], d0, d1, mat)


def torneado(m, c, perfil, mat, k=12):
    """Peça torneada de eixo vertical (urnas, balaústres, pináculos): perfil = [(z, raio)] de baixo para cima."""
    for (z0, r0), (z1, r1) in zip(perfil[:-1], perfil[1:]):
        if z1 - z0 < 1e-6:   # degrau horizontal: anel
            if abs(r1 - r0) > 1e-6:
                m.cilindro(c, max(r0, r1), z0, z0 + 0.005, mat, k=k, topo=False, r1=min(r0, r1))
            continue
        m.cilindro(c, r0, z0, z1, mat, k=k, topo=False, r1=r1)
    zt, rt = perfil[-1]
    if rt > 0.01:
        m.cilindro(c, rt, zt, zt + 0.01, mat, k=k, topo=True, r1=rt * 0.6)


def ameias_cornija(m, s0, s1, q, z, passo=0.85, mat=0):
    """Cornija ameada (fotografias de nascente): pequenos merlões piramidais sobre a cornija."""
    n = max(2, int(round((s1 - s0) / passo)))
    for s in np.linspace(s0 + 0.2, s1 - 0.2, n + 1):
        base = SL([(s - 0.16, q - 0.16), (s + 0.16, q - 0.16), (s + 0.16, q + 0.16), (s - 0.16, q + 0.16)])
        m.prisma(ccw(base), z, z + 0.28, mat, topo=False)
        m.piramide([np.array(p) for p in ccw(base)], z + 0.28, z + 0.62, mat)


def santuario():
    """O Santuário de Nossa Senhora do Pilar (1680), com as medidas do LiDAR: nave de 19,2 × 10,8 m (paredes), cume
    a 390,5 m e beirais a c. 386,5 m; capela-mor a norte (7 × 9,7 m, cume a 386,6 m) com telhado de três águas;
    sacristia a poente da capela-mor (água única de 383,7 a 381,6 m); adro a sul com escadas. A fachada sul segue a
    fotografia de frente: cunhais em pilastra com pináculos, frontão triangular com a cruz, nicho com a imagem
    entre as duas janelas de cima, porta ao meio e duas janelas de baixo."""
    m = Malha(["cantaria_igreja", "molduras_igreja", "telha", "sombra", "vidro", "madeira_igreja", "imagem", "ferro",
               "cunhais_igreja", "retabulo", "fundo_nicho", "cumeeira_igreja"])
    z_chao = 377.95                      # adro e soleira (LiDAR)
    z_fund = 376.0
    s_f, s_n = -9.6, 9.6                 # fachada e parede norte da nave
    qm = 5.4                             # meia largura da nave (paredes)
    z_corn = 386.2
    # ---- fachada (sul), medida na fotografia de frente (c. 37 px por metro na fachada de 10,8 m)
    ff = Plano(S(s_f, 0), EQ, n=-ES)     # fachada: s = q, d para fora (sul)
    JAN = [(-2.7, 378.75, 380.4), (2.7, 378.75, 380.4), (-2.65, 382.3, 384.0), (2.65, 382.3, 384.0)]
    furos = [reto(0.0, 1.75, z_chao, 380.85)] + [reto(q_, 1.15, a_, b_) for q_, a_, b_ in JAN]
    painel(m, ff, [(-qm, z_fund), (qm, z_fund), (qm, z_corn), (-qm, z_corn)], furos, 0)
    # porta: folhas de madeira com almofadas e, à volta, a moldura, as pilastras com capitel, o friso com a
    # mísula ao meio, a cornija e o frontão INTERROMPIDO de volutas com a concha ao meio (ponto de controlo da volta 1,
    # G14; fotos 46 e 47, c. 88 px por metro na 46: a verga da porta a 380,85 m)
    tunel(m, ff, furos[0], 0.0, -0.45, 1)
    painel(m, ff, furos[0], (), 5, d=-0.45)
    for lado in (-1, 1):
        for j in range(4):   # quatro almofadas por folha (foto 47)
            za_ = z_chao + 0.22 + j * 0.66
            m.caixa_face(ff, *sorted((lado * 0.14, lado * 0.74)), -0.45, -0.41, za_, za_ + 0.52, 5)
    m.caixa_face(ff, -0.03, 0.03, -0.45, -0.40, z_chao, 380.85, 7)
    for lado in (-1, 1):
        m.caixa_face(ff, *sorted((lado * 0.875, lado * 1.08)), 0.0, 0.10, z_chao, 381.08, 1)     # moldura
        m.caixa_face(ff, *sorted((lado * 1.08, lado * 1.62)), 0.0, 0.16, z_chao + 0.4, 381.08, 1)   # pilastra
        m.caixa_face(ff, *sorted((lado * 1.03, lado * 1.67)), 0.0, 0.22, z_chao, z_chao + 0.4, 1)    # base
        m.caixa_face(ff, *sorted((lado * 1.02, lado * 1.68)), 0.0, 0.20, 381.08, 381.25, 1)          # capitel
        m.caixa_face(ff, *sorted((lado * 0.98, lado * 1.72)), 0.0, 0.26, 381.25, 381.45, 1)
    m.caixa_face(ff, -0.875, 0.875, 0.0, 0.10, 380.85, 381.08, 1)                                    # verga
    m.caixa_face(ff, -1.62, 1.62, 0.0, 0.12, 381.45, 381.80, 1)                                      # friso
    m.caixa_face(ff, -0.22, 0.22, 0.0, 0.26, 381.38, 381.80, 9)                                      # mísula
    m.caixa_face(ff, -1.95, 1.95, 0.0, 0.30, 381.80, 381.95, 1)                                      # cornija
    m.caixa_face(ff, -2.02, 2.02, 0.0, 0.36, 381.95, 382.10, 1)
    for lado in (-1, 1):
        # meio arco abatido de cada lado, da ponta da cornija (382,12) à voluta (382,95), e o tímpano por baixo
        ss = np.linspace(1.95, 0.62, 9)
        zz = 382.12 + 0.88 * np.sqrt(np.clip(1 - (ss / 1.95) ** 2, 0, 1))
        arco = [(lado * s_, z_) for s_, z_ in zip(ss, zz)]
        faixa_arco(m, ff, arco, 0.16, 0.05, 0.34, 1)
        relevo(m, ff, orientar2([(lado * 1.95, 382.10)] + arco + [(lado * 0.62, 382.10)]), 0.0, 0.08, 1)
        disco_f(m, ff, lado * 0.62, 382.95, 0.17, 0.04, 0.34, 9)     # voluta
        disco_f(m, ff, lado * 0.62, 382.95, 0.08, 0.34, 0.38, 9)
    # concha (urna gomada) sobre um pedestal, ao meio do frontão interrompido; dela sobe o pendente torneado
    m.caixa_face(ff, -0.2, 0.2, 0.0, 0.32, 382.10, 382.40, 9)
    torneado(m, ff.xy(0.0, 0.2), [(382.40, 0.10), (382.50, 0.17), (382.62, 0.26), (382.85, 0.29), (383.05, 0.22),
                                  (383.18, 0.12), (383.25, 0.12)], 9)
    torneado(m, ff.xy(0.0, 0.18), [(383.25, 0.11), (383.35, 0.08), (383.60, 0.15), (384.00, 0.19), (384.30, 0.12),
                                   (384.45, 0.07), (384.55, 0.13), (384.62, 0.14), (384.62, 0.17), (384.83, 0.26)], 9)
    # janelas: vão com grade de pedra (fotografia: quadrícula clara), moldura, peitoril e cornija
    for q_, za, zb in JAN:
        c = reto(q_, 1.15, za, zb)
        tunel(m, ff, c, 0.0, -0.3, 1)
        painel(m, ff, c, (), 4, d=-0.3)
        sa, sb = q_ - 0.575, q_ + 0.575
        for k in range(1, 4):
            s_ = sa + 1.15 * k / 4
            m.caixa_face(ff, s_ - 0.025, s_ + 0.025, -0.14, -0.09, za, zb, 1, topo=False)
        for k in range(1, 5):
            z_ = za + (zb - za) * k / 5
            m.caixa_face(ff, sa, sb, -0.14, -0.09, z_ - 0.025, z_ + 0.025, 1)
        m.caixa_face(ff, sa - 0.17, sa, 0.0, 0.08, za, zb, 1)
        m.caixa_face(ff, sb, sb + 0.17, 0.0, 0.08, za, zb, 1)
        m.caixa_face(ff, sa - 0.17, sb + 0.17, 0.0, 0.08, zb, zb + 0.17, 1)
        m.caixa_face(ff, sa - 0.3, sb + 0.3, 0.0, 0.17, zb + 0.17, zb + 0.34, 1)   # cornija
        m.caixa_face(ff, sa - 0.22, sb + 0.22, 0.0, 0.14, za - 0.16, za, 1)        # peitoril
    # retábulo do nicho (ponto de controlo da volta 1, G14; foto 46): volutas pendentes, peanha, pilastras com capitel
    # dos dois lados do nicho de arco, volutas grandes de cada lado, entablamento e frontãozinho curvo por cima, a
    # imagem de Nossa Senhora; sem faixa corrida no eixo (só o pendente torneado que desce para a concha da porta)
    for lado in (-1, 1):
        m.caixa_face(ff, *sorted((lado * 0.45, lado * 1.05)), 0.0, 0.12, 384.62, 384.83, 9)
        disco_f(m, ff, lado * 0.62, 384.58, 0.15, 0.0, 0.20, 9)
        disco_f(m, ff, lado * 0.95, 384.62, 0.11, 0.0, 0.18, 9)
    m.caixa_face(ff, -1.30, 1.30, 0.0, 0.36, 384.83, 385.05, 9)                                     # peanha
    m.caixa_face(ff, -1.45, 1.45, 0.0, 0.42, 385.05, 385.22, 9)
    nicho = redondo(0.0, 0.88, 385.22, 1.50, k=12)                                                 # 0,88 × 1,94 m
    painel(m, ff, [(-0.92, 385.22), (0.92, 385.22), (0.92, 387.55), (-0.92, 387.55)], [nicho], 9, d=0.22)
    tunel(m, ff, [(-0.92, 385.22), (0.92, 385.22), (0.92, 387.55), (-0.92, 387.55)], 0.0, 0.22, 9)
    tunel(m, ff, nicho, 0.22, 0.02, 9)
    painel(m, ff, nicho, (), 10, d=0.02)                                                           # fundo do nicho
    for lado in (-1, 1):
        m.caixa_face(ff, *sorted((lado * 0.50, lado * 0.88)), 0.22, 0.30, 385.22, 387.38, 9)     # pilastras
        m.caixa_face(ff, *sorted((lado * 0.46, lado * 0.94)), 0.0, 0.34, 387.38, 387.55, 9)      # capitéis
        relevo(m, ff, orientar2([(lado * 0.92, 385.22), (lado * 1.55, 385.22), (lado * 1.70, 385.38), (lado * 1.66, 385.56),
                                 (lado * 1.42, 385.60), (lado * 1.18, 385.80), (lado * 1.02, 386.10), (lado * 0.92, 386.35)]),
               0.0, 0.16, 9)                                                                      # voluta grande
        disco_f(m, ff, lado * 1.52, 385.42, 0.16, 0.0, 0.22, 9)
    m.caixa_face(ff, -1.15, 1.15, 0.0, 0.28, 387.55, 387.84, 9)                                     # friso
    m.caixa_face(ff, -1.35, 1.35, 0.0, 0.36, 387.84, 388.00, 9)                                     # cornija
    ss = np.linspace(-1.2, 1.2, 13)
    arco = [(s_, 388.0 + 0.6 * math.sqrt(max(0.0, 1 - (s_ / 1.2) ** 2))) for s_ in ss]
    faixa_arco(m, ff, arco, 0.14, 0.0, 0.32, 9)                                                     # frontãozinho curvo
    relevo(m, ff, orientar2(arco), 0.0, 0.10, 9)
    pi = ff.xy(0.0, 0.16)
    m.cilindro(pi, 0.21, 385.24, 386.30, 6, k=10, r1=0.13)    # a imagem (manto)
    m.cilindro(pi, 0.09, 386.30, 386.52, 6, k=8)
    m.cilindro(pi, 0.11, 386.52, 386.62, 6, k=8, r1=0.04)     # coroa
    # pilastras dos cunhais com capitel e embasamento
    for sgn in (-1, 1):
        q0_, q1_ = sorted((sgn * (qm - 0.92), sgn * (qm + 0.02)))
        m.caixa_face(ff, q0_, q1_, 0.0, 0.18, z_fund, z_corn - 0.35, 8)
        m.caixa_face(ff, q0_ - 0.06, q1_ + 0.06, 0.0, 0.26, z_corn - 0.35, z_corn - 0.15, 8)
        m.caixa_face(ff, q0_ - 0.06, q1_ + 0.06, 0.0, 0.26, z_fund, z_chao + 0.4, 8)
    m.caixa_face(ff, -qm, qm, 0.0, 0.1, z_fund, z_chao + 0.3, 1)
    # paredes laterais e de trás da nave
    fe = Plano(S(0, qm), ES, n=EQ)       # nascente (s = s da nave)
    fw = Plano(S(0, -qm), -ES, n=-EQ)    # poente (s = -s)
    fn = Plano(S(s_n, 0), -EQ, n=ES)     # norte (s = -q)
    furos_e = [reto(-4.2, 1.3, 378.1, 380.9), reto(-6.0, 0.95, 383.0, 384.6), reto(1.5, 0.95, 383.0, 384.6), reto(6.0, 0.95, 383.0, 384.6)]
    furos_w = [reto(-(-6.0), 0.95, 383.0, 384.6), reto(-1.5, 0.95, 383.0, 384.6), reto(-6.0, 0.95, 383.0, 384.6)]
    for f, fur in ((fe, furos_e), (fw, furos_w)):
        painel(m, f, [(s_f, z_fund), (s_n, z_fund), (s_n, z_corn), (s_f, z_corn)] if f is fe else [(-s_n, z_fund), (-s_f, z_fund), (-s_f, z_corn), (-s_n, z_corn)], fur, 0)
        for j, c in enumerate(fur):
            tunel(m, f, c, 0.0, -0.35, 1)
            painel(m, f, c, (), 5 if (f is fe and j == 0) else 4, d=-0.35)
            sa, sb = min(p[0] for p in c) - 0.15, max(p[0] for p in c) + 0.15
            za, zb = min(p[1] for p in c), max(p[1] for p in c)
            m.caixa_face(f, sa, sb, 0.0, 0.05, zb, zb + 0.15, 1)
            m.caixa_face(f, sa, sa + 0.15, 0.0, 0.05, za, zb, 1)
            m.caixa_face(f, sb - 0.15, sb, 0.0, 0.05, za, zb, 1)
    painel(m, fn, [(-qm, z_fund), (qm, z_fund), (qm, z_corn), (-qm, z_corn)], [], 0)
    # cornija corrida e pilastras dos cunhais das paredes laterais
    for sgn in (-1, 1):
        q0, q1 = (qm, qm + 0.3) if sgn > 0 else (-qm - 0.3, -qm)
        m.prisma(ccw(SL([(s_f - 0.3, q0), (s_n + 0.3, q0), (s_n + 0.3, q1), (s_f - 0.3, q1)])), z_corn - 0.25, z_corn + 0.1, 1, mat_topo=1)
        ameias_cornija(m, s_f, s_n, sgn * (qm + 0.12), z_corn + 0.1, mat=1)
        for s_ in (s_f, s_n - 0.7):
            m.prisma(ccw(SL([(s_, sgn * qm - 0.01), (s_ + 0.7, sgn * qm - 0.01), (s_ + 0.7, sgn * (qm + 0.14)), (s_, sgn * (qm + 0.14))])), z_fund, z_corn - 0.25, 8, mat_topo=8)
    # (ponto de controlo da volta 1, G14: sem cornija contínua na base do frontão; só os capitéis dos cunhais)
    # ---- telhado da nave
    z_cume = 390.5
    telhado_2aguas(m, s_f + 0.05, s_n, qm + 0.3, z_corn + 0.12, z_cume, 2, beir=0.15)
    # oitão norte (parede acima da cornija, até ao telhado)
    m.face(orientar([(*S(s_n, -qm), z_corn), (*S(s_n, qm), z_corn), (*S(s_n, 0), z_cume - 0.1)], np.array([*ES, 0])), 0)
    # frontão da fachada (fotografia: vértice ao nível do cume, c. 390,6 m): tímpano, cornijas inclinadas,
    # pináculos sobre os capitéis dos cunhais e a cruz num pedestal
    z_ap = 390.7
    # (volta 1 de 2026: o tímpano começa na cota da parede, 386,2 m; sem a cornija corrida ficava uma fresta de 0,1 m)
    m.face(orientar([(*S(s_f, -qm), z_corn), (*S(s_f, qm), z_corn), (*S(s_f, 0), z_ap)], np.array([*-ES, 0])), 0)
    m.face(orientar([(*S(s_f + 0.6, -qm), z_corn + 0.1), (*S(s_f + 0.6, qm), z_corn + 0.1), (*S(s_f + 0.6, 0), z_ap)], np.array([*ES, 0])), 0)
    for sgn in (-1, 1):
        a, b = np.array([*S(s_f - 0.14, sgn * (qm + 0.25)), z_corn + 0.12]), np.array([*S(s_f - 0.14, 0), z_ap + 0.14])
        m.barra(a, b, 0.2, 1, k=4)
        p = S(s_f - 0.08, sgn * (qm - 0.45))
        m.prisma(ccw(SL([(s_f - 0.38, sgn * (qm - 0.78)), (s_f + 0.3, sgn * (qm - 0.78)), (s_f + 0.3, sgn * (qm - 0.12)), (s_f - 0.38, sgn * (qm - 0.12))])), z_corn + 0.1, z_corn + 0.95, 1, mat_topo=1)
        m.prisma(ccw(SL([(s_f - 0.45, sgn * (qm - 0.85)), (s_f + 0.37, sgn * (qm - 0.85)), (s_f + 0.37, sgn * (qm - 0.05)), (s_f - 0.45, sgn * (qm - 0.05))])), z_corn + 0.95, z_corn + 1.07, 1, mat_topo=1)
        # pináculo em urna com bola e chama sobre o pedestal (ponto de controlo da volta 1, G14; fotos 45 e 48)
        z_ = z_corn + 1.07
        torneado(m, p, [(z_, 0.16), (z_ + 0.10, 0.14), (z_ + 0.14, 0.20), (z_ + 0.30, 0.30), (z_ + 0.48, 0.30), (z_ + 0.62, 0.20),
                        (z_ + 0.70, 0.12), (z_ + 0.76, 0.12), (z_ + 0.80, 0.07), (z_ + 0.86, 0.12), (z_ + 0.98, 0.15),
                        (z_ + 1.10, 0.12), (z_ + 1.16, 0.06), (z_ + 1.25, 0.09), (z_ + 1.45, 0.07), (z_ + 1.72, 0.0)], 9)
    m.prisma(ccw(SL([(s_f - 0.2, -0.3), (s_f + 0.35, -0.3), (s_f + 0.35, 0.3), (s_f - 0.2, 0.3)])), z_ap - 0.2, z_ap + 0.4, 1, mat_topo=1)
    # cruz (volta 2 de 2026, revisão 1, técnico): os braços eram uma peça solta enfiada na haste, que o tecnico.py
    # dava às vezes como "a flutuar 1,48 m" (santuario_2); agora haste e braços em cinco blocos com os vértices
    # comuns, uma só peça ligada
    def bloco_cruz(q0, q1, z0, z1):
        m.prisma(ccw(SL([(s_f - 0.02, q0), (s_f + 0.12, q0), (s_f + 0.12, q1), (s_f - 0.02, q1)])), z0, z1, 1, mat_topo=1)
    bloco_cruz(-0.07, 0.07, z_ap + 0.4, 392.1)
    bloco_cruz(-0.07, 0.07, 392.1, 392.25)
    bloco_cruz(-0.07, 0.07, 392.25, 392.9)
    bloco_cruz(-0.4, -0.07, 392.1, 392.25)
    bloco_cruz(0.07, 0.4, 392.1, 392.25)
    # ---- capela-mor
    s_c0, s_c1, qc = s_n, 19.3, 3.5
    z_cc, z_ccume = 384.45, 386.6
    m.prisma(ccw(SL([(s_c0 - 0.2, -qc), (s_c1, -qc), (s_c1, qc), (s_c0 - 0.2, qc)])), z_fund, z_cc, 0, mat_topo=0)
    fc = Plano(S(14.5, qc), ES, n=EQ)
    for s_ in (12.2, 16.6):              # s da nave; no plano fc conta-se a partir de s = 14,5 (antes ficavam 14,5 m a norte, no terreiro)
        sf_ = s_ - 14.5
        c = reto(sf_, 0.85, 381.6, 383.0)
        painel(m, fc, c, (), 4, d=0.02)
        m.caixa_face(fc, sf_ - 0.58, sf_ + 0.58, 0.0, 0.06, 383.0, 383.15, 1)
    m.prisma(ccw(SL([(s_c0, -qc - 0.25), (s_c1 + 0.25, -qc - 0.25), (s_c1 + 0.25, qc + 0.25), (s_c0, qc + 0.25)])), z_cc - 0.2, z_cc + 0.08, 1, mat_topo=1)
    for sgn in (-1, 1):
        ameias_cornija(m, s_c0 + 0.3, s_c1, sgn * (qc + 0.1), z_cc + 0.08, mat=1)
    # telhado: duas águas com a ponta norte de três águas (fotografia de nascente)
    hw = qc + 0.45
    zb = z_cc + 0.05
    k = 2.2
    pa = S(s_c0, 0)
    pr = S(s_c1 + 0.45 - k, 0)
    cs = [S(s_c0, -hw), S(s_c1 + 0.45, -hw), S(s_c1 + 0.45, hw), S(s_c0, hw)]
    for f_ in ([(*cs[0], zb), (*cs[1], zb), (*pr, z_ccume), (*pa, z_ccume)], [(*cs[1], zb), (*cs[2], zb), (*pr, z_ccume)],
               [(*cs[2], zb), (*cs[3], zb), (*pa, z_ccume), (*pr, z_ccume)]):
        m.face(orientar(f_, np.array([0, 0, 1.0])), 2)
    m.face(orientar([(*cs[3], zb), (*cs[0], zb), (*pa, z_ccume)], np.array([*-ES, 0])), 0)
    m.barra((*pa, z_ccume + 0.04), (*pr, z_ccume + 0.04), 0.08, "cumeeira_igreja", k=5)
    # ---- sacristia (a poente da capela-mor, água única)
    s_s0, s_s1, q_s0, q_s1 = 11.6, 18.6, -8.6, -qc
    m.prisma(ccw(SL([(s_s0, q_s0), (s_s1, q_s0), (s_s1, q_s1), (s_s0, q_s1)])), z_fund, 381.3, 0, topo=False)
    for s_ in (s_s0, s_s1):
        m.face(orientar([(*S(s_, q_s0), 381.3), (*S(s_, q_s1), 381.3), (*S(s_, q_s1), 383.45)], np.array([*(ES if s_ > 15 else -ES), 0])), 0)
    m.face(orientar([(*S(s_s0 - 0.3, q_s0 - 0.35), 381.15), (*S(s_s1 + 0.3, q_s0 - 0.35), 381.15), (*S(s_s1 + 0.3, q_s1), 383.6), (*S(s_s0 - 0.3, q_s1), 383.6)], np.array([0, 0, 1.0])), 2)
    m.face(orientar([(*S(s_s0 - 0.3, q_s0 - 0.35), 381.03), (*S(s_s1 + 0.3, q_s0 - 0.35), 381.03), (*S(s_s1 + 0.3, q_s1), 383.48), (*S(s_s0 - 0.3, q_s1), 383.48)], np.array([0, 0, -1.0])), 2)
    fsw = Plano(S(15.0, q_s0), -ES, n=-EQ)
    for s_ in (13.3, 16.6):              # s da nave; no plano fsw (eixo -ES a partir de s = 15) é 15 - s (antes ficavam no terreiro)
        painel(m, fsw, reto(15.0 - s_, 0.7, 379.5, 380.6), (), 4, d=0.02)
    m.objeto("santuario", "santuario", GRUPOS["Santuario"], uv=3.0, vcor=patine_igreja)
    # ---- adro e escadas (LiDAR: adro a 377,95 m de s -9,6 a -13,4; degraus para sul até 377,2 m)
    ma = Malha(["degraus", "lajeado_adro"])
    # adro e escadaria larga, mais larga do que a fachada (fotografia de frente)
    adro = SL([(-12.9, -6.6), (s_f + 0.05, -6.6), (s_f + 0.05, 6.6), (-12.9, 6.6)])
    ma.prisma(ccw(adro), 376.0, z_chao, 0, mat_topo=1)
    degraus(ma, S(-14.6, 0.0), S(-12.9, 0.0), 14.6, 377.2, z_chao - 0.19, 4, 0, fundo=376.0)
    # degraus da porta lateral nascente (fotografia de nascente)
    pd = S(-4.2, qm)
    degraus(ma, S(-4.2, qm + 1.25), S(-4.2, qm + 0.02), 1.9, float(cota(*S(-4.2, qm + 1.5))), 378.1, 3, 0, fundo=376.4)
    ma.objeto("adro", "santuario", GRUPOS["Santuario"], uv=1.5, vcor=patine_muro)
    MEDIDAS["santuario"] = {"nave": [round(s_n - s_f, 2), 2 * qm], "cume_nave": z_cume, "cornija": z_corn, "frontao": z_ap,
                            "cruz": 393.0, "capela_mor": [round(s_c1 - s_c0, 2), 2 * qc], "cume_capela": z_ccume,
                            "adro": z_chao, "azimute_eixo": round(C.IGREJA_AZ % 360, 2)}


# ---------------------------------------------------------------- marcos do terreiro

def marcos():
    """Marcos de granito (pilaretes) no terreiro à frente do castelo (fotografias de nascente)."""
    m = Malha(["cantaria_lisa"])
    for p in ((-2.5, -12.5), (-0.5, -14.5), (1.8, -16.3), (4.2, -17.8), (-4.6, -10.6)):
        z = float(cota(*p))
        m.cilindro(p, 0.13, z - 0.2, z + 0.85, 0, k=8)
        m.cilindro(p, 0.13, z + 0.85, z + 1.0, 0, k=8, r1=0.04)
    m.objeto("marcos", "terreno", GRUPOS["Terreno"], uv=1.0)


# ---------------------------------------------------------------- terreno, envolvente e árvores

# o pátio, por dentro da cerca (u, v): entre a torre, a muralha poente, o terraço norte e o banco nascente
PATIO = WL([(-5.1, 5.15), (-5.1, 12.0), (-4.3, 13.0), (-4.3, 17.6), (-1.0, 18.4), (2.0, 19.3), (4.2, 20.0),
            (7.6, 19.9), (8.4, 18.2), (8.5, 5.2), (9.0, 4.6), (10.3, 3.9), (5.22, 3.9), (5.22, 5.15)])
# o santuário (nave, capela-mor, sacristia, adro e escadas), para tirar casas e árvores de cima dele
POL_IGREJA = shapely.Polygon(SL([(-15.0, -9.2), (19.8, -9.2), (19.8, 7.0), (-15.0, 7.0)]))


def construir_terreno():
    passo = 0.5
    xs = np.arange(X0, X1 + 1e-6, passo)
    ys = np.arange(Y0, Y1 + 1e-6, passo)
    X, Y = np.meshgrid(xs, ys)
    Z = cota(X, Y)
    pts_all = shapely.points(X.ravel(), Y.ravel())
    mur = shapely.contains(POL_MON.buffer(0.2), pts_all).reshape(X.shape)
    # junto às faces dos muros e da torre o MDT sobe para o topo (interpolação por baixo do muro): baixa-se o chão
    # até 1,5 m das faces para o mínimo das células à volta que não são muro
    banda = ndi.binary_dilation(mur, iterations=3) & ~mur
    zl = np.where(mur, 1e4, Z)
    zmin = ndi.minimum_filter(zl, size=5)
    Z = np.where(banda, np.minimum(Z, np.maximum(zmin, Z - 1.5)), Z)
    # volta 1 de 2026 (picos): o MDT tem agulhas de 1–2 m junto aos muros (pontos de muro e de arbusto como solo),
    # que no chão por classes se viam como dentes (V04, entre o penedo e os alicerces): o chão não sobe mais de
    # 0,5 m acima da mediana de 2,5 m à volta
    Z = np.minimum(Z, ndi.median_filter(Z, size=5) + 0.5)
    # Volta 1 de 2026 (G19): o chão deixa de ser a grelha de 50 cm pintada vértice a vértice com a cor do
    # ortofotomapa (passagens suaves entre erva e granito): é o chão por classes nítidas ("metro a metro",
    # kit/chao.py), cada classe de dados/chao.json (chao.py) um objeto com o seu material, numa só malha adaptativa
    # com as fronteiras das classes como arestas, recortada ao disco da base redonda.
    classes = chao.ler(AQUI / "dados" / "chao.json")
    classes = solo.alisar(classes, shapely.union_all(list(classes.values())))   # dez. 2026: bordos sem escadinha
    pecas = chao.malhas_adaptativas(classes, xs, ys, Z, DISCO, tol=0.10, nivel_max=3)
    solo.objetos(pecas, pai=GRUPOS["Terreno"], paleta=PALETA_CHAO)
    MEDIDAS["chao"] = {k: {"area_m2": round(float(g.area), 1), "triangulos": int(len(pecas[k][1])) if k in pecas else 0}
                       for k, g in classes.items()}
    MEDIDAS["terreno"] = {"vertices": int(sum(len(v) for v, _ in pecas.values())),
                          "triangulos": int(sum(len(f) for _, f in pecas.values()))}
    print("  chão por classes:", MEDIDAS["terreno"]["triangulos"], "triângulos")
    # parede da base redonda: as arestas da malha do chão (todas as classes juntas) que só têm uma face
    Vs, Fs, b0 = [], [], 0
    for V_, F_ in pecas.values():
        Vs.append(V_)
        Fs.append(F_ + b0)
        b0 += len(V_)
    V, Fq = np.concatenate(Vs), np.concatenate(Fs)
    chave = np.round(V[:, :2] * 1000).astype(np.int64)
    _, ui = np.unique(chave, axis=0, return_inverse=True)
    Fu = ui.ravel()[Fq]
    ar = np.concatenate([Fu[:, [0, 1]], Fu[:, [1, 2]], Fu[:, [2, 0]]])
    ar_v = np.concatenate([Fq[:, [0, 1]], Fq[:, [1, 2]], Fq[:, [2, 0]]])
    _, inv, cnt = np.unique(np.sort(ar, 1), axis=0, return_inverse=True, return_counts=True)
    m = Malha(["base"])
    zb = float(V[:, 2].min()) - 1.5
    for i0, i1 in ar_v[cnt[inv.ravel()] == 1]:
        a, b = V[i0], V[i1]
        mid = (a[:2] + b[:2]) / 2 - np.array(DISCO_C)
        if np.linalg.norm(a[:2] - b[:2]) < 1e-4 or np.linalg.norm(mid) < DISCO_R - 0.5:
            continue
        m.face(orientar([(a[0], a[1], zb), (b[0], b[1], zb), tuple(b), tuple(a)], np.array([mid[0], mid[1], 0.0])), 0)
    m.objeto("base", None, GRUPOS["Terreno"], uv=None)


def casas_lidar(tirar, osm):
    """Volumes que o OSM não tem: manchas da classe 6 do LiDAR (edifícios) com mais de 2,5 m acima do chão."""
    from rasterio import features
    from rasterio.transform import Affine
    h = MDS - MDT
    ed = (CLS == 6) & (h > 2.5)
    ed = ndi.binary_opening(ed, iterations=1)
    lab, k = ndi.label(ed)
    tr = Affine(LP, 0, LX0 - LP / 2, 0, LP, LY0 - LP / 2)
    out = []
    excl = shapely.union_all([tirar.buffer(1.5), osm.buffer(0.6)])
    caixa = DISCO.buffer(-0.5)
    for geo, val in features.shapes(lab.astype(np.int32), mask=lab > 0, transform=tr):
        p = shapely.geometry.shape(geo).buffer(0).intersection(caixa).difference(excl)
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
    cornija = min(max(float(np.percentile(zs, 25)), chao + 2.6), cume - 0.4)
    if cume - chao < 2.5:
        return False
    base = np.array(shapely.geometry.polygon.orient(p, 1).exterior.coords)[:-1]
    rec = (cume - cornija) / math.tan(math.radians(28))
    top = p.buffer(-rec, join_style="mitre")
    if top.is_empty or top.geom_type != "Polygon" or rec < 0.3 or p.convex_hull.area > 1.25 * p.area or len(base) > 14:
        zc = cornija + 0.5 * (cume - cornija)
        m.prisma(list(base), chao - 0.8, zc, 0)
        return True
    m.prisma(list(base), chao - 0.8, cornija, 0, topo=False)
    tb = np.array(shapely.geometry.polygon.orient(top, 1).exterior.coords)[:-1]
    _, j = cKDTree(tb).query(base)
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


def construir_envolvente(tirar):
    """Os poucos edifícios à volta (casa do guarda, restaurante, anexos) em volumes simples de um só cinzento."""
    caixa = DISCO.buffer(-0.5)
    m = Malha(["cinza_viz"])
    plantas = []
    for f in F["edificios"]:
        g = shapely.geometry.shape(f["geometria"])
        if g.geom_type == "MultiPolygon":
            g = max(g.geoms, key=lambda x: x.area)
        if g.geom_type != "Polygon" or g.area < 6:
            continue
        g = g.buffer(0)
        if g.intersection(tirar.buffer(1.0)).area > 0.3 * g.area:
            continue  # a torre e o santuário também estão no OSM
        g = g.intersection(caixa).difference(tirar.buffer(1.0))
        for p in (g.geoms if g.geom_type in ("MultiPolygon", "GeometryCollection") else [g]):
            if p.geom_type == "Polygon" and p.area >= 6:
                plantas.append(p.simplify(0.3))
    osm = shapely.union_all(plantas) if plantas else shapely.Polygon()
    n_osm = len(plantas)
    plantas += casas_lidar(tirar, osm)
    n = sum(_casa(m, p) for p in plantas)
    print("casas", n, "(OSM", n_osm, ")")
    MEDIDAS["casas"] = {"total": n, "osm": n_osm}
    if n:
        m.objeto("envolvente", "envolvente", GRUPOS["Envolvente"], uv=2.0, recalc=False)


def construir_arvores(tirar):
    """Árvores: máximos locais da vegetação (classes 3 a 5) fora do monumento e do santuário; a árvore grande do
    pátio fica, com a copa limitada para não entrar nos muros nem na torre."""
    h = MDS - MDT
    veg = (CLS >= 3) & (CLS <= 5) & (h > 2.0)
    veg = ndi.binary_opening(veg, iterations=1)
    hs = ndi.gaussian_filter(np.where(veg, h, 0.0), 1.2)
    topo = (hs == ndi.maximum_filter(hs, size=11)) & veg & (hs > 2.5)
    lab, k = ndi.label(topo)
    V, Fc, Cc, Mi = [], [], [], []
    folhosas = []
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
    v0 = np.array([x.co[:] for x in bm.verts])
    f0 = [[x.index for x in fa.verts] for fa in bm.faces]
    bm.free()
    mon_l = tirar.buffer(0.8)
    patio = shapely.Polygon(PATIO)
    contorno = POL_MON.boundary
    n = 0
    for (r, c) in ndi.center_of_mass(topo, lab, range(1, k + 1)):
        r, c = int(round(r)), int(round(c))
        x, y = LX0 + c * LP, LY0 + r * LP
        if math.hypot(x - DISCO_C[0], y - DISCO_C[1]) > DISCO_R - 7.0:
            continue
        pt = shapely.Point(x, y)
        if mon_l.contains(pt):
            continue  # pontos de vegetação sobre os muros, a torre ou o santuário: não são árvores
        zt, zc = float(cota(x, y)), MDS[r, c]
        alt = zc - zt
        if alt < 2.5:
            continue
        rad = float(np.clip(np.sqrt(veg[max(r - 10, 0):r + 11, max(c - 10, 0):c + 11].sum() * 0.25 / math.pi), 1.3, 5.5))
        # nenhuma copa a atravessar o monumento: raio até 0,3 m da face mais próxima
        rad = min(rad, tirar.distance(pt) - 0.3)
        if patio.contains(pt):
            rad = min(rad, contorno.distance(pt) - 0.3)
        if rad < 1.0:
            continue
        # dez. 2026 (texturas das árvores): pinheiros (as árvores altas, copa em cima, verde-escuro azulado) e
        # carvalhos/folhosas (copa redonda e baixa, verde mais quente), cada copa em 5–9 tufos irregulares com a
        # folhagem texturada; cor de cada árvore um pouco diferente; tronco visível
        pinho = alt > 9.0 and rng.random() < 0.75
        if not pinho:
            # kit/arvores.py (dez. 2026): folhosas com tronco, ramos e copa de folhagem recortada; os pinheiros
            # ficam desenhados aqui (o kit só tem a conífera em coluna, o cipreste, e o pinhal de Lanhoso é de
            # pinheiro-bravo, de copa alta, fotos 34–36)
            folhosas.append({"x": x, "y": y, "z": zt, "h": alt, "raio": rad, "tipo": "folhosa"})
            continue
        tom = math.exp(rng.normal(0, 0.15))
        base_cor = np.array([0.026, 0.045, 0.022]) if pinho else np.array([0.044, 0.068, 0.024])   # revisor v3: copas mais escuras (foto 35 L 64–84)
        base_cor = base_cor * tom * (1 + rng.normal(0, 0.06, 3))
        z_copa0 = zt + alt * (0.35 if pinho else 0.30)
        n_tufos = int(rng.integers(7, 10)) if pinho else int(rng.integers(7, 10))
        for k_ in range(n_tufos):
            ang_ = rng.uniform(0, 2 * math.pi)
            if pinho:
                d_ = rad * 0.55 * math.sqrt(rng.random())
                zc_ = zc - alt * rng.uniform(0.08, 0.50)       # copa mais alta que larga (fotos 34–36)
                sx_, sz_ = rad * rng.uniform(0.32, 0.46), alt * rng.uniform(0.10, 0.15)
            else:
                d_ = rad * 0.50 * math.sqrt(rng.random())
                zc_ = z_copa0 + (zc - z_copa0) * rng.uniform(0.35, 0.80)
                sx_, sz_ = rad * rng.uniform(0.45, 0.62), (zc - z_copa0) * rng.uniform(0.30, 0.42)
            if d_ + sx_ > rad:   # nada sai do raio (afastado dos muros)
                sx_ *= max(0.3, (rad - d_) / sx_)
            d_ = min(d_, 0.8 * sx_)   # cada tufo cobre o eixo da árvore (fica ligado ao tronco)
            cx_, cy_ = x + d_ * math.cos(ang_), y + d_ * math.sin(ang_)
            fase = rng.uniform(0, 6.3, 3)
            u_ = v0 * (1 + 0.16 * np.sin(3.1 * v0[:, 0] + fase[0]) * np.cos(2.7 * v0[:, 1] + fase[1])
                       + 0.10 * np.sin(5.3 * v0[:, 2] + 2 * v0[:, 0] + fase[2]))[:, None]
            pts = u_ * np.array([sx_, sx_ * rng.uniform(0.85, 1.15), sz_]) + np.array([cx_, cy_, zc_])
            pts[:, 2] = np.maximum(pts[:, 2], z_copa0 - 0.3)
            b = len(V)
            V.extend(map(tuple, pts))
            Fc.extend([[b + i for i in fa] for fa in f0])
            Mi.extend([1] * len(f0))
            tt = np.clip((pts[:, 2] - z_copa0) / max(zc - z_copa0, 0.5), 0, 1)
            luz = 0.55 + 0.65 * tt + 0.15 * np.clip(v0[:, 2], 0, 1)
            Cc.extend(map(tuple, base_cor[None, :] * luz[:, None]))
        # tronco (até ao meio da copa)
        b = len(V)
        z_tr = (z_copa0 + zc) / 2 if pinho else z_copa0 + 0.6
        r_tr = float(np.clip(0.12 + 0.025 * alt, 0.15, 0.40))
        inc = rng.normal(0, 0.06, 2) * alt
        for j in range(6):
            a = 2 * math.pi * j / 6
            V.append((x + r_tr * math.cos(a), y + r_tr * math.sin(a), zt - 0.2))
            V.append((x + inc[0] + 0.6 * r_tr * math.cos(a), y + inc[1] + 0.6 * r_tr * math.sin(a), z_tr))
        for j in range(6):
            jj = (j + 1) % 6
            Fc.append([b + 2 * j, b + 2 * jj, b + 2 * jj + 1, b + 2 * j + 1])
            Mi.append(0)
        cor_tr = (0.075, 0.058, 0.045) if pinho else (0.090, 0.082, 0.070)
        Cc.extend([cor_tr] * 12)
        n += 1
    # copas das folhosas escuras como na foto 35 (revisor v3); a cor por defeito do kit é mais clara
    res = (arvores.plantar(folhosas, pai=GRUPOS["Vegetacao"], nome="arvores_folhosas", semente=17,
                           cores={"folhosa": (0.20, 0.27, 0.12)}) if folhosas else {"plantadas": 0})
    print("árvores: pinheiros", n, "folhosas", res["plantadas"])
    MEDIDAS["arvores"] = n + int(res["plantadas"])
    if not V:
        return
    me = bpy.data.meshes.new("arvores")
    me.from_pydata(V, [], Fc)
    me.update()
    me.materials.append(MATS["arvore"])
    me.materials.append(MATS["folhagem"])
    me.polygons.foreach_set("material_index", np.array(Mi, dtype=np.int32))
    at = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    at.data.foreach_set("color", np.concatenate([np.array(Cc), np.ones((len(Cc), 1))], 1).astype(np.float32).ravel())
    # UV da folhagem: projeção pelo eixo dominante da normal de cada face, 2,5 m por imagem
    uvl = me.uv_layers.new(name="UVMap")
    co = np.array(V)
    for poly in me.polygons:
        nn = poly.normal
        for li in poly.loop_indices:
            q = co[me.loops[li].vertex_index]
            if abs(nn.z) > 0.6:
                uvl.data[li].uv = (q[0] / 2.5, q[1] / 2.5)
            elif abs(nn.x) > abs(nn.y):
                uvl.data[li].uv = (q[1] / 2.5, q[2] / 2.5)
            else:
                uvl.data[li].uv = (q[0] / 2.5, q[2] / 2.5)
    me.shade_smooth()
    ob = bpy.data.objects.new("arvores", me)
    bpy.context.scene.collection.objects.link(ob)
    ob["elemento"] = "vegetacao"
    ob.parent = GRUPOS["Vegetacao"]


def muro_terreiro():
    """Muro baixo de pedra no bordo nascente do terreiro, por cima das lajes da encosta (fotografia de drone de
    nascente; traçado na crista estreita do LiDAR de 25 cm); altura (c. 0,85 m acima do terreiro) estimada."""
    m = Malha(["muro", "muro_topo"])
    linha = [(36.5, 3.5), (31.5, -1.5), (29.0, -7.0), (30.9, -15.0), (31.9, -20.0), (32.2, -28.0), (32.0, -40.0), (31.8, -55.0)]
    for a, b in zip(linha[:-1], linha[1:]):
        g = shapely.LineString([a, b]).buffer(0.28, cap_style="flat", join_style="mitre").intersection(DISCO.buffer(-0.4))
        if g.is_empty or g.geom_type != "Polygon" or g.area < 0.2:
            continue   # base redonda: o troço sul do muro sai do disco
        xs, ys = np.array(g.buffer(0.8).exterior.coords).T
        zt = float(np.max(cota(xs, ys)[xs < np.max(xs) - 0.6])) + 0.85   # o terreiro fica a poente
        z0 = float(np.min(cota(xs, ys))) - 0.6
        prisma_pol(m, g, z0, zt, 0, 1)
    m.objeto("muro_terreiro", "terreno", GRUPOS["Muralhas"], uv=2.0, vcor=patine_muro)


# ---------------------------------------------------------------- construção

print("torre…")
torre()
bandeira()
escada_torre()
print("cerca…")
cerca()
terraco()
F_PORTA, Z_SOL = porta()
escadaria_porta(Z_SOL)
print("santuário…")
santuario()
marcos()
muro_terreiro()
print("terreno…")
construir_terreno()
TIRAR = shapely.union_all([POL_MON, POL_IGREJA, shapely.Polygon(WL([(-16.0, 2.0), (-7.0, 2.0), (-7.0, 13.0), (-16.0, 13.0)]))])
print("envolvente…")
construir_envolvente(TIRAR)
construir_arvores(TIRAR)


def _olhar(x, y, up=0.35):
    d = unit((x, y))
    return [round(float(d[0]), 2), up, round(float(-d[1]), 2)]


MEDIDAS["ancoras"] = {
    "torre": _anc(0, 0, Z_PONTA + 1.2),
    "coroamento": _anc(*W(AU + 0.6, -AV - 0.6), Z_PONTA - 0.3),
    "porta_torre": _anc(*W(0.0, AV + 0.8), Z_PORTA + 3.0),
    "escada_torre": _anc(*W(4.0, AV + 1.2), 386.0),
    "porta": _anc(*W(-9.0, 7.2), 387.0),
    "torreoes": _anc(*W(-8.5, 10.0), C.Z_TORREOES + 2.6),
    "cerca": _anc(*W(-5.6, 18.0), C.Z_POENTE + 2.2),
    "baluarte": _anc(*W(13.5, 24.5), C.Z_NORTE + 1.8),
    "patio": _anc(*W(2.0, 11.0), 385.0),
    "santuario": _anc(*IC, 393.6),
    "fachada": _anc(*S(-9.8, 0.0), 389.0),
}
MEDIDAS["olhar"] = {
    "coroamento": _olhar(*W(1, -1), 0.25),
    "porta_torre": _olhar(*W(0.3, 1), 0.15),
    "escada_torre": _olhar(*W(0.3, 1), 0.25),
    "porta": _olhar(*W(-1, 0), 0.15),
    "torreoes": _olhar(*W(-1, 0.1), 0.25),
    "cerca": _olhar(*W(-1, 0.4), 0.3),
    "baluarte": _olhar(*W(0.6, 1), 0.35),
    "patio": _olhar(*W(0.1, 1), 0.7),
    "fachada": _olhar(*(-ES), 0.15),
}
MEDIDAS["texturas_foto"] = fontes_fotos()  # créditos das fotos de pedra e telha
(AQUI / "dados" / "medidas.json").write_text(json.dumps(MEDIDAS, ensure_ascii=False, indent=1))
print(json.dumps({k: v for k, v in MEDIDAS.items() if k not in ("ancoras", "olhar")}, ensure_ascii=False))

# ---------------------------------------------------------------- exportação

SAIDA.mkdir(parents=True, exist_ok=True)
(AQUI / "saida").mkdir(exist_ok=True)
glb = AQUI / "saida" / "lanhoso-bruto.glb"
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
    final = SAIDA / "lanhoso.glb"
    subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "draco", str(glb), str(final)], check=True)
    # texturas JPEG -> WebP (pipeline/kit/webp.py), sem tocar na geometria Draco
    subprocess.run([sys.executable, str(Path(__file__).resolve().parents[2] / "kit" / "webp.py"), str(final)], check=True)
    print("GLB Draco:", final, round(final.stat().st_size / 1e3), "kB")
if "--blend" in sys.argv:
    bpy.ops.wm.save_as_mainfile(filepath=str(AQUI / "saida" / "lanhoso.blend"))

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

    # capa: de sueste, do alto, com o santuário à frente e o castelo atrás
    vista("capa", (70, -80), 432, (2, -12), 384, lente=34, res=(1280, 800), destino=SAIDA / "capa.jpg")
    if "--capa" not in sys.argv:
        # d74a: drone a sul, por cima do santuário, a olhar para a torre
        vista("d74a_sul", (4, -48), 410, (2, 6), 388, lente=28, res=(1200, 900))
        # 84ef / 2a72: do terreiro a ENE, a face ENE da torre e a escada
        vista("84ef_ene", tuple(W(26.0, 4.0)), 385.0, tuple(W(0.0, 2.0)), 390.0, lente=24, res=(1000, 750), perto=0.3)
        # 3cd5: de norte, por fora da muralha norte
        vista("3cd5_norte", tuple(W(2.0, 46.0)), 395.0, tuple(W(0.0, 10.0)), 386.0, lente=28, res=(1100, 750), perto=0.3)
        # 77d45 / fa66: a porta de poente, da escadaria
        vista("fa66_porta", tuple(W(-21.0, 6.0)), 382.6, tuple(W(-7.3, 7.2)), 385.5, lente=26, res=(900, 1000), perto=0.3)
        # image 10: a porta de frente, do fundo da escadaria
        vista("i10_porta_frente", tuple(W(-19.0, 6.6)), float(cota(*W(-19.0, 6.6))) + 1.6, tuple(W(-7.3, 7.0)), 386.4, lente=20, res=(900, 760), perto=0.3)
        # 00e6 de perto: a fachada do santuário de frente, à altura da foto
        vista("00e6_perto", tuple(S(-24.0, 0.3)), 379.2, tuple(S(-9.6, 0.0)), 384.6, lente=32, res=(800, 1000), perto=0.3)
        # 84ef: drone de nascente, com as lajes de granito da encosta nascente
        vista("84ef_drone", (95, -30), 430, (-5, -12), 380, lente=30, res=(1280, 853))
        # 5b79: de dentro do pátio para a porta
        vista("5b79_patio", tuple(W(4.0, 14.0)), 385.2, tuple(W(-6.0, 7.5)), 385.0, lente=22, res=(1100, 800), perto=0.3)
        # 8ae8: do baluarte NE para a torre
        vista("8ae8_ne", tuple(W(12.5, 23.0)), 388.4, tuple(W(0.0, 3.0)), 389.0, lente=24, res=(1100, 750), perto=0.3)
        # 6c4d: o adarve poente, de norte para sul
        vista("6c4d_adarve", tuple(W(-5.5, 19.0)), 388.6, tuple(W(-6.0, 6.0)), 388.0, lente=22, res=(800, 1000), perto=0.2)
        # 00e6: a fachada do santuário, do terreiro
        vista("00e6_fachada", tuple(S(-30.0, 2.0)), 380.0, tuple(S(-9.6, 0.0)), 385.5, lente=28, res=(900, 1000), perto=0.3)
        # coroamento de perto, de sudoeste
        vista("coroamento", tuple(W(-9.0, -9.0)), 398.5, tuple(W(0.0, 0.0)), 394.5, lente=28, res=(1000, 750), perto=0.3)
        # planta (ortográfica, norte para cima), para comparar com o ortofotomapa
        co.location = Vector(((X0 + X1) / 2, (Y0 + Y1) / 2, 900))
        co.rotation_euler = (0, 0, 0)
        cam.type = "ORTHO"
        cam.ortho_scale = X1 - X0
        sc.render.resolution_x, sc.render.resolution_y = 1500, int(1500 * (Y1 - Y0) / (X1 - X0))
        sc.render.filepath = str(pasta / "topo.jpg")
        if not SO or "topo" in SO:
            bpy.ops.render.render(write_still=True)
