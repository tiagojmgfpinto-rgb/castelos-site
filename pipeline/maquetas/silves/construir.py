"""Constrói a maqueta 3D do Castelo e da Muralha de Silves (estado atual) em Blender e exporta-a para
public/maquetas/silves/silves.glb (glTF binário com Draco e texturas WebP).

Corre com o módulo bpy (Blender 5.2) instalado em Python 3.13:
    pip install bpy==5.2.3 numpy scipy shapely pillow rasterio
    python pipeline/maquetas/silves/construir.py            # GLB
    python pipeline/maquetas/silves/construir.py --vistas   # GLB + capa + vistas de verificação

Dados (em dados/): lidar.npz, superficie.npz e orto_lidar.jpg (lidar.py: LiDAR 2024 da DGT, folhas 172025, 172026,
173025 e 173026, com a cor RGB dos pontos), muralhas.json (tracar.py: estações medidas nos panos da alcáçova e da
cerca, retângulos das torres), fontes.json (recolher.py: plantas do OSM via Overture).

O que se modela, e de onde vem:
- a alcáçova: nove panos medidos estação a estação (face de fora, espessura, adarve, soleira das ameias) com merlões
  largos de janela e vãos em arco no parapeito, as dez torres retangulares medidas no LiDAR com os merlões contados nas
  fotografias, as portas da torre do Centro e da menagem, a porta em arco no pano sul-poente com a casa da guarda, a
  cisterna da Moura com as quatro abóbadas, a casa de chá, os jardins (recinto.py), a estátua de D. Sancho I e a bandeira;
- a cerca da vila: os seis troços que sobrevivem (planta do OSM, alturas do LiDAR), as torres que o OSM regista, a torre
  albarrã rebocada a ocre a norte e o torreão da Porta da Cidade (Porta de Loulé), com os três arcos e a escada;
- o chão por classes com bordos traçados (recinto.py e dados/chao.json) sobre o relevo do LiDAR, a vila em volumes cinzentos (edifícios do LiDAR) e as árvores do LiDAR.
Coordenadas da cena: x para este, y para norte (PT-TM06 menos a origem, que é o centro da alcáçova), z = altitude,
em metros (1:1). O glTF converte para y para cima (-z é o norte no visor).
"""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import bpy  # noqa: I001 (o bpy tem de vir antes do bmesh)
import bmesh
import numpy as np
import shapely
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # pipeline/, para o kit comum
from kit.geometria import normais, amostra, _anc  # noqa: E402
from kit.texturas import fbm, textura_relva, imagem  # noqa: E402
from kit.cena import Obra, cor_vertices, uv_mundo  # noqa: E402
from kit.fotos import textura_foto, fontes_fotos  # noqa: E402
from kit.materiais import MATS, material  # noqa: E402
from kit.arquitetura import guarda  # noqa: E402
from kit import arvores, chao, polyhaven, solo  # noqa: E402

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from comum import CENTRO_BASE, RAIO_BASE  # noqa: E402
import cerca as CERCA  # noqa: E402
import jardim as JAR  # noqa: E402
import pedra as PED  # noqa: E402
import pedra_cerca as PC  # noqa: E402
import recinto as REC  # noqa: E402
import se as SE  # noqa: E402
import solo_oliva  # noqa: E402
import street_view as SV  # noqa: E402
import texturas as TXT  # noqa: E402
import traicao as TRA  # noqa: E402
from formas import (Face, aduelas_arco, arco_quebrado, arco_redondo, caixa, face_n, janela_fresta, laje, linha_quebrada, linha_redonda,  # noqa: E402
                    merlao, nicho, parede_furada, ret, solto, triangulos, tunel)

RASCUNHO = "--rascunho" in sys.argv   # construção rápida para rever a forma: texturas pequenas
if RASCUNHO:
    _tf = textura_foto

    def textura_foto(tid, **k):  # noqa: F811
        return _tf(tid, **dict(k, n=64))


def px(n):
    return n // 4 if RASCUNHO else n

RAIZ = AQUI.parents[2]
CFG = json.loads((RAIZ / "src" / "data" / "maquetas" / "silves.json").read_text())
MUR = json.loads((AQUI / "dados" / "muralhas.json").read_text())
FON = json.loads((AQUI / "dados" / "fontes.json").read_text())
SAIDA = RAIZ / "public" / "maquetas" / "silves"
LID = np.load(AQUI / "dados" / "lidar.npz")
LP, LX0, LY0 = float(LID["passo"]), float(LID["x0"]), float(LID["y0"])
MDT = LID["mdt"] / 100.0 + float(LID["base"])
MDS = LID["mds"] / 100.0 + float(LID["base"])
CLS = LID["classe"]
SUPF = np.load(AQUI / "dados" / "superficie.npz")
SP, SX0, SY0 = float(SUPF["passo"]), float(SUPF["x0"]), float(SUPF["y0"])
SUP = SUPF["z"] / 100.0 + float(SUPF["base"])
ORTO = np.asarray(Image.open(AQUI / "dados" / "orto_lidar.jpg").convert("RGB"), float) / 255.0  # 25 cm, norte em cima
OX0, OY1, OP = -360.0, 230.0, 0.25

BASE_C = np.array(CENTRO_BASE)
BASE_R = RAIO_BASE
rng = np.random.default_rng(1189)


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


def cota(x, y):
    """Chão (MDT de 50 cm)."""
    return amostra(MDT, LX0, LY0, LP, x, y)


def sup(x, y):
    """Superfície do LiDAR (classes 1, 2 e 6, células de 25 cm)."""
    return amostra(SUP, SX0, SY0, SP, x, y)


def chao_xy(x, y):
    return np.atleast_1d(cota(np.atleast_1d(x), np.atleast_1d(y)))


def ccw(q):
    q = [np.asarray(p, float) for p in q]
    a = sum(q[i][0] * q[(i + 1) % len(q)][1] - q[(i + 1) % len(q)][0] * q[i][1] for i in range(len(q)))
    return q if a > 0 else q[::-1]

class Malha:
    """Acumula vértices e faces (com material por face) para um objeto."""

    def __init__(self, mats):
        self.v, self.f, self.m, self.uv = [], [], [], []
        self.mats = list(mats)

    def i(self, nome):
        return self.mats.index(nome)

    def face(self, pts, mat=0, uv=None):
        """uv: coordenadas de textura em metros, uma por ponto (sem elas, a UV do mundo: planta nas horizontais, ao longo da
        face e pela cota nas verticais)."""
        if isinstance(mat, str):
            mat = self.i(mat)
        b = len(self.v)
        self.v.extend([tuple(map(float, p)) for p in pts])
        self.f.append(list(range(b, b + len(pts))))
        self.m.append(mat)
        self.uv.append(uv)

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

    def barra(self, p0, p1, r, mat=0, k=6):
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
        if uv:                                # antes da soldadura, face a face: as UV próprias ficam e as outras são do mundo
            uv_mundo(SimpleNamespace(data=me), uv)
            if any(u is not None for u in self.uv):
                dt = np.empty(len(me.loops) * 2, np.float32)
                me.uv_layers.active.data.foreach_get("uv", dt)
                dt = dt.reshape(-1, 2)
                k = 0
                for f_, u in zip(self.f, self.uv):
                    if u is not None:
                        dt[k:k + len(f_)] = np.asarray(u, float) / uv
                    k += len(f_)
                me.uv_layers.active.data.foreach_set("uv", dt.ravel())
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
        if vcor is not None:
            cor_vertices(me, vcor)
        return ob


class Plano:
    """Plano vertical: o = origem (x, y), t = eixo ao longo, n = normal para fora (à esquerda de t por omissão)."""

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

def suave(v, k=7, s=1.5):
    v = np.asarray(v, float)
    v = ndi.median_filter(v, size=k, mode="nearest")
    return ndi.gaussian_filter1d(v, s, mode="nearest")


def _patamares(v, tol=0.55, minimo=7):
    """Valores por estação -> patamares nivelados: troços seguidos que não se afastam mais de `tol` da mediana ficam
    à mesma cota; troços com menos de `minimo` estações (3,5 m) juntam-se ao vizinho de cota mais próxima. Os panos
    reais têm a linha dos merlões e o adarve horizontais, com saltos onde o pano muda de cota."""
    v = np.asarray(v, float)
    runs = [[0]]
    for i in range(1, len(v)):
        if abs(v[i] - np.median(v[runs[-1]])) <= tol:
            runs[-1].append(i)
        else:
            runs.append([i])
    while len(runs) > 1:
        curtos = [j for j, r in enumerate(runs) if len(r) < minimo]
        if not curtos:
            break
        j = min(curtos, key=lambda j: len(runs[j]))
        med = np.median(v[runs[j]])
        viz = [k for k in (j - 1, j + 1) if 0 <= k < len(runs)]
        k = min(viz, key=lambda k: abs(np.median(v[runs[k]]) - med))
        a, b = sorted((j, k))
        runs[a] = runs[a] + runs[b]
        del runs[b]
    out = np.empty(len(v))
    for r in runs:
        out[r] = np.median(v[r])
    return out


def _endireitar(ext, n, tol=0.45, P=None):
    """Linha da face com o traçado reto: Douglas-Peucker sobre as estações (tolerância 0,45 m), ou a linha P já
    feita. Devolve as novas estações (as antigas reprojetadas por abcissa mais os cantos da linha reta, que passam a
    ser estações), as normais dos troços retos (com o sentido da original) em esquadria nos cantos, para as faces de
    dentro e de fora se encontrarem num canto vivo, e o índice fracionário de cada estação nova nas antigas."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ext, axis=0), axis=1))])
    fi0 = np.arange(len(ext), dtype=float)
    if s[-1] < 1.0:
        return ext, n, fi0
    if P is None:
        P = np.array(shapely.LineString(ext).simplify(tol, preserve_topology=False).coords)
    sp = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    q = s / s[-1] * sp[-1]
    cantos = sp[1:-1]
    longe = np.array([np.all(np.abs(cantos - x) > 0.08) for x in q]) if len(cantos) else np.ones(len(q), bool)
    longe[0] = longe[-1] = True
    S = np.unique(np.concatenate([q[longe], cantos]))
    novo = np.stack([np.interp(S, sp, P[:, 0]), np.interp(S, sp, P[:, 1])], 1)
    T = np.diff(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12
    NS = np.stack([-T[:, 1], T[:, 0]], 1)                # normal à esquerda de cada troço
    ref = np.stack([np.interp(S, q, n[:, 0]), np.interp(S, q, n[:, 1])], 1)
    seg = np.clip(np.searchsorted(sp, S, side="right") - 1, 0, len(T) - 1)
    sg = 1.0 if np.sum(NS[seg] * ref) >= 0 else -1.0
    nn = NS[seg] * sg
    for j, x in enumerate(cantos):
        k = int(np.argmin(np.abs(S - x)))
        b = NS[j] + NS[j + 1]
        b /= np.linalg.norm(b) + 1e-12
        nn[k] = sg * b / max(float(b @ NS[j]), 0.5)
    return novo, nn, np.interp(S, q, fi0)

def _s_linha(L):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(L, axis=0), axis=1))])


def _no_s(L, s, q):
    return np.array([np.interp(q, s, L[:, k]) for k in range(L.shape[1])])


def _inserir(arrs, s, novos):
    """Acrescenta estações exatas nas abcissas `novos` (para os vãos começarem e acabarem numa estação)."""
    s2 = np.unique(np.concatenate([s, novos]))
    out = []
    for a in arrs:
        a = np.asarray(a, float)
        if a.ndim == 1:
            out.append(np.interp(s2, s, a))
        else:
            out.append(np.stack([np.interp(s2, s, a[:, k]) for k in range(a.shape[1])], 1))
    return out, s2



# ---------------------------------------------------------------- cena

for _ob in list(bpy.data.objects):  # a cena de arranque do bpy traz um cubo, uma luz e uma câmara
    bpy.data.objects.remove(_ob)
RAIZ_OB = bpy.data.objects.new("Castelo_Silves", None)
bpy.context.scene.collection.objects.link(RAIZ_OB)
RAIZ_OB["origem_lat"], RAIZ_OB["origem_lon"] = CFG["origem"]["lat"], CFG["origem"]["lon"]
RAIZ_OB["variante"] = CFG["variante"]
RAIZ_OB["versao"] = CFG["versao"]
GRUPOS = {}
# "Muralhas_grupo", "Torre_grupo" e "Interior_grupo" são o que o visor enquadra ao abrir (a alcáçova); a cerca da vila
# fica em "Muralha_vila_grupo", a Sé em "Se_grupo" e o resto em Terreno/Vegetacao/Envolvente, todos fora do enquadramento
for g in ["Terreno", "Torre", "Muralhas", "Interior", "Muralha_vila", "Se", "Envolvente", "Vegetacao"]:
    e = bpy.data.objects.new(g + "_grupo", None)
    bpy.context.scene.collection.objects.link(e)
    e.parent = RAIZ_OB
    GRUPOS[g] = e

# cores de albedo (sRGB) acertadas na vitrina contra as fotografias
COR = {"muro": (0.63, 0.385, 0.235), "muro_junta": (0.70, 0.56, 0.41), "torre": (0.62, 0.375, 0.25), "torre_junta": (0.76, 0.63, 0.47),
       "torre_reboco": (0.745, 0.60, 0.445), "cunhal": (0.515, 0.312, 0.207), "cunhal_porta": (0.60, 0.35, 0.23), "cunhal_junta": (0.55, 0.385, 0.28), "cerca": (0.60, 0.375, 0.245),
       "cerca_junta": (0.88, 0.73, 0.54), "cerca_reboco": (0.82, 0.64, 0.45), "topo": (0.60, 0.40, 0.28), "topo_junta": (0.64, 0.51, 0.39),
       "taipa": (0.84, 0.63, 0.40), "taipa_falha": (0.62, 0.42, 0.27), "taipa_vila": (0.74, 0.57, 0.40), "aduelas": (0.56, 0.34, 0.23)}

# Pedra: grés vermelho de Silves («grés de Silves»), aparelhado em fiadas irregulares de blocos de 0,2–0,4 m nos panos
# e mais regulares nas torres (fotografias do Commons: 004, 005, 019, 020, 023 e as do Tiago). Cor medida nas fotos ao
# sol: vermelho-acastanhado, mais escuro e saturado que o granito do norte; o AgX do visor tira saturação, por isso a
# cor de base fica um pouco mais quente do que a média das fotos.
# 22 dez.: um material por elemento (texturas.py), com a pedra e a argamassa da foto castle_wall_varriation recoloridas em
# separado e o albedo acertado na vitrina (condicoes.json, M01–M05); cada imagem cobre 8 m
def _pedra(nome, arr, metros, px_n, relevo=None, rug=0.92, forca=0.9):
    t, a = arr
    relevo = relevo or metros
    n = px_n
    a2 = ndi.zoom(a, n / a.shape[0], order=1, mode="grid-wrap", grid_mode=True) if n < a.shape[0] else a
    material(nome, (1, 1, 1), rug, imagem(nome, t), normal=imagem(nome + "_n", normais(a2, relevo)), forca=forca, escala=2.0 / metros, vcor=True)


_pedra("muro", TXT.gres(px(1536), 8.0, COR["muro"], COR["muro_junta"], desvio=0.20, semente=41), 8.0, px(768))
# o centro das torres cobre 8 × 16 m, a contar da soleira das ameias: UV próprias em torre_ret
_t, _a = TXT.torre(px(1280), 8.0, COR["torre"], COR["torre_junta"], COR["torre_reboco"])
material("cantaria_torre", (1, 1, 1), 0.92, imagem("cantaria_torre", _t), normal=imagem("cantaria_torre_n", normais(_a[::2, ::2], 8.0)), forca=0.9,
         escala=2.0 / 8.0, vcor=True)
_pedra("cunhal", TXT.cunhal(px(1024), COR["cunhal"], COR["cunhal_junta"]), TXT.METROS_CUNHAL, px(1024), relevo=3.4, forca=1.0)
# cerca da vila e Porta da Cidade: pedra mais miúda, mais quente e com mais argamassa (c085, 087)
_pedra("cerca", TXT.gres(px(1536), 8.0, COR["cerca"], COR["cerca_junta"], foto_m=1.6, reboco=0.20, reboco_cor=COR["cerca_reboco"], desvio=0.26, miudo=True,
                         semente=44), 8.0, px(768))
_pedra("cunhal_porta", TXT.cunhal(px(512), COR["cunhal_porta"], COR["cerca_junta"], semente=57), TXT.METROS_CUNHAL, px(512), relevo=2.2, forca=0.6)
# topos dos muros, adarves e lajes gastas
_pedra("muro_topo", TXT.gres(px(1024), 8.0, COR["topo"], COR["topo_junta"], foto_m=2.67, desvio=0.12, contraste=0.5, semente=42), 8.0, px(512), forca=0.7)
# base ocre da albarrã sueste e pilar da albarrã da cerca (fa151, fa136); torres da cerca em taipa à vista (081–083)
_pedra("reboco", TXT.taipa(px(1024), 6.0, COR["taipa"], COR["taipa_falha"]), 6.0, px(512), forca=0.5)
_pedra("taipa", TXT.taipa(px(1024), 6.0, COR["taipa_vila"], COR["taipa_falha"], semente=75), 6.0, px(512), forca=0.5)
PC.materiais(material, px)                            # a cerca da vila tem a sua pedra e o seu reboco (pedra_cerca.py)
_pedra("cantaria_lisa", TXT.pedra_lisa(px(512), COR["aduelas"]), 1.5, px(512), forca=0.6)   # aduelas e ombreiras de grés aparelhado
material("reboco_amarelo", (0.86, 0.72, 0.42), 0.9)   # murete da escada da Porta da Cidade (foto 087)
material("terraco", (0.62, 0.36, 0.27), 0.9)          # terraços das torres (tijoleira vermelha nas fotos aéreas)
# chão do recinto: lajes irregulares de grés vermelho com juntas de terra (foto 004); a foto seaworn_stone_tiles
# (Poly Haven, CC0) recolorida, cada imagem cobre 4 m
material("abobada", (0.76, 0.46, 0.38), 0.9)          # extradorso rebocado e pintado de vermelho-rosa (fotos 008, 032, 053)
material("cantaria_clara", (0.82, 0.76, 0.63), 0.85)  # molduras e cornijas da Porta da Cidade (c085)
material("vidro_janela", (0.36, 0.41, 0.45), 0.25)    # vidrinhos: o cinzento-azulado do céu, não um vão preto
material("aro_verde", (0.13, 0.22, 0.17), 0.7)
material("piso_hall", (0.40, 0.37, 0.34), 0.95)       # calçada gasta por dentro dos arcos
material("sombra", (0.05, 0.045, 0.04), 1.0)
material("ferro", (0.13, 0.13, 0.14), 0.5)
material("madeira", (0.30, 0.20, 0.13), 0.8)          # folhas da porta da alcáçova (foto 101)
material("madeira_gasta", (0.54, 0.43, 0.35), 0.9)  # tabuado dos passadiços, castanho-claro gasto (fotos 060 e fb131)
material("estuque_sombra", (0.66, 0.64, 0.60), 0.9)  # fundo dos arcos da janela geminada das ruínas (foto 061)
material("aco", (0.62, 0.62, 0.60), 0.45)                # prumos, corrimão e cabos galvanizados dos passadiços
material("vidro", (0.12, 0.14, 0.16), 0.2)
material("bronze", (0.25, 0.32, 0.26), 0.5)          # estátua de D. Sancho I (bronze patinado, foto 023)
material("pedestal", (0.72, 0.68, 0.60), 0.8)
material("branco", (0.88, 0.86, 0.81), 0.8)           # molduras e cimalhas de cantaria caiada
_f = TXT.pedra_lisa(px(256), (0.285, 0.26, 0.222), semente=85)
material("capa_murete", (1, 1, 1), 0.95, imagem("capa_murete", _f[0]), normal=imagem("capa_murete_n", normais(_f[1], 1.0)), forca=0.8, escala=2.0 / 1.0)   # capeamento de pedra gasta do murete de fora (087)
material("reboco_branco", (0.86, 0.84, 0.79), 0.9)    # face de fora do murete da escada da Porta da Cidade (fb008)
material("degrau", (0.44, 0.43, 0.42), 0.9)           # degraus de pedra cinzento-escura (087)
material("cha_cobertura", (0.64, 0.50, 0.47), 0.9)    # cobertura plana rosa-acastanhada da casa de chá (ortofoto 2025)
material("cha_madeira", (0.47, 0.35, 0.26), 0.8)      # platibanda, montantes e pontão de madeira
material("toldo", (0.86, 0.83, 0.77), 0.9)
material("terra_fossa", (0.36, 0.25, 0.19), 1.0)       # fundo da fossa: terra escura e folhas (Street View, 2014)
material("degrau_rua", (0.76, 0.72, 0.65), 0.92)       # cordão dos degraus da rua da Porta do Sol (Street View, 2014)
material("penumbra", (0.20, 0.145, 0.115), 1.0)       # corredores e fundos dos vãos: grés à sombra
_f = TXT.pedra_lisa(px(256), (0.54, 0.35, 0.245), semente=83)[0]
material("fundo_vao", (1, 1, 1), 1.0, imagem("fundo_vao", _f), escala=2.0 / 1.5)   # fundo e ombreiras das janelas dos merlões e dos vãos em arco: a mesma pedra (046)
material("piso_sombra", (0.36, 0.33, 0.29), 1.0)
_f = arvores.textura_folhagem("folhosa", n=256, cor=(0.27, 0.36, 0.17), densidade=0.0)[..., :3]
material("sebe", (1, 1, 1), 0.95, imagem("sebe", _f), escala=2.0 / 1.4)
_f = arvores.textura_folhagem("folhosa", n=256, cor=(0.33, 0.47, 0.17), densidade=0.0)[..., :3]
_f = arvores.textura_folhagem("folhosa", n=256, cor=(0.25, 0.36, 0.14), densidade=0.0)[..., :3]
material("zimbro", (1, 1, 1), 0.95, imagem("zimbro", _f), escala=2.0 / 0.7)
material("zimbro_ramo", (0.33, 0.44, 0.18), 0.9)          # pontas claras dos ramos (se16)
material("hera", (1, 1, 1), 0.9, imagem("hera", _f))      # tufos nas faces das torres (c072)
material("seixo", (0.76, 0.66, 0.55), 0.95)           # caleiras de seixo miúdo no tijolo do jardim (038, 064)
material("agua_fonte", (0.30, 0.40, 0.40), 0.2)
COR_TIJOLO = (0.68, 0.37, 0.28)                       # ladrilho terracota do jardim (c092, 064)
_tj, _ta = TXT.tijolo(px(1024), COR_TIJOLO, (0.66, 0.50, 0.40))
_tj, _tn = imagem("tijolo_jardim", _tj), imagem("tijolo_jardim_n", normais(_ta, 1.76))
material("tijolo_jardim", (1, 1, 1), 0.92, _tj, normal=_tn, forca=0.6, vcor=True)
material("tijolo_obra", (1, 1, 1), 0.92, _tj, normal=_tn, forca=0.6, escala=2.0 / 1.76)
_tj, _ta = TXT.tijolo_grande(px(768), (0.52, 0.25, 0.145), (0.62, 0.41, 0.29))
material("tijolo_traicao", (1, 1, 1), 0.92, imagem("tijolo_traicao", _tj), normal=imagem("tijolo_traicao_n", normais(_ta[::2, ::2], 2.0)), forca=0.4, escala=2.0 / 2.24)
material("madeira_traicao", (0.36, 0.225, 0.165), 0.85)     # folha da Porta da Traição
_f = TXT.pedra_lisa(px(384), (0.57, 0.435, 0.345), semente=87)
material("degrau_gasto", (1, 1, 1), 0.95, imagem("degrau_gasto", _f[0]), normal=imagem("degrau_gasto_n", normais(_f[1], 1.6)), forca=0.7, escala=2.0 / 1.8)   # degraus e capa de terra da Porta da Traição
_tt, _ta = TXT.terreiro(px(1024), 9.0, (0.53, 0.375, 0.295), (0.61, 0.47, 0.39))
material("chao_terreiro", (1, 1, 1), 0.97, imagem("chao_terreiro", _tt), normal=imagem("chao_terreiro_n", normais(_ta[::2, ::2], 3.0)), forca=0.6, vcor=True)
material("claro", (0.86, 0.82, 0.76), 0.9)            # centro da roda do jardim exterior
TEX, ALT = textura_foto("roof_09", n=512, metros=4.0, cor=(0.60, 0.42, 0.30), contraste=1.0, saturacao=0.5, semente=45)
material("telha", (1, 1, 1), 0.85, imagem("telha", TEX), normal=imagem("telha_n", normais(ALT, 4.0)), forca=0.7, escala=0.5)
material("bandeira", (1, 1, 1), 0.8, imagem("bandeira", TXT.bandeira()))
material("bandeira_vermelha", (0.80, 0.12, 0.12), 0.8)
TEX, ALT = textura_relva()
material("relva", (1, 1, 1), 0.95, imagem("relva", TEX), normal=imagem("relva_n", normais(ALT, 1.0)), forca=0.4)
# chão de terra: nas fotos ao sol é ocre-bege (c. 200/160/110 sRGB, fotos 053 e 060), não rosado; fotos dry_ground_rocks
# e gravelly_sand (Poly Haven, CC0) recoloridas
TEX, ALT = textura_foto("dry_ground_rocks", n=1024, metros=8.0, cor=(0.74, 0.53, 0.33), contraste=1.25, saturacao=0.6,
                        variacao=0.14, semente=48)
material("terra", (1, 1, 1), 0.97, imagem("terra", TEX), normal=imagem("terra_n", normais(ALT, 8.0)), forca=0.4, escala=0.25)
TEX, ALT = textura_foto("gravelly_sand", n=512, metros=5.0, cor=(0.78, 0.62, 0.44), contraste=1.15, saturacao=0.5,
                        variacao=0.08, semente=49)
material("saibro", (1, 1, 1), 0.95, imagem("saibro", TEX), normal=imagem("saibro_n", normais(ALT, 5.0)), forca=0.3, escala=0.4)
material("asfalto", (0.40, 0.40, 0.41), 0.95)
material("calcada", (0.66, 0.64, 0.60), 0.95)
material("cinza_viz", (0.74, 0.74, 0.73), 0.9)        # a vila: um só cinzento
material("base", (0.33, 0.24, 0.19), 0.95)
material("arvore", (1, 1, 1), 0.9, None, vcor=True)
SE.materiais(material, px)

MEDIDAS = {}


def patine_muro(co, nrm):
    """Tom a grande escala (pedra reposta e velha: manchas de 4 a 14 m), pé mais escuro, faces a sul e poente mais quentes,
    norte mais frio, e a sala de passagem da Porta da Cidade à sombra."""
    x, y, z = co[:, 0], co[:, 1], co[:, 2]
    g = 0.6 * fbm(x + y * 0.31 + 500, y - x * 0.31 + 500 + z * 1.3, 14.0, 41) + 0.4 * fbm(x + 90, y + 90 + z * 0.9, 4.0, 42)
    v = 0.80 + 0.36 * g
    sol = np.clip(-nrm[:, 1] * 0.6 - nrm[:, 0] * 0.3, 0, 1)
    q = fbm(x + 40, y + 700 + z, 9.0, 44) - 0.5                     # troços mais vermelhos e troços mais ocres
    tom = np.stack([1.0 + 0.04 * sol, 1.0 - 0.01 * sol + 0.10 * q, 1.0 - 0.06 * sol + 0.10 * q], 1)
    norte = np.clip(nrm[:, 1], 0, 1)[:, None] * np.array([-0.06, -0.04, -0.01])
    pe = np.clip(1 - (z - cota(x, y)) / 1.6, 0, 1) * 0.12
    c = (v[:, None] * tom + norte) * (1 - pe)[:, None]
    u_, v_ = (co[:, :2] - TORREAO.O) @ TORREAO.t, (co[:, :2] - TORREAO.O) @ TORREAO.e
    sala = (u_ > 12.0) & (u_ < 18.9) & (v_ > 0.5) & (v_ < 11.0) & (z < 26.3)
    return np.clip(c * np.where(sala, 0.62, 1.0)[:, None], 0, 1)


def patine_torre(co, nrm):
    x, y, z = co[:, 0], co[:, 1], co[:, 2]
    g = 0.5 * fbm(x * 1.3 + 90, y * 1.3 + z * 0.9, 4.0, 43) + 0.5 * fbm(x + 300, y + z * 1.4 + 300, 11.0, 45)
    sol = np.clip(-nrm[:, 1] * 0.6 - nrm[:, 0] * 0.3, 0, 1)[:, None]
    tom = sol * np.array([1.03, 0.98, 0.93]) + (1 - sol) * np.array([0.96, 0.95, 0.95])
    e = PED.escorrer(co, nrm, fbm(x * 1.7 + y * 1.3, z * 0.25 + y, 0.45, 46))
    # a água escurece a pedra para um castanho-acinzentado, mais do que para o preto
    esc = 1 - (1 - e)[:, None] * np.array([1.0, 0.96, 0.90])
    return np.clip(tom * (0.84 + 0.30 * g)[:, None] * esc, 0, 1)


# ---------------------------------------------------------------- muralhas da alcáçova

ESP_PAR = 0.5       # espessura do parapeito
ALT_MERLAO = 1.0    # da soleira das ameias à ponta (LiDAR: topo − adarve 1,9–2,0 m; parapeito c. 1,0 m)

# espessura de cada pano (mediana das estações sem as torres e os corpos encostados, arredondada)
ESP = {"norte_oeste": 3.0, "norte_diagonal": 2.3, "norte": 3.0, "nordeste": 2.6, "leste": 2.5, "sueste": 2.5,
       "sul": 2.4, "sul_oeste": 2.6, "oeste": 3.0}
TORRES = {k: v for k, v in MUR["torres"].items() if v}
TORRE_PL = {k: shapely.Polygon(v["cantos"]) for k, v in TORRES.items()}
# a casa da guarda (corpo coberto sobre a entrada, x −26,5..−11,5, y −71..−51,5; LiDAR: terraço 55,5–56, parapeito
# 57,5) conta como torre para os panos: o pano sul acaba nela a nascente e o sul-poente a poente
CASA_GUARDA = [(-26.6, -71.0), (-11.4, -71.0), (-11.4, -51.6), (-26.6, -51.6)]
OBST_PL = dict(TORRE_PL, casa_guarda=shapely.Polygon(CASA_GUARDA))


def perto_torre(p, folga=0.4):
    pt = shapely.Point(float(p[0]), float(p[1]))
    return any(pl.buffer(folga).contains(pt) for pl in OBST_PL.values())


def pe_muro(pts):
    """Cota do pé do muro: o chão mais baixo à volta de cada ponto, 1,5 m abaixo (o terreno corta o resto)."""
    return np.array([min(cota(p[0] + dx, p[1] + dy) for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))) - 1.5
                     for p in pts])


def _prolongar(e):
    """Prolonga as pontas de um pano ao longo do seu eixo até entrarem na torre mais próxima (até 4 m): algumas
    pontas medidas param a 1–2 m da torre e deixavam uma fresta entre o pano e a torre (vista f046_menagem)."""
    e = list(e)
    for ponta in (0, -1):
        c0 = np.array(e[ponta]["c"], float)
        c1 = np.array(e[3 if ponta == 0 else -4]["c"], float)
        t = unit(c0 - c1)
        pt = shapely.Point(*c0)
        alvo = min(OBST_PL.values(), key=lambda pl: pl.distance(pt))
        if alvo.distance(pt) > 3.0:
            continue
        novos = []
        nn = np.array(e[ponta]["n"], float)
        dentro = alvo.buffer(-0.4)
        viz = e[:12] if ponta == 0 else e[-12:]
        f_med = float(np.clip(np.median([x["fora"] for x in viz]), -1.6, 2.2))
        for k in range(1, 17):
            q = c0 + t * 0.5 * k
            novos.append(dict(e[ponta], c=[float(q[0]), float(q[1])]))
            # o eixo do pano está desviado de c pela face de fora: as duas faces têm de entrar na torre
            if dentro.contains(shapely.Point(*(q + nn * (f_med - 1.4)))):
                break
        e = (novos[::-1] + e) if ponta == 0 else (e + novos)
    return e


def estacoes(nome):
    e = _prolongar([x for x in MUR["panos"][nome]["estacoes"] if x])
    c = np.array([x["c"] for x in e])
    n = np.array([x["n"] for x in e])
    fora = np.array([x["fora"] for x in e])
    topo = np.array([x["topo"] for x in e])
    adarve = np.array([x["adarve"] for x in e])
    esp = ESP[nome]
    torre = np.array([perto_torre(p, 1.9) for p in c])   # o perfil ignora células a menos de 1,9 m das torres
    f = np.where(torre, np.nan, np.clip(fora, -1.6, 2.2))
    idx = np.arange(len(f))
    ok = ~np.isnan(f)
    f = np.interp(idx, idx[ok], f[ok]) if ok.any() else np.full(len(f), esp / 2)
    ext = c + n * suave(f, 9, 2.0)[:, None]
    ext, n2, fi = _endireitar(ext, n)
    tp = np.where(torre, np.nan, topo)
    ok = ~np.isnan(tp)
    tp = np.interp(idx, idx[ok], tp[ok]) if ok.any() else topo
    # o LiDAR alterna pontas dos merlões e soleiras das ameias: a linha dos merlões é o máximo em 2,5 m, nivelada
    topo_s = _patamares(ndi.maximum_filter1d(tp, 5, mode="nearest"))
    soleira = topo_s - ALT_MERLAO
    ad = np.where(torre, np.nan, adarve)
    ok = ~np.isnan(ad)
    ad = np.interp(idx, idx[ok], ad[ok]) if ok.any() else adarve
    ad = _patamares(ndi.median_filter(ad, 9, mode="nearest"), tol=0.45)
    ad = np.minimum(ad, soleira - 0.85)
    ad = np.maximum(ad, soleira - 1.25)
    rs = lambda v: np.interp(fi, idx, v)  # noqa: E731
    c = np.stack([rs(c[:, 0]), rs(c[:, 1])], 1)
    return c, n2, ext, esp, rs(soleira), rs(topo_s), rs(ad)


MERLOES = []   # (x, y, z) de cada merlão, para medir e conferir

# merlões dos panos da alcáçova: largos, com intervalos estreitos (contados nas fotos 038, 046, 065, fa140 e fa151 e na
# superfície do LiDAR: 9 no troço baixo do pano sul, 17–18 em 44 m do pano leste, 7 em 14 m do pano nordeste)
PER_PANO, L_PANO = 2.35, 1.65
# no pano a sul da torre do Centro as janelas dos merlões e os vãos do parapeito veem-se de lado a lado (046, 043)
PASSANTES = ("sueste",)


def _troco_visivel(p):
    return not any(pl.buffer(0.02).contains(shapely.Point(float(p[0]), float(p[1]))) for pl in OBST_PL.values())


def _corte_pano(nome, p):
    """Estações dos panos leste e sueste que cairiam em cima da face poente da torre do Centro (LiDAR: diante dela há só um
    patamar a 52,5 m): True se a estação fica."""
    if nome not in ("leste", "sueste"):
        return True
    A = np.array(TORRES["centro"]["cantos"][3])
    s = float((np.asarray(p, float) - A) @ unit(np.array(TORRES["centro"]["cantos"][2]) - A))
    return s >= 10.3 if nome == "leste" else s <= 0.35


def _ficam(nome, fora_l, dent_l):
    """Estações que se desenham: fora das torres, mais as das pontas até as duas faces entrarem na torre."""
    N = len(fora_l)
    keep = np.array([not perto_torre((a + b) / 2, -0.3) for a, b in zip(fora_l, dent_l)])
    dentro2 = lambda i: perto_torre(fora_l[i], -0.05) and perto_torre(dent_l[i], -0.05)  # noqa: E731
    if keep.any():
        for ordem in (range(int(np.argmax(keep)) - 1, -1, -1), range(N - int(np.argmax(keep[::-1])), N)):
            for i in ordem:
                keep[i] = True
                if dentro2(i):
                    break
    return keep & np.array([_corte_pano(nome, p) for p in dent_l])


def _merloes_pano(s, fora_l, keep, sol):
    """Merlões (s0, s1) por troço direito e nivelado: num canto de fora encontram-se no canto, num canto de dentro param
    antes, contra uma torre deixam 0,35 m."""
    N = len(s)
    tg = np.diff(fora_l, axis=0)
    tg /= np.linalg.norm(tg, axis=1)[:, None] + 1e-12
    bom = [keep[i] and keep[i + 1] and abs(sol[i + 1] - sol[i]) < 0.02 and _troco_visivel((fora_l[i] + fora_l[i + 1]) / 2)
           for i in range(N - 1)]
    trocos, cur = [], []
    for i in range(N - 1):
        if bom[i] and cur and cur[-1] == i - 1 and float(tg[i - 1] @ tg[i]) > math.cos(math.radians(12)):
            cur.append(i)
        else:
            if cur:
                trocos.append(cur)
            cur = [i] if bom[i] else []
    if cur:
        trocos.append(cur)
    out = []
    for tr in trocos:
        folga = []
        for i, viz in ((tr[0], tr[0] - 1), (tr[-1], tr[-1] + 1)):
            if 0 <= viz < N - 1 and bom[viz]:
                a, b = (tg[viz], tg[i]) if viz < i else (tg[i], tg[viz])
                convexo = a[0] * b[1] - a[1] * b[0] < 0     # o lado de fora fica à esquerda do sentido de marcha
                folga.append(0.0 if convexo else ESP_PAR + 0.08)
            elif 0 <= viz < N - 1 and keep[viz] and keep[viz + 1] and abs(sol[viz + 1] - sol[viz]) >= 0.02:
                folga.append(0.05)
            else:
                folga.append(0.35)
        a0, a1 = s[tr[0]] + folga[0], s[tr[-1] + 1] - folga[1]
        if a1 - a0 < 0.8:
            continue
        k = max(1, int(round((a1 - a0 + PER_PANO - L_PANO) / PER_PANO)))
        L = min(L_PANO, a1 - a0)
        if k > 1:
            L = min(L_PANO, (a1 - a0 - 0.5 * (k - 1)) / k)
            passo = (a1 - a0 - L) / (k - 1)
            lista = [(a0 + j * passo, a0 + j * passo + L) for j in range(k)]
        else:
            lista = [((a0 + a1 - L) / 2, (a0 + a1 + L) / 2)]
        out.append(lista)
    return out


def pano(m, nome):
    """Um pano de muralha: faces de fora e de dentro até ao pé, adarve, parapeito com vãos em arco por baixo dos intervalos
    (046: largos por dentro, frestas por fora) e merlões largos com janela. A normal à esquerda de marcha é a de fora."""
    c, n, ext, esp, sol, topo, ad = estacoes(nome)
    s = _s_linha(ext)
    grupos = _merloes_pano(s, ext, _ficam(nome, ext, ext - n * esp), sol)
    LF = 0.3                       # meia largura do troço de parede que leva o vão
    frestas = []
    for lista in grupos:
        for (a0, a1), (b0, b1) in zip(lista[:-1], lista[1:]):
            sc = (a1 + b0) / 2
            q = [_no_s(ext, s, sc + x) for x in (-LF, 0, LF)]
            reto = abs(np.cross(np.append(unit(q[1] - q[0]), 0), np.append(unit(q[2] - q[1]), 0))[2]) < 0.02
            nivel = abs(np.interp(sc - LF, s, sol) - np.interp(sc + LF, s, sol)) + abs(np.interp(sc - LF, s, ad) - np.interp(sc + LF, s, ad)) < 0.02
            if reto and nivel:
                frestas.append(sc)
    (c, n, ext, sol, topo, ad), s = _inserir([c, n, ext, sol, topo, ad], s, [x for sc in frestas for x in (sc - LF, sc + LF)])
    fica = np.array([not any(sc - LF + 1e-6 < x < sc + LF - 1e-6 for sc in frestas) for x in s])
    c, n, ext, sol, topo, ad, s = (v[fica] for v in (c, n, ext, sol, topo, ad, s))
    if nome == "norte_diagonal":
        ad = np.full(len(ad), TRA.Z_ADARVE[0])      # nuvem: plano até aos degraus junto à torre
    frestas_porta = []
    porta = None                   # Porta da Traição: a face de dentro abre-se num troço só, direito, de 2,8 m
    if nome == "norte_diagonal":
        sp = float(shapely.LineString(ext).project(shapely.Point(*TRA.PORTA)))
        porta = (sp - 1.4, sp + 1.4)
        (c, n, ext, sol, topo, ad), s = _inserir([c, n, ext, sol, topo, ad], s, porta)
    fora_l, dent_l, par_l = ext, ext - n * esp, ext - n * ESP_PAR
    pe_f, pe_d = pe_muro(fora_l + n * 0.4), pe_muro(dent_l - n * 0.4)
    N = len(c)
    keep = _ficam(nome, fora_l, dent_l)
    # a textura corre seguida ao longo do pano, a contar de um ponto próprio (cada troço tem c. 0,5 m: a recomeçar em cada um, a mesma nesga
    # de pedra repetia-se e desenhava riscas)
    u0 = 3.1 * MUR["panos"].index(nome) if isinstance(MUR["panos"], list) else 3.1 * list(MUR["panos"]).index(nome)
    s_f, s_d = _s_linha(fora_l) + u0, _s_linha(dent_l) + u0 + 4.7
    cima = (0, 0, 1)
    for a in range(N - 1):
        b = a + 1
        if not (keep[a] and keep[b]):
            continue
        nn = np.append(unit(n[a] + n[b]), 0)
        sm = (s[a] + s[b]) / 2
        F = Face(fora_l[a], fora_l[b], nn)
        fr = next((sc for sc in frestas if abs(sc - sm) < 0.02), None)
        cont = [(0, pe_f[a]), (F.L, pe_f[b]), (F.L, sol[b]), (0, sol[a])]
        P_ = Face(par_l[a], par_l[b], -nn)
        contp = [(0, ad[a]), (P_.L, ad[b]), (P_.L, sol[b]), (0, sol[a])]
        na_porta = porta is not None and porta[0] < sm < porta[1]      # aí a face de fora faz-se de uma vez, com o arco da Porta da Traição
        if fr is None:
            if not na_porta:
                PED.parede(m, F, cont, None, "muro", lados=(False, False), malha=(9, 2.0), desloc=(s_f[a], u0))
            face_n(m, P_.pts(contp), -nn, "muro")
        else:
            z_ = float(max(ad[a], ad[b]))
            zt = min(z_ + 0.72, float(sol[a]) - 0.08)
            dentro = arco_redondo(P_.L / 2, 0.40, z_ + 0.03, zt - 0.20, 8)
            h_ = (zt - z_ - 0.03)
            larg_f = 0.30 if nome in PASSANTES else 0.09
            fora = [(F.L / 2 + (x - P_.L / 2) * larg_f / 0.40, z_ + 0.08 + (z - z_ - 0.03) * (h_ - 0.10) / h_) for x, z in dentro]
            if na_porta:
                frestas_porta.append([F.p(*q) for q in fora])
            else:
                PED.parede(m, F, cont, [fora], "muro", lados=(False, False), malha=(9, 2.2), desloc=(s_f[a], u0))
            parede_furada(m, P_, contp, [dentro], "muro")
            janela_fresta(m, F, P_, fora, dentro, 0.0, "muro", "fundo_vao", passante=nome in PASSANTES)
        D_ = Face(dent_l[a], dent_l[b], -nn)
        if porta is None or not porta[0] < sm < porta[1]:
            PED.parede(m, D_, [(0, pe_d[a]), (D_.L, pe_d[b]), (D_.L, ad[b]), (0, ad[a])], None, "muro", lados=(False, False), malha=(9, 2.2), desloc=(s_d[a], u0 + 2.3))
        face_n(m, [(*dent_l[a], ad[a]), (*par_l[a], ad[a]), (*par_l[b], ad[b]), (*dent_l[b], ad[b])], cima, "muro_topo")
        face_n(m, [(*par_l[a], sol[a]), (*fora_l[a], sol[a]), (*fora_l[b], sol[b]), (*par_l[b], sol[b])], cima, "muro_topo")
    if porta:
        ia, ib = (int(np.argmin(np.abs(s - q))) for q in porta)
        FP = TRA.face_do_pano(dent_l[ia], dent_l[ib])
        cont = [(0, TRA.Z_SOLEIRA - 0.5), (FP.L, TRA.Z_SOLEIRA - 0.5), (FP.L, ad[ib])] + [(float((dent_l[k] - FP.A) @ FP.t), ad[k]) for k in range(ib - 1, ia, -1)] + [(0, ad[ia])]
        PED.parede(m, FP, cont, [[(FP.L / 2 + q, z) for q, z in TRA.vao()]], "muro", lados=(False, False), malha=(1.4, 2.2), desloc=(s_d[ia], u0 + 2.3))
        MEDIDAS["_face_traicao"] = FP
        FE = Face(fora_l[ia], fora_l[ib], np.append(TRA.N_PANO, 0))
        em_s = lambda q: (float((np.asarray(q)[:2] - FE.A) @ FE.t), float(q[2]))      # noqa: E731
        cont = [(0, pe_f[ia]), (FE.L, pe_f[ib]), (FE.L, sol[ib])] + [(float((fora_l[k] - FE.A) @ FE.t), sol[k]) for k in range(ib - 1, ia, -1)] + [(0, sol[ia])]
        sc = float((TRA.PORTA - FE.A) @ FE.t)
        furos = [[em_s(q) for q in f] for f in frestas_porta] + [[(sc + q, z) for q, z in TRA.vao_fora()]]
        PED.parede(m, FE, cont, furos, "muro", lados=(False, False), malha=(1.4, 2.0), desloc=(s_f[ia], u0))
        MEDIDAS["_face_traicao_fora"] = (FE, sc)
        MEDIDAS["traicao_flecha_fora"] = round(float(max(abs((fora_l[k] - FE.A) @ TRA.N_PANO) for k in range(ia, ib + 1))), 3)
    # topos dos troços (junto às torres e nas pontas)
    for i in range(N):
        if not keep[i]:
            continue
        for viz in (i - 1, i + 1):
            if viz < 0 or viz >= N or not keep[viz]:
                k_ = i + (i - viz)
                t_ = unit(fora_l[i] - fora_l[k_]) if 0 <= k_ < N else unit(fora_l[i] - c[i])
                face_n(m, [(*fora_l[i], pe_f[i]), (*dent_l[i], pe_d[i]), (*dent_l[i], ad[i]), (*par_l[i], ad[i]),
                           (*par_l[i], sol[i]), (*fora_l[i], sol[i])], np.append(t_, 0), "muro")
    for lista in grupos:
        for s0, s1 in lista:
            pa, pb = _no_s(fora_l, s, s0), _no_s(fora_l, s, s1)
            sm = (s0 + s1) / 2
            F = Face(pa, pb, np.append(_no_s(n, s, sm), 0))
            z0, z1 = float(np.interp(sm, s, sol)), float(np.interp(sm, s, topo))
            merlao(m, F, 0.0, F.L, z0, z1, ESP_PAR, "muro", mat_vao="fundo_vao", passante=nome in PASSANTES)
            MERLOES.append((*((pa + pb) / 2), z1))
    return dict(ext=fora_l, dent=dent_l, ad=ad, sol=sol, topo=topo, merloes=sum(len(g) for g in grupos))


# guardas de ferro: pano norte-oeste, por cima da escada (005, 028, 071), e sul-poente, junto à casa da guarda (013, fb039, c079). Nos outros as
# fotografias mostram a borda de dentro do adarve sem guarda: norte e diagonal 004, 005 e 028; nordeste 029 e c072; leste 046 e fb041; sueste
# e sul 038, 016 e fb108; oeste 064. No diagonal a fotografia da Porta da Traição (Tiago, dez. 2026) já mostra a guarda
GUARDAS = ("norte_oeste", "norte_diagonal", "sul_oeste")


def muralhas():
    m = Malha(["muro", "muro_topo", "penumbra", "fundo_vao"])
    INFO = {}
    for nome in MUR["panos"]:
        INFO[nome] = pano(m, nome)
        if nome == "norte_diagonal":
            v = INFO[nome]
            MEDIDAS["degraus_adarve_norte"] = TRA.degraus_adarve(m, v["dent"], v["dent"] + (v["ext"] - v["dent"]) * (1 - ESP_PAR / ESP[nome]), TORRE_PL["norte"])
    m.objeto("alcacova_panos", "muralhas", GRUPOS["Muralhas"], uv=2.0, vcor=patine_muro, recalc=False)
    g = Malha(["ferro", "aco"])
    canto = shapely.LineString(INFO["norte_oeste"]["dent"])
    for nome in GUARDAS:
        v = INFO[nome]
        d, ad = v["dent"], v["ad"]
        pts = [(*(d[i] + unit(v["ext"][i] - d[i]) * 0.12), ad[i] if nome != "norte_diagonal" else TRA.z_adarve(d[i]))
               for i in range(len(d)) if not perto_torre(d[i], 0.6 if nome != "norte_diagonal" else 0.2)
               and (nome != "norte_diagonal" or canto.distance(shapely.Point(*d[i])) > 1.5)]      # não passa por cima do outro pano
        trecho = []
        for p in pts + [None]:
            if p is not None and (not trecho or math.dist(p[:2], trecho[-1][:2]) < 1.2):
                trecho.append(p)
                continue
            if len(trecho) > 3:
                guarda(g, trecho[::2] + ([trecho[-1]] if len(trecho) % 2 == 0 else []), "aco" if nome == "norte_diagonal" else "ferro", alt=1.0, passo=1.6,
                       r=0.013 if nome == "norte_diagonal" else 0.02, travessas=(0.5,))
            trecho = [p] if p is not None else []
    g.objeto("guardas_adarves", "muralhas", GRUPOS["Muralhas"], uv=None, recalc=False)
    MEDIDAS["panos"] = {k: {"adarve_mediana": round(float(np.median(v["ad"])), 2),
                            "merloes_mediana": round(float(np.median(v["topo"])), 2),
                            "espessura": ESP[k], "merloes": v["merloes"]} for k, v in INFO.items()}
    MEDIDAS["merloes_alcacova"] = len(MERLOES)
    return INFO


# ---------------------------------------------------------------- torres, coroamentos e passagens em arco

def _inset(q, d):
    """Vértices do polígono convexo q (anti-horário) recuados d para dentro, em esquadria (mesma ordem)."""
    q = [np.asarray(p, float) for p in q]
    n = len(q)
    out = []
    for i in range(n):
        a, b, c = q[i - 1], q[i], q[(i + 1) % n]
        t0, t1 = unit(b - a), unit(c - b)
        n0, n1 = np.array([-t0[1], t0[0]]), np.array([-t1[1], t1[0]])   # normais para dentro (polígono anti-horário)
        bis = n0 + n1
        out.append(b + bis * d / max(1.0 + float(n0 @ n1), 0.3))
    return out


# merlões por face, cantos incluídos: (faces compridas, faces curtas, largura), contados nas fotografias e conferidos na nuvem do LiDAR
# (pontos a menos de 0,75 m da face: 1,0 m entre a soleira e a capa): menagem c072, fa142; Centro 046, fa134; Segredo fa136, fa146; sueste e
# albarrã sueste fa151; Mulheres 011; porta 000, 011, 047; norte 071, fa142; oeste e albarrã nordeste HlbA-e-MT8I (de cima) e 020
MERLOES_TORRE = {"menagem": (9, 6, 1.10), "centro": (7, 5, 1.00), "segredo": (7, 5, 0.95), "sueste": (5, 5, 0.95),
                 "porta": (4, 3, 1.15), "mulheres": (6, 6, 1.00), "oeste": (3, 3, 1.35), "norte": (4, 3, 1.10),
                 "albarra_sueste": (3, 3, 1.80), "albarra_nordeste": (3, 3, 1.60)}
# faces que não seguem o par comprida/curta: (nome, ponto cardeal) -> (número, largura)
MERLOES_FACE = {("albarra_nordeste", "E"): (4, 1.15)}


def _inicios(L, k, w):
    return [j * (L - w) / (k - 1) for j in range(k)]


def _faixas_escorr(nome, F):
    """Escorrências escuras por baixo das ameias, só nas faces em que as fotografias as mostram (G13): menagem leste (c072), Centro
    leste (fa140) e Segredo leste (fa136). Devolve (abcissa, meia largura, fração da altura, força)."""
    if F.n[0] < 0.7 or nome not in ("menagem", "centro", "segredo"):
        return None
    # posições em fração da largura a contar do lado sul (à esquerda de quem olha de nascente)
    fr = {"menagem": [(0.14, 0.42, 0.70, 0.50), (0.44, 0.50, 0.86, 0.55), (0.66, 0.36, 0.62, 0.48)],
          "centro": [(0.30, 0.40, 0.78, 0.52), (0.53, 0.45, 0.92, 0.55), (0.75, 0.36, 0.66, 0.48)],
          "segredo": [(0.22, 0.34, 0.70, 0.50), (0.45, 0.40, 0.85, 0.52), (0.68, 0.34, 0.62, 0.48)]}[nome]
    sul_a = F.A[1] < F.B[1]
    return [((f if sul_a else 1 - f) * F.L, w, h, q) for f, w, h, q in fr]


def torre_ret(m, nome, q, topo, mat="cantaria_torre", base=None, vaos=None, canto="cunhal"):
    """Torre retangular de cantos q: faces do pé à soleira das ameias (base = (cota, material) para o embasamento), parapeito
    com frestas nos intervalos alternados, merlões contados (os dos cantos em L) e terraço. vaos: {índice da face: função
    (Face) → contornos a furar e que desenha o vão}."""
    q = ccw(q)
    n = 4
    sol, piso = topo - ALT_MERLAO, topo - 2.0
    qi = _inset(q, ESP_PAR)
    cen = np.mean(q, 0)
    pe = [min(cota(*(p + unit(p - cen) * 0.8)), cota(*p)) - 1.5 for p in q]
    Ls = [float(np.linalg.norm(q[(i + 1) % n] - q[i])) for i in range(n)]
    nl, nc, w = MERLOES_TORRE[nome]
    longa = [Ls[i] >= max(Ls) - 0.4 for i in range(n)]
    ks, ws = [nl if longa[i] else nc for i in range(n)], [w] * n
    for i in range(n):
        t_ = unit(q[(i + 1) % n] - q[i])
        lado_ = "NESO"[int(((math.degrees(math.atan2(t_[1], -t_[0])) + 45) % 360) // 90)]
        ks[i], ws[i] = MERLOES_FACE.get((nome, lado_), (ks[i], ws[i]))
    total = 0
    k_t = list(MERLOES_TORRE).index(nome)
    for i in range(n):
        j = (i + 1) % n
        t = unit(q[j] - q[i])
        F = Face(q[i], q[j], np.array([t[1], -t[0]]))
        faixas = _faixas_escorr(nome, F)
        if faixas:
            PED.ESCORR.append((F, sol, min(cota(*q[i]), cota(*q[j])), faixas))
        G = Face(qi[i], qi[j], -F.n)                      # face de dentro do parapeito
        # a imagem do centro conta da soleira para baixo e do eixo da face para os lados (nas faces compridas, dois
        # períodos); espelhada e deslocada de face para face
        alt_ = max(16.0, sol - min(pe[i], pe[j]) + 0.6)
        esp_, du, dv = (1 if (k_t + i) % 2 else -1), 0.55 * math.sin(k_t * 2.3 + i * 1.9), 0.45 * math.sin(k_t * 1.1 + i * 2.7)
        uvc = lambda s, z, L=F.L, a=alt_, e=esp_, x=du, y=dv: (e * (s - L / 2) + (4.0 if L < 11 else 8.0) + x, (1 - (sol - z + y) / a) * 8.0)  # noqa: E731
        w = ws[i]
        ini = _inicios(Ls[i], ks[i], w)
        furos, furos_d = [], []
        for a, b in list(zip(ini[:-1], ini[1:]))[::2 if ks[i] > 4 else 1]:
            sc = (a + w + b) / 2
            fo = ret(sc - 0.045, sc + 0.045, piso + 0.22, piso + 0.76)
            de = ret(sc - ESP_PAR - 0.18, sc - ESP_PAR + 0.18, piso + 0.12, piso + 0.76)
            furos.append(fo)
            furos_d.append(de)
            janela_fresta(m, F, G, fo, de, 0.0, "muro", "fundo_vao")
        if vaos and i in vaos:
            furos = furos + vaos[i](F)
        z0a, z0b = pe[i], pe[j]
        # cada face entra num sítio diferente da imagem (as mesmas pedras não se repetem de torre para torre)
        PED.parede(m, F, [(0, z0a), (F.L, z0b), (F.L, sol), (0, sol)], furos, mat, canto=canto, lados=(canto == "cunhal",) * 2, base=base,
                   desloc=((k_t * 2.9 + i * 1.7) % 8.0, (k_t * 1.3 + i * 3.1) % 8.0), malha=(0.24, 0.5) if faixas else (1.5, 1.5), uv_centro=uvc if canto == "cunhal" else None,
                   chao=lambda s, F=F: float(cota(*F.p(s, 0)[:2])))
        parede_furada(m, G, ret(0, G.L, piso, sol), furos_d, "muro")
        face_n(m, [(*q[i], sol), (*q[j], sol), (*qi[j], sol), (*qi[i], sol)], (0, 0, 1), "muro_topo")
        for k_, s0 in enumerate(ini[1:-1]):     # seteiras: só em alguns merlões da menagem, a sul e a nascente (c072)
            merlao(m, F, s0, s0 + w, sol, topo, ESP_PAR, canto, janela=nome == "menagem" and max(F.n[0], -F.n[1]) > 0.7 and k_ in (1, 4), mat_vao="fundo_vao")
        # merlão do canto, em L, comum às duas faces
        h = (i - 1) % n
        t0 = unit(q[i] - q[h])
        nin0, nin1 = np.array([-t0[1], t0[0]]), np.array([-t[1], t[0]])
        caixa(m, [q[i] - t0 * ws[h], q[i], q[i] + t * w, q[i] + t * w + nin1 * ESP_PAR, qi[i], q[i] - t0 * ws[h] + nin0 * ESP_PAR],
              sol - 0.02, topo, canto)
        total += len(ini) - 1
        MERLOES.append((*q[i], topo))
    face_n(m, [(*p, piso) for p in qi], (0, 0, 1), "terraco")
    MEDIDAS.setdefault("torres", {})[nome] = {"planta": [round(Ls[0], 2), round(Ls[1], 2)], "merloes_pontas": round(topo, 2),
                                              "terraco": round(piso, 2), "merloes": total,
                                              "merloes_por_face": ks}


def merloes_face(m, F, s0, s1, sol, topo, mat, k, w, janela=False):
    """k merlões de largura w entre as abcissas s0 e s1 da face F."""
    passo = (s1 - s0 - w) / max(k - 1, 1)
    for j in range(k):
        a = s0 + j * passo if k > 1 else (s0 + s1 - w) / 2
        merlao(m, F, a, a + w, sol, topo, ESP_PAR, mat, janela=janela, mat_vao="fundo_vao" if janela else None)
        MERLOES.append((*(F.A + F.t * (a + w / 2)), topo))


def braco_arco(m, A, B, w, z_pe, ad, sc, larg, zs, zimp, mat, merl=(3, 1.8), s_m=(0.2, None), aduelas=True, k=14):
    """Braço de albarrã (ou de torre) de eixo A→B e largura w, atravessado por um arco aberto: paredes, intradorso, adarve,
    parapeitos e merlões dos dois lados."""
    A, B = np.asarray(A, float), np.asarray(B, float)
    t = unit(B - A)
    nl = np.array([-t[1], t[0]])
    Fe, Fd = Face(A + nl * w / 2, B + nl * w / 2, nl), Face(A - nl * w / 2, B - nl * w / 2, -nl)
    cont = arco_redondo(sc, larg, zs, zimp, k)
    parede = [(0, z_pe), (sc - larg / 2, z_pe), (sc + larg / 2, z_pe), (Fe.L, z_pe), (Fe.L, ad + 1.0), (0, ad + 1.0)]
    for F in (Fe, Fd):
        parede_furada(m, F, parede, [cont], mat)
        G = F.recuada(-ESP_PAR)
        face_n(m, G.pts(ret(0, F.L, ad, ad + 1.0)), -F.n3, mat)
        face_n(m, [F.p(0, ad + 1.0), F.p(F.L, ad + 1.0), G.p(F.L, ad + 1.0), G.p(0, ad + 1.0)], (0, 0, 1), "muro_topo")
        k_, w_ = merl
        merloes_face(m, F, s_m[0], F.L - 0.2 if s_m[1] is None else s_m[1], ad + 1.0, ad + 2.0, mat, k_, w_)
        if aduelas:
            r = larg / 2
            aduelas_arco(m, F, linha_redonda(sc, r + 0.01, zimp, 15), linha_redonda(sc, r + 0.5, zimp, 15), ["cantaria_lisa"], 0.03)
    tunel(m, Fe.pts(cont), Fd.pts(cont), mat, "terraco", sem=(0,))
    # topo do lado da muralha: sem ele via-se o braço por dentro, a pairar sobre o adarve
    C = Face(Fe.p(0, 0)[:2], Fd.p(0, 0)[:2], -t)
    for c_ in (ret(0, w, z_pe, ad), ret(0, ESP_PAR, ad, ad + 1.0), ret(w - ESP_PAR, w, ad, ad + 1.0)):
        face_n(m, C.pts(c_), C.n3, mat)
    face_n(m, [Fe.p(0, ad, -ESP_PAR), Fe.p(Fe.L, ad, -ESP_PAR), Fd.p(Fd.L, ad, -ESP_PAR), Fd.p(0, ad, -ESP_PAR)], (0, 0, 1), "muro_topo")


BRACOS = {}


def _bloco_saliente(m, F, pts, e, mat):
    """Pedra de contorno pts (s, z), qualquer polígono, saliente e metros da face F."""
    pl = shapely.geometry.polygon.orient(shapely.Polygon(pts))
    c = list(pl.exterior.coords)[:-1]
    for t in triangulos(pl):
        face_n(m, F.pts(t, e), F.n3, mat)
    for (s0, z0), (s1, z1) in zip(c, c[1:] + c[:1]):
        face_n(m, [F.p(s0, z0), F.p(s1, z1), F.p(s1, z1, e), F.p(s0, z0, e)], np.array([*(F.t * (z1 - z0)), s0 - s1]), mat)


def _seteira_alta(m, nome, s_canto, z0, z1):
    """Seteira alta e estreita da face leste (c072 na menagem, fa140 no Centro): abcissa contada do canto sueste."""
    def f(F):
        s_ = float((np.array(TORRES[nome]["cantos"][0]) - F.A) @ F.t)
        sc = s_ + (s_canto if s_ < F.L / 2 else -s_canto)
        cont = ret(sc - 0.065, sc + 0.065, z0, z1)
        nicho(m, F, cont, 0.9, "cantaria_lisa", "sombra")
        MEDIDAS.setdefault("seteiras_altas", {})[nome] = dict(do_canto_sueste=s_canto, z=[z0, z1])
        return [cont]
    return f


def _porta_centro(m):
    """Porta da torre do Centro (046): vão em arco quebrado aberto, 1,1 m de largo, soleira a 52,85 m, fecho a 54,8 m, eixo a
    4,25 m do canto sudoeste, com quatro aduelas grandes (arquivolta de 2,2 m)."""
    def f(F):
        s_ = float((np.array(TORRES["centro"]["cantos"][3]) - F.A) @ F.t)     # canto sudoeste nesta face
        sc = s_ + (4.25 if s_ < F.L / 2 else -4.25)
        cont = arco_quebrado(sc, 1.10, 52.85, 54.10, 54.82, 12)
        nicho(m, F, cont, 2.4, "cantaria_lisa", "sombra", "terraco")
        # quatro aduelas grandes, duas por lado, de extradorso direito (046): a de baixo alarga até 1,08 m do eixo e a de
        # cima fecha em bico, a 1,25 m da nascença
        arco = linha_quebrada(sc, 0.56, 54.10, 0.73, 16)
        for sg, meio in ((1, arco[:9]), (-1, arco[8:][::-1])):           # da nascença ao fecho
            x = lambda d: sc + sg * d  # noqa: B023, E731
            baixo = meio[:6] + [(x(0.60), 55.00), (x(0.77), 55.01), (x(1.08), 54.11)]
            cima = [(meio[5][0], meio[5][1] + 0.02)] + meio[6:8] + [(x(0.012), meio[8][1]), (x(0.012), 55.35), (x(0.56), 55.01)]
            for pts in (baixo, cima):
                _bloco_saliente(m, F, pts, 0.045, "cantaria_lisa")
        for sg in (-1, 1):                                                  # ombreiras em blocos
            for z0, z1 in ((52.87, 53.27), (53.29, 53.69), (53.71, 54.08)):
                a, b = sorted((sc + sg * 0.56, sc + sg * 1.08))
                caixa(m, [F.p(a, 0, -0.02)[:2], F.p(b, 0, -0.02)[:2], F.p(b, 0, 0.04)[:2], F.p(a, 0, 0.04)[:2]], z0, z1, "cantaria_lisa")
        MEDIDAS["porta_centro"] = dict(largura=1.10, soleira=52.85, fecho=54.82, eixo_do_canto_sw=4.25)
        return [cont]
    return f


def _porta_menagem(m):
    """Porta da torre de menagem para o adarve (c072): face sul, 4,4 m do canto poente, soleira a 59,95 m."""
    def f(F):
        s_ = float((np.array(TORRES["menagem"]["cantos"][3]) - F.A) @ F.t)
        sc = s_ + (4.4 if s_ < F.L / 2 else -4.4)
        cont = arco_redondo(sc, 1.10, 59.95, 61.22, 12)
        nicho(m, F, cont, 2.4, "cantaria_lisa", "sombra", "terraco")
        aduelas_arco(m, F, linha_redonda(sc, 0.56, 61.22, 9), linha_redonda(sc, 0.95, 61.22, 9), ["cantaria_lisa"], 0.04)
        for sg in (-1, 1):
            for z0, z1 in ((59.97, 60.37), (60.39, 60.79), (60.81, 61.20)):
                a, b = sorted((sc + sg * 0.56, sc + sg * 0.93))
                caixa(m, [F.p(a, 0, -0.02)[:2], F.p(b, 0, -0.02)[:2], F.p(b, 0, 0.04)[:2], F.p(a, 0, 0.04)[:2]], z0, z1, "cantaria_lisa")
        MEDIDAS["porta_menagem"] = dict(centro=[round(v, 2) for v in F.p(sc, 0)[:2]], soleira=59.95, fecho=61.77, largura=1.10)
        return [cont]
    return f


def _face_de(q, a, b):
    """Índice da face de q (anti-horário) entre os cantos a e b (por qualquer ordem)."""
    q = ccw(q)
    alvo = (np.asarray(a, float) + np.asarray(b, float)) / 2
    return int(np.argmin([np.linalg.norm((q[i] + q[(i + 1) % 4]) / 2 - alvo) for i in range(4)]))


def torres():
    m = Malha(["cantaria_torre", "cunhal", "terraco", "muro", "muro_topo", "cantaria_lisa", "reboco", "sombra", "penumbra", "fundo_vao"])
    for nome, t in TORRES.items():
        q = [np.array(p) for p in t["cantos"]]
        if nome == "albarra_sueste":
            # o retângulo do LiDAR (14,1 × 7,2 m) é a torre (7,2 × 7,2, a sueste) mais o braço que a liga ao pano
            # sueste, atravessado por um arco alto (foto 020, tirada de nascente)
            q = ccw(q)
            L = [float(np.linalg.norm(q[(i + 1) % 4] - q[i])) for i in range(4)]
            i = int(np.argmax(L))
            a, b = q[i], q[(i + 1) % 4]
            c, d = q[(i + 2) % 4], q[(i + 3) % 4]
            lado = 7.18
            if np.linalg.norm(b) > np.linalg.norm(a):       # ponta de fora: a mais longe do centro da alcáçova
                tt = unit(b - a)
                torre_q = [b - tt * lado, b, c, c - tt * lado]
                eixo_A, eixo_B = (a + d) / 2, (b - tt * lado + c - tt * lado) / 2
            else:
                tt = unit(a - b)
                torre_q = [a, a - tt * lado, d - tt * lado, d]
                eixo_A, eixo_B = (b + c) / 2, (a - tt * lado + d - tt * lado) / 2
            # braço: 3,2 m de largura, adarve à cota do pano sueste, arco de 4 m de vão e c. 7 m de altura
            ad = 52.98
            ch = float(cota(*((eixo_A + eixo_B) / 2)))
            # embasamento ocre liso até c. metade da altura (fa151), à mesma cota nas quatro faces
            torre_ret(m, nome, torre_q, t["topo"], base=(Z_OCRE, "reboco"))
            Lb = float(np.linalg.norm(eixo_B - eixo_A))
            te = unit(eixo_B - eixo_A)
            braco_arco(m, eixo_A - te * 1.0, eixo_B + te * 0.2, 3.2, ch - 1.5, ad, 1.0 + Lb / 2, 4.0, ch, ch + 5.0, "muro",
                       merl=(2, 1.8), s_m=(1.6, 1.0 + Lb - 0.7))
            BRACOS["albarra_sueste"] = dict(eixo=[eixo_A.tolist(), eixo_B.tolist()], adarve=ad, chao=round(ch, 2),
                                            arco=[4.0, round(ch + 7.0, 2)], limite_ocre=Z_OCRE)
            continue
        vaos = None
        if nome == "centro":
            vaos = {_face_de(q, t["cantos"][3], t["cantos"][2]): _porta_centro(m),
                    _face_de(q, t["cantos"][0], t["cantos"][1]): _seteira_alta(m, nome, 6.75, 53.40, 55.20)}
        elif nome == "menagem":
            vaos = {_face_de(q, t["cantos"][3], t["cantos"][0]): _porta_menagem(m),
                    _face_de(q, t["cantos"][0], t["cantos"][1]): _seteira_alta(m, nome, 5.0, 60.15, 61.95)}
        torre_ret(m, nome, q, t["topo"], vaos=vaos, **({"mat": "muro", "canto": "muro"} if nome == "norte" else {}))      # a norte é alvenaria corrida, sem cunhais à vista (Street View, 2014)
    # braço da albarrã nordeste: do canto do pano nordeste/leste à face poente da torre, com arco por baixo (foto 020:
    # vão de c. 2,6 m, fecho c. 7 m acima do chão, merlões largos)
    t = TORRES["albarra_nordeste"]
    q = ccw([np.array(p) for p in t["cantos"]])
    face = min(range(4), key=lambda i: np.linalg.norm((q[i] + q[(i + 1) % 4]) / 2 - np.array([49.6, 28.2])))
    fm = (q[face] + q[(face + 1) % 4]) / 2
    A = np.array([47.3, 29.9])
    ad = 58.69
    ch = float(cota(*((A + fm) / 2)))
    Lb = float(np.linalg.norm(fm - A))
    braco_arco(m, A, fm + unit(fm - A) * 0.2, 3.0, ch - 1.5, ad, Lb / 2 + 0.35, 2.6, ch, ch + 5.6, "muro", merl=(2, 1.7),
               s_m=(0.3, Lb - 0.35))
    BRACOS["albarra_nordeste"] = dict(eixo=[A.tolist(), fm.tolist()], adarve=ad, chao=round(ch, 2), arco=[2.6, round(ch + 6.9, 2)])
    MEDIDAS["bracos_albarras"] = BRACOS
    _patamares_portas(m)
    _tufos_menagem()
    m.objeto("torres", "torres", GRUPOS["Torre"], uv=2.0, vcor=patine_torre, recalc=False)


def _tufos_menagem():
    """Vegetação a escorrer na face nascente da menagem (c072): duas colunas de tufos por baixo das ameias, feitas de folhas soltas que
    nascem na parede e pendem."""
    c = TORRES["menagem"]["cantos"]
    F = Face(c[0], c[1], np.array([0.96, -0.28]))
    sul = 0.0 if c[0][1] < c[1][1] else F.L
    sg = 1 if sul == 0.0 else -1
    sol = TORRES["menagem"]["topo"] - ALT_MERLAO
    r = np.random.default_rng(72)
    m = Malha(["hera"])
    # (abcissa do canto sul, topo abaixo da soleira, altura, meia largura): lidos na c072
    tufos = [(6.0, 0.75, 0.45, 0.20), (6.0, 1.55, 1.25, 0.42), (6.1, 3.75, 0.55, 0.28), (12.0, 0.55, 1.0, 0.42), (12.05, 1.35, 1.55, 0.40), (12.45, 2.6, 0.5, 0.25),
             (12.1, 4.0, 0.7, 0.26), (11.9, 4.9, 0.45, 0.24), (12.2, 5.5, 1.5, 0.40), (12.0, 8.9, 0.4, 0.16)]
    nf = 0
    for s0, dz, h, w in tufos:
        for _ in range(int(70 * h * w / 0.4) + 14):
            u = r.beta(1.6, 1.9)
            s = sul + sg * s0 + r.normal(0, 0.45) * w * (1.0 - 0.45 * u)
            z = sol - dz - h * u
            t = r.uniform(0.13, 0.24)                                    # comprimento da folha
            la = t * r.uniform(0.35, 0.55)
            d = r.uniform(0.10, 0.26) * (1.0 - 0.4 * u)
            v = r.uniform(-0.6, 0.6)
            q = [F.p(s, z + 0.02, -0.03), F.p(s + la * 0.6 + v * t * 0.3, z - t * 0.35, d * 0.65), F.p(s + v * t, z - t, d), F.p(s - la * 0.6 + v * t * 0.3, z - t * 0.35, d * 0.65)]
            tm = r.uniform(0.0, 1.0)
            m.face(q, "hera", [(tm, 0), (tm + 0.12, 0.06), (tm, 0.2), (tm - 0.12, 0.06)])
            nf += 1
    MATS["hera"].use_backface_culling = False
    m.objeto("torres_hera", "torres", GRUPOS["Torre"], uv=1.4, recalc=False)
    MEDIDAS["vegetacao_menagem"] = dict(tufos=len(tufos), folhas=nf, fonte="c072")


Z_OCRE = 47.7     # limite do embasamento ocre da albarrã sueste (fa151)


def _patamares_portas(m):
    """Acessos às duas portas (LiDAR): diante da face poente do Centro um patamar a 52,5 m com degraus até ao adarve leste
    (54,26 m); ao longo da face sul da menagem uma plataforma a 59,95 m que liga os adarves norte e nordeste, com a escada
    encostada que sobe do recinto."""
    c = TORRES["centro"]["cantos"]
    F = Face(c[3], c[2], np.array([-1.0, 0.35]))
    xy = lambda s, d: F.p(s, 0, d)[:2]  # noqa: E731
    pe = min(chao_castelo_xy(*xy(s, 2.6)) for s in (0.5, 4.0, 8.0, 10.5)) - 0.8
    caixa(m, [xy(-0.6, -0.1), xy(8.5, -0.1), xy(8.5, 1.85), xy(-0.6, 1.85)], pe, 52.50, "muro", "muro_topo")
    nd = 9
    for k in range(nd):
        s0, s1 = 8.5 + 2.2 * k / nd, 8.5 + 2.2 * (k + 1) / nd
        caixa(m, [xy(s0, -0.1), xy(s1, -0.1), xy(s1, 1.85), xy(s0, 1.85)], pe, 52.50 + (54.24 - 52.50) * (k + 1) / nd, "muro", "muro_topo")
    c = TORRES["menagem"]["cantos"]
    F = Face(c[3], c[0], np.array([-0.28, -0.96]))
    xy2 = lambda s, d: F.p(s, 0, d)[:2]  # noqa: E731
    pe = min(chao_castelo_xy(*xy2(s, 4.2)) for s in (0.5, 4.0, 8.0)) - 0.8
    caixa(m, [xy2(-0.3, -0.1), xy2(F.L + 0.6, -0.1), xy2(F.L + 0.6, 1.9), xy2(-0.3, 1.9)], pe, 59.95, "muro", "muro_topo")
    nd = 24
    for k in range(nd):
        s0, s1 = 0.5 + 5.8 * k / nd, 0.5 + 5.8 * (k + 1) / nd
        caixa(m, [xy2(s0, 1.88), xy2(s1, 1.88), xy2(s1, 3.4), xy2(s0, 3.4)], pe, 55.55 + (59.80 - 55.55) * (k + 1) / nd, "muro", "muro_topo")
    caixa(m, [xy2(6.3, 1.88), xy2(F.L + 0.6, 1.88), xy2(F.L + 0.6, 3.4), xy2(6.3, 3.4)], pe, 59.80, "muro", "muro_topo")


class Bloco:
    """Referencial (u, v) de um corpo retangular: u ao longo da face «poente» (v = 0), de sul para norte, v para
    dentro (nascente); a face «norte» é u = LU e a «nascente» v = LV."""

    def __init__(self, O, t, LU, LV):
        self.O, self.t = np.asarray(O, float), unit(t)
        self.e = np.array([self.t[1], -self.t[0]])
        self.LU, self.LV = LU, LV

    def xy(self, u, v):
        return self.O + self.t * u + self.e * v

    def face(self, a, b, n):
        """Face de (u, v) a até b com a normal para o lado n (em u, v)."""
        return Face(self.xy(*a), self.xy(*b), self.t * n[0] + self.e * n[1])

    def q(self):
        return ccw([self.xy(0, 0), self.xy(self.LU, 0), self.xy(self.LU, self.LV), self.xy(0, self.LV)])


# Casa da guarda e porta da alcáçova: corpo coberto (x −26,6..−11,4, y −71..−51,6) encostado à torre da porta. A porta é
# um arco de volta perfeita na face poente, logo a norte da torre da porta e recuado em relação a ela, com a estátua de
# D. Sancho I diante da torre (foto 023, tirada do largo a sudoeste); o arco é c. 1,4 vezes a altura da estátua (c. 3,4 m
# ao fecho). Por dentro, o corredor segue para nascente e vira a norte (foto 101, tirada dentro dele, x −20,5, y −62,3, a
# olhar para a porta: folhas de madeira abertas e chão de calçada) e sobe em rampa até à porta do recinto, na face norte.
# Cotas: largo 47,4 m, recinto 50,6 m (LiDAR). O traçado exato do corredor de saída é hipótese. Por cima (038 e LiDAR): o
# caminho de ronda a 56,15 m só a poente (até y −57,5) e a sul, e no resto um telhado de duas águas duplo, com cumes a
# y −56 (55,7 m) e y −63,5 (55,9 m).
CG = Bloco((-26.6, -71.0), (0.0, 1.0), 19.4, 15.2)


def casa_guarda():
    m = Malha(["muro", "muro_topo", "terraco", "cantaria_lisa", "sombra", "madeira", "telha", "calcada", "penumbra", "piso_sombra", "fundo_vao"])
    B = CG
    z_pe, z_in, z_out = 45.8, 47.4, 50.6
    ub0, vb0, vb1 = 4.6, 4.8, 7.8
    uc, larg, zi1 = 6.2, 2.4, z_in + 2.2
    vc, larg2, zi2 = (vb0 + vb1) / 2, vb1 - vb0, z_out + 2.4
    zp, zad = 54.75, 56.15                      # corpo até aos beirados; caminho de ronda
    # paredes do corpo, com os dois arcos
    W = B.face((0, 0), (B.LU, 0), (0, -1))
    ent = arco_redondo(uc, larg, z_in, zi1, 16)
    parede_furada(m, W, ret(0, W.L, z_pe, zp), [ent], "muro")
    NF = B.face((B.LU, 0), (B.LU, B.LV), (1, 0))
    sai = arco_redondo(vc, larg2, z_out, zi2, 14)
    parede_furada(m, NF, ret(0, NF.L, z_pe, zp), [sai], "muro")
    for F in (B.face((0, 0), (0, B.LV), (-1, 0)), B.face((0, B.LV), (B.LU, B.LV), (0, 1))):
        face_n(m, F.pts(ret(0, F.L, z_pe, zp)), F.n3, "muro")
    # corredor da entrada: arco da porta recuado 0,30 m (mais estreito) e abóbada até ao corredor de saída
    ent2 = arco_redondo(uc, larg - 0.5, z_in, zi1, 16)
    tunel(m, W.pts(ent), W.pts(ent, -0.32), "cantaria_lisa", "calcada")
    parede_furada(m, W, ent, [ent2], "cantaria_lisa", -0.32)
    tunel(m, W.pts(ent2, -0.32), W.pts(ent2, -0.75), "cantaria_lisa", "calcada")
    parede_furada(m, W, ent, [ent2], "penumbra", -0.75, -1)
    tunel(m, W.pts(ent, -0.75), W.pts(ent, -vb0), "penumbra", "piso_sombra")
    # corredor de saída, em rampa
    S = B.face((ub0, vb0), (ub0, vb1), (1, 0))
    cS = arco_redondo(larg2 / 2, larg2, z_in, zi2, 14)
    face_n(m, S.pts(cS), S.n3, "penumbra")
    cN = arco_redondo(vc, larg2, z_out, zi2, 14)
    # as duas ombreiras são as arestas 1 (nascente) e a última (poente): a poente tem o arco do corredor de entrada
    u_r = 8.2                                                  # plano até aqui, depois a rampa
    K = B.face((u_r, vb0), (u_r, vb1), (1, 0))
    tunel(m, S.pts(cS), K.pts(cS), "penumbra", "piso_sombra", sem=(len(cS) - 1,))
    tunel(m, K.pts(cS), NF.pts(cN), "penumbra", "piso_sombra", sem=(len(cS) - 1,))
    Wc = B.face((ub0, vb0), (B.LU, vb0), (0, 1))
    parede_furada(m, Wc, ret(0, Wc.L, z_in, zi2), [[(s - ub0, z) for s, z in ent]], "penumbra")
    # aduelas por fora (023) e as folhas de madeira abertas para dentro (101)
    aduelas_arco(m, W, linha_redonda(uc, larg / 2 + 0.01, zi1, 15), linha_redonda(uc, larg / 2 + 0.55, zi1, 15), ["cantaria_lisa"], 0.04)
    for sg in (-1, 1):
        u_ = uc + sg * (larg / 2 - 0.06)
        q_ = [B.xy(u_, 0.85), B.xy(u_ - sg * 0.08, 0.85), B.xy(u_ - sg * 0.08, 1.85), B.xy(u_, 1.85)]
        caixa(m, q_, z_in + 0.03, zi1 + 0.25, "madeira")
    aduelas_arco(m, NF, linha_redonda(vc, larg2 / 2 + 0.01, zi2, 13), linha_redonda(vc, larg2 / 2 + 0.4, zi2, 13), ["cantaria_lisa"], 0.03)
    # caminho de ronda em L (poente e sul), parapeito e merlões
    vr, ur = 3.1, 3.8                           # largura a poente e a sul
    uw, ue = 13.5, 8.0                          # até onde vão o parapeito poente e o nascente
    pl = shapely.Polygon([B.xy(0, 0), B.xy(uw, 0), B.xy(uw, vr), B.xy(ur, vr), B.xy(ur, B.LV), B.xy(0, B.LV)])
    laje(m, pl, zp, zad, "muro", "muro_topo")
    par = shapely.union_all([shapely.Polygon([B.xy(*p) for p in q_]) for q_ in (
        [(0, 0), (uw, 0), (uw, ESP_PAR), (0, ESP_PAR)], [(0, 0), (ESP_PAR, 0), (ESP_PAR, B.LV), (0, B.LV)],
        [(0, B.LV - ESP_PAR), (ue, B.LV - ESP_PAR), (ue, B.LV), (0, B.LV)])])
    laje(m, par.intersection(pl), zad - 0.02, 56.6, "muro", "muro_topo")
    laje(m, par.difference(pl.buffer(0.001)), zp - 0.02, 56.6, "muro", "muro_topo")
    nm0 = len(MERLOES)
    merloes_face(m, B.face((0, 0), (uw, 0), (0, -1)), 3.7, uw, 56.6, 57.6, "muro", 5, 1.35, janela=True)
    merloes_face(m, B.face((0, 0), (0, B.LV), (-1, 0)), 2.2, B.LV, 56.6, 57.6, "muro", 6, 1.5, janela=True)
    merloes_face(m, B.face((0, B.LV), (ue, B.LV), (0, 1)), 0.55, ue, 56.6, 57.6, "muro", 3, 1.5, janela=True)
    # telhado: perfil em y, extrudido de poente a nascente; empenas de alvenaria
    def telhado(perfil, v0, v1, beira):
        for (y0, z0), (y1, z1) in zip(perfil[:-1], perfil[1:]):
            a, b, c, d = B.xy(y0, v0 - beira[0]), B.xy(y1, v0 - beira[0]), B.xy(y1, v1 + beira[1]), B.xy(y0, v1 + beira[1])
            face_n(m, [(*a, z0), (*b, z1), (*c, z1), (*d, z0)], (0, 0, 1), "telha")
            face_n(m, [(*a, z0 - 0.12), (*b, z1 - 0.12), (*c, z1 - 0.12), (*d, z0 - 0.12)], (0, 0, -1), "terraco")
            for p, q_, sg in ((a, b, -1), (d, c, 1)):
                face_n(m, [(*p, z0 - 0.12), (*q_, z1 - 0.12), (*q_, z1), (*p, z0)], (*(B.e * sg), 0), "terraco")
        for v_, sg in ((v0, -1), (v1, 1)):
            base = [(*B.xy(perfil[0][0], v_), zp)] + [(*B.xy(y_, v_), z_ - 0.12) for y_, z_ in perfil] + [(*B.xy(perfil[-1][0], v_), zp)]
            face_n(m, base, (*(B.e * sg), 0), "muro")
        for (y_, z_), sg in ((perfil[0], -1), (perfil[-1], 1)):
            p, q_ = B.xy(y_, v0 - beira[0]), B.xy(y_, v1 + beira[1])
            face_n(m, [(*p, z_ - 0.12), (*q_, z_ - 0.12), (*q_, z_), (*p, z_)], (*(B.t * sg), 0), "terraco")
    telhado([(ur, 55.32), (7.5, 55.90), (11.0, 55.08)], vr, B.LV, (0.0, 0.25))
    telhado([(11.0, 55.08), (15.0, 55.72), (B.LU + 0.3, 54.90)], 0.0, B.LV, (0.25, 0.25))
    m.objeto("casa_guarda", "porta", GRUPOS["Muralhas"], uv=2.0, vcor=patine_muro, recalc=False)
    MEDIDAS["casa_guarda"] = dict(planta=[B.LV, B.LU], caminho_de_ronda=zad, merloes_pontas=57.6, merloes=len(MERLOES) - nm0,
                                  arco_entrada=[larg, round(zi1 + larg / 2, 2)], arco_saida=[larg2, round(zi2 + larg2 / 2, 2)],
                                  z_in=z_in, z_out=z_out, telhado=[55.08, 55.90])


# ---------------------------------------------------------------- interior da alcáçova

# Cisterna da Moura (Wikipédia: 20 × 16 × 7 m, quatro naves de abóbada de berço sobre doze colunas). No LiDAR e na
# ortofoto do LiDAR veem-se as quatro abóbadas rebocadas, rosadas, com os eixos a norte-noroeste, o extradorso a
# 52,4–53,6 m, abaixo do chão à volta (54–55 m), e um murete à volta.
CISTERNA = [(20.8, 20.0), (40.1, 17.5), (42.1, 32.65), (22.9, 35.2)]


def escada_adarve():
    """Escada de pedra encostada à face de dentro do pano norte-oeste, a subir para poente até ao adarve, com um
    patamar a meio (foto 004 do Commons, cujo GPS cai do outro lado do recinto; LiDAR: rampa de 53,4 a 57,8 m entre
    x −35,0 e −41,8, com patamar a 55,6 m entre x −37,7 e −38,5, faixa de 1,9 m junto ao muro)."""
    m = Malha(["muro", "muro_topo"])
    y_muro = 44.8 - ESP["norte_oeste"] / 2 + 0.05
    y_fora = y_muro - 1.95
    ch = 53.4
    lances = [(-35.0, -37.7, ch, 55.6), (-38.5, -41.8, 55.6, 57.85)]
    nd = 0
    for (xa, xb, za, zb) in lances:
        n = max(1, round((zb - za) / 0.2))
        dx = (xb - xa) / n
        for k in range(n):
            x0, x1 = xa + dx * k, xa + dx * (k + 1)
            z1 = za + (zb - za) * (k + 1) / n
            m.prisma(ccw([(x0, y_fora), (x1, y_fora), (x1, y_muro), (x0, y_muro)]), ch - 3.5, z1, 0, mat_topo="muro_topo")
            nd += 1
    # patamar
    m.prisma(ccw([(-37.7, y_fora), (-38.5, y_fora), (-38.5, y_muro), (-37.7, y_muro)]), ch - 3.5, 55.6, 0,
             mat_topo="muro_topo")
    m.objeto("escada_adarve", "muralha_alcacova", GRUPOS["Muralhas"], uv=2.0, vcor=patine_muro)
    MEDIDAS["escada_adarve"] = dict(degraus=nd, largura=round(y_muro - y_fora, 2), cotas=[ch, 55.6, 57.85])


def _poligonos(mask):
    """Polígonos (shapely, sem buracos) de uma máscara da grelha de 25 cm das escavações."""
    from rasterio import features
    from rasterio.transform import Affine
    tr = Affine(SP, 0, SX0 + ESC["j0"] * SP - SP / 2, 0, SP, SY0 + ESC["i0"] * SP - SP / 2)
    out = []
    for geo, _v in features.shapes(mask.astype(np.uint8), mask=mask, transform=tr):
        p = shapely.geometry.shape(geo).buffer(0).simplify(0.12)
        pend = [p]
        while pend:
            g = pend.pop()
            if g.is_empty:
                continue
            if g.geom_type == "MultiPolygon" or g.geom_type == "GeometryCollection":
                pend.extend([h for h in g.geoms if h.geom_type == "Polygon"])
                continue
            if g.area < 0.5:
                continue
            if len(g.interiors):
                cx = shapely.Polygon(g.interiors[0]).centroid.x
                b = g.bounds
                corte = shapely.LineString([(cx, b[1] - 1), (cx, b[3] + 1)])
                pend.extend(shapely.ops.split(g, corte).geoms)
                continue
            # muros direitos: um polígono que enche quase todo o retângulo mínimo passa a esse retângulo
            r = g.minimum_rotated_rectangle
            if r.area > 0 and g.area / r.area > 0.68:
                g = r
            else:
                g = g.simplify(0.2)
            if g.geom_type == "Polygon" and g.area >= 0.5:
                out.append(g)
    return out


JANELA_GEMINADA = {}


def escavacoes():
    """Muros das ruínas escavadas (volumes de taipa e grés do fundo à cota do LiDAR) e passadiços de madeira com
    guarda de ferro por cima das escavações (fotografias 060, 061 e 077)."""
    import shapely.ops  # noqa: F401
    m = Malha(["cerca", "muro_topo", "branco", "estuque_sombra", "cantaria_lisa", "cunhal"])
    rr_ = np.random.default_rng(61)
    sub, op = ESC["sub"], ESC["op"]
    pecas = []
    i0, j0 = ESC["i0"], ESC["j0"]
    nm = 0
    # faixas dos passadiços traçados (ver abaixo): o tabuado não é muro
    _faixas = shapely.unary_union([shapely.LineString([(14.6, -55.5), (13.6, -45.0), (12.2, -35.0), (11.5, -28.0)]).buffer(1.0),
                                   shapely.LineString([(15.6, -27.6), (21.6, -31.2)]).buffer(0.9),
                                   shapely.LineString([(22.4, -30.6), (26.3, -22.0)]).buffer(0.95),
                                   shapely.LineString([(28.2, -22.2), (28.8, -12.0)]).buffer(0.95),
                                   shapely.box(10.0, -28.2, 15.6, -22.0)])
    # cada reta é um muro de 0,6 m (fotos 060 e 061: muros de 0,5–0,8 m de grés e taipa), cortado em troços de c. 1 m
    # com o topo de cada troço medido na superfície (as ruínas não têm o topo direito)
    def _zsub(x, y):
        return float(sub[int(np.clip(round((y - SY0) / SP) - i0, 0, sub.shape[0] - 1)),
                         int(np.clip(round((x - SX0) / SP) - j0, 0, sub.shape[1] - 1))])

    def _zop(x, y):
        return float(op[int(np.clip(round((y - SY0) / SP) - i0, 0, op.shape[0] - 1)),
                        int(np.clip(round((x - SX0) / SP) - j0, 0, op.shape[1] - 1))])
    comp_m = 0.0
    _feitos = shapely.Polygon()
    for a_, b_ in ESC["segs"]:
        linha = shapely.LineString([a_, b_]).difference(_faixas)
        partes = [linha] if linha.geom_type == "LineString" else list(getattr(linha, "geoms", []))
        for ln in partes:
            if ln.is_empty or ln.length < 0.8:
                continue
            A_, B_ = np.array(ln.coords[0]), np.array(ln.coords[-1])
            t_ = unit(B_ - A_)
            n_ = np.array([-t_[1], t_[0]])
            L_ = float(np.linalg.norm(B_ - A_))
            k_ = max(1, int(round(L_ / 1.0)))
            for q in range(k_):
                p0, p1 = A_ + t_ * L_ * q / k_, A_ + t_ * L_ * (q + 1) / k_
                amost = [p0 + (p1 - p0) * f + n_ * o for f in (0.1, 0.5, 0.9) for o in (-0.3, -0.15, 0, 0.15, 0.3)]
                maxs = [max(_zsub(*(p0 + (p1 - p0) * f + n_ * o)) for o in (-0.3, -0.15, 0, 0.15, 0.3)) for f in (0.1, 0.5, 0.9)]
                topo = float(np.median(maxs))
                pe = min(_zop(*pt) for pt in amost) - 0.3
                if topo - pe < 0.45:
                    continue
                w_ = n_ * 0.3
                ret = shapely.Polygon([p0 - w_, p1 - w_, p1 + w_, p0 + w_])
                # sem sobreposições: onde dois muros se cruzam fica só o primeiro (faces coincidentes saíam pretas)
                resto = ret.difference(_feitos) if not _feitos.is_empty else ret
                for g_ in ([resto] if resto.geom_type == "Polygon" else list(getattr(resto, "geoms", []))):
                    if g_.geom_type != "Polygon" or g_.area < 0.05:
                        continue
                    g_ = g_.simplify(0.01)
                    m.prisma(ccw(np.array(g_.exterior.coords)[:-1]), pe, topo, 0, mat_topo="muro_topo")
                # topo gasto: lajes e pedras soltas de grés, de tamanhos e alturas desencontrados (fb131, 060)
                if resto.area > 0.45:
                    s_ = 0.0
                    LQ = float(np.linalg.norm(p1 - p0))
                    while s_ < LQ - 0.18:
                        c_ = min(rr_.uniform(0.24, 0.52), LQ - s_)
                        duas = rr_.random() < 0.45
                        for o0, o1 in (((-0.31, rr_.uniform(-0.08, 0.08)), (0.0, 0.31)) if duas else ((-0.32, 0.32),)):
                            if rr_.random() < 0.18:
                                continue
                            if duas and o0 == 0.0:
                                o0 = 0.09
                            f0, f1 = s_ + 0.012, s_ + c_ - 0.012
                            j_ = lambda: rr_.uniform(-0.03, 0.03)  # noqa: E731
                            q_ = [p0 + t_ * (f + j_() * 0.3) + n_ * (o + j_()) for f, o in ((f0, o0), (f1, o0), (f1, o1), (f0, o1))]
                            caixa(m, q_, topo - 0.04, topo + rr_.uniform(0.03, 0.14), "cerca" if rr_.random() < 0.6 else "cantaria_lisa",
                                  "muro_topo" if rr_.random() < 0.6 else "cantaria_lisa")
                        s_ += c_
                _feitos = _feitos.union(ret)
                pecas.append((p0, p1, n_, pe, topo))
                comp_m += L_ / k_
            nm += 1
    # janela geminada branca (foto 061: dois arcos de ferradura com colunelo e alfiz, em estuque branco) na face
    # nascente do muro mais alto das ruínas (LiDAR: c. 2,8 m acima do fundo, de (25,6; −32,0) a (27,2; −28,7))
    alvo_j = np.array([26.4, -30.4])
    cand = [pc for pc in pecas if pc[4] > 53.0 and np.linalg.norm((pc[0] + pc[1]) / 2 - alvo_j) < 1.6]
    JANELA_GEMINADA.clear()
    if cand:
        p0, p1, n_, pe, topo = min(cand, key=lambda pc: np.linalg.norm((pc[0] + pc[1]) / 2 - alvo_j))
        if n_ @ np.array([1.0, -0.45]) < 0:
            n_ = -n_
        t_ = np.array([n_[1], -n_[0]])
        c_ = (p0 + p1) / 2 + n_ * 0.3
        zt = topo - 0.25
        lw, alt = 1.25, 1.45
        z0 = zt - alt

        def P(s_, z_, d_=0.0):
            q = c_ + t_ * s_ + n_ * d_
            return (q[0], q[1], z_)
        # placa de estuque (alfiz) saliente 4 cm
        d1 = 0.04
        cant = [(-lw / 2, z0), (lw / 2, z0), (lw / 2, zt), (-lw / 2, zt)]
        m.face([P(s_, z_, d1) for s_, z_ in cant], "branco")
        for a, b in zip(cant, cant[1:] + cant[:1]):
            m.face([P(*a, 0.0), P(*b, 0.0), P(*b, d1), P(*a, d1)], "branco")
        # dois arcos de ferradura (vãos cegos): fundo sombreado à frente da placa
        rr, zs_ = 0.24, z0 + 0.95
        for sc in (-0.29, 0.29):
            ang = np.linspace(-0.35, math.pi + 0.35, 15)
            cont = [(sc + rr * math.cos(0.35), z0 + 0.12)] + [(sc + rr * math.cos(a), zs_ + rr * math.sin(a)) for a in ang] + \
                   [(sc - rr * math.cos(0.35), z0 + 0.12)]
            m.face([P(s_, z_, d1 + 0.018) for s_, z_ in cont], "estuque_sombra")
        # colunelo e capitel entre os arcos
        m.barra(P(0, z0 + 0.12, d1 + 0.05), P(0, zs_ - 0.08, d1 + 0.05), 0.045, "branco", k=8)
        m.face([P(-0.08, zs_ - 0.08, d1 + 0.11), P(0.08, zs_ - 0.08, d1 + 0.11), P(0.08, zs_ + 0.02, d1 + 0.11),
                P(-0.08, zs_ + 0.02, d1 + 0.11)], "branco")
        JANELA_GEMINADA.update(centro=[round(float(c_[0]), 2), round(float(c_[1]), 2)], topo=round(zt, 2),
                               largura=lw, altura=alt)
    m.objeto("escavacoes", "escavacoes", GRUPOS["Interior"], uv=2.0, vcor=patine_muro)
    # passadiços: traçados à mão no ortofotomapa (faixas cinzento-azuladas de tabuado gasto) e conferidos com as fotos
    # 060 e 061. A, o comprido, sai do pé do pano sul (c. 14,6; −55,5) para norte, rente ao chão do recinto do lado
    # poente e por cima das ruínas do lado nascente (LiDAR: 51,6 m no tabuado, 49,7–50,8 m no fundo); acaba num
    # patamar (x 10–15,5; y −22 a −28). B desce do patamar para sueste, C sobe para nordeste e D segue para norte.
    # Tábuas transversais de 0,13 m, longarinas, prumos até ao fundo e guarda de corrimão e três cabos dos dois lados
    # (foto 060). A cota é a da superfície LiDAR ao longo do eixo, filtrada.
    PATAMAR = [(10.0, -28.2), (15.6, -28.2), (15.6, -22.0), (10.0, -22.0)]
    p = Malha(["madeira_gasta", "aco", "madeira"])

    def z_sup(x, y):
        return float(SUP[int(round((y - SY0) / SP)), int(round((x - SX0) / SP))])

    def fundo_em(x, y, r=1.2):
        return min(float(op[int(np.clip(round((yy - SY0) / SP) - i0, 0, op.shape[0] - 1)),
                            int(np.clip(round((xx - SX0) / SP) - j0, 0, op.shape[1] - 1))])
                   for xx in (x - r, x, x + r) for yy in (y - r, y, y + r))

    info_p = {}
    for nome_p, d_ in PASSADICOS.items():
        ss, P_, zs = perfil_passadico(d_["eixo"], d_.get("cotas"))
        L = float(ss[-1])
        w = d_["larg"] / 2
        for k in range(len(ss) - 1):
            q0, q1 = P_[k], P_[k + 1]
            t_ = unit(q1 - q0)
            n_ = np.array([-t_[1], t_[0]])
            qa, qb = q0 + t_ * 0.005, q0 + t_ * 0.125
            p.prisma(ccw([qa - n_ * w, qa + n_ * w, qb + n_ * w, qb - n_ * w]), zs[k] - 0.04, zs[k], 0)
        # longarinas e prumos de 1,5 em 1,5 m até ao fundo
        for lado in (-1, 1):
            for k in range(0, len(ss) - 1, 1):
                q0, q1 = P_[k], P_[k + 1]
                n_ = np.array([-(q1 - q0)[1], (q1 - q0)[0]]) / max(np.linalg.norm(q1 - q0), 1e-9)
                a_, b_ = q0 + n_ * lado * (w - 0.12), q1 + n_ * lado * (w - 0.12)
                m2 = n_ * 0.05
                p.prisma(ccw([a_ - m2, a_ + m2, b_ + m2, b_ - m2]), zs[k] - 0.2, zs[k] - 0.04, 2)
            for k in range(0, len(ss), 12):
                q = P_[k] + (np.array([-(P_[min(k + 1, len(ss) - 1)] - P_[max(k - 1, 0)])[1],
                                       (P_[min(k + 1, len(ss) - 1)] - P_[max(k - 1, 0)])[0]]) /
                             max(np.linalg.norm(P_[min(k + 1, len(ss) - 1)] - P_[max(k - 1, 0)]), 1e-9)) * lado * (w - 0.12)
                f_ = fundo_em(*q, r=0.4)
                if zs[k] - f_ > 0.3:
                    p.prisma(ccw([q + (-0.05, -0.05), q + (0.05, -0.05), q + (0.05, 0.05), q + (-0.05, 0.05)]),
                             f_ - 0.2, zs[k] - 0.2, 2)
            # guarda: corrimão e três cabos, aberta nas pontas que ligam a outro passadiço
            i0g = int(round(1.2 / 0.13)) if d_["abre"][0] else 0
            i1g = len(ss) - 1 - (int(round(1.2 / 0.13)) if d_["abre"][1] else 0)
            # guarda só onde o lado cai mais de 0,5 m (do lado poente de A o tabuado está à cota do chão, foto 060)
            corridas, cur = [], []
            for k in list(range(i0g, i1g + 1, 12)) + ([i1g] if (i1g - i0g) % 12 else []):
                kk0, kk1 = max(k - 1, 0), min(k + 1, len(ss) - 1)
                tt = unit(P_[kk1] - P_[kk0])
                nn_ = np.array([-tt[1], tt[0]]) * lado
                q = P_[k] + nn_ * (w - 0.04)
                queda = zs[k] - min(z_sup(*(P_[k] + nn_ * (w + 0.6))), fundo_em(*(P_[k] + nn_ * (w + 0.8)), r=0.3))
                if queda > 0.5 or d_.get("guarda"):
                    cur.append((float(q[0]), float(q[1]), float(zs[k])))
                else:
                    if len(cur) > 1:
                        corridas.append(cur)
                    cur = []
            if len(cur) > 1:
                corridas.append(cur)
            for pts_g in corridas:
                guarda(p, pts_g, 1, alt=1.0, passo=1.7, r=0.022, travessas=(), cabos=3)
        info_p[nome_p] = dict(comprimento_m=round(L, 1), largura_m=d_["larg"], cota=[round(float(zs.min()), 2),
                                                                                  round(float(zs.max()), 2)])
    # patamar: tabuado na direção norte-sul, à cota do fim de A
    zp = float(np.median([z_sup(x_, y_) for x_ in np.arange(10.5, 15.2, 0.5) for y_ in np.arange(-27.8, -22.3, 0.5)]))
    for y_ in np.arange(-28.2, -22.0 - 1e-6, 0.13):
        p.prisma(ccw([(10.0, y_ + 0.005), (15.6, y_ + 0.005), (15.6, y_ + 0.125), (10.0, y_ + 0.125)]), zp - 0.04, zp, 0)
    guarda(p, [(10.04, -26.6, zp), (10.04, -22.04, zp), (15.56, -22.04, zp)], 1, alt=1.0, passo=1.5, r=0.022,
           travessas=(), cabos=3)
    info_p["patamar"] = dict(cota=round(zp, 2), planta_m=[5.6, 6.2])
    p.objeto("passadicos", "escavacoes", GRUPOS["Interior"], uv=1.0)
    npas = len(PASSADICOS)
    MEDIDAS["escavacoes"] = dict(muros=nm, passadicos=npas, passadicos_info=info_p,
                                 comprimento_muros_m=round(comp_m, 1), janela_geminada=dict(JANELA_GEMINADA),
                                 comprimento_passadicos_m=round(sum(v.get("comprimento_m", 0) for v in info_p.values()), 1))


def cisterna():
    """Cisterna da Moura: quatro abóbadas de berço paralelas (norte–noroeste), extradorso rebocado, dentro de um murete
    contínuo cujo topo acompanha a encosta (LiDAR nos cantos: 53,5 SO, 53,0 SE, 53,5 NE, 54,9 NO)."""
    m = Malha(["abobada", "muro", "muro_topo"])
    f = [np.array(p) for p in CISTERNA]
    zc = [53.5, 53.0, 53.5, 54.9]
    esp = 0.45
    q = _inset(f, esp)
    cen = np.mean(f, 0)
    for i in range(4):
        j = (i + 1) % 4
        n = np.append(unit((f[i] + f[j]) / 2 - cen), 0)
        pe = [min(chao_castelo_xy(*(p + unit(p - cen) * 1.0)), 52.0) - 1.0 for p in (f[i], f[j])]
        face_n(m, [(*f[i], pe[0]), (*f[j], pe[1]), (*f[j], zc[j]), (*f[i], zc[i])], n, "abobada")
        face_n(m, [(*q[i], 51.2), (*q[j], 51.2), (*q[j], zc[j]), (*q[i], zc[i])], -n, "abobada")
        face_n(m, [(*f[i], zc[i]), (*f[j], zc[j]), (*q[j], zc[j]), (*q[i], zc[i])], (0, 0, 1), "abobada")
    nb, k, z_v, z_c = 4, 14, 51.95, 52.90
    u0, u1 = q[1] - q[0], q[2] - q[3]
    # arco de círculo entre o vale e a crista
    c_ = float(np.linalg.norm(u0)) / nb / 2
    h = z_c - z_v
    R = (c_ * c_ + h * h) / (2 * h)
    perfil = []
    for i in range(nb):
        for j in range(k + (i == nb - 1)):
            x = -1 + 2 * j / k
            perfil.append(((i + (x + 1) / 2) / nb, z_v + math.sqrt(R * R - (x * c_) ** 2) - (R - h)))
    for (t0, h0), (t1, h1) in zip(perfil[:-1], perfil[1:]):
        face_n(m, [(*(q[0] + u0 * t0), h0), (*(q[0] + u0 * t1), h1), (*(q[3] + u1 * t1), h1), (*(q[3] + u1 * t0), h0)], (0, 0, 1), "abobada")
    m.objeto("cisterna", "cisterna", GRUPOS["Interior"], uv=2.0, vcor=patine_muro, recalc=False)
    MEDIDAS["cisterna"] = {"naves": nb, "extradorso": [z_v, z_c], "murete": zc,
                           "planta": [round(float(np.linalg.norm(f[1] - f[0])), 1), round(float(np.linalg.norm(f[3] - f[0])), 1)]}


ESTATUA = np.array([-32.6, -71.4])   # diante da face poente da torre da porta (foto 023)


def estatua_mastro():
    """Estátua de D. Sancho I (Leopoldo de Almeida, 1965; fotos 023, c104 e c105): figura de pé, de c. 3 m, sobre um pedestal baixo, virada ao
    largo (poente): pernas afastadas, túnica até meio da canela com cinto, capeirão redondo, manto curto pelas costas, mão direita no punho
    da espada inclinada até ao chão, pergaminho e marco do lado esquerdo. Mastro da bandeira no terraço da torre da porta (o LiDAR tem o topo a
    68,5 m; posição conferida na 023)."""
    m = Malha(["pedestal", "bronze", "ferro", "aco", "bandeira", "bandeira_vermelha"])
    fig = Malha(["bronze"])                                   # as formas redondas, com sombreado liso
    c = ESTATUA
    z0 = float(chao_final(*c))
    PEDEST = 0.15
    caixa(m, [c + (-0.62, -0.62), c + (0.55, -0.62), c + (0.55, 0.60), c + (-0.62, 0.60)], z0 - 0.4, z0 + PEDEST, "pedestal")
    z = z0 + PEDEST
    f, r = np.array([-1.0, 0.0]), np.array([0.0, 1.0])       # frente (poente) e a direita da figura (norte)
    E_ = 0.93                                                # escala: 3,05 m dos pés ao cabelo (023)

    def P(a, b, h):                                          # a para a direita, b para a frente
        q = c + r * a * E_ + f * b * E_
        return (float(q[0]), float(q[1]), z + h * E_)

    def corpo_(sec, k=18):
        solto(fig, [(*P(a, b, 0)[:2], z + h * E_, ry * E_, rx * E_, 0.0) for (a, b, h, rx, ry) in sec], "bronze", k)
    # pernas afastadas e sapatos: o direito avançado e virado para fora (c104, c105)
    corpo_([(0.24, 0.34, 0.0, 0.10, 0.20), (0.24, 0.32, 0.07, 0.09, 0.18), (0.23, 0.22, 0.15, 0.075, 0.09), (0.22, 0.14, 0.24, 0.085, 0.095), (0.20, 0.10, 0.50, 0.11, 0.12)], 12)
    corpo_([(-0.20, 0.10, 0.0, 0.09, 0.19), (-0.20, 0.08, 0.07, 0.08, 0.17), (-0.19, 0.0, 0.15, 0.075, 0.09), (-0.18, -0.04, 0.24, 0.085, 0.095), (-0.16, -0.03, 0.50, 0.11, 0.12)], 12)
    # túnica até meio da canela, estreita na cinta e pouco mais larga na bainha
    corpo_([(0.02, 0.04, 0.33, 0.37, 0.25), (0.02, 0.04, 0.36, 0.385, 0.26), (0.02, 0.03, 0.80, 0.37, 0.25), (0.01, 0.02, 1.30, 0.345, 0.235), (0, 0, 1.70, 0.315, 0.22),
            (0, 0, 1.90, 0.29, 0.205)], 22)
    corpo_([(0, 0, 1.87, 0.31, 0.225), (0, 0, 1.95, 0.31, 0.225)], 22)                                          # cinto
    corpo_([(0, 0, 1.92, 0.29, 0.205), (0, 0.01, 2.15, 0.335, 0.235), (0, 0.02, 2.42, 0.37, 0.25), (0, 0, 2.62, 0.35, 0.22), (0, 0, 2.74, 0.20, 0.17)], 22)
    # pano da frente da túnica, em dois panos direitos que abrem a silhueta (023)
    for a0, a1, b_ in ((-0.27, -0.05, 0.275), (0.06, 0.13, 0.30)):
        q = [P(a0 * 1.05, b_ + 0.02, 0.36), P(a1 * 1.05, b_ + 0.02, 0.36), P(a1 * 0.8, b_ - 0.045, 1.72), P(a0 * 0.8, b_ - 0.045, 1.72)]
        face_n(m, q, (*f, 0), "bronze")
        t_ = [tuple(np.array(p) - np.array([*(f * 0.07), 0])) for p in q]
        for i in (1, 3):
            k_ = (i + 1) % 4
            face_n(m, [q[i], q[k_], t_[k_], t_[i]], np.array([*(r * (1 if i == 1 else -1) * (1 if a1 > a0 else -1)), 0]), "bronze")
        face_n(m, [q[0], q[1], t_[1], t_[0]], (0, 0, -1), "bronze")
    # capeirão redondo sobre os ombros e manto curto pelas costas, dentro da largura do corpo
    corpo_([(0, 0.0, 2.47, 0.47, 0.28), (0, 0.0, 2.50, 0.48, 0.285), (0, 0.0, 2.60, 0.40, 0.25), (0, 0.0, 2.68, 0.26, 0.20), (0, 0.0, 2.72, 0.155, 0.15), (0, 0.01, 2.80, 0.145, 0.14)], 24)
    corpo_([(0, -0.16, 0.42, 0.33, 0.13), (0, -0.14, 1.2, 0.31, 0.12), (0, -0.12, 1.9, 0.27, 0.12), (0, -0.09, 2.45, 0.34, 0.16), (0, -0.05, 2.58, 0.26, 0.14)])
    # cabeça: pescoço, rosto com nariz e sobrancelhas, cabelo comprido aos lados e barba curta
    corpo_([(0, 0.02, 2.70, 0.10, 0.10), (0, 0.03, 2.84, 0.10, 0.11), (0, 0.05, 2.88, 0.115, 0.135), (0, 0.05, 2.98, 0.135, 0.155), (0, 0.05, 3.08, 0.14, 0.155),
            (0, 0.04, 3.16, 0.135, 0.15), (0, 0.02, 3.24, 0.10, 0.12), (0, 0.01, 3.27, 0.04, 0.05)], 18)
    corpo_([(0, -0.09, 2.76, 0.15, 0.08), (0, -0.07, 2.84, 0.185, 0.11), (0, -0.05, 2.98, 0.185, 0.14), (0, -0.04, 3.12, 0.18, 0.155), (0, -0.02, 3.21, 0.155, 0.16),
            (0, 0.0, 3.275, 0.11, 0.13), (0, 0.0, 3.30, 0.04, 0.05)], 18)
    corpo_([(0, 0.12, 2.76, 0.035, 0.03), (0, 0.14, 2.81, 0.075, 0.06), (0, 0.14, 2.90, 0.10, 0.075), (0, 0.13, 2.955, 0.085, 0.07), (0, 0.12, 2.975, 0.04, 0.04)], 14)
    b_ = [P(-0.022, 0.19, 2.985), P(0.022, 0.19, 2.985), P(0.010, 0.195, 3.08), P(-0.010, 0.195, 3.08)]
    pt = P(0.0, 0.245, 2.995)
    for k_ in range(4):
        q = [b_[k_], b_[(k_ + 1) % 4], pt]
        face_n(m, q, np.mean(q, 0) - np.array(P(0, 0.10, 3.02)), "bronze")
    for sg in (-1, 1):
        fig.barra(P(0.02 * sg, 0.198, 3.095), P(0.10 * sg, 0.155, 3.085), 0.017, "bronze", k=6)
    # braço direito caído, com a mão no punho da espada
    fig.barra(P(0.44, 0.0, 2.52), P(0.57, 0.04, 2.02), 0.100, "bronze", k=10)
    fig.barra(P(0.57, 0.03, 2.06), P(0.54, 0.22, 1.60), 0.080, "bronze", k=10)
    corpo_([(0.53, 0.24, 1.42, 0.05, 0.06), (0.53, 0.24, 1.50, 0.075, 0.08), (0.54, 0.22, 1.62, 0.07, 0.075), (0.54, 0.22, 1.66, 0.04, 0.04)], 10)
    # espada inclinada, do punho à direita até ao chão diante do pedestal, à esquerda
    A_, B_ = np.array(P(0.52, 0.28, 1.50)), np.array(P(-0.44, 0.72, -0.10))
    e_ = unit(B_ - A_)
    lat = unit(np.cross(e_, [-1.0, 0.0, 0.0]))
    fr_ = unit(np.cross(lat, e_))
    ln = float(np.linalg.norm(B_ - A_))
    q = [A_ + e_ * 0.10 + lat * 0.045, A_ + e_ * 0.10 - lat * 0.045, B_ - e_ * 0.10 - lat * 0.028, B_, B_ - e_ * 0.10 + lat * 0.028]
    for sg in (1, -1):
        face_n(m, [tuple(p + fr_ * 0.015 * sg) for p in q], fr_ * sg, "bronze")
    for i in range(5):
        k_ = (i + 1) % 5
        face_n(m, [tuple(q[i] + fr_ * 0.015), tuple(q[k_] + fr_ * 0.015), tuple(q[k_] - fr_ * 0.015), tuple(q[i] - fr_ * 0.015)], (q[i] + q[k_]) / 2 - np.mean(q, 0), "bronze")
    # guarda em argola aberta
    g_ = A_ + e_ * 0.10
    ar = [g_ + (lat * math.cos(t) - e_ * math.sin(t)) * 0.125 for t in np.linspace(-0.5, math.pi + 0.5, 11)]
    for a_, b_ in zip(ar[:-1], ar[1:]):
        m.barra(a_, b_, 0.026, "bronze", k=6)
    # braço esquerdo caído, com o pergaminho, e o marco atrás da perna
    fig.barra(P(-0.44, 0.0, 2.52), P(-0.55, 0.0, 2.02), 0.100, "bronze", k=10)
    fig.barra(P(-0.55, 0.0, 2.06), P(-0.53, 0.10, 1.62), 0.080, "bronze", k=10)
    corpo_([(-0.53, 0.12, 1.42, 0.05, 0.06), (-0.53, 0.12, 1.50, 0.07, 0.08), (-0.53, 0.11, 1.64, 0.06, 0.07), (-0.53, 0.11, 1.68, 0.03, 0.03)], 10)
    pg = [(-0.40, 1.44), (-0.66, 1.50), (-0.63, 1.10), (-0.60, 0.80), (-0.42, 0.86), (-0.39, 1.15)]
    fr, tr = [P(a, 0.10, h) for a, h in pg], [P(a, 0.05, h) for a, h in pg]
    face_n(m, fr, (*f, 0), "bronze")
    face_n(m, tr, (*(-f), 0), "bronze")
    ce = np.mean(fr, 0)
    for i in range(len(pg)):
        k_ = (i + 1) % len(pg)
        face_n(m, [fr[i], fr[k_], tr[k_], tr[i]], (np.array(fr[i]) + fr[k_]) / 2 - ce, "bronze")
    caixa(m, [P(a, b, 0)[:2] for a, b in ((-0.34, -0.12), (-0.64, -0.12), (-0.64, -0.44), (-0.34, -0.44))], z - 0.02, z + 0.78, "bronze")
    fig.objeto("estatua_figura", "estatua", GRUPOS["Interior"], uv=None, recalc=False, liso=True)
    MEDIDAS["estatua"] = dict(altura=round(3.30 * E_, 2), pedestal=PEDEST, chao=round(z0, 2))
    # mastro
    p = np.array([-29.9, -73.3])
    t = TORRES["porta"]["topo"]
    m.barra((p[0], p[1], t - 2.0), (p[0], p[1], 68.5), 0.06, "ferro", k=8)
    # a bandeira a ondular, em gomos, com as duas faces
    cx = np.linspace(0, 3.0, 11)
    on = 0.16 * np.sin(cx * 2.3) * np.minimum(cx, 1.0)
    dv, nv = unit((0.45, -0.89)), unit((0.89, 0.45))         # vento de noroeste, como na 023
    for i in range(10):
        A, B_ = (tuple(p + dv * (0.08 + cx[j]) + nv * on[j]) for j in (i, i + 1))
        pts, uv = [(*A, 66.55), (*B_, 66.55), (*B_, 68.45), (*A, 68.45)], [(cx[i] / 3, 0), (cx[i + 1] / 3, 0), (cx[i + 1] / 3, 1), (cx[i] / 3, 1)]
        m.face(pts, "bandeira", uv)
        m.face(pts[::-1], "bandeira", uv[::-1])
    # mastro da esplanada com a bandeira vermelha (c092, 038)
    p = np.array([4.6, -40.6])
    z = float(chao_final(*p))
    m.barra((*p, z - 0.3), (*p, z + 9.0), 0.055, "aco", k=8)
    laje(m, shapely.Point(*p).buffer(0.35, 3), z - 0.3, z + 0.18, "pedestal")
    for i in range(10):
        A, B_ = (tuple(p + dv * (0.07 + cx[j] * 0.8) + nv * on[j]) for j in (i, i + 1))
        pts = [(*A, z + 7.4), (*B_, z + 7.25), (*B_, z + 8.75), (*A, z + 8.9)]
        m.face(pts, "bandeira_vermelha")
        m.face(pts[::-1], "bandeira_vermelha")
    m.objeto("estatua_mastro", "estatua", GRUPOS["Interior"], uv=1.0, recalc=False)


Z_CHA = 53.45      # cota do pavimento à volta da casa de chá (LiDAR 53,4)


def casa_cha():
    """Casa de chá do recinto (LiDAR e ortofoto): pavilhão quadrado de 14,4 m rodado 45°, cobertura plana a 57,85 m com
    platibanda de madeira de 1,4 m, vidraças escuras recuadas 1,3 m, espelho de água à volta com bordo de pedra, pontão a
    noroeste e, a nascente, o toldo da esplanada sobre prumos."""
    m = Malha(["cha_cobertura", "cha_madeira", "vidro", "aco", "pedestal", "toldo", "madeira"])
    q = np.array(REC.CHA.exterior.coords)[:-1]
    cen = np.array(REC.CHA_C)
    esc = lambda k: [cen + (p - cen) * k for p in q]  # noqa: E731
    zt, zf = 57.85, 56.45
    qd = esc(1 - 0.16 / 7.2)
    laje(m, shapely.Polygon(q).difference(shapely.Polygon(qd)), zf, zt, "cha_madeira")
    laje(m, shapely.Polygon(qd), zf + 0.02, zt - 0.14, "cha_madeira", "cha_cobertura")
    face_n(m, [(*p, zf + 0.02) for p in esc(1.0 - 0.02)], (0, 0, -1), "cha_madeira")
    v = ccw(esc(1 - 1.3 / 7.2))
    for i in range(4):
        F = Face(v[i], v[(i + 1) % 4], (v[i] + v[(i + 1) % 4]) / 2 - cen)
        face_n(m, F.pts(ret(0, F.L, Z_CHA + 0.1, zf + 0.03)), F.n3, "vidro")
        for s in np.linspace(0, F.L, 9):
            a, b = max(s - 0.05, 0), min(s + 0.05, F.L)
            caixa(m, [F.p(a, 0, -0.03)[:2], F.p(b, 0, -0.03)[:2], F.p(b, 0, 0.05)[:2], F.p(a, 0, 0.05)[:2]], Z_CHA + 0.1, zf + 0.03, "cha_madeira")
    laje(m, shapely.Polygon(esc(1.02)), Z_CHA - 0.9, Z_CHA + 0.12, "pedestal")
    for p in esc(1 - 0.5 / 7.2):
        caixa(m, [p + (-0.1, -0.1), p + (0.1, -0.1), p + (0.1, 0.1), p + (-0.1, 0.1)], Z_CHA + 0.1, zf + 0.03, "aco")
    # bordo do espelho de água e pontão
    agua = REC.ESPELHO.difference(REC.CHA_TERRACO)
    laje(m, agua.buffer(0.30, join_style="mitre").difference(agua).difference(REC.CHA_TERRACO.buffer(-0.35)).difference(REC.CHA.buffer(0.2)),
         Z_CHA - 0.9, Z_CHA + 0.10, "pedestal")
    laje(m, REC.faixa([(-41.9, 25.2), (-38.0, 21.6)], 1.7), Z_CHA - 0.5, Z_CHA + 0.16, "cha_madeira")
    # toldo
    x0, y0, x1, y1 = REC.TOLDO.bounds
    caixa(m, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], 55.86, 55.94, "toldo", fundo=True)
    for x in (x0 + 0.1, (x0 + x1) / 2, x1 - 0.1):
        for y in (y0 + 0.1, y1 - 0.1):
            caixa(m, [(x - 0.05, y - 0.05), (x + 0.05, y - 0.05), (x + 0.05, y + 0.05), (x - 0.05, y + 0.05)],
                  float(chao_final(x, y)) - 0.3, 55.87, "aco")
    m.objeto("casa_cha", "interior", GRUPOS["Interior"], uv=2.0, recalc=False)
    MEDIDAS["casa_cha"] = dict(lado=round(float(np.linalg.norm(q[1] - q[0])), 2), topo=zt, platibanda=round(zt - zf, 2),
                               cantos=np.round(q, 2).tolist())


def jardins():
    """Sebes e peças do jardim sudoeste (jardim.py) e centro da roda do jardim exterior."""
    m = Malha(["sebe", "pedestal", "agua_fonte", "tijolo_obra", "muro", "muro_topo", "sombra", "aco", "cha_madeira", "toldo", "seixo"])
    MEDIDAS["jardim"] = JAR.pecas(m, lambda x, y: float(chao_final(x, y)))
    feito = shapely.Polygon()
    for eixo, w, h in REC.SEBES:
        pl = REC.faixa(eixo, w).difference(feito)
        feito = feito.union(pl.buffer(0.02))
        for g in shapely.get_parts(pl):
            if g.geom_type != "Polygon" or g.area < 0.3:
                continue
            c = np.array(g.exterior.coords)
            zs = [float(chao_final(*p)) for p in c]
            laje(m, g, min(zs) - 0.25, float(np.median(zs)) + h, "sebe")
    m.objeto("jardim_recinto", "interior", GRUPOS["Interior"], uv=2.0, recalc=False)
    # centro da roda exterior: disco claro com murete baixo
    m = Malha(["pedestal", "claro"])
    c = shapely.Point(*REC.RODA_C)
    z = float(np.median([chao_final(REC.RODA_C[0] + 3.2 * math.cos(a), REC.RODA_C[1] + 3.2 * math.sin(a)) for a in np.linspace(0, 6.28, 16)]))
    laje(m, c.buffer(3.0, 16), z - 0.4, z + 0.14, "claro")
    m.objeto("jardim_circular", "envolvente", GRUPOS["Envolvente"], uv=2.0, recalc=False)


# ---------------------------------------------------------------- cerca da vila

def corpo(m, q, z_top, mat, folga_pe=1.5, z_pe=None):
    """Paredes de um corpo de planta q, do pé (1,5 m abaixo do chão) a z_top."""
    q = ccw(q)
    pe = [z_pe if z_pe is not None else min(cota(*(p + unit(p - np.mean(q, 0)) * 0.8)), cota(*p)) - folga_pe for p in q]
    for i in range(len(q)):
        j = (i + 1) % len(q)
        m.face([(*q[i], pe[i]), (*q[j], pe[j]), (*q[j], z_top), (*q[i], z_top)], mat)
    return pe


ESP_CERCA = 2.8    # Wikipédia: muros de taipa de 2,8 m forrados de grés


def cerca():
    m = Malha(["cerca", "muro_topo", "calcada", "reboco_branco"])
    info = {}
    for nome, v in MUR["cerca"].items():
        if nome != "cerca_porta":       # os outros troços estão no cerca.py
            continue
        e = v["estacoes"]
        c = np.array([x["c"] for x in e])
        n = np.array([x["n"] for x in e])
        tp = np.array([x["topo"] for x in e])
        cf = np.array([x["chao_fora"] for x in e])
        cd = np.array([x["chao_dentro"] for x in e])
        # topo: mediana em 7 m e patamares; nunca menos de 1,5 m acima do chão de dentro (o muro existe em toda a
        # extensão que o OSM regista; onde as casas o escondem, o LiDAR dá-lhe a altura dos telhados encostados)
        tp = _patamares(ndi.median_filter(tp, 7, mode="nearest"), tol=0.8, minimo=4)
        tp = np.maximum(tp, np.maximum(cd, cf) + 1.5)
        if nome == "cerca_porta":
            # junto à Porta da Cidade a cerca desaparece dentro do torreão, do terraço e da escada; a poente da escada o topo
            # do muro é o pavimento da rua da vila (087), e a nascente fica à altura do parapeito do terraço
            for i_, p_ in enumerate(c):
                v_ = float(np.dot(p_ - TORREAO.O, TORREAO.e))
                if v_ < 3.0:
                    tp[i_] = 20.72
                elif v_ > 11.0:
                    tp[i_] = 27.3
        esp = ESP_CERCA if nome != "cerca_porta" else 2.4
        fora_l = c + n * esp / 2
        dent_l = c - n * esp / 2
        pe_f, pe_d = pe_muro(fora_l + n * 0.4), pe_muro(dent_l - n * 0.4)
        torre = np.array([any(shapely.Polygon(t["poligono"]).buffer(0.3).contains(shapely.Point(*p))
                              for t in MUR["cerca_torres"].values()) or
                          TOR_PL.buffer(0.05).contains(shapely.Point(*p)) for p in c])
        for i in range(len(c) - 1):
            if torre[i] and torre[i + 1]:
                continue
            a, b = i, i + 1
            m.face([(*fora_l[a], pe_f[a]), (*fora_l[b], pe_f[b]), (*fora_l[b], tp[b]), (*fora_l[a], tp[a])], "cerca")
            m.face([(*dent_l[b], pe_d[b]), (*dent_l[a], pe_d[a]), (*dent_l[a], tp[a]), (*dent_l[b], tp[b])],
                   "reboco_branco" if nome == "cerca_porta" and tp[a] < 21 and tp[b] < 21 else "cerca")    # rebocado do lado da vila (087)
            m.face([(*dent_l[a], tp[a]), (*fora_l[a], tp[a]), (*fora_l[b], tp[b]), (*dent_l[b], tp[b])],
                   "calcada" if nome == "cerca_porta" and tp[a] < 21 and tp[b] < 21 else "muro_topo")
        for i in (0, len(c) - 1):
            m.face([(*fora_l[i], pe_f[i]), (*dent_l[i], pe_d[i]), (*dent_l[i], tp[i]), (*fora_l[i], tp[i])], "cerca")
        # topos onde o muro salta de patamar
        for i in range(len(c) - 1):
            if abs(tp[i + 1] - tp[i]) > 0.3 and not (torre[i] or torre[i + 1]):
                k_ = i if tp[i] > tp[i + 1] else i + 1
                m.face([(*fora_l[k_], min(tp[i], tp[i + 1])), (*dent_l[k_], min(tp[i], tp[i + 1])),
                        (*dent_l[k_], tp[k_]), (*fora_l[k_], tp[k_])], "cerca")
        info[nome] = {"comprimento_m": round(float(np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1))), 1),
                      "topo_mediana": round(float(np.median(tp)), 2),
                      "altura_fora_mediana": round(float(np.median(tp - cf)), 2)}
    m.objeto("cerca_porta", "cerca", GRUPOS["Muralha_vila"], uv=2.0, vcor=patine_muro)
    # os outros panos e torres da cerca, medidos na nuvem
    i2, tinfo, MEDIDAS["cerca_merloes"] = CERCA.construir(Malha, cota, fbm, GRUPOS["Muralha_vila"], patine_muro)
    info.update(i2)
    # torre albarrã da cerca (fa136 e Commons 030, tiradas do adarve da alcáçova a olhar para poente): pilar esguio
    # rebocado a ocre, de topo liso, ligado à cerca por um arco alto com três merlões por cima (LiDAR: pilar a 56,9 m
    # entre y 58,7 e 64,2; vão entre y 54,5 e 58)
    ch = float(cota(-104.0, 56.2))
    pilar_albarra = [(-106.6, 58.7), (-101.6, 58.7), (-101.6, 64.2), (-106.6, 64.2)]
    pz = min(float(cota(*p)) for p in pilar_albarra) - 1.5
    ma = Malha(["muro", "muro_topo", "cantaria_lisa", "terraco", "reboco", "cerca"])
    caixa(ma, pilar_albarra, pz, 56.9, "reboco", "muro_topo")
    braco_arco(ma, (-104.0, 53.0), (-104.0, 58.8), 2.8, ch - 1.5, 56.3, 3.2, 3.0, ch, 53.6, "cerca", merl=(3, 1.1), s_m=(0.5, 5.6))
    ma.objeto("albarra_cerca_norte", "cerca", GRUPOS["Muralha_vila"], uv=2.0, vcor=patine_muro, recalc=False)
    tinfo["norte_1"] = {"topo": 56.9, "altura": round(56.9 - ch, 2), "arco": [3.0, 55.1]}
    mp = Malha(["cerca", "muro_topo", "terraco", "cantaria_lisa", "vidro", "branco", "madeira", "ferro", "telha", "reboco_amarelo",
                "reboco_branco", "pedestal", "capa_murete", "degrau", "calcada", "penumbra", "piso_sombra", "cunhal_porta", "cantaria_clara", "vidro_janela", "aro_verde", "piso_hall"])
    porta_cidade(mp)
    mp.objeto("porta_cidade", "cerca", GRUPOS["Muralha_vila"], uv=2.0, vcor=patine_muro, recalc=False)
    MEDIDAS["cerca"] = info
    MEDIDAS["torres_cerca"] = tinfo


# Torreão da Porta da Cidade (Porta de Loulé, séc. XIV; OSM «Arcos da Porta de Loulé»), medido no LiDAR de 25 cm e nas
# fotos 086, 087, c085 e fb008, no referencial (u para norte, v para nascente) com origem no canto sudoeste:
# - corpo sul (u 0–11,9): platibanda lisa a 33,0 m com um telhado de quatro águas escondido (cume a 34,0 m);
# - corpo norte (u 11,9 até à face oblíqua de (19,85; 0) a (17,25; 12,7)): telha à vista, beirado a 31,75 m, cume 33,8 m;
# - terraço a norte a 26,5 m, com parapeito a 27,4 m, e contraforte/varanda a poente a 26,9 m;
# - por baixo, uma sala alta com três arcos: o do largo (poente, vão 2,35 m, fecho a 25,95 m), o da vila (norte, baixo e
#   largo, 3,1 × 3,7 m) e o da viela (nascente);
# - escada em dois lances entre dois muretes amarelos em rampa, do nível da rua (20,75 m) ao terraço.
TORREAO = Bloco((-145.9, -263.3), (-3.9, 20.0), 20.0, 11.6)
_uv = lambda *ps: shapely.Polygon([TORREAO.xy(*p) for p in ps])  # noqa: E731
TOR_CORPO = _uv((0, 0), (19.85, 0), (17.25, 12.7), (11.4, 12.05), (0, 12.1))
TOR_TERRACO = _uv((19.0, 0), (22.2, 1.0), (22.15, 2.5), (20.0, 11.2), (18.4, 13.0), (16.9, 12.66))
TOR_CONTRAFORTE = _uv((15.1, 0.2), (15.1, -1.3), (20.2, -1.3), (20.2, 0.2))
TOR_ESCADA = _uv((20.55, -8.0), (22.7, -8.0), (22.6, -2.0), (22.2, 1.2), (19.8, 1.2), (19.8, -2.0))
TOR_PL = shapely.union_all([TOR_CORPO, TOR_TERRACO, TOR_CONTRAFORTE, TOR_ESCADA])
PORTA_CIDADE = {}


def _murete(m, linha, esp, pe, mat_e, mat_d, capa=None, mat_topo=None):
    """Murete liso em rampa curva: linha = [(u, v, topo)] do eixo, espessura esp; faces esquerda e direita com material
    próprio; capa: material do capeamento (laje de 10 cm com 6 cm de balanço)."""
    L = np.array(linha, float)
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(L[:, :2], axis=0), axis=1))])
    s = np.linspace(0, d[-1], max(4, int(d[-1] / 0.35)))
    from scipy.interpolate import PchipInterpolator
    U = np.stack([PchipInterpolator(d, L[:, k])(s) for k in range(3)], 1)
    X = np.array([TORREAO.xy(u, v) for u, v, _ in U])
    t = np.gradient(X, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    n = np.stack([-t[:, 1], t[:, 0]], 1)

    def fita(w, z0, z1, me, md, mt, fundo=False):
        E, D = X + n * w, X - n * w
        for i in range(len(X) - 1):
            j = i + 1
            nn = np.append(n[i], 0)
            face_n(m, [(*E[i], z0[i]), (*E[j], z0[j]), (*E[j], z1[j]), (*E[i], z1[i])], nn, me)
            face_n(m, [(*D[i], z0[i]), (*D[j], z0[j]), (*D[j], z1[j]), (*D[i], z1[i])], -nn, md)
            face_n(m, [(*E[i], z1[i]), (*E[j], z1[j]), (*D[j], z1[j]), (*D[i], z1[i])], (0, 0, 1), mt)
            if fundo:
                face_n(m, [(*E[i], z0[i]), (*E[j], z0[j]), (*D[j], z0[j]), (*D[i], z0[i])], (0, 0, -1), mt)
        for i, sg in ((0, -1), (len(X) - 1, 1)):
            face_n(m, [(*E[i], z0[i]), (*D[i], z0[i]), (*D[i], z1[i]), (*E[i], z1[i])], (*(t[i] * sg), 0), me)
    z1 = U[:, 2]
    fita(esp / 2, np.full(len(X), pe), z1 - (0.10 if capa else 0), mat_e, mat_d, mat_topo or mat_e)
    if capa:
        fita(esp / 2 + 0.06, z1 - 0.10, z1, capa, capa, capa, True)


def _folha(m, G, a, b, z0, z1, cols, filas, almofada):
    """Folha de janela de caixilho branco: aros, travessas finas em quadrícula e almofada cega em baixo (só nas de sacada)."""
    ar = 0.055
    def ret_(x0, x1, y0, y1):
        face_n(m, G.pts(ret(x0, x1, y0, y1)), G.n3, "branco")
    ret_(a, a + ar, z0, z1)
    ret_(b - ar, b, z0, z1)
    ret_(a + ar, b - ar, z1 - ar, z1)
    zb = z0 + (z1 - z0) * almofada
    ret_(a + ar, b - ar, z0, max(zb, z0 + ar))
    zb = max(zb, z0 + ar)
    for k in range(1, cols):
        x = a + ar + (b - a - 2 * ar) * k / cols
        ret_(x - 0.011, x + 0.011, zb, z1 - ar)
    H = G.recuada(0.002)
    for k in range(1, filas):
        z = zb + (z1 - ar - zb) * k / filas
        face_n(m, H.pts(ret(a + ar, b - ar, z - 0.011, z + 0.011)), H.n3, "branco")


def _janela(m, F, sc, w, z0, z1, sacada=None, cornija=True, porta=False, mold=0.28):
    """Janela (ou porta) de moldura de cantaria clara (c085, 087, fb008): vão recuado, duas folhas de caixilho branco com vidrinhos, aro
    verde-escuro, moldura e cornija; sacada = (s0, s1, balanço). A porta tem moldura de grés e folhas de madeira almofadadas."""
    cont = ret(sc - w / 2, sc + w / 2, z0, z1)
    pedra = "cantaria_lisa" if porta else "cantaria_clara"
    nicho(m, F, cont, 0.32, pedra, "madeira" if porta else "vidro_janela", pedra)
    if not porta:
        A = F.recuada(-0.27)
        for a, b, c_, d in ((sc - w / 2, sc - w / 2 + 0.04, z0, z1), (sc + w / 2 - 0.04, sc + w / 2, z0, z1), (sc - w / 2 + 0.04, sc + w / 2 - 0.04, z1 - 0.04, z1)):
            face_n(m, A.pts(ret(a, b, c_, d)), A.n3, "aro_verde")
        G = F.recuada(-0.29)
        n_ = (3, 7, 0.24) if sacada else (3, 6, 0.0)
        _folha(m, G, sc - w / 2 + 0.03, sc - 0.003, z0, z1 - 0.03, *n_)
        _folha(m, G, sc + 0.003, sc + w / 2 - 0.03, z0, z1 - 0.03, *n_)
    else:
        G = F.recuada(-0.28)
        for a in (sc - w / 2 + 0.08, sc + 0.04):
            b = a + w / 2 - 0.12
            for c_, d in ((z0 + 0.12, z0 + 1.0), (z0 + 1.12, z1 - 0.45)):
                caixa(m, [G.p(a, 0, -0.03)[:2], G.p(b, 0, -0.03)[:2], G.p(b, 0, 0.02)[:2], G.p(a, 0, 0.02)[:2]], c_, d, "madeira")
    pecas = [(sc - w / 2 - mold, sc - w / 2, z0, z1), (sc + w / 2, sc + w / 2 + mold, z0, z1), (sc - w / 2 - mold, sc + w / 2 + mold, z1, z1 + mold)]
    if not sacada and not porta:
        pecas.append((sc - w / 2 - mold, sc + w / 2 + mold, z0 - mold * 0.8, z0))              # peitoril
    if cornija:
        pecas.append((sc - w / 2 - mold, sc + w / 2 + mold, z1 + mold, z1 + mold + 0.25))     # friso entre a moldura e a cornija
        pecas.append((sc - w / 2 - mold - 0.06, sc + w / 2 + mold + 0.06, z1 + mold + 0.25, z1 + mold + 0.32))
        pecas.append((sc - w / 2 - mold - 0.12, sc + w / 2 + mold + 0.12, z1 + mold + 0.32, z1 + mold + 0.40))
    for k, (a, b, c_, d) in enumerate(pecas):
        e = (0.16 if k == len(pecas) - 1 else 0.11 if k == len(pecas) - 2 else 0.05) if cornija and k >= 3 else 0.07
        caixa(m, [F.p(a, 0, -0.02)[:2], F.p(b, 0, -0.02)[:2], F.p(b, 0, e)[:2], F.p(a, 0, e)[:2]], c_, d, pedra, fundo=True)
    if sacada:
        s0, s1, bal = sacada
        zb = z0 - 0.02
        caixa(m, [F.p(s0, 0, -0.02)[:2], F.p(s1, 0, -0.02)[:2], F.p(s1, 0, bal)[:2], F.p(s0, 0, bal)[:2]], zb - 0.20, zb, "cantaria_clara", fundo=True)
        guarda(m, [F.p(s0 + 0.05, zb, 0.02), F.p(s0 + 0.05, zb, bal - 0.05), F.p(s1 - 0.05, zb, bal - 0.05), F.p(s1 - 0.05, zb, 0.02)],
               "ferro", alt=0.95, passo=1.25, r=0.012, travessas=(0.1, 0.88), ripas=0.12)
    return cont


def porta_cidade(m):
    B = TORREAO
    xy = B.xy
    pe = 15.0
    zw, zh, zn, ze, z_tecto = 17.60, 17.55, 18.95, 17.80, 26.2
    z_par, z_bei, z_ter, z_cf = 33.0, 31.75, 26.5, 26.9
    US = 11.9
    # ---- face poente (os dois corpos), com o arco do largo e as duas janelas de sacada
    W = B.face((0, 0), (19.85, 0), (0, -1))
    sW, lW, zi = 13.375, 2.35, 24.775
    aW = arco_redondo(sW, lW, zw, zi, 16)
    jS = _janela(m, W, 5.1, 1.60, 27.05, 29.55, (3.85, 6.35, 0.55))
    jN = _janela(m, W, 13.71, 1.68, 27.05, 29.55, (12.25, 15.12, 0.95))
    PED.parede(m, W, [(0, pe), (19.85, pe), (19.85, z_bei), (US, z_bei), (US, z_par), (0, z_par)], [aW, jS, jN], "cerca", "cunhal_porta", malha=(1.8, 1.8))
    aduelas_arco(m, W, linha_redonda(sW, lW / 2 + 0.01, zi, 17), linha_redonda(sW, lW / 2 + 0.48, zi, 17), ["cantaria_lisa"], 0.04)
    for sg in (-1, 1):                                       # ombreiras de cantaria, em blocos alternados
        z = zw
        k = 0
        while z < zi - 0.2:
            h = min(0.44, zi - z)
            c_ = 0.52 if k % 2 else 0.36
            a, b = sorted((sW + sg * (lW / 2 + 0.01), sW + sg * (lW / 2 + c_)))
            caixa(m, [W.p(a, 0, -0.02)[:2], W.p(b, 0, -0.02)[:2], W.p(b, 0, 0.035)[:2], W.p(a, 0, 0.035)[:2]], z + 0.01, z + h - 0.01, "cantaria_lisa")
            z += h
            k += 1
    # ---- face sul com a janela pequena; nascente
    S = B.face((0, 0), (0, 12.1), (-1, 0))
    jP = _janela(m, S, 5.03, 0.93, 27.75, 29.50, None, cornija=False, mold=0.24)
    PED.parede(m, S, ret(0, 12.1, pe, z_par), [jP], "cerca", "cunhal_porta", desloc=(3.3, 2.1), malha=(1.8, 1.8))
    E1 = B.face((0, 12.1), (11.4, 12.05), (0, 1))
    PED.parede(m, E1, ret(0, E1.L, pe, z_par), None, "cerca", "cunhal_porta", lados=(True, False), desloc=(5.7, 4.4), malha=(1.8, 1.8))
    E2 = B.face((11.4, 12.05), (17.25, 12.7), (0, 1))
    aE = arco_redondo(2.6, 2.0, ze, 22.5, 14)
    PED.parede(m, E2, ret(0, E2.L, pe, z_bei), [aE], "cerca", "cunhal_porta", lados=(False, True), desloc=(1.7, 6.2), malha=(1.8, 1.8))
    aduelas_arco(m, E2, linha_redonda(2.6, 1.01, 22.5, 13), linha_redonda(2.6, 1.4, 22.5, 13), ["cantaria_lisa"], 0.03)
    # empena do corpo sul acima do telhado do corpo norte
    face_n(m, [(*xy(US, 0), z_bei - 0.4), (*xy(11.4, 12.05), z_bei - 0.4), (*xy(11.4, 12.05), z_par), (*xy(US, 0), z_par)], (*B.t, 0), "cerca")
    # ---- sala de passagem
    hall = [(12.1, 2.6), (18.8, 2.6), (17.5, 9.2), (12.1, 9.2)]
    Hw, Hn = B.face(hall[0], hall[1], (0, 1)), B.face(hall[1], hall[2], (-1, 0))
    He, Hs = B.face(hall[3], hall[2], (0, -1)), B.face(hall[0], hall[3], (1, 0))
    aWh = [(s - 12.1, z if k > 1 else zh) for k, (s, z) in enumerate(aW)]
    T = B.face((22.15, 2.5), (20.0, 11.2), (1, 0.25))
    aN = arco_redondo(4.15, 3.1, zn, 21.10, 16)
    aNh = arco_redondo(3.25, 3.1, zh, 21.10, 16)
    aEh = arco_redondo(1.95, 2.0, zh, 22.5, 14)
    parede_furada(m, Hw, ret(0, Hw.L, zh, z_tecto), [aWh], "cerca")
    parede_furada(m, Hn, ret(0, Hn.L, zh, z_tecto), [aNh], "cerca")
    parede_furada(m, He, ret(0, He.L, zh, z_tecto), [aEh], "cerca")
    face_n(m, Hs.pts(ret(0, Hs.L, zh, z_tecto)), Hs.n3, "cerca")
    face_n(m, [(*xy(*p), zh) for p in hall], (0, 0, 1), "piso_hall")
    face_n(m, [(*xy(*p), z_tecto) for p in hall], (0, 0, -1), "madeira")       # teto de tábuas com vigas (c085)
    for u_ in np.arange(12.5, 17.2, 0.75):
        caixa(m, [xy(u_, 2.65), xy(u_ + 0.16, 2.65), xy(u_ + 0.16, 9.15), xy(u_, 9.15)], z_tecto - 0.2, z_tecto - 0.02, "madeira", fundo=True)
    tunel(m, W.pts(aW), Hw.pts(aWh), "cerca", "piso_hall")
    tunel(m, T.pts(aN), Hn.pts(aNh), "cerca", "piso_hall")
    tunel(m, E2.pts(aE), He.pts(aEh), "cerca", "piso_hall")
    # segundo arco da passagem do largo, mais baixo e estreito, a 1,5 m da face (c085)
    a2 = arco_redondo(sW, lW - 0.30, zw + 0.02, 23.15, 14)
    vao = [(s, z if k > 1 else z - 0.05) for k, (s, z) in enumerate(aW)]
    parede_furada(m, W, vao, [a2], "cerca", -1.5)
    parede_furada(m, W, vao, [a2], "cerca", -2.0, -1)
    tunel(m, W.pts(a2, -1.5), W.pts(a2, -2.0), "cantaria_lisa", "piso_hall")
    aduelas_arco(m, W, linha_redonda(sW, lW / 2 - 0.14, 23.15, 13), linha_redonda(sW, lW / 2 + 0.24, 23.15, 13), ["cantaria_lisa"], 0.03, d=-1.5)
    # ---- corpo norte: face da vila (fb008), da esquerda para a direita de quem olha: janela, janela, porta, janela
    N = B.face((19.85, 0), (17.25, 12.7), (1, 0.2))
    vaos = [_janela(m, N, 2.48, 1.12, 27.70, 29.50, None, False, mold=0.26), _janela(m, N, 5.22, 1.28, z_ter, 29.10, None, False, True, 0.36),
            _janela(m, N, 8.23, 1.12, 27.70, 29.50, None, False, mold=0.26), _janela(m, N, 11.15, 1.10, 27.70, 29.50, None, False, mold=0.26)]
    PED.parede(m, N, ret(0, N.L, z_ter - 0.05, z_bei), vaos, "cerca", "cunhal_porta", desloc=(6.4, 0.8), malha=(1.8, 1.8))
    face_n(m, N.pts(ret(0, 3.3, pe, z_ter - 0.05)), N.n3, "cerca")       # por trás do lance de cima da escada
    caixa(m, [N.p(4.95, 0, -0.02)[:2], N.p(5.5, 0, -0.02)[:2], N.p(5.5, 0, 0.04)[:2], N.p(4.95, 0, 0.04)[:2]], 30.1, 30.85, "cantaria_lisa", fundo=True)
    # cimalha por baixo do beirado e telhado de quatro águas, de planta oblíqua
    for F, a, b in ((W, US, 19.85), (N, 0, N.L), (E2, 0, E2.L)):
        caixa(m, [F.p(a, 0, -0.02)[:2], F.p(b, 0, -0.02)[:2], F.p(b, 0, 0.2)[:2], F.p(a, 0, 0.2)[:2]], z_bei - 0.42, z_bei - 0.14, "cantaria_clara", fundo=True)
    e = [(US, -0.35), (20.22, -0.35), (17.6, 13.08), (11.35, 12.42)]
    r0, r1 = (15.2, 3.7), (14.8, 8.4)
    zb, zc = z_bei - 0.02, 33.8
    p3 = lambda p, z: (*xy(*p), z)  # noqa: E731
    for f_ in ([p3(e[0], zb), p3(e[1], zb), p3(r0, zc)], [p3(e[1], zb), p3(e[2], zb), p3(r1, zc)], [p3(e[1], zb), p3(r1, zc), p3(r0, zc)],
               [p3(e[2], zb), p3(e[3], zb), p3(r1, zc)], [p3(e[3], zb), p3(e[0], zb), p3(r0, zc)], [p3(e[3], zb), p3(r0, zc), p3(r1, zc)]):
        face_n(m, f_, (0, 0, 1), "telha")
    face_n(m, [p3(p, zb - 0.12) for p in e], (0, 0, -1), "terraco")
    for i in range(4):
        a, b = e[i], e[(i + 1) % 4]
        nn = unit(xy(*b) - xy(*a))
        nn = np.array([nn[1], -nn[0]])
        nn = nn if nn @ ((xy(*a) + xy(*b)) / 2 - xy(15, 6)) > 0 else -nn
        face_n(m, [p3(a, zb - 0.12), p3(b, zb - 0.12), p3(b, zb), p3(a, zb)], (*nn, 0), "terraco")
    # ---- corpo sul: platibanda lisa e telhado escondido
    q = ccw([xy(0, 0), xy(US, 0), xy(11.4, 12.05), xy(0, 12.1)])
    qi = _inset(q, 0.75)
    cq = np.mean(q, 0)
    for i in range(4):
        j = (i + 1) % 4
        face_n(m, [(*q[i], z_par), (*q[j], z_par), (*qi[j], z_par), (*qi[i], z_par)], (0, 0, 1), "muro_topo")
        face_n(m, [(*qi[j], 31.7), (*qi[i], 31.7), (*qi[i], z_par), (*qi[j], z_par)], (*(cq - (qi[i] + qi[j]) / 2), 0), "cerca")
    r_ = [xy(5.3, 6.05), xy(6.2, 6.05)]
    r_ = r_ if np.linalg.norm(r_[0] - (qi[0] + qi[-1]) / 2) < np.linalg.norm(r_[1] - (qi[0] + qi[-1]) / 2) else r_[::-1]
    for i in range(4):
        j = (i + 1) % 4
        d_ = [min(r_, key=lambda c: np.linalg.norm(c - p)) for p in (qi[i], qi[j])]
        pts = [(*qi[i], 31.9), (*qi[j], 31.9), (*d_[1], 34.0)] + ([(*d_[0], 34.0)] if np.linalg.norm(d_[0] - d_[1]) > 0.01 else [])
        face_n(m, pts, (0, 0, 1), "telha")
    # ---- terraço de norte: muro de fora com o arco baixo, parapeito e chão
    P1, P2, P3, P4 = (22.15, 2.5), (20.0, 11.2), (18.4, 13.0), (17.1, 12.75)
    I1, I2, I3 = (21.28, 2.28), (19.2, 10.85), (17.75, 12.45)
    ztp = 27.4
    PED.parede(m, T, ret(0, T.L, pe, ztp), [aN], "cerca", "cunhal_porta", lados=(False, True), desloc=(2.2, 3.9), malha=(1.8, 1.8))
    aduelas_arco(m, T, linha_redonda(4.15, 1.56, 21.10, 15), linha_redonda(4.15, 2.02, 21.10, 15), ["cantaria_lisa"], 0.04)
    for (a, b, n_) in ((P2, P3, (0.75, 0.66)), (P3, P4, (0, 1))):
        F = B.face(a, b, n_)
        face_n(m, F.pts(ret(0, F.L, pe, ztp)), F.n3, "cerca")
    for (a, b, c_, d) in ((P1, P2, I2, I1), (P2, P3, I3, I2), (P3, P4, (17.05, 12.4), I3)):
        face_n(m, [p3(a, ztp), p3(b, ztp), p3(c_, ztp), p3(d, ztp)], (0, 0, 1), "pedestal")
        F = B.face(d, c_, (-1, -0.25) if d != I3 else (0, -1))
        face_n(m, F.pts(ret(0, F.L, z_ter, ztp)), F.n3, "reboco_amarelo")
    face_n(m, [p3(p, z_ter) for p in ((19.3, 2.95), (21.3, 2.95), I2, I3, (17.05, 12.72))], (0, 0, 1), "terraco")
    # ---- contraforte e varanda corrida a poente, ligada à sacada da janela de norte
    caixa(m, [xy(15.1, 0.05), xy(15.1, -1.3), xy(20.2, -1.3), xy(20.2, 0.05)], pe, z_cf, "cerca", "terraco")
    guarda(m, [(*xy(15.16, -0.97), z_cf), (*xy(15.16, -1.24), z_cf), (*xy(20.14, -1.24), z_cf), (*xy(20.14, -0.05), z_cf)], "ferro", alt=0.95,
           passo=1.4, r=0.012, travessas=(0.1, 0.88), ripas=0.12)
    # ---- escada: 20 + 17 degraus de pedra escura, com patamar
    vS, uS = [-8.4, -7.0, -2.0, -1.3, -1.29, 0.0, 0.01, 3.0], [21.05, 21.0, 20.6, 20.55, 20.15, 20.15, 19.80, 19.20]
    vN, uN = [-8.4, -7.0, -2.0, 0.0, 1.0, 2.5, 3.0], [22.05, 22.05, 21.75, 21.45, 21.35, 21.30, 21.20]
    ds = [(-8.2 + 5.0 * k / 20, -8.2 + 5.0 * (k + 1) / 20, 20.75 + 3.05 * (k + 1) / 20) for k in range(20)] + [(-3.2, -1.9, 23.80)] + \
         [(-1.9 + 4.9 * k / 17, -1.9 + 4.9 * (k + 1) / 17, 23.80 + 2.70 * (k + 1) / 17) for k in range(17)]
    for (va, vb, zk) in ds:
        caixa(m, [xy(np.interp(va, vS, uS), va), xy(np.interp(va, vN, uN), va), xy(np.interp(vb, vN, uN), vb), xy(np.interp(vb, vS, uS), vb)],
              19.6, zk, "degrau")
    # murete de fora (lado da vila): amarelo por dentro, branco por fora, capeado a pedra cinzenta; murete do lado do largo:
    # amarelo do lado da escada, alvenaria da cerca por fora, e segue pela cerca para poente
    _murete(m, [(22.40, -8.0, 21.75), (22.38, -7.0, 22.35), (22.32, -6.0, 22.95), (22.26, -5.0, 23.55), (22.20, -4.0, 24.15), (22.17, -3.0, 24.6),
                (22.12, -2.0, 24.85), (21.98, -1.0, 25.25), (21.83, 0.0, 25.95), (21.75, 1.0, 26.55), (21.73, 2.6, 27.40)], 0.80, 18.4, "reboco_branco",
            "reboco_amarelo", capa="capa_murete")
    _murete(m, [(21.05, -16.0, 21.35), (21.05, -13.0, 21.40), (21.02, -10.0, 21.52), (20.95, -8.4, 21.65), (20.80, -7.0, 22.4), (20.72, -6.0, 23.0),
                (20.62, -5.0, 23.6), (20.52, -4.0, 24.2), (20.42, -3.0, 24.75), (20.32, -2.0, 25.15), (20.26, -1.25, 25.45)], 0.52, 15.6,
            "reboco_amarelo", "cerca", mat_topo="reboco_amarelo")
    # cancela preta no arranque da escada (087), aberta contra o murete de fora
    for (a, b) in (((20.98, -8.35), (22.02, -8.35)),):
        for v0 in np.linspace(0, 1, 10):
            q = xy(a[0] + (b[0] - a[0]) * v0, a[1])
            m.barra((*q, 20.80), (*q, 22.15 + 0.12 * math.sin(math.pi * v0)), 0.012 if 0 < v0 < 1 else 0.028, "ferro", k=5)
        for z in (20.92, 21.55, 22.08):
            m.barra((*xy(*a), z), (*xy(*b), z), 0.014, "ferro", k=5)
    # maciço por baixo do lado do largo, entre a escada e o contraforte
    PORTA_CIDADE.update(arco_poente=[lW, round(zi + lW / 2, 2)], arco_vila=[3.1, round(21.10 + 1.55 - zn, 2)], arco_viela=[2.0, 23.5],
                        platibanda_sul=z_par, beirado_norte=z_bei, cume_norte=zc, cume_sul=34.0, terraco_norte=z_ter, degraus=len(ds) - 1,
                        chao_largo=zw, chao_vila=zn)
    MEDIDAS["porta_cidade"] = dict(PORTA_CIDADE)


# ---------------------------------------------------------------- terreno

def _contorno_alcacova():
    pts = []
    for k in ("norte_oeste", "norte_diagonal", "norte", "nordeste", "leste", "sueste", "sul", "sul_oeste", "oeste"):
        pts.extend(tuple(x["c"]) for x in MUR["panos"][k]["estacoes"] if x)
    p = shapely.Polygon(pts).buffer(0)
    p = shapely.union_all([p] + list(OBST_PL.values())).buffer(0.3)
    if p.geom_type == "MultiPolygon":
        p = max(p.geoms, key=lambda g: g.area)
    return shapely.Polygon(p.exterior)


ALCACOVA_PL = _contorno_alcacova()
# (da cerca antiga só ficam o troço da Porta da Cidade e a norte_1; o resto é a planta do cerca.py)
_cerca_l = [shapely.LineString([x["c"] for x in MUR["cerca"]["cerca_porta"]["estacoes"]]).buffer(ESP_CERCA / 2 + 0.3, cap_style="flat")]
_cerca_t = [shapely.Polygon(MUR["cerca_torres"][k]["poligono"]).buffer(0.3) for k in ("norte_1", "porta_cidade")]
CERCA_PL = shapely.union_all(_cerca_l + _cerca_t + [CERCA.PLANTA])
OBRA_PL = shapely.union_all([ALCACOVA_PL, CERCA_PL, SE.OBRA_PL] + [shapely.Polygon(CASA_GUARDA).buffer(0.3)])
# para as árvores: dentro da alcáçova há árvores (jardim e recinto), por isso só se afastam dos muros, das torres,
# da casa da guarda, da cisterna e da cerca
_muros = [shapely.LineString([x["c"] for x in v["estacoes"] if x]).buffer(2.2) for v in MUR["panos"].values()]
CASTELO_PL = shapely.union_all(_muros + [p.buffer(0.5) for p in OBST_PL.values()] + [CERCA_PL, shapely.Polygon(CISTERNA).buffer(0.8), TOR_PL.buffer(1.5), REC.CHA.buffer(0.5),
                              REC.TOLDO.buffer(0.3), shapely.Point(-32.6, -71.4).buffer(2.5), SE.OBRA_PL.buffer(0.5)])


def _chao_castelo():
    """Chão dentro da alcáçova: a superfície do LiDAR sem as alvenarias nem os edifícios do recinto, preenchida por
    baixo deles (vizinho mais próximo)."""
    ch = ndi.grey_opening(SUP, size=(61, 61))
    alv = ndi.binary_opening((SUP - ch) > 1.2, iterations=1)
    alv = ndi.binary_dilation(alv, iterations=2)
    z = SUP.copy()
    z[alv] = np.nan
    idx = ndi.distance_transform_edt(np.isnan(z), return_distances=False, return_indices=True)
    return ndi.median_filter(z[tuple(idx)], size=3)


CH = _chao_castelo()


# ---------------------------------------------------------------- escavações (Palácio das Varandas e bairro almóada)
# As ruínas escavadas do recinto (fotografias 012, 024, 034, 037, 057, 060, 061 e 077: muros baixos de taipa e grés
# que desenham casas, pátios e ruas) estão no LiDAR de 25 cm como relevo de 0,3 a 2 m sobre o fundo das escavações.
# Tiram-se do relevo local (superfície menos a abertura de 4 m), longe dos panos, das torres, da cisterna e dos
# edifícios; os passadiços de madeira (cinzento-azulado no ortofotomapa, fotos 060 e 061) ficam à parte.
def _escavacoes():
    i0, i1 = int((-62 - SY0) / SP), int((62 - SY0) / SP)
    j0, j1 = int((-48 - SX0) / SP), int((52 - SX0) / SP)
    sub = SUP[i0:i1, j0:j1]
    op = ndi.grey_opening(sub, size=(17, 17))
    rel = sub - op
    xs = SX0 + np.arange(j0, j1) * SP
    ys = SY0 + np.arange(i0, i1) * SP
    GX, GY = np.meshgrid(xs, ys)
    fora = shapely.union_all([shapely.Polygon(CISTERNA).buffer(1.8), shapely.Polygon(CASA_GUARDA).buffer(1.5)]
                             + [t.buffer(1.5) for t in OBST_PL.values()]
                             + [shapely.box(-42.5, 40.5, -34.0, 44.5)])          # escada do adarve norte-oeste
    zona = ALCACOVA_PL.buffer(-3.2).difference(fora)
    dentro = shapely.contains_xy(zona, GX, GY)
    # edifícios modernos (classe 6 com mais de 2 m) e copas (classes 3–5) ficam de fora
    ci = np.clip(((GY - LY0) / LP).round().astype(int), 0, CLS.shape[0] - 1)
    cj = np.clip(((GX - LX0) / LP).round().astype(int), 0, CLS.shape[1] - 1)
    hh = (MDS - MDT)[ci, cj]
    ed = ndi.binary_dilation(((CLS[ci, cj] == 6) & (hh > 2.0)), iterations=6)
    # ortofotomapa (norte em cima) nos mesmos pontos
    oi = np.clip(((OY1 - GY) / OP).astype(int), 0, ORTO.shape[0] - 1)
    oj = np.clip(((GX - OX0) / OP).astype(int), 0, ORTO.shape[1] - 1)
    o = ndi.uniform_filter(ORTO, size=(3, 3, 1))[oi, oj]
    lum, sat = o.mean(-1), o.max(-1) - o.min(-1)
    madeira = (sat < 0.10) & (lum > 0.38) & (lum < 0.64) & (o[..., 2] >= o[..., 1] - 0.01)
    madeira = ndi.binary_opening(madeira & dentro & (rel > 0.15), iterations=2)
    madeira = ndi.binary_closing(madeira, iterations=2) & dentro
    verde = (o[..., 1] > o[..., 0]) & (o[..., 1] > o[..., 2] * 1.06)      # sebes e canteiros do jardim
    # só a crista de cada muro (a 0,4 m do máximo local de 1,25 m), para não engrossar os muros com os taludes
    crista = sub >= ndi.maximum_filter(sub, size=5) - 0.4
    muro = dentro & ~ed & ~verde & ~ndi.binary_dilation(madeira, iterations=1) & (rel > 0.35) & (rel < 2.2) & crista
    # só as zonas escavadas, a sueste do recinto, onde os muros se juntam (densidade em 8 m); fora delas o relevo é
    # mobiliário (as mesas da esplanada), canteiros ou degraus
    dens = ndi.uniform_filter(muro.astype(float), size=33)
    zona_esc = ndi.binary_dilation(dens > 0.10, iterations=8) & (GX > 2.0) & (GY < -2.0)
    # 24 nov.: os muros passam a ser retas tiradas das cristas (muros_lineares.py), não manchas
    from muros_lineares import segmentos, fundir
    segs = fundir(segmentos(sub, rel, float(xs[0]), float(ys[0]), SP, dentro & ~ed & ~verde & zona_esc))
    segs = [g for g in segs if not shapely.intersects(shapely.LineString([g[0], g[1]]), SV.SEM_MUROS)]
    muro &= zona_esc & ~shapely.contains_xy(SV.SEM_MUROS, GX, GY)
    lab, k = ndi.label(muro)
    if k:
        tam = ndi.sum(muro, lab, range(1, k + 1))
        muro &= np.isin(lab, 1 + np.nonzero(tam >= 14)[0])
    lab_m, k_m = ndi.label(madeira)
    if k_m:
        tam = ndi.sum(madeira, lab_m, range(1, k_m + 1))
        madeira &= np.isin(lab_m, 1 + np.nonzero(tam >= 40)[0])
    return dict(i0=i0, j0=j0, sub=sub, op=op, muro=muro, madeira=madeira, segs=segs, zona=dentro & zona_esc)


ESC = _escavacoes()
# o chão das escavações é o fundo (a abertura), sem os muros que passam a ser volumes
# 24 nov.: em toda a zona escavada o que sobe acima da abertura (cristas dos muros, que agora são volumes retos, e o
# tabuado dos passadiços) sai do chão; antes só saíam as manchas antigas e ficavam lombas e covas pretas no chão
_m = ESC["zona"] & ((ESC["sub"] - ESC["op"]) > 0.2)
_m = ndi.binary_dilation(_m, iterations=1) & ESC["zona"]
_blk = CH[ESC["i0"]:ESC["i0"] + _m.shape[0], ESC["j0"]:ESC["j0"] + _m.shape[1]]
_blk[_m] = ESC["op"][_m]
# cada compartimento fechado pelos muros (fotos 060 e 061: chão de terra batida ou saibro, plano) fica a uma só cota,
# a do percentil 40 do fundo; os compartimentos abertos ou grandes (mais de 120 m²) só perdem as lombas pequenas
_z = ESC["zona"]
_par = np.zeros(_z.shape, bool)
_yy, _xx = np.mgrid[0:_z.shape[0], 0:_z.shape[1]]
_gx = SX0 + (ESC["j0"] + _xx) * SP
_gy = SY0 + (ESC["i0"] + _yy) * SP
for _a, _b in ESC["segs"]:
    _a, _b = np.asarray(_a, float), np.asarray(_b, float)
    _t = _b - _a
    _L2 = max(float(_t @ _t), 1e-9)
    _u = np.clip(((_gx - _a[0]) * _t[0] + (_gy - _a[1]) * _t[1]) / _L2, 0, 1)
    _par |= np.hypot(_gx - _a[0] - _u * _t[0], _gy - _a[1] - _u * _t[1]) < 0.35
_comp, _nc = ndi.label(_z & ~_par)
_suave = ndi.percentile_filter(_blk, 30, size=9)
for _k in range(1, _nc + 1):
    _sel = _comp == _k
    _area = _sel.sum() * SP * SP
    if 2.0 <= _area <= 120.0:
        _blk[_sel] = np.percentile(_blk[_sel], 40)
    else:
        _blk[_sel] = np.minimum(_blk[_sel], _suave[_sel] + 0.15)

PASSADICOS = {
    "A": dict(eixo=[(14.6, -55.5), (13.6, -45.0), (12.2, -35.0), (11.5, -28.0)], larg=1.8, abre=(False, True)),
    "B": dict(eixo=[(15.6, -27.6), (21.6, -31.2)], larg=1.6, abre=(True, True)),
    "C": dict(eixo=[(22.4, -30.6), (26.3, -22.0)], larg=1.7, abre=(True, True)),
    "D": dict(eixo=[(28.2, -22.2), (28.8, -12.0)], larg=1.7, abre=(True, False)),
    "E": dict(eixo=[(26.05, 0.75), (26.05, -6.3)], larg=1.15, abre=(False, False), guarda=True, cotas=SV.Z_PASSADICO),      # ao lado da fossa (Street View, 2014; nuvem: 52,2 a 51,3 m)
}


def perfil_passadico(eixo, cotas=None):
    """Pontos do eixo de 0,13 em 0,13 m e cota do tabuado (superfície LiDAR filtrada ao longo do eixo)."""
    ex = np.array(eixo, float)
    sc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(ex, axis=0), axis=1))])
    ss = np.arange(0, float(sc[-1]) + 1e-6, 0.13)
    P_ = np.stack([np.interp(ss, sc, ex[:, 0]), np.interp(ss, sc, ex[:, 1])], 1)
    zs = np.array([float(SUP[int(round((y - SY0) / SP)), int(round((x - SX0) / SP))]) for x, y in P_])
    if cotas:                       # (y, cota) lidos na nuvem, onde a superfície apanha a guarda
        c = np.array(cotas)[::-1]
        return ss, P_, np.interp(P_[:, 1], c[:, 0], c[:, 1])
    zs = ndi.uniform_filter1d(ndi.median_filter(zs, 31, mode="nearest"), 15, mode="nearest")
    return ss, P_, zs


# 24 nov. (foto 060): a terra do recinto não pode subir acima do tabuado; debaixo de cada passadiço e 1 m para
# cada lado (a malha do terreno é de 1 m) o chão fica pelo menos 8 cm abaixo da tábua (antes a borda ondulada da
# terra tapava metade de A)
for _d in PASSADICOS.values():
    _ss, _P, _zs = perfil_passadico(_d["eixo"], _d.get("cotas"))
    _r = _d["larg"] / 2 + 1.0
    _n = int(math.ceil(_r / SP))
    for (_x, _y), _z in zip(_P, _zs):
        _i, _j = int(round((_y - SY0) / SP)), int(round((_x - SX0) / SP))
        _w = CH[_i - _n:_i + _n + 1, _j - _n:_j + _n + 1]
        np.minimum(_w, _z - 0.08, out=_w)


def chao_castelo_xy(x, y):
    return amostra(CH, SX0, SY0, SP, x, y)


def _tapar(Z, m):
    """Células de m com o valor da célula livre mais próxima."""
    idx = ndi.distance_transform_edt(m, return_distances=False, return_indices=True)
    return Z[tuple(idx)]


# grelha do terreno, a 0,5 m: por dentro da alcáçova a superfície do LiDAR sem as construções, por fora o MDT; debaixo dos
# muros e das torres cada lado fica com o chão do seu lado (o salto fica escondido dentro da alvenaria: sem aletas)
TP = 0.5
TXS = np.arange(BASE_C[0] - BASE_R - 1, BASE_C[0] + BASE_R + 1 + 1e-6, TP)
TYS = np.arange(BASE_C[1] - BASE_R - 1, BASE_C[1] + BASE_R + 1 + 1e-6, TP)


def _eixo_alcacova():
    """Contorno pelo meio dos panos (o eixo entre as duas faces), por onde se separam o chão de dentro e o de fora."""
    pts = []
    for k in ("norte_oeste", "norte_diagonal", "norte", "nordeste", "leste", "sueste", "sul", "sul_oeste", "oeste"):
        _c, n, ext, esp, *_ = estacoes(k)
        pts.extend(tuple(p) for p in (ext - n * esp / 2))
    p = shapely.Polygon(pts).buffer(0)
    return max(shapely.get_parts(p), key=lambda g: g.area)


def _grelha_terreno():
    X, Y = np.meshgrid(TXS, TYS)
    dentro = shapely.contains_xy(_eixo_alcacova(), X, Y)
    faixas = []
    for k in MUR["panos"]:
        _c, n, ext, esp, *_ = estacoes(k)
        a = [tuple(p) for p in ext + n * 0.1] + [tuple(p) for p in (ext - n * (esp + 0.1))[::-1]]
        faixas.append(shapely.Polygon(a).buffer(0))
    obra = shapely.union_all(faixas + list(OBST_PL.values())).buffer(0.55)
    m = shapely.contains_xy(obra, X, Y)
    Ze = cota(X, Y)
    Ze = _tapar(Ze, m | dentro)
    Zi = chao_castelo_xy(X, Y)
    Zi = _tapar(Zi, m | ~dentro)
    # picos soltos (restos de muros e de gente na nuvem): nada sobe mais de 0,3 m acima da abertura de 3,5 m, fora da
    # zona das escavações, que tem os seus desníveis
    esc = shapely.contains_xy(REC.AREIA.buffer(1.0), X, Y)
    Zi = np.where(esc, Zi, np.minimum(Zi, ndi.grey_opening(Zi, size=(7, 7)) + 0.3))
    Zi = ndi.gaussian_filter(Zi, 0.8)
    # a Porta da Cidade: debaixo do torreão e da escada, o chão de quem está ao lado
    tor = shapely.contains_xy(TOR_PL.buffer(0.6), X, Y)
    # (o largo, a poente e a sul, fica c. 3 m abaixo da rua da vila: o salto dá-se debaixo da cerca e do torreão)
    Ze = _tapar(Ze, tor)
    # debaixo da cerca nova cada lado fica com o chão do seu lado: o muro não vira rampa
    Ze = CERCA.terreno(X, Y, _tapar(Ze, shapely.contains_xy(CERCA.PLANTA.buffer(0.3), X, Y)))
    return X, Y, Ze, Zi, dentro


_TX, _TY, _ZE, _ZI, _DENTRO = _grelha_terreno()


def _aplanar(Z, geoms, sigma, margem=1.0):
    return chao.aplanar(TXS, Z, geoms, sigma=sigma, margem=margem, ys=TYS)


_ZI = _aplanar(_ZI, [REC.OVAL], 3.0, 1.5)
# a esplanada é gravilha rasada: superfície quadrática ajustada ao LiDAR, com 2 m de transição
_l = shapely.contains_xy(REC.ESPLANADA, _TX, _TY)
_M = lambda x, y: np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
_c = np.linalg.lstsq(_M(_TX[_l], _TY[_l]), _ZI[_l], rcond=None)[0]
MEDIDAS["pedra_metros_por_imagem"] = dict(panos=8.0, torres=[8.0, 16.0], cerca=8.0, taipa=6.0, nota="UV seguida ao longo de cada pano")
MEDIDAS["esplanada"] = dict(desvio_ao_lidar=round(float(np.abs(_M(_TX[_l], _TY[_l]) @ _c - _ZI[_l]).mean()), 3))
_w = np.clip(1 - shapely.distance(REC.ESPLANADA.buffer(0.3), shapely.points(_TX.ravel(), _TY.ravel())).reshape(_TX.shape) / 2.0, 0, 1)
_ZI = _ZI * (1 - _w) + (_M(_TX, _TY) @ _c) * _w
_ZI = _aplanar(_ZI, [REC.TIJOLO, REC.JARDIM], 1.5, 1.0)
_ZE = _aplanar(_ZE, [shapely.union_all([REC.RODA_CLARO, REC.RODA_CANTEIROS]).buffer(1.0)], 4.0, 2.0)
# à volta da casa de chá o pavimento é nivelado
_d = shapely.distance(REC.ESPELHO.union(REC.CHA), shapely.points(_TX.ravel(), _TY.ravel())).reshape(_TX.shape)
_w = np.clip(1.4 - _d / 2.5, 0, 1)
_ZI = _ZI * (1 - _w) + Z_CHA * _w
# entrada: o largo não sobe acima da soleira do arco (47,4 m) e a rampa chega à porta do recinto a 50,6 m
_l = shapely.contains_xy(shapely.box(-46, -78, -26.0, -61.0), _TX, _TY)
_ZE = np.where(_l, np.minimum(_ZE, 47.38), _ZE)
_l = shapely.contains_xy(shapely.box(-23.0, -52.4, -17.6, -49.6), _TX, _TY)
_ZI = np.where(_l, 50.58, _ZI)
# jardim sul: os níveis do LiDAR em arestas vivas (as lajes de tijolo de jardim.py tapam os saltos)
for _g, _z in JAR.niveis():
    _l = shapely.contains_xy(_g, _TX, _TY)
    _ZI = np.where(_l, _z(_TX, _TY) if callable(_z) else _z, _ZI)
_ZI = TRA.terreno(_TX, _TY, _ZI)     # Porta da Traição: chão de baixo e terreiro norte, com o salto no muro de tijolo
_ZE = SE.terreno(_TX, _TY, _ZE)      # escadarias da Sé: o chão desce por baixo dos degraus
_ZI = SV.terreno_dentro(_TX, _TY, _ZI)
_ZE = SV.terreno(_TX, _TY, _ZE)      # escadaria da rua da Porta do Sol
TZ = np.where(_DENTRO, _ZI, _ZE)


def chao_final(x, y):
    """Cota do terreno da maqueta."""
    return float(amostra(TZ, TXS[0], TYS[0], TP, x, y))


def buracos_terreno():
    """Onde o chão é o da construção: casa da guarda, torreão e sala da Porta da Cidade, cisterna e casa de chá."""
    return shapely.union_all([shapely.Polygon(CG.q()).buffer(-0.12), TOR_PL.buffer(-0.15), shapely.Polygon(CISTERNA).buffer(-0.12),
                              REC.CHA.buffer(0.02), SE.buraco(), TRA.buraco(), SV.buraco()])


RUAS_PL = []       # ruas e caminhos, para as árvores não nascerem neles


def construir_terreno():
    # passagem sob o arco do braço da albarrã de sueste (foto 020: o arco abre-se do chão): o chão desce à soleira
    global TZ
    Z = TZ
    for nome in ("albarra_sueste", "albarra_nordeste"):
        br = BRACOS[nome]
        A_, B_ = np.array(br["eixo"][0]), np.array(br["eixo"][1])
        ta = unit(B_ - A_)
        na = np.array([-ta[1], ta[0]])
        M_ = (A_ + B_) / 2
        s_ = (_TX - M_[0]) * ta[0] + (_TY - M_[1]) * ta[1]
        d_ = (_TX - M_[0]) * na[0] + (_TY - M_[1]) * na[1]
        sob = (np.abs(s_) < br["arco"][0] / 2 + 0.6) & (np.abs(d_) < 5.0) & ~_DENTRO
        Z = np.where(sob, np.minimum(Z, br["chao"] + 0.15 * np.maximum(np.abs(d_) - 1.6, 0)), Z)
    TZ = Z
    dados = json.loads((AQUI / "dados" / "chao.json").read_text())["classes"]
    disco = shapely.Point(*BASE_C).buffer(BASE_R - 0.5, quad_segs=90)
    ext = {n: shapely.make_valid(shapely.union_all([shapely.Polygon(p[0], p[1:]).buffer(0) for p in v])) for n, v in dados.items()}
    eixo = _eixo_alcacova()
    cl = {}
    ocup = shapely.Polygon()

    def junta(n, g):
        nonlocal ocup
        g = g.difference(ocup)
        cl[n] = shapely.union_all([cl.get(n, shapely.Polygon()), g])
        ocup = shapely.union_all([ocup, g.buffer(0.001)])
    for n, g in REC.CLASSES:
        junta(n, g if n in ("claro", "relva") else g.intersection(eixo))
    junta("terra", eixo)                                                      # terreiro norte e resto do recinto
    junta("calcada", shapely.box(-58, -84, -26, -58).difference(eixo))         # largo do castelo (023)
    junta("praca", SE.praca())                                                # praça a norte da Sé (se16)
    junta("canteiro", SE.canteiros())                                         # sebes da praça
    for g in SV.RUA:
        junta("calcada", g)
    junta("calcada_se", SE.calcada().difference(eixo))                        # adro e ruas à volta da Sé, em calçada miúda
    junta("erva", SE.talude().intersection(disco).difference(eixo))            # encosta por cima do muro branco da rua da Sé
    junta("calcada", TOR_PL.buffer(38).intersection(disco))                    # largo e ruas à volta da Porta da Cidade, de parede a parede
    for n in ("asfalto", "calcada", "carreiro"):                              # ruas e caminhos traçados (chao_tracar.py); o resto é solo natural
        junta(n, ext[n])
    for n, g in CERCA.chao():                                                 # baldio e canteiro ao pé da cerca
        junta(n, g.intersection(disco))
    junta("erva", disco)
    RUAS_PL[:] = [shapely.union_all([cl[n] for n in ("asfalto", "calcada", "calcada_se", "carreiro", "praca")]).buffer(0.5)]
    dom = disco.difference(buracos_terreno())
    # as escavações têm muros e desníveis: aí a malha leva todos os nós da grelha; no resto basta a árvore quaternária
    esc = shapely.contains_xy(REC.AREIA, _TX, _TY)
    esc |= shapely.contains_xy(shapely.box(-46, -51, 5, 18).union(REC.ESPLANADA.buffer(1.0)), _TX, _TY) & _DENTRO     # e o jardim, onde os muretes e os degraus assentam no chão
    esc |= shapely.contains_xy(CERCA.PLANTA.buffer(1.0), _TX, _TY)            # ao pé da cerca nova, para o salto do chão cair todo dentro do muro
    extra = np.stack([_TX[esc], _TY[esc]], 1)
    gx, gy = np.meshgrid(np.arange(-50, 52, 1.5), np.arange(12, 78, 1.5))      # terreiro norte: vértices para as manchas largas de cor
    gx = gx + 0.75 * (np.arange(len(gx)) % 2)[:, None]
    te = shapely.contains_xy(cl["terra"], gx, gy)
    extra = np.vstack([extra, np.stack([gx[te], gy[te]], 1)])
    extra = np.vstack([extra, SE.nos_terreno(), SV.nos_terreno()])
    cl = chao.preencher(chao.resolver(cl, dentro=dom), dom, omissao="erva")
    pecas = chao.malhas_adaptativas(cl, TXS, TYS, Z, dom, tol=0.20, nivel_max=4, segmento=1.5, pontos_extra=extra)
    if "agua" in pecas:
        pecas["agua"][0][:, 2] = Z_CHA - 0.10
    obs = solo.objetos(pecas, pai=GRUPOS["Terreno"], elemento="terreno", paleta=PALETA_CHAO)
    # solo natural: a ortofoto limpa em verde-oliva e palha, com o ruído calculado sobre o relevo (sem esticar nas encostas)
    MEDIDAS["solo_orto"] = solo_oliva.aplicar(obs, ("erva",), CENTRO_BASE, RAIO_BASE, (TXS, TYS, Z), px=px(2048))
    # tijolo do jardim: a imagem do ladrilho cobre 1,76 m, os mesmos da UV desta classe
    obs["tijolo"].data.materials.clear()
    obs["tijolo"].data.materials.append(MATS["tijolo_jardim"])
    obs["terra"].data.materials.clear()
    obs["terra"].data.materials.append(MATS["chao_terreiro"])
    for at_ in list(obs["terra"].data.color_attributes):
        obs["terra"].data.color_attributes.remove(at_)
    cor_vertices(obs["terra"].data, patine_terreiro)
    MEDIDAS["terreno_triangulos"] = int(sum(len(f) for _v, f in pecas.values()))
    # lados da base redonda
    m = Malha(["base"])
    borda = [(float(x), float(y), chao_final(x, y)) for x, y in shapely.get_coordinates(shapely.segmentize(disco.exterior, 1.5))]
    zb = min(b[2] for b in borda) - 4.0
    cb = np.array([*BASE_C, 0.0])
    for a_, b_ in zip(borda[:-1], borda[1:]):
        face_n(m, [(a_[0], a_[1], zb), (b_[0], b_[1], zb), b_, a_], (a_[0] - cb[0], a_[1] - cb[1], 0), 0)
    for a_, b_ in zip(borda[:-1], borda[1:]):
        face_n(m, [(a_[0], a_[1], zb), (b_[0], b_[1], zb), (cb[0], cb[1], zb)], (0, 0, -1), 0)
    m.objeto("base", None, GRUPOS["Terreno"], uv=None, recalc=False)


def patine_terreiro(co, nrm):
    """Manchas largas do terreiro (c092): zonas de laje clara e gasta, zonas mais escuras e mais avermelhadas, de 5 a 20 m."""
    x, y = co[:, 0], co[:, 1]
    a, b, c = fbm(x + 400, y + 400, 17.0, 141), fbm(x + 800, y + 200, 6.0, 142), fbm(x + 90, y + 900, 11.0, 143)
    v = 0.80 + 0.34 * (0.6 * a + 0.4 * b)
    cl = np.clip((0.55 * a + 0.45 * b - 0.56) / 0.16, 0, 1)
    q = c - 0.5
    t = np.stack([v * (1 + 0.08 * q), v * (1 - 0.10 * q), v * (1 - 0.14 * q)], 1)
    return np.clip(t * (1 + cl[:, None] * np.array([0.02, 0.09, 0.13])), 0, 1)


# chão por classes: cores de partida (a volta do acabamento mede-as); a textura é a da classe do kit mais parecida
PALETA_CHAO = {
    "terra": {"px": 64, "px_normal": 64, "cor": (0.60, 0.43, 0.34), "metros": 9.0}, "saibro": {"px": 512, "px_normal": 512, "cor": (0.80, 0.68, 0.51), "metros": 6.0},
    "areia": {"px": 512, "px_normal": 512, "cor": (0.82, 0.69, 0.51), "metros": 6.0, "textura": "saibro"},
    "tijolo": {"cor": (0.72, 0.42, 0.33), "metros": 1.76, "textura": "lajes_retas"},
    "esplanada": {"px": 768, "px_normal": 512, "cor": (0.84, 0.79, 0.73), "metros": 3.2, "textura": "saibro"},
    "claro": {"px": 512, "px_normal": 512, "cor": (0.84, 0.79, 0.72), "metros": 6.0, "textura": "saibro"},
    "canteiro": {"px": 512, "px_normal": 512, "cor": (0.50, 0.46, 0.33), "metros": 8.0, "textura": "erva"},
    "relva": {"px": 512, "px_normal": 512, "cor": (0.37, 0.41, 0.21), "metros": 8.0}, "erva": {"cor": (0.68, 0.60, 0.42), "metros": 8.0},
    "carreiro": {"px": 512, "px_normal": 512, "cor": (0.60, 0.57, 0.52), "metros": 4.0, "textura": "lajes_retas"},
    "praca": {"px": 512, "px_normal": 512, "cor": (0.80, 0.70, 0.62), "metros": 4.8, "textura": "lajes_retas"},
    "calcada_se": {"px": 640, "px_normal": 256, "cor": (0.62, 0.585, 0.53), "metros": 5.0, "textura": "calcada_miuda"},
    "calcada": {"cor": (0.62, 0.585, 0.53), "metros": 4.0}, "asfalto": {"px": 512, "px_normal": 512, "cor": (0.42, 0.42, 0.43), "metros": 6.0},
    "agua": {"cor": (0.25, 0.29, 0.28), "metros": 8.0}, **CERCA.PALETA}


# ---------------------------------------------------------------- envolvente

VILA = []     # a mancha das casas, para as árvores não entrarem nelas


def construir_envolvente():
    """A vila em volumes cinzentos: manchas da classe 6 do LiDAR (edifícios) com mais de 2,5 m, partidas em corpos
    pela altura do MDS (degraus de 2,5 m), cada corpo com cobertura plana à cota mediana do MDS. Ficam fora a
    alcáçova, a cerca e as suas torres (que a cerca já desenha) e os edifícios do recinto."""
    from rasterio import features
    from rasterio.transform import Affine
    h = MDS - MDT
    ed = ndi.binary_opening((CLS == 6) & (h > 2.5), iterations=1)
    xs = LX0 + np.arange(MDS.shape[1]) * LP
    ys = LY0 + np.arange(MDS.shape[0]) * LP
    GX, GY = np.meshgrid(xs, ys)
    # à volta da Porta da Cidade ficam livres a escada, os arcos e a viela a nascente
    livre = shapely.union_all([TOR_PL.buffer(1.8), _uv((11.5, 12), (17.0, 12), (17.0, 17.5), (11.5, 17.5)), _uv((20, -17), (24.5, -17), (24.5, 0), (20, 0)),
                               _uv((21, 0), (26, 0), (25, 10), (20, 12))])
    # as casas encostadas à cerca nova chegam ao muro
    antiga = shapely.union_all([ALCACOVA_PL, shapely.Polygon(CASA_GUARDA).buffer(0.3)] + _cerca_l + _cerca_t + [SE.OBRA_PL]).buffer(1.0)
    fora = ~shapely.contains_xy(shapely.union_all([antiga, livre, CERCA.PLANTA.buffer(0.1)]), GX, GY)
    fora &= np.hypot(GX - BASE_C[0], GY - BASE_C[1]) < BASE_R - 2
    ed &= fora
    banda = np.where(ed, np.round(ndi.median_filter(MDS, 5) / 2.5), 0).astype(np.int32)
    lab = np.zeros(banda.shape, np.int32)
    nlab = 0
    for b in np.unique(banda[ed]):
        l_, k_ = ndi.label(ed & (banda == b))
        lab[l_ > 0] = l_[l_ > 0] + nlab
        nlab += k_
    tr = Affine(LP, 0, LX0 - LP / 2, 0, LP, LY0 - LP / 2)
    m = Malha(["cinza_viz"])
    casas = []
    _torres_pl = shapely.union_all(list(TORRE_PL.values()))
    n = 0
    for geo, val in features.shapes(lab, mask=lab > 0, transform=tr):
        p = shapely.geometry.shape(geo).buffer(0)
        if p.area < 8:
            continue
        p = p.simplify(0.5).buffer(0.3, join_style="mitre").buffer(-0.3, join_style="mitre")
        if p.geom_type != "Polygon" or p.area < 8:
            continue
        # tiras encostadas às torres (as beiras delas na classe 6) não são casas
        if p.buffer(-0.9).is_empty or (p.area < 40 and p.distance(OBRA_PL) < 2.0) or p.distance(_torres_pl) < 1.6:
            continue
        base = np.array(p.exterior.coords)[:-1]
        if len(base) < 3:
            continue
        if not shapely.Polygon(base).exterior.is_ccw:
            base = base[::-1]
        gx, gy = np.meshgrid(np.arange(*p.bounds[0::2], 0.5), np.arange(*p.bounds[1::2], 0.5))
        di = shapely.contains_xy(p, gx, gy)
        if di.sum() < 3:
            continue
        zs = amostra(MDS, LX0, LY0, LP, gx[di], gy[di])
        zt = amostra(MDT, LX0, LY0, LP, base[:, 0], base[:, 1])
        m.prisma(base, float(zt.min()) - 0.8, float(np.percentile(zs, 60)), 0)
        casas.append(shapely.Polygon(base))
        n += 1
    MEDIDAS["edificios_vila"] = n
    VILA.append(shapely.union_all([shapely.make_valid(p) for p in casas]))
    m.objeto("vila", "envolvente", GRUPOS["Envolvente"], uv=None, recalc=False)



# ---------------------------------------------------------------- árvores

def construir_arvores():
    """Árvores com tronco e copa de folhagem recortada (kit.arvores): no jardim e no recinto as que a ortofoto e as fotografias
    mostram (jardim.py), fora dele os máximos locais da vegetação do LiDAR; palmeiras e ciprestes à parte."""
    h = MDS - MDT
    veg = (CLS >= 3) & (CLS <= 5) & (h > 2.0)
    veg = ndi.binary_opening(veg, iterations=1)
    hs = ndi.gaussian_filter(np.where(veg, h, 0.0), 1.5)
    topo = (hs == ndi.maximum_filter(hs, size=11)) & veg & (hs > 2.5)
    lab, k = ndi.label(topo)
    mon = CASTELO_PL.buffer(1.0).union(CERCA.BALDIO)       # o baldio tem os seus arbustos no cerca.py
    ruas = RUAS_PL[0]
    jd = shapely.box(-47, -51, 8, 20)
    perto, longe = [], []
    for (l_, c) in ndi.center_of_mass(topo, lab, range(1, k + 1)):
        l_, c = int(round(l_)), int(round(c))
        x, y = LX0 + c * LP, LY0 + l_ * LP
        pt = shapely.Point(x, y)
        if math.hypot(x - BASE_C[0], y - BASE_C[1]) > BASE_R - 4 or mon.contains(pt) or ruas.contains(pt):
            continue
        dentro = ALCACOVA_PL.contains(pt)
        if dentro and jd.contains(pt):
            continue                                       # o jardim está traçado árvore a árvore
        rad = float(np.clip(np.sqrt(veg[max(l_ - 8, 0):l_ + 9, max(c - 8, 0):c + 9].sum() * 0.25 / math.pi), 1.2, 4.8))
        dcasa = VILA[0].distance(pt)
        if dcasa < 1.3:
            continue
        if rad < 1.75 and not dentro and CASTELO_PL.distance(pt) > 12:
            continue                                       # os arbustos soltos ao longe ficam na textura do solo
        rad = min(rad, max(min(CASTELO_PL.distance(pt), dcasa) / 1.15 - 0.3, 0.9), BASE_R - 1.5 - math.hypot(x - BASE_C[0], y - BASE_C[1]))
        a = dict(x=x, y=y, z=chao_final(x, y), h=max(float(h[l_, c]), 1.6 * rad + 0.8), raio=rad, tipo="folhosa")
        (perto if dentro or CASTELO_PL.distance(pt) < 5 else longe).append(a)
    def alt(x, y, r_):
        i_, j_ = int(round((y - LY0) / LP)), int(round((x - LX0) / LP))
        v = float(np.max(np.where(CLS[i_ - 4:i_ + 5, j_ - 4:j_ + 5] < 6, h[i_ - 4:i_ + 5, j_ - 4:j_ + 5], 0)))
        return float(np.clip(v, 1.7 * r_ + 1.2, 2.6 * r_ + 3.0))
    perto += [dict(x=x, y=y, z=chao_final(x, y), h=alt(x, y, r_), raio=r_, tipo="folhosa") for x, y, r_ in JAR.FOLHOSAS]
    perto += [dict(x=x, y=y, z=chao_final(x, y), h=a, raio=0.75, tipo="conifera") for x, y, a in JAR.CIPRESTES]
    for q in perto:                                        # a copa cobre a fossa, mas o tronco fica fora dela e do passadiço
        if SV.SEM_MUROS.buffer(0.5).contains(shapely.Point(q["x"], q["y"])):
            q["x"] = SV.SEM_MUROS.bounds[2] + 0.8 if q["x"] > 26.6 else SV.SEM_MUROS.bounds[0] - 0.8
            q["z"] = chao_final(q["x"], q["y"])
    obra = Obra()
    r1 = arvores.plantar(perto, obra=obra, pai=GRUPOS["Vegetacao"], nome="arvores_recinto", semente=5, tronco_frac=0.27)
    # as de fora, vistas de longe: a mesma árvore com tufos de menos faces
    fino = arvores._ico(2)
    arvores._ICO[2] = arvores._ico(1)
    r2 = arvores.plantar(longe, obra=obra, pai=GRUPOS["Vegetacao"], nome="arvores_vila", semente=6)
    arb = [dict(x=x, y=y, z=chao_final(x, y) - 0.45, h=1.55 + 0.35 * math.sin(7 * x + y), raio=0.72 + 0.16 * math.sin(3 * x - y), tipo="folhosa") for x, y in JAR.ARBUSTOS]
    r3 = arvores.plantar(arb, obra=obra, pai=GRUPOS["Interior"], nome="arvores_arbustos", semente=8, tronco_frac=0.2)
    r4 = SE.zimbros(Malha, GRUPOS["Se"], chao_final)      # sebes da praça a norte da Sé
    arvores._ICO[2] = fino
    V, Fc, C = [], [], []
    for x, y, a in JAR.PALMEIRAS:
        JAR.palmeira(V, Fc, C, x, y, chao_final(x, y), a, 2.5, rng)
    for x, y, a, r_ in SE.palmeiras():                    # praça a norte da Sé
        JAR.palmeira(V, Fc, C, x, y, chao_final(x, y), a, r_, np.random.default_rng(int(a * 100)))
    me = bpy.data.meshes.new("arvores_palmeiras")
    me.from_pydata(V, [], Fc)
    me.update()
    MATS["arvore"].use_backface_culling = False
    me.materials.append(MATS["arvore"])
    at = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    at.data.foreach_set("color", np.concatenate([np.array(C) ** 2.2 * 1.6, np.ones((len(C), 1))], 1).astype(np.float32).ravel())
    ob = bpy.data.objects.new("arvores_palmeiras", me)
    bpy.context.scene.collection.objects.link(ob)
    ob["elemento"] = "vegetacao"
    ob.parent = GRUPOS["Vegetacao"]
    n = len(r1["lista"]) + len(r2["lista"]) + len(JAR.PALMEIRAS) + len(SE.PALMEIRAS)
    MEDIDAS["arvores"] = n
    MEDIDAS["arvores_info"] = {k_: {q: v[q] for q in ("plantadas", "retiradas", "encolhidas", "triangulos") if q in v} for k_, v in
                               (("recinto", r1), ("vila", r2), ("arbustos", r3), ("praca", r4))}
    print("árvores", n, MEDIDAS["arvores_info"])


# ---------------------------------------------------------------- construção

print("muralhas…")
INFO = muralhas()
print("torres…")
torres()
casa_guarda()
escada_adarve()
print("interior…")
cisterna()
escavacoes()
estatua_mastro()
casa_cha()
jardins()
print("cerca…")
cerca()
print("Sé…")
MEDIDAS["se"] = SE.construir(Malha, GRUPOS["Se"], chao_final)
print("terreno…")
construir_terreno()
_solo = [o for o in bpy.data.objects if o.type == "MESH" and o.name.lower().startswith(("terreno", "chao_"))]
MEDIDAS["cerca_faces_enterradas_tiradas"] = CERCA.limpar_enterradas([o for o in GRUPOS["Muralha_vila"].children if o.name.startswith(("cerca_poente", "cerca_vila", "torre_sudoeste", "torre_oeste_1", "torres_vila"))], _solo)
MEDIDAS["traicao"] = TRA.construir(Malha, GRUPOS["Muralhas"], MEDIDAS.pop("_face_traicao"), chao_final, patine_muro, MEDIDAS.pop("_face_traicao_fora"))
MEDIDAS["street_view"] = SV.construir(Malha, GRUPOS["Envolvente"], GRUPOS["Interior"])
print("vila…")
construir_envolvente()
print("árvores…")
construir_arvores()
MEDIDAS["cerca_vegetacao"] = CERCA.vegetacao(chao_final, GRUPOS["Envolvente"], GRUPOS["Envolvente"], VILA[0])

PT = np.load(AQUI / "dados" / "castelo.npz")["pontos"]
_sel = shapely.contains_xy(TORRE_PL["menagem"], PT[:, 0], PT[:, 1]) & ~np.isin(PT[:, 3], (3, 4, 5, 7))
MEDIDAS["alcacova"] = {"area_m2": round(ALCACOVA_PL.area), "perimetro_m": round(ALCACOVA_PL.exterior.length),
                       "torres": len(TORRES), "ponto_mais_alto_menagem": round(float(np.percentile(PT[_sel, 2], 99)), 2)}
MEDIDAS["base"] = {"centro": BASE_C.tolist(), "raio": BASE_R}


def _centro(nome):
    return np.mean(np.array(TORRES[nome]["cantos"]), 0)


MEDIDAS["ancoras"] = {
    "menagem": _anc(*_centro("menagem"), TORRES["menagem"]["topo"] + 1.5),
    "porta": _anc(-32.6, -60.4, 52.0),
    "albarra_sueste": _anc(*_centro("albarra_sueste"), 56.5),
    "albarra_nordeste": _anc(*_centro("albarra_nordeste"), 63.0),
    "cisterna": _anc(31.7, 26.3, 55.5),
    "segredo": _anc(*_centro("segredo"), TORRES["segredo"]["topo"] + 1.5),
    "mulheres": _anc(*_centro("mulheres"), TORRES["mulheres"]["topo"] + 1.5),
    "porta_cidade": _anc(-141.5, -252.9, 36.0),
    "cerca_norte": _anc(-176.5, 29.0, 60.0),
    "traicao": _anc(-29.5, 51.4, 55.2),
    "escavacoes": _anc(24.0, -32.0, 55.0),
    "casa_cha": _anc(-32.7, 16.85, 59.5),
    "se": _anc(-80.0, -112.0, 67.0),
}
MEDIDAS["texturas_polyhaven"] = polyhaven.aplicar(dict(polyhaven.PADRAO, chao_calcada=("square_cobblestone", 768, 0.4, 5.0, 1.7)))       # madeira, ferro, telha, calçada e terra com fotografia, com a cor média de cada um
MEDIDAS["texturas_foto"] = fontes_fotos()
(AQUI / "dados" / "medidas.json").write_text(json.dumps(MEDIDAS, ensure_ascii=False, indent=1))
print(json.dumps({k: v for k, v in MEDIDAS.items() if k not in ("ancoras", "texturas_foto", "torres", "panos")}, ensure_ascii=False))

# ---------------------------------------------------------------- exportação

SAIDA.mkdir(parents=True, exist_ok=True)
(AQUI / "saida").mkdir(exist_ok=True)
glb = AQUI / "saida" / "silves-bruto.glb"
props = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
opcoes = dict(filepath=str(glb), export_format="GLB", export_extras=True, export_yup=True, export_apply=True,
              export_image_format="JPEG", export_jpeg_quality=85)
if "export_vertex_color" in props:
    opcoes["export_vertex_color"] = "ACTIVE"
if "export_active_vertex_color_when_no_material" in props:
    opcoes["export_active_vertex_color_when_no_material"] = True
_vistas = {}       # imagens iguais (os relevos de areia, saibro e claro; as telhas da Sé) vão uma só vez no GLB
for _im in list(bpy.data.images):
    if _im.size[0]:
        _a = np.empty(len(_im.pixels), np.float32)
        _im.pixels.foreach_get(_a)
        _k = (tuple(_im.size), _im.colorspace_settings.name, hash(_a.tobytes()))
        if _k in _vistas:
            _im.user_remap(_vistas[_k])
        else:
            _vistas[_k] = _im
if "--sem-glb" not in sys.argv:
    bpy.ops.export_scene.gltf(**{k: v for k, v in opcoes.items() if k in props})
    print("GLB:", glb, round(glb.stat().st_size / 1e6, 2), "MB")
    import subprocess  # noqa: E402
    final = SAIDA / "silves.glb"
    subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "draco", "--quantization-volume", "scene", "--quantize-position", "16",
                    "--quantize-texcoord", "14", str(glb), str(final)], check=True)
    # (posições numa só grelha de 7 mm para a cena: com uma grelha por peça os bordos comuns das peças do chão abriam fendas)
    # texturas JPEG -> WebP (pipeline/kit/webp.py), sem tocar na geometria Draco
    subprocess.run([sys.executable, str(Path(__file__).resolve().parents[2] / "kit" / "webp.py"), str(final), "--qualidade", "69"], check=True)
    print("GLB Draco:", final, round(final.stat().st_size / 1e3), "kB")
if "--blend" in sys.argv:
    bpy.ops.wm.save_as_mainfile(filepath=str(AQUI / "saida" / "silves.blend"))

# ---------------------------------------------------------------- capa e vistas de verificação

if "--vistas" in sys.argv:
    from mathutils import Vector
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--amostras=")), 24))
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
    d = Vector((math.sin(math.radians(AZ_SOL)), math.cos(math.radians(AZ_SOL)), 0)) * math.cos(math.radians(50))
    d.z = math.sin(math.radians(50))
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
        if cam_z is None:   # câmara à altura dos olhos sobre o chão da maqueta
            dentro_ = ALCACOVA_PL.contains(shapely.Point(*cam_xy))
            cam_z = float(chao_castelo_xy(*cam_xy) if dentro_ else cota(*cam_xy)) + 1.7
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

    vista("capa", (-95, -150), 135, (0, 0), 50, lente=34, res=(1280, 800), destino=SAIDA / "capa.jpg")
    if "--capa" not in sys.argv:
        # câmaras nas posições do GPS do Commons (posicoes.txt) e vistas de conferência
        vista("f023_porta", (-38.5, -74.2), None, (-30, -64), 55.0, lente=20, res=(800, 1100))
        vista("f004_recinto", (-31.5, 41.6), None, (-45, 46), 57.0, lente=26, res=(1100, 825))
        vista("f020_leste", (90, -25), 45.0, (35, -30), 50.0, lente=32, res=(1200, 800))
        vista("f019_sul", (-20, -260), 40.0, (0, 0), 55.0, lente=60, res=(1100, 733))
        vista("norte_baixo", (-30, 160), 60.0, (0, 30), 58.0, lente=32, res=(1200, 750))
        vista("topo", (0, 0), 260, (0, 0.01), 50, lente=30, res=(1000, 1000))
        vista("porta_cidade", (-150, -300), 35.0, (-141, -255), 26.0, lente=28, res=(1200, 800))
        vista("geral", (-110, -420), 300, (-110, -90), 30, lente=30, res=(1280, 900))
        vista("albarra_sueste", (60, -75), 50.0, (36, -50), 50.0, lente=28, res=(1200, 800))
        vista("f060_escavacoes", (15.0, -56.0), 54.2, (22.5, -32.0), 50.6, lente=22, res=(1200, 800))
        vista("f061_ruinas", (25.0, -53.0), 56.4, (16.0, -30.0), 50.5, lente=24, res=(1200, 800))
        vista("f053_cisterna", (12.0, 10.0), 57.5, (31, 26), 53.0, lente=28, res=(1200, 800))
        vista("recinto_alto", (-40, -80), 85.0, (5, -10), 52.0, lente=30, res=(1280, 900))
        vista("f087_porta_cidade", (-162.0, -240.0), 22.2, (-147.5, -252.5), 24.0, lente=22, res=(1100, 800))
        vista("f088_porta_cidade", (-180.0, -266.0), 19.0, (-146.5, -256.5), 24.0, lente=30, res=(1100, 800))
        vista("f046_menagem", (12.0, 45.0), None, (20, 62), 58.0, lente=28, res=(1000, 800))
        vista("f101_corredor", (-20.3, -64.8), 49.1, (-30, -64.8), 48.9, lente=22, res=(800, 1100))
        vista("f086_porta_cidade", (-170.0, -252.0), None, (-147, -253.5), 25.0, lente=30, res=(1100, 1000))
        vista("f081_cerca_sw", (-221.9, -258.2), None, (-245, -262), 24.0, lente=28, res=(1200, 800))
