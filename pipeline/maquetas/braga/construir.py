"""Constrói a maqueta 3D da Torre de Menagem de Braga (estado atual) em Blender e exporta-a para
public/maquetas/braga/braga.glb (glTF binário com Draco).

Corre com o módulo bpy (Blender 5.2) instalado em Python 3.13:
    pip install bpy==5.2.3 numpy scipy shapely pillow
    python pipeline/maquetas/braga/construir.py            # GLB
    python pipeline/maquetas/braga/construir.py --vistas   # GLB + capa + vistas de verificação

Dados: dados/lidar.npz, dados/torre.npz e dados/orto.jpg (lidar.py: LiDAR 2025 e ortofotomapa 2021 da DGT),
dados/fontes.json (recolher.py: plantas e ruas do OSM via Overture).

A maqueta é só a torre, com a praça à volta e os quarteirões vizinhos em volumes simples. A torre é medida
no LiDAR (planta, rotação, cotas da praça, do parapeito, das pontas dos merlões e do telhado, e a escada
em dois lanços) e desenhada com o detalhe das fotografias: balcões com matacães sobre mísulas nos quatro
cunhais, merlões piramidais, janela geminada a sul, janela em arco a norte, seteiras, gárgulas, a porta
alta com o escudo de D. Dinis, a escada de pedra adossada com portão de ferro, e a cantaria de granito
cinzento-bege com silhares rosados em fiadas de c. 0,38 m.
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
from kit.geometria import normais, quad, arco_pts  # noqa: E402
from kit.texturas import ruido, fbm, imagem  # noqa: E402
from kit.cena import uv_mundo  # noqa: E402
from kit.materiais import MATS, malha_rapida, material  # noqa: E402
from kit.fotos import textura_foto, fontes_fotos  # noqa: E402
from kit.silhares import textura_silhares  # noqa: E402
from kit import solo, arvores as kit_arvores  # noqa: E402  (volta 4: chão fino e folhagem do kit, dez. 2026)
from kit.telhas import textura_telha_canudo  # noqa: E402

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]
CFG = json.loads((RAIZ / "src" / "data" / "maquetas" / "braga.json").read_text())
F = json.loads((AQUI / "dados" / "fontes.json").read_text())
SAIDA = RAIZ / "public" / "maquetas" / "braga"
LID = np.load(AQUI / "dados" / "lidar.npz")
LPASSO = float(LID["passo"])
MEIO_L = float(LID["meio"])
MDT = LID["mdt"] / 100.0 + float(LID["base"])
MDS = LID["mds"] / 100.0 + float(LID["base"])
CLS = LID["classe"]
LXS = np.linspace(-MEIO_L, MEIO_L, MDT.shape[1])
PT = np.load(AQUI / "dados" / "torre.npz")["pontos"]

# Volta 1 de 0.7 (sistema, 7 dez. 2026): base redonda (regra do Tiago) de 40 m de raio. O quadrado de 44 m da 0.6 não
# chegava às câmaras das fotografias de chão (largo a norte, Terreiro e ruela a sul) nem mostrava o desenho do chão.
RAIO = 40.0
MEIO = RAIO
rng = np.random.default_rng(1300)

# ---------------------------------------------------------------- referencial da torre (medido no LiDAR)
# O retângulo mínimo dos pontos do topo dá as faces a 71,7° e 161,7° de azimute: a torre está rodada c. 18°
# em relação ao norte. u = ao longo do azimute 71,7° (ENE), v = azimute 341,7° (NNO).
AZ = math.radians(71.7)
EU = np.array([math.sin(AZ), math.cos(AZ)])
EV = np.array([-math.cos(AZ), math.sin(AZ)])
A, B = 5.2, 5.0          # meias medidas da torre em u e v (10,4 × 10,0 m entre faces, LiDAR)
CHAO = 191.35            # praça junto à torre (MDT: 191,2 a poente, 191,6 a nascente)
Z_AMEIA = 215.65         # soleira das ameias (parapeito entre merlões), LiDAR
Z_MERLAO = 216.95        # ponta dos merlões do pano, LiDAR (216,6 a 217,0)
Z_BALCAO = 216.25        # topo do parapeito dos balcões dos cunhais (fotografias, LiDAR)
Z_BALC_MER = 217.00      # ponta dos merlões dos balcões (o ponto mais alto da nuvem: 217,0)
Z_BALC_BASE = 214.85     # base do parapeito dos balcões, sobre as mísulas (ponto de controlo da volta 1: parapeito mais alto,
                         # c. 1,4 m, como na foto 01 e no ref.glb; até aqui 215,10, com 1,2 m)
Z_MISULA = 212.95        # pé das mísulas (ponto de controlo: mísulas mais compridas, c. 1,9 m, foto 01 e V01_perto)
Z_MISULA_CUNHAL = 212.15 # a mísula do cunhal desce mais (cinco fiadas, escalonada à volta do cunhal)
Z_BEIRAL = 214.60        # beiral do telhado de quatro águas por dentro do parapeito (LiDAR)
Z_CUME = 216.15          # cume do telhado (LiDAR)
ESP_PAR = 0.80           # espessura do parapeito (o telhado começa a 4,4 m do centro, LiDAR)
LB = 2.45                # comprimento de cada balcão ao longo da face, a partir do cunhal (fotografia de frente)
PB = 0.65                # saliência dos balcões (LiDAR: 0,5 a 0,7 m; G07 0,55 ± 0,15; ponto de controlo: mais salientes)
EB = 0.40                # espessura do parapeito dos balcões (ponto de controlo: mais espesso; até aqui 0,30)


def W(u, v):
    """Ponto do referencial da torre (u, v) para a cena (x este, y norte)."""
    return EU * u + EV * v


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


def amostra(G, x, y):
    fx = (np.atleast_1d(np.asarray(x, float)) + MEIO_L) / LPASSO
    fy = (np.atleast_1d(np.asarray(y, float)) + MEIO_L) / LPASSO
    r = ndi.map_coordinates(G, [fy, fx], order=1, mode="nearest")
    return r if np.ndim(x) else float(r[0])


def cota(x, y):
    return amostra(MDT, x, y)


# ---------------------------------------------------------------- ruído


# ---------------------------------------------------------------- malhas


class Malha:
    """Acumula vértices e faces (com material por face) para um objeto."""

    def __init__(self):
        self.v, self.f, self.m = [], [], []

    def face(self, pts, mat=0):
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

    def objeto(self, nome, elemento, mats, pai=None, uv=3.0, liso=False, vcor=None):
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
            uv_mundo(ob, uv)
        if vcor is not None:  # cor por vértice (patine da pedra), multiplicada pela textura
            co = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", co)
            cv = vcor(co.reshape(-1, 3))
            at = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
            at.data.foreach_set("color", np.concatenate([cv, np.ones((len(cv), 1))], 1).astype(np.float32).ravel())
        return ob


# ---------------------------------------------------------------- materiais e texturas


def textura_cantaria_torre(n=1024, metros=6.0, semente=1300, fiada=(0.30, 0.48), comp=(0.55, 1.6), liquen=0.80, tinta=(1.0, 1.0, 1.0), sat=1.0):
    """Cantaria de granito da torre (6 m por repetição), medida nas fotografias: aparelho em fiadas
    horizontais de 0,30 a 0,48 m (média 0,38 m, pela periodicidade das juntas na fotografia da face sul),
    silhares de 0,55 a 1,6 m, bem esquadriados, com juntas finas e as arestas gastas.
    Granito cinzento do Minho, de grão médio: a cor de fundo é um cinzento ligeiramente quente (mediana
    149/137/117 nas fotografias ao sol, que inclui as manchas de óxido); a diferença entre silhares é pequena
    (cinzento mais claro ou mais escuro, alguns tingidos de ocre pelo óxido de ferro, raros rosados) e o
    grão vê-se de perto: pintas escuras de biotite e claras de feldspato. Escorrências verticais escuras e
    líquenes claros. Devolve a cor e o relevo."""
    r = np.random.default_rng(semente)
    m_px = n / metros
    paleta = np.array([
        (0.585, 0.555, 0.505),  # cinzento do granito, quente (a maioria)
        (0.645, 0.615, 0.560),  # cinzento claro
        (0.480, 0.460, 0.425),  # cinzento escuro, gasto e sujo
        (0.610, 0.555, 0.470),  # tingido de ocre (óxido de ferro)
        (0.570, 0.500, 0.415),  # ocre-acastanhado
        (0.600, 0.540, 0.500),  # rosado ténue
    ])
    prob = np.array([0.42, 0.16, 0.18, 0.15, 0.05, 0.04])
    cel = np.zeros((n, n), int)
    cores = []
    y = 0.0
    k = 0
    while y < n - 1:
        hf = r.uniform(*fiada) * m_px
        if y + hf > n - 0.26 * m_px:
            hf = n - y
        y0, y1 = int(round(y)), int(round(y + hf))
        x = r.uniform(0, 1.0) * m_px
        x_ini = x
        while x < x_ini + n:
            wf = r.uniform(*comp) * m_px
            if r.random() < 0.08:
                wf = r.uniform(0.35, 0.5) * m_px
            xs = (np.arange(int(round(x)), int(round(x + wf)))) % n
            cel[y0:y1, xs] = k
            cores.append(paleta[r.choice(len(paleta), p=prob)] * r.uniform(0.85, 1.12))
            k += 1
            x += wf
        y += hf
    cores = np.array(cores)
    yy, xx = np.mgrid[0:n, 0:n]
    wx = ((fbm(xx, yy, 0.2 * m_px, semente + 3) - 0.5) * 0.04 * m_px).astype(int)
    wy = ((fbm(xx, yy, 0.2 * m_px, semente + 4) - 0.5) * 0.03 * m_px).astype(int)
    celw = cel[(yy + wy) % n, (xx + wx) % n]
    tex = cores[celw]
    borda = np.zeros((n, n), bool)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        borda |= celw != np.roll(np.roll(celw, dy, 0), dx, 1)
    dist = ndi.distance_transform_edt(~borda) / m_px  # metros até à junta
    junta = dist < 0.005
    gasto = np.clip(dist / 0.04, 0, 1)  # arestas arredondadas, gastas
    alt = np.sqrt(gasto) * (~junta)
    tex = tex * (0.88 + 0.12 * alt[..., None])
    # juntas: argamassa cinzenta, pouco contrastada (no granito as juntas quase não se notam ao longe)
    tex = np.where(junta[..., None], tex * 0.62 + np.array([0.40, 0.39, 0.37]) * 0.38, tex)
    # manchas suaves dentro de cada silhar
    tex = tex * (0.92 + 0.16 * fbm(xx, yy, 0.30 * m_px, semente + 5))[..., None]
    # grão do granito: pintas escuras (biotite) e claras (feldspato, quartzo), de 1 a 2 píxeis (6 a 12 mm)
    g1 = ndi.gaussian_filter(r.random((n, n)), 0.6, mode="wrap")
    g1 = (g1 - g1.mean()) / g1.std()
    g2 = r.random((n, n))
    tex = tex * (1 + 0.05 * g1[..., None])
    tex = np.where((g2 < 0.045)[..., None], tex * 0.62, tex)
    tex = np.where((g2 > 0.93)[..., None], tex * 0.80 + 0.17, tex)
    # óxido: manchas ocre que passam de um silhar a outro
    ox = np.clip((fbm(xx, yy, 0.6 * m_px, semente + 8) - 0.58) * 3.0, 0, 1)[..., None]
    tex = tex * (1 - 0.30 * ox) + np.array([0.60, 0.50, 0.38]) * 0.30 * ox
    # escorrências verticais escuras (água da chuva), esticadas na vertical
    esc = fbm(xx * 6.0, yy * 0.25, 0.9 * m_px, semente + 9)
    esc = np.clip((esc - 0.55) * 2.2, 0, 1)[..., None]
    tex = tex * (1 - 0.20 * esc)
    # líquenes claros, de vez em quando
    liq = fbm(xx, yy, 0.25 * m_px, semente + 6)
    tex = np.where((liq > liquen)[..., None], tex * 0.60 + np.array([0.78, 0.78, 0.73]) * 0.40, tex)
    # saturação: o visor (three.js, sem a transformação de cor do Cycles) mostra as cores tal como estão na
    # textura; o granito da torre visto ao natural é cinzento, com o tom quente só nas manchas de óxido
    lum = (tex @ np.array([0.30, 0.59, 0.11]))[..., None]
    tex = lum + sat * (tex - lum)
    return np.clip(tex * np.array(tinta), 0, 1), ndi.gaussian_filter(alt, 0.8) + 0.05 * g1


def textura_vitral(n=512, metros=2.0):
    """Vidraça de chumbo em losangos (janelas geminadas da face sul, fotografias)."""
    yy, xx = np.mgrid[0:n, 0:n] / n * metros
    p = 0.11  # losangos de c. 8 × 8 cm (fotografias), nos UV de 2 m
    a = np.abs(((xx + yy) / p) % 1 - 0.5)
    b = np.abs(((xx - yy) / p) % 1 - 0.5)
    chumbo = (a > 0.44) | (b > 0.44)
    # volta 2 (revisão 1, G02): vidro claro esverdeado (#9fb0aa) com os chumbos brancos (#e8e8e0), como nas fotos 01 e 24; até à
    # volta 1 era azul-escuro e lia-se como um buraco
    vidro = np.array([0.62, 0.69, 0.67]) * (0.88 + 0.24 * fbm(xx * 40, yy * 40, 1.0, 5))[..., None]
    return np.where(chumbo[..., None], np.array([0.91, 0.91, 0.88]), vidro).clip(0, 1)


def textura_cubos(n=1024, metros=8.0, semente=91):
    """Calçada de cubos de granito da praça (cubos de c. 10 cm, juntas de areia) e faixas de lajes."""
    r = np.random.default_rng(semente)
    m_px = n / metros
    yy, xx = np.mgrid[0:n, 0:n]
    c = 0.105 * m_px
    gi = (xx // c).astype(int) + 1000 * ((yy + (xx // (3 * c)).astype(int) % 2 * c * 0.5) // c).astype(int)
    tom = r.uniform(0.85, 1.12, gi.max() + 1)[gi]
    fx, fy = (xx % c) / c, ((yy + (xx // (3 * c)).astype(int) % 2 * c * 0.5) % c) / c
    junta = (fx < 0.12) | (fy < 0.12)
    base = np.array([0.60, 0.58, 0.55])
    tex = base * tom[..., None] * (0.9 + 0.2 * fbm(xx, yy, 1.5 * m_px, semente + 1))[..., None]
    tex = np.where(junta[..., None], np.array([0.40, 0.38, 0.35]), tex)
    return np.clip(tex, 0, 1), (~junta).astype(float)


def ruido_ciclico(n, g, semente):
    """Ruído de valor periódico (n px, grelha g x g, g divide n): a textura repete-se sem costura (de Guimarães)."""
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


# volta 4: a textura_telha local (cópia da de Guimarães) passou a ser a do kit (kit.telhas.textura_telha_canudo, igual)
textura_telha = textura_telha_canudo


# ---------------------------------------------------------------- cena

RAIZ_OB = bpy.data.objects.new("Torre_Menagem_Braga", None)
bpy.context.scene.collection.objects.link(RAIZ_OB)
RAIZ_OB["origem_lat"], RAIZ_OB["origem_lon"] = CFG["origem"]["lat"], CFG["origem"]["lon"]
RAIZ_OB["variante"] = CFG["variante"]
RAIZ_OB["versao"] = CFG["versao"]
GRUPOS = {}
for g in ["Terreno", "Torre", "Envolvente", "Vegetacao"]:
    e = bpy.data.objects.new(g + "_grupo", None)
    bpy.context.scene.collection.objects.link(e)
    e.parent = RAIZ_OB
    GRUPOS[g] = e

# Granito (acabamento da volta 1 de 0.7, 7 dez. 2026): silhares desenhados um a um (kit.silhares, com o grão da foto rock_01 da
# Poly Haven, CC0). Cada imagem cobre TEXM = 6,8 m (2048 px, 3,3 mm/px): o perímetro da torre (40,8 m) tem 6 repetições
# exatas, e as UV correm à volta da torre sem costura nos cunhais (uv_torre). Até à 0.6 a imagem cobria 4 m e via-se a
# repetição em faixas (G11 pede ≥ 4 m; o castillos usa 6–8 m). Fiadas de 0,28–0,40 m no alto e 0,34–0,44 m no terço de baixo
# (G11: mais altas em baixo), silhares de 0,5–1,3 m, juntas finas e escuras de c. 1,5 cm (M01).
# Cor medida na vitrina com a luz do visor (M01 alvo #c4b69a: granito cinzento de grão médio, quente nas manchas de óxido;
# não castanho, não rosado). A paleta por silhar só varia o claro/escuro e um pouco de ocre de óxido (nada de rosados).
def _meia(alt):
    """Relevo a metade da resolução (média 2 × 2): os mapas de normais de grão fino pesam no GLB mais do que a cor."""
    return alt.reshape(alt.shape[0] // 2, 2, alt.shape[1] // 2, 2).mean((1, 3))


TEXM = 6.8
# Peso do GLB (acabamento da volta 1): com tudo a 2048 px o braga.glb tinha 6,4 MB. Ficam a 2048 px só a cantaria do alto (a que se
# vê de perto nas vistas do coroamento); a de baixo a 1536 px (4,4 mm/px), mísulas, capas dos merlões e cantaria lisa a 512 px
# (peças pequenas, 6,6 mm/px), o chão a 1024 px por 6 m, e os relevos a metade da resolução da cor.
COR_T = (0.83, 0.765, 0.635)      # cor média da pedra (sRGB, antes da luz do visor); afinada na vitrina (laminas/cores.json)
COR_E = (0.75, 0.705, 0.585)      # escada: granito mais claro e limpo (M02)
PAL_BRAGA = [((1.0, 1.0, 1.0), 0.58), ((0.91, 0.91, 0.91), 0.15), ((1.06, 1.06, 1.06), 0.15), ((1.03, 0.99, 0.91), 0.12)]
_kw = dict(paleta=PAL_BRAGA, junta_m=0.011, junta_cor=(0.44, 0.42, 0.38), gasto_m=0.015, liquen_cor=(0.74, 0.66, 0.42))
TEX_T, ALT_T = textura_silhares(n=2048, metros=TEXM, fiada=(0.28, 0.40), comp=(0.5, 1.3), cor=COR_T, desvio=0.075, liquen=0.05,
                                oxido=0.07, escorrencias=0.45, semente=31, **_kw)
material("cantaria", (1, 1, 1), 0.9, imagem("cantaria", TEX_T), normal=imagem("cantaria_normal", normais(_meia(ALT_T), 2.4)),
         forca=0.8, vcor=True)
TEX_TB, ALT_TB = textura_silhares(n=1536, metros=TEXM, fiada=(0.34, 0.44), comp=(0.6, 1.3), cor=COR_T, desvio=0.08, liquen=0.04,
                                  oxido=0.05, escorrencias=0.30, semente=41, **_kw)
material("cantaria_baixa", (1, 1, 1), 0.9, imagem("cantaria_baixa", TEX_TB), normal=imagem("cantaria_baixa_normal", normais(_meia(ALT_TB), 2.4)),
         forca=0.8, vcor=True)
# mísulas e merlões: a mesma pedra, com mais líquen amarelo e óxido (L08, fotos 19 e 02); imagem de 3,4 m (escala 2)
TEX_M, ALT_M = textura_silhares(n=512, metros=TEXM / 2, fiada=(0.28, 0.36), comp=(0.4, 0.8), cor=COR_T, desvio=0.09, liquen=0.12,
                                oxido=0.14, escorrencias=0.2, semente=51, **_kw)
material("misula", (1, 1, 1), 0.9, imagem("misula", TEX_M), normal=imagem("misula_normal", normais(ALT_M, 2.0)), forca=0.8,
         escala=2.0, vcor=True)
TEX_C, ALT_C = textura_silhares(n=512, metros=TEXM / 2, fiada=(0.30, 0.40), comp=(0.5, 0.9), cor=COR_T, desvio=0.10, liquen=0.16,
                                oxido=0.10, escorrencias=0.35, semente=61, **_kw)
material("capa_merlao", (1, 1, 1), 0.9, imagem("capa_merlao", TEX_C), normal=imagem("capa_merlao_normal", normais(ALT_C, 2.0)),
         forca=0.8, escala=2.0, vcor=True)
# a escada (obra de 1956): silhares maiores (fiadas de c. 0,5 m), granito mais claro, juntas claras de 1 cm (M02)
TEX_E, ALT_E = textura_silhares(n=1024, metros=TEXM / 2, fiada=(0.45, 0.55), comp=(0.8, 1.5), cor=COR_E, desvio=0.08,
                                paleta=PAL_BRAGA, junta_m=0.010, junta_cor=(0.52, 0.50, 0.46), gasto_m=0.015, liquen=0.06,
                                liquen_cor=(0.74, 0.66, 0.42), semente=32)
material("cantaria_escada", (1, 1, 1), 0.9, imagem("cantaria_escada", TEX_E), normal=imagem("cantaria_escada_normal", normais(ALT_E, 3.4)),
         forca=0.8, escala=2.0, vcor=True)
# cantaria lisa (aduelas, ombreiras, peitoris, pedras das seteiras, escudo): peças maiores, mais claras
TEX_L, ALT_L = textura_silhares(n=512, metros=TEXM / 2, fiada=(0.30, 0.42), comp=(0.35, 0.6), cor=tuple(c * 1.04 for c in COR_T),
                                desvio=0.06, paleta=PAL_BRAGA, junta_m=0.008, junta_cor=(0.36, 0.34, 0.31), gasto_m=0.012,
                                liquen=0.04, liquen_cor=(0.74, 0.66, 0.42), semente=71)
material("cantaria_lisa", (1, 1, 1), 0.85, imagem("cantaria_lisa", TEX_L), normal=imagem("cantaria_lisa_normal", normais(ALT_L, 1.7)),
         forca=0.6, escala=2.0, vcor=True)
material("sombra", (0.07, 0.065, 0.06), 1.0)
# escudo da ENE (volta 2, G03): bordadura e quinas em granito claro e limpo, campo rebaixado escuro (sujo e na sombra), para se
# ler a forma do escudo de longe (V05) como na foto de 1906 e no alçado do poster
material("escudo_bordo", (0.86, 0.83, 0.75), 0.8)
material("escudo_campo", (0.36, 0.34, 0.31), 0.9)
material("vitral", (1, 1, 1), 0.3, imagem("vitral", textura_vitral()))
material("madeira", (0.24, 0.16, 0.10), 0.8)
material("madeira_azul", (0.16, 0.24, 0.42), 0.6)
material("ferro_verde", (0.25, 0.37, 0.33), 0.5)  # grade e caixilho da janela norte (#3f5f55)
material("ferro", (0.13, 0.13, 0.14), 0.45)
# volta 3: as águas do telhado ficam por baixo da casca de telha de canudo (telhas()); só se vê a cor de fundo nas frestas
material("telha", (0.42, 0.26, 0.21), 0.9)
material("granito_padrao", (0.66, 0.65, 0.61), 0.8)
# casas vizinhas: um só cinzento claro, sem cor nem textura, para o destaque ficar todo na torre
material("cinza_viz", (0.74, 0.74, 0.74), 0.9)
material("base", (0.33, 0.26, 0.20), 0.95)
material("arvore", (1, 1, 1), 0.9, None, vcor=True)

MEDIDAS = {}

# Torre da Lapa (volta 3): um material por parte, com a cor medida nas fotos (M05 a M07) e afinada na vitrina. Imagens de
# LTEX = 4 m (a torre tem 4,6 m de lado: no máximo uma repetição por face).
LTEX = 4.0
# volta 3, acabamento: cores afinadas na vitrina (medidas na V16/V14 com a luz do visor); o granito fica c. 20 de L* abaixo do
# reboco, que está no teto da vitrina (G24)
COR_LG = (0.615, 0.56, 0.445)      # granito do andar dos sinos, cornijas e balaustrada (M06 #b8ad96)
COR_LB = (0.545, 0.465, 0.345)      # embasamento medieval (M07 #8f7f66: mais escuro e quente)
_kwl = dict(paleta=PAL_BRAGA, gasto_m=0.012, liquen_cor=(0.72, 0.70, 0.50))
TEX_LG, ALT_LG = textura_silhares(n=512, metros=LTEX, fiada=(0.28, 0.34), comp=(0.45, 0.75), cor=COR_LG, desvio=0.06,
                                  junta_m=0.008, junta_cor=(0.36, 0.35, 0.32), liquen=0.10, oxido=0.04, escorrencias=0.35,
                                  semente=81, **_kwl)
material("lapa_granito", (1, 1, 1), 0.9, imagem("lapa_granito", TEX_LG), normal=imagem("lapa_granito_normal", normais(_meia(ALT_LG), 2.0)),
         forca=0.7)
# volta 3 (ponto de controlo): fiadas quase direitas como nas fotos 01, 05 e 10 (alvenaria de silhares médios e grandes, não
# "opus incertum"); juntas largas mas de argamassa clara, sem o contorno preto que desenhava pedras soltas
TEX_LB, ALT_LB = textura_silhares(n=512, metros=LTEX, fiada=(0.32, 0.55), comp=(0.55, 1.20), cor=COR_LB, desvio=0.12,
                                  junta_m=0.020, junta_cor=(0.42, 0.39, 0.34), liquen=0.22, oxido=0.06, escorrencias=0.30,
                                  irregular=0.15, semente=83, **_kwl)
material("lapa_base", (1, 1, 1), 0.92, imagem("lapa_base", TEX_LB), normal=imagem("lapa_base_normal", normais(_meia(ALT_LB), 3.0)),
         forca=0.9)


def textura_reboco(n=512, metros=LTEX, cor=(1.0, 1.0, 0.985), semente=85):
    """Reboco branco liso, meio sujo: manchas largas muito suaves e escorrências verticais cinzentas (M05, L14)."""
    rr = np.random.default_rng(semente)
    yy, xx = np.mgrid[0:n, 0:n] / n
    g1 = fbm_ciclico(n, 4, semente)
    g2 = fbm_ciclico(n, 32, semente + 1)
    faixa = np.clip((ruido_ciclico(n, 24, semente + 2).T - 0.66) / 0.14, 0, 1)   # colunas de escorrência (v sobe)
    esc = faixa * (0.4 + 0.6 * fbm_ciclico(n, 16, semente + 3)) * 0.10
    f = (0.985 + 0.03 * g1) * (0.99 + 0.02 * g2) - 0.7 * esc   # o mais branco que a vitrina dá (teto c. #cac9c8)
    f = f * (0.99 + 0.02 * rr.random((n, n)))
    tex = np.array(cor)[None, None] * f[..., None]
    return np.clip(tex, 0, 1)


material("lapa_reboco", (1, 1, 1), 0.85, imagem("lapa_reboco", textura_reboco()))
material("lapa_sino", (0.20, 0.17, 0.12), 0.45)
material("lapa_vermelho", (0.36, 0.10, 0.08), 0.85)   # vermelho escuro e baço do fundo da sineira (fotos 01, 07)


# Telhas do telhado de quatro águas (volta 3, G25, G26, L15): a forma do telhado não muda (beiral 214,6, cume 216,15); por cima
# das quatro águas uma casca de telha de canudo com relevo real (ondas de 0,2 m de passo, 0,012 a 0,06 m acima da água, ao longo
# da maior pendente), com a textura da telha de Guimarães 0.13 (textura_telha: cobertor e canal, fiadas de 0,43 m, tom por telha)
# alinhada com as ondas (u ao longo do beiral, v a subir a pendente, 3 m por imagem); no beiral a onda fecha num rebordo (beirado);
# cume e espigões com telhas de cumeeira em meia cana (cumeeira() de Guimarães), de outro tom.
TEL_P = 0.20            # passo dos canudos (M08: 0,18-0,22 m)
TEL_H = (0.012, 0.060)  # altura da casca acima da água: canal e cobertor (G25: relevo até 0,06 m)
BEIR_D = 0.20           # volta 4 (L15): a fiada de baixo do beirado duplo fica à vista 0,20 m
BEIR_F = 0.40           # e com a onda a 40 % (a fiada de cima, com o bico, fica 1 a 3,5 cm mais alta)
COR_TELHA = (0.96, 0.635, 0.56)   # volta 3: medido #aa8b80 na V17 com (0.80, 0.585, 0.53); alvo #bd9285
COR_CUME = (0.72, 0.50, 0.44)
TEX_TEL, ALT_TEL = textura_telha(COR_TELHA, n=1024, canais=15, fiadas=7, semente=17, liquen=0.04, sujidade=0.30)  # líquen 0,04: menos telhas brancas (L15)
material("telha_canudo", (1, 1, 1), 0.85, imagem("telha_canudo", TEX_TEL), normal=imagem("telha_canudo_normal", normais(_meia(ALT_TEL), 2.0)),
         forca=0.6)
TEX_TCU, _ = textura_telha(COR_CUME, n=256, canais=3, fiadas=7, semente=19, liquen=0.12, sujidade=0.35)
material("telha_cume", (1, 1, 1), 0.85, imagem("telha_cume", TEX_TCU))


def telhas(ri, rv, z0, z1):
    """Casca de telha de canudo e cumeeiras sobre o telhado de quatro águas (objeto próprio, com UV na pendente)."""
    V, Fc, U, Mi, NL = [], [], [], [], []

    def add(pts, uvs, mat, nrm=None):
        b = len(V)
        V.extend(tuple(map(float, p)) for p in pts)
        Fc.append(list(range(b, b + len(pts))))
        U.extend(uvs)
        Mi.append(mat)
        if nrm is None:  # normal da face
            pp = np.array(pts, float)
            nf = unit(np.cross(pp[1] - pp[0], pp[-1] - pp[0]))
            nrm = [nf] * len(pts)
        NL.extend(tuple(map(float, x)) for x in nrm)

    tg = (z1 - z0) / rv
    cs = math.cos(math.atan(tg))
    cantos = [(-ri, -rv), (ri, -rv), (ri, rv), (-ri, rv)]
    for k in range(4):
        a2, b2 = np.array(cantos[k]), np.array(cantos[(k + 1) % 4])
        L = float(np.linalg.norm(b2 - a2))
        e = (b2 - a2) / L
        ni = np.array([-e[1], e[0]])                      # para dentro (os cantos vão no sentido anti-horário)
        e3 = np.array([*(EU * e[0] + EV * e[1]), 0.0])
        g3 = np.array([*(EU * ni[0] + EV * ni[1]), tg])
        N = unit(np.cross(e3, g3))
        if N[2] < 0:
            N = -N
        ns = int(round(L / TEL_P)) * 8
        ss = np.linspace(0, L, ns + 1)
        rm = np.minimum(np.minimum(ss, L - ss), rv)
        h = TEL_H[0] + (TEL_H[1] - TEL_H[0]) * (0.5 + 0.5 * np.cos(2 * math.pi * ss / TEL_P))
        dh = -(TEL_H[1] - TEL_H[0]) * 0.5 * (2 * math.pi / TEL_P) * np.sin(2 * math.pi * ss / TEL_P)
        gd = unit(g3)
        nv = [unit(np.cross(e3 + dh[j] * N, gd)) for j in range(ns + 1)]
        nv = [x if x @ N > 0 else -x for x in nv]

        def Q(s, r, hh):
            p = W(*(a2 + e * s + ni * r))
            return np.array([p[0], p[1], z0 + r * tg]) + N * hh

        def tira(i, r0a, r0b, r1a, r1b, fh):
            """Faixa da casca entre r0 e r1 (por extremo do troço i), com a onda a fh × h."""
            sa, sb = ss[i], ss[i + 1]
            pa0, pb0 = Q(sa, r0a, h[i] * fh), Q(sb, r0b, h[i + 1] * fh)
            pa1, pb1 = Q(sa, r1a, h[i] * fh), Q(sb, r1b, h[i + 1] * fh)
            ua, ub = sa / 3.0, sb / 3.0
            v0a, v0b, v1a, v1b = r0a / cs / 3.0, r0b / cs / 3.0, r1a / cs / 3.0, r1b / cs / 3.0
            na, nb = nv[i], nv[i + 1]
            da, db = r1a - r0a, r1b - r0b
            if da < 1e-6 and db < 1e-6:
                return
            if da < 1e-6:
                add([pa0, pb0, pb1], [(ua, v0a), (ub, v0b), (ub, v1b)], 0, [na, nb, nb])
            elif db < 1e-6:
                add([pa0, pb0, pa1], [(ua, v0a), (ub, v0b), (ua, v1a)], 0, [na, nb, na])
            else:
                add([pa0, pb0, pb1, pa1], [(ua, v0a), (ub, v0b), (ub, v1b), (ua, v1a)], 0, [na, nb, nb, na])

        # volta 4 (L15, revisão 3 n.º 2): beirado de telha dupla. A primeira fiada (a de baixo) fica à vista nos primeiros
        # BEIR_D m, rebaixada (onda a 55 %); a segunda fiada começa BEIR_D m acima, com o seu bico (rebordo) à frente. O beiral
        # encosta ao parapeito, por isso a fiada dupla sobe a pendente em vez de sair para fora; o relevo não passa de 0,06 m (G25).
        for i in range(ns):
            sa, sb = ss[i], ss[i + 1]
            ra, rb = min(BEIR_D, rm[i]), min(BEIR_D, rm[i + 1])
            tira(i, 0.0, 0.0, ra, rb, BEIR_F)
            tira(i, ra, rb, rm[i], rm[i + 1], 1.0)
            ua, ub = sa / 3.0, sb / 3.0
            pa0, pb0 = Q(sa, 0, h[i] * BEIR_F), Q(sb, 0, h[i + 1] * BEIR_F)
            # rebordo da fiada de baixo: a onda vista de frente, até 4 cm abaixo da água
            add([pa0 - N * (h[i] * BEIR_F + 0.04), pb0 - N * (h[i + 1] * BEIR_F + 0.04), pb0, pa0],
                [(ua, -0.02), (ub, -0.02), (ub, 0), (ua, 0)], 0)
            # bico da fiada de cima, de pé sobre a de baixo (só onde a faixa de baixo tem a largura toda)
            if ra >= BEIR_D - 1e-6 and rb >= BEIR_D - 1e-6:
                qa0, qb0 = Q(sa, BEIR_D, h[i] * BEIR_F), Q(sb, BEIR_D, h[i + 1] * BEIR_F)
                qa1, qb1 = Q(sa, BEIR_D, h[i]), Q(sb, BEIR_D, h[i + 1])
                vq = BEIR_D / cs / 3.0
                add([qa0, qb0, qb1, qa1], [(ua, vq - 0.015), (ub, vq - 0.015), (ub, vq), (ua, vq)], 0)

    def cume(a, b, r=0.15):
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = b - a
        L = np.linalg.norm(d)
        d /= L
        up = np.array([0.0, 0.0, 1.0]) - d * d[2]
        up /= np.linalg.norm(up)
        lado = np.cross(d, up)
        ths = np.linspace(0, math.pi, 7)
        prof = [lado * r * math.cos(t) + up * (r * 0.70 * math.sin(t) + 0.035) for t in ths]
        for i in range(len(ths) - 1):
            u0, u1 = i / 6, (i + 1) / 6
            n0 = unit(lado * math.cos(ths[i]) + up * math.sin(ths[i]))
            n1 = unit(lado * math.cos(ths[i + 1]) + up * math.sin(ths[i + 1]))
            add([a + prof[i], b + prof[i], b + prof[i + 1], a + prof[i + 1]], [(u0, 0), (u0, L / 3), (u1, L / 3), (u1, 0)], 1,
                [n0, n0, n1, n1])
        for p_, sg in ((a, -1), (b, 1)):  # topos da meia cana
            pts = [p_ + q for q in prof] + [p_ + up * 0.035]
            add(pts if sg > 0 else pts[::-1], [(0.5 + 0.5 * math.cos(t), 0.5 * math.sin(t)) for t in ths] + [(0.5, 0)], 1)

    c = ri - rv
    K0, K1 = np.array([*W(-c, 0), z1]), np.array([*W(c, 0), z1])
    cume(K0, K1)
    for (u_, v_), K in (((-ri, -rv), K0), ((-ri, rv), K0), ((ri, -rv), K1), ((ri, rv), K1)):
        cume(np.array([*W(u_, v_), z0]), K)
    me = bpy.data.meshes.new("telhado")
    me.from_pydata(V, [], Fc)
    me.update()
    for nm in ("telha_canudo", "telha_cume"):
        me.materials.append(MATS[nm])
    me.polygons.foreach_set("material_index", Mi)
    uvl = me.uv_layers.new(name="UVMap")
    uvl.data.foreach_set("uv", np.array(U, np.float32).ravel())
    me.shade_smooth()
    me.normals_split_custom_set(NL)
    ob = bpy.data.objects.new("telhado", me)
    bpy.context.scene.collection.objects.link(ob)
    ob["elemento"] = "torre"
    ob.parent = GRUPOS["Torre"]
    MEDIDAS["telhado"] = {"faces": len(Fc), "passo_canudo": TEL_P, "relevo_max": TEL_H[1]}
    return ob




def patine(co):
    """Cor por vértice da cantaria (multiplica a textura). Acabamento da volta 1: o pé da torre mais escuro e com limos
    esverdeados (fotos 24, 25 e 26; L03), até c. 1,5 m, com transição até aos 5 m; a 0.6 escurecia 50 % até aos 6 m e a face
    SSE ao sol (foto 01) não é assim. Na face SSE: a mancha vertical clara de escorrência ao centro do pano e a mancha escura por
    baixo da gárgula (L01, fotos 01, 17 e 12), sobre os cortes verticais que a parede() deixa (CORTES_SSE)."""
    z = co[:, 2]
    h = z - CHAO
    # volta 2 (L03): a patine sobe até aos 6 m e é mais forte; na face NNO (sombra, foto 25: #4a4740 a 3 m) ainda mais escura
    baixo = np.clip((6.0 - h) / 4.8, 0, 1)[:, None] ** 0.8
    u0 = co[:, 0] * EU[0] + co[:, 1] * EU[1]
    v0 = co[:, 0] * EV[0] + co[:, 1] * EV[1]
    nno = (v0 > B - 0.05) & (np.abs(u0) < A + 0.05)
    forca = np.where(nno, 1.55, 1.0)[:, None]
    cor = 1 - baixo * forca * np.array([0.22, 0.19, 0.23])   # mais escuro e um pouco verde (limos)
    pe = np.clip(1 - h / 1.2, 0, 1)[:, None] * np.array([0.10, 0.07, 0.12])
    cor = cor * (1 - pe)
    # manchas da face SSE (v = -B)
    u = co[:, 0] * EU[0] + co[:, 1] * EU[1]
    v = co[:, 0] * EV[0] + co[:, 1] * EV[1]
    sse = np.abs(v + B) < 0.03
    s = -u
    # volta 2 (L01): faixa clara de c. 0,8 m ao centro do pano, do parapeito até perto do soco (fotos 01, 17, 12)
    clara = np.clip(1.6 * (1 - np.abs(s - 0.05) / 0.45), 0, 1) * np.clip((z - 193.0) / 2.5, 0, 1) * np.clip((Z_AMEIA - 0.6 - z) / 1.0, 0, 1)
    escura = np.clip(1 - np.abs(s - GARGULAS["SSE"]) / 0.30, 0, 1) * np.clip((z - (Z_AMEIA - 4.5)) / 2.0, 0, 1) * (z < Z_AMEIA - 0.3)
    cor = cor * np.where(sse, 1 + 0.30 * clara - 0.25 * escura, 1.0)[:, None]
    return np.clip(cor, 0, 1.2)


def patine_escada(co):
    """A escada (1956) é mais clara e limpa do que a torre: só o pé um pouco mais escuro."""
    h = co[:, 2] - CHAO
    pe = np.clip(1 - h / 0.8, 0, 1)[:, None] * np.array([0.10, 0.08, 0.12])
    return np.clip(1 - pe, 0, 1)


# cortes verticais na face SSE (em s) para as manchas da patine
CORTES_SSE = [-1.12, -0.90, -0.60, -0.40, -0.20, 0.05, 0.30, 0.50]


def uv_torre(ob):
    """UV da cantaria em metros / TEXM: nas faces verticais alinhadas com a torre, a coordenada horizontal corre à volta da
    torre (perímetro), por isso a textura não tem costura nos cunhais (G11) e cada face continua a da vizinha; nas faces
    horizontais, a planta no referencial da torre; nas outras (arcos, mísulas redondas), a projeção do kit."""
    me = ob.data
    uv_mundo(ob, TEXM)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    vi = np.empty(len(me.loops), int)
    me.loops.foreach_get("vertex_index", vi)
    nrm = np.empty(len(me.polygons) * 3)
    me.polygons.foreach_get("normal", nrm)
    nrm = nrm.reshape(-1, 3)
    lt = np.empty(len(me.polygons), int)
    me.polygons.foreach_get("loop_total", lt)
    n = nrm[np.repeat(np.arange(len(me.polygons)), lt)]
    p = co[vi]
    uvd = np.empty(len(me.loops) * 2, np.float32)
    me.uv_layers.active.data.foreach_get("uv", uvd)
    uvd = uvd.reshape(-1, 2)
    pu = p[:, 0] * EU[0] + p[:, 1] * EU[1]
    pv = p[:, 0] * EV[0] + p[:, 1] * EV[1]
    nu = n[:, 0] * EU[0] + n[:, 1] * EU[1]
    nv = n[:, 0] * EV[0] + n[:, 1] * EV[1]
    vert = np.abs(n[:, 2]) < 0.3
    per = np.full(len(p), np.nan)
    per = np.where(vert & (nv < -0.95), pu + A, per)                       # SSE, para nascente
    per = np.where(vert & (nu > 0.95), 2 * A + (pv + B), per)              # ENE, para norte
    per = np.where(vert & (nv > 0.95), 2 * A + 2 * B + (A - pu), per)      # NNO, para poente
    per = np.where(vert & (nu < -0.95), 4 * A + 2 * B + (B - pv), per)     # OSO, para sul
    ok = ~np.isnan(per)
    uvd[ok, 0] = per[ok] / TEXM
    uvd[ok, 1] = p[ok, 2] / TEXM
    hz = np.abs(n[:, 2]) > 0.7
    uvd[hz, 0] = pu[hz] / TEXM
    uvd[hz, 1] = pv[hz] / TEXM
    me.uv_layers.active.data.foreach_set("uv", uvd.ravel())


def cantaria_baixa(ob, z_lim=199.4):
    """As faces de cantaria cujo centro fica abaixo de z_lim passam à cantaria de fiadas mais altas (G11)."""
    me = ob.data
    nomes = [m_.name for m_ in me.materials]
    if "cantaria" not in nomes or "cantaria_baixa" not in nomes:
        return
    ic, ib = nomes.index("cantaria"), nomes.index("cantaria_baixa")
    for pg in me.polygons:
        if pg.material_index == ic and pg.center[2] < z_lim:
            pg.material_index = ib


# ---------------------------------------------------------------- faces da torre

class Face:
    """Uma face da torre: n = normal para fora (em uv), t = eixo ao longo da face, da esquerda para a direita
    de quem está à frente dela; meia = meia largura da face; off = distância do centro à face."""

    def __init__(self, nome, n, off, meia):
        self.nome = nome
        self.n = np.array(n, float)
        self.t = np.array([self.n[1], -self.n[0]])  # -n × z
        self.off = off
        self.meia = meia

    def p(self, s, d, z):
        """Ponto da face: s ao longo da face, d para fora (negativo = para dentro da parede)."""
        uv = self.n * (self.off + d) + self.t * s
        q = W(*uv)
        return (q[0], q[1], z)

    def xy(self, s, d):
        uv = self.n * (self.off + d) + self.t * s
        return W(*uv)


FACES = {
    "ENE": Face("ENE", (1, 0), A, B),
    "NNO": Face("NNO", (0, 1), B, A),
    "OSO": Face("OSO", (-1, 0), A, B),
    "SSE": Face("SSE", (0, -1), B, A),
}


def parede(m, f, s0, s1, z0, z1, vaos, mat=0, passo_z=1.5, cortes=()):
    """Plano da face entre s0..s1 e z0..z1, com vãos retangulares ou em arco abertos.
    vaos: lista de (sa, sb, za, zb, arco) — arco=True: o topo zb é o fecho do arco de volta perfeita."""
    ss = sorted({s0, s1, *[v_[0] for v_ in vaos], *[v_[1] for v_ in vaos], *cortes})
    ss = [s for s in ss if s0 <= s <= s1]
    for a, b in zip(ss[:-1], ss[1:]):
        sm = (a + b) / 2
        cort = sorted([(v_[2], v_[3]) for v_ in vaos if v_[0] <= sm <= v_[1]])
        zs = [z0]
        for za, zb in cort:
            zs += [za, zb]
        zs.append(z1)
        for za, zb in zip(zs[0::2], zs[1::2]):
            if zb - za < 1e-4:
                continue
            nz = max(1, int(math.ceil((zb - za) / passo_z)))
            for i in range(nz):
                quad(m, f, a, b, za + (zb - za) * i / nz, za + (zb - za) * (i + 1) / nz, mat=mat)
    # tímpanos dos vãos em arco: entre o arco e os cantos do retângulo
    for sa, sb, za, zb, arco in vaos:
        if arco == "tri":  # vão triangular: os dois cantos de cima do retângulo ficam à face
            sc = (sa + sb) / 2
            m.face([f.p(sa, 0, za), f.p(sc, 0, zb), f.p(sa, 0, zb)], mat)
            m.face([f.p(sb, 0, za), f.p(sb, 0, zb), f.p(sc, 0, zb)], mat)
            continue
        if arco is not True:
            continue
        r = (sb - sa) / 2
        zc = zb - r
        pts = arco_pts((sa + sb) / 2, zc, r, 12)
        meio = len(pts) // 2
        # metade direita (do arranque ao fecho) com o canto de cima à direita; idem à esquerda
        m.face([f.p(s, 0, z) for s, z in pts[:meio + 1]] + [f.p(sb, 0, zb)], mat)
        m.face([f.p(s, 0, z) for s, z in pts[meio:]] + [f.p(sa, 0, zb)], mat)


def vao(m, f, sc, w, za, zb, prof, arco=True, mat_fundo="sombra", mats=None, k=12, d0=0.0):
    """Ombreiras, soleira e intradorso do vão (para dentro da parede até prof) e o fundo."""
    mi = mats.index
    r = w / 2
    sa, sb = sc - r, sc + r
    zc = zb - r if arco else zb
    contorno = [(sa, za), (sb, za)]
    if arco:
        contorno += arco_pts(sc, zc, r, k)
    else:
        contorno += [(sb, zb), (sa, zb)]
    # faces laterais (do plano da face até ao fundo)
    pts = contorno + [contorno[0]]
    for (s1, z1), (s2, z2) in zip(pts[:-1], pts[1:]):
        m.face([f.p(s1, d0, z1), f.p(s2, d0, z2), f.p(s2, d0 - prof, z2), f.p(s1, d0 - prof, z1)], mi("cantaria"))
    m.face([f.p(s, d0 - prof, z) for s, z in contorno], mi(mat_fundo))
    return contorno


# ---------------------------------------------------------------- torre

MAT_T = ["cantaria", "cantaria_lisa", "sombra", "vitral", "madeira", "madeira_azul", "ferro", "telha", "ferro_verde",
         "cantaria_baixa", "misula", "capa_merlao", "escudo_bordo", "escudo_campo"]
mi = MAT_T.index

# vãos por face (medidos nas fotografias, à escala da largura da face e da altura da torre)
# Nas faces, s corre ao longo de t = (n_v, -n_u): na SSE s positivo é para poente, na NNO para nascente, na ENE para sul e
# na OSO para norte.
# SSE: janela geminada (duas luzes de 0,52 × 1,35 m em arco de volta perfeita, mainel de 0,30 m) a 211,5-212,85, um pouco a
# poente do eixo, e duas seteiras por baixo. Volta 1 de 0.7: até à 0.6 o sinal estava trocado e a geminada, as seteiras e a
# gárgula caíam do lado errado do eixo; a foto de frente 24 (Golik 2020, ruela a SSE) e a 01 dão a geminada 0,3-0,4 m a
# poente do eixo, a seteira de cima 0,43 m e a de baixo 0,1 m a poente, e a gárgula 0,75 m a nascente.
GEM_S = 0.31
GEM_Z = (211.50, 212.85)
# ENE: janela geminada como a da SSE (alçado fotogramétrico do poster da U. Minho e render do ref.glb V05: a 4,7 m do cunhal
# sul, à altura da geminada da SSE; foto 14 de través) e a porta no topo do 2.º lanço, a 3,85 m do cunhal sul
GEM_E = 0.30
PORTA_E = 1.15
VAOS = {
    "SSE": [(GEM_S - 0.67, GEM_S - 0.15, *GEM_Z, True), (GEM_S + 0.15, GEM_S + 0.67, *GEM_Z, True),
            (0.36, 0.50, 207.70, 208.90, False), (0.03, 0.17, 203.30, 204.60, False)],
    # NNO: uma janela em arco de c. 1,15 m, um pouco a nascente do eixo e um pouco abaixo da geminada da SSE (G02; câmaras
    # afinadas das fotos 02 e 19: o vão vai de c. 210,9 a 212,45; a 0.6 tinha-o 1 m mais alto, acima da geminada)
    "NNO": [(0.60 - 0.575, 0.60 + 0.575, 210.90, 212.45, True)],
    # ENE: porta alta em arco de volta perfeita (luz 1,0 m, 2,2 m de altura) no patamar a 196,6 m, e a geminada
    "ENE": [(PORTA_E - 0.50, PORTA_E + 0.50, 196.60, 198.80, True),
            (GEM_E - 0.67, GEM_E - 0.15, *GEM_Z, True), (GEM_E + 0.15, GEM_E + 0.67, *GEM_Z, True)],
    # OSO: uma janela em arco pequena perto do topo, um pouco a sul do eixo (foto 19 à direita e render do ref.glb V06),
    # com duas consolas pequenas por baixo, para norte; sem geminada, sem escudo, sem seteiras
    # Ponto de controlo da volta 1: a janela é maior (c. 1,2 m, como a da NNO, render do ref.glb V06). As duas "consolas": no ref.glb
    # leem-se como duas manchas escuras triangulares abaixo e à esquerda (a norte) da janela, mas o recorte ampliado da foto 19
    # (2012, de perto) mostra que são dois blocos de pedra salientes (c. 0,45 m, com líquen), em degrau, o de cima à altura do
    # peitoril e o outro c. 0,6 m mais baixo e mais perto da janela; as manchas do ref.glb são as sombras deles. Ficam os blocos,
    # na posição da foto (CONSOLAS_O), com a sombra do sol por baixo.
    # Acabamento (7 dez., pedido do coordenador): no V06 os blocos não se liam. Ficam na posição das duas manchas do ref.glb
    # (c. 2,6 e 3,6 m a norte do eixo da janela, c. 2,5 m abaixo do peitoril), cada um como uma consola de pedra saliente com um
    # vão triangular recuado e escuro por cima (a leitura do ref.glb e da foto 19 juntas; a forma exata fica por confirmar
    # com uma foto de frente da OSO).
    # Volta 2 (revisão 1, G04): os vãos triangulares saem (a parede fica inteira); as manchas do ref.glb são a sombra das
    # duas consolas salientes da foto 19, que ficam como blocos de pedra (CONSOLAS_O).
    "OSO": [(-0.40 - 0.60, -0.40 + 0.60, 210.85, 212.55, True)],
}
# luzes das geminadas: (face, centro)
GEMINADAS = {"SSE": GEM_S, "ENE": GEM_E}
# gárgulas: só onde as fotografias as mostram (SSE na 01, 17 e 24; NNO na 19); s ao longo da face
GARGULAS = {"SSE": -0.75, "NNO": -1.30}
# consolas da OSO (s, z do topo). Volta 2 (G04): dois blocos de pedra salientes, c. 0,40 × 0,36 m e 0,34 m de saliência, na
# posição das manchas do ref.glb (2,85 e 3,75 m a norte do eixo da face, c. 208 m); em degrau como na foto 19: o de norte
# (à esquerda de quem olha) mais alto. A sombra do sol por baixo deles é a mancha triangular do ref.glb.
CONSOLAS_O = [(2.85, 208.55), (3.75, 208.80)]


def torre():
    m = Malha()
    mb, mj, mp = Malha(), Malha(), Malha()  # balcões, janela geminada e porta: elementos próprios no visor
    zb = CHAO - 0.6  # a torre entra no terreno
    # soco ligeiramente escalonado junto ao chão (Wikipédia; fotografias da face sul)
    # volta 2 (L03): cada degrau do soco remata com um chanfro de 45° (6 cm) em vez da aresta viva
    for sal, z1 in ((0.20, CHAO + 0.45), (0.10, CHAO + 0.95)):
        m.caixa_uv(-A - sal, A + sal, -B - sal, B + sal, zb, z1 - 0.06, mi("cantaria"), topo=False)
        q0 = [W(-A - sal, -B - sal), W(A + sal, -B - sal), W(A + sal, B + sal), W(-A - sal, B + sal)]
        s2 = sal - 0.06
        q1 = [W(-A - s2, -B - s2), W(A + s2, -B - s2), W(A + s2, B + s2), W(-A - s2, B + s2)]
        for k_ in range(4):
            j_ = (k_ + 1) % 4
            m.face([(*q0[k_], z1 - 0.06), (*q0[j_], z1 - 0.06), (*q1[j_], z1), (*q1[k_], z1)], mi("cantaria"))
        m.face([(*q, z1) for q in q1], mi("cantaria"))
    for nome, f in FACES.items():
        L = f.meia
        # pano da face: até às ameias no meio, até à base dos balcões nos cunhais
        nich = nichos_matacao(f)
        parede(m, f, -L, -L + LB, CHAO + 0.9, Z_BALC_BASE, [v_ for v_ in VAOS[nome] if v_[1] <= -L + LB] + [n_ for n_ in nich if n_[1] <= -L + LB],
               mi("cantaria"))
        parede(m, f, -L + LB, L - LB, CHAO + 0.9, Z_AMEIA, [v_ for v_ in VAOS[nome] if -L + LB < v_[0] and v_[1] < L - LB], mi("cantaria"),
               cortes=CORTES_SSE if nome == "SSE" else ())
        parede(m, f, L - LB, L, CHAO + 0.9, Z_BALC_BASE, [v_ for v_ in VAOS[nome] if v_[0] >= L - LB] + [n_ for n_ in nich if n_[0] >= L - LB],
               mi("cantaria"))
        for sa_, sb_, za_, zb_n, _ in nich:  # vão do matacão: 0,30 m para dentro da parede, fundo escuro
            vao(m, f, (sa_ + sb_) / 2, sb_ - sa_, za_, zb_n, 0.30, False, "sombra", MAT_T)
        # face de dentro do parapeito e topo do parapeito (soleira das ameias)
        s0, s1 = -L + LB, L - LB
        quad(m, f, s1, s0, Z_BEIRAL - 0.1, Z_AMEIA, d=-ESP_PAR, mat=mi("cantaria"))
        m.face([f.p(s0, 0, Z_AMEIA), f.p(s1, 0, Z_AMEIA), f.p(s1, -ESP_PAR, Z_AMEIA), f.p(s0, -ESP_PAR, Z_AMEIA)], mi("cantaria"))
        # degrau entre a soleira das ameias e o chão dos balcões, por dentro, nas pontas do troço do meio
        for s_d in (s0, s1):
            m.face([f.p(s_d, -ESP_PAR, Z_BALC_BASE), f.p(s_d, 0, Z_BALC_BASE), f.p(s_d, 0, Z_AMEIA), f.p(s_d, -ESP_PAR, Z_AMEIA)], mi("cantaria"))
        # merlões do pano: três, com remate piramidal (fotografias: merlões chanfrados em ponta); 0,80 m de largura
        # (revisão do perito, foto de frente c6bd1618), com os eixos de antes (merlões de 0,68 m a espaço igual)
        n_m = 3
        # volta 1 de 0.7: 0,70 m de largura (G07: 0,6-0,7 m) e remate piramidal de 0,55 m (foto de frente 24: corpo de
        # c. 0,7 m e ponta de c. 0,5 m; a ponta de 0,42 m quase não se via de baixo)
        # ponto de controlo da volta 1: pontas mais agudas (pirâmide de 0,72 m sobre um corpo de 0,55 m, com aba) e o merlão
        # com 0,55 m de fundo (na foto 01 a ponta é tão alta como a largura; com os 0,80 m do parapeito ficava achatada)
        wm0, wm = 0.68, 0.66
        ameia = ((s1 - s0) - n_m * wm0) / (n_m + 1)
        for i in range(n_m):
            a = s0 + ameia * (i + 1) + wm0 * i - (wm - wm0) / 2
            # volta 2 (G07): ponta 0,15 m mais alta (fotos 01 e 17; LiDAR 216,6-217,0 m, fica a 217,1)
            merlao(m, f, a, a + wm, 0.0, -0.55, Z_AMEIA, Z_MERLAO - 0.80, Z_MERLAO + 0.15)
        # seteiras nos merlões de fora da face norte (luz passa por elas na fotografia de 2006)
        if nome == "NNO":
            for i in (0, 2):
                a = s0 + ameia * (i + 1) + wm0 * i + wm0 / 2
                m.face([f.p(a - 0.04, 0.005, Z_AMEIA + 0.25), f.p(a + 0.04, 0.005, Z_AMEIA + 0.25),
                        f.p(a + 0.04, 0.005, Z_AMEIA + 0.62), f.p(a - 0.04, 0.005, Z_AMEIA + 0.62)], mi("sombra"))
        # gárgulas só nas faces em que as fotografias as mostram
        if nome in GARGULAS:
            gargula(m, f, GARGULAS[nome], Z_AMEIA - 0.45)
        # vãos
        for sa, sb, za, zb_, arco in VAOS[nome]:
            w = sb - sa
            sc = (sa + sb) / 2
            if arco == "tri":  # vão triangular da OSO, recuado 0,30 m, com fundo escuro
                pts = [(sa, za), (sb, za), (sc, zb_)]
                for (s1_, z1_), (s2_, z2_) in zip(pts, pts[1:] + pts[:1]):
                    m.face([f.p(s1_, 0, z1_), f.p(s2_, 0, z2_), f.p(s2_, -0.30, z2_), f.p(s1_, -0.30, z1_)], mi("cantaria_lisa"))
                m.face([f.p(s_, -0.30, z_) for s_, z_ in pts], mi("sombra"))
            elif nome == "ENE" and za < 200:
                porta(mp, f, sc, w, za, zb_)
            elif nome in GEMINADAS and zb_ - za > 1.0 and w < 0.6:  # luzes da geminada
                vao(mj, f, sc, w, za, zb_, 0.32, arco, "vitral", MAT_T)
            elif w < 0.2:  # seteiras
                vao(m, f, sc, w, za, zb_, 0.6, False, "sombra", MAT_T)
                # pedras da moldura: lintel e soleira um pouco salientes
                m.caixa_uv(*_box_face(f, sc - 0.28, sc + 0.28, 0.0, 0.04), zb_, zb_ + 0.22, mi("cantaria_lisa"))
                m.caixa_uv(*_box_face(f, sc - 0.22, sc + 0.22, 0.0, 0.04), za - 0.18, za, mi("cantaria_lisa"))
            else:
                vao(m, f, sc, w, za, zb_, 0.35, arco, "vitral", MAT_T)
                if nome in ("NNO", "OSO"):  # vidraça em losangos com grade verde-escura, 3 + 2 barras (revisão do perito, 16 nov.;
                    for k in range(1, 4):  # Commons «Torre de Menagem Braga», 2012); a portada azul era de 2006
                        s_ = sa + w * k / 4
                        m.face([f.p(s_ - 0.012, -0.30, za), f.p(s_ + 0.012, -0.30, za), f.p(s_ + 0.012, -0.30, zb_), f.p(s_ - 0.012, -0.30, zb_)], mi("ferro_verde"))
                    for k in range(1, 3):
                        z_ = za + (zb_ - za) * k / 3
                        m.face([f.p(sa, -0.29, z_ - 0.012), f.p(sb, -0.29, z_ - 0.012), f.p(sb, -0.29, z_ + 0.012), f.p(sa, -0.29, z_ + 0.012)], mi("ferro_verde"))
                aduelas(m, f, sc, w, za, zb_, 0.28, 0.035)
                m.caixa_uv(*_box_face(f, sa - 0.15, sb + 0.15, -0.02, 0.10), za - 0.14, za, mi("cantaria_lisa"))
        if nome in GEMINADAS:
            janela_geminada(mj, f, GEMINADAS[nome])
        if nome == "OSO":  # duas consolas pequenas por baixo da janela, para norte (foto 19, ref.glb V06)
            for s_c, z_c in CONSOLAS_O:
                consola(m, f, s_c, z_c)
        if nome == "ENE":  # matacão central no pano alto, entre os balcões (poster, ref.glb V05)
            matacao_central(m, f, 0.0)
    # silhares de canto salientes nos quatro cunhais (volta 2, G11)
    for su in (-1, 1):
        for sv in (-1, 1):
            cunhal(m, su, sv)
    # balcões dos cunhais
    for su in (-1, 1):
        for sv in (-1, 1):
            balcao(mb, su, sv)
    # telhado de quatro águas por dentro do parapeito (LiDAR: beiral 214,6, cume 216,15)
    ri, rv = A - ESP_PAR, B - ESP_PAR
    telhado(m, ri, rv, Z_BEIRAL, Z_CUME)
    telhas(ri, rv, Z_BEIRAL, Z_CUME)
    ob = m.objeto("torre", "torre", MAT_T, GRUPOS["Torre"], uv=TEXM, vcor=patine)
    obs = [ob, mb.objeto("balcoes", "balcoes", MAT_T, GRUPOS["Torre"], uv=TEXM, vcor=patine),
           mj.objeto("janela_geminada", "janela_geminada", MAT_T, GRUPOS["Torre"], uv=TEXM, vcor=patine),
           mp.objeto("porta", "porta", MAT_T, GRUPOS["Torre"], uv=TEXM, vcor=patine)]
    for o in obs:
        uv_torre(o)
        cantaria_baixa(o)
    return ob


def _box_face(f, s0, s1, d0, d1):
    """Limites (u0, u1, v0, v1) de uma caixa encostada a uma face, de s0 a s1 e de d0 a d1 para fora."""
    a = f.n * (f.off + d0) + f.t * s0
    b = f.n * (f.off + d1) + f.t * s1
    return min(a[0], b[0]), max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1])


def nichos_matacao(f, larg=0.46, alt=0.55):
    """Volta 2 (G07): por baixo de cada abertura do chão dos balcões, entre as mísulas, o vão do matacão desce 0,55 m pela parede
    (0,46 × 0,55 m, 0,30 m de fundo escuro), como se vê nas fotos 01 e 17 (até à volta 1 lia-se só uma fenda fina). Devolve os
    vãos (sa, sb, za, zb, False) da face, com as mesmas posições das aberturas do balcao()."""
    out = []
    for ext in (f.meia, -f.meia):
        sg = np.sign(ext)
        s_ini = ext - sg * LB
        ms = [ext - sg * 0.22, ext - sg * (LB / 2 + 0.05), s_ini + sg * 0.22]
        for a_, b_ in ((ms[0], ms[1]), (ms[1], ms[2])):
            c_ = (a_ + b_) / 2
            out.append((c_ - larg / 2, c_ + larg / 2, Z_BALC_BASE - alt, Z_BALC_BASE - 0.12, False))
    return sorted(out)


def consola(m, f, s, z1, larg=0.40, alt=0.36, sal=0.34):
    """Consola de pedra saliente da face OSO (G04, foto 19): bloco tosco de frente um pouco chanfrada em baixo, entra 0,10 m na
    parede (sem recorte nenhum na face)."""
    z0 = z1 - alt
    m.caixa_uv(*_box_face(f, s - larg / 2, s + larg / 2, -0.10, sal - 0.06), z0, z1, mi("misula"))
    # frente: chanfro em baixo (a pedra gasta)
    q = [f.xy(s - larg / 2 + 0.02, sal - 0.06), f.xy(s + larg / 2 - 0.02, sal - 0.06), f.xy(s + larg / 2 - 0.02, sal),
         f.xy(s - larg / 2 + 0.02, sal)]
    m.prisma(q, z0 + 0.07, z1 - 0.02, mi("misula"), fundo=True)


def cunhal(m, su, sv, z0=CHAO + 0.98, z1=Z_BALC_BASE - 0.13, e=0.015, i=0.03):
    """Silhares de canto salientes (G11): em cada fiada uma pedra em L que dá a volta ao cunhal, e (saliência) mais saliente do
    que o pano, comprida numa face e curta na outra, a alternar de fiada para fiada (0,42 / 0,28 m), com junta de 1,2 cm
    entre fiadas. Fiadas de 0,40 m no terço de baixo e de 0,36 m acima (como a cantaria)."""
    z, k = z0, 0
    while z < z1 - 0.15:
        h = 0.40 if z < 199.4 else 0.36
        za, zb = z + 0.006, min(z + h, z1) - 0.006
        lu, lv = (0.42, 0.28) if k % 2 == 0 else (0.28, 0.42)  # lu: ao longo da face ENE/OSO (em v); lv: ao longo da NNO/SSE
        pts = [(su * (A + e), sv * (B + e)), (su * (A + e), sv * (B - lu)), (su * (A - i), sv * (B - lu)),
               (su * (A - i), sv * (B - i)), (su * (A - lv), sv * (B - i)), (su * (A - lv), sv * (B + e))]
        m.prisma([W(u_, v_) for u_, v_ in pts], za, zb, mi("cantaria_lisa"), fundo=True)
        z += h
        k += 1


def merlao(m, f, sa, sb, d_fora, d_dentro, z0, z1, zp, aba=0.035, h_aba=0.07):
    """Merlão com remate piramidal, entre sa..sb, de d_dentro a d_fora (em relação à face): corpo, uma aba saliente
    (o colarinho que as fotografias 01 e 02 mostram na base da ponta) e a pirâmide aguda por cima."""
    def anel(e):
        return [W(*(f.n * (f.off + d_fora + e) + f.t * (sa - e))), W(*(f.n * (f.off + d_fora + e) + f.t * (sb + e))),
                W(*(f.n * (f.off + d_dentro - e) + f.t * (sb + e))), W(*(f.n * (f.off + d_dentro - e) + f.t * (sa - e)))]
    q, qa = anel(0.0), anel(aba)
    m.prisma(q, z0, z1, mi("capa_merlao"), topo=False)
    if aba > 0:
        m.prisma(qa, z1, z1 + h_aba, mi("capa_merlao"), topo=False, fundo=True)
        m.piramide(qa, z1 + h_aba, zp, mi("capa_merlao"))
    else:
        m.piramide(q, z1, zp, mi("capa_merlao"))


def gargula(m, f, s, z):
    """Gárgula de pedra que despeja a água do telhado, saliente c. 0,75 m e um pouco inclinada."""
    for k in range(4):
        d0, d1 = 0.18 * k, 0.18 * (k + 1) + 0.02
        dz = -0.05 * k
        w = 0.24 - 0.025 * k
        q = [f.xy(s - w / 2, d0), f.xy(s + w / 2, d0), f.xy(s + w / 2, d1), f.xy(s - w / 2, d1)]
        m.prisma(q, z + dz - 0.22, z + dz, mi("cantaria"), fundo=True)
    # boca
    m.face([f.p(s - 0.05, 0.75, z - 0.30), f.p(s + 0.05, 0.75, z - 0.30), f.p(s + 0.05, 0.75, z - 0.22),
            f.p(s - 0.05, 0.75, z - 0.22)], mi("sombra"))


def aduelas(m, f, sc, w, za, zb, larg, sal, n=9):
    """Aduelas do arco e ombreiras de cantaria, ligeiramente salientes da face."""
    r = w / 2
    zc = zb - r
    R = r + larg
    for i in range(n):
        a0, a1 = math.pi * i / n, math.pi * (i + 1) / n
        g = 0.012
        pts = [(sc + r * math.cos(a0 + g), zc + r * math.sin(a0 + g)), (sc + R * math.cos(a0 + g), zc + R * math.sin(a0 + g)),
               (sc + R * math.cos(a1 - g), zc + R * math.sin(a1 - g)), (sc + r * math.cos(a1 - g), zc + r * math.sin(a1 - g))]
        m.face([f.p(s, sal, z) for s, z in pts], mi("cantaria_lisa"))
        for (s1, z1), (s2, z2) in zip(pts, pts[1:] + pts[:1]):
            m.face([f.p(s1, 0, z1), f.p(s2, 0, z2), f.p(s2, sal, z2), f.p(s1, sal, z1)], mi("cantaria_lisa"))
    for s0, s1 in ((sc - r - larg, sc - r), (sc + r, sc + r + larg)):
        hz = zc - za
        k = max(1, int(round(hz / 0.42)))
        for j in range(k):
            z0_, z1_ = za + hz * j / k + 0.008, za + hz * (j + 1) / k - 0.008
            m.caixa_uv(*_box_face(f, s0, s1, 0.0, sal), z0_, z1_, mi("cantaria_lisa"))


def janela_geminada(m, f, sc):
    """Janela geminada da face sul: duas luzes em arco de volta perfeita com mainel, vidraça de chumbo em
    losangos, moldura em arco de descarga por cima das duas e um peitoril saliente (fotografias)."""
    # mainel entre as luzes (pedra inteira, à face)
    # arco de descarga: anel de aduelas finas por cima das duas luzes
    # volta 2 (G02): aduelas regulares (11, com junta de 1 cm e lados), em vez das faces soltas à face da parede
    r = 0.80
    zc = 212.19
    n = 11
    for i in range(n):
        a0, a1 = math.pi * i / n + 0.006, math.pi * (i + 1) / n - 0.006
        pts = [(sc + r * math.cos(a0), zc + r * math.sin(a0)), (sc + (r + 0.17) * math.cos(a0), zc + (r + 0.17) * math.sin(a0)),
               (sc + (r + 0.17) * math.cos(a1), zc + (r + 0.17) * math.sin(a1)), (sc + r * math.cos(a1), zc + r * math.sin(a1))]
        _relevo(m, f, pts[::-1], -0.01, 0.03, mi("cantaria_lisa"), mi("cantaria_lisa"))
    # ombreiras e arquinhos das luzes, um pouco salientes
    for c in (sc - 0.41, sc + 0.41):
        aduelas(m, f, c, 0.52, 211.50, 212.85, 0.10, 0.02, n=5)
    # peitoril saliente de c. 2,1 m (fotografias)
    m.caixa_uv(*_box_face(f, sc - 1.05, sc + 1.05, -0.02, 0.12), 211.30, 211.50, mi("cantaria_lisa"))


def porta(m, f, sc, w, za, zb):
    """Porta alta da face nascente, em arco de volta perfeita com aduelas, vão recuado e escuro (sem porta pintada, G05), e
    o escudo português pequeno c. 10 m acima do patamar, quase no eixo da porta (G03: poster, foto de 1906)."""
    vao(m, f, sc, w, za, zb, 0.70, True, "sombra", MAT_T)
    aduelas(m, f, sc, w, za, zb, 0.36, 0.04, n=11)
    brasao(m, f, sc + 0.10, za + 10.0 - 0.39)


def matacao_central(m, f, sc, larg=1.10, sal=0.45):
    """Matacão a meio do pano alto da ENE: caixa saliente de pedra sobre duas mísulas, aberta por baixo."""
    z0, z1 = Z_AMEIA - 1.35, Z_AMEIA - 0.05
    for s_ in (sc - larg / 2, sc + larg / 2 - 0.16):  # paredes laterais
        m.caixa_uv(*_box_face(f, s_, s_ + 0.16, 0.0, sal), z0, z1, mi("cantaria"))
    m.caixa_uv(*_box_face(f, sc - larg / 2, sc + larg / 2, sal - 0.16, sal), z0 + 0.35, z1, mi("cantaria"))  # frente
    m.caixa_uv(*_box_face(f, sc - larg / 2 - 0.03, sc + larg / 2 + 0.03, -0.02, sal + 0.03), z1, z1 + 0.10, mi("cantaria_lisa"))
    # vão escuro do matacão (a abertura por baixo, entre as paredes, vê-se de baixo)
    m.face([f.p(sc - larg / 2 + 0.16, 0.01, z0 + 0.35), f.p(sc + larg / 2 - 0.16, 0.01, z0 + 0.35),
            f.p(sc + larg / 2 - 0.16, 0.01, z1), f.p(sc - larg / 2 + 0.16, 0.01, z1)], mi("sombra"))
    for s_ in (sc - larg / 2 + 0.08, sc + larg / 2 - 0.08):
        misula(m, f, s_, larg=0.22, z_pe=z0 - 0.9, fiadas=3, z_topo=z0, sal_max=sal)


def _escudo_pts(sc, z0, larg, alt, k=10):
    """Contorno do escudo português (em s, z): topo direito, lados direitos e ponta redonda em baixo, do canto de cima à esquerda
    no sentido dos ponteiros do relógio."""
    r = larg / 2
    pts = [(sc - r, z0 + alt), (sc + r, z0 + alt)]
    pts += [(sc + r * math.cos(a), z0 + r + r * math.sin(a)) for a in np.linspace(0, -math.pi, k)]
    return pts


def _relevo(m, f, pts, d0, d1, mat_frente, mat_lado):
    """Placa em relevo com o contorno pts (s, z), de d0 a d1 para fora da face."""
    m.face([f.p(s, d1, z) for s, z in pts], mat_frente)
    for (s1, z1), (s2, z2) in zip(pts, pts[1:] + pts[:1]):
        m.face([f.p(s1, d0, z1), f.p(s2, d0, z2), f.p(s2, d1, z2), f.p(s1, d1, z1)], mat_lado)


def brasao(m, f, sc, z0, larg=0.70, alt=0.86):
    """Escudo real (de D. Dinis), G03 da volta 2: escudo português em relevo, reconhecível de longe. Pedra de moldura lisa pouco
    saliente; bordadura clara em relevo (0,13 m para fora) com os sete castelos escuros; campo escuro rebaixado (0,10 m); as cinco
    quinas em cruz, cada uma um escudete claro em relevo. Até à volta 1 era tudo da mesma pedra e não se lia (revisão 1)."""
    z0 = z0 - 0.04
    m.caixa_uv(*_box_face(f, sc - larg / 2 - 0.12, sc + larg / 2 + 0.12, -0.02, 0.05), z0 - 0.12, z0 + alt + 0.12, mi("cantaria_lisa"))
    # bordadura: anel entre o contorno de fora e o de dentro (0,10 m de largura), frente a 0,13 m
    bd = 0.10
    fora = _escudo_pts(sc, z0, larg, alt)
    dentro = _escudo_pts(sc, z0 + bd, larg - 2 * bd, alt - 2 * bd + 0.0)
    dentro[0] = (dentro[0][0], z0 + alt - bd)
    dentro[1] = (dentro[1][0], z0 + alt - bd)
    for (s1, z1), (s2, z2), (t1, w1), (t2, w2) in zip(fora, fora[1:] + fora[:1], dentro, dentro[1:] + dentro[:1]):
        m.face([f.p(s1, 0.13, z1), f.p(s2, 0.13, z2), f.p(t2, 0.13, w2), f.p(t1, 0.13, w1)], mi("escudo_bordo"))
    for (s1, z1), (s2, z2) in zip(fora, fora[1:] + fora[:1]):  # lado de fora
        m.face([f.p(s1, 0.05, z1), f.p(s2, 0.05, z2), f.p(s2, 0.13, z2), f.p(s1, 0.13, z1)], mi("escudo_bordo"))
    for (s1, z1), (s2, z2) in zip(dentro, dentro[1:] + dentro[:1]):  # degrau para o campo
        m.face([f.p(s2, 0.10, z2), f.p(s1, 0.10, z1), f.p(s1, 0.13, z1), f.p(s2, 0.13, z2)], mi("escudo_campo"))
    m.face([f.p(s, 0.10, z) for s, z in dentro], mi("escudo_campo"))
    # as cinco quinas em cruz: escudetes claros de 0,10 × 0,13 m, salientes 3 cm do campo
    zc = z0 + bd + (alt - 2 * bd) * 0.50
    for ds, dz in ((0, 0), (-0.14, 0), (0.14, 0), (0, 0.17), (0, -0.17)):
        _relevo(m, f, _escudo_pts(sc + ds, zc + dz - 0.065, 0.10, 0.13, k=6), 0.10, 0.13, mi("escudo_bordo"), mi("escudo_bordo"))
    # sete castelos na bordadura: pequenos blocos escuros, salientes 1,5 cm
    cast = [(sc - larg / 2 + bd / 2, z0 + alt - 0.12), (sc + larg / 2 - bd / 2, z0 + alt - 0.12),
            (sc - larg / 2 + bd / 2, z0 + alt - 0.36), (sc + larg / 2 - bd / 2, z0 + alt - 0.36),
            (sc - 0.20, z0 + 0.12), (sc + 0.20, z0 + 0.12), (sc, z0 + bd / 2)]
    for s_, z_ in cast:
        m.caixa_uv(*_box_face(f, s_ - 0.03, s_ + 0.03, 0.13, 0.145), z_ - 0.035, z_ + 0.035, mi("escudo_campo"))


def balcao(m, su, sv):
    """Balcão com matacães num cunhal: parapeito saliente (PB) sobre três mísulas de quatro fiadas em cada
    face, com os matacães abertos entre elas, e merlões piramidais por cima (fotografias)."""
    # as duas faces do cunhal
    fu = FACES["ENE"] if su > 0 else FACES["OSO"]
    fv = FACES["NNO"] if sv > 0 else FACES["SSE"]
    for f, outra_sinal in ((fu, sv), (fv, su)):
        L = f.meia
        # lado do cunhal em s: +L ou -L conforme o t da face
        ext = None
        for s_ in (L, -L):
            uvp = f.n * f.off + f.t * s_
            if (np.sign(uvp[0]) == su) and (np.sign(uvp[1]) == sv):
                ext = s_
        sg = np.sign(ext)
        s_ini = ext - sg * LB  # ponta de dentro do balcão
        s_fim = ext + sg * PB  # o parapeito dá a volta ao cunhal (sai PB da outra face)
        a_, b_ = sorted((s_ini, s_fim))
        # parapeito (face de fora, de dentro, topo e fundo)
        quad(m, f, a_, b_, Z_BALC_BASE, Z_BALCAO, d=PB, mat=mi("cantaria"))
        quad(m, f, b_, a_, Z_BALC_BASE, Z_BALCAO, d=PB - EB, mat=mi("cantaria"))
        m.face([f.p(a_, PB - EB, Z_BALCAO), f.p(b_, PB - EB, Z_BALCAO), f.p(b_, PB, Z_BALCAO), f.p(a_, PB, Z_BALCAO)], mi("cantaria"))
        m.face([f.p(a_, PB, Z_BALC_BASE), f.p(b_, PB, Z_BALC_BASE), f.p(b_, PB - EB, Z_BALC_BASE), f.p(a_, PB - EB, Z_BALC_BASE)], mi("cantaria"))
        # topo do pano por baixo do balcão (até ao parapeito de dentro do telhado)
        si_, sf_ = sorted((s_ini, ext))
        m.face([f.p(si_, -ESP_PAR, Z_BALC_BASE), f.p(sf_, -ESP_PAR, Z_BALC_BASE), f.p(sf_, 0, Z_BALC_BASE), f.p(si_, 0, Z_BALC_BASE)], mi("cantaria"))
        # retorno do parapeito na ponta de dentro (fecha o balcão contra a face)
        m.face([f.p(s_ini, 0, Z_BALC_BASE), f.p(s_ini, PB, Z_BALC_BASE), f.p(s_ini, PB, Z_BALCAO), f.p(s_ini, 0, Z_BALCAO)], mi("cantaria"))
        m.face([f.p(s_ini, 0, Z_BALCAO), f.p(s_ini, PB, Z_BALCAO), f.p(s_ini + sg * EB, PB - EB, Z_BALCAO), f.p(s_ini + sg * EB, 0, Z_BALCAO)], mi("cantaria"))
        m.face([f.p(s_ini + sg * EB, 0, Z_BALC_BASE), f.p(s_ini + sg * EB, PB - EB, Z_BALC_BASE), f.p(s_ini + sg * EB, PB - EB, Z_BALCAO), f.p(s_ini + sg * EB, 0, Z_BALCAO)], mi("cantaria"))
        m.face([f.p(s_ini, 0, Z_BALC_BASE), f.p(s_ini + sg * EB, 0, Z_BALC_BASE), f.p(s_ini + sg * EB, PB - EB, Z_BALC_BASE), f.p(s_ini, PB - EB, Z_BALC_BASE)], mi("cantaria"))
        # parapeito de dentro do balcão, por cima da torre (até ao telhado)
        quad(m, f, sf_, si_, Z_BEIRAL - 0.1, Z_BALC_BASE, d=-ESP_PAR, mat=mi("cantaria"))
        # mísulas: três por face (no cunhal, a meio e na ponta de dentro), quatro fiadas arredondadas
        # a do cunhal só uma vez (nas faces ENE/OSO), mais comprida, encostada ao cunhal
        if f is fu:
            misula(m, f, ext - sg * 0.22, z_pe=Z_MISULA_CUNHAL, fiadas=5)
        for s_m in (ext - sg * (LB / 2 + 0.05), s_ini + sg * 0.22):
            misula(m, f, s_m)
        # merlões (fotografia de frente): no cunhal (quadrado), dois pelo meio e um na ponta de dentro
        wm = 0.46
        for s_c in (ext + sg * PB - sg * 1.25, ext + sg * PB - sg * 2.15, s_ini + sg * (wm / 2)):
            merlao(m, f, s_c - wm / 2, s_c + wm / 2, PB, PB - EB, Z_BALCAO, Z_BALC_MER - 0.58, Z_BALC_MER, aba=0.03, h_aba=0.06)
        # chão do balcão (lajes sobre as mísulas) com duas aberturas de matacão por face, entre as mísulas (G07); até à 0.6
        # o balcão não tinha chão e via-se o céu por uma fresta ao longo de todo o balcão
        ms = [ext - sg * 0.22, ext - sg * (LB / 2 + 0.05), s_ini + sg * 0.22]
        furos = sorted([((ms[0] + ms[1]) / 2 - 0.27, (ms[0] + ms[1]) / 2 + 0.27), ((ms[1] + ms[2]) / 2 - 0.27, (ms[1] + ms[2]) / 2 + 0.27)])
        a0 = si_
        for fa, fb in furos + [(sf_, sf_)]:
            if fa - a0 > 0.02:
                m.caixa_uv(*_box_face(f, a0, fa, 0.0, PB - EB), Z_BALC_BASE - 0.12, Z_BALC_BASE + 0.01, mi("cantaria"))
            if fb > fa:  # fundo escuro do matacão, visto de baixo: uma caixa escura por cima do furo, de parede a parapeito e
                # mais larga do que o furo, para que de lado não se veja o céu pelo furo (na fase forma viam-se frestas claras)
                m.caixa_uv(*_box_face(f, fa - 0.12, fb + 0.12, 0.0, PB - EB), Z_BALC_BASE + 0.01, Z_BALC_BASE + 0.24, mi("sombra"))  # assente no chão: na volta 1 via-se o céu pela fresta
            a0 = fb
    # merlão do cunhal: quadrado, no canto de fora
    c_u, c_v = su * (A + PB), sv * (B + PB)
    lc = 0.58
    q = [W(c_u, c_v), W(c_u - su * lc, c_v), W(c_u - su * lc, c_v - sv * lc), W(c_u, c_v - sv * lc)]
    e = 0.03
    qa = [W(c_u + su * e, c_v + sv * e), W(c_u - su * (lc + e), c_v + sv * e), W(c_u - su * (lc + e), c_v - sv * (lc + e)),
          W(c_u + su * e, c_v - sv * (lc + e))]
    m.prisma(q, Z_BALCAO, Z_BALC_MER - 0.64, mi("capa_merlao"), topo=False)
    m.prisma(qa, Z_BALC_MER - 0.64, Z_BALC_MER - 0.58, mi("capa_merlao"), topo=False, fundo=True)
    m.piramide(qa, Z_BALC_MER - 0.58, Z_BALC_MER, mi("capa_merlao"))
    # laje do cunhal (fora das duas faces), por cima da mísula do cunhal
    m.caixa_uv(*sorted((su * A, su * (A + PB))), *sorted((sv * B, sv * (B + PB))), Z_BALC_BASE - 0.12, Z_BALC_BASE + 0.01, mi("cantaria"))
    # chão do balcão por cima da torre e da saliência, só por cima das mísulas (os matacães ficam abertos)
    # (os vãos entre mísulas veem-se de baixo e do alto)


def misula(m, f, s, larg=0.46, z_pe=Z_MISULA, fiadas=4, z_topo=None, sal_max=PB):
    """Mísula de quatro (ou cinco) fiadas, cada uma mais saliente que a de baixo, de frente arredondada,
    com uma laje por cima que leva o parapeito do balcão."""
    if z_topo is not None:  # mísula pequena (matacão central): sem a laje do balcão
        alt = (z_topo - z_pe) / fiadas
        for k in range(fiadas):
            z0, z1 = z_pe + alt * k + 0.01, z_pe + alt * (k + 1) - 0.01
            sal = 0.12 + (sal_max - 0.12) * k / max(fiadas - 1, 1)
            m.caixa_uv(*_box_face(f, s - larg / 2, s + larg / 2, 0.0, sal), z0, z1, mi("cantaria"))
        return
    alt = (Z_BALC_BASE - z_pe) / fiadas
    for k in range(fiadas):
        z0, z1 = z_pe + alt * k + 0.01, z_pe + alt * (k + 1) - 0.01
        sal = 0.22 + (PB - 0.22) * k / (fiadas - 1)
        # perfil arredondado em planta: meio octógono à frente
        pts = [f.xy(s - larg / 2, 0)]
        for a in np.linspace(math.pi, 0, 7):
            pts.append(f.xy(s + larg / 2 * math.cos(a), sal - 0.12 + 0.12 * math.sin(a)))
        pts.append(f.xy(s + larg / 2, 0))
        # volta 2 (G07): perfil em ressalto, bolboso: cada fiada tem um terço de baixo recolhido 5 cm (a pedra arredonda em baixo)
        zr = z0 + (z1 - z0) * 0.35
        pts_r = [f.xy(s - larg / 2 + 0.03, 0)]
        for a in np.linspace(math.pi, 0, 7):
            pts_r.append(f.xy(s + (larg / 2 - 0.03) * math.cos(a), sal - 0.17 + 0.12 * math.sin(a)))
        pts_r.append(f.xy(s + larg / 2 - 0.03, 0))
        m.prisma(pts_r, z0, zr, mi("misula"), fundo=True)
        m.prisma(pts, zr, z1, mi("misula"), fundo=True)
    # laje sobre a mísula, do pano ao parapeito
    m.caixa_uv(*_box_face(f, s - larg / 2, s + larg / 2, 0.0, PB), Z_BALC_BASE - 0.12, Z_BALC_BASE + 0.01, mi("cantaria"))


def telhado(m, ri, rv, z0, z1):
    """Telhado de quatro águas (cume ao longo de u, o lado maior)."""
    c = ri - rv
    p = [W(-ri, -rv), W(ri, -rv), W(ri, rv), W(-ri, rv)]
    k0, k1 = W(-c, 0), W(c, 0)
    t = mi("telha")
    m.face([(*p[0], z0), (*p[1], z0), (*k1, z1), (*k0, z1)], t)
    m.face([(*p[2], z0), (*p[3], z0), (*k0, z1), (*k1, z1)], t)
    m.face([(*p[1], z0), (*p[2], z0), (*k1, z1)], t)
    m.face([(*p[3], z0), (*p[0], z0), (*k0, z1)], t)
    m.face([(*p[3], z0), (*p[2], z0), (*p[1], z0), (*p[0], z0)], t)


# ---------------------------------------------------------------- escada

# Medida no LiDAR (pontos de 2025): 1.º lanço encostado à face sul, de u 0,7 (praça) a 4,9 (194,55); patamar
# no cunhal sudeste; 2.º lanço encostado à face nascente, de v -4,4 a -2,0; patamar da porta a 196,6 até
# v -0,3. O guarda-corpo de pedra do lado de fora sobe c. 0,9 m acima dos degraus (topo medido: 194,0 a meio do
# 1.º lanço, 195,4 no patamar, 197,55 no alto).
E_V0, E_V1, E_V2 = -B, -B - 0.90, -B - 1.20   # 1.º lanço: piso de v -5,0 a -5,9, guarda até -6,2
E_U0, E_U1 = A, A + 0.90                      # 2.º lanço: piso de u 5,2 a 6,1, guarda até 6,4
E_U2 = A + 1.20
Z_PAT1, Z_PAT2 = 194.55, 196.60
ES_U_INI, ES_U_FIM = 0.40, 4.90  # o bloco começa a c. 5,3 m do cunhal poente (fotografia de frente)
ES_V_INI, ES_V_FIM, ES_V_TOPO = -4.40, -2.00, -0.30
GUARDA = 0.95


MAT_E = MAT_T + ["cantaria_escada"]


def escada():
    m = Malha()
    c = MAT_E.index("cantaria_escada")
    z_pe = CHAO - 0.4
    # 1.º lanço: 17 degraus
    n1 = 18
    du = (ES_U_FIM - ES_U_INI) / n1
    dz = (Z_PAT1 - CHAO) / n1
    for i in range(n1):
        u0 = ES_U_INI + du * i
        m.caixa_uv(u0, u0 + du + 0.02, E_V1, E_V0, z_pe, CHAO + dz * (i + 1), c)
        # focinho do degrau, um pouco saliente
        m.caixa_uv(u0 - 0.03, u0 + 0.05, E_V1, E_V0 - 0.01, CHAO + dz * (i + 1) - 0.06, CHAO + dz * (i + 1), mi("cantaria_lisa"))
    # patamar do cunhal
    m.caixa_uv(ES_U_FIM, E_U1, E_V1, ES_V_INI, z_pe, Z_PAT1, c)
    # 2.º lanço: 10 degraus
    n2 = 10
    dv = (ES_V_FIM - ES_V_INI) / n2
    dz2 = (Z_PAT2 - Z_PAT1) / n2
    for i in range(n2):
        v0 = ES_V_INI + dv * i
        m.caixa_uv(E_U0, E_U1, v0, v0 + dv + 0.02, z_pe, Z_PAT1 + dz2 * (i + 1), c)
        m.caixa_uv(E_U0 + 0.01, E_U1, v0 - 0.03, v0 + 0.05, Z_PAT1 + dz2 * (i + 1) - 0.06, Z_PAT1 + dz2 * (i + 1), mi("cantaria_lisa"))
    # patamar da porta
    m.caixa_uv(E_U0, E_U1, ES_V_FIM, ES_V_TOPO, z_pe, Z_PAT2, c)
    # guarda-corpo de pedra do 1.º lanço (topo inclinado), do patamar e do 2.º lanço
    g0 = CHAO + 1.40  # pilar do portão, mais alto (fotografia da escada)
    q = [W(ES_U_INI, E_V2), W(ES_U_FIM, E_V2), W(ES_U_FIM, E_V1), W(ES_U_INI, E_V1)]
    m.prisma(q, z_pe, [z_pe, z_pe, z_pe, z_pe], c, topo=False)
    zt = [g0, Z_PAT1 + 0.9, Z_PAT1 + 0.9, g0]
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        m.face([(*a, z_pe), (*b, z_pe), (*b, zt[(i + 1) % 4]), (*a, zt[i])], c)
    m.face([(*q[i], zt[i]) for i in range(4)], c)
    m.caixa_uv(ES_U_FIM, E_U2, E_V2, E_V1, z_pe, Z_PAT1 + 0.9, c)
    m.caixa_uv(E_U1, E_U2, E_V2, ES_V_INI, z_pe, Z_PAT1 + 0.9, c)
    q = [W(E_U1, ES_V_INI), W(E_U2, ES_V_INI), W(E_U2, ES_V_FIM), W(E_U1, ES_V_FIM)]
    zt = [Z_PAT1 + 0.9, Z_PAT1 + 0.9, Z_PAT2 + GUARDA, Z_PAT2 + GUARDA]
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        m.face([(*a, z_pe), (*b, z_pe), (*b, zt[(i + 1) % 4]), (*a, zt[i])], c)
    m.face([(*q[i], zt[i]) for i in range(4)], c)
    m.caixa_uv(E_U1, E_U2, ES_V_FIM, ES_V_TOPO + 0.30, z_pe, Z_PAT2 + GUARDA, c)
    m.caixa_uv(E_U0, E_U2, ES_V_TOPO, ES_V_TOPO + 0.30, z_pe, Z_PAT2 + GUARDA, c)
    # capeamento do guarda-corpo (lajes um pouco salientes)
    m.caixa_uv(ES_U_FIM - 0.02, E_U2 + 0.03, E_V2 - 0.03, E_V1, Z_PAT1 + 0.9, Z_PAT1 + 0.98, mi("cantaria_lisa"))
    # portão de ferro ao pé da escada, entre a torre e o pilar (fotografia)
    # (revisão do perito, 16 nov.; foto do Tiago 99b6d8a6): aro de 30 × 15 mm, barras de Ø 16 mm a cada 0,11 m,
    # friso de barras curtas debaixo da travessa de cima, e o pilar de pedra mais alto do que o guarda-corpo
    u_p = ES_U_INI - 0.05
    va, vb = E_V1 + 0.04, E_V0 - 0.04
    z0g, z1g = CHAO + 0.06, CHAO + 1.30
    for v_ in (va, vb):  # montantes do aro
        m.caixa_uv(u_p - 0.0075, u_p + 0.0075, v_ - 0.015, v_ + 0.015, z0g, z1g, mi("ferro"))
    for z_ in (z0g + 0.04, z1g - 0.17, z1g - 0.015):  # travessas: em baixo, a do friso e a de cima
        m.caixa_uv(u_p - 0.0075, u_p + 0.0075, va, vb, z_ - 0.015, z_ + 0.015, mi("ferro"))
    nb = max(2, int(round((vb - va) / 0.11)))
    for k in range(1, nb):
        v_ = va + (vb - va) * k / nb
        m.cilindro(W(u_p, v_), 0.008, z0g, z1g, mi("ferro"), k=5)
        m.cilindro(W(u_p, v_ - (vb - va) / nb / 2), 0.006, z1g - 0.17, z1g, mi("ferro"), k=5)  # friso
    # pilar de pedra no arranque do guarda-corpo, 0,35 × 0,35 m, c. 0,4 m acima dele
    m.caixa_uv(ES_U_INI - 0.02, ES_U_INI + 0.33, E_V2 - 0.025, E_V1 + 0.025, z_pe, g0 + 0.40, c)
    m.caixa_uv(ES_U_INI - 0.05, ES_U_INI + 0.36, E_V2 - 0.055, E_V1 + 0.055, g0 + 0.40, g0 + 0.48, mi("cantaria_lisa"))
    # soleira de pedra do portão
    m.caixa_uv(ES_U_INI - 0.25, ES_U_INI + 0.02, E_V1, E_V0, CHAO - 0.2, CHAO + 0.06, mi("cantaria_lisa"))
    ob = m.objeto("escada", "escada", MAT_E, GRUPOS["Torre"], uv=TEXM, vcor=patine_escada)
    uv_torre(ob)
    return ob


# ---------------------------------------------------------------- terreno, chão por classes, casas e árvores
# Volta 1 de 0.7 (7 dez. 2026): base redonda de 40 m; chão por classes nítidas (kit.chao, nunca a ortofoto), desenhado à mão
# sobre o render de cima do ref.glb (modelo3d/, alinhado ao LiDAR) e as fotografias 04, 05, 24, 25 e 26; casas pelas manchas de
# edifícios do LiDAR (classe 6, que coincide com o ref.glb) partidas pelas plantas do OSM, que estão desviadas até 5 m (a do
# bloco a poente entrava pelo largo da árvore).
from kit import chao, chao_blender  # noqa: E402
from kit.materiais import material as _material  # noqa: E402

XS_L = LXS  # centros das células do LiDAR (linha 0 = sul)


def P_uv(pts):
    """Polígono da cena a partir de pontos no referencial da torre (u, v)."""
    return shapely.Polygon([tuple(W(u, v)) for u, v in pts])


def mancha_poligonos(masc, alisar=0.35, simplificar=0.25, area_min=4.0):
    """Células verdadeiras de uma grelha do LiDAR (0,5 m) em polígonos alisados."""
    rr, cc = np.nonzero(masc)
    h = LPASSO / 2
    caixas = shapely.box(XS_L[cc] - h, XS_L[rr] - h, XS_L[cc] + h, XS_L[rr] + h)
    g = shapely.union_all(caixas)
    g = g.buffer(alisar, join_style="mitre").buffer(-2 * alisar, join_style="mitre").buffer(alisar, join_style="mitre")
    g = chao._so_poligonos(g.simplify(simplificar))
    return [p for p in getattr(g, "geoms", [g]) if p.area >= area_min]


# planta da torre e da escada (o chão passa por baixo; as casas não)
TORRE_PL = P_uv([(-A - 0.8, -B - 0.8), (A + 0.8, -B - 0.8), (A + 0.8, B + 0.8), (-A - 0.8, B + 0.8)]).union(
    P_uv([(ES_U_INI - 0.6, E_V2 - 0.3), (E_U2 + 0.3, E_V2 - 0.3), (E_U2 + 0.3, ES_V_TOPO + 0.6), (ES_U_INI - 0.6, ES_V_TOPO + 0.6)]))


def plantas_casas():
    """Plantas das casas: manchas de classe 6 do LiDAR mais de 2,5 m acima do MDT (fora da torre), partidas pelas plantas do
    OSM onde estas caem dentro da mancha; o resto da mancha fica como casa própria."""
    X, Y = np.meshgrid(XS_L, XS_L)
    m = (CLS == 6) & (MDS - MDT > 2.5) & (np.hypot(X, Y) < RAIO + 1.0)
    m = ndi.binary_opening(m, iterations=1)
    massa = shapely.union_all(mancha_poligonos(m)).difference(TORRE_PL.buffer(0.6))
    massa = massa.intersection(chao.disco(RAIO - 0.6, 180))
    # a ruela a SSE (fotos 24 e 12): no MDS os beirais das casas fecham-na quase toda (a classe 6 chega a u -0,5); no ref.glb e na
    # foto 24 o chão livre vai de c. u -2,1 (parede poente, com o passeio de lajes e a caleira) a c. u 2,2 (parede nascente)
    massa = massa.difference(P_uv(RUELA))
    # volta 2 (revisão 1, L07): a ponta poente da casa a sul do Terreiro (de u 3,1 a 7,5) enchia o lado direito da V01 (a câmara fica
    # a 1 m dela); na foto 01 vê-se ali o Terreiro aberto, com a casa branca a nascente ao fundo (beiral a c. 200 m)
    massa = massa.difference(P_uv(CASA_SE_CORTE))
    pecas = []
    osm = []
    for f in F["edificios"]:
        g = shapely.geometry.shape(f["geometria"]).buffer(0)
        if g.area < 6 or g.intersection(TORRE_PL).area > 0.3 * g.area:
            continue
        osm.append(g)
    usado = shapely.Polygon()
    for g in sorted(osm, key=lambda x: -x.area):
        q = g.difference(usado).intersection(massa)
        usado = usado.union(g)
        pecas += [p for p in getattr(q, "geoms", [q]) if isinstance(p, shapely.Polygon) and p.area > 8]
    resto = massa.difference(usado)
    pecas += [p for p in getattr(resto, "geoms", [resto]) if isinstance(p, shapely.Polygon) and p.area > 8]
    # tira as lascas estreitas que a diferença deixa
    out = []
    for p in pecas:
        p2 = p.buffer(-0.5, join_style="mitre").buffer(0.5, join_style="mitre")
        out += [q for q in getattr(p2, "geoms", [p2]) if isinstance(q, shapely.Polygon) and q.area > 20]
    # o quiosque da praça (mancha de 12 m²) tem volume próprio (quiosque())
    out = [q for q in out if q.distance(shapely.Point(QUIOSQUE)) > 2.5]
    # acabamento da volta 1: as paredes ficam 0,5 m para dentro da mancha do LiDAR, que é a dos beirais (no ref.glb e nas fotos 24
    # e 12 as paredes da ruela e do Terreiro estão 0,5 a 1 m para dentro da mancha; na V10 a casa poente tapava o cunhal da torre)
    out2 = []
    for q in out:
        q2 = q.buffer(-0.5, join_style="mitre")
        out2 += [x for x in getattr(q2, "geoms", [q2]) if isinstance(x, shapely.Polygon) and x.area > 15]
    # volta 3 (G19, G27): os prédios encostam ao embasamento da torre da Lapa sem o atravessar
    out3 = []
    for q in out2:
        q2 = q.difference(LAPA_PL.buffer(0.02, join_style="mitre"))
        out3 += [x for x in getattr(q2, "geoms", [q2]) if isinstance(x, shapely.Polygon) and x.area > 15]
    return out3


RUELA = [(-2.1, -42.0), (2.2, -42.0), (2.2, -14.5), (-2.1, -14.5)]
CASA_SE_CORTE = [(2.2, -27.0), (7.5, -27.0), (7.5, -14.5), (2.2, -14.5)]
# quiosque octogonal de ferro com cúpula, na praça a NNO (fotos 02 e 11; mancha de classe 6 do LiDAR e ref.glb)
QUIOSQUE = (-7.7, 32.9)


def quiosque(m):
    """Volume simples e cinzento do quiosque: corpo octogonal, alpendre largo e cúpula (L07)."""
    c = QUIOSQUE
    z0 = float(cota(*c))
    oct_ = lambda r, z: [(c[0] + r * math.cos(math.pi / 8 + k * math.pi / 4), c[1] + r * math.sin(math.pi / 8 + k * math.pi / 4)) for k in range(8)]
    # anéis ligados (vértices comuns): corpo, alpendre largo, tambor e cúpula
    aneis = [(1.7, z0 - 0.3), (1.7, z0 + 2.6), (2.9, z0 + 2.7), (2.9, z0 + 2.85), (1.3, z0 + 2.95), (1.3, z0 + 3.9), (1.6, z0 + 3.9)]
    for (r0, za), (r1, zb) in zip(aneis[:-1], aneis[1:]):
        a0, a1 = oct_(r0, 0), oct_(r1, 0)
        for k in range(8):
            j = (k + 1) % 8
            m.face([(*a0[k], za), (*a0[j], za), (*a1[j], zb), (*a1[k], zb)], 0)
    m.piramide(oct_(1.6, 0), z0 + 3.9, z0 + 5.6, 0)                  # cúpula (esquemática)


# chão: zonas traçadas à mão no referencial da torre (u para ENE, v para NNO), conferidas no render de cima do ref.glb
ZONAS_MUSGO = [
    # Terreiro do Castelo, à frente da face SSE: campo de cubos com musgo e erva (fotos 24 e 26), de uma faixa de lajes junto
    # à guarda da escada até à boca da ruela
    [(-4.6, -15.2), (10.5, -15.2), (10.5, -7.0), (-4.6, -7.0)],
    # ruela a SSE (a de onde se tira a foto 24): faixa central de cubos com musgo, passeio de lajes do lado poente
    [(-0.9, -41.0), (2.6, -41.0), (2.6, -15.2), (-0.9, -15.2)],
    # largo a NNO, ao pé da torre: campo escuro de cubos com musgo à volta da árvore (foto 25), até à faixa de lajes
    [(-12.0, 6.4), (2.4, 6.4), (2.4, 19.4), (-12.0, 19.4)],
]
# praça a norte (quiosque): campo claro de cubos pequenos (foto 25 em primeiro plano, foto 02)
ZONAS_CALCADA = [[(-30.0, 20.4), (2.4, 20.4), (2.4, 45.0), (-30.0, 45.0)]]
# Faixas de lajes que partem os campos de cubos em retícula (fotos 24, 25 e 26: c. 0,40 m de largura, campos de 4 a 7 m), no
# referencial da torre: (u0, v0, u1, v1) do eixo da faixa.
FAIXAS = [
    # largo a NNO (foto 25): faixas paralelas à face NNO e perpendiculares, e a diagonal que vem do padrão
    (-12.0, 12.6, 2.4, 12.6), (-12.0, 16.2, 2.4, 16.2), (-6.4, 6.4, -6.4, 19.4), (-9.6, 6.4, -9.6, 19.4),
    (-6.4, 9.5, -12.0, 13.2),
    # Terreiro (fotos 24 e 26): faixas transversais e a longitudinal junto ao passeio
    (-4.6, -10.4, 10.5, -10.4), (-4.6, -13.2, 10.5, -13.2), (3.6, -15.2, 3.6, -7.0),
    # ruela a SSE (foto 24): faixas transversais a cada c. 5 m
    (-0.9, -20.0, 2.6, -20.0), (-0.9, -25.0, 2.6, -25.0), (-0.9, -30.0, 2.6, -30.0), (-0.9, -35.0, 2.6, -35.0),
]
LARG_FAIXA = 0.40
# tampas e sumidouros de ferro (fotos 25 e 24): (u, v, comprimento, largura, ferrugem)
TAMPAS = [(-6.0, 24.5, 0.90, 0.65, False), (-15.5, 27.0, 0.90, 0.65, False), (-2.5, 30.5, 0.90, 0.65, False),
          (-11.0, 33.5, 0.90, 0.65, False), (-21.0, 23.5, 0.90, 0.65, False), (-0.5, 22.6, 0.60, 0.45, False),
          (1.2, -12.0, 0.80, 0.50, True), (7.5, -8.6, 0.80, 0.50, True), (0.8, -18.0, 0.70, 0.45, True),
          (-1.6, -26.0, 0.80, 0.30, True), (6.0, -14.4, 0.60, 0.40, True)]
TEXC = 6.0  # metros por imagem nas texturas do chão (1024 px: 5,9 mm por píxel; com 2048 px o GLB passava dos 6 MB)
PALETA_CHAO = {
    "lajeado": {"cor": (1, 1, 1), "metros": TEXC},   # M03 #828283 (fotos 24 e 05)
    "calcada": {"cor": (1, 1, 1), "metros": 3.0},    # cubos claros da praça a norte (foto 25); volta 4: 3 m por imagem
    "musgo": {"cor": (1, 1, 1), "metros": 4.0},      # M04 #6b7061 (fotos 24 e 25); volta 4: 4 m por imagem
}
COR_LAJE = (0.55, 0.555, 0.57)    # afinadas na vitrina (cores medidas: autoexame)
COR_CUBO_CLARO = (0.80, 0.80, 0.78)
COR_CUBO_MUSGO = (0.56, 0.59, 0.51)  # volta 5 (revisão 4, V10): c. 20 de luminosidade abaixo da volta 4 (0,68/0,70/0,65), M04
COR_MUSGO = (0.33, 0.44, 0.21)    # volta 2 (G16): musgo mais verde e saturado (foto 24), afinado na vitrina (M04)


def _fbm_p(n, semente, base=4, oit=4):
    """Ruído fractal periódico (repete com período n), 0..1."""
    r = np.random.default_rng(semente)
    f = np.fft.fftfreq(n)
    k2 = f[:, None] ** 2 + f[None, :] ** 2
    s_, amp, tot = np.zeros((n, n)), 1.0, 0.0
    for o in range(oit):
        sig = base * 2 ** o / n
        w = np.fft.ifft2(np.fft.fft2(r.standard_normal((n, n))) * np.exp(-k2 / (2 * sig ** 2))).real
        s_ += amp * w / w.std()
        tot += amp
        amp *= 0.5
    s_ = s_ / tot
    return (s_ - s_.min()) / (s_.max() - s_.min())


def _fiadas(n, metros, alt, comp, semente, jitter=0.0):
    """Aparelho em fiadas periódico: id de cada peça e distância à junta (m)."""
    r = np.random.default_rng(semente)
    m_px = n / metros
    hs, y = [], 0.0
    while y < metros - 1e-6:
        h = r.uniform(*alt)
        if metros - (y + h) < alt[0] * 0.7:
            h = metros - y
        hs.append(h)
        y += h
    cel = np.zeros((n, n), int)
    k, y = 0, 0.0
    for h in hs:
        y0, y1 = int(round(y * m_px)), int(round((y + h) * m_px))
        x = r.uniform(0, comp[1]) * m_px
        xf = x + n
        while x < xf - 1:
            w = r.uniform(*comp) * m_px
            if xf - (x + w) < comp[0] * 0.6 * m_px:
                w = xf - x
            xs = np.arange(int(round(x)), int(round(x + w))) % n
            cel[np.ix_(np.arange(y0, y1), xs)] = k
            k += 1
            x += w
        y += h
    if jitter:
        yy, xx = np.mgrid[0:n, 0:n]
        jx = ((_fbm_p(n, semente + 1, base=int(metros * 6)) - 0.5) * jitter * m_px).astype(int)
        jy = ((_fbm_p(n, semente + 2, base=int(metros * 6)) - 0.5) * jitter * m_px).astype(int)
        cel = cel[(yy + jy) % n, (xx + jx) % n]
    borda = np.zeros((n, n), bool)
    for dy, dx in ((0, 1), (1, 0)):
        d = cel != np.roll(np.roll(cel, dy, 0), dx, 1)
        borda |= d | np.roll(np.roll(d, -dy, 0), -dx, 1)
    return cel, ndi.distance_transform_edt(~borda) / m_px, k


def _voronoi(n, metros, lado, semente):
    """Calçada irregular (cubos de forma variável, de c. `lado` m): células de Voronoi periódicas."""
    r = np.random.default_rng(semente)
    m_px = n / metros
    k = int((metros / lado) ** 2)
    g = int(round(math.sqrt(k)))
    pts = (np.stack(np.meshgrid(np.arange(g), np.arange(g)), -1).reshape(-1, 2) + 0.5 + r.uniform(-0.38, 0.38, (g * g, 2))) * (n / g)
    reps = np.concatenate([pts + np.array([dx, dy]) * n for dx in (-1, 0, 1) for dy in (-1, 0, 1)])
    ids = np.tile(np.arange(len(pts)), 9)
    yy, xx = np.mgrid[0:n, 0:n]
    q = np.stack([xx.ravel(), yy.ravel()], 1)
    d, j = cKDTree(reps).query(q, k=2)
    cel = ids[j[:, 0]].reshape(n, n)
    dist = ((d[:, 1] - d[:, 0]) / 2).reshape(n, n) / m_px
    return cel, dist, len(pts)


def textura_chao(tipo, n=1024, metros=TEXC):
    """Texturas do chão, vistas de perto (G16): 'lajeado' = lajes retangulares de granito cinzento de 0,5–0,9 × 0,35–0,6 m com
    juntas largas escuras e erva nalgumas (fotos 04, 05, 24); 'musgo' = cubos de 9–10 cm em fiadas, com musgo verde nas juntas e
    manchas de musgo (fotos 24, 25); 'calcada' = cubos claros irregulares de 6–9 cm, quase brancos ao sol, juntas escuras (foto 25).
    Devolve (cor sRGB, relevo)."""
    r = np.random.default_rng({"lajeado": 5, "musgo": 6, "calcada": 7}[tipo])
    grao = _fbm_p(n, 11, base=int(metros * 40), oit=2)
    larga = _fbm_p(n, 12, base=max(2, int(metros / 2)))
    if tipo == "lajeado":
        cel, dist, k = _fiadas(n, metros, (0.35, 0.60), (0.50, 0.95), 21, jitter=0.012)
        tom = np.exp(r.normal(0, 0.07, k))[cel]
        junta = dist < 0.011
        base = np.array(COR_LAJE)
        t = base * (tom * (0.90 + 0.18 * grao) * (0.94 + 0.12 * larga))[..., None]
        manchas = _fbm_p(n, 13, base=int(metros * 3))
        t = t * (1 - 0.10 * np.clip((manchas - 0.6) * 4, 0, 1))[..., None]
        erva = (_fbm_p(n, 14, base=int(metros * 4)) > 0.62) & junta
        t = t * (1 - 0.16 * np.exp(-dist / 0.03))[..., None]          # volta 4: arestas gastas e sujas (como o kit.solo)
        t = np.where(junta[..., None], base * 0.40, t)
        musgo_j = (_fbm_p(n, 17, base=int(metros * 2)) > 0.50) & (dist < 0.02) & ~junta   # musgo a orlar as juntas (foto 24)
        t = np.where(musgo_j[..., None], t * 0.6 + np.array(COR_MUSGO) * 0.4, t)
        t = np.where(erva[..., None], np.array(COR_MUSGO) * 1.1, t)
        rel = np.sqrt(np.clip(dist / 0.03, 0, 1)) * (~junta) - 0.3 * junta
    elif tipo == "musgo":
        # volta 4 (pedido do Tiago de 9 dez. 2026): os cubos são os da calçada do kit (kit.solo.textura_calcada_fiadas: cubos
        # de granito irregulares, fiadas onduladas, cada cubo com o seu tom, topo abaulado e arestas gastas), a 4 m por imagem
        # (24 px por cubo de 9,5 cm, antes 15), e por cima o musgo de Braga: verde nas juntas e em manchas (fotos 24, 25)
        tk, ak = solo.textura_calcada_fiadas(n=n, metros=metros, lado=0.095, semente=31)
        # juntas de musgo largas (c. 2,3 cm: a areia do kit, 1,2 cm, e as arestas gastas), como na volta 2: com juntas finas
        # os cubos esborratavam-se ao longe (mipmaps) e o campo lia-se cinzento liso (V10)
        junta = ak < 0.62
        base = np.array(COR_CUBO_MUSGO)
        t = tk * base * (0.94 + 0.12 * larga)[..., None]
        musgo = _fbm_p(n, 15, base=int(metros * 2))
        cob = np.clip((musgo - 0.45) * 2.5, 0, 1)[..., None]           # manchas de musgo por cima dos cubos
        cob = np.clip((musgo - 0.38) * 2.2, 0, 1)[..., None]           # volta 5: mais musgo (verde da 0.8, foto 24)
        t = t * (1 - 0.45 * cob) + np.array(COR_MUSGO) * 0.45 * cob
        borda = (ak < 0.35) & ~junta                                     # o musgo sobe um pouco às arestas dos cubos
        t = np.where((borda & (musgo > 0.40))[..., None], t * 0.55 + np.array(COR_MUSGO) * 0.45, t)
        t = np.where(junta[..., None], np.array(COR_MUSGO) * (0.45 + 0.30 * grao)[..., None], t)  # volta 5: junta escura
        rel = np.clip(ak, -0.4, 1.2)
        return np.clip(t, 0, 1), ndi.gaussian_filter(rel, 0.6, mode="wrap")
    else:
        # volta 4: cubos claros e pequenos da praça a norte (foto 25 em primeiro plano) com a calçada do kit
        tk, ak = solo.textura_calcada_fiadas(n=n, metros=metros, lado=0.075, semente=33)
        junta = ak < -0.15
        base = np.array(COR_CUBO_CLARO)
        t = tk * base * (0.95 + 0.10 * larga)[..., None]
        musgo = (_fbm_p(n, 16, base=int(metros * 3)) > 0.52) & junta   # volta 5 (V04): c. 15 % das juntas com erva (antes 0,66)
        t = np.where(junta[..., None], base * 0.50, t)
        t = np.where(musgo[..., None], np.array(COR_MUSGO) * 1.4, t)
        rel = np.clip(ak, -0.4, 1.2)
        return np.clip(t, 0, 1), ndi.gaussian_filter(rel, 0.6, mode="wrap")
    return np.clip(t, 0, 1), ndi.gaussian_filter(rel.astype(float), 0.8, mode="wrap")


def materiais_chao():
    for nome in ("lajeado", "calcada", "musgo"):
        chave = f"chao_{nome}"
        if chave in MATS:
            continue
        mt = PALETA_CHAO[nome]["metros"]
        t, a_ = textura_chao(nome, metros=mt)
        # volta 4: relevo dos cubos mais forte (0,9, como no kit.solo), para as juntas se lerem de lado
        forca, rel = (0.7, mt * 0.6) if nome == "lajeado" else (0.9, 4.0)
        _material(chave, (1, 1, 1), 0.95, imagem(chave, t), vcor=True, normal=imagem(f"{chave}_n", normais(_meia(a_), rel)), forca=forca)
        MATS[chave]["metros"] = mt
    if "ferro_tampa" not in MATS:
        _material("ferro_tampa", (0.30, 0.30, 0.31), 0.6)
        _material("ferro_ferrugem", (0.22, 0.18, 0.15), 0.7)


def classes_chao(casas):
    dom = chao.disco(RAIO)
    livre = dom.difference(shapely.union_all(casas))
    faixas = shapely.union_all([shapely.LineString([tuple(W(u0, v0)), tuple(W(u1, v1))]).buffer(LARG_FAIXA / 2, cap_style="flat")
                                for u0, v0, u1, v1 in FAIXAS])
    cl = {
        "faixas": faixas.intersection(livre),
        "musgo": shapely.union_all([P_uv(z) for z in ZONAS_MUSGO]).intersection(livre),
        "calcada": shapely.union_all([P_uv(z) for z in ZONAS_CALCADA]).intersection(livre),
    }
    # tudo o resto do chão pedonal é lajeado de granito (passeios, faixas, Rua do Castelo, à volta da torre e da escada)
    cl["lajeado"] = dom
    cl = chao.resolver(cl, ordem=["faixas", "musgo", "calcada", "lajeado"], dentro=dom)
    cl["lajeado"] = cl["lajeado"].union(cl.pop("faixas", shapely.Polygon()))
    return chao.preencher(cl, dom, omissao="lajeado")


def uv_chao(ob, metros=TEXC):
    """UV do chão no referencial da torre (as fiadas das lajes e dos cubos seguem as faces da torre, como nas fotos)."""
    me = ob.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    p = co[lv]
    u = p[:, 0] * EU[0] + p[:, 1] * EU[1]
    v = p[:, 0] * EV[0] + p[:, 1] * EV[1]
    me.uv_layers.active.data.foreach_set("uv", (np.stack([u, v], 1) / metros).astype(np.float32).ravel())


def lancis(classes, Zf, xs, casas=()):
    """Lancis de granito (0,15 m de largura) dos campos de cubos (fotos 24, 25 e 26). Volta 2 (revisão 1, G15): uma só fiada, 2 cm
    acima do chão e só nos limites reais (junto às casas e à escada); até à volta 1 corriam à volta de todos os campos, 5 cm acima,
    e liam-se como uma grelha de lancis duplos."""
    m = Malha()
    lim = shapely.union_all(list(casas) + [TORRE_PL]).buffer(1.2) if len(casas) else TORRE_PL.buffer(1.2)
    for n in ("musgo", "calcada"):
        g = classes.get(n)
        if g is None or g.is_empty:
            continue
        for p in getattr(g, "geoms", [g]):
            anel = p.exterior
            k = max(4, int(anel.length / 0.5))
            pts = np.array([anel.interpolate(i / k, normalized=True).coords[0] for i in range(k)])
            if abs(np.hypot(pts[:, 0], pts[:, 1]).max()) > RAIO - 0.3:
                pts = pts[np.hypot(pts[:, 0], pts[:, 1]) < RAIO - 0.3]
            for a, b in zip(pts, np.roll(pts, -1, 0)):
                if np.hypot(*(b - a)) > 0.8:  # salta os troços cortados pela borda
                    continue
                if not lim.contains(shapely.Point(*((a + b) / 2))):
                    continue
                d = unit(b - a)
                nn = np.array([-d[1], d[0]]) * 0.075
                q = [a - nn, b - nn, b + nn, a + nn]
                z = chao._bilinear(xs, Zf, np.array([x[0] for x in q]), np.array([x[1] for x in q]))
                m.prisma(q, z - 0.1, z + 0.02, 0)
    if m.v:
        ob = m.objeto("Chao_lancis", "caminhos", ["chao_lajeado"], GRUPOS["Terreno"], uv=None, vcor=lambda c: np.full((len(c), 3), 1.0))
        uv_chao(ob, TEXC / 4)  # lancil: a pedra do lajeado, com peças à escala de um lancil
        return ob


def tampas(Zf, xs):
    """Tampas de ferro escuras na calçada da praça e sumidouros ferrugentos no Terreiro e na ruela (G16), 3 cm acima do chão."""
    m = Malha()
    for (u, v, cmp_, lrg, ferr) in TAMPAS:
        q = [W(u - cmp_ / 2, v - lrg / 2), W(u + cmp_ / 2, v - lrg / 2), W(u + cmp_ / 2, v + lrg / 2), W(u - cmp_ / 2, v + lrg / 2)]
        if max(np.hypot(*x) for x in q) > RAIO - 0.5:
            continue
        z = float(chao._bilinear(xs, Zf, np.array([x[0] for x in q]), np.array([x[1] for x in q])).mean())
        zt_ = z - 0.008 if ferr else z + 0.010  # os sumidouros ficam rebaixados, com a grelha por cima (sem faces a menos de 1,5 cm)
        m.prisma(q, z - 0.05, zt_, 1 if ferr else 0)  # rente ao chão (na 1.ª volta liam-se como tábuas soltas)
        # volta 2 (G16): moldura de granito à volta (6 cm) e, nos sumidouros, a grelha (barras escuras)
        e_ = 0.06
        fo = [W(u + x_, v + y_) for x_, y_ in ((-cmp_ / 2 - e_, -lrg / 2 - e_), (cmp_ / 2 + e_, -lrg / 2 - e_), (cmp_ / 2 + e_, lrg / 2 + e_), (-cmp_ / 2 - e_, lrg / 2 + e_))]
        fi = [W(u + x_, v + y_) for x_, y_ in ((-cmp_ / 2, -lrg / 2), (cmp_ / 2, -lrg / 2), (cmp_ / 2, lrg / 2), (-cmp_ / 2, lrg / 2))]
        for k_ in range(4):  # anel da moldura: topo, lado de fora e lado de dentro
            j_ = (k_ + 1) % 4
            m.face([(*fo[k_], z + 0.018), (*fo[j_], z + 0.018), (*fi[j_], z + 0.018), (*fi[k_], z + 0.018)], 2)
            m.face([(*fo[k_], z - 0.05), (*fo[j_], z - 0.05), (*fo[j_], z + 0.018), (*fo[k_], z + 0.018)], 2)
            m.face([(*fi[j_], zt_), (*fi[k_], zt_), (*fi[k_], z + 0.018), (*fi[j_], z + 0.018)], 2)
        if ferr:
            k_ = max(3, int(cmp_ / 0.07))
            for i_ in range(k_):
                a_ = -cmp_ / 2 + (i_ + 0.5) * cmp_ / k_
                m.face([(*W(u + a_ - 0.012, v - lrg / 2), z + 0.012), (*W(u + a_ + 0.012, v - lrg / 2), z + 0.012),
                        (*W(u + a_ + 0.012, v + lrg / 2), z + 0.012), (*W(u + a_ - 0.012, v + lrg / 2), z + 0.012)], 0)  # barras de ferro sobre o fundo ferrugento
    if m.v:
        m.objeto("Chao_tampas", "caminhos", ["ferro_tampa", "ferro_ferrugem", "granito_padrao"], GRUPOS["Terreno"], uv=1.0)


def construir_terreno(casas):
    passo = 0.5
    xs = np.arange(-RAIO - 1.0, RAIO + 1.0 + 1e-6, passo)
    X, Y = np.meshgrid(xs, xs)
    Z = cota(X, Y)
    classes = classes_chao(casas)
    # o chão é todo pavimentado: alisa-se o ruído do MDT (pessoas, bancos, carros)
    Z = chao.aplanar(xs, Z, list(classes.values()), sigma=1.0)
    materiais_chao()
    pecas = chao.malhas(classes, xs, Z, raio=RAIO)
    obs = chao_blender.objetos(pecas, pai=GRUPOS["Terreno"], paleta=PALETA_CHAO)
    for nome_, o in obs.items():
        o["elemento"] = "caminhos"
        uv_chao(o, PALETA_CHAO.get(nome_, {}).get("metros", TEXC))
    MEDIDAS["chao"] = {n: {"area_m2": round(float(g.area), 1)} for n, g in classes.items()}
    lancis(classes, Z, xs, casas)
    tampas(Z, xs)
    # base redonda de museu: saia e fundo
    anel = chao.borda_disco(xs, Z, RAIO)
    fundo = float(anel[:, 2].min()) - 3.0
    k = len(anel)
    verts = anel.tolist() + [[p[0], p[1], fundo] for p in anel]
    fs = [[i, (i + 1) % k, k + (i + 1) % k, k + i] for i in range(k)]
    fs.append(list(range(2 * k - 1, k - 1, -1)))
    mb = bpy.data.meshes.new("base")
    mb.from_pydata(verts, [], fs)
    mb.update()
    mb.materials.append(MATS["base"])
    ob = bpy.data.objects.new("Base", mb)
    bpy.context.scene.collection.objects.link(ob)
    ob.parent = GRUPOS["Terreno"]
    return Z


def construir_envolvente(casas):
    """Casas vizinhas em volumes simples e num só cinzento: planta (LiDAR + OSM), cornija e cume medidos no MDS, telhado de
    águas até ao cume por recuo da planta."""
    m = Malha()
    n = 0
    for p in casas:
        p = p.simplify(0.9)  # paredes direitas: a mancha do LiDAR tem os degraus das células de 0,5 m
        if not isinstance(p, shapely.Polygon) or p.area < 8:
            continue
        interior = p.buffer(-0.6)
        if interior.is_empty:
            interior = p
        minx, miny, maxx, maxy = interior.bounds
        gx, gy = np.meshgrid(np.arange(minx, maxx, 0.5), np.arange(miny, maxy, 0.5))
        dentro = shapely.contains_xy(interior, gx.ravel(), gy.ravel())
        if dentro.sum() < 4:
            continue
        zs = amostra(MDS, gx.ravel()[dentro], gy.ravel()[dentro])
        zt = amostra(MDT, p.exterior.xy[0], p.exterior.xy[1])
        chao_ = float(np.percentile(zt, 10))
        cume = float(np.percentile(zs, 92))
        cornija = float(np.percentile(zs, 25))
        if cume - chao_ < 2.5:
            continue
        cornija = min(max(cornija, chao_ + 2.6), cume - 0.4)
        base = np.array(p.exterior.coords)[:-1]
        if not shapely.Polygon(base).exterior.is_ccw:
            base = base[::-1]
        m.prisma(base, chao_ - 0.5, cornija, 0, topo=False)
        rec = (cume - cornija) / math.tan(math.radians(28))
        top = shapely.Polygon(base).buffer(-rec, join_style="mitre")
        if top.is_empty or top.geom_type != "Polygon" or rec < 0.3:
            m.face([(*q, cornija) for q in base], 0)
        else:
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
        n += 1
    quiosque(m)
    print("casas", n)
    MEDIDAS["casas"] = n
    return m.objeto("envolvente", "envolvente", ["cinza_viz"], GRUPOS["Envolvente"], uv=2.0)


# A árvore grande a NO da torre (tília podada em candelabro). Ponto de controlo da volta 1: na 0.6 e na fase forma a copa era um
# cacho de esferas enormes, soltas (o técnico contava 9 a flutuar), que tapava meia torre na V04. Agora, como na foto 25 (V04) e
# no ref.glb (V09): tronco grosso e musgoso (c. 0,5 m) a 3 m da face NNO, com o banco circular de pedra; abre a c. 4,3 m em cinco
# braços grossos, com ramos por cima; copa compacta de c. 9 m de diâmetro, deitada para NO (o centro da copa do ref.glb fica em
# u c. -4, v c. 12-13), até c. 206,5 m (15 m acima do chão; no ref.glb 207). A copa é uma só malha com textura de folhagem com
# recortes (alpha MASK): de cima lê-se compacta (V09) e do largo deixa ver a torre pelos vazios, como a árvore da foto 25.
ARV_TRONCO = (-1.0, 8.0)      # (u, v): 3 m à frente da face NNO, um pouco a poente do eixo (fotos 19 e 25; V04)
ARV_COPA = (-3.9, 13.9)       # centro da copa (u, v), ref.glb (V09; acabamento: 1,8 m mais para NO, como no render de cima)
ARV_RAIO = (5.8, 5.6, 4.6)    # semieixos da copa (u, v, z), m (volta 2, G14: c. 11-12 m de diâmetro, como no ref.glb; até aqui 8,8 m)
ARV_FOLGA = 1.0 + 0.1         # folga mínima da copa à torre e aos balcões (G14: 1,0 m)


def _icosfera(sub=2):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1.0)
    v0 = np.array([x.co[:] for x in bm.verts])
    f0 = [[x.index for x in fa.verts] for fa in bm.faces]
    bm.free()
    return v0, f0


def dist_torre(xy):
    """Distância (m) de pontos da cena ao volume da torre com os balcões (quadrado de (A+PB) × (B+PB))."""
    uv = np.stack([xy[:, 0] * EU[0] + xy[:, 1] * EU[1], xy[:, 0] * EV[0] + xy[:, 1] * EV[1]], 1)
    du = np.maximum(np.abs(uv[:, 0]) - (A + PB), 0)
    dv = np.maximum(np.abs(uv[:, 1]) - (B + PB), 0)
    return np.hypot(du, dv)


def _ramo(V, Fc, C, a, b, r0, r1, cor, k=7, U=None, v0=0.0, ru=None):
    """Troço de ramo (tronco de cone). Com U (volta 4), vértices da costura duplicados e UV da casca: u à volta (c. 0,45 m
    por imagem), v ao longo do ramo a partir de v0 (1,5 m por imagem); devolve o v do fim."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ax = unit(b - a)
    p1 = unit(np.cross(ax, [0, 0, 1]) if abs(ax[2]) < 0.99 else np.array([1.0, 0, 0]))
    p2 = np.cross(ax, p1)
    i0 = len(V)
    kk = k + 1 if U is not None else k
    v1 = v0 + float(np.linalg.norm(b - a)) / CASCA_M[1]
    if ru is None:  # repetições à volta: as mesmas em todos os troços de uma curva (os vértices das juntas coincidem)
        ru = max(1, round(2 * math.pi * max(r0, 0.05) / CASCA_M[0]))
    for j in range(kk):
        ang = 2 * math.pi * j / k
        o = p1 * math.cos(ang) + p2 * math.sin(ang)
        V.append(tuple(a + o * r0))
        V.append(tuple(b + o * r1))
        if U is not None:
            U.append((ru * j / k, v0))
            U.append((ru * j / k, v1))
    for j in range(k):
        jj = j + 1 if U is not None else (j + 1) % k
        Fc.append([i0 + 2 * j, i0 + 2 * jj, i0 + 2 * jj + 1, i0 + 2 * j + 1])
    Fc.append([i0 + 2 * j + 1 for j in range(k)])  # tampa de cima
    C.extend([cor] * (2 * kk))
    return v1


def _curva(V, Fc, C, a, b, ctrl, r0, r1, cor, n=4, k=7, U=None, v0=0.0):
    """Ramo curvo (volta 2, G14): curva de Bézier quadrática de a a b com o ponto de controlo ctrl, em n troços."""
    a, b, ctrl = (np.asarray(x, float) for x in (a, b, ctrl))
    ts = np.linspace(0, 1, n + 1)
    pts = [(1 - t) ** 2 * a + 2 * (1 - t) * t * ctrl + t ** 2 * b for t in ts]
    ru = max(1, round(2 * math.pi * max(r0, 0.05) / CASCA_M[0]))
    for i in range(n):
        v0 = _ramo(V, Fc, C, pts[i], pts[i + 1], r0 + (r1 - r0) * ts[i], r0 + (r1 - r0) * ts[i + 1], cor, k=k, U=U, v0=v0, ru=ru)
    return v0


# Casca da tília (volta 4, pedido do Tiago de 9 dez. 2026): até aqui o tronco e os braços eram só cor por vértice, lisos. Agora
# têm uma textura de casca (fissuras verticais estreitas e cristas achatadas, como a casca velha da tília, e manchas de líquen),
# de média 1, multiplicada pela cor por vértice (musgo verde-escuro no tronco e nos braços grossos, casca nos ramos: foto 25).
CASCA_M = (0.45, 1.5)   # metros por imagem: à volta e ao longo do ramo
CASCA_MEDIA = 0.70


def textura_casca(n=512):
    r = np.random.default_rng(83)
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    # cristas: ruído esticado ao longo do ramo (eixo v = linhas da imagem), com fissuras onde ele cai
    g = _fbm_p(n, 84, base=3, oit=4)
    est = ndi.gaussian_filter(_fbm_p(n, 85, base=14, oit=3), (n / 30, 0.8), mode="wrap")  # esticado ao longo de v
    est = (est - est.min()) / (est.max() - est.min())
    fiss = np.clip((0.42 - est) / 0.12, 0, 1)
    liquen = np.clip((_fbm_p(n, 86, base=5) - 0.62) * 5, 0, 1)
    t = np.ones((n, n, 3)) * (0.92 + 0.22 * g)[..., None] * (1 - 0.55 * fiss)[..., None]
    t = t * (1 - 0.5 * liquen[..., None]) + np.array([1.35, 1.40, 1.15]) * 0.5 * liquen[..., None]
    t = t * (CASCA_MEDIA / t.reshape(-1, 3).mean(0))   # média CASCA_MEDIA (a cor por vértice divide-se por ela)
    alt = 1 - fiss + 0.15 * g
    return np.clip(t, 0, 1), alt


COR_TILIA = (0.27, 0.36, 0.16)   # verde de verão da tília (média da textura de folhagem até à volta 3)


TILIA_DENS = 0.38   # volta 5: 0,38 (era 0,32: copa compacta, revisão 4). Vazios da folhagem (o kit usa 0,46; com a casca dupla da copa via-se o céu em pintas brancas)


def material_copa():
    """Volta 4: a folhagem da tília passa a ser a do kit (kit.arvores.textura_folhagem: folhas de 4-8 cm em tufos de 20-40 cm,
    cada folha com o seu tom e mais clara de um lado, folhas de trás escuras e vazios entre tufos), c. 2 m por imagem, com menos
    vazios (TILIA_DENS). Até à volta 3 era um ruído fractal recortado a 3 x 2 repetições na copa inteira (c. 12 m por imagem:
    manchas, não folhas). Os nós são os do kit.arvores.material_folhagem; o nome é o do kit, para a árvore pequena do LiDAR
    (kit.arvores.plantar) usar o mesmo material."""
    nome = "arvore_copa_folhosa"
    if nome in MATS:
        return MATS[nome]
    mt = bpy.data.materials.new(nome)
    mt.use_nodes = True
    nt = mt.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    arr = kit_arvores.textura_folhagem("folhosa", n=512, cor=COR_TILIA, densidade=TILIA_DENS)
    # volta 5 (revisão 4): a copa lia-se como uma sebe de um só verde; três tons em manchas de c. 0,7 m (desvio c. 15 %
    # na luminosidade), uns mais claros e amarelados, outros mais escuros
    mancha = _fbm_p(512, 41, base=3)
    k = (0.85 + 0.30 * mancha)[..., None]
    arr[..., :3] = np.clip(arr[..., :3] * k * np.where(mancha > 0.6, 1.0, 0.0)[..., None] * np.array([1.06, 1.04, 0.90])
                           + arr[..., :3] * k * np.where(mancha > 0.6, 0.0, 1.0)[..., None], 0, 1)
    h, w, _ = arr.shape
    img = bpy.data.images.new(nome, w, h, alpha=True)
    img.pixels.foreach_set(arr.astype(np.float32).ravel())
    img.file_format = "PNG"
    img.pack()
    ti = nt.nodes.new("ShaderNodeTexImage")
    ti.image = img
    va = nt.nodes.new("ShaderNodeVertexColor")
    va.layer_name = "Col"
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = 1.0
    nt.links.new(ti.outputs["Color"], mix.inputs[6])
    nt.links.new(va.outputs["Color"], mix.inputs[7])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])
    gt = nt.nodes.new("ShaderNodeMath")
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = 0.5
    nt.links.new(ti.outputs["Alpha"], gt.inputs[0])
    nt.links.new(gt.outputs[0], bsdf.inputs["Alpha"])
    bsdf.inputs["Roughness"].default_value = 0.9
    mt.use_backface_culling = False
    try:
        mt.surface_render_method = "DITHERED"
    except Exception:
        pass
    MATS[nome] = mt
    return mt


def material_casca():
    if "arvore_casca" not in MATS:
        t, a_ = textura_casca()
        material("arvore_casca", (1, 1, 1), 0.95, imagem("arvore_casca", t), vcor=True,
                 normal=imagem("arvore_casca_n", normais(a_, 3.0)), forca=0.9)
    return MATS["arvore_casca"]


def arvore_grande(V, Fc, C, casas):
    """Tronco, braços e ramos da tília (cor por vértice) em V/Fc/C; a copa vai para um objeto próprio (folhagem com recortes).
    Devolve a posição e a cota do tronco."""
    t = W(*ARV_TRONCO)
    zt = float(cota(t[0], t[1]))
    cen = W(*ARV_COPA)
    zc = zt + 11.0
    # musgo verde-escuro no tronco (foto 25); cores por vértice em linear, a dividir pela média da textura da casca (volta 4)
    tronco = tuple(c / CASCA_MEDIA for c in (0.075, 0.090, 0.045))
    casca = tuple(c / CASCA_MEDIA for c in (0.13, 0.115, 0.09))
    V, Fc, C, U = [], [], [], []   # volta 4: a tília vai para um objeto próprio, com UV da casca
    z_ram = zt + 4.3
    # volta 2 (G14): tronco de c. 0,8 m de diâmetro na base (foto 25), um pouco torto
    _curva(V, Fc, C, (t[0], t[1], zt - 0.3), (t[0] + 0.15, t[1] + 0.10, z_ram + 0.3), (t[0] - 0.12, t[1] + 0.05, zt + 2.0),
           0.40, 0.30, tronco, n=3, k=12, U=U)
    # cinco braços em candelabro, a abrir do topo do tronco para a periferia da copa (mais para NO, para longe da torre)
    alvos = []
    for k_ in range(5):
        ang = math.radians(115 + 72 * k_)      # em uv: 0° = ENE, 90° = NNO
        du, dv = math.cos(ang), math.sin(ang)
        pu = ARV_COPA[0] + 0.55 * ARV_RAIO[0] * du
        pv = ARV_COPA[1] + 0.55 * ARV_RAIO[1] * dv
        alvos.append((pu, pv, zc - 0.5 + 1.2 * (k_ % 2)))
    for k_, (pu, pv, pz) in enumerate(alvos):
        q = W(pu, pv)
        if dist_torre(np.array([q]))[0] < ARV_FOLGA + 0.6:
            continue
        # joelho do candelabro: o braço sai quase na horizontal c. 1,4 m e depois sobe (fotos 19 e 25)
        dxy = unit(np.array(q) - np.array(t))
        jo = np.array([t[0] + dxy[0] * 1.4, t[1] + dxy[1] * 1.4, z_ram + 0.9 + 0.3 * (k_ % 2)])
        # volta 2 (G14): braços curvos (Bézier): saem quase na horizontal e curvam para cima, em candelabro
        t0 = np.array([t[0] + 0.15, t[1] + 0.10, z_ram])
        _curva(V, Fc, C, t0, jo, t0 + np.array([dxy[0] * 1.1, dxy[1] * 1.1, 0.15]), 0.24, 0.17, tronco, n=3, U=U)
        _curva(V, Fc, C, jo, (q[0], q[1], pz), jo + np.array([dxy[0] * 0.6, dxy[1] * 0.6, 0.4 * (pz - jo[2])]) + np.array([0, 0, 0.3]),
               0.17, 0.08, casca, n=4, U=U)
        # ramos finos por cima de cada braço, a subir em leque
        for j in range(4):
            a_ = math.radians(90 * j + 30)
            e = np.array([q[0] + 1.6 * math.cos(a_), q[1] + 1.6 * math.sin(a_), pz + 2.6])
            if dist_torre(e[None, :2])[0] < ARV_FOLGA + 0.6:
                continue
            _ramo(V, Fc, C, (q[0], q[1], pz - 0.1), e, 0.07, 0.03, casca, k=5, U=U)
        for j in range(2):  # ramos que saem do joelho
            a_ = math.atan2(dxy[1], dxy[0]) + (0.9 if j else -0.9)
            e = np.array([jo[0] + 1.8 * math.cos(a_), jo[1] + 1.8 * math.sin(a_), jo[2] + 2.4])
            if dist_torre(e[None, :2])[0] >= ARV_FOLGA + 0.6:
                _ramo(V, Fc, C, jo, e, 0.08, 0.035, casca, k=5, U=U)
    # copa: uma malha (icosfera deformada por ruído largo), com a base um pouco achatada
    v0, f0 = _icosfera(4)
    nrm = v0 / np.linalg.norm(v0, axis=1, keepdims=True)
    ru = 1 + 0.16 * (fbm(v0[:, 0] * 3 + 5, v0[:, 1] * 3 + v0[:, 2] * 2, 1.2, 21) - 0.5) * 2 \
        + 0.06 * (fbm(v0[:, 0] * 9, v0[:, 1] * 9 + v0[:, 2] * 5, 1.0, 22) - 0.5) * 2
    lu = v0[:, 0] * ARV_RAIO[0] * ru
    lv = v0[:, 1] * ARV_RAIO[1] * ru
    lz = v0[:, 2] * ARV_RAIO[2] * ru
    lz = np.where(lz < -0.55 * ARV_RAIO[2], -0.55 * ARV_RAIO[2] + (lz + 0.55 * ARV_RAIO[2]) * 0.35, lz)  # base achatada
    xy = np.stack([EU[0] * (ARV_COPA[0] + lu) + EV[0] * (ARV_COPA[1] + lv), EU[1] * (ARV_COPA[0] + lu) + EV[1] * (ARV_COPA[1] + lv)], 1)
    d = dist_torre(xy)
    puxa = np.clip(ARV_FOLGA + 0.2 - d, 0, None)[:, None]
    if puxa.any():
        xy = xy + unit_rows(xy - np.array(W(0, 0))[None]) * puxa
    Vc = np.column_stack([xy, zc + lz])
    # volta 2 (G14): uma segunda casca por dentro (80 %), com os recortes desencontrados, para a copa ganhar massa
    cen3 = np.array([*W(*ARV_COPA), zc])
    Vi = cen3 + (Vc - cen3) * 0.80
    Vi[:, 2] += 0.3
    nf0 = len(v0)
    Vc = np.vstack([Vc, Vi])
    f0 = f0 + [[i_ + nf0 for i_ in fa] for fa in f0]
    nrm = np.vstack([nrm, nrm[:, [1, 0, 2]] * np.array([1, -1, 1])])
    # cor por vértice: mais escura por baixo e para dentro da sombra, mais clara no alto ao sol
    tt = np.clip((Vc[:, 2] - (zc - ARV_RAIO[2])) / (2 * ARV_RAIO[2]), 0, 1)
    Cc = np.ones((len(Vc), 3)) * (0.55 + 0.6 * tt)[:, None]
    # UV esféricas (a folhagem repete 3 × 2 vezes à volta)
    lon = np.arctan2(nrm[:, 1], nrm[:, 0]) / (2 * math.pi) + 0.5
    lat = np.arcsin(np.clip(nrm[:, 2], -1, 1)) / math.pi + 0.5
    me = bpy.data.meshes.new("arvores_copa")
    me.from_pydata(Vc.tolist(), [], f0)
    me.update()
    me.materials.append(material_copa())
    uvl = me.uv_layers.new(name="UVMap")
    lv_ = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv_)
    # volta 4: a folhagem do kit cobre c. 2 m por imagem: 16 repetições à volta (perímetro c. 36 m) e 7 de baixo a cima
    KU, KV = 16.0, 7.0
    uvv = np.stack([lon[lv_] * KU, lat[lv_] * KV], 1)
    # costura da longitude: cada face com u contínuo
    lt = np.empty(len(me.polygons), np.int32)
    me.polygons.foreach_get("loop_total", lt)
    for pi, pg in enumerate(me.polygons):
        ls = list(pg.loop_indices)
        us = uvv[ls, 0]
        if us.max() - us.min() > KU / 2:
            uvv[ls, 0] = np.where(us < KU / 2, us + KU, us)
    uvl.data.foreach_set("uv", uvv.astype(np.float32).ravel())
    at = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    at.data.foreach_set("color", np.concatenate([Cc, np.ones((len(Cc), 1))], 1).astype(np.float32).ravel())
    me.shade_smooth()
    ob = bpy.data.objects.new("arvores_copa", me)
    bpy.context.scene.collection.objects.link(ob)
    ob["elemento"] = "vegetacao"
    ob.parent = GRUPOS["Vegetacao"]
    # tronco, braços e ramos da tília. O nome ordena-o antes de "arvores_copa" no glTF: o tecnico.py lê os nós ao contrário e
    # agrupa as peças de cada árvore a partir da primeira que encontra; a partir de um ramo solto (raio 1 m) não chega à copa
    me_t = bpy.data.meshes.new("arvores_casca_tilia")
    me_t.from_pydata(V, [], Fc)
    me_t.update()
    me_t.materials.append(material_casca())
    lv_ = np.empty(len(me_t.loops), np.int32)
    me_t.loops.foreach_get("vertex_index", lv_)
    me_t.uv_layers.new(name="UVMap").data.foreach_set("uv", np.array(U, np.float32)[lv_].ravel())
    at = me_t.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    at.data.foreach_set("color", np.concatenate([np.array(C), np.ones((len(C), 1))], 1).astype(np.float32).ravel())
    me_t.shade_smooth()
    ob = bpy.data.objects.new("arvores_casca_tilia", me_t)
    bpy.context.scene.collection.objects.link(ob)
    ob["elemento"] = "vegetacao"
    ob.parent = GRUPOS["Vegetacao"]
    MEDIDAS["arvore_copa"] = {"centro_uv": list(ARV_COPA), "diametro_m": round(float(2 * ARV_RAIO[0]), 1),
                              "topo": round(float(Vc[:, 2].max()), 2), "folga_torre_m": round(float(dist_torre(Vc[:, :2]).min()), 2)}
    return t, zt


def unit_rows(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)


def banco_arvore(t, zt):
    """Banco circular de pedra à volta do tronco (foto 25: c. 3,8 m de diâmetro, assento a 0,45 m) sobre um estrado baixo de
    lajes."""
    m = Malha()
    m.cilindro(t, 2.6, zt - 0.2, zt + 0.10, 0, k=32)                       # estrado de lajes
    # volta 2 (G14): pé do banco recolhido e assento saliente a 0,45 m (foto 25), em vez do anel maciço de 0,55 m
    for r_ext, r_int, z0_, z1 in ((1.82, 1.62, zt + 0.10, zt + 0.40), (1.98, 1.48, zt + 0.40, zt + 0.47)):
        a = np.linspace(0, 2 * math.pi, 33)
        for a0, a1 in zip(a[:-1], a[1:]):
            q = [(t[0] + r_int * math.cos(a0), t[1] + r_int * math.sin(a0)), (t[0] + r_ext * math.cos(a0), t[1] + r_ext * math.sin(a0)),
                 (t[0] + r_ext * math.cos(a1), t[1] + r_ext * math.sin(a1)), (t[0] + r_int * math.cos(a1), t[1] + r_int * math.sin(a1))]
            m.prisma(q, z0_, z1, 0, fundo=True)
    m.objeto("arvores_banco", "vegetacao", ["granito_padrao"], GRUPOS["Vegetacao"], uv=1.0)


def construir_arvores(casas):
    """A tília a NO (arvore_grande) e as outras árvores do LiDAR (máximos locais da vegetação), longe da torre."""
    h = MDS - MDT
    veg = (CLS >= 3) & (CLS <= 5) & (h > 2.0)
    veg = ndi.binary_opening(veg, iterations=1)
    hs = ndi.gaussian_filter(np.where(veg, h, 0.0), 1.2)
    topo = (hs == ndi.maximum_filter(hs, size=17)) & veg & (hs > 3.0)
    lab, k = ndi.label(topo)
    t, zt = arvore_grande(None, None, None, casas)
    # volta 4: as outras árvores do LiDAR com o kit (kit.arvores.plantar: tronco, ramos e tufos de folhagem recortada); até à
    # volta 3 eram três icosferas lisas de cor por vértice sobre um pau
    lista = []
    for (r, c) in ndi.center_of_mass(topo, lab, range(1, k + 1)):
        r, c = int(round(r)), int(round(c))
        x, y = LXS[c], LXS[r]
        if math.hypot(x, y) > RAIO - 2.5 or math.hypot(x + 8.5, y - 12.5) < 9.5:
            continue  # fora da base, ou a própria tília
        if dist_torre(np.array([[x, y]]))[0] < 6.0:
            continue  # pontos do alto da torre classificados como vegetação
        zt_, zc = MDT[r, c], MDS[r, c]
        rad = float(np.clip(np.sqrt(veg[max(r - 12, 0):r + 13, max(c - 12, 0):c + 13].sum() * 0.25 / math.pi), 1.2, 4.0))
        lista.append({"x": float(x), "y": float(y), "z": float(zt_), "h": float(zc - zt_), "raio": rad, "tipo": "folhosa"})
    res = kit_arvores.plantar(lista, pai=GRUPOS["Vegetacao"], nome="arvores_lidar", semente=4)
    n = 1 + res["plantadas"]
    print("árvores", n)
    MEDIDAS["arvores"] = n
    banco_arvore(t, zt)


# Padrão em coluna junto à face norte (fotografia de 2006 da face norte; LiDAR): pedestal baixo quadrado,
# fuste cilíndrico de granito liso, bloco cúbico em cima e cruz de ferro de braços abertos. Fica 1,1 m a poente
# do cunhal noroeste e 1,4 m à frente da face norte (cinco pontos do LiDAR a 193,4 m, 2,1 m acima do chão, que
# são o topo do bloco). As proporções vêm da fotografia, à escala dessa altura: c. 2,5 m até ao alto da cruz.
# Volta 2 (revisão 1, L04): o padrão muda de sítio, com base circular de dois degraus; c. 2,5 m até ao alto da cruz. A revisão pedia
# a posição lida no render de cima do ref.glb (cena x 0,6, y 10,7 = u 3,9, v 10,0), mas com a câmara da V04 reafinada (a torre, o
# tronco e as casas batem com a foto 25) esse ponto cai c. 250 px à esquerda do padrão da foto, para lá do cunhal NE. Posição tirada
# da foto 25: na linha de vista do padrão (x 444 px), à distância que a altura dele dá (285 px para 2,5 m: c. 16 m da câmara), ou seja
# u -3,0, v 17,3: no largo, à frente (a NNO) do tronco e à esquerda dele na foto. Para voltar à posição do ref.glb: PAD_REF.
PAD_REF = (0.6 * EU[0] + 10.7 * EU[1], 0.6 * EV[0] + 10.7 * EV[1])
PAD_U, PAD_V = -3.0, 17.3


# Inscrições (volta 2, L02): a de 1940 («A HISTÓRIA DESTE CASTELO FOI RECORDADA COM GRATIDÃO PELOS PORTUGUESES DE 1940», foto 22) no
# soco da SSE, a poente da escada, e outra pequena no soco da ENE; placas de pedra de 0,5 × 0,3 m com o texto gravado em cinzento.
INSCRICOES = [("SSE", 2.2, "A HISTÓRIA DESTE CASTELO|FOI RECORDADA COM|GRATIDÃO PELOS|PORTUGUESES DE 1940"),
              ("ENE", -2.6, None)]  # a ENE não tem foto de perto: placa com linhas gravadas ilegíveis, sem inventar o texto


def textura_inscricao(texto, n=(400, 240)):
    """Placa de granito claro com o texto gravado (cinzento escuro), em sRGB."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", n, (196, 190, 176))
    d = ImageDraw.Draw(im)
    try:
        fonte = ImageFont.truetype("DejaVuSans-Bold.ttf", 21)
    except OSError:
        fonte = ImageFont.load_default()
    if texto is None:  # linhas gravadas, ilegíveis
        for i in range(4):
            y = n[1] * (i + 1.2) / 5.4
            d.line([(40, y), (n[0] - 40, y)], fill=(120, 115, 106), width=5)
        d.rectangle([4, 4, n[0] - 5, n[1] - 5], outline=(150, 145, 134), width=3)
        return np.flipud(np.asarray(im, float) / 255.0)
    linhas = texto.split("|")
    h = n[1] / (len(linhas) + 1)
    for i, ln in enumerate(linhas):
        w = d.textlength(ln, font=fonte)
        d.text(((n[0] - w) / 2, h * (i + 0.6)), ln, fill=(92, 88, 82), font=fonte)
    d.rectangle([4, 4, n[0] - 5, n[1] - 5], outline=(150, 145, 134), width=3)
    a = np.asarray(im, float) / 255.0
    return np.flipud(a)  # o Blender guarda as imagens de baixo para cima


def inscricoes():
    for i, (nome, s_, texto) in enumerate(INSCRICOES):
        f = FACES[nome]
        material(f"inscricao_{i}", (1, 1, 1), 0.85, imagem(f"inscricao_{i}", textura_inscricao(texto)))
        z0, z1 = CHAO + 1.10, CHAO + 1.40
        vs = [f.p(s_ - 0.25, 0.03, z0), f.p(s_ + 0.25, 0.03, z0), f.p(s_ + 0.25, 0.03, z1), f.p(s_ - 0.25, 0.03, z1)]
        # a placa: frente com o texto e lados de pedra lisa
        m = Malha()
        m.face(vs, 0)
        for a_, b_ in ((0, 1), (1, 2), (2, 3), (3, 0)):
            pa, pb = vs[a_], vs[b_]
            qa = f.p(*((s_ - 0.25, s_ + 0.25, s_ + 0.25, s_ - 0.25)[a_], -0.02, (z0, z0, z1, z1)[a_]))
            qb = f.p(*((s_ - 0.25, s_ + 0.25, s_ + 0.25, s_ - 0.25)[b_], -0.02, (z0, z0, z1, z1)[b_]))
            m.face([qa, qb, pb, pa], 1)
        ob = m.objeto(f"inscricao_{i}", "torre", [f"inscricao_{i}", "cantaria_lisa"], GRUPOS["Torre"], uv=1.0)
        # UV da frente: a imagem inteira na placa (s da esquerda para a direita de quem olha, z para cima)
        me = ob.data
        uvd = np.empty(len(me.loops) * 2, np.float32)
        me.uv_layers.active.data.foreach_get("uv", uvd)
        uvd = uvd.reshape(-1, 2)
        for pg in me.polygons:
            if pg.material_index != 0:
                continue
            for li in pg.loop_indices:
                co = me.vertices[me.loops[li].vertex_index].co
                q = np.array([co[0], co[1]])
                uvp = np.array([q @ EU, q @ EV])
                ss = (uvp - f.n * f.off) @ f.t
                uvd[li] = (((s_ + 0.25) - ss) / 0.5, (co[2] - z0) / 0.3)  # t corre ao contrário da leitura
        me.uv_layers.active.data.foreach_set("uv", uvd.ravel())


def padrao():
    m = Malha()
    mats = ["granito_padrao", "ferro"]
    c = W(PAD_U, PAD_V)
    z0 = float(cota(c[0], c[1]))
    u, v = PAD_U, PAD_V
    z = z0 - 0.15
    m.cilindro(c, 0.62, z, z0 + 0.09, 0, k=24)                                  # base circular, dois degraus
    m.cilindro(c, 0.42, z0 + 0.09, z0 + 0.19, 0, k=24)
    m.cilindro(c, 0.135, z0 + 0.19, z0 + 0.25, 0, k=16, r1=0.115)               # base moldada
    m.cilindro(c, 0.110, z0 + 0.25, z0 + 1.63, 0, k=16, r1=0.100)               # fuste, um pouco afunilado
    m.cilindro(c, 0.100, z0 + 1.63, z0 + 1.69, 0, k=16, r1=0.135)               # colarinho
    m.caixa_uv(u - 0.17, u + 0.17, v - 0.17, v + 0.17, z0 + 1.69, z0 + 2.06, 0)  # bloco cúbico
    m.caixa_uv(u - 0.19, u + 0.19, v - 0.19, v + 0.19, z0 + 2.06, z0 + 2.11, 0)  # laje de remate
    # cruz de ferro de braços abertos, no plano paralelo à face norte (de frente para quem vem do largo)
    zc0, zc1 = z0 + 2.11, z0 + 2.47
    m.caixa_uv(u - 0.018, u + 0.018, v - 0.012, v + 0.012, zc0, zc1, 1)
    za = zc0 + 0.23
    m.caixa_uv(u - 0.11, u + 0.11, v - 0.012, v + 0.012, za - 0.018, za + 0.018, 1)
    for su in (-1, 1):  # pontas alargadas dos braços
        m.caixa_uv(u + su * 0.11 - 0.015, u + su * 0.11 + 0.015, v - 0.012, v + 0.012, za - 0.045, za + 0.045, 1)
    m.caixa_uv(u - 0.045, u + 0.045, v - 0.012, v + 0.012, zc1 - 0.03, zc1, 1)
    m.caixa_uv(u - 0.045, u + 0.045, v - 0.012, v + 0.012, zc0, zc0 + 0.03, 1)
    return m.objeto("padrao", "padrao", mats, GRUPOS["Torre"], uv=1.0)


# ---------------------------------------------------------------- torre sineira da Lapa (volta 3 de 0.8, 8 dez. 2026)
# Pedido do Tiago (8 dez. 2026): a torre sineira da Igreja da Lapa, antigo torreão NE do castelo, deixa de ser o volume
# cinzento da L07 e passa a ter a forma e a cor das fotos (refs/braga/investigacao-lapa.md, fotos-lapa/ 01 a 16).
# Centro e rotação do MDS e do ref.glb: (9,45 E; 21,08 N) a partir do centro da menagem, lados a 33° do este (normais das faces
# NE 57°, NW 327°, SW 237°, SE 147°). Referencial próprio: p ao longo da normal NE, q ao longo da normal NW.
# De baixo para cima (cotas do MDS e do ref.glb alinhado, G18): embasamento medieval de granito irregular (M07) até ao terraço
# a 206,1 m, com talude (6,8 × 7,2 m no telhado vizinho a 199,5, 5,85 × 6,4 m no terraço); a face SW sobe rente até à
# cornija 1 (fotos 01, 03 e 10: a escada em balanço está nesta face e chega ao cunhal W). Terraços a NW, NE e SE com grade de
# ferro e bolas de pedra nos cunhais N e E; nos dois cunhais junto à face SW (W e S) um nicho em arco de granito virado para o
# terraço (fotos 01/03: no cunhal W, virado a NW; foto 10: no cunhal S, virado a SE; as duas leituras estão certas, a torre é
# simétrica em relação ao eixo NE-SW, o que resolve a dúvida da L09). Andar baixo branco (206,1-207,4) com a abertura quadrada;
# cornija 1 (207,4-208,3); andar dos sinos de 4,6 m (208,3-213,1) com pilastras de cunhal, painéis de reboco e uma sineira por
# face; cornija 2 (213,1-214,3, 5,5 m) com volutas em S nos cunhais; balaustrada (214,3-215,5) com 2 vãos de 5 balaústres por
# face; 4 urnas grandes até 216,9; lanterna octogonal de 2,9 m (até 218,5) com painéis brancos de topo recortado e 4 urnas
# pequenas; cúpula de toros até 219,9; urna-pinha até 221,2 e a haste do pára-raios. Sem cruz, sem catavento, sem relógio.
LC = np.array([9.45, 21.08])
_LA = math.radians(33.0)
E1 = np.array([math.cos(_LA), math.sin(_LA)])      # normal da face NE
E2 = np.array([-math.sin(_LA), math.cos(_LA)])     # normal da face NW
L_TER = 206.10      # terraço sobre o embasamento
L_C1 = (207.40, 208.30)
L_SINOS = (208.30, 213.10)
L_C2 = (213.10, 214.30)
L_BAL = 215.50
L_URNA = 216.90
L_LANT = 218.50
L_CUP = 219.90
L_PONTA = 221.20
L_H = 2.30          # meia largura do andar dos sinos (4,6 m)
L_BASE0 = (-2.80, 4.00, -3.60, 3.60, 199.5)   # embasamento no telhado vizinho: p0, p1, q0, q1, cota
L_BASE1 = (-2.30, 3.55, -3.20, 3.20)          # no terraço
L_ESC = (199.80, 13)                          # pé da escada (telhado do prédio a SW, MDS 199,8) e número de degraus


def LP(p, q):
    return LC + E1 * p + E2 * q


def L_PL(p0, p1, q0, q1):
    return [LP(p0, q0), LP(p1, q0), LP(p1, q1), LP(p0, q1)]


LAPA_PL = shapely.Polygon([tuple(x) for x in L_PL(*L_BASE0[:4])])
MAT_L = ["lapa_base", "lapa_granito", "lapa_reboco", "sombra", "ferro", "lapa_sino", "lapa_vermelho", "madeira"]
li = MAT_L.index


def _lface(k, half):
    """Face k da Lapa (0 NE, 1 NW, 2 SW, 3 SE): (origem, normal n, tangente t para a direita de quem olha de fora)."""
    n = [E1, E2, -E1, -E2][k]
    t = np.array([-n[1], n[0]])
    return LC + n * half, n, t


def _lp3(o, n, t, s, d, z):
    q = o + t * s + n * d
    return (q[0], q[1], z)


def l_caixa(m, p0, p1, q0, q1, z0, z1, mat, fundo=True):
    m.prisma(L_PL(p0, p1, q0, q1), z0, z1, mat, topo=True, fundo=fundo)


def l_anel(m, h, z0, z1, mat):
    l_caixa(m, -h, h, -h, h, z0, z1, mat)


def l_caixa_face(m, k, half, s0, s1, d0, d1, z0, z1, mat):
    o, n, t = _lface(k, half)
    pts = [o + t * s0 + n * d0, o + t * s1 + n * d0, o + t * s1 + n * d1, o + t * s0 + n * d1]
    m.prisma(pts, z0, z1, mat, topo=True, fundo=True)


def l_vao_arco(m, k, half, sc, w, za, zs, z0, z1, s0, s1, dep, mat_pano, mat_fundo, mat_lado, kseg=10):
    """Pano da face k (s0..s1, z0..z1) com um vão em arco de volta perfeita (largura w, de za ao arranque zs), recuado dep
    com fundo escuro; o pano à volta do vão é feito de tiras verticais (nada de polígonos côncavos)."""
    o, n, t = _lface(k, half)
    r = w / 2
    a = [(sc + r * math.cos(math.pi - math.pi * i / kseg), zs + r * math.sin(math.pi - math.pi * i / kseg)) for i in range(kseg + 1)]
    P = lambda s, z, d=0.0: _lp3(o, n, t, s, d, z)
    # tiras à esquerda, à direita e por baixo do vão
    m.face([P(s0, z0), P(sc - r, z0), P(sc - r, z1), P(s0, z1)], mat_pano)
    m.face([P(sc + r, z0), P(s1, z0), P(s1, z1), P(sc + r, z1)], mat_pano)
    m.face([P(sc - r, z0), P(sc + r, z0), P(sc + r, za), P(sc - r, za)], mat_pano)
    for (s_a, z_a), (s_b, z_b) in zip(a[:-1], a[1:]):
        m.face([P(s_a, z_a), P(s_b, z_b), P(s_b, z1), P(s_a, z1)], mat_pano)
    # ombreiras, intradorso e peitoril do vão, e o fundo
    m.face([P(sc - r, za), P(sc - r, za, -dep), P(sc - r, zs, -dep), P(sc - r, zs)], mat_lado)
    m.face([P(sc + r, zs), P(sc + r, zs, -dep), P(sc + r, za, -dep), P(sc + r, za)], mat_lado)
    m.face([P(sc - r, za), P(sc + r, za), P(sc + r, za, -dep), P(sc - r, za, -dep)], mat_lado)
    for (s_a, z_a), (s_b, z_b) in zip(a[:-1], a[1:]):
        m.face([P(s_a, z_a), P(s_a, z_a, -dep), P(s_b, z_b, -dep), P(s_b, z_b)], mat_lado)
    m.face([P(sc - r, za, -dep), P(sc + r, za, -dep)] + [P(s_, z_, -dep) for s_, z_ in a[::-1]], mat_fundo)


def l_moldura_arco(m, k, half, sc, w, za, zs, larg, sal, mat, kseg=10, d0=0.0):
    """Arquivolta e ombreiras de granito à volta de um vão em arco (salientes sal)."""
    o, n, t = _lface(k, half)
    r0, r1 = w / 2, w / 2 + larg
    P = lambda s, z, d: _lp3(o, n, t, s, d, z)
    for sg in (-1, 1):  # ombreiras
        sa, sb = sorted((sc + sg * r0, sc + sg * r1))
        pts = [o + t * sa + n * d0, o + t * sb + n * d0, o + t * sb + n * (d0 + sal), o + t * sa + n * (d0 + sal)]
        m.prisma(pts, za, zs, mat, topo=False, fundo=False)
    for i in range(kseg):
        t0, t1 = math.pi * i / kseg, math.pi * (i + 1) / kseg
        c0, s0_, c1, s1_ = math.cos(t0), math.sin(t0), math.cos(t1), math.sin(t1)
        q = [(sc + r0 * c0, zs + r0 * s0_), (sc + r1 * c0, zs + r1 * s0_), (sc + r1 * c1, zs + r1 * s1_), (sc + r0 * c1, zs + r0 * s1_)]
        fr = [P(s_, z_, d0 + sal) for s_, z_ in q]
        m.face(fr, mat)
        m.face([P(q[1][0], q[1][1], d0), P(q[2][0], q[2][1], d0), fr[2], fr[1]], mat)   # extradorso
        m.face([P(q[0][0], q[0][1], d0), fr[0], fr[3], P(q[3][0], q[3][1], d0)], mat)   # intradorso


def torno(m, c, perfil, mat, k=12, ang0=0.0, fechar=True):
    """Sólido de revolução (perfil [(r, z)] de baixo para cima) em c; k lados (8 = octógono alinhado por ang0)."""
    ang = [ang0 + 2 * math.pi * i / k for i in range(k)]
    an = [[(c[0] + r * math.cos(a), c[1] + r * math.sin(a), z) for a in ang] for r, z in perfil]
    for A_, B_ in zip(an[:-1], an[1:]):
        for i in range(k):
            j = (i + 1) % k
            m.face([A_[i], A_[j], B_[j], B_[i]], mat)
    if fechar:
        if perfil[0][0] > 0.005:
            m.face(an[0][::-1], mat)
        if perfil[-1][0] > 0.005:
            m.face(an[-1], mat)


def tubo(m, pts, r, mat, k=6):
    """Tubo de secção poligonal ao longo de pts (para as volutas e a haste)."""
    pts = [np.asarray(p, float) for p in pts]
    aneis = []
    for i, p in enumerate(pts):
        d = unit(pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)])
        a = unit(np.cross(d, [0, 0, 1]) if abs(d[2]) < 0.95 else np.cross(d, [1, 0, 0]))
        b = np.cross(d, a)
        aneis.append([tuple(p + r * (math.cos(2 * math.pi * j / k) * a + math.sin(2 * math.pi * j / k) * b)) for j in range(k)])
    for A_, B_ in zip(aneis[:-1], aneis[1:]):
        for j in range(k):
            jj = (j + 1) % k
            m.face([A_[j], A_[jj], B_[jj], B_[j]], mat)
    m.face(aneis[0][::-1], mat)
    m.face(aneis[-1], mat)


def _urna(m, c, z0, esc, mat):
    """Urna barroca de pé alto com tampa e bico (fotos 07 e 09), altura 1,4 m × esc."""
    pf = [(0.20, 0.0), (0.20, 0.08), (0.12, 0.12), (0.09, 0.24), (0.16, 0.32), (0.27, 0.50), (0.28, 0.62), (0.22, 0.78),
          (0.13, 0.88), (0.19, 0.93), (0.19, 0.99), (0.12, 1.05), (0.09, 1.15), (0.06, 1.28), (0.0, 1.40)]
    torno(m, c, [(r * esc, z0 + z * esc) for r, z in pf], mat, k=10)


def lapa_pe():
    """Cota do pé do embasamento: o chão mais baixo à volta (por baixo dos prédios; o torreão desce até à rua)."""
    ang = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    return float(np.min(cota(LC[0] + 5 * np.cos(ang), LC[1] + 5 * np.sin(ang)))) - 0.6


def lapa():
    m, mt = Malha(), Malha()   # peças de faces planas; peças torneadas (balaústres, urnas, cúpula, sinos), lisas
    g, b, rb, sb, fe = li("lapa_granito"), li("lapa_base"), li("lapa_reboco"), li("sombra"), li("ferro")
    z_pe = lapa_pe()
    p0, p1, q0, q1, z_t = L_BASE0
    P0, P1, Q0, Q1 = L_BASE1
    # embasamento: prisma vertical até ao telhado vizinho e depois em talude até ao terraço (G19)
    l_caixa(m, p0, p1, q0, q1, z_pe, z_t, b, fundo=True)
    lo, hi = L_PL(p0, p1, q0, q1), L_PL(P0, P1, Q0, Q1)
    for i in range(4):
        j = (i + 1) % 4
        m.face([(*lo[i], z_t), (*lo[j], z_t), (*hi[j], L_TER), (*hi[i], L_TER)], b)
    m.face([(*x, L_TER) for x in hi], b)
    # andar baixo: corpo de 4,6 m; reboco branco nas faces NE, NW e SE, granito na SW (rente ao embasamento)
    for k in range(4):
        o, n, t = _lface(k, L_H)
        mat = b if k == 2 else rb
        P = lambda s, z, d=0.0: _lp3(o, n, t, s, d, z)
        if k == 2:
            m.face([P(-L_H, L_TER - 0.2), P(L_H, L_TER - 0.2), P(L_H, L_C1[0]), P(-L_H, L_C1[0])], mat)
            continue
        # abertura quadrada de c. 0,55 × 0,75 m com fundo escuro (L10), ao centro
        sa, sb_, za, zb = -0.28, 0.28, 206.35, 207.10
        m.face([P(-L_H, L_TER), P(sa, L_TER), P(sa, L_C1[0]), P(-L_H, L_C1[0])], mat)
        m.face([P(sb_, L_TER), P(L_H, L_TER), P(L_H, L_C1[0]), P(sb_, L_C1[0])], mat)
        m.face([P(sa, L_TER), P(sb_, L_TER), P(sb_, za), P(sa, za)], mat)
        m.face([P(sa, zb), P(sb_, zb), P(sb_, L_C1[0]), P(sa, L_C1[0])], mat)
        for (s1_, z1_), (s2_, z2_) in (((sa, za), (sb_, za)), ((sb_, za), (sb_, zb)), ((sb_, zb), (sa, zb)), ((sa, zb), (sa, za))):
            m.face([P(s1_, z1_), P(s2_, z2_), P(s2_, z2_, -0.18), P(s1_, z1_, -0.18)], g)
        m.face([P(sa, za, -0.18), P(sb_, za, -0.18), P(sb_, zb, -0.18), P(sa, zb, -0.18)], sb)
    # cornija 1 (projecta 0,3 m, cimalha; L11)
    for h, za, zb in ((2.36, 207.40, 207.62), (2.46, 207.62, 207.90), (2.60, 207.90, 208.30)):
        l_anel(m, h, za, zb, g)
    # andar dos sinos: soco, painéis de reboco com a sineira, pilastras de cunhal, entablamento
    zs0, zs1 = L_SINOS
    l_anel(m, 2.34, zs0, zs0 + 0.50, g)
    l_anel(m, 2.36, 212.55, zs1, g)
    zv0, zarr, wv = 209.20, 211.30, 1.10           # sineira: 1,1 m de vão, 209,20 a 211,85 (2,65 m), arco de volta perfeita
    for k in range(4):
        l_vao_arco(m, k, 2.2, 0.0, wv, zv0, zarr, zs0 + 0.5, 212.55, -2.2, 2.2, 0.40, rb, sb, g)   # recuado 0,4 m (G20)
        l_moldura_arco(m, k, 2.2, 0.0, wv, zv0, zarr, 0.27, 0.09, g)   # arquivolta larga e saliente (fotos 07, 10, 12)
        l_caixa_face(m, k, 2.2, -0.80, 0.80, 0.0, 0.11, zv0 - 0.20, zv0, g)            # peitoril
        l_caixa_face(m, k, 2.2, -0.30, 0.30, 0.0, 0.10, zarr + 0.86, zarr + 1.04, g)   # fecho sobre a arquivolta (mais larga)
    for sp in (-1, 1):
        for sq in (-1, 1):
            pa, pb = sorted((sp * 1.62, sp * 2.32))
            qa, qb = sorted((sq * 1.62, sq * 2.32))
            l_caixa(m, pa, pb, qa, qb, zs0 + 0.5, 212.55, g)
            pa, pb = sorted((sp * 1.56, sp * 2.37))
            qa, qb = sorted((sq * 1.56, sq * 2.37))
            l_caixa(m, pa, pb, qa, qb, zs0 + 0.5, zs0 + 0.78, g)         # plinto da pilastra
            l_caixa(m, pa, pb, qa, qb, 212.30, 212.55, g)                # capitel
    # sinos (L10): no vão NW com o fundo vermelho da foto 01, e nos vãos SE e SW (fotos 10 e 12); cada um pendurado de uma
    # travessa de madeira entre as ombreiras
    for k in (1, 2, 3):
        o, n, t = _lface(k, 2.2)
        cb = o - n * 0.30
        torno(mt, cb, [(0.36, 209.95), (0.34, 210.02), (0.27, 210.18), (0.22, 210.40), (0.20, 210.55), (0.14, 210.64),
                       (0.06, 210.70), (0.0, 210.72)], li("lapa_sino"), k=12)
        l_caixa_face(m, k, 2.2, -0.56, 0.56, -0.36, -0.24, 210.70, 210.84, li("madeira"))
        if k == 1:
            P = lambda s, z, d: _lp3(o, n, t, s, d, z)
            m.face([P(-0.54, zv0, -0.385), P(0.54, zv0, -0.385), P(0.54, 209.90, -0.385), P(-0.54, 209.90, -0.385)], li("lapa_vermelho"))
    # cornija 2 (projecta 0,45 m; 5,5 m de lado) e volutas em S nos cunhais (G21, L11)
    for h, za, zb in ((2.40, 213.10, 213.32), (2.50, 213.32, 213.60), (2.62, 213.60, 213.95), (2.75, 213.95, 214.30)):
        l_anel(m, h, za, zb, g)
    for sp in (-1, 1):
        for sq in (-1, 1):
            d = unit(E1 * sp + E2 * sq)
            # ponto de controlo da volta 3: cachorro curto em S (fotos 07 e 10), saliente c. 0,4 m do cunhal da cornija, que
            # desce e enrola para cima na ponta (antes um braço de 0,7 m quase horizontal)
            r0 = 2.75 * math.sqrt(2) - 0.25
            pts = []
            for i in range(7):
                tt = i / 6
                rr = r0 + 0.36 * tt
                zz = 213.95 - 0.16 * tt + 0.06 * math.sin(math.pi * tt)
                pts.append((*(LC + d * rr), zz))
            fim = np.array(pts[-1])
            for i in range(1, 7):  # enrolamento da ponta (voluta)
                a_ = math.pi * 1.25 * i / 6
                pts.append(tuple(fim + np.array([*(d * 0.11 * math.sin(a_)), 0.11 * (1 - math.cos(a_))])))
            tubo(m, pts, 0.10, g)
    # balaustrada (214,3-215,5): plintos nos cunhais e a meio de cada face, 2 vãos de 5 balaústres por face (L12)
    hb = 2.50
    for k in range(4):
        o, n, t = _lface(k, hb)
        for s0_, s1_ in ((-hb, hb),):
            l_caixa_face(m, k, hb, s0_, s1_, -0.34, 0.0, 214.30, 214.48, g)      # base
            l_caixa_face(m, k, hb, s0_, s1_, -0.38, 0.03, 215.30, L_BAL, g)      # corrimão
        l_caixa_face(m, k, hb, -0.21, 0.21, -0.40, 0.04, 214.30, L_BAL + 0.02, g)  # plinto do meio
        for lado in (-1, 1):
            a0, a1 = (0.21, hb - 0.50) if lado > 0 else (-(hb - 0.50), -0.21)
            for i in range(5):
                s_ = a0 + (a1 - a0) * (i + 0.5) / 5
                c_ = o + t * s_ - n * 0.17
                torno(mt, c_, [(0.07, 214.48), (0.07, 214.55), (0.12, 214.70), (0.13, 214.82), (0.08, 215.02), (0.05, 215.12),
                               (0.08, 215.20), (0.08, 215.30)], g, k=8)
    for sp in (-1, 1):
        for sq in (-1, 1):
            pa, pb = sorted((sp * 2.04, sp * 2.56))
            qa, qb = sorted((sq * 2.04, sq * 2.56))
            l_caixa(m, pa, pb, qa, qb, 214.30, L_BAL + 0.02, g)
            l_caixa(m, pa - 0.03, pb + 0.03, qa - 0.03, qb + 0.03, L_BAL + 0.02, L_BAL + 0.10, g)
            _urna(mt, LP(sp * 2.30, sq * 2.30), L_BAL + 0.10, (L_URNA - L_BAL - 0.10) / 1.40, g)
    # lanterna octogonal (2,9 m entre faces) com painéis de reboco de topo recortado nas 4 faces principais (G22, L13)
    ap = 1.45
    oc = lambda r: [LC + r / math.cos(math.pi / 8) * np.array([math.cos(_LA + math.pi / 8 + i * math.pi / 4),
                                                                math.sin(_LA + math.pi / 8 + i * math.pi / 4)]) for i in range(8)]
    m.prisma(oc(ap + 0.10), 214.30, 214.62, g, topo=True, fundo=True)
    m.prisma(oc(ap), 214.62, 218.00, g, topo=False, fundo=False)
    for r_, za, zb in ((ap + 0.08, 217.80, 218.00), (ap + 0.18, 218.00, 218.25), (ap + 0.28, 218.25, L_LANT)):
        m.prisma(oc(r_), za, zb, g, topo=True, fundo=True)
    lf = 2 * ap * math.tan(math.pi / 8)
    for k in range(4):
        o, n, t = _lface(k, ap)
        P = lambda s, z, d=0.012: _lp3(o, n, t, s, d, z)
        w2 = lf / 2 - 0.16
        za, zb = 215.70, 217.20
        pts = [(-w2, za), (w2, za), (w2, zb), (w2 * 0.55, zb + 0.10), (0.0, zb + 0.30), (-w2 * 0.55, zb + 0.10), (-w2, zb)]
        m.face([P(s_, z_) for s_, z_ in pts[:3]] + [P(s_, z_) for s_, z_ in pts[3:]], rb)
    for i in range(4):  # urnas pequenas nos cunhais da lanterna (L12, fotos 07 e 09): no terraço, sobre pedestal, ao pé das faces
        d = np.array([math.cos(_LA + math.pi / 4 + i * math.pi / 2), math.sin(_LA + math.pi / 4 + i * math.pi / 2)])
        c_ = LC + d * (ap + 0.32)
        dn = np.array([-d[1], d[0]])
        m.prisma([c_ + d * a_ + dn * b_ for a_, b_ in ((-0.17, -0.17), (0.17, -0.17), (0.17, 0.17), (-0.17, 0.17))], 214.30, 215.00, g,
                 fundo=True)
        _urna(mt, c_, 215.00, 0.78, g)
    # cúpula de toros (4 anéis) e urna-pinha final; haste do pára-raios (L13)
    pc = [(1.62, L_LANT), (1.62, 218.60), (1.52, 218.66), (1.45, 218.78), (1.50, 218.86), (1.40, 218.96), (1.22, 219.10),
          (1.22, 219.20), (1.10, 219.28), (0.92, 219.42), (0.95, 219.50), (0.82, 219.58), (0.62, 219.70), (0.62, 219.77),
          (0.46, 219.84), (0.30, L_CUP)]
    torno(mt, LC, pc, g, k=8, ang0=_LA + math.pi / 8)
    torno(mt, LC, [(0.30, L_CUP), (0.26, 219.98), (0.20, 220.05), (0.28, 220.25), (0.31, 220.42), (0.22, 220.58), (0.12, 220.66),
                   (0.18, 220.72), (0.21, 220.85), (0.17, 220.98), (0.09, 221.10), (0.0, L_PONTA)], g, k=10)
    tubo(m, [(*LC, L_PONTA - 0.10), (*LC, L_PONTA + 1.40)], 0.018, fe, k=5)
    # escada de degraus em balanço na face SW, do telhado do prédio (199,8) ao cunhal W do terraço (L09)
    z_e, nd = L_ESC
    sub = (L_TER - z_e) / nd
    for i in range(nd):
        zt = z_e + sub * (i + 1)
        pf_ = p0 + (P0 - p0) * min(max((zt - z_t) / (L_TER - z_t), 0), 1)
        qc = -1.75 + i * 0.335
        l_caixa(m, pf_ - 0.72, pf_ + 0.12, qc - 0.21, qc + 0.21, zt - 0.20, zt, g)
    # nichos em arco nos cunhais W e S, virados para os terraços NW e SE (L09)
    for sq in (1, -1):
        qa, qb = sorted((sq * L_H, sq * Q1))
        l_caixa(m, P0, P0 + 1.05, qa, qb, L_TER, 207.25, g)
        cz = 207.25
        k_ = 8
        for i in range(k_):  # topo em meia cana (eixo ao longo de q)
            a0, a1 = math.pi * i / k_, math.pi * (i + 1) / k_
            pa0, pa1 = P0 + 0.525 - 0.525 * math.cos(a0), P0 + 0.525 - 0.525 * math.cos(a1)
            za0, za1 = cz + 0.45 * math.sin(a0), cz + 0.45 * math.sin(a1)
            m.face([(*LP(pa0, qa), za0), (*LP(pa1, qa), za1), (*LP(pa1, qb), za1), (*LP(pa0, qb), za0)], g)
        for qq in (qa, qb):
            m.face([(*LP(P0 + 0.525 - 0.525 * math.cos(math.pi * i / k_), qq), cz + 0.45 * math.sin(math.pi * i / k_)) for i in range(k_ + 1)], g)
        # vão em arco recuado, virado para fora (normal sq · E2)
        o = LP(P0 + 0.525, sq * Q1)
        n = E2 * sq
        t = np.array([-n[1], n[0]])
        P = lambda s, z, d=0.005: (*(o + t * s + n * d), z)
        r_ = 0.30
        arc = [(r_ * math.cos(math.pi - math.pi * i / 8), 206.95 + r_ * math.sin(math.pi - math.pi * i / 8)) for i in range(9)]
        m.face([P(-r_, 206.30), P(r_, 206.30)] + [P(s_, z_) for s_, z_ in arc[::-1]], sb)
    # grade de ferro preta na borda dos terraços (NW, NE e SE) e bolas de pedra nos cunhais N e E (L10)
    grades = [((P0 + 1.10, Q1 - 0.05), (P1 - 0.05, Q1 - 0.05)), ((P1 - 0.05, Q1 - 0.05), (P1 - 0.05, Q0 + 0.05)),
              ((P1 - 0.05, Q0 + 0.05), (P0 + 1.10, Q0 + 0.05))]
    for (pa, qa), (pb, qb) in grades:
        A_, B_ = LP(pa, qa), LP(pb, qb)
        L_ = float(np.linalg.norm(B_ - A_))
        e_ = (B_ - A_) / L_
        nn = np.array([-e_[1], e_[0]])
        for zz0, zz1 in ((L_TER + 0.08, L_TER + 0.12), (L_TER + 1.00, L_TER + 1.05)):
            m.prisma([A_ - nn * 0.02, B_ - nn * 0.02, B_ + nn * 0.02, A_ + nn * 0.02], zz0, zz1, fe, fundo=True)
        for i in range(int(L_ / 0.13) + 1):
            c_ = A_ + e_ * min(i * 0.13, L_)
            m.prisma([c_ + np.array(v) for v in ((-0.012, -0.012), (0.012, -0.012), (0.012, 0.012), (-0.012, 0.012))],
                     L_TER, L_TER + 1.05, fe, topo=True, fundo=False)
    for pq in ((P1 - 0.25, Q1 - 0.25), (P1 - 0.25, Q0 + 0.25)):
        c_ = LP(*pq)
        l_caixa(m, pq[0] - 0.22, pq[0] + 0.22, pq[1] - 0.22, pq[1] + 0.22, L_TER, L_TER + 0.40, g)
        torno(mt, c_, [(0.0, L_TER + 0.40), (0.14, L_TER + 0.42), (0.24, L_TER + 0.55), (0.27, L_TER + 0.68), (0.24, L_TER + 0.82),
                       (0.14, L_TER + 0.93), (0.0, L_TER + 0.96)], g, k=10)
    obs = [m.objeto("lapa", "lapa", MAT_L, GRUPOS["Envolvente"], uv=LTEX),
           mt.objeto("lapa_torneados", "lapa", MAT_L, GRUPOS["Envolvente"], uv=LTEX, liso=True)]
    MEDIDAS["lapa"] = {"centro": [float(LC[0]), float(LC[1])], "rotacao": 33.0, "pe": round(z_pe, 2), "ponta": L_PONTA,
                       "andar_sinos": 2 * L_H, "cornija2": 5.5, "embasamento_telhado": [round(p1 - p0, 2), round(q1 - q0, 2)]}
    return obs


# ---------------------------------------------------------------- construção

print("terreno…")
CASAS = plantas_casas()
construir_terreno(CASAS)
print("torre…")
torre()
escada()
padrao()
inscricoes()
print("envolvente…")
construir_envolvente(CASAS)
lapa()
construir_arvores(CASAS)

# medidas de conferência: o topo da nuvem de pontos dentro da torre
uvp = np.stack([PT[:, :2] @ EU, PT[:, :2] @ EV], 1)
dentro = (np.abs(uvp[:, 0]) < A + 0.8) & (np.abs(uvp[:, 1]) < B + 0.8)
zt = PT[dentro, 2]
MEDIDAS["ponto_mais_alto"] = round(float(zt.max()), 2)
_pp = np.array([W(-7.0, 0), W(7.0, 0), W(0, -7.5), W(0, 7.0)])
MEDIDAS["praca"] = round(float(np.median(cota(_pp[:, 0], _pp[:, 1]))), 2)
MEDIDAS["altura_ate_ameias"] = round(Z_AMEIA - CHAO, 2)
MEDIDAS["altura_ate_pontas"] = round(Z_BALC_MER - CHAO, 2)
MEDIDAS["planta"] = [2 * A, 2 * B]
MEDIDAS["azimute_faces"] = [71.7, 161.7]
def _anc(u, v, z):
    q = W(u, v)
    return [round(float(q[0]), 1), round(float(z), 1), round(float(-q[1]), 1)]


def _olhar(u, v, up=0.35):
    q = W(u, v)
    return [round(float(q[0]), 2), up, round(float(-q[1]), 2)]


MEDIDAS["ancoras"] = {"torre": _anc(0, 0, 219.5), "balcoes": _anc(-A - 0.3, -B - 0.3, 217.6),
                      "janela_geminada": _anc(GEM_S, -B - 0.3, 213.6), "porta": _anc(A + 0.6, -1.15, 200.8),
                      "escada": _anc(3.0, -B - 0.7, 196.0),
                      "padrao": _anc(PAD_U, PAD_V, CHAO + 2.9)}
MEDIDAS["olhar"] = {"janela_geminada": _olhar(0, -1), "porta": _olhar(1, -0.25), "escada": _olhar(0.3, -1, 0.5),
                    "balcoes": _olhar(-0.7, -0.7, 0.3), "padrao": _olhar(-0.2, 1, 0.25)}
from kit import polyhaven  # noqa: E402
MEDIDAS["texturas_polyhaven"] = polyhaven.aplicar(excluir={"chao_calcada"})  # a calçada fica (desenhada pelas fotos); madeira, ferro, telha, reboco e chão com fotos (21 dez. 2026)
MEDIDAS["texturas_foto"] = fontes_fotos()  # créditos das fotos de pedra e telha
(AQUI / "dados" / "medidas.json").write_text(json.dumps(MEDIDAS, ensure_ascii=False, indent=1))
print(MEDIDAS)

# ---------------------------------------------------------------- exportação

# A cena de arranque do bpy traz um cubo de 2 m na origem (190 m abaixo da torre), que ia parar ao GLB
# (auditoria de novembro de 2026). A luz e a câmara de arranque não são exportadas.
for _ob in [o for o in bpy.data.objects if o.name == "Cube" and o.type == "MESH" and o.parent is None]:
    bpy.data.objects.remove(_ob)

SAIDA.mkdir(parents=True, exist_ok=True)
(AQUI / "saida").mkdir(exist_ok=True)
glb = AQUI / "saida" / "braga-bruto.glb"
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
    final = SAIDA / "braga.glb"
    subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "draco", str(glb), str(final)], check=True)
    # texturas JPEG -> WebP (pipeline/kit/webp.py), sem tocar na geometria Draco
    subprocess.run([sys.executable, str(Path(__file__).resolve().parents[2] / "kit" / "webp.py"), str(final)], check=True)
    print("GLB Draco:", final, round(final.stat().st_size / 1e3), "kB")
if "--blend" in sys.argv:
    bpy.ops.wm.save_as_mainfile(filepath=str(AQUI / "saida" / "braga.blend"))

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
    d = Vector((math.sin(math.radians(AZ_SOL)), math.cos(math.radians(AZ_SOL)), 0)) * math.cos(math.radians(52))
    d.z = math.sin(math.radians(52))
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

    def vista(nome, cam_uv, cam_z, alvo_uv, alvo_z, lente=35, res=(1000, 1000), destino=None, perto=0.1, orto=None,
              sem_casas=False):
        """Câmara no referencial da torre (u, v), para repetir os pontos de vista das fotografias."""
        if SO and nome not in SO:
            return
        for ob_ in bpy.data.objects:
            if ob_.get("elemento") in ("envolvente", "vegetacao"):
                ob_.hide_render = sem_casas
        p = W(*cam_uv)
        a = W(*alvo_uv)
        co.location = Vector((p[0], p[1], cam_z))
        alvo = Vector((a[0], a[1], alvo_z))
        co.rotation_euler = (alvo - co.location).to_track_quat("-Z", "Y").to_euler()
        if orto:
            cam.type = "ORTHO"
            cam.ortho_scale = orto
        else:
            cam.type = "PERSP"
            cam.lens = lente
        cam.clip_start = perto
        cam.clip_end = 2000
        sc.render.resolution_x, sc.render.resolution_y = res
        sc.render.filepath = str(destino or (pasta / f"{nome}.jpg"))
        bpy.ops.render.render(write_still=True)
        print("vista", nome)

    def livre(dir_uv, dmax, dmin=9.0, folga=1.2):
        """Ponto mais afastado da torre, na direção dir_uv (u, v) e até dmax, com o chão livre (sem casas
        nem árvores baixas) desde dmin: para as câmaras à altura de quem está na rua."""
        d_ = unit(dir_uv)
        ult = dmin
        for t in np.arange(dmin, dmax, 0.5):
            ok = True
            for lat in (-folga, 0, folga):
                q = W(*(d_ * t + np.array([-d_[1], d_[0]]) * lat))
                ci_ = (int(round((q[1] + MEIO_L) / LPASSO)), int(round((q[0] + MEIO_L) / LPASSO)))
                if abs(q[0]) > MEIO - 1 or abs(q[1]) > MEIO - 1 or (CLS[ci_] == 6 and MDS[ci_] - MDT[ci_] > 1.8):
                    ok = False
            if not ok:
                break
            ult = t
        print("câmara livre", dir_uv, round(ult, 1))
        return tuple(d_ * ult)

    # capa: do lado da praça (sudeste), do alto, como o visor abre
    vista("capa", (26, -48), 246, (0.8, -1.0), 203.5, lente=42, res=(1280, 800), destino=SAIDA / "capa.jpg")
    if "--capa" not in sys.argv:
        # fotografia 3 (face sul de frente, ao fundo da rua)
        vista("f3_sul", livre((-0.02, -1), 45), CHAO + 1.6, (-0.3, 0), 204, lente=30, res=(700, 1050))
        # fotografia 1 (face sul de perto, a olhar para cima, um pouco de nascente)
        vista("f1_sul_perto", (2.5, -14), CHAO + 1.6, (-1.0, 0), 209, lente=20, perto=0.5)
        # fotografia 2 (da praça a sudeste, grande angular, com a escada à direita)
        vista("f2_sudeste", livre((0.25, -1), 16), CHAO + 1.6, (0.5, -2), 201, lente=14, res=(1234, 823), perto=0.5)
        # fotografia 4 (face norte, do largo)
        vista("f4_norte", livre((0.05, 1), 20), CHAO + 1.6, (0.8, 0), 203, lente=24, res=(700, 820), perto=0.5)
        # fotografia 5 (a escada, do pé do portão)
        vista("f5_escada", (-0.6, -5.7), CHAO + 1.5, (5.5, -5.3), CHAO + 2.6, lente=24, perto=0.1)
        vista("nascente", (40, -6), 226, (0, -1), 204, lente=35, res=(900, 1000), perto=1)
        vista("poente", (-40, 4), 226, (0, 0), 204, lente=35, res=(900, 1000), perto=1)
        vista("norte_alto", (6, 40), 226, (0, 0), 204, lente=35, res=(900, 1000), perto=1)
        vista("balcao", (-9, -12), 214, (-5.2, -5.0), 214.5, lente=40, perto=1)
        vista("porta", (8.6, -3.5), 198.6, (5.2, -1.4), 198.8, lente=22, perto=0.3)
        vista("aereo", (-25, -45), 245, (0, 0), 204, lente=40, res=(1200, 900))
        vista("geminada", (GEM_S + 2.5, -16), 207, (GEM_S, -5.0), 212.6, lente=85, perto=1)
        vista("padrao", (PAD_U - 1.5, PAD_V + 5.5), CHAO + 1.7, (PAD_U, PAD_V), CHAO + 1.6, lente=35, perto=0.2)
        vista("canto", (-9, -9), 222, (-5.2, -5.0), 215.5, lente=40, perto=1)
        # fotografia 3 de longe, com teleobjetiva (a perspetiva quase não fecha a torre); corta as casas da rua
        vista("f3_longe", (-0.3, -85), CHAO + 1.6, (-0.3, 0), 204.5, lente=70, res=(700, 1050), sem_casas=True)
        # planta, com o norte para cima
        co.location = Vector((0, 0, 300))
        co.rotation_euler = (0, 0, 0)
        cam.type = "ORTHO"
        cam.ortho_scale = 34
        sc.render.resolution_x, sc.render.resolution_y = 1000, 1000
        sc.render.filepath = str(pasta / "topo.jpg")
        if not SO or "topo" in SO:
            bpy.ops.render.render(write_still=True)
