"""Constrói a maqueta 3D do Castelo de Castro Laboreiro (estado atual) em Blender e exporta-a para
public/maquetas/castro-laboreiro/castro-laboreiro.glb (glTF binário com Draco).

Corre com o módulo bpy (Blender 5.2) instalado em Python 3.13:
    pip install bpy==5.2.3 numpy scipy shapely
    python pipeline/maquetas/castro-laboreiro/construir.py            # GLB
    python pipeline/maquetas/castro-laboreiro/construir.py --vistas   # GLB + capa + vistas de verificação

Dados: dados/fontes.json (recolher.py: OSM via Overture), dados/lidar.npz e dados/orto.jpg (lidar.py:
MDT, MDS, classes e cor da nuvem de pontos do LiDAR 2025 da DGT) e src/data/maquetas/castro-laboreiro.json,
com a leitura das fontes e o estado de cada elemento. A cerca está traçada no próprio LiDAR (o OSM tem só
um contorno grosseiro): os panos seguem a crista medida no MDS e as cotas e alturas medem-se no LiDAR. O que
ele não mede (espessuras, vãos, aduelas, o marco geodésico) vem da ficha do SIPA e das fotografias.
O castelo está em ruína: as muralhas não têm remate (SIPA), por isso não levam ameias nem parapeito.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # pipeline/, para o kit comum
from kit.geometria import unit, area, densificar, dentro, distancia, desvio, mediana_movel, arco, arco_quebrado, _arred  # noqa: E402
from kit.texturas import imagem  # noqa: E402
from kit.fotos import textura_foto, fontes_fotos  # noqa: E402
from kit.silhares import textura_silhares  # noqa: E402
from kit.cena import arvore_modelo  # noqa: E402
from kit.arquitetura import piramide, guarda  # noqa: E402
from kit import chao, chao_blender  # noqa: E402

# Chão por classes (kit/chao.py, dados/chao.json): cor média de cada classe tirada das fotografias (25 nov. 2026):
# erva seca dourada no recinto e nas encostas, mato verde-escuro de carqueja e urze, carvalhal a poente, trilhos de
# terra granítica clara.
PALETA_CHAO = {
    # volta 1 completa: cores das condições (M03 erva seca de fim de verão #ba9a77, M04 terra dos caminhos #c2b8a0,
    # M02 rocha #7f7e7f), afinadas na vitrina (laminas/cores.json); a relva é a erva um pouco mais verde (estação de
    # referência: verão tardio, G11)
    "erva": {"cor": (0.80, 0.61, 0.40)},
    "relva": {"cor": (0.66, 0.60, 0.41)},
    "mato": {"cor": (0.36, 0.38, 0.25)},
    "terra": {"cor": (0.82, 0.77, 0.66)},
    "rocha": {"cor": (0.62, 0.61, 0.60), "metros": 6.0},
}

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]
F = json.loads((AQUI / "dados" / "fontes.json").read_text())
CFG = json.loads((RAIZ / "src" / "data" / "maquetas" / "castro-laboreiro.json").read_text())
SAIDA = RAIZ / "public" / "maquetas" / "castro-laboreiro"

LAT0, LON0 = CFG["origem"]["lat"], CFG["origem"]["lon"]
KX = 111320 * math.cos(math.radians(LAT0))
KY = 110574
# A maqueta é só o monte do castelo, com pouca envolvente (pedido do Tiago): círculo de 92 m à volta
# do centro do recinto, que apanha as duas pontas da cerca (c. 136 m de norte a sul) com folga.
CENTRO = np.array([0.0, 0.0])
RAIO = 92.0
ZREF = 1000.0  # cota que fica em z = 0
rng = np.random.default_rng(1144)
DESVIO_OSM = np.array([0.0, 0.0])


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
# Debaixo do arvoredo cerrado da encosta poente o MDT é interpolado entre poucos pontos de solo: tem picos
# e cortinas verticais que não existem (rugosidade dupla da do chão aberto). Aí suaviza-se o MDT (mediana
# 3 × 3 e gaussiana de 1 m), tanto mais quanto mais fechado o coberto; nas lajes e no recinto fica intacto.
from scipy import ndimage as _ndi  # noqa: E402

COBERTO = _ndi.uniform_filter(VEG.astype(float), 9)
_peso = np.clip((COBERTO - 0.2) / 0.45, 0, 1)
MDT = MDT + _peso * (_ndi.gaussian_filter(_ndi.median_filter(MDT, 3), 2.0) - MDT)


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


# ---------------------------------------------------------------- ruído e ortoimagem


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


_ORTO = []


def ortofoto(x, y):
    """Cor (sRGB 0-1) da ortofoto DGT 2025 recortada em dados/orto.jpg (norte em cima)."""
    if not _ORTO:
        img = bpy.data.images.load(str(AQUI / "dados" / "orto.jpg"))
        w, h = img.size
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        _ORTO.append(px.reshape(h, w, 4)[..., :3])  # o Blender guarda a linha 0 em baixo (sul)
        bpy.data.images.remove(img)
    a = _ORTO[0]
    k = a.shape[0]
    c = np.clip(np.round((np.asarray(x) + LMEIO) / (2 * LMEIO) * (k - 1)).astype(int), 0, k - 1)
    r = np.clip(np.round((np.asarray(y) + LMEIO) / (2 * LMEIO) * (k - 1)).astype(int), 0, k - 1)
    return a[r, c].astype(float)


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


LINHAS_UV = []  # (linha do pano, meia espessura + 0,6 m): preenchida depois de medidos os panos


def uv_mundo(ob, escala, caixa=False):
    """UV em metros do mundo. Com caixa=True (rocha), projeção pelo eixo dominante da normal, para o grão
    não esticar em riscas nas faces a pique."""
    me = ob.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    uv = me.uv_layers.active.data
    for poly in me.polygons:
        n = poly.normal
        ax = max(range(3), key=lambda k: abs(n[k]))
        lin_ = None
        if LINHAS_UV and not caixa and abs(n.z) <= 0.7:
            # Volta 1 completa (G16, sem costuras verticais): com u = x·(−ny) + y·nx cada face de um pano em curva e
            # o tímpano de cada porta ficavam com a textura desencontrada da vizinha (costuras no recorte de V04);
            # nas faces paralelas a um pano, u passa a ser a distância medida ao longo da linha do pano.
            c_ = ob.matrix_world @ poly.center
            pc = shapely.Point(c_.x, c_.y)
            for L_, meia in LINHAS_UV:
                if L_.distance(pc) < meia:
                    s0 = L_.project(pc)
                    a_, b_ = L_.interpolate(max(s0 - 0.5, 0)), L_.interpolate(min(s0 + 0.5, L_.length))
                    tx, ty = b_.x - a_.x, b_.y - a_.y
                    h_ = math.hypot(tx, ty) or 1.0
                    if abs(n.x * tx / h_ + n.y * ty / h_) < 0.3:
                        lin_ = L_
                        break
        if lin_ is not None:  # nas pontas da linha (projeção presa) ou na volta de um anel fechado, u salta: aí não
            cos_ = [ob.matrix_world @ me.vertices[me.loops[li].vertex_index].co for li in poly.loop_indices]
            us_ = [lin_.project(shapely.Point(q.x, q.y)) for q in cos_]
            larg_ = max(math.hypot(a.x - b.x, a.y - b.y) for a in cos_ for b in cos_)
            if abs((max(us_) - min(us_)) - larg_) > 0.05 * larg_ + 0.02:
                lin_ = None
        for li in poly.loop_indices:
            co = ob.matrix_world @ me.vertices[me.loops[li].vertex_index].co
            if caixa:
                uv[li].uv = ((co.x, co.y) if ax == 2 else (co.y, co.z) if ax == 0 else (co.x, co.z))
                uv[li].uv = (uv[li].uv[0] / escala, uv[li].uv[1] / escala)
            elif abs(n.z) > 0.7:
                uv[li].uv = (co.x / escala, co.y / escala)
            elif lin_ is not None:  # face ao longo de um pano: u = distância ao longo da linha do pano (contínua)
                uv[li].uv = (lin_.project(shapely.Point(co.x, co.y)) / escala, co.z / escala)
            else:  # faces verticais: u ao longo da face, para as fiadas não esticarem nos panos oblíquos
                h = math.hypot(n.x, n.y) or 1.0
                uv[li].uv = ((co.x * -n.y + co.y * n.x) / h / escala, co.z / escala)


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

    def objeto(self, nome, elemento, mats, pai=None, uv=6.4, liso=False):  # 6,4 m = UV_PEDRA (a textura dos silhares)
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
        return ob


# ---------------------------------------------------------------- materiais e vãos


def textura_grao(n=256):
    yy, xx = np.mgrid[0:n, 0:n] / n
    g = fbm(xx * 30, yy * 30, 2.0, 31)
    return np.repeat((0.84 + 0.22 * g)[..., None], 3, 2).clip(0, 1)


def material(nome, cor, rug=0.9, tex=None, vcor=False, normal=None, forca=1.0):
    mt = bpy.data.materials.new(nome)
    mt.use_nodes = True
    nt = mt.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    if normal is not None:
        normal.colorspace_settings.name = "Non-Color"
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = normal
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = forca
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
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


def aduelas(m, centro, u, normal, largura, soleira, nascenca, mat, quebrado=False, esp=0.5, saliencia=0.06, k=11,
            r0=0.0):
    """Moldura de cantaria de um vão: k aduelas do arco (pleno ou quebrado) e ombreiras em fiadas
    alternadas, um pouco salientes da face (normal para fora). r0 > 0: só um anel de pedras em arco, a r0 do intradorso
    (fiada que acompanha o arco por cima das aduelas), sem ombreiras."""
    w = largura / 2
    zn = soleira + nascenca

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
        a0, a1 = ponto(r0, t0), ponto(r0, t1)
        b0, b1 = ponto(r0 + esp, t0), ponto(r0 + esp, t1)
        P_ = lambda q: (*(centro + u * q[0] + d), q[1])
        m.face([P_(a0), P_(a1), P_(b1), P_(b0)][::-1], mat)
        for (q0, q1) in ((a0, a1), (b1, b0)):  # espessura da saliência
            m.face([(*(centro + u * q0[0]), q0[1]), (*(centro + u * q1[0]), q1[1]), P_(q1), P_(q0)], mat)
    if r0 > 0:
        return
    zs = np.linspace(soleira, zn, max(2, int(round(nascenca / 0.45))) + 1)
    for j in range(len(zs) - 1):  # ombreiras: silhares alternadamente compridos e curtos
        e_ = esp if j % 2 == 0 else esp * 0.6
        for sg in (-1, 1):
            cc = centro + u * sg * (w + e_ / 2) + normal * (saliencia / 2)
            m.caixa(cc, u, e_, saliencia, zs[j] + 0.02, zs[j + 1] - 0.02, mat)


# ---------------------------------------------------------------- texturas


def textura_pedra(n=512):
    """Cantaria isódoma de granito (3 m por repetição): fiadas regulares de silhares, cinzentos com
    líquenes, como nas fotografias das muralhas de Castro Laboreiro."""
    r = np.random.default_rng(1290)
    tex = np.zeros((n, n, 3))
    alt = np.ones((n, n))  # relevo para o mapa de normais: juntas fundas, silhares abaulados
    m_px = n / 3.0
    y = 0
    while y < n:
        hf = int(r.uniform(0.38, 0.50) * m_px)
        x = -int(r.uniform(0, 0.6) * m_px)
        while x < n:
            wf = int(r.uniform(0.55, 1.05) * m_px)
            tom = r.choice(3, p=[0.5, 0.3, 0.2])
            base = np.array([(0.62, 0.62, 0.60), (0.66, 0.65, 0.61), (0.56, 0.56, 0.54)][tom]) * r.uniform(0.92, 1.06) + r.normal(0, 0.006, 3)
            x0, x1 = max(x, 0), min(x + wf, n)
            y1 = min(y + hf, n)
            if x1 > x0:
                tex[y:y1, x0:x1] = base
                tex[y:y1, x0:min(x0 + 3, x1)] *= 0.78
                alt[y:y1, x0:min(x0 + 4, x1)] = 0.0
                alt[y:y1, x0:x1] += r.uniform(-0.12, 0.12)  # faces dos silhares desencontradas
            x += wf
        tex[y:min(y + 3, n)] *= 0.76
        alt[y:min(y + 4, n)] = 0.0
        y += hf
    yy, xx = np.mgrid[0:n, 0:n] / n
    grao = fbm(xx * 40, yy * 40, 1.5, 21)[..., None]
    fase = r.uniform(0, 2 * math.pi, 6)
    manchas = sum(np.sin(2 * math.pi * (fx * xx + fy * yy) + ph) for (fx, fy), ph in zip(((3, 1), (5, 2), (2, 3), (7, 1), (4, 5), (1, 2)), fase))
    manchas = (0.5 + manchas / 6)[..., None]
    # líquenes: manchas claras e escuras miúdas, que a pedra da serra tem por toda a parte
    liq = fbm(xx * 24, yy * 24, 1.0, 41)[..., None]
    tex = tex * (0.92 + 0.12 * grao) * (0.90 + 0.12 * manchas)
    tex = tex * np.where(liq > 0.68, 1.12, 1.0) * np.where(liq < 0.30, 0.86, 1.0)
    PEDRA_ALT[:] = [ndi.gaussian_filter(alt, 1.6) + 0.25 * grao[..., 0]]
    return np.clip(tex, 0, 1)


PEDRA_ALT = []


def normais(alt, forca):
    """Mapa de normais (espaço tangente, convenção do glTF) a partir de um mapa de alturas periódico."""
    gx = (np.roll(alt, -1, 1) - np.roll(alt, 1, 1)) * forca
    gy = (np.roll(alt, -1, 0) - np.roll(alt, 1, 0)) * forca
    nv = np.stack([-gx, -gy, np.ones_like(alt)], 2)
    nv /= np.linalg.norm(nv, axis=2, keepdims=True)
    return nv * 0.5 + 0.5


def textura_granito(n=512):
    """Rocha granítica (4 m por repetição): grão grosso de feldspato e mica, líquenes e fissuras."""
    yy, xx = np.mgrid[0:n, 0:n] / n
    g1 = fbm(xx * 64, yy * 64, 1.0, 51)
    g2 = fbm(xx * 10, yy * 10, 1.0, 52)
    liq = fbm(xx * 16, yy * 16, 1.0, 53)
    v = 0.86 + 0.18 * (g1 - 0.5) + 0.16 * (g2 - 0.5)
    v = v * np.where(liq > 0.66, 1.10, 1.0) * np.where(liq < 0.32, 0.84, 1.0)
    pint = np.random.default_rng(54).random((n, n))
    v = v * np.where(pint > 0.985, 0.6, 1.0) * np.where(pint < 0.01, 1.15, 1.0)  # cristais escuros e claros
    GRANITO_ALT[:] = [0.6 * g2 + 0.4 * g1]
    return np.repeat(v[..., None], 3, 2).clip(0, 1)


GRANITO_ALT = []


# ---------------------------------------------------------------- planta da cerca (traçada no LiDAR)

from scipy import ndimage as ndi  # noqa: E402

# relevo local do MDS (o que sobressai numa janela de 6 m): as muralhas e os penedos
LOC = MDS - ndi.grey_opening(MDS, size=(13, 13))
ARV_LIDAR = LID["arvores"]

# Panos de muralha, linha do meio de cada um (metros a partir da origem), desenhada sobre o relevo do
# MDS de 50 cm, no sentido em que o exterior fica à direita; o perfil() encosta-a depois à crista medida.
# Espessuras: no castelo, 1,7 m (c. 1,5 varas na legenda de Duarte de Armas, SIPA); na cerca, 2 m,
# estimados pelas fotografias.
PANOS = {
    # Cerca da vila (recinto sul): pano nascente, do reduto até ao castelo; troço ovalado a sul e
    # retilíneo a norte (SIPA)
    "cerca_nascente": dict(pts=[(-4.5, -68.5), (-1.5, -68.3), (0.0, -66.0), (3.0, -60.0), (7.0, -53.0), (12.0, -45.0),
                                (17.5, -35.0), (21.5, -25.0), (23.3, -15.0), (23.5, 0.0), (22.5, 15.0), (21.5, 22.5)],
                           esp=2.0, elemento="cerca"),
    # Frente poente da cerca: muito irregular, aproveita os afloramentos como defesa (SIPA). Traçado do
    # OSM, com troços baixos entre os penedos.
    "cerca_poente": dict(pts=[(-16.4, 21.4), (-17.1, 12.2), (-22.3, 4.9), (-23.4, 2.3), (-25.6, -2.9), (-27.8, -8.0),
                              (-30.0, -13.2), (-26.0, -21.1), (-20.6, -23.7), (-15.1, -26.3), (-15.6, -29.0), (-16.5, -34.4),
                              (-17.0, -43.0), (-15.5, -51.0), (-15.8, -61.0)],
                         esp=1.5, elemento="cerca", baixo=True),
    # Castelo (recinto norte, mais alto): planta retangular, com o ângulo nordeste curvo e a reentrância
    # do antigo cubelo (SIPA)
    "muro_recintos": dict(pts=[(-16.4, 21.4), (-13.0, 21.5), (-2.0, 21.5), (10.0, 21.6), (14.0, 21.7), (20.0, 22.3)],
                          esp=1.7, elemento="castelo"),
    "castelo_nascente": dict(pts=[(20.0, 22.3), (17.6, 26.0), (17.3, 33.0), (19.0, 36.0), (18.6, 45.0), (17.6, 55.0),
                                  (17.0, 59.0), (14.0, 62.0), (9.0, 63.5), (3.0, 64.5)],
                             esp=1.7, elemento="castelo"),
    "castelo_norte": dict(pts=[(3.0, 64.5), (-2.0, 64.8), (-7.0, 65.1), (-13.0, 65.2)], esp=1.7, elemento="castelo"),
    "castelo_poente": dict(pts=[(-13.0, 65.2), (-13.3, 55.0), (-13.6, 45.0), (-14.6, 35.0), (-15.6, 28.0), (-16.4, 21.4)],
                           esp=1.6, elemento="castelo", baixo=True),
}
# Reduto na ponta sul: plataforma retangular de muralha, cheia, à cota do topo do pano nascente
# (MDS: 1021,3 m), saliente para sul e poente; é a "frente sul estreita e retilínea" do SIPA.
REDUTO = np.array([(-16.3, -70.4), (-4.3, -70.4), (-4.3, -61.4), (-16.3, -61.4)])
# Vestígios da construção quadrangular junto ao muro norte da cerca, com acesso a norte (SIPA: talvez a
# capela de Nossa Senhora dos Remédios ou de Santa Bárbara), medidos no MDS
CAPELA = np.array([(7.0, 9.3), (12.6, 9.3), (12.6, 14.7), (7.0, 14.7)])
MARCO = np.array([3.0, 44.5])  # marco geodésico no ponto mais alto (pico estreito de 2 m no MDS)
# Portas (posição no OSM ou no SIPA e nas fotografias; tipo de arco pelo SIPA)
# Revisão do perito (13 nov. 2026): os vãos atravessam o pano de lado a lado (antes eram faces pretas), com
# intradorso de pedra, chão de saibro e o terreno aberto num corredor diante de cada boca (corredor: largura;
# fora/dentro: patamar à cota da soleira; rampa: inclinação depois do patamar). Aduelas grandes da pedra do pano
# (Sol 8, Recintos 11, Traição 9), sem impostas; Porta do Sol com 1,15 m de vão, pés-direitos de 1,8 m e arco
# redondo e baixo do lado de dentro (Commons: Castle of Castro Laboreiro 13, 14, 18; Castelo de Castro Laboreiro).
# Folhas de madeira: Sol entreaberta (verde-água), Traição aberta (verde-escuro), Fonte fechada (madeira velha).
PORTAS = {
    "porta_sol": dict(pano="cerca_nascente", ponto=(6.8, -54.9), arco="quebrado", arco_dentro="pleno", largura=1.15,
                      nascenca=1.8, aduelas=8, corredor=1.6, fora=1.5, dentro=1.5, rampa=0.18,
                      folhas=((0.31, 0.50, 0.48), 40)),
    "porta_fonte": dict(pano="cerca_nascente", depois_de=("porta_sol", 7.0), arco="reto", largura=1.1, nascenca=1.9,
                        corredor=1.4, fora=1.0, dentro=1.0, rampa=0.2, folhas=((0.46, 0.43, 0.38), 0)),
    # Refazer 1.0 (condições G02, foto 30 com escala): vão de c. 1,25 m e fecho a c. 2,45 m (antes 1,4 x 2,3 m)
    "porta_recintos": dict(pano="muro_recintos", ponto=(-2.0, 22.1), arco="pleno", largura=1.25, nascenca=1.82, aduelas=11,
                           corredor=1.8, fora=1.0, dentro=1.0, rampa=0.2),
    "porta_traicao": dict(pano="castelo_norte", ponto=(-7.4, 65.5), arco="pleno", largura=1.6, nascenca=1.8, aduelas=9,
                          misulas=True, corredor=2.2, fora=0.6, dentro=4.0, rampa=0.25, folhas=((0.18, 0.31, 0.27), 75)),
}


def P(x, y):  # noqa: F811 (aqui a origem é o centro da maqueta)
    return np.array([x, y], dtype=float) - CENTRO


def ajustar_crista(linha, maximo=2.5):
    """Encosta a linha à crista do pano no relevo local do MDS: em cada vértice procura, na normal e até
    `maximo` metros, o ponto mais saliente; só desloca quando a crista se destaca (> 0,5 m) do que está
    sob a linha. As muralhas aparecem na nuvem de pontos ora como solo ora como vegetação, por isso aqui
    não se separam as classes. Os deslocamentos são filtrados ao longo do pano; as pontas ficam."""
    linha = densificar(linha, 1.0)
    nrm = desvio(linha, 1.0) - linha
    ds = np.arange(-maximo, maximo + 0.01, 0.25)
    xy = linha[:, None, :] + nrm[:, None, :] * ds[None, :, None]
    z = amostra(LOC, xy[..., 0], xy[..., 1]) - 0.12 * np.abs(ds)[None, :]
    k = np.argmax(z, axis=1)
    z0 = z[:, len(ds) // 2]
    d = np.where(z[np.arange(len(linha)), k] - z0 > 0.5, ds[k], 0.0)
    d[:2] = d[-2:] = 0.0
    d = mediana_movel(d, 7)
    d = np.convolve(np.pad(d, 3, mode="edge"), np.ones(7) / 7, mode="valid")
    return linha + nrm * d[:, None], d


def perfil(linha, esp, baixo=False):
    """Mede um pano no LiDAR, vértice a vértice: topo no MDS (percentil 92 das células num raio de 1 m,
    filtrado ao longo do pano), pé exterior e chão interior no MDT. Devolve a linha densificada, topo,
    pé exterior e chão interior (z da cena)."""
    linha, desl = ajustar_crista(linha)
    if np.abs(desl).max() > 0.5:
        print(f"  linha ajustada ao MDS: deslocamento máx. {np.abs(desl).max():.1f} m, mediano {np.median(np.abs(desl)):.1f} m")
    topo = np.array([medir(centro=p, raio=1.0, q=92, sem_veg=False) for p in linha])
    topo = mediana_movel(topo, 5)
    fora = np.min([cota(*desvio(linha, -(esp / 2 + d)).T) for d in (1.0, 1.5, 2.0)], axis=0)
    dentro_ = np.median([cota(*desvio(linha, esp / 2 + d).T) for d in (1.0, 1.5, 2.0)], axis=0)
    chao = np.maximum(fora, dentro_)
    if baixo:  # troços baixos entre os penedos: o que o LiDAR mede acima disto é rocha
        topo = np.clip(topo, dentro_ + 0.9, dentro_ + 2.4)
    topo = np.clip(topo, chao + 0.8, chao + 7.0)  # copas encostadas ao pano não sobem o topo
    topo = mediana_movel(topo, 3)
    if baixo:  # o chão de dentro salta de penedo em penedo: o coroamento destes troços corre liso
        topo = np.convolve(np.pad(topo, 3, mode="edge"), np.ones(7) / 7, mode="valid")
    return linha, topo, fora, dentro_


def medir(poly=None, centro=None, raio=None, q=95, sem_veg=True):  # noqa: F811
    v = celulas(poly, centro, raio, sem_veg)
    return float(np.percentile(v, q)) if len(v) >= 3 else float("nan")


def degraus(topo, salto=0.45):
    """Coroamento em degraus: onde o pano sobe ou desce, o topo fica em patamares horizontais com
    espelhos verticais, como nas fotografias (o adarve sobe aos lanços junto à Porta do Sol)."""
    k = min(9, len(topo) // 2 * 2 - 1)
    t_ = np.convolve(np.pad(topo, k // 2, mode="edge"), np.ones(k) / k, mode="valid") if k >= 3 else topo
    out = np.empty_like(topo)
    nivel, run = t_[0], 0
    for i, t in enumerate(t_):
        run += 1
        if abs(t - nivel) >= salto and run >= 3:  # patamares de 3 m pelo menos: nada de dentes
            nivel, run = t, 0
        out[i] = nivel
    return out


def degraus_longos(topo, salto=0.6, minimo=8):
    """Ponto de controlo da volta 1, item 2 (G03; foto 23): no pano E o caminho de ronda corre em patamares longos,
    de `minimo` vértices (1 m cada) pelo menos, com degrau só onde o topo medido muda `salto` m ou mais. Cada
    patamar fica à mediana do topo medido nele, por isso as cotas do LiDAR (G14) mantêm-se a ±0,3 m nas pontas e ao
    meio; um resto final curto junta-se ao patamar anterior."""
    t_ = np.convolve(np.pad(topo, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    cortes, i0 = [0], 0
    for i in range(1, len(t_)):
        seg = t_[i0:i + 1]
        if i - i0 >= minimo and abs(t_[i] - np.median(seg[:-1])) >= salto:
            cortes.append(i)
            i0 = i
    cortes.append(len(t_))
    if len(cortes) > 2 and cortes[-1] - cortes[-2] < minimo:
        del cortes[-2]
    out = np.empty_like(topo)
    for a_, b_ in zip(cortes[:-1], cortes[1:]):
        out[a_:b_] = np.median(t_[a_:b_])
    return out


def parede(m, linha, esp, topo, fora, dentro_, mat=0, mat_topo=3, fechada=False, escalonar=True, teto=None, piso=None,
           longos=False, bordos=None):
    """Pano de muralha arruinado ao longo da linha central (o exterior fica à direita): faces de cantaria
    até ao topo medido, sem parapeito nem ameias (SIPA: sem remate superior), e coroamento de lajes em
    patamares. Os panos descem 1,5 m abaixo do terreno para não ficarem no ar."""
    ext = desvio(linha, -esp / 2, fechada)
    inn = desvio(linha, esp / 2, fechada)
    n = len(linha)
    ze = np.minimum(fora, topo - 0.5) - 1.5
    zi = np.minimum(dentro_, topo - 0.5) - 1.5
    a = (degraus_longos(topo) if longos else degraus(topo)) if escalonar else topo
    if teto is not None:  # patamares medidos nas fotografias (Porta do Sol, muro entre recintos)
        a = np.minimum(a, teto)
    if piso is not None:
        a = np.maximum(a, piso)
    # sequência de (vértice, cota do topo); num degrau o vértice repete-se com as duas cotas
    # sem escalonar, o coroamento corre em rampa de vértice a vértice (revisão do perito, P1-14: antes cada
    # vértice fazia um degrau e o topo dos troços baixos saía em escadinha)
    seq = []
    for i in range(n):
        if escalonar and seq and a[i] != seq[-1][1]:
            seq.append((i, seq[-1][1]))
        seq.append((i, a[i]))
    if fechada:
        if escalonar and a[0] != seq[-1][1]:
            seq.append((0, seq[-1][1]))
        seq.append((0, a[0]))
    for (i, ai), (j, aj) in zip(seq[:-1], seq[1:]):
        if i == j:  # espelho do degrau: só a face vertical do coroamento
            m.face([(*ext[i], ai), (*ext[i], aj), (*inn[i], aj), (*inn[i], ai)], mat)
            continue
        m.face([(*ext[i], ze[i]), (*ext[j], ze[j]), (*ext[j], aj), (*ext[i], ai)], mat)
        m.face([(*inn[j], zi[j]), (*inn[i], zi[i]), (*inn[i], ai), (*inn[j], aj)], mat)
        m.face([(*ext[i], ai), (*ext[j], aj), (*inn[j], aj), (*inn[i], ai)], mat_topo)
        if bordos is not None:
            bordos.append((ext[i], ext[j], inn[i], inn[j], ai, aj))
        m.face([(*ext[j], ze[j]), (*ext[i], ze[i]), (*inn[i], zi[i]), (*inn[j], zi[j])], mat)
    if not fechada:
        for i in (0, n - 1):
            m.face([(*ext[i], ze[i]), (*inn[i], zi[i]), (*inn[i], a[i]), (*ext[i], a[i])], mat)
    return ext, inn, a


def vao_reto(m, centro, u, normal, largura, soleira, altura, mat_escuro, mat_cant, escuro=True):
    """Porta de verga reta: vão escuro (se escuro), ombreiras de silhares alternados e verga inteiriça."""
    w = largura / 2
    if escuro:
        m.face([(*(centro - u * w + normal * 0.03), soleira), (*(centro + u * w + normal * 0.03), soleira),
            (*(centro + u * w + normal * 0.03), soleira + altura), (*(centro - u * w + normal * 0.03), soleira + altura)], mat_escuro)
    zs = np.linspace(soleira, soleira + altura, 5)
    for j in range(4):
        e_ = 0.45 if j % 2 == 0 else 0.3
        for sg in (-1, 1):
            m.caixa(centro + u * sg * (w + e_ / 2) + normal * 0.03, u, e_, 0.06, zs[j] + 0.02, zs[j + 1] - 0.02, mat_cant)
    m.caixa(centro + normal * 0.04, u, largura + 0.9, 0.08, soleira + altura, soleira + altura + 0.45, mat_cant)


def no_pano(pano, ponto):
    """Índice do vértice do pano (já medido) mais próximo de um ponto, tangente e normal exterior."""
    lin = PERFIS[pano][:, :2]
    i = int(np.argmin(np.hypot(*(lin - ponto).T)))
    i = min(max(i, 1), len(lin) - 2)
    t = unit(lin[i + 1] - lin[i - 1])
    return i, lin[i], t, np.array([t[1], -t[0]])


# ---------------------------------------------------------------- terreno e afloramentos


def rebaixar(X, Y, Z):
    """Debaixo das muralhas, do reduto e dos vestígios, o MDT apanha às vezes o topo dos panos (pontos
    classificados como solo): aí o terreno desce ao chão vizinho, para os volumes não ficarem enterrados."""
    from scipy.spatial import cKDTree
    Z = Z.copy()
    for s_, (lin, esp, topo, fora, dentro_) in MEDIDOS.items():
        baixo_ = np.minimum(fora, dentro_) - 0.2
        arv = cKDTree(lin)
        x0, y0 = lin.min(0) - esp
        x1, y1 = lin.max(0) + esp
        sel = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
        d, _, _ = distancia(X[sel], Y[sel], lin)
        _, k = arv.query(np.stack([X[sel], Y[sel]], 1))
        perto = d < esp / 2 + 0.3
        if s_ in PENEDO:  # onde o muro se interrompe no penedo, a rocha fica como está
            perto &= ~PENEDO[s_][k]
        zz = Z[sel]
        zz[perto] = np.minimum(zz[perto], baixo_[k[perto]])
        Z[sel] = zz
    for poly, folga in ((CAPELA, 0.2),):
        dentro_r = dentro(X, Y, desvio(poly, -folga, True))
        if dentro_r.any():
            Z[dentro_r] = np.minimum(Z[dentro_r], float(np.percentile(Z[dentro_r], 10)) - 0.5)
    return Z


def rocha_ao_pe(X, Y, Z):
    """À frente dos panos assentes, o terreno sobe (só sobe) ao pé da face de fora e desce dali em rocha
    (TALUDE_ROCHA), com bordos contínuos; nos troços de penedo sobe até ao topo medido. Longe das portas."""
    Z = Z.copy()
    for s_, pe in PE_ROCHA.items():
        lin, esp, topo = MEDIDOS[s_][:3]
        pe = np.where(PENEDO[s_], topo, pe)
        ln = shapely.LineString(lin)
        ss = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lin, axis=0), axis=1))])
        lado = ln.buffer(-10.0, single_sided=True)  # o lado de fora (à direita da linha)
        x0, y0, x1, y1 = lado.bounds
        sel = (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
        xs, ys = X[sel], Y[sel]
        pts = shapely.points(xs, ys)
        d = shapely.distance(ln, pts)
        alvo = np.interp(shapely.line_locate_point(ln, pts), ss, pe) - TALUDE_ROCHA * np.clip(d - (esp / 2 + 0.4), 0, None)
        ok = shapely.contains_xy(lado.buffer(0.05), xs, ys)
        for pid, (i, p, t, n_, sole) in PONTOS_PORTA.items():
            if PORTAS[pid]["pano"] == s_:
                ok &= np.hypot(xs - p[0], ys - p[1]) > 3.0
        zz = Z[sel]
        zz[ok] = np.maximum(zz[ok], alvo[ok])
        Z[sel] = zz
    return Z


def penedo_sol(X, Y, Z):
    """Ponto de controlo da volta 1, item 3 (fotos 21, 22, 39, 41 e 51): a norte da Porta do Sol, por fora, um penedo
    grande sobe quase até ao topo do pano, que assenta nele. O MDT não o tem (fica debaixo do pano e mal
    classificado). Aqui a rocha sobe (só sobe) junto à face de fora, de 1,3 m a 10 m a norte do eixo da porta, até
    0,9 m abaixo do coroamento, e desce para fora em lomba arredondada; fica pintada como afloramento."""
    i, p, t, n_, sole = PONTOS_PORTA["porta_sol"]
    lin, esp = MEDIDOS["cerca_nascente"][:2]
    ss = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lin, axis=0), axis=1))])
    S = (X - p[0]) * t[0] + (Y - p[1]) * t[1]
    D = (X - p[0]) * n_[0] + (Y - p[1]) * n_[1]
    sel = (S > 0.8) & (S < 11.0) & (D > esp / 2 - 0.4) & (D < esp / 2 + 7.0)
    s_, d_ = S[sel], np.maximum(D[sel] - esp / 2, 0.0)
    teto_s = np.interp(ss[i] + s_, ss, TETO["cerca_nascente"])
    alto = teto_s - 0.9
    # sobe de c. 2,2 m acima da soleira junto à ombreira até ao alto, e esbate-se a norte (8–11 m)
    w_s = np.clip((s_ - 1.3) / 1.2, 0, 1) * np.clip((11.0 - s_) / 3.0, 0, 1)
    pe = sole + 2.2 + (alto - sole - 2.2) * np.clip((s_ - 1.3) / 2.5, 0, 1)
    z_ = pe - 0.45 * d_ - 0.10 * d_ ** 2
    z_ = z_ + 0.25 * (fbm(X[sel] * 1.0, Y[sel] * 1.0, 1.4, 91) - 0.5)
    zz = Z[sel]
    alvo = zz + (np.maximum(zz, z_) - zz) * w_s
    Z = Z.copy()
    Z[sel] = alvo
    MEDIDAS["penedo_porta_sol"] = {"acima_da_soleira_max": round(float(np.max(alvo - sole)), 2)}
    return Z


def escada_norte_geom():
    """Lanço da escada metálica do portal norte: do patamar (1 m) até onde o MDT desce 2,5 m ou mais."""
    i, p, t, n_, sole = PONTOS_PORTA["porta_traicao"]
    esp_n = MEDIDOS["castelo_norte"][1]
    pat0 = p + n_ * (esp_n / 2)
    ini = pat0 + n_ * 1.0
    L = 6.0
    for d in np.arange(0.5, 7.0, 0.25):
        if cota(*(ini + n_ * d)) <= sole - 2.5:
            L = float(d)
            break
    return pat0, ini, L, float(cota(*(ini + n_ * L))), t, n_, sole


def cavar_escada(X, Y, Z):
    """Volta 1 (técnico, G10: Escada_Norte enterrada 2,8 m na 0.9): o penedo a nascente da escada do portal norte
    subia acima do lanço e engolia o banzo. Debaixo do patamar e do lanço (e 0,4 m para cada lado) o chão desce para
    5 cm abaixo dos degraus; fora disso, talude de 2:1. Só rebaixa."""
    pat0, ini, L, fundo_e, t, n_, sole = escada_norte_geom()
    S = (X - ini[0]) * t[0] + (Y - ini[1]) * t[1]
    D = (X - ini[0]) * n_[0] + (Y - ini[1]) * n_[1]
    lado = np.maximum(np.abs(S) - (1.1 / 2 + 0.4), 0.0)
    sel = (D > -1.0) & (D < L + 0.3) & (lado < 2.0)
    linha = np.where(D < 0, sole, sole + (fundo_e - sole) * np.clip(D / L, 0, 1)) - 0.3
    lim = linha + 2.0 * lado
    Z = Z.copy()
    Z[sel] = np.minimum(Z[sel], lim[sel])
    return Z


def construir_terreno():
    passo = 0.5
    n = int(2 * RAIO / passo) + 1
    xs = np.linspace(-RAIO, RAIO, n)
    X, Y = np.meshgrid(xs, xs)
    Z0 = cota(X, Y)
    Z = cavar_escada(X, Y, abrir_portas(X, Y, penedo_sol(X, Y, rocha_ao_pe(X, Y, rebaixar(X, Y, Z0)))))
    subida = Z > Z0 + 0.3  # rocha posta à frente dos panos assentes: pinta-se como afloramento
    gy, gx = np.gradient(Z0, passo)
    decl = np.degrees(np.arctan(np.hypot(gx, gy)))
    curv = ndi.laplace(ndi.gaussian_filter(Z0, 1.0))  # > 0 nas fissuras e nos pés dos penedos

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

    # Cores por vértice (sRGB), guiadas pela ortoimagem da nuvem de pontos: erva seca dourada no
    # recinto e nas encostas, mato verde-escuro, e o granito cinzento-claro onde ele aflora (ortoimagem
    # clara e pouco saturada, ou declive forte), com as fissuras mais escuras.
    xv, yv, zv = V[:, 0], V[:, 1], V[:, 2]
    dv = decl[usados]
    cv = curv[usados]
    orto = ortofoto(xv, yv)
    lum = orto.mean(1)
    sat = orto.max(1) - orto.min(1)
    verde = np.clip((orto[:, 1] - (orto[:, 0] + orto[:, 2]) / 2) * 9 + 0.25, 0, 1)
    ci = np.clip(np.round((xv + LMEIO) / LPASSO).astype(int), 0, VEG.shape[1] - 1)
    ri = np.clip(np.round((yv + LMEIO) / LPASSO).astype(int), 0, VEG.shape[0] - 1)
    sob = np.zeros(len(xv))
    for dr in (-2, 0, 2):
        for dc in (-2, 0, 2):
            sob += VEG[np.clip(ri + dr, 0, VEG.shape[0] - 1), np.clip(ci + dc, 0, VEG.shape[1] - 1)]
    sob = np.clip(sob / 9 * 1.5, 0, 1)
    verde = np.maximum(verde, sob)
    seca = np.array([0.76, 0.66, 0.43])
    erva = np.array([0.50, 0.53, 0.32])
    mato = np.array([0.33, 0.38, 0.24])
    folhada = np.array([0.40, 0.37, 0.25])  # chão do souto: folha de castanheiro e de sobreiro
    cob = amostra(COBERTO, xv, yv)
    cor = seca * (1 - verde[:, None]) + erva * verde[:, None]
    cor = cor * (1 - sob[:, None] * 0.6) + mato * sob[:, None] * 0.6
    fl = np.clip((cob - 0.35) / 0.4, 0, 1)[:, None] * 0.55
    cor = cor * (1 - fl) + folhada * fl
    # o ruído leva a cota, para as faces a pique não ficarem às riscas verticais
    cor = cor * (0.93 + 0.14 * fbm(xv + 0.6 * zv, yv - 0.4 * zv, 5.0, 3))[:, None]
    # Rocha: onde a ortoimagem é clara e pouco saturada (as lajes e os penedos), e nas faces quase a
    # pique fora do arvoredo; debaixo das árvores o declive sozinho não faz rocha (ali é souto).
    rocha = np.clip((lum - 0.52) * 5, 0, 1) * np.clip((0.17 - sat) * 9, 0, 1) * (1 - sob)
    rocha = np.maximum(rocha, np.clip((dv - 52) / 10, 0, 1) * np.clip(1 - cob * 2.5, 0, 1))
    rocha = np.maximum(rocha, subida[usados].astype(float))
    rocha = ndi_suave(rocha, usados, X.shape)
    gran = np.array([0.47, 0.475, 0.485]) * (0.88 + 0.2 * fbm(xv + 0.7 * zv, yv - 0.5 * zv, 3.0, 5))[:, None]
    gran = gran * (1 - np.clip(cv * 1.6, -0.12, 0.30))[:, None]  # fissuras escuras, lombas claras
    gran = gran * (0.9 + 0.1 * np.clip(lum / 0.75, 0, 1.2))[:, None]
    cor = cor * (1 - rocha[:, None]) + gran * rocha[:, None]

    rocha_f = rocha[faces].mean(1) > 0.5
    cor_lin = np.clip(cor, 0, 1) ** 2.2
    obs = {}
    # O chão (fora das lajes e penedos) já não se pinta com a cor da ortoimagem (método "metro a metro", 25 nov. 2026):
    # cada classe (erva seca, relva, mato, terra dos trilhos) é um objeto com material nítido, a partir de dados/chao.json
    # (chao.py). As cores por vértice de cima só servem aqui para decidir a rocha e pintar os Afloramentos.
    MEDIDAS["terreno"] = {"vertices": int(len(V)), "faces_rocha": int(rocha_f.sum()), "faces": int(len(faces))}
    # Volta 1 completa (G11, chão por classes nítidas): a orla da rocha vinha das células de 0,5 m da grelha e lia-se
    # às escadinhas nas aéreas (V01, V03). Agora o contorno das células passa por cortes de Chaikin (kit.solo, como os
    # bordos das classes) e a rocha é recortada por esse contorno (kit.chao.malhas); o chão das classes é recortado
    # pelo mesmo polígono, por isso não há fendas. A cor por vértice continua a vir da grelha (vizinho mais próximo).
    Ir, Jr = I[rocha_f], J[rocha_f]
    rochas_px = shapely.union_all(shapely.box(X[Ir, Jr], Y[Ir, Jr], X[Ir, Jr] + passo, Y[Ir, Jr] + passo))
    rochas = shapely.union_all([_solo._alisar_pol(p_, 3, 0.03) for p_ in shapely.get_parts(rochas_px)
                                if p_.area > 0.2]).buffer(0)
    # chão por classes, recortado onde ficam os afloramentos (o mesmo polígono, para não haver fendas)
    classes = chao.ler(AQUI / "dados" / "chao.json")
    # volta 1 completa: bordos sem escadinha (kit.solo.alisar) e as texturas finas do kit (kit/solo.py)
    classes = _solo.alisar(classes, shapely.union_all(list(classes.values())))
    # Volta 2 (revisão 1, item 3, G11): a classe "rocha" do chao.json (declive > 48° e lajes claras) ia para um objeto
    # Chao_rocha com a UV de cima, que esticava a textura em listas verticais nas encostas a pique (X05). Passa toda para
    # os Afloramentos, que têm a UV pela face dominante (uv_mundo, caixa=True).
    rocha_cl = classes.pop("rocha", shapely.Polygon())
    rochas = shapely.union_all([rochas, rocha_cl]).buffer(0)
    # Volta 2 (item 1): as manchas da grelha de 0,5 m (e as da classe rocha) ainda tinham degraus em escada nas aéreas.
    # Fecho de 0,45 m (enche os cantos reentrantes e as frestas, nunca tira rocha) e três cortes de Chaikin (arredondam
    # os cantos salientes): orla de rocha corrida, nítida, sem escadinha.
    rochas = rochas.buffer(0.45, quad_segs=4).buffer(-0.45, quad_segs=4)
    rochas = shapely.union_all([_solo._alisar_pol(p_, 3, 0.03) for p_ in shapely.get_parts(rochas)
                                if p_.area > 0.2]).buffer(0)
    # Volta 2 (item 1, G11/V04): sem a laje lisa por cima do trilho e da erva à frente do muro entre recintos
    # (x −3 a +6, 10 a 20 m a S do muro); o trilho da foto 30 (chao.py) fica aberto, a 0,15 m da rocha que fica junto
    # à porta; as três lajes baixas do chao.py ficam (vieram na classe rocha).
    # a O do trilho, entre a laje tirada e o pé do muro, a foto 30 tem erva e não rocha: sai também (fica a rocha a
    # menos de 1,7 m do muro e a do penedo a O, x < −9)
    laje_v04 = shapely.union_all([shapely.box(-3.5, 1.0, 6.5, 13.0), shapely.box(-9.0, 12.0, -2.4, 19.8)])
    # o corte não pode deixar a rocha com arestas direitas: contorno com ±0,5 m de ruído e alisado (Chaikin)
    _c = np.asarray(shapely.segmentize(laje_v04, 0.4).exterior.coords)[:-1]
    _d = 0.5 * (2 * fbm(_c[:, 0] * 1.0, _c[:, 1] * 1.0, 2.5, 91) - 1)
    _cc = _c.mean(0)
    _r = _c - _cc
    _c = _c + _r / np.maximum(np.linalg.norm(_r, axis=1, keepdims=True), 1e-6) * _d[:, None]
    laje_v04 = _solo._alisar_pol(shapely.Polygon(np.vstack([_c, _c[:1]])).buffer(0), 3, 0.03).buffer(0)
    trilho_v04 = classes.get("terra", shapely.Polygon()).intersection(shapely.box(-8.0, -1.5, 8.0, 20.9)).buffer(0.15)
    lajes_v04 = rocha_cl.intersection(shapely.box(-8.0, -1.5, 5.5, 20.9))  # as lajes da foto 30 (chao.py)
    rochas = shapely.union_all([rochas.difference(laje_v04).difference(trilho_v04), lajes_v04]).buffer(0)
    rochas = shapely.union_all([p_ for p_ in shapely.get_parts(rochas) if p_.area > 0.2])
    Vr, Fr = chao.malhas({"rocha": rochas}, xs, Z, raio=RAIO - passo * 0.6)["rocha"]
    # Volta 2 (item 1 e 3, G11): a cor por vértice dos Afloramentos vinha da grelha de 0,5 m com a rocha "suave"
    # misturada com a erva (orla borrada e amarelada, xadrez de 0,5 m) e com fissuras pela curvatura de cada coluna da
    # grelha (listas verticais nas faces a pique, X02). Agora é só o tom do granito, com variação larga (6 a 14 m) num
    # ruído em 3D, calculada em cada vértice da malha: a orla da rocha fica nítida e o grão vem da textura (rock_01).
    xr, yr, zr = Vr[:, 0], Vr[:, 1], Vr[:, 2]
    v_ = (0.85 + 0.26 * fbm(xr + 0.6 * zr, yr - 0.5 * zr, 9.0, 5)) * (0.94 + 0.12 * fbm(xr - 0.4 * zr, yr + 0.7 * zr, 4.0, 6))
    cor_v = (np.array([0.47, 0.475, 0.485]) * v_[:, None]).clip(0, 1) ** 2.2
    obs = {}
    me = bpy.data.meshes.new("afloramentos")
    me.from_pydata(Vr.tolist(), [], Fr.tolist())
    me.update()
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.hstack([cor_v, np.ones((len(Vr), 1))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca
    me.shade_smooth()
    ob = novo_objeto("Afloramentos", me, "afloramentos", mat="granito", pai=GRUPOS["Afloramentos"])
    ob.data.materials.clear()
    ob.data.materials.append(MATS["rocha_aflora"])
    uv_mundo(ob, 8.0, caixa=True)
    obs["Afloramentos"] = ob
    pecas = chao.malhas(classes, xs, Z, raio=RAIO - passo * 0.6, recorte=rochas)
    # Volta 2 (revisão 1, item 2, G11): o solo da ortofoto (kit.solo.solo_orto, volta 1) fazia manchas brancas fora do
    # recinto (V01, V03, G_topo: as sombras clareadas e as copas tiradas tomavam o tom das lajes claras), onde as fotos
    # têm mato escuro e rocha cinzenta. Sai, como em Lanhoso: todo o chão vai por classes com as texturas finas do kit e
    # a cor medida (PALETA_CHAO: M03 erva seca, M04 terra).
    obs_c = _solo.objetos(pecas, pai=GRUPOS["Terreno"], paleta=PALETA_CHAO)
    MEDIDAS["solo_orto"] = None
    for nome_, ob_ in obs_c.items():
        uv_chao_caixa(ob_, _KMATS_SOLO[f"chao_{nome_}"]["metros"])
    if "erva" in obs_c:
        tufos_erva(obs_c["erva"])
    if "terra" in obs_c:
        obs_c["terra"]["elemento"] = "caminhos"
    MEDIDAS["chao"] = {n: {"area_m2": round(float(classes[n].intersection(chao.disco(RAIO)).area), 1),
                           "triangulos": int(len(f))} for n, (_v, f) in pecas.items()}

    # borda circular e base de maqueta de museu (saia e fundo)
    anel_d = chao.borda_disco(xs, Z, RAIO - passo * 0.6)
    bxy, bz = anel_d[:, :2], anel_d[:, 2]
    fundo = float(bz.min()) - 14.0
    k = len(bxy)
    anel = np.stack([bxy[:, 0], bxy[:, 1], bz], 1)
    verts = anel.tolist() + [[p[0], p[1], fundo] for p in anel]
    fs = [[i, (i + 1) % k, k + (i + 1) % k, k + i] for i in range(k)]
    fs.append(list(range(2 * k - 1, k - 1, -1)))
    mb = bpy.data.meshes.new("base")
    mb.from_pydata(verts, [], fs)
    mb.update()
    novo_objeto("Base", mb, None, mat="base", pai=GRUPOS["Terreno"])
    return Z


def _area_tri(V_, F_):
    T_ = V_[F_]
    return float(np.linalg.norm(np.cross(T_[:, 1] - T_[:, 0], T_[:, 2] - T_[:, 0])[:, :2], axis=1).sum() / 2)


def recinto():
    """Polígono dos dois recintos (cerca da vila e castelo) com o reduto, pelas linhas dos panos."""
    pp = lambda k: [tuple(q) for q in PANOS[k]["pts"]]
    sul = shapely.Polygon(pp("cerca_nascente") + pp("muro_recintos")[::-1] + pp("cerca_poente"))
    norte = shapely.Polygon(pp("muro_recintos") + pp("castelo_nascente")[1:] + pp("castelo_norte")[1:] + pp("castelo_poente")[1:])
    return shapely.union_all([shapely.make_valid(sul), shapely.make_valid(norte), shapely.Polygon(REDUTO)]).buffer(0)


def ndi_suave(v, usados, forma):
    """Suaviza um valor por vértice na grelha do terreno (para a orla da rocha não ficar serrilhada)."""
    g = np.zeros(forma)
    g[usados] = v
    w = ndi.gaussian_filter(usados.astype(float), 0.8)
    g = ndi.gaussian_filter(g, 0.8) / np.maximum(w, 1e-6)
    return g[usados]


# ---------------------------------------------------------------- cena


bpy.ops.wm.read_factory_settings(use_empty=True)
RAIZ_OB = bpy.data.objects.new("Castelo_Castro_Laboreiro", None)
bpy.context.scene.collection.objects.link(RAIZ_OB)
RAIZ_OB["origem_lat"], RAIZ_OB["origem_lon"] = LAT0, LON0
RAIZ_OB["centro_m"] = [float(CENTRO[0]), float(CENTRO[1])]
RAIZ_OB["cota_zero"] = ZREF
RAIZ_OB["variante"] = CFG["variante"]
RAIZ_OB["versao"] = CFG["versao"]
GRUPOS = {}
for g in ["Terreno", "Afloramentos", "Castelo", "Cerca", "Portas", "Reduto", "Vestigios", "Caminhos", "Vegetacao"]:
    e = bpy.data.objects.new(g + "_grupo", None)
    bpy.context.scene.collection.objects.link(e)
    e.parent = RAIZ_OB
    GRUPOS[g] = e

COR_PEDRA = (0.60, 0.60, 0.59)      # sRGB, afinada na vitrina contra M01
COR_CANTARIA = (0.72, 0.71, 0.68)   # aduelas mais claras do que o pano (fotos 30, 41, 50)
from kit import solo as _solo  # noqa: E402
_TEX_ADARVE, _ALT_ADARVE = _solo.textura_saibro_fino(n=1024, metros=6.0)
_TEX_ADARVE = _TEX_ADARVE * np.array((0.76, 0.72, 0.64))
from kit.materiais import MATS as _KMATS_SOLO  # noqa: E402


def textura_erva_tufos(n=1024, metros=8.0, semente=19):
    """Volta 2 (revisão 1, item 1, G11/V04): a erva seca lia-se como areia rosada lisa. Parte da erva fina do kit
    (traços de 5–12 cm, verde e palha) e junta-lhe tufos: manchas de 0,3–1,2 m mais verdes e mais escuras (a erva viva
    na base dos tufos), claros de palha e alguma terra à vista, como na foto 30. Média 1 por canal (a cor é a da
    PALETA_CHAO, M03). Só nesta maqueta: o kit não muda."""
    t, alt = _solo.textura_erva_fina(n=n, metros=metros, semente=semente)
    from kit.chao_blender import pfbm as _pf_
    m_px = n / metros
    tufo = _pf_(n, max(4, int(metros * 1.6)), semente + 40, 3)          # manchas de c. 0,6 m
    largo = _pf_(n, max(2, int(metros / 2.5)), semente + 41, 3)          # manchas de 2–3 m
    verde = np.clip((tufo - 0.50) / 0.12, 0, 1) * np.clip((largo - 0.30) / 0.3, 0.4, 1)
    seco = np.clip((0.42 - tufo) / 0.12, 0, 1)
    t = t * (1 - 0.8 * verde[..., None]) + t * np.array([0.72, 0.88, 0.62]) * 0.8 * verde[..., None]
    t = t * (1 - 0.35 * seco[..., None]) + t * np.array([1.10, 1.05, 0.95]) * 0.35 * seco[..., None]
    t = t * (0.90 + 0.20 * largo)[..., None]
    alt = alt + 0.4 * verde - 0.2 * seco
    del m_px
    return np.clip(t / t.reshape(-1, 3).mean(0), 0, 2.5), alt


_solo.TEXTURAS["erva_tufos"] = (textura_erva_tufos, 8.0, 1024, 512, 2.2, 0.7)
PALETA_CHAO["erva"]["textura"] = "erva_tufos"


def uv_chao_caixa(ob, metros):
    """Volta 2 (revisão 1, itens 2 e 3, G11): a UV de cima do kit (chao_blender.objetos) esticava a textura nas
    encostas a pique (o mato da encosta poente às listas, X05). Nas faces com inclinação > 50° a UV passa a ser a
    projeção pelo eixo horizontal dominante da normal (como a dos Afloramentos); nas outras fica a de cima."""
    me = ob.data
    nv = len(me.vertices)
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    nf = len(me.polygons)
    nrm = np.empty(nf * 3, np.float32)
    me.polygons.foreach_get("normal", nrm)
    nrm = nrm.reshape(-1, 3)
    ls = np.empty(nf, np.int32)
    me.polygons.foreach_get("loop_start", ls)
    lt = np.empty(nf, np.int32)
    me.polygons.foreach_get("loop_total", lt)
    face_de_loop = np.repeat(np.arange(nf), lt)
    n_ = nrm[face_de_loop]
    p_ = co[lv]
    uv = p_[:, :2].copy()
    ingreme = np.abs(n_[:, 2]) < math.cos(math.radians(50))
    ex = ingreme & (np.abs(n_[:, 0]) >= np.abs(n_[:, 1]))
    ey = ingreme & ~ex
    uv[ex] = p_[ex][:, [1, 2]]
    uv[ey] = p_[ey][:, [0, 2]]
    me.uv_layers[0].data.foreach_set("uv", (uv / metros).astype(np.float32).ravel())
    return int(ingreme.sum())


def tufos_erva(ob):
    """Volta 2 (item 1): variação larga da erva seca (±8 % em manchas de 3–6 m, mais verde ou mais palha), por cima da
    de ±5 % do kit, para o recinto não ficar de um tom só."""
    me = ob.data
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    g = fbm(co[:, 0], co[:, 1], 4.5, 77)
    ganho = np.stack([0.94 + 0.12 * g, 0.97 + 0.06 * g, 0.92 + 0.14 * g], 1) ** 2.2
    ca = me.color_attributes["Col"]
    C = np.empty(len(ca.data) * 4, np.float32)
    ca.data.foreach_get("color", C)
    C = C.reshape(-1, 4)
    C[:, :3] *= ganho[:len(C)] if len(C) == len(co) else 1.0
    ca.data.foreach_set("color", C.ravel())


# Pedra: silhares desenhados um a um (kit.silhares, com o grão da foto de granito rock_01 da Poly Haven, CC0;
# créditos em medidas.json "texturas_foto"). Revisão do perito (13 nov.): a foto dava blocos miúdos com manchas
# azul-esbranquiçadas e repetia-se a cada 2,5 m. O real são silhares almofadados de arestas boleadas, em fiadas
# regulares de 0,40–0,45 m e 0,7–1,2 m de comprimento, juntas fundas e escuras, cinzento médio a claro (#8f9291 ao sol),
# crostas finas de líquen branco-acinzentado (3 m por imagem); afloramentos de granito com líquen (4 m por imagem, UV
# em caixa), quase sem cor: o tom vem da cor por vértice, como antes.
# Refazer 1.0 (volta 1, G12 e G16): 6,4 m por repetição a 320 px/m (antes 3 m, que se via em faixas), fiadas de
# 0,36–0,45 m e peças de 0,5–1,2 m (M01), juntas um pouco tortas, líquen claro; a cor média vem da vitrina contra o
# alvo M01 #999794 (laminas/cores.json).
# Volta 2 (revisão 1, item 5, G16): os silhares liam-se demasiado regulares, retangulares e com os cantos boleados
# iguais. Mais desvio de tom por pedra (0,13 → 0,17), juntas mais tortas e fiadas a ondular (irregular 0,12 → 0,22) e
# arestas gastas mais largas e desiguais (gasto 0,08 → 0,10 m); fiadas e comprimentos dentro da G12 (só parâmetros desta
# maqueta: o kit.silhares não muda).
UV_PEDRA = 6.4
TEX_PEDRA, _ALT_PEDRA = textura_silhares(n=2048, metros=UV_PEDRA, fiada=(0.36, 0.45), comp=(0.5, 1.2), cor=COR_PEDRA,
                                         desvio=0.17, paleta=[((1.0, 1.0, 1.0), 0.6), ((1.03, 1.0, 0.95), 0.25),
                                                              ((0.95, 0.97, 0.99), 0.15)], junta_m=0.016,
                                         junta_cor=(0.22, 0.22, 0.21), almofada=1.0, gasto_m=0.10, liquen=0.22,
                                         liquen_cor=(0.84, 0.85, 0.82), irregular=0.22, semente=111)
NRM_PEDRA = imagem("pedra_normal", normais(_ALT_PEDRA, 5.0))
material("pedra", (1, 1, 1), 0.92, imagem("pedra", TEX_PEDRA), normal=NRM_PEDRA)
material("sombra", (0.10, 0.09, 0.08), 1.0)
material("coroamento", (1, 1, 1), 0.97, imagem("coroa", TEX_PEDRA * np.array([0.86, 0.86, 0.80])), normal=NRM_PEDRA)  # topo dos panos: silhares à vista
material("erva_seca", (1, 1, 1), 0.97, imagem("erva", textura_grao() * np.array([0.72, 0.63, 0.42])))
material("cal", (0.95, 0.95, 0.93), 0.8)
material("terreno", (1, 1, 1), 0.97, imagem("grao", textura_grao()), vcor=True)
TEX_GRANITO, _ALT_GRANITO = textura_foto("rock_01", n=1024, metros=4.0, cor=(0.86, 0.86, 0.86), contraste=0.9,
                                         saturacao=0.15, liquen=0.10, liquen_cor=(0.95, 0.97, 0.92), semente=112)
material("granito", (1, 1, 1), 0.9, imagem("granito", TEX_GRANITO), vcor=True,
         normal=imagem("granito_normal", normais(_ALT_GRANITO, 6.0)), forca=0.8)
# Volta 2 (revisão 1, itens 1 e 3, G11): rocha dos Afloramentos com o granito procedimental do kit
# (kit.solo.textura_granito_solo: cristais, manchas de meteorização, diaclases, líquen claro e negro, musgo nas fendas),
# 8 m por repetição (com a foto a 4 m a repetição lia-se em xadrez nas aéreas, V01, e de perto era quase lisa, V04).
# UV pela face dominante; o tom vem da cor por vértice (M02).
TEX_ROCHA, _ALT_ROCHA = _solo.textura_granito_solo(n=1024, metros=8.0, semente=71)
TEX_ROCHA = np.clip(TEX_ROCHA * 0.82, 0, 1)
material("rocha_aflora", (1, 1, 1), 0.9, imagem("rocha_aflora", TEX_ROCHA), vcor=True,
         normal=imagem("rocha_aflora_normal", normais(_ALT_ROCHA, 6.0)), forca=0.8)
# Aduelas, ombreiras e cunhais (G16): granito de grão (rock_01) mais claro do que o pano, sem juntas desenhadas (cada
# peça é um volume próprio)
material("cantaria", (1, 1, 1), 0.9, imagem("cantaria", np.clip(TEX_GRANITO * np.array(COR_CANTARIA) / 0.86, 0, 1)),
         normal=imagem("cantaria_normal", normais(_ALT_GRANITO, 4.0)), forca=0.6)
# Caminho de ronda do pano E (ponto de controlo, item 2; foto 23): saibro e terra clara ao meio, as pedras de bordo
# são peças à parte (Cerca_Nascente_Bordos)
material("adarve", (1, 1, 1), 0.97, imagem("adarve", np.clip(_TEX_ADARVE, 0, 1)), normal=imagem("adarve_normal", normais(_ALT_ADARVE, 4.0)), forca=0.7)
_IMG_BORDO = imagem("pedras_bordo", np.clip(TEX_GRANITO * np.array(COR_PEDRA) / 0.86, 0, 1))
_NRM_BORDO = imagem("pedras_bordo_normal", normais(_ALT_GRANITO, 6.0))
material("pedras_bordo", (1, 1, 1), 0.92, _IMG_BORDO, normal=_NRM_BORDO, forca=0.9)
# Volta 2 (revisão 1, itens 8 e 9): a fiada em arco por cima das aduelas da porta do muro entre recintos e os muros
# baixos de pedra seca do recinto sul são pedras soltas da cor do pano, sem juntas desenhadas (cada pedra é um volume);
# a mesma imagem das pedras de bordo, mas um material por elemento (a pedra seca mais baça).
material("fiada_arco", (1, 1, 1), 0.92, _IMG_BORDO, normal=_NRM_BORDO, forca=0.9)
material("pedra_seca", (1, 1, 1), 0.97, _IMG_BORDO, normal=_NRM_BORDO, forca=1.0)
material("base", (0.33, 0.26, 0.20), 0.95)
material("trilho", (0.74, 0.66, 0.52), 0.97)
material("arvore", (1, 1, 1), 0.9, None, vcor=True)
material("ferro", (0.24, 0.25, 0.26), 0.55)
material("ferro_ferrugem", (0.48, 0.29, 0.20), 0.7)  # corrimãos da subida norte (#7a4a32, fotos Flickr)
material("chapa_xadrez", (0.60, 0.63, 0.64), 0.4)  # patamar de chapa xadrez galvanizada (#9aa0a3)
for pid_, d_ in PORTAS.items():  # tábuas das folhas, na cor de cada porta (fotografias)
    if "folhas" in d_:
        material("madeira_" + pid_, d_["folhas"][0], 0.85)

MEDIDAS = {}  # o que se mediu no LiDAR, para conferir e citar no castro-laboreiro.json
PERFIS = {}
MEDIDOS = {}

# Panos assentes nos penedos e a altura máxima da face de fora acima da rocha (frente poente da cerca e pano
# poente do castelo: troços baixos e finos entre penedos; pano norte do castelo: em cima de penedos enormes)
ASSENTES = {"cerca_poente": 2.8, "castelo_poente": 3.0, "castelo_norte": 4.5}
PE_ROCHA = {}   # cota do pé da face de fora (o topo da rocha) em cada vértice
PENEDO = {}     # vértices onde o penedo chega ao topo do pano (o muro interrompe-se)
TALUDE_ROCHA = 2.5  # declive da rocha que desce do pé do pano até encontrar o MDT (c. 68°)

print("perfis das muralhas…")
for s_, d_ in PANOS.items():
    lin = np.array([P(*p) for p in d_["pts"]])
    lin, topo, fora, dentro_ = perfil(lin, d_["esp"], d_.get("baixo", False))
    if s_ in ASSENTES:
        # assente nos penedos (revisão do perito, P1-4 e P1-14): a face de fora acaba na rocha, que o MDT
        # mostra debaixo do pano ou, onde o MDT é interpolado, no máximo ASSENTES[s_] m abaixo do topo
        mdt_l = cota(*lin.T)
        pe = np.minimum(np.maximum(mdt_l - 0.4, topo - ASSENTES[s_]), topo - 0.6)
        PE_ROCHA[s_] = pe
        fora = np.maximum(fora, pe + 1.2)  # o pano desce 1,5 m abaixo de fora: fica 0,3 m metido na rocha
        PENEDO[s_] = (topo - mdt_l) < 0.7  # o penedo chega ao topo do pano: aí não há muro
    PERFIS[s_] = np.stack([lin[:, 0], lin[:, 1], topo, fora, dentro_], 1)
    MEDIDOS[s_] = (lin, d_["esp"], topo, fora, dentro_)
    alt_e, alt_i = topo - (PE_ROCHA[s_] if s_ in PE_ROCHA else fora), topo - dentro_
    comp = float(np.sum(np.linalg.norm(np.diff(lin, axis=0), axis=1)))
    MEDIDAS[s_] = {"comprimento": comp, "topo": [float(topo.min() + ZREF), float(topo.max() + ZREF)],
                   "altura_exterior": [float(np.percentile(alt_e, 10)), float(np.percentile(alt_e, 90))],
                   "altura_interior": [float(np.percentile(alt_i, 10)), float(np.percentile(alt_i, 90))]}

# Portas: posição no pano medido (antes do terreno, que abre o corredor de cada uma, e dos panos, que se cortam no vão)
PONTOS_PORTA = {}
for pid, d_ in PORTAS.items():
    pano = d_["pano"]
    lin, esp, topo, fora, dentro_ = MEDIDOS[pano]
    if "ponto" in d_:
        i, p, t, n_ = no_pano(pano, P(*d_["ponto"]))
    else:  # a uma distância medida ao longo do pano a partir de outra porta
        ref, dist_ = d_["depois_de"]
        i0 = PONTOS_PORTA[ref][0]
        ss = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lin, axis=0), axis=1))])
        i = int(np.argmin(np.abs(ss - (ss[i0] + dist_))))
        i, p, t, n_ = no_pano(pano, lin[i])
    sole = float(min(cota(*(p + n_ * (esp / 2 + 0.7))), cota(*(p - n_ * (esp / 2 + 0.7)))))
    PONTOS_PORTA[pid] = (i, p, t, n_, sole)


# Troço da Porta do Sol (refazer 1.0, fotografias 21, 22, 39, 41, 51 e 79): por cima do vão o pano fica só c. 0,8 m
# acima do fecho do arco e sobe para norte em degraus de uma fiada (c. 0,45 m por 0,9 m) por cima do penedo; para sul
# desce aos patamares medidos. O MDS dá ali 1021,5 m porque apanha o penedo encostado ao pano (o topo mede-se num raio
# de 1 m), por isso o teto vem das fotografias e não do LiDAR.
TETO = {}
_i, _p, _t, _n, _sole = PONTOS_PORTA["porta_sol"]
_lin = MEDIDOS["cerca_nascente"][0]
_ss = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(_lin, axis=0), axis=1))])
_ds = np.abs(_ss - _ss[_i])
TETO["cerca_nascente"] = _sole + 3.6 + 0.45 * np.floor(np.clip(_ds - 1.6, 0, None) / 0.9 + 1e-6)
MEDIDAS["teto_porta_sol"] = {"acima_da_soleira": 3.6, "degrau": [0.45, 0.9], "meia_largura": 1.6}
# Muro entre recintos (condição G02, foto 30 com a escala do vão): o troço sobre a porta é um patamar mais alto,
# de x = -5,4 a x = +1,2 a 1032,65 m (3,75 m acima da soleira); a poente fica 0,7 m mais baixo (1031,95) e a
# nascente 0,25 m (1032,4, só como teto: daí para nascente o pano desce aos patamares medidos no MDS).
PISO = {}
_xm = MEDIDOS["muro_recintos"][0][:, 0]
_sol_r = PONTOS_PORTA["porta_recintos"][4]
# Ponto de controlo da volta 1, item 1 (foto 30 com a câmara afinada da V04, que vê de x = -9,5 a x = +9,2 no muro):
# o patamar alto vai até c. 85 % da largura visível (x = +6,4) e daí há um só degrau pequeno (0,25 m) até à margem
# da foto (x = +9,3); só a nascente disso o pano desce aos patamares do MDS.
_sobre = (_xm >= -5.4) & (_xm <= 6.4)
_degrau = (_xm > 6.4) & (_xm <= 9.3)
TETO["muro_recintos"] = np.where(_xm < -5.4, _sol_r + 3.05, np.where(_sobre, _sol_r + 3.75, _sol_r + 3.5))
PISO["muro_recintos"] = np.where(_sobre, _sol_r + 3.75, np.where(_degrau, _sol_r + 3.5, -1e3))
MEDIDAS["patamares_muro_recintos"] = {"sobre_a_porta": [-5.4, 6.4, round(float(_sol_r + 3.75 + ZREF), 2)],
                                      "degrau_nascente": [6.4, 9.3, round(float(_sol_r + 3.5 + ZREF), 2)],
                                      "poente": round(float(_sol_r + 3.05 + ZREF), 2), "nascente_max": round(float(_sol_r + 3.5 + ZREF), 2)}


def abrir_portas(X, Y, Z):
    """Corredor diante de cada porta, dos dois lados do pano: patamar à cota da soleira e depois rampa até ao
    terreno; os lados descem em talude. Só rebaixa (a rocha e o chão que tapavam os vãos saem do caminho)."""
    Z = Z.copy()
    for pid, (i, p, t, n_, sole) in PONTOS_PORTA.items():
        d_ = PORTAS[pid]
        esp = MEDIDOS[d_["pano"]][1]
        S = (X - p[0]) * t[0] + (Y - p[1]) * t[1]
        D = (X - p[0]) * n_[0] + (Y - p[1]) * n_[1]
        pat = np.where(D > 0, esp / 2 + d_["fora"], esp / 2 + d_["dentro"])
        alem = np.maximum(np.abs(D) - pat, 0.0)
        lado = np.maximum(np.abs(S) - d_["corredor"] / 2, 0.0)
        sel = (lado < 1.5) & (alem < 15.0)
        lim = sole - 0.03 + d_["rampa"] * alem + 2.0 * lado
        Z[sel] = np.minimum(Z[sel], lim[sel])
    return Z


def cortar_vaos(lin, vals, cortes):
    """Troços da linha entre os vãos: cortes são intervalos (de, até) em metros ao longo da linha; cada troço
    acaba exatamente na ombreira, com os valores interpolados."""
    ss = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lin, axis=0), axis=1))])

    def em(s_):
        return [np.array([np.interp(s_, ss, lin[:, 0]), np.interp(s_, ss, lin[:, 1])])] + [np.interp(s_, ss, v) for v in vals]
    limites = [0.0] + [x for c in sorted(cortes) for x in c] + [ss[-1]]
    trocos = []
    for a, b in zip(limites[0::2], limites[1::2]):
        pts = [em(a)] + [[lin[k]] + [v[k] for v in vals] for k in range(len(lin)) if a + 0.05 < ss[k] < b - 0.05] + [em(b)]
        trocos.append([np.array([q[j] for q in pts]) for j in range(len(vals) + 1)])
    return trocos


print("reduto…")
# Reduto: na ponta sul, uma cinta de muralha de 1,5 m em volta de um penedo (fotografia aérea; no MDT o
# miolo é uma lomba de rocha que sobe de 1019,5 m a poente a 1021,4 m a nascente). Por fora as faces
# descem ao pé medido, até 10 m; por dentro a cinta sobe 0,7 m acima do penedo e o miolo é o próprio
# terreno, com a rocha e o mato que lá estão.
# Revisão do perito (P1-5): no real é um penedo enorme com a muralha encostada só às faces sul e poente, até à
# altura do topo da rocha (±0,3 m), sem parapeito; a rocha fica à vista no miolo e a nascente, e não há muro do
# lado da cerca. Aqui fica só esse L (de noroeste a sueste, pelo canto sudoeste).
ESP_R = 1.5
b = REDUTO if area(REDUTO) > 0 else REDUTO[::-1]
_lr = desvio(b, ESP_R / 2, True)
anel_r = densificar(np.array([_lr[3], _lr[0], _lr[1]]), 1.0)
fora_r = np.min([cota(*desvio(anel_r, -(ESP_R / 2 + d)).T) for d in (0.8, 1.5)], axis=0)
dentro_r = np.max([cota(*desvio(anel_r, ESP_R / 2 + d).T) for d in (0.5, 1.0)], axis=0)
topo_mds = np.array([medir(centro=q, raio=0.8, q=90, sem_veg=False) for q in anel_r])
topo_rr = np.clip(np.nan_to_num(topo_mds, nan=-1e9), dentro_r - 0.3, dentro_r + 0.3)
topo_rr = mediana_movel(topo_rr, 3)
MEDIDOS["reduto"] = (anel_r, ESP_R, topo_rr, fora_r, dentro_r)
LINHAS_UV.extend((shapely.LineString(v_[0]), v_[1] / 2 + 0.6) for v_ in MEDIDOS.values())
m = Malha()
parede(m, anel_r, ESP_R, topo_rr, fora_r, dentro_r, mat=0, mat_topo=1, escalonar=False)
# cunhais de silhares maiores nas esquinas de fora (sudoeste, e as pontas a sueste e a noroeste)
for k in (0, 1, 3):
    c_ = b[k]
    u_ = unit(b[(k + 1) % 4] - b[k])
    z_top = float(topo_rr[int(np.argmin(np.hypot(*(anel_r - c_).T)))])
    z_pe = float(cota(*(c_ + (c_ - b.mean(0)) * 0.08))) - 1.0
    zs = np.arange(z_pe, z_top - 0.3, 0.55)
    for j, z_ in enumerate(zs):
        uu = u_ if j % 2 == 0 else np.array([-u_[1], u_[0]])
        m.caixa(c_ + uu * 0.45 - (b.mean(0) - c_) / np.linalg.norm(b.mean(0) - c_) * 0.02, uu, 0.95, 0.06,
                z_ + 0.02, min(z_ + 0.53, z_top), 2)
m.objeto("Reduto", "reduto", ["pedra", "coroamento", "cantaria"], GRUPOS["Reduto"])
pe_min = float(np.min(fora_r))
topo_r = float(np.max(topo_rr))
chao_in = float(np.median(cota(*densificar(np.array([P(-3.0, -66.0), P(-2.0, -62.0)]), 0.5).T)))
MEDIDAS["reduto"] = {"topo": topo_r + ZREF, "planta": [float(np.linalg.norm(b[1] - b[0])), float(np.linalg.norm(b[2] - b[1]))],
                     "pe_exterior": pe_min + ZREF, "altura_exterior_max": topo_r - pe_min,
                     "miolo": [float(dentro_r.min() + ZREF), float(dentro_r.max() + ZREF)],
                     "acima_do_recinto": topo_r - chao_in}

print("terreno e afloramentos…")
ZTER = construir_terreno()
_XT = np.linspace(-RAIO, RAIO, ZTER.shape[0])


def cota_t(x, y):
    """Cota do terreno da maqueta (o MDT já rebaixado junto às muralhas), por interpolação bilinear."""
    p_ = _XT[1] - _XT[0]
    c = np.clip((np.asarray(x, float) + RAIO) / p_, 0, len(_XT) - 1.001)
    r = np.clip((np.asarray(y, float) + RAIO) / p_, 0, len(_XT) - 1.001)
    c0, r0 = np.floor(c).astype(int), np.floor(r).astype(int)
    fc, fr = c - c0, r - r0
    return (ZTER[r0, c0] * (1 - fc) * (1 - fr) + ZTER[r0, c0 + 1] * fc * (1 - fr)
            + ZTER[r0 + 1, c0] * (1 - fc) * fr + ZTER[r0 + 1, c0 + 1] * fc * fr)


def chao_sob(x, y, raio):
    """Cota mais baixa do terreno debaixo de uma copa (centro e anel a 70 % do raio): nas encostas a pique
    a copa assenta no lado de baixo e não fica a flutuar (auditoria de novembro de 2026)."""
    a_ = np.linspace(0, 2 * math.pi, 9)[:-1]
    xs_ = np.r_[x, x + 0.7 * raio * np.cos(a_)]
    ys_ = np.r_[y, y + 0.7 * raio * np.sin(a_)]
    return float(cota_t(xs_, ys_).min())

def pedras_de_bordo(segmentos, nome, larg=(0.28, 0.45), comp=(0.30, 0.70), alt=(0.10, 0.20)):
    """Ponto de controlo, item 2 (foto 23): pedras soltas e irregulares dos dois lados do caminho de ronda, com o
    saibro ao meio (o caminho livre fica com c. 1,2–1,4 m). Na foto são blocos arredondados, baixos e quase
    encostados uns aos outros, de alturas desiguais: lidos de longe fazem uma orla corrida, nunca dentes. Cada pedra
    é um bolo de 8 lados (planta oval torta) com a parte de cima mais estreita e arredondada; sem parapeito (G03).
    Sorteio próprio, para não mudar o das árvores.
    Volta 2 (revisão 1, item 4, G03; X12 contra a foto 23): eram cubos arredondados, iguais e afastados. Agora são
    lajes baixas (0,10–0,20 m) de 0,3–0,7 m, de planta quase retangular (superelipse) com os cantos tortos (±18 %),
    um pouco rodadas (±10°), cara de cima chata e inclinada, folga de 0–4 cm entre pedras."""
    r_ = np.random.default_rng(77)
    mb = Malha()
    n_p = 0
    k_ = 8
    ang = np.linspace(0, 2 * np.pi, k_, endpoint=False)
    for e0, e1, i0, i1, a0, a1 in segmentos:
        for p0, p1, q0, q1 in ((e0, e1, i0, i1), (i1, i0, e1, e0)):  # bordo de fora e bordo de dentro
            L_ = float(np.linalg.norm(p1 - p0))
            if L_ < 0.3:
                continue
            u_ = (p1 - p0) / L_
            w_ = unit(((q0 + q1) / 2) - ((p0 + p1) / 2))  # para o meio do caminho
            s0 = r_.uniform(0, 0.1)
            while s0 < L_ - 0.2:
                c_ = min(r_.uniform(*comp), L_ - s0)
                lg = r_.uniform(*larg)
                h_ = r_.uniform(*alt)
                z_ = a0 + (a1 - a0) * (s0 + c_ / 2) / L_
                cen = p0 + u_ * (s0 + c_ / 2) + w_ * (0.02 + lg / 2 + r_.normal(0, 0.015))
                raio_ = (np.abs(np.cos(ang)) ** 4 + np.abs(np.sin(ang)) ** 4) ** -0.25 * (1.0 + r_.normal(0, 0.09, k_).clip(-0.18, 0.18))
                rot_ = r_.normal(0, 0.09)
                ur_ = u_ * np.cos(rot_) + w_ * np.sin(rot_)
                wr_ = w_ * np.cos(rot_) - u_ * np.sin(rot_)
                anel = lambda f, z: [(*(cen + ur_ * np.cos(t) * c_ / 2 * f * rr / 1.12 + wr_ * np.sin(t) * lg / 2 * f * rr / 1.12), z)
                                     for t, rr in zip(ang, raio_)]
                inc_ = r_.normal(0, 0.03, 2)
                z_top = z_ + h_ + inc_[0] * np.cos(ang) + inc_[1] * np.sin(ang) + r_.normal(0, 0.012, k_)
                anel0 = anel(1.0, z_ - 0.06)
                anel1 = [(x, y, z_ + 0.75 * (zt - z_)) for (x, y, _), zt in zip(anel(1.0, 0), z_top)]
                anel2 = [(x, y, zt) for (x, y, _), zt in zip(anel(0.92, 0), z_top)]
                for A, B in ((anel0, anel1), (anel1, anel2)):
                    for i in range(k_):
                        j = (i + 1) % k_
                        mb.face([A[i], A[j], B[j], B[i]], 0)
                topo_c = (*cen, float(np.mean(z_top)))  # cara de cima quase chata, de lado as arestas boleadas
                for i in range(k_):
                    mb.face([anel2[i], anel2[(i + 1) % k_], topo_c], 0)
                n_p += 1
                s0 += c_ + r_.uniform(0.0, 0.04)
    mb.objeto(nome.title() + "_Bordos", "cerca", ["pedras_bordo"], GRUPOS["Cerca"], uv=4.0, liso=True)
    MEDIDAS["pedras_de_bordo"] = {"pecas": n_p, "altura": list(alt)}


print("muralhas…")
TOPO_VAO = {}  # cota do coroamento por cima de cada vão (a mais baixa das duas pontas que lá chegam)
for s_, d_ in PANOS.items():
    lin, esp, topo, fora, dentro_ = MEDIDOS[s_]
    m = Malha()
    ss = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lin, axis=0), axis=1))])
    vaos = [(pid, ss[PONTOS_PORTA[pid][0]], PORTAS[pid]["largura"] / 2) for pid in PORTAS if PORTAS[pid]["pano"] == s_]
    vaos.sort(key=lambda v: v[1])
    cortes = [(c - h, c + h) for _, c, h in vaos]
    # onde o penedo chega ao topo do pano (3 vértices seguidos ou mais, longe das portas), o muro interrompe-se
    pen = PENEDO.get(s_, np.zeros(len(lin), bool)).copy()
    for _, c, h in vaos:
        pen &= np.abs(ss - c) > h + 2.5
    lab, nlab = ndi.label(pen)
    n_pen = 0
    for k in range(1, nlab + 1):
        ii = np.nonzero(lab == k)[0]
        if len(ii) >= 3 and ii[0] > 0 and ii[-1] < len(lin) - 1:
            cortes.append((ss[ii[0]], ss[ii[-1]]))
            n_pen += 1
    if s_ in ASSENTES:
        MEDIDAS[s_]["interrupcoes_penedo"] = n_pen
    teto = TETO.get(s_, np.full(len(lin), 1e3))
    piso = PISO.get(s_, np.full(len(lin), -1e3))
    trocos = cortar_vaos(lin, [topo, fora, dentro_, teto, piso], cortes)
    # os troços baixos entre os penedos acompanham o chão; os panos altos sobem em patamares
    ln_ = shapely.LineString(lin)
    pontas = []
    longos = s_ == "cerca_nascente"
    bordos = [] if longos else None
    for tr in trocos:
        a_ = parede(m, tr[0], esp, tr[1], tr[2], tr[3], mat=0, mat_topo=1, escalonar=not d_.get("baixo", False), teto=tr[4], piso=tr[5],
                    longos=longos, bordos=bordos)[2]
        s_a, s_b = (ln_.project(shapely.Point(*tr[0][q])) for q in (0, -1))
        pontas.append((s_a, s_b, float(a_[0]), float(a_[-1])))
    for pid, c, h in vaos:
        antes = min(pontas, key=lambda q: abs(q[1] - (c - h)))
        depois = min(pontas, key=lambda q: abs(q[0] - (c + h)))
        TOPO_VAO[pid] = min(antes[3], depois[2])
    grupo = GRUPOS["Castelo"] if d_["elemento"] == "castelo" else GRUPOS["Cerca"]
    m.objeto(s_.title(), d_["elemento"], ["pedra", "adarve" if longos else "coroamento"], grupo, uv=UV_PEDRA)
    if longos:
        pedras_de_bordo(bordos, s_)

# Refazer 1.0 (bug de estrutura; fotografias aéreas 03 e 73): entre a ponta do reduto e o início do pano nascente
# ficava uma fresta vertical aberta de cima a baixo; agora um troço de muro liga as duas pontas, à cota da mais baixa.
_ra, _er, _tr, _fr = MEDIDOS["reduto"][0], MEDIDOS["reduto"][1], MEDIDOS["reduto"][2], MEDIDOS["reduto"][3]
_pl, _ep, _tp, _fp = MEDIDOS["cerca_nascente"][0], MEDIDOS["cerca_nascente"][1], MEDIDOS["cerca_nascente"][2], MEDIDOS["cerca_nascente"][3]
_q = [desvio(_ra, -_er / 2)[-1], desvio(_pl, -_ep / 2)[0], desvio(_pl, _ep / 2)[0], desvio(_ra, _er / 2)[-1]]
_q = _q if area(np.array(_q)) > 0 else _q[::-1]
m = Malha()
_z1 = float(min(_tr[-1], _tp[0]))
m.prisma(_q, float(min(_fr[-1], _fp[0])) - 1.5, _z1, 0, topo=False)
m.face([(*c_, _z1) for c_ in _q], 1)
m.objeto("Cerca_Juncao_Reduto", "cerca", ["pedra", "coroamento"], GRUPOS["Cerca"])
MEDIDAS["juncao_reduto"] = {"largura": round(float(np.linalg.norm(_q[0] - _q[1])), 2), "topo": round(_z1 + ZREF, 2)}

print("portas…")


def contorno(tipo, w, zs, k=12, extra=0.0):
    """Intradorso de um vão no plano da face (s, z), do arranque esquerdo (s = -w/2) ao direito, em k troços:
    arco quebrado (dois arcos de raio igual ao vão, centrados nos arranques opostos), pleno, ou verga reta."""
    h = w / 2
    out = []
    for j in range(k + 1):
        t_ = j / k
        if tipo == "quebrado":
            r = w + extra
            am = math.acos(h / r)
            a_ = am * (t_ / 0.5) if t_ <= 0.5 else am * ((1 - t_) / 0.5)
            out.append((h - r * math.cos(a_), zs + r * math.sin(a_)) if t_ <= 0.5 else (-h + r * math.cos(a_), zs + r * math.sin(a_)))
        elif tipo == "pleno":
            a_ = math.pi * (1 - t_)
            out.append(((h + extra) * math.cos(a_), zs + (h + extra) * math.sin(a_)))
        else:
            out.append((-h + w * t_, zs))
    return out


def folhas(m, p, t, n_, esp, w, sole, zs, tipo, abertura, mat_m, mat_f):
    """Duas folhas de tábuas (6 cm) com quatro ferragens, nas ombreiras junto à face de dentro do vão, com o
    contorno do arco dessa face; abertura em graus (0 = fechadas), sempre para dentro."""
    d_h = -esp / 2 + 0.12
    topo_ = contorno(tipo, w, zs, 16)
    for sg in (-1, 1):
        # contorno da folha em (x a partir da dobradiça, z): do pé da dobradiça ao eixo, pelo arco
        arco_ = [(w / 2 - sg * s_, z) for s_, z in topo_ if sg * s_ >= -1e-6]
        cont = [(0.0, sole + 0.03), (w / 2 - 0.01, sole + 0.03)] + sorted(arco_, key=lambda q: -q[0])
        cont = [(min(x, w / 2 - 0.01), z - 0.02) if i > 1 else (x, z) for i, (x, z) in enumerate(cont)]
        th = math.radians(abertura)
        dobr = p + t * sg * (w / 2) + n_ * d_h
        dir_ = -sg * t * math.cos(th) - n_ * math.sin(th)
        nrm = np.array([-dir_[1], dir_[0]])
        for e0, e1 in ((-0.03, 0.03),):
            A = [(*(dobr + dir_ * x + nrm * e0), z) for x, z in cont]
            B = [(*(dobr + dir_ * x + nrm * e1), z) for x, z in cont]
            m.face(A, mat_m)
            m.face(B[::-1], mat_m)
            for i in range(len(cont)):
                j = (i + 1) % len(cont)
                m.face([A[i], A[j], B[j], B[i]], mat_m)
        for f_ in np.linspace(0.12, 0.85, 4):
            z_ = sole + (zs - sole) * f_ * 1.15
            m.caixa(dobr + dir_ * (w / 4), dir_, w / 2 * 0.86, 0.11, z_, z_ + 0.07, mat_f)  # 2,5 cm fora da tábua (técnico: piscava a 1 cm)


for pid, d_ in PORTAS.items():
    m = Malha()
    pano = d_["pano"]
    lin, esp, topo, fora, dentro_ = MEDIDOS[pano]
    i, p, t, n_, sole = PONTOS_PORTA[pid]
    w, zn = d_["largura"], d_["nascenca"]
    zs = sole + zn
    tipo_f, tipo_d = d_["arco"], d_.get("arco_dentro", d_["arco"])
    z_top = TOPO_VAO[pid]
    Q = lambda s_, d, z: (*(p + t * s_ + n_ * d), z)
    e = esp / 2
    # por cima do vão: a alvenaria entre as duas pontas do pano, com o intradorso do arco de face a face
    cf, cd = contorno(tipo_f, w, zs), contorno(tipo_d, w, zs)
    topo_arco = max(z for _, z in cf + cd)
    z_top = max(z_top, topo_arco + 0.5)
    # volta 1 completa (G16): o tímpano entra 1,5 cm em cada pano e fica 3 mm à frente, para não ficar uma fresta de
    # milímetros (lia-se como costura vertical escura no recorte de V04)
    dl, ef = 0.015, e + 0.003
    m.face([Q(-w / 2 - dl, ef, cf[0][1])] + [Q(s_, ef, z) for s_, z in cf] + [Q(w / 2 + dl, ef, cf[-1][1]), Q(w / 2 + dl, ef, z_top), Q(-w / 2 - dl, ef, z_top)], 0)
    m.face([Q(-w / 2 - dl, -ef, cd[0][1])] + [Q(s_, -ef, z) for s_, z in cd] + [Q(w / 2 + dl, -ef, cd[-1][1]), Q(w / 2 + dl, -ef, z_top), Q(-w / 2 - dl, -ef, z_top)], 0)
    for j in range(len(cf) - 1):
        m.face([Q(*cf[j][:1], e, cf[j][1]), Q(*cf[j + 1][:1], e, cf[j + 1][1]), Q(*cd[j + 1][:1], -e, cd[j + 1][1]), Q(*cd[j][:1], -e, cd[j][1])], 0)
    m.face([Q(-w / 2, e, z_top), Q(w / 2, e, z_top), Q(w / 2, -e, z_top), Q(-w / 2, -e, z_top)], 1)
    for sg in (-1, 1):
        m.face([Q(sg * w / 2, e, zs), Q(sg * w / 2, -e, zs), Q(sg * w / 2, -e, z_top), Q(sg * w / 2, e, z_top)], 0)
    # chão de saibro no vão, com meio metro para cada lado
    q = [p + t * (-w / 2) + n_ * (e + 0.5), p + t * (w / 2) + n_ * (e + 0.5), p + t * (w / 2) - n_ * (e + 0.5), p + t * (-w / 2) - n_ * (e + 0.5)]
    m.prisma(q if area(np.array(q)) > 0 else q[::-1], sole - 0.5, sole + 0.02, 3)
    # molduras: aduelas grandes da pedra do pano, metidas nas fiadas (sem impostas); verga reta inteiriça
    for sg, tipo in ((1, tipo_f), (-1, tipo_d)):
        c_ = p + sg * n_ * e
        if tipo == "reto":
            vao_reto(m, c_, t, sg * n_, w, sole, zn, 2, 2, escuro=False)
        else:
            aduelas(m, c_, t, sg * n_, w, sole, zn, 2, quebrado=tipo == "quebrado", esp=0.6, saliencia=0.03,
                    k=d_.get("aduelas", 11) if sg == 1 or tipo_d == tipo_f else 7)
            if pid == "porta_recintos" and sg == 1:
                # Volta 2 (revisão 1, item 8, L05; foto 30, V04): na face S o aparelho por cima das aduelas corre em
                # fiadas que acompanham o arco; aqui, uma fiada de 15 pedras em arco (0,42 m) logo acima delas, da
                # cor do pano (material fiada_arco) e menos saliente (2 cm), sem mexer nas 11 aduelas aprovadas
                aduelas(m, c_, t, n_, w, sole, zn, 6, esp=0.42, saliencia=0.02, k=15, r0=0.62)
    if d_.get("misulas"):
        # duas mísulas grossas no topo do pano, juntas e quase por cima do arco, saindo c. 0,5 m (SIPA, fotos)
        z_m = max(zs + w / 2 + 0.6, z_top - 0.75)
        for lado in (-1, 1):
            c_ = p + n_ * (e + 0.25) + t * lado * 0.65
            m.caixa(c_, t, 0.4, 0.5, z_m, z_m + 0.32, 0)
            m.caixa(c_ - n_ * 0.08, t, 0.4, 0.34, z_m - 0.25, z_m, 0)
    if "folhas" in d_:
        _, abertura = d_["folhas"]
        folhas(m, p, t, n_, esp, w, sole, zs, tipo_d, abertura, 4, 5)
    MEDIDAS[pid] = {"soleira": sole + ZREF, "topo_muralha": float(z_top + ZREF),
                    "acima_da_soleira": float(z_top - sole), "vao": w, "fecho": float(topo_arco - sole),
                    "atravessa": float(esp), "centro": [float(p[0]), float(p[1])], "tangente": [float(t[0]), float(t[1])],
                    "normal_fora": [float(n_[0]), float(n_[1])]}
    mats_ = ["pedra", "coroamento", "cantaria", "trilho", "madeira_" + pid if "folhas" in d_ else "ferro", "ferro", "fiada_arco"]
    m.objeto(pid.title(), pid, mats_, GRUPOS["Portas"])  # um objeto por porta (placa e clique)

print("passadiço da Porta do Sol…")
# Refazer 1.0 (condições G06 e L06; fotografias 21, 22, 39, 41, 51 e 79): diante da Porta do Sol, por fora, um
# passadiço de lajes de c. 1,6 m de largura encostado ao pé do pano, que desce para sul em lanços de 1 m (c. 12 cm
# cada), com um muro de suporte de pedra do lado de fora, c. 0,8 m acima das lajes, até encontrar o terreno.
i, p, t, n_, sole = PONTOS_PORTA["porta_sol"]
lin, esp = MEDIDOS["cerca_nascente"][:2]
ss = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lin, axis=0), axis=1))])


def no_eixo(s_):
    return np.array([np.interp(s_, ss, lin[:, 0]), np.interp(s_, ss, lin[:, 1])])


m = Malha()
LARG_P, ESP_MS, ALT_MS, DECL_P = 1.6, 0.5, 0.8, 0.12
e = esp / 2 + 0.01
s_ = ss[i] + 0.8
lancos = 0
while lancos < 18:
    pa, pb = no_eixo(s_), no_eixo(s_ - 1.0)
    T = unit(pa - pb)
    nn = np.array([T[1], -T[0]])  # para fora (à direita do pano, que corre de sul para norte)
    z_l = sole - DECL_P * max(0.0, ss[i] - s_)
    # diante do vão o muro de suporte abre-se para a escada que desce ao terreno (reparo do Tiago, 17 dez.)
    abre = abs(s_ - 0.5 - ss[i]) < 1.3
    for d0, d1, z1 in ((e, e + LARG_P, z_l),) + (() if abre else ((e + LARG_P, e + LARG_P + ESP_MS, z_l + ALT_MS),)):
        q = [pb + nn * d0, pa + nn * d0, pa + nn * d1, pb + nn * d1]
        q = q if area(np.array(q)) > 0 else q[::-1]
        z0 = float(min(cota_t(*np.array(q).T))) - 1.0
        m.prisma(q, z0, z1, 0, topo=False)
        m.face([(*c_, z1) for c_ in q], 1)
    chao_ = float(np.min(cota_t(*np.array([pb + nn * e, pb + nn * (e + LARG_P)]).T)))
    lancos += 1
    s_ -= 1.0
    if z_l - chao_ < 0.3 and lancos > 3:
        break
MEDIDAS["passadico_sol"] = {"lancos": lancos, "largura": LARG_P, "desce": round(DECL_P * (lancos - 1), 2),
                            "muro_de_suporte": ALT_MS}
ob_ = m.objeto("Passadico_Sol", "porta_sol", ["pedra", "coroamento"], GRUPOS["Portas"])

# Reparo do Tiago (17 dez. 2026): "a porta de saída não tem ligação ao chão". A soleira da Porta do Sol ficava em
# cima do passadiço, com o penedo e o terreno 2 a 3 m abaixo e o muro de suporte a fechar a frente. Escada de lajes de
# granito, a direito para fora do vão (como o carreiro da foto 41), de 1,3 m de largura, degraus de 0,18 × 0,34 m,
# da beira do passadiço até ao terreno; cada degrau assenta num maciço que desce ao chão.
m = Malha()
d_ini = e + LARG_P
w2 = 0.65
z_d = sole
n_esc = 0
for k in range(24):
    c0 = p + n_ * (d_ini + 0.34 * k)
    c1 = c0 + n_ * 0.34
    q = [c0 - t * w2, c1 - t * w2, c1 + t * w2, c0 + t * w2]
    q = q if area(np.array(q)) > 0 else q[::-1]
    chao_k = float(cota_t(*(c1)))  # chão ao meio da frente do degrau (o penedo a norte fica de lado)
    if z_d - 0.18 <= chao_k:
        break
    z_d -= 0.18
    z0 = float(np.min(cota_t(*np.array(q).T))) - 0.6
    m.prisma(q, z0, z_d, 0)
    n_esc += 1
MEDIDAS["escada_sol"] = {"degraus": n_esc, "desce": round(0.18 * n_esc, 2), "largura": 2 * w2}
if n_esc:
    m.objeto("Escada_Sol", "porta_sol", ["coroamento"], GRUPOS["Portas"])

print("escada da porta norte…")
# Escada metálica com guarda que sobe ao portal norte (SIPA: o acesso pela porta norte "acaba numa escada
# metálica com guarda"). Lanço reto, perpendicular ao pano, da soleira até onde o MDT desce 2,5 m ou mais;
# degraus de 0,2 m; largura, perfis e guardas estimados.


def viga(m, a, b, larg, alt, t, mat):
    """Perfil de secção retangular entre dois pontos 3D (a face de cima passa por a e b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    o = np.array([t[0], t[1], 0.0]) * larg / 2
    h = np.array([0, 0, alt])
    q = [a - o, b - o, b + o, a + o]
    m.face([tuple(x) for x in q][::-1], mat)
    m.face([tuple(x - h) for x in q], mat)
    for k in range(4):
        x0, x1 = q[k], q[(k + 1) % 4]
        m.face([tuple(x0), tuple(x0 - h), tuple(x1 - h), tuple(x1)], mat)


i, p, t, n_, sole = PONTOS_PORTA["porta_traicao"]
esp_n = MEDIDOS["castelo_norte"][1]
ini = p + n_ * (esp_n / 2)
# patamar de chapa xadrez galvanizada diante da soleira, 1,2 × 1,0 m, e a escada a partir dele (revisão do perito,
# 16 nov.; Flickr/Commons 50550627277)
pat0, ini = ini, ini + n_ * 1.0
L = 6.0
for d in np.arange(0.5, 7.0, 0.25):
    if cota(*(ini + n_ * d)) <= sole - 2.5:
        L = float(d)
        break
fundo_e = float(cota(*(ini + n_ * L)))
ndeg = max(3, int(math.ceil((sole - fundo_e) / 0.2)))
passo_e, esp_e = L / ndeg, (sole - fundo_e) / ndeg
m = Malha()
LARG_E = 1.1
for k in range(ndeg):
    z_ = sole - (k + 1) * esp_e
    m.caixa(ini + n_ * passo_e * (k + 0.5), t, LARG_E, passo_e * 0.92, z_ - 0.04, z_, 0)
for sg in (-1, 1):
    lado = t * sg * (LARG_E / 2 + 0.04)
    a3 = np.array([*(ini + lado), sole])
    b3 = np.array([*(ini + n_ * L + lado), fundo_e])
    viga(m, a3, b3, 0.06, 0.25, t, 0)  # banzo
    viga(m, a3 + [0, 0, 1.0], b3 + [0, 0, 1.0], 0.05, 0.05, t, 0)  # corrimão
    viga(m, a3 + [0, 0, 0.5], b3 + [0, 0, 0.5], 0.03, 0.03, t, 0)  # travessa
    for f_ in np.linspace(0, 1, max(2, int(L / 1.2) + 1)):
        c_ = ini + n_ * L * f_ + lado
        z_ = sole + (fundo_e - sole) * f_
        m.caixa(c_, t, 0.05, 0.05, z_ - 0.2, z_ + 1.0, 0)  # prumos
m.caixa(pat0 + n_ * 0.5, t, 1.2, 1.0, sole - 0.05, sole, 1)
for sg in (-1, 1):
    lado = t * sg * (LARG_E / 2 + 0.04)
    for z_ in (0.5, 1.0):
        viga(m, np.array([*(pat0 + n_ * 0.1 + lado), sole + z_]), np.array([*(ini + lado), sole + z_]), 0.04, 0.04, t, 0)
    m.caixa(pat0 + n_ * 0.1 + lado, t, 0.05, 0.05, sole - 0.2, sole + 1.0, 0)
    m.caixa(pat0 + n_ * 1.0 + lado, t, 0.06, 0.06, min(float(cota(*(pat0 + n_ * 1.0))) - 0.2, sole - 0.3), sole, 0)  # pés do patamar
m.objeto("Escada_Norte", "escada_norte", ["ferro_ferrugem", "chapa_xadrez"], GRUPOS["Portas"], uv=None)
MEDIDAS["escada_norte"] = {"lanco": L, "desnivel": sole - fundo_e, "degraus": ndeg}

print("vestígios da capela e marco geodésico…")
# Construção quadrangular junto ao muro norte da cerca (SIPA): só as primeiras fiadas, com a entrada a
# norte. Planta e altura das paredes medidas no MDS; espessura de 1 m.
m = Malha()
b = CAPELA if area(CAPELA) > 0 else CAPELA[::-1]
anel_c = densificar(desvio(b, 0.5, True), 0.5, True)
topo_c = float(np.nanpercentile([medir(centro=q, raio=0.8, q=90, sem_veg=False) for q in anel_c], 50))
chao_c = float(np.median(cota(*densificar(desvio(b, -1.0, True), 1.0, True).T)))
topo_c = min(max(topo_c, chao_c + 0.6), chao_c + 1.8)
ESP_C = 1.0
inn_c = desvio(b, ESP_C, True)
xs_porta = (9.2, 10.2)  # vão a norte, onde o MDS mostra o corte na parede
for k in range(4):
    a, c, ia, ic = b[k], b[(k + 1) % 4], inn_c[k], inn_c[(k + 1) % 4]
    if k == 2:  # parede norte (de nascente para poente): corta-se o vão da entrada
        for x0_, x1_ in ((max(a[0], c[0]), xs_porta[1]), (xs_porta[0], min(a[0], c[0]))):
            sa = (a[0] - x0_) / (a[0] - c[0])
            sc = (a[0] - x1_) / (a[0] - c[0])
            q = [a + (c - a) * sa, a + (c - a) * sc, ia + (ic - ia) * sc, ia + (ic - ia) * sa]
            m.prisma(q, chao_c - 0.6, topo_c, 0)
    else:
        m.prisma([a, c, ic, ia], chao_c - 0.6, topo_c, 0)
m.objeto("Capela", "capela", ["pedra"], GRUPOS["Vestigios"])
MEDIDAS["capela"] = {"planta": [float(np.linalg.norm(b[1] - b[0])), float(np.linalg.norm(b[2] - b[1]))],
                     "topo_paredes": topo_c + ZREF, "altura": topo_c - chao_c}
# Marco geodésico: pilar cilíndrico branco sobre base quadrada, no topo do penedo mais alto (o MDS tem
# ali um pico estreito com 2 m). Proporções do modelo corrente dos vértices geodésicos.
m = Malha()
z0_m = float(cota(*MARCO))
z1_m = float(np.max(celulas(centro=MARCO, raio=0.8, sem_veg=False)))
h_m = max(z1_m - z0_m, 1.5)
m.caixa(MARCO, np.array([1.0, 0.0]), 1.1, 1.1, z0_m - 0.4, z0_m + 0.35, 0)
m.prisma([MARCO + 0.32 * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)],
         z0_m + 0.35, z0_m + h_m - 0.12, 0)
m.prisma([MARCO + 0.38 * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, 2 * math.pi, 16, endpoint=False)],
         z0_m + h_m - 0.12, z0_m + h_m, 0)
m.objeto("Marco_Geodesico", "marco_geodesico", ["cal"], GRUPOS["Vestigios"], uv=None)
MEDIDAS["marco_geodesico"] = {"chao": z0_m + ZREF, "topo": z1_m + ZREF, "altura": h_m}

print("penedo do muro entre recintos e muros de pedra seca…")
# Volta 2 (revisão 1, item 6, L07; foto 30 com a câmara da V04): à esquerda da porta, ao pé da face S do muro entre
# recintos, um penedo arredondado de c. 3 × 2 m com o muro a assentar nele. A revisão punha-o em x −17 a −12, mas a V04
# só vê o muro de x −9,5 a +9,2: o penedo da foto, projetado no plano da face S (y = 20,65), vai de x −8,6 a −5,6, com
# o topo a 1030,6 (a revisão dava 1030,5). Bolo de granito com ruído, enterrado 0,4 m, a entrar 0,15 m no muro;
# a mesma rocha e a mesma cor dos Afloramentos (M02).
_pc, _pr = np.array([-7.1, 19.7]), np.array([1.55, 1.1, 1.0])
_pz = 30.6 + 1000.0 - ZREF - _pr[2]
_nu, _nv = 28, 14
_th = np.linspace(0, 2 * np.pi, _nu, endpoint=False)
_ph = np.linspace(0.08, np.pi - 0.08, _nv)
_T, _P = np.meshgrid(_th, _ph)
_d = np.stack([np.cos(_T) * np.sin(_P), np.sin(_T) * np.sin(_P), np.cos(_P)], -1).reshape(-1, 3)
_d = np.vstack([[0, 0, 1], _d, [0, 0, -1]])
_q = _d * _pr
_rr = 1 + 0.16 * (fbm(_q[:, 0] * 1.3 + 0.7 * _q[:, 2], _q[:, 1] * 1.3 - 0.5 * _q[:, 2], 1.2, 71) - 0.5) \
    + 0.06 * (fbm(_q[:, 0] * 2.0 - _q[:, 2], _q[:, 1] * 2.0 + _q[:, 2], 0.5, 72) - 0.5)
_q = _q * _rr[:, None]
_q[:, 2] = np.where(_q[:, 2] < 0, _q[:, 2] * 1.25, _q[:, 2])  # o lado de baixo enterra-se mais
_Vp = _q + np.array([_pc[0], _pc[1], _pz])
_Fp = []
for _j in range(_nv - 1):
    for _i in range(_nu):
        _a, _b = 1 + _j * _nu + _i, 1 + _j * _nu + (_i + 1) % _nu
        _Fp.append([_a, _a + _nu, _b + _nu, _b])
for _i in range(_nu):
    _Fp.append([0, 1 + (_i + 1) % _nu, 1 + _i])
    _b0 = 1 + (_nv - 1) * _nu
    _Fp.append([len(_Vp) - 1, _b0 + _i, _b0 + (_i + 1) % _nu])
_xr, _yr, _zr = _Vp[:, 0], _Vp[:, 1], _Vp[:, 2]
_v = (0.85 + 0.26 * fbm(_xr + 0.6 * _zr, _yr - 0.5 * _zr, 9.0, 5)) * (0.94 + 0.12 * fbm(_xr - 0.4 * _zr, _yr + 0.7 * _zr, 4.0, 6))
_cv = (np.array([0.47, 0.475, 0.485]) * _v[:, None]).clip(0, 1) ** 2.2
_me = bpy.data.meshes.new("penedo_recintos")
_me.from_pydata(_Vp.tolist(), [], _Fp)
_me.update()
_bm = bmesh.new()
_bm.from_mesh(_me)
bmesh.ops.recalc_face_normals(_bm, faces=_bm.faces)
_bm.to_mesh(_me)
_bm.free()
_ca = _me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
_ca.data.foreach_set("color", np.hstack([_cv, np.ones((len(_Vp), 1))]).astype(np.float32).ravel())
_me.color_attributes.active_color = _ca
_me.shade_smooth()
_ob = novo_objeto("Penedo_Recintos", _me, "afloramentos", mat="rocha_aflora", pai=GRUPOS["Afloramentos"])
uv_mundo(_ob, 8.0, caixa=True)
MEDIDAS["penedo_recintos"] = {"centro": [float(_pc[0]), float(_pc[1])], "topo": round(float(_Vp[:, 2].max() + ZREF), 2),
                              "chao": round(float(cota_t(*_pc) + ZREF), 2)}

# Volta 2 (revisão 1, item 9, L08; foto 30 com a câmara da V04): dois troços de muro baixo de pedra seca no recinto
# sul, um de cada lado do trilho, traçados por raios da câmara da V04 pelos píxeis do pé de cada muro até ao chão da
# maqueta (à direita do trilho, de x −1,2 a +6,5, c. 7 a 8 m a S da porta; à esquerda, de x −6,5 a −3,6). Na foto são
# pedras soltas em duas fiadas tortas, com c. 0,5 m de altura (a revisão dá 0,6–1 m, mas na V04 a maqueta põe o
# muro mais perto da câmara do que a foto, por o chão ali estar mais alto, e a 0,7 m lia-se como fila de caixotes) e
# 0,45–0,55 m de largura, com falhas na fiada de cima. Cada pedra é um prisma de planta torta com a cara de cima
# inclinada (cotas por canto), nunca um cubo.
# Revisão 2 (coordenador): os muros saíam como fila de caixotes (L08 não cumprida e V04 pior); ficam fora até haver
# forma melhor. As linhas ficam para os refazer.
MUROS_SECOS_TRACADO = [[(-1.16, 10.87), (0.36, 12.06), (2.64, 15.06), (4.5, 15.65), (6.49, 16.82)],
               [(-6.5, 9.85), (-5.51, 9.73), (-4.57, 9.59), (-3.6, 10.51)]]
MUROS_SECOS = []
_r = np.random.default_rng(808)  # sorteio próprio, para não mudar o das árvores
m = Malha()
_n_ps = 0
for _lin in MUROS_SECOS:
    _lin = np.array(_lin)
    for _k in range(len(_lin) - 1):
        _p0, _p1 = _lin[_k], _lin[_k + 1]
        _L = float(np.linalg.norm(_p1 - _p0))
        _u = (_p1 - _p0) / _L
        for _fi, (_h0, _h1, _lg) in enumerate(((0.0, 0.27, (0.45, 0.55)), (0.25, 0.50, (0.32, 0.45)))):
            _s = _r.uniform(0, 0.12)
            while _s < _L - 0.1:
                _c = min(_r.uniform(0.22, 0.45), _L - _s)
                if _fi == 1 and _r.random() < 0.2:  # falhas na fiada de cima
                    _s += _c + 0.04
                    continue
                _cen = _p0 + _u * (_s + _c / 2) + np.array([-_u[1], _u[0]]) * _r.normal(0, 0.04)
                _rot = _r.normal(0, 0.15)
                _ur = np.array([_u[0] * math.cos(_rot) - _u[1] * math.sin(_rot), _u[0] * math.sin(_rot) + _u[1] * math.cos(_rot)])
                _wr = np.array([-_ur[1], _ur[0]])
                _hl, _hp = _c * 0.48, _r.uniform(*_lg) / 2
                _q = [_cen + _ur * a * _hl * _r.uniform(0.8, 1.05) + _wr * b * _hp * _r.uniform(0.8, 1.05)
                      for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                _z = float(cota_t(*_cen))
                _zt = _z + _h1 * _r.uniform(0.85, 1.1) + _r.normal(0, 0.035, 4)
                m.prisma(_q, _z + _h0 - (0.12 if _fi == 0 else 0.0), _zt, 0)
                _n_ps += 1
                _s += _c + _r.uniform(0.0, 0.04)
if _n_ps:
    m.objeto("Muros_Secos", "cerca", ["pedra_seca"], GRUPOS["Vestigios"], uv=4.0)
MEDIDAS["muros_secos"] = {"trocos": len(MUROS_SECOS), "pedras": _n_ps, "altura": [0.45, 0.55]}

print("caminhos…")
# Os trilhos de terra do OSM (acesso pela Porta do Sol, carreiros do recinto, escadaria da porta norte) são agora a
# classe "terra" do chão (chao.py), assente no terreno: já não há fitas por cima dele.
paredes = [v[0] for v in MEDIDOS.values()]  # eixos das muralhas medidas (as árvores não nascem em cima delas)
# Corrimão de ferro da subida norte (revisão do perito, 16 nov.; Flickr 50550332536 "On the way to the castle III"):
# prumos de ferro cor de ferrugem a cada 2 m, chumbados na laje, e um só corrimão a 0,95 m, ao longo do carreiro
# do OSM que chega ao pé da escada metálica, à esquerda de quem sobe, por c. 28 m.
pe_e = ini + n_ * L
cand = []
for f in F["caminhos"]:
    if f["geometria"]["type"] != "LineString" or f["classe"] not in ("path", "footway", "steps", "track"):
        continue
    pts = densificar(geom(f), 0.5)
    dd = np.hypot(*(pts - pe_e).T)
    cand.append((float(dd.min()), pts, int(np.argmin(dd))))
if cand and min(cand, key=lambda c_: c_[0])[0] < 6.0:
    _, pts, j0 = min(cand, key=lambda c_: c_[0])
    ramo = [pts[j0:], pts[:j0 + 1][::-1]]
    ramo = max(ramo, key=lambda r_: np.hypot(*(r_[min(len(r_) - 1, 20)] - pe_e)) if len(r_) > 1 else -1)
    sub = [pe_e]
    for q in ramo:
        if np.linalg.norm(q - sub[-1]) > 0.3:
            sub.append(q)
        if sum(np.linalg.norm(np.diff(np.array(sub), axis=0), axis=1)) > 28:
            break
    sub = np.array(sub)[::-1]  # a subir, para o castelo
    lado = desvio(sub, 0.8)  # à esquerda de quem sobe
    m = Malha()
    guarda(m, [(*q, float(cota(*q))) for q in lado], 0, alt=0.95, passo=2.0, r=0.02, travessas=())
    m.objeto("Corrimao_Norte", "escada_norte", ["ferro_ferrugem"], GRUPOS["Portas"], uv=None)
    MEDIDAS["corrimao_norte"] = {"comprimento": float(np.sum(np.linalg.norm(np.diff(sub, axis=0), axis=1))),
                                 "desvio_do_pe_da_escada": float(min(cand, key=lambda c_: c_[0])[0])}
else:
    print("  sem carreiro junto ao pé da escada norte: corrimão por fazer")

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


def plantar(x, y, z, raio, alt, especie, tronco=1.0):
    """Árvore com a posição, o topo e o raio de copa medidos; a forma da copa é esquemática, por espécie:
    castanheiro (copa redonda e cheia, verde-vivo, tronco cinzento grosso) ou sobreiro (copa larga e
    achatada, irregular, verde-escuro acinzentado, tronco de cortiça)."""
    b = len(mv)
    sobreiro = especie == "sobreiro"
    rt = (0.16 + 0.05 * raio) if sobreiro else (0.14 + 0.045 * raio)
    inclina = rng.normal(0, 0.25 if sobreiro else 0.1, 2)  # o sobreiro tem o tronco torto
    for k in range(6):
        a = 2 * math.pi * k / 6
        mv.append((x + rt * math.cos(a), y + rt * math.sin(a), z - 0.3))
        mv.append((x + inclina[0] + 0.7 * rt * math.cos(a), y + inclina[1] + 0.7 * rt * math.sin(a), z + tronco + alt * 0.35))
    for k in range(6):
        j = (k + 1) % 6
        mf.append([b + 2 * k, b + 2 * j, b + 2 * j + 1, b + 2 * k + 1])
    mc.extend([(0.42, 0.31, 0.22) if sobreiro else (0.36, 0.32, 0.27)] * 12)
    x, y = x + inclina[0], y + inclina[1]
    base, topo = z + tronco, z + tronco + alt
    sh = 0.88 + 0.24 * rng.random()
    if sobreiro:
        cor = tuple(np.clip(np.array((0.27, 0.33, 0.22)) * sh, 0, 1))
        irregular, n, abre, achata = 0.13, (2 if raio < 1.8 else 5), 0.52, 0.32
    else:
        cor = tuple(np.clip(np.array((0.31, 0.43, 0.17)) * sh, 0, 1))
        irregular, n, abre, achata = 0.07, (1 if raio < 1.8 else 4), 0.40, 0.40
    if n == 1:
        _lobo(x, y, base + alt / 2, raio, alt / 2, cor, base, topo, False, irregular)
        return
    # lobo principal, um pouco abaixo do topo medido, e lobos menores à volta sem passar do raio medido
    _lobo(x, y, topo - alt * 0.42, raio * (0.6 if sobreiro else 0.7), alt * 0.42, cor, base, topo, raio > 3, irregular)
    a0 = rng.random() * 2 * math.pi
    for k in range(n):
        a = a0 + 2 * math.pi * k / n + rng.normal(0, 0.3)
        d = raio * (abre + 0.08 * rng.random())
        rl = raio * (0.48 + 0.08 * rng.random())
        zl = base + alt * ((0.5 if sobreiro else 0.36) + 0.12 * rng.random())
        c2 = tuple(np.clip(np.array(cor) * (0.92 + 0.14 * rng.random()), 0, 1))
        _lobo(x + d * math.cos(a), y + d * math.sin(a), zl, rl, min(rl, alt * achata), c2, base, topo, False, irregular)


ico0, ico0f = arvore_modelo(0)
ico1, ico1f = arvore_modelo(1)
ico2, ico2f = arvore_modelo(2)
mv, mf, mc = [], [], []
evitar = [CAPELA]  # no miolo do reduto há mato (fotografia aérea)

# Copas medidas no LiDAR (lidar.py): posição, topo e raio de cada árvore; a forma é esquemática. Os panos
# aparecem por vezes na nuvem de pontos como vegetação alta: os "topos" a menos de 2,5 m de uma
# muralha não são árvores.
from mathutils import Vector  # noqa: E402
from mathutils.bvhtree import BVHTree  # noqa: E402
_ov, _of = [], []
for _ob in bpy.data.objects:
    if _ob.type != "MESH" or _ob.name in ("Terreno", "Afloramentos", "Base", "Vegetacao") or _ob.name.startswith("Chao_"):
        continue
    _b = len(_ov)
    _ov.extend([tuple(_ob.matrix_world @ v.co) for v in _ob.data.vertices])
    _of.extend([[_b + i for i in p_.vertices] for p_ in _ob.data.polygons])
OBRA = BVHTree.FromPolygons(_ov, _of) if _of else None


def folga_obra(pts):
    if OBRA is None:
        return 99.0
    d = [OBRA.find_nearest(Vector(p_))[3] for p_ in pts]
    return min([x for x in d if x is not None] or [99.0])


# Volta 1 completa (G09, L10; kit/arvores.py como em Melgaço e Lanhoso): as copas do LiDAR passam a árvores com
# tronco, ramos e folhagem recortada. Castanheiros no souto da encosta poente (copa redonda, verde médio) e sobreiros
# nas lajes e no mato aberto (copa larga e baixa, verde-acinzentado). Nenhuma dentro do recinto e nenhuma copa a
# menos de 1 m de um pano (em planta, contra o pé dos panos medidos), nada fora da peana; depois a folga 3D do kit
# (kit.cena.Obra) ainda encolhe ou tira as que tocam na obra.
from kit import arvores as _arv  # noqa: E402
from kit.cena import Obra as _Obra  # noqa: E402
from kit.materiais import MATS as _KMATS  # noqa: E402
_rec = recinto()
_pes = shapely.union_all([shapely.LineString(v[0]).buffer(v[1] / 2 + 0.3) for v in MEDIDOS.values()]
                         + [shapely.Polygon(CAPELA)])
lista = {"castanheiro": [], "sobreiro": []}
n_fora = {"recinto": 0, "perto_dos_panos": 0, "peana": 0, "degrau": 0}
for x, y, topo, _, r in ARV_LIDAR:
    if np.hypot(x, y) > RAIO - 2:
        continue
    if any(distancia(np.array([x]), np.array([y]), lin_)[0][0] < 2.5 for lin_ in paredes):
        continue
    if any(dentro(x, y, z_) for z_ in evitar) or np.hypot(x - MARCO[0], y - MARCO[1]) < 2.5:
        continue
    z = float(cota(x, y))
    h = float(topo) - ZREF - z
    if h < 2.0:
        continue
    r = float(np.clip(r, 1.0, 5.5))
    p_sob = 0.2 + 0.6 * float(np.clip(1 - amostra(COBERTO, x, y) * 1.4, 0, 1))
    especie = "sobreiro" if rng.random() < p_sob else "castanheiro"
    pt_ = shapely.Point(float(x), float(y))
    if _rec.buffer(1.0).contains(pt_):
        n_fora["recinto"] += 1
        continue
    r = min(r, _pes.distance(pt_) - 1.0, _rec.distance(pt_) - 1.0, RAIO - 0.6 - float(np.hypot(x, y)))
    if r < 1.0:
        n_fora["perto_dos_panos" if _pes.distance(pt_) < RAIO - float(np.hypot(x, y)) else "peana"] += 1
        continue
    z_ = float(chao_sob(x, y, 0.3))  # o chão da maqueta (rebaixado junto aos panos, rocha posta ao pé), o lado de baixo
    _a8 = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    _zz = cota_t(x + 0.6 * np.cos(_a8), y + 0.6 * np.sin(_a8))
    if float(np.max(_zz) - np.min(_zz)) > 2.0:  # técnico: no degrau de um penedo o tronco ficava enterrado ou no ar
        n_fora["degrau"] += 1
        continue
    h += z - z_
    if h < 2.0:
        continue
    if especie == "sobreiro":  # copa mais larga do que alta, tronco curto
        h = min(h, 2.2 * r + 1.2)
    lista[especie].append({"x": float(x), "y": float(y), "z": z_, "h": h, "raio": r, "tipo": "folhosa"})
_rec_m = _rec.buffer(0.5)
_obra = _Obra(excluir=("Terreno", "Base", "Vegetacao", "Chao_", "Afloramentos"))
res_c = _arv.plantar(lista["castanheiro"], obra=_obra, pai=GRUPOS["Vegetacao"], nome="arvores_castanheiros", semente=21,
                     cores={"folhosa": (0.33, 0.42, 0.17)}, tronco_frac=0.38)
_KMATS.pop("arvore_copa_folhosa", None)  # outra cor de folhagem para os sobreiros
res_s = _arv.plantar(lista["sobreiro"], obra=_obra, pai=GRUPOS["Vegetacao"], nome="arvores_sobreiros", semente=22,
                     cores={"folhosa": (0.25, 0.30, 0.18)}, tronco_frac=0.30)
for ob_ in res_s["objetos"].values():
    for mt_ in ob_.data.materials:
        if mt_.name.startswith("arvore_copa_folhosa."):
            mt_.name = "arvore_copa_sobreiro"
n_arv = int(res_c["plantadas"] + res_s["plantadas"])
n_sob = int(res_s["plantadas"])
n_afastadas = {"encolhidas": int(_obra.encolhidas), "retiradas": int(res_c["retiradas"] + res_s["retiradas"]), **n_fora}

# Mato baixo (giestas, urze, tojo das fotografias): máximos da altura da vegetação entre 0,5 e 2,5 m nas
# células de classe vegetação, cada um com uma moita de copa redonda à altura medida.
H = MDS - MDT
mato = VEG & (H > 0.5) & (H < 2.5)
hs = ndi.gaussian_filter(np.where(mato, H, 0.0), 1.0)
pico = (hs == ndi.maximum_filter(hs, size=5)) & mato & (hs > 0.45)
rr, cc = np.nonzero(pico)
n_mato = 0
for r_, c_ in zip(rr, cc):
    x, y = float(LXS[c_]), float(LXS[r_])
    if np.hypot(x, y) > RAIO - 1.5:
        continue
    if any(distancia(np.array([x]), np.array([y]), lin_)[0][0] < 1.6 for lin_ in paredes) or any(dentro(x, y, z_) for z_ in evitar) \
            or np.hypot(x - MARCO[0], y - MARCO[1]) < 2.0:  # o marco geodésico sai como vegetação na nuvem
        continue
    h = float(np.clip(H[r_, c_], 0.5, 2.4))
    raio_ = 0.45 + 0.35 * h + 0.25 * rng.random()
    z0_ = float(cota_t(x, y))
    z = max(chao_sob(x, y, raio_), z0_ - 0.6)  # assenta no lado de baixo da encosta, sem se enterrar
    if folga_obra([(x, y, z + h * 0.3), (x, y, z + h * 0.7)]) < raio_ + 2.0:
        continue  # volta 2 (revisão 1, item 7, L10): nenhuma moita a menos de 2 m de um pano (antes 0,1 m)
    cor = np.array((0.33, 0.36, 0.21) if rng.random() < 0.7 else (0.48, 0.44, 0.27)) * (0.9 + 0.2 * rng.random())  # giesta e urze de fim de verão
    b_ = len(mv)
    jit = rng.normal(0, 0.08, ico0.shape)
    if min(np.hypot(x - q_[1][0], y - q_[1][1]) for q_ in PONTOS_PORTA.values()) < 4.0:
        continue  # refazer 1.0: nenhuma moita à frente das portas (depois do sorteio, para não mudar as outras)
    if np.hypot(x, y) + raio_ > RAIO - 0.4:
        continue  # volta 1 (G10): nada fora da peana
    if -10.0 < x < 10.0 and 8.0 < y < 21.0:
        continue  # ponto de controlo, item 9: à frente do muro entre recintos (V04) só há uma arvorezinha sem folhas
    if _rec_m.contains(shapely.Point(x, y)) and rng.random() < 0.5:
        continue  # L10: densidade baixa dentro do recinto (as aéreas de agosto mostram erva seca e poucas giestas)
    # volta 2 (revisão 1, item 7, L10): o icosaedro de 12 vértices lia-se como moita hexagonal; agora icosfera de 162
    # vértices deformada por ruído (lombas de 0,3–0,6 m, ±22 % do raio), mais baixa por baixo e assente no chão:
    # mato baixo e irregular
    # (o jit sorteia-se na mesma, para não mudar o sorteio das outras)
    _dr = 1 + 0.44 * (fbm(ico2[:, 0] * raio_ + x * 1.7, ico2[:, 1] * raio_ + y * 1.7 + ico2[:, 2], 0.45, 61) - 0.5)
    _ic = ico2 * _dr[:, None]
    _ic[:, 2] = np.where(_ic[:, 2] < 0, _ic[:, 2] * 0.8, _ic[:, 2])  # mais baixa por baixo, sem fundo chato
    _ic[:, 2] -= _ic[:, 2].min() + 1.0  # o fundo fica onde estava o do icosaedro (técnico: nada a flutuar nem enterrado)
    pts = _ic * np.array([raio_, raio_, h / 2]) + np.array([x, y, z + h / 2 - 0.1])
    mv.extend(map(tuple, pts))
    mf.extend([[b_ + i for i in fa] for fa in ico2f])
    luz = 0.65 + 0.45 * np.clip((pts[:, 2] - z) / max(h, 0.1), 0, 1)
    mc.extend(map(tuple, np.clip(cor[None, :] * luz[:, None], 0, 1)))
    n_mato += 1
MEDIDAS["vegetacao"] = {"arvores": n_arv, "sobreiros": int(n_sob), "castanheiros": n_arv - int(n_sob), "moitas": n_mato,
                        **n_afastadas}

me = bpy.data.meshes.new("vegetacao")
me.from_pydata(mv, [], mf)
me.update()
me.shade_smooth()
cl = np.array(mc) ** 2.2
ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
ca.data.foreach_set("color", np.hstack([cl, np.ones((len(cl), 1))]).astype(np.float32).ravel())
me.color_attributes.active_color = ca
novo_objeto("Vegetacao", me, "vegetacao", mat="arvore", pai=GRUPOS["Vegetacao"])


# Pontos das placas no visor (x este, y cota, z sul), para o castro-laboreiro.json
def ancora(x, y, acima=2.0):
    return [round(float(x), 1), round(float(cota(x, y)) + acima, 1), round(-float(y), 1)]


MEDIDAS["ancoras"] = {
    "castelo": ancora(*P(2.0, 50.0), 5.0),
    "cerca": ancora(*P(0.0, -20.0), 4.0),
    "afloramentos": ancora(*P(40.0, 10.0), 2.0),
}
for pid, (i, p, t, n_, sole) in PONTOS_PORTA.items():
    MEDIDAS["ancoras"][pid] = [round(float(p[0]), 1), round(float(MEDIDOS[PORTAS[pid]["pano"]][2][i]) + 1.5, 1), round(-float(p[1]), 1)]

(AQUI / "saida").mkdir(exist_ok=True)
np.savez(AQUI / "saida" / "perfis.npz", **PERFIS)
from kit import polyhaven  # noqa: E402
MEDIDAS["texturas_polyhaven"] = polyhaven.aplicar()  # madeira, ferro, telha, reboco e chão com fotos (21 dez. 2026)
MEDIDAS["texturas_foto"] = fontes_fotos()  # créditos das fotos de pedra e rocha
(AQUI / "dados" / "medidas.json").write_text(json.dumps(_arred(MEDIDAS), ensure_ascii=False, indent=1))
print(json.dumps(_arred(MEDIDAS), ensure_ascii=False))

# ---------------------------------------------------------------- exportação

SAIDA.mkdir(parents=True, exist_ok=True)
glb = AQUI / "saida" / "castro-laboreiro-bruto.glb"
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

final = SAIDA / "castro-laboreiro.glb"
subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "draco", str(glb), str(final)], check=True)
# texturas JPEG -> WebP (pipeline/kit/webp.py), sem tocar na geometria Draco
subprocess.run([sys.executable, str(Path(__file__).resolve().parents[2] / "kit" / "webp.py"), str(final)], check=True)
print("GLB Draco:", final, round(final.stat().st_size / 1e3), "kB")
if "--blend" in sys.argv:
    bpy.ops.wm.save_as_mainfile(filepath=str(AQUI / "castro-laboreiro.blend"))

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
    from mathutils import Vector
    d = Vector((-math.sin(math.radians(45)), math.cos(math.radians(45)), 0)) * math.cos(math.radians(50))
    d.z = math.sin(math.radians(50))
    so.rotation_euler = d.to_track_quat("Z", "Y").to_euler()  # sol a noroeste, como no relevo do atlas
    cam = bpy.data.cameras.new("cam")
    co = bpy.data.objects.new("cam", cam)
    sc.collection.objects.link(co)
    sc.camera = co
    pasta = AQUI / "vistas"
    pasta.mkdir(exist_ok=True)
    SO = next((a_.split("=")[1].split(",") for a_ in sys.argv if a_.startswith("--so=")), None)

    def vista(nome, azimute, elev, dist, lente=50, orto=None, res=(1200, 800), destino=None, alvo_xy=(0, 0), alvo_z=None):
        if SO and nome not in SO:
            return
        a, e = math.radians(azimute), math.radians(elev)
        al = Vector((alvo_xy[0], alvo_xy[1], float(cota(*alvo_xy)) + 2 if alvo_z is None else alvo_z))
        co.location = al + Vector((math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e))) * dist
        co.rotation_euler = (al - co.location).to_track_quat("-Z", "Y").to_euler()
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

    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 84
    C = P(0.0, -2.0)
    vista("capa", 200, 34, 300, lente=50, res=(1280, 800), destino=SAIDA / "capa.jpg", alvo_xy=tuple(C), alvo_z=float(cota(*C)) - 4)
    if "--capa" not in sys.argv:
        vista("topo", 180, 89.9, 400, orto=190, res=(1100, 1100))
        vista("aereo", 215, 48, 190, lente=50, alvo_xy=tuple(P(2, -5)))  # como a fotografia aérea do Tiago
        vista("norte", 0, 30, 260)
        vista("nascente", 90, 28, 260)
        vista("poente", 270, 28, 260)
        vista("sul", 180, 28, 260)
        for pid, (i, p, t, n_, sole) in PONTOS_PORTA.items():
            az = math.degrees(math.atan2(n_[0], n_[1]))  # de fora
            vista(pid, az + 15, 8, 14, lente=35, alvo_xy=tuple(p), alvo_z=sole + 1.6)
            vista(pid + "_dentro", az + 195, 8, 14, lente=35, alvo_xy=tuple(p), alvo_z=sole + 1.6)
        vista("reduto", 210, 25, 45, lente=35, alvo_xy=tuple(REDUTO.mean(0)))
        vista("pano_nascente", 250, 18, 45, lente=28, alvo_xy=tuple(P(3, -50)))  # como a primeira fotografia
        vista("castelo", 170, 30, 90, lente=35, alvo_xy=tuple(P(2, 42)))
        vista("capela", 200, 40, 22, lente=35, alvo_xy=tuple(CAPELA.mean(0)))
        vista("marco", 160, 15, 14, lente=35, alvo_xy=tuple(MARCO))
