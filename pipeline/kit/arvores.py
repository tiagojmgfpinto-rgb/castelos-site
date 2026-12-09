"""Árvores com tronco, ramos e copa de folhagem recortada (dez. 2026), para todas as maquetas (opt-in).

Generaliza a tília de Braga (pipeline/maquetas/braga/construir.py: arvore_grande, material_copa): em vez de bolas
lisas de cor por vértice, cada árvore tem tronco e ramos visíveis (cor por vértice, casca) e a copa feita de tufos
(várias cascas deformadas, não uma bola) com uma textura de folhas com recortes (alpha MASK no glTF), por onde se
veem os ramos e o céu. Duas variantes: folhosa redonda e conífera/cipreste estreito.

    from kit import arvores
    from kit.cena import Obra
    lista = [{"x": x, "y": y, "z": z_chao, "h": altura_total, "raio": raio_copa, "tipo": "folhosa"}, ...]
    info = arvores.plantar(lista, obra=Obra(), pai=GRUPOS["Vegetacao"])

O tamanho e a posição vêm do LiDAR (como antes, no construir.py de cada maqueta); a folga à obra (muros, telhados)
é a de kit.cena.Obra, que encolhe ou retira as copas que entrariam nas construções.
"""
import math

import bpy
import numpy as np

from .chao_blender import pfbm as _pf
from .materiais import MATS, material
from .texturas import fbm

__all__ = ["textura_folhagem", "material_folhagem", "material_tronco", "plantar", "tipo_pela_forma", "COPAS"]

# cor média da folhagem (sRGB) e semente; as maquetas podem mudar as cores
COPAS = {
    "folhosa": {"cor": (0.36, 0.46, 0.22), "semente": 77},
    "conifera": {"cor": (0.23, 0.33, 0.17), "semente": 78},
}


def _elipses(n, num, raio, rng, achatado=0.55, ang=None, ang_desvio=math.pi):
    """Folhas como elipses periódicas: (id ou −1, cúpula 0-1, luz −1..1)."""
    ident = np.full((n, n), -1, np.int64)
    cup = np.zeros((n, n))
    luz = np.zeros((n, n))
    r = rng.uniform(*raio, num)
    cx, cy = rng.uniform(0, n, num), rng.uniform(0, n, num)
    a = (rng.uniform(0, math.pi, num) if ang is None else ang + rng.normal(0, ang_desvio, num))
    R = int(np.ceil(raio[1])) + 1
    oy, ox = np.mgrid[-R:R + 1, -R:R + 1]
    for i in range(num):
        dx, dy = ox + (cx[i] % 1), oy + (cy[i] % 1)
        u = (dx * math.cos(a[i]) + dy * math.sin(a[i])) / r[i]
        v = (-dx * math.sin(a[i]) + dy * math.cos(a[i])) / (r[i] * achatado)
        q = u * u + v * v
        m = q < 1
        ys = (int(cy[i]) + oy[m]) % n
        xs = (int(cx[i]) + ox[m]) % n
        ident[ys, xs] = i
        cup[ys, xs] = np.sqrt(1 - q[m])
        luz[ys, xs] = (dy[m] - 0.5 * dx[m]) / r[i]
    return ident, cup, luz


def textura_folhagem(tipo="folhosa", n=512, cor=None, semente=None, densidade=None):
    """Folhagem RGBA periódica (c. 2 m por imagem). Folhosa: folhas de 4–8 cm em tufos de 20–40 cm, cada folha com o
    seu tom, mais claras de um lado, e vazios entre os tufos (alpha 0). Conífera: escamas e agulhas miúdas e densas,
    em verde escuro, com poucos vazios. A média da cor (só onde há folha) fica na cor dada."""
    p = COPAS[tipo]
    cor = np.array(cor or p["cor"])
    r = np.random.default_rng(semente or p["semente"])
    m_px = n / 2.0
    if tipo == "conifera":
        dens = 0.40 if densidade is None else densidade
        tufo = _pf(n, 10, r.integers(1 << 30), 4)
        ident, cup, luz = _elipses(n, int(n * n / 18), (0.012 * m_px, 0.030 * m_px), r, achatado=0.35,
                                   ang=math.pi / 2, ang_desvio=0.6)
    else:
        dens = 0.46 if densidade is None else densidade
        tufo = _pf(n, 7, r.integers(1 << 30), 4)
        ident, cup, luz = _elipses(n, int(n * n / 55), (0.020 * m_px, 0.040 * m_px), r, achatado=0.55)
    folha = ident >= 0
    tom = r.lognormal(0, 0.16, ident.max() + 2)[np.maximum(ident, 0)]
    amar = r.random(ident.max() + 2)[np.maximum(ident, 0)] > 0.9  # algumas folhas mais amarelas
    t = cor[None, None] * (tom * (0.80 + 0.25 * luz + 0.15 * cup) * (0.75 + 0.5 * tufo))[..., None]
    t = np.where(amar[..., None], t * np.array([1.25, 1.15, 0.8]), t)
    vazio = tufo < dens
    alfa = folha & ~vazio
    # por baixo das folhas (onde não há folha mas há tufo): folhas de trás, escuras, também opacas
    fundo = ~folha & ~vazio & (tufo > dens + 0.06)
    t = np.where(fundo[..., None], cor[None, None] * 0.45, t)
    alfa = alfa | fundo
    sel = alfa
    if sel.any():
        t = t * (cor / t[sel].mean(0))[None, None]
    return np.clip(np.concatenate([t, alfa[..., None].astype(float)], 2), 0, 1)


def material_folhagem(tipo="folhosa", nome=None, cor=None, n=512):
    """Material da copa com recortes: textura RGBA × cor por vértice; alpha > 0,5 (o exportador glTF grava
    alphaMode MASK); sem backface culling."""
    nome = nome or f"arvore_copa_{tipo}"
    if nome in MATS:
        return MATS[nome]
    mt = bpy.data.materials.new(nome)
    mt.use_nodes = True
    nt = mt.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    arr = textura_folhagem(tipo, n=n, cor=cor)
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


def material_tronco(nome="arvore_tronco"):
    if nome not in MATS:
        material(nome, (1, 1, 1), 0.95, None, vcor=True)
    return MATS[nome]


def tipo_pela_forma(h, raio):
    """Copa muito mais alta do que larga (h > 3,2 × raio): conífera/cipreste; senão folhosa."""
    return "conifera" if h > 3.2 * raio else "folhosa"


# ---------------------------------------------------------------- geometria

def _icosfera(sub):
    import bmesh
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=1.0)
    v = np.array([x.co[:] for x in bm.verts])
    f = np.array([[x.index for x in fa.verts] for fa in bm.faces])
    bm.free()
    return v, f


_ICO = {}


def _ico(sub):
    if sub not in _ICO:
        _ICO[sub] = _icosfera(sub)
    return _ICO[sub]


def _unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-9)


class _Acum:
    def __init__(self):
        self.V, self.F, self.C, self.UV, self.M = [], [], [], [], []
        self.n = 0

    def junta(self, V, F, C, UV=None, mat=0):
        self.V.append(V)
        self.F.append(F + self.n)
        self.C.append(C)
        self.UV.append(UV if UV is not None else np.zeros((len(V), 2)))
        self.M.append(np.full(len(F), mat))
        self.n += len(V)


def _ramo(ac, a, b, r0, r1, cor, k=6):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ax = _unit(b - a)
    p1 = _unit(np.cross(ax, [0, 0, 1]) if abs(ax[2]) < 0.99 else np.array([1.0, 0, 0]))
    p2 = np.cross(ax, p1)
    ang = 2 * math.pi * np.arange(k) / k
    o = np.cos(ang)[:, None] * p1 + np.sin(ang)[:, None] * p2
    V = np.vstack([a + o * r0, b + o * r1])
    j = np.arange(k)
    jj = (j + 1) % k
    F = np.vstack([np.column_stack([j, jj, jj + k]), np.column_stack([j, jj + k, j + k])])
    C = np.vstack([np.tile(cor, (k, 1)) * 0.85, np.tile(cor, (k, 1))])
    ac.junta(V, F, C)


def _tufo(ac, c, raios, sub, rng, semente, claro_z, mat, rep=2.0, tom=1.0):
    """Um tufo: icosfera deformada por ruído (bossas), com UV esféricas que repetem a folhagem a cada c. rep m."""
    v0, f0 = _ico(sub)
    ru = 1 + 0.22 * (fbm(v0[:, 0] * 2.5 + semente, v0[:, 1] * 2.5 + v0[:, 2] * 1.7, 1.0, semente % 1000) - 0.5) * 2
    V = c + v0 * np.asarray(raios) * ru[:, None]
    lon = np.arctan2(v0[:, 1], v0[:, 0]) / (2 * math.pi) + 0.5
    lat = np.arcsin(np.clip(v0[:, 2], -1, 1)) / math.pi + 0.5
    ku = max(1, round(2 * math.pi * max(raios[0], raios[1]) / rep))
    kv = max(1, round(math.pi * raios[2] / rep))
    UV = np.column_stack([lon * ku, lat * kv])
    # costura da longitude: as faces que a atravessam ficam com u contínuo (vértices duplicados)
    Fu = f0.copy()
    us = UV[f0, 0]
    corta = (us.max(1) - us.min(1)) > ku / 2
    if corta.any():
        extra_v, extra_uv = [], []
        nxt = len(V)
        for fi in np.nonzero(corta)[0]:
            for j in range(3):
                vi = f0[fi, j]
                if UV[vi, 0] < ku / 2:
                    extra_v.append(V[vi])
                    extra_uv.append((UV[vi, 0] + ku, UV[vi, 1]))
                    Fu[fi, j] = nxt
                    nxt += 1
        V = np.vstack([V, extra_v])
        UV = np.vstack([UV, extra_uv])
    # mais claro em cima e por fora, escuro em baixo
    tz = np.clip((V[:, 2] - (c[2] - raios[2])) / (2 * raios[2]), 0, 1)
    C = np.ones((len(V), 3)) * (tom * (0.62 + 0.42 * tz * claro_z))[:, None]
    ac.junta(V, Fu, C, UV, mat)


def _folhosa(tr, cp, x, y, z, h, raio, tronco, rng, sem):
    alt_c = h - tronco
    zc = z + tronco + alt_c * 0.5
    casca = np.array([0.20, 0.16, 0.12]) ** 2.2 * 3.0
    r0 = float(np.clip(0.10 + 0.025 * h, 0.12, 0.40))
    topo_t = np.array([x, y, z + tronco + alt_c * 0.25])
    _ramo(tr, (x, y, z - 0.25), topo_t, r0, r0 * 0.7, casca, k=7)
    # tufos à volta do centro da copa (não uma bola): um central e 4–7 à volta, de alturas desencontradas
    nt = int(np.clip(round(raio * 1.6), 4, 7))
    ang0 = rng.uniform(0, 2 * math.pi)
    centros = [(np.array([x, y, zc + 0.1 * alt_c]), (raio * 0.62, raio * 0.62, alt_c * 0.36))]
    for k in range(nt):
        a = ang0 + 2 * math.pi * k / nt + rng.normal(0, 0.25)
        d = raio * rng.uniform(0.40, 0.55)
        dz = alt_c * rng.uniform(-0.22, 0.18)
        rr = raio * rng.uniform(0.42, 0.55)
        centros.append((np.array([x + d * math.cos(a), y + d * math.sin(a), zc + dz]), (rr, rr, min(rr, alt_c * 0.30))))
    for i, (c, rs) in enumerate(centros):
        # ramo do topo do tronco até perto do centro do tufo (vê-se pelos recortes)
        if i:
            fim = topo_t + (c - topo_t) * 0.75
            _ramo(tr, topo_t, fim, r0 * 0.45, r0 * 0.15, casca, k=5)
        sub = 2 if max(rs) > 1.1 else 1
        _tufo(cp, c, rs, sub, rng, sem + i * 7, 1.0, 0, tom=rng.uniform(0.9, 1.1))
    # miolo escuro, para a copa ter massa vista de longe
    _tufo(cp, np.array([x, y, zc]), (raio * 0.55, raio * 0.55, alt_c * 0.33), 1, rng, sem + 99, 0.4, 0, tom=0.75)


def _conifera(tr, cp, x, y, z, h, raio, tronco, rng, sem):
    alt_c = h - tronco
    casca = np.array([0.22, 0.17, 0.13]) ** 2.2 * 3.0
    r0 = float(np.clip(0.08 + 0.02 * h, 0.10, 0.30))
    _ramo(tr, (x, y, z - 0.25), (x, y, z + tronco + alt_c * 0.6), r0, r0 * 0.4, casca, k=6)
    # cipreste: coluna de 5–8 tufos alongados e muito sobrepostos (uma chama contínua, não bolas empilhadas), mais
    # largos a um quarto da altura e a afinar para a ponta
    nk = int(np.clip(round(alt_c / 1.3), 5, 8))
    for k in range(nk):
        f = (k + 0.5) / nk
        perfil = (1 - f) ** 0.7 * min(1.0, 0.6 + 1.6 * f)
        rk = max(0.25, raio * perfil)
        zk = z + tronco + alt_c * (0.04 + 0.9 * f)
        dxy = rng.normal(0, 0.05 * raio, 2)
        c = np.array([x + dxy[0], y + dxy[1], zk])
        _tufo(cp, c, (rk, rk, alt_c / nk * 1.6), 2, rng, sem + k * 5, 1.0, 1, rep=1.5, tom=rng.uniform(0.92, 1.06))
    _tufo(cp, np.array([x, y, z + tronco + alt_c * 0.45]), (raio * 0.6, raio * 0.6, alt_c * 0.45), 1, rng, sem + 91,
          0.4, 1, tom=0.7)


def plantar(arvores, obra=None, pai=None, elemento="vegetacao", nome="arvores", semente=1, cores=None,
            tronco_frac=0.38):
    """Planta as árvores da lista ({x, y, z: cota do chão, h: altura total, raio: raio da copa, tipo: "folhosa" ou
    "conifera"}) em dois objetos: "<nome>_tronco" (troncos e ramos, cor por vértice) e "<nome>_copa" (tufos com a
    folhagem recortada; um material por tipo). Com `obra` (kit.cena.Obra), cada copa encolhe até à construção mais
    próxima, ou a árvore não se planta. Devolve {"plantadas", "retiradas", "encolhidas", "triangulos", "lista"}."""
    rng = np.random.default_rng(semente)
    tr, cp = _Acum(), _Acum()
    feitas, ret = [], 0
    for i, a in enumerate(arvores):
        x, y, z, h, raio = (float(a[k]) for k in ("x", "y", "z", "h", "raio"))
        tipo = a.get("tipo") or tipo_pela_forma(h, raio)
        tronco = max(h * (tronco_frac if tipo == "folhosa" else 0.12), 0.6)
        if obra is not None:
            alt_c = h - tronco
            aj = obra.ajustar(x, y, z, h, raio, alt_c, alt_c / max(raio, 0.1) * 1.0)
            if aj is None:
                ret += 1
                continue
            raio, alt_c, tronco = aj
            h = tronco + alt_c
        (_conifera if tipo == "conifera" else _folhosa)(tr, cp, x, y, z, h, raio, tronco, rng, semente * 1000 + i * 37)
        feitas.append({"x": round(x, 2), "y": round(y, 2), "h": round(h, 2), "raio": round(raio, 2), "tipo": tipo})
    tri = 0
    obs = {}
    for ac, sufixo, mats, uv in ((tr, "tronco", [material_tronco()], False),
                                 (cp, "copa", [material_folhagem("folhosa", cor=(cores or {}).get("folhosa")),
                                               material_folhagem("conifera", cor=(cores or {}).get("conifera"))], True)):
        if not ac.V:
            continue
        V, F, C, UV, M = (np.vstack(ac.V), np.vstack(ac.F), np.vstack(ac.C), np.vstack(ac.UV), np.concatenate(ac.M))
        me = bpy.data.meshes.new(f"{nome}_{sufixo}")
        me.vertices.add(len(V))
        me.vertices.foreach_set("co", V.astype(np.float32).ravel())
        me.loops.add(F.size)
        me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
        me.polygons.add(len(F))
        me.polygons.foreach_set("loop_start", (np.arange(len(F)) * 3).astype(np.int32))
        me.update(calc_edges=True)
        for m in mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", M.astype(np.int32))
        if uv:
            lay = me.uv_layers.new(name="UVMap")
            lay.data.foreach_set("uv", UV[F.ravel()].astype(np.float32).ravel())
        at = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
        at.data.foreach_set("color", np.column_stack([np.clip(C, 0, 1), np.ones(len(C))]).astype(np.float32).ravel())
        me.color_attributes.active_color = at
        me.shade_smooth()
        ob = bpy.data.objects.new(f"{nome}_{sufixo}", me)
        bpy.context.scene.collection.objects.link(ob)
        if elemento:
            ob["elemento"] = elemento
        ob.parent = pai
        obs[sufixo] = ob
        tri += len(F)
    return {"plantadas": len(feitas), "retiradas": ret,
            "encolhidas": getattr(obra, "encolhidas", 0) if obra is not None else 0, "triangulos": int(tri),
            "lista": feitas, "objetos": obs}
