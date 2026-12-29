"""Penedos do castelo de Guimarães 1.0 (medidas-castelo.md §9 e contornos-castelo.json; fotografias 017, 022 a 028, 033, 041).

Dois feitios, os das fotografias:
- blocos: granito partido, de faces planas quase a pique e arestas gastas. Cada bloco é a interseção de planos (os lados da
  planta, com o seu encosto, e os planos do topo), arredondada nas arestas, com grão e lascas;
- lajes: dorsos largos e baixos que o terreno do LiDAR já tem em relevo; aqui ganham a superfície de rocha, com o bordo a
  mergulhar na terra e fendas retas.
Plantas em (x, z) do GLB e cotas y do GLB, lidas nas curvas de nível. Não há malha da fotogrametria."""
import math

import numpy as np
import shapely
from mathutils import Vector, noise
from shapely.geometry import LineString, Polygon

from . import castelo_pedra

# planta; planos do topo (3 pontos (x, z, y) cada um, afastados nas duas direções); encosto dos lados (m por m, ou um por lado)
BLOCOS = {
    "alto_arco": dict(planta=[(51.4, -62.6), (55.7, -62.2), (57.2, -59.4), (56.9, -58.2), (55.45, -57.1), (51.5, -61.1)], encosto=[0.0, -0.30, -0.15, 0.10, 0.22, 0.25], el="torre_sul",
                      topo=[[(52.0, -62.0, 43.45), (55.0, -61.5, 43.4), (54.0, -59.5, 43.35)], [(55.0, -61.5, 43.25), (55.0, -58.4, 42.5), (57.2, -59.6, 41.9)]]),
    "pano_s_atras": dict(planta=[(44.2, -65.4), (44.9, -62.7), (45.9, -62.1), (47.8, -62.5), (48.8, -63.4), (48.8, -65.0)], encosto=0.08, el="muralha_sul",
                         topo=[[(45.2, -63.6, 43.7), (48.0, -63.8, 43.5), (46.5, -62.2, 43.0)]]),
    "pano_s_frente": dict(planta=[(44.7, -62.9), (44.9, -61.6), (46.0, -60.8), (48.0, -60.9), (48.2, -62.8)], encosto=0.18, el="muralha_sul",
                          topo=[[(45.0, -62.4, 40.2), (47.6, -62.0, 40.75), (46.4, -61.0, 40.1)]]),
    "pano_s_oeste": dict(planta=[(42.9, -65.8), (42.8, -63.6), (44.4, -63.2), (44.9, -65.2)], encosto=0.12, el="muralha_sul",
                         topo=[[(43.0, -64.0, 40.8), (44.5, -64.0, 41.1), (43.8, -65.4, 41.1)]]),
    "patio_pano_s": dict(planta=[(48.0, -65.4), (48.1, -68.0), (49.5, -69.4), (51.2, -68.9), (52.0, -67.0), (51.9, -65.3)], encosto=0.28, el="muralha_sul",
                         topo=[[(48.8, -66.2, 43.9), (51.2, -66.2, 43.75), (50.0, -68.4, 43.35)]]),
    "norte_menagem": dict(planta=[(44.5, -100.3), (45.1, -98.2), (46.6, -97.5), (47.9, -98.5), (48.0, -100.3), (46.4, -101.1)], encosto=0.55, el="torre_menagem",
                          topo=[[(45.2, -99.8, 43.2), (47.4, -99.8, 43.2), (46.3, -98.2, 43.05)]]),
    "alcacova_poente": dict(planta=[(34.9, -112.6), (35.2, -115.0), (37.0, -115.2), (39.2, -114.6), (40.4, -112.9), (40.4, -111.0), (36.6, -109.2), (35.4, -110.6)],
                            encosto=0.12, el="alcacova", topo=[[(35.8, -113.0, 41.3), (39.4, -112.5, 42.75), (37.5, -110.4, 42.4)], [(36.0, -114.6, 40.9), (38.6, -114.0, 41.2), (37.5, -112.2, 42.4)]]),
    "alcacova_nascente": dict(planta=[(40.5, -114.4), (41.3, -115.9), (44.2, -115.9), (45.4, -114.3), (44.6, -112.3), (41.2, -112.2)], encosto=0.12, el="alcacova",
                              topo=[[(41.2, -113.4, 42.1), (44.0, -113.5, 43.3), (42.8, -115.4, 41.8)]]),
    "alcacova_baixo_a": dict(planta=[(33.1, -115.4), (33.3, -117.7), (35.0, -118.0), (36.0, -116.6), (35.6, -114.6)], encosto=0.12, el="alcacova",
                             topo=[[(33.6, -115.8, 38.4), (35.6, -115.6, 38.7), (34.4, -117.6, 38.2)]]),
    "alcacova_baixo_b": dict(planta=[(35.8, -115.0), (35.7, -117.4), (37.6, -118.9), (38.9, -117.2), (38.6, -114.6)], encosto=0.12, el="alcacova",
                             topo=[[(36.2, -115.4, 39.4), (38.4, -115.4, 39.6), (37.4, -118.4, 37.8)]]),
    "alcacova_baixo_c": dict(planta=[(38.8, -114.4), (38.6, -116.9), (40.3, -116.9), (41.2, -115.4), (40.6, -113.8)], encosto=0.12, el="alcacova",
                             topo=[[(39.0, -114.8, 39.9), (40.8, -115.0, 39.7), (39.6, -116.8, 39.0)]]),
    "alcacova_canto": dict(planta=[(44.4, -115.8), (44.9, -117.2), (47.0, -117.3), (48.0, -116.0), (46.6, -114.0)], encosto=0.2, el="alcacova",
                           topo=[[(45.0, -115.8, 39.0), (47.2, -115.8, 39.5), (46.0, -117.0, 38.9)]]),
    "alcacova_solto": dict(planta=[(30.5, -113.0), (31.0, -114.3), (32.5, -114.2), (33.3, -112.9), (32.0, -111.7)], encosto=0.12, el="alcacova",
                           topo=[[(31.0, -113.4, 39.0), (32.8, -113.2, 39.15), (31.9, -112.0, 38.7)]]),
    "poente_norte": dict(planta=[(16.9, -101.9), (16.4, -103.0), (16.7, -104.8), (18.3, -107.0), (20.6, -108.2), (23.0, -106.0), (22.0, -101.4), (19.2, -101.3)], encosto=0.10,
                         el="muralha_noroeste", topo=[[(17.4, -104.4, 40.1), (20.6, -103.0, 41.9), (19.6, -106.3, 40.8)]]),
    "poente_sul": dict(planta=[(15.0, -101.7), (14.9, -99.0), (15.5, -96.8), (16.9, -94.8), (19.6, -94.8), (20.2, -98.0), (20.6, -100.8), (18.4, -102.0), (16.6, -102.4)],
                       encosto=0.10, el="muralha_noroeste", topo=[[(17.4, -100.6, 41.0), (19.2, -99.6, 41.4), (18.4, -95.8, 41.2)], [(15.5, -100.4, 38.9), (17.4, -100.2, 40.9), (17.2, -96.2, 40.1)]]),
    "traicao": dict(planta=[(23.4, -83.4), (24.0, -81.9), (26.0, -81.1), (28.4, -81.0), (29.2, -81.6), (26.6, -85.6), (25.0, -85.0)], encosto=0.10, el="muralha_sudoeste",
                    topo=[[(24.2, -82.9, 41.5), (26.4, -84.3, 43.0), (27.6, -81.6, 41.9)]]),
    "pe_pano_so": dict(planta=[(28.2, -81.4), (28.9, -80.4), (30.2, -79.0), (31.4, -77.9), (32.2, -79.6), (29.6, -82.6)], encosto=0.06, el="muralha_sudoeste",
                       topo=[[(28.8, -81.2, 42.5), (30.4, -79.6, 43.6), (30.6, -81.0, 43.5)]]),
    "pe_pano_so_sul": dict(planta=[(30.2, -79.1), (31.4, -77.2), (32.5, -75.8), (34.0, -75.5), (35.0, -76.6), (32.0, -80.4)], encosto=0.05, el="muralha_sudoeste",
                           topo=[[(30.8, -78.8, 44.0), (33.4, -75.9, 43.8), (33.0, -78.0, 44.2)]]),
}
# contorno; fendas retas ((x, z), (x, z)); folga acima do terreno
LAJES = {
    "grande_patio": dict(planta=[(40.6, -77.6), (41.0, -80.6), (43.4, -82.2), (46.6, -81.9), (49.4, -80.6), (51.2, -78.4), (51.4, -75.6), (49.2, -74.0), (46.0, -73.2), (42.6, -74.2)],
                         fendas=[((42.0, -80.9), (47.4, -73.4)), ((46.2, -78.0), (51.2, -79.4))], el="muralha_sul"),
    "passadico": dict(planta=[(28.2, -88.8), (28.0, -87.0), (30.6, -83.4), (33.2, -83.6), (34.2, -86.0), (33.7, -88.8), (31.2, -90.2)], fendas=[((29.0, -89.2), (33.6, -84.4))], el="muralha_sudoeste"),
    "inclinada_so": dict(planta=[(22.4, -82.7), (23.4, -79.6), (25.2, -76.5), (26.6, -74.0), (27.4, -70.8), (30.2, -71.0), (32.0, -72.6), (35.0, -75.0), (34.0, -76.4), (28.6, -81.4), (24.2, -82.6)],
                         fendas=[((24.0, -76.3), (33.4, -75.7)), ((25.4, -81.9), (30.8, -75.6)), ((29.6, -75.2), (30.6, -70.8))], el="muralha_sudoeste", partida=True, dorso=-0.3),
    "traicao": dict(planta=[(17.4, -87.6), (17.7, -84.6), (18.7, -82.0), (20.4, -79.4), (23.6, -78.8), (23.4, -82.9), (22.0, -82.0), (19.6, -86.2)],
                    fendas=[((19.0, -84.0), (23.2, -80.4))], el="porta_traicao", partida=True),
    # rocha com hera no recanto da alcáçova com a torre NO (036, 041; contornos «rochas da alcáçova», 40 a 42)
    "alcacova_recanto": dict(planta=[(28.7, -106.4), (25.0, -109.3), (24.2, -110.6), (25.2, -112.3), (29.6, -112.6), (32.6, -111.6), (35.2, -110.4), (34.2, -108.9), (31.4, -107.4)],
                             fendas=[((27.0, -110.4), (32.6, -109.0))], el="alcacova", partida=True),
    "relvado_s": dict(planta=[(53.6, -59.0), (53.2, -55.0), (54.2, -50.4), (55.4, -48.6), (61.2, -48.0), (63.4, -51.0), (65.4, -54.0), (65.8, -57.2), (63.4, -59.8), (58.6, -60.2)],
                      fendas=[((55.2, -53.4), (64.6, -57.8))], el="torre_sul"),
    # o dorso redondo à frente dela, à beira do caminho (028: base entre (45; -45) e (52; -47), crista a 37,7 em (52; -52))
    "relvado_so": dict(planta=[(46.4, -50.6), (46.6, -48.6), (48.6, -47.3), (51.4, -46.9), (53.6, -48.0), (54.2, -50.6), (53.8, -54.2), (53.4, -57.4), (52.6, -59.6), (49.0, -57.8), (47.4, -53.6)],
                       fendas=[((47.2, -52.4), (53.2, -49.0))], el="torre_sul", dorso=0.55),
}


def _p(q):
    return np.array([q[0], -q[1]], float)


def zona_rocha():
    """Chão de rocha debaixo dos blocos e das lajes (classe «rocha»), em coordenadas da cena."""
    gs = [Polygon([_p(q) for q in d["planta"]]).buffer(-0.15 if t == "l" else 0.1) for t, c in (("b", BLOCOS), ("l", LAJES)) for d in c.values()]
    return shapely.unary_union(gs)


def _fbm(p, esc, sem, oit=4):
    return noise.fractal(Vector((p[0] / esc + sem * 7.3, p[1] / esc - sem * 3.1, p[2] / esc)), 1.0, 2.0, oit)


def bloco(g, d, sem, malha=0.36):
    """Vértices e faces de um bloco: o poliedro dos seus planos (lados, topo e cantos partidos), com as arestas quebradas
    a 9 cm e as faces só com o grão da rocha."""
    import bmesh
    from scipy.spatial import HalfspaceIntersection
    rr = np.random.default_rng(sem)
    pl = Polygon([_p(q) for q in d["planta"]])
    cs = np.array(pl.exterior.coords)[:-1]
    enc = d["encosto"] if isinstance(d["encosto"], list) else [d["encosto"] * rr.uniform(0.3, 1.9) for _ in cs]
    if not pl.exterior.is_ccw:  # os lados seguem a ordem da planta: o lado i vai do canto i ao i + 1
        cs, enc = cs[::-1], enc[::-1][1:] + enc[-1:]
    chao = min(float(g["cota"](*q)) for q in cs)
    topo = max(q[2] for t in d["topo"] for q in t)
    pe = chao - 0.7
    cen = np.array([*np.array(pl.representative_point().coords[0]) * 0.4 + cs.mean(0) * 0.6, (pe + topo) / 2])
    planos = []
    for a, b, ec in zip(cs, np.roll(cs, -1, 0), enc):
        t = (b - a) / np.hypot(*(b - a))
        n = np.array([t[1], -t[0], ec])
        planos.append((n / np.linalg.norm(n), np.array([*a, (chao + topo) / 2])))
    for t in d["topo"]:
        q = np.array([[*_p(x), x[2]] for x in t])
        n = np.cross(q[1] - q[0], q[2] - q[0])
        n = n / np.linalg.norm(n) * np.sign(n[2])
        planos.append((n, q[0]))
    planos.append((np.array([0, 0, -1.0]), np.array([0, 0, pe])))
    esc = min(1.0, math.sqrt(pl.area) / 3)
    for _ in range(5):  # lascas: cantos partidos
        a = rr.uniform(0, 2 * math.pi)
        n = np.array([math.cos(a), math.sin(a), rr.uniform(0.15, 1.1)])
        n /= np.linalg.norm(n)
        sup = max(n @ np.array([*q, topo - 0.3]) for q in cs)
        planos.append((n, n * (sup - esc * rr.uniform(0.35, 0.8))))
    H = np.array([[*n, -(n @ p)] for n, p in planos if n @ (p - cen) > 0.15])
    pts = HalfspaceIntersection(H, cen).intersections
    bm = bmesh.new()
    for p in pts:
        bm.verts.new(p)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.03)
    r = bmesh.ops.convex_hull(bm, input=bm.verts)
    bmesh.ops.delete(bm, geom=[x for x in {*r["geom_interior"], *r["geom_unused"]} if isinstance(x, bmesh.types.BMVert)], context="VERTS")
    bmesh.ops.dissolve_limit(bm, angle_limit=0.05, verts=bm.verts, edges=bm.edges)
    bmesh.ops.bevel(bm, geom=list(bm.edges), offset=0.09 * esc, segments=2, profile=0.6, affect="EDGES", clamp_overlap=True)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    for _ in range(5):
        longas = [e for e in bm.edges if e.calc_length() > malha * 1.4]
        if not longas:
            break
        bmesh.ops.subdivide_edges(bm, edges=longas, cuts=1)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()
    for v in list(bm.verts):
        v.co += v.normal * (0.045 * _fbm(v.co, 1.3, sem, 2) + 0.018 * _fbm(v.co, 0.35, sem + 5, 2))
    bm.verts.index_update()
    P = np.array([v.co[:] for v in bm.verts])
    F = [[v.index for v in f.verts] for f in bm.faces]
    bm.free()
    return P, F


def laje(g, d, sem, passo=0.26):
    """Superfície de uma laje sobre o relevo do terreno, ondulada, com fendas e o bordo enterrado."""
    pl = Polygon([_p(q) for q in d["planta"]])
    fen = [LineString([_p(a), _p(b)]) for a, b in d["fendas"]]
    x0, y0, x1, y1 = pl.bounds
    xs, ys = np.arange(x0 - 0.1, x1 + passo, passo), np.arange(y0 - 0.1, y1 + passo, passo)
    idx, V, F = {}, [], []
    # lajes partidas (017): retalhos planos de 1 a 2 m, cada um com a sua inclinação e um ressalto para o vizinho
    rr = np.random.default_rng(sem)
    cel = np.stack([rr.uniform(x0, x1, 40), rr.uniform(y0, y1, 40)], 1)[:max(4, int(pl.area / 2.6))]
    inc, res = rr.uniform(-0.17, 0.17, (len(cel), 2)), rr.uniform(0.0, 0.24, len(cel))
    X, Y = np.meshgrid(xs, ys)
    dentro = shapely.contains_xy(pl.buffer(0.75), X, Y)
    for j, i in zip(*np.nonzero(dentro)):
        x, y = xs[i] + 0.09 * noise.noise(Vector((i * 0.7, j * 0.7, sem))), ys[j] + 0.09 * noise.noise(Vector((i * 0.7, j * 0.7, sem + 9.5)))
        pt = shapely.Point(x, y)
        e = pl.exterior.distance(pt) * (1 if pl.contains(pt) else -1)
        k = float(np.clip(e / 0.7, -1, 1))
        zs = [float(g["cota"](x + a, y + b)) for a in (-0.25, 0, 0.25) for b in (-0.25, 0, 0.25)]
        z = max(zs) if k > 0 else max(zs) * (1 + k) - min(zs) * k  # o bordo mergulha na terra
        f = _fbm((x, y, 0), 2.4, sem, 3)
        z += -0.16 + 0.32 * math.sin(k * math.pi / 2) + 0.16 * f * max(k, 0) + 0.02 * _fbm((x, y, 0), 0.9, sem + 3, 2) * max(k, 0)
        z += d.get("dorso", 0.0) * math.sin(min(1.0, max(e, 0) / 2.6) * math.pi / 2)
        if d.get("partida"):
            c = int(np.argmin(np.hypot(*(cel - (x, y)).T)))
            z += (res[c] + float(inc[c] @ (np.array([x, y]) - cel[c]))) * max(k, 0)
        for ln in fen:
            z -= 0.22 * max(0.0, 1 - ln.distance(pt) / 0.32) * max(k, 0)
        idx[(j, i)] = len(V)
        V.append((x, y, z))
    for j, i in idx:
        q = [(j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)]
        if all(c in idx for c in q) and any(V[idx[c]][2] > float(g["cota"](*V[idx[c]][:2])) - 0.02 for c in q):
            a, b, c_, e_ = [idx[c] for c in q]
            F += [[a, b, c_], [a, c_, e_]] if (i + j) % 2 else [[a, b, e_], [b, c_, e_]]
    return np.array(V), F


def _objeto(g, nome, el, V, F, sem, laje_=False, metros=3.0):
    import bpy
    V = np.asarray(V)
    solo = castelo_pedra.chao_visto(g)
    F = [f for f in F if not castelo_pedra.enterradas(V[f], solo)]  # sem as faces debaixo da terra
    ind = {v: k for k, v in enumerate(sorted({i for f in F for i in f}))}
    V, F = V[list(ind)], [[ind[i] for i in f] for f in F]
    me = bpy.data.meshes.new(nome)
    me.from_pydata(V.tolist(), [], F)
    me.validate()  # faces repetidas das arestas quebradas
    me.update()
    me.materials.append(g["MATS"]["penedo_musgo"])
    nr = np.array([p.normal[:] for p in me.polygons])
    uv = me.uv_layers.new(name="UVMap")
    ij = {0: (1, 2), 1: (0, 2), 2: (0, 1)}
    V = np.asarray(V)
    for p, n in zip(me.polygons, nr):  # projeção em caixa: metros certos em todas as faces
        a, b = ij[int(np.argmax(np.abs(n) * [1, 1, 1.15]))]
        for li in p.loop_indices:
            v = V[me.loops[li].vertex_index]
            uv.data[li].uv = (v[a] / metros, v[b] / metros)
    vi = np.empty(len(me.loops), int)
    me.loops.foreach_get("vertex_index", vi)
    nv = np.array([v.normal[:] for v in me.vertices])
    c = castelo_pedra.patina_penedo(V, nv, float(V[:, 2].max()), laje_, 20 + sem)[vi]
    at = me.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="CORNER")
    at.data.foreach_set("color", np.concatenate([c, np.ones((len(c), 1))], 1).ravel().astype(np.float32))
    me.color_attributes.active_color = at
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(24))
    ob = bpy.data.objects.new(nome, me)
    bpy.context.scene.collection.objects.link(ob)
    ob["elemento"] = el
    ob.parent = g["GRUPOS"]["Muralhas"]
    return ob


def pedras_alcacova():
    """Pedras soltas de 0,6 a 1,3 m no pé da alcáçova (041), entre os blocos grandes e o relvado."""
    rr = np.random.default_rng(41)
    out = []
    for x, z in ((34.4, -114.3), (33.7, -113.7), (32.9, -115.2), (33.9, -112.9), (32.2, -116.4), (31.7, -115.3), (35.0, -118.9), (30.2, -114.9), (34.6, -113.2), (29.9, -112.6)):
        r_, a0 = rr.uniform(0.35, 0.7), rr.uniform(0, 6.28)
        q = [(x + r_ * rr.uniform(0.8, 1.15) * math.cos(a0 + k * 1.257), z + 0.8 * r_ * rr.uniform(0.8, 1.15) * math.sin(a0 + k * 1.257)) for k in range(5)]
        out.append((q, r_ * rr.uniform(0.7, 1.1), rr.uniform(-0.15, 0.15, 2)))
    return out


def construir_penedos(g):
    n = 0
    med = {}
    for k, (nome, d) in enumerate(BLOCOS.items()):
        V, F = bloco(g, d, 31 + k)
        _objeto(g, "Penedo_" + nome.title(), d["el"], V, F, k)
        med[nome] = {"topo": round(float(V[:, 2].max()) + 200, 2)}
        n += len(F)
    PV, PF, nb = [], [], 0
    for k, (q, h, inc) in enumerate(pedras_alcacova()):
        z = max(float(g["cota"](*_p(p))) for p in q) + h
        c = np.mean(q, 0)
        d = dict(planta=q, encosto=0.25, topo=[[(c[0] - 1, c[1] - 1, z - inc[0]), (c[0] + 1, c[1] - 1, z + inc[0]), (c[0], c[1] + 1, z + inc[1])]])
        V, F = bloco(g, d, 90 + k)
        PV.append(V)
        PF += [[i + nb for i in f] for f in F]
        nb += len(V)
    _objeto(g, "Penedos_Soltos", "alcacova", np.concatenate(PV), PF, 60)
    n += len(PF)
    for k, (nome, d) in enumerate(LAJES.items()):
        V, F = laje(g, d, 61 + k)
        _objeto(g, "Afloramento_" + nome.title(), d["el"], V, F, 40 + k, laje_=True)
        med["laje_" + nome] = {"topo": round(float(V[:, 2].max()) + 200, 2)}
        n += len(F)
    g["MEDIDAS"]["penedos"] = {"blocos": len(BLOCOS), "lajes": len(LAJES), "triangulos": n, "topos": med}
