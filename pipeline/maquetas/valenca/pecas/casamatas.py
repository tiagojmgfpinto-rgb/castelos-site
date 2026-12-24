"""Terraço lajeado sobre a casamata da Porta da Coroada (G12) e as casamatas do pátio das Portas do Sol (L02)."""
import numpy as np
import shapely
import shapely.affinity

from . import base as b
from .base import K, CAN, MV, SOM, FER

TERRACO = shapely.Polygon([(-15.2, -305.32), (-4.55, -305.55), (-4.05, -303.98), (3.0, -302.35), (3.6, -309.0), (6.2, -320.6), (-1.0, -322.3), (-15.0, -323.6)])
# meio de cada casamata ao longo da cortina de dentro, em metros a norte do arco (Portas do Sol)
SOL = (6.2, 11.2, 16.2, 21.2)


def preparar():
    global TERRACO
    from . import escarpas
    # a sul, o lajeado encosta à capa do pano da porta
    e = next(e for e in escarpas.ESC if e["id"] == "e000")
    q0, a0 = np.array(e["linha"], float), np.clip(np.array(e["aresta"], float), -2.0, 1.0)
    c = lambda p: np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])  # noqa: E731
    q = K.densificar(q0, 1.0)
    a = np.interp(c(q), c(q0), a0)
    k = (q[:, 0] > -26) & (q[:, 0] < 24) & (q[:, 1] < -312)
    costas = K.desvio(q[k], 0.56 - a[k])
    corte = shapely.Polygon(np.vstack([costas, [(costas[-1][0], -300), (costas[0][0], -300)]]))
    # a norte, o mesmo com o muro de dentro: bordo direito (V07 perto 1)
    e = next(e for e in escarpas.ESC if e["id"] == "e033")
    q1, a1 = np.array(e["linha"], float), np.array(e["aresta"], float)
    costas = K.desvio(q1, 0.56 - a1)
    corte = corte.intersection(shapely.Polygon(np.vstack([costas, [(costas[-1][0], -335), (costas[0][0], -335)]])))
    TERRACO = shapely.Polygon([(-15.3, -300), (3.2, -300), (3.6, -309.0), (6.2, -320.0), (6.6, -330), (-15.0, -330)]).intersection(corte.buffer(0))


def assentar(tiras):
    """O lajeado acaba na aresta de dentro das capas verdadeiras (depois de afinadas na nuvem): corta-se pelas barreiras do campo."""
    global TERRACO
    g = TERRACO.buffer(0.35, join_style="mitre").intersection(shapely.box(-15.3, -340, 90, -290)).difference(tiras)
    TERRACO = max(shapely.get_parts(g.difference(shapely.box(7.5, -340, 90, -290))), key=lambda p: p.area)
    print("  terraço da Coroada:", round(TERRACO.area, 1), [round(v, 1) for v in TERRACO.bounds])
    b.nivelar(TERRACO, b.plano3((-7.0, -305.0, 80.0), (3.0, -305.0, 80.0), (-3.0, -322.0, 79.65)), 0.25)
    b.CHAO.append(("terraco", TERRACO))
    b.PONTOS += [tuple(p) for p in shapely.get_coordinates(TERRACO.segmentize(1.5))]
    b.PONTOS += [tuple(p) for p in shapely.get_coordinates(TERRACO.buffer(0.5, join_style="mitre").segmentize(1.5))]
    b.evitar(TERRACO)


def construir():
    from . import portas
    ch = ("sol", "dentro")
    if ch not in portas.FRONT:
        return
    o, n, inc = portas.FRONT[ch]
    z = portas.VAOS[ch]["p"][2]
    m = K.Malha()
    f = portas.FaceT(m, o, n, inc, z)
    caixa = shapely.box
    lado = 1 if (f.u @ np.array([0.5, 0.866])) > 0 else -1
    for s in SOL:
        c = lado * s
        q = f.o + f.u * c
        z0 = float(K.cota_t(*(q + f.n * 0.9)))
        p = b.arco(c, z0 - 0.2, 0.62, 1.85, k=10, ry=0.30)
        f.extrudir(p.buffer(0.24, join_style="mitre").difference(p).intersection(caixa(-99, z0 - 0.2, 99, 999)), -0.05, 0.10, CAN)
        f.extrudir(p, -0.05, 0.03, MV)
        f.extrudir(caixa(c - 0.02, z0, c + 0.02, z0 + 1.85), 0.03, 0.045, SOM)
        for dx in (1.75,):
            v = caixa(c + dx - 0.42, z0 + 0.95, c + dx + 0.42, z0 + 1.95)
            f.extrudir(v.buffer(0.18, join_style="mitre").difference(v), -0.05, 0.08, CAN)
            f.extrudir(v, -0.05, 0.02, SOM)
            f.grade(v, 0.06)
        ov = shapely.affinity.scale(shapely.Point(c, z0 + 3.15).buffer(0.5, quad_segs=6), 1.0, 0.62)
        f.extrudir(ov.buffer(0.16).difference(ov), -0.05, 0.09, CAN)
        f.extrudir(ov, -0.05, 0.02, SOM)
    b.objeto(m, "Casamatas_Sol", "portas_sol", "Portas", uv=2.5)
    K.MEDIDAS["terraco_coroada"] = {"area_m2": round(TERRACO.area, 1)}
