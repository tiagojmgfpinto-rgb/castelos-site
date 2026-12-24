"""Terraço lajeado sobre a casamata da Porta da Coroada (G12) e as casamatas do pátio das Portas do Sol (L02)."""
import numpy as np
import shapely
import shapely.affinity

from . import base as b
from .base import K, CAN, MV, SOM, FER

TERRACO = shapely.Polygon([(-16.6, -305.2), (2.4, -301.6), (3.4, -309.0), (6.2, -320.6), (-1.0, -322.3), (-15.0, -323.6)])
# meio de cada casamata ao longo da cortina de dentro, em metros a norte do arco (Portas do Sol)
SOL = (6.2, 11.2, 16.2, 21.2)


def preparar():
    b.nivelar(TERRACO, b.plano3((-7.0, -304.0, 80.0), (3.0, -304.0, 80.0), (-3.0, -322.0, 79.65)), 0.25)
    b.CHAO.append(("lajeado", TERRACO))
    c = shapely.get_coordinates(TERRACO.segmentize(1.5))
    b.PONTOS += [tuple(p) for p in c]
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
