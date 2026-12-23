"""Peças leves (L09): os candeeiros verdes do largo e da ponte de São Francisco (G-009, G-015, F27) e as caixas dos
projetores pousadas no fosso; e o largo de São Francisco, que na ortofoto é todo de lajeado claro."""
import numpy as np
import shapely

from . import base as b
from .base import K, MV, VID, FER, MET

CANDEEIROS = [(145.6, -213.4), (122.6, -285.2), (157.6, -296.4), (74.5, -141.5)]
PROJETORES = [(83.0, -212.4, 0.5), (97.9, -203.8, 0.5), (113.8, -195.6, 0.5), (126.0, -189.9, 0.5), (149.7, -176.5, 0.45), (163.4, -170.8, 0.45)]   # x, y, rumo (V03)
# largo e estacionamento, com o contorno lido na ortofoto de 2025
LARGO = shapely.Polygon([(113.5, -279), (133, -280), (138, -279), (146, -280), (149, -285), (162, -290), (165, -296), (161, -303), (163, -315), (175, -326),
                         (170, -333), (146, -322), (138, -324), (118, -343), (92, -340), (92, -318), (101, -299), (110, -293)]).buffer(-3).buffer(6, quad_segs=6).buffer(-3, quad_segs=6)


def preparar():
    b.CHAO.append(("calcada", LARGO))


def construir():
    m = K.Malha()
    for x, y in CANDEEIROS:
        z = float(K.cota_t(x, y))
        b.cilindro(m, (x, y), 0.13, z - 0.4, z + 0.8, MV, k=10, r1=0.09)
        b.cilindro(m, (x, y), 0.05, z + 0.8, z + 3.7, MV, k=8)
        b.cilindro(m, (x, y), 0.12, z + 3.7, z + 3.78, MV, k=8)
        b.cilindro(m, (x, y), 0.13, z + 3.78, z + 4.2, VID, k=6, r1=0.21)
        b.cilindro(m, (x, y), 0.26, z + 4.2, z + 4.45, MV, k=6, r1=0.04)
    for x, y, az in PROJETORES:
        z = float(K.cota_t(x, y))
        u = (np.cos(az), np.sin(az))
        m.caixa((x, y), u, 0.62, 0.42, z - 0.3, z + 0.42, FER)
        m.caixa((x, y), u, 0.66, 0.46, z + 0.42, z + 0.46, MET)
    b.objeto(m, "Candeeiros_Projetores", "pontes", "Portas", uv=2.0)
    K.MEDIDAS["leves"] = {"candeeiros": len(CANDEEIROS), "projetores": len(PROJETORES)}
