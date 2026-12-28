"""Praças de Monção: Deu-la-Deu (rotunda com a fonte, relvados, fila de árvores), a praça a poente com os canteiros, o
miradouro com o chafariz e o paiol junto ao Rosal.

As plantas foram lidas na ortofoto de 2025 da DGT e na vista zenital de drone (Joseolgon, 21 set. 2025). O chao.py usa os
polígonos deste módulo para as classes do chão; aqui faz-se só o que tem volume.
"""
import math

import numpy as np
import shapely

from . import avenida
from .base import K, un

# ---- Praça Deu-la-Deu
DEULADEU = shapely.Polygon([(-150, 158), (-140, 165), (-125, 158), (-113, 146), (-98, 143), (-80, 133), (-77, 122), (-82, 95), (-84, 72), (-94, 62),
                            (-104, 70), (-137, 113), (-152, 131)])
RELVADOS = [shapely.Polygon(p) for p in (
    [(-131, 121.5), (-125.5, 131), (-120, 129.5), (-114.6, 112), (-119.5, 109), (-116.5, 104.5), (-111.5, 105), (-108.3, 98), (-114.3, 93.8), (-125.6, 110.5), (-123.5, 114)],
    [(-115.5, 128), (-115, 135.5), (-107.5, 135.5), (-97, 133), (-89, 128.5), (-87.3, 125), (-85.7, 115), (-88.5, 109), (-94.5, 108.6), (-94.5, 118.5), (-94, 124),
     (-102.5, 126.8), (-113, 123)],
    [(-107.3, 92.4), (-109.9, 90.2), (-97.5, 70), (-94, 72)],
    [(-92.5, 91), (-88.7, 91.5), (-87.6, 76), (-91, 76)])]
MIOLO = shapely.Polygon([(-131.5, 121), (-125.5, 131.5), (-116, 131), (-115, 136), (-107, 136), (-96.5, 133.5), (-86, 127.5), (-84, 113), (-84.5, 95), (-86, 76), (-95, 66),
                         (-111, 89.5), (-126, 111)])
ROTUNDA = (-134.0, 147.0)
# filas de árvores do lado poente e do lado norte (drone)
ARVORES = [(-130.5, 119.5), (-127.6, 112.8), (-124.2, 107.2), (-120.6, 101.6), (-117.0, 96.0), (-113.4, 90.4), (-109.8, 84.8), (-106.2, 79.2),
           (-126.5, 133.5), (-121.8, 134.6), (-113.0, 131.8), (-108.2, 134.5), (-101.5, 131.8), (-97.0, 130.2), (-92.6, 126.8), (-90.6, 113.6)]

# ---- praça a poente
POENTE = shapely.Polygon([(-227, 42), (-226.8, 76), (-222.5, 80), (-195, 86), (-190, 74), (-185, 66), (-178.5, 54), (-171, 36), (-163, 27), (-180, 15), (-192, 20), (-219.5, 34.5)])
CANT_RELVA = [shapely.Polygon(p) for p in (
    [(-226.3, 68.5), (-226.3, 76), (-223.3, 78.6), (-220.5, 71.3)], [(-222, 79.2), (-209.5, 82), (-207.8, 76.5), (-218.3, 72.5)],
    [(-206, 82), (-194, 85), (-192.5, 79.3), (-204.5, 77)], [(-203.5, 76), (-192.3, 78.3), (-189.5, 70), (-201.8, 65.3), (-202.2, 70)],
    [(-226.3, 53), (-226.3, 67.3), (-224.5, 67.3), (-219.5, 57.5)], [(-219, 35), (-208.5, 42.3), (-203.5, 36.3), (-210, 31)],
    [(-209, 29.7), (-203, 35.3), (-196.8, 30), (-202.5, 24.5)])]
CANT_TERRA = [shapely.Polygon(p) for p in (
    [(-193, 53), (-184, 58.2), (-180.8, 53), (-189.3, 48)], [(-188.3, 47), (-180, 51.8), (-177.3, 46.3), (-184.3, 41.5)],
    [(-183.5, 40), (-176, 44.5), (-173, 38.8), (-179, 35)], [(-199, 50), (-196.3, 51.3), (-192.7, 46), (-194.5, 44)],
    [(-193.7, 42.5), (-192, 44.2), (-187.7, 38.8), (-189.5, 37.3)], [(-188.3, 36.5), (-186.5, 38.2), (-181.8, 32.5), (-183.5, 31)],
    [(-201.3, 23.7), (-196, 29), (-190.2, 24.3), (-194, 21.5)])]

# ---- miradouro do chafariz
MIRADOURO = shapely.Polygon([(-109.5, 190), (-110.6, 199.6), (-120.35, 205.8), (-131.6, 195.3), (-127, 191)])
CHAFARIZ = (-118.4, 200.0)

# ---- paiol junto à Porta do Rosal: cantos do edifício e do recinto (nuvem e ortofoto)
PAIOL = np.array([(-380.0, 148.0), (-363.6, 154.6), (-360.6, 147.9), (-377.6, 141.6)])
RECINTO = np.array([(-381.0, 151.0), (-363.0, 157.8), (-358.0, 143.6), (-378.4, 136.6)])

EVITAR = [np.array(DEULADEU.exterior.coords)[:-1], np.array(POENTE.exterior.coords)[:-1], np.array(MIRADOURO.exterior.coords)[:-1], RECINTO]


def _nivel(poly):
    c = np.array(poly.exterior.coords)[:-1]
    return float(np.median(K.cota_t(c[:, 0], c[:, 1])))


def _lancil(m, poly, alt, larg, mat, passo=2.0):
    """Lancil à volta de um canteiro, a seguir o chão."""
    p = np.array(shapely.segmentize(shapely.Polygon(poly.exterior).exterior, passo).coords)[:-1]
    if K.area(p) < 0:
        p = p[::-1]
    f, d = K.desvio(p, 0.0, True), K.desvio(p, larg, True)
    z = np.asarray(K.cota_t(p[:, 0], p[:, 1]))
    n = len(p)
    for i in range(n):
        j = (i + 1) % n
        a, b, c, e = f[i], f[j], d[j], d[i]
        m.face([(*a, z[i] - 0.3), (*b, z[j] - 0.3), (*b, z[j] + alt), (*a, z[i] + alt)], mat)
        m.face([(*a, z[i] + alt), (*b, z[j] + alt), (*c, z[j] + alt), (*e, z[i] + alt)], mat)
        m.face([(*e, z[i] + alt), (*c, z[j] + alt), (*c, z[j] - 0.3), (*e, z[i] - 0.3)], mat)


def _anel(m, c, r0, r1, z0, z1, mat, k=36):
    """Murete circular (r0 dentro, r1 fora)."""
    a = np.linspace(0, 2 * math.pi, k, endpoint=False)
    P = lambda r, i, z: (c[0] + r * math.cos(a[i % k]), c[1] + r * math.sin(a[i % k]), z)
    for i in range(k):
        m.face([P(r1, i, z0), P(r1, i + 1, z0), P(r1, i + 1, z1), P(r1, i, z1)], mat)
        m.face([P(r1, i, z1), P(r1, i + 1, z1), P(r0, i + 1, z1), P(r0, i, z1)], mat)
        m.face([P(r0, i, z1), P(r0, i + 1, z1), P(r0, i + 1, z0), P(r0, i, z0)], mat)


def _disco(m, c, r, z, mat, k=36):
    a = np.linspace(0, 2 * math.pi, k, endpoint=False)
    m.face([(c[0] + r * math.cos(t), c[1] + r * math.sin(t), z) for t in a], mat)


def construir():
    CAN, AGU, REL, BRO, LAJ, ALV = range(6)
    mats = ["igreja_cunhal", "agua_tanque", "terrapleno", "bronze", "laje_paiol", "alvenaria_norte"]
    gr = K.GRUPOS["Vila"]
    # rotunda: passeio, canteiro anelar e a fonte com a figura de Deu-la-Deu Martins ao centro
    m = K.Malha()
    x, y = ROTUNDA
    z = float(K.cota_t(x, y))
    zr = [float(K.cota_t(x + 8.4 * math.cos(t), y + 8.4 * math.sin(t))) for t in np.linspace(0, 6.28, 16)]
    z = max(z, float(np.median(zr)))
    _anel(m, ROTUNDA, 6.9, 8.4, z - 0.8, z + 0.16, CAN, 48)
    _anel(m, ROTUNDA, 3.5, 6.9, z - 0.8, z + 0.22, REL, 48)
    _anel(m, ROTUNDA, 3.15, 3.55, z - 0.5, z + 0.75, CAN, 48)
    _disco(m, ROTUNDA, 3.2, z + 0.55, AGU, 48)
    m.cilindro(ROTUNDA, 0.75, z, z + 1.0, CAN, 8)
    m.cilindro(ROTUNDA, 0.45, z + 1.0, z + 2.9, CAN, 8, r1=0.36)
    m.cilindro(ROTUNDA, 0.55, z + 2.9, z + 3.1, CAN, 8)
    m.cilindro(ROTUNDA, 0.30, z + 3.1, z + 4.3, CAN, 8, r1=0.20)  # figura
    m.esfera((x, y, z + 4.5), 0.18, CAN, 8)
    m.objeto("Fonte_Deuladeu", "praca_deuladeu", mats, gr, uv=1.0)
    m = K.Malha()
    for p in RELVADOS:
        _lancil(m, p, 0.12, 0.18, CAN)
    for p in CANT_RELVA:
        _lancil(m, p, 0.10, 0.18, CAN)
    for p in CANT_TERRA:
        _lancil(m, p, 0.35, 0.30, CAN)
    for p in avenida.GOTAS:      # rotunda da EN202 e as duas gotas do largo do baluarte
        _lancil(m, p, 0.14, 0.22, CAN)
    m.objeto("Canteiros", "vila", mats, gr, uv=1.0)
    # chafariz redondo do miradouro (fotografia 51: tanque de cantaria com bordo grosso)
    m = K.Malha()
    z = float(K.cota_t(*CHAFARIZ))
    _anel(m, CHAFARIZ, 2.45, 2.95, z - 0.4, z + 0.85, CAN)
    _anel(m, CHAFARIZ, 2.35, 3.05, z + 0.70, z + 0.88, CAN)
    _disco(m, CHAFARIZ, 2.5, z + 0.5, AGU)
    m.objeto("Chafariz_miradouro", "vila", mats, gr, uv=1.0)
    paiol(mats, LAJ, ALV, CAN)


def paiol(mats, LAJ, ALV, CAN):
    """Casa abobadada com duas águas de laje, dentro de um muro alto (cotas da nuvem: cume a 38,5 m)."""
    m = K.Malha()
    z = _nivel(shapely.Polygon(PAIOL))
    a, b, c, d = PAIOL                     # a-b lado comprido a norte, d-c a sul
    zc, zp = MEDIDAS_PAIOL
    ab, dc = (a + d) / 2, (b + c) / 2      # cumeeira
    bei = 0.35
    m.prisma([d, c, b, a], z - 1.0, zp, ALV, topo=False)
    for p, q, r in ((a, d, ab), (c, b, dc)):
        m.face([(*p, zp), (*q, zp), (*r, zc)], ALV)
    u = un(b - a)
    for p, q in ((a, b), (c, d)):
        s = 1 if p is a else -1
        n = un(p - (ab if p is a else dc))
        e = [p - u * bei * s + n * bei, q + u * bei * s + n * bei]
        t0, t1 = (ab - u * bei, dc + u * bei) if p is a else (dc + u * bei, ab - u * bei)
        ze = zp - 0.2
        f = [(*e[0], ze), (*e[1], ze), (*t1, zc + 0.12), (*t0, zc + 0.12)]
        m.face(f, LAJ)
        m.face([(x, y, w - 0.16) for x, y, w in f][::-1], LAJ)
        m.face([f[0], f[1], (*e[1], ze - 0.16), (*e[0], ze - 0.16)], LAJ)
    # muro do recinto
    R = RECINTO[::-1]
    f, g = K.desvio(R, 0.0, True), K.desvio(R, 0.6, True)
    n = len(R)
    for i in range(n):
        j = (i + 1) % n
        k = 8
        for t in range(k):
            pa, pb = f[i] + (f[j] - f[i]) * t / k, f[i] + (f[j] - f[i]) * (t + 1) / k
            qa, qb = g[i] + (g[j] - g[i]) * t / k, g[i] + (g[j] - g[i]) * (t + 1) / k
            za, zb = (min(float(K.cota_t(*p)) for p in (p0, q0)) for p0, q0 in ((pa, qa), (pb, qb)))
            ha, hb = (MURO_PAIOL[i] + (MURO_PAIOL[j] - MURO_PAIOL[i]) * v / k for v in (t, t + 1))
            m.face([(*pa, za - 1.0), (*pb, zb - 1.0), (*pb, hb), (*pa, ha)], ALV)
            m.face([(*pa, ha), (*pb, hb), (*qb, hb), (*qa, ha)], CAN)
            m.face([(*qa, ha), (*qb, hb), (*qb, zb - 1.0), (*qa, za - 1.0)], ALV)
    m.objeto("Paiol", "paiol", mats, K.GRUPOS["Vila"], uv=1.0)


MEDIDAS_PAIOL = (38.5, 36.8)   # cumeeira e beiral (nuvem; chão do recinto a 33,3 m)
MURO_PAIOL = (37.6, 36.4, 37.5, 38.9)  # topo do muro nos cantos SO, SE, NE, NO (nuvem; a poente encosta ao talude)
