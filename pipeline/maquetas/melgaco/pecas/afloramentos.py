"""Afloramentos do pátio: 25 lajes de granito com relevo, medidas (d_afloramentos): contorno, altura do degrau e cotas do LiDAR.

Cada laje é uma superfície própria com 12 cm de malha, pousada no chão: patamares separados por diaclases, bordos a prumo do
lado do degrau e a morrer na terra do outro, e a orla enterrada."""
import math

import numpy as np
import shapely
from scipy.spatial import Delaunay

from . import env_planta as ep
from .comum import Malha, degrau, fbm3, ruido3, unit
from .env_materiais import GRAO, criar
from .terreno import bilinear

COR = np.array([0.56, 0.535, 0.515])
FENDAS = {"R1": [((-3.9, -7.0), (-3.9, -16.0), 0.22), ((-9.0, -12.1), (-2.0, -12.9), 0.16), ((-7.4, -7.0), (-6.4, -15.0), 0.14)],
          "R4": [((2.0, -8.6), (12.0, -10.6), 0.14), ((6.2, -5.0), (7.4, -10.8), 0.14)], "R5": [((10.0, -4.2), (14.0, -3.4), 0.14)],
          "R2": [((-10.4, -11.0), (-10.2, -14.2), 0.18)], "R13": [((-16.0, 9.6), (-13.0, 8.4), 0.12)], "R17": [((-9.6, 16.2), (-2.4, 16.0), 0.10), ((-6.0, 13.0), (-5.6, 17.8), 0.10)]}


def _laje(ctx, nome, pol, d, passo, sem):
    alt = d["altura"]
    borda = ep.ondular(pol, 0.26 if pol.area > 6 else 0.14 if pol.area > 3 else 0.06, 0.8, sem)
    borda = max(shapely.get_parts(borda), key=lambda g: g.area)
    ext = borda.buffer(0.22)
    x0, y0, x1, y1 = ext.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1 + passo, passo), np.arange(y0, y1 + passo, passo))
    gx[1::2] += passo / 2
    r = np.random.default_rng(sem)
    gx, gy = gx + r.uniform(-0.25, 0.25, gx.shape) * passo, gy + r.uniform(-0.25, 0.25, gx.shape) * passo
    ok = shapely.contains_xy(ext, gx, gy)
    x, y = gx[ok], gy[ok]
    anel = np.array(shapely.segmentize(ext.exterior, passo * 1.4).coords)[:-1]
    x, y = np.concatenate([x, anel[:, 0]]), np.concatenate([y, anel[:, 1]])
    pts = shapely.points(x, y)
    dist = np.where(shapely.contains_xy(borda, x, y), 1, -1) * shapely.distance(borda.exterior, pts)
    terra = ctx.chao(x, y)
    # topo: o relevo medido, mais as lajes em que a rocha está partida (planos inclinados entre diaclases)
    med = bilinear(ctx.rochas_medidas, x, y)
    n = max(int(pol.area / 2.6), 2)
    sx, sy = r.uniform(x0, x1, n * 3), r.uniform(y0, y1, n * 3)
    rot = math.radians(35)       # as diaclases do pátio correm NO-SE e NE-SO (drone 14)
    u, v = x * math.cos(rot) + y * math.sin(rot), -x * math.sin(rot) + y * math.cos(rot)
    su, sv = sx * math.cos(rot) + sy * math.sin(rot), -sx * math.sin(rot) + sy * math.cos(rot)
    w = 0.30 * (fbm3(x, y, 0, 0.9, 300 + sem) - 0.5)
    D = np.hypot((u[:, None] - su) * 0.38 + w[:, None], (v[:, None] - sv) * 1.35 + w[:, None])
    o = np.argsort(D, 1)
    k = o[:, 0]
    junta = np.take_along_axis(D, o[:, 1:2], 1)[:, 0] - D[np.arange(len(x)), k]
    dz = r.uniform(-0.5, 0.5, n * 3) * min(0.22, alt * 0.36)
    ix, iy = r.normal(0, 0.05, (2, n * 3))
    plano = dz[k] + ix[k] * (x - sx[k]) + iy[k] * (y - sy[k])
    acima = np.maximum(med - terra, 0.0)
    corpo = 0.55 * alt * (0.55 + 0.9 * fbm3(x, y, 0, 2.6, 330 + sem)) + 0.85 * acima
    riscos = fbm3(u * 0.22, v, 0, 0.34, 365 + sem) - 0.5      # a pedra é estriada ao comprido das diaclases
    z = terra + corpo + plano + 0.07 * (fbm3(x, y, 0, 0.40, 360 + sem) - 0.5) * 2 + 0.16 * riscos
    z = np.minimum(z, max(d["cota_max"] + 0.12, terra.max() + 0.05))
    # as fendas
    z = z - np.clip(1 - junta / 0.10, 0, 1) * min(0.09, 0.05 + alt * 0.06) * (fbm3(x, y, 0, 1.1, 370 + sem) > 0.42)
    for a, b, f in FENDAS.get(nome, []):
        df = shapely.distance(shapely.LineString([a, b]), pts) + 0.25 * np.abs(w)
        z = z - np.clip(1 - df / 0.20, 0, 1) * (f + 0.12)
    # bordo: a prumo onde o degrau é alto, a morrer na terra onde é baixo
    lado = fbm3(x, y, 0, 2.2, 390 + sem)
    larg = 0.12 + 0.75 * degrau(lado, 0.42, 0.62) * (1 if alt < 0.6 else 0.7)
    b = np.clip(dist / larg, 0, 1)
    z = terra + np.maximum(z - terra, 0.03) * (b ** 0.6) - 0.02 * (1 - b)
    z = np.where(dist < 0, terra - np.clip(-dist / 0.22, 0, 1) * 0.30, z)
    T = Delaunay(np.column_stack([x, y])).simplices
    cen = np.column_stack([x[T].mean(1), y[T].mean(1)])
    T = T[shapely.contains_xy(ext.buffer(0.01), cen[:, 0], cen[:, 1])]
    V = np.column_stack([x, y, z])
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    inv = fn[:, 2] < 0
    T[inv] = T[inv][:, ::-1]
    fn[inv] *= -1
    N = np.zeros_like(V)
    for c in range(3):
        np.add.at(N, T[:, c], fn)
    N = unit(N)
    # cor: cinzento-acastanhado, líquen claro no alto, terra e musgo nas fendas e na orla
    g = fbm3(x, y, 0, 1.4, 420 + sem)
    cor = COR * (0.80 + 0.42 * g)[:, None]
    fresta = np.clip(1 - junta / 0.10, 0, 1) * 0.12 + np.clip(1 - dist / 0.10, 0, 1) * 0.08 + (1 - N[:, 2]) * 0.30 - 0.5 * riscos
    cor = cor * (1 - np.clip(fresta, -0.15, 0.50))[:, None]
    mu = degrau(ruido3(x, y, 0, 0.8, 440 + sem), 0.66, 0.80) * np.clip(1.2 - np.clip(z - terra, 0, 1) * 2, 0, 1)
    cor = cor * (1 - 0.6 * mu[:, None]) + np.array([0.40, 0.42, 0.26]) * 0.6 * mu[:, None]
    uv = np.column_stack([x + 0.7 * z, y + 0.7 * z]) / 3.2
    return V, N, uv, np.clip(cor / 0.72, 0, 1), T


def construir(ctx):
    criar()
    m = Malha(["rocha_env"])
    for i, (nome, pol, d) in enumerate(ep.AFLORAMENTOS):
        passo = 0.17 if pol.area > 8 else 0.12 if pol.area > 2 else 0.08
        V, N, uv, c, T = _laje(ctx, nome, pol, d, passo, 11 + i)
        m.juntar(V, N, uv, c, T.tolist(), "rocha_env")
    m.objeto("Afloramentos", ctx.MATS, "terreno", ctx.GRUPOS["Terreno"])
    ctx.anotar("afloramentos", pecas=len(ep.AFLORAMENTOS), area_m2=round(float(ep.ROCHA.area), 1), triangulos=len(m.F))
