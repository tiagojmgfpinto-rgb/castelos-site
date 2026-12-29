"""Afloramentos do pátio: 25 lajes de granito com relevo, medidas (d_afloramentos): contorno, altura do degrau e cotas do LiDAR.

Cada laje é uma superfície própria com 12 cm de malha, pousada no chão: patamares separados por diaclases, bordos a prumo do
lado do degrau e a morrer na terra do outro, e a orla enterrada."""
import math

import numpy as np
import shapely
from scipy.spatial import Delaunay

from . import env_planta as ep
from . import vila
from .comum import Malha, degrau, fbm3, ruido3, unit
from .env_materiais import GRAO, criar
from .terreno import bilinear

COR = np.array([0.535, 0.505, 0.48])
FENDAS = {"R1": [((-3.9, -7.0), (-3.9, -16.0), 0.22), ((-9.0, -12.1), (-2.0, -12.9), 0.16), ((-7.4, -7.0), (-6.4, -15.0), 0.14)],
          "R4": [((2.0, -8.6), (12.0, -10.6), 0.14), ((6.2, -5.0), (7.4, -10.8), 0.14)], "R5": [((10.0, -4.2), (14.0, -3.4), 0.14)],
          "R2": [((-10.4, -11.0), (-10.2, -14.2), 0.18)], "R13": [((-16.0, 9.6), (-13.0, 8.4), 0.12)], "R17": [((-9.6, 16.2), (-2.4, 16.0), 0.10), ((-6.0, 13.0), (-5.6, 17.8), 0.10)]}


def _laje(ctx, nome, pol, d, passo, sem, rumo=-38, banda=1.15, cor0=COR):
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
    # topo: o relevo medido, mais as bancadas em que a rocha está partida: correm ao comprido das diaclases e inclinam para SO,
    # cada uma acaba num degrau vivo sobre a seguinte (fotografias 28, 42; drone 14)
    med = bilinear(ctx.rochas_medidas, x, y)
    rot = math.radians(rumo)
    u, v = x * math.cos(rot) + y * math.sin(rot), -x * math.sin(rot) + y * math.cos(rot)
    w = 0.9 * (fbm3(x, y, 0, 2.4, 300 + sem) - 0.5) + 0.22 * (fbm3(x, y, 0, 0.5, 305 + sem) - 0.5)
    vv = (v + w * 1.3) / banda
    faixa_ = np.floor(vv)
    frac = vv - faixa_
    ru = np.random.default_rng(900 + sem).uniform(0, 1, (400, 60))
    ii = faixa_.astype(int) % 400
    # travessas: cada bancada parte-se de comprido a comprido em sítios diferentes
    uu = (u + 0.5 * w) / (banda * 2.1) + ru[ii, 0] * 7
    tr = np.floor(uu)
    fu = uu - tr
    jj = tr.astype(int) % 59 + 1
    r2 = np.random.default_rng(1900 + sem).uniform(0, 1, (400, 60))
    # cada placa é um plano: inclina uns graus para SO e está um pouco mais acima ou abaixo do que as vizinhas
    dz = (ru[ii, jj] - 0.5) * min(0.22, 0.06 + alt * 0.20)
    passo_z = min(0.20, 0.07 + alt * 0.13)
    plano = dz + passo_z * (0.6 + 0.8 * r2[ii, jj]) * (0.5 - frac) + 0.10 * (r2[jj, ii % 60] - 0.5) * (fu - 0.5)
    junta = np.minimum(np.minimum(frac, 1 - frac) * banda, np.minimum(fu, 1 - fu) * banda * 2.1)
    acima = np.clip(med - terra, 0.0, 0.55)
    corpo = (0.20 if "cota_max" in d else 0.55) * alt * (0.5 + 1.0 * fbm3(x, y, 0, 3.2, 330 + sem)) + 0.75 * acima
    riscos = fbm3(u * 0.25, v, 0, 0.30, 365 + sem) - 0.5      # a pedra é estriada ao comprido das diaclases
    z = terra + corpo + plano + 0.05 * (fbm3(x, y, 0, 0.35, 360 + sem) - 0.5) + 0.04 * riscos
    z = np.minimum(z, max(d["cota_max"] + 0.15, terra.max() + 0.05)) if "cota_max" in d else z
    # as fendas
    z = z - np.clip(1 - junta / 0.07, 0, 1) * min(0.10, 0.05 + alt * 0.08) * degrau(fbm3(x, y, 0, 1.4, 370 + sem), 0.40, 0.50)
    for a, b, f in FENDAS.get(nome, []):
        df = shapely.distance(shapely.LineString([a, b]), pts) + 0.25 * np.abs(w)
        z = z - np.clip(1 - df / 0.20, 0, 1) * (f + 0.12)
    # bordo: a prumo onde o degrau é alto, a morrer na terra onde é baixo
    lado = fbm3(x, y, 0, 2.2, 390 + sem)
    larg = 0.15 + 0.95 * degrau(lado, 0.36, 0.60)
    b = np.clip(dist / larg, 0, 1)
    z = terra + np.maximum(z - terra, -0.05) * b - 0.02 * (1 - b)      # onde a laje mergulha, a terra passa por cima dela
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
    # cor: cinzento-acastanhado, placas claras de líquen, escuro nas fendas e musgo na orla
    g = fbm3(x, y, 0, 1.4, 420 + sem)
    fino = fbm3(x, y, z, 0.32, 425 + sem)
    cor = cor0 * (0.72 + 0.36 * g + 0.36 * (fino - 0.5))[:, None]
    fresta = np.clip(1 - junta / 0.06, 0, 1) * 0.28 * degrau(fbm3(x, y, 0, 1.4, 370 + sem), 0.40, 0.50) + (1 - N[:, 2]) * 0.42 - 0.5 * riscos
    cor = cor * (1 - np.clip(fresta, -0.15, 0.55))[:, None]
    li = degrau(ruido3(x, y, z, 0.42, 445 + sem), 0.70, 0.78) * degrau(N[:, 2], 0.6, 0.9)
    cor = cor * (1 - 0.45 * li[:, None]) + np.array([0.70, 0.70, 0.67]) * 0.45 * li[:, None]
    mu = degrau(ruido3(x, y, 0, 0.8, 440 + sem), 0.62, 0.78) * np.clip(1.2 - np.clip(z - terra, 0, 1) * 2, 0, 1)
    cor = cor * (1 - 0.6 * mu[:, None]) + np.array([0.36, 0.38, 0.23]) * 0.6 * mu[:, None]
    # arestas vivas: cada triângulo leva sobretudo a sua normal
    i = T.ravel()
    Nf = np.repeat(unit(fn), 3, 0)
    N = unit(0.30 * N[i] + 0.70 * Nf)
    V, cor, x, y, z = V[i], cor[i], x[i], y[i], z[i]
    T = np.arange(len(i)).reshape(-1, 3)
    uv = np.column_stack([u[i], v[i] + 0.8 * z]) / 3.2        # as fendas da textura correm com as diaclases
    return V, N, uv, np.clip(cor / 0.72, 0, 1), T


# penedos à vista fora do pátio: taludes N e E (taludes.nota da fotogrametria; drone 03, 14; 66, 77, 78) e o pé da muralha a
# norte da Porta de Baixo (68, 73)
FORA = [("N1", [(-3.6, 36.9), (-0.5, 36.4), (3.0, 37.2), (3.4, 39.6), (0.6, 41.0), (-3.2, 40.0)], 1.1, 10, 1.25),
        ("N2", [(3.9, 38.9), (5.4, 36.4), (7.6, 34.0), (9.8, 33.0), (10.2, 35.2), (8.2, 38.4), (5.6, 41.2)], 1.0, -50, 1.2),
        ("N3", [(10.8, 30.4), (12.6, 28.0), (13.8, 28.4), (12.8, 31.0), (11.4, 32.0)], 0.6, -50, 0.9),
        ("E1", [(27.8, 7.0), (30.2, 6.0), (33.0, 5.0), (33.6, 7.4), (31.0, 8.6), (28.6, 8.9)], 0.9, -20, 1.0),
        ("P1", [(-95.8, 6.6), (-94.6, 3.6), (-92.4, 4.0), (-90.4, 9.0), (-88.6, 14.6), (-86.6, 20.6), (-88.4, 21.6), (-91.0, 16.8), (-93.8, 11.4)], 1.3, 70, 1.2),
        ("P2", [(-97.6, 9.0), (-96.0, 8.4), (-95.2, 10.4), (-96.6, 11.4)], 0.6, 60, 0.7)]


def construir(ctx):
    criar()
    m = Malha(["rocha_env"])
    for i, (nome, pol, d) in enumerate(ep.AFLORAMENTOS):
        passo = 0.15 if pol.area > 8 else 0.11 if pol.area > 2 else 0.08
        V, N, uv, c, T = _laje(ctx, nome, pol, d, passo, 11 + i)
        m.juntar(V, N, uv, c, T.tolist(), "rocha_env")
    livre = ep.DISCO.buffer(-0.4).difference(shapely.union_all([ctx.cerca.buffer(0.05), vila.planta(0.0)]))
    for i, (nome, p, alt, rumo, banda) in enumerate(FORA):
        for g in shapely.get_parts(shapely.Polygon(p).buffer(0).intersection(livre)):
            if g.geom_type == "Polygon" and g.area > 1:
                V, N, uv, c, T = _laje(ctx, nome, g, {"altura": alt}, 0.16, 61 + i, rumo, banda)
                m.juntar(V, N, uv, c, T.tolist(), "rocha_env")
    m.objeto("Afloramentos", ctx.MATS, "terreno", ctx.GRUPOS["Terreno"])
    ctx.anotar("afloramentos", pecas=len(ep.AFLORAMENTOS), area_m2=round(float(ep.ROCHA.area), 1), triangulos=len(m.F))
