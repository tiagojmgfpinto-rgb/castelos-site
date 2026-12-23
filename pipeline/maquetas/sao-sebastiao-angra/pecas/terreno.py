"""Relevo exterior: o MDT do LiDAR, alisado, com a obra apagada e o solo prolongado por baixo do talude."""
from pathlib import Path

from scipy import ndimage as ndi

from .geo import *  # noqa: F403
from .planta import CONTORNO, MAR

AQUI = Path(__file__).resolve().parents[1]
_L = np.load(AQUI / "dados" / "lidar.npz")
P = 0.5
XS = np.arange(-117, 117.01, P)
YS = np.arange(-137, 97.01, P)
X, Y = np.meshgrid(XS, YS)
_c0, _r0 = int(round((XS[0] + 200) / P)), int(round((YS[0] + 168) / P))
MDT = _L["mdt"][_r0:_r0 + len(YS), _c0:_c0 + len(XS)] / 100.0
MDS = _L["mds"][_r0:_r0 + len(YS), _c0:_c0 + len(XS)] / 100.0


def dentro(g, x=X, y=Y):
    shapely.prepare(g)
    return shapely.contains_xy(g, x, y)


def prolongar(Z, mascara):
    """Enche a máscara com o solo vizinho (harmónico): o chão entra por baixo do muro sem subir com ele."""
    i = ndi.distance_transform_edt(mascara, return_distances=False, return_indices=True)
    W = Z[tuple(i)]
    for s in (6, 4, 3, 2, 1.5, 1, 1, 1):
        B = ndi.gaussian_filter(W, s, mode="nearest")
        W = np.where(mascara, B, Z)
    return W


def bil(Z, x, y):
    c = np.clip((np.asarray(x, float) - XS[0]) / P, 0, len(XS) - 1.001)
    r = np.clip((np.asarray(y, float) - YS[0]) / P, 0, len(YS) - 1.001)
    c0, r0 = c.astype(int), r.astype(int)
    a, b = c - c0, r - r0
    return Z[r0, c0] * (1 - a) * (1 - b) + Z[r0, c0 + 1] * a * (1 - b) + Z[r0 + 1, c0] * (1 - a) * b + Z[r0 + 1, c0 + 1] * a * b


Z = None


def preparar(obras, rocha, planos=()):
    """`obras`: polígono de tudo o que é construção (o chão passa por baixo). `planos`: [(polígono, z)] de chão nivelado
    (fosso, ponte, pátios, estradas), com fronteira exata dada depois pelas classes."""
    global Z
    m = dentro(obras.buffer(1.0))
    Z = prolongar(np.where(np.isfinite(MDT), MDT, 0.0), m)
    liso = ndi.gaussian_filter(Z, 2.5, mode="nearest")
    pouco = ndi.gaussian_filter(Z, 0.8, mode="nearest")
    # a rocha da costa mantém o recorte; relvados e estradas alisam
    costa = ndi.gaussian_filter((Z < 9).astype(float), 3)
    Z = pouco * costa + liso * (1 - costa)
    # os blocos da costa são peças à parte (costa.py): a rocha por baixo fica lisa e um pouco mais funda
    k = dentro(rocha)
    Z = np.where(k & (Z > MAR + 1.2), ndi.gaussian_filter(Z, 2.2, mode="nearest") - .45, Z)
    for g, z in planos:
        k = dentro(g)
        f = zf(z)
        Z[k] = np.vectorize(f)(X[k], Y[k]) if callable(z) else z
    # o mar: o fundo desce depressa por baixo do nível da água, para a linha de costa ser uma só
    fundo = Z < MAR + 0.12
    d = ndi.distance_transform_edt(fundo) * P
    Z = np.where(fundo, MAR - 0.15 - np.minimum(d * 0.5, 3.0), Z)
    # a linha de água fica corrida, sem o degrau das células de 50 cm
    w = np.clip(ndi.gaussian_filter((np.abs(Z - MAR) < .8).astype(float), 1.5) * 1.6, 0, 1)
    Z = Z * (1 - w) + ndi.gaussian_filter(Z, 1.3) * w
    return Z


def z(x, y):
    return float(bil(Z, x, y))
