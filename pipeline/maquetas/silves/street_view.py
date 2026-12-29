"""Correções lidas no Street View (29 dez. 2026) e medidas na nuvem do LiDAR de 2024: escadaria da rua da Porta do Sol e fossa ao lado
do passadiço norte das escavações. O arco de fora da Porta da Traição está no traicao.py e a faixa vinho da Sé no se.py."""
import numpy as np
import shapely

from formas import caixa, face_n

# escadaria da rua da Porta do Sol (jun. 2014): 25 degraus de calçada com cordão de pedra; a nuvem dá 31,33 a 35,27 m em 11,5 m
A = np.array([-0.3762, 0.9265])                 # sentido da subida
S0, Z_PE, N, PASSO, ESPELHO = -130.4, 31.30, 25, 0.46, 0.158
ESC_PL = shapely.Polygon([(-71.1, -170.5), (-65.5, -168.5), (-64.6, -160.0), (-65.6, -153.5), (-72.2, -155.5), (-71.2, -159.5)]).buffer(0.35, join_style="mitre")
_T = np.array([-A[1], A[0]])


def _faixa(s0, s1):
    return shapely.Polygon([A * s0 - _T * 200, A * s0 + _T * 200, A * s1 + _T * 200, A * s1 - _T * 200])


ESC_PL = ESC_PL.intersection(_faixa(S0, S0 + N * PASSO))

# fossa rebocada a nascente do passadiço norte (jul. 2014): na nuvem, fundo a 51,4 m e bordo a 52,2 m
FOSSA = shapely.Polygon([(26.62, -4.85), (27.68, -4.85), (27.72, 0.95), (27.55, 1.25), (26.95, 1.32), (26.66, 1.10)])
Z_FUNDO, ESP_BORDO = 51.42, 0.20


def buraco():
    return FOSSA.buffer(ESP_BORDO - 0.06, join_style="mitre")


def nos_terreno(passo=0.4):
    out = []
    for g in (ESC_PL.buffer(0.8), FOSSA.buffer(0.9)):
        x0, y0, x1, y1 = g.bounds
        X, Y = np.meshgrid(np.arange(x0, x1, passo), np.arange(y0, y1, passo))
        k = shapely.contains_xy(g, X, Y)
        out.append(np.stack([X[k], Y[k]], 1))
    return np.vstack(out)


def terreno(X, Y, Z):
    """O chão passa por baixo dos degraus (a nuvem dá a rampa que os une)."""
    s = X * A[0] + Y * A[1]
    k = shapely.contains_xy(ESC_PL.buffer(-0.2), X, Y)
    return np.where(k, np.minimum(Z, Z_PE + (s - S0) / PASSO * ESPELHO - 0.28), Z)


def escadaria(m):
    for i in range(N):
        s, z = S0 + i * PASSO, Z_PE + (i + 1) * ESPELHO
        for a, b, mt, dz in ((s, s + 0.13, "degrau_rua", 0.0), (s + 0.13, s + PASSO + (0.02 if i < N - 1 else 0.0), "calcada", -0.008)):
            for g in shapely.get_parts(ESC_PL.intersection(_faixa(a, b))):
                if g.geom_type == "Polygon" and g.area > 0.01:
                    caixa(m, np.array(g.exterior.coords)[:-1], z - 0.45, z + dz, mt)


def fossa(m, chao):
    """Paredes de terra rebocada, fundo de terra e bordo gasto, à cota do chão."""
    p = np.array(shapely.geometry.polygon.orient(FOSSA).exterior.coords)[:-1]
    q = np.array(shapely.geometry.polygon.orient(FOSSA.buffer(ESP_BORDO, join_style="mitre")).exterior.coords)[:-1]
    q = np.array([q[np.argmin(np.hypot(*(q - a).T))] for a in p])
    z = np.array([max(chao(*b), Z_FUNDO + 0.1) + 0.03 for b in q])
    for i in range(len(p)):
        j = (i + 1) % len(p)
        t = p[j] - p[i]
        n = np.array([-t[1], t[0], 0.0])
        face_n(m, [(*p[i], Z_FUNDO), (*p[j], Z_FUNDO), (*p[j], z[j]), (*p[i], z[i])], n, "taipa")
        face_n(m, [(*p[i], z[i]), (*p[j], z[j]), (*q[j], z[j]), (*q[i], z[i])], (0, 0, 1), "taipa")
        face_n(m, [(*q[i], z[i] - 0.3), (*q[j], z[j] - 0.3), (*q[j], z[j]), (*q[i], z[i])], -n, "taipa")
    face_n(m, [(*a, Z_FUNDO) for a in p], (0, 0, 1), "terra")


def construir(Malha, pai_rua, pai_fossa, chao):
    m = Malha(["degrau_rua", "calcada"])
    escadaria(m)
    m.objeto("escadaria_porta_sol", None, pai_rua, uv=2.0, recalc=False)
    m = Malha(["taipa", "terra"])
    fossa(m, chao)
    m.objeto("fossa_escavacoes", "escavacoes", pai_fossa, uv=2.0, recalc=False)
    return {"escadaria": {"degraus": N, "de": Z_PE, "a": round(Z_PE + N * ESPELHO, 2)}, "fossa": {"fundo": Z_FUNDO, "planta_m2": round(FOSSA.area, 1)}}
