"""Relevo da maqueta a 25 cm (dados/relevo25.npz, LiDAR 2025), limpo debaixo dos muros e dos penedos esculpidos."""
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage as ndi

from . import planta

_R = np.load(Path(__file__).resolve().parents[1] / "dados" / "relevo25.npz")
PASSO, MEIO = float(_R["passo"]), float(_R["meio"])
N = _R["z"].shape[0]
XS = np.linspace(-MEIO, MEIO, N)
Z_BRUTO = _R["z"].astype(float) / 100.0
DIST = _R["dist"].astype(float) / 10.0
VEG = _R["veg"].astype(float) / 10.0
X, Y = np.meshgrid(XS, XS)


def amostra(G, x, y):
    c = np.clip((np.asarray(x, float) + MEIO) / PASSO, 0, N - 1.001)
    r = np.clip((np.asarray(y, float) + MEIO) / PASSO, 0, N - 1.001)
    c0, r0 = np.floor(c).astype(int), np.floor(r).astype(int)
    fc, fr = c - c0, r - r0
    return (G[r0, c0] * (1 - fc) * (1 - fr) + G[r0, c0 + 1] * fc * (1 - fr) + G[r0 + 1, c0] * (1 - fc) * fr + G[r0 + 1, c0 + 1] * fc * fr)


def janela(pol, folga=1.0):
    x0, y0, x1, y1 = pol.bounds
    i = slice(max(np.searchsorted(XS, y0 - folga), 0), np.searchsorted(XS, y1 + folga))
    j = slice(max(np.searchsorted(XS, x0 - folga), 0), np.searchsorted(XS, x1 + folga))
    return i, j


def dentro(pol):
    m = np.zeros((N, N), bool)
    i, j = janela(pol)
    m[i, j] = shapely.contains_xy(pol, X[i, j], Y[i, j])
    return m


def _encher(Z, vazio, barreira):
    """Enche as células vazias com a cota medida mais próxima do mesmo lado do muro (a barreira não se atravessa)."""
    Z = Z.copy()
    falta = vazio & ~barreira
    bom = ~vazio & ~barreira
    val = np.where(bom, Z, 0.0)
    while falta.any():
        w = ndi.convolve(bom.astype(float), np.ones((3, 3)), mode="constant")
        s = ndi.convolve(np.where(bom, val, 0.0), np.ones((3, 3)), mode="constant")
        novo = falta & (w > 0)
        if not novo.any():
            break
        val[novo] = s[novo] / w[novo]
        bom = bom | novo
        falta &= ~novo
    Z[bom] = val[bom]
    return Z


def todos_topos():
    return [*planta.MUROS.values(), planta.PANO_N, planta.RESTO_N, planta.CAPELA_TAB]


def construir(blocos=(), portas=()):
    """Grelha de cotas do chão. blocos: [(nome, planta (polígono), cota)] onde o relevo desce para dentro do penedo
    esculpido; portas: [(ponto, direção para fora, soleira, largura, comprimento, rampa)] corredores diante das bocas."""
    # onde não houve ponto de solo a menos de 40 cm (mato, sombra do laser) o relevo é interpolado: alisa-se
    med = ndi.median_filter(Z_BRUTO, 5)
    fino = ndi.gaussian_filter(Z_BRUTO, 0.6)
    largo = ndi.gaussian_filter(med, 2.2)
    peso = np.clip((ndi.uniform_filter(DIST, 5) - 0.30) / 0.5, 0, 1)
    Z = fino * (1 - peso) + largo * peso
    # debaixo dos muros: tira a cota do topo e enche cada lado com o chão desse lado
    vazio, barr = np.zeros((N, N), bool), np.zeros((N, N), bool)
    todos = {k: planta.poligono(v) for k, v in planta.MUROS.items()}
    for k, p in todos.items():
        larg = 0.30 if p.area / p.length < 0.45 else 0.5
        vazio |= dentro(p.buffer(0.42))
        barr |= dentro(p.buffer(-larg) if not p.buffer(-larg).is_empty else p.buffer(-0.12))
        perto = dentro(p.buffer(1.7))
        vazio |= perto & (DIST > 0.45) & ~dentro(p.buffer(-0.1))
    Zb = ndi.gaussian_filter(Z_BRUTO, 0.6)
    Z = _encher(np.where(vazio, Zb, Z), vazio, barr)
    fundo = ndi.minimum_filter(np.where(barr, 99.0, Z), 9) - 0.6
    Z = np.where(barr, fundo, Z)
    # junto às faces ficam picos (pontos da parede tomados por solo): abertura morfológica
    junto = dentro(shapely.union_all([p.buffer(1.6) for p in todos.values()]).difference(shapely.Point(9, -57).buffer(8))) & ~barr
    Z = np.where(junto, ndi.grey_opening(Z, 9), Z)
    # capela e alicerces: o topo dos muros sai do relevo
    cap = shapely.Polygon(planta.CAPELA)
    anel = cap.buffer(0.45).difference(cap.buffer(-1.35))
    v = dentro(anel)
    Z = _encher(Z, v, dentro(cap.buffer(-0.35).difference(cap.buffer(-0.7))))
    b = dentro(cap.buffer(-0.35).difference(cap.buffer(-0.7)))
    Z[b] = ndi.minimum_filter(np.where(b, 99, Z), 7)[b] - 0.3
    for k, (pts, larg) in planta.ALICERCES.items():
        p = shapely.LineString([q[:2] for q in pts]).buffer(larg / 2 + 0.3, cap_style="square")
        c = shapely.LineString([q[:2] for q in pts]).buffer(0.13, cap_style="flat")
        b = dentro(c)
        Z = _encher(Z, dentro(p), b)
        Z[b] = ndi.minimum_filter(np.where(b, 99, Z), 5)[b] - 0.15
    # nenhum chão por cima do coroamento
    for t in todos_topos():
        for a, b in zip(t[:-1], t[1:]):
            q = shapely.make_valid(shapely.Polygon([a[:2], b[:2], b[2:4], a[2:4]])).buffer(0.06)
            i, j = janela(q, 0.5)
            m = shapely.contains_xy(q, X[i, j], Y[i, j])
            Z[i, j] = np.where(m, np.minimum(Z[i, j], min(a[4], b[4]) - 0.28), Z[i, j])
    # penedos esculpidos: o relevo desce para dentro deles
    for nome, pol, cota in blocos:
        i, j = janela(pol)
        d = shapely.distance(pol.exterior, shapely.points(X[i, j].ravel(), Y[i, j].ravel())).reshape(X[i, j].shape)
        d = np.where(shapely.contains_xy(pol, X[i, j], Y[i, j]), d, 0)
        w = np.clip(d / 0.5, 0, 1)
        c_ = cota(X[i, j], Y[i, j]) if callable(cota) else cota
        Z[i, j] = np.where(w > 0, Z[i, j] * (1 - w) + np.minimum(Z[i, j], c_) * w, Z[i, j])
    # tanques abertos na rocha
    for t in planta.TANQUES:
        p = shapely.Polygon(t["pol"])
        fora_ = dentro(p.buffer(1.1)) & ~dentro(p.buffer(0.05))
        Z[fora_] = np.maximum(Z[fora_], t["bordo"] - 0.35)
        Z[dentro(p)] = t["agua"] - 0.8
    # corredores das portas
    for p, n, sole, larg, comp, rampa in portas:
        t = np.array([-n[1], n[0]])
        S = (X - p[0]) * t[0] + (Y - p[1]) * t[1]
        D = (X - p[0]) * n[0] + (Y - p[1]) * n[1]
        lado = np.maximum(np.abs(S) - larg / 2, 0)
        sel = (D > -1.6) & (D < comp) & (lado < 2.0)
        alvo = sole - 0.04 + rampa * np.maximum(D, 0)
        Z = np.where(sel, np.minimum(Z, alvo + 3.0 * lado), Z)
        enche = (D > -1.6) & (D < min(comp, 2.5)) & (lado < 0.3)   # e sobe onde o chão ficou abaixo da soleira
        Z = np.where(enche, np.maximum(Z, sole - 0.10 - 0.28 * np.maximum(D, 0)), Z)
    return Z
