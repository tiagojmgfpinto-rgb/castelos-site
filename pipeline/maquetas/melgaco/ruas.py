"""Ruas de Melgaço medidas no LiDAR -> dados/ruas.json (0.8, dez. 2026).

Pedido do Tiago (9 dez. 2026), ao ver a 0.7: «continua tudo esquisito, não consigo perceber as ruas nem os passeios.
a pedra do chão. trata isso». Na 0.7 as casas da classe 6 do LiDAR juntavam-se por cima das ruelas (os beirados
quase se tocam) e tapavam a Rua Direita e as travessas; o chão era uma calçada clara igual em todo o lado.

Para cada rua do OSM (residencial, pedonal, de serviço, passeio e escadas) dentro da maqueta e fora do recinto do
castelo: a cada metro do eixo, um perfil de través de ±10 m na grelha de 0,5 m do LiDAR; de cada lado, a largura
livre vai até à primeira célula de edifício (classe 6 a mais de 2 m do chão: casas e muralha). Onde o telhado cobre
o eixo, o eixo desloca-se para o vão livre mais perto (até 3 m). Medianas de 7 metros, mais 0,35 m de cada lado (o
chão continua debaixo dos beirados), e limites por classe (largos e passeios abertos não crescem sem fim).

    python pipeline/maquetas/melgaco/ruas.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))
from kit import chao  # noqa: E402

F = json.loads((AQUI / "dados" / "fontes.json").read_text())
BASE_C, BASE_R = (-37.0, -9.0), 72.0  # como em construir.py
DISCO = shapely.Point(*BASE_C).buffer(BASE_R + 4.0, 64)
# classe do OSM -> (largura mínima, largura máxima, classe do chão)
CLASSES = {"residential": (2.4, 6.5, "calcada"), "pedestrian": (2.0, 6.0, "calcada"), "service": (2.4, 5.0, "calcada"),
           "unknown": (2.0, 4.0, "calcada"), "footway": (1.4, 3.0, "lajeado"), "steps": (1.4, 3.0, "escadas")}
BEIRADO = 0.35
ALCANCE = 10.0


def mascara_edificios():
    lid = np.load(AQUI / "dados" / "lidar.npz")
    xs, ys, passo = chao.grelha(lid)
    h = (lid["mds"].astype(float) - lid["mdt"]) / 100.0
    b = (lid["classe"] == 6) & (h > 2.0)
    b = ndi.binary_opening(b, iterations=1)  # pontos soltos (antenas, beirais isolados) não fecham a rua
    return xs, ys, passo, b


def medir(linha, xs, ys, passo, B, minimo, maximo):
    L = shapely.segmentize(linha, 1.0)
    co = shapely.get_coordinates(L)
    ss = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(co, axis=0).T))])
    sg = np.arange(0, ss[-1] + 1e-6, 1.0)
    if len(sg) < 2:
        return None
    px = np.interp(sg, ss, co[:, 0])
    py = np.interp(sg, ss, co[:, 1])
    t = np.stack([np.gradient(px), np.gradient(py)], 1)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = np.stack([-t[:, 1], t[:, 0]], 1)  # à esquerda
    off = np.arange(-ALCANCE, ALCANCE + 1e-6, 0.25)

    def bloq(x, y):
        c = np.round((x - xs[0]) / passo).astype(int)
        r = np.round((y - ys[0]) / passo).astype(int)
        fora = (c < 0) | (r < 0) | (c >= B.shape[1]) | (r >= B.shape[0])
        return np.where(fora, False, B[np.clip(r, 0, B.shape[0] - 1), np.clip(c, 0, B.shape[1] - 1)])

    P = bloq(px[:, None] + n[:, :1] * off[None], py[:, None] + n[:, 1:] * off[None])  # (amostras, desvios)
    i0 = len(off) // 2
    cen, esq, dir_ = np.zeros(len(sg)), np.zeros(len(sg)), np.zeros(len(sg))
    for k in range(len(sg)):
        livre = ~P[k]
        j = i0
        if not livre[j]:
            # o vão livre mais perto do eixo, até 3 m
            for d in range(1, 13):
                if livre[i0 + d]:
                    j = i0 + d
                    break
                if livre[i0 - d]:
                    j = i0 - d
                    break
        if not livre[j]:
            cen[k], esq[k], dir_[k] = 0.0, minimo / 2, minimo / 2
            continue
        a = j
        while a + 1 < len(off) and livre[a + 1]:
            a += 1
        b = j
        while b - 1 >= 0 and livre[b - 1]:
            b -= 1
        lo, hi = off[b] - 0.125, off[a] + 0.125
        cen[k] = (lo + hi) / 2
        esq[k], dir_[k] = hi - cen[k], cen[k] - lo
    larg = ndi.median_filter(esq + dir_, 7, mode="nearest")
    cen = ndi.median_filter(cen, 7, mode="nearest")
    aberto = larg + 2 * BEIRADO > maximo
    # numa rua aberta de um lado só (largo, passeio ao pé de um muro), a rua encosta ao lado que tem casas
    lado = ndi.median_filter(esq - dir_, 7, mode="nearest")
    w = np.clip(larg + 2 * BEIRADO, minimo, maximo)
    c2 = np.where(aberto, np.where(np.abs(lado) > 2.0, cen - np.sign(lado) * (larg - w) / 2, 0.0), cen)
    c2 = np.clip(ndi.uniform_filter1d(c2, 5, mode="nearest"), -3.0, 3.0)
    w = ndi.uniform_filter1d(w, 3, mode="nearest")
    ex, ey = px + n[:, 0] * c2, py + n[:, 1] * c2
    return {"eixo": np.round(np.column_stack([ex, ey]), 2).tolist(), "largura": np.round(w, 2).tolist()}


def corredor(r):
    """Polígono da rua: quadriláteros de través entre amostras seguidas (largura variável)."""
    e = np.array(r["eixo"])
    w = np.array(r["largura"])
    if len(e) < 2:
        return shapely.Polygon()
    t = np.gradient(e, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    a = e + n * w[:, None] / 2
    b = e - n * w[:, None] / 2
    ps = [shapely.Polygon([a[i], a[i + 1], b[i + 1], b[i]]).buffer(0.02) for i in range(len(e) - 1)]
    return shapely.union_all(ps).buffer(0.3, quad_segs=4).buffer(-0.3, quad_segs=4)


def main():
    xs, ys, passo, B = mascara_edificios()
    sys.path.insert(0, str(AQUI))
    import chao as chao_m  # o chao.py desta maqueta (RECINTO)
    rec = chao_m.RECINTO.buffer(1.0)
    out = []
    for f in F["caminhos"]:
        if f["geometria"]["type"] != "LineString" or f["classe"] not in CLASSES:
            continue
        L = shapely.LineString(f["geometria"]["coordinates"]).intersection(DISCO).difference(rec)
        for p in shapely.get_parts(L):
            if p.geom_type != "LineString" or p.length < 2.0:
                continue
            mn, mx, cl = CLASSES[f["classe"]]
            r = medir(p, xs, ys, passo, B, mn, mx)
            if r is None:
                continue
            r.update({"nome": f.get("nome"), "osm": f["classe"], "chao": cl})
            out.append(r)
    (AQUI / "dados" / "ruas.json").write_text(json.dumps({"fonte": "eixos do OSM (Overture), larguras medidas no "
                                                          "LiDAR 2025 (classe 6 a mais de 2 m)", "ruas": out}))
    for r in out:
        print(f"{(r['nome'] or r['osm'])[:28]:28s} {len(r['eixo']):4d} m  largura {np.median(r['largura']):.1f} m "
              f"({min(r['largura']):.1f}–{max(r['largura']):.1f})")


if __name__ == "__main__":
    main()
