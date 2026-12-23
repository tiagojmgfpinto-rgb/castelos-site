"""Ruínas do castelo (G13): o fosso seco com a contraescarpa de pedra, o núcleo com as bases de três torres redondas
ocas, os alicerces a poente e a norte e o passadiço metálico a sul. Só o que a nuvem de pontos, a ortofoto, G-159 e
G-171 mostram: nada de merlões nem de paredes altas. Traçado em dados/castelo.json (tirado da nuvem)."""
import json
import math

import numpy as np
import shapely
from scipy import ndimage as ndi

from . import base as b
from . import natural
from .base import K, MET, MDC, SOL, TOS

Pg = shapely.Polygon
D = {}
ESP = 1.0
PASSA = [(-131.0, -24.0), (-122.5, -28.0), (-83.5, -42.0), (-70.2, -47.5), (-62.0, -33.0)]
ZPAS = [761.05, 761.28, 761.25, 761.22, 760.0]
RAMOS = [([(-122.5, -28.0), (-117.8, -21.3)], [761.28, 761.38]), ([(-83.5, -42.0), (-86.3, -37.0)], [761.25, 761.3])]


def _ler():
    if D:
        return
    d = json.loads((K.AQUI / "dados" / "castelo.json").read_text())
    ce = np.array(d["contraescarpa"])
    circ = lambda c, r: shapely.Point(c).buffer(r, quad_segs=8)
    nuc = shapely.union_all([Pg(d["nucleo"])] + [circ(t["c"], t["r"]) for t in d["torres"]] + [circ(d["ressalto_sudeste"]["c"], d["ressalto_sudeste"]["r"])])
    nuc = nuc.buffer(0.4, join_style="mitre").buffer(-0.4, join_style="mitre")
    ocos = [circ(t["c"], t["oco"]) for t in d["torres"]]
    aros = [circ(t["c"], t["r"] - 0.02).difference(o) for t, o in zip(d["torres"], ocos)]
    fosso = Pg(ce).difference(nuc)
    fora = shapely.LineString(ce)
    D.update(ce=ce, nuc=nuc, ocos=ocos, fosso=fosso, muros=d["muros"],
             bandas=[Pg(ce).buffer(ESP, join_style="mitre").difference(Pg(ce)).intersection(fora.buffer(ESP + 0.05, cap_style="flat", join_style="mitre")),
                     nuc.difference(nuc.buffer(-ESP, join_style="mitre")).difference(shapely.union_all(aros + ocos))],
             aros=aros, topos=[t["topo"] for t in d["torres"]])
    D["bandas"] += aros


def cortar():
    _ler()
    b.CORTES.append(Pg(D["ce"]).buffer(4.5))   # os panos que o tracar.py tirou do relevo do castelo


def preparar():
    _ler()
    baixo = shapely.union_all([D["fosso"]] + D["ocos"])
    # só junto às linhas dos muros: de cada lado, a cota a 1,3 m do muro passa até à face
    linhas = shapely.union_all([shapely.LineString(D["ce"]), D["nuc"].exterior] + [o.exterior for o in D["ocos"]])

    def f(X, Y, Z):
        x0, y0, x1, y1 = linhas.buffer(4).bounds
        c0, c1 = np.searchsorted(K.LXS, [x0, x1])
        r0, r1 = np.searchsorted(K.LYS, [y0, y1])
        sl = (slice(r0, r1), slice(c0, c1))
        P = shapely.points(X[sl].ravel(), Y[sl].ravel())
        d = shapely.distance(linhas, P).reshape(X[sl].shape)
        em = shapely.contains(baixo.buffer(ESP / 2), P).reshape(d.shape)   # a passagem fica a meio do muro
        novo = Z[sl].copy()
        for lado in (em, ~em):
            bom = lado & (d >= 1.3)
            i = ndi.distance_transform_edt(~bom, return_distances=False, return_indices=True)
            q = lado & (d < 1.3)
            novo[q] = Z[sl][tuple(i)][q]
        Z[sl] = novo
    b.EDICOES.append(f)
    bandas = shapely.union_all(D["bandas"])
    b.BURACOS.append(bandas.buffer(-0.08))
    b.DENSOS.append(linhas.buffer(1.8))
    b.DENSOS.append(shapely.union_all([Pg(g["anel"]) for g in D["muros"]]).buffer(0.8))
    b.CHAO.append(("relva", D["fosso"].buffer(1.5)))
    # interior de saibro com erva rala, sem manchas recortadas (G-159, G-171)
    natural.TINTAS.append((D["nuc"].buffer(1.0), "#857d66", 0.65))
    natural.TINTAS.append((Pg(D["ce"]).buffer(14).difference(D["nuc"]), "#7f7862", 0.45))


def _acaso(x, y):
    """Número entre 0 e 1 próprio de cada sítio (0,2 m), igual para as duas peças que lá se encontram."""
    v = np.sin(np.round(np.asarray(x) * 5) * 12.9898 + np.round(np.asarray(y) * 5) * 78.233) * 43758.5453
    return float(v - np.floor(v))


# pedra solta: os montes que se veem na ortofoto de 2025 e em G-159 (a sul do fosso, junto às torres e a poente)
ENTULHO = [([(-121, -43.5), (-108, -46.5), (-97, -50.5), (-94, -55), (-104, -55.5), (-115, -49.5)], 95), ([(-98, -56), (-82, -56.5), (-79, -61), (-95, -60.5)], 60),
           ([(-80, 3), (-74, 3), (-73, -5), (-79, -3)], 22), ([(-98, 18), (-84, 16), (-85, 10), (-95, 9)], 30), ([(-136, -13), (-130, -4), (-126, -11), (-131, -16)], 26),
           ([(-150, -15), (-145, -14), (-146, -25), (-150, -26)], 16), ([(-94, -14), (-91, -14), (-91, -17), (-94, -17)], 7), ([(-79, -14), (-74, -11), (-73, -18), (-77, -20)], 14)]


def entulho(m):
    rng = np.random.default_rng(1810)
    fora = shapely.union_all(D["bandas"] + [Pg(g["anel"]).buffer(0) for g in D["muros"]]).buffer(0.5)
    v0 = np.array([(a, c, d) for a in (-1, 1) for c in (-1, 1) for d in (-1, 1)], float)
    fs = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    n = 0
    for pol, quantas in ENTULHO:
        g = Pg(pol)
        x0, y0, x1, y1 = g.bounds
        k = 0
        for _ in range(quantas * 6):
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
            if k >= quantas or not g.contains(shapely.Point(x, y)) or fora.contains(shapely.Point(x, y)):
                continue
            k += 1
            t = rng.lognormal(-0.95, 0.35)                              # meio lado: 0,25 a 0,7 m
            v = v0 * np.array([t, t * rng.uniform(0.5, 0.9), t * rng.uniform(0.4, 0.75)]) * rng.uniform(0.75, 1.15, (8, 3))
            a, i = rng.uniform(0, 2 * math.pi), rng.normal(0, 0.25)
            v = v @ np.array([[1, 0, 0], [0, math.cos(i), math.sin(i)], [0, -math.sin(i), math.cos(i)]])
            v = v @ np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1]])
            z = float(K.cota_t(x, y)) + 0.10
            for f in fs:
                m.face([(x + v[j, 0], y + v[j, 1], z + v[j, 2]) for j in f], SOL)
        n += k
    K.MEDIDAS["castelo"] = {"pedras_soltas": n, "torres": len(D["topos"])}


def construir():
    b.evitar(Pg(D["ce"]).buffer(1.0))
    m = K.Malha()
    # muros: do fundo do fosso até ao terreno de trás, sempre baixos
    for k, g in enumerate(D["bandas"]):
        for p in shapely.get_parts(g):
            if p.geom_type != "Polygon" or p.area < 0.2:
                continue
            p = shapely.segmentize(p, 1.3)
            q = shapely.get_coordinates(p)
            w = np.array([[K.cota_t(x + dx, y + dy) for dx in (-1.5, 0, 1.5) for dy in (-1.5, 0, 1.5)] for x, y in q])
            alto, fundo = w.max(1), w.min(1)
            ch = {tuple(np.round(c, 5)): (float(a), float(e)) for c, a, e in zip(q, alto, fundo)}
            z1 = lambda x, y: ch[tuple(np.round((x, y), 5))][0] + 0.05 + 0.5 * _acaso(x, y) ** 2     # topo irregular: fiadas caídas
            if k >= 2:   # bases das torres: coroa de pedra cheia, nivelada
                z1 = lambda x, y, z=D["topos"][k - 2]: z - 0.3 * _acaso(x, y)
            z0 = lambda x, y: ch[tuple(np.round((x, y), 5))][1] - 0.8
            b.lados(m, p, z0, z1, TOS)
            for t in b.triangulos(p):
                if (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[1][1] - t[0][1]) * (t[2][0] - t[0][0]) < 0:
                    t = t[::-1]
                m.face([(x, y, z1(x, y)) for x, y in t], SOL)
    for g in D["muros"]:   # alicerces
        for p in shapely.get_parts(Pg(g["anel"]).buffer(0).difference(shapely.union_all(D["bandas"]).buffer(0.05))):
            if p.geom_type == "Polygon" and p.area > 0.5:
                b.solido(m, shapely.segmentize(p, 1.0), g["z"] - 1.2, lambda x, y, z=g["z"]: z + 0.02 + 0.38 * _acaso(x, y), TOS, topo=SOL)
    entulho(m)
    b.objeto(m, "Castelo_Ruinas", "castelo", "Igrejas", uv=2.5)
    n = len(m.f)
    # passadiço metálico com guardas de varas
    m = K.Malha()
    muros_ = shapely.union_all(D["bandas"]).buffer(0.4)
    for q, z in [(PASSA, ZPAS)] + RAMOS:
        q, z = np.array(q, float), np.array(z, float)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        b.murete(m, q, 1.7, z - 0.18, z, MDC)
        for o in (-0.82, 0.82):
            e = K.desvio(q, o)
            for h in (0.55, 1.05):
                b.murete(m, e, 0.05, z + h - 0.05, z + h, MET)
            for x in np.unique(np.concatenate([np.arange(0.2, s[-1], 2.0), s[1:-1], [0.05, s[-1] - 0.05]])):
                p = [np.interp(x, s, e[:, j]) for j in (0, 1)]
                zz = float(np.interp(x, s, z))
                chao = float(K.cota_t(*p))
                m.caixa(p, (1, 0), 0.07, 0.07, min(zz - 0.1, chao) if (x / 2) % 2 < 1.1 and not muros_.contains(shapely.Point(p)) else zz - 0.1, zz + 1.02, MET)
    b.degraus(m, (-72.6, -51.6), (-70.6, -48.2), 1.6, 12, float(K.cota_t(-72.6, -51.6)), 761.2, 757.4, MET)
    b.objeto(m, "Castelo_Passadico", "castelo", "Igrejas", uv=2.0)
    print("  Castelo:", n + len(m.f), "faces")
