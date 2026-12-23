"""Ruínas do castelo (G13): o fosso seco com a contraescarpa de pedra, o núcleo com as bases de três torres redondas
ocas, os alicerces a poente e a norte e o passadiço metálico a sul. Só o que a nuvem de pontos, a ortofoto, G-159 e
G-171 mostram: nada de merlões nem de paredes altas. Traçado em dados/castelo.json (tirado da nuvem)."""
import json
import math

import numpy as np
import shapely
from scipy import ndimage as ndi

from . import base as b
from .base import K, ALV, CAN, MET, MDC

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


def construir():
    b.evitar(Pg(D["ce"]).buffer(1.0))
    m = K.Malha()
    # muros: do fundo do fosso até ao terreno de trás, sempre baixos
    for k, g in enumerate(D["bandas"]):
        for p in shapely.get_parts(g):
            if p.geom_type != "Polygon" or p.area < 0.2:
                continue
            p = shapely.segmentize(p, 2.0)
            q = shapely.get_coordinates(p)
            w = np.array([[K.cota_t(x + dx, y + dy) for dx in (-1.5, 0, 1.5) for dy in (-1.5, 0, 1.5)] for x, y in q])
            alto, fundo = w.max(1), w.min(1)
            ch = {tuple(np.round(c, 5)): (float(a), float(e)) for c, a, e in zip(q, alto, fundo)}
            z1 = lambda x, y: ch[tuple(np.round((x, y), 5))][0] + 0.12
            if k >= 2:   # bases das torres: coroa de pedra cheia, nivelada
                z1 = lambda x, y, z=D["topos"][k - 2]: z
            z0 = lambda x, y: ch[tuple(np.round((x, y), 5))][1] - 0.8
            b.lados(m, p, z0, z1, ALV)
            for t in b.triangulos(p):
                if (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[1][1] - t[0][1]) * (t[2][0] - t[0][0]) < 0:
                    t = t[::-1]
                m.face([(x, y, z1(x, y)) for x, y in t], ALV)
    for g in D["muros"]:   # alicerces
        for p in shapely.get_parts(Pg(g["anel"]).buffer(0).difference(shapely.union_all(D["bandas"]).buffer(0.05))):
            if p.geom_type == "Polygon" and p.area > 0.5:
                b.solido(m, p, g["z"] - 1.2, g["z"] + 0.10, ALV)
    b.objeto(m, "Castelo_Ruinas", "castelo", "Igrejas", uv=2.5)
    n = len(m.f)
    # passadiço metálico com guardas de varas
    m = K.Malha()
    for q, z in [(PASSA, ZPAS)] + RAMOS:
        q, z = np.array(q, float), np.array(z, float)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        b.murete(m, q, 1.7, z - 0.18, z, MDC)
        for o in (-0.82, 0.82):
            e = K.desvio(q, o)
            for h in (0.55, 1.05):
                b.murete(m, e, 0.05, z + h - 0.05, z + h, MET)
            for x in np.arange(0.2, s[-1], 2.0):
                p = [np.interp(x, s, e[:, j]) for j in (0, 1)]
                zz = float(np.interp(x, s, z))
                chao = float(K.cota_t(*p))
                m.caixa(p, (1, 0), 0.07, 0.07, min(zz - 0.1, chao) if (x / 2) % 2 < 1.1 else zz - 0.1, zz + 1.02, MET)
    b.degraus(m, (-72.6, -51.6), (-70.6, -48.2), 1.6, 12, float(K.cota_t(-72.6, -51.6)), 761.2, 757.4, MET)
    b.objeto(m, "Castelo_Passadico", "castelo", "Igrejas", uv=2.0)
    print("  Castelo:", n + len(m.f), "faces")
