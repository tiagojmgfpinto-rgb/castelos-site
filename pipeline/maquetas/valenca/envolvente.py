"""Fortaleza de Valença: casas da envolvente dentro da base redonda, fora das muralhas -> dados/envolvente.json.

Volumes simples (planta, cota do chão, beiral, cumeeira), para pintar de cinzento neutro. Fontes, por ordem:
1. edifícios do OSM via Overture (dados/fontes.json, já com 620 m de raio), só os que a nuvem de 2025 confirma (pontos
   de edifício ou por classificar a mais de 1,8 m em pelo menos um terço da planta);
2. os que faltam: manchas de classe 6 da nuvem com mais de 2,2 m de altura, em retângulo quando a mancha o enche.
A altura mede-se sempre na nuvem: beiral = percentil 15 do MDS dentro da planta, cumeeira = percentil 95; se diferem
menos de 1,2 m o telhado é plano. As casas de dentro das muralhas continuam em dados/casas.json + OSM, como estavam.

    python pipeline/maquetas/valenca/envolvente.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from chao import BASE_C, BASE_R, CLS, F, MDS, MDT, PASSO, VILAS, XS, YS, geom  # noqa: E402

DENTRO = shapely.Point(BASE_C).buffer(BASE_R - 2.0, quad_segs=90)
ESC = [shapely.LineString(e["linha"]) for e in json.loads((AQUI / "dados" / "escarpas.json").read_text())]
OBRAS = shapely.union_all([g.buffer(9) for g in ESC] + [VILAS.buffer(6)])


def celulas(g):
    x0, y0, x1, y1 = g.bounds
    c0, c1 = np.searchsorted(XS, [x0, x1])
    r0, r1 = np.searchsorted(YS, [y0, y1])
    X, Y = np.meshgrid(XS[c0:c1 + 1], YS[r0:r1 + 1])
    m = shapely.contains_xy(g, X, Y)
    return np.nonzero(m)[0] + r0, np.nonzero(m)[1] + c0


def ficha(g, fonte):
    r, c = celulas(g)
    if len(r) < 20:
        return None
    casa = ((CLS[r, c] == 6) | (CLS[r, c] == 1)) & (MDS[r, c] - MDT[r, c] > 1.8)
    if casa.mean() < 0.33:
        return None
    z = MDS[r, c][casa]
    chao = float(np.percentile(MDT[r, c], 10))
    be, cu = float(np.percentile(z, 15)), float(np.percentile(z, 95))
    plano = cu - be < 1.2
    be = max(be, chao + 2.2)
    g = shapely.Polygon(g.exterior).simplify(0.3)
    return {"planta": np.round(np.array(g.exterior.coords)[:-1], 2).tolist(), "chao": round(chao, 2), "beiral": round(cu if plano else be, 2),
            "cume": round(cu, 2), "telhado": "plano" if plano else "aguas", "area": round(g.area, 1), "fonte": fonte,
            "cortada": bool(not DENTRO.contains(g))}


def main():
    out, plantas, nao = [], [], 0
    for f in F["edificios"]:
        g = geom(f)
        if g is None or g.geom_type != "Polygon" or g.area < 14 or not g.intersects(DENTRO) or g.intersects(OBRAS):
            continue
        d = ficha(g, "osm")
        if d is None:
            nao += 1
            print("  sem prova:", [round(v) for v in g.centroid.coords[0]], f"{g.area:.0f} m²")
            continue
        out.append(d)
        plantas.append(g)
    n_osm = len(out)
    osm = shapely.union_all(plantas).buffer(1.2) if plantas else shapely.Polygon()
    X, Y = np.meshgrid(XS, YS)
    b = (CLS == 6) & (MDS - MDT > 2.2) & shapely.contains_xy(DENTRO.difference(OBRAS).difference(osm), X, Y)
    b = ndi.binary_opening(ndi.binary_closing(b, iterations=1), iterations=2)
    d = np.zeros_like(b)
    g0, g1 = np.abs(np.diff(MDS, axis=0)) > 1.4, np.abs(np.diff(MDS, axis=1)) > 1.4
    d[:-1] |= g0; d[1:] |= g0; d[:, :-1] |= g1; d[:, 1:] |= g1
    lab, _ = ndi.label(b & ~d)
    _, (ri, ci) = ndi.distance_transform_edt(lab == 0, return_indices=True)
    lab = np.where(b, lab[ri, ci], 0)
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None or (lab[sl] == i).sum() * PASSO ** 2 < 24:
            continue
        r, c = np.nonzero(lab[sl] == i)
        r, c = r + sl[0].start, c + sl[1].start
        pts = shapely.MultiPoint(np.stack([XS[c], YS[r]], 1))
        ret = pts.minimum_rotated_rectangle.buffer(PASSO / 2, join_style="mitre")
        e = np.array(ret.exterior.coords)
        if min(np.linalg.norm(e[1] - e[0]), np.linalg.norm(e[2] - e[1])) < 3.2:
            continue                                                      # tiras: muros, vedações, camiões na estrada
        g = ret if len(r) * PASSO ** 2 / ret.area > 0.75 else shapely.concave_hull(pts, ratio=0.15).buffer(PASSO / 2, join_style="mitre").simplify(0.6)
        if g.geom_type != "Polygon" or g.area < 24:
            continue
        if len(r) * PASSO ** 2 / ret.area <= 0.75 and g.area < 60 and g.distance(osm) < 1.5:
            continue                                                      # aba solta de uma casa que o OSM já tem
        q = ficha(g, "nuvem")
        if q:
            out.append(q)
    (AQUI / "dados" / "envolvente.json").write_text(json.dumps(out, separators=(",", ":")))
    h = np.array([d["cume"] - d["chao"] for d in out])
    print(f"envolvente: {len(out)} volumes ({n_osm} do OSM, {len(out) - n_osm} só da nuvem; {nao} do OSM sem prova na nuvem ficaram de fora); "
          f"altura p10/p50/p90 {np.percentile(h, [10, 50, 90]).round(1)}; planos {sum(d['telhado'] == 'plano' for d in out)}")


if __name__ == "__main__":
    main()
