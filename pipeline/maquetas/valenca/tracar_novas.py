"""Fortaleza de Valença: as escarpas que faltam em dados/escarpas.json (contraescarpas, caminho coberto,
falsa-braga, obra exterior do Socorro e muros interiores), com o mesmo método do tracar.py mas com limiares
mais baixos (declive > 50°, desnível > 1,4 m), só onde não há já um traço a menos de 3 m. O escarpas.json não
muda: isto sai para dados/escarpas_novas.json, no mesmo formato (o fosso à direita) e com ids n000…

Uso:
    python pipeline/maquetas/valenca/tracar_novas.py
"""
import json

import numpy as np
import shapely
from scipy import ndimage as ndi
from skimage.morphology import remove_small_objects, skeletonize

import tracar as t

# contorno das fortificações (até ao pé da esplanada), lido no relevo
OBRAS = shapely.Polygon([(-20, 437), (45, 440), (62, 385), (150, 378), (158, 310), (208, 262), (208, 100), (250, 30),
                         (235, -95), (170, -88), (128, -240), (116, -365), (20, -424), (-92, -408), (-120, -380), (-235, -368),
                         (-178, -245), (-200, -205), (-90, -160), (-35, -60), (-50, 15), (-90, 30), (-70, 100), (-70, 170),
                         (-90, 200), (-115, 275), (-60, 345), (-40, 345)])
# fora: arruamentos e muros da vila, vegetação ou estaleiro (lidos na ortofoto): centro e raio
FORA = [(44, 77, 3), (60, 101, 3), (26, 163, 3), (49, 159, 3), (35, 207, 3), (40, 47, 4), (45, 26, 6), (122, 66, 4),
        (57, 264, 4), (56, 248, 4), (86, 251, 4), (82, 246, 4), (90, -139, 5), (149, 212, 4)]


def main():
    velhas = shapely.union_all([shapely.LineString(e["linha"]) for e in
                                json.loads((t.AQUI / "dados" / "escarpas.json").read_text())]).buffer(3.0)
    gy, gx = np.gradient(ndi.gaussian_filter(t.MDT, 0.6), t.PASSO)
    decl = np.degrees(np.arctan(np.hypot(gx, gy)))
    dz = ndi.maximum_filter(t.MDT, 7) - ndi.minimum_filter(t.MDT, 7)
    S = remove_small_objects((decl > 50) & (dz > 1.4), max_size=30)
    sk = skeletonize(ndi.binary_closing(S, iterations=2))
    X, Y = np.meshgrid(t.XS, t.YS)
    sk &= shapely.contains_xy(OBRAS, X, Y) & ~shapely.contains_xy(velhas, X, Y)
    brutos = [np.stack([t.XS[c], t.YS[r]], 1) for r, c in (np.array(k).T for k in t.tracos(sk) if len(k) >= 6)]
    linhas = [t.afiar(np.array(g.coords)) for g in (shapely.LineString(b).simplify(0.6) for b in t.juntar(brutos))
              if g.length >= 7.0]
    out = []
    for lin in (p for l in t.esquinas(linhas) for p in t.partir_lado(l)):
        pts, topo, pe, aresta, fim = t.medir(lin)
        if np.median(topo - pe) < 1.3:
            continue
        med = [np.array([np.median(v[max(0, i - 2):i + 3]) for i in range(len(v))]) for v in (topo, pe, aresta, fim)]
        g = shapely.LineString(pts)
        if any(g.distance(shapely.Point(x, y)) < r for x, y, r in FORA):
            continue
        simp = t.afiar(np.array(g.simplify(0.6).coords))
        idx = [int(np.argmin(np.hypot(*(pts - q).T))) for q in simp]
        out.append({"linha": np.round(simp, 2).tolist(),
                    **{n: np.round(v[idx], 2).tolist() for n, v in zip(("topo", "pe", "aresta", "fim"), med)},
                    "comprimento": round(float(g.length), 1), "altura_mediana": round(float(np.median(topo - pe)), 2)})
    out.sort(key=lambda e: -e["comprimento"])
    for i, e in enumerate(out):
        e["id"] = f"n{i:03d}"
    (t.AQUI / "dados" / "escarpas_novas.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print("escarpas novas", len(out), "comprimento", round(sum(e["comprimento"] for e in out)), "m")


if __name__ == "__main__":
    main()
