"""Casario e envolvente em volumes simples cinzentos (G22): as casas da 0.7 (OSM e nuvem) dentro da praça e as 83 da
envolvente nova (dados/envolvente.json, planta e alturas da nuvem)."""
import json
import math
from pathlib import Path

import numpy as np
import shapely
from scipy.spatial import cKDTree

from kit.arquitetura import altura_telhado, telhado_4aguas, telhado_generico
from kit.geometria import area, densificar, partir, simplificar

from . import base as b
from .base import K

DADOS = Path(__file__).resolve().parents[1] / "dados"
PEGADAS = []
# palco desmontável no fosso do Faro: está no OSM e na nuvem, mas a ortofoto de 2025 mostra o largo vazio
palco = lambda g: shapely.Point(170.0, 141.5).distance(g.centroid) < 9  # noqa: E731


def telhado(m, poly, z1):
    s = simplificar(poly)
    if len(s) == 4 and abs(area(s)) > 0.85 * abs(area(poly)):
        telhado_4aguas(m, s, z1, mat=0, beiral=0.22)
    else:
        telhado_generico(m, poly, z1, mat=0)


def casa(m, poly, altura):
    """Paredes até à cornija (cume no MDS menos a altura do telhado) e telhado; sem eco na nuvem, a altura dada."""
    zt = K.cota_t(poly[:, 0], poly[:, 1])
    cume = K.medir(K.desvio(poly, 0.4, True) if abs(area(poly)) > 12 else poly)
    medido = not math.isnan(cume) and cume > float(np.median(zt)) + 2.0
    z1 = max(cume - altura_telhado(poly), float(np.median(zt)) + 2.6) if medido else float(np.median(zt)) + altura
    m.prisma(poly, float(zt.min()) - 1.0, z1, 0, topo=False)
    telhado(m, poly, z1)
    return medido


def preparar():
    pass


def construir(proprios):
    from .escarpas import FAIXAS
    from .terreno import CONTORNO
    arv = cKDTree(np.vstack([d["xy"] for d in FAIXAS]))
    ev = shapely.union_all([shapely.make_valid(shapely.Polygon(z)) for z in K.EVITAR])
    dentro = CONTORNO.buffer(-1.0)
    rec = {"fora": 0, "evitar": 0, "escarpa": 0}

    def livre(p, folga):
        g = shapely.make_valid(shapely.Polygon(p))
        if not dentro.contains(g):
            rec["fora"] += 1
        elif palco(g) or ev.distance(g) < folga:
            rec["evitar"] += 1
        elif arv.query(densificar(p, 0.5, True))[0].min() < 0.25:
            rec["escarpa"] += 1
        else:
            return True
        return False
    ccw = lambda p: p if area(p) > 0 else p[::-1]  # noqa: E731
    m = K.Malha()
    med = osm = lid = 0
    for f in K.F["edificios"]:
        if f["geometria"]["type"] != "Polygon" or f["id"][:8] in proprios:
            continue
        poly = ccw(K.geom(f))
        if not dentro.contains(shapely.make_valid(shapely.Polygon(poly))):
            continue
        h = f.get("altura") or ((f.get("pisos") or 2) * 3.0 + 0.6)
        ps = [p for p in partir(poly) if livre(p, 0.4)]
        med += sum(casa(m, p, h) for p in ps)
        if ps:
            PEGADAS.append(poly)
            osm += 1
    for c in json.loads((DADOS / "casas.json").read_text()):
        poly = ccw(np.array(c["planta"], float))
        if livre(poly, 1.5):
            med += sum(casa(m, p, 6.0) for p in partir(poly))
            PEGADAS.append(poly)
            lid += 1
    ja = shapely.union_all([shapely.make_valid(shapely.Polygon(p)) for p in PEGADAS])
    env = 0
    for c in json.loads((DADOS / "envolvente.json").read_text()):
        poly = ccw(np.array(c["planta"], float))
        g = shapely.make_valid(shapely.Polygon(poly))
        corte = shapely.get_parts(g.intersection(CONTORNO.buffer(-0.4)))
        g = max((p for p in corte if p.geom_type == "Polygon"), key=lambda p: p.area, default=None)
        if g is None or palco(g) or g.area < 8 or ja.intersection(g).area > 0.2 * g.area or ev.intersection(g).area > 1.0:
            continue
        poly = ccw(np.array(g.exterior.coords)[:-1])
        zt = K.cota_t(poly[:, 0], poly[:, 1])
        plano = c["telhado"] != "aguas" or c.get("cortada")
        z1 = max(c["cume"] if plano else max(c["beiral"], c["cume"] - altura_telhado(poly)), float(zt.max()) + 2.2)
        m.prisma(poly, float(zt.min()) - 1.0, z1, 0, topo=plano)
        if not plano:
            telhado(m, poly, z1)
        PEGADAS.append(poly)
        env += 1
    m.objeto("Casario", "vila", ["cinza_viz"], K.GRUPOS["Vila"], uv=3.0)
    K.MEDIDAS["vila"] = {"edificios": len(PEGADAS), "do_osm": osm, "do_lidar": lid, "envolvente": env, "medidos": int(med), "recusas": rec}
    print("  casario:", K.MEDIDAS["vila"])
