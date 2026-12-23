"""Envolvente: muros caiados e de basalto da vizinhança, pátio da garagem e pavilhão da marina, simples e sem pormenor."""
from . import terreno
from .chao import GARAGEM, MURO_E, MURO_O
from .geo import *  # noqa: F403
from .planta import DISCO

CORTE = DISCO.buffer(-.05)


def muro(o, linha, larg, alt, mat, topo=None, base=-1.0, passo=2.0):
    """Muro que acompanha o terreno; `alt` acima do solo, ou `topo` = cotas nos vértices."""
    li = LineString([v2(p) for p in linha])
    s = 0.0
    cum = [0.0]
    for a, b in zip(linha[:-1], linha[1:]):
        s += float(np.linalg.norm(v2(b) - v2(a)))
        cum.append(s)
    li2 = li.segmentize(passo)
    pts = [np.array(p) for p in li2.coords]
    e, d = paralela(pts, larg / 2), paralela(pts, -larg / 2)
    ds = [li.project(Point(p)) for p in pts]
    zt = [float(np.interp(k, cum, topo)) if topo is not None else terreno.z(*p) + alt for k, p in zip(ds, pts)]
    zt = np.array(zt)
    if topo is None and len(zt) > 5:
        zt = np.convolve(np.pad(zt, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    for i in range(len(pts) - 1):
        q = [e[i], e[i + 1], d[i + 1], d[i]]
        if not CORTE.contains(Polygon(q)):
            q2 = Polygon(q).intersection(CORTE)
            if q2.is_empty or q2.geom_type != "Polygon" or q2.area < .05:
                continue
            f = rampa(pts[i], pts[i + 1], zt[i], zt[i + 1])
            o.prisma(q2, lambda x, y: terreno.z(x, y) + base, f, mat)
            continue
        z = [zt[i], zt[i + 1], zt[i + 1], zt[i]]
        b = [min(terreno.z(*k), zz) + base for k, zz in zip(q, z)]
        cima = [(*k, zz) for k, zz in zip(q, z)]
        o.face(cima, mat, (0, 0, 1))
        nn = esq(unit(pts[i + 1] - pts[i]))
        o.face([(*q[0], b[0]), (*q[1], b[1]), cima[1], cima[0]], mat, (*nn, 0))
        o.face([(*q[3], b[3]), (*q[2], b[2]), cima[2], cima[3]], mat, (*-nn, 0))
        for k, s_ in ((0, -1), (1, 1)):
            if (k == 0 and i == 0) or (k == 1 and i == len(pts) - 2):
                j = (0, 3) if k == 0 else (1, 2)
                o.face([(*q[j[0]], b[j[0]]), (*q[j[1]], b[j[1]]), cima[j[1]], cima[j[0]]], mat, (*(s_ * unit(pts[i + 1] - pts[i])), 0))


def construir(m):
    c = m("Envolvente_muros_caiados", "Envolvente")
    muro(c, MURO_O[:13], .45, .95, "muro_caiado")
    muro(c, [(-75.6, 10.6), (-80, 5), (-87, 0), (-93, -4.5), (-99.3, -9.8)], .45, .8, "muro_caiado")
    muro(c, [(-94, 44), (-90, 41), (-84, 35), (-79.3, 30), (-78, 25), (-80, 20), (-83, 14.5), (-89, 8.5)], .45, .8, "muro_caiado")
    # muros do pátio da garagem (retêm os relvados), com o fosso de grelha
    g = m("Envolvente_muros_garagem", "Envolvente")
    muro(g, [(21.9, 52.0), (24.6, 46.2)], .35, .5, "muro_caiado")
    muro(g, [(22.6, 45.1), (30.2, 48.9), (31.2, 47.6), (44.6, 52.7), (52.6, 44.8), (48.3, 40.6)], .4, 0, "muro_caiado", topo=[28.2, 28.5, 28.5, 28.7, 28.6, 27.6], base=-4.5)
    muro(g, [(52.6, 44.8), (62.6, 55.4)], .35, 0, "muro_caiado", topo=[28.6, 28.6], base=-1.5)
    muro(g, [(51.4, 36.8), (65.2, 51.2)], .35, .45, "muro_caiado")
    muro(g, [(5.7, 41.7), (20.3, 41.35), (28.0, 43.4), (31.2, 47.4)], .4, 0, "muro_caiado", topo=[28.35, 28.35, 28.4, 28.5], base=-4.5)
    # muro alto de basalto do estaleiro
    e = m("Envolvente_muro_estaleiro", "Envolvente")
    muro(e, [np.array(p) for p in MURO_E], 1.5, 0, "alvenaria", topo=[13.0, 12.7, 12.3, 12.0, 11.8, 11.8, 12.0, 12.6, 13.6, 14.4, 15.0, 15.2], base=-8, passo=6)
    muro(e, [(-99.8, -11.8), (-106, -25.5), (-114, -34)], .5, 0, "muro_caiado", topo=[5.6, 4.9, 4.4], base=-1.8)
    # pavilhão da marina e muro-cais
    p = m("Envolvente_pavilhao", "Envolvente")
    pv = Polygon([(-120, -78), (-77, -78), (-77, -92.4), (-120, -92.4)]).intersection(CORTE)
    p.lados(pv, 2.0, 9.6, "envolvente")
    p.tampa(pv, 9.6, "envolvente_topo")
    cs = Polygon([(-120, -92.5), (-61, -92.5), (-61, -95.6), (-120, -95.6)]).intersection(CORTE)
    p.prisma(cs, .0, 6.4, "envolvente", mat_topo="envolvente_topo")
    p.prisma(Polygon([(-61, -92.5), (-54, -92.5), (-54, -95.6), (-61, -95.6)]), .0, 3.6, "envolvente", mat_topo="envolvente_topo")
