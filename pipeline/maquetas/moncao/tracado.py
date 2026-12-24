"""Traçado das muralhas de Monção à mão sobre a ortofoto e a nuvem -> dados/muralhas.json e dados/terrapleno.npz.

Substitui o tracar.py (traçado automático no relevo, com faces soltas, pontas em bico e 82 panos sem prova). Cada linha é
a ARESTA DE CIMA da face, com o exterior à direita de quem a percorre e os vértices nos cantos vistos na ortofoto de 2025
e na nuvem (grelha de 0,25 m); as cotas (topo, pé, chão de dentro) medem-se aqui na nuvem, segmento a segmento.
O construtor é pecas/muralhas.py. A tabela pano a pano dos classe C está em refs/moncao/volta1/panos-c.md.

Tipos: baluarte (cordão e parapeito com capa), grosso (parapeito largo relvado com canhoneiras), grade (frente norte:
capa baixa e gradeamento), sem (topo à face do terrapleno), escarpa2 (segunda linha), livre (muro solto da Porta de
Salvaterra), socalco (muro de suporte, sem cordão nem parapeito), muro (muro baixo solto), ponta (obra baixa do esporão).

    python pipeline/maquetas/moncao/tracado.py GRELHAS.npz BAIXO.npz   (sup, inf, solo e, à parte, a vegetação rasteira, a 0,25 m; x -512..424, y -468..356)
"""
import json
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
X0, Y0, P = -512.0, -468.0, 0.25

B, GR, S, E2, SO, G = "baluarte", "grosso", "sem", "escarpa2", "socalco", "grade"
# por linha: pontos, tipo por omissão, {segmento: exceções}
LINHAS = {
    "N": dict(tipo=B, pts=[
        (192.57, 54.7), (102.6, 86.6), (88.16, 135.83), (85.35, 138.61), (78.5, 144.25), (61.68, 148.7), (57.97, 144.07),
        (29.8, 156.48), (5.3, 164.13), (2.87, 171.42), (-1.96, 174.11), (-12.07, 173.67), (-14.81, 167.09), (-28.09, 163.97),
        (-44.82, 160.81), (-52.1, 163.29), (-60.41, 167.15), (-72.28, 172.18), (-94.01, 182.23), (-108.33, 187.65),
        (-110.25, 200.32), (-120.35, 207.02), (-132.42, 195.74), (-159.99, 204.54), (-198.82, 217.12), (-200.0, 223.05),
        (-233.0, 211.78), (-232.57, 193.98), (-346.75, 171.34), (-350.65, 191.76), (-372.93, 191.45), (-366.62, 165.78),
        (-389.52, 157.46), (-394.08, 167.32), (-401.1, 165.92), (-408.95, 161.09), (-443.69, 148.67), (-472.94, 138.33),
        (-420.17, 107.19), (-399.86, 120.37), (-356.38, 87.15), (-342.47, 74.84), (-321.27, 48.93), (-331.55, 39.92),
        (-313.77, 35.72), (-310.85, 36.01)],
        seg={**{i: dict(tipo=G) for i in range(8, 18)}, 18: dict(tipo=G, topo=[35.7, 35.8]),
             26: dict(tipo="livre", bt=0.10, topo=38.963, zc=37.863),      # o plano é o da nuvem (±0,3 m); a porta encosta-se a ele
             30: dict(topo=[39.6, 39.6]), 33: dict(topo=[36.33, 36.6]), 34: dict(topo=[36.6, 38.2, 39.0]), 39: dict(bt=0.13, topo=[40.1, 39.85, 39.9, 40.318]), 40: dict(bt=0.13, topo=40.318, zc=39.218), 41: dict(bt=0.13, topo=[40.318, 40.4, 40.1]),
             42: dict(tipo=S, topo=[39.6, 38.2]), 43: dict(tipo=S, topo=[38.2, 39.0]), 44: dict(tipo=S, topo=39.0)}),
    # ponta poente do pano de dentro da Porta do Rosal (o pano é de pecas/portas.py), a morrer no terrapleno
    "RDw": dict(tipo=SO, pts=[(-351.0, 105.45), (-355.2, 106.2), (-358.3, 107.2)], seg={0: dict(topo=[41.55, 41.7]), 1: dict(topo=[41.7, 42.0])}),
    # segunda linha do baluarte noroeste: escarpa muito deitada por trás do caminho de ronda (nuvem, ortofoto, fotos 40, 46 e 47)
    # entre as duas pontas é rampa de erva
    "NOe": dict(tipo=E2, pts=[(-396.5, 152.6), (-401.2, 157.4), (-407.0, 153.6)],
                seg={0: dict(bt=0.6, topo=[37.9, 40.2]), 1: dict(bt=0.75, topo=[40.2, 40.3, 39.4])}),
    "NOi": dict(tipo=E2, pts=[(-418.0, 149.6), (-424.0, 148.2), (-433.0, 145.0), (-457.0, 137.0), (-433.0, 121.8), (-426.0, 117.4)],
                seg={0: dict(bt=0.75, topo=[40.3, 41.5]), 1: dict(bt=0.75, topo=[41.5, 41.7]), 2: dict(bt=0.75, topo=[41.7, 41.65, 41.5]),
                     3: dict(bt=0.75, topo=[41.5, 41.9, 41.8]), 4: dict(bt=0.75, topo=[41.8, 39.4])}),
    "O": dict(tipo=S,  pts=[(-340.52, 30.61), (-346.0, 23.8), (-348.8, -41.79), (-289.0, -60.7), (-263.8, -42.0), (-242.2, -62.7)],
              seg={1: dict(topo=[40.0, 40.35]), 2: dict(topo=[40.35, 40.6]), 4: dict(topo=[41.0, 41.3])}),
    "Oi": dict(tipo=E2, pts=[(-326.09, 24.11), (-341.13, 8.48), (-340.87, -37.46), (-299.29, -50.29), (-276.99, -32.52)]),
    "SO": dict(tipo=S, pts=[(-97.85, -128.32), (-112.0, -125.0), (-136.0, -122.1), (-150.28, -122.8), (-185.97, -119.13), (-206.33, -118.34), (-215.73, -130.83),
                            (-194.43, -186.46), (-113.29, -167.54), (-103.33, -145.24), (-97.85, -128.32)],
               # a gola é um talude com um socalco baixo ao pé; o lado nascente estava medido sobre silvas
               seg={0: dict(tipo=SO, topo=[37.3, 37.6], pe=[35.3, 35.3]), 1: dict(tipo=SO, topo=[37.6, 38.0, 38.2], pe=[35.3, 35.3]),
                    2: dict(tipo=SO, topo=[38.2, 36.9], pe=[35.3, 35.3]), 3: dict(tipo=SO, topo=[36.9, 36.6, 36.7, 37.3, 38.6], pe=[35.3, 35.4]),
                    4: dict(topo=[38.6, 40.4, 41.85]), 8: dict(topo=[41.2, 41.0, 40.4], pe=[37.5, 37.3, 36.97])}),
    "S": dict(tipo=B, pts=[
        (-48.4, -126.4), (-49.89, -138.79), (54.43, -160.92), (73.9, -165.91), (71.09, -207.7), (139.46, -259.7), (190.53, -224.59),
        (188.01, -197.76), (287.84, -170.48), (299.07, -194.43), (357.85, -196.64), (342.5, -129.81), (310.46, -118.55), (313.47, -73.0)],
        seg={0: dict(tipo=S), 3: dict(tipo=GR, w=5.3, topo=[42.35, 42.75], cortes=[(73.2, -174.5), (72.5, -186.0), (71.8, -196.5)]),
             6: dict(tipo=GR, w=6.0, cortes=[(188.7, -204.5)]), 8: dict(tipo=S), 11: dict(tipo=S)}),
    "St": dict(tipo=GR, pts=[(55.49, -162.53), (52.4, -194.53), (71.09, -207.7)], seg={0: dict(w=5.0, topo=[37.5, 37.2]), 1: dict(w=5.0, topo=[37.2, 37.9], cortes=[(57.0, -197.8)])}),
    "Si": dict(tipo=E2, pts=[(89.29, -162.11), (86.46, -209.43), (138.51, -249.23), (175.71, -227.73), (172.02, -194.84),
                             (299.23, -160.54), (312.55, -188.17), (349.73, -189.67), (338.02, -142.12), (302.04, -133.64), (305.81, -79.99)],
               seg={2: dict(topo=[47.8, 48.2, 48.6]), 3: dict(topo=[48.6, 48.4, 48.3])}),
    "E": dict(tipo=S, pts=[(342.93, 6.02), (347.0, 14.2), (358.72, 39.17), (365.7, 61.28), (276.95, 60.55), (254.35, 25.78)],
              seg={1: dict(topo=[30.1, 29.5])}),
    "Eb": dict(tipo=GR, pts=[(276.6, 62.06), (240.54, 62.06), (227.34, 41.38), (209.11, 48.34)],
               seg={0: dict(w=4.8, pe=[18.1, 18.1], cortes=[(247.2, 62.06), (257.0, 62.06)]), 1: dict(w=4.8, cortes=[(238.3, 58.6), (234.0, 51.8), (230.2, 45.9)]),
                    2: dict(tipo=B)}),
    "Ei": dict(tipo=E2, pts=[(252.82, 22.08), (229.98, 32.44), (202.53, 44.35), (196.3, 40.95)]),
    # contraescarpa interior da cortina nascente (o caminho largo entre as duas faces) e a ruela em trincheira
    "Ni": dict(tipo=SO, pts=[(117.7, 63.6), (134.1, 56.3), (183.3, 36.6)],
               seg={0: dict(topo=[24.8, 22.7], pe=[18.4, 16.0]), 1: dict(topo=[22.7, 22.3, 22.2], pe=[15.9, 16.2, 18.0])}),
    "Tr": dict(tipo=SO, pts=[(185.0, 36.1), (213.0, 25.0), (218.5, 21.0), (218.0, 15.5), (205.0, 13.0), (185.2, 13.8), (169.4, 1.7),
                             (121.4, -29.3), (101.1, -47.1), (87.9, -47.6)],
               seg={6: dict(topo=[23.0, 22.9, 22.6])}),
    "F2": dict(tipo=SO, pts=[(75.0, -67.0), (96.0, -53.0), (127.0, -34.8), (150.0, -20.3), (170.0, -7.6), (184.0, 0.2), (187.5, 4.8),
                             (192.0, 6.6), (203.0, 4.7)][::-1]),
    # muralha baixa com canhoneiras a nascente da frente norte (e020)
    # muralha baixa a nascente da frente norte (e020): merlões largos relvados e canhoneiras, lidos na ortofoto (na nuvem o
    # topo veio na classe da vegetação baixa); o chão de dentro fica a 19,9 m
    "NE": dict(tipo=GR, pts=[(128.0, 79.0), (126.5, 92.0), (125.0, 100.0), (121.2, 111.5), (108.0, 123.0), (103.0, 127.8), (88.9, 137.0)],
               seg={0: dict(topo=[21.2, 21.1], cortes=[(126.9, 90.8)]), 1: dict(topo=21.1, cortes=[(125.2, 98.9)]),
                    2: dict(topo=21.1, cortes=[(123.2, 105.5), (121.8, 109.8)]), 3: dict(topo=[21.1, 21.2], cortes=[(114.6, 117.2), (109.2, 121.9)]),
                    4: dict(topo=[21.2, 21.5]), 5: dict(topo=[21.5, 22.4], w=4.0)}),
    "EsN": dict(tipo="ponta", pts=[(-110.3, 202.5), (-111.0, 210.0), (-115.0, 239.0), (-126.0, 251.0), (-139.0, 236.0), (-144.0, 217.0), (-148.5, 200.8)]),
    # corte da EN202, lado poente: muro de suporte dos dois lados do encontro da ponte e a frente do largo (foto 49 e nuvem)
    "EW": dict(tipo=SO, pts=[(-92.0, -165.0), (-82.0, -138.0), (-78.6, -131.9), (-69.3, -134.5), (-68.0, -130.4)],
               seg={0: dict(topo=[36.8, 36.9]), 1: dict(topo=36.9), 2: dict(topo=[36.9, 36.2], pe=[27.9, 27.7]), 3: dict(topo=[36.2, 35.3], pe=[27.7, 27.6])}),
    "EWn": dict(tipo=SO, pts=[(-74.8, -126.4), (-77.8, -126.0), (-78.3, -117.5), (-80.5, -114.8), (-86.0, -112.6), (-98.0, -110.0), (-110.0, -108.3), (-130.0, -106.9)],
                seg={0: dict(topo=[34.0, 36.9], pe=[27.6, 27.8]), 1: dict(topo=[36.9, 35.6], pe=[27.8, 29.5]), **{i: dict(topo=35.6) for i in range(2, 7)}}),
    # do lado de dentro do corte, a nascente: muro do quintal (nuvem: 31,2 em cima, 27,4 em baixo)
    "EE": dict(tipo=SO, pts=[(-46.0, -114.6), (-52.8, -115.4), (-52.8, -125.2)], seg={0: dict(topo=[31.0, 31.3], pe=[27.6, 27.4]), 1: dict(topo=[31.3, 31.3], pe=[27.4, 27.5])}),
    # socalcos (classe C com degrau real, sem prova de muralha)
    "S018": dict(tipo=SO, e="e018", desloca=1.6, seg={i: dict(topo=[11.25, 11.2]) for i in range(4)} | {4: dict(topo=10.52)}),   # o último sai 0,13 m do saibro, senão a capa ficava enterrada
    "S026": dict(tipo=SO, pts=[(-243.5, -38.3), (-262.0, -20.8), (-268.0, -17.6), (-276.0, -22.3), (-279.0, -21.5), (-297.5, -5.5)]),
    "S035": dict(tipo=SO, pts=[(75.0, -67.0), (55.0, -69.5), (47.0, -74.0), (5.0, -76.0)]),
    # muro da estrada abaixo do baluarte nascente: a ponta nascente desce com a rampa; o de cima sustenta o largo
    "S051": dict(tipo=SO, pts=[(259.5, 79.6), (240.0, 73.2), (229.5, 69.2), (222.9, 64.4), (216.0, 63.9), (209.0, 61.2), (203.0, 58.0)],
                 seg={0: dict(topo=[13.7, 15.4, 16.8, 18.0], pe=[13.2, 13.4]), **{i: dict(topo=17.95, pe=[13.6, 13.6]) for i in range(1, 6)}}),
    "S051b": dict(tipo=SO, pts=[(260.0, 73.6), (255.0, 73.1), (238.5, 71.4), (235.6, 71.35)],   # entronca no de baixo a poente e morre na rampa a nascente (nuvem)
                  seg={0: dict(topo=[15.95, 16.9, 18.0], pe=[15.4, 15.4]), 1: dict(topo=18.1, pe=[15.4, 16.7, 17.3]), 2: dict(topo=[18.05, 17.97], pe=[17.3, 17.6])}),
    # o muro que fecha o terrapleno entre o flanco do baluarte nascente e a frente E (nuvem: 21,2 em cima, 18,1 na rua)
    "S101": dict(tipo=SO, pts=[(209.3, 48.1), (206.0, 47.8), (202.3, 44.6)], seg={0: dict(topo=[21.4, 21.25], pe=[18.1, 18.1]), 1: dict(topo=[21.25, 21.2], pe=[18.1, 18.1])}),
    # gola do baluarte quadrado: o murete por onde o relvado cai para a calçada (nuvem e ortofoto)
    "GNO": dict(tipo=SO, pts=[(-366.5, 165.2), (-346.8, 170.0)], seg={0: dict(topo=[37.2, 37.9, 37.6], pe=[35.0, 35.6, 36.5])}),
    # lado nascente do terrapleno do Rosal: muro de quintais, encoberto pelas casas (nuvem: 42 m em cima, 32 a 36 m em baixo)
    "RDe": dict(tipo=SO, pts=[(-303.4, 45.6), (-307.5, 55.0), (-314.5, 66.0), (-320.5, 76.0), (-326.0, 85.0), (-332.6, 93.6)],
                seg={0: dict(topo=[40.3, 41.6], pe=[37.5, 37.0]), 1: dict(topo=[41.6, 42.2], pe=[37.0, 34.5]), 2: dict(topo=[42.2, 42.5], pe=[34.5, 34.5]),
                     3: dict(topo=[42.5, 42.6], pe=[34.5, 33.6]), 4: dict(topo=[42.6, 42.0], pe=[33.6, 32.2])}),
    "S085": dict(tipo=SO, pts=[(-309.5, 24.2), (-319.0, 27.3), (-324.5, 28.2), (-334.0, 29.6), (-340.52, 30.61)],
                 seg={0: dict(topo=[38.6, 38.9]), 1: dict(topo=[38.9, 39.0]), 2: dict(topo=[39.0, 39.4]), 3: dict(topo=[39.4, 40.0])}),
    "S099": dict(tipo=SO, pts=[(-233.4, 208.5), (-248.0, 208.5)]),
}
# o MDT oficial passa por baixo destes terraplenos (vieram na classe 1 ou 6): cota da nuvem
TERRAPLENOS = [
    [(-372.0, 191.0), (-351.2, 191.2), (-347.2, 171.9), (-366.2, 166.4)],
    [(-399.5, 121.0), (-392.0, 126.0), (-362.0, 108.0), (-350.5, 103.5), (-349.8, 103.0), (-332.6, 97.6), (-330.7, 92.7), (-326.0, 85.0), (-320.5, 76.0),
     (-314.5, 66.0), (-307.5, 55.0), (-303.4, 45.6), (-305.0, 38.0), (-331.0, 40.0), (-321.5, 49.0), (-350.6, 83.2), (-356.0, 88.0)],
    [(-79.0, -131.8), (-69.3, -134.5), (-68.0, -130.4), (-67.6, -124.6), (-79.0, -123.0)],     # a poente da ponte da EN202
    [(109.0, 83.6), (185.0, 56.7), (180.5, 38.3), (134.3, 57.0), (117.9, 64.3), (106.0, 70.0)],
]


TALUDE = [(-397.0, 124.0), (-385.0, 119.0), (-352.0, 98.0), (-350.2, 104.0), (-352.0, 113.0), (-366.0, 121.0), (-392.0, 136.0)]
SILVAS = [([(-112.0, -163.0), (-106.0, -163.0), (-94.0, -141.0), (-101.2, -141.0)], 37.4)]


def cheia(a, d_max=8.0):
    d, (r, c) = ndi.distance_transform_edt(np.abs(a) > 1e8, return_indices=True)
    return np.where(d * P < d_max, a[r, c], np.nan)


def am(Gr, q):
    i = np.clip(((q[..., 0] - X0) / P).astype(int), 0, Gr.shape[1] - 1)
    j = np.clip(((q[..., 1] - Y0) / P).astype(int), 0, Gr.shape[0] - 1)
    return Gr[j, i]


def perfis(a, b, ds, passo=0.5):
    L = float(np.hypot(*(b - a)))
    n = max(3, int(L / passo))
    s = (np.arange(n) + 0.5) / n * L
    u = (b - a) / L
    nr = np.array([u[1], -u[0]])
    return s, (a + u * s[:, None])[:, None] + nr * np.asarray(ds)[None, :, None]


def corrida(s, v, L, passo=10.0, meia=3.0, tol=0.7):
    """Medianas em nós de c. 10 m, sem os pontos que fogem à reta do segmento mais do que as vizinhanças."""
    ok = np.isfinite(v)
    n = max(1, int(round(L / passo)))
    ks = np.linspace(0, L, n + 1)
    if ok.sum() < 3:
        return ks, np.full(n + 1, np.nan)
    s, v = s[ok], v[ok]
    out = []
    for k in ks:
        w = np.abs(s - np.clip(k, meia, max(L - meia, L / 2))) <= meia
        w = w if w.sum() >= 3 else np.argsort(np.abs(s - k))[:5]
        out.append(np.median(v[w]))
    out = np.array(out)
    if n >= 4:  # um nó isolado (árvore, casa encostada) não faz dente
        for i in range(1, n):
            m = (out[i - 1] + out[i + 1]) / 2
            if abs(out[i] - m) > tol and abs(out[i - 1] - out[i + 1]) < tol:
                out[i] = m
    return ks, out


def main():
    Z = np.load(sys.argv[1])
    SUP, SOLO = cheia(Z["sup"]), cheia(Z["solo"])
    esc = {e["id"]: e for e in json.loads((AQUI / "dados" / "escarpas.json").read_text())}
    saida = {}
    for nome, l in LINHAS.items():
        if "e" in l:
            pts = np.array(shapely.LineString(esc[l["e"]]["linha"]).simplify(0.8).coords)
            pts = np.array(shapely.LineString(pts).offset_curve(l["desloca"] if pts[0, 0] > pts[-1, 0] else -l["desloca"]).simplify(0.5).coords) if "desloca" in l else pts
        else:
            pts = np.array(l["pts"], float)
        segs = []
        for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
            d = {"tipo": l["tipo"], **l.get("seg", {}).get(i, {})}
            t = d["tipo"]
            L = float(np.hypot(*(b - a)))
            w = d.get("w", 5.0 if t == GR else 0.95)
            s, q = perfis(a, b, np.arange(-1.2, 0.01, 0.25))
            ks, topo = corrida(s, np.nanmax(am(SUP, q), 1) if t in (B, GR, "livre", E2) else np.nanmedian(am(SUP, q), 1), L)
            _, q = perfis(a, b, np.arange(1.5, 3.6, 0.25))
            pe = np.nanmedian(am(SOLO, q), 1)
            h = np.clip(np.interp(s, ks, topo) - pe, 0.5, 20)
            bt = d.get("bt", 0.35 if t == E2 else 0.18)
            pe2 = np.array([np.nanmedian(am(SOLO, perfis(a, b, np.arange(bt * hh + 0.5, bt * hh + 1.8, 0.25))[1][k])) if np.isfinite(hh) else np.nan
                            for k, hh in enumerate(h)])
            _, pe = corrida(s, np.where(np.isfinite(pe2), pe2, pe), L)
            _, q = perfis(a, b, np.arange(-w - 2.2, -w - 0.5, 0.25))
            ter = np.nanmedian(am(SOLO, q), 1)
            lac = np.isnan(ter)
            ter = corrida(s, ter, L)[1]
            if "topo" in d:
                v = np.atleast_1d(d["topo"]).astype(float)
                topo = np.interp(ks, np.linspace(0, L, len(v)), v) if len(v) > 1 else np.full(len(ks), v[0])
            if "pe" in d:
                pe = np.interp(ks, np.linspace(0, L, len(d["pe"])), d["pe"])
            sg = dict(tipo=t, bt=bt, w=w, s=ks, topo=topo, pe=pe, ter=ter, L=L)
            if "zc" in d:
                sg["zc"] = d["zc"]
                sg["fixo"] = True
            if "cortes" in d:
                u = (b - a) / L
                sg["cortes"] = [float((np.array(c) - a) @ u) for c in d["cortes"]]
            segs.append(sg)
        # as cotas do topo encontram-se nos vértices quando a diferença é pequena
        for A, Bq in zip(segs[:-1], segs[1:]):
            za, zb = A["topo"][-1], Bq["topo"][0]
            if abs(za - zb) < 0.8 and not (A.get("fixo") and Bq.get("fixo")):
                m = za if A.get("fixo") else zb if Bq.get("fixo") else (za + zb) / 2
                A["topo"][-1] = Bq["topo"][0] = m
            pm = (A["pe"][-1] + Bq["pe"][0]) / 2
            if abs(A["pe"][-1] - Bq["pe"][0]) < 1.5:
                A["pe"][-1] = Bq["pe"][0] = pm
        for i, g in enumerate(segs):
            r = lambda v: " ".join(f"{x:5.1f}" for x in (v[0], np.nanmedian(v), v[-1]))
            print(f"{nome:5s}{i:3d} {g['tipo'][:8]:8s} L{g['L']:6.1f} topo {r(g['topo'])} | pe {r(g['pe'])} | ter {r(g['ter'])}"
                  f" | par {np.nanmedian(g['topo'] - g['ter']):5.2f} h {np.nanmedian(g['topo'] - g['pe']):5.1f}")
        saida[nome] = dict(pts=[[round(float(v), 3) for v in p] for p in pts],
                           segs=[{k: ([None if not np.isfinite(x) else round(float(x), 3) for x in v] if isinstance(v, (list, np.ndarray)) else
                                      round(v, 3) if isinstance(v, float) else v) for k, v in g.items()} for g in segs])
    (AQUI / "dados" / "muralhas.json").write_text(json.dumps(saida, indent=0))
    # terraplenos que faltam no MDT
    lid = np.load(AQUI / "dados" / "lidar.npz")
    ny, nx = lid["mdt"].shape
    X, Y = np.meshgrid(np.linspace(-float(lid["meiox"]), float(lid["meiox"]), nx), np.linspace(-float(lid["meioy"]), float(lid["meioy"]), ny))
    masc = shapely.contains_xy(shapely.union_all([shapely.Polygon(p) for p in TERRAPLENOS]), X, Y)
    inf = cheia(Z["inf"])
    inf[:, int((100 - X0) / P):int((190 - X0) / P)] = cheia(np.load(sys.argv[2])["baixo"])[:, int((100 - X0) / P):int((190 - X0) / P)]  # talude relvado
    inf = ndi.percentile_filter(np.where(np.isfinite(inf), inf, 0), 30, size=5)
    v = np.where(masc, am(inf, np.stack([X, Y], -1)), 0.0)
    mdt = lid["mdt"] / 100.0 if lid["mdt"].dtype.kind == "i" else lid["mdt"].astype(float)
    # covas da borda (paredes de casas encostadas): fecho de 4,5 m
    v = np.where(masc, np.maximum(v, ndi.gaussian_filter(ndi.grey_closing(v, size=(9, 9)), 1.0, truncate=2) - 0.25), 0.0)
    # talude relvado a poente da Porta do Rosal: do bordo do terrapleno desce até ao chão medido, sem degrau
    m = shapely.contains_xy(shapely.Polygon(TALUDE), X, Y) & ~masc
    d, (r, c) = ndi.distance_transform_edt(~masc, return_indices=True)
    v = np.where(m, np.maximum(mdt, np.maximum(v[r, c], mdt) - 0.85 * d * 0.5), v)
    liso = ndi.gaussian_filter(np.where(masc | m, v, mdt), 3.0)
    v = np.where(m, liso, v)
    masc = masc | m
    med = ndi.median_filter(np.where(masc, v, mdt), size=5)
    v = np.where(masc & (np.abs(v - med) > 0.5), med, v)
    # silvas que o MDT tomou por chão
    for pl, z in SILVAS:
        m = shapely.contains_xy(shapely.Polygon(pl), X, Y)
        v, masc = np.where(m, np.minimum(mdt, z), v), masc | m
    np.savez_compressed(AQUI / "dados" / "terrapleno.npz", masc=masc, cm=np.round(v * 100).astype(np.int16))
    print("terraplenos:", masc.sum() * 0.25, "m²; cotas", np.percentile(v[masc], [5, 50, 95]).round(1))


if __name__ == "__main__":
    main()
