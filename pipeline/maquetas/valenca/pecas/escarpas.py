"""Escarpas de alvenaria (G01, G16): as da 0.7 (dados/escarpas.json) e as que faltavam (escarpas_novas.json).

Cada pano é varrido ao longo do seu traçado: face em talude até ao cordão, parapeito baixo de alvenaria, capa, e atrás dela
uma faixa de terra que segue a cota medida na nuvem (o terreno começa aí). O traçado, o alto e o pé são os da 0.7; só mudam
os troços de `acertar()`, cada um com o seu motivo."""
import json
import math
from pathlib import Path

import numpy as np
import shapely
import shapely.ops
from scipy.spatial import cKDTree

from kit.geometria import angulos, unit

from . import base as b
from . import campo, pedra
from .base import K, ALV, CAP, COD, CUN, PAR, MIN, SOL, SIL, ERJ

DADOS = Path(__file__).resolve().parents[1] / "dados"
PARAPEITO = 1.1            # altura do parapeito de alvenaria acima do cordão (fotografias)
ESC, NOVAS = [], set()     # NOVAS: contraescarpas e muros sem cordão
FAIXAS = []                # dados densificados para o terreno, as canhoneiras e as guaritas
PANO_BOCA = {}             # (passagem, ponta) -> plano do pano na boca do túnel
CH = ("topo", "pe", "aresta", "fim")


def troco(e, i0, i1, **k):
    """Troço dos vértices i0..i1 (i1 fora) de uma escarpa."""
    return {**e, "linha": [list(p) for p in e["linha"][i0:i1]], **{c: list(e[c][i0:i1]) for c in CH}, **k}


def nova(eid, pts, topo, pe, aresta=-0.8, fim=1.0, **k):
    n = len(pts)
    v = lambda x: list(x) if np.ndim(x) else [x] * n  # noqa: E731
    return dict(id=eid, linha=[list(p) for p in pts], topo=v(topo), pe=v(pe), aresta=v(aresta), fim=v(fim), **k)


def junta(eid, *ts):
    out = dict(id=eid, linha=[], topo=[], pe=[], aresta=[], fim=[])
    for t in ts:
        for c in ("linha",) + CH:
            out[c] += t[c]
    return out


# muros das calçadas (só para o terreno: as faces são das calçadas, em caminhos.py)
MUROS_TERRENO = []


def acertar(D):
    """Troços refeitos em relação à 0.7, com o motivo:
    e000 + e002, Porta da Coroada: o MDT mistura a calçada com o pano; a nuvem (perfis em x = -9, 2, 4, 10 e 20) dá um só
      pano direito de (-10,4, -325,7) a (31,8, -318,0). Os muros da calçada passam para caminhos.py (V08: guardas baixas);
    e001 + e007, Porta do Meio: a mesma coisa de (46,7, -66,3) a (80,0, -78,5), com o cordão e o parapeito a subir na
      porta (porta-meio-sul.jpg); os muros da calçada (pontas de e000 e de e002) passam para caminhos.py;
    e024 + e049, Gaviarra: o alto de e024 (61,8) e o de e049 (54,0) na ponta apanhavam a muralha principal: são os muros
      do caminho fundo, com 47,2 a 48,5 (nuvem; NE-gaviarra e V10), e a porta está no flanco e084 (agora ligado a e015);
    n007: a ponta junto à ponte do revelim é a própria ponte."""
    D["e035"]["linha"][6] = [81.4, -64.25]      # saída de dentro da Porta do Meio: o canto da nuvem caía a meio do vão (1,9 m)
    m = lambda i: D.pop(i)  # noqa: E731
    e0, e1, e2, e7 = m("e000"), m("e001"), m("e002"), m("e007")
    sai = [troco(e0, 2, 33), troco(e2, 4, 24)]
    sai[0]["aresta"][-1] = -0.5
    D["e000"] = junta("e000", *sai)
    D["e000"]["linha"][-1] = [67.9, -103.5]            # encosta ao topo da guarda da calçada do Meio, sem fresta junto à alminha
    D["e000r"] = troco(e0, 35, 42, id="e000r")          # revelim da Coroada
    # Porta do Meio: o parapeito sobe a 78,7 e o cordão a 77,4 junto à porta
    a, c = np.array(e1["linha"][18]), np.array(e7["linha"][1])
    f = lambda x: (a + (c - a) * (x - a[0]) / (c[0] - a[0])).tolist()  # noqa: E731
    xs = [66.0, 69.3, 78.0]
    meio = nova("x", [f(x) for x in xs], [77.8, 78.75, 78.75], [68.2, 68.2, 68.2], aresta=[-1.0, -0.6, -0.4])
    cauda = troco(e7, 1, 16)
    D["e001"] = junta("e001", troco(e1, 0, 19), meio, cauda)
    D["e001"]["cordao"] = [None] * 18 + [76.3, 76.6, 77.4, 77.4, 77.1] + [None] * (len(cauda["topo"]) - 1)
    e24, e49 = m("e024"), m("e049")
    muro = nova("x", [(72.9, 315.7), (61.3, 333.4), (57.2, 330.6), (54.6, 332.4)], [48.5, 48.0, 47.9, 47.9], [44.3, 43.2, 43.7, 44.2], aresta=-0.7)
    D["e024"] = junta("e024", troco(e24, 0, 7), muro)
    D["e024"]["sem_cordao"] = True
    D["gS"] = nova("gS", [(73.2, 314.6), (66.3, 314.7), (60.0, 319.6), (56.0, 322.6), (51.0, 324.4)], [47.9, 47.8, 47.4, 46.95, 46.75],
                   [44.6, 44.8, 45.4, 45.8, 46.3], aresta=-0.3, fim=0.6, sem_cordao=True)
    D["gN"] = nova("gN", [(53.0, 330.7), (57.4, 328.3), (66.0, 322.6), (70.1, 319.5)], [46.75, 47.0, 47.7, 48.1], [46.2, 45.9, 45.0, 44.6],
                   aresta=-0.3, fim=0.6, sem_cordao=True)
    # a cortina assenta na bateria (54) até ao flanco da porta e só daí para nascente desce ao fosso (46,2)
    e3 = D["e003"]
    e3["linha"].insert(2, [49.4, 323.55])
    for k, v in (("topo", 62.4), ("pe", 54.0), ("aresta", -1.1), ("fim", 1.0)):
        e3[k].insert(2, v)
    # flanco da porta da Gaviarra: um só pano até à guarita G03, com a aresta 0,55 m atrás do traçado (perfis do MDS) e o
    # cordão corrido a 53,7 (V10, com a câmara no caminho fundo: 53,5 nas armas e 53,6 na guarita)
    e84, e15 = m("e084"), m("e015")
    D["e015"] = junta("e015", troco(e84, 0, 2), troco(e15, 1, len(e15["linha"])))
    D["e015"]["aresta"][:3] = [-0.55, -0.55, -0.55]
    D["e015"]["topo"][:2] = [55.1, 54.95]
    D["e015"]["cordao"] = [53.8, 53.75, 53.9] + [None] * (len(e15["linha"]) - 2)
    for k in CH + ("linha",):
        D["n007"][k] = D["n007"][k][:4]
    D["n007"]["linha"][3] = [-15.2, -398.0]
    # a contraescarpa do revelim chega à ponte (nuvem: o talude segue de (-23, -392) a (-19,5, -395,3))
    D["e028"]["linha"].insert(0, [-19.6, -395.4])
    for k in CH:
        D["e028"][k].insert(0, D["e028"][k][0])
    # canto do pátio da Gaviarra: a aresta lida a 3,75 m atrás do pé dobrava a face numa lâmina virada ao contrário
    D["e030"]["aresta"][2], D["e030"]["aresta"][3] = -0.7, -1.0
    D["e030"]["fim"][1], D["e030"]["fim"][2] = 0.8, 0.8
    D["e030"]["topo"][2] = 58.4                 # o muro baixo chega ao canto à sua cota; o alto começa no pano seguinte
    # saltos de cota: a 0.7 ligava em rampa o alto de dois vértices, e a nuvem mostra o pano à mesma cota até encostar à
    # obra vizinha (a 0,6-2,6 m de profundidade atrás da aresta). (pano, troço, distância ao início ou, negativa, ao fim, alto do lado do meio)
    for eid, i, x, z in (("e005", 4, 29.4, 68.9), ("e052", 0, 1.3, 58.3), ("e001", 0, 1.3, 58.6), ("e001", 9, -1.0, 59.4), ("e001", 15, -1.0, 73.4),
                         ("e020", 2, -1.0, 49.5), ("e030", 2, 0.35, 63.1), ("e036", 5, -1.0, 53.1)):
        e = D[eid]
        A, B = np.array(e["linha"][i]), np.array(e["linha"][i + 1])
        L = float(np.linalg.norm(B - A))
        x = x if x > 0 else L + x
        novos = [(x, z)] if eid != "e005" else [(x, z), (x + 0.8, 63.7)]
        for y, zz in reversed(novos):
            e["linha"].insert(i + 1, (A + (B - A) * y / L).tolist())
            for k in ("pe", "aresta", "fim"):
                e[k].insert(i + 1, e[k][i] + (e[k][i + 1] - e[k][i]) * y / L)
            e["topo"].insert(i + 1, zz)
            if "cordao" in e:
                e["cordao"].insert(i + 1, None)
    # muro de dentro da Coroada: direito por cima da saída do túnel, como o bordo norte do terraço no drone zenital (V07).
    # A nuvem dava aí um recanto de 1,4 m, que é o vão da porta de dentro visto de cima
    e33 = D["e033"]
    rec = nova("x", [(-4.51, -303.28), (-15.0, -303.2), (-18.41, -302.57)], [80.06, 80.0, 79.76], [74.12, 74.12, 74.5], aresta=[-0.1, -0.1, -0.5])
    D["e033"] = junta("e033", troco(e33, 0, 4), rec, troco(e33, 6, 7))
    revelim_coroada(D)
    # Porta do Meio, face da vila (V14; medidas.md, 2): pano a prumo sem cordão, de 11,9 m, capeado a 78,15; o canto poente volta para
    # trás e morre na encosta. Era o pano corrido da 0.7, com talude, cordão e o parapeito 0,7 m mais baixo
    e35 = D["e035"]
    D["e035"] = troco(e35, 0, 6)
    for k, v in (("linha", [81.75, -63.86]), ("topo", 77.41), ("pe", 71.2), ("aresta", -0.4), ("fim", 1.0)):
        D["e035"][k].append(v)
    q = b.Loc((78.71, -62.47), (0.3762, 0.9265))
    D["meioN"] = nova("meioN", [q.p(-2.98, 0), q.p(8.92, 0), q.p(9.0, -3.3)], [78.15, 78.15, 77.6], [71.2, 71.2, 74.8], aresta=0.0, fim=0.0, talude=0.0)
    # Revelim da Coroada, porta de fora: cordão a 74,7 e crista a 76,3 (NO) e 75,6 (SE), de face a t -2,1 em 71 e -2,7 em 75 (nuvem)
    D["e000r"]["ajuste"] = dict(o=(-12.8, -390.9), n=(-0.661, -0.751), s=[-7.0, -2.0, 4.0, 7.5], zc=[74.6] * 4, topo=[76.3, 76.3, 75.65, 75.6], t=[-2.72] * 4, bt=0.15)
    # Portas do Sol: toda a cortina é de silharia, com uma banqueta a 64,65 na porta (nuvem, V03 e V13)
    S = [-27.9, -14.0, 0.0, 10.0, 36.4]
    D["e005"]["banqueta"] = dict(o=(152.4, -33.7), n=(0.866, -0.5), s=S, z=[65.6, 65.05, 64.65, 64.1, 62.8])
    # Revelim da Gaviarra, por dentro (Street View, set. 2017): os panos do pátio são lisos até ao capeamento, sem cordão
    e8 = m("e008")
    D["e008p"] = troco(e8, 0, 4, id="e008p", sem_cordao=True)
    D["e008"] = troco(e8, 3, len(e8["linha"]))
    NOVAS.update({"gS", "gN", "e024", "meioN"})


def revelim_coroada(D):
    """Pátio do revelim da Coroada (V16; medidas.md, 4), pelas arestas lidas na nuvem: pano da porta e muros poente, nascente, norte, do
    espigão e solto, a prumo e capeados. A 0.7 tinha-os partidos em ombros e em degraus, e faltavam o solto e o do espigão."""
    D["e048"] = nova("e048", [(6.0, -375.2), (7.0, -381.35), (5.15, -384.15), (-7.35, -373.5), (-7.05, -372.95), (2.1, -362.2)], [73.3, 75.05, 76.6, 76.6, 75.6, 72.85],
                     [71.5, 71.5, 71.35, 71.4, 71.45, 72.0], aresta=0.0, fim=0.0, talude=0.03)
    D["e056"] = nova("e056", [(10.9, -360.7), (20.15, -361.84), (20.6, -361.9), (13.1, -377.9), (9.0, -388.4)], [73.05, 75.45, 76.0, 76.1, 76.15], [72.25, 72.5, 72.5, 72.3, 75.4], aresta=0.0, fim=0.0, talude=0.03)
    D["solto"] = nova("solto", [(13.25, -377.75), (10.9, -377.0), (10.3, -374.0)], [74.4, 73.95, 72.75], [72.25, 72.25, 72.2], aresta=0.0, fim=0.0, talude=0.0)
    NOVAS.update({"e048", "e056", "solto"})


def coser(novas, velhas, dmax=4.5):
    """As pontas soltas das escarpas novas encostam ao pano ou à ponta mais próxima (até 4,5 m): eram troços partidos."""
    todas = {e["id"]: shapely.LineString(e["linha"]) for e in velhas + novas}
    n = 0
    for e in novas:
        for i, viz in ((0, 1), (-1, -2)):
            p = shapely.Point(e["linha"][i])
            cand = [(g.distance(p), k) for k, g in todas.items() if k != e["id"]]
            d, k = min(cand)
            if 0.05 < d < dmax:
                q = shapely.get_parts(shapely.ops.nearest_points(todas[k], p)[0])[0]
                u = np.array(q.coords[0]) - np.array(e["linha"][viz])
                v = np.array(e["linha"][i]) - np.array(e["linha"][viz])
                if u @ v > 0.5 * np.linalg.norm(u) * np.linalg.norm(v):      # sem dobrar o muro para trás
                    e["linha"][i] = list(q.coords[0])
                    todas[e["id"]] = shapely.LineString(e["linha"])
                    n += 1
    print("  pontas cosidas nas escarpas novas:", n)


def ligar(es, dmax=16.0):
    """Panos seguidos com um troço por traçar: quando a nuvem mostra o mesmo degrau (2 m ou mais) a todo o comprimento do
    intervalo, o pano de trás prolonga-se até ao começo do seguinte."""
    feitos, usados = [], set()
    for a in es:
        p, u = np.array(a["linha"][-1]), unit(np.array(a["linha"][-1]) - np.array(a["linha"][-2]))
        melhor = None
        for c in es:
            q, v = np.array(c["linha"][0]), unit(np.array(c["linha"][1]) - np.array(c["linha"][0]))
            L = float(np.linalg.norm(q - p))
            if c is a or c["id"] in usados or not 0.3 < L < dmax or abs(a["topo"][-1] - c["topo"][0]) > 1.6 or (melhor and melhor[0] < L):
                continue
            g = (q - p) / L
            if u @ g < 0.8 or v @ g < 0.8:
                continue
            n = np.array([g[1], -g[0]])
            t = p + (q - p) * np.linspace(0.1, 0.9, 9)[:, None]
            m = lambda d: K.cota(*(t + n * d).T)  # noqa: E731,B023
            h = np.maximum(m(-2), m(-3)) - np.minimum(m(2), m(3))
            if h.min() >= 1.2 and np.percentile(h, 25) >= 2.0:             # os cortes das canhoneiras baixam um ou outro ponto
                melhor = (L, c)
        if melhor:
            c = melhor[1]
            usados.add(c["id"])
            for k in ("linha",) + CH:
                a[k].append(c[k][0])
            if "cordao" in a:
                a["cordao"].append(None)
            feitos.append(f"{a['id']}-{c['id']} {melhor[0]:.1f}")
    print("  troços ligados:", len(feitos), ", ".join(feitos))
    K.MEDIDAS["escarpas_ligadas"] = feitos


def unir(es, dmax=0.35):
    """Panos que se tocam nas pontas passam a um só: varridos à parte, cada um acabava a direito e nos cunhais as duas
    pontas atravessavam-se (São Jerónimo, V01) ou deixavam uma fenda a pique."""
    semc = lambda e: bool(e["id"] in NOVAS or e.get("sem_cordao"))  # noqa: E731
    feitos, i = [], 0
    while i < len(es):
        a = es[i]
        for j, c in enumerate(es):
            if c is a or {a["id"], c["id"]} & MANUAIS or np.hypot(*(np.array(a["linha"][-1]) - c["linha"][0])) > dmax or abs(a["topo"][-1] - c["topo"][0]) > 1.7:
                continue
            t1, t2 = unit(np.array(a["linha"][-1]) - a["linha"][-2]), unit(np.array(c["linha"][1]) - c["linha"][0])
            ang = math.degrees(math.acos(float(np.clip(t1 @ t2, -1, 1))))
            if ang > 120 or (semc(a) != semc(c) and ang < 25):
                continue
            for k in ("linha",) + CH:
                meio = (np.array(a[k][-1]) + np.array(c[k][0])) / 2
                a[k] = [*a[k][:-1], meio.tolist() if k == "linha" else float(meio), *c[k][1:]]
            if "cordao" in a or "cordao" in c:
                n = len(c["linha"])
                ca = a.get("cordao") or [None] * (len(a["linha"]) - n + 1)
                a["cordao"] = [*ca[:-1], ca[-1], *(c.get("cordao") or [None] * n)[1:]]
            if semc(a) or semc(c):
                a["sem_cordao"] = True
            feitos.append(a["id"] + "+" + c["id"])
            es.pop(j)
            i = -1
            break
        i += 1
    print("  panos unidos nas pontas:", len(feitos), ", ".join(feitos))
    K.MEDIDAS["escarpas_unidas"] = feitos


def preparar():
    D = {e["id"]: e for e in json.loads((DADOS / "escarpas.json").read_text())}
    N = json.loads((DADOS / "escarpas_novas.json").read_text())
    NOVAS.update(e["id"] for e in N)
    D.update({e["id"]: e for e in N})
    acertar(D)
    novas = [e for e in D.values() if e["id"][0] == "n"]
    coser(novas, [e for e in D.values() if e["id"][0] != "n"])
    ESC[:] = list(D.values())
    ligar(ESC)
    unir(ESC)
    # flanco SE do revelim do Sol: o pavimento do fosso passava 5 m para cima do terrapleno (ortofoto: palha até à aresta)
    b.CHAO.append(("terra", shapely.Polygon([(193.2, -5.2), (214.6, 15.6), (209.8, 20.4), (188.4, -0.4)])))
    # a estrada do fosso dá a volta à ponta do Faro (ortofoto 2025); o traçado do OSM passava por cima do baluarte
    b.CHAO.append(("asfalto", shapely.Polygon([(220.5, 67), (237, 33.5), (238, 26), (213.8, -1.5), (206, -9), (200, -15), (194, -8), (196.5, -5.2), (215.8, 14), (229, 26.3), (227.6, 30.6), (209.6, 66)])))
    b.CHAO.append(("terra", shapely.Polygon([(212.0, 15.0), (215.6, 14.4), (228.6, 26.6), (227.0, 30.4), (222, 34), (208, 20)])))


# ---------------------------------------------------------------- geometria de um pano

def _bandas(P, uv, cor, sem):
    """Parte uma face pelas juntas direitas da imagem da alvenaria (de pedra.BANDA em pedra.BANDA): cada banda de cada pano vai buscar
    outro sítio da imagem, direita ou espelhada, e a emenda cai sempre numa junta. Devolve [(pontos, uv, cor)]."""
    H = pedra.BANDA
    v0 = np.random.default_rng(sem).uniform(0, H)
    q = np.column_stack([np.asarray(P, float), np.asarray(uv, float), np.asarray(cor, float)])
    q[:, 4] += v0
    out = []
    for k in range(int(np.floor(q[:, 4].min() / H + 1e-4)), int(np.ceil(q[:, 4].max() / H - 1e-4))):
        r = q
        for lim, sg in ((k * H, 1), ((k + 1) * H, -1)):
            d = (r[:, 4] - lim) * sg
            d[np.abs(d) < 2e-4] = 0
            t = []
            for i in range(len(r)):
                j = (i + 1) % len(r)
                if d[i] >= 0:
                    t.append(r[i])
                if d[i] * d[j] < 0:
                    t.append(r[i] + (r[j] - r[i]) * d[i] / (d[i] - d[j]))
            r = np.array(t)
            if len(r) < 3:
                break
        if len(r) < 3:
            continue
        g = np.random.default_rng((sem, k + 1000))
        of, lado, b_ = g.uniform(0, 9), g.choice([-1, 1]), int(g.integers(2))
        out.append((r[:, :3], np.column_stack([lado * r[:, 3] + of, r[:, 4] - k * H + b_ * H]), r[:, 5:]))
    return out


SILHARES = []          # quadriláteros de silharia: (cantos, u à esquerda, u à direita, cor dos cantos), para a pedra da porta continuar a do pano
# panos com tom próprio: (fator da cor, força da escorrência, força do musgo). A face da vila do Meio é de um granito cinzento-arroxeado (V14)
TONS = {"meioN": ((1.30, 1.47, 2.4), 0.5, 0.15)}


LONGE = np.array([0.92, 0.86, 0.77])      # a silharia do Sol longe do arco, a caminho do tom da alvenaria vizinha (V03); junto dele fica cinzenta (V13)


def cor_banqueta(c, s, longe):
    """Banqueta das Portas do Sol: pedra, com erva seca só em troços soltos (menos de metade do comprimento), sem risca corrida."""
    from .acabamento import ACABADOS, ERVA, hexa
    pd = np.array(hexa(ACABADOS["silharia"][1])) ** 2.2 / np.array(hexa(ERVA)) ** 2.2
    g = np.clip((pedra.ruido(s, s * 0, 2.6, 51) - 0.55) * 5, 0, 1) * (0.35 + 0.65 * pedra.ruido(s, s * 0, 1.1, 52))
    print(f"  banqueta do Sol: erva em {100 * float((g > 0.25).mean()):.0f} % do comprimento")
    return c * 0.86 * longe * pd * (1 - g)[:, None] + 0.72 * (0.8 + 0.35 * pedra.ruido(s, s * 0, 1.7, 53))[:, None] * g[:, None]


def varrer(m, linha, perfil, mats, fechar=True, zc=None, lancos=1, tom=None, arco=None):
    """Varre um perfil [(afastamento para fora, cota)] ao longo do traçado (o exterior fica à direita), com UV corrido."""
    sem = int(abs(float(linha[0][0]) * 977 + float(linha[0][1]) * 3571 + float(linha[-1][0]) * 131)) % 2 ** 31
    cordao = {i + 3 for i, x in enumerate(mats) if x == COD and i >= 2}          # os nós de cima do cordão (a face ganha três)
    n = len(linha)
    cols = [np.column_stack([K.desvio(linha, -np.broadcast_to(np.asarray(o, float), (n,))), np.broadcast_to(np.asarray(z, float), (n,))]) for o, z in perfil]
    u = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(linha, axis=0), axis=1))]) + float(linha[0][0]) * 0.37
    pe = cols[0][:, 2] + 1.0
    if zc is not None:
        # nós a cada 0,9 m só para a cor por vértice: a geometria é a mesma, os pontos ficam nas arestas direitas
        ss = [np.linspace(a_, c_, max(1, int(math.ceil((c_ - a_) / 0.9))) + 1)[:-1] for a_, c_ in zip(u, u[1:])]
        ss = np.concatenate(ss + [[u[-1]]])
        f = lambda v: np.column_stack([np.interp(ss, u, v[:, i]) for i in range(v.shape[1])])  # noqa: E731
        linha, cols, pe, zc = f(np.asarray(linha, float)), [f(c) for c in cols], np.interp(ss, u, pe), np.interp(ss, u, zc)
        off = [np.interp(ss, u, np.broadcast_to(np.asarray(p[0], float), (n,))) for p in perfil]
        u, n = ss, len(ss)
        # a face partida em quatro alturas, para a escorrência sob o cordão
        alt = np.maximum(cols[1][:, 2] - cols[0][:, 2], 0.1)
        base, cima, o0, o1 = cols[0], cols[1], off[0], off[1]
        for q, t in enumerate((np.full(n, 0.33), np.clip(1 - 2.0 / alt, 0.45, 0.78), np.clip(1 - 0.8 / alt, 0.80, 0.97))):
            cols.insert(1 + q, base + (cima - base) * t[:, None])
            off.insert(1 + q, o0 + (o1 - o0) * t)
        perfil = [(o, None) for o in off]
        mats = [mats[0]] * 3 + list(mats)
        cc = [pedra.tons_pano(c, u, zc - c[:, 2], c[:, 2] - pe, "face" if i < 4 + lancos else "cordao" if i in cordao else "topo", **({"agua": tom[1], "norte": tom[2]} if tom else {})) for i, c in enumerate(cols)]
        if tom:
            cc = [np.clip(c * np.array(tom[0]), 0.05, 2.0) if i < 4 + lancos else c for i, c in enumerate(cc)]
        if arco:
            sa = np.abs(b.Loc(arco["o"], arco["n"]).st(np.asarray(linha)[:, 0], np.asarray(linha)[:, 1])[0])
            longe = 1 + (LONGE - 1) * (np.clip((sa - 6.0) / 8.0, 0, 1) ** 2 * (3 - 2 * np.clip((sa - 6.0) / 8.0, 0, 1)))[:, None]
            cc = [c * longe if i < 4 + lancos else c for i, c in enumerate(cc)]
            erva = cor_banqueta(cc[mats.index(ERJ)] / longe, u, longe)
    for k in range(len(cols) - 1):
        A, B = cols[k], cols[k + 1]
        larg = np.linalg.norm(B - A, axis=1)
        pique = float(np.median(np.abs(B[:, 2] - A[:, 2]) / np.maximum(larg, 1e-6))) > 0.6
        va, vb = (A[:, 2], B[:, 2]) if pique else (np.zeros(n), larg)
        for i in range(n - 1):
            if larg[i] < 1e-4 and larg[i + 1] < 1e-4:
                continue
            # a normal certa vem do perfil: nos cantos reentrantes apertados as faces dobram-se e o recálculo virava-as
            t = linha[i + 1] - linha[i]
            do = float(np.median(np.broadcast_to(np.asarray(perfil[k + 1][0], float) - np.asarray(perfil[k][0], float), (n,))))
            dz = float(np.median(B[:, 2] - A[:, 2]))
            q = np.array([t[1] * dz, -t[0] * dz, -do * np.hypot(*t)])
            if zc is not None and mats[k] == ALV:
                for P_, uv_, cor_ in _bandas([A[i], A[i + 1], B[i + 1], B[i]], [(u[i], va[i]), (u[i + 1], va[i + 1]), (u[i + 1], vb[i + 1]), (u[i], vb[i])],
                                             [cc[k][i], cc[k][i + 1], cc[k + 1][i + 1], cc[k + 1][i]], sem):
                    if np.linalg.norm(q) > 1e-9:
                        m.fixas[len(m.f)] = tuple(q / np.linalg.norm(q))
                    m.cor[len(m.f)] = cor_
                    m.face(P_, ALV, uv=uv_)
                continue
            if np.linalg.norm(q) > 1e-9:
                m.fixas[len(m.f)] = tuple(q / np.linalg.norm(q))
            if zc is not None:
                m.cor[len(m.f)] = [cc[k][i], cc[k][i + 1], cc[k + 1][i + 1], cc[k + 1][i]]
                if arco and mats[k] == ERJ:
                    m.cor[len(m.f)] = [erva[i], erva[i + 1], erva[i + 1], erva[i]]
                if mats[k] == SIL:
                    SILHARES.append((np.array([A[i], A[i + 1], B[i + 1], B[i]]), u[i], u[i + 1], np.array(m.cor[len(m.f)])))
            m.face([A[i], A[i + 1], B[i + 1], B[i]], mats[k], uv=[(u[i], va[i]), (u[i + 1], va[i + 1]), (u[i + 1], vb[i + 1]), (u[i], vb[i])])
    if fechar:
        m.face([c[0] for c in cols], mats[0])
        m.face([c[-1] for c in cols][::-1], mats[0])
    return cols


_ARV = None


def espaco_livre(lin, eid, dmax=5.0):
    """Distância, para dentro de cada vértice, até ao traçado de outra escarpa (inf se não houver até 5 m): nos muros
    estreitos as duas faces não se podem cruzar."""
    global _ARV
    if _ARV is None:
        P, I = [], []
        for e in ESC:
            q = K.densificar(np.array(e["linha"], float), 0.5)
            P.append(q)
            I += [e["id"]] * len(q)
        _ARV = cKDTree(np.vstack(P)), np.array(I)
    arv, ids = _ARV
    n, dl = len(lin), np.full(len(lin), np.inf)
    for i in range(n):
        t = unit(lin[min(i + 1, n - 1)] - lin[max(i - 1, 0)])
        nr = np.array([t[1], -t[0]])
        for d in np.arange(0.5, dmax + 0.01, 0.3):
            dd, k = arv.query(lin[i] - nr * d, k=4)
            if any(x < 0.6 and ids[j] != eid for x, j in zip(dd, k)):
                dl[i] = d
                break
    # nas pontas cosidas a outro pano, o pano seguinte não conta como muro paralelo
    for i, v in ((0, 1), (n - 1, n - 2)):
        if any(x < 0.3 and ids[j] != eid for x, j in zip(*arv.query(lin[i], k=4))):
            dl[i] = dl[v]
    return dl


def _nos(lin, arrs, novos):
    """Junta vértices às distâncias `novos` ao longo do traçado."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lin, axis=0), axis=1))])
    novos = [x for x in novos if 0.03 < x < s[-1] - 0.03 and np.abs(s - x).min() > 0.03]
    if not novos:
        return lin, arrs, s
    ss = np.unique(np.concatenate([s, np.round(novos, 4)]))
    f = lambda v: np.interp(ss, s, v)  # noqa: E731
    return np.column_stack([f(lin[:, 0]), f(lin[:, 1])]), [f(v) for v in arrs], ss


AFINS = {}
SUBIDAS = {}              # panos que subiram até ao terrapleno da nuvem (motivo no autoexame)
MANUAIS = {"gS", "gN", "e024", "e033", "meioN", "e048", "e056", "solto"}       # refeitos à mão em acertar()


def afinar(eid, lin, topo, a, pe):
    """A aresta de fora do parapeito, medida na nuvem em perfis transversais de 25 em 25 cm. A 0.7 tomava como alto do pano
    o ponto mais alto do parapeito de terra, 2 a 4 m para dentro: o pano ficava recuado e até 1,7 m alto de mais (V07: os
    cortes das canhoneiras têm 7 a 8 m, da plataforma à aresta). O traçado em planta é o mesmo."""
    from . import portas
    n = len(lin)
    tg = np.array([unit(lin[min(i + 1, n - 1)] - lin[max(i - 1, 0)]) for i in range(n)])
    nr = np.column_stack([tg[:, 1], -tg[:, 0]])
    off = np.arange(2.0, -4.01, -0.25)
    Z = np.array([K.cota(*(lin + nr * o).T) for o in off])                              # de fora para dentro
    cima = np.median(np.array([K.cota(*(lin + nr * o).T) for o in (-1.25, -1.5, -1.75, -2.0)]), axis=0)
    k = (Z >= cima - 0.45).argmax(0)
    am = np.clip(off[k] + 0.1, -1.5, -0.2)
    zm = np.array([Z[min(k[i] + 1, len(off) - 1), i] for i in range(n)])
    ang = angulos(lin)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lin, axis=0), axis=1))])
    bom = (cima - pe > 1.5)
    for i in np.nonzero(ang > 25)[0]:
        bom &= np.abs(s - s[i]) > 1.2                                                 # nos cunhais o perfil apanha os dois panos
    bom[[0, -1]] = False
    tp = np.full(n, np.inf)
    for (pid, ponta), v in portas.VAOS.items():
        tp = np.minimum(tp, np.hypot(*(lin - v["p"][:2]).T) - (3.0 if (pid, ponta) in portas.APRUMO else 0.0) + (9.0 if v.get("alto") else 0.0))
    if bom.sum() < 1:
        return topo, np.maximum(a, -1.0)
    j = np.nonzero(bom)[0]
    # mediana dos cinco perfis vizinhos no mesmo pano
    lado = np.cumsum(ang > 25)
    fa, fz = np.empty(n), np.empty(n)
    for i in range(n):
        m = j[np.argsort(np.abs(s[j] - s[i]) + 100 * (lado[j] != lado[i]) * (ang[i] <= 25))[:5]]
        fa[i] = np.median(am[m])
        z_ = j[np.argsort(np.abs(s[j] - s[i]) + 100 * (lado[j] != lado[i]) * (ang[i] <= 25))[:3]]
        fz[i] = np.median(zm[z_])
    novo_a = np.where(tp < 5.0, np.maximum(a, -1.0), fa)
    dif = topo - (fz + 0.1)
    # a descida entra e sai em rampa (uns 5 m): ligada e desligada nó a nó deixava ressaltos de 0,9 m na crista
    dif = np.where(tp < 5.0, 0.0, np.clip(dif, 0, None))
    peso = np.exp(-0.5 * ((s[:, None] - s[None, :]) / 2.2) ** 2)
    novo_t = topo - np.where(tp < 3.5, 0.0, peso @ dif / peso.sum(1))
    # e onde a nuvem mostra o pano a pique até um terrapleno mais alto do que a capa, o pano sobe até ele (o traçado não muda):
    # a 0.7 tinha aí o alto 0,7 a 4 m curto e a terra caía a pique atrás da capa
    alto_n = np.median(np.array([K.cota(*(lin + nr * o).T) for o in (-1.5, -2.0, -2.5)]), axis=0)
    falta = np.where(bom & (tp > 6.0), np.clip(alto_n - 0.25 - novo_t, 0, None), 0.0)
    falta = np.where(falta > 0.55, falta, 0.0)
    if falta.max() > 0:
        # mediana ao longo do pano (sem os merlões soltos) e entradas em rampa
        viz = [j[np.argsort(np.abs(s[j] - s[i]))[:3]] for i in range(n)]
        fm = np.array([np.median(falta[v]) if np.abs(s[v] - s[i]).min() < 6 else 0.0 for i, v in enumerate(viz)])
        fm = np.where(tp > 6.0, fm, 0.0)
        novo_t = novo_t + peso @ fm / peso.sum(1)
        SUBIDAS[eid] = dict(m=round(float(s[fm > 0].max() - s[fm > 0].min()), 1) if (fm > 0).any() else 0.0, mediana=round(float(np.median(fm[fm > 0])), 2) if (fm > 0).any() else 0.0, max=round(float((novo_t - topo).max()), 2))
    AFINS[eid] = dict(aresta=[round(float(np.median(a)), 2), round(float(np.median(novo_a)), 2)], baixou=round(float(np.median(topo - novo_t)), 2), max=round(float((topo - novo_t).max()), 2))
    return novo_t, novo_a


def _vaos(lin, arrs):
    """Vãos das portas abertos no próprio pano: na largura do vão a face começa no intradorso do arco (zbot)."""
    from . import portas
    marcas = []
    for (pid, ponta), v in portas.VAOS.items():
        p0, n_ = np.array(v["p"][:2]), unit(np.array(v["n"], float))
        t_, r = np.array([-n_[1], n_[0]]), v["r"] + 0.03
        s_, d_ = (lin - p0) @ t_, (lin - p0) @ n_
        melhor = None
        for i in range(len(lin) - 1):
            if s_[i] * s_[i + 1] > 0 or abs(s_[i] - s_[i + 1]) < 1e-6:
                continue
            tg = unit(lin[i + 1] - lin[i])
            f = -s_[i] / (s_[i + 1] - s_[i])
            dd = d_[i] + (d_[i + 1] - d_[i]) * f
            if np.array([tg[1], -tg[0]]) @ n_ > 0.7 and abs(dd) < 3.2 and (melhor is None or abs(dd) < abs(melhor[1])):
                melhor = (i, dd, f, tg)
        if melhor:
            i, dd, f, tg = melhor
            s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lin, axis=0), axis=1))])
            s0 = s[i] + f * (s[i + 1] - s[i])
            k = abs(float(tg @ t_))
            marcas.append(((pid, ponta), s0, r / k, k, v, lin[i] + (lin[i + 1] - lin[i]) * f, np.array([tg[1], -tg[0]])))
    for _, s0, w, *_ in marcas:
        lin, arrs, _ = _nos(lin, arrs, [s0 + w * x for x in np.linspace(-1, 1, 25)] + [s0 - w - 0.02, s0 + w + 0.02, s0 - w - 0.6, s0 + w + 0.6])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lin, axis=0), axis=1))])
    zbot, perto = np.full(len(lin), -np.inf), np.full(len(lin), np.nan)
    livre = np.zeros(len(lin), bool)
    for ch, s0, w, k, v, q, nr in marcas:
        x = (s - s0) * k
        m_ = np.abs(s - s0) <= w + 1e-3
        r = v["r"] + 0.03
        zbot[m_] = v["p"][2] + v["omb"] + np.sqrt(np.clip(r * r - x[m_] ** 2, 0, None))
        if not v.get("alto"):
            perto[np.abs(s - s0) <= w + 0.55] = v["p"][2]
        livre |= m_ & bool(v.get("solto"))
        i = int(np.argmin(np.abs(s - s0)))
        PANO_BOCA[ch] = dict(i=i, q=q, nr=nr)
    return lin, arrs, zbot, perto, [mm[0] for mm in marcas], livre


def _meio(lin):
    out, ang = np.zeros(len(lin)), angulos(lin)
    for i in np.nonzero(ang > 60)[0]:
        out[i] = (math.pi - math.radians(float(ang[i]))) / 2
    return out


def pe_nuvem(eid, lin, pf, pe0, topo):
    """O pé do pano ao longo do traçado, lido na nuvem 0,9 a 2,1 m à frente da face e alisado (mediana de 5 m e média pesada de
    2,2 m): a direito, sem os degraus dos vértices nem as ondas dos merlões vizinhos. Onde o chão à frente é uma encosta ou outra obra,
    vale menos e não sobe mais de 0,6 m acima do pé da 0.7. Devolve (s, cota, declive para fora)."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lin, axis=0), axis=1))])
    ss = np.unique(np.concatenate([np.arange(0, s[-1], 0.5), [s[-1]]]))
    k = np.clip(np.searchsorted(s, ss, side="right") - 1, 0, len(s) - 2)
    t = (lin[k + 1] - lin[k]) / np.maximum(np.linalg.norm(lin[k + 1] - lin[k], axis=1), 1e-9)[:, None]
    n = np.column_stack([t[:, 1], -t[:, 0]])
    q = np.column_stack([np.interp(ss, s, lin[:, i]) for i in (0, 1)])
    f, p0, tp = (np.interp(ss, s, v) for v in (pf, pe0, topo))
    Z = np.array([K.cota(*(q + n * (f + o)[:, None]).T) for o in (0.9, 1.3, 1.7, 2.1)])
    z, g = np.median(Z, axis=0), (Z[3] - Z[0]) / 1.2
    w = np.exp(-(g * 1.2) ** 2)
    arv, ids = _ARV
    for o in (0.9, 2.1):
        dd, j = arv.query(q + n * (f + o)[:, None], k=8, distance_upper_bound=1.6)
        w[((dd < 1.6) & (ids[np.minimum(j, len(ids) - 1)] != eid)).any(1)] = 0.01
    fia = w > 0.35
    z = np.clip(z, p0 - 3.0, np.minimum(np.where(fia, p0 + 3.6, p0 + 0.6), tp - 0.9))
    P = np.abs(ss[:, None] - ss[None, :])
    med = np.empty(len(ss))
    for i in range(len(ss)):
        v = np.nonzero(P[i] <= 2.5)[0]
        v = v[np.argsort(z[v])]
        c = np.cumsum(w[v] + 1e-3)
        med[i] = z[v[np.searchsorted(c, c[-1] / 2)]]
    G = np.exp(-0.5 * (P / 2.2) ** 2) * (w + 1e-3)
    z = G @ med / G.sum(1)
    # onde a linha larga (reta local de 6 m de desvio) fica a menos de meio metro da leitura, vale ela: na falsa-braga da Coroada
    # (e032, n011) sobravam ondas de 0,4 m a cada 8 m, que são ruído de uma faixa de 3 m entre dois muros
    W = np.exp(-0.5 * (P / 6.0) ** 2) * (w + 1e-3)
    dx = ss[None, :] - ss[:, None]
    s0, s1, s2 = W.sum(1), (W * dx).sum(1), (W * dx ** 2).sum(1)
    t0, t1 = W @ med, (W * dx) @ med
    zl = (s2 * t0 - s1 * t1) / np.maximum(s0 * s2 - s1 ** 2, 1e-9)
    k = np.clip((np.abs(zl - z) - 0.45) / 0.45, 0, 1)
    k = np.array([k[P[i] < 5].max() for i in range(len(ss))])                  # a passagem de uma à outra faz-se em 5 m
    k = (G @ k) / G.sum(1)
    return ss, zl + (z - zl) * k, np.clip(G @ g / G.sum(1), -0.5, 0.3)


def escarpa(e, m, mq):
    from . import canhoneiras
    lin = np.array(e["linha"], float)
    s07, pe07 = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lin, axis=0), axis=1))]), np.array(e["pe"], float)
    cord = np.array([np.nan if v is None else v for v in e.get("cordao", [None] * len(lin))], float)
    topo, pe, fim = (np.array(e[k], float) for k in ("topo", "pe", "fim"))
    a = np.clip(np.array(e["aresta"], float), -2.0, 1.0)
    hm = float(np.median(np.maximum(topo - pe, 0.5)))
    alto = hm > 5.0
    # onde o alto salta mais de 2,5 m num troço comprido (muro baixo encostado a pano alto), degrau junto ao vértice alto
    ins = []
    for i in range(len(lin) - 1):
        seg = float(np.linalg.norm(lin[i + 1] - lin[i]))
        if abs(topo[i + 1] - topo[i]) > 2.5 and seg > 1.6:
            ins.append((i, i + 1 if topo[i + 1] > topo[i] else i, seg))
    prumo = "talude" in e
    if prumo:
        ins = []
    for i, al, seg in reversed(ins):
        bx = i if al == i + 1 else i + 1
        q = lin[al] + (lin[bx] - lin[al]) * 0.8 / seg
        lin = np.insert(lin, i + 1, q, axis=0)
        topo, pe, fim, a, cord = (np.insert(v, i + 1, v[bx]) for v in (topo, pe, fim, a, cord))
    # cordão: 1,1 m abaixo do alto (0.7), ou à cota dada
    zc0 = topo - (PARAPEITO if alto else 0.35)
    zc0 = np.where(np.isfinite(cord), cord, zc0)
    arrs = [topo, pe, a, fim, zc0]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lin, axis=0), axis=1))])
    lin, arrs, s = _nos(lin, arrs, [x for p, q in zip(s, s[1:]) if q - p > 3.6 for x in np.linspace(p, q, int(math.ceil((q - p) / 3.0)) + 1)[1:-1]])
    if e["id"] not in MANUAIS:
        t_, a_ = afinar(e["id"], lin, arrs[0], arrs[2], arrs[1])
        arrs[4] = np.where(np.isfinite(np.interp(np.arange(len(lin)), np.arange(len(lin)), arrs[4])), arrs[4] - (arrs[0] - t_), arrs[4])
        arrs[0], arrs[2] = t_, a_
    lin, arrs, _ = _nos(lin, arrs, canhoneiras.vertices(lin))
    lin, arrs, zbot, sole, bocas, livre = _vaos(lin, arrs)
    topo, pe, a, fim, zc = arrs
    aj, bq = e.get("ajuste"), e.get("banqueta")
    if aj or bq:                    # cotas e aresta dadas junto a uma porta (medidas.md), por cima das da nuvem larga
        o_ = aj or bq
        sl, tl = b.Loc(o_["o"], o_["n"]).st(lin[:, 0], lin[:, 1])
        dentro_ = (np.abs(tl) < 3.0) & (sl >= o_["s"][0]) & (sl <= o_["s"][-1])
    if aj:
        g = lambda k, v: np.where(dentro_, np.interp(sl, aj["s"], aj[k]), v)  # noqa: E731
        topo, zc, a = g("topo", topo), g("zc", zc), np.where(dentro_, np.interp(sl, aj["s"], aj["t"]) - tl, a)
    if bq:
        zq = np.interp(sl, bq["s"], bq["z"])
        a = np.where(dentro_, -0.75 - 0.125 * (zc - 0.17 - zq - 0.35) - tl, a)
    md = _meio(lin)
    # nós extra dos dois lados dos cunhais agudos, onde a capa e o maciço deixam de caber até à bissetriz
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lin, axis=0), axis=1))])
    lim = np.full(len(lin), np.inf)
    for i in np.nonzero(md)[0]:
        perto = np.abs(s - s[i]) < 25
        lim[perto] = np.minimum(lim[perto], np.abs(s - s[i])[perto] * math.tan(md[i]) + 0.05)
    T = lambda i: unit(lin[min(i + 1, len(lin) - 1)] - lin[max(i - 1, 0)])  # noqa: E731
    tg = np.array([T(i) for i in range(len(lin))])
    nr = np.column_stack([tg[:, 1], -tg[:, 0]])
    h = np.maximum(topo - pe, 0.5)
    bt = np.clip((fim - a) / h, 0.10, 0.25)          # talude: o MDT de 50 cm alarga a faixa da escarpa
    if prumo:
        bt = np.full(len(lin), float(e["talude"]))
    if aj:
        bt = np.where(dentro_, aj["bt"], bt)
    dl = espaco_livre(lin, e["id"])
    estreito = np.isfinite(dl)
    a = np.where(estreito & (not prumo), np.maximum(a, -(dl / 2 - 0.6)), a)
    # o pé segue a nuvem 1,6 m à frente da face (até 0,6 m acima e 3 m abaixo do traçado): sem frestas por baixo do pano
    pf = a + bt * (zc - pe)
    if bq:
        pf = np.where(dentro_, 0.70 - tl, pf)
    fr = lin + nr * (pf + 1.4)[:, None]
    pn = np.clip(K.cota(fr[:, 0], fr[:, 1]), pe - 3.0, pe + 0.6)
    pn = np.where(np.isfinite(sole), sole, pn)
    # e nos panos traçados à máquina, alisado ao longo do pano (sem ondas nem covas)
    liso = e["id"] not in MANUAIS and not e["id"].startswith("e015")
    sn = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lin, axis=0), axis=1))])
    if liso:
        pp = pe_nuvem(e["id"], lin, pf, np.interp(sn, s07, pe07), topo)
        pn = np.where(np.isfinite(sole), sole, np.interp(sn, pp[0], pp[1]))
    # o fundo da face vai abaixo do ponto mais baixo do chão até 2,4 m à frente (no Socorro o fosso cai 8 m mesmo ao pé)
    baixo = np.min([K.cota(*(lin + nr * (pf + t)[:, None]).T) for t in (0.6, 1.4, 2.4)], axis=0)
    zf = np.maximum(np.minimum(np.minimum(pe, pn), np.clip(baixo, pe - 9.0, None)) - 1.0, zbot)
    # a face de trás da capa desce abaixo da terra que segura (que é do campo.py)
    oc = np.maximum(a - 0.62, np.minimum(a - 0.12, -lim))
    q = lin + nr * (oc - 1.0)[:, None]
    zi = np.clip(K.cota(q[:, 0], q[:, 1]), np.minimum(pe, topo) - 0.2, topo)
    topo_ = topo
    fundos = e["id"].startswith("e015")            # Gaviarra: merlões de alvenaria, com os rasgos abertos até ao cordão (V10)
    topo = canhoneiras.entalhe(lin, topo, zc + (0.22 if fundos else 0.35), 1.2 if fundos else 0.75)
    zb = np.minimum(topo - 0.9, zi - 1.0)
    se = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lin, axis=0), axis=1))])
    zb = np.where(np.minimum(se, se[-1] - se) < 6, np.minimum(zb, pe - 0.5), zb)
    zb = np.maximum(zb, np.where(np.isfinite(zbot) & ~livre, zbot + 0.02, -np.inf))
    campo.barreira(e["id"], *(K.desvio(lin, -o) for o in (oc + 0.03, (oc + a) / 2, np.where(topo - pn > 1.3, a + 0.04, a - 0.07))))
    com = not (e["id"] in NOVAS or e.get("sem_cordao")) and hm > 3.4
    zcv = np.where(np.isfinite(zbot), np.maximum(zc, zbot + 0.25), zc)
    if com:
        rc = 0.17
        perfil = [(a + bt * (zcv - rc - zf), zf), (a, zcv - rc), (a + rc * 0.7, zcv - rc * 0.7), (a + rc, zcv), (a + rc * 0.7, zcv + rc * 0.7), (a, zcv + rc)]
        mats = [ALV] + [COD] * 4
        if alto:
            perfil += [(a - 0.08, zcv + rc), (a - 0.08, topo - 0.14), (a - 0.01, topo - 0.14), (a - 0.01, topo)]
            mats += [COD, PAR, CAP, CAP]
        else:
            perfil += [(a - 0.01, topo)]
            mats += [CAP]
    else:
        rc = 0.0
        perfil = [(a + bt * (topo - 0.2 - zf), zf), (a, topo - 0.2), (a + 0.04, topo - 0.2), (a + 0.04, topo)]
        mats = [ALV, CAP, CAP]
        if prumo:                                      # capeamento quase à face
            perfil[2:] = [(a + 0.02, topo - 0.2), (a + 0.02, topo)]
        if e["id"] in ("gS", "gN"):                    # pedra solta até ao cimo, sem capa lavrada (V10)
            perfil[2:] = [(a, topo)]
            mats = [SOL, SOL]
    perfil += [(oc, topo), (oc, np.where(livre, np.maximum(zb, zbot), zb))]
    mats += [SOL if e['id'] in ('gS', 'gN') else CAP, MIN]
    lancos = 1
    if bq:                          # silharia em dois lanços: até à banqueta e dela para cima, recuada 0,65 m (fora da cortina, a face é uma só)
        cima = a + bt * (zcv - rc - zf)
        reta = lambda z: a + (cima - a) * (zcv - rc - z) / np.maximum(zcv - rc - zf, 0.1)  # noqa: E731
        f_ = lambda z: np.where(z <= 60.8, 0.70, 0.70 - 0.202 * (z - 60.8)) - tl  # noqa: E731
        no = lambda t, z: (np.where(dentro_, t, reta(z)), z)  # noqa: E731
        z1, z2 = np.maximum(60.8, zf + 0.01), np.maximum(zq, zf + 0.05)
        perfil[:1] = [no(f_(zf), zf), no(f_(z1), z1), no(f_(z2), z2), no(-0.72 - tl, z2 + 0.22)]
        mats[:1] = [SIL, SIL, ERJ, SIL]
        lancos = 4
    varrer(m, lin, perfil, mats, zc=zcv if com else topo, lancos=lancos, tom=TONS.get(e["id"]), arco=bq)
    for ch in bocas:
        k = PANO_BOCA[ch]
        i = k["i"]
        k.update(a=float(a[i]), bt=float(bt[i]), zt=float((zcv if com else topo)[i] - (rc if com else 0.2)), ob=float(oc[i]) + 0.03, topo=float(topo_[i]))
    # dados densificados (0,25 m) para o terreno
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lin, axis=0), axis=1))])
    ss = np.unique(np.concatenate([np.arange(0, s[-1], 0.25), s]))
    f = lambda v: np.interp(ss, s, v)  # noqa: E731
    k = np.clip(np.searchsorted(s, ss, side="right") - 1, 0, len(s) - 2)
    t = (lin[k + 1] - lin[k]) / np.maximum(np.linalg.norm(lin[k + 1] - lin[k], axis=1), 1e-9)[:, None]
    n_ = np.column_stack([t[:, 1], -t[:, 0]])
    iv = np.searchsorted(ss, s[1:-1])                 # nos vértices, a bissetriz
    tm = (lin[1:-1] - lin[:-2]) / np.maximum(np.linalg.norm(lin[1:-1] - lin[:-2], axis=1), 1e-9)[:, None]
    n_[iv] = n_[iv] + np.column_stack([tm[:, 1], -tm[:, 0]])
    n_ /= np.maximum(np.linalg.norm(n_, axis=1), 1e-9)[:, None]
    fimd = np.zeros(len(ss), bool)
    fimd[[0, -1]] = True
    FAIXAS.append(dict(id=e["id"], xy=np.column_stack([f(lin[:, 0]), f(lin[:, 1])]), nr=n_, a=f(a), pf=f(np.where(dentro_, 0.70 - tl, a + bt * (zc - pn)) if bq else a + bt * (zc - pn)), topo=f(topo_), pe=np.interp(ss, pp[0], pp[1]) if liso else f(pn), gp=np.interp(ss, pp[0], pp[2]) if liso else ss * 0, liso=np.full(len(ss), liso) & np.isnan(np.interp(ss, sn, sole)), zc=f(zc),
                       oc=f(oc), fim=fimd, alto=alto, s=ss, cordao=com))
    # cunhais: silhares alternados assentes na face, 4 cm salientes
    ang = angulos(lin)
    for i in np.nonzero(ang > 20)[0]:
        if topo_[i] - pn[i] < 3.0 or prumo:
            continue
        t1, t2 = unit(lin[i] - lin[i - 1]), unit(lin[i + 1] - lin[i])
        n1, n2 = np.array([t1[1], -t1[0]]), np.array([t2[1], -t2[0]])
        bis = unit(n1 + n2)
        es = 1.0 / max(0.5, float(bis @ n1))
        zt = float(zcv[i] - 0.17 if com else topo_[i] - 0.2)
        nf = max(1, int((zt - pn[i] + 0.6) / 0.48))
        for j in range(nf):
            z1 = zt - 0.02 - j * 0.48
            z0 = z1 - 0.45
            if z1 < pn[i] + 0.25:
                break                                  # debaixo do chão
            for lado, (tt, nn) in enumerate(((-t1, n1), (t2, n2))):
                c = 1.0 if (j + lado) % 2 == 0 else 0.55
                if z1 > np.interp(se[i] + (c if lado else -c), se, topo_) - 0.12:
                    continue                           # o pano desse lado já é mais baixo: não fica silhar no ar
                P = lambda x, z, d: (*(lin[i] + bis * (a[i] + bt[i] * (zt - z) + d) * es + tt * x), z)  # noqa: E731,B023
                fr_ = [P(0, z0, .04), P(c, z0, .04), P(c, z1, .04), P(0, z1, .04)]
                tr_ = [P(0, z0, -.06), P(c, z0, -.06), P(c, z1, -.06), P(0, z1, -.06)]
                mq.fixas[len(mq.f)] = (*nn, 0)
                mq.face(fr_, CUN)
                for u, v in ((0, 1), (1, 2), (2, 3)):
                    mq.face([fr_[u], fr_[v], tr_[v], tr_[u]], CUN)


def construir():
    from . import caminhos
    m, mq = K.Malha(), K.Malha()
    for e in ESC:
        escarpa(e, m, mq)
    m.so_cima = True
    b.objeto(m, "Escarpas", "escarpas", "Muralhas", uv=4.0)
    b.objeto(mq, "Cunhais", "escarpas", "Muralhas", uv=3.0)
    for eid, pts, topo, pe, lado in caminhos.muros():
        q = K.densificar(np.asarray(pts, float), 0.25)
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        t = np.gradient(q, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        so = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.asarray(pts, float), axis=0), axis=1))])
        z = np.interp(s, so, np.broadcast_to(pe, (len(pts),)))
        f = np.zeros(len(q), bool)
        f[[0, -1]] = True
        k = np.ones(len(q))
        FAIXAS.append(dict(id=eid, xy=q, nr=np.column_stack([t[:, 1], -t[:, 0]]) * lado, a=k * 0, pf=k * 0.3, topo=k * topo, pe=z, zc=k * topo, oc=k * 0,
                           fim=f, alto=False, s=s, cordao=False, muro=True, gp=k * 0, liso=k < 0))
    al = np.concatenate([d["topo"] - d["pe"] for d in FAIXAS])
    comp = float(sum(np.linalg.norm(np.diff(np.array(e["linha"]), axis=0), axis=1).sum() for e in ESC))
    K.MEDIDAS["escarpas_afinadas"] = AFINS
    K.MEDIDAS["escarpas"] = {"panos": len(ESC), "comprimento": comp, "altura_p50": float(np.median(al)), "altura_p90": float(np.percentile(al, 90)), "altura_max": float(al.max())}


def remates():
    """Onde a ponta de um pano fica a menos de 1,8 m da obra vizinha e o chão tem cotas diferentes dos dois lados, o maciço fecha-se
    em alvenaria até ao outro pano: a terra não fica cortada a pique na fenda."""
    from . import terreno
    # silhares dos cunhais que ficaram debaixo da terra (o chão só se conhece agora) saem
    import bmesh
    import bpy
    ob = bpy.data.objects["Cunhais"]
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    vistos, ilhas = set(), []
    for v in bm.verts:
        if v in vistos:
            continue
        ilha, pilha = [], [v]
        vistos.add(v)
        while pilha:
            w = pilha.pop()
            ilha.append(w)
            for a_ in w.link_edges:
                o = a_.other_vert(w)
                if o not in vistos:
                    vistos.add(o), pilha.append(o)
        ilhas.append(ilha)
    P = [np.array([w.co[:] for w in i]) for i in ilhas]
    alto = np.array([p[:, 2].max() for p in P])
    n = np.array([len(p) for p in P])
    q = np.vstack(P)
    ent = np.nonzero(alto < np.maximum.reduceat(terreno.relevo(q[:, 0], q[:, 1]), np.concatenate([[0], np.cumsum(n)[:-1]])) - 0.05)[0]
    bmesh.ops.delete(bm, geom=[w for i in ent for w in ilhas[i]], context="VERTS")
    bm.to_mesh(ob.data)
    bm.free()
    print("  silhares enterrados retirados:", len(ent), "de", len(ilhas))
    m, feitos = K.Malha(), []
    for a, e in campo.LIGACOES:
        u = unit(e - a)
        w = np.array([-u[1], u[0]])
        L = np.array([a - u * 0.25, (a + e) / 2, e + u * 0.15])
        z = np.array([terreno.relevo(*(L + w * t).T) for t in (-0.45, -0.24, 0.24, 0.45)])
        lo, hi = z.min(0), z.max(0)
        if (hi - lo).max() < 0.4:
            continue
        b.murete(m, L, 0.5, lo - 0.6, np.maximum(hi, lo) + 0.06, ALV, capa=CAP, sal=0.02, hcapa=0.18)
        feitos.append([round(float(v), 1) for v in (*L[1], (hi - lo).max())])
    if m.f:
        b.objeto(m, "Escarpas_remates", "escarpas", "Muralhas")
    K.MEDIDAS["remates"] = feitos
    print("  remates entre panos:", len(feitos))
