"""Chão fora do forte: classes traçadas na ortofoto (estrada, passeios, calçada, relvados, plantação, terra, rocha),
numa malha única com as fronteiras exatas; mar, saia e fundo da base."""
from kit import chao as kchao

from . import mar as mmar
from . import terreno
from .bateria import FORA
from .geo import *  # noqa: F403
from .planta import CENTRO, CONTORNO, DISCO, MAR, RAIO, V

# muro caiado da curva da estrada poente (face de dentro da estrada)
MURO_O = [(-72, 79), (-68, 76.5), (-65, 73.5), (-62.5, 70), (-61, 65), (-60.2, 60), (-60.2, 53), (-61, 46), (-62.5, 39), (-65, 31), (-67.7, 25), (-70, 20), (-73, 15),
          (-76, 10), (-80, 5), (-87, 0), (-93, -4.5), (-100, -10), (-107, -17), (-116, -25)]
MURO_E = [(-99.5, -11.5), (-93, -15.5), (-85, -22), (-78, -27.5), (-72, -33.2), (-66, -39.2), (-61, -45), (-57, -52), (-54, -60), (-52.9, -66), (-52.6, -75), (-52.7, -80)]   # estaleiro
ESTALEIRO = Polygon([*MURO_E, (-52.5, -80), (-52.5, -95.5), (-120, -95.5), (-120, -38), (-106, -25.5)])
GARAGEM = Polygon([(28, 43.4), (31, 48), (44.5, 52.4), (52.3, 44.7), (48.3, 40.7), (51.6, 36.9), (50, 35.2), (33, 35.3), (30, 37.5)])
RAMPA_G = Polygon([(48.3, 40.7), (52.3, 44.7), (62.4, 55.2), (65.5, 51.5), (51.6, 36.9)])
PONTE = Polygon([(2.6, 42.3), (6.2, 41.5), (2.6, 31.3), (-1.0, 32.2)])

ILHA_N = Polygon([(-17, 97), (-9.3, 84.3), (1, 70), (6, 61.3), (9, 58.9), (13, 59.4), (22, 63.5), (32, 68.8), (40, 72.8), (48, 77.3), (50, 80), (47, 83.6), (38, 84.6), (28, 86.2), (18, 89.2), (12, 91.2), (4.5, 91), (4, 97)])
# canteiros de cascalho cinzento dos relvados do largo norte, a começar pelo que tem forma de gota (aérea 01)
CANTEIROS = shapely.union_all([Polygon([(8.0, 67.2), (9.5, 67.65), (11.5, 66.75), (13.25, 66.25), (13.4, 65.25), (12.5, 64.25), (11.6, 63.25), (11.25, 62.0), (10.25, 61.5), (9.25, 62.0), (8.75, 63.5), (8.75, 64.75), (8.15, 65.75)]).buffer(-.5).buffer(.5),
                               Point(17.4, 64.1).buffer(1.05), Point(19.25, 64.9).buffer(.95),
                               LineString([(45.1, 58.6), (47.2, 59.5)]).buffer(.75), LineString([(34.0, 54.0), (36.4, 54.9)]).buffer(.85)])
RELVA_NE = Polygon([(22, 52), (30, 57), (40, 61.4), (50, 66), (56, 67), (60, 64.5), (62.4, 60), (62.7, 56), (60, 53.2), (52.6, 45.6), (44.7, 53), (31, 48.6), (29.5, 49), (24.5, 46.4)])
CALCADA = Polygon([(2.6, 53.6), (10, 51), (20, 53.6), (22, 52), (24.6, 46.4), (22.6, 45), (20, 41.4), (6, 41.6), (3.1, 43.2), (4.2, 46), (3.4, 50)])
RELVA_N = Polygon([(-72, 79.5), *MURO_O[1:12], (-66, 26), (-55, 62), (-45, 70), (-46, 90), (-30, 85.4), (-22, 82.2), (-15, 77), (-10, 70.7), (-5, 63.2), (0, 55.3), (2.4, 50), (3.1, 46), (2, 42), (-1, 31), (-17, 36), (-13, 46), (-40, 64), (-43, 44), (-41, 43), (-44, 25)]).buffer(0)
FOSSO_E = Polygon([(6, 41.5), (20, 41.3), (28, 43.4), (30, 37.5), (33, 35.3), (20, 33), (17, 23), (2.5, 28.5), (3, 32)])
PLANTACAO = Polygon([(-57, 57), (-51, 63), (-45.3, 60), (-45, 40), (-41.5, 20), (-44.5, 1.5), (-53, 1.0), (-60.5, -20), (-66, -15), (-72, -10), (-73.5, 3), (-69, 16), (-63.5, 33), (-59.5, 48)])


def classes():
    c = {}
    rua_o = Polygon([(-125, 95), (-72, 79), *MURO_O[1:], (-125, -35)])
    passeio_o = faixa(MURO_O[:12], -2.4, 0)
    ilha_o = Polygon([(-110, 72), (-82, 68), (-78, 65), (-75, 61), (-74.6, 57), (-76, 53), (-80, 50.6), (-88, 49), (-110, 50)])
    ilhota = Polygon([(-120, 47.5), (-93, 45.6), (-85, 44.2), (-80, 42.5), (-77, 39), (-75.7, 35), (-77, 28), (-78.2, 25), (-79.8, 30), (-84.5, 35), (-90.5, 41), (-94.5, 44), (-120, 45)])
    erva_o = Polygon([(-120, 40), (-102, 33), (-102, 8), (-106, -6), (-120, -16)])
    rua_n = Polygon([(-50, 100), (-50, 86.5), (-30, 86.9), (-20.5, 83.2), (-13.6, 77.5), (-8.6, 71), (-3.6, 63.8), (1.3, 56.2), (2.6, 53.6), (10, 51), (20, 53.6), (30, 58.6), (40, 63), (50, 67.6), (56, 68.4), (61.3, 65.4),
                     (63.8, 60.4), (64, 55.4), (62.4, 55.2), (65.5, 51.5), (67.6, 57), (68, 63), (80, 65), (90, 100)]).buffer(0)
    passeio_n = Polygon([(-50, 86.5), (-30, 86.9), (-20.5, 83.2), (-13.6, 77.5), (-8.6, 71), (-3.6, 63.8), (1.3, 56.2), (3.4, 50.5), (4.2, 46), (3.1, 43.2), (3.1, 46), (2.4, 50), (0, 55.3), (-5, 63.2), (-10, 70.7), (-15, 77), (-22, 82.2), (-30, 85.4), (-50, 85)])
    passeio_il = ILHA_N.buffer(1.5).intersection(Polygon([(12, 55), (60, 70), (60, 86), (44, 88), (44, 75)]))
    c["tinta"] = shapely.union_all([faixa([(-76.0 + 1.15 * i, 31.2 - .42 * i), (-77.1 + 1.15 * i, 28.3 - .42 * i)], -.27, .27) for i in range(8)]
                                   + [faixa([(-85 + .0 * i, 48.8 - .85 * i), (-82.6, 48.9 - .85 * i)], -.22, .22) for i in range(5)])
    c["passeio"] = shapely.union_all([passeio_o, ilha_o.difference(ilha_o.buffer(-1.7)), ilhota, passeio_n, passeio_il,
                                      RELVA_NE.buffer(1.7).difference(RELVA_NE).difference(Polygon([(20, 53), (62, 50), (62, 30), (20, 30)]))])
    c["tinta"] = c["tinta"].difference(c["passeio"])          # a passadeira acaba no lancil, não sobe ao passeio
    c["calcada"] = CALCADA
    c["relva"] = shapely.union_all([RELVA_N.difference(PLANTACAO), ILHA_N, RELVA_NE, FOSSO_E, ilha_o.buffer(-1.7)])
    c["cascalho"] = CANTEIROS
    c["erva"] = erva_o
    c["asfalto"] = rua_o.union(rua_n).difference(c["relva"]).difference(erva_o)
    c["relva"] = c["relva"].union(Polygon([(-75, 96), (-45, 96), (-40, 60), (-58, 60), (-62, 70), (-68, 76), (-75, 80)]).difference(c["asfalto"]))
    c["plantacao"] = PLANTACAO
    c["canas"] = Polygon([(51, 23), (36.5, 9), (41, 5), (45, 8), (52, 14), (60, 22), (66, 30), (78, 42), (90, 52), (120, 60), (120, 48), (90, 35), (76, 28), (66, 18), (56, 9), (47, 2), (42, 2), (41, 5.5)]).buffer(0)
    c["rocha"] = _rocha()
    # a encosta de nordeste é toda mato e canas, da orla da rocha até aos muros (fotos do lado do mar)
    c["canas"] = c["canas"].union(Polygon([(14, -26), (24, -10), (38, 4), (52, 21), (66, 31), (90, 52), (120, 60), (120, 30), (90, 30), (56, 5), (30, -16)])).difference(c["rocha"])
    c["terra"] = mmar.faixa_terra()
    c["canas"] = c["canas"].union(Polygon([(-53, -60), (-46, -61.5), (-45.8, -63.4), (-53, -64.2)]))      # canavial encostado ao muro transversal da bateria
    c["erva"] = c["erva"].union(DISCO)
    return kchao.resolver(c, ordem=["tinta", "passeio", "calcada", "asfalto", "cascalho", "relva", "plantacao", "canas", "terra", "rocha", "erva"], dentro=DISCO)


def _rocha():
    """Costa: tudo o que fica abaixo da orla da encosta, do lado do mar (linha traçada na aérea)."""
    return Polygon([(120, 36), (90, 33), (76, 26), (66, 17), (56, 8), (47, 0.5), (41, -2), (33, -11), (18, -20), (8, -34), (-6, -45), (-6, -54), (-12, -58), (-19, -62),
                    (-25, -76), (-38, -90), (-45, -98), (-49, -90), (-49, -78), (-54.2, -78), (-54.2, -95.5), (-120, -95.5), (-120, -140), (120, -140)])


def cor_mar(n=1024):
    """Cor do mar vista de cima: azul-petróleo ao largo, verde nos baixios junto à rocha e espuma fina e rendilhada na borda."""
    from scipy import ndimage as ndi

    from .texturas import hexa, pf
    k = (np.arange(n) + .5) / n
    x = ((k + .5) % 1 - .5) * 2 * RAIO
    y0 = CENTRO[1] - RAIO
    y = ((1 - k) * 2 * RAIO - y0) % (2 * RAIO) + y0       # a imagem repete-se de 228 em 228 m a partir da origem da cena
    X, Y = np.meshgrid(x, y)
    agua = terreno.Z < MAR
    d = terreno.bil(ndi.gaussian_filter(ndi.distance_transform_edt(agua) * terreno.P, 1.5), X, Y) - .3
    a, b, f = pf(n, 7, 71, 5), pf(n, 22, 72, 5), pf(n, 90, 73, 4)
    a, b, f = ((v - v.mean()) / v.std() for v in (a, b, f))
    baixio = np.clip(1.15 - d / (8 + 3 * a), 0, 1) ** 1.2
    c = hexa("#0c3350") * (1 + .07 * a + .05 * b)[..., None]
    c = c * (1 - baixio[..., None]) + hexa("#2c6460") * (1 + .10 * b + .06 * f)[..., None] * baixio[..., None]
    # espuma (foto do lado do mar): faixa larga e rasgada junto à rocha, água leitosa turquesa e renda que se perde para o largo
    larga = np.clip(2.6 + 1.5 * a + .9 * b, .7, 7.5)
    leite = np.clip(1.25 - d / (larga * 2.4), 0, 1)[..., None] * .55
    c = c * (1 - leite) + hexa("#4f9a9c") * leite
    e = np.clip((larga * .62 + .75 * f + .35 * b - d) / 1.1, 0, 1) * np.clip(.80 + .16 * f, .45, .92)
    renda = np.clip(1 - np.abs(f + .5 * b) / .34, 0, 1) * np.clip(1.15 - d / (larga * 2.6), 0, 1) * .62
    e = np.maximum(e, renda)[..., None]
    return np.clip(c * (1 - e) + hexa("#e9eeec") * e, 0, 1)


def preparar():
    # tudo o que é obra (o solo natural entra por baixo): forte, bateria, estaleiro, garagem
    # do lado do mar o talude é quase a prumo e há uma berma ao pé: só se apaga a faixa do muro (a berma vem da nuvem)
    mar = LineString([V[k] for k in ("T0", "T1", "V10", "M1", "M2", "V11", "V12", "V13")]).buffer(.6, cap_style="flat")
    pe = CONTORNO.buffer(1.3).difference(mar).union(CONTORNO.buffer(.1))
    return shapely.union_all([pe, mmar.patamar_xy(.5), FORA.buffer(1.5), ESTALEIRO.buffer(1.5), GARAGEM.buffer(.6), RAMPA_G.buffer(.4), PONTE.buffer(.6)])


def construir(m):
    c = classes()
    dom = DISCO.difference(CONTORNO.buffer(-.6)).difference(FORA.buffer(-.8)).difference(ESTALEIRO).difference(GARAGEM).difference(RAMPA_G)
    dom = shapely.union_all([p for p in partes(dom) if p.area > 5])
    c = {k: g.intersection(dom) for k, g in c.items()}
    zz = terreno.Z
    malhas = kchao.malhas_adaptativas(c, terreno.XS, terreno.YS, zz, dom, tol=.05, nivel_max=4, segmento=2.0, alisar=.6)
    nomes = {"asfalto": "Chao_estrada", "tinta": "Chao_marcas", "passeio": "Chao_passeios", "calcada": "Chao_calcada_norte", "relva": "Chao_relvados"}
    for k, (Vv, F) in malhas.items():
        o = m(nomes.get(k, f"Terreno_{k}"), "Terreno", None, True)
        for f in F:
            o.face(Vv[f], k, (0, 0, 1))
    # estaleiro: chão plano, betão a norte e avermelhado a sul
    e = m("Terreno_estaleiro", "Terreno")
    est = ESTALEIRO.intersection(DISCO)
    betao = est.intersection(Polygon([(-125, 0), (-40, 0), (-40, -44), (-60, -44), (-75, -36), (-125, -40)]))
    e.tampa(betao, 2.95, "betao_chao")
    e.tampa(est.difference(betao), 2.95, "estaleiro")
    # pátio da garagem e rampa de acesso
    g = m("Chao_patio_garagem", "Terreno")
    g.tampa(GARAGEM.buffer(.25), 24.4, "asfalto")
    z1 = terreno.z(64.6, 54.2)
    g.tampa(RAMPA_G.buffer(.2).difference(GARAGEM.buffer(.25)), rampa((50, 38.8), (64, 53.4), 24.4, z1, True), "asfalto")
    # mar
    x, y = terreno.X, terreno.Y
    mar = m("Terreno_mar", "Terreno")
    baixo = kchao._so_poligonos(_mar_poligono())
    mar.tampa(baixo, MAR, "mar")
    # saia e fundo da base
    b = m("Base", "Terreno", None, True)
    a = np.linspace(0, 2 * np.pi, 361)
    borda = [(CENTRO[0] + (RAIO) * math.cos(t), CENTRO[1] + RAIO * math.sin(t)) for t in a]
    zb = -5.0
    for p, q in zip(borda[:-1], borda[1:]):
        def cota(k):
            if ESTALEIRO.buffer(.3).contains(Point(k)):
                return 2.95
            v = terreno.z(*k)
            return max(v, MAR) if v < MAR + .1 else v
        mm = ((p[0] + q[0]) / 2 - CENTRO[0], (p[1] + q[1]) / 2 - CENTRO[1], 0)
        b.face([(*p, zb), (*q, zb), (*q, cota(q)), (*p, cota(p))], "base", mm)
    b.tampa(Polygon(borda), zb, "base", cima=False)
    return c


def _mar_poligono():
    from skimage import measure
    Z = np.where(terreno.Z < MAR + .6, 1.0, 0.0)
    from scipy import ndimage as ndi
    Z = ndi.gaussian_filter(np.pad(Z, 4, mode="edge"), 1.5)
    ps = []
    for l in measure.find_contours(np.pad(Z, 1), .3):
        q = [(terreno.XS[0] + (c - 5) * .5, terreno.YS[0] + (r_ - 5) * .5) for r_, c in l]
        if len(q) > 8:
            ps.append(Polygon(q).buffer(0))
    ps.sort(key=lambda p: -p.area)
    g = Polygon()
    for p in ps:
        g = g.symmetric_difference(p)
    g = g.simplify(.3).buffer(.8).intersection(DISCO.buffer(-.01))      # entra 80 cm por baixo da rocha: sem frestas na linha de água
    return g.difference(CONTORNO.buffer(-1)).difference(FORA.buffer(-1)).difference(ESTALEIRO)
