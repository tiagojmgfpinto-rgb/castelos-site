"""Classes do chão da maqueta de Valença para a base redonda -> dados/chao.json (24 dez. 2026; a versão de novembro
cobria só a faixa das muralhas).

Tudo o que é pavimento é traçado à mão sobre a ortofoto de 2025 da DGT (dados/orto2025.jpg, 25 cm) e conferido nos
drones de agosto de 2024: estradas pelo eixo e pela largura medida, largos e parques pelo contorno. O resto é chão natural:
- relva: o fundo dos fossos que os drones de agosto mostram verdes (Coroada, Meio, Lapa, revelins), pela fundura do MDT
  dentro das zonas traçadas, mais jardins e campos de jogos;
- erva: a palha dos terraplenos, parapeitos, esplanadas e encostas;
- mato: debaixo das copas da nuvem de pontos (com o fecho dos bosques a poente e do pinhal a SE);
- terra: carreiros e chão pisado; agua: o Minho.
Não há classe rocha: o que a proposta antiga dava como rocha eram taludes de terra e faces de alvenaria.
O estaleiro de 2025 (x -200..-40, y -260..-80) não se traça: fica o carreiro do caminho coberto que os drones de 2024
mostram. Sombras, carros e telhados não contam: nenhuma fronteira sai da cor da ortofoto.

    python pipeline/maquetas/valenca/chao.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))
from kit import chao  # noqa: E402

F = json.loads((AQUI / "dados" / "fontes.json").read_text())
LAT0, LON0 = F["origem"]["lat"], F["origem"]["lon"]
KX, KY = 111320 * math.cos(math.radians(LAT0)), 110574
CENTRO = np.array([-40.0, 10.0])
BASE_C, BASE_R = (-4.0, 0.0), 440.0                      # a base redonda (igual ao lidar_alargar.py)
DISCO = shapely.Point(BASE_C).buffer(BASE_R + 4.0, quad_segs=90)
LID = np.load(AQUI / "dados" / "lidar.npz")
XS, YS, PASSO = chao.grelha(LID)
MDT, MDS, CLS = LID["mdt"] / 100.0, LID["mds"] / 100.0, LID["classe"]
pol = chao.poligono


def ll(c):
    return np.array([(c[0] - LON0) * KX, (c[1] - LAT0) * KY]) - CENTRO


def geom(f):
    g = f["geometria"]
    if g["type"] == "Polygon":
        return shapely.Polygon([ll(c) for c in g["coordinates"][0]]).buffer(0)
    return shapely.LineString([ll(c) for c in g["coordinates"]]) if g["type"] == "LineString" else None


def curva(pts, n=2):
    """Eixo traçado à mão com os cantos arredondados (Chaikin), as pontas no sítio."""
    p = np.asarray(pts, float)
    for _ in range(n):
        q = np.empty((2 * (len(p) - 1), 2))
        q[0::2], q[1::2] = 0.75 * p[:-1] + 0.25 * p[1:], 0.25 * p[:-1] + 0.75 * p[1:]
        p = np.vstack([p[:1], q[1:-1], p[-1:]]) if len(p) > 2 else p
    return p


def via(pts, largura, pontas="flat"):
    return chao.faixa(curva(pts), largura, pontas)


# ---- estradas de asfalto: (nome, largura, eixo)
VIAS = [
    ("Ecopista do Minho", 5.0, [(-26, 457), (-40, 446), (-47, 441), (-60, 424), (-71, 410), (-88, 392), (-103, 372), (-114, 355),
                                (-124, 337), (-129, 322), (-131, 307), (-133, 295), (-139, 272), (-144, 250), (-142, 232),
                                (-137, 212), (-130, 195), (-120, 177), (-109, 159), (-97, 142), (-87, 124), (-80, 105), (-79, 90),
                                (-84, 75), (-97, 57), (-112, 39), (-120, 22), (-124, 7), (-131, -12), (-137, -32), (-139, -57),
                                (-138, -82), (-138, -107), (-141, -127), (-147, -145), (-162, -160), (-182, -172), (-207, -184),
                                (-230, -199), (-247, -212), (-257, -227), (-267, -257), (-277, -282), (-286, -307), (-291, -322),
                                (-291, -347), (-295, -375)]),
    ("Caminho da Urgeira", 3.0, [(-139, -66), (-147, -64), (-160, -47), (-172, -29), (-192, -9), (-208, 1), (-229, 25), (-247, 41),
                                 (-262, 58)]),
    ("Rua do bairro SO", 3.5, [(-250, -214), (-265, -212), (-280, -205), (-297, -206), (-320, -217), (-335, -230), (-345, -246),
                               (-352, -275), (-347, -290), (-327, -297), (-310, -310), (-300, -321), (-291, -324)]),
    ("Avenida da estação", 9.0, [(100, 455), (117, 437), (136, 417), (155, 397), (175, 377), (195, 357), (212, 340), (230, 320),
                                 (242, 300), (252, 285), (262, 265), (271, 245), (277, 220), (284, 195), (292, 172), (301, 147),
                                 (307, 127), (309, 100), (310, 45), (309, 0), (310, -50), (310, -100), (309, -150), (309, -200),
                                 (309, -225), (307, -275), (303, -325), (301, -350)]),
    ("Rua do bairro NE", 6.0, [(237, 387), (246, 365), (260, 335), (275, 320), (292, 311), (314, 312), (316, 295), (316, 270),
                               (315, 220), (315, 175), (310, 157), (303, 146)]),
    ("Travessa a nascente", 4.0, [(316, 201), (380, 200), (447, 200)]),
    ("Rua do cemitério", 8.0, [(332, -20), (334, 0), (340, 35), (350, 57), (367, 77), (382, 95), (405, 106), (435, 110)]),
    ("Rua das escolas", 9.0, [(332, -45), (350, -72), (370, -92), (390, -117), (405, -145), (422, -172), (440, -195)]),
    ("Rua do posto", 13.0, [(422, -184), (385, -208), (350, -231), (332, -238), (313, -238)]),
    ("Rua do jardim", 7.0, [(346, -238), (350, -270), (355, -300), (360, -337)]),
    ("Avenida da Esplanada", 9.0, [(153, -100), (160, -112), (175, -135), (192, -160), (212, -185), (230, -215), (250, -250),
                                   (265, -280), (280, -307), (291, -335), (294, -362)]),
    ("Curva do terreiro", 7.0, [(270, -291), (282, -300), (293, -301), (301, -294), (306, -280)]),
]
# ---- largos e parques de asfalto (contorno)
ASFALTO = [
    pol([(171, -1), (176, -1.5), (193, -8.5), (199, -5), (205, 4), (214, 12), (230, 30), (231, 45), (221, 68), (205, 98), (190, 126),
         (187.5, 129), (189, 157), (196, 205), (196, 215), (189, 206), (185.5, 182), (151, 168), (151, 107), (160.5, 85), (187, 79),
         (200, 79), (203, 73), (225, 44), (224, 32), (208, 14), (196, 4), (193.5, -6), (175, 0)]),
    pol([(171, -4), (176, -4), (193, -8.5), (201, -12), (204, -14.5), (201, -15), (189, -25), (181, -43), (173, -55), (165, -70),
         (161, -78), (159.5, -83), (161, -86), (150, -86), (149, -84), (139, -73), (136, -68), (133, -67), (134, -62), (137, -58)]),
    pol([(-94, -241), (-59, -202), (-47, -192), (-29, -198), (-20, -198), (-17, -209), (-20, -219), (-38, -233), (-57, -251),
         (-64, -262), (-75, -262)]),
    pol([(400, 96), (430, 100), (437, 98), (430, 72), (418, 56), (395, 60), (389, 78)]),
    shapely.Point(322, -34).buffer(15.0),
]
A3 = pol([(-470, 88), (-462, 70), (-452, 48), (-433, 5), (-428, -20), (-421, -50), (-416, -87), (-411, -120), (-406, -162),
          (-400, -200), (-395, -240), (-387, -287), (-470, -287)])
# ---- calçada de granito fora das vilas
CALCADA = [
    pol([(-4.8, -325.2), (-1.4, -325.2), (-1.2, -330), (2, -332.5), (4.5, -339), (10.5, -357), (10, -360), (20.5, -361.5), (9.2, -388),
         (9.8, -374), (5.5, -372.5), (7.5, -381.5), (4.8, -384.5), (-8, -373.5), (1.8, -362), (1.4, -356.5), (-0.6, -350), (-2.4, -340),
         (-4.2, -333)]),                                            # calçada da Porta da Coroada e pátio do revelim
    chao.faixa([(-12.8, -391.5), (-20.5, -399.5)], 4.4),                # ponte do revelim
    via([(-20.5, -399.5), (-26, -402), (-40, -407), (-55, -416), (-70, -425), (-81, -440), (-90, -460)], 5.5),
    pol([(73.4, -76.5), (74.6, -80), (73.6, -84), (68, -98), (66.5, -104), (73, -112), (69, -114), (61, -103), (60, -101.5), (64, -92),
         (68, -83), (71.5, -77.5)]),                                    # calçada da Porta do Meio
    pol([(186.5, 182), (190.5, 206), (190, 230), (184, 243), (165, 257), (140, 273), (117, 291), (108, 290), (98, 297), (98, 301),
         (102, 305), (104.5, 312), (102, 316), (90, 316.3), (80, 317), (73, 317.6), (72, 320.3), (82, 320.3), (90, 318.8), (99, 318.3),
         (110, 319.5), (110, 305), (117, 297.5), (125, 289), (144, 278), (168, 263), (188, 248), (194.5, 237), (196, 215), (194, 200)]),
    pol([(69.5, 317), (65.5, 314.2), (52, 326.5), (54, 331)]),          # caminho fundo da Gaviarra, por dentro da porta de fora
    pol([(150, -86), (161, -86), (165, -100), (158, -118), (146, -108), (149.5, -98)]),
    via([(150, -106), (160, -122), (175, -143), (192, -168), (212, -193), (230, -223), (249, -255), (262, -280), (276, -307), (286, -333)], 3.2),
    via([(40, 318.3), (48, 313.5), (60, 301.5), (72, 291), (85, 279), (95, 268), (101, 258), (112, 246)], 2.6),   # rua por dentro do terrapleno, a norte
    via([(302.5, -60), (302.5, -190)], 3.0), via([(316, -60), (316, -225)], 3.0),
    pol([(440, 103), (470, 96), (470, 30), (418, 46), (431, 74)]),      # cemitério
]
# ---- lajeado
LAJEADO = [pol([(-17.3, -305.8), (2.2, -301.4), (3.4, -309), (6.3, -320.2), (-1.5, -321.6), (-15, -323.2)]),   # sobre a Porta da Coroada
           pol([(70.6, -59.3), (79.8, -62.6), (78.4, -75), (74, -76), (67.6, -73.6)])]                          # sobre a Porta do Meio
# ---- saibro: parques e terreiros
SAIBRO = [
    pol([(76.5, -78.5), (93.5, -85), (92.5, -98.5), (101, -107), (130.5, -137.5), (135.5, -139), (140, -134), (147, -112), (150, -107),
         (149, -122), (137, -150), (123, -178), (118, -203), (112, -222), (102.5, -245), (99.5, -270), (97, -294), (80, -280.5),
         (71.5, -270), (74.5, -250), (77, -203), (99.5, -200.5), (104, -198), (133, -150), (100, -127), (68.5, -102.5)]),
    pol([(162, -86), (184, -83), (187, -93), (200, -102), (210, -118), (216, -136), (213, -165), (210, -177), (200, -165), (175, -130),
         (161, -107)]),
    pol([(-47, -262), (-57, -252), (-38, -234), (-20, -220), (-13, -214), (6, -221), (0, -240), (-8, -262), (-17, -285), (-30, -285),
         (-35, -271)]),
    pol([(-64, -262), (-60, -257), (-48, -263), (-55, -278), (-59, -291), (-50, -297), (-38, -300), (-20, -297), (-20, -302), (-40, -304),
         (-56, -299), (-66, -285), (-67, -272)]),
    pol([(245, -170), (262, -163), (282, -165), (297, -185), (297, -206), (276, -210), (262, -200)]),
    via([(-291, -320), (-270, -330), (-240, -350)], 3.0),
    pol([(10, 466), (3, 455), (-26, 455), (-20, 466)]),
]
# ---- terra: carreiros e o terreiro dos plátanos
TERRA = [
    pol([(267, -73), (297, -62), (299, -195), (298, -275), (292, -294), (281, -296), (266, -271), (240, -226), (213, -179), (226, -150),
         (247, -107)]),
    via([(-237, -352), (-205, -300), (-184, -254), (-203, -216), (-170, -196), (-150, -187), (-112, -164), (-84, -138), (-60, -108),
         (-46, -84), (-38, -55)], 2.6),                                 # caminho coberto a poente da Coroada (drones de 2024)
    via([(74, 317.6), (72, 323), (72.5, 331), (67, 344), (62, 351), (58, 356), (62, 363), (70, 364)], 2.6),   # rampa para o caminho coberto norte
    via([(-52, -428), (-30, -441), (-5, -452)], 2.2), via([(-108, -372), (-106, -385), (-101, -398)], 2.4),
    via([(188, 243), (184.5, 232), (185, 215), (184, 205)], 1.8),
]
# ---- relva fora dos fossos: campos de jogos, canteiros e jardins de fora
RELVA = [pol([(402, 38), (470, 24), (470, -127), (380, -101), (383, -70), (398, -60)]), shapely.Point(322, -34).buffer(6.0),
         pol([(176, -10), (181, -10), (185.5, -15), (182, -17), (177, -13)]),
         pol([(318, -250), (342, -250), (349, -300), (354, -340), (312, -345), (314, -300)]),
         pol([(273, -212), (291, -205), (292, -240), (274, -238)]), pol([(246, -280), (262, -300), (283, -338), (286, -352), (240, -350)])]
# ---- linha do Minho (balastro) e rio
LINHA = [(99, 470), (125, 442), (150, 416), (175, 394), (200, 371), (225, 347), (250, 322), (275, 304), (300, 287), (317, 278),
         (350, 260), (387, 240), (425, 222), (460, 206)]
# ---- fossos que os drones mostram verdes: dentro de cada zona, só o fundo (fundura do MDT acima de 2,5 m)
FOSSOS = [
    pol([(-120, -385), (-98, -400), (-40, -385), (12, -420), (50, -362), (104, -360), (104, -300), (94, -340), (40, -345), (30, -318), (-45, -325),
         (-85, -380), (-97, -330), (-75, -315), (-108, -250), (-150, -250), (-172, -226), (-185, -240), (-150, -270), (-118, -285)]),
    pol([(-12, -72), (45, -75), (74, -78), (62, -98), (-28, -98), (-40, -92)]),                                         # Meio
    pol([(-28, 72), (12, 74), (20, -20), (-3, -30), (-5, -80), (-32, -80), (-30, -20)]),                                 # Lapa, poente
    pol([(200, -10), (212, -12), (232, -78), (226, -90), (178, -92), (178, -86), (216, -75)]),                           # revelim das Portas do Sol
    pol([(62, 356), (140, 372), (146, 366), (143, 285), (134, 292), (136, 356), (75, 345), (84, 322), (70, 330)]),       # revelim da Gaviarra
    pol([(50, 330), (100, 285), (128, 270), (185, 240), (182, 176), (150, 170), (176, 180), (178, 236), (125, 262), (45, 330)]),
    pol([(-15, 385), (12, 425), (58, 362), (50, 345), (15, 392), (-8, 350), (-40, 300), (-82, 270), (-60, 235), (-38, 240), (-20, 178), (-40, 170),
         (-45, 115), (-20, 78), (-40, 82), (-64, 130), (-62, 200), (-60, 215), (-108, 272), (-30, 335)]),
]
# as duas vilas dentro das muralhas, pelo lado de dentro dos terraplenos (24 dez.: encostado à beira
# de fora da rua da ronda e aos muros da ortofoto de 2025; o de novembro subia ao terrapleno)
MAGISTRAL = pol([(-16, 308), (-3, 322), (22, 325), (41, 320), (62, 299), (81, 280), (97, 258), (106, 250), (118, 243), (126, 232),
                 (130, 220), (136, 200), (140, 177), (144, 127), (147.5, 90), (151, 60), (152, 40), (147, 15), (143, 0), (135, -18),
                 (129, -25), (128, -32), (134, -40), (128, -50), (117, -66), (110, -72), (82, -61), (62, -50), (44, -25), (41, 0),
                 (40, 27), (27, 57), (20, 85), (10, 117), (0, 145), (-6, 175), (-17, 200), (-30, 227), (-36, 265), (-34, 287)])
COROADA = pol([(10, -104), (50, -100), (84, -108), (90, -120), (90, -138), (84, -160), (77, -178), (63, -190), (58, -215),
               (53, -240), (48, -262), (40, -282), (33, -287), (-8, -296), (-20, -302), (-40, -304), (-56, -299), (-66, -285),
               (-67, -270), (-75, -262), (-94, -241), (-59, -202), (-47, -192), (-31, -186), (-8, -150), (-4, -115)])
VILAS = shapely.union_all([MAGISTRAL, COROADA])
JARDINS = shapely.union_all([geom(f) for f in F["usos"] if f["classe"] in ("grass", "garden", "park", "village_green", "playground")
                             and geom(f) is not None]).intersection(VILAS)
ALAMEDA = pol([(225, 345), (330, 130), (330, -330), (285, -290), (255, -60), (255, 130)])   # plátanos: por baixo é prado
MONTE_CASAS = 9.0   # m à volta das casas de fora: pátios e passeios em calçada, nos bairros


def do_raster(m, area_min, alisar=1.0, simplificar=0.5):
    g = chao.raster_para_poligonos(np.where(m, 0, -1), XS[0], YS[0], PASSO, ["x"], area_min=area_min, simplificar=simplificar, alisar=alisar)
    return g.get("x", shapely.Polygon())


def fundo_dos_fossos():
    X, Y = np.meshgrid(XS, YS)
    z = shapely.union_all([g.buffer(0) for g in FOSSOS])
    m = shapely.contains_xy(z.buffer(6), X, Y)
    r = 44                                                               # 22 m: meia largura do fosso maior
    pq = MDT[::2, ::2]
    alto = ndi.percentile_filter(pq, 85, size=r)
    alto = np.kron(alto, np.ones((2, 2)))[:MDT.shape[0], :MDT.shape[1]]
    gy, gx = np.gradient(ndi.gaussian_filter(MDT, 1.0), PASSO)
    f = m & (alto - MDT > 2.5) & (np.hypot(gx, gy) < 0.5)
    return do_raster(ndi.binary_opening(ndi.binary_closing(f, iterations=3), iterations=5), 40.0).intersection(z.buffer(6))


def bosque():
    copa = (CLS >= 3) & (CLS <= 5) & (MDS - MDT > 2.5)
    c = ndi.gaussian_filter(copa.astype(np.float32), 5) > 0.5            # copas juntas em 5 m: bosque; árvore isolada não
    g = do_raster(ndi.binary_opening(c, iterations=5), 150.0, alisar=1.5, simplificar=0.8)
    g = shapely.union_all([shapely.Polygon(p.exterior, [i for i in p.interiors if shapely.Polygon(i).area > 400]) for p in shapely.get_parts(g)])
    return g.difference(ALAMEDA)


def casas_fora():
    out = []
    for f in F["edificios"]:
        g = geom(f)
        if g is not None and not g.is_empty and g.intersects(DISCO) and not g.intersects(VILAS.buffer(20)):
            out.append(g)
    return out


def rio():
    m = ndi.binary_opening((MDT < 1.35) & (np.add.outer(YS, -0.9 * XS) > 420), iterations=2)
    return do_raster(m, 60.0)


def main():
    asf = shapely.union_all([via(p, w) for _, w, p in VIAS] + ASFALTO + [A3])
    muros = shapely.union_all([geom(f).buffer(0) for f in F["infraestrutura"] if f["classe"] == "city_wall" and f["geometria"]["type"] == "Polygon"])
    fora = casas_fora()
    nascente = shapely.box(300, -470, 470, 300)                          # os bairros urbanos: a nascente da avenida
    pateos = shapely.union_all([g.buffer(MONTE_CASAS + 6) for g in fora if nascente.contains(g.centroid)]).buffer(-7).union(shapely.union_all(
        [g.buffer(2.5) for g in fora if not nascente.contains(g.centroid)]))
    pateos = pateos.buffer(-2).buffer(2)
    erva = DISCO
    cl = {
        "agua": rio(), "asfalto": asf, "lajeado": shapely.union_all(LAJEADO), "calcada": shapely.union_all(CALCADA),
        "saibro": shapely.union_all(SAIBRO), "balastro": chao.faixa(curva(LINHA), 5.0),
        "terra": shapely.union_all(TERRA), "relva": shapely.union_all(RELVA + [JARDINS]),
    }
    verde_fossos = fundo_dos_fossos()
    ordem = ["agua", "lajeado", "calcada", "asfalto", "balastro", "saibro", "relva", "terra", "vila", "pateos", "fosso", "mato", "erva"]
    cl["vila"] = VILAS
    cl["pateos"] = pateos.difference(shapely.union_all([muros] + [shapely.LineString(e["linha"]) for e in json.loads((AQUI / "dados" / "escarpas.json").read_text())]).buffer(15))
    cl["fosso"] = verde_fossos
    cl["mato"] = bosque().difference(muros.buffer(-5))
    cl["erva"] = erva
    # a calçada das vilas cede aos largos traçados; a relva dos jardins manda sobre ela
    cl = chao.resolver(cl, ordem=ordem, dentro=DISCO)
    junta = {"vila": "calcada", "pateos": "calcada", "fosso": "relva"}
    out = {}
    for n, g in cl.items():
        k = junta.get(n, n)
        out[k] = out[k].union(g) if k in out else g
    # lascas com menos de 3 m²: vão para a vizinha
    limpas = {n: shapely.MultiPolygon([p for p in shapely.get_parts(g.buffer(0.02).buffer(-0.02)) if p.area >= 3.0]) for n, g in out.items()}
    limpas = chao.preencher(chao.resolver(limpas, ordem=list(limpas), dentro=DISCO), DISCO, omissao="erva")
    chao.gravar(AQUI / "dados" / "chao.json", limpas, {
        "fonte": "traçado à mão sobre a ortofoto 2025 da DGT (25 cm, CC BY 4.0) e os drones de agosto de 2024; fossos e bosques pela nuvem de pontos da DGT",
        "base": {"centro": BASE_C, "raio": BASE_R}, "vias": [v[0] for v in VIAS]})
    tot = sum(g.area for g in limpas.values())
    for n, g in limpas.items():
        print(f"{n:9s} {g.area:9.0f} m²  {len(shapely.get_parts(g)):4d} polígonos")
    sob = sum(a.intersection(b).area for i, a in enumerate(limpas.values()) for b in list(limpas.values())[i + 1:])
    print(f"cobre {tot / DISCO.area:.4%} do disco; sobreposições {sob:.2f} m²; {(AQUI / 'dados' / 'chao.json').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
