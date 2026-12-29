"""Encosta norte, passadiço e classes do chão que dependem do traçado das muralhas."""
import numpy as np
import shapely

from .base import DADOS, K, ler, un
from . import avenida, pracas

M = ler("muralhas.json")


def linha(nome, i0=0, i1=None):
    return [tuple(p) for p in M[nome]["pts"][i0:i1]]


# interior da vila amuralhada, pela aresta das muralhas (chão pavimentado entre as casas)
INTRAMUROS = shapely.Polygon(
    linha("N", 1, 45) + linha("Oi") + [(-245, -44), (-186, -70), (-150, -105), (-98, -120), (-80, -118), (-60, -110), (-45, -95), (5, -78), (47, -75), (75, -66)]
    + linha("F2", 1, 4) + [(100, -20), (112, 30), (108, 62)]).buffer(0)
ESPORAO = shapely.Polygon(linha("EsN") + [(-133, 196.5), (-120.3, 207)])
# terraplenos relvados: entre a aresta de fora e a segunda linha, e o interior dos baluartes
TERRAPLENOS = shapely.union_all([shapely.make_valid(shapely.Polygon(p)) for p in (
    linha("S", 1, 14) + linha("Si")[::-1],                                              # frente sul, até à segunda linha
    linha("St") + linha("S", 2, 5)[::-1],
    linha("SO"),
    linha("O", 0, 5) + linha("Oi")[::-1], linha("Oi") + [(-279, -21), (-298, -5), (-310, 24)],
    linha("Eb") + [(230, 33), (254, 26)], linha("NE") + linha("N", 1, 3)[::-1],
    linha("N", 39, 46) + linha("RDe") + [(-332.4, 97.8), (-349.7, 103.5), (-351, 113), (-366, 121), (-392, 136)],  # Rosal
    [(-48.4, -128), (54.4, -160.9), (89, -162), (89, -148), (-45, -114)],                # faixa por trás da cortina sul
    linha("N", 32, 40) + [(-392, 126), (-378, 136), (-382, 149), (-389.5, 149.5), (-393, 153.5), (-391, 156)],            # baluarte noroeste
    linha("N", 27, 32), linha("N", 0, 2) + linha("Ni"),
    linha("E") + [(300, 0)],
)]).buffer(0)
ENCOSTA_N = shapely.Polygon([(-104, 192), (-50, 168), (-13, 180), (5, 170), (57, 152), (85, 143), (90, 150), (90, 235), (-104, 245)])
# terreiro redondo do baluarte S e o caminho largo que lá chega (ortofoto 2025)
FOSSO_E = shapely.Polygon([(76, -66), (62, -52), (95, -36), (140, -8), (196, 32), (222, 18), (200, -2), (130, -46), (100, -62)])   # vala arborizada a nascente
SAIBRO = shapely.Polygon([(108, -184), (112, -170), (117, -163), (124, -157), (112, -150.5), (92, -150.5), (92, -148), (110, -146.5), (122, -148), (134, -153.5),
                          (142, -153), (158, -148.5), (178, -141), (203, -132.5), (213, -140), (208, -149), (190, -152.5), (176, -155), (166, -165), (150, -171), (145, -176),
                          (146, -190), (147, -203), (142, -210), (135, -210), (124, -204), (113, -197)]).buffer(-1.5).buffer(1.5)
# chão pavimentado de fora, traçado na ortofoto de 2025 (as sombras das muralhas não deixam lê-lo pela cor)
ASFALTO = shapely.union_all([shapely.Polygon(p) for p in (
    [(-419, 103.5), (-401, 118), (-357.5, 85.8), (-343.5, 73.5), (-322.5, 49.5), (-333.5, 41.2), (-313, 36.5), (-300, 26), (-318, 27.8), (-341, 31.8), (-349, 30), (-358, 36), (-366, 45),
     (-371, 58), (-392, 77)],                                                                                   # largo e estacionamento do Rosal
    [(-346.5, 197.4), (-345.3, 178.4), (-253, 195.6), (-253, 199.8), (-281, 195.2), (-281, 200.5)],     # estacionamento do fosso NO
    [(-374, 206), (-366, 217), (-355, 222), (-330, 219.5), (-290, 211), (-262, 207), (-252, 206.5),
     (-252, 203), (-290, 206.5), (-330, 214.5), (-352, 218), (-362, 213), (-371, 203.5)],                              # estrada da encosta poente
    [(-56, -160), (-50.5, -140.5), (52.5, -162.5), (51, -195.5), (71, -209.5), (139, -261), (190, -226.3), (187, -199.2), (287, -171.8), (298.2, -195.6), (357, -198), (343.8, -130),
     (339, -114), (322, -110), (324, -76), (335, -74), (347, -90), (356, -140), (368, -190), (371, -209), (350, -214.5), (250, -219), (232, -225), (190, -250),
     (150, -276), (128, -276), (75, -232), (30, -205), (-12, -190), (-38, -172)],                                       # parque a sul, fosso SE e o da rua nascente
    [(84, -41), (103, -26), (140, 1), (170, 24), (196, 42), (201.5, 46), (205.5, 49), (212, 48.6), (222, 50), (228, 58), (205, 57), (180, 46), (158, 28), (128, 6), (95, -17), (75, -30)],   # alameda e estacionamento a nascente
    [(-63.2, -128), (-55.5, -131), (-56.9, -140), (-58.4, -152), (-66, -170), (-75, -186), (-92, -186), (-78, -160), (-71, -150), (-66, -140), (-63.4, -132)],   # EN202 a sul da ponte
    [(-355, 35), (-345, 37), (-312, 33.5), (-300, 23), (-272, -4), (-206, -62), (-213, -68), (-262, -21.5), (-267.5, -18.5), (-279, -5), (-304, 16), (-315, 25.5), (-340, 31)],   # avenida a poente
)])
# largos e ruas que o Street View de julho de 2026 mostra em calçada de granito e não em asfalto: parque e esplanada a sul,
# Av. da Estação, largo a nascente do baluarte sudeste e Av. das Caldas
CALCADA_SV = shapely.union_all([shapely.Polygon(p) for p in (
    [(-46, -128), (-50, -190), (0, -200), (30, -212), (75, -240), (128, -284), (152, -284), (190, -258), (232, -232), (250, -224), (340, -219), (352, -226), (392, -226),
     (372, -120), (357, -76), (318, -73), (300, -110), (290, -160), (180, -190), (60, -120)],
    [(60, -45), (84, -20), (150, 40), (196, 72), (250, 84), (440, 88), (440, 52), (230, 52), (205, 40), (100, -36), (78, -48)],
)])
# faixa e canteiro de relva ao pé das faces nascente e norte do baluarte sudeste
RELVA_SE = shapely.Polygon([(357.4, -196), (341.2, -129.3), (309, -118), (311, -96), (314.5, -96), (315, -107), (326, -109.5), (339, -113), (345, -121), (345.6, -130), (361.6, -195)])
# talude de terra entre a cortina nascente e a Av. das Caldas: corte a descoberto, com erva seca em cima
# passeio e faixa entre o talude e a rua (SV45)
PASSEIO_E = shapely.box(279, 65.3, 400, 71.0)
TALUDE_E = shapely.box(279, 55, 367, 65.4).intersection(shapely.LineString(M["E"]["pts"][3:5]).buffer(-6.0, single_sided=True).difference(
    shapely.LineString(M["E"]["pts"][3:5]).buffer(0.6)))      # começa fora do muro: em cima do eixo dele o chão fazia dentes no terrapleno
CALCADA_FORA = shapely.union_all([shapely.Polygon(p) for p in (
    [(-60, -186), (-66, -170), (-58.4, -152), (-56.9, -140), (-55.5, -131), (-55, -112), (-52, -112), (-50, -139.6), (-20, -146.5), (-24, -152), (-38, -156), (-48, -168),
     (-45, -186)],                                                                                                     # passeio e largo junto ao corte da EN202 (foto 49)
    [(-63.2, -127), (-63.4, -132), (-66, -140), (-71, -150), (-75, -150), (-69, -135), (-68.4, -130), (-68.0, -127)],     # passeio a poente, junto ao muro
    [(-78, -119), (-70, -119), (-69.5, -112), (-53, -112), (-48, -98), (-80, -98)],                                     # rua do lado de dentro do corte
    [(-364, 92), (-341, 72), (-346, 67), (-368, 86)],                                                                   # à frente da Porta do Rosal (fotos 20 e 21)
    [(-281, 195), (-252, 199.5), (-252, 189), (-242, 191), (-232, 193), (-234.0, 208.5), (-262, 207.5), (-262, 203.5), (-252, 200.5)],   # praça de Salvaterra
    [(-347, 172), (-233.5, 194.6), (-196, 176), (-200, 170), (-232, 184), (-345, 163)],                                 # rua clara por dentro da cortina NO
)])


def _porta(x, y, nx, ny):
    """Referencial de uma porta: s para a esquerda de quem vê de fora, d para fora (o mesmo de pecas/portas.py)."""
    n = un((nx, ny))
    return lambda ps: shapely.Polygon([(x + n[1] * s_ + n[0] * d, y - n[0] * s_ + n[1] * d) for s_, d in ps])


SAL, ROS, DEN = _porta(-232.6, 202.5, -0.99, -0.12), _porta(-351.45, 81.28, -0.66, -0.75), _porta(-342.09, 99.95, 0.53, 0.848)
# muro curvo baixo à direita da Porta de Salvaterra (foto 30): eixo (s, d); por trás é talude de erva
MURO_CURVO = [(-6.2, 3.0), (-5.6, 4.4), (-5.35, 7.0), (-5.3, 11.0), (-5.4, 16.0), (-5.7, 22.0), (-6.1, 28.0), (-6.6, 33.0)]
# talude de erva ao pé da cortina noroeste, em toda a frente (nuvem: 5 m de largo e 2 a 3 m de alto; na ortofoto está à sombra)
TALUDE_SAL = SAL(MURO_CURVO + [(-11.0, 33.0), (-11.0, 0.4), (-6.2, 0.4)]).union(shapely.Polygon([(-347, 172.8), (-262, 188.5), (-263, 193.6), (-348, 178.0)]))
LARGO_DENTRO = DEN([(-10.6, -0.3), (10.6, -0.3), (10.6, 12), (-10.6, 12)])
# faixas de lajes: (polígono, direção das fiadas em graus)
LAJEADOS = [(ROS([(-6.0, -0.6), (5.2, -0.6), (4.6, 5.4), (-6.0, 5.4)]), -48.7), (SAL([(-6.2, 1.6), (6.0, 1.6), (6.0, 10.6), (-5.3, 10.6), (-5.35, 7.0), (-5.6, 4.4), (-6.2, 3.0)]), 83.1),
            (DEN([(-0.42, 0.0), (0.42, 0.0), (0.42, 9.5), (-0.42, 9.5)]), 58.0), (SAL([(-0.42, 10.6), (0.42, 10.6), (5.0, 26), (4.1, 26)]), 83.1)]
LAJES = shapely.union_all([g for g, _ in LAJEADOS])
ADRO = shapely.Polygon([(3, 104.5), (13, 128), (2, 134), (-9, 112)])                                                  # adro da Matriz (foto 81)
# margens do Minho a montante da folha do LiDAR, traçadas na ortofoto: a água é o que fica entre as duas linhas
MARGEM_S = [(-520, 392), (-497, 403), (-470, 403), (-400, 402), (-381, 397), (-365, 388), (-350, 375), (-340, 362), (-325, 346), (-310, 333), (-300, 326), (-280, 317), (-262, 316),
            (-245, 319), (-225, 311), (-205, 299), (-195, 288), (-180, 280), (-165, 273.5), (-141, 275), (-136, 290), (-131, 293), (-124, 282), (-108, 268), (-95, 256),
            (-80, 246), (-62, 240)]
MARGEM_N = [(-215, 475), (-190, 455), (-165, 437), (-150, 425), (-140, 417), (-120, 416), (-95, 418), (-75, 408), (-50, 400), (0, 392), (20, 385), (40, 378), (60, 372), (90, 373),
            (110, 370), (135, 365), (155, 360), (180, 359), (230, 361), (260, 363), (300, 365), (322, 364), (340, 367), (360, 374), (385, 379), (398, 377), (380, 366), (345, 354), (325, 344),
            (345, 341), (380, 346), (410, 354), (450, 368)]
RIO_N = shapely.Polygon(MARGEM_S + [(-62, 250), (450, 250)] + MARGEM_N[::-1] + [(-520, 475)]).buffer(0)
OBRA_S = shapely.Polygon([(-352, -46), (-290, -65), (-264, -46), (-243, -66), (-250, -90), (-300, -95), (-350, -80)])  # terraplenagem de 2025
ILHA_ROSAL = shapely.Polygon([(-359, 56), (-357, 60), (-352, 60), (-348, 57), (-348.5, 51), (-342, 47), (-333, 43), (-338, 41.3), (-348, 42), (-356, 47)]).buffer(-1).buffer(1)
# canteiro de relva por dentro da Porta de Salvaterra, atrás do murete (fotografia 35 e nuvem)
CANTEIRO_SAL = shapely.Polygon([(-230.53, 200.38), (-228.48, 199.22), (-226.54, 198.2), (-224.38, 197.05), (-222.33, 195.89), (-222.14, 194.3), (-230.45, 193.09)])
# rampa que desce do largo para nascente, entre o muro da estrada (S051) e o de cima (S051b): (x, cota) na nuvem
RAMPA_NE = shapely.Polygon([(236.2, 71.6), (238.5, 71.6), (255.0, 73.3), (260.0, 73.8), (263.5, 74.2), (262.5, 80.4), (259.6, 79.4), (240.1, 73.0)])
RAMPA_COTA = ((238.0, 17.92), (240.0, 17.80), (244.0, 17.20), (248.0, 16.70), (252.0, 16.15), (256.0, 15.40), (260.0, 14.70), (264.0, 14.35))
EN202 = shapely.Polygon([(-72, -152), (-58.4, -152), (-56.9, -140), (-55.5, -131), (-55, -112), (-66, -112), (-66, -123.5), (-63.2, -125), (-63.4, -132), (-66, -140)])
ENCOSTA = shapely.Polygon([(-515, 280), (-330, 215), (-150, 206), (-108, 190), (-45, 164), (60, 152), (125, 135), (400, 150), (400, 185), (170, 225), (60, 250), (-330, 330), (-515, 300)])


# o pé do passadiço já não é de madeira: caminho de terra batida avermelhada que entronca no caminho do rio (fotografia 10, ortofoto)
PE_PASSADICO = shapely.LineString([(-16, 197), (-3, 197), (5, 195), (12, 190), (18, 188)])
# silvado entre o caminho do rio e a água (fotografia 10 e ortofoto)
SILVADO = shapely.Polygon([(-100, 247), (-77, 232), (-38, 224), (-3, 208), (18, 191), (51, 174), (96, 162), (150, 157), (165, 172), (120, 215), (0, 260), (-95, 275)])

CAMINHO_RIO = shapely.LineString([(-180, 263), (-130, 266), (-98, 244), (-58, 223), (-17, 213), (9, 197), (18, 188), (32, 181), (66, 166), (129, 154), (184, 149), (232, 166), (377, 165)])


def carreiros(chao):
    """Caminhos de terra do lado do rio, com 2,6 m, sem o passadiço (que é de madeira)."""
    import math
    cfg = __import__("json").loads((DADOS.parents[3] / "src" / "data" / "maquetas" / "moncao.json").read_text())["origem"]
    kx = 111320 * math.cos(math.radians(cfg["lat"]))
    ls = []
    for f in ler("fontes.json")["caminhos"]:
        if f["classe"] in ("track", "path", "footway", "service", "unclassified") and f["geometria"]["type"] == "LineString":
            g = shapely.LineString([((x - cfg["lon"]) * kx, (y - cfg["lat"]) * 110574) for x, y in f["geometria"]["coordinates"]])
            xs = [p[0] for p in g.coords]
            madeira = f["classe"] in ("path", "footway") and g.intersection(ENCOSTA_N).length > 0.6 * g.length and min(xs) > -125 and max(xs) < 105
            if not madeira and g.length > 5:
                ls.append(g.intersection(ENCOSTA).buffer(1.3))
    ls.append(PE_PASSADICO.buffer(1.3))
    g = shapely.union_all(ls).difference(INTRAMUROS.buffer(1.5))
    return shapely.union_all([p for p in shapely.get_parts(g) if p.area > 60])


def agua(cls, mdt, xs, ys, nivel=3.0):
    """O Minho na grelha do LiDAR (sem pontos e à cota da água), com as margens corrigidas: (máscara, MDT)."""
    from scipy import ndimage as ndi
    ag = (cls == 0) & (mdt < nivel + 0.45)
    lab, k = ndi.label(ag)
    ar = ndi.sum(np.ones_like(mdt), lab, np.arange(1, k + 1)) * (xs[1] - xs[0]) ** 2
    ag = np.isin(lab, 1 + np.nonzero(ar > 400)[0])
    ag = ndi.binary_closing(ag, iterations=3) & (mdt < nivel + 0.6)
    return margens(ag, mdt, xs, ys, nivel)


def margens(agua, mdt, xs, ys, nivel=3.0):
    """Corrige o leito com as margens da ortofoto a norte de y = 250, onde o LiDAR acaba: devolve (água, MDT)."""
    from scipy import ndimage as ndi
    X, Y = np.meshgrid(xs, ys)
    zona = (Y > 250) & ((X < -62) | (Y > 285))
    rio = shapely.contains_xy(RIO_N, X, Y)
    agua = np.where(zona, rio, agua)
    furos, k = ndi.label(~agua)
    ar = np.bincount(furos.ravel())
    agua = agua | (ar[furos] < 6000)                        # penedos à flor da água: menos de 1500 m², sem cota
    d = ndi.distance_transform_edt(~agua) * (xs[1] - xs[0])
    baixo = nivel + 0.25 + np.minimum(0.16 * d, 2.2)
    return agua, np.where(zona & ~agua, np.maximum(mdt, baixo), mdt)


def aplanar_ruas(Z, xs, ys, pav):
    """Nas ruas e estacionamentos junto às muralhas a nuvem deixa montes estreitos (carros, sebes, entulho): uma abertura
    morfológica só dentro do pavimento tira-os sem mexer nas rampas."""
    from scipy import ndimage as ndi
    X, Y = np.meshgrid(xs, ys)
    m = shapely.contains_xy(pav, X, Y)
    disco = np.hypot(*np.mgrid[-11:12, -11:12]) <= 11
    a = ndi.grey_erosion(np.where(m, Z, 1e3), footprint=disco)
    a = ndi.grey_dilation(np.where(m, a, -1e3), footprint=disco)
    d = np.where(m, Z - a, 0)
    w = ndi.gaussian_filter((d > 0.30).astype(float), 1.5)
    return np.where(m & (d > 0), Z - d * np.clip(w * 2, 0, 1), Z)


def sem_ladeiras(classes, Z, xs, ys, esc):
    """Pavimento em ladeira a mais de 35° não existe: são taludes e silvas que a classe apanhou. Passam a relva, em
    manchas de contorno suave, menos ao pé dos muros (aí o declive é do próprio muro) e das portas."""
    from scipy import ndimage as ndi
    p = xs[1] - xs[0]
    G = ndi.gaussian_filter(Z, 1.5)
    gy, gx = np.gradient(G, p)
    m = ndi.binary_opening(ndi.binary_closing(np.hypot(gx, gy) > 0.68, iterations=3), iterations=2)
    r, c = np.nonzero(m)
    g = shapely.union_all(shapely.box(xs[0] + (c - 0.5) * p, ys[0] + (r - 0.5) * p, xs[0] + (c + 0.5) * p, ys[0] + (r + 0.5) * p))
    fora = shapely.union_all([shapely.LineString(d["xy"]).buffer(2.6) for d in esc] + [shapely.Point(-342, 98).buffer(13), shapely.Point(-236, 200).buffer(24), CAMINHO_RIO.buffer(3.5), PE_PASSADICO.buffer(2)])
    g = g.buffer(1.0).buffer(-0.8).simplify(0.4).difference(fora).buffer(-0.4).buffer(0.8)
    pav = [k for k in ("asfalto", "calcada", "saibro") if k in classes]
    sai = shapely.union_all([classes[k].intersection(g) for k in pav])
    out = {k: (v.difference(g) if k in pav else v) for k, v in classes.items()}
    out["relva"] = shapely.union_all([classes["relva"], sai])
    return out


def passadico(encosta):
    """Passadiço de madeira em ziguezague entre a vila e o rio (caminhos pedonais do OSM, visto na ortofoto): tabuleiro de
    1,8 m, com prumos e três fiadas de guarda. Devolve o comprimento."""
    m = K.Malha()
    total = 0.0
    muro = shapely.union_all([shapely.LineString(l["pts"]) for l in M.values()])
    for f in K.F["caminhos"]:
        if f["classe"] not in ("footway", "path", "steps") or f["geometria"]["type"] != "LineString":
            continue
        ln = shapely.LineString(K.geom(f))
        if ln.length < 5 or ln.intersection(encosta).length < 0.6 * ln.length:
            continue
        xs = np.array(ln.coords)[:, 0]
        if xs.min() < -125 or xs.max() > 105:
            continue
        for g in shapely.get_parts(ln.difference(muro.buffer(1.6)).difference(INTRAMUROS.buffer(-1)).difference(PE_PASSADICO.buffer(1.4))):  # o tabuleiro não entra na muralha
            if g.length < 3:
                continue
            q = K.densificar(np.array(g.coords), 1.5)
            z = K.mediana_movel(np.array([float(K.cota_t(*p)) for p in q]), 5) + 0.35
            t = np.gradient(q, axis=0)
            t /= np.maximum(np.linalg.norm(t, axis=1), 1e-6)[:, None]
            w = np.column_stack([-t[:, 1], t[:, 0]]) * 0.9
            e, d = q - w, q + w
            z = np.maximum(z, np.maximum(K.cota_t(e[:, 0], e[:, 1]), K.cota_t(d[:, 0], d[:, 1])) + 0.08)
            for i in range(len(q) - 1):
                j = i + 1
                m.face([(*d[i], z[i]), (*d[j], z[j]), (*e[j], z[j]), (*e[i], z[i])], 0)
                m.face([(*e[i], z[i] - 0.22), (*e[j], z[j] - 0.22), (*d[j], z[j] - 0.22), (*d[i], z[i] - 0.22)], 0)
                for l in (e, d):
                    m.face([(*l[i], z[i]), (*l[j], z[j]), (*l[j], z[j] - 0.22), (*l[i], z[i] - 0.22)], 0)
                    for h, r in ((1.0, 0.045), (0.55, 0.03)):
                        K.barra(m, (*l[i], z[i] + h), (*l[j], z[j] + h), r, 0)
            for i in range(len(q)):
                for l in (e, d):
                    K.barra(m, (*l[i], z[i] - 0.5), (*l[i], z[i] + 1.0), 0.055, 0)
            total += g.length
    m.objeto("Passadico", "caminhos", ["madeira"], K.GRUPOS["Vila"], uv=2.0)
    return round(total, 1)



def ao_muro(g):
    """O pavimento encosta ao pé das muralhas: a tira de sombra que a ortofoto deixa entre os dois não é erva."""
    muros = [shapely.LineString(l["pts"]) for l in M.values()]
    fora = shapely.union_all([m.buffer(-3.4, single_sided=True) for m in muros] + [m.buffer(0.5) for m in muros])     # o lado de fora é o da direita
    return g.union(g.buffer(3.0).intersection(fora))


def correcoes(chao):
    """Correções às classes do chão (chao.py), por ordem. "relva" é todo o solo natural: a cor vem da ortofoto limpa."""
    P = pracas
    obra = OBRA_S.difference(shapely.make_valid(shapely.Polygon(linha("O", 0, 5) + [(-279, -20)])))
    return [
        ("relva", ENCOSTA_N, "encosta norte: relva entre os socalcos e o passadiço"),
        ("asfalto", ao_muro(ASFALTO), "estacionamentos do Rosal, do fosso noroeste e do fosso sudeste, e as ruas à volta (ortofoto 2025)"),
        ("calcada", ao_muro(CALCADA_FORA).difference(ao_muro(ASFALTO).difference(CALCADA_FORA)), "passeios e largos calcetados de fora das muralhas (fotografias 20, 21, 30 e 49)"),
        ("relva", TERRAPLENOS.union(ESPORAO).union(FOSSO_E), "terraplenos dos baluartes e esporão: relvado (ortofoto 2025)"),
        ("asfalto", ASFALTO.intersection(FOSSO_E), "alameda a nascente"),
        ("relva", ILHA_ROSAL, "canteiro do largo do Rosal"),
        ("saibro", carreiros(chao), "carreiro da encosta norte e caminho do rio (OSM, visto na ortofoto)"),
        ("asfalto", EN202, "EN202 no corte da muralha, debaixo da ponte"),
        ("saibro", SAIBRO, "terreiro redondo do baluarte sul"),
        ("saibro", RAMPA_NE, "rampa entre os dois muros abaixo do baluarte nascente"),
        ("terra", obra, "terraplenagem a sul do baluarte poente (obra de 2025): terra lisa"),
        ("calcada", avenida.passeios().difference(obra).difference(TERRAPLENOS), "passeios da EN202 a poente (ortofoto 2025)"),
        ("asfalto", avenida.FAIXA, "EN202 a poente: rotunda oval, braços e avenida (ortofoto 2025)"),
        ("relva", avenida.verdes(), "canteiros relvados da rotunda e da avenida (ortofoto 2025)"),
        ("calcada", P.DEULADEU, "Praça Deu-la-Deu: as ruas à volta"),
        ("mosaico", P.MIOLO, "Praça Deu-la-Deu: calçada portuguesa em leque claro-escuro (drone)"),
        ("relva", shapely.union_all(P.RELVADOS), "relvados da Praça Deu-la-Deu"),
        ("calcada", P.POENTE.buffer(9.0), "à volta da praça a poente é rua, não jardim"),
        ("lajeado", P.POENTE, "praça a poente: lajeado claro"),
        ("relva", shapely.union_all(P.CANT_RELVA), "canteiros relvados da praça a poente"),
        ("terra", shapely.union_all(P.CANT_TERRA), "canteiros de arbustos da praça a poente"),
        ("lajeado", P.MIRADOURO, "miradouro do chafariz"),
        ("lajeado", shapely.Polygon(P.RECINTO).buffer(-0.5), "recinto do paiol"),
        ("calcada", LARGO_DENTRO, "largo por dentro da Porta do Rosal (foto 23)"),
        ("relva", TALUDE_SAL, "talude de erva por trás do muro curvo de Salvaterra (foto 30)"),
        ("relva", CANTEIRO_SAL, "canteiro de relva por dentro da Porta de Salvaterra (foto 35)"),
        ("lajeado", LAJES, "lajes à frente das portas do Rosal e de Salvaterra e caleira por dentro do Rosal"),
        ("adro", ADRO, "adro da Matriz em lajes grandes de granito"),
    ]
