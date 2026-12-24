"""Encosta norte, passadiço e classes do chão que dependem do traçado das muralhas."""
import numpy as np
import shapely

from .base import DADOS, K, ler, un
from . import pracas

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
SAIBRO = shapely.Point(125, -185).buffer(15.0)          # terreiro redondo do baluarte S
OBRA_S = shapely.Polygon([(-352, -46), (-290, -65), (-264, -46), (-243, -66), (-250, -90), (-300, -95), (-350, -80)])  # terraplenagem de 2025
PARQUE_ROSAL = shapely.Polygon([(-411, 110), (-399.5, 118.5), (-355.8, 86.5), (-350.3, 82), (-324, 51), (-333, 43), (-358, 48), (-364, 60), (-380, 73), (-405, 92)])
ILHA_ROSAL = shapely.Polygon([(-360, 56), (-355, 61), (-348, 58), (-347, 47), (-336, 42.5), (-346, 41), (-357, 46)]).buffer(-1).buffer(1)
EN202 = shapely.Polygon([(-71.5, -152), (-55, -152), (-53.5, -138), (-53.6, -112), (-69.5, -112), (-70.0, -138)])
ENCOSTA = shapely.Polygon([(-330, 215), (-150, 206), (-108, 190), (-45, 164), (60, 152), (125, 135), (190, 230), (190, 300), (-330, 330)])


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
    return shapely.union_all(ls)



def rotulo(cl, d_max=12.0):
    """Faixa junto às muralhas: o MDT inclinado dava aí rocha; é erva."""
    ls = shapely.union_all([shapely.LineString(l["pts"]) for l in M.values()])
    return shapely.intersection(cl.get("rocha", shapely.Polygon()), ls.buffer(d_max))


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
        for g in shapely.get_parts(ln.difference(muro.buffer(1.6)).difference(INTRAMUROS.buffer(-1))):  # o tabuleiro não entra na muralha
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
                m.face([(*e[i], z[i]), (*e[j], z[j]), (*d[j], z[j]), (*d[i], z[i])], 0)
                m.face([(*d[i], z[i] - 0.22), (*d[j], z[j] - 0.22), (*e[j], z[j] - 0.22), (*e[i], z[i] - 0.22)], 0)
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


PINHEIRO = (-341.0, 92.4)


def pinheiro_manso():
    """Pinheiro manso do terrapleno do Rosal (fotografias 20, 21 e 23): tronco aberto em pernadas e copa em chapéu, com
    c. 11 m de largo e 8 m de alto. Posição pelo cruzamento das duas vistas; já não está na nuvem nem na ortofoto de 2025."""
    x, y = PINHEIRO
    z = float(K.cota_t(x, y))
    def ramo(p, q, r0, r1):
        b = len(K.MV)
        p, q = np.array(p), np.array(q)
        for k in range(6):
            a = k * np.pi / 3
            v = np.array([np.cos(a), np.sin(a), 0])
            K.MV.extend([tuple(p + v * r0), tuple(q + v * r1)])
        K.MF.extend([[b + 2 * k, b + 2 * ((k + 1) % 6), b + 2 * ((k + 1) % 6) + 1, b + 2 * k + 1] for k in range(6)])
        K.MC.extend([(0.40, 0.31, 0.25)] * 12)
    ramo((x, y, z - 0.3), (x + 0.2, y, z + 1.8), 0.34, 0.26)
    cor = (0.25, 0.35, 0.17)
    lobos = [(0, 0, 6.3, 3.4, 1.7)] + [(3.3 * np.cos(a), 3.3 * np.sin(a), 5.2 + 0.25 * (-1) ** k, 2.3, 1.35) for k, a in enumerate(np.arange(7) * 2 * np.pi / 7 + 0.3)]
    for dx, dy, h, r, rz in lobos:
        ramo((x + 0.2, y, z + 1.7), (x + dx * 0.8, y + dy * 0.8, z + h - 0.5), 0.17, 0.08)
        K._lobo(x + dx, y + dy, z + h, r, rz, cor, z + 3.8, z + 8.0, 2, 0.10)


def correcoes(chao):
    """Correções às classes do chão (chao.py), por ordem."""
    P = pracas
    return [
        ("erva", rotulo, "junto às muralhas o declive é do pano, não da rocha"),
        ("relva", chao.pela_classe(ENCOSTA_N, "saibro", "rocha", "terra", "calcada", "erva"), "encosta norte: relva entre os socalcos e o passadiço"),
        ("relva", chao.pela_classe(TERRAPLENOS.union(ESPORAO), "erva", "saibro", "rocha", "terra", "calcada"), "terraplenos dos baluartes e esporão: relvado aparado (ortofoto 2025)"),
        ("calcada", PARQUE_ROSAL, "largo e estacionamento em frente à Porta do Rosal"), ("relva", ILHA_ROSAL, "canteiro do largo do Rosal"),
        ("saibro", carreiros(chao), "carreiro da encosta norte e caminho do rio (OSM, visto na ortofoto)"),
        ("asfalto", EN202, "EN202 no corte da muralha, debaixo da ponte"),
        ("saibro", SAIBRO, "terreiro redondo do baluarte sul"),
        ("terra", OBRA_S.difference(shapely.make_valid(shapely.Polygon(linha("O", 0, 5) + [(-279, -20)]))), "terraplenagem a sul do baluarte poente (obra de 2025): terra lisa"),
        ("calcada", P.DEULADEU, "Praça Deu-la-Deu: calçada portuguesa"),
        ("relva", shapely.union_all(P.RELVADOS), "relvados da Praça Deu-la-Deu"),
        ("calcada", P.POENTE.buffer(9.0), "à volta da praça a poente é rua, não jardim"),
        ("lajeado", P.POENTE, "praça a poente: lajeado claro"),
        ("relva", shapely.union_all(P.CANT_RELVA), "canteiros relvados da praça a poente"),
        ("terra", shapely.union_all(P.CANT_TERRA), "canteiros de arbustos da praça a poente"),
        ("lajeado", P.MIRADOURO, "miradouro do chafariz"),
        ("lajeado", shapely.Polygon(P.RECINTO).buffer(-0.5), "recinto do paiol"),
    ]
