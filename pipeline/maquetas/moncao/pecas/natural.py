"""Encosta norte, passadiço e classes do chão que dependem do traçado das muralhas."""
import numpy as np
import shapely

from .base import K, ler, un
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
    linha("N", 27, 32), linha("N", 0, 2) + linha("Ni"),
    linha("E") + [(300, 0)],
)]).buffer(0)
ENCOSTA_N = shapely.Polygon([(-104, 192), (-50, 168), (-13, 180), (5, 170), (57, 152), (85, 143), (90, 150), (90, 235), (-104, 245)])
SAIBRO = shapely.Point(125, -185).buffer(15.0)          # terreiro redondo do baluarte S
OBRA_S = shapely.Polygon([(-352, -46), (-290, -65), (-264, -46), (-243, -66), (-250, -90), (-300, -95), (-350, -80)])  # terraplenagem de 2025
PASSADICO_AFASTA = 1.0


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
        for g in shapely.get_parts(ln.difference(muro.buffer(1.6))):  # o tabuleiro não entra na muralha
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


def correcoes(chao):
    """Correções às classes do chão (chao.py), por ordem."""
    P = pracas
    return [
        ("erva", rotulo, "junto às muralhas o declive é do pano, não da rocha"),
        ("relva", chao.pela_classe(ENCOSTA_N, "saibro", "rocha", "terra", "calcada", "erva"), "encosta norte: relva entre os socalcos e o passadiço"),
        ("relva", chao.pela_classe(TERRAPLENOS.union(ESPORAO), "erva", "saibro", "rocha", "terra", "calcada"), "terraplenos dos baluartes e esporão: relvado aparado (ortofoto 2025)"),
        ("saibro", SAIBRO, "terreiro redondo do baluarte sul"),
        ("terra", OBRA_S.difference(shapely.make_valid(shapely.Polygon(linha("O", 0, 5) + [(-279, -20)]))), "terraplenagem a sul do baluarte poente (obra de 2025): terra lisa"),
        ("calcada", P.MIOLO, "Praça Deu-la-Deu: calçada portuguesa"),
        ("relva", shapely.union_all(P.RELVADOS), "relvados da Praça Deu-la-Deu"),
        ("lajeado", P.POENTE, "praça a poente: lajeado claro"),
        ("relva", shapely.union_all(P.CANT_RELVA), "canteiros relvados da praça a poente"),
        ("terra", shapely.union_all(P.CANT_TERRA), "canteiros de arbustos da praça a poente"),
        ("lajeado", P.MIRADOURO, "miradouro do chafariz"),
        ("lajeado", shapely.Polygon(P.RECINTO).buffer(-0.5), "recinto do paiol"),
    ]
