"""Classes do chão da maqueta de Guimarães -> dados/chao.json (método "metro a metro", novembro de 2026).

1. Proposta automática a 0,5 m (kit/chao.py): cor da nuvem de pontos do LiDAR 2025 (dados/orto.jpg), classes e declive.
   Afinada para a Colina Sagrada: os carreiros do parque são saibro claro (lum > 0,70) e estreitos (maioria de raio 2),
   as sombras das árvores na relva ficam com a classe do vizinho ao sol, e o chão debaixo das copas também (é um parque
   de relva aparada, não mato: Street View).
2. Correções à mão (lista CORRECOES, por ordem; cada uma manda sobre as anteriores), vistas nas quadrículas de 40 m
   (kit/quadricula.py) e no Street View (25 nov. 2026):
   - carreiros do parque: saibro claro e compactado, com relva rente (Street View junto à Igreja de São Miguel);
   - Rua Conde Dom Henrique e Largo Martins Sarmento: cubos de granito (Street View);
   - adro do Paço: cubos de granito em quadros com faixas de lajes (Street View à frente da fachada poente);
   - Rua Dr. Joaquim de Meira, Rua Dona Teresa e a N101 a sueste: asfalto (Street View);
   - à volta da igreja e no pátio do Paço: lajeado de granito.

    python pipeline/maquetas/guimaraes/chao.py
    python pipeline/kit/quadricula.py guimaraes --classes      # ver o resultado quadrícula a quadrícula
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

CFG = json.loads((AQUI.parents[2] / "src" / "data" / "maquetas" / "guimaraes.json").read_text())
F = json.loads((AQUI / "dados" / "fontes.json").read_text())
LAT0, LON0 = CFG["origem"]["lat"], CFG["origem"]["lon"]
KX = 111320 * math.cos(math.radians(LAT0))
KY = 110574
CENTRO = np.array([-40.0, -90.0])
DESVIO_OSM = np.array([1.0, 0.0])  # o mesmo de construir.py


def ll(c):
    return np.array([(c[0] - LON0) * KX, (c[1] - LAT0) * KY]) - CENTRO + DESVIO_OSM


def osm_linha(i, d=(0.0, 0.0)):
    """Eixo de um caminho do OSM, deslocado d metros para o assentar no meio da faixa que se vê na ortofoto."""
    return [tuple(ll(c) + d) for c in F["caminhos"][i]["geometria"]["coordinates"]]


def osm_aneis(prefixo, lista="edificios"):
    f = next(f for f in F[lista] if f["id"].startswith(prefixo))
    return [[tuple(ll(c)) for c in r[:-1]] for r in f["geometria"]["coordinates"]]


def edificio_lidar(centro, raio):
    """Planta de um edifício no LiDAR (células de classe 6 mais de 1,5 m acima do MDT, a maior mancha perto de centro)."""
    lid = np.load(AQUI / "dados" / "lidar.npz")
    meio, passo = float(lid["meio"]), float(lid["passo"])
    xs = np.linspace(-meio, meio, lid["mdt"].shape[0])
    X, Y = np.meshgrid(xs, xs)
    q = (np.hypot(X - centro[0], Y - centro[1]) < raio) & (lid["classe"] == 6) & (lid["mds"] - lid["mdt"] > 150)
    lab, k = ndi.label(q)
    q = lab == (np.argmax(ndi.sum(q, lab, range(1, k + 1))) + 1)
    return shapely.MultiPoint(np.stack([X[q], Y[q]], 1)).buffer(passo * 0.75, quad_segs=2).buffer(-0.2).simplify(0.4)


# A Colina Sagrada (parque do castelo, do Paço e da igreja), traçada na ortofoto pelo lado de dentro das ruas que a
# cercam: Rua Conde Dom Henrique e Largo Martins Sarmento a poente, Rua Dona Teresa a noroeste, Rua Duques de Bragança
# a nascente, a N101 (Rua Dona Constança de Noronha) a sueste e o edifício do antigo convento a sul. Fora dela é vila.
PARQUE = chao.poligono([(-94, 30), (-70, 52), (-50, 72), (-35, 98), (-20, 122), (-5, 138), (15, 152), (40, 160),
                        (80, 175), (105, 135), (103, 80), (108, 62), (118, 38), (133, 12), (145, -5), (175, -20),
                        (175, -50), (150, -55), (118, -95), (98, -115), (78, -135), (50, -175), (-30, -175),
                        (-32, -125), (-98, -125), (-135, -104), (-102, -42), (-94, -36)])
VILA = chao.disco(180).difference(PARQUE)
# adro do Paço: o largo claro entre a Rua Conde Dom Henrique, o terreiro da estátua e a fachada poente do Paço
ADRO = chao.poligono([(-94, -36), (-92, -18), (-80, -12), (-62, -12), (-48, -18), (-36, -26), (-30, -40), (-34, -58),
                      (-50, -64), (-70, -62), (-86, -56), (-102, -42)])
IGREJA = edificio_lidar((-6.0, 19.0), 14.0)
PACO_PATIO = chao.poligono(osm_aneis("f4db2746")[1])

# Volta 5 (7 dez. 2026, pedido do Tiago: «falta fazer o desenho e a textura dos caminhos e das estradas»). Antes os
# carreiros eram a mancha clara da ortofoto num corredor de 4 m (saíam manchas soltas, cortadas pelas copas) e as ruas
# eram todo o chão sem verde da vila, de parede a parede. Agora desenham-se como faixas contínuas:
# - carreiros do parque: cada traçado do OSM assenta na faixa clara da ortofoto (alinhar_osm, até 5 m) e leva a
#   largura medida nessa faixa (perfil de ±3,5 m), de 1,8 a 5 m, com juntas e pontas redondas;
# - ruas de automóveis: o eixo do OSM assenta no asfalto da ortofoto e a faixa de rodagem tem a largura medida (5 a
#   10 m); ao lado, passeios de 2 m em lajes de granito (Street View, 25 nov.), até às casas; o resto do chão sem verde
#   da vila (largos, parques de estacionamento) fica asfalto;
# - manchas claras soltas no parque (menos de 60 m², fora dos carreiros) voltam a relva: eram sombras e falhas da cor.
LID = np.load(AQUI / "dados" / "lidar.npz")
XS, YS, PASSO = chao.grelha(LID)
_O = chao._orto(AQUI, len(XS), len(YS))
_COPA = (LID["classe"] >= 3) & (LID["classe"] <= 5) & (LID["mds"] - LID["mdt"] > 120)
_LUM, _SAT = _O.mean(2), _O.max(2) - _O.min(2)
_VERDE = _O[..., 1] - (_O[..., 0] + _O[..., 2]) / 2
MASC_CLARA = ((_LUM > 0.56) & (_SAT < 0.20) & (_VERDE < 0.03) & ~_COPA, XS, YS, PASSO)
MASC_ASFALTO = chao.mascara_asfalto(AQUI, sat_max=0.10, verde_max=0.015, lum_min=0.30)


def largura_medida(linha, mascara, minimo, maximo, omissao, meia=3.5, limiar=0.45):
    """Largura da faixa da máscara ao longo de uma linha: perfil perpendicular de ±meia m (passo de 0,5 m), contado
    a partir do eixo para os dois lados até a fração de píxeis bons cair abaixo de `limiar`."""
    m, xs, ys, passo = mascara
    co = shapely.get_coordinates(shapely.segmentize(linha, 1.0))
    if len(co) < 3:
        return omissao
    tg = np.gradient(co, axis=0)
    tg /= np.maximum(np.hypot(tg[:, 0], tg[:, 1]), 1e-9)[:, None]
    nr = np.stack([-tg[:, 1], tg[:, 0]], 1)
    perfil = []
    for k in np.arange(-meia, meia + 0.01, 0.5):
        q = co + nr * k
        c = np.round((q[:, 0] - xs[0]) / passo).astype(int)
        r = np.round((q[:, 1] - ys[0]) / passo).astype(int)
        ok = (c >= 0) & (c < len(xs)) & (r >= 0) & (r < len(ys))
        perfil.append(m[r[ok], c[ok]].mean() if ok.any() else 0.0)
    perfil = np.array(perfil)
    meio = len(perfil) // 2
    if perfil[meio - 1:meio + 2].max() < limiar:
        return omissao  # faixa tapada (copas, sombras): fica a largura típica
    a = meio
    while a > 0 and perfil[a - 1] >= limiar:
        a -= 1
    b = meio
    while b < len(perfil) - 1 and perfil[b + 1] >= limiar:
        b += 1
    return float(np.clip((b - a + 1) * 0.5, minimo, maximo))


def chaikin(linha, n=3):
    """Alisa um traçado (cantos de Chaikin, pontas fixas): os carreiros do OSM são polilinhas de poucos vértices e no
    chão os caminhos fazem curvas."""
    co = shapely.get_coordinates(linha)
    for _ in range(n):
        if len(co) < 3:
            break
        q = [co[0]]
        for a, b in zip(co[:-1], co[1:]):
            q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        q.append(co[-1])
        co = np.array(q)
    return shapely.LineString(co)


def carreiros():
    out, med = [], []
    for i, f in enumerate(F["caminhos"]):
        if f["classe"] not in ("footway", "path", "steps", "pedestrian") or f["geometria"]["type"] != "LineString":
            continue
        L = shapely.LineString(osm_linha(i))
        if L.length < 3 or not L.intersects(PARQUE) or L.within(ADRO):
            continue
        La = chaikin(chao.alinhar_osm(L, MASC_CLARA, procura=5.0, troco=20.0, meia=1.0, minimo=0.30))
        w = largura_medida(La, MASC_CLARA, 1.8, 5.0, 2.6)
        med.append((i, round(L.length), w))
        out.append(La.buffer(w / 2, cap_style="round", join_style="round", quad_segs=6))
    g = shapely.union_all(out).buffer(0.8, quad_segs=6).buffer(-0.8, quad_segs=6).simplify(0.1)
    return g.intersection(PARQUE).difference(ADRO), med


LARG_RUA = {"primary": (7.0, 10.0, 8.0), "tertiary": (6.0, 9.0, 7.0), "residential": (5.0, 8.0, 6.0),
            "service": (3.5, 6.0, 4.0), "unknown": (4.0, 7.0, 5.0)}
CALCADA_RUAS = (83, 91, 114, 124)  # Rua Conde Dom Henrique e Largo Martins Sarmento: cubos de parede a parede (correções abaixo)
# Volta 7: os troços 114 e 124 do Largo Martins Sarmento são empedrado como o 91 (ortofoto: granito claro e quente,
# 224–230 de luminância contra 190–200 do asfalto das outras ruas; foto 150), não asfalto com passeios.
DESLOC_CALCADA = {83: (-3.0, 0.0), 91: (-3.75, 3.3), 114: (0.0, 0.0), 124: (0.0, 0.0)}


# largura (mín., máx., omissão) dos troços medidos na ortofoto: 91 e 114 são a rua com os carros dos dois lados
# (c. 12 m na ortofoto ampliada), 124 é a travessa clara que desce para o edifício do pátio (c. 5 m)
LARG_CALCADA = {91: (9.0, 15.0, 12.0), 114: (8.0, 15.0, 11.0), 124: (3.0, 7.0, 5.0)}
MEDIDAS_CALCADA = []
MASC_PISO = (MASC_CLARA[0] | MASC_ASFALTO[0],) + tuple(MASC_CLARA[1:])  # piso claro ou cinzento, sem verde nem copas


def ruas_empedrado():
    """Eixos das ruas de empedrado (para alinhar os arcos do leque) e a faixa dos troços 114 e 124, com a largura medida
    na faixa clara da ortofoto (6 a 14 m)."""
    eixos, faixas = [], []
    for i in CALCADA_RUAS:
        L = shapely.LineString(osm_linha(i, DESLOC_CALCADA[i]))
        if i in LARG_CALCADA:
            mn, mx, om = LARG_CALCADA[i]
            La = chaikin(chao.alinhar_osm(L, MASC_PISO, procura=6.0, troco=30.0, meia=2.0, minimo=0.35), 2)
            w = largura_medida(La, MASC_PISO, mn, mx, om, meia=mx / 2 + 1.0, limiar=0.5)
            MEDIDAS_CALCADA.append((i, round(w, 1)))
            faixas.append(La.buffer(w / 2, cap_style="flat", join_style="round", quad_segs=6))
            L = La
        eixos.append([[round(x, 2), round(y, 2)] for x, y in shapely.get_coordinates(L.simplify(0.2))])
    return eixos, shapely.union_all(faixas)


def ruas():
    faixas, eixos = [], []
    for i, f in enumerate(F["caminhos"]):
        if f["classe"] not in LARG_RUA or f["geometria"]["type"] != "LineString" or i in CALCADA_RUAS:
            continue
        L = shapely.LineString(osm_linha(i))
        if not L.intersects(VILA.buffer(5)):
            continue
        La = chaikin(chao.alinhar_osm(L, MASC_ASFALTO, procura=6.0, troco=30.0, meia=2.0, minimo=0.35), 2)
        mn, mx, om = LARG_RUA[f["classe"]]
        w = largura_medida(La, MASC_ASFALTO, mn, mx, om, meia=6.0, limiar=0.5)
        faixas.append(La.buffer(w / 2, cap_style="flat", join_style="round", quad_segs=6))
        eixos.append({"osm": i, "classe": f["classe"], "nome": f["nome"], "largura": w,
                      "eixo": [[round(x, 2), round(y, 2)] for x, y in shapely.get_coordinates(La.simplify(0.2))]})
    g = shapely.union_all(faixas).buffer(1.0, quad_segs=6).buffer(-1.0, quad_segs=6).simplify(0.1) if faixas else shapely.Polygon()
    return g, eixos


CARREIROS, MEDIDAS_CARREIROS = carreiros()
FAIXA_RODAGEM, EIXOS_RUAS = ruas()
EIXOS_CALCADA, FAIXA_SARMENTO = ruas_empedrado()
SEM_RELVA = ("asfalto", "erva", "saibro", "mato", "rocha", "terra")  # as copas das árvores de arruamento pendem sobre a rua


def limpar_parque(cl):
    """Manchas de saibro e terra no parque com menos de 60 m² longe dos carreiros, e de erva com menos de 400 m²: são
    sombras das copas e falhas da cor da ortofoto, não chão à vista (Street View: relva aparada)."""
    perto = CARREIROS.buffer(1.0)
    sol = [p for n in ("saibro", "erva", "terra") if n in cl
           for p in shapely.get_parts(cl[n].intersection(PARQUE).difference(ADRO))
           if (p.area < 60 and not p.intersects(perto)) or (n == "erva" and p.area < 400)]
    return shapely.union_all(sol) if sol else shapely.Polygon()


def passeios(cl):
    """Passeios: faixa de 2 m de cada lado da faixa de rodagem, sobre o chão sem verde da vila (até às casas).
    Fecham-se os entalhes de menos de 1,6 m (sombras e carros na cor da ortofoto) e caem os bocados de menos de 4 m²,
    para os lancis não fazerem degraus."""
    banda = FAIXA_RODAGEM.buffer(2.0, join_style="round").difference(FAIXA_RODAGEM)
    p = banda.intersection(VILA).intersection(cl.get("asfalto", shapely.Polygon()))
    p = p.buffer(0.8, quad_segs=6).buffer(-0.8, quad_segs=6).intersection(banda).intersection(VILA)
    return shapely.union_all([q for q in shapely.get_parts(p) if q.area >= 4.0] or [shapely.Polygon()])


SAIBRO_LISO = {}


def saibro_solto(cl):
    """Manchas de saibro do parque fora dos carreiros desenhados (largos e clareiras da proposta): a cor da ortofoto dá
    bordos em escada de 1 m. Fica a forma aberta e fechada com 1 m de raio (bordo liso); o que sobra volta a relva."""
    s = cl.get("saibro", shapely.Polygon()).intersection(PARQUE).difference(CARREIROS).difference(ADRO)
    lisa = s.buffer(-1.0, quad_segs=6).buffer(1.8, quad_segs=6).buffer(-0.8, quad_segs=6).simplify(0.15)
    lisa = shapely.union_all([q for q in shapely.get_parts(lisa.intersection(PARQUE).difference(ADRO)) if q.area >= 8.0]
                             or [shapely.Polygon()])
    SAIBRO_LISO["g"] = lisa
    return s.difference(lisa)


CORRECOES = [
    ("relva", limpar_parque,
     "manchas claras soltas no parque (saibro e terra < 60 m² fora dos carreiros, erva < 400 m²): sombras e falhas da cor; relva aparada"),
    ("saibro", CARREIROS,
     "carreiros do parque: saibro claro e compactado (Street View junto à igreja), desenhados como faixas contínuas: "
     "eixo do OSM assente na faixa clara da ortofoto e largura medida nela (1,8 a 5 m)"),
    ("relva", saibro_solto,
     "largos de saibro do parque fora dos carreiros: bordo alisado (a cor dá escadas de 1 m); o resto é relva"),
    ("saibro", lambda cl: SAIBRO_LISO["g"].union(CARREIROS), "largos de saibro alisados, com os carreiros por cima"),
    ("asfalto", chao.pela_classe(VILA, "erva", "saibro", "rocha", "terra"),
     "vila: o chão sem verde nem copas fora do parque são ruas, passeios e parques de estacionamento (asfalto na "
     "ortofoto e no Street View); a fronteira é a da cor"),
    ("lajeado", passeios,
     "passeios de lajes de granito, 2 m de cada lado da faixa de rodagem, até às casas (Street View)"),
    ("asfalto", FAIXA_RODAGEM.intersection(VILA.buffer(3.0)),
     "faixa de rodagem: eixo do OSM assente no asfalto da ortofoto, largura medida (5 a 10 m), bordos direitos"),
    ("calcada", chao.pela_classe(chao.faixa(osm_linha(83, (-3.0, 0.0)), 15.0, "flat"), *SEM_RELVA, "lajeado"),
     "Rua Conde Dom Henrique (OSM 83, 3 m a nascente do meio da rua na ortofoto): cubos de granito de parede a "
     "parede, com os carros e o passeio largo (Street View), c. 15 m, pontas direitas; os canteiros de relva ficam"),
    ("calcada", chao.pela_classe(FAIXA_SARMENTO, *SEM_RELVA, "relva", "lajeado"),
     "Largo Martins Sarmento (OSM 91, 114 e 124; volta 7): empedrado de parede a parede, eixo assente no piso da "
     "ortofoto e largura medida nele (91 e 114: a rua com os carros dos dois lados, 9 a 15 m; 124: a travessa que "
     "desce para o edifício do pátio, 3 a 7 m)"),
    ("calcada", chao.pela_classe(ADRO, "erva", "saibro", "asfalto"),
     "adro do Paço: cubos de granito em quadros com faixas de lajes (Street View); fica a relva dos canteiros"),
    ("lajeado", IGREJA.buffer(2.2, join_style="mitre").difference(IGREJA.buffer(0.3)).union(IGREJA),
     "faixa de lajes de granito à volta da Igreja de São Miguel (Street View: c. 2 m do lado norte)"),
    ("lajeado", PACO_PATIO, "pátio do Paço: lajeado de granito"),
]


def main():
    cl, meio = chao.proposta(AQUI, claro=(0.70, 0.13), rocha_decl=58.0, casa_folga=1.5, sombra=0.33, maioria_raio=2, verde_min=0.03,
                             copa=None)
    cl = chao.aplicar(cl, CORRECOES, meio)
    chao.gravar(AQUI / "dados" / "chao.json", cl, {"fonte": "cor do LiDAR DGT 2025 + classes e MDT + correções à mão",
                                                    "correcoes": [c[2] for c in CORRECOES],
                                                    "eixos_ruas": EIXOS_RUAS, "eixos_calcada": EIXOS_CALCADA, "largura_calcada": MEDIDAS_CALCADA,
                                                    "carreiros": MEDIDAS_CARREIROS})
    for n, g in cl.items():
        print(f"{n:8s} {g.area:9.0f} m²  {len(shapely.get_parts(g)):4d} polígonos")


if __name__ == "__main__":
    main()
