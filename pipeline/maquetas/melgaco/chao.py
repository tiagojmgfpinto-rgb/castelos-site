"""Classes do chão da maqueta de Melgaço -> dados/chao.json (método "metro a metro", novembro de 2026).

1. Proposta automática a 0,5 m (kit/chao.py, grelha do LiDAR 2025 de x0, y0): cor do ortofotomapa (dados/orto.jpg),
   classes e declive: relva, erva, mato debaixo das copas (os quintais e a encosta a norte), saibro e rocha.
2. Correções à mão (lista CORRECOES, por ordem; cada uma manda sobre as anteriores):
   - o recinto do castelo é relvado, com os afloramentos de granito onde o chão sobressai do relevo à volta (MDT);
   - o carreiro de lajes da entrada e o pátio da barbacã (fotografia de cima): lajeado;
   - as ruas, vielas, largos e escadas do centro histórico (traçado do OSM, que aqui assenta bem no ortofotomapa,
     com a largura da classe), o chão sem verde até 6 m das casas e o claro de fora do castelo: calçada de granito.
   - 0.8 (dez. 2026, pedido do Tiago: «não consigo perceber as ruas nem os passeios»): as ruas passam a ter a largura
     medida no LiDAR (ruas.py -> dados/ruas.json) e são as únicas de cubos; ao longo das casas, uma guia de lajes de
     granito de 0,45 m de cada lado (foto 57: a ruela de cubos com as lajes encostadas às casas); os passeios e os
     largos de fora da muralha (o terreiro a norte, o passeio a poente, o largo da Porta de Baixo) são lajeado de
     lajes retangulares (foto 68), e os pátios entre as casas ficam calçada.

    python pipeline/maquetas/melgaco/chao.py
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
from pecas import env_planta as ep  # noqa: E402

F = json.loads((AQUI / "dados" / "fontes.json").read_text())  # já em metros da cena
MUR = json.loads((AQUI / "dados" / "muralhas.json").read_text())
# 0.8: o disco inteiro da base (centro (-37; -9), raio 72 m, como em construir.py); até à 0.7 era a caixa
# (-112..46, -40..46) da maqueta retangular de antes e o sul do disco ficava com a classe mais próxima
CAIXA = shapely.Point(-37.0, -9.0).buffer(72.0, 128)
CENTRO = (-0.56, -1.09)  # centro do recinto (tracar.py, como em construir.py)


def recinto():
    """A face de dentro da cerca, pelas estações de 2 em 2 graus de dados/muralhas.json (rin), com uma mediana de 5
    estações (como em construir.py: as escadas em V e as torres coladas dão leituras falsas)."""
    az = np.array([e["az"] for e in MUR["cerca"] if e and e.get("rin")])
    r = np.array([e["rin"] for e in MUR["cerca"] if e and e.get("rin")])
    rm = np.array([np.median(np.take(r, range(i - 2, i + 3), mode="wrap")) for i in range(len(r))])
    a = np.radians(az)
    return shapely.Polygon(np.column_stack([CENTRO[0] + rm * np.sin(a), CENTRO[1] + rm * np.cos(a)])).buffer(0)


RECINTO = recinto()
CASAS = [shapely.Polygon(f["geometria"]["coordinates"][0]).buffer(0) for f in F["edificios"]
         if f["geometria"]["type"] == "Polygon"]
LARGURA = {"residential": 5.0, "service": 4.0, "pedestrian": 4.0, "unknown": 4.0, "footway": 2.5, "steps": 2.5}
RUAS = shapely.union_all([shapely.LineString(f["geometria"]["coordinates"]).buffer(LARGURA[f["classe"]] / 2,
                                                                                    cap_style="flat")
                          for f in F["caminhos"] if f["geometria"]["type"] == "LineString"
                          and f["classe"] in LARGURA]).difference(RECINTO.buffer(1.0))


def _casas_lidar():
    """Os telhados da classe 6 do LiDAR (há casas que o OSM não tem, entre a Rua Direita e a muralha sul)."""
    lid = np.load(AQUI / "dados" / "lidar.npz")
    xs, ys, passo = chao.grelha(lid)
    m = ndi.binary_opening(lid["classe"] == 6, iterations=2)
    g = chao.raster_para_poligonos(np.where(m, 0, -1), xs[0], ys[0], passo, ["casa"], area_min=12.0, alisar=0.5)
    return g.get("casa", shapely.Polygon())


# 0.8: as ruas medidas (ruas.py): corredores com a largura do LiDAR, por classe do chão
RUAS_M = json.loads((AQUI / "dados" / "ruas.json").read_text())["ruas"] if (AQUI / "dados" / "ruas.json").exists() else []


def corredores(classe):
    from ruas import corredor
    gs = [corredor(r) for r in RUAS_M if r["chao"] == classe]
    return shapely.union_all(gs).difference(RECINTO.buffer(1.0)) if gs else shapely.Polygon()


def sem_furos(g, area=40.0):
    """Tapa os furos pequenos entre corredores que se cruzam (dariam ilhas de guia no meio da rua)."""
    ps = []
    for p in shapely.get_parts(g):
        ps.append(shapely.Polygon(p.exterior, [i for i in p.interiors if shapely.Polygon(i).area > area]))
    return shapely.union_all(ps) if ps else shapely.Polygon()


RUAS_CALCADA = sem_furos(corredores("calcada"))
RUAS_LAJEADO, RUAS_ESCADAS = corredores("lajeado"), corredores("escadas")
GUIA = 0.45


def fora_da_vila():
    """O lado de fora da muralha da vila (as estações de dados/muralhas.json têm a normal virada para dentro): o
    terreiro a norte, o passeio a poente e o largo da Porta de Baixo."""
    v = [e for e in MUR["vila"] if e]
    p = np.array([(e["x"], e["y"]) for e in v])
    n = np.array([(e["nx"], e["ny"]) for e in v])
    fora = shapely.Polygon(np.vstack([p, (p - n * 100.0)[::-1]])).buffer(0)
    # a sul da Porta de Baixo a muralha da maqueta acaba: o largo à frente da porta é fora até à face do bloco
    return fora.union(shapely.box(-140.0, -45.0, -99.6, -20.0))


FORA_VILA = fora_da_vila()  # largura das lajes encostadas às casas (foto 57)

URBANO = shapely.union_all([c.buffer(6.0) for c in CASAS] + [_casas_lidar().buffer(5.0)]).difference(RECINTO.buffer(1.0))
def guias():
    """As lajes de granito ao longo das casas, dos dois lados das ruas de cubos (foto 57): a faixa de 0,45 m por dentro
    do bordo da rede de ruas, só onde o bordo corre a menos de 1 m de uma casa (nas pontas abertas e nos largos não)."""
    casas = shapely.union_all(CASAS + [_casas_lidar()]).buffer(1.0)
    rede = RUAS_CALCADA
    faixa = rede.difference(rede.buffer(-GUIA, join_style="mitre"))
    return faixa.intersection(casas).buffer(0.05).buffer(-0.05).intersection(rede)


FORA = CAIXA.difference(RECINTO.buffer(1.2))
CERCA_FORA = RECINTO.buffer(2.6)
# 1.0: a rua de asfalto a norte do parque (orto 2025: o lancil por onde os carros estacionam)
# a fronteira com o parque é o muro de suporte (LiDAR); o recanto da escada fica do lado da rua
RUA_N = shapely.Polygon([(-92, 56.6), *ep.SUPORTES["parque_O"][0], *ep.SUPORTES["parque_E"][0], (-8, 59.4), (-8, 70), (-92, 70)])
PARQUE_N = shapely.Polygon([(-62, 57), (-61, 47.6), (-52, 45.2), (-43, 46.2), (-36.5, 43.6), (-31.5, 43.6), (-28.7, 43.8), (-15, 44.2), (3, 44.0),
                            (6.5, 40.2), (10.5, 37.0), (19, 38.6), (27, 37), (36, 34), (36, 66), (-62, 66)])
VERDE_NO = shapely.Polygon([(-61, 47.6), (-52, 45.2), (-43, 46.2), (-36.5, 43.6), (-32.4, 43.6), (-31.4, 38.6), (-34, 39.2), (-38.2, 38.4), (-43, 36.6), (-51.8, 38.4), (-61, 38.2)])




def ingreme(decl=0.42):
    """Onde o LiDAR, já sem os muros de suporte, desce mais de 40 % fora da vila não há calçada: é talude (65, 66, 73, 79)."""
    lid = np.load(AQUI / "dados" / "lidar.npz")
    xs, ys, passo = chao.grelha(lid)
    Z = ndi.gaussian_filter(lid["mdt"] / 100.0, 1.2)
    gy, gx = np.gradient(Z, passo)
    m = ndi.binary_opening(np.hypot(gx, gy) > decl, iterations=1)
    g = chao.raster_para_poligonos(np.where(m, 0, -1), xs[0], ys[0], passo, ["t"], area_min=5.0, alisar=0.5).get("t", shapely.Polygon())
    zona = FORA_VILA.intersection(shapely.box(-76, 33, -30, 50)).union(shapely.box(5, 20, 40, 50)).difference(shapely.union_all(CASAS + [_casas_lidar()]).buffer(2.0))
    pisos = shapely.union_all([ep.caminho(RECINTO.buffer(1.5)), ep.TERREIRO[0], ep.LAGO.buffer(0.7), ep.PASSEIO_PB, ep.RUA_PB] + [p for p, _ in ep.PATAMARES.values()]
                              + [ep.lanco(n, 0.4) for n in ep.LANCOS] + [shapely.LineString(p).buffer(1.6, cap_style="flat") for p, _ in ep.SUPORTES.values()]
                              + [shapely.Polygon([(-80.7, 31), (-77.25, 33.45), (-75, 35.2), (-72, 35.75), (-66, 36.6), (-60, 36.8), (-58, 33.3), (-66, 33.2), (-72, 32.4), (-78, 29.5)])])
    # o pé da muralha a poente: penedos e arbustos numa faixa de 4 m (68, 73; LiDAR: sobe 3 m entre o passeio e o pano)
    pe = shapely.LineString([(e["x"], e["y"]) for e in MUR["vila"] if e]).buffer(5.2).intersection(FORA_VILA).intersection(shapely.box(-97, 6, -77, 30.6))
    return g.buffer(0.6).buffer(-0.8).intersection(zona).union(pe).difference(pisos)


SOBRAS_N = shapely.union_all([shapely.box(-34.5, 31.6, -11, 40.5), shapely.box(-12, 32, 6, 40), shapely.box(6, 22, 30, 36.5), shapely.box(23.5, 11, 28, 16.4)])

CORRECOES = [
    ("calcada", RUAS, "ruas, vielas, largos e escadas do centro histórico: o traçado do OSM com a largura da classe, "
                      "em calçada de granito"),
    ("calcada", chao.pela_classe(URBANO, "erva", "saibro", "rocha"),
     "pátios e largos entre as casas: o chão sem verde até 6 m das casas (do OSM e da classe 6 do LiDAR) é calçada"),
    ("mato", chao.pela_classe(shapely.box(-72.5, -27.5, -59.0, -12.5), "calcada", "erva"),
     "o quintal murado a sul da Rua Direita: arvoredo cerrado no ortofotomapa (os muros dele são classe 6 no LiDAR)"),
    ("calcada", chao.pela_classe(shapely.box(-112.0, -40.0, -92.0, -12.0), "erva", "rocha"),
     "a rua e o largo à frente da Porta de Baixo (cinzentos com a passadeira no ortofotomapa; a sombra das casas "
     "dava erva)"),
    ("calcada", chao.pela_classe(CAIXA.difference(RECINTO.buffer(1.0)), "saibro"),
     "o claro de fora do castelo (o largo a noroeste, o passeio ao pé da muralha a poente, a rua dos carros a "
     "nordeste): no centro histórico não há saibro, é calçada"),
    # 0.8 (pedido do Tiago sobre as ruas e os passeios)
    ("lajeado", chao.pela_classe(FORA_VILA, "calcada"),
     "0.8: fora da vila (o terreiro a norte da muralha, o passeio a poente, o largo à frente da Porta de Baixo) o chão "
     "claro é lajeado de lajes retangulares (foto 68), não cubos"),
    ("lajeado", RUAS_LAJEADO, "0.8: os passeios e carreiros do OSM (footway), com a largura medida no LiDAR"),
    ("calcada", RUAS_CALCADA, "0.8: as ruas do OSM com a largura medida no LiDAR (ruas.py): cubos de granito"),
    ("escadas", RUAS_ESCADAS, "0.8: as escadas do OSM com a largura medida no LiDAR"),
    ("guia", lambda cl: guias(), "0.8: guias de lajes de 0,45 m ao longo das casas nas ruas de cubos (foto 57)"),
    # 1.0 (dez. 2026): plantas medidas por fotogrametria (pecas/env_planta.py)
    ("relva", RECINTO.buffer(1.2), "1.0: o recinto é relvado; os afloramentos são peças próprias (pecas/afloramentos.py)"),
    ("erva", ep.GASTO.intersection(RECINTO), "1.0: chão gasto do pátio: orla dos carreiros e das lajes, ramal de poente (orto 2025, drone 14)"),
    ("terra", ep.CARREIROS.intersection(RECINTO.buffer(1.2)), "1.0: carreiros de terra batida C1 a C5"),
    ("mato", shapely.union_all([ep.TALUDE_N, ep.TALUDE_NE, ep.TALUDE_E, VERDE_NO]).intersection(FORA), "1.0: taludes de arbustos a N, NE e E"),
    ("calcada", PARQUE_N.intersection(FORA), "1.0: o parque a norte é de cubos (orto 2025, foto 79)"),
    ("mato", shapely.Polygon([(-28.2, 36.4), (-27.2, 33.0), (-18, 33.4), (-12, 35.2), (-12.8, 41.6), (-15.0, 39.4), (-17, 37.9), (-22, 38.3), (-26, 37.8), (-28.1, 38.4)]).intersection(FORA),
     "1.0: sebe densa entre o caminho e o lago (foto 65, drone 14)"),
    ("mato", shapely.Polygon([(5.8, 39.8), (9.4, 34.4), (10, 31.6), (13.4, 36), (10.6, 38.8), (7, 41.8)]).intersection(FORA), "1.0: talude N, canto nascente"),
    ("mato", shapely.Polygon([(-98.9, -20.3), (-97.0, -20.6), (-98.8, -26.4), (-101.2, -25.6)]), "1.0: canteiro dos ciprestes (foto 68)"),
    ("mato", chao.pela_classe(ingreme(), "calcada", "lajeado", "erva", "guia", "rocha"), "1.0: taludes: a calçada só em patamares e rampas suaves"),
    ("mato", chao.pela_classe(SOBRAS_N.intersection(FORA), "calcada", "lajeado", "erva", "rocha", "guia"), "1.0: o talude abaixo do caminho da cerca (65, 79) e o do canteiro NE"),
    ("asfalto", RUA_N, "1.0: a rua de asfalto a norte do parque"),
    ("asfalto", ep.INFANTIL, "1.0: pavimento escuro do parque infantil"),
    ("mato", shapely.union_all([ep.CANT_COMPRIDO] + [shapely.Point(x, y).buffer(r) for x, y, r in ep.CANT_REDONDOS]), "1.0: canteiros do parque"),
    ("calcada", shapely.union_all([ep.caminho(RECINTO.buffer(1.5)), ep.TERREIRO[0]] + [p for p, _ in ep.PATAMARES.values()]
                                  + [ep.lanco(n, 0.4) for n in ep.LANCOS]), "1.0: caminho ao pé da cerca, terreiro da porta norte, patamares"),
    ("mato", ep.CANTEIRO_NE, "1.0: canteiro dentro do L da escadaria NE"),
    ("rocha", ep.LAGO.buffer(0.2), "1.0: fundo do lago (a água é uma peça)"),
    ("calcada", ep.LARGO_PN, "1.0: largo da porta norte em cubos"),
    ("calcada", ep.RUA_PB, "1.0: a rua em frente da Porta de Baixo é de cubos miúdos (fotos 72, 74)"),
    ("lajeado", ep.PASSEIO_PB, "1.0: passeio de lajes à esquerda da Porta de Baixo (fotos 71, 72)"),
    ("mato", ep.CANTEIRO_PB, "1.0: canteiro ao pé da muralha (foto 68)"),
]


def main():
    cl, _ = chao.proposta(AQUI, claro=(0.62, 0.10), casa_folga=2.0, sombra=0.28, area_min=6.0)
    cl = chao.aplicar(cl, CORRECOES, CAIXA)
    chao.gravar(AQUI / "dados" / "chao.json", cl, {"fonte": "cor do ortofotomapa DGT 2021 + classes e MDT do LiDAR "
                                                            "2025 + correções à mão",
                                                    "correcoes": [c[2] for c in CORRECOES]})
    for n, g in cl.items():
        print(f"{n:8s} {g.area:9.0f} m²  {len(shapely.get_parts(g)):4d} polígonos")


if __name__ == "__main__":
    main()
