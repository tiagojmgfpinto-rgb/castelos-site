"""Os penedos que fazem parte da imagem do castelo, nos sítios da nuvem LiDAR e com as formas das fotografias.

As silhuetas das faces a pique (dados/contornos.json) foram seguidas ponto a ponto nas fotografias das vistas e
projetadas pelas câmaras resolvidas no plano de cada face: ponta sul da foto 35 (V08) e, por dentro, da 04 (V11); penedos
do muro entre recintos da 59 (V07); penedo em pé da 69 (V10); pano N da 39 (V06). Os topos seguem o relevo do LiDAR.
Coordenadas de planta (x este, y norte) e cotas - 1000.
"""
import json
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage as ndi

from . import terreno
from .penedos import bloco, frontal, simplificar

C = json.loads((Path(__file__).resolve().parents[1] / "dados" / "contornos.json").read_text())
_ALTO = ndi.maximum_filter(ndi.gaussian_filter(terreno.Z_BRUTO, 0.8), 5)


def teto(x, y):
    """Relevo medido no topo dos penedos."""
    return terreno.amostra(_ALTO, x, y) + 0.05


# degraus da subida à Porta da Traição, de baixo para cima: (planta, cotas do topo); o último é a rocha debaixo da chapa
SUBIDA_N = [
    ([(-6.95, 69.9), (-6.8, 70.5), (-6.15, 70.75), (-5.85, 70.25), (-6.2, 69.8)], [(-6.4, 70.2, 22.97), (-6.0, 70.4, 22.93), (-6.8, 70.4, 22.98)]),
    ([(-7.75, 69.65), (-7.8, 70.4), (-7.0, 70.6), (-6.8, 70.15), (-6.95, 69.7)], [(-7.2, 70.0, 23.30), (-7.0, 70.4, 23.27), (-7.7, 70.2, 23.34)]),
    ([(-9.1, 69.2), (-9.1, 70.0), (-7.9, 70.4), (-7.6, 69.95), (-7.7, 69.3)], [(-9.0, 69.5, 23.80), (-7.8, 69.6, 23.66), (-8.2, 70.2, 23.60)]),
    ([(-10.15, 68.2), (-9.95, 69.1), (-8.7, 69.4), (-8.2, 69.0), (-8.4, 68.2)], [(-10.0, 68.4, 24.05), (-8.5, 68.4, 24.12), (-9.2, 69.3, 23.98)]),
    ([(-12.12, 66.95), (-12.12, 67.35), (-11.8, 67.88), (-10.15, 69.08), (-9.85, 68.9), (-9.85, 66.95)], [(-11.8, 67.2, 24.07), (-10.2, 68.5, 24.07), (-10.2, 67.2, 24.07)]),
]
_ENCOSTO = np.array([(-30.0, 68.4), (-9.8, 68.5), (-8.6, 68.65), (-7.4, 69.0), (-6.6, 69.6), (-5.4, 70.0), (-4.0, 70.7), (0.0, 73.0), (30.0, 80.0)])


def passagem(X, Y, Z):
    """Vazio da subida: a face do penedo da esquerda é quase a prumo e não entra no caminho (foto T7)."""
    return np.interp(X, _ENCOSTO[:, 0], _ENCOSTO[:, 1]) + 0.10 * np.clip(25.0 - Z, 0, 4) - Y


def lista():
    """[(nome, função que faz a malha, razão da simplificação, planta onde o relevo desce, cota a que desce)]"""
    L = []

    def f(nome, frente, tras, fendas=(), fundo=None, razao=0.2, planta=None, **k):
        c = C[nome]
        o, n = np.array(c["o"]), np.array(c["n"])
        t = np.array([-n[1], n[0]])
        s = [q[0] for q in c["sz"]]
        if planta is None:
            planta = [o + t * a + n * b for a, b in ((min(s), tras), (max(s), tras), (max(s), frente), (min(s), frente))]
        fendas = [(C[a]["sz"] if isinstance(a, str) else a, l_, p) for a, l_, p in fendas]
        L.append((nome, lambda: frontal(c["sz"], o, n, frente, tras, fendas=fendas, **k), razao, shapely.Polygon(planta).buffer(-0.1), fundo))

    def b(nome, planta, topo, pe, razao=0.2, fundo=None, rebaixo=None, **k):
        L.append((nome, lambda: bloco(planta, topo, pe, **k), razao, shapely.Polygon(rebaixo or planta).buffer(-0.1), fundo))

    # ------------------------------------------------ ponta sul (fotos 35, 49, 04, 03, 73)
    lapa = [(-5.35, -68.4), (-5.4, -66.0), (-6.0, -65.0), (-7.6, -63.4), (-9.3, -62.1), (-11.8, -61.5), (-12.6, -62.6), (-12.6, -68.4)]
    f("ponta_a", 0.30, -3.6, [("ponta_a.fenda", 0.20, 0.9), ("ponta_a.goteira", 0.26, 0.45), ("ponta_a.goteira2", 0.09, 0.18)], 14.2,
      teto=teto, semente=3, boleado=0.05, aresta=0.20, razao=0.25, facetas=2, ondas=0.12)
    f("ponta_esq", 0.10, -5.0, fundo=15.0, base=12.6, semente=5, boleado=0.05, aresta=0.16, facetas=2, ondas=0.10, teto=teto)
    f("ponta_b1", 0.45, -3.0, semente=6, boleado=0.05, aresta=0.12, facetas=3, ondas=0.08, base=11.5, fundo=12.5)
    f("ponta_b2", 0.55, -3.0, [], semente=7, boleado=0.05, aresta=0.12, facetas=4, ondas=0.09, base=11.0, fundo=12.5)
    f("ponta_cd", 0.42, -1.0, [("ponta_cd.f2", 0.12, 0.6)], semente=9, boleado=0.04, aresta=0.12, base=11.5, facetas=4, ondas=0.10)
    f("ponta_e", 0.75, -0.6, semente=13, boleado=0.12, aresta=0.14, facetas=3, ondas=0.08, base=11.5)
    f("ponta_prat", 2.4, -0.4, [], semente=17, boleado=0.06, aresta=0.16, facetas=5, ondas=0.12, base=9.0, inclina=0.12)
    b("ponta_fundo", [(-12.6, -66.9), (-5.4, -66.9), (-5.4, -69.3), (-12.6, -69.3)], [(-9, -68, 19.2)], 11.5, semente=8, talude=0.0, facetas=0, aresta=0.2, ondas=0.12, fundo=12.5)
    # por dentro: a laje de cima com o beiral, o abrigo escuro por baixo e o maciço a poente
    b("ponta_lapa", lapa, [(-9, -65, 21.6)], 15.6, teto=teto, talude=0.0, aresta=0.30, facetas=0, semente=4, ondas=0.30,
      rebaixo=[(-5.0, -68.4), (-4.9, -65.2), (-7.0, -62.2), (-9.2, -60.6), (-12.0, -60.4), (-12.3, -68.4)],
      cortes=[((-9.0, -62.0, 17.5), (0.42, 0.12, -1.0))], fendas=[((-8.0, -62.6, 19.4), (0.15, 0.3, 1), 0.10, 0.4)], fundo=14.3)
    b("ponta_oeste", [(-16.6, -61.6), (-14.0, -61.2), (-12.2, -61.7), (-11.7, -64.0), (-11.7, -68.6), (-13.6, -68.7), (-15.2, -68.6), (-16.6, -68.0)],
      [(-14, -65, 22.5)], 11.5, teto=teto, talude=0.04, aresta=0.35, facetas=1, semente=5, fundo=17.0,
      rebaixo=[(-13.4, -61.6), (-12.0, -61.6), (-11.6, -64.0), (-11.6, -69.6), (-13.4, -69.6)])
    f("ponta_h", 0.7, -2.4, semente=21, boleado=0.20, aresta=0.42, fundo=15.8, facetas=2)
    f("ponta_i", 1.2, -4.5, semente=23, boleado=0.15, aresta=0.35, base=13.0)
    f("ponta_g", 1.9, -2.6, semente=19, boleado=0.12, aresta=0.25, teto=teto, base=14.0, facetas=5, ondas=0.14)

    # ------------------------------------------------ penedos do muro entre recintos (fotos 30, 47, 62, 13, 59)
    f("recintos_alto", 1.5, -2.4, semente=31, boleado=0.10, aresta=0.20, base=27.0, razao=0.25, facetas=4, ondas=0.10)
    f("recintos_baixo", 0.85, -1.4, semente=33, boleado=0.14, aresta=0.20, base=28.0, razao=0.3, facetas=4, ondas=0.08)

    # ------------------------------------------------ penedo do pano N (fotos 22, 39, 42, 69)
    # o relevo do LiDAR sobe pela face acima: à frente dela fica na linha do pé que a foto 39 mostra
    def pe_norte(x, y):
        pe = np.interp(x, [-7.5, -5.5, -4.6, -3.5, -2.4, 0.06, 2.36, 6.4], [26.95, 27.0, 27.6, 28.0, 28.33, 29.05, 29.9, 30.75])
        return np.where(y > 62.3, 27.0, pe - 0.02)

    f("norte_c", 0.25, -4.0, [("norte_c.fenda3", 0.10, 0.25), ], semente=43,
      boleado=0.04, aresta=0.12, inclina=0.10, facetas=3, teto=teto, base=26.5, ondas=0.18, rugosidade=0.07, bancos=(1.7, 0.42, 0.20), fundo=pe_norte,
      planta=[(-4.4, 60.9), (6.6, 60.9), (6.6, 66.2), (-4.4, 66.2)])
    f("norte_o", 0.75, -2.6, [], semente=45, boleado=0.04, aresta=0.12, facetas=3, inclina=0.06, teto=teto, ondas=0.14, rugosidade=0.07, bancos=(2.3, 0.24, -0.35), fundo=pe_norte,
      planta=[(-7.6, 60.7), (-3.8, 60.7), (-3.8, 64.8), (-7.6, 64.8)])
    # do lado de fora: maciço do cunhal, a E, e maciço central, com a garganta de mato entre os dois (foto 69)
    b("norte_e", [(2.9, 69.15), (3.6, 69.75), (6.0, 69.9), (8.6, 69.4), (9.2, 67.2), (8.0, 64.6), (6.4, 63.4), (3.3, 63.0), (2.6, 65.5)],
      [(3.4, 69.0, 31.0), (7.6, 68.9, 31.2), (8.6, 67.6, 30.9), (6.2, 64.4, 32.0), (3.0, 64.0, 32.6), (4.5, 66.6, 32.1)], 22.5,
      talude=0.10, aresta=0.45, facetas=4, semente=41, teto=teto)
    b("norte_pe", [(-7.4, 68.0), (-5.6, 68.7), (-0.5, 69.2), (2.0, 68.0), (2.2, 65.0), (-7.4, 66.2)],
      [(-7.2, 67.6, 26.6), (-4.0, 67.6, 28.9), (0.5, 67.4, 30.6), (0, 65.5, 32.0), (-5, 65.5, 31.6)], 19.0, talude=0.22, aresta=0.4, facetas=5, semente=47,
      fendas=[((-3.2, 68.5, 27), (1, 0.3, 0.2), 0.3, 1.2)], teto=teto, vazios=[passagem])

    # penedo com mato em cima à esquerda da Porta da Traição, por fora (foto 64)
    b("traicao_pe", [(-10.35, 67.75), (-10.05, 67.1), (-8.5, 67.0), (-7.4, 67.4), (-7.6, 68.6), (-9.0, 68.8), (-10.05, 68.4)],
      [(-9.9, 67.2, 24.85), (-8.8, 67.5, 25.25), (-9.4, 67.9, 24.30)], 21.5, talude=0.08, aresta=0.35, facetas=3, semente=61)
    # a subida entre os dois penedos (foto T7 do Tiago; sítios e cotas do LiDAR): o penedo alto da direita, os blocos
    # talhados em degraus, a laje inclinada e a rocha onde assenta a chapa do patamar
    b("subida_dir", [(-8.0, 71.0), (-7.3, 70.82), (-6.75, 70.88), (-6.5, 71.3), (-7.0, 71.7), (-8.0, 71.6)],
      [(-7.1, 70.95, 24.5), (-6.5, 71.4, 23.7), (-8.0, 71.1, 23.3)], 20.8, talude=0.24, aresta=0.32, facetas=0, semente=63, ondas=0.12, passo=0.10)
    for i, (planta_, topo) in enumerate(SUBIDA_N):
        b(f"subida_{i + 1}", planta_, topo, min(q[2] for q in topo) - 2.6, talude=0.06, aresta=0.04, facetas=0, semente=65 + i,
          ondas=0.02 if i == 4 else 0.035, rugosidade=0.015 if i == 4 else 0.03, passo=0.08, razao=0.3)

    # ------------------------------------------------ penedo em pé, a N (foto 69)
    f("em_pe", 1.25, -1.35, [("em_pe.fenda", 0.12, 0.4)], semente=51, boleado=0.35, aresta=0.55, razao=0.3, ondas=0.14)
    f("em_pe_base", 1.5, -1.7, semente=53, boleado=0.20, aresta=0.30, base=18.5)
    return L


# blocos com erva seca em cima (foto 04)
COM_ERVA = ("ponta_lapa", "ponta_oeste")


def construir(so=None):
    """[(nome, V, F, planta, cota a que o relevo desce por dentro)]"""
    out = []
    for nome, faz, razao, planta, fundo in lista():
        if so and not nome.startswith(so):
            continue
        V, F = faz()
        V, F = simplificar(V, F, razao)
        out.append((nome, V, F, planta, fundo if fundo is not None else float(np.quantile(V[:, 2], 0.9)) - 1.6))
    return out
