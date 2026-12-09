"""Classes do chão da maqueta de Lanhoso -> dados/chao.json (método "metro a metro", volta 1 de dezembro de 2026, G19).

1. Proposta automática a 0,5 m (kit/chao.py, grelha do LiDAR 2025 de x0, y0): cor do ortofotomapa (dados/orto.jpg),
   classes e declive: relva (verde vivo: o relvado à volta do santuário, fotos 54 e 63), erva, mato debaixo das copas
   (as encostas cobertas de pinheiros e carvalhos, fotos aéreas 34–39), saibro e rocha.
2. Correções à mão (lista CORRECOES, por ordem; cada uma manda sobre as anteriores):
   - o granito nu do Monte de Lanhoso: as lajes claras do ortofotomapa, as cristas do relevo e o solo nu e inclinado
     da encosta nascente (na sombra do ortofotomapa; a foto de drone de nascente mostra-as) -> rocha;
   - o terreiro entre a torre e o santuário: lajeado e rocha nua cinzenta, contínua da torre (382,7–383,0 m) ao adro
     (377,95 m) (fotos 02 de drone, 63 a 65) -> rocha, com a cor M07;
   - o pátio do castelo, de terra batida escura debaixo da azinheira (foto 27) -> terra;
   - a estrada de acesso (OSM, terciária) -> asfalto; o caminho de serviço que sobe de sul ao terreiro, calçado ->
     calçada (também dentro do terreiro, fotos 55 e 57: volta 2); os carreiros de terra do OSM fora do terreiro -> terra.

    python pipeline/maquetas/lanhoso/chao.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
sys.path.insert(0, str(AQUI.parents[1]))
import comum as C  # noqa: E402
from kit import chao  # noqa: E402

F = json.loads((AQUI / "dados" / "fontes.json").read_text())  # já em metros da cena
DISCO_C, DISCO_R = (-3.0, 6.5), 69.0                       # como em construir.py
DISCO = shapely.Point(*DISCO_C).buffer(DISCO_R, quad_segs=90)
EU, EV = np.array(C.EU), np.array(C.EV)
_ai = np.radians(C.IGREJA_AZ)
ES = np.array([np.sin(_ai), np.cos(_ai)])
EQ = np.array([np.cos(_ai), -np.sin(_ai)])


def W(u, v):
    return tuple(EU * u + EV * v)


def S(s, q):
    return tuple(np.array(C.IGREJA_C) + ES * s + EQ * q)


PATIO = shapely.Polygon([W(*p) for p in [(-5.1, 5.15), (-5.1, 12.0), (-4.3, 13.0), (-4.3, 17.6), (-1.0, 18.4), (2.0, 19.3),
                                          (4.2, 20.0), (7.6, 19.9), (8.4, 18.2), (8.5, 5.2), (9.0, 4.6), (10.3, 3.9),
                                          (5.22, 3.9), (5.22, 5.15)]])
IGREJA = shapely.Polygon([S(*p) for p in [(-15.0, -9.2), (19.8, -9.2), (19.8, 7.0), (-15.0, 7.0)]])
ZONA_T = shapely.Polygon([(-16, 2), (-6, -6), (-8, -26), (-6, -60), (40, -63), (38, 6), (12, 2)])  # o terreiro


def alisar(g, r=1.2):
    """Tira os degraus da grelha de 0,5 m (abrir e fechar com cantos redondos): fronteiras de manchas, não de píxeis."""
    return g.buffer(-r, quad_segs=6).buffer(2 * r, quad_segs=6).buffer(-r, quad_segs=6).simplify(0.15)


def _linhas(classes, largura):
    gs = [shapely.LineString(f["geometria"]["coordinates"]).buffer(largura, cap_style="flat") for f in F["caminhos"]
          if f["geometria"]["type"] == "LineString" and f["classe"] in classes]
    return shapely.union_all(gs) if gs else shapely.Polygon()


def _mascaras():
    lid = np.load(AQUI / "dados" / "lidar.npz")
    xs, ys, passo = chao.grelha(lid)
    mdt, cls = lid["mdt"] / 100.0, lid["classe"]
    o = ndi.uniform_filter(chao._orto(AQUI, len(xs), len(ys)), size=(3, 3, 1))
    lum = o.mean(2)
    sat = o.max(2) - o.min(2)
    verde = (o[..., 1] > o[..., 0] * 1.03) & (o[..., 1] > o[..., 2] * 1.06)
    rel = ndi.gaussian_filter(mdt - ndi.gaussian_filter(mdt, 3.0), 0.7)
    gy, gx = np.gradient(ndi.gaussian_filter(mdt, 1.0), passo)
    dc = np.degrees(np.arctan(np.hypot(gx, gy)))
    X, Y = np.meshgrid(xs, ys)
    pts = shapely.points(X.ravel(), Y.ravel())
    em = lambda g: shapely.contains(g, pts).reshape(X.shape)  # noqa: E731
    terreiro = em(ZONA_T) & ~em(IGREJA.buffer(0.5)) & (sat < 0.09) & (lum > 0.38) & (dc <= 14)
    veg = ndi.maximum_filter(((cls >= 3) & (cls <= 5)).astype(np.uint8), size=3) > 0
    nua = (cls == 2) & ~veg & (dc > 12) & (lum < 0.33) & ~verde
    claro = (sat < 0.11) & (lum > 0.42) & ~verde
    rocha = ((claro & (dc > 8)) | (lum > 0.55) | (rel > 0.6) | nua) & ~terreiro

    def limpa(m, fecho):
        m = ndi.binary_closing(m, iterations=fecho)
        return ndi.binary_opening(m, iterations=1)

    def poligonos(m, area_min):
        g = chao.raster_para_poligonos(np.where(m, 0, -1), xs[0], ys[0], passo, ["x"], area_min=area_min, alisar=1.2)
        return g.get("x", shapely.Polygon())

    return poligonos(limpa(terreiro, 3), 30.0).buffer(1.0).buffer(-1.0), alisar(poligonos(limpa(rocha, 1), 6.0))


TERREIRO, ROCHA = _mascaras()
SERVICO = _linhas(("service",), 2.4).intersection(shapely.box(-20, -70, 31.5, 10))
TERREIRO = shapely.union_all([TERREIRO, ZONA_T.intersection(SERVICO.buffer(0.0))]).difference(IGREJA.buffer(0.3))
ESTRADA = _linhas(("residential", "tertiary", "unclassified", "secondary"), 2.6)
TRILHOS = _linhas(("path", "track"), 0.7).difference(ZONA_T)

CORRECOES = [
    ("rocha", ROCHA, "granito nu do monte: lajes claras do ortofotomapa, cristas do relevo e solo nu e inclinado da "
                     "encosta nascente (foto de drone de nascente)"),
    ("rocha", TERREIRO, "terreiro entre a torre e o santuário: lajeado e rocha nua cinzenta (fotos 02, 63–65; cor M07), "
                        "com o caminho de serviço que sobe de sul"),
    ("terra", PATIO, "pátio do castelo: terra batida escura debaixo da azinheira (foto 27); o terraço por cima é relvado"),
    # volta 2 de 2026 (revisão 1, G19): o caminho de serviço é de calçada escura (cubos de granito com musgo) também
    # dentro do terreiro, a nascente do santuário e até ao alto (fotos 55 e 57; no ortofotomapa, a faixa com as
    # guias brancas a x ≈ 24–30): na volta 1 só era calçada fora do terreiro e dentro lia-se como a rocha clara
    ("calcada", SERVICO, "caminho de serviço que sobe de sul a nascente do santuário: calçada escura (fotos 55, 57)"),
    ("asfalto", ESTRADA, "estrada de acesso (OSM, terciária)"),
    ("terra", TRILHOS, "carreiros de terra batida (OSM) fora do terreiro"),
]


def main():
    cl, _ = chao.proposta(AQUI, claro=(0.62, 0.10), casa_folga=2.0, sombra=0.22, area_min=6.0, alisar=1.5)
    cl = {k: alisar(g) for k, g in cl.items()}
    cl = chao.aplicar(cl, CORRECOES, DISCO.buffer(1.5))
    chao.gravar(AQUI / "dados" / "chao.json", cl, {"fonte": "cor do ortofotomapa DGT 2021 + classes e MDT do LiDAR "
                                                            "2025 + correções à mão",
                                                    "correcoes": [c[2] for c in CORRECOES]})
    for n, g in cl.items():
        print(f"{n:8s} {g.area:9.0f} m²  {len(shapely.get_parts(g)):4d} polígonos")


if __name__ == "__main__":
    main()
