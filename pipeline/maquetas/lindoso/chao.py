"""Classes do chão da maqueta de Lindoso -> dados/chao.json (método "metro a metro", com o solo natural à maneira
do castillos.site; volta 1 do sistema, 17 dez. 2026).

Base redonda (G20): disco de raio RAIO à volta de CENTRO, do castelo aos espigueiros e ao largo do cruzeiro.

- Solo natural (erva e mato: o monte à volta do castelo e a eira): sai da ortofoto DGT 2025 limpa (construir.py,
  solo_orto tingido para junho, G21); aqui só se separa do resto. Mato = debaixo das copas do LiDAR.
- Peças nítidas por cima (correções à mão, vistas na ortofoto 2025 a 25 cm com a grelha da cena e nas fotografias de
  drone de junho de 2023, 018 e 024):
  - asfalto: a estrada a NO (OSM "primary", com a linha central branca na ortofoto) e a estrada de acesso a SE (OSM,
    de (17, −50) a (30, −150)), como diz a G20 (terreno/LEIAME.md);
  - "betao" (caminho cinzento claro, betuminoso): o caminho largo a N e NO do castelo e os outros caminhos de serviço
    a norte da eira (OSM, ortofoto: faixa cinzenta clara);
  - calçada: o largo do cruzeiro (cubos de granito, ortofoto e foto 018) e as ruas em curva a S e SO da eira;
  - lajeado: a laje retangular comprida no meio da eira (ortofoto: retângulo cinzento de c. 4 × 21 m, foto 018);
  - saibro: dentro da eira, os píxeis claros e sem verde da ortofoto (miolo claro em x −50..−20, y −80..−110) e o
    carreiro claro que a atravessa (OSM "footway");
  - rocha: as lajes de granito à vista da eira e da encosta, só onde a ortofoto as mostra (cinzentas, pouco
    saturadas, nem claras de saibro nem escuras de sombra, ≥ 6 m²; ponto de controlo da volta 1, item 5);
  - dentro do castelo (pátio e lices, nunca a ortofoto: G20): relva rala (M07), terra clara onde a ortofoto do pátio
    é clara e sem verde (G12); os afloramentos e as lajes do pátio são peças do construir.py (volta 2).

    python pipeline/maquetas/lindoso/chao.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import shapely
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))
sys.path.insert(0, str(AQUI))
from kit import chao  # noqa: E402
from comum import ALA_OESTE, ALA_SUL, CORREDOR  # noqa: E402

CENTRO = (-42.0, -58.0)
RAIO = 112.0
DISCO = shapely.Point(CENTRO).buffer(RAIO, quad_segs=90)

F = json.loads((AQUI / "dados" / "fontes.json").read_text())
MUR = json.loads((AQUI / "dados" / "muralhas.json").read_text())
LID = np.load(AQUI / "dados" / "lidar.npz")
XS, YS, PASSO = chao.grelha(LID)
X, Y = np.meshgrid(XS, YS)
MDT = LID["mdt"] / 100.0
O = chao._orto(AQUI, len(XS), len(YS))           # ortofoto 2025 à resolução do LiDAR, linha 0 = sul
LUM = O.mean(2)
SAT = O.max(2) - O.min(2)
VERDE = O[..., 1] - (O[..., 0] + O[..., 2]) / 2
H = (LID["mds"] - LID["mdt"]) / 100.0
CLS = LID["classe"]
COPA = (CLS >= 3) & (CLS <= 5) & (H > 1.2)


def mascara_pol(m, area_min=2.0, alisar=0.4, simplificar=0.25):
    rot = np.where(m, 0, -1)
    g = chao.raster_para_poligonos(rot, XS[0], YS[0], PASSO, ["a"], area_min=area_min, simplificar=simplificar,
                                   alisar=alisar)
    return g.get("a", shapely.Polygon())


def linhas(pred):
    out = []
    for f in F["caminhos"]:
        g = f["geometria"]
        if g["type"] != "LineString":
            continue
        L = shapely.LineString(g["coordinates"])
        if pred(f, L):
            out.append(L)
    return out


# o castelo: tudo o que os muros cercam (cerca medieval, lices e terraplenos dos baluartes)
_muros = shapely.union_all([shapely.Polygon(r["aneis"][0]["contorno"]).buffer(0) for r in MUR])
_c = max(shapely.get_parts(_muros.buffer(2.5).buffer(-1.5)), key=lambda p: p.area)
CASTELO = shapely.Polygon(_c.exterior)
# o pátio, por dentro da cerca medieval (o mesmo de construir.py)
PATIO = shapely.Polygon([(-12.8, 2.0), (-2.5, 9.0), (13.5, 7.5), (17.5, -6.0), (14.0, -19.5), (8.0, -25.5), (-6.5, -28.0),
                         (-12.5, -10.0)])
MUSEU = shapely.union_all([shapely.Polygon(p) for p in (ALA_OESTE, ALA_SUL, CORREDOR)])
# a eira dos espigueiros (ortofoto 2025: o chão claro com os espigueiros, entre as casas a O, a rua a S e o castelo)
EIRA = chao.poligono([(-78, -58), (-62, -48), (-40, -50), (-22, -55), (-5, -60), (5, -72), (8, -92), (20, -100),
                      (18, -112), (-5, -112), (-25, -108), (-45, -114), (-62, -106), (-75, -96), (-82, -80)])
# a laje comprida no meio da eira (ortofoto: retângulo cinzento orientado NNO-SSE, c. 4 × 21 m)
LAJE_EIRA = chao.poligono([(-37.6, -73.0), (-33.6, -71.0), (-26.4, -89.6), (-30.4, -91.6)])
# encosta a S e SE do castelo, até à eira e à estrada a nascente
ENCOSTA_S = chao.poligono([(-40, -32), (10, -38), (35, -45), (40, -60), (22, -75), (10, -95), (-5, -62), (-40, -50)])
# largo do cruzeiro (cubos de granito claros; cruzeiro em (12,5, −117,6)) e o largo de lajes a SO dele
LARGO = chao.poligono([(-4, -101), (8, -102.5), (21, -103), (22.5, -112), (21.5, -132), (19, -140), (9, -150), (-10, -150),
                       (-10, -138), (0, -128), (4, -121), (-2, -112)])


TERRA_PATIO = []


def terra_irregular(m, semente=88):
    """Manchas de terra do pátio com contorno de pedra e erva pisada: o polígono em píxeis do LiDAR (sem alisar),
    com cada vértice do contorno (de 0,25 em 0,25 m) deslocado ao acaso até 0,3 m e recortado ao pátio."""
    g = mascara_pol(m, area_min=1.0, alisar=0.0, simplificar=0.05)
    rr = np.random.default_rng(semente)
    out = []
    for p in shapely.get_parts(g):
        c = np.array(shapely.segmentize(p.exterior, 0.25).coords)[:-1]
        n = len(c)
        if n < 4:
            continue
        # ruído suave ao longo do contorno (média móvel de 3), para fora e para dentro
        r_ = rr.uniform(-0.3, 0.3, n)
        r_ = (np.roll(r_, 1) + r_ + np.roll(r_, -1)) / 3
        ctr = np.array(p.centroid.coords[0])
        d = c - ctr
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        q = shapely.Polygon(c + d * r_[:, None]).buffer(0)
        if q.area > 0.8:
            out.append(q)
    return shapely.union_all(out).intersection(PATIO.difference(MUSEU.buffer(0.3))) if out else shapely.Polygon()


def proposta():
    nomes = ["erva", "mato", "saibro", "rocha", "relva", "terra"]
    ix = {n: i for i, n in enumerate(nomes)}
    rot = np.full(LUM.shape, ix["erva"])
    rot[COPA] = ix["mato"]
    dentro_eira = shapely.contains_xy(EIRA, X, Y)
    # saibro: claro e sem verde, dentro da eira
    # volta 2 (lista 7, G21): saibro só na eira dos espigueiros (y < −62), não no chão claro junto às casas a NO
    sai = dentro_eira & (Y < -62.0) & (LUM > 0.68) & (SAT > 0.08) & (VERDE < 0.012) & ~COPA
    sai = ndi.binary_opening(ndi.binary_closing(sai, iterations=1), iterations=2)
    rot[sai] = ix["saibro"]
    # rocha à vista: cinzenta (pouco saturada: as lajes da eira têm sat < 0,06 e lum 0,5–0,75; o saibro sat > 0,1), na eira e na encosta à volta
    # do castelo, sem copas nem casas
    # (só na eira e na encosta a S e SE do castelo, entre a cerca e a eira, onde as fotos 018 e 024 mostram
    # penedos; a N e a E os cinzentos da ortofoto são caminhos, quintais e sombras)
    perto = shapely.contains_xy(EIRA.union(ENCOSTA_S), X, Y)
    roc = perto & (SAT < 0.065) & (LUM > 0.46) & (LUM < 0.80) & ~COPA & ~(CLS == 6) & (VERDE < 0.02)
    roc = ndi.binary_opening(ndi.binary_closing(roc, iterations=1), iterations=2)
    lab, k = ndi.label(roc)
    if k:
        tam = ndi.sum(roc, lab, range(1, k + 1)) * PASSO * PASSO
        roc = np.isin(lab, 1 + np.where(tam >= 6.0)[0])
    rot[roc] = ix["rocha"]
    # castelo (pátio, lices, terraplenos): relva rala, terra clara no pátio, rocha onde o MDT tem relevo local
    no_cast = shapely.contains_xy(CASTELO, X, Y)
    rot[no_cast] = ix["relva"]
    no_patio = shapely.contains_xy(PATIO.difference(MUSEU.buffer(0.3)), X, Y)
    ter = no_patio & (LUM > 0.55) & (VERDE < 0.0)
    ter = ndi.binary_opening(ter, iterations=1)
    # volta 2 (lista 6, G12): a terra clara do pátio já não passa pelo alisamento geral (dava manchas elípticas
    # lisas); vai em correcoes() com contorno irregular (terra_irregular)
    TERRA_PATIO.append(ter)
    rel = ndi.gaussian_filter(MDT - ndi.gaussian_filter(MDT, 3.0), 0.7)
    rp = no_patio & ((rel > 0.10) | ((SAT < 0.05) & (LUM > 0.5) & (LUM < 0.75)))  # relevo ou laje cinzenta
    rp = ndi.binary_opening(rp, iterations=1)
    # volta 2 (lista 6, G12): a rocha do pátio já não é classe do chão (manchas redondas e lisas); os afloramentos e
    # as lajes são peças (construir.py, pedras_patio), nos mesmos sítios
    del rp
    rot = chao.maioria(rot, len(nomes), raio=1)
    classes = chao.raster_para_poligonos(rot, XS[0], YS[0], PASSO, nomes, area_min=3.0, simplificar=0.3, alisar=0.6)
    return classes


def correcoes():
    cor = []
    if TERRA_PATIO:
        cor.append(("terra", terra_irregular(TERRA_PATIO[0]), "terra clara do pátio, contorno irregular (volta 2, G12)"))
    # asfalto: estrada a NO (OSM primary) e a de acesso a SE
    no = linhas(lambda f, L: f["classe"] == "primary")
    cor.append(("asfalto", shapely.union_all([L.buffer(3.6, cap_style="flat") for L in no]),
                "estrada a NO (N304), c. 7 m, ortofoto 2025"))
    # a estrada que desce a nascente do castelo (x 60–70 a norte) e vem dar ao largo do cruzeiro
    se_zona = chao.poligono([(52, 70), (80, 70), (80, -160), (14, -160), (14, -100), (22, -70), (38, -40), (52, 0)])
    se = linhas(lambda f, L: f["classe"] in ("residential", "unclassified") and L.intersection(se_zona).length > 15)
    se = [L.intersection(se_zona) for L in se]
    cor.append(("asfalto", shapely.union_all([L.buffer(3.2) for L in se]).intersection(se_zona),
                "estrada a E e de acesso a SE até ao largo (G20, terreno/LEIAME.md), faixa de c. 6,5 m na ortofoto"))
    # caminho cinzento a N e NO do castelo e os caminhos de serviço a norte da eira
    zn = shapely.box(-130, -60, 80, 70).difference(se_zona)
    cam = linhas(lambda f, L: f["classe"] in ("residential", "unclassified", "service", "track")
                 and L.intersection(zn).length > 5)
    g = shapely.union_all([L.buffer(2.3) for L in cam]).intersection(zn).difference(CASTELO.buffer(1.0))
    cor.append(("betao", g, "caminho cinzento claro (anel a N do castelo, caminho a NO e O): ortofoto 2025"))
    # calçada: ruas a S e SO da eira (OSM), largo do cruzeiro
    zs = shapely.box(-130, -160, 80, -95).difference(se_zona)
    ruas = linhas(lambda f, L: f["classe"] in ("residential", "unclassified", "service", "living_street", "pedestrian")
                  and L.intersection(zs).length > 5)
    g = shapely.union_all([L.buffer(2.6) for L in ruas]).intersection(zs)
    cor.append(("calcada", g, "ruas de cubos de granito a S e SO da eira (foto 018)"))
    cor.append(("calcada", LARGO.difference(shapely.union_all([L.buffer(3.2) for L in se])),
                "largo do cruzeiro, cubos de granito claros (ortofoto e foto 018)"))
    # carreiro claro da eira e a laje comprida
    fw = linhas(lambda f, L: f["classe"] in ("footway", "path") and L.intersects(EIRA))
    if fw:
        cor.append(("saibro", shapely.union_all([L.buffer(0.8) for L in fw]).intersection(EIRA), "carreiro da eira"))
    cor.append(("lajeado", LAJE_EIRA, "laje retangular da eira (ortofoto 2025, foto 018; L12)"))
    return cor


def main():
    classes = proposta()
    classes = chao.aplicar(classes, correcoes(), DISCO)
    meta = {"centro": list(CENTRO), "raio": RAIO, "fonte": "ortofoto DGT 2025 (25 cm), LiDAR 2025, OSM"}
    chao.gravar(AQUI / "dados" / "chao.json", classes, meta)
    for n, g in classes.items():
        print(f"{n:8s} {g.area:9.1f} m²")


if __name__ == "__main__":
    main()
