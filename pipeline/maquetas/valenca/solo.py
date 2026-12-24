"""Fortaleza de Valença: cor do solo natural, limpa, para a textura única do chão natural -> dados/solo.jpg
(x e y de -470 a 470, 2 px/m, norte em cima; píxel (col, lin) -> x = col/2 - 470; y = 470 - lin/2).

Não é a ortofoto drapeada, é a mesma receita de Almeida e Peniche (pecas/natural.py) feita à parte, para o construir.py
só ter de juntar o grão de perto:
1. da ortofoto de abril de 2025 (DGT) tira-se tudo o que não é solo: as sombras (lançadas no MDS com o sol da fotografia,
   azimute 122° e altura 37°, achados por correlação), as copas, as casas, os pavimentos do chao.json, as faces das
   escarpas, os carros e a zona do estaleiro de 2025; os buracos enchem-se com o solo vizinho, da escala fina à larga;
2. do que fica usa-se só o lugar relativo (mais verde / mais seco, mais claro / mais escuro) para escolher um tom na paleta
   de cada classe, medida nos drones de Vitor Oliveira (20 ago. 2024): palha-castanha com verde-oliva nos terraplenos,
   parapeitos e esplanadas; verde nos fundos dos fossos; verde de prado nos campos de fora, a poente e a nordeste.

    python pipeline/maquetas/valenca/solo.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))
from kit import chao  # noqa: E402

PX, MEIO = 2, 470.0
N = int(2 * MEIO * PX)
SOL = (122.0, 37.0)
# tom por classe, do sítio mais seco (0) ao mais verde (1); medianas de retângulos dos drones (preparacao.md)
PAL = {
    "erva": [(0.0, "#a5926d"), (0.3, "#978663"), (0.6, "#877d55"), (0.85, "#71723f"), (1.0, "#5f6735")],
    "relva": [(0.0, "#87885a"), (0.5, "#6f7d42"), (1.0, "#5c6a30")],
    "mato": [(0.0, "#927d61"), (0.5, "#776b4c"), (1.0, "#5f5a3c")],
    "terra": [(0.0, "#b3a084"), (1.0, "#9c8b68")],
    "campo": [(0.0, "#a09468"), (0.5, "#858a57"), (1.0, "#6d7a45")],
}
# prados e hortas para lá da ecopista e da linha do Minho: verdes em agosto (drones NNO e SSE)
CAMPO = shapely.union_all([
    shapely.Polygon([(-470, 470), (-60, 424), (-114, 355), (-133, 295), (-144, 250), (-137, 212), (-97, 142), (-79, 90), (-120, 22),
                     (-139, -57), (-141, -127), (-182, -172), (-247, -212), (-291, -322), (-470, -322)]),
    shapely.Polygon([(100, 470), (136, 432), (225, 347), (317, 278), (470, 200), (470, 470)]),
    shapely.Polygon([(320, 265), (470, 200), (470, 110), (400, 106), (345, 57), (318, 140)])])
PRACA = shapely.union_all([shapely.Polygon(e) for e in (
    [(-85, 272), (-45, 300), (14, 390), (55, 340), (120, 265), (182, 240), (175, 172), (150, 165), (155, 82), (185, 82), (225, 28), (196, -6),
     (170, 0), (115, -70), (145, -85), (134, -134), (100, -100), (76, -78), (40, -80), (-6, -78), (20, -20), (8, 75), (-18, 78), (-42, 120), (-20, 175)],
    [(-30, -100), (62, -100), (128, -150), (104, -200), (78, -200), (66, -285), (85, -295), (92, -343), (40, -338), (34, -318), (-40, -330), (-42, -355),
     (-84, -378), (-95, -330), (-70, -310), (-112, -252), (-138, -258), (-172, -224), (-122, -202), (-102, -215), (-45, -165), (-55, -142)])]).buffer(0)
OBRA = shapely.Polygon([(-262, -215), (-190, -190), (-110, -150), (-50, -70), (0, -78), (5, -98), (-3, -150), (-40, -165), (-105, -215),
                        (-165, -225), (-190, -255), (-235, -365), (-285, -325), (-240, -345), (-205, -270), (-215, -225)])


def lin(c):
    return np.asarray(c, np.float32) ** 2.2


def hexa(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def mascara(g):
    im = Image.new("L", (N, N), 0)
    d = ImageDraw.Draw(im)
    for p in shapely.get_parts(g):
        if p.geom_type != "Polygon":
            continue
        for a, v in [(p.exterior, 255)] + [(r, 0) for r in p.interiors]:
            c = np.asarray(a.coords)
            d.polygon([tuple(q) for q in np.column_stack([(c[:, 0] + MEIO) * PX, (MEIO - c[:, 1]) * PX])], fill=v)
    return np.asarray(im) > 127


def sombras(mds, mdt):
    """Sombra lançada: há um ponto do MDS, na direção do sol, acima da reta que sai do chão."""
    dx, dy, t = np.sin(np.radians(SOL[0])), np.cos(np.radians(SOL[0])), np.tan(np.radians(SOL[1]))
    m = np.zeros(mds.shape, bool)
    for d in np.arange(1.0, 50.0, 1.0):
        i, j = int(round(-dy * d * PX)), int(round(dx * d * PX))         # linhas para sul, colunas para este
        q = np.full_like(mds, -99.0)
        a = mds[max(i, 0):N + min(i, 0), max(j, 0):N + min(j, 0)]
        q[max(-i, 0):N + min(-i, 0), max(-j, 0):N + min(-j, 0)] = a
        m |= q > mdt + t * d + 0.2
    return m


def main():
    L = np.load(AQUI / "dados" / "lidar.npz")
    mdt, mds, cls = [L[k][:-1, :-1][::-1] for k in ("mdt", "mds", "classe")]   # 0,5 m = 2 px/m, norte em cima
    mdt, mds = mdt / 100.0, mds / 100.0
    A = lin(np.asarray(Image.open(AQUI / "dados" / "orto2025.jpg").convert("RGB").resize((N, N), Image.BOX), np.float32) / 255)
    C = chao.ler(AQUI / "dados" / "chao.json")
    esc = shapely.union_all([shapely.LineString(e["linha"]).buffer(3.0) for e in json.loads((AQUI / "dados" / "escarpas.json").read_text())])
    natural = {k: mascara(C[k]) for k in ("erva", "relva", "mato", "terra")}
    pav = mascara(shapely.union_all([g for k, g in C.items() if k not in natural]).buffer(1.5))
    alt = mds - mdt
    copa = ndi.binary_dilation((cls >= 3) & (cls <= 5) & (alt > 0.8), iterations=3)
    casa = ndi.binary_dilation((cls == 6) & (alt > 1.0), iterations=5)
    sombra = ndi.binary_dilation(sombras(mds, mdt), iterations=2)
    lum = A @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    mau = pav | copa | casa | sombra | mascara(esc) | mascara(OBRA)
    med = np.median(lum[~mau])
    mau |= ndi.binary_dilation((lum < 0.45 * med) | (lum > 4.0 * med), iterations=2)
    bom = ~mau
    print(f"  solo à vista: {bom.mean():.0%} do quadro; sombra {sombra.mean():.0%}, copas {copa.mean():.0%}, pavimentos {pav.mean():.0%}")
    verde = ndi.gaussian_filter(A[..., 1], 1) / np.maximum(ndi.gaussian_filter(A[..., 0], 1), 1e-4)
    campos = []
    for v in (verde, lum):
        out, falta = np.zeros((N, N), np.float32), np.ones((N, N), bool)
        for s in (0.7, 2.0, 6.0, 18.0, 50.0, 120.0):
            p = ndi.gaussian_filter(bom.astype(np.float32), s)
            k = falta & (p > (0.35 if s < 10 else 0.04))
            out[k] = (ndi.gaussian_filter(np.where(bom, v, 0).astype(np.float32), s) / np.maximum(p, 1e-5))[k]
            falta &= ~k
        liso = ndi.gaussian_filter(out, 5)
        w = np.clip(ndi.gaussian_filter((~bom).astype(np.float32), 2.5) * 1.2, 0, 1)
        campos.append(out * (1 - w) + liso * w)
    verde, luz = campos

    def posto(v, m):
        """0-1 pelo lugar na distribuição da classe: a dominante azul da ortofoto não conta."""
        q = np.quantile(v[m & bom], np.linspace(0.02, 0.98, 41)) if (m & bom).sum() > 500 else np.linspace(v.min(), v.max(), 41)
        return np.interp(v, np.maximum.accumulate(q + np.arange(41) * 1e-9), np.linspace(0, 1, 41))
    campo = mascara(CAMPO)
    praca = mascara(PRACA)
    can = json.loads((AQUI / "dados" / "canhoneiras.json").read_text())
    verdes = mascara(shapely.union_all([shapely.MultiPoint([(c["x"], c["y"]) for c in can if c["obra"] == o]).convex_hull.buffer(4) for o in ("Baluarte de Santa Bárbara", "Baluarte de São Jerónimo")]))
    grupos = {"erva": natural["erva"] & ~campo, "campo": natural["erva"] & campo, "relva": natural["relva"], "mato": natural["mato"],
              "terra": natural["terra"]}
    # onde não é chão natural fica o tom da classe natural mais próxima, para as bermas não terem costura
    rot = np.full((N, N), -1)
    for i, m in enumerate(grupos.values()):
        rot[m] = i
    _, (a, b) = ndi.distance_transform_edt(rot < 0, return_indices=True)
    rot = rot[a, b]
    im = np.zeros((N, N, 3), np.float32)
    for i, (k, m) in enumerate(grupos.items()):
        t = np.clip(0.75 * posto(verde, m) + 0.25 * (1 - posto(luz, m)), 0, 1)
        t = ndi.gaussian_filter(t, 1.2)
        if k == "erva":                                                   # nos terraplenos e parapeitos o drone mostra mais verde-oliva
            t = np.clip(0.10 + 0.75 * t + 0.28 * np.clip(ndi.gaussian_filter(praca.astype(np.float32), 2), 0, 1), 0, 1)
            # os dois baluartes da Coroada estão mais verdes, em manchas largas e suaves (V07 perto 2)
            v2 = ndi.gaussian_filter(np.random.default_rng(5).random((N, N)).astype(np.float32), 9)
            v2 = np.clip((v2 - v2.mean()) / v2.std() * 0.16 + 0.22, 0, 0.5)
            t = np.clip(t + v2 * ndi.gaussian_filter(verdes.astype(np.float32), 5), 0, 1)
        px = [p[0] for p in PAL[k]]
        cor = np.stack([np.interp(t, px, [lin(hexa(p[1]))[c] for p in PAL[k]]) for c in range(3)], -1)
        cor *= (0.88 + 0.24 * posto(luz, m))[..., None]
        w = ndi.gaussian_filter((rot == i).astype(np.float32), 0.8)[..., None]
        im += cor * w
    saida = (np.clip(im, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    Image.fromarray(saida).save(AQUI / "dados" / "solo.jpg", quality=88)
    print("  dados/solo.jpg", saida.shape, round((AQUI / "dados" / "solo.jpg").stat().st_size / 1e6, 2), "MB")
    for k, m in grupos.items():
        print(f"  {k:6s} mediana #" + "".join(f"{int(v):02x}" for v in np.median(saida[m], 0)))


if __name__ == "__main__":
    main()
