"""Fortaleza de Valença: ortofoto de 2025 da DGT (Ortos2025-RGB, 25 cm, CC BY 4.0) no quadro da grelha nova,
x e y de -470 a 470 no referencial da maqueta, 4 px/m, norte em cima -> dados/orto2025.jpg.

O referencial da maqueta é linear em longitude e latitude (KX, KY), por isso pede-se ao WMS a caixa em EPSG:4326 e a
imagem já vem no sítio, sem reamostrar. Píxel (col, lin) -> x = col/4 - 470; y = 470 - lin/4.
Serve para traçar as classes do chão e para a cor do solo natural, limpa (pecas/natural.py); nunca entra drapeada.

    python pipeline/maquetas/valenca/ortofoto.py
"""
import io
import math
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

AQUI = Path(__file__).resolve().parent
LAT0, LON0 = 42.030224, -8.645232
KX, KY = 111320 * math.cos(math.radians(LAT0)), 110574
CENTRO = (-40.0, 10.0)
MEIO, PXM = 470.0, 4
URL = "https://cartografia.dgterritorio.gov.pt/wms/ortos2025?"


def main():
    lon = [LON0 + (CENTRO[0] + s * MEIO) / KX for s in (-1, 1)]
    lat = [LAT0 + (CENTRO[1] + s * MEIO) / KY for s in (-1, 1)]
    n = int(2 * MEIO * PXM)
    q = dict(SERVICE="WMS", VERSION="1.3.0", REQUEST="GetMap", LAYERS="Ortos2025-RGB", STYLES="", CRS="EPSG:4326",
             BBOX=f"{lat[0]:.8f},{lon[0]:.8f},{lat[1]:.8f},{lon[1]:.8f}", WIDTH=n, HEIGHT=n, FORMAT="image/png")
    b = urllib.request.urlopen(URL + urllib.parse.urlencode(q), timeout=300).read()
    im = Image.open(io.BytesIO(b)).convert("RGB")
    im.save(AQUI / "dados" / "orto2025.jpg", quality=86)
    print(im.size, (AQUI / "dados" / "orto2025.jpg").stat().st_size)


if __name__ == "__main__":
    main()
