"""Castelo de Guimarães: descarrega o Ortofotomapa 2025 da DGT (25 cm, WMS Ortos2025-RGB) e grava dados/orto.jpg na
grelha da maqueta (±MEIO m à volta do CENTRO, norte em cima, 25 cm por píxel), reamostrado ponto a ponto pela mesma
conversão do lidar.py (graus → PT-TM06). Até 15 dez. 2026 a ortofoto tinha 50 cm por píxel; o solo à maneira do
castillos.site (kit/solo.py solo_orto) precisa dos 25 cm.

    python pipeline/maquetas/guimaraes/ortofoto.py

Serviço: https://cartografia.dgterritorio.gov.pt/wms/ortos2025, camada Ortos2025-RGB (DGT, CC BY 4.0).
"""
import io
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Transformer
from scipy import ndimage as ndi

AQUI = Path(__file__).resolve().parent
CFG = json.loads((AQUI.parents[2] / "src" / "data" / "maquetas" / "guimaraes.json").read_text())
LAT0, LON0 = CFG["origem"]["lat"], CFG["origem"]["lon"]
KX = 111320 * math.cos(math.radians(LAT0))
KY = 110574
CENTRO = np.array([-40.0, -90.0])  # igual ao lidar.py e ao construir.py
MEIO = 175.0
PASSO = 0.25
URL = "https://cartografia.dgterritorio.gov.pt/wms/ortos2025"


def wms(w, s, e, n, nx, ny):
    q = (f"{URL}?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS=Ortos2025-RGB&STYLES=&CRS=EPSG:3763"
         f"&BBOX={w},{s},{e},{n}&WIDTH={nx}&HEIGHT={ny}&FORMAT=image/png")
    for tent in range(5):
        try:
            with urllib.request.urlopen(q, timeout=180) as r:
                return np.asarray(Image.open(io.BytesIO(r.read())).convert("RGB"), np.float32)
        except Exception as ex:  # noqa: BLE001
            print("falhou", ex)
            time.sleep(2 ** tent)
    raise RuntimeError("o WMS da DGT não respondeu")


def main():
    tf = Transformer.from_crs(4326, 3763, always_xy=True)
    k = int(round(2 * MEIO / PASSO))
    xs = -MEIO + PASSO * (np.arange(k) + 0.5)
    X, Y = np.meshgrid(xs, xs[::-1])  # linha 0 = norte
    ex, ny = tf.transform(LON0 + (X + CENTRO[0]) / KX, LAT0 + (Y + CENTRO[1]) / KY)
    w, e, s, n = ex.min() - 3, ex.max() + 3, ny.min() - 3, ny.max() + 3
    nx_, ny_ = int(round((e - w) / PASSO)), int(round((n - s) / PASSO))
    im = wms(w, s, e, n, nx_, ny_)
    # píxel (linha, coluna) da imagem do WMS de cada ponto da grelha da maqueta
    lin = (n - ny) / PASSO - 0.5
    col = (ex - w) / PASSO - 0.5
    out = np.stack([ndi.map_coordinates(im[..., c], [lin, col], order=1, mode="nearest") for c in range(3)], -1)
    Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(AQUI / "dados" / "orto.jpg", quality=92)
    print("dados/orto.jpg", out.shape)


if __name__ == "__main__":
    main()
