"""Castelo de Lindoso: descarrega o Ortofotomapa 2025 da DGT (25 cm, serviço WMS Ortos2025-RGB) na caixa da
grelha do LiDAR (dados/lidar.npz alargado por lidar_alargar.py: centros de -160 a 80 e de -176 a 70, células de
0,5 m, por isso os bordos ficam a ±0,25 m) e grava-o em dados/orto.jpg (norte em cima, 25 cm por píxel): o solo natural à maneira do castillos.site
(kit/solo.py solo_orto) lê-o com o enquadramento da grelha. Até à 0.10 (17 dez. 2026) era o de 2021.

    python pipeline/maquetas/lindoso/ortofoto.py

Serviço: https://cartografia.dgterritorio.gov.pt/wms/ortos2025, camada Ortos2025-RGB (DGT, CC BY 4.0).
"""
import io
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
import sys

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
from comum import E0, N0  # noqa: E402

_L = np.load(AQUI / "dados" / "lidar.npz")
X0, Y0 = float(_L["x0"]), float(_L["y0"])
X1, Y1 = X0 + 0.5 * (_L["mdt"].shape[1] - 1), Y0 + 0.5 * (_L["mdt"].shape[0] - 1)

PASSO = 0.25
URL = "https://cartografia.dgterritorio.gov.pt/wms/ortos2025"
MEIA_CELULA = 0.25  # a grelha do LiDAR tem células de 0,5 m centradas em X0..X1, Y0..Y1


def main():
    m = MEIA_CELULA
    w, s, e, n = E0 + X0 - m, N0 + Y0 - m, E0 + X1 + m, N0 + Y1 + m
    nx, ny = int(round((X1 - X0 + 2 * m) / PASSO)), int(round((Y1 - Y0 + 2 * m) / PASSO))
    q = (f"{URL}?SERVICE=WMS&VERSION=1.3.0&REQUEST=GetMap&LAYERS=Ortos2025-RGB&STYLES=&CRS=EPSG:3763"
         f"&BBOX={w},{s},{e},{n}&WIDTH={nx}&HEIGHT={ny}&FORMAT=image/png")
    for tent in range(5):
        try:
            with urllib.request.urlopen(q, timeout=180) as r:
                im = Image.open(io.BytesIO(r.read())).convert("RGB")
            break
        except Exception as ex:  # noqa: BLE001
            print("falhou", ex)
            time.sleep(2 ** tent)
    else:
        raise RuntimeError("o WMS da DGT não respondeu")
    im.save(AQUI / "dados" / "orto.jpg", quality=90)
    print("dados/orto.jpg", np.asarray(im).shape)


if __name__ == "__main__":
    main()
