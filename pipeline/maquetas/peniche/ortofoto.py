"""Fortaleza de Peniche: Ortofotomapa 2025 da DGT (25 cm, serviço WMS Ortos2025-RGB, CC BY 4.0) recortado à caixa do
LiDAR -> dados/orto2025.jpg (norte em cima, 25 cm por píxel, x de -270 a 270 e y de -215 a 215).

Serve para decidir onde há laje calcária, erva e terra (chao.py), onde o mar é baixio (terreno.py) e para o desenho largo
do solo natural (acabamento.py). Nunca entra como textura crua.

    python pipeline/maquetas/peniche/ortofoto.py ORTO2025.png      # recorte de 600 x 600 m centrado na origem, 4 px/m
"""
import sys
from pathlib import Path

from PIL import Image

AQUI = Path(__file__).resolve().parent

if __name__ == "__main__":
    im = Image.open(sys.argv[1]).convert("RGB")
    c, k = im.width / 2, 4
    im.crop((int(c - 270 * k), int(c - 215 * k), int(c + 270 * k), int(c + 215 * k))).save(AQUI / "dados" / "orto2025.jpg", quality=90)
