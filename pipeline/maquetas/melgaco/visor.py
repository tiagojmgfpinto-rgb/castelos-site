"""Castelo de Melgaço: atualiza src/data/maquetas/melgaco.json (dados do visor) com as âncoras das placas e os pontos
de vista que o construir.py grava em dados/medidas.json. Os textos escrevem-se à mão no próprio JSON.

    python pipeline/maquetas/melgaco/visor.py
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[3]
M = json.loads((R / "pipeline/maquetas/melgaco/dados/medidas.json").read_text())
F = R / "src/data/maquetas/melgaco.json"
d = json.loads(F.read_text())
for e in d["elementos"]:
    if e["id"] in M["ancoras"]:
        e["ancora"] = M["ancoras"][e["id"]]
    if e["id"] in M["olhar"]:
        e["olhar"] = M["olhar"][e["id"]]
F.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n")
print("ok")
