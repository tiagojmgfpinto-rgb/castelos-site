"""Castelo de Montalegre, 1.0: maqueta à escala 1:1 em peças (pecas/). A 0.8 num só ficheiro está no git.

Uso: python construir.py [--rapido]   (--rapido grava só saida/montalegre-bruto.glb, sem Draco nem public/)
"""
import json
import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI.parents[1])]

from pecas import base as B  # noqa: E402
from pecas import materiais  # noqa: E402

RAPIDO = "--rapido" in sys.argv
FINAL = B.RAIZ / "public" / "maquetas" / "montalegre" / "montalegre.glb"


def ancoras():
    from pecas import menagem, torre_comum as T
    from kit.geometria import unit
    np = B.np
    a = lambda x, y, z: [round(float(x), 2), round(float(z), 2), round(float(-y), 2)]  # noqa: E731
    tm = menagem.T
    fs = tm.faces()
    f = fs["-v"][0]
    t = {k: T.Torre(k).c for k in ("se", "s", "so")}
    B.MEDIDAS["ancoras"] = {
        "torre": a(0, 0, 1041.2), "coroamento": a(*tm.W(tm.mu + 0.6, -tm.mv - 0.6), 1039.4), "balcoes": a(*f.xy(0, 1.4), 1035.0),
        "porta_torre": a(*f.xy(-0.3, 2.6), menagem.Z_PLAT + 2.4), "escada_torre": a(*f.xy(4, 1.6), menagem.Z_PLAT - 1.0),
        "torre_se": a(*t["se"], 1031.2), "torre_s": a(*t["s"], 1027.6), "torre_so": a(*t["so"], 1025.0), "cerca": a(*B.PL.fora(75, -1), 1018.2),
        "corredor": a(-15.8, -8.2, 1017.6), "passadico": a(-18.0, 28.0, B.cota(-18, 28) + 1.4), "cisterna": a(-9.4, -27.9, 1012.3),
        "ruinas": a(-20.0, 11.0, 1012.6), "barbaca": a(16.8, -15.0, 1015.9), "patio": a(-4.0, -20.0, 1013.5)}
    _ = unit, np


def main():
    t0 = time.time()
    B.abrir_cena()
    materiais.criar()
    from pecas import barbaca, cerca, corten, envolvente, menagem, norte, patio, terreno, torres, vegetacao
    for p in (menagem, torres, cerca, corten, barbaca, norte, patio, terreno, envolvente, vegetacao):   # o terreno usa a soleira da poterna
        p.construir()
        print(p.__name__, round(time.time() - t0, 1), "s", flush=True)
    ancoras()
    from kit.fotos import fontes_fotos
    B.MEDIDAS["texturas_foto"] = fontes_fotos()
    (AQUI / "dados" / "medidas.json").write_text(json.dumps(B.MEDIDAS, ensure_ascii=False, indent=1))
    saida = AQUI / "saida"
    saida.mkdir(exist_ok=True)
    glb = saida / "montalegre-bruto.glb"
    bpy = B.bpy
    props = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
    op = dict(filepath=str(glb), export_format="GLB", export_extras=True, export_yup=True, export_apply=True, export_image_format="AUTO",
              export_vertex_color="ACTIVE", export_active_vertex_color_when_no_material=True)
    bpy.ops.export_scene.gltf(**{k: v for k, v in op.items() if k in props})
    tri = sum(len(p.vertices) - 2 for o in bpy.data.objects if o.type == "MESH" for p in o.data.polygons)
    print("GLB bruto", round(glb.stat().st_size / 1e6, 2), "MB,", tri, "triângulos")
    if RAPIDO:
        return
    subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "draco", str(glb), str(FINAL), "--quantize-position", "16", "--quantization-volume", "scene", "--quantize-texcoord", "14"], check=True)
    subprocess.run([sys.executable, str(AQUI.parents[1] / "kit" / "webp.py"), str(FINAL)], check=True)
    print("GLB Draco", FINAL, round(FINAL.stat().st_size / 1e3), "kB")


main()
