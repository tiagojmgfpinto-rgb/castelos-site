"""Constrói a maqueta 3D da Fortaleza de Peniche (estado de julho de 2026) em Blender e exporta-a para
public/maquetas/peniche/peniche.glb (glTF binário com Draco).

    python pipeline/maquetas/peniche/construir.py                       # GLB completo
    python pipeline/maquetas/peniche/construir.py --pecas=torre,fortim  # só essas peças, em bruto, para ver depressa

As peças estão em pecas/ (um módulo por parte da fortaleza; ver LEIAME.md). O traçado marcado à mão está em
pecas/tracado.py, os materiais em pecas/materiais.py e o relevo em pecas/terreno.py. Dados: dados/lidar.npz (LiDAR 2024
da DGT), dados/chao.json (chao.py), dados/fontes.json (OSM) e dados/casas.json.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pecas import base  # noqa: E402  (o bpy entra primeiro, na base)
from pecas import materiais, terreno  # noqa: E402
from pecas import capela, fortim, muralhas, pavilhoes, ponte, vila  # noqa: E402
from pecas.base import AQUI, MEDIDAS, SAIDA, ancora, arred, bpy  # noqa: E402

PECAS = {  # pela ordem de construção
    "chao": lambda: terreno.construir_chao(ponte.buracos()),
    "mar": terreno.construir_mar,
    "rochedos": terreno.rochedos,
    "relvados": terreno.relvados,
    "muralhas": muralhas.construir,
    "ponte": ponte.construir,
    "fortim": fortim.construir,
    "pavilhoes": pavilhoes.construir,
    "torre": pavilhoes.torre,
    "capela": capela.construir,
    "vila": vila.construir,
    "vegetacao": vila.vegetacao,
}


def exportar(glb):
    """GLB em bruto (o que o técnico lê), com as cores por vértice."""
    props = bpy.ops.export_scene.gltf.get_rna_type().properties.keys()
    op = dict(filepath=str(glb), export_format="GLB", export_extras=True, export_yup=True, export_apply=True,
              export_image_format="JPEG", export_jpeg_quality=82, export_vertex_color="ACTIVE",
              export_active_vertex_color_when_no_material=True)
    bpy.ops.export_scene.gltf(**{k: v for k, v in op.items() if k in props})
    print("GLB:", glb, round(glb.stat().st_size / 1e6, 2), "MB")


def ancoras():
    """Pontos das placas do visor."""
    from pecas.terreno import FORTIM, PONTE, TUNEL
    c, meio = FORTIM["c"], (PONTE["a"] + PONTE["b"]) / 2
    porta = PONTE["a"] + ponte.N_PORTA * 1.0
    return {"fortim": ancora(c[0], -59.0, 27.5), "ponte": ancora(*meio, PONTE["deck"] + 6), "porta": ancora(*porta, 25.5),
            "prisao": ancora(5.0, 45.0, 34.0), "torre": ancora(-9.5, 60.0, 40.0), "muralhas": ancora(-95.0, 22.0, 30.0),
            "guaritas": ancora(-121.2, 23.5, 27.5), "mar": ancora(40.0, -70.0, 6.0), "tunel": ancora(82.5, 45.0, TUNEL["fecho"] + 5.0),
            "vila": ancora(60.0, 125.0, 24.0)}


def main():
    so = next((a.split("=")[1].split(",") for a in sys.argv if a.startswith("--pecas=")), None)
    destino = next((Path(a.split("=")[1]) for a in sys.argv if a.startswith("--saida=")), AQUI / "saida" / "peniche-bruto.glb")
    destino.parent.mkdir(parents=True, exist_ok=True)
    base.iniciar_cena()
    materiais.criar()
    terreno.compor()
    for nome, faz in PECAS.items():
        if so and nome not in so:
            continue
        t = time.time()
        faz()
        print(f"{nome}: {time.time() - t:.1f} s", flush=True)
    exportar(destino)
    if so:
        return
    MEDIDAS["ancoras"] = ancoras()
    from kit.fotos import fontes_fotos
    MEDIDAS["texturas_foto"] = fontes_fotos()
    (AQUI / "dados" / "medidas.json").write_text(json.dumps(arred(MEDIDAS), ensure_ascii=False, indent=1))
    if "--sem-glb" in sys.argv:
        return
    SAIDA.mkdir(parents=True, exist_ok=True)
    final = SAIDA / "peniche.glb"
    subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "draco", str(destino), str(final)], check=True)
    subprocess.run([sys.executable, str(AQUI.parents[1] / "kit" / "webp.py"), str(final)], check=True)
    print("GLB Draco:", final, round(final.stat().st_size / 1e3), "kB")


main()
