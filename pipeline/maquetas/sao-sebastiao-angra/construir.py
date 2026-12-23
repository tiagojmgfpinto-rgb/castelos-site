"""Forte de São Sebastião (Castelinho), Angra do Heroísmo: construção da maqueta.

  python pipeline/maquetas/sao-sebastiao-angra/construir.py               GLB do site (Draco + WebP)
  python pipeline/maquetas/sao-sebastiao-angra/construir.py --rascunho    só saida/rascunho.glb, sem compressão (segundos)
  python pipeline/maquetas/sao-sebastiao-angra/construir.py --rascunho --so torres,portao    só essas peças
"""
import subprocess
import sys
import time
from pathlib import Path

import bpy

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]
sys.path[:0] = [str(AQUI), str(AQUI.parents[1])]

from pecas import (bateria, casas, chao, costa, envolvente, geo, materiais, muralhas, pisos, planta, pormenores, portao, pousada,  # noqa: E402
                   recinto, terreno, torres, vegetacao)

T0 = time.time()
RASCUNHO = "--rascunho" in sys.argv
SO = sys.argv[sys.argv.index("--so") + 1].split(",") if "--so" in sys.argv else None
SAIDA = AQUI / "saida"
SITE = RAIZ / "public" / "maquetas" / "sao-sebastiao-angra" / "sao-sebastiao-angra.glb"


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    materiais.criar()
    malhas = []

    def m(nome, grupo, elemento=None, liso=False):
        o = geo.Malha(nome, grupo, elemento, liso)
        malhas.append(o)
        return o

    terreno.preparar(chao.preparar(), chao._rocha())
    dom, _ = recinto.classes()
    edif = geo.shapely.union_all([geo.pol(g) for g in (
        pousada.PEGADA, [(-36, 6), (-7, 9), (-7, 28), (-34, 38)], [(-10.3, 20.7), (2.2, 16.3), (16.6, 11.4), (20, 20), (-7, 30)],
        casas.GOV, [(16.6, 11.4), (20, 6), (27, 14), (20, 19)], recinto.ESC_OUT, recinto._tr(-2, 2, -.3, 17.7), recinto.PISCINA, recinto.TANQUE)])
    materiais.criar_mar(chao.cor_mar())
    recinto.preparar(dom, edif)
    passos = {"muralhas": muralhas, "pisos": pisos, "torres": torres, "portao": portao, "casas": casas, "pousada": pousada, "recinto": recinto,
              "bateria": bateria, "envolvente": envolvente, "chao": chao, "costa": costa, "vegetacao": vegetacao, "pormenores": pormenores}
    for nome, mod in passos.items():
        if SO and nome not in SO:
            continue
        t = time.time()
        mod.construir(m)
        print(f"  {nome}: {time.time() - t:.1f} s", flush=True)
    for o in malhas:
        o.objeto()
    tri = sum(len(p.vertices) - 2 for o in geo.OBJETOS for p in o.data.polygons)
    print(f"{len(geo.OBJETOS)} objetos, {tri} triângulos", flush=True)

    SAIDA.mkdir(exist_ok=True)
    bruto = SAIDA / ("rascunho.glb" if RASCUNHO else "sao-sebastiao-angra-bruto.glb")
    bpy.ops.export_scene.gltf(filepath=str(bruto), export_format="GLB", export_yup=True, export_extras=True, export_apply=True, export_vertex_color="ACTIVE", export_all_vertex_colors=False)
    if not RASCUNHO:
        SITE.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "draco", str(bruto), str(SITE), "--quantize-position", "16", "--quantization-volume", "scene", "--quantize-texcoord", "15", "--quantize-normal", "8"], check=True)
        subprocess.run([sys.executable, str(RAIZ / "pipeline" / "kit" / "webp.py"), str(SITE)], check=True)
    print(f"feito em {time.time() - T0:.0f} s: {bruto if RASCUNHO else SITE}")


main()
