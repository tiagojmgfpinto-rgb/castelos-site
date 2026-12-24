"""Prova rápida das peças de arquitetura (pecas/), sem terreno nem muralhas: constrói só as pedidas e grava um GLB bruto.

    python pipeline/maquetas/moncao/ver_pecas.py --so=guaritas,portas,igrejas,en202 --saida=/tmp/pecas.glb

Depois: node pipeline/sistema/vitrina/vitrina.mjs --maqueta moncao --glb /tmp/pecas.glb --vistas vistas.json --saida /tmp/v
As funções comuns (uv_mundo, normais) vêm do próprio construir.py, lidas pelo nome, para não haver duas versões.
"""
import ast
import math
import sys
from pathlib import Path

import bpy
import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path[:0] = [str(AQUI), str(AQUI.parents[1])]
from kit.silhares import textura_silhares  # noqa: E402
from kit.texturas import fbm, imagem  # noqa: E402
from kit.fotos import textura_foto  # noqa: E402
from pecas import arq  # noqa: E402

fonte = ast.parse((AQUI / "construir.py").read_text())
g = {"np": np, "math": math, "bpy": bpy}
for no in fonte.body:
    if isinstance(no, ast.FunctionDef) and no.name in ("uv_mundo", "normais", "cota"):
        exec(compile(ast.Module([no], []), "construir.py", "exec"), g)

arg = lambda n, d: next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{n}=")), d)
SO = arg("so", "guaritas,portas,igrejas,en202").split(",")
bpy.ops.wm.read_factory_settings(use_empty=True)
RAIZ_OB = bpy.data.objects.new("Pecas", None)
bpy.context.scene.collection.objects.link(RAIZ_OB)
MATS = {}
arq.ligar(dict(MATS=MATS, RAIZ_OB=RAIZ_OB, uv_mundo=g["uv_mundo"], normais=g["normais"], imagem=imagem, fbm=fbm,
               textura_silhares=textura_silhares, textura_foto=textura_foto))
arq.materiais()
arq.material("chao_prova", (0.62, 0.60, 0.57))
arq.material("muro_prova", (0.60, 0.53, 0.46))
chao = arq.Peca()


def piso(x0, y0, x1, y1, z):
    P = arq.Plano((0, 0), (0, -1))
    chao.extr(lambda u, v, w: (u, v, w), arq.ret(x0, x1, y0, y1), z - 0.5, z, "chao_prova")


if "guaritas" in SO:
    from pecas import guaritas
    p = arq.Peca()
    bis = np.array([0.0, -1.0])
    guaritas.guarita(p, (0, 400), bis, 40.0, porta=1)
    guaritas.guarita(p, (8, 400), bis, 40.0, porta=-1, ponta=True)
    for x in (0, 8):  # esquina de prova a 90° com talude, por baixo do cordão
        e = np.array([x, 400 - 0.35])
        q = [(e + d) for d in ((0, 0), (3, 3), (0, 6), (-3, 3))]
        pe = [(e + np.array(d)) for d in ((0, -1.0), (3.9, 3), (0, 6), (-3.9, 3))]
        chao.solido([(*a, 32) for a in pe] + [(*a, 40) for a in q], [[3, 2, 1, 0], [4, 5, 6, 7]] + [[i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4] for i in range(4)], "muro_prova")
        guaritas.cunhal(p, (*q[0], 39.9), (*pe[0], 32), (1, -1), (-1, -1))
    p.objeto("Guaritas", "guaritas", RAIZ_OB)
    piso(-10, 385, 20, 410, 32)
if "igrejas" in SO:
    from pecas import igrejas
    igrejas.construir(RAIZ_OB)
    piso(-30, 85, 60, 140, 34.55)
    piso(-120, -10, -50, 100, 33.34)
if "portas" in SO:
    from pecas import portas
    portas.prova(RAIZ_OB, chao, piso)
if "en202" in SO:
    from pecas import en202
    en202.construir(RAIZ_OB)
    piso(-90, -160, -20, -100, 27.8)
if chao.v:
    chao.objeto("Chao", "terreno", RAIZ_OB)
for ob in bpy.data.objects:
    if ob.type == "MESH":
        print(ob.name, len(ob.data.polygons), "faces")
bpy.ops.export_scene.gltf(filepath=arg("saida", "/tmp/pecas.glb"), export_format="GLB", export_yup=True, export_extras=True, export_image_format="JPEG", export_jpeg_quality=80)
