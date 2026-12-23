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

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pecas import base  # noqa: E402  (o bpy entra primeiro, na base)
from pecas import materiais, terreno  # noqa: E402
from pecas import acabamento, natural  # noqa: E402
from pecas import capela, fortim, muralhas, pavilhoes, ponte, vila  # noqa: E402
from pecas.base import AQUI, MEDIDAS, SAIDA, ancora, arred, bpy  # noqa: E402
import bmesh  # noqa: E402  (só existe depois do bpy)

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
    "tufos": natural.tufos,
}


def podar_enterradas(so=lambda ob: True):
    """Tira das peças de obra os bocados soltos que ficaram inteiros debaixo do terreno (fiadas de cunhal, soleiras):
    não se veem e só pesam. A porta fica de fora, porque a passagem corre por baixo do adarve."""
    fora = 0
    for ob in list(bpy.data.objects):
        if ob.type != "MESH" or not so(ob) or ob.name.startswith(("Chao_", "Terreno", "Base", "Afloramentos", "Rochedos", "Vegetacao", "Mar", "Porta_ponte")):
            continue
        me = ob.data
        V = np.array([v.co for v in me.vertices])
        if not len(V):
            continue
        _, inv = np.unique(np.round(V, 3), axis=0, return_inverse=True)
        inv = inv.ravel()
        # nós = (vértice, material): cada material conta à parte, como no técnico
        polys = [(p.material_index, list(p.vertices)) for p in me.polygons]
        nm = max(m for m, _ in polys) + 1
        a = np.array([inv[v[k]] * nm + m for m, v in polys for k in range(len(v))])
        b = np.array([inv[v[0]] * nm + m for m, v in polys for k in range(len(v))])
        n = (inv.max() + 1) * nm
        _, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (n, n)), directed=False)
        alto = V[:, 2] > terreno.cota_t(V[:, 0], V[:, 1]) + 0.05
        vivos = {lab[inv[q] * nm + m] for m, v in polys for q in v if alto[q]}
        morre = [k for k, (m, v) in enumerate(polys) if lab[inv[v[0]] * nm + m] not in vivos]
        if any(m.name.endswith("2_m") for m in me.materials):       # faces de alvenaria inteiras debaixo do chão
            chao = np.min([terreno.cota_t(V[:, 0] + dx, V[:, 1] + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)], axis=0)    # o lado mais baixo do muro
            chao = np.where(np.hypot(V[:, 0] - 3.0, V[:, 1] + 73.0) < 7.0, terreno.cota_t(V[:, 0], V[:, 1]), chao)      # aqui a arriba cobre o pé dos dois lados
            baixo = (V[:, 2] < chao - 0.02) & (np.hypot(*(V[:, :2] - terreno.PONTE["a"]).T) > 6.0)   # menos à volta da porta
            feito = set(morre)
            morre += [k for k, (_, v) in enumerate(polys) if k not in feito and baixo[v].all()]
        if ob.name == "Ponte":      # triângulos do tímpano que ficam inteiros no chão, no encontro com o campo
            morre += [k for k, (_, v) in enumerate(polys) if k not in set(morre) and all(
                q[2] < terreno.cota_t(q[0], q[1]) - 0.05 for q in [*V[v], V[v].mean(0)])]
        if morre:
            bm = bmesh.new()
            bm.from_mesh(me)
            bm.faces.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.faces[k] for k in morre], context="FACES")
            bm.to_mesh(me)
            bm.free()
            fora += len(morre)
    print("faces enterradas retiradas:", fora)


def sobrepor_juntas():
    """O Draco arredonda cada material à parte e abria uma fresta na linha onde o parapeito assenta no pano:
    o pé do parapeito desce 3 cm, por trás da face em talude."""
    ob = bpy.data.objects["Muralhas_panos"]
    nomes = [m.name for m in ob.data.materials]
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    cima = lambda f: nomes[f.material_index].startswith("merlao")
    alto = lambda f: f.calc_center_median().z
    juntas = [e for e in bm.edges if len(e.link_faces) == 2 and cima(e.link_faces[0]) != cima(e.link_faces[1])
              and abs(e.verts[0].co.z - e.verts[1].co.z) < 0.3 * e.calc_length()
              and max(e.link_faces, key=alto) == next(f for f in e.link_faces if cima(f))
              and nomes[min(e.link_faces, key=alto).material_index].startswith("muralha")]
    pontos = {tuple(round(c, 4) for c in v.co) for e in juntas for v in e.verts}
    bmesh.ops.split_edges(bm, edges=juntas)
    n = 0
    for v in bm.verts:
        if tuple(round(c, 4) for c in v.co) in pontos and v.link_faces and all(cima(f) for f in v.link_faces):
            v.co.z -= 0.03
            n += 1
    bm.to_mesh(ob.data)
    bm.free()
    print("juntas do parapeito sobrepostas:", len(juntas), "arestas,", n, "nós")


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
            "guaritas": ancora(-121.2, 23.5, 27.5), "mar": ancora(40.0, -70.0, 6.0), "tunel": ancora(87.5, 43.0, TUNEL["fecho"] + 5.0),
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
    podar_enterradas()
    t = time.time()
    if "--liso" not in sys.argv:
        acabamento.acabar()
        for _ in range(2):    # as duas alvenarias partem os panos; a segunda passagem leva os bocados que a primeira deixou soltos
            podar_enterradas(lambda ob: any(m.name.endswith("2_m") for m in ob.data.materials))
    if not so or "chao" in so:
        for ob in terreno.remendar():
            if "--liso" not in sys.argv:
                acabamento.vestir(ob)
    if not so or "muralhas" in so:
        sobrepor_juntas()
    print(f"acabamento: {time.time() - t:.1f} s", flush=True)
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
    subprocess.run(["npx", "-y", "@gltf-transform/cli@4.2.1", "draco", str(destino), str(final), "--quantize-texcoord", "15", "--quantize-normal", "8"], check=True)
    subprocess.run([sys.executable, str(AQUI.parents[1] / "kit" / "webp.py"), str(final)], check=True)
    print("GLB Draco:", final, round(final.stat().st_size / 1e3), "kB")


main()
