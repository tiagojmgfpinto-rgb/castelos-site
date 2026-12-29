"""Constrói SÓ as igrejas de Valença, com o terreno do MDT à volta de cada uma, num GLB em /tmp/igrejas, e vê-as na
vitrina: V11, V12, V17 e V18 das condições e vistas extra das faces cobertas por fotografia, com a foto ao lado.

    python pipeline/maquetas/valenca/pecas/ver_igrejas.py              # constrói e vê
    python pipeline/maquetas/valenca/pecas/ver_igrejas.py --ver V11,E_miser   # só as vistas indicadas, sem reconstruir
    python pipeline/maquetas/valenca/pecas/ver_igrejas.py --so-construir

As câmaras extra saíram das resoluções sobre pontos da nuvem (posição, guinada, inclinação, rolamento, focal e centro).
As folhas ficam em /tmp/igrejas/folhas/<vista>.jpg (nunca no git: têm fotografias de terceiros).
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
REPO = AQUI.parents[3]
sys.path[:0] = [str(AQUI.parent), str(REPO / "pipeline")]
SAIDA = Path("/tmp/igrejas")
REFS = Path(os.environ.get("REFS_VALENCA", "/mnt/project-files/refs/valenca"))
FOTOS = Path("/mnt/project-files/valenca-referencias")
GLB = SAIDA / "igrejas.glb"
# id: (foto, [x, y, z, guinada, inclinação, rolamento, focal, cx, cy], recorte da foto)
EXTRA = json.loads((AQUI / "vistas_igrejas.json").read_text())
LIVRES = {  # sem fotografia do mesmo ponto: olho e alvo em (x, y, altitude)
    "L_estevao_NE": ([120, 192, 92], [97, 158, 76], 42), "L_estevao_SE": ([128, 128, 95], [99, 154, 77], 42), "L_vila_O": ([-32, 238, 98], [14, 262, 70], 42),
    "L_anjos_S": ([18, 222, 78], [27, 257, 70], 42), "L_bomjesus_N": ([28, -186, 84], [9, -205, 78], 48), "L_encontro": ([2, -272, 82], [27, -283, 77], 42), "L_encontro_lado": ([16, -292, 80], [26.5, -283, 78], 42), "L_encontro_tras": ([40, -276, 83], [28, -283.5, 78], 40),
    "P_miser_torre": ([-5, 270, 73], [3, 276, 75], 45), "P_miser_cunhal": ([-6, 266, 70], [4, 268.5, 70], 40), "P_estevao_capitel": ([71, 160, 78], [83, 161, 80], 45),
    "P_estevao_coroa": ([80, 139, 91], [94.4, 143.9, 90], 50), "P_bomjesus_coroa": ([24, -216, 83], [16, -207.5, 83.5], 45), "P_miser_relevo": ([4, 260, 71], [9.3, 267, 71], 45),
    "P_anjos_portal": ([8, 264, 68], [17, 262.5, 68], 45), "L_estatua": ([40.5, -218.3, 77.5], [34.36, -215.43, 76.4], 42), "L_estatua_costas": ([29, -213.4, 77.5], [34.36, -215.43, 76.4], 42), "L_miser_NO": ([-16, 288, 76], [5, 275, 71], 48), "L_anjos_NE": ([58, 285, 88], [25, 262, 69], 42)}


def construir():
    os.environ.setdefault("IGREJAS_CACHE", str(SAIDA / "cache"))
    import bpy
    from pecas.igrejas import igrejas
    L = np.load(AQUI.parent / "dados" / "lidar.npz")
    M, p, mx, my = L["mdt"] / 100.0, float(L["passo"]), float(L["meiox"]), float(L["meioy"])

    def cota(x, y):
        from scipy.ndimage import map_coordinates
        return map_coordinates(M, [np.atleast_1d((np.asarray(y) + my) / p), np.atleast_1d((np.asarray(x) + mx) / p)], order=1).reshape(np.shape(x))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    r = igrejas(dict(cota=lambda x, y: float(cota(x, y))))
    mt = bpy.data.materials.new("chao")
    mt.use_nodes = True
    mt.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.30, 0.27, 0.22, 1)
    for i, (cx, cy, h) in enumerate([(98, 155, 42), (20, 264, 42), (12, -210, 24), (30, -285, 22)]):
        g = np.arange(-h, h + 0.1, 1.0)
        X, Y = np.meshgrid(cx + g, cy + g)
        Z = cota(X, Y)
        n = len(g)
        f = [(j * n + k, j * n + k + 1, (j + 1) * n + k + 1, (j + 1) * n + k) for j in range(n - 1) for k in range(n - 1)]
        me = bpy.data.meshes.new(f"terreno{i}")
        me.from_pydata(np.c_[X.ravel(), Y.ravel(), Z.ravel()].tolist(), [], f)
        me.materials.append(mt)
        bpy.context.scene.collection.objects.link(bpy.data.objects.new(f"terreno{i}", me))
    print("total:", sum(m["triangulos"] for m in r["medidas"].values()), "triângulos")
    SAIDA.mkdir(exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=str(GLB), export_format="GLB", export_yup=True, export_image_format="WEBP", export_extras=True)


def ver(so=None):
    from PIL import Image
    C = {v["id"]: v for v in json.loads((REFS / "condicoes.json").read_text())["vistas"]}
    vistas, folhas = [], {}
    for k in ("V11", "V12", "V17", "V18"):
        if k not in C:
            continue
        v = C[k]
        vistas.append(dict(id=k, ocultar=[], **v["camera"]))
        folhas[k] = (REFS / v["foto"], v["recorte"], None)
    for k, (foto, c, rec) in EXTRA.items():
        x, y, z, gui, inc, rol, f, cx, cy = c
        w, h = int(2 * max(cx - rec[0], rec[2] - cx)), int(2 * max(cy - rec[1], rec[3] - cy))
        d = [math.sin(gui) * math.cos(inc), math.cos(gui) * math.cos(inc), math.sin(inc)]
        vistas.append(dict(id=k, pos=[x, z, -y], alvo=[x + 20 * d[0], z + 20 * d[2], -(y + 20 * d[1])], fov=math.degrees(2 * math.atan(h / 2 / f)), w=w, h=h, ocultar=[]))
        folhas[k] = ((REFS if foto.startswith("fotos-tiago/") else FOTOS) / foto, rec, (int(w / 2 - (cx - rec[0])), int(h / 2 - (cy - rec[1])), rol))
    for k, (o, a, fov) in LIVRES.items():
        vistas.append(dict(id=k, pos=[o[0], o[2], -o[1]], alvo=[a[0], a[2], -a[1]], fov=fov, w=1100, h=800, ocultar=[]))
    if so:
        vistas = [v for v in vistas if any(v["id"].startswith(s) for s in so)]
    (SAIDA / "vistas.json").write_text(json.dumps(vistas))
    subprocess.run(["node", str(REPO / "pipeline/sistema/vitrina/vitrina.mjs"), "--maqueta", "valenca", "--glb", str(GLB), "--vistas", str(SAIDA / "vistas.json"),
                    "--saida", str(SAIDA / "vitrina")], check=True, cwd=REPO)
    (SAIDA / "folhas").mkdir(exist_ok=True)
    for v in vistas:
        k = v["id"]
        im = next(Path(SAIDA / "vitrina").glob(f"{k}.*"))
        r = Image.open(im).convert("RGB")
        if k in folhas:
            foto, rec, desl = folhas[k]
            f = Image.open(foto).convert("RGB").crop(rec)
            if desl:  # rolamento em torno do eixo ótico e recorte
                r = r.rotate(-math.degrees(desl[2]), Image.BICUBIC).crop((*desl[:2], desl[0] + f.width, desl[1] + f.height))
            r = r.resize(f.size)
            n = Image.new("RGB", (2 * f.width + 8, f.height), "white")
            n.paste(f, (0, 0))
            n.paste(r, (f.width + 8, 0))
            r = n
        r.save(SAIDA / "folhas" / f"{k}.jpg", quality=90)


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--ver" not in a:
        construir()
    if "--so-construir" not in a:
        ver(a[a.index("--ver") + 1].split(",") if "--ver" in a and len(a) > a.index("--ver") + 1 else None)
