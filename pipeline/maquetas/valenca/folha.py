"""Folhas de contacto de perto na vitrina (volta 2): guaritas, obras com canhoneiras, sítios da lista da revisão.

    python pipeline/maquetas/valenca/folha.py GLB SAIDA [--so guaritas|canhoneiras|chao|portas|x,y,z...] """
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[2]


def vistas():
    med = json.loads((AQUI / ("saida/medidas-rascunho.json" if "rascunho" in sys.argv[1] or "ver" in sys.argv[1] else "dados/medidas.json")).read_text())
    V = {"guaritas": [], "canhoneiras": [], "chao": []}
    # x, y (norte), z -> visor (x, z, -y)
    c = lambda x, y, z: [round(float(x), 2), round(float(z), 2), round(float(-y), 2)]  # noqa: E731
    v = lambda g, i, o, a, fov=55: V[g].append(dict(id=i, pos=c(*o), alvo=c(*a), fov=fov, w=600, h=450))  # noqa: E731
    for i, p in med["guaritas_pos"].items():
        n = np.array(med["guaritas_fr"][i])
        t = np.array([-n[1], n[0]])
        o = np.array(p[:2]) - n * 7.5 + t * 3.5
        v("guaritas", i, (*o, p[2] + 4.5), (*(np.array(p[:2]) - n * 1.0), p[2] + 0.2))
    obras = {}
    for k in json.loads((AQUI / "dados" / "canhoneiras.json").read_text()):
        obras.setdefault(k["obra"], []).append(k)
    for ob, ks in obras.items():
        P = np.array([[k["x"], k["y"]] for k in ks])
        for j in ((len(ks) // 4,) if len(ks) < 5 else (len(ks) // 4, 3 * len(ks) // 4)):
            k = ks[j]
            az = math.radians(k["az"])
            d = np.array([math.sin(az), math.cos(az)])
            w = np.array([-d[1], d[0]])
            z = med["canhoneiras_pos"][k["id"]][2]
            o = P[j] - d * 9 + w * 5
            v("canhoneiras", f"{ob[:18]} {k['id']}", (*o, z + 4.5), (*(P[j] + d * 0.5), z))
    for i, o, a in (("cones", (13, -336, 74), (-1, -330, 72)), ("cones2", (18, -345, 72.5), (2, -334, 71)), ("casamatas", (128, -12, 65.5), (143, -14, 64)),
                    ("gav_fora", (60, 324.5, 48.3), (52, 327, 48)), ("alminha", (64.5, -112, 73.6), (69, -99, 71)), ("cor_dentro", (-7.5, -293, 76), (-7.6, -305, 75.5)),
                    ("sol_dentro", (126, -19, 64.6), (136, -25, 64)), ("revgav_dentro", (108, 319, 48.5), (118, 319, 47)), ("meio_dentro", (81, -51, 73.2), (78.5, -63, 72.6)),
                    ("meio_S", (62, -103, 73.6), (70, -88, 72)), ("bico_meio", (60, -84, 72), (73, -78, 71)), ("gav_topo", (74, 306, 62), (58, 324, 46))):
        v("chao", i, o, a)
    # os topos dos panos que acabam em terra: vistos do lado do fosso
    for e in json.loads((AQUI / "saida" / "panos.json").read_text()):
        if e["id"] in ("e014", "e064", "e008"):
            L = np.array(e["linha"])
            for n, i, j in (("i", 0, 1), ("f", -1, -2)):
                t = (L[j] - L[i]) / np.linalg.norm(L[j] - L[i])
                d = (L[1] - L[0]) if i == 0 else (L[-1] - L[-2])
                nr = np.array([d[1], -d[0]]) / np.linalg.norm(d)
                v("chao", e["id"] + n, (*(L[i] + nr * 8 + t * 3), e["topo"][i] + 1.0), (*(L[i] + t * 0.5), (e["topo"][i] + e["pe"][i]) / 2))
    return V


def main():
    glb, saida = sys.argv[1:3]
    V = vistas()
    so = sys.argv[4].split("|") if "--so" in sys.argv else list(V)
    lista = [x for k in so if k in V for x in V[k]]
    for k in so:
        if "," in k:                                       # x,y,z: um sítio qualquer (várias entradas separadas por |)
            x, y, z = map(float, k.split(",")[:3])
            for a in (0.6, 2.7, 4.8):
                lista.append(dict(id=f"{x:.0f} {y:.0f} {'abc'[int(a > 2) + int(a > 4)]}", pos=[x + 6 * math.cos(a), z + 4, -y - 6 * math.sin(a)], alvo=[x, z, -y], fov=50, w=600, h=450))
    if "--agulhas" in sys.argv:                            # os sítios do verificar_agulhas.py (--json), vistos de frente
        i = sys.argv.index("--agulhas")
        L = json.loads(Path(sys.argv[i + 1]).read_text())["normais"]
        a, b_ = (int(v) for v in sys.argv[i + 2].split("-"))
        lista = []
        for j, (_, x, y, z, nx, ny, nz) in enumerate([v for v in L if v[0] == (sys.argv[i + 3] if len(sys.argv) > i + 3 else "pique")][a:b_]):
            h = max(math.hypot(nx, ny), 1e-6)
            lista.append(dict(id=f"{a + j} ({x:.0f} {y:.0f} {z:.0f})", pos=[x + 7 * nx / h + 2 * ny / h, z + 4.5, -(y + 7 * ny / h - 2 * nx / h)], alvo=[x, z, -y], fov=50, w=600, h=450))
    S = Path(saida)
    S.mkdir(parents=True, exist_ok=True)
    pr = []
    for q in range(3):
        parte = lista[q::3]
        if parte:
            (S / f"v{q}.json").write_text(json.dumps(parte))
            pr.append(subprocess.Popen(["node", RAIZ / "pipeline/sistema/vitrina/vitrina.mjs", "--maqueta", "valenca", "--glb", glb, "--vistas", S / f"v{q}.json", "--saida", S], stdout=subprocess.DEVNULL))
    [p.wait() for p in pr]
    for f in range(0, len(lista), 12):
        L = lista[f:f + 12]
        im = Image.new("RGB", (4 * 480, -(-len(L) // 4) * 360))
        for j, x in enumerate(L):
            t = Image.open(S / f"{x['id']}.png").convert("RGB").resize((480, 360), Image.LANCZOS)
            ImageDraw.Draw(t).text((6, 4), x["id"], fill=(255, 0, 0))
            im.paste(t, (j % 4 * 480, j // 4 * 360))
        im.save(S / f"folha{f // 12}.jpg", quality=85)
        print(S / f"folha{f // 12}.jpg")


if __name__ == "__main__":
    main()
