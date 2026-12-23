"""Árvores (G16, L06): posição, altura e copa da nuvem de pontos de 2024, com as copas do kit (kit/arvores.py).

A espécie sai da ortofoto de 2025 e das fotografias: os dois pinheiros mansos do revelim da Cruz (G-009, G-015), as
árvores novas de folha caduca à volta deles, os ciprestes do adro da Torre do Relógio e do cemitério, os cedros do
jardim ao pé do Quartel; no resto, folha caduca (acastanhada) ou persistente conforme a cor da copa na ortofoto."""
import math

import numpy as np
import shapely
from PIL import Image

from kit import arvores as ka
from kit.cena import Obra
from kit.materiais import MATS

from . import base as b
from . import natural
from .base import K

MANSOS = [(131.0, -237.5, 9.0, 5.3), (143.0, -234.0, 10.0, 6.0)]      # x, y, altura, raio (nuvem e sombra na ortofoto)
CRUZ = shapely.Polygon([(100, -265), (190, -285), (200, -188), (150, -195), (105, -250)])
JARDIM = shapely.box(84, -172, 140, -96)
CEDRO = (110.6, -133.4, 11.4, 3.4)     # o cedro da ponta do Quartel (F27), com a posição afinada pela fotografia
CORES = {"mansos": (0.28, 0.34, 0.16), "cruz": (0.37, 0.28, 0.19), "persistentes": (0.27, 0.32, 0.18), "caducas": (0.42, 0.36, 0.25), "ciprestes": (0.21, 0.27, 0.16), "cedro": (0.24, 0.30, 0.20)}


def _verdes(xy):
    """Verdura da copa na ortofoto (verde contra vermelho), para separar as persistentes das despidas."""
    o = np.asarray(Image.open(natural.ORTO).convert("RGB"), np.float32)
    out = []
    for x, y in xy:
        c, l_ = (int(v) for v in natural.para_orto(x, y))
        p = o[max(l_ - 4, 0):l_ + 5, max(c - 4, 0):c + 5].reshape(-1, 3)
        out.append(float((p[:, 1] - p[:, 0]).mean()) if len(p) else 0.0)
    return np.array(out)


def construir(cota_malha, tapado):
    """tapado: polígono onde não se planta (casas e monumentos)."""
    a = K.LID["arvores"]
    dentro = K.CONTORNO.buffer(-0.4)
    esc = shapely.union_all([shapely.LineString(d["xy"]) for d in K.ESC_DADOS])
    shapely.prepare(esc), shapely.prepare(tapado), shapely.prepare(dentro)
    grupos = {k: [] for k in CORES}
    verdes = _verdes(a[:, :2])
    ocup = [shapely.Point(p[:2]).buffer(p[3] - 0.5) for p in MANSOS]
    for x, y, h, r in MANSOS:
        z = float(K.cota_t(x, y))
        grupos["mansos"].append(dict(x=x, y=y, z=cota_malha(x, y, z), h=h, raio=r, tipo="folhosa"))
    x, y, h, r = CEDRO
    ocup.append(shapely.Point(x, y).buffer(4.5))
    grupos["cedro"].append(dict(x=x, y=y, z=cota_malha(x, y, float(K.cota_t(x, y))), h=h, raio=r, tipo="conifera"))
    for (x, y, topo, _, r), vd in zip(a.astype(float), verdes):
        pt = shapely.Point(x, y)
        r = float(np.clip(r, 1.0, 6.0))
        if not dentro.contains(pt.buffer(min(r, 3.0) * 1.15)) or tapado.contains(pt) or esc.distance(pt) < 1.6 or any(o.contains(pt) for o in ocup):
            continue
        zt = float(K.cota_t(x, y))
        h = topo - zt
        z = cota_malha(x, y, zt)
        if h < 2.5:
            continue
        r = min(r, dentro.exterior.distance(pt) / 1.15)
        torre = math.hypot(x + 56.2, y - 37.6) < 70
        d = dict(x=x, y=y, z=z, h=h, raio=r)
        if h > 6 and (h / r > 5.0 or (torre and h / r > 2.2)):
            grupos["ciprestes"].append({**d, "raio": float(np.clip(r * 0.6, 0.9, 1.5)), "tipo": "conifera"})
        elif JARDIM.contains(pt) and h > 7:
            grupos["ciprestes"].append({**d, "raio": float(np.clip(r, 1.6, 3.2)), "tipo": "conifera"})
        else:
            nome = "cruz" if CRUZ.contains(pt) else "caducas" if vd < 5.0 else "persistentes"
            grupos[nome].append({**d, "raio": min(r, h * 0.62) * (0.85 if nome == "cruz" else 1.0), "tipo": "folhosa"})
    obra = Obra(excluir=("Terreno", "Base", "Vegetacao", "Chao_", "arvores"))
    med = {"arvores": 0, "triangulos": 0, "retiradas": 0}
    for i, (nome, lista) in enumerate(grupos.items()):
        if not lista:
            continue
        tipo = "conifera" if nome in ("ciprestes", "cedro") else "folhosa"
        folha = "conifera" if nome == "mansos" else tipo     # os pinheiros mansos têm agulhas miúdas
        for t in ("folhosa", "conifera"):
            MATS.pop(f"arvore_copa_{t}", None)
        res = ka.plantar(lista, obra=obra, pai=K.GRUPOS["Vegetacao"], nome=f"arvores_{nome}", semente=31 + i, cores={tipo: CORES[nome]},
                         tronco_frac={"mansos": 0.42}.get(nome, 0.30))
        copa = res["objetos"].get("copa")
        if copa:   # só o material que se usa, com nome próprio
            me = copa.data
            m = ka.material_folhagem(folha, nome=f"arvore_copa_{nome}", cor=CORES[nome])
            me.materials.clear()
            me.materials.append(m)
            me.polygons.foreach_set("material_index", np.zeros(len(me.polygons), np.int32))
        med["arvores"] += res["plantadas"]
        med["triangulos"] += res["triangulos"]
        med["retiradas"] += res["retiradas"]
        med[nome] = res["plantadas"]
    print("  árvores:", med, {k: len(v) for k, v in grupos.items()})
    K.MEDIDAS["vegetacao"] = med
