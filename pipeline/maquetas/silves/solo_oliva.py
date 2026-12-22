"""Solo natural da maqueta de Silves: a ortofoto DGT 2025 limpa (kit.solo.textura_solo_orto: sem telhados nem sombras) passada
à estação das condições: verde-oliva com palha (fotografias 020 e fa140), nem o castanho de agosto nem o verde-vivo do inverno.
Nas encostas a mais de 40° a textura vista de cima esticava: levam erva fina com UV ao longo da encosta (como o Lindoso)."""
import math
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from kit import solo
from kit.materiais import MATS, material
from kit.texturas import fbm, imagem

AQUI = Path(__file__).resolve().parent
OLIVA = np.array([0.40, 0.42, 0.22])
PALHA = np.array([0.66, 0.57, 0.36])


def textura(centro, raio, px=2048):
    """(imagem sRGB px × px, x0, y0, lado). Copas, telhados e sombras fundas tomam a cor do chão à volta; o que fica é o
    desenho fino da ortofoto (a luminância contra a média local) sobre a mistura de oliva e palha."""
    t, x0, y0, L = solo.textura_solo_orto(AQUI, raio, px=px, centro=centro, copa_m=1.5)
    k = px / L
    lum = t.mean(2)
    # restos de sombra (as da muralha, a norte e a leste, são maiores do que a janela do kit): tudo o que é escuro face
    # à mediana do disco toma a luminância do chão ao sol mais próximo
    med = np.median(lum)
    esc = ndi.binary_dilation(lum < 0.72 * med, iterations=2)
    ok = (~esc).astype(np.float32)
    viz = np.full_like(lum, med)
    falta = esc.copy()
    for s in (3.0, 8.0, 20.0, 45.0):
        den = ndi.gaussian_filter(ok, s * k)
        pega = falta & (den > 0.12)
        viz[pega] = (ndi.gaussian_filter(lum * ok, s * k) / np.maximum(den, 1e-6))[pega]
        falta &= ~pega
    w = np.clip(ndi.gaussian_filter(esc.astype(np.float32), 0.8 * k), 0, 1)
    base = lum * (1 - w) + viz * w
    # pormenor fino, dentro e fora das antigas sombras
    fina = ndi.gaussian_filter(lum, 0.55 * k)
    det = np.clip(lum / np.maximum(fina, 1e-3), 0.70, 1.30) * np.clip(fina / np.maximum(ndi.gaussian_filter(lum, 1.6 * k), 1e-3), 0.88, 1.12) ** 0.6
    # nos bordos das sombras e dos telhados tirados o pormenor desenhava um contorno: aí fica só o grão do ruído
    bordo = ndi.gaussian_gradient_magnitude(lum, 1.2 * k) * k
    w2 = np.clip(ndi.gaussian_filter(np.maximum(esc, bordo > 0.075).astype(np.float32), 1.2 * k) * 1.6, 0, 1)
    det = det * (1 - w2) + w2
    yy, xx = np.mgrid[0:px, 0:px] / k
    m1 = fbm(xx + 300.0, yy + 300.0, 14.0, 77)
    m2 = fbm(xx + 90.0, yy + 700.0, 3.0, 78)
    larga = ndi.gaussian_filter(base * (1 - w2) + ndi.median_filter(base[::4, ::4], 25).repeat(4, 0).repeat(4, 1) * w2, 4.0 * k)
    s = np.clip(0.32 + 1.6 * (larga - np.median(larga)) + 0.9 * (m1 - 0.5) + 0.7 * (m2 - 0.5), 0.0, 0.85)[..., None]
    cor = OLIVA * (1 - s) + PALHA * s
    out = cor * (det * (0.90 + 0.20 * fbm(xx, yy, 1.2, 79)))[..., None]
    return np.clip(out, 0, 1), x0, y0, L


def aplicar(obs, nomes, centro, raio, px=2048):
    t, x0, y0, L = textura(centro, raio, px)
    material("chao_solo", (1, 1, 1), 0.95, imagem("chao_solo", t), vcor=True)
    media = (t ** 2.2).reshape(-1, 3).mean(0) ** (1 / 2.2)
    solo.materiais({"encosta": {"cor": tuple(float(c) for c in media), "textura": "erva"}}, classes={"encosta"})
    mt = float(MATS["chao_encosta"].get("metros", 8.0))
    med = {}
    for nome in nomes:
        ob = obs.get(nome)
        if ob is None:
            continue
        me = ob.data
        me.materials.clear()
        me.materials.append(MATS["chao_solo"])
        me.materials.append(MATS["chao_encosta"])
        V = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        lv = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", lv)
        uv = np.stack([(V[lv, 0] - x0) / L, (V[lv, 1] - y0) / L], 1)
        nf = len(me.polygons)
        nr = np.empty(nf * 3, np.float32)
        me.polygons.foreach_get("normal", nr)
        nr = nr.reshape(-1, 3)
        lt = np.empty(nf, np.int32)
        me.polygons.foreach_get("loop_total", lt)
        pol = np.repeat(np.arange(nf), lt)
        ing = nr[:, 2] < math.cos(math.radians(40))
        me.polygons.foreach_set("material_index", ing.astype(np.int32))
        sel = ing[pol]
        if sel.any():
            nn = nr[pol[sel]]
            hz = np.stack([-nn[:, 1], nn[:, 0]], 1)
            hz /= np.maximum(np.linalg.norm(hz, axis=1), 1e-6)[:, None]
            P = V[lv[sel]]
            sen = np.sqrt(np.clip(1 - nn[:, 2] ** 2, 0.09, 1))
            uv[sel] = np.stack([(P[:, 0] * hz[:, 0] + P[:, 1] * hz[:, 1]) / mt, P[:, 2] / sen / mt], 1)
        me.uv_layers[0].data.foreach_set("uv", uv.astype(np.float32).ravel())
        med[nome] = {"faces": int(nf), "encosta_40": int(ing.sum())}
    med["textura"] = "ortofoto DGT 2025 limpa (kit.solo.textura_solo_orto) em verde-oliva com palha (solo_oliva.py)"
    return med
