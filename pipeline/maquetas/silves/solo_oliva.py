"""Solo natural da maqueta de Silves: a ortofoto DGT 2025 limpa (kit.solo.textura_solo_orto: sem telhados nem sombras) passada
à estação das condições: verde-oliva com palha (fotografias 020 e fa140), nem o castanho de agosto nem o verde-vivo do inverno.
Nas encostas o ruído segue o relevo (planos verticais) e o pormenor da ortofoto apaga-se, para nada esticar; o grão de perto é o do
visor (detalheChao), projetado dos três eixos."""
import hashlib
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from kit import solo
from kit.materiais import MATS, material
from kit.texturas import fbm, imagem

AQUI = Path(__file__).resolve().parent
OLIVA = np.array([0.345, 0.355, 0.163])
PALHA = np.array([0.575, 0.485, 0.27])


def textura(centro, raio, relevo, px=2048):
    """textura_ com o resultado guardado em saida/ (c. 2 min de filtros); refaz-se quando este ficheiro, a ortofoto ou o relevo mudam."""
    ck = hashlib.md5(Path(__file__).read_bytes() + (AQUI / "dados" / "orto.jpg").read_bytes() + np.round(relevo[2], 2).tobytes() + repr((tuple(centro), raio, px)).encode()).hexdigest()[:10]
    f = AQUI / "saida" / f"solo-{ck}.npz"
    if f.exists():
        d = np.load(f)
        return d["t"].astype(np.float32) / 255.0, *(float(v) for v in d["g"])
    t, x0, y0, L = textura_(centro, raio, relevo, px)
    f.parent.mkdir(exist_ok=True)
    np.savez_compressed(f, t=(t * 255).round().astype(np.uint8), g=np.array([x0, y0, L], float))
    return t, x0, y0, L


def textura_(centro, raio, relevo, px=2048):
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
    det = np.clip(lum / np.maximum(fina, 1e-3), 0.70, 1.30) * np.clip(fina / np.maximum(ndi.gaussian_filter(lum, 1.6 * k), 1e-3), 0.88, 1.12) ** 0.35
    # nos bordos das sombras e dos telhados tirados o pormenor desenhava um contorno: aí fica só o grão do ruído
    bordo = ndi.gaussian_gradient_magnitude(lum, 1.2 * k) * k
    w2 = np.clip(ndi.gaussian_filter(np.maximum(esc, bordo > 0.075).astype(np.float32), 1.2 * k) * 1.6, 0, 1)
    det = det * (1 - w2) + w2
    # relevo em cada píxel: nas encostas o ruído calcula-se nos planos verticais (triplanar), por isso a imagem vista de cima
    # não estica, e a UV é uma só em todo o chão (sem costuras nem facetas)
    yy, xx = np.mgrid[0:px, 0:px] / k
    xs, ys, Z = relevo
    p = xs[1] - xs[0]
    ij = [(yy + y0 - ys[0]) / p, (xx + x0 - xs[0]) / p]
    zz = ndi.map_coordinates(ndi.gaussian_filter(np.asarray(Z, float), 1.0), ij, order=1, mode="nearest")
    gy, gx = np.gradient(ndi.gaussian_filter(zz, 0.8 * k), 1 / k)
    w = np.stack([np.abs(gx), np.abs(gy), np.ones_like(gx)]) ** 3
    w /= w.sum(0)

    def ruido3(esc, sem):
        return w[2] * fbm(xx + 300.0, yy + 300.0, esc, sem) + w[0] * fbm(yy + 700.0, zz + 100.0, esc, sem + 1) + w[1] * fbm(xx + 90.0, zz + 400.0, esc, sem + 2)
    incl = np.hypot(gx, gy)
    plano = np.clip((1.05 - incl) / 0.55, 0, 1)                    # 1 até 27°, 0 acima de 46°: aí o pormenor da ortofoto vem esticado
    # tons largos: só um cheirinho da ortofoto (as manchas grandes eram restos das sombras) e do ruído
    m1, m2 = ruido3(16.0, 177), ruido3(4.0, 187)
    larga = ndi.gaussian_filter(base * (1 - w2) + ndi.median_filter(base[::4, ::4], 25).repeat(4, 0).repeat(4, 1) * w2, 9.0 * k)
    s = np.clip(0.36 + np.clip(0.45 * (larga - np.median(larga)), -0.06, 0.06) + 0.24 * (m1 - 0.5) + 0.20 * (m2 - 0.5), 0.0, 0.85)
    # tufos de 0,2 a 1 m: palha nos claros e oliva nos escuros (a erva das fotografias 020 e fa140)
    tf = 0.40 * ruido3(1.1, 197) + 0.60 * ruido3(0.5, 207)
    tf = (tf - tf.mean()) / tf.std()
    s = np.clip(s + 0.10 * tf, 0.0, 0.9)[..., None]
    cor = OLIVA * (1 - s) + PALHA * s
    cor = cor * np.stack([1 + 0.075 * tf, 1 + 0.068 * tf, 1 + 0.06 * tf], -1)
    out = cor * (1 + (det - 1) * plano * 0.8)[..., None]
    return np.clip(out, 0, 1), x0, y0, L


def aplicar(obs, nomes, centro, raio, relevo, px=2048):
    """Um só material e uma só UV (vista de cima) nas classes `nomes`. relevo = (xs, ys, Z) da grelha do terreno."""
    t, x0, y0, L = textura(centro, raio, relevo, px)
    material("chao_solo", (1, 1, 1), 0.95, imagem("chao_solo", t), vcor=True)
    med = {}
    for nome in nomes:
        ob = obs.get(nome)
        if ob is None:
            continue
        me = ob.data
        me.materials.clear()
        me.materials.append(MATS["chao_solo"])
        V = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", V)
        V = V.reshape(-1, 3)
        lv = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", lv)
        uv = np.stack([(V[lv, 0] - x0) / L, (V[lv, 1] - y0) / L], 1)
        me.uv_layers[0].data.foreach_set("uv", uv.astype(np.float32).ravel())
        med[nome] = {"faces": len(me.polygons)}
    med["textura"] = "ortofoto DGT 2025 limpa (kit.solo.textura_solo_orto) em verde-oliva com palha (solo_oliva.py)"
    return med
