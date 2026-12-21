"""Texturas próprias do Lindoso (volta 4, 0.11): líquen e musgo da pedra, topos dos muros, folhas de hera, erva alta e
fetos em cartão, e as lajes dos espigueiros. Todas repetem sem costura; as cores são sRGB 0–1."""
import math

import numpy as np
from scipy import ndimage as ndi

from kit.silhares import _fbm_periodico as fbm_p


def liquen(tex, alt, metros, semente, amarelo=0.045, preto=0.05, branco=0.04, musgo=0.25):
    """Líquen e musgo por cima de uma textura de pedra (P2-1; fotos 079, 082, 184): pintas amarelo-esverdeadas,
    crostas negras e brancas em manchas de 5–30 cm, e musgo nas juntas (as partes fundas do relevo) por zonas. As
    frações são da área. A cor média da pedra volta ao que era."""
    n = tex.shape[0]
    med = (tex ** 2.2).reshape(-1, 3).mean(0)
    t = tex ** 2.2

    def mancha(fr, base, s, fio=0.02):
        m = fbm_p(n, s, base=max(2, int(metros * base)), oit=4)
        z = fbm_p(n, s + 1, base=max(2, int(metros * 0.6)), oit=2)
        m = m + 0.5 * (z - 0.5)
        return np.clip((m - np.quantile(m, 1 - fr)) / fio, 0, 1)[..., None]
    lum = t.mean(2, keepdims=True) / max(t.mean(), 1e-6)
    for fr, base, cor, f in ((preto, 5, (0.27, 0.26, 0.24), 0.70), (branco, 6, (0.80, 0.80, 0.76), 0.60), (amarelo, 4, (0.60, 0.56, 0.28), 0.65)):
        semente += 7
        a = mancha(fr, base, semente) * f
        t = t * (1 - a) + (np.array(cor) ** 2.2) * (0.6 + 0.4 * lum) * a
    if musgo:
        fundo = np.clip((np.quantile(alt, 0.30) - alt) / max(alt.std(), 1e-6) * 2.0 + 0.3, 0, 1)
        z = np.clip((fbm_p(n, semente + 9, base=max(2, int(metros * 0.8)), oit=3) - 0.47) / 0.08, 0, 1)
        a = (ndi.gaussian_filter(fundo, 1.0, mode="wrap") * z * musgo * 2.4).clip(0, 0.8)[..., None]
        t = t * (1 - a) + (np.array((0.36, 0.38, 0.18)) ** 2.2) * a
    t *= (0.35 + 0.65 * med / t.reshape(-1, 3).mean(0))       # a média fica perto da medida
    return np.clip(t, 0, 1) ** (1 / 2.2)


def topo(tex, alt, metros, semente, terra=(0.56, 0.52, 0.42), erva=(0.42, 0.44, 0.24), f_terra=0.35, f_erva=0.25):
    """Topo de muro (P1-2; fotos 084, 096, 079): as pedras do aparelho à vista, com terra entre elas e mato rasteiro em
    manchas."""
    n = tex.shape[0]
    t = tex.copy()
    fino = fbm_p(n, semente + 5, base=int(metros * 14), oit=3)
    juntas = np.clip((np.quantile(alt, 0.45) - alt) / max(alt.std(), 1e-6), 0, 1) * 0.35
    m = fbm_p(n, semente, base=max(2, int(metros * 1.1)), oit=5) + 0.35 * juntas
    a = np.clip((m - np.quantile(m, 1 - f_terra)) / 0.03, 0, 1)[..., None]
    t = t * (1 - a) + np.array(terra) * (0.75 + 0.5 * fino[..., None]) * a
    m2 = fbm_p(n, semente + 3, base=max(2, int(metros * 1.4)), oit=5) + 0.3 * juntas
    b = np.clip((m2 - np.quantile(m2, 1 - f_erva)) / 0.03, 0, 1)[..., None]
    t = t * (1 - b) + np.array(erva) * (0.55 + 0.9 * fino[..., None]) * b
    return np.clip(t, 0, 1), alt * (1 - 0.6 * a[..., 0]) * (1 - 0.6 * b[..., 0])


def _folha_hera():
    """Contorno de uma folha de hera (cinco lóbulos), ponta para +y, raio ~1."""
    pts = [(0, 1.0), (0.16, 0.62), (0.30, 0.42), (0.78, 0.46), (0.52, 0.10), (0.48, -0.10), (0.72, -0.42), (0.30, -0.46), (0.10, -0.40), (0, -0.30)]
    return np.array(pts + [(-x, y) for x, y in pts[-2:0:-1]])


def folhas_hera(n=512, semente=61, cor=(0.27, 0.40, 0.16)):
    """RGBA: quatro quadros (2×2), cada um com um ramo de folhas de hera sobrepostas que não toca na borda."""
    from PIL import Image, ImageDraw
    r = np.random.default_rng(semente)
    k = 3                                                      # sobreamostragem
    N = n * k
    img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    base = _folha_hera()
    q = N // 2
    for qx in range(2):
        for qy in range(2):
            c0 = np.array([qx * q + q / 2, qy * q + q / 2])
            fol = []
            for _ in range(46):
                a, rr = r.uniform(0, 2 * math.pi), 0.40 * q * math.sqrt(r.random())
                fol.append((c0 + rr * np.array([math.cos(a), math.sin(a)]), r.uniform(0.060, 0.095) * q, r.normal(math.pi, 0.7)))
            for j, (c, e, g) in enumerate(fol):
                R = np.array([[math.cos(g), -math.sin(g)], [math.sin(g), math.cos(g)]])
                p = c + (base * e) @ R.T
                f = (0.45 + 0.65 * j / len(fol)) * r.uniform(0.85, 1.15)
                v = np.array(cor) * f * np.array([1 + 0.25 * r.random(), 1, 1])
                rgb = tuple(int(255 * min(x, 1)) for x in v)
                d.polygon([tuple(x) for x in p], fill=(*rgb, 255))
                nerv = tuple(int(min(255, x * 1.35 + 12)) for x in rgb)
                for alvo in (0, 3, 6, len(base) - 3, len(base) - 6):
                    d.line([tuple(c), tuple(c + (p[alvo % len(p)] - c) * 0.85)], fill=(*nerv, 255), width=max(1, k))
    a = np.asarray(img.resize((n, n), Image.LANCZOS), float) / 255
    return _sangrar(a, cor)


def _sangrar(a, cor):
    """Estende a cor das folhas para fora do recorte (sem halo escuro nos mipmaps)."""
    m = a[..., 3] > 0.5
    _, (i, j) = ndi.distance_transform_edt(~m, return_indices=True)
    rgb = a[..., :3][i, j]
    a = np.concatenate([np.where(m[..., None], a[..., :3], rgb), a[..., 3:]], 2)
    t = a[..., :3]
    t *= np.array(cor) / t[m].mean(0)
    return np.clip(np.concatenate([t, a[..., 3:]], 2), 0, 1)


def tufos(n=512, semente=71):
    """RGBA: quatro quadros de vegetação em cartão, de pé: erva alta verde, erva seca dourada, feto e mato (giesta)."""
    from PIL import Image, ImageDraw
    r = np.random.default_rng(semente)
    k = 3
    N = n * k
    q = N // 2
    img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    def cor(c, s=0.18):
        f = max(0.5, 1 + r.normal(0, s))
        return tuple(int(255 * min(max(x * f, 0), 1)) for x in c) + (255,)

    def lamina(x0, y0, x1, y1, w, c):
        mx, my = (x0 + x1) / 2 + (x1 - x0) * 0.12, (y0 + y1) / 2 - abs(x1 - x0) * 0.25
        d.polygon([(x0 - w, y0), (mx - w * 0.7, my), (x1, y1), (mx + w * 0.7, my), (x0 + w, y0)], fill=c)
    for qi, (c1, c2, num) in enumerate((((0.40, 0.47, 0.20), (0.52, 0.52, 0.27), 150), ((0.66, 0.58, 0.34), (0.55, 0.50, 0.28), 150))):
        ox, oy = (qi % 2) * q, 0
        for _ in range(num):
            x0 = ox + q * (0.5 + 0.30 * r.uniform(-1, 1))
            alt = q * r.uniform(0.45, 0.93)
            x1 = min(max(x0 + r.normal(0, 0.12) * q, ox + 0.04 * q), ox + 0.96 * q)
            lamina(x0, oy + q - 2, x1, oy + q - alt, r.uniform(2.0, 4.0) * k / 2, cor(c1 if r.random() < 0.7 else c2))
    # feto: sete frondes com folíolos
    for j in range(11):
        ox, oy = 0, q
        ang = math.radians(-90 + r.uniform(-62, 62))
        L = q * r.uniform(0.55, 0.88) * (0.75 + 0.25 * abs(math.sin(ang)))
        p0 = np.array([ox + q / 2, oy + q - 2.0])
        c = cor((0.36, 0.46, 0.17), 0.15)
        for s in np.linspace(0.12, 1, 26):
            curva = np.array([0.0, 0.22 * L * s * s])
            p = p0 + np.array([math.cos(ang), math.sin(ang)]) * L * s + curva
            f = 0.20 * L * math.sin(math.pi * (0.12 + 0.86 * s)) * (1.1 - 0.5 * s)
            for lado in (-1, 1):
                a2 = ang + lado * 1.15
                e = p + np.array([math.cos(a2), math.sin(a2)]) * f + np.array([0, 0.1 * f])
                x1, y1 = np.clip(e, [ox + 6, oy + 6], [ox + q - 6, oy + q - 2])
                lamina(p[0], p[1], x1, y1, 2.2 * k, c)
    # mato: hastes finas e folhas miúdas
    ox, oy = q, q
    for _ in range(80):
        ang = math.radians(-90 + r.uniform(-55, 55))
        L = q * r.uniform(0.45, 0.86)
        p0 = np.array([ox + q * (0.5 + r.uniform(-0.2, 0.2)), oy + q - 2.0])
        c = cor((0.31, 0.37, 0.17), 0.2)
        e = np.clip(p0 + np.array([math.cos(ang), math.sin(ang)]) * L, [ox + 14, oy + 14], [ox + q - 14, oy + q - 2])
        d.line([tuple(p0), tuple(e)], fill=c, width=2 * k)
        for s in np.linspace(0.25, 1, 18):
            p = p0 + (e - p0) * s + r.normal(0, 4, 2) * k
            w = r.uniform(2.5, 5.5) * k
            p = np.clip(p, [ox + 20, oy + 20], [ox + q - 20, oy + q - 8])
            d.ellipse([p[0] - w * 0.55, p[1] - w, p[0] + w * 0.55, p[1] + w], fill=cor((0.33, 0.40, 0.18), 0.22))
    a = np.asarray(img.resize((n, n), Image.LANCZOS), float) / 255
    m = a[..., 3] > 0.5
    _, (i, j) = ndi.distance_transform_edt(~m, return_indices=True)
    return np.concatenate([np.where(m[..., None], a[..., :3], a[..., :3][i, j]), a[..., 3:]], 2)


def lajes_granito(n=512, metros=2.0, semente=33, cor=(0.47, 0.46, 0.43)):
    """Lajes do telhado dos espigueiros (P1-5): granito cinzento com líquen branco e negro e só um pouco de musgo seco;
    as lajes são geometria, por isso a imagem não desenha juntas."""
    a, b, c = fbm_p(n, semente, 3, 5), fbm_p(n, semente + 1, 14, 4), fbm_p(n, semente + 2, 60, 2)
    t = np.array(cor) * ((0.72 + 0.56 * a) * (0.84 + 0.32 * b) * (0.82 + 0.36 * c))[..., None]
    for s, base, fr, co, f in ((5, 9, 0.16, (0.70, 0.70, 0.66), 0.6), (8, 7, 0.14, (0.22, 0.22, 0.20), 0.6), (11, 5, 0.10, (0.42, 0.41, 0.27), 0.55)):
        m = fbm_p(n, semente + s, base, 5)
        w = np.clip((m - np.quantile(m, 1 - fr)) / 0.03, 0, 1)[..., None] * f
        t = t * (1 - w) + np.array(co) * w
    return np.clip(t, 0, 1), 0.6 * b + 0.4 * c
