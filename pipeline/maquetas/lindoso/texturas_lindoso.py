"""Texturas próprias do Lindoso (volta 4, 0.11): líquen e musgo da pedra, topos dos muros, folhas de hera, erva alta e
fetos em cartão, e as lajes dos espigueiros. Todas repetem sem costura; as cores são sRGB 0–1."""
import math

import numpy as np
from scipy import ndimage as ndi

from kit.silhares import _fbm_periodico as fbm_p


def liquen(tex, alt, metros, semente, amarelo=0.03, preto=0.05, branco=0.05, musgo=0.0, por_pedra=0.0,
           amarelo_cor=(0.62, 0.58, 0.36), amarelo_f=0.45):
    """Líquen e musgo por cima de uma textura de pedra (P2-1; fotos 079, 082, 184): crostas miúdas (3–12 cm) brancas,
    negras e amarelo-esverdeadas, agrupadas em zonas, e musgo só nas juntas (as partes fundas do relevo) de algumas
    zonas. As frações são da área. A cor média da pedra volta ao que era."""
    n = tex.shape[0]
    t = tex ** 2.2
    med = t.reshape(-1, 3).mean(0)
    lum = (t.mean(2, keepdims=True) / max(t.mean(), 1e-6)).clip(0.4, 1.6)

    def mancha(fr, base, s, fio):
        m = fbm_p(n, s, base=max(2, int(metros * base)), oit=4)
        z = fbm_p(n, s + 1, base=max(2, int(metros * 0.7)), oit=2)
        m = (m - m.mean()) / m.std() + 1.1 * (z - z.mean()) / z.std()
        return np.clip((m - np.quantile(m, 1 - fr * 1.5)) / fio, 0, 1)[..., None]
    for fr, base, cor, f in ((preto, 7, (0.30, 0.29, 0.27), 0.50), (branco, 9, (0.80, 0.80, 0.76), 0.55), (amarelo, 6, amarelo_cor, amarelo_f)):
        semente += 7
        if fr > 0:
            a = mancha(fr, base, semente, 0.9) * f
            t = t * (1 - a) + (np.array(cor) ** 2.2) * lum * a
    if musgo:
        fundo = np.clip((np.quantile(alt, 0.18) - alt) / max(alt.std(), 1e-6) * 2.0 + 0.2, 0, 1)
        z = np.clip((fbm_p(n, semente + 9, base=max(2, int(metros * 0.7)), oit=4) - 0.50) / 0.08, 0, 1)
        a = (fundo * z * musgo).clip(0, 0.6)[..., None]
        t = t * (1 - a) + (np.array((0.37, 0.38, 0.24)) ** 2.2) * a
    t *= med / t.reshape(-1, 3).mean(0)
    return np.clip(t, 0, 1) ** (1 / 2.2)


def granito(n=512, metros=2.0, semente=33, cor=(0.52, 0.50, 0.46), branco=0.06, preto=0.06, amarelo=0.03):
    """Granito grosso sem juntas (corpo e pés dos espigueiros, cordão): grão de quartzo e mica, manchas largas de tom e
    líquen miúdo."""
    r = np.random.default_rng(semente)
    larga, media = fbm_p(n, semente, 2, 5), fbm_p(n, semente + 1, max(3, int(metros * 8)), 4)
    grao = ndi.gaussian_filter(r.normal(0, 1, (n, n)), 0.7, mode="wrap")
    grao /= grao.std()
    t = np.array(cor) * ((0.80 + 0.40 * larga) * (0.90 + 0.20 * media) * (1 + 0.05 * grao))[..., None]
    alt = 0.6 * media + 0.06 * grao
    t = liquen(np.clip(t, 0, 1), alt, metros, semente + 50, amarelo=amarelo, preto=preto, branco=branco)
    return t, alt


def pranchas(n=512, metros=1.0, larg=0.125, semente=27, cor=(0.47, 0.45, 0.42)):
    """Portas dos espigueiros (fotos 138, 152): pranchas a prumo de c. 12 cm, madeira velha cinzenta com veio e junta."""
    r = np.random.default_rng(semente)
    num = int(round(metros / larg))
    x = np.arange(n) / n * num
    k = x.astype(int) % num
    f = x % 1
    tom = r.uniform(0.82, 1.15, num)[k]
    veio = np.zeros((n, n))
    for j in range(3):
        g = r.normal(0, 1, (n, n))
        v = ndi.gaussian_filter(g, (26 * 2 ** j, 0.6 + 0.4 * j), mode="wrap")
        veio += v / v.std() * 0.05
    t = np.array(cor) * ((1 + veio) * tom)[..., None]
    junta = np.minimum(f, 1 - f) < 0.05
    t = np.where(np.broadcast_to(junta[None, :, None], t.shape), t * 0.30, t)
    return np.clip(t, 0, 1), np.where(junta, 0.0, 1.0)[None, :] + veio * 0.15


def topo(tex, alt, metros, semente, terra=(0.56, 0.52, 0.42), erva=(0.42, 0.44, 0.24), f_terra=0.35, f_erva=0.25):
    """Topo de muro (P1-2; fotos 084, 096, 079): as pedras do aparelho à vista, com terra entre elas e mato rasteiro em
    manchas."""
    n = tex.shape[0]
    t = tex.copy()
    fino = fbm_p(n, semente + 5, base=int(metros * 14), oit=3)
    juntas = np.clip((np.quantile(alt, 0.45) - alt) / max(alt.std(), 1e-6), 0, 1) * 0.35
    m = fbm_p(n, semente, base=max(2, int(metros * 2.2)), oit=5) + 0.45 * juntas
    a = np.clip((m - np.quantile(m, 1 - f_terra)) / 0.03, 0, 1)[..., None]
    t = t * (1 - a) + np.array(terra) * (0.75 + 0.5 * fino[..., None]) * a
    m2 = fbm_p(n, semente + 3, base=max(2, int(metros * 2.6)), oit=5) + 0.45 * juntas
    b = np.clip((m2 - np.quantile(m2, 1 - f_erva)) / 0.03, 0, 1)[..., None]
    t = t * (1 - b) + np.array(erva) * (0.55 + 0.9 * fino[..., None]) * b
    return np.clip(t, 0, 1), alt * (1 - 0.6 * a[..., 0]) * (1 - 0.6 * b[..., 0])


def _folha_hera():
    """Contorno de uma folha de hera (cinco lóbulos), ponta para +y, raio ~1."""
    pts = [(0, 1.0), (0.16, 0.62), (0.30, 0.42), (0.78, 0.46), (0.52, 0.10), (0.48, -0.10), (0.72, -0.42), (0.30, -0.46), (0.10, -0.40), (0, -0.30)]
    return np.array(pts + [(-x, y) for x, y in pts[-2:0:-1]])


def folhas_hera(n=512, semente=61, cor=(0.31, 0.39, 0.17), oval=False, num=46):
    """RGBA: quatro quadros (2×2), cada um com um ramo de folhas de hera sobrepostas que não toca na borda."""
    from PIL import Image, ImageDraw
    r = np.random.default_rng(semente)
    k = 3                                                      # sobreamostragem
    N = n * k
    img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    base = _folha_hera()
    if oval:                                                   # folha simples (carvalho, castanheiro)
        g = np.linspace(0, 2 * math.pi, 12, endpoint=False)
        base = np.stack([0.42 * np.sin(g), np.cos(g)], 1)
    q = N // 2
    for qx in range(2):
        for qy in range(2):
            c0 = np.array([qx * q + q / 2, qy * q + q / 2])
            fol = []
            for _ in range(num):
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
                for alvo in ((0, 6) if oval else (0, 3, 6, len(base) - 3, len(base) - 6)):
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


# ---------------------------------------------------------------- solo por classes (volta 4, P1-6)

def _ruido(n, k, passo_m, semente, oit=3):
    """Ruído suave 0–1 de n x n px (k px/m) com malha de passo_m metros; em float32 e ampliado pelo PIL, para caber nos
    4096 px da textura do solo."""
    from PIL import Image
    r = np.random.default_rng(semente)
    s, amp, tot = np.zeros((n, n), np.float32), 1.0, 0.0
    for o in range(oit):
        c = int(np.ceil(n / k / (passo_m / 2 ** o))) + 3
        g = Image.fromarray(r.random((c, c)).astype(np.float32), mode="F")
        s += amp * np.asarray(g.resize((n, n), Image.BICUBIC, box=(1, 1, c - 1, c - 1)), np.float32)
        tot += amp
        amp *= 0.5
    s /= tot
    return np.clip((s - s.mean()) / s.std() * 0.2 + 0.5, 0, 1)


# cores das classes do solo (sRGB), medidas nas fotos de junho 079, 018 e 024 e na 250 (eira); da mais húmida à mais seca
CLASSES_SOLO = (("fetos e erva alta", (0.345, 0.385, 0.195)), ("erva rasa", (0.455, 0.465, 0.260)),
                ("erva seca", (0.640, 0.565, 0.355)), ("terra pisada", (0.690, 0.600, 0.465)))


def _pintar(s, lim, cores, fio):
    """Cor de cada classe e contraste do grão (mais nos fetos, menos na terra), pelos limites `lim` da pontuação `s`."""
    out = np.zeros((*s.shape, 3), np.float32) + np.array(cores[0], np.float32)
    amp = np.full(s.shape, 0.60, np.float32)
    for cor, li, am in zip(cores[1:], lim, (0.42, 0.40, 0.22)):
        w = np.clip((s - li) / fio + 0.5, 0, 1).astype(np.float32)
        out = out * (1 - w[..., None]) + np.array(cor, np.float32) * w[..., None]
        amp = amp * (1 - w) + am * w
    return out, amp


# a encosta à volta da eira (volta 5, G21): verde-oliva das fotos V03 e V09 (erva #757b55 a #949a65), com o dourado em
# manchas. As mesmas quatro classes, com outras cores e outras frações.
CLASSES_ENCOSTA = ((0.295, 0.360, 0.150), (0.420, 0.470, 0.220), (0.590, 0.560, 0.300), (0.650, 0.585, 0.420))
FRACOES_ENCOSTA = (0.32, 0.57, 0.095, 0.015)
# a eira fora do saibro e do lajeado (volta 6): erva rasa verde-oliva clara, como na foto V03 (junho; #91915e na parte alta),
# com erva seca e terra pisada em manchas. O dourado corrido fica só nos terreiros das fotos V10 e V11.
CLASSES_EIRA = ((0.370, 0.420, 0.195), (0.500, 0.535, 0.270), (0.600, 0.580, 0.305), (0.670, 0.600, 0.420))
FRACOES_EIRA = (0.20, 0.74, 0.055, 0.005)


def solo_classes(t, k, seco, fracoes=(0.24, 0.42, 0.25, 0.09), semente=77, encosta=None, natural=None, erva_eira=None):
    """O solo natural em classes nítidas: a ortofoto limpa `t` (sRGB, k px/m) só decide onde cai cada classe (escuro e
    verde → fetos; claro e seco → erva seca e terra pisada), com `seco` (0–1, a eira) a puxar para o dourado. Os
    contornos são irregulares (ruído de 0,3 a 4 m) e fecham em c. 10 cm; dentro de cada classe há tufos e grão.
    `encosta` (0–1, float32): onde o solo leva CLASSES_ENCOSTA; as frações dessas contam-se só nos píxeis de encosta que
    são solo `natural` (bool). `erva_eira` (0–1, float32): onde a eira leva CLASSES_EIRA, contadas da mesma maneira; onde
    vale 0 (terreiros dourados) o solo fica igual, píxel a píxel, e a encosta também não muda."""
    n = t.shape[0]
    lum = t.mean(2)
    larga = ndi.gaussian_filter(lum, 1.6 * k)
    verde = ndi.gaussian_filter(t[..., 1] - (t[..., 0] + t[..., 2]) / 2, 1.6 * k)
    z = lambda a: (a - a.mean()) / max(a.std(), 1e-6)  # noqa: E731
    s = z(larga) - 0.5 * z(verde) + 1.5 * (seco - 0.35)
    s += 5.0 * (_ruido(n, k, 9.0, semente, 3) - 0.5) + 2.6 * (_ruido(n, k, 1.6, semente + 11, 4) - 0.5)
    lim = np.quantile(s[::7, ::7], np.cumsum(fracoes)[:-1])
    fio = 0.10
    out, amp = _pintar(s, lim, [c for _, c in CLASSES_SOLO], fio)
    if encosta is not None:
        se = s - 1.5 * (seco - 0.35)                        # na encosta não conta a distância à eira
        if erva_eira is not None:
            m = (erva_eira > 0.5) & (encosta < 0.5) & natural
            o2, a2 = _pintar(se, np.quantile(se[m][::7], np.cumsum(FRACOES_EIRA)[:-1]), CLASSES_EIRA, fio)
            out += (o2 - out) * erva_eira[..., None]
            amp += (a2 - amp) * erva_eira
        m = (encosta > 0.5) & natural
        o2, a2 = _pintar(se, np.quantile(se[m][::7], np.cumsum(FRACOES_ENCOSTA)[:-1]), CLASSES_ENCOSTA, fio)
        out += (o2 - out) * encosta[..., None]
        amp += (a2 - amp) * encosta
    grao1, grao2 = _ruido(n, k, 0.45, semente + 21, 3), _ruido(n, k, 0.14, semente + 31, 1)
    det = np.clip(lum / np.maximum(ndi.gaussian_filter(lum, 1.2 * k), 1e-3), 0.85, 1.15)
    out *= ((1 + amp * (grao1 - 0.5) + 0.8 * amp * (grao2 - 0.5)) * det)[..., None]
    moitas = np.clip((_ruido(n, k, 0.24, semente + 41, 2) - 0.60) / 0.05, 0, 1)    # tufos escuros de 10–25 cm
    out *= (1 - 0.55 * amp * moitas)[..., None]
    copa = np.clip((lum - 0.20) / 0.12, 0, 1)[..., None]    # debaixo das copas o chão fica escuro, como na ortofoto
    oliva = np.array((0.30, 0.34, 0.20), np.float32) / 0.28          # nunca o azul das sombras da ortofoto
    return np.clip(lum[..., None] * oliva * (1 - copa) + out * copa, 0, 1), s


def relevo_erva(n=512, metros=3.0, semente=13):
    """Relevo de erva rasa para o mapa de normais de pormenor do solo: tufos e lâminas curtas em todas as direções."""
    r = np.random.default_rng(semente)
    a = fbm_p(n, semente, base=int(metros * 5), oit=4)
    f = np.zeros((n, n))
    for ang in range(0, 180, 30):
        g = r.normal(0, 1, (n, n))
        k = 9
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
        u = xx * math.cos(math.radians(ang)) + yy * math.sin(math.radians(ang))
        v = -xx * math.sin(math.radians(ang)) + yy * math.cos(math.radians(ang))
        ker = np.exp(-(u / 5.0) ** 2 - (v / 0.9) ** 2)
        c = ndi.convolve(g, ker / ker.sum(), mode="wrap")
        f = np.maximum(f, c / c.std())
    f = (f - f.min()) / (f.max() - f.min())
    return 0.7 * a + 0.5 * f


def estratos(n=1024, metros=(24.0, 4.0), semente=51):
    """Corte do terreno no bordo da base (P2-8): de cima para baixo, terra vegetal com raízes, saibro, saibro com blocos e
    rocha alterada, com limites ondulados. n × n/2 px para 24 m ao longo × 4 m de fundo; repete só ao longo. Linha 0 = topo."""
    h = n // 2
    f = lambda s, b, o=4: fbm_p(n, s, b, o)[:h]  # noqa: E731
    prof = (np.arange(h) + 0.5)[:, None] / h * metros[1]
    onda = (fbm_p(n, semente, 5, 4)[:1] - 0.5)
    onda2 = (fbm_p(n, semente + 9, 7, 4)[:1] - 0.5)
    grao, fino, blocos = f(semente + 1, 40, 3), f(semente + 2, 120, 2), f(semente + 3, 22, 3)
    t = np.zeros((h, n, 3))
    # cores sRGB medidas à mão entre a terra escura e o saibro claro da eira (M06)
    cam = [((0.36, 0.29, 0.22), 0.0), ((0.56, 0.49, 0.39), 0.45 + 0.5 * onda), ((0.52, 0.46, 0.38), 1.5 + 1.1 * onda2),
           ((0.47, 0.45, 0.41), 2.7 + 1.6 * onda)]
    alt = np.zeros((h, n))
    for i, (cor, lim) in enumerate(cam):
        w = np.clip((prof - lim) / 0.05 + 0.5, 0, 1) if i else np.ones((h, n))
        w = np.broadcast_to(w, (h, n))
        esc = (0.72 + 0.56 * grao) * (0.85 + 0.3 * fino)
        c = np.array(cor) * esc[..., None]
        a = 0.3 * grao + 0.2 * fino
        if i >= 2:                                             # blocos de granito no saibro e fendas na rocha
            b = np.clip((blocos - (0.60 if i == 2 else 0.47)) / 0.03, 0, 1)
            c = c * (1 - b[..., None]) + np.array((0.56, 0.54, 0.50)) * esc[..., None] * b[..., None]
            a = a + 0.5 * b
        t = t * (1 - w[..., None]) + c * w[..., None]
        alt = alt * (1 - w) + a * w
    return np.clip(t, 0, 1), alt
