"""Texturas de pedra da maqueta de Silves: um material por elemento, a partir das fotografias da Poly Haven do kit.

- `gres`: alvenaria de grés em fiadas irregulares (foto castle_wall_varriation, decisão do Tiago de 21 dez.), com a pedra e a
  argamassa recoloridas em separado pelas cores medidas nas fotografias. Cada imagem cobre 8 m: as fotos de 2 m entram
  deslocadas ao acaso na horizontal e cada pedra recebe um tom próprio, para a mesma pedra não se ver repetida. `reboco`
  é a fração da parede em que a argamassa cobre as pedras (o centro das torres: fa136, fa140, 046).
- `cunhal`: silhares grandes dos cantos das torres, com as fiadas e os comprimentos da tabela CUNHAL, que é a mesma que
  recorta os dentes do cunhal na malha (as juntas da imagem caem nos dentes).
- `tijolo`: ladrilho de tijolo dos caminhos do jardim. `taipa`: reboco ocre com falhas e escorridos."""
import numpy as np
from scipy import ndimage as ndi

from kit.fotos import USADAS, _ler, _mosaico
from kit.silhares import _fbm_periodico, _grao

LUM = np.array([0.2126, 0.7152, 0.0722])

# cunhais: 16 fiadas de 0,30 m; em cada uma os comprimentos dos silhares a contar do canto (m). Os dentes acabam na última junta
FIADA = 0.30
CUNHAL = [(0.62, 0.46), (0.44, 0.36), (0.68, 0.42), (0.40, 0.48), (0.58, 0.52), (0.46, 0.30), (0.70, 0.44), (0.42, 0.42),
          (0.60, 0.40), (0.48, 0.34), (0.66, 0.50), (0.40, 0.40), (0.56, 0.54), (0.50, 0.28), (0.64, 0.46), (0.44, 0.42)]
METROS_CUNHAL = FIADA * len(CUNHAL)


def _lin(c):
    return np.asarray(c, float) ** 2.2


def _passo(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def gres(n, metros, pedra, junta, foto_m=2.0, desvio=0.16, reboco=0.0, reboco_cor=None, contraste=0.75, semente=41, tintas=None, miudo=False):
    """(cor sRGB n × n, relevo) de alvenaria de grés. pedra, junta e reboco_cor em sRGB."""
    USADAS.add("castle_wall_varriation")
    foto, rel = _ler("castle_wall_varriation")
    m = max(2, int(round(metros / foto_m)))
    lado = int(round(n / m))
    red = lambda a: ndi.zoom(a, (lado / a.shape[0], lado / a.shape[1]) + (1,) * (a.ndim - 2), order=1, mode="grid-wrap", grid_mode=True)  # noqa: E731
    k = max(1, foto.shape[0] // lado)
    foto, rel = red(ndi.uniform_filter(foto, (k, k, 1), mode="wrap")), red(ndi.uniform_filter(rel, k, mode="wrap"))
    f, r = _mosaico(foto, rel, n, m, max(2, int(0.05 / metros * n)), semente, vertical=False)
    px = n / metros
    lum = f @ LUM
    sat = (f.max(2) - f.min(2)) / np.maximum(f.max(2), 1e-4)
    # argamassa da foto: clara e pouco saturada
    arg = _passo(lum, 0.30, 0.46) * (1 - _passo(sat, 0.42, 0.60))
    if miudo:                                                          # juntas mais largas e tomadas (Porta da Cidade, c085)
        arg = np.clip(ndi.gaussian_filter(arg, 0.010 * px, mode="wrap") * 1.9, 0, 1)
    pedras = ndi.binary_opening(arg < 0.35, iterations=max(1, int(0.008 * px)))
    lab, nl = ndi.label(pedras)
    rng = np.random.default_rng(semente)
    tom = np.exp(rng.normal(0, desvio, nl + 1))
    tom[0] = 1.0
    pal = np.array(tintas or [(1, 1, 1), (1.10, 0.96, 0.92), (0.94, 1.03, 1.06), (1.05, 1.03, 0.94)], float)
    tin = pal[rng.integers(0, len(pal), nl + 1)]
    tin[0] = 1.0
    # grão da pedra sem as cores nem as pedras escuras da foto: luminância contra a média à volta
    loc = ndi.gaussian_filter(lum, 0.07 * px, mode="wrap")
    grao = np.clip(lum / np.maximum(loc, 1e-3), 0.45, 1.6) ** contraste
    suave = lambda a: ndi.uniform_filter(a, max(3, int(0.012 * px)), mode="wrap")  # noqa: E731
    t = _lin(pedra) * (suave(tom[lab]) * grao)[..., None] * np.stack([suave(tin[lab][..., c]) for c in range(3)], -1)
    j = _lin(junta) * np.clip(lum / np.maximum(loc, 1e-3), 0.7, 1.25)[..., None]
    t = t * (1 - arg[..., None]) + j * arg[..., None]
    if reboco:
        # argamassa que cobre as pedras em manchas e faixas: primeiro as mais fundas e pequenas, as salientes ficam à vista
        faixa = lambda a: np.tile(a[::2], (2, 1))  # noqa: E731 — o dobro da frequência na vertical: manchas ao comprido das fiadas (046, fa140)
        man = 0.55 * faixa(_fbm_periodico(n, semente + 3, base=int(metros * 0.9), oit=5)) + 0.45 * _fbm_periodico(n, semente + 5, base=int(metros * 3), oit=4)
        sal = suave(rng.random(nl + 1)[lab]) * (1 - arg)              # quanto cada pedra resiste a ficar tapada
        if miudo:
            man = 0.3 * man + 0.7 * faixa(_fbm_periodico(n, semente + 5, base=int(metros * 3), oit=4))
        c = man - 0.42 * sal
        lim = np.quantile(c, 1 - reboco)
        a = _passo(c, lim - 0.006, lim + 0.012)
        gr = _fbm_periodico(n, semente + 7, base=int(metros * 14), oit=3)
        rc = _lin(reboco_cor or junta) * (0.80 + 0.40 * gr)[..., None] * np.clip(0.55 + 0.45 * grao, 0.7, 1.15)[..., None]
        borda = np.clip(1 - np.abs(c - lim) / 0.02, 0, 1) * 0.18      # sombra no bordo do reboco partido
        t = (t * (1 - a[..., None]) + rc * a[..., None]) * (1 - borda)[..., None]
        r = r * (1 - 0.75 * a) + 0.75 * a * 0.62
    v = _fbm_periodico(n, semente + 9, base=max(2, int(metros / 2)), oit=3)
    t = t * (1 + 0.16 * (v - 0.5) * 2)[..., None]
    return np.clip(t, 0, 1) ** (1 / 2.2), ndi.gaussian_filter(r, 0.6, mode="wrap")


def _celulas(n, metros, linhas):
    """Células de silhares: linhas = [(altura, [comprimentos])] de baixo para cima, a contar de u = 0. Devolve (id, distância à
    junta em metros). A linha 0 da imagem é o fundo (v = 0)."""
    px = n / metros
    cel = np.zeros((n, n), int)
    k, z = 0, 0.0
    for h, comps in linhas:
        y0, y1 = int(round(z * px)), int(round((z + h) * px))
        u = 0.0
        for w in comps:
            cel[y0:y1, int(round(u * px)):int(round((u + w) * px))] = k
            u += w
            k += 1
        z += h
    bor = np.zeros((n, n), bool)
    for ax in (0, 1):
        d = cel != np.roll(cel, 1, ax)
        bor |= d | np.roll(d, -1, ax)
    big = np.pad(bor, 40, mode="wrap")
    return cel, (ndi.distance_transform_edt(~big) / px)[40:-40, 40:-40]


def _silhares(n, metros, linhas, cor, junta, junta_m, desvio, semente, gasto=0.022, grao=0.8, tintas=None):
    rng = np.random.default_rng(semente)
    cel, dist = _celulas(n, metros, linhas)
    px = n / metros
    k = cel.max() + 1
    lado = int(round(1.5 * px))
    gl, _gc, gr = _grao(lado)
    ox, oy = rng.integers(0, lado, k)[cel], rng.integers(0, lado, k)[cel]
    yy, xx = np.mgrid[0:n, 0:n]
    g = 1 + (gl[(yy + oy) % lado, (xx + ox) % lado] - 1) * grao
    ond = (_fbm_periodico(n, semente + 1, base=int(metros * 9), oit=3) - 0.5) * 0.016
    d = np.maximum(dist + ond * (dist < 0.05), 0)
    per = np.sqrt(np.clip((d - junta_m / 2) / gasto, 0, 1))
    tom = np.exp(rng.normal(0, desvio, k))[cel]
    pal = np.array(tintas or [(1, 1, 1), (1.08, 0.95, 0.92), (0.95, 1.04, 1.06)], float)
    tin = pal[rng.integers(0, len(pal), k)][cel]
    man = _fbm_periodico(n, semente + 2, base=int(metros * 2.5), oit=4)
    t = _lin(cor) * (tom * g * (0.80 + 0.20 * per) * (0.85 + 0.30 * man))[..., None] * tin
    j = np.clip(1 - (d - junta_m / 2) / 0.004, 0, 1)[..., None]
    t = t * (1 - j) + _lin(junta) * (0.85 + 0.3 * man)[..., None] * j
    return np.clip(t, 0, 1) ** (1 / 2.2), ndi.gaussian_filter(per * 0.6 + 0.35 * gr[(yy + oy) % lado, (xx + ox) % lado], 0.7, mode="wrap")


def cunhal(n, cor, junta, semente=51):
    """Silhares do cunhal: u = 0 é o canto. Depois do dente a fiada continua com silhares iguais (merlões e molduras)."""
    rng = np.random.default_rng(semente)
    L = METROS_CUNHAL
    linhas = []
    for comps in CUNHAL:
        c = list(comps)
        while L - sum(c) > 0.95:
            c.append(float(rng.uniform(0.40, 0.70)))
        r = L - sum(c)
        c += [r] if r < 0.72 else [r / 2, r / 2]
        linhas.append((FIADA, c))
    return _silhares(n, L, linhas, cor, junta, 0.009, 0.17, semente, grao=1.25)


def tijolo(n, cor, junta, semente=61):
    """Tijolo de 22 × 11 cm em fiadas desencontradas; a imagem cobre 1,76 m."""
    m = 1.76
    linhas = [(0.11, [0.22] * 8 if k % 2 else [0.11] + [0.22] * 7 + [0.11]) for k in range(16)]
    return _silhares(n, m, linhas, cor, junta, 0.008, 0.10, semente, gasto=0.008, grao=0.5)


def taipa(n, metros, cor, falha, semente=71):
    """Reboco ocre liso com manchas largas, escorridos e poucas falhas onde se vê a taipa (020, fa136, fa151)."""
    a = _fbm_periodico(n, semente, base=3, oit=5)
    fino = _fbm_periodico(n, semente + 1, base=int(metros * 16), oit=3)
    e = ndi.gaussian_filter(_fbm_periodico(n, semente + 2, base=int(metros * 2.5), oit=4), (n * 0.10, 1), mode="wrap")
    e = _passo((e - e.mean()) / e.std(), 0.7, 2.0)
    t = _lin(cor) * ((0.72 + 0.56 * a) * (0.92 + 0.16 * fino) * (1 - 0.28 * e))[..., None]
    f = _fbm_periodico(n, semente + 4, base=int(metros * 1.0), oit=5)
    q = np.quantile(f, 0.985)
    m = _passo(f, q, q + 0.03)[..., None]
    t = t * (1 - m) + _lin(falha) * (0.7 + 0.6 * fino)[..., None] * m
    return np.clip(t, 0, 1) ** (1 / 2.2), ndi.gaussian_filter(0.6 + 0.1 * fino - 0.35 * m[..., 0], 1.0, mode="wrap")


def pedra_lisa(n, cor, semente=81):
    """Grés aparelhado sem juntas (aduelas, ombreiras, lajes): só o grão da pedra e manchas; a imagem cobre 1,5 m."""
    gl, _gc, gr = _grao(n)
    man = _fbm_periodico(n, semente, base=4, oit=4)
    return np.clip(_lin(cor) * (gl * (0.80 + 0.40 * man))[..., None], 0, 1) ** (1 / 2.2), gr


def bandeira(w=512, h=344):
    """Bandeira de Portugal: 2/5 verde, 3/5 vermelho, esfera armilar e escudo sobre a divisão (decreto de 1911)."""
    from PIL import Image, ImageDraw
    k = 3
    W, H = w * k, h * k
    im = Image.new("RGB", (W, H), (200, 24, 30))
    d = ImageDraw.Draw(im)
    cx, cy, r = int(W * 0.4), H // 2, H // 4
    d.rectangle([0, 0, cx, H], fill=(8, 98, 44))
    am = (246, 208, 40)
    e = max(3, int(r * 0.09))
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=am, width=e)
    d.ellipse([cx - r, cy - int(r * 0.35), cx + r, cy + int(r * 0.35)], outline=am, width=e)
    d.ellipse([cx - int(r * 0.35), cy - r, cx + int(r * 0.35), cy + r], outline=am, width=e)
    d.line([cx - int(r * 0.75), cy + int(r * 0.6), cx + int(r * 0.75), cy - int(r * 0.6)], fill=am, width=e)

    def escudo(f, cor):
        a, b = int(r * 0.62 * f), int(r * 0.74 * f)
        d.rectangle([cx - a, cy - b, cx + a, cy + int(b * 0.2)], fill=cor)
        d.ellipse([cx - a, cy + int(b * 0.2) - int(b * 0.8), cx + a, cy + int(b * 0.2) + int(b * 0.8)], fill=cor)
    escudo(1.0, (255, 255, 255))
    escudo(0.90, (200, 24, 30))
    escudo(0.60, (255, 255, 255))
    q = int(r * 0.085)
    for (x, y) in ((0, 0), (-2.3, 0), (2.3, 0), (0, -2.5), (0, 2.5)):
        d.rectangle([cx + int(x * q) - q, cy + int(y * q) - q, cx + int(x * q) + q, cy + int(y * q) + q], fill=(20, 50, 140))
    im = im.resize((w, h), Image.LANCZOS)
    return np.asarray(im, float)[::-1] / 255.0
