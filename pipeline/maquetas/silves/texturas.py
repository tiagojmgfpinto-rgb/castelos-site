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

# cunhais: 16 fiadas de 0,30 m com silhares de 0,40 a 0,70 m; JUNTAS diz onde acaba cada silhar a contar do canto. Os dentes
# da malha (pedra.py) acabam sempre numa destas juntas, um a três silhares para dentro
FIADA = 0.30
METROS_CUNHAL = FIADA * 16


def _fiadas(semente=51):
    rng = np.random.default_rng(semente)
    linhas = []
    for k in range(16):
        c = [float(rng.uniform(0.54, 0.70) if k % 2 else rng.uniform(0.40, 0.54))]
        while METROS_CUNHAL - sum(c) > 1.10:
            c.append(float(rng.uniform(0.40, 0.70)))
        r = METROS_CUNHAL - sum(c)
        linhas.append(c + ([r] if r <= 0.72 else [r / 2, r / 2]))
    return linhas


CUNHAL = _fiadas()
JUNTAS = [np.cumsum(c) for c in CUNHAL]


def _lin(c):
    return np.asarray(c, float) ** 2.2


def _passo(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def torre(n, metros, pedra, junta, reboco_cor, foto_m=1.6, desvio=0.16, contraste=0.75, semente=43):
    """Pano central das torres (M03), n × 2n px = metros × 2·metros: pedra miúda da foto castle_wall_varriation metida em argamassa
    clara. A argamassa avança dos bordos de cada pedra para dentro (as pedras ficam mais pequenas e arredondadas, sem
    manchas de contorno duro). O avanço é maior no terço de cima e ao centro da face e desce para o pé e para os cunhais, onde
    fica a pedra à vista (023, fa136, fa140). v = 1 é a soleira das ameias, u = 0,5 o eixo da face."""
    t, r, arg, lab, nl, grao, suave = _alvenaria(n, metros, pedra, junta, foto_m, desvio, contraste, semente, None, False, vertical=True)
    px = n / metros
    dentro = np.pad(arg < 0.45, 60, mode="wrap")
    d = (ndi.distance_transform_edt(dentro) / px)[60:-60, 60:-60]     # quanto cada ponto está para dentro da pedra (m)
    t, r, d, lab, grao = (np.concatenate([a, a]) for a in (t, r, d, lab, grao))
    H = 2 * n
    desce = (H - 1 - np.arange(H)) / px                               # metros abaixo da soleira
    W = np.interp(desce, [0, 0.5, 1.6, 4.0, 7.0, 10.5, 14.0, 16.0], [0.45, 0.62, 1.0, 0.90, 0.52, 0.24, 0.10, 0.30])
    u = np.arange(n) / n
    C = 0.42 + 0.58 * (0.5 - 0.5 * np.cos(2 * np.pi * u)) ** 0.7
    ru = lambda s, b, o: np.concatenate([_fbm_periodico(n, semente + s, base=b, oit=o), _fbm_periodico(n, semente + s + 50, base=b, oit=o)])  # noqa: E731
    larga, fina = ru(3, int(metros * 0.35) + 1, 3) - 0.5, ru(5, int(metros * 2.5), 4) - 0.5
    # as duas metades de ruído juntam-se em rampa, sem linha a meio
    rampa = np.clip(np.abs(np.arange(H) - n) / (0.8 * px), 0, 1)[:, None]
    rampa = np.minimum(rampa, np.clip(np.minimum(np.arange(H), H - 1 - np.arange(H)) / (0.8 * px), 0, 1)[:, None])
    larga, fina = larga * rampa, fina * rampa
    rng = np.random.default_rng(semente + 11)
    resiste = suave(rng.uniform(-0.016, 0.016, nl + 1)[lab])          # umas pedras ficam mais à vista do que outras
    D = 0.036 * W[:, None] * C[None, :] * (1 + 1.3 * larga) + 0.055 * fina * (0.35 + W[:, None]) - resiste
    a = 1 - _passo(d, D - 0.010, D + 0.014)
    gr = ru(7, int(metros * 14), 3)
    rc = _lin(reboco_cor) * (0.82 + 0.36 * gr)[..., None] * np.clip(0.55 + 0.45 * grao, 0.7, 1.15)[..., None]
    borda = np.clip(1 - np.abs(d - D) / 0.012, 0, 1) * 0.16 * (d > 0.004)
    t = (t * (1 - a[..., None]) + rc * a[..., None]) * (1 - borda)[..., None]
    r = r * (1 - 0.6 * a) + 0.6 * a * 0.58
    t = t * (1 + 0.10 * larga * 2)[..., None]
    return np.clip(t, 0, 1) ** (1 / 2.2), ndi.gaussian_filter(r, 0.6, mode="wrap")


def _alvenaria(n, metros, pedra, junta, foto_m, desvio, contraste, semente, tintas, miudo, vertical=False):
    """Base das alvenarias: pedra e argamassa da foto, recoloridas em separado, com um tom próprio por pedra."""
    USADAS.add("castle_wall_varriation")
    foto, rel = _ler("castle_wall_varriation")
    m = max(2, int(round(metros / foto_m)))
    lado = int(round(n / m))
    red = lambda a: ndi.zoom(a, (lado / a.shape[0], lado / a.shape[1]) + (1,) * (a.ndim - 2), order=1, mode="grid-wrap", grid_mode=True)  # noqa: E731
    k = max(1, foto.shape[0] // lado)
    foto, rel = red(ndi.uniform_filter(foto, (k, k, 1), mode="wrap")), red(ndi.uniform_filter(rel, k, mode="wrap"))
    f, r = _mosaico(foto, rel, n, m, max(2, int(0.05 / metros * n)), semente, vertical=vertical)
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
    return t, r, arg, lab, nl, grao, suave


def gres(n, metros, pedra, junta, foto_m=2.0, desvio=0.16, reboco=0.0, reboco_cor=None, contraste=0.75, semente=41, tintas=None, miudo=False):
    """(cor sRGB n × n, relevo) de alvenaria de grés. pedra, junta e reboco_cor em sRGB."""
    t, r, arg, lab, nl, grao, suave = _alvenaria(n, metros, pedra, junta, foto_m, desvio, contraste, semente, tintas, miudo, vertical=True)
    rng = np.random.default_rng(semente + 1)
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
    t = t * (1 + 0.22 * (v - 0.5) * 2)[..., None]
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


def _silhares(n, metros, linhas, cor, junta, junta_m, desvio, semente, gasto=0.022, grao=0.8, tintas=None, rude=0.0):
    rng = np.random.default_rng(semente)
    cel, dist = _celulas(n, metros, linhas)
    px = n / metros
    k = cel.max() + 1
    lado = int(round(1.5 * px))
    gl, _gc, gr = _grao(lado)
    ox, oy = rng.integers(0, lado, k)[cel], rng.integers(0, lado, k)[cel]
    yy, xx = np.mgrid[0:n, 0:n]
    g = 1 + (gl[(yy + oy) % lado, (xx + ox) % lado] - 1) * grao
    ond = (_fbm_periodico(n, semente + 1, base=int(metros * 9), oit=3) - 0.5) * (0.016 + 0.05 * rude)
    d = np.maximum(dist + ond * np.clip(1 - dist / 0.09, 0, 1), 0) if rude else np.maximum(dist + ond * (dist < 0.05), 0)
    per = np.sqrt(np.clip((d - junta_m / 2) / gasto, 0, 1))
    tom = np.exp(rng.normal(0, desvio, k))[cel]
    pal = np.array(tintas or [(1, 1, 1), (1.08, 0.95, 0.92), (0.95, 1.04, 1.06)], float)
    tin = pal[rng.integers(0, len(pal), k)][cel]
    man = _fbm_periodico(n, semente + 2, base=int(metros * 2.5), oit=4)
    t = _lin(cor) * (tom * g * (0.80 + 0.20 * per) * (0.85 + 0.30 * man))[..., None] * tin
    alt = per * 0.6 + 0.35 * gr[(yy + oy) % lado, (xx + ox) % lado]
    if rude:                                                          # erosão do grés: covas e estrias deitadas, mais fundas nalgumas pedras
        ero = _fbm_periodico(n, semente + 4, base=int(metros * 5), oit=5)
        est = ndi.gaussian_filter(_fbm_periodico(n, semente + 6, base=int(metros * 14), oit=3), (0.4, 0.035 * px), mode="wrap")
        est = np.clip(0.5 + (est - est.mean()) / est.std() * 0.18, 0, 1)
        pf = rng.uniform(0.25, 1.0, k)[cel] * rude
        cova = _passo(0.55 * ero + 0.45 * est, 0.40, 0.60)
        t = t * (1 - 0.34 * pf * (1 - cova))[..., None] * (0.90 + 0.20 * est)[..., None]
        alt = alt - 0.45 * pf * (1 - cova) + 0.12 * est
    j = np.clip(1 - (d - junta_m / 2) / 0.004, 0, 1)[..., None]
    t = t * (1 - j) + _lin(junta) * (0.85 + 0.3 * man)[..., None] * j
    return np.clip(t, 0, 1) ** (1 / 2.2), ndi.gaussian_filter(alt, 0.7, mode="wrap")


def cunhal(n, cor, junta, semente=51):
    """Silhares do cunhal (u = 0 é o canto): pedra a pedra com o seu tom, faces picadas e côncavas, arestas gastas e juntas claras
    comidas (fa136, 046)."""
    return _silhares(n, METROS_CUNHAL, [(FIADA, c) for c in CUNHAL], cor, junta, 0.010, 0.13, semente, gasto=0.034, grao=1.5, rude=1.0)


def terreiro(n, metros, terra, laje, semente=91):
    """Terreiro norte (c092, ortofoto): terra batida castanho-avermelhada com lajes de grés gastas e soltas, de 0,15 a 0,6 m, meio
    tapadas pela terra, sem fiadas nem junta desenhada. Só pormenor miúdo: as manchas largas vêm da cor por vértice."""
    USADAS.add("rock_01")
    rng = np.random.default_rng(semente)
    px = n / metros
    m = int((metros / 0.36) ** 2)
    P = rng.random((m, 2)) * n
    from scipy.spatial import cKDTree
    Q = np.concatenate([P + (i * n, j * n) for i in (-1, 0, 1) for j in (-1, 0, 1)])
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    # bordos ondulados e lajes mais compridas do que largas
    w1, w2 = ((_fbm_periodico(n, semente + k, base=int(metros * 3), oit=4) - 0.5) * 0.22 * px for k in (1, 2))
    d, i = cKDTree(Q).query(np.stack([yy + w1, xx + w2], -1).reshape(-1, 2), k=2)
    b = ((d[:, 1] - d[:, 0]) / px).reshape(n, n)
    i = (i[:, 0] % m).reshape(n, n)
    ve = rng.uniform(-0.05, 0.26, m)[i]                               # quanto a terra tapa cada laje: muitas nem se veem
    gr = _fbm_periodico(n, semente + 5, base=int(metros * 8), oit=4)
    v = _passo(b, ve + 0.10 * (gr - 0.3), ve + 0.10 * (gr - 0.3) + 0.05) * (ve < 0.17)
    gl, _gc, _gr = _grao(int(round(1.5 * px)))
    q = gl.shape[0]
    g1 = gl[(yy.astype(int) + rng.integers(0, q, m)[i]) % q, (xx.astype(int) + rng.integers(0, q, m)[i]) % q]
    fino = _fbm_periodico(n, semente + 6, base=int(metros * 22), oit=3)
    tom = np.exp(rng.normal(0, 0.09, m))[i]
    te = _lin(terra) * ((0.80 + 0.40 * gr) * (0.72 + 0.56 * fino))[..., None]
    la = _lin(laje) * (tom * (0.5 + 0.5 * g1) * (0.85 + 0.30 * gr))[..., None]
    # nenhuma laje sai limpa: a terra fica-lhe agarrada, umas mais do que outras
    v = v * rng.uniform(0.30, 0.75, m)[i] * (0.55 + 0.9 * fino)
    t = te * (1 - v[..., None]) + la * v[..., None]
    pe = np.zeros((n, n))                                              # pedrinhas soltas, claras e escuras
    c = rng.integers(0, n, (int(metros ** 2 * 14), 2))
    pe[c[:, 0], c[:, 1]] = rng.choice([-1.0, 1.0], len(c), p=[0.4, 0.6])
    pe = ndi.gaussian_filter(pe, 0.013 * px, mode="wrap")
    t = t * (1 + 0.40 * np.clip(pe / np.abs(pe).max() * 1.6, -1, 1))[..., None]
    med = ndi.gaussian_filter(t.mean(2), 1.2 * px, mode="wrap")        # sem manchas que denunciem o mosaico
    t = t * (t.mean() / med)[..., None]
    return np.clip(t, 0, 1) ** (1 / 2.2), ndi.gaussian_filter(0.5 + 0.22 * v + 0.12 * gr + 0.10 * fino, 0.8, mode="wrap")


def tijolo(n, cor, junta, semente=61):
    """Tijolo de 22 × 11 cm em fiadas desencontradas; a imagem cobre 1,76 m."""
    m = 1.76
    linhas = [(0.11, [0.22] * 8 if k % 2 else [0.11] + [0.22] * 7 + [0.11]) for k in range(16)]
    return _silhares(n, m, linhas, cor, junta, 0.008, 0.10, semente, gasto=0.008, grao=0.5)


def tijolo_grande(n, cor, junta, semente=62):
    """Ladrilho de 28 × 14 cm do muro do terreiro norte (fotografia do Tiago, 004); a imagem cobre 2,24 m."""
    linhas = [(0.14, [0.28] * 8 if k % 2 else [0.14] + [0.28] * 7 + [0.14]) for k in range(16)]
    return _silhares(n, 2.24, linhas, cor, junta, 0.005, 0.09, semente, gasto=0.005, grao=0.4)


def taipa(n, metros, cor, falha, semente=71):
    """Reboco ocre sobre taipa (020, fa136, fa151): manchas largas deitadas, umas mais claras e outras húmidas, os taipais mal se leem, e falhas
    irregulares em cachos onde o reboco caiu. Nada corre na vertical."""
    px = n / metros
    a = _fbm_periodico(n, semente, base=max(2, int(metros * 0.5)), oit=5)
    faixa = np.tile(_fbm_periodico(n, semente + 2, base=2, oit=5)[::2], (2, 1))                       # o dobro da frequência na vertical
    fino = _fbm_periodico(n, semente + 1, base=int(metros * 16), oit=3)
    med = _fbm_periodico(n, semente + 3, base=int(metros * 3), oit=4)
    hum = _passo((faixa - faixa.mean()) / faixa.std(), 0.0, 2.6)
    cla = _passo((a.mean() - a) / a.std(), 0.9, 2.2)
    t = _lin(cor) * ((0.76 + 0.30 * a + 0.18 * med) * (0.90 + 0.20 * fino) * (1 - 0.20 * hum) * (1 + 0.16 * cla))[..., None]
    t = t * (1 - 0.10 * hum[..., None] * np.array([1.0, 0.6, 0.35]))
    # juntas dos taipais a cada 0,85 m, onduladas e interrompidas
    y = np.arange(n)[:, None] / px + 0.10 * (med - 0.5)
    nt = max(1, round(metros / 0.85))
    dj = np.abs((y * nt / metros + 0.5) % 1 - 0.5) * metros / nt
    t = t * (1 - 0.13 * np.clip(1 - dj / 0.025, 0, 1) * _passo(faixa, 0.45, 0.65))[..., None]
    # falhas: ruído de bordo picado, só dentro de cachos largos
    f = 0.55 * _fbm_periodico(n, semente + 4, base=int(metros * 2.2), oit=6) + 0.45 * np.tile(_fbm_periodico(n, semente + 6, base=int(metros * 1.4), oit=6)[::2], (2, 1))
    f = f + 0.35 * (_fbm_periodico(n, semente + 5, base=2, oit=2) - 0.5)
    q = np.quantile(f, 0.976)
    m = _passo(f, q, q + 0.02)[..., None]
    t = t * (1 - m) + _lin(falha) * (0.6 + 0.8 * fino)[..., None] * m
    return np.clip(t, 0, 1) ** (1 / 2.2), ndi.gaussian_filter(0.6 + 0.08 * fino + 0.08 * med - 0.30 * m[..., 0], 1.0, mode="wrap")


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
