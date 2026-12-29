"""Granito de Montalegre: silharia de fiadas desiguais (torres e cerca), alvenaria poligonal (barbacã e muros secos) e grão sem
juntas (peças de cantaria soltas). As funções de base vêm da pedra do Lindoso (volta 8); cada uma devolve (cor sRGB 0-1, relevo),
com a linha 0 em baixo, repete sem costura e tem a média de cor pedida."""
import numpy as np
from scipy import ndimage as ndi

from kit.silhares import _fbm_periodico, _grao

def fbm(n, semente, metros, tam, oit=4):
    """Ruído periódico normalizado (média 0, desvio 1) com manchas de c. `tam` metros."""
    m = _fbm_periodico(n, semente, base=max(1.0, 0.32 * metros / tam), oit=oit)
    return (m - m.mean()) / m.std()


def edt(m, orla):
    """Distância (px) ao falso mais próximo, periódica até `orla` px."""
    return ndi.distance_transform_edt(np.pad(m, orla, mode="wrap"))[orla:-orla, orla:-orla]


def media(t, cor):
    """Textura linear -> sRGB com a cor média (linear) pedida."""
    for _ in range(3):
        t = np.clip(t * (np.array(cor) ** 2.2 / t.reshape(-1, 3).mean(0)), 0, 1)
    return t ** (1 / 2.2)


def crosta(n, metros, semente, fr, tam, zona=2.0, pedra=None, fio=0.25, rend=0.6):
    """Máscara 0–1 de líquen: placas de c. `tam` m, de bordo nítido e recortado, juntas em zonas de c. `zona` m e (com
    `pedra`, um número ao acaso por pedra) mais numa pedra do que na do lado. `fr` = fração da área."""
    m = fbm(n, semente, metros, tam, 5) + 0.9 * fbm(n, semente + 1, metros, zona, 2)
    if pedra is not None:
        m = m + 0.7 * pedra
    a = np.clip((m - np.quantile(m, 1 - fr)) / fio + 0.5, 0, 1)
    fino = fbm(n, semente + 2, metros, 0.025, 2)               # a placa é rendilhada por dentro
    return a * np.clip(1 - rend * np.clip(0.45 * fino + 0.1, 0, 1), 0, 1)


def por(t, cor, a, gra=None):
    c = np.array(cor) ** 2.2 * (1 if gra is None else gra[..., None])
    return t * (1 - a[..., None]) + c * a[..., None]


def bordo_gasto(cel, d1, raio, orla, k_m):
    """Distância (m) ao bordo de cada pedra com os cantos arredondados pelo `raio` dela (negativa fora da pedra). `d1` é a
    distância ao limite da célula; o raio nunca passa de 45 % da meia largura da pedra."""
    larg = ndi.maximum(d1, cel, np.arange(len(raio)))
    ra = np.minimum(raio, 0.45 * larg)[cel]
    miolo = np.pad(d1 > ra, orla, mode="wrap")
    d2, (i, j) = ndi.distance_transform_edt(~miolo, return_indices=True)
    outra = np.pad(cel, orla, mode="wrap")[i, j][orla:-orla, orla:-orla] != cel
    d2 = d2[orla:-orla, orla:-orla] / k_m
    return np.where(d1 > ra, d1, np.where(outra, -0.05, ra - d2))


def grao_px(n, semente, sig):
    g = ndi.gaussian_filter(np.random.default_rng(semente).normal(0, 1, (n, n)), sig, mode="wrap")
    return g / g.std()


def fiadas(n, metros, fiada, comp, semente, calcos=0.06):
    """Células da silharia: fiadas de altura desigual, silhares de comprimento desigual com mata-juntas, alguns partidos."""
    r = np.random.default_rng(semente)
    k_m = n / metros
    hs = []
    while sum(hs) < metros - 0.5 * fiada[0]:
        hs.append(r.uniform(*fiada))
    ys = np.round(np.concatenate([[0], np.cumsum(hs)]) * n / sum(hs)).astype(int)
    cel, k = np.zeros((n, n), int), 0
    juntas_ant = np.array([-9.0])
    for y0, y1 in zip(ys[:-1], ys[1:]):
        melhor = None
        for _ in range(12):                                    # mata-juntas: a fiada de cima evita os prumos da de baixo
            ws = []
            while sum(ws) < metros - 0.5 * comp[0]:
                ws.append(comp[0] + (comp[1] - comp[0]) * r.beta(1.6, 2.2))
            xs = np.cumsum(ws) * metros / sum(ws) + r.uniform(0, metros)
            d = np.abs((xs[:, None] - juntas_ant[None] + metros / 2) % metros - metros / 2).min(1)
            s = np.minimum(d, 0.12).mean()
            if melhor is None or s > melhor[0]:
                melhor = (s, xs, ws)
        xs = melhor[1]
        juntas_ant = xs % metros
        px = np.round(xs * k_m).astype(int)
        for a, b in zip(np.concatenate([[px[-1] - n], px[:-1]]), px):
            ix = np.arange(a, b) % n
            cel[np.ix_(np.arange(y0, y1), ix)] = k
            q, larg = r.random(), b - a
            if q < calcos * 0.5 and larg > 0.45 * k_m:         # partido ao baixo
                cel[np.ix_(np.arange(y0 + int((y1 - y0) * r.uniform(0.4, 0.6)), y1), ix)] = k + 1
                k += 1
            elif q < calcos and larg > 0.45 * k_m:             # calço estreito
                cel[np.ix_(np.arange(y0, y1), ix[:int(r.uniform(0.11, 0.17) * k_m)])] = k + 1
                k += 1
            k += 1
    return cel, k + 1


def poligonos(n, metros, tam, semente):
    """Células de alvenaria poligonal sem fiadas: pedras de c. `tam` (min, max) m, de tamanhos misturados (diagrama de
    potências periódico), com lados direitos."""
    r = np.random.default_rng(semente)
    P, R = np.zeros((0, 2)), np.zeros(0)
    area = metros ** 2
    raios = np.sort(tam[0] / 2 + (tam[1] - tam[0]) / 2 * r.beta(1.5, 1.8, int(area / (np.mean(tam) ** 2 * 0.55))))[::-1]
    for ra in raios:
        for _ in range(40):
            p = r.uniform(0, metros, 2)
            d = np.hypot(*((P - p + metros / 2) % metros - metros / 2).T) if len(P) else np.ones(1) * 9
            if (d > 0.86 * (R + ra if len(R) else ra)).all():
                P, R = np.vstack([P, p]), np.append(R, ra)
                break
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5) / n * metros
    melhor, cel = np.full((n, n), 9e9), np.zeros((n, n), int)
    for i, (y, x) in enumerate(P):
        d = ((yy - y + metros / 2) % metros - metros / 2) ** 2 * 1.35 + ((xx - x + metros / 2) % metros - metros / 2) ** 2 - R[i] ** 2
        q = d < melhor
        melhor[q], cel[q] = d[q], i
    return cel, len(P)


def assentar(cel, k, n, metros, cor, semente, desvio=0.13, junta=0.014, raio=0.045, onda=0.03, junta_cor=(0.22, 0.21, 0.19), branco=0.05,
             tam_branco=0.10, cor_branco=(0.90, 0.885, 0.84), miudo=0.0, preto=0.04, amarelo=0.01, ferrugem=0.03, manchas=0.12, escorr=0.0,
             almofada=0.05, bisel=0.028, aresta=0.20):
    """Pedras de cantos gastos a partir das células: junta escura e funda, face picada de grão grosso, tom e tinta de cada pedra
    (algumas cor de ferrugem), manchas largas e líquen em placas miúdas. Devolve (cor, relevo)."""
    r = np.random.default_rng(semente + 500)
    k_m = n / metros
    k = k - 1
    yy, xx = np.mgrid[0:n, 0:n]
    wy = (onda * 0.5 * fbm(n, semente + 1, metros, 1.3, 2) + 0.004 * fbm(n, semente + 2, metros, 0.12, 3)) * k_m
    wx = (onda * 0.3 * fbm(n, semente + 3, metros, 0.6, 2) + 0.004 * fbm(n, semente + 4, metros, 0.12, 3)) * k_m
    cel = cel[(yy + wy.astype(int)) % n, (xx + wx.astype(int)) % n]
    dentro = np.ones((n, n), bool)
    for ax in (0, 1):
        dentro &= (cel == np.roll(cel, 1, ax)) & (cel == np.roll(cel, -1, ax))
    orla = int(0.6 * k_m)
    d1 = edt(dentro, orla) / k_m
    ra = raio * np.clip(1 + 0.45 * r.normal(0, 1, k + 1), 0.35, 2.0)         # cada pedra com os cantos mais ou menos gastos
    s = bordo_gasto(cel, d1, ra, orla, k_m) - junta / 2 * np.clip(1 + 0.45 * fbm(n, semente + 11, metros, 0.35, 3), 0.3, 2.2)
    pedra = np.clip(s / 0.006 + 0.5, 0, 1)
    perfil = np.clip(s / bisel, 0, 1) ** 0.6
    # face picada: grão da foto de granito (um pedaço por pedra), cristais e covas do pico
    lado = int(round(1.5 * k_m))
    gl, gc, gr = _grao(lado)
    ox, oy = r.integers(0, lado, k + 1)[cel], r.integers(0, lado, k + 1)[cel]
    iy, ix = (yy + oy) % lado, (xx + ox) % lado
    g1, g2, g3 = grao_px(n, semente + 5, 0.8), grao_px(n, semente + 6, 0.009 * k_m), fbm(n, semente + 7, metros, 0.10, 3)
    covas = np.clip((g2 - 1.1) / 0.8, 0, 1)
    gra = (1 + 0.5 * (gl[iy, ix] - 1)) * (1 + 0.075 * g1) * (1 - 0.26 * covas) * (1 + 0.05 * g3)
    tom = np.exp(r.normal(0, desvio, k + 1))
    quente = np.clip(r.normal(0.004, 0.016, k + 1), -0.012, 0.045)
    tinta = np.stack([1 + quente, np.ones(k + 1), 1 - 1.7 * quente], 1)
    fer = r.random(k + 1) < ferrugem
    tinta[fer] = 1 + (np.array([1.09, 0.955, 0.79]) - 1) * r.uniform(0.25, 0.95, (int(fer.sum()), 1))
    t = np.ones((n, n, 3)) * (np.array(cor) ** 2.2) * (tom[cel] * gra)[..., None] * tinta[cel] * (1 + 0.3 * (gc[iy, ix] - 1))
    larga, media_ = fbm(n, semente + 8, metros, 2.2, 2), fbm(n, semente + 9, metros, 0.7, 3)
    t *= np.exp(manchas * larga + 0.06 * media_)[..., None]
    if escorr:
        e = ndi.gaussian_filter1d(grao_px(n, semente + 10, 0.05 * k_m), 0.9 * k_m, axis=0, mode="wrap")
        t *= (1 - escorr * np.clip(e / e.std() - 0.7, 0, 1.5) / 1.5)[..., None]
    t *= (1 - aresta + aresta * np.clip(s / 0.022, 0, 1))[..., None]    # aresta gasta e suja
    lp = r.normal(0, 1, k + 1)[cel]
    for j, (fr, c, f, tam) in enumerate(((preto, (0.27, 0.26, 0.25), 0.60, 0.05), (amarelo, (0.66, 0.58, 0.33), 0.45, 0.06),
                                         (branco, cor_branco, 0.80, tam_branco), (miudo, cor_branco, 0.75, 0.028))):
        if fr:
            t = por(t, c, crosta(n, metros, semente + 20 + 5 * j, fr, tam, 1.8, lp if j >= 2 else None) * f, 0.6 + 0.4 * gra)
    jc = np.array(junta_cor) ** 2.2 * (1 + 0.35 * np.clip(g3, -1.5, 2))[..., None]
    t = t * pedra[..., None] + jc * (1 - pedra[..., None])
    alt = pedra * (0.72 * perfil + almofada * np.clip(s / 0.15, 0, 1) ** 0.6) + 0.045 * g1 - 0.13 * covas + 0.05 * g3 + 0.12 * gr[iy, ix]
    alt += pedra * 0.10 * r.normal(0, 1, k + 1)[cel]           # umas pedras um pouco mais salientes do que outras
    return media(t, cor), ndi.gaussian_filter(alt, 0.7, mode="wrap")


def granito(n, metros, cor, semente, grao=0.12, branco=0.05, preto=0.06, laranja=0.045, tam=0.06):
    """Granito aparelhado de grão grosso (espigueiros, fotos 138 e 149; cunhais): feldspato claro e rosado, quartzo cinzento e
    mica preta em cristais de 4–10 mm, manchas largas e líquen branco, negro e amarelo-alaranjado."""
    r = np.random.default_rng(semente)
    k_m = n / metros
    a, b = grao_px(n, semente, max(0.6, 0.0032 * k_m)), grao_px(n, semente + 1, max(0.6, 0.0026 * k_m))
    m1, m2 = fbm(n, semente + 2, metros, 0.9, 3), fbm(n, semente + 3, metros, 0.16, 3)
    t = np.ones((n, n, 3)) * np.array(cor) ** 2.2 * ((1 + grao * a) * np.exp(0.08 * m1 + 0.05 * m2))[..., None]
    t = por(t, (0.80, 0.68, 0.60), np.clip((a - 1.0) / 0.5, 0, 1) * 0.45)
    t = por(t, (0.20, 0.19, 0.19), np.clip((b - 1.35) / 0.4, 0, 1) * 4.0 * grao)
    fer = np.clip((fbm(n, semente + 4, metros, 0.5, 3) - 1.2) / 0.8, 0, 1)
    t *= 1 - fer[..., None] * np.array([0.0, 0.10, 0.22])
    gra = 1 + grao * a
    t = por(t, (0.24, 0.23, 0.22), crosta(n, metros, semente + 10, preto, tam, 0.8) * 0.55, gra)
    t = por(t, (0.84, 0.84, 0.80), crosta(n, metros, semente + 15, branco, tam, 0.8) * 0.60, gra)
    t = por(t, (0.72, 0.53, 0.27), crosta(n, metros, semente + 20, laranja, tam, 0.8, rend=0.9) * 0.45, gra)
    covas = np.clip((-a - 1.0) / 0.6, 0, 1)
    alt = 0.16 * a - 0.35 * covas + 0.5 * m2
    return media(t, cor), ndi.gaussian_filter(alt, 0.6, mode="wrap")


# ---------------------------------------------------------------- as texturas da maqueta (metros por repetição, cor média neutra)

COR = (0.76, 0.755, 0.745)      # média das texturas de pedra; o tom de cada elemento vem da cor por vértice


def torre(n=2048, metros=8.0):
    """Menagem e torres: fiadas de 0,35 a 0,50 m, silhares de 0,4 a 1,2 m, junta fina pouco mais escura."""
    cel, k = fiadas(n, metros, (0.32, 0.50), (0.30, 1.20), 41, calcos=0.16)
    return assentar(cel, k, n, metros, COR, 41, desvio=0.125, junta=0.010, raio=0.038, onda=0.050, junta_cor=(0.50, 0.485, 0.455), branco=0.09, miudo=0.07,
                    preto=0.06, amarelo=0.012, ferrugem=0.06, manchas=0.05, aresta=0.11)


def miuda(n=2048, metros=7.0):
    """Cerca e torres S e SO: pedra mais miúda e irregular, junta mais funda e escura."""
    cel, k = fiadas(n, metros, (0.30, 0.52), (0.28, 0.95), 57, calcos=0.24)
    return assentar(cel, k, n, metros, COR, 57, desvio=0.14, junta=0.014, raio=0.055, onda=0.060, junta_cor=(0.44, 0.425, 0.39), branco=0.09, miudo=0.06,
                    preto=0.08, amarelo=0.015, ferrugem=0.05, manchas=0.05, aresta=0.13)


def poligonal(n=1536, metros=6.0):
    """Barbacã nova: pedras poligonais de 0,3 a 0,65 m, sem fiadas, junta de 1 a 2 cm sem argamassa."""
    cel, k = poligonos(n, metros, (0.17, 0.54), 71)
    return assentar(cel, k, n, metros, COR, 71, desvio=0.15, junta=0.012, raio=0.030, onda=0.022, junta_cor=(0.42, 0.405, 0.375), branco=0.04, miudo=0.03,
                    preto=0.02, amarelo=0.004, ferrugem=0.07, manchas=0.03)


def seca(n=1024, metros=4.0):
    """Pedra seca miúda e tosca (rodas, alicerces, muros baixos)."""
    cel, k = poligonos(n, metros, (0.13, 0.46), 83)
    return assentar(cel, k, n, metros, COR, 83, desvio=0.17, junta=0.026, raio=0.05, onda=0.03, junta_cor=(0.25, 0.24, 0.21), branco=0.10, miudo=0.03,
                    preto=0.07, amarelo=0.02, ferrugem=0.03, manchas=0.04)


def grao(n=1024, metros=3.0):
    """Granito sem juntas, para as peças soltas (merlões, mísulas, aduelas, lajes, blocos)."""
    return granito(n, metros, COR, 97, grao=0.09, branco=0.08, preto=0.09, laranja=0.02, tam=0.07)


def clara(n=512, metros=3.0):
    """Granito claro serrado (capeamento da barbacã, argamassa das cumeeiras): quase liso, sem juntas."""
    return granito(n, metros, (0.93, 0.92, 0.895), 131, grao=0.035, branco=0.0, preto=0.03, laranja=0.012, tam=0.06)


def guardado(nome, faz):
    """Texturas guardadas em saida/ enquanto a função e as de base não mudarem (são o passo mais lento)."""
    import hashlib
    import inspect
    from pathlib import Path
    from kit.fotos import USADAS
    fonte = Path(__file__).read_text().split("# ---------------------------------------------------------------- as texturas")[0] + inspect.getsource(faz)
    h = hashlib.md5(fonte.encode()).hexdigest()[:10]
    p = Path(__file__).resolve().parents[1] / "saida" / f"tex-{nome}-{h}.npz"
    if not p.exists():
        p.parent.mkdir(exist_ok=True)
        for velho in p.parent.glob(f"tex-{nome}-*.npz"):
            velho.unlink()
        a, b = faz()
        np.savez(p, a=a.astype(np.float32), b=b.astype(np.float32))
    q = np.load(p)
    USADAS.add("rock_01")
    return q["a"].astype(float), q["b"].astype(float)


def ferrugem(n=512, metros=2.0):
    """Aço corten: laranja-castanho com manchas largas suaves, escorridos finos na vertical e grão miúdo."""
    m, f, g = fbm(n, 5, metros, 0.5, 3), fbm(n, 6, metros, 0.05, 3), grao_px(n, 7, 0.7)
    e = ndi.gaussian_filter1d(grao_px(n, 8, 5), 60, axis=0, mode="wrap")
    v = np.exp(0.10 * m + 0.06 * f + 0.05 * g + 0.10 * e / e.std())
    q = 0.05 * m + 0.03 * f
    t = np.array(COR) ** 2.2 * v[..., None] * np.stack([1 + q, np.ones((n, n)), 1 - 1.5 * q], 2)
    return media(t, COR), 0.05 * g + 0.10 * f


def madeira(n=512, metros=2.0):
    """Tábua gasta pelo tempo: veios ao longo de u, alguns nós e fendas finas."""
    r = grao_px(n, 21, 0.9)
    veio = ndi.gaussian_filter1d(r, 40, axis=1, mode="wrap")
    fino = ndi.gaussian_filter1d(grao_px(n, 22, 0.6), 14, axis=1, mode="wrap")
    larga = ndi.gaussian_filter1d(grao_px(n, 23, 6), 70, axis=1, mode="wrap")
    veio, fino, larga = (a / a.std() for a in (veio, fino, larga))
    fenda = np.clip(-veio - 1.9, 0, 1)
    v = np.exp(0.10 * veio + 0.08 * fino + 0.07 * larga) * (1 - 0.5 * fenda)
    t = np.array(COR) ** 2.2 * v[..., None] * np.stack([1 + 0.012 * larga, np.ones((n, n)), 1 - 0.02 * larga], 2)
    return media(t, COR), 0.14 * veio + 0.08 * fino - 0.5 * fenda


def telha(n=1024, metros=4.0):
    """Telha de canudo do kit com 20 canudos e 10 fiadas em 4 m: 0,20 m de eixo a eixo e fiadas de 0,40 m."""
    from kit.telhas import textura_telha_canudo
    return textura_telha_canudo((0.93, 0.56, 0.40), n=n, canais=20, fiadas=10, semente=11, liquen=0.05, sujidade=0.30, escura=0.05)


def chao_relva(n=1024, metros=8.0):
    from kit.solo import textura_relva_fina
    t, a = textura_relva_fina(n=n, metros=metros)
    return np.clip(t / t.reshape(-1, 3).mean(0) * 0.70, 0, 1), a


def chao_encosta(n=1024, metros=8.0):
    from kit.solo import textura_erva_fina
    t, a = textura_erva_fina(n=n, metros=metros)
    return np.clip(t / t.reshape(-1, 3).mean(0) * 0.66, 0, 1), a


def chao_terra(n=1024, metros=6.0):
    from kit.solo import textura_saibro_fino
    t, a = textura_saibro_fino(n=n, metros=metros)
    return np.clip(t / t.reshape(-1, 3).mean(0) * 0.74, 0, 1), a


def chao_calcada(n=1024, metros=4.0):
    from kit.solo import textura_calcada_fiadas
    t, a = textura_calcada_fiadas(n=n, metros=metros)
    return np.clip(t / t.reshape(-1, 3).mean(0) * 0.76, 0, 1), a


def chao_lajes(n=1024, metros=3.6):
    from kit.solo import textura_lajes_retas
    t, a = textura_lajes_retas(n=n, metros=metros)
    return np.clip(t / t.reshape(-1, 3).mean(0) * 0.78, 0, 1), a
