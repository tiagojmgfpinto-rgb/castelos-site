"""Silharia pedra a pedra e materiais do castelo de Melgaço.

Cada silhar é uma cara própria, com as arestas quebradas até ao fundo da junta (4 cm); atrás passa um pano escuro que
faz as juntas. A textura é só o grão do granito, com mais ou menos líquen; o tom de cada pedra vai na cor por vértice."""
import math
from pathlib import Path

import numpy as np
import shapely

from kit import fotos
from kit.chao_blender import pfbm
from kit.geometria import normais
from kit.materiais import material
from kit.texturas import imagem

from .comum import Malha, degrau, fbm3

CACHE = Path(__file__).resolve().parents[1] / "saida" / "cache"
FUNDO = 0.035          # profundidade das juntas
REENTRA = -0.008         # o mais que uma pedra recua em relação ao plano do pano
METROS = 4.0           # o que cada imagem cobre
MEDIA = 0.78           # média de referência das texturas (a cor por vértice não passa de 1 no glTF)
MEDIAS = {"granito": 0.90, "granito_liquen": 0.72, "granito_velho": 0.76}   # a de cada uma: quanto mais líquen, mais folga para o branco
PEDRAS = ["granito", "granito_liquen", "granito_velho"]
MATERIAIS = PEDRAS + ["junta", "sombra", "terra_topo", "rocha_adarve", "granito_claro"]


def _manchas(n, metros, tam, semente, parte, orla=0.06, oit=5):
    s, tot, a, c = np.zeros((n, n)), 0.0, 1.0, max(3, round(metros / tam))
    for o in range(oit):
        if c * 2 ** o > n // 2:
            break
        s, tot, a = s + a * (pfbm(n, int(c * 2 ** o), semente + 97 * o, 1) - 0.5), tot + a, a * 0.66
    s = s / tot
    lim = np.quantile(s[::3, ::3], 1 - parte)
    return degrau(s, lim - orla * 0.5, lim + orla)


def _granito(n, media, branco, escuro, semente):
    """Granito de grão médio, com um pouco da fotografia rock_01 (Poly Haven, CC0), sem cor, e placas de líquen branco e
    preto de contorno roído. A cor média fica em `media`."""
    from PIL import Image
    from scipy import ndimage as ndi
    cache = CACHE / f"granito-{n}-{media}-{branco}-{escuro}-{semente}-4.npz"
    fotos.USADAS.add("rock_01")
    if cache.exists():
        d = np.load(cache)
        return d["t"] / 255.0, d["a"].astype(float)
    k = 3
    lado = n // k + 1

    def abrir(nome, modo):
        g = np.asarray(Image.open(fotos.PASTA / nome).convert(modo).resize((lado, lado), Image.LANCZOS), float)
        g = np.tile((g.mean(2) if g.ndim == 3 else g) / 255, (k, k)).astype(np.float32)
        return np.asarray(Image.fromarray(g).resize((n, n), Image.BILINEAR), float)

    larga = lambda a: ndi.gaussian_filter(a, n / 40, mode="wrap")   # noqa: E731
    g = abrir("rock_01_cor.jpg", "RGB")
    g = g / larga(g) - 1
    px = METROS / n
    grao = pfbm(n, int(METROS / 0.035), semente + 11, 3) - 0.5       # cristais e picado
    nodoa = pfbm(n, int(METROS / 0.30), semente + 12, 4) - 0.5
    t = 1 + 0.22 * g + 0.45 * grao + 0.13 * nodoa
    t = np.repeat(np.clip(t, 0.5, 1.4)[..., None], 3, 2)
    onde = degrau(pfbm(n, 4, semente + 9, 3), 0.33, 0.62)
    pr = np.maximum(_manchas(n, METROS, 0.55, semente + 3, escuro), _manchas(n, METROS, 0.12, semente + 4, escuro * 0.6)) * 0.55
    br = np.maximum(_manchas(n, METROS, 0.38, semente, branco * 0.7, 0.025, 7), _manchas(n, METROS, 0.09, semente + 1, branco * 0.6, 0.03)) * (0.25 + 0.75 * onde)
    for w, cor in ((pr, (0.60, 0.60, 0.60)), (br * 0.92, (1.55, 1.58, 1.56))):
        t = t * (1 - w[..., None]) + np.array(cor) * (0.80 + 0.20 * t) * w[..., None]
    alt = (grao * 0.04 + nodoa * 0.05) * (px / 0.004) + 0.01 * br
    t = np.clip(t / t.mean() * media, 0, 1)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, t=(t * 255).round().astype(np.uint8), a=alt.astype(np.float32))
    return t, alt


def _terra(n):
    """Terra com areão e palhinhas para o topo dos muros; média MEDIA."""
    a = pfbm(n, 9, 401, 5) - 0.5
    b = pfbm(n, 90, 402, 3) - 0.5
    pedras = _manchas(n, METROS, 0.10, 403, 0.10, 0.05, 3)
    t = 1 + 0.5 * a + 0.5 * b + 0.16 * pedras
    t = np.repeat(np.clip(t, 0.5, 1.35)[..., None], 3, 2)
    return np.clip(t / t.mean() * MEDIA, 0, 1), 0.06 * b + 0.05 * a + 0.05 * pedras


def _rocha_adarve(n):
    """Granito escuro coberto de musgo castanho miúdo, com pintas de líquen branco (fotografias 90 e 91). Traz a cor."""
    g, _ = _granito(n, 0.72, 0.05, 0.10, 31)
    g = g / g.mean()
    onde = pfbm(n, 6, 431, 4) - 0.5
    fino = pfbm(n, int(METROS / 0.05), 432, 3) - 0.5
    mus = degrau(1.1 * onde + 0.9 * fino, -0.06, 0.03)[..., None]
    pinta = np.maximum(_manchas(n, METROS, 0.05, 433, 0.07, 0.03, 3), _manchas(n, METROS, 0.09, 434, 0.05, 0.05, 5))[..., None] * (1 - 0.6 * mus)
    t = np.array([0.60, 0.585, 0.56]) * g
    t = t * (1 - 0.85 * mus) + np.array([0.375, 0.325, 0.25]) * (1 + 1.8 * fino[..., None]) * 0.85 * mus
    t = t * (1 - 0.6 * pinta) + np.array([0.80, 0.79, 0.76]) * 0.6 * pinta
    return np.clip(t, 0.05, 1), 0.10 * fino + 0.02 * onde


def fazer_materiais():
    for nome, br, es, sem in (("granito", 0.05, 0.10, 31), ("granito_liquen", 0.22, 0.12, 47), ("granito_velho", 0.10, 0.30, 63)):
        T, A = _granito(1024, MEDIAS[nome], br, es, sem)
        Malha.ESCALA[nome] = MEDIA / MEDIAS[nome]
        nm = imagem(nome + "_n", normais(A, 5.0))
        material(nome, (1, 1, 1), 0.93, imagem(nome, T), normal=nm, forca=0.6, vcor=True)
        if nome == "granito_liquen":
            # o mesmo granito coberto de líquen claro, para o pano de fora a N e NE (M06): menos contraste, quase todo no branco
            Malha.ESCALA["granito_claro"] = MEDIA / 0.975
            material("granito_claro", (1, 1, 1), 0.93, imagem("granito_claro", np.clip(0.975 + 0.40 * (T - T.mean()), 0, 1)), normal=nm, forca=0.6, vcor=True)
    material("junta", (1, 1, 1), 1.0, None, vcor=True)
    T, A = _rocha_adarve(1024)
    material("rocha_adarve", (1, 1, 1), 1.0, imagem("rocha_adarve", T), normal=imagem("rocha_adarve_n", normais(A, 5.0)), forca=0.7, vcor=True)
    T, A = _terra(512)
    material("terra_topo", (1, 1, 1), 1.0, imagem("terra_topo", T), normal=imagem("terra_topo_n", normais(A, 4.0)), forca=0.5, vcor=True)


# ---------------------------------------------------------------- aparelho


def fiadas(z0, z1, hmin, hmax, semente, ancoras=()):
    """Cotas das juntas horizontais, de z0 a z1, com alturas entre hmin e hmax e juntas certas nas âncoras."""
    r = np.random.default_rng(semente)
    lim = sorted({z0, z1, *[a for a in ancoras if z0 < a < z1]})
    out = [z0]
    for a, b in zip(lim[:-1], lim[1:]):
        k = max(1, int(round((b - a) / ((hmin + hmax) / 2))))
        h = r.uniform(hmin, hmax, k)
        out += list(a + np.cumsum(h) * (b - a) / h.sum())
    return np.array(out)


def partir(L0, L1, cmin, cmax, r, evitar=(), folga=0.12):
    """Juntas verticais de uma fiada, desencontradas das de baixo."""
    out = [L0]
    while out[-1] < L1 - 1e-6:
        for _ in range(8):
            s = out[-1] + r.uniform(cmin, cmax)
            if not len(evitar) or np.abs(np.asarray(evitar) - s).min() > folga:
                break
        if L1 - s < cmin * 0.7:
            s = L1
        out.append(min(s, L1))
    return np.array(out)


class Tons:
    """Tom de cada pedra: cor de base (sRGB, já com a textura) × paleta × variação, mais as manchas grandes do pano."""

    def __init__(self, base, desvio=0.055, paleta=None, mancha=0.10, escala=2.6, semente=1, liquen=0.3, velho=0.15, pintar=None):
        self.base = np.asarray(base, float) / MEDIA
        self.desvio, self.mancha, self.escala, self.semente = desvio, mancha, escala, semente
        self.paleta = paleta or [((1, 1, 1), 5), ((1.03, 1.0, 0.955), 3), ((0.98, 0.985, 1.01), 2), ((1.03, 0.98, 0.96), 1)]
        self.liquen, self.velho, self.pintar = liquen, velho, pintar
        p = np.array([w for _, w in self.paleta], float)
        self.p = p / p.sum()
        self.c = np.array([c for c, _ in self.paleta], float)

    def pedra(self, r, c3):
        k = self.c[r.choice(len(self.c), p=self.p)] * np.clip(r.normal(1, self.desvio), 0.78, 1.22)
        a = fbm3(*c3, 3.1, self.semente + 40, 2) + r.uniform(-0.16, 0.16)
        b = fbm3(*c3, 4.3, self.semente + 50, 2) + r.uniform(-0.16, 0.16)
        # o ruído anda entre 0,2 e 0,8: a parte com líquen (ou velha) sai do limiar
        mat = "granito_liquen" if a > 0.78 - 0.56 * self.liquen else "granito_velho" if b > 0.80 - 0.56 * self.velho else "granito"
        return k, mat

    def cor(self, P, k):
        P = np.atleast_2d(P)
        g = 1 + self.mancha * 2 * (fbm3(P[:, 0], P[:, 1], P[:, 2], self.escala, self.semente, 3) - 0.5) * 1.6
        c = self.base * k * g[:, None]
        return self.pintar(P, c) if self.pintar else c


def silhar(m, q, r, tons, s0, s1, z0, z1, d=0.0, junta=0.007, vivo=(False, False), tampo=0.0, malha=None, aresta=0.008,
           k=None, mat=None, fundo=FUNDO, desvio_uv=0.0):
    """Uma pedra retangular. vivo: lado que é aresta de um cunhal (chega ao limite, sem quebra). tampo: metros de cara
    de cima à vista (coroamentos). malha: passo da quadrícula da cara, para pintar pormenores na cor por vértice."""
    j = junta / 2
    a0, a1 = s0 + (0 if vivo[0] else j), s1 - (0 if vivo[1] else j)
    b0, b1 = z0 + j, z1 - j
    if a1 - a0 < 0.03 or b1 - b0 < 0.03:
        return
    e = min(aresta, 0.2 * (b1 - b0), 0.2 * (a1 - a0))
    jt = lambda: r.uniform(-0.3, 0.9) * e
    # cantos da cara (fr) e do fundo da junta (tr), no sentido s0z0, s1z0, s1z1, s0z1
    S = [a0, a1, a1, a0]
    Z = [b0, b0, b1, b1]
    es = [0 if vivo[0] else 1, 0 if vivo[1] else -1, 0 if vivo[1] else -1, 0 if vivo[0] else 1]
    ez = [1, 1, -1, -1]
    Sf = np.array([S[i] + es[i] * (e + jt()) for i in range(4)])
    Zf = np.array([Z[i] + ez[i] * (e + jt()) for i in range(4)])
    inc = np.clip(r.normal(0, 0.0045, 2), -0.005, 0.005)
    meio = ((a0 + a1) / 2, (b0 + b1) / 2)
    for i in range(4):
        if es[i] == 0:                               # no cunhal as pedras tocam-se: não se vê o céu pela junta
            Z[i] = Zf[i] = z1 if i > 1 else z0
    Df = np.array([d + inc[0] * np.sign(Sf[i] - meio[0]) + inc[1] * np.sign(Zf[i] - meio[1]) for i in range(4)])
    for i in range(4):
        if es[i] == 0:
            Df[i] = d
    P0 = q.pos(*[np.array([v]) for v in (*meio, d)])[0]
    kk, mt = tons.pedra(r, P0)
    k = kk if k is None else k
    mat = mat or mt
    if malha:
        nu, nv = max(1, int(math.ceil((a1 - a0) / malha))), max(1, int(math.ceil((b1 - b0) / malha)))
    else:
        nu = nv = 1
    u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
    u, v = u.ravel(), v.ravel()
    w = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], 1)
    SF, ZF, DF = w @ Sf, w @ Zf, w @ Df
    A = q.pos(SF, ZF, DF)
    n = q.nor(SF)
    t = q.tan(SF)
    # normais um pouco abertas nas arestas: a pedra lê-se boleada sem mais triângulos
    ab_s = np.where(u == 0, -1.0, np.where(u == 1, 1.0, 0)) * np.where(u < 0.5, 0.0 if vivo[0] else 0.13, 0.0 if vivo[1] else 0.13)
    ab_z = np.where(v == 0, -1.0, np.where(v == 1, 1.0, 0)) * 0.13
    N = n + t * ab_s[:, None] + np.array([0, 0, 1.0]) * ab_z[:, None]
    uv = np.column_stack([SF + desvio_uv, ZF]) / METROS
    ix = lambda i, l: l * (nu + 1) + i
    F = [(ix(i, l), ix(i + 1, l), ix(i + 1, l + 1), ix(i, l + 1)) for l in range(nv) for i in range(nu)]
    m.juntar(A, N, uv, tons.cor(A, k), F, mat)
    # flancos até ao fundo da junta
    cantos = [ix(0, 0), ix(nu, 0), ix(nu, nv), ix(0, nv)]
    Sb, Zb = np.array(S, float), np.array(Z, float)
    B = q.pos(Sb, Zb, np.array([d - fundo] * 4))
    fl = [i for i in range(4) if not (i == 1 and vivo[1]) and not (i == 3 and vivo[0]) and not (i == 2 and tampo)]
    dirs = [(0, -1), (1, 0), (0, 1), (-1, 0)]
    for i in fl:
        i2 = (i + 1) % 4
        curva = nu > 1 and np.linalg.norm(A[ix(nu // 2, 0)] - (A[ix(0, 0)] + (A[ix(nu, 0)] - A[ix(0, 0)]) * (nu // 2) / nu)) > 5e-4
        if i in (0, 2) and curva:                   # cara partida em curva: o flanco acompanha-a, sem fresta entre os dois
            g = np.linspace(Sb[i], Sb[i2], nu + 1)
            Af = A[[ix(c, 0 if i == 0 else nv) for c in (range(nu + 1) if i == 0 else range(nu, -1, -1))]]
            V = np.vstack([q.pos(g, np.full(nu + 1, Zb[i]), np.full(nu + 1, d - fundo)), Af])
            uvf = np.column_stack([np.tile(g, 2), np.concatenate([np.full(nu + 1, Zb[i]), np.full(nu + 1, Zf[i])])]) / METROS
            m.juntar(V, n[0] * 0.55 + np.array([0, 0, dirs[i][1]]), uvf, tons.cor(V, k) * np.repeat([0.80, 0.92], nu + 1)[:, None],
                     [(c, c + 1, nu + 2 + c, nu + 1 + c) for c in range(nu)], mat)
            continue
        V = np.array([B[i], B[i2], A[cantos[i2]], A[cantos[i]]])
        nn = n[0] * 0.55 + t[0] * dirs[i][0] + np.array([0, 0, dirs[i][1]])
        uvf = np.array([[Sb[i], Zb[i]], [Sb[i2], Zb[i2]], [Sf[i2], Zf[i2]], [Sf[i], Zf[i]]]) / METROS
        m.juntar(V, nn, uvf, tons.cor(V, k) * np.array([0.80, 0.80, 0.92, 0.92])[:, None], [(0, 1, 2, 3)], mat)
    if tampo:
        zt = b1 + r.uniform(-0.01, 0.02)
        T = np.vstack([A[cantos[3]], A[cantos[2]], q.pos(np.array([a1]), np.array([zt]), np.array([d - tampo]))[0],
                       q.pos(np.array([a0]), np.array([zt]), np.array([d - tampo]))[0]])
        uvt = np.array([[a0, 0], [a1, 0], [a1, tampo], [a0, tampo]]) / METROS + 0.37
        m.juntar(T, np.array([0, 0, 1.0]) + 0.15 * n[0], uvt, tons.cor(T, k), [(0, 1, 2, 3)], mat)
        # lados e tardoz da pedra de cima, para nada ficar oco
        for (p, p2), nn in (((T[2], T[1]), t[0]), ((T[0], T[3]), -t[0]), ((T[3], T[2]), -n[0])):
            zb = z0 - 0.02
            V = np.array([[p[0], p[1], zb], [p2[0], p2[1], zb], p2, p])
            larg = float(np.hypot(*(p2 - p)[:2]))
            uvf = np.array([[0, 0], [larg, 0], [larg, b1 - b0], [0, b1 - b0]]) / METROS
            m.juntar(V, nn, uvf, tons.cor(V, k) * 0.92, [(0, 1, 2, 3)], mat)


def recorte(m, q, r, tons, pol, d=0.0, fundo=FUNDO, k=None, mat=None, borda=0.7):
    """Pedra de contorno qualquer (s, z): aduelas, pedras cortadas por um vão."""
    if pol.geom_type != "Polygon":
        for g in getattr(pol, "geoms", []):
            recorte(m, q, r, tons, g, d, fundo, k, mat, borda)
        return
    if pol.is_empty or pol.area < 0.004:
        return
    c = np.array(shapely.geometry.polygon.orient(pol.simplify(0.004), 1.0).exterior.coords)[:-1]
    if len(c) < 3:
        return
    ce = np.array(pol.representative_point().coords[0])
    P0 = q.pos(np.array([ce[0]]), np.array([ce[1]]), np.array([d]))[0]
    kk, mt = tons.pedra(r, P0)
    k = kk if k is None else k
    mat = mat or mt
    A = q.pos(c[:, 0], c[:, 1], np.full(len(c), d))
    B = q.pos(c[:, 0], c[:, 1], np.full(len(c), d - fundo))
    n, t = q.nor(c[:, 0]), q.tan(c[:, 0])
    tri = _triangular(c)
    m.juntar(A, n, c / METROS, tons.cor(A, k), tri, mat)
    for i in range(len(c)):
        j = (i + 1) % len(c)
        e = c[j] - c[i]
        L = np.hypot(*e)
        if L < 1e-5:
            continue
        fora = np.array([e[1], -e[0]]) / L
        nn = t[i] * fora[0] + np.array([0, 0, fora[1]]) + 0.35 * n[i]
        V = np.array([B[i], B[j], A[j], A[i]])
        uv = np.array([[0, 0], [L, 0], [L, fundo], [0, fundo]]) / METROS + c[i] / METROS
        m.juntar(V, nn, uv, tons.cor(V, k) * borda, [(0, 1, 2, 3)], mat)


def _triangular(c):
    """Triângulos (sentido contrário ao dos ponteiros) de um polígono simples."""
    idx, out = list(range(len(c))), []
    area = lambda a, b, d: (c[b][0] - c[a][0]) * (c[d][1] - c[a][1]) - (c[b][1] - c[a][1]) * (c[d][0] - c[a][0])
    voltas = 0
    while len(idx) > 3 and voltas < 400:
        voltas += 1
        melhor = None
        for k in range(len(idx)):
            a, b, d = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            ar = area(a, b, d)
            if ar <= 1e-9:
                continue
            if any(area(a, b, i) > -1e-12 and area(b, d, i) > -1e-12 and area(d, a, i) > -1e-12 for i in idx if i not in (a, b, d)):
                continue
            la = [np.hypot(*(c[p] - c[o])) for p, o in ((a, b), (b, d), (d, a))]
            f = ar / max(la) ** 2
            if melhor is None or f > melhor[0]:
                melhor = (f, k, (a, b, d))
        if melhor is None:
            break
        out.append(melhor[2])
        idx.pop(melhor[1])
    if len(idx) == 3:
        out.append(tuple(idx))
    return out


def pano(m, q, r, tons, zs, s0, s1, cmin, cmax, vaos=None, base=None, topo=None, vivo=(False, False), malha=None, saliencia=None,
         tampo=0.0, junta=0.007, aresta=0.008, saltar=None, hmin_topo=0.14, d=0.0, grampos=None, mem=None, calcos=0.0, pontas=()):
    """Pano de fiadas. vaos: geometria shapely (s, z) a deixar livre. base(s) e topo(s): cotas do chão e do coroamento
    (as pedras de cima acabam ao nível delas, por isso o topo sai em degraus de fiada). Devolve as pedras postas."""
    prev, postas = (mem or {}).get("juntas", []), []
    zs = np.asarray(zs)
    for i in range(len(zs) - 1):
        z0, z1 = zs[i], zs[i + 1]
        J = partir(s0, s1, cmin, cmax, r, prev)
        if grampos is not None:
            g = np.array([x for x in grampos if s0 < x < s1])
            livres = [x for x in J[1:-1] if not len(g) or np.abs(g - x).min() > 0.2]
            J = np.array(sorted({J[0], J[-1], *livres, *g}))
        prev = J[1:-1]
        if mem is not None:
            mem["juntas"] = prev
        for a, b in zip(J[:-1], J[1:]):
            c = (a + b) / 2
            zt = z1
            cima = False
            if topo is not None:
                t = topo(c)
                if t < z0 + hmin_topo:
                    continue
                if t < z1 + hmin_topo:          # a última pedra vai até ao topo
                    zt, cima = t, True
            if base is not None and zt < base(c):
                continue
            if saltar is not None and saltar(c, (z0 + zt) / 2):
                continue
            sal = d + max(saliencia(r) if saliencia else r.normal(0, 0.005), REENTRA)   # nunca atrás do fundo das juntas
            vv = (vivo[0] and a <= s0 + 1e-6 or a in pontas, vivo[1] and b >= s1 - 1e-6 or b in pontas)
            if vv[0] or vv[1]:
                sal = d
            if vaos is not None and vaos.intersects(shapely.box(a, z0, b, zt)):
                p = shapely.box(a, z0, b, zt).difference(vaos)
                recorte(m, q, r, tons, p.buffer(-junta / 2, join_style=2), sal)
                continue
            mm = malha(c, (z0 + zt) / 2) if callable(malha) else malha
            if calcos and r.random() < calcos and zt - z0 > 0.27 and not any(vv):     # duas pedras baixas numa fiada
                zm = z0 + (zt - z0) * r.uniform(0.38, 0.62)
                silhar(m, q, r, tons, a, b, z0, zm, sal, junta, vv, 0.0, mm, aresta)
                silhar(m, q, r, tons, a, b, zm, zt, max(sal + r.normal(0, 0.006), d + REENTRA), junta, vv, 0.0, mm, aresta)
                continue
            silhar(m, q, r, tons, a, b, z0, zt, sal, junta, vv, tampo if cima else 0.0, mm, aresta)
            postas.append((a, b, z0, zt, sal, cima))
    return postas


def fundo_juntas(m, q, s0, s1, z0, z1, vaos=None, passo=1.0, cor=(0.34, 0.32, 0.29), d=-FUNDO + 0.004, base=None, topo=None):
    """Pano escuro atrás das pedras (as juntas). base e topo podem ser funções de s."""
    n = max(1, int(math.ceil((s1 - s0) / passo)))
    S = np.linspace(s0, s1, n + 1)
    b = np.array([base(s) if base else z0 for s in S], float)
    t = np.array([topo(s) if topo else z1 for s in S], float)
    if vaos is not None and not vaos.is_empty:
        # por tiras: com triângulos compridos o fundo cortava a curva do muro e saía à frente das pedras
        shapely.prepare(vaos)
        for i in range(n):
            t0 = shapely.Polygon([(S[i], b[i]), (S[i + 1], b[i + 1]), (S[i + 1], t[i + 1]), (S[i], t[i])])
            g = t0.difference(vaos) if vaos.intersects(t0) else t0
            for x in getattr(g, "geoms", [g]):
                if x.geom_type == "Polygon":
                    _pol_plano(m, q, x, d, cor, "junta", 1.2)
        return
    P = np.vstack([q.pos(S, b, np.full(n + 1, d)), q.pos(S, t, np.full(n + 1, d))])
    N = np.vstack([q.nor(S), q.nor(S)])
    F = [(i, i + 1, n + 2 + i, n + 1 + i) for i in range(n)]
    m.juntar(P, N, (0, 0), cor, F, "junta")


def _pol_plano(m, q, g, d, cor, mat, passo=1.0, uv_m=METROS):
    """Polígono (s, z), com buracos, assente no quadro à profundidade d."""
    if g.is_empty or g.area < 1e-4:
        return
    tri = shapely.constrained_delaunay_triangles(shapely.segmentize(g, passo))
    V = np.array([np.array(t.exterior.coords)[:3] for t in tri.geoms if t.area > 1e-6]).reshape(-1, 2)
    F = [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(V) // 3)]
    m.juntar(q.pos(V[:, 0], V[:, 1], np.full(len(V), d)), q.nor(V[:, 0]), V / uv_m, cor, F, mat)


# ---------------------------------------------------------------- vãos


def arco(sc, w, z0, zf, n=14):
    """Contorno (s, z) de um vão de volta perfeita: soleira z0, fecho zf, largura w."""
    h = w / 2
    za = zf - h
    a = np.linspace(0, math.pi, n + 1)
    return shapely.Polygon([(sc - h, z0), (sc + h, z0), *zip(sc + h * np.cos(a), za + h * np.sin(a))])


def aduelas(m, q, r, tons, sc, w, zf, esp, n, d=0.012, junta=0.012, fundo=0.10):
    """Aduelas de um arco de volta perfeita; devolve a área que ocupam (para o pano não lhes passar por cima)."""
    h, za = w / 2, zf - w / 2
    ang = np.linspace(0, math.pi, n + 1)
    for a0, a1 in zip(ang[:-1], ang[1:]):
        g = np.linspace(a0, a1, 4)
        e = esp * r.uniform(0.94, 1.08)
        p = shapely.Polygon([*zip(sc + h * np.cos(g), za + h * np.sin(g)), *zip(sc + (h + e) * np.cos(g[::-1]), za + (h + e) * np.sin(g[::-1]))])
        recorte(m, q, r, tons, p.buffer(-junta / 2, join_style=2), d + r.normal(0, 0.004), fundo)
    a = np.linspace(0, math.pi, 30)
    return shapely.Polygon([*zip(sc + (h + esp) * np.cos(a), za + (h + esp) * np.sin(a)), *zip(sc + h * np.cos(a[::-1]), za + h * np.sin(a[::-1]))])


def forro(m, q, pol, d0, d1, tons, cor_fundo=None, escuro=(0.85, 0.45), mat="granito", passo=0.5, fechar=True, r=None):
    """Paredes de um vão (contorno s, z) de d0 (cara) até d1 (fundo), a escurecer, e o fundo escuro."""
    c = np.array(shapely.geometry.polygon.orient(pol, 1.0).exterior.coords)[:-1]
    k = np.ones(3)
    nd = max(1, int(math.ceil(abs(d1 - d0) / passo)))
    D = np.linspace(d0, d1, nd + 1)
    E = np.linspace(escuro[0], escuro[1], nd + 1)
    ac = 0.0
    for i in range(len(c)):
        a, b = c[i], c[(i + 1) % len(c)]
        e = b - a
        L = float(np.hypot(*e))
        if L < 1e-4:
            continue
        nn2 = np.array([-e[1], e[0]]) / L
        t = q.tan(np.array([a[0]]))[0]
        nn = t * nn2[0] + np.array([0, 0, nn2[1]])
        for g in range(nd):
            V = np.vstack([q.pos(np.array([a[0], b[0]]), np.array([a[1], b[1]]), np.full(2, D[g])),
                           q.pos(np.array([b[0], a[0]]), np.array([b[1], a[1]]), np.full(2, D[g + 1]))])
            uv = np.array([[D[g], ac], [D[g], ac + L], [D[g + 1], ac + L], [D[g + 1], ac]]) / METROS
            esc = np.array([E[g], E[g], E[g + 1], E[g + 1]])
            m.juntar(V, nn, uv, tons.cor(V, k) * esc[:, None], [(0, 1, 2, 3)], mat)
        ac += L
    if fechar:
        _pol_plano(m, q, pol, d1, cor_fundo or (0.07, 0.065, 0.06), "sombra" if cor_fundo is None else "junta")
