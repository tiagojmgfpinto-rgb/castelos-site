"""Peniche: o lado da vila — muro do glacis, revelim com a porta do museu e o painel de corten, passadiço, casario neutro —
e a vegetação (árvores do LiDAR, palmeiras e a figueira encostada à muralha)."""
import json
import math

import numpy as np
import shapely
from scipy import ndimage as ndi

from kit.arquitetura import altura_telhado, barra, telhado_4aguas, telhado_generico
from kit.cena import arvore_modelo
from kit.geometria import area, partir, simplificar

from . import tracado as T
from .base import AQUI, CONTORNO, LID, LXS, LYS, F, MEDIDAS, MDS, Malha, amostra, comprimentos, desvio, geom, lado_da_linha, ponto_em as _ponto_em, rng, unit
from .fachadas import Face, Q_bloco, cobertura, fachada, janela
from .muralhas import Linha
from .terreno import cota_t, malha_vcor


def ponto_em(linha, s):
    return _ponto_em(linha, s)[0]


# ---------------------------------------------------------------- muros
def muro_corrido(m, pts, esp, topo, base, mat, capa=None, passo=2.0, sal=0.06, h_capa=0.12):
    """Muro de secção retangular ao longo da linha; topo(x, y, s) e base(x, y, s) dão as cotas."""
    P = np.array(pts, float)
    A, B = desvio(P, esp / 2), desvio(P, -esp / 2)
    ac = comprimentos(P)
    aneis, capas = [], []
    for i in range(len(P) - 1):
        n = max(1, int(math.ceil((ac[i + 1] - ac[i]) / passo)))
        for k in range(n + (i == len(P) - 2)):
            f = k / n
            a, b = A[i] * (1 - f) + A[i + 1] * f, B[i] * (1 - f) + B[i + 1] * f
            c, s = (a + b) / 2, ac[i] + (ac[i + 1] - ac[i]) * f
            zt, zb = topo(*c, s), base(*c, s)
            aneis.append([(*a, zb), (*a, zt), (*b, zt), (*b, zb)])
            v = unit(a - b) * sal
            capas.append([(*(a + v), zt), (*(a + v), zt + h_capa), (*(b - v), zt + h_capa), (*(b - v), zt)])
    for an, mt in ((aneis, mat), (capas, capa)):
        if not mt:
            continue
        for a, b in zip(an[:-1], an[1:]):
            for i in range(4):
                j = (i + 1) % 4
                m.face([a[i], a[j], b[j], b[i]], mt)
        m.face(an[0], mt)
        m.face(an[-1][::-1], mt)


def _em_volta(x, y, r, f):
    a = np.linspace(0, 2 * math.pi, 8, endpoint=False)
    return float(f(cota_t(x + r * np.cos(a), y + r * np.sin(a))))


def glacis(m):
    """Muro baixo de pedra que fecha o fosso seco: 1,2 m acima do lado de fora (MDS), topo de lajes (c13, c17)."""
    for linha in T.GLACIS:
        P = np.array(linha, float)
        ac = comprimentos(P)
        ss = np.arange(0, ac[-1] + 1, 2.0)
        zs = np.array([_em_volta(*ponto_em(P, min(s, ac[-1])), 1.6, np.max) for s in ss])
        zs = np.array([np.median(zs[max(0, i - 4):i + 5]) for i in range(len(zs))])
        zs = np.convolve(np.pad(zs, 3, mode="edge"), np.ones(7) / 7, "valid")
        muro_corrido(m, linha, 0.75, lambda x, y, s: float(np.interp(s, ss, zs)) + 1.06, lambda x, y, s: _em_volta(x, y, 1.2, np.min) - 0.6,
                     "glacis", "capa_ponte", h_capa=0.14)


def revelim(m, md):
    """Revelim: pano de pedra com cordão, porta do museu a nordeste, muros brancos por dentro e o painel de corten."""
    P = np.array([p[:2] for p in T.REVELIM_FORA], float)
    zt, zp = [p[2] for p in T.REVELIM_FORA], [p[3] for p in T.REVELIM_FORA]
    portal_s = 0.558
    for i in range(2):
        Q = Face(md, P[i + 1], P[i])                       # quem olha de fora tem o vértice seguinte à esquerda
        if np.dot(Q.n, P[i] - np.array([75, 88])) < 0:
            Q = Face(md, P[i], P[i + 1])
        esq = 1 if np.allclose(Q.o, P[i + 1]) else 0
        za, zb = (zt[i + 1], zt[i]) if esq else (zt[i], zt[i + 1])
        L = Q.comp
        cp = L * (1 - portal_s if esq else portal_s)
        blocos = [(0.0, L)] if i == 0 else [(0.0, cp - 2.35), (cp + 2.35, L)]
        for a, b in blocos:
            n = max(1, int((b - a) / 3))
            an, cd = [], []
            for k in range(n + 1):
                s = a + (b - a) * k / n
                z = za + (zb - za) * s / L
                pe = float(cota_t(*Q.p(s, 0, 1.6)[:2])) - 0.8
                t = (z - pe) * 0.09
                an.append([Q.p(s, pe, t), Q.p(s, z, 0), Q.p(s, z, -1.5), Q.p(s, pe, -1.5)])
                zc = z - 1.45
                cd.append([Q.p(s, zc + h, 1.45 * 0.09 + o) for o, h in ((-0.1, -0.13), (0.1, -0.13), (0.17, 0), (0.1, 0.13), (-0.1, 0.13))])
            for lst, mt in ((an, "muralha"), (cd, "cordao")):
                for u, v in zip(lst[:-1], lst[1:]):
                    for q in range(len(u)):
                        r = (q + 1) % len(u)
                        m.face([u[q], u[r], v[r], v[q]], ("capa_merlao" if q == 1 and mt == "muralha" else mt))
                m.face(lst[0], mt)
                m.face(lst[-1][::-1], mt)
        if i == 1:
            porta_museu(md, Q, cp, float(cota_t(*Q.p(cp, 0, 2.0)[:2])))
    # muros brancos por dentro, com a capa de pedra
    D = np.array(T.REVELIM_DENTRO, float)
    muro_corrido(m, D[:4], 0.55, lambda x, y, s: 14.35, lambda x, y, s: _em_volta(x, y, 1.0, np.min) - 0.6, "muro_branco", "capa_ponte")
    muro_corrido(m, D[3:], 0.6, lambda x, y, s: 14.9, lambda x, y, s: _em_volta(x, y, 1.0, np.min) - 0.6, "muralha", "capa_merlao")
    # pavilhão do museu: volume baixo de laje branca encostado aos muros, à volta do jardim rebaixado
    mu = Malha()
    for i in range(len(T.MUSEU)):
        fachada(mu, md, Face(md, T.MUSEU[i], T.MUSEU[(i + 1) % len(T.MUSEU)]), 9.0, 13.6, (), "muro_branco")
    cobertura(mu, T.MUSEU, 13.76, 0.02, borda="muro_branco", topo="muro_branco")
    # muretes brancos à volta da laje, onde a plataforma de erva fica acima dela
    muro_corrido(mu, [(90.0, 97.3), (88.2, 100.6), (84.6, 100.6), (81.6, 106.4), (74.9, 101.8)], 0.7, lambda x, y, s: 14.35 if s < 18.2 else 14.3, lambda x, y, s: 12.0, "muro_branco", "capa_ponte")
    mu.objeto("Revelim_museu", "muralhas", "Muralhas", uv=4.0, recalc=False)
    # arco da passagem no muro branco, do lado do pátio
    A, B = D[1], D[2]
    q = A + (B - A) * 0.485
    R = Face(md, B, A) if np.dot(Face(md, B, A).n, np.array([68, 86]) - q) > 0 else Face(md, A, B)
    s = float(np.dot(q - R.o, R.t))
    zc = float(cota_t(*R.p(s, 0, 1.5)[:2]))
    for a, b in ((s - 1.75, s - 1.25), (s + 1.25, s + 1.75)):
        Q_bloco(md, R, a, b, zc - 0.4, zc + 1.7, 0.2, 0.36, "cantaria_clara")
    R.arco_sz(s, 1.25, 1.72, zc + 1.7, 0.2, 0.36, "cantaria_clara", k=12, aduelas=True)
    R.placa([(s - 1.25, zc - 0.3), (s + 1.25, zc - 0.3)] + [(s + 1.25 * math.cos(math.pi * k / 12), zc + 1.7 + 1.25 * math.sin(math.pi * k / 12)) for k in range(13)],
            0.2, 0.3, "sombra")
    # painel de corten à frente do pano, em 8 chapas
    a, b = np.array(T.CORTEN, float)
    C = Face(md, a, b)
    if np.dot(C.n, np.array([68, 80]) - a) < 0:
        C = Face(md, b, a)
    zc = float(np.median([cota_t(*C.p(s, 0, 1.0)[:2]) for s in np.linspace(1, C.comp - 1, 9)]))
    for k in range(8):
        w = C.comp / 8
        Q_bloco(md, C, k * w + 0.012, (k + 1) * w - 0.012, zc - 0.5, zc + 3.35, 0.42, 0.52, "corten")
    # muro de suporte do fosso, a nascente
    M = np.array(T.MURO_FOSSO, float)
    ac = comprimentos(M[:, :2])
    muro_corrido(m, M[:, :2], 0.6, lambda x, y, s: float(np.interp(s, ac, M[:, 2])), lambda x, y, s: _em_volta(x, y, 1.3, np.min) - 0.6, "muralha", "capa_ponte")


def porta_museu(md, Q, c, z):
    """Porta do Museu: arco de volta perfeita entre pilastras almofadadas, ático ocre com frontão e dois pináculos (c27, c28)."""
    P, O = "cantaria_clara", "ocre_muro"
    zi, r = z + 2.35, 1.3
    m = md
    # pano de cantaria recortado pelo arco, com a passagem funda atrás
    meia = [(c - 1.75, z - 0.6), (c - r, z - 0.6), (c - r, zi)] + [(c - r * math.cos(math.pi * k / 16), zi + r * math.sin(math.pi * k / 16)) for k in range(1, 9)] + [(c, zi + 2.0), (c - 1.75, zi + 2.0)]
    Q.placa(meia, -1.5, 0.3, P)
    Q.placa([(2 * c - s, h) for s, h in meia[::-1]], -1.5, 0.3, P)
    Q.placa([(c - r, z - 0.6), (c + r, z - 0.6)] + [(c + r * math.cos(math.pi * k / 14), zi + r * math.sin(math.pi * k / 14)) for k in range(15)], -1.5, -1.2, "sombra")
    Q.arco_sz(c, r, r + 0.36, zi, 0.3, 0.36, P, k=13, aduelas=True)
    zc = zi + 2.0
    for sg in (-1, 1):
        a, b = sorted((c + sg * 1.72, c + sg * 2.4))
        for k in range(9):
            h = (zc - z + 0.3) / 9
            Q.bloco(a + (0.03 if k % 2 else 0), b - (0.03 if k % 2 else 0), z - 0.3 + h * k + 0.012, z - 0.3 + h * (k + 1) - 0.012, -1.5, 0.52, P)
        Q.bloco(a - 0.08, b + 0.08, zc, zc + 0.16, -1.5, 0.62, P)
        Q.bloco(a, b, zc + 0.16, zc + 1.45, -0.6, 0.46, O)
        Q.bloco(a - 0.08, b + 0.08, zc + 1.45, zc + 1.62, -0.68, 0.56, O)
        q = Q.p((a + b) / 2, 0, -0.07)
        w = 0.36
        t, n = Q.t, Q.n
        base = [(*(np.array(q[:2]) + t * w * x + n * w * y), zc + 1.62) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        topo = [(*(np.array(q[:2]) + t * 0.03 * x + n * 0.03 * y), zc + 2.75) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        m.coluna([base, topo], O)
    Q.bloco(c - 1.75, c + 1.75, zc, zc + 0.16, -1.5, 0.42, P)
    Q.placa([(c - 1.75, zc + 0.16), (c + 1.75, zc + 0.16), (c + 1.75, zc + 1.6), (c, zc + 3.25), (c - 1.75, zc + 1.6)], -0.5, 0.3, O)
    from kit.arquitetura import faixa_inclinada
    faixa_inclinada(Q, [(c - 1.75, zc + 1.6), (c, zc + 3.25), (c + 1.75, zc + 1.6)], 0.16, -0.55, 0.42, O)
    Q.bloco(c - 0.5, c + 0.5, zc + 0.35, zc + 0.8, 0.3, 0.36, P)
    MEDIDAS["porta_museu"] = {"arco": 2 * r, "topo": round(zc + 3.4, 1)}


PASSADICO = [(-140.0, 68.0), (-148.0, 62.3), (-155.5, 55.5), (-163.0, 47.0), (-168.5, 39.0), (-173.0, 30.5), (-176.6, 19.5), (-179.6, 8.0),
             (-182.0, -3.0), (-184.0, -12.0), (-185.6, -20.5)]


def passadico(m):
    """Passadiço curvo de madeira sobre as rochas, com o remate em T virado ao mar."""
    P = np.array(PASSADICO, float)
    ac = comprimentos(P)
    ss = np.linspace(0, ac[-1], 60)
    zs = np.array([max(_em_volta(*ponto_em(P, s), 1.5, np.max), float(cota_t(*ponto_em(P, s)))) for s in ss])
    zs = np.array([zs[max(0, i - 3):i + 4].max() for i in range(60)])
    zs = np.convolve(np.pad(zs, 4, mode="edge"), np.ones(9) / 9, "valid") + 0.28
    zs[:4] = np.linspace(float(cota_t(*P[0])) + 0.06, zs[4], 4, endpoint=False)
    A, B = desvio(P, 1.5), desvio(P, -1.5)
    aneis = []
    for s, z in zip(ss, zs):
        a, b = ponto_em(A, s / ac[-1] * comprimentos(A)[-1]), ponto_em(B, s / ac[-1] * comprimentos(B)[-1])
        aneis.append([(*a, z - 0.2), (*a, z), (*b, z), (*b, z - 0.2)])
    for u, v in zip(aneis[:-1], aneis[1:]):
        for i in range(4):
            j = (i + 1) % 4
            m.face([u[i], u[j], v[j], v[i]], "passadico")
    m.face(aneis[0], "passadico")
    m.face(aneis[-1][::-1], "passadico")
    for u in aneis[::3]:
        for q in (u[0], u[3]):
            c = np.array(q[:2]) * 0.9 + (np.array(u[0][:2]) + np.array(u[3][:2])) / 2 * 0.1
            m.caixa(c, (1, 0), 0.16, 0.16, float(cota_t(*c)) - 0.5, q[2] + 0.02, "passadico")
    # remate em T
    d = unit(P[-1] - P[-2])
    c = P[-1] + d * 1.6
    t = np.array([-d[1], d[0]])
    zt = max(zs[-1], max(float(cota_t(*(c + t * a + d * b))) for a in np.linspace(-5, 5, 11) for b in (-1.7, 0, 1.7)) + 0.2)
    m.caixa(c, t, 10.5, 3.6, zt - 0.22, zt, "passadico", fundo=True)
    for a in (-4.9, -2.4, 0, 2.4, 4.9):
        for b in (-1.5, 1.5):
            q = c + t * a + d * b
            m.caixa(q, t, 0.18, 0.18, float(cota_t(*q)) - 0.5, zt - 0.1, "passadico")
    MEDIDAS["passadico"] = {"comprimento": round(float(ac[-1]), 1), "largura": 3.0}


# ---------------------------------------------------------------- casario
FORT_SHP = shapely.Polygon([(-182, -52), (-182, 96), (-100, 102), (-45, 128), (40, 128), (112, 122), (162, 66),
                            (162, -22), (124, -22), (60, -12), (0, -98), (-60, -62), (-150, -52)])
PEGADAS = []


def _casa(m, poly, altura):
    """Volume simples e neutro: paredes até à cornija (cume do LiDAR menos o telhado) e telhado de quatro águas."""
    C = "cinza_viz"
    zt = cota_t(poly[:, 0], poly[:, 1])
    X, Y = np.meshgrid(LXS, LYS)
    x0, y0 = poly.min(0) - 1
    x1, y1 = poly.max(0) + 1
    c0, c1 = np.searchsorted(LXS, [x0, x1])
    r0, r1 = np.searchsorted(LYS, [y0, y1])
    k = shapely.contains_xy(shapely.Polygon(poly).buffer(-0.4), X[r0:r1, c0:c1], Y[r0:r1, c0:c1])
    v = MDS[r0:r1, c0:c1][k]
    cume = float(np.percentile(v, 95)) if len(v) >= 3 else float("nan")
    chao = float(np.median(zt))
    z1 = max(cume - altura_telhado(poly), chao + 2.6) if cume > chao + 2.0 else chao + altura
    m.prisma(poly, float(zt.min()) - 1.0, z1, C, topo=False)
    s = simplificar(poly)
    if len(s) == 4 and abs(area(s)) > 0.85 * abs(area(poly)):
        telhado_4aguas(m, s, z1, mat=C, beiral=0.15)
    else:
        telhado_generico(m, poly, z1, mat=C)


def casario(m):
    plantas = [(geom(f), f.get("altura") or ((f.get("pisos") or 2) * 3.0 + 0.6)) for f in F["edificios"] if f["geometria"]["type"] == "Polygon"]
    plantas += [(np.array(c["planta"], float), 6.0) for c in json.loads((AQUI / "dados" / "casas.json").read_text())]
    for poly, h in plantas:
        poly = np.array(poly, float)
        if area(poly) < 0:
            poly = poly[::-1]
        g = shapely.Polygon(poly).buffer(0)
        if not CONTORNO.buffer(-0.5).contains(g) or FORT_SHP.intersects(g) or any(q.intersects(g.buffer(-0.5)) for q in PEGADAS):
            continue
        for pp in partir(poly):
            _casa(m, np.array(pp, float), h)
        PEGADAS.append(g)
    MEDIDAS["vila"] = {"edificios": len(PEGADAS)}


def construir():
    m, md = Malha(), Malha()
    glacis(m)
    # muros de betão do porto: o do terreiro, a olhar para o estacionamento, e o que segura o enrocamento, que baixa até
    # morrer no pé do baluarte (c16, c24)
    for linha, alto, pe in ((T.MURO_PORTO_BAIXO, 0.75, 1.9), (T.MURO_ENROCAMENTO, 1.15, 1.6)):
        P = np.array(linha, float)
        ac = comprimentos(P)
        ss = np.arange(0, ac[-1] + 1, 2.0)
        zs = np.array([_em_volta(*ponto_em(P, min(s, ac[-1])), 1.5, np.median if alto > 1 else np.max) for s in ss])
        zs = np.convolve(np.pad(ndi.median_filter(zs, 5, mode="nearest"), 3, mode="edge"), np.ones(7) / 7, "valid")
        muro_corrido(m, linha, 0.42, lambda x, y, s: float(np.interp(s, ss, zs)) + (alto if alto < 1 else 0.35 + (alto - 0.35) * min(s / 14.0, 1.0)), lambda x, y, s: _em_volta(x, y, 1.2, np.min) - 0.5, "betao")
    m.objeto("Glacis", "muralhas", "Muralhas", uv=4.0)
    m = Malha()
    revelim(m, md)
    m.objeto("Revelim", "muralhas", "Muralhas", uv=4.0)
    md.objeto("Revelim_porta", "muralhas", "Muralhas", uv=3.0)
    m = Malha()
    passadico(m)
    m.objeto("Passadico", "caminhos", "Vila", uv=3.0)
    m = Malha()
    casario(m)
    m.objeto("Casario", "vila", "Vila", uv=3.0)


# ---------------------------------------------------------------- vegetação
ICO = {k: arvore_modelo(k) for k in (0, 1, 2)}


class Copas:
    """Malha única das árvores, com cor por vértice."""

    def __init__(self):
        self.v, self.f, self.c = [], [], []
        self.casca = []     # troncos de palmeira: (x, y, cotas e raios dos anéis), num objeto à parte com a textura de escamas

    def lobo(self, c, rx, rz, cor, base, topo, sub, irregular):
        v0, f0 = ICO[sub]
        b = len(self.v)
        p = (v0 + rng.normal(0, irregular, v0.shape)) * np.array([rx, rx, rz]) + np.array(c)
        self.v.extend(map(tuple, p))
        self.f.extend([[b + i for i in fa] for fa in f0])
        t = np.clip((p[:, 2] - base) / max(topo - base, 0.1), 0, 1)
        self.c.extend(map(tuple, np.clip(np.array(cor)[None] * (0.6 + 0.5 * t ** 0.8)[:, None], 0, 1)))

    def tronco(self, pts, raios, cor, k=8, escamas=0.0):
        """Tubo por anéis ao longo de pts (tronco, haste)."""
        b = len(self.v)
        for j, (p, r) in enumerate(zip(pts, raios)):
            for i in range(k):
                a = 2 * math.pi * i / k
                rr = r * (1 + escamas * ((i + j) % 2))
                self.v.append((p[0] + rr * math.cos(a), p[1] + rr * math.sin(a), p[2]))
                self.c.append(tuple(np.array(cor) * (0.85 + 0.25 * ((i + j) % 2))))
        for j in range(len(pts) - 1):
            for i in range(k):
                q = (i + 1) % k
                self.f.append([b + j * k + i, b + j * k + q, b + (j + 1) * k + q, b + (j + 1) * k + i])

    def folhosa(self, x, y, z, raio, alt, tronco):
        rt = 0.12 + 0.045 * raio
        self.tronco([(x, y, z - 0.3), (x, y, z + tronco + alt * 0.3)], [rt, 0.7 * rt], (0.36, 0.30, 0.24), 6)
        base, topo = z + tronco, z + tronco + alt
        cor = np.clip(np.array((0.30, 0.37, 0.19)) * (0.88 + 0.24 * rng.random()), 0, 1)
        if raio < 1.8:
            return self.lobo((x, y, base + alt / 2), raio, alt / 2, cor, base, topo, 1, 0.07)
        self.lobo((x, y, topo - alt * 0.42), raio * 0.7, alt * 0.42, cor, base, topo, 2 if raio > 3 else 1, 0.07)
        a0 = rng.random() * 2 * math.pi
        for k in range(4):
            a, d, rl = a0 + math.pi / 2 * k + rng.normal(0, 0.3), raio * (0.4 + 0.08 * rng.random()), raio * (0.5 + 0.08 * rng.random())
            self.lobo((x + d * math.cos(a), y + d * math.sin(a), base + alt * (0.36 + 0.12 * rng.random())), rl, min(rl, alt * 0.4), cor * (0.92 + 0.14 * rng.random()), base, topo, 1, 0.07)

    def palmeira(self, x, y, z, alt, folha=4.4, n=46, raio=0.4):
        """Palmeira das Canárias (c48, c49): tronco grosso, mais largo no pé e no molho das folhas cortadas, e a coroa de
        folhas pinadas em arco — nervura fina e folíolos soltos dos dois lados —, umas a subir e outras a cair."""
        k = 12
        m_ = max(10, int(alt / 0.3))
        t = np.linspace(0, 1, m_)
        raios = [raio * (1 + 0.6 * max(0.0, 1 - q * alt / 0.9) ** 1.5 + 0.22 * np.clip((q - 0.72) * 6, 0, 1)) for q in t]
        self.casca.append((x, y, [(z - 0.3 + (alt + 0.3) * q, r) for q, r in zip(t, raios)], k))
        zt = z + alt
        self.lobo((x, y, zt + 0.05), 0.5, 0.45, (0.40, 0.36, 0.22), zt - 0.4, zt + 0.5, 1, 0.05)
        NJ, NF = 8, 44
        for i in range(n):
            a = 2 * math.pi * i * 0.382 + rng.normal(0, 0.08)
            f = i / (n - 1)
            el, comp = math.radians(86 - 46 * f ** 0.9), folha * (0.94 + 0.1 * rng.random())
            seco = f > 0.6
            verde = np.array((0.42, 0.36, 0.22) if seco else (0.22, 0.31, 0.14)) * rng.uniform(0.88, 1.1)
            lat = np.array([-math.sin(a), math.cos(a), 0.0])
            p, ang, pts = np.array([x, y, zt + 0.1]) + 0.25 * np.array([math.cos(a), math.sin(a), 0]) * f, el, []
            for j in range(NJ):
                pts.append(p.copy())
                p = p + comp / (NJ - 1) * np.array([math.cos(a) * math.cos(ang), math.sin(a) * math.cos(ang), math.sin(ang)])
                ang -= math.radians(2.5 + 1.1 * j + (1.5 if seco else 0))
            pts = np.array(pts)
            b = len(self.v)           # nervura: tubo de três faces que afina
            for j, q in enumerate(pts):
                r = 0.035 * (1 - 0.8 * j / (NJ - 1))
                for d in (lat * r, -lat * r, np.array([0, 0, 1.6 * r])):
                    self.v.append(tuple(q + d))
                    self.c.append((0.36, 0.37, 0.20))
            for j in range(NJ - 1):
                for e in range(3):
                    e1 = (e + 1) % 3
                    self.f.append([b + 3 * j + e, b + 3 * j + e1, b + 3 * j + 3 + e1, b + 3 * j + 3 + e])
            for h in range(NF):       # folíolos: lâminas finas, dobradas em V para a frente e para cima
                u_ = 0.1 + 0.89 * h / (NF - 1)
                s = u_ * (NJ - 1)
                j = min(int(s), NJ - 2)
                q, dr = pts[j] + (pts[j + 1] - pts[j]) * (s - j), pts[j + 1] - pts[j]
                dr = dr / np.linalg.norm(dr)
                cima = np.cross(dr, lat) * (1 if np.cross(dr, lat)[2] >= 0 else -1)
                lg = 0.62 * math.sin(math.pi * min(0.97, 0.16 + 0.8 * u_)) ** 0.7
                for sg in (-1, 1):
                    d = dr * 0.62 + lat * sg * 0.72 + cima * (0.05 if seco else 0.3) + rng.normal(0, 0.06, 3)
                    pt = q + d / np.linalg.norm(d) * lg - np.array([0, 0, 0.16 * lg if seco else 0.0])
                    b = len(self.v)
                    self.v += [tuple(q - dr * 0.035), tuple(q + dr * 0.035), tuple(pt)]
                    cor = verde * rng.uniform(0.85, 1.12)
                    self.c += [tuple(cor * 0.85), tuple(cor * 0.85), tuple(cor * 1.12)]
                    self.f.append([b, b + 1, b + 2])


PALMEIRA_PRACA = (36.0, 8.7)
FIGUEIRA = (-35.2, 50.4)


def troncos_palmeira(lista):
    """Troncos com UV à volta e ao alto (1 m por repetição), para as escamas das folhas cortadas."""
    V, F, uv = [], [], []
    g = np.random.default_rng(3)
    for x, y, aneis, k in lista:
        b, volta = len(V), max(1, round(2 * math.pi * 0.45))
        for zz, r in aneis:
            for i in range(k):
                a, rr = 2 * math.pi * i / k, r * g.uniform(0.96, 1.05)
                V.append((x + rr * math.cos(a), y + rr * math.sin(a), zz))
        for j in range(len(aneis) - 1):
            for i in range(k):
                q = (i + 1) % k
                F.append([b + j * k + i, b + j * k + q, b + (j + 1) * k + q, b + (j + 1) * k + i])
                u0, u1, v0, v1 = i / k * volta, (i + 1) / k * volta, aneis[j][0], aneis[j + 1][0]
                uv += [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
    if F:
        ob = malha_vcor("Vegetacao_troncos", "vegetacao", "Vegetacao", V, F, np.ones((len(V), 3)), "casca", liso=True)
        ob.data.uv_layers.new(name="UVMap").data.foreach_set("uv", np.array(uv, np.float32).ravel())


def vegetacao():
    A = Copas()
    if not PEGADAS:
        casario(Malha())
    casas = shapely.union_all([g.buffer(1.0) for g in PEGADAS])
    n = {"arvores": 0, "palmeiras": 0}
    A.palmeira(*PALMEIRA_PRACA, float(cota_t(*PALMEIRA_PRACA)), 6.75, folha=4.9)
    n["palmeiras"] = 1
    saltar = [PALMEIRA_PRACA, (36.5, 8.0), (35.5, 13.5), (-25.0, 104.0)]
    for x, y, topo, _, r in LID["arvores"]:
        x, y = float(x), float(y)
        ponto = shapely.Point(x, y)
        if not CONTORNO.contains(ponto.buffer(float(r) + 1.0)) or casas.contains(ponto) or any(math.hypot(x - a, y - b) < 1.5 for a, b in saltar):
            continue
        if -37.5 < x < -24 and 46 < y < 57.5:         # a figueira faz-se à parte
            continue
        z = float(cota_t(x, y))
        h = float(amostra(MDS, x, y))
        h = max(h, _topo(x, y, float(r))) - z
        if h < 2.2:
            continue
        if math.hypot(x - 79.0, y - 83.0) < 1.5:      # a palmeira do revelim (c74)
            A.palmeira(x, y, z, max(h - 2.6, 3.5), folha=3.6)
            n["palmeiras"] += 1
            continue
        r = float(np.clip(r, 1.0, 5.5))
        alt = float(np.clip(h * 0.72, 1.4, 2.2 * r))
        A.folhosa(x, y, z, r, alt, max(h - alt, 0.5))
        n["arvores"] += 1
    figueira(A)
    n["arvores"] += 1
    troncos_palmeira(A.casca)
    malha_vcor("Vegetacao", "vegetacao", "Vegetacao", A.v, A.f, A.c, "vegetacao", liso=True)
    MEDIDAS["vegetacao"] = n


def _topo(x, y, r):
    c0, c1 = np.searchsorted(LXS, [x - r * 0.6, x + r * 0.6])
    r0, r1 = np.searchsorted(LYS, [y - r * 0.6, y + r * 0.6])
    return float(np.percentile(MDS[r0:r1 + 1, c0:c1 + 1], 90))


# massas da copa da figueira (centro e raios), pelas cotas do MDS (copa de −35 a −25 e de 47 a 56, topo 25,4) e pela
# silhueta de c17: uma só mancha compacta sobre o ângulo dos panos, que cai para o fosso encostada à muralha
FIGUEIRA_MASSAS = [
    ((-30.6, 51.7, 23.2), (4.7, 4.5, 2.45)), ((-32.4, 54.2, 22.9), (2.7, 2.6, 1.9)), ((-32.4, 49.7, 23.1), (2.9, 2.3, 2.1)),
    ((-28.0, 52.6, 23.2), (3.0, 3.0, 1.9)), ((-34.2, 51.0, 20.9), (2.0, 2.4, 2.3)), ((-34.7, 48.6, 20.0), (1.6, 1.9, 2.2)),
    ((-34.9, 49.9, 17.6), (1.7, 2.2, 2.6)), ((-35.1, 50.3, 14.6), (1.5, 1.8, 2.6))]


def _na_parede(P):
    """Pontos metidos na espessura dos panos do ângulo: a copa passa por cima deles e cai pela frente, não os atravessa."""
    dentro = np.zeros(len(P), bool)
    for w in T.MURALHAS[:2] + [w for w in T.MURALHAS if w["nome"] == "Cavaleiro"]:
        L = Linha(w)
        d = lado_da_linha(P[:, 0], P[:, 1], L.xy)[0] * L.f
        topo = np.array([L.z(comprimento_em(L.xy, p), L.topo) for p in P[:, :2]])
        dentro |= (d > -w["esp"] - 0.1) & (d < 0.2 + 0.13 * np.maximum(topo - P[:, 2], 0)) & (P[:, 2] < topo - 0.1)
    return dentro


def comprimento_em(linha, p):
    """Distância ao longo da linha do ponto dela mais próximo de p."""
    return shapely.LineString(linha).project(shapely.Point(p))


def figueira(A, molhos=4200):
    """Figueira grande no ângulo da muralha, à direita da guarita da torre (c17, c20): um miolo escuro e irregular e, por
    fora, molhos de folhas largas e pontiagudas, sem lobos lisos à vista."""
    x, y = FIGUEIRA
    z = float(cota_t(x, y))
    A.tronco([(x, y, z - 0.4), (x + 0.6, y + 0.3, 21.5)], [0.45, 0.35], (0.36, 0.30, 0.24), 8)
    g = np.random.default_rng(17)
    escuro, verde = np.array((0.12, 0.17, 0.07)), np.array((0.23, 0.33, 0.12))
    C, R = np.array([c for c, _ in FIGUEIRA_MASSAS]), np.array([r for _, r in FIGUEIRA_MASSAS])
    v0, f0 = ICO[2]
    for c, r in zip(C, R):
        b = len(A.v)
        V = v0 * (0.86 + g.normal(0, 0.05, (len(v0), 1))) * r + c
        mau = _na_parede(V)
        A.v.extend(map(tuple, V))
        A.f.extend([[b + i for i in f] for f in f0 if not mau[list(f)].any()])
        A.c.extend([tuple(escuro)] * len(v0))
    area = np.prod(R, axis=1) ** (2 / 3)
    for _ in range(molhos):
        i = g.choice(len(C), p=area / area.sum())
        n = unit(g.normal(0, 1, 3))
        p = C[i] + n * R[i] * g.uniform(0.94, 1.04)
        if (np.sum(((p - C) / R) ** 2, axis=1) < 0.86).any():      # dentro de outra massa: não se vê
            continue
        if _na_parede(p[None])[0]:
            continue
        n = unit(n / R[i] + np.array([0, 0, 0.12]))
        t = unit(np.cross(n, (0.3, 0.2, 1.0)))
        w, luz = np.cross(n, t), g.uniform(0.78, 1.2) * (0.86 + 0.16 * n[2])
        a0 = g.uniform(0, 2 * math.pi)
        for k in range(6):
            a = a0 + k * math.pi / 3 + g.normal(0, 0.15)
            d = unit((t * math.cos(a) + w * math.sin(a)) * 0.85 + n * g.uniform(0.15, 0.6))
            l, lado = g.uniform(0.34, 0.52), np.cross(n, d) * 0.13
            b = len(A.v)
            A.v += [tuple(p - n * 0.06), tuple(p + d * l * 0.5 + lado), tuple(p + d * l), tuple(p + d * l * 0.5 - lado)]
            A.f += [[b, b + 1, b + 2], [b, b + 2, b + 3]]
            cor = verde * luz
            A.c += [tuple(cor * 0.7), tuple(cor), tuple(cor * 1.15), tuple(cor)]

