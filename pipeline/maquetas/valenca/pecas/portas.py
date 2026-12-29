"""As portas (G07-G15, L01, L02): frontispícios, bocas e túneis abertos de um lado ao outro.

O vão abre-se no próprio pano da escarpa (escarpas._vaos lê VAOS); aqui faz-se o que o veste. As faces lisas seguem o
talude do pano (FaceT); os frontispícios de cantaria são planos a prumo, com o pé na face, como nas fotografias.

Orientação: a da muralha em cada porta, que a ortofoto e a nuvem confirmam (na 0.7 a Coroada e o Meio estavam rodados
10° e 12° em relação ao pano). O túnel da Coroada segue essa direção e sai a (-6,9, -304,3), a meio do pátio de c. 9 m
entre muros que a nuvem mostra, e não em (-3, -303), que é um dos muros."""
import math

import numpy as np
import shapely

from . import armas
from . import base as b
from .base import K, SOL, ADU, ALV, ARF, CAN, CAP, COD, FER, GUA, MAZ, MV, REL, SOM, TUN, CLC, LAJ, SIL, ERJ, CCZ, RCZ, JUN, ADE, FOL, TIJ, RSB, HER, SAR

caixa = shapely.box
Pg = shapely.Polygon

# (porta, ponta) -> eixo na face, normal para fora, meia largura e altura das ombreiras
_v = lambda x, y, z, nx, ny, r, omb, **k: dict(p=(x, y, z), n=(nx, ny), r=r, omb=omb, **k)  # noqa: E731
VAOS = {
    ("coroada", "fora"): _v(-3.2, -325.2, 73.45, 0.18, -0.984, 1.45, 3.35),
    ("coroada", "dentro"): _v(-7.6, -304.7, 74.12, 0.02, 1.0, 1.45, 2.75),
    # `face` = (t, inclinação, cota onde ela começa): plano da porta dado (medidas.md), em vez do que sai do pano
    ("revelim", "fora"): _v(-12.109, -391.508, 69.95, -0.661, -0.751, 1.11, 2.33, face=(-1.40, 0.0, 0.0)),
    ("revelim", "dentro"): _v(-1.28, -378.6, 71.27, 0.66, 0.75, 1.05, 2.56),
    ("meio", "fora"): _v(73.6, -77.5, 71.8, -0.345, -0.939, 1.4, 2.65),
    ("meio", "dentro"): _v(78.163, -62.248, 71.28, 0.3762, 0.9265, 1.13, 2.81),
    ("sol", "fora"): _v(152.32, -33.839, 59.2, 0.866, -0.5, 1.39, 2.27, face=(0.70, 0.202, 60.8)),
    ("sol", "dentro"): _v(135.7, -24.8, 62.75, -0.86, 0.5, 1.5, 2.3),
    ("gaviarra", "fora"): _v(52.1, 328.3, 46.3, 0.974, -0.225, 1.2, 2.5),
    ("gaviarra", "dentro"): _v(51.2, 307.8, 54.9, -0.71, -0.71, 1.2, 2.3),
    ("gaviarra_portal", "fora"): _v(71.5, 317.8, 44.42, 0.84, 0.55, 1.0, 1.5, solto=True),
    ("revelim_gaviarra", "fora"): _v(133.5, 319.0, 46.0, 1.0, 0.0, 0.95, 1.6, alto=True),
    ("revelim_gaviarra", "dentro"): _v(117.6, 319.0, 46.15, -1.0, 0.0, 1.0, 2.7),
}
# pontos intermédios dos túneis que dobram (x, y, z): na Gaviarra a subida de 46,3 a 54,9 faz-se toda debaixo de terra
# (hipótese: não se vê de fora como se sobe)
DOBRAS = {"gaviarra": [(47.3, 329.4, 47.5), (45.3, 326.6, 48.7), (54.9, 311.5, 54.6)]}
ELEMENTO = {"coroada": "porta_coroada", "revelim": "porta_revelim", "meio": "porta_meio", "sol": "portas_sol", "gaviarra": "porta_gaviarra",
            "gaviarra_portal": "porta_gaviarra", "revelim_gaviarra": "porta_gaviarra"}
NOMES = {"coroada": "Porta_Coroada", "revelim": "Porta_Revelim_Coroada", "meio": "Porta_Meio", "sol": "Portas_Sol", "gaviarra": "Porta_Gaviarra",
         "gaviarra_portal": "Portal_Gaviarra", "revelim_gaviarra": "Portal_Revelim_Gaviarra"}
FRONT = {}        # (porta, ponta) -> (origem na face à cota da soleira, normal do pano, inclinação da face)


class FaceQ(b.Face):
    """Pano das Portas do Sol: a prumo até à cota zq e daí para cima em talude."""

    def __init__(self, m, o, n, inc, zq):
        super().__init__(m, o, n)
        self.inc, self.zq = inc, zq

    def p(self, s, z, d=0.0):
        return super().p(s, z, d - self.inc * max(z - self.zq, 0.0))


class FaceT(b.Face):
    """Fachada em talude: recua `inc` metros por metro de altura a partir de z0."""

    def __init__(self, m, o, n, inc, z0):
        super().__init__(m, o, n)
        self.inc, self.z0 = inc, z0

    def p(self, s, z, d=0.0):
        return super().p(s, z, d - self.inc * (z - self.z0))


def preparar():
    pass


def furos():
    """Depois das escarpas e antes do terreno: onde a face ficou, e o buraco do chão debaixo do maciço em cada boca."""
    from . import escarpas
    for ch, v in VAOS.items():
        k = escarpas.PANO_BOCA.get(ch)
        if k is None:
            print("  PORTA SEM PANO:", ch)
            continue
        n, z = np.array(k["nr"]), v["p"][2]
        o = np.array(k["q"]) + n * (k["a"] + k["bt"] * (k["zt"] - z))
        FRONT[ch] = (o, n, k["bt"])
        if "face" in v:
            n = b.un(v["n"])
            o = np.array(v["p"][:2]) + n * v["face"][0]
            FRONT[ch] = (o, n, v["face"][1])
        loc = b.Loc(o, n)
        r = v["r"]
        prof = float((o - np.array(k["q"])) @ n) - k["ob"]       # da face à aresta de trás do maciço
        dentro = 6.0 if v.get("solto") else prof - 0.02
        b.BURACOS.append(loc.poly([(-r - 0.25, -dentro if not v.get("solto") else -0.7), (r + 0.25, -dentro if not v.get("solto") else -0.7), (r + 0.25, -0.05), (-r - 0.25, -0.05)]))
        k["prof"] = prof
        if ch == ("coroada", "fora"):            # o tabuleiro (caminhos.py) começa 0,5 m à frente do pano: até lá, a mesma cota, sem vala na soleira
            g = loc.poly([(-1.75, -0.06), (1.75, -0.06), (1.75, 1.3), (-1.75, 1.3)])
            b.nivelar(g, z - 0.01, 0.0)
            b.CHAO.append(("calcada", g))
            b.PONTOS += [tuple(loc.p(s, t)) for s in (-1.75, -0.9, 0, 0.9, 1.75) for t in (0.0, 0.4, 0.85, 1.3)]
        if ch in (("coroada", "fora"), ("meio", "fora"), ("revelim", "fora"), ("revelim_gaviarra", "fora")):
            continue                 # aí o chão é a calçada (caminhos.py) ou o fosso, 3 m mais abaixo
        h = r + 0.45
        b.nivelar(loc.poly([(-h, -0.06), (h, -0.06), (h, 2.6), (-h, 2.6)]), z - 0.03, 0.8)
        b.PONTOS += [tuple(loc.p(s, t)) for s in (-h, 0, h) for t in (0.4, 1.4, 2.6)]
        if v.get("solto"):
            b.nivelar(loc.poly([(-h, -5.0), (h, -5.0), (h, -0.9), (-h, -0.9)]), z - 0.03, 0.4, so_baixar=True)


def adros():
    """Calçada plana até à soleira por dentro das portas e à frente das casamatas do Sol (sem faixa de terra)."""
    lado = 1 if b.Loc(*FRONT[("sol", "dentro")][:2]).u @ np.array([0.5, 0.866]) > 0 else -1
    for ch, s0, s1, t1, dz in ((("coroada", "dentro"), -4.4, 4.4, 8.2, 0.0), (("meio", "dentro"), -3.5, 2.35, 3.8, -0.10), (("revelim_gaviarra", "dentro"), -2.4, 2.4, 8.2, -0.01),
                               (("sol", "dentro"), -5.0, 24.2, 5.4, 0.03)):
        o, n, _ = FRONT[ch]
        loc = b.Loc(o, n)
        s0, s1 = sorted((s0 * lado, s1 * lado)) if ch[0] == "sol" else (s0, s1)
        t0 = 0.06 if ch[0] == "meio" else -0.06                 # aí o pano é a prumo
        g = loc.poly([(s0, t0), (s1, t0), (s1, t1), (s0, t1)])
        b.nivelar(g, b.interp_t(loc, [0.0, 20.0], [VAOS[ch]["p"][2] - 0.03, VAOS[ch]["p"][2] - 0.03 + 20 * dz]), 1.2)
        b.CHAO.append(("calcada", g))
        b.PONTOS.extend(tuple(p) for p in shapely.get_coordinates(g.segmentize(1.5)))


def fechos(x, y):
    """Cota mínima da terra por cima do fecho de cada túnel, logo atrás do pano (-inf fora daí)."""
    from . import escarpas
    z = np.full(len(x), -np.inf)
    for ch, (o, n, _) in FRONT.items():
        v = VAOS[ch]
        if v.get("solto"):
            continue
        s, t = b.Loc(o, n).st(x, y)
        pr = escarpas.PANO_BOCA[ch]["prof"]
        z[(np.abs(s) < v["r"] + 0.7) & (t < -pr + 0.1) & (t > -pr - 2.5)] = v["p"][2] + v["omb"] + v["r"] + 0.2
    return z


# ---------------------------------------------------------------- peças comuns


def tunel(m, caminho, r, omb, k=14, registar=True, pontas=None):
    """Passagem abobadada (paredes, volta perfeita e chão) ao longo de (x, y, z do chão). `pontas`: meias larguras
    do chão nas duas bocas, quando são outras, para a calçada do túnel ficar cosida à das soleiras."""
    if registar:
        b.PASSAGENS.append([[float(v) for v in p] for p in caminho])
    c = np.asarray(caminho, float)
    q = [c[0]]
    for a_, b_ in zip(c, c[1:]):
        n = max(1, int(np.linalg.norm(b_ - a_) / 1.5))
        q += [a_ + (b_ - a_) * i / n for i in range(1, n + 1)]
    a = np.linspace(0, math.pi, k + 1)
    per = [(r, 0.0), (r, omb)] + [(r * math.cos(t), omb + r * math.sin(t)) for t in a[1:-1]] + [(-r, omb), (-r, 0.0)]
    b.varrer_perfil(m, per, q, TUN, dentro=omb)
    if pontas is None:
        b.varrer_perfil(m, [(-r, 0.0), (r, 0.0)], q, CLC, dentro=1.0)
        return
    C, h = np.array(q), np.full(len(q), float(r))
    h[0], h[-1] = pontas
    E, D = (np.column_stack([K.desvio(C[:, :2], sg * h), C[:, 2]]) for sg in (1, -1))
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    for i in range(len(C) - 1):
        m.fixas[len(m.f)] = (0, 0, 1)
        m.face([E[i], E[i + 1], D[i + 1], D[i]], CLC, uv=[(s[i], r - h[i]), (s[i + 1], r - h[i + 1]), (s[i + 1], r + h[i + 1]), (s[i], r + h[i])])


def boca(m, f, r, omb, z, d1, sai=0.35, mat=TUN, folga=0.0, d0=0.0):
    """Intradorso do vão, da face (em talude ou a prumo) até ao plano vertical d1 onde começa o túnel; e a soleira. Com `folga`, o forro
    começa em d0, atrás das aduelas, com o raio maior, e fecha até ao do túnel: não atravessa o intradorso delas."""
    base = b.Face(m, f.o, f.n)
    c = shapely.get_coordinates(b.arco(0, z, r, omb, k=14))[1:]            # da base direita, por cima, à base esquerda
    for p, q in zip(c, c[1:]):
        m.fixas[len(m.f)] = tuple(b.un(np.array(base.p(0, z + omb, 0)) - (np.array(base.p(*p, 0)) + np.array(base.p(*q, 0))) / 2))
        P, Q = ((x * (r + folga) / r, z + omb + (y - z - omb) * ((r + folga) / r if y > z + omb else 1.0)) for x, y in (p, q))
        m.face([f.p(*P, d0), base.p(*p, d1), base.p(*q, d1), f.p(*Q, d0)], mat)
    m.fixas[len(m.f)] = (0, 0, 1)
    m.face([base.p(-r - folga, z, sai), base.p(r + folga, z, sai), base.p(r, z, d1), base.p(-r, z, d1)], CLC)       # a soleira continua o pavimento do túnel


def bola(m, f, s, z, d, r, pe=0.22):
    x, y, _ = f.p(s, z, d)
    b.cilindro(m, (x, y), 0.10, z, z + pe, CAN, k=8)
    m.esfera((x, y, z + pe + r * 0.95), r, REL, k=16)


def coluna(f, s0, s1, z0, z1, d0, d1, mat=CAN):
    a, c = sorted((s0, s1))
    f.extrudir(caixa(a, z0, c, z1), d0, d1, mat)


def cornija(f, s0, s1, z0, niveis, d0):
    """Fiadas sobrepostas [(altura, saliência)], cada uma mais saída; devolve a cota de cima."""
    for h, sal in niveis:
        f.extrudir(caixa(s0 - sal * 0.8, z0, s1 + sal * 0.8, z0 + h), d0, sal, CAN, tras=True)
        z0 += h
    return z0


# ---------------------------------------------------------------- frontispícios


def coroada(m, f, v):
    """V08, medida na fotografia (63,7 px por metro no plano da frontaria)."""
    z, r, omb = v["p"][2], v["r"], v["omb"]
    a = b.arco(0, z, r, omb, k=24)
    pano = caixa(-4.15, z - 0.8, 4.15, z + 6.0).difference(a).difference(caixa(-r, z - 1, r, z + 0.01))
    f.extrudir(pano, -1.6, 0.12, CAN, tras=True)
    f.extrudir(caixa(-r - 0.01, z - 0.8, r + 0.01, z - 0.02), -1.6, 0.12, CAN)
    f.aduelas(0, z, r, omb, 0.75, 0.24, n=15, d0=0.12)
    for sg in (-1, 1):
        for s0, s1 in ((1.98, 2.86), (3.10, 4.02)):
            coluna(f, sg * (s0 - 0.07), sg * (s1 + 0.07), z - 0.7, z + 0.42, 0.12, 0.62)          # soco
            coluna(f, sg * 2.80, sg * 3.16, z - 0.7, z + 5.95, 0.12, 0.44)                        # entre as duas pilastras: rego baixo, não uma fenda
            coluna(f, sg * (s0 + 0.05), sg * (s1 - 0.05), z + 0.42, z + 5.35, 0.12, 0.40)         # fuste, no fundo das juntas
            n = 8
            h = (5.35 - 0.42) / n
            for i in range(n):                                                                    # almofadas
                f.extrudir(caixa(min(sg * s0, sg * s1), z + 0.42 + h * i + 0.035, max(sg * s0, sg * s1), z + 0.42 + h * (i + 1) - 0.035), 0.38, 0.54, CAN)
            coluna(f, sg * 2.80, sg * 3.16, z + 5.30, z + 5.95, 0.12, 0.60)                       # entre os dois capitéis não fica fenda
            for i, (dz, sal) in enumerate(((0.16, 0.05), (0.20, 0.0), (0.24, 0.10))):             # capitel em três fiadas
                z0 = z + 5.35 + (0, 0.16, 0.36)[i]
                coluna(f, sg * (s0 - sal), sg * (s1 + sal), z0, z0 + dz, 0.12, 0.54 + sal)
    # entablamento: ressalta sobre os pares de pilastras
    f.extrudir(caixa(-4.1, z + 5.95, 4.1, z + 6.28), -1.6, 0.22, CAN, tras=True)
    for sg in (-1, 1):
        coluna(f, sg * 1.9, sg * 4.1, z + 5.95, z + 6.28, 0.2, 0.56)
    for z0, z1, sal in ((6.28, 6.42, 0.30), (6.42, 6.56, 0.42), (6.56, 6.72, 0.55)):
        f.extrudir(caixa(-4.0 - sal * 0.4, z + z0, 4.0 + sal * 0.4, z + z1), -1.6, sal, CAN, tras=True)
        for sg in (-1, 1):
            coluna(f, sg * (1.95 - sal * 0.2), sg * (4.0 + sal * 0.4), z + z0, z + z1, sal - 0.02, sal + 0.26)
    armas.coroada_fecho(f, 0, z + 4.88, 0.22, REL, ARF)       # escudo coroado no fecho
    # ático com as armas reais, flancos em voluta e frontão curvo
    zt = z + 6.72
    f.extrudir(caixa(-1.12, zt, 1.12, zt + 2.35), -0.75, 0.22, CAN, tras=True)
    f.extrudir(caixa(-1.04, zt + 0.04, 1.04, zt + 2.30).difference(caixa(-1.0, zt + 0.08, 1.0, zt + 2.26)), 0.2, 0.25, CAN)      # filete
    armas.coroada_reais(f, 0, zt + 0.10, 0.225, REL, ARF)
    for sg in (-1, 1):
        q = [(1.12, 0.0), (1.42, 0.0), (1.30, 0.45), (1.22, 0.9), (1.30, 1.4), (1.36, 1.75), (1.12, 1.9)]
        f.extrudir(Pg([(sg * s, zt + h) for s, h in q]), -0.6, 0.12, CAN, tras=True)
    for h0, h1, w, sal in ((2.35, 2.47, 1.24, 0.34), (2.47, 2.60, 1.38, 0.46)):
        f.extrudir(caixa(-w, zt + h0, w, zt + h1), -0.85, sal, CAN, tras=True)
    fl, w = 0.62, 1.38
    R = (w * w + fl * fl) / 2 / fl
    al = math.asin(w / R)
    t = np.linspace(math.pi / 2 + al, math.pi / 2 - al, 17)
    seg = lambda rr: [(rr * math.cos(x), zt + 2.60 + fl - R + rr * math.sin(x)) for x in t]  # noqa: E731
    f.extrudir(Pg(seg(R - 0.14)), -0.7, 0.24, CAN, tras=True)
    f.extrudir(Pg(seg(R + 0.06) + seg(R - 0.15)[::-1]), -0.85, 0.50, CAN, tras=True)
    zc = zt + 2.60 + fl + 0.04
    f.bloco(-0.07, 0.07, zc - 0.05, zc + 0.52, -0.12, 0.02, CAN)
    f.bloco(-0.22, 0.22, zc + 0.24, zc + 0.37, -0.12, 0.02, CAN)
    # meios-frontões: cornija em curva dos extremos para as volutas, com o tímpano recuado
    for sg in (-1, 1):
        c = np.array([(4.28, 0.02), (3.75, 0.22), (3.2, 0.52), (2.75, 0.88), (2.42, 1.22), (2.12, 1.46), (1.85, 1.56)])
        ln = shapely.LineString([(sg * s, zt + h) for s, h in c])
        f.extrudir(ln.buffer(0.13, cap_style="flat", join_style="mitre"), -0.55, 0.52, CAN, tras=True)
        f.extrudir(Pg([(sg * s, zt + h) for s, h in c] + [(sg * 1.85, zt), (sg * 4.28, zt)]), -0.5, 0.14, CAN, tras=True)
        for rr, d1 in ((0.36, 0.56), (0.25, 0.63), (0.12, 0.70)):
            f.extrudir(shapely.Point(sg * 1.80, zt + 1.30).buffer(rr, quad_segs=6), -0.45, d1, CAN, tras=True)
        # plinto atrás da cornija e bola, na forma aprovada da 0.8. A nuvem dá o topo 0,7 m mais baixo (81,72), mas aí as volutas
        # tapavam-nas na V08, e na fotografia veem-se inteiras: vale a fotografia
        f.bloco(sg * 2.92, sg * 3.42, zt, zt + 1.34, -0.95, -0.45, CAN)
        f.bloco(sg * 2.86, sg * 3.48, zt + 1.34, zt + 1.44, -1.01, -0.39, CAN)
        bola(m, f, sg * 3.17, zt + 1.44, -0.70, 0.30)


def meio(m, f, v):
    """V09 (27,5 px por metro): arco entre pilastras almofadadas, entablamento à altura do cordão, armas e duas bolas."""
    z, r, omb = v["p"][2], v["r"], v["omb"]
    pano = caixa(-2.72, z - 0.8, 2.72, z + 5.05).difference(b.arco(0, z, r, omb, k=24)).difference(caixa(-r, z - 1, r, z + 0.01))
    f.extrudir(pano, -1.5, 0.10, CAN, tras=True)
    f.extrudir(caixa(-r - 0.01, z - 0.8, r + 0.01, z - 0.02), -1.5, 0.10, CAN)
    f.aduelas(0, z, r, omb, 0.42, 0.20, n=13, d0=0.10)
    for sg in (-1, 1):
        s0, s1 = 1.88, 2.66
        coluna(f, sg * (s0 - 0.04), sg * (s1 + 0.06), z - 0.6, z + 0.35, 0.10, 0.44)
        coluna(f, sg * (s0 + 0.04), sg * (s1 - 0.04), z + 0.35, z + 4.45, 0.10, 0.28)
        for i in range(8):
            h = 4.10 / 8
            f.extrudir(caixa(min(sg * s0, sg * s1), z + 0.35 + h * i + 0.025, max(sg * s0, sg * s1), z + 0.35 + h * (i + 1) - 0.025), 0.27, 0.36, CAN)
        for z0, z1, sal in ((4.45, 4.58, 0.03), (4.58, 4.80, 0.0), (4.80, 5.05, 0.08)):
            coluna(f, sg * (s0 - sal), sg * (s1 + sal), z + z0, z + z1, 0.10, 0.36 + sal)
    zt = cornija(f, -2.72, 2.72, z + 5.05, ((0.28, 0.22), (0.13, 0.34), (0.16, 0.46)), -1.5)
    armas.meio(f, 0, zt, 0.02, REL, ARF)
    f.extrudir(Pg([(-1.05, zt), (1.05, zt), (0.62, zt + 1.0), (0.50, zt + 1.75), (-0.50, zt + 1.75), (-0.62, zt + 1.0)]), -0.6, 0.0, CAN, tras=True)
    for sg in (-1, 1):                                   # plinto, pirâmide e bola (V09)
        f.bloco(sg * 1.85, sg * 2.55, zt, zt + 0.62, -0.52, 0.12, CAN)
        f.bloco(sg * 1.77, sg * 2.63, zt + 0.62, zt + 0.78, -0.60, 0.20, CAN)
        x, y, _ = f.p(sg * 2.20, 0, -0.20)
        m.cilindro((x, y), 0.44, zt + 0.78, zt + 1.36, CAN, k=12, r1=0.10)
        m.esfera((x, y, zt + 1.36 + 0.30), 0.33, REL, k=16)


def gaviarra(m, f, v):
    """V10: arco redondo entre duas pilastras lisas com capitel, sem frontão; armas a cavalo do cordão; portão de madeira
    azul-esverdeado aberto para dentro."""
    z, r, omb = v["p"][2], v["r"], v["omb"]
    coluna = lambda *a: globals()["coluna"](*a, mat=CAP)  # noqa: E731
    pano = caixa(-2.05, z - 0.8, 2.05, z + 4.15).difference(b.arco(0, z, r, omb, k=24)).difference(caixa(-r, z - 1, r, z + 0.01))
    f.extrudir(pano, -1.5, 0.08, CAP, tras=True)
    f.extrudir(caixa(-r - 0.01, z - 0.8, r + 0.01, z - 0.02), -1.5, 0.08, CAP)
    f.aduelas(0, z, r, omb, 0.40, 0.15, n=11, d0=0.08, mat=CAP)
    for sg in (-1, 1):
        s0, s1 = 1.38, 2.0
        coluna(f, sg * (s0 - 0.05), sg * (s1 + 0.05), z - 0.6, z + 0.35, 0.08, 0.40)
        coluna(f, sg * s0, sg * s1, z + 0.35, z + 3.95, 0.08, 0.32)
        for z0, z1, sal in ((3.95, 4.05, 0.05), (4.05, 4.25, 0.02), (4.25, 4.42, 0.12)):
            coluna(f, sg * (s0 - sal), sg * (s1 + sal), z + z0, z + z1, -1.0, 0.32 + sal)
        # imposta à altura da nascença
        coluna(f, sg * (r - 0.02), sg * (r + 0.42), z + omb - 0.09, z + omb + 0.09, 0.08, 0.20)
    b.PORTAO.append((f, r, omb, z))
    # portão: uma folha rodada para dentro, encostada à ombreira direita
    fp = b.Face(m, f.p(r - 0.10, z, -0.55)[:2], -f.u)                  # plano da folha: paralelo à parede do túnel
    fl = shapely.box(-0.05, z + 0.04, r * 1.15, z + omb - 0.05)
    s0, z0, s1, z1 = fl.bounds
    q = lambda g, d0, d1, mt: fp.extrudir(g, d0, d1, mt, tras=True)  # noqa: E731
    sinal = -1 if (fp.o + fp.u - f.o) @ f.n > (fp.o - f.o) @ f.n else 1       # s cresce para dentro do túnel
    esp = lambda g: g if sinal > 0 else shapely.affinity.scale(g, -1, 1, origin=(0, 0))  # noqa: E731
    q(esp(fl), -0.03, 0.03, MAZ)
    for x0, x1, y0, y1 in ((s0, s1, z0, z0 + 0.14), (s0, s1, z1 - 0.14, z1), (s0, s1, (z0 + z1) / 2 - 0.07, (z0 + z1) / 2 + 0.07), (s0, s0 + 0.12, z0, z1), (s1 - 0.12, s1, z0, z1)):
        q(esp(shapely.box(x0, y0, x1, y1)), 0.03, 0.07, MAZ)
    for y0, y1 in ((z0 + 0.14, (z0 + z1) / 2 - 0.07), ((z0 + z1) / 2 + 0.07, z1 - 0.14)):
        for a_, c_ in (((s0 + .12, y0), (s1 - .12, y1)), ((s0 + .12, y1), (s1 - .12, y0))):
            q(esp(shapely.LineString([a_, c_]).buffer(0.05, cap_style="flat").intersection(shapely.box(s0 + .1, y0, s1 - .1, y1))), 0.03, 0.06, MAZ)
    for sg in (-1, 1):                                    # frades à entrada
        x, y, _ = f.p(sg * 1.05, z, 0.62)
        b.cilindro(m, (x, y), 0.17, z - 0.3, z + 0.50, CAP, k=10, r1=0.14)


def muro_baixo(m, f, z):
    """Muro baixo de pedra solta à direita da porta da Gaviarra (V10): 3,5 m a 7 m do eixo, 1 m à frente do pano."""
    s = np.array([3.5, 4.4, 5.3, 6.2, 7.0])
    h = np.array([2.05, 1.95, 1.75, 1.75, 1.6])
    for (s0, h0), (s1, h1) in zip(zip(s, h), zip(s[1:], h[1:])):
        f.extrudir(Pg([(s0, z - 1.6), (s1, z - 1.6), (s1, z + h1), (s0, z + h0)]), 0.45, 1.05, SOL, tras=True)


def armas_gaviarra(m, f, z, inc):
    """Cartela das armas coroada, acima do cordão (52,6), encostada ao parapeito."""
    f2 = b.Face(m, f.p(0, z, -inc * 6.3 + 0.10)[:2], f.n)
    armas.gaviarra(f2, 0, z + 6.2, 0.06, REL, ARF)


def juntas(g, linhas, w=0.011):
    """Parte um polígono (s, z) pelas linhas dadas, com a junta aberta de 2w."""
    g = g.difference(shapely.union_all([shapely.LineString(x).buffer(w, cap_style="flat") for x in linhas]))
    return [p for p in shapely.get_parts(g) if p.area > 0.004]


def loft(f, niveis, d, mat, k=14, fundo=False):
    """Corpo meio redondo encostado ao plano d: níveis (z, meia largura, saliência)."""
    a = np.linspace(0, math.pi, k + 1)
    an = [[f.p(rx * math.cos(t), z, d + ry * math.sin(t)) for t in a] for z, rx, ry in niveis]
    for A, B in zip(an, an[1:]):
        for i in range(k):
            c = (np.array(A[i]) + A[i + 1] + B[i] + B[i + 1]) / 4 - np.array(f.p(0, (A[i][2] + B[i][2]) / 2, d))
            f.m.fixas[len(f.m.f)] = tuple(b.un(c))
            f.m.face([A[i], A[i + 1], B[i + 1], B[i]], mat)
    f.m.fixas[len(f.m.f)] = (0, 0, 1)
    f.m.face(an[-1], mat)
    if fundo:
        f.m.fixas[len(f.m.f)] = (0, 0, -1)
        f.m.face(an[0][::-1], JUN)


def colado(f, g, niveis, d, d0, d1, mat):
    """Relevo (s, z) assente na superfície de um `loft`: sai de d0 a d1 à frente dela."""
    Z, RX, RY = np.array(niveis).T
    sup = lambda s, z: d + np.interp(z, Z, RY) * math.sqrt(max(1 - (s / np.interp(z, Z, RX)) ** 2, 0.0))  # noqa: E731
    g = shapely.make_valid(g).simplify(0.004)
    for t in b.triangulos(g):
        f.m.face([f.p(s, z, sup(s, z) + d1) for s, z in t], mat)
    for a in b.aneis(g):
        for p, q in zip(a, np.roll(a, -1, 0)):
            f.m.face([f.p(*p, sup(*p) + d0), f.p(*q, sup(*q) + d0), f.p(*q, sup(*q) + d1), f.p(*p, sup(*p) + d1)], mat)


def armas_revelim(f, z, d):
    """Armas reais da porta de fora do revelim (V15; medidas tiradas da fotografia no plano t -1,76): escudo de base redonda com as quinas
    e os castelos, dois enrolamentos de caracol grande em baixo e pequeno em cima, dois caracóis ao pé do escudo e a coroa meia
    redonda, que abre para fora. z = cimo do plinto."""
    from .armas import Relevo, curva, espiral, fita
    r = Relevo(f, 0.0, z, d, RCZ, RSB, dentro=0.34)
    esc = lambda g, sg: g if sg > 0 else shapely.affinity.scale(g, -1, 1, origin=(0, 0))  # noqa: E731
    # laje de trás, com o recorte do conjunto
    meia = [(0.0, 0.0), (0.72, 0.0), (0.72, 0.40), (0.60, 0.56), (0.48, 0.78), (0.42, 1.00), (0.42, 1.36), (0.0, 1.36)]
    r.por(shapely.union_all([esc(Pg(meia), sg) for sg in (-1, 1)]), 0.02, chanfro=0, mat=RSB)
    c, R = (0.765, 0.285), 0.245
    for sg in (-1, 1):
        # enrolamento: fita larga que desce do caracol de cima, faz a cintura e enrola em baixo
        esp = espiral(c, R - 0.05, 0.045, 1.15, -1.55, 34)
        haste = curva([(0.52, 1.255), (0.445, 1.17), (0.43, 1.02), (0.475, 0.80), (0.60, 0.61), tuple(esp[0])], 7)
        linha = np.vstack([haste, esp[1:]])
        corpo = shapely.union_all([shapely.Point(c).buffer(R, quad_segs=8), fita(haste, 0.13, 0.12), shapely.Point(0.53, 1.18).buffer(0.095, quad_segs=6),
                                   Pg([(0.40, 0.0), (0.62, 0.0), (0.62, 0.45), (0.45, 0.75), (0.40, 0.75)])])
        r.por(esc(corpo, sg), 0.09, chanfro=0.02, mat=RSB)
        r.por(esc(fita(linha, 0.105, 0.05), sg), 0.25, ate=0.0, chanfro=0.018)
        r.por(esc(fita(espiral((0.53, 1.18), 0.075, 0.014, 2.6, -1.35, 20), 0.045, 0.028), sg), 0.25, ate=0.0, chanfro=0.008)
        x = sg * c[0]
        r.bola(x, c[1], 0.21, 0.05)
        # filete de dentro da haste e caracol ao pé do escudo
        r.por(esc(fita(curva([(0.40, 1.08), (0.405, 0.80), (0.42, 0.50), (0.44, 0.14)], 6), 0.035, 0.05), sg), 0.13, ate=0.0, chanfro=0.008)
        r.por(esc(shapely.Point(0.155, 0.135).buffer(0.13, quad_segs=6), sg), 0.07, chanfro=0.015, mat=RSB)
        r.por(esc(fita(espiral((0.155, 0.135), 0.105, 0.018, 2.2, -1.5, 22), 0.046, 0.028), sg), 0.19, ate=0.0, chanfro=0.01)
        r.por(esc(fita(curva([(0.24, 0.05), (0.33, 0.12), (0.37, 0.30)], 5), 0.06, 0.03), sg), 0.12, ate=0.0, chanfro=0.012)
    r.escudo(0.255, 0.70, 0.88, alt=0.12)
    # coroa meia redonda: aro, copa que abre e o cimo; por baixo dela fica a sombra, como na fotografia
    q = z - 75.47
    N = [(76.60 + q, 0.375, 0.27), (76.70 + q, 0.385, 0.28), (76.71 + q, 0.35, 0.245), (76.80 + q, 0.355, 0.25), (76.92 + q, 0.40, 0.29), (77.02 + q, 0.46, 0.33), (77.09 + q, 0.51, 0.36), (77.15 + q, 0.52, 0.365), (77.165 + q, 0.46, 0.31)]
    dc = d + 0.02
    f.extrudir(Pg([(-0.37, 76.6 + q), (0.37, 76.6 + q), (0.40, 76.92 + q), (0.50, 77.15 + q), (-0.50, 77.15 + q), (-0.40, 76.92 + q)]), d - 0.30, dc, RCZ, tras=True)
    loft(f, N[:3], dc, RCZ, fundo=True)
    loft(f, N[2:7], dc, RSB)
    loft(f, N[6:], dc, RCZ)
    M = [(76.70 + q, 0.355, 0.25)] + N[3:]
    aro = [shapely.box(-0.33 + 0.11 * k + 0.012, 76.625 + q, -0.33 + 0.11 * (k + 1) - 0.012, 76.675 + q) for k in range(6)]
    colado(f, shapely.union_all(aro), N, dc, -0.02, 0.018, RCZ)
    for x, y, sg in ((-0.315, 76.985, -1), (-0.105, 77.0, 1), (0.105, 77.0, -1), (0.315, 76.985, 1)):
        cc = (x, y + q)
        colado(f, fita(espiral(cc, 0.062, 0.012, -math.pi / 2, 1.35 * sg, 20), 0.034, 0.02), M, dc, -0.03, 0.065, RCZ)
        colado(f, fita(curva([(x - sg * 0.11, 76.76 + q), (x - sg * 0.085, 76.86 + q), (x - 0.0 * sg, 76.925 + q)], 6), 0.045, 0.034), M, dc, -0.03, 0.06, RCZ)
    for x in (-0.21, 0.0, 0.21):                          # florões entre as volutas
        colado(f, Pg([(x - 0.018, 76.72 + q), (x + 0.018, 76.72 + q), (x + 0.036, 77.02 + q), (x, 77.12 + q), (x - 0.036, 77.02 + q)]), M, dc, -0.03, 0.07, RCZ)
    f.bloco(-0.045, 0.045, 77.10 + q, 77.27 + q, dc + 0.20, dc + 0.37, RCZ)


def fecho_revelim(f, d):
    """Segundo escudo, a cavalo do fecho do arco e da arquitrave (V15): cartela em bico com três bandas, dois rolos, coroa de contas e
    dois pés em voluta."""
    from .armas import Relevo, curva, espiral, fita
    z = 73.50
    r = Relevo(f, 0.03, z, d, RCZ, RSB, dentro=0.10)
    r.por(Pg([(-0.27, 0.76), (0.27, 0.76), (0.25, 0.52), (0.13, 0.30), (-0.13, 0.30), (-0.25, 0.52)]), 0.27, chanfro=0.03, mat=RSB)
    alvo = Pg([(-0.17, 0.72), (0.17, 0.72), (0.155, 0.52), (0.07, 0.35), (-0.07, 0.35), (-0.155, 0.52)])
    for k in (-0.11, 0.0, 0.11):
        r.por(shapely.LineString([(-0.22 + k, 0.86), (0.18 + k, 0.24)]).buffer(0.024, cap_style="flat").intersection(alvo), 0.315, ate=0.2, chanfro=0.008)
    for sg in (-1, 1):
        lado = lambda p, sg=sg: np.asarray(p, float) * [sg, 1]  # noqa: E731
        r.por(fita(lado(curva([(0.235, 0.73), (0.285, 0.60), (0.24, 0.44), (0.13, 0.31), (0.075, 0.22)], 6)), 0.075, 0.09), 0.34, ate=0.0, chanfro=0.02)
        r.por(shapely.Point(sg * 0.215, 0.735).buffer(0.075, quad_segs=5), 0.32, chanfro=0.015)
        r.por(fita(lado(espiral((0.215, 0.735), 0.056, 0.012, 0.2, 1.3, 16)), 0.032, 0.02), 0.36, ate=0.2, chanfro=0.006)
        r.por(fita(lado(curva([(0.055, 0.31), (0.08, 0.18), (0.125, 0.06)], 6)), 0.10, 0.105), 0.30, ate=0.0, chanfro=0.02)
    N = [(z + 0.80, 0.17, 0.18), (z + 0.90, 0.20, 0.23), (z + 0.93, 0.235, 0.265), (z + 1.03, 0.25, 0.28), (z + 1.04, 0.19, 0.21)]
    g = b.Face(f.m, f.p(0.03, 0, 0)[:2], f.n)
    loft(g, N, d + 0.05, RCZ, k=12, fundo=True)
    for t in np.linspace(0.12, math.pi - 0.12, 7):
        f.m.esfera(g.p(0.225 * math.cos(t), z + 1.075, d + 0.05 + 0.25 * math.sin(t)), 0.05, RCZ, k=10)


def revelim_fora(m, f, v):
    """Frontispício da porta de fora do revelim da Coroada (V15; medidas.md, 3). s conta-se do eixo da porta e d do plano das aduelas."""
    z, r, omb = v["p"][2], v["r"], v["omb"]
    zn = z + omb
    vao = b.arco(0, z, r, omb, k=28).union(caixa(-r, z - 1.2, r, z + 0.01))
    tras = -1.45
    # caixa recuada entre as pilastras e atrás das aduelas
    largo = b.arco(0, z, r + 0.06, omb, k=28).union(caixa(-r - 0.06, z - 1.2, r + 0.06, z + 0.01))      # por fora do forro (boca, folga)
    f.extrudir(caixa(-1.95, z - 1.0, 1.95, 74.05).difference(largo), tras, -0.30, JUN)
    f.extrudir(caixa(-r - 0.01, z - 1.0, r + 0.01, z - 0.02), tras, 0.0, CCZ)
    # aduelas e silhares: cinco pedras no arco, com a fiada de cima direita, e ombreiras em fiadas
    corpo = Pg([(-1.40, z - 1.0), (1.40, z - 1.0), (1.40, 73.0), (1.24, 73.0), (1.24, 73.32), (1.13, 73.32), (1.13, 74.0), (-1.13, 74.0), (-1.13, 73.32), (-1.24, 73.32), (-1.24, 73.0), (-1.40, 73.0)]).difference(vao)
    a = lambda t, R=r: (R * math.cos(t), zn + R * math.sin(t))  # noqa: E731
    L = []
    for sg in (-1, 1):
        e = lambda *q, sg=sg: [(sg * s_, z_) for s_, z_ in q]  # noqa: E731
        L += [e((0.19, 73.2), (0.19, 74.2)), e(a(math.radians(62), r - 0.1), (0.74, 73.68), (1.3, 73.68)), e((1.02, 73.68), (1.02, 74.2)),
              e(a(math.radians(33), r - 0.1), (1.13, 73.32 - 0.24), (1.6, 73.32 - 0.24)), e(a(math.radians(8), r - 0.1), (1.6, zn + 0.32))]
        L += [e((0.9, z + omb * k / 5), (1.6, z + omb * k / 5)) for k in range(1, 6)]
    for p in juntas(corpo, L, 0.012):
        f.extrudir(p, -0.32, 0.0, CCZ, tras=True)
    for sg in (-1, 1):
        s0, s1 = sorted((sg * 1.43, sg * 1.95))
        f.extrudir(caixa(s0 + 0.02, z - 1.0, s1 - 0.02, 73.70), tras, 0.06, JUN)
        alt = [z - 1.0, z + 0.62, z + 1.18, z + 1.80, z + 2.35, z + 2.95, z + 3.35, 73.70]
        for z0, z1 in zip(alt, alt[1:]):                                              # fuste liso, em fiadas
            f.extrudir(caixa(s0, z0 + 0.007, s1, z1 - 0.007), tras, 0.09, CCZ)
        for z0, z1, sal in ((73.70, 73.75, 0.05), (73.75, 73.86, 0.02), (73.86, 73.91, 0.07), (73.91, 74.03, 0.12)):
            f.extrudir(caixa(s0 - sal, z0, s1 + sal, z1), tras, 0.09 + sal, CCZ, tras=True)
    # arquitrave em duas faixas, friso e cornija
    f.extrudir(caixa(-1.90, 74.01, 1.90, 74.60), tras, 0.05, JUN)
    for z0, z1, w, d1 in ((74.01, 74.13, 1.94, 0.09), (74.142, 74.285, 1.95, 0.115), (74.295, 74.33, 1.98, 0.155), (74.342, 74.60, 1.95, 0.09)):
        f.extrudir(caixa(-w, z0, w, z1), tras, d1, CCZ, tras=True)
    niveis = ((74.60, 74.64, 1.99, 1.99, 0.125, 0.125), (74.64, 74.80, 2.00, 2.20, 0.13, 0.20), (74.80, 74.94, 2.23, 2.23, 0.215, 0.215), (74.945, 74.975, 2.26, 2.26, 0.225, 0.225),
              (74.975, 75.02, 2.27, 2.30, 0.225, 0.235), (75.02, 75.09, 2.30, 2.38, 0.235, 0.265), (75.09, 75.14, 2.40, 2.40, 0.27, 0.27))
    for z0, z1, w0, w1, d0, d1 in niveis:                      # molduras inclinadas, com o canto em meia-esquadria
        P0, P1 = ([f.p(-w, zz, tras), f.p(-w, zz, d), f.p(w, zz, d), f.p(w, zz, tras)] for zz, w, d in ((z0, w0, d0), (z1, w1, d1)))
        for i in range(3):
            m.face([P0[i], P0[i + 1], P1[i + 1], P1[i]], CCZ)
        m.face(P1, CCZ)
        m.face(P0[::-1], CCZ)
    # plinto e armas
    f.bloco(-0.86, 0.86, 75.14, 75.36, -0.75, -0.24, CCZ)
    f.bloco(-0.80, 0.80, 75.36, 75.47, -0.72, -0.28, CCZ)
    armas_revelim(f, 75.47, -0.36)
    fecho_revelim(f, 0.0)
    # pedestais: dado, cornija, pirâmide côncava e bola
    for sg in (-1, 1):
        s, d = sg * 1.71, -0.60
        f.bloco(s - 0.275, s + 0.275, 75.14, 75.69, d - 0.275, d + 0.275, CCZ)
        P = [(75.69, 0.345), (75.78, 0.345), (75.785, 0.30), (75.88, 0.275), (75.96, 0.215), (75.965, 0.18), (76.08, 0.115), (76.20, 0.08), (76.41, 0.055)]
        an = [[f.p(s + i * h, z_, d + j * h) for i, j in ((-1, 1), (1, 1), (1, -1), (-1, -1))] for z_, h in P]
        for A, B in zip(an, an[1:]):
            for i in range(4):
                m.face([A[i], A[(i + 1) % 4], B[(i + 1) % 4], B[i]], CCZ)
        m.face(an[0][::-1], CCZ)
        m.esfera(f.p(s, 76.62, d), 0.24, RCZ, k=30)
        x, y, _ = f.p(sg * 1.20, z, 0.27)                      # frades ao pé do arco
        for z0, z1, r0, r1 in ((z - 0.4, z + 0.33, 0.16, 0.17), (z + 0.33, z + 0.40, 0.195, 0.195), (z + 0.40, z + 0.47, 0.17, 0.13)):
            b.cilindro(m, (x, y), r0, z0, z1, CCZ, k=14, r1=r1)
    # faixa de tijolo e lajes finas entre o cordão e as pedras do cimo, dos dois lados do frontispício
    g = b.Face(m, f.p(0, 0, -1.385)[:2], f.n)                 # face do parapeito: t -2,80
    rg = np.random.default_rng(15)
    for s0, s1, alt in ((-7.0, -1.9, 0.62), (1.9, 7.4, 0.62)):
        for k in range(int(alt / 0.072)):
            z0, x = 74.80 + 0.072 * k, s0
            while x < s1 - 0.05:
                x1 = min(x + float(rg.uniform(0.5, 1.3)), s1)
                g.extrudir(caixa(x + 0.008, z0, x1 - 0.008, z0 + 0.055), -0.05, float(rg.uniform(0.012, 0.035)), TIJ)
                x = x1


def arco_face(m, f, v):
    """Arco liso à face do pano, da mesma pedra (porta de dentro do revelim, V16)."""
    f.aduelas(0, v["p"][2], v["r"], v["omb"], 0.30, 0.018, n=13, d0=-0.05, mat=ADE, fecho=0.0)


def pano_sol(m, f, z, r, zn):
    """A silharia à volta do arco das Portas do Sol (V13): uma folha 2 cm à frente do pano, com a mesma imagem, a mesma UV e a mesma cor,
    que se mete por ele dentro nas margens (sem degrau à vista); ao meio, o conjunto das aduelas com a sua imagem. As juntas
    são todas da mesma imagem: iguais em largura, fundura e cor."""
    from . import acabamento, escarpas, silhar
    loc = b.Loc(f.o, f.n)
    Q = []
    for P, u0, u1, cor in escarpas.SILHARES:
        s, t = loc.st(P[:, 0], P[:, 1])
        if s.max() > -4.5 and s.min() < 4.5 and np.abs(t).max() < 2.5 and P[:, 2].min() < 64.6 and s[1] > s[0]:
            Q.append((s, P[:, 2], u0, u1, cor))
    A = np.array([[q[0][i], 1.0] for q in Q for i in (0, 1)])
    a, c0 = np.linalg.lstsq(A, np.array([u for q in Q for u in q[2:4]]), rcond=None)[0]
    print(f"  silharia do Sol: {len(Q)} quadriláteros, u = {a:.4f} s + {c0:.3f}, desvio {np.abs(A @ [a, c0] - [u for q in Q for u in q[2:4]]).max():.4f}")
    if abs(c0 - silhar.U0) > 0.02:
        print("  AVISO: acertar silhar.U0 para", round(c0, 3))
    acabamento.silhar_arco(c0, zn, r)

    def cor(s, zz):
        melhor = (9e9, None)
        for S, Z, _, _, C in Q:
            x = (s - S[0]) / (S[1] - S[0])
            x_ = min(max(x, 0.0), 1.0)
            lo, hi = Z[0] + (Z[1] - Z[0]) * x_, Z[3] + (Z[2] - Z[3]) * x_
            y = (zz - lo) / max(hi - lo, 1e-6)
            y_ = min(max(y, 0.0), 1.0)
            e = abs(x - x_) + abs(y - y_)
            if e < melhor[0]:
                melhor = (e, (C[0] * (1 - x_) + C[1] * x_) * (1 - y_) + (C[3] * (1 - x_) + C[2] * x_) * y_)
            if e == 0:
                break
        return melhor[1]
    S1, S0, T0, T1 = 3.5, 2.7, silhar.Z1 + 0.02, silhar.Z1 + 0.42
    linhas_s = sorted({*(sg * w for w in silhar.DEGRAUS for sg in (-1, 1)), *(sg * w for w in (S0, S1, 0.4, 0.8, 1.44) for sg in (-1, 1)), 0.0})
    linhas_z = sorted({z - 0.3, z + 0.35, z + 0.8, z + 1.2, 60.8, zn - 0.4, *(silhar.Z0 + silhar.FIADA * i for i in range(7)), T0, T1})
    prof = lambda s, zz: -0.016 + 0.038 * min(max(min((S1 - abs(s)) / (S1 - S0), (T1 - zz) / (T1 - T0)), 0.0), 1.0)  # noqa: E731
    vao = b.arco(0, z, r, zn - z, k=14).union(caixa(-r, z - 1, r, z + 0.01))
    for s0, s1 in zip(linhas_s, linhas_s[1:]):
        for z0, z1 in zip(linhas_z, linhas_z[1:]):
            zm, sm = (z0 + z1) / 2, (s0 + s1) / 2
            adu = silhar.Z0 < zm < silhar.Z1 and abs(sm) < float(silhar.dentro_arco(sm, zm))
            for t in b.triangulos(caixa(s0, z0, s1, z1).difference(vao)):
                m.fixas[len(m.f)] = (*f.n, 0)
                m.cor[len(m.f)] = [cor(*q) for q in t]
                m.face([f.p(*q, prof(*q)) for q in t], SAR if adu else SIL, uv=[(a * q[0] + silhar.W / 2, q[1] - silhar.Z0) if adu else (a * q[0] + c0, q[1]) for q in t])
    # o bordo do vão, da folha para dentro do pano
    c = shapely.get_coordinates(b.arco(0, z, r, zn - z, k=14))[1:]
    for p, q in zip(c, c[1:]):
        m.fixas[len(m.f)] = tuple(b.un(np.array(f.p(0, zn)) - (np.array(f.p(*p)) + np.array(f.p(*q))) / 2))
        m.face([f.p(*p, 0.022), f.p(*q, 0.022), f.p(*q, -0.03), f.p(*p, -0.03)], SIL)


def sol_fora(m, f, v):
    """Portas do Sol por fora (V13; medidas.md, 1): aduelas compridas à face da silharia, mísula gasta no fecho, folha verde aberta,
    dois frades e a grelha da soleira."""
    z, r, zn = v["p"][2], v["r"], v["p"][2] + v["omb"]
    pano_sol(m, f, z, r, zn)
    # mísula
    f.extrudir(Pg([(-0.10, 62.78), (0.10, 62.78), (0.125, 63.02), (0.12, 63.22), (-0.12, 63.22), (-0.125, 63.02)]), -0.05, 0.13, CCZ, tras=True)
    f.extrudir(Pg([(-0.075, 63.20), (0.075, 63.20), (0.05, 63.36), (-0.05, 63.36)]), -0.05, 0.08, CCZ, tras=True)
    # folha: aberta para dentro, encostada à ombreira esquerda (dobradiça em t 0,04)
    w1 = 1.30
    h = b.Face(m, f.p(-r - 0.045, z, 0.0)[:2] - f.n * 0.66, f.u)              # s cresce para dentro do túnel
    x = np.linspace(0.02, w1, 9)
    cima = [min(zn + math.sqrt(max(r * r - (r - q) ** 2, 0)) - 0.04, zn + 1.05) for q in x]
    folha = Pg([(0.02, z + 0.05), (w1, z + 0.05)] + list(zip(x, cima))[::-1])
    h.extrudir(folha, -0.035, 0.03, FOL, tras=True)
    for i in range(1, 6):                                                     # tábuas
        h.extrudir(shapely.box(0.02 + (w1 - 0.02) * i / 6 - 0.006, z, 0.02 + (w1 - 0.02) * i / 6 + 0.006, z + 5).intersection(folha), 0.0, 0.034, SOM)
    aro = folha.difference(folha.buffer(-0.10, join_style="mitre"))
    h.extrudir(aro, 0.02, 0.065, FOL)
    for zz in np.arange(z + 0.55, zn + 1.0, 0.40):
        h.extrudir(shapely.box(0.02, zz, w1, zz + 0.10).intersection(folha), 0.02, 0.06, FOL)
    for zz in (z + 0.62, z + 1.85):
        h.extrudir(shapely.box(-0.02, zz, w1 * 0.8, zz + 0.045).intersection(shapely.box(-1, z, 9, 99)), 0.055, 0.072, FER)
    for sg in (-1, 1):
        q = b.Face(m, f.o, f.n).p(sg * 1.56, z, 0.60)[:2]
        for z0, z1, r0, r1 in ((z - 0.3, z + 0.60, 0.165, 0.155), (z + 0.60, z + 0.64, 0.14, 0.14), (z + 0.64, z + 0.74, 0.175, 0.17), (z + 0.74, z + 0.79, 0.17, 0.12)):
            b.cilindro(m, q, r0, z0, z1, CCZ, k=16, r1=r1)
    # grelha: caixilho e barras à face da calçada
    g0 = b.Face(m, f.o, f.n)
    cx = lambda s0, s1, t0, t1, z0, z1, mt: m.prisma([g0.p(*q)[:2] for q in ((s0, 0, t0), (s1, 0, t0), (s1, 0, t1), (s0, 0, t1))], z0, z1, mt)  # noqa: E731
    cx(-1.40, 1.34, 0.14, 0.36, z - 0.3, z + 0.012, SOM)
    for i in range(46):
        s0 = -1.40 + 2.74 * i / 46
        cx(s0, s0 + 0.032, 0.14, 0.36, z - 0.02, z + 0.026, FER)
    for t0 in (0.12, 0.35):
        cx(-1.42, 1.36, t0, t0 + 0.03, z - 0.02, z + 0.028, FER)
    # erva seca na banqueta (V13): moitas baixas de altura e densidade irregulares, com falhas
    rg = np.random.default_rng(13)
    moitas = [(s, float(rg.uniform(0.10, 0.55)), float(rg.choice([0.07, 0.11, 0.16, 0.24], p=[0.35, 0.33, 0.22, 0.10]))) for s in rg.uniform(-9.6, 9.6, 60)]
    for s0, w, alt in moitas:
        for s in rg.normal(s0, w, int(24 + 90 * w)):
            zb = float(np.interp(s, [-14, 0, 10], [65.05, 64.65, 64.1]))
            t = 0.74 + abs(float(rg.normal(0, 0.16)))
            c, al = np.array(g0.p(s, zb - 0.02, -t)), alt * rg.uniform(0.35, 1.25)
            q = np.array([*(f.u * math.cos(az := rg.uniform(-0.9, 0.9)) + f.n * math.sin(az)), 0]) * rg.uniform(0.006, 0.016)
            pt = c + np.array([*(f.u * rg.normal(0, 0.55) + f.n * rg.normal(0.15, 0.35)), 0]) * al + [0, 0, al]
            m.fixas[len(m.f)] = (*f.n * 0.7, 0.7)
            m.cor[len(m.f)] = [rg.uniform(0.5, 0.95) * np.array([1.0, rg.uniform(0.92, 1.04), rg.uniform(0.7, 0.95)])] * 3
            m.face([c - q, c + q, pt], ERJ)


def meio_vila(m, f, v):
    """Porta do Meio, face da vila (V14; medidas.md, 2): arco liso, cantos em bico, portinha com moldura, degrau e fresta, mísula com
    hera e pilastra lisa no canto poente. Aqui s conta-se do canto O das medidas."""
    from .escarpas import TONS
    n0 = len(m.f)
    f.aduelas(0, v["p"][2], v["r"], v["omb"], 0.34, 0.03, n=11, d0=-0.05, mat=ADE, fecho=0.0)
    g = b.Face(m, (78.71, -62.47), (0.3762, 0.9265))
    for s0, sg in ((-2.98, 1), (8.92, -1)):
        q = Pg([(s0, 78.14), (s0 + sg * 0.80, 78.14), (s0 + sg * 0.62, 78.22), (s0 + sg * 0.16, 79.33), (s0, 79.35)])
        i0 = len(m.f)
        g.extrudir(q, -0.62, 0.02, ALV, tras=True)
        for i in range(i0, len(m.f)):
            m.cor[i] = [np.array(TONS["meioN"][0]) * 0.72] * len(m.f[i])
    # pilastra do canto: soco e fuste em silhares lisos
    for z0, z1, s0, d1 in ((70.9, 71.72, 8.26, 0.09), (71.72, 78.14, 8.31, 0.05)):
        n = max(1, round((z1 - z0) / 0.62))
        for k in range(n):
            g.extrudir(caixa(s0, z0 + (z1 - z0) * k / n + 0.006, 8.935, z0 + (z1 - z0) * (k + 1) / n - 0.006), -0.30, d1, ADE, tras=True)
    # portinha
    p = caixa(4.51, 71.82, 5.85, 73.77)
    g.extrudir(caixa(4.26, 71.55, 6.12, 74.05).difference(p), -0.05, 0.05, ADE)
    g.extrudir(caixa(4.20, 73.80, 6.18, 74.12), -0.05, 0.07, ADE)
    for s0, s1 in ((4.52, 5.172), (5.188, 5.84)):
        g.extrudir(caixa(s0, 71.83, s1, 73.77), -0.05, 0.018, FOL)
        for k in range(1, 5):
            x = s0 + (s1 - s0) * k / 5
            g.extrudir(caixa(x - 0.004, 71.83, x + 0.004, 73.77), 0.0, 0.0195, SOM)
    g.extrudir(caixa(5.165, 71.83, 5.195, 73.77), -0.02, 0.022, SOM)
    g.extrudir(caixa(4.98, 73.02, 5.42, 73.06), 0.0, 0.05, FER)
    g.extrudir(caixa(5.27, 72.64, 5.31, 72.84), 0.0, 0.04, FER)
    # fresta gradeada
    fr = caixa(4.68, 74.73, 5.61, 75.04)
    g.extrudir(caixa(4.48, 74.53, 5.84, 75.25).difference(fr), -0.05, 0.045, ADE)
    g.extrudir(fr, -0.05, 0.006, SOM)
    g.extrudir(caixa(4.56, 74.87, 5.74, 74.90), 0.0, 0.075, FER)
    g.extrudir(caixa(5.13, 74.66, 5.16, 75.11), 0.0, 0.085, FER)
    # mísula, com a pedra que a segura
    g.extrudir(caixa(2.64, 75.20, 3.07, 75.93), -0.05, 0.035, ADE)
    g.extrudir(caixa(2.70, 75.62, 3.02, 75.93), 0.0, 0.10, CCZ)
    rg = np.random.default_rng(14)
    for _ in range(90):                                       # hera
        c = np.array(g.p(2.86 + rg.normal(0, 0.13), 75.55 + rg.normal(0, 0.12), rg.uniform(0.05, 0.14)))
        q = rg.normal(0, 0.05, (3, 3))
        m.fixas[len(m.f)] = (*g.n, 0)
        m.face([c + q[0], c + q[1], c + q[2]], HER)
    for i in range(n0, len(m.f)):                             # a cantaria desta face é do granito cinzento do pano
        if m.m[i] == ADE:
            m.cor[i] = [np.array([1.15, 1.25, 1.8]) * 0.72 * rg.uniform(0.93, 1.07)] * len(m.f[i])


def arco_liso(m, f, v, larg=0.42):
    """Vão simples no pano: só as aduelas à face, sem pilastras nem frontão."""
    f.aduelas(0, v["p"][2], v["r"], v["omb"], larg, 0.05, n=13 if v["r"] > 1.2 else 9, d0=0.0 if v.get("solto") else -0.05)


def portal_moldura(m, f, v):
    """Portal da face nascente do revelim da Gaviarra (V04): moldura clara lisa com uma cornija curta."""
    z, r, omb = v["p"][2], v["r"], v["omb"]
    g = caixa(-r - 0.5, z - 0.1, r + 0.5, z + omb + r + 0.4).difference(b.arco(0, z - 0.2, r, omb + 0.2, k=16))
    f.extrudir(g, -0.05, 0.10, CAN)
    # a soleira fica 3 m acima do fosso: o pano continua por baixo dela
    f.extrudir(caixa(-r - 0.06, z - 5.0, r + 0.06, z - 0.02), -0.7, 0.01, ALV)
    f.extrudir(caixa(-r - 0.65, z + omb + r + 0.4, r + 0.65, z + omb + r + 0.62), -0.05, 0.24, CAN, tras=True)


def patio_gaviarra(m, f, v):
    """Revelim da Gaviarra, face do pátio (Street View de set. 2017, retificado pelos cantos do pano: 23,9 x 7,05 m): arco liso de
    2,0 x 3,7 m da pedra do pano e, 4,2 m à direita, uma porta de madeira escura com uma fresta por cima."""
    z = v["p"][2]
    n0 = len(m.f)
    f.aduelas(0, z, v["r"], v["omb"], 0.34, 0.03, n=11, d0=-0.05, mat=ADE, fecho=0.0)
    # a porta pequena assenta no pano, que foge à normal do arco: recuo medido no GLB a z = 47,75, em s = 3,4 e 5,1, e talude aí
    zm, d0, d1, inc = 47.75, -0.36, -0.382, 0.234
    A, B = f.o + f.u * 3.4 + f.n * d0, f.o + f.u * 5.1 + f.n * d1
    t = b.un(B - A)
    n = np.array([t[1], -t[0]])
    f = FaceT(m, A - t * 3.4, n if n @ f.n > 0 else -n, inc, zm)
    p = caixa(3.60, z, 4.82, z + 1.86)
    fr = caixa(3.84, z + 2.90, 4.72, z + 3.20)
    f.extrudir(caixa(3.38, z - 0.4, 5.04, z + 2.12).difference(p), -0.35, 0.03, ADE)
    f.extrudir(caixa(3.66, z + 2.72, 4.90, z + 3.44).difference(fr), -0.35, 0.03, ADE)
    f.extrudir(fr, -0.35, 0.008, SOM)
    rg = np.random.default_rng(8)
    for i in range(n0, len(m.f)):
        if m.m[i] == ADE:
            m.cor[i] = [np.array([1.0, 1.0, 1.1]) * 0.72 * rg.uniform(0.93, 1.07)] * len(m.f[i])
    for s0, s1 in ((3.60, 4.205), (4.215, 4.82)):
        f.extrudir(caixa(s0, z + 0.02, s1, z + 1.86), -0.35, 0.010, JUN)
        for k in (1, 2):                                      # tábuas
            x = s0 + (s1 - s0) * k / 3
            f.extrudir(caixa(x - 0.005, z + 0.02, x + 0.005, z + 1.86), 0.0, 0.0125, SOM)
    f.extrudir(caixa(4.19, z + 0.02, 4.23, z + 1.86), -0.35, 0.014, SOM)


FRENTES = {("revelim_gaviarra", "dentro"): patio_gaviarra, ("coroada", "fora"): coroada, ("meio", "fora"): meio, ("gaviarra", "fora"): gaviarra, ("revelim_gaviarra", "fora"): portal_moldura,
          ("revelim", "fora"): revelim_fora, ("revelim", "dentro"): arco_face, ("sol", "fora"): sol_fora, ("meio", "dentro"): meio_vila}
APRUMO = {("coroada", "fora"), ("meio", "fora"), ("gaviarra", "fora"), ("revelim", "fora")}
# atrás do arco das Portas do Sol, a câmara mais larga onde a folha da porta encosta (V13): (fundo, r, altura das ombreiras)
CAMARA = {("sol", "fora"): (-2.35, 1.62, 2.62)}


def seteiras(m, f, z):
    from .escarpas import FAIXAS
    fx = next(d for d in FAIXAS if d["id"] == "e000")
    for s, h in ((-6.0, 2.05), (-4.95, 2.05), (4.85, 2.35), (5.9, 2.35)):
        zm = z + h + 0.26                                 # a face verdadeira a meio da seteira
        face = fx["xy"] + fx["nr"] * (fx["a"] + (fx["pf"] - fx["a"]) * (fx["zc"] - zm) / np.maximum(fx["zc"] - fx["pe"], 0.5))[:, None]
        q = np.array(f.p(s, zm, 0.0)[:2])
        k = np.argsort(np.hypot(*(face - q).T))[:3]
        g = FaceT(m, f.o + f.n * (float(np.mean((face[k] - q) @ f.n))), f.n, f.inc, f.z0)
        g.extrudir(caixa(s - 0.06, z + h, s + 0.06, z + h + 0.52), -0.25, 0.012, SOM)
        g.extrudir(caixa(s - 0.15, z + h - 0.09, s + 0.15, z + h + 0.61).difference(caixa(s - 0.06, z + h, s + 0.06, z + h + 0.52)), -0.25, 0.03, ALV)


def construir():
    from . import escarpas
    b.PORTAO.clear()
    pts = {}
    for pid in ELEMENTO:
        m = K.Malha()
        fim = {}
        for ponta in ("fora", "dentro"):
            ch = (pid, ponta)
            if ch not in FRONT:
                continue
            v, (o, n, inc) = VAOS[ch], FRONT[ch]
            z = v["p"][2]
            f = b.Face(m, o, n) if ch in APRUMO else FaceT(m, o, n, inc, z)
            if "face" in v and inc:
                f = FaceQ(m, o, n, inc, v["face"][2])
            FRENTES.get(ch, arco_liso)(m, f, v)
            cr = v["omb"] + v["r"]
            fundo = -1.5 if ch in APRUMO else -(inc * cr + 0.5)
            if ch == ("revelim_gaviarra", "dentro"):
                fundo = -3.0                 # o vão é mais alto do que o túnel: a diferença fecha lá dentro, à sombra
            if v.get("solto"):
                fundo = -float(escarpas.PANO_BOCA[ch]["prof"]) + 1.25
                fundo = min(fundo, -0.8)
            if ch in CAMARA:
                fc, rc, oc = CAMARA[ch]
                d1 = -0.62
                boca(m, f, v["r"], v["omb"], z, d1, mat=SIL)
                p = lambda d: (*(np.array(o) + np.array(n) * d), z)  # noqa: E731,B023
                tunel(m, [p(d1), p(fc)], rc, oc, registar=False)
                anel(m, b.Face(m, o, n), d1, z, (v["r"], v["omb"]), (rc, oc))
                fundo = fc
            else:
                boca(m, f, v["r"], v["omb"], z, fundo, **(dict(folga=0.03, d0=-0.02) if ch == ("revelim", "fora") else {}))
            fim[ponta] = (*(np.array(o) + np.array(n) * fundo), z)
            if ch == ("coroada", "fora"):
                seteiras(m, FaceT(m, o, n, inc, z), z)
            if ch == ("gaviarra", "fora"):
                armas_gaviarra(m, f, z, inc)
                muro_baixo(m, f, z)
            pts[ch] = (o, n, z)
            K.PONTOS_PORTA[f"{pid}_{ponta}"] = (o, n, z)
            loc = b.Loc(o, n)
            b.evitar(loc.poly([(-3, -4), (3, -4), (3, 9), (-3, 9)]))
            K.MEDIDAS.setdefault("portas", {})[f"{pid}_{ponta}"] = {"eixo": [round(float(c), 2) for c in o], "normal": [round(float(c), 3) for c in n], "soleira": z, "vao": round(2 * v["r"], 2), "fecho": round(cr, 2)}
        v = VAOS[(pid, "fora")]
        if "dentro" in fim:
            # o primeiro e o último troço seguem a normal do pano, para a secção encostar à boca sem cunha aberta
            reto = lambda p: tuple(np.array(fim[p]) - np.array([*pts[(pid, p)][1], 0]) * 0.8)  # noqa: E731,B023
            tunel(m, [fim["fora"], reto("fora")] + DOBRAS.get(pid, []) + [reto("dentro"), fim["dentro"]], v["r"], min(v["omb"], VAOS[(pid, "dentro")]["omb"]),
                  pontas=(CAMARA[(pid, "fora")][1], VAOS[(pid, "dentro")]["r"]) if (pid, "fora") in CAMARA else None)
            _coroa(m, pts, pid)
        elif "fora" in fim:
            p = np.array(fim["fora"])
            b.PASSAGENS.append([list(map(float, p + np.array([*pts[(pid, "fora")][1], 0]) * 1.0)), list(map(float, p - np.array([*pts[(pid, "fora")][1], 0]) * 1.5))])
        b.objeto(m, NOMES[pid], ELEMENTO[pid], "Portas", uv=2.5)


def anel(m, f, d, z, A, B):
    """Cinta no plano d entre dois contornos de vão (r, altura das ombreiras), com os mesmos pontos."""
    A, B = (shapely.get_coordinates(b.arco(0, z, r, h, k=14))[1:] for r, h in (A, B))
    for i in range(len(A) - 1):
        q = [f.p(*A[i], d), f.p(*A[i + 1], d), f.p(*B[i + 1], d), f.p(*B[i], d)]
        if shapely.Polygon([A[i], A[i + 1], B[i + 1], B[i]]).area < 1e-5:
            continue
        m.fixas[len(m.f)] = (*np.array(f.n) * (1 if B[:, 1].max() < A[:, 1].max() or abs(B[0][0]) < abs(A[0][0]) else -1), 0)
        m.face(q, TUN)


def _coroa(m, pts, pid):
    """Fecha a diferença entre o vão de cada boca e a secção do túnel (a da porta de fora): uma cinta com os mesmos pontos dos dois
    anéis, para o forro ficar ligado à boca."""
    rt = VAOS[(pid, "fora")]["r"]
    ot = min(VAOS[(pid, k)]["omb"] for k in ("fora", "dentro"))
    for ponta in ("fora", "dentro"):
        ch = (pid, ponta)
        v = VAOS[ch]
        r, omb = v["r"], v["omb"]
        o, n, z = pts[ch]
        d = -1.5 if ch in APRUMO else -(FRONT[ch][2] * (omb + r) + 0.5)
        if ch in CAMARA:
            d, r, omb = CAMARA[ch]
        if abs(omb - ot) < 0.02 and abs(r - rt) < 0.02:
            continue
        anel(m, b.Face(m, o, n), d, z, (r, omb), (rt, ot))
