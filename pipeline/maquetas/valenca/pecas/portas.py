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
from .base import K, SOL, ADU, ALV, ARF, CAN, CAP, COD, FER, GUA, MAZ, MV, REL, SOM, TUN, CLC, LAJ

caixa = shapely.box
Pg = shapely.Polygon

# (porta, ponta) -> eixo na face, normal para fora, meia largura e altura das ombreiras
_v = lambda x, y, z, nx, ny, r, omb, **k: dict(p=(x, y, z), n=(nx, ny), r=r, omb=omb, **k)  # noqa: E731
VAOS = {
    ("coroada", "fora"): _v(-3.2, -325.2, 73.45, 0.18, -0.984, 1.45, 3.35),
    ("coroada", "dentro"): _v(-7.6, -304.7, 74.12, 0.02, 1.0, 1.45, 2.75),
    ("revelim", "fora"): _v(-12.8, -390.9, 69.9, -0.66, -0.75, 1.25, 2.1),
    ("revelim", "dentro"): _v(-1.3, -379.0, 71.3, 0.66, 0.75, 1.25, 2.1),
    ("meio", "fora"): _v(73.6, -77.5, 71.8, -0.345, -0.939, 1.4, 2.65),
    ("meio", "dentro"): _v(78.6, -63.0, 71.15, 0.2, 0.98, 1.4, 2.5),
    ("sol", "fora"): _v(152.4, -33.7, 59.2, 0.866, -0.5, 1.5, 2.5),
    ("sol", "dentro"): _v(135.7, -24.8, 62.75, -0.86, 0.5, 1.5, 2.3),
    ("gaviarra", "fora"): _v(52.1, 328.3, 46.3, 0.974, -0.225, 1.2, 2.5),
    ("gaviarra", "dentro"): _v(51.2, 307.8, 54.9, -0.71, -0.71, 1.2, 2.3),
    ("gaviarra_portal", "fora"): _v(71.5, 317.8, 44.42, 0.84, 0.55, 1.0, 1.5, solto=True),
    ("revelim_gaviarra", "fora"): _v(133.5, 319.0, 46.0, 1.0, 0.0, 0.95, 1.6, alto=True),
    ("revelim_gaviarra", "dentro"): _v(117.6, 319.0, 46.15, -1.0, 0.0, 0.95, 1.6),
}
# pontos intermédios dos túneis que dobram (x, y, z): na Gaviarra a subida de 46,3 a 54,9 faz-se toda debaixo de terra
# (hipótese: não se vê de fora como se sobe)
DOBRAS = {"gaviarra": [(47.3, 329.4, 47.5), (45.3, 326.6, 48.7), (54.9, 311.5, 54.6)]}
ELEMENTO = {"coroada": "porta_coroada", "revelim": "porta_revelim", "meio": "porta_meio", "sol": "portas_sol", "gaviarra": "porta_gaviarra",
            "gaviarra_portal": "porta_gaviarra", "revelim_gaviarra": "porta_gaviarra"}
NOMES = {"coroada": "Porta_Coroada", "revelim": "Porta_Revelim_Coroada", "meio": "Porta_Meio", "sol": "Portas_Sol", "gaviarra": "Porta_Gaviarra",
         "gaviarra_portal": "Portal_Gaviarra", "revelim_gaviarra": "Portal_Revelim_Gaviarra"}
FRONT = {}        # (porta, ponta) -> (origem na face à cota da soleira, normal do pano, inclinação da face)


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
        loc = b.Loc(o, n)
        r = v["r"]
        prof = float((o - np.array(k["q"])) @ n) - k["ob"]       # da face à aresta de trás do maciço
        dentro = 6.0 if v.get("solto") else prof - 0.02
        b.BURACOS.append(loc.poly([(-r - 0.25, -dentro if not v.get("solto") else -0.7), (r + 0.25, -dentro if not v.get("solto") else -0.7), (r + 0.25, -0.05), (-r - 0.25, -0.05)]))
        k["prof"] = prof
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
    for ch, s0, s1, t1, dz in ((("coroada", "dentro"), -4.4, 4.4, 8.2, 0.0), (("meio", "dentro"), -4.0, 4.0, 3.8, -0.045), (("revelim_gaviarra", "dentro"), -2.4, 2.4, 8.2, -0.01),
                               (("sol", "dentro"), -5.0, 24.2, 5.4, 0.03)):
        o, n, _ = FRONT[ch]
        loc = b.Loc(o, n)
        s0, s1 = sorted((s0 * lado, s1 * lado)) if ch[0] == "sol" else (s0, s1)
        g = loc.poly([(s0, -0.06), (s1, -0.06), (s1, t1), (s0, t1)])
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


def tunel(m, caminho, r, omb, k=14):
    """Passagem abobadada (paredes, volta perfeita e chão) ao longo de (x, y, z do chão)."""
    b.PASSAGENS.append([[float(v) for v in p] for p in caminho])
    c = np.asarray(caminho, float)
    q = [c[0]]
    for a_, b_ in zip(c, c[1:]):
        n = max(1, int(np.linalg.norm(b_ - a_) / 1.5))
        q += [a_ + (b_ - a_) * i / n for i in range(1, n + 1)]
    a = np.linspace(0, math.pi, k + 1)
    per = [(r, 0.0), (r, omb)] + [(r * math.cos(t), omb + r * math.sin(t)) for t in a[1:-1]] + [(-r, omb), (-r, 0.0)]
    b.varrer_perfil(m, per, q, TUN, dentro=omb)
    b.varrer_perfil(m, [(-r, 0.0), (r, 0.0)], q, CLC, dentro=1.0)


def boca(m, f, r, omb, z, d1, sai=0.35):
    """Intradorso do vão, da face (em talude ou a prumo) até ao plano vertical d1 onde começa o túnel; e a soleira."""
    base = b.Face(m, f.o, f.n)
    c = shapely.get_coordinates(b.arco(0, z, r, omb, k=14))[1:]            # da base direita, por cima, à base esquerda
    for p, q in zip(c, c[1:]):
        m.fixas[len(m.f)] = tuple(b.un(np.array(base.p(0, z + omb, 0)) - (np.array(base.p(*p, 0)) + np.array(base.p(*q, 0))) / 2))
        m.face([f.p(*p, 0.0), base.p(*p, d1), base.p(*q, d1), f.p(*q, 0.0)], TUN)
    m.fixas[len(m.f)] = (0, 0, 1)
    m.face([base.p(-r, z, sai), base.p(r, z, sai), base.p(r, z, d1), base.p(-r, z, d1)], CLC)       # a soleira continua o pavimento do túnel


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
        f.bloco(sg * 2.92, sg * 3.42, zt, zt + 1.34, -0.95, -0.45, CAN)       # plinto atrás da cornija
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


FRENTES = {("coroada", "fora"): coroada, ("meio", "fora"): meio, ("gaviarra", "fora"): gaviarra, ("revelim_gaviarra", "fora"): portal_moldura}
APRUMO = {("coroada", "fora"), ("meio", "fora"), ("gaviarra", "fora")}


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
            FRENTES.get(ch, arco_liso)(m, f, v)
            cr = v["omb"] + v["r"]
            fundo = -1.5 if ch in APRUMO else -(inc * cr + 0.5)
            if v.get("solto"):
                fundo = -float(escarpas.PANO_BOCA[ch]["prof"]) + 1.25
                fundo = min(fundo, -0.8)
            boca(m, f, v["r"], v["omb"], z, fundo)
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
            tunel(m, [fim["fora"], reto("fora")] + DOBRAS.get(pid, []) + [reto("dentro"), fim["dentro"]], v["r"], min(v["omb"], VAOS[(pid, "dentro")]["omb"]))
            _coroa(m, pts, pid)
        elif "fora" in fim:
            p = np.array(fim["fora"])
            b.PASSAGENS.append([list(map(float, p + np.array([*pts[(pid, "fora")][1], 0]) * 1.0)), list(map(float, p - np.array([*pts[(pid, "fora")][1], 0]) * 1.5))])
        b.objeto(m, NOMES[pid], ELEMENTO[pid], "Portas", uv=2.5)


def _coroa(m, pts, pid):
    """Fecha a diferença entre o vão da boca e a secção do túnel, quando a boca é mais alta: uma cinta com os mesmos pontos
    dos dois anéis, para o forro ficar ligado à boca."""
    r = VAOS[(pid, "fora")]["r"]
    ot = min(VAOS[(pid, k)]["omb"] for k in ("fora", "dentro"))
    for ponta in ("fora", "dentro"):
        v = VAOS[(pid, ponta)]
        if v["omb"] - ot < 0.02:
            continue
        o, n, z = pts[(pid, ponta)]
        inc = FRONT[(pid, ponta)][2]
        d = -1.5 if (pid, ponta) in APRUMO else -(inc * (v["omb"] + r) + 0.5)
        f = b.Face(m, o, n)
        A, B = (shapely.get_coordinates(b.arco(0, z, r, h, k=14))[1:] for h in (v["omb"], ot))
        for i in range(1, len(A) - 2):
            m.fixas[len(m.f)] = (*np.array(n), 0)
            m.face([f.p(*A[i], d), f.p(*A[i + 1], d), f.p(*B[i + 1], d), f.p(*B[i], d)], TUN)
