"""Muralha da vila, porta norte (Rua do Carvalho) e Porta de Baixo, pedra a pedra.

Traçado, larguras e cotas da muralha: LiDAR (dados/muralhas.json). Portas: fotogrametria (i_porta_norte_vila, j_porta_de_baixo)."""
import json
import math

import numpy as np
import shapely
from scipy import ndimage as ndi

from .comum import AQUI, MED, Malha, Quadro, QuadroCurvo, degrau, fbm3, ruido3, unit
from .env_materiais import GRAO, criar
from .env_pedra import Tubo, aduelas, bloco, caixa, nucleo, pano, vao_arco

PN, PB = MED["i_porta_norte_vila"], MED["j_porta_de_baixo"]
PB_A, PB_B = np.array([-94.74, -11.26]), np.array([-98.45, -19.90])
PB_PROF = 4.2
PB_CU, PB_R, PB_ZA, PB_ZS = PB["vao"]["centro_u"], PB["vao"]["largura"] / 2, 179.55, PB["vao"]["soleira"]
PN_R, PN_ZS = PN["largura"] / 2, PN["soleira"]
PN_ZA = PN["fecho"] - PN_R


def face_pb():
    return Quadro(PB_A, PB_B, onda=0.02, semente=71)


def bloco_pb(folga=0.0):
    Q = face_pb()
    n = Q.n
    return shapely.Polygon([PB_A, PB_B, PB_B - n * PB_PROF, PB_A - n * PB_PROF]).buffer(folga, join_style="mitre")


def eixo():
    """Estações da muralha (s, x, y, largura, topo), do castelo à Porta de Baixo."""
    est = json.loads((AQUI / "dados" / "muralhas.json").read_text())["vila"]
    g = {k: np.array([e[k] for e in est], float) for k in ("s", "x", "y", "largura", "topo")}
    topo = ndi.median_filter(g["topo"], 3, mode="nearest")
    larg = ndi.gaussian_filter1d(ndi.median_filter(g["largura"], 5, mode="nearest"), 4.0, mode="nearest")
    x, y = (ndi.gaussian_filter1d(g[k], 3.0, mode="nearest") for k in ("x", "y"))
    x[0], y[0] = g["x"][0], g["y"][0]
    # sobre a porta norte, o topo da fotografia 85
    tp = PN["topo_pano"]
    zx = {-49.5: tp["x_menos49_5"], -48.4: tp["sobre_arco"], -46.0: tp["x_menos46"], -43.0: tp["x_menos43"], -42.0: tp["x_menos42"]}
    ks = sorted(zx)
    perto = (x > -50.2) & (x < -41.8)
    topo[perto] = np.interp(x[perto], ks, [zx[k] for k in ks])
    # junto ao bloco da Porta de Baixo o pano é mais baixo e sobe uma fiada de cada vez (fotografias 68, 72, 73)
    d = shapely.distance(bloco_pb(), shapely.points(x, y))
    teto = np.select([d < 2.2, d < 5.5, d < 9.0], [PB["muralha_N"]["topo_junto_ao_bloco"], 184.02, 184.35], 999.0)
    topo = np.minimum(topo, teto)
    ok = d > 0.05
    n = int(np.argmin(ok)) if not ok.all() else len(ok)
    return tuple(v[:n + 1] for v in (g["s"], x, y, larg, topo))


def linhas():
    """Faces de fora e de dentro da muralha, na ordem castelo -> Porta de Baixo."""
    s, x, y, larg, topo = eixo()
    P = np.stack([x, y], 1)
    t = unit(np.gradient(P, axis=0))
    n = np.stack([-t[:, 1], t[:, 0]], 1)       # para a vila
    return P - n * (larg / 2)[:, None], P + n * (larg / 2)[:, None], topo


def planta(folga=0.0):
    f, d, _ = linhas()
    qs = [shapely.Polygon([f[i], f[i + 1], d[i + 1], d[i]]).buffer(folga + 0.01, join_style="mitre") for i in range(len(f) - 1)]
    return shapely.union_all(qs + [bloco_pb(folga)])


def corredor_pn(folga=0.0):
    a, b = np.array(PN["centro_dentro"]), np.array(PN["centro_fora"])
    e = unit(b - a)
    return shapely.LineString([a - e * 0.6, b + e * 0.6]).buffer(PN_R + folga, cap_style="flat")


def corredor_pb(folga=0.0):
    Q = face_pb()
    a, b = Q.pos(PB_CU, 0, 0.6)[:2], Q.pos(PB_CU, 0, -PB_PROF - 0.6)[:2]
    return shapely.LineString([a, b]).buffer(PB_R + folga, cap_style="flat")


# ---------------------------------------------------------------- cor

def cor_porta_norte(Q):
    """Pano de dentro da porta norte (85): granito cinzento-escuro, cada pedra do seu tom (umas acastanhadas, outras claras),
    pintas de líquen branco e escorrências escuras."""
    tons = np.array([[0.350, 0.332, 0.312], [0.385, 0.355, 0.328], [0.315, 0.300, 0.286], [0.420, 0.402, 0.378], [0.415, 0.370, 0.310]]) * 1.02

    def f(s, z, rng):
        x, y, _ = Q.pos(s, z, 0)
        c = tons[rng.choice(5, p=[0.36, 0.27, 0.20, 0.13, 0.04])] * (1 + rng.normal(0, 0.09)) * (0.86 + 0.28 * fbm3(x, y, z * 0.8, 3.0, 431))
        c = c * (1 - 0.28 * degrau(ruido3(x, y, z * 0.25, 1.3, 435), 0.62, 0.80))
        if x > -44.6 and z < 188.2:       # em baixo à direita: pedra mais clara e partida
            c = c * 1.15
        c = c / GRAO * 1.7
        return c / max(1.0, c.max()), "pintas_env"        # a textura das pintas tem a pedra a meio tom, para o branco sobressair
    return f


def cor_muralha(Q, dentro=False):
    """Por fora, granito cinzento-claro com zonas brancas de líquen (66, 68); por dentro, cinzento-escuro acastanhado, quase
    sem líquen (85). Escorrências escuras a partir do topo."""
    def f(s, z, rng):
        x, y, _ = Q.pos(s, z, 0)
        g = fbm3(x, y, z * 0.8, 5.0, 411)
        c = (np.array([0.45, 0.405, 0.37]) if dentro else np.array([0.69, 0.68, 0.655])) * (1 + rng.normal(0, 0.10 if dentro else 0.08))
        c = c * (0.90 + 0.22 * g)
        esc = degrau(ruido3(x, y, z * 0.25, 1.6, 415), 0.62, 0.80)
        c = c * (1 - (0.20 if dentro else 0.34) * esc)
        liq = not dentro and float(degrau(g + 0.25 * (ruido3(x, y, z, 1.1, 417) - 0.5), 0.44, 0.56)) > 0.45
        return np.clip(c / GRAO, 0, 1), ("liquen_env" if liq else None)
    return f


def cor_porta(s, z, rng):
    """Porta de Baixo: a cor e o líquen vêm da imagem da frente (env_materiais._frente_porta); aqui só o tom de cada pedra."""
    tom = 0.05
    if s < 4.9 and z > 179.5:
        tom = 0.008
    if s < 4.9 and z > 179.5 and np.random.default_rng(int(s * 1000 + z * 7919)).random() < 0.16:      # na zona branca há pedras a que o líquen não pegou tão bem (74)
        tom = 0.16
    return np.full(3, 1 - abs(rng.normal(0, tom))) * np.array([1.0, 1 - 0.02 * rng.random(), 1 - 0.04 * rng.random()]), "granito_pb"


def cor_sombra(k, base=(0.60, 0.56, 0.51)):
    def f(s, z, rng):
        return np.clip(np.array(base) * k * (1 + rng.normal(0, 0.06)) / GRAO, 0, 1), None
    return f


MATERIAIS = ["granito_env", "granito_pb", "liquen_env", "junta_env", "topo_env", "lisa_env", "ferro_env", "corten_env", "inscricao_env", "pintas_env"]


def tunel(m, Q, sc, r, za, zs, d0, d1, cor, rng):
    """Paredes e abóbada de uma passagem entre as fundura d0 e d1 da face Q, com as fiadas ao comprido."""
    T = Tubo(Q, sc, r, za, zs - 0.35)
    k = max(int(round(T.h / 0.40)), 1)
    na = 11
    niv = list(np.linspace(0, T.h, k + 1)) + list(T.h + np.linspace(0, math.pi * r, na + 1)[1:]) + list(T.per - np.linspace(T.h, 0, k + 1)[1:])
    pano(m, T, d0, d1, -1.0, T.per + 1.0, cor, rng, niveis=niv, coroa=None, comp=(0.5, 0.95), rel=0.012)


def anel_ressalto(m, Q, sc, r0, za0, r1, za1, zs, d, cor, para_dentro):
    """Face que fecha a diferença entre dois vãos de raios diferentes à fundura d."""
    a = vao_arco(sc, max(r0, r1), za1 if r1 > r0 else za0, zs).difference(vao_arco(sc, min(r0, r1), za0 if r1 > r0 else za1, zs))
    a = a.intersection(shapely.box(sc - 9, zs - 0.35, sc + 9, 999))
    for tri in shapely.get_parts(shapely.constrained_delaunay_triangles(a)):
        c = np.array(tri.exterior.coords)[:3]
        P = Q.pos(c[:, 0], c[:, 1], np.full(3, -d))
        nf = (Q.pos(sc, za0, 0) - Q.pos(sc, za0, 1)) * (1 if para_dentro else -1)
        if np.cross(P[1] - P[0], P[2] - P[0]) @ nf < 0:
            P = P[::-1]
        m.plana(P, cor, "granito_env", metros=2.4)


def muralha(ctx):
    rng = np.random.default_rng(1263)
    m = Malha(MATERIAIS)
    F, D, topo = linhas()
    QF, QD = QuadroCurvo(F, onda=0.035, semente=11), QuadroCurvo(D[::-1], onda=0.035, semente=12)   # fora à direita
    sF, sD = np.array([QF.de_xy(p) for p in F]), np.array([QD.de_xy(p) for p in D])

    def zt(ss):
        o = np.argsort(ss)
        a, b = ss[o], topo[o]
        return lambda s: np.interp(s, a, b) + 0.10 * np.sin(np.asarray(s) * 2.1) * np.sin(np.asarray(s) * 0.73 + 1.0)

    def zb(Q):
        def f(s):
            s = np.asarray(s, float)
            p = np.minimum.reduce([ctx.chao(*np.moveaxis(Q.pos(s, 0 * s, 0 * s + q)[..., :2], -1, 0)) for q in (0.05, 0.4, 0.8)])
            return p - 0.35
        return f
    scF, scD = QF.de_xy(PN["centro_fora"]), QD.de_xy(PN["centro_dentro"])
    rad = PN["aduelas_radial"]
    reais = {}
    for Q, sc, ss, nome in ((QF, scF, sF, "F"), (QD, scD, sD, "D")):
        v = vao_arco(sc, PN_R, PN_ZA, PN_ZS, extra=rad)
        vaos = [v]
        cor = cor_porta_norte(Q) if nome == "D" else cor_muralha(Q)
        alto = zt(ss)
        extra = {"falhas": 0.10}
        if nome == "D":     # o topo lido na V03, degrau a degrau, e as pedras partidas em baixo à direita
            px = np.array([(-53.3, 189.93), (-51.16, 189.93), (-51.12, 190.27), (-49.2, 190.29), (-49.16, 189.98), (-47.1, 189.98), (-45.9, 190.08), (-44.34, 190.20),
                           (-44.29, 190.64), (-42.4, 190.72), (-42.0, 190.90), (-41.38, 191.13), (-41.3, 191.33), (-39.8, 191.50)])
            st = np.array([Q.de_xy((x_, np.interp(x_, D[:, 0][::-1], D[:, 1][::-1]) if D[0, 0] > D[-1, 0] else np.interp(x_, D[:, 0], D[:, 1]))) for x_ in px[:, 0]])
            o_ = np.argsort(st)
            livre = alto
            alto = lambda s: np.where((s >= st.min()) & (s <= st.max()), np.interp(s, st[o_], px[o_, 1]), livre(s))  # noqa: E731
            na_porta = lambda s: st.min() < s < st.max()  # noqa: E731
            sd = (Q.de_xy((-44.6, 28.95)), Q.de_xy((-41.5, 28.85)))
            extra = {"falhas": lambda s: 0.0 if na_porta(s) else 0.10, "ajusta": True,
                     "torto": lambda s, z: 0.022 if min(sd) < s < max(sd) and z < 188.0 else 0.0}
        if nome == "F":     # por fora, o pano chega acima das mísulas (65)
            mf = PN["matacao_fora"]
            sa, sb = sorted(QF.de_xy((x_, mf["y"])) for x_ in mf["x"])
            baixo = alto
            alto = lambda s: np.where((s > sa - 0.4) & (s < sb + 0.4), np.maximum(baixo(s), mf["cota_topo"] + 0.05), baixo(s))  # noqa: E731
        reais[nome] = pano(m, Q, 0.0, Q.L, zb(Q), alto, cor, rng, vaos=vaos, fiada=(0.31, 0.44) if nome == "D" else (0.33, 0.45), comp=(0.38, 1.0) if nome == "D" else (0.45, 1.05), rel=0.03, **extra)
        aduelas(m, Q, sc, PN_ZA, PN_R, rad, 11, cor, rng, rel=0.02)
    # miolo do topo
    k = np.linspace(0, len(sF) - 1, 4 * len(sF))
    i = np.arange(len(sF))
    a, b = np.interp(k, i, sF), np.interp(k, i, sD)
    ta = np.minimum(reais["F"](a), reais["D"](b))
    nucleo(m, QF, a, QD, b, ndi.minimum_filter1d(ta, 3), 3.2)
    # passagem: da face de fora à de dentro
    comp = float(np.linalg.norm(QF.pos(scF, 0, 0)[:2] - QD.pos(scD, 0, 0)[:2]))
    # quadro reto que liga os dois centros
    cf, cd = QF.pos(scF, 0, 0)[:2], QD.pos(scD, 0, 0)[:2]
    e = unit(cf - cd)
    t = np.array([-e[1], e[0]])
    base = Quadro(cf - t * 3, cf + t * 3)
    if base.n @ e < 0:
        base = Quadro(cf + t * 3, cf - t * 3)
    tunel(m, base, 3.0, PN_R, PN_ZA, PN_ZS, 0.03, comp - 0.03, cor_sombra(0.95), rng)
    # os dois gonzos de pedra perto da face de fora
    for sg in (-1, 1):
        q = [base.pos(3.0 + sg * (PN_R + 0.1 - k_), z, -d) for z in (186.5, 186.85) for k_, d in ((0, 0.45), (0.55, 0.45), (0.55, 0.85), (0, 0.85))]
        bloco(m, q, "granito_env", np.array([0.55, 0.53, 0.50]) / GRAO)
    # matacão por fora: cinco mísulas logo abaixo do topo
    mf = PN["matacao_fora"]
    s_m = [QF.de_xy((x_, mf["y"])) for x_ in np.linspace(mf["x"][0], mf["x"][1], mf["misulas"])]
    for s_ in s_m:      # pedras curtas e boleadas, rentes ao topo (65)
        z1, sal = mf["cota_topo"], mf["saliencia"]
        z0 = z1 - (mf["cota_topo"] - mf["cota_pe"])
        arco = [(-0.5, z0)] + [(sal * math.sin(a), z1 - 0.12 - (z1 - 0.12 - z0) * math.cos(a)) for a in np.linspace(0, math.pi / 2, 7)] + [(sal - 0.02, z1), (-0.5, z1)]
        _extrude(m, QF, s_, 0.42, arco, np.array([0.66, 0.65, 0.61]) * (1 + rng.normal(0, 0.05)) / GRAO, "liquen_env")
    ctx.anotar("muralha", topo_inicio=round(float(topo[1]), 2), topo_fim=round(float(topo[-1]), 2), comprimento=round(float(QF.L), 1))
    ctx.anotar("porta_carvalho", vao=[PN["largura"], PN["altura"]], soleira=PN_ZS, centro=[-48.4, 30.7], topo=PN["topo_pano"]["sobre_arco"])
    return m.objeto("muralha", ctx.MATS, "muralha", ctx.GRUPOS["Muralha_vila"])


def misula(m, Q, s, larg, z0, zm, ponta, sal_baixo, sal, rng, tom, grosso=0.27):
    """Pedra de baixo boleada (z0 a zm) e, por cima, pedra comprida retangular a subir para fora até à cota da ponta."""
    cor = np.array([1.0, 0.99, 0.97]) * tom * (1 + rng.normal(0, 0.04)) / GRAO
    # pedra de baixo: quarto de roda
    arco = [(-0.35, z0)] + [((sal_baixo + 0.07) * math.sin(a), zm - (zm - z0) * math.cos(a) ** 0.8) for a in np.linspace(0, math.pi / 2, 6)] + [(-0.35, zm)]
    _extrude(m, Q, s, larg * 0.98, arco, cor * 0.9, "liquen_env" if rng.random() < 0.5 else "granito_env")
    # pedra comprida: quase deitada por cima, a adelgaçar por baixo para a ponta arredondada (74, 68)
    j = rng.uniform(-0.02, 0.02)
    P = [(-0.45, zm - 0.01), (sal_baixo + 0.02, zm), (sal - 0.03, ponta - 0.14 + j), (sal + 0.02, ponta - 0.08 + j), (sal, ponta - 0.015 + j),
         (sal - 0.05, ponta + j), (-0.45, ponta - grosso * 0.42)]
    _extrude(m, Q, s, larg, P, cor * 1.05, "liquen_env" if rng.random() < 0.6 else "granito_env")


def _extrude(m, Q, s, larg, perfil, cor, mat):
    """Perfil (d, z) convexo estendido à largura, em volta de s."""
    P = np.asarray(perfil, float)
    A = Q.pos(np.full(len(P), s - larg / 2), P[:, 1], P[:, 0])
    B = Q.pos(np.full(len(P), s + larg / 2), P[:, 1], P[:, 0])
    ct = np.vstack([A, B]).mean(0)
    ds = np.random.default_rng(int(abs(s) * 1000)).random(2)
    faces = [A, B] + [np.array([A[i], A[(i + 1) % len(P)], B[(i + 1) % len(P)], B[i]]) for i in range(len(P))]
    for q in faces:
        n = np.zeros(3)
        for i in range(1, len(q) - 1):
            n += np.cross(q[i] - q[0], q[i + 1] - q[0])
        if n @ (q.mean(0) - ct) < 0:
            q = q[::-1]
        m.plana(q, cor, mat, metros=2.4, desvio=ds)


def _textura_inscricao():
    """Quatro silhares com as seis linhas da inscrição de 1263 (leitura da fotografia 86), letras cavadas."""
    from kit.materiais import MATS, material
    from kit.geometria import normais
    from kit.silhares import _fbm_periodico
    from kit.texturas import imagem
    from PIL import Image, ImageDraw, ImageFont
    if "inscricao_env" in MATS:
        return
    W, H = 1024, 421
    im = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(im)
    linhas_ = [("ITENPORE:DNI:REGIS:ALFONSI:", 10, 1014), ("PORTVGALIE:MR:FERNANDVS:CON", 6, 1016), ("POSVIT:MVRVM:ISTVM:E:M:CCC:I:", 4, 1016),
               ("MARTINVS:GOCALVI", 6, 520), ("NI:REGIS:CIRCVNDA", 10, 522), ("AC:PARTE", 20, 300)]
    linhas2 = {3: (":CASTELLARIVS:", 540, 1016), 4: ("VIT:HANC:VILLAM:", 540, 1016)}
    f = None
    for c in ("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf"):
        try:
            f = ImageFont.truetype(c, 60)
            break
        except OSError:
            continue
    h = H / 6
    for i, (t, x0, x1) in enumerate(linhas_):
        for t, x0, x1 in [(t, x0, x1)] + ([linhas2[i]] if i in linhas2 else []):
            bb = f.getbbox(t) if f else (0, 0, 10 * len(t), 12)
            L = Image.new("L", (bb[2] + 4, bb[3] + 6), 0)
            ImageDraw.Draw(L).text((0, 0), t, fill=255, font=f)
            L = L.crop((0, bb[1], bb[2], bb[3])).resize((int(x1 - x0), int(h * 0.62)), Image.LANCZOS)
            im.paste(L, (int(x0), int(h * (i + 0.2))))
    let = np.asarray(im, float) / 255
    sulco = np.zeros((H, W))
    for i in range(1, 6):
        sulco[int(h * i) - 1:int(h * i) + 1, : (300 if i == 6 else W)] = 0.35
    sulco[int(h * 3) - 3:int(h * 3) + 3] = 1.0
    sulco[int(h * 3):, 528:534] = 1.0
    g = np.asarray(Image.fromarray((_fbm_periodico(1024, 101, base=60) * 255).astype(np.uint8)).crop((0, 0, W, H)), float) / 255
    g2 = _fbm_periodico(1024, 102, base=7)[:H]
    cava = np.maximum(let * 0.9, sulco)
    base = np.array([0.60, 0.535, 0.49])
    t = base * (0.86 + 0.16 * g + 0.14 * g2)[..., None] * (1 - 0.62 * cava)[..., None]
    alt = ndi.gaussian_filter(0.6 + 0.08 * g - 0.4 * cava, 1.0)
    material("inscricao_env", (1, 1, 1), 0.93, imagem("inscricao_env", np.clip(t, 0, 1)[::1]), normal=imagem("inscricao_env_n", normais(alt, 2.0)), forca=1.0, vcor=True)


def porta_baixo(ctx):
    rng = np.random.default_rng(1170)
    m = Malha(MATERIAIS)
    Q = face_pb()
    L = Q.L
    pe = PB_ZS - 0.45
    per = PB["topo"]["perfil"]
    zt = lambda s: np.interp(s, [p[0] for p in per], [p[1] for p in per]) + 0.02  # noqa: E731
    rad = PB["aduelas"]["radial"]
    fil = PB["filete"]
    ins = PB["inscricao"]
    fora_arco = shapely.Point(PB_CU, PB_ZA).buffer(PB_R + rad + 0.02, 32).intersection(shapely.box(0, PB_ZA - 0.08, 20, 999))
    vao = shapely.union_all([vao_arco(PB_CU, PB_R, PB_ZA, PB_ZS), fora_arco])
    imp = [shapely.box(u[0], PB["impostas"]["cota"][0], u[1], PB["impostas"]["cota"][1]) for u in (PB["impostas"]["u_dir"], PB["impostas"]["u_esq"])]
    painel = shapely.box(ins["u"][0], ins["cota"][0], ins["u"][1], ins["cota"][1])
    # fiadas à cota das peças que as interrompem (imposta, inscrição, topo do bloco)
    niv = [177.0 - 0.45]
    for alvo in (177.35, 179.22, 179.47, 184.12, 184.45, 184.62):
        k = max(int(round((alvo - niv[-1]) / 0.385)), 1)
        niv += list(np.linspace(niv[-1], alvo, k + 1)[1:])
    pano(m, Q, 0.0, L, pe, zt, cor_porta, rng, vaos=[vao, *imp, painel], niveis=niv, comp=(0.5, 1.0), rel=0.018, coroa=0.55)
    aduelas(m, Q, PB_CU, PB_ZA, PB_R, rad, PB["aduelas"]["numero"], lambda s, z, r: (np.clip(np.array([0.68, 0.65, 0.61]) * (1 + r.normal(0, 0.05)) / GRAO, 0, 1),
            "liquen_env" if (s < 4.9 and r.random() < 0.4) else None), rng, rel=0.012, sal=0.012)
    # filete saliente (guarda-pó) à volta das aduelas
    aduelas(m, Q, PB_CU, PB_ZA, PB_R + rad, fil["largura"], 9, lambda s, z, r: (np.array([0.62, 0.61, 0.57]) / GRAO, None), rng, rel=0.006, sal=fil["saliencia"], ch=0.03)
    r0, r1 = PB_R + rad, PB_R + rad + fil["largura"]
    a = np.linspace(0, math.pi, 25)
    for a0, a1 in zip(a[:-1], a[1:]):       # a espessura do filete por baixo e por cima
        for r in (r0, r1):
            P = [Q.pos(PB_CU + r * math.cos(x), PB_ZA + r * math.sin(x), d) for x, d in ((a0, -0.02), (a1, -0.02), (a1, fil["saliencia"] - 0.01), (a0, fil["saliencia"] - 0.01))]
            P = np.array(P)
            rd = P.mean(0) - Q.pos(PB_CU, PB_ZA, 0.04)
            if np.cross(P[1] - P[0], P[2] - P[0]) @ rd * (1 if r == r1 else -1) < 0:
                P = P[::-1]
            m.plana(P, np.array([0.50, 0.485, 0.45]) / GRAO, "granito_env")
    # impostas: bloco liso saliente
    for u in (PB["impostas"]["u_dir"], PB["impostas"]["u_esq"]):
        z0, z1 = PB["impostas"]["cota"]
        s_ = PB["impostas"]["saliencia"]
        q = [Q.pos(a_, z, d) for z in (z0 + 0.01, z1 - 0.01) for a_, d in ((u[0], -0.4), (u[1], -0.4), (u[1], s_), (u[0], s_))]
        bloco(m, q, "granito_env", np.array([0.60, 0.57, 0.53]) / GRAO)
    # inscrição de 1263
    u0, u1 = ins["u"]
    z0, z1 = ins["cota"]
    P = np.array([Q.pos(u0 + 0.01, z0, 0.006), Q.pos(u1 - 0.01, z0, 0.006), Q.pos(u1 - 0.01, z1, 0.006), Q.pos(u0 + 0.01, z1, 0.006)])
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)
    if np.cross(P[1] - P[0], P[2] - P[0]) @ (Q.pos(0, 0, 1) - Q.pos(0, 0, 0)) < 0:
        P, uv = P[::-1], uv[::-1]
    m.plana(P, (1, 1, 1), "inscricao_env", uv=uv)
    # soco de seis pedras grandes à direita do vão
    so = PB["soco"]
    cortes = np.concatenate([[so["u"][0]], so["u"][0] + np.cumsum([1.15, 0.45, 0.50, 0.42, 0.40, 0.93])])
    for a_, b_ in zip(cortes[:-1], cortes[1:]):
        top = so["topo"] + rng.uniform(-0.05, 0.05)
        sal = so["saliencia"] + rng.uniform(-0.03, 0.05)
        P = [Q.pos(a_ + 0.012, z, d) for z, d in ((176.5, sal), (top - 0.07, sal), (top, sal - 0.07), (top + 0.01, -0.1))]
        R = [Q.pos(b_ - 0.012, z, d) for z, d in ((176.5, sal), (top - 0.07, sal), (top, sal - 0.07), (top + 0.01, -0.1))]
        c = np.array([0.50, 0.475, 0.45]) * (1 + rng.normal(0, 0.06)) / GRAO
        for i in range(3):
            q = np.array([P[i], R[i], R[i + 1], P[i + 1]])
            if np.cross(q[1] - q[0], q[2] - q[0]) @ (Q.pos(0, 0, 1) - Q.pos(0, 0, 0) + [0, 0, 0.5]) < 0:
                q = q[::-1]
            m.plana(q, c, "granito_env", metros=2.4, desvio=rng.random(2))
        for q in (P, R):
            q = np.array([*q, q[0] * [1, 1, 0] + [0, 0, 176.5]])[:4]
            n = np.cross(q[1] - q[0], q[2] - q[0])
            fora = (R[0] - P[0]) * (1 if q[0] @ (R[0] - P[0]) > (P[0] + R[0]) @ (R[0] - P[0]) / 2 else -1)
            m.plana(q if n @ fora > 0 else q[::-1], c, "granito_env")
    # mísulas do matacão; a ponta fica a 184,69 pela V12 e pela V11 (a 184,95 de medidas subia 0,3 m de mais)
    ms = PB["misulas"]
    for u in ms["u"]:
        misula(m, Q, u, ms["largura"], ms["pe"], ms["topo_pedra_baixa"] - 0.03, 184.69, ms["saliencia_pedra_baixa"], ms["saliencia_ponta"] - 0.08, rng, 0.66)
    for a_, b_ in zip(ms["u"][:-1], ms["u"][1:]):      # pedra miúda entre elas
        x = a_ + ms["largura"] / 2
        while x < b_ - ms["largura"] / 2 - 0.05:
            w = min(rng.uniform(0.10, 0.17), b_ - ms["largura"] / 2 - x)
            h = rng.uniform(0.10, 0.20)
            q = [Q.pos(p, z, d) for z in (184.3, 184.45 + h) for p, d in ((x, -0.45), (x + w, -0.45), (x + w, -0.08), (x, -0.08))]
            bloco(m, q, "granito_env", np.array([0.42, 0.40, 0.37]) * (1 + rng.normal(0, 0.1)) / GRAO)
            x += w
    # os outros três lados do bloco e o topo
    n = Q.n
    a, b = PB_A, PB_B
    ad, bd = a - n * PB_PROF, b - n * PB_PROF
    escuro = lambda s, z, r: (np.clip(np.array([0.50, 0.465, 0.435]) * (1 + r.normal(0, 0.06)) / GRAO, 0, 1), None)  # noqa: E731
    pano(m, Quadro(ad, a, 0.02, 72), 0, PB_PROF, pe, 184.2, cor_muralha(Quadro(ad, a)), rng, coroa=0.55, comp=(0.5, 1.0))
    pano(m, Quadro(b, bd, 0.02, 73), 0, PB_PROF, pe, 184.1, escuro, rng, coroa=0.55, comp=(0.5, 1.0))
    Qd = Quadro(bd, ad, 0.02, 74)
    scd = L - PB_CU
    r2, za2 = 1.30, 179.95
    zs2 = float(ctx.chao(*Qd.pos(scd, 0, 0.5)[:2]))
    pano(m, Qd, 0, L, min(pe, zs2 - 0.3), 184.2, cor_muralha(Qd, True), rng, vaos=[vao_arco(scd, r2, za2, zs2, extra=0.45)], coroa=0.55, comp=(0.5, 1.0))
    aduelas(m, Qd, scd, za2, r2, 0.45, 11, cor_sombra(1.0), rng)
    s_ = np.linspace(0.3, L - 0.3, 40)
    nucleo(m, Q, s_, Qd, L - s_, np.interp(s_, [p[0] for p in per], [p[1] for p in per]), PB_PROF)
    # passagem: vão de fora mais estreito, ressalto e corpo largo
    cor_t = cor_sombra(0.92, (0.56, 0.51, 0.46))
    tunel(m, Q, PB_CU, PB_R, PB_ZA, PB_ZS, 0.03, 0.95, cor_t, rng)
    tunel(m, Q, PB_CU, r2, za2, PB_ZS, 0.95, PB_PROF - 0.03, cor_t, rng)
    anel_ressalto(m, Q, PB_CU, PB_R, PB_ZA, r2, za2, PB_ZS, 0.95, np.array([0.45, 0.42, 0.38]) / GRAO, True)
    # marco informativo escuro à esquerda, com o pé azulado
    c = Q.pos(1.70, 0, 0.45)[:2]          # V12: o pé lê-se a u 1,70 e a altura é de 1,3 m
    zc = float(ctx.chao(*c))
    caixa(m, c, Q.t, 0.42, 0.14, zc - 0.2, zc + 0.32, "lisa_env", (0.30, 0.45, 0.50), 0.10)
    caixa(m, c, Q.t, 0.378, 0.126, zc + 0.32, zc + 1.30, "lisa_env", (0.24, 0.24, 0.25), 0.42)
    ctx.anotar("porta_baixo", chao_fora=PB["chao_fora"], topo=184.6, vao=[2 * PB_R, round(PB_ZA + PB_R - PB_ZS, 2)], altura_fora=7.6)
    return m.objeto("porta_baixo", ctx.MATS, "porta_baixo", ctx.GRUPOS["Muralha_vila"])


def construir(ctx):
    criar()
    _textura_inscricao()
    muralha(ctx)
    porta_baixo(ctx)
