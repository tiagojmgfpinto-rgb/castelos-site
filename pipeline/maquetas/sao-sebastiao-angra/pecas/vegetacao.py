"""Vegetação: araucária em andares, as duas árvores redondas junto ao baluarte SO, canas a NE e no talude do estaleiro (onde a
nuvem as vê, com a altura dela), plantação da encosta poente em linhas, gramíneas altas e canteiros do largo norte."""
import bpy
from scipy import ndimage as ndi

from kit import arvores as karv

from . import terreno
from .chao import ESTALEIRO, GARAGEM, ILHA_N, PLANTACAO, RAMPA_G, RELVA_NE, classes
from .bateria import FORA
from .geo import *  # noqa: F403
from . import mar
from .planta import CENTRO, CONTORNO, DISCO, RAIO

LIVRE = shapely.union_all([CONTORNO.buffer(2.4), FORA.buffer(1.2), ESTALEIRO.buffer(1.6), GARAGEM.buffer(1.2), RAMPA_G.buffer(1.0)])


def folha(o, b, dir_h, alt, sai, larg, mat, dobra=.6):
    """Folha comprida: sobe a prumo e dobra para fora na direção `dir_h`; dois troços a afinar até à ponta."""
    b, d = np.asarray(b, float), np.array([dir_h[0], dir_h[1], 0.0])
    w = np.array([-d[1], d[0], 0]) * larg / 2
    m_ = b + d * sai * .3 + (0, 0, alt * dobra)
    p = b + d * sai + (0, 0, alt)
    n = np.array([d[0], d[1], .6])
    o.face([b - w, b + w, m_ + w * .8, m_ - w * .8], mat, n)
    o.face([m_ - w * .8, m_ + w * .8, p], mat, n)


def tufo(o, x, y, z, alt, raio, n, mats, rng, larg=.12, erecto=.4):
    a0 = rng.uniform(0, 6.3)
    for i in range(n):
        a = a0 + i * 2.4 + rng.uniform(-.3, .3)
        d = (math.cos(a), math.sin(a))
        r = raio * rng.uniform(0, .45)
        h = alt * rng.uniform(.65, 1.05)
        folha(o, (x + d[0] * r, y + d[1] * r, z - .1), d, h, raio * rng.uniform(erecto, 1), larg * rng.uniform(.8, 1.25), mats[int(rng.integers(len(mats)))])


def araucaria(m):
    """Araucária-de-norfolk única (5,7; 8,2): tronco à vista, 19 andares de ramos que sobem na ponta e, entre eles,
    raminhos curtos que tapam o tronco (fotos 08, 17 e 37)."""
    tr = m("Arvores_araucaria_tronco", "Vegetacao", None, True)
    co = m("Arvores_araucaria_copa", "Vegetacao", None)
    rng = np.random.default_rng(3)
    c, z0, zt = np.array([5.7, 8.2]), 26.2, 43.1
    H = zt - z0
    tr.revolucao(c, [(.30, z0), (.22, z0 + 1.2), (.15, z0 + H * .5), (.09, z0 + H * .85), (.02, zt)], "tronco", 10)
    N = 19
    r_ = rng
    for k in np.arange(0, N - .6, .5):
        t = k / (N - 1)
        entre = k % 1 > 0                   # andar de enchimento, curto, junto ao tronco
        rng = np.random.default_rng(300 + int(k)) if entre else r_
        z = z0 + 1.0 + (H - 2.2) * (1 - (1 - t) ** 1.12)
        R = (2.75 * (1 - t) ** .95 * (.8 if k == 0 else 1) + .34) * (.55 if entre else 1)
        nr = 7 if entre else 8 if k < 12 else 6
        a0 = rng.uniform(0, 6.3)
        for i in range(nr):
            a = a0 + 2 * math.pi * i / nr + rng.uniform(-.13, .13)
            u = np.array([math.cos(a), math.sin(a)])
            w = esq(u)
            L = R * rng.uniform(.88, 1.06)

            def eixo(s):         # o ramo sai horizontal, cede um pouco e levanta na ponta
                return np.array([*(c + u * s * L), z + L * (-.10 * s + .30 * s ** 2.2)])
            co.tubo([eixo(s) for s in (0, .35, .7, 1)], .035 + .03 * (1 - t), "araucaria", 4)
            q = max(5, int(L * 5.6))
            for j in range(q):
                s = .05 + .95 * (j + .5) / q
                p = eixo(s)
                b = (.30 + .62 * (1 - t)) * math.sin(math.pi * min(1, .28 + .8 * (1 - s))) + .1
                for lado in (-1, 1):
                    for el, f in ((.30, 1.0), (.95, .62)):
                        d = np.array([*(w * lado * .78 + u * .55), el + rng.uniform(-.08, .12)])
                        pt = p + unit(d) * b * f * rng.uniform(.85, 1.15)
                        lat = np.array([*u, 0]) * .085
                        co.face([p - lat, p + lat, pt], "araucaria_clara" if (j + i) % 3 == 0 or t > .8 else "araucaria", (0, 0, 1))
                        co.face([p - (0, 0, .05), p + (0, 0, .11), pt], "araucaria", (u[0], u[1], 0))


def redondas():
    """As duas árvores redondas do pé do baluarte SO: posição, altura e copa da nuvem."""
    lista = [{"x": -57.4, "y": 6.0, "z": terreno.z(-57.4, 6.0), "h": 5.6, "raio": 2.9, "tipo": "folhosa"},
             {"x": -61.3, "y": -3.4, "z": terreno.z(-61.3, -3.4), "h": 4.7, "raio": 2.3, "tipo": "folhosa"}]
    karv.plantar(lista, pai=grupo("Vegetacao"), nome="arvores_poente", semente=4, tronco_frac=.22, elemento=None, cores={"folhosa": (.17, .25, .08)})
    for o in list(bpy.data.objects):
        if o.name.startswith("arvores_poente") and o not in OBJETOS:
            OBJETOS.append(o)


def canas(m):
    o = m("Vegetacao_canas", "Vegetacao", None)
    D = ndi.maximum_filter(terreno.MDS - terreno.MDT, 3)
    X, Y = terreno.X, terreno.Y
    ne = (X > 36) & (Y > -4)
    oeste = (X < -45) & (Y < 1) & (Y > -66) & ~((X > -54) & (Y < -36))      # junto à bateria há erva e só o canavial do muro (V11)
    c = classes()
    ruas = shapely.union_all([c[k] for k in ("asfalto", "passeio", "calcada", "relva", "tinta", "rocha") if k in c]).buffer(.8)
    fora = terreno.dentro(LIVRE) | terreno.dentro(ruas) | (np.hypot(X - CENTRO[0], Y - CENTRO[1]) > RAIO - 2) | (np.hypot(X + 57.4, Y - 6) < 5) | (np.hypot(X + 61.3, Y + 3.4) < 4)
    ok = (D > 1.3) & (ne | oeste) & ~fora & (terreno.Z > 3.2)
    pat = mar.patamar_xy(.4)
    nada = Malha("nada", "Vegetacao")          # o que cai no patamar do mar sorteia-se na mesma, para o resto não mudar de sítio
    r, r2 = np.random.default_rng(6), np.random.default_rng(66)
    k = 0
    for i in range(0, X.shape[0], 2):
        for j in range((i // 2) % 2, X.shape[1], 2):
            if not ok[i, j] or r.random() > .8:
                continue
            x, y = X[i, j] + r.uniform(-.4, .4), Y[i, j] + r.uniform(-.4, .4)
            h = min(max(D[i, j] * .8, 1.5), 4.2)
            tufo(nada if ne[i, j] and pat.contains(Point(x, y)) else o, x, y, terreno.z(x, y), h, 1.0, 5, ("cana_ne", "palha", "cana_ne", "cana_seca") if ne[i, j] else ("cana", "cana", "folha", "cana_seca"), r, .17, .3)
            if ne[i, j] and not pat.contains(Point(x, y)):          # pé fechado, mais verde e mais baixo (foto do lado do mar)
                tufo(o, x + r2.uniform(-.5, .5), y + r2.uniform(-.5, .5), terreno.z(x, y), h * .62, 1.0, 6, ("cana_ne", "folha", "palha", "cana_ne"), r2, .20, .4)
            k += 1
    # canavial seco encostado ao muro transversal da bateria (V11)
    for _ in range(26):
        x, y = r.uniform(-50.6, -47.0), r.uniform(-62.2, -60.4)
        tufo(o, x, y, terreno.z(x, y), r.uniform(2.0, 3.0), .6, 6, ("cana_seca", "cana_seca", "cana"), r, .055, .2)
    # mato no fundo entre a rampa e o muro transversal (foto 50)
    mato, dentro_ = m("Vegetacao_mato_bateria", "Vegetacao", None), Polygon([(-52.0, -62.6), (-46.3, -61.8), (-47.2, -50), (-50, -44), (-56.5, -44), (-53.8, -55)])
    dentro_ = dentro_.difference(LIVRE.buffer(-1.0))
    for _ in range(900):
        x, y = r.uniform(-57, -46), r.uniform(-62.6, -44)
        if dentro_.contains(Point(x, y)):
            tufo(mato, x, y, terreno.z(x, y), r.uniform(.3, .8), r.uniform(.35, .6), 13, (("folha", "plantas"), ("folha_escura", "folha"), ("plantas", "cana"))[_ % 3], r, .09, .5)
    print(f"  {k} tufos de canas")


def encosta(m):
    """Plantação da encosta poente: linhas quase norte-sul a cada 1,3 m, e três gramíneas altas (aérea a 5 cm)."""
    o = m("Vegetacao_plantacao", "Vegetacao", None)
    r = np.random.default_rng(17)
    g = PLANTACAO.difference(CONTORNO.buffer(3.4)).difference(Point(-57.4, 6).buffer(3.2))
    shapely.prepare(g)
    d = unit((-.06, 1.0))
    w = np.array([d[1], -d[0]])
    for a in np.arange(-32, 32, 1.3):
        for s in np.arange(-42, 45, .5):
            q = np.array([-57.0, 18.0]) + w * (a + r.uniform(-.22, .22)) + d * (s + r.uniform(-.2, .2))
            if g.contains(Point(q)) and r.random() < .86:
                tufo(o, *q, terreno.z(*q), r.uniform(.2, .42), .5, 9, ("plantas", "folha", "folha"), r, .36, .6)
    p = m("Vegetacao_gramineas", "Vegetacao", None)
    for x, y, h, ra in ((-51.0, 54.5, 1.7, 1.7), (-56.0, 32.2, 1.7, 1.7), (-55.0, 18.3, 1.8, 2.0)):
        tufo(p, x, y, terreno.z(x, y), h, ra, 170, ("cana_seca", "cana", "cana"), r, .15, .5)


def canteiros(m):
    """Canteiros do largo norte: palmeiras baixas, aloés e arbustos (aérea a 5 cm)."""
    o = m("Vegetacao_canteiros", "Vegetacao", None)
    r = np.random.default_rng(12)
    for x, y, h, ra, n, mats in ((0, 74, 1.7, 1.5, 22, ("folha", "folha_escura")), (4, 67, 1.6, 1.4, 22, ("folha", "folha_escura")), (17.4, 64.1, .9, 1.0, 18, ("aloe",)), (10.0, 63.1, .8, .8, 20, ("amarelada", "folha")),
                                 (35, 53, 1.1, 1.1, 20, ("aloe", "folha")), (46, 58, 1.0, 1.1, 20, ("aloe",)), (55, 57, 1.5, 1.3, 20, ("folha", "folha_escura")),
                                 (36, 84.5, 2.4, 1.4, 20, ("folha",)), (-9.5, 85, 2.2, 1.3, 20, ("folha",))):
        if DISCO.buffer(-2).contains(Point(x, y)) and (ILHA_N.contains(Point(x, y)) or RELVA_NE.contains(Point(x, y)) or n == 20):
            tufo(o, x, y, terreno.z(x, y), h, ra, n, mats, r, .16, .55)


# posição (s, cota) e tamanho dos tufos que se veem na foto 47, à volta do Portão de Armas
ERVAS_PORTAO = [(18.89, 33.95, 0.34), (14.31, 33.74, 0.36), (15.45, 31.62, 0.32), (14.87, 32.46, 0.22), (16.51, 30.93, 0.24), (20.35, 30.79, 0.26), (16.09, 28.3, 0.28), (15.17, 28.68, 0.28), (19.97, 28.94, 0.3), (18.88, 31.97, 0.24), (14.51, 34.51, 0.16), (12.98, 32.71, 0.34), (19.7, 33.3, 0.24), (17.43, 33.21, 0.24), (16.48, 33.37, 0.24),
                (20.25, 33.18, 0.12), (21.04, 28.37, 0.24), (13.38, 29.47, 0.26), (15.93, 28.09, 0.2), (18.89, 33.33, 0.18), (16.82, 33.2, 0.2), (15.69, 33.19, 0.16), (14.21, 33.2, 0.18), (13.46, 33.21, 0.16), (17.94, 32.06, 0.14), (20.18, 31.8, 0.12), (17.61, 31.64, 0.12), (13.62, 32.62, 0.14), (15.5, 30.78, 0.14)]


def ervas(m):
    """Fetos e ervas nas juntas da cortina norte e dos baluartes (fotos 43, 46 e 47): tufos fechados que caem pelo muro abaixo; os do
    cordão, mais secos, crescem para cima."""
    from .muralhas import POR
    o = m("Muralha_ervas", "Muralhas", "frente_terra")       # é revestimento do muro, não árvore
    r = np.random.default_rng(31)
    for nome, n in (("cortina_n", 60 + len(ERVAS_PORTAO)), ("flanco_no_n", 9), ("face_no_o", 10), ("cortina_o", 16), ("flanco_ne", 8), ("face_no_n", 9), ("mar_norte", 12)):
        p = POR[nome]
        nn = np.array([*p.n, 0])
        for i in range(n):
            s = r.uniform(1.5, p.L - 1.5)
            junto = r.random() < .3
            z = p.zc(s) + .15 if junto else p.zc(s) - .5 - 5.6 * r.random() ** .8
            if not junto and r.random() < .2:
                z = p.zc(s) + r.uniform(.5, 1.6)
            t = r.uniform(.13, .30)
            certo = nome == "cortina_n" and i < len(ERVAS_PORTAO)
            if certo:
                s, z, t = ERVAS_PORTAO[i]
                junto = abs(z - p.zc(s)) < .3
            q = p.fora(s, z, .16 if certo and abs(s - 18.6) < .7 and z > 33.3 else 0)
            if not certo and nome == "cortina_n" and 13.0 < s < 25.5:
                continue
            if z < terreno.z(*(q[:2] + p.n * .3)) + .5:
                continue
            mats = ("cana_seca", "plantas", "cana_seca") if junto and i % 3 else (("folha", "plantas"), ("folha_escura", "folha"), ("plantas", "cana"))[i % 3]
            for k in range(int(50 + 150 * t)):
                a = r.uniform(-1.5, 1.5)
                el = r.uniform(.15, 1.1) if junto else r.uniform(-1.15, .75)
                d = np.array([*p.u, 0]) * math.sin(a) * math.cos(el) + nn * (.25 + .6 * math.cos(a) * math.cos(el)) + np.array([0, 0, math.sin(el) * .9])
                alto = r.normal(0, .27)
                b0 = np.array(q) - nn * .02 + (np.array([*p.u, 0]) * r.normal(0, .42) + np.array([0, 0, alto])) * t
                L = t * r.uniform(.3, .62)
                meio = b0 + d * L * .6
                fim = b0 + d * L + np.array([0, 0, -.28 * L if not junto else 0])
                lat = np.cross(d, nn + (0, 0, .4))
                lat = lat / max(np.linalg.norm(lat), 1e-6) * L * (.045 if junto else .13)
                mat = mats[0 if alto > 0 else 1]        # tom claro em cima e escuro em baixo: folhas de tons diferentes não se sobrepõem
                o.face([b0, meio - lat, meio + lat], mat, nn + (0, 0, .5))
                o.face([meio - lat, fim, meio + lat], mat, nn + (0, 0, .5))


def construir(m):
    araucaria(m)
    redondas()
    canas(m)
    encosta(m)
    canteiros(m)
    ervas(m)
    mar.vegetacao(m, tufo)
