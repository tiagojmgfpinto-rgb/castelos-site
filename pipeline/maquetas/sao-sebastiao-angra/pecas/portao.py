"""Portão de Armas: arco de aduelas, folhas verdes abertas, passagem abobadada até ao recinto, armas reais e ponte."""
from shapely.affinity import scale

from . import terreno
from .geo import *  # noqa: F403
from .muralhas import FUROS, POR
from .pisos import EIXO_P, PORTA

P = POR["cortina_n"]
S0 = float((cruz(PORTA, PORTA + EIXO_P, P.A, P.B) - P.A) @ P.u)          # posição do eixo no pano
Z0, FECHO = 27.53, 30.36            # arco de fora; o aro da porta, mais dentro, tem 2,1 m e fecho a 30,1 m
MEIO = 1.14
FUROS["cortina_n"] = [arco(S0 - MEIO, S0 + MEIO, 20, FECHO, 20)]
CP = P.A + P.u * S0                      # ponto da magistral no eixo
_A, _B = np.array([-10.25, 20.75]), np.array([2.2, 16.35])          # face sul da casa da guarda
FIM = float(np.linalg.norm(cruz(CP, CP + EIXO_P, _A, _B) - CP))


def piso(d):
    return Z0 if d < 1.5 else Z0 - (d - 1.5) / (FIM - 1.5) * (Z0 - 26.68)


def _perfil(meia, z0, fecho, k=20):
    zi = fecho - meia
    return [(-meia, z0), (-meia, zi)] + [(meia * math.cos(t), zi + meia * math.sin(t)) for t in np.linspace(math.pi, 0, k + 1)][1:-1] + [(meia, zi), (meia, z0)]


def incl(z):
    return P.k * max(P.cord[0] - z, 0)


def construir(m):
    el = "portao_armas"
    o = m("Portao_arco", "Portao", el)
    A, B = P.B, P.A                       # vista de fora: s conta de nascente para poente
    s0 = P.L - S0
    # aduelas: uma peça por pedra, com junta de 1,5 cm
    zi = FECHO - MEIO
    n = 13
    for i in range(n):
        t0, t1 = math.pi * i / n + .008, math.pi * (i + 1) / n - .008
        ts = np.linspace(t0, t1, 4)
        # a face de fora acompanha o arco de 3,1 m; os pés do aro são direitos
        ext = [(s0 + 1.56 * math.cos(t), zi + (30.86 - zi) * math.sin(t)) for t in ts]
        inn = [(s0 + MEIO * math.cos(t), zi + MEIO * math.sin(t)) for t in ts[::-1]]
        o.chapa(A, B, Polygon(ext + inn), "cantaria", off=.07, esp=.6, incl=incl)
    for lado in (-1, 1):
        z, j = zi, 0
        while z > 27.2:
            z1 = max(z - .42, 26.0)
            w = 1.6 if j % 2 else 1.5
            a, b = sorted((s0 + lado * MEIO, s0 + lado * w))
            o.chapa(A, B, ret(a, b, z1 + .012, z), "cantaria", off=.07, esp=.6, incl=incl)
            z, j = z1, j + 1
        a, b = sorted((s0 + lado * 1.02, s0 + lado * 1.62))
        o.chapa(A, B, ret(a, b, Z0 - .02, Z0 + .3), "cantaria", off=.2, esp=.5, incl=incl)
    # garganta exterior (até às folhas) e passagem abobadada mais larga
    g = m("Portao_passagem", "Portao", el, True)
    fora = -(P.k * (P.cord[0] - Z0) + .05)
    g.manga(CP, EIXO_P, _perfil(MEIO, 26.0, FECHO), fora, 1.0, "cantaria_escura")
    # espelho entre a garganta e a abóbada (vira para dentro)
    q = CP + EIXO_P * 1.3
    w = esq(EIXO_P)
    g.chapa(q - w * 1.4, q + w * 1.4, arco(.10, 2.70, 26.0, 30.40, 20), "abobada_sombra", vaos=[arco(.35, 2.45, 25, 30.1, 20)])
    q0 = CP + EIXO_P * 1.0
    g.chapa(q0 + w * 1.4, q0 - w * 1.4, arco(.10, 2.70, 26.0, 30.50, 20), "cantaria_escura", vaos=[arco(.35, 2.45, 25, 30.1, 20)])
    g.manga(CP, EIXO_P, _perfil(1.05, 26.0, 30.1), 1.0, 1.3, "cantaria_escura")
    # à face lê-se a contraluz (foto 47): o ocre só aparece da casa da guarda para dentro
    g.manga(CP, EIXO_P, _perfil(1.30, 26.0, 30.40), 1.3, 6.6, "abobada_sombra")
    g.manga(CP, EIXO_P, _perfil(1.30, 26.0, 30.40), 7.2, FIM - .21, "abobada_ocre")
    # arco intermédio, no paramento de dentro da muralha
    q1, q2 = CP + EIXO_P * 6.6, CP + EIXO_P * 7.2
    for k, s_ in ((q1, 1), (q2, -1)):
        g.chapa(k + w * 1.4 * s_, k - w * 1.4 * s_, arco(.08, 2.72, 26.0, 30.44, 20), "abobada_sombra" if s_ > 0 else "abobada_ocre", vaos=[arco(.23, 2.57, 25, 30.12, 20)])
    g.manga(CP, EIXO_P, _perfil(1.17, 26.0, 30.12), 6.6, 7.2, "abobada_sombra")
    # piso contínuo: calçada da ponte até ao lajeado
    f = m("Chao_passagem", "Portao", el)
    for d0, d1 in ((fora - .3, 1.5), (1.5, FIM + .1)):
        a, b = CP + EIXO_P * d0, CP + EIXO_P * d1
        f.face([(*(a - w * 1.34), piso(d0)), (*(b - w * 1.34), piso(d1)), (*(b + w * 1.34), piso(d1)), (*(a + w * 1.34), piso(d0))], "calcada_ponte", (0, 0, 1))
    a = CP + EIXO_P * (fora - .3)          # testa do piso, para não se ver por baixo dele
    f.face([(*(a - w * 1.34), Z0), (*(a + w * 1.34), Z0), (*(a + w * 1.34), Z0 - .2), (*(a - w * 1.34), Z0 - .2)], "calcada_ponte", (*-EIXO_P, 0))
    # folhas verdes abertas, um pouco soltas da parede: veem-se de fora dos dois lados do vão
    p = m("Portao_folhas", "Portao", el)
    for lado in (-1, 1):
        a, b = CP + EIXO_P * 1.36 + w * lado * 1.12, CP + EIXO_P * 2.42 + w * lado * 1.02
        p.prisma(faixa([a, b], -.035, .035), Z0 - .15, 29.55, "porta_verde", fundo=True)
        for h in (27.9, 28.7, 29.3):
            p.prisma(faixa([a - w * lado * .05, b - w * lado * .05], -.02, .02), h, h + .12, "porta_verde", fundo=True)
    armas(m, A, B, s0)
    faixa_pousada(m, A, B, s0)
    ponte(m)


def armas(m, A, B, s0):
    """Edícula das armas reais (foto 48): pilastras, entablamento e cornija fina ao nível do parapeito; escudo com os
    sete castelos e os cinco escudetes, coroa saliente, frontão raso e placa da inscrição. u + = nascente."""
    o = m("Armas_reais", "Portao", "portao_armas")
    c = s0 + .06                         # na foto 47 o eixo da edícula fica 6 cm a poente do fecho do arco
    L = .68                              # meia largura
    e0, e1 = c - L, c + L
    pedra, claro, escuro = "pedra_armas", "pedra_armas", "fundo_armas"
    uu = unit(v2(B) - v2(A))
    nn = dir_(uu)

    def p3(x, z, f):
        k = v2(A) + uu * (c + x) + nn * f
        return np.array([k[0], k[1], Z(z)])
    K = (35.72 - 33.24) / (35.84 - 33.24)                                             # o topo medido é 35,72
    Z = lambda z: 33.24 + (z - 33.24) * K
    cx = lambda a, b, z0, z1, f, mat=pedra, d0=-.1: o.caixa_s(A, B, c + a, c + b, Z(z0), Z(z1), d0, f, mat)

    def chapa(g, mat, off, esp):
        o.chapa(A, B, scale(g, 1, K, origin=(c, 33.24)), mat, off=off, esp=esp)
    cx(-L, L, 33.24, 35.6, .04, escuro)                                                       # fundo
    for l in (-1, 1):                                                                 # pilastras: base, fuste, capitel
        a, b = sorted((l * (L - .02), l * (L - .22)))
        cx(a, b, 33.24, 35.42, .20)
        for z0, z1, d in ((33.24, 33.36, .05), (33.36, 33.42, .025), (35.24, 35.28, .02), (35.34, 35.39, .025), (35.39, 35.44, .05)):
            cx(a - d, b + d, z0, z1, .20 + d)
    cx(-L + .02, L - .02, 35.44, 35.56, .17)                                          # arquitrave e friso
    cx(-L + .02, L - .02, 35.56, 35.74, .20)
    cx(-L - .07, L + .07, 35.74, 35.84, .32, d0=-1.0)                                 # cornija fina, a toda a grossura
    # placa da inscrição, com as linhas de letras gravadas, e frontão raso por cima
    cx(-.44, .44, 33.27, 33.98, .06, claro)
    for k in range(6):                                                                # palavras de comprimento desigual
        x, n = -.39 + .03 * (k % 2), k
        while x < .3:
            w = (.05, .11, .07, .14, .09)[n % 5]
            cx(x, x + w, 33.345 + k * .105, 33.37 + k * .105, .064, "interior")
            x, n = x + w + .03, n + 1
    chapa(Polygon([(c - .3, 34.04), (c + .3, 34.04), (c, 34.2)]), pedra, off=.1, esp=.08)

    def escudo(l, z0, z1, x=0.):
        r = l / 2                        # cantos inferiores redondos
        return Polygon([(c + x + r, z1), (c + x - r, z1)] + [(c + x - r * math.cos(t), z0 + r - r * math.sin(t)) for t in np.linspace(0, math.pi, 13)])
    for l in (-1, 1):                                                                 # almofadas triangulares
        chapa(Polygon([(c + l * .45, 34.3), (c + l * .45, 34.98), (c + l * .37, 34.64)]).buffer(0), pedra, off=.07, esp=.05)
    chapa(escudo(.66, 34.24, 35.0), pedra, off=.17, esp=.14)
    chapa(escudo(.43, 34.38, 34.9), escuro, off=.172, esp=.01)
    chapa(escudo(.39, 34.4, 34.88), claro, off=.20, esp=.05)
    for x, z in ((-.255, 34.93), (0, 34.95), (.255, 34.93), (-.265, 34.68), (.265, 34.68), (-.17, 34.4), (.17, 34.4)):   # castelos
        cx(x - .05, x + .05, z - .045, z + .03, .22, claro)
        cx(x - .062, x + .062, z + .03, z + .055, .235, claro)
        cx(x - .015, x + .015, z - .04, z + .005, .224, "interior")
    for x, z in ((0, 34.7), (-.125, 34.7), (.125, 34.7), (0, 34.825), (0, 34.565)):   # escudetes em cruz
        chapa(escudo(.115, z - .064, z + .054, x), escuro, off=.203, esp=.01)
        chapa(escudo(.09, z - .052, z + .044, x), pedra, off=.225, esp=.03)
    # coroa: aro largo que avança sobre o escudo, corpo bojudo, florões e cruz
    for a, z0, z1, f in ((.33, 35.0, 35.05, .30), (.36, 35.05, 35.12, .33), (.375, 35.12, 35.17, .30)):
        chapa(Polygon([(c - a, z0 + .02), (c - a + .05, z0), (c + a - .05, z0), (c + a, z0 + .02), (c + a - .03, z1), (c - a + .03, z1)]),
                claro if f == .33 else pedra, off=f, esp=f + .02)
    chapa(Polygon([(c - .33, 35.17), (c + .33, 35.17), (c + .24, 35.33), (c + .08, 35.40), (c - .08, 35.40), (c - .24, 35.33)]), escuro, off=.10, esp=.08)
    for x in (-.33, -.17, 0, .17, .33):                                               # cinco hastes que se juntam na bola
        o.tubo([p3(x, 35.16, .29), p3(x * 1.04, 35.25, .31), p3(x * .72, 35.34, .27), p3(x * .15, 35.385, .2)], .024, claro, 6)
        cx(x - .035, x + .035, 35.15, 35.215, .335, claro)
    q = p3(0, 35.41, .2)
    o.revolucao(q[:2], [(.045 * math.cos(t), q[2] + .045 * math.sin(t)) for t in np.linspace(-math.pi / 2, math.pi / 2, 7)], claro, 10)


def faixa_pousada(m, A, B, s0):
    """Placas de cada lado do arco e a faixa vertical da Pousada, com o símbolo, as letras e a guarita (foto 47)."""
    o = m("Portao_placas", "Portao", "portao_armas")
    f0, f1 = s0 + 3.72, s0 + 4.22
    o.chapa(A, B, ret(f0, f1, 27.35, 31.35), "faixa_pousada", off=.1, esp=.06, incl=incl)
    c = (f0 + f1) / 2
    o.chapa(A, B, arco(c - .15, c + .15, 30.8, 31.2, 10).difference(arco(c - .08, c + .08, 30.7, 31.1, 8)), "letra", off=.125, esp=.012, incl=incl)
    o.chapa(A, B, Polygon([(c - .2, 27.42), (c + .2, 27.42), (c + .2, 27.75), (c + .02, 27.8), (c + .02, 27.95), (c - .06, 28.03), (c - .14, 27.95), (c - .14, 27.8), (c - .2, 27.78)]),
            "letra", off=.125, esp=.012, incl=incl)
    _texto(o, A, B, "Pousada de S. Sebastiao", c, 30.45, 28.2)
    o.chapa(A, B, ret(s0 + 1.68, s0 + 2.1, 28.7, 29.15), "branco", off=.07, esp=.05, incl=incl)
    o.chapa(A, B, Polygon([(s0 + 1.8, 28.86), (s0 + 1.98, 28.86), (s0 + 2.0, 29.05), (s0 + 1.95, 28.98), (s0 + 1.89, 29.05), (s0 + 1.83, 28.98), (s0 + 1.78, 29.05)]), "soco", off=.085, esp=.012, incl=incl)
    o.chapa(A, B, ret(s0 + 2.28, s0 + 2.98, 28.68, 29.16), "placa_bronze", off=.07, esp=.05, incl=incl)
    o.chapa(A, B, ret(s0 + 2.34, s0 + 2.92, 28.74, 29.10), "bronze", off=.092, esp=.022, incl=incl, vaos=[ret(s0 + 2.37, s0 + 2.89, 28.77, 29.07)])
    o.chapa(A, B, ret(s0 - 2.28, s0 - 1.75, 28.88, 29.2), "moldura", off=.07, esp=.05, incl=incl)


def _texto(o, A, B, txt, c, z0, z1):
    """Letras em pé, umas por baixo das outras, desenhadas com traços (3 x 5)."""
    L = {"P": "110101110100100", "o": "000111101101111", "u": "000101101101111", "s": "000111110011111", "a": "000111011101111", "d": "001001111101111", "e": "000111111100111",
         "S": "111100111001111", ".": "000000000000010", "b": "100100111101111", "t": "010111010010011", "i": "010000010010010"}
    h = (z0 - z1) / len(txt)
    w = h * .62
    for i, ch in enumerate(txt):
        if ch == " ":
            continue
        q = [ret(c - w / 2 + w * (k % 3) / 3, c - w / 2 + w * (k % 3 + 1) / 3, z0 - h * i - h * .85 * (k // 3 + 1) / 5, z0 - h * i - h * .85 * (k // 3) / 5) for k in range(15) if L[ch][k] == "1"]
        g = shapely.union_all([p.buffer(.002, join_style="mitre") for p in q])
        o.chapa(A, B, g, "letra", off=.125, incl=incl)


def ponte(m):
    """Ponte medida na nuvem, no referencial do pano (s ao longo da cortina, t para fora): guardas de 40 cm com o alto a 28,18 m,
    2,55 m entre faces; no fim, a de nascente segue para leste e a de poente recua e contorna o largo."""
    el = "portao_armas"
    o = m("Ponte", "Portao", el)
    cap = m("Ponte_capeamento", "Portao", el)
    ch = m("Ponte_tabuleiro", "Portao", el)
    O = P.A + P.u * 18.956

    def q(s, t):
        return O + P.u * s + P.n * t
    T0 = P.k * (P.cord[0] - Z0)
    si, se = -1.45, 1.05                     # faces de dentro (poente, nascente)
    fim = 13.3
    ch.tampa(Polygon([q(si - .05, T0 + .3), q(se + .05, T0 + .3), q(se + .05, fim), q(si - .05, fim)]), plano((*q(0, 1), 27.53), (*q(1, 1), 27.53), (*q(0, fim), 27.6)), "calcada_ponte")
    o.tampa(Polygon([q(si, T0 + .3), q(se, T0 + .3), q(se, fim), q(si, fim)]), 27.2, "cantaria", cima=False)
    for s_, fora in ((si, -1), (se, 1)):
        ini, L = .75, fim - .75
        a, b = q(s_ + fora * .4, ini), q(s_ + fora * .4, fim)
        A2, B2 = (a, b) if fora > 0 else (b, a)      # a face olha para fora
        k = (lambda x: x) if fora > 0 else (lambda x: L - x)

        def rr(s0, s1, z0, z1, k=k):
            return ret(*sorted((k(s0), k(s1))), z0, z1)

        def aa(s0, s1, z0, f, k=k):
            return arco(*sorted((k(s0), k(s1))), z0, f, 14)
        vv = [rr(.55, 1.45, 24.0, 26.75), rr(1.95, 2.7, 24.0, 26.6), aa(3.8, 6.2, 24.0, 26.6), aa(7.1, 9.5, 24.0, 26.6)]
        o.chapa(A2, B2, ret(0, L, 24.0, 27.42), "murete", vaos=vv, esp=1.62, mat_jamba="alvenaria_int")
        for v in vv[2:]:                      # aduelas dos dois arcos
            c, r = (v.bounds[0] + v.bounds[2]) / 2, (v.bounds[2] - v.bounds[0]) / 2
            for i in range(9):
                t = np.linspace(math.pi * i / 9 + .015, math.pi * (i + 1) / 9 - .015, 4)
                zi = 26.6 - r
                o.chapa(A2, B2, Polygon([(c + (r + .32) * math.cos(x), zi + (r + .32) * math.sin(x)) for x in t] + [(c + r * math.cos(x), zi + r * math.sin(x)) for x in t[::-1]]), "cantaria", off=.04, esp=.1)
        g = Polygon([q(s_, ini), q(s_, fim), q(s_ + fora * .4, fim), q(s_ + fora * .4, ini)])
        o.prisma(g, 27.4, 28.03, "murete", topo=False)
        n = 14                                # pedras da capa
        for i in range(n):
            t0, t1 = ini + (fim - ini) * i / n + .008, ini + (fim - ini) * (i + 1) / n - .008
            cap.prisma(Polygon([q(s_ - fora * .04, t0), q(s_ - fora * .04, t1), q(s_ + fora * .45, t1), q(s_ + fora * .45, t0)]), 28.02, 28.18 + .012 * (i % 3), "capeamento", fundo=True)
    # continuação das guardas à volta do largo
    for lin in ([(se + .2, fim - .2), (se + .45, fim + .15), (7.1, 15.15)], [(si - .2, fim - .2), (-2.8, 13.65), (-3.05, 15.0), (-3.45, 16.8), (-4.15, 18.4), (-5.0, 20.0)]):
        g = faixa([q(*k) for k in lin], -.2, .2)
        o.prisma(g, 24.6, 28.03, "murete", topo=False)
        cap.prisma(g.buffer(.04, join_style="mitre"), 28.03, 28.17, "capeamento", fundo=True)
    e = Polygon([q(si - .05, fim - .02), q(se + .05, fim - .02), q(se + .3, fim + .2), q(4.2, 14.4), q(4, 17), q(-3.2, 17), q(-2.9, 15), q(-2.65, 13.7)])
    ch.prisma(e, 24.5, 27.6, "murete", mat_topo="calcada_ponte")
