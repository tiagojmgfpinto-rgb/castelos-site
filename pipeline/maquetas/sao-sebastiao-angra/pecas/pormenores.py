"""Pormenores leves (L07 a L14): mastro, sinos, fonte, apliques, bancos, mobiliário da esplanada e da piscina, lugares do pátio."""
from . import recinto, terreno
from .geo import *  # noqa: F403
from .pisos import r as rs


def mesa(o, x, y, z, raio=.42, cadeiras=4, a0=0.3):
    o.tubo([(x, y, z), (x, y, z + .7)], .035, "mobiliario", 6)
    o.prisma(circulo((x, y), raio, 14), z + .7, z + .74, "mobiliario", fundo=True)
    for i in range(cadeiras):
        a = a0 + 2 * math.pi * i / cadeiras
        u = np.array([math.cos(a), math.sin(a)])
        c = np.array([x, y]) + u * (raio + .38)
        cadeira(o, c, -u, z)


def cadeira(o, c, frente, z):
    f, w = unit(frente), esq(unit(frente))
    o.prisma(caixa(c, f, .44, .44), z + .41, z + .45, "mobiliario", fundo=True)
    o.prisma(caixa(c - f * .22, f, .04, .44), z + .45, z + .84, "mobiliario")
    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        o.prisma(caixa(c + f * a * .19 + w * b * .19, f, .035, .035), z, z + .41, "mobiliario", topo=False)


def espreguicadeira(o, c, cabeca, z):
    """`cabeca`: direção para onde fica o encosto."""
    f, w = unit(cabeca), esq(unit(cabeca))
    c = np.asarray(c, float)
    o.prisma(caixa(c - f * .3, f, 1.2, .6), z + .28, z + .33, "mobiliario", fundo=True)
    p = [c + f * .3 + w * .3, c + f * .3 - w * .3, c + f * .85 - w * .3, c + f * .85 + w * .3]
    q = [(*p[0], z + .33), (*p[1], z + .33), (*p[2], z + .82), (*p[3], z + .82)]
    o.face(q, "mobiliario", (-f[0], -f[1], 1))
    o.face([k - np.array([0, 0, .04]) for k in q], "mobiliario", (f[0], f[1], -1))
    for a in (-.8, .25):
        for b in (-.26, .26):
            o.prisma(caixa(c + f * a + w * b, f, .05, .05), z, z + .28, "mobiliario", topo=False)


def guarda_sol(o, c, z):
    o.prisma(circulo(c, .24, 12), z, z + .1, "mobiliario_claro")
    o.revolucao(c, [(.025, z + .1), (.025, z + 1.1), (.1, z + 1.15), (.12, z + 1.5), (.05, z + 2.3), (0, z + 2.45)], "mobiliario_claro", 8)


def construir(m):
    z = recinto.z
    # mastro branco no alto da rampa da sineira (V06): na nuvem, junto ao murete, com 9 m
    b = m("Mastro", "Recinto", "sineira", True)
    c = rs(-1.2, 1.3)
    b.revolucao(c, [(.16, 31.0), (.16, 31.35), (.06, 31.36), (.045, 36.5), (.03, 40.0), (0, 40.05)], "mobiliario_claro", 10)
    # dois sinos dentro da sineira, à frente dos arcos do lado sul
    s = m("Sineira_sinos", "Sineira", "sineira", True)
    A, B = np.array([-58.82, -22.87]), np.array([-54.0, -22.05])
    u, n = unit(B - A), dir_(unit(B - A))
    for k in (2.31, 3.66):
        p = A + u * k - n * .3
        s.revolucao(p, [(.02, 34.05), (.21, 33.82), (.2, 33.85), (.14, 34.0), (.11, 34.2), (.06, 34.28), (0, 34.3)][1:], "bronze", 14)
        s.tubo([(*(p - u * .45), 34.33), (*(p + u * .45), 34.33)], .035, "madeira", 6)
    # fonte cilíndrica de ferrugem à direita da pilastra e apliques na fachada do óculo (V07)
    A, B = np.array([2.2, 16.35]), np.array([16.65, 11.35])
    u, n = unit(B - A), dir_(unit(B - A))
    f = m("Recinto_fonte", "Recinto", "recinto", True)
    p = np.array([-10.25, 20.75]) + unit(np.array([12.45, -4.4])) * 12.55 + dir_(unit(np.array([12.45, -4.4]))) * .95
    zz = z(*p)
    f.revolucao(p, [(.27, zz - .1), (.27, zz + 1.35), (.22, zz + 1.35), (.22, zz + 1.2), (0, zz + 1.2)], "corten", 18)
    ap = m("Casas_apliques", "Casas", "casas_amarelas")
    for k in (.75, 4.35, 6.2, 9.25, 11.05, 14.4):
        ap.caixa_s(A, B, k - .13, k + .13, 28.55, 28.8, 0, .2, "corten")
    # esplanada: mesas, cadeiras e espreguiçadeiras
    e = m("Mobiliario_esplanada", "Recinto", "recinto")
    for x, y, cad in ((1.8, 13.6, 4), (4.8, 12.7, 4), (.8, 11.2, 4), (13.0, 9.6, 4), (10.8, 11.3, 3)):
        mesa(e, x, y, z(x, y), cadeiras=cad, a0=x)
    for x, y in ((8.6, 5.0), (9.9, 4.2)):
        espreguicadeira(e, (x, y), (.55, .8), z(x, y))
    guarda_sol(e, (3.3, 14.3), z(3.3, 14.3))
    # piscina: espreguiçadeiras viradas para a água
    q = m("Mobiliario_piscina", "Recinto", "recinto")
    centro = np.array([-32.3, -40.6])
    for x, y in ((-39.0, -36.0), (-37.9, -34.6), (-36.3, -33.9), (-33.4, -33.4), (-31.4, -33.0), (-29.6, -32.9), (-26.6, -40.6), (-26.6, -42.2), (-27.0, -43.9), (-27.9, -45.3), (-29.0, -46.9)):
        c = np.array([x, y])
        espreguicadeira(q, c, c - centro, z(x, y))
    for c in ((-35.0, -33.6), (-26.5, -41.4), (-28.4, -46.1)):
        guarda_sol(q, c, z(*c))
    # terraços dos quartos da ala branca: duas cadeiras por vão (foto 37)
    t = m("Mobiliario_ala", "Pousada", "pousada")
    A, B = np.array([-31.0, -28.75]), np.array([-25.95, 7.0])
    u, n = unit(B - A), dir_(unit(B - A))
    L = float(np.linalg.norm(B - A))
    for i in range(9):
        for d in (-.55, .5):
            p = A + u * (L - (2.4 + 3.95 * i) + d) + n * .15
            cadeira(t, p, n + u * d * .3, max(z(*p), 25.4))
    # quatro lugares de estacionamento no largo norte, riscados na calçada
    k = m("Chao_marcas_largo", "Terreno")
    for i in range(5):
        a = np.array([7.2 + 2.6 * i, 42.6 + .05 * i])
        g = faixa([a, a + (.25, 4.6)], -.06, .06)
        k.tampa(g, lambda x, y: terreno.z(x, y) + .035, "tinta")
