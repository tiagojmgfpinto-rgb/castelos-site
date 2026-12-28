"""Muralhas: talude em planos contínuos do pé ao cordão, cordão redondo, parapeito com capeamento, entalhes e cunhais."""
from . import mar, terreno
from .geo import *  # noqa: F403
from .geo import uv_metros
from .planta import DEGRAU, GUARITAS, PANOS, V, corte_guarita


class Pano:
    def __init__(self, d):
        (self.nome, i, f, self.cord, self.topo, self.k, self.esp, self.vaos, self.el) = d
        self.i, self.f = i, f
        self.A, self.B = V[i], V[f]
        self.u = unit(self.B - self.A)
        self.n = esq(self.u)
        self.L = float(np.linalg.norm(self.B - self.A))
        self.g = (self.cord[1] - self.cord[0]) / self.L

    def zc(self, s):
        return self.cord[0] + self.g * s

    def zt(self, s):
        return self.topo[0] + (self.topo[1] - self.topo[0]) * s / self.L

    def fora(self, s, z, o=0.0):
        """Ponto do paramento (talude até ao cordão, a prumo daí para cima), a `o` m para fora."""
        q = self.A + self.u * s + self.n * (self.k * max(self.zc(s) - z, 0) + o)
        return np.array([q[0], q[1], z])


PAN = [Pano(p) for p in PANOS]
POR = {p.nome: p for p in PAN}
for _a, _b in zip([None, *PAN[:-1]], PAN):
    _b.s0 = _a.s0 + _a.L if _a else 0.0          # metros corridos desde o início da volta (origem da imagem)


# vãos nos panos, em (s, z): a peça que os enche (portão, portas) acrescenta-os antes de construir
FUROS = {}
# parapeitos que rematam nas guaritas
NAS_GUARITAS = {"face_no_o": "NO", "face_no_n": "NO", "face_ne": "NE", "ponta_ne": "NE"}
# parapeitos que só começam a s metros do vértice (a sineira ocupa o resto)
INICIO = {"face_so": 5.62}


def aresta(p, q, z, o=0.0):
    """Ponto comum aos taludes de dois panos seguidos (vértice da magistral), à cota z e `o` m para fora de ambos."""
    v = p.B
    # (M - v)·n = k (zc_v + g (M - v)·u - z) + o
    def lin(a, zv):
        if zv <= z:
            return a.n, o
        return a.n - a.k * a.g * a.u, a.k * (zv - z) + o
    n1, c1 = lin(p, p.cord[1])
    n2, c2 = lin(q, q.cord[0])
    m = np.array([n1, n2])
    if abs(np.linalg.det(m)) < 0.03:
        d = (n1 * c1 + n2 * c2) / 2
    else:
        d = np.linalg.solve(m, [c1, c2])
    return np.array([v[0] + d[0], v[1] + d[1], z])


def _pe(p, sA, sB):
    """Cota do pé: 0,8 m abaixo do terreno mais baixo ao longo do pano."""
    zs = []
    for s in np.linspace(0, p.L, max(4, int(p.L / 1.5))):
        z = 10.0
        for _ in range(4):
            q = p.fora(s, z, 0.1)
            z = terreno.z(q[0], q[1])
        zs.append(z)
    return np.array(zs)


PES = {}        # cota do pé nos dois extremos de cada pano (com a folga enterrada)
CLARO, ESCURO, NEUTRO = np.array([1.0, 1.0, 1.0]), np.array([.25, .22, .14]), (.60, .58, .53)
PORTAO_S = 18.5


def onda(x, z, sem):
    """Ruído suave e sem repetição, em metros (média 0, c. -1 a 1)."""
    r = np.random.default_rng(sem)
    return sum(a * math.sin(2 * math.pi * (x * math.cos(d) / lx + z * math.sin(d) / lz) + f)
               for a, lx, lz, d, f in zip((.5, .45, .4, .35, .3), (11, 7.3, 5.1, 3.9, 2.9), (5, 4.1, 3.4, 2.8, 2.3), r.uniform(-1.2, 1.2, 5), r.uniform(0, 6.3, 5)))


def zona(p, s, z):
    """Cor da pedra por zonas (fotos 43, 44 e 47): cal e líquen claros a meia altura; parapeito, pé e canto do portão escuros."""
    zA, zB = PES[p.nome]
    pe = zA + (zB - zA) * s / p.L + .8
    h = z - p.zc(s)
    f = (z - pe) / max(p.zc(s) - pe, 1.0)
    S = p.s0 + s
    k = .98 - .92 * min(1, abs(f - .62) / .62) ** 1.7 if h < 0 else .20 + .10 * min(h, 1.5)
    if p.nome == "face_no_o" and h < 0:       # a cal segura-se à volta das pedras negras, do lado da cortina (foto 43)
        k += .22 / (1 + math.exp((s - 12.0) / 2.0))
    if p.nome == "cortina_n":
        k *= .72                            # à sombra e mais suja (foto 47)
    k = min(max(k + .55 * onda(S, z, 5), 0), 1)
    c = ESCURO + (CLARO - ESCURO) * k
    if p.nome == "cortina_n":           # pé quase preto junto ao portão
        g = min(max((30.3 + .5 * onda(S, z, 8) - z) / 1.6, 0), 1) * min(max((9.5 - abs(s - PORTAO_S)) / 3, 0), 1)
        c = c * (1 - .70 * g)
    return tuple(float(x) for x in c)


def malha_zonas(o, p, g, ponto, n, mat="alvenaria_zonas", passo=1.0):
    """Face plana g, em (s, z), aos quadrados de 1 m para levar a cor por zonas. As linhas de nível são as mesmas em todos os panos, para
    as arestas comuns terem os mesmos vértices."""
    s0, z0, s1, z1 = g.bounds
    for i in range(math.floor(s0 / passo), math.ceil(s1 / passo)):
        for j in range(math.floor(z0 / passo), math.ceil(z1 / passo)):
            c = g.intersection(shapely.box(i * passo, j * passo, (i + 1) * passo, (j + 1) * passo))
            for q in partes(c):
                if q.buffer(-5e-4).is_empty:          # lasca de menos de 1 mm entre a aresta e a quadrícula
                    continue
                simples = not q.interiors and q.convex_hull.area - q.area < 1e-7
                for t in [q] if simples else shapely.constrained_delaunay_triangles(q).geoms:
                    k = list(t.exterior.coords)[:-1]
                    o.face([ponto(s, z) for s, z in k], mat, n, [(s + p.s0, z) for s, z in k], [zona(p, s, z) for s, z in k])


def construir(m):
    escarpa = {e: m(f"Muralha_pano_{e}", "Muralhas", e) for e in ("frente_terra", "muralha_mar")}
    cord = {e: m(f"Muralha_cordao_{e}", "Muralhas", e, True) for e in ("frente_terra", "muralha_mar")}
    para = {e: m(f"Muralha_parapeito_{e}", "Muralhas", e) for e in ("frente_terra", "muralha_mar")}
    escarpa["frente_terra"].cor0 = para["frente_terra"].cor0 = NEUTRO
    cap = {e: m(f"Muralha_capeamento_{e}", "Muralhas", e) for e in ("frente_terra", "muralha_mar")}
    cunh = {e: m(f"Cunhais_{e}", "Muralhas", e) for e in ("frente_terra", "muralha_mar")}

    # --- porta da bateria baixa (foto 13) e janela em arco gradeada do ressalto (foto 40)
    portas = m("Muralha_portas", "Muralhas", "muralha_mar")
    p = POR["poente_s"]
    g = ret(2.0, 3.25, 13.85, 16.0)
    FUROS["poente_s"] = [g]
    nicho(portas, p, g, .45, "cantaria_escura", "vao_escuro")
    for a, b, z0, z1 in ((1.72, 2.0, 13.8, 16.0), (3.25, 3.53, 13.8, 16.0), (1.6, 3.65, 16.0, 16.4)):
        portas.chapa(p.B, p.A, ret(p.L - b, p.L - a, z0, z1), "cantaria", off=.06, esp=.2, incl=lambda z, p=p: p.k * max(p.cord[0] - z, 0))
    p = POR["ressalto_e"]
    g = arco(2.3, 3.7, 21.6, 24.2, 12)
    FUROS["ressalto_e"] = [g]
    nicho(portas, p, g, 1.1, "cantaria", "interior")
    portas.chapa(p.B, p.A, arco(p.L - 4.0, p.L - 2.0, 21.35, 24.5, 12), "cantaria", off=.06, esp=.2, incl=lambda z, p=p: p.k * max(p.cord[0] - z, 0),
                 vaos=[arco(p.L - 3.7, p.L - 2.3, 21.6, 24.2, 12)])
    for i in range(1, 6):
        s = 2.3 + 1.4 * i / 6
        portas.tubo([p.fora(s, 21.6, -.35), p.fora(s, 24.1, -.35)], .025, "metal", 6)
    for z in (22.2, 22.8, 23.4):
        portas.tubo([p.fora(2.32, z, -.35), p.fora(3.68, z, -.35)], .025, "metal", 6)

    # --- nichos do pano de alvenaria do mar, medidos na nuvem
    p = POR["mar_norte"]
    FUROS["mar_norte"] = [ret(p.L + a, p.L + b, mar.PEITORIL, mar.VERGA_N) for a, b in mar.NICHOS]
    nichos = m("Muralha_mar_nichos", "Muralhas", "muralha_mar") if mar.NICHOS else None
    for g in FUROS["mar_norte"]:
        nicho(nichos, p, g, .5, "alvenaria_vista", "nicho_fundo")

    # --- pés: a mesma cota nos dois lados de cada vértice, para as arestas fecharem
    n = len(PAN)
    zpe = {}
    perfis = {p.nome: _pe(p, 0, p.L) for p in PAN}
    for i, p in enumerate(PAN):
        zs = perfis[p.nome]
        a, b = zs[0], zs[-1]
        t = np.linspace(0, 1, len(zs))
        falta = float(np.max((a + (b - a) * t) - zs))
        zpe[p.nome] = [a - max(falta, 0) - .8, b - max(falta, 0) - .8]
    for i, p in enumerate(PAN[:-1]):
        q = PAN[i + 1]
        z = min(zpe[p.nome][1], zpe[q.nome][0])
        zpe[p.nome][1] = zpe[q.nome][0] = max(z, -2.0)
    PES.update(zpe)
    for i, p in enumerate(PAN):
        ant = PAN[i - 1] if i else None
        seg = PAN[i + 1] if i + 1 < n else None
        zA, zB = zpe[p.nome]
        a0 = np.array([*p.A, p.cord[0]])
        b0 = np.array([*p.B, p.cord[1]])
        a1 = aresta(ant, p, zA) if ant else p.fora(0, zA)
        b1 = aresta(p, seg, zB) if seg and p.nome != "mar_norte" else p.fora(p.L, zB)
        mat = "alvenaria_zonas" if p.el == "frente_terra" else "alvenaria_vista" if p.nome == "mar_norte" else "alvenaria_mar"
        if p.nome == "mar_sul":
            continue
        e = escarpa[p.el]
        nn = (*p.n, p.k)

        def uv(*q, p=p):              # imagem em (s, z), igual no pano e no parapeito
            return [(float((k[:2] - p.A) @ p.u) + p.s0, float(k[2])) for k in q]
        if p.el == "frente_terra":
            q = Polygon([(float((k[:2] - p.A) @ p.u), k[2]) for k in (a0, b0, b1, a1)])
            for g in FUROS.get(p.nome, []):
                q = q.difference(g)
            malha_zonas(e, p, q, p.fora, nn)
        elif p.nome in FUROS:         # pano com vãos: a mesma face, recortada em (s, z) no plano do talude
            q = Polygon([(float((k[:2] - p.A) @ p.u), k[2]) for k in (a0, b0, b1, a1)])
            for g in FUROS[p.nome]:
                q = q.difference(g)
            for g in partes(q):
                for t in shapely.constrained_delaunay_triangles(g).geoms:
                    e.face([p.fora(s, z) for s, z in list(t.exterior.coords)[:-1]], mat, nn, [(s + p.s0, z) for s, z in list(t.exterior.coords)[:-1]])
        else:
            e.face([a0, b0, b1], mat, nn, uv(a0, b0, b1))
            e.face([a0, b1, a1], mat, nn, uv(a0, b1, a1))
        if ant and abs(ant.cord[1] - p.cord[0]) > 0.02:   # cordões a cotas diferentes: fecha a cunha entre as arestas
            e.face([np.array([*p.A, ant.cord[1]]), a0, a1], mat, (*(p.n + ant.n), 0))
        if p.nome == "gola_ne":
            e.face([b0, b1, np.array([*(p.B - p.n * 3), b1[2]]), np.array([*(p.B - p.n * 3), b0[2]])], mat, (*p.u, 0))

    # --- cordão contínuo
    linha, el = [], None
    for p in PAN:
        if p.nome == "mar_sul":       # o cordão deste troço morre nas nervuras (mar.py)
            cord[el].tubo(linha, .17, "cordao")
            linha = []
            continue
        a, b = [*p.A, p.cord[0]], [*p.B, p.cord[1]]
        if linha and (el != p.el or np.linalg.norm(np.array(linha[-1]) - a) > .05):
            cord[el].tubo(linha, .17, "cordao")
            linha = []
        if not linha:
            linha = [a]
        linha.append(b)
        el = p.el
    cord[el].tubo(linha, .17, "cordao")

    # --- parapeitos
    for i, p in enumerate(PAN):
        if p.topo is None:
            continue
        ant = PAN[i - 1] if i else None
        seg = PAN[i + 1] if i + 1 < n else None

        def canto(lado, o):
            """vértice do parapeito afastado `o` (fora +) da magistral, em mitra com o vizinho."""
            viz = ant if lado == 0 else seg
            v = p.A if lado == 0 else p.B
            if viz is None or viz.topo is None or viz.nome == "mar_sul":
                return v + p.n * o
            ov = o if o > 0 else (-viz.esp if o < -.5 else o)
            if o < -p.esp - .01:
                ov = -viz.esp - .05
            a, b = v + p.n * o, v + viz.n * ov
            if abs(p.u[0] * viz.u[1] - p.u[1] * viz.u[0]) < .015:
                return a
            return cruz(a, a + p.u, b, b + viz.u)
        corpo = Polygon([canto(0, 0), canto(1, 0), canto(1, -p.esp), canto(0, -p.esp)])
        coroa = Polygon([canto(0, .05), canto(1, .05), canto(1, -p.esp - .05), canto(0, -p.esp - .05)])
        zt = rampa(p.A, p.B, *p.topo)
        zb = rampa(p.A, p.B, p.cord[0] - 1.2, p.cord[1] - 1.2)
        if p.nome in INICIO:
            k = INICIO[p.nome]
            meio = Polygon([p.A + p.u * a + p.n * b for a, b in ((k, 2), (99, 2), (99, -5), (k, -5))])
            corpo, coroa = corpo.intersection(meio), coroa.intersection(meio)
        mat = "alvenaria_zonas" if p.el == "frente_terra" else "alvenaria_vista" if p.nome == "mar_norte" else "alvenaria_mar"
        o = para[p.el]
        # as duas faces compridas são polígonos inteiros em (s, z), com os entalhes recortados (sem costuras no pano)
        deg = DEGRAU.get(p.nome)
        guar = corte_guarita(NAS_GUARITAS[p.nome]) if p.nome in NAS_GUARITAS else None
        for lado, alarga in ((0.0, .27), (-p.esp, 0.0)):
            ss = [float((np.array(c) - p.A) @ p.u) for c in corpo.exterior.coords if abs(float((np.array(c) - p.A) @ p.n) - lado) < .02]
            s0, s1 = min(ss), max(ss)
            zz = lambda s, f: f(*(p.A + p.u * s))  # noqa: E731
            g = Polygon([(s0, zz(s0, zb)), (s1, zz(s1, zb)), (s1, zz(s1, zt) - .2), (s0, zz(s0, zt) - .2)])
            if deg:
                g = g.difference(ret(deg[0], 99, deg[1] - .2, 60))
            for a, b, sol in p.vaos:
                g = g.difference(ret(a - alarga, b + alarga, sol, 60))
            if guar is not None:
                q_ = LineString([p.A + p.u * s_ + p.n * lado for s_ in (-5, p.L + 5)]).intersection(guar)
                if q_.length > 1e-3:
                    ss = [float((np.array(c) - p.A) @ p.u) for c in (q_.bounds[:2], q_.bounds[2:], (q_.bounds[0], q_.bounds[3]), (q_.bounds[2], q_.bounds[1])) if q_.distance(Point(c)) < .01]
                    g = g.difference(ret(min(ss), max(ss), GUARITAS[NAS_GUARITAS[p.nome]][2] - .04, 60))
            if p.el == "frente_terra" and lado == 0:
                malha_zonas(o, p, g, lambda s, z, p=p: np.array([*(p.A + p.u * s), z]), (*p.n, 0))
                continue
            for t in [t for q_ in partes(g) for t in shapely.constrained_delaunay_triangles(q_).geoms]:
                o.face([(*(p.A + p.u * s + p.n * lado), z) for s, z in list(t.exterior.coords)[:-1]], "alvenaria_rampa" if lado and p.nome in ("rampa", "gola_so") else mat, (*(p.n * (1 if lado == 0 else -1)), 0),
                       [(s + p.s0, z) for s, z in list(t.exterior.coords)[:-1]])
        for a, b, sol in p.vaos:
            v = Polygon([p.A + p.u * s + p.n * o_ for s, o_ in ((a, -p.esp - .3), (b, -p.esp - .3), (b, -p.esp), (b + .27, 0), (b + .27, .3), (a - .27, .3), (a - .27, 0), (a, -p.esp))])
            o.tampa(corpo.intersection(v), sol, "capeamento")
            corpo, coroa = corpo.difference(v), coroa.difference(v)
        if guar is not None:
            corpo, coroa = corpo.difference(guar), coroa.difference(guar)
            o.tampa(guar.intersection(Polygon([canto(0, 0), canto(1, 0), canto(1, -p.esp), canto(0, -p.esp)])), GUARITAS[NAS_GUARITAS[p.nome]][2] - .04, "lajeado")
        if deg:
            alto = Polygon([p.A + p.u * a + p.n * b for a, b in ((-9, 2), (deg[0], 2), (deg[0], -5), (-9, -5))])
            cap[p.el].prisma(coroa.difference(alto), deg[1] - .2, deg[1], "capeamento", fundo=True)
            o.lados(corpo.difference(alto), zb, deg[1] - .2, mat, so=lambda c, n: abs(n[0] * p.n[0] + n[1] * p.n[1]) < .97 and (np.array(c) - p.A) @ p.u > deg[0] + .1)
            corpo, coroa = corpo.intersection(alto), coroa.intersection(alto)
        o.lados(corpo, lambda x, y: max([zb(x, y)] + [sol for a, b, sol in p.vaos if a - .4 < (np.array((x, y)) - p.A) @ p.u < b + .4]), mais(zt, -.2), mat,
                so=lambda c, n: abs(n[0] * p.n[0] + n[1] * p.n[1]) < .97)
        cap[p.el].prisma(coroa, mais(zt, -.2), zt, "capeamento", fundo=True)
    blocos_negros(m, zpe)
    pedras_portao(m)
    escorrencias(m)
    mar.construir(m, POR, cord["muralha_mar"], para["muralha_mar"], cap["muralha_mar"])
    merloes(para["muralha_mar"], cap["muralha_mar"])

    # --- cunhais em silhares alternados nos vértices salientes
    for i, p in enumerate(PAN[:-1]):
        q = PAN[i + 1]
        vira = p.u[0] * q.u[1] - p.u[1] * q.u[0]
        if vira > -0.2:          # só ângulos salientes (o exterior está à esquerda)
            continue
        c = cunh[p.el]
        zc = min(p.cord[1], q.cord[0])
        zp = zpe[p.nome][1]
        h, z, k = .36, zc - .17, 0
        # o cunhal acaba na primeira pedra enterrada (solo natural ou terrapleno da bateria)
        pt = aresta(p, q, zp + 1, .05)[:2]
        zp = max(zp, terreno.z(*pt) - .05, 13.85 if i_bat(p, q) else -9)
        while z - .1 > zp:
            z0 = max(z - h, zp)
            silhar(c, p, q, z0 + .008, z - .008, (.42, .85) if k % 2 else (.85, .42))
            z, k = z0, k + 1
        if p.topo and q.topo:
            zt = min(DEGRAU.get(p.nome, (0, 99))[1], p.topo[1], q.topo[0]) - .2
            z = max(p.cord[1], q.cord[0]) + .17
            nf = max(1, round((zt - z) / h))
            for j in range(nf):
                silhar(c, p, q, z + (zt - z) * j / nf + .01, z + (zt - z) * (j + 1) / nf - .01, (.42, .85) if (j + k) % 2 else (.85, .42))
    return zpe


def i_bat(p, q):
    """O vértice da ponta sul assenta no terrapleno da bateria."""
    return {p.nome, q.nome} == {"face_s", "poente_s"}


def bloco(o, p, r, s, zz, w, h, e, gira, mat="bloco_negro"):
    """Pedra angulosa e achatada, metida no pano: quadrilátero torto com um ou dois cantos partidos e a face quase plana."""
    nz = np.array([*p.n, p.k]) / math.hypot(1, p.k)
    cantos = [np.array([a * w * r.uniform(.78, 1.12), b * h * r.uniform(.72, 1.15)]) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    parte = set(r.permutation(4)[:r.integers(1, 4)])
    P = []
    for i, c in enumerate(cantos):
        if i in parte:
            a, b = cantos[i - 1], cantos[(i + 1) % 4]
            P += [c + (a - c) * r.uniform(.2, .42), c + (b - c) * r.uniform(.2, .42)]
        else:
            P.append(c)
    P = np.array(P) @ np.array([[math.cos(gira), math.sin(gira)], [-math.sin(gira), math.cos(gira)]])
    N, tx, ty = len(P), r.uniform(-.09, .09), r.uniform(-.10, .06)

    def anel(k, f):
        return [p.fora(s + a * k, zz + b * k) + nz * (f + (tx * a + ty * b if f > 0 else 0)) for a, b in P]
    an = [anel(1.0, -.04), anel(.94, e * .72), anel(.80, e)]
    cen = sum(an[0]) / N
    o.face(an[-1], mat, nz)
    for u, v in zip(an[:-1], an[1:]):
        for i in range(N):
            j = (i + 1) % N
            for q in ([u[i], u[j], v[j]], [u[i], v[j], v[i]]):
                o.face(q, mat, (u[i] + u[j]) / 2 - cen + nz * .08)


def blocos_negros(m, zpe):
    """Baluartes NO e NE: pedras negras angulosas, pouco salientes (fotos 43, 44 e 46). O empreiteiro largou-as a olho: cada uma sai da sua
    fiada e do seu lugar e faltam muitas. Na face poente do NO juntam-se do lado da cortina, em baixo; no NE são raras (foto 10)."""
    r = np.random.default_rng(21)
    for nome, dens in (("face_no_o", .95), ("face_no_n", .30), ("flanco_no_n", .36), ("flanco_ne", .28), ("face_ne", .24)):
        p = POR[nome]
        o = m(f"Muralha_blocos_{nome}", "Muralhas", p.el, True)
        f1, f2 = r.uniform(0, 6.3, 2)
        alto = p.cord[0] - min(zpe[nome])
        postas = []
        for z in np.arange(p.cord[0] - .8, min(zpe[nome]), -.54):
            for s in np.arange(1.3 + r.uniform(0, .6), p.L - 1.2, .60):
                s, zz = s + r.uniform(-.24, .24), z + p.g * s + r.uniform(-.17, .17)
                q = p.fora(s, zz)
                d = dens + .20 * (math.sin(s * .62 + f1) + math.sin(z * .9 + s * .35 + f2)) * dens / .74
                if nome == "face_no_o":
                    d *= .16 + .84 / (1 + math.exp((s - 11.0 - 2.5 * (p.zc(s) - zz) / alto) / 1.8))
                if r.random() > d or zz < terreno.z(*(q[:2] + p.n * .1)) + .25 or zz > p.zc(s) - .5 or s < 1.2 or s > p.L - 1.2:
                    continue
                w = r.uniform(.15, .27) * (1 if r.random() < .75 else .7)
                h = w * r.uniform(.50, .82)
                if any(math.hypot(s - a, zz - b) < 1.05 * (w + c) for a, b, c in postas):
                    continue
                postas.append((s, zz, w))
                bloco(o, p, r, s, zz, w, h, r.uniform(.018, .05), r.normal(0, .16))


# o que está pregado na cortina junto ao portão (s, z): placas e faixa da Pousada
LIVRE = [(-2.3, -1.6, 28.8, 29.3), (1.6, 3.05, 28.6, 29.25), (3.6, 4.35, 27.2, 31.4)]


def pedras_portao(m):
    """Pé da cortina norte, dos dois lados do portão (foto 47): pedras grandes de basalto que se leem na sombra."""
    from .vegetacao import ERVAS_PORTAO
    p = POR["cortina_n"]
    r = np.random.default_rng(47)
    o = m("Muralha_pedras_portao", "Muralhas", p.el, True)
    o.cor0 = (.215, .21, .195)            # um pouco mais claras do que o pano à volta
    postas = []
    for _ in range(900):
        s, z = PORTAO_S + r.choice((-1, 1)) * r.uniform(1.75, 7.5), r.uniform(25.5, 30.0)
        w = r.uniform(.10, .24)
        h = w * r.uniform(.55, .85)
        q = p.fora(s, z)
        if z - h < terreno.z(*(q[:2] + p.n * .1)) + .1 or any(math.hypot(s - a, z - b) < 1.12 * (w + c) for a, b, c in postas):
            continue
        if any(a - w < PORTAO_S - s < b + w and c - h < z < d + h for a, b, c, d in LIVRE) or any(math.hypot(s - a, z - b) < w + c * .6 for a, b, c in ERVAS_PORTAO):
            continue
        if r.random() < (z - 27.8) / 1.9:
            continue
        postas.append((s, z, w))
        bloco(o, p, r, s, z, w, h, r.uniform(.010, .022), r.normal(0, .2), "alvenaria_zonas")


def escorrencias(m):
    """Sujidade a escorrer do cordão e do capeamento: uma película transparente a 12 mm do pano."""
    r = np.random.default_rng(4)
    H = 2.6
    for p in PAN:
        if p.nome in ("ponta_ne", "gola_ne", "terraco", "mar_sul"):
            continue
        o = m(f"Muralha_escorrido_{p.nome}", "Muralhas", p.el)
        x0 = r.uniform(0, 8)
        faixas = [(lambda s, p=p: p.zc(s) - .15, H - .06, FUROS.get(p.nome, []))]
        if p.topo:
            alt = min(p.topo[0] - p.cord[0], p.topo[1] - p.cord[1]) - .2 - .19
            if p.nome in DEGRAU:
                alt = DEGRAU[p.nome][1] - p.cord[0] - .4
            faixas.append((lambda s, p=p: min(p.zt(s), DEGRAU[p.nome][1] if p.nome in DEGRAU and s > DEGRAU[p.nome][0] else 99) - .21, alt, [ret(a - .29, b + .29, 0, 99) for a, b, _ in p.vaos]))
        for topo, alto, furos in faixas:
            cortes = [INICIO.get(p.nome, 0) + .06 if topo(0) > p.zc(0) else .06, p.L - .06] + ([DEGRAU[p.nome][0]] if p.nome in DEGRAU else [])
            cortes = sorted(cortes)
            for a, b in zip(cortes[:-1], cortes[1:]):
                a, b = a + .01, b - .01
                g = Polygon([(a, topo(a)), (b, topo(b)), (b, topo(b) - alto), (a, topo(a) - alto)])
                for f in furos:
                    g = g.difference(f)
                g = shapely.set_precision(g, 1e-4)
                for t in [t for q in partes(g) for t in shapely.constrained_delaunay_triangles(q).geoms]:
                    c = list(t.exterior.coords)[:-1]
                    o.face([p.fora(s, z, .012) for s, z in c], "escorrido", (*p.n, 0), [(s + x0, H - .02 - (topo(s) - z)) for s, z in c])


def nicho(o, p, g, prof, mat, fundo):
    """Vão num pano de talude, com fundo a `prof` m (portas da bateria e do ressalto)."""
    pts = list(shapely.geometry.polygon.orient(g).exterior.coords)
    c = g.centroid
    d = -np.array([*p.n, 0]) * prof
    for a, b in zip(pts[:-1], pts[1:]):
        e = np.array([b[1] - a[1], -(b[0] - a[0])])
        if e @ np.array([c.x - (a[0] + b[0]) / 2, c.y - (a[1] + b[1]) / 2]) < 0:
            e = -e
        A, B = p.fora(a[0], a[1]), p.fora(b[0], b[1])
        o.face([A, B, B + d, A + d], mat, (p.u[0] * e[0], p.u[1] * e[0], e[1]))
    for t in shapely.constrained_delaunay_triangles(g).geoms:
        o.face([p.fora(s, z) + d for s, z in list(t.exterior.coords)[:-1]], fundo, (*p.n, 0))


def silhar(c, p, q, z0, z1, w, o=.03):
    """Pedra de cunhal em L sobre os dois panos, `o` m saliente."""
    def anel(z):
        e, i = aresta(p, q, z, o), aresta(p, q, z, -.05)
        s = float((e[:2] - p.A) @ p.u)
        t = float((e[:2] - q.A) @ q.u)
        return [e, q.fora(t + w[1], z, o), q.fora(t + w[1], z, -.05), i, p.fora(s - w[0], z, -.05), p.fora(s - w[0], z, o)]
    a, b = anel(z0), anel(z1)
    m = sum(a) / 6
    k = int(abs(z1 * 97.3 + p.s0 * 13.7)) % 7            # cada pedra tem o seu tom e o seu bocado de imagem
    mat = ("cunhal", "cunhal_torrado", "cunhal_escuro", "cunhal", "cunhal_torrado", "cunhal", "cunhal_escuro")[k]
    dx, dy = 1.37 * k, .83 * ((k * 3) % 7)

    def pedra(f, n):
        c.face(f, mat, n, [(x + dx, y + dy) for x, y in uv_metros([np.asarray(g_, float) for g_ in f], mat)])
    for i in range(6):
        j = (i + 1) % 6
        if i in (2, 3):
            continue
        f = [a[i], a[j], b[j], b[i]]
        n = (*q.n, 0) if i == 0 else (*q.u, 0) if i == 1 else (*(-p.u), 0) if i == 4 else (*p.n, 0)
        pedra(f, n)
    pedra([b[0], b[1], b[2], b[3]], (0, 0, 1))
    pedra([b[0], b[3], b[4], b[5]], (0, 0, 1))
    pedra([a[0], a[1], a[2], a[3]], (0, 0, -1))
    pedra([a[0], a[3], a[4], a[5]], (0, 0, -1))
    return m


# blocos da muralha do mar a sul, em metros desde M1 (medidos na nuvem), entre eles as 6 canhoneiras
MERLOES = [(1.55, 8.6), (9.75, 13.4), (14.5, 18.35), (19.55, 23.35), (24.75, 28.65), (30.05, 33.95), (35.5, 37.75)]


def merloes(o, cap):
    """Sete merlões largos em trapézio (a canhoneira tem 0,8 m por dentro e abre em funil para o mar), rebocados, sobre um murete com
    berma exterior a 25 m; o topo desce para o mar, de 27,5 para 26,9 m. A face de fora recua de 0 a 0,35 m da magistral."""
    p = POR["mar_sul"]
    q = lambda s, t: p.A + p.u * s + p.n * t  # noqa: E731
    dentro = lambda s: -3.05 - .55 * s / p.L  # noqa: E731
    fora = lambda s: .02 - .37 * s / p.L  # noqa: E731
    sol = Polygon([q(1.5, fora(0)), q(p.L, fora(p.L)), q(p.L, dentro(p.L)), q(.3, dentro(0)), q(.3, -1.0), q(1.5, -1.0)])
    soleira = plano((*q(0, -3.0), 26.12), (*q(30, -3.0), 26.10), (*q(0, 0), 25.90))
    o.prisma(sol, 24.5, soleira, "reboco_merlao", mat_topo="berma")
    zt = plano((*q(4.5, -3.0), 27.53), (*q(36.5, -3.0), 27.32), (*q(4.5, -.5), 27.03))
    canto = Polygon([(-3.75, -45.75), (-2.35, -47.9), (-3.1, -49.2), (-3.0, -50.35), (-4.4, -51.45), (-6.4, -49.05)])     # o último dobra o canto
    o.prisma(canto, 24.6, mais(zt, -.16), "reboco_merlao", topo=False)
    cap.prisma(canto.buffer(.015, join_style="mitre"), mais(zt, -.16), zt, "reboco_merlao", mat_topo="topo_merlao", fundo=True)
    for i, (a, b) in enumerate(MERLOES[:-1]):
        fa, fb = (0 if i == 0 else .45), .45
        g = Polygon([q(a - fa * .4, dentro(a)), q(b + fb * .4, dentro(b)), q(b - fb, fora(b)), q(a + fa, fora(a))])
        o.prisma(g, 25.8, mais(zt, -.16), "reboco_merlao", topo=False)
        cap.prisma(g.buffer(.015, join_style="mitre"), mais(zt, -.16), zt, "reboco_merlao", mat_topo="topo_merlao", fundo=True)
    # remate com a muralha baixa: topo do primeiro bloco até ao parapeito das lajes
    cap.prisma(Polygon([q(-.1, -1.05), q(1.6, -1.05), q(1.6, -3.0), q(-.1, -1.2)]), 24.5, 26.35, "capeamento")
