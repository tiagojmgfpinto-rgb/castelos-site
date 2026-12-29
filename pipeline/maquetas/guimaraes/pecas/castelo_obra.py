"""Castelo de Guimarães 1.0: torres, panos, alcáçova, portas, escadas, adarves e passadiço, a partir das medidas de
castelo_planta.py. `construir_castelo(g)` recebe os globais do construir.py (Malha, cota, GRUPOS, MATS, MEDIDAS...)."""
import math

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon

from . import castelo_pedra
from . import castelo_planta as T
from .castelo_corpo import Corpo, Linha, faixa, tiras_arco, vao_reto
from .castelo_planta import cena

UP = np.array([0.0, 0.0, 1.0])
# materiais das malhas de pedra (índices): 0 parede, 1 sombra, 2 cantaria, 3 capa, 4 ponta, 5 cunhal, 6 lajes, 7 juntas
MATS_TORRE = ["pedra", "sombra", "cantaria_castelo", "capa_merlao", "ponta_merlao", "cunhal", "lajes_adarve", "junta_laje", "hera_castelo"]
MATS_PANO = ["pedra_panos", *MATS_TORRE[1:]]
MATS_ALC = ["pedra_alcacova", *MATS_TORRE[1:]]


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def esq(t):
    """Normal à esquerda de t."""
    return np.array([-t[1], t[0]])


def solido(m, base, topo, mat):
    """Sólido entre dois polígonos 3D com os mesmos vértices, base (vista de cima, anti-horária) e topo."""
    n = len(base)
    m.face(topo, mat, fixa=True)
    m.face(base[::-1], mat, fixa=True)
    for i in range(n):
        j = (i + 1) % n
        m.face([base[i], base[j], topo[j], topo[i]], mat, fixa=True)


def bloco(m, c, u, larg, prof, z0, z1, mat, incl=0.0):
    """Bloco com fundo, centrado em c, eixo u; incl: o topo e o fundo sobem isto ao longo de u."""
    u = np.asarray(u, float)
    w = esq(u)
    q = [(c + u * a * larg / 2 + w * b * prof / 2, a) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    solido(m, [(*p, z0 + incl * a / 2) for p, a in q], [(*p, z1 + incl * a / 2) for p, a in q], mat)


def extrudir(m, perfil, origem, u, n, d0, d1, mat):
    """Perfil (s, z) no plano que passa em origem com eixo u, extrudido de d0 a d1 ao longo de n (para fora)."""
    p = shapely.geometry.polygon.orient(Polygon(perfil), 1.0)
    pts = list(p.exterior.coords)[:-1]
    P = lambda s, z, d: (*(origem + u * s + n * d), z)
    direto = np.cross([*u, 0], UP)[:2] @ n > 0  # (u, z) anti-horário visto de fora
    if d1 < d0:
        d0, d1 = d1, d0
    for tri in shapely.constrained_delaunay_triangles(p).geoms:
        t = list(shapely.geometry.polygon.orient(tri, 1.0).exterior.coords)[:3]
        fr, tr = [P(s, z, d1) for s, z in t], [P(s, z, d0) for s, z in t]
        m.face(fr if direto else fr[::-1], mat, fixa=True)
        m.face(tr[::-1] if direto else tr, mat, fixa=True)
    for (s0, z0), (s1, z1) in zip(pts, pts[1:] + pts[:1]):
        q = [P(s0, z0, d1), P(s0, z0, d0), P(s1, z1, d0), P(s1, z1, d1)]
        m.face(q if direto else q[::-1], mat, fixa=True)


def merlao(m, c, u, larg, z0, ponta, corpo, prof=0.58, vao=False, afunda=0.0):
    """Merlão aprovado (corpo, fiada de capa e ponta), com a ponta romba medida: a pirâmide acaba num topo de 12 %."""
    c, u = np.asarray(c, float), np.asarray(u, float)
    w = esq(u)
    zc = z0 + corpo
    if vao:  # vãozinho em arco na base (077): o rasgo continua para baixo no parapeito
        r = 0.115
        arco = [(r * math.cos(a), z0 + 0.12 + 1.35 * r * math.sin(a)) for a in np.linspace(math.pi, 0, 7)]
        perfil = [(-larg / 2, z0), (-r, z0), *arco, (r, z0), (larg / 2, z0), (larg / 2, zc - 0.14), (-larg / 2, zc - 0.14)]
        extrudir(m, perfil, c, u, w, -prof / 2, prof / 2, 0)
    else:
        bloco(m, c, u, larg, prof, z0 - afunda, zc - 0.14, 0)
    bloco(m, c, u, larg, prof, zc - 0.14, zc, 3)
    q = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    base = [(*(c + u * a * larg / 2 + w * b * prof / 2), zc) for a, b in q]
    topo = [(*(c + u * a * larg * 0.06 + w * b * prof * 0.13), ponta) for a, b in q]
    solido(m, base, topo, 4)


def misula(m, p, t, n, y0, y1, larg=0.36, sai=0.42):
    """Mísula: pedra saliente da face, com o fundo cortado em chanfro."""
    h = y1 - y0
    perfil = [(-0.15, y1), (-0.15, y0), (sai * 0.35, y0), (sai, y0 + h * 0.5), (sai, y1)]  # (n, z)
    extrudir(m, perfil, p, n, t, -larg / 2, larg / 2, 0)


def fresta(m, corpo, a, b, s, z0, z1, larg, prof=0.5):
    """Fresta fina e funda numa face a->b (pedra à esquerda), com o fundo em sombra."""
    vao_reto(corpo, a, b, -0.01, prof, s - larg / 2, s + larg / 2, z0, z1)
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = unit(b - a)
    q = a + t * s + esq(t) * (prof - 0.04)
    m.face([(*(q - t * larg / 2), z0), (*(q + t * larg / 2), z0), (*(q + t * larg / 2), z1), (*(q - t * larg / 2), z1)], 1, fixa=True)


class Castelo:
    def __init__(self, g):
        self.g = g
        self.cota = g["cota"]
        self.Malha = g["Malha"]
        self.GR = g["GRUPOS"]
        self.MED = g["MEDIDAS"]
        self.conta = {}

    def objeto(self, m, nome, elemento, mats, grupo, uv=3.0, topo=None, linha=None):
        """topo: cota do parapeito (número ou função) de onde descem os escorridos; linha: paramento de fora dos panos."""
        pedra = any(x in castelo_pedra.COM_PATINA for x in mats)
        if pedra:
            castelo_pedra.quadricular(m, mats, cota=castelo_pedra.chao_visto(self.g))
        ob = m.objeto(nome, elemento, mats, self.GR[grupo], uv=None)
        if pedra:
            zt = max(p[2] for p in m.v) if topo is None else topo
            f = zt if callable(zt) else (lambda x, y: np.full(len(x), float(zt)))
            castelo_pedra.acabar(ob, mats, f, self.cota, linha, uv or 3.0)
        elif uv:
            from kit.cena import uv_mundo
            uv_mundo(ob, uv)
        return ob

    def chao_min(self, x, y, r=1.0):
        return float(min(self.cota(x + dx, y + dy) for dx in (-r, 0, r) for dy in (-r, 0, r)))

    # ------------------------------------------------------------ torres
    def torre(self, tid):
        d = T.TORRES[tid]
        cs = cena(d["cantos"])
        cen = cs.mean(0)
        poly = shapely.geometry.polygon.orient(Polygon(cs), 1.0)
        base_f = lambda x, y: self.chao_min(x, y) - 1.0
        m = self.Malha()
        m.mat_capa, m.mat_ponta, m.mat_cunhal = 3, 4, 5
        menagem = tid == "torre_menagem"
        co = Corpo(poly, base_f, d["terraco"], 0, 0 if d.get("cume") or menagem else 6)
        # interior do parapeito: 0,6 m para dentro só nas faces fechadas
        dentro_ = poly
        faces = []
        for i in range(4):
            a, b = cs[i], cs[(i + 1) % 4]
            t = unit(b - a)
            nin = esq(t) if esq(t) @ (cen - a) > 0 else -esq(t)
            faces.append((a, b, t, nin))
            if d["faces"][i] is not None:
                q = [a - t * 30 + nin * 0.6, b + t * 30 + nin * 0.6, b + t * 30 + nin * 40, a - t * 30 + nin * 40]
                dentro_ = dentro_.intersection(Polygon(q))
        anel = poly.difference(dentro_)
        for q in getattr(anel, "geoms", [anel]):
            co.zona(q, [(None, d["parapeito"])], mat_topo=0, nome="parapeito")
        # face virada com a pedra à esquerda, para as funções de vãos
        lado = lambda i: (faces[i][0], faces[i][1]) if esq(faces[i][2]) @ faces[i][3] > 0 else (faces[i][1], faces[i][0])

        def s_em(i, p):
            a, b = lado(i)
            return float((cena(p) - a) @ unit(b - a))
        n_fr = 0
        for t_, i, p, y0, y1, w in T.FRESTAS:
            if t_ == tid:
                fresta(m, co, *lado(i), s_em(i, p), y0, y1, w)
                n_fr += 1
        for t_, i, p, y0, y1, w in T.FRESTAS_PARAPEITO:
            if t_ == tid:
                s = s_em(i, p)
                vao_reto(co, *lado(i), -0.01, 0.62, s - w / 2, s + w / 2, y0, y1)
        if menagem:
            for i, s in T.SETEIRAS_MENAGEM:
                a, b, t, nin = faces[i]
                s_ = float((a + t * s - lado(i)[0]) @ unit(lado(i)[1] - lado(i)[0]))
                vao_reto(co, *lado(i), -0.01, 0.62, s_ - 0.07, s_ + 0.07, 66.2, 66.62)
        for t_, i, p, y0, y1 in T.PORTAS_ADARVE:
            if t_ == tid:
                self.porta_adarve(m, co, *lado(i), s_em(i, p), y0, y1)
        if menagem:  # porta alta da face SO, ao cimo do passadiço (061): vão direito de 1,1 m, padieira e folha verde recuada
            a, b = lado(2)
            s, t = s_em(2, (36.5, -86.1)), unit(b - a)
            vao_reto(co, a, b, -0.01, 0.5, s - 0.55, s + 0.55, 48.2, 50.3)
            self.folhas(m, a + t * s + esq(t) * 0.4, t, -esq(t), [(-0.57, 48.2), (0.57, 48.2), (0.57, 50.3), (-0.57, 50.3)], 0.06, mat=9)
            bloco(m, a + t * s + esq(t) * 0.12, t, 1.55, 0.3, 50.3, 50.68, 2)
        if tid == "torre_sul":
            self.arco_sul(m, co, *lado(2))
        if tid == "torre_sudoeste":
            self.escada_so(co, poly, d)
        if tid == "torre_noroeste":
            self.escada_no(co, poly, d)
        # merlões
        n_mer = [0, 0, 0, 0]
        for i, (a, b, t, nin) in enumerate(faces):
            if d["faces"][i] is None:
                continue
            for s, ponta in d["faces"][i]:
                vao = (tid, i, s) in T.MERLOES_VAO
                c = a + t * s + nin * 0.3
                if vao:
                    s_ = float((a + t * s - lado(i)[0]) @ unit(lado(i)[1] - lado(i)[0]))
                    vao_reto(co, *lado(i), -0.01, 0.62, s_ - 0.115, s_ + 0.115, d["parapeito"] - 0.42, d["parapeito"])
                merlao(m, c, t, d["larg"], d["parapeito"], ponta, d["corpo"], vao=vao)
                n_mer[i] += 1
            for k in (i, (i + 1) % 4):
                n_mer[i] += d["cunhais"][k] is not None
        for i in range(4):  # cunhais: pedra de 0,8 m encostada às duas faces
            if d["cunhais"][i] is None:
                continue
            (_, _, tp, np_), (_, _, tn, nn) = faces[i - 1], faces[i]
            # vértice deslocado 0,41 m para dentro das duas faces
            A = np.array([np_, nn])
            v = cs[i] + np.linalg.solve(A, np.array([0.41, 0.41]))
            longo = 0.25 if (tid, i) == ("torre_noroeste", 1) else 0.0  # o do cunhal N da torre NO cobre um vãozinho em arco (066)
            merlao(m, v + tn * longo / 2, tn, 0.8 + longo, d["parapeito"], d["cunhais"][i], d["corpo"], prof=0.8)
            if longo:
                a, b = lado(1)
                s_ = float((cs[1] + tn * 0.80 - a) @ unit(b - a))
                tiras_arco(co, a, b, -0.01, 0.62, s_, 0.23, d["parapeito"] - 0.2, d["parapeito"] - 0.52, fecho=d["parapeito"] - 0.04, k=6)
        self.conta[tid] = n_mer
        if tid == "torre_sudoeste":  # o merlão do pedaço de parede entre a escada e o terraço (058; não é da gola)
            merlao(m, *self._merlao_so, 0.85, 56.1, 57.7, 0.95, prof=0.48)
        co.construir(lambda p, nome: m)
        self.cunhais(m, faces, d)
        for t_, i, p, y0, y1 in T.MISULAS:
            if t_ == tid:
                a, b, t, nin = faces[i]
                q = a + t * float((cena(p) - a) @ t)
                misula(m, q, t, -nin, y0, y1)
        for t_, i, p, y0, y1, w, sai in T.GARGULAS:
            if t_ == tid:
                a, b, t, nin = faces[i]
                q = a + t * float((cena(p) - a) @ t)
                bloco(m, q - nin * (sai / 2 - 0.1), t, w, sai + 0.2, y0, y1, 0)
        if menagem:
            self.menagem_extra(m, poly, faces, d)
        nome, grupo, el = tid.title(), "Torres", tid
        if tid.startswith("porta_"):
            grupo, el = "Portas", tid.rsplit("_", 1)[0]
        if menagem:
            nome, grupo = "Torre_Menagem", "Torre_Menagem"
        self.objeto(m, nome, el, MATS_TORRE + ["madeira_porta_canto"] * (menagem or any(t_ == tid for t_, *_ in T.PORTAS_ADARVE)), grupo, topo=d["parapeito"])
        if d.get("cume") or menagem:  # telhado de quatro águas, em objeto próprio (UV pela pendente)
            mt = self.Malha()
            b = np.array(shapely.geometry.polygon.orient(poly.buffer(-0.62, join_style="mitre"), 1.0).exterior.coords)[:-1]
            self.g["telhado_ate"](mt, b, d["terraco"] + 0.02, d.get("cume", 68.1), mat=0, cumes=True)
            mt.objeto("Telhado_" + nome, el, ["telha"], self.GR[grupo])
        ch = [float(self.cota(*(c + unit(c - cen) * 1.0))) for c in cs]
        self.MED[tid] = {"topo": max(x for x in [p for f in d["faces"] if f for _, p in f]) + 200, "terraco": d["terraco"] + 200,
                         "parapeito": d["parapeito"] + 200, "pe": min(ch) + 200, "merloes_por_face": n_mer, "frestas": n_fr}

    def cunhais(self, m, faces, d):
        """Cunhais de silharia nos cantos fechados: blocos alternados de 0,92 e 0,46 m, uma fiada cada, 1 cm salientes."""
        for i in range(4):
            if d["faces"][i] is None or d["faces"][i - 1] is None:
                continue
            (_, _, tp, np_), (a, _, tn, nn) = faces[i - 1], faces[i]
            # as juntas horizontais são as da silharia da parede: o cunhal lê-se na mesma fiada
            zs = castelo_pedra.fiadas_entre(self.chao_min(*a, r=0.3) - 0.3, d["parapeito"])
            for k, (z, z1) in enumerate(zip(zs[:-1], zs[1:])):
                l1, l2 = (0.92, 0.46) if k % 2 == 0 else (0.46, 0.92)
                m.caixa(a + tn * (l1 / 2 - 0.012) + nn * 0.038, tn, l1, 0.1, z + 0.006, z1 - 0.006, 5)
                m.caixa(a - tp * (l2 / 2 - 0.012) + np_ * 0.038, tp, l2, 0.1, z + 0.006, z1 - 0.006, 5)

    def porta_adarve(self, m, co, a, b, s, sole, fecho):
        """Porta em arco de volta perfeita para o adarve: vão de 1,2 m recuado 0,45 m, com folha de madeira verde."""
        L = 1.2
        nasc = fecho - L / 2
        tiras_arco(co, a, b, -0.01, 0.45, s, L, nasc, sole)
        t = unit(np.asarray(b) - a)
        nf = -esq(t)
        c = np.asarray(a) + t * s
        self.folhas(m, c - nf * 0.38, t, nf, [(-L / 2 - 0.05, sole), (L / 2 + 0.05, sole), *[(0.65 * math.cos(x), nasc + 0.62 * math.sin(x)) for x in np.linspace(0, math.pi, 13)]],
                    0.06, mat=9)
        self.g["aduelas"](m, c, t, nf, L, sole, nasc - sole, 2, esp=0.35, saliencia=0.03)
        self._porta_torre = True

    def folhas(self, m, c, t, nf, perfil, esp, mat, chapas=None):
        """Folha de porta com o perfil (s, z), de espessura esp para dentro da face; chapas: (mat, ds, dz) quadrícula de
        chapa pregada em relevo de 1,5 cm, com a junta das duas folhas ao meio."""
        extrudir(m, perfil, c, t, nf, -esp, 0.0, mat)
        if not chapas:
            return
        mc, ds, dz = chapas
        p = Polygon(perfil).buffer(-0.03)
        x0, z0, x1, z1 = p.bounds
        nx = 2 * max(1, round((x1 - x0) / 2 / ds))
        nz = max(1, round((z1 - z0) / dz))
        for i in range(nx):
            for j in range(nz):
                xa, xb = x0 + (x1 - x0) * i / nx, x0 + (x1 - x0) * (i + 1) / nx
                g_ = 0.03 if i == nx // 2 else 0.008
                g2 = 0.03 if i == nx // 2 - 1 else 0.008
                q = p.intersection(shapely.box(xa + g_, z0 + (z1 - z0) * j / nz + 0.008, xb - g2, z0 + (z1 - z0) * (j + 1) / nz - 0.008))
                if q.geom_type == "Polygon" and q.area > 0.01:
                    extrudir(m, list(q.exterior.coords)[:-1], c, t, nf, -0.01, 0.018, mc)

    def arco_sul(self, m, co, a, b):
        """Arco grande da face S da torre S (024, 022, 023): volta perfeita de 3,3 m, fundo de 2,2 m, com um arco mais
        pequeno entaipado no fundo, encostado ao lado direito (medidas do entaipado estimadas a partir da 022)."""
        S = 3.65  # s do eixo desde o cunhal SO (medido 2,05 a 5,3)
        sole = 38.2
        tiras_arco(co, a, b, -0.01, 2.2, S, 3.3, 42.4 - 1.65, sole, k=16)
        tiras_arco(co, a, b, 2.19, 2.5, S + 0.55, 2.0, 39.7, sole, k=12)  # o entaipado: vão recuado 0,3 m
        t = unit(np.asarray(b) - a)
        nf = -esq(t)
        c = np.asarray(a) + t * S
        self.g["aduelas"](m, c, t, nf, 3.3, sole, 42.4 - 1.65 - sole, 2, esp=0.42, saliencia=0.03)
        self.g["aduelas"](m, c + t * 0.55 - nf * 2.2, t, nf, 2.0, sole, 1.5, 2, esp=0.28, saliencia=0.03)
        self.MED["arco_torre_sul"] = {"vao": 3.3, "fecho": 242.4, "soleira": 238.2, "fundo": 2.2, "entaipado": [2.0, 2.5]}

    def escada_so(self, co, poly, d):
        """Gola da torre SO (058): primeiro lanço ao longo da gola, de NO para SE, de 51,0 a 53,6; vira a sudoeste e chega
        ao terraço (54,8) junto ao parapeito SE. Entre a escada e o terraço fica um pedaço de parede com um merlão."""
        a, b = cena([(35.0, -74.6), (38.8, -69.8)])  # gola, com a torre à direita
        L = float(np.hypot(*(b - a)))
        larg = 1.35
        s0, s1 = 0.75, 4.55  # o lanço fica entre o cunhal NO e o parapeito SE
        n = 12
        co.zona(faixa(a, b, -larg, 0.3, 0.62, s0), [(None, 51.0)], mat_topo=6)
        for i in range(n):
            co.zona(faixa(a, b, -larg, 0.3, s0 + (s1 - s0) * i / n, s0 + (s1 - s0) * (i + 1) / n),
                    [(None, 51.0 + 2.6 * (i + 1) / n)], mat_topo=6)
        co.zona(faixa(a, b, -larg, 0.3, s1, L - 0.62), [(None, 53.6)], mat_topo=6)
        for i in range(5):  # segundo lanço, para sudoeste
            co.zona(faixa(a, b, -larg - 0.36 * (i + 1), -larg - 0.36 * i, s1 - 0.25, L - 0.62), [(None, 53.6 + 1.2 * (i + 1) / 5)], mat_topo=6)
        t = unit(b - a)
        co.zona(faixa(a, b, -larg - 0.5, -larg, 0.62, 2.35), [(None, 56.1)], mat_topo=0)
        co.zona(faixa(a, b, -larg - 0.5, -larg, 2.35, 2.8), [(None, 55.7)], mat_topo=0)  # a ponta cai em dentes (058)
        co.zona(faixa(a, b, -larg - 0.5, -larg, 2.8, 3.2), [(None, 55.25)], mat_topo=0)
        self._merlao_so = (a + t * 1.55 - esq(t) * (larg + 0.25), t)

    def escada_no(self, co, poly, d):
        """Gola da torre NO (066): um só lanço encostado à gola, de NE para SO, de 50,4 a 53,4, 14 degraus; a NE a gola
        fecha com um troço de parede até ao cunhal."""
        a, b = cena([(28.4, -104.6), (22.7, -101.2)])  # de NE para SO; a torre fica à direita
        L = float(np.hypot(*(b - a)))
        larg = 1.0
        s0, s1 = 1.75, 5.85
        n = 14
        co.zona(faixa(a, b, -larg, 0.3, 0.95, s0), [(None, 50.35)], mat_topo=6)
        for i in range(n):
            co.zona(faixa(a, b, -larg, 0.3, s0 + (s1 - s0) * i / n, s0 + (s1 - s0) * (i + 1) / n),
                    [(None, 50.4 + 3.0 * (i + 1) / n)], mat_topo=6)
        co.zona(faixa(a, b, -0.95, 0.3, -0.3, 0.95), [(None, d["parapeito"])], mat_topo=0)  # troço de parede até ao cunhal

    def menagem_extra(self, m, poly, faces, d):
        """Talude escalonado (0.11, aprovado), porta alta na face SO com duas mísulas e a hera do cunhal S."""
        for k in range(3):
            anel = poly.buffer(0.4 * (3 - k), join_style="mitre").difference(poly.buffer(-0.3, join_style="mitre"))
            fora = np.array(shapely.geometry.polygon.orient(anel, 1.0).exterior.coords)[:-1]
            alt = np.array([float(self.cota(*q)) for q in fora]) + 0.35 * (k + 1)
            m.prisma(fora, alt - 2.5, alt, 0)
        a, b, t, nin = faces[2]
        p = cena((36.5, -86.1))
        q = a + t * float((p - a) @ t)
        for s in (-0.55, 0.55):  # mísulas do passadiço
            misula(m, q + t * s, t, -nin, 47.35, 47.85, larg=0.35, sai=0.7)
        self.porta_alta = (q, t, -nin)
        # hera: folhagem miúda do cunhal S, sobretudo na face SE, y 57 a 63, em manchas com escorrimento (028, 052)
        rng = np.random.default_rng(52)
        n = 0
        for i, sg, k in ((1, -1, 8), (2, 1, 3)):
            a, b, t, nin = faces[i]
            c0 = b if sg < 0 else a
            for z in np.linspace(57.0, 63.2, k):  # tufos pelo cunhal abaixo, com folgas, a escorrer (052)
                n += self.hera(m, rng, c0 + t * sg * abs(rng.normal(0.15, 0.2)), z + rng.normal(0, 0.25), t, -nin, rng.uniform(0.25, 0.55), rng.uniform(0.4, 0.9), 150, 8)
        self.MED["menagem_hera"] = {"tufos": n, "y": [56.4, 63.6]}

    def hera(self, m, rng, c, z, t, nf, larg, alt, n, mat):
        """Mancha de hera numa parede: folhas soltas de 9 a 17 cm, densas ao meio e ralas na borda, a cair."""
        for _ in range(n):
            s, h = rng.normal(0, larg * 0.6), rng.normal(0, alt * 0.55) - 0.35 * alt * rng.random() ** 3
            w, a_ = rng.uniform(0.09, 0.17), rng.uniform(-0.7, 0.7)
            p = np.array([*(c + t * s + nf * rng.uniform(0.03, 0.03 + 0.14 * math.exp(-(s / larg) ** 2))), z + h])
            e1 = np.array([*(t * math.cos(a_) + nf * rng.uniform(-0.25, 0.25)), math.sin(a_)]) * w / 2
            e2 = np.array([*(-t * math.sin(a_) + nf * rng.uniform(0.0, 0.7)), -math.cos(a_)]) * w * 0.6
            m.face([p - e1, p + e2, p + e1, p - e2 * 0.7], mat, fixa=True)
        return n

    def moita(self, m, rng, c, r, n, mat):
        """Hera sobre as rochas (036, 041): folhas numa calote achatada de raio r assente em c = (x, y da cena, z)."""
        for _ in range(n):
            d = rng.normal(0, 1, 3)
            d[2] = abs(d[2]) * 0.8 + 0.05
            d /= np.linalg.norm(d)
            q = rng.uniform(0.75, 1.08) * (0.8 + 0.35 * math.sin(3 * math.atan2(d[1], d[0]) + c[0]))
            p = np.array(c) + d * np.array([r, r, r * 0.62]) * q
            e1 = np.cross(d, rng.normal(0, 1, 3))
            e1 = e1 / np.linalg.norm(e1)
            e2 = np.cross(d, e1) + d * rng.uniform(-0.5, 0.5)
            w = rng.uniform(0.12, 0.22)
            m.face([p - e1 * w / 2, p + e2 * w * 0.6, p + e1 * w / 2, p - e2 * w * 0.45], mat, fixa=True)
        return n

    # ------------------------------------------------------------ panos, alcáçova e portas
    def adarve(self, x, y):
        """Cota do lajeado fora dos degraus (medidas, «Adarves e escadas»)."""
        z = -y
        if x > 50:
            return float(np.interp(-z, [66, 72, 79, 85, 92, 110], [48.4, 48.5, 48.3, 48.12, 48.06, 48.1]))
        if x < 34 and z > -98.6 and z < -76:
            return float(np.interp(z, [-98, -95], [48.6, 48.85]))
        if x < 34:
            return 48.6
        return 48.4

    def panos(self):
        reg = Polygon(cena(T.FORA)).buffer(0).difference(Polygon(cena(T.PATIO)))
        t0, t1 = cena([T.TRANSV_0, T.TRANSV_1])
        et = unit(t1 - t0)
        reg = reg.union(faixa(t0 - et * 0.9, t0 + et * 6.95, -0.5, 0.5))
        reg = max(getattr(reg, "geoms", [reg]), key=lambda q: q.area)
        base = lambda x, y: self.chao_min(x, y) - 1.0
        co = Corpo(reg, base, self.adarve, 0, 6)
        G = lambda *p: [cena(q) for q in p]
        nomeE = "muralha_nascente"
        # --- degraus e patamares do adarve
        def degraus(a, b, n, z0, z1, larg=2.7):
            a, b = G(a, b)
            L = float(np.hypot(*(b - a)))
            for i in range(n):
                co.zona(faixa(a, b, -larg, larg, L * i / n, L * (i + 1) / n), [(None, z0 + (z1 - z0) * (i + 1) / n)], nome="degrau")
        co.zona(cena([(33.3, -73.9), (37.7, -77.3), (41.2, -73.6), (43.9, -71.4), (40.9, -66.4), (38.0, -68.4)]), [(None, 51.0)], nome="patamar")
        degraus((33.5, -78.7), (35.5, -75.6), 8, 48.9, 51.0)
        degraus((42.3, -69.0), (45.3, -67.0), 10, 51.0, 48.4)
        co.zona(cena([(23.2, -105.0), (26.6, -99.2), (29.2, -101.7), (26.5, -106.0)]), [(None, 50.2)], nome="patamar")
        degraus((22.5, -100.7), (24.9, -102.1), 7, 48.6, 50.2, larg=3.4)
        degraus((27.3, -103.4), (29.65, -104.75), 8, 50.2, 48.15, larg=2.6)
        # --- alcáçova: 2,0 m de espessura até 48,1, 0,85 m daí para cima
        A, B = G(T.ALC_A, T.ALC_B)
        uA = unit(B - A)
        nA = esq(uA)  # para dentro
        s_x = lambda x: (x - A[0]) / uA[0]
        sf = s_x(T.ALC_FIM_X)
        co.zona(faixa(A, B, 0.0, 2.03, -0.1, s_x(29.75)), [(None, 48.15)], mat_topo=0, nome="ressalto")
        crista = lambda x, y: 55.0 + 0.4 * float(np.clip((np.array([x, y]) - A) @ nA / 0.85, 0, 1))
        co.zona(faixa(A, B, -0.02, 0.85, -0.5, sf), [(None, crista)], mat_topo=3, nome="alcacova")
        # parede transversal: 55,4 junto à alcáçova, 50,7 a meio, ruína em dentes até ao chão
        dentes = [(-0.9, 1.75, 55.4), (1.75, 2.0, 54.5), (2.0, 2.25, 53.6), (2.25, 2.45, 52.3), (2.45, 5.2, 50.7), (5.2, 5.42, 49.9), (5.42, 5.6, 49.0),
                  (5.6, 5.86, 48.3), (5.86, 6.02, 47.3), (6.02, 6.28, 46.5), (6.28, 6.42, 45.4), (6.42, 6.7, 44.4), (6.7, 6.95, 43.2)]
        for a_, b_, z in dentes:
            co.zona(faixa(t0, t0 + et, -0.5, 0.5, a_, b_), [(None, z)], mat_topo=0, nome="transversal")
        # passagem aberta no fim do adarve NO (066, 085)
        vao_reto(co, t0, t0 + et, -0.6, 0.6, -0.2, 0.75, 48.15, 50.2)
        # vãos da alcáçova: furam mesmo o muro; por dentro alargam
        for x0, x1, y0, y1, tipo in T.VAOS_ALC:
            sa, sb = s_x(x0), s_x(x1)
            sc, w = (sa + sb) / 2, sb - sa
            if tipo == "conopial":
                k = 8
                us = np.linspace(-w / 2, w / 2, k + 1)
                f = lambda u, y1=y1, w=w: y1 - 0.12 * (abs(u) / (w / 2)) ** 0.6 * (0.55 + 0.45 * abs(u) / (w / 2))
                for u0, u1 in zip(us[:-1], us[1:]):
                    ceu = lambda x, y, u0=u0, u1=u1, f=f, sc=sc: float(np.interp((np.array([x, y]) - A) @ uA - sc, [u0, u1], [f(u0), f(u1)]))
                    vao_reto(co, A, B, -0.05, 0.32, sc + u0, sc + u1, y0, ceu)
            else:
                vao_reto(co, A, B, -0.05, 0.32, sa, sb, y0, y1)
            fo = 0.15
            vao_reto(co, A, B, 0.32, 0.9, sa - fo, sb + fo, y0, y1 + 0.08)
            if tipo == "mainel":  # conversadeiras: o vão desce por dentro ao adarve, com um assento de cada lado
                co.zona(faixa(A, B, 0.32, 0.86, sa - fo + 0.32, sb + fo - 0.32), lambda bx: [(bx[0][0], 48.4), *bx[1:]], nome="alcacova")
        # --- parapeitos, com o topo ao longo da linha
        self.linhas = {}
        for nome, d in T.PANOS.items():
            ln = Linha(cena(d["linha"]))
            self.linhas[nome] = ln
            par = np.array(d["parapeito"], float)
            zp = lambda x, y, ln=ln, par=par: float(np.interp(ln.s_de(x, y), par[:, 0], par[:, 1]))
            fx = ln.ls.buffer(0.6, single_sided=True, join_style="mitre")

            def interv(bx, zp=zp):
                b_, t_ = bx[-1]
                return [*bx[:-1], (b_, lambda x, y: max(zp(x, y), t_(x, y) if callable(t_) else t_))]
            for q in getattr(fx, "geoms", [fx]):
                co.zona(q, interv, mat_topo=0, nome="parapeito")
        # troço a poente da alcáçova, com um só merlão
        co.zona(faixa(A, B, -0.02, 0.6, sf, s_x(27.6)), [(None, 50.8)], mat_topo=0, nome="parapeito")
        # --- porta principal: parede entre as torres, arco quebrado por fora e volta perfeita por dentro
        g0, g1 = G((58.6, -94.34), (58.4, -96.46))
        Lg = float(np.hypot(*(g1 - g0)))
        co.zona(faixa(g0, g1, 0.0, 0.6, -0.4, Lg + 0.4), [(None, 49.05)], mat_topo=0, nome="parapeito")
        sp = Lg / 2
        chao_p = lambda x, y: 41.6 + 0.75 * float(np.clip(((np.array([x, y]) - g0) @ esq(unit(g1 - g0)) - 0.6) / 2.4, 0, 1))
        tiras_arco(co, g0, g1, -0.02, 0.5, sp, 1.9, 44.4 - 1.9 * math.sin(math.pi / 3), 41.6, quebrado=True, k=12)
        tiras_arco(co, g0, g1, 0.5, 4.5, sp, 2.1, 43.65, chao_p, k=12)
        for s in (sp - 0.75, sp + 0.75):  # dois rasgos no parapeito, dos lados do merlão (012)
            vao_reto(co, g0, g1, -0.02, 0.62, s - 0.06, s + 0.06, 48.5, 48.95)
        # --- porta da Traição: parede entre as torres, verga quase reta
        q0, q1 = G((22.35, -91.78), (23.94, -89.4))
        Lt = float(np.hypot(*(q1 - q0)))
        co.zona(faixa(q0, q1, 0.0, 0.6, -0.3, Lt + 0.3), [(None, 49.6)], mat_topo=0, nome="parapeito")
        ta, tb = 0.12, 2.32
        ut = unit(q1 - q0)
        us = np.linspace(ta, tb, 7)
        for u0, u1 in zip(us[:-1], us[1:]):
            h = lambda u: 42.55 - 0.2 * ((u - (ta + tb) / 2) / 1.1) ** 2
            ceu = lambda x, y, u0=u0, u1=u1: float(np.interp((np.array([x, y]) - q0) @ ut, [u0, u1], [h(u0), h(u1)]))
            vao_reto(co, q0, q1, -0.05, 0.45, u0, u1, 39.6, ceu)
        chao_t = 41.0
        for i in range(6):  # por dentro o chão é mais alto: seis degraus dentro da passagem
            vao_reto(co, q0, q1, 0.45 + (0 if i == 0 else 0.4 + 0.3 * i), 0.85 + 0.3 * (i + 1) if i < 5 else 6.0, ta, tb, 39.6 + (chao_t - 39.6) * i / 5, 43.4)
        # --- rasgos no parapeito do pano NE, entre merlões (012), e o encaixe do passadiço no topo do pano SO
        ln = self.linhas["muralha_nascente_norte"]
        for s in (2.65, 5.6):
            vao_reto(co, ln.p[0], ln.p[-1], -0.02, 0.62, s - 0.06, s + 0.06, 48.6, 48.95)
        for (nome, face, s) in T.MERLOES_VAO:
            if face is None:
                ln = self.linhas[nome]
                zt = float(np.interp(s, *np.array(T.PANOS[nome]["parapeito"], float).T))
                i = ln._i(s)
                s_ = s - ln.ac[i]
                vao_reto(co, ln.p[i], ln.p[i + 1], -0.02, 0.62, s_ - 0.115, s_ + 0.115, zt - 0.42, 60.0)
                co.zonas[-1] = (co.zonas[-1][0], (lambda bx, zt=zt: [(bx[0][0], zt - 0.42)]), None, None, "parapeito")
        p0, p1 = G((36.4, -85.9), (31.8, -82.9))
        up = unit(p1 - p0)
        co.zona(faixa(p0, p1, -0.62, 0.62, 4.4, 5.75), [(None, 48.05)], mat_topo=0, nome="encaixe")
        co.zona(faixa(p0, p1, -0.62, 0.62, 5.75, 6.05), [(None, 48.5)], mat_topo=6, nome="encaixe")
        self.passa = (p0, p1, up)
        # --- a que elemento pertence cada célula
        for a, b in (((15, -97.6), (24, -97.6)), ((35.9, -70.6), (41.5, -75.0)), ((53.4, -67.2), (56.6, -61.0)), ((53, -95.4), (60, -95.4))):
            co.cortar(*G(a, b))
        ms = {k: self.Malha() for k in (*T.PANOS, "alcacova")}
        alc = faixa(A, B, -0.05, 2.04, -0.6, s_x(29.75)).union(faixa(t0, t0 + et, -0.51, 0.51, -0.9, 7.0))
        lso, ls_ = LineString(G((35.9, -70.6), (41.5, -75.0))), LineString(G((53.4, -67.2), (56.6, -61.0)))
        lado = lambda l, p: np.cross([*(np.array(l.coords[1]) - l.coords[0]), 0], [*(np.array(p) - l.coords[0]), 0])[2] > 0

        def malha_de(p, nome):
            x, z = p[0], -p[1]
            if alc.contains(Point(p)):
                return ms["alcacova"]
            if x < 34 and z < -97.6:
                return ms["muralha_noroeste"]
            if x < 45 and lado(lso, p):
                return ms["muralha_sudoeste"]
            if not lado(ls_, p) and z > -72.5:
                return ms[nomeE]
            if z > -72.5:
                return ms["muralha_sul"]
            return ms[nomeE] if z > -95.4 else ms["muralha_nascente_norte"]

        # beiral: as lajes do adarve saem 0,15 m da face de dentro (033, 048, 066)
        fora_ls = LineString(cena([*T.FORA, T.FORA[0]]))

        def beiral(m, a, b, za, zb, nome, viz):
            if viz is not None and _alto(viz, a) > za - 0.35:
                return
            if nome in ("parapeito", "alcacova", "transversal", "encaixe"):
                return
            mid = (np.array(a) + b) / 2
            if fora_ls.distance(Point(mid)) < 0.7 or np.hypot(*(np.array(b) - a)) < 0.05:
                return
            t = unit(np.array(b) - a)
            n = -esq(t) * 0.15
            base = [(*a, za - 0.16), (*(a + n), za - 0.16), (*(b + n), zb - 0.16), (*b, zb - 0.16)]
            solido(m, base, [(x, y, z + 0.16) for x, y, z in base], 6)

        def _alto(viz, p):
            t_ = viz[1][-1][1]
            return float(t_(*p)) if callable(t_) else float(t_)
        self.co_panos = co
        self.cels = co.construir(malha_de, beiral)
        self.regiao = reg
        # --- merlões dos panos
        for nome, d in T.PANOS.items():
            ln, m = self.linhas[nome], ms[nome]
            par = np.array(d["parapeito"], float)
            for s, ponta in d["merloes"]:
                t = ln.tang(s)
                c = ln.ponto(s) + esq(t) * 0.3
                e = np.interp([s - d["larg"] / 2, s, s + d["larg"] / 2], par[:, 0], par[:, 1])
                cunhal = nome == "muralha_noroeste" and abs(s - 5.2) < 0.01
                z0 = float(e[1])
                if cunhal:  # o merlão do cunhal saliente do L serve os dois troços
                    c = cena((17.5, -98.9)) + unit(esq(ln.tang(1)) + esq(ln.tang(7))) * 0.55
                merlao(m, c, t, 0.8 if cunhal else d["larg"], z0, ponta, d["corpo"], prof=0.8 if cunhal else 0.58, vao=(nome, None, s) in T.MERLOES_VAO,
                       afunda=max(0.0, z0 - float(e.min())) + (0.02 if e.max() - e.min() > 0.02 else 0))
            self.conta[nome] = len(d["merloes"])
        merlao(ms["muralha_noroeste"], A + uA * s_x(28.8) + nA * 0.3, uA, 0.8, 50.8, 52.4, 0.95)
        merlao(ms["porta"] if "porta" in ms else ms[nomeE], g0 + unit(g1 - g0) * sp + esq(unit(g1 - g0)) * 0.3, unit(g1 - g0), 0.85, 49.05, 50.55, 0.85, vao=False)
        merlao(ms["muralha_sudoeste"], q0 + ut * Lt / 2 + esq(ut) * 0.3, ut, 0.85, 49.6, 51.1, 0.85)
        self.juntas(ms, reg)
        self.alcacova_dentro(ms["alcacova"], A, uA, nA, s_x)
        # hera no canto da torre NE com a alcáçova (036: c. 1 m de largo, y 45 a 54) e sobre as rochas do pé (036, 041)
        rng = np.random.default_rng(36)
        for z in np.linspace(45.0, 53.2, 9):
            f = (53.8 - z) / 8.8
            self.hera(ms["alcacova"], rng, A + uA * (0.25 + 0.2 * rng.random()), z, uA, -nA, rng.uniform(0.6, 1.5) * (0.2 + 0.4 * f), 0.6, int(70 + 120 * f * rng.uniform(0.5, 1.4)), 8)
        for x, z, r in ((38.6, -113.4, 0.9), (39.4, -112.6, 0.7), (37.0, -114.2, 0.8), (35.3, -116.3, 0.9), (34.4, -115.2, 0.6), (30.6, -108.8, 0.9), (28.9, -108.6, 0.8), (32.2, -109.6, 0.7), (42.6, -113.8, 0.6)):
            p = cena((x, z))
            zt = max([float(self.cota(*p))] + [q[2] for q in self.topos_penedos(x, z)])
            self.moita(ms["alcacova"], rng, (*p, zt - 0.05), r, int(480 * r), 8)
        for nome, m in ms.items():
            alcm = nome == "alcacova"
            if alcm:
                self.objeto(m, nome, nome, MATS_ALC + ["madeira_cinza", "ferro_grade"], "Muralhas", topo=55.0)
                continue
            ln, par = self.linhas[nome], np.array(T.PANOS[nome]["parapeito"], float)
            ls_x = ln.ls
            topo = lambda x, y, ls_x=ls_x, par=par: np.interp(shapely.line_locate_point(ls_x, shapely.points(x, y)), par[:, 0], par[:, 1])
            if nome == "muralha_sudoeste":  # a face de dentro, abaixo do lajeado, é de pedra miúda (058)
                for i, f in enumerate(m.f):
                    p = np.array([m.v[k] for k in f])
                    n = np.cross(p[1] - p[0], p[2] - p[0])
                    n = n / max(np.linalg.norm(n), 1e-9)
                    c = p.mean(0)
                    if m.m[i] == 0 and n[:2] @ esq(ln.tang(3)) > 0.6 and c[2] < 51 and ln.ls.distance(Point(c[:2])) > 1.2:
                        m.m[i] = len(MATS_PANO)
            self.objeto(m, nome, nome, MATS_PANO + ["pedra_miuda"], "Muralhas", topo=topo, linha=ln)
        self.gates = dict(principal=(g0, g1, sp), traicao=(q0, q1, ta, tb))
        self.MED["muralha_nascente"] = {"adarve_mediano": 248.3, "merloes": 14}
        self.MED["muralha_nascente_norte"] = {"adarve_mediano": 248.1, "merloes": 7}
        self.MED["muralha_noroeste"] = {"adarve": [248.15, 250.2], "merloes": [4, 1]}
        self.MED["muralha_sudoeste"] = {"adarve": [248.6, 251.0], "merloes": 9}
        self.MED["muralha_sul"] = {"adarve_mediano": 248.4, "adarve": [248.4, 251.0], "merloes": 12}
        self.MED["alcacova"] = {"topo": [255.0, 255.4], "vaos": 7, "chamine": 257.8, "espessura": [2.0, 0.85]}

    def topos_penedos(self, x, z):
        """(…, cota) do topo do bloco que está em (x, z), se houver (planos do topo em castelo_penedos.BLOCOS)."""
        from .castelo_penedos import BLOCOS
        out = []
        for d in BLOCOS.values():
            if Polygon(d["planta"]).buffer(-0.2).contains(Point(x, z)):
                zs = []
                for t in d["topo"]:
                    a, b, c = (np.array(q, float) for q in t)
                    n = np.cross(b - a, c - a)
                    zs.append(a[2] - (n[0] * (x - a[0]) + n[1] * (z - a[1])) / n[2])
                out.append((x, z, float(min(zs))))
        return out

    def juntas(self, ms, reg):
        """Juntas transversais das lajes do adarve (058): uma a cada 0,8 a 1,1 m, da base do parapeito ao beiral."""
        for nome, d in T.PANOS.items():
            ln = self.linhas[nome]
            s = 0.9
            while s < ln.ac[-1] - 0.6:
                t, p = ln.tang(s), ln.ponto(s)
                n = esq(t)
                corte = LineString([p + n * 0.62, p + n * 6]).intersection(reg)
                corte = min(getattr(corte, "geoms", [corte]), key=lambda q: q.distance(Point(p))) if not corte.is_empty else None
                if corte is not None and corte.length > 0.8:
                    q0, q1 = np.array(corte.coords[0]), np.array(corte.coords[-1])
                    if self._plano(q0) and self._plano(q1) and self._plano((q0 + q1) / 2):
                        w = t * 0.0175
                        z0, z1 = self.adarve(*q0) + 0.02, self.adarve(*q1) + 0.02
                        ms[nome].face([(*(q0 - w), z0), (*(q0 + w), z0), (*(q1 + w), z1), (*(q1 - w), z1)][::-1], 7, fixa=True)
                s += 0.8 + 0.3 * ((s * 7.31) % 1)

    def _plano(self, p):
        """O ponto está no lajeado corrente (fora de degraus, patamares, parapeitos e vãos)?"""
        P_ = Point(p)
        for c, interv, _m, _mt, nome in self.cels:
            if c.distance(P_) < 0.02 and nome != "topo" and nome != "":
                return False
        return True

    def alcacova_dentro(self, m, A, uA, nA, s_x):
        """Por dentro (080, 082, 085): chaminé com lareira aberta sobre mísulas, mísulas soltas, mainéis verticais,
        estrado de madeira no ressalto com guarda de cabos, e a seteira de baixo."""
        P = lambda s, d: A + uA * s + nA * d
        for x0, x1, y0, y1, tipo in T.VAOS_ALC:
            if tipo == "mainel":
                bloco(m, P(s_x((x0 + x1) / 2), 0.17), uA, 0.14, 0.2, y0, y1, 2)
        # seteira na alvenaria baixa: plano escuro recuado não se vê a 0,15 m; fica um rasgo com fundo em sombra
        s = s_x(31.2)
        q = P(s, 0) - nA * 0.004
        m.face([(*(q - uA * 0.075), 41.9), (*(q + uA * 0.075), 41.9), (*(q + uA * 0.075), 42.3), (*(q - uA * 0.075), 42.3)], 1, fixa=True)
        # chaminé: corpo de 1,5 m, da lareira (51,5) ao topo (57,8), com cornija a 56,2-56,6
        sc = s_x(39.85)
        d0, d1 = 0.45, 1.4
        dm = (0.85 + d1) / 2
        for sg in (-1, 1):  # ombreiras da lareira
            bloco(m, P(sc + sg * 0.63, dm - 0.02), uA, 0.24, d1 - 0.85 + 0.04, 51.45, 53.1, 0)
        bloco(m, P(sc, dm - 0.02), uA, 1.6, d1 - 0.85 + 0.14, 51.25, 51.45, 2)  # laje do lar
        q1 = P(sc, 0.856)
        m.face([(*(q1 - uA * 0.51), 51.45), (*(q1 + uA * 0.51), 51.45), (*(q1 + uA * 0.51), 53.1), (*(q1 - uA * 0.51), 53.1)][::-1], 1, fixa=True)
        bloco(m, P(sc, dm - 0.02), uA, 1.5, d1 - 0.85 + 0.04, 53.1, 54.9, 0)
        bloco(m, P(sc, (d0 + d1) / 2), uA, 1.4, d1 - d0, 54.9, 56.2, 0)
        bloco(m, P(sc, (d0 + d1) / 2), uA, 1.58, d1 - d0 + 0.18, 56.2, 56.38, 2)
        bloco(m, P(sc, (d0 + d1) / 2), uA, 1.68, d1 - d0 + 0.28, 56.38, 56.6, 2)
        bloco(m, P(sc, (d0 + d1) / 2), uA, 1.36, d1 - d0 - 0.04, 56.6, 57.62, 0)
        bloco(m, P(sc, (d0 + d1) / 2), uA, 1.48, d1 - d0 + 0.08, 57.62, 57.8, 3)
        for i in range(4):
            misula(m, P(sc - 0.6 + 0.4 * i, 0.85), uA, nA, 50.95, 51.25, larg=0.2, sai=0.5)
        for x in (38.6, 38.0, 37.4, 36.7):  # mísulas soltas, à esquerda da lareira (082)
            misula(m, P(s_x(x), 0.85), uA, nA, 51.0, 51.3, larg=0.24, sai=0.4)
        # estrado de madeira no ressalto (y 48,15) e guarda de cabos em prumos escuros
        for a_, b_ in ((s_x(43.4) + 0.35, s_x(30.75)),):
            bloco(m, P((a_ + b_) / 2, 1.42), uA, b_ - a_, 1.0, 48.17, 48.25, 9)
            from kit.arquitetura import guarda
            guarda(m, [(*P(s_x(41.0), 1.88), 48.2), (*P(b_ - 0.1, 1.88), 48.2)], 10, alt=1.0, passo=1.8, r=0.03, travessas=(), cabos=3)

    # ------------------------------------------------------------ portas, escadas, muro da torre S, passadiço
    def portas(self):
        # folhas da porta principal: arco quebrado, verde-azuladas, chapeadas, recuadas 0,42 m
        m = self.Malha()
        mats = ["pedra", "sombra", "cantaria_castelo", "porta_verde", "chapa_porta"]
        g0, g1, sp = self.gates["principal"]
        t = unit(g1 - g0)
        nf = -esq(t)
        c = g0 + t * sp
        w, nasc = 0.98, 44.4 - 1.9 * math.sin(math.pi / 3)
        arco = [(sg * (1.95 * math.cos(a) - 0.97), nasc + 1.95 * math.sin(a)) for sg, r in ((1, np.linspace(0, math.pi / 3, 8)), (-1, np.linspace(math.pi / 3, 0, 8)[1:])) for a in r]
        self.folhas(m, c - nf * 0.4, t, nf, [(-w, 41.6), (w, 41.6), *arco], 0.09, 3, chapas=(4, 0.32, 0.4))
        self.g["aduelas"](m, c, t, nf, 1.9, 41.6, nasc - 41.6, 2, quebrado=True, esp=0.12, saliencia=0.02)
        self.socalco(m)
        self.objeto(m, "Porta_Principal", "porta_principal", mats, "Portas")
        self.MED["porta_principal"] = {"soleira": 241.6, "vertice": 244.4, "largura": 1.9}
        # Traição: duas folhas verdes chapeadas em quadrícula, fechadas
        m = self.Malha()
        q0, q1, ta, tb = self.gates["traicao"]
        t = unit(q1 - q0)
        nf = -esq(t)
        c = q0 + t * (ta + tb) / 2
        us = np.linspace(1.12, -1.12, 9)
        self.folhas(m, c - nf * 0.32, t, nf, [(-1.12, 39.6), (1.12, 39.6), *[(u, 42.57 - 0.2 * (u / 1.1) ** 2) for u in us]], 0.1, 3, chapas=(4, 0.28, 0.33))
        # degraus: do patamar da soleira ao caminho, a alargar para fora das torres (017)
        rec = Polygon(cena([(22.6, -92.3), (24.2, -89.5), (19.7, -86.4), (18.6, -85.6), (15.4, -89.9), (17.6, -89.35)]))
        for tid in ("porta_traicao_n", "porta_traicao_s"):
            rec = rec.difference(Polygon(cena(T.TORRES[tid]["cantos"])).buffer(-0.05, join_style="mitre"))
        rec = max(getattr(rec, "geoms", [rec]), key=lambda q: q.area)
        N, passo = 10, 0.53
        rng = np.random.default_rng(17)
        Lq = float(np.hypot(*(q1 - q0)))
        for k in range(N):  # estreitos em cima (a largura da porta), a abrir em baixo; cada um de duas ou três pedras gastas
            d = 0.35 + passo * (k + 1)
            z = 39.5 - (39.5 - 37.4) * k / (N - 1)
            ab = max(0.0, (k - 3) / (N - 4)) ** 1.3
            s0, s1 = ta - 0.05 - 0.75 * ab + rng.uniform(-0.1, 0.1) * (k > 3), tb + 0.05 + 0.6 * ab + 0.3 * (k > 0) + rng.uniform(-0.12, 0.12) * (k > 3)
            cortes = np.sort(rng.uniform(0.25, 0.75, rng.integers(1, 3)))
            cortes = [0.0, *[c_ for i_, c_ in enumerate(cortes) if i_ == 0 or c_ - cortes[i_ - 1] > 0.2], 1.0]
            for u0, u1 in zip(cortes[:-1], cortes[1:]):
                av = rng.uniform(-0.07, 0.07)
                f = faixa(q0, q1, -d - av, 0.02, s0 + (s1 - s0) * u0 + 0.008, s0 + (s1 - s0) * u1 - 0.008).intersection(rec)
                if f.is_empty:
                    continue
                f = max(getattr(f, "geoms", [f]), key=lambda q: q.area)
                f = np.array(shapely.geometry.polygon.orient(f, 1.0).exterior.coords)[:-1]
                dz = rng.uniform(-0.03, 0.015)
                cai = rng.uniform(-0.012, 0.012)
                ut_ = (f - f.mean(0)) @ t
                solido(m, [(*p, z - 1.4) for p in f], [(*p, z + dz + cai * w_) for p, w_ in zip(f, ut_)], 2)
        self.objeto(m, "Porta_Traicao", "porta_traicao", mats, "Portas")
        self.MED["porta_traicao"] = {"soleira": 239.6, "topo": [242.35, 242.55], "largura": tb - ta, "degraus": N, "chao_frente": 237.4}

    def socalco(self, m):
        """Socalco da porta principal (011, 012, 013): fiadas recuadas de y 39,6 a 41,5 que ladeiam as torres e morrem nos
        panos, com o bordo irregular, um lanço estreito de degraus e dois ressaltos largos até à soleira."""
        B = cena([(55.7, -104.3), (57.6, -103.35), (58.9, -102.85), (60.6, -100.65), (62.3, -97.65), (63.0, -95.1), (63.4, -91.0), (62.3, -89.5), (62.0, -87.6), (61.6, -85.9)])
        U = cena([(55.5, -102.3), (56.8, -101.85), (58.75, -102.0), (60.55, -98.75), (61.25, -96.35), (61.9, -93.1), (62.7, -90.85), (61.35, -90.5), (61.25, -88.5), (61.1, -87.0)])
        rng = np.random.default_rng(12)
        LB, LU = Linha(B), Linha(U)
        fecho = cena([(58.5, -87.5), (57.0, -92.0), (55.0, -98.0), (53.8, -101.6)])
        topos = [40.1, 40.55, 41.0, 41.5]
        for k, z in enumerate(topos):  # miolo recuado e, à frente, as pedras da fiada, uma a uma, com bordo irregular
            f = k / (len(topos) - 1)
            ln = Linha([LB.ponto(r * LB.ac[-1] * 0.9999) * (1 - f) + LU.ponto(r * LU.ac[-1] * 0.9999) * f for r in np.linspace(0, 1, 26)])
            pol = Polygon([*ln.p, *fecho]).buffer(0)
            pol = max(getattr(pol, "geoms", [pol]), key=lambda q: q.area)
            miolo = pol.buffer(-0.35, join_style="mitre")
            miolo = max(getattr(miolo, "geoms", [miolo]), key=lambda q: q.area)
            q = np.array(shapely.geometry.polygon.orient(miolo.simplify(0.02), 1.0).exterior.coords)[:-1]
            solido(m, [(*p, 38.0) for p in q], [(*p, z - 0.02) for p in q], 0)
            s = 0.0
            while s < ln.ac[-1] - 0.3:
                c_ = min(rng.uniform(0.55, 1.15), ln.ac[-1] - s)
                p0, p1 = ln.ponto(s), ln.ponto(min(s + c_, ln.ac[-1] - 1e-6))
                t = unit(p1 - p0)
                n = esq(t) if esq(t) @ (np.mean(fecho, 0) - p0) > 0 else -esq(t)
                av, dz = rng.uniform(-0.12, 0.1), rng.uniform(-0.07, 0.03)
                s += c_
                if z + dz < float(self.cota(*((p0 + p1) / 2 + n * 0.2))) + 0.1:
                    continue  # aqui o socalco já morreu no terreno
                bloco(m, (p0 + p1) / 2 + n * (0.42 - av), t, float(np.hypot(*(p1 - p0))) - 0.015, 0.84, 38.0, z + dz, 0)
        # lanço estreito: 5 degraus de c. 1 m, da relva (39,3) ao segundo ressalto (40,5)
        a, b = cena([(61.0, -98.0), (63.45, -98.95)])
        u = unit(b - a)
        for i in range(5):
            s0 = 0.0
            s1 = 2.55 - 0.38 * i
            bloco(m, a + u * (s0 + s1) / 2, u, s1 - s0, 1.0 + 0.012 * i, 38.4, 39.55 + 0.24 * i, 2)
        # soleira
        g0, g1, sp = self.gates["principal"]
        t = unit(g1 - g0)
        bloco(m, g0 + t * sp - esq(t) * 0.25, t, 1.98, 0.62, 41.2, 41.6, 2)

    def muro_sul(self):
        """Muro grosso que prolonga para nascente a face S da torre S (018, 022, 024, 031): três patamares e uma testeira
        muito íngreme em dentes de uma fiada. As distâncias contam-se da torre."""
        a, b = cena([(61.98, -60.42), (67.3, -58.87)])  # face S, para nascente
        L = 6.2
        deg = [(0, 43.7), (1.5, 43.2), (3.1, 42.7), (4.3, 42.2), (4.6, 41.75), (4.95, 41.25), (5.2, 40.75), (5.36, 40.3), (5.5, 39.85), (5.62, 39.35),
               (5.73, 38.85), (5.83, 38.35), (5.92, 37.85), (6.0, 37.35), (6.08, 36.8), (L, None)]
        reg = faixa(a, b, 0.0, 2.8, 0.0, L).union(faixa(a, b, 0.35, 2.75, -0.35, 0.05))
        co = Corpo(reg, lambda x, y: self.chao_min(x, y) - 0.8, 43.7, 0, 0)
        for (s0, z), (s1, _) in zip(deg[1:-1], deg[2:]):
            co.zona(faixa(a, b, -0.1, 2.9, s0, s1 + (0.1 if s1 == L else 0)), [(None, z)])
        m = self.Malha()
        co.construir(lambda p, n: m)
        # pedras do capeamento, irregulares, nos patamares (018, 022)
        t = unit(b - a)
        rng = np.random.default_rng(18)
        s = 0.1
        while s < 4.2:
            c_ = min(rng.uniform(0.6, 1.0), 4.25 - s)
            z = [zz for ss, zz in deg[:-1] if ss <= s + c_ / 2][-1]
            lim = min([ss for ss, _ in deg if ss > s + 0.02])
            c_ = min(c_, lim - s)
            if c_ > 0.2:
                for d0, d1 in ((0.03, 0.03 + rng.uniform(1.1, 1.6)), (1.72, 2.77)):
                    bloco(m, a + t * (s + c_ / 2) + esq(t) * (d0 + d1) / 2, t, c_ - 0.03, d1 - d0 - 0.02, z - 0.05, z + rng.uniform(0.03, 0.1), 0)
            s += max(c_, 0.05)
        self.objeto(m, "Muro_Torre_Sul", "torre_sul", MATS_TORRE, "Torres")
        self.MED["muro_torre_sul"] = {"espessura": 2.8, "comprimento": L, "patamares": [243.7, 243.2, 242.7]}

    def madeira(self):
        """Passadiço e escadas do pátio, de madeira (061, 080, 082)."""
        m = self.Malha()
        # --- passadiço, à cota 48,2, das mísulas da torre ao topo do pano
        p0, p1, u = self.passa
        L = 5.5
        w = esq(u)
        q0 = p0 - u * 0.35  # encosta à soleira da porta
        fim = p1 + u * 0.18
        Lp = float(np.hypot(*(fim - q0)))
        n = int(Lp / 0.15)
        for i in range(n):  # tábuas
            bloco(m, q0 + u * (Lp * (i + 0.5) / n), u, Lp / n - 0.012, 1.2, 48.14, 48.2, 1)
        for sg in (-1, 1):
            bloco(m, (q0 + u * 0.4 + fim) / 2 + w * sg * 0.45, u, Lp - 0.4, 0.16, 47.86, 48.14, 1)
            lado = w * sg * 0.57
            bloco(m, (p0 + p1) / 2 + lado, u, L - 0.2, 0.09, 49.2, 49.25, 0)
            for s in np.arange(0.12, L - 0.1, 0.13):
                bloco(m, p0 + u * s + lado, u, 0.07, 0.035, 47.95, 49.2, 0)
        self.objeto(m, "Passadico", "passadico", ["madeira_ripas", "madeira_cinza"], "Torre_Menagem", uv=None)
        self.MED["passadico"] = {"comprimento": 5.5, "cota": 248.2, "largura": 1.2}
        # --- escadas do pátio: dois lanços a partir do mesmo patamar (54,2; -94,5; y 42,7)
        mp, m = self.Malha(), self.Malha()
        for nome, a, b, z0, z1, larg in (("sul", (55.0, -93.2), (57.3, -86.1), 42.95, 48.0, 1.15), ("norte", (54.05, -95.6), (49.55, -103.75), 43.0, 48.1, 1.2)):
            a, b = cena([a, b])
            t = unit(b - a)
            L = float(np.hypot(*(b - a)))
            nd = int(round((z1 - z0) / 0.18))
            patio = -esq(t) if nome == "sul" else esq(t)  # lado do pátio
            for i in range(nd):
                z = z0 + (z1 - z0) * (i + 1) / nd
                bloco(m, a + t * L * (i + 0.5) / nd + t * 0.01, t, L / nd + 0.03, larg, z - 0.06, z, 1)
            # muro de pedra por baixo, em degraus largos, que sai 0,3 m para fora da guarda (082)
            ns, fora = (13, 0.3) if nome == "norte" else (11, 0.2)
            for i in range(ns):
                z = z0 + (z1 - z0) * (i + 0.35) / ns
                p = a + t * L * (i + 0.5) / ns
                m0 = self.chao_min(*p, r=0.5) - 0.6
                bloco(mp, p + patio * (fora - 0.1) / 2, t, L / ns, larg + 0.1 + fora, m0, z - 0.18, 0)
            # guarda do lado do pátio (082): réguas altas e afastadas, inclinadas para fora e escada acima, com as pontas
            # desencontradas, e entre elas ripas estreitas e baixas
            alt, pas = (1.22, 0.235) if nome == "norte" else (1.0, 0.2)
            def ripa(s, w, esp, z0_, z1_, d_, cai):
                q = [(a + t * (s + i_ * w / 2) + patio * (larg / 2 + d_ + j_ * esp / 2)) for i_, j_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
                q = q if np.cross([*(q[1] - q[0]), 0], [*(q[2] - q[1]), 0])[2] > 0 else q[::-1]
                des = t * 0.10 * cai + patio * 0.16 * cai
                solido(m, [(*p, z0_) for p in q], [(*(p + des), z1_) for p in q], 0)
            for k, s in enumerate(np.arange(0.08, L, pas)):
                z = z0 + (z1 - z0) * s / L
                ripa(s, 0.105, 0.045, z - 0.12, z + alt - (0.0, 0.07, 0.15, 0.04)[k % 4], 0.03, 1.0)
                for e_ in (0.32, 0.55, 0.78):
                    if s + pas * e_ < L:
                        z_ = z0 + (z1 - z0) * (s + pas * e_) / L
                        ripa(s + pas * e_, 0.035, 0.02, z_ - 0.30, z_ + 0.30, 0.012, 0.25)
            for s in (0.1, L - 0.1):  # prumos das pontas
                bloco(m, a + t * s + patio * (larg / 2 - 0.05), t, 0.1, 0.1, z0 + (z1 - z0) * s / L - 0.05, z0 + (z1 - z0) * s / L + alt, 0)
        # patamar comum
        c = cena((54.2, -94.45))
        t = unit(cena((53.6, -95.5)) - cena((54.9, -93.2)))
        bloco(m, c, t, 1.9, 1.3, 42.78, 42.88, 1)
        bloco(mp, c, t, 1.85, 1.25, self.chao_min(*c) - 0.5, 42.78, 0)
        self.objeto(m, "Escadas_Patio", "porta_principal", ["madeira_ripas", "madeira_cinza"], "Portas", uv=None)
        # --- arranque de escada arruinado junto à torre NE (y 43,6 a 44,5), e o muro baixo arruinado do pátio
        a, b = cena([(41.45, -110.0), (45.6, -104.6)])
        t, L = unit(b - a), float(np.hypot(*(b - a)))
        ln = esq(t)
        ln = ln if ln @ (cena((40.0, -106.0)) - a) > 0 else -ln
        for i in range(6):
            s = L * (i + 0.5) / 6
            p = a + t * s + ln * 0.5
            bloco(mp, p, t, L / 6, 1.1, self.chao_min(*p) - 0.6, 43.6 + 0.9 * i / 5, 0)
        a, b = cena([(35.2, -100.6), (40.8, -102.8)])
        t, L = unit(b - a), float(np.hypot(*(b - a)))
        rng, s = np.random.default_rng(5), 0.0
        while s < L:
            c_ = rng.uniform(0.45, 0.95)
            p = a + t * (s + c_ / 2) + esq(t) * rng.uniform(-0.05, 0.05)
            z = float(self.cota(*p))
            bloco(mp, p, t, c_ - 0.02, rng.uniform(0.55, 0.7), z - 0.6, z + rng.uniform(0.25, 0.42), 0)
            s += c_
        self.objeto(mp, "Escadas_Adarve", "porta_principal", ["pedra_panos"], "Portas")
        self.MED["escadas_patio"] = {"sul_m": 7.6, "norte_m": 9.6, "cotas": [242.9, 248.1]}
        # --- guardas do adarve e estrado do pano SO (061)
        from kit.arquitetura import guarda
        mg, me = self.Malha(), self.Malha()
        def linha_guarda(pts, r=0.022):
            q = cena(pts)
            guarda(mg, [(*p, z) for p, z in zip(q, [self._cota_adarve(p) for p in q])], 0, alt=1.0, passo=1.6, r=r)
        linha_guarda([(33.1, -80.2), (31.6, -82.05)][::-1])
        linha_guarda([(48.5, -65.42), (51.8, -65.42), (53.0, -65.6)])
        linha_guarda([(58.33, -73.2), (58.33, -77.5), (58.33, -82.5)])
        linha_guarda([(46.6, -103.95), (42.0, -109.75)])
        self.objeto(mg, "Guardas_Adarve", "muralha_nascente", ["ferro_guarda"], "Muralhas", uv=None)
        a, b = cena([(24.3, -92.0), (31.0, -81.95)])
        t, L = unit(b - a), float(np.hypot(*(b - a)))
        k = int(L / 0.6)
        for i in range(k):
            bloco(me, a + t * L * (i + 0.5) / k, t, L / k - 0.015, 1.1, 48.87, 48.94, 0)
        for s in np.arange(0.1, L, 1.7):  # prumos escuros e cabos do lado do pátio
            pass
        g_ = [(*(a + esq(t) * 0.0 + esq(t) * 0.62), 48.85), (*(a + t * L + esq(t) * 0.62), 48.85)]
        guarda(me, g_, 1, alt=1.0, passo=1.7, r=0.028, travessas=(), cabos=3)
        self.objeto(me, "Estrado_Adarve_SO", "muralha_sudoeste", ["madeira_cinza", "ferro_grade"], "Muralhas", uv=None)

    def _cota_adarve(self, p):
        P_ = Point(p)
        for c, interv, _m, _mt, _n in self.cels:
            if c.distance(P_) < 1e-6:
                t_ = interv[-1][1]
                return float(t_(*p)) if callable(t_) else float(t_)
        return self.adarve(*p)


def aplanar_castelo(g):
    """Corrige o MDT onde a obra ou o chão medido o pedem: escada da Traição (o LiDAR vê a escada como rampa), passagens das
    duas portas e chão do arco da torre S. Corre antes do terreno."""
    MDT, LXS = g["MDT"], g["LXS"]
    X, Y = np.meshgrid(LXS, LXS)
    sel = (np.hypot(X - 40, Y - 88) < 45)
    xs, ys, z = X[sel], Y[sel], MDT[sel]
    q0, q1 = cena([(22.35, -91.78), (23.94, -89.4)])
    n = esq(unit(q1 - q0))
    d = (np.stack([xs, ys], 1) - q0) @ n
    rec = faixa(q0, q1, -6.2, 0.4, -0.25, 3.1)
    z = np.where(shapely.contains_xy(rec, xs, ys), np.minimum(z, 39.1 + 2.15 * np.clip(d / 5.3, -1, 0)), z)
    # por dentro das passagens, abaixo do chão da obra
    z = np.where(shapely.contains_xy(faixa(q0, q1, 0.0, 1.5, 0.0, 2.6), xs, ys), np.minimum(z, 39.4), z)
    g0, g1 = cena([(58.6, -94.34), (58.4, -96.46)])
    z = np.where(shapely.contains_xy(faixa(g0, g1, -2.5, 2.7, -0.2, 2.3), xs, ys), np.minimum(z, 41.3), z)
    a, b = cena([(55.3, -62.0), (62.0, -60.4)])
    z = np.where(shapely.contains_xy(faixa(a, b, -0.8, 2.6, 1.8, 5.5), xs, ys), np.minimum(z, 38.05), z)
    MDT[sel] = z


def materiais_castelo(g):
    castelo_pedra.materiais_pedra(g)
    material = g["material"]
    material("porta_verde", (0.20, 0.28, 0.25), 0.7)  # madeira das folhas, por baixo da chapa
    material("chapa_porta", (0.27, 0.40, 0.35), 0.6)  # chapa verde das portas (017, 012), no verde M10
    material("madeira_ripas", (0.84, 0.755, 0.61), 0.85)  # ripas claras das guardas, já acinzentadas (061, 082)
    material("madeira_cinza", (0.56, 0.53, 0.48), 0.85)  # tábuas cinzentas dos estrados (061)


def construir_castelo(g):
    materiais_castelo(g)
    c = Castelo(g)
    for tid in T.TORRES:
        c.torre(tid)
    c.panos()
    c.portas()
    c.muro_sul()
    c.madeira()
    g["MEDIDAS"]["merloes_castelo"] = c.conta
    return c
