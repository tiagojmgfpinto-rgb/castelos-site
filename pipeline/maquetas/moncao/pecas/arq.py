"""Ferramentas das peças de arquitetura de Monção (guaritas, portas, igrejas, ponte da EN202).

Tudo se faz com sólidos fechados: cada peça sai com as normais para fora (acertadas pelo sinal do volume), o seu
material pelo nome e a UV em metros. O construir.py chama ligar(globals()) depois de criar os MATS e a RAIZ_OB.

Referencial de uma fachada (Plano): s ao longo da parede, positivo para a ESQUERDA de quem olha de fora
(o mesmo sentido do Quadro do construir.py), z altitude, d para fora da parede.
"""
import math

import bpy
import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.geometry.polygon import orient


# materiais de cantaria: tom próprio por pedra; SOLTAS: também o pedaço da textura muda de pedra para pedra
CANTARIA = ("porta_aduela", "porta_cunhal", "porta_cornija", "porta_armas", "salva_bloco", "salva_cornija", "guarita_", "cunhal", "igreja_", "coruchel")
SOLTAS = {"porta_aduela", "porta_cunhal", "porta_cornija", "porta_armas", "salva_bloco", "salva_cornija", "guarita_moldura", "guarita_cupula", "guarita_misula", "cunhal",
          "igreja_cunhal", "igreja_cornija", "igreja_portal", "coruchel_pedra"}


class _Contexto:
    pass


K = _Contexto()


def ligar(g):
    """Recebe os nomes do construir.py (MATS, RAIZ_OB, uv_mundo, imagem, normais…)."""
    K.__dict__.update(g)


# ---------------------------------------------------------------- materiais


def material(nome, cor, rug=0.9, img=None, nrm=None, metros=1.0, forca=0.6, metal=0.0, alfa=False):
    """Material com textura partilhada (quase branca) vezes a cor: no glTF sai como baseColorFactor, por isso
    dez pedras diferentes gastam uma só imagem. metros = largura da textura; a UV das peças está em metros."""
    mt = bpy.data.materials.new(nome)
    mt.use_nodes = True
    nt = mt.node_tree
    b = nt.nodes["Principled BSDF"]
    lin = [c ** 2.2 for c in cor]
    b.inputs["Base Color"].default_value = (*lin, 1)
    b.inputs["Roughness"].default_value = rug
    b.inputs["Metallic"].default_value = metal
    if img is not None or nrm is not None:
        uv = nt.nodes.new("ShaderNodeUVMap")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (1 / metros, 1 / metros, 1)
        nt.links.new(uv.outputs["UV"], mp.inputs["Vector"])
    if img is not None:
        ti = nt.nodes.new("ShaderNodeTexImage")
        ti.image = img
        nt.links.new(mp.outputs["Vector"], ti.inputs["Vector"])
        mx = nt.nodes.new("ShaderNodeMix")
        mx.data_type, mx.blend_type = "RGBA", "MULTIPLY"
        mx.inputs["Factor"].default_value = 1.0
        nt.links.new(ti.outputs["Color"], mx.inputs[6])
        mx.inputs[7].default_value = (*lin, 1)
        nt.links.new(mx.outputs[2], b.inputs["Base Color"])
        if alfa:
            nt.links.new(ti.outputs["Alpha"], b.inputs["Alpha"])
            mt.surface_render_method = "BLENDED"
    if nrm is not None:
        nrm.colorspace_settings.name = "Non-Color"
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = nrm
        nt.links.new(mp.outputs["Vector"], tn.inputs["Vector"])
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = forca
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
    K.MATS[nome] = mt
    return mt


def materiais():
    """Materiais das peças, um por elemento; as imagens de pedra são as de pecas/pedra.py."""
    from . import pedra as pd
    apa, h_apa = pd.imagem_de("aparelho", 1024)     # igrejas: fiadas de 0,28 a 0,42 m, tom a mudar de pedra para pedra
    gua, h_gua = pd.imagem_de("guarita", 1024)      # guaritas e frontispício: 0,38 a 0,48 m, com líquen
    gra, h_gra = pd.imagem_de("bloco", 1024)         # peças cortadas uma a uma (aduelas, cornijas, cunhais)
    laj, h_laj = pd.imagem_de("lajes", 1024)       # patamares e degraus
    im = lambda nome, t: K.imagem(nome, t[::-1])
    I = {"apa": im("aparelho", apa), "gua": im("aparelho_guarita", gua), "grao": im("grao_granito", gra),
         "n_apa": im("aparelho_normal", K.normais(h_apa[::-1], 5.0)[::-1]), "n_gua": im("aparelho_guarita_normal", K.normais(h_gua[::-1], 5.0)[::-1]),
         "n_grao": im("grao_granito_normal", K.normais(h_gra[::-1], 4.0)[::-1])}
    pedra = lambda nome, cor, rug=0.9: material(nome, cor, rug, I["grao"], I["n_grao"], 2.0, 0.5)
    # guaritas (M04)
    material("guarita_pedra", (0.97, 0.92, 0.85), 0.92, I["gua"], I["n_gua"], 4.0, 0.45)
    pedra("guarita_moldura", (0.90, 0.85, 0.78))
    pedra("guarita_cupula", (0.78, 0.74, 0.67), 0.95)
    pedra("guarita_misula", (0.90, 0.84, 0.75))
    pedra("cunhal", (0.84, 0.79, 0.70))
    # portas (M03)
    pedra("porta_aduela", (0.88, 0.80, 0.70))
    pedra("porta_cunhal", (0.86, 0.79, 0.69))
    pedra("porta_cornija", (0.82, 0.77, 0.69))
    pedra("porta_armas", (0.80, 0.76, 0.70))
    pedra("junta", (0.40, 0.36, 0.32), 1.0)
    material("tunel_pedra", (0.74, 0.68, 0.60), 0.95, I["gua"], I["n_gua"], 4.0, 0.8)
    material("lajeado_porta", (0.80, 0.76, 0.69), 0.95, im("lajes_patamar", laj), im("lajes_patamar_normal", K.normais(h_laj[::-1], 5.0)[::-1]), 4.0, 0.7)
    esc_ = pd.escorrido()
    ime = bpy.data.images.new("escorrido", esc_.shape[1], esc_.shape[0], alpha=True)
    ime.pixels.foreach_set(esc_[::-1].astype(np.float32).ravel())
    ime.pack()
    material("escorrido", (1, 1, 1), 0.95, ime, None, 1.0, alfa=True)
    # igrejas (M08, M09)
    material("matriz_aparelho", (0.93, 0.845, 0.705), 0.92, I["apa"], I["n_apa"], 5.0, 0.7)
    pedra("igreja_cunhal", (0.88, 0.80, 0.665))
    pedra("igreja_cornija", (0.83, 0.755, 0.63))
    pedra("igreja_portal", (0.88, 0.80, 0.675))
    telha = [bpy.data.images.get("telha"), bpy.data.images.get("telha_normal")]
    if telha[0] is None:  # prova rápida, sem os materiais do construir.py
        tx, h_tx = K.textura_foto("roof_09", n=512, metros=2.0, cor=(0.50, 0.50, 0.50), metros_foto=2.0, saturacao=0.3, variacao=0.06)
        telha = [K.imagem("telha", np.clip(tx * np.array([1.40, 0.80, 0.56]), 0, 1)), K.imagem("telha_normal", K.normais(h_tx, 2.0))]
    material("telha_canal", (1.0, 1.0, 1.0), 0.8, telha[0], telha[1], 2.0, 0.7)
    pedra("coruchel_pedra", (0.55, 0.52, 0.47), 0.95)
    material("reboco", (0.96, 0.95, 0.92), 0.93)
    # a frente norte da Misericórdia só apanha luz rasante: um pouco de luz própria faz de claridade da praça (M08, foto 82)
    mt = material("reboco_sombra", (0.98, 0.965, 0.93), 0.93)
    b = mt.node_tree.nodes["Principled BSDF"]
    b.inputs["Emission Color"].default_value = (0.21, 0.20, 0.18, 1)
    b.inputs["Emission Strength"].default_value = 1.0
    material("vao_sombra", (0.10, 0.095, 0.09), 1.0)
    material("madeira_porta", (0.085, 0.165, 0.13), 0.65)
    material("madeira_verde", (0.11, 0.25, 0.18), 0.65)
    material("madeira_gradeamento", (0.42, 0.30, 0.20), 0.85)
    material("ferro_forjado", (0.13, 0.135, 0.14), 0.55, metal=0.3)
    material("vidro_claro", (0.62, 0.68, 0.72), 0.2)
    material("vidro_escuro", (0.20, 0.24, 0.28), 0.2)
    material("caixilho", (0.93, 0.92, 0.89), 0.6)
    material("bronze_sino", (0.27, 0.29, 0.26), 0.55, metal=0.2)
    material("cabecalho_sino", (0.36, 0.60, 0.54), 0.7)
    material("mostrador_escuro", (0.13, 0.17, 0.20), 0.4)
    material("ferro_cruz", (0.30, 0.28, 0.25), 0.8)
    material("mostrador", (0.93, 0.91, 0.84), 0.5)
    material("imagem_nicho", (0.86, 0.80, 0.70), 0.8)
    material("aco_ponte", (0.40, 0.42, 0.44), 0.5, metal=0.3)
    material("placa_metal", (0.60, 0.61, 0.62), 0.35, metal=0.5)
    material("painel", (0.72, 0.52, 0.42), 0.7)


# ---------------------------------------------------------------- referenciais


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


class Plano:
    """Fachada: origem no plano da parede (x, y), normal para fora. bt = recuo da face por metro acima de zb (talude)."""

    def __init__(self, origem, normal, bt=0.0, zb=0.0):
        self.o = np.asarray(origem, float)[:2]
        self.n = unit(np.asarray(normal, float)[:2])
        self.t = np.array([self.n[1], -self.n[0]])
        self.bt, self.zb = bt, zb

    def p(self, s, z, d):
        q = self.o + self.t * s + self.n * (d - self.bt * (z - self.zb))
        return (float(q[0]), float(q[1]), float(z))

    # (u, v, w) → mundo, para extr() e varrer(): no plano da fachada, em planta e em corte
    def face(self, s, z, d):
        return self.p(s, z, d)

    def planta(self, s, d, z):
        return self.p(s, z, d)

    def corte(self, d, z, s):
        return self.p(s, z, d)

    def local(self, xy):
        q = np.asarray(xy, float)[:2] - self.o
        return float(q @ self.t), float(q @ self.n)

    def sub(self, s, d, ang=0.0):
        """Outra fachada com a origem em (s, d) desta, rodada ang graus (positivo: vira para +s)."""
        a = math.radians(ang)
        return Plano(self.p(s, 0, d + self.bt * -self.zb), self.n * math.cos(a) + self.t * math.sin(a))


# ---------------------------------------------------------------- polígonos (s, z)


def ret(s0, s1, z0, z1):
    return box(min(s0, s1), min(z0, z1), max(s0, s1), max(z0, z1))


def circ(s, z, r, k=24, a0=0.0):
    return Polygon([(s + r * math.cos(a0 + 2 * math.pi * i / k), z + r * math.sin(a0 + 2 * math.pi * i / k)) for i in range(k)])


def arco(s, z0, zn, r, k=16):
    """Vão de arco pleno: ombreiras de z0 a zn (nascença) e meia volta de raio r."""
    return Polygon([(s - r, z0), (s + r, z0)] + [(s + r * math.cos(math.pi * i / k), zn + r * math.sin(math.pi * i / k)) for i in range(k + 1)])


def segmento(s, z0, w, flecha, k=12):
    """Pontos de um arco abatido (verga curva) de (s+w, z0) a (s−w, z0), com a flecha dada."""
    R = (w * w + flecha * flecha) / (2 * flecha)
    a = math.asin(w / R)
    return [(s + R * math.sin(a - 2 * a * i / k), z0 + flecha - R + R * math.cos(a - 2 * a * i / k)) for i in range(k + 1)]


# ---------------------------------------------------------------- acumulador


class Peca:
    """Acumula sólidos com o material pelo nome."""

    def __init__(self):
        self.v, self.f, self.m, self.l = [], [], [], []
        self.ini = []  # primeira face de cada sólido
        self.uv = {}  # UV própria de algumas faces (telhados): índice da face → [(u, v)…]

    def escorridos(self, P, s0, s1, z, h, d, u0=0.0):
        """Escorridos escuros da água na face d do plano P, da cornija (cota z) para baixo h metros."""
        self.folha([P.p(s0, z - h, d), P.p(s1, z - h, d), P.p(s1, z, d), P.p(s0, z, d)], "escorrido", (*P.n, 0))
        cs = [(np.array(self.v[j])[:2] - P.p(0, 0, d)[:2]) @ P.t for j in self.f[-1]]
        self.uv[len(self.f) - 1] = [(u0 + s / 4.0, 1.0 if abs(self.v[j][2] - z) < 1e-6 else 0.0) for s, j in zip(cs, self.f[-1])]

    def solido(self, vs, fs, mats, liso=False):
        """Junta um sólido fechado; vira-o se o volume sair negativo. mats: um nome, ou um por face."""
        V = np.asarray(vs, float)
        c = V.mean(0)
        vol = 0.0
        for f in fs:
            a = V[f[0]] - c
            for i in range(1, len(f) - 1):
                vol += a @ np.cross(V[f[i]] - c, V[f[i + 1]] - c)
        b = len(self.v)
        self.v.extend(map(tuple, V.tolist()))
        self.ini.append(len(self.f))
        for i, f in enumerate(fs):
            f = list(f) if vol >= 0 else list(f)[::-1]
            self.f.append([b + j for j in f])
            self.m.append(mats if isinstance(mats, str) else mats[i])
            self.l.append(liso if isinstance(liso, bool) else liso[i])

    def folha(self, pts, mat, fora):
        """Face solta (vidro, fundo), virada para o vetor fora."""
        P = np.asarray(pts, float)
        n = sum((np.cross(P[i] - P[0], P[i + 1] - P[0]) for i in range(1, len(P) - 1)), np.zeros(3))
        if n @ np.asarray(fora, float) < 0:
            P = P[::-1]
        b = len(self.v)
        self.v.extend(map(tuple, P.tolist()))
        self.f.append(list(range(b, b + len(P))))
        self.m.append(mat)
        self.l.append(False)

    def extr(self, f3, poli, w0, w1, mat, lado=None, tras=None):
        """Extrude um polígono (shapely, com ou sem buracos, ou lista de pontos) de w0 a w1 pelo mapa f3(u, v, w).
        mat = tampa em w1; lado = faces laterais e dos buracos; tras = tampa em w0."""
        lado, tras = lado or mat, tras or mat
        if isinstance(poli, (list, tuple, np.ndarray)):
            poli = Polygon(poli)
        if not poli.is_valid:
            poli = poli.buffer(0)
        for g in getattr(poli, "geoms", [poli]):
            if g.geom_type != "Polygon" or g.area < 1e-5:
                continue
            g = orient(g)
            aneis = [list(g.exterior.coords)[:-1]] + [list(r.coords)[:-1] for r in g.interiors]
            pts = [q for a in aneis for q in a]
            n = len(pts)
            vs = [f3(u, v, w0) for u, v in pts] + [f3(u, v, w1) for u, v in pts]
            if g.interiors:
                ix = {(round(u, 6), round(v, 6)): i for i, (u, v) in enumerate(pts)}
                tri = [[ix[(round(u, 6), round(v, 6))] for u, v in list(orient(t).exterior.coords)[:-1]]
                       for t in shapely.constrained_delaunay_triangles(g).geoms]
            else:
                tri = [list(range(n))]
            fs = [[i + n for i in t] for t in tri] + [t[::-1] for t in tri]
            ms = [mat] * len(tri) + [tras] * len(tri)
            b = 0
            for a in aneis:
                k = len(a)
                for i in range(k):
                    j = (i + 1) % k
                    fs.append([b + i, b + j, b + j + n, b + i + n])
                    ms.append(lado)
                b += k
            self.solido(vs, fs, ms)

    def caixa(self, P, s0, s1, z0, z1, d0, d1, mat):
        self.extr(P.face, ret(s0, s1, z0, z1), d0, d1, mat)

    def varrer(self, f3, cam, perfil, mat, fechado=False, liso=False):
        """Moldura: passa o perfil [(o, w)…] (fechado) ao longo do caminho [(u, v)…], com os cantos em meia-esquadria.
        o mede-se para a esquerda do sentido do caminho; w vai pela terceira coordenada de f3."""
        C = np.asarray(cam, float)
        n = len(C)
        seg = np.array([unit(C[(i + 1) % n] - C[i]) for i in range(n if fechado else n - 1)])
        nor = np.stack([-seg[:, 1], seg[:, 0]], 1)
        off = []
        for i in range(n):
            if fechado:
                a, b = nor[i - 1], nor[i]
            else:
                a, b = nor[max(i - 1, 0)], nor[min(i, n - 2)]
            m = a + b
            off.append(m / max(1 + a @ b, 0.25))
        k = len(perfil)
        vs = [f3(*(C[i] + off[i] * o), w) for i in range(n) for o, w in perfil]
        fs = []
        for i in range(n if fechado else n - 1):
            j = (i + 1) % n
            for q in range(k):
                r = (q + 1) % k
                fs.append([i * k + q, j * k + q, j * k + r, i * k + r])
        if not fechado:
            fs += [list(range(k))[::-1], [(n - 1) * k + q for q in range(k)]]
        self.solido(vs, fs, mat, liso)

    def torno(self, c, perfil, mat, k=16, liso=True, a0=0.0, quebra=30.0, eixo=None):
        """Sólido de revolução com k lados: c = (x, y, z), perfil [(raio, altura)…] de baixo para cima. liso só dentro de
        cada troço do perfil sem quinas (acima de quebra graus parte-se a aresta). eixo: três vetores (x, y, z)
        do sólido, para os rodar; por omissão, vertical."""
        ex, ey, ez = eixo if eixo is not None else (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0]))
        c = np.asarray(c, float)
        pf = [tuple(q) for q in perfil]
        if pf[0][0] > 1e-4:
            pf = [(0.0, pf[0][1])] + pf
        if pf[-1][0] > 1e-4:
            pf = pf + [(0.0, pf[-1][1])]
        ang = [math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) for a, b in zip(pf[:-1], pf[1:])]
        cs = [(math.cos(a0 + 2 * math.pi * j / k), math.sin(a0 + 2 * math.pi * j / k)) for j in range(k)]
        vs, fs, ls = [], [], []

        def anel(r, h):
            b = len(vs)
            if r < 1e-4:
                vs.append(c + ez * h)
                return [b] * k
            vs.extend(c + (ex * x + ey * y) * r + ez * h for x, y in cs)
            return list(range(b, b + k))

        cima = None
        for i, (a, b) in enumerate(zip(pf[:-1], pf[1:])):
            dif = abs((ang[i] - ang[i - 1] + 180) % 360 - 180) if i else 999
            A = cima if (liso and i and dif < quebra) else anel(*a)
            B = anel(*b)
            for j in range(k):
                q = (j + 1) % k
                f = [A[j], A[q], B[q], B[j]]
                f = [x for n_, x in enumerate(f) if x != f[n_ - 1]]
                if len(f) >= 3:
                    fs.append(f)
                    ls.append(liso and abs(b[1] - a[1]) > 1e-4)
            cima = B
        self.solido(vs, fs, mat, ls)

    def bola(self, c, r, mat, k=14, achata=1.0):
        m = k // 2
        self.torno(c, [(r * math.sin(math.pi * i / m) if 0 < i < m else 0.0, -r * achata * math.cos(math.pi * i / m)) for i in range(m + 1)],
                   mat, k, quebra=60)

    def barra(self, a, b, lado, mat, lado2=None):
        """Barra de secção retangular entre dois pontos do espaço."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        e = unit(b - a)
        u = np.cross(e, (0, 0, 1.0))
        u = np.array([1.0, 0, 0]) if np.linalg.norm(u) < 1e-3 else unit(u)
        v = np.cross(e, u)
        h, g = lado / 2, (lado2 or lado) / 2
        q = [(-h, -g), (h, -g), (h, g), (-h, g)]
        vs = [p + u * x + v * y for p in (a, b) for x, y in q]
        self.solido(vs, [[3, 2, 1, 0], [4, 5, 6, 7]] + [[i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4] for i in range(4)], mat)

    # ------------------------------------------------ telhados

    def agua(self, a, b, c, d, esp=0.12, mat="telha_canal"):
        """Água de telhado: a–b o beirado, c por cima de b e d por cima de a (ou c = d, em bico). Laje fechada com a
        espessura para baixo; a UV segue o beirado e a pendente, para as telhas caírem sempre a direito."""
        A = [np.asarray(q, float) for q in (a, b, c, d)]
        if np.linalg.norm(A[2] - A[3]) < 1e-4:
            A = A[:3]
        n = np.cross(A[1] - A[0], A[2] - A[0])
        n = unit(n if n[2] > 0 else -n)
        eu = unit(A[1] - A[0])
        ev = np.cross(n, eu)
        k = len(A)
        b0 = len(self.f)
        self.solido([*A, *(q - n * esp for q in A)], [list(range(k)), [k + i for i in range(k)][::-1]] + [[i, k + i, k + (i + 1) % k, (i + 1) % k] for i in range(k)], mat)
        for fi in (b0, b0 + 1):
            self.uv[fi] = [((np.array(self.v[j]) - A[0]) @ eu, (np.array(self.v[j]) - A[0]) @ ev) for j in self.f[fi]]

    def beirado(self, a, b, fora, mat="telha_canal", passo=0.25, r=0.085, comp=0.3):
        """Pontas das telhas de canudo ao longo do beirado a–b (x, y, z), viradas para fora (vetor x, y, z)."""
        a, b, f = np.asarray(a, float), np.asarray(b, float), unit(fora)
        L = np.linalg.norm(b - a)
        e = (b - a) / L
        up = np.cross(e, f)
        up = up if up[2] > 0 else -up
        n = int(L / passo)
        arc = [(math.cos(math.pi * i / 6) * r, math.sin(math.pi * i / 6) * r) for i in range(7)]
        for i in range(n):
            c = a + e * (i + 0.5) * L / n
            g = lambda u, v, w: c + e * u + up * v + f * w
            self.extr(g, arc, -comp, 0.04, mat)

    # ------------------------------------------------ peças de cantaria

    def aduelas(self, P, s, zn, r0, r1, d0, d1, n, mat, a0=0.0, a1=math.pi, junta=0.012, fundo=True, sub=2):
        """Aduelas separadas, com a junta escura a 1,5 cm de fundo (nunca uma fresta para o vazio)."""
        for i in range(n):
            t0, t1 = a0 + (a1 - a0) * i / n, a0 + (a1 - a0) * (i + 1) / n
            j0, j1 = junta / 2 / r0, junta / 2 / r1
            dentro = [(s + r0 * math.cos(t), zn + r0 * math.sin(t)) for t in np.linspace(t0 + j0, t1 - j0, sub + 1)]
            fora = [(s + r1 * math.cos(t), zn + r1 * math.sin(t)) for t in np.linspace(t0 + j1, t1 - j1, sub + 1)]
            self.extr(P.face, dentro + fora[::-1], d0, d1, mat)
        if fundo:
            k = n * sub
            ts = [a0 + (a1 - a0) * i / k for i in range(k + 1)]
            self.extr(P.face, [(s + (r0 + 0.015) * math.cos(t), zn + (r0 + 0.015) * math.sin(t)) for t in ts]
                      + [(s + (r1 - 0.015) * math.cos(t), zn + (r1 - 0.015) * math.sin(t)) for t in ts[::-1]], d0 + 0.01, d1 - 0.015, "junta")

    def fiadas(self, P, s0, s1, z0, z1, d0, d1, mat, fiada=0.4, dentes=None, junta=0.012):
        """Pilha de silhares. dentes = (extra0, extra1): as fiadas ímpares entram mais extra0 para s0 e extra1 para s1
        (cunhal em dente de serra)."""
        s0, s1 = sorted((s0, s1))
        n = max(1, round((z1 - z0) / fiada))
        h = (z1 - z0) / n
        e0, e1 = dentes or (0, 0)
        for i in range(n):
            a, b = (s0 - e0, s1 + e1) if i % 2 else (s0, s1)
            self.extr(P.face, ret(a, b, z0 + i * h + junta / 2, z0 + (i + 1) * h - junta / 2), d0, d1, mat)
        self.extr(P.face, ret(s0 + 0.015, s1 - 0.015, z0 + 0.01, z1 - 0.01), d0 + 0.01, d1 - 0.015, "junta")

    def cornija(self, P, cam, perfil, mat):
        """Cornija em planta: cam [(s, d)…] com o lado de fora à ESQUERDA do sentido; perfil [(saliência, z)…]."""
        self.varrer(P.planta, cam, perfil, mat)

    # ------------------------------------------------ objeto

    def _pedra_a_pedra(self, me):
        """Cada peça de cantaria é uma pedra: tem o seu tom e o seu pedaço da textura; por baixo dos ressaltos escurece."""
        nf = len(self.f)
        qual = np.searchsorted(np.array(self.ini + [nf + 1]), np.arange(nf), side="right") - 1
        qual = np.maximum(qual, 0)
        r = np.random.default_rng(len(self.f) + 7)
        N = int(qual.max()) + 1
        eh = np.array([any(m.startswith(x) for x in CANTARIA) for m in self.m])
        tom = np.exp(r.normal(-0.03, 0.10, N))[:, None] * np.column_stack([1 + r.normal(0, 0.025, N), np.ones(N), 1 + r.normal(0, 0.035, N)])
        nz = np.empty(nf * 3)
        me.polygons.foreach_get("normal", nz)
        nz = nz.reshape(-1, 3)[:, 2]
        c = np.where(eh[:, None], tom[qual] * np.where(nz < -0.3, 0.72, np.where(nz > 0.6, 0.90, 1.0))[:, None], 1.0)
        lt = np.array([len(f) for f in self.f])
        ca = me.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
        ca.data.foreach_set("color", np.column_stack([np.clip(np.repeat(c, lt, 0), 0, 1), np.ones(lt.sum())]).astype(np.float32).ravel())
        me.color_attributes.active_color = ca
        uv = np.empty(lt.sum() * 2)
        lay = me.uv_layers.active.data
        lay.foreach_get("uv", uv)
        solto = np.array([m in SOLTAS for m in self.m])
        uv = uv.reshape(-1, 2) + np.repeat(np.where(solto[:, None], r.uniform(0, 2, (N, 2))[qual], 0.0), lt, 0)
        lay.foreach_set("uv", uv.astype(np.float32).ravel())

    def objeto(self, nome, elemento, pai):
        nomes = sorted(set(self.m))
        me = bpy.data.meshes.new(nome)
        me.from_pydata(self.v, [], self.f)
        for n in nomes:
            me.materials.append(K.MATS[n])
        ix = {n: i for i, n in enumerate(nomes)}
        me.polygons.foreach_set("material_index", [ix[n] for n in self.m])
        me.polygons.foreach_set("use_smooth", self.l)
        me.update()
        ob = bpy.data.objects.new(nome, me)
        bpy.context.scene.collection.objects.link(ob)
        ob["elemento"] = elemento
        ob.parent = pai
        K.uv_mundo(ob, 1.0)
        self._pedra_a_pedra(me)
        dados = me.uv_layers.active.data
        for i, uvs in self.uv.items():
            for li, q in zip(me.polygons[i].loop_indices, uvs):
                dados[li].uv = q
        return ob
