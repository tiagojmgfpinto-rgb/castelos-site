"""Chão do parque de Guimarães 1.0 (G27, M12, L13): classes nítidas sem ortofoto e relva verde.

- Dentro do parque tudo o que não é caminho, laje ou rocha é relva (fotografias 001, 005, 010, 011, 028, 094, 100). Os
  caminhos de saibro e as lajes seguem parque_dados.py; as ruas de empedrado e de asfalto, os passeios e os lancis ficam
  como foram afinados com o Tiago.
- Uma só triangulação para todas as classes (kit.chao.malhas_adaptativas): partilham os vértices das fronteiras e não
  abrem frestas. Ao pé dos muros de suporte o degrau fica todo debaixo do muro (cota de cada lado).
- A relva é uma textura fina de 6 m; as variações largas, o desgaste junto aos caminhos e a terra debaixo das copas densas
  vão na cor por vértice. Nada vem da ortofoto: não há sombras impressas."""
import math

import bpy
import numpy as np
import shapely
import shapely.ops
from scipy import ndimage as ndi

from kit import chao, chao_blender, solo
from kit.geometria import normais
from kit.materiais import MATS, material
from kit.texturas import fbm, imagem

from . import parque_dados as D
from . import parque_igreja

RELVA = (0.375, 0.525, 0.170)      # albedo afinado na vitrina para a M12 (#688241)
TERRA = (0.56, 0.47, 0.36)         # terra à vista no desgaste
GANHO = 2.3                        # a imagem vai mais clara e a cor por vértice traz a cor certa (≤ 1)


def pol(p):
    return shapely.make_valid(shapely.Polygon(D.cena(p)))


def curva(p, n=3):
    co = D.cena(p)
    for _ in range(n):
        q = [co[0]]
        for a, b in zip(co[:-1], co[1:]):
            q += [0.75 * a + 0.25 * b, 0.25 * a + 0.75 * b]
        co = np.array(q + [co[-1]])
    return shapely.LineString(co)


def _natural(g, amp=0.16, escala=2.2):
    """Bordo tremido (± amp m): um caminho de saibro não tem bordos de régua."""
    out = []
    for p in shapely.get_parts(g):
        if p.geom_type != "Polygon" or p.area < 1.0:
            continue
        aneis = []
        for r in (p.exterior, *p.interiors):
            c = shapely.get_coordinates(shapely.segmentize(r, 0.7))[:-1]
            c = c + amp * 2 * np.column_stack([fbm(c[:, 0], c[:, 1], escala, 401) - 0.5, fbm(c[:, 0], c[:, 1], escala, 402) - 0.5])
            aneis.append(c)
        out.append(shapely.make_valid(shapely.Polygon(aneis[0], [a for a in aneis[1:] if len(a) > 3])))
    return shapely.union_all(out)


def linhas_muros():
    """{nome: linha na cena} dos muros de suporte."""
    return {k: shapely.LineString(D.cena(v)) for k, v in D.MUROS.items()}


def frente_recinto():
    """Lado da praça da exedra: polígono à frente da linha a meio da espessura do muro."""
    f = shapely.LineString(D.cena(D.FACE_EXEDRA))
    meio = np.array(f.parallel_offset(0.25, "left", join_style="mitre").coords)
    if np.linalg.norm(meio[0] - D.cena(D.FACE_EXEDRA[0])) > np.linalg.norm(meio[-1] - D.cena(D.FACE_EXEDRA[0])):
        meio = meio[::-1]
    # a frente continua ao longo do muro da rampa, para um lado, e do muro da rua, para o outro
    fora = D.cena([*D.MUROS["rampa"][1:], (-48, 45), (-90, 45), (-92, 0), (-78.6, 0), *D.MUROS["rua"][-2:-1]])
    return shapely.make_valid(shapely.Polygon(np.vstack([meio, fora]))), shapely.LineString(meio)


def terreiro():
    """Terreiro da estátua: círculo dos degraus unido às pontas dos dois braços, só à frente do muro."""
    c = shapely.Point(D.cena(D.CENTRO_DEGRAUS)).buffer(D.R0_DEGRAUS, 48)
    pts = shapely.MultiPoint(D.cena([D.FACE_EXEDRA[2], D.FACE_EXEDRA[3], D.FACE_EXEDRA[6], D.FACE_EXEDRA[7]]))
    return c.union(pts).convex_hull


def classes_parque(cl, penedos):
    """Refaz as classes dentro do parque; fora dele só a erva e a terra soltas passam a relva."""
    dominio = shapely.union_all(list(cl.values()))
    old = {k: v for k, v in cl.items()}
    vazio = shapely.Polygon()
    # caminhos: os traçados novos e, a nascente e a sul, os que já estavam certos sobre a ortofoto
    novos = shapely.union_all([curva(p).buffer(w / 2, cap_style="round", quad_segs=6) for p, w in D.CAMINHOS.values()] + [pol(p) for p in D.LARGOS.values()])
    refeito = shapely.Polygon(D.cena([(-79, -135), (62, -135), (62, -86), (81, -86), (81, -46), (62, -46), (58, 30), (44, 72), (24, 116), (-60, 116), (-79, 60)]))
    velhos = old.get("saibro", vazio).difference(refeito).difference(shapely.union_all([pol(p) for p in D.SEM_CAMINHO]))
    velhos = velhos.buffer(-0.6).buffer(0.9).buffer(-0.3)
    dentro = pol(D.CASTELO_DENTRO).difference(pol(D.RELVA_PATIO))
    saibro = _natural(novos.union(velhos).buffer(0.8, quad_segs=6).buffer(-0.8, quad_segs=6)).union(dentro)
    praca = pol(D.PRACA)
    lajes_novas = shapely.union_all([pol(D.LAJE_PACO_S), pol(D.LARGO_SO)])
    rocha = _natural(pol(D.ROCHA_S), 0.35, 3.0).union(penedos)   # e o chão debaixo dos penedos do castelo
    asfalto = old.get("asfalto", vazio).union(pol(D.PATIO_CARROS))
    # empedrado do adro antigo: dentro da praça passa a quadros de cubos com faixas de lajes (098); o resto do adro que caía
    # sobre o parque volta a relva
    calcada = old.get("calcada", vazio)
    adro_velho = calcada.intersection(shapely.Polygon(D.cena([(-84.9, 10), (-20, 10), (-20, 70), (-84.9, 70)])))
    muro_rua = shapely.Polygon(D.cena([(-78.6, 17), (-78.6, -45), (-50, -45), (-50, 17)]))
    calcada = calcada.difference(adro_velho).difference(muro_rua)
    # a poente da praça, debaixo dos plátanos, o piso continua até à relva (ortofoto)
    sob_platanos = adro_velho.intersection(shapely.Polygon(D.cena([(-84.9, 34), (-76, 36), (-76, 60), (-84.9, 60)])))
    calcada = calcada.union(sob_platanos)
    # passeio ao pé do muro da rua (ortofoto: faixa clara entre a rua e o muro)
    eixo_rua = [(q[0] - 0.28, q[1]) for q in D.MUROS["rua"] if q[1] > -36]   # acaba debaixo do muro, do lado baixo do degrau
    passeio = dominio.difference(old.get("asfalto", vazio)).difference(calcada).intersection(shapely.make_valid(shapely.Polygon(D.cena([*eixo_rua, (-78.4, 17.0), (-85.5, 19.5), (-84, -34)]))))
    ordem = [("praca", praca), ("rocha", rocha), ("lajeado", old.get("lajeado", vazio).difference(parque_igreja.corpo().buffer(9)).union(lajes_novas).union(passeio).union(parque_igreja.planta_adro().buffer(-0.25))), ("calcada", calcada),
             ("saibro", saibro), ("asfalto", asfalto)]
    out, feito = {}, vazio
    for n, g in ordem:
        g = shapely.make_valid(g).intersection(dominio).difference(feito)
        g = shapely.union_all([p for p in shapely.get_parts(g) if p.geom_type == "Polygon" and p.area > 0.5] or [vazio])
        out[n] = g
        feito = feito.union(g)
    out["relva"] = dominio.difference(feito)
    return {k: v for k, v in out.items() if not v.is_empty}


def textura_praca(n=1024, painel=(2.55, 2.05), banda=0.48):
    """Praça e rampa do Paço (098, 108): quadros de cubos de granito de 11 cm entre faixas de lajes de 0,48 m, com erva miúda
    nas juntas. A imagem cobre dois quadros em cada sentido. Média 1. Devolve (cor, altura, metros u, metros v)."""
    r = np.random.default_rng(98)
    U, V = 2 * (painel[0] + banda), 2 * (painel[1] + banda)
    x, y = np.meshgrid((np.arange(n) + 0.5) / n * U, (np.arange(n) + 0.5) / n * V)
    pu, pv = painel[0] + banda, painel[1] + banda
    iu, iv = np.floor(x / pu).astype(int), np.floor(y / pv).astype(int)
    fx, fy = x - iu * pu, y - iv * pv
    em_u, em_v = fx >= painel[0], fy >= painel[1]                 # faixa ao alto; faixa ao baixo
    laje = em_u | em_v
    # lajes: compridas de 0,75 a 1,1 m ao longo da faixa
    lu = np.where(em_u, fy + 0.31 * iu, fx + 0.27 * iv)
    comp = np.where(em_u, pv / 3, pu / 3)
    k = np.floor(lu / comp).astype(int)
    d_l = np.minimum(np.minimum(lu - k * comp, (k + 1) * comp - lu), np.where(em_u, np.minimum(fx - painel[0], pu - fx), np.minimum(fy - painel[1], pv - fy)))
    id_l = (iu * 131 + iv * 17 + k * 7 + em_u * 991) % 509
    # cubos em fiadas desencontradas
    a = 0.112
    fila = np.floor(fy / a).astype(int)
    des = r.random(4096)
    cx = fx / a + des[(fila * 53 + iu * 7 + iv * 311) % 4096]
    col = np.floor(cx).astype(int)
    gx, gy = cx - col, fy / a - fila
    d_c = np.minimum(np.minimum(gx, 1 - gx), np.minimum(gy, 1 - gy)) * a
    id_c = (fila * 7919 + col * 104729 + iu * 1299709 + iv * 15485863) % 4096
    d_c = np.minimum(d_c, np.minimum(np.minimum(fx, painel[0] - fx), np.minimum(fy, painel[1] - fy)).clip(0) + 0.004)
    tl, tc = r.normal(1.10, 0.05, 509)[id_l], r.normal(0.97, 0.10, 4096)[id_c]
    g = chao_blender.pfbm(n, 10, 98, 4)
    t = np.where(laje, tl, tc) * (0.93 + 0.14 * g) * (0.96 + 0.08 * r.random((n, n)))
    jun = np.where(laje, d_l < 0.008, d_c < 0.010)
    t3 = np.repeat(t[..., None], 3, 2) * np.array([1.0, 0.985, 0.95])
    erva = jun & ~laje & (chao_blender.pfbm(n, 9, 97, 3) > 0.52)
    t3 = np.where(jun[..., None], np.array([0.58, 0.56, 0.50]), t3)
    t3 = np.where(erva[..., None], np.array([0.46, 0.52, 0.32]), t3)
    alt = np.where(laje, np.clip(d_l / 0.012, 0, 1) * 0.9, np.sqrt(np.clip(d_c / 0.035, 0, 1)) * 0.85) * (0.95 + 0.1 * g)
    return t3 / t3.reshape(-1, 3).mean(0), alt, U, V


METROS_RELVA = 5.0


def textura_relva(n=1536, semente=28):
    """Relva de parque aparada (011, 013, 028): folhas de 2 a 6 cm em três verdes e alguma palha, com tufos de 8 a 20 cm só
    insinuados. Sem manchas largas (repetir-se-iam). Devolve a imagem sRGB, com a média de RELVA × GANHO, e a altura."""
    r = np.random.default_rng(semente)
    m = n / METROS_RELVA
    tufo = 0.6 * chao_blender.pfbm(n, 26, semente, 3) + 0.4 * chao_blender.pfbm(n, 60, semente + 1, 2)
    tufo = (tufo - tufo.mean()) / tufo.std()
    gy = np.roll(tufo, 3, 0) - np.roll(tufo, -3, 0)
    sombra = np.clip(1 + 0.05 * tufo + 0.16 * gy / (3 * gy.std()), 0.80, 1.2)
    verdes = np.array([[0.36, 0.52, 0.17], [0.45, 0.60, 0.21], [0.30, 0.45, 0.16], [0.62, 0.64, 0.33]])
    t = np.tile(np.array([0.27, 0.34, 0.14]), (n, n, 1)) * (0.9 + 0.2 * r.random((n, n)))[..., None]
    alt = 0.15 * np.ones((n, n))
    for c, (num, comp) in enumerate(((n * n // 11, (0.018, 0.045)), (n * n // 16, (0.025, 0.065)))):
        idf, al = solo._tracos(n, num, (comp[0] * m, comp[1] * m), math.pi / 2, 0.95, r)
        tem = idf >= 0
        qual = r.choice(4, num, p=(0.42, 0.28, 0.20, 0.10))[np.maximum(idf, 0)]
        tom = r.lognormal(0, 0.13, num)[np.maximum(idf, 0)] * (0.72 + 0.45 * al)
        t = np.where(tem[..., None], verdes[qual] * tom[..., None], t)
        alt = np.where(tem, 0.35 + 0.25 * c + 0.3 * al, alt)
    t = np.clip(t * sombra[..., None], 0, 1) ** 2.2
    cor = np.array(RELVA) ** 2.2 * GANHO
    t = t / t.reshape(-1, 3).mean(0) * cor
    for _ in range(4):
        t = np.clip(t, 0, 1)
        t = t * (cor / t.reshape(-1, 3).mean(0))
    return np.clip(t, 0, 1) ** (1 / 2.2), alt * 0.6 + 0.03 * tufo


def materiais(cor_praca=(0.60, 0.585, 0.55)):
    t, a, U, V = textura_praca()
    MATS["chao_praca"] = material("chao_praca", (1, 1, 1), 0.93, imagem("chao_praca", np.clip(t * np.array(cor_praca), 0, 1)), vcor=True,
                                  normal=imagem("chao_praca_n", normais(a, 3.0)), forca=0.7)
    img, he = textura_relva()
    mt = material("chao_solo", (1, 1, 1), 0.97, imagem("chao_solo", img), vcor=True, normal=imagem("chao_solo_n", normais(he, 5.0)), forca=0.8)
    mt["metros"] = METROS_RELVA
    return U, V


class Relevo:
    """Cota do chão da cena: grelha de 50 cm com o degrau de cada muro de suporte debaixo do muro."""

    def __init__(self, xs, Z):
        self.xs, self.Z = xs, Z
        self.muros = [g for g in linhas_muros().values()]
        self.frente, self.meio = frente_recinto()
        self.piso = terreiro().buffer(1.9)
        self.todos = shapely.union_all([self.meio, *(shapely.LineString(D.cena(D.MUROS[n])) for n in ("rua", "rampa"))])

    def grelha(self, x, y):
        return chao._bilinear(self.xs, self.Z, x, y)

    def __call__(self, x, y):
        x, y = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(y, float))
        z = self.grelha(x, y)
        P = shapely.points(x, y)
        L = 1.4
        for g in self.muros:
            perto = np.nonzero(shapely.dwithin(P, g, L))[0]
            if not len(perto):
                continue
            s = shapely.line_locate_point(g, P[perto])
            q = shapely.get_coordinates(shapely.line_interpolate_point(g, s))
            p = np.column_stack([x[perto], y[perto]])
            t = shapely.get_coordinates(shapely.line_interpolate_point(g, np.minimum(s + 0.3, g.length))) - shapely.get_coordinates(
                shapely.line_interpolate_point(g, np.maximum(s - 0.3, 0)))
            t /= np.maximum(np.linalg.norm(t, axis=1), 1e-9)[:, None]
            n = np.column_stack([-t[:, 1], t[:, 0]])
            lado = np.where(((p - q) * n).sum(1) >= 0, 1.0, -1.0)[:, None]
            pos = q + n * lado * L
            z[perto] = self.grelha(pos[:, 0], pos[:, 1])
        # recinto da estátua: à frente do muro a cota da praça, atrás a do parque
        d = shapely.distance(P, self.meio)
        f = shapely.contains_xy(self.frente, x, y)
        z = np.where(f & shapely.contains_xy(self.piso, x, y), D.Z_PRACA, z)
        w = np.clip((3.2 - d) / 1.8, 0, 1)
        z = np.where(~f & (d < 3.2), D.Z_PARQUE * w + z * (1 - w), z)
        # nas pontas da exedra, onde ela encontra os muros da rampa e da rua: a cota lê-se fora do degrau, do lado de cada ponto
        pontas = shapely.MultiPoint([self.meio.coords[0], self.meio.coords[-1]])
        k = np.nonzero(shapely.dwithin(P, pontas, 5.0) & (shapely.distance(P, self.todos) < 1.7) & ~(f & shapely.contains_xy(self.piso, x, y)))[0]
        if len(k):
            q = shapely.get_coordinates(shapely.line_interpolate_point(self.todos, shapely.line_locate_point(self.todos, P[k]))) if self.todos.geom_type == "LineString" else \
                np.array([shapely.get_coordinates(shapely.ops.nearest_points(self.todos, p)[0])[0] for p in P[k]])
            v = np.column_stack([x[k], y[k]]) - q
            v /= np.maximum(np.linalg.norm(v, axis=1), 1e-6)[:, None]
            lidas = np.stack([self.grelha(*(q + v * r).T) for r in (1.7, 2.1, 2.5)])
            z[k] = np.where(f[k], np.minimum(lidas.min(0), D.Z_PRACA + 0.9), np.maximum(lidas.max(0), D.Z_PARQUE - 0.25))
        return z


def _pontos(classes, relevo, raio):
    """Pontos a mais da triangulação: grelha tremida de 2 m na relva, margens dos caminhos e os dois lados dos muros."""
    r = np.random.default_rng(12)
    g = np.arange(-raio, raio, 2.1)
    X, Y = np.meshgrid(g, g)
    P = [np.column_stack([X.ravel(), Y.ravel()]) + r.uniform(-0.55, 0.55, (X.size, 2))]
    for d in (0.45, 1.1):
        for a in shapely.get_parts(shapely.boundary(classes["saibro"].buffer(d))):
            P.append(shapely.get_coordinates(shapely.segmentize(a, 1.1)))
    for g_ in relevo.muros + [relevo.meio]:
        for d in (0.18, 0.05, 1.4):
            for lado in (d, -d):
                o = shapely.offset_curve(g_, lado, join_style="mitre")
                P.append(shapely.get_coordinates(shapely.segmentize(o, 0.6 if d > 1 else 0.35)))
    P = np.vstack(P)
    return P[np.hypot(P[:, 0], P[:, 1]) < raio - 0.4]


def densidade_copas(veg, passo):
    """Fração de copa num raio de 4 m (0 a 1), na grelha do LiDAR."""
    return ndi.gaussian_filter(veg.astype(np.float32), 4.0 / passo)


def pintar_relva(ob, classes, copas, lxs):
    """Cor por vértice da relva: variação larga e suave, desgaste de terra na margem dos caminhos e debaixo das copas densas."""
    me = ob.data
    V = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", V)
    V = V.reshape(-1, 3).astype(float)
    x, y = V[:, 0], V[:, 1]
    tom = 0.90 + 0.20 * fbm(x, y, 34.0, 5) + 0.10 * (fbm(x, y, 5.0, 6) - 0.5)
    seco = np.clip((fbm(x, y, 19.0, 7) - 0.50) / 0.30, 0, 1) * 0.22              # relva um pouco mais amarela, em transições largas
    cor = tom[:, None] * (1 + seco[:, None] * np.array([0.32, 0.05, 0.0]))
    d = shapely.distance(classes["saibro"], shapely.points(x, y))
    larg = 0.35 + 1.1 * fbm(x, y, 4.0, 8) ** 2
    w = np.clip(1 - d / larg, 0, 1) * 0.55
    p = lxs[1] - lxs[0]
    c = copas[np.clip(np.round((y - lxs[0]) / p).astype(int), 0, len(lxs) - 1), np.clip(np.round((x - lxs[0]) / p).astype(int), 0, len(lxs) - 1)]
    w2 = np.clip((c - 0.55) / 0.35, 0, 1) * np.clip((fbm(x, y, 9.0, 9) - 0.30) / 0.50, 0, 1) * 0.20
    w = np.maximum(w, w2)[:, None]
    rel = (np.array(TERRA) / np.array(RELVA)) ** 2.2
    cor = np.clip(cor * (1 - w) + rel * w, 0, GANHO) / GANHO
    ca = me.color_attributes["Col"]
    ca.data.foreach_set("color", np.column_stack([cor, np.ones(len(V))]).astype(np.float32).ravel())


def uv_praca(ob, U, V_):
    """Quadros alinhados com a rampa (eixo da porta do Paço, 23,7° com o norte)."""
    me = ob.data
    co, lv = np.empty(len(me.vertices) * 3), np.empty(len(me.loops), int)
    me.vertices.foreach_get("co", co), me.loops.foreach_get("vertex_index", lv)
    p = co.reshape(-1, 3)[lv]
    a = math.radians(-23.72)
    u = np.column_stack([(p[:, 0] * math.cos(a) + p[:, 1] * math.sin(a)) / U, (-p[:, 0] * math.sin(a) + p[:, 1] * math.cos(a)) / V_])
    me.uv_layers[0].data.foreach_set("uv", u.astype(np.float32).ravel())


def limpar_relevo(xs, Z, classes):
    """Tira à relva as covas e os montinhos de 1 a 4 m que o LiDAR deixa debaixo das árvores (a NNO da alcáçova e a nascente
    do caminho C). Junto aos muros, à rocha, às ruas e aos edifícios o relevo fica como foi medido."""
    p = xs[1] - xs[0]
    n = int(round(5.0 / p)) | 1
    disco = np.hypot(*np.mgrid[-(n // 2):n // 2 + 1, -(n // 2):n // 2 + 1]) <= n / 2
    S = ndi.gaussian_filter(ndi.grey_opening(ndi.grey_closing(Z, footprint=disco), footprint=disco), 1.8 / p)
    fixo = shapely.union_all([*linhas_muros().values(), terreiro().buffer(2), parque_igreja.corpo().buffer(1), pol(D.CASTELO_DENTRO).buffer(5),
                              *(g for k, g in classes.items() if k not in ("relva", "saibro"))])
    X, Y = np.meshgrid(xs, xs)
    w = np.clip((shapely.distance(fixo, shapely.points(X, Y)) - 1.6) / 3.0, 0, 1)
    w = w * w * (3 - 2 * w)
    return Z * (1 - w) + S * w


def construir(classes, MDT, lxs, veg, raio, grupo, paleta):
    """Devolve (classes, objetos, relevo). `classes` já traz a rocha dos penedos do castelo."""
    dentro = np.abs(lxs) <= raio + 2.0
    xs, Z = lxs[dentro], MDT[np.ix_(dentro, dentro)].astype(float)
    Z = ndi.gaussian_filter(Z, 0.6)
    Z = limpar_relevo(xs, Z, classes)
    Z = chao.aplanar(xs, Z, [classes.get(n) for n in ("asfalto", "calcada", "lajeado", "saibro", "praca")], sigma=1.2)
    relevo = Relevo(xs, Z)
    U, V_ = materiais()
    pecas = chao.malhas_adaptativas(classes, xs, xs, Z, chao.disco(raio), tol=0.05, nivel_max=3, segmento=1.0, pontos_extra=_pontos(classes, relevo, raio))
    for n, (V, F) in pecas.items():
        V[:, 2] = relevo(V[:, 0], V[:, 1])
    pal = {**paleta, "praca": {"cor": (0.6, 0.585, 0.55), "metros": U}}
    obs = chao_blender.objetos(pecas, pai=grupo, paleta=pal)
    me = obs["relva"].data
    me.materials.clear()
    me.materials.append(MATS["chao_solo"])
    lv = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", lv)
    me.uv_layers[0].data.foreach_set("uv", (pecas["relva"][0][lv, :2] / METROS_RELVA).astype(np.float32).ravel())
    pintar_relva(obs["relva"], classes, densidade_copas(veg, lxs[1] - lxs[0]), lxs)
    uv_praca(obs["praca"], U, V_)
    return pecas, obs, relevo


def solo_bvh(pecas):
    """Função z(x, y): a cota da malha do chão tal como ficou (não a da grelha)."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    Vs, Fs, n = [], [], 0
    for V, F in pecas.values():
        Vs.append(V), Fs.append(F + n)
        n += len(V)
    b = BVHTree.FromPolygons(np.vstack(Vs).tolist(), np.vstack(Fs).tolist())

    def z(x, y):
        h = b.ray_cast(Vector((float(x), float(y), 500.0)), Vector((0, 0, -1)))
        return h[0].z if h[0] is not None else None
    return z


def anel_da_borda(pecas, raio):
    """Vértices do chão na borda redonda, por ângulo: a saia da base cola a eles e não abre fresta."""
    lim = shapely.boundary(chao.disco(raio))
    P = np.vstack([V for V, _ in pecas.values()])
    P = P[np.hypot(P[:, 0], P[:, 1]) > raio - 0.2]
    P = P[shapely.distance(lim, shapely.points(P[:, 0], P[:, 1])) < 0.004]
    _, i = np.unique(np.round(P[:, :2] * 500).astype(np.int64), axis=0, return_index=True)
    P = P[i]
    return P[np.argsort(np.arctan2(P[:, 1], P[:, 0]))]


def aplanar_recinto(MDT, lxs):
    """Acerta o relevo do recinto da estátua (praça à frente do muro, parque atrás) na própria grelha do LiDAR."""
    i, j = np.nonzero(np.hypot(*(np.stack(np.meshgrid(lxs, lxs), -1) - D.cena(D.EIXO)).transpose(2, 0, 1)) < 20)
    r = Relevo(lxs, MDT.astype(float))
    r.muros = []
    MDT[i, j] = r(lxs[j], lxs[i])
