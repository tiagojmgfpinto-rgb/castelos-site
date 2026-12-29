"""Estátua de D. Afonso Henriques e o seu recinto (G26, L03, L08, L09), pelas medidas de medidas-paco.md §7.

Pedestal em meio cilindro de 0,70 m com corpo reto para trás, soco semicircular, letras de bronze soltas no tambor, escudetes,
coroa sobre plinto, placas inclinadas e placas nos braços; muro em exedra com nicho; cinco degraus em arco para a praça."""
import math

import bpy
import numpy as np
import shapely
from shapely import affinity

from kit.chao_blender import pfbm
from kit.geometria import normais
from kit.materiais import MATS, material
from kit.silhares import textura_silhares
from kit.texturas import fbm, imagem

from . import parque_dados as D
from . import parque_rei as rei
from .parque_malha import Malha, Quadro, lisas, ret, unit

E = D.cena(D.EIXO)
FR = np.array([math.sin(D.AZ_RECINTO), math.cos(D.AZ_RECINTO)])     # para onde olha o recinto (SO)
DI = np.array([-FR[1], FR[0]])                                      # direita de quem olha para a estátua (sudeste)
AZ_FIGURA = math.radians(203.0)
Z0 = 24.0                                                           # topo do pedestal (224,0)
R = 0.70
FIADA = 0.39                                                        # juntas do tambor a 221,85; 222,24; 222,63; 223,03; 223,45


def loc(s, f):
    """Ponto da cena a s para a direita de quem olha e f para a frente do eixo do pedestal."""
    return E + DI * s + FR * f


def planta(pts):
    return shapely.Polygon([loc(*p) for p in pts])


def materiais():
    pal = [((1.0, 1.0, 1.0), 0.62), ((1.03, 0.99, 0.94), 0.2), ((0.95, 0.96, 0.98), 0.12), ((0.90, 0.88, 0.86), 0.06)]
    t, a = textura_silhares(n=1024, metros=8 * FIADA, fiadas_fixas=[FIADA], comp=(0.65, 1.15), cor=(0.645, 0.64, 0.57), desvio=0.05, paleta=pal, junta_m=0.006, gasto_m=0.005,
                            junta_cor=(0.34, 0.32, 0.28), liquen=0.04, liquen_cor=(0.34, 0.33, 0.30), oxido=0.05, escorrencias=0.35, semente=145)
    MATS["pedra_estatua"] = material("pedra_estatua", (1, 1, 1), 0.9, imagem("pedra_estatua", t), normal=imagem("pedra_estatua_n", normais(a, 2.2)), forca=0.5)
    # o muro é da mesma pedra, mais escura e manchada (145, 129, 133)
    t, a = textura_silhares(n=1024, metros=8 * FIADA, fiadas_fixas=[FIADA], comp=(0.7, 1.4), cor=(0.555, 0.54, 0.485), desvio=0.09, paleta=pal, junta_m=0.007, gasto_m=0.006,
                            junta_cor=(0.26, 0.24, 0.21), liquen=0.10, liquen_cor=(0.30, 0.28, 0.27), oxido=0.06, escorrencias=0.75, semente=133)
    MATS["pedra_exedra"] = material("pedra_exedra", (1, 1, 1), 0.92, imagem("pedra_exedra", t), normal=imagem("pedra_exedra_n", normais(a, 2.4)), forca=0.6)
    t, a = textura_silhares(n=1024, metros=4.8, fiada=(0.55, 0.65), comp=(0.7, 1.3), cor=(0.63, 0.615, 0.57), desvio=0.05, paleta=pal, junta_m=0.008, gasto_m=0.012,
                            junta_cor=(0.36, 0.36, 0.30), liquen=0.05, liquen_cor=(0.34, 0.33, 0.30), oxido=0.02, semente=146)
    MATS["laje_recinto"] = material("laje_recinto", (1, 1, 1), 0.92, imagem("laje_recinto", t), normal=imagem("laje_recinto_n", normais(a, 3.0)), forca=0.6)
    r = np.random.default_rng(5)
    g = 0.94 + 0.10 * pfbm(512, 6, 91, 5) + 0.10 * (r.random((512, 512)) - 0.5)
    MATS["granito_liso"] = material("granito_liso", (1, 1, 1), 0.9, imagem("granito_liso", np.clip(g[..., None] * np.array([0.68, 0.655, 0.595]), 0, 1)))
    MATS["granito_bloco"] = material("granito_bloco", (1, 1, 1), 0.9, imagem("granito_bloco", np.clip(g[..., None] * np.array([0.56, 0.535, 0.48]), 0, 1)))
    material("bronze_figura", (1, 1, 1), 0.52, None, vcor=True)
    material("bronze_rei", (0.445, 0.535, 0.505), 0.52)
    ec = escamas()
    MATS["bronze_malha"] = material("bronze_malha", (1, 1, 1), 0.5, imagem("bronze_malha", ec[0]), vcor=True, normal=imagem("bronze_malha_n", normais(ec[1], 5.0)), forca=1.0)
    material("placa_bronze", (0.30, 0.32, 0.33), 0.55)
    for n in ("bronze_rei", "bronze_figura", "bronze_malha", "placa_bronze"):
        MATS[n].node_tree.nodes["Principled BSDF"].inputs["Metallic"].default_value = 0.2


def escamas(n=512, k=8):
    """Cota de escamas redondas em fiadas desencontradas, com aro mais claro (132, 139): 8 x 10 escamas por 0,40 m."""
    v, u = np.mgrid[0:n, 0:n] / n
    kv = 10
    alt, cor = np.zeros((n, n)), np.zeros((n, n))
    r = np.random.default_rng(8)
    tom = r.normal(1, 0.07, (kv, k))
    for fila in range(kv - 1, -2, -1):               # as de cima tapam as de baixo
        for desl in (0,):
            cu = (u * k + 0.5 * (fila % 2)) % 1 - 0.5
            iu = np.floor(u * k + 0.5 * (fila % 2)).astype(int) % k
            for volta in (0, 1):
                vv = (1 - v) * kv - fila - volta * kv     # 0 no topo da escama, cresce para baixo
                d = np.hypot(cu / 0.52, np.maximum(vv - 0.70, 0) / 0.62)
                m = (vv > -0.05) & (vv < 1.35) & (d < 1)
                a = 0.35 + 0.45 * np.clip(vv / 1.3, 0, 1) + 0.20 * np.exp(-((d - 0.86) / 0.08) ** 2)
                alt = np.where(m, a, alt)
                cor = np.where(m, tom[fila % kv][iu] * (0.80 + 0.12 * np.clip(vv, 0, 1) + 0.26 * np.exp(-((d - 0.84) / 0.10) ** 2)) * np.where(d > 0.94, 0.62, 1), cor)
    cor = cor / cor.mean()
    return np.clip(cor[..., None] * np.array([0.445, 0.535, 0.50]), 0, 1), alt


def _letras(m, linhas, larg, altura, z_topo, raio, mat):
    """Letras de bronze soltas (136), dobradas sobre o tambor, 12 mm de saliência."""
    n = len(linhas)
    passo = altura / n
    for i, txt in enumerate(linhas):
        cu = bpy.data.curves.new("txt", "FONT")
        cu.body, cu.size, cu.resolution_u, cu.align_x = txt, 1.0, 1, "CENTER"
        cu.font = bpy.data.fonts.load("/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf", check_existing=True)
        ob = bpy.data.objects.new("txt", cu)
        bpy.context.scene.collection.objects.link(ob)
        dg = bpy.context.evaluated_depsgraph_get()
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
        V = np.array([v.co for v in me.vertices])
        F = [tuple(p.vertices) for p in me.polygons]
        ar = {}
        for f in F:
            for a, b in zip(f, f[1:] + f[:1]):
                ar[(a, b)] = ar.get((a, b), 0) + 1
        bordo = [(a, b) for (a, b) in ar if (b, a) not in ar]
        bpy.data.objects.remove(ob)
        w = np.ptp(V[:, 0])
        esc = passo * 0.72 / 0.73                    # altura da maiúscula: 0,73 do corpo
        ex = min(esc, larg / w)
        x = (V[:, 0] - (V[:, 0].min() + V[:, 0].max()) / 2) * ex
        z = z_topo - passo * (i + 0.86) + V[:, 1] * esc

        def P(k, d):
            a = x[k] / raio
            return (*(E + FR * (raio + d) * math.cos(a) + DI * (raio + d) * math.sin(a)), z[k])
        c = shapely.Point
        for f in F:
            m.face([P(k, 0.012) for k in f], mat, (*FR, 0))
        for a, b in bordo:
            t = np.array([x[b] - x[a], z[b] - z[a]])
            nn = DI * t[1]
            m.face([P(a, -0.004), P(b, -0.004), P(b, 0.012), P(a, 0.012)], mat, (*nn, -t[0]))
        bpy.data.meshes.remove(me)


def _escudete(w=0.13, h=0.165):
    return shapely.Polygon([(-w / 2, h / 2), (w / 2, h / 2), (w / 2, 0.0), (w * 0.36, -h * 0.28), (0, -h / 2), (-w * 0.36, -h * 0.28), (-w / 2, 0.0)])


def pedestal(grupo):
    m = Malha(["pedra_estatua", "bronze_rei", "placa_bronze", "granito_liso", "granito_bloco"], {"granito_bloco": 1.5, "pedra_estatua": 8 * FIADA, "granito_liso": 1.5})
    zt, zs, zp = D.Z_TERREIRO, 21.05, 24.0
    # soco semicircular com base saliente até 220,33
    arco = lambda r, k=40: [(r * math.sin(a), r * math.cos(a)) for a in np.linspace(math.pi / 2, -math.pi / 2, k + 1)]
    fz = lambda z: z - (21.85 - 5 * FIADA)          # as juntas da textura caem nas fiadas medidas
    for r, z0, z1 in ((1.76, zt - 0.3, zt + 0.16), (1.66, zt + 0.10, zs)):
        P = arco(r) + [(-r, -0.75), (r, -0.75)]
        c = [loc(*p) for p in P]
        n = len(P)
        s = 0.0
        for i in range(n):
            a, b = c[i], c[(i + 1) % n]
            L = np.linalg.norm(b - a)
            nn = np.array([(b - a)[1], -(b - a)[0]])
            if nn @ ((a + b) / 2 - loc(0, -0.3)) < 0:
                nn = -nn
            k = 0.44 / FIADA if z0 > zt else 1.0
            m.face([(*a, z0), (*b, z0), (*b, z1), (*a, z1)], "pedra_estatua", (*nn, 0), uv=[(s, (z0 - zs) / k), (s + L, (z0 - zs) / k), (s + L, (z1 - zs) / k), (s, (z1 - zs) / k)], liso=i < 40)
            s += L
        m.prisma(shapely.Polygon(c), z1 - 0.001, z1, "pedra_estatua")
    # tambor: meio cilindro à frente e corpo reto da mesma largura para trás; ombro arredondado; topo desce para trás
    TRAS, QUEBRA = -1.66, -0.62
    contorno = lambda r: arco(r) + [(-r, f) for f in (-0.3, QUEBRA, -0.95, -1.30, TRAS)] + [(r, f) for f in (TRAS, -1.30, -0.95, QUEBRA, -0.3)]
    topo = lambda f: 23.89 if f > QUEBRA else 23.89 - (QUEBRA - f) * (23.89 - 22.30) / (QUEBRA - TRAS)
    s0 = np.concatenate([[0], np.cumsum([math.dist(a, b) for a, b in zip(contorno(R)[:-1], contorno(R)[1:])]), [0]])
    s0[-1] = s0[-2] + 1.4
    aneis = [(0.0, None)] + [(0.012, -0.055), (0.040, -0.018), (0.085, 0.0)]
    base = contorno(R)
    n = len(base)
    P = lambda i, rec, dz: (*loc(*contorno(R - rec)[i]), topo(base[i][1]) + dz)
    for i in range(n):
        j = (i + 1) % n
        a, b = np.array(base[i]), np.array(base[j])
        nn = np.array([b[1] - a[1], a[0] - b[0]])
        if nn @ ((a + b) / 2 - [0, -0.4]) < 0:
            nn = -nn
        N = (*(DI * nn[0] + FR * nn[1]), 0)
        za, zb = topo(a[1]) - 0.055, topo(b[1]) - 0.055
        ua, ub = s0[i], s0[i + 1] if j else s0[-1]
        # em troços de 0,8 m de altura, para o sombreado do cilindro ficar limpo
        zs_ = np.linspace(0, 1, 4)
        for q0, q1 in zip(zs_[:-1], zs_[1:]):
            la, ha, lb, hb = (zs - 0.05 + (z - zs + 0.05) * q for z, q in ((za, q0), (za, q1), (zb, q0), (zb, q1)))
            m.face([(*loc(*a), la), (*loc(*b), lb), (*loc(*b), hb), (*loc(*a), ha)], "pedra_estatua", N, uv=[(ua, fz(la)), (ub, fz(lb)), (ub, fz(hb)), (ua, fz(ha))], liso=i < 40)
        for (r0, d0), (r1, d1) in zip([(0.0, -0.055)] + aneis[1:-1], aneis[1:]):
            m.face([P(i, r0, d0), P(j, r0, d0), P(j, r1, d1), P(i, r1, d1)], "pedra_estatua", (N[0], N[1], 0.8), liso=True)
    q = shapely.Polygon([contorno(R - 0.085)[i] for i in range(n)])
    for g, f in ((q.intersection(shapely.box(-2, QUEBRA, 2, 2)), None), (q.intersection(shapely.box(-2, -3, 2, QUEBRA)), None)):
        for t in shapely.get_parts(shapely.constrained_delaunay_triangles(g)):
            c = shapely.get_coordinates(t)[:3]
            m.face([(*loc(*p), topo(p[1])) for p in c], "pedra_estatua", (0, 0, 1))
    m.prisma(shapely.Point(E).buffer(0.57, 24), 23.85, zp, "pedra_estatua")
    # bloco dos escudetes: 0,62 x 0,65 m, com cinco escudetes em cruz
    q = Quadro((*loc(0, R + 0.035), 21.43 + 0.325), (*DI, 0))
    m.extrusao(ret(-0.31, -0.325, 0.31, 0.325), q, -0.20, 0.0, "granito_bloco")
    e = _escudete()
    for dx, dy, a in ((0, 0, 0), (0, 0.205, 0), (0, -0.205, 0), (-0.20, 0, -90), (0.20, 0, 90)):
        m.extrusao(affinity.translate(affinity.rotate(e, a, origin=(0, 0)), dx, dy), q, 0.0, 0.035, "granito_liso")
    _letras(m, ["A D. AFFONSO", "HENRIQUES", "A CIDADE DE", "GUIMARÃES", "MDCCCLXXXVII"], 0.47, 0.40, 23.02, R, "placa_bronze")
    # plinto e coroa oval de bronze encostada ao soco
    m.prisma(planta([(-0.45, 1.58), (0.45, 1.58), (0.45, 2.10), (-0.45, 2.10)]), zt - 0.1, zt + 0.15, "granito_liso")
    incl = 0.10
    q = Quadro((*loc(0, 1.86), 20.76), (*DI, 0), unit([*(-FR * incl), 1.0]))
    oval = shapely.Polygon([(0.29 * math.cos(a), 0.37 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 32, endpoint=False)])
    m.extrusao(oval, q, -0.05, 0.035, "bronze_rei", topo="placa_bronze")
    m.extrusao(oval.difference(oval.buffer(-0.035)), q, 0.03, 0.055, "bronze_rei")
    brasao = affinity.scale(_escudete(0.13, 0.17), 1.5, 1.5)
    m.extrusao(brasao, q, 0.03, 0.055, "bronze_rei")
    for t in (0.23, -0.21):
        m.extrusao(ret(-0.13, t - 0.012, 0.13, t + 0.012), q, 0.03, 0.045, "bronze_rei")
    r = np.random.default_rng(7)
    folha = shapely.Polygon([(-0.042, 0), (0.0, 0.028), (0.075, 0.0), (0.0, -0.028)])
    for fila, (rx, ry, d, k, esc) in enumerate(((0.315, 0.395, 0.02, 40, 1.05), (0.365, 0.455, 0.0, 46, 1.25), (0.335, 0.420, 0.045, 34, 0.9))):
        for a in np.linspace(0, 2 * math.pi, k, endpoint=False) + 0.05 * fila:
            gira = math.degrees(a) + (48 if math.cos(a) > 0 else -48) + r.uniform(-22, 22)
            g = affinity.translate(affinity.rotate(affinity.scale(folha, esc, esc), gira, origin=(0, 0)), rx * math.cos(a), ry * math.sin(a))
            c = np.asarray(g.exterior.coords)[:4]
            o = c.mean(0)
            top = q.p(*o, d + 0.035)
            for u, v in zip(c, np.roll(c, -1, 0)):
                m.face([q.p(*u, d - 0.01), q.p(*v, d - 0.01), top], "bronze_rei", q.en)
    for dx in (-0.07, 0.0, 0.07):                     # coroa no cimo
        m.extrusao(affinity.translate(affinity.rotate(affinity.scale(folha, 1.0, 1.0), 90 - dx * 500, origin=(0, 0)), dx, 0.50), q, 0.0, 0.03, "bronze_rei")
    # duas placas inclinadas sobre o soco, em cavaletes (145, 137, 133)
    for s, larg, coroa in ((-0.67, 0.50, True), (0.67, 0.50, False)):
        ev = unit([*(-FR * 0.36), 1.0])
        q = Quadro((*loc(s, 1.02 - (0.10 if coroa else 0.10)), zs + 0.02), (*DI, 0), ev)
        m.caixa(q, -larg / 2, larg / 2, 0.0, 0.52, -0.03, 0.0, "placa_bronze", costas=True)
        m.caixa(q, -0.05, 0.05, 0.0, 0.30, -0.16, -0.03, "placa_bronze")
        if coroa:
            for a in np.linspace(math.radians(-60), math.radians(240), 26):
                g = affinity.translate(affinity.rotate(affinity.scale(folha, 0.55, 0.65), math.degrees(a) + (60 if math.cos(a) > 0 else -60), origin=(0, 0)), 0.155 * math.cos(a), 0.25 + 0.155 * math.sin(a))
                m.extrusao(g, q, 0.0, 0.010, "bronze_rei")
        else:
            for k in range(7):
                L = (0.20, 0.17, 0.18, 0.12, 0.16, 0.10, 0.07)[k]
                m.extrusao(ret(-L, 0.41 - 0.052 * k, L, 0.424 - 0.052 * k), q, 0.0, 0.005, "bronze_rei")
    m.objeto("Estatua_Pedestal", "estatua", grupo)


def figura(grupo):
    f = np.array([math.sin(AZ_FIGURA), math.cos(AZ_FIGURA)])
    d = np.array([f[1], -f[0]])                      # direita da figura
    T = lambda V: np.column_stack([E + np.outer(np.asarray(V)[:, 0], d) + np.outer(np.asarray(V)[:, 1], f), Z0 + np.asarray(V)[:, 2]])
    m = Malha(["bronze_rei", "bronze_malha", "bronze_figura"], {"bronze_malha": 0.40})
    V, F, esc, luz = rei.malha()
    sombra = 0.30 + 0.80 * np.clip((luz - 0.35) / 0.60, 0, 1)
    patina = np.array([0.445, 0.535, 0.505]) ** 2.2 * (0.86 + 0.28 * fbm(V[:, 0] * 9 + V[:, 1] * 7, V[:, 2] * 5, 1.0, 3))[:, None]
    cb, ce = patina * sombra[:, None], np.repeat(sombra[:, None], 3, 1)
    W = T(V)
    # (x direita, y frente, z cima) tem a mão trocada em relação à cena: os triângulos viram-se
    vira = np.cross([*d, 0], [*f, 0])[2] < 0
    G = F[:, ::-1] if vira else F
    m.junta(W, G[~esc], "bronze_figura", cor=cb)
    t = np.arctan2(V[:, 0], V[:, 1])                 # a costura fica nas costas, debaixo do manto
    uv = np.column_stack([t * 0.255, V[:, 2]]) / 0.33
    e = G[esc]
    ok = np.ptp(t[e], axis=1) < 3
    m.junta(W, e[ok], "bronze_malha", uv=uv, cor=ce)
    m.junta(W, e[~ok], "bronze_figura", cor=cb)
    for V, F in rei.espada() + rei.escudo():
        V, F = lisas(V, F)
        m.junta(T(V), F[:, ::-1] if vira else F, "bronze_rei")
    V, F = rei.rochedo()
    W = T(V)
    c = W.mean(0)
    for t in F:
        m.face(W[t], "bronze_rei", W[t].mean(0) - c)
    # base facetada, com o topo a 224,08
    r = np.random.default_rng(3)
    a = np.linspace(0, 2 * math.pi, 11, endpoint=False)
    k0, k1 = 0.50 * r.uniform(0.93, 1.05, 11), 0.44 * r.uniform(0.90, 1.05, 11)
    b0 = [(*(E + d * k0[i] * math.cos(t) + f * k0[i] * 0.92 * math.sin(t)), Z0 - 0.02) for i, t in enumerate(a)]
    b1 = [(*(E + d * k1[i] * math.cos(t) + f * k1[i] * 0.92 * math.sin(t)), Z0 + 0.08) for i, t in enumerate(a)]
    for i in range(11):
        j = (i + 1) % 11
        m.face([b0[i], b0[j], b1[j], b1[i]], "bronze_rei", np.array(b0[i]) + b0[j] - 2 * np.array([*E, Z0]))
    m.face(b1, "bronze_rei", (0, 0, 1))
    m.objeto("Estatua_Afonso_Henriques", "estatua", grupo)


def recinto(grupo):
    m = Malha(["laje_recinto", "pedra_exedra", "granito_liso", "placa_bronze"], {"granito_liso": 1.5, "laje_recinto": 4.8, "pedra_exedra": 8 * FIADA, "pedra_estatua": 8 * FIADA})
    face = shapely.LineString(D.cena(D.FACE_EXEDRA))
    centro = shapely.Point(D.cena(D.CENTRO_DEGRAUS))
    costas = max((shapely.offset_curve(face, s * 0.5, join_style="mitre") for s in (1, -1)), key=lambda g: g.distance(centro))
    a, b = np.asarray(face.coords), np.asarray(costas.coords)
    if np.linalg.norm(a[0] - b[0]) > np.linalg.norm(a[0] - b[-1]):
        b = b[::-1]
    muro = shapely.make_valid(shapely.Polygon(np.vstack([a, b[::-1]])))
    # uv ao longo de cada face, com cinco fiadas e meia entre o terreiro e o topo
    c = np.asarray(shapely.geometry.polygon.orient(muro).exterior.coords)
    s = 0.0
    zt, z1 = D.Z_TERREIRO, D.Z_MURO
    for p, q in zip(c[:-1], c[1:]):
        L = np.linalg.norm(q - p)
        m.face([(*p, D.Z_PRACA - 0.4), (*q, D.Z_PRACA - 0.4), (*q, z1), (*p, z1)], "pedra_exedra", (q[1] - p[1], p[0] - q[0], 0),
               uv=[(s, D.Z_PRACA - 0.4 - z1), (s + L, D.Z_PRACA - 0.4 - z1), (s + L, 0), (s, 0)])
        s += L
    m.poli(muro, Quadro((0, 0, z1), (1, 0, 0), (0, 1, 0)), "pedra_exedra", n=(0, 0, 1))
    # terreiro e degraus: arcos em volta do mesmo centro, só à frente do muro
    frente = shapely.make_valid(shapely.Polygon(np.vstack([a, D.cena([(-60, 45), (-90, 45), (-92, 16)])])))
    from .parque_chao import terreiro
    piso = terreiro().union(shapely.Polygon(D.cena(D.FACE_EXEDRA[3:7]))).intersection(frente)
    esp = (D.Z_TERREIRO - D.Z_PRACA) / 5
    corpo = shapely.union_all([piso, muro]).buffer(0.02)
    for k in range(5):
        g = piso if k == 0 else terreiro().buffer(D.PISO * k, quad_segs=24).intersection(frente)
        z = D.Z_TERREIRO - esp * k
        m.prisma(g if k == 0 else g.difference(terreiro().buffer(D.PISO * (k - 1) - 0.05, quad_segs=24)), D.Z_PRACA - 0.3, z, "laje_recinto")
    # dois blocos baixos nos extremos da frente (145, 108)
    for sg in (-3.45, 3.5):
        m.prisma(planta([(sg - 0.42, 4.2), (sg + 0.42, 4.2), (sg + 0.42, 4.8), (sg - 0.42, 4.8)]), D.Z_PRACA - 0.2, D.Z_TERREIRO + 0.10, "granito_liso")
    # placas de bronze nos braços
    for lat, w, h, zc in ((-3.6, 0.30, 0.20, 21.98), (2.4, 0.57, 0.37, 21.62)):
        for i in ((2, 3), (6, 7)):
            p, q = a[i[0]], a[i[1]]
            sp, sq = (p - E) @ DI, (q - E) @ DI
            t = (lat - sp) / (sq - sp)
            if 0 < t < 1:
                o, u = p + (q - p) * t, unit(q - p)
                if np.cross([*u, 0], [0, 0, 1])[:2] @ FR < 0:
                    u = -u
                m.extrusao(ret(-w / 2, -h / 2, w / 2, h / 2), Quadro((*o, zc), (*u, 0)), -0.005, 0.025, "placa_bronze")
    m.objeto("Estatua_Terreiro", "estatua", grupo)
    return corpo


def construir(grupo, medidas):
    materiais()
    pedestal(grupo)
    figura(grupo)
    recinto(grupo)
    medidas["estatua"] = {"terreiro": D.Z_TERREIRO + D.ZREF, "praca": D.Z_PRACA + D.ZREF, "soco": 221.05, "pedestal_topo": 224.0, "pedestal_raio": R,
                          "elmo": 226.31, "ponta_da_espada": 224.0 + float(rei.PONTA[2])}
    medidas["estatua_terreiro"] = {"degraus": 5, "espelho": round((D.Z_TERREIRO - D.Z_PRACA) / 5, 3), "muro_topo": D.Z_MURO + D.ZREF}
