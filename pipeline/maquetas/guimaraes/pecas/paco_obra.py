"""Paço dos Duques de Bragança (1.0, 28 dez. 2026): obra feita a partir das tabelas de paco_dados.py.

Substitui os panos que seguiam o LiDAR vértice a vértice (parapeitos ondulados, mísulas em todo o lado, vãos pintados na
parede) por corpos com um só nível de parapeito, vãos abertos no pano, chaminés, caixas e guaritas nas posições medidas.
"""
import math

import numpy as np
import shapely
from kit.materiais import material as material_kit
from kit.geometria import normais
from kit.texturas import imagem
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from . import paco_dados as D
from . import paco_malha
from . import paco_texturas as T
from .paco_malha import ZREF, Fachada, Peca, linha_ogiva, ogiva, poligonos, ret

PARAP = 0.45  # espessura do parapeito e dos merlões
ESCALAS = {"paco_alvenaria": T.LADO_ALVENARIA, "paco_alvenaria_sombra": T.LADO_ALVENARIA, "paco_silharia": T.LADO_SILHARIA,
           "paco_silharia_sombra": T.LADO_SILHARIA, "paco_patio_laje": 6.0}
SAI = 0.45    # saliência do parapeito da ala poente sobre as mísulas


# ---------------------------------------------------------------- materiais


def materiais(ns):
    """Materiais só do Paço (um por elemento), com as cores medidas na vitrina contra M03, M04, M07 e M08."""
    MATS, material, material_telha = ns["MATS"], ns["material"], ns["material_telha"]

    def com_textura(nome, t, a, rug, relevo, forca, meio=False):
        """meio: o relevo a metade da resolução da cor (pesa menos no GLB e à distância do visor não se nota)."""
        nn = normais(a, relevo)
        if meio:
            nn = (nn[::2, ::2] + nn[1::2, ::2] + nn[::2, 1::2] + nn[1::2, 1::2]) / 4
        MATS[nome] = material_kit(nome, (1, 1, 1), rug, imagem(nome, t), normal=imagem(nome + "_n", nn), forca=forca)

    com_textura("paco_silharia", *T.silharia((0.96, 0.945, 0.86)), 0.92, 3.5, 0.7, meio=True)
    com_textura("paco_alvenaria", *T.alvenaria((0.81, 0.77, 0.66)), 0.95, 6.5, 1.0)
    com_textura("paco_tijolo", *T.tijolo(), 0.9, 5.0, 0.9)
    com_textura("paco_patio_laje", *T.lajes(), 0.92, 3.0, 0.5)
    # cantaria e peças de granito: o mesmo grão, um tom por elemento
    gr, ga = ns["textura_granito"]((0.5, 0.5, 0.5), n=512, musgo_=False, semente=85)
    gr = 0.5 + (gr - 0.5) * 0.45  # visto de perto, o grão inteiro parecia caruncho
    gn = imagem("paco_granito_n", normais(ga, 2.0))
    for nome, cor in (("paco_moldura", (0.93, 0.905, 0.83)),      # cantaria clara das molduras e aduelas
                      ("paco_merlao", (0.80, 0.78, 0.69)),        # merlões
                      ("paco_merlao_capa", (0.66, 0.65, 0.57)),   # laje de capelo
                      ("paco_misula", (0.62, 0.60, 0.51)),        # mísulas e cachorros
                      ("paco_guarita", (0.92, 0.90, 0.82)),       # granito claro das guaritas
                      ("paco_coluna", (0.92, 0.89, 0.80)),        # colunas e capitéis da galeria
                      ("paco_degrau", (0.78, 0.76, 0.69)),        # degraus e patamar da porta sul
                      ("paco_laje", (0.55, 0.54, 0.46)),          # telheiros de laje
                      ("paco_terraco", (0.60, 0.58, 0.52))):      # caminho atrás das ameias
        MATS[nome] = material_kit(nome, (1, 1, 1), 0.92, imagem(nome, np.clip(gr / 0.5 * np.array(cor), 0, 1)[::2, ::2]), normal=gn, forca=0.5)
    material("paco_capelo", (0.36, 0.35, 0.32), 0.95)      # granito escuro do remate das chaminés
    material("paco_rufo", (0.62, 0.63, 0.63), 0.6)         # rufo claro onde a chaminé nasce da água (010, 009)
    material("paco_flor", (0.86, 0.84, 0.75), 0.93)        # relevo em flor da face do merlão
    material("paco_cordao", (0.46, 0.47, 0.33), 0.95)      # cordão da face N, com musgo (148)
    material("paco_colunelo", (0.97, 0.96, 0.92), 0.8)     # colunelos claros do portal da capela (097)
    material("paco_junta", (0.58, 0.55, 0.48), 0.95)       # juntas das aduelas
    material("paco_caixilho", (0.55, 0.62, 0.52), 0.7)     # caixilho verde-claro
    material("paco_fundo_vao", (0.20, 0.19, 0.17), 1.0)    # interior visto pelas frestas
    material("paco_madeira", (0.27, 0.19, 0.165), 0.8)     # asnas castanho-vermelhas do alpendre (095, 097)
    material("paco_tabuado", (0.29, 0.20, 0.165), 0.85)    # forro dos telhados do pátio
    material("paco_lajeado", (0.60, 0.585, 0.54), 0.92)    # lajeado das galerias, à sombra
    # vidro em losangos ao sol: claro e esverdeado (094 no 1.º andar, 010, 125); nas outras faces fica o escuro
    vd = ns["textura_losangos"]()
    lum = vd.mean(2, keepdims=True) / vd.mean()
    MATS["paco_vidro_claro"] = material_kit("paco_vidro_claro", (1, 1, 1), 0.35, imagem("paco_vidro_claro", np.clip(np.array([0.52, 0.62, 0.50]) * (0.45 + 0.55 * lum), 0, 1)[::2, ::2]))
    # interior das galerias: a mesma pedra, na sombra funda da 097
    for nome, t, k in (("paco_silharia_sombra", T.silharia((0.93, 0.915, 0.835), n=1024, semente=68)[0], 0.52),
                       ("paco_alvenaria_sombra", T.alvenaria((0.80, 0.765, 0.66), n=768, semente=86)[0], 0.62)):
        MATS[nome] = material_kit(nome, (1, 1, 1), 0.95, imagem(nome, t * k))
    material_telha("telha_paco_escura", (0.265, 0.225, 0.205), 12, rug=0.85, liquen=0.04, sujidade=0.25)   # os outros corpos (094, 126, 148)
    material_telha("telha_paco_ruiva", (0.35, 0.245, 0.21), 15, rug=0.85, liquen=0.05, sujidade=0.3)  # SO, SE e NO (009, 010)
    material_telha("telha_patio", (0.60, 0.47, 0.40), 13, rug=0.85, liquen=0.08, sujidade=0.3)       # galeria e alpendre (097, 131)
    material_telha("telha_guarita", (0.76, 0.43, 0.30), 16, rug=0.8, liquen=0.02, sujidade=0.1)


# ---------------------------------------------------------------- peças pequenas


def cachorro(m, F, s, z0, z1, sai, larg=0.32, rolos=2, mat="paco_misula", d=0.0):
    """Cachorro de rolos sobrepostos: cada rolo sai mais do que o de baixo."""
    pts = [(d, z0)]
    h, e = (z1 - z0) / rolos, sai / rolos
    for i in range(rolos):
        zb, db = z0 + h * i, d + e * i
        for t in (0.0, 30, 60, 90):
            a = math.radians(t)
            pts.append((db + e * math.sin(a), zb + h * 0.62 * (1 - math.cos(a))))
        pts.append((db + e, zb + h * 0.97))
    pts += [(d + sai, z1), (d, z1)]
    m.perfil(F, s - larg / 2, s + larg / 2, pts, mat)


def merlao(m, F, s, z, larg=0.60, alt=0.95, d1=0.0, prof=0.42, canto=False):
    """Merlão das fotografias 131 e 095: corpo retangular, laje de capelo boleada que sai 5 cm e, na face de fora, uma
    flor em relevo (haste e duas pétalas) sobre um filete."""
    d0 = d1 - prof
    zc = z + alt - 0.16
    m.bloco(F, s - larg / 2, s + larg / 2, z, zc, d0, d1, "paco_merlao", "fted")
    q = 0.05
    m.bloco(F, s - larg / 2 - q, s + larg / 2 + q, zc, z + alt - 0.05, d0 - q, d1 + q, "paco_merlao_capa", "ftbed")
    P = F.P  # topo da laje chanfrado
    a, b, e, f, h, i = s - larg / 2 - q, s + larg / 2 + q, d1 + q, d0 - q, z + alt - 0.05, z + alt
    B = [P(a, h, e), P(b, h, e), P(b, h, f), P(a, h, f)]
    T = [P(a + 0.06, i, e - 0.06), P(b - 0.06, i, e - 0.06), P(b - 0.06, i, f + 0.06), P(a + 0.06, i, f + 0.06)]
    for k in range(4):
        j = (k + 1) % 4
        m.face([B[k], B[j], T[j], T[k]], "paco_merlao_capa")
    m.face(T, "paco_merlao_capa")
    r = d1 + 0.03
    m.bloco(F, s - larg / 2 + 0.05, s + larg / 2 - 0.05, z + 0.24, z + 0.30, d1, r, "paco_flor", "fcb")
    zb, zt = z + 0.32, zc - 0.05
    for pts in ([(s - 0.03, zb), (s + 0.03, zb), (s + 0.035, zt - 0.10), (s, zt - 0.03), (s - 0.035, zt - 0.10)],
                [(s + 0.05, zb + 0.10), (s + 0.13, zb + 0.13), (s + 0.21, zt - 0.10), (s + 0.17, zt - 0.02), (s + 0.08, zt - 0.09)],
                [(s - 0.05, zb + 0.10), (s - 0.08, zt - 0.09), (s - 0.17, zt - 0.02), (s - 0.21, zt - 0.10), (s - 0.13, zb + 0.13)]):
        m.placa(F, Polygon(pts), d1, r, "paco_flor")


def fiada_ameias(m, F, z, passo, s0, s1, d1=0.0, evitar=(), larg=0.60):
    """Merlões de s0 a s1 (faces extremas), a passo regular; salta os que uma chaminé atravessa."""
    n = max(1, round((s1 - s0 - larg) / passo))
    c = np.linspace(s0 + larg / 2, s1 - larg / 2, n + 1)
    k = 0
    for s in c:
        q = F.a + F.t * s + F.n * (d1 - PARAP / 2)
        if any(np.hypot(*(q - np.asarray(e))) < r for e, r in evitar):
            continue
        merlao(m, F, s, z, larg=larg, d1=d1)
        k += 1
    return k


def dentear(c, w, z0, z1, sob=0.42, curto=0.20, longo=0.42, fiada=0.42, peitoril=0.5):
    """Contorno de fora de uma moldura de cantaria com pedras alternadas (149, 107): ombreiras curtas e compridas, verga
    e peitoril inteiros."""
    n = max(1, round((z1 - z0) / fiada))
    zz = np.linspace(z0, z1, n + 1)
    g = [ret(c, w + 2 * (longo if i % 2 == 0 else curto), zz[i], zz[i + 1]) for i in range(n)]
    g.append(ret(c, w + 2 * longo, z1, z1 + sob * 0.8))
    g.append(ret(c, w + 2 * peitoril, z0 - 0.30, z0))
    return unary_union(g).buffer(0.0005, join_style=2)


def telheiro_laje(m, F, s, z, w, sai=0.42):
    """Laje inclinada encastrada no pano por cima de uma janela (148, 113)."""
    m.perfil(F, s - w / 2, s + w / 2, [(0, z - 0.02), (sai, z - 0.16), (sai, z - 0.06), (0, z + 0.14)], "paco_laje", "paco_cordao")


def grade(m, F, s, z0, z1, w, d, nx=3, nz=4, losango=False, e=0.035):
    """Grade de ferro: barras direitas (107) ou em losango, saída do pano (119, 113)."""
    if losango:
        g = []
        p = 0.30
        for k in np.arange(-(z1 - z0) / p - 1, w / p + 1):
            x = s - w / 2 + k * p
            g.append(LineString([(x, z0), (x + (z1 - z0) * 0.6, z1)]))
            g.append(LineString([(x, z1), (x + (z1 - z0) * 0.6, z0)]))
        lim = ret(s, w, z0, z1)
        for l_ in g:
            m.poli(F, l_.buffer(e / 2, cap_style=2).intersection(lim), "ferro_grade", d)
        aro = lim.difference(lim.buffer(-0.05, join_style=2))
        m.placa(F, aro, d - 0.03, d + 0.01, "ferro_grade")
        return
    for k in range(nx):
        x = s - w / 2 + w * (k + 1) / (nx + 1)
        m.bloco(F, x - e / 2, x + e / 2, z0, z1, d - 0.02, d, "ferro_grade", "fed")
    for k in range(nz):
        z = z0 + (z1 - z0) * (k + 1) / (nz + 1)
        m.bloco(F, s - w / 2, s + w / 2, z - e / 2, z + e / 2, d - 0.01, d + 0.012, "ferro_grade", "fcb")


def recuo(m, F, g, prof, mat_lado, mat_fundo, d0=0.0):
    """Ombreiras e fundo de um vão com o contorno g."""
    for p in poligonos(g):
        m.lados(F, p.exterior, d0 - prof, d0, mat_lado, False)
        m.poli(F, p, mat_fundo, d0 - prof)


def corda(m, F, pts, r, d, mat, lados=5):
    """Toro (rolo) ao longo de uma linha do plano da fachada."""
    pts = [np.array(p, float) for p in pts]
    an = []
    for i, p in enumerate(pts):
        t = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]
        t /= np.linalg.norm(t)
        nn = np.array([t[1], -t[0]])
        an.append([F.P(*(p + nn * r * math.cos(a)), d + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, lados, endpoint=False)])
    for a, b in zip(an, an[1:]):
        for k in range(lados):
            j = (k + 1) % lados
            m.face([a[k], a[j], b[j], b[k]], mat)


# ---------------------------------------------------------------- vãos


def vao(m, F, tipo, s, z0, z1, w):
    """Constrói um vão e devolve o contorno a recortar no pano."""
    MO, FU = "paco_moldura", "paco_fundo_vao"
    VI = "paco_vidro_claro" if F.nome.startswith("S_") or (F.nome.startswith("O_") and z0 < 232) or F.nome == "O_SO" else "vidro_losangos"
    if tipo in ("cruz", "cruz_t", "cruz_g", "lumes"):
        # moldura clara 3 cm saliente; ombreiras até 0,38 m para dentro; mainel e travessa a 65 % da altura
        g = ret(s, w, z0, z1)
        m.placa(F, dentear(s, w, z0, z1).difference(g), 0.0, 0.03, MO, saltar=lambda *q: False)
        recuo(m, F, g, 0.38, MO, VI, 0.03)
        ml = 0.15
        cx = [box(s - w / 2, z0, s - ml / 2, z1), box(s + ml / 2, z0, s + w / 2, z1)]
        luz = unary_union(cx)
        if tipo != "lumes":
            zt = z0 + (z1 - z0) * 0.65
            luz = luz.difference(box(s - w, zt - 0.07, s + w, zt + 0.07))
        m.placa(F, g.difference(luz), -0.30, -0.12, MO)
        for p in poligonos(luz):  # caixilho verde
            m.poli(F, p.difference(p.buffer(-0.045, join_style=2)), "paco_caixilho", -0.29)
        m.bloco(F, s - w / 2 - 0.30, s + w / 2 + 0.30, z0 - 0.12, z0 - 0.002, 0.03, 0.12, MO, "fcbed")
        if tipo == "cruz_t":
            telheiro_laje(m, F, s, 237.5 if z1 > 236 else z1 + 0.5, w + 1.1)
        if tipo == "cruz_g":
            grade(m, F, s, z0, z1, w, 0.08, losango=True)
        return g
    if tipo == "fresta":
        g = ret(s, w, z0, z1)
        m.placa(F, dentear(s, w, z0, z1, sob=0.3, curto=0.16, longo=0.36, fiada=0.45, peitoril=0.36).difference(g), 0.0, 0.025, MO)
        recuo(m, F, g, 0.45, MO, FU, 0.025)
        grade(m, F, s, z0, z1, w, -0.08, nx=2, nz=max(3, round((z1 - z0) / 0.2) - 1))
        return g
    if tipo == "seteira":
        g = ret(s, w, z0, z1)
        recuo(m, F, g, 0.35, "paco_silharia", FU)
        return g
    if tipo == "janelinha":
        g = ret(s, w, z0, z1)
        recuo(m, F, g, 0.30, "paco_silharia", VI)
        m.poli(F, g.difference(g.buffer(-0.04, join_style=2)), "paco_caixilho", -0.28)
        return g
    if tipo in ("funda", "funda_t"):
        # vão largo de faces em esguelha, com uma janela pequena ao fundo (148, 113, 097)
        g = ret(s, w, z0, z1)
        wi, zi0, zi1 = w * 0.58, z0 + 0.04, z1 - (z1 - z0) * 0.22
        A = [(s - w / 2, z0), (s + w / 2, z0), (s + w / 2, z1), (s - w / 2, z1)]
        B = [(s - wi / 2, zi0), (s + wi / 2, zi0), (s + wi / 2, zi1), (s - wi / 2, zi1)]
        pr = 0.6
        for k in range(4):
            j = (k + 1) % 4
            m.face([F.P(*A[k]), F.P(*A[j]), F.P(*B[j], -pr), F.P(*B[k], -pr)], "paco_silharia")
        i = Polygon(B)
        m.poli(F, i, VI, -pr)
        m.poli(F, i.difference(i.buffer(-0.05, join_style=2)), "paco_caixilho", -pr + 0.02)
        if tipo == "funda_t":
            telheiro_laje(m, F, s, z1 + 0.35, w + 0.75)
        return g
    if tipo == "grade":
        g = ret(s, w, z0, z1)
        m.placa(F, dentear(s, w, z0, z1, peitoril=0.42).difference(g), 0.0, 0.025, MO)
        recuo(m, F, g, 0.45, MO, "vidro_losangos", 0.025)
        m.poli(F, g.difference(unary_union([ret(s - w / 4, w / 2 - 0.16, z0 + 0.1, z1 - 0.1), ret(s + w / 4, w / 2 - 0.16, z0 + 0.1, z1 - 0.1)])),
               "paco_caixilho", -0.40)
        grade(m, F, s, z0 - 0.05, z1 + 0.05, w + 0.06, 0.10, losango=True, e=0.055)
        for sx in (-1, 1):
            for zz in (z0 + 0.3, z1 - 0.3):
                m.bloco(F, s + sx * w / 2 - 0.02, s + sx * w / 2 + 0.02, zz, zz + 0.04, 0.0, 0.08, "ferro_grade", "cbed")
        return g
    if tipo in ("arco", "arco_v"):
        a = w / 2
        zn = z1 - a * 1.25
        g = ogiva(s, a, z0, zn, z1 - zn)
        fora = unary_union([ogiva(s, a + 0.32, z0, zn, z1 - zn + 0.32), ret(s, w + 0.9, z0 - 0.28, z0)])
        m.placa(F, fora.difference(g), 0.0, 0.03, MO)
        recuo(m, F, g, 0.40, MO, VI if tipo == "arco_v" else FU, 0.03)
        if tipo == "arco":
            grade(m, F, s, z0, z0 + 1.3, w, -0.05, nx=4, nz=2)
        else:
            m.bloco(F, s - 0.025, s + 0.025, z0, z1 - 0.03, -0.37, -0.32, "paco_caixilho", "fed")
        return g
    if tipo == "janelao":
        return janelao(m, F, s, z0, z1, w)
    raise ValueError(tipo)


def janelao(m, F, s, z0, z1, w):
    """Janelão da capela (123, 113): arco quebrado fundo em três ressaltos com rolos, três lumes, travessa e bandeira de
    traceria, e arco de resguardo com remates."""
    MO = "paco_moldura"
    zn, a = 236.9, w / 2
    os_ = [(a + 0.46, 0.0), (a + 0.30, -0.22), (a + 0.15, -0.44), (a, -0.66)]  # meio-vão e recuo de cada ressalto
    H = z1 - zn
    cont = lambda r: ogiva(s, r, z0, zn, H - (os_[0][0] - r) * 1.0)
    for (r0, d0), (r1, d1) in zip(os_, os_[1:]):
        m.lados(F, cont(r0).exterior, d1, d0, MO, False)
        m.poli(F, cont(r0).difference(cont(r1)), MO, d1)
        h = H - (os_[0][0] - r1)
        x = r1 + 0.03
        corda(m, F, [(s - x, z0 + 0.02)] + linha_ogiva(s, x, zn, h + 0.03) + [(s + x, z0 + 0.02)], 0.055, d1 + 0.05, "paco_coluna")
    luz = cont(a)
    m.lados(F, luz.exterior, -0.95, -0.66, MO, False)
    m.poli(F, luz, "vidro_losangos", -0.90)
    # traceria: três lumes de arco quebrado e três rosetas por cima, com a travessa a 234,3
    ml = 0.085
    wl = (w - 4 * ml) / 3
    fur = []
    for k in (-1, 0, 1):
        c = s + k * (wl + ml)
        zl = 236.55 + (0.35 if k == 0 else 0)
        fur.append(ogiva(c, wl / 2, z0 + 0.08, zl, 0.42))
    fur += [shapely.Point(s - 0.33, 237.75).buffer(0.21, 4), shapely.Point(s + 0.33, 237.75).buffer(0.21, 4),
            shapely.Point(s, 238.32).buffer(0.21, 4)]
    tr = luz.difference(unary_union(fur)).union(ret(s, w, 234.22, 234.36).intersection(luz))
    m.placa(F, tr, -0.86, -0.74, MO)
    # arco de resguardo com remates a 237,0
    r = os_[0][0]
    gr = ogiva(s, r + 0.21, 237.0, 237.0001, z1 + 0.32 - 237.0).difference(ogiva(s, r + 0.06, 236.0, 237.0, z1 + 0.14 - 237.0))
    lim = box(33.6 - 27.8 if s < 33.6 - 27.8 else -99, 200, 99, 260)
    lado = box(-99, 200, 33.6 - 27.8 - 0.005, 260) if s < 33.6 - 27.8 else lim
    m.placa(F, gr.intersection(lado), 0.0, 0.16, "paco_misula")
    ext = s - r - 0.26 if s < 5.8 else s + r + 0.26
    m.bloco(F, ext - 0.12, ext + 0.12, 236.86, 237.02, 0.0, 0.2, "paco_misula")
    m.bloco(F, s - r - 0.1, s + r + 0.1, z0 - 0.14, z0 - 0.002, 0.0, 0.1, MO, "fcbed")
    return cont(r)


# ---------------------------------------------------------------- portas


def porta_principal(m, F, s, z0, z1, w):
    """Porta principal (094, 129): arco quebrado de 2,4 m, aduelas de 0,55 m, vestíbulo aberto com as folhas encostadas."""
    MO = "paco_moldura"
    a = w / 2
    zn = z1 - 1.75
    g = ogiva(s, a, z0, zn, 1.75)
    pe = g.union(ret(s, w, z0 - 0.9, z0 + 0.001))
    fora = ogiva(s, a + 0.55, z0 - 0.9, zn, 1.75 + 0.55)
    # aduelas soltas por juntas finas: cortes radiais
    aro = fora.difference(pe)
    cortes = []
    for t in np.linspace(0, math.pi, 12)[1:-1]:
        c = np.array([s, zn])
        v = np.array([math.cos(t), math.sin(t) * 1.35])
        cortes.append(LineString([c + v * a * 0.6, c + v * (a + 2)]))
    for z in np.arange(z0 + 0.45, zn, 0.45):
        cortes.append(LineString([(s - a - 1, z), (s + a + 1, z)]))
    m.placa(F, aro.difference(unary_union(cortes).buffer(0.008)), 0.0, 0.05, MO)
    m.poli(F, aro, "paco_misula", 0.006)
    pr = 3.2
    for p in poligonos(pe):
        m.lados(F, p.exterior, -0.7, 0.006, MO, False, saltar=lambda x0, y0, x1, y1: max(y0, y1) < z0 - 0.5)
    # vestíbulo: paredes de pedra, chão de laje, fundo em sombra
    v = box(s - a - 0.5, z0, s + a + 0.5, z1 + 0.25)
    m.poli(F, v.difference(g), "paco_silharia", -0.7, dentro=True)
    m.lados(F, v.exterior, -pr, -0.7, "paco_silharia", False, saltar=lambda x0, y0, x1, y1: max(y0, y1) < z0 + 0.01)
    m.poli(F, v, "paco_fundo_vao", -pr)
    zs = z0 + 0.29  # soleira por cima do terreno
    m.face([F.P(s - a, zs, 0.05), F.P(s + a, zs, 0.05), F.P(s + a, zs, -0.7), F.P(s - a, zs, -0.7)], "paco_degrau")
    m.face([F.P(s - a - 0.5, zs, -0.7), F.P(s + a + 0.5, zs, -0.7), F.P(s + a + 0.5, zs, -pr), F.P(s - a - 0.5, zs, -pr)], "paco_lajeado")
    m.face([F.P(s - a, z0 - 0.3, 0.05), F.P(s + a, z0 - 0.3, 0.05), F.P(s + a, zs, 0.05), F.P(s - a, zs, 0.05)], "paco_degrau")
    for sg in (-1, 1):  # folhas de madeira abertas para dentro
        x = s + sg * (a + 0.02)
        m.bloco(F, min(x, x + sg * 0.08), max(x, x + sg * 0.08), z0 + 0.02, z1 - 0.5, -0.75 - a, -0.75, "madeira_dourada")
    return pe


def porta_sul(m, F, s, z0, z1, w, chao):
    """Porta da fachada S (107, 119): arco quebrado baixo, aduelas largas e duas folhas de madeira clara, sobre um
    patamar com frente maciça de cantaria e um lanço de degraus para cada lado, por trás da frente."""
    MO = "paco_moldura"
    a = w / 2
    zn = z1 - 0.80
    z0 = 223.8
    g = ogiva(s, a, z0, zn, 0.80)
    fora = ogiva(s, a + 0.45, z0, zn, 1.25)
    cortes = [LineString([(s, zn - 0.3), (s + math.cos(t) * 3, zn - 0.3 + math.sin(t) * 3)]) for t in np.linspace(0.05, math.pi - 0.05, 11)[1:-1]]
    m.placa(F, fora.difference(g).difference(unary_union(cortes).buffer(0.008)), 0.0, 0.05, MO)
    m.poli(F, fora.difference(g), "paco_misula", 0.006)
    recuo(m, F, g, 0.40, MO, "madeira_dourada", 0.006)
    m.bloco(F, s - 0.012, s + 0.012, z0, z1 - 0.02, -0.40, -0.375, "paco_fundo_vao", "fed")
    larg, esp = 1.25, 0.38  # vão dos degraus e grossura da frente
    s0, s1 = s - 2.7, s + 2.7
    fr = Polygon([(s0, 220.2), (s1, 220.2), (s1, 222.75), (s + 1.15, 223.88), (s - 1.15, 223.88), (s0, 222.75)])
    m.placa(F, fr, larg, larg + esp, "paco_alvenaria")
    m.poli(F, fr, "paco_alvenaria", larg, dentro=True)
    cap = [(s0 - 0.03, 222.75), (s - 1.17, 223.88), (s + 1.17, 223.88), (s1 + 0.03, 222.75)]
    for (x0, y0), (x1, y1) in zip(cap, cap[1:]):  # capa de laje inclinada
        m.face([F.P(x0, y0 + 0.09, larg + esp + 0.04), F.P(x1, y1 + 0.09, larg + esp + 0.04), F.P(x1, y1 + 0.09, larg - 0.03), F.P(x0, y0 + 0.09, larg - 0.03)], MO)
        m.face([F.P(x0, y0, larg + esp + 0.04), F.P(x1, y1, larg + esp + 0.04), F.P(x1, y1 + 0.09, larg + esp + 0.04), F.P(x0, y0 + 0.09, larg + esp + 0.04)], MO)
        m.face([F.P(x1, y1, larg - 0.03), F.P(x0, y0, larg - 0.03), F.P(x0, y0 + 0.09, larg - 0.03), F.P(x1, y1 + 0.09, larg - 0.03)], MO)
    m.bloco(F, s - 1.0, s + 1.0, 220.2, z0, 0.0, larg, "paco_degrau", "c")
    for sg in (-1, 1):
        z, x, k = z0, 1.0, 0
        while True:
            z -= 0.20
            zc = chao(s + sg * (x + 0.15), larg / 2)
            m.bloco(F, *sorted((s + sg * x, s + sg * (x + 0.31))), min(zc, z) - 0.3, z, 0.0, larg, "paco_degrau", "fced")
            x += 0.31
            k += 1
            if z - 0.2 < zc or k > 16:
                break
    return g


# ---------------------------------------------------------------- telhados


def telhado(m, puv, corpo, cumeeira):
    planta, zf, (cume, (a0, b0, a1, b1), inc, mat) = corpo
    of = (cume - zf) / math.tan(math.radians(inc))
    q = np.array(planta)
    lim = (q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max())
    fol = 0.12
    u0, u1 = max(a0 - of, lim[0] + fol), min(a1 + of, lim[1] - fol)
    v0, v1 = max(b0 - of, lim[2] + fol), min(b1 + of, lim[3] - fol)
    P = lambda u, v, z: (*puv(u, v), z - ZREF)
    A, B = P(a0, b0, cume), P(a1, b1, cume)
    c = [P(u0, v0, zf), P(u1, v0, zf), P(u1, v1, zf), P(u0, v1, zf)]
    if abs(a1 - a0) > abs(b1 - b0):
        faces, tac = [[c[0], c[1], B, A], [c[1], c[2], B], [c[2], c[3], A, B], [c[3], c[0], A]], [(c[0], A), (c[1], B), (c[2], B), (c[3], A)]
    else:
        faces, tac = [[c[0], c[1], A], [c[1], c[2], B, A], [c[2], c[3], B], [c[3], c[0], A, B]], [(c[0], A), (c[1], A), (c[2], B), (c[3], B)]
    for f in faces:
        m.face(f, mat)
    for a, b in tac + [(A, B)]:
        cumeeira(m, a, b, mat, r=0.15)
    return box(u0, v0, u1, v1)


# ---------------------------------------------------------------- obra


def construir(ns):
    """ns: o construir.py (globals()), de onde vêm puv, cota, material, material_telha, cumeeira e GRUPOS."""
    puv, cota, pai = ns["puv"], ns["cota"], ns["GRUPOS"]["Paco"]
    U, V = ns["PACO_U"], ns["PACO_V"]
    cumeeira = ns["cumeeira"]
    paco_malha.MATS = ns["MATS"]
    materiais(ns)
    fach = {f[0]: Fachada(puv, f[1], f[2], f[0]) for f in D.FACHADAS}
    med = {"chamines": len(D.CHAMINES), "guaritas": len(D.GUARITAS), "corpos_telhado": len(D.CORPOS)}

    chamines = {n: (np.asarray(puv(u, v), float), z) for n, u, v, z in D.CHAMINES}
    evitar = [(c, 0.78) for c, _ in chamines.values()] + [(np.asarray(puv(u, v), float), r + 0.45) for _, u, v, _, _, r in D.GUARITAS]

    # ---- panos de fora
    m = Peca(U, V)
    mv = Peca(U, V)   # molduras, vidros e grades
    mm = Peca(U, V)   # ameias, mísulas, cachorros
    z_chao = lambda F: min(float(cota(*(F.a + F.t * s + F.n * 0.5))) for s in np.linspace(0, F.L, 6)) + ZREF
    rng = np.random.default_rng(37)
    n_vaos, n_merl = {}, 0
    for nome, a, b, zt, zg, eixo, passo in D.FACHADAS:
        F = fach[nome]
        z0 = z_chao(F) - 1.5
        furos = []
        for tipo, c, p0, p1, w in D.VAOS.get(nome, []):
            s = F.s(c, eixo)
            if tipo == "porta_o":
                furos.append(porta_principal(mv, F, s, p0, p1, w))
            elif tipo == "porta_s":
                furos.append(porta_sul(mv, F, s, p0, p1, w, lambda x, d: float(cota(*(F.a + F.t * x + F.n * d))) + ZREF))
            else:
                furos.append(vao(mv, F, tipo, s, p0, p1, w))
            n_vaos.setdefault(nome, {}).setdefault(tipo, 0)
            n_vaos[nome][tipo] += 1
        pano = box(0, z0, F.L, zt).difference(unary_union(furos)) if furos else box(0, z0, F.L, zt)
        m.topo = zt
        if zg:  # a alvenaria acaba numa linha de fiadas em degraus, não a régua (094, 125)
            pts, s = [(0.0, zg)], 0.0
            while s < F.L:
                s1 = min(F.L, s + rng.uniform(0.5, 1.9))
                s1 = F.L if F.L - s1 < 0.5 else s1
                z = zg + rng.choice([-0.22, 0.0, 0.0, 0.2]) if F.L > 2 else zg
                pts += [(s, z), (s1, z)]
                s = s1
            baixo = Polygon([(0, z0 - 1), (F.L, z0 - 1)] + pts[::-1]).buffer(0)
            m.poli(F, pano.intersection(baixo), "paco_alvenaria")
            m.poli(F, pano.difference(baixo), "paco_silharia")
        else:
            m.poli(F, pano, "paco_silharia")
        if passo is None:
            continue
        s0, s1, d1 = 0.0, F.L, 0.0
        if nome == "O_P":  # parapeito saliente sobre mísulas (094): só na ala poente
            d1 = SAI
            m.bloco(F, 0, F.L, 239.4, zt, 0, SAI, "paco_silharia", "fb")
            m.poli(F, box(0, 238.15, F.L, 239.4), "paco_silharia_sombra", 0.004)  # a sombra funda entre as mísulas (094)
            n = round(F.L / 1.02)
            for k in range(n):
                cachorro(mm, F, (k + 0.5) * F.L / n, 237.9, 239.4, SAI - 0.02, 0.34, 2)
            med["misulas_parapeito"] = [n, round(F.L / n, 3)]
        elif nome == "S_SE":
            s1 = F.s(58.5, 0)
        elif nome == "N_NE":
            s0 = F.s(56.6, 0)
        elif nome == "N_SE":
            s0 = F.s(58.5, 0)
        elif nome == "S_NE":
            s1 = F.s(56.6, 0)
        # nos cantos salientes o merlão é do pano que chega; o seguinte começa um intervalo depois
        if nome in ("O_SO", "E_CAP", "N_CAP", "O_NO", "S_NO", "S_CAP") or (nome == "O_P"):
            s0 += passo if nome not in ("S_CAP", "O_P") else 0.45
        if nome in ("S_NE", "S_CAP") or nome == "N_SO":
            s0 = max(s0, 0.5)
        if nome == "S_SO":
            s0 += passo
        if nome in ("E_RSE", "E_RNE", "S_NO", "N_SO"):
            s1 -= 0.45
        k = fiada_ameias(mm, F, zt, passo, s0, s1, d1, evitar)
        n_merl += k
        zf = {"S": 236.4, "N": 236.4}.get(nome.split("_")[0] if nome.endswith("_M") else "", None)
        zf = zf or next(c[1] for n_, c in D.CORPOS.items() if n_ == {"RSE": "NaS", "RNE": "NaN"}.get(nome.split("_")[1], nome.split("_")[1]))
        m.bloco(F, 0, F.L, zf, zt, d1 - PARAP - 0.04, d1, "paco_terraco", "ct")  # topo e costas do parapeito

    # ---- paredes altas entre corpos
    for nome, a, b, zb, zt, passo in D.DEGRAUS:
        F = Fachada(puv, a, b, nome)
        m.topo = zt
        m.poli(F, box(0, zb - 0.02, F.L, zt), "paco_silharia")
        if passo:
            s0 = 0.75 if nome in ("E_SO", "O_NE") else 0.3
            s0 = passo if nome == "N_SO2" else s0
            s1 = F.L - (0.0 if nome == "E_SO" else 0.9 if nome == "O_SE" else 0.55)
            n_merl += fiada_ameias(mm, F, zt, passo, s0, s1, 0.0, evitar)
        m.bloco(F, 0, F.L, zt - 0.32, zt, -PARAP - 0.04, 0, "paco_terraco", "ct")
    # ---- terraços e telhados
    mt = Peca(U, V)
    pol = {k: Polygon(c[0]) for k, c in D.CORPOS.items()}
    for k, c in D.CORPOS.items():
        r = telhado(mt, puv, c, cumeeira)
        m.plano(puv, pol[k].difference(r), c[1], "paco_terraco")
    nomes = list(D.CORPOS)
    for i, a in enumerate(nomes):  # pequenos desníveis entre terraços vizinhos (os grandes são as paredes acima)
        for b in nomes[i + 1:]:
            l_ = pol[a].boundary.intersection(pol[b].boundary)
            za, zb = D.CORPOS[a][1], D.CORPOS[b][1]
            if l_.length < 0.5 or abs(za - zb) < 0.02 or abs(za - zb) > 1.5:
                continue
            l_ = shapely.line_merge(l_) if l_.geom_type != "LineString" else l_
            for t in getattr(l_, "geoms", [l_]):
                if t.length < 0.1:
                    continue
                p, q = t.coords[0], t.coords[-1]
                m.face([(*puv(*p), min(za, zb) - ZREF), (*puv(*q), min(za, zb) - ZREF), (*puv(*q), max(za, zb) - ZREF), (*puv(*p), max(za, zb) - ZREF)], "paco_silharia")
    med["cumes"] = {k: c[2][0] for k, c in D.CORPOS.items()}
    med["cumeeiras"] = 249.5

    # ---- cordão da face N, com cachorrinhos (148, 100, 115)
    for nome, u0, u1 in (("N_NE", 57.0, 41.5), ("N_M", 41.5, 17.5), ("N_NO", 17.5, -0.5)):
        F = fach[nome]
        s0, s1 = F.s(u0, 0), F.s(u1, 0)
        mm.perfil(F, s0, s1, [(0, 231.86), (0.10, 231.9), (0.20, 232.0), (0.20, 232.08), (0, 232.16)], "paco_cordao")
        n = max(1, round((s1 - s0) / 1.8))
        for k in range(n):
            s = s0 + (k + 0.5) * (s1 - s0) / n
            if any(abs(F.s(c, 0) - s) < w / 2 + 0.35 and p1 > 230.9 and p0 < 231.4 for _, c, p0, p1, w in D.VAOS[nome]):
                continue
            cachorro(mm, F, s, 230.95, 231.3, 0.28, 0.24, 1)
    # ---- fiada solta de cachorros por cima da porta principal (094, 106, 129)
    F = fach["O_P"]
    for v in np.arange(40.0, 25.9, -0.8):
        if abs(v - 33.1) > 1.35 and all(abs(v - c) > w / 2 + 0.2 for _, c, p0, p1, w in D.VAOS["O_P"] if p0 < 226.5 < p1 + 0.3):
            cachorro(mm, F, F.s(v, 1), 226.05, 226.45, 0.50, 0.26, 1)
    # ---- gárgulas
    for nome, c, z in D.GARGULAS:
        F = fach[nome]
        s = F.s(c, next(f[5] for f in D.FACHADAS if f[0] == nome))
        mm.perfil(F, s - 0.13, s + 0.13, [(0, z - 0.3), (0.30, z - 0.16), (0.55, z - 0.12), (0.55, z + 0.06), (0, z + 0.06)], "paco_misula")

    caixas(m, mv, mm, mt, fach, puv, med)
    guaritas(mm, mt, puv)
    med["chamines_altura"] = fustes(m, mm, fach, chamines, pai, U, V)

    from .paco_patio import patio
    patio(ns, med, evitar, n_merl)
    esc = ESCALAS
    m.objeto("Paco_Corpo", "paco", pai, esc)
    mv.objeto("Paco_Vaos", "paco", pai, esc)
    mm.objeto("Paco_Remates", "paco", pai, esc)
    mt.objeto("Paco_Telhados", "paco", pai, esc)
    med["vaos"] = n_vaos
    med["merloes_fora"] = n_merl
    return med


def caixas(m, mv, mm, mt, fach, puv, med):
    """Caixas salientes dos cunhais SE e NE (paredes de cantaria sobre cachorros de dois rolos, telhado de uma água) e as
    duas das reentrâncias (cachorros de quatro rolos)."""
    P = lambda u, v, z: (*puv(u, v), z - ZREF)
    for nome, ut, uf, ue, v0, v1, zp, zb, zc, jan, topo, nc in D.CAIXAS_CANTO:
        E = Fachada(puv, (ue, v0), (ue, v1))
        furos = [vao(mv, E, "janelinha", v - v0, 240.4, 241.6, 0.5) for v in jan]
        m.poli(E, box(0, zp, E.L, zb).difference(unary_union(furos)), "paco_silharia")
        zpar = 240.4 if nome == "SE" else 240.6
        for a, b, lado in (((ut, v0), (ue, v0), "S"), ((ue, v1), (ut, v1), "N")):
            F = Fachada(puv, a, b)
            L = F.L
            sf = uf - ut if lado == "S" else ue - uf  # s da fachada
            sai = [(sf, zp), (L, zp), (L, zb), (0, zc), (0, zpar), (sf, zpar)] if lado == "S" else [(0, zp), (sf, zp), (sf, zpar), (L, zpar), (L, zc), (0, zb)]
            g = Polygon(sai)
            if topo == lado:
                fu = vao(mv, F, "janelinha", (sf + 0.1) if lado == "S" else sf - 0.1, 240.55, 241.75, 0.7)
                g = g.difference(fu)
            m.poli(F, g, "paco_silharia")
        F = Fachada(puv, (ut, v1), (ut, v0))
        zt = {"SE": 240.1, "NE": 240.3}[nome]
        m.poli(F, box(0, zt, F.L, zc), "paco_silharia")
        m.face([P(uf, v0, zp), P(uf, v1, zp), P(ue, v1, zp), P(ue, v0, zp)], "paco_silharia")  # fundo entre cachorros
        # telhado de uma água com beirado de 15 cm
        k = (zc - zb) / (ue - ut)
        be = 0.18
        a0, a1, b0, b1 = ut - 0.10, ue + be, v0 - 0.12, v1 + 0.12
        za, ze = zc + 0.10 + k * 0.10, zb + 0.10 - k * be
        mt.face([P(a0, b0, za), P(a1, b0, ze), P(a1, b1, ze), P(a0, b1, za)], "telha_paco_escura")
        mt.face([P(a0, b1, za - 0.12), P(a1, b1, ze - 0.12), P(a1, b0, ze - 0.12), P(a0, b0, za - 0.12)], "paco_laje")
        for q0, q1, z0, z1 in (((a0, b0), (a1, b0), za, ze), ((a1, b0), (a1, b1), ze, ze), ((a1, b1), (a0, b1), ze, za), ((a0, b1), (a0, b0), za, za)):
            mt.face([P(*q0, z0 - 0.12), P(*q1, z1 - 0.12), P(*q1, z1), P(*q0, z0)], "paco_laje")
        G = Fachada(puv, (uf, v0), (uf, v1))
        for i in range(nc):
            cachorro(mm, G, 0.2 + i * (G.L - 0.4) / (nc - 1), 237.0, zp, ue - uf - 0.04, 0.36, 2)
    med["caixas"] = [c[0] for c in D.CAIXAS_CANTO] + [c[0] for c in D.CAIXAS_REENTRANCIA]
    for nome, v0, v1, cac, jan in D.CAIXAS_REENTRANCIA:
        F = fach[nome]
        s0, s1 = F.s(v0, 1), F.s(v1, 1)
        sai, zp, zb, zc = D.SALIENCIA_REENTRANCIA, 234.4, 236.85, 237.25
        E = Fachada(puv, F.auv + (F.buv - F.auv) * s0 / F.L + np.array([sai, 0]), F.auv + (F.buv - F.auv) * s1 / F.L + np.array([sai, 0]))
        furos = [vao(mv, E, "janelinha", v - v0, 235.8, 236.6, 0.5) for v in jan]
        m.poli(E, box(0, zp, E.L, zb).difference(unary_union(furos)), "paco_silharia")
        for s, inv in ((s0, True), (s1, False)):
            q = [F.P(s, zp, 0), F.P(s, zp, sai), F.P(s, zb, sai), F.P(s, zc, 0)]
            m.face(q if inv else q[::-1], "paco_silharia")
        m.face([F.P(s0, zp, 0), F.P(s1, zp, 0), F.P(s1, zp, sai), F.P(s0, zp, sai)], "paco_silharia")
        k = (zc - zb) / sai
        a, b = s0 - (0.1 if s0 > 0.2 else 0), s1 + (0.1 if s1 < F.L - 0.2 else 0)
        mt.perfil(F, a, b, [(0, zc + 0.02), (sai + 0.2, zb - 0.2 * k + 0.02), (sai + 0.2, zb - 0.2 * k + 0.13), (0, zc + 0.14)], "paco_laje", "telha_paco_escura")
        for v in cac:
            cachorro(mm, F, F.s(v, 1), 232.4, zp, sai - 0.05, 0.34, 4)


def guaritas(mm, mt, puv):
    """Corpo cilíndrico de granito e cone de telha laranja de abas viradas (010, 094, 123)."""
    base = {"SO": 240.0, "NO": 239.6, "SE": 240.1, "NE": 240.3}
    for nome, u, v, zt, zc, r in D.GUARITAS:
        c = np.asarray(puv(u, v), float)
        mm.torno(c, [(r, base[nome] - (0.6 if nome == "NO" else 0)), (r, zc - 0.12), (r + 0.10, zc - 0.05), (r + 0.10, zc + 0.02)], "paco_guarita", 20, fundo=True)
        h = zt - zc
        k = r + 0.32
        perf = [(k, zc - 0.10), (k * 0.86, zc + 0.10 * h), (k * 0.70, zc + 0.24 * h), (k * 0.45, zc + 0.52 * h), (k * 0.20, zc + 0.80 * h), (0.0, zt)]
        mt.torno(c, perf, "telha_guarita", 20, voltas=1.2, fundo=True)


def fustes(m, mm, fach, chamines, pai, U, V):
    """As 39 chaminés: fuste de tijolo Ø 0,88 com cintas das fiadas em relevo, colar e capelo boleado de granito."""
    mc = Peca(U, V)
    corpos = {k: Polygon(c[0]) for k, c in D.CORPOS.items()}
    alt = []
    for n, u, v, _ in D.CHAMINES:
        c, zt = chamines[n]
        k = next((k for k, p in corpos.items() if p.buffer(0.01).contains(shapely.Point(u, v))), None)
        nome_pedra = D.CHAMINES_PEDRA.get(n)
        zf = D.CORPOS[k][1] if k else 239.0
        r = 0.44
        z0 = zf - 0.1
        ar = None
        if k:
            _, zc_, (cume, (a0, b0, a1, b1), inc, _) = D.CORPOS[k]
            d = max(abs(u - min(max(u, a0), a1)), abs(v - min(max(v, b0), b1)))
            za = cume - d * math.tan(math.radians(inc))
            if za > zf + 0.5:  # nasce no meio da água, com rufo claro à volta
                z0 = za - 0.9
                ar = za
        if nome_pedra:
            z0 = 239.2
        zc = zt - 0.46
        # o fuste engrossa e afina 1 cm em cada 0,5 m: as fiadas não são de torno (131)
        zz = np.arange(z0, zc - 0.2, 1.1)
        rr = np.random.default_rng(n).uniform(-0.012, 0.012, len(zz))
        perf = [(r + e, z) for e, z in zip(rr, zz)] + [(r, zc)]
        mc.torno(c, perf, "paco_tijolo", 16, voltas=3)
        mc.torno(c, [(r, zc), (0.52, zc + 0.03), (0.52, zc + 0.14), (0.47, zc + 0.17), (0.42, zc + 0.30), (0.28, zc + 0.41), (0.0, zt)], "paco_capelo", 16)
        if ar:
            t = math.tan(math.radians(D.CORPOS[k][2][2]))
            mc.torno(c, [(r + 0.03, ar - 0.9), (r + 0.03, ar + 0.35)], "paco_rufo", 16)
            # saia de zinco deitada na água, do lado de baixo da chaminé
            (a0, b0, a1, b1) = D.CORPOS[k][2][1]
            q = np.array([u - min(max(u, a0), a1), v - min(max(v, b0), b1)])
            q = np.array([np.sign(q[0]), 0]) if abs(q[0]) > abs(q[1]) else np.array([0, np.sign(q[1])])
            e_ = q[0] * U + q[1] * V
            f_ = np.array([-e_[1], e_[0]])
            pt = lambda x, y: (*(c + e_ * x + f_ * y), ar - x * t + 0.05 - ZREF)
            mc.face([pt(-0.55, -0.62), pt(0.85, -0.62), pt(0.85, 0.62), pt(-0.55, 0.62)], "paco_rufo")
        if nome_pedra:  # fuste de baixo em cantaria sobre duas mísulas
            F = fach[nome_pedra]
            s = F.s(u, 0)
            sai = 0.62
            m.bloco(F, s - 0.62, s + 0.62, 233.7, 238.4, 0, sai, "paco_silharia", "fbed")
            mc.torno(c, [(0.52, 238.4), (0.52, 239.1), (0.45, 239.35)], "paco_guarita", 16)
            P = F.P
            A = [P(s - 0.62, 238.4, sai), P(s + 0.62, 238.4, sai), P(s + 0.62, 238.4, 0), P(s - 0.62, 238.4, 0)]
            B = [P(s - 0.40, 239.0, 0.40), P(s + 0.40, 239.0, 0.40), P(s + 0.40, 239.0, 0), P(s - 0.40, 239.0, 0)]
            for i in (0, 1, 3):
                j = (i + 1) % 4
                m.face([A[i], A[j], B[j], B[i]], "paco_silharia")
            m.face(B, "paco_silharia")
            for x in (-0.46, 0.46):
                cachorro(mm, F, s + x, 233.0, 233.7, sai - 0.04, 0.28, 2)
        alt.append(round(zt - z0, 1))
    mc.objeto("Paco_Chamines", "paco", pai, ESCALAS)
    return [min(alt), max(alt)]
