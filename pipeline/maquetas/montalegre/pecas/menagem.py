"""Torre de menagem: corpo, embasamento com ressalto, patamar com moldura, coroamento, balcões, guaritas, telhado e escada
corten. Alturas pelas condições (h = fração do chão, 1012,6, às pontas) e medidas nas câmaras das vistas V04 e V09."""
from pecas.torre_comum import *  # noqa: F401,F403

T = Torre("menagem")
Z_ADARVE, Z_SILL, Z_OMBRO, Z_PONTA = 1037.53, 1038.38, 1038.95, 1039.72
Z_CHAO = 1012.6
Z_PLAT = 1018.75       # patamar: 1018,6 na V04 e 1018,9 na V09 (a 0.8 estimava 1017,60, um metro abaixo)
D_PLAT = 1.25
S_PLAT_E = 1.5         # fim do patamar a nascente, onde arranca a escada
Z_RESS = 1014.9        # ressalto do embasamento (V09)
Z_MIS, Z_PISO = 1032.5, 1033.8     # base das mísulas (h 0,73) e piso dos balcões (foto 11, à escala dos merlões)
Z_PAR, Z_BP = 1035.1, 1036.1      # parapeito e pontas dos balcões e das guaritas
# centro e saliência dos balcões, medidos na nuvem (não há a poente)
BALCOES = {"-v": (0.0, 1.2), "+u": (0.25, 0.92), "+v": (-0.2, 0.75)}


def H(h):
    return Z_CHAO + h * (Z_PONTA - Z_CHAO)


def X(x):
    return (x - 0.5) * 12.1


def fenda(x, h, alt=1.15, dup=False):
    z = H(h) - alt / 2
    if dup:
        return [dict(tipo="fenda", s=X(x) + d, z=z, h=alt, w=0.12) for d in (-0.17, 0.17)]
    return [dict(tipo="fenda", s=X(x), z=z, h=alt)]


VAOS = {
    "-v": [dict(tipo="porta", s=-0.3, z=Z_PLAT + 0.03, h=2.5, w=1.05, larg=0.75, n=7)] + fenda(0.60, 0.67) + fenda(0.27, 0.60) + fenda(0.59, 0.42),
    "-u": fenda(0.45, 0.70) + fenda(0.52, 0.40),
    "+v": fenda(0.48, 0.27, 1.5) + fenda(0.58, 0.45),
    "+u": fenda(0.42, 0.68, 1.3, True) + fenda(0.60, 0.25),
}
SALIENTES = {"-u": [(0.33, 0.66), (0.70, 0.64), (0.72, 0.72), (0.18, 0.43), (0.30, 0.32)], "+u": [(0.20, 0.36), (0.21, 0.317), (0.38, 0.42)]}
GARGULAS = {"-v": [(0.2, 0.895), (0.76, 0.895)], "+u": [(0.24, 0.895), (0.74, 0.895)]}


def merlao(m, base, z0):
    m.prisma(base, z0, Z_OMBRO, "menagem_merloes", topo=False)
    m.piramide(base, Z_OMBRO, Z_PONTA, "menagem_merloes")


def coroamento(m):
    esp, w = 0.62, 0.82
    pano_interior(m, T, esp, Z_ADARVE, Z_SILL, "menagem_parapeito")
    anel(m, T, 0.0, esp, Z_SILL, "menagem_parapeito")
    for f, meia in T.faces().values():
        passo = (2 * meia - w) / 8
        for j in range(8):
            s = -meia + w / 2 + j * passo
            d = w if j == 0 else esp
            merlao(m, [f.xy(s - w / 2, 0), f.xy(s + w / 2, 0), f.xy(s + w / 2, -d), f.xy(s - w / 2, -d)], Z_SILL)


def balcao(m, f, s, sal, w=2.4, esp=0.26):
    for ds in (-w / 2 + 0.2, 0.0, w / 2 - 0.2):
        misula(m, f, s + ds, Z_PISO, 0.4, sal, "menagem_misulas", alt=(Z_PISO - Z_MIS) / 3)
    B = "menagem_balcoes"
    # lintel sobre as mísulas, parapeito com fendinha e as três pontas (frente e lados)
    ff = Plano(f.xy(s, sal), f.t, f.n)
    pts = [(-w / 2, Z_PISO), (w / 2, Z_PISO), (w / 2, Z_BP)]
    lp = w / 3
    pts = [(-w / 2, Z_PISO), (w / 2, Z_PISO)]
    for c in (lp, 0.0, -lp):   # da direita para a esquerda: ombro, ponta, ombro, baixo da ameia
        pts += [(c + lp / 2 - (0.0 if c > 0 else 0.13), Z_PAR), (c + lp / 2 - (0.0 if c > 0 else 0.13), Z_PAR + 0.35), (c, Z_BP), (c - lp / 2 + (0.0 if c < 0 else 0.13), Z_PAR + 0.35),
                (c - lp / 2 + (0.0 if c < 0 else 0.13), Z_PAR)]
    pol = shapely.Polygon(pts).buffer(0)
    c = [tuple(p) for p in np.array(pol.exterior.coords)[:-1]]
    furo = retangulo(-0.06, 0.06, Z_PISO + 0.45, Z_PISO + 0.95)
    m.painel(ff, c, [furo], B)
    m.bordo(ff, furo, -esp, 0, B, dentro=True)
    m.bordo(ff, c, -esp, 0, B)
    fd = Plano(f.xy(s, sal - esp), -f.t, -f.n)
    m.painel(fd, [(-a, z) for a, z in c], [furo], B)
    for sg in (-1, 1):
        a, b = sorted((s + sg * w / 2, s + sg * (w / 2 - esp)))
        m.caixa_face(f, a, b, -0.02, sal - esp, Z_PISO, Z_PAR + 0.12, B, fundo=True)
    # fundo do matacães: vazio escuro entre as mísulas
    m.poli([f.p(s - w / 2 + esp, 0.0, Z_PISO + 0.02), f.p(s + w / 2 - esp, 0.0, Z_PISO + 0.02), f.p(s + w / 2 - esp, sal - esp, Z_PISO + 0.02), f.p(s - w / 2 + esp, sal - esp, Z_PISO + 0.02)],
           (0, 0, -1), "vao_fundo")
    m.poli([f.p(s - w / 2 + esp, 0.0, Z_PISO + 0.03), f.p(s + w / 2 - esp, 0.0, Z_PISO + 0.03), f.p(s + w / 2 - esp, sal - esp, Z_PISO + 0.03), f.p(s - w / 2 + esp, sal - esp, Z_PISO + 0.03)],
           (0, 0, 1), "menagem_adarve")


def guarita(m, iu, iv, R=1.12, esp=0.24):
    """Corpo semicircular em diagonal no cunhal, sobre três mísulas em degraus, com dois merlõezinhos pontiagudos."""
    cn = T.W(iu * T.mu, iv * T.mv)
    dg = unit(T.eu * iu + T.ev * iv)
    c = cn - dg * 0.32
    a0 = math.atan2(dg[1], dg[0])
    G = "menagem_guaritas"
    ang = np.linspace(a0 - 2.05, a0 + 2.05, 21)
    P = lambda a, r, z: (c[0] + r * math.cos(a), c[1] + r * math.sin(a), z)  # noqa: E731
    pontas = {a0 - 0.80: 0, a0 + 0.80: 0}
    for a, b in zip(ang[:-1], ang[1:]):
        m.face([P(a, R, Z_PISO), P(b, R, Z_PISO), P(b, R, Z_PAR), P(a, R, Z_PAR)], G, uv=[(a * R, Z_PISO), (b * R, Z_PISO), (b * R, Z_PAR), (a * R, Z_PAR)])
        m.face([P(b, R - esp, Z_PISO), P(a, R - esp, Z_PISO), P(a, R - esp, Z_PAR), P(b, R - esp, Z_PAR)], G)
        m.face([P(a, R, Z_PAR), P(b, R, Z_PAR), P(b, R - esp, Z_PAR), P(a, R - esp, Z_PAR)], G)
        m.poli([P(a, R - esp, Z_PISO + 0.31), P(b, R - esp, Z_PISO + 0.31), (*c, Z_PISO + 0.31)], (0, 0, 1), "menagem_adarve")
        m.poli([P(a, R - esp, Z_PISO + 0.29), P(b, R - esp, Z_PISO + 0.29), (*c, Z_PISO + 0.29)], (0, 0, -1), "vao_fundo")
    for a in pontas:
        t = 0.30 / R
        q = [P(a - t, R, 0)[:2], P(a + t, R, 0)[:2], P(a + t, R - esp, 0)[:2], P(a - t, R - esp, 0)[:2]]
        m.prisma(q, Z_PAR, Z_PAR + 0.35, G, topo=False)
        m.piramide(q, Z_PAR + 0.35, Z_BP - 0.05, G)
    # três mísulas com vão escuro entre elas: a do cunhal na diagonal e uma em cada face (foto 24); por cima, laje curva
    alt = (Z_PISO - Z_MIS) / 3
    misula(m, Plano(c, np.array([-dg[1], dg[0]]), dg), 0.0, Z_PISO, 0.34, R - 0.04, "menagem_misulas", alt=alt)
    for f, _ in T.faces().values():
        s = float((cn - f.o) @ f.t)
        if abs((cn - f.o) @ f.n) < 1e-6:
            misula(m, f, s - math.copysign(0.86, s), Z_PISO, 0.32, 0.74, "menagem_misulas", alt=alt)
    for a, b in zip(ang[:-1], ang[1:]):
        re, ri, z0, z1 = R + 0.07, R - 0.42, Z_PISO, Z_PISO + 0.2
        m.face([P(a, re, z0), P(b, re, z0), P(b, re, z1), P(a, re, z1)], "menagem_misulas", uv=[(a * re, z0), (b * re, z0), (b * re, z1), (a * re, z1)])
        m.face([P(b, re, z0 - 0.0), P(a, re, z0 - 0.0), P(a, ri, z0 - 0.0), P(b, ri, z0 - 0.0)], "menagem_misulas")
        m.face([P(a, re, z1), P(b, re, z1), P(b, R - 0.01, z1 + 0.05), P(a, R - 0.01, z1 + 0.05)], "menagem_misulas")
        m.face([P(b, ri, z0), P(a, ri, z0), P(a, ri, z0 + 0.3), P(b, ri, z0 + 0.3)], "vao_fundo")


def embasamento(m):
    z0 = 1011.2
    fs = T.faces()
    f = fs["-v"][0]
    E = "menagem_embasamento"
    P = "menagem_patamar"
    # patamar a sul, do cunhal poente à escada, com moldura de duas fiadas que dá a volta às pontas
    m.caixa_face(f, -6.05, S_PLAT_E, -0.05, D_PLAT, z0, Z_PLAT - 0.66, P, topo=False)
    for a, b, d in ((0.66, 0.40, 0.13), (0.40, 0.24, 0.04), (0.24, 0.0, 0.25)):
        m.caixa_face(f, -6.05 - d, S_PLAT_E + d, -0.05, D_PLAT + d, Z_PLAT - a, Z_PLAT - b, "menagem_cornija", topo=True, fundo=True)
    # ressalto: soco 15 cm saliente com o topo em chanfro, em toda a volta (a sul segue a frente do patamar)
    for q in (T.rect(T.mu, T.mv), [f.xy(-6.05, 0), f.xy(S_PLAT_E, 0), f.xy(S_PLAT_E, D_PLAT), f.xy(-6.05, D_PLAT)]):
        a = np.array(shapely.Polygon(q).buffer(0.21, join_style="mitre").exterior.coords)[:-1]
        b = np.array(shapely.Polygon(q).buffer(-0.02, join_style="mitre").exterior.coords)[:-1]
        a, b = ccw(a), ccw(b)
        k = [int(np.argmin([np.hypot(*(np.subtract(p, r))) for r in b])) for p in a]
        m.prisma(a, z0, Z_RESS - 0.16, E, topo=False)
        for i in range(len(a)):
            j = (i + 1) % len(a)
            m.face([(*a[i], Z_RESS - 0.16), (*a[j], Z_RESS - 0.16), (*b[k[j]], Z_RESS), (*b[k[i]], Z_RESS)], E)


def escada():
    """Escada de aço de um lanço: chapas de guarda cheias, em dente de serra por baixo, e a guarda do patamar da 0.8."""
    m = Malha(["corten_escada", "corten_escuro"])
    f, _ = T.faces()["-v"]
    s_pe, s_topo = 5.75, S_PLAT_E
    z_pe = cota(*f.xy(s_pe + 0.3, 0.7))
    n = int(round((Z_PLAT - z_pe) / 0.185))
    e, run = (Z_PLAT - z_pe) / n, (s_pe - s_topo) / n
    d0, d1 = 0.08, 1.28
    for i in range(n):
        sa, zt = s_pe - i * run, z_pe + (i + 1) * e
        m.caixa_face(f, sa - run, sa + 0.03, d0, d1, zt - 0.045, zt, 0, fundo=True)
        m.caixa_face(f, sa - 0.03, sa, d0, d1, zt - e, zt - 0.045, 1)
    for d in (d0, d1 + 0.025):
        c = []
        for i in range(n):
            sa = s_pe - i * run
            c += [(sa, z_pe + i * e - 0.1), (sa, z_pe + (i + 1) * e - 0.1)]
        c += [(s_topo, Z_PLAT - 0.1), (s_topo - 0.05, Z_PLAT - 0.1), (s_topo - 0.05, Z_PLAT + 1.0), (s_topo + 0.25, Z_PLAT + 1.0), (s_pe + 0.05, z_pe + 1.0), (s_pe + 0.05, z_pe - 0.1)]
        c = [tuple(p) for p in np.array(shapely.Polygon(c).buffer(0).exterior.coords)[:-1]]
        m.laje(f, c, d - 0.025, d, 0, tras=True)
    # guarda do patamar tal como na 0.8: frente até para lá da porta e retorno à parede
    dg, sw = d1 + 0.025, -1.6
    m.caixa_face(f, sw, s_topo - 0.05, dg - 0.025, dg, Z_PLAT - 0.02, Z_PLAT + 1.0, 0, fundo=True)
    m.caixa_face(f, sw, sw + 0.025, 0.0, dg - 0.025, Z_PLAT - 0.02, Z_PLAT + 1.0, 0, fundo=True)
    m.caixa_face(f, sw, s_topo - 0.05, dg - 0.06, dg, Z_PLAT + 0.985, Z_PLAT + 1.0, 1, fundo=True)
    # sapata de pedra ao pé (V09)
    m.caixa_face(f, s_pe - 0.35, s_pe + 0.3, d0 - 0.05, d1 + 0.15, z_pe - 0.5, z_pe + 0.02, "menagem_patamar")
    m.objeto("escada_aco", "escada_torre", GRUPOS["Torre"])
    MEDIDAS["escada_torre"] = {"degraus": n, "pe": round(z_pe, 2), "patamar": Z_PLAT, "espelho": round(e, 3)}


def cobertura():
    m = Malha([])
    # passadiço de ripado à volta, telhado, casota de zinco com porta a sul, mastro
    anel(m, T, 0.62, 1.95, Z_ADARVE - 0.03, "vao_fundo")
    ripado(m, T, 0.62, 1.93, Z_ADARVE - 0.02, "menagem_ripado")
    telhado(m, T, 1.95, Z_ADARVE + 0.1, 1039.6, "telha_menagem")
    q = [T.W(-1.75, -4.35), T.W(-0.25, -4.35), T.W(-0.25, -1.0), T.W(-1.75, -1.0)]
    m.prisma(q, Z_ADARVE, 1040.05, "zinco")
    f = Plano(T.W(-1.0, -4.35), T.eu, -T.ev)
    m.caixa_face(f, -0.42, 0.42, 0.0, 0.03, Z_ADARVE + 0.05, Z_ADARVE + 2.05, "vao_fundo")
    for a, b in zip(q, q[1:] + q[:1]):   # juntas verticais
        L = float(np.hypot(*(b - a)))
        for s in np.arange(0.25, L, 0.42):
            p = a + (b - a) * s / L
            m.barra((*p, Z_ADARVE + 0.3), (*p, 1040.05), 0.02, "zinco", k=4)
    m.objeto("torre_telhado", "torre", GRUPOS["Torre"])
    b = Malha(["mastro", "bandeira_verde", "bandeira_vermelha", "bandeira_amarela"])
    p, d = T.W(-0.55, -4.1), unit(T.eu)
    b.cilindro(p, 0.045, 1040.0, 1043.8, 0, k=8)
    for u0, u1, mt in ((0, 0.6, 1), (0.6, 1.5, 2)):
        a, c = p + d * u0, p + d * u1
        b.face([(*a, 1042.7), (*c, 1042.7), (*c, 1043.7), (*a, 1043.7)], mt)
        b.face([(*a, 1043.7), (*c, 1043.7), (*c, 1042.7), (*a, 1042.7)], mt)
    c = p + d * 0.6
    n = np.array([d[1], -d[0]])
    for sg in (1, -1):
        q = [(*(c + d * 0.16 * math.cos(a) + n * 0.006 * sg), 1043.2 + 0.16 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
        b.poli(q, (*(n * sg), 0), 3)
    b.objeto("bandeira", "torre", GRUPOS["Torre"], uv=None)


def tufos():
    """Tufos de erva nas juntas do alto da face poente (foto 18): molhos de lâminas a sair da pedra."""
    m, r = Malha(["tufo", "musgo"]), np.random.default_rng(18)
    f = T.faces()["-u"][0]
    for x, h, t in ((0.24, 0.93, 0.35), (0.27, 0.86, 0.28), (0.63, 0.90, 0.40), (0.66, 0.83, 0.34), (0.55, 0.75, 0.42), (0.80, 0.80, 0.45), (0.42, 0.88, 0.25), (0.86, 0.68, 0.30)):
        p = np.array(f.p(X(x), 0.0, H(h)))
        for _ in range(26):
            d = f.n * r.uniform(0.35, 1.0) + f.t * r.normal(0, 0.8)
            q = p + np.array([*(f.t * r.normal(0, 0.10)), r.normal(0, 0.06)])
            e = q + np.array([*(d * t * r.uniform(0.4, 0.8)), t * r.uniform(-0.5, 0.7)])
            lado = np.array([*(f.t * 0.02), 0.012])
            m.face([q - lado, q + lado, e], "tufo")
    # almofadas de musgo e líquen ocre nas juntas do terço alto e à volta da guarita sul (foto 18)
    for x, h, t in ((0.25, 0.90, 0.30), (0.26, 0.855, 0.24), (0.36, 0.875, 0.16), (0.42, 0.865, 0.15), (0.58, 0.905, 0.17), (0.78, 0.885, 0.30), (0.82, 0.875, 0.24), (0.77, 0.845, 0.20), (0.78, 0.80, 0.24),
                    (0.80, 0.765, 0.18), (0.88, 0.79, 0.30), (0.89, 0.755, 0.28), (0.87, 0.70, 0.20), (0.33, 0.82, 0.14), (0.93, 0.90, 0.18), (0.90, 0.86, 0.16), (0.47, 0.80, 0.13), (0.15, 0.80, 0.16)):
        for _ in range(4):
            c = np.array(f.p(X(x) + r.normal(0, t * 0.7), -0.01, H(h) + r.normal(0, t * 0.35)))
            a, b, k = t * r.uniform(0.35, 0.8), t * r.uniform(0.2, 0.45), 7
            an = np.linspace(0, 2 * math.pi, k, endpoint=False)
            orla = [c + np.array([*(f.t * a * math.cos(v)), b * math.sin(v)]) * r.uniform(0.75, 1.2) for v in an]
            top = c + np.array([*(f.n * t * 0.30), -b * 0.2])
            for i in range(k):
                m.face([orla[i], orla[(i + 1) % k], top], "musgo")
    m.objeto("menagem_tufos", "torre", GRUPOS["Torre"], uv=None)


def construir():
    m = Malha([])
    corpo(m, T, 1011.2, Z_SILL, VAOS, {"*": "menagem_pedra", "+v": "menagem_pedra_norte", "-u": "menagem_pedra_poente"}, "menagem_aduelas", "menagem_intradorso")
    embasamento(m)
    coroamento(m)
    fs = T.faces()
    for n, (s, sal) in BALCOES.items():
        balcao(m, fs[n][0], s, sal)
    for iu in (-1, 1):
        for iv in (-1, 1):
            guarita(m, iu, iv)
    for n, l in SALIENTES.items():
        for x, h in l:
            saliente(m, fs[n][0], X(x), H(h), "menagem_salientes")
    for n, l in GARGULAS.items():
        for x, h in l:
            saliente(m, fs[n][0], X(x), H(h), "menagem_salientes", gargula=True)
    m.objeto("torre_menagem", "torre", GRUPOS["Torre"], chao=True,
             planos=grelha_torre(T, ("menagem_pedra",), 0.45, 1.3, 1012, Z_SILL) + grelha_torre(T, ("menagem_embasamento",), 1.2, 1.5, 1011, Z_RESS)
             + grelha_torre(T, ("menagem_pedra_norte", "menagem_pedra_poente"), 0.24, 0.45, 1012, Z_SILL))
    cobertura()
    tufos()
    escada()
    MEDIDAS["torre"] = {"lado_u": 2 * T.mu, "lado_v": 2 * T.mv, "adarve": Z_ADARVE, "pontas": Z_PONTA, "merloes_por_face": 9, "balcoes": 3, "guaritas": 4, "porta": Z_PLAT}
