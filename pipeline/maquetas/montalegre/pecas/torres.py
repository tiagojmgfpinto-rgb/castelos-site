"""As três torres do sul: sueste (sete merlões em ogiva por face), sul e sudoeste (parapeito liso e telhado recuado)."""
from pecas.torre_comum import *  # noqa: F401,F403


def ogiva(w, z0, z1, k=5):
    """Contorno (s, z) da coroa em arco apontado, da direita para a esquerda."""
    return quebrado(0.0, w, z0, z0 + 0.18, z1, k)


def merlao_ogiva(m, f, s, w, esp, z0, zp):
    """Fuste, ressalto moldurado e coroa em ogiva extrudida na espessura do parapeito."""
    zr = z0 + 0.27
    q = lambda g: [f.xy(s - w / 2 - g, g), f.xy(s + w / 2 + g, g), f.xy(s + w / 2 + g, -esp - g), f.xy(s - w / 2 - g, -esp - g)]  # noqa: E731
    m.prisma(q(-0.05), z0, zr, "se_merloes", topo=False)
    m.prisma(q(0.035), zr, zr + 0.09, "se_ressalto", fundo=True)
    g = Plano(f.xy(s, 0.0), f.t, f.n)
    m.laje(g, ogiva(w, zr + 0.09, zp), -esp, 0.0, "se_merloes", tras=True)


def merlao_canto(m, f, meia, w, z0, zp):
    """Merlão do cunhal: planta quadrada, a mesma ogiva nas duas direções."""
    zr = z0 + 0.27
    c = f.xy(-meia + w / 2, -w / 2)
    q = lambda r: [c + f.t * a * r + f.n * b * r for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]  # noqa: E731
    m.prisma(q(w / 2 - 0.05), z0, zr, "se_merloes", topo=False)
    m.prisma(q(w / 2 + 0.035), zr, zr + 0.09, "se_ressalto", fundo=True)
    o = [p for p in ogiva(w, zr + 0.09, zp, 6)[1:] if p[0] >= -1e-6]
    for (r0, za), (r1, zb) in zip(o[:-1], o[1:]):
        a, b = q(r0), q(max(r1, 0.0))
        for i in range(4):
            j = (i + 1) % 4
            p = [(*a[i], za), (*a[j], za)] + ([(*b[j], zb), (*b[i], zb)] if r1 > 1e-3 else [(*c, zb)])
            m.poli(p, (*((a[i] + a[j]) / 2 - c), 0.2), "se_merloes")


def porta_pequena():
    """Eixo da porta pequena do pátio (V10: x 1,7) na face norte da torre sueste."""
    f, _ = Torre("se").faces()["-u"]
    s = float((np.array([1.68, -41.6]) - f.o) @ f.t)
    return f, s, cota(*f.xy(s, 1.6)) + 0.12


def sueste():
    T = Torre("se")
    zs, zp, esp = 1028.45, 1029.80, 0.5
    m = Malha([])
    _, sp, zq = porta_pequena()
    fd = lambda s, z, h=1.1: dict(tipo="fenda", s=s, z=z - h / 2, h=h)  # noqa: E731
    V = {"-u": [dict(tipo="porta_misulas", s=-0.4, z=1020.02, h=2.0, w=1.0, folha=0.35), dict(tipo="porta", s=sp, z=zq, h=1.9, w=0.95, larg=0.3), fd(-1.95, 1024.1), fd(1.6, 1024.1)],
         "+u": [fd(-1.7, 1023.75), fd(2.2, 1023.75), fd(0.5, 1019.4)],
         "+v": [fd(-0.2, 1023.9), fd(0.3, 1020.0)], "-v": [fd(-0.15, 1023.95), fd(0.0, 1019.55)]}
    corpo(m, T, 1008.8, zs, V, {"*": "se_pedra"}, "se_aduelas", "torres_intradorso")
    fs = T.faces()
    f = fs["-u"][0]
    leque(m, f, -0.4, 1022.06, 0.40, 1.02, "se_aduelas")   # arco de descarga em leque
    for s in (-3.8, 3.4):
        saliente(m, f, s, 1027.2, "se_salientes", gargula=True)
    pano_interior(m, T, esp, 1027.4, zs, "se_pedra")
    anel(m, T, 0.0, esp, zs, "se_adarve")
    w, wc = 0.84, 0.98
    for g, meia in fs.values():
        merlao_canto(m, g, meia, wc, zs, zp)
        a, b = -meia + wc, meia - wc
        for j in range(5):
            merlao_ogiva(m, g, a + (b - a) * (j + 0.5 + (j - 2) * 0.09) / 5, w, esp, zs, zp)
    m.objeto("torre_se", "torre_se", GRUPOS["Torres"], planos=grelha_torre(T, ("se_pedra",), 0.5, 1.3, 1009, zs), chao=True)
    t = Malha([])
    anel(t, T, esp, 1.4, 1027.5, "gravilha")
    rufo(t, T, esp, 1027.5)
    telhado(t, T, 1.33, 1027.62, 1029.4, "telha_se")
    # alçapão de corten, deitado na água de sul (foto 11)
    za = lambda u: 1027.62 + 1.78 * (T.mu - 1.33 - abs(u)) / (T.mu - 1.33)  # noqa: E731
    q = [(1.45, 0.5), (2.35, 0.5), (2.35, 1.2), (1.45, 1.2)]
    t.prisma([T.W(*v) for v in q], [za(v[0]) - 0.1 for v in q], [za(v[0]) + 0.17 for v in q], "rufo_corten")
    q = [(1.40, 0.45), (2.42, 0.45), (2.42, 1.25), (1.40, 1.25)]
    t.prisma([T.W(*v) for v in q], [za(v[0]) + 0.17 for v in q], [za(v[0]) + 0.21 for v in q], "corten", fundo=True)
    t.objeto("telhado_se", "torre_se", GRUPOS["Torres"])


def rufo(t, T, esp, za, alt=0.2):
    """Rufo de chapa corten ao pé do parapeito, por dentro, com a gravilha a encostar-lhe (fotos 10 e 11)."""
    pano_interior(t, T, esp + 0.035, za - 0.02, za + alt, "rufo_corten")
    anel(t, T, esp - 0.01, esp + 0.035, za + alt, "rufo_corten")


def lisa(nome, zs, esp, za, faixa, zc, vaos, extra):
    T = Torre(nome)
    m = Malha([])
    corpo(m, T, 1007.6, zs, vaos, {"*": nome + "_pedra"}, nome + "_aduelas", "torres_intradorso")
    pano_interior(m, T, esp, za, zs, nome + "_pedra")
    anel(m, T, 0.0, esp, zs, nome + "_parapeito")
    extra(m, T)
    m.objeto("torre_" + nome, "torre_" + nome, GRUPOS["Torres"], planos=grelha_torre(T, (nome + "_pedra",), 0.5, 1.3, 1008, zs), chao=True)
    t = Malha([])
    r = esp + faixa
    anel(t, T, esp, r + 0.06, za, "gravilha")
    rufo(t, T, esp, za)
    telhado(t, T, r, za + 0.08, zc, "telha_" + nome)
    t.objeto("telhado_" + nome, "torre_" + nome, GRUPOS["Torres"])


def _extra_s(m, T):
    f = T.faces()["-v"][0]
    for a, b in ((-0.42, -0.11), (0.11, 0.30)):   # ombreiras claras da janelinha
        m.caixa_face(f, 0.1 + a, 0.1 + b, 0.0, 0.03, 1020.72, 1021.75, "s_ombreiras")
    m.caixa_face(f, -0.15, 0.4, 0.0, 0.03, 1021.75, 1022.0, "s_ombreiras")
    saliente(m, f, -0.1, 1019.35, "s_salientes")
    aduelas_q(m, T.faces()["+v"][0], 0.4, 2.1, 1022.0, 1022.95, 0.42, 0.004, "s_pedra", n=11)


def _extra_so(m, T):
    saliente(m, T.faces()["+u"][0], -1.85, 1017.4, "so_salientes", gargula=True)


def construir():
    sueste()
    lisa("s", 1025.95, 0.5, 1025.05, 0.75, 1026.42,
         {"-v": [dict(tipo="janela", s=0.1, z=1020.75, h=1.0, w=0.22)], "+v": [dict(tipo="porta", s=0.4, z=1019.87, h=2.25, w=1.10, larg=0.35)]}, _extra_s)
    lisa("so", 1023.15, 0.3, 1022.8, 0.12, 1023.8,
         {"+u": [dict(tipo="fenda", s=0.13, z=1021.2, h=1.05)], "+v": [dict(tipo="porta", s=-0.3, z=1019.5, h=1.85, w=0.85, larg=0.3)]}, _extra_so)
    MEDIDAS["torre_se"] = {"merloes_por_face": 7, "pontas": 1029.80}
    MEDIDAS["torre_s"] = {"parapeito": 1025.95}
    MEDIDAS["torre_so"] = {"rebordo": 1023.15}
