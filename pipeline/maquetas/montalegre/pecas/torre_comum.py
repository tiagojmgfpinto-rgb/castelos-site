"""O que as torres têm em comum: corpo com vãos, parapeito, anéis, telhado de quatro águas, mísulas e pedras salientes."""
from pecas.base import *  # noqa: F401,F403
from pecas.base import aduelas as aduelas_q


def vao(m, f, c, prof, lado, fundo, d0=0.0):
    m.bordo(f, c, d0 - prof, d0, lado, dentro=True)
    m.painel(f, c, (), fundo, d=d0 - prof)


def corpo(m, T, z0, z1, vaos, mats, aduela, intradorso):
    """Quatro faces de z0 a z1. vaos[face] = lista de dict(tipo='porta'|'fenda'|'janela', s, z, h, w, ...).
    Portas em arco quebrado, abertas, com 1,1 m de fundura (ou folha=recuo da folha de madeira)."""
    for nome, (f, meia) in T.faces().items():
        furos = []
        for v in vaos.get(nome, []):
            s, z, h, w = v["s"], v["z"], v["h"], v.get("w", 0.14)
            if v["tipo"] == "porta":
                c = quebrado(s, w, z, z + h - w * 0.72, z + h)
                folha = v.get("folha")
                vao(m, f, c, folha or 1.1, intradorso, "porta_madeira" if folha else "vao_fundo")
                aduelas_q(m, f, s, w, z + h - w * 0.72, z + h, v.get("larg", 0.42), 0.03, aduela, n=v.get("n", 7))
                ombreiras(m, f, s, w, z, z + h - w * 0.72, 0.03, aduela, n=4)
            else:
                c = retangulo(s - w / 2, s + w / 2, z, z + h)
                vao(m, f, c, 0.55, intradorso, "vao_fundo")
            furos.append(c)
        m.painel(f, [(-meia, z0), (meia, z0), (meia, z1), (-meia, z1)], furos, mats.get(nome, mats["*"]))


def anel(m, T, r0, r1, z, mat):
    """Anel horizontal entre os recuos r0 (fora) e r1 (dentro)."""
    qo, qi = T.rect(T.mu - r0, T.mv - r0), T.rect(T.mu - r1, T.mv - r1)
    for i in range(4):
        j = (i + 1) % 4
        m.poli([(*qo[i], z), (*qo[j], z), (*qi[j], z), (*qi[i], z)], (0, 0, 1), mat)


def pano_interior(m, T, r, z0, z1, mat, fora=False):
    q = T.rect(T.mu - r, T.mv - r)
    for i in range(4):
        a, b = np.array(q[i]), np.array(q[(i + 1) % 4])
        n = (a + b) / 2 - T.c
        m.poli([(*a, z0), (*b, z0), (*b, z1), (*a, z1)], (*(n if fora else -n), 0), mat)


def telhado(m, T, recuo, zb, zc, mat, cume="telha_cumeeira"):
    a, b = T.mu - recuo, T.mv - recuo
    k = min(a, b)
    r0, r1 = (T.W(-(a - k), 0), T.W(a - k, 0)) if a >= b else (T.W(0, -(b - k)), T.W(0, b - k))
    c = T.rect(a, b)
    R = [(*r0, zc), (*r1, zc)]
    P = [(*p, zb) for p in c]
    if a >= b:
        fs = [[P[0], P[1], R[1], R[0]], [P[2], P[3], R[0], R[1]], [P[1], P[2], R[1]], [P[3], P[0], R[0]]]
        ar = ((0, 0), (3, 0), (1, 1), (2, 1))
    else:
        fs = [[P[1], P[2], R[1], R[0]], [P[3], P[0], R[0], R[1]], [P[0], P[1], R[0]], [P[2], P[3], R[1]]]
        ar = ((0, 0), (1, 0), (2, 1), (3, 1))
    for q in fs:
        q = [p for i, p in enumerate(q) if i == 0 or np.linalg.norm(np.subtract(p, q[i - 1])) > 1e-3]
        m.poli(q, (0, 0, 1), mat)
    for i, j in ar:
        p, r = P[i], R[j]
        m.barra((p[0], p[1], p[2] + 0.03), (r[0], r[1], r[2] + 0.03), 0.09, cume, k=6)
    if np.linalg.norm(np.subtract(*R)) > 0.05:
        m.barra((*r0, zc + 0.03), (*r1, zc + 0.03), 0.1, cume, k=6)


def misula(m, f, s, zt, larg, sal, mat, n=3, alt=0.36):
    """Mísula de n pedras em degraus, cada uma com o canto de baixo cortado."""
    for i in range(n):
        d1 = sal * (n - i) / n
        zb, za = zt - i * alt, zt - (i + 1) * alt
        m.perfil(f, s - larg / 2, s + larg / 2, [(-0.05, za), (d1 - 0.13, za), (d1, za + 0.15), (d1, zb), (-0.05, zb)], mat)


def saliente(m, f, s, z, mat, w=0.34, h=0.3, sal=0.5, gargula=False):
    """Pedra saliente angulosa; a gárgula é mais estreita e comprida, com a calha em cima."""
    if gargula:
        w, h, sal = 0.24, 0.22, 0.45
    m.perfil(f, s - w / 2, s + w / 2, [(-0.05, z - h / 2), (sal * 0.75, z - h / 2 + 0.03), (sal, z - h * 0.1), (sal * 0.97, z + h / 2), (-0.05, z + h / 2 + 0.02)], mat)
    if gargula:
        m.caixa_face(f, s - 0.04, s + 0.04, 0.05, sal * 0.98, z + h / 2 - 0.02, z + h / 2 + 0.012, "vao_fundo")
