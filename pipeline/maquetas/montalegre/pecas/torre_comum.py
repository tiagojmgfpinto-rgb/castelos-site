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
            elif v["tipo"] == "porta_misulas":                 # verga assente em mísulas: cantos de cima cortados (foto 19)
                c = [(s - w / 2, z), (s + w / 2, z), (s + w / 2, z + h - 0.36), (s + w / 2 - 0.05, z + h - 0.27), (s + w / 2 - 0.15, z + h - 0.24), (s + w / 2 - 0.15, z + h),
                     (s - w / 2 + 0.15, z + h), (s - w / 2 + 0.15, z + h - 0.24), (s - w / 2 + 0.05, z + h - 0.27), (s - w / 2, z + h - 0.36)]
                vao(m, f, c, v["folha"], intradorso, "porta_madeira")
            else:
                c = retangulo(s - w / 2, s + w / 2, z, z + h)
                vao(m, f, c, 0.55, intradorso, "vao_fundo")
            furos.append(c)
        m.painel(f, [(-meia, z0), (meia, z0), (meia, z1), (-meia, z1)], furos, mats.get(nome, mats["*"]))


def anel(m, T, r0, r1, z, mat):
    """Anel horizontal entre os recuos r0 (fora) e r1 (dentro); a textura corre ao longo de cada lado."""
    qo, qi = T.rect(T.mu - r0, T.mv - r0), T.rect(T.mu - r1, T.mv - r1)
    for i in range(4):
        j = (i + 1) % 4
        o, d = np.array(qo[i]), unit(np.subtract(qo[j], qo[i]))
        n = np.array([-d[1], d[0]])
        m.poli([(*qo[i], z), (*qo[j], z), (*qi[j], z), (*qi[i], z)], (0, 0, 1), mat, uvf=lambda p, o=o, d=d, n=n, i=i: (float((p[:2] - o) @ d) + 2.3 * i, float((p[:2] - o) @ n)))


def ripado(m, T, r0, r1, z, mat, larg=0.12, esp=0.035):
    """Passadiço de réguas de madeira ao longo de cada lado, com frestas (foto 28)."""
    n = max(1, int(round((r1 - r0) / larg)))
    p = (r1 - r0) / n
    for f, meia in T.faces().values():
        for k in range(n):
            a, b = r0 + k * p + 0.007, r0 + (k + 1) * p - 0.007
            f0 = len(m.f)
            q = [f.xy(-(meia - a), -a), f.xy(meia - a, -a), f.xy(meia - b, -b), f.xy(-(meia - b), -b)]
            m.prisma(q, z - 0.02, z + esp, mat, topo=False)
            m.poli([(*v, z + esp) for v in q], (0, 0, 1), mat, uvf=lambda w, f=f, k=k: (float((w[:2] - f.o) @ f.t) + 3.1 * k, float((w[:2] - f.o) @ f.n) + 0.37 * k))
            for i in range(f0, len(m.f)):
                m.tons[i] = 0.93 + 0.14 * ((k * 7) % 5) / 4 + 1e-4


def pano_interior(m, T, r, z0, z1, mat, fora=False):
    q = T.rect(T.mu - r, T.mv - r)
    for i in range(4):
        a, b = np.array(q[i]), np.array(q[(i + 1) % 4])
        n = (a + b) / 2 - T.c
        m.poli([(*a, z0), (*b, z0), (*b, z1), (*a, z1)], (*(n if fora else -n), 0), mat)


PASSO_TELHA, FIADA = 0.20, 0.40


def telhado(m, T, recuo, zb, zc, mat, cume="telha_cumeeira"):
    """Quatro águas de telha de canudo: a água com os canais (textura) e os cobertores em meia-cana, a 0,20 m de eixo a eixo,
    com o bico de cada fiada saliente; cumeeira e rincões de argamassa clara, em telhas de 0,45 m."""
    from kit.telhas import cumeeira
    a, b = T.mu - recuo, T.mv - recuo
    k = min(a, b)
    r0, r1 = (T.W(-(a - k), 0), T.W(a - k, 0)) if a >= b else (T.W(0, -(b - k)), T.W(0, b - k))
    P = [(*p, zb) for p in T.rect(a, b)]
    R = [(*r0, zc), (*r1, zc)]
    if a >= b:
        fs = [[P[0], P[1], R[1], R[0]], [P[2], P[3], R[0], R[1]], [P[1], P[2], R[1]], [P[3], P[0], R[0]]]
        ar = ((0, 0), (3, 0), (1, 1), (2, 1))
    else:
        fs = [[P[1], P[2], R[1], R[0]], [P[3], P[0], R[0], R[1]], [P[0], P[1], R[0]], [P[2], P[3], R[1]]]
        ar = ((0, 0), (1, 0), (2, 1), (3, 1))
    r = np.random.default_rng(int(abs(zc) * 10))
    for q in fs:
        q = [np.array(p) for i, p in enumerate(q) if i == 0 or np.linalg.norm(np.subtract(p, q[i - 1])) > 1e-3]
        o, L = q[0], float(np.linalg.norm(q[1] - q[0]))
        e = (q[1] - q[0]) / L                                  # ao longo do beirado
        c = np.mean(q, 0) - o
        sob = unit(c - e * (c @ e))                            # a subir a água
        nn = np.cross(e, sob)
        nn = nn if nn[2] > 0 else -nn
        pl = shapely.Polygon([((p - o) @ e, (p - o) @ sob) for p in q])
        m.poli(q, (0, 0, 1), mat, uvf=lambda p: (float((p - o) @ e), float((p - o) @ sob)))
        n = int(L / PASSO_TELHA)
        ini = (L - n * PASSO_TELHA) / 2 + PASSO_TELHA / 2
        for i in range(n):
            s = ini + i * PASSO_TELHA
            cr = pl.intersection(shapely.LineString([(s, -1), (s, 50)]))
            if cr.is_empty or cr.length < 0.12:
                continue
            H, y, des = cr.length, -0.05, r.uniform(0, FIADA)
            cortes = [y] + [v for v in np.arange(des, H, FIADA) if v > y + 0.1 and v < H - 0.05] + [H]
            for y0, y1 in zip(cortes[:-1], cortes[1:]):        # cada telha: mais larga e mais alta no bico de baixo
                f0 = len(m.f)
                sec = []
                for yy, ra, al in ((y0, 0.082, 0.026), (y1 + 0.02, 0.066, 0.004)):
                    sec.append([o + e * (s + ra * math.cos(t)) + sob * yy + nn * (al + 0.055 * math.sin(t)) for t in np.linspace(0, math.pi, 5)])
                for j in range(4):
                    m.poli([sec[0][j], sec[0][j + 1], sec[1][j + 1], sec[1][j]], nn + e * math.cos((j + 0.5) * math.pi / 4), mat,
                           uvf=lambda p, s=s, y0=y0: (round(s / PASSO_TELHA) * PASSO_TELHA + 0.62 * (float((p - o) @ e) - s), float((p - o) @ sob)))
                m.tom(f0, float(np.clip(np.exp(r.normal(0.02, 0.11)) * (0.70 if r.random() < 0.05 else 1), 0.55, 1.3)))
    for i, j in ar + (("c", 0),):
        p, q = (np.array(R[0]), np.array(R[1])) if i == "c" else (np.array(P[i]), np.array(R[j]))
        L = float(np.linalg.norm(q - p))
        if L < 0.15:
            continue
        nt = max(1, int(round(L / 0.45)))
        for t in range(nt):
            f0 = len(m.f)
            u, v = p + (q - p) * (t / nt), p + (q - p) * min((t + 1.08) / nt, 1.0)
            for qd in cumeeira(u + [*r.normal(0, 0.008, 2), 0.030], v + [*r.normal(0, 0.008, 2), 0.010], r=0.072, k=4, folga=0.02):
                m.face(qd, cume)
            m.tom(f0, float(np.exp(r.normal(0, 0.10))))


def misula(m, f, s, zt, larg, sal, mat, n=3, alt=0.36):
    """Mísula de n pedras em degraus, cada uma com o canto de baixo cortado."""
    for i in range(n):
        d1 = sal * (n - i) / n
        zb, za = zt - i * alt, zt - (i + 1) * alt
        m.perfil(f, s - larg / 2, s + larg / 2, [(-0.05, za), (d1 - 0.13, za), (d1, za + 0.15), (d1, zb), (-0.05, zb)], mat)


def saliente(m, f, s, z, mat, w=0.34, h=0.3, sal=0.5, gargula=False):
    """Pedra saliente angulosa; a gárgula é mais estreita e comprida, com a calha em cima."""
    if gargula:
        w, h, sal = 0.22, 0.2, 0.4
    m.perfil(f, s - w / 2, s + w / 2, [(-0.05, z - h / 2), (sal * 0.75, z - h / 2 + 0.03), (sal, z - h * 0.1), (sal * 0.97, z + h / 2), (-0.05, z + h / 2 + 0.02)], mat)
    if gargula:
        m.caixa_face(f, s - 0.04, s + 0.04, 0.05, sal * 0.98, z + h / 2 - 0.02, z + h / 2 + 0.012, "vao_fundo")


def leque(m, f, s, z, r0, r1, mat, n=9, sal=0.012):
    """Arco de descarga em leque: aduelas compridas à face do pano, a abrir em semicírculo sobre (s, z)."""
    for i in range(n):
        a0, a1 = math.pi * i / n + 0.018, math.pi * (i + 1) / n - 0.018
        am, rf = (a0 + a1) / 2, r1 * (1.0 + 0.10 * ((i * 5) % 3 - 1))
        f0 = len(m.f)
        m.laje(f, [(s + r * math.cos(a), z + r * math.sin(a)) for r, a in ((r0, a0), (rf, a0), (rf * 1.02, am), (rf, a1), (r0, a1))], 0.0, sal, mat)
        m.tom(f0, 0.94 + 0.12 * ((i * 7) % 4) / 3 + 1e-4)


def grelha_torre(T, mats, ds, dz, z0, z1, faces=("+u", "-u", "+v", "-v")):
    """Planos de corte para a cor por vértice nas faces de uma torre."""
    out = []
    for eixo, meia in ((T.eu, T.mu), (T.ev, T.mv)):
        out.append((mats, (*T.c, 0), (*eixo, 0), ds, -meia + ds / 2, meia))
    out.append((mats, (0, 0, 0), (0, 0, 1), dz, z0 + dz / 2, z1))
    return out
