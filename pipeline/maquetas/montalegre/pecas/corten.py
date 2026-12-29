"""Corredor de aço corten em três troços: montantes a c. 1 m, painéis e cobertura de chapa perfurada, pórtico aberto junto à
menagem e muro baixo de pedra por baixo (fotos 10, 11, 13, 18, 20 e 22; cobertura a 1016,25 na nuvem)."""
from pecas.torre_comum import *  # noqa: F401,F403
from pecas.cerca import Z_CHAO_S, z_degrau

Z_COB = 1016.25
F_, D_ = [np.array(p) for p in PL.CORTEN_FORA], [np.array(p) for p in PL.CORTEN_DENTRO]


def _pontos(L, n):
    return [L[0] + (L[1] - L[0]) * i / n for i in range(n + 1)]


def _barra(m, a, b, z0, z1, mat, esp=0.08):
    """Perfil retangular horizontal entre a e b (planta)."""
    d = unit(b - a)
    n = np.array([d[1], -d[0]]) * esp / 2
    m.prisma([a + n, b + n, b - n, a - n], z0, z1, mat, fundo=True)


def _prumo(m, p, d, z0, z1, esp=0.07):
    n = np.array([d[1], -d[0]])
    m.prisma([p + (d * a + n * b) * esp / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], z0, z1, "corten_montantes", fundo=True)


def _painel(m, a, b, za0, zb0, z1):
    """Painel perfurado entre dois montantes (uma face; o material é visível dos dois lados), UV em metros."""
    L = float(np.hypot(*(b - a)))
    m.face([(*a, za0), (*b, zb0), (*b, z1), (*a, z1)], "corten_chapa", uv=[(0, 0), (L, zb0 - za0), (L, z1 - za0), (0, z1 - za0)])


N_PORTA = 2            # painéis do troço do meio, a contar da menagem, que a porta do lado do pátio ocupa


def porta(e):
    """Porta de duas folhas de chapa com aro saliente, fechada, no pano do lado do pátio."""
    n = max(2, int(round((np.hypot(*(F_[2] - F_[1])) + np.hypot(*(D_[2] - D_[1]))) / 2 / 1.05)))
    a, b = D_[1], D_[1] + (D_[2] - D_[1]) * N_PORTA / n
    f = plano_por(a, b, para=np.array(C.CENTRO_PATIO))
    L = float(np.hypot(*(b - a))) / 2
    z0, z1 = Z_CHAO_S + 0.02, Z_COB - 0.17
    s0, s1 = -L + 0.12, L - 0.02
    for u0, u1 in ((s0, s0 + 0.09), (s1 - 0.09, s1)):                                     # aro
        e.caixa_face(f, u0, u1, -0.05, 0.13, z0 - 0.35, z1, "corten_montantes", fundo=True)
    e.caixa_face(f, s0, s1, -0.05, 0.13, z1 - 0.09, z1, "corten_montantes", fundo=True)
    e.caixa_face(f, s0, s1, -0.05, 0.11, z0 - 0.35, z0 + 0.04, "corten_montantes")
    m0, za, zb = (s0 + s1) / 2, z0 + 0.06, z1 - 0.11
    for u0, u1 in ((s0 + 0.115, m0 - 0.014), (m0 + 0.014, s1 - 0.115)):                     # folhas: chapa cheia recuada numa moldura
        e.caixa_face(f, u0 + 0.06, u1 - 0.06, 0.02, 0.030, za + 0.08, zb - 0.08, "corten", fundo=True)
        for q in ((u0, u0 + 0.07, za, zb), (u1 - 0.07, u1, za, zb), (u0 + 0.07, u1 - 0.07, za, za + 0.09), (u0 + 0.07, u1 - 0.07, zb - 0.09, zb)):
            e.caixa_face(f, q[0], q[1], 0.01, 0.100, q[2], q[3], "corten_montantes", fundo=True)
    e.caixa_face(f, s0 + 0.05, s1 - 0.05, -0.02, 0.012, z0, z1 - 0.05, "corten_escuro", fundo=True)            # sombra das juntas
    e.caixa_face(f, m0 + 0.03, m0 + 0.06, 0.100, 0.14, za + 1.0, za + 1.25, "corten_escuro", fundo=True)     # puxador
    MEDIDAS["porta_corredor"] = {"largura": round(s1 - s0, 2), "altura": round(z1 - z0, 2)}


def construir():
    e = Malha(["corten_montantes", "corten", "corten_escuro"])
    chapas = {"fora": Malha(["corten_chapa"]), "dentro": Malha(["corten_chapa"]), "cobertura": Malha(["corten_chapa"])}
    b = Malha([])
    z_viga = Z_COB - 0.16
    ruina = PL.RUINA.buffer(0.05)
    for k in range(3):
        fo, de = (F_[k], F_[k + 1]), (D_[k], D_[k + 1])
        n = max(2, int(round((np.hypot(*(fo[1] - fo[0])) + np.hypot(*(de[1] - de[0]))) / 2 / 1.05)))
        P, Q = _pontos(fo, n), _pontos(de, n)
        df, dd = unit(fo[1] - fo[0]), unit(de[1] - de[0])
        n_cob = n if k < 2 else int(round(n * 0.5))     # a cobertura acaba a meio do troço da escada (foto 20)
        def zbf(p):
            """Pé do painel de fora: rente ao chão, ou em cima dos degraus da ruína."""
            z = cota(*(p + np.array([df[1], -df[0]]) * -0.9)) + 0.3
            if k == 2:
                t = float(np.hypot(*(p - fo[0])) / np.hypot(*(fo[1] - fo[0])))
                z = max(z, 1010.95 + t * 3.6, (z_degrau(p) or 0) + 0.02)
            return z
        piso = Z_CHAO_S
        for i in range(n + 1):
            p, q = P[i], Q[i]
            ab_f = k == 0 and i in (1, 2)       # vãos da entrada (foto 18)
            zf = zbf(p)
            if i < n or k == 2:
                _prumo(e, p, df, zf - 0.3, Z_COB, 0.09 if i in (0, n) else 0.06)
                if (k > 0 or i == 0) and not (k == 1 and 0 < i < N_PORTA):
                    zi = max(piso, cota(*q) - 0.0) if k < 2 else 1012.2 + 2.5 * float(np.clip(i / n * 1.5, 0, 1))
                    _prumo(e, q, dd, min(zi, piso) - 0.3 if k < 2 else zi - 0.2, Z_COB, 0.09 if i in (0, n) else 0.06)
            if i <= n_cob:
                _barra(e, p, q, z_viga, Z_COB, "corten_montantes", 0.06)
            if i == n:
                continue
            p1, q1 = P[i + 1], Q[i + 1]
            if not ab_f:
                z0, z1 = zf, zbf(p1)
                e.prisma([p + np.array([df[1], -df[0]]) * 0.015, p1 + np.array([df[1], -df[0]]) * 0.015, p1 - np.array([df[1], -df[0]]) * 0.015, p - np.array([df[1], -df[0]]) * 0.015],
                         [z0 - 0.12, z1 - 0.12, z1 - 0.12, z0 - 0.12], [z0 + 0.3, z1 + 0.3, z1 + 0.3, z0 + 0.3], "corten", fundo=True)   # rodapé de chapa cheia
                if k == 2:                           # a chapa cheia desce até assentar em cada degrau de pedra
                    e1 = np.array([df[1], -df[0]]) * 0.012
                    for u0, u1 in zip(np.linspace(0, 1, 9)[:-1], np.linspace(0, 1, 9)[1:]):
                        a_, b_ = p + (p1 - p) * u0, p + (p1 - p) * u1
                        zs = [v for v in (z_degrau(a_), z_degrau(b_), z_degrau((a_ + b_) / 2)) if v is not None]
                        zb = (min(zs) if zs else min(cota(*a_), cota(*b_))) - 0.04
                        za, zc = (z0 + (z1 - z0) * u - 0.10 for u in (u0, u1))
                        if min(za, zc) > zb + 0.01:
                            e.prisma([a_ + e1, b_ + e1, b_ - e1, a_ - e1], zb, [za, zc, zc, za], "corten", fundo=True)
                _painel(chapas["fora"], p, p1, z0 + 0.3, z1 + 0.3, z_viga)
            if k > 0 and not (k == 1 and i < N_PORTA):       # os dois primeiros painéis do lado do pátio são a porta
                if k == 1:
                    a0 = a1 = piso + 0.1
                else:
                    a0, a1 = (1012.35 + 2.5 * float(np.clip(j / n * 1.5, 0, 1)) for j in (i, i + 1))
                _painel(chapas["dentro"], q, q1, a0, a1, z_viga)
            if i < n_cob:
                c = chapas["cobertura"]
                L, W1 = float(np.hypot(*(p1 - p))), float(np.hypot(*(q - p)))
                c.face([(*p, Z_COB - 0.03), (*p1, Z_COB - 0.03), (*q1, Z_COB - 0.03), (*q, Z_COB - 0.03)], "corten_chapa", uv=[(0, 0), (L, 0), (L, W1), (0, W1)])
        _barra(e, fo[0], fo[1], z_viga, Z_COB, "corten_montantes", 0.09)
        _barra(e, de[0], de[1], z_viga, Z_COB, "corten_montantes", 0.09)
    # pórtico retangular aberto para o pátio junto à menagem: dois montantes de chapa e padieira (foto 11)
    a, c = D_[0], D_[1]
    d = unit(c - a)
    n = np.array([d[1], -d[0]])
    if n @ (np.array(C.CENTRO_PATIO) - a) < 0:
        n = -n
    f = Plano(c, -d, n)
    L = float(np.hypot(*(c - a)))
    for s0, s1 in ((-0.12, 0.10), (L - 1.0, L - 0.72), (L - 0.2, L + 0.02)):   # fim dos painéis; caixa de chapa junto à torre
        zi = cota(*f.xy(s0, 0.5)) - 0.3
        e.caixa_face(f, s0, s1, -0.30, 0.06, zi, Z_COB - 0.05, "corten", fundo=True)
    e.caixa_face(f, -0.12, L + 0.02, -0.30, 0.06, Z_COB - 0.4, Z_COB + 0.02, "corten", fundo=True)
    e.caixa_face(f, L - 0.8, L - 0.1, -0.16, -0.12, cota(*f.xy(L - 0.4, 0.5)) - 0.1, Z_COB - 0.4, "corten_escuro", fundo=True)
    # porta de duas folhas com aro, na ponta nascente do pano, antes do vão aberto (fotos s04, s05 e 11)
    porta(e)
    # placa junto à entrada, do lado de fora (fotos 18 e 21)
    fp = Plano(F_[1], F_[2] - F_[1])
    if fp.n @ (np.array(C.CENTRO_PATIO) - F_[1]) > 0:
        fp = Plano(F_[1], F_[2] - F_[1], n=-fp.n)
    e.caixa_face(fp, 0.35, 0.75, 0.02, 0.06, 1013.75, 1014.30, "rodas_pavimento", fundo=True)
    # muro baixo de pedra e piso do corredor
    base = shapely.Polygon([F_[0], F_[1], F_[2]] + [D_[2], D_[1], D_[0]]).buffer(-0.03, join_style="mitre").difference(PL.TORRES["menagem"].buffer(0.1)).difference(ruina)
    dentro = shapely.Polygon([F_[0], F_[1], F_[2]] + [D_[2], D_[1], D_[0]]).buffer(-0.3, join_style="mitre")
    lado = shapely.Polygon([F_[0], F_[1], D_[1], D_[0]]).buffer(0.3)
    muro = base.difference(dentro).difference(lado)
    # troço junto à menagem ao nível do chão (passa-se a pé do adro para o pátio)
    chao1 = base.intersection(lado)
    prisma_z(b, muro, lambda x, y: cota(x, y) - 0.7, lambda x, y: max(cota(x, y) + 0.12, Z_CHAO_S + 0.06), "corredor_muro")
    prisma_z(b, shapely.segmentize(chao1, 1.0), lambda x, y: cota(x, y) - 0.6, lambda x, y: max(cota(x, y) + 0.06, Z_CHAO_S), "corredor_muro", "corredor_chao")
    prisma_z(b, dentro.difference(lado).difference(ruina), lambda x, y: cota(x, y) - 0.6, lambda x, y: max(cota(x, y) + 0.05, Z_CHAO_S), "corredor_muro", "corredor_chao")
    b.objeto("corredor_muro", "corredor", GRUPOS["Muralhas"])
    e.objeto("corredor_corten", "corredor", GRUPOS["Muralhas"])
    for nome, m in chapas.items():
        m.objeto("corredor_chapa_" + nome, "corredor", GRUPOS["Muralhas"])
    MEDIDAS["corredor"] = {"cobertura": Z_COB, "piso": Z_CHAO_S, "porta": [round(float(v), 2) for v in f.o]}
