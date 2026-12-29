"""Portas de Castro Laboreiro: arcos com aduelas do tamanho certo, vão com fundo de face a face e folhas de madeira.

O contorno de um vão dá-se no plano da face: s ao longo dela (0 no eixo), z a cota. Aduelas contadas nas fotografias:
Porta do Sol 27, porta entre recintos 30, Porta da Traição 64 (sete cada).
"""
import math

import numpy as np
import shapely

from .muros import CANTARIA, Face, aparelhar, pedra


def curva(tipo, w, nasc, sobe, n=24, mais=0.0):
    """Pontos do arco (s, z) da esquerda para a direita, afastados `mais` do intradorso."""
    h = w / 2
    if tipo == "reto":
        return np.array([(-h - mais, nasc + mais), (h + mais, nasc + mais)])
    if tipo == "quebrado":  # dois arcos que se cruzam no eixo; sobe = flecha
        R = (h * h + sobe * sobe) / (2 * h)
        am = math.acos(np.clip((R - h) / (R + mais), -1, 1))
        t = np.linspace(0, am, n // 2 + 1)
        e = np.column_stack([(R - h) - (R + mais) * np.cos(t), nasc + (R + mais) * np.sin(t)])
        return np.vstack([e, (e * [-1, 1])[::-1][1:]])
    t = np.linspace(math.pi, 0, n + 1)
    return np.column_stack([(h + mais) * np.cos(t), nasc + (sobe + mais) * np.sin(t)])


def contorno(tipo, w, sole, nasc, sobe, mais=0.0, fundo=0.0):
    c = curva(tipo, w, nasc, sobe, mais=mais)
    h = w / 2 + mais
    return shapely.Polygon([(-h, sole - fundo), *[tuple(p) for p in c], (h, sole - fundo)])


def desloca(g, s):
    return shapely.transform(g, lambda c: c + np.array([s, 0.0]))


def aduelas(m, r, face, s0, tipo, w, nasc, sobe, esp, k, tons=None):
    """Anel de k aduelas, cada uma um volume, com a chave ao meio."""
    n = 24 * k
    i_, e_ = curva(tipo, w, nasc, sobe, n), curva(tipo, w, nasc, sobe, n, mais=esp)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(i_, axis=0), axis=1))])
    lr = r.uniform(0.85, 1.15, k)
    lr[k // 2] *= 0.85
    q = np.concatenate([[0], np.cumsum(lr / lr.sum())]) * L[-1]
    for j in range(k):
        u = np.linspace(q[j], q[j + 1], 5)
        lu = np.linspace(q[j] / L[-1], q[j + 1] / L[-1], 5) * (len(e_) - 1)
        idx = np.arange(len(e_))
        dentro = np.column_stack([np.interp(u, L, i_[:, 0]), np.interp(u, L, i_[:, 1])])
        fora = np.column_stack([np.interp(lu, idx, e_[:, 0]), np.interp(lu, idx, e_[:, 1])])
        fora[1:-1] += r.normal(0, 0.012, (3, 2))
        pol = desloca(shapely.Polygon(np.vstack([dentro, fora[::-1]])), s0)
        pedra(m, r, face, pol, fundo=0.30, saliencia=r.uniform(0.012, 0.03), mat=CANTARIA, chanfro=0.014,
              tom=tuple(np.array([1.0, 0.99, 0.97]) * r.normal(1.0, 0.045)))


def porta(m, pano, fora=None, dentro=None, aro=0.6, k=7, corpo=None):
    """Abre um vão num pano e faz o arco das duas faces, a abóbada e as ombreiras. Cada boca:
    dict(ponto=(x, y), tipo, w, sole, nasc, sobe). Tem de correr antes de pano.construir()."""
    r = pano.r
    bocas = {}
    for nome, face, b, vaos, aros in (("fora", pano.fora, fora, pano.vaos_f, pano.aros_f),
                                      ("dentro", pano.dentro, dentro, pano.vaos_d, pano.aros_d)):
        if b is None:
            continue
        ln = shapely.LineString(face.p)
        s0 = float(ln.project(shapely.Point(b["ponto"])))
        b["s"] = s0
        c = contorno(b["tipo"], b["w"], b["sole"], b["nasc"], b["sobe"], fundo=1.6)
        vaos.append(desloca(c.buffer(0.045, join_style="mitre"), s0))
        if b["tipo"] == "reto":
            verga = shapely.box(-b["w"] / 2 - 0.36, b["nasc"], b["w"] / 2 + 0.33, b["nasc"] + 0.42)
            a = shapely.union_all([c, verga])
        else:
            anel = shapely.Polygon(np.vstack([curva(b["tipo"], b["w"], b["nasc"], b["sobe"], mais=aro + 0.01), [(0, b["nasc"])]]))
            a = shapely.union_all([c, anel])
        aros.append(desloca(a, s0))
        bocas[nome] = (face, b, s0)
        # aduelas na face, do lado de fora dela
        if nome == "dentro":
            f2 = Face(face.p[::-1])
            s2 = f2.s[-1] - s0
        else:
            f2, s2 = face, s0
        if b["tipo"] == "reto":
            pedra(m, r, f2, desloca(verga, s2), fundo=0.30, saliencia=0.02, mat=CANTARIA)
        else:
            aduelas(m, r, f2, s2, b["tipo"], b["w"], b["nasc"], b["sobe"], aro, k)
    return bocas


def tunel(m, pano, bocas, chao_vao=None, fundo_cego=None):
    """Abóbada e ombreiras entre as duas bocas (ou até um fundo cego, em metros)."""
    r = pano.r
    if fundo_cego:
        (nome, (face, b, s0)), = bocas.items()
        a, c, n = face.quadro(max(s0 - 0.4, 0), s0 + 0.4)
        if nome == "dentro":
            n = -n
        t = (c - a) / np.linalg.norm(c - a)
        e0 = face.xy(s0)
        A = (e0 + n * 0.0, t, b)
        B = (e0 - n * fundo_cego, t, b)
    else:
        ff, bf, sf = bocas["fora"]
        fd, bd, sd = bocas["dentro"]
        a, c, _ = ff.quadro(sf - 0.4, sf + 0.4)
        t1 = (c - a) / np.linalg.norm(c - a)
        a, c, _ = fd.quadro(max(sd - 0.4, 0), min(sd + 0.4, fd.s[-1]))
        t2 = (c - a) / np.linalg.norm(c - a)
        A, B = (ff.xy(sf), t1, bf), (fd.xy(sd), t2, bd)

    def perfil(o, t, b, mais=0.0):
        c = curva(b["tipo"] if b["tipo"] != "reto" else "reto", b["w"], b["nasc"], b["sobe"], 16, mais)
        if b["tipo"] == "reto":
            c = np.column_stack([np.linspace(c[0, 0], c[1, 0], 17), np.full(17, c[0, 1])])
        return np.array([(*(o + t * s), z) for s, z in c])
    # a abóbada fica 3 cm acima do intradorso das aduelas: na mesma superfície, as duas piscavam às lascas
    pa, pb = perfil(*A, 0.03), perfil(*B, 0.03)
    tom = (0.86, 0.85, 0.83)
    anel = 4
    for i in range(16):  # abóbada
        for j in range(anel):
            f0, f1 = j / anel, (j + 1) / anel
            q = [pa[i] + (pb[i] - pa[i]) * f0, pa[i + 1] + (pb[i + 1] - pa[i + 1]) * f0,
                 pa[i + 1] + (pb[i + 1] - pa[i + 1]) * f1, pa[i] + (pb[i] - pa[i]) * f1]
            m.face(q, CANTARIA, tuple(np.array(tom) * (0.95 + 0.08 * ((i // 3 + j) % 2))))
    # ombreiras: uma parede de silhares de cada lado
    za, zb = A[2]["nasc"], B[2]["nasc"]
    pe = min(A[2]["sole"], B[2]["sole"]) - 0.6
    zt = min(za, zb)
    for lado in (-1, 1):
        a = A[0] + A[1] * lado * A[2]["w"] / 2
        q = B[0] + B[1] * lado * B[2]["w"] / 2
        f = Face([q, a] if lado < 0 else [a, q])
        # a parede olha para o eixo do vão
        eixo = (A[0] + B[0]) / 2
        n = np.array([f.t[0][1], -f.t[0][0]])
        if (eixo - (a + q) / 2) @ n < 0:
            f = Face(f.p[::-1])
            n = -n
        nf = max(3, int(round((zt - pe) / 0.42)))
        zk = np.linspace(pe, zt, nf + 1)
        f.p = f.p - n * 0.012
        aparelhar(m, r, f, zk, np.array([nf + 5]), lambda x, y: -1e9)
        g0, g1 = f.p[0] - n * 0.05, f.p[1] - n * 0.05
        z0_, z1_ = (za, zb) if np.linalg.norm(f.p[0] - a) < 0.1 else (zb, za)
        m.face([(*g0, pe), (*g1, pe), (*g1, max(z1_, zt)), (*g0, max(z0_, zt))], 1, (0.9,) * 3)
        if abs(za - zb) > 0.02:
            m.face([(*(g0 + n * .055), zt - .02), (*(g1 + n * .055), zt - .02), (*(g1 + n * .055), z1_ + 0.02), (*(g0 + n * .055), z0_ + 0.02)], CANTARIA, tom)
    if fundo_cego:
        c = np.vstack([[(*(B[0] - B[1] * b["w"] * .6), pe)], pb * 1.0, [(*(B[0] + B[1] * b["w"] * .6), pe)]])
        c[1:-1, 2] += 0.05
        m.face(c, 4)
    return A, B


def soleira(m, r, A, prof, z, larg_extra=0.12, alt=0.24):
    """Soleira de uma pedra só, à boca de fora."""
    o, t, b = A
    n = np.array([t[1], -t[0]])
    L = b["w"] / 2 + larg_extra
    q = [o - t * L + n * 0.14, o + t * L + n * 0.12, o + t * L - n * prof, o - t * L - n * prof]
    m.prisma(q, z - alt - 0.5, z, CANTARIA, (0.97, 0.96, 0.93))


def folhas(m, A, B, recuo, abre, cor, mats=(0, 1), verde=0.25, beiras=False):
    """Duas folhas de tábuas gastas com cinco travessas de ferro pintadas de verde, com pregos (fotos 27 e 64). A folha
    roda na ombreira, para dentro. recuo: distância da face de fora; abre: ângulo de cada folha (esquerda, direita), em
    graus; verde: parte da tinta verde antiga que ainda se vê na madeira; beiras: réguas das duas
    beiras ainda pintadas (Porta da Traição, fotos T7 e T8 do Tiago)."""
    o, t, b = A
    r = np.random.default_rng(641)
    d = (B[0] - A[0]) / np.linalg.norm(B[0] - A[0])  # para dentro
    w = b["w"] / 2
    arco = curva(b["tipo"], b["w"] - 0.04, b["nasc"], b["sobe"] - 0.02, 32)
    pe, alto = b["sole"] + 0.05, b["nasc"] + b["sobe"]
    for lado, ang in zip((-1, 1), abre):
        eixo = o + t * lado * (w - 0.015) + d * recuo
        a = math.radians(ang)
        u = -lado * t * math.cos(a) + d * math.sin(a)      # da dobradiça para o meio
        v = np.array([-u[1], u[0]])
        nt = 4
        meia = w - 0.02
        for j in range(nt):                                # tábuas, cada uma com o topo cortado pelo arco
            x0, x1 = meia * j / nt + 0.004, meia * (j + 1) / nt - 0.004
            zt = [float(np.interp(-w + x, arco[:, 0], arco[:, 1])) if x <= w else alto for x in (x0, x1)]
            esp = 0.045 + 0.008 * (j % 2)
            q = [eixo + u * x0 + v * esp / 2, eixo + u * x1 + v * esp / 2, eixo + u * x1 - v * esp / 2, eixo + u * x0 - v * esp / 2]
            # cada tábua é corrida, com o seu tom (a tinta verde antiga só lhe muda o tom, não a corta em retalhos)
            cortes = np.array([pe, 0.0])
            tm = r.uniform(0.86, 1.12)
            for k in range(len(cortes) - 1):
                tinta = np.array([0.76, 0.92, 0.90]) if r.random() < verde else np.ones(3)
                cima = [zt[0], zt[1], zt[1], zt[0]] if k == len(cortes) - 2 else cortes[k + 1]
                m.prisma(q, cortes[k], cima, mats[0], tuple(tm * tinta * np.array(cor)), fundo=k == 0)
        if beiras:
            for x0, x1 in ((0.012, 0.095), (meia - 0.095, meia - 0.012)):
                zt = [float(np.interp(-w + x, arco[:, 0], arco[:, 1])) - 0.01 for x in (x0, x1)]
                q = [eixo + u * x0 + v * 0.036, eixo + u * x1 + v * 0.036, eixo + u * x1 - v * 0.036, eixo + u * x0 - v * 0.036]
                m.prisma(q, pe, [zt[0], zt[1], zt[1], zt[0]], mats[1], fundo=True)
        for f in (0.10, 0.36, 0.62, 0.88, 1.12):
            z = b["sole"] + (b["nasc"] - b["sole"]) * f
            alcance, ini = meia, 0.0
            if z > b["nasc"]:
                ini = max(0.0, float(np.interp(z + 0.09, arco[:len(arco) // 2 + 1, 1], arco[:len(arco) // 2 + 1, 0])) + w)
            q = [eixo + u * (ini + 0.01) + v * 0.045, eixo + u * alcance + v * 0.045, eixo + u * alcance - v * 0.045, eixo + u * (ini + 0.01) - v * 0.045]
            m.prisma(q, z, z + 0.075, mats[1], fundo=True)
            for x in np.arange(ini + 0.06, alcance, 0.11):   # pregos de cabeça
                for s in (-1, 1):
                    c = eixo + u * x + v * s * 0.050
                    m.prisma([c + u * 0.012 + v * 0.008, c - u * 0.012 + v * 0.008, c - u * 0.012 - v * 0.008, c + u * 0.012 - v * 0.008],
                             z + 0.026, z + 0.050, mats[1], fundo=True)


def misula(m, r, base, n, t, z, larg=0.34, sai=0.46, alt=0.36):
    """Mísula inclinada: barra tosca de granito que sobe para fora, de ponta redonda e arestas comidas (foto 64)."""
    # perfil de lado (afastamento da face, cota): começa dentro do muro e acaba em meia-lua
    eixo0, eixo1 = np.array([-0.45, 0.10]), np.array([sai * 0.80, alt + 0.03])
    d = (eixo1 - eixo0) / np.linalg.norm(eixo1 - eixo0)
    q = np.array([-d[1], d[0]])
    h = alt * 0.47
    a = np.linspace(-math.pi / 2, math.pi / 2, 7)
    P = np.vstack([eixo0 - q * h, eixo0 + d * 0.55 - q * h * 1.03, [eixo1 + d * h * 0.85 * math.cos(x) + q * h * math.sin(x) for x in a],
                   eixo0 + d * 0.55 + q * h * 0.97, eixo0 + q * h])
    P = P + r.normal(0, 0.008, P.shape)
    c, k = P.mean(0), len(P)
    V, aneis = [], ((-0.5, 0.80), (-0.36, 1.0), (0.36, 1.0), (0.5, 0.80))
    for s, e in aneis:
        for p in c + (P - c) * [1 - (1 - e) * 0.45, e]:
            V.append((*(base + t * s * larg + n * p[0]), z + p[1]))
    V = np.array(V)
    F = [(j * k + i, j * k + (i + 1) % k, (j + 1) * k + (i + 1) % k, (j + 1) * k + i) for j in range(3) for i in range(k)]
    F += [tuple(range(k - 1, -1, -1)), tuple(range(3 * k, 4 * k))]
    m0 = V.mean(0)
    f = F[0]
    if np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]) @ (V[list(f)].mean(0) - m0) < 0:
        F = [f[::-1] for f in F]
    m.solido(V, F, CANTARIA, (0.93, 0.92, 0.88))
