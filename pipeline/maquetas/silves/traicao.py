"""Porta da Traição (pano norte-diagonal, junto ao cubelo norte): postigo em arco na face de dentro da muralha, porta de madeira,
escada funda entre dois muros e o muro de tijolo que segura o terreiro norte.

Fontes: fotografia do Tiago de 28 dez. 2026 (de dentro, a olhar para noroeste), a 004 do Commons (muro de tijolo) e a nuvem do LiDAR
de 2024: chão de baixo a 53,85 m, terreiro a 55,1 m, muro de tijolo a 55,35 m, escada de 53,7 m até à soleira a 51,45 m. Por fora vê-se
no Street View (rua de Trás dos Muros, jun. 2014 e mar. 2026) um arco baixo no mesmo eixo, meio tapado pela erva: medido com a câmara do
panorama (c. 1,25 m de vão, fecho a 53,0 m).
"""
import math

import numpy as np
import shapely

from formas import Face, aduelas_arco, arco_redondo, caixa, face_n, linha_redonda, tunel

Z_BAIXO, Z_ALTO, Z_TIJOLO, Z_SOLEIRA = 53.86, 55.12, 55.36, 51.46
LARG_VAO, Z_ARRANQUE, RECUO = 1.65, 53.58, 0.75
ESP_PANO = 2.3
LARG_FORA, Z_FECHO_FORA, Z_SOL_FORA, RECUO_FORA = 1.25, 53.02, 51.30, 0.55
N_DEG, MEIA_L, ESP_MURO = 12, 0.80, 0.48
N_PANO = np.array([-0.8321, 0.5547])            # normal do pano para fora
PORTA = np.array([-30.03, 51.04])               # centro do vão, na face de dentro (fotografia do Tiago)
_REF, _T = np.array([-29.72, 51.50]), np.array([0.5547, 0.8321])      # abcissas ao longo do pano, para a torre norte
Z_ADARVE, S_DEG, N_ADARVE = (57.50, 58.30), (2.45, 3.45), 4
_P0, _U = np.array([-26.91, 46.74]), np.array([-0.4472, 0.8944])
# muro de tijolo: face virada ao chão de baixo, da muralha para sul; o troço entre y 41,5 e 38 está debaixo da copa e é a ligação direta
TIJOLO = np.array([(-28.64, 54.32), (-22.05, 42.55), (-22.25, 41.60), (-23.30, 41.30), (-24.15, 40.60), (-24.15, 37.60), (-21.75, 37.55), (-21.72, 34.0), (-21.715, 33.2), (-21.71, 32.8), (-21.70, 31.70)])
ESP_TIJOLO, FAIXA = 0.30, 1.45


def _eixo(n=40):
    """Eixo da escada: direito e, no fim, a virar para a porta."""
    canto = _P0 + _U * 4.84 + (PORTA - _REF) * 0.9
    a, b = canto - (canto - _P0) / np.linalg.norm(canto - _P0) * 1.1, PORTA + N_PANO * -0.02
    t = np.linspace(0, 1, n)[:, None]
    return np.vstack([_P0, (1 - t) ** 2 * a + 2 * t * (1 - t) * canto + t ** 2 * b])


EIXO = _eixo()
_LS = shapely.LineString(EIXO)


def _bordos(s):
    """Pontos dos dois bordos da escada à abcissa s do eixo (esquerda de quem desce, direita)."""
    p, q = (np.array(_LS.interpolate(min(max(x, 0), _LS.length)).coords[0]) for x in (s - 0.12, s + 0.12))
    t = (q - p) / np.linalg.norm(q - p)
    m = np.array(_LS.interpolate(s).coords[0])
    w = MEIA_L if s < _LS.length - 1.0 else MEIA_L + (LARG_VAO / 2 - MEIA_L) * (s - _LS.length + 1.0)
    e = np.array([-t[1], t[0]])
    return m + e * w, m - e * w


_SS = np.linspace(0, _LS.length, 25)
_ESQ, _DIR = (np.array(v) for v in zip(*[_bordos(s) for s in _SS]))


def _para_dentro(P):
    """Prolonga o fim de uma linha 0,5 m para dentro da muralha."""
    return np.vstack([P, P[-1] + N_PANO * 0.5])


VALA = shapely.Polygon(np.vstack([_para_dentro(_ESQ), _para_dentro(_DIR)[::-1]])).buffer(0)
_V = (EIXO[1] - _P0) / np.linalg.norm(EIXO[1] - _P0)
_e = np.array([_V[1], -_V[0]])
_ATRAS = shapely.Polygon([_P0 + _e * 3 + _V * 0.02, _P0 - _e * 3 + _V * 0.02, _P0 - _e * 3 - _V * 2, _P0 + _e * 3 - _V * 2])
MUROS = VALA.buffer(ESP_MURO, join_style="mitre", cap_style="flat").difference(VALA)
_LT = shapely.LineString(TIJOLO)
# a faixa de trás do muro de tijolo (a nascente) leva o salto do terreno, que na grelha de 0,5 m saía em rampa pela face
_TRAS = _LT.buffer(FAIXA, single_sided=True, join_style="mitre")
if not _TRAS.contains(shapely.Point(-24.0, 47.5)):
    _TRAS = _LT.buffer(-FAIXA, single_sided=True, join_style="mitre")
_TRAS = shapely.make_valid(_TRAS).buffer(0)
_LADO_ALTO = shapely.Polygon(np.vstack([TIJOLO, [(-10, 31.7), (-10, 62), (-28.15, 62)]])).buffer(0)


def buraco():
    """Onde o chão é o desta obra: escada, bordo dos muros dela, muro de tijolo e a faixa de trás."""
    vala = VALA.buffer(ESP_MURO - 0.12, join_style="mitre").difference(_ATRAS)      # à cabeça da escada o chão encosta ao primeiro degrau
    c, t, n = PORTA + N_PANO * ESP_PANO, _T * (LARG_FORA / 2 + 0.05), N_PANO
    nicho = shapely.Polygon([c + t - n * 0.01, c - t - n * 0.01, c - t - n * (RECUO_FORA + 0.2), c + t - n * (RECUO_FORA + 0.2)])      # o arco de fora
    return shapely.union_all([vala, nicho, _TRAS.intersection(_LADO_ALTO).buffer(-0.01)])


def terreno(X, Y, Z):
    """Chão de baixo plano a 53,86 m e terreiro a 55,12 m, com o salto escondido na faixa do muro."""
    p = shapely.points(X.ravel(), Y.ravel())
    perto = shapely.box(-34.5, 31, -17, 56).buffer(0.1)
    i = np.nonzero(shapely.contains(perto, p))[0]
    d = shapely.distance(_LT, p[i])
    alto = shapely.contains(_LADO_ALTO, p[i]) & (d > FAIXA / 2)
    z = Z.ravel().copy()
    y = Y.ravel()[i]
    cima = np.interp(y, [31.7, 32.4, 33.4, 34.5, 42.0], [53.86, 54.3, 54.85, 54.95, Z_ALTO])
    w = np.clip((5.0 - d) / 2.0, 0, 1)                        # a mais de 5 m do muro fica o medido
    baixo = ~alto & (y > 31.6)
    z[i] = np.where(alto, z[i] * (1 - w) + cima * w, np.where(baixo, Z_BAIXO, z[i]))
    return z.reshape(Z.shape)


def vao():
    """(s relativo ao centro, contorno) do vão na face de dentro."""
    return arco_redondo(0.0, LARG_VAO, Z_SOLEIRA - 0.02, Z_ARRANQUE, 14)


def vao_fora():
    """O mesmo para a face de fora."""
    return arco_redondo(0.0, LARG_FORA, Z_SOL_FORA, Z_FECHO_FORA - LARG_FORA / 2, 12)


def _arco_fora(m, F, sc):
    """Arco baixo na face de fora, com aduelas à face e o fundo na sombra."""
    c = [(sc + s, z) for s, z in vao_fora()]
    tunel(m, F.pts(c), F.pts(c, -RECUO_FORA), "muro", "muro_topo")
    face_n(m, F.pts(c, -RECUO_FORA), F.n3, "sombra")
    r, zi = LARG_FORA / 2, Z_FECHO_FORA - LARG_FORA / 2
    aduelas_arco(m, F, linha_redonda(sc, r, zi, 11), linha_redonda(sc, r + 0.28, zi, 11), ["cantaria_lisa"], saliencia=0.010, folga=0.005)


def _muro_escada(m, P, sinal, capa):
    """Muro de um lado da escada: face para a vala, da terra ao nível do chão, e capa de pedra gasta."""
    P = _para_dentro(P)
    n = len(P)
    t = np.gradient(P, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    e = np.stack([-t[:, 1], t[:, 0]], 1) * sinal
    Q = P + e * ESP_MURO
    r = np.random.default_rng(5 if sinal > 0 else 6)
    P = P + e * r.uniform(-0.01, 0.01, n)[:, None] * (np.arange(n) < n - 4)[:, None]       # bordo gasto
    z = Z_BAIXO + 0.05 + r.uniform(-0.03, 0.03, n)
    for a in range(n - 1):
        b = a + 1
        face_n(m, [(*P[a], Z_SOLEIRA - 0.4), (*P[b], Z_SOLEIRA - 0.4), (*P[b], z[b]), (*P[a], z[a])], np.append(-(e[a] + e[b]), 0), "muro")
        face_n(m, [(*P[a], z[a]), (*P[b], z[b]), (*Q[b], z[b] - 0.02), (*Q[a], z[a] - 0.02)], (0, 0, 1), capa)
        face_n(m, [(*Q[a], Z_BAIXO - 0.4), (*Q[b], Z_BAIXO - 0.4), (*Q[b], z[b] - 0.02), (*Q[a], z[a] - 0.02)], np.append(e[a] + e[b], 0), "muro")
    face_n(m, [(*P[0], Z_SOLEIRA - 0.4), (*Q[0], Z_SOLEIRA - 0.4), (*Q[0], z[0] - 0.02), (*P[0], z[0])], np.append(-t[0], 0), "muro")


def _escada(m):
    """Doze degraus baixos e gastos, de bordo a bordo, e o patamar à porta."""
    s = np.linspace(0.0, _LS.length - 0.55, N_DEG + 1)
    zs = Z_BAIXO - (Z_BAIXO - Z_SOLEIRA) * np.arange(1, N_DEG + 1) / N_DEG
    fim = np.append(s[1:N_DEG], _LS.length)
    z0 = Z_BAIXO
    for k in range(N_DEG):
        (a, b), (c, d) = _bordos(s[k]), _bordos(fim[k])
        meio = (np.array(_bordos((s[k] + fim[k]) / 2)))
        z = float(zs[k])
        t = np.append((c + d) / 2 - (a + b) / 2, 0)
        lado = (a - b) / np.linalg.norm(a - b) * 0.06      # entram nos muros: sem frestas dos lados
        a, b, c, d, meio = a + lado, b - lado, c + lado, d - lado, meio + np.array([lado, -lado])
        t2 = t[:2] / np.linalg.norm(t[:2]) * (0.035 if 0 < k < N_DEG - 1 else 0.0)
        c, d = c + t2, d + t2                            # focinho sobre o degrau de baixo
        face_n(m, [(*a, z), (*meio[0], z), (*c, z), (*d, z), (*meio[1], z), (*b, z)], (0, 0, 1), "degrau_gasto")
        if k < N_DEG - 1:
            face_n(m, [(*c, z), (*d, z), (*d, z - 0.05), (*c, z - 0.05)], t, "degrau_gasto")
            face_n(m, [(*c, z - 0.05), (*d, z - 0.05), (*(d - t2), z - 0.05), (*(c - t2), z - 0.05)], (0, 0, -1), "sombra")
        face_n(m, [(*a, z), (*b, z), (*b, z0), (*a, z0)], t, "muro" if k else "degrau_gasto")
        z0 = z


def _porta(m, F):
    """Vão em arco com aduelas radiais e uma folha de tábuas recuada, com a tranca de madeira (fotografia do Tiago)."""
    c = vao()
    L = F.L / 2
    cont = [(L + s, z) for s, z in c]
    A, B = F.pts(cont), F.pts(cont, -RECUO)
    tunel(m, A, B, "muro", "muro_topo")
    face_n(m, B, F.n3, "sombra")
    r = LARG_VAO / 2
    k = 13
    aduelas_arco(m, F, linha_redonda(L, r, Z_ARRANQUE, k), linha_redonda(L, r + 0.34, Z_ARRANQUE, k), ["cantaria_lisa"], saliencia=0.012, folga=0.005)
    # folha: tábuas até às nascenças; por cima, na sombra do arco, a mesma folha recortada pela curva
    n = 5
    for j in range(n):
        s0, s1 = L - r + 0.03 + j * (2 * r - 0.06) / n, L - r + 0.03 + (j + 1) * (2 * r - 0.06) / n - 0.012
        zc = [Z_ARRANQUE + math.sqrt(max(r * r - (s - L) ** 2, 0)) - 0.02 for s in (s0, s1)]
        q = [(s0, Z_SOLEIRA + 0.03), (s1, Z_SOLEIRA + 0.03), (s1, zc[1]), (s0, zc[0])]
        face_n(m, F.pts(q, -RECUO + 0.07), F.n3, "madeira_traicao")
    for z, h in ((Z_SOLEIRA + 1.05, 0.10), (Z_SOLEIRA + 0.12, 0.09)):
        q = [(L - r + 0.02, z), (L + r - 0.02, z), (L + r - 0.02, z + h), (L - r + 0.02, z + h)]
        face_n(m, F.pts(q, -RECUO + 0.12), F.n3, "madeira_gasta")
        face_n(m, [*F.pts(q[2:], -RECUO + 0.12), *F.pts(q[2:], -RECUO + 0.07)[::-1]], (0, 0, 1), "madeira_gasta")
    m.barra(F.p(L - r + 0.30, Z_SOLEIRA + 0.95, -RECUO + 0.14), F.p(L - r + 0.30, Z_SOLEIRA + 1.30, -RECUO + 0.14), 0.018, "ferro")


def _tijolo(m):
    """Muro de ladrilho com capa, a acompanhar o salto de 1,25 m, e a faixa de terra por trás dele."""
    P = TIJOLO
    lado = 1 if _LADO_ALTO.contains(shapely.Point(*((P[0] + P[1]) / 2 + np.array([-(P[1] - P[0])[1], (P[1] - P[0])[0]]) * 0.05))) else -1

    def desl(d):
        out = []
        for i in range(len(P)):
            ns = []
            for a, b in ((i - 1, i), (i, i + 1)):
                if a >= 0 and b < len(P):
                    t = (P[b] - P[a]) / np.linalg.norm(P[b] - P[a])
                    ns.append(np.array([-t[1], t[0]]) * lado)
            bi = np.sum(ns, 0)
            out.append(P[i] + bi * d * (1.0 if len(ns) == 1 else 2 / max(float(bi @ bi), 0.8)))
        return np.array(out)
    topo = np.interp(P[:, 1], [31.7, 32.8, 33.2], [54.30, 55.10, Z_TIJOLO])
    f, t_, b0, b1 = P, desl(ESP_TIJOLO), desl(-0.03), desl(ESP_TIJOLO + 0.02)
    s = 0.0
    for a in range(len(P) - 1):
        b = a + 1
        L = float(np.linalg.norm(P[b] - P[a]))
        tg = (P[b] - P[a]) / L
        n_alto = np.append(np.array([-tg[1], tg[0]]) * lado, 0)
        for X, nn, zp in ((f, -n_alto, 53.2), (t_, n_alto, 53.6)):
            q = [(*X[a], zp), (*X[b], zp), (*X[b], topo[b] - 0.08), (*X[a], topo[a] - 0.08)]
            uv = [(s, zp), (s + L, zp), (s + L, topo[b] - 0.08), (s, topo[a] - 0.08)]
            v1, v2 = np.array(q[1]) - q[0], np.array(q[2]) - q[0]
            ok = float(np.cross(v1, v2) @ nn) > 0
            m.face(q if ok else q[::-1], "tijolo_traicao", uv if ok else uv[::-1])
        for X, nn in ((b0, -n_alto), (b1, n_alto)):
            face_n(m, [(*X[a], topo[a] - 0.08), (*X[b], topo[b] - 0.08), (*X[b], topo[b]), (*X[a], topo[a])], nn, "tijolo_traicao")
        face_n(m, [(*b0[a], topo[a]), (*b0[b], topo[b]), (*b1[b], topo[b]), (*b1[a], topo[a])], (0, 0, 1), "tijolo_traicao")
        s += L
    k = len(P) - 1
    face_n(m, [(*f[k], 53.2), (*t_[k], 53.2), (*t_[k], topo[k]), (*f[k], topo[k])], np.append((P[k] - P[k - 1]) / np.linalg.norm(P[k] - P[k - 1]), 0), "tijolo_traicao")


def construir(Malha, pai, F, cota, vcor, fora):
    """F: face de dentro do pano, com o vão ao meio (a parede com o furo é do pano)."""
    m = Malha(["muro", "muro_topo", "sombra", "madeira_traicao", "madeira_gasta", "ferro", "cantaria_lisa", "degrau_gasto"])
    _escada(m)
    _muro_escada(m, _ESQ, 1, "muro_topo")
    _muro_escada(m, _DIR, -1, "degrau_gasto")
    _porta(m, F)
    _arco_fora(m, *fora)
    m.objeto("porta_traicao", "traicao", pai, uv=2.0, vcor=vcor, recalc=False)
    m = Malha(["tijolo_traicao", "chao_terreiro"])
    _tijolo(m)
    g = _TRAS.union(_LT.buffer(FAIXA + 0.35, join_style="mitre")).intersection(_LADO_ALTO)      # entra 0,35 m por cima do chão da grelha; por baixo do muro não se vê
    g = shapely.segmentize(g, 0.4)
    for t in shapely.get_parts(shapely.constrained_delaunay_triangles(g)):
        q = np.array(t.exterior.coords)[:3]
        q = q if (q[1] - q[0])[0] * (q[2] - q[0])[1] > (q[1] - q[0])[1] * (q[2] - q[0])[0] else q[::-1]
        m.face([(x, y, 0.015 + _cima(y)) for x, y in q], "chao_terreiro", [(2 * x / 9.0, 2 * y / 9.0) for x, y in q])
    for an in (g.exterior,) if g.geom_type == "Polygon" else [p.exterior for p in g.geoms]:      # saia: fecha a junta com o chão da grelha
        c = np.array(an.coords)
        for a, b in zip(c[:-1], c[1:]):
            z = [_cima(p[1]) for p in (a, b)]
            if np.linalg.norm(b - a) < 1e-6 or shapely.distance(_LT, shapely.Point(*(a + b) / 2)) < FAIXA:
                continue
            n = np.array([(b - a)[1], -(b - a)[0]]) / np.linalg.norm(b - a) * (0.4 if an.is_ccw else -0.4)
            q = [(*a, z[0] + 0.015), (*b, z[1] + 0.015), (*(b + n), z[1] - 0.12), (*(a + n), z[0] - 0.12)]      # deitada, para não fazer sombra
            q = q if (q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) > (q[1][1] - q[0][1]) * (q[2][0] - q[0][0]) else q[::-1]
            m.face(q, "chao_terreiro", [(2 * x / 9.0, 2 * y / 9.0) for x, y, _z in q])
    m.objeto("muro_tijolo_norte", "traicao", pai, uv=2.0, recalc=False)
    return {"soleira": Z_SOLEIRA, "vao": [LARG_VAO, round(Z_ARRANQUE + LARG_VAO / 2, 2)], "degraus": N_DEG, "chao_de_baixo": Z_BAIXO, "terreiro": Z_ALTO,
            "muro_tijolo": Z_TIJOLO, "desnivel": round(Z_BAIXO - Z_SOLEIRA, 2)}


def _cima(y):
    return float(np.interp(y, [31.7, 32.4, 33.4, 34.5, 42.0], [53.86, 54.3, 54.85, 54.95, Z_ALTO]))


def face_do_pano(p0, p1):
    return Face(p0, p1, -N_PANO)


def z_adarve(p):
    """Cota do adarve do pano norte-diagonal: plano a 57,50 m e, junto à torre, quatro degraus até ao patamar de 58,30 m (LiDAR)."""
    s = float((np.asarray(p, float) - _REF) @ _T)
    k = math.ceil((s - S_DEG[0]) / (S_DEG[1] - S_DEG[0]) * N_ADARVE - 1e-6)
    return Z_ADARVE[0] + (Z_ADARVE[1] - Z_ADARVE[0]) * min(max(k, 0), N_ADARVE) / N_ADARVE


def degraus_adarve(m, dent, par, torre):
    """Quatro degraus e o patamar encostado à torre norte (fotografia do Tiago; nuvem: 57,55 m antes e 58,30 m depois)."""
    s = (dent - _REF) @ _T
    o = np.argsort(s)
    em = lambda V, x: np.array([np.interp(x, s[o], V[o, k]) for k in (0, 1)])      # noqa: E731
    lim = [*np.linspace(*S_DEG, N_ADARVE + 1)[:-1], float(min(s.max(), 6.5))]
    for a, b in zip(lim[:-1], lim[1:]):
        q = shapely.Polygon([em(dent, a), em(par, a), em(par, b), em(dent, b)]).buffer(0).difference(torre)
        z = z_adarve(em(dent, (a + min(b, a + 0.2)) / 2))
        for g in shapely.get_parts(q):
            if g.geom_type == "Polygon" and g.area > 0.02:
                caixa(m, np.array(g.exterior.coords)[:-1], Z_ADARVE[0] - 0.05, z, "muro", "muro_topo")
    return {"degraus": N_ADARVE, "de": Z_ADARVE[0], "a": Z_ADARVE[1]}
