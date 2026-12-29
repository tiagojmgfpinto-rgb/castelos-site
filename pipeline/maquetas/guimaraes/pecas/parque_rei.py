"""Figura de D. Afonso Henriques (bronze de Soares dos Reis), modelada em volumes contínuos (campo de distâncias).

Eixos da figura: x para a direita dela, y para a frente, z para cima, em metros; z = 0 é o topo do pedestal (224,0).
Pose e medidas de medidas-paco.md §7 e das fotografias 129, 132, 133, 135, 137 a 140, 143 e 145: pé direito à frente, braço
direito cruzado para a esquerda com a mão a 1,41 m, espada inclinada com a ponta a 2,33 m (145: um pouco acima do elmo), escudo de amêndoa ao lado esquerdo
virado para fora, manto preso ao pescoço a cair do ombro direito até ao chão, elmo baixo com nasal, coifa, barba e bigode."""
import math

import numpy as np

PASSO = 0.0125
NORMAL_ESC = np.array([-0.95, 0.31, 0.0])           # o escudo vê-se de perfil na 145
MAO = np.array([-0.28, 0.33, 1.41])
PONTA = np.array([-0.49, -0.02, 2.33])


def _capsula(P, a, b, ra, rb):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    t = np.clip(((P - a) @ d) / (d @ d), 0, 1)
    return np.linalg.norm(P - a - t[..., None] * d, axis=-1) - (ra + (rb - ra) * t)


def _elip(P, c, r, rot=0.0):
    q = P - np.asarray(c, float)
    if rot:
        ca, sa = math.cos(rot), math.sin(rot)
        q = np.stack([q[..., 0] * ca + q[..., 1] * sa, -q[..., 0] * sa + q[..., 1] * ca, q[..., 2]], -1)
    r = np.asarray(r, float)
    k = np.linalg.norm(q / r, axis=-1)
    return (k - 1) * r.min() * np.where(k > 1, 1.0, 1.0)


def _loft(P, sec, pregas=None):
    """Secções elípticas (z, wx, wy, cx, cy) interpoladas; pregas(θ, z) multiplica o raio."""
    s = np.array(sec, float)
    z = P[..., 2]
    wx, wy, cx, cy = (np.interp(z, s[:, 0], s[:, i]) for i in (1, 2, 3, 4))
    dx, dy = P[..., 0] - cx, P[..., 1] - cy
    k = np.hypot(dx / wx, dy / wy)
    if pregas is not None:
        k = k / (1 + pregas(np.arctan2(dy, dx), z))
    d = (k - 1) * np.minimum(wx, wy)
    return np.maximum(d, np.maximum(s[0, 0] - z, z - s[-1, 0]))


def _uniao(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


COTA = [(0.46, 0.325, 0.265, 0, 0.0), (0.70, 0.300, 0.240, 0, 0.0), (1.00, 0.262, 0.205, 0, 0.0), (1.30, 0.232, 0.172, 0, 0), (1.38, 0.228, 0.165, 0, 0),
        (1.55, 0.252, 0.180, 0, 0.01), (1.72, 0.272, 0.185, 0, 0.005), (1.82, 0.255, 0.160, 0, 0), (1.88, 0.180, 0.125, 0, 0), (1.94, 0.100, 0.100, 0, 0.0)]
GIRO = math.radians(24)                             # a cabeça olha um pouco para a direita dela


def _cota(P):
    return _loft(P, COTA, lambda t, z: 0.035 * np.clip((1.25 - z) / 0.8, 0, 1) * np.sin(7 * t + 0.6))


def _mangas(P):
    d = _capsula(P, (0.225, 0.0, 1.79), (0.262, 0.12, 1.61), 0.100, 0.092)
    return np.minimum(d, _capsula(P, (-0.225, 0.0, 1.79), (-0.31, 0.04, 1.58), 0.100, 0.088))


CAB = 1.13                                           # a cabeça da 132 é grande para o corpo


def _cabeca(P):
    ca, sa = math.cos(-GIRO), math.sin(-GIRO)
    q = (P - np.array([0.0, 0.020, 2.072])) / CAB
    Q = np.stack([q[..., 0] * ca + q[..., 1] * sa, -q[..., 0] * sa + q[..., 1] * ca, q[..., 2]], -1)   # y da cabeça: para onde olha
    cara = _elip(Q, (0, 0.015, 0.0), (0.088, 0.108, 0.140))
    cara = _uniao(cara, _elip(Q, (0, 0.085, -0.045), (0.052, 0.040, 0.050)), 0.03)                      # maxilar
    for s in (1, -1):
        cara = np.maximum(cara, -_elip(Q, (s * 0.037, 0.128, 0.022), (0.023, 0.022, 0.014)))           # órbitas
        cara = np.minimum(cara, _capsula(Q, (s * 0.012, 0.124, 0.046), (s * 0.060, 0.104, 0.044), 0.011, 0.007))   # sobrolho
        cara = np.minimum(cara, _elip(Q, (s * 0.037, 0.106, 0.021), (0.013, 0.013, 0.010)))
        cara = np.minimum(cara, _capsula(Q, (s * 0.004, 0.142, -0.036), (s * 0.052, 0.112, -0.052), 0.013, 0.007))  # bigode
    cara = _uniao(cara, _capsula(Q, (0, 0.122, 0.038), (0, 0.148, -0.014), 0.010, 0.017), 0.012)       # nariz
    barba = _elip(Q, (0, 0.092, -0.098), (0.058, 0.048, 0.056)) + 0.004 * np.sin(Q[..., 0] * 260) * np.sin(Q[..., 2] * 90 + 1)
    cara = _uniao(cara, barba, 0.02)
    # coifa de malha: envolve a nuca e as faces e desce para os ombros
    coifa = _elip(Q, (0, -0.012, 0.0), (0.112, 0.126, 0.160))
    coifa = np.maximum(coifa, -_elip(Q, (0, 0.140, -0.02), (0.074, 0.100, 0.130)))
    gola = _loft(P, [(1.80, 0.18, 0.13, 0, 0.0), (1.88, 0.125, 0.112, 0, 0.0), (1.94, 0.092, 0.098, 0, 0.0), (2.02, 0.085, 0.090, 0, 0.0)])
    coifa = _uniao(coifa, gola / CAB, 0.03)
    # elmo baixo e arredondado, com aro, nervura e nasal
    elmo = np.maximum(_elip(Q, (0, 0.0, 0.050), (0.124, 0.142, 0.160)), 0.052 - Q[..., 2])
    aro = np.maximum(_elip(Q, (0, 0.0, 0.062), (0.131, 0.149, 0.30)), np.abs(Q[..., 2] - 0.066) - 0.017)
    faixa = np.maximum(_elip(Q, (0, 0.0, 0.050), (0.129, 0.147, 0.165)), np.maximum(np.abs(Q[..., 0]) - 0.013, 0.05 - Q[..., 2]))
    faixa2 = np.maximum(_elip(Q, (0, 0.0, 0.050), (0.129, 0.147, 0.165)), np.maximum(np.abs(Q[..., 1]) - 0.013, 0.05 - Q[..., 2]))
    nasal = _capsula(Q, (0, 0.150, 0.066), (0, 0.158, -0.004), 0.011, 0.013)
    return CAB * np.minimum.reduce([cara, coifa, elmo, aro, faixa, faixa2, nasal])


MANTO = [(0.10, 0.365, 0.32, 0.0, -0.10), (0.40, 0.375, 0.32, 0.01, -0.10), (0.80, 0.395, 0.30, 0.035, -0.095), (1.15, 0.405, 0.275, 0.04, -0.085), (1.45, 0.375, 0.235, 0.03, -0.065),
         (1.70, 0.335, 0.200, 0.01, -0.04), (1.80, 0.285, 0.180, 0.0, -0.02), (1.87, 0.200, 0.150, 0, 0.0), (1.93, 0.13, 0.125, 0, 0.0)]


def _manto(P):
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    fundo = np.clip((1.75 - z) / 1.2, 0, 1)
    d = _loft(P, MANTO, lambda t, h: (0.115 * np.sin(11 * t + 0.9 * np.sin(2.1 * h) + 0.7) + 0.045 * np.sin(18 * t + 2.0 * h)) * fundo)
    # corte da frente: à direita cobre o ombro e recua para baixo; à esquerda fica atrás do escudo
    lim = np.where(x > 0, 0.085 - 0.16 * np.clip((1.80 - z) / 0.5, 0, 1) - 0.05 * np.clip((1.3 - z) / 1.2, 0, 1), -0.06 - 0.05 * np.clip((1.8 - z) / 0.6, 0, 1))
    lim = lim + 0.012 * np.sin(9 * z)
    d = np.maximum(d, y - lim)
    # dobra solta do lado direito, à altura da cintura (129, 145)
    prega = _capsula(P, (0.385, -0.09, 1.50), (0.445, -0.07, 1.18), 0.030, 0.052)
    prega = np.minimum(prega, _capsula(P, (0.445, -0.07, 1.18), (0.405, -0.10, 0.92), 0.052, 0.022))
    d = _uniao(d, prega, 0.05)
    # gola do manto à volta do pescoço
    t = np.linspace(0, 2 * math.pi, 15)
    anel = [(0.155 * math.cos(a), 0.012 + 0.140 * math.sin(a), 1.868 - 0.045 * math.sin(a)) for a in t]
    g = np.minimum.reduce([_capsula(P, a, b, 0.028, 0.028) for a, b in zip(anel[:-1], anel[1:])])
    g = np.minimum(g, _capsula(P, (0.13, 0.10, 1.835), (0.255, 0.03, 1.835), 0.028, 0.035))
    return _uniao(d, g, 0.03)


def _membros(P):
    # braço direito nu do cotovelo à mão, cruzado à frente
    cot = (0.205, 0.265, 1.475)
    d = _capsula(P, (0.255, 0.11, 1.65), cot, 0.074, 0.062)
    d = _uniao(d, _capsula(P, cot, (0.00, 0.325, 1.445), 0.062, 0.056), 0.02)
    d = _uniao(d, _capsula(P, (0.00, 0.325, 1.445), (-0.20, 0.335, 1.42), 0.056, 0.036), 0.02)
    d = _uniao(d, _elip(P, MAO + [0.02, 0, 0], (0.060, 0.046, 0.044)), 0.02)
    e = np.array([-0.17, -0.38, 0.86])
    e /= np.linalg.norm(e)
    for k in range(4):                                # dedos fechados à volta do punho
        c = MAO + e * (0.030 - 0.022 * k)
        d = np.minimum(d, _capsula(P, c + [0.010, 0.045, 0], c + [-0.038, 0.030, 0.0], 0.0125, 0.0115))
        d = np.minimum(d, _capsula(P, c + [-0.038, 0.030, 0.0], c + [-0.040, -0.020, 0.0], 0.0115, 0.0105))
    # braço esquerdo por trás do escudo
    d = np.minimum(d, _capsula(P, (-0.31, 0.04, 1.58), (-0.335, 0.12, 1.36), 0.066, 0.056))
    d = _uniao(d, _capsula(P, (-0.335, 0.12, 1.36), (-0.335, 0.27, 1.14), 0.056, 0.040), 0.02)
    d = _uniao(d, _elip(P, (-0.335, 0.30, 1.09), (0.045, 0.045, 0.052)), 0.02)
    return d


def _pernas(P):
    d = _capsula(P, (0.115, 0.13, 0.17), (0.11, 0.06, 0.52), 0.062, 0.080)
    d = np.minimum(d, _capsula(P, (-0.115, -0.02, 0.17), (-0.11, 0.0, 0.52), 0.062, 0.080))
    # botas pontiagudas; a direita avança
    for (x, y, a) in ((0.115, 0.12, 0.10), (-0.115, -0.03, -0.35)):
        ux, uy = math.sin(a), math.cos(a)
        d = _uniao(d, _capsula(P, (x - 0.03 * ux, y - 0.03 * uy, 0.135), (x + 0.12 * ux, y + 0.12 * uy, 0.125), 0.056, 0.046), 0.03)
        d = _uniao(d, _capsula(P, (x + 0.12 * ux, y + 0.12 * uy, 0.122), (x + 0.26 * ux, y + 0.26 * uy, 0.108), 0.044, 0.014), 0.02)
    return d


def _tunica(P):
    d = _loft(P, [(0.385, 0.300, 0.240, 0, 0), (0.50, 0.295, 0.238, 0, 0)], lambda t, z: 0.045 * np.sin(15 * t))
    return np.maximum(d, 0.41 - 0.0 - P[..., 2] + 0.03 * (np.abs(P[..., 0]) < 0.0))


def _cinto(P):
    d = np.maximum(_loft(P, [(1.2, 0.248, 0.188, 0, 0), (1.5, 0.248, 0.188, 0, 0)]), np.abs(P[..., 2] - 1.372) - 0.026)
    return np.minimum(d, _capsula(P, (0.02, 0.185, 1.372), (0.06, 0.182, 1.372), 0.022, 0.022))


def campo_todo(P):
    esc = _uniao(_cota(P), _mangas(P), 0.035)
    return np.minimum.reduce([esc, _tunica(P), _cinto(P), _pernas(P), _cabeca(P), _manto(P), _membros(P)])


def malha(alvo=26000):
    """(V, F, escamas, luz): triângulos da figura; escamas marca os da cota de malha e das mangas; luz (0 a 1) é a
    abertura de cada vértice (quanto do volume à volta está vazio), que escurece as dobras como na fotografia."""
    import bpy
    from skimage.measure import marching_cubes
    x, y, z = np.arange(-0.56, 0.60, PASSO), np.arange(-0.56, 0.48, PASSO), np.arange(0.06, 2.36, PASSO)
    campo = np.empty((len(x), len(y), len(z)), np.float32)
    XY = np.stack(np.meshgrid(x, y, indexing="ij"), -1)
    for k in range(0, len(z), 24):
        zz = z[k:k + 24]
        P = np.concatenate([np.repeat(XY[:, :, None], len(zz), 2), np.broadcast_to(zz, (*XY.shape[:2], len(zz)))[..., None]], -1)
        campo[:, :, k:k + 24] = campo_todo(P)
    campo[0], campo[-1], campo[:, 0], campo[:, -1], campo[:, :, 0], campo[:, :, -1] = 1, 1, 1, 1, 1, 1
    V, F, _, _ = marching_cubes(campo, 0.0, spacing=(PASSO,) * 3)
    V = V + [x[0], y[0], z[0]]
    me = bpy.data.meshes.new("rei_bruto")
    me.from_pydata(V.tolist(), [], F.tolist())
    ob = bpy.data.objects.new("rei_bruto", me)
    bpy.context.scene.collection.objects.link(ob)
    m = ob.modifiers.new("d", "DECIMATE")
    m.ratio = alvo / len(F)
    dg = bpy.context.evaluated_depsgraph_get()
    me2 = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    V = np.array([v.co for v in me2.vertices])
    F = np.array([tuple(p.vertices) for p in me2.polygons])
    bpy.data.objects.remove(ob), bpy.data.meshes.remove(me), bpy.data.meshes.remove(me2)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    if (V[F[:, 0]] * n).sum() < 0:
        F = F[:, ::-1]
    c = V[F].mean(1)[:, None, :]
    esc = np.minimum(_cota(c), _mangas(c))[:, 0]
    out = np.minimum.reduce([_tunica(c), _cinto(c), _pernas(c), _cabeca(c), _manto(c), _membros(c)])[:, 0]
    N = np.zeros_like(V)
    nf = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(N, F[:, k], nf)
    N /= np.maximum(np.linalg.norm(N, axis=1), 1e-9)[:, None]
    luz = sum(np.clip(campo_todo((V + N * h)[:, None, :])[:, 0] / h, 0, 1) for h in (0.02, 0.045, 0.09)) / 3
    return V, F, esc < out, luz


def lamina(a, b, w0, w1, esp, eixo, bico=0.10):
    """Lâmina de secção em losango de a até b, larga ao longo de `eixo`."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    u = d / np.linalg.norm(d)
    e = np.asarray(eixo, float) - (np.asarray(eixo, float) @ u) * u
    e /= np.linalg.norm(e)
    n = np.cross(u, e)
    V, F = [], []
    for t, w, g in ((0, w0, esp), (1 - bico, w1, esp * 0.8), (1.0, 0.004, 0.002)):
        c = a + d * t
        V += [c + e * w / 2, c + n * g / 2, c - e * w / 2, c - n * g / 2]
    for k in (0, 4):
        for i in range(4):
            j = (i + 1) % 4
            F += [(k + i, k + j, k + 4 + j), (k + i, k + 4 + j, k + 4 + i)]
    F += [(0, 2, 1), (0, 3, 2), (8, 9, 10), (8, 10, 11)]
    return np.array(V), np.array(F)


def tubo(P, r, k=8):
    """Tubo ao longo de uma linha; r: raio ou lista de raios."""
    P = np.asarray(P, float)
    r = np.broadcast_to(r, len(P))
    T = np.gradient(P, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    h = np.array([0.31, 0.2, 0.93]) if abs(T[0][2]) < 0.8 else np.array([0.9, 0.3, 0.1])
    V, F = [], []
    for p, t, q in zip(P, T, r):
        a = np.cross(t, h)
        a /= np.linalg.norm(a)
        b = np.cross(t, a)
        V += [p + q * (a * math.cos(g) + b * math.sin(g)) for g in 2 * math.pi * np.arange(k) / k]
    for i in range(len(P) - 1):
        for j in range(k):
            a, b = i * k + j, i * k + (j + 1) % k
            F += [(a, b, b + k), (a, b + k, a + k)]
    n = len(V)
    V += [P[0], P[-1]]
    F += [(n, (j + 1) % k, j) for j in range(k)] + [(n + 1, n - k + j, n - k + (j + 1) % k) for j in range(k)]
    return np.array(V), np.array(F)


def espada():
    """[(V, F)]: lâmina, guarda de pontas enroladas, punho, pomo e a haste que desce da mão à base."""
    d = PONTA - MAO
    d /= np.linalg.norm(d)
    lado = np.cross(d, [0.3, 0.9, 0.2])
    lado /= np.linalg.norm(lado)
    pc = [lamina(MAO + d * 0.075, PONTA, 0.052, 0.036, 0.014, lado, 0.05), tubo([MAO - d * 0.10, MAO + d * 0.08], 0.017)]
    g = MAO + d * 0.075
    pts = [g + lado * s + d * (0.10 * abs(s) / 0.115) ** 2 * 3.5 for s in np.linspace(-0.115, 0.115, 11)]
    pc.append(tubo(pts, [0.012, 0.016, 0.014, 0.014, 0.016, 0.020, 0.016, 0.014, 0.014, 0.016, 0.012]))
    pc.append(tubo([MAO - d * 0.135, MAO - d * 0.115, MAO - d * 0.095], [0.014, 0.030, 0.014], 10))
    pc.append(lamina((-0.315, 0.345, 1.30), (-0.325, 0.30, 0.075), 0.046, 0.034, 0.020, (1, 0.2, 0), 0.03))
    return pc


def escudo():
    """[(V, F)]: amêndoa abaulada com cercadura, folhagem, cruz de braços alargados e umbo em bico."""
    n = NORMAL_ESC / np.linalg.norm(NORMAL_ESC)
    t = np.array([-n[1], n[0], 0.0]) * -1           # ao longo do escudo, para a frente da figura
    c0 = np.array([-0.425, 0.115, 0.0])
    Z0, Z1, W = 0.065, 1.35, 0.30

    def meia(z):
        u = (z - Z0) / (Z1 - Z0)
        return W * (np.sqrt(np.clip(1 - ((u - 0.74) / 0.26) ** 2, 0, 1)) if u > 0.74 else (u / 0.74) ** 0.72)

    def ponto(s, z, d=0.0):
        u = (z - Z0) / (Z1 - Z0)
        return c0 + t * s + n * (0.085 * (1 - (s / W) ** 2) * min(1, u * 2.2) + d) + np.array([0, 0, z]) + np.array([0, 0.05 * (1 - u), 0]) * 0

    pc = []
    for esp, inv in ((0.0, False), (-0.03, True)):
        zs = Z0 + (Z1 - Z0) * np.concatenate([np.linspace(0.001, 0.74, 15)[:-1], 0.74 + 0.26 * np.sin(np.linspace(0, math.pi / 2, 9)) * 0.9995])
        V = [ponto(a * meia(z), z, esp) for z in zs for a in np.linspace(-1, 1, 11)]
        F = []
        for i in range(len(zs) - 1):
            for j in range(10):
                a, b = i * 11 + j, (i + 1) * 11 + j
                F += [(a, a + 1, b + 1), (a, b + 1, b)]
        V, F = np.array(V), np.array(F)
        nn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]).sum(0)
        if (nn @ n > 0) == inv:
            F = F[:, ::-1]
        pc.append((V, F))
    ang = np.linspace(0, 1, 45)
    borda = []
    for u in ang:                                   # contorno: de baixo pela frente até ao topo e volta
        k = 1 - abs(2 * u - 1)
        z = Z0 + (Z1 - Z0) * (0.74 * (k / 0.7) if k < 0.7 else 0.74 + 0.26 * math.sin((k - 0.7) / 0.3 * math.pi / 2))
        s = meia(min(z, Z1 - 1e-4)) * (1 if u < 0.5 else -1)
        borda.append((s, z))
    pc.append(tubo([ponto(s, z, -0.012) for s, z in borda], 0.021, 8))
    # folhagem: enrolados ao longo da cercadura
    P = np.array(borda)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    onda = []
    for q in np.linspace(0.05, L[-1] - 0.05, 90):
        s, z = np.interp(q, L, P[:, 0]), np.interp(q, L, P[:, 1])
        onda.append(ponto(s * (0.86 + 0.045 * math.sin(q * 46)), z - 0.02 * (z > 0.9) * 1 + 0.012 * math.cos(q * 46), 0.004))
    pc.append(tubo(onda, 0.0085, 5))
    zc = 0.95
    for a, b in (((0, 0.05), (0, 0.30)), ((0, -0.05), (0, -0.34)), ((0.05, 0), (0.185, 0)), ((-0.05, 0), (-0.185, 0))):
        a, b = np.array(a), np.array(b)
        u = (b - a) / np.linalg.norm(b - a)
        w = np.array([-u[1], u[0]])
        q = [a - w * 0.014, a + w * 0.014, b + w * 0.050, b - w * 0.050]
        V = [ponto(s, zc + z, 0.012) for s, z in q] + [ponto(s, zc + z, -0.004) for s, z in q]
        F = np.array([(0, 1, 2), (0, 2, 3)] + [f for i in range(4) for f in ((i, i + 4, (i + 1) % 4 + 4), (i, (i + 1) % 4 + 4, (i + 1) % 4))])
        V = np.array(V)
        if np.cross(V[1] - V[0], V[2] - V[0]) @ n < 0:
            F = F[:, ::-1]
        pc.append((V, F))
    c = ponto(0, zc, 0.0)
    pc.append(tubo([c, c + n * 0.02, c + n * 0.035, c + n * 0.075], [0.048, 0.042, 0.022, 0.003], 12))
    return pc


def rochedo(semente=4):
    """Rochedo facetado atrás do pé esquerdo (129, 135, 138), até meia altura da canela."""
    from kit.arvores import _ico
    r = np.random.default_rng(semente)
    v, f = _ico(2)
    v = v / np.linalg.norm(v, axis=1)[:, None]
    k = 1 + 0.16 * np.sin(3.1 * v[:, 0] + 2 * v[:, 2]) + r.uniform(-0.10, 0.10, len(v))
    V = v * k[:, None] * [0.25, 0.20, 0.30] + [-0.17, -0.26, 0.20]
    V[:, 2] = np.maximum(V[:, 2], 0.03)
    return V, np.asarray(f)
