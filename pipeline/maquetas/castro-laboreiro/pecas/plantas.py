"""Erva, giestas, urzes, fetos e árvores de Castro Laboreiro, em geometria e por instâncias.

As plantas são malhas de hastes e raminhos (sem folhas recortadas por alfa, que a oclusão do visor desenha como retângulos
escuros) e há poucos modelos de cada tipo, postos muitas vezes com outra volta e outro tamanho. No GLB publicado as
cópias passam a EXT_mesh_gpu_instancing (instanciar), para o ficheiro e o telemóvel aguentarem milhares de tufos.
"""
import json
import math
import struct

import numpy as np


def _malha(nome, V, F, C, N, materiais, n_miolo=0, metros=0.9):
    """n_miolo: as primeiras faces são a massa interior, com a textura da ramagem (a repetir de `metros` em `metros`)."""
    import bpy
    V, N = np.asarray(V, float), np.asarray(N, float)
    me = bpy.data.meshes.new(nome)
    me.from_pydata(V.tolist(), [], [tuple(int(i) for i in f) for f in F])
    if n_miolo:
        for q in materiais:
            me.materials.append(q)
        me.polygons.foreach_set("material_index", (np.arange(len(F)) >= n_miolo).astype(np.int32))
        from .base import uv_caixa
        T = np.array(F)
        nf = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        uv = uv_caixa(V, nf, np.repeat(np.arange(len(T)), 3), T.ravel(), metros)
        uv[3 * n_miolo:] = 0
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(np.float32).ravel())
    else:
        me.materials.append(materiais[1])
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.column_stack([np.clip(C, 0, 2) ** 2.2, np.ones(len(C))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca
    me.shade_smooth()
    me.normals_split_custom_set_from_vertices((N / np.linalg.norm(N, axis=1)[:, None]).tolist())
    return me


def _hastes(r, V, F, C, N, P0, D, comp, larg, cor, ponta, verga=0.0):
    """Hastes de um só triângulo comprido. P0: pé; D: direção; a cara fica voltada para fora do tufo."""
    for p, d, c, l_ in zip(P0, D, comp, larg):
        fora = np.array([d[0], d[1], 0.0]) + 1e-3 * r.normal(size=3)
        fora /= max(np.linalg.norm(fora), 1e-6)
        t = np.array([-fora[1], fora[0], 0.0])
        a = r.normal(0, 0.5)                       # cada haste um pouco virada para o seu lado
        t = t * math.cos(a) + fora * math.sin(a)
        k = len(V)
        q = p + d * c + [0, 0, -verga * c * (d[0] ** 2 + d[1] ** 2)]
        V += [tuple(p - t * l_ / 2), tuple(p + t * l_ / 2), tuple(q)]
        tom = r.uniform(0.80, 1.20)
        C += [tuple(np.array(cor) * tom)] * 2 + [tuple(np.array(ponta) * tom)]
        N += [tuple(fora * 0.6 + [0, 0, 0.7])] * 2 + [tuple(fora * 0.45 + [0, 0, 1.0])]
        # a cara fica para fora e para cima: nas hastes deitadas a de fora olhava para o chão e de cima não se viam
        cima = np.cross(2 * t, q - p) @ (0.7 * fora + [0, 0, 1.0]) > 0
        F.append((k, k + 1, k + 2) if cima else (k, k + 2, k + 1))


def vassoura(r, n, raio, abre, cor, ponta, largo=0.016, verga=0.0, curto=0.62, ramos=0):
    """Tufo de hastes finas que saem do pé (erva seca, giesta, feto), para 1 m de altura."""
    V, F, C, N = [], [], [], []
    a = r.uniform(0, 2 * math.pi, n)
    q = np.sqrt(r.random(n))
    inc = abre * q * r.uniform(0.75, 1.2, n)
    D = np.column_stack([np.cos(a) * np.sin(inc), np.sin(a) * np.sin(inc), np.cos(inc)])
    P0 = np.column_stack([np.cos(a) * raio * q, np.sin(a) * raio * q, np.full(n, -0.10)])
    comp = r.uniform(curto, 1.12, n)
    if ramos:     # feixes: as hastes saem dos ramos a alturas várias, cada feixe com o seu tamanho e a sua ponta
        g = r.integers(0, ramos, n)
        a0, q0, k0 = r.uniform(0, 2 * math.pi, ramos), np.sqrt(r.random(ramos)), r.uniform(0.62, 1.08, ramos)
        i0 = abre * q0 * r.uniform(0.8, 1.1, ramos)
        E = np.column_stack([np.cos(a0) * np.sin(i0), np.sin(a0) * np.sin(i0), np.cos(i0)])
        pe = np.column_stack([np.cos(a0) * raio * q0, np.sin(a0) * raio * q0, np.full(ramos, -0.10)])
        f = r.uniform(0.0, 0.66, n) ** 0.8 * k0[g]
        P0 = pe[g] + E[g] * f[:, None] + r.normal(0, 0.022, (n, 3)) * [1, 1, 0]
        D = E[g] + r.normal(0, 0.17, (n, 3)) + [0, 0, 0.18]
        D /= np.linalg.norm(D, axis=1)[:, None]
        comp = np.clip(k0[g] * r.uniform(0.82, 1.10, n) - f, 0.16, 0.62)
    _hastes(r, V, F, C, N, P0, D, comp, largo * r.uniform(0.7, 1.4, n), cor, ponta, verga)
    return V, F, C, N


def nuvem(r, n, cor, ponta, lobos, folha, sobe=0.8, fundo=0.35, oco=0.62, chao=0.0, desvio=0.30):
    """Folhagem sem miolo sólido: raminhos (triângulos estreitos, folha = (largura, comprimento)) semeados na pele de vários
    lobos (centro, raios) e virados para fora e para cima. O contorno é o das pontas, sempre desfeito."""
    lobos = [(np.asarray(c, float), np.asarray(e, float)) for c, e in lobos]
    peso = np.array([e[0] * (e[0] + e[2]) for _, e in lobos])
    qual = r.choice(len(lobos), n, p=peso / peso.sum())
    c, e = np.array([q[0] for q in lobos])[qual], np.array([q[1] for q in lobos])[qual]
    q = r.normal(size=(n, 3))
    q /= np.linalg.norm(q, axis=1)[:, None]
    q[:, 2] = np.where(q[:, 2] < -0.55, -q[:, 2], q[:, 2])
    p = c + q * e * r.uniform(oco, 1.0, (n, 1))
    p[:, 2] = np.maximum(p[:, 2], chao)
    eixo = q + [0, 0, sobe] + r.normal(0, desvio, (n, 3))
    eixo /= np.linalg.norm(eixo, axis=1)[:, None]
    lado = np.cross(eixo, q + r.normal(0, 0.45, (n, 3)))
    lado /= np.maximum(np.linalg.norm(lado, axis=1), 1e-6)[:, None]
    w, l_ = folha[0] * r.uniform(0.6, 1.4, (n, 1)), folha[1] * r.uniform(0.6, 1.4, (n, 1))
    A, B, T = p - eixo * l_ * 0.4 - lado * w / 2, p - eixo * l_ * 0.4 + lado * w / 2, p + eixo * l_ * 0.6
    nf = np.cross(B - A, T - A)
    cima = np.einsum("ij,ij->i", nf, q + [0, 0, 0.45]) > 0
    k = 3 * np.arange(n)
    F = np.where(cima[:, None], np.column_stack([k, k + 1, k + 2]), np.column_stack([k, k + 2, k + 1]))
    alto = max(float((c_ + e_)[2]) for c_, e_ in lobos)
    luz = fundo + (1.10 - fundo) * np.clip(p[:, 2] / alto, 0, 1) ** 0.8 * np.clip(0.80 + 0.35 * q[:, 2], 0.4, 1.1)
    m = r.uniform(0.0, 0.8, (n, 1))
    base = (np.array(cor) * (1 - m) + np.array(ponta) * m) * (luz * r.uniform(0.82, 1.18, n))[:, None]
    fim = np.array(ponta) * (luz * r.uniform(0.95, 1.20, n))[:, None]
    V = np.stack([A, B, T], 1).reshape(-1, 3)
    N = np.repeat(q + [0, 0, 0.55], 3, 0)
    return V.tolist(), F.tolist(), np.stack([0.82 * base, 0.82 * base, fim], 1).reshape(-1, 3).tolist(), N.tolist()


def miolo(r, lobos, cor, ponta, sub=2, escala=0.80, corta=-0.05):
    """Massa escura e irregular por baixo dos raminhos: uma casca só, com a forma do conjunto dos lobos."""
    from kit.arvores import _ico
    v0, f0 = _ico(sub)
    v0 = v0 / np.linalg.norm(v0, axis=1)[:, None]
    c0 = np.mean([c for c, _ in lobos], 0)
    raio = np.zeros(len(v0))
    for c, e in lobos:                         # distância do centro à pele de cada lobo, na direção de cada vértice
        c, e = np.asarray(c, float) - c0, np.asarray(e, float)
        a, b, g = ((v0 / e) ** 2).sum(1), (v0 / e) @ (c / e), ((c / e) ** 2).sum() - 1
        d = b * b - a * g
        raio = np.maximum(raio, np.where(d > 0, (b + np.sqrt(np.maximum(d, 0))) / a, 0))
    raio = np.maximum(raio, 0.35 * raio.max()) * escala * r.uniform(0.72, 1.12, len(v0))
    V = c0 + v0 * raio[:, None]
    f = f0[V[f0].mean(1)[:, 2] > corta]
    us, inv = np.unique(f, return_inverse=True)
    alto = V[:, 2].max()
    C = (0.35 * np.array(cor) + 0.65 * np.array(ponta)) * ((0.55 + 0.95 * np.clip(V[:, 2] / alto, 0, 1)) * r.uniform(0.82, 1.18, len(V)))[:, None]
    return V[us].tolist(), inv.reshape(-1, 3).tolist(), C[us].tolist(), (v0 + [0, 0, 0.45])[us].tolist()


def junta(*g):
    V, F, C, N = [], [], [], []
    for v, f, c, n in g:
        F += [tuple(int(i) + len(V) for i in q) for q in f]
        V, C, N = V + list(v), C + list(c), N + list(n)
    return V, F, C, N


def lobos_moita(r, k=5, larg=0.52):
    """Lobos de um arbusto de 1 m: um ao meio e os outros à volta, de alturas diferentes."""
    L = [((0, 0, 0.34), (0.34, 0.34, 0.52))]
    for i in range(k - 1):
        a = 2 * math.pi * (i + r.uniform(-0.3, 0.3)) / (k - 1)
        d, h = larg * r.uniform(0.45, 0.80), r.uniform(0.36, 0.72)
        L.append(((d * math.cos(a), d * math.sin(a), 0.45 * h), (r.uniform(0.20, 0.34),) * 2 + (0.58 * h,)))
    return L


def pelo(r, massa, n, cor, ponta, folha, sobe=0.8, desvio=0.35, sai=0.75):
    """Raminhos espetados na pele da massa interior, a sair para fora e para cima: são eles que fazem o contorno.
    folha = (largura, comprimento); sai: parte do comprimento que fica de fora."""
    V, F = np.array(massa[0]), np.array(massa[1])
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    nf = np.cross(b - a, c - a)
    area = np.linalg.norm(nf, axis=1)
    i = r.choice(len(F), n, p=area / area.sum())
    u, v = r.random((2, n, 1))
    u, v = np.where(u + v > 1, 1 - u, u), np.where(u + v > 1, 1 - v, v)
    p, q = a[i] + (b - a)[i] * u + (c - a)[i] * v, (nf / area[:, None])[i]
    eixo = q + [0, 0, sobe] + r.normal(0, desvio, (n, 3))
    eixo /= np.linalg.norm(eixo, axis=1)[:, None]
    lado = np.cross(eixo, q + r.normal(0, 0.5, (n, 3)))
    lado /= np.maximum(np.linalg.norm(lado, axis=1), 1e-6)[:, None]
    w, l_ = folha[0] * r.uniform(0.6, 1.4, (n, 1)), folha[1] * r.uniform(0.5, 1.4, (n, 1))
    A, B, T = p - eixo * l_ * (1 - sai) - lado * w / 2, p - eixo * l_ * (1 - sai) + lado * w / 2, p + eixo * l_ * sai
    cima = np.einsum("ij,ij->i", np.cross(B - A, T - A), q + [0, 0, 0.45]) > 0
    k = 3 * np.arange(n)
    Fp = np.where(cima[:, None], np.column_stack([k, k + 1, k + 2]), np.column_stack([k, k + 2, k + 1]))
    z0, z1 = V[:, 2].min(), V[:, 2].max()
    luz = (0.50 + 0.60 * np.clip((p[:, 2] - z0) / (z1 - z0), 0, 1)) * r.uniform(0.82, 1.18, n)
    m = r.uniform(0.0, 0.8, (n, 1))
    base = (np.array(cor) * (1 - m) + np.array(ponta) * m) * luz[:, None]
    return (np.stack([A, B, T], 1).reshape(-1, 3).tolist(), Fp.tolist(),
            np.stack([0.85 * base, 0.85 * base, np.array(ponta) * 1.05 * luz[:, None]], 1).reshape(-1, 3).tolist(), np.repeat(q + [0, 0, 0.55], 3, 0).tolist())


def moita(r, n, cor, ponta, k, folha, sobe, larg=0.52):
    """Arbusto de 1 m: um miolo pequeno e escuro, quase todo tapado, e raminhos compridos que fazem o contorno."""
    a = miolo(r, lobos_moita(r, k, larg), np.array(cor) * 0.8, cor, 1, 0.50, corta=0.02)
    return len(a[1]), junta(a, pelo(r, a, n, cor, ponta, folha, sobe, 0.55, 0.80))


def copa(r, cor, ponta, n=300, tronco=0.28, lobos=9, folha=(0.13, 0.20), ramos=0):
    """Folhosa de 1 m de altura e 1 m de raio (escala-se à medida do LiDAR): tronco, pernadas e copa em lobos que se
    interpenetram, só de folhagem solta."""
    V, F, C, N = [], [], [], []

    def barra(a, b, ra, rb, k):
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = (b - a) / np.linalg.norm(b - a)
        s = np.cross(d, [0.31, 0.95, 0.05])
        s /= np.linalg.norm(s)
        t, j = np.cross(d, s), len(V)
        for p, q in ((a, ra), (b, rb)):
            for g in 2 * math.pi * np.arange(k) / k:
                o = s * math.cos(g) + t * math.sin(g)
                V.append(tuple(p + o * q))
                N.append(tuple(o))
                C.append((0.33, 0.29, 0.24))
        F.extend((j + i, j + (i + 1) % k, j + k + (i + 1) % k, j + k + i) for i in range(k))
    barra((0, 0, -0.06), (0.02, 0.01, tronco + 0.12), 0.050, 0.034, 6)
    ac = 1 - tronco
    L = [((0, 0, tronco + ac * 0.56), (0.62, 0.62, ac * 0.44))]
    for i in range(lobos - 1):
        t = 2.4 * i + r.uniform(-0.35, 0.35)
        d = 0.70 * math.sqrt((i + 0.6) / lobos) * r.uniform(0.9, 1.1)
        e = r.uniform(0.24, 0.40)
        z = tronco + ac * float(np.clip(0.30 + 0.50 * (1 - (d / 0.75) ** 2) + r.uniform(-0.14, 0.14), 0.24, 0.80))
        L.append(((d * math.cos(t), d * math.sin(t), z), (e, e, ac * e * r.uniform(0.62, 0.85))))
    for c, _ in L[1:1 + ramos]:
        barra((0.02, 0.01, tronco + 0.06), (0.8 * c[0], 0.8 * c[1], c[2]), 0.026, 0.008, 4)
    k_miolo = 0
    if ramos:
        g = nuvem(r, n, cor, ponta, L, folha, sobe=0.25, fundo=0.34, oco=0.66, chao=tronco * 0.95, desvio=0.75)
    else:
        a = miolo(r, L, np.array(cor) * 0.85, cor, 1, 0.66, -9)
        k_miolo, g = len(a[1]), junta(a, pelo(r, a, n, cor, ponta, folha, 0.20, 0.80, 0.75))
    return k_miolo, junta(g, (V, [t for q in F for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))], C, N))


# (verde ou castanho do miolo, ponta), em sRGB; afinados na vitrina contra a M08
TIPOS = {
    "erva": [((0.62, 0.50, 0.30), (0.86, 0.73, 0.47)), ((0.58, 0.46, 0.28), (0.80, 0.65, 0.40)), ((0.60, 0.50, 0.31), (0.90, 0.79, 0.55))],
    "giesta": [((0.27, 0.30, 0.12), (0.44, 0.47, 0.20)), ((0.31, 0.32, 0.14), (0.49, 0.49, 0.23))],
    "giesta_perto": [((0.25, 0.29, 0.11), (0.43, 0.47, 0.19)), ((0.28, 0.30, 0.13), (0.47, 0.48, 0.22))],
    "giesta_media": [((0.27, 0.29, 0.12), (0.45, 0.46, 0.20))],
    "urze": [((0.27, 0.27, 0.13), (0.42, 0.42, 0.21)), ((0.31, 0.27, 0.15), (0.48, 0.41, 0.24)), ((0.25, 0.28, 0.12), (0.39, 0.43, 0.18))],
    "tojo": [((0.33, 0.35, 0.15), (0.52, 0.54, 0.25)), ((0.37, 0.35, 0.18), (0.57, 0.52, 0.28))],
    "longe": [((0.27, 0.27, 0.13), (0.42, 0.42, 0.21)), ((0.31, 0.27, 0.15), (0.48, 0.41, 0.24)), ((0.25, 0.28, 0.12), (0.39, 0.43, 0.18))],
    "feto": [((0.23, 0.33, 0.10), (0.40, 0.52, 0.17))],
    "copa": [((0.21, 0.25, 0.13), (0.33, 0.38, 0.20)), ((0.23, 0.25, 0.14), (0.36, 0.38, 0.22)), ((0.19, 0.23, 0.13), (0.30, 0.34, 0.20))],
    "copa_larga": [((0.21, 0.25, 0.13), (0.33, 0.38, 0.20)), ((0.19, 0.23, 0.13), (0.30, 0.34, 0.20))],
    "copa_perto": [((0.21, 0.27, 0.12), (0.37, 0.44, 0.20))],
}


def modelos(MATS):
    """{tipo: [malha, ...]} com 1 m de altura cada."""
    r = np.random.default_rng(77)
    out = {}
    for tipo, cores in TIPOS.items():
        out[tipo] = []
        for i, (cor, ponta) in enumerate(cores):
            for j in range({"feto": 3, "copa_perto": 1, "longe": 3}.get(tipo, 2)):
                massa = 0
                if tipo == "erva":
                    g = vassoura(r, 12, 0.40, 0.66, cor, ponta, 0.024, 0.25, 0.45)
                elif tipo == "giesta":
                    g = vassoura(r, 112, 0.26, 0.60, cor, ponta, 0.032, 0.0, 0.55, ramos=13)
                elif tipo == "giesta_perto":
                    g = vassoura(r, 1300, 0.24, 0.62, cor, ponta, 0.0100, 0.0, 0.55, ramos=34)
                elif tipo == "giesta_media":
                    g = vassoura(r, 300, 0.24, 0.62, cor, ponta, 0.0210, 0.0, 0.55, ramos=22)
                elif tipo == "feto":
                    massa, g = moita(r, 120, cor, ponta, 5, (0.075, 0.40), 0.5, 0.75)
                elif tipo in ("urze", "tojo"):
                    massa, g = moita(r, 170, cor, ponta, 6, (0.050, 0.37), 0.7)
                elif tipo == "copa":
                    massa, g = copa(r, cor, ponta, n=270, folha=(0.115, 0.23))
                elif tipo == "copa_larga":
                    massa, g = copa(r, cor, ponta, n=360, folha=(0.095, 0.19), lobos=11)
                elif tipo == "copa_perto":
                    massa, g = copa(r, cor, ponta, n=22000, lobos=20, folha=(0.019, 0.029), tronco=0.24, ramos=9)
                else:
                    massa, g = moita(r, 90, cor, ponta, 5, (0.075, 0.38), 0.7)
                out[tipo].append(_malha(f"planta_{tipo}_{i}{j}", *g, (MATS["ramagem"], MATS["folhagem"]), massa, 0.45 if tipo.startswith("copa") else 0.95))
    return out


def plantar(nome, pontos, malhas, chao, pai, semente, afunda=0.05, inclina=0.07):
    """pontos: [(x, y, altura, largura relativa)]. Uma cópia da malha por ponto."""
    import bpy
    r = np.random.default_rng(semente)
    n = 0
    for i, (x, y, h, l_) in enumerate(pontos):
        z = min(chao(x + a, y + b) for a, b in ((0, 0), (0.25 * h * l_, 0), (-0.25 * h * l_, 0), (0, 0.25 * h * l_), (0, -0.25 * h * l_)))
        me = malhas[int(r.integers(len(malhas)))]
        ob = bpy.data.objects.new(f"{nome}_{i}", me)
        ob.location = (x, y, z - afunda * h)
        ob.rotation_euler = (r.normal(0, inclina), r.normal(0, inclina), r.uniform(0, 2 * math.pi))
        q = r.uniform(0.88, 1.14)
        ob.scale = (h * l_ * q, h * l_ / q, h)
        bpy.context.scene.collection.objects.link(ob)
        ob.parent = pai
        n += len(me.polygons)
    return n


def arvores(nome, lista, malhas, pai, semente, largas=None):
    """lista: {x, y, z, h, raio} do LiDAR. As copas dos modelos têm 1 m de raio e as árvores 1 m de altura."""
    import bpy
    r = np.random.default_rng(semente)
    n = 0
    for i, a in enumerate(lista):
        quais = largas if largas and a["raio"] > 2.2 else malhas     # nas copas largas as folhas não crescem com a copa
        me = quais[int(r.integers(len(quais)))]
        ob = bpy.data.objects.new(f"{nome}_{i}", me)
        ob.location = (a["x"], a["y"], a["z"] - 0.05)
        ob.rotation_euler = (0, 0, r.uniform(0, 2 * math.pi))
        ob.scale = (a["raio"], a["raio"], a["h"])
        bpy.context.scene.collection.objects.link(ob)
        ob.parent = pai
        n += len(me.polygons)
    return n


def instanciar(entrada, saida, prefixo=("Vegetacao_", "arvores_")):
    """Junta os nós repetidos (a mesma malha, com o nome a começar por `prefixo`) num nó por malha com
    EXT_mesh_gpu_instancing. A geometria e o resto do ficheiro ficam iguais."""
    from pathlib import Path
    b = Path(entrada).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    j, bi = json.loads(b[20:20 + n]), bytearray(b[28 + n:])
    grupos, tira = {}, set()
    for i, nd in enumerate(j["nodes"]):
        if "mesh" in nd and nd["name"].startswith(prefixo) and "children" not in nd:
            grupos.setdefault(nd["mesh"], []).append(i)
    novos = {}
    pai = {c: i for i, nd in enumerate(j["nodes"]) for c in nd.get("children", [])}
    for mesh, ids in grupos.items():
        if len(ids) < 2:
            continue
        nds = [j["nodes"][i] for i in ids]
        dados = {"TRANSLATION": ("VEC3", [q.get("translation", [0, 0, 0]) for q in nds]),
                 "ROTATION": ("VEC4", [q.get("rotation", [0, 0, 0, 1]) for q in nds]),
                 "SCALE": ("VEC3", [q.get("scale", [1, 1, 1]) for q in nds])}
        at = {}
        for k, (tipo, a) in dados.items():
            a = np.asarray(a, np.float32)
            bi += b"\0" * (-len(bi) % 4)
            j["bufferViews"].append({"buffer": 0, "byteOffset": len(bi), "byteLength": a.nbytes})
            bi += a.tobytes()
            j["accessors"].append({"bufferView": len(j["bufferViews"]) - 1, "componentType": 5126, "count": len(a), "type": tipo})
            at[k] = len(j["accessors"]) - 1
        novos.setdefault(pai[ids[0]], []).append({"name": prefixo[0] + j["meshes"][mesh]["name"], "mesh": mesh, "extras": {"elemento": "vegetacao"},
                                                 "extensions": {"EXT_mesh_gpu_instancing": {"attributes": at}}})
        tira |= set(ids)
    fica = [i for i in range(len(j["nodes"])) if i not in tira]
    mapa = {v: k for k, v in enumerate(fica)}
    nodes = [j["nodes"][i] for i in fica]
    for nd in nodes:
        if "children" in nd:
            nd["children"] = [mapa[c] for c in nd["children"] if c in mapa]
    for p, lista in novos.items():
        for nd in lista:
            nodes[mapa[p]].setdefault("children", []).append(len(nodes))
            nodes.append(nd)
    j["nodes"] = nodes
    for s in j["scenes"]:
        s["nodes"] = [mapa[i] for i in s["nodes"] if i in mapa]
    for k in ("extensionsUsed", "extensionsRequired"):
        j[k] = sorted(set(j.get(k, [])) | {"EXT_mesh_gpu_instancing"})
    bi += b"\0" * (-len(bi) % 4)
    j["buffers"][0]["byteLength"] = len(bi)
    js = json.dumps(j, separators=(",", ":"), ensure_ascii=False).encode()
    js += b" " * (-len(js) % 4)
    Path(saida).write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(bi)) + struct.pack("<II", len(js), 0x4E4F534A) + js
                            + struct.pack("<II", len(bi), 0x004E4942) + bytes(bi))
    return {j["meshes"][m]["name"]: len(i) for m, i in grupos.items()}
