"""As 34 guaritas provadas (G03, G04; dados/guaritas.json): corpo quadrado de cantos chanfrados sobre mísula de três anéis
no cordão, vãos quadrados de 25 cm, cornija, cúpula e bola sobre pé (guarita-alminha-meio.jpg, V10).

O centro é o da nuvem; quando ele cai longe da face, a guarita encosta ao cunhal (sempre a menos de 3 m)."""
import json
import math
from pathlib import Path

import numpy as np

from . import base as b
from .base import K, GTA, SOM

LISTA = json.loads((Path(__file__).resolve().parents[1] / "dados" / "guaritas.json").read_text())
LADO, CORPO = 1.42, 2.0


def preparar():
    pass


def anel(m, c, u, meio, cha, z0, z1, meio1=None, cha1=None, mat=GTA, topo=True, fundo=False):
    """Tronco oitavado (quadrado de cantos chanfrados): meio = meia largura, cha = corte do canto."""
    w = np.array([-u[1], u[0]])

    def oito(h, k):
        return [c + u * x + w * y for x, y in ((h, -h + k), (h, h - k), (h - k, h), (-h + k, h), (-h, h - k), (-h, -h + k), (-h + k, -h), (h - k, -h))]
    A, B = oito(meio, cha), oito(meio if meio1 is None else meio1, cha if cha1 is None else cha1)
    for i in range(8):
        j = (i + 1) % 8
        m.face([(*A[i], z0), (*A[j], z0), (*B[j], z1), (*B[i], z1)], mat)
    if topo:
        m.face([(*p, z1) for p in B], mat)
    if fundo:
        m.face([(*p, z0) for p in A[::-1]], mat)


def assentar(g):
    """(centro, direção para fora, cota do cordão) no pano mais próximo."""
    from .escarpas import FAIXAS
    c = np.array([g["x"], g["y"]], float)
    melhor = None
    for d in FAIXAS:
        if d["id"][0] == "n" or not len(d["xy"]):
            continue
        q = d["xy"] + d["nr"] * np.asarray(d["a"])[:, None]
        r = np.hypot(*(q - c).T)
        # prefere-se o cunhal: o vértice mais saliente até 4,5 m, e não o pano mais perto
        i = int(np.argmin(r))
        if r[i] < 6 and (melhor is None or r[i] < melhor[0] - 0.05) and d["topo"][i] - d["pe"][i] > 2.0:
            melhor = (float(r[i]), d, i, q)
    r, d, i, q = melhor
    L = np.array([[*p] for p in q])
    s = d["s"]
    p1, p2 = L[np.searchsorted(s, max(s[i] - 5, 0))], L[min(np.searchsorted(s, s[i] + 5), len(s) - 1)]
    lin = d["xy"]
    # cunhal: ponto da vizinhança mais afastado da corda
    j0, j1 = np.searchsorted(s, max(s[i] - 5, 0)), min(np.searchsorted(s, s[i] + 5), len(s) - 1)
    t = b.un(p2 - p1)
    n = np.array([t[1], -t[0]])
    k = j0 + int(np.argmax((L[j0:j1 + 1] - p1) @ n))
    canto = L[k]
    if (canto - p1) @ n > 0.8:
        fr = b.un(b.un(canto - L[max(k - 12, 0)]) + b.un(canto - L[min(k + 12, len(L) - 1)]))
        # a aresta verdadeira do cunhal é a mitra dos dois panos, mais recuada do que o desvio simples
        v = lin[min(k + 8, len(lin) - 1)] - lin[k]
        n1 = b.un(np.array([v[1], -v[0]]))
        bi = b.un(d["nr"][k])
        canto = lin[k] + bi * float(d["a"][k]) / max(0.5, float(bi @ n1))
    else:
        canto, fr = L[i], d["nr"][i]
    zc = float(d["zc"][k])
    # o eixo fica entre 0,45 m para dentro e 0,30 m para fora da aresta
    av = float((c - canto) @ fr)
    lat = c - canto - fr * av
    c2 = canto + fr * np.clip(av, -0.45, 0.30) + lat * min(1.0, 0.35 / max(float(np.hypot(*lat)), 1e-6))
    # nunca a mais de 2,85 m da posição medida (G03): nos cunhais muito agudos fica um pouco mais saída da aresta
    dd = float(np.hypot(*(c2 - c)))
    if dd > 2.85:
        c2 = c + (c2 - c) * 2.85 / dd
    return c2, fr, zc, float(d["topo"][k])


POSICOES = {}


def construir():
    m = K.Malha()
    for g in LISTA:
        c, fr, zc, topo = assentar(g)
        u = np.array([fr[0] - fr[1], fr[0] + fr[1]]) / math.sqrt(2)          # as faces ficam paralelas aos dois panos
        if g["id"] == "G03":
            u = fr
        z0 = zc + 0.17
        if g["z_topo"]:                                                         # o cimo da cúpula medido manda, até 0,5 m
            z0 = float(np.clip(g["z_topo"] - CORPO - 0.95, zc + 0.05, zc + 0.75))
        h, ch = LADO / 2, 0.30
        dist = float(np.hypot(*(c - [g["x"], g["y"]])))
        # mísula: três anéis e o bico, a recuar para o cunhal
        zb = zc - 0.05
        for i, (e, a) in enumerate(((h + 0.14, 0.20), (h + 0.02, 0.18), (h - 0.11, 0.18))):       # cada anel sai 10 cm da garganta
            anel(m, c - fr * 0.09 * i, u, e, ch * e / h, zb - a, zb if i else z0, fundo=True)
            anel(m, c - fr * 0.09 * i, u, e - 0.13, ch * (e - 0.13) / h, zb - a - 0.07, zb - a, e - 0.10, ch * (e - 0.10) / h, topo=False)
            zb -= a + 0.07
        anel(m, c - fr * 0.30, u, 0.12, ch * 0.12 / h, zb - 0.42, zb, h - 0.26, ch * (h - 0.26) / h, fundo=True)
        # corpo com os vãos recuados
        w = np.array([-u[1], u[0]])
        zv = z0 + 1.22
        anel(m, c, u, h - 0.09, ch, z0, z0 + CORPO, mat=SOM, topo=False)
        for q0, q1 in ((z0, zv), (zv + 0.27, z0 + CORPO)):
            anel(m, c, u, h, ch, q0, q1, fundo=True)
        for dr in (u, w, -u, -w):                                              # a fiada dos vãos: dois maciços de cada lado e os chanfros
            f = b.Face(m, c + dr * h, dr)
            for sg in (-1, 1):
                f.bloco(sg * 0.13, sg * (h - ch), zv, zv + 0.27, -0.12, 0.0, GTA)
            f2 = b.Face(m, c + b.un(dr + np.array([-dr[1], dr[0]])) * ((2 * h - ch) / math.sqrt(2)), b.un(dr + np.array([-dr[1], dr[0]])))
            L = ch * math.sqrt(2) / 2
            f2.bloco(-L, L, zv, zv + 0.27, -0.12, 0.0, GTA)
        z = z0 + CORPO
        anel(m, c, u, h + 0.08, ch, z, z + 0.08, h + 0.14, ch, fundo=True)
        anel(m, c, u, h + 0.14, ch, z + 0.08, z + 0.17)
        z += 0.17
        t = np.linspace(0, math.pi / 2, 6)
        for a0, a1 in zip(t, t[1:]):                                           # cúpula oitavada
            r0, r1 = (h + 0.05) * math.cos(a0) + 0.02, (h + 0.05) * math.cos(a1) + 0.10
            anel(m, c, u, r0, ch * r0 / h, z + 0.78 * math.sin(a0), z + 0.78 * math.sin(a1), r1, ch * r1 / h, topo=a1 > 1.5)
        z += 0.76
        anel(m, c, u, 0.19, 0.06, z, z + 0.12, 0.15, 0.05)
        b.cilindro(m, c, 0.12, z + 0.10, z + 0.36, GTA, k=8, r1=0.07)
        m.esfera((*c, z + 0.52), 0.19, GTA, k=10)
        POSICOES[g["id"]] = [round(float(v), 2) for v in (*c, z0)] + [round(dist, 2)]
        K.MEDIDAS.setdefault("guaritas_fr", {})[g["id"]] = [round(float(v), 3) for v in fr]
        K.GUARITAS.append((c, fr, zc, topo))
    b.objeto(m, "Guaritas", "guaritas", "Guaritas", uv=2.0)
    K.MEDIDAS["guaritas"] = len(POSICOES)
    K.MEDIDAS["guaritas_pos"] = POSICOES
    longe = {k: v[3] for k, v in POSICOES.items() if v[3] > 1.5}
    print("  guaritas:", len(POSICOES), "desvio máx.", max(v[3] for v in POSICOES.values()), longe)
