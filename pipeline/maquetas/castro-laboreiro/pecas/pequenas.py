"""Peças pequenas: alicerces, capela, marco, tanques, patamar e corrimão da Porta da Traição, degraus talhados a N."""
import math

import numpy as np
import shapely

from . import planta
from .base import Malha
from .muros import MATERIAIS, Pano, niveis, tom_pedra


def alicerces(chao):
    m = Malha()
    for i, (nome, (pts, larg)) in enumerate(planta.ALICERCES.items()):
        p = np.array(pts, float)
        for q in p:
            if q[2] == 0:
                q[2] = chao(q[0], q[1] + 0.9) + 0.28
        zk = niveis(p[:, 2].min() - 5, p[:, 2].max() + 1.5, p[:, 2].max(), 60 + i)
        Pano(planta.faixa(p, larg), chao, zk, 160 + i, minimo=2, falta=0.3 if nome.startswith("s") else 0.12, lajes=0.3).construir(m)
    return m


def capela(chao):
    m = Malha()
    t = planta.CAPELA_TAB
    Pano(t, chao, niveis(20, 28, 26.75, 71), 171, minimo=2, falta=0.05, lajes=0.4).construir(m)
    return m


def marco():
    """Pilar cilíndrico branco sobre base quadrada; sítio, cota e forma da 0.10.2."""
    m = Malha()
    c, z = planta.MARCO, planta.MARCO_BASE
    m.prisma([c + np.array(q) * 0.55 for q in ((-1, -1), (1, -1), (1, 1), (-1, 1))], z - 0.4, z + 0.35)
    a = np.linspace(0, 2 * math.pi, 16, endpoint=False)
    m.prisma([c + 0.32 * np.array([math.cos(t), math.sin(t)]) for t in a], z + 0.35, planta.MARCO_TOPO - 0.12)
    m.prisma([c + 0.38 * np.array([math.cos(t), math.sin(t)]) for t in a], planta.MARCO_TOPO - 0.12, planta.MARCO_TOPO, fundo=True)
    return m


def tanques():
    """Bordo de lajes à volta, paredes de pedra para dentro e a água escura (foto 40)."""
    bordo, agua = Malha(), Malha()
    r = np.random.default_rng(401)
    for t in planta.TANQUES:
        pol = shapely.geometry.polygon.orient(shapely.Polygon(t["pol"]), 1.0)
        c = np.array(pol.exterior.coords)
        for a, b in zip(c[:-1], c[1:]):
            L = np.linalg.norm(b - a)
            u = (b - a) / L
            n = np.array([u[1], -u[0]])
            k = max(1, int(round(L / 0.95)))
            q = np.concatenate([[0], np.sort(np.linspace(0, L, k + 1)[1:-1] + r.normal(0, 0.09, k - 1)), [L]])
            for s0, s1 in zip(q[:-1], q[1:]):
                esp, sobe = r.uniform(0.42, 0.62), r.normal(0, 0.035)
                P = [a + u * (s0 + 0.012) - n * 0.05, a + u * (s1 - 0.012) - n * r.uniform(0.02, 0.09),
                     a + u * (s1 + (0.25 if s1 == L else -0.012)) + n * esp, a + u * (s0 - (0.25 if s0 == 0 else -0.012)) + n * (esp + r.normal(0, 0.05))]
                z = t["bordo"] + sobe
                bordo.prisma(P, z - 0.26, z + r.normal(0, 0.02, 4), 0, tom_pedra(r), fundo=True)
            for z0, z1 in ((t["agua"] - 0.1, t["bordo"] - 0.24),):   # paredes
                s = np.concatenate([[0], np.sort(r.uniform(0.3, L - 0.3, max(1, int(L / 0.9)))), [L]])
                for s0, s1 in zip(s[:-1], s[1:]):
                    d = r.uniform(0, 0.03)
                    P = [a + u * s0 - n * d, a + u * s0 + n * 0.3, a + u * s1 + n * 0.3, a + u * s1 - n * d]
                    bordo.prisma(P, z0, z1, 0, tuple(0.8 * np.array(tom_pedra(r))))
        agua.face([(*p, t["agua"]) for p in c[:-1]])
    return bordo, agua


def corrimao(chao, linha, alto=0.95):
    """Prumos e dois tubos ao longo da subida (foto 69)."""
    m = Malha()
    p = [np.array([x, y, chao(x, y)]) for x, y in linha]
    for q in p:
        m.viga(q - [0, 0, 0.25], q + [0, 0, alto], 0.055, 0.055)
    for a, b in zip(p[:-1], p[1:]):
        for h in (alto, alto * 0.52):
            m.viga(a + [0, 0, h], b + [0, 0, h], 0.045, 0.045)
    return m


def degraus(chao, linha, n, larg=1.25):
    """Degraus de pedra assentes na encosta, atravessados à linha da subida."""
    m = Malha()
    r = np.random.default_rng(431)
    ln = shapely.LineString(linha)
    for i in range(n):
        s = ln.length * (i + 0.5) / n
        c, d = np.array(ln.interpolate(s).coords[0]), np.array(ln.interpolate(min(s + 0.2, ln.length)).coords[0])
        u = (d - c) / np.linalg.norm(d - c)
        t = np.array([-u[1], u[0]])
        w, f = larg / 2 * r.uniform(0.85, 1.1), r.uniform(0.17, 0.22)
        P = [c - t * w - u * f, c + t * w * r.uniform(.9, 1.1) - u * f, c + t * w + u * f, c - t * w * r.uniform(.9, 1.1) + u * f]
        z = max(chao(*c), np.mean([chao(*q) for q in P])) + 0.09
        m.prisma(P, min(chao(*q) for q in P) - 0.3, z + r.normal(0, 0.012, 4), 0, tom_pedra(r))
    return m


def giestas(pontos, chao, MATS, pai, semente=501, nome="Vegetacao_Mato", material="folhagem",
            cores=((0.40, 0.46, 0.24), (0.50, 0.50, 0.28), (0.33, 0.39, 0.22)), laminas=64, largo=0.040, abre=0.55):
    """Tufos de hastes finas em geometria (giesta, urze e carqueja, ou erva seca): (x, y, altura).

    Sem recorte por alfa: a oclusão do visor desenha as folhas recortadas como retângulos inteiros e escuros."""
    import bpy
    r = np.random.default_rng(semente)
    V, F, C, N = [], [], [], []
    for x, y, h in pontos:
        z = min(chao(x + a, y + b) for a, b in ((0, 0), (0.2 * h, 0), (-0.2 * h, 0), (0, 0.2 * h), (0, -0.2 * h))) - 0.06
        base = np.array(cores[r.choice(3, p=[0.5, 0.25, 0.25])]) * r.uniform(0.88, 1.12)
        n = int(laminas * (0.7 + 0.5 * min(h, 1.2)))
        az = r.uniform(0, 2 * math.pi, n)
        inc = abre * np.sqrt(r.random(n)) * 1.25          # inclinação da haste
        comp = h * r.uniform(0.70, 1.12, n) * (1 - 0.22 * (inc / 1.2) ** 2)
        for a, q, c in zip(az, inc, comp):
            d = np.array([math.cos(a), math.sin(a)])
            t = np.array([-d[1], d[0]]) * largo * r.uniform(0.6, 1.2) * (0.6 + 0.6 * h)
            p0 = np.array([x, y]) + d * h * (0.06 + 0.40 * q) * r.uniform(0.3, 1.3)
            p1 = p0 + d * c * math.sin(q) + r.normal(0, 0.03 * h, 2)
            zt = z + c * math.cos(q)
            b = len(V)
            tri = [(*(p0 - t), z), (*(p0 + t), z), (*p1, zt)]
            V += tri
            tom = r.uniform(0.85, 1.18)
            C += [tuple(base * 0.62 * tom)] * 2 + [tuple(base * 1.18 * tom)]
            N += [(*(d * 0.5), 0.8), (*(d * 0.5), 0.8), (*(d * 0.4), 1.0)]
            # uma cara por haste, quase sempre a de fora: o tufo é redondo e vê-se cheio de qualquer lado
            F += [(b, b + 1, b + 2) if r.random() < 0.65 else (b + 1, b, b + 2)]
    me = bpy.data.meshes.new(nome)
    me.from_pydata(V, [], F)
    me.materials.append(MATS[material])
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.column_stack([np.clip(C, 0, 2) ** 2.2, np.ones(len(C))]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca
    me.shade_smooth()
    N = np.array(N)
    me.normals_split_custom_set_from_vertices((N / np.linalg.norm(N, axis=1)[:, None]).tolist())
    ob = bpy.data.objects.new(nome, me)
    bpy.context.scene.collection.objects.link(ob)
    ob["elemento"] = "vegetacao"
    ob.parent = pai
    return ob


# muretes de pedra solta à frente do muro entre recintos (foto 30): linha do meio, altura
MURETES = [([(0.0, 6.9), (0.8, 6.6), (1.6, 6.3), (2.5, 6.2), (3.4, 6.2), (4.2, 6.5), (5.0, 7.3)], 0.55),
           ([(-6.1, 7.6), (-5.1, 7.3), (-4.3, 7.2), (-3.4, 7.3)], 0.45)]


def muretes(chao):
    """Pedra solta empilhada: calhaus angulosos de 15 a 45 cm, em duas ou três camadas desencontradas."""
    from scipy.spatial import ConvexHull
    m = Malha()
    r = np.random.default_rng(808)
    for pts, alto in MURETES:
        ln = shapely.LineString(pts)
        s = 0.0
        while s < ln.length:
            c = np.array(ln.interpolate(s).coords[0])
            q = np.array(ln.interpolate(min(s + 0.3, ln.length)).coords[0]) - np.array(ln.interpolate(max(s - 0.3, 0)).coords[0])
            t = q / np.linalg.norm(q)
            n = np.array([-t[1], t[0]])
            falha = 0.55 + 0.45 * math.sin(s * 1.9) ** 2
            for camada in range(3):
                for lado in ((-1, 0, 1) if camada < 2 else (r.uniform(-0.6, 0.6),)):
                    if camada and falha < 0.55 + 0.17 * camada + r.uniform(-0.08, 0.08):   # derruído aos troços
                        continue
                    p = c + n * (lado * (0.27 - 0.09 * camada) + r.uniform(-0.05, 0.05)) + t * r.uniform(-0.08, 0.08)
                    e = np.array([r.uniform(0.11, 0.24), r.uniform(0.11, 0.18), r.uniform(0.09, 0.15)])
                    # blocos toscos: caixa de cantos gastos, assente de chapa e virada mais ou menos com o muro
                    k = np.array([[i, j, h_] for i in (-1, 1) for j in (-1, 1) for h_ in (-1, 1)], float)
                    k = np.vstack([k * [0.62, 1, 0.70], k * [1, 0.60, 0.62], k * [0.62, 0.66, 1.0]]) * e * r.uniform(0.74, 1.08, (24, 1))
                    g = math.atan2(t[1], t[0]) + r.normal(0, 0.6)
                    k[:, 2] += k[:, 0] * r.normal(0, 0.12)
                    k[:, :2] = k[:, :2] @ np.array([[math.cos(g), math.sin(g)], [-math.sin(g), math.cos(g)]])
                    k += [p[0], p[1], chao(*p) + 0.06 + (alto - 0.08) * camada / 3]
                    h = ConvexHull(k)
                    cen = k.mean(0)
                    F = [(a, b, d) if np.cross(k[b] - k[a], k[d] - k[a]) @ (k[a] - cen) > 0 else (a, d, b) for a, b, d in h.simplices]
                    m.solido(k, F, 0, tuple(1.3 * q for q in tom_pedra(r)))
            s += 0.24
    return m


__all__ = ["alicerces", "capela", "marco", "tanques", "corrimao", "degraus", "giestas", "muretes", "MATERIAIS"]
