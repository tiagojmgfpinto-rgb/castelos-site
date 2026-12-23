"""Guaritas dos ângulos salientes (G14): as nove que a nuvem de pontos prova (todas com o cimo da cúpula medido); saem
as quinze que a 0.8 punha por regra em ângulos onde não há nenhuma. Forma por F34 a F40: mísula em anéis, fuste
cilíndrico com porta para o terrapleno e frestas, cornija saliente e cúpula sem remate.

Nestes nove ângulos o traçado das escarpas recuava a ponta até 4 m, porque a aresta medida se perdia no vértice: a
aresta volta ao vértice, que é onde a nuvem a mostra e onde a guarita assenta."""
import numpy as np

from . import base as b
from .base import K, CAN

# centro e cimo da cúpula, na cena (x este, y norte, z)
LISTA = [(-161.7, 279.6, 753.2), (29.9, 332.8, 756.3), (177.8, 273.3, 750.0), (205.4, 190.2, 746.3), (255.7, -53.7, 748.4),
         (338.8, 12.1, 744.2), (93.0, 261.4, 755.8), (259.4, 83.1, 746.6), (186.9, -274.9, 748.2)]
RAIO, FUSTE = 0.85, 2.55
FRENTE = []


def cortar():
    FRENTE.clear()
    for x, y, _ in LISTA:
        c = np.array((x, y))
        e, k = min(((e, k) for e in K.ESC for k in range(1, len(e["linha"]) - 1)), key=lambda ek: np.hypot(*(np.array(ek[0]["linha"][ek[1]]) - c)))
        q = np.array(e["linha"], float)
        e["aresta"][k] = max(e["aresta"][k], -0.7)
        e["fim"][k] = min(e["fim"][k], e["aresta"][k] + 1.5)
        fr = b.un(b.un(q[k] - q[k - 1]) + b.un(q[k] - q[k + 1]))
        t = b.un(q[k] - q[k - 1])
        esc = 1 / max(abs(float(fr @ (t[1], -t[0]))), 0.5)
        # a aresta do cunhal passa quase pelo eixo da guarita (medido na nuvem): senão a guarita ficava no ar
        e["linha"][k] = (c + fr * (-e["aresta"][k] * esc - 0.2)).tolist()
        # o topo medido cai no vértice (a nuvem perde a aresta) e levava o cordão atrás: o cordão passa direito, à cota
        # dos dois panos
        q1 = np.array(e["linha"], float)
        l0, l1 = (float(np.hypot(*(q1[k] - q1[j]))) for j in (k - 1, k + 1))
        d0, d1 = (d if d < 2.5 else 0.0 for d in (e["topo"][j] - e["topo"][k] for j in (k - 1, k + 1)))      # saltos: degraus()
        e.setdefault("sobe_cordao", []).append((q1[k], l0, l1, float(np.clip((d0 * l1 + d1 * l0) / (l0 + l1), 0.0, 0.45))))      # fica a menos de 0,5 m do da 0.8
        FRENTE.append(fr)


def preparar():
    pass


def construir():
    m = K.Malha()
    for (x, y, z), f in zip(LISTA, FRENTE):
        z0 = z - FUSTE - 0.26 - RAIO
        b.guarita(m, (x, y), z0, f, r=RAIO, h=FUSTE, bola=False, raiz=-0.35 if (x, y) == (186.9, -274.9) else 0.65)
        K.GUARITAS.append((np.array((x, y)), f, z0, z0 + 1.1))
    b.objeto(m, "Guaritas", "guaritas", "Guaritas", uv=2.0)
    K.MEDIDAS["guaritas"] = len(LISTA)
    print("  Guaritas:", len(LISTA))
