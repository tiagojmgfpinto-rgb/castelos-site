"""Muros de suporte do parque (L13): rua, rampa da praça, talude nascente e canto SO, com as alturas do relevo de 50 cm.

O degrau do terreno fica todo debaixo do muro (parque_chao.Relevo); aqui levanta-se o muro, só onde o desnível passa de 0,45 m."""
import numpy as np
import shapely
from scipy import ndimage as ndi

from kit.geometria import normais
from kit.materiais import MATS, material
from kit.silhares import textura_silhares
from kit.texturas import imagem

from . import parque_dados as D
from .parque_malha import Malha

MEIA = 0.32


def construir(grupo, relevo, medidas):
    pal = [((1.0, 1.0, 1.0), 0.6), ((1.05, 0.99, 0.90), 0.2), ((0.93, 0.95, 0.96), 0.2)]
    t, a = textura_silhares(n=1024, metros=4.0, fiada=(0.28, 0.44), comp=(0.4, 1.0), cor=(0.56, 0.54, 0.48), desvio=0.10, paleta=pal, junta_m=0.014, gasto_m=0.02,
                            junta_cor=(0.34, 0.33, 0.28), liquen=0.12, liquen_cor=(0.32, 0.33, 0.28), oxido=0.04, escorrencias=0.6, irregular=0.25, semente=79)
    MATS["muro_parque"] = material("muro_parque", (1, 1, 1), 0.94, imagem("muro_parque", t), normal=imagem("muro_parque_n", normais(a, 3.0)), forca=0.8)
    m = Malha(["muro_parque"], {"muro_parque": 4.0})
    med = {}
    for nome, pts in D.MUROS.items():
        g = shapely.LineString(D.cena(pts)).simplify(0.05)
        g = shapely.segmentize(g, 1.5)
        c = np.asarray(g.coords)
        dentro = np.hypot(*c.T) < 163.0
        t = np.gradient(c, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        n = np.column_stack([-t[:, 1], t[:, 0]])
        # meia-esquadria nos cantos
        k = np.ones(len(c))
        for i in range(1, len(c) - 1):
            u = (c[i] - c[i - 1]) / np.linalg.norm(c[i] - c[i - 1])
            k[i] = 1 / max(0.6, abs(n[i] @ [-u[1], u[0]]))
        e, d = c + n * (MEIA * k)[:, None], c - n * (MEIA * k)[:, None]
        L = 1.4
        ze, zd = relevo.grelha(*(c + n * L).T), relevo.grelha(*(c - n * L).T)
        alto, baixo = np.maximum(ze, zd), np.minimum(ze, zd)
        # o topo passa sempre a cota do chão tal como ficou, também entre dois nós
        meio = np.clip(np.arange(len(c))[:, None] + np.array([-0.5, -0.25, 0, 0.25, 0.5]), 0, len(c) - 1)
        nos = np.arange(len(c))
        for sg in (-0.2, 0.2):
            q = np.stack([np.interp(meio, nos, (c + n * sg)[:, k_]) for k_ in (0, 1)], -1)
            alto = np.maximum(alto, relevo(*q.reshape(-1, 2).T).reshape(meio.shape).max(1))
        if nome == "rampa":
            alto = np.full(len(c), D.Z_MURO - 0.18)
        topo = np.convolve(np.pad(alto, 2, mode="edge"), np.ones(5) / 5, "valid") + 0.18
        topo = np.maximum(topo, alto + 0.18)
        ha = (alto - baixo > 0.45) & dentro
        ha = ndi.binary_closing(np.pad(ha, 4), np.ones(5))[4:-4] | ha      # um muro não se interrompe por uma cova de 2 ou 3 m
        ha &= dentro
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
        alturas = []
        for i in range(len(c) - 1):
            if not (ha[i] and ha[i + 1]):
                continue
            j = i + 1
            z0, z1 = min(ze[i], zd[i]) - 1.4, min(ze[j], zd[j]) - 1.4
            for P, sg in ((e, 1), (d, -1)):
                m.face([(*P[i], z0), (*P[j], z1), (*P[j], topo[j]), (*P[i], topo[i])], "muro_parque", (*(n[i] * sg), 0),
                       uv=[(s[i], z0), (s[j], z1), (s[j], topo[j]), (s[i], topo[i])])
            m.face([(*e[i], topo[i]), (*e[j], topo[j]), (*d[j], topo[j]), (*d[i], topo[i])], "muro_parque", (0, 0, 1),
                   uv=[(s[i], 0), (s[j], 0), (s[j], 2 * MEIA), (s[i], 2 * MEIA)])
            for q, sg in ((i, -1), (j, 1)):
                viz = q + sg
                if viz < 0 or viz >= len(c) or not ha[viz]:
                    m.face([(*e[q], z0), (*d[q], z0), (*d[q], topo[q]), (*e[q], topo[q])], "muro_parque", (*(t[q] * sg), 0))
            alturas.append(float(topo[i] - baixo[i]))
        med[nome] = {"comprimento": round(float(s[-1]), 1), "altura_max": round(max(alturas, default=0.0), 2)}
    m.objeto("Muros_Parque", "terreno", grupo)
    medidas["muros_parque"] = med
