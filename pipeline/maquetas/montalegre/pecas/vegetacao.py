"""Árvores só onde a nuvem de 2024 as tem (classe 5), com a posição, a altura e o raio lidos nela: os três ciprestes do largo a
noroeste e folhosas na encosta a nascente e a nordeste. Nas fotografias aéreas (março)
as folhosas estão nuas. As que tapariam a vista da muralha ou saem da base não entram."""
from pecas.base import *  # noqa: F401,F403
from kit import arvores
from kit.cena import Obra

CIPRESTES = [(-34.9, 39.2, 7.7), (-31.4, 38.6, 10.4), (-28.7, 38.1, 9.4)]
FOLHOSAS = [(7.5, -71.0, 9.5, 2.9), (-48.5, -47.0, 8.5, 2.6), (32.0, -43.5, 11.5, 3.6), (43.5, -36.5, 9.5, 3.4), (41.0, -20.0, 10.5, 3.4), (32.0, -13.0, 9.0, 2.8), (39.5, -8.0, 10.5, 3.2),
            (48.0, -8.0, 9.5, 3.0), (31.0, -2.0, 8.5, 2.6), (44.0, 5.0, 11.5, 3.4), (28.0, 11.5, 10.0, 3.0), (36.5, 18.0, 9.5, 3.0), (24.0, 28.0, 11.0, 3.2), (13.5, 28.0, 11.5, 3.2), (33.0, -26.5, 8.5, 2.7)]


def nua(m, x, y, z, h, raio, r, forma):
    """Folhosa sem folhas (as fotografias aéreas são de março): tronco, pernadas, ramos e raminhos finos. `forma`: 0 copa larga e
    baixa, 1 alta e estreita, 2 de vários troncos, 3 redonda e densa."""
    frac, abre, sobe, npern, troncos = ((0.24, 1.0, 0.45, 6, 1), (0.30, 0.62, 0.95, 6, 1), (0.12, 0.85, 0.75, 3, 3), (0.26, 0.9, 0.65, 7, 1))[forma]
    raio *= (1.0, 0.72, 0.9, 0.95)[forma]
    cz = z + h * (frac + (1 - frac) * 0.52)
    rz = h * (1 - frac) * 0.52
    def dentro(p):                                         # encosta a ponta à copa (elipsoide)
        q = np.array([(p[0] - x) / raio, (p[1] - y) / raio, (p[2] - cz) / rz])
        k = np.linalg.norm(q)
        return p if k <= 1 else np.array([x, y, cz]) + (p - [x, y, cz]) / k
    def ramo(a, d, comp, r0, nivel):
        d = unit(d)
        meio = a + d * comp * 0.5 + r.normal(0, 0.05 * comp, 3)
        b = dentro(a + d * comp + np.array([0, 0, 0.10 * comp * sobe]) + r.normal(0, 0.07 * comp, 3))
        r1 = r0 * 0.55
        k = (6, 4, 3, 3)[nivel]
        m.cone(a, meio, r0, (r0 + r1) / 2, k)
        m.cone(meio, b, (r0 + r1) / 2, r1, k)
        if nivel >= 3:
            return
        n = (0, 6, 7)[nivel] if nivel else npern
        for i in range(n):
            t = r.uniform(0.25, 1.0) if nivel else r.uniform(0.72, 1.0)
            o = a + (meio - a) * t * 2 if t < 0.5 else meio + (b - meio) * (t - 0.5) * 2
            az = 2 * math.pi * (i + r.uniform(-0.3, 0.3)) / n + 1.3 * nivel
            lado = np.array([math.cos(az), math.sin(az), 0.0])
            lado = unit(lado - d * (lado @ d) + 1e-6)
            nd = d * (0.55 if nivel else 0.45) + lado * abre * r.uniform(0.6, 1.1) + np.array([0, 0, sobe * 0.35])
            c = {0: 0.80 * math.hypot(raio, rz), 1: 0.55 * raio + 0.7, 2: 0.36 * raio + 0.5}[nivel] * r.uniform(0.75, 1.2)
            ramo(o, nd, c, r1 * {0: 0.62, 1: 0.5, 2: 0.5}[nivel] * r.uniform(0.85, 1.1), nivel + 1)
    for i in range(troncos):
        az = 2 * math.pi * i / troncos + r.uniform(0, 1)
        o = np.array([x, y, z - 0.25]) + (np.array([math.cos(az), math.sin(az), 0]) * 0.22 if troncos > 1 else 0)
        d = np.array([math.cos(az) * 0.35, math.sin(az) * 0.35, 1.0]) if troncos > 1 else np.array([*r.normal(0, 0.06, 2), 1.0])
        ramo(o, d, h * frac * (1.9 if troncos > 1 else 1.0) + 0.4, 0.020 * h * (0.7 if troncos > 1 else 1.0), 0)


class Ramos(Malha):
    def cone(self, a, b, r0, r1, k):
        ax = unit(b - a)
        p1 = unit(np.cross(ax, [0, 0, 1] if abs(ax[2]) < 0.95 else [1, 0, 0]))
        p2 = np.cross(ax, p1)
        an = np.linspace(0, 2 * math.pi, k, endpoint=False)
        A, B_ = ([c + ra * (math.cos(t) * p1 + math.sin(t) * p2) for t in an] for c, ra in ((a, r0), (b, r1)))
        for i in range(k):
            j = (i + 1) % k
            self.face([A[i], A[j], B_[j], B_[i]], "ramos")


def construir():
    lista, nuas = [], []
    for x, y, h in CIPRESTES:
        lista.append(dict(x=x, y=y, z=cota(x, y), h=h, raio=0.85, tipo="conifera"))
    for x, y, h, r in FOLHOSAS:
        fora = PL.RAIO - 0.6 - math.hypot(x - PL.CENTRO[0], y - PL.CENTRO[1])
        r = min(r * 1.2, fora)
        if r > 1.4:
            nuas.append((x, y, cota(x, y), h, r))
    d = arvores.plantar(lista, obra=Obra(excluir=("Chao_", "Base", "Vegetacao", "muro_baixo")), pai=GRUPOS["Vegetacao"], cores={"conifera": (0.22, 0.30, 0.17)}, tronco_frac=0.20)
    d.pop("objetos")
    m, r = Ramos([]), np.random.default_rng(22)
    for i, a in enumerate(nuas):
        nua(m, *a, r, (0, 3, 1, 2, 0, 1, 3)[i % 7])
        d["lista"].append(dict(x=a[0], y=a[1], h=a[3], raio=round(a[4], 2), tipo="folhosa sem folha"))
    m.objeto("arvores_nuas", "vegetacao", GRUPOS["Vegetacao"], uv=None, liso=True)
    print("árvores", len(d["lista"]), "retiradas", d["retiradas"], "ramos", len(m.f))
    MEDIDAS["arvores"] = d["lista"]
