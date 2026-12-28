"""Costa: blocos de basalto angulosos de 1 a 4 m, meio enterrados, cada um no seu lugar: as saliências da nuvem a 25 cm."""
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull

from . import terreno
from .bateria import FORA
from .chao import ESTALEIRO, _rocha
from .geo import *  # noqa: F403
from .mar import faixa_terra, patamar_xy
from .planta import CENTRO, CONTORNO, MAR, RAIO

_S = np.load(terreno.AQUI / "dados" / "superficie.npz")
Q = float(_S["passo"])


def _superficie():
    """Superfície da nuvem na zona da costa, sem falhas, com as coordenadas de cada célula."""
    x0, y0 = float(_S["x0"]), float(_S["y0"])
    c0, c1 = int((-60 - x0) / Q), int((112 - x0) / Q)
    r0, r1 = int((-134 - y0) / Q), int((42 - y0) / Q)
    z = _S["z"][r0:r1, c0:c1] / 100.0
    mau = _S["vazio"][r0:r1, c0:c1] | (z < -5)
    i = ndi.distance_transform_edt(mau, return_distances=False, return_indices=True)
    z = z[tuple(i)]
    X, Y = np.meshgrid(x0 + (c0 + np.arange(z.shape[1])) * Q, y0 + (r0 + np.arange(z.shape[0])) * Q)
    return X, Y, z


def bloco(o, c, r, rng, mat):
    """Pedra angulosa: envolvente convexa de um paralelepípedo torto, de cantos partidos."""
    a = rng.uniform(0, math.pi)
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    p = np.array([(i, j, k) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
    q = rng.normal(size=(15, 3))
    p = np.vstack([p * rng.uniform(.30, .72, p.shape), q / np.linalg.norm(q, axis=1)[:, None] * rng.uniform(.70, 1.12, (15, 1))])
    p = (p * r) @ R.T
    t = rng.normal(0, .16, 2)              # assenta torto
    p[:, 2] += p[:, 0] * t[0] + p[:, 1] * t[1]
    p += c
    h = ConvexHull(p)
    m = p[h.vertices].mean(0)
    for s in h.simplices:
        n = np.cross(p[s[1]] - p[s[0]], p[s[2]] - p[s[0]])
        n = n if n @ (p[s].mean(0) - m) > 0 else -n
        if n[2] < -.75 * np.linalg.norm(n):     # a face de baixo está enterrada
            continue
        o.face(p[s], mat, n)


def construir(m):
    X, Y, z = _superficie()
    rng = np.random.default_rng(8)
    zona = _rocha().difference(CONTORNO.buffer(2.6)).difference(FORA.buffer(2.2)).difference(ESTALEIRO.buffer(1))
    sem = patamar_xy(1.3).union(faixa_terra().buffer(-1.5))          # patamar e terra castanha ao pé da muralha do mar
    nada = Malha("nada", "Terreno")
    ok = terreno.dentro(zona, X, Y) & (np.hypot(X - CENTRO[0], Y - CENTRO[1]) < RAIO - 2.6) & (z > MAR + .1)
    terra = ndi.distance_transform_edt(terreno.Z < MAR) * terreno.P       # ao largo a nuvem só tem ruído das ondas
    ok &= terreno.bil(terra, X, Y) < 2.2
    f = ndi.gaussian_filter(z, 2)
    livre = np.ones_like(ok)
    fino, largo = f - ndi.gaussian_filter(z, 7), f - ndi.gaussian_filter(z, 14)
    acaso = rng.random(z.shape)                 # enche o que falta: a costa é toda blocos, não uma rampa com blocos em cima
    soma = {k: m(f"Rochedos_costa{i}", "Terreno") for i, k in (("", "rochedo"), ("_2", "rochedo_medio"), ("_3", "rochedo_claro"))}
    tons = np.array(list(soma))
    n = 0
    for res, raio, lim in ((largo, 1.85, -.05), (largo, 1.35, .05), (fino, 1.05, .12), (fino, .62, -.05), (acaso, .95, -9), (acaso, .6, .35)):      # primeiro os grandes, depois os que cabem entre eles
        k = int(raio * 1.25 / Q) * 2 + 1
        pico = (ndi.maximum_filter(np.where(ok & livre, res, -9), k) == res) & ok & livre & (res > lim)
        for i, j in zip(*np.nonzero(pico)):
            r = raio * rng.uniform(.75, 1.25)
            e = np.array([r * rng.uniform(.8, 1.25), r * rng.uniform(.65, 1.0), r * rng.uniform(.6, .85)])
            topo = min(z[i, j], terreno.z(X[i, j], Y[i, j]) + 1.15 * e[2])       # nenhum bloco fica no ar ao pé do muro
            c = (X[i, j], Y[i, j], topo - e[2] * rng.uniform(.55, .75))
            tom = str(rng.choice(tons, p=(.45, .35, .20)))
            bloco(nada if sem.contains(Point(c[:2])) else soma[tom], c, e, rng, tom)
            q = int(r * .8 / Q)
            livre[max(0, i - q):i + q + 1, max(0, j - q):j + q + 1] = False
            n += 1
    # pedra isolada junto à borda da base (a nuvem dá-lhe 2,07 m)
    bloco(soma["rochedo"], (-38.4, -125.1, 1.15), np.array([.95, .8, 1.0]), rng, "rochedo")
    print(f"  {n} blocos na costa")
