"""Terreno em disco (PL.DISCO) por classes nítidas, com a saia da base redonda. Por agora só relva e terra do pátio."""
from pecas.base import *  # noqa: F401,F403
from kit import chao
from pecas import norte, cerca


def _retoques():
    """O chão desce sob o pavimento das rodas e dentro dos muros grossos, e à cota da soleira no vão da poterna."""
    X, Y = np.meshgrid(XS, YS)
    Z = ZG.copy()
    for k, R in (("O", PL.RODA_O), ("E", PL.RODA_E)):
        d = shapely.contains_xy(shapely.Polygon(R["fora"]).buffer(-0.25), X, Y)
        Z[d] = np.minimum(Z[d], norte.Z_MIOLO[k] - 0.12)
    d = shapely.contains_xy(shapely.Polygon(PL.RAMPA).buffer(-0.1), X, Y)
    Z[d] -= 0.3
    # sob a barbacã o degrau do relevo fica na metade de dentro do muro, para o chão não furar o capeamento
    d = shapely.contains_xy(PL.BARBACA_POL.difference(shapely.LineString(PL.BARBACA).buffer(-0.02)), X, Y) & (shapely.distance(shapely.LineString(PL.BARBACA), shapely.points(X, Y)) < 0.8)
    baixo = ndi.minimum_filter(Z, size=5)
    Z[d] = baixo[d]
    f, prof, z = cerca.POT["f"], cerca.POT["prof"], cerca.POT["z"]
    dx, dy = X - f.o[0], Y - f.o[1]
    s, q = dx * f.t[0] + dy * f.t[1], dx * f.n[0] + dy * f.n[1]
    fora = np.maximum(np.maximum(q - 0.3, -prof - 0.3 - q), 0)
    lim = z - 0.02 + 0.3 * fora + 0.6 * np.maximum(np.abs(s) - 1.0, 0)
    k = (np.abs(s) < 2.2) & (fora < 3)
    Z[k] = np.minimum(Z[k], lim[k])
    k = (np.abs(s) < 1.4) & (q < 0.3) & (q > -prof - 0.3)
    Z[k] = z - 0.02
    return Z


def construir():
    Z = _retoques()
    buraco = shapely.Polygon(PL.CISTERNA).buffer(0.2, join_style="mitre")
    dom = PL.DISCO.difference(buraco)
    patio = PL.PATIO.buffer(0.3).difference(buraco)
    cl = {"terra": patio, "relva": dom.difference(patio)}
    pecas = chao.malhas_adaptativas(cl, XS, YS, Z, dom, tol=0.05, nivel_max=4, segmento=1.0)
    for n, (V, F) in pecas.items():
        me = bpy.data.meshes.new("chao_" + n)
        me.from_pydata(V.tolist(), [], F.tolist())
        me.update()
        me.materials.append(MATS[n])
        ob = bpy.data.objects.new("Chao_" + n, me)
        bpy.context.scene.collection.objects.link(ob)
        ob["elemento"] = "terreno" if n != "terra" else "patio"
        ob.parent = GRUPOS["Terreno"]
        uv_mundo(ob, 4.0)
        me.shade_smooth()
    m = Malha(["base"])
    b = np.array(shapely.segmentize(PL.DISCO.exterior, 1.0).coords)[:-1]
    z = amostra(Z, XS[0], YS[0], XS[1] - XS[0], b[:, 0], b[:, 1])
    z0 = float(Z[shapely.contains_xy(PL.DISCO, *np.meshgrid(XS, YS))].min()) - 2.0
    m.prisma(b, z0, z + 0.0, 0, topo=False, fundo=True)
    m.objeto("base", None, GRUPOS["Terreno"], uv=None)
    MEDIDAS["terreno"] = {"centro": PL.CENTRO, "raio": PL.RAIO, "fundo": round(z0, 2)}
