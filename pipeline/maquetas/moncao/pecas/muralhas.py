"""Muralhas da 1.0: um só varrimento por segmento, a partir de dados/muralhas.json (tracado.py).

Cada segmento é um plano em talude com os vértices em mitra: as faces vizinhas partilham a aresta do cunhal a qualquer
altura. O perfil (fotografias 40 a 43, 47 e 50 a 57) é: face em talude até ao cordão (meia-cana), parapeito com capa
saliente, face de dentro até ao terrapleno. Nos parapeitos largos (baluarte S, obra baixa a nascente e frente NE) o
topo é relvado entre duas fiadas de pedra e as canhoneiras cortam só o parapeito, com o chão à cota do cordão.
"""
import math

import numpy as np
import shapely

from . import pedra
from .base import K, ler, un

DADOS = ler("muralhas.json")
SAPATAS = ler("sapatas.json")     # embasamento saliente no pé das frentes sul e sudeste (sapatas.py)
ALV, CAN, REL, COR = "alvenaria", "capa_parapeito", "terrapleno", "cordao"
RC = 0.16          # raio do cordão
CORTINA = 1.2      # do cordão ao topo do parapeito
FUNDO = 1.2        # alicerce abaixo do pé
ESPESSURA_LIVRE = 2.13  # muro solto da Porta de Salvaterra: a face de dentro na nuvem fica 1,95 m para dentro do ponto da porta
ADARVE_LIVRE = (37.80, -0.05, 9.3)   # caminho de ronda por dentro (nuvem): cota no eixo da porta, declive por metro, estação do eixo
SOCALCO = ("socalco", "ponta")

SEGS = []          # tudo o que o construtor, o terreno e o verificador precisam, por segmento


def _prepara():
    if SEGS:
        return
    for nome, l in DADOS.items():
        P = np.array(l["pts"], float)
        fechada = np.hypot(*(P[0] - P[-1])) < 0.05
        n = len(l["segs"])
        for i, g in enumerate(l["segs"]):
            a, b = P[i], P[i + 1]
            u = un(b - a)
            t = g["tipo"]
            s, topo, pe = (np.array(g[k], float) for k in ("s", "topo", "pe"))
            topo = np.maximum(topo, pe + 0.35)
            ter = np.array([np.nan if v is None else v for v in g["ter"]], float)
            hp = float(np.nanmedian(topo - ter)) if np.isfinite(ter).any() else 0.0
            hp = hp if 0 <= hp <= 1.6 else (1.15 if t in ("baluarte", "grosso", "escarpa2") and hp > 0 else 0.0)
            alto = float(np.median(topo - pe))
            zc = np.broadcast_to(np.array(g["zc"], float), len(s)).copy() if "zc" in g else topo - (CORTINA if t in ("baluarte", "grosso", "livre") else 0.75 if t == "grade" else 0.5)
            SEGS.append(dict(linha=nome, i=i, n=n, a=a, b=b, u=u, nr=np.array([u[1], -u[0]]), L=float(np.hypot(*(b - a))), tipo=t, s=s,
                             topo=topo, pe=pe, zc=zc, bt=g["bt"], w=g["w"], hp=hp, alto=alto, cortes=sorted(g.get("cortes", [])),
                             cordao=t not in SOCALCO and t != "escarpa2" and alto > 3.0,
                             ant=(i - 1 if i else (n - 1 if fechada else None)), seg=(i + 1 if i + 1 < n else (0 if fechada else None))))
    base = {}
    for k, g in enumerate(SEGS):
        base.setdefault(g["linha"], k)
    for g in SEGS:
        g["ant"] = None if g["ant"] is None else SEGS[base[g["linha"]] + g["ant"]]
        g["seg"] = None if g["seg"] is None else SEGS[base[g["linha"]] + g["seg"]]
        g["u0"] = sum(h["L"] for h in SEGS[base[g["linha"]]:base[g["linha"]] + g["i"]])


def esquina(V, g, h, o, oh):
    """Ponto do vértice V à distância o do plano de g e oh do plano do vizinho h (para fora)."""
    if h is None:
        return V + g["nr"] * o
    M = np.array([g["nr"], h["nr"]])
    if abs(np.linalg.det(M)) < 0.09:  # quase em linha reta
        return V + un(g["nr"] + h["nr"]) * o
    return V + np.linalg.solve(M, [o, oh])


def dados_escarpa():
    """O mesmo que a escarpa() da 0.9 deixava em ESC_DADOS, para as portas, o casario e as árvores."""
    _prepara()
    out = []
    for g in SEGS:
        ss = np.arange(0.2, max(g["L"] - 0.1, 0.3), 0.4)
        v = lambda k: np.interp(ss, g["s"], g[k])
        m = len(ss)
        out.append(dict(xy=g["a"] + g["u"] * ss[:, None], nr=np.tile(g["nr"], (m, 1)), a=np.zeros(m), bt=np.full(m, g["bt"]), topo=v("topo"),
                        pe=v("pe"), zc=v("zc"), id=f"{g['linha']}{g['i']}", alto=g["tipo"] not in SOCALCO, h=v("topo") - v("pe")))
    return out


def para_terreno():
    _prepara()
    por = {}
    for g in SEGS:
        por.setdefault(g["linha"], []).append(g)
    out = []
    for nome, gs in por.items():
        pts = [gs[0]["a"]] + [g["b"] for g in gs]
        dd = []
        for g in gs:
            pe = float(np.max(g["bt"] * (g["zc"] - g["pe"])))
            w = ESPESSURA_LIVRE if g["tipo"] == "livre" else g["w"]
            dd.append((w, max(pe, 0.2), g["topo"][0], g["topo"][-1], g["tipo"] in ("sem", "grade", "escarpa2") + SOCALCO and g["hp"] < 0.35))
        # o muro solto não separa cotas: a linha parte-se aí
        ini = 0
        for i, g in enumerate(gs + [None]):
            if g is None or g["tipo"] == "livre":
                if i > ini:
                    out.append((pts[ini:i + 1], dd[ini:i], True))
                if g is not None:
                    out.append((pts[i:i + 2], [dd[i]], False))
                ini = i + 1
    return out


FOLGA, ABAIXO, SUBIDA, ALCANCE = 0.5, 0.08, 0.62, 5.5
NOS_CAPA = []      # nós do chão que ficaram à cota das capas: entram todos na malha (a árvore quaternária tem 0,15 m de folga)
# pontas de muro que entram dentro de um muro mais alto: estações de 0,3 m, para o que fica enterrado se poder tirar;
# acabam antes da mitra do canto, senão o topo dobra sobre si
PONTAS = {("NE", 0): (0.0, 4.0), ("NE", 5): (12.0, 16.8), ("E", 4): (0.0, 5.0), ("Eb", 0): (0.0, 3.0), ("S", 3): (34.0, 39.3), ("St", 1): (19.5, 22.8), ("EsN", 5): (15.0, 16.8)}


def baixar_capas(Z, xs, ys):
    """Nenhum terreno por cima de um muro (condição G18): na planta de cada muro mais 0,5 m o chão fica 0,08 m abaixo da
    capa e daí para fora sobe a 62 %, até encontrar o chão que lá estava. Não passa para lá de um muro mais alto, porque o
    terreno de trás é ele que o segura. Nas canhoneiras o chão desce até à soleira."""
    _prepara()
    Z, passo = Z.copy(), xs[1] - xs[0]
    linhas = {}
    for g in SEGS:
        if g["tipo"] != "livre":
            linhas.setdefault(g["linha"], []).append(g)
    eixo = lambda g: shapely.LineString([g["a"], g["b"]])
    n_ = 0
    for g in SEGS:
        w = ESPESSURA_LIVRE if g["tipo"] == "livre" else g["w"]
        n, u = g["nr"], g["u"]
        ret = lambda s0, s1, d0, d1: shapely.Polygon([g["a"] + u * s + n * d for s, d in ((s0, d0), (s1, d0), (s1, d1), (s0, d1))])
        planta = ret(0.0, g["L"], 0.05, -w - 0.05)
        cantos = [esquina(g["a"], g, g["ant"], 0.05, 0.05), esquina(g["b"], g, g["seg"], 0.05, 0.05), esquina(g["b"], g, g["seg"], -w - 0.05, -w - 0.05),
                  esquina(g["a"], g, g["ant"], -w - 0.05, -w - 0.05)]                  # nos cunhais o topo acaba em mitra
        mitra = shapely.Polygon(cantos)
        planta = planta.union(mitra) if mitra.is_valid and mitra.area < planta.area + 40 else planta
        junto = planta.buffer(FOLGA, join_style="mitre")
        zona = planta.buffer(FOLGA + ALCANCE)
        altos = [h for nome, gs in linhas.items() if nome != g["linha"] for h in gs
                 if np.median(h["topo"]) > np.median(g["topo"]) + 0.3 and eixo(h).distance(planta) < FOLGA + ALCANCE]
        altos += [h for h in linhas.get(g["linha"], []) if h is not g and np.median(h["topo"]) > np.median(g["topo"]) + 0.8]
        if altos:
            corte = shapely.union_all([shapely.offset_curve(eixo(h), 0.05).buffer(0.15, cap_style="square") for h in altos])
            meio = ret(0.15 * g["L"], 0.85 * g["L"], -0.05, -0.5)
            pt = shapely.get_parts(zona.difference(corte))
            zona = shapely.union_all([p for p in pt if p.intersection(meio).area > 0.02])
        x0, y0, x1, y1 = zona.bounds
        r = np.s_[max(int((y0 - ys[0]) / passo), 0):int((y1 - ys[0]) / passo) + 2, max(int((x0 - xs[0]) / passo), 0):int((x1 - xs[0]) / passo) + 2]
        X, Y = np.meshgrid(xs[r[1]], ys[r[0]])
        k = shapely.contains_xy(zona, X, Y)
        P = shapely.points(X[k], Y[k])
        s = (X[k] - g["a"][0]) * u[0] + (Y[k] - g["a"][1]) * u[1]
        foge = min(max(abs(float((cantos[2] - g["b"]) @ u)), abs(float((cantos[3] - g["a"]) @ u))), 3.0)   # a mitra puxa as cotas do topo ao longo do pano
        lim = np.min([np.interp(s + q, g["s"], g["topo"]) for q in (-foge, 0.0, foge)], axis=0) - ABAIXO + SUBIDA * shapely.distance(P, junto)
        for c in g["cortes"]:
            if 1.0 < c < g["L"] - 1.0:
                boca = ret(c - 1.1, c + 1.1, 0.3, -w - 0.8)
                lim = np.minimum(lim, np.interp(c, g["s"], g["zc"]) + RC - ABAIXO + 1.2 * shapely.distance(P, boca))
        sub = Z[r]
        baixa = sub[k] > lim + 0.01
        n_ += int(baixa.sum())
        ao_pe = (sub[k] > lim - 0.12) & (shapely.distance(P, junto) < 0.6)
        NOS_CAPA.extend(np.column_stack([X[k], Y[k]])[ao_pe].tolist())
        sub[k] = np.minimum(sub[k], lim)
    print(f"  chão baixado para a cota das capas: {n_} nós")
    return _chao_das_sapatas(Z, xs, ys)


def _sapatas():
    """(segmento, dados, tampa no princípio, tampa no fim) de cada troço de embasamento."""
    por = {f"{g['linha']}{g['i']}": g for g in SEGS}
    for k, d in SAPATAS.items():
        g = por[k]
        liga = lambda h, c: h is not None and f"{h['linha']}{h['i']}" in SAPATAS and SAPATAS[f"{h['linha']}{h['i']}"]["tipo"] == d["tipo"] and c
        yield g, d, liga(g["ant"], d["s"][0] < 0.01), liga(g["seg"], d["s"][-1] > g["L"] - 0.02)


def _canto_sapata(g, d, s, o, ant, seg):
    """Ponto na planta à distância o do plano do cordão, em mitra onde o embasamento dá a volta ao ângulo."""
    for h, lado, V, q in ((g["ant"], ant, g["a"], s < 0.02), (g["seg"], seg, g["b"], s > g["L"] - 0.02)):
        if q and lado:
            e = SAPATAS[f"{h['linha']}{h['i']}"]
            f = o / d["beira"][0 if h is g["ant"] else -1]
            return esquina(V, g, h, o, f * e["beira"][-1 if h is g["ant"] else 0])
    return g["a"] + g["u"] * s + g["nr"] * o


def _chao_das_sapatas(Z, xs, ys):
    """O MDT sobe em rampa por cima do embasamento: o chão desce à cota que a nuvem tem à frente dele."""
    passo, n_ = xs[1] - xs[0], 0
    for g, d, ant, seg in _sapatas():
        ss = np.array(d["s"])
        q = [_canto_sapata(g, d, s, b, ant, seg) for s, b in zip(ss, d["beira"])]
        dentro = shapely.Polygon([g["a"] + g["u"] * ss[0] + g["nr"] * 0.3, *q, g["a"] + g["u"] * ss[-1] + g["nr"] * 0.3])
        zona = dentro.buffer(2.6, join_style="mitre")
        x0, y0, x1, y1 = zona.bounds
        r = np.s_[int((y0 - ys[0]) / passo):int((y1 - ys[0]) / passo) + 2, int((x0 - xs[0]) / passo):int((x1 - xs[0]) / passo) + 2]
        X, Y = np.meshgrid(xs[r[1]], ys[r[0]])
        s, o = ((X - g["a"][0]) * v[0] + (Y - g["a"][1]) * v[1] for v in (g["u"], g["nr"]))
        k = shapely.contains_xy(zona, X, Y) & (o > 0.25) & (s > ss[0] - 2.6) & (s < ss[-1] + 2.6)
        fora = shapely.distance(shapely.points(X[k], Y[k]), dentro)
        lim = np.interp(s[k], ss, d["chao"]) + 0.5 * np.maximum(fora - 1.0, 0)
        sub = Z[r]
        n_ += int((sub[k] > lim + 0.01).sum())
        NOS_CAPA.extend(np.column_stack([X[k], Y[k]])[fora < 1.1].tolist())
        sub[k] = np.minimum(sub[k], lim)
    print(f"  chão baixado ao pé dos embasamentos: {n_} nós")
    return Z


SECO, PEDRA_PE = np.array([1.0, 0.64, 1.0]), np.array([0.97, 0.89, 0.77])      # erva seca em cima e pedra terrosa na frente (Street View, jul. 2026)


def sapatas(m):
    """Embasamento de pedra solta: tampo com erva seca, a cair para fora, e frente quase a prumo. No banco largo a beira e o
    tampo são irregulares, como nas fotografias 39 e 47; o ressalto do baluarte sudeste é direito (fotografia 46)."""
    ac = np.random.default_rng(47)
    for g, d, ant, seg in _sapatas():
        S0 = np.array(d["s"])
        banco = d["tipo"] == "banco"
        ss = np.linspace(S0[0], S0[-1], max(2, int((S0[-1] - S0[0]) / (0.9 if banco else 4.0)) + 1))
        aneis, cores = [], []
        t = tom_do_pano(g)
        for i, s in enumerate(ss):
            f = 0.0 if not banco or i in (0, len(ss) - 1) else 1.0
            a, b, c, e = (float(np.interp(s, S0, d[k])) for k in ("dentro", "fora", "chao", "beira"))
            j = ac.normal(0, 1, 3) * f * (0.07, 0.06, 0.05)
            prf = [(0.15, a), (e - 0.25 + j[0], b + j[1]), (e - 0.04 + j[0], b - 0.12 + j[1]), (e + 0.02 + j[2], (b + c) / 2), (e + 0.08, c - 0.5)]
            aneis.append([(*map(float, _canto_sapata(g, d, s, o, ant, seg)), z) for o, z in prf])
            p = PEDRA_PE * t if banco else t
            cores.append([p, p, p, p, p * 0.85])
        for i in range(len(ss) - 1):
            A, B = aneis[i], aneis[i + 1]
            for j in range(4):
                uv = None
                if j:
                    uv = [(g["u0"] + ss[i], A[j][2]), (g["u0"] + ss[i + 1], B[j][2]), (g["u0"] + ss[i + 1], B[j + 1][2]), (g["u0"] + ss[i], A[j + 1][2])]
                # o perfil vai do muro para fora e para baixo: ao contrário do dos panos
                m.face([A[j], A[j + 1], B[j + 1], B[j]], "alvenaria_norte" if j else REL, uv and [uv[0], uv[3], uv[2], uv[1]],
                       [cores[i][j], cores[i][j + 1], cores[i + 1][j + 1], cores[i + 1][j]] if j else [SECO] * 4)
        for liga, A, c, inv in ((ant, aneis[0], cores[0], True), (seg, aneis[-1], cores[-1], False)):
            if not liga:
                q, cc = [*A, (*A[0][:2], A[-1][2])], [*c, c[-1]]
                m.face(q[::-1] if inv else q, "alvenaria_norte", cor=cc[::-1] if inv else cc)


# tom da pedra por pano, onde o Street View de julho de 2026 a mostra diferente do resto: castanha e escura no fosso sudeste,
# com musgo e hera seca nas faces viradas a norte e a nascente
TOM = {("S", 5): (0.88, 0.83, 0.74), ("S", 6): (0.82, 0.79, 0.72), ("S", 7): (0.84, 0.77, 0.66), ("S", 8): (0.90, 0.83, 0.72), ("S", 9): (0.86, 0.77, 0.65),
       ("S", 10): (0.61, 0.72, 0.55), ("S", 11): (0.61, 0.72, 0.54), ("S", 12): (0.64, 0.73, 0.56), ("E", 3): (0.80, 0.80, 0.70)}


def tom_do_pano(g):
    return np.array(TOM.get((g["linha"], g["i"]), (1.0, 1.0, 1.0)))


def _arco(g, portas):
    """Onde uma porta atravessa o segmento: estação do eixo, limites do vão (para um lado e outro do eixo), cota do teto em
    função do afastamento ao eixo e, no muro solto, o vão da face de dentro (de, até, cota da verga)."""
    out = []
    for d in portas.values():
        v = d.get("vao")
        n0 = un(d["normal"])
        if not v or n0 @ g["nr"] < 0.97:
            continue
        p0 = np.array(d["ponto"], float)
        t = np.array([-n0[1], n0[0]])
        den = g["u"] @ t
        s0 = float((p0 - g["a"]) @ t / den)
        q = g["a"] + g["u"] * s0
        if not (1.0 < s0 < g["L"] - 1.0) or np.hypot(*(q - p0)) > 4.5:
            continue
        if "verga" in v:
            out.append((s0, v["de"], v["ate"], lambda x, z=v["verga"]: z, v.get("dentro")))
        else:
            out.append((s0, -v["r"], v["r"], lambda x, z=d["soleira"] + v["omb"], q=v["r"]: z + math.sqrt(max(q * q - x * x, 0.0)), None))
    return out


def _perfil(g, s, zbot, zdentro=-1e9):
    """Listas (kind, afastamento, cota) na estação s: a de baixo (até ao cordão) e a de cima (parapeito)."""
    topo, zc, pe = (float(np.interp(s, g["s"], g[k])) for k in ("topo", "zc", "pe"))
    t, w = g["tipo"], g["w"]
    zf = max(pe - FUNDO, zbot)
    dentro = topo - g["hp"] - 0.8
    if t in SOCALCO:
        sal = 0.05 if g["alto"] > 1.0 else 0.0
        return [("t", 0, min(zf, topo - 0.3)), ("t", 0, topo - 0.22)], \
               [("t", 0, topo - 0.22), ("c", sal, topo - 0.22), ("c", sal, topo), ("c", -0.5, topo), ("c", -0.55, topo - 0.12), ("c", -w, topo - 0.3), ("c", -w, topo - 1.0)], \
               [ALV], [CAN, CAN, CAN, CAN, ALV, ALV]
    if t == "escarpa2":  # segunda linha: talude forte e remate arredondado, sem cordão
        return [("t", 0, min(zf, topo - 0.5)), ("t", 0, topo - 0.30)], \
               [("t", 0, topo - 0.30), ("c", -0.06, topo - 0.10), ("c", -0.22, topo), ("c", -0.65, topo), ("c", -0.85, topo - 0.10), ("c", -0.95, topo - 0.3), ("c", -0.95, dentro)], \
               [ALV], [ALV, ALV, ALV, ALV, ALV, ALV]
    if g["cordao"]:
        baixo = [("t", 0, zf), ("t", 0, zc - RC), ("c", RC * 0.7, zc - RC * 0.7), ("c", RC, zc), ("c", RC * 0.7, zc + RC * 0.7), ("c", 0, zc + RC)]
        mb = [ALV, COR, COR, COR, COR]
    else:
        baixo, mb = [("t", 0, zf), ("t", 0, zc + RC)], [ALV]
    z1 = zc + RC
    if t == "livre":
        z2 = ADARVE_LIVRE[0] + ADARVE_LIVRE[1] * (s - ADARVE_LIVRE[2])
        cima = [("c", -0.05, z1), ("c", -0.05, topo - 0.14), ("c", 0.03, topo - 0.14), ("c", 0.03, topo), ("c", -0.95, topo), ("c", -0.95, topo - 0.14),
                ("c", -0.88, topo - 0.14), ("c", -0.88, z2), ("c", -ESPESSURA_LIVRE, z2), ("c", -ESPESSURA_LIVRE, max(pe - FUNDO, zdentro))]
        return baixo, cima, mb, [ALV, CAN, CAN, CAN, CAN, CAN, ALV, CAN, ALV]
    if t == "grosso":
        cima = [("c", -0.05, z1), ("c", -0.05, topo - 0.14), ("c", 0.03, topo - 0.14), ("c", 0.03, topo), ("c", -0.65, topo), ("c", -0.7, topo + 0.03),
                ("c", -w + 0.45, topo + 0.03), ("c", -w + 0.4, topo), ("c", -w, topo), ("c", -w, dentro)]
        return baixo, cima, mb, [ALV, CAN, CAN, CAN, CAN, REL, CAN, CAN, ALV]
    if t in ("sem", "grade"):
        cima = [("c", -0.03, z1), ("c", -0.03, topo - 0.12), ("c", 0.04, topo - 0.12), ("c", 0.04, topo), ("c", -0.75, topo), ("c", -0.75, dentro)]
        return baixo, cima, mb, [ALV, CAN, CAN, CAN, ALV]
    cima = [("c", -0.05, z1), ("c", -0.05, topo - 0.14), ("c", 0.03, topo - 0.14), ("c", 0.03, topo), ("c", -w - 0.05, topo), ("c", -w - 0.05, topo - 0.14),
            ("c", -w, topo - 0.14), ("c", -w, dentro)]
    return baixo, cima, mb, [ALV, CAN, CAN, CAN, CAN, CAN, ALV]


def _mat(g, m):
    if m == ALV:
        t = g["tipo"]
        return ("alvenaria_rosal" if pedra.rosal(g["linha"], g["i"]) else "socalco" if t in SOCALCO else "alvenaria_segunda" if t == "escarpa2" else "alvenaria_norte")
    return "socalco_capa" if m == CAN and g["tipo"] in SOCALCO else m


def _pontos(g, s, perfil, ponta):
    """3D dos pontos do perfil na estação s; ponta = 'a' ou 'b' nos extremos (mitra com o vizinho)."""
    zc = float(np.interp(s, g["s"], g["zc"]))
    out = []
    for k, o, z in perfil:
        d = o + (g["bt"] * (zc - RC - z) if k == "t" else 0.0)
        if ponta:
            h = g["ant"] if ponta == "a" else g["seg"]
            V = g["a"] if ponta == "a" else g["b"]
            dh = d
            if h is not None and k == "t":
                zh = float(h["zc"][-1 if ponta == "a" else 0])
                dh = o + h["bt"] * (zh - RC - z)
                if h["tipo"] in SOCALCO or abs(zh - zc) > 0.8:
                    dh = o + h["bt"] * (zc - RC - z)
            p = esquina(V, g, h, d, dh)
        else:
            p = g["a"] + g["u"] * s + g["nr"] * d
        out.append((float(p[0]), float(p[1]), float(z)))
    return out


def _varre(m, g, ss, qual, zb, tampa0, tampa1, zd=lambda s: -1e9):
    """Faces de um perfil corrido ao longo do segmento, com a UV em metros: u segue o pano (contada desde o princípio da
    linha), v sobe pelo perfil."""
    aneis, perfis, mats = [], [], None
    for s in ss:
        pa = "a" if s < 1e-6 else "b" if s > g["L"] - 1e-6 else None
        prf = _perfil(g, s, zb(s), zd(s))
        mats, pts = prf[2 + qual], prf[qual]
        if qual == 0 and mats[0] == ALV:          # fiada a 1,3 m do chão, para o pé escurecer
            z = float(np.interp(s, g["s"], g["pe"])) + 1.3
            z = min(max(z, pts[0][2] + 0.01), pts[1][2] - 0.01)
            pts, mats = [pts[0], ("t", 0, z), *pts[1:]], [ALV, *mats]
        aneis.append(_pontos(g, s, pts, pa))
        v = [pts[0][2]]
        for p, q in zip(pts[:-1], pts[1:]):
            v.append(v[-1] + (q[2] - p[2] if q[2] - p[2] > abs(q[1] - p[1]) else math.hypot(q[1] - p[1], q[2] - p[2])))
        perfis.append(v)
    eh = pedra.rosal(g["linha"], g["i"])
    pe = [float(np.interp(s, g["s"], g["pe"])) for s in ss]
    cor = [pedra.tom(a, eh, p) * tom_do_pano(g) for a, p in zip(aneis, pe)]
    for i, (A, B) in enumerate(zip(aneis[:-1], aneis[1:])):
        va, vb = perfis[i], perfis[i + 1]
        # u pela posição na direção do pano (e não pela estação): nos cantos em mitra o talude avança para lá do vértice
        ua, ub = ([g["u0"] + float((np.array(p[:2]) - g["a"]) @ g["u"]) for p in R] for R in (A, B))
        for j in range(len(A) - 1):
            m.face([A[j], B[j], B[j + 1], A[j + 1]], _mat(g, mats[j]), [(ua[j], va[j]), (ub[j], vb[j]), (ub[j + 1], vb[j + 1]), (ua[j + 1], va[j + 1])],
                   [cor[i][j], cor[i + 1][j], cor[i + 1][j + 1], cor[i][j + 1]])
    if tampa0:
        m.face(aneis[0], _mat(g, ALV), cor=cor[0])
    if tampa1:
        m.face(aneis[-1][::-1], _mat(g, ALV), cor=cor[-1][::-1])
    return aneis


def _igual(g, h):
    """As duas faces encontram-se no vértice sem degrau (não precisa de tampa)."""
    if h is None or h["tipo"] != g["tipo"] or abs(h["w"] - g["w"]) > 0.3 or abs(h["hp"] - g["hp"]) > 3:
        return False
    return True


def construir(portas):
    """Malhas das muralhas, dos socalcos e dos cunhais. Devolve o comprimento por tipo."""
    _prepara()
    m, ms, mq, mg = pedra.Muro(), pedra.Muro(), pedra.Muro(), K.Malha()
    comp = {}
    for g in SEGS:
        comp[g["tipo"]] = comp.get(g["tipo"], 0) + g["L"]
        alvo = ms if g["tipo"] in SOCALCO else m
        arcos = _arco(g, portas) if g["tipo"] not in SOCALCO else []

        def zb(s):
            for s0, a, b, teto, _d in arcos:
                if a - 1e-3 <= s - s0 <= b + 1e-3:
                    return teto(s - s0)
            return -1e9

        def zd(s):
            for s0, *_, d in arcos:
                if d and d[0] - 1e-3 <= s - s0 <= d[1] + 1e-3:
                    return d[2]
            return -1e9
        ss = set(np.round(g["s"], 3)) | {0.0, g["L"]}
        for s0, a, b, _t, d in arcos:
            for p, q in ((a, b), d[:2]) if d else ((a, b),):
                ss |= {round(s0 + x, 3) for x in np.concatenate([np.linspace(p, q, 25), [p - 0.012, q + 0.012]])}
        if (g["linha"], g["i"]) in PONTAS:
            ss |= {round(float(v), 3) for v in np.arange(*PONTAS[g["linha"], g["i"]], 0.3)}
        ss = sorted(ss)
        ta = not _igual(g, g["ant"]) or abs(g["topo"][0] - g["ant"]["topo"][-1]) > 0.02
        tb = not _igual(g, g["seg"]) or abs(g["topo"][-1] - g["seg"]["topo"][0]) > 0.02
        _varre(alvo, g, ss, 0, zb, False, False)
        # o parapeito parte-se nas canhoneiras
        meia = 0.36
        lims = [0.0]
        for c in g["cortes"]:
            if 1.0 < c < g["L"] - 1.0:
                lims += [c - meia, c + meia]
        lims.append(g["L"])
        for k in range(0, len(lims), 2):
            s0, s1 = lims[k], lims[k + 1]
            tr = [s0] + [s for s in ss if s0 + 1e-3 < s < s1 - 1e-3] + [s1]
            if k + 2 < len(lims):  # chão da canhoneira, com as bocas alargadas para fora
                c0, c1 = s1, lims[k + 2]
                f = []
                for s, sg in ((c0, -1), (c1, 1)):
                    q = g["a"] + g["u"] * s
                    z = float(np.interp(s, g["s"], g["zc"])) + RC
                    f.append([(*(q + g["nr"] * 0.02), z), (*(q - g["nr"] * g["w"]), z + 0.02)])
                alvo.face([f[0][0], f[1][0], f[1][1], f[0][1]], CAN)
                fundo = [(x, y, z - 1.2) for x, y, z in (f[0][1], f[1][1])]              # a face de dentro por baixo da soleira
                alvo.face([f[0][1], f[1][1], fundo[1], fundo[0]], _mat(g, ALV))
            _varre(alvo, g, tr, 1, zb, ta if k == 0 else True, tb if k + 2 >= len(lims) else True, zd)
        if ta or tb:  # tampa do muro de baixo nas pontas
            for t, s in ((ta, 0.0), (tb, g["L"])):
                if t:
                    prf = _perfil(g, s, -1e9)
                    A = _pontos(g, s, prf[0], "a" if s == 0 else "b")
                    B = _pontos(g, s, [("c", -min(g["w"], 1.0) if g["tipo"] != "livre" else -ESPESSURA_LIVRE, z) for z in (prf[0][-1][2], prf[0][0][2])], "a" if s == 0 else "b")
                    alvo.face(A + B if s == 0 else (A + B)[::-1], _mat(g, ALV))
        if g["tipo"] == "grade":
            _gradeamento(mg, g)
    # cunhais de silhares alternados nos ângulos salientes, também nos da segunda linha (foto 46)
    for g in SEGS:
        h = g["seg"]
        if h is None or g["tipo"] in SOCALCO or h["tipo"] in SOCALCO or not (g["cordao"] or h["cordao"] or g["tipo"] == h["tipo"] == "escarpa2"):
            continue
        cr = g["u"][0] * h["u"][1] - g["u"][1] * h["u"][0]
        if cr < 0.30:  # exterior à direita: vértice saliente = viragem à esquerda
            continue
        V = g["b"]
        zc = min(g["zc"][-1], h["zc"][0])
        z0 = max(g["pe"][-1], h["pe"][0]) - 0.6
        for j, z in enumerate(np.arange(z0, zc - RC - 0.42, 0.44)):
            zt = z + 0.42
            for lado, (gg, sg) in enumerate(((g, -1), (h, 1))):
                c = 1.0 if (j + lado) % 2 == 0 else 0.55
                q = []
                for zz in (z, zt):
                    d1, d2 = g["bt"] * (g["zc"][-1] - RC - zz) + 0.035, h["bt"] * (h["zc"][0] - RC - zz) + 0.035
                    P0 = esquina(V, g, h, d1, d2)
                    q.append((P0, P0 + gg["u"] * sg * c))
                n3 = gg["nr"] * -0.12
                (a0, a1), (b0, b1) = q
                f = [(*a0, z), (*a1, z), (*b1, zt), (*b0, zt)]
                t = [(p[0] + n3[0], p[1] + n3[1], p[2]) for p in f]
                for face, dir_ in ((f, (*gg["nr"], 0)), ([f[3], f[2], t[2], t[3]], (0, 0, 1)), ([f[0], f[1], t[1], t[0]], (0, 0, -1)),
                                   ([f[1], f[2], t[2], t[1]], (*(gg["u"] * sg), 0))):
                    q3 = np.array(face)
                    nf = np.cross(q3[1] - q3[0], q3[2] - q3[1])
                    mq.face(face if nf @ np.array(dir_, float) > 0 else face[::-1], "cunhal")
    sapatas(m)
    m.objeto("Escarpas", "escarpas", "Muralhas")
    ms.objeto("Socalcos", "escarpas", "Muralhas")
    mq.objeto("Cunhais", "escarpas", "Muralhas")
    me = K.Malha()
    escadas(me)
    me.objeto("Escadas_muralha", "escarpas", ["lajeado_porta"], K.GRUPOS["Muralhas"], uv=1.0)
    mg.objeto("Gradeamento_norte", "escarpas", ["cunhal", "ferro_forjado"], K.GRUPOS["Muralhas"], uv=1.0)
    return {k: round(v, 1) for k, v in comp.items()}


# escadas de lajes: (pé, topo, cota do pé, cota do topo, largura)
ESCADAS = [((-388.6, 151.6), (-396.6, 150.9), 35.65, 38.4, 2.5)]   # subida ao baluarte noroeste (ortofoto, nuvem e foto 47)


def escadas(m):
    for a, b, z0, z1, larg in ESCADAS:
        a, b = np.array(a), np.array(b)
        n = int(round((z1 - z0) / 0.17))
        L = float(np.hypot(*(b - a)))
        u = (b - a) / L
        for k in range(n):
            t0, t1 = L * k / n, L * (k + 1) / n + (0.6 if k == n - 1 else 0.05)
            z = z0 + (z1 - z0) * (k + 1) / n
            m.caixa(a + u * (t0 + t1) / 2, u, t1 - t0, larg, z - 2.4, z, 0)


def _gradeamento(m, g):
    """Frente norte (fotografias 62 e 63): prumos de granito e três barras de ferro sobre a capa."""
    n = max(1, int(round(g["L"] / 2.6)))
    z = lambda s: float(np.interp(s, g["s"], g["topo"]))
    p = lambda s: g["a"] + g["u"] * s - g["nr"] * 0.35
    for i in range(n + (0 if g["seg"] is not None and g["seg"]["tipo"] == "grade" else 1)):
        s = min(max(g["L"] * i / n, 0.1), g["L"] - 0.1) if (i and i < n) or g["ant"] is None or g["ant"]["tipo"] != "grade" else 0.0
        m.caixa(p(s), g["u"], 0.16, 0.16, z(s) - 0.05, z(s) + 0.95, 0)
    for h in (0.3, 0.6, 0.88):
        a, b = p(0), p(g["L"])
        K.barra(m, (*a, z(0) + h), (*b, z(g["L"]) + h), 0.035, 1)


# ---------------------------------------------------------------- guaritas (posições; a forma é a da peça guaritas)
# Posições provadas na nuvem (saliência de 1,6 a 2 m acima da crista, com 0,5 m de largura) ou na fotografia; ver
# refs/moncao/volta1/guaritas.md. Na 1.2 saíram G15 (366, 61) e N3 (310, -119): o Street View de julho de 2026 mostra os dois
# ângulos sem guarita e a nuvem não tem lá nenhuma cúpula. (linha, vértice) = ângulo onde assenta.
GUARITAS = {"G07": ("Eb", 1), "G11": ("S", 1), "G13": ("N", 5), "G16": ("O", 3), "G18": ("SO", 8), "G19": ("SO", 6),
            "G20": ("N", 26), "G24": ("S", 6), "N1": ("S", 9), "N2": ("S", 11), "N4": ("S", 5), "N5": ("S", 4), "N7": ("N", 21)}


def guaritas():
    """[(id, centro, bissetriz para fora, cota do cordão, topo)] nos ângulos da tabela."""
    _prepara()
    por = {(g["linha"], g["i"]): g for g in SEGS}
    out = []
    for gid, (ln, v) in GUARITAS.items():
        g, h = por[(ln, v - 1)], por[(ln, v)]
        b = un(g["nr"] + h["nr"])
        zc = min(g["zc"][-1], h["zc"][0]) if gid != "G20" else g["zc"][-1]
        topo = min(g["topo"][-1], h["topo"][0]) if gid != "G20" else g["topo"][-1]
        zc = max(zc, topo - 0.75)
        out.append((gid, g["b"] + b * (-0.18 if gid == "G20" else 0.15), b, float(zc), float(topo)))   # G20: a cúpula na nuvem está para dentro da aresta
    return out
