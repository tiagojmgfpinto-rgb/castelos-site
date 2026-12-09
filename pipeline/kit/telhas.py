"""Telha de canudo com relevo (dez. 2026), passada de Guimarães (volta 4: textura_telha, cumeeira e UV na pendente)
para o kit, para todas as maquetas (opt-in). Guimarães e Braga continuam com as cópias que têm.

    from kit import telhas
    telhas.material_telha("telha", cor=(0.70, 0.42, 0.30), semente=11)   # material com mapa de normais, 3 m/imagem
    ...                                                                    # (as águas do telhado com o material "telha")
    telhas.uv_pendente(ob, materiais=("telha",))                          # u ao longo do beirado, v a subir a água
    for q in telhas.cumeeira(a, b): m.face(q, "telha_cumeeira")           # meia-cana sobre um cume ou uma tacaniça

A textura cobre 3 m (sete canais por imagem: canudos de c. 0,43 m de entre-eixo, fiadas de 0,375 m), a média da cor
fica na cor dada (medida nas fotografias do monumento).
"""
import math

import numpy as np

__all__ = ["ruido_ciclico", "fbm_ciclico", "textura_telha_canudo", "material_telha", "uv_pendente", "cumeeira",
           "METROS_TELHA"]

METROS_TELHA = 3.0


def ruido_ciclico(n, g, semente):
    """Ruído de valor periódico (n px, grelha g x g, g divide n): a textura repete-se sem costura."""
    r = np.random.default_rng(semente).random((g, g))
    t = np.arange(n) * g / n
    i = np.floor(t).astype(int)
    f = t - i
    f = f * f * (3 - 2 * f)
    i1 = (i + 1) % g
    a = r[i][:, i] * (1 - f)[None, :] + r[i][:, i1] * f[None, :]
    b = r[i1][:, i] * (1 - f)[None, :] + r[i1][:, i1] * f[None, :]
    return a * (1 - f)[:, None] + b * f[:, None]


def fbm_ciclico(n, g0, semente, oit=4):
    s, amp, tot, g = 0.0, 1.0, 0.0, g0
    for o in range(oit):
        if g > n:
            break
        s = s + amp * ruido_ciclico(n, g, semente + o)
        tot += amp
        amp *= 0.5
        g *= 2
    return s / tot


def textura_telha_canudo(cor, n=1024, canais=7, fiadas=8, semente=11, liquen=0.10, sujidade=0.35, escura=0.04,
                         liquen_cor=(0.70, 0.68, 0.58)):
    """Telha de canudo para 3 m por imagem (u ao longo do beirado, v a subir a pendente). Em cada passo (3/canais m)
    um cobertor convexo e um canal côncavo, fiadas de 3/fiadas m desencontradas por coluna; cada telha com o seu tom,
    sombra no encontro do cobertor com o canal e debaixo do bico da telha de cima, terra nos canais e líquen em
    manchas. Igual à textura_telha de Guimarães (volta 4). Devolve (cor, altura); a média da cor fica na cor dada."""
    rr = np.random.default_rng(semente)
    yy, xx = np.mgrid[0:n, 0:n] / n
    uu = xx * canais
    kc = np.round(uu).astype(int) % canais
    kk = np.floor(uu).astype(int) % canais
    xc = uu - np.round(uu)
    desl_c, desl_k = rr.uniform(0, 1, canais), rr.uniform(0, 1, canais)
    larg = 0.29
    em_cob = np.abs(xc) < larg
    col = np.where(em_cob, kc, kk + canais)
    vv = yy * fiadas + np.where(em_cob, desl_c[kc], desl_k[kk])
    fil = np.floor(vv).astype(int) % fiadas
    vp = vv - np.floor(vv)
    jit = rr.uniform(-0.03, 0.03, (2 * canais, fiadas))[col, fil]
    lg = larg * (1.0 - 0.10 * vp)
    x = np.clip((xc + jit) / lg, -1, 1)
    em_cob = np.abs(xc + jit) < lg
    xk = np.clip((np.abs(xc) - larg) / (0.5 - larg), 0, 1)
    nz = np.sqrt(np.clip(1 - x * x, 0, 1))
    alt = np.where(em_cob, 0.35 + 0.55 * nz, 0.30 - 0.20 * np.sin(np.pi / 2 * xk)) + 0.12 * vp
    luz_cob = 0.80 + 0.30 * nz - 0.16 * x - 0.35 * np.clip((np.abs(x) - 0.82) / 0.18, 0, 1)
    luz_can = 0.68 + 0.10 * xk - 0.25 * np.clip(1 - xk / 0.25, 0, 1)
    luz = np.where(em_cob, luz_cob, luz_can)
    sombra = 1 - np.where(em_cob, 0.35, 0.25) * np.clip((vp - 0.84) / 0.16, 0, 1) ** 1.4
    bico = 1 + 0.12 * np.clip(1 - vp / 0.06, 0, 1) * em_cob
    val = np.exp(rr.normal(0, 0.10, (2 * canais, fiadas)))
    mat = 1 + rr.normal(0, 0.025, (2 * canais, fiadas, 3))
    val[rr.random((2 * canais, fiadas)) < escura] *= 0.72
    f = (val[col, fil] * luz * sombra * bico)[..., None] * mat[col, fil]
    g1 = fbm_ciclico(n, 8, semente + 1)
    g2 = fbm_ciclico(n, 32, semente + 2)
    suj = np.clip((g1 - 0.42) / 0.25, 0, 1) * sujidade * np.where(em_cob, 0.5, 1.0)
    f = f * (1 - suj[..., None] * np.array([0.42, 0.40, 0.38]))
    g3 = fbm_ciclico(n, 64, semente + 3)
    lq = np.clip((g3 * (0.7 + 0.6 * g2) - (1 - liquen) * 0.95) / 0.06, 0, 1) * np.where(em_cob, 1.0, 0.5)
    tex = np.array(cor)[None, None] * f
    tex = tex * (1 - 0.55 * lq[..., None]) + np.array(liquen_cor)[None, None] * 0.55 * lq[..., None]
    grao = fbm_ciclico(n, 256, semente + 4, oit=2)
    tex = tex * (0.95 + 0.10 * grao)[..., None]
    tex = tex * (np.array(cor) / tex.reshape(-1, 3).mean(0))[None, None]
    return np.clip(tex, 0, 1), alt + 0.02 * grao


def material_telha(nome, cor, semente=11, rug=0.8, n=512, relevo=14.0, forca=0.9, **kw):
    """Material de telha de canudo (cor de média `cor`, mapa de normais) em kit.materiais.MATS. As faces com este
    material precisam da UV da pendente (uv_pendente), a METROS_TELHA m por imagem."""
    from .geometria import normais
    from .materiais import material
    from .texturas import imagem
    t, a = textura_telha_canudo(cor, n=n, semente=semente, **kw)
    return material(nome, (1, 1, 1), rug, imagem(nome, t), normal=imagem(nome + "_n", normais(a, relevo * n / 512)),
                    forca=forca)


def uv_pendente(ob, materiais=("telha",), escala=METROS_TELHA, prefixo=True):
    """Nas faces das águas (material com nome em `materiais`, ou a começar por um deles se `prefixo`), u corre ao
    longo do beirado e v sobe a pendente, para os canudos descerem a água; as outras faces ficam com a UV que
    tinham. `escala`: metros por imagem."""
    import bpy  # noqa: F401
    me = ob.data
    if not me.uv_layers:
        me.uv_layers.new(name="UVMap")
    uv = me.uv_layers.active.data
    nomes = [s.material.name if s.material else "" for s in ob.material_slots]
    alvo = {i for i, nm in enumerate(nomes)
            if any((nm.startswith(m) if prefixo else nm == m) for m in materiais)}
    if not alvo:
        return 0
    mw = ob.matrix_world
    k = 0
    for poly in me.polygons:
        if poly.material_index not in alvo:
            continue
        n = mw.to_3x3() @ poly.normal
        if not (0.05 < abs(n.z) < 0.995):
            continue
        n.normalize()
        tg = np.array([-n.y, n.x, 0.0])
        tg /= np.linalg.norm(tg)
        bt = np.cross([n.x, n.y, n.z], tg)
        if bt[2] < 0:
            bt = -bt
        for li in poly.loop_indices:
            co = np.array(mw @ me.vertices[me.loops[li].vertex_index].co)
            uv[li].uv = (float(co @ tg) / escala, float(co @ bt) / escala)
        k += 1
    return k


def cumeeira(a, b, r=0.13, k=5, folga=0.02):
    """Fiada de telhas de cumeeira (meia cana de c. 2r) sobre um cume ou uma tacaniça, de a até b: lista de quadriláteros
    (pontos 3D) com as normais para fora. Como a cumeeira de Guimarães (volta 4)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = np.linalg.norm(d)
    if L < 0.3:
        return []
    d /= L
    up = np.array([0.0, 0.0, 1.0]) - d * d[2]
    up /= np.linalg.norm(up)
    lado = np.cross(d, up)
    ths = np.linspace(0, math.pi, k + 1)
    prof = [lado * r * math.cos(t) + up * (r * 0.75 * math.sin(t) + folga) for t in ths]
    return [[tuple(a + prof[i]), tuple(b + prof[i]), tuple(b + prof[i + 1]), tuple(a + prof[i + 1])]
            for i in range(len(ths) - 1)]
