"""Peniche: muralhas — panos em talude, cordão, parapeitos, merlões contados, cunhais, guaritas e o arco com mata-cães.

Cada linha de tracado.MURALHAS dá um corpo maciço (o pano, da rocha à soleira das canhoneiras) e, por cima, os merlões,
um a um, nos intervalos medidos. O pé do pano entra 0,8 m no terreno, por isso não há frestas nem peças no ar.
"""
import math

import numpy as np

from kit.arquitetura import Quadro

from . import tracado as T
from .base import MEDIDAS, Malha, comprimentos, desvio, ponto_em, unit
from .fachadas import FaceCurva, Q_bloco, fachada, janela
from .terreno import TUNEL, cota_t

TALUDE = 1 / 8.0
# troços onde o pano se interrompe: a porta da ponte (peça de ponte.py) e as bocas do túnel (o pé sobe acima da abóbada)
PORTA_MEIA = 2.08       # o pano encosta às pilastras do frontispício (c33)


def _seccoes(w):
    """Troços contínuos de uma muralha: [(s0, s1, pé forçado ou None)], sem o vão da porta da ponte."""
    pts = np.array([p[:2] for p in w["pts"]], float)
    ac = comprimentos(pts)
    cortes = []  # (s0, s1, pé) dos troços especiais
    if w["nome"] == "Baluarte_norte":
        cortes.append((ac[4] + T.PORTA_S - PORTA_MEIA, ac[4] + T.PORTA_S + PORTA_MEIA, "aberto"))
    for b, _, _, _ in TUNEL["bocas"]:
        for i in range(len(pts) - 1):
            t = unit(pts[i + 1] - pts[i])
            rel = b - pts[i]
            s, d = rel @ t, abs(rel[0] * t[1] - rel[1] * t[0])
            if 0 < s < ac[i + 1] - ac[i] and d < 4.0:
                meia = TUNEL["largura"] / 2 + 0.5
                cortes.append((ac[i] + s - meia, ac[i] + s + meia, TUNEL["fecho"] + 0.45))
    cortes.sort(key=lambda c: c[0])
    out, s = [], 0.0
    for a, b, pe in cortes:
        out.append((s, a, None))
        if pe != "aberto":
            out.append((a, b, pe))
        s = b
    out.append((s, ac[-1], None))
    return out


class Linha:
    """Uma muralha com as cotas interpoladas ao longo dela."""

    def __init__(self, w):
        self.w = w
        p = np.array(w["pts"], float)
        self.xy, self.topo, self.chao = p[:, :2], p[:, 2], p[:, 3]
        self.ac = comprimentos(self.xy)
        self.L = self.ac[-1]
        self.f = w["fora"]
        self.dentro = {}
        # cota do cordão, medida nas fotografias onde não acompanha o chão de dentro: [(troço, distância, cota)]
        cz = w.get("cordao_z")
        self.cz = None if cz is None else (np.array([self.ac[i] + s for i, s, _ in cz]), np.array([z for _, _, z in cz]))

    def z(self, s, v):
        return float(np.interp(s, self.ac, v))

    def cordao(self, s):
        return self.z(s, self.chao) - 0.05 if self.cz is None else float(np.interp(s, *self.cz))

    def fora(self, s, d):
        """Ponto à distância s, afastado d para fora (nos vértices, na bissetriz)."""
        k = np.nonzero(np.abs(self.ac - s) < 1e-6)[0]
        if len(k) and 0 < k[0] < len(self.xy) - 1:
            i = int(k[0])
            return desvio(self.xy[i - 1:i + 2], self.f * d)[1]
        q, t = ponto_em(self.xy, s)
        return q + np.array([-t[1], t[0]]) * self.f * d

    def dentro_de(self, s, d):
        """O mesmo do lado de dentro, sem passar o ângulo da linha interior: num bico apertado as perpendiculares cruzavam-se."""
        q = self.fora(s, -d)
        i = int(np.clip(np.searchsorted(self.ac, s, side="right") - 1, 0, len(self.xy) - 2))
        if min(abs(self.ac - s)) < 1e-6:
            return q
        t = unit(self.xy[i + 1] - self.xy[i])
        esq = [desvio(self.xy[j - 1:j + 2], -self.f * d)[1] if 0 < j < len(self.xy) - 1 else None for j in (i, i + 1)]
        u = (q - self.xy[i]) @ t
        lo = u if esq[0] is None else max(u, min((esq[0] - self.xy[i]) @ t, (self.ac[i + 1] - self.ac[i]) / 2))
        hi = lo if esq[1] is None else min(lo, max((esq[1] - self.xy[i]) @ t, (self.ac[i + 1] - self.ac[i]) / 2))
        return q + t * (hi - u)

    def paragens(self, s0, s1, passo=None):
        vs = [s0] + [float(a) for a in self.ac if s0 + 0.02 < a < s1 - 0.02] + [s1]
        if passo:
            out = []
            for a, b in zip(vs[:-1], vs[1:]):
                n = max(1, int(math.ceil((b - a) / passo)))
                out += [a + (b - a) * i / n for i in range(n)]
            vs = out + [s1]
        return vs

    def merloes(self):
        w = self.w
        if "merloes" in w:
            return list(w["merloes"])
        fim = self.L
        if w.get("fim_parapeito"):
            fim = self.ac[w["fim_parapeito"]] + 21.9
        gs = sorted((self.ac[i] + s, lg) for i, v in w.get("vaos", {}).items() for s, lg, *_ in v)
        for i, v in w.get("vaos", {}).items():      # canhoneiras de faces oblíquas: a boca de dentro é a medida no MDS
            for s, lg, *d in v:
                if d:
                    self.dentro[round(self.ac[i] + s - lg / 2, 3)], self.dentro[round(self.ac[i] + s + lg / 2, 3)] = self.ac[i] + d[0], self.ac[i] + d[1]
        out, a = [], 0.0
        for s, lg in gs:
            out.append((a, s - lg / 2))
            a = s + lg / 2
        out.append((a, fim))
        if w["nome"] == "Baluarte_norte":  # a porta da ponte abre o parapeito: a guarita fica no meio
            g0, g1 = self.ac[4] + T.PORTA_S - PORTA_MEIA, self.ac[4] + T.PORTA_S + PORTA_MEIA
            novo = []
            for a, b in out:
                if a < g0 and b > g1:
                    novo += [(a, g0), (g1, b)]
                else:
                    novo.append((a, b))
            out = novo
        return out


def pe_do_pano(L, s, alv):
    """Cota do pé: o terreno à frente (mínimo de 4 m de pano), sem descer mais do que a altura da alvenaria."""
    zs = []
    for ds in (-2.0, -1.0, 0.0, 1.0, 2.0):
        q = L.fora(min(max(s + ds, 0.0), L.L), 1.0)
        zs.append(float(cota_t(*q)))
    return max(min(zs), L.z(s, L.topo) - alv - 0.3) - 0.8


def pano(m, mc, L):
    w, esp = L.w, L.w["esp"]
    # o corte do cordão: meia-cana de 0,17 m logo abaixo da soleira
    perfil_c = [(0.0, -0.2), (0.12, -0.17), (0.19, -0.06), (0.19, 0.06), (0.12, 0.17), (0.0, 0.2)]
    inclinado = w.get("inclinado")
    dentro = "canhoneira" if inclinado else "muralha"
    for s0, s1, forcado in _seccoes(w):
        ss = L.paragens(s0, s1, 2.5)
        aneis = []
        for s in ss:
            ch = L.z(s, L.chao)
            zs = ch + w["soleira"]
            zc = min(L.cordao(s), zs - 0.1)
            zp = pe_do_pano(L, s, w["alv"]) if forcado is None else forcado
            zp = min(zp, zc - 0.4)
            aneis.append([(*L.fora(s, (zc - zp) * TALUDE), zp), (*L.fora(s, 0.0), zc), (*L.fora(s, 0.0), zs), (*L.fora(s, -esp), zs),
                          (*L.fora(s, -esp), zp)])
        mats = ["muralha", "merlao", "capa_merlao" if not inclinado else "canhoneira", dentro, "muralha"]
        for a, b in zip(aneis[:-1], aneis[1:]):
            for i in range(5):
                j = (i + 1) % 5
                m.face([a[i], a[j], b[j], b[i]], mats[i])
        m.face(aneis[0], "muralha")
        m.face(aneis[-1][::-1], "muralha")
        if w.get("cordao", True):
            ss = L.paragens(s0, s1)
            cs = [[(*L.fora(s, o), L.cordao(s) + h) for o, h in perfil_c + [(-0.1, 0.2), (-0.1, -0.2)]] for s in ss]
            for a, b in zip(cs[:-1], cs[1:]):
                for i in range(8):
                    j = (i + 1) % 8
                    mc.face([a[i], a[j], b[j], b[i]], "cordao")
            mc.face(cs[0], "cordao")
            mc.face(cs[-1][::-1], "cordao")


CAIXAS = []       # interiores dos merlões em caixa do parapeito SO (planta, cota da terra), para os tufos de natural.py


def caixa_de_erva(m, L, a, b, esp):
    """Topo de um merlão em caixa (d088, c03, c11): rebordo de alvenaria de 0,4 m gasto pelo tempo, a terra 0,45 m mais
    abaixo e uma moita de erva a sair por cima. Devolve (planta do interior, cota da terra)."""
    g = np.random.default_rng(int(a * 100) + int(L.xy[0][0] * -10))
    ss = L.paragens(a, b, 0.8)
    n = len(ss)
    r = 0.42
    dent = [min(max(s, a + r), b - r) for s in ss]
    # contorno: lado de fora de a para b, lado de dentro de b para a
    fora = [(*L.fora(s, -0.012), L.z(s, L.topo) - L.w.get("queda", 0.06)) for s in ss] + [(*L.dentro_de(s, esp - 0.08), L.z(s, L.topo) + 0.03) for s in ss[::-1]]
    inte = [L.fora(s, -r) for s in dent] + [L.dentro_de(s, esp - r - 0.08) for s in dent[::-1]]
    fundo = float(L.z((a + b) / 2, L.topo)) - 0.45
    borda = [(*q, f[2] + 0.02 + g.uniform(-0.05, 0.05)) for q, f in zip(inte, fora)]
    k = 2 * n
    for i in range(k):
        j = (i + 1) % k
        m.face([fora[i], fora[j], borda[j], borda[i]], "merlao")
        m.face([borda[i], borda[j], (*inte[j], fundo), (*inte[i], fundo)], "merlao")
    c = np.mean(inte, axis=0)
    # terra com erva: sobe do rebordo para o meio, em monte irregular
    aneis = [[(*q, fundo + 0.02) for q in inte]]
    for f_, h in ((0.86, 0.38), (0.55, 0.6)):
        aneis.append([(*(c + (np.array(q) - c) * f_), fundo + h * g.uniform(0.75, 1.15)) for q in inte])
    m.coluna(aneis, "erva_merlao")
    return [tuple(q) for q in inte], fundo + 0.45


def merloes(m, L):
    """Merlões nos intervalos medidos. Canhoneiras com as faces a abrir para dentro; no parapeito SE o topo é
    inclinado para fora e o amarelo só está nas faces das canhoneiras e do lado de dentro."""
    w, esp = L.w, L.w["esp"]
    incl, caixa = w.get("inclinado"), w.get("caixa")
    bis = w.get("bisel", 0.0 if (incl or caixa) else 0.3)
    ms = L.merloes()
    for a, b in ms:
        if b - a < 0.3:
            continue
        ss = L.paragens(a, b, 1.2)
        ext, dnt = [], []
        for k, s in enumerate(ss):
            zb, zt = L.z(s, L.chao) + w["soleira"] - 0.1, L.z(s, L.topo)     # entra 10 cm no pano
            ze, zi = (zt - 0.12, zt + 0.23) if incl else (zt - w.get("queda", 0.06), zt + 0.03)
            si = s
            if k == 0 and a > 0.01:
                si = s + bis
            if k == len(ss) - 1 and b < L.L - 0.01:
                si = s - bis
            obl = L.dentro.get(round(s, 3)) if k in (0, len(ss) - 1) else None
            si = obl if obl is not None else si
            pe, pi = L.fora(s, -0.012), L.dentro_de(si if abs(si - s) > 1e-6 else s, esp - 0.08)
            ext.append(((*pe, zb), (*pe, ze)))
            dnt.append(((*pi, zb), (*pi, zi)))
        lado = "canhoneira" if incl else "merlao"
        for (e0, e1), (f0, f1), (d0, d1), (g0, g1) in zip(ext[:-1], ext[1:], dnt[:-1], dnt[1:]):
            m.face([e0, f0, f1, e1], "merlao")
            m.face([g0, d0, d1, g1], lado)
            if not (caixa and b - a > 1.6):
                m.face([e1, f1, g1, d1], "capa_merlao")
        m.face([dnt[0][0], ext[0][0], ext[0][1], dnt[0][1]], lado)
        m.face([ext[-1][0], dnt[-1][0], dnt[-1][1], ext[-1][1]], lado)
        if caixa and b - a > 1.6:
            CAIXAS.append(caixa_de_erva(m, L, a, b, esp))
    if w.get("tapa"):   # as frestas entre merlões não chegam à face de fora: um murete contínuo fecha-as (c62)
        for (_, a), (b, _) in zip(ms[:-1], ms[1:]):
            aneis = [[(*L.fora(s, o), z) for s, o, z in ((a, -.012, h0(a)), (b, -.012, h0(b)), (b, -w["tapa"], h0(b)), (a, -w["tapa"], h0(a)))]
                     for h0 in (lambda s: L.z(s, L.chao), lambda s: L.z(s, L.topo) - 0.15)]
            m.coluna(aneis, "merlao")
    return len([1 for a, b in ms if b - a >= 0.3])


def cunhais(m, L):
    """Cunhais aparelhados nos ângulos salientes, em fiadas alternadas, com o talude do pano."""
    if not L.w.get("cordao", True):
        return
    for i in range(1, len(L.xy) - 1):
        t1, t2 = unit(L.xy[i] - L.xy[i - 1]), unit(L.xy[i + 1] - L.xy[i])
        vira = (t1[0] * t2[1] - t1[1] * t2[0]) * L.f   # negativo: ângulo saliente visto de fora
        if vira > -0.25:
            continue
        zc = L.chao[i] - 0.3
        zp = pe_do_pano(L, L.ac[i], L.w["alv"])
        n1, n2 = np.array([-t1[1], t1[0]]) * L.f, np.array([-t2[1], t2[0]]) * L.f

        def anel(z, l1, l2, sal=0.05):
            o = (L.chao[i] - 0.05 - z) * TALUDE + sal
            f = desvio(L.xy[i - 1:i + 2], L.f * o)[1]
            d = desvio(L.xy[i - 1:i + 2], L.f * (o - 0.3))[1]
            return [(*f, z), (*(f + t2 * l2), z), (*(f + t2 * l2 - n2 * 0.3), z), (*d, z), (*(f - t1 * l1 - n1 * 0.3), z), (*(f - t1 * l1), z)]
        k = max(1, int(round((zc - zp) / 0.5)))
        for j in range(k):
            z0, z1 = zp + (zc - zp) * j / k + 0.008, zp + (zc - zp) * (j + 1) / k - 0.008
            l1, l2 = (0.95, 0.6) if j % 2 else (0.6, 0.95)
            m.coluna([anel(z0, l1, l2), anel(z1, l1, l2)], "cunhal")


def _hex(c, r, z, rot):
    """Anel sextavado de raio r (ao vértice), com a face 0 virada para o azimute rot."""
    return [(c[0] + r * math.cos(rot + math.pi / 6 + k * math.pi / 3), c[1] + r * math.sin(rot + math.pi / 6 + k * math.pi / 3), z) for k in range(6)]


FECHO_GUARITA = 3.0   # do piso ao fecho da cúpula


def guarita(m, c, azimute, fecho, R=1.1):
    """Guarita sextavada (c69, c20): mísula em cinco molduras, rodapé de cantaria, painéis rebocados entre pilastras,
    janela quadrada numa face e seteira redonda ou fresta nas outras, cornija, cúpula de seis gomos, agulha e bola."""
    rot, piso, P = math.radians(azimute), fecho - FECHO_GUARITA, "guarita_pedra"
    c = np.asarray(c, float)
    # mísula: cada moldura sai mais do que a de baixo
    m.coluna([_hex(c, r, piso + z, rot) for r, z in (
        (0.16, -1.02), (0.3, -0.98), (0.34, -0.8), (0.5, -0.77), (0.54, -0.6), (0.7, -0.57), (0.74, -0.4), (0.9, -0.37), (0.95, -0.2),
        (1.06, -0.18), (1.16, -0.08), (1.16, 0.0), (1.08, 0.02))], P)
    zc = piso + 1.83                                    # base da cornija
    m.coluna([_hex(c, R + 0.05, piso, rot), _hex(c, R + 0.05, piso + 0.36, rot)], P)
    m.coluna([_hex(c, R, piso + 0.34, rot), _hex(c, R, zc, rot)], "guarita")
    ap, meio = R * math.cos(math.pi / 6), R / 2
    for k in range(6):
        a = rot + k * math.pi / 3
        n = np.array([math.cos(a), math.sin(a)])
        Q = Quadro(m, c + n * ap, n)
        for sg in (-1, 1):                              # pilastras nas arestas: o painel fica rebaixado
            s0, s1 = sorted((sg * (meio - 0.15), sg * (meio + 0.01)))
            Q.bloco(s0, s1, piso + 0.35, zc - 0.01, -0.05, 0.035, P)
        z = piso + 1.33
        if k == 0:
            j = 0.14
            for s0, s1, z0, z1 in ((-j - 0.09, -j, z - j, z + j), (j, j + 0.09, z - j, z + j), (-j - 0.09, j + 0.09, z - j - 0.09, z - j),
                                   (-j - 0.09, j + 0.09, z + j, z + j + 0.09)):
                Q.bloco(s0, s1, z0, z1, -0.02, 0.02, P)
            Q.bloco(-j, j, z - j, z + j, -0.02, 0.005, "sombra")
        elif k == 3:
            Q.bloco(-0.3, 0.3, piso + 0.36, piso + 1.7, -0.02, 0.006, "sombra")   # porta para o terrapleno
        else:                                           # fresta com o óculo em baixo
            Q.bloco(-0.13, 0.13, z - 0.24, z + 0.2, -0.02, 0.012, P)
            Q.bloco(-0.025, 0.025, z - 0.1, z + 0.14, -0.02, 0.018, "sombra")
            Q.arco_sz(0, 0.0001, 0.055, z - 0.13, 0.0, 0.018, "sombra", a0=0, a1=2 * math.pi, k=10)
    m.coluna([_hex(c, R + 0.03, zc - 0.03, rot), _hex(c, R + 0.05, zc + 0.05, rot), _hex(c, R + 0.13, zc + 0.09, rot), _hex(c, R + 0.13, zc + 0.15, rot),
              _hex(c, R + 0.02, zc + 0.18, rot)], P)
    # cúpula de seis gomos, agulha facetada e bola
    zb, h = zc + 0.17, fecho - zc - 0.17
    m.coluna([_hex(c, R * 1.02 * math.cos(f), zb + h * math.sin(f), rot) for f in np.linspace(0, math.pi / 2 * 0.9, 8)], "guarita_cupula")
    m.coluna([_hex(c, r, fecho + z, rot) for r, z in ((0.19, -0.06), (0.19, 0.07), (0.15, 0.09), (0.18, 0.16), (0.15, 0.2), (0.055, 0.6), (0.09, 0.63),
                                                    (0.05, 0.66))], P)
    m.esfera((c[0], c[1], fecho + 0.76), 0.12, P, k=10)
    return fecho + 0.88


def arco_mata_caes(m):
    """Arco lançado sobre a fenda da arriba, entre os dois parapeitos SO (V04): paramento de alvenaria com um vão alto e
    estreito e, por cima, a fiada de cachorros do mata-cães a suster o parapeito saliente."""
    A, B = np.array([-66.9, -19.25]), np.array([-63.1, -20.55])
    u = unit(B - A)
    n = np.array([u[1], -u[0]])   # para o mar
    c = (A + B) / 2
    Q = Quadro(m, c, n)
    meia = float(np.linalg.norm(B - A)) / 2 + 0.7
    r, zn, z0 = 1.3, 10.6, -1.0
    Q.pano_vao(-meia, meia, z0, 13.3, -2.4, 0.15, "muralha", r, z0, zn)
    Q.arco_sz(0, r, r + 0.45, zn, 0.15, 0.24, "cunhal", k=11, aduelas=True)
    Q.bloco(-r - 0.1, r + 0.1, z0, zn + r + 0.1, -2.38, -2.2, "sombra")      # o fundo da fenda, às escuras
    nc = 9
    for k in range(nc):
        s = -meia + 0.25 + (2 * meia - 0.5) * k / (nc - 1)
        for z, sal in ((12.55, 0.32), (12.85, 0.5), (13.13, 0.72)):
            Q.bloco(s - 0.13, s + 0.13, z, z + (0.3 if z < 13 else 0.22), -0.1, 0.15 + sal, "cunhal")
    Q.bloco(-meia, meia, 13.35, 13.6, -2.4, 0.92, "cunhal")
    Q.bloco(-meia, meia, 13.6, 15.2, 0.3, 0.92, "merlao")
    Q.bloco(-meia, meia, 13.6, 13.7, -2.4, 0.3, "capa_merlao")
    Q.bloco(-meia, meia, 15.2, 15.28, 0.28, 0.94, "capa_merlao")
    MEDIDAS["arco_mata_caes"] = {"vao": 2 * r, "cachorros": nc}


def muros_de_dentro(m, mp, md):
    """Muros dos pátios: panos lisos com capa fina de pedra e, nos que têm quartéis por trás, as janelas e as portas abertas
    na face (mp recebe esses panos, md os caixilhos). Por trás, uma faixa de lajes remata o terrapleno contra o muro."""
    for w in T.MUROS_DENTRO:
        pts = [(*p[:2], p[2], p[3]) for p in w["pts"]]
        L = Linha(dict(w, pts=pts, alv=99.0, soleira=0.0))
        for s0, s1 in _troços_muro(w["nome"], L):
            ss = L.paragens(s0, s1, 2.5)
            vaos = T.VAOS_MUROS.get(w["nome"])
            zf = min(L.z(s, L.topo) for s in ss) - 1.2      # a face com vãos vai até aqui
            if vaos:
                quarteis(mp, md, w, L, s0, s1, vaos, zf)
            aneis, capa, faixa = [], [], []
            for s in ss:
                zt = L.z(s, L.topo)
                zp = pe_do_pano(L, s, 99.0)
                q = L.fora(s, -w["esp"] - 1.75)
                zi = float(cota_t(*q)) + 0.03
                if zi > float(cota_t(*L.fora(s, 1.0))) + 0.6:
                    faixa.append([(*L.fora(s, -w["esp"] + 0.05), min(zi, zt) - 0.5), (*L.fora(s, -w["esp"] + 0.05), min(zi, zt)), (*q, zi), (*q, zi - 0.5)])
                aneis.append([(*L.fora(s, 0), zf if vaos else zp), (*L.fora(s, 0), zt), (*L.fora(s, -w["esp"]), zt), (*L.fora(s, -w["esp"]), zf if vaos else zp)])
                capa.append([(*L.fora(s, 0.06), zt), (*L.fora(s, 0.06), zt + 0.13), (*L.fora(s, -w["esp"] - 0.04), zt + 0.13), (*L.fora(s, -w["esp"] - 0.04), zt)])
            for an, mat, sim in ((aneis, w["mat"], True), (capa, "capa_ponte", w["capa"]), (faixa, "erva_canteiro" if w["nome"] == "Muro_ala" else "lajes_adarve", len(faixa) > 1)):
                if not sim:
                    continue
                for a, b in zip(an[:-1], an[1:]):
                    for i in range(4):
                        j = (i + 1) % 4
                        m.face([a[i], a[j], b[j], b[i]], mat)
                m.face(an[0], mat)
                m.face(an[-1][::-1], mat)


def quarteis(mp, md, w, L, s0, s1, vaos, zf):
    """Face de um muro de pátio com as janelas de moldura chanfrada e as portas cinzentas dos quartéis."""
    F = FaceCurva(md, [p[:2] for p in w["pts"]])
    G = "cantaria_clara"
    vs = []
    for s, t in vaos:
        if not s0 < s < s1:     # o vão é do outro troço (o muro do adarve abre-se na saída da porta)
            continue
        z = float(np.median([cota_t(*F.p(s + a, 0, 1.6)[:2]) for a in (-0.6, 0.0, 0.6)]))
        larg = {"j": 1.15, "f": 0.4, "p": 1.15}[t]
        if t == "p":
            z0, z1 = z + 0.12, z + 2.55
            vs.append(janela(s, z0, z1, larg, "porta", folha="porta_cinza", prof=0.35, lado=G))
        else:
            z0, z1 = z + 1.1, z + 2.55
            vs.append(janela(s, z0, z1, larg, "grade", prof=0.35, grelha=(1, 2) if t == "j" else (0, 2), lado=G))
        for a, b, c, d in ((-larg / 2 - 0.24, -larg / 2, z0, z1), (larg / 2, larg / 2 + 0.24, z0, z1),
                           (-larg / 2 - 0.24, larg / 2 + 0.24, z1, z1 + 0.2), (-larg / 2 - 0.24, larg / 2 + 0.24, z0 - 0.2, z0)):
            Q_bloco(md, F, s + a, s + b, c, d, -0.1, 0.07, G)
    zp = min(pe_do_pano(L, s, 99.0) for s in L.paragens(s0, s1, 2.5))
    F.quebras = [q for q in F.quebras if all(abs(q - v["s"]) > v["w"] / 2 for v in vs)]
    fachada(mp, md, F, zp, zf, vs, w["mat"], s0=s0, s1=s1)


def _troços_muro(nome, L):
    """O muro do adarve abre no vão da passagem da porta (peça de ponte.py)."""
    if nome != "Muro_adarve":
        return [(0.0, L.L)]
    from .ponte import SAIDA_S, SAIDA_MEIA
    return [(0.0, SAIDA_S - SAIDA_MEIA), (SAIDA_S + SAIDA_MEIA, L.L)]


def construir():
    m, mc, mm = Malha(), Malha(), Malha()
    cont = {}
    for w in T.MURALHAS:
        L = Linha(w)
        pano(m, mc, L)
        cont[w["nome"]] = merloes(mm, L)
        cunhais(mc, L)
    arco_mata_caes(mc)
    md, mp, mq = Malha(), Malha(), Malha()
    muros_de_dentro(md, mp, mq)
    mp.objeto("Muros_quarteis", "muralhas", "Muralhas", uv=3.0, recalc=False)
    mq.objeto("Muros_quarteis_vaos", "muralhas", "Muralhas", uv=3.0)
    m.objeto("Muralhas_panos", "muralhas", "Muralhas", uv=4.0)
    mm.objeto("Muralhas_merloes", "muralhas", "Muralhas", uv=4.0)
    mc.objeto("Muralhas_cantarias", "muralhas", "Muralhas", uv=3.0)
    md.objeto("Muros_patios", "muralhas", "Muralhas", uv=3.0)
    topos = {}
    mg = Malha()
    for nome, c, azimute, fecho in T.GUARITAS:
        topos[nome] = [c[0], c[1], round(guarita(mg, c, azimute, fecho), 2)]
    mg.objeto("Guaritas", "guaritas", "Guaritas", uv=3.0)
    MEDIDAS["merloes"] = cont
    MEDIDAS["guaritas"] = topos
