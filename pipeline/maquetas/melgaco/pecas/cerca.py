"""Cerca do castelo de Melgaço: os dois panos em silharia, as três escadas em V metidas na espessura do muro, os dois
postigos, os matacães e o topo de terra e pedra. Medidas em dados/fotogrametria.json (a, b, e, g); a planta (raios por
azimute) é a do construir.py."""
import math

import numpy as np
import shapely

from .comum import MED, Malha, Quadro, QuadroCurvo, degrau, fbm3, unit
from .pedra import MATERIAIS, METROS, Tons, _triangular, aduelas, arco, fiadas, forro, fundo_juntas, pano
from .soltas import MATS_PEDRA, bloco, enterradas, laje, lasca, pedra_rasa, tufo

CENTRO = np.array([-0.56, -1.09])
TOPO = MED["e_topo_cerca"]
V = MED["b_escadas_em_V"]
BARB = MED["h_barbaca"]["passagem_cerca"]
# cor (sRGB do albedo), acertada na vitrina para M06 e M07
COR_DENTRO, COR_FORA = (0.86, 0.805, 0.745), (0.93, 0.89, 0.855)
TERRA, TERRA_ESCURA, MUSGO = np.array([0.665, 0.615, 0.555]), np.array([0.43, 0.395, 0.345]), np.array([0.40, 0.37, 0.24])
MIOLO = np.array([0.56, 0.52, 0.455])
CAMINHO = np.array([0.82, 0.745, 0.65])         # terra clara do carreiro do adarve (91, 36 e drone 14)
PROF_V = 0.90
Z_FUNDO = 183.6
SAI = lambda r: r.normal(0, 0.010)   # noqa: E731  (pedras desencontradas)
JUNTA = (0.25, 0.23, 0.205)


def az_de(p):
    d = np.asarray(p, float) - CENTRO
    return math.degrees(math.atan2(d[0], d[1])) % 360


def claro_ne(az):
    """1 no pano de fora a N e NE, 0 do pano E para lá: morre aos poucos entre 38 e 66 graus."""
    az = np.asarray(az, float)
    return degrau(az, 300, 330) + degrau(66 - az, 0, 28) * (az < 200)


class Traco:
    """Uma face da cerca: quadro curvo e a passagem de azimute para s. sentido +1: por dentro (azimute a crescer)."""

    def __init__(self, raio, p0, p1, sentido, semente):
        a0, a1 = az_de(p0), az_de(p1) + 360 if sentido > 0 else az_de(p1) - 360
        n = 361
        self.az = np.linspace(a0, a1, n)
        r = np.array([raio(a) for a in self.az])
        # as pontas vão ter às jambas medidas da passagem, sem canto
        for p, i0, sg in ((p0, 0, 1), (p1, n - 1, -1)):
            dif = np.linalg.norm(np.asarray(p) - CENTRO) - r[i0]
            k = np.arange(n) if sg > 0 else np.arange(n)[::-1]
            r = r + dif * np.exp(-(k / 5.0) ** 2)
        a = np.radians(self.az)
        self.q = QuadroCurvo(CENTRO + r[:, None] * np.stack([np.sin(a), np.cos(a)], 1), onda=0.035, semente=semente)
        self.sentido = sentido
        self.L = self.q.L

    def s(self, az):
        az = np.asarray(az, float)
        a0, a1 = sorted((self.az[0], self.az[-1]))
        a = np.where(az < a0, az + 360, az)
        a = np.where(a > a1, a - 360, a)
        i = np.argsort(self.az)
        return np.interp(a, self.az[i], self.q.s[i])

    def azs(self, s):
        return np.interp(s, self.q.s, self.az) % 360


class Topo:
    """Cotas do coroamento por azimute: bordo de dentro, meio e bordo de fora. Onde há degraus medidos a cota anda aos
    saltos de fiada; no resto segue o LiDAR, suave."""

    def __init__(self):
        P = np.array(TOPO["perfil"], float)
        az = P[:, 0]
        cols = P[:, [3, 4, 5]].copy()
        meio = cols[:, 1]
        for lado in (0, 2):                           # dentro dos V, e em pontos soltos, o bordo segue o meio
            mau = np.abs(cols[:, lado] - meio) > 0.30
            cols[mau, lado] = meio[mau]
        ok = ~((az > 183) & (az < 187.5))
        cols[az == 184] = cols[az == 182]
        self.az, self.c = az[ok], cols[ok]
        self.degraus = []
        for t in TOPO["trocos"]:
            if "cotas_por_az" in t and "suave" not in t["tipo"]:
                self.degraus.append((max(t["az"][0], t["cotas_por_az"][0][0]), t["az"][1], np.array(t["cotas_por_az"], float)))

    def __call__(self, az, col=0):
        az = float(az) % 360
        for a0, a1, c in self.degraus:
            if a0 <= az < a1:
                i = np.searchsorted(c[:, 0], az, side="right") - 1
                return float(c[max(i, 0), 1])
        z = float(np.interp(az, self.az, self.c[:, col], period=360))
        for a0, _, c in self.degraus:                 # antes do primeiro degrau o LiDAR já vem a subir: sem lomba
            if a0 - 6 <= az < a0:
                z = min(z, float(c[0, 1]))
        return z


class Cerca:
    def __init__(self, cota, rin, rout, mats, pai):
        self.cota, self.MATS, self.pai = cota, mats, pai
        self.d = Traco(rin, BARB["face_O"][0], BARB["face_E"][0], 1, 71)
        self.f = Traco(rout, BARB["face_E"][1], BARB["face_O"][1], -1, 72)
        self.topo = Topo()
        self.fora_pol = [shapely.Polygon(MED["f_pentagonal"]["planta_topo_fora"]), shapely.Polygon([p for p in MED["f_plataforma_NO"]["planta_topo_fora"].values()])
                         if isinstance(MED["f_plataforma_NO"]["planta_topo_fora"], dict) else shapely.Polygon(MED["f_plataforma_NO"]["planta_topo_fora"])]
        self.fora_pol = [p.convex_hull.buffer(-0.25) for p in self.fora_pol]
        self.encobre = [p.buffer(-0.45) for p in self.fora_pol]                      # com folga de meia pedra
        self.saltos = [a for _, _, c in self.topo.degraus for a in c[1:, 0]]         # azimutes dos degraus do topo
        self.vs = [self._v(k) for k in ("N", "NE", "SO")]
        self.zs_d = self._fiadas_dentro()
        self.zs_f = fiadas(Z_FUNDO, 197.4, 0.33, 0.44, 82)

    def planta(self):
        """O corpo do muro em planta, sem a passagem S."""
        return shapely.Polygon([*self.d.q.p, *self.f.q.p]).buffer(0)

    # ------------------------------------------------------------ escadas em V
    def _v(self, nome):
        v = V[nome]
        s0 = self.d.q.de_xy(v["pe"])
        lan = []
        for la in v["lancos"]:
            st = self.d.q.de_xy(la["topo"])
            lan.append({"s": st, "z": self.topo(self.d.azs(st), 1), "n": la["degraus"]})
        return {"nome": nome, "s0": s0, "z0": v["pe_cota"], "lancos": lan}

    def _fiadas_dentro(self):
        """Fiadas de 0,33 a 0,37 m: cada degrau dos V é uma fiada."""
        return fiadas(186.6, 197.4, 0.325, 0.365, 81)

    def degraus(self, v, la):
        """[(s de baixo, s de cima, cota)] de um lanço, com as cotas nas juntas do pano."""
        z1 = la["z"]
        zs = [z for z in self.zs_d if v["z0"] + 0.12 < z < z1 - 0.18] + [z1]
        n = len(zs)
        s0 = v["s0"] + math.copysign(0.28, la["s"] - v["s0"])
        S = np.linspace(s0, la["s"], n + 1)
        r = np.random.default_rng(int(abs(la["s"]) * 10))
        S[1:-1] += r.uniform(-0.05, 0.05, n - 1)
        return [(S[i], S[i + 1], zs[i]) for i in range(n)]

    def em_v(self, s, folga=0.0):
        for v in self.vs:
            a, b = sorted(la["s"] for la in v["lancos"])
            if a - folga < s < b + folga:
                return v
        return None

    def topo_dentro(self, s):
        v = self.em_v(s)
        if v:
            for la in v["lancos"]:
                for a, b, z in v.setdefault("deg", {}).setdefault(la["n"] * 1000 + round(la["s"]), self.degraus(v, la)):
                    if min(a, b) <= s <= max(a, b):
                        return z
            return v["z0"] + 0.02
        return self.topo(self.d.azs(s), 0)

    def tons(self, dentro):
        def pintar(P, c):
            az = np.degrees(np.arctan2(P[:, 0] - CENTRO[0], P[:, 1] - CENTRO[1])) % 360
            n = fbm3(P[:, 0], P[:, 1], P[:, 2], 2.2, 511)
            sul = (degrau(az, 125, 165) * degrau(255 - az, 0, 40))[:, None]
            quente = np.array([1.045, 1.0, 0.90]) if not dentro else np.array([1.03, 1.0, 0.95])
            c = c * (1 - sul) + c * quente * sul
            if not dentro:                              # a N, NE e E mais líquen branco: mais clara (65, drone 03 e 09)
                norte = (degrau(az, 300, 335) + degrau(118 - az, 0, 14) * (az < 200))[:, None]
                c = c * (1 + np.array([0.12, 0.15, 0.17]) * norte)
            if not dentro:                              # manchas grandes, escuras de humidade e claras de líquen (55 e drone 09)
                g1 = fbm3(P[:, 0], P[:, 1], P[:, 2] * 0.8, 4.2, 521, 4)
                g2 = fbm3(P[:, 0], P[:, 1], P[:, 2] * 0.5, 3.4, 531, 4)
                e = (0.35 + 0.65 * degrau(az, 45, 68)) * degrau(az, 8, 30) * degrau(140 - az, 0, 20)
                c = c * (1 - 0.46 * e * (1 - 0.50 * claro_ne(az)) * degrau(g1, 0.43, 0.62))[:, None]
                cl = (0.45 * e * degrau(g2, 0.52, 0.64) * (1 - degrau(g1, 0.43, 0.60)))[:, None]
                c = c * (1 - cl) + np.array([1.08, 1.05, 1.0]) * cl
            if not dentro:                              # pano N e NE: cinzento-claro de líquen (M06), a morrer aos poucos até ao pano E
                g = claro_ne(az)[:, None]
                claro = c.mean(1, keepdims=True) * (1 - 0.65) + c * 0.65
                c = c * (1 - g) + g * (claro * 0.62 + 0.46) * np.array([0.975, 0.99, 1.01])
            if not dentro:                              # junto à pentagonal, mais manchada e escura (55 e drone 09)
                pent = (degrau(az, 78, 96) * degrau(128 - az, 0, 10) * degrau(n, 0.42, 0.60))[:, None]
                c = c * (1 - 0.20 * pent)
            t = np.interp(az, self.topo.az, self.topo.c[:, 1], period=360)
            escorre = (degrau(P[:, 2] - t + 2.2 * n, 0.2, 1.4) * 0.16)[:, None]
            return c * (1 - escorre)
        T = Tons(COR_DENTRO if dentro else COR_FORA, desvio=0.065, mancha=0.16, escala=2.4, semente=61 if dentro else 67,
                    liquen=0.50 if dentro else 0.36, velho=0.34 if dentro else 0.16, pintar=pintar)
        if not dentro:                                  # a N e NE as pedras são de granito claro; para nascente vão rareando
            base = T.pedra

            def pedra(r, c3):
                k, mat = base(r, c3)
                g = float(claro_ne(az_de(c3[:2])))
                a, b = np.random.default_rng(int(abs(c3[0] * 7919 + c3[1] * 104729 + c3[2] * 1299709) * 10) % 2 ** 32).random(2)
                if a > g * 0.96:                         # umas quantas ficam como as do resto do pano
                    return k, mat
                return k * (1.0 if b > 0.15 else 0.80 + 0.6 * b), "granito_claro"
            T.pedra = pedra
        return T

    # ------------------------------------------------------------ panos
    def _chao(self, tr, azs_off):
        g = {}

        def base(s):
            k = round(s * 4)
            if k not in g:
                p, n = tr.q.base(np.array([k / 4]))
                g[k] = min(float(self.cota(*(p[0] + n[0] * o))) for o in (0.15, 0.4)) - azs_off
            return g[k]
        return base

    def buracos(self, r):
        """Buracos de andaime: 0,2 x 0,2 m, em duas ou três fiadas certas, a distâncias desiguais (30, 32 e 38)."""
        out = []
        for z_al, p0 in ((192.35, 0.8), (193.75, 0.85), (195.1, 0.6)):
            i = int(np.argmin(np.abs(self.zs_d - z_al)))
            s = r.uniform(1, 3)
            while s < self.d.L - 1:
                az = self.d.azs(s)
                j = i + int(r.choice([-1, 0, 0, 1]))
                z1 = self.zs_d[j]
                t = self.topo_dentro(s)
                b = self.chao_d(s)
                post = any(abs((az - a + 180) % 360 - 180) < 4 for a in (11.9, 300.4))
                if r.random() < p0 and b + 1.1 < z1 < t - 0.6 and not post and (self.em_v(s, 0.3) is None or z1 < t - 0.8):
                    w = r.uniform(0.16, 0.22)
                    if all(abs(s - v["s0"]) > 1.6 for v in self.vs):             # nada que pareça um postigo ao pé dos V
                        out.append(shapely.box(s - w / 2, z1 - 0.21, s + w / 2, z1))
                s += r.uniform(1.7, 4.2)
        return out

    def fazer(self):
        self.chao_d, self.chao_f = self._chao(self.d, 0.12), self._chao(self.f, 0.12)
        m = Malha(MATERIAIS)
        e = Malha(MATERIAIS + ["madeira_postigo"])
        Td, Tf = self.tons(True), self.tons(False)
        r = np.random.default_rng(900)
        # vãos
        pn, pp = MED["a_postigos"]
        self.sn = self.d.q.de_xy(pn["dentro"]["centro"])
        self.sp = self.d.q.de_xy(pp["dentro"]["centro"])
        self.sf = self.f.q.de_xy(pn["fora"]["centro"])
        v_n = arco(self.sn, pn["dentro"]["largura"], pn["dentro"]["soleira"], pn["dentro"]["fecho"])
        v_p = arco(self.sp, pp["dentro"]["largura"], pp["dentro"]["soleira"], pp["dentro"]["fecho"])
        v_f = arco(self.sf, pn["fora"]["largura"], pn["fora"]["soleira"], pn["fora"]["fecho"])
        ad_n = aduelas(m, self.d.q, r, Td, self.sn, pn["dentro"]["largura"], pn["dentro"]["fecho"], pn["dentro"]["aduelas_radial"], 7)
        ad_p = aduelas(m, self.d.q, r, Td, self.sp, pp["dentro"]["largura"], pp["dentro"]["fecho"], 0.34, 7)
        ad_f = aduelas(m, self.f.q, r, Tf, self.sf, pn["fora"]["largura"], pn["fora"]["fecho"], 0.34, 7)
        bur = self.buracos(r)
        for b in bur:
            forro(m, self.d.q, b, -0.004, -0.38, Td, escuro=(0.6, 0.25))
        furos_d = shapely.union_all([v_n, v_p, *bur])
        cheio_d = shapely.union_all([v_n.buffer(0.003), v_p.buffer(0.003), ad_n, ad_p, *bur])
        shapely.prepare(cheio_d)
        # pano de dentro: por baixo dos lanços o pano é cheio e acaba nos degraus
        bordas, pontas = {}, {}
        for v in self.vs:
            for la in v["lancos"]:
                for a, b, z in self.degraus(v, la):
                    bordas.setdefault(round(z, 3), []).extend([a, b])
                    pontas.setdefault(round(z, 3), []).append(a)
        self._pano_dentro(m, Td, cheio_d, bordas, pontas)
        td = self.topo_dentro
        fundo_juntas(m, self.d.q, 0, self.d.L, 0, 0, vaos=furos_d, passo=0.25, base=lambda s: self.chao_d(s) - 0.9,
                     topo=lambda s: min(td(max(s - 0.26, 0)), td(s), td(min(s + 0.26, self.d.L))) - 0.03, cor=JUNTA)
        # pano de fora
        dentro_de = lambda s: any(p.contains(shapely.Point(*self.f.q.base(np.array([s]))[0][0])) for p in self.encobre)   # noqa: E731
        esconde = {k: dentro_de(k / 4) for k in range(int(self.f.L * 4) + 2)}
        cheio_f = shapely.union_all([v_f.buffer(0.003), ad_f])
        topo_f = lambda s: self.topo(self.f.azs(s), 2)   # noqa: E731
        rf, mem = np.random.default_rng(902), {}
        for z0, z1 in zip(self.zs_f[:-1], self.zs_f[1:]):
            pano(m, self.f.q, rf, Tf, [z0, z1], 0, self.f.L, 0.38, 1.25, vaos=cheio_f, base=self.chao_f, topo=topo_f,
                 vivo=(True, True), saltar=lambda s, z: esconde[int(s * 4)], junta=0.014, aresta=0.018, calcos=0.035, saliencia=SAI,
                 hmin_topo=0.12, grampos=self._juntas_topo(self.f, z0, z1), mem=mem, malha=self._malha(self.f))
        fundo_juntas(m, self.f.q, 0, self.f.L, 0, 0, vaos=v_f, passo=0.25, base=lambda s: self.chao_f(s) - 0.9, cor=(0.36, 0.34, 0.315),
                     topo=lambda s: min(topo_f(max(s - 0.26, 0)), topo_f(s), topo_f(min(s + 0.26, self.f.L))) - 0.03)
        self._jambas(m, Td)
        self._degraus(e, Td)
        self._postigos(e, Td, Tf, v_n, v_f, v_p)
        self._coroa(m)
        self._matacaes(m, Tf)
        m.objeto("cerca", self.MATS, "cerca", self.pai)
        e.objeto("escadas_postigos", self.MATS, "escadas", self.pai)
        return {"buracos_andaime": len(bur), "degraus": {f"{v['nome']}{i}": len(self.degraus(v, la)) for v in self.vs for i, la in enumerate(v["lancos"])}}

    def _malha(self, tr):
        """Passo da cara das pedras: direita no geral; em curva apertada parte-se, para não passar para trás das juntas."""
        S = np.arange(0, tr.L + 0.25, 0.25)
        n = tr.q.base(S)[1]
        volta = [math.acos(float(np.clip(n[max(i - 2, 0)] @ n[min(i + 2, len(S) - 1)], -1, 1))) for i in range(len(S))]
        return lambda s, z: 0.28 if volta[min(int(round(s / 0.25)), len(S) - 1)] > 0.09 else None

    def _juntas_topo(self, tr, z0, z1):
        """Nas fiadas que acabam num degrau do topo do muro, a junta certa nesse degrau."""
        out = []
        for a in self.saltos:
            baixo, cima = sorted((self.topo(a - 0.1, 1), self.topo(a + 0.1, 1)))
            if z1 > baixo - 0.12 and z0 < cima + 0.12:
                out.append(float(tr.s(a)))
        return sorted(out)

    def _pano_dentro(self, m, T, cheio, bordas, pontas):
        """Fiada a fiada: na que faz um degrau, há junta certa no fim dele."""
        r = np.random.default_rng(901)
        zs, mem = self.zs_d, {}
        for i in range(len(zs) - 1):
            g = bordas.get(round(zs[i + 1], 3), []) + bordas.get(round(zs[i], 3), [])
            # os topos dos lanços param a meio de uma fiada: juntas também aí
            for v in self.vs:
                g += [la["s"] for la in v["lancos"] if zs[i] < la["z"] <= zs[i + 1] + 0.3]
            g += self._juntas_topo(self.d, zs[i], zs[i + 1])
            pano(m, self.d.q, r, T, zs[i:i + 2], 0, self.d.L, 0.45, 1.05, vaos=cheio, base=self.chao_d, topo=self.topo_dentro,
                 vivo=(True, True), junta=0.014, aresta=0.018, calcos=0.025, saliencia=SAI, hmin_topo=0.12, grampos=sorted(set(g)), mem=mem, malha=self._malha(self.d),
                 pontas=pontas.get(round(zs[i + 1], 3), []))

    def _jambas(self, m, T):
        """As duas pontas da cerca na passagem S: os panos de silharia entre a face de dentro e a de fora (13 e 26)."""
        for a, b, az, sem in ((self.f.q.p[-1], self.d.q.p[0], 189, 905), (self.d.q.p[-1], self.f.q.p[0], 181, 906)):
            q = Quadro(a, b, 0.0, sem)
            z = max(self.topo(az, 0), self.topo(az, 2))
            pontas = (self.topo(az, 2), self.topo(az, 0)) if sem == 905 else (self.topo(az, 0), self.topo(az, 2))
            tp = lambda s, L=q.L, pontas=pontas: float(np.interp(s, [0, L], pontas))   # noqa: E731
            ch = float(min(self.cota(*a), self.cota(*b)))
            pano(m, q, np.random.default_rng(sem), T, fiadas(186.4, z, 0.33, 0.45, sem), 0, q.L, 0.5, 1.1, vivo=(True, True), aresta=0.012,
                 base=lambda s: ch - 0.3, topo=tp)   # noqa: B023
            fundo_juntas(m, q, 0, q.L, ch - 1.0, z, topo=lambda s: tp(s) - 0.03, cor=JUNTA)   # noqa: B023

    def _degraus(self, m, T):
        """Cobertores, espelhos e o pano recuado 0,9 m por cima deles."""
        q = self.d.q
        r = np.random.default_rng(907)
        for v in self.vs:
            sa, sb = sorted(la["s"] for la in v["lancos"])
            S = np.linspace(sa, sb, max(8, int((sb - sa) / 0.5)))
            p, n = q.base(S)
            q2 = QuadroCurvo(p - n * PROF_V, onda=q.onda, semente=q.semente)
            f = lambda s: sa + (sb - sa) * s / q2.L                      # noqa: E731, B023
            pano(m, q2, np.random.default_rng(int(sa * 7)), T, self.zs_d, 0, q2.L, 0.45, 1.05, base=lambda s: min(self.topo_dentro(f(min(max(s + e, 0), q2.L))) for e in (-0.55, -0.28, 0, 0.28, 0.55)) - 0.1,   # noqa: B023
                 topo=lambda s: self.topo(self.d.azs(f(s)), 1), junta=0.014, aresta=0.018, calcos=0.025, saliencia=SAI, hmin_topo=0.12)   # noqa: B023
            fundo_juntas(m, q2, 0, q2.L, 0, 0, passo=0.3, base=lambda s: v["z0"] - 0.6, topo=lambda s: self.topo(self.d.azs(f(s)), 1) - 0.03, cor=JUNTA)   # noqa: B023
            for la in v["lancos"]:
                deg = self.degraus(v, la)
                sg = math.copysign(1, la["s"] - v["s0"])
                for i, (a, b, z) in enumerate(deg):
                    P0 = q.pos(np.array([(a + b) / 2]), np.array([z]), np.array([-0.4]))[0]
                    k, mt = T.pedra(r, P0)
                    gasto = r.uniform(0.0, 0.03)
                    # cobertor em duas pedras, com o bordo gasto
                    b2 = b + sg * 0.03
                    A = q.pos(np.array([a, b2, b2, a]), np.array([z - gasto, z, z, z - gasto * 0.4]), np.array([0.002, 0.002, -PROF_V - 0.05, -PROF_V - 0.05]))
                    uv = np.array([[a, 0], [b, 0], [b, 0.9], [a, 0.9]]) / METROS
                    m.juntar(A, (0, 0, 1), uv, T.cor(A, k) * np.array([1, 0.97, 0.80, 0.80])[:, None], [(0, 1, 2, 3)], mt)
                    # espelho do degrau seguinte
                    if i + 1 < len(deg):
                        z2 = deg[i + 1][2]
                        k, mt = T.pedra(r, P0 + [0, 0, 0.2])
                        A = q.pos(np.full(4, b), np.array([z - 0.03, z - 0.03, z2 - 0.005, z2 - 0.005]), np.array([0.0, -PROF_V - 0.05, -PROF_V - 0.05, 0.0]))
                        t = q.tan(np.array([b]))[0] * -sg
                        uv = np.array([[0, z], [0.9, z], [0.9, z2], [0, z2]]) / METROS
                        m.juntar(A, t, uv, T.cor(A, k) * 0.86, [(0, 1, 2, 3)], mt)
            # soleira entre os dois lanços
            a, b = v["s0"] - 0.30, v["s0"] + 0.30
            A = q.pos(np.array([a, b, b, a]), np.full(4, v["z0"] + 0.02), np.array([0.05, 0.05, -PROF_V, -PROF_V]))
            m.juntar(A, (0, 0, 1), A[:, :2] / METROS, T.cor(A, 0.85), [(0, 1, 2, 3)], "granito_velho")
            for la in v["lancos"]:
                a, _, z = self.degraus(v, la)[0]
                A = q.pos(np.full(4, a), np.array([v["z0"] - 0.3, v["z0"] - 0.3, z, z]), np.array([0.0, -PROF_V, -PROF_V, 0.0]))
                m.juntar(A, q.tan(np.array([a]))[0] * -math.copysign(1, la["s"] - v["s0"]), np.array([[0, 0], [0.9, 0], [0.9, 0.4], [0, 0.4]]) / METROS,
                         T.cor(A, 0.86), [(0, 1, 2, 3)], "granito")

    def _postigos(self, m, Td, Tf, v_n, v_f, v_p):
        qd, qf = self.d.q, self.f.q
        cn = np.array(v_n.exterior.coords)[:-1]
        cf = np.array(v_f.exterior.coords)[:-1]
        cf = np.column_stack([2 * self.sf - cf[:, 0], cf[:, 1]])          # visto do outro lado
        A = qd.pos(cn[:, 0], cn[:, 1], np.zeros(len(cn)))
        B = qf.pos(cf[:, 0], cf[:, 1], np.zeros(len(cf)))
        eixo = unit(B.mean(0) - A.mean(0))
        N, F = [], 8
        n = len(cn)
        meio = (A.mean(0) + B.mean(0)) / 2
        L = np.linspace(0, 1, F + 1)
        for i in range(n):
            j = (i + 1) % n
            for k in range(F):
                P = np.array([A[i] + (B[i] - A[i]) * L[k], A[j] + (B[j] - A[j]) * L[k], A[j] + (B[j] - A[j]) * L[k + 1], A[i] + (B[i] - A[i]) * L[k + 1]])
                nn = unit(np.cross(P[1] - P[0], P[3] - P[0]))
                c = P.mean(0) - meio
                c = c - eixo * (c @ eixo)
                nn = -nn if nn @ c > 0 else nn
                esc = np.interp([L[k], L[k], L[k + 1], L[k + 1]], [0, 0.12, 0.35, 0.85, 1], [0.62, 0.36, 0.15, 0.15, 0.55])
                p2 = cn[i] if abs(cn[i][0] - cn[j][0]) < 1e-6 else cn[i]
                h = float(np.hypot(*(cn[j] - cn[i])))
                uv = np.array([[L[k] * 3, p2[1] + p2[0]], [L[k] * 3, p2[1] + p2[0] + h], [L[k + 1] * 3, p2[1] + p2[0] + h], [L[k + 1] * 3, p2[1] + p2[0]]]) / METROS
                m.juntar(P, nn, uv, Td.cor(P, 0.82) * esc[:, None], [(0, 1, 2, 3)], "granito_velho" if (k + i) % 3 else "granito")
        _ = N
        # soleira de laje rente ao chão e piso da passagem à sombra: do alto da torre o vão lê-se escuro até ao chão (32, V07)
        D0, D1 = A[0], A[1]                                               # os dois pés das jambas por dentro
        E0, E1 = B[0], B[1]
        T = [-0.10, 0.10, 0.11, 0.3, 0.55, 0.8, 1.0]
        sobe = np.interp(T, [0, 1], [0.11, 0.05])
        esc = [0.95, 0.80, 0.30, 0.13, 0.12, 0.16, 0.50]
        for k in range(len(T) - 1):
            P = np.array([D0 + (E0 - D0) * T[k], D1 + (E1 - D1) * T[k], D1 + (E1 - D1) * T[k + 1], D0 + (E0 - D0) * T[k + 1]])
            P[:, 2] += [sobe[k], sobe[k], sobe[k + 1], sobe[k + 1]]
            c = Td.cor(P, 0.95) * np.array([esc[k], esc[k], esc[k + 1], esc[k + 1]])[:, None]
            m.juntar(P, (0, 0, 1), P[:, :2] / METROS, c, [(0, 1, 2, 3)], "granito")
            if k == 0:                                                   # testa da laje, do lado do pátio
                X = np.array([P[0] - [0, 0, 0.25], P[1] - [0, 0, 0.25], P[1], P[0]])
                m.juntar(X, -eixo, np.array([[0, 0], [1.3, 0], [1.3, 0.25], [0, 0.25]]) / METROS, c[0] * 0.8, [(0, 1, 2, 3)], "granito")
        # folha de madeira aberta, encostada à parede da passagem, junto à face de fora (32: vermelha-acastanhada)
        i0, i1 = 1, 2                                                      # jamba do lado direito de quem sai
        a = A[i0] + (B[i0] - A[i0]) * 0.60
        b = A[i0] + (B[i0] - A[i0]) * 0.93
        lado = unit(np.cross(eixo, [0, 0, 1.0]))
        lado = lado if (meio - a) @ lado > 0 else -lado
        alto = 1.15
        P = np.array([a, b, b + [0, 0, alto], a + [0, 0, alto]]) + lado * 0.07 + [0, 0, 0.03]
        m.juntar(P, lado, np.array([[0, 0], [1, 0], [1, 1], [0, 1]]), (0.45, 0.42, 0.42), [(0, 1, 2, 3)], "madeira_postigo")
        P2 = P - lado * 0.05
        m.juntar(P2, -lado, np.array([[0, 0], [1, 0], [1, 1], [0, 1]]), (0.45, 0.42, 0.42), [(0, 1, 2, 3)], "madeira_postigo")
        m.juntar(np.array([P[0], P2[0], P2[3], P[3]]), -eixo, np.zeros((4, 2)), (0.4, 0.4, 0.4), [(0, 1, 2, 3)], "madeira_postigo")
        _ = i1
        # o de poente: aberto, com o fundo escuro recuado (a saída por fora não tem prova)
        forro(m, qd, v_p, 0.0, -1.7, Td, escuro=(0.85, 0.22))

    # ------------------------------------------------------------ coroamento
    def _coroa(self, m):
        """Topo por troços: terra batida ao meio, lajes desiguais nos dois bordos, pedra solta nas ruínas a S e SO."""
        r = np.random.default_rng(930)
        d, f = self.d, self.f
        # estações (azimutes) com os saltos dos degraus duplicados
        saltos = self.saltos
        A0, A1 = d.az[0], d.az[-1]
        az = np.arange(A0, A1, 0.55)
        ex = [((a - A0) % 360) + A0 for a in saltos]
        az = np.array(sorted({*[a for a in az if not ex or np.abs(np.array(ex) - a).min() > 0.12], *[a - 0.03 for a in ex], *[a + 0.03 for a in ex], A0, A1}))
        U = np.array([0, 0.09, 0.19, 0.28, 0.36, 0.43, 0.5, 0.57, 0.64, 0.72, 0.81, 0.91, 1.0])
        self._sec = {}
        Pts, Cor = [], []
        for a in az:
            si, so = float(d.s(a % 360)), float(f.s(a % 360))
            if a == A0:
                si, so = 0.0, f.L
            if a == A1:
                si, so = d.L, 0.0
            p, _ = d.q.base(np.array([si]))
            o, _ = f.q.base(np.array([so]))
            v = self.em_v(si)
            p, o = p[0], o[0]
            if v:
                p = p + unit(o - p) * (PROF_V + 0.02)
            zi, zm, zo = (self.topo(a, c) for c in range(3))
            if 121 < a % 360 < 325:                                         # à beira dos degraus a terra mergulha por baixo das pedras
                zi, zm, zo = (min(z_, self.topo(a - 0.6, c), self.topo(a + 0.6, c)) for c, z_ in enumerate((zi, zm, zo)))
            if a % 360 > 357 or a % 360 < 2.2:                             # mancha de terra rebaixada
                zm -= 0.12
            X = p + (o - p) * U[:, None]
            z = np.interp(U, [0, 0.5, 1], [zi, zm, zo])
            n = fbm3(X[:, 0], X[:, 1], 0.0, 0.7, 940) - 0.5
            borda = np.minimum(U, 1 - U)
            z = z + n * (0.16 if 15 < a % 360 < 121 else 0.07) * degrau(borda, 0, 0.2) - 0.015
            Pts.append(np.column_stack([X, z]))
            t = degrau(borda + 0.35 * n, 0.12, 0.34)[:, None]
            claro = float(degrau(a % 360, 199, 207)) if a % 360 > 180 else 1 - float(degrau(a % 360, 13, 21))
            if claro > 0:                                                  # a poente e a norte a terra clara é só o carreiro
                esp = float(np.linalg.norm(o - p))
                eixo, meia = self._carreiro(((a - 180) % 360 + 180) * self.ML, esp)
                t = t * (1 - claro) + claro * (1 - degrau(np.abs(U * esp - eixo) + 0.2 * n, meia * 0.85, meia * 0.85 + 0.30))[:, None]
            g = fbm3(X[:, 0], X[:, 1], 3.0, 1.6, 950)[:, None]
            seca = np.array([0.61, 0.57, 0.47])                            # erva seca nos bordos (90)
            lado = MUSGO * 0.45 + TERRA_ESCURA * 0.55 if not 15 < a % 360 < 103 else seca * 0.7 + TERRA_ESCURA * 0.3
            if 121 < a % 360 < 325:                                         # miolo: terra cinzento-castanha entre as pedras
                lado = MIOLO
            terra = TERRA * (1 - claro) + CAMINHO * claro
            if 121 < a % 360 < 199:
                terra = MIOLO * 1.08
            Cor.append((lado * (1 - t) + terra * t) * (0.88 + 0.24 * g))
        Pts, Cor = np.array(Pts), np.array(Cor)
        # textura desenrolada pelo comprimento verdadeiro, com a cota: os desníveis não esticam
        ao_longo = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Pts[:, 6], axis=0), axis=1))])
        traves = np.column_stack([np.zeros(len(az)), np.cumsum(np.linalg.norm(np.diff(Pts, axis=1), axis=2), axis=1)])
        V_uv = np.dstack([np.repeat(ao_longo[:, None], len(U), 1), traves]) / METROS
        M, K = len(az), len(U)
        gi = np.gradient(Pts, axis=0)
        gj = np.gradient(Pts, axis=1)
        N = np.cross(gi, gj)
        N = unit(np.where(N[..., 2:] < 0, -N, N))
        F = [(i * K + j, i * K + j + 1, (i + 1) * K + j + 1, (i + 1) * K + j) for i in range(M - 1) for j in range(K - 1)]
        m.juntar(Pts.reshape(-1, 3), N.reshape(-1, 3), V_uv.reshape(-1, 2), Cor.reshape(-1, 3) / 0.78, F, "terra_topo")
        self._margens(m)
        self._pedra_s(m, saltos)
        self._soltas(m, r, saltos)

    @staticmethod
    def em_rocha(a):
        return a > 325 or a < 14

    # ---- o topo desenrolado: (l, v), l ao longo do muro (0,45 m por grau) e v em metros do bordo de dentro para fora
    ML = 0.45

    def _planta_topo(self, l, v):
        """Planta de (l, v) e fração da espessura; v conta do bordo de dentro (ou do pano recuado dos V)."""
        a = l / self.ML
        k = round(a * 20)
        if k not in self._sec:
            az = (k / 20) % 360
            si, so = float(self.d.s(az)), float(self.f.s(az))
            p, o = self.d.q.base(np.array([si]))[0][0], self.f.q.base(np.array([so]))[0][0]
            e = unit(o - p)
            if self.em_v(si):
                p = p + e * (PROF_V + 0.02)
            self._sec[k] = (p, e, float(np.linalg.norm(o - p)))
        p, e, esp = self._sec[k]
        return p + e * v, v / esp

    def _leva(self, Q):
        return np.array([self._planta_topo(*q)[0] for q in Q])

    def _cota_topo(self, l, v):
        a = l / self.ML
        return float(np.interp(self._planta_topo(l, v)[1], [0, 0.5, 1], [self.topo(a, c) for c in range(3)]))

    def _faixa(self, a0, a1, borda=0.02):
        """Polígono (l, v) do topo entre dois azimutes, de bordo a bordo."""
        A = np.linspace(a0, a1, max(2, int((a1 - a0) / 0.4) + 1))
        self._planta_topo(A[0] * self.ML, 0)
        esp = [1 / max(self._planta_topo(a * self.ML, 1.0)[1], 1e-6) for a in A]
        return shapely.Polygon([*[(a * self.ML, borda) for a in A], *[(a * self.ML, w - borda) for a, w in zip(A[::-1], esp[::-1])]]).buffer(0)

    def _carreiro(self, l, esp):
        """Eixo (a contar do bordo de dentro) e meia largura do carreiro de terra do adarve: 0,8 a 1,0 m, a serpentear."""
        if not hasattr(self, "_eixo"):
            L = np.arange(180, 541, 0.5) * self.ML
            e = np.array([1 / max(self._planta_topo(x, 1.0)[1], 1e-6) for x in L])
            k = np.exp(-0.5 * (np.arange(-20, 21) / 7.0) ** 2)
            e = np.convolve(np.pad(e, 20, mode="edge"), k / k.sum(), "valid")     # nos V o muro estreita: o carreiro desvia-se sem canto
            self._eixo = (L, 0.5 * e + 0.28 * (fbm3(L, 0.0, 0.0, 2.6, 936, 2) - 0.5))
        fora = float(np.interp(l, *self._eixo))
        return esp - fora, 0.40 + 0.18 * (float(fbm3(l, 5.0, 0.0, 1.1, 937, 2)) - 0.5)

    def _margens(self, m):
        """Troço N do adarve (90 e 91): rocha rasa e fendida nos dois lados, em lajes encostadas umas às outras, com musgo
        miúdo (na textura), e entre elas um carreiro estreito e irregular com lajes rentes à terra."""
        r = np.random.default_rng(935)
        A = np.linspace(325.0, 374.0, 226)
        J = 25
        L, W = np.zeros((len(A), J)), np.zeros((len(A), J))
        X, Z, fora = np.zeros((len(A), J, 2)), np.zeros((len(A), J)), np.zeros((len(A), J))
        for i, a in enumerate(A):
            esp = 1 / max(self._planta_topo(a * self.ML, 1.0)[1], 1e-6)
            u = np.linspace(0, 1, J)
            u[1:-1] += r.uniform(-0.3, 0.3, J - 2) / J
            L[i] = a * self.ML + np.concatenate([[0], r.uniform(-0.03, 0.03, J - 2), [0]]) * (0 < i < len(A) - 1)
            W[i] = np.clip(u, 0.004, 0.996) * esp
            eixo, meia = self._carreiro(a * self.ML, esp)
            fora[i] = np.abs(W[i] - eixo) - meia
            for j in range(J):
                X[i, j] = self._planta_topo(L[i, j], W[i, j])[0]
                Z[i, j] = self._cota_topo(L[i, j], W[i, j])
        l, w = L.ravel(), W.ravel()
        n1, n2 = (fbm3(l, w, k, 0.45, 937, 3) - 0.5 for k in (1.0, 5.0))
        Q = np.column_stack([l * 0.55 + 0.22 * n1, w + 0.30 * n2])           # lajes mais compridas ao longo do muro
        K = np.array([(x, y) for x in np.arange(Q[:, 0].min(), Q[:, 0].max() + 0.4, 0.40) for y in np.arange(0, w.max() + 0.4, 0.42)])
        K = K + r.uniform(-0.19, 0.19, K.shape)
        D = np.linalg.norm(Q[:, None] - K[None], axis=2)
        dono = D.argmin(1)
        D.sort(axis=1)
        racha = 1 - degrau(D[:, 1] - D[:, 0], 0.0, 0.055)
        inc = r.normal(0, 0.018, (len(K), 2))
        cel = r.uniform(0.045, 0.085, len(K))[dono] + ((Q - K[dono]) * inc[dono]).sum(1)
        rugas = 0.035 * (fbm3(l, w, 2.0, 0.28, 938, 3) - 0.5)
        ha = degrau(fora.ravel() + 0.60 * n1 + 0.02, 0.0, 0.08)                   # há rocha: 1 fora do carreiro
        rente = (r.random(len(K)) < 0.45)[dono] * (1 - degrau(racha, 0.0, 0.3))
        h = ha * (cel + rugas - 0.045 * racha) + (1 - ha) * (rente * (0.034 + 0.6 * rugas) - 0.05 * (1 - rente))
        V = np.column_stack([X.reshape(-1, 2), Z.ravel() + h])
        g = V.reshape(len(A), J, 3)
        tom = r.uniform(0.80, 1.08, len(K))[dono] * (1 - 0.42 * racha) * (0.86 + 0.5 * (fbm3(l, w, 9.0, 0.9, 939) - 0.22))
        tom = tom * (1 + 0.22 * (1 - ha))
        cor = np.outer(tom, [0.98, 0.93, 0.85])                              # mais castanha e escura do que a terra do meio (91)
        uv = np.column_stack([l, w]) / 2.0                                   # quase em metros de verdade: o topo é quase plano
        N = np.cross(np.gradient(g, axis=0), np.gradient(g, axis=1))
        N = unit(np.where(N[..., 2:] < 0, -N, N)).reshape(-1, 3)
        ix = np.arange(len(A) * J).reshape(len(A), J)
        F = [(ix[i, j], ix[i, j + 1], ix[i + 1, j + 1], ix[i + 1, j]) for i in range(len(A) - 1) for j in range(J - 1)
             if h[[ix[i, j], ix[i, j + 1], ix[i + 1, j + 1], ix[i + 1, j]]].max() > -0.03 and np.linalg.norm(X[i, 0] - X[i + 1, 0]) < 0.5]
        m.juntar(V, N, uv, cor, F, "rocha_adarve")
        # testas até à pedra dos panos, nos dois bordos e nas pontas do troço
        for linha, ref in ((ix[:, 0], ix[:, 3]), (ix[:, -1], ix[:, -4]), (ix[0], ix[3]), (ix[-1], ix[-4])):
            P = V[linha]
            B = np.column_stack([P[:, :2], Z.ravel()[linha] - 0.08])
            t = unit(np.gradient(P[:, :2], axis=0))
            n = np.column_stack([t[:, 1], -t[:, 0], np.zeros(len(t))])
            s_ = np.sign(((P[:, :2] - V[ref][:, :2]) * n[:, :2]).sum(1))[:, None]
            c = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))])
            k = len(P)
            m.juntar(np.vstack([B, P]), np.tile(n * s_, (2, 1)), np.column_stack([np.tile(c, 2), np.concatenate([B[:, 2], P[:, 2]])]) / 2.0,
                     np.vstack([cor[linha] * 0.6, cor[linha] * 0.9]), [(i, i + 1, k + i + 1, k + i) for i in range(k - 1) if np.linalg.norm(P[i, :2] - P[i + 1, :2]) < 0.5], "rocha_adarve")

    def _pedra_s(self, m, saltos):
        """Topo em ruína a S, SO e O: pedra angulosa e densa, encaixada e meio enterrada, quase sem terra (V10, drone 14)."""
        r = np.random.default_rng(936)

        luz = [1.0]                                                    # a poente o topo é mais claro (V02)

        def cor(r_):
            c = np.array([0.625, 0.595, 0.55]) / 0.78 * r_.uniform(0.80, 1.12) * luz[0]
            if r_.random() < 0.22:
                f = r_.uniform(0.25, 0.55)
                c = c * (1 - f) + np.array([0.37, 0.345, 0.27]) / 0.78 * f
            return c

        def fica(l, v):
            return not any(pl.buffer(-0.1).contains(shapely.Point(*self._planta_topo(l, v)[0])) for pl in self.fora_pol)

        bocas = [float(self.d.azs(la["s"])) for v in self.vs for la in v["lancos"]]      # nenhuma pedra passa por cima da boca de um V
        quebras = sorted([*saltos, *bocas])
        for a0, a1, terra, alt in ((121, 163, 0.36, (0.02, 0.10)), (163, 176, 0.36, (0.02, 0.10)), (194, 203, 0.36, (0.02, 0.10)), (203, 285, 0.38, (0.02, 0.10)), (285, 325, 0.62, (0.01, 0.07))):
            luz[0] = 0.92 if a0 < 180 else 1.03 if a0 < 250 else 1.10
            lim = [a0, *[x for x in quebras if a0 + 0.2 < x < a1 - 0.2], a1]
            for b0, b1 in zip(lim[:-1], lim[1:]):
                salto = lambda x: x not in (a0, a1) and abs(self.topo(x + 0.1, 1) - self.topo(x - 0.1, 1)) >= 0.12   # noqa: E731, B023
                b0, b1 = b0 + (0.45 if salto(b0) else 0.02) / self.ML, b1 - (0.45 if salto(b1) else 0.02) / self.ML   # os degraus: _soltas
                if b1 - b0 < 0.4:
                    continue
                self._bordos_rasos(m, r, b0, b1, cor, fica)
                faixa = self._faixa(b0, b1, 0.50)
                if a0 >= 203:
                    X = np.arange(b0, b1 + 0.5, 0.5)
                    esp = [1 / max(self._planta_topo(x * self.ML, 1.0)[1], 1e-6) for x in X]
                    E = [self._carreiro(x * self.ML, e) for x, e in zip(X, esp)]
                    faixa = faixa.difference(shapely.Polygon([*[(x * self.ML, c - w) for x, (c, w) in zip(X, E)], *[(x * self.ML, c + w) for x, (c, w) in zip(X[::-1], E[::-1])]]).buffer(0))
                enterradas(m, r, faixa, self._cota_topo, cor, alt=alt, terra=terra, leva=self._leva, fica=fica)
        # as duas pontas junto à passagem, onde o corte do muro não segue o azimute: em planta
        luz[0] = 0.92
        face_d, face_f = shapely.LineString(self.d.q.p), shapely.LineString(self.f.q.p)
        for a0, a1 in ((176, 185), (185, 194)):
            g = np.radians([a0, a1])
            setor = shapely.Polygon([CENTRO, *(CENTRO + 60 * np.column_stack([np.sin(g), np.cos(g)]))])

            def z(x, y, lado=(180.9 if a1 == 185 else 189.1), alto=a1 == 185):
                a, pt = (min if alto else max)(az_de((x, y)), lado), shapely.Point(x, y)
                u, v = face_d.distance(pt), face_f.distance(pt)
                return float(np.interp(u / max(u + v, 1e-6), [0, 0.5, 1], [self.topo(a, c) for c in range(3)]))
            enterradas(m, r, self.planta().buffer(-0.02).intersection(setor), z, cor, alt=(-0.02, 0.05), terra=0.36, tam=0.44, fundo=0.8)

    def _bordos_rasos(self, m, r, a0, a1, cor, fica):
        """Os dois bordos do topo: pedras rasas de 0,5 a 0,7 m, umas a seguir às outras, de largura e altura desiguais."""
        for lado in (0, 1):
            l, fim = a0 * self.ML, a1 * self.ML
            while l < fim - 0.2:
                c = r.uniform(0.45, 0.75)
                c = fim - l if fim - l - c < 0.3 else c
                esp = 1 / max(self._planta_topo(l + c / 2, 1.0)[1], 1e-6)
                w = r.uniform(0.26, 0.80) + r.uniform(-0.05, 0.05, 2)
                Q = np.array([[l + 0.006, 0.015], [l + c - 0.006, 0.015], [l + c - r.uniform(0.006, 0.07), w[0]], [l + c * r.uniform(0.35, 0.65), w.max() + r.uniform(0, 0.06)], [l + r.uniform(0.006, 0.07), w[1]]])
                if lado:
                    Q[:, 1] = esp - Q[:, 1]
                l += c
                if r.random() < 0.14 or not fica(*Q.mean(0)):
                    continue
                pedra_rasa(m, r, Q, self._cota_topo, r.uniform(0.02, 0.06) + (r.random() < 0.18) * 0.05, cor(r), r.normal(0, 0.02, 2), self._leva)

    def _soltas(self, m, r, saltos):
        d, f = self.d, self.f
        CP = np.array([0.66, 0.625, 0.58]) / 0.78

        def cor(a):
            x = r.random()
            musgo = 0.60 if (a > 200 or a < 20) else 0.15
            if x < musgo:
                f_ = r.uniform(0.35, 0.8)
                return CP * 0.85 * (1 - f_) + MUSGO / 0.78 * f_
            return CP * r.uniform(0.86, 1.12) * np.array([1.0, r.uniform(0.96, 1.0), r.uniform(0.90, 1.0)])

        def zona(a):
            """Pano E (15 a 121 graus): lajes no bordo de dentro e de fora, tamanhos, altura, soltas por m2."""
            return dict(cd=(0.45, 0.95), pd=(0.32, 0.5), hd=(0.01, 0.05), cf=(0.5, 1.0), pf=(0.35, 0.6), hf=(0.02, 0.08), solta=0.35, falta=0.12)

        def fora_pol(p):
            return any(pl.buffer(-0.1).contains(shapely.Point(*p)) for pl in self.fora_pol)

        # bordos: lajes a seguir umas às outras, viradas ao longo do muro
        for tr, lado in ((d, "d"), (f, "f")):
            s = 0.25
            quebras = sorted(float(tr.s(x)) for x in saltos)
            while s < tr.L - 0.3:
                a = float(tr.azs(s))
                if self.em_rocha(a) or 121 <= a < 325:                     # _margens e _pedra_s
                    s += 0.3
                    continue
                zn = zona(a)
                c = r.uniform(*zn["c" + lado])
                w = r.uniform(*zn["p" + lado])
                k = next((x for x in quebras if s < x < s + c), None)       # nenhuma laje passa por cima de um degrau
                if k is not None and k - s < 0.28:
                    s = k
                    continue
                c = c if k is None else k - s
                sc = s + c / 2
                s += c + r.uniform(0.0, 0.06)
                if r.random() < zn["falta"] or sc > tr.L - 0.2:
                    continue
                a = float(tr.azs(sc))
                p, n = tr.q.base(np.array([sc]))
                rec = w / 2 + r.uniform(0.0, 0.05)
                if lado == "d" and self.em_v(sc):
                    rec += PROF_V
                q = p[0] - n[0] * rec
                if lado == "f" and fora_pol(p[0]):
                    continue
                z = self.topo(a, 0 if lado == "d" else 2)
                h = r.uniform(*zn["h" + lado])
                if 233 <= a <= 278 and lado == "f":
                    h += 0.05
                tg = np.array([-n[0][1], n[0][0]])
                laje(m, r, [*q, z], tg, c * 0.52, w * 0.52, h, cor(a), quadrada=0.95, baixo=0.10)
        # pedras soltas e meio enterradas no caminho; pedras a fazer os degraus
        quebras_d = [float(d.s(x)) for x in saltos]
        for s in np.arange(0.3, d.L - 0.3, 0.5):
            a = float(d.azs(s))
            if self.em_rocha(a) or 121 <= a < 325:
                continue
            zn = zona(a)
            p, n = d.q.base(np.array([s]))
            o, _ = f.q.base(np.array([float(f.s(a))]))
            esp = float(np.linalg.norm(o[0] - p[0]))
            for _ in range(r.poisson(zn["solta"] * 0.5 * esp)):
                u = r.uniform(0.18, 0.82)
                if self.em_v(s) and u * esp < PROF_V + 0.4:
                    continue
                x = p[0] + (o[0] - p[0]) * u + r.uniform(-0.2, 0.2) * np.array([-n[0][1], n[0][0]])
                z = float(np.interp(u, [0, 0.5, 1], [self.topo(a, c) for c in range(3)]))
                t = r.uniform(0.10, 0.26)
                g = r.uniform(0, math.pi)
                if any(abs(s - q_) < t for q_ in quebras_d):
                    continue
                lasca(m, r, [*x, z], np.array([math.cos(g), math.sin(g)]), t, t * r.uniform(0.6, 0.95), t * r.uniform(0.10, 0.35), cor(a))
        for a in saltos:
            baixo, cima = sorted((self.topo(a - 0.1, 1), self.topo(a + 0.1, 1)))
            if cima - baixo < 0.12 or self.em_rocha(a):
                continue
            acima = a + 0.1 if self.topo(a + 0.1, 1) > self.topo(a - 0.1, 1) else a - 0.1
            p, _ = d.q.base(np.array([float(d.s(a))]))
            o, _ = f.q.base(np.array([float(f.s(a))]))
            ax = unit(o[0] - p[0])
            esp = float(np.linalg.norm(o[0] - p[0]))
            tg = np.array([-ax[1], ax[0]])
            pc, _ = d.q.base(np.array([float(d.s(acima))]))
            tg = tg if (pc[0] - p[0]) @ tg > 0 else -tg
            if 121 <= a < 325:                                              # a S e a O o desnível é um talude de pedra grossa (48, m05)
                self._talude(m, r, p[0], ax, tg, esp, baixo, cima, lambda: cor(100) * r.uniform(0.80, 1.0))
                continue
            u = 0.05
            while u < esp - 0.25:
                c = r.uniform(0.45, 0.85)
                c = min(c, esp - 0.03 - u)
                w = r.uniform(0.38, 0.5)
                x = p[0] + ax * (u + c / 2) + tg * (w / 2 - 0.05)
                laje(m, r, [*x, cima - 0.02], ax, c * 0.52, w * 0.52, 0.035, cor(a), quadrada=0.85, baixo=cima - baixo + 0.05)
                u += c + 0.01
        # tufos de erva nas juntas do topo e das lajes
        for _ in range(330):
            s = r.uniform(0.5, d.L - 0.5)
            a = float(d.azs(s))
            tr, col = (d, 0) if r.random() < 0.5 else (f, 2)
            s = float(tr.s(a))
            p, n = tr.q.base(np.array([s]))
            rec = r.uniform(0.03, 0.75) + (PROF_V if col == 0 and self.em_v(s) else 0)
            if col == 2 and fora_pol(p[0]):
                continue
            x = p[0] - n[0] * rec
            tufo(m, r, [*x, self.topo(a, col) - 0.02], r.uniform(0.07, 0.20), seca=0.75 if 15 < a < 160 else 0.4)

    @staticmethod
    def _talude(m, r, p, ax, tg, esp, baixo, cima, cor):
        """Desnível do topo em ruína: fiadas de pedra grossa e desigual, cada uma mais saída do que a de cima."""
        k = max(1, int(math.ceil((cima - baixo) / 0.36)))
        h = (cima - baixo) / k
        for j in range(k):
            u = 0.03
            while u < esp - 0.06:
                c = r.uniform(0.30, 0.62)
                c = esp - 0.03 - u if esp - 0.03 - u - c < 0.28 else c
                frente = -0.40 * j - r.uniform(-0.05, 0.24)
                w = r.uniform(0.0, 0.10, 4)
                q = np.array([[u + 0.01, frente + w[0]], [u + c * r.uniform(0.3, 0.7), frente - 0.04], [u + c - 0.01, frente + w[1]],
                              [u + c - 0.01, frente + 0.62], [u + 0.01, frente + 0.62]])
                inc = r.normal(0, 0.10, 2)                                  # tombadas, cada uma para seu lado
                zt = cima - h * j + r.uniform(-0.13, 0.03) + (q - q.mean(0)) @ inc
                bloco(m, r, p + q[:, :1] * ax + q[:, 1:] * tg, zt, float(zt.min()) - h - 0.16, cor(), MATS_PEDRA[r.choice(3, p=[0.35, 0.25, 0.40])], 0.04, 0.72)
                u += c

    # ------------------------------------------------------------ matacães
    def _matacaes(self, m, T):
        """Pedra comprida e clara a subir para fora sobre outra boleada, cinco em cada matacão (55, 60, 64, drone 03)."""
        q = self.f.q
        r = np.random.default_rng(960)
        claro = Tons(np.array([0.80, 0.79, 0.775]), desvio=0.04, mancha=0.10, semente=5, liquen=0.5)
        for mt in MED["g_matacaes"]:
            if "eixos" in mt:
                S = np.array([q.de_xy(p) for p in mt["eixos"]])
                S = S.mean() + (np.arange(len(S)) - (len(S) - 1) / 2) * mt["intervalo"] * np.sign(S[-1] - S[0])
            else:
                S = q.de_xy(mt["centro"]) + (np.arange(mt["misulas"]) - (mt["misulas"] - 1) / 2) * mt["intervalo"]
            z0, z1, sal, w = mt["cota_pe"], mt["cota_topo"], mt["saliencia"], mt.get("largura", 0.3)
            for s in S:
                g = np.linspace(0, math.pi / 2, 6)
                baixo = [(-0.2, z0), *[(0.02 + 0.42 * math.sin(a), z0 + 0.40 * (1 - math.cos(a))) for a in g[1:]], (0.44, z0 + 0.48), (-0.2, z0 + 0.48)]
                perfil(m, q, r, claro, s, w * r.uniform(0.92, 1.05), baixo)
                k = r.uniform(-0.03, 0.05)
                cima = [(-0.35, z0 + 0.42), (0.30, z0 + 0.485), (sal - 0.10, z1 - 0.20 + k), (sal, z1 - 0.12 + k), (sal - 0.03, z1 + 0.06 + k), (sal - 0.14, z1 + 0.10 + k), (-0.35, z0 + 0.80)]
                perfil(m, q, r, claro, s + r.uniform(-0.015, 0.015), w * r.uniform(0.95, 1.1), cima)


def perfil(m, q, r, T, sc, w, pts, mat="granito_liquen"):
    """Prisma de largura w com o contorno pts = (d, z) no plano perpendicular à face."""
    pts = np.array(shapely.geometry.polygon.orient(shapely.Polygon(pts), 1.0).exterior.coords)[:-1]
    n = len(pts)
    k = np.ones(3) * r.normal(1, 0.05)
    s0, s1 = sc - w / 2, sc + w / 2
    n3, t3 = q.nor(np.array([sc]))[0], q.tan(np.array([sc]))[0]
    P = lambda s, i: q.pos(np.full(len(i), s), pts[i, 1], pts[i, 0])   # noqa: E731
    ac = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.vstack([pts, pts[:1]]), axis=0).T))])
    for i in range(n):
        j = (i + 1) % n
        e = pts[j] - pts[i]
        nn = n3 * e[1] - np.array([0, 0, 1.0]) * e[0]
        X = np.vstack([P(s0, np.array([i, j])), P(s1, np.array([j, i]))])
        uv = np.array([[s0, ac[i]], [s0, ac[i + 1]], [s1, ac[i + 1]], [s1, ac[i]]]) / METROS
        som = 1 - 0.35 * np.clip(-unit(nn)[2], 0, 1)
        m.juntar(X, unit(nn), uv, T.cor(X, k) * som, [(0, 1, 2, 3)], mat)
    tri = _triangular(pts)
    for s, sg in ((s0, -1), (s1, 1)):
        X = P(s, np.arange(n))
        m.juntar(X, t3 * sg, pts / METROS, T.cor(X, k) * 0.92, tri, mat)

