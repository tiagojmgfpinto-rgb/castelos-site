"""Árvores só onde a nuvem de 2024 as tem (classe 5), com a posição, a altura e o raio lidos nela: os três ciprestes do largo a
noroeste e folhosas na encosta a nascente e a nordeste. As que taparia a vista da muralha ou saem da base não entram."""
from pecas.base import *  # noqa: F401,F403
from kit import arvores
from kit.cena import Obra

CIPRESTES = [(-34.9, 39.2, 7.7), (-31.4, 38.6, 10.4), (-28.7, 38.1, 9.4)]
FOLHOSAS = [(7.5, -71.0, 9.5, 2.9), (-48.5, -47.0, 8.5, 2.6), (32.0, -43.5, 11.5, 3.6), (43.5, -36.5, 9.5, 3.4), (41.0, -20.0, 10.5, 3.4), (32.0, -13.0, 9.0, 2.8), (39.5, -8.0, 10.5, 3.2),
            (48.0, -8.0, 9.5, 3.0), (31.0, -2.0, 8.5, 2.6), (44.0, 5.0, 11.5, 3.4), (28.0, 11.5, 10.0, 3.0), (36.5, 18.0, 9.5, 3.0), (24.0, 28.0, 11.0, 3.2), (13.5, 28.0, 11.5, 3.2), (33.0, -26.5, 8.5, 2.7)]


def construir():
    lista = []
    for x, y, h in CIPRESTES:
        lista.append(dict(x=x, y=y, z=cota(x, y), h=h, raio=0.85, tipo="conifera"))
    for x, y, h, r in FOLHOSAS:
        fora = PL.RAIO - 0.6 - math.hypot(x - PL.CENTRO[0], y - PL.CENTRO[1])
        r = min(r * 1.2, fora)
        if r > 1.4:
            lista.append(dict(x=x, y=y, z=cota(x, y), h=h, raio=r, tipo="folhosa"))
    # copa leve: vazios entre os tufos a par dos da do kit
    antes = arvores.textura_folhagem
    arvores.textura_folhagem = lambda tipo="folhosa", **k: antes(tipo, **{**k, "densidade": 0.47 if tipo == "folhosa" else 0.40})
    d = arvores.plantar(lista, obra=Obra(excluir=("Chao_", "Base", "Vegetacao", "muro_baixo")), pai=GRUPOS["Vegetacao"], cores={"folhosa": (0.42, 0.46, 0.26), "conifera": (0.22, 0.30, 0.17)}, tronco_frac=0.20)
    arvores.textura_folhagem = antes
    d.pop("objetos")
    print("árvores", d["plantadas"], "retiradas", d["retiradas"], "encolhidas", d["encolhidas"], d["triangulos"], "triângulos")
    MEDIDAS["arvores"] = d["lista"]
