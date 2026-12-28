"""Envolvente do castelo de Melgaço: chão, afloramentos, muralha da vila e portas, exterior, casas e vegetação."""
import time

from . import afloramentos, casas, exterior, terreno, vegetacao, vila


class Contexto:
    """O que as peças da envolvente recebem do construir.py. `classes`, `Z`, `chao` e `rochas_medidas` são do terreno."""

    def __init__(self, MATS, GRUPOS, MEDIDAS, recinto, cerca, torre):
        self.MATS, self.GRUPOS, self.MEDIDAS = MATS, GRUPOS, MEDIDAS
        self.recinto, self.cerca, self.torre = recinto, cerca, torre

    def anotar(self, chave, **v):
        self.MEDIDAS.setdefault(chave, {}).update(v)


def construir(ctx, so=None):
    quer = lambda n: so is None or n in so  # noqa: E731
    t = time.time()
    terreno.construir(ctx)
    print("  envolvente: terreno", round(time.time() - t, 1), "s")
    for nome, f in PECAS:
        if quer(nome):
            t = time.time()
            f(ctx)
            print("  envolvente:", nome, round(time.time() - t, 1), "s")


PECAS = [("afloramentos", afloramentos.construir), ("vila", vila.construir), ("casas", casas.construir), ("exterior", exterior.construir), ("vegetacao", vegetacao.construir)]
