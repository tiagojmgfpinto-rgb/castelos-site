"""Materiais da envolvente: granito com grão de fotografia (um tom por pedra na cor por vértice), granito com placas de
líquen branco, fundo das juntas, terra dos topos, rocha dos afloramentos e as peças de ferro e água."""
import numpy as np
from scipy import ndimage as ndi

from kit.fotos import textura_foto
from kit.geometria import normais
from kit.materiais import MATS, material
from kit.silhares import _fbm_periodico
from kit.texturas import imagem

GRAO = 0.80     # média da textura; a cor por vértice é a cor pretendida a dividir por isto


PB_LADO = 9.6     # lado (m) da textura da frente da Porta de Baixo, em coordenadas (s, cota)


def _frente_porta(T, A):
    """Frente da Porta de Baixo numa só imagem, para o líquen branco correr por cima das juntas como nas fotografias 72 e 74:
    branco à esquerda e em cima, a acabar em farrapos; castanho-escuro à direita; castanho mais claro em baixo."""
    n = 2048
    gr = np.arange(n) / n * PB_LADO
    S, Z = np.meshgrid(gr, gr)
    Z = 172.8 + Z + np.where(Z + 172.8 < 176.0, PB_LADO, 0.0)      # 172,8 = 18 x 9,6: a cota é contínua entre 176 e 185,6
    fbm = lambda sem, b: _fbm_periodico(n, sem, base=b)  # noqa: E731
    ordem = lambda f: np.interp(f, np.quantile(f, np.linspace(0, 1, 201)), np.linspace(0, 1, 201))  # noqa: E731
    largo, medio, miudo = ordem(fbm(191, 5)), ordem(fbm(192, 18)), ordem(fbm(193, 70))
    lim = 4.75 + 0.35 * np.clip(Z - 182.5, 0, 2) + 1.5 * (largo - 0.5)
    fundo = 177.6 + 0.95 * np.clip(S, 0, 4.0) + 2.2 * (largo[::-1] - 0.5)
    rampa = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))  # noqa: E731
    branco = rampa((lim - S) / 1.5 + 0.5) * rampa((Z - fundo) / 2.2 + 0.5)
    parte = np.clip(0.05 + 0.92 * branco, 0, 1)
    f = ordem(0.20 * largo + 0.34 * medio + 0.46 * miudo)
    liq = np.clip((f - (1 - parte)) / 0.10, 0, 1)[..., None]
    # pedra nua: escura e quente em cima à direita, mais clara e dourada em baixo; escorrências escuras a prumo
    alto = rampa((Z - 180.4) / 2.6 + 0.5)[..., None]
    pedra = np.array([0.77, 0.715, 0.675]) * (1 - alto) + np.array([0.67, 0.615, 0.59]) * alto
    pedra = pedra * (1 + 0.38 * branco[..., None])
    esc = ordem(np.repeat(fbm(194, 24)[:1], n, 0) * 0.75 + 0.25 * medio)
    pedra = pedra * (1 - 0.24 * np.clip((esc - 0.62) / 0.2, 0, 1))[..., None] * (0.90 + 0.2 * medio)[..., None]
    grao = np.tile((T / GRAO)[::2, ::2], (4, 4, 1))
    cor = pedra * grao ** 0.8
    cor = cor * (1 - 0.94 * liq) + np.array([1.0, 1.0, 0.99]) * 0.94 * liq
    return np.clip(cor, 0, 1), np.tile(A[::2, ::2], (4, 4) + (1,) * (A.ndim - 2))


def criar():
    if "granito_env" in MATS:
        return MATS
    T, A = textura_foto("rock_01", n=1024, metros=2.4, cor=(GRAO, GRAO * 0.99, GRAO * 0.965), contraste=1.6, variacao=0.26, liquen=0.10, semente=61)
    nm = imagem("granito_env_n", normais(A, 2.4))
    material("granito_env", (1, 1, 1), 0.93, imagem("granito_env", T), normal=nm, forca=0.55, vcor=True)
    # placas de líquen branco de 5 a 25 cm, de bordo nítido (Porta de Baixo, muralha: fotos 72, 74, 81)
    f = 0.45 * _fbm_periodico(1024, 91, base=8) + 0.55 * _fbm_periodico(1024, 92, base=26)
    a = np.clip((f - np.quantile(f, 0.52)) / 0.04, 0, 1)[..., None] * 0.75
    escuro = _fbm_periodico(1024, 93, base=12)
    b = np.clip((escuro - np.quantile(escuro, 0.80)) / 0.05, 0, 1)[..., None] * 0.35
    L = np.clip(T * (1 - b) * (1 - a) + np.array([1.0, 1.0, 0.985]) * a, 0, 1)
    material("granito_liquen", (1, 1, 1), 0.95, imagem("granito_liquen", L), normal=nm, forca=0.5, vcor=True)
    L, AL = _frente_porta(T, A)
    material("granito_pb", (1, 1, 1), 0.95, imagem("granito_pb", L), normal=imagem("granito_pb_n", normais(AL, PB_LADO)), forca=0.5, vcor=True)
    R, B = textura_foto("rock_01", n=1024, metros=3.2, cor=(0.74, 0.725, 0.70), contraste=1.7, variacao=0.2, liquen=0.12, semente=63)
    # granito fendido (28, 42): fendas finas e escuras ao comprido, umas poucas de través, e placas de líquen claro
    f0, f1, f2 = (_fbm_periodico(1024, 97 + k, base=5) for k in range(3))
    i, j = np.arange(1024), np.arange(1024)
    fenda = np.clip(1 - np.abs(f0[np.ix_(i * 4 % 1024, j)] - 0.5) / 0.010, 0, 1)
    fenda = np.maximum(fenda, 0.8 * np.clip(1 - np.abs(f1[np.ix_(i, j * 2 % 1024)] - 0.5) / 0.006, 0, 1) * (f2 > 0.48))
    estria = _fbm_periodico(1024, 100, base=9)[np.ix_(i * 6 % 1024, j)] - 0.5
    pl = 0.5 * _fbm_periodico(1024, 103, base=9) + 0.5 * _fbm_periodico(1024, 104, base=34)
    pl = np.clip((pl - np.quantile(pl, 0.70)) / 0.05, 0, 1)
    fenda = ndi.gaussian_filter(fenda, 0.8, mode="wrap")
    R = R * (1 + 0.9 * estria)[..., None]
    R = R * (1 - 0.45 * pl)[..., None] + np.array([0.98, 0.98, 0.95]) * 0.45 * pl[..., None]
    R = np.clip(R * (1 - 0.72 * fenda)[..., None], 0, 1)
    material("rocha_env", (1, 1, 1), 0.92, imagem("rocha_env", R), normal=imagem("rocha_env_n", normais(np.clip(B + 0.5 * estria.reshape(estria.shape + (1,) * (B.ndim - 2)) - 0.5 * fenda.reshape(fenda.shape + (1,) * (B.ndim - 2)), 0, 1), 3.2)), forca=1.0, vcor=True)
    material("junta_env", (0.34, 0.315, 0.285), 1.0, None, vcor=False)
    g = _fbm_periodico(512, 95, base=8) * 0.5 + _fbm_periodico(512, 96, base=40) * 0.5
    g = (g - g.mean()) / g.std()
    t = np.clip(0.62 + 0.08 * g, 0, 1)[..., None] * np.array([1.0, 0.94, 0.83])
    material("topo_env", (1, 1, 1), 1.0, imagem("topo_env", t), normal=imagem("topo_env_n", normais(np.clip(0.5 + 0.15 * g, 0, 1), 2.0)), forca=0.8, vcor=True)
    material("lisa_env", (1, 1, 1), 0.85, None, vcor=True)
    material("ferro_env", (0.17, 0.17, 0.18), 0.6)
    material("corten_env", (0.42, 0.20, 0.13), 0.85)
    material("agua_env", (0.10, 0.13, 0.11), 0.08)
    return MATS
