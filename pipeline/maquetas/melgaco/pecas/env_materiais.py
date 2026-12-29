"""Materiais da envolvente: granito com grão de fotografia (um tom por pedra na cor por vértice), granito com placas de
líquen branco, fundo das juntas, terra dos topos, rocha dos afloramentos e as peças de ferro e água."""
import numpy as np

from kit.fotos import textura_foto
from kit.geometria import normais
from kit.materiais import MATS, material
from kit.silhares import _fbm_periodico
from kit.texturas import imagem

GRAO = 0.80     # média da textura; a cor por vértice é a cor pretendida a dividir por isto


def criar():
    if "granito_env" in MATS:
        return MATS
    T, A = textura_foto("rock_01", n=1024, metros=2.4, cor=(GRAO, GRAO * 0.99, GRAO * 0.965), contraste=1.35, variacao=0.22, liquen=0.10, semente=61)
    nm = imagem("granito_env_n", normais(A, 2.4))
    material("granito_env", (1, 1, 1), 0.93, imagem("granito_env", T), normal=nm, forca=0.55, vcor=True)
    # placas de líquen branco de 5 a 25 cm, de bordo nítido (Porta de Baixo, muralha: fotos 72, 74, 81)
    f = 0.45 * _fbm_periodico(1024, 91, base=8) + 0.55 * _fbm_periodico(1024, 92, base=26)
    a = np.clip((f - np.quantile(f, 0.52)) / 0.04, 0, 1)[..., None] * 0.75
    escuro = _fbm_periodico(1024, 93, base=12)
    b = np.clip((escuro - np.quantile(escuro, 0.80)) / 0.05, 0, 1)[..., None] * 0.35
    L = np.clip(T * (1 - b) * (1 - a) + np.array([1.0, 1.0, 0.985]) * a, 0, 1)
    material("granito_liquen", (1, 1, 1), 0.95, imagem("granito_liquen", L), normal=nm, forca=0.5, vcor=True)
    R, B = textura_foto("rock_01", n=1024, metros=3.2, cor=(0.74, 0.725, 0.70), contraste=1.7, variacao=0.2, liquen=0.12, semente=63)
    material("rocha_env", (1, 1, 1), 0.92, imagem("rocha_env", R), normal=imagem("rocha_env_n", normais(B, 3.0)), forca=0.9, vcor=True)
    material("junta_env", (0.27, 0.255, 0.235), 1.0, None, vcor=False)
    g = _fbm_periodico(512, 95, base=8) * 0.5 + _fbm_periodico(512, 96, base=40) * 0.5
    g = (g - g.mean()) / g.std()
    t = np.clip(0.62 + 0.08 * g, 0, 1)[..., None] * np.array([1.0, 0.94, 0.83])
    material("topo_env", (1, 1, 1), 1.0, imagem("topo_env", t), normal=imagem("topo_env_n", normais(np.clip(0.5 + 0.15 * g, 0, 1), 2.0)), forca=0.8, vcor=True)
    material("lisa_env", (1, 1, 1), 0.85, None, vcor=True)
    material("ferro_env", (0.17, 0.17, 0.18), 0.6)
    material("corten_env", (0.42, 0.20, 0.13), 0.85)
    material("agua_env", (0.10, 0.13, 0.11), 0.08)
    return MATS
