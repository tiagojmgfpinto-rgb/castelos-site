# Maqueta 3D do Castelo de Montalegre (estado atual)

Versão 1.1. Gerada por código, à escala 1:1 e georreferenciada: origem no centro da torre de menagem (41,826068, −7,790920; PT-TM06 28427,67, 239679,35), x para este, y para norte, cotas = altitudes (no visor, −z é o norte). Base redonda de 62 m de raio com centro em (−6, −14).

## Como reconstruir

```sh
# dados (só para refazer de raiz)
python pipeline/maquetas/montalegre/recolher.py        # OSM (Overture) -> dados/fontes.json
python pipeline/maquetas/montalegre/lidar.py PASTA     # LiDAR da DGT, folha 228540 (2024) -> dados/lidar.npz, superficie.npz, torre.npz
python pipeline/maquetas/montalegre/tracar.py          # perfil da cerca -> dados/plantas.json
python pipeline/maquetas/montalegre/terreno_dados.py   # nuvem inteira -> dados/solo.npz (chão de 50 cm)
python pipeline/maquetas/montalegre/chao.py            # classes do chão -> dados/chao.json

# maqueta
pip install bpy==5.2.3 numpy scipy shapely contourpy trimesh embreex   # Python 3.13
python pipeline/maquetas/montalegre/construir.py [--rapido]            # --rapido: só saida/montalegre-bruto.glb
python pipeline/maquetas/montalegre/verificar_chao.py                  # tem de dar zero
```

A capa é uma vista da vitrina (`pipeline/sistema/vitrina`), com a luz do visor. `src/data/maquetas/montalegre.json` edita-se à mão: o `visor.py` é da 0.8 e apagava `desde` e `epocas`. O `imagens.py` faz as imagens da ficha.

## Como está feita

- `comum.py` e `perfil.py`: torres (centro, azimute, meias medidas) e cerca por azimute, da nuvem de pontos. `pecas/planta.py`: todos os outros traçados, com a origem de cada um.
- `pecas/menagem.py`, `torres.py`, `cerca.py`, `corten.py`, `barbaca.py`, `norte.py`, `patio.py`, `terreno.py`, `envolvente.py`, `vegetacao.py`: uma peça por ficheiro. `base.py`: malha, UV em metros ao longo dos muros, relevo sem as peças da obra. `torre_comum.py`: vãos, mísulas, telhado de canudo (0,20 m de eixo a eixo).
- `pecas/pedra.py`: texturas (torre, miúda, poligonal, seca, grão, clara, telha, corten, madeira), guardadas em `saida/` enquanto o código não mudar. `pecas/materiais.py`: um material por elemento, com a cor por vértice (tom, escorridos, pátina a norte, líquen a poente). A cor por vértice não passa de 1: a textura tem de ser mais clara do que a cor pedida.
- Chapa perfurada do corredor em alfa BLEND: com MASK fechava-se ao longe.

## Decisões

- Não há porta no pano entre as torres sudoeste e sul (fotografias de 2020; o arco que lá se via era um adereço). A menagem não tem balcão a poente. A torre sueste tem 7 merlões por face.
- Patamar da menagem a 1018,75 m, medido em duas fotografias com câmara resolvida.
- 1.1 (Street View e fotosferas): topo da cerca direito da menagem ao azimute 96, com as fiadas atravessadas rentes; poterna de 1,55 m por fora e 2,55 m por dentro, com portão aberto e o piso a subir 0,34 m para o pátio; porta de duas folhas no corten do lado do pátio; caixas de corten (`PL.CAIXAS`, o chão tem um buraco à medida em cada uma); rampa de gravilha.
- O chão do pátio são três classes: terra, `patio_carreiro` (carreiros nus, traçados na ortofoto de 2025) e `patio_relva` (terra com relva rala, em textura: `pedra.chao_rala`; em polígonos os tufos liam-se como camuflado).
- A chapa do corredor não pode escurecer muito mais: com `CHAPA` (0,56; 0,295; 0,165) a M06 sai da tolerância.
- Passadiço pela ortofoto de 2025. O interior do corredor de aço não tem fotografia: só um piso.
- Condições, câmaras e fotografias de referência: pasta `refs/montalegre` do projeto (não entram no git).

As fontes, medidas e limitações de cada elemento estão em `src/data/maquetas/montalegre.json`.
