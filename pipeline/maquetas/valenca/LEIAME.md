# Maqueta 3D da Fortaleza de Valença (estado atual)

Versão 0.9.1 (29 dez. 2026: revelim da Gaviarra por dentro e capa da estátua, por imagens do Street View; a revisão independente foi à 0.9, nota 9,0). Gerada por código, à escala 1:1 e georreferenciada (origem no centro do polígono da fortificação no OSM, 42.030224, −8.645232; x para este, y para norte; no visor, −z é o norte; as cotas são altitudes). A base é um círculo de centro (−4, 0) e raio 440 m (60,8 ha), com a praça Magistral, a Coroada, os revelins, os fossos, o caminho coberto, as esplanadas e a envolvente próxima. O relevo, o traçado das escarpas, as cotas, as alturas e as pegadas são medidos no LiDAR da DGT de 2025.

## Como reconstruir

```sh
# 1. fortificação, portas, edifícios, ruas e usos do solo do OSM (via Overture Maps) -> dados/fontes.json
pip install pyarrow shapely
python pipeline/maquetas/valenca/recolher.py

# 2. LiDAR da DGT -> dados/lidar.npz, dados/casas.json e dados/orto.jpg
#    Do Centro de Dados da DGT (cdd.dgterritorio.gov.pt), para uma pasta:
#    MDT-50cm e MDS-50cm das folhas 157562 e 157563 (2025) e a nuvem de pontos LO-157562 e LO-157563.
pip install rasterio pyproj scipy pillow "laspy[lazrs]" numpy
python pipeline/maquetas/valenca/lidar.py PASTA

# 3. traçado das escarpas no MDT -> dados/escarpas.json
pip install scikit-image
python pipeline/maquetas/valenca/tracar.py

# 4. classes do chão -> dados/chao.json (precisa de rasterio)
python pipeline/maquetas/valenca/chao.py

# 5. maqueta em Blender (módulo bpy) -> public/maquetas/valenca/valenca.glb (Draco) e capa.jpg
pip install bpy==5.2.3 numpy scipy shapely   # Python 3.13
python pipeline/maquetas/valenca/construir.py
```

### Dados (desde a 0.8; base redonda: centro (−4, 0), raio 440 m)

Preparados em 24 dez. 2026 e todos usados pelo `construir.py`:

- `lidar_alargar.py` → `lidar.npz` até ±470 m, sem mudar os valores antigos.
- `ortofoto.py` → `orto2025.jpg` (DGT, só para ler); `chao.py` → `chao.json`; `solo.py` → `solo.jpg`.
- `envolvente.py` → `envolvente.json`; `arvores.py` → `arvores.json`.
- `tracar_novas.py` → `escarpas_novas.json`; `caminho_coberto.py` → `caminho_coberto.json`.
- `guaritas.json` e `canhoneiras.json`: lidas à mão no relevo e confirmadas uma a uma na nuvem e na ortofoto (não têm guião).

Os ficheiros de `dados/` estão no repositório, por isso os passos 1 a 3 só são precisos para refazer as medições.
O `bpy` do PyPI não traz o Draco: o script comprime o GLB com `npx @gltf-transform/cli draco` (é preciso Node).
Opção do `construir.py`: `--rascunho` (malha e aduelas mais grossas, GLB sem Draco em `saida/`, c. 70 s). Cada construção completa (c. 90 s) grava em `dados/medidas.json` o que se mediu e os pontos das placas. A `capa.jpg` é uma imagem da vitrina (`pipeline/sistema/vitrina`), com a luz do site: câmara em (60, 190, 560) a olhar para (−3, 50, 230), 40°.

## O que se mede no LiDAR e o que é estimativa

- **Escarpas** (`tracar.py`): máscara das células do MDT com declive acima de 58° e mais de 2 m de desnível numa janela de 3 m; esqueleto, troços ligados e simplificados (Douglas-Peucker, 0,6 m), cantos afiados, peças juntas nas esquinas e partidas onde o lado baixo muda. Cada peça fica com o lado baixo (o fosso) à direita. Mede-se metro a metro o topo (máximo até 6 m para dentro), o pé (percentil 15 entre 0,5 e 6 m para fora), a aresta e o fim do talude, com mediana móvel de 5 pontos. Ficam só as peças a menos de 60 m do contorno da fortificação do OSM.
- **Perfil dos panos** (`pecas/escarpas.py`): talude entre 1/10 e 1/4 da altura, cordão de meia-cana, parapeito baixo de alvenaria com capa, faixa de terra por trás cosida ao chão e cunhais de cantaria nos salientes. Os panos refeitos em relação à 0.7 estão em `acertar()`, com o motivo de cada um. As calçadas das portas são de `pecas/caminhos.py`.
- **Guaritas**: 34, uma em cada posição de `dados/guaritas.json` (cúpula isolada na nuvem), com a mesma forma: mísula de três anéis, corpo chanfrado de 1,4 × 2 m, vãos de 25 cm, cornija, cúpula e bola.
- **Canhoneiras** (`pecas/canhoneiras.py`): as 169 de `dados/canhoneiras.json`. Cada uma é um corte na terra entre dois muros direitos de alvenaria de 0,32 m, a abrir para fora, com 0,88 a 1,15 m de fundura; plataforma de lajes só em Santa Bárbara, São Jerónimo, Faro e nos revelins da Coroada e da Gaviarra. O alto do muro acompanha a terra que segura.
- **Caminho coberto** (`terreno.guarda_caminho`): remate de pedra de 0,5 m na crista da esplanada, 1,3 km, pela linha de `dados/caminho_coberto.json`; interrompe-se nas estradas e onde a nuvem não mostra degrau.
- **Terreno**: MDT de 50 cm, rebaixado ao plano da face debaixo e à frente das escarpas (o MDT põe a face em rampa), numa malha adaptativa (`kit.chao.malhas_adaptativas`: pontos a 8 m no plano e a 0,5 m nas escarpas e nos taludes, numa só triangulação restrita).
- **Relevo liso** (`pecas/campo.py`): as cotas do chão resolvem-se numa grelha de 0,5 m com as muralhas como barreiras e o declive limitado; por isso os merlões não têm picos. `escarpas.afinar` sobe os panos até ao terrapleno da nuvem onde a aresta lida ficava abaixo dele (`escarpas_subidas` em `medidas.json`), `portas.adros` põe calçada plana nas bocas interiores e à frente das casamatas do Sol, e `acabamento.forro` passa a alvenaria os degraus que ficavam a pique junto às obras.
- **Verificar**: `verificar_chao.py` (buracos e túneis), `verificar_agulhas.py` (terra a pique, agulhas e bicos à vista) e `folha.py` (folhas de contacto de perto das guaritas, das canhoneiras e das portas), todos sobre o `saida/valenca-bruto.glb`.
- **Chão**: classes nítidas de `dados/chao.json` (palha, relva, mato, terra, saibro, calçada, lajeado, asfalto), sem ortofoto drapeada. O solo natural é um só objeto (`Chao_solo`) com a imagem de `solo.py`: da ortofoto usa-se só o lugar relativo (mais verde, mais seco) para escolher o tom de uma paleta medida nos drones de agosto. As classes naturais e as faixas de terra partilham os nós (`acabamento.coser_nos`); sem isso a compressão das posições abria fios escuros.
- **Portas** (`pecas/portas.py`, `armas.py`): posição e soleira medidas na nuvem; Coroada, Meio (as duas faces), Sol por fora, Gaviarra e as duas do revelim da Coroada pelas fotografias, com as medidas tiradas de câmaras ajustadas à nuvem (`face` em `VAOS` dá o plano da porta quando não é o do pano); as restantes são vãos simples. Túneis abertos de um lado ao outro. As bolas da Coroada ficam como na 0.8: a nuvem dá-as 0,7 m mais baixas, mas aí as volutas tapavam-nas e na fotografia veem-se inteiras.
- **Portas do Sol** (`portas.pano_sol`, `silhar.py`): a cortina é de silharia em fiadas de 44 cm, com escorrências na imagem. À volta do arco há uma folha 2 cm à frente do pano, com a mesma UV e a mesma cor, que se mete por ele dentro nas margens; as aduelas estão numa segunda imagem, recorte da mesma pedra. Se o pano `e005` mudar de traçado, o `construir.py` avisa para acertar `silhar.U0`.
- **Face da vila do Meio e revelim**: panos à mão em `escarpas.acertar` e `escarpas.revelim_coroada`; o tom cinzento-arroxeado da face da vila é só cor por vértice (`escarpas.TONS`), o material é o das escarpas.
- **Igrejas**: pegada, cumeeiras e altura das torres no MDS; fachadas de Santo Estêvão, da Misericórdia, de Santa Maria dos Anjos e do Bom Jesus pelas fotografias (a pegada vem do OSM). A capela do Senhor do Encontro (empena recortada, portal, óculo, janelinhas e pináculos) e a estátua de São Teotónio (figura modelada por campo de distâncias, sobre um só bloco) seguem as fotografias enviadas pelo Tiago, com corpo, cumeeira e pedestal na nuvem; `ver_igrejas.py` mostra-as sozinhas.
- **Casario** (`pecas/leves.py`): volumes simples do OSM e do LiDAR com a altura medida, num só cinzento claro; inclui a pousada, a câmara, os paióis e as casas novas da base alargada.
- **Árvores** (`pecas/arvoredo.py`): 2788, nas posições e alturas da nuvem; copas do kit aligeiradas, baixas e cheias; pinhal e plátanos com raios que se tocam; oliveiras no adro de Santa Maria dos Anjos.
- **Pedra** (`pecas/pedra.py`): a alvenaria é uma colcha (Efros e Freeman) da fotografia `rustic_stone_wall` da Poly Haven, cosida pelas juntas numa imagem de 9 × 4,5 m de média neutra: blocos toscos de 20–60 × 20–30 cm em fiadas onduladas, juntas de argamassa de terra, erva em algumas e pintas de líquen. As pedras redondas (`pedra_solta`, sobre `rock_01`) só servem o caminho fundo da Gaviarra. A cor vem do material e de uma cor por vértice que varia ao longo de cada pano (escorrência sob o cordão, humidade no pé, musgo a norte e na entrada da Gaviarra), para não haver repetição ao longe. Um material por elemento (`acabamento.ACABADOS`). Reboco, madeira, metal, telha e calçada também da Poly Haven (CC0); créditos em `dados/medidas.json` (`texturas_foto`).
- **Estimativas**: perfil e espessura dos panos, largura regular das canhoneiras e do remate do caminho coberto, desenho das armas, lados sem fotografia (portas do Sol, da Coroada e da Gaviarra por dentro, portal do revelim da Gaviarra), altura da cabeça e da mitra da estátua (só da foto: a nuvem acaba nos ombros) e as costas dela, espécie e forma das árvores.
