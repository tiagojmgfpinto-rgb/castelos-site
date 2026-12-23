# Maqueta 3D da Fortaleza de Peniche (estado atual)

Versão 1.0 (22 dez. 2026), refeita com o sistema de `pipeline/sistema/`. Gerada por código, à escala 1:1 e georreferenciada (origem num ponto do recinto, 39.353123, −9.381143, PT-TM06 −107575, −34245; x para este, y para norte; no visor, −z é o norte; as cotas são altitudes). Base redonda de 190 m de raio, com a fortaleza inteira, as arribas, o mar à volta e o princípio da vila (11,3 ha). Estado de referência: julho de 2026, com a ponte e o corpo baixo da capela em amarelo por decisão do Tiago.

## Como reconstruir

```sh
# 1. edifícios, ruas e usos do solo do OSM (via Overture Maps) -> dados/fontes.json
python pipeline/maquetas/peniche/recolher.py
# 2. LiDAR da DGT (folha 092266, 2024) -> dados/lidar.npz, dados/casas.json e dados/orto.jpg
python pipeline/maquetas/peniche/lidar.py PASTA
# 3. ortofoto de 2025 da DGT -> dados/orto2025.jpg (recorte de 540 x 430 m a 25 cm)
python pipeline/maquetas/peniche/ortofoto.py ORTO2025.png
# 4. plataformas e classes do chão -> dados/plataformas.json e dados/chao.json
python pipeline/maquetas/peniche/plataformas.py
python pipeline/maquetas/peniche/chao.py
# 5. maqueta em Blender (bpy 5.2.3, Python 3.13) -> public/maquetas/peniche/peniche.glb (Draco e WebP) e dados/medidas.json
python pipeline/maquetas/peniche/construir.py
# 6. construir, comprovações técnicas, láminas e cores de uma volta
python pipeline/sistema/volta.py peniche --volta 1
```

Os ficheiros de `dados/` estão no repositório: os passos 1 a 4 só servem para refazer as medições. Opções do `construir.py`: `--pecas=a,b` (só essas peças, GLB em bruto), `--saida=x.glb`, `--sem-glb`, `--liso` (sem texturas, para ver a forma). As texturas ficam em cache em `saida/texturas/` (fora do git); a primeira construção demora uns 15 minutos por causa delas, as seguintes c. 1,5 minutos.

## Os módulos (`pecas/`)

| Módulo | O que faz |
|---|---|
| `tracado.py` | Traçado marcado à mão sobre o LiDAR e a ortofoto: muralhas com cotas, merlões, guaritas, plantas dos edifícios, ala, muros |
| `base.py` | Geografia, leitura do LiDAR, malhas e exportação |
| `materiais.py` | Um material por elemento arquitetónico |
| `terreno.py` | Relevo composto, chão por classes, mar, rochedos, canteiros, base redonda |
| `arriba.py` | A arriba por volume talhado, as grutas e os rochedos |
| `natural.py` | Textura do solo natural, cor do mar, tufos, arbustos e pedras soltas |
| `muralhas.py`, `ponte.py`, `fortim.py`, `pavilhoes.py`, `fachadas.py`, `capela.py`, `vila.py` | As peças construídas, as casas e a vegetação |
| `acabamento.py` | Texturas fotográficas, cor por vértice e UV em metros |

## Como se fez

- **Relevo** (`terreno.compor`): fora da massa construída vale o MDT; em cima dos terraplenos, que o MDT atravessa por baixo, vale o MDS. Junto a cada muro o terreno é limpo dos dois lados, para o pano nascer direito.
- **Arriba** (`arriba.py`): o relevo passa a um campo de distâncias, com a encosta do LiDAR endireitada longe dos muros, e é talhado em células de 0,25 m como uma massa contínua (`talhe`): duas famílias de fendas inclinadas, a espaços de 2 a 7 m, separam panos de faces direitas que saem ou recuam; por cima vêm bancadas onduladas, lascas e rugosidade. As sete grutas (`GRUTAS`) estão nos sítios medidos na c07 e na c11, e a fenda do arco com mata-cães abre-se à parte. A superfície tira-se por cubos marchantes e simplifica-se para 114 mil triângulos. A menos de 1,6 m dos muros (2,8 m a poente) a rocha não sobe acima do relevo, para não tapar panos nem cunhais. A sombra das fendas e das grutas vai na cor por vértice. O chão por classes acaba numa linha corrida, 2 m para lá da beira (`recorte_arriba`), com uma saia de rocha por baixo que tapa as frestas. O desenho dos blocos é gerado, não é o real.
- **Solo natural** (`natural.solo_limpo`): a ortofoto de 2025 sem sombras, muros, copas, carros e tendas, preenchida com o chão limpo à volta, e passada a uma paleta de palha, oliva seca e terra, com o grão da erva do kit. O visor junta o grão de perto (`detalheChao`). A laje calcária tem relevo próprio longe dos muros.
- **Mar**: o turquesa sai da relação verde/azul da ortofoto, só com píxeis de água a mais de 4 m da costa.
- **Texturas** (`acabamento.py`): poucas imagens neutras (`old_stone_wall` nas muralhas, em mosaico de 8 m; `plastered_stone_wall`, `white_stucco`, `rock_face`, `stone_pathway`, `square_cobblestone`, `sandy_gravel`, madeira, ferro e telha da Poly Haven, CC0). Cada material dá-lhes a sua cor pelos vértices: o tom medido na vitrina, manchas largas, o pé escuro dos panos, o líquen ocre. Os panos altos são partidos em faixas de 1,6 m para a cor ter onde mudar. No Fortim a textura corre ao longo do arco; na ponte, os escorridos nascem na capa das guardas.
- **UV do Draco a 16 bits**: com 12, as fiadas partiam-se nos panos compridos.

## O que é medido e o que é estimado

Medido no LiDAR e na ortofoto: planta e cotas dos panos, terraplenos, pavilhões, torre, Fortim, tabuleiro da ponte e guaritas. Contado e medido nas fotografias: merlões, janelas, portas, arcos, frontispício da porta e sineira. Estimado: talude e espessura dos panos, interior do túnel, forma dos blocos da arriba, manchas do reboco e forma das árvores. As limitações completas estão em `src/data/maquetas/peniche.json`.

As fotografias que o autor do projeto mandou serviram só de referência; não estão no repositório.
