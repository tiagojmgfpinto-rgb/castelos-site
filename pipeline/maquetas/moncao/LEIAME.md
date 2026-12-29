# Maqueta 3D da Fortaleza de Monção (estado atual)

Versão 1.0 (dezembro de 2026). Gerada por código, à escala 1:1 e georreferenciada (origem no centro das linhas de muralha do OSM, 42.07785, −8.48020; x para este, y para norte; no visor, −z é o norte; as cotas são altitudes). Abrange a vila dentro dos baluartes, os fossos, a frente do rio e uma faixa do Minho (68 ha). O relevo, o traçado dos panos, as cotas, as alturas e as pegadas são medidos no LiDAR da DGT de 2025. Segue o método das maquetas de Valença e de Peniche.

## Como reconstruir

```sh
# 1. muralhas, portas, edifícios, ruas e usos do solo do OSM (via Overture Maps) -> dados/fontes.json
pip install pyarrow shapely
python pipeline/maquetas/moncao/recolher.py

# 2. LiDAR da DGT -> dados/lidar.npz, dados/casas.json e dados/orto.jpg
#    Do Centro de Dados da DGT (cdd.dgterritorio.gov.pt), para uma pasta:
#    MDT-50cm e MDS-50cm das folhas 170568 e 171568 (2025) e a nuvem de pontos LO-170568 e LO-171568.
pip install rasterio pyproj scipy pillow "laspy[lazrs]" numpy
python pipeline/maquetas/moncao/lidar.py PASTA

# 2b. ortofotomapa da DGT (OrtoSat 2023, WMS ortos.dgterritorio.gov.pt) -> dados/ortofoto.jpg (25 cm)
python pipeline/maquetas/moncao/ortofoto.py

# 2c. base redonda: alarga lidar.npz, casas.json e orto.jpg com a nuvem (LO-170568 e LO-171568)
python pipeline/maquetas/moncao/lidar_alargar.py PASTA

# 3. muralhas traçadas à mão, com as cotas medidas na nuvem -> dados/muralhas.json e dados/terrapleno.npz
python pipeline/maquetas/moncao/tracado.py GRELHAS.npz BAIXO.npz

# 3b. classes do chão (proposta pela cor do LiDAR + correções à mão) -> dados/chao.json
python pipeline/maquetas/moncao/chao.py

# 4. maqueta em Blender (módulo bpy) -> public/maquetas/moncao/moncao.glb (Draco) e capa.jpg
pip install bpy==5.2.3 numpy scipy shapely   # Python 3.13
python pipeline/maquetas/moncao/construir.py --vistas

# 4b. ensaio rápido (30 s, sem Draco) e verificação do chão junto aos muros
python pipeline/maquetas/moncao/construir.py --rascunho     # -> saida/moncao-bruto.glb
python pipeline/maquetas/moncao/verificar_chao.py

# 5. imagens da ficha (ortoimagem e relevo) -> public/imagens/moncao/
python pipeline/maquetas/moncao/imagens.py
```

Os ficheiros de `dados/` estão no repositório, por isso os passos 1 a 3 só são precisos para refazer as medições.
O `bpy` do PyPI não traz o Draco: o script comprime o GLB com `npx @gltf-transform/cli draco` (é preciso Node).
Opções do `construir.py`: `--sem-glb`, `--vistas`, `--so=a,b`, `--sufixo=x`, `--amostras=N`, como em Valença.

## A 1.0

- **Base** redonda (centro −45, 0; raio 465 m). A margem galega que entra no círculo não tem LiDAR: é baixa e plana, com as árvores onde a ortofoto mostra mata.
- **Muralhas**: cada linha está em `tracado.py`, com os vértices nos cantos e as cotas lidas na nuvem; `pecas/muralhas.py` faz um plano por segmento, com cunhais em mitra, cordão, parapeito com capa e segunda linha. Os muros de socalco e de estrada (`SO`) ficam sem cordão nem parapeito. Tabelas dos panos e das guaritas: `refs/moncao/volta1/`.
- **Guaritas**: 16 (`muralhas.GUARITAS` mais a do Rosal). A 0.9 punha uma em cada ângulo saliente e tinha 24 que ninguém provava.
- **Portas, igrejas, guaritas e ponte**: em `pecas/`, com as medidas tiradas das fotografias e a escala do LiDAR (secção abaixo).
- **Corte da EN202**: na nuvem os muros dos dois lados estão a x −67,5 e −49; o vão entre encontros (9,6 m) vem da proporção na fotografia 49. O muro de poente dobra no canto (−69,3; −134,5), por trás da correnteza de casas (`casa_correnteza`, beirado a 33,6 m).
- **Pedra** (`pecas/pedra.py`): alvenaria irregular desenhada pedra a pedra em 7 m, com a face de cada pedra tirada da fotografia `rock_01` (Poly Haven, CC0), em dois tons (`rosal` e `norte`). A cantaria passa por `patina` (nódoas, ferrugem, líquen, covas), e em `arq.Peca` cada peça tem o seu tom e o seu pedaço da textura; por baixo das cornijas há escorridos (`Peca.escorridos`, transparência).
- **Chão**: `pecas/natural.py` traça à mão ruas, estacionamentos, praças, saibro e caminhos; o solo natural (`pecas/solo_natural.py`) é uma só textura com a ortofoto de 2025 limpa de sombras, copas, carros e telhados e recolorida. Pavimento em ladeira a mais de 35° passa a relva (`natural.sem_ladeiras`). O adro da Matriz tem lajes grandes em várias direções (`pedra.lajes_adro`).
- **Árvores** (`pecas/arvoredo.py`): posição, altura e copa da nuvem, com as copas do kit; ao longe são mais leves.
- **Verificações**: `verificar_chao.py` (buracos, faixa dos muros, túneis e chão por cima das capas; aceita um GLB sem Draco), `verificar_publicado.py` (o GLB publicado contra o bruto) e `pipeline/sistema/tecnico.py`. `base.podar_enterradas` tira os bocados que ficam inteiros debaixo do chão.
- `tracar.py`, `pontos.py` e `dados/superficie.npz` são da 0.9; `dados/escarpas.json` ainda serve ao `tracado.py` para um socalco do rio.

## O que é estimativa

- Não há fotografias do chão das frentes sul, sudeste e nascente. Em Salvaterra, por dentro, a ombreira sul não se vê na fotografia 35: é igual à outra.
- Quatro guaritas (G13, G15, G19 e N3) só têm a ortofoto por prova.
- O muro RDe (terrapleno do Rosal, lado da vila) está tapado pelas casas; o desnível é da nuvem, a face é estimada.
- As silvas entre o caminho do rio e a água (`arvoredo._silvado`) estão nas manchas escuras da ortofoto; a altura (2 a 3 m) é estimada.
- O pinheiro manso do Rosal (fotografias 20 a 23) não entra: já não existe na fotografia 83 (março de 2024) nem na ortofoto e na nuvem de 2025.
- O reboco da frente norte da Misericórdia (`reboco_sombra`) tem um pouco de luz própria, porque a luz do visor lhe chega rasante e o branco lia-se cinzento.
- O rio é um plano a 3,0 m; a obra de 2025 a sul do baluarte poente e as tendas da feira não entram.

## Fotografias

As fotografias de referência (blogues e Google Maps) são de terceiros: serviram para as cores e as formas e não estão no repositório nem na ficha.

## Peças de arquitetura (volta 1, dezembro de 2026)

Guaritas, portas, igrejas e ponte da EN202 estão em `pecas/` (`arq.py` tem os materiais e as formas comuns). Provam-se sem o resto da
maqueta com `ver_pecas.py --so=guaritas,portas,igrejas,en202 --saida=/tmp/pecas.glb` e a vitrina. O `construir.py` chama, por ordem:
`arq.ligar` e `arq.materiais`; `portas.ajustar(PORTAS, ESC)` antes das escarpas (posições medidas, panos e001, e002 e e011);
`portas.terreno` e `portas.recortes` em `construir_terreno`; e o `construir` de cada módulo, que devolve as zonas sem casas nem árvores.

## A 1.1 (28 de dezembro de 2026)

- **Salvaterra por dentro** (`portas._salvaterra_dentro`, `portas.salvaterra_rua`): fotografia 35, enviada pelo Tiago (Street View). A câmara foi resolvida com o arco, a face de dentro do pano, o caminho de ronda e a casa na nuvem. Boca retangular (verga a 37,35 m), ombreiras a abrir, teto direito, rasgos do remate abertos para a passagem; murete com relva e passeio de lajes na rua. O pano solto tem o vão de dentro diferente do de fora (`muralhas._arco`, chave `dentro`), e o caminho de ronda desce com a nuvem (`ADARVE_LIVRE`).
- **EN202 a poente** (`pecas/avenida.py`): rotunda oval, braços, canteiros e passadeiras sobre a ortofoto. As riscas são uma classe de chão própria (`marcas`), cosida na malha depois de alisar.
- **Rampa a nascente** (`natural.RAMPA_NE`): o chão entre os muros S051 e S051b, que antes era uma vala entre duas capas finas.
- Porta de vidro do Rosal por dentro, cimalhas de Salvaterra em face inclinada (`portas._cimalha`) e relva dos topos sem manchas largas na textura (faziam riscas na diagonal ao repetir).

## A 1.2 (29 de dezembro de 2026)

Pedido do Tiago: ver no Street View as muralhas a sul e a nascente, que até aqui só tinham LiDAR e ortofoto. O que mudou:

- `sapatas.py` mede na nuvem o embasamento saliente do pé das muralhas (cortina e baluarte sul, cortina sudeste; ressalto estreito no baluarte sudeste) e grava `dados/sapatas.json`; `pecas/muralhas.py` (`sapatas`, `_chao_das_sapatas`) modela-o e baixa o chão, que o MDT fazia subir em rampa por cima dele.
- Saíram as guaritas G15 (366, 61) e N3 (310, −119): não existem.
- Reduto sul (`St`): cordão a 0,5 m do topo, que sobe em rampa até ao baluarte; `zc` passou a poder ser uma lista por estação.
- `TOM` em `pecas/muralhas.py`: tom da pedra por pano, só nas frentes sudeste e nascente.
- `natural.CALCADA_SV`, `RELVA_SE`, `PASSEIO_E` e `TALUDE_E`: calçada em vez de asfalto a sul e a nascente, relva ao pé do baluarte sudeste e talude de terra na Av. das Caldas.
