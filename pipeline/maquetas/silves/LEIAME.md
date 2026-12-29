# Maqueta do Castelo e da Muralha de Silves (estado atual, 0.6)

Pedido do Tiago a 18 nov. 2026, pelo prompt-modelo v4 ("vamos fazer a maqueta do Castelo e Muralha de Silves… ao mais
ínfimo detalhe"). Âmbito: a alcáçova ao máximo detalhe, os troços da cerca da vila que sobrevivem com a Porta da
Cidade, a vila em cinzento e base redonda.

## Como se reconstrói

```
python pipeline/maquetas/silves/lidar.py PASTA      # PASTA com as 4 folhas MDT, MDS e LAZ da DGT
python pipeline/maquetas/silves/tracar.py           # dados/muralhas.json
python pipeline/maquetas/silves/recolher.py         # dados/fontes.json (OSM via Overture)
python pipeline/maquetas/silves/construir.py --vistas
python pipeline/maquetas/silves/visor_elementos.py  # elementos do JSON do visor
```

`dados/castelo.npz` (pontos do LiDAR à volta da alcáçova, 68 MB) não vai para o repositório: refaz-se com `lidar.py`.

Para rever só a forma: `construir.py --rascunho` (texturas fotográficas a 64 px, cerca de um minuto). O GLB publicado
faz-se sempre sem essa opção.

## Forma refeita (dez. 2026, condições em `refs/silves/condicoes.json`)

- `formas.py`: paredes furadas com vãos de profundidade real, arcos, nichos, merlões e frestas, com normais explícitas.
- `recinto.py`: polígonos do recinto traçados sobre a ortofoto de 2025 (casa de chá, espelho de água, roda, saibro,
  canteiros). `chao_tracar.py` faz o mesmo para o chão de fora e grava `dados/chao.json`.
- O que ficou da 0.2.2: planta, cotas e alturas dos panos e das torres, escavações e passadiços.
- Onde esta secção e as de baixo não concordarem (merlões, porta, casa da guarda), vale esta e o código.

## Acabamento da 0.3 (22 dez. 2026)

- **Pedra, um material por elemento** (`texturas.py`, tudo a partir da foto castle_wall_varriation, exceto os silhares):
  - `muro`: panos, em fiadas irregulares.
  - `cantaria_torre`: centro das torres. A imagem cobre 8 × 16 m e conta da soleira das ameias para baixo e do eixo da face
    para os lados (`uvc` em `torre_ret`). A argamassa avança dos bordos de cada pedra para dentro, mais no terço de cima e ao
    centro, menos no pé e junto aos cunhais (023, fa136, fa140).
  - `cunhal`: 16 fiadas de 0,30 m com silhares de 0,40–0,70 m. Os dentes da malha (`pedra.py`) entram um a três silhares na
    face, à sorte por torre e face, e acabam sempre numa junta da imagem (`JUNTAS`).
  - `cerca`, `cunhal_porta`, `muro_topo`, `reboco`, `taipa`, `cantaria_lisa`: Porta da Cidade, topos, taipa e aduelas.
- **Escorrências** por cor de vértice, só nas faces nascentes da menagem, do Centro e do Segredo.
- **Solo natural** (`solo_oliva.py`): um só material e uma só UV em todo o chão de erva. O ruído é calculado sobre o relevo (nas
  encostas, nos planos verticais) e o pormenor da ortofoto apaga-se acima de c. 45°, por isso nada estica nem há costuras. Os tons
  largos têm amplitude pequena: as manchas eram restos das sombras da ortofoto. O grão de perto é o do visor (`detalheChao`).
- **Terreiro norte** (`TXT.terreiro`): terra batida com lajes gastas e soltas (c092); as manchas largas vêm da cor por vértice.
- **Draco** com uma só grelha de posições para a cena (16 bits): com uma grelha por peça os bordos comuns do chão abriam fendas.
- Texturas em WebP com qualidade 69; GLB de c. 8 MB.

## Volta 2 (22 dez. 2026)

- **Jardim sul** (`jardim.py`, `recinto.py`), traçado na ortofoto e conferido na 038, na c092 e na 035: anel curvo de tijolo entre o
  terreiro oval e a plataforma do tanque, com três degraus concêntricos (LiDAR: 53,37 em cima, 52,76 em baixo); plataforma com quatro
  degraus a nascente e a sul e dois patamares largos; fonte redonda sem taça de pedra; escadaria em leque para o átrio; muretes,
  caleiras de seixo e sebes a seguir a curva. `JAR.niveis()` dá as cotas do terreno por baixo.
- **Esplanada sul**: gravilha fina sem juntas, numa superfície quadrática ajustada ao LiDAR (desvio médio de 7 cm).
- **Riscas dos panos**: a UV recomeçava em cada estação de 0,5 m e repetia sempre a mesma nesga de pedra. Agora corre seguida ao longo
  do pano (`s_f`, `s_d` em `pano`), com 8 m por imagem. Os recortes da foto dentro da imagem também deixaram de alinhar.
- **Merlões das torres** (`MERLOES_TORRE`, comprida/curta, cantos incluídos): menagem 9/6, Centro 7/5, Segredo 7/5, sueste 5/5, Mulheres 6/6,
  porta 4/3, norte 4/3, oeste 3/3, albarrã sueste 3/3, albarrã nordeste 3/3 com 4 a nascente. São 147 nas torres, contados nas fotografias
  (072, fa142, 046, fa134, fa136, fa146, fa151, 011, 000, 071, 020, HlbA-e-MT8I) e na nuvem do LiDAR. Nos panos são 132.
- **Janelas dos merlões e vãos em arco** passantes no pano sueste, junto à torre do Centro (046).
- **Guardas dos adarves** só no pano norte-oeste (005, 028, 071) e no sul-oeste (013, fb039, c079). Nos outros as fotografias mostram o
  bordo sem guarda.
- **Cerca**: `cerca_porta` a 20,72 m (os 24,37 da 0.2.2 vinham do telhado do torreão e da escada) e `norte_1` a 56,9 m (os 58,07 eram os
  merlões do arco). O pilar ocre fica liso (030).
- **Estátua** nas proporções da 023, **capeamento escuro** do murete de fora da Porta da Cidade (`capa_murete`, 087), **tufos** na face
  nascente da menagem (c072, objeto `torres_hera`) e **taipa** sem veio vertical.

## 0.4: cerca toda e Sé (23 dez. 2026)

- **Cerca** (`cerca.py`, `pedra_cerca.py`, dados em `dados/cerca.json`, medidos por `medir_cerca.py` na nuvem): troço a troço, com crista irregular.
  Alvo a poente: foto de drone do Tiago (só referência). Torre de canto SO, que faltava, em três faixas; pano poente; falha; `oeste_1` com merlões.
  A nascente, torre arredondada e muros de suporte das ruas. Quatro torres do OpenStreetMap não existem na nuvem e saíram: `sudoeste_1` antiga,
  `sudoeste_2`, `leste_1` e `leste_3`.
- **Sé** (`se.py`, `se_texturas.py`): só exterior, no grupo `Se`, no lugar do volume cinzento. A fachada sul das naves não tem foto e ficou lisa.
- `recortar_cidade.py PASTA` refaz `dados/cidade.npz` (nuvem da vila, fora do git), que o `medir_cerca.py` lê.
- `limpar_enterradas` tira as faces da cerca a mais de 15 cm debaixo do chão, depois de haver terreno.
- `visor_elementos.py` só refresca medidas e âncoras; os textos vivem no JSON (`--textos` repõe os do guião, mais antigos).
- Condições, revisões e fotografias: `/mnt/project-files/refs/silves/cidade-se/`. Notas: 7,0 e 10,0.

## 0.5: Porta da Traição e retoques (28 dez. 2026)

- **Porta da Traição** (`traicao.py`): fotografia do Tiago de dentro e nuvem do LiDAR. Pano `norte_diagonal` com 2,3 m de espessura (era 3,0), vão em arco,
  escada funda, muro de tijolo do terreiro, guarda de cabos e quatro degraus do adarve (57,5 → 58,3 m). Por fora não há foto: a face ficou sem vão.
- **Sé**: janelas do anexo sudeste na face sul (estavam na nascente), reboco caído, 16 pilaretes no lancil da ortofoto (lugar aproximado), silhares com mais
  ocre. `se_cal_norte` tem uma emissão leve: imita a luz refletida da praça, que o visor não tem.
- Moitas ao pé do pano poente, pé da torre SO com relevo, zimbros próprios (`se.zimbros`).
- O grupo `Se` conta para o enquadramento inicial (visor e vitrina).
- Condições e revisões: `/mnt/project-files/refs/silves/traicao/`. Notas: 7,0 e 10,0.
- Por melhorar: zimbros um pouco altos, xadrez da cabeceira regular de mais, bordo duro do reboco caído, um buraco redondo em falta sob os merlões da porta.

## 0.6: o que se viu no Street View (29 dez. 2026)

- **Porta da Traição por fora** (`traicao.py`): arco redondo de 1,25 m, fecho a 53,0 m, no eixo da porta de dentro. A face de fora desse troço
  faz-se de uma vez, para o vão poder abrir-se.
- **Cubelo norte** em alvenaria corrida, sem cunhais contrastados.
- **Fossa** a nascente do passadiço norte das escavações, com o passadiço `E` e guarda (`street_view.py`). Não se sabe o que é.
- **Rua da Porta do Sol** em escadaria (25 degraus, 31,3 → 35,3 m), com o muro de suporte do terraço a nascente.
- **Sé**: faixa cor de vinho por baixo da cimalha sul. Há uma janela alta que só se vê por dentro; por fora a parede não a mostra, por isso não se desenhou.
- Confirmado sem mudar: torres norte sem merlões, torre de canto SO, resto da parede sul da Sé. Não se veem da rua: Cisterna dos Cães, `oeste_2`, `sul_1`.
- Câmaras e notas: `/mnt/project-files/refs/silves/streetview-29dez/`. As capturas são só referência, nunca no git nem no site.

## Referencial

- Origem: centro da alcáçova, PT-TM06 E −27050, N −274940 (lat 37,191034, lon −8,437765). Não é a torre de menagem,
  que fica no canto norte (x 20, y 67).
- x para este, y para norte, z = altitude (m). No visor, −z é o norte.
- Base redonda de 245 m de raio centrada em (−110, −100): cobre a alcáçova e toda a cerca que sobrevive.

## Fontes

- DGT, LiDAR 2024, folhas 172025, 172026, 173025 e 173026 (o castelo fica no canto comum das quatro). A nuvem tem cor
  RGB: a ortofoto de conferência (`dados/orto_lidar.jpg`, 25 cm) vem do ponto mais alto de cada célula. O WMS da DGT
  não responde a partir do contentor (`ortofoto.py` fica como alternativa).
- OSM via Overture 2026-10-21.0: troços «city_wall» da cerca, torres da cerca, «Arcos da Porta de Loulé», nomes das
  torres da alcáçova (Menagem, Segredo, Mulheres, Centro, duas Albarrãs) e plantas dos edifícios.
- Wikimedia Commons com GPS (`/mnt/project-files/silves-maqueta/fotos-commons/`, `posicoes.txt`): 004 (adarve e
  merlões), 020 e 030 (albarrãs), 023 e 102 (porta e estátua, do largo a sudoeste), 101 (dentro do corredor da porta),
  081–083 (torres da cerca), 086–088 (Porta da Cidade, a poente). As fotos de Vitor Oliveira têm marca de água: só
  referência.
- Wikipédia: onze torres (duas albarrãs), ronda de c. 388 m, cisterna da Moura 20 × 16 × 7 m com quatro naves sobre
  doze colunas, cerca de taipa de 2,8 m forrada de grés, Porta da Cidade do século XIV.
- SIPA (n.º 1288): não respondeu nem pelo browser nem pelo contentor. Por consultar.

## Medidas (LiDAR)

- Panos (estação a cada 0,5 m): adarve 53,0–58,9 m, merlões c. 2 m acima do adarve, espessura 2,4–3,0 m.
- Torres (retângulo robusto das células altas, percentis 1,5–98,5): menagem 14,3 × 9,0 m, merlões 66,5 m; Segredo
  10,4 × 6,5; Mulheres 8,4 × 9,0; Centro 10,9 × 7,7; albarrã sueste 7,2 × 14,1 (torre + braço); albarrã nordeste
  6,7 × 6,5; torre da porta 5,6 × 6,1, merlões 59,5 m. O resto em `dados/medidas.json`.
- Casa da guarda: x −26,6..−11,4, y −71..−51,6, terraço 55,5–56, parapeito 57,5.
- Cisterna: extradorso das abóbadas a 52,4–53,6 m, abaixo do chão à volta (54–55 m).
- Porta da Cidade: torreão c. 20 × 11,6 m, terraço 32,5 m (parapeito 33,3), largo a poente c. 16 m.

## Decisões e hipóteses

- **Porta da alcáçova.** A foto 023 (do largo a sudoeste) mostra o arco à esquerda da torre da porta, recuado, com
  a estátua diante da torre; a foto 101 foi tirada dentro do corredor (x −20,5, y −62,3) a olhar para o arco. Daí: o
  arco está na face poente da casa da guarda e o corredor segue para nascente. A viragem a norte e a rampa até ao
  recinto (47,4 → 50,6 m) são hipótese (porta em cotovelo, como é típico das portas almóadas).
- **Albarrãs.** Os braços têm arco por baixo (fotos 020, 030 e a de Marty B no Commons). Largura do braço (3,0–3,2 m)
  e altura dos arcos estimadas.
- **Merlões.** Retangulares, c. 1,0 m com ameias de 0,5 m (fotos 004, 023, 076). Nos panos vão a passo constante; os das
  torres estão contados (ver Volta 2). Cada merlão tem uma seteira estreita nas duas faces (076), como vão escuro de 0,08 × 0,5 m.
- **Cerca.** Só os troços que o OSM regista. O topo é o LiDAR (mediana em 7 m, em patamares, nunca menos de 1,5 m
  acima do chão de dentro): onde há casas encostadas pode ser a altura dos telhados. Sem merlões (as fotos dos troços
  e das torres da vila não os mostram). Torres da cerca com embasamento de grés e taipa à vista (081–083).
- **Porta da Cidade.** Arco alto e estreito na face poente, por baixo da janela norte (2,6 m de vão, c. 8 m ao fecho;
  foto 086), duas janelas de sacada com moldura branca e guarda de ferro, sem merlões. A passagem em cotovelo para
  norte é hipótese.
- **Escada do adarve.** A da foto 004 está no pano norte-oeste (o GPS da foto cai no pano nordeste, onde o LiDAR é
  plano): 22 degraus de 53,4 a 57,8 m com patamar a 55,6 m, faixa de 1,9 m junto ao muro (LiDAR).
- **Contradição.** A Wikipédia fala em onze torres; o LiDAR dá dez torres retangulares mais a casa da guarda, que
  conta como a décima primeira.

## Versão 0.2 (23 nov. 2026)

- **Escavações do Palácio das Varandas.** Os muros saem do LiDAR: relevo local (superfície menos a abertura de
  17 × 17 células) entre 0,35 e 2,2 m, só a crista, só onde a densidade é alta (zona escavada a sudeste do recinto),
  sem relva nem copas. Os polígonos são esquadriados pelo retângulo mínimo. Os passadiços (cinzento-azulado no
  ortofoto) têm estrado, prumos e guarda. 35 muros em c. 184 m². As plantas dos compartimentos são aproximadas.
- **Cisterna da Moura.** Abóbadas e bordo em vermelho, como nas fotos 053–055. O bordo segue o terreno aresta a aresta
  (murete a c. 54 m).
- **Chão do recinto.** Material lido no ortofoto em janelas de 5 × 5: saibro claro, lajeado de grés, relva e terra.
  Palmeiras onde o LiDAR dá copas pequenas e altas dentro da alcáçova.
- **Torre de menagem.** Porta em arco quebrado na face virada ao recinto (soleira 55,5 m, medida no LiDAR). As pontas
  dos panos prolongam-se pelo eixo até entrarem na torre, para não ficar fresta (vista `f046_menagem`).
- **Porta da alcáçova.** Aduelas de grés no arco exterior e um segundo arco, mais estreito, recuado (foto 101).
- **Porta da Cidade (revista a 23 nov., depois da crítica do Tiago).** A superfície LiDAR de 25 cm e as fotos 086–088
  mostram dois corpos. O corpo sul (u 0–11, janela de sul) sobe a 33,0 m em platibanda lisa, com telhado escondido
  (cume 34,0 m). O corpo norte (u 11–19, arco e janela de norte) é mais baixo e tem telhado de quatro águas à vista
  (beirado 31,8 m, cume 33,8 m). A varanda corrida a 26,9 m vai do terraço norte até à janela de norte (LiDAR:
  26,9–27,9 m a 1 m da face). A escada (37 degraus desde 19,4 m) assenta na cerca, que desce com ela para poente: do
  largo vê-se a pedra da cerca (088), do lado da vila o murete amarelo (087). O desenho das águas é hipótese.
- **Texturas (23 nov.).** Muros e torres com a foto castle_wall_varriation (blocos retangulares em fiadas irregulares,
  como nas fotos 046, 053 e 060), recolorida para o grés medido nas fotos ao sol, sem as pintas de líquen. Chão de
  terra ocre (dry_ground_rocks) e saibro (gravelly_sand), em vez da cor lisa rosada da 0.2. Fotos Poly Haven, CC0.

- **Escavações (24 nov., depois da crítica do Tiago à falta do passadiço).** Quatro passadiços de tábuas traçados à
  mão no ortofotomapa (faixas de tabuado, c. 54 m no total): A sai do pé do pano sul para norte até um patamar
  (x 10–15,6; y −28,2 a −22), B desce para sueste, C sobe para nordeste e D segue para norte. Cota do tabuado tirada da
  superfície LiDAR ao longo do eixo, filtrada (`perfil_passadico`); o chão fica 8 cm abaixo da tábua até 1 m para cada
  lado. Prumos até ao fundo e guarda de corrimão e três cabos só onde o lado cai mais de 0,5 m (foto 060). As ruínas
  são agora muros direitos de 0,6 m: cristas da superfície (filtro de Sato), esqueleto e retas de Hough
  (`muros_lineares.py`), cortadas em troços de c. 1 m com o topo medido; sem sobreposições nos cruzamentos. Cada
  compartimento fechado tem chão plano (percentil 40 do fundo). No muro mais alto (c. 2,8 m), a janela geminada de
  estuque branco com dois arcos de ferradura (foto 061). Vistas `f060_escavacoes` e `f061_ruinas`, das posições das fotos.

## Por fazer / por confirmar

- Cisterna dos Cães: sem fotografias, não se desenhou.
- Vegetação a escorrer nos panos (fa140).
- Confirmar no SIPA as datas e o traçado da porta em cotovelo; contar os merlões dos panos oeste e norte.
