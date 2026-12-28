# Maqueta 3D do Forte de São Sebastião, Angra do Heroísmo (estado atual)

Versão 1.0 (23 dez. 2026), feita de raiz com o sistema de `pipeline/sistema/`; nada vem das versões 0.x. Fechou na **volta 3**: a volta 2 fez a lista da revisão 1 (pedra, guaritas, terceira varanda, buracos, portão, costa e bateria), e três arranjos finais: chão recolhido para dentro dos merlões do sul, pala do bloco norte e pedra dos panos.

Versão 1.1 (28 dez. 2026): muralha do mar refeita com duas fotografias do lado do mar enviadas ao projeto (`pecas/mar.py`), blocos negros dos baluartes mais legíveis ao longe, araucária fechada, anexo gradeado da Casa e canteiros de cascalho.

Gerada por código, à escala 1:1. Origem num ponto do recinto (38,651886 N, 27,211995 W; PTRA08 / UTM 26N 481553,4; 4278168,5), x para este, y para norte; no visor, −z é o norte. As cotas são altitudes. Base redonda com centro em (0; −20) e raio de 114 m; mar a 0,63 m.

## Como reconstruir

```sh
# 1. (só para refazer as medições) LiDAR de 2024 da ilha Terceira -> dados/lidar.npz, superficie.npz e orto.jpg
python pipeline/maquetas/sao-sebastiao-angra/lidar.py NUVEM.laz MDE.tif
# 2. rascunho em bruto, c. 5 s -> saida/rascunho.glb  (--so torres,portao para algumas peças)
python pipeline/maquetas/sao-sebastiao-angra/construir.py --rascunho
# 3. maqueta do site, c. 20 s -> public/maquetas/sao-sebastiao-angra/sao-sebastiao-angra.glb (Draco e WebP)
python pipeline/maquetas/sao-sebastiao-angra/construir.py
# 4. no GLB publicado, descodificado: chão sem buracos (raios verticais a cada 25 cm) e dentro dos muros, portão livre e portas das guaritas
python pipeline/maquetas/sao-sebastiao-angra/verificar_chao.py
# 5. construção, comprovações, vitrina e láminas da volta
python pipeline/sistema/volta.py sao-sebastiao-angra --volta 3
```

Os ficheiros de `dados/` estão no repositório; `saida/` não.

## Os módulos (`pecas/`)

| Módulo | O que faz |
|---|---|
| `planta.py` | O traçado: vértices da magistral, taludes, cotas do cordão e do parapeito, canhoneiras |
| `geo.py` | Malhas, prismas, faces com vãos recuados, telhados, exportação |
| `materiais.py`, `texturas.py` | Um material por elemento, com a cor medida na vitrina; imagens da Poly Haven recoloridas e desenhos periódicos, guardados em `saida/cache` (a primeira construção leva c. 5 min) |
| `muralhas.py` | Escarpas, cordão, parapeitos com capeamento, merlões e cunhais |
| `mar.py` | Muralha do mar: panos rebocados, nervuras, furos de drenagem, patamar, base de betão e sopé |
| `pisos.py` | Plataformas, adarves, rampas e escadas do forte |
| `torres.py` | As duas guaritas e a sineira |
| `portao.py` | Portão de Armas, armas reais, passagem abobadada e ponte |
| `casas.py` | Casa do Governador, casa da guarda e ala do óculo |
| `pousada.py` | Ala branca, bloco norte, terraços e rampa da garagem |
| `recinto.py` | Caminhos, lancis, praceta e pilar, escada vermelha, trincheira, piscina e tanque |
| `bateria.py` | Bateria baixa |
| `terreno.py`, `chao.py` | Relevo exterior, chão por classes, mar e base |
| `costa.py` | Blocos de basalto angulosos nas saliências da nuvem a 25 cm |
| `vegetacao.py` | Araucária em andares, árvores, canas, plantação em linhas, canteiros e ervas dos muros |
| `pormenores.py` | Mastro, sinos, fonte, apliques, mobiliário e lugares de estacionamento |
| `envolvente.py` | Cais, muros e edifícios vizinhos, em cinzento |

## Como se fez

- **Obras por construção.** Cada muro, piso e telhado é um volume de arestas retas sobre vértices medidos. O LiDAR deu cotas e serviu para conferir; nunca é a malha de uma obra.
- **A nuvem manda na planta.** A aérea quase zenital está desviada para nordeste em relação à nuvem: c. 0,55 m em x e 0,45 m em y ao nível do recinto, e até 1 m nas coberturas altas. O que foi traçado na aérea (caminhos, piscina, escadas) foi acertado por essa diferença. Quem voltar a medir na aérea tem de fazer o mesmo.
- **Muralhas.** Talude de 7 a 18 % medido em perfis e constante em cada pano, cordão redondo, parapeito vertical com capeamento. Dois panos quase no mesmo alinhamento têm de ter o mesmo talude, senão abre-se uma fenda no vértice.
- **Pisos.** Planos ajustados por mínimos quadrados aos pontos do solo de cada plataforma. As superfícies vizinhas sobrepõem-se alguns centímetros, para não haver frestas.
- **Cores.** O albedo escrito em `materiais.py` é mais escuro e saturado do que o alvo, porque a luz do visor (AgX) aclara e desbota. Mede-se sempre na vitrina, nas caixas do `condicoes.json`.
- **Imagens.** A UV vai em metros (`geo.uv_metros`): nas paredes corre com a horizontal e a cota; no pano e no parapeito, com a distância corrida desde o primeiro pano (`Pano.s0`), para não haver costuras. As linhas da imagem invertem-se antes de entrar no Blender.
- **Pedra.** `texturas.pano` desenha 20 × 10 m a 5 mm por píxel: pedras irregulares de c. 0,35 × 0,25 m, argamassa que as cobre mais ou menos conforme a zona, líquen em pintas de 2 a 10 cm e escorrências a pique. O contraste a 1–2 m tem de ficar baixo: é ele que, a 60 m, faz ler o pano como camuflado. A mesma imagem serve vários materiais (`PARTILHA`), cada um com o seu tom.
- **Zonas da pedra.** Na frente de terra, o pano e o parapeito vão aos quadrados de 1 m com cor por vértice (`muralhas.zona`), que multiplica a imagem: claro a meia altura, escuro no parapeito, no pé e junto ao portão, sem repetição. As linhas de nível são comuns aos panos vizinhos, para não abrir frestas. A cal quase branca está na imagem (`cal`).
- **Pedras negras.** Pedras angulosas e achatadas, metidas no pano (`muralhas.blocos_negros`), mais juntas do lado da cortina na face poente do NO, deslocadas e com falhas ao acaso; em grelha leem-se logo como padrão.
- **Compressão.** O Draco quantiza cada malha à parte e abre frestas entre peças do chão. `construir.py` usa 16 bits com `--quantization-volume scene`; não tirar.
- **Adarve do mar.** Roxo, como na aérea 01 (a mais recente e a única a pique). A foto 40, mais antiga e oblíqua, mostra-o como lajeado claro.
- **Terreno.** Só fora do forte: MDT suavizado e recortado pelo pé das muralhas, dividido em classes (relva, terra, estrada, passeio, rocha, água).

## Medidas principais (LiDAR 2024)

| Elemento | Medida |
|---|---|
| Portão | arco exterior de 2,28 m com fecho a 30,36 m; aro interior de 2,1 m com fecho a 30,1 m; abóbada de 2,6 m, escura até 7,2 m e ocre depois; soleira a 27,5 m; passagem de c. 13 m; eixo 18,54 m a nascente de V03 (a nuvem falha entre 17,36 e 19,73) |
| Ponte | tabuleiro a 27,53–27,60 m; guardas paralelas à normal da cortina, a 2,5 m uma da outra, com o alto a 28,18 m |
| Frente norte | cordão a 33,1 m; parapeito a 35,5–36,4 m |
| Guaritas | corpo de 2,3 m e cornija de 2,55 m; topos a 38,7 e 37,0 m; soleiras a 35,27 (NO) e 34,12 m (NE), porta livre em 0,65 × 1,5 m |
| Sineira | 4,8 × 5,4 m; topo a 35,1 m; aberta em cima (o LiDAR dá 32,1 m lá dentro) |
| Casa do Governador | beirado a 31,98 m; cumes a 33,52 e 33,44 m; calha comum a 32,2 m |
| Ala branca | 36,5 m; 9 vãos por piso a 3,95 m; platibanda a 31,8 m |
| Recinto | 26,6 m a norte, 25,2 m a sul; pilar até 35,15 m |
| Bateria baixa | terraplenos a 12,9 e 13,9 m; muro transversal em y ≈ −63 |

## Limites

- Precisão típica de 0,1 a 0,3 m em cota e 0,3 a 0,5 m em planta.
- Muralha do mar: a nuvem mostra sete recuos no pano de alvenaria (peitoril a 21,15 m) sem fotografia que os confirme; estão anotados em `mar.py` e não modelados.
- Dois degraus pequenos da mesma muralha, em (9; −36,5) e (20,5; −22,5), estão simplificados; os blocos da costa têm forma gerada.
- Os interiores não estão modelados, salvo a passagem do portão.
