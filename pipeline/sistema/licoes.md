# Lições acumuladas

O que aprendemos com as maquetas anteriores e com as críticas do Tiago. Todos os papéis leem isto antes de começar; o revisor transforma em condições graves as que se aplicam ao castelo. O coordenador acrescenta aqui, no fim de cada castelo, o que o `registo.md` mostrou (com data e castelo).

## Regras do Tiago

- **Só com ordem.** Nunca começar uma maqueta sem ordem explícita do Tiago (9 nov. 2026).
- **Não estragar o que está feito.** Realismo sim, mas não mudar a forma do que ele já aprovou (merlões, muros, casas, telhados); só corrigir bugs das estruturas (dentes de serra, picos, peças a flutuar, buracos). Mudar formas só com licença dele e troço a troço (Penela, 25 nov. 2026: merlões "rústicos", panos deformados e beirados foram lidos como estragar e revertidos).
- **Fasquia.** A mesma qualidade do castillos.site, "maqueta a maqueta, metro a metro"; alvo: Guadalupe (25 nov. 2026).
- **Envolvente a cinzento.** Casas da envolvente em cinzento neutro e volumes simples, mesmo copiando o modelo de texturas do castillos, que as texturiza (2 e 25 nov. 2026). Torres de granito com cor de granito.
- **Base redonda**, não recortada pelo traçado (Almeida, 10 nov. 2026).
- **Detalhe dos monumentos principais** ao nível do claustro do Paço dos Duques (Guimarães, PR #12): arcarias, colunas, capitéis, alpendres.
- **Blender e SketchUp** sempre que possível; maquetas com scripts Python no Blender, escala 1:1, a partir de plantas, ortofotos e fotografias (23–24 nov. 2026). Ver a recomendação sobre three.js no LEIAME.
- **Fotos do Tiago** vão para a galeria da ficha, sem as que têm marca de água alheia.

## Erros já criticados (procurar sempre)

- Muralha que vira escarpa rochosa ou rampa (Peniche, Monção).
- Porta tapada, vão preto opaco, ou a muralha "caída" por cima da porta.
- Torre diferente das fotos (forma, número de pisos, remate).
- Fachada orientada ao contrário (Monção 0.1: a Misericórdia).
- Árvores do LiDAR a atravessar o monumento (Braga).
- Chão com a ortofoto drapeada como textura (rejeitado a 24 nov. 2026): o chão faz-se por classes nítidas (asfalto, calçada, lajeado, escadas, saibro, terra, rocha, relva, erva, mato, água), com as calçadas e lajes só por correções traçadas à mão e confirmadas no Street View.
- Muros que não assentam no LiDAR; telhados fora da grelha do edifício.
- Texturas de pedra que repetem em faixas (3,2 m por repetição a 324 px/m em Penela 0.8); o castillos usa 6–8 m por repetição.

## Método que funcionou

- Confirmar muralhas, portas, torres e fachadas no **Street View** e nas ortofotos antes de entregar (2 nov. 2026).
- Coordenadas do edifício, não da vila; as coordenadas SIPA às vezes estão deslocadas.
- LiDAR 2024/2025 da DGT: classe 6 (edifícios) dá as muralhas em muitas folhas, mas não em todas (Castro Laboreiro, Monção: classes 1/2); a ortofoto não é verdadeira-orto (os telhados aparecem deslocados uns metros).
- Cor da pedra medida em fotos a pleno sol; texturas fotográficas Poly Haven (CC0) com a cor média do monumento (`kit/fotos.py`), créditos em `medidas.json`.
- Um material por elemento arquitetónico (Guadalupe tem 73): cunhais em silharia, vãos recuados escuros, capa dos merlões, frisos claros, cumeeiras, arcos em sombra. É isso que dá o "detalhe" mais do que triângulos soltos.
- Draco + WebP nos GLB (`kit/webp.py`).

## Lições por castelo

(O coordenador acrescenta aqui depois de cada castelo feito com o sistema.)

### Guimarães 0.11 (2–3 dez. 2026, PR #138, nota 9,5)

- As câmaras que o revisor escreve são indicativas: antes de congelar, o modelador afina-as sobre a maqueta publicada (pontos-chave reprojetados, erro de 3 a 12 px) e o coordenador recongela só câmaras, recortes e caixas de amostra. Poupa uma volta inteira de láminas desalinhadas.
- Sem browser ligado, o Google Maps em modo headless dá ecrã preto: o Street View só se faz com o Chrome do Tiago. Pedir-lho logo no início, com as faces que faltam.
- As "fotos do Tiago" antigas de uma maqueta podem ser renders da própria maqueta: conferir uma a uma antes de as contar como cobertura.
- `recalc_face_normals` em paredes com vãos vira tiras soltas para dentro (faixas e manchas na textura): deixar as faces dos vãos fora do recálculo.
- Um material novo que substitui um texturado tem de manter a textura (o pedestal liso foi a única regressão da revisão 2).
- No ponto de controlo, olhar os recortes de perto (`*_perto*.jpg`) e não só a lámina inteira: as frestas a mais da menagem e os penedos facetados já se viam ali.
- O modelador deve passar cada palavra da condição grave para o autoexame: o talude da menagem, a escadaria da igreja e os materiais enumerados na G21 ficaram esquecidos na volta 1.
- A conta esgotou o limite de 5 h duas vezes e o contentor reiniciou duas vezes: o coordenador faz commit e push do trabalho do modelador em cada paragem, para não se perder.

### Melgaço 0.6 (8–9 dez. 2026, nota 10,0)

- Câmaras de chão afinadas só com pontos quase coplanares (só a porta) fogem para perto e veem o pano de topo: juntar pontos a outra profundidade (a linha do topo do muro). Prender o olho a um sítio onde um fotógrafo pode estar.
- Uma foto de crepúsculo tirada de longe não fechou com nenhuma câmara e foi retirada: escolher vistas de controlo com pontos inequívocos e luz de dia.
- Antes de afinar, identificar cada elemento da foto (o "arco" da foto 60 não era o postigo NE, era um vão junto à torre pentagonal).
- Escrever nas condições a estação de referência do chão (relva de inverno ou terra seca de verão): o revisor 1 pediu o contrário da G16.
- O limite de 5 h da conta cortou três agentes a meio: commit e push em cada paragem.

### Lindoso 0.10 (16–17 dez. 2026, nota 9,5)

- As caixas de amostra das cores escolhem-se em faces ao sol na luz do visor e sobre o material certo: a M02 caiu numa face à sombra (ΔE 21 com o albedo certo) e a M06 em erva. Conferir cada caixa na lámina antes de congelar.
- O `volta.py` apaga `volta<N>/forma/` (e `completa/`) a cada corrida: não guardar lá nada à mão.
- Alargar a base redonda para caber o conjunto (63 espigueiros) obrigou a alargar o `lidar.npz` com a nuvem de pontos (`lidar_alargar.py`): ver o raio necessário logo na investigação.
- Solo da ortofoto nas encostas acima de 40°: segundo material com UV ao longo da encosta (`chao_encosta`), em vez de esticar a UV de cima.
- O limite de 5 h cortou quatro modeladores: commit e push em cada paragem.

### Silves 0.3 (22 dez. 2026, nota 10,0)

- Identificar a torre de cada foto pelo fundo e pela vizinhança antes de escrever as condições: a 046 comparava a menagem com a torre do Centro, e o "pilar ocre da albarrã nordeste" era a torre da cerca ao lado do Segredo.
- Dizer nas condições que merlões podem mudar. O modelador mudou a contagem de sete torres sem prova escrita; a revisão apanhou-o e a volta 2 fez-se com uma tabela torre a torre (face, foto, número).
- Pedra em dois tons com manchas grandes lê-se como camuflado ao longe, tal como a relva: grão do tamanho da pedra e transição suave. Ver sempre a vista aérea, não só o recorte de perto.
- UV que recomeça em cada troço do pano dá riscas horizontais: correr o comprimento seguido ao longo do pano.
- As vistas de controlo com a vegetação oculta não mostram o jardim: pedir vistas extra com tudo visível.
- `tecnico.py` amostrava pontos ao acaso e o mesmo GLB ora passava ora não: o contacto entre peças mede-se agora por distância exata.
- O limite de 5 h cortou o modelador e o revisor; os commits a cada passo e a `revisao.json` já gravada evitaram repetir trabalho.

### Peniche 1.0 (22–23 dez. 2026, nota 10,0)

- Buracos no chão ao pé dos muros (47, c. 133 m²) passaram no `tecnico.py` e só o revisor os viu: lançar raios verticais numa grelha fina sobre o GLB antes de entregar (`pipeline/maquetas/peniche/verificar_chao.py` serve de modelo).
- Arriba: um volume contínuo com fendas e bancadas. Os blocos soltos encostados leem-se como caixotes e obrigaram a refazer.
- Obras recentes mudam cores (a ponte e a capela passaram de amarelo a branco em 2026): comparar as datas das fotografias na investigação e perguntar logo ao Tiago qual o estado a mostrar.
- Fiadas de juntas claras numa textura de muralha repetem-se em faixas ao longe: ver os panos compridos de longe antes da revisão.
- Caixas de amostra outra vez em faces viradas a norte, à sombra na luz do visor: conferi-las antes de congelar (já vinha do Lindoso).

### Silves 0.4 (cerca toda e Sé, 23 dez. 2026, nota 10,0)

- Torres e muralhas do OpenStreetMap não são prova: quatro torres não existiam na nuvem e faltavam duas que existem. Conferir cada uma na nuvem de pontos e na ortofoto antes de a modelar ou de a apagar.
- As notas do coordenador também erram (uma torre dada como falsa existia): o modelador confirma na nuvem e o coordenador recongela com o motivo escrito.
- Dois modeladores ao mesmo tempo, cada um no seu módulo e na sua worktree, resultou; o único conflito foi no `construir.py`.
- Peças debaixo do chão: tirar primeiro as faces fundas (mais de 15 cm) e só depois as ilhas, senão o Draco solta lascas e o `tecnico.py` reprova.
- Caixa de cor à sombra mais uma vez (M01): o revisor viu a pedra clara de mais ao sol com a caixa oficial a passar.

### São Sebastião de Angra 1.0 (de raiz, 23 dez. 2026, nota 10,0)

- Uma aérea quase zenital ortorretificada com a nuvem (erro visual abaixo de 0,5 m) dá a planta de tudo o que o LiDAR confunde: caminhos, piscina, palas, canhoneiras. Só para traçar, nunca no git.
- Câmaras resolvidas só com pontos do plano da muralha enganam: usar pontos a várias profundidades (V05, V06 e V07 tiveram de ser recongeladas e uma caixa de cor caía na relva).
- Medir os buracos no GLB publicado, já descodificado: a compressão abriu 41 frestas que o ficheiro bruto não tinha (`verificar_chao.py` já o faz por omissão nesta maqueta).
- O chão do recinto atravessava a face de fora da muralha do mar e escapou à revisão 1: lançar também raios horizontais de fora para dentro em todo o perímetro.
- Pedras salientes postas em grelha leem-se como padrão: posição, tamanho e densidade irregulares, e formas angulosas (as redondas parecem seixos).

### Almeida 0.9 (23 dez. 2026, nota 10,0)

- Correr o `verificar_chao.py` até dar zero antes da revisão 1: o `tecnico.py` não vê frestas entre classes de chão (eram 1641 raios em buracos). A cura foi na origem: posições em 16 bits numa grelha comum a todas as malhas.
- `volta.py --sem-construir` mede o técnico no GLB publicado, já arredondado pelo Draco, e pode reprovar peças que o bruto passa (pátios rebaixados, triângulos de 1 cm²). O técnico oficial é o do bruto; o outro serve para ir ver.
- Quando se encosta um cunhal ao vértice da ortofoto, o pano vizinho roda até 1 m em planta: medir a face contra a versão anterior e contra a ortofoto, e escrever o motivo.
- Guaritas: contar as que a nuvem prova, uma a uma. Das 22 da 0.8 só 7 existiam nos ângulos, e faltavam 2.
- Forro de um túnel com o mesmo raio do vão do frontispício dá triângulos escuros a piscar na abóbada: dar-lhe mais 3 cm.
- Conferir contra a ortofoto as coordenadas das tabelas das condições antes de congelar (duas guaritas estavam 12 m ao lado).

### Monção 1.0 (24 dez. 2026, nota 10,0)

- A fotografia mais bonita pode já não valer: o pinheiro por cima da Porta do Rosal estava em quatro fotografias e nas notas do coordenador, mas não na de março de 2024 nem na ortofoto de 2025. Antes de escrever uma árvore ou uma casa nas condições, ver a data das fotografias e procurá-la na ortofoto e na nuvem.
- Classificar os panos herdados um a um antes de refazer: 82 dos 143 «panos de muralha» da 0.9 eram socalcos, taludes ou paredes de prédios, e só 8 das 25 guaritas tinham prova segura.
- Quando a geometria muda, as caixas de cor antigas apanham céu, postes e telha. O coordenador confere cada caixa nova na imagem: duas das nove propostas pelo modelador mediam a parede de outra casa ou só a nesga mais clara da pedra.
- O chão pode passar por cima dos muros sem abrir buraco nenhum. O `verificar_chao.py` de Monção mede também os topos dos muros; incluir nele todos os muros, mesmo os que são peças à parte (o muro curvo de Salvaterra escapou às duas voltas).
- Fiadas finas acrescentadas até ao fim de um pano largo passam para lá da mitra do canto e o topo dobra sobre si: acabar antes da mitra e olhar para as «costas» no `verificar_chao.py`, que subiram de 22 para 45.
- O `tecnico.py` corrido no GLB publicado dá falsos defeitos, porque o Draco separa os vértices das costuras. `verificar_publicado.py` compara peça a peça com o bruto.
- O `volta.py` passa dos 10 minutos: correr em segundo plano e sem limite de tempo apertado.

### Valença 0.8 (24 dez. 2026, nota 9,5)

- Confirmar na nuvem e nas fotografias onde está cada porta antes de lhe mexer: a da Gaviarra estava 22 m ao lado do sítio certo desde a primeira versão, em cima de um portal pequeno.
- A terra dos parapeitos entre canhoneiras faz picos e lâminas que nem o `tecnico.py` nem as láminas de longe mostram: só o revisor os viu, de perto (nota 7,0). `verificar_agulhas.py` conta-os; correr antes da revisão 1.
- Alisar essa terra traz outro defeito: o pé dos panos ondula (falsa-braga sul) e os muretes das canhoneiras ficam em arco quando nas fotografias são retos. Alisar só entre obras e deixar os topos e os pés dos muros com cota própria.
- As câmaras ao nível do chão ajustam-se com pontos da fotografia antes de congelar: cinco das doze estavam erradas e obrigaram a um segundo congelamento.
- Antes de mandar tirar um elemento, o coordenador vê a fotografia da própria vista: a faixa de lajes da calçada do Meio foi retirada por engano e teve de voltar.
- A alvenaria de foto com pedras arredondadas lê-se como seixo. Medir a cor não chega: comparar também a forma das pedras de perto, e ver se a textura se repete num pano largo.
- Os agentes longos podem ser cortados pelo limite de uso: commit por peça e uma nota de estado, para o seguinte continuar sem refazer.

### Castro Laboreiro 1.0 (25 a 28 dez. 2026, nota 10,0)

- Identificar cada porta pelo que se vê por trás dela (a vila fica a norte): a 0.10 tinha juntado numa só a Porta do Sol e a Porta da Traição, a partir de fotografias com nomes errados.
- Procurar no modelo de superfície as copas encostadas aos muros: um «bloco de muralha» da 0.10 era uma árvore.
- Resolver as câmaras contra a nuvem LiDAR antes de congelar e traçar os muros por fotogrametria: as três vistas mal postas da 0.10 escondiam c. 100 m de muro que nenhuma fotografia mostra.
- Um topo de muro em declive quantizado por fiadas lê-se como escadaria nas aéreas, mesmo cumprindo a condição «degraus nos desníveis». Onde o declive é suave, desfazer cada desnível ao longo do patamar e cortar as pedras de bordo à mesma linha.
- Nota 10,0 não quer dizer sem defeitos: ler as observações do revisor e corrigir as que se veem de longe antes de publicar.
- Ao mexer no coroamento, ver logo de perto os sítios onde o muro muda de largura e os panos que não se queria mudar (a primeira tentativa entortou pedras no muro entre recintos).
- As plantas por instâncias (`EXT_mesh_gpu_instancing`) abrem bem no visor do site e poupam peso; ficam no elemento «vegetacao», que não conta para tapar as placas.
- O mato junto à orla precisa do mesmo limite de raio que o resto: 15 pés saíam da peana e o `tecnico.py` reprovou.

### Almeida 0.10 (28 dez. 2026)

- Um polígono do OSM com nome e etiqueta de edifício pode ser o contorno de uma obra: a «casa» que atravessava o parapeito do revelim norte era o próprio revelim. Comparar cada edifício isolado com o MDS (altura acima do MDT) antes de o extrudir.
- O MDT de 50 cm alisa as valas com menos de 1 m: a alvenaria que as forra fica acima da terra e lê-se como pedra solta. Medir o perfil ao lado da vala, repor a terra e cortar a vala dentro da grossura da pedra.
- «Sem fotografia, fica maciço» acertou na ponte mas não no arco. A fotografia do Tiago resolveu em minutos o que a pesquisa não encontrou: dizer-lhe cedo e com precisão que fotografia falta.
- Uma fotografia pedida para uma coisa mostra outras: a das canhoneiras tinha a porta do passadiço na ponte de São Francisco.

### São Sebastião de Angra 1.1 (muralha do mar, 28 dez. 2026, nota 10,0)

- Uma face sem fotografia saiu errada mesmo com nota 10: a muralha do mar era um pano único e tinha nervuras, panos rebocados e uma base de betão. As condições não a cobriam. Pedir logo ao Tiago as fotografias das faces em falta e dizer na entrega quais são.
- A nuvem já tinha a resposta: perfis horizontais do pano, a várias cotas e metro a metro, mostram ressaltos de 0,5 m que o traçado em planta esconde. Fazer isto em todas as faces sem fotografia.
- O que só a nuvem mostra, sem fotografia que o confirme (sete recuos a meia altura), fica anotado no código e fora da maqueta.

### Castro Laboreiro 1.1 (28 dez. 2026, Porta da Traição)

- A nota só mede o que está nas condições: uma zona nova pode ter 10,0 e trazer defeitos (chapa no ar, prumos a atravessá-la). Pedir ao revisor a lista de defeitos dessa zona, além da nota.
- Quando a nuvem e as fotografias não concordam (o corrimão estava a 1,15 m na nuvem e a 0,6 m em duas fotografias), medir a altura por duas câmaras e ficar com o que as fotografias mostram.
- Penedos em bloco: três cotas de topo quase em linha fazem o plano disparar e nasce um pico. Dar pontos bem afastados nas duas direções.

### Monção 1.1 (28 dez. 2026, Porta de Salvaterra por dentro, nota 10,0)

- Um `material()` com um nome já usado noutro módulo troca a cor dos dois sítios: o vidro novo da Porta do Rosal escureceu a rosácea da Matriz. Procurar o nome em todas as peças antes de o criar e ver as diferenças em todas as vistas, não só nas mexidas.
- Riscas na relva: o ruído em quadrícula (`pfbm`) e o grão de 1 px, que o WebP a 72 parte em blocos, leem-se como riscas. Usar ruído gaussiano sem direção, a várias escalas a partir de 1 px, e experimentar primeiro num recorte comprimido, sem reconstruir.
- Folhas de vidro, letras e caixilhos precisam de 2 cm entre camadas; com milímetros o `tecnico.py` acusa z-fighting.
- Correr de novo o `tracado.py` mexe em segmentos que ninguém pediu: comparar o `muralhas.json` com o publicado e ficar só com o que se queria mudar.

### Monção 1.2 (29 dez. 2026, frentes sul e nascente pelo Street View)

- Um MDT que sobe em rampa até ao pé de um muro pode esconder um embasamento: tirar um perfil transversal da nuvem (mediana por faixas de 0,3 m) em cada pano antes de aceitar a rampa.
- Guaritas provadas só pela ortofoto são hipóteses: das quatro que ficaram na 1.0, as duas que o Street View deixou ver não existem.
- No endereço do Street View, "90y" é a abertura vertical da imagem, não a horizontal: com isso a câmara resolve-se em poucos pontos, com erros de 3 a 17 px.
- O bordo de uma classe de chão nunca pode cair em cima do eixo de um muro: a triangulação deixa dentes na relva do terrapleno, que o `verificar_chao.py` não apanha. Começar 0,6 m fora.
- O chão em asfalto vindo do OSM e da cor da ortofoto confunde-se com a calçada de granito: confirmar ao nível do chão.

### Silves 0.5 (28 dez. 2026, Porta da Traição)

- Conferir a posição de um vão novo na lámina, em píxeis, logo no rascunho: a composição parecia certa e a porta estava meio metro ao lado.
- Um muro que remata um salto do terreno precisa de vértices onde a cota do chão muda: com o topo interpolado só nas pontas, o chão passou-lhe por cima.
- Uma fotografia nova de um corpo já modelado serve para o conferir: as duas janelas do anexo da Sé estavam na face errada.
- Com a pasta do projeto cheia, a volta falha a meio (ENOSPC): correr com `REFS=/tmp/refs` e copiar para lá só o que é pequeno.

### Valença 0.9 (29 dez. 2026, com as fotografias do Tiago, nota 9,0)

- Identificar cada fotografia enviada antes de a usar, contra os drones e a nuvem: duas das nove eram de outra porta (a do Meio vinha como «Portas do Sol», a de fora do revelim como «Porta do Meio»). O que as separa são os pormenores: número de escudos, terraço, o que se vê pelo arco.
- Peça nova pede ver o que está à frente dela: as copas da nuvem tapavam a fachada da capela acabada de fazer.
- Quando a nuvem e a fotografia não concordam numa forma já aprovada (as bolas da Porta da Coroada), fica a forma aprovada e diz-se nas limitações.
- Depois dos retoques da revisão, correr de novo o `tecnico.py`: recuar o forro de um túnel para trás das aduelas separou-o da boca, e o túnel passou a contar como peça enterrada.
- `tecnico.py`, `verificar_chao.py` e `verificar_agulhas.py` só valem no GLB bruto; no comprimido rebentam ou acusam falsos defeitos.
- Um commit por peça: o limite de uso cortou o trabalho várias vezes e nada se perdeu.

### Montalegre 1.0 (28 e 29 dez. 2026, nota 7,5 na revisão 2)

- A compressão Draco arredonda as UV à escala da maior do material. Com v = altitude (mais de 1000 m), ou com deslocamentos grandes por pedra, as faces pequenas saem às riscas ou em ziguezague no GLB publicado e estão certas no bruto. Tirar repetições inteiras às UV antes de exportar e usar `--quantize-texcoord 14`.
- Medir a altura de uma porta pelo vão inteiro: a condição G07 contou só o que se vê acima da guarda (1,7 m em vez de 2,5 m), ficou congelada e custou meio ponto a uma porta que bate com a fotografia. Pôr na condição de onde se mediu.
- As caixas de amostra de um material que a versão antiga não tem confirmam-se no fim da volta 1, antes da revisão 1.
- Um muro de suporte baixo precisa de um degrau no terreno: com o relevo da nuvem, o chão sobe pela face de baixo. `verificar_chao.py` de Montalegre mede-o.
- Conferir se cada elemento da versão antiga existe mesmo: a porta do sul e o balcão poente da 0.8 não existem.
- Ondular as fiadas para parecerem antigas lê-se como parede torta: c. 3 cm chega.

### Silves 0.6 (29 dez. 2026)

- O Street View em aberto dá a altitude da câmara no endereço e bate certo com o LiDAR: chega a posição e a altitude para pôr a vitrina no mesmo ponto.
- Uma janela vista por dentro pode não aparecer por fora. Confirmar nas duas faces antes de a anunciar como falta.
- A nuvem apanha guardas de passadiços como se fossem muros: excluir o corredor antes de extrair as ruínas.

### Montalegre 1.1 (29 dez. 2026, nota 10,0 na revisão 2)

- O Street View chega a mais sítios do que as ruas: há fotosferas de visitantes dentro dos castelos. No Google Maps, com a camada do Street View ligada, clicar nos círculos azuis; ver sempre a data de cada uma (aqui de 2017 a 2020, e as ruas até 2026) e preferir a fonte mais recente. As ruas abrem também no Chromium do contentor (ver Valença 0.9.1).
- As fotosferas têm erro de GPS de vários metros: servem para comparar peças lado a lado, não para contornos.
- Pedras atravessadas no topo de um muro, com 10 a 20 cm de saliência, leem-se como merlões vistas do chão. Conferir o topo com a nuvem e de baixo, não só na vista aérea.
- Relva rala sobre terra faz-se em textura com tufos de 5 a 25 cm; em polígonos lê-se como camuflado.
- Um vão novo pede três testes: passagem livre a várias alturas e de lado a lado, 2,5 m para cada lado, e piso sempre por cima do chão.

### Valença 0.9.1 (29 dez. 2026, com o Street View)

- O Street View abre no Chromium do contentor, sem conta: `google.com/maps/@?api=1&map_action=pano&viewpoint=lat,lon&heading=..&pitch=..&fov=..`. Só há imagem quando a página mostra a data da captura; experimentar pontos de 20 em 20 m. Procurar aqui antes de pedir fotografias ao Tiago.
- Um pano plano mede-se com quatro cantos conhecidos na nuvem (homografia): deu o vão, a porta pequena e a fresta com erro de poucos centímetros nas soleiras. Confirmar que o canto de baixo é a parede e não o limite da sombra.
- Peças assentes num pano em talude: medir a face no GLB com raios, em vez de a deduzir dos parâmetros do pano.
- O `tecnico.py` sorteia os pontos do z-fighting: uma falha de 5 pontos em peças que não mudaram pode desaparecer na passagem seguinte. Correr três vezes antes de concluir.

### Melgaço 1.0 (29 dez. 2026, nota 10,0 na revisão 2)

- Uma maqueta com nota 10,0 pode ter identificações erradas: dois postigos no sítio errado, uma escada em falta e uma porta dada como «sem fotografia» que tinha cinco. Antes de melhorar, orientar 20 a 25 fotografias por fotogrametria e conferir com elas cada elemento antigo.
- Dois modeladores em paralelo (castelo e envolvente) só funcionam com fronteiras escritas e uma regra: o terreno faz-se primeiro e o pé das peças lê a cota do chão feito, não a do MDT (a diferença chegou a 1,3 m).
- Caixa de amostra de uma cor: conferir na lámina que cai no material certo e com a mesma luz (sol ou sombra) na foto e na maqueta. A da cerca caía na torre pentagonal.
- Uma câmara resolvida dentro da espessura de um muro serve, se a vista esconder esse muro e isso ficar escrito na vista.
- Topo de muro em ruína: pedras enterradas a mais de metade, com terra entre elas. Placas soltas por cima leem-se como entulho, bolhas redondas como almofadas.
- `volta.py --sem-construir` mede o GLB publicado e pode acusar uma pedra enterrada que o bruto não tem; a medida que vale é a do bruto. Com 1,4 milhões de triângulos demora c. 12 min.
- Plantas por instâncias nunca nos grupos do monumento: o visor conta-as na origem (cota 0) e abre a maqueta minúscula. Abrir sempre a página no visor (`npm run build` e `astro preview`) antes do PR; a vitrina não mostra este erro.
