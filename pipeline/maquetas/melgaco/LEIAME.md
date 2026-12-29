# Maqueta 3D do Castelo de Melgaço e da muralha da vila (estado atual)

**1.0 (29 dez. 2026), refeita com o sistema** (pedido do Tiago: «e melhorar Melgaço»; notas 4,0 → 10,0). Material em `/mnt/project-files/refs/melgaco/v1.0/`. Vale esta secção; o que está abaixo é histórico.

- **Medidas**: 24 fotografias orientadas por fotogrametria (`dados/fotogrametria.json`). Corrigiram identificações antigas: a cerca tem três escadas em V (N, NE e SO) e só dois postigos, a NE (5,1; 26,1) e a poente (−22,4; 11,7), nenhum ao pé dos V; matacães a E (az 73,7) e a N (az 9,3); a Porta da Rua do Carvalho tem fotografias (69, 85, 92 por dentro; 64, 65 por fora); a Porta de Baixo tem um só arco; o «rasgo» da face SSE da torre é uma escorrência; parapeito da torre com 9,2 m (era 9,6) e corpo em talude de 0,2 m.
- **Código**: `construir.py` chama `pecas/`: castelo em `torre`, `cerca`, `torres_cerca`, `cisterna`, `barbaca`, `hera` (com `comum` e `pedra`); envolvente em `env` (contexto e ordem), `terreno`, `afloramentos`, `vila`, `casas`, `exterior`, `vegetacao` (com `env_planta`, `env_pedra`, `env_materiais`). O terreno faz-se primeiro: o pé das peças assenta no chão feito e a pedra enterrada não se grava.
- **Provas**: `--pecas=torre,cerca` constrói só essas peças (GLB bruto). `verificar_chao.py` mede o GLB publicado: buracos, frestas no pé dos muros e portas livres têm de dar zero; fica 1 raio de costas, na cisterna. Construção c. 4 min; `volta.py` c. 12 min (correr em segundo plano).
- **Plantas** por instâncias (`Vegetacao_*`, EXT_mesh_gpu_instancing). GLB de 13,9 MB.
- **Capa**: tirada na vitrina (`pos` 75, 262, 85; `alvo` −20, 187, −3; `fov` 35). `visor.py` só atualiza âncoras e pontos de vista; os textos escrevem-se no JSON.
- **Por provar ou melhorar**: saída do postigo poente (sem foto), adarve N/NO sem pedras de bordo bem distintas, penedos do talude N ainda soltos, pátio verde (condição) quando as fotografias de verão o mostram seco.

**0.8 (14 dez. 2026), ruas e passeios** (pedido do Tiago, 9 dez.: «continua tudo esquisito, não consigo perceber as ruas nem os passeios. a pedra do chão. trata isso»). Na 0.7 as manchas da classe 6 do LiDAR juntavam as casas dos dois lados das ruelas por cima dos beirados e tapavam a Rua Direita e as travessas, e o chão de fora do castelo era todo uma calçada clara igual. Agora: `ruas.py` mede a largura de cada rua do OSM no LiDAR (perfis de través a cada metro até à primeira célula de edifício, medianas de 7 m, +0,35 m de cada lado) -> `dados/ruas.json`; as casas (OSM e LiDAR) são recortadas pelos corredores; `chao.py` dá cubos só às ruas, guias de lajes de 0,45 m ao longo das casas (foto 57), lajes retangulares nos passeios, no terreiro a norte e no largo da Porta de Baixo (foto 68, `FORA_VILA`), escadas, e cobre o disco inteiro (até à 0.7 só a caixa antiga); `construir.py` alisa o chão debaixo das ruas e das lajes (`chao.aplanar`, σ 1,2 m), roda as fiadas e as lajes ao longo da rua mais perto (`ruas_ao_longo`) e põe lancil de granito na fronteira cubos | lajes (338 m). Kit: `solo.textura_lajes_retas`, `solo.textura_guia`, `chao.aplanar(ys=...)` (opcionais). Revisor: 5,5 na primeira passagem (guias bege e pouco marcadas, cubos pequenos, terreiro branco, lancil a meio); afinado (guias cinzentas com juntas escuras, cubos de c. 13 cm, terreiro mais escuro, lancil contínuo). Antes/depois em `/mnt/project-files/melgaco-maqueta/v0.8/`.

**0.7 (9 dez. 2026), solo, telha e árvores** (pedido do Tiago: «agora temos que fazer alguma coisa em relação às texturas do solo, das telhas e das próprias árvores»), sem mudar formas do castelo nem das casas. Piloto dos módulos novos do kit (`kit/solo.py`, `kit/telhas.py`, `kit/arvores.py`; ver `pipeline/kit/LEIAME.md`): chão com texturas finas e mapa de normais a 6–8 m por repetição (relva com tufos, folhas, trevos e claros; erva; calçada de cubos de granito irregulares em fiadas; lajeado; granito com diaclases e líquen), com as cores da `PALETA_CHAO`; bordos das classes alisados (Chaikin, ≤ 0,5 m); afloramentos do pátio com o relevo do MDT (todos os nós da grelha, relevo × 1,25 e bossas de 8 cm, a zero na orla); telhado da torre em telha de canudo com relevo e cumeeiras de meia-cana nas tacaniças, cor média #b06a4c (a da roof_09 de antes); árvores com tronco, ramos e copa de tufos recortados (alpha MASK), as copas estreitas como ciprestes, folga à obra pela `kit.cena.Obra` e copas sem sair da base; as copas de fora da base já não apagam os máximos do LiDAR de dentro (mais três árvores, 21). Volta de controlo: `volta3/` (ΔE M01–M04 4,8 / 3,1 / 2,1 / 4,1). GLB 3,9 MB. Os dois ciprestes da foto 68, a sul da Porta de Baixo, ficam a 71–73 m do centro, na borda da base, e não entram.

**0.6 (9 dez. 2026), refeita com o sistema** (`pipeline/sistema/`, nota 10,0 na revisão 2). Condições, láminas, revisões e registo em `/mnt/project-files/refs/melgaco/`. O que mudou da 0.5: sete merlões piramidais por face (cunhais em L, mais altos) e dez mísulas com o parapeito contínuo e os matacães como fendas por baixo; degraus das escadas em V em consola; barbacã em U com as duas câmaras abobadadas abertas e topo em ruína; passagem da Porta de Baixo em abóbada escura, mísulas do matacão inclinadas, três degraus no topo da muralha junto ao bloco; cisterna de muretes; buracos de andaime; faces SSE/ENE da torre douradas e NNO/OSO cinzentas (cores medidas nas fotos e na vitrina); aparelho com fiadas medidas. O texto abaixo é da 0.1–0.5 e fica como histórico das medidas.

Versão 0.1, **provisória**. A torre de menagem, a cerca oval com as escadas, as portas da traição, a torre pentagonal, a cisterna e a barbacã, e a muralha da vila desde o cunhal noroeste até à Porta de Baixo, com a Porta da Rua do Carvalho. As casas à volta são volumes simples num só cinzento. Gerada por código, à escala 1:1 e georreferenciada: origem no centro da torre (42,114413, −8,259790), x para este e y para norte em PT-TM06, cotas = altitudes. Caixa do modelo: x −112..46, y −40..46.

## Como reconstruir

```sh
# 1. plantas das casas, ruas, cisterna e portas do OSM (via Overture Maps) -> dados/fontes.json
pip install pyarrow shapely pyproj
python pipeline/maquetas/melgaco/recolher.py

# 2. LiDAR da DGT -> dados/lidar.npz, dados/superficie.npz, dados/torre.npz
#    Do Centro de Dados da DGT (cdd.dgterritorio.gov.pt), numa pasta: MDT-50cm e MDS-50cm da folha 189572 (2025)
#    e a nuvem de pontos LO-189572-07-2025.
pip install rasterio "laspy[lazrs]" numpy scipy pillow
python pipeline/maquetas/melgaco/lidar.py PASTA

# 3. ortofotomapa 2021 da DGT (WMS) -> dados/orto.jpg
python pipeline/maquetas/melgaco/ortofoto.py

# 4. estações da cerca e da muralha da vila -> dados/muralhas.json
python pipeline/maquetas/melgaco/tracar.py

# 4b. classes do chão (metro a metro) -> dados/chao.json
python pipeline/maquetas/melgaco/chao.py

# 5. maqueta em Blender (módulo bpy) -> public/maquetas/melgaco/melgaco.glb (Draco), capa.jpg e dados/medidas.json;
#    vistas/ com --vistas
pip install bpy==5.2.3 numpy scipy shapely rasterio   # Python 3.13
python pipeline/maquetas/melgaco/construir.py --vistas

# 6. dados do visor (placas, elementos, limitações) -> src/data/maquetas/melgaco.json
python pipeline/maquetas/melgaco/visor.py

# 7. imagens da ficha -> public/imagens/melgaco/ (fotografias, ortofotomapa e relevo)
python pipeline/maquetas/melgaco/imagens.py PASTA_DAS_FOTOS
```

Os ficheiros de `dados/` estão no repositório. Opções do `construir.py`: `--sem-glb`, `--vistas`, `--capa`, `--so=a,b`, `--amostras=N`, `--sol=AZ`, `--blend`.

## O que se mede e o que é estimativa

- **Torre** (LiDAR): rodada 26,7° (eixo u para azimute 63,3°), corpo de 8,8 m e parapeito de 9,6 m; soco a 191,4 m, mísulas a 205,85 m, parapeito a 207,0 m, soleira das ameias a 208,55 m, merlões a 209,35 m com pontas a 210,25 m; telhado de quatro águas por dentro (207,7–208,9 m, também no ortofotomapa). Cachorrada de oito mísulas de três fiadas por face e uma em cada cunhal, com os matacães abertos entre elas; quatro merlões piramidais por face mais os dos cunhais (fotografia de baixo).
- **Porta e escada da torre** (LiDAR): porta na face NNO, soleira a 195,75 m, 1,0 × 2,2 m em arco; escada metálica ao longo da face NNO, de u 5,35 a 0,25, com patamar até u −1,4. A fotografia tirada do pátio a norte confirma que a escada sobe da esquerda para a direita até à porta. As seteiras (0,10 m de largura) são estimativas de posição e altura.
- **Cerca** (LiDAR, `tracar.py`): estação a cada grau à volta do pátio, com face de dentro, face de fora, adarve, parapeito e chão dos dois lados; topo plano em cada grau. Espessura limitada a 2,1–3,1 m onde a torre pentagonal, a plataforma noroeste e a barbacã se colam ao muro. Parapeito só a norte. Adarve a 196,0–196,6 m de noroeste a nascente e a c. 192 m a sul e poente.
- **Escadas em V** (LiDAR): faixa de 1 m encostada à face de dentro; a nordeste do azimute 39° ao 71° com o pé a 53,5°, a norte do 337° ao 358° com o pé a 346,5°. O número de degraus é contado para c. 0,25 a 0,3 m de espelho (`dados/medidas.json`). As portas da traição ao pé de cada V (arco de 1,2 × 2,3 m) vêm das fotografias: a de nordeste é certa, a de norte é provável.
- **Torre pentagonal, plataforma noroeste e cisterna**: plantas do LiDAR e do OSM; torre pentagonal com topo a 196,3 m e parapeitos a 197,3 m; plataforma a 195,5 m; cisterna a 191,8 m com cume a 192,2 m.
- **Entrada e barbacã**: passagem aberta na cerca a sul (LiDAR e fotografia do alto da torre); barbacã em U com topo a 190,85 m e pátio a 187,7 m. As duas arcadas do muro sul (1,3 × 2,05 m) e a sua profundidade são estimativas pela fotografia.
- **Muralha da vila** (LiDAR): estação a cada metro ao longo de um eixo desenhado sobre o relevo; uma fita contínua com o topo de 194,5 m junto ao castelo a 184,4 m junto à Porta de Baixo, sem ameias.
- **Porta de Baixo**: posição e topo (184,4 m, chão de fora a 177,4 m) do LiDAR; o resto pela fotografia de frente, à escala da altura do LiDAR: vão de 2,3 × 3,7 m em arco de volta perfeita, arquivolta exterior de 2,9 × 4,0 m recuada 0,3 m, impostas salientes, cinco mísulas de matacão e passagem coberta de 4,5 m. O chão em frente foi aplanado (o MDT tinha pontos do muro classificados como solo). As fotografias sugerem que a muralha a norte da porta é mais baixa do que o bloco da porta; o LiDAR dá c. 184,5 m aos dois e ficou o LiDAR.
- **Porta da Rua do Carvalho**: só vem do OSM; o arco (2,6 × 3,4 m) é estimativa.
- **Pedra** (desde 12 nov. 2026): texturas fotográficas do kit (`kit/fotos.py`, fotos CC0 da Poly Haven), recoloridas com o tom medido nas fotografias de Melgaço: silhares rústicos (`stone_brick_wall_001`) na torre, cinzento-dourado claro, e na Porta de Baixo, mais escura e manchada; alvenaria irregular (`old_stone_wall`) na cerca e na muralha, cinzenta e com pintas de líquen; telha (`roof_09`) e afloramentos de granito (`rock_01`). Cada imagem cobre 4 m de parede, para as fiadas terem c. 0,4–0,5 m como nas fotos. Créditos em `dados/medidas.json` (`texturas_foto`) e `pipeline/kit/fotos/fontes.json`.
- **Chão** (0.5, 25 nov. 2026, método "metro a metro"): já não é a grelha de 50 cm com o material escolhido face a face (saía aos quadrados). `chao.py` grava `dados/chao.json` com polígonos de classe: a proposta automática do kit (relva, erva, mato debaixo das copas, saibro, rocha) pela cor do ortofotomapa e pelo LiDAR, e as correções à mão, cada uma com a sua nota: pátio relvado com os afloramentos de granito onde o MDT sobressai do relevo à volta, carreiro de lajes e pátio da barbacã, ruas do OSM em calçada de granito, chão sem verde até 6 m das casas (OSM e classe 6 do LiDAR) em calçada, o quintal murado a sul da Rua Direita em arvoredo, a rua da Porta de Baixo em calçada. O `construir.py` faz uma só malha adaptativa (`kit/chao.malhas_adaptativas`) com um objeto `Chao_<classe>` por classe e material nítido (`kit/chao_blender`).
- **Envolvente**: plantas do OSM e, onde faltam, manchas de edifícios do LiDAR (classe 6); cornija e cume do MDS; telhados por recuo da planta, ou planos quando a planta é irregular. Árvores nas posições do LiDAR, sem as que caíam sobre o monumento.

## Visor

O visor procura o grupo `Muralhas_grupo` para enquadrar e os objetos `Chao_*` (desde a 0.5 não há objeto `Terreno`; a caixa do chão é a da cena, que a base recorta); os elementos têm `userData.elemento`. As âncoras das placas e os pontos de vista são calculados no `construir.py` e gravados em `dados/medidas.json`; o `visor.py` lê-os.

## Vistas de verificação

`vistas/` repete os pontos de vista das fotografias (`m12_sudoeste`, `m11_sul`, `m09_torre`, `m03_norte`, `m02_sul`, `m05_entrada`, `m06_porta_baixo`) e acrescenta `capa`, `topo` (para comparar com o ortofotomapa), `vila_noroeste`, `porta_carvalho`, `barbaca` e `torre_se`.

## Fotografias

Das doze fotografias enviadas pelo Tiago, dez estão na galeria da ficha (`imagens.py`). As duas com marca de água de outro autor ou de uma rede social (m04 e m08) serviram só de referência e não estão no repositório.
