# Kit comum das maquetas

Funções que os `construir.py` das maquetas tinham copiadas, iguais, de uma para a outra. Desde a Etapa 3 da auditoria de novembro de 2026 estão aqui uma só vez e cada `construir.py` importa-as:

```python
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # pipeline/, para o kit comum
from kit.geometria import unit, area, densificar  # noqa: E402
```

- `geometria.py`: Geometria plana e amostragem: vetores, polígonos, linhas, arcos e interpolação nas grelhas do LiDAR. (`unit`, `area`, `ccw`, `orientar`, `densificar`, `dentro`, `distancia`, `simplificar`, `desvio`, `mediana_movel`, `normais`, `angulos`, `partir`, `amostra`, `quad`, `arco_pts`, `arco`, `arco_quebrado`, `ogiva`, `redondo`, `reto`, `_retangulo`, `_sd`, `_ang`, `_anc`, `_arred`)
- `texturas.py`: Texturas procedimentais (ruído, fbm, cantaria, telha, relva, rocha, terra) e passagem de arrays para imagens do Blender. (`ruido`, `fbm`, `textura_cantaria`, `textura_cubos`, `textura_grao`, `textura_relva`, `textura_rocha`, `textura_telha`, `textura_terra`, `imagem`)
- `cena.py`: Ajudas de cena do Blender: UV em coordenadas do mundo, cena vazia, modelos de árvore e a folga das copas à obra. (`uv_mundo`, `limpar`, `arvore_modelo`, `Obra`, `cor_vertices`)
- `solo.py`, `telhas.py`, `arvores.py` (dez. 2026): chão fino, telha de canudo e árvores com folhagem; ver a secção abaixo. `chao.aplanar` aceita `ys=` para grelhas não quadradas.
- `materiais.py`: Materiais do Blender (Principled BSDF com texturas, normais e cor por vértice) e o registo MATS onde ficam. (`malha_rapida`, `material`)
- `arquitetura.py`: Peças de arquitetura: referencial de fachada (Quadro), vãos, arcos, aduelas, telhados, guaritas, merlões, escadas e portas. (`Quadro`, `_vao_desloc`, `aduelas`, `altura_telhado`, `barra`, `contorno_vao`, `corrimao`, `cupula`, `faixa_inclinada`, `guardas_corredor`, `guarita`, `merlao`, `oitavado`, `painel`, `parede`, `passagem`, `piramide`, `porta_revelim`, `porta_tunel`, `telhado_4aguas`, `telhado_generico`, `tunel`, `vao`)

- `fotos.py` (novembro de 2026): texturas fotográficas. `textura_foto(id, metros=..., cor=...)` devolve o mesmo par (cor, relevo) que `textura_cantaria`, a partir de fotos CC0 da Poly Haven guardadas em `fotos/` (`obter_fotos.py` descarrega-as; autores, licença e tamanho real em `fotos/fontes.json`). A foto dá o desenho real das pedras e juntas; a cor média é a do monumento, medida nas fotografias dele. `metros` tem de ser o que a imagem cobre de facto na maqueta (UV do `uv_mundo` × `KHR_texture_transform`): com `uv=2.0` e `escala=0.5` são 4 m. `fontes_fotos()` dá os créditos das fotos usadas, para gravar em `medidas.json` (`texturas_foto`). Desde 21 dez. 2026 a biblioteca tem 42 texturas (pedra, reboco e cal, telha e lousa, rocha, calçada e lajedo, asfalto, terra e relva, madeira, ferro); a lista com o uso de cada uma está em `TEXTURAS` no `obter_fotos.py` e em `fotos/fontes.json`. Uma textura só aparece nos créditos do site quando uma maqueta a usa.
- `polyhaven.py` (21 dez. 2026): `polyhaven.aplicar()` no fim do `construir.py`, antes dos créditos e da exportação, troca a madeira, o ferro velho, a telha lisa, a cal e o reboco, a calçada de cubos, a terra batida e os lancis pelas fotos da Poly Haven, com a cor média que cada material já tinha e UV em metros só nas faces desse material. Não mexe em geometria; a pedra das muralhas, o asfalto e o saibro ficam. `excluir={...}` deixa ficar materiais desenhados pelas fotos do monumento (calçada em leque de Guimarães, fiadas de Braga).

- `chao.py`, `chao_blender.py`, `quadricula.py` e `planta.py` (novembro de 2026, método "metro a metro"): o chão por classes. Ver a secção abaixo.

### Chão por classes, "metro a metro" (25 nov. 2026)

O chão deixa de ser uma malha pintada ponto a ponto com a cor da ortofoto (manchas, sombras pintadas, estradas que viravam rocha). O Tiago pediu, a 24 nov. 2026, que se veja "metro a metro" o que é muro, estrada, relva e telhado, e que as maquetas se façam com scripts Python no Blender, à escala 1:1, a partir de plantas, ortofotos e fotografias. A ortofoto e as fotografias dizem **o que** é cada sítio; nunca entram como textura.

1. **Classes** (`chao.py` de cada maqueta → `dados/chao.json`): polígonos em metros da cena por classe (`asfalto`, `calcada`, `lajeado`, `escadas`, `saibro`, `terra`, `rocha`, `relva`, `erva`, `mato`, `agua`). Uma proposta automática (cor da ortofoto + classes do LiDAR + declive, com filtro de maioria e passada a polígonos alisados por `kit.chao.raster_para_poligonos`) só decide o que é natural (erva, relva, mato, rocha, saibro); asfalto, calçada e lajes **só por correções traçadas à mão** (lista `CORRECOES`, cada uma com a nota do que se viu e onde). `kit.chao.resolver` torna os polígonos disjuntos pela ordem de `PRIORIDADE`, `kit.chao.preencher` tapa as frestas.
2. **Ver quadrícula a quadrícula**: `python pipeline/kit/quadricula.py MAQUETA --classes --planta PLANTA.jpg:MEIO` grava folhas de 40 m com a grelha da cena (ortofoto | contornos das classes | planta da maqueta). A planta faz-se com `python pipeline/kit/planta.py FICHEIRO.blend cx cy lado px saida.jpg` (Cycles, câmara ORTHO) a partir do `.blend` que o `construir.py --blend` grava. Atenção: a ortofoto não é verdadeira-orto, os telhados aparecem deslocados uns metros na direção oposta ao avião.
3. **Malhas** (`kit.chao.malhas(classes, xs, Z, raio, recorte)`): uma malha por classe sobre a grelha Z do terreno. Células inteiras ficam dois triângulos; as que uma fronteira corta são recortadas e trianguladas (Delaunay restrito), por isso a fronteira é exata. O Z interpola-se bilinearmente na grelha, que é linear nas arestas das células: não há fendas entre classes. `kit.chao.aplanar` alisa o Z debaixo das classes pavimentadas (uma calçada não ondula com o ruído do MDT). `recorte` tira o que tem objeto próprio (falésias, chão de uma porta).
4. **Objetos** (`kit.chao_blender.objetos(pecas, pai, paleta)`): `Chao_<classe>` com material nítido e periódico (sem costuras): cubos de calçada, lajes, grão de asfalto, saibro, terra, relva, erva e mato, multiplicados por uma variação larga e suave (±5 %) por vértice. A `paleta` de cada maqueta dá a cor média medida nas fotografias do sítio. 1024 px só para cubos e lajes; o resto 512 px.

Primeira maqueta feita assim: Penela 0.8 (ver `pipeline/maquetas/penela/chao.py`). A seguir, Guimarães 0.10 (`pipeline/maquetas/guimaraes/chao.py`), que juntou ao kit:

- `chao.proposta(pasta, ...)` e `chao.aplicar(classes, CORRECOES, meio)`: a proposta e a aplicação das correções saíram dos `chao.py` (Penela fica igual byte a byte). Opções da proposta: `claro` (limiar do saibro), `casa_folga` (metros à volta dos edifícios onde o claro não conta), `sombra` (as sombras ficam com a classe do vizinho ao sol), `copa` (`"mato"` no monte; `None` num parque de relva aparada, onde o chão debaixo das árvores é o do vizinho) e `maioria_raio` (2 para não apagar carreiros de 2–3 m).
- O polígono de uma correção pode ser uma função das classes: `chao.pela_classe(zona, "erva", "saibro")` dá a parte não verde de uma zona (a vila fora do parque passa a asfalto, o adro a calçada, com a fronteira da cor); `chao.pela_cor(pasta, zona, ...)` dá os píxeis claros e sem verde de um corredor à volta do traçado do OSM (os carreiros com a forma exata, mesmo com o OSM 3 m fora).
- A semântica (cubos, lajes, saibro, asfalto) confirma-se no Street View, ponto a ponto, e fica na nota da correção.

Valença 0.7 (`pipeline/maquetas/valenca/chao.py`) trouxe as maquetas grandes e retangulares, que tinham a ortofoto drapeada como textura:

- `chao.grelha(lid)` dá os centros (xs, ys) das células de um `lidar.npz` quadrado (`meio`) ou retangular (`meiox`, `meioy`); `proposta`, `pela_cor` e `aplicar` servem os dois. Nas grelhas retangulares a `proposta` devolve como domínio o retângulo da grelha, e `aplicar` aceita um polígono no lugar do raio do disco.
- `chao.malhas_adaptativas(classes, xs, ys, Z, dominio)`: para dezenas de hectares, uma só triangulação de Delaunay restrita (`mathutils.geometry.delaunay_2d_cdt`). Os pontos do relevo vêm de uma árvore quaternária (`chao.pontos_quadtree`: blocos de até 8 m enquanto a interpolação dos cantos não se afastar mais de 15 cm do MDT, medido no Z alisado para o ruído não partir os blocos planos), e as fronteiras das classes, do contorno e dos buracos (passagens das portas) são arestas obrigatórias. Cada triângulo fica com a classe do seu centro. Sem fendas e com o número de triângulos contido.
- `chao.alinhar_osm(linha, chao.mascara_asfalto(pasta))`: em Valença o traçado das estradas do OSM chega a estar 10–20 m ao lado da faixa da ortofoto, e não sempre para o mesmo lado. Cada troço de 40 m procura o deslocamento com mais píxeis de asfalto ao sol (cinzentos, sem verde, não escuros: as sombras das muralhas também são cinzentas) e os deslocamentos alisam-se ao longo da linha. `pela_cor` ganhou `lum_max` e `abrir`.

Peniche 0.8 (`pipeline/maquetas/peniche/chao.py`) trouxe o chão desenhado em cima de outras peças:

- Quando a nuvem de pontos dá a fortaleza toda como edifício (classe 6), a `proposta` do kit enche-a com a classe vizinha e não serve: o `chao.py` de Peniche faz a sua proposta a 0,5 m com as mesmas peças do kit (`grelha`, `_orto`, `maioria`, `raster_para_poligonos`, `aplicar`), lendo a cor e a textura (desvio local da luminância: a rocha é áspera, as lajes e o saibro lisos) só onde fazem sentido.
- `chao_blender.separar_faces(ob, indices, classes, paleta=...)`: tira de um objeto as faces com esses materiais (o topo das plataformas e dos terraplenos, os pátios) e fá-las objetos do chão por classes (`Chao_topo_<classe>`), com a classe do centro de cada face. `objetos` ganhou `prefixo`.
- Nas arribas, as faces a pique saem para um objeto à parte com textura fotográfica e UV de caixa; a UV de cima do chão esticava-se na vertical.

### Solo, telha e árvores finos (9 dez. 2026)

Pedido do Tiago: «agora temos que fazer alguma coisa em relação às texturas do solo, das telhas e das próprias árvores». Três módulos novos, **opt-in** (só mudam as maquetas que os chamam; piloto: Melgaço 0.7):

- `solo.py`, o chão fino. Texturas procedimentais por classe, periódicas, a 6–8 m por repetição, cada uma com mapa de normais e cor de média 1 (a cor média continua a da PALETA da maqueta): `textura_relva_fina` (manchas largas, tufos de 15–30 cm, folhas em traços de 2–5 cm, trevos e claros com terra), `textura_erva_fina` (verde e palha misturados), `textura_mato_fino`, `textura_terra_fina` e `textura_saibro_fino` (grão e seixos), `textura_granito_solo` (a `textura_granito` de Guimarães generalizada: cristais, diaclases, líquen e musgo), `textura_calcada_fiadas` (cubos de granito irregulares em fiadas onduladas), `textura_leque` (a de Guimarães, em leque) `textura_lajeado_fino`, e (Melgaço 0.8) `textura_lajes_retas` (lajes retangulares em fiadas de largura fixa, a primeira junta em v = 0) e `textura_guia` (fiadas de 0,45 m, para as guias ao longo das casas; na paleta: `"textura": "guia"`). Todas `f(n, metros, semente) -> (cor, altura)`; a tabela `TEXTURAS` dá metros, px e força do relevo por classe. Revisão de 14 dez. 2026 (o Tiago achou o chão falso): relva rasa sem tufos em cúpula (o relevo dos tufos fazia um camuflado de manchas claras; desvio do tom 28 % → c. 17 %, normal 1,2/0,5), mato e erva com menos contraste, `textura_asfalto_fino` (brita, manchas largas, poucas fissuras; sem remendos retangulares, que repetidos fazem xadrez) para a classe `asfalto`, e `linhas_lancil(classes, pares, dentro)` + `lancis(linhas, xs, ys, Z, ...)` para lancis em volume entre classes.
  - `solo.materiais(paleta=None, n=None, classes=None)` cria os `chao_<classe>` em `MATS`; a paleta pode pedir `"textura": "calcada_leque"`, `"px"`, `"px_normal"`, `"metros"`.
  - `solo.objetos(pecas, pai=None, elemento="terreno", semente=3, paleta=None, prefixo="Chao")`: igual a `chao_blender.objetos`, com os materiais finos.
  - `solo.alisar(classes, dominio, iteracoes=3, maximo=0.5, simplificar=0.03, ordem=None)`: bordos sem escadinha (cortes de Chaikin em cada anel; um polígono que se afaste mais de `maximo` m fica como estava), depois `chao.resolver` e `chao.preencher`.
  - `solo.relevo_rocha(xs, ys, Z, rocha, exagero=1.4, rugosidade=0.10, orla=0.8, sigma_m=2.0, semente=5) -> (Z, pontos)`: afloramentos com o relevo do MDT (acentuado, com bossas, a zero na orla) e os nós densos para `chao.malhas_adaptativas(..., pontos_extra=pontos)` (parâmetro novo; sem ele a malha é a de antes). `solo.pontos_densos(xs, ys, geom, folga=0.5)` dá só os nós.
- `telhas.py`, a telha de canudo de Guimarães (volta 4) passada para o kit (Guimarães e Braga ficam com as cópias que têm): `textura_telha_canudo(cor, n=1024, canais=7, fiadas=8, semente=11, liquen=0.10, ...)`, `material_telha(nome, cor, semente=11, rug=0.8, n=512, relevo=14.0, forca=0.9, **kw)`, `uv_pendente(ob, materiais=("telha",), escala=3.0, prefixo=True)` (u ao longo do beirado, v a subir a água; correr depois do `uv_mundo`) e `cumeeira(a, b, r=0.13, k=5, folga=0.02)` (quadriláteros de meia-cana, normais para fora, para uma `Malha` com `recalc=False`).
- `arvores.py`, árvores com tronco, ramos e copa de folhagem recortada (generaliza a tília de Braga): `plantar(arvores, obra=None, pai=None, elemento="vegetacao", nome="arvores", semente=1, cores=None, tronco_frac=0.38)` com a lista `{x, y, z, h, raio, tipo}` do LiDAR; grava `<nome>_tronco` (cor por vértice) e `<nome>_copa` (tufos de icosferas deformadas com UV esféricas, folhagem RGBA com alpha MASK, um material por tipo) e devolve `{"plantadas", "retiradas", "encolhidas", "triangulos", "lista", "objetos"}`. Tipos: `folhosa` (tronco, 4–7 ramos, um tufo central e 4–7 à volta, miolo escuro) e `conifera` (cipreste: coluna de tufos alongados e sobrepostos). `tipo_pela_forma(h, raio)` dá conífera quando h > 3,2 × raio. Com `obra=kit.cena.Obra()` (criada depois das construções), as copas encolhem até à obra ou a árvore não se planta. Também `textura_folhagem(tipo, n, cor, semente, densidade)`, `material_folhagem(tipo, nome, cor, n)` e `material_tronco(nome)`.

Uso (Melgaço 0.7, `construir_terreno` e `construir_arvores`):

```python
from kit import chao, solo, telhas, arvores
from kit.cena import Obra
classes = chao.ler(AQUI / "dados" / "chao.json")
classes = solo.alisar(classes, shapely.union_all(list(classes.values())))
Z, extra = solo.relevo_rocha(xs, ys, Z, classes.get("rocha"), exagero=1.25, rugosidade=0.08)
pecas = chao.malhas_adaptativas(classes, xs, ys, Z, DISCO, pontos_extra=extra)
solo.objetos(pecas, pai=GRUPOS["Terreno"], paleta=PALETA_CHAO)
telhas.material_telha("telha", (0.69, 0.415, 0.296))      # e telhas.uv_pendente(ob_torre, ("telha",), prefixo=False)
arvores.plantar(lista_do_lidar, obra=Obra(), pai=GRUPOS["Vegetacao"])
```

Peso: em Melgaço o GLB passou de 2,7 para 3,9 MB (chão c. +1,2 MB com as normais; árvores 11 mil triângulos, menos do que as bolas de antes). Os px de `TEXTURAS` estão escolhidos para isto; numa maqueta maior, baixar `px_normal` das classes pouco vistas.

### Padrão das maquetas (12 nov. 2026)

- Pedra, telha e rocha dos monumentos com `textura_foto`: `stone_brick_wall_001` para silhares (torres, portas), `old_stone_wall` para alvenaria (cercas, muralhas), `castle_wall_slates` para xisto, `roof_09` para telha, `rock_01` para granito à vista. Fiadas com o tamanho das fotos do monumento (c. 0,3–0,5 m).
- Casas da envolvente num só cinzento claro, sem textura (`cinza_viz`, 0,74/0,74/0,73), paredes e telhados; os monumentos com nome mantêm cor e detalhe.
- GLB com Draco (`gltf-transform draco`) e, a seguir, texturas em WebP com `pipeline/kit/webp.py` (qualidade 80, extensão `EXT_texture_webp`). O `webp.py` só reescreve as imagens e copia a geometria Draco tal como está; uma imagem só passa a WebP se ficar pelo menos 5 % mais pequena. Em novembro de 2026 tirou 12 % ao total das 13 maquetas (40,3 → 35,5 MB), até 26 % em Braga; a comparação com a mesma câmara deu diferença média abaixo de 0,5 % por píxel. (O teste antigo em Melgaço com o `gltf-transform webp` não ganhava nada.)

## Regras

- **O kit não muda resultados.** Cada função saiu sem alterações do `construir.py` de onde veio. Só saiu de cada maqueta a variante idêntica à do kit, e só quando as funções do kit que ela chama também eram idênticas nessa maqueta. As variantes próprias (por exemplo, o `uv_mundo` com outra escala, a `Malha` que usa o referencial `W` da torre) continuam no `construir.py` da maqueta.
- **O registo de materiais é o do kit.** `kit.materiais.MATS` é o dicionário que `material()` preenche; as maquetas que usam `material()` importam o `MATS` em vez de criarem o seu.
- **Mudar uma função do kit muda todas as maquetas que a usam.** Para mudar só uma, copie a função para o `construir.py` dessa maqueta e mude-a lá (a definição local sobrepõe-se à importada se vier depois do `import`).
- **Antes de entregar uma mudança no kit, verifique:**

```sh
pip install bpy==5.2.3 numpy scipy shapely rasterio pyproj matplotlib pillow   # Python 3.13
python pipeline/kit/verificar.py
```

O `verificar.py` reconstrói as maquetas e compara o GLB antes do Draco (`saida/<id>-bruto.glb`) e o `dados/medidas.json` com `impressoes.json`. Uma diferença é uma mudança no resultado: se for de propósito, grava-se a referência nova com `--gravar`. Os GLB finais em `public/` ficam de fora da comparação porque o Draco do glTF Transform nem sempre sai igual. As impressões dependem das versões em `impressoes.json` (`ambiente`); noutro ambiente, grave primeiro uma referência com o código atual e só depois mexa.

O `verificar.py` reescreve `public/maquetas/<id>/<id>.glb` e `dados/medidas.json`; se não quer publicar novas versões, reponha-os com `git checkout public/maquetas pipeline/maquetas/*/dados/medidas.json`.

## Próximos passos

- Juntar as variantes que só diferem num parâmetro (as 3 `uv_mundo`, os 4 `material`, as `Malha`), com o parâmetro explícito, verificando com o `verificar.py` que nenhuma maqueta muda.
- Passar a ler e a exportar (`construir_terreno`, árvores, exportação GLB e Draco, vistas) por funções do kit, que hoje dependem de globais de cada script.
