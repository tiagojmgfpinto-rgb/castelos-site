# Maqueta 3D do Castelo de Castro Laboreiro (estado atual)

Versão 1.0. Gerada por código, à escala 1:1 e georreferenciada (origem no centro do recinto, 42.022746, −8.158370; x para este, y para norte, cotas − 1000; no visor, −z é o norte). É só o monte do castelo, num círculo de 92 m de raio.

## Como reconstruir

```sh
# 1. contorno da cerca, muro entre os recintos, portas e trilhos do OSM (via Overture Maps) -> dados/fontes.json
pip install pyarrow shapely
python pipeline/maquetas/castro-laboreiro/recolher.py

# 2. LiDAR da DGT -> dados/lidar.npz, dados/casas.json e dados/orto.jpg
#    Descarregar do Centro de Dados da DGT (cdd.dgterritorio.gov.pt) para uma pasta:
#    MDT-50cm e MDS-50cm das folhas 197562 e 198562 (2025) e a nuvem de pontos
#    LO-197562-07-2025 e LO-198562-07-2025.
pip install rasterio pyproj scipy pillow "laspy[lazrs]" numpy
python pipeline/maquetas/castro-laboreiro/lidar.py PASTA

# 3. relevo de 25 cm e cor da nuvem -> dados/relevo25.npz e dados/cor25.jpg; classes do chão -> dados/chao.json
pip install bpy==5.2.3 numpy scipy shapely scikit-image trimesh embreex   # Python 3.13
python pipeline/maquetas/castro-laboreiro/relevo.py PONTOS.npy   # x, y, cota-1000, classe, r, g, b
python pipeline/maquetas/castro-laboreiro/chao.py

# 4. maqueta -> public/maquetas/castro-laboreiro/castro-laboreiro.glb (Draco); --rapido só o GLB bruto, --capa a capa
python pipeline/maquetas/castro-laboreiro/construir.py
python pipeline/maquetas/castro-laboreiro/verificar_chao.py   # tem de dar zero
```

O `bpy` do PyPI não traz o Draco: o script comprime o GLB com `npx @gltf-transform/cli draco` (é preciso Node).

## Como está feita

- `dados/tracado.json`: borda de fora, borda de dentro e topo de cada pano, ponto a ponto, da fotogrametria (câmaras das fotografias resolvidas contra a nuvem LiDAR). É a fonte do traçado; `pecas/planta.py` lê-a.
- `dados/contornos.json`: silhuetas dos penedos seguidas nas fotografias e projetadas pelas câmaras no plano de cada face.
- `pecas/muros.py`: panos pedra a pedra, com fiadas, coroamento (em degraus; nos panos de nascente, em declive contínuo, `rampas()`) e miolo. `pecas/portas.py`: arcos, aduelas, túneis e folhas.
- `pecas/penedos.py` e `pecas/rochas.py`: penedos esculpidos (campo de distâncias e cubos marchantes), limitados em cima pelo relevo medido.
- `pecas/terreno.py`: relevo de 25 cm limpo debaixo dos muros e dos penedos. O chão é uma triangulação única por classes (`kit/chao.py`); as encostas a pique são sempre rocha.
- `pecas/pequenas.py`: capela, alicerces, tanques, marco, corrimão, degraus e muretes.
- `pecas/plantas.py`: erva, giestas, urzes, fetos e árvores. São geometria de hastes e folhas soltas, não folhas recortadas por alfa (a oclusão ambiental do visor desenha os recortes como retângulos escuros). Cada modelo repete-se por instâncias (`EXT_mesh_gpu_instancing`): o `saida/castro-laboreiro-bruto.glb`, que o `tecnico.py` mede, tem uma planta por nó; o publicado tem uma malha por modelo.
- `pecas/materiais.py`: texturas procedimentais (líquen, diaclases, erva seca) guardadas em `saida/` enquanto o código não mudar. A cor de vértice no glTF não passa de 1, por isso as texturas têm uma folga (`FOLGA_PEDRA`, `MEDIA_ERVA`, `MEDIA_SAIBRO`).
- `verificar_chao.py`: buracos, costas à vista, passagens das portas livres, chão por cima dos topos e frestas no pé dos muros.

## Fontes e limitações

A interpretação está em `src/data/maquetas/castro-laboreiro.json`: estado, confiança, medidas, fontes, limitações e placas. Cada elemento é um objeto próprio no GLB (`userData.elemento`).
