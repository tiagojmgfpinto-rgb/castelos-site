"""Acrescenta ao JSON do visor (src/data/maquetas/silves.json) a lista de elementos, com as medidas e as âncoras
que o construir.py gravou em dados/medidas.json. Corre depois do construir.py:
    python pipeline/maquetas/silves/visor_elementos.py            # só medidas e âncoras; os textos do JSON ficam
    python pipeline/maquetas/silves/visor_elementos.py --textos   # repõe também os textos daqui (os do JSON foram revistos no PR 172)
"""
import json
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
JS = AQUI.parents[2] / "src" / "data" / "maquetas" / "silves.json"
M = json.loads((AQUI / "dados" / "medidas.json").read_text())
A = M["ancoras"]
T = M["torres"]


def n(v, c=1):
    return f"{v:.{c}f}".replace(".", ",")


def pl(t):
    a, b = sorted(T[t]["planta"], reverse=True)
    return f"{n(a)} × {n(b)} m"


PC = M["porta_cidade"]
CG = M["casa_guarda"]
CI = M["cisterna"]
BR = M["bracos_albarras"]
ESC = M["escavacoes"]
SE = M["se"]
CHA = M["casa_cha"]
TR = M["traicao"]
EL = [
    dict(id="menagem", nome="Torre de menagem", grupo="Torre", estado="estado-atual", confianca="alta",
         descricao="A maior torre da alcáçova, no canto norte, saliente da muralha. Cunhais em silhares de grés vermelho e faces de pedra miúda com muita argamassa clara, com as escorrências escuras e a vegetação a pender da face nascente; terraço com merlões retangulares, seis nas faces curtas e nove nas compridas, alguns com seteira. Entra-se pelo adarve, por uma porta em arco na face sul.",
         medidas=f"Planta de {pl('menagem')}; merlões a {n(T['menagem']['merloes_pontas'], 2)} m e terraço a {n(T['menagem']['terraco'])} m de altitude, c. 12 m acima do chão de fora (LiDAR 2024).",
         fontes=["lidar", "osm", "commons"], resumo="A maior das onze torres", ancora=A["menagem"]),
    dict(id="porta", nome="Porta e casa da guarda", grupo="Muralhas", estado="estado-atual", confianca="média",
         descricao="Entra-se por um arco de volta perfeita na face poente da casa da guarda, logo a norte da torre da porta e recuado em relação a ela, com a estátua de bronze de D. Sancho I diante da torre. Dentro, o corredor abobadado, de calçada e com as folhas de madeira abertas, vira a norte e sobe até ao recinto (porta em cotovelo; o traçado do corredor de saída é hipótese). Por cima, o caminho de ronda a poente e a sul e, no resto, um telhado duplo de duas águas.",
         medidas=f"Arco de {n(CG['arco_entrada'][0])} m de largura e c. {n(CG['arco_entrada'][1] - CG['z_in'])} m ao fecho; soleira a {n(CG['z_in'])} m e recinto a {n(CG['z_out'])} m; casa da guarda de {n(CG['planta'][0])} × {n(CG['planta'][1])} m, caminho de ronda a {n(CG['caminho_de_ronda'], 2)} m e cumes do telhado a {n(CG['telhado'][1])} m (LiDAR e fotografias).",
         fontes=["lidar", "commons", "fotos"], resumo="Arco ao lado da estátua de D. Sancho I", ancora=A["porta"],
         desde=1965, desdeTexto="estátua de D. Sancho I de Leopoldo de Almeida, 1965"),
    dict(id="albarra_sueste", nome="Torre albarrã de sueste", grupo="Torre", estado="estado-atual", confianca="média",
         descricao="Torre destacada da muralha e ligada a ela por um braço com adarve e merlões, atravessado por um arco alto por onde se passa ao pé da muralha. A metade de baixo está rebocada a ocre e a de cima é de grés à vista.",
         medidas=f"Torre de c. 7,2 × 7,2 m com merlões a {n(T['albarra_sueste']['merloes_pontas'], 2)} m; braço com adarve a {n(BR['albarra_sueste']['adarve'], 2)} m e chão a {n(BR['albarra_sueste']['chao'])} m; arco de c. 4 m de vão (LiDAR; largura do braço e altura do arco estimadas pelas fotos).",
         fontes=["lidar", "commons"], resumo="Torre destacada com braço em arco", ancora=A["albarra_sueste"]),
    dict(id="albarra_nordeste", nome="Torre albarrã de nordeste", grupo="Torre", estado="estado-atual", confianca="média",
         descricao="A outra albarrã, no canto nordeste, presa ao ângulo da muralha por um braço curto em arco, com merlões por cima.",
         medidas=f"Planta de {pl('albarra_nordeste')}; merlões a {n(T['albarra_nordeste']['merloes_pontas'], 2)} m; braço com adarve a {n(BR['albarra_nordeste']['adarve'], 2)} m (LiDAR).",
         fontes=["lidar", "commons"], resumo="Albarrã do canto nordeste", ancora=A["albarra_nordeste"]),
    dict(id="cisterna", nome="Cisterna da Moura", grupo="Interior", estado="estado-atual", confianca="alta",
         descricao="Grande cisterna almóada de quatro naves com abóbadas de berço sobre doze colunas. À superfície vê-se o extradorso das quatro abóbadas, rebocado e pintado de vermelho-rosa, rodeado por um murete da mesma cor que a norte e a poente segura a encosta.",
         medidas=f"Planta de c. {n(CI['planta'][0])} × {n(CI['planta'][1])} m pelo LiDAR (20 × 16 × 7 m na Wikipédia); extradorso a {n(CI['extradorso'][0])}–{n(CI['extradorso'][1])} m.",
         fontes=["lidar", "wiki"], resumo="Quatro naves abobadadas, 1,3 milhões de litros", ancora=A["cisterna"]),
    dict(id="interior", nome="Jardim e casa de chá", grupo="Interior", estado="estado-atual", confianca="média",
         descricao="O recinto de hoje: um pavilhão quadrado de vidro, com cobertura plana e platibanda de madeira, assente num espelho de água, e à volta a esplanada, o jardim de caminhos de tijolo com sebes, tanques, fonte circular e um anel curvo com três degraus de tijolo à volta do terreiro oval e a esplanada de gravilha clara junto à entrada.",
         medidas=f"Pavilhão de {n(CHA['lado'])} m de lado, com o topo a {n(CHA['topo'], 2)} m e platibanda de {n(CHA['platibanda'])} m (LiDAR); caminhos, canteiros e tanques traçados na ortofoto de 2025.",
         fontes=["lidar", "orto", "commons"], resumo="Pavilhão sobre água e jardim de tijolo", ancora=A["casa_cha"]),
    dict(id="escavacoes", nome="Escavações do Palácio das Varandas", grupo="Interior", estado="estado-atual", confianca="média",
         descricao="A sueste do recinto, as escavações puseram à vista os alicerces de taipa e grés do palácio almóada e das casas à volta, com pátios, compartimentos e ruas; percorrem-se por passadiços de madeira com guarda. Os muros são os que o LiDAR mede acima do fundo das escavações.",
         medidas=f"{ESC['muros']} muros com c. {n(ESC['comprimento_muros_m'], 0)} m de comprimento, 0,6 m de espessura e 0,4 a 2,8 m de altura (no mais alto, a janela geminada de estuque branco com dois arcos de ferradura); {ESC['passadicos']} passadiços de madeira com c. {n(ESC['comprimento_passadicos_m'], 0)} m e guarda de cabos, traçados no ortofotomapa (LiDAR 2024 de 25 cm).",
         fontes=["lidar", "commons"], resumo="Alicerces do palácio e do bairro almóada", ancora=A["escavacoes"]),
    dict(id="segredo", nome="Torre do Segredo", grupo="Torre", estado="estado-atual", confianca="alta",
         descricao="Torre do canto noroeste, onde a muralha da vila se liga à alcáçova.",
         medidas=f"Planta de {pl('segredo')}; merlões a {n(T['segredo']['merloes_pontas'], 2)} m (LiDAR).",
         fontes=["lidar", "osm"], resumo="Onde a cerca da vila encontra a alcáçova", ancora=A["segredo"]),
    dict(id="mulheres", nome="Torre das Mulheres", grupo="Torre", estado="estado-atual", confianca="alta",
         descricao="Torre do canto sudoeste, à esquerda de quem chega à porta.",
         medidas=f"Planta de {pl('mulheres')}; merlões a {n(T['mulheres']['merloes_pontas'], 2)} m (LiDAR).",
         fontes=["lidar", "osm", "commons"], resumo="Canto sudoeste, junto à porta", ancora=A["mulheres"]),
    dict(id="muralha_alcacova", nome="Muralha da alcáçova", grupo="Muralhas", estado="estado-atual", confianca="alta",
         descricao="Nove panos de taipa forrada de grés vermelho, com adarve (guarda de ferro só por cima da escada e junto à casa da guarda) e merlões retangulares, entre onze torres (dez medidas no LiDAR e a casa da guarda). Sobe-se ao adarve norte por uma escada de pedra com patamar, encostada ao muro.",
         medidas=f"Perímetro de c. {M['alcacova']['perimetro_m']} m e área de c. {n(M['alcacova']['area_m2'] / 10000, 2)} ha; panos de 2,4 a 3,0 m de espessura; {M['merloes_alcacova']} merlões (LiDAR e fotografias).",
         fontes=["lidar", "commons", "wiki"], resumo="Caminho de ronda de c. 388 m", ancora=[-50.0, 62.0, 20.0]),
    dict(id="traicao", nome="Porta da Traição", grupo="Muralhas", estado="estado-atual", confianca="média",
         descricao="Postigo em arco de volta perfeita no pano norte da alcáçova, junto à torre do norte. Desce-se até ele por uma escada funda entre dois muros de pedra; a porta é de tábuas e, ao lado, um muro de tijolo segura o terreiro mais alto. Está feita pela fotografia do lado de dentro; por fora não há fotografia e a face da muralha ficou sem o vão.",
         medidas=f"Vão de c. {n(TR['vao'][0])} m de largura e {n(TR['vao'][1] - TR['soleira'])} m ao fecho; soleira a {n(TR['soleira'], 2)} m, {n(TR['desnivel'])} m abaixo do chão junto à muralha (LiDAR); largura e altura do vão pela fotografia.",
         fontes=["lidar", "fotos"], resumo="Postigo ao fundo de uma escada, a norte", ancora=A["traicao"]),
    dict(id="cerca", nome="Muralha da vila", grupo="Muralha_vila", estado="estado-atual", confianca="média",
         descricao="Os troços da cerca da vila que sobrevivem, de taipa forrada de grés, entre as casas e a encosta, com as torres que restam. A poente, a torre de canto junto à rua tem o pé rosado, uma faixa de grés em fiadas e, na metade de cima, taipa e reboco ocre; segue-se um pano de crista gasta, uma falha e uma torre de grés com merlões. A norte, um pilar esguio rebocado a ocre liga-se à cerca por um arco alto.",
         medidas="C. " + n(round(sum(v["comprimento_m"] for k, v in M["cerca"].items() if k not in ("leste_b", "leste_c", "leste_d", "leste_e")), -1), 0) + " m de muralha e dez torres, mais os muros de suporte ao longo das ruas a nascente; torre de canto a sudoeste a c. 37 m de altitude, c. 14 m acima da rua (LiDAR 2024).",
         fontes=["lidar", "osm", "wiki", "commons"], resumo="Cerca urbana de taipa e grés", ancora=A["cerca_norte"]),
    dict(id="porta_cidade", nome="Porta da Cidade", grupo="Muralha_vila", estado="estado-atual", confianca="média",
         descricao="Torreão maciço de grés vermelho, sem merlões, em dois corpos: o de sul, mais alto, fecha em platibanda lisa; o de norte, mais baixo, tem telhado de quatro águas à vista. Duas janelas de sacada de moldura clara e caixilho branco; a de norte abre para uma varanda corrida. Entra-se do largo por um arco alto e estreito, com um segundo arco por dentro e teto de madeira, e sai-se para a vila por um arco baixo e largo. Sobe-se ao terraço e à porta do corpo norte por uma escada de pedra escura entre dois muretes em rampa.",
         medidas=f"Planta de c. 20 × 12 m; platibanda do corpo sul a {n(PC['platibanda_sul'])} m, c. {n(PC['platibanda_sul'] - PC['chao_largo'], 0)} m acima do largo; beirado do corpo norte a {n(PC['beirado_norte'])} m; arco do largo com {n(PC['arco_poente'][0], 2)} m de vão e fecho a {n(PC['arco_poente'][1])} m; {PC['degraus']} degraus até ao terraço, a {n(PC['terraco_norte'])} m (LiDAR e fotografias).",
         fontes=["lidar", "osm", "commons"], resumo="Torreão da Porta de Loulé, século XIV", ancora=A["porta_cidade"], desde=1300,
         desdeTexto="século XIV"),
    dict(id="se", nome="Sé de Silves", grupo="Se", estado="estado-atual", confianca="média",
         descricao="Antiga catedral, junto à alcáçova. A cabeceira e o transepto, de grés vermelho, são a parte medieval mais antiga, com capela-mor poligonal e merlões. A fachada caiada tem ao centro um corpo de grés com o portal de arcos quebrados. A torre sineira e o remate da fachada são das obras feitas depois do terramoto de 1755; a Porta do Sol, a sul, é do século XVIII.",
         medidas=f"C. {n(SE['comprimento'], 0)} m de comprimento e {n(SE['transepto'], 0)} m de largura no transepto; cumeeira das naves a {n(SE['cumeeira_nave'])} m e topo da cúpula da torre a {n(SE['cupula'])} m de altitude (LiDAR e fotografias).",
         fontes=["lidar", "orto", "commons", "wiki"], resumo="Antiga catedral gótica, em grés e cal", ancora=A["se"], desde=1268,
         desdeTexto="séculos XIII–XVIII"),
]
d = json.loads(JS.read_text())
if "--textos" not in sys.argv:
    velhos = {e["id"]: e for e in d["elementos"]}
    d["elementos"] = [{**velhos.get(e["id"], e), "medidas": e["medidas"], "ancora": e["ancora"]} for e in EL]
    JS.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n")
    print(len(EL), "elementos (textos do JSON mantidos)")
    sys.exit()
d["elementos"] = EL
d["versao"], d["data"], d["detalheChao"] = "0.5", "2026-12-28", {"escalas": [1.8, 6.5], "forca": 1.2}
F = d["fontes"]
F["orto"] = {"titulo": "DGT, Ortofotomapa 2025, 25 cm (CC BY 4.0). Solo natural da maqueta (limpo de sombras, telhados e árvores), ruas, caminhos da encosta, casa de chá, jardim e esplanadas do recinto.",
             "url": "https://cdd.dgterritorio.gov.pt"}
F["osm"]["titulo"] = "© colaboradores do OpenStreetMap (ODbL), via Overture Maps: troços da muralha da vila, torres da cerca, Porta de Loulé e nomes das torres da alcáçova (2026-10-21.0) e eixos das ruas (2026-12-16.0)."
F["lidar"]["titulo"] = "DGT, LiDAR 2024: nuvem de pontos classificada com cor e MDT/MDS de 50 cm, folhas 172025, 172026, 173025 e 173026 (CC BY 4.0). Planta e cotas dos nove panos da alcáçova (estação a cada 0,5 m), das dez torres, da casa da guarda, da cisterna, da casa de chá, da cerca da vila (estação a cada metro), das suas torres e do torreão da Porta da Cidade, do chão e das árvores."
F["commons"]["titulo"] = "Wikimedia Commons, categorias «Castelo de Silves», «Muralhas de Silves» e «Portas de Silves» (fotografias de referência, várias com GPS): porta e estátua (023, 102), corredor da porta (101), adarves, torre do Centro e merlões (004, 046, 076), albarrãs (020, 030, 110), recinto e jardim (038, 064, 065), torres da cerca (081–083), Porta da Cidade (086–088)."
F["flickr"] = {"titulo": "Flickr: fotografias de referência das torres, das escavações e da Porta da Cidade (não publicadas aqui)"}
d["limitacoes"] = [
    "Não foi usada planta cotada nem o SIPA (não respondeu). A planta e as cotas vêm da nuvem de pontos do LiDAR de 2024: cada pano da alcáçova foi medido numa estação a cada 0,5 m e cada torre ajustada a um retângulo. O erro esperado em planta é de 0,2 a 0,4 m.",
    "Os merlões estão contados nas fotografias ou na nuvem do LiDAR nas dez torres e na superfície do LiDAR em três panos; nos outros panos vão a passo constante. A face poente da albarrã de nordeste não tem fotografia: leva os três das faces vizinhas. A posição de cada seteira da menagem é aproximada.",
    "A pedra é fotográfica mas não é a de cada parede: os silhares dos cunhais, as manchas de argamassa e as escorrências seguem o padrão das fotografias, não a pedra a pedra.",
    "O corredor da porta da alcáçova por dentro, que vira a norte e sobe em rampa até ao recinto, está desenhado por hipótese a partir de uma única fotografia. Na Porta da Cidade, a sala entre os três arcos também é hipótese.",
    "Os braços das duas albarrãs têm o arco por baixo, como nas fotografias, mas a largura do braço (3,0–3,2 m) e a altura do arco são estimadas.",
    "A cerca da vila vem da nuvem do LiDAR, troço a troço, conferida com fotografias só a poente e na encosta norte. As torres do norte, uma das do poente e a do sul não têm fotografia de perto: a forma é a da nuvem e o acabamento é por analogia. O troço junto à quinta torre do norte é incerto. Nada foi conferido no Street View.",
    "A Sé está modelada só por fora. A fachada sul das naves não tem fotografia de frente e ficou lisa, só com o volume do LiDAR; a fachada norte está em parte tapada por árvores nas fotografias.",
    "Falta a Cisterna dos Cães. A Porta da Traição só tem fotografia do lado de dentro: por fora o vão não está desenhado. As árvores fora do recinto vêm do LiDAR, sem a espécie; as do jardim estão no sítio da ortofoto, com a forma aproximada. A vila está em volumes cinzentos tirados do LiDAR, sem telhados.",
]
d["epocas"] = [
    {"id": "almoada", "nome": "Alcáçova almóada", "ate": 1940, "periodo": "séculos XII–XIII",
     "texto": "A alcáçova de taipa forrada de grés, com as torres albarrãs e a cisterna da Moura, é provavelmente almóada. D. Sancho I toma a cidade em 1189; a reconquista definitiva é de 1249.",
     "fontes": ["wiki"]},
    {"id": "restauro", "nome": "Restauro da DGEMN", "ate": 2100, "periodo": "década de 1940",
     "texto": "A DGEMN consolida a torre de menagem e refaz os parapeitos e as ameias; em 1965 põe-se a estátua de D. Sancho I à porta.",
     "fontes": ["wiki"]},
]
JS.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n")
print(len(EL), "elementos")
