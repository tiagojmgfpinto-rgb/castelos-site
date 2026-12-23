"""Peniche: o traçado à mão — linhas das muralhas, canhoneiras contadas, plantas dos edifícios e do lado da vila.

As linhas foram marcadas sobre o MDS do LiDAR 2024 e a ortofoto de 2025 e afinadas ao maior degrau do MDS (a aresta de
fora do parapeito, erro c. 0,2 m). As canhoneiras são intervalos medidos no perfil do MDS ao longo de cada pano e
conferidos na contagem das fotografias. Todas as linhas em metros da cena (x este, y norte).

Cada muralha: pts = [(x, y, topo do parapeito, chão de dentro)], fora = +1 se o exterior fica à esquerda de quem percorre
a linha (−1 à direita), esp = espessura do parapeito, alv = altura máxima da alvenaria abaixo do topo (por baixo é rocha),
vaos = {índice do troço: [(distância ao início do troço, largura por fora[, início e fim por dentro])]}, soleira = altura da soleira acima do chão de dentro.
"""
import numpy as np

EIXO = np.array([0.8330, -0.5533])   # eixo dos pavilhões (para nascente-sul)
ORTO = np.array([0.5533, 0.8330])    # perpendicular (para norte-nascente)

PORTA_S = 40.7  # distância, ao longo do pano norte, a que está a porta da ponte

MURALHAS = [
    dict(nome="Poente_sul", fora=1, esp=2.4, alv=13.0, soleira=0.45, pts=[
        (-98.3, -16.2, 19.4, 18.6), (-103.66, -14.98, 19.4, 18.5), (-110.91, -23.22, 18.9, 18.2), (-114.55, -22.18, 18.8, 18.1),
        (-128.7, -35.7, 18.7, 17.9), (-130.53, -37.32, 18.7, 17.9), (-147.58, -34.83, 19.3, 18.0),
        (-117.26, -4.75, 19.9, 18.5), (-113.81, -8.17, 20.1, 18.6), (-104.3, 0.65, 20.3, 19.0),
        (-121.23, 23.5, 21.2, 20.0), (-79.31, 35.99, 21.5, 20.1), (-64.42, 19.35, 21.5, 20.2),
        (-54.71, 28.0, 24.0, 23.0), (-32.77, 47.55, 23.9, 23.4), (-23.4, 51.9, 23.9, 23.3)],
        vaos={3: [(6.0, 1.0), (13.0, 1.0)], 6: [(9.0, 5.4, 10.2, 11.7), (17.0, 4.8, 18.0, 19.35), (26.6, 2.4, 26.0, 27.6), (34.9, 2.0, 34.2, 35.6)], 8: [(6.5, 0.9)],
              9: [(5.8, 1.0), (13.4, 1.0), (21.1, 1.0)], 10: [(9.9, 1.0), (18.0, 1.0), (26.4, 1.0), (34.6, 1.0)],
              11: [(7.6, 1.0), (14.3, 1.0)]}),
    # aqui o topo cai para fora e o cordão corre mais baixo do que o chão de dentro (cotas tiradas de c33 e c34)
    dict(nome="Baluarte_norte", fora=1, esp=2.4, alv=13.0, soleira=0.45, queda=0.42,
         cordao_z=[(0, 0.0, 19.95), (1, 0.0, 20.1), (2, 0.0, 20.45), (3, 0.0, 19.35), (4, 0.0, 18.3), (4, 35.0, 16.85), (4, 60.0, 16.3),
                   (5, 0.0, 15.95), (5, 17.4, 15.35), (6, 0.0, 15.2)], pts=[
        (-31.2, 47.8, 21.9, 20.7), (-44.92, 62.48, 21.7, 20.3), (-24.86, 104.56, 21.9, 20.5), (25.79, 76.16, 20.4, 19.4),
        (20.1, 58.96, 20.1, 19.5), (93.1, 37.53, 17.2, 15.7), (98.27, 59.31, 17.0, 15.3)],
        vaos={0: [(10.0, 0.9), (15.5, 0.9)], 1: [(6.5, 1.0), (17.5, 1.0), (28.6, 1.0), (39.9, 1.0)],
              2: [(12.1, 1.0), (23.6, 1.0), (35.0, 1.0), (46.3, 1.0)], 3: [(4.3, 0.9), (9.7, 0.9), (15.2, 0.9)],
              4: [(18.9, 1.0), (60.4, 1.0)], 5: [(10.5, 1.0), (18.0, 1.0)]}),
    dict(nome="Porto", fora=1, esp=2.6, alv=11.5, soleira=0.3, bisel=0.55, pts=[
        (98.27, 59.31, 17.1, 15.2), (149.87, 59.95, 16.4, 14.4), (133.62, 34.39, 15.6, 14.0), (127.29, 36.71, 15.5, 14.0),
        (118.47, 11.56, 15.5, 14.0), (124.05, 8.07, 15.4, 13.95), (122.25, -11.67, 15.4, 13.9), (102.6, -6.35, 15.4, 13.9)],
        vaos={0: [(9.4, 1.6), (17.0, 1.6), (24.3, 1.6), (31.8, 1.6), (39.4, 1.6)],
              1: [(11.1, 1.2), (15.5, 1.2), (19.9, 1.2), (24.1, 1.2)], 2: [(3.7, 1.2)],
              3: [(4.0, 1.2), (9.1, 1.2), (14.1, 1.2), (19.1, 1.2), (24.1, 1.2)], 4: [(3.6, 1.2)],
              5: [(5.0, 1.2), (9.2, 1.2), (13.3, 1.2)], 6: [(6.8, 1.2), (11.1, 1.2), (15.3, 1.2)]}),
    # cavaleiro por trás do baluarte norte (o degrau de panos sobrepostos de V08)
    dict(nome="Cavaleiro", fora=1, esp=2.2, alv=6.0, soleira=0.45, cordao_z=[(0, 0.0, 22.95), (3, 0.0, 22.95)], pts=[
        (-22.9, 52.3, 23.9, 23.3), (-26.5, 57.4, 25.1, 23.7), (-14.34, 88.28, 25.2, 23.7), (11.17, 64.18, 24.9, 23.6)],
        vaos={1: [(18.2, 1.1), (23.05, 1.1)], 2: [(10.6, 1.0), (15.4, 1.0)]}, fim_parapeito=2),
    # parapeito SO, para o mar: merlões em caixa largos com erva em cima
    dict(nome="Mar_SO1", fora=-1, esp=4.0, alv=6.0, soleira=0.1, cordao=False, caixa=True, pts=[
        (-97.6, -15.7, 15.5, 13.7), (-66.6, -19.3, 15.3, 13.7)],
        merloes=[(4.8, 7.6), (9.0, 12.0), (14.3, 17.0), (18.6, 21.6), (23.7, 26.0), (27.7, 30.6)]),
    dict(nome="Mar_SO2", fora=-1, esp=1.9, alv=6.5, soleira=0.1, cordao=False, caixa=True, pts=[
        (-63.6, -20.6, 15.2, 13.6), (-63.5, -41.8, 15.2, 13.4)], merloes=[(0.0, 2.2), (3.4, 6.4), (7.6, 9.4), (10.6, 19.0)]),
    dict(nome="Mar_SO3", fora=-1, esp=4.0, alv=5.5, soleira=0.1, cordao=False, caixa=True, pts=[
        (-63.5, -41.8, 15.3, 13.4), (-44.21, -47.0, 15.2, 13.3), (-34.85, -56.6, 15.2, 13.3), (-24.9, -64.4, 15.1, 13.2)],
        merloes=[(0.0, 2.3), (4.2, 6.7), (8.4, 11.4), (13.3, 16.0), (17.9, 20.6), (22.4, 24.9), (26.6, 28.6), (31.2, 34.0), (35.8, 38.0),
                 (39.6, 42.4)]),
    # muro baixo que contorna o Fortim pelo lado do mar
    dict(nome="Esporao", fora=-1, esp=0.9, alv=4.4, soleira=0.9, cordao=False, pts=[
        (-24.9, -64.4, 14.2, 13.1), (-21.22, -77.18, 14.0, 12.8), (-5.59, -81.03, 14.1, 12.8), (2.87, -73.92, 14.3, 12.8),
        (8.9, -58.6, 14.3, 12.9)], vaos={}),
    # parapeito SE: merlões compridos de topo inclinado para fora; amarelo só nas canhoneiras e por dentro
    dict(nome="Mar_SE1", fora=-1, esp=3.4, alv=3.6, soleira=0.45, cordao=False, inclinado=True, pts=[
        (8.9, -58.6, 14.9, 12.9), (14.6, -44.8, 14.9, 13.0), (12.4, -40.9, 14.9, 13.0)],
        tapa=0.55, merloes=[(0.0, 2.8), (3.7, 7.2), (8.1, 11.6), (12.5, 14.93)]),
    dict(nome="Mar_SE2", fora=-1, esp=2.1, alv=5.1, soleira=0.85, cordao=False, inclinado=True, pts=[
        (12.4, -40.9, 14.9, 13.0), (13.1, -39.03, 14.88, 13.0), (61.82, 17.22, 13.35, 11.3)],
        merloes=[(2.0, 4.5), (6.1, 10.0), (11.7, 15.2), (17.1, 20.7), (22.3, 26.4), (28.1, 31.8), (33.3, 37.2), (38.7, 42.5),
                 (44.1, 48.0), (49.7, 53.4), (55.1, 59.0), (60.7, 64.2), (66.1, 69.9), (71.6, 75.2)]),
    # a baía da boca do túnel, até ao baluarte SE do porto
    dict(nome="Baia", fora=-1, esp=0.8, alv=12.0, soleira=0.9, cordao=False, pts=[
        (61.82, 17.22, 12.95, 11.2), (62.7, 18.7, 12.7, 11.0), (64.3, 19.7, 12.4, 10.8), (71.6, 21.7, 11.95, 10.1), (73.8, 21.4, 11.2, 9.85),
        (79.0, 20.1, 10.85, 9.65), (82.0, 18.4, 10.95, 9.45), (82.2, 8.6, 10.9, 9.2), (84.8, 8.4, 10.9, 9.1), (85.0, 1.7, 10.9, 9.0),
        (91.5, 0.3, 11.0, 9.0), (99.4, -2.5, 10.85, 9.0), (102.8, -2.9, 10.8, 9.0)], vaos={}),
]

# muros de dentro (lado dos pátios): brancos, sem canhoneiras. pts = (x, y, topo, chão de cima)
MUROS_DENTRO = [
    # muro branco do adarve, da porta da ponte à curva para o baluarte do porto
    dict(nome="Muro_adarve", fora=-1, esp=0.7, mat="cal", capa=True, pts=[(52.45, 35.82, 17.3, 16.7), (74.3, 29.3, 16.9, 15.9)]),
    # daí para nascente os panos são de pedra à vista, com a esquina curva (c51, c52)
    dict(nome="Muro_curvo", fora=-1, esp=0.7, mat="muro_pedra", capa=True, pts=[
        (74.1, 30.5, 16.8, 15.9), (87.5, 26.4, 16.6, 15.6), (90.4, 25.7, 16.55, 15.5), (93.5, 25.5, 16.5, 15.4), (96.6, 26.1, 16.45, 15.35),
        (99.3, 27.7, 16.4, 15.3), (101.5, 30.0, 16.35, 15.25), (103.36, 32.57, 16.3, 15.2)]),
    dict(nome="Muro_porto", fora=-1, esp=0.7, mat="muro_pedra", capa=True, pts=[
        (103.36, 32.57, 15.2, 14.2), (111.59, 30.32, 14.9, 14.1), (105.15, 11.64, 14.9, 14.0), (108.73, 9.54, 14.9, 14.0),
        (103.6, -5.4, 14.9, 13.9)]),
    # muro branco alto por trás da ala curva, a suster o terrapleno
    dict(nome="Muro_ala", fora=-1, esp=0.45, mat="cal", capa=False, pts=[
        (-93.03, 7.65, 20.1, 19.5), (-98.31, 15.38, 20.3, 19.9), (-84.60, 20.68, 20.3, 19.8), (-79.82, 16.29, 20.3, 19.9), (-74.00, 9.66, 20.5, 20.0), (-70.68, 7.48, 20.5, 20.0), (-66.55, 6.55, 20.5, 20.1), (-62.44, 6.55, 20.5, 20.2), (-57.32, 7.98, 20.5, 20.3), (-53.73, 10.24, 21.2, 20.5), (-49.76, 13.90, 22.0, 21.2), (-47.25, 17.32, 22.8, 22.0), (-43.68, 21.45, 24.1, 23.2), (-36.04, 18.03, 24.2, 23.4), (-13.83, 50.95, 24.1, 23.5)]),
    # muro branco em talude do socalco a norte do bloco alto (por baixo das janelas do lado da vila)
    dict(nome="Muro_socalco", fora=1, esp=0.6, mat="cal", capa=False, pts=[
        (11.17, 64.18, 24.0, 23.5), (9.0, 61.4, 23.9, 23.5), (31.4, 47.3, 23.8, 23.4), (28.35, 39.5, 23.8, 23.4)]),
    # muro amarelo da rampa, entre o bloco da capela e o parlatório
    dict(nome="Muro_amarelo", fora=-1, esp=0.5, mat="ocre_muro", capa=False, pts=[
        (31.7, 42.2, 18.5, 17.8), (38.0, 39.9, 18.0, 17.3), (45.0, 37.2, 17.2, 16.8)]),
]

# As guaritas são sextavadas (c68, c69, c20, c17 mostram três faces, a da frente com metade da largura). O centro e o
# fecho da cúpula são as células mais altas do MDS; a face da janela é a que a fotografia mostra com a janela quadrada.
GUARITAS = [  # (nome, centro, azimute da face da janela em graus desde nascente, cota do fecho da cúpula)
    ("Guarita_poente", (-120.4, 23.5), 161, 22.75),
    ("Guarita_bico_SO", (-147.2, -34.4), 208, 20.85),
    ("Guarita_torre", (-44.0, 62.4), 185, 23.3),
    ("Guarita_ponta_norte", (-24.6, 103.9), 90, 23.6),
    ("Guarita_jardim", (25.1, 76.35), 30, 22.0),
    ("Guarita_fosso", (99.5, 58.9), 135, 18.3),
    ("Guarita_porto_NE", (149.4, 59.6), -31, 17.1),
    ("Guarita_porto_SE", (122.45, -11.4), 5, 16.35),
]

# ---------------------------------------------------------------- edifícios da antiga prisão (plantas do MDS)
PAV_SUL = [(-39.0, -4.7), (-9.74, -24.6), (-4.3, -13.9), (-32.4, 4.3)]
CORPO2 = [(-27.6, 11.8), (0.62, -7.45), (8.97, 6.67), (4.9, 9.3), (2.6, 6.1), (-21.35, 21.5)]   # acaba onde começa o pano da capela (degrau 23,8→24,3 do MDS)
BRACO = [(8.97, 6.67), (18.75, 23.2), (12.2, 27.6), (2.4, 10.9)]
ALTO = [(-14.3, 55.4), (-7.45, 50.2), (15.4, 34.9), (11.7, 28.0), (18.75, 23.2), (28.37, 39.42), (-9.78, 62.6)]
CORPO20 = [(-49.0, 13.6), (-41.3, 8.9), (-36.0, 18.4), (-43.9, 22.0)]
# galeria baixa (cobertura 19,2) ao longo do pátio, com o topo norte mais baixo (18,6)
LIGACAO = [(-4.6, -13.6), (0.5, -7.5), (-3.6, -4.6), (-9.0, -10.8)]   # corpo baixo entre o pavilhão sul e o 2.º corpo
PRISMA = [(-14.2, 53.6), (-13.3, 50.4), (-10.6, 50.9), (-11.6, 54.0)]
GALERIA = [(-40.2, -1.6), (-36.6, 4.4), (-13.0, 41.0), (-6.3, 50.9), (-14.2, 51.2), (-36.2, 18.6), (-41.3, 8.9)]
GALERIA_NAS = [(2.2, 12.3), (12.2, 27.6), (14.4, 35.6), (12.6, 36.6), (0.4, 15.6)]   # corredor baixo a nascente do pátio
GALERIA_SUL = [(2.2, 12.3), (0.6, 15.4), (-8.3, 15.6), (-9.2, 13.8), (0.8, 7.4)]      # e a sul
# fachada da ala curva, do extremo poente ao pavilhão sul
ALA = [(-98.9, -12.4), (-96.6, -10.0), (-94.4, -7.4), (-92.6, -4.4), (-91.7, -1.4), (-91.3, 1.6), (-91.7, 4.8), (-93.2, 8.6),
       (-88.4, 13.2), (-86.2, 11.6), (-84.2, 9.7), (-82.0, 7.2), (-80.0, 5.1), (-78.2, 3.5), (-76.4, 2.2), (-74.4, 1.1), (-72.3, 0.2),
       (-70.2, -0.5), (-68.0, -1.0), (-65.8, -1.35), (-63.5, -1.45), (-61.2, -1.25), (-59.0, -0.85), (-56.8, -0.05), (-54.6, 0.95),
       (-52.2, 2.4), (-49.8, 4.2), (-40.2, -2.6)]
# vãos da ala, pela posição projetada da V04: (x aproximado na fachada, tipo)
ALA_VAOS = [(-84.2, "j"), (-83.0, "j"), (-82.0, "j"), (-80.9, "j"), (-78.4, "j"), (-77.1, "j"), (-75.8, "j"), (-73.8, "p"),
            (-71.6, "j"), (-70.1, "j"), (-68.6, "j"), (-66.3, "p"), (-64.1, "j"), (-62.6, "j"), (-61.0, "j"), (-58.9, "p"),
            (-56.9, "j"), (-55.5, "j"), (-54.2, "j"), (-52.2, "p")]
ALA_RETO = [(-48.9, "b"), (-47.4, "b"), (-45.9, "b"), (-44.6, "b"), (-43.3, "b")]   # o portão azul fica no vão entre a ala e o pavilhão sul (V01)

# fachada nascente: do canto do 2.º corpo ao canto do bloco alto (s em metros ao longo dela)
FN_A, FN_B = np.array([0.62, -7.45]), np.array([28.37, 39.42])

# parlatório (cobertura 15,8), com a ponta redonda e a reentrância do lado da rampa (MDS e ortofoto 2025)
PARLATORIO = [(38.0, 31.2), (36.4, 32.4), (34.7, 32.9), (33.2, 32.2), (32.1, 30.6), (31.8, 28.8), (32.3, 27.2), (33.6, 26.05), (35.2, 25.5), (49.0, 21.45),
              (50.0, 21.8), (50.5, 22.8), (53.6, 34.6), (47.4, 36.8), (45.9, 36.1), (41.1, 31.4), (39.6, 30.9)]

# ---------------------------------------------------------------- lado da vila
GLACIS = [  # muro baixo contínuo que fecha o fosso seco
    [(-165.5, -48.0), (-162.5, -41.0), (-171.5, -34.5), (-131.6, 4.5), (-157.0, 39.0), (-83.6, 60.0), (-87.6, 85.0), (-66.4, 74.0),
     (-35.8, 139.0), (5.0, 115.6)],
    [(8.0, 114.0), (37.6, 97.4)]]
REVELIM_FORA = [(31.6, 93.2, 16.9, 14.6), (79.4, 119.8, 15.6, 13.6), (103.6, 77.4, 14.6, 13.2)]
REVELIM_DENTRO = [(103.6, 77.4), (86.6, 77.2), (74.0, 101.6), (65.0, 96.7), (48.2, 86.6), (31.6, 93.2)]
# pavilhão do museu dentro do revelim: laje branca plana, com um jardim rebaixado a nascente (ortofoto 2025 e MDS)
MUSEU = [(86.9, 77.6), (102.4, 77.7), (101.4, 78.6), (96.0, 78.6), (88.7, 92.3), (91.6, 94.4), (88.2, 100.6), (84.6, 100.6), (81.6, 106.4), (74.6, 101.6)]
JARDIM_MUSEU = [(96.0, 78.6), (101.4, 78.6), (91.6, 94.4), (88.7, 92.3)]
CORTEN = [(48.6, 86.2), (64.6, 95.9)]
ESPLANADA_CAMINHO = [(-168, 52), (-120, 74), (-62, 112), (-22, 160)]
PASSADICO = [(-150.0, 62.0), (-166.0, 47.0), (-176.0, 30.0), (-181.0, 10.0), (-184.0, -8.0), (-185.5, -22.0)]
MURO_FOSSO = [(107.5, 77.2, 9.6), (110.0, 75.6, 9.4), (120.8, 65.6, 8.6), (121.0, 60.6, 8.4)]

# janelas e portas dos quartéis por trás destes muros (V01, c49, c51, c52): (s ao longo do muro, tipo): j = janela, f = fresta, p = porta
VAOS_MUROS = {
    "Muro_adarve": [(6.9, "j"), (10.1, "p"), (13.3, "j"), (17.2, "j"), (19.0, "j"), (20.8, "j")],
    "Muro_curvo": [(1.9, "j"), (3.6, "j"), (6.6, "j"), (8.3, "j"), (10.0, "j"), (14.2, "j"), (15.9, "j"), (22.0, "j"), (23.6, "j"), (25.3, "f"), (27.2, "p")],
    "Muro_porto": [(3.0, "j"), (4.7, "j"), (6.4, "j"), (9.9, "p"), (12.0, "j"), (13.7, "j"), (18.0, "j"), (19.7, "j"), (35.0, "j"), (36.7, "j"),
                   (40.3, "p"), (42.6, "j"), (44.3, "j"), (46.0, "j")]}

# muro branco da rampa que sobe da praça para o portal, encostado ao parlatório (c44, c48)
MURO_RAMPA = [(21.3, 10.3, 12.74), (31.9, 26.9, 14.17)]

# lado do porto (ortofoto de 2025, c16 e c24): muro baixo de betão entre o terreiro ao pé dos panos e o estacionamento,
# e o muro que segura o enrocamento; os dois seguem até à borda da base
MURO_PORTO_BAIXO = [(153.8, 59.0), (157.1, 53.8), (154.5, 45.8), (151.9, 39.7), (146.8, 28.9), (145.6, 22.8), (145.8, 17.6), (147.7, 14.3), (154.3, 8.7), (163.7, 1.6), (167.5, -2.0)]
MURO_ENROCAMENTO = [(126.4, 1.2), (132.2, -1.7), (145.0, -8.4), (163.0, -17.9), (167.0, -20.0)]
ENROCAMENTO = [(124.6, 0.6), (132.0, -2.6), (145.0, -9.4), (171.0, -23.4), (171.0, -36.0), (145.0, -28.0), (131.0, -19.0), (118.0, -15.5), (102.0, -13.0), (102.0, -8.6), (124.2, -13.2)]
TERREIRO = [(98.0, 60.5), (150.5, 60.8), (153.8, 59.0), (157.1, 53.8), (154.5, 45.8), (151.9, 39.7), (146.8, 28.9), (145.6, 22.8), (145.8, 17.6), (147.7, 14.3), (154.3, 8.7), (163.7, 1.6), (176.0, -10.0),
            (171.0, -22.6), (145.0, -8.8), (132.2, -2.0), (122.0, 2.0), (115.0, 12.0), (124.0, 37.0), (131.0, 36.0), (146.0, 58.0)]
# lajedo à vista a poente da ponte, ao pé do pano (V06, ortofoto de 2025)
LAJEDO_PONTE = [(53.0, 62.0), (58.5, 62.6), (60.6, 58.5), (58.6, 51.4), (55.8, 50.0), (52.4, 52.0)]
