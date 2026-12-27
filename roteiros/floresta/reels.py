"""Floresta Negra em pé (1080 x 1920), sem o monstro e em laço.   uv run reels.py pt   |   uv run reels.py en

Tudo o que importa fica na área livre do Reels: x de 120 a 960, y de 380 a 1330. O resto é cenário (ver ZONA).
A primeira frase é o que está escrito na carta que chega no fim: o último quadro emenda no primeiro, na imagem e no som.
"""
import json
import math
import os
import re
import subprocess
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # sem isto cada processo reserva 700 MB de memória à toa
os.environ["FORMATO"] = "reels"  # antes de cenas.py, que escolhe o tamanho da tela por aqui
from multiprocessing import Pool

import cv2
import numpy as np
import scipy.io.wavfile as wav
from PIL import ImageChops, ImageFont
from scipy.signal import butter, sosfiltfilt

from audio import AQUI, SR, le, sem_chiado, volume
from cenas import *
from mata import CAPIM, PERTO, TODAS, anda, copa, mata
from textura import imprimir

LINGUA = sys.argv[1] if len(sys.argv) > 1 else "pt"
PASTA, NOME = {"pt": (AQUI, "portugues"), "en": (AQUI / "ingles", "ingles")}[LINGUA]
SAIDA = AQUI.parents[1] / "saida" / f"floresta-negra-reels-{NOME}.mp4"
FPS, COMP = 16, 240 / 136
ZONA = (120, 380, 960, 1330)  # esquerda, alto, direita, baixo: fora disto o aplicativo cobre
LARG, C = ZONA[2] - ZONA[0], W / 2

# Linhas de cada tela: (primeira palavra, última + 1) do bloco. O texto vem da própria narração.
T = {"pt": dict(abre=[(0, 3), (3, 6), (6, 7)], pergunta=[(0, 2), (2, 5), (5, 6), (6, 7)], dia=[(0, 2), (2, 4), (4, 5)], flor=[(5, 7)], noite=[(7, 9)], passo=[(9, 11), (11, 13)], seu=[(13, 16), (16, 18)],
                algo=[(0, 2), (2, 4), (4, 6)], pede=[(6, 7), (7, 8), (8, 10)], cala=[(10, 12), (12, 13)], vivo=[(0, 2), (2, 4)], calou=[(6, 8), (8, 10)], porque=[(10, 11), (11, 12)], grito=12, achado=[(13, 14), (14, 15)],
                diz=[(0, 4), (4, 6), (6, 9)], ceu=[(13, 16), (16, 19)], ve=[(20, 21), (21, 23)], nada=[(23, 26), (26, 27)], vazio=[(0, 1), (1, 3), (3, 4)], todos=[(4, 6), (6, 7)], quietos=7,
                so=(0, 3), ano=3, gritou=6, antena=[[(7, 8), (8, 9)]], quantas=10, mens=13, estrela=(8, 16), viagem=[(0, 3), (3, 5)], data=(6, 8), chega=[(8, 10), (10, 11)]),
     "en": dict(abre=[(0, 3), (3, 6), (6, 7)], pergunta=[(0, 3), (3, 6), (6, 8), (8, 9)], dia=[(0, 1), (1, 3)], flor=[(3, 6)], noite=[(6, 8)], passo=[(8, 10), (10, 12)], seu=[(12, 14), (14, 16)],
                algo=[(0, 1), (1, 4), (4, 6)], pede=[(6, 9), (9, 10), (10, 12)], cala=[(12, 15), (15, 17)], vivo=[(0, 1), (1, 3)], calou=[(6, 8), (8, 10)], porque=[(10, 12), (12, 14)], grito=14, achado=[(15, 16), (16, 17)],
                diz=[(0, 3), (3, 5), (5, 8)], ceu=[(10, 12), (12, 13)], ve=[(14, 15), (15, 17)], nada=[(17, 19), (19, 22)], vazio=[(0, 1), (1, 3), (3, 4)], todos=[(4, 5), (5, 7), (7, 9)], quietos=9,
                so=(0, 2), ano=2, gritou=4, antena=[[(5, 7), (7, 9)], [(9, 11), (11, 12), (12, 13)]], quantas=15, mens=16, estrela=(9, 12), viagem=[(0, 2), (2, 5)], data=(6, 8), chega=[(8, 10), (10, 11)])}[LINGUA]

# ---------- linha do tempo ----------
PAL = {b["bloco"]: b["palavras"] for b in json.loads((PASTA / "narracao.json").read_text(encoding="utf-8"))}
sr, NARR = wav.read(PASTA / "narracao.wav")
assert sr == SR and NARR.ndim == 1, "a narração precisa ser mono, em 48 kHz"
NARR = sem_chiado(NARR.astype(np.float64) / 32768)
FALA0 = .34  # a primeira palavra, contada do começo do laço
# (bloco, primeira palavra, silêncio somado à pausa natural antes dela)
TRECHOS = [("b1", 0, 0), ("b2", 0, .55), ("b3", 0, .35), ("b4", 0, .35), ("b5", 0, .25), ("b5", T["achado"][0][0], .35), ("b6", 0, .5), ("b7", 0, .15), ("b8", 0, .5), ("b9", 0, .15)]
INICIO, CORTES, _soma = {}, [], FALA0 - PAL["b1"][0][1]
for _k, (_b, _i, _s) in enumerate(TRECHOS):
    _soma += _s
    _j = TRECHOS[_k + 1][1] if _k + 1 < len(TRECHOS) and TRECHOS[_k + 1][0] == _b else len(PAL[_b])
    for _q in range(_i, _j):
        INICIO[_b, _q] = PAL[_b][_q][1] + _soma
    CORTES.append((PAL[_b][_i][1], PAL[_b][_j - 1][2], _soma))
for _k, (_a, _z, _x) in enumerate(CORTES):  # cada trecho leva metade do silêncio de cada lado, para não cortar o ar da voz
    _antes, _dep = CORTES[_k - 1][1] if _k else 0, CORTES[_k + 1][0] if _k + 1 < len(CORTES) else len(NARR) / SR
    CORTES[_k] = (max(0, _a - min(.25, (_a - _antes) / 2)), min(len(NARR) / SR, _z + min(.35, (_dep - _z) / 2)), _x)


def P(b, k):
    """Instante em que a palavra k do bloco b começa."""
    return INICIO[b, k]


def FIM(b, k):
    return INICIO[b, k] + PAL[b][k][2] - PAL[b][k][1]


T0 = FIM("b1", 6) + .22  # primeira nota da música: só depois da primeira frase
GRITO, ACHOU, GRITOU, CHEGA = P("b5", T["grito"]), P("b5", T["achado"][0][0]), P("b8", T["gritou"]), P("b9", 10)
_a, _b = T["passo"][1][1] - 1, T["seu"][0][0]
PASSO = (FIM("b3", _a) + P("b3", _b)) / 2 - .12  # o passo soa no silêncio entre as duas frases
VOLTA1, VOLTA2, QUIETO = P("b4", 6) - .1, P("b6", 0) - .25, P("b7", T["quietos"])
SILENCIO = 1.5  # o vídeo acaba mudo, com a carta parada no lugar em que ela abre no começo
TOTAL = math.ceil((CHEGA + 2.0 + SILENCIO) * 8) / 8  # cabe um número inteiro de quadros a 16 e a 24 por segundo: o laço não engasga
CENA = [0, P("b2", 0) - .12, P("b3", 0) - .55, P("b3", T["passo"][0][0]) - .15, PASSO - .04, P("b4", 0) - .3, P("b4", 6) - .12, P("b5", 0) - .15, P("b5", 10) - .12, ACHOU - .1, P("b6", 0) - .25,
        P("b6", T["ceu"][0][0]) - .12, P("b6", T["ve"][0][0]) - .12, P("b6", T["nada"][0][0]) - .1, P("b7", 0) - .12, P("b7", 4) - .12, P("b8", 0) - .15, P("b8", T["antena"][0][0][0]) - .12, P("b9", 0) - .12, P("b9", 5) - .12]
assert CENA == sorted(CENA) and FIM("b9", 10) < TOTAL - .5

# ---------- imagem ----------
PX, QX, CHAO, GENTE, Z = 400, 690, 1312, 2.1, 1.3  # onde a pessoa para; onde está quem gritou; tamanhos
PARA = P("b3", T["passo"][1][0] - 1)  # para de andar quando escuta
CAM = lambda t: -190 * (PARA - t) if t < PARA else min(16 * (t - PARA), 40)
ESPIAS = [(245, 860, .75), (565, 890, .7), (905, 960, .85), (135, 1020, .5), (560, 1130, .6), (925, 1170, .55), (250, 1180, .45), (560, 215, .6), (890, 260, .5), (190, 280, .55)]
VEM = [(780, 860, .8), (750, 895, 1.15), (705, 950, 1.6)]  # o par de olhos que chega mais perto a cada frase
_g, CEU = np.random.default_rng(4), []
for _x, _y, _s in zip(_g.uniform(70, W - 70, 1500), _g.uniform(40, H - 40, 1500), _g.uniform(.6, 1.3, 1500)):
    if abs(_y - MEIO_Y) > 285 and all(abs(_x - q[0]) > 105 * (_s + q[2]) or abs(_y - q[1]) > 55 * (_s + q[2]) for q in CEU):
        CEU.append((_x, _y, _s))


def gradua(cor, k, fundo=PRETO):
    return tuple(int(f + (c - f) * k) for c, f in zip(cor, fundo))


def floresta(d, desl, *a, **k):
    mata(d, desl, *a, zoom=Z, **k)


def cabe(s, teto, fonte=SERIF, larg=LARG):
    """Tamanho da letra: o pedido, ou o maior que cabe na área livre."""
    return min(teto, larg / ImageFont.truetype(fonte, 200).getlength(s) * 200)


def dito(b, i, j):
    s = " ".join(p[0] for p in PAL[b][i:j]).lower()
    return re.sub(r"[,.…]+", "", s) + ("." if (b, j) == ("b1", 7) else "")


def pilha(d, t, b, cortes, y, tetos, de=(0, -900), dur=.6, cor=OSSO, borda=PRETO, inteira=True, x=C, larg=LARG, ordem=None):
    """Linhas centralizadas em volta de y, cada uma do tamanho que couber. inteira = a linha chega junta, na primeira palavra."""
    linhas = [dito(b, i, j) for i, j in cortes]
    tams = [cabe(s, q, larg=larg) for s, q in zip(linhas, tetos)]
    y -= sum(tams) * 1.08 / 2
    for k, ((i, j), s, tam) in enumerate(zip(cortes, linhas, tams)):
        y += tam * .54
        v = de[k] if isinstance(de, list) else de
        if inteira:
            palavra(d, t, s, x, y, tam, P(b, i) - .08, v, dur, cor, borda=borda)
        else:
            linha(d, t, s.split(" "), y, tam, [P(b, q) - .08 for q in range(i, j)], v, dur, cor, borda=borda, x=x)
        y += tam * .54
    return y, tams


def berro(d, t, s, x, y, teto, t0, cor, borda, treme=14):
    e = treme * math.exp(-max(0, t - t0) * 3)
    palavra(d, t, s, x + e * math.sin(t * 90), y + e * math.cos(t * 70), cabe(s, teto, SANS), t0, (0, 0), .1, cor, SANS, borda)


def carta_aberta(d, x, y, s, q):
    """A carta com a aba levantando: q de 0 (lacrada) a 1."""
    if q <= .02:
        return carta(d, x, y, s, 0, AMARELO, PRETO, VERM)
    g, L = max(3, int(s * .05)), lambda u, v: (x + u * s, y + v * s)
    d.polygon([L(-.75, -.5), L(.75, -.5), L(.75, .5), L(-.75, .5)], fill=AMARELO)
    d.polygon([L(-.70, -.5), L(0, .05), L(.70, -.5)], fill=PRETO)
    d.line([L(-.75, .5), L(-.2, -.06)], fill=PRETO, width=g)
    d.line([L(.75, .5), L(.2, -.06)], fill=PRETO, width=g)
    ponta = .1 - 1.15 * q
    d.polygon([L(-.75, -.5), L(0, ponta), L(.75, -.5)], fill=AMARELO)
    d.line([L(-.75, -.5), L(0, ponta), L(.75, -.5)], fill=PRETO if ponta > -.5 else AMARELO, width=g, joint="curve")
    r = s * .13
    d.ellipse([x - r, y + ponta * s - r, x + r, y + ponta * s + r], fill=VERM)


OLHO_Y, FUNDO_Y = 620, 1220  # onde a carta é lida; onde ela pousa e se abre


def emenda(d, u):
    """A carta cai do olho, espera parada e se abre. u = segundos em volta do laço: negativo no fim do vídeo, positivo no começo."""
    k = io(u, -SILENCIO - .54, .54)
    some = io(u, FIM("b1", 6) + .02, .38)
    carta_aberta(d, C, OLHO_Y + (FUNDO_Y - OLHO_Y) * k + 1100 * some, 190 - 40 * k, expo(u, .08, .35))


def ponte(d, t):
    """A mesma mata escurecendo, com estrelas entre os troncos: o universo é essa floresta."""
    k = expo(t, P("b6", T["diz"][1][0]) - .1, 1.)
    estrelas(d, t, k)
    floresta(d, CAM(t), gradua(OSSO, 1 - .62 * k), vento=t * 1.4)
    pessoa(d, PX, CHAO, GENTE, AMARELO, 0)


def cena(t):
    """Devolve (imagem, cor do fundo, chave do plano, borrão da tinta)."""
    i = max(k for k in range(len(CENA)) if t >= CENA[k])
    fundo, plano, s = PRETO, 0, 5.
    im, d = tela()
    if i == 0:  # a carta se abre e a frase sai de dentro dela, em silêncio
        s, y = 6., 420
        emenda(d, t)
        for (a, z), teto in zip(T["abre"], (170, 170, 330)):
            frase = dito("b1", a, z)
            tam = cabe(frase, teto)
            f, y = ImageFont.truetype(SERIF, int(tam)), y + tam * .54
            for k, w in enumerate(frase.split(" ")):
                x = C - f.getlength(frase) / 2 + f.getlength(" ".join(frase.split(" ")[:k]) + (" " if k else "")) + f.getlength(w) / 2
                q = expo(t, P("b1", a + k) - .1, .55)
                if q > 0:
                    txt(d, (C + (x - C) * q, 1150 + (y - 1150) * q), w, SERIF, tam * (.15 + .85 * q))
            y += tam * .58
    elif i == 1:  # a pergunta, ainda só palavras; é aqui que a música já está tocando
        s = 7.
        y, tams = pilha(d, t, "b2", T["pergunta"], 820, (150, 150, 250, 250), (0, -900), .55, borda=None, inteira=False)
        w = dito("b2", *T["pergunta"][3])
        f = ImageFont.truetype(SERIF, int(tams[3]))
        q = max(0, 1 - (CENA[2] - t) / .42)
        if q > 0:  # o ponto da interrogação cresce e vira o clarão da mata
            x, y, r = C + f.getlength(w) / 2 - f.getlength("?") / 2, y - tams[3] * .54 + tams[3] * .294, 20 * 105 ** (q ** 1.6)
            d.ellipse([x - r, y - r, x + r, y + r], fill=OSSO)
    elif i == 2:
        flor, noite = P("b3", T["flor"][0][0]) - .08, P("b3", T["noite"][0][0]) - .08
        e = t >= noite
        fundo, cor, plano, s = (PRETO, OSSO, 1, 5.) if e else (OSSO, PRETO, 0, 4.)
        im, d = tela(fundo)
        nasce = lambda k: expo(t, flor + (k * 7 % 23) * .022 * (k < TODAS.index(PERTO[0])), .75)  # começa vazio; as árvores brotam em "numa floresta", as da frente primeiro
        em_cima = {TODAS.index(a) for a in PERTO if abs(C + (a["x"] - anda(CAM(flor), 1) - C) * Z - PX) < 320}  # não brota em cima nem logo à frente dela: só aparece à noite
        floresta(d, CAM(t), cor, fundo, cresce=None if e or t > flor + 1.3 else lambda k: 0 if k in em_cima else nasce(k), vento=t * 1.4)
        pessoa(d, PX, CHAO, GENTE, AMARELO if e else PRETO, .6 + t * 7)
        if e:
            pilha(d, t, "b3", T["noite"], 610, (230,), (0, -40), .5)
        elif t < flor:
            pilha(d, t, "b3", T["dia"], 620, (150, 170, 190), (0, -900), .7, PRETO, OSSO)
        else:
            pilha(d, t, "b3", T["flor"], 610, (190,), (0, -900), .6, PRETO, OSSO)
    elif i in (3, 4):
        plano = i - 3

        def passo():
            if i == 4 and t < PASSO + .9:
                ondas(d, 880, 1285, t - PASSO + .1, 900, 90, 2, gradua(OSSO, .8), 14, rmin=40)
            olho(d, *VEM[0], expo(t, P("b3", T["seu"][1][1] - 1) - .05, .3), olhar=-1)
        floresta(d, CAM(t), vento=t * 1.4 if i == 3 else PASSO * 1.4, entre=passo)
        pessoa(d, PX, CHAO, GENTE, AMARELO, .6 + t * 7 if t < PARA else 0)
        if i == 3:
            pilha(d, t, "b3", T["passo"], 610, (170, 210), (1000, 0), .7)
        else:
            pilha(d, t, "b3", T["seu"], 610, (170, 210), (0, 0), .1, inteira=False)
    elif i in (5, 6):
        g, volta_ = P("b4", T["pede"][1][0]) - .08, P("b4", T["cala"][0][0]) - .1
        plano = i + (.5 if t >= volta_ else 0)

        def ele():
            passos = [CENA[5]] + [P("b4", c[0]) - .05 for c in T["algo"][1:]]  # pisca e reabre mais perto
            k = sum(t >= a for a in passos) - 1
            olho(d, *VEM[k], (1 if k == 0 else expo(t, passos[k] + .06, .22)) * (1 - expo(t, passos[k + 1] - .12, .1) if k + 1 < len(passos) else 1), olhar=-1)
            if i == 6 and t >= g:  # o grito que ainda não saiu: vai e volta para dentro
                volta = io(t, volta_ - .1, .5)
                ondas(d, PX, 1090, min(t - g + .1, .85) * (1 - volta) + .02, 1300, 210, 8, AMARELO, 26, rmin=225)
        floresta(d, CAM(t), vento=t * 1.4, entre=ele)
        pessoa(d, PX, CHAO, GENTE, AMARELO, 0)
        if i == 5:
            pilha(d, t, "b4", T["algo"], 610, (150, 150, 150), (-1000, 0), .7)
        elif t < volta_:
            a, b, c = T["pede"]
            pilha(d, t, "b4", [a], 460, (130,), (0, -900), .5)
            berro(d, t, dito("b4", *b).upper(), C, 625, 220, g, AMARELO, PRETO)
            pilha(d, t, "b4", [c], 795, (130,), (1000, 0), .4)
        else:
            pilha(d, t, "b4", T["cala"], 610, (150, 190), [(0, -900), (0, 0)], .4)
    elif i in (7, 8):
        flash = i == 8 and t >= GRITO - .06
        chega, f = 480 * (1 - io(t, P("b5", T["vivo"][1][0]) - .25, .7)), P("b5", T["calou"][1][1] - 1) - .05
        if flash:
            fundo, plano = VERM, 9
            im, d = tela(VERM)
        else:
            plano = i

        def todos():
            if flash:  # quem estava quieto agora sabe onde ela está
                u = min(1, .16 + .20 * (t - GRITO))
                ondas(d, QX, 1090, t - GRITO + .1, 1300, 210, 9, AMARELO, 26, rmin=225)
                for k, (x, y, e) in enumerate(ESPIAS):
                    olho(d, x + (QX - x) * u, y + (1090 - y) * u, e * (1.35 + u), expo(t, GRITO + .1 + k * .03, .2), OSSO, -1 if x > QX else 1)
                return
            if chega > 1:  # ela sai de trás da árvore
                pessoa(d, QX + chega, CHAO, GENTE, OSSO, 0)
            if i == 7:
                olho(d, *VEM[2], 1 - expo(t, CENA[7] + .05, .2), olhar=-1)
            for k, (x, y, e) in enumerate(ESPIAS):  # em "quieto", os que ainda vivem se escondem
                olho(d, x, y, e, expo(t, CENA[7] + .25 + k * .09, .25) - expo(t, f + k * .03, .2), olhar=-1 if x > PX else 1)
        floresta(d, CAM(GRITO if flash else t), PRETO if flash else OSSO, fundo, vento=t * 1.4, entre=todos)
        pessoa(d, PX, CHAO, GENTE, AMARELO, 0)
        if chega <= 1:
            pessoa(d, QX, CHAO, GENTE, OSSO, 0)
        if flash:
            berro(d, t, dito("b5", T["grito"], T["grito"] + 1).upper(), C, 610, 260, GRITO - .06, AMARELO, PRETO)
        elif i == 8:
            pilha(d, t, "b5", T["porque"], 610, (150, 170), (0, -900), .4)
        elif t < P("b5", T["calou"][0][0]) - .08:
            pilha(d, t, "b5", T["vivo"], 610, (150, 180), (-1000, 0), .6)
        else:
            pilha(d, t, "b5", T["calou"], 610, (150, 170), (-1000, 0), .5)
    elif i == 9:  # no lugar dela, só uma folha caindo
        floresta(d, CAM(GRITO), vento=GRITO * 1.4)
        pessoa(d, PX, CHAO, GENTE, AMARELO, 0)
        pilha(d, t, "b5", T["achado"], 610, (150, 200), (0, 0), .1)
        u = min((t - CENA[9]) * .8, 2.2)
        x, y, a = QX + 70 * math.sin(u * 3.1), 950 + 160 * u, .9 * math.sin(u * 2.3)
        d.polygon([(x + p * math.cos(a) - q * math.sin(a), y + p * math.sin(a) + q * math.cos(a)) for p, q in ((34, 0), (0, 14), (-34, 0), (0, -14))], fill=OSSO)
    elif i == 10:  # a explicação: o céu aparece dentro da mata
        ponte(d, t)
        pilha(d, t, "b6", T["diz"], 630, (120, 200, 130), [(0, -900), (1000, 0), (1000, 0)], .6)
    elif i in (11, 12, 13):
        c = CENA[11]
        sobe = expo(t, c, 1.1)  # a câmera vira para cima
        rec = io(t, CENA[12] - .05, .6)
        estrelas(d, t, 1., vao=i > 11)
        if sobe < .5:
            im2, d2 = tela()
            ponte(d2, c)
            y = int(sobe * 2 * H)
            im.paste(im2.crop((0, 0, W, H - y)), (0, y))
        if rec < 1:
            im2, d2 = tela()
            copa(d2, gradua(OSSO, .38 + .62 * expo(t, c + .15, .8)), recua=rec, dy=MEIO_Y - H / 2 - (1 - expo(t, c + .04, 1.1)) * 2400, gira=.035 * (t - c))
            if rec > 0:  # o céu abre do centro para fora e apaga tudo no caminho: não sobra galho
                r = 180 + 1300 * rec
                d2.ellipse([C - r, MEIO_Y - r, C + r, MEIO_Y + r], fill=PRETO)
            im.paste(ImageChops.lighter(im, im2))
        if i == 11:
            pilha(d, t, "b6", T["ceu"], MEIO_Y, (180, 230), (0, 1500), .7)
        elif i == 12:
            pilha(d, t, "b6", T["ve"], MEIO_Y, (240, 190), [(-1100, 0), (1100, 0)], .7)
        else:
            plano, a = 1, P("b6", T["nada"][0][0])
            x = np.linspace(0, W * expo(t, a, .9), 400)
            bip = FIM("b6", T["nada"][1][1] - 1) + .25  # quase nada: um piscar na linha
            y = 1090 + (2 + 150 * math.exp(-max(0, t - a) * 5)) * np.sin(x * .05 + t * 30) * np.sin(x * .013) - 95 * np.exp(-((x - 800) / 16) ** 2) * (bip < t < bip + .16)
            d.rectangle([0, 930, W, 1250], fill=PRETO)
            d.line(list(zip(x, y)), fill=OSSO, width=16)
            pilha(d, t, "b6", T["nada"], 730, (190, 210), (0, -900), .6, inteira=False)
    elif i in (14, 15):
        q = QUIETO - .06
        if t < q:
            estrelas(d, t, 1 - .55 * expo(t, CENA[15], .6), vao=True)
            for k, (x, y, e) in enumerate(CEU):
                olho(d, x, y, e, expo(t, P("b7", 3) - .1 + k * .03, .3))
            if i == 14:
                pilha(d, t, "b7", T["vazio"], MEIO_Y, (170, 170, 200), (0, 1500), .6, inteira=False)
            else:
                pilha(d, t, "b7", T["todos"], MEIO_Y, (150, 170, 170), [(0, 1500), (1100, 0), (-1100, 0)], .45)
        else:  # todos fecham os olhos de uma vez
            plano = 1
            for x, y, e in CEU:
                olho(d, x, y, e, 1 - expo(t, q, .3))
            if t > q + .1:
                txt(d, (C, MEIO_Y), dito("b7", T["quietos"], T["quietos"] + 1), SERIF, 90)
            q = FIM("b7", T["quietos"]) + .25  # um par de olhos espia e se esconde
            olho(d, 770, 570, 1., expo(t, q, .25) - expo(t, q + .45, .2), olhar=-1 if t < q + .24 else 1)
    elif i == 16:
        s, tam = 7., int(cabe("2008", 640))
        f = ImageFont.truetype(SERIF, tam)
        zx, zy = C - f.getlength("2008") / 2 + f.getlength("2") + f.getlength("0") / 2, MEIO_Y + .081 * tam
        n, g, mundo = P("b8", T["ano"]) - .08, GRITOU - .06, dito("b8", T["gritou"], T["gritou"] + 1).upper()
        if t < n:
            pilha(d, t, "b8", [T["so"]], MEIO_Y, (170,), (0, 0), .1, inteira=False)
        else:
            q = 8 * min(1, max(0, (t - n - .4) / (GRITOU - n - .4))) ** 2  # treme cada vez mais
            if t > n + .35 and t < g:  # um coração dentro do zero
                k = (t - n) / .9 % 1 * 2
                r = 8 + 19 * (math.exp(-k * 5) + .7 * math.exp(-((k - .5) % 2) * 5))
                d.ellipse([zx - r, zy - r, zx + r, zy + r], fill=AMARELO)
            txt(d, (C + q * math.sin(t * 80), MEIO_Y + q * math.cos(t * 67)), "2008", SERIF, tam)
        if t >= g:  # o grito nasce dentro do zero e toma a tela
            r = 25 * (2300 / 25) ** expo(t, g, .5)
            d.ellipse([zx - r, zy - r, zx + r, zy + r], fill=AMARELO)
            for k in range(8):
                q = 1500 * (t - g - .06) - 210 * k
                if 260 < q < r - 60:
                    d.arc([zx - q, zy - q, zx + q, zy + q], 0, 360, fill=PRETO, width=30)
            if r > 1500:
                d.rounded_rectangle([60, MEIO_Y - 150, W - 60, MEIO_Y + 150], 40, fill=AMARELO)
                berro(d, t, mundo, C, MEIO_Y, 260, g, PRETO, AMARELO, 18)
            fundo = AMARELO if t >= g + .4 else PRETO
    elif i == 17:
        s, fundo, c = 4., AMARELO, CENA[17]
        im, d = tela(AMARELO)
        a = P("b8", T["quantas"]) - .08
        floresta(d, 0, PRETO, AMARELO, cresce=lambda k: k == TODAS.index(PERTO[3]), planos=(2,))
        d.polygon([(0, H), (0, 1326)] + [(x, 1322 + 9 * math.sin(x * .011) + 5 * math.sin(x * .031)) for x in range(0, W + 1, 20)] + [(W, H)], fill=PRETO)
        for x, g, alt, inc in CAPIM[0][1]:  # a mesma borda de capim da mata
            d.polygon([(x - g / 2, 1345), (x + alt * inc, 1324 - alt * 1.3), (x + g / 2, 1345)], fill=PRETO)
        ex, ey = 270, 475  # a estrela, bem acima da antena
        base = 1040 + 1100 * (1 - expo(t, c, .7))
        d.polygon([(168, base + 252), (372, base + 252), (392, base + 330), (148, base + 330)], fill=PRETO)  # o pé, enterrado no chão
        fx, fy = antena(d, 270, base, 170, -90 + 52 * (1 - expo(t, c + .1, 1.2)), PRETO)
        pessoa(d, 560, CHAO + 20, 1.9, PRETO, 0)
        r = 42 * expo(t, P("b8", T["estrela"][0]) - .1, .7) + 26 * expo(t, P("b8", T["estrela"][1]) - .08, .5)  # ela cresce quando é citada
        if r > 2:
            astro(d, ex, ey, r, t, PRETO)
        if t < a - .03:
            grupo = [g for g in T["antena"] if t >= P("b8", g[0][0]) - .08] or T["antena"][:1]
            pilha(d, t, "b8", grupo[-1], 710, (130, 170, 170), (1000, 0), .4, PRETO, AMARELO, x=700, larg=510)
        else:
            fila = (fy - ey) * .66 * (1 - math.exp(-(t - a) * .9))  # saem em fila e vão freando: enviadas, ainda não entregues
            for k in range(4):  # cada mensagem é uma cartinha
                q = fila - k * 84
                if q > 34:
                    carta(d, fx + (ex - fx) * q / (fy - ey), fy - q, 50, 0, PRETO, AMARELO)
            n = str(int(501 * expo(round(t * FPS) / FPS, a, max(1., P("b8", T["mens"]) - a + .3)) + .01))
            palavra(d, t, n, 695, 650, 270, a, (0, 0), .1, PRETO, borda=AMARELO)
            m = dito("b8", T["mens"], T["mens"] + 1)
            palavra(d, t, m, 700, 830, cabe(m, 130, larg=500), a + .15, (1000, 0), .5, PRETO, borda=AMARELO)
    elif i == 18:  # uma carta atravessando o espaço
        s, c = 6., CENA[18]
        cx, cy, ang = C + 24 * math.sin((t - c) * 2.1), 925 - 25 * (t - c), .07 * math.sin((t - c) * 1.6)
        passando(d, t)
        pilha(d, t, "b9", T["viagem"], 525, (150, 170), (0, -900), .6, inteira=False)
        d.rounded_rectangle([C - 260, 1075, C + 260, 1255], 30, fill=PRETO)
        txt(d, (C, 1170), str(int(2008 + 18 * expo(round(t * FPS) / FPS, c, 1.6) + .02)), SERIF, 170)
        r = 2100 * (1 - expo(t, c, .8))  # o amarelo da cena anterior fecha até virar a carta
        if r > 170:
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=AMARELO)
        else:
            carta(d, cx, cy, 250, ang, AMARELO, PRETO, VERM)
    else:
        s, c, o, a = 6., CENA[19], CHEGA - .05, CENA[18]
        g, u = expo(t, c, 1.4), t - TOTAL
        R = 250 * g
        if t >= o:  # recebida: a mesma tela vermelha de quem gritou
            fundo, plano = VERM, 1
            im, d = tela(VERM)
            ab = expo(t, o, .35)  # a estrela era um olho: abre com a mesma forma dos olhos da mata
            rx, ry = 250 + 130 * ab, 60 + 185 * ab
            d.ellipse([C - rx, OLHO_Y - ry, C + rx, OLHO_Y + ry], fill=OSSO)
            pilha(d, t, "b9", T["chega"], 1100, (150, 230), (0, 0), .1, borda=None)
            k = 175 * expo(t, o, .3) + 25 * (t - o)  # a pupila abre para ler
            fecha = min(1, max(0, (u + SILENCIO + .90) / .34))  # ela engole a tela: sobra a carta no preto, como no primeiro quadro
            q = k + 2000 * fecha ** 2
            d.ellipse([C - q, OLHO_Y - q, C + q, OLHO_Y + q], fill=PRETO)
            if fecha < 1:
                carta(d, C, OLHO_Y, 150 * expo(t, o, .3) + 40 * io(u, -SILENCIO - .90, .34), 0, AMARELO, PRETO, VERM)
            else:
                plano, fundo = 2, PRETO
                emenda(d, u)
        else:
            passando(d, t)
            astro(d, C, OLHO_Y, R, t, longo=.18, porta=math.pi / 2)
            f = max(0, (t - c) / (o - c))  # segue viagem até a palavra "chega"
            y0 = 925 - 25 * (c - a)
            carta(d, C + 24 * math.sin((t - a) * 2.1) * (1 - g), y0 + (1020 - y0) * g - 85 * f * g, 250 - 130 * g, .07 * math.sin((t - a) * 1.6), AMARELO, PRETO, VERM)
            if t < P("b9", 8) - .08:
                pilha(d, t, "b9", [T["data"]], 1180, (200,), (0, 1000), .7, AMARELO)
            else:
                pilha(d, t, "b9", T["chega"][:1], 1180, (180,), (0, 1000), .4)
    solta(d)
    return np.asarray(im, np.float32), np.float32(fundo), (i, plano), s


def com_rastro(t):
    """Obturador de 1/48 s: junta subquadros pelo valor mais distante do fundo, o que deixa o rastro sólido."""
    a, fundo, chave, s = cena(t)
    vizinho = lambda u: cena(min(max(0, t + u), TOTAL - 1e-6))
    lados = [x[0] for x in map(vizinho, (-.0104, .0104)) if x[2] == chave]
    if any(abs(x[::6, ::6] - a[::6, ::6]).mean() > 1.2 for x in lados):
        rapido = any(abs(x[::6, ::6] - a[::6, ::6]).mean() > 25 for x in lados)  # quadro inteiro voando: mais subquadros, senão serrilha
        lados += [x[0] for x in (vizinho(u) for u in np.linspace(-.0104, .0104, 27 if rapido else 9)[1:-1] if u) if x[2] == chave]
        longe = abs(a - fundo).sum(2)
        for b in lados:
            l = abs(b - fundo).sum(2)
            m = l > longe
            a = np.where(m[..., None], b, a)
            longe = np.where(m, l, longe)
    return a, s


def quadro(n):
    cv2.setNumThreads(1)
    a, s = com_rastro(n / FPS)
    return imprimir(a, n, s).tobytes()


# ---------- som ----------
FASE, FASE0 = .37, .557  # tempo 1 do compasso 0 na prévia; primeira nota da música no começo tirado do reel


def som(arq):
    """Música SÓ PARA TESTE (ver LEIA-ME). Ela entra depois da primeira frase, some no passo e no grito, e para quando ele chega.
    Os últimos SILENCIO segundos são mudos, e o começo só tem a voz: a emenda do laço cai no silêncio."""
    n = round(TOTAL * SR)
    m, m0 = le("musica-teste.m4a"), le("musica-inicio-teste.wav")
    rms = lambda x: np.sqrt((x ** 2).mean())
    m0 = m0 * rms(m[int((FASE + 5 * COMP) * SR):int((FASE + 9 * COMP) * SR)]) / rms(m0[int(FASE0 * SR):int((FASE0 + 12 * COMP) * SR)])
    # o começo dela é quase só grave, que celular não toca: médios e agudos sobem 8 dB e o grave ganha harmônicos audíveis
    filtra = lambda x, f, tipo: sosfiltfilt(butter(2, f, tipo, fs=SR, output="sos"), x, axis=0)
    baixo = filtra(m0, 150, "lp")
    m0 = m0 + 1.5 * filtra(m0, 250, "hp") + 1.5 * filtra(np.tanh(2 * baixo / rms(baixo)) * rms(baixo), (180, 900), "bp")
    trilha, meio, antes = np.zeros((n, 2)), np.zeros((n, 2)), .012  # entra um fio antes, para não comer o ataque

    def toca(ini, compasso, fim_, m=m, fase=FASE, onde=trilha, some=.01):
        a, k = int((fase + compasso * COMP - antes) * SR), int((ini - antes) * SR)
        x = m[a:a + int((fim_ - ini + antes) * SR)].copy()
        assert len(x) >= int((fim_ - ini) * SR), f"a música acaba antes do trecho que começa no compasso {compasso}"
        x[:240] *= np.linspace(0, 1, 240)[:, None]
        k1 = int(some * SR)
        x[-k1:] *= np.linspace(1, 0, k1)[:, None]
        onde[k:k + len(x)] += x

    toca(T0, 0, P("b3", T["passo"][1][1] - 1) - .1, m0, FASE0)  # o começo de verdade: a primeira nota é uma pancada; vai até "um passo"
    toca(VOLTA1, 5, GRITO + .06, onde=meio, some=.08)  # a frase calma da prévia, limpa: a cópia do reel embola aqui. Para junto com o grito
    toca(VOLTA2, 5, QUIETO - .06, onde=meio)
    toca(GRITOU, 1, CHEGA - .05)  # a bateria só solta no grito, e para quando ele chega

    voz, env = np.zeros(n), np.zeros(n)  # env = 1 enquanto há fala
    for a, z, x in CORTES:
        v = NARR[int(a * SR):int(z * SR)].copy()
        v *= 10 ** ((.4 * (volume(NARR) - volume(v)) - 14.6 - volume(NARR)) / 20 + .2 * (volume(NARR) - volume(v)) / 20)  # aproxima os trechos, sem igualar
        v[:480] *= np.linspace(0, 1, 480)
        v[-960:] *= np.linspace(1, 0, 960)
        k = int((a + x) * SR)
        voz[k:k + len(v)] += v[:n - k]
        env[max(0, k - SR // 10):k + len(v)] = 1
    env = np.convolve(env[::480], np.hanning(45) / np.hanning(45).sum(), "same").repeat(480)[:n]
    env = np.pad(env, (0, n - len(env)), mode="edge")[:, None]
    grave, agudo = filtra(trilha, 180, "lp"), filtra(trilha, 5000, "hp")
    trilha = (trilha - grave - agudo) * (.50 - .35 * env) + (grave + agudo) * (.50 - .25 * env)  # só a faixa da fala abre espaço: a batida e o brilho continuam nítidos
    sub, ar_ = filtra(meio, 85, "lp"), filtra(meio, 5000, "hp")
    trilha += (meio - sub - ar_) * (.50 - .37 * env) + (sub + ar_) * (.50 - .25 * env)  # no meio do vídeo a faixa da voz começa em 85 Hz, onde está o peso dela
    s = np.zeros((n, 2))

    def soma(t, x):
        a = int(t * SR)
        s[a:a + len(x)] += (x if x.ndim == 2 else x[:, None])[:max(0, n - a)]

    def baque(t, f0=78, f1=34, d=1.1, vol=.5):
        k = np.arange(int(d * SR)) / SR
        soma(t, np.sin(2 * np.pi * np.cumsum(f1 + (f0 - f1) * np.exp(-k * 9)) / SR) * np.exp(-k * 4) * np.minimum(k * 300, 1) * np.minimum(1, (d - k) * 20) * vol)

    for t, v in ((CENA[2], .4), (P("b3", T["noite"][0][0]), .35), (GRITO, .7), (VOLTA2, .4), (GRITOU, .8), (CHEGA, .8)):
        baque(t, vol=v)
    for c in T["algo"][1:]:  # os olhos chegam mais perto
        baque(P("b4", c[0]), 62, 30, .9, .4)
    b = P("b8", T["ano"]) + .35  # coração antes do grito de 2008
    while b < GRITOU - .3:
        baque(b, 70, 45, .35, .42)
        baque(b + .22, 62, 42, .30, .28)
        b += .9
    r = np.random.default_rng(1)

    def estalo(t, partes):
        for dt, dur, f, vol in partes:
            k = np.arange(int(dur * SR)) / SR
            x = np.diff(r.standard_normal(len(k) + 1)) if f == 2 else np.convolve(r.standard_normal(len(k)), np.ones(5) / 5, "same") * 1.6
            soma(t + dt, x * np.exp(-k * 6 / dur) * vol)
    estalo(PASSO, ((0, .05, 1, .30), (.035, .03, 2, .20), (.11, .09, 1, .16), (.17, .05, 2, .10)))  # galho e folha seca
    baque(PASSO, 120, 60, .18, .45)
    estalo(.07, ((0, .07, 2, .035), (.06, .10, 1, .05), (.15, .05, 2, .025)))  # o papel da carta se abrindo

    t = np.arange(n) / SR  # o fundo grave das partes sem música
    q = np.fft.rfft(np.random.default_rng(9).standard_normal((n, 2)), axis=0)
    f = np.fft.rfftfreq(n, 1 / SR)
    ar = np.fft.irfft(q * (np.exp(-(np.log(np.maximum(f, 1) / 220) / .8) ** 2) * (f > 40))[:, None], n, axis=0)
    ar = ar / ar.std() * .011 + sum(np.sin(2 * np.pi * round(h * TOTAL) * t / TOTAL) for h in (55, 82.5, 110.4))[:, None] * .008
    def rampa(a, d):
        return np.clip((t - a) / d, 0, 1)
    s += ar * (rampa(CHEGA - .05, .1) * (1 - rampa(TOTAL - SILENCIO - .6, .5)) + .8 * rampa(P("b3", _b) - .6, .5) * (1 - rampa(VOLTA1 - .1, .3)) + .8 * rampa(GRITO, .1) * (1 - rampa(VOLTA2 - .1, .3)))[:, None]
    s = np.tanh(s * 1.15) / np.tanh(1.15) + trilha + voz[:, None]  # voz e música entram limpas, por fora da saturação
    s[-144:] *= np.linspace(1, 0, 144)[:, None]  # 3 ms: o AAC estala se o arquivo acaba fora do zero
    s[:144] *= np.linspace(0, 1, 144)[:, None]
    wav.write(arq, SR, (np.clip(s / abs(s).max() * .97, -1, 1) * 32767).astype(np.int16))


def main():
    arq = AQUI / f"som-reels-{LINGUA}.wav"
    som(arq)
    med = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(arq), "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
    ganho = -14 - float(re.findall(r"I:\s+(-?[\d.]+) LUFS", med)[-1])  # ganho único até -14 LUFS: normalizador dinâmico faria a música "respirar"
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                           "-i", str(arq), "-r", "24", "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                           "-af", f"volume={ganho:.2f}dB,alimiter=limit=0.8:level=false:latency=true", "-ar", "48000", "-c:a", "aac", "-b:a", "256k", "-t", f"{TOTAL:.3f}", str(SAIDA)], stdin=subprocess.PIPE)
    with Pool(6) as p:
        for q in p.imap(quadro, range(round(TOTAL * FPS)), chunksize=4):
            ff.stdin.write(q)
    ff.stdin.close()
    assert ff.wait() == 0, "ffmpeg falhou"
    print("pronto", SAIDA.name, TOTAL, "s; música em", round(T0, 2), "; cenas em", [round(a, 1) for a in CENA])


if __name__ == "__main__":
    main()
