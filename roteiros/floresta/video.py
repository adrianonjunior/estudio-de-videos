"""Floresta Negra.  Rodar: uv run video.py   (narração em narracao.wav, tempo de cada palavra em narracao.json)

A voz manda no tempo: a imagem entra na palavra e a música toca por baixo. O monstro é uma imagem real (ver monstro.py).
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # sem isto cada um dos 7 processos reserva 700 MB de memória à toa

import json
import math
import re
import subprocess
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import scipy.io.wavfile as wav
from scipy.signal import butter, lfilter

from audio import SR, le, sem_chiado, volume
from cenas import *
from mata import PERTO, TODAS, copa, mata
import monstro as M
from textura import imprimir

AQUI = Path(__file__).resolve().parent
SAIDA = AQUI.parents[1] / "saida" / "floresta-negra-v5.mp4"
FPS = 16
BAT, COMP = 60 / 136, 240 / 136
BLOCOS = json.loads((AQUI / "narracao.json").read_text(encoding="utf-8"))

# ---------- linha do tempo ----------
T0 = .45  # primeira nota da música
sr, NARR = wav.read(AQUI / "narracao.wav")
assert sr == SR and NARR.ndim == 1, "a narração precisa ser mono, em 48 kHz"
NARR = sem_chiado(NARR.astype(np.float64) / 32768)
NARR = (NARR * 10 ** ((-14.6 - volume(NARR)) / 20)).astype(np.float32)
PAL = {b["bloco"]: b["palavras"] for b in BLOCOS}
GR = 12  # em b5, "gritou": depois dela a voz espera o monstro
REVELA = 3.5  # da palavra "gritou" até a voz voltar
# trechos contínuos da narração (primeira palavra, última) e quanto silêncio somar à pausa natural antes de cada um
TRECHOS = [("b1", 0, 6, .0), ("b2", 0, 6, .15), ("b3", 0, 17, .45), ("b4", 0, 12, .35), ("b5", 0, GR, .25), ("b5", GR + 1, 14, None),
           ("b6", 0, 26, .7), ("b7", 0, 7, .15), ("b8", 0, 18, .55), ("b9", 0, 10, .15)]
INICIO, CORTES, DESL = {}, [], 0
for k, (b, i, j, soma) in enumerate(TRECHOS):
    a, z = PAL[b][i][1], PAL[b][j][2]
    if k == 0:
        DESL = .30 - a
    elif soma is None:
        DESL = INICIO["b5", GR] + REVELA - a
    else:
        DESL += soma
    for q in range(i, j + 1):
        INICIO[b, q] = PAL[b][q][1] + DESL
    CORTES.append((a, z, DESL))
for k, (a, z, x) in enumerate(CORTES):  # cada trecho leva metade do silêncio de cada lado, para não cortar o ar da voz
    antes = CORTES[k - 1][1] if k else 0
    depois = CORTES[k + 1][0] if k + 1 < len(CORTES) else len(NARR) / SR
    CORTES[k] = (max(0, a - min(.25, (a - antes) / 2)), min(len(NARR) / SR, z + min(.35, (depois - z) / 2)), x)


def P(b, k):
    """Instante em que a palavra k do bloco b começa."""
    return INICIO[b, k]


def FIM(b, k):
    return INICIO[b, k] + PAL[b][k][2] - PAL[b][k][1]


GRITO, ACHOU, GRITOU, CHEGA = P("b5", GR), P("b5", GR + 1), P("b8", 6), P("b9", 10)
VOLTA, QUIETO, PASSO = P("b6", 0) - .25, P("b7", 7), P("b3", 13)
ROSTO = CHEGA + 1.15  # o rosto real, no fim
TOTAL = ROSTO + 1.1
# (primeira palavra da cena, quanto ela se adianta)
CENAS = [("b1", 0, 9), ("b2", 0, .12), ("b3", 0, .55), ("b3", 9, .15), ("b3", 13, .1), ("b4", 0, .3), ("b4", 6, .12), ("b5", 0, .15), ("b5", 10, .12), ("b5", GR + 1, .32),
         ("b6", 0, .25), ("b6", 13, .12), ("b6", 19, .12), ("b6", 23, .1), ("b7", 0, .12), ("b7", 4, .12), ("b8", 0, .15), ("b8", 7, .12), ("b9", 0, .12), ("b9", 5, .12)]
CENA = [max(0, P(b, k) - q) for b, k, q in CENAS]


# ---------- imagem ----------
PX, QX = 560, 840  # onde a pessoa para; onde está quem gritou
PARA = P("b3", 10)  # para de andar quando escuta
CAM = lambda t: -190 * (PARA - t) if t < PARA else min(16 * (t - PARA), 40)
ESPIAS = [(430, 470, .85), (620, 350, .55), (735, 640, .5), (330, 700, .5), (1015, 420, .4), (1660, 610, .8), (1700, 330, .5), (1480, 200, .45), (200, 380, .5)]
_g, CEU = np.random.default_rng(4), []
for _x, _y, _s in zip(_g.uniform(50, W - 50, 900), _g.uniform(40, H - 40, 900), _g.uniform(.5, 1.25, 900)):
    if abs(_y - H / 2) > 205 and all(abs(_x - q[0]) > 105 * (_s + q[2]) or abs(_y - q[1]) > 55 * (_s + q[2]) for q in CEU):
        CEU.append((_x, _y, _s))
FOLHA = lambda u: (QX + 90 * math.sin(u * 3.1), 640 + 135 * u, .9 * math.sin(u * 2.3))


def folha(d, u, cor):
    x, y, a = FOLHA(u)
    c, s = math.cos(a), math.sin(a)
    d.polygon([(x + p * c - q * s, y + p * s + q * c) for p, q in ((26, 0), (0, 11), (-26, 0), (0, -11))], fill=cor)


def gradua(cor, k, fundo=PRETO):
    return tuple(int(f + (c - f) * k) for c, f in zip(cor, fundo))


def ponte(d, t):
    """A mesma mata escurecendo, com estrelas entre os troncos: o universo é essa floresta."""
    k = expo(t, P("b6", 5) - .1, 1.)
    estrelas(d, t, k)
    mata(d, CAM(t), gradua(OSSO, 1 - .62 * k), vento=t * 1.4)
    pessoa(d, PX, 1000, 1.6, AMARELO, 0)


# ---------- o monstro ----------
CHAVE = (0, 0, 4)  # cor que marca onde ele aparece, já descontadas as árvores da frente
PASSOS = (P("b5", 4), P("b5", 9) + .15)  # ele se aproxima duas vezes enquanto ninguém respira


def vista(t):
    """Enquadramento dele (ver monstro.figura): a cabeça anda pela tela, o corpo cresce a cada passo."""
    q = [io(t, a, .55) for a in PASSOS]
    z = 1.95 * (1 + .05 * sum(q))
    return 338 - (1210 - 16 * sum(q) - W / 2) / z, 150 - (224 + 16 * sum(math.sin(math.pi * k) for k in q) - H / 2) / z, z


ABRE = P("b3", 17) - .05  # "seu": os olhos dele se abrem no alto
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
MANCHA_TINTA = np.hypot(_xx - 1180, (_yy - 230) * .8) / 950 + .55 * M._nevoa()[60:60 + H // 2, :W].repeat(2, 0)


AGARRA = 1.62  # segundos depois do grito em que a mão fecha


def pose(t):
    """Vivo, mas à espreita: tudo se mexe pouco e fora de compasso. Depois do grito, ele vira e estende a mão."""
    u = t - GRITO
    k, e, f = io(u, .55, .6), io(u, .7, .85), io(u, 1.75, .45)
    puxa = io(u, AGARRA, .4)
    ouve = io(t, P("b4", 7), .5) - io(t, P("b5", 0), .8)  # inclina a cabeça quando alguém pensa em gritar
    return {"cabeca": (3.2 * math.sin(t * .8) - 7 * sum(math.sin(math.pi * io(t, a, .55)) for a in PASSOS)) * (1 - k) - 6 * ouve - 13 * k + 15 * f, "ombro_e": 2.2 * math.sin(t * .9) + 5.5 * e - 12 * puxa, "cotov_e": 3 * math.sin(t * .7 + 1) + 4 * e + 3 * puxa,
            "pulso_e": 5 * math.sin(t * 1.3) - 9 * e - 14 * puxa, "ombro_d": -1.8 * math.sin(t * .75 + 2) - 5 * f, "cotov_d": -3 * math.sin(t * .85) - 8 * f, "pulso_d": 5 * math.sin(t * 1.1 + 1)}


def espreitando(im, t, tinta=1., cor=OSSO, corpo=PRETO):
    """Desenha a gravura dele atrás das árvores da frente. Devolve a camada fina, que entra depois do borrão da tinta."""
    g, al = M.figura("gravura", vista(t), pose(t), t)
    k = np.clip((tinta * 1.5 - MANCHA_TINTA) / .10, 0, 1)
    im.paste(CHAVE, (0, 0), Image.fromarray(((al * k > .5) * 255).astype(np.uint8)))
    return (g / 255 * k)[..., None] * np.float32(cor) / 255 + (np.float32(corpo) / 255 if corpo != PRETO else 0)


def camera_real(u):
    """Chega devagar e, no fim, salta no rosto."""
    v = vista(GRITO)
    z = v[2] * (1 + .2 * io(u, .3, 2.2)) * (4.7 ** (max(0, (u - 2.18) / .5) ** 2.2))
    X, Y = M.na_tela(v, 338, 150)
    q = io(u, 2.05, .5)
    return 338 - (X + (W / 2 - X) * q - W / 2) / z, 150 - (Y + (H * .47 - Y) * q - H / 2) / z, z


def troncos(im, t, planos, zoom, borrao, desl, puxao=(0, 0)):
    """As nossas bétulas em contraluz por cima da imagem real; na frente, também as duas pessoas."""
    a, d = tela()
    mata(d, desl, zoom=zoom, planos=planos, vento=t * 1.4)
    a = cv2.GaussianBlur(np.asarray(a, np.float32)[..., 0] / 255, (0, 0), borrao)
    m = np.clip(a * 5, 0, 1)
    m[:int(H * .86)] = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))[:int(H * .86)]  # a mancha da casca não é furo; na relva, o vão é
    im = im * (1 - m[..., None]) + a[..., None] * np.float32([19, 24, 32]) * m[..., None]
    if 2 in planos:
        sombra = np.clip(1.15 - .75 * (_yy - H * .62) / (H * .38), .3, 1)[..., None]  # some na névoa do chão
        for x, cor, (dx, dy) in ((PX, (150, 88, 10), (0, 0)), (QX, (165, 158, 150), puxao)):
            g, d = tela()
            pessoa(d, W / 2 + (x - W / 2) * zoom + dx, H / 2 + (1000 - H / 2) * zoom + dy, 1.6 * zoom, (255, 255, 255), 0)
            g = cv2.GaussianBlur(np.asarray(g, np.float32)[..., :1] / 255, (0, 0), 1.6)[..., None]
            im = im * (1 - g) + np.float32(cor) * sombra * g
    return im


def revelado(t):
    """Quadro real em `t`, já com a película."""
    u = t - GRITO
    v = camera_real(u)
    k = v[2] / 1.95
    puxao = M.mao(v, pose(t)) - M.mao(v, pose(GRITO + AGARRA)) if u > AGARRA else (0, 0)
    raio = sum(q * math.exp(-(u - a) * 5) for a, q in ((.30, 1.), (.42, .7), (1.55, .8)) if u > a)
    im = M.real(v, pose(t), t, 1.3 + .5 * raio, raio, io(u, 1.25, .5) * (1 + .1 * math.sin(t * 31)),
                lambda f: troncos(f, t, (1,), k ** .6, 1.8, CAM(t)), lambda f: troncos(f, t, (2,), k ** 1.2, 2.6 * k, CAM(t), puxao))
    return im


def onda_do_grito(quadro_, t, n):
    """A onda amarela varre a tela; por dentro dela o mundo é o de verdade."""
    u = t - GRITO + .02
    r = 40 + 2350 * (u / 1.0) ** 1.7
    dist = np.hypot(_xx - QX, _yy - 800) + 26 * (MANCHA_TINTA - .8)
    if r > 2100:
        return M.pelicula(revelado(t), n)
    im = revelado(t)
    im = im * (1 + 1.6 * np.exp(-((dist - r + 90) / 130) ** 2))[..., None] + np.float32([255, 140, 20]) * (.55 * np.exp(-np.abs(dist - r) / 70) * (dist < r))[..., None]
    d = np.clip((r - dist) / 5, 0, 1)[..., None]
    aro = np.clip((17 - np.abs(dist - r)) / 3, 0, 1)[..., None]
    return (quadro_ * (1 - d) + M.pelicula(im, n) * d) * (1 - aro) + np.float32([255, 190, 0]) * aro


def rosto_final(t, n):
    """O último quadro: quem ouviu o grito. No preto acendem os olhos; depois surge o rosto."""
    u = t - ROSTO
    v, g = (337, 158, 6.6 + .8 * u), {"cabeca": 2 - 3 * u}
    k = io(u, .3, .5)
    return M.pelicula((M.real(v, g, t, 1.25) * k if k else np.zeros((H, W, 3), np.float32)) + M.olhos(v, g, io(u, .05, .25) * (1 + .12 * math.sin(t * 37))), n)


# ---------- cenas ----------
def outra(d, y):
    """Quem vai gritar, com um fio preto em volta para não se perder na mão dele."""
    for dx, dy in ((-11, 0), (11, 0), (0, -11), (-8, -8), (8, -8)):
        pessoa(d, QX + dx, y + dy, 1.6, PRETO, 0)
    pessoa(d, QX, y, 1.6, OSSO, 0)


def cena(t, completa=True):
    """Devolve (imagem, cor do fundo, chave do plano, borrão da tinta, camada fina)."""
    i = max(k for k in range(len(CENA)) if t >= CENA[k])
    b = CENAS[i][0]
    p = lambda w, adianta=.08: P(b, w) - adianta
    fundo, plano, s, fino = PRETO, 0, 5., None
    im, d = tela()
    if i == 0:  # só palavras, em silêncio
        s = 7.
        linha(d, t, ["a", "gente", "devia"], 230, 170, [p(0), p(1), p(2)])
        linha(d, t, ["ter", "calado", "a"], 430, 170, [p(3), p(4), p(5)])
        linha(d, t, ["boca."], 760, 430, [p(6)])
    elif i == 1:  # a pergunta, ainda só palavras
        s = 7.
        linha(d, t, ["você", "conhece", "a", "teoria", "da"], 170, 112, [p(0), p(1), p(2), p(3), p(4)], (0, -300), .5)
        palavra(d, t, "floresta", W / 2, 480, 330, p(5))
        palavra(d, t, "negra?", W / 2, 810, 330, p(6))
        f = ImageFont.truetype(SERIF, 330)
        q = max(0, 1 - (CENA[2] - t) / .42)
        if q > 0:  # o ponto da interrogação cresce e vira o clarão da mata
            x, r = W / 2 + f.getlength("negra?") / 2 - f.getlength("?") / 2, 28 * 80 ** (q ** 1.6)
            d.ellipse([x - r, 907 - r, x + r, 907 + r], fill=OSSO)
    elif i == 2:
        noite = t >= p(7)
        fundo, cor, plano = (PRETO, OSSO, 1) if noite else (OSSO, PRETO, 0)
        im, d = tela(fundo)
        nasce = lambda k: expo(t, p(5) + (k * 7 % 23) * .022, .75)  # começa vazio; as árvores brotam em "numa floresta"
        mata(d, CAM(t), cor, fundo, cresce=None if noite or t > p(5) + 1.3 else nasce, vento=t * 1.4)
        pessoa(d, PX, 1000, 1.6, AMARELO if noite else PRETO, .6 + t * 7)
        if noite:
            palavra(d, t, "à noite", 1130, 330, 290, p(7), (0, -40), .5, borda=PRETO)
        elif t < p(5):
            palavra(d, t, "imagine que", 1200, 270, 150, p(0), (0, -500), .7, PRETO, borda=OSSO)
            palavra(d, t, "você está sozinho", 1200, 450, 150, p(2), (0, -700), .7, PRETO, borda=OSSO)
        else:
            palavra(d, t, "numa floresta", 1150, 360, 185, p(5), (0, -700), .6, PRETO, borda=OSSO)
    elif i in (3, 4):
        plano = i - 3

        def passo():
            if i == 4 and t < PASSO + .9:
                ondas(d, 1290, 960, t - PASSO + .1, 900, 90, 2, gradua(OSSO, .8), 12, rmin=40)
            olho(d, 1186, 222, .95, expo(t, ABRE, .3), olhar=-1)
        mata(d, CAM(t), vento=t * 1.4 if i == 3 else PASSO * 1.4, entre=passo)
        pessoa(d, PX, 1000, 1.6, AMARELO, .6 + t * 7 if t < PARA else 0)
        if i == 3:
            palavra(d, t, "você escuta", 1060, 250, 180, p(9), (900, 0), .7, borda=PRETO)
            palavra(d, t, "um passo", 1060, 436, 225, p(11), (900, 0), .7, borda=PRETO)
        else:
            linha(d, t, ["e", "ele", "não", "é", "seu"], 590, 140, [p(k) for k in range(13, 18)], (0, 0), .1, borda=PRETO, x=620)
    elif i in (5, 6, 7, 8):
        tinta = min(1, max(0, t - CENA[5] - .1) / max(1.2, P("b4", 6) - CENA[5] - .35))  # termina junto com a frase
        flash = i == 8 and t >= GRITO - .06
        if flash:
            fundo, plano = VERM, 9
            im, d = tela(VERM)
        else:
            plano = i

        def ele():
            nonlocal fino
            if i == 5:
                olho(d, 1186, 222, .95, 1 - expo(t, CENA[5] + .12, .2), olhar=-1)
            elif i == 6 and t >= p(7):  # o grito que ainda não saiu: vai e volta para dentro
                volta = expo(t, p(9) - .1, .5)
                ondas(d, PX, 800, (t - p(7) + .1) * (1 - volta) + .02, 1500, 200, 8, AMARELO, 26, rmin=190)
            elif i in (7, 8) and not flash:
                f = P("b5", 9) - .05  # em "quieto", os que ainda vivem se escondem
                for k, (x, y, e) in enumerate(ESPIAS):
                    olho(d, x, y, e, expo(t, CENA[7] + .1 + k * .09, .25) - expo(t, f + k * .03, .2), olhar=1 if x < 1180 else -1)
            if completa:
                fino = espreitando(im, t, tinta, VERM if flash else OSSO)
        mata(d, CAM(t), PRETO if flash else OSSO, fundo, vento=t * 1.4, entre=ele)
        pessoa(d, PX, 1000, 1.6, AMARELO, 0)
        if i == 5:
            palavra(d, t, "tem alguma", 470, 250, 125, p(0), (-900, 0), .7, borda=PRETO)
            palavra(d, t, "coisa ali", 470, 400, 150, p(2), (-900, 0), .7, borda=PRETO)
            palavra(d, t, "com você", 470, 555, 150, p(4), (-900, 0), .7, borda=PRETO)
        elif i == 6:
            if t < p(10):
                palavra(d, t, "você", 470, 260, 150, p(6), (0, -400), .5, borda=PRETO)
                e = 14 * math.exp(-max(0, t - p(7)) * 3)
                palavra(d, t, "GRITA", 470 + e * math.sin(t * 90), 450 + e * math.cos(t * 70), 190, p(7), (0, 0), .1, AMARELO, SANS, PRETO)
                palavra(d, t, "por ajuda", 470, 610, 105, p(8), (0, 200), .4, borda=PRETO)
            else:
                palavra(d, t, "ou fica", 470, 330, 140, p(10), (0, -300), .5, borda=PRETO)
                palavra(d, t, "quieto?", 470, 490, 160, p(12), (0, 0), .1, borda=PRETO)
        elif i == 7:
            outra(d, 1000 + 420 * (1 - expo(t, p(3), .6)))
            if t < p(6):
                palavra(d, t, "quem ainda", 470, 260, 125, p(0), (-900, 0), .6, borda=PRETO)
                palavra(d, t, "está vivo", 470, 420, 160, p(2), (-900, 0), .6, borda=PRETO)
            else:
                palavra(d, t, "aprendeu a", 470, 290, 115, p(6), (-900, 0), .5, borda=PRETO)
                palavra(d, t, "ficar quieto", 470, 430, 115, p(8), (-900, 0), .5, borda=PRETO)
        else:
            outra(d, 1000)
            if flash:
                e = 16 * math.exp(-(t - GRITO) * 3)
                palavra(d, t, "GRITOU", 480 + e * math.sin(t * 90), 340 + e * math.cos(t * 70), 200, GRITO - .06, (0, 0), .1, AMARELO, SANS, PRETO)
            else:
                palavra(d, t, "porque quem", 470, 350, 115, p(10), (0, -300), .5, borda=PRETO)
    elif i == 9:  # no lugar dela, só a palavra e uma folha caindo
        plano = 2
        mata(d, CAM(GRITO), vento=GRITO * 1.4)
        pessoa(d, PX, 1000, 1.6, AMARELO, 0)
        palavra(d, t, "foi", 1130, 300, 140, p(GR + 1), (0, 0), .1, borda=PRETO)
        palavra(d, t, "encontrado", 1130, 475, 200, p(GR + 2), (0, 0), .1, borda=PRETO)
        folha(d, (t - CENA[9]) * .95, OSSO)
    elif i == 10:  # a explicação: o céu aparece dentro da mata
        ponte(d, t)
        linha(d, t, ["a", "teoria", "diz", "que"], 190, 112, [p(0), p(1), p(2), p(3)], (0, -300), .5, borda=PRETO, x=1130)
        palavra(d, t, "o universo", 1130, 400, 215, p(4), (900, 0), .6, borda=PRETO)
        palavra(d, t, "é essa floresta", 1130, 615, 120, p(6), (900, 0), .6, borda=PRETO)
    elif i in (11, 12, 13):
        c = CENA[11]
        sobe = expo(t, c, 1.1)  # a câmera vira para cima
        rec = expo(t, CENA[12], 1.0)
        estrelas(d, t, 1., vao=i > 11)
        if sobe < .5:
            im2, d2 = tela()
            ponte(d2, c)
            y = int(sobe * 2 * H)
            im.paste(im2.crop((0, 0, W, H - y)), (0, y))
        if rec < .99:
            copa(d, gradua(OSSO, .38 + .62 * expo(t, c + .15, .8)), recua=rec, dy=-(1 - expo(t, c + .04, 1.1)) * 1500, gira=.035 * (t - c))
        if i == 11:
            palavra(d, t, "a gente olha", W / 2, H / 2 - 95, 170, p(13), (0, 700), borda=PRETO)
            palavra(d, t, "para o céu", W / 2, H / 2 + 110, 210, p(16), (0, 700), borda=PRETO)
        elif i == 12:
            palavra(d, t, "bilhões", W / 2, H / 2 - 130, 290, p(20), (-1400, 0), borda=PRETO)
            palavra(d, t, "de estrelas", W / 2, H / 2 + 140, 240, p(21), (1400, 0), borda=PRETO)
        else:
            plano = 1
            x = np.linspace(0, W * expo(t, p(23), .9), 500)
            bip = FIM("b6", 26) + .3  # quase nada: um piscar na linha
            y = 760 + (2 + 150 * math.exp(-max(0, t - p(23)) * 5)) * np.sin(x * .05 + t * 30) * np.sin(x * .013) - 95 * np.exp(-((x - 1390) / 16) ** 2) * (bip < t < bip + .16)
            d.rectangle([0, 600, W, 920], fill=PRETO)
            d.line(list(zip(x, y)), fill=OSSO, width=16)
            linha(d, t, ["e", "não", "escuta", "nada"], 430, 185, [p(23), p(24), p(25), p(26)], (0, -600), .6, borda=PRETO)
    elif i in (14, 15):
        q = QUIETO - .06
        if t < q:
            estrelas(d, t, 1 - .55 * expo(t, CENA[15], .6), vao=True)
            for k, (x, y, e) in enumerate(CEU):
                olho(d, x, y, e, expo(t, P("b7", 3) - .1 + k * .045, .3))
            if i == 14:
                linha(d, t, ["talvez"], H / 2 - 105, 170, [p(0)], borda=PRETO)
                linha(d, t, ["não", "esteja", "vazio"], H / 2 + 95, 190, [p(1), p(2), p(3)], borda=PRETO)
            else:
                linha(d, t, ["talvez", "todos"], H / 2 - 98, 150, [p(4), p(5)], dur=.4, borda=PRETO)
                palavra(d, t, "estejam", W / 2, H / 2 + 68, 230, p(6, .2), (700, 0), .3, borda=PRETO)
        else:  # todos fecham os olhos de uma vez
            plano = 1
            for x, y, e in CEU:
                olho(d, x, y, e, 1 - expo(t, q, .3))
            if t > q + .1:
                txt(d, (W / 2, H / 2), "quietos", SERIF, 90)
            q = FIM("b7", 7) + .25  # um par de olhos espia e se esconde
            olho(d, 1380, 330, .9, expo(t, q, .25) - expo(t, q + .45, .2), olhar=-1 if t < q + .24 else 1)
    elif i == 16:
        s, f = 7., ImageFont.truetype(SERIF, 640)
        zx, zy = W / 2 - f.getlength("2008") / 2 + f.getlength("2") + f.getlength("0") / 2, H / 2 + 52
        n, g = p(3), GRITOU - .06
        if t < n:
            linha(d, t, ["só", "que", "em"], H / 2, 150, [p(0), p(1), p(2)], (0, 0), .1)
        else:
            q = 10 * min(1, max(0, (t - n - .4) / (GRITOU - n - .4))) ** 2  # treme cada vez mais
            xy = (W / 2 + q * math.sin(t * 80), H / 2 + q * math.cos(t * 67))
            if t > n + .35 and t < g:  # um coração dentro do zero
                k = (t - n) / .9 % 1 * 2
                r = 14 + 36 * (math.exp(-k * 5) + .7 * math.exp(-((k - .5) % 2) * 5))
                d.ellipse([zx - r, zy - r, zx + r, zy + r], fill=AMARELO)
            txt(d, xy, "2008", SERIF, 640)
        if t >= g:  # o grito nasce dentro do zero e toma a tela
            r = 40 * (2300 / 40) ** expo(t, g, .5)
            d.ellipse([zx - r, zy - r, zx + r, zy + r], fill=AMARELO)
            for k in range(8):
                q = 1500 * (t - g - .06) - 210 * k
                if 330 < q < r - 60:
                    d.arc([zx - q, zy - q, zx + q, zy + q], 0, 360, fill=PRETO, width=30)
            if r > 1500:
                q = 20 * math.exp(-(t - g) * 3)
                d.rounded_rectangle([90, 380, 1830, 720], 40, fill=AMARELO)
                palavra(d, t, "GRITOU", W / 2 + q * math.sin(t * 90), H / 2 + q * math.cos(t * 70), 400, g, (0, 0), .1, PRETO, SANS, AMARELO)
            fundo = AMARELO if t >= g + .4 else PRETO
    elif i == 17:
        s, fundo = 7., AMARELO
        im, d = tela(AMARELO)
        a = p(9)
        ang = -90 + 52 * expo(t, CENA[17], 1.2)
        mata(d, 40, PRETO, AMARELO, cresce=lambda k: k == TODAS.index(PERTO[2]), planos=(2,))
        fx, fy = antena(d, 560, 530 + 900 * (1 - expo(t, CENA[17], .7)), 350, ang, PRETO)
        pessoa(d, 905, 1012, 1.15, PRETO, 0)
        r = 46 * expo(t, p(8, .1), .7) + 26 * expo(t, p(16), .5)  # a estrela responde quando é citada
        if r > 2:
            astro(d, 1730, 190, r, t, PRETO)
        if t < a - .03:
            palavra(d, t, "uma antena", 1400, 640, 140, p(8, .3), (0, 450), .4, PRETO)
        else:
            L, g = math.hypot(1730 - fx, 190 - fy), math.atan2(190 - fy, 1730 - fx)
            fila = L * .62 * (1 - math.exp(-(t - a) * .9))  # saem em fila e vão freando: enviadas, ainda não entregues
            for k in range(7):  # cada mensagem é uma cartinha
                q = fila - k * 112
                if q > 30:
                    carta(d, fx + (1730 - fx) * q / L, fy + (190 - fy) * q / L, 34, g, PRETO, AMARELO)
            n = str(int(501 * expo(round(t * FPS) / FPS, a, max(1., P("b8", 13) - a + .3)) + .01))
            palavra(d, t, n, 1400, 540, 400, a, (0, 0), .1, PRETO)
            palavra(d, t, "mensagens", 1445, 880, 145, a + .15, (0, 350), .5, PRETO)
    elif i == 18:  # uma carta atravessando o espaço
        s, c = 6., CENA[18]
        cx, cy, ang = 800 + 80 * (t - c), H / 2 + 24 * math.sin((t - c) * 2.1), -.10 + .07 * math.sin((t - c) * 1.6)
        passando(d, t)
        for k in range(1, 8):  # o caminho que ela já fez
            d.rounded_rectangle([cx - 190 - k * 80, cy - 8, cx - 150 - k * 80, cy + 8], 8, fill=gradua(OSSO, 1 - k / 9))
        d.rounded_rectangle([cx - 190, cy + 148, cx + 190, cy + 292], 30, fill=PRETO)
        txt(d, (cx, cy + 218), str(int(2008 + 18 * expo(round(t * FPS) / FPS, c, 1.6) + .02)), SERIF, 165)
        linha(d, t, ["elas", "ainda", "estão"], 170, 170, [p(0), p(1), p(2)], (0, -500), borda=PRETO)
        linha(d, t, ["a", "caminho"], 950, 180, [p(3), p(4)], (0, 500), borda=PRETO)
        r = 2100 * (1 - expo(t, c, .8))  # o amarelo da cena anterior fecha até virar a carta
        if r > 150:
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=AMARELO)
        else:
            carta(d, cx, cy, 230, ang, AMARELO, PRETO, VERM)
    else:
        s, c, o = 6., CENA[19], CHEGA - .05
        g = expo(t, c, 1.4)
        R, X = 72 + 330 * g, 1690 + (1450 - 1690) * g
        if t >= o:  # recebida: a mesma tela vermelha de quem gritou
            fundo, plano = VERM, 1
            im, d = tela(VERM)
            ab = .25 + .75 * expo(t, o, .35)  # a estrela era um olho: abre com a mesma forma dos olhos da mata
            d.ellipse([X - R * 1.15, H / 2 - R * .72 * ab, X + R * 1.15, H / 2 + R * .72 * ab], fill=OSSO)
            k = 190 * expo(t, o, .3) + 60 * (t - o) / (ROSTO - o)  # a pupila abre para ler
            palavra(d, t, "o grito", 440, 400, 150, o - 2)
            palavra(d, t, "chega", 440, 590, 235, o, (0, 60), .25)
            fecha = min(1, max(0, (t - ROSTO + .28) / .24))
            q = k + 2300 * fecha ** 2  # ela engole a tela; do outro lado está ele
            d.ellipse([X - q, H / 2 - q, X + q, H / 2 + q], fill=PRETO)
            u = k * .8 * (1 - fecha ** 2)
            if u > 6:
                carta(d, X, H / 2, u, -.08, AMARELO, PRETO, VERM)
        else:
            passando(d, t)
            astro(d, X, H / 2, R, t, longo=.30)
            a = CENA[18]
            f = max(0, (t - c) / (o - c))  # segue viagem até a palavra "chega"
            lx, ly, ls = 800 + 80 * (c - a) + (X - R - 290 - 800 - 80 * (c - a)) * g + 195 * f, H / 2 + 24 * math.sin((t - a) * 2.1) * (1 - g), 230 - 130 * g - 30 * f
            carta(d, lx, ly, ls, -.10 + .07 * math.sin((t - a) * 1.6), AMARELO, PRETO, VERM)
            if t < p(8):
                palavra(d, t, "em", 400, 345, 130, p(6), (0, -500), borda=PRETO)
                palavra(d, t, "2029", 400, 560, 250, p(7), (0, 500), cor=AMARELO, borda=PRETO)  # menor e mais à esquerda: a carta passa ao lado
            else:
                palavra(d, t, "o grito", 440, 400, 150, p(8), (0, -300), .4, borda=PRETO)
    solta(d)
    return np.asarray(im, np.float32), np.float32(fundo), (i, plano), s, fino


def aproxima(t, *camadas):
    """A câmera chega devagar enquanto ele espreita; no grito, volta de uma vez."""
    z = 1 + .075 * min(1, max(0, (t - CENA[5]) / (GRITO - CENA[5])))
    if z == 1 or t >= GRITO - .06:
        return camadas
    m = np.float32([[z, 0, 330 * (1 - z)], [0, z, 860 * (1 - z)]])
    return [None if c is None else cv2.warpAffine(c.astype(np.float32), m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for c in camadas]


def com_rastro(t):
    """Obturador de 1/48 s: junta subquadros pelo valor mais distante do fundo, o que deixa o rastro sólido."""
    a, fundo, chave, s, fino = cena(t)
    dele = (a == np.float32(CHAVE)).all(2) if fino is not None else None
    lados = [cena(max(0, t + u), False) for u in (-.0104, .0104)]
    lados = [x[0] for x in lados if x[2] == chave]
    if dele is not None:
        lados = [np.where(dele[..., None], a, x) for x in lados]
    if any(abs(x[::6, ::6] - a[::6, ::6]).mean() > 1.2 for x in lados):
        rapido = any(abs(x[::6, ::6] - a[::6, ::6]).mean() > 25 for x in lados)  # quadro inteiro voando: mais subquadros, senão serrilha
        lados += [x[0] for x in (cena(max(0, t + u), False) for u in np.linspace(-.0104, .0104, 27 if rapido else 9)[1:-1] if u) if x[2] == chave]
        longe = abs(a - fundo).sum(2)
        for b in lados:
            l = abs(b - fundo).sum(2)
            m = l > longe
            if dele is not None:
                m &= ~dele
            a = np.where(m[..., None], b, a)
            longe = np.where(m, l, longe)
    return a, s, None if fino is None else fino * dele[..., None]


# ---------- som ----------
FASE = .37  # tempo 1 do compasso 0 na prévia (as frases dela começam nos compassos 1, 5, 9 e 13)
FASE0 = .557  # primeira nota da música no reel; lá no começo a frase dura 6 compassos


def som():
    """Música do reel, SÓ PARA TESTE: o começo vem do próprio reel com a voz tirada; o resto, da prévia oficial.
    Ela some quando o passo é ouvido e volta sempre no começo de uma frase dela, na hora que a voz pede."""
    n = int(TOTAL * SR)
    m, m0 = le("musica-teste.m4a"), le("musica-inicio-teste.wav")
    rms = lambda x: np.sqrt((x ** 2).mean())
    m0 = m0 * rms(m[int((FASE + 5 * COMP) * SR):int((FASE + 9 * COMP) * SR)]) / rms(m0[int(FASE0 * SR):int((FASE0 + 12 * COMP) * SR)])  # no reel ela está baixa, debaixo da voz
    trilha, antes = np.zeros((n, 2)), .012  # entra um fio antes, para não comer o ataque

    def toca(ini, compasso, fim_, m=m, fase=FASE):
        a, k = int((fase + compasso * COMP - antes) * SR), int((ini - antes) * SR)
        x = m[a:a + int((fim_ - ini + antes) * SR)].copy()
        assert len(x) >= int((fim_ - ini) * SR), f"a música acaba antes do trecho que começa no compasso {compasso}"
        x[:240] *= np.linspace(0, 1, 240)[:, None]
        x[-480:] *= np.linspace(1, 0, 480)[:, None]
        x = x[:n - k]
        trilha[k:k + len(x)] += x

    toca(T0, 0, P("b3", 12) - .1, m0, FASE0)  # o começo de verdade, até "um passo"
    toca(VOLTA, 5, QUIETO - .06)  # trecho calmo
    toca(GRITOU, 1, CHEGA - .05)  # a bateria só solta no grito, e para quando ele chega

    voz = np.zeros(n)
    env = np.zeros(n)  # 1 enquanto há fala; emenda as pausas da própria leitura, para a música não ficar subindo e descendo
    for a, z, x in CORTES:
        v = NARR[int(a * SR):int(z * SR)].copy()
        v[:480] *= np.linspace(0, 1, 480)
        v[-960:] *= np.linspace(1, 0, 960)
        k = int((a + x) * SR)
        voz[k:k + len(v)] += v[:n - k]
        env[max(0, k - SR // 10):k + len(v)] = 1
    env = np.convolve(env[::480], np.hanning(45) / np.hanning(45).sum(), "same").repeat(480)[:n]
    env = np.pad(env, (0, n - len(env)), mode="edge")
    s = trilha * (.50 - .33 * env)[:, None]

    def baque(t, f0=78, f1=34, d=1.1, vol=.5):
        k = np.arange(int(d * SR)) / SR
        x = np.sin(2 * np.pi * np.cumsum(f1 + (f0 - f1) * np.exp(-k * 9)) / SR) * np.exp(-k * 4) * np.minimum(k * 300, 1) * vol
        a = int(t * SR)
        s[a:a + len(x)] += x[:max(0, n - a), None]

    for t, v in ((CENA[2], .4), (P("b3", 7), .35), (GRITO, .9), (GRITO + 2.2, .7), (VOLTA, .4), (GRITOU, .8), (CHEGA, .8), (ROSTO, 1.)):
        baque(t, vol=v)
    for a in PASSOS:
        baque(a + .38, 62, 30, .9, .5)
    b = P("b8", 3) + .35  # coração antes do grito de 2008
    while b < GRITOU - .3:
        baque(b, 70, 45, .35, .42)
        baque(b + .22, 62, 42, .30, .28)
        b += .9

    def ronco(ini, fim_, v0, v1, corte=170, treme=0.):
        """Presença dele: ar grave, subindo de v0 a v1."""
        k = np.arange(int((fim_ - ini) * SR)) / SR
        r = np.random.default_rng(int(ini * 100))
        x = lfilter(*butter(2, [38, corte], "bp", fs=SR), r.standard_normal((len(k), 2)), axis=0)
        x = x / x.std() * .5 + (np.sin(2 * np.pi * 41 * k) + np.sin(2 * np.pi * 43.7 * k))[:, None] * .4
        q = np.linspace(0, 1, len(k)) ** 1.5
        x *= ((v0 + (v1 - v0) * q) * (1 + treme * np.sin(2 * np.pi * 23 * k)) * np.minimum(1, k * 4) * np.minimum(1, k[::-1] * 200))[:, None]
        a = int(ini * SR)
        s[a:a + len(x)] += x[:n - a]

    ronco(ABRE, GRITO, .02, .16)
    ronco(GRITO, GRITO + .5, .10, .22)  # sem médios enquanto a palavra soa
    ronco(GRITO + .5, GRITO + 2.72, .24, .55, 420, .45)
    ronco(ROSTO, TOTAL, .5, .45, 420, .45)
    k = np.arange(int(1. * SR)) / SR  # o sopro da onda do grito: cresce por trás da palavra e estoura quando ela acaba
    x = np.random.default_rng(3).standard_normal(len(k))
    x = lfilter(*butter(2, [500, 5200], "bp", fs=SR), x) * np.minimum(1, k / .5) ** 3 * np.exp(-np.maximum(0, k - .5) * 5) * .4
    a = int(GRITO * SR)
    s[a:a + len(x)] += x[:, None]
    r = np.random.default_rng(1)  # o passo: galho e folha seca
    for dt, dur, f, vol in ((0, .05, 1, .30), (.035, .03, 2, .20), (.11, .09, 1, .16), (.17, .05, 2, .10)):
        k = np.arange(int(dur * SR)) / SR
        x = np.diff(r.standard_normal(len(k) + 1)) if f == 2 else np.convolve(r.standard_normal(len(k)), np.ones(5) / 5, "same") * 1.6
        a = int((PASSO + dt) * SR)
        s[a:a + len(x)] += (x * np.exp(-k * 6 / dur) * vol)[:, None]
    baque(PASSO, 120, 60, .18, .45)
    s = np.tanh(s * 1.15) / np.tanh(1.15) + voz[:, None]  # a voz entra limpa, por fora da saturação
    s[-120:] *= np.linspace(1, 0, 120)[:, None]  # corte seco, só sem estalo
    wav.write(AQUI / "som.wav", SR, (np.clip(s / abs(s).max() * .97, -1, 1) * 32767).astype(np.int16))


def quadro(n):
    cv2.setNumThreads(1)
    t = n / FPS
    if t >= ROSTO:
        return rosto_final(t, n).astype(np.uint8).tobytes()
    u = t - GRITO
    if 0 <= u < REVELA and t < CENA[9]:
        if u > 2.72:  # o corte: preto e silêncio
            return bytes(W * H * 3)
        if u > .95:
            return M.pelicula(revelado(t), n).astype(np.uint8).tobytes()
    a, s, fino = com_rastro(t)
    a, fino = aproxima(t, a, fino)
    q = imprimir(a, n, s, fino)
    if 0 <= u <= .95:
        q = onda_do_grito(q.astype(np.float32), t, n).astype(np.uint8)
    return q.tobytes()


def main():
    som()
    med = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(AQUI / "som.wav"), "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
    ganho = -14 - float(re.findall(r"I:\s+(-?[\d.]+) LUFS", med)[-1])  # ganho único até -14 LUFS: normalizador dinâmico faria a música "respirar"
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                           "-i", str(AQUI / "som.wav"), "-r", "24", "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p",
                           "-af", f"volume={ganho:.2f}dB,alimiter=limit=0.84:level=false", "-ar", "48000", "-c:a", "aac", "-b:a", "256k", "-t", f"{TOTAL:.3f}", str(SAIDA)], stdin=subprocess.PIPE)
    with Pool(6) as p:
        for q in p.imap(quadro, range(math.ceil(TOTAL * FPS)), chunksize=4):
            ff.stdin.write(q)
    ff.stdin.close()
    assert ff.wait() == 0, "ffmpeg falhou"
    print("pronto", round(TOTAL, 2), "s; cenas em", [round(a, 1) for a in CENA])


if __name__ == "__main__":
    main()
