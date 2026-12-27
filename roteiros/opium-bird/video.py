"""Opium Bird em pé (1080 x 1920), em inglês e em laço.   uv run video.py

As aves são as imagens originais de quem criou o meme, recortadas do fundo para poderem se mexer, e trechos de vídeos da época.
Na primeira cena há uma ave gigante quase invisível na neblina, atrás do texto. "Look again" mostra que ela sempre esteve ali,
e o último quadro emenda no primeiro. Tudo o que importa fica na área livre do Reels: x de 120 a 960, y de 380 a 1330.
"""
import json
import math
import os
import re
import subprocess
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "floresta"))
import cv2
import numpy as np
import scipy.io.wavfile as wav
from PIL import Image, ImageDraw, ImageFont
from scipy.signal import butter, sosfiltfilt

from audio import SR, le, sem_chiado, volume

SAIDA = AQUI.parents[1] / "saida" / "opium-bird-reels.mp4"
IMG = AQUI / "imagens"
W, H, FPS = 1080, 1920, 24
ZONA = (120, 380, 960, 1330)
OSSO, TINTA, VERM = (.93, .92, .89), (.055, .06, .075), (.86, .05, .04)
SERIF, GORDA = "timesbd.ttf", "ariblk.ttf"

# ---------- linha do tempo: quem manda é a voz ----------
PAL = {b["bloco"]: b["palavras"] for b in json.loads((AQUI / "narracao.json").read_text(encoding="utf-8"))}
sr, NARR = wav.read(AQUI / "narracao.wav")
assert sr == SR and NARR.ndim == 1, "a narração precisa ser mono, em 48 kHz"
NARR = sem_chiado(NARR.astype(np.float64) / 32768)
FALA0 = .34
NOTA, BATE, COMP = 8.89, 22.6025, 3.4276  # na música: primeira nota, primeiro compasso com batida, duração do compasso
# (bloco, primeira palavra, silêncio somado à pausa natural antes dela)
TRECHOS = [("b1", 0, 0), ("b2", 0, .75), ("b3", 0, .25), ("b4", 0, None), ("b5", 0, .35), ("b5", 4, .2), ("b6", 0, .75), ("b7", 0, .3), ("b7", 5, .3), ("b8", 0, .5),
           ("b8", 5, .25), ("b8", 6, .8), ("b9", 0, 1.5), ("b10", 0, .8)]
INICIO, CORTES, _soma = {}, [], FALA0 - PAL["b1"][0][1]
for _k, (_b, _i, _s) in enumerate(TRECHOS):
    if _s is None:  # a cena do nome abre junto com a primeira batida, e a voz vem logo depois
        _s = INICIO["b1", 6] + PAL["b1"][6][2] - PAL["b1"][6][1] + .24 + BATE - NOTA + .16 - PAL[_b][0][1] - _soma
        assert .1 < _s < 1.2, _s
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


T0 = FIM("b1", 6) + .24  # primeira nota da música: só depois da primeira frase
AGORA, OLHE, ANO = P("b8", 5), P("b8", 6), P("b5", 5)
PISCA1, PISCA2 = FIM("b8", 5) + .30, FIM("b8", 7) + .10  # os dois instantes em que o olho está fechado
SURGE = PISCA2 + .16
SILENCIO = 1.5
FALOU = FIM("b10", 7)
TOTAL = math.ceil((FALOU + 1.65 + SILENCIO) * 8) / 8
CORTE = dict(encara=T0, data=P("b2", 0) - .10, onde=P("b2", 10) - .10, semnome=P("b3", 0) - .12, semexp=P("b3", 2) - .10, alto=P("b3", 4) - .12, titulo=T0 + BATE - NOTA,
             parede=P("b4", 7) - .12, aviso=P("b5", 0) - .12, ano=ANO - .04, quem=P("b6", 0) - .12, porque=P("b6", 6) - .12, sabemos=P("b7", 0) - .14, ninguem=P("b7", 5) - .14,
             dava=P("b8", 0) - .14, talvez=P("b9", 0) - .12, real=P("b9", 7) - .12, fim=P("b10", 0) - .42)
assert list(CORTE.values()) == sorted(CORTE.values()), CORTE


def io(t, a, d):
    x = min(max((t - a) / d, 0), 1)
    return x * x * x * (x * (6 * x - 15) + 10)


def expo(t, a, d):
    x = min(max((t - a) / d, 0), 1)
    return (1 - 2 ** (-10 * x)) / (1 - 2 ** -10)


def s_(x, a, b):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


# ---------- texturas prontas ----------
_r = np.random.default_rng(11)


def _nuvem(h, w, base, oit):
    """Ruído de nuvem que se repete na horizontal, de 0 a 1."""
    x = 0
    for k in range(oit):
        q = _r.random((base[0] * 2 ** k + 1, base[1] * 2 ** k)).astype(np.float32)
        q = np.hstack([q[:, -2:], q, q[:, :2]])
        e = w / (base[1] * 2 ** k)
        g = cv2.resize(q, (int(w + 4 * e), h), interpolation=cv2.INTER_CUBIC)[:, int(2 * e):int(2 * e) + w]
        x = x + g / 1.75 ** k
    return (x - x.min()) / (x.max() - x.min())


NEVOA = np.hstack([_q := _nuvem(H + 400, 2160, (5, 6), 6), _q[:, :W + 8]])
ONDA = np.stack([_nuvem(512, 512, (10, 10), 2) * 2 - 1, _nuvem(512, 512, (26, 26), 2) * 2 - 1])
GRAO = _r.standard_normal((H + 256, W + 256)).astype(np.float32)
GRAO = cv2.GaussianBlur(GRAO, (0, 0), .75)
GRAO /= GRAO.std()
PAPEL = cv2.GaussianBlur(_r.standard_normal((600, 1400)).astype(np.float32), (0, 0), 1.3)
PAPEL /= PAPEL.std()
FLOCOS = [(float(a), float(b), float(c), float(d)) for a, b, c, d in zip(_r.random(420), _r.random(420), _r.random(420) ** 2, _r.random(420) * 6.283)]
_gx, _gy = np.meshgrid((np.arange(-1, W // 4 + 1, dtype=np.float32) + .5) * 4 - .5, (np.arange(-1, H // 4 + 1, dtype=np.float32) + .5) * 4 - .5)
_VIN = np.hypot((np.arange(W) - W / 2) / W * 1.05, ((np.arange(H) - H * .47) / H)[:, None]).astype(np.float32)


@lru_cache(None)
def arte(nome):
    x = cv2.imdecode(np.fromfile(IMG / f"{nome}.png", np.uint8), cv2.IMREAD_UNCHANGED)
    return x[..., ::-1].copy() if x.ndim == 3 else x


def cheio(q):
    """Grade calculada a cada 4 pontos -> tela inteira."""
    return cv2.resize(q, (W + 8, H + 8), interpolation=cv2.INTER_LINEAR)[4:-4, 4:-4]


def pega(x, X, Y, fora=cv2.BORDER_REFLECT):
    return cv2.remap(x, np.float32(X), np.float32(Y), cv2.INTER_CUBIC, borderMode=fora).astype(np.float32) / 255


# ---------- as aves: onde cada uma dobra ----------
AVES = {"frente": dict(topo=95, base=1700, pescoco=(800, 520), bico=(775, 320, 95, 190), olhos=[(722.6, 175.5, 17, 18), (828.7, 175.5, 17, 18)]),
        "branco": dict(topo=80, base=1420, pescoco=(775, 330), bico=(755, 300, 60, 170), olhos=[(688, 142, 12, 19), (828.6, 132, 14, 19)]),
        "costas": dict(topo=40, base=1390, pescoco=(985, 440), bico=(885, 290, 55, 140), olhos=[]),
        "olha": dict(topo=110, base=1390, pescoco=(600, 450), bico=(700, 280, 75, 95), olhos=[]),
        "mar": dict(topo=20, base=1180, pescoco=(850, 760), bico=(880, 430, 95, 260), olhos=[]),
        "garra": dict(topo=60, base=1800, pescoco=(730, 520), bico=(755, 320, 65, 130), olhos=[(663, 182, 18, 22), (793, 168, 14, 20)]),
        "vento": dict(topo=90, base=1750, pescoco=(790, 500), bico=(770, 330, 55, 140), olhos=[]),
        "encosta": dict(topo=520, base=1150, pescoco=(985, 650), bico=(1010, 600, 18, 22), olhos=[]),
        "boca": dict(topo=110, base=1300, pescoco=(745, 380), bico=(745, 230, 40, 90), olhos=[])}

ROSTO = {"frente": (560, 60, 460), "branco": (545, 40, 460), "garra": (505, 40, 460)}  # canto e lado do rosto ampliado 4x


def mexe(nome, X, Y, t, vento=1., cabeca=0., vira=0., gente=False):
    """Ponto da tela -> ponto da foto parada. cabeca = inclinação em graus; vira = quanto o bico anda para o lado."""
    a = AVES[nome]
    h = (Y - a["topo"]) / (a["base"] - a["topo"])
    p = s_(h, .10, .5) * (1 - s_(h, .86, 1.))  # cabeça e chão ficam firmes: quem balança são as penas
    onda = lambda k, u, v: cv2.remap(ONDA[k], np.mod(u, 511).astype(np.float32), np.mod(v, 511).astype(np.float32), cv2.INTER_LINEAR)
    n1, n2 = onda(0, X * .22 - t * 26, Y * .13), onda(1, X * .42 - t * 95, Y * .16 + t * 12)
    X = X + vento * p * (5.5 * np.sin(Y * .0105 - t * 1.9 + 2.6 * n1) + 6 * n2)
    Y = Y + vento * p * 2.2 * n1
    if gente:
        return X, Y
    Y = Y + 2.6 * np.sin(t * 1.55) * (1 - s_(h, .3, .95))  # respira
    if cabeca:
        px, py = a["pescoco"]
        g = np.radians(-cabeca) * (1 - s_(Y, a["topo"] + (py - a["topo"]) * .55, py + (py - a["topo"]) * .35))
        c, s = np.cos(g), np.sin(g)
        X, Y = px + c * (X - px) - s * (Y - py), py + s * (X - px) + c * (Y - py)
    if vira:
        bx, by, rx, ry = a["bico"]
        X = X - vira * np.exp(-((X - bx) / (rx * 1.6)) ** 2 - ((Y - by) / (ry * 1.35)) ** 2)
    return X, Y


def cor_de(nome, X, Y, pisca=0.):
    """A cor da foto em cada ponto. No rosto usa a versão ampliada, quando há. pisca = 0 olho aberto, 1 fechado: a pele do lado toma o
    lugar do olho e fica só o risco da pálpebra."""
    c = pega(arte(nome), X, Y)
    if nome in ROSTO:
        x0, y0, l = ROSTO[nome]
        U, V = (X - x0) * 4 + 1.5, (Y - y0) * 4 + 1.5
        m = s_(U, 20, 180) * s_(-U, -4 * l + 20, -4 * l + 180) * s_(V, 20, 180) * s_(-V, -4 * l + 20, -4 * l + 180)
        c += (pega(arte(nome + "-rosto"), U, V) - c) * m[..., None]
    if pisca > 0:
        meio = AVES[nome]["bico"][0]
        for x, y, rx, ry in AVES[nome]["olhos"]:
            m = (((X - x) / (rx * 1.4)) ** 2 + ((Y - y) / (ry * 1.4)) ** 2 < 1) & (Y < y - ry * 1.4 + 2.8 * ry * pisca)
            if m.any():
                pele = pega(arte(nome), (x + np.sign(meio - x) * rx * 2.6 + (X[m] - x) * .3)[:, None], Y[m][:, None])[:, 0]
                c[m] = pele * (1 - .6 * np.exp(-((Y[m] - (y + ry * (.2 - .25 * ((X[m] - x) / rx) ** 2))) / (ry * .13)) ** 2) * min(1, pisca * 1.3))[:, None]
    return c


def foto(nome, cx, cy, z, t, vento=1., cabeca=0., vira=0., pisca=0., fundo=None, longe=.10, meio=None, ave=1., gente=1., ref=None):
    """A foto viva, com (cx, cy) dela no centro da tela e z pontos de tela por ponto. meio(im) desenha entre o fundo e a ave.
    longe = quanto o fundo se mexe menos que a figura; ave e gente = presença de cada um, número ou mapa. Devolve (imagem, recorte da ave)."""
    rx, ry, rz = ref or (cx, cy, z)
    zf = rz * (z / rz) ** (1 - longe * 2.2)
    X, Y = rx + (cx - rx) * (1 - longe) + (_gx - W / 2) / zf, ry + (cy - ry) * (1 - longe) + (_gy - H / 2) / zf
    im = pega(arte(fundo or nome + "-fundo"), cheio(X), cheio(Y))
    if meio:
        im = meio(im)
    X, Y = cx + (_gx - W / 2) / z, cy + (_gy - H / 2) / z
    A = 0
    for quem, q in (("ave", ave), ("gente", gente)):
        if not (IMG / f"{nome}-{quem}.png").exists() or (np.isscalar(q) and q <= 0):
            continue
        U, V = mexe(nome, X, Y, t, vento, cabeca, vira, quem == "gente")
        U, V = cheio(U.astype(np.float32)), cheio(V.astype(np.float32))
        h, w = arte(nome).shape[:2]
        # onde a figura encosta na borda da foto, ela continua (repete a última linha); no resto, fora é vazio
        m = cv2.remap(arte(f"{nome}-{quem}"), U, np.minimum(V, h - 2), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float32) / 255 * q
        im += (cor_de(nome, U, V, pisca if quem == "ave" else 0) - im) * m[..., None]
        A = m if quem == "ave" else np.maximum(A * (1 - m), 0)
    return im, A


# ---------- o plano aberto, começo e fim do laço ----------
T_PERTO = np.loadtxt(IMG / "ampla-perto.txt")
CENTRO, Z0 = (415., 742.), 1080 / 826
GIG = (428., 318., 1.02)  # cabeça da ave gigante: x, y e tamanho, em pontos do plano aberto


def aberto(u, zoom=1., alvo=(430., 640.), gig=.075, olhos=1., t=None, pisca=0., escurece=0.):
    """u = segundos em volta do laço (negativo no fim, positivo no começo). gig = quanto da ave gigante a neblina deixa ver."""
    z = Z0 * zoom
    k = 1 - 1 / zoom
    cx, cy = CENTRO[0] + (alvo[0] - CENTRO[0]) * k, CENTRO[1] + (alvo[1] - CENTRO[1]) * k
    X, Y = cx + (_gx - W / 2) / z, cy + (_gy - H / 2) / z
    n = cv2.remap(ONDA[1], np.mod(X * .9 - u * 60, 511).astype(np.float32), np.mod(Y * .5, 511).astype(np.float32), cv2.INTER_LINEAR)
    b = s_(Y, 660, 760) * (1 - s_(Y, 860, 915)) * s_(np.abs(X - 415), 135, 60)
    X, Y = cheio((X + 1.5 * n * b).astype(np.float32)), cheio(Y.astype(np.float32))
    im = pega(arte("ampla0"), X, Y)
    if gig > 0:
        gx, gy, e = GIG
        w = zoom ** .35  # ela está longe: cresce menos quando a câmera chega
        U, V = 755 + (cx + (_gx - W / 2) / (Z0 * w) - gx + (alvo[0] - cx) * 0) / e, 140 + (cy + (_gy - H / 2) / (Z0 * w) - gy) / e
        U, V = mexe("branco", U, V, u, .8)
        U, V = cheio(U.astype(np.float32)), cheio(V.astype(np.float32))
        m = cv2.remap(arte("branco-ave"), U, V, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float32) / 255
        m *= (1 - s_(Y, 610, 770)) * (.62 + .38 * s_(NEVOA[:H, int(u * 14) % 2160:][:, :W], .2, .75))
        g = cor_de("branco", U, V, pisca).mean(2)
        m *= (1 - cv2.remap(arte("ampla0-ave"), X, Y, cv2.INTER_LINEAR).astype(np.float32) / 255)
        escuro = im * np.clip(1.5 * g - .28, 0, 1.05)[..., None]  # contra o céu branco ela é uma sombra
        im += (escuro - im) * (m * gig)[..., None]
    q = T_PERTO
    U, V = (q[0, 0] * X + q[0, 1] * Y + q[0, 2]).astype(np.float32), (q[1, 0] * X + q[1, 1] * Y + q[1, 2]).astype(np.float32)
    m = s_(U, 30, 120) * (1 - s_(U, 700, 800)) * s_(V, 40, 260) * (1 - s_(V, 1330, 1440))
    if gig > 0:  # em volta das figuras o detalhe não pode apagar a ave de trás
        m = m * np.maximum(cv2.remap(cv2.dilate(arte("ampla0-ave"), np.ones((3, 3))), X, Y, cv2.INTER_LINEAR).astype(np.float32) / 255, s_(V, 1050, 1200))
    im += (pega(arte("ampla-perto"), U, V) - im) * m[..., None]
    return im * (1 - escurece)


# ---------- neve, neblina, película ----------
def neve(im, u, quanto=1., vento=1., forca=.8):
    """Três distâncias de floco. u pode atravessar a emenda do laço sem pulo."""
    a = np.zeros((H // 2, W // 2), np.uint8)
    for x, y, k, f in FLOCOS[:int(420 * quanto)]:
        v = .35 + 1.3 * k
        X = ((x * 700 + (vento * 95 * v) * u + 14 * math.sin(u * 1.3 + f)) % 700 - 80)
        Y = ((y * 1100 + (120 * v) * u) % 1100 - 70)
        dx, dy = vento * 95 * v * .02, 120 * v * .02
        cv2.line(a, (int(X * 16), int(Y * 16)), (int((X + dx) * 16), int((Y + dy) * 16)), int(90 + 150 * min(1, k + .25)), 1 + int(2.6 * k), cv2.LINE_AA, 4)
    a = cv2.resize(cv2.GaussianBlur(a, (0, 0), 1.3), (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255 * forca
    claro = im.mean(2)
    cor = np.where(claro > .72, claro - .20, .92)  # no céu branco, floco só aparece mais escuro
    im += (cor[..., None] - im) * a[..., None]
    return im


def neblina(im, u, q, cor=.80, vel=38, y0=0., y1=1.):
    d = int(u * vel) % 2160
    n = s_(NEVOA[:H, d:d + W], .30, .85) * q
    n = n * s_(np.arange(H, dtype=np.float32)[:, None] / H, y0, y1) if y1 > y0 else n
    im += (cor - im) * n[..., None]
    return im


def pelicula(im, n, luz=1., contraste=1., sat=.16, vin=.55, grao=.030, tom=(1.0, 1.0, 1.0), agita=1., rubro=False):
    """Cor fria e quase sem saturação, canto escuro, grão e um leve balanço de projetor."""
    r = np.random.default_rng(n // 2)  # o grão troca a cada dois quadros, como filme antigo; também deixa o arquivo leve
    l = (im @ np.float32([.3, .59, .11]))[..., None]
    if rubro:  # só a data fica vermelha
        sat = np.where(im[..., :1] - im[..., 1:].max(2, keepdims=True) > .30, 1., sat)
    x = np.clip(l + (im - l) * np.float32(sat), 0, 1.2) * luz
    x = .46 + (x - .46) * contraste
    x = x * (1 - vin * s_(_VIN, .22, .78))[..., None]
    x = np.clip(x, 0, 1)
    x = x * np.float32([.955, .985, 1.03]) * np.float32(tom) + (1 - x) * np.float32([.010, .016, .026])
    if agita:
        k = n // 2
        dx, dy = 1.3 * math.sin(k * 2.1) * agita, 1.6 * math.sin(k * 1.37 + 1) * agita
        x = cv2.warpAffine(x, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
    a, b = r.integers(0, 256, 2)
    g = GRAO[a:a + H, b:b + W]
    m = x.mean(2)
    return x + (g * grao * (.35 + 1.3 * np.sqrt(np.clip(m * (1.05 - m), 0, 1))))[..., None]


def palpebra(im, a):
    """O olho de quem assiste: a = 1 aberto, 0 fechado."""
    if a >= 1:
        return im
    x = ((np.arange(W, dtype=np.float32) - W / 2) / (W * .86)) ** 2
    y = np.arange(H, dtype=np.float32)[:, None] - H * .46
    alto = 1500 * a ** 1.25 * (1 - x)
    m = s_(alto - np.abs(y) * np.where(y < 0, 1.0, 1.12), -10, 70 + 160 * a) if a > 0 else np.zeros((H, W), np.float32)
    return im * m[..., None]


# ---------- letras ----------
@lru_cache(None)
def largura(s, fonte, aperto):
    f = ImageFont.truetype(fonte, 400)
    return (f.getlength(s) + aperto * 400 * (len(s) - 1)) / 400


@lru_cache(400)
def glifo(s, tam, fonte=SERIF, estica=1., aperto=-.035, gasto=1.):
    """Letra de jornal velho: tinta com a borda comida. Devolve (máscara, linha de base)."""
    f = ImageFont.truetype(fonte, int(round(tam)))
    w, m = int(largura(s, fonte, aperto) * tam) + 60, int(tam * 1.5)
    q = Image.new("L", (w, m), 0)
    d, x = ImageDraw.Draw(q), 30.
    for a, b in zip(s, s[1:] + " "):
        d.text((x, m * .74), a, font=f, fill=255, anchor="ls")
        x += f.getlength(a + b) - f.getlength(b) + aperto * tam
    a = np.asarray(q, np.float32) / 255
    if estica != 1:
        a = cv2.resize(a, (w, int(m * estica)), interpolation=cv2.INTER_CUBIC)
    a = cv2.GaussianBlur(a, (0, 0), 1.5)
    p = cv2.resize(PAPEL, (max(1400, a.shape[1]), max(600, a.shape[0])))[:a.shape[0], :a.shape[1]]
    return np.clip((a - .5 + p * .085 * gasto) * 3.2 + .5, 0, 1), m * .74 * estica


def poe(im, m, x, y, cor, q=1., recorte=None, sombra=0.):
    """Pinta a máscara com o canto em (x, y). recorte = onde NÃO pintar, porque a ave passa na frente."""
    x, y = int(round(x)), int(round(y))
    if sombra:
        f = cv2.GaussianBlur(cv2.copyMakeBorder(m, 40, 40, 40, 40, cv2.BORDER_CONSTANT), (0, 0), 16)
        poe(im, np.clip(f * 1.5, 0, 1), x - 40, y - 40, (.9, .92, .95) if cor == TINTA else (0, 0, 0), q * sombra, recorte)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + m.shape[1]), min(H, y + m.shape[0])
    if x0 >= x1 or y0 >= y1 or q <= 0:
        return
    a = m[y0 - y:y1 - y, x0 - x:x1 - x] * q
    if recorte is not None:
        a = a * (1 - recorte[y0:y1, x0:x1])
    im[y0:y1, x0:x1] += (np.float32(cor) - im[y0:y1, x0:x1]) * a[..., None]


def fala(im, t, b, cortes, y, teto, cor=OSSO, some=None, recorte=None, x=W / 2, larg=ZONA[2] - ZONA[0], fonte=SERIF, estica=1.12, sombra=.55, cores=None, entre=.98):
    """As palavras da narração, cada uma no instante em que é dita. y = centro do bloco; teto = maior tamanho de cada linha."""
    q0 = 1 - io(t, some, .22) if some is not None else 1
    if q0 <= 0:
        return
    ap = -.035
    linhas = [[re.sub(r"[,.…]+$", lambda k: "." if k[0] == "." and (b, j) in PONTO else "", PAL[b][k][0]).lower() for k in range(i, j)] for i, j in cortes]
    tams = [min(q, larg / largura(" ".join(l), fonte, ap)) for l, q in zip(linhas, teto)]
    alto = [q * entre * estica * .86 for q in tams]
    y -= sum(alto) / 2
    for n, ((i, j), l, tam, a) in enumerate(zip(cortes, linhas, tams, alto)):
        esq = x - largura(" ".join(l), fonte, ap) * tam / 2
        for k, s in enumerate(l):
            t0 = P(b, i + k) - .05
            if t >= t0:
                m, base = glifo(s, round(tam), fonte, estica)
                sobe = 26 * (1 - expo(t, t0, .5))
                dx = largura(" ".join(l[:k]) + " ", fonte, ap) * tam + ap * tam if k else 0
                poe(im, m, esq + dx - 30, y + a * .84 - base + sobe, (cores or {}).get(i + k, cor), q0 * min(1, (t - t0) / .10 + .25), recorte, sombra)
        y += a


PONTO = {("b1", 7), ("b3", 2), ("b3", 4), ("b8", 5), ("b10", 8), ("b9", 7), ("b7", 15), ("b7", 11)}


# ---------- clipes com movimento de verdade ----------
_clipe = {}


def clipe(nome, n):
    if nome not in _clipe:
        _clipe[nome] = [cv2.VideoCapture(str(_curto(IMG / f"{nome}.mp4"))), -2, None]
    c = _clipe[nome]
    n = int(min(max(n, 0), c[0].get(cv2.CAP_PROP_FRAME_COUNT) - 1))
    if n != c[1]:
        if n != c[1] + 1:
            c[0].set(cv2.CAP_PROP_POS_FRAMES, n)
        ok, q = c[0].read()
        assert ok, (nome, n)
        c[1], c[2] = n, q[..., ::-1].copy()
    return c[2]


def _curto(p):
    """O OpenCV não abre vídeo em caminho com acento: usa o caminho relativo à pasta do script."""
    return os.path.relpath(p, os.getcwd())


def encaixa(q, cx, cy, z):
    """Quadro de clipe na tela: (cx, cy) no centro, z pontos de tela por ponto."""
    return cv2.warpAffine(q, np.float32([[z, 0, W / 2 - cx * z], [0, z, H / 2 - cy * z]]), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT).astype(np.float32) / 255


def ruido_ia(im, q, n, m=None):
    """Como a máquina faz a imagem: começa em estática e vai tirando ruído. q = 1 só estática, 0 imagem pronta."""
    if q <= 0:
        return im
    r = np.random.default_rng(900 + n // 2)
    b = r.standard_normal((H // 8, W // 8, 3)).astype(np.float32)
    b = .55 * b.mean(2, keepdims=True) * 1.7 + .35 * b
    b = cv2.resize(b, (W, H), interpolation=cv2.INTER_NEAREST) * .20 + .44
    x = cv2.GaussianBlur(im, (0, 0), 1 + 34 * q ** 1.5) if q > .03 else im
    x = x * (1 - q ** .8) + b * q ** .8 + (b - .44) * .55 * math.sin(math.pi * min(1, q)) * (1 - q)
    return x if m is None else im + (x - im) * m[..., None]


# ---------- as cenas ----------
def treme(t, a=1.):
    """Câmera na mão."""
    return a * (3.2 * math.sin(t * 1.7) + 1.8 * math.sin(t * 3.9 + 1)), a * (2.8 * math.sin(t * 1.3 + 2) + 1.6 * math.sin(t * 4.6))


def ampla_de_volta(u, t):
    """As duas pontas do laço: u < 0 no fim do vídeo, u >= 0 no começo."""
    return neve(aberto(u, 1 + .10 * io(u, .0, T0 + .1) if u >= 0 else 1.), u, .55, .8, .55)


def cena(t, n):
    c = max((k for k in CORTE if CORTE[k] <= t), key=lambda k: CORTE[k], default="abre")
    a = CORTE.get(c, 0)
    d = t - a
    g = dict(luz=.97, contraste=1.10)
    hx, hy = treme(t)
    if c == "abre":
        im = ampla_de_volta(t, t)
        fala(im, t, "b1", [(0, 3), (3, 6), (6, 7)], 585, (150, 150, 190), TINTA, sombra=0)
        return im, dict(luz=1.0, contraste=1.10, vin=.36, agita=0)
    if c == "encara":  # primeira nota: ela, de perto, olhando para quem assiste
        z = 2.05 + .22 * d
        im, _ = foto("frente", 778 + hx * .5, 330 + hy * .5, z, t, 1.2, cabeca=-3 + 5 * io(t, a, 1.1), vira=9 - 14 * io(t, a + .1, .9), ref=(778, 330, 2.05))
        return neve(im, t, .7, 1.4), dict(luz=.93, contraste=1.62, vin=1.05)
    if c == "data":  # a publicação original, tocando
        q = clipe("post", d * FPS * .62)
        abre = io(t, P("b2", 8) - .22, .55)
        lado = 824 + (1920 - 824) * abre
        yc = 916 + (960 - 916) * abre
        im = np.zeros((H, W, 3), np.float32)
        x = cv2.resize(q, (int(lado), int(lado)), interpolation=cv2.INTER_AREA if lado < 1080 else cv2.INTER_CUBIC).astype(np.float32) / 255
        y0, x0 = int(yc - lado / 2), int(W / 2 - lado / 2)
        ys, xs = slice(max(0, y0), min(H, y0 + int(lado))), slice(max(0, x0), min(W, x0 + int(lado)))
        im[ys, xs] = x[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0] * io(t, FIM("b2", 2) - .10, .35)
        if abre < 1:
            fala(im, t, "b2", [(1, 3)], 436, (142,), some=P("b2", 8) - .3, sombra=0)
        fala(im, t, "b2", [(8, 10)], 1190, (230,), sombra=.8)
        return im, dict(luz=.95, contraste=1.35, vin=.30 + .5 * abre)
    if c == "onde":
        z = 1.62 - .20 * expo(t, a, 2.4)
        im, _ = foto("encosta", 930 + hx, 760 + hy, z, t, 1.6, ref=(930, 760, 1.5), longe=.2)
        im = neblina(im, t, .45, .78, 60, .30, .75)
        im = neve(im, t, 1., 1.8)
        fala(im, t, "b2", [(12, 14), (14, 16)], 1160, (170, 190), OSSO, sombra=.75)
        return im, dict(luz=.98, contraste=1.45, vin=.95)
    if c == "semnome":
        z = 1.95 + .16 * d
        im, _ = foto("garra", 745 + hx * .6, 420 + hy * .6, z, t, 1.3, cabeca=-2 + 4 * io(t, a, .9), vira=-8 + 14 * io(t, a, .8), ref=(745, 420, 1.95), pisca=math.sin(math.pi * min(1, max(0, (d - .45) / .26))))
        im = neve(im, t, .8, 1.5)
        fala(im, t, "b3", [(0, 2)], 1190, (230,), sombra=.85)
        return im, dict(luz=1.02, contraste=1.5, vin=1.)
    if c == "semexp":
        z = 1.50 + .12 * d
        im, _ = foto("vento", 790 + hx, 560 + hy, z, t, 3.4, cabeca=2 - 5 * io(t, a, 1.2), vira=6 - 12 * io(t, a, 1.), ref=(790, 560, 1.5))
        im = neve(neblina(im, t * 2.6, .5, .74, 90, .2, .8), t * 1.6, 1., 2.6)
        fala(im, t, "b3", [(2, 3), (3, 4)], 1150, (200, 190), sombra=.85)
        return im, dict(luz=.95, contraste=1.6, vin=1.)
    if c == "alto":  # começa na pessoa e sobe, sobe, até a cabeça que olha para ela
        k = io(t, a + .10, P("b3", 8) + .25 - a)
        x, y, z = 1110 + (690 - 1110) * k, 1090 + (505 - 1090) * k, 2.35 + (1.42 - 2.35) * k
        im, _ = foto("olha", x + hx * .7, y + hy * .7, z, t, 1.1, cabeca=-1.5 + 6 * io(t, a + .8, 1.6), ref=(900, 800, 1.7), longe=.16)
        im = neve(neblina(im, t, .35, .8, 40, .35, .9), t, .9, 1.4)
        fala(im, t, "b3", [(4, 6), (6, 8), (8, 10)], 1120, (150, 170, 150), sombra=.85)
        return im, dict(luz=1., contraste=1.5, vin=.9)
    if c == "titulo":  # o nome, atrás da cabeça dela
        z = 1.30 + .10 * expo(t, a, 3)
        ti = P("b4", 5) - .06
        sobe = 1 - expo(t, ti, .8)

        def atras(im):
            if t >= ti:
                m, base = glifo("OPIUM", 262, SERIF, 1.80, -.012)
                poe(im, m, W / 2 - m.shape[1] / 2, 726 - base + 420 * sobe, OSSO, 1, sombra=.5)
            return im
        im, A = foto("mar", 868 + hx * .6, 222 + hy * .6, z, t, .8, cabeca=-2 + 4 * io(t, a, 2.4), vira=-14 + 26 * io(t, a + .2, 2.2), ref=(868, 222, 1.35), meio=lambda q: atras(q * .62), longe=.14)
        im = neve(neblina(im, t, .4, .55, 30, .55, 1.), t, .8, 1.2)
        fala(im, t, "b4", [(0, 2), (2, 5)], 505, (135, 135), some=ti - .16, sombra=.7)
        if t >= P("b4", 6) - .06:
            e = 1 - expo(t, P("b4", 6) - .06, .7)
            m, base = glifo("BIRD", 312, SERIF, 1.62, -.012)
            poe(im, m, W / 2 - m.shape[1] / 2, 1310 - base + 260 * e, OSSO, min(1, (t - P("b4", 6) + .06) / .1), sombra=.8)
        return im, dict(luz=1.06, contraste=1.55, vin=.95)
    if c == "parede":  # o mesmo vídeo, e outro, e outro
        fim = CORTE["aviso"] - a
        zz = 5 * (1 / 5) ** io(d, .25, max(.8, fim - .55))
        q = clipe("parede", d * FPS)
        im = encaixa(q, W / 2, H / 2, zz)
        if zz > 1.6:  # o do meio, em alta, enquanto ele ainda é o único
            p = aberto(d * .5, 1., gig=0)
            e = zz / 5
            p = cv2.warpAffine(p, np.float32([[e, 0, W / 2 * (1 - e)], [0, e, H / 2 * (1 - e)]]), (W, H), flags=cv2.INTER_AREA)
            m = np.zeros((H, W), np.float32)
            m[int(H / 2 * (1 - e)):int(math.ceil(H / 2 * (1 + e))), int(W / 2 * (1 - e)):int(math.ceil(W / 2 * (1 + e)))] = 1
            im += (p - im) * (m * s_(np.float32(zz), 1.6, 2.4))[..., None]
        for i in range(25):  # em cada um, a mesma frase, tapada
            x, y = W / 2 + (i % 5 - 2) * 216 * zz, H / 2 + (i // 5 - 2) * 384 * zz
            for k, (l, o) in enumerate(((150, 0), (104, 1))):
                cv2.rectangle(im, (int(x - l / 2 * zz), int(y + (92 + 31 * o) * zz)), (int(x + l / 2 * zz), int(y + (92 + 31 * o + 23) * zz)), (.02, .02, .025), -1)
        return im, dict(luz=.97, contraste=1.35, vin=.75)
    if c == "aviso":
        im = np.zeros((H, W, 3), np.float32)
        fala(im, t, "b5", [(0, 2), (2, 3), (3, 4)], 845, (200, 200, 230), sombra=0)
        fala(im, t, "b5", [(4, 5)], 1180, (150,), sombra=0)
        return im, dict(vin=0, contraste=1.)
    if c == "ano":  # os números são janelas: ela está atrás deles
        x0 = CORTE["quem"] - .34
        im, _ = foto("frente", 778 + hx, 330 + hy, 1.9 + .30 * d + 1.2 * io(t, x0, .5), t, 1.2, cabeca=-2 + 4 * io(t, a, 1.6), vira=8 - 14 * io(t, a, 1.6), ref=(778, 330, 1.9), longe=.05)
        l = np.clip(im.mean(2) * 1.25 - .16, 0, 1)
        im = np.stack([.10 + .86 * l, .035 + .10 * l, .03 + .09 * l], -1) * (1 + .5 * math.exp(-d * 7))
        m1, b1 = glifo("20", 640, GORDA, 1.02, -.06, .5)
        m2, _ = glifo("27", 640, GORDA, 1.02, -.06, .5)
        jan = np.zeros((H, W, 3), np.float32)
        e = 5 * math.exp(-d * 5) * math.sin(t * 80)
        poe(jan, m1, W / 2 - m1.shape[1] / 2 + e, 862 - b1, (1, 1, 1))
        poe(jan, m2, W / 2 - m2.shape[1] / 2 - e, 1330 - b1, (1, 1, 1))
        z = 1.0 + 16 * io(t, x0, .62) ** 1.6
        px, py = 372, 1118  # entra pela haste cheia do 2
        jan = cv2.warpAffine(jan[..., 0], np.float32([[z, 0, px - px * z], [0, z, py - py * z]]), (W, H), flags=cv2.INTER_LINEAR)
        return im * jan[..., None], dict(sat=1., vin=.25, contraste=1.05, grao=.05)
    if c == "quem":  # pegadas que não levam a lugar nenhum
        q = clipe("pegadas", d * FPS)
        im = encaixa(q, q.shape[1] / 2 + hx * .6, q.shape[0] / 2 + hy * .6, W / q.shape[1] * 1.05)
        im = neve(neblina(im, t, .55, .80, 70, .75, .15), t, 1., 2.)
        fala(im, t, "b6", [(0, 2), (2, 4), (4, 6)], 640, (170, 170, 170), OSSO, sombra=.85)
        return im, dict(luz=.86, contraste=1.5, vin=.95)
    if c == "porque":
        q = clipe("arvore", d * FPS * .72)
        im = encaixa(q, q.shape[1] / 2 + hx * .6, q.shape[0] / 2 + hy * .6, W / q.shape[1] * (1.04 + .05 * d))
        im = neve(neblina(im, t, .5, .62, 60, .45, 1.), t, 1., 1.8)
        fala(im, t, "b6", [(6, 8), (8, 11)], 1190, (170, 170), OSSO, sombra=.85)
        return im, dict(luz=.94, contraste=1.5, vin=1.)
    if c == "sabemos":  # alguém vira a cabeça; a câmera vai ver o que ele viu
        q = clipe("laag", d * FPS * 1.15 + 10)
        k = io(t, P("b7", 1) + .15, 1.05)
        im = encaixa(q, 1600 + (330 - 1600) * k + hx, 540 + hy * .5, 1.80)
        im = neve(im, t, 1., 1.6)
        fala(im, t, "b7", [(0, 2), (2, 4), (4, 5)], 1110, (150, 170, 200), OSSO, sombra=.85)
        return im, dict(luz=.90, contraste=1.4, vin=1., sat=0)
    if c == "ninguem":
        some_, volta, vai = P("b7", 8) - .05, P("b7", 11) - .10, P("b7", 18) + .02
        z = .90 + .015 * d
        X, Y = 850 + hx * .4, 700 + hy * .4
        n0 = NEVOA[200:200 + H, 300:300 + W]
        ave = 1.
        if t >= some_ and t < volta + .3:  # o vento leva: some de cima para baixo, em farrapos
            k = io(t, some_, 1.15) * 1.7 - .2
            ave = 1 - s_(k - n0 * .55 - np.arange(H, dtype=np.float32)[:, None] / H * .55, 0, .10)
        gente = 1.
        if t >= vai:
            gente = 1 - io(t, vai + .35, .75)
        im, A = foto("costas", X, Y, z, t, 1.3, cabeca=-1 + 3.5 * io(t, vai, 1.8), ave=ave, gente=gente, fundo="costas-vazio", ref=(850, 700, .90), longe=.05)
        im = neve(neblina(im, t, .30, .80, 45, .45, .95), t, .8, 1.5 + 1.8 * io(t, some_, .4) * (1 - io(t, some_ + 1, .5)))
        if t >= volta - .25:
            im = ruido_ia(im, io(t, volta - .25, .28) if t < volta + .05 else 1 - io(t, volta + .10, max(.9, P("b7", 14) + .45 - volta)), n)
        if t >= vai:
            m = np.zeros((H, W), np.float32)
            gx, gy = W / 2 + (432 - X) * z, H / 2 + (1100 - Y) * z
            cv2.ellipse(m, (int(gx), int(gy)), (190, 420), 0, 0, 360, 1., -1)
            im = ruido_ia(im, math.sin(math.pi * min(1, max(0, (t - vai) / 1.35))) ** .7 * .95, n, cv2.GaussianBlur(m, (0, 0), 40))
        fala(im, t, "b7", [(5, 8), (8, 9), (9, 11)], 620, (170, 200, 170), OSSO, some=volta - .30, sombra=.75, recorte=A * .92)
        fala(im, t, "b7", [(11, 13), (13, 15)], 1215, (150, 150), OSSO, some=P("b7", 15) - .28, sombra=.9)
        fala(im, t, "b7", [(15, 18), (18, 22)], 1225, (140, 140), OSSO, sombra=.9)
        return im, dict(luz=.97, contraste=1.5, vin=.85, sat=.25)
    if c == "dava":  # o mesmo plano do começo, o texto no mesmo lugar
        olho, gig, z = 1., .075, 1.02 + .02 * d
        if t >= PISCA1 - .16:
            olho = min(1, abs(t - PISCA1) / .16) if t < PISCA1 + .16 else 1.
        if t >= PISCA1:  # abriu: a neblina está mais fina
            gig, z = .16 + .10 * io(t, PISCA1, 1.2), 1.10
        if t >= PISCA2 - .14:
            olho = min(1, abs(t - PISCA2) / .16)
        if t >= PISCA2:
            z, gig = 1.22 + .10 * expo(t, PISCA2, 1.6), .97
        e = .30 * io(t, PISCA2, .1)
        im = aberto(t, z, (430, 560), gig, t=t, pisca=math.sin(math.pi * min(1, max(0, (t - SURGE - .62) / .30))), escurece=e)
        im = neve(im, t, .55, .8, .5)
        fala(im, t, "b8", [(0, 2), (2, 4), (4, 5)], 585, (150, 160, 190), TINTA, some=AGORA - .42, sombra=0)
        fala(im, t, "b8", [(5, 6)], 585, (210,), TINTA, some=PISCA1 - .22, sombra=0)
        fala(im, t, "b8", [(6, 8)], 1268, (150,), TINTA, some=PISCA2 - .24, sombra=0)
        return palpebra(im, olho), dict(luz=1. - .1 * e, contraste=1.10 + 1.6 * e, vin=.36 + 2.2 * e, agita=0 if t < PISCA2 else 1)
    if c == "talvez":  # cara a cara com ela
        z = 1.75 + .16 * d
        im, _ = foto("branco", 760 + hx * .7, 330 + hy * .7, z, t, 1.3, cabeca=3 - 7 * io(t, a + .2, 2.2), vira=-10 + 18 * io(t, a + .2, 2.), ref=(760, 330, 1.75), pisca=math.sin(math.pi * min(1, max(0, (t - P("b9", 4)) / .26))), longe=.16)
        im = neve(neblina(im, t, .55, .55, 50, .35, .85), t, .9, 1.4)
        fala(im, t, "b9", [(0, 2), (2, 4), (4, 7)], 1130, (170, 170, 170), OSSO, sombra=.9, cores={1: VERM})
        return im, dict(luz=.93, contraste=1.6, vin=1.05, rubro=True)
    if c == "real":  # para dentro do olho, até o preto
        k = io(t, a, CORTE["fim"] - a + .02)
        z = 3.2 * (60 / 3.2) ** (k ** 1.25)
        x, y = 777 + (828.6 - 777) * io(t, a, 1.1), 250 + (138 - 250) * io(t, a, 1.1)
        im, _ = foto("branco", x + hx * .4 * 3 / z, y + hy * .4 * 3 / z, z, t, .5, cabeca=0, vira=0, ref=(777, 250, 3.2), longe=.05)
        im *= 1 - s_(np.float32(z), 26, 50)
        fala(im, t, "b9", [(7, 10), (10, 13), (13, 14), (14, 16)], 860, (150, 160, 170, 190), OSSO, some=CORTE["fim"] - .24, sombra=.9)
        return im, dict(luz=.95, contraste=1.55, vin=.95)
    # fim: o olho se abre no plano do começo
    im = ampla_de_volta(t - TOTAL, t)
    fala(im, t, "b10", [(0, 4), (4, 6), (6, 8)], 582, (110, 180, 150), TINTA, some=FALOU + .45, sombra=0)
    return palpebra(im, io(t, a + .04, .55)), dict(luz=1.0, contraste=1.10, vin=.36, agita=0)


def quadro(n):
    cv2.setNumThreads(1)
    im, g = cena(n / FPS, n)
    return (np.clip(pelicula(im, n, **g), 0, 1) * 255 + .5).astype(np.uint8)


def bruto(n):
    return quadro(n).tobytes()


# ---------- som ----------
def som(arq):
    """Só a voz no começo e no fim: é ali que o laço emenda. A música entra na primeira nota dela depois da primeira frase, cala antes
    do "until" e do "now", e volta nos dois sustos. As pausas são as da voz; ela só entra e sai no silêncio."""
    n = round(TOTAL * SR)
    m = le(AQUI / "musica.webm")
    filtra = lambda x, f, tipo: sosfiltfilt(butter(2, f, tipo, fs=SR, output="sos"), x, axis=0)
    # a música é quase toda grave, que celular não toca: o peso desce um pouco e o que se ouve no celular sobe
    fundo, corpo = filtra(m, 120, "lp"), filtra(m, 250, "lp")
    m = fundo * .75 + (corpo - fundo) + (m - corpo) * 2
    trilha, antes = np.zeros((n, 2)), .012  # entra um fio antes, para não comer o ataque

    def toca(ini, de, fim_, some=.08, vol=1.):
        a, k = int((de - antes) * SR), int((ini - antes) * SR)
        x = m[a:a + int((fim_ - ini + antes) * SR)] * vol
        x[:240] *= np.linspace(0, 1, 240)[:, None]
        k1 = int(some * SR)
        x[-k1:] *= np.linspace(1, 0, k1)[:, None] ** 1.5
        trilha[k:k + len(x)] += x

    toca(T0, NOTA, FIM("b5", 3) + .16, .25)
    # a introdução é bem mais baixa que o resto da faixa: sobe 5 dB e devolve aos poucos, antes da batida
    trilha *= 10 ** (.25 * (1 - s_(np.arange(n) / SR, T0 + 6, CORTE["titulo"])))[:, None]
    toca(ANO, BATE + 4 * COMP, FIM("b8", 4) + .32, .25)
    toca(SURGE, BATE + 20 * COMP, CORTE["fim"] + .06, .14)
    toca(FALOU + .10, BATE + 28 * COMP, TOTAL - SILENCIO, 1.1, .8)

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
    sub, ar = filtra(trilha, 85, "lp"), filtra(trilha, 5000, "hp")
    trilha = (trilha - sub - ar) * (1 - .70 * env) + (sub + ar) * (1 - .45 * env)  # a faixa da fala abre espaço; o peso continua
    s = np.zeros((n, 2))

    def baque(t, f0=78, f1=34, d=1.1, vol=.5):
        k = np.arange(int(d * SR)) / SR
        x = np.sin(2 * np.pi * np.cumsum(f1 + (f0 - f1) * np.exp(-k * 9)) / SR) * np.exp(-k * 4) * np.minimum(k * 300, 1) * np.minimum(1, (d - k) * 20) * vol
        s[int(t * SR):int(t * SR) + len(x)] += x[:, None]

    for t, v in ((ANO, .45), (SURGE, .7)):
        baque(t, vol=v)
    for t in (PISCA1, PISCA2):  # o olho fecha
        baque(t - .05, 105, 44, .5, .30)
    s = np.tanh(s * 1.15) / np.tanh(1.15) + trilha + voz[:, None]
    s[-144:] *= np.linspace(1, 0, 144)[:, None]  # 3 ms: o AAC estala se o arquivo acaba fora do zero
    s[:144] *= np.linspace(0, 1, 144)[:, None]
    wav.write(arq, SR, (np.clip(s / abs(s).max() * .97, -1, 1) * 32767).astype(np.int16))


def junta(arq, imagem):
    """Volume final: um ganho só até -14 LUFS (normalizador automático faria a música "respirar")."""
    med = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(arq), "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
    ganho = -14 - float(re.findall(r"I:\s+(-?[\d.]+) LUFS", med)[-1])
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(imagem), "-i", str(arq), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-movflags", "+faststart",
                    "-af", f"volume={ganho:.2f}dB,alimiter=limit=0.8:level=false:latency=true", "-ar", "48000", "-c:a", "aac", "-b:a", "256k", "-t", f"{TOTAL:.3f}", str(SAIDA)], check=True)


def main():
    os.chdir(AQUI)  # o OpenCV só abre os clipes por caminho sem acento
    arq, imagem = AQUI / "som.wav", AQUI / "imagem.mp4"
    som(arq)
    if "som" not in sys.argv:  # "py video.py som" refaz só o som, em segundos
        ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                               "-c:v", "libx264", "-crf", "23", "-preset", "fast", "-pix_fmt", "yuv420p", str(imagem)], stdin=subprocess.PIPE)
        with Pool(6) as p:
            for q in p.imap(bruto, range(round(TOTAL * FPS)), chunksize=12):
                ff.stdin.write(q)
        ff.stdin.close()
        assert ff.wait() == 0, "ffmpeg falhou"
    junta(arq, imagem)
    print("pronto", SAIDA.name, TOTAL, "s; música em", round(T0, 2), "; cenas em", {k: round(a, 1) for k, a in CORTE.items()})


if __name__ == "__main__":
    main()
