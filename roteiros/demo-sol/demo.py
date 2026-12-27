"""Demo do estilo do reel dos cavalos, com desenho, voz e trilha próprios.  Rodar: uv run demo.py"""
import math
import subprocess
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import scipy.io.wavfile as wav
import scipy.signal as sig
from PIL import Image, ImageDraw, ImageFont

AQUI = Path(__file__).resolve().parent
SAIDA = AQUI.parents[1] / "saida" / "demo-estilo-sol.mp4"
W, H, FPS, SR, BPM = 1920, 1080, 16, 44100, 136  # 16 quadros/s: o "tremido" de animação antiga do original
PRETO, BRANCO, AZUL, AMARELO, VERDE, VERM, CIANO = (0, 0, 0), (255, 250, 250), (0, 0, 255), (255, 255, 0), (45, 205, 30), (255, 0, 0), (20, 255, 190)
SERIF, ITAL, SANS = "georgiab.ttf", "georgiaz.ttf", "ariblk.ttf"

FALAS = ["Você conhece a teoria do Sol atrasado?", "É a ideia de que você nunca viu o Sol.", "Eu sei.",
         "Toda vez que você olha pra ele, você vê o Sol de oito minutos atrás.", "Eu sei. Eu falei que eu sei.",
         "Não é o Sol de agora, porque: a luz demora pra chegar.", "Sol atrasado. Eu sei."]
vozes = [wav.read(AQUI / "voz" / f"f{i}.wav")[1] / 32768 for i in range(len(FALAS))]
INI, t = [], 0.35
for v in vozes:
    INI.append(t)
    t += len(v) / SR + 0.12
TOTAL = t + 2.6


def palavras(i):
    """Início estimado de cada palavra, proporcional ao tamanho dela."""
    ps, dur, t0, out = FALAS[i].split(), len(vozes[i]) / SR, INI[i], []
    soma = sum(len(p) + 1 for p in ps)
    for p in ps:
        out.append(t0)
        t0 += dur * (len(p) + 1) / soma
    return out


P = [palavras(i) for i in range(len(FALAS))]


def mola(t, t0, d=0.3):
    x = min(max((t - t0) / d, 0), 1)
    return 1 - (1 - x) ** 3


def texto(d, xy, s, fonte, tam, cor, anc="mm"):
    d.text(xy, s, font=ImageFont.truetype(fonte, int(tam)), fill=cor, anchor=anc)


def sol(d, x, y, r, t, cor=AMARELO):
    d.ellipse([x - r, y - r, x + r, y + r], fill=cor)
    for k in range(12):
        a = k * math.pi / 6 + t * 1.2
        r1, r2 = r * 1.22, r * (1.62 if k % 2 else 1.42)
        d.line([x + r1 * math.cos(a), y + r1 * math.sin(a), x + r2 * math.cos(a), y + r2 * math.sin(a)], fill=cor, width=max(4, int(r * .17)))


def circular(im, s, x, y, r, t, t0, passo):
    f = ImageFont.truetype(ITAL, 104)
    a = math.radians(-235) + t * .12
    for i, c in enumerate(s):
        larg = f.getlength(c) * 1.75
        a += larg / 2 / r
        if t >= t0 + i * passo:
            g = Image.new("L", (190, 190))
            ImageDraw.Draw(g).text((95, 95), c, font=f, fill=255, anchor="mm")
            g = g.rotate(-math.degrees(a) - 90, resample=Image.BICUBIC)
            im.paste(BRANCO, (int(x + r * math.cos(a) - 95), int(y + r * math.sin(a) - 95)), g)
        a += larg / 2 / r


PERFIL = np.array([(1250, 1090), (1245, 985), (1205, 945), (1110, 930), (1085, 890), (1095, 850), (1070, 825), (1092, 795), (1065, 765),
                   (1085, 725), (1015, 690), (1010, 660), (1075, 570), (1098, 500), (1088, 430), (1110, 310), (1190, 190), (1330, 115),
                   (1500, 100), (1680, 165), (1790, 300), (1815, 470), (1785, 620), (1770, 760), (1810, 900), (1900, 1000)], float)
_u = np.arange(len(PERFIL))
from scipy.interpolate import PchipInterpolator
PERFIL = [tuple(p) for p in PchipInterpolator(_u, PERFIL)(np.linspace(0, _u[-1], 300))]
rng = np.random.default_rng(8)
ESTRELAS = [(rng.integers(W), rng.integers(H), rng.integers(5, 9), rng.random() * 6) for _ in range(90)]


def cena(t):
    im = Image.new("RGB", (W, H), PRETO)
    d = ImageDraw.Draw(im)
    if t < P[0][3]:  # você conhece...
        for k, (s, x, y) in enumerate([("você", 640, 380), ("conhece", 1050, 560)]):
            if t >= P[0][k]:
                texto(d, (x, y + 60 * (1 - mola(t, P[0][k]))), s, SERIF, 230, BRANCO)
        for k in range(3):
            if t >= P[0][1] + .3 + k * .1:
                d.ellipse([1580 + k * 62, 610, 1612 + k * 62, 642], fill=BRANCO)
    elif t < INI[1]:  # teoria do SOL atrasado
        d.rectangle([W * (1 - mola(t, P[0][3], .2)), 0, W, H], fill=AZUL)
        texto(d, (W / 2, 200 - 300 * (1 - mola(t, P[0][3]))), "teoria do", ITAL, 215, BRANCO)
        if t >= P[0][5]:
            sol(d, W / 2, 535, 110 * mola(t, P[0][5]), t, BRANCO)
        if t >= P[0][6]:
            texto(d, (W / 2, 880 + 300 * (1 - mola(t, P[0][6]))), "atrasado", ITAL, 215, BRANCO)
            texto(d, (1500, 800), "©", "arialbd.ttf", 130, BRANCO)
    elif t < INI[2]:  # nunca viu o sol
        for x, y, r, f in ESTRELAS:
            if math.sin(t * 5 + f) > -.5:
                d.ellipse([x - r, y - r, x + r, y + r], fill=BRANCO)
        z = mola(t, INI[1], .5)
        sol(d, W / 2, H / 2, 135 * z, t)
        circular(im, "você nunca viu o sol", W / 2, H / 2, 400, t, P[1][5], .045)
    elif t < INI[3]:  # eu sei
        d.rectangle([0, 0, W, H], fill=(252, 248, 248))
        texto(d, (W / 2, H / 2), "eu sei", ITAL, 120, (25, 5, 5))
    elif t < INI[4]:  # perfil olhando o sol
        dx = 500 * (1 - mola(t, INI[3], .5))
        for k in range(6):
            r = 120 + ((k * 90 + (t - INI[3]) * 150) % 540)
            d.arc([1160 + dx - r, 520 - r, 1160 + dx + r, 520 + r], 100, 262, fill=BRANCO, width=max(7, int(15 - r / 60)))
        pts = [(x + dx, y) for x, y in PERFIL]
        d.polygon(pts + [(W + 600, H), (W + 600, 1100)], fill=PRETO)
        d.line(pts, fill=BRANCO, width=17, joint="curve")
        d.ellipse([1165 + dx, 455, 1275 + dx, 565], fill=BRANCO)
        d.ellipse([1200 + dx, 445, 1310 + dx, 555], fill=PRETO)
        fim = 1030 - 620 * mola(t, P[3][3], 1)
        for x in np.arange(1030 + dx - (t * 160 % 105), 380, -105):
            if fim < x < 1030:
                d.rounded_rectangle([x - 26, 500, x + 26, 526], 12, fill=BRANCO)
        if t < P[3][11]:
            sol(d, 250, 513, 85, t, BRANCO)
        else:
            for y, c in ((215, CIANO), (513, AZUL), (811, VERM)):
                sol(d, 250, y, 75, t, c)
        if t >= P[3][11]:
            texto(d, (690, 330), "8 min", SERIF, 190, AMARELO)
    elif t < INI[5]:
        d.rectangle([0, 0, W, H], fill=(252, 248, 248))
        texto(d, (1010, 480), "eu sei", ITAL, 120, (25, 5, 5))
        k = sum(t >= p for p in P[4][2:])
        texto(d, (440, 660), " ".join(["eu", "falei", "que", "eu", "sei"][:k]), ITAL, 96, (25, 5, 5), "lm")
    elif t < P[5][6]:
        d.rectangle([0, 0, W, H], fill=(252, 248, 248))
        texto(d, (W / 2, 340), "não é o sol de agora", SERIF, 150, (25, 5, 5))
        if t >= P[5][6] - .45:
            texto(d, (W / 2, 640), "porque :", SERIF, 150, (25, 5, 5))
    elif t < INI[6]:
        texto(d, (W / 2, 400), "A LUZ", SANS, 260, BRANCO)
        if t >= P[5][8]:
            texto(d, (W / 2, 710), "DEMORA", SANS, 260, BRANCO)
    else:  # campo com sóis em fila, um chegando depois do outro
        d.rectangle([0, 0, W, H], fill=(62, 40, 235))
        for k in range(8):
            x = -160 + (t - INI[6] - k * .42) * 420
            if x > -160:
                sol(d, x, 840 - abs(math.sin(t * 7 + k)) * 55, 58, t + k, AMARELO if k == 0 else BRANCO)
        d.rectangle([0, 935, W, H], fill=VERDE)
        texto(d, (W / 2, 390), "SOL ATRASADO.", "arialbd.ttf", 74, BRANCO)
        texto(d, (W / 2, 475), "EU SEI.", "arialbd.ttf", 74, BRANCO)
    return np.asarray(im, np.float32)


GRAO = [rng.random((H, W)) for _ in range(5)]
PAPEL = cv2.resize(cv2.GaussianBlur(rng.random((270, 480)).astype(np.float32), (0, 0), 2.2), (W, H))[..., None]
PAPEL = (PAPEL - PAPEL.mean()) / PAPEL.std()


def imprimir(a, n):
    """Tinta gorda e mole, halo quente, papel e pontinhos: a cara de impresso/VHS."""
    a = cv2.warpAffine(a, np.float32([[1, 0, (n * 7 % 3) - 1], [0, 1, (n * 5 % 3) - 1]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
    a = np.clip((cv2.GaussianBlur(a, (0, 0), 6) - 90) * 3.2 + 40, 0, 255)
    halo = cv2.GaussianBlur(a, (0, 0), 7)
    a = np.maximum(a, halo * np.float32([.80, .62, .60]))
    r, g, b = cv2.split(a)
    b = np.roll(b, -3, 1)
    a = cv2.merge([np.roll(r, 3, 1), g, b])
    a += PAPEL * 5 * (a.max(2, keepdims=True) > 40)
    g = GRAO[n % 5][..., None]
    a = np.where(g > .992, a * .55, a) + (g - .5) * 14 * (a.max(2, keepdims=True) > 25)
    return np.clip(a, 0, 255).astype(np.uint8)


def trilha():
    """Suspense original: baixo pulsante + arpejo em sol menor, 136 BPM."""
    n, passo = int(TOTAL * SR), 60 / BPM / 4
    m = np.zeros(n)
    hz = lambda k: 440 * 2 ** ((k - 69) / 12)
    acordes = [(31, 55, 58, 62), (31, 55, 58, 63), (27, 55, 58, 63), (30, 54, 57, 62)]
    for i in range(int(TOTAL / passo)):
        ac, a = acordes[i // 16 % 4], int(i * passo * SR)
        for nota, vol, dur in ((ac[0] + 12 * (i % 4 == 2), .30, .11), (ac[1 + [0, 1, 2, 1, 0, 2, 1, 2][i % 8]] + 12 * (i % 16 > 11), .11, .20)):
            tt = np.arange(int(dur * SR)) / SR
            s = sig.sawtooth(2 * np.pi * hz(nota) * tt) + sig.sawtooth(2 * np.pi * hz(nota) * 1.006 * tt)
            s *= np.exp(-tt * 14) * np.minimum(tt * 400, 1) * vol
            m[a:a + len(s)] += s[:n - a] if a + len(s) > n else s
    m = sig.sosfilt(sig.butter(2, 1900, fs=SR, output="sos"), m)
    eco = int(passo * 3 * SR)
    for _ in range(2):
        m[eco:] += .3 * m[:-eco]
    return m / abs(m).max()


def quadro(n):
    cv2.setNumThreads(1)
    return imprimir(cena(n / FPS), n).tobytes()


def main():
    voz = np.zeros(int(TOTAL * SR))
    for i, v in zip(INI, vozes):
        voz[int(i * SR):int(i * SR) + len(v)] += v / abs(v).max() * .8
    nivel = np.convolve(abs(voz[::100]), np.ones(100) / 100, "same").repeat(100)[:len(voz)]
    som = voz + trilha() * (.42 - .22 * np.clip(nivel * 8, 0, 1))  # a música abaixa quando há fala
    wav.write(AQUI / "som.wav", SR, (np.clip(som, -1, 1) * 32000).astype(np.int16))
    ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                           "-i", str(AQUI / "som.wav"), "-r", "24", "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p",
                           "-af", "loudnorm=I=-14:TP=-1", "-ar", "48000", "-c:a", "aac", "-b:a", "192k", "-shortest", str(SAIDA)], stdin=subprocess.PIPE)
    with Pool(6) as p:
        for q in p.imap(quadro, range(int(TOTAL * FPS)), chunksize=4):
            ff.stdin.write(q)
    ff.stdin.close()
    assert ff.wait() == 0, "ffmpeg falhou"
    print("cortes:", [round(x, 2) for x in INI], "total", round(TOTAL, 1), SAIDA)


if __name__ == "__main__":
    main()
