"""Desenho das cenas da Floresta Escura. Cada função recebe o tempo local e devolve uma imagem PIL."""
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

EM_PE = os.environ.get("FORMATO") == "reels"
W, H = (1080, 1920) if EM_PE else (1920, 1080)
MEIO_Y, VAO = (848, (540, 330)) if EM_PE else (540, (800, 250))  # centro da área livre e a faixa das letras em volta dele
# valores antes do limiar da textura, que satura as cores
PRETO, OSSO, AMARELO, VERM = (0, 0, 0), (255, 250, 245), (255, 138, 0), (232, 30, 22)
SERIF, ITAL, SANS = "georgiab.ttf", "georgiaz.ttf", "ariblk.ttf"
OLHOS = [(1000, 420, 1.0), (345, 560, .8), (1415, 335, .75), (1800, 520, .7), (565, 300, .5), (1210, 640, .6), (755, 655, .55), (120, 300, .6), (1615, 690, .6), (990, 700, .45)]


def expo(t, a=0., d=.8):
    """Chega rápido e freia muito: a curva de quase todo movimento da referência."""
    x = min(max((t - a) / d, 0), 1)
    return (1 - 2 ** (-10 * x)) / (1 - 2 ** -10)


def io(t, a=0., d=1.):
    x = min(max((t - a) / d, 0), 1)
    return x * x * x * (x * (6 * x - 15) + 10)


def tela(cor=PRETO):
    im = Image.new("RGB", (W, H), cor)
    d = ImageDraw.Draw(im)
    d.fila = []
    return im, d


def txt(d, xy, s, fonte=SERIF, tam=200, cor=OSSO, anc="mm"):
    d.text(xy, s, font=ImageFont.truetype(fonte, int(tam)), fill=cor, anchor=anc)


def olho(d, x, y, s, aberto, cor=OSSO, olhar=0, pupila=PRETO):
    """Par de olhos no escuro; aberto vai de 0 a 1."""
    if aberto < .08:
        return
    for k in (-1, 1):
        rx, ry = 34 * s, 25 * s * aberto
        cx = x + k * 52 * s
        d.ellipse([cx - rx, y - ry, cx + rx, y + ry], fill=cor)
        if aberto > .5:
            d.ellipse([cx - 9 * s + olhar * 14 * s, y - min(ry * .85, 19 * s), cx + 9 * s + olhar * 14 * s, y + min(ry * .85, 19 * s)], fill=pupila)


def pessoa(d, x, y, s, cor=OSSO, passo=0.):
    """Gente de casaco e capuz, de perfil para a direita; y é o chão. passo = fase da caminhada (0 = parada)."""
    def membro(px, py, a1, c1, a2, c2, larg):
        jx, jy = px + math.sin(a1) * c1 * s, py + math.cos(a1) * c1 * s
        fx, fy = jx + math.sin(a2) * c2 * s, jy + math.cos(a2) * c2 * s
        d.line([(px, py), (jx, jy), (fx, fy)], fill=cor, width=int(larg * s), joint="curve")
        return fx, fy

    def perna(f):
        coxa = .52 * math.sin(f) if passo else .10 * math.cos(f)
        return coxa, coxa - (.95 * max(0, math.cos(f)) if passo else 0)  # o joelho dobra quando a perna vem para a frente

    fases = (passo, passo + math.pi)
    apoio = max(40 * math.cos(a) + 38 * math.cos(b) for a, b in map(perna, fases))
    q = y - apoio * s  # quadril sobe e desce com o passo
    for f in fases:
        a, b = perna(f)
        fx, fy = membro(x, q, a, 40, b, 38, 13)
        d.line([(fx - 3 * s, fy), (fx + 13 * s, fy - 1 * s)], fill=cor, width=int(8 * s))
    d.polygon([(x - 13 * s, q - 62 * s), (x + 13 * s, q - 62 * s), (x + 17 * s, q + 12 * s), (x - 23 * s, q + 12 * s)], fill=cor)
    for f in fases:
        a = -.55 * math.sin(f) if passo else .06
        membro(x + 1 * s, q - 54 * s, a, 30, a + (.45 if passo else .1), 26, 9)
    d.ellipse([x - 10 * s, q - 95 * s, x + 17 * s, q - 65 * s], fill=cor)
    d.polygon([(x - 15 * s, q - 58 * s), (x - 19 * s, q - 80 * s), (x - 3 * s, q - 97 * s), (x + 8 * s, q - 95 * s), (x + 10 * s, q - 58 * s)], fill=cor)


def ondas(d, x, y, t, vel=620, passo=150, n=6, cor=OSSO, esp=13, rmin=25):
    for k in range(n):
        r = vel * t - k * passo
        if r > rmin:
            d.arc([x - r, y - r, x + r, y + r], 0, 360, fill=cor, width=max(6, int(esp * (1 - r / 2600))))


def antena(d, x, y, s, ang, cor=OSSO):
    """Prato parabólico apontando para `ang` graus (0 = direita, -90 = cima)."""
    a = math.radians(ang)
    ux, uy, vx, vy = math.cos(a), math.sin(a), -math.sin(a), math.cos(a)
    P = lambda u, v: (x + s * (u * ux + v * vx), y + s * (u * uy + v * vy))
    borda = [P(-.0 + .34 * (v / 1.0) ** 2 * 1.0, v) for v in np.linspace(-1, 1, 40)]
    d.polygon(borda, fill=cor)
    d.line([P(.34, -1), P(.95, 0), P(.34, 1)], fill=cor, width=int(s * .05))
    r = s * .075
    fx, fy = P(.95, 0)
    d.ellipse([fx - r, fy - r, fx + r, fy + r], fill=cor)
    d.polygon([(x - s * .10, y), (x + s * .10, y), (x + s * .42, y + s * 1.55), (x - s * .42, y + s * 1.55)], fill=cor)
    return fx, fy


_r = np.random.default_rng(5)
ESTRELAS = [(float(_r.uniform(20, W - 20)), float(_r.uniform(20, H - 20)), float(_r.choice([5, 5, 6, 7, 9])), float(_r.uniform(0, 6.28))) for _ in range(150)]


def estrelas(d, t, quantas=1., cor=OSSO, vel=.02, vao=False):
    """Céu voando devagar do centro para fora."""
    for x, y, r, f in ESTRELAS[:int(150 * quantas)]:
        q = (f / 6.283 + t * vel) % 1
        a = math.atan2(y - H / 2, x - W / 2)
        R, k = 1150 * q ** .7, r * min(1, q * 6)
        X, Y = W / 2 + R * math.cos(a), H / 2 + R * math.sin(a)
        if not (vao and abs(X - W / 2) < VAO[0] and abs(Y - MEIO_Y) < VAO[1]):  # estrela colada na letra vira pontuação
            d.ellipse([X - k, Y - k, X + k, Y + k], fill=cor)


def palavra(d, t, s, x, y, tam, t0, de=(0, 700), dur=.8, cor=OSSO, fonte=SERIF, borda=None):
    """Palavra arremessada de fora da tela, freando até o lugar."""
    if t < t0:
        return
    k = 1 - expo(t, t0, dur)
    f, xy = ImageFont.truetype(fonte, int(tam)), (x + de[0] * k, y + de[1] * k)
    if borda is not None:
        d.text(xy, s, font=f, fill=borda, anchor="mm", stroke_width=48, stroke_fill=borda)
    d.fila.append(lambda: d.text(xy, s, font=f, fill=cor, anchor="mm", stroke_width=5 if cor == PRETO else 0, stroke_fill=cor))  # o limiar afina letra escura
    if borda is None:
        solta(d)


def solta(d):
    """Escreve as letras que esperavam: assim o contorno de uma palavra não come a vizinha."""
    while d.fila:
        d.fila.pop(0)()


def linha(d, t, itens, y, tam, tempos, de=(0, 620), dur=.7, cor=OSSO, fonte=SERIF, borda=None, x=W / 2):
    """Palavras de uma linha centralizada, cada uma chegando no tempo em que é dita."""
    f = ImageFont.truetype(fonte, int(tam))
    larg = f.getlength(" ".join(itens))
    for k, (s, t0) in enumerate(zip(itens, tempos)):
        esq = x - larg / 2 + f.getlength(" ".join(itens[:k]) + (" " if k else ""))
        palavra(d, t, s, esq + f.getlength(s) / 2, y, tam, t0, de, dur, cor, fonte, borda)


def astro(d, x, y, r, t, cor=OSSO, raios=14, longo=.55, porta=math.pi):
    """Estrela de disco com raios; de perto, os raios viram cílios."""
    for k in range(raios):
        a = 2 * math.pi * k / raios + .12 * math.sin(t * 1.3)
        if abs(math.remainder(a - porta, 2 * math.pi)) < .3 and r > 90:
            continue  # passagem para quem chega
        c = r * (1.28 + longo * (.75 + .25 * math.sin(t * 9 + k * 2.4)))
        e = .055
        d.polygon([(x + r * 1.13 * math.cos(a - e), y + r * 1.13 * math.sin(a - e)), (x + r * 1.13 * math.cos(a + e), y + r * 1.13 * math.sin(a + e)), (x + c * math.cos(a), y + c * math.sin(a))], fill=cor)
    d.ellipse([x - r, y - r, x + r, y + r], fill=cor)


def carta(d, x, y, s, ang=0., cor=OSSO, risco=PRETO, lacre=None):
    """Envelope visto por trás: corpo, dobras e lacre. s = altura."""
    c, n = math.cos(ang), math.sin(ang)
    T = lambda u, v: (x + (u * c - v * n) * s, y + (u * n + v * c) * s)
    d.polygon([T(-.75, -.5), T(.75, -.5), T(.75, .5), T(-.75, .5)], fill=cor)
    g = max(3, int(s * .05))
    d.line([T(-.75, -.5), T(0, .1), T(.75, -.5)], fill=risco, width=g, joint="curve")
    d.line([T(-.75, .5), T(-.2, -.06)], fill=risco, width=g)
    d.line([T(.75, .5), T(.2, -.06)], fill=risco, width=g)
    if lacre:
        (u, v), r = T(0, .1), s * .13
        d.ellipse([u - r, v - r, u + r, v + r], fill=lacre)


def passando(d, t, vel=260, cor=OSSO):
    """Estrelas correndo para trás: quem viaja é a carta."""
    for x, y, r, _ in ESTRELAS:
        v = vel * (.25 + (r - 4) / 5)  # as de perto correm mais
        if EM_PE:  # em pé, a carta sobe
            Y = (y + v * t) % (H + 200) - 100
            d.rounded_rectangle([x - r, Y - 2 * r - v * .05, x + r, Y], r, fill=cor)
            continue
        X = (x - v * t) % (W + 200) - 100
        d.rounded_rectangle([X, y - r, X + 2 * r + v * .05, y + r], r, fill=cor)
