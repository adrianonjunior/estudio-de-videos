"""A mata: bétulas de tronco claro com marcas de casca, galhos, raízes, folhagem, chão e três planos de profundidade."""
import math

import numpy as np

from cenas import EM_PE, H, W

CHAO, TETO = (1214, 221) if EM_PE else (985, 0)  # em pé, a mata é usada com zoom 1.3
FRENTE = -1  # índice, preenchido abaixo, da árvore usada nas aproximações


def _galho(r, x, y, ang, comp, larg, nivel, segs):
    """Galho recursivo em segmentos (x0, y0, x1, y1, largura); ângulo 0 = para cima."""
    for _ in range(3):
        ang += r.normal(0, .13)
        x1, y1 = x + math.sin(ang) * comp / 3, y - math.cos(ang) * comp / 3
        segs.append((x, y, x1, y1, larg))
        x, y, larg = x1, y1, larg * .8
        if nivel and r.random() < .8:
            _galho(r, x, y, ang + r.choice([-1, 1]) * r.uniform(.45, .9), comp * r.uniform(.45, .65), larg * .75, nivel - 1, segs)


def _arvore(semente, x, w, prof):
    """prof: 0 = longe, 1 = perto. Coordenadas locais: (0, 0) no pé, y para cima negativo."""
    r = np.random.default_rng(semente)
    ys = np.linspace(0, -1120, 23)
    eixo = np.cumsum(r.normal(0, w * .045 + 1.2, 23))
    eixo -= eixo[0]
    meia = w / 2 * (1 - .42 * np.linspace(0, 1, 23)) * (1 + r.normal(0, .035, 23))
    meia[0] *= 1.75  # raiz
    meia[1] *= 1.18
    marcas, segs = [], []
    n = int(6 + 13 * prof)
    for k in range(n):  # riscos horizontais e nós em forma de olho
        q = r.uniform(.04, .97)
        lado, comp = r.choice([-1, 1]), r.uniform(.3, .85)
        marcas.append((q, lado, comp, r.uniform(.09, .2), bool(r.random() < .16)))
    for _ in range(int(r.integers(4, 7))):
        q = r.uniform(.40, .97)
        i = int(q * 22)
        lado = r.choice([-1, 1])
        _galho(r, eixo[i] + lado * meia[i] * .6, ys[i], lado * r.uniform(.5, 1.05), r.uniform(150, 330) * (.6 + .5 * prof), max(7, w * .17), 2, segs)
    return dict(x=x, w=w, prof=prof, ys=ys, eixo=eixo, meia=meia, marcas=marcas, segs=segs)


def _plano(semente, xs, ws, prof):
    return [_arvore(semente + k, x, w, prof) for k, (x, w) in enumerate(zip(xs, ws))]


_r = np.random.default_rng(12)
LONGE = _plano(100, np.cumsum(_r.choice([70, 120, 190, 310], 22, p=[.3, .25, .25, .2])) - 900., _r.choice([14, 20, 32], 22), .0)  # vãos e grossuras desiguais: senão vira grade
MEIO = _plano(300, [-980, -690, -390, -60, 235, 760, 1105, 1560, 1905, 2230], [44, 34, 50, 38, 46, 34, 42, 38, 50, 36], .42)
PERTO = _plano(500, [-1400, -620, 130, 965, 1800] if EM_PE else [-1250, -560, 90, 1800, 2520], [118, 96, 112, 126, 104], 1.)
TODAS = LONGE + MEIO + PERTO
FRENTE = TODAS.index(PERTO[3])
RELVA = [(float(_r.uniform(-900, 2900)), float(_r.uniform(16, 62)), float(_r.normal(0, .3)), float(_r.uniform(-10, 60))) for _ in range(330)]
FOLHAS = [(float(_r.uniform(-900, 2900)), float(min(abs(_r.normal(0, 90)), 190)), float(_r.uniform(9, 26)), float(_r.uniform(0, 3.14)), float(_r.choice([.18, .55, 1.0]))) for _ in range(620)]

# em pé, o chão é papel recortado: camadas cheias com a borda de capim, mais escuras perto da câmera
CAPIM = []
if EM_PE:
    _c = np.random.default_rng(21)
    for _y, _t in ((26, 26), (112, 40), (215, 54), (345, 70)):  # altura da borda a partir do horizonte, tamanho do capim
        _x, _fila = -1300., []
        while _x < 2700:
            _larg = float(_t * _c.uniform(.22, .42))
            _fila.append((_x, _larg, float(_t * (_c.uniform(1.1, 1.7) if _c.random() < .12 else _c.uniform(.25, .9))), float(_c.normal(0, .28))))
            _x += _larg * float(_c.uniform(.8, 1.3))
        CAPIM.append((_y, _fila))


def _mistura(a, b, k):
    return tuple(int(u + (v - u) * k) for u, v in zip(a, b))


def anda(desl, prof):
    return desl * (.16 + .75 * prof)


def chao_perto(d, desl, tinta, fundo, camadas, zoom=1.3):
    """O chão entre o horizonte e a câmera; a camada 1 já cobre o pé das árvores da frente."""
    tons = (.30, .20, .12, 0) if sum(tinta) > sum(fundo) else (.62, .78, .9, 1)
    for k in camadas:
        y0, fila = CAPIM[k]
        v = anda(desl, (.7, 1.05, 1.25, 1.5)[k])
        T = lambda X, Y: (W / 2 + (X - v - W / 2) * zoom, H / 2 + (Y - H / 2) * zoom)
        topo = lambda x: CHAO + y0 + 9 * math.sin(x * .0052 + k * 1.9) + 4 * math.sin(x * .017 + k)
        borda = [q for x, g, alt, inc in fila if -80 < T(x, 0)[0] < W + 80 for q in (T(x - g / 2, topo(x)), T(x + alt * inc, topo(x) - alt), T(x + g / 2, topo(x)))]
        d.polygon([(-90, H + 60)] + borda + [(W + 90, H + 60)], fill=_mistura(fundo, tinta, tons[k]))


def mata(d, desl=0., tinta=(255, 250, 245), fundo=(0, 0, 0), cresce=None, zoom=1., centro=None, planos=(0, 1, 2), chao=1., vento=0., entre=None):
    """tinta desenha, fundo recorta. cresce(k) de 0 a 1 = árvore k brotando do chão. zoom em volta de `centro` (x na tela).
    entre() desenha algo atrás das árvores da frente."""
    tons = (.20, .42, 1.) if max(fundo) < 60 else (.52, .70, 1.)  # o limiar da textura apaga cinza claro sobre fundo claro
    cx = W / 2 if centro is None else centro
    T = lambda X, Y: (W / 2 + (X - cx) * zoom, H / 2 + (Y - H / 2) * zoom)
    for plano, (arvores, tom) in enumerate(zip((LONGE, MEIO, PERTO), tons)):
        if plano == 2 and entre:
            entre()
        if plano not in planos:
            continue
        cor = _mistura(fundo, tinta, tom)
        pe = CHAO + (-26, 8, 125)[plano]
        for a in arvores:
            g = 1. if cresce is None else cresce(TODAS.index(a))
            X = a["x"] - anda(desl, a["prof"])
            if g <= .01 or not -420 < (W / 2 + (X - cx) * zoom) < W + 420:
                continue
            n = max(2, int(2 + 21 * g))
            esq = [T(X + e - m, pe + y * g) for e, m, y in zip(a["eixo"][:n], a["meia"], a["ys"])]
            dir_ = [T(X + e + m, pe + y * g) for e, m, y in zip(a["eixo"][:n], a["meia"], a["ys"])]
            for x0, y0, x1, y1, lg in a["segs"]:
                if g > .7:
                    k = min(1, (g - .7) / .3)
                    b0, b1 = (abs(x) * .028 * math.sin(vento + a["x"]) for x in (x0, x1))  # a ponta balança mais que a base
                    d.line([T(X + x0, pe + y0 + b0), T(X + x0 + (x1 - x0) * k, pe + y0 + (y1 - y0) * k + b1)], fill=cor, width=max(3, int(lg * zoom)))
            d.polygon(esq + dir_[::-1], fill=cor)
            if plano:
                for q, lado, comp, alt, no in a["marcas"]:
                    if q > g * .96:
                        continue
                    i = min(22, int(q * 22))
                    m, e = a["meia"][i], a["eixo"][i]
                    y = pe - 1120 * q * g
                    if no:  # nó da casca: parece um olho fechado
                        p0, p1 = T(X + e - m * .55, y - m * .30), T(X + e + m * .55, y + m * .30)
                        d.ellipse([*p0, *p1], fill=fundo)
                    else:
                        borda = X + e + lado * m * 1.05
                        ponta = borda - lado * m * 2 * comp
                        d.polygon([T(borda, y - m * alt), T(borda, y + m * alt), T(ponta, y + m * alt * .25)], fill=fundo)
        if plano < 2 and chao:  # cada plano tem o seu pedaço de chão, que esconde os pés do plano de trás
            xs = np.linspace(-60, W + 60, 34)
            base = CHAO + (8, 38)[plano]
            ond = [base + 13 * math.sin((x + anda(desl, (.0, .42)[plano])) * .006 + plano * 2) + 7 * math.sin((x + anda(desl, (.0, .42)[plano])) * .017) for x in xs]
            d.polygon([T(x, y) for x, y in zip(xs, ond)] + [T(W + 60, H + 200), T(-60, H + 200)], fill=_mistura(fundo, tinta, (tons[0] / 2, .0)[plano]))
            if plano and CAPIM:
                chao_perto(d, desl, tinta, fundo, (0,), zoom)
    if chao and 2 in planos and not EM_PE:
        for x, alt, inc, dy in RELVA:
            X = x - anda(desl, .7)
            if -40 < X < W + 40:
                d.line([T(X, CHAO + 40 + dy), T(X + alt * inc, CHAO + 40 + dy - alt)], fill=_mistura(fundo, tinta, tons[1] if dy < 15 else 1), width=max(5, int(6 * zoom)))
    if chao and CAPIM and 2 in planos:
        chao_perto(d, desl, tinta, fundo, (1, 2, 3), zoom)
    if 1 in planos and cresce is None:  # folhagem no alto
        for x, y, r, ang, tom in FOLHAS:
            X = x - anda(desl, .3 + .5 * tom)
            if -40 < X < W + 40:
                c, s = math.cos(ang + .25 * math.sin(vento + x)), math.sin(ang + .25 * math.sin(vento + x))
                p = [(r, 0), (0, r * .42), (-r, 0), (0, -r * .42)]
                d.polygon([T(X + u * c - v * s, y - 8 + TETO + u * s + v * c) for u, v in p], fill=_mistura(fundo, tinta, tons[0] + (1 - tons[0]) * tom ** 2))


_c = np.random.default_rng(77)
_ANG = [2 * math.pi * (k + _c.uniform(-.22, .22)) / 13 for k in range(13)]
_CEU = []
for _a in _ANG:
    _L, _seg = float(_c.uniform(34, 74)), []
    _d = float(_c.uniform(330, 470))
    for _q in range(5):
        _g = []
        _galho(_c, 0, 0, _c.choice([-1, 1]) * _c.uniform(.5, 1.1), _c.uniform(120, 230), 13, 1, _g)
        _seg += [(x0, _d + 40 + _q * 95 + y0, x1, _d + 40 + _q * 95 + y1, lg) for x0, y0, x1, y1, lg in _g]
    _CEU.append((_a, _d, _L, _seg, [(float(_c.uniform(_d + 70, 1300)), int(_c.choice([-1, 1])), float(_c.uniform(.4, .9))) for _ in range(9)]))
_FOLHAS_CEU = [(float(_c.uniform(0, 6.283)), float(300 + abs(_c.normal(0, 190))), float(_c.uniform(8, 24)), float(_c.uniform(0, 3.14)), float(_c.choice([.35, .6, 1.]))) for _ in range(420)]


def copa(d, tinta=(255, 250, 245), fundo=(0, 0, 0), recua=0., dy=0., gira=0.):
    """A mesma mata vista de baixo: os troncos sobem até a clareira. recua abre a clareira até sumir."""
    f = 1 + 3.2 * recua
    def T(a, x, y):  # x atravessa o tronco, y aponta para fora do centro
        return W / 2 + f * (math.sin(a) * y + math.cos(a) * x), H / 2 + dy + f * (-math.cos(a) * y + math.sin(a) * x)
    for a, dist, larg, segs, marcas in _CEU:
        a += gira
        for x0, y0, x1, y1, lg in segs:
            d.line([T(a, x0, y0), T(a, x1, y1)], fill=tinta, width=max(5, int(lg * .8)))
        d.polygon([T(a, -7, dist), T(a, 7, dist), T(a, larg, 1500), T(a, -larg, 1500)], fill=tinta)
        for y, lado, comp in marcas:
            m = 7 + (larg - 7) * (y - dist) / (1500 - dist)
            d.polygon([T(a, lado * m * 1.05, y - m * .22), T(a, lado * m * 1.05, y + m * .22), T(a, lado * m * (1 - 2 * comp), y)], fill=fundo)
    for a, R, r, g, tom in _FOLHAS_CEU:
        x, y = W / 2 + f * R * math.sin(a + gira), H / 2 + dy - f * R * math.cos(a + gira)
        c, s = math.cos(g + gira), math.sin(g + gira)
        d.polygon([(x + u * c - v * s, y + u * s + v * c) for u, v in ((r, 0), (0, r * .42), (-r, 0), (0, -r * .42))], fill=_mistura(fundo, tinta, tom))
