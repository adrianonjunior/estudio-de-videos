"""O monstro em dois estados, gravura (nosso estilo) e real, presos ao mesmo esqueleto: dá para trocar um pelo outro no
meio do movimento. As imagens de monstro/ saem de `uv run foto.py`; as coordenadas são as da imagem original (635 x 1024)."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from cenas import H, W

PASTA = Path(__file__).resolve().parent / "monstro"
G = 4  # pontos do arquivo por ponto da imagem original
OLHO_E, OLHO_D = (323., 147.), (348., 141.)
# camada -> [(articulação, centro, começo e fim da transição na vertical)]; None = a camada inteira gira junto
OSSOS = {"braco_e": [("ombro_e", (258, 262), None), ("cotov_e", (203, 382), (362, 402)), ("pulso_e", (192, 455), (442, 470))],
         "braco_d": [("ombro_d", (440, 268), None), ("cotov_d", (472, 372), (350, 395)), ("pulso_d", (516, 488), (476, 504))],
         "corpo": [("cabeca", (342, 250), (272, 222))]}


def _s(x, a, b):
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


@lru_cache(None)
def arte(nome, nivel):
    """nivel = pontos por ponto original: 4 para perto, 2 para longe (reduzido antes, para a linha não cintilar)."""
    x = cv2.imdecode(np.fromfile(PASTA / f"{nome}.png", np.uint8), cv2.IMREAD_UNCHANGED)
    x = x[..., ::-1].copy() if x.ndim == 3 else x
    return x if nivel == G else cv2.resize(x, None, fx=nivel / G, fy=nivel / G, interpolation=cv2.INTER_AREA)


def ossos(u, v, camada, pose, t):
    """Ponto da pose -> ponto da imagem parada. pose = {articulação: graus}; t move véu, saia e respiração."""
    b = v
    for _ in range(4):  # o peso é medido no ponto parado, que é o que se procura: aproxima em quatro voltas
        x, y = u, v + 1.8 * np.sin(t * 1.5) * (_s(b, 420, 260) if camada == "corpo" else .4)
        for nome, (px, py), faixa in OSSOS[camada]:
            th = np.radians(-pose.get(nome, 0)) * (_s(b, *faixa) if faixa else 1)
            c, s, dx, dy = np.cos(th), np.sin(th), x - px, y - py
            x, y = px + c * dx - s * dy, py + s * dx + c * dy
        if camada == "corpo":
            x = x + 3.2 * np.sin(t * 1.7 + b * .022) * _s(b, 420, 570) + 1.6 * np.sin(t * 2.1 + b * .04) * _s(b, 165, 240) * (1 - _s(b, 250, 275))
        b = y
    return np.float32(x), np.float32(y)


@lru_cache(None)
def _quadra():
    x, y = np.meshgrid(np.arange(0, W + 8, 8, np.float32), np.arange(0, H + 8, 8, np.float32))
    return x, y


def _tela(vista):
    cx, cy, z = vista
    x, y = _quadra()
    return cx + (x - W / 2) / z, cy + (y - H / 2) / z


def _amostra(nome, a, b, z, borda=cv2.BORDER_CONSTANT):
    n = 4 if z > 3 else 2 if z > 1.1 else 1
    X, Y = (cv2.resize(q, (W + 8, H + 8), interpolation=cv2.INTER_LINEAR)[4:H + 4, 4:W + 4] * n for q in (a, b))
    return cv2.remap(arte(nome, n), X, Y, cv2.INTER_LINEAR, borderMode=borda)


def figura(nome, vista, pose, t, camadas=tuple(OSSOS)):
    """(imagem, recorte de 0 a 1) do monstro na tela; nome = "gravura" ou "foto". vista = (x, y no centro da tela, zoom)."""
    im = al = 0
    for camada in camadas:  # braços atrás, capa na frente
        a, b = ossos(*_tela(vista), camada, pose, t)
        m = _amostra(camada, a, b, vista[2]).astype(np.float32) / 255
        x = _amostra(nome, a, b, vista[2]).astype(np.float32)
        q = m[..., None] if x.ndim == 3 else m
        im, al = im * (1 - q) + x * q, al + m - al * m
    return im, al


@lru_cache(None)
def _nevoa():
    r = np.random.default_rng(8)
    x = sum(cv2.resize(r.random((6 * 2 ** k, 12 * 2 ** k)).astype(np.float32), (2400, 700), interpolation=cv2.INTER_CUBIC) / 1.7 ** k for k in range(5))
    x = (x - x.min()) / (x.max() - x.min())
    return np.hstack([x, x[:, ::-1]])


def na_tela(vista, u, v):
    return W / 2 + (u - vista[0]) * vista[2], H / 2 + (v - vista[1]) * vista[2]


def mao(vista, pose):
    """Onde está, na tela, a mão que agarra."""
    x, y = 196., 505.
    for nome, (px, py), _ in OSSOS["braco_e"][::-1]:
        c, s, dx, dy = np.cos(np.radians(pose[nome])), np.sin(np.radians(pose[nome])), x - px, y - py
        x, y = px + c * dx - s * dy, py + s * dx + c * dy
    return np.array(na_tela(vista, x, y))


def olhos(vista, pose, forca):
    """Só a luz dos dois olhos dele, para somar à imagem."""
    if forca <= 0:
        return 0
    z, th = vista[2], np.radians(pose.get("cabeca", 0))
    x, y, im = np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)[:, None], 0
    for (ex, ey), q in ((OLHO_E, 1.), (OLHO_D, .8)):
        dx, dy = ex - 342, ey - 250
        X, Y = na_tela(vista, 342 + np.cos(th) * dx - np.sin(th) * dy, 250 + np.sin(th) * dx + np.cos(th) * dy)
        d = (x - X) ** 2 + (y - Y) ** 2
        im = im + (np.exp(-d / (2 * (1.1 * z) ** 2)) * 255 + np.exp(-d / (2 * (5 * z) ** 2)) * 70)[..., None] * np.float32([1, .62, .12]) * forca * q
    return im


def real(vista, pose, t, luz=1., raio=0., brilho_olhos=0., meio=None, frente=None):
    """O mesmo monstro de verdade, RGB 0..255. raio = clarão no céu; meio(im) pinta atrás dele; frente(im), na frente."""
    cx, cy, z = vista
    zf = 1.95 * (z / 1.95) ** .45  # o fundo cresce menos que ele: parece vir na nossa direção
    a, b = _tela((335 + (cx - 335) * .6, 330 + (cy - 330) * .45, zf))
    a = np.abs(a + 40) - 40  # além da borda da foto, ela espelhada
    a = np.where(a > 625, 1250 - a, a)
    f = _amostra("fundo", a.astype(np.float32), b.astype(np.float32), zf, cv2.BORDER_REFLECT).astype(np.float32)
    x, y = np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)[:, None]
    ceu = 1 - _s(y, H * .15, H * .75)
    lado = _s(np.abs(_tela(vista)[0][0] - 335), 120, 250)  # a parte espelhada da foto some no escuro
    f = f * (1 - .96 * cv2.resize(lado[None], (W + 8, 1))[:, 4:W + 4])[..., None]
    f = f * (1.0 + 1.6 * raio * ceu)[..., None] + np.float32([70, 85, 110]) * (raio * .5 * ceu)[..., None]
    nev = lambda vel, dy: np.roll(_nevoa(), int(t * vel), 1)[dy:dy + 540, :W].repeat(2, 0)
    n = nev(42, 40)[..., None] * _s(y, 380, 900)[..., None]
    f = f * (1 - .55 * n) + np.float32([46, 58, 74]) * n * .9
    if meio:
        f = meio(f)
    m, al = figura("foto", vista, pose, t)
    im = f * (1 - al[..., None]) + m * luz
    im = im + olhos(vista, pose, brilho_olhos)
    if frente:
        im = frente(im)
        m, al = figura("foto", vista, pose, t, ("braco_e",))  # o antebraço passa na frente da vítima
        al = (al * _s(_tela(vista)[1][:, 0].repeat(8)[4:H + 4], 384, 404)[:, None])[..., None]
        im = im * (1 - al) + m * luz * al
    n = nev(95, 150)[..., None] * _s(y, 620, 1060)[..., None]
    im = im * (1 - .5 * n) + np.float32([30, 38, 50]) * n
    v = 1 - .75 * _s(np.hypot((x - W / 2) / W, (y - H / 2) / H * .8), .28, .62)
    return im * v[..., None]


def pelicula(im, n):
    """Grão fino e leve curva de contraste, para a foto não parecer colada no vídeo."""
    r = np.random.default_rng(n)
    g = cv2.GaussianBlur(r.standard_normal((H, W), np.float32), (0, 0), .8) * 9
    x = np.clip(im / 255, 0, 1.6)
    x = x * 1.45 / (1 + .42 * x)
    return np.clip(x * 255 + g[..., None] * (.35 + .65 * np.minimum(1, x.max(2, keepdims=True) * 3)), 0, 255)
