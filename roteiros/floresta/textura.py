"""Impresso antigo: borra, corta no limiar, suja a borda e balança o papel junto. Números medidos no reel de referência."""
import cv2
import numpy as np

from cenas import H, W

_r = np.random.default_rng(3)


def _ruido(sx, sy, ch=1):
    r = cv2.GaussianBlur(_r.standard_normal((H, W, ch)).astype(np.float32), (0, 0), sigmaX=sx, sigmaY=sy).reshape(H, W, ch)
    return (r - r.mean()) / r.std()


PINTAS = 115 * np.clip(_ruido(.75, .5) - 1.55, 0, None)
FINO, CROMA, MANCHA = _ruido(.9, .9), _ruido(18, 18), _ruido(14, 14, 3)


def imprimir(a, n, s=7., fino=None):
    """fino = desenho de traço fino (0 a 1) que não aguentaria o borrão grosso."""
    x = cv2.GaussianBlur(a / 255, (0, 0), s)
    if fino is not None:
        x = np.maximum(x, cv2.GaussianBlur(fino, (0, 0), 1.5))
    borda = np.clip(np.hypot(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1)) / 8 / (.4 / s), 0, 1)
    x += borda * (.055 * FINO + .024 * CROMA * np.float32([1, 0, -1]) + np.float32([.085, 0, .008]))
    y = np.clip((x - .09) / .51, 0, 1)
    lum = (y @ np.float32([.3, .59, .11]))[..., None]
    y = y * 255 + MANCHA * np.float32([9, 3, 1]) * ((lum > .02) & (y.min(2, keepdims=True) < .9)) - PINTAS * lum
    dx, dy = np.clip(np.random.default_rng(n).normal(0, 2, 2), -6, 6)  # o papel balança com a imagem
    y = cv2.warpAffine(y, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
    return np.clip(y, 0, 255).astype(np.uint8)
