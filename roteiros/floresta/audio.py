"""Tratamento da voz e leitura da música, comum ao video.py e ao reels.py."""
import subprocess
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter, sosfiltfilt

AQUI, SR = Path(__file__).resolve().parent, 48000


def sem_chiado(v):
    """Os "s" desta voz vêm bem mais fortes que os de uma voz gravada: segura cada um a 9 dB abaixo das vogais
    da própria fala (a medida do narrador do reel). A vogal passa intocada."""
    ag = sosfiltfilt(butter(4, 4500, "hp", fs=SR, output="sos"), v)
    env = lambda x: 10 * np.log10(np.convolve(x ** 2, np.ones(480) / 480, "same") + 1e-9)
    return v - ag * (1 - 10 ** (-np.clip(env(ag) - np.percentile(env(v - ag), 90) + 9, 0, 12) / 20))


def volume(v):
    """Volume da fala como o ouvido sente (curva da norma BS.1770), sem contar as pausas. Em dB."""
    k = lfilter([1.53512485958697, -2.69169618940638, 1.19839281085285], [1, -1.69065929318241, 0.73248077421585], v)
    k = lfilter([1, -2, 1], [1, -1.99004745483398, 0.99007225036621], k)
    q = (k[:len(k) // 480 * 480].reshape(-1, 480) ** 2).mean(1)
    return 10 * np.log10(q[q > q.max() * .01].mean())


_t = np.arange(SR // 5) / SR
_g, _a = np.sin(2 * np.pi * 200 * _t), np.sin(2 * np.pi * 7000 * _t)
_x = sem_chiado(np.r_[_g, _g, _a])  # vogal, vogal, "s" do mesmo tamanho: o "s" tem de sair 9 dB abaixo
assert abs(_x[:2 * len(_g) - 2000] - np.r_[_g, _g][:-2000]).max() < .01 and abs(abs(_x[-len(_a) + 2000:-2000]).max() - 10 ** (-9 / 20)) < .03
assert abs(volume(_g * .5) - volume(_g) + 6.02) < .01


def le(arq):
    return np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(AQUI / arq), "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"],
                                        capture_output=True, check=True).stdout, np.float32).reshape(-1, 2)
