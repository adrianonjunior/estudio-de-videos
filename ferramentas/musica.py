"""Raio-x de uma música: onde ela começa de verdade, onde a batida entra, quais trechos são cheios ou vazios.

uv run ferramentas/musica.py entrada/musica.mp3 espectro.png
As faixas: grave (<120 Hz, celular não toca), voz (250-5000 Hz, é o que se ouve no celular e o que briga com a fala).
"""
import subprocess
import sys

import cv2
import librosa
import numpy as np
from scipy.signal import butter, sosfiltfilt

if len(sys.argv) != 3:
    raise SystemExit(__doc__)
SR = 48000
x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", sys.argv[1], "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32)
db = lambda q: round(float(10 * np.log10((q ** 2).mean() + 1e-10)))
bruto = lambda f, t: sosfiltfilt(butter(4, f, t, fs=SR, output="sos"), x)
grave, voz = bruto(120, "lp"), bruto((250, 5000), "bp")
y = librosa.resample(x, orig_sr=SR, target_sr=22050)
bpm, b = librosa.beat.beat_track(y=y, sr=22050, units="time")
j = SR // 100
env = np.sqrt((x[:len(x) // j * j].reshape(-1, j) ** 2).mean(1))
print(f"duração {len(x) / SR:.1f} s; pico {abs(x).max():.2f}; primeira nota em {np.argmax(env > env.max() * .02) / 100:.2f} s; {float(np.atleast_1d(bpm)[0]):.1f} bpm; primeiras batidas {np.round(b[:8], 2).tolist()}")
print("ataques mais fortes:", sorted(np.round(librosa.onset.onset_detect(y=y, sr=22050, units="time", delta=.3), 2).tolist())[:30])
print("a cada 2 s: total | grave | voz (dB)")
for s in range(0, int(len(x) / SR), 2):
    q = slice(s * SR, (s + 2) * SR)
    print(f"{s:4d}: {db(x[q]):4d} | {db(grave[q]):4d} | {db(voz[q]):4d}")
Z = librosa.amplitude_to_db(abs(librosa.stft(y, n_fft=4096, hop_length=512)), ref=np.max)
M = Z[np.searchsorted(librosa.fft_frequencies(sr=22050, n_fft=4096), np.geomspace(35, 8000, 420))][::-1]
I = cv2.applyColorMap(cv2.resize((np.clip((M + 75) / 75, 0, 1) * 255).astype(np.uint8), (1860, 420)), cv2.COLORMAP_INFERNO)
for s in range(0, int(len(x) / SR), 10):
    cv2.putText(I, str(s), (int(s * 1860 * SR / len(x)) + 2, 14), 0, .45, (0, 255, 0), 1)
cv2.imencode(".png", I)[1].tofile(sys.argv[2])
