"""Revisão obrigatória antes de entregar um Reels. Mede som e imagem e desenha a folha de quadros.

uv run ferramentas/conferir.py saida/video.mp4 roteiros/meu-video/roteiro.json --lingua en --musica 2.63
    --musica   instante em que a música deve entrar (o T0 do video.py)
Imprime [ok] ou [VER] em cada item e grava video-folha-0.jpg, -1.jpg... em saida/conferencia. OLHE as folhas: a medida não vê feiura.
"""
import argparse
import difflib
import json
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np
from scipy.signal import butter, sosfiltfilt

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("video", type=Path)
p.add_argument("roteiro", type=Path)
p.add_argument("--lingua", default="en")
p.add_argument("--musica", type=float)
p.add_argument("--sem-laco", action="store_true")
a = p.parse_args()
SR, ruins = 48000, 0


def item(ok, texto):
    global ruins
    ruins += not ok
    print("[ok] " if ok else "[VER]", texto, flush=True)


def ff(*k):
    return subprocess.run(["ffmpeg", "-v", "error", "-i", str(a.video), *k], capture_output=True, check=True).stdout


# ---------- som ----------
x = np.frombuffer(ff("-ac", "2", "-ar", str(SR), "-f", "f32le", "-"), np.float32).reshape(-1, 2).astype(float)
m = x.mean(1)
med = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(a.video), "-af", "ebur128=peak=true:framelog=quiet", "-f", "null", "-"], capture_output=True, text=True).stderr
lufs, pico = float(re.findall(r"I:\s+(-?[\d.]+) LUFS", med)[-1]), float(re.findall(r"Peak:\s+(-?[\d.]+) dBFS", med)[-1])
item(abs(lufs + 14) < .7, f"volume {lufs} LUFS (alvo -14)")
item(pico < -1, f"pico {pico} dBFS (alvo abaixo de -1)")
som = np.where(abs(x).max(1) > 5e-4)[0]
fim = len(x) / SR - som[-1] / SR
if not a.sem_laco:
    item(fim >= 1.4, f"silêncio total no fim: {fim:.2f} s (alvo 1,5)")
item(abs(x[0] - x[-1]).max() < .002, "emenda do som sem salto")
cel = sosfiltfilt(butter(4, (300, 5000), "bp", fs=SR, output="sos"), m)
K = int(SR * .4)
nivel = lambda q: 10 * np.log10((q[:len(q) // K * K].reshape(-1, K) ** 2).mean(1) + 1e-10)
q = np.percentile(nivel(cel)[nivel(m) > -60], [10, 20, 30, 50, 90])
REF = np.array([-36.8, -32.7, -30.1, -25., -19.4])  # Floresta Negra em inglês, som aprovado
item(abs(q - REF).max() < 5, f"no celular (300-5000 Hz), pausas a fala: {q.round(1).tolist()}; vídeo aprovado: {REF.tolist()}")
if a.musica:
    g = 10 * np.log10((m[int((a.musica - .12) * SR):int((a.musica - .03) * SR)] ** 2).mean() + 1e-10)
    item(g < -45, f"silêncio logo antes de a música entrar: {g:.0f} dB")
d = abs(np.diff(m, 2))
c = d[:len(d) // 240 * 240].reshape(-1, 240).max(1)
r = c / (np.array([np.median(c[max(0, i - 20):i + 20]) for i in range(len(c))]) + 3e-4)
print("      ataques mais bruscos (confira se são consoante ou batida, e não emenda):", sorted({round(float(i * 240 / SR), 1) for i in np.argsort(-r)[:8]}))

# ---------- fala ----------
from faster_whisper import WhisperModel
w = WhisperModel(str(Path(__file__).resolve().parents[1] / "modelos/whisper-turbo"), device="cpu", compute_type="int8", cpu_threads=6)
mono = np.frombuffer(ff("-ac", "1", "-ar", "16000", "-f", "f32le", "-"), np.float32)
dito = " ".join(s.text.strip() for s in w.transcribe(mono, language=a.lingua, condition_on_previous_text=False)[0])
n = lambda s: re.sub(r"[^\w' ]", " ", s.lower().replace("’", "'")).split()
A, B = n(" ".join(b["fala"] for b in json.loads(a.roteiro.read_text(encoding="utf-8")))), n(dito)
dif = [(" ".join(A[i:j]), " ".join(B[k:l])) for o, i, j, k, l in difflib.SequenceMatcher(None, A, B, autojunk=False).get_opcodes() if o != "equal"]
item(not dif, f"fala igual ao roteiro {dif or ''}")

# ---------- imagem ----------
info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height,r_frame_rate", "-of", "json", str(a.video)], capture_output=True, check=True).stdout)["streams"][0]
fps = eval(info["r_frame_rate"])
item((info["width"], info["height"]) == (1080, 1920), f"{info['width']}x{info['height']}, {fps:g} quadros por segundo")
Q = np.frombuffer(ff("-vf", "scale=270:480", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"), np.uint8).reshape(-1, 480, 270, 3)
liso = [cv2.GaussianBlur(k.mean(2).astype(np.float32), (0, 0), 3) for k in Q]
if not a.sem_laco:
    e = float(abs(liso[-1] - liso[0]).mean())
    item(e < 1.5, f"último quadro igual ao primeiro (diferença {e:.2f}; alvo abaixo de 1,5)")
s = np.array([abs(v - u).mean() for u, v in zip(liso, liso[1:])])
base = np.array([np.median(s[max(0, i - 8):i + 9]) for i in range(len(s))])
print("      saltos de imagem (têm de ser só os cortes planejados):", sorted({round(float((i + 1) / fps), 1) for i in np.where(s > 4 * base + .6)[0]}))
pasta = a.video.parent / "conferencia"
pasta.mkdir(exist_ok=True)
R = []
for i in range(0, len(Q), round(fps / 2)):
    k = Q[i].copy()
    cv2.rectangle(k, (30, 95), (240, 332), (0, 170, 0), 1)
    cv2.putText(k, f"{i / fps:.1f}", (4, 14), 0, .45, (0, 0, 255), 1)
    R.append(cv2.resize(k, (200, 356), interpolation=cv2.INTER_AREA))
for f in range(0, len(R), 64):
    b = R[f:f + 64]
    b += [np.zeros_like(R[0])] * (-len(b) % 16)
    cv2.imencode(".jpg", np.vstack([np.hstack(b[k:k + 16]) for k in range(0, len(b), 16)]))[1].tofile(pasta / f"{a.video.stem}-folha-{f // 64}.jpg")
print("folhas em", pasta)
print(f"REVISE: {ruins} item(ns)" if ruins else "nenhum defeito medido")
