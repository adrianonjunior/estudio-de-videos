# /// script
# requires-python = "==3.12.*"
# dependencies = ["supertonic==1.3.1", "soundfile==0.14.0", "numpy==2.5.5", "onnxruntime==1.32.0"]
# [tool.uv]
# exclude-newer = "2026-12-12T00:00:00Z"
# no-build = true
# override-dependencies = ["huggingface-hub ; sys_platform == 'never'"]
# ///
"""Narração em português, local (Supertonic 3) e já tratada. Um wav mono 48 kHz 16 bits por fala.
Licença Open RAIL-M: uso comercial liberado, mas é obrigatório avisar que a voz é gerada por IA.

uv run voz.py falas.json pasta_saida [voz]        voz: M5 (padrao), M2, M1, M3, M4

falas.json: lista de {"fala": "...", "velocidade": 1.0, "tom": 0, "semente": 7}; so "fala" e obrigatorio.
  velocidade 0.7 a 2.0 (menor = mais lento)   tom em semitons (negativo = mais grave)   semente = outra interpretacao
Escreva numeros por extenso. Modelo esperado em modelos/supertonic ao lado deste script.
"""
import json, re, subprocess, sys
from pathlib import Path
import numpy as np, soundfile as sf
from supertonic import TTS

SR = 48000
MODELO = Path(__file__).resolve().parent / "modelos/supertonic"

def abrir():
    return TTS(model="supertonic-3", model_dir=str(MODELO), auto_download=False)

def sintetizar(tts, voz, fala, velocidade=1.0, semente=7):
    np.random.seed(semente)  # o ruido inicial do modelo vem do gerador global do numpy
    w, _ = tts.synthesize(fala, voice_style=tts.get_voice_style(voz), lang="pt", total_steps=16, speed=velocidade)
    return np.asarray(w, np.float32).ravel(), tts.sample_rate

def ffmpeg(x, sr, filtro):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", "-", "-filter_complex", filtro + "[o]",
                        "-map", "[o]", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-"], input=x.astype(np.float32).tobytes(), capture_output=True)
    if r.returncode: raise RuntimeError(r.stderr.decode("utf8", "replace")[-800:])
    return np.frombuffer(r.stdout, np.float32).copy(), r.stderr.decode("utf8", "replace")

def aparar(x, sr=SR, antes=.015, depois=.050, piso_db=-42):
    j = int(sr*.005); env = np.sqrt(np.convolve(x**2, np.ones(j)/j, "same"))
    on = np.where(env > env.max()*10**(piso_db/20))[0]
    a, b = max(0, on[0]-int(antes*sr)), min(len(x), on[-1]+int(depois*sr)); y = x[a:b].copy()
    i, f = int(.005*sr), int(.040*sr); y[:i] *= np.linspace(0, 1, i); y[-f:] *= np.linspace(1, 0, f)**2
    return y

def tratar(x, sr, tom=0.0, lufs=-16.0):
    # tom 0 pula o rubberband: deslocar sem precisar so acrescenta artefato
    grave = f"rubberband=pitch={2**(tom/12):.6f}:formant=preserved:pitchq=quality:transients=smooth," if tom else ""
    voz = (f"aresample={SR}:resampler=soxr,highpass=f=55,{grave}"
           "equalizer=f=120:t=q:w=0.9:g=3,equalizer=f=350:t=q:w=1.0:g=-2,equalizer=f=3200:t=q:w=1.0:g=1.5,"
           "acompressor=threshold=-22dB:ratio=2.5:attack=12:release=160:knee=6,deesser=i=0.25:m=0.5:f=0.5")
    # ambiencia de sala minuscula (~90 ms): da corpo e morre antes do corte seco
    ir = f"aevalsrc='(random(0)*2-1)*exp(-t*50)':d=0.09:s={SR},highpass=f=350,lowpass=f=4500[ir]"
    y, _ = ffmpeg(x, sr, f"{ir};[0:a]{voz},apad=pad_dur=0.2,asplit[seco][s];[s][ir]afir=irnorm=2:irgain=0.06,adelay=8[rev];[seco][rev]amix=inputs=2:duration=first:normalize=0")
    y = aparar(y)
    _, log = ffmpeg(y, SR, "ebur128")
    ganho = lufs - float(re.findall(r"I:\s+(-?[\d.]+) LUFS", log)[-1])
    return ffmpeg(y, SR, f"volume={ganho:.2f}dB,alimiter=limit=0.84:level=0:attack=3:release=60:latency=1")[0]

def main(arq, saida, voz="M5"):
    falas = json.loads(Path(arq).read_text("utf8")); saida = Path(saida); saida.mkdir(parents=True, exist_ok=True); tts = abrir()
    for i, d in enumerate(falas):
        if re.search(r"\d", d["fala"]): raise SystemExit(f"fala {i}: escreva os numeros por extenso: {d['fala']!r}")
        w, sr = sintetizar(tts, voz, d["fala"], d.get("velocidade", 1.0), d.get("semente", 7))
        y = tratar(w, sr, d.get("tom", 0)); sf.write(saida/f"f{i:02d}.wav", y, SR, subtype="PCM_16")
        print(f"f{i:02d}.wav  {len(y)/SR:5.2f}s  {d['fala']}", flush=True)

if __name__ == "__main__":
    if len(sys.argv) < 3: raise SystemExit(__doc__)
    main(*sys.argv[1:4])
