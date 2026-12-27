"""Diz o que funciona neste computador.   uv run verificar.py"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
falta = []


def diz(ok, nome, se_nao, obrigatorio=True):
    print("[ok]   " if ok else "[FALTA]" if obrigatorio else "[aviso]", nome, "" if ok else "-> " + se_nao)
    if not ok and obrigatorio:
        falta.append(nome)


f = shutil.which("ffmpeg")
diz(f, "ffmpeg", "winget install Gyan.FFmpeg e reabra o terminal")
if f:
    diz("rubberband" in subprocess.run([f, "-hide_banner", "-filters"], capture_output=True, text=True).stdout, "ffmpeg completo (rubberband)", "instale a versão 'full' (Gyan.FFmpeg)")
import cv2, faster_whisper, librosa, PIL, scipy, torch, transformers  # noqa: E401,F401
diz(True, "bibliotecas do Python", "")
for g in sorted({m["grupo"] for m in (L := json.loads((RAIZ / "modelos.json").read_text(encoding="utf-8")))}):
    diz(all((RAIZ / m["arquivo"]).exists() and (RAIZ / m["arquivo"]).stat().st_size == m["bytes"] for m in L if m["grupo"] == g), f"modelo {g}", f"uv run baixar_modelos.py {g}")
for g in ("narrador", "seed-vc"):
    diz((RAIZ / "modelos" / g / "codigo").is_dir(), f"código {g}", f"uv run baixar_modelos.py {g}")
for t in ("timesbd.ttf", "ariblk.ttf", "arialbd.ttf", "georgiab.ttf", "georgiaz.ttf"):
    diz((Path("C:/Windows/Fonts") / t).exists(), f"fonte {t}", "é do Windows; troque a fonte no video.py")
gpu = torch.cuda.is_available()
nome = f"{torch.cuda.get_device_name()} com {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB" if gpu else "placa NVIDIA"
diz(gpu, nome, "sem ela, narrar.py (vozes Thiago e Rupert) não roda. Grave a narração no PC de mesa e copie narracao.wav/json; todo o resto roda, mais devagar", False)
if gpu and torch.cuda.get_device_properties(0).total_memory < 5.5 * 2**30:
    print("[aviso] foi testado com 6 GB de memória de vídeo; com menos, narrar.py pode não caber")
sys.exit(f"\nFalta: {', '.join(falta)}" if falta else print("\nTudo pronto."))
