"""Edição de vídeo em 4 comandos: transcrever, batidas, montar, legendar. Veja LEIA-ME.md."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
ENTRADA, SAIDA, MODELOS = RAIZ / "entrada", RAIZ / "saida", RAIZ / "modelos"
FORMATOS = {"vertical": (1080, 1920), "horizontal": (1920, 1080), "quadrado": (1080, 1080)}
X264 = ["-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p"]


def ffmpeg(*args, **kw):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *map(str, args)], **kw)
    if r.returncode:
        sys.exit("O ffmpeg falhou (mensagem acima).")
    return r


def existe(caminho):
    if not caminho.is_file():
        sys.exit(f"Arquivo não encontrado: {caminho}")
    return caminho


def info(arquivo):
    """(duração em segundos, tem áudio?)"""
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type",
                        "-of", "json", str(existe(arquivo))], capture_output=True, text=True, encoding="utf-8")
    if r.returncode:
        sys.exit(f"Não consegui ler {arquivo}: {r.stderr}")
    d = json.loads(r.stdout)
    return float(d["format"]["duration"]), any(s["codec_type"] == "audio" for s in d["streams"])


def legendas(palavras, letras):
    """[(início, fim, texto)]: muda de legenda ao encher a linha, no fim da frase e em pausa de 0,5 s."""
    saida = []
    for p in palavras:
        a, b, texto = saida[-1] if saida else (0.0, 0.0, "")
        ini = p.get("start", b)  # o alinhador às vezes não acha o tempo de uma palavra
        fim = p.get("end", ini)
        if texto and texto[-1] not in ".?!" and ini - b < 0.5 and len(texto) + 1 + len(p["word"]) <= letras:
            saida[-1] = (a, fim, f"{texto} {p['word']}")
        else:
            saida.append((ini, fim, p["word"]))
    return saida


def transcrever(video, idioma="pt", letras=42):
    existe(video)
    os.environ["PYANNOTE_METRICS_ENABLED"] = "false"  # o pyannote envia estatísticas de uso por padrão
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["NLTK_DATA"] = str(MODELOS / "nltk")
    (MODELOS / "nltk").mkdir(parents=True, exist_ok=True)
    import warnings
    warnings.filterwarnings("ignore")  # avisos do torchcodec e do pyannote que não afetam o resultado
    import whisperx

    audio = whisperx.load_audio(str(video))
    # int8 + lote 4 cabem nos 6 GB da RTX 3050
    modelo = whisperx.load_model(str(MODELOS / "whisper-turbo"), "cuda", compute_type="int8_float16", language=idioma)
    r = modelo.transcribe(audio, batch_size=4)
    if not r["segments"]:
        sys.exit("Não encontrei fala nesse arquivo.")
    alinhador, meta = whisperx.load_align_model(
        idioma, "cuda", model_name=str(MODELOS / "alinhamento-pt") if idioma == "pt" else None)
    r = whisperx.align(r["segments"], alinhador, meta, audio, "cuda")
    r["language"] = idioma

    srt = SAIDA / f"{video.stem}.srt"
    hora = lambda s: f"{int(s // 3600):02}:{int(s // 60 % 60):02}:{int(s % 60):02},{int(s * 1000 % 1000):03}"
    srt.write_text("\n".join(f"{n}\n{hora(a)} --> {hora(b)}\n{texto}\n" for n, (a, b, texto) in
                             enumerate(legendas(r["word_segments"], letras), 1)), encoding="utf-8")
    srt.with_suffix(".palavras.json").write_text(
        json.dumps(r["word_segments"], ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return srt


def batidas(musica):
    """(bpm, [segundos de cada batida])"""
    import librosa
    import numpy as np
    pcm = ffmpeg("-i", existe(musica), "-vn", "-ac", 1, "-ar", 22050, "-f", "f32le", "-", stdout=subprocess.PIPE).stdout
    bpm, tempos = librosa.beat.beat_track(y=np.frombuffer(pcm, np.float32), sr=22050, units="time", trim=False)
    return float(np.atleast_1d(bpm)[0]), [float(t) for t in tempos]


def cortes(clipes, tempos):
    """Momento em que cada clipe termina no vídeo final; com `batidas = N`, termina na N-ésima batida seguinte."""
    t, fins = 0.0, []
    for i, c in enumerate(clipes, 1):
        if ("batidas" in c) == ("fim" in c):
            sys.exit(f"Clipe {i}: use `fim` ou `batidas` (um dos dois).")
        if "batidas" in c:
            n, futuras = c["batidas"], [b for b in tempos if b > t + 0.05]
            if not 1 <= n <= len(futuras):
                sys.exit(f"Clipe {i}: pede {n} batidas, mas a música só tem mais {len(futuras)}.")
            t = futuras[n - 1]
        else:
            if c["fim"] <= c.get("inicio", 0):
                sys.exit(f"Clipe {i}: `fim` precisa ser maior que `inicio`.")
            t += (c["fim"] - c.get("inicio", 0)) / c.get("velocidade", 1)
        fins.append(t)
    return fins


def montar(roteiro):
    r = tomllib.loads(existe(roteiro).read_text(encoding="utf-8-sig"))
    clipes = r.get("clipe") or sys.exit("O roteiro não tem nenhum [[clipe]].")
    if r.get("formato") not in FORMATOS:
        sys.exit(f"`formato` precisa ser um destes: {', '.join(FORMATOS)}.")
    (w, h), fps = FORMATOS[r["formato"]], r.get("fps", 30)
    musica = existe(ENTRADA / r["musica"]) if "musica" in r else None
    if any("batidas" in c for c in clipes) and not musica:
        sys.exit("Para cortar em `batidas` o roteiro precisa de `musica`.")
    pulo = r.get("musica_inicio", 0)
    tempos = [b - pulo for b in batidas(musica)[1]] if any("batidas" in c for c in clipes) else []

    entradas, filtros, antes = [], [], 0
    for i, (c, fim) in enumerate(zip(clipes, cortes(clipes, tempos))):
        # conta em quadros do vídeo final, para o arredondamento não acumular e sair da batida
        quadros, antes = round(fim * fps) - antes, round(fim * fps)
        dur, vel, inicio = quadros / fps, c.get("velocidade", 1), c.get("inicio", 0)
        arquivo = ENTRADA / c["arquivo"]
        total, tem_audio = info(arquivo)
        if inicio + dur * vel > total + 0.1:
            sys.exit(f"Clipe {i + 1}: precisa de {dur * vel:.2f}s a partir de {inicio}s, mas {arquivo.name} só tem {total:.2f}s.")
        entradas += ["-ss", inicio, "-t", dur * vel + 0.5, "-i", arquivo]
        extra = f",{c['filtro']}" if c.get("filtro") else ""
        filtros.append(
            f"[{i}:v]setpts=(PTS-STARTPTS)/{vel},fps={fps},scale={w}:{h}:force_original_aspect_ratio=increase,"
            f"crop={w}:{h},setsar=1{extra},tpad=stop=5:stop_mode=clone,trim=end_frame={quadros},setpts=PTS-STARTPTS,"
            f"format=yuv420p[v{i}]")
        som = f"[{i}:a]asetpts=PTS-STARTPTS,atempo={vel}," if tem_audio else "anullsrc=r=48000:cl=stereo,"
        filtros.append(f"{som}aresample=48000,aformat=channel_layouts=stereo,volume={c.get('volume', 1)},"
                       f"apad,atrim=end={dur}[a{i}]")
    n = len(clipes)
    filtros.append("".join(f"[v{i}][a{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=1[v][fala]")
    if musica:
        entradas += ["-ss", pulo, "-i", musica]
        fim = antes / fps
        filtros.append(f"[{n}:a]aresample=48000,aformat=channel_layouts=stereo,volume={r.get('volume_musica', 1)},"
                       f"afade=t=out:st={max(0, fim - 1)}:d=1[m];"
                       "[fala][m]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95:level=0[a]")
    saida = SAIDA / f"{roteiro.stem}.mp4"
    ffmpeg(*entradas, "-filter_complex", ";".join(filtros), "-map", "[v]", "-map", "[a]" if musica else "[fala]",
           *X264, "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", saida)
    return saida


def legendar(video, idioma="pt", letras=20, estilo=""):
    srt = SAIDA / f"{existe(video).stem}.srt"
    # reaproveita a legenda se ela for mais nova que o vídeo: assim dá para corrigir o texto e rodar de novo
    if not srt.exists() or srt.stat().st_mtime < video.stat().st_mtime:
        transcrever(video, idioma, letras)
    visual = "Fontname=Arial,Bold=1,Fontsize=14,Outline=1.5,Shadow=0,MarginV=60" + (f",{estilo}" if estilo else "")
    saida = SAIDA / f"{video.stem}_legendado.mp4"
    with tempfile.TemporaryDirectory() as tmp:  # nome fixo: o filtro do ffmpeg se perde com acentos e aspas no caminho
        shutil.copy(srt, Path(tmp) / "l.srt")
        ffmpeg("-i", video.resolve(), "-vf", f"subtitles=l.srt:force_style='{visual}'", *X264, "-c:a", "copy",
               "-movflags", "+faststart", saida, cwd=tmp)
    return saida


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="acao", required=True)
    for nome, ajuda in [("transcrever", "fala -> legenda .srt e tempo de cada palavra"),
                        ("batidas", "mostra o BPM e o tempo de cada batida"),
                        ("montar", "roteiro .toml -> vídeo pronto"),
                        ("legendar", "grava a legenda no vídeo")]:
        s = sub.add_parser(nome, help=ajuda)
        s.add_argument("arquivo", type=Path)
        if nome in ("transcrever", "legendar"):
            s.add_argument("--idioma", default="pt")
            s.add_argument("--letras", type=int, default=42 if nome == "transcrever" else 20, help="máximo por legenda")
        if nome == "legendar":
            s.add_argument("--estilo", default="", help="ex.: Fontname=Impact,Fontsize=18,PrimaryColour=&H00FFFF&")
    a = vars(p.parse_args())
    acao, arquivo = a.pop("acao"), a.pop("arquivo")
    SAIDA.mkdir(exist_ok=True)
    if acao == "batidas":
        bpm, tempos = batidas(arquivo)
        print(f"{bpm:.0f} BPM, {len(tempos)} batidas\n" + " ".join(f"{t:.2f}" for t in tempos))
    else:
        print("Pronto:", {"transcrever": transcrever, "montar": montar, "legendar": legendar}[acao](arquivo, **a))


if __name__ == "__main__":
    main()
