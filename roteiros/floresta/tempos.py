"""Acha o começo e o fim de cada palavra de uma narração.   -> narracao.wav e narracao.json, que o video.py usa

uv run roteiros/floresta/tempos.py leitura.mp4       a leitura inteira do roteiro, de uma vez só (vídeo ou áudio)

Em roteiro.json, "dito" é opcional: como a fala é lida, com hífen no lugar do espaço nos números (2008 -> dois-mil-e-oito).
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wav

AQUI = Path(__file__).resolve().parent
SR = 48000


def letras(palavras, vocab):
    """Sequência de letras para o alinhador e de que palavra é cada uma."""
    ids, dono = [], []
    for i, p in enumerate(palavras):
        if i:
            ids.append(vocab["|"]); dono.append(-1)
        for c in re.sub(r"[^\w-]", "", p.lower()).strip("-").replace("-", "|"):
            assert c in vocab, f'"{c}" em "{p}": escreva por extenso no campo "dito"'
            ids.append(vocab[c]); dono.append(-1 if c == "|" else i)
    return ids, dono


if __name__ == "__main__":
    import torch
    import torchaudio
    from transformers import Wav2Vec2ForCTC
    M = AQUI.parents[1] / "modelos" / "alinhamento-pt"
    modelo, vocab = Wav2Vec2ForCTC.from_pretrained(str(M)).eval(), json.loads((M / "vocab.json").read_text(encoding="utf-8"))
    vazio = modelo.config.pad_token_id

    def alinhar(x, palavras):
        """[(início, fim)] de cada palavra: encaixa o texto conhecido no áudio, sem adivinhar o que foi dito."""
        v = torchaudio.functional.resample(torch.from_numpy(x).float(), SR, 16000)
        with torch.inference_mode():
            e = torch.log_softmax(modelo(((v - v.mean()) / (v.std() + 1e-7))[None]).logits, -1)
        ids, dono = letras(palavras, vocab)
        t = torchaudio.functional.merge_tokens(*[k[0] for k in torchaudio.functional.forced_align(e, torch.tensor([ids]), blank=vazio)], blank=vazio)
        s = len(v) / 16000 / e.shape[1]
        return [(min(k.start for k, d in zip(t, dono) if d == i) * s, max(k.end for k, d in zip(t, dono) if d == i) * s) for i in range(len(palavras))]

    ROT = json.loads((AQUI / "roteiro.json").read_text(encoding="utf-8"))
    F = [r.get("dito", r["fala"]).split() for r in ROT]
    assert all(len(f) == len(r["fala"].split()) for f, r in zip(F, ROT)), '"dito" precisa ter o mesmo número de palavras que "fala"'
    x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", sys.argv[1], "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32)
    t = iter(alinhar(x, sum(F, [])))
    B = []
    for r in ROT:
        p = [[w, *(round(k, 3) for k in next(t))] for w in r["fala"].split()]
        B.append({"bloco": r["bloco"], "ini": p[0][1], "fim": p[-1][2], "palavras": p})
        print(r["bloco"], " ".join(f"{w}@{a:.2f}" for w, a, _ in p))
    wav.write(AQUI / "narracao.wav", SR, (np.clip(x, -1, 1) * 32767).astype(np.int16))
    (AQUI / "narracao.json").write_text(json.dumps(B, ensure_ascii=False), encoding="utf-8")
