"""Narra um roteiro: grava várias leituras inteiras, reprova as falas ruins e monta a narração com as melhores.

uv run narrar.py roteiros/floresta/roteiro.json     -> narracao.wav e narracao.json na pasta do roteiro
    --rodadas 4      cada rodada são 4 leituras inteiras; rodar de novo com um número maior aproveita as já gravadas
    --lingua en      em inglês (padrão: pt); a voz padrão dele é a do Rupert
    --voz Thiago     as vozes prontas estão em modelos/narrador/fala/voices

A medida de "humano" (HUMANO) saiu de 9 gravações de leitores voluntários do LibriVox: quanto dura cada palavra, pelo tamanho e pela posição.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import types
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

RAIZ = Path(__file__).resolve().parent
MOD = RAIZ / "modelos"
SR = 48000
LINGUA = "pt"
HUMANO = {"pt": np.array([-2.34624, .58676, .42987, .52303, -.30931, -.03434, -.32157, .26616]),
          "en": np.array([-2.15887, 0.57535, 0.26408, 0.47311, -0.27621, -0.02756, -0.17513, 0.00311])}
DESVIO = {"pt": .2863, "en": 0.3320}
HIATO = {"teoria": 4, "devia": 3, "vazio": 3, "ainda": 3, "quieto": 2, "bilhoes": 2, "maioria": 4, "silencio": 3}
BANDAS = 200 * 2 ** (np.arange(18) / 3)


def limpar(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w ]" if LINGUA == "pt" else r"[^\w' ]", " ", s.lower().replace("’", "'"))).strip()


def silabas(p):
    if LINGUA == "en":
        return max(1, len(re.findall(r"[aeiouy]+", re.sub(r"e$", "", p))))
    q = "".join(c for c in unicodedata.normalize("NFD", p) if not unicodedata.combining(c))
    return HIATO.get(q) or max(1, len(re.findall(r"[aeiouy]+", re.sub(r"([qg])u(?=[ei])", r"\1", q))))


def pontuacao(p):
    return "…" if p.endswith(("...", "…")) else p[-1] if p[-1] in ",.?!" else ""


def gravar(blocos, voz, rodadas, pasta):
    """4 leituras do roteiro inteiro por rodada, para a entonação de uma frase puxar a da outra."""
    texto = " ".join(" ".join(b) for b in blocos)
    nome = hashlib.sha1(f"{voz}|{texto}".encode()).hexdigest()[:8]
    faltam = [r for r in range(1, rodadas + 1) if not (pasta / f"{nome}-{r}-3.wav").exists()]
    if faltam:
        import torch
        import transformers as T
        from safetensors.torch import load_file
        from transformers.models.zonos3_mini.processing_zonos3_mini import Zonos3MiniProcessor
        from zac.api import load_decoder
        assert torch.cuda.is_available(), "este narrador precisa da placa de vídeo"
        M = MOD / "narrador" / "fala"
        cfg = json.loads((M / "processor_config.json").read_text(encoding="utf-8"))
        sem = lambda d, *k: {a: b for a, b in d.items() if a not in k}
        proc = Zonos3MiniProcessor(
            getattr(T, cfg["feature_extractor"]["feature_extractor_type"])(**sem(cfg["feature_extractor"], "feature_extractor_type")),
            T.AutoTokenizer.from_pretrained(str(M)), audio_tokenizer=None,
            codec_feature_extractor=T.ZacFeatureExtractor(**sem(cfg["codec_feature_extractor"], "feature_extractor_type")),
            chat_template=(M / "chat_template.jinja").read_text(encoding="utf-8"),
            **sem(cfg, "audio_tokenizer", "codec_feature_extractor", "feature_extractor", "processor_class", "auto_map", "audio_token"))
        dec = load_decoder(device="cuda", checkpoint=str(MOD / "narrador" / "decodificador" / "keep2.safetensors"))

        class Decodificador:  # só a metade que vira som (0,6 GB); a que lê som tem 4,8 GB e não é usada
            device, config = torch.device("cuda"), types.SimpleNamespace(hop_length=2940, sampling_rate=44100)

            def decode(self, codes, audio_codes_mask=None):
                return types.SimpleNamespace(audio_values=dec.decode(codes.transpose(1, 2)).to("cuda"))
        proc.audio_tokenizer = Decodificador()
        modelo = T.Zonos3MiniForConditionalGeneration.from_pretrained(str(M), dtype=torch.bfloat16).to("cuda").eval()
        quem = load_file(str(M / "voices" / f"{voz}.safetensors"))["embedding"].float()[None].expand(4, -1)
        pasta.mkdir(exist_ok=True)
        for r in faltam:
            fala = [{"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": texto}]}]
            e = proc.apply_chat_template([fala] * 4, tokenize=True, return_dict=True, processor_kwargs={
                "language": LINGUA, "text_normalization": False, "speaker_embeddings": quem, "condition_values": {"speaking_rate": 13., "fmax": 20000.}}).to("cuda")
            torch.manual_seed(r)
            with torch.inference_mode():
                o = modelo.generate(**e, return_dict_in_generate=True, temperature=.9, top_p=.8)
                torch.cuda.empty_cache()
                for k in range(4):  # uma por vez: as quatro juntas não cabem em 6 GB com outros programas abertos
                    x = proc.decode(o.audio_sequences[k], o.sequences[k])
                    sf.write(pasta / f"{nome}-{r}-{k}.wav", x.float().cpu().numpy(), 44100, subtype="PCM_24")
            print("gravada a rodada", r, flush=True)
        del modelo, dec, proc.audio_tokenizer
        torch.cuda.empty_cache()
    return [pasta / f"{nome}-{r}-{k}.wav" for r in range(1, rodadas + 1) for k in range(4)]


def tempos(x16, palavras):
    """[(início, fim, duração falada, pausa depois, certeza das letras)] de cada palavra."""
    import torch
    import torchaudio
    modelo, vocab = ouvido()[:2]
    with torch.inference_mode():
        e = torch.log_softmax(modelo(torch.from_numpy((x16 - x16.mean()) / (x16.std() + 1e-7))[None].cuda().half()).logits.float(), -1).cpu()
    ids, dono = [], []
    for i, p in enumerate(palavras):
        if i:
            ids.append(vocab["|"]); dono.append(-1)
        for c in (limpar(p) if LINGUA == "pt" else limpar(p).upper()).replace(" ", "|"):
            assert c in vocab, f'"{c}" em "{p}": escreva por extenso no campo "dito"'
            ids.append(vocab[c]); dono.append(-1 if c == "|" else i)
    a, s = torchaudio.functional.forced_align(e, torch.tensor([ids]), blank=modelo.config.pad_token_id)
    letra = torchaudio.functional.merge_tokens(a[0], s[0].exp(), blank=modelo.config.pad_token_id)
    k = len(x16) / 16000 / e.shape[1]
    q = 10 * np.log10((x16[:len(x16) // 160 * 160].reshape(-1, 160) ** 2).mean(1) + 1e-9)
    som = q > np.percentile(q, 98) - 32
    lim = np.flatnonzero(np.diff(np.r_[0, ~som, 0]))
    mudo = [(u / 100, v / 100) for u, v in zip(lim[::2], lim[1::2]) if v - u >= 10]
    fala = np.flatnonzero(som) / 100
    ini = [max(fala[0], min(t.start for t, d in zip(letra, dono) if d == i) * k - .02) for i in range(len(palavras))] + [fala[-1] + .01]
    W = []
    for i in range(len(palavras)):
        s = [(max(ini[i], u), min(ini[i + 1], v)) for u, v in mudo]
        s = [(u, v) for u, v in s if v - u > .05]
        a = s.pop(0)[1] if s and s[0][0] <= ini[i] + .03 and s[0][1] < ini[i + 1] - .03 else ini[i]  # o silêncio antes dela não é dela
        p = sum(v - u for u, v in s)
        W.append((a, s[0][0] if s else ini[i + 1], max(.03, ini[i + 1] - a - p), p, float(np.mean([t.score for t, d in zip(letra, dono) if d == i]))))
    return W


_ouvido = []


def ouvido():
    if not _ouvido:
        import torch
        from faster_whisper import WhisperModel
        from transformers import Wav2Vec2ForCTC
        m = MOD / f"alinhamento-{LINGUA}"
        _ouvido[:] = (Wav2Vec2ForCTC.from_pretrained(str(m)).half().eval().cuda(), json.loads((m / "vocab.json").read_text(encoding="utf-8")),
                      WhisperModel(str(MOD / "whisper-turbo"), device="cuda" if torch.cuda.is_available() else "cpu", compute_type="int8"))
    return _ouvido


def timbre(x):
    """Quanto a fala tem em cada terço de oitava, em dB."""
    q = x[:len(x) // 1440 * 1440].reshape(-1, 1440)
    e = (q ** 2).mean(1)
    p = (abs(np.fft.rfft(q[e > np.percentile(e, 40)] * np.hanning(1440))) ** 2).mean(0)
    f = np.fft.rfftfreq(1440, 1 / SR)
    v = np.array([10 * np.log10(p[(f >= b / 1.13) & (f < b * 1.13)].mean() + 1e-12) for b in BANDAS])
    return v - v[:11].mean()


def julgar(arq, blocos):
    """Uma ficha por bloco: tempos, timbre, tom e a lista de defeitos."""
    import librosa
    x = librosa.load(arq, sr=SR)[0]
    x16 = librosa.resample(x, orig_sr=SR, target_sr=16000)
    ditas = [p for b in blocos for p in b]
    W, F, i = tempos(x16, ditas), [], 0
    f0 = librosa.pyin(x16, fmin=60, fmax=300, sr=16000, frame_length=1024, hop_length=160)[0]
    X = []
    for j, (p, w) in enumerate(zip(ditas, W)):
        q, n = limpar(p), silabas(limpar(p))
        fim = w[3] > .10 or j + 1 == len(W)
        X.append([1, np.log(len(q)), np.log(n), fim, fim * np.log(n), j == 0 or W[j - 1][3] > .10, len(q) <= 3, n == 1])
    r = np.log([w[2] for w in W]) - np.array(X, float) @ HUMANO[LINGUA]
    for b in blocos:
        w, z = W[i:i + len(b)], r[i:i + len(b)]
        g = float(np.median(z))
        z = (z - g) / DESVIO[LINGUA]
        a, f = w[0][0], w[-1][1]
        tom = f0[int(a * 100):int(f * 100)]
        tom = tom[~np.isnan(tom)]
        semi = 12 * np.log2(tom / np.median(tom))
        ouviu = " ".join(s.text for s in ouvido()[2].transcribe(np.pad(x16[max(0, int((a - .08) * 16000)):int((f + .1) * 16000)], 4000), language=LINGUA, condition_on_previous_text=False)[0])
        junto = lambda t: limpar(numeros(t)).replace(" ", "")
        D = []
        if junto(ouviu) != junto(" ".join(b)):
            D.append(f"ouvi: {ouviu.strip()}")
        elif ouviu.count("?") != sum(p.endswith("?") for p in b):  # a pontuação de quem escuta sem ler o roteiro
            D.append("pergunta e afirmação trocadas")
        if not .84 <= np.exp(g) <= 1.14:
            D.append(f"ritmo {np.exp(g):.2f}")
        for p, k in zip(b, z):
            if k > 2.9:
                D.append(f"arrasta {p}")
        for j, (p, k) in enumerate(zip(b, w)):
            if k[4] < .4 and len(limpar(p)) > 3:
                D.append(f"engole {p}")
            if j + 1 < len(b):
                lo, hi = {"": (0, .20), ",": (0, .62), "…": (.2, 1.)}.get(pontuacao(p), (.22, 1.15))
                if not lo <= k[3] <= hi:
                    D.append(f"pausa {k[3]:.2f} em {p}")
        if not 88 <= np.median(tom) <= 128:
            D.append(f"tom {np.median(tom):.0f}")
        if semi.std() < 1.8:
            D.append("sem melodia")
        F.append({"arq": arq, "w": w, "a": a, "f": f, "arrasto": float(z.max()), "tom": float(np.median(tom)), "timbre": timbre(x[int(a * SR):int(f * SR)]), "defeitos": D})
        i += len(b)
    return F


UNID = "zero um dois três quatro cinco seis sete oito nove dez onze doze treze catorze quinze dezesseis dezessete dezoito dezenove".split()
DEZ = "_ _ vinte trinta quarenta cinquenta sessenta setenta oitenta noventa".split()
CEM = "_ cento duzentos trezentos quatrocentos quinhentos seiscentos setecentos oitocentos novecentos".split()


def extenso(n):
    if n < 20:
        return UNID[n]
    if n < 100:
        return DEZ[n // 10] + (f" e {UNID[n % 10]}" if n % 10 else "")
    if n < 1000:
        return "cem" if n == 100 else CEM[n // 100] + (f" e {extenso(n % 100)}" if n % 100 else "")
    m, r = divmod(n, 1000)
    return ("" if m == 1 else extenso(m) + " ") + "mil" + ((" e " if r <= 100 or r % 100 == 0 else " ") + extenso(r) if r else "")


def numeros(t):
    """O ouvido escreve 501; o roteiro diz "quinhentas e uma". Gênero não conta como erro."""
    if LINGUA == "en":  # shortcut: só anos de 2020 a 2029; ampliar quando um roteiro em inglês tiver outros números
        return re.sub(r"\b202(\d)\b", lambda k: "twenty twenty " + "_ one two three four five six seven eight nine".split()[int(k[1])], t.lower())
    t = re.sub(r"\d+", lambda k: extenso(int(k[0])) if int(k[0]) < 10 ** 6 else k[0], t.lower())
    return re.sub(r"(\w+ent)as\b(?= e| )", r"\1os", re.sub(r"\buma\b", "um", re.sub(r"\bduas\b", "dois", t)))


assert extenso(2029) == "dois mil e vinte e nove" and extenso(501) == "quinhentos e um" and extenso(1100) == "mil e cem"
assert numeros("501 mensagens") == numeros("quinhentas e uma mensagens")


def escolher(fichas):
    """A leitura inteira com menos problemas é a base; um bloco só troca se outro for claramente melhor."""
    ruim = lambda f: 4 * len(f["defeitos"]) + max(0, f["arrasto"] - 1.5)
    base = min(fichas, key=lambda F: sum(map(ruim, F)))
    alvo = np.mean([f["timbre"] for f in base[1:] or base], 0)
    longe = lambda f: float(np.sqrt(((f["timbre"] - alvo) ** 2).mean()))
    return [min((F[k] for F in fichas), key=lambda f, k=k: ruim(f) + max(0, longe(f) - longe(base[k])) / 1.5
                + abs(12 * np.log2(f["tom"] / base[k]["tom"])) / 3 + (0 if f is base[k] else 1)) for k in range(len(base))]


def montar(escolhidas, pausa=(.5, .9)):
    """Emenda no meio do silêncio; a pausa entre blocos é a da própria leitura, dentro da faixa."""
    import librosa
    ondas, partes, T, t = {}, [], [], 0.
    for k, f in enumerate(escolhidas):
        if f["arq"] not in ondas:
            ondas[f["arq"]] = librosa.load(f["arq"], sr=SR)[0]
        x = ondas[f["arq"]]
        dep = float(np.clip(f["w"][-1][3], *pausa)) if k + 1 < len(escolhidas) else .4
        a, z = max(0., f["a"] - .08), min(len(x) / SR, f["f"] + min(.3, max(.1, f["w"][-1][3] - .1)))
        y = x[int(a * SR):int(z * SR)].copy()
        q = np.sort((y[:len(y) // 1440 * 1440].reshape(-1, 1440) ** 2).mean(1))
        y *= .1 / np.sqrt(q[len(q) // 3:].mean())
        y[:960] *= np.linspace(0, 1, 960)
        y[-4800:] *= np.linspace(1, 0, len(y[-4800:]))
        partes.append((t, y))
        T.append(t - a)
        t += f["f"] - a + dep - .08
    x = np.zeros(int(max(t0 * SR + len(y) for t0, y in partes)) + 1)
    for t0, y in partes:
        x[int(t0 * SR):int(t0 * SR) + len(y)] += y
    return x / abs(x).max() * .8, T


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("roteiro", type=Path)
    p.add_argument("--rodadas", type=int, default=4)
    p.add_argument("--voz")
    p.add_argument("--lingua", choices=("pt", "en"), default="pt")
    a = p.parse_args()
    LINGUA = a.lingua
    a.voz = a.voz or {"pt": "Thiago", "en": "Rupert"}[LINGUA]
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, str(MOD / "narrador" / "codigo"))  # a versão do transformers que conhece este modelo
    R = json.loads(a.roteiro.read_text(encoding="utf-8"))
    B = [r.get("dito", r["fala"]).split() for r in R]
    for b, r in zip(B, R):
        assert len(b) == len(r["fala"].split()), f'"dito" precisa ter o mesmo número de palavras que "fala": {r["fala"]}'
    falado = [[p.replace("-", " ") for p in b] for b in B]
    takes = gravar(falado, a.voz, a.rodadas, a.roteiro.parent / "tomadas")
    fichas = [julgar(t, falado) for t in takes]
    E = escolher(fichas)
    som, T = montar(E)
    saida = []
    for r, f, t in zip(R, E, T):
        w = [[p, round(k[0] + t, 3), round(k[1] + t, 3)] for p, k in zip(r["fala"].split(), f["w"])]
        saida.append({"bloco": r["bloco"], "ini": w[0][1], "fim": w[-1][2], "palavras": w})
        print(f"{r['bloco']}: {f['arq'].stem}  tom {f['tom']:.0f} Hz  ", "; ".join(f["defeitos"]) or "limpo")
    sf.write(a.roteiro.with_name("narracao.wav"), som, SR, subtype="PCM_16")
    a.roteiro.with_name("narracao.json").write_text(json.dumps(saida, ensure_ascii=False), encoding="utf-8")
    ruins = sum(bool(f["defeitos"]) for f in E)
    print(f"pronto: {len(som) / SR:.1f} s" + (f"; {ruins} bloco(s) com defeito: rode com mais --rodadas" if ruins else ", nenhum defeito medido"))
