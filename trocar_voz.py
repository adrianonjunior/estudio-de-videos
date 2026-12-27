"""Leva a sua leitura (ritmo, entonação, pronúncia) para a voz do narrador do canal. Tudo local, sem internet.

uv run trocar_voz.py gravacao.mp4 saida.wav      uma gravação inteira (vídeo ou áudio)
uv run trocar_voz.py pasta_de_falas pasta_saida  uma pasta de .wav, um por fala
    --voz narrador     timbre: um .wav de vozes/, sem a extensão
    --tomadas 4        quantas vezes gera cada fala; fica a que soa mais parecida, letra por letra, com a sua leitura
    --tom 103          altura média da voz em Hz (menor = mais grave; abaixo de 95 começa a soar artificial)
"""
import argparse
import difflib
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
COD, PESOS = AQUI / "modelos/seed-vc/codigo", "../pesos"  # relativo a COD: o conversor não lê direito caminho com acento
SR, SAI, MAX = 44100, 48000, 14  # o modelo enxerga 30 s por vez: 15 do timbre + 14 da fala


def partes(x, sr=SR):
    """[(início, fim)] em amostras, cada um com até MAX segundos, cortando sempre no meio de uma pausa."""
    q = np.sqrt((x[:len(x) // (sr // 100) * (sr // 100)].reshape(-1, sr // 100) ** 2).mean(1))  # 10 ms
    q = np.convolve(q, np.ones(20) / 20, "same")
    cortes = [0]
    while len(q) - cortes[-1] > MAX * 100:
        a = cortes[-1]
        cortes.append(a + MAX * 40 + int(q[a + MAX * 40:a + MAX * 100].argmin()))  # o ponto mais quieto entre 40% e 100% do limite
    k = [c * (sr // 100) for c in cortes] + [len(x)]
    return list(zip(k, k[1:]))


_x = np.ones(SR * 30)
_x[SR * 10:SR * 10 + SR // 2] = 0
_p = partes(_x)
assert _p[0][0] == 0 and _p[-1][1] == len(_x) and all(a[1] == b[0] for a, b in zip(_p, _p[1:])) and SR * 10 <= _p[0][1] <= SR * 10.5  # não perde nada e corta na pausa


def le(arq):
    return np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(arq), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("entrada", type=Path)
    a.add_argument("saida", type=Path)
    a.add_argument("--voz", default="narrador")
    a.add_argument("--tom", type=float, default=103)
    a.add_argument("--tomadas", type=int, default=4)
    a = a.parse_args()
    entrada, saida, timbre = a.entrada.resolve(), a.saida.resolve(), AQUI / "vozes" / f"{a.voz}.wav"
    assert timbre.exists(), f"não achei {timbre}; vozes disponíveis: {[v.stem for v in (AQUI / 'vozes').glob('*.wav')]}"
    pares = [(f, saida / f.name) for f in sorted(entrada.glob("*.wav"))] if entrada.is_dir() else [(entrada, saida)]
    assert pares, f"nenhum .wav em {entrada}"
    assert entrada != saida, "a saída precisa ser outra, para não apagar a sua gravação"
    (saida if entrada.is_dir() else saida.parent).mkdir(parents=True, exist_ok=True)

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")  # sem internet; pesos lidos só como números
    os.chdir(COD)
    sys.path.insert(0, ".")
    q = types.ModuleType("dac.nn.quantize")
    q.VectorQuantize = None  # o código importa e nunca usa
    mu = types.ModuleType("munch")
    mu.Munch = type("Munch", (dict,), {"__getattr__": dict.__getitem__})  # tudo o que o código usa desse pacote
    sys.modules.update({"dac": types.ModuleType("dac"), "dac.nn": types.ModuleType("dac.nn"), "dac.nn.quantize": q, "munch": mu})
    import librosa
    import soundfile as sf
    import torch
    import torchaudio
    import transformers
    transformers.logging.disable_progress_bar()
    transformers.logging.set_verbosity_error()  # avisa das partes do whisper que não usamos
    import inference
    import modules.flow_matching as fm
    fm.tqdm = lambda x, **k: x
    from modules.bigvgan.bigvgan import BigVGAN
    BigVGAN._from_pretrained.__func__.__kwdefaults__ = {"proxies": None, "resume_download": False, **(BigVGAN._from_pretrained.__func__.__kwdefaults__ or {})}  # o huggingface_hub novo não manda mais esses dois
    assert torch.cuda.is_available(), "precisa da placa de vídeo NVIDIA"
    inference.load_custom_model_from_hf = lambda repo, f="", config_filename=None: str(COD / f) if f == "campplus_cn_common.bin" else f"{PESOS}/{f}"
    yml = (COD / "configs/presets/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml").read_text("utf-8")
    Path(PESOS, "f0.yml").write_text(yml.replace("nvidia/bigvgan_v2_44khz_128band_512x", f"{PESOS}/bigvgan").replace("openai/whisper-small", f"{PESOS}/whisper-small"), "utf-8")
    modelo, sem, f0, voc, camp, mel, _ = inference.load_models(types.SimpleNamespace(
        fp16=True, f0_condition=True, config=f"{PESOS}/f0.yml", checkpoint=f"{PESOS}/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth"))
    dev = inference.device
    M = AQUI / "modelos/alinhamento-pt"
    ouvido, vocab = transformers.Wav2Vec2ForCTC.from_pretrained(str(M)).eval().to(dev).half(), json.loads((M / "vocab.json").read_text("utf-8"))
    vocab = {i: c for c, i in vocab.items() if len(c) == 1}

    def escuta(x):
        """As letras que se ouvem no áudio e a certeza média."""
        v = torchaudio.functional.resample(torch.from_numpy(x.copy()).float().to(dev), SR, 16000)
        p, k = ouvido(((v - v.mean()) / (v.std() + 1e-7))[None].half()).logits[0].float().softmax(-1).max(-1)
        k = torch.unique_consecutive(k).tolist()
        return "".join(vocab.get(i, "") for i in k), float(p.mean())

    def analisa(x):
        x = torch.from_numpy(x.copy()).float()[None].to(dev)
        x16 = torchaudio.functional.resample(x, SR, 16000)
        return x16, sem(x16), mel(x), torch.from_numpy(f0(x16[0], thred=.03)).to(dev)[None].float()

    def condicao(s, m, f):
        return modelo.length_regulator(s, ylens=torch.LongTensor([m.size(2)]).to(dev), n_quantizers=3, f0=f)[0]

    with torch.no_grad():
        r16, rs, rmel, rf = analisa(le(timbre)[:SR * 15])
        b = torchaudio.compliance.kaldi.fbank(r16, num_mel_bins=80, dither=0, sample_frequency=16000)
        estilo, rcond = camp((b - b.mean(0, keepdim=True))[None]), condicao(rs, rmel, rf)
        som = [le(f) for f, _ in pares]
        tons = np.concatenate([f0(torchaudio.functional.resample(torch.from_numpy(x[i:j].copy()), SR, 16000).to(dev), thred=.03) for x in som for i, j in partes(x)])
        assert (tons > 1).any(), "não achei voz na gravação"
        fator = a.tom / np.median(tons[tons > 1])  # o mesmo para tudo: preserva a melodia da leitura
        print(f"sua voz: {np.median(tons[tons > 1]):.0f} Hz -> {a.voz}: {a.tom:.0f} Hz")
        folga = int(.4 * SR)
        for x, (origem, destino) in zip(som, pares):
            y = np.zeros(len(x), np.float32)
            for i, j in partes(x):
                _, s, m, f = analisa(np.pad(x[i:j], folga))
                if (f > 1).sum() < 5:
                    continue  # sem voz: silêncio, clique
                tudo = torch.cat([rcond, condicao(s, m, torch.where(f > 1, f * fator, f))], 1)
                zs = []
                for k in range(a.tomadas):  # uma por vez: juntas não cabem em 6 GB e a placa se arrasta
                    torch.manual_seed(k)
                    with torch.autocast("cuda", torch.float16):
                        z = modelo.cfm.inference(tudo, torch.LongTensor([tudo.size(1)]).to(dev), rmel, estilo, None, 30, inference_cfg_rate=.7)[:, :, rmel.size(-1):]
                    zs.append(voc(z.float()).squeeze().cpu().numpy()[folga:folga + j - i])
                alvo = escuta(x[i:j])[0]
                notas = [(round(difflib.SequenceMatcher(None, alvo, l, autojunk=False).ratio(), 3), c) for l, c in map(escuta, zs)]
                z = zs[notas.index(max(notas))].copy()
                print(f"  {origem.stem} {i / SR:5.1f}s  tomadas:", " ".join(f"{q[0]:.2f}" for q in notas), "-> fica", notas.index(max(notas)) + 1, flush=True)
                n = min(220, len(z) // 2)
                z[:n] *= np.linspace(0, 1, n)
                z[-n:] *= np.linspace(1, 0, n)
                y[i:i + len(z)] = z
            y = librosa.resample(y, orig_sr=SR, target_sr=SAI)
            sf.write(destino, y * min(1, .97 / max(abs(y).max(), 1e-9)), SAI, subtype="PCM_16")
            print(origem.name, "->", destino, flush=True)


if __name__ == "__main__":
    main()
