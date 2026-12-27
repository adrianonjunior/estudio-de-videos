"""Baixa os modelos de IA (7,7 GB) da fonte oficial, em versão fixa, e confere o SHA-256 de cada arquivo antes de usar.

uv run baixar_modelos.py              tudo
uv run baixar_modelos.py narrador alinhamento-en   só alguns grupos: narrador, alinhamento-en, alinhamento-pt, whisper-turbo, foto, seed-vc, supertonic
Se a internet cair, rode de novo: o que já está certo é pulado e o download continua de onde parou.
"""
import concurrent.futures as cf
import hashlib
import json
import struct
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parent


def confere(p, sha):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while c := f.read(1 << 22):
            h.update(c)
    return h.hexdigest() == sha


def pede(url, de, ate=""):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python", "Range": f"bytes={de}-{ate}"}), timeout=60)


def baixa(url, p, total):
    for _ in range(40):
        ja = p.stat().st_size if p.exists() else 0
        if ja >= total:
            return
        try:
            with pede(url, ja) as r, open(p, "ab" if r.status == 206 else "wb") as f:
                while c := r.read(1 << 20):
                    f.write(c)
        except OSError as e:
            print("  a internet falhou, tentando de novo:", type(e).__name__, flush=True)
            time.sleep(3)


def baixa_codificador(url, p, total):
    """O conversor de voz só usa metade do whisper-small: pega apenas os tensores do codificador (350 MB em vez de 967)."""
    def pega(a, b):
        for _ in range(30):
            try:
                with pede(url, a, b - 1) as r:
                    d = r.read()
                if len(d) == b - a:
                    return d
            except OSError:
                pass
            time.sleep(2)
        raise SystemExit("não consegui baixar " + url)

    n = struct.unpack("<Q", pega(0, 8))[0]
    cab, base = json.loads(pega(8, 8 + n)), 8 + n
    blocos = []
    for (a, b), k in sorted((v["data_offsets"], k) for k, v in cab.items() if k.startswith("model.encoder.")):
        if blocos and blocos[-1][1] == a and b - blocos[-1][0] < 4e6:
            blocos[-1][1] = b
            blocos[-1][2].append((a, b, k))
        else:
            blocos.append([a, b, [(a, b, k)]])
    with cf.ThreadPoolExecutor(4) as t:
        dados = list(t.map(lambda q: pega(base + q[0], base + q[1]), blocos))
    novo, corpo, pos = {}, [], 0
    for (a0, _, l), d in zip(blocos, dados):
        for a, b, k in l:
            novo[k] = dict(dtype=cab[k]["dtype"], shape=cab[k]["shape"], data_offsets=[pos, pos + b - a])
            corpo.append(d[a - a0:b - a0])
            pos += b - a
    h = json.dumps(novo).encode()
    h += b" " * (-len(h) % 8)
    p.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(corpo))


def um(m):
    p = RAIZ / m["arquivo"]
    if p.exists() and p.stat().st_size == m["bytes"] and confere(p, m["sha256"]):
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".parte")
    if m["bytes"] > 1e7:
        print(f"baixando {m['arquivo']} ({m['bytes'] / 1e6:.0f} MB)", flush=True)
    if m["url"].startswith("codificador:"):
        baixa_codificador(m["url"].split(":", 1)[1], tmp, m["bytes"])
    else:
        baixa(m["url"], tmp, m["bytes"])
    if not tmp.exists() or not confere(tmp, m["sha256"]):
        tmp.unlink(missing_ok=True)
        raise SystemExit(f"PARE: {m['arquivo']} chegou diferente do original auditado. Não use; rode de novo e, se repetir, investigue.")
    tmp.replace(p)


if __name__ == "__main__":
    L = json.loads((RAIZ / "modelos.json").read_text(encoding="utf-8"))
    quero = set(sys.argv[1:]) or {m["grupo"] for m in L}
    if quero - {m["grupo"] for m in L}:
        raise SystemExit(__doc__)
    for z in sorted((RAIZ / "terceiros").glob("*-codigo.zip")):  # código já auditado e ajustado, vem no repositório
        if z.name.removesuffix("-codigo.zip") in quero:
            zipfile.ZipFile(z).extractall(RAIZ)
    with cf.ThreadPoolExecutor(3) as t:
        list(t.map(um, [m for m in L if m["grupo"] in quero]))
    print("modelos prontos:", ", ".join(sorted(quero)))
