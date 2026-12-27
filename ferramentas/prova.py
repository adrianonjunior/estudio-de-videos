"""Mostra quadros soltos de um vídeo antes de renderizar tudo, com a área livre do Reels marcada em verde.

uv run ferramentas/prova.py roteiros/opium-bird prova.jpg 6 330 "T0+.5" "P('b2',8)+.35" "SURGE+.6" "TOTAL-.05"
    pasta do roteiro, imagem de saída, colunas, largura de cada quadro, e os instantes: número ou expressão com os nomes do video.py
O video.py precisa ter quadro(n) e FPS, como o do opium-bird.
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np


def um(a):
    pasta, e = a
    os.chdir(pasta)
    sys.path.insert(0, pasta)
    import video as V
    t = eval(e, vars(V))
    return t, V.quadro(int(round(t * V.FPS)))[..., ::-1].copy()


if __name__ == "__main__":
    if len(sys.argv) < 6:
        raise SystemExit(__doc__)
    pasta, saida, col, larg = str(Path(sys.argv[1]).resolve()), Path(sys.argv[2]).resolve(), int(sys.argv[3]), int(sys.argv[4])
    E = sys.argv[5:]
    with Pool(min(6, len(E))) as p:
        R = p.map(um, [(pasta, e) for e in E], chunksize=1)
    I = []
    for t, q in R:
        cv2.rectangle(q, (120, 380), (960, 1330), (0, 200, 0), 1)
        q = cv2.resize(q, (larg, larg * 16 // 9), interpolation=cv2.INTER_AREA)
        cv2.putText(q, f"{t:.2f}", (6, 20), 0, .55, (0, 0, 255), 2)
        I.append(q)
    while len(I) % col:
        I.append(np.zeros_like(I[0]))
    cv2.imencode(".jpg", np.vstack([np.hstack(I[k:k + col]) for k in range(0, len(I), col)]))[1].tofile(saida)
    print("pronto", saida)
