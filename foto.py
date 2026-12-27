"""Prepara uma imagem real para entrar na animação. Tudo local, sem internet.

uv run foto.py imagem.png pasta_saida --dentro "340,150 340,300 237,337 462,312" --fora "294,612"
    --dentro / --fora   pontos x,y da imagem que são / não são o personagem (um em cada parte: cabeça, peito, cada braço, pernas)
    --caixa x0,y0,x1,y1 opcional: retângulo em volta dele

Sai, tudo alinhado ponto a ponto e 4x maior:
    foto.png      a imagem ampliada              recorte.png   onde está o personagem (branco)
    fundo.png     a cena sem ele                 gravura.png   o desenho dele no nosso estilo (branco no preto)
"""
import argparse
import os
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

M = Path(__file__).resolve().parent / "modelos" / "foto"
G = 4  # ampliação do modelo
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class _Denso(nn.Module):
    def __init__(self, n=64, g=32):
        super().__init__()
        for k in range(5):
            setattr(self, f"conv{k + 1}", nn.Conv2d(n + k * g, g if k < 4 else n, 3, 1, 1))

    def forward(self, x):
        y = [x]
        for k in range(1, 5):
            y.append(F.leaky_relu(getattr(self, f"conv{k}")(torch.cat(y, 1)), .2))
        return self.conv5(torch.cat(y, 1)) * .2 + x


class _Bloco(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = _Denso(), _Denso(), _Denso()

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * .2 + x


class _Amplia(nn.Module):
    """A rede do Real-ESRGAN x4plus."""

    def __init__(self):
        super().__init__()
        c = lambda a, b: nn.Conv2d(a, b, 3, 1, 1)
        self.conv_first, self.body, self.conv_body = c(3, 64), nn.Sequential(*[_Bloco() for _ in range(23)]), c(64, 64)
        self.conv_up1, self.conv_up2, self.conv_hr, self.conv_last = c(64, 64), c(64, 64), c(64, 64), c(64, 3)

    def forward(self, x):
        a = self.conv_first(x)
        a = a + self.conv_body(self.body(a))
        for f in (self.conv_up1, self.conv_up2):
            a = F.leaky_relu(f(F.interpolate(a, scale_factor=2)), .2)
        return self.conv_last(F.leaky_relu(self.conv_hr(a), .2))


def ampliar(a, lado=192, m=16):
    """RGB uint8 -> 4x. Em ladrilhos com sobra de m pontos, para caber na placa e não aparecer emenda."""
    rede = _Amplia()
    rede.load_state_dict(torch.load(M / "RealESRGAN_x4plus.pth", map_location="cpu", weights_only=True)["params_ema"])
    rede = rede.eval().to(DEV)
    x = F.pad(torch.from_numpy(a.copy()).permute(2, 0, 1)[None].float().to(DEV) / 255, (m, m, m, m), "reflect")
    y = np.zeros((a.shape[0] * G, a.shape[1] * G, 3), np.uint8)
    for i in range(0, a.shape[0], lado):
        for j in range(0, a.shape[1], lado):
            h, w = min(lado, a.shape[0] - i), min(lado, a.shape[1] - j)
            with torch.no_grad(), torch.autocast(DEV, torch.float16, enabled=DEV == "cuda"):
                q = rede(x[:, :, i:i + h + 2 * m, j:j + w + 2 * m])[0, :, m * G:(m + h) * G, m * G:(m + w) * G]
            y[i * G:(i + h) * G, j * G:(j + w) * G] = (q.float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    return y


def recortar(a, dentro, fora, caixa=None):
    """Máscara 0..1 do personagem, no tamanho da imagem original."""
    from transformers import Sam2Model, Sam2Processor
    p, r = Sam2Processor.from_pretrained(str(M / "recorte")), Sam2Model.from_pretrained(str(M / "recorte")).eval().to(DEV)
    q = p(images=a, input_points=[[dentro + fora]], input_labels=[[[1] * len(dentro) + [0] * len(fora)]], input_boxes=[[caixa]] if caixa else None, return_tensors="pt").to(DEV)
    with torch.no_grad():
        s = r(**q, multimask_output=False)
    return torch.sigmoid(p.post_process_masks(s.pred_masks.cpu(), q["original_sizes"].cpu(), binarize=False)[0][0, 0]).numpy()


def gravura(a, traco=4.5, luz=.42):
    """Foto -> linhas e manchas brancas no preto. traco = grossura da linha; luz = quanto precisa brilhar para virar branco."""
    for _ in range(3):
        a = cv2.bilateralFilter(a, 9, 22, 9)
    b = cv2.createCLAHE(3., (12, 9)).apply(cv2.cvtColor(a, cv2.COLOR_RGB2LAB)[..., 0]).astype(np.float32) / 255
    d = 15 * cv2.GaussianBlur(b, (0, 0), traco) - 14 * cv2.GaussianBlur(b, (0, 0), traco * 1.6)
    d = np.clip(1 + np.tanh(12 * (d - luz)) * (d < luz), 0, 1)
    for _ in range(2):  # tira as pintinhas soltas: as brancas, depois as pretas
        n, r, info, _ = cv2.connectedComponentsWithStats((d > .5).astype(np.uint8))
        d = 1 - np.where((info[:, 4] > 60 * traco)[r] | (r == 0), d, 0)
    return (d * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("imagem", type=Path)
    ap.add_argument("saida", type=Path)
    ap.add_argument("--dentro", required=True)
    ap.add_argument("--fora", default="")
    ap.add_argument("--caixa")
    o = ap.parse_args()
    pts = lambda s: [[float(v) for v in p.split(",")] for p in s.split()]
    a = cv2.imdecode(np.fromfile(o.imagem, np.uint8), cv2.IMREAD_COLOR)  # imread não abre caminho com acento
    assert a is not None, f"não consegui abrir {o.imagem}"
    a = a[..., ::-1].copy()
    m = recortar(a, pts(o.dentro), pts(o.fora), pts(o.caixa)[0] if o.caixa else None)
    g = ampliar(a)
    h, w = g.shape[:2]
    dura = cv2.dilate((m > .3).astype(np.uint8), np.ones((9, 9)))
    fundo = cv2.inpaint(a[..., ::-1].copy(), dura, 9, cv2.INPAINT_TELEA)[..., ::-1]
    k = cv2.GaussianBlur(dura.astype(np.float32), (0, 0), 3)[..., None]
    fundo = fundo * (1 - k) + cv2.GaussianBlur(fundo, (0, 0), 6) * k
    grande = lambda x: cv2.resize(x, (w, h), interpolation=cv2.INTER_CUBIC)
    m = cv2.ximgproc.guidedFilter(g, grande(m.astype(np.float32)), 12, 60.) if hasattr(cv2, "ximgproc") else cv2.GaussianBlur(grande(m.astype(np.float32)), (0, 0), 2)
    m = np.clip((m - .35) / .3, 0, 1)
    o.saida.mkdir(parents=True, exist_ok=True)
    for nome, x in (("foto", g), ("fundo", np.clip(grande(fundo.astype(np.float32)), 0, 255)), ("recorte", m * 255), ("gravura", gravura(g))):
        x = x.astype(np.uint8)
        cv2.imencode(".png", x[..., ::-1] if x.ndim == 3 else x)[1].tofile(o.saida / f"{nome}.png")
    print("pronto:", o.saida, f"{w}x{h}")


if __name__ == "__main__":
    main()
