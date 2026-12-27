# Imagem

## Estilo que funcionou

- **Opium Bird:** imagens originais do meme em cinza frio e contraste alto, neve, neblina, vinheta, grão. Vermelho em uma coisa só (2027). Times Bold enorme, em minúsculas, como jornal.
- **Floresta Negra:** gravura em papel, tudo desenhado em código, transições ligadas pela forma.
- Um estilo por vídeo. Tudo o que entra é convertido para ele.

## Dar vida a uma imagem parada

`foto()`, no `video.py` do Opium Bird: figura separada do fundo, câmera com profundidade, vento nas penas, respiração, cabeça que inclina, bico que vira, piscada. Mais neve e neblina na frente. Ele pediu **imagens reais e com movimento, não só paradas**; misture com trechos de vídeo de verdade.

Preparar (exemplos em `ferramentas/receitas-de-imagem/`, na ordem em que foram usados):

1. `limpa.py`: mediana de ~10 quadros alinhados tira poeira e grão do vídeo de origem.
2. `recorta.py`: separa ave e pessoa por pontos. Escuros e ombros falham: ponha mais pontos. `tapa.py` fecha furos.
3. `fundos.py`: refaz o fundo sem a figura. `chao.py` continua o chão para baixo.
4. `sobe.py`: amplia vídeo 4x (~4 s por quadro na RTX 3050). `parede.py`: 25 clipes na mesma tela.
5. `retoque.py`: tira manchas. Sempre olhe rosto, bico e céu de perto: a ampliação aumenta os defeitos.

São receitas daquele vídeo: adapte nomes, tempos e pontos.

## Texto

- Aparece palavra por palavra, junto da voz (`fala()`), 2 a 4 palavras por linha.
- Não cobre rosto nem olhos. Sombra escura quando o fundo é claro.
- Letras não podem se encostar.

## Transições

Cortes secos, ou ligadas por ideia: entrar na pupila, entrar no número, a pálpebra de quem assiste piscando. Nada da cena anterior pode sobrar.

## Armadilhas técnicas

- `cv2.imread`, `imwrite` e `VideoCapture` falham em caminho com acento. Use `np.fromfile` + `imdecode`, `imencode().tofile()`, e caminho relativo para vídeo.
- `cv2.remap` exige mapas `float32`.
- Clipes para uso quadro a quadro: `-g 1` (todo quadro é chave).
- Grão novo a cada quadro quase triplica o arquivo. Troque a cada dois, com crf 23.
- Clipe mais curto que a cena congela no fim: ajuste a velocidade.
- 6 processos no render; `OPENBLAS_NUM_THREADS=1`, senão falta memória.
- Laço: neve, neblina e balanço têm de fechar o ciclo em `TOTAL`.
