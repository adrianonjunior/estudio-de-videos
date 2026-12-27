# Manual dos comandos

**Jeito mais fácil:** coloque os vídeos e a música em `entrada/` e peça ao Claude o que quer, por exemplo:
*"faz um Reels de 20 s com esses clipes, cortando na batida, com legenda amarela"*.
Ele escreve o roteiro, roda os comandos abaixo e deixa o resultado em `saida/`.

## Os 4 comandos

| Quero… | Comando |
|---|---|
| Transcrever a fala | `uv run editar.py transcrever "entrada/video.mp4"` |
| Ver as batidas da música | `uv run editar.py batidas "entrada/musica.mp3"` |
| Montar o vídeo pelo roteiro | `uv run editar.py montar roteiros/exemplo.toml` |
| Gravar a legenda no vídeo | `uv run editar.py legendar "saida/exemplo.mp4"` |

Ordem normal: **transcrever** (para achar os trechos bons) → escrever o **roteiro** → **montar** → **legendar**.

- **Roteiro:** é a lista de clipes, em ordem. Copie `roteiros/exemplo.toml`, que explica cada opção.
- **Corrigir a legenda:** edite o `.srt` em `saida/` e rode `legendar` de novo; ele usa o texto corrigido.
- **Mudar a legenda:** `--letras 12` (menos texto por vez), `--estilo "Fontname=Impact,Fontsize=18,PrimaryColour=&H00FFFF&"` (amarela).
- **Outro idioma:** `--idioma en` (baixa mais um modelo na primeira vez).

Os originais em `entrada/` nunca são alterados. Rodar de novo substitui o resultado anterior em `saida/`.

## Revisão

| Quero… | Comando |
|---|---|
| Ver quadros antes de renderizar | `uv run ferramentas/prova.py roteiros/opium-bird prova.jpg 6 330 "T0+.5" "SURGE+.6"` |
| Entender uma música | `uv run ferramentas/musica.py "entrada/musica.mp3" espectro.png` |
| Revisar o vídeo pronto | `uv run ferramentas/conferir.py saida/video.mp4 roteiros/x/roteiro.json --lingua en --musica 2.63` |
| Ver o que falta instalar | `uv run verificar.py` |

## Voz

**Narrador pronto:** escreva as falas em um `roteiro.json` (copie o de `roteiros/floresta/`) e rode:

`uv run narrar.py roteiros/floresta/roteiro.json`

Ele lê o roteiro inteiro 16 vezes, reprova o que mede mal (palavra errada, arrastada ou engolida, pausa fora de lugar, tom fora da faixa, fala sem melodia, pergunta que soa como afirmação), fica com a melhor leitura de cada bloco e grava `narracao.wav` e `narracao.json`.

- **Em inglês:** acrescente `--lingua en` (narrador Rupert).
- **Sobrou bloco com defeito?** Aumente: `--rodadas 8`. As leituras já feitas são aproveitadas.
- **Números:** no campo `"dito"`, escreva como se fala, com hífen (`dois-mil-e-oito`).
- **O texto manda na interpretação:** vírgula, ponto e reticências viram pausa. Se uma frase não sai boa, reescreva a frase.

**Ou você lê, e o narrador fala:** grave a leitura (celular ou OBS serve; sem música de fundo) e rode:

1. `uv run trocar_voz.py "gravacao.mp4" "voz.wav"` troca o timbre e mantém o seu ritmo e a sua entonação.
   `--tom 95` deixa mais grave, `--tom 112` mais leve; `--voz narrador-2` usa outro timbre de `vozes/`.
2. `uv run roteiros/floresta/tempos.py "voz.wav"` acha cada palavra e grava os mesmos dois arquivos. Para usar a sua própria voz, pule o passo 1.

- **As vozes são de IA** e não imitam ninguém. Não ponha ali a voz de outra pessoa sem autorização dela.
- **Aviso de IA:** ligue o rótulo de IA do Instagram ou escreva na legenda.

## Animação

`uv run roteiros/floresta/video.py` monta o vídeo. A voz manda no tempo: cada imagem entra na palavra dela e a música só entra e sai nas pausas.

**Versão para Reels (em pé, 1080 x 1920):** `uv run roteiros/floresta/reels.py pt` ou `en`.

- **Área livre:** texto e personagem ficam entre x 120 e 960 e y 380 e 1330 (`ZONA`, no `reels.py`). Fora disso o Instagram cobre com nome, botões e legenda. As letras se ajustam sozinhas a essa largura.
- **Laço:** o vídeo acaba com 1,5 s de silêncio e a carta parada (`SILENCIO`, no `reels.py`), igual ao primeiro quadro. A música só entra depois da primeira frase, pelo começo verdadeiro dela.
- **Português guardado:** a versão aprovada está em `saida/guardados/`. Rodar `reels.py pt` cria outra em `saida/`, sem mexer nela.
- **Outra língua:** a narração em inglês está em `roteiros/floresta/ingles/`; as quebras de linha de cada tela, na tabela `T` do `reels.py`.

### Opium Bird

`uv run roteiros/opium-bird/video.py` monta `saida/opium-bird-reels.mp4`. Com `som` no fim do comando, refaz só o som.

- **Texto e voz:** `roteiros/opium-bird/roteiro.json`; para regravar, `uv run narrar.py roteiros/opium-bird/roteiro.json --lingua en`. As cenas seguem a voz sozinhas.
- **Música:** *LEMMiNO - Encounters*, licença CC BY-SA 4.0. Pode usar, até em vídeo que dá dinheiro, desde que o crédito vá na legenda e o vídeo aceite a mesma licença: `LEMMiNO - Encounters / https://www.youtube.com/watch?v=xdwWCl_5x2s / CC BY-SA 4.0`.
- **Imagens:** são dos criadores do meme, não nossas: Dre (@drevfx), LAAG, Latent Television, Pronounce Nectarine e Rafči389. Dê o crédito; o mais seguro é pedir permissão.
- **Prazo do final:** "one week from now" conta a partir do dia em que você publica.

**Pôr uma imagem real no nosso estilo:**

`uv run foto.py "imagem.png" pasta_saida --dentro "300,200 300,500" --fora "20,20"`

`--dentro` são pontos em cima do que você quer recortar, um em cada parte (cabeça, peito, cada braço, pernas; com poucos, ele corta só um pedaço); `--fora`, pontos do fundo (em pixels da imagem). Saem a foto ampliada 4x, o recorte, o fundo sem a figura e a versão em gravura. As duas versões têm o mesmo tamanho e se encaixam, então dá para trocar uma pela outra em qualquer transição.
Confira `recorte.png`: em partes muito escuras a borda pode sair falhada e pedir retoque.
Para mexer braços e cabeça, veja `roteiros/floresta/monstro.py`.

- **Imagem de outra pessoa:** confira se você pode usar antes de publicar.
- **Música:** só para teste. `musica-teste.m4a` é a prévia oficial (meio da música); `musica-inicio-teste.wav` é o começo, tirado do reel com a voz removida por IA. Para publicar, é preciso licenciar no Artlist e trocar os dois pelo arquivo original.

## Segurança

- `modelos/seed-vc` (o conversor de voz) foi lido antes de instalar e roda sem internet. O código é GPL-3.0: usar é livre, mas quem for **distribuir** este bot junto com ele tem de abrir o código.
- `modelos/narrador` (Zonos3-Mini e ZAC-1) e `modelos/foto` (SAM 2.1 e Real-ESRGAN) também foram lidos antes de usar e rodam sem internet. Licenças livres (Apache-2.0 e BSD-3).
- `modelos/alinhamento-en` (wav2vec2 da Meta, Apache-2.0) acha as palavras na narração em inglês; também roda sem internet.
- Versões travadas em `uv.lock`; o `uv` confere o hash de cada pacote.
- A estatística de uso do `pyannote-audio` (vem com o whisperX) está desligada em `editar.py`.
- O whisperX 3.8.6 exige `torch` 2.8, que tem falhas conhecidas ao abrir **modelos** adulterados.
  Não coloque modelos de origem desconhecida em `modelos/`. Vídeos e músicas não passam por esse caminho.
