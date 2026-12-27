# O gosto do dono

Em ordem de tempo: **o mais novo vale sobre o mais antigo**. As versões v1 a v5 citadas são rascunhos que levaram aos vídeos aprovados e não estão no repositório.

## Resumo do que está aprovado hoje

- Vozes: **Rupert** (inglês, a preferida) e **Thiago** (português).
- Estilo: mistério e terror, tema real contado com alma, frases curtas, final que fica na cabeça.
- Som: silêncio na primeira frase, música do começo dela, silêncios para dar tensão, 1,5 s mudo no fim.
- Imagem: material real do assunto, com movimento, tratado num estilo só; texto grande, poucas palavras por tela.

## Histórico

Nos vídeos curtos estilo "Multiple Horse Theory", o usuário aprovou (26/12/2026, vídeo Floresta Escura): gráficos com textura de impresso, transições ligadas por forma, silêncios na música para dar tensão, tema real com final forte em corte seco.

Rejeitou:
- Voz sintética sem entonação, com ritmo igual em todas as palavras ou sotaque de gringo. Quer voz grossa, com peso, cada palavra com seu tempo.
- Música que já começa "rodando" ou que volta fora do compasso depois de um silêncio.
- Começo com muita informação: abrir só com texto, depois entrar com ilustração.
- Gancho morno; ironia (por enquanto); cenário que parece só linhas.

Rodada de 26/12/2026 (noite), sobre a versão 2:
- Voz grave demais soa "humana, mas com filtro": não engrossar a voz por processamento (mudar tom, equalizar). Entonação vem antes de grossura.
- Texto formal: "estão", "olhe", "talvez" (não "tão", "olha", "vai ver"). Nomear a teoria logo no começo, em pergunta ("Você conhece a teoria da floresta negra?"), depois a parábola, depois a explicação.
- Pausa longa de reticências no meio da frase soou mal feita; pergunta tem que soar pergunta; a última frase tem que soar como fim.
- A música tem que ser do começo dela mesma, já no início do vídeo.
- Pediu uma carta viajando no espaço para o final (feita na v3).

Rodada de 26/12/2026 (fim da noite), sobre a versão 3:
- Destaque nítido fora da textura ("foco/desfoque"): testado e rejeitado, "ficou fora de lugar". Não voltar a ele.
- Voz só de texto (TTS) ficou com sotaque e palavras pouco naturais. Mandou uma leitura humana do roteiro como referência; "só de colocar uma voz humana já ajuda", mas não quer aquela voz: quer mais grave e mais profissional.
- Caminho da v4: leitura humana + conversão para timbre sintético de narrador (`trocar_voz.py`), perto de 107 Hz (v2 tinha ~88 Hz = grave demais; a leitura, ~135 Hz = clara demais).
- Pergunta em português do Brasil sobe na sílaba forte e cai depois; não exigir subida até o fim, nem esticar a última palavra.

Rodada de 27/12/2026, sobre a versão 4 (voz ainda "distante"; "o jeito de falar, o tempo, tudo é um conjunto"):
- Sincronizar cortes e fala com a batida: rejeitado, "mais atrapalha do que ajuda". A voz manda no tempo; a música só entra e sai nas pausas.
- Inglês é aceito se ficar muito melhor que o português.
- Quer que eu teste e reprove o áudio sozinho antes de mostrar; não mostrar versão com defeito já conhecido (arrastada, sotaque, grave ou fina demais, tempo ruim).
- Quer imagens reais convertidas para o estilo gravura, com movimento, e reveladas na forma real de modo impressionante (monstro da v5; `foto.py`).
- Caminho da v5: leituras inteiras do narrador sintético, escolhidas bloco a bloco por medida (`narrar.py`). Entregue em 27/12/2026 com teste em inglês à parte; falta o veredito dele, principalmente sobre o sotaque, que eu não consigo medir bem.

Rodada de 27/12/2026, sobre a versão 5 ("os 2 ficaram INFINITAMENTE melhor"):
- Vozes aprovadas: Thiago (português) e Rupert (inglês), as duas do `narrar.py`. Restam "pequenos detalhes" para depois.
- Pediu versão Reels nas duas línguas, sem o monstro ("vídeo original"). Escreveu "formato horizontal (estilo reels)", com imagem de 1080×1920: fiz em pé.
- Final em laço com o começo, no som e na imagem. Música só depois da primeira frase (impacto e curiosidade).
- Safe zone sempre: x 120–960, y 380–1330 em 1080×1920 (`reels.py`); a primeira, em y 290–1240, ele achou "pra cima" no celular.

Rodada de 27/12/2026, sobre os Reels:
- O inglês ficou "absurdamente melhor" que o português.
- A música tem que entrar pelo começo verdadeiro dela (pancada inicial), logo após a 1ª frase. Trocar por um trecho do meio foi rejeitado na hora ("começando tarde", "mal utilizada"), mesmo com o som mais limpo. Não mexer no arranjo aprovado para resolver outro defeito.
- Fim: 1,5 s de silêncio com a cartinha parada no lugar dela, para o recomeço passar despercebido.
- Transição limpa: nada pode sobrar da cena anterior. Objetos presos ao chão; chão cheio, sem raízes soltas.
- Começo e final dos Reels aprovados ("perfeito"): não mexer. Segue só com o inglês; a versão em português fica guardada em `saida/guardados/`.
- Música embolada com a voz ("call for help") foi reprovada: no meio do vídeo usar só a prévia oficial, com a faixa da voz aberta e sem reforço artificial. Pediu para não receber vídeo com problema de som pendente.
- Ele assiste no celular: conferir o som também acima de 250 Hz, porque o começo da música é quase só grave.

Floresta em inglês, versão final (27/12/2026): "finalmente, perfeito". É o padrão de qualidade dos próximos vídeos.

Pedido do segundo vídeo, Opium Bird (27/12/2026):
- Terror e mistério, em inglês, em laço, silêncio no começo e música só depois da primeira frase; final com prazo ("one week from now").
- Imagens reais do assunto, com movimento, não só desenhos meus. A busca das imagens é minha.
- Criação (roteiro, visual) fica comigo: ele só quer perguntas que valham a pena. Nunca escrever roteiro com segundos marcados.
- Música escolhida por ele: LEMMiNO - Encounters (CC BY-SA 4.0). Veredito: "isso ficou perfeito". O motor é `roteiros/opium-bird/video.py`.

**Why:** ele compara tudo com o vídeo do cavalo (@bogmanart) e percebe esses detalhes de ouvido.
**How to apply:** conferir esses pontos antes de entregar qualquer vídeo; dar opções de voz em áudio separado, porque eu não consigo ouvir. Identidade visual própria é plano dele para depois.
