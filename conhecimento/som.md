# Som

## Voz

- Rupert e Thiago falam no tom natural deles (96–112 Hz medidos). **Não engrosse por processamento**: soa "humana, mas com filtro".
- Ritmo aprovado em inglês: 2,6 a 2,9 palavras por segundo, já com as pausas.
- Não gere frase por frase: leituras inteiras dão entonação contínua. O `narrar.py` já faz isso e reprova o que mede mal.
- `sem_chiado()` (`roteiros/floresta/audio.py`) segura os "s", que nesta voz saem fortes.
- As duas primeiras frases e a última ficam secas, sem música por baixo: é onde o laço emenda.

## Música

- Entra na **primeira nota real** da faixa, ~0,24 s depois da primeira frase. Começar pelo meio dela foi rejeitado na hora.
- Entra e sai só em pausa. Corte antes da palavra importante, diga a palavra no silêncio, volte no susto.
- Ao voltar, comece no início de um compasso.
- Não estique, não reforce com distorção, não crie grave artificial: ele ouve como "borrado".
- Abaixe a faixa da voz (250–5000 Hz) enquanto há fala, e menos os extremos. No Opium Bird: 70% nessa faixa, 45% no grave e no agudo.
- Música quase toda grave some no celular. Meça acima de 250 Hz. Lá: grave ×0,75 e o resto ×2, limpo, sem harmônicos.
- Se a introdução é bem mais baixa que o resto, suba com ganho simples (+5 dB) e devolva aos poucos antes da batida.
- Folga entre fala e música na faixa do celular: 10 a 19 dB funcionou.

## Mixagem

- Um ganho único até **-14 LUFS**, depois `alimiter=limit=0.8:level=false:latency=true`. Normalizador automático faz a música respirar.
- Efeitos: poucos e graves (o "baque" nos sustos). `tanh` só nos efeitos, nunca na voz ou na música.
- 3 ms de rampa nas pontas do arquivo: sem isso o AAC estala na emenda.
- Duração total múltipla de 1/8 s, para caber exata em quadros.
- Últimos 1,5 s: zero absoluto.
- Ataque brusco medido nem sempre é defeito: confira se está na voz ou na música original antes de "consertar".

## Já causou reprovação

Música embolada com a voz; som "borrado"; música voltando fora do compasso; pausa longa de reticências no meio da frase; última frase sem cara de fim; voz fina, grave demais, arrastada ou com sotaque.
