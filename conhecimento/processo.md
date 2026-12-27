# Do pedido ao vídeo

1. **Perguntas.** Só as que mudam o trabalho: tema, língua, música, prazo ou frase final. Todas juntas, uma vez.
2. **Pesquisa.** Fatos em pelo menos duas fontes, com links. Separe o que é fato do que é lenda, e não afirme a lenda como fato. Junte o material visual: a origem de verdade do assunto primeiro. `uvx yt-dlp@2026.11.23 "link"` baixa vídeo e música; guarde o autor de cada um para os créditos.
3. **Roteiro sem segundos.** Um `roteiro.json` com blocos (veja `roteiros/opium-bird/roteiro.json`). O que funcionou:
   - 1ª frase: uma provocação que só o vídeo explica ("You're not supposed to understand this yet.").
   - Contexto concreto → estranhamento → pergunta → virada → última frase que devolve ao começo.
   - Uma imagem escondida desde o primeiro quadro, revelada na virada, faz a pessoa ver de novo.
   - Frases curtas. Vírgula, ponto e reticências são pausas de verdade para o narrador. Se uma frase sai ruim, reescreva a frase.
   - Fala natural, porém correta: "está", não "tá". Uma pergunta tem de soar como pergunta.
4. **Voz.** `uv run narrar.py roteiros/x/roteiro.json --lingua en`. Todos os blocos precisam sair "limpo"; senão, `--rodadas 8` ou reescreva. Prefira um take só para o roteiro inteiro.
5. **Música.** `ferramentas/musica.py` mostra a primeira nota, onde a batida entra e os trechos cheios. Escolha os pontos de entrada olhando a tabela.
6. **Montagem.** Copie `roteiros/opium-bird/video.py`. No topo dele, `TRECHOS` define as pausas e `CORTE` amarra cada cena a uma palavra: `P(bloco, k)` é quando a palavra k começa, `FIM(bloco, k)` quando acaba.
7. **Provas.** `ferramentas/prova.py` nos instantes que importam: cada cena, cada transição, primeiro e último quadro. Olhe grande. Corrija antes de renderizar.
8. **Render.** `uv run roteiros/x/video.py`, em segundo plano (uns 10 minutos). `som` no fim do comando refaz só o som, em segundos.
9. **Revisão.** `ferramentas/conferir.py`, zero `[VER]` sem explicação, e olhar as folhas inteiras. Achou defeito: corrija e volte ao 7.
10. **Entrega.** O vídeo, a ideia em poucas linhas, o que foi medido, o que você não consegue garantir (você não ouve), créditos para colar, fontes e o melhor dia para postar, se o texto depender de data.

Sem teste não há entrega: ele percebe de ouvido e de olho qualquer detalhe solto, e já reprovou versões por um único defeito de som.
