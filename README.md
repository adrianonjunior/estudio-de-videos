# Estúdio de vídeos

Tudo para um agente (Claude Code ou outro) criar vídeos curtos no nível dos que já foram aprovados: regras, código, vozes, ferramentas de revisão e um instalador.

## No computador novo

1. Baixe o repositório: `gh repo clone adrianonjunior/estudio-de-videos`
2. Abra a pasta no Claude Code.
3. Peça: **"quero que você aja como esse repositório diz"** e diga o vídeo que você quer.

O agente lê o [AGENTS.md](AGENTS.md), instala o que faltar e segue as regras.

Para instalar você mesmo: `powershell -ExecutionPolicy Bypass -File instalar.ps1` (cerca de 7,7 GB de modelos, mais uns 5 GB de bibliotecas).

**Precisa de:** Windows 10 ou 11 e uns 20 GB livres. Para gravar narração nova com as vozes Rupert e Thiago, uma placa NVIDIA; foi testado com 6 GB de memória de vídeo.

**Mantenha privado.** Há aqui músicas e imagens de outras pessoas, que não podem ser redistribuídas sem permissão.

Os vídeos aprovados estão na área [Releases](../../releases). O manual de cada comando está no [LEIA-ME.md](LEIA-ME.md).
