# Instala tudo num Windows limpo. Pode rodar de novo quantas vezes quiser.
#   powershell -ExecutionPolicy Bypass -File instalar.ps1
#   powershell -ExecutionPolicy Bypass -File instalar.ps1 -ComVideos     (baixa tambem os videos aprovados)
param([switch]$ComVideos)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = '1'
function Update-Path { $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User') + ';' + $env:Path }
function Install-Falta($cmd, $id) {
    if (Get-Command $cmd -ErrorAction SilentlyContinue) { return }
    Write-Host "Instalando $id..."
    winget install --id $id -e --source winget --accept-source-agreements --accept-package-agreements
    Update-Path
    if (-not (Get-Command $cmd -ErrorAction SilentlyContinue)) { throw "$cmd foi instalado mas o terminal ainda nao o enxerga. Feche, abra de novo e rode instalar.ps1 outra vez." }
}
function Test-Passo($nome) { if ($LASTEXITCODE -ne 0) { throw "Falhou: $nome" } }
Install-Falta 'uv' 'astral-sh.uv'
Install-Falta 'ffmpeg' 'Gyan.FFmpeg'
uv sync --locked; Test-Passo 'bibliotecas do Python'
uv run baixar_modelos.py; Test-Passo 'modelos'
if ($ComVideos) {
    Install-Falta 'gh' 'GitHub.cli'
    gh release download aprovados --dir saida --skip-existing; Test-Passo 'videos aprovados (rode gh auth login antes)'
}
uv run teste.py; Test-Passo 'teste'
uv run verificar.py; Test-Passo 'verificacao'
