# The chat page and the API (OpenAI and Anthropic) on http://127.0.0.1:PORT (default 8080): glyd serve qwen3.8-flash-next:MODE, with this folder's chat page.
#   powershell -ExecutionPolicy Bypass -File tools\serve.ps1 [-Fast | -Best] [PORT]   precise mode by default; -Fast or -Best serves those experts (downloaded on the first start)
#   $env:GLYD_CTX = 65536; tools\serve.ps1                                        the context in tokens (default 32768, up to 262144): glyd's --context
#   $env:GLYD_USERS = 2; tools\serve.ps1                                          requests answered at once (default 4, 1 to 64: as many as the card holds): glyd's --users
#   $env:GLYD_GPUS = '1'; tools\serve.ps1                                         the second card alone (default: the one with the most free memory): CUDA_VISIBLE_DEVICES
#   $env:GLYD_GPUS = '0,1'; tools\serve.ps1                                       cut the layers over two cards: the earlier server (glyd-engine qwenserve), which glyd serve does not replace for this yet
# Thinking is off unless a request asks for it, and a request that names no temperature gets 0.5 with min-p 0.1 (the model's own 1.0 ended long answers early).
param([switch]$Fast, [switch]$Best, [int]$Port = 8080)
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'env.ps1'); Need-Modes
$mode = if ($Fast) { 'fast' } elseif ($Best) { 'best' } else { 'precise' }
$ctx = if ($env:GLYD_CTX) { Alias-Note "GLYD_CTX=$($env:GLYD_CTX) is --context $($env:GLYD_CTX)"; $env:GLYD_CTX } else { '32768' }
$users = if ($env:GLYD_USERS) { Alias-Note "GLYD_USERS=$($env:GLYD_USERS) is --users $($env:GLYD_USERS)"; $env:GLYD_USERS } else { '4' }
if ($env:GLYD_GPUS -and $env:GLYD_GPUS.Contains(',')) {
    # (two cards: the earlier server, from the folders the earlier download made; see ..\README.md, "Two cards")
    Alias-Note "GLYD_GPUS=$($env:GLYD_GPUS) is glyd-engine qwenserve --gpus $($env:GLYD_GPUS) (glyd serve does not cut this model over two cards yet)"
    $engine = Join-Path (Split-Path -Parent $Glyd) 'glyd-engine.exe'
    $dir = if ($env:GLYD_HF) { $env:GLYD_HF } else { Join-Path $(if ($env:GLYD_QWEN) { $env:GLYD_QWEN } else { Join-Path $HOME '.glyd-qwen-3.8-flash' }) 'hf' }
    if ($Fast) { $pack = Join-Path $dir 'fast'; $f = @() }
    elseif ($Best) { $pack = Join-Path $dir 'best'; $f = @('--no-side', '--layout', 'i6', '--hi', 'i6') }
    else { $pack = Join-Path $dir 'precise'; $f = @('--precise', '--layout', 'i6', '--hi', 'i6') }
    if (-not $Fast -and (Test-Path "$pack-v2")) { $pack = "$pack-v2" }
    if (-not (Test-Path $engine) -or -not (Test-Path $pack)) { throw "two cards need glyd-engine.exe beside glyd.exe ($engine) and the model's folders in $dir (glyd-engine qwenget glyd/Qwen3.8-Flash-Next-hummingbird $dir)" }
    & $engine qwenserve (Join-Path $dir 'model') $pack @f --ctx $ctx --port $Port --page $PSScriptRoot --users $users --gpus $env:GLYD_GPUS
    exit $LASTEXITCODE
}
if ($env:GLYD_GPUS) { Alias-Note "GLYD_GPUS=$($env:GLYD_GPUS) is CUDA_VISIBLE_DEVICES=$($env:GLYD_GPUS)"; $env:CUDA_VISIBLE_DEVICES = $env:GLYD_GPUS }
& $Glyd serve "${Model}:$mode" --port $Port --context $ctx --users $users --page $PSScriptRoot --no-think --temperature 0.5 --min-p 0.1
exit $LASTEXITCODE
