# Qwen3.8-Flash-Next on Glyd in one command, on Windows: checks this computer, installs Glyd, downloads the model, asks two questions, then
# starts the chat page and the API. Run it again to start it next time (nothing is downloaded twice).
#   powershell -ExecutionPolicy Bypass -File setup.ps1        (or add -Yes for the defaults)
# What it runs is glyd: tools\install.ps1 (Glyd's installer), glyd pull qwen3.8-flash-next:MODE, glyd serve qwen3.8-flash-next:MODE.
param([switch]$Yes)
$ErrorActionPreference = 'Stop'
function Say($t) { Write-Host $t -ForegroundColor White }
function Ask($q, $d) { if ($Yes) { return $d }; $a = Read-Host "$q [$d]"; if ($a) { $a } else { $d } }

Say 'Ibis: Qwen3.8-Flash-Next (Hummingbird level) on your GPU'
if (-not (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue)) { throw 'No NVIDIA driver found (nvidia-smi). Install the NVIDIA driver 580 or newer, then run this again.' }
$gpu, $vram, $drv = (nvidia-smi.exe --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits | Select-Object -First 1) -split ',\s*'
$ram = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
$cache = if ($env:HF_HUB_CACHE) { $env:HF_HUB_CACHE } elseif ($env:HF_HOME) { $env:HF_HOME } else { $HOME }
$disk = [math]::Floor((Get-PSDrive ($cache.Substring(0, 1))).Free / 1GB)
"  GPU $gpu, $([math]::Round([int]$vram / 1024)) GB, driver $drv;  RAM $ram GiB;  free disk $disk GB"
if ([int]$vram -lt 15000) { '  Note: less than 16 GB on the GPU: fewer experts fit there (on a 16 GB card held to 12 GB, about 10% slower). Under 12 GB is untested.' }
if ($ram -lt 60) { '  Note: less than 64 GB of RAM: fast mode is the one to pick (precise''s experts do not fit in RAM and run about 40% slower); the first answer after a start is slower while experts load from the disk.' }
if ([int]($drv -split '\.')[0] -lt 580) { throw "The NVIDIA driver is $drv; 580 or newer is needed (nvidia.com/drivers), then run this again." }

# (Glyd, where it is not installed or is a release from before it ran this model by its name)
. (Join-Path $PSScriptRoot 'tools\env.ps1')
if (-not $Glyd -or -not (Test-Path $Glyd) -or -not (Knows-Modes)) {
    Say 'Installing Glyd (about 50 MB)'; & (Join-Path $PSScriptRoot 'tools\install.ps1')
    $env:GLYD_BIN = ''; . (Join-Path $PSScriptRoot 'tools\env.ps1')
}
Need-Modes
$def = if ($ram -lt 60) { 'fast' } else { 'precise' }
$mode = Ask 'Mode: precise (accurate, good for code; wants 64 GB of RAM), best (more accurate still, a little slower, 8 GB more to download; 64 GB of RAM) or fast (quicker answers, a smaller download)' $def
switch ($mode) { 'precise' { $gb = 82 } 'best' { $gb = 90 } 'fast' { $gb = 68 } default { throw 'Answer precise, best or fast.' } }
# (what is in the Hugging Face cache already is not downloaded again; a disk too small for what is missing is refused by glyd pull, in words)
Say "The model (about $gb GB where none of it is here yet; it resumes if it stops)"
& (Join-Path $PSScriptRoot 'tools\download.ps1') -Fast:($mode -eq 'fast') -Best:($mode -eq 'best')
if ($LASTEXITCODE) { throw 'the download stopped: run this again to resume it' }
$env:GLYD_CTX = Ask 'Context (tokens the model keeps in mind): 32768 is fastest; 65536, 131072 or 262144 hold more, with less room for the model on the GPU' $(if ($env:GLYD_CTX) { $env:GLYD_CTX } else { '32768' })
Say 'Starting: chat at http://127.0.0.1:8080/  |  API at http://127.0.0.1:8080/v1 (OpenAI and Anthropic)  |  Ctrl+C to stop'
# (the page is there once the model is loaded, about a minute: the browser opens then)
Start-Job { foreach ($i in 1..300) { try { Invoke-WebRequest -UseBasicParsing 'http://127.0.0.1:8080/' | Out-Null; break } catch { Start-Sleep 1 } }; Start-Process 'http://127.0.0.1:8080/' } | Out-Null
& (Join-Path $PSScriptRoot 'tools\serve.ps1') -Fast:($mode -eq 'fast') -Best:($mode -eq 'best') 8080
