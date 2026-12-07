# Dot-sourced by the scripts here (env.sh's twin): finds the glyd program and reads the variables these scripts took before they called glyd, each one
# said with what it is now.
#   $env:GLYD_BIN = PATH    the glyd program to use (default: glyd on the PATH, then %LOCALAPPDATA%\Glyd\glyd.exe, where Glyd's installer puts it)
# Earlier variables, still read:
#   $env:GLYD_QWEN = DIR    was the folder of Ibis's own engine; now GLYD_BIN = DIR\bin\glyd.exe where that file is there
#   $env:GLYD_CTX = N       is --context N
#   $env:GLYD_USERS = N     is --users N
#   $env:GLYD_GPUS = N      one card: is CUDA_VISIBLE_DEVICES = N. Two cards ('0,1'): the layers cut over them, which glyd serve does not do for this
#                           model yet; tools\serve.ps1 starts the earlier server (glyd-engine qwenserve) for that
#   $env:GLYD_HF = DIR      was the folder of links to the model; glyd finds the model in the Hugging Face cache by its name, so it is not read
function Alias-Note($t) { [Console]::Error.WriteLine("  $t") }
$Model = 'qwen3.8-flash-next'
$Glyd = $env:GLYD_BIN
if (-not $Glyd) {
    $own = if ($env:GLYD_QWEN) { Join-Path $env:GLYD_QWEN 'bin\glyd.exe' } else { '' }
    $home_ = Join-Path $(if ($env:GLYD_HOME) { $env:GLYD_HOME } else { Join-Path $env:LOCALAPPDATA 'Glyd' }) 'glyd.exe'
    $onPath = Get-Command glyd.exe -ErrorAction SilentlyContinue
    if ($own -and (Test-Path $own)) { $Glyd = $own; Alias-Note "GLYD_QWEN=$($env:GLYD_QWEN) is GLYD_BIN=$Glyd" }
    elseif ($onPath) { $Glyd = $onPath.Source }
    elseif (Test-Path $home_) { $Glyd = $home_ }
}
if ($env:GLYD_HF) { Alias-Note "GLYD_HF=$($env:GLYD_HF) is not read: glyd finds the model in the Hugging Face cache (HF_HUB_CACHE) by its name" }
function Need-Glyd { if (-not $Glyd -or -not (Test-Path $Glyd)) { throw 'glyd is not installed: run tools\install.ps1 (or set $env:GLYD_BIN to glyd.exe)' } }
# Whether this glyd runs the model by its name with its modes (a release after 0.36.2): an earlier one says the mode is no level.
function Knows-Modes {
    $prev = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    $out = (& $Glyd supports "${Model}:fast" 2>&1 | Out-String)
    $ErrorActionPreference = $prev
    return -not ($out -match 'is not a level|no such model name')
}
function Need-Modes {
    Need-Glyd
    if (-not (Knows-Modes)) { throw "$(& $Glyd --version | Select-Object -First 1) does not run $Model by its name yet: install a later Glyd (tools\install.ps1)" }
}
