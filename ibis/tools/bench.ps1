# How fast it is on this computer (bench.sh's twin): a short chat, then prompts of about 4K, 16K and 32K tokens, against the running server
# (tools\serve.ps1), with glyd bench. About 5 minutes; writes bench-report.json (glyd-bench/1: docs\bench.md), then prints one block to paste into an issue.
#   tools\bench.ps1 [URL]
param([string]$Url = 'http://127.0.0.1:8080')
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'env.ps1'); Need-Glyd
& $Glyd bench $Model --against $Url --loads 'short:1,4k:1,16k:1,32k:1' --runs 3 --max-tokens 256 --out bench-report.json | Tee-Object -FilePath bench-report.txt
if ($LASTEXITCODE) { exit $LASTEXITCODE }
$q = { param($f) (nvidia-smi.exe "--query-gpu=$f" --format=csv,noheader | Select-Object -First 1) }
$mode = try { (Invoke-RestMethod "$Url/v1/glyd/status").mode } catch { '?' }
''
'---- paste from here ----'
'```'
"GPU:     $(& $q 'name,memory.total')"
"Driver:  $(& $q 'driver_version')"
"PCIe:    now gen $(& $q 'pcie.link.gen.current') x$(& $q 'pcie.link.width.current'), max gen $(& $q 'pcie.link.gen.max') x$(& $q 'pcie.link.width.max')"
"CPU:     $((Get-CimInstance Win32_Processor | Select-Object -First 1).Name)"
"RAM:     $([math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)) GiB"
"OS:      $((Get-CimInstance Win32_OperatingSystem).Caption)"
"Mode:    $mode"
"Glyd:    $(& $Glyd --version | Select-Object -First 1), sha256 $((Get-FileHash -Algorithm SHA256 $Glyd).Hash.Substring(0, 12).ToLower())"
Get-Content bench-report.txt
'```'
'---- to here ----'
