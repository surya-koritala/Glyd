# Install Glyd for Ibis on Windows: glyd.exe (Glyd's engine linked into it), by Glyd's own installer (..\..\scripts\install.ps1, the one at
# https://getglyd.com/install.ps1). Windows 10/11 x64, an NVIDIA GPU (Ampere or newer). No admin rights; it installs under %LOCALAPPDATA%\Glyd and puts
# that folder on your user PATH.
#   powershell -ExecutionPolicy Bypass -File tools\install.ps1 [VERSION]
# VERSION: a Glyd release (default: the installer's own). The installer's variables apply ($env:GLYD_RELEASE_URL, $env:GLYD_HOME, $env:GLYD_NO_PATH).
param([string]$Version = '')
$ErrorActionPreference = 'Stop'
if (-not (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue)) { throw 'no nvidia-smi: an NVIDIA driver is needed' }
if ($Version -and $Version -ne 'latest') { $env:GLYD_VERSION = $Version.TrimStart('v') }
& (Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) 'scripts\install.ps1')
'installed. Next: tools\download.ps1, then tools\serve.ps1'
