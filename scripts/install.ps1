# Glyd's installer for Windows x86_64:   irm https://getglyd.com/install.ps1 | iex
#
# Installs glyd.exe (Glyd's engine linked in: `glyd run`, `serve`, `pull`, `fit`, `doctor`) and its GPU libraries (CUDA 13 and CUDA 12) from the release's zip, checked against the
# sha256 the release lists, under %LOCALAPPDATA%\Glyd, puts that folder on your user PATH, and ends with what `glyd doctor` finds, in short. No admin rights, no Python. It needs an NVIDIA GPU (Turing or
# newer) with driver 535 or newer (570 for Blackwell). The download is not code-signed (Windows SmartScreen may ask): docs/verify-releases.md says how to check it instead.
#
#   $env:GLYD_VERSION      the release to install (default below)
#   $env:GLYD_RELEASE_URL  a mirror (https://...) or a folder (C:\dir) holding glyd-engine-vX.Y.Z-windows-x86_64.zip and its .sha256, in place of the GitHub release's
#   $env:GLYD_HOME         the folder to install into (default %LOCALAPPDATA%\Glyd)
#   $env:GLYD_NO_PATH      1: leave the PATH alone
#   $env:GLYD_NO_START     1: end on the command to type. Else, with a person at the window, the install goes on with glyd run, which finds a model that fits this
#                          computer, says how large its download is and asks before it
#   $env:GLYD_VERBOSE      1: every step in full, as a log has it
#   -Uninstall             (or $env:GLYD_UNINSTALL = '1': a piped `irm ... | iex` takes no option) take out what this installer put in: the program, glyd-engine.exe, the engine's
#                          licence, credits (NOTICE-engine) and GPU libraries in the install folder, and the folder's entry on your user PATH. Models, the cache and the config file stay (it says where they are):
#                          & ([scriptblock]::Create((irm https://getglyd.com/install.ps1))) -Uninstall
#   $env:HTTPS_PROXY       curl.exe's own: a proxy (a company's certificate authority is the Windows certificate store's). With no network: GLYD_RELEASE_URL, a folder
#                          (docs/guide/src/corporate-networks.md)
param([switch]$Uninstall)
$ErrorActionPreference = 'Stop'
$GlydVersion = if ($env:GLYD_VERSION) { $env:GLYD_VERSION } else { '0.50.0' }
$Repo = 'https://github.com/surya-koritala/Glyd'

function Say($m) { Write-Host "==> $m" }
# A person at the window reads a few lines; a log (output or input that is no window) and GLYD_VERBOSE=1 have every step.
$Brief = -not [Console]::IsOutputRedirected -and -not [Console]::IsInputRedirected -and $env:GLYD_VERBOSE -ne '1'
function Step($m) { if (-not $Brief) { Say $m } }

if (-not [Environment]::Is64BitOperatingSystem) { throw 'Glyd for Windows needs a 64-bit Windows.' }
if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64' -and $env:PROCESSOR_ARCHITEW6432 -ne 'AMD64') { throw 'Glyd for Windows is built for x86_64 (an Arm PC is not supported yet).' }
$Home_ = if ($env:GLYD_HOME) { $env:GLYD_HOME } else { Join-Path $env:LOCALAPPDATA 'Glyd' }
$Name = "glyd-engine-v$GlydVersion-windows-x86_64"
$Base = if ($env:GLYD_RELEASE_URL) { $env:GLYD_RELEASE_URL.TrimEnd('\', '/') } else { "$Repo/releases/download/v$GlydVersion" }
# The user's PATH as it is written in the registry: its %NAMES% stay names, and its kind stays what it was ([Environment]'s own two calls write the names out).
function Get-UserPath {
    $k = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment')
    if (-not $k) { return '' }
    try { [string]$k.GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames) } finally { $k.Close() }
}
function Set-UserPath([string]$Value) {
    $k = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment')
    try {
        if (-not $Value) { $k.DeleteValue('Path', $false) }
        else { $k.SetValue('Path', $Value, $(if ($k.GetValueNames() -contains 'Path') { $k.GetValueKind('Path') } else { [Microsoft.Win32.RegistryValueKind]::ExpandString })) }
    }
    finally { $k.Close() }
    # (what is open is told that a variable changed: taking out one that is not there says so)
    [Environment]::SetEnvironmentVariable('GLYD_PATH_CHANGED', $null, 'User')
}
function Test-Home([string]$Entry) { [Environment]::ExpandEnvironmentVariables($Entry).TrimEnd('\') -eq $Home_.TrimEnd('\') }

# What the install below puts in, taken out again, and nothing else: the files this installer writes in the install folder (never the folder as a whole, and never with
# -Recurse: GLYD_HOME may be a folder that holds other programs), its entry on the user PATH, and the folder where it is then empty. What the models need stays: the Hub's
# downloads, Glyd's cache and the config file.
function Uninstall-Glyd {
    $ours = 'glyd.exe', 'glyd-engine.exe', 'glyd-tray.exe', 'LICENSE-engine', 'NOTICE-engine', 'libglyd_gpu_cuda13.dll', 'libglyd_gpu_cuda12.dll'
    $gone = @()
    $stuck = @()
    # (the background service first, where it is this folder's program that the task or the logon's Run key starts: left, it held glyd.exe, and the logon went on
    # starting a program that was gone. Another install's service is not touched)
    $exe = Join-Path $Home_ 'glyd.exe'
    $runs = @((Get-ItemProperty 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Run' -ErrorAction SilentlyContinue).GlydService,
        (Get-ScheduledTask -TaskName 'GlydService' -ErrorAction SilentlyContinue).Actions.Execute) | Where-Object { $_ }
    if ((Test-Path -LiteralPath $exe) -and ($runs | Where-Object { ([string]$_).TrimStart('"').StartsWith($exe, [StringComparison]::OrdinalIgnoreCase) })) {
        & $exe service uninstall | Out-Host
        if ($LASTEXITCODE -ne 0) { Write-Warning 'glyd service uninstall did not finish (above): the rest is removed.' }
        # (the service's program takes a moment to end after that, and a file that runs cannot be removed)
        foreach ($i in 1..30) {
            if (-not (Get-Process glyd -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $exe })) { break }
            Start-Sleep -Milliseconds 500
        }
    }
    foreach ($f in $ours) {
        # (and the file a running program was moved aside to: `.old`)
        foreach ($p in (Join-Path $Home_ $f), (Join-Path $Home_ "$f.old"), (Join-Path $Home_ "$f.new"), (Join-Path $Home_ "$f.writing")) {
            if (-not (Test-Path -LiteralPath $p)) { continue }
            try { Remove-Item -Force -LiteralPath $p; $gone += $p }
            catch { $stuck += $p }
        }
    }
    # (and glyd update's two folders beside the install folder, made by it and holding its files alone: NAME.previous, the build an update replaced, with its
    # glyd.exe; .NAME.update, its staging folder, with its lock file. Each is taken out whole only where it holds that file)
    $leaf = Split-Path -Leaf $Home_.TrimEnd('\')
    $beside = Split-Path -Parent $Home_.TrimEnd('\')
    $updates = @{ (Join-Path $beside "$leaf.previous") = 'glyd.exe'; (Join-Path $beside ".$leaf.update") = 'lock' }
    foreach ($d in $updates.Keys) {
        if (-not (Test-Path -LiteralPath (Join-Path $d $updates[$d]))) { continue }
        try { Remove-Item -Recurse -Force -LiteralPath $d; $gone += $d }
        catch { $stuck += $d }
    }
    $entries = @((Get-UserPath) -split ';')
    $rest = @($entries | Where-Object { -not (Test-Home $_) })
    if ($rest.Count -ne $entries.Count) {
        Set-UserPath ($rest -join ';')
        $gone += "$Home_ (on your user PATH)"
    }
    if ((Test-Path -LiteralPath $Home_) -and -not (Get-ChildItem -Force -LiteralPath $Home_ | Select-Object -First 1)) {
        Remove-Item -Force -LiteralPath $Home_
        $gone += $Home_
    }
    if ($gone.Count) { Say ('Removed: ' + ($gone -join ', ')) } else { Say "Nothing of this installer's is in ${Home_}: nothing to remove." }
    foreach ($p in $stuck) { Write-Warning "$p is in use (a glyd that is still running? Ctrl-C ends a server or a chat; then run this again) and was not removed." }
    $cache = if ($env:GLYD_CACHE) { $env:GLYD_CACHE } elseif ($env:XDG_CACHE_HOME) { Join-Path $env:XDG_CACHE_HOME 'glyd' } else { Join-Path $env:USERPROFILE '.cache\glyd' }
    $hub = if ($env:HF_HUB_CACHE) { $env:HF_HUB_CACHE } elseif ($env:HF_HOME) { Join-Path $env:HF_HOME 'hub' } else { Join-Path $env:USERPROFILE '.cache\huggingface\hub' }
    $configBase = if ($env:XDG_CONFIG_HOME) { $env:XDG_CONFIG_HOME } else { $env:APPDATA }
    Say "Kept: the models and the cache ($hub, $cache) and the config file ($(Join-Path $configBase 'glyd')). Delete those folders to free the space."
    $other = Get-Command glyd -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($other -and -not ([string]$other.Source).StartsWith($Home_, [StringComparison]::OrdinalIgnoreCase)) { Say "Another glyd is on your PATH: $($other.Source) (this installer did not make it)." }
}

if ($Uninstall -or $env:GLYD_UNINSTALL -eq '1') { Uninstall-Glyd }
else {
    $Tmp = Join-Path ([IO.Path]::GetTempPath()) "glyd-install-$([guid]::NewGuid().ToString('N'))"
    New-Item -ItemType Directory -Force $Tmp | Out-Null
    try {
        if ($Brief) { Say "Downloading Glyd $GlydVersion for Windows" }
        Step "Installing Glyd $GlydVersion for Windows x86_64 (the release's zip, checked against its sha256)"
        # From 0.42.0 the program without its GPU kernels, which come as a package for this computer's GPU (below; docs/backends.md); before it, all in one.
        $core = "glyd-core-v$GlydVersion-windows-x86_64"
        if (Test-Path -LiteralPath $Base) { if (Test-Path -LiteralPath (Join-Path $Base "$core.zip.sha256")) { $Name = $core } }
        else {
            curl.exe --proto '=https' --tlsv1.2 -fsSL --retry 3 -o (Join-Path $Tmp 'core.sha256') "$Base/$core.zip.sha256" 2>$null
            if ($LASTEXITCODE -eq 0) { $Name = $core }
        }
        foreach ($f in "$Name.zip", "$Name.zip.sha256") {
            $to = Join-Path $Tmp $f
            if (Test-Path -LiteralPath $Base) { Copy-Item -LiteralPath (Join-Path $Base $f) $to }
            else {
                curl.exe --proto '=https' --tlsv1.2 -fsSL --retry 3 -o $to "$Base/$f"
                if ($LASTEXITCODE) { throw "could not download $Base/${f}: check the network, and that release $GlydVersion has a Windows zip ($Repo/releases)." }
            }
        }
        $want = ((Get-Content -LiteralPath (Join-Path $Tmp "$Name.zip.sha256") -TotalCount 1) -split '\s+')[0].ToLower()
        # (.NET's own hash and unzip: Get-FileHash and Expand-Archive are not found in a Windows PowerShell that a program of PowerShell 7's has started, which hands
        # it the other one's folders of modules)
        $zip = Join-Path $Tmp "$Name.zip"
        $open = [IO.File]::OpenRead($zip); $sha = [Security.Cryptography.SHA256]::Create()
        try { $got = -join ($sha.ComputeHash($open) | ForEach-Object { $_.ToString('x2') }) } finally { $open.Dispose(); $sha.Dispose() }
        if (-not $want -or $got -ne $want) { throw "the download is not the file the release lists (its sha256 is $got, the release says '$want'). Run this again; if it happens again, tell the Glyd project." }
        [void][Reflection.Assembly]::LoadWithPartialName('System.IO.Compression.FileSystem')
        [IO.Compression.ZipFile]::ExtractToDirectory($zip, $Tmp)
        $src = Join-Path $Tmp $Name
        foreach ($f in 'glyd.exe', 'LICENSE') {
            if (-not (Test-Path -LiteralPath (Join-Path $src $f))) { throw "the zip is not laid out as this installer expects ($Name\$f is missing): run this again, or take it from $Repo/releases." }
        }
        New-Item -ItemType Directory -Force $Home_ | Out-Null
        # (a release before the engine took its kernels in holds the GPU library DLLs too; a later one, none)
        # (glyd-tray.exe: the icon that glyd tray shows, from 0.42.0)
        $files = @('glyd-tray.exe', 'libglyd_gpu_cuda13.dll', 'libglyd_gpu_cuda12.dll' | Where-Object { Test-Path -LiteralPath (Join-Path $src $_) }) + @('glyd.exe')
        # (all of them beside the old ones first, which takes seconds: an install over another that is cut off meanwhile has changed nothing)
        foreach ($f in $files) { Copy-Item -Force -LiteralPath (Join-Path $src $f) (Join-Path $Home_ "$f.new") }
        foreach ($f in $files) {
            # (a running glyd.exe cannot be overwritten: move it aside first)
            $dest = Join-Path $Home_ $f
            if (Test-Path -LiteralPath $dest) { Move-Item -Force -LiteralPath $dest "$dest.old" }
            Move-Item -Force -LiteralPath "$dest.new" $dest
            Remove-Item -Force -ErrorAction SilentlyContinue "$dest.old"
        }
        foreach ($f in 'glyd-tray.exe', 'libglyd_gpu_cuda13.dll', 'libglyd_gpu_cuda12.dll') { if ($files -notcontains $f) { Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $Home_ $f) } }
        Copy-Item -Force -LiteralPath (Join-Path $src 'LICENSE') (Join-Path $Home_ 'LICENSE-engine')
        # (the credits of others' work in the program: an earlier release's zip has none, and then the one a later release left here goes)
        if (Test-Path -LiteralPath (Join-Path $src 'NOTICE')) { Copy-Item -Force -LiteralPath (Join-Path $src 'NOTICE') (Join-Path $Home_ 'NOTICE-engine') }
        else { Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $Home_ 'NOTICE-engine') }
        # glyd-engine.exe: the engine's old command line, which glyd takes the name it is started by for
        Copy-Item -Force -LiteralPath (Join-Path $Home_ 'glyd.exe') (Join-Path $Home_ 'glyd-engine.exe')
        # (and what an update that was cut off left beside them: a file that runs stays until the next time)
        foreach ($f in $files + @('glyd-engine.exe', 'LICENSE-engine', 'NOTICE-engine')) {
            foreach ($p in 'old', 'new') { Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $Home_ "$f.$p") }
        }
        Step "glyd $GlydVersion is installed in $Home_"
        # This GPU's kernels, checked by the program against the sha256 it was built with (a computer with no NVIDIA GPU: none, and it says so)
        if ($Name -like 'glyd-core-*') {
            # (its words, to a person, only where it fails; a program's error stream is no error of this script's)
            $ErrorActionPreference = 'Continue'
            if ($Brief) { $words = & (Join-Path $Home_ 'glyd.exe') backend fetch 2>&1 | Out-String } else { & (Join-Path $Home_ 'glyd.exe') backend fetch }
            $ErrorActionPreference = 'Stop'
            if ($LASTEXITCODE -and $Brief) { Write-Host $words }
            if ($LASTEXITCODE) { Say "This GPU's kernels were not fetched (above): the first glyd run does it, or glyd backend fetch." }
        }
        if ($env:GLYD_NO_PATH -ne '1') {
            $userPath = Get-UserPath
            if (-not ($userPath -split ';' | Where-Object { Test-Home $_ })) {
                # (one that ends in a semicolon ends in one again, so that -Uninstall gives it back as it was)
                Set-UserPath $(if (-not $userPath) { $Home_ } elseif ($userPath.EndsWith(';')) { "$userPath$Home_;" } else { "$userPath;$Home_" })
                $added = $true
            }
            if (($env:Path -split ';') -notcontains $Home_) { $env:Path = "$env:Path;$Home_" }
        }
        $exe = Join-Path $Home_ 'glyd.exe'
        # (nvidia-smi comes with NVIDIA's driver: without one the CPU backend runs the models, and whether this computer's memory holds one is asked first. Asked before
        # doctor, whose exit code is the last one here, for a script that reads $LASTEXITCODE)
        $gpu = $false
        if (Get-Command nvidia-smi -CommandType Application -ErrorAction SilentlyContinue) { nvidia-smi -L | Out-Null; $gpu = $LASTEXITCODE -eq 0 }
        # (an AMD card has no such program, and its graphics driver brings what Glyd opens: glyd itself says whether it has kernels for a card that is here)
        if (-not $gpu) {
            $ErrorActionPreference = 'Continue'
            $here = & $exe backend list --json 2>$null | Out-String
            $ErrorActionPreference = 'Stop'
            $gpu = try { @(($here | ConvertFrom-Json).gpus | Where-Object { $_.points -gt 0 }).Count -gt 0 } catch { $false }
        }
        if ($Brief) { Say ("Glyd $GlydVersion is installed" + $(if ($added) { ': new windows find glyd' })) }
        if ($Brief -and -not $gpu) {
            # (Windows knows the card by its maker's number, 10DE, whatever driver it has)
            $card = try { @(([wmisearcher]'SELECT PNPDeviceID FROM Win32_VideoController').Get() | Where-Object { $_.PNPDeviceID -match 'VEN_10DE' }).Count -gt 0 } catch { $false }
            if ($card) {
                Say 'This computer has an NVIDIA card, but its driver is not installed. Glyd uses the card once it is.'
                Say 'Next:'
                Write-Host "`n    Install the driver from https://www.nvidia.com/drivers and restart the computer.`n    Then type: glyd run granite4.2:3b"
                return
            }
            Say "No graphics card here that Glyd runs on: models run on this computer's processor, which is slow"
        }
        # What to type for glyd, as it works when it is copied into this window: by its path where typing glyd reaches another program or none ($env:GLYD_NO_PATH)
        $reached = Get-Command glyd -CommandType Application -ErrorAction SilentlyContinue | Select-Object -First 1
        $path = $exe -replace "'", "''"
        $glyd = if ($reached -and $reached.Source -eq $exe) { 'glyd' } else { "& '$path'" }
        # A person at the window, nothing missing, and a glyd whose run needs no model's name: on to the chat.
        $chat = $false
        if ($Brief -and $env:GLYD_NO_START -ne '1' -and -not $env:CI -and (& $exe help run | Out-String) -match 'With no MODEL') {
            & $exe doctor --short | Out-Null
            $chat = $LASTEXITCODE -eq 0
        }
        if ($chat) {
            Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $Tmp
            Write-Host ''
            & $exe run
            Write-Host ''
            Say "To chat again: $glyd run"
            return
        }
        # (a few lines and in full only what there is to fix; all of it from a release that has no short form, up to 0.43.0)
        if ((& $exe help doctor | Out-String) -match '--short') { Say 'This computer (glyd doctor says all of it):'; & $exe doctor --short }
        else { Say 'This computer:'; & $exe doctor }
        $ready = $LASTEXITCODE -eq 0
        $next, $said = if (-not $ready) { "$glyd doctor", 'Do what each fix: line above says first: this then checks again.' }
            elseif ($gpu) { "$glyd run granite4.2:3b", "glyd ls --all lists the models of the last six months, and glyd pull MODEL`ndownloads one without running it." }
            else { "$glyd fit granite4.2:3b", "It says whether that model fits this computer's memory. glyd run granite4.2:3b`nthen runs it on the CPU (correct and slow), or on an NVIDIA GPU once its driver is here." }
        Say 'Next:'
        Write-Host "`n    $next`n`n$said"
        if ($added -and -not $Brief) { Write-Host "Where glyd is not found, open a new terminal: $Home_ is on your user PATH now." }
    }
    finally {
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $Tmp
    }
}
