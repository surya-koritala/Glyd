<powershell>
# The image of the Windows x86_64 CI runners (.github/scripts/aws/runners.sh): Windows Server 2022 with what the Windows jobs of ci.yml use on
# GitHub's windows-latest: Visual Studio's C++ build tools and the Windows SDK, Git for Windows (its bash runs the `shell: bash` steps; its gzip), Python 3, LLVM (libclang
# for bindgen), zstd (actions/cache), rustup with the pinned toolchain, and the Actions runner, unconfigured. Run as the user data of a fresh instance
# whose own shutdown stops it; it stops the machine when done (and two hours after a failure), and the image is made from the stopped instance. Progress goes to the serial console
# (aws ec2 get-console-output) as lines that start with "glyd-image:".
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
Start-Transcript -Path C:\glyd-image.log -Append
function Say([string]$m) {
  $line = "glyd-image: $(Get-Date -Format s) $m"
  Write-Host $line
  try { $p = New-Object System.IO.Ports.SerialPort('COM1', 115200); $p.Open(); $p.WriteLine($line); $p.Close() } catch { }
}
function Fetch([string]$url, [string]$out) {
  for ($i = 1; $i -le 5; $i++) {
    try { Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $out; return } catch { Say "retry $i $url"; Start-Sleep -Seconds (5 * $i) }
  }
  throw "download failed: $url"
}
function Asset([string]$repo, [string]$pattern) {
  $rel = Invoke-RestMethod -UseBasicParsing -Uri "https://api.github.com/repos/$repo/releases/latest"
  $a = $rel.assets | Where-Object { $_.name -match $pattern } | Select-Object -First 1
  if (-not $a) { throw "no asset $pattern in $repo $($rel.tag_name)" }
  return $a.browser_download_url
}
function Run([string]$exe, [string[]]$argv, [int[]]$ok = @(0)) {
  $p = Start-Process -FilePath $exe -ArgumentList $argv -Wait -PassThru -NoNewWindow
  if ($ok -notcontains $p.ExitCode) { throw "$exe exited $($p.ExitCode)" }
}
try {
  New-Item -ItemType Directory -Force -Path C:\glyd-image-dl, C:\tools\bin | Out-Null
  $dl = 'C:\glyd-image-dl'

  # (GitHub's images run without the scanner: it reads every file a build writes and doubles a build's time)
  Say 'Defender off'
  Set-MpPreference -DisableRealtimeMonitoring $true -ErrorAction SilentlyContinue
  Uninstall-WindowsFeature -Name Windows-Defender | Out-Null

  Say 'Visual Studio build tools (C++ and the Windows SDK)'
  Fetch 'https://aka.ms/vs/17/release/vs_buildtools.exe' "$dl\vs_buildtools.exe"
  Run "$dl\vs_buildtools.exe" @('--quiet', '--wait', '--norestart', '--nocache', '--add', 'Microsoft.VisualStudio.Workload.VCTools', '--includeRecommended') @(0, 3010)

  Say 'Git for Windows'
  Fetch (Asset 'git-for-windows/git' '^Git-[0-9.]+-64-bit\.exe$') "$dl\git.exe"
  Run "$dl\git.exe" @('/VERYSILENT', '/NORESTART', '/NOCANCEL', '/SP-', '/SUPPRESSMSGBOXES')

  Say 'LLVM'
  Fetch (Asset 'llvm/llvm-project' '^LLVM-[0-9.]+-win64\.msi$') "$dl\llvm.msi"
  Run 'msiexec.exe' @('/i', "$dl\llvm.msi", '/qn', '/norestart') @(0, 3010)

  Say 'zstd'
  Fetch (Asset 'facebook/zstd' '^zstd-v[0-9.]+-win64\.zip$') "$dl\zstd.zip"
  Expand-Archive -Path "$dl\zstd.zip" -DestinationPath "$dl\zstd" -Force
  Copy-Item (Get-ChildItem -Path "$dl\zstd" -Recurse -Filter zstd.exe | Select-Object -First 1).FullName C:\tools\bin\zstd.exe

  # (the codec's tests run python3 and gzip, as on GitHub's image: gzip is Git's; Python from python.org, the newest 3.13, with python3.exe beside python.exe)
  Say 'Python'
  $vs = (Invoke-WebRequest -UseBasicParsing -Uri 'https://www.python.org/ftp/python/').Links.href | Where-Object { $_ -match '^3\.13\.\d+/$' } |
    ForEach-Object { [version]$_.TrimEnd('/') } | Sort-Object -Descending
  $py = $null
  foreach ($v in $vs) { $u = "https://www.python.org/ftp/python/$v/python-$v-amd64.exe"; try { Invoke-WebRequest -UseBasicParsing -Method Head -Uri $u | Out-Null; $py = $u; break } catch { } }
  if (-not $py) { throw 'no Python 3.13 installer' }
  Fetch $py "$dl\python.exe"
  Run "$dl\python.exe" @('/quiet', 'InstallAllUsers=1', 'PrependPath=0', 'Include_test=0', 'Include_launcher=0', 'TargetDir=C:\Python')
  Copy-Item C:\Python\python.exe C:\Python\python3.exe

  Say 'PATH and the Rust homes'
  $add = @('C:\rust\cargo\bin', 'C:\Program Files\Git\bin', 'C:\Program Files\LLVM\bin', 'C:\tools\bin', 'C:\Python', 'C:\Python\Scripts')
  $path = [Environment]::GetEnvironmentVariable('Path', 'Machine')
  [Environment]::SetEnvironmentVariable('Path', (($add + @($path)) -join ';'), 'Machine')
  [Environment]::SetEnvironmentVariable('CARGO_HOME', 'C:\rust\cargo', 'Machine')
  [Environment]::SetEnvironmentVariable('RUSTUP_HOME', 'C:\rust\rustup', 'Machine')
  [Environment]::SetEnvironmentVariable('LIBCLANG_PATH', 'C:\Program Files\LLVM\bin', 'Machine')
  $env:CARGO_HOME = 'C:\rust\cargo'; $env:RUSTUP_HOME = 'C:\rust\rustup'

  Say 'rustup and Rust 1.97.1'
  Fetch 'https://static.rust-lang.org/rustup/dist/x86_64-pc-windows-msvc/rustup-init.exe' "$dl\rustup-init.exe"
  Run "$dl\rustup-init.exe" @('-y', '--no-modify-path', '--profile', 'minimal', '--default-toolchain', '1.97.1', '-c', 'clippy', '-c', 'rustfmt')

  Say 'the Actions runner'
  $url = Asset 'actions/runner' '^actions-runner-win-x64-[0-9.]+\.zip$'
  Fetch $url "$dl\runner.zip"
  Expand-Archive -Path "$dl\runner.zip" -DestinationPath C:\actions-runner -Force

  Say 'versions'
  & 'C:\rust\cargo\bin\rustc.exe' --version | ForEach-Object { Say $_ }
  & 'C:\Program Files\Git\bin\git.exe' --version | ForEach-Object { Say $_ }
  & 'C:\Program Files\LLVM\bin\clang.exe' --version | Select-Object -First 1 | ForEach-Object { Say $_ }
  & C:\tools\bin\zstd.exe --version | ForEach-Object { Say $_ }
  & C:\Python\python3.exe --version | ForEach-Object { Say $_ }
  Say "runner $url"

  Remove-Item -Recurse -Force $dl
  # (a launch from the image runs its user data as a first boot)
  & "$env:ProgramFiles\Amazon\EC2Launch\EC2Launch.exe" reset --clean
  Say 'done'
  Stop-Transcript
  shutdown.exe /s /t 10 /f
} catch {
  # (a failed image stays up for two hours, so that "running" past the usual time says it failed even where the console shows nothing)
  Say "FAILED: $($_.Exception.Message)"
  Stop-Transcript
  shutdown.exe /s /t 7200 /f
}
</powershell>
