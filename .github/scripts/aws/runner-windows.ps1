<powershell>
# The first boot of a Windows CI runner from the image windows-image.ps1 makes, the user data .github/scripts/aws/runners.sh launches it with: the Actions
# runner, already in the image, registered for this repository with the pool's label and run as a service (as LocalSystem: the Rust homes and the work
# folder are the machine's). The machine ends itself (it was launched to terminate at its own shutdown) when its runner has had no job for __IDLE_MIN__
# minutes, and __HARD_MIN__ minutes after it starts whatever happens. Each step is written to the serial console (aws ec2 get-console-output) as a line
# that starts with "glyd-runner:".
shutdown.exe /s /f /t (60 * __HARD_MIN__)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-Content -Path C:\glyd-say.ps1 -Value @'
param([string]$m)
$line = "glyd-runner: $((Get-Date).ToUniversalTime().ToString('HH:mm:ss')) $m"
Add-Content -Path C:\glyd-runner.log -Value $line
try { $p = New-Object System.IO.Ports.SerialPort('COM1', 115200); $p.Open(); $p.WriteLine($line); $p.Close() } catch { }
'@
function Say([string]$m) { & C:\glyd-say.ps1 $m }
try {
  Say 'boot'
  $imds = Invoke-RestMethod -UseBasicParsing -Method Put -Uri http://169.254.169.254/latest/api/token -Headers @{ 'X-aws-ec2-metadata-token-ttl-seconds' = '60' }
  $id = Invoke-RestMethod -UseBasicParsing -Uri http://169.254.169.254/latest/meta-data/instance-id -Headers @{ 'X-aws-ec2-metadata-token' = $imds }
  $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine')
  New-Item -ItemType Directory -Force -Path C:\a | Out-Null
  Set-Location C:\actions-runner
  Say 'runner'
  & .\config.cmd --unattended --url 'https://github.com/__REPO__' --token '__TOKEN__' --name "__POOL__-$id" --labels '__POOL__' --work 'C:\a' `
    --replace --runasservice --windowslogonaccount 'NT AUTHORITY\SYSTEM'
  if ($LASTEXITCODE -ne 0) { throw "config.cmd exited $LASTEXITCODE" }

  # The idle stop: every minute, a runner with no job (no Runner.Worker process) adds a minute; a job sets it back to nought. At __IDLE_MIN__, the runner's
  # service stops first (so no job is handed to a machine on its way out) and, if no job started in between, the machine ends.
  Set-Content -Path C:\glyd-idle-stop.ps1 -Value @'
$f = 'C:\glyd-idle.txt'
if (Get-Process -Name Runner.Worker -ErrorAction SilentlyContinue) { Set-Content $f 0; exit 0 }
$n = 1 + [int](Get-Content $f -ErrorAction SilentlyContinue | Select-Object -First 1)
Set-Content $f $n
& C:\glyd-say.ps1 "idle $n of __IDLE_MIN__ minutes"
if ($n -lt __IDLE_MIN__) { exit 0 }
Get-Service -Name 'actions.runner.*' | Stop-Service -Force
if (Get-Process -Name Runner.Worker -ErrorAction SilentlyContinue) { Get-Service -Name 'actions.runner.*' | Start-Service; Set-Content $f 0; exit 0 }
& C:\glyd-say.ps1 'idle stop: the machine ends'
shutdown.exe /s /f /t 0
'@
  $action = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument '-NoProfile -ExecutionPolicy Bypass -File C:\glyd-idle-stop.ps1'
  $trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 1)
  Register-ScheduledTask -TaskName glyd-idle-stop -Action $action -Trigger $trigger -User 'NT AUTHORITY\SYSTEM' -RunLevel Highest -Force | Out-Null
  Say "ready: __POOL__-$id"
} catch {
  Say "setup FAILED: $($_.Exception.Message); the machine ends now"
  shutdown.exe /s /f /t 0
}
</powershell>
