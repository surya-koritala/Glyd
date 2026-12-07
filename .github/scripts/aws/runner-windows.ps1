<powershell>
# The first boot of a Windows CI runner from the image windows-image.ps1 makes, the user data .github/scripts/aws/runners.sh launches it with. As
# SYSTEM: a local user `runner` that is not an administrator (a random password, used once to schedule its task and then forgotten), the Rust homes and the
# runner's folder made its to write, a firewall rule that blocks the instance metadata service (no job can read this user data back), and EC2Launch's
# copies of the user data removed. Then the runner runs ONCE, as `runner`, from a just-in-time configuration: one job, after which GitHub removes the
# runner and the machine ends itself (it was launched to terminate at its own shutdown). It also ends when no job has come in __IDLE_MIN__ minutes, and
# __HARD_MIN__ minutes after it starts whatever happens. Each step is written to the serial console (aws ec2 get-console-output) as "glyd-runner:" lines.
shutdown.exe /s /f /t (60 * __HARD_MIN__)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
New-Item -ItemType Directory -Force -Path C:\glyd | Out-Null
icacls C:\glyd /inheritance:r /grant:r 'SYSTEM:(OI)(CI)F' 'Administrators:(OI)(CI)F' | Out-Null
Set-Content -Path C:\glyd\say.ps1 -Value @'
param([string]$m)
$line = "glyd-runner: $((Get-Date).ToUniversalTime().ToString('HH:mm:ss')) $m"
Add-Content -Path C:\glyd\runner.log -Value $line
try { $p = New-Object System.IO.Ports.SerialPort('COM1', 115200); $p.Open(); $p.WriteLine($line); $p.Close() } catch { }
'@
function Say([string]$m) { & C:\glyd\say.ps1 $m }
try {
  Say 'boot'
  $cfg = '__JIT__'

  # The user the job runs as: not an administrator; may log on as a batch job (its scheduled task), nothing more.
  Add-Type -AssemblyName System.Web
  $pw = [System.Web.Security.Membership]::GeneratePassword(32, 6)
  New-LocalUser -Name runner -Password (ConvertTo-SecureString $pw -AsPlainText -Force) -PasswordNeverExpires -AccountNeverExpires | Out-Null
  $sid = (Get-LocalUser -Name runner).SID.Value
  secedit /export /cfg C:\glyd\sec.inf /areas USER_RIGHTS | Out-Null
  $inf = Get-Content C:\glyd\sec.inf
  if ($inf -match '^SeBatchLogonRight') { $inf = $inf -replace '^(SeBatchLogonRight = .*)$', "`$1,*$sid" } else { $inf = $inf -replace '^\[Privilege Rights\]$', "[Privilege Rights]`r`nSeBatchLogonRight = *$sid" }
  Set-Content -Path C:\glyd\sec.inf -Value $inf -Encoding Unicode
  secedit /configure /db C:\glyd\sec.sdb /cfg C:\glyd\sec.inf /areas USER_RIGHTS | Out-Null

  # (short paths: the runner in C:\r, its jobs in C:\r\w)
  Move-Item C:\actions-runner C:\r
  foreach ($d in 'C:\r', 'C:\rust') { icacls $d /grant 'runner:(OI)(CI)M' | Out-Null }

  # No job reaches the metadata service; EC2Launch's copies of the user data go.
  New-NetFirewallRule -DisplayName glyd-no-imds -Direction Outbound -RemoteAddress 169.254.169.254 -Action Block | Out-Null
  Get-ChildItem -Path $env:windir\Temp -Filter 'EC2Launch*' -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
  icacls "$env:ProgramData\Amazon" /inheritance:r /grant:r 'SYSTEM:(OI)(CI)F' 'Administrators:(OI)(CI)F' | Out-Null

  # The one job, as `runner`
  $action = New-ScheduledTaskAction -Execute 'C:\r\run.cmd' -Argument "--jitconfig $cfg" -WorkingDirectory 'C:\r'
  $settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit (New-TimeSpan -Hours 12) -AllowStartIfOnBatteries
  Register-ScheduledTask -TaskName glyd-job -Action $action -Settings $settings -User runner -Password $pw -RunLevel Limited | Out-Null
  $pw = $null; $cfg = $null
  Start-ScheduledTask -TaskName glyd-job

  # The watch, every minute as SYSTEM: the runner gone (its one job done: a just-in-time runner's listener exits after it), or no job in __IDLE_MIN__
  # minutes: the machine ends. (Stop-Computer: shutdown.exe refuses while the hard stop's shutdown is scheduled.)
  Set-Content -Path C:\glyd\end.ps1 -Value @'
param([string]$why)
& C:\glyd\say.ps1 "${why}: the machine ends"
try { Stop-Computer -Force -ErrorAction Stop } catch { shutdown.exe /a; shutdown.exe /s /f /t 0 }
'@
  Set-Content -Path C:\glyd\watch.ps1 -Value @'
$listener = Get-Process -Name Runner.Listener -ErrorAction SilentlyContinue
if ($listener) { if (-not (Test-Path C:\glyd\listener)) { New-Item C:\glyd\listener | Out-Null } }
elseif (Test-Path C:\glyd\listener) { & C:\glyd\end.ps1 'runner exited'; exit 0 }
if (Get-Process -Name Runner.Worker -ErrorAction SilentlyContinue) {
  if (-not (Test-Path C:\glyd\had-job)) { New-Item C:\glyd\had-job | Out-Null; & C:\glyd\say.ps1 'job started' }
  exit 0
}
if (Test-Path C:\glyd\had-job) { exit 0 }
$n = 1 + [int](Get-Content C:\glyd\idle.txt -ErrorAction SilentlyContinue | Select-Object -First 1)
Set-Content C:\glyd\idle.txt $n
& C:\glyd\say.ps1 "no job yet: $n of __IDLE_MIN__ minutes"
if ($n -ge __IDLE_MIN__) { Stop-ScheduledTask -TaskName glyd-job; & C:\glyd\end.ps1 'idle stop' }
'@
  $wa = New-ScheduledTaskAction -Execute 'powershell.exe' -Argument '-NoProfile -ExecutionPolicy Bypass -File C:\glyd\watch.ps1'
  $wt = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 1)
  Register-ScheduledTask -TaskName glyd-watch -Action $wa -Trigger $wt -User 'NT AUTHORITY\SYSTEM' -RunLevel Highest -Force | Out-Null
  Say 'ready: __NAME__'
} catch {
  Say "setup FAILED: $($_.Exception.Message); the machine ends now"
  try { Stop-Computer -Force -ErrorAction Stop } catch { shutdown.exe /a; shutdown.exe /s /f /t 0 }
}
</powershell>
