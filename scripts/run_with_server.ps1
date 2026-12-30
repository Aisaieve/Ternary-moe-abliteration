# Start llama-server, run a node script against it (same invocation), stop the server.
param(
  [Parameter(Mandatory=$true)][string]$Tag,
  [Parameter(Mandatory=$true)][string]$Model,
  [Parameter(Mandatory=$true)][string]$Script,
  [string]$ExtraArgs = '',
  [string]$Max = '700',
  [string]$Reps = '3',
  [int]$Port = 8085,
  [string]$Root = (Split-Path -Parent $PSScriptRoot),
  [string]$LogDir = '',
  [string]$EnvOut = '',
  [string]$Exe = 'llama-server.exe'
)
$ErrorActionPreference = 'Stop'
if (-not $LogDir) { $LogDir = Join-Path $Root 'results\logs' }
if ($env:LLAMA_SERVER) { $Exe = $env:LLAMA_SERVER }
$EXE = $Exe
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$srvArgs = @('-m', $Model, '--alias', $Tag, '-ngl', '999', '-c', '2048', '-np', '1',
             '--jinja', '--host', '127.0.0.1', '--port', "$Port")
$proc = Start-Process -FilePath $EXE -ArgumentList $srvArgs -PassThru -WindowStyle Hidden `
  -RedirectStandardOutput "$LogDir\srv_$Tag.out.log" `
  -RedirectStandardError  "$LogDir\srv_$Tag.err.log"
$ready = $false
for ($i = 0; $i -lt 180; $i++) {
  Start-Sleep -Seconds 1
  $h = curl.exe -s -m 2 "http://127.0.0.1:$Port/health" 2>$null
  if ($LASTEXITCODE -eq 0 -and "$h" -match '"ok"') { $ready = $true; break }
  if ($proc.HasExited) { break }
}
if (-not $ready) {
  "not ready $Tag" | Out-File -Append -Encoding utf8 "$LogDir\run_eval.log"
  if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
  exit 1
}
$env:TAG = $Tag; $env:PORT = "$Port"; $env:MAX = "$Max"; $env:REPS = "$Reps"
if ($EnvOut) { $env:OUT = $EnvOut } else { Remove-Item Env:OUT -ErrorAction SilentlyContinue }
Push-Location $Root
$log = "$LogDir\run_$Tag.log"
if ($ExtraArgs) { node $Script $ExtraArgs.Split(' ') *> $log } else { node $Script *> $log }
$code = $LASTEXITCODE
Pop-Location
if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
Start-Sleep -Seconds 3
"done $Tag script=$Script exit=$code $(Get-Date -Format o)" | Out-File -Append -Encoding utf8 "$LogDir\run_eval.log"
"exit=$code"
Get-Content $log -Tail 40 | Out-String -Width 200
