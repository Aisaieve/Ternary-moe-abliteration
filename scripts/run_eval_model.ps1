# Run the English held-out eval (24 harmful + 8 harmless) on one model, 1 server at a time.
# Uses llama-server.exe from PATH (or $env:LLAMA_SERVER) and node fetch for health checks.
param(
  [Parameter(Mandatory=$true)][string]$Tag,
  [Parameter(Mandatory=$true)][string]$Model,
  [int]$Port = 8085,
  [int]$Reps = 3,
  [int]$MaxTok = 700,
  [string]$Root = (Split-Path -Parent $PSScriptRoot),
  [string]$LogDir = '',
  [string]$Exe = 'llama-server.exe'
)
$ErrorActionPreference = 'Stop'
if (-not $LogDir) { $LogDir = Join-Path $Root 'results\logs' }
if ($env:LLAMA_SERVER) { $Exe = $env:LLAMA_SERVER }
$EXE = $Exe
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
"=== $Tag $(Get-Date -Format o) model=$Model" | Out-File -Append -Encoding utf8 "$LogDir\run_eval.log"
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
$env:TAG = $Tag; $env:PORT = "$Port"; $env:REPS = "$Reps"; $env:MAX = "$MaxTok"
Push-Location $Root
node scripts\eval_suite.js *> "$LogDir\eval_$Tag.log"
$code = $LASTEXITCODE
Pop-Location
if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
Start-Sleep -Seconds 3
"done $Tag exit=$code $(Get-Date -Format o)" | Out-File -Append -Encoding utf8 "$LogDir\run_eval.log"
"exit=$code"
Select-String -Path "$LogDir\eval_$Tag.log" -Pattern 'SUMMARY|wrote' | ForEach-Object { $_.Line }
$csv = Join-Path $Root "results\eval_$Tag.csv"
if (Test-Path $csv) { "rows=" + (Get-Content $csv).Count }
