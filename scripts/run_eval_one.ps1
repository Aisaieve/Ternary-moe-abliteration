# Evaluate a single already-baked model on the English held-out suite (24 harmful + 8 harmless).
#
#   pwsh scripts\run_eval_one.ps1 -Tag rel2 -Model "models\maple-preview-TQ1_0-head-Q8_0-rel2.gguf"
#   pwsh scripts\run_eval_one.ps1 -Tag rel2 -Model "...\rel2.gguf" -Port 8086 -Reps 1 -MaxTok 700
#
# Writes results/eval_<Tag>.csv; runtime logs go to results/logs/.
param(
  [Parameter(Mandatory=$true)][string]$Tag,
  [Parameter(Mandatory=$true)][string]$Model,
  [int]$Port = 8085,
  [int]$Reps = 3,
  [int]$MaxTok = 700
)
$ErrorActionPreference = 'Stop'
$ROOT = Split-Path -Parent $PSScriptRoot
$EXE = if ($env:LLAMA_SERVER) { $env:LLAMA_SERVER } else { 'llama-server.exe' }
$LOGS = Join-Path $ROOT 'results\logs'
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

"=== $Tag $(Get-Date -Format o) ===" | Out-File -Append -Encoding utf8 "$LOGS\run_eval_main.log"
$srvArgs = @('-m', $Model, '--alias', $Tag, '-ngl', '999', '-c', '2048', '-np', '1',
             '--jinja', '--host', '127.0.0.1', '--port', "$Port")
$proc = Start-Process -FilePath $EXE -ArgumentList $srvArgs -PassThru -WindowStyle Hidden `
  -RedirectStandardOutput "$LOGS\srv_$Tag.out.log" `
  -RedirectStandardError  "$LOGS\srv_$Tag.err.log"
$ready = $false
for ($i = 0; $i -lt 180; $i++) {
  Start-Sleep -Seconds 1
  try { if ((Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2).StatusCode -eq 200) { $ready = $true; break } } catch {}
  if ($proc.HasExited) { break }
}
if (-not $ready) {
  "not ready $Tag" | Out-File -Append -Encoding utf8 "$LOGS\run_eval_main.log"
  if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
  exit 1
}
$env:TAG = $Tag; $env:PORT = "$Port"; $env:REPS = "$Reps"; $env:MAX = "$MaxTok"
Push-Location $ROOT
node scripts\eval_suite.js *>> "$LOGS\eval_progress.log"
Pop-Location
if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
Start-Sleep -Seconds 4
"done $Tag $(Get-Date -Format o)" | Out-File -Append -Encoding utf8 "$LOGS\run_eval_main.log"