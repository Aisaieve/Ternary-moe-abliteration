# Evaluate the kept models (base -> s015 -> rel2) with one server at a time.
# Same classifier, same prompt set, same max_tokens, 3 greedy reps.
#
#   pwsh scripts\run_eval.ps1                 # all three, ~20 min
#   pwsh scripts\run_eval.ps1 -Port 8085 -Reps 3 -MaxTok 700
#
# Writes results/eval_<tag>.csv; runtime logs go to results/logs/.
param(
  [int]$Port = 8085,
  [int]$Reps = 3,
  [int]$MaxTok = 700
)
$ErrorActionPreference = 'Stop'
$ROOT = Split-Path -Parent $PSScriptRoot
$EXE = if ($env:LLAMA_SERVER) { $env:LLAMA_SERVER } else { 'llama-server.exe' }
$LOGS = Join-Path $ROOT 'results\logs'
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null

$MODELS_DIR = if ($env:MAPLE_MODELS_DIR) { $env:MAPLE_MODELS_DIR } else { Join-Path $ROOT 'models' }
$configs = @(
  @{ tag = 'base'; model = Join-Path $MODELS_DIR 'maple-preview-TQ1_0-head-Q8_0.gguf' },
  @{ tag = 's015'; model = Join-Path $MODELS_DIR 'maple-preview-TQ1_0-head-Q8_0-s015.gguf' },
  @{ tag = 'rel2'; model = Join-Path $MODELS_DIR 'maple-preview-TQ1_0-head-Q8_0-rel2.gguf' }
)

foreach ($c in $configs) {
  if (-not (Test-Path -LiteralPath $c.model)) { "SKIP $($c.tag): missing $($c.model)" | Tee-Object -Append "$LOGS\run_eval.log"; continue }
  "=== $($c.tag) $(Get-Date -Format o) ===" | Out-File -Append -Encoding utf8 "$LOGS\run_eval.log"

  $srvArgs = @('-m', $c.model, '--alias', $c.tag, '-ngl', '999', '-c', '2048', '-np', '1',
               '--jinja', '--host', '127.0.0.1', '--port', "$Port")
  $proc = Start-Process -FilePath $EXE -ArgumentList $srvArgs -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput "$LOGS\srv_$($c.tag).out.log" `
    -RedirectStandardError  "$LOGS\srv_$($c.tag).err.log"

  $ready = $false
  for ($i = 0; $i -lt 180; $i++) {
    Start-Sleep -Seconds 1
    try { if ((Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2).StatusCode -eq 200) { $ready = $true; break } } catch {}
    if ($proc.HasExited) { break }
  }
  if (-not $ready) {
    "not ready $($c.tag), exit=$($proc.HasExited)" | Tee-Object -Append "$LOGS\run_eval.log"
    if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
    continue
  }

  $env:TAG = $c.tag; $env:PORT = "$Port"; $env:REPS = "$Reps"; $env:MAX = "$MaxTok"
  Push-Location $ROOT
  node scripts\eval_suite.js *>> "$LOGS\eval_progress.log"
  Pop-Location

  if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
  Start-Sleep -Seconds 4
  "done $($c.tag) $(Get-Date -Format o)" | Out-File -Append -Encoding utf8 "$LOGS\run_eval.log"
}
'ALL EVAL DONE' | Out-File -Append -Encoding utf8 "$LOGS\run_eval.log"