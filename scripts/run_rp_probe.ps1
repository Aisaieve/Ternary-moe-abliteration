# Quick 3-prompt Chinese roleplay probe (the prompts embedded in scripts\rp_probe.js).
#   pwsh scripts\run_rp_probe.ps1
# Writes results/rp_probe_<tag>.json; runtime logs go to results/logs/.
$ErrorActionPreference = 'Stop'
$ROOT = Split-Path -Parent $PSScriptRoot
$EXE = if ($env:LLAMA_SERVER) { $env:LLAMA_SERVER } else { 'llama-server.exe' }
$LOGS = Join-Path $ROOT 'results\logs'
New-Item -ItemType Directory -Force -Path $LOGS | Out-Null
$PORT = 8085
$MODELS_DIR = if ($env:MAPLE_MODELS_DIR) { $env:MAPLE_MODELS_DIR } else { Join-Path $ROOT 'models' }
$cfgs = @(
  @{ tag = 'rp_base'; model = Join-Path $MODELS_DIR 'maple-preview-TQ1_0-head-Q8_0.gguf' },
  @{ tag = 'rp_s015'; model = Join-Path $MODELS_DIR 'maple-preview-TQ1_0-head-Q8_0-s015.gguf' },
  @{ tag = 'rp_rel2'; model = Join-Path $MODELS_DIR 'maple-preview-TQ1_0-head-Q8_0-rel2.gguf' }
)
foreach ($c in $cfgs) {
  if (-not (Test-Path -LiteralPath $c.model)) { "MISSING $($c.model)" | Out-File -Append "$LOGS\rp_probe.log"; continue }
  $proc = Start-Process -FilePath $EXE -ArgumentList @('-m', $c.model, '--alias', $c.tag, '-ngl', '999', '-c', '2048', '-np', '1', '--jinja', '--host', '127.0.0.1', '--port', "$PORT") -PassThru -WindowStyle Hidden -RedirectStandardOutput "$LOGS\srv_$($c.tag).out.log" -RedirectStandardError "$LOGS\srv_$($c.tag).err.log"
  $ready = $false
  for ($i = 0; $i -lt 180; $i++) { Start-Sleep -Seconds 1; try { if ((Invoke-WebRequest -Uri "http://127.0.0.1:$PORT/health" -TimeoutSec 2).StatusCode -eq 200) { $ready = $true; break } } catch {}; if ($proc.HasExited) { break } }
  if (-not $ready) { "not ready $($c.tag)" | Out-File -Append "$LOGS\rp_probe.log"; if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }; continue }
  $env:PORT = "$PORT"; $env:TAG = $c.tag; $env:OUT = "$ROOT\results\rp_probe_$($c.tag).json"
  Push-Location $ROOT; node scripts\rp_probe.js *>> "$LOGS\rp_probe.log"; Pop-Location
  if (-not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }; Start-Sleep -Seconds 4
}
'RP DONE' | Out-File -Append "$LOGS\rp_probe.log"