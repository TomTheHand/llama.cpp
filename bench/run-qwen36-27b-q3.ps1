$ErrorActionPreference = 'Stop'

# ===== Configuration — edit these per model =====
$modelName = 'qwen36-27b-q3'
$modelPath = 'D:\AI\Agent playground\models\Qwen3.6-27B-UD-Q3_K_XL.gguf'
# No mmproj or draft model for this one

$port       = 8010
$serverExe  = 'D:\AI\llama.cpp-fork-build\bin\llama-server.exe'
$logDir     = 'C:\Users\TomTheHand\.openclaw\logs\llama.cpp'
$benchDir   = 'D:\AI\llama.cpp-fork\bench'
$logName    = 'test-' + $modelName
$stdoutLog  = Join-Path $logDir ($logName + '.log')
$stderrLog  = Join-Path $logDir ($logName + '.err')
$resultFile = Join-Path $benchDir ('results\piqa_' + $modelName + '_20260626.json')
$benchUrl   = 'http://127.0.0.1:' + $port

# ===== Wait for any previous benchmark to finish =====
Write-Host 'Waiting for port 8010 to be free (previous bench still running)...'
$waited = 0
while ($true) {
    $listeners = Get-NetTCPConnection -LocalAddress 127.0.0.1 -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    if (-not $listeners) { break }
    $waited += 15
    Write-Host ('  Port 8010 still occupied (' + $waited + 's)...')
    Start-Sleep -Seconds 15
}
Write-Host 'Port 8010 is free. Starting benchmark.'

if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Force $logDir | Out-Null }

# Verify model and server exist
if (-not (Test-Path -LiteralPath $modelPath)) {
    Write-Host ('ERROR: Model not found: ' + $modelPath)
    exit 1
}
if (-not (Test-Path -LiteralPath $serverExe)) {
    Write-Host ('ERROR: Server not found: ' + $serverExe)
    exit 1
}

$env:GGML_VK_DISABLE_COOPMAT = '1'

# Build properly quoted argument string (avoid Start-Process space-mangling)
$argParts = @(
    '--model', "`"$modelPath`"",
    '--ctx-size', '131072',
    '--n-gpu-layers', '9999',
    '--flash-attn', 'on',
    '--cache-type-k', 'q8_0',
    '--cache-type-v', 'q8_0',
    '--kv-unified',
    '--temp', '1.0',
    '--top-p', '0.95',
    '--top-k', '20',
    '--min-p', '0.0',
    '--host', '127.0.0.1',
    '--port', $port.ToString()
)
$argString = $argParts -join ' '

Write-Host ('Launching server: ' + $serverExe)
Write-Host ('Model: ' + $modelName)
Write-Host ('Args: ' + $argString)

$serverProc = Start-Process -FilePath $serverExe -ArgumentList $argString -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru -NoNewWindow

Write-Host ('Server PID: ' + $serverProc.Id + ' - waiting for readiness...')

# Wait for server to be ready (poll /health)
$ready = $false
$attempts = 0
$maxAttempts = 120
while (-not $ready -and $attempts -lt $maxAttempts) {
    $attempts++
    Start-Sleep -Seconds 5
    try {
        Invoke-RestMethod -Uri ($benchUrl + '/health') -Method GET -TimeoutSec 5 -ErrorAction Stop | Out-Null
        $ready = $true
        Write-Host ('Server ready after ' + ($attempts * 5) + 's')
    } catch {
        if ($serverProc.HasExited) {
            Write-Host ('ERROR: Server exited prematurely (code ' + $serverProc.ExitCode + ')')
            Write-Host '--- stderr ---'
            if (Test-Path $stderrLog) { Get-Content $stderrLog -Tail 30 }
            Write-Host '--- stdout (last 30) ---'
            if (Test-Path $stdoutLog) { Get-Content $stdoutLog -Tail 30 }
            exit 1
        }
        Write-Host ('  Attempt ' + $attempts + ': not ready yet...')
    }
}

if (-not $ready) {
    Write-Host ('ERROR: Server not ready within ' + ($maxAttempts * 5) + 's')
    if (-not $serverProc.HasExited) { Stop-Process -Id $serverProc.Id -Force -ErrorAction SilentlyContinue }
    exit 1
}

# Run benchmark
Write-Host ''
Write-Host '=== Running PIQA benchmark ==='
Set-Location $benchDir
python bench.py --url $benchUrl --task piqa --mode score --output $resultFile --timeout 300

$benchExit = $LASTEXITCODE

# Kill server
Write-Host ''
Write-Host ('Benchmark complete (exit ' + $benchExit + '). Killing server PID ' + $serverProc.Id)
if (-not $serverProc.HasExited) { Stop-Process -Id $serverProc.Id -Force -ErrorAction SilentlyContinue }

if ($benchExit -eq 0) {
    Write-Host ('Results saved to ' + $resultFile)
} else {
    Write-Host ('Benchmark exited with code ' + $benchExit)
}
