$ErrorActionPreference = 'Stop'

$port      = 8010
$serverExe = 'D:\AI\llama.cpp-fork-build\bin\llama-server.exe'
$modelDir  = 'D:\AI\Agent playground\models'
$logDir    = 'C:\Users\TomTheHand\.openclaw\logs\llama.cpp'
$logName   = 'arc-e2b-q2'
$stdoutLog = Join-Path $logDir ($logName + '.log')
$stderrLog = Join-Path $logDir ($logName + '.err')
$benchDir  = 'D:\AI\llama.cpp-fork\bench'
$resultFile = Join-Path $benchDir 'results\arc_e2b_q2_test_20260627.json'

if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Force $logDir | Out-Null }

# Kill any existing server on port 8010
$listeners = Get-NetTCPConnection -LocalAddress 127.0.0.1 -LocalPort $port -State Listen -ErrorAction SilentlyContinue
if ($listeners) {
    foreach ($listener in $listeners) {
        $targetPid = $listener.OwningProcess
        try { Stop-Process -Id $targetPid -Force -ErrorAction Stop } catch {}
    }
    Start-Sleep -Seconds 3
}

$env:GGML_VK_DISABLE_COOPMAT = '1'

$modelPath  = Join-Path $modelDir 'gemma-4-E2B-it-qat-UD-Q2_K_XL.gguf'
$mmprojPath = Join-Path $modelDir 'mmproj-gemma-4-E2B-it-qat-F16.gguf'

# Verify files exist
foreach ($p in @($modelPath, $mmprojPath, $serverExe)) {
    if (-not (Test-Path -LiteralPath $p)) {
        Write-Host ('ERROR: File not found: ' + $p)
        exit 1
    }
}

# No draft model needed for /score (single forward pass, no generation)
$argParts = @(
    '--model', "`"$modelPath`"",
    '--mmproj', "`"$mmprojPath`"",
    '--ctx-size', '8192',
    '--parallel', '2',
    '--n-gpu-layers', '9999',
    '--flash-attn', 'on',
    '--no-warmup',
    '--cache-type-k', 'q8_0',
    '--cache-type-v', 'q8_0',
    '--temp', '1.0',
    '--host', '127.0.0.1',
    '--port', $port.ToString()
)
$argString = $argParts -join ' '

Write-Host ('Launching server: ' + $serverExe)
Write-Host ('Model: gemma-4-E2B-it-qat-UD-Q2_K_XL.gguf')
Write-Host ('Args: ' + $argString)

$serverProc = Start-Process -FilePath $serverExe -ArgumentList $argString -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru -NoNewWindow

Write-Host ('Server PID: ' + $serverProc.Id + ' - waiting for readiness on port ' + $port)

# Wait for server to be ready
$ready = $false
$attempts = 0
$maxAttempts = 120
while (-not $ready -and $attempts -lt $maxAttempts) {
    $attempts++
    Start-Sleep -Seconds 5
    try {
        Invoke-RestMethod -Uri ('http://127.0.0.1:' + $port + '/health') -Method GET -TimeoutSec 5 -ErrorAction Stop | Out-Null
        $ready = $true
        Write-Host ('Server ready after ' + ($attempts * 5) + 's')
    } catch {
        if ($serverProc.HasExited) {
            Write-Host ('ERROR: Server process exited prematurely (exit code ' + $serverProc.ExitCode + ')')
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
    Write-Host ('ERROR: Server failed to become ready within ' + ($maxAttempts * 5) + 's')
    if (-not $serverProc.HasExited) { Stop-Process -Id $serverProc.Id -Force -ErrorAction SilentlyContinue }
    exit 1
}

# Run benchmark
Write-Host ''
Write-Host '=== Running ARC-Challenge benchmark ==='
Set-Location $benchDir
python bench.py --url ('http://127.0.0.1:' + $port) --task arc-challenge --mode score --split test --workers 2 --output $resultFile --timeout 300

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
