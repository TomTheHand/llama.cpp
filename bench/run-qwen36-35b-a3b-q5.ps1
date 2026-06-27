$ErrorActionPreference = 'Stop'

$modelName = 'qwen36-35b-a3b-q5'
$modelPath = 'D:\AI\Agent playground\models\Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf'
$mmprojPath = 'D:\AI\Agent playground\models\mmproj-Qwen3.6-35B-A3B-F16.gguf'

$port       = 8010
$serverExe  = 'D:\AI\llama.cpp-fork-build\bin\llama-server.exe'
$logDir     = 'C:\Users\TomTheHand\.openclaw\logs\llama.cpp'
$benchDir   = 'D:\AI\llama.cpp-fork\bench'
$logName    = 'test-' + $modelName
$stdoutLog  = Join-Path $logDir ($logName + '.log')
$stderrLog  = Join-Path $logDir ($logName + '.err')
$resultFile = Join-Path $benchDir ('results\piqa_' + $modelName + '_20260626.json')
$benchUrl   = 'http://127.0.0.1:' + $port

if (-not (Test-Path $logDir)) { New-Item -ItemType Directory -Force $logDir | Out-Null }

# Verify files exist
foreach ($p in @($modelPath, $mmprojPath, $serverExe)) {
    if (-not (Test-Path -LiteralPath $p)) {
        Write-Host ('ERROR: File not found: ' + $p)
        exit 1
    }
}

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

# Build properly quoted argument string
$argParts = @(
    '--model', "`"$modelPath`"",
    '--mmproj', "`"$mmprojPath`"",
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

Write-Host ('Launching: ' + $serverExe)
Write-Host ('Model: ' + $modelName + ' (' + [math]::Round((Get-Item $modelPath).Length/1GB,2) + ' GiB)')
Write-Host ('Args: ' + $argString)

$serverProc = Start-Process -FilePath $serverExe -ArgumentList $argString -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -PassThru -NoNewWindow

Write-Host ('Server PID: ' + $serverProc.Id + ' - waiting for readiness...')
Write-Host 'This is a 25 GiB model across two GPUs — loading will take several minutes.'

$ready = $false
$attempts = 0
$maxAttempts = 180  # 15 minutes for a huge model
while (-not $ready -and $attempts -lt $maxAttempts) {
    $attempts++
    Start-Sleep -Seconds 5
    try {
        Invoke-RestMethod -Uri ($benchUrl + '/health') -Method GET -TimeoutSec 5 -ErrorAction Stop | Out-Null
        $ready = $true
        Write-Host ('Server ready after ' + ($attempts * 5) + 's')
    } catch {
        if ($serverProc.HasExited) {
            Write-Host ('ERROR: Server exited (code ' + $serverProc.ExitCode + ')')
            Write-Host '--- stderr ---'
            if (Test-Path $stderrLog) { Get-Content $stderrLog -Tail 30 }
            Write-Host '--- stdout (last 30) ---'
            if (Test-Path $stdoutLog) { Get-Content $stdoutLog -Tail 30 }
            exit 1
        }
        if ($attempts % 12 -eq 0) {
            Write-Host ('  Attempt ' + $attempts + ' (' + ($attempts * 5) + 's)... still loading')
        }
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

Write-Host ''
Write-Host ('Benchmark complete (exit ' + $benchExit + '). Killing server PID ' + $serverProc.Id)
if (-not $serverProc.HasExited) { Stop-Process -Id $serverProc.Id -Force -ErrorAction SilentlyContinue }

if ($benchExit -eq 0) {
    Write-Host ('Results saved to ' + $resultFile)
} else {
    Write-Host ('Benchmark exited with code ' + $benchExit)
}
