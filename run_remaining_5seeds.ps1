# Automated 5-Seed Runner (seeds 0..4 for BOTH 04 Novelty and 03 Full Baseline)
# Safe to launch right now in a second PowerShell window while seed=1 is running:
# it waits for any active python training to finish, then skips any seed whose .pt already exists!

$OUT = "U:\Laiba\CircuitNet_Local\outputs"

Write-Host "Checking if a training run is already active..." -ForegroundColor Cyan
while (Get-Process python -ErrorAction SilentlyContinue) {
    Write-Host "[$(Get-Date -Format 'HH:mm:ss')] Waiting for current python run to finish..." -ForegroundColor Yellow
    Start-Sleep -Seconds 30
}

Write-Host "=== Running remaining Novelty (04) seeds (0..4) ===" -ForegroundColor Cyan
foreach ($s in 0, 1, 2, 3, 4) {
    $ckpt = Join-Path $OUT "novelty_film_peak_s$s.pt"
    if (Test-Path $ckpt) {
        Write-Host "[Skip] Novelty seed=$s already exists ($ckpt)" -ForegroundColor DarkGray
        continue
    }
    Write-Host ">>> Starting Novelty seed=$s" -ForegroundColor Green
    .\venv\Scripts\python.exe 04_train_novelty_film_peak.py --seed $s
}

Write-Host "=== Running remaining Full Baseline (03) seeds (0..4) ===" -ForegroundColor Cyan
foreach ($s in 0, 1, 2, 3, 4) {
    $ckpt = Join-Path $OUT "full_pdnnet_s$s.pt"
    if (Test-Path $ckpt) {
        Write-Host "[Skip] Full Baseline seed=$s already exists ($ckpt)" -ForegroundColor DarkGray
        continue
    }
    Write-Host ">>> Starting Full Baseline seed=$s" -ForegroundColor Green
    (Get-Content .\03_train_full_pdnnet.py) -replace '^SEED = \d+', "SEED = $s" | Set-Content .\03_train_full_pdnnet.py
    .\venv\Scripts\python.exe 03_train_full_pdnnet.py
}

if (Test-Path .\05_eval_native_res.py) {
    Write-Host "=== Running Upgrade A: Native-Resolution Eval (05) ===" -ForegroundColor Cyan
    .\venv\Scripts\python.exe 05_eval_native_res.py
}

Write-Host "=== ALL 5-SEED RUNS & NATIVE EVAL COMPLETE ===" -ForegroundColor Green
