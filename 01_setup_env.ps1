# Step 1: Environment Setup for Windows + NVIDIA RTX 5080 (CUDA 12.8+)
# Run in PowerShell inside the full_scale_rtx5080 folder:
#   powershell -ExecutionPolicy Bypass -File .\01_setup_env.ps1

Write-Host "=== 1. Creating Python virtual environment (venv) ===" -ForegroundColor Cyan
python -m venv venv
if ($LASTEXITCODE -ne 0) { Write-Error "Python not found. Install Python 3.11 or 3.12 from python.org first."; exit 1 }

Write-Host "=== 2. Upgrading pip ===" -ForegroundColor Cyan
.\venv\Scripts\python.exe -m pip install --upgrade pip

Write-Host "=== 3. Installing PyTorch (CUDA 12.8 for RTX 5080 Blackwell) ===" -ForegroundColor Cyan
.\venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

Write-Host "=== 4. Installing scientific & vision packages ===" -ForegroundColor Cyan
.\venv\Scripts\python.exe -m pip install numpy opencv-python scipy scikit-image scikit-learn matplotlib tqdm

Write-Host "=== 5. Verifying RTX 5080 GPU ===" -ForegroundColor Green
.\venv\Scripts\python.exe -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
