FULL-SCALE PDNNET REPRODUCTION GUIDE (WINDOWS + RTX 5080 16GB + 128GB RAM)
===========================================================================

FOLDER SETUP
------------
1. Create a folder on your fast SSD, e.g.:
     C:\CircuitNet_Local\
2. Download from your Google Drive (easiest: install Google Drive for Desktop,
   sign in, and copy these two folders into C:\CircuitNet_Local\):
     C:\CircuitNet_Local\IR_drop_features\   (~25 GB: IR_drop, power_all, power_i, power_s, power_sca, power_t.tar.gz.00..10)
     C:\CircuitNet_Local\place-DEF\          (~53 GB: DEF-place-0.tar.gz .. DEF-place-20.tar.gz)

STEP 1: ENVIRONMENT SETUP (~15 mins)
------------------------------------
Open PowerShell in this folder (full_scale_rtx5080) and run:

  python -m venv venv
  .\venv\Scripts\Activate.ps1
  pip install --upgrade pip
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
  pip install numpy opencv-python scipy scikit-image scikit-learn matplotlib tqdm

Verify RTX 5080 is detected:
  python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

(If PowerShell blocks Activate.ps1, run once: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned)

STEP 2: FULL PREPROCESSING (~15-25 mins on 24-core Ultra 9 285K + SSD)
----------------------------------------------------------------------
Edit BASE_DIR at the top of 02_preprocess_full.py if you used a different drive/path, then run:

  python 02_preprocess_full.py

Outputs saved to C:\CircuitNet_Local\processed\:
  - X4_tr.npy (7078, 4, 256, 256), Y_tr.npy (7078, 1, 256, 256)
  - X4_te.npy (3164, 4, 256, 256), Y_te.npy (3164, 1, 256, 256)
  - power_t_all.npy (10242, 20, 256, 256) float16 (~26.8 GB)
  - def_rails_all.npy (10242, 2, 256, 256) uint8 (~1.34 GB)
  - names_full.txt

STEP 3: TRAIN & EVALUATE FULL-SCALE DUAL-BRANCH PDNNET (~45-65 mins on RTX 5080)
--------------------------------------------------------------------------------
Run:
  python 03_train_full_pdnnet.py

Outputs saved to C:\CircuitNet_Local\outputs\:
  - train_log_full_pdnnet.txt     (timestamped epoch + final metrics log)
  - full_pdnnet_s0.pt             (trained model weights)
  - full_pdnnet_predictions.png   (qualitative truth vs prediction vs error plot)
