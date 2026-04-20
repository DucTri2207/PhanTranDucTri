# Colab CPU Training Runbook

This runbook describes the recommended way to set up and run the `PhanTranDucTri` repository on Google Colab with a Linux CPU runtime.

It is written for the current repository layout:

- `baseline_cpu/`
- `amdgt_topofuzzy_cpu/`
- `AMDGT/`
- `results_cpu/`

The procedure below is designed to:

- run on Colab Linux with a reproducible Python environment,
- avoid `CondaToSNonInteractiveError`,
- avoid silent output buffering during long training runs,
- save logs and CSV results into Google Drive.

## 1. Recommended Runtime

Use a standard Google Colab runtime on Linux.

Recommended settings:

- Hardware accelerator: `None`
- Runtime type: standard Colab Linux runtime

This repository is configured here for `CPU-only` execution.

## 2. Important Notes Before Running

- Do not use the original Windows setup script `setup_cpu_env.ps1` on Colab.
- Do not rely on `%%bash` for long training runs if you need live logs in the notebook output.
- Prefer `conda run --no-capture-output` for training commands on Colab.
- For long-running jobs, write logs to `/content/*.log` first, then copy them to Google Drive after training completes.

## 3. Mount Google Drive

Run this in a regular Colab code cell:

```python
from google.colab import drive
drive.mount('/content/drive')
```

## 4. Install Miniforge And Create The Environment

Run this in a Colab cell:

```bash
%%bash
set -euo pipefail

export PYTHONPATH=""
export CONDA_DIR=/usr/local/miniforge

if [ ! -d "$CONDA_DIR" ]; then
  wget -qO /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash /tmp/miniforge.sh -b -p "$CONDA_DIR"
fi

source "$CONDA_DIR/etc/profile.d/conda.sh"
conda config --set always_yes yes --set changeps1 no

if ! conda env list | awk '{print $1}' | grep -qx amdgt39; then
  conda create -n amdgt39 python=3.9
fi
```

## 5. Clone Or Update The Repository

If this is the first run:

```bash
%%bash
set -euo pipefail

cd /content
if [ ! -d /content/PhanTranDucTri ]; then
  git clone https://github.com/DucTri2207/PhanTranDucTri.git
fi
```

If the repository is already present and you want the latest code:

```bash
%%bash
set -euo pipefail

cd /content/PhanTranDucTri
git pull origin main
git rev-parse --short HEAD
```

The logging patch for Colab live output is included from commit:

```text
b1a0b1d
```

## 6. Install Dependencies

Run:

```bash
%%bash
set -euo pipefail

source /usr/local/miniforge/etc/profile.d/conda.sh
conda activate amdgt39

cd /content/PhanTranDucTri
python -m pip install --upgrade pip setuptools wheel

pip install torch==1.13.1 --index-url https://download.pytorch.org/whl/cpu
pip install dgl==0.9.0
pip install networkx==2.8.4 numpy==1.23.5 scipy==1.10.1 pandas==1.5.3 scikit-learn==1.1.3
```

## 7. Verify The Environment

Run:

```bash
%%bash
set -euo pipefail

source /usr/local/miniforge/etc/profile.d/conda.sh
conda activate amdgt39

python -c "import sys, torch, dgl, sklearn; print(sys.version); print('torch=', torch.__version__, 'cuda=', torch.cuda.is_available()); print('dgl=', dgl.__version__); print('sklearn=', sklearn.__version__)"
```

Expected behavior:

- Python is `3.9.x`
- `torch.cuda.is_available()` prints `False`
- DGL imports successfully

## 8. Create Result Directories On Google Drive

Run:

```bash
%%bash
set -euo pipefail

mkdir -p /content/drive/MyDrive/PhanTranDucTri_runs/C-dataset/baseline_cpu
mkdir -p /content/drive/MyDrive/PhanTranDucTri_runs/C-dataset/amdgt_topofuzzy_cpu_paperC
mkdir -p /content/drive/MyDrive/PhanTranDucTri_runs/summary
```

## 9. Smoke Test Before Full Training

This confirms that the repository and the environment work before launching a long run.

```bash
%cd /content/PhanTranDucTri
!PYTHONUNBUFFERED=1 /usr/local/miniforge/bin/conda run --no-capture-output -n amdgt39 \
python -u amdgt_topofuzzy_cpu/train_DDA_topofuzzy_cpu.py \
  --dataset C-dataset \
  --device cpu \
  --epochs 3 \
  --max_folds 1 \
  --early_stop_patience 50 \
  --cpu_threads 2 \
  --log_every 1 \
  --save_csv false \
  --neighbor 5 \
  --lr 1e-4 \
  --weight_decay 1e-3 \
  --gt_layer 2 \
  --gt_head 2 \
  --gt_out_dim 256 \
  --hgt_layer 2 \
  --hgt_head 8 \
  --hgt_out_dim 256 \
  --hgt_in_dim 256 \
  --hgt_head_dim 32 \
  --dropout 0.2 \
  --topo_dim 32 \
  --gate_l1 5e-5
```

If this works, you should see stage logs such as:

```text
[amdgt_topofuzzy_cpu] boot ...
[amdgt_topofuzzy_cpu] prepare_runtime_dataset
[amdgt_topofuzzy_cpu] prepare_topofuzzy_data
...
```

## 10. Full Training For Improved Model On `C-dataset`

This command uses the paper-style parameter set for the `C-dataset` in the improved runner.

```bash
%cd /content/PhanTranDucTri
!PYTHONUNBUFFERED=1 /usr/local/miniforge/bin/conda run --no-capture-output -n amdgt39 \
python -u amdgt_topofuzzy_cpu/train_DDA_topofuzzy_cpu.py \
  --dataset C-dataset \
  --device cpu \
  --k_fold 10 \
  --epochs 1000 \
  --early_stop_patience 50 \
  --cpu_threads 2 \
  --log_every 1 \
  --save_csv true \
  --save_dir /content/drive/MyDrive/PhanTranDucTri_runs/C-dataset/amdgt_topofuzzy_cpu_paperC \
  --neighbor 5 \
  --lr 1e-4 \
  --weight_decay 1e-3 \
  --gt_layer 2 \
  --gt_head 2 \
  --gt_out_dim 256 \
  --hgt_layer 2 \
  --hgt_head 8 \
  --hgt_out_dim 256 \
  --hgt_in_dim 256 \
  --hgt_head_dim 32 \
  --dropout 0.2 \
  --topo_dim 32 \
  --gate_l1 5e-5 \
  2>&1 | tee /content/train_topofuzzy_C_paper.log
```

## 11. Full Training For Baseline On `C-dataset`

Use this when you need a direct baseline comparison under the same Colab CPU environment.

```bash
%cd /content/PhanTranDucTri
!PYTHONUNBUFFERED=1 /usr/local/miniforge/bin/conda run --no-capture-output -n amdgt39 \
python -u baseline_cpu/train_DDA_baseline_cpu.py \
  --dataset C-dataset \
  --device cpu \
  --k_fold 10 \
  --epochs 1000 \
  --early_stop_patience 50 \
  --cpu_threads 2 \
  --log_every 1 \
  --save_csv true \
  --save_dir /content/drive/MyDrive/PhanTranDucTri_runs/C-dataset/baseline_cpu \
  --neighbor 5 \
  --lr 1e-4 \
  --weight_decay 1e-3 \
  2>&1 | tee /content/train_baseline_C.log
```

## 12. Copy Final Logs And Summary Files To Google Drive

Run after training completes:

```bash
%%bash
set -euo pipefail

cp /content/train_topofuzzy_C_paper.log \
   /content/drive/MyDrive/PhanTranDucTri_runs/C-dataset/amdgt_topofuzzy_cpu_paperC/

if [ -f /content/train_baseline_C.log ]; then
  cp /content/train_baseline_C.log \
     /content/drive/MyDrive/PhanTranDucTri_runs/C-dataset/baseline_cpu/
fi

cp /content/PhanTranDucTri/results_cpu/final_comparison.csv \
   /content/drive/MyDrive/PhanTranDucTri_runs/summary/final_comparison_C.csv

find /content/drive/MyDrive/PhanTranDucTri_runs -maxdepth 4 -type f | sort
```

## 13. Background Execution Mode

If Colab live output is unstable, use background execution and inspect the log file manually.

Start training in the background:

```bash
%cd /content/PhanTranDucTri
!bash -lc 'PYTHONUNBUFFERED=1 nohup /usr/local/miniforge/bin/conda run --no-capture-output -n amdgt39 python -u amdgt_topofuzzy_cpu/train_DDA_topofuzzy_cpu.py --dataset C-dataset --device cpu --k_fold 10 --epochs 1000 --early_stop_patience 50 --cpu_threads 2 --log_every 1 --save_csv true --save_dir /content/drive/MyDrive/PhanTranDucTri_runs/C-dataset/amdgt_topofuzzy_cpu_paperC --neighbor 5 --lr 1e-4 --weight_decay 1e-3 --gt_layer 2 --gt_head 2 --gt_out_dim 256 --hgt_layer 2 --hgt_head 8 --hgt_out_dim 256 --hgt_in_dim 256 --hgt_head_dim 32 --dropout 0.2 --topo_dim 32 --gate_l1 5e-5 > /content/train_topofuzzy_C_paper.log 2>&1 < /dev/null & echo $! > /content/train.pid'
!cat /content/train.pid
```

Inspect the log:

```bash
!tail -n 50 /content/train_topofuzzy_C_paper.log
```

Refresh again later:

```bash
!tail -n 50 /content/train_topofuzzy_C_paper.log
```

## 14. Common Problems

### `SyntaxError: invalid syntax` after `git pull`

Cause:

- You ran a shell command inside a Python cell.

Fix:

- Use `!git pull origin main`
- or use a `%%bash` cell

### No live logs appear in Colab

Cause:

- `%%bash` may buffer output for long-running commands.

Fix:

- Use `conda run --no-capture-output`
- Use `python -u`
- Use `PYTHONUNBUFFERED=1`
- Prefer `! ...` cells for long-running training commands

### `CondaToSNonInteractiveError`

Cause:

- This usually happens with Miniconda/Anaconda default channels.

Fix:

- Use Miniforge as shown in this runbook.

### Training appears stuck before the first epoch

Cause:

- The dataset preparation and topology feature generation happen before the first fold training message.

Fix:

- Use the updated repository version with stage logs.
- Make sure the repository is at or after commit `b1a0b1d`.

## 15. Output Files To Expect

Typical outputs:

- `/content/train_topofuzzy_C_paper.log`
- `/content/train_baseline_C.log`
- `/content/PhanTranDucTri/results_cpu/final_comparison.csv`
- `/content/drive/MyDrive/PhanTranDucTri_runs/C-dataset/amdgt_topofuzzy_cpu_paperC/*.csv`
- `/content/drive/MyDrive/PhanTranDucTri_runs/C-dataset/baseline_cpu/*.csv`

CSV files generated by the runners follow this schema:

```text
Fold,Best_Epoch,AUC,AUPR,Accuracy,Precision,Recall,F1-score,Mcc
```

The final two rows are:

- `Mean`
- `Std`

## 16. Recommended Workflow

Use this order:

1. Mount Google Drive.
2. Install Miniforge and create `amdgt39`.
3. Clone or pull the latest repository version.
4. Install dependencies.
5. Run the smoke test.
6. Run baseline training.
7. Run improved training.
8. Copy logs and summary files into Google Drive.

This workflow gives the cleanest comparison between the baseline and the improved model under the same Colab CPU environment.
