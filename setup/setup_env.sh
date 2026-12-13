#!/bin/bash
# Creates the Python environment on storage. Run once, inside an interactive
# job (see README), not on the frontend.
set -euo pipefail
source "$(dirname "$0")/config.sh"
mkdir -p "$PROJ" "$HF_HOME" "$PIP_CACHE_DIR" "$PROJ/tmp" "$RUNS"

set +u   # module/activate scripts use unset variables
module add mambaforge
mamba create -y --prefix "$ENV" python=3.11
mamba activate "$ENV"          # if this fails: source activate "$ENV"
set -u

# PyTorch wheels ship their own CUDA runtime; the node only needs the driver.
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r "$(dirname "$0")/requirements.txt"

python - <<'PY'
import torch, transformers, peft
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
print("transformers", transformers.__version__, "| peft", peft.__version__)
PY
