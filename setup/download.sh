#!/bin/bash
# Downloads G-Refer code, its processed data and the LLaMA-3-8B base model.
# Run inside an interactive job after setup_env.sh. Needs `huggingface-cli login`
# first, with an account that has been granted access to meta-llama/Meta-Llama-3-8B.
set -euo pipefail
source "$(dirname "$0")/config.sh"
set +u   # module/activate scripts use unset variables
module add mambaforge
mamba activate "$ENV"
set -u
cd "$PROJ"

# 1) G-Refer code
[ -d "$GREFER" ] || git clone https://github.com/Yuhan1i/G-Refer.git "$GREFER"

# 2) Processed data + retrieved paths/nodes (Google Drive folder from the README).
#    gdown can fail on large folders; if it does, download the folder in a browser
#    and copy it with scp into $GREFER/gdrive, then re-run this script.
cd "$GREFER"
gdown --folder "https://drive.google.com/drive/folders/14_fGrwj5En4Atny1OsP2WopN5GzOiOP1" -O gdrive || \
  echo "!! gdown failed - download manually, see README"

# Place folders where G-Refer expects them (G-Refer README):
#   data/, raft_data/                      -> G-Refer root
#   saved_models/, saved_explanations/     -> path_retriever/
for d in data raft_data; do
  if [ -d "gdrive/$d" ] && [ ! -e "$d" ]; then mv "gdrive/$d" .; fi
done
for d in saved_models saved_explanations; do
  if [ -d "gdrive/$d" ] && [ ! -e "path_retriever/$d" ]; then mv "gdrive/$d" path_retriever/; fi
done
ls -la "$GREFER/raft_data" "$RAFT_DIR" || true

# 3) Base model (~16 GB). The original/ folder duplicates the weights, so skip it.
huggingface-cli download meta-llama/Meta-Llama-3-8B \
  --local-dir "$BASE_MODEL" --exclude "original/*"
