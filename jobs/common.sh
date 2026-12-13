# Sourced by every job: environment, scratch cleanup, fast local copy of the model.
set -euo pipefail
source "$PBS_O_WORKDIR/../setup/config.sh"
trap 'clean_scratch' TERM EXIT
set +u                      # module/activate scripts use unset variables
module add mambaforge
mamba activate "$ENV"
set -u
cd "$CODE/src"
nvidia-smi --query-gpu=name,memory.total --format=csv
# Loading 16 GB from network storage is slow; local scratch is much faster.
cp -r "$BASE_MODEL" "$SCRATCHDIR/base"
export LOCAL_BASE=$SCRATCHDIR/base
