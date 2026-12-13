# Shared paths for every script and job. Edit STORAGE_HOME if your project
# should live somewhere other than your home directory.
export STORAGE_HOME=${STORAGE_HOME:-$HOME}
export PROJ=$STORAGE_HOME/grefer-faith
export CODE=$PROJ/code                       # this repository, cloned to the cluster
export ENV=$PROJ/env                         # mamba environment
export GREFER=$PROJ/G-Refer                  # cloned G-Refer repository
export BASE_MODEL=$PROJ/models/Meta-Llama-3-8B
export RAFT_DIR=$GREFER/raft_data/yelp       # check file names after download
export RUNS=$PROJ/runs                       # all our outputs

# Keep caches out of the small default locations.
export HF_HOME=$PROJ/hf_cache
export PIP_CACHE_DIR=$PROJ/pip_cache
export TMPDIR=${SCRATCHDIR:-$PROJ/tmp}

# RAFT data files (G-Refer writes one json object per line). Verify the names
# with `ls $RAFT_DIR` after download and fix these two lines if they differ.
export TRAIN_FILE=$RAFT_DIR/train.json
export TEST_FILE=$RAFT_DIR/test.json
export ADAPTER=$RUNS/raft_yelp/adapter

# API key for the LLM judge (RAGAS). Keep it in a private file outside the
# repository, e.g. $STORAGE_HOME/.einfra_token containing one line:
#   export E_INFRA_API_TOKEN=...
# and make it readable only by you: chmod 600 $STORAGE_HOME/.einfra_token
if [ -f "$STORAGE_HOME/.einfra_token" ]; then source "$STORAGE_HOME/.einfra_token"; fi
