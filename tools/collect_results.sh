#!/bin/bash
# Copies the small result files from the cluster run folder into results/ of this
# repository. Large files (generated explanations, prompts, model weights) stay out.
#
#   bash tools/collect_results.sh /storage/brno2/home/<login>/grefer-faith/runs
#
# Run it from the repository root. Files that do not exist are skipped.
set -uo pipefail
RUNS=${1:?usage: collect_results.sh <path to runs/>}
OUT=results
mkdir -p "$OUT"

copy() {  # copy <source relative to runs/> <target relative to results/>
  if [ -f "$RUNS/$1" ]; then
    mkdir -p "$(dirname "$OUT/$2")"
    cp "$RUNS/$1" "$OUT/$2"
    echo "copied  $1"
  else
    echo "missing $1"
  fi
}

# Section 4.2, reproduction (summaries are printed into the job logs; keep them if saved)
copy reproduction_bertscore.txt         reproduction/bertscore.txt
copy phrase_stats.txt                   reproduction/phrase_stats.txt

# Section 4.4, interventions
copy interventions/summary.txt          interventions/summary.txt
copy interventions/per_row.csv          interventions/per_row.csv
copy reorder/summary.txt                interventions/reorder_summary.txt
copy reorder/per_row.csv                interventions/reorder_per_row.csv
copy reorder/bootstrap.txt              interventions/bootstrap.txt

# Section 4.5 and 4.6, planted evidence
copy planted/ground_truth.txt           planted/ground_truth.txt
copy planted/protocol_scores.jsonl      planted/protocol_scores.jsonl
copy planted/result.txt                 planted/result.txt

# Section 4.6, RAGAS
copy judge_check_summary_deepseek-v4.1-flash.txt   ragas/judge_check_summary.txt
copy corrupted/summary_deepseek-v4.1-flash.txt     ragas/corrupted_summary.txt
copy corrupted/ragas_deepseek-v4.1-flash.jsonl     ragas/corrupted_ragas.jsonl
copy planted/ragas_deepseek-v4.1-flash.jsonl       ragas/planted_ragas.jsonl

echo
du -sh "$OUT"
echo "Check sizes before committing: GitHub rejects files over 100 MB."
