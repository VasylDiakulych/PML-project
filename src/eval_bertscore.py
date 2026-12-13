"""Reproduction check: BERTScore against the ground-truth explanations.

Uses the same settings as G-Refer's evaluation/metrics.py (evaluate's bertscore,
lang="en", rescale_with_baseline=True). Run it on the released predictions and on
yours; the reproduction is good if the numbers are close.

    python eval_bertscore.py released=G-Refer/gen_explanations/G-Refer/yelp_pred.jsonl ours=runs/test_baseline.jsonl
"""
import json
import sys

import evaluate
import numpy as np


def load(path):
    preds, refs = [], []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if "source_data" in r:                 # G-Refer format
                ref, pred = r["source_data"]["chosen"], r["output_str"]
            else:                                  # generate.py format
                ref, pred = r["chosen"], r["explanation"]
            strip = lambda s: (s.split("### ", 1)[1] if "### " in s else s).strip()
            preds.append(strip(pred))
            refs.append(strip(ref))
    return preds, refs


def main():
    bertscore = evaluate.load("bertscore")
    for arg in sys.argv[1:]:
        name, path = arg.split("=", 1) if "=" in arg else (arg, arg)
        preds, refs = load(path)
        res = bertscore.compute(predictions=preds, references=refs, lang="en",
                                rescale_with_baseline=True)
        print(f"{name:10s} n={len(preds):5d}  "
              + "  ".join(f"{k}={np.mean(res[k]):.4f}" for k in ("precision", "recall", "f1")))


if __name__ == "__main__":
    main()
