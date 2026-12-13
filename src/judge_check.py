"""Check a judge model against the manual pilot labels before using it for RAGAS.

For each of the 50 pilot explanations, the judge runs RAGAS faithfulness on the same
prompt context the annotator saw. An explanation counts as flagged if at least one
statement is judged unsupported. This is compared with the manual label "contains
details found nowhere in the prompt" (non-empty details_not_in_prompt).

    python judge_check.py pilot_annotated.csv --models deepseek-v4.1-flash glm-5.3 --out runs/judge_check
"""
import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor

from llm_judge import DEFAULT_MODEL, JudgeError, context_from_parts, faithfulness

UNITS = ["U1", "U2", "I1", "I2", "P1", "P2"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pilot_csv")
    ap.add_argument("--models", nargs="+", default=[DEFAULT_MODEL])
    ap.add_argument("--out", default="judge_check")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = list(csv.DictReader(open(args.pilot_csv, encoding="utf-8-sig")))

    for model in args.models:
        def run(r):
            ctx, title = context_from_parts(r["target_header"], {u: r[u] for u in UNITS})
            try:
                res = faithfulness(f"Why would the user enjoy {title}?", r["explanation"], ctx, model)
            except (JudgeError, json.JSONDecodeError, KeyError) as e:
                res = {"score": None, "error": str(e)}
            return {"id": r["id"], "manual_found_nowhere": bool(r["details_not_in_prompt"].strip(" ;")), **res}

        with ThreadPoolExecutor(args.workers) as ex:
            results = list(ex.map(run, rows))
        with open(os.path.join(args.out, f"{model}.jsonl"), "w") as f:
            for x in results:
                f.write(json.dumps(x) + "\n")

        ok = [x for x in results if x.get("score") is not None]
        tp = sum(1 for x in ok if x["manual_found_nowhere"] and x["score"] < 1)
        fn = sum(1 for x in ok if x["manual_found_nowhere"] and x["score"] == 1)
        fp = sum(1 for x in ok if not x["manual_found_nowhere"] and x["score"] < 1)
        tn = sum(1 for x in ok if not x["manual_found_nowhere"] and x["score"] == 1)
        print(f"\n== {model}: {len(ok)} of {len(rows)} judged ({len(rows) - len(ok)} errors)")
        print(f"  agreement with manual label: {(tp + tn) / max(1, len(ok)):.0%}")
        print(f"  manual 'found nowhere' rows flagged by judge: {tp} of {tp + fn}")
        print(f"  rows without such details flagged anyway:     {fp} of {fp + tn}")
        print(f"  mean faithfulness score: {sum(x['score'] for x in ok) / max(1, len(ok)):.3f}")
    print(f"\nDetails per row: {args.out}/<model>.jsonl")


if __name__ == "__main__":
    main()
