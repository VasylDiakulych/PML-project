"""Print greedy and sampled explanations side by side for a few test pairs.

    python show_samples.py runs/decoding/greedy.jsonl runs/decoding/sample_T0.7.jsonl ... --n 10
"""
import argparse
import json
import re
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("files", nargs="+")
ap.add_argument("--n", type=int, default=10)
args = ap.parse_args()

by_id = defaultdict(list)
order = []
for path in args.files:
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r["id"] not in by_id:
                    order.append(r)
                by_id[r["id"]].append((r.get("decoding", "greedy"), r["explanation"]))

for r in order[: args.n]:
    m = re.search(r"Business title: (.*?)\. Business profile:", r["prompt"])
    print("=" * 80)
    print(m.group(1) if m else r["id"])
    print("  REAL REVIEW-BASED:", r.get("chosen", "").replace("### ", ""))
    for dec, text in by_id[r["id"]]:
        print(f"  [{dec}] {text}")
