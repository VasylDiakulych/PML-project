"""Paired bootstrap confidence intervals for the intervention results.

Reads per_row.csv from compare_interventions.py. For each condition it reports the
mean and a 95% confidence interval of
  gt_diff      gt_new - gt_base  (does the intervention change the match with the real review?)
  bert_change  how much the explanation changed
Leave-one-out rows are first averaged per pair, so every pair counts once.
Pass a second per_row.csv (e.g. the reorder control) to include its conditions as well.

    python bootstrap_stats.py runs/interventions/per_row.csv runs/reorder/per_row.csv
"""
import csv
import random
import sys
from collections import defaultdict

B = 2000


def ci(values, rng):
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return sum(values) / n, means[int(0.025 * B)], means[int(0.975 * B) - 1]


def main():
    by_cond = defaultdict(lambda: defaultdict(list))   # condition -> pair -> rows
    for path in sys.argv[1:]:
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                c = r["condition"]
                key = "loo:all" if c.startswith("loo:") else c
                by_cond[key][r["pair_id"]].append(r)

    rng = random.Random(0)
    print(f"{'condition':10s} {'pairs':>6s}   {'gt_new - gt_base [95% CI]':>34s}   {'bert_change [95% CI]':>30s}")
    for c in ["reorder", "none", "swap", "loo:all"]:
        if c not in by_cond:
            continue
        pairs = by_cond[c]
        gt = [sum(float(r["gt_new"]) - float(r["gt_base"]) for r in rs) / len(rs) for rs in pairs.values()]
        ch = [sum(float(r["bert_change"]) for r in rs) / len(rs) for rs in pairs.values()]
        m1, lo1, hi1 = ci(gt, rng)
        m2, lo2, hi2 = ci(ch, rng)
        flag = "  (CI excludes 0)" if lo1 > 0 or hi1 < 0 else ""
        print(f"{c:10s} {len(pairs):6d}   {m1:+.4f} [{lo1:+.4f}, {hi1:+.4f}]{flag:17s}   {m2:.4f} [{lo2:.4f}, {hi2:.4f}]")


if __name__ == "__main__":
    main()
