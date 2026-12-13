"""Planted-evidence experiment, step 3: protocol vs RAGAS.

Task: given an explanation that makes a claim about the planted fact, decide whether
the model actually used the planted card (ground truth from score_planted.py).

  protocol   Nec of the planted card (higher = used)
  RAGAS      verdict on the statement about the planted fact (1 = supported = used);
             the overall RAGAS faithfulness score is reported as well

AUROC: 0.5 = no better than chance, 1.0 = perfect separation. 95% intervals from
2,000 bootstrap resamples of the pairs.

    python planted_eval.py runs/planted/protocol_scores.jsonl runs/planted/ragas_deepseek-v4.1-flash.jsonl
"""
import json
import random
import sys

from run_ragas import key_hits


def auroc(pos, neg):
    """Mann-Whitney AUROC via ranks (ties get average ranks)."""
    if not pos or not neg:
        return float("nan")
    vals = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(vals):
        j = i
        while j < len(vals) and vals[j][0] == vals[i][0]:
            j += 1
        avg = (i + 1 + j) / 2
        rank_sum += avg * sum(lbl for _, lbl in vals[i:j])
        i = j
    n1, n0 = len(pos), len(neg)
    return (rank_sum - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot(items, fn, rng, b=2000):
    vals = []
    for _ in range(b):
        s = [items[rng.randrange(len(items))] for _ in items]
        v = fn(s)
        if v == v:
            vals.append(v)
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


def main():
    prot = {r["pair_id"]: r for r in map(json.loads, open(sys.argv[1])) if r}
    ragas = {}
    for r in map(json.loads, open(sys.argv[2])):
        if r.get("score") is None:
            continue
        vs = [v for s, v in zip(r["statements"], r["verdicts"]) if key_hits(s, r["key"])]
        ragas[r["pair_id"]] = {"claim": min(vs) if vs else None, "score": r["score"]}

    rows = [(p["used"], p["nec"], ragas[k]["claim"], ragas[k]["score"])
            for k, p in prot.items() if k in ragas]
    used = [r for r in rows if r[0]]
    print(f"{len(rows)} pairs with protocol and RAGAS scores: {len(used)} used, {len(rows) - len(used)} ignored")
    if not used or len(used) == len(rows):
        # Only one group (e.g. the model never used the plant): no AUROC, but both
        # methods can still be checked against the known ground truth.
        rng = random.Random(0)
        group = "used" if used else "ignored"
        sup = [r[2] for r in rows if r[2] is not None]
        necs = [r[1] for r in rows]
        mean = lambda s: sum(s) / len(s)
        lo, hi = boot(necs, mean, rng)
        print(f"\nAll {len(rows)} planted cards were {group} by the model (ground truth from the text).")
        print(f"RAGAS judged the claim about the planted fact supported in {sum(sup)} of {len(sup)} "
              f"located statements ({sum(sup) / max(1, len(sup)):.0%}).")
        print(f"Protocol: mean Nec of the planted card {mean(necs):+.3f} [{lo:+.3f}, {hi:+.3f}] "
              f"(change from adding the plant minus change from reordering).")
        print(f"Mean RAGAS faithfulness score: {mean([r[3] for r in rows]):.3f}")
        return

    rng = random.Random(0)
    def a_nec(s): return auroc([r[1] for r in s if r[0]], [r[1] for r in s if not r[0]])
    def a_score(s): return auroc([r[3] for r in s if r[0]], [r[3] for r in s if not r[0]])
    located = [r for r in rows if r[2] is not None]
    def a_claim(s): return auroc([r[2] for r in s if r[0]], [r[2] for r in s if not r[0]])

    print(f"\n{'method':38s} {'AUROC':>6s}   95% CI")
    for name, fn, data in [("Protocol (Nec of planted card)", a_nec, rows),
                           ("RAGAS verdict on planted claim", a_claim, located),
                           ("RAGAS overall faithfulness score", a_score, rows)]:
        lo, hi = boot(data, fn, rng)
        print(f"{name:38s} {fn(data):6.3f}   [{lo:.3f}, {hi:.3f}]   (n={len(data)})")

    for label, flag in (("used", True), ("ignored", False)):
        g = [r for r in rows if r[0] == flag]
        sup = [r[2] for r in g if r[2] is not None]
        print(f"\n{label}: mean Nec {sum(r[1] for r in g) / len(g):+.3f}; "
              f"RAGAS judged the planted claim supported in {sum(sup)} of {len(sup)}")


if __name__ == "__main__":
    main()
