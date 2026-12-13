"""Summarize how explanations change under each intervention.

Per condition it reports:
  identical    share of explanations word-for-word equal to the baseline
  word_change  1 - unigram F1 between baseline and intervened explanation (0 = same words)
  bert_change  1 - BERTScore F1 (rescaled) between baseline and intervened explanation
  gt_base      BERTScore F1 of the baseline explanations vs the ground truth (same pairs)
  gt_new       BERTScore F1 of the intervened explanations vs the ground truth
Leave-one-out rows are also pooled by unit type (loo:U, loo:I, loo:P) and overall (loo:all).

    python compare_interventions.py runs/interventions/generated.jsonl --csv runs/interventions/per_row.csv
"""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict


def toks(s):
    return re.findall(r"[a-z0-9']+", s.lower())


def unigram_f1(a, b):
    ca, cb = Counter(toks(a)), Counter(toks(b))
    common = sum((ca & cb).values())
    if not ca or not cb or not common:
        return 0.0
    p, r = common / sum(cb.values()), common / sum(ca.values())
    return 2 * p * r / (p + r)


def strip(s):
    return (s.split("### ", 1)[1] if "### " in s else s).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("generated")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--no_bertscore", action="store_true")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.generated) if l.strip()]
    for r in rows:
        r["chosen_clean"] = strip(r.get("chosen", ""))
        r["identical"] = r["explanation"].strip() == r["baseline_explanation"].strip()
        r["word_change"] = 1 - unigram_f1(r["baseline_explanation"], r["explanation"])

    if not args.no_bertscore:
        import evaluate
        bs = evaluate.load("bertscore")

        def score(preds, refs):
            return bs.compute(predictions=preds, references=refs, lang="en",
                              rescale_with_baseline=True)["f1"]
        f_bb = score([r["explanation"] for r in rows], [r["baseline_explanation"] for r in rows])
        f_new = score([r["explanation"] for r in rows], [r["chosen_clean"] for r in rows])
        base_by_pair = {r["pair_id"]: (r["baseline_explanation"], r["chosen_clean"]) for r in rows}
        pairs = list(base_by_pair)
        f_base = dict(zip(pairs, score([base_by_pair[p][0] for p in pairs],
                                       [base_by_pair[p][1] for p in pairs])))
        for r, a, b in zip(rows, f_bb, f_new):
            r["bert_change"], r["gt_new"], r["gt_base"] = 1 - a, b, f_base[r["pair_id"]]

    groups = defaultdict(list)
    for r in rows:
        c = r["condition"]
        groups[c].append(r)
        if c.startswith("loo:"):
            groups["loo:" + c[4]].append(r)
            groups["loo:all"].append(r)

    cols = ["identical", "word_change"] + ([] if args.no_bertscore else ["bert_change", "gt_base", "gt_new"])
    order = ["reorder", "none", "swap", "loo:all", "loo:U", "loo:I", "loo:P"] + sorted(
        g for g in groups if g.startswith("loo:") and len(g) == 6)
    print(f"{'condition':10s} {'n':>6s} " + " ".join(f"{c:>12s}" for c in cols))
    for g in order:
        if g not in groups:
            continue
        rs = groups[g]
        vals = [sum(float(r[c]) for r in rs) / len(rs) for c in cols]
        print(f"{g:10s} {len(rs):6d} " + " ".join(
            f"{v:12.1%}" if c == "identical" else f"{v:12.4f}" for c, v in zip(cols, vals)))

    if args.csv:
        keys = ["pair_id", "condition", "removed", "identical", "word_change"] + cols[2:] + [
            "baseline_explanation", "explanation", "chosen_clean"]
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({**r, "removed": ";".join(r["removed"])})
        print("per-row results written to", args.csv)


if __name__ == "__main__":
    main()
