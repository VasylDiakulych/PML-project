"""Build intervened prompts from the baseline run, for generate.py.

Conditions (only for pairs whose prompt has at least one evidence unit):
  none        all retrieved evidence removed (G-Refer's own layout for pruned pairs)
  swap        evidence replaced by the evidence of another random pair (control)
  loo:<unit>  one unit removed (U1, U2, I1, I2, P1, P2), one row per unit
  reorder     same units in reversed order within users, items and paths
              (content-preserving calibration control; only pairs where the order changes)

Every output row keeps the baseline explanation and the ground truth, so the
comparison script needs only the generated file.

    python make_interventions.py runs/test_baseline.jsonl runs/interventions/prompts.jsonl
"""
import argparse
import json
import random

from evidence import ParseError, intervene, parse, serialize, GPrompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline", help="generate.py output on the test set")
    ap.add_argument("out")
    ap.add_argument("--conditions", default="none,swap,loo")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="first N eligible pairs only")
    args = ap.parse_args()
    conds = set(args.conditions.split(","))

    base = []
    with open(args.baseline) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            try:
                p = parse(r["prompt"])
            except ParseError:
                continue
            if p.has_context and p.units():
                base.append((r, p))
    base = base[: args.limit]

    rng = random.Random(args.seed)
    n = 0
    with open(args.out, "w") as out:
        def emit(r, cond, removed, q):
            nonlocal n
            out.write(json.dumps({
                "id": f"{r['id']}|{cond}", "pair_id": r["id"], "condition": cond,
                "removed": removed, "prompt": serialize(q),
                "chosen": r.get("chosen", ""), "baseline_explanation": r["explanation"],
            }) + "\n")
            n += 1

        for k, (r, p) in enumerate(base):
            units = list(p.units())
            if "none" in conds:
                emit(r, "none", units, intervene(p, remove=set(units)))
            if "swap" in conds:
                # evidence of a different random pair, rendered with this pair's header
                j = rng.randrange(len(base) - 1)
                j = j + 1 if j >= k else j
                donor = base[j][1]
                q = GPrompt(header=p.header, users=donor.users, items=donor.items, paths=donor.paths)
                emit(r, "swap", units, q)
            if "reorder" in conds and max(len(p.users), len(p.items), len(p.paths)) > 1:
                q = GPrompt(header=p.header, users=p.users[::-1], items=p.items[::-1], paths=p.paths[::-1])
                emit(r, "reorder", [], q)
            if "loo" in conds:
                for u in units:
                    emit(r, f"loo:{u}", [u], intervene(p, remove={u}))
    print(f"{len(base)} pairs with evidence, wrote {n} prompts to {args.out}")


if __name__ == "__main__":
    main()
