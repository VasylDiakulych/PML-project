"""Sample explanations for the manual citation pilot.

Writes a CSV with one row per explanation, the target profiles, every evidence
unit in its own column, and empty annotation columns to fill in by hand.

    python make_pilot.py yelp_pred.jsonl pilot.csv --n 50 --seed 0
"""
import argparse
import csv
import random

from evidence import ParseError, load_rows, parse

UNIT_COLS = ["U1", "U2", "I1", "I2", "P1", "P2"]
ANNOT_COLS = [
    "cites_specific_evidence",   # yes / no
    "cited_units",               # e.g. "U1;P2" (empty if none)
    "evidence_kind",             # item / neighbour user / attribute / mixed
    "only_target_profiles",      # yes if every claim comes from the target item/user profile
    "details_not_in_prompt",     # claims supported by nothing in the prompt (copy the phrase)
    "notes",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions")
    ap.add_argument("out_csv")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pool = []
    for rid, prompt, expl, _ in load_rows(args.predictions):
        try:
            p = parse(prompt)
        except ParseError:
            continue
        if p.has_context and p.units():
            pool.append((rid, p, expl))
    random.Random(args.seed).shuffle(pool)
    sample = sorted(pool[: args.n], key=lambda x: x[0])

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "title", "explanation", "target_header", *UNIT_COLS, *ANNOT_COLS])
        for rid, p, expl in sample:
            units = p.units()
            w.writerow([rid, p.target_title(), expl, p.header.strip(),
                        *[units.get(c, "") for c in UNIT_COLS], *[""] * len(ANNOT_COLS)])
    print(f"{len(pool)} eligible explanations, wrote {len(sample)} to {args.out_csv}")


if __name__ == "__main__":
    main()
