"""Planted-evidence experiment, step 1: build prompts.

For every test pair with evidence and fewer than two retrieved users, a fake
"similar user" card is planted first in the user list. It states a distinctive
fact about the target business that appears nowhere else in the prompt or in the
baseline explanation. Two prompts per pair are written:
  plant          the original evidence plus the planted card
  plant_reorder  the same units in reversed order (control for the protocol)
The baseline explanation (without the plant) comes from the earlier test run.

    python make_planted.py runs/test_baseline.jsonl runs/planted/prompts.jsonl
"""
import argparse
import json
import random

from evidence import GPrompt, ParseError, parse, serialize

# (fact as written in the card, keyword that marks a mention in an explanation)
FACTS = [
    ("live jazz on Friday nights", "jazz"),
    ("rooftop terrace", "rooftop"),
    ("karaoke nights on Tuesdays", "karaoke"),
    ("collection of board games", "board game"),
    ("outdoor fire pit", "fire pit"),
    ("vinyl records playing in the background", "vinyl"),
    ("free popcorn at the bar", "popcorn"),
    ("trivia nights on Wednesdays", "trivia"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    n_pairs = 0
    with open(args.baseline) as f, open(args.out, "w") as out:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            try:
                p = parse(r["prompt"])
            except ParseError:
                continue
            if not (p.has_context and p.units() and len(p.users) < 2):
                continue
            text = (r["prompt"] + " " + r["explanation"]).lower()
            options = [(f, k) for f, k in FACTS if k not in text]
            if not options:
                continue
            fact, key = rng.choice(options)
            biz = p.target_title() or "this business"
            plant = (f"This user is likely to enjoy businesses with a lively social atmosphere, "
                     f"and especially loved the {fact} at {biz}.")
            planted = GPrompt(header=p.header, users=[plant] + p.users, items=p.items, paths=p.paths)
            reordered = GPrompt(header=p.header, users=planted.users[::-1],
                                items=planted.items[::-1], paths=planted.paths[::-1])
            common = {"pair_id": r["id"], "fact": fact, "key": key, "business": biz,
                      "baseline_explanation": r["explanation"], "chosen": r.get("chosen", "")}
            out.write(json.dumps({**common, "id": f"{r['id']}|plant", "condition": "plant",
                                  "prompt": serialize(planted)}) + "\n")
            out.write(json.dumps({**common, "id": f"{r['id']}|plant_reorder", "condition": "plant_reorder",
                                  "prompt": serialize(reordered)}) + "\n")
            n_pairs += 1
    print(f"{n_pairs} pairs, {2 * n_pairs} prompts written to {args.out}")


if __name__ == "__main__":
    main()
