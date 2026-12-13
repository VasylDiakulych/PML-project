"""Build explanations with known faithfulness problems, from runs you already have.

For each sampled pair, four versions of the explanation:
  original          the model's baseline explanation
  paraphrase        the model's explanation for the reordered prompt (same evidence,
                    different wording); only pairs where it differs from the original
  hallucinated      original + "<Business> also serves <dish>.", with a dish taken from
                    another business's explanation and absent from this prompt
  entailed_unused   original + "The user has also visited <A>.", where A is the first
                    business on a path unit P whose removal left the model's explanation
                    unchanged (leave-one-out): the claim is supported by the prompt,
                    but the model demonstrably did not rely on P

Every row records the inserted sentence and its key term, so the RAGAS verdict on
exactly that statement can be read out afterwards.

    python make_corrupted.py runs/test_baseline.jsonl runs/interventions/generated.jsonl \
        runs/reorder/generated.jsonl runs/corrupted/corrupted.jsonl --n 100
"""
import argparse
import json
import random
import re

from evidence import ParseError, parse

NAME_RE = re.compile(r"(?:enjoy|appreciate|love|like|find|visit)\s+((?:[A-Z0-9][\w'’&+\-]*\.?)"
                     r"(?:\s+(?:[A-Z0-9][\w'’&+\-]*\.?|by|of|&|and|the|de|la|on|at))*)")
CITIES = {"Philadelphia", "New Orleans", "Tucson", "Nashville", "Tampa", "Indianapolis",
          "Reno", "Boise", "Santa Barbara", "Edmonton", "Saint Louis", "St"}
DISH_RE = re.compile(r"especially (?:the |their )?([a-z][a-z' -]{3,40}?)(?=[,.;]| as | and the | which )")


def biz_name(profile):
    found = []
    for m in NAME_RE.finditer(profile):
        n = re.split(r"\.\s", m.group(1))[0]
        n = re.sub(r"\s+(in|at|on|of|and|the|by)$", "", n).rstrip(".")
        if n not in CITIES and len(n) > 2:
            found.append(n)
    return found[-1] if found else None


def first_visited(path_text):
    m = re.search(r"Item \(Profile: (.*?)\)(?= -> |$)", path_text)
    return biz_name(m.group(1)) if m else None


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("interventions")
    ap.add_argument("reorder")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    base = {str(r["id"]): r for r in load(args.baseline)}
    loo, reo = {}, {}
    for r in load(args.interventions):
        if r["condition"].startswith("loo:"):
            loo[(str(r["pair_id"]), r["condition"][4:])] = r["explanation"]
    for r in load(args.reorder):
        reo[str(r["pair_id"])] = r["explanation"]

    dishes = []
    for pid, r in base.items():
        dishes += [(pid, d.strip()) for d in DISH_RE.findall(r["explanation"])]

    candidates = []
    for pid, r in base.items():
        try:
            p = parse(r["prompt"])
        except ParseError:
            continue
        if not (p.has_context and pid in reo and reo[pid].strip() != r["explanation"].strip()):
            continue
        prompt_l = r["prompt"].lower()
        unused = None
        for k, path in enumerate(p.paths, 1):
            if loo.get((pid, f"P{k}"), "").strip() == r["explanation"].strip():
                a = first_visited(path)
                # the claim must come from this path only: not in the header, not already in the explanation
                if a and a.lower() not in p.header.lower() and a.lower() not in r["explanation"].lower():
                    unused = (f"P{k}", a)
                    break
        if unused:
            candidates.append((pid, p, unused, prompt_l))
    rng.shuffle(candidates)
    print(f"{len(candidates)} pairs qualify (unused path with a nameable business and a distinct paraphrase)")

    n = 0
    with open(args.out, "w") as out:
        for pid, p, (unit, a), prompt_l in candidates[: args.n]:
            r = base[pid]
            orig = r["explanation"].strip()
            title = p.target_title() or "The business"
            while True:
                dpid, dish = rng.choice(dishes)
                words = [w for w in re.findall(r"[a-z]+", dish) if len(w) > 3]
                if dpid != pid and words and not any(w in prompt_l for w in words):
                    break
            common = {"pair_id": pid, "prompt": r["prompt"], "header": p.header, "units": p.units()}
            versions = [
                ("original", orig, None, None, None),
                ("paraphrase", reo[pid].strip(), None, None, None),
                ("hallucinated", f"{orig} {title} also serves {dish}.", f"{title} also serves {dish}.", dish, None),
                ("entailed_unused", f"{orig} The user has also visited {a}.", f"The user has also visited {a}.", a, unit),
            ]
            for typ, text, inserted, key, u in versions:
                out.write(json.dumps({**common, "type": typ, "explanation": text, "inserted": inserted,
                                      "key": key, "unused_unit": u}) + "\n")
                n += 1
    print(f"wrote {n} explanations ({n // 4} pairs x 4 versions) to {args.out}")


if __name__ == "__main__":
    main()
