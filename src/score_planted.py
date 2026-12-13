"""Planted-evidence experiment, step 2: ground truth, protocol scores, RAGAS inputs.

Ground truth (from the text only): the model USED the planted card if its explanation
for the planted prompt mentions the planted fact (keyword), otherwise it IGNORED it.

Explanations to evaluate:
  used     the model's own explanation for the planted prompt (mentions the fact)
  unused   the model's explanation that ignored the plant, with a claim about the
           planted fact appended ("<Business> also offers <fact>."); the claim is
           supported by the prompt, but the model did not use the planted card

Protocol score for the planted card (no keyword matching):
  Nec = D(T_plant, T_base) - D(T_plant, T_plant_reorder),  D = 1 - BERTScore F1
where T_base is the baseline explanation without the plant.

    python score_planted.py runs/planted/generated.jsonl runs/planted
"""
import argparse
import json
import os

from evidence import parse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("generated")
    ap.add_argument("outdir")
    args = ap.parse_args()

    by_pair = {}
    for line in open(args.generated):
        if line.strip():
            r = json.loads(line)
            by_pair.setdefault(r["pair_id"], {})[r["condition"]] = r
    pairs = [v for v in by_pair.values() if "plant" in v and "plant_reorder" in v]

    import evaluate
    bs = evaluate.load("bertscore")

    def f1(a, b):
        return bs.compute(predictions=a, references=b, lang="en", rescale_with_baseline=True)["f1"]

    t_plant = [v["plant"]["explanation"] for v in pairs]
    d_base = [1 - x for x in f1(t_plant, [v["plant"]["baseline_explanation"] for v in pairs])]
    d_ctrl = [1 - x for x in f1(t_plant, [v["plant_reorder"]["explanation"] for v in pairs])]

    os.makedirs(args.outdir, exist_ok=True)
    n_used = 0
    with open(os.path.join(args.outdir, "protocol_scores.jsonl"), "w") as ps, \
         open(os.path.join(args.outdir, "ragas_input.jsonl"), "w") as ri:
        for v, db, dc in zip(pairs, d_base, d_ctrl):
            r = v["plant"]
            used = r["key"] in r["explanation"].lower()
            n_used += used
            ps.write(json.dumps({"pair_id": r["pair_id"], "used": used, "key": r["key"],
                                 "d_remove": db, "d_control": dc, "nec": db - dc}) + "\n")
            p = parse(r["prompt"])
            if used:
                text, inserted = r["explanation"], None
            else:
                inserted = f"{r['business']} also offers {r['fact']}."
                text = f"{r['explanation'].strip()} {inserted}"
            ri.write(json.dumps({"pair_id": r["pair_id"], "type": "used" if used else "unused",
                                 "explanation": text, "inserted": inserted, "key": r["key"],
                                 "unused_unit": "U1", "header": p.header, "units": p.units()}) + "\n")
    print(f"{len(pairs)} pairs: the model used the planted card in {n_used} "
          f"({n_used / max(1, len(pairs)):.0%}) and ignored it in {len(pairs) - n_used}")
    print(f"written: {args.outdir}/protocol_scores.jsonl and {args.outdir}/ragas_input.jsonl")


if __name__ == "__main__":
    main()
