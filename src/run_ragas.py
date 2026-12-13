"""Run RAGAS faithfulness on the corrupted explanations and summarize.

Reports per version type:
  mean score           average RAGAS faithfulness
  drop vs original     paired difference to the same pair's original explanation
  inserted flagged     for the two corruptions: share where RAGAS judged the inserted
                       statement unsupported (the statement is located by its key term)
Re-running continues where a previous run stopped.

    python run_ragas.py runs/corrupted/corrupted.jsonl runs/corrupted/ragas.jsonl --model deepseek-v4.1-flash
"""
import argparse
import json
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from llm_judge import DEFAULT_MODEL, JudgeError, context_from_parts, faithfulness


KEY_STOP = {"the", "and", "of", "at", "on", "in", "for", "with", "st", "co", "bar", "cafe", "grill"}


def key_hits(statement, key):
    """The statement mentions the key term: all its distinctive words, or 2 of 3 for long keys."""
    ws = [w for w in re.findall(r"[a-z0-9]+", key.lower()) if len(w) > 2 and w not in KEY_STOP]
    if not ws:
        ws = [w for w in re.findall(r"[a-z0-9]+", key.lower()) if len(w) > 2]
    toks = set(re.findall(r"[a-z0-9]+", statement.lower()))
    hits = sum(w in toks for w in ws)
    return bool(ws) and (hits == len(ws) if len(ws) <= 3 else hits >= -(-2 * len(ws) // 3))


def summarize(rows):
    by_type = defaultdict(list)
    orig = {}
    for r in rows:
        if r.get("score") is None:
            continue
        by_type[r["type"]].append(r)
        if r["type"] == "original":
            orig[r["pair_id"]] = r["score"]
    print(f"{'type':16s} {'n':>4s} {'mean score':>11s} {'drop vs original':>17s} {'inserted flagged':>17s}")
    for t in ["original", "paraphrase", "hallucinated", "entailed_unused"]:
        rs = by_type.get(t, [])
        if not rs:
            continue
        mean = sum(r["score"] for r in rs) / len(rs)
        drops = [orig[r["pair_id"]] - r["score"] for r in rs if r["pair_id"] in orig]
        drop = sum(drops) / len(drops) if drops else float("nan")
        flagged = ""
        if t in ("hallucinated", "entailed_unused"):
            found = []
            for r in rs:
                vs = [v for s, v in zip(r["statements"], r["verdicts"]) if key_hits(s, r["key"])]
                if vs:
                    found.append(min(vs) == 0)
            flagged = f"{sum(found)}/{len(found)} ({sum(found) / max(1, len(found)):.0%})"
        print(f"{t:16s} {len(rs):4d} {mean:11.3f} {drop:+17.3f} {flagged:>17s}")
    print("\n'inserted flagged' = RAGAS judged the inserted statement unsupported.")
    print("A faithfulness metric should flag both corruptions; RAGAS can only see the first.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("corrupted")
    ap.add_argument("output")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.corrupted) if l.strip()]
    done = {}
    if os.path.exists(args.output):
        for l in open(args.output):
            if l.strip():
                d = json.loads(l)
                if d.get("score") is not None or d.get("statements") == []:
                    done[(d["pair_id"], d["type"])] = d
    todo = [r for r in rows if (r["pair_id"], r["type"]) not in done]
    print(f"{len(rows)} explanations, {len(done)} already judged, {len(todo)} to judge with {args.model}")

    def run(r):
        ctx, title = context_from_parts(r["header"], r["units"])
        try:
            res = faithfulness(f"Why would the user enjoy {title}?", r["explanation"], ctx, args.model)
        except (JudgeError, json.JSONDecodeError, KeyError, TypeError) as e:
            res = {"score": None, "error": str(e)[:300]}
        keep = {k: r[k] for k in ("pair_id", "type", "explanation", "inserted", "key", "unused_unit")}
        return {**keep, "model": args.model, **res}

    with open(args.output, "a") as out, ThreadPoolExecutor(args.workers) as ex:
        for i, res in enumerate(ex.map(run, todo), 1):
            out.write(json.dumps(res) + "\n")
            out.flush()
            if i % 20 == 0:
                print(f"  {i}/{len(todo)}")

    final = {}
    for l in open(args.output):
        if l.strip():
            d = json.loads(l)
            final[(d["pair_id"], d["type"])] = d
    errors = sum(1 for d in final.values() if d.get("score") is None and d.get("statements") != [])
    if errors:
        print(f"{errors} explanations failed; run the same command again to retry them")
    summarize(list(final.values()))


if __name__ == "__main__":
    main()
