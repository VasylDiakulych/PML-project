"""Stock-phrase statistics: how often explanations repeat phrases, compared with
the ground-truth explanations of the same test pairs.

    python phrase_stats.py released=G-Refer/.../yelp_pred.jsonl greedy=runs/test_baseline.jsonl \
                           sampled=runs/decoding/sample_T1.0.jsonl

For every file it prints the share of explanations containing each tracked phrase,
the distinct-2 ratio (unique word pairs / all word pairs; higher = more varied), and
the 4-word phrases most over-used relative to the ground truth.
"""
import json
import re
import sys
from collections import Counter

TRACKED = ["slightly higher prices", "chicken and waffles", "despite some minor issues",
           "liquor license", "fried chicken", "go-to spot", "making it a great",
           "overall dining experience"]


def strip(s):
    return (s.split("### ", 1)[1] if "### " in s else s).strip()


def load(path):
    preds, refs = [], []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if "source_data" in r:
                preds.append(strip(r["output_str"]))
                refs.append(strip(r["source_data"]["chosen"]))
            else:
                preds.append(strip(r["explanation"]))
                refs.append(strip(r.get("chosen", "")))
    return preds, refs


def words(s):
    return re.findall(r"[a-z']+", s.lower())


def ngrams(texts, n):
    c = Counter()
    for t in texts:
        w = words(t)
        c.update(set(" ".join(w[i:i + n]) for i in range(len(w) - n + 1)))  # count once per text
    return c


def distinct2(texts):
    allp = [tuple(w[i:i + 2]) for t in texts for w in [words(t)] for i in range(len(w) - 1)]
    return len(set(allp)) / max(1, len(allp))


def main():
    runs = [a.split("=", 1) if "=" in a else (a, a) for a in sys.argv[1:]]
    data = {name: load(path) for name, path in runs}
    refs = next(iter(data.values()))[1]
    print(f"{'phrase':30s} {'ground truth':>13s} " + " ".join(f"{n:>12s}" for n in data))
    for ph in TRACKED:
        gt = sum(ph in r.lower() for r in refs) / len(refs)
        row = [sum(ph in p.lower() for p in preds) / len(preds) for preds, _ in data.values()]
        print(f"{ph:30s} {gt:13.1%} " + " ".join(f"{x:12.1%}" for x in row))
    print(f"{'distinct-2':30s} {distinct2(refs):13.3f} "
          + " ".join(f"{distinct2(p):12.3f}" for p, _ in data.values()))

    ref4 = ngrams(refs, 4)
    for name, (preds, _) in data.items():
        p4 = ngrams(preds, 4)
        over = sorted(((c / len(preds)) / ((ref4[g] + 1) / len(refs)), g, c, ref4[g])
                      for g, c in p4.items() if c >= 20)
        print(f"\nMost over-used 4-word phrases in {name} (outputs vs ground truth, per text):")
        for ratio, g, c, r in over[::-1][:10]:
            print(f"  {g:40s} {c:5d} vs {r:4d}  (x{ratio:.1f})")


if __name__ == "__main__":
    main()
