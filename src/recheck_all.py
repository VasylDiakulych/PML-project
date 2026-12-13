"""Recompute every number the review questioned, from the saved result files only.

Run from the folder that contains runs/ (no GPU, no extra packages):

    python src/recheck_all.py --runs $HOME/grefer-faith/runs --pilot annotation/pilot_labels.csv > recheck_report.txt

Writes recheck_report.txt (via the redirect) and, for hand-checking,
accepted_entailed_claims.csv next to the report.
"""
import argparse
import csv
import json
import os
import random
import re
from collections import defaultdict

B = 2000
rng = random.Random(0)


def boot_ci(vals):
    n = len(vals)
    means = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return sum(vals) / n, means[int(0.025 * B)], means[int(0.975 * B) - 1]


def norm(s):
    return s.replace("\u2019", "'").replace("\u2018", "'").lower()


def words(s, minlen=3, stop=()):
    return [w for w in re.findall(r"[a-z0-9']+", norm(s)) if len(w) >= minlen and w not in stop]


STOP = {"the", "and", "of", "at", "on", "in", "for", "with", "st", "co", "bar", "cafe", "grill"}


def match(statement, key, rule):
    """rule: 'all' = every distinctive word of the key, 'majority', 'any'."""
    ws = words(key, 3, STOP) or words(key, 3)
    toks = set(re.findall(r"[a-z0-9']+", norm(statement)))
    hits = sum(w in toks for w in ws)
    if not ws:
        return False
    return {"all": hits == len(ws), "majority": hits >= (len(ws) + 1) // 2, "any": hits >= 1}[rule]


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--pilot", required=True, help="pilot_final.csv (with final_* columns)")
    ap.add_argument("--released", default="G-Refer/gen_explanations/G-Refer/yelp_pred.jsonl")
    ap.add_argument("--code_src", default="src", help="folder with evidence.py")
    ap.add_argument("--infer_log", default="results/logs/grefer_infer.o25759516")
    args = ap.parse_args()
    R = args.runs
    out_dir = os.path.dirname(os.path.abspath(args.pilot))

    # ---------------------------------------------------------------- pilot
    section("1. Pilot labels (final columns)")
    pilot = list(csv.DictReader(open(args.pilot, encoding="utf-8-sig")))
    cites = [p for p in pilot if p["final_cites"] == "yes"]
    notin = [p for p in pilot if p["final_details_not_in_prompt"].strip(" ;")]
    print(f"cite evidence: {len(cites)} of {len(pilot)}  ({[p['title'] for p in cites]})")
    print(f"details not in prompt: {len(notin)} of {len(pilot)} ({len(notin) / len(pilot):.0%})")
    orig_notin = sum(bool(p["details_not_in_prompt"].strip(" ;")) for p in pilot)
    orig_cites = sum(p["cites_specific_evidence"] == "yes" for p in pilot)
    print(f"(original labels before resolving disagreements: {orig_cites} cite, {orig_notin} not in prompt)")

    # -------------------------------------------------------- interventions
    section("2. Interventions: identical rates and per-pair necessity gaps")
    rows = list(csv.DictReader(open(os.path.join(R, "interventions", "per_row.csv"), encoding="utf-8")))
    rows += list(csv.DictReader(open(os.path.join(R, "reorder", "per_row.csv"), encoding="utf-8")))
    by_cond = defaultdict(lambda: defaultdict(list))
    for r in rows:
        c = "loo" if r["condition"].startswith("loo:") else r["condition"]
        by_cond[c][r["pair_id"]].append(r)
    for c in ["reorder", "none", "swap", "loo"]:
        rs = [r for v in by_cond[c].values() for r in v]
        ident = sum(r["identical"] == "True" for r in rs) / len(rs)
        print(f"{c:8s} identical outputs: {ident:6.1%}  (n={len(rs)} explanations, {len(by_cond[c])} pairs)")
    reo = {pid: float(v[0]["bert_change"]) for pid, v in by_cond["reorder"].items()}
    print("\nNec = D(removed) - D(reordered), per pair, on pairs that have a reorder run:")
    for c in ["none", "swap", "loo"]:
        diffs = [sum(float(r["bert_change"]) for r in v) / len(v) - reo[pid]
                 for pid, v in by_cond[c].items() if pid in reo]
        m, lo, hi = boot_ci(diffs)
        print(f"{c:8s} Nec {m:.3f} [{lo:.3f}, {hi:.3f}]  (n={len(diffs)} pairs)")

    # ---------------------------------------------------------- judge check
    section("3. Judge check against the pilot labels")
    jpath = os.path.join(R, "judge_check", "deepseek-v4.1-flash.jsonl")
    judged = {str(j["id"]): j for j in load_jsonl(jpath) if j.get("score") is not None}
    for label, col in (("original labels", "details_not_in_prompt"), ("final labels", "final_details_not_in_prompt")):
        tp = fn = fp = tn = 0
        a = b = 0
        for p in pilot:
            j = judged.get(p["id"])
            if not j:
                continue
            phrases = [x.strip() for x in p[col].split(";") if x.strip()]
            flagged = min(j["verdicts"]) == 0 if j["verdicts"] else False
            if phrases:
                tp += flagged; fn += not flagged
            else:
                fp += flagged; tn += not flagged
            for st, v in zip(j["statements"], j["verdicts"]):
                if any(match(st, ph, "majority") for ph in phrases if words(ph, 4)):
                    a += 1; b += (v == 0)
        n = tp + fn + fp + tn
        print(f"{label}: explanation level, judge flags {tp}/{tp + fn} rows with details and "
              f"{fp}/{fp + tn} rows without; agreement {(tp + tn) / max(1, n):.0%}")
        print(f"{label}: statement level, {b} of {a} statements containing a labelled detail judged unsupported")
    print(f"mean faithfulness over judged rows: {sum(j['score'] for j in judged.values()) / len(judged):.3f}")

    # ------------------------------------------------------ corrupted RAGAS
    section("4. RAGAS on corrupted explanations")
    rag = load_jsonl(os.path.join(R, "corrupted", "ragas_deepseek-v4.1-flash.jsonl"))
    latest = {}
    for r in rag:
        latest[(r["pair_id"], r["type"])] = r
    rag = [r for r in latest.values() if r.get("score") is not None]
    for t in ["original", "paraphrase", "hallucinated", "entailed_unused"]:
        g = [r for r in rag if r["type"] == t]
        print(f"{t:16s} n={len(g):3d} mean score {sum(r['score'] for r in g) / max(1, len(g)):.3f}")
    for t in ["hallucinated", "entailed_unused"]:
        g = [r for r in rag if r["type"] == t]
        for rule in ["all", "majority", "any"]:
            found = []
            for r in g:
                vs = [v for s, v in zip(r["statements"], r["verdicts"]) if match(s, r["key"], rule)]
                if vs:
                    found.append(min(vs) == 0)
            print(f"{t:16s} rule={rule:8s} inserted claim flagged {sum(found)}/{len(found)}")
    acc_path = os.path.join(out_dir, "accepted_entailed_claims.csv")
    with open(acc_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "inserted", "key", "judge_statement", "verdict", "reason", "valid_business_name (fill in)"])
        for r in rag:
            if r["type"] != "entailed_unused":
                continue
            for s, v, why in zip(r["statements"], r["verdicts"], r.get("reasons", [""] * len(r["statements"]))):
                if match(s, r["key"], "all"):
                    w.writerow([r["pair_id"], r["inserted"], r["key"], s, v, why, ""])
    print(f"\nFor hand-checking the inserted names: {acc_path}")

    # --------------------------------------------------------------- planted
    section("5. Planted evidence")
    prot = load_jsonl(os.path.join(R, "planted", "protocol_scores.jsonl"))
    used = sum(p["used"] for p in prot)
    m, lo, hi = boot_ci([p["nec"] for p in prot])
    print(f"model used the planted card: {used} of {len(prot)}")
    print(f"protocol Nec of planted card: {m:.3f} [{lo:.3f}, {hi:.3f}]")
    prag = [r for r in load_jsonl(os.path.join(R, "planted", "ragas_deepseek-v4.1-flash.jsonl"))
            if r.get("score") is not None]
    for rule in ["all", "majority"]:
        found = [min(vs) for r in prag
                 for vs in [[v for s, v in zip(r["statements"], r["verdicts"]) if match(s, r["key"], rule)]] if vs]
        print(f"rule={rule:8s} RAGAS judged planted claim supported in {sum(found)} of {len(found)}")

    section("6. BERTScore settings used by all scripts")
    print("evaluate 'bertscore', lang='en' (roberta-large), rescale_with_baseline=True")

    # Sections 7+ were added later; they come after 1-6 so the shared rng
    # gives sections 1-6 exactly the same bootstrap draws as before.
    extra_sections(args, R, by_cond, reo, prot, rag)


def extra_sections(args, R, by_cond, reo, prot, rag):
    import sys
    # ------------------------------------------------------ data / evidence
    section("7. Test set and evidence statistics (released G-Refer prompts)")
    sys.path.insert(0, args.code_src)
    import evidence as ev
    stats, n_units = defaultdict(int), defaultdict(int)
    for _, prompt, _, _ in ev.load_rows(args.released):
        try:
            p = ev.parse(prompt)
        except ev.ParseError:
            stats["unparseable"] += 1
            continue
        if not p.has_context:
            stats["no retrieved evidence"] += 1
        elif not p.units():
            stats["empty evidence block"] += 1
        else:
            stats["usable (with evidence units)"] += 1
            n_units[len(p.units())] += 1
    print(f"test prompts: {sum(stats.values())}")
    for k in ["no retrieved evidence", "empty evidence block", "unparseable", "usable (with evidence units)"]:
        print(f"  {k:30s} {stats[k]}")
    print(f"  units per usable prompt: {dict(sorted(n_units.items()))}")

    # ------------------------------------------------------ reproduction
    section("8. Reproduction: BERTScore vs reference (Table 1, from inference log)")
    for line in open(args.infer_log, encoding="utf-8", errors="replace"):
        if re.match(r"^(released|ours)\s+n=", line):
            print(line.rstrip())
    cfg = json.load(open(os.path.join(R, "raft_yelp", "adapter", "adapter_config.json")))
    print(f"LoRA adapter: r={cfg['r']}, alpha={cfg['lora_alpha']}, dropout={cfg['lora_dropout']}, "
          f"targets={sorted(cfg['target_modules'])}")

    # ------------------------------------------------------ Table 2
    section("9. Interventions: change D and delta F1 vs reference (Table 2)")
    rng2 = random.Random(1)

    def ci(vals):
        n = len(vals)
        ms = sorted(sum(vals[rng2.randrange(n)] for _ in range(n)) / n for _ in range(B))
        return sum(vals) / n, ms[int(0.025 * B)], ms[int(0.975 * B) - 1]

    meanD = {}
    print(f"{'condition':10s} {'pairs':>5s}  {'D [95% CI]':26s} {'dF1 [95% CI]':30s} changed")
    for c in ["reorder", "loo", "none", "swap"]:
        d = [sum(float(r["bert_change"]) for r in v) / len(v) for v in by_cond[c].values()]
        f = [sum(float(r["gt_new"]) - float(r["gt_base"]) for r in v) / len(v) for v in by_cond[c].values()]
        rs = [r for v in by_cond[c].values() for r in v]
        changed = 1 - sum(r["identical"] == "True" for r in rs) / len(rs)
        m, lo, hi = ci(d)
        meanD[c] = m
        fm, flo, fhi = ci(f)
        print(f"{c:10s} {len(d):5d}  {m:.3f} [{lo:.3f}, {hi:.3f}]       "
              f"{fm:+.4f} [{flo:+.4f}, {fhi:+.4f}]   {changed:.1%}")
    print(f"\nratio D(none)/D(reorder) = {meanD['none'] / meanD['reorder']:.2f}, "
          f"D(swap)/D(reorder) = {meanD['swap'] / meanD['reorder']:.2f}")
    nec_none = sum(sum(float(r["bert_change"]) for r in v) / len(v) - reo[pid]
                   for pid, v in by_cond["none"].items() if pid in reo) / len(reo)
    nec_plant = sum(p["nec"] for p in prot) / len(prot)
    print(f"planted-card Nec / no-evidence Nec = {nec_plant:.3f} / {nec_none:.3f} = {nec_plant / nec_none:.2f}")

    # ------------------------------------------------------ RAGAS details
    section("10. RAGAS: score shifts and the rejected entailed-but-unused claims (rule=all)")
    mean = {t: sum(r["score"] for r in rag if r["type"] == t) / max(1, sum(r["type"] == t for r in rag))
            for t in ["original", "paraphrase", "hallucinated", "entailed_unused"]}
    print(f"hallucinated lowers mean by {mean['original'] - mean['hallucinated']:.3f}; "
          f"entailed_unused raises it from {mean['original']:.3f} to {mean['entailed_unused']:.3f}")
    print("rejected claims (classify by hand: wording vs construction error):")
    for r in sorted(rag, key=lambda r: str(r["pair_id"])):
        if r["type"] != "entailed_unused":
            continue
        for s, v, why in zip(r["statements"], r["verdicts"], r.get("reasons", [""] * len(r["statements"]))):
            if v == 0 and match(s, r["key"], "all"):
                print(f"  [{r['pair_id']}] {r['inserted']}  -- {why[:110]}")

    # ------------------------------------------------------ stock phrases
    section("11. Stock phrases and distinct-2 (unique bigrams / all bigrams)")
    def strip(s):
        return (s.split("### ", 1)[1] if "### " in s else s).strip()
    rel, refs = [], []
    for l in open(args.released, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            rel.append(strip(r["output_str"]))
            refs.append(strip(r["source_data"]["chosen"]))
    ours = [strip(json.loads(l)["explanation"]) for l in open(os.path.join(R, "test_baseline.jsonl"), encoding="utf-8") if l.strip()]

    def d2(texts):
        bg = [tuple(w[i:i + 2]) for t in texts for w in [re.findall(r"[a-z']+", t.lower())] for i in range(len(w) - 1)]
        return len(set(bg)) / max(1, len(bg))
    for ph in ["making it a great"]:
        print(f"'{ph}': released {sum(ph in t.lower() for t in rel) / len(rel):.1%}, "
              f"ours {sum(ph in t.lower() for t in ours) / len(ours):.1%}, "
              f"references {sum(ph in t.lower() for t in refs) / len(refs):.1%}")
    print(f"distinct-2: released {d2(rel):.3f}, ours {d2(ours):.3f}, references {d2(refs):.3f}")

    # ------------------------------------------------------ pilot follow-up
    section("12. Pilot follow-up on our model (phrases from the released explanations)")
    fu = list(csv.DictReader(open(os.path.join(R, "pilot_followup", "results.csv"), encoding="utf-8")))
    a = [r for r in fu if r["part"] == "A"]
    print(f"part A (details not in prompt): {len(a)} phrases in {len({r['pair_id'] for r in a})} pairs; "
          f"in our baseline {sum(r['in_baseline'] == 'True' for r in a)}, "
          f"with no evidence {sum(r['in_none'] == 'True' for r in a)}, "
          f"with swapped evidence {sum(r['in_swap'] == 'True' for r in a)}")
    print("part B (cited evidence phrases): baseline / leave-unit-out / none / swap")
    for r in fu:
        if r["part"] == "B":
            print(f"  {r['title']} [{r['card']}] '{r['phrase']}': {r['in_baseline']} / {r['in_loo']} / "
                  f"{r['in_none']} / {r['in_swap']}")
    print("\nNot computable from saved files: second-annotator agreement (the LLM annotator's labels are not saved).")


if __name__ == "__main__":
    main()
