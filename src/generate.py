"""Greedy explanation generation for G-Refer prompts (baseline or intervened).

Input: jsonl rows with a 'prompt' field; any other fields (uid, iid, condition,
removed units, ...) are copied to the output unchanged. Output rows add
'output_raw' and 'explanation'. Re-running continues where a previous job stopped.

Batch size 1 is the default: with left padding, batched greedy decoding can
produce slightly different text than unbatched decoding, which would add noise
to every comparison between a baseline and an intervened explanation.

    python generate.py --base_model ... --adapter .../adapter --input test.json --output out.jsonl
"""
import argparse
import json
import os

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--adapter", default=None, help="LoRA adapter dir from train_raft.py")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    # Sampling instead of greedy decoding (G-Refer itself uses greedy).
    ap.add_argument("--do_sample", action="store_true")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--num_samples", type=int, default=1, help="explanations per prompt when sampling")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def clean(text):
    text = text.split("### ", 1)[1] if "### " in text else text
    return text.strip()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    if not args.do_sample:
        args.num_samples = 1
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    tok = AutoTokenizer.from_pretrained(args.base_model, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, device_map="cuda")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()

    rows = []
    with open(args.input) as f:
        for n, line in enumerate(f):
            if line.strip():
                r = json.loads(line)
                r.setdefault("id", n)
                rows.append(r)
    rows = rows[: args.limit]

    done = {}
    if os.path.exists(args.output):
        with open(args.output) as f:
            for l in f:
                if l.strip():
                    k = json.loads(l)["id"]
                    done[k] = done.get(k, 0) + 1
    todo = [r for r in rows if done.get(r["id"], 0) < args.num_samples]
    print(f"{len(rows)} prompts, {len(done)} already done, {len(todo)} to generate")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "a") as out, torch.inference_mode():
        for i in tqdm(range(0, len(todo), args.batch_size)):
            batch = todo[i: i + args.batch_size]
            enc = tok([r["prompt"] for r in batch], return_tensors="pt", padding=True).to(model.device)
            sampling = dict(do_sample=True, temperature=args.temperature, top_p=args.top_p,
                            num_return_sequences=args.num_samples) if args.do_sample else dict(do_sample=False)
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, **sampling,
                                 pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            n = args.num_samples
            for j, t in enumerate(texts):
                r = batch[j // n]
                if j % n < done.get(r["id"], 0):
                    continue                     # already written by an earlier job
                out.write(json.dumps({**r, "sample_idx": j % n, "decoding":
                                      f"sample_T{args.temperature}_p{args.top_p}" if args.do_sample else "greedy",
                                      "output_raw": t, "explanation": clean(t)}) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
