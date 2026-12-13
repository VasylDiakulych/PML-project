"""Retrieval-augmented fine-tuning (RAFT) of LLaMA-3-8B with LoRA, single GPU.

Replaces G-Refer's DeepSpeed-Chat trainer (ds_training/step1_supervised_finetuning),
whose data loader (utils/data/data_utils.py) is missing from the public repo because
of a `data/` rule in its .gitignore. Hyperparameters follow run_yelp.sh where
possible (LoRA rank 8 on all linear layers, 2 epochs, cosine schedule, 100 warmup
steps, max length 2048, effective batch size 8, seed 1234). Differences:
  * loss is computed on the answer only (prompt tokens masked);
  * LoRA alpha / learning rate use the standard PEFT recipe (see --lora_alpha, --lr),
    because DeepSpeed-Chat scales LoRA differently.
Report these in the paper as reproduction details.

    python train_raft.py --base_model ... --train_file .../train.json --output_dir ...
"""
import argparse
import json
import os

import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments, set_seed)
from transformers.trainer_utils import get_last_checkpoint


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--train_file", required=True, help="jsonl with 'prompt' and 'chosen'")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--save_steps", type=int, default=500)
    ap.add_argument("--max_train_samples", type=int, default=None, help="for a quick smoke test")
    ap.add_argument("--seed", type=int, default=1234)
    return ap.parse_args()


class RaftDataset(torch.utils.data.Dataset):
    def __init__(self, path, tok, max_len, limit=None):
        self.items, skipped = [], 0
        with open(path) as f:
            rows = [json.loads(l) for l in f if l.strip()]
        for r in rows[:limit]:
            p = tok(r["prompt"], add_special_tokens=True)["input_ids"]
            # G-Refer targets look like "### <explanation>"; at inference the model
            # outputs " ### ...", so the answer follows the prompt after one space.
            a = tok(" " + r["chosen"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
            if len(p) + len(a) > max_len:
                skipped += 1
                continue
            self.items.append({"input_ids": p + a, "labels": [-100] * len(p) + a})
        print(f"loaded {len(self.items)} examples from {path}, skipped {skipped} longer than {max_len}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def make_collator(pad_id):
    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids, labels, mask = [], [], []
        for b in batch:
            k = n - len(b["input_ids"])
            ids.append(b["input_ids"] + [pad_id] * k)
            labels.append(b["labels"] + [-100] * k)
            mask.append([1] * len(b["input_ids"]) + [0] * k)
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(mask)}
    return collate


def main():
    args = parse_args()
    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    model.enable_input_require_grads()      # needed with gradient checkpointing + LoRA
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    data = RaftDataset(args.train_file, tok, args.max_len, args.max_train_samples)
    targs = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=100,
        weight_decay=0.0,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        group_by_length=True,
        logging_steps=20,
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
        dataloader_num_workers=2,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=data,
                      data_collator=make_collator(tok.pad_token_id))

    # Resume automatically if a previous job hit the walltime limit.
    last = get_last_checkpoint(args.output_dir) if os.path.isdir(args.output_dir) else None
    if last:
        print("resuming from", last)
    trainer.train(resume_from_checkpoint=last)

    final = os.path.join(args.output_dir, "adapter")
    model.save_pretrained(final)
    tok.save_pretrained(final)
    print("saved LoRA adapter to", final)


if __name__ == "__main__":
    main()
