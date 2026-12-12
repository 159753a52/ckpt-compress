"""Tokenize a text corpus into a flat uint32 token file for run_dacp_dist.py.

Documents are joined with the tokenizer's EOS token. Sources: a local JSONL or
text file, or a Hugging Face dataset (streamed), e.g.
  python prepare_tokens.py --tokenizer /models/Qwen2.5-7B --hf HuggingFaceFW/fineweb-edu \\
      --hf-config sample-10BT --tokens 2e9 --out data/fineweb_qwen.bin
"""
import argparse
import json
from pathlib import Path

import numpy as np


def alpaca_split(rows, split):
    """The train/validation split of experiments/lib/data.py: 1000 validation examples drawn by
    random_split with generator seed 0, formatted with the same instruction template."""
    import torch
    from torch.utils.data import random_split
    n_val = min(1000, max(1, len(rows) // 10))
    tr, va = random_split(range(len(rows)), [len(rows) - n_val, n_val], generator=torch.Generator().manual_seed(0))
    for i in (tr if split == "train" else va).indices:
        r = rows[i]
        t = f"### Instruction:\n{r['instruction']}\n"
        if r.get("input"):
            t += f"### Input:\n{r['input']}\n"
        yield t + f"### Response:\n{r['output']}"


def texts(args):
    if args.alpaca_split:
        yield from alpaca_split(json.load(open(args.json, encoding="utf-8")), args.alpaca_split)
    elif args.jsonl or args.json:
        rows = json.load(open(args.json, encoding="utf-8")) if args.json else \
            (json.loads(line) for line in open(args.jsonl, encoding="utf-8"))
        for r in rows:
            yield r.get(args.field) or "\n".join(str(r[k]) for k in ("instruction", "input", "output") if r.get(k))
    elif args.txt:
        yield Path(args.txt).read_text(encoding="utf-8")
    else:
        from datasets import load_dataset
        ds = load_dataset(args.hf, args.hf_config, split="train", streaming=True)
        for r in ds:
            yield r[args.field]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--jsonl")
    ap.add_argument("--json", help="JSON array of records (e.g. alpaca_data.json)")
    ap.add_argument("--alpaca-split", choices=("train", "val"),
                    help="with --json alpaca_data.json: the fine-tuning split of experiments/lib/data.py")
    ap.add_argument("--txt")
    ap.add_argument("--hf")
    ap.add_argument("--hf-config")
    ap.add_argument("--field", default="text")
    ap.add_argument("--tokens", type=float, default=1e8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    eos = tok.eos_token_id
    limit = int(args.tokens)
    n = 0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    def chunks(it, size=1024):
        block = []
        for x in it:
            block.append(x)
            if len(block) == size:
                yield block
                block = []
        if block:
            yield block

    with open(args.out, "wb") as f:
        for block in chunks(texts(args)):  # batched: the fast tokenizer encodes a block in parallel
            ids = tok(block, add_special_tokens=False)["input_ids"]
            arr = np.fromiter((i for doc in ids for i in (*doc, eos)), dtype=np.uint32)
            arr = arr[:max(0, limit - n)]
            arr.tofile(f)
            n += len(arr)
            print(f"{n:,} tokens", flush=True)
            if n >= limit:
                break
    print("wrote", n, "tokens to", args.out)


if __name__ == "__main__":
    main()
