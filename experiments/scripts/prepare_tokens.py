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


def texts(args):
    if args.jsonl or args.json:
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
    buf, n = [], 0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as f:
        for t in texts(args):
            ids = tok(t, add_special_tokens=False)["input_ids"] + [eos]
            buf.extend(ids)
            if len(buf) >= 1 << 20:
                np.asarray(buf, dtype=np.uint32).tofile(f)
                n += len(buf)
                buf = []
                print(f"{n:,} tokens", flush=True)
                if n >= limit:
                    break
        if buf and n < limit:
            np.asarray(buf, dtype=np.uint32).tofile(f)
            n += len(buf)
    print("wrote", n, "tokens to", args.out)


if __name__ == "__main__":
    main()
