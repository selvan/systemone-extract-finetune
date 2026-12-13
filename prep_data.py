"""Build train.jsonl / dev.jsonl for the System One extraction fine-tune.

Sources (all have context / question / json_schema / ground_truth fields):
  * interfaze-ai/sob default/train  (HotpotQA multi-hop, ~17.7k rows)   -> sampled
  * interfaze-ai/sob image/train + audio/train (OCR docs, meeting transcripts)
  * interfaze-ai/system-one-extraction (130 practice rows, same format as the hidden set)
      -> dev set by default; add --include-practice for the final submission run
  * optional synthetic JSONL files with the same fields (see synth_data.py)

Usage:
  python prep_data.py --out data/ --sob-text 3000 [--include-practice] [--synthetic synth.jsonl ...]
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

from datasets import load_dataset, concatenate_datasets, get_dataset_config_names

from common import build_messages, pick_target, target_text

FIELDS = ("record_id", "context", "question", "json_schema", "ground_truth", "validated_output",
          "schema_complexity", "source_category", "layout")
PRACTICE_MODALITY = {"default": "text", "image": "image", "audio": "audio"}


def load_all_splits(repo: str, config: str | None):
    token = os.getenv("HF_TOKEN")
    dd = load_dataset(repo, name=config, token=token)
    return concatenate_datasets([dd[s] for s in dd])


def slim(row: dict, source: str, modality: str) -> dict:
    out = {k: row.get(k) for k in FIELDS}
    out["source"] = source
    out["modality"] = modality
    return out


def to_train_row(rec: dict) -> dict | None:
    target = pick_target(rec)
    if target is None:
        return None
    msgs = build_messages(rec)
    msgs.append({"role": "assistant", "content": target_text(target)})
    return {"messages": msgs, "source": rec["source"], "record_id": rec.get("record_id")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--sob-text", type=int, default=3000, help="rows sampled from SOB default/train")
    ap.add_argument("--oversample-docs", type=int, default=3,
                    help="repeat SOB image/audio rows this many times (closer to the hidden domain)")
    ap.add_argument("--include-practice", action="store_true",
                    help="also train on the 130 practice rows (use for the final run; dev then overlaps)")
    ap.add_argument("--practice-repeat", type=int, default=4)
    ap.add_argument("--practice-holdout", type=int, default=0,
                    help="if N>0, keep every Nth practice row out of training and write only those to dev.jsonl "
                         "(an honest score while still training on the rest)")
    ap.add_argument("--synthetic", nargs="*", default=[], help="extra JSONL files, same fields")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    recs: list[dict] = []

    # default config has train/validation/test; only use train for training
    sob_train = load_dataset("interfaze-ai/sob", split="train", token=os.getenv("HF_TOKEN"))
    idx = random.sample(range(len(sob_train)), min(args.sob_text, len(sob_train)))
    recs += [slim(sob_train[i], "sob_text", "text") for i in idx]

    for cfg, mod in (("image", "image"), ("audio", "audio")):
        ds = load_dataset("interfaze-ai/sob", name=cfg, split="train", token=os.getenv("HF_TOKEN"))
        rows = [slim(r, f"sob_{cfg}", mod) for r in ds]
        recs += rows * args.oversample_docs

    practice: list[dict] = []
    for cfg in get_dataset_config_names("interfaze-ai/system-one-extraction"):
        ds = load_all_splits("interfaze-ai/system-one-extraction", cfg)
        practice += [slim(r, f"practice_{cfg}", PRACTICE_MODALITY.get(cfg, "text")) for r in ds]
    dev = practice
    if args.practice_holdout > 0:
        dev = [r for i, r in enumerate(practice) if i % args.practice_holdout == 0]
        practice = [r for i, r in enumerate(practice) if i % args.practice_holdout != 0]
    if args.include_practice:
        recs += practice * args.practice_repeat

    for path in args.synthetic:
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                r.setdefault("source", "synthetic")
                r.setdefault("modality", "text")
                recs.append(r)

    train, dropped = [], 0
    for r in recs:
        row = to_train_row(r)
        if row is None:
            dropped += 1
        else:
            train.append(row)
    random.shuffle(train)

    with open(out / "train.jsonl", "w") as f:
        for row in train:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(out / "dev.jsonl", "w") as f:
        for r in dev:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    counts: dict[str, int] = {}
    for row in train:
        counts[row["source"]] = counts.get(row["source"], 0) + 1
    print(f"train rows: {len(train)} (dropped {dropped} with no schema-valid target) by source: {counts}")
    print(f"dev rows (practice set, held out of training if --practice-holdout): {len(dev)}")


if __name__ == "__main__":
    main()
