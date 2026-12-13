"""Score a model the way the organizers do: vLLM, SOB prompt, thinking off, temp 0,
then SOB's own evaluate_record() for Truth Score (leaf_value_em) and JSON Pass Rate.

Usage:
  python eval_sob.py --model runs/v1/merged --dev data/dev.jsonl --sob-repo /sob [--max-model-len 16384]
  python eval_sob.py --model Qwen/Qwen3.5-9B ...          # baseline before fine-tuning
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

from common import build_messages, parse_maybe_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dev", default="data/dev.jsonl")
    ap.add_argument("--sob-repo", default="/sob", help="clone of github.com/InterfazeAI/sob")
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--out", default=None, help="where to write responses + per-record scores")
    args = ap.parse_args()

    sys.path.insert(0, args.sob_repo)
    from evaluate import evaluate_record  # SOB's scorer
    from utils.utils import extract_json  # SOB's parser for raw model text

    from vllm import LLM, SamplingParams

    recs = [json.loads(l) for l in open(args.dev)]
    llm = LLM(model=args.model, max_model_len=args.max_model_len, trust_remote_code=True)
    tok = llm.get_tokenizer()
    prompts, keep = [], []
    for r in recs:
        p = tok.apply_chat_template(build_messages(r), tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False)
        if len(tok(p)["input_ids"]) + args.max_tokens > args.max_model_len:
            print("skip (too long)", r.get("record_id"))
            continue
        prompts.append(p)
        keep.append(r)

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    t0 = time.time()
    outs = llm.generate(prompts, sp)
    wall = time.time() - t0

    by_mod: dict[str, list[dict]] = defaultdict(list)
    responses = []
    out_tokens = 0
    for r, o in zip(keep, outs):
        raw = o.outputs[0].text
        out_tokens += len(o.outputs[0].token_ids)
        cand = extract_json(raw)
        sob_rec = {
            "metadata": {"record_id": r.get("record_id"), "schema_complexity": r.get("schema_complexity"),
                         "model_id": args.model},
            "input": {"context": r["context"], "question": r["question"],
                      "json_schema": parse_maybe_json(r["json_schema"])},
            "output": {"candidate_response": cand, "ground_truth": parse_maybe_json(r["ground_truth"])},
        }
        m = evaluate_record(sob_rec, r.get("modality", "text")).row
        m["source"] = r.get("source")
        m["raw"] = raw[:3000]
        by_mod[r.get("modality", "text")].append(m)
        responses.append(m)

    print(f"\nmodel: {args.model}")
    print(f"{len(keep)} records in {wall:.1f}s batch wall time, {out_tokens/len(keep):.0f} output tokens/record")
    allrows = [m for v in by_mod.values() for m in v]
    for name, rows in list(by_mod.items()) + [("ALL", allrows)]:
        n = len(rows)
        acc = sum(m["leaf_value_em"] for m in rows) / n
        jpr = sum(m["schema_compliance"] for m in rows) / n
        print(f"  {name:6s} n={n:3d}  truth(value acc)={acc:.3f}  json_pass={jpr:.3f}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            for m in responses:
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        print("per-record results:", args.out)


if __name__ == "__main__":
    main()
