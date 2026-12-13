"""Generate System-One-style training records with Gemini (Google AI Studio key), then keep
only records where an independent second pass reproduces the same answer.

The hidden set has layouts and document types beyond the practice set, and many answers are
computed (sums, counts, differences, relative dates). This makes more of exactly that.

Usage:
  export GEMINI_API_KEY=...
  python synth_data.py --dev data/dev.jsonl --n 600 --out data/synth.jsonl [--model gemini-3.6-flash]
Cost note: each kept record is 2 calls (generate + verify). Check the model id in AI Studio.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from jsonschema import Draft7Validator

from common import SYSTEM_PROMPT, build_user_message, parse_maybe_json

DOC_TYPES = [
    ("text", "email thread between a buyer and a supplier with an RFQ, quotation, revised PO and a cancellation"),
    ("text", "email thread about a hotel group booking with room changes and an advance payment"),
    ("text", "email thread negotiating a freelance contract with milestones and revised rates"),
    ("image", "OCR text of an Indian GST tax invoice with CGST/SGST or IGST, HSN codes and a line-item table"),
    ("image", "OCR text of a bank account statement page with opening/closing balance and 15-30 transactions"),
    ("image", "OCR text of a credit card statement with purchases, refunds, fees and minimum due"),
    ("image", "OCR text of a purchase order with delivery schedule and terms"),
    ("image", "OCR text of an electricity or telecom bill with slabs, previous dues and late fee"),
    ("image", "OCR text of a salary slip with earnings, deductions and YTD figures"),
    ("image", "OCR text of a delivery challan / e-way bill with vehicle details and quantities"),
    ("image", "OCR text of a hospital or pharmacy bill with itemised charges and insurance split"),
    ("audio", "speaker-labelled transcript of a customer support phone call about an order, refund or delivery"),
    ("audio", "speaker-labelled transcript of a sales call where quantities, discounts and dates are agreed"),
    ("audio", "speaker-labelled transcript of a team meeting assigning action items with owners and deadlines"),
    ("audio", "speaker-labelled transcript of a product design meeting (4 people with roles: project manager, "
              "industrial designer, UI designer, marketing) discussing goals, budget and price targets, "
              "user requirements, decisions taken and ideas rejected or postponed"),
    ("audio", "speaker-labelled transcript of a project kick-off or status meeting with disfluencies (um, uh), "
              "people talking over each other, figures restated and corrected, and decisions deferred"),
]

GEN_INSTRUCTIONS = """You create one training example for a structured-extraction benchmark.
Write a realistic, messy, LONG source document ({doc}), 3,000 to 9,000 characters, with distractors
(superseded values, typos in OCR, irrelevant lines, values that change during the thread/call).
Then write a question, a Draft-7 JSON Schema (type object, nested objects and at least one array of
objects, every property has a "description"; use ["string","null"] style types where a value may be
absent and say so in the description), and the exact ground-truth answer.

Requirements:
- At least 30% of leaf values must be COMPUTED, not copied: totals, counts, differences, net amounts,
  dates relative to the document ("the day after the call"), final values after revisions.
  The schema description must say precisely how to compute each such field and its format
  (ISO dates YYYY-MM-DD, numbers as JSON numbers with no currency symbols or commas).
- At least one field whose answer is null because the document does not state it.
- Ground truth must validate against the schema and every computed number must be exactly right.
Follow the style of this real example (format only, do not copy content):
---EXAMPLE---
{example}
---END EXAMPLE---
Return ONLY a JSON object with keys: "context" (string), "question" (string),
"json_schema" (object), "ground_truth" (object)."""


def example_snippet(rec: dict) -> str:
    return json.dumps({
        "context": rec["context"][:2500] + ("..." if len(rec["context"]) > 2500 else ""),
        "question": rec["question"],
        "json_schema": parse_maybe_json(rec["json_schema"]),
        "ground_truth": parse_maybe_json(rec["ground_truth"]),
    }, ensure_ascii=False)[:7000]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default="data/dev.jsonl", help="practice rows used as style examples")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--out", default="data/synth.jsonl")
    ap.add_argument("--model", default="gemini-3.6-flash")
    ap.add_argument("--verify-model", default=None, help="defaults to --model")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--modality", default=None, choices=["text", "image", "audio"],
                    help="only generate this kind of document (e.g. audio, the weakest on the leaderboard)")
    ap.add_argument("--thinking-level", default=None,
                    help="e.g. low/medium/high for models that take thinking_level (Gemini 4 Neon: low is the minimum)")
    ap.add_argument("--verify-thinking-level", default=None)
    args = ap.parse_args()
    doc_types = [d for d in DOC_TYPES if args.modality in (None, d[0])]

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    def make_cfg(level, **kw):
        if level:
            kw["thinking_config"] = types.ThinkingConfig(thinking_level=level)
        return types.GenerateContentConfig(response_mime_type="application/json", **kw)

    cfg = make_cfg(args.thinking_level)
    vcfg = make_cfg(args.verify_thinking_level, system_instruction=SYSTEM_PROMPT)
    dev = [json.loads(l) for l in open(args.dev)]
    by_mod: dict[str, list[dict]] = {}
    for r in dev:
        by_mod.setdefault(r.get("modality", "text"), []).append(r)
    lock = threading.Lock()
    stats = {"kept": 0, "bad": 0, "disagree": 0}
    fout = open(args.out, "a")

    def one(i: int) -> None:
        mod, doc = random.choice(doc_types)
        ex = random.choice(by_mod.get(mod) or dev)
        try:
            resp = client.models.generate_content(
                model=args.model, contents=GEN_INSTRUCTIONS.format(doc=doc, example=example_snippet(ex)), config=cfg)
            rec = json.loads(resp.text)
            schema, gt = rec["json_schema"], rec["ground_truth"]
            Draft7Validator.check_schema(schema)
            Draft7Validator(schema).validate(gt)
            rec = {"context": rec["context"], "question": rec["question"],
                   "json_schema": json.dumps(schema), "ground_truth": json.dumps(gt)}
            # independent answer from the context alone; keep only exact agreement
            v = client.models.generate_content(model=args.verify_model or args.model,
                                               contents=build_user_message(rec), config=vcfg)
            if json.loads(v.text) != gt:
                with lock:
                    stats["disagree"] += 1
                return
        except Exception:
            with lock:
                stats["bad"] += 1
            return
        rec.update({"record_id": f"synth-{mod}-{i}", "source": f"synth_{mod}", "modality": mod,
                    "schema_complexity": "hard"})
        with lock:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            stats["kept"] += 1
            if stats["kept"] % 20 == 0:
                print(stats, flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        for f in as_completed([pool.submit(one, i) for i in range(args.n)]):
            f.result()
    print("done", stats, "->", args.out)


if __name__ == "__main__":
    main()
