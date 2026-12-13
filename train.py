"""LoRA SFT of Qwen3.5 (9B by default) on the extraction data, with Unsloth + TRL.

* bf16 LoRA (Unsloth advises against 4-bit QLoRA for Qwen3.5).
* Prompt rendered with the model's own chat template and enable_thinking=False, exactly
  like the SOB vLLM harness; loss only on the JSON answer.
* Saves the LoRA adapter and a merged 16-bit model ready for vLLM / Hugging Face.

Usage:
  python train.py --data data/train.jsonl --out runs/v1 [--model Qwen/Qwen3.5-9B]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from unsloth import FastLanguageModel  # import before transformers/trl
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

END_OF_TURN = "<|im_end|>"


def render(tok, messages: list[dict]) -> dict:
    prompt = tok.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return {"prompt": prompt, "completion": messages[-1]["content"] + END_OF_TURN}


def copy_missing_base_files(base: str, merged_dir: Path) -> None:
    """vLLM needs the processor/preprocessor files of the multimodal checkpoint."""
    from huggingface_hub import snapshot_download

    snap = Path(snapshot_download(base, allow_patterns=["*.json", "*.jinja", "*.txt", "*.model"]))
    for f in snap.iterdir():
        if f.is_file() and not (merged_dir / f.name).exists() and "index" not in f.name:
            shutil.copy(f, merged_dir / f.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--data", default="data/train.jsonl")
    ap.add_argument("--out", default="runs/v1")
    ap.add_argument("--max-seq-len", type=int, default=12288)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=-1, help="cap steps for a quick smoke test")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.model,
        max_seq_length=args.max_seq_len,
        load_in_4bit=False,
        load_in_8bit=False,
        full_finetuning=False,
    )
    tok = getattr(tokenizer, "tokenizer", tokenizer)  # processor -> text tokenizer

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.rank,
        lora_alpha=args.rank,
        lora_dropout=0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    rows = [json.loads(l) for l in open(args.data)]
    rendered, too_long = [], 0
    for r in rows:
        ex = render(tok, r["messages"])
        n = len(tok(ex["prompt"] + ex["completion"], add_special_tokens=False)["input_ids"])
        if n > args.max_seq_len:
            too_long += 1
            continue
        rendered.append(ex)
    print(f"{len(rendered)} examples, skipped {too_long} longer than {args.max_seq_len} tokens")
    print("---- sample prompt tail ----\n" + rendered[0]["prompt"][-300:] + rendered[0]["completion"][:200])
    ds = Dataset.from_list(rendered)

    trainer = SFTTrainer(
        model=model,
        processing_class=tok,
        train_dataset=ds,
        args=SFTConfig(
            output_dir=str(out / "ckpt"),
            max_length=args.max_seq_len,
            completion_only_loss=True,
            packing=False,
            per_device_train_batch_size=args.batch,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.03,
            optim="adamw_8bit",
            weight_decay=0.0,
            bf16=True,
            logging_steps=10,
            save_strategy="no",
            report_to="none",
            seed=3407,
            dataset_num_proc=4,
        ),
    )
    trainer.train()

    model.save_pretrained(str(out / "adapter"))
    tokenizer.save_pretrained(str(out / "adapter"))
    merged = out / "merged"
    model.save_pretrained_merged(str(merged), tokenizer, save_method="merged_16bit")
    copy_missing_base_files(args.model, merged)
    print(f"saved adapter to {out/'adapter'} and merged model to {merged}")


if __name__ == "__main__":
    main()
