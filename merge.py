"""Fallback merge with plain transformers + peft, if Unsloth's merged model won't load in vLLM.

Usage: python merge.py --base Qwen/Qwen3.5-9B --adapter runs/v1/adapter --out runs/v1/merged_peft
"""
import argparse
import shutil
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="Qwen/Qwen3.5-9B")
ap.add_argument("--adapter", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

model = AutoModelForImageTextToText.from_pretrained(a.base, torch_dtype=torch.bfloat16)
model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
out = Path(a.out)
model.save_pretrained(out, safe_serialization=True)
AutoProcessor.from_pretrained(a.base).save_pretrained(out)
snap = Path(snapshot_download(a.base, allow_patterns=["*.json", "*.jinja", "*.txt"]))
for f in snap.iterdir():
    if f.is_file() and not (out / f.name).exists() and "index" not in f.name:
        shutil.copy(f, out / f.name)
print("merged to", out)
