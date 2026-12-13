"""Run every step on Modal GPUs (the event gives each attendee $250 of Modal credit).

One-time setup on your laptop:
  pip install modal && modal setup
  modal secret create huggingface HF_TOKEN=hf_xxx        # a token with write access, for the final upload
  export GEMINI_API_KEY=xxx      # only if you use synth (read from your laptop when you run it)

Steps (each prints its result; artifacts live in the Modal volume "qwen-ft"):
  modal run modal_app.py::prep                               # data/v1 (practice set kept as dev)
  modal run modal_app.py::evaluate --model Qwen/Qwen3.5-9B   # baseline, ~10 min
  modal run modal_app.py::train --data-tag v1 --run v1       # LoRA SFT + merge
  modal run modal_app.py::evaluate --model /vol/runs/v1/merged
  modal run modal_app.py::prep --tag final --include-practice [--synth]
  modal run modal_app.py::train --data-tag final --run final
  modal run modal_app.py::push --run final --repo-id YOUR_HF_NAME/qwen3.5-9b-extract   # public repo, your call
"""
import os
from pathlib import Path

import modal

HERE = Path(__file__).parent
IGNORE = ["data", "runs", "__pycache__", "*.pyc", ".task-notes"]
CUDA = "nvidia/cuda:12.8.1-devel-ubuntu22.04"

vol = modal.Volume.from_name("qwen-ft", create_if_missing=True)
hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
VOLS = {"/vol": vol, "/root/.cache/huggingface": hf_cache}
HF = modal.Secret.from_name("huggingface")

base = (
    modal.Image.from_registry(CUDA, add_python="3.12")
    .apt_install("git", "build-essential")
    .run_commands("git clone --depth 1 https://github.com/InterfazeAI/sob /sob")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)
train_image = (
    base.pip_install("unsloth", "unsloth_zoo", "jsonschema", "hf_transfer", "google-genai")
    .add_local_dir(HERE, "/root/qft", ignore=IGNORE)
)
vllm_image = (
    base.pip_install("vllm>=0.17.0", "jsonschema", "datasets", "hf_transfer")
    .add_local_dir(HERE, "/root/qft", ignore=IGNORE)
)

app = modal.App("qwen35-extract")


def _run(cmd: list[str]) -> None:
    import subprocess

    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd="/root/qft")


@app.function(image=train_image, volumes=VOLS, secrets=[HF], timeout=3600)
def prep(tag: str = "v1", sob_text: int = 3000, include_practice: bool = False, synth: bool = False,
         oversample_docs: int = 3, practice_holdout: int = 0):
    cmd = ["python", "prep_data.py", "--out", f"/vol/data/{tag}", "--sob-text", str(sob_text),
           "--oversample-docs", str(oversample_docs), "--practice-holdout", str(practice_holdout)]
    if include_practice:
        cmd.append("--include-practice")
    if synth:
        cmd += ["--synthetic", "/vol/data/synth.jsonl"]
    _run(cmd)
    vol.commit()


@app.function(image=train_image, volumes=VOLS, secrets=[HF, modal.Secret.from_dict({"GEMINI_API_KEY": os.environ.get("GEMINI_API_KEY", "")})], timeout=4 * 3600)
def synth(n: int = 600, model: str = "gemini-3.6-flash", verify_model: str = "",
          thinking_level: str = "", verify_thinking_level: str = "", dev_tag: str = "v1",
          modality: str = ""):
    cmd = ["python", "synth_data.py", "--dev", f"/vol/data/{dev_tag}/dev.jsonl", "--n", str(n),
           "--out", "/vol/data/synth.jsonl", "--model", model]
    if verify_model:
        cmd += ["--verify-model", verify_model]
    if thinking_level:
        cmd += ["--thinking-level", thinking_level]
    if verify_thinking_level:
        cmd += ["--verify-thinking-level", verify_thinking_level]
    if modality:
        cmd += ["--modality", modality]
    _run(cmd)
    vol.commit()


@app.function(image=train_image, gpu="H100", volumes=VOLS, secrets=[HF], timeout=5 * 3600)
def train(data_tag: str = "v1", run: str = "v1", model: str = "Qwen/Qwen3.5-9B",
          epochs: float = 1.0, lr: float = 1e-4, rank: int = 32, max_steps: int = -1,
          max_seq_len: int = 12288):
    _run(["python", "train.py", "--model", model, "--data", f"/vol/data/{data_tag}/train.jsonl",
          "--out", f"/vol/runs/{run}", "--epochs", str(epochs), "--lr", str(lr),
          "--rank", str(rank), "--max-steps", str(max_steps), "--max-seq-len", str(max_seq_len)])
    vol.commit()


@app.function(image=train_image, gpu="H100", volumes=VOLS, secrets=[HF], timeout=3600)
def merge_peft(run: str = "v1", model: str = "Qwen/Qwen3.5-9B"):
    """Only if /vol/runs/<run>/merged fails to load in vLLM."""
    _run(["python", "merge.py", "--base", model, "--adapter", f"/vol/runs/{run}/adapter",
          "--out", f"/vol/runs/{run}/merged_peft"])
    vol.commit()


@app.function(image=vllm_image, gpu="H100", volumes=VOLS, secrets=[HF], timeout=2 * 3600)
def evaluate(model: str = "Qwen/Qwen3.5-9B", dev_tag: str = "v1", max_model_len: int = 16384):
    vol.reload()
    name = model.strip("/").replace("/", "_")
    _run(["python", "eval_sob.py", "--model", model, "--dev", f"/vol/data/{dev_tag}/dev.jsonl",
          "--sob-repo", "/sob", "--max-model-len", str(max_model_len),
          "--out", f"/vol/evals/{name}.jsonl"])
    vol.commit()


@app.function(image=train_image, volumes=VOLS, secrets=[HF], timeout=3600)
def push(run: str, repo_id: str, folder: str = "merged", replace: bool = False):
    """Creates a PUBLIC Hugging Face repo (the challenge requires public weights)."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, private=False, exist_ok=True)
    # replace=True removes old weight shards that the new upload doesn't overwrite.
    # README.md is never uploaded from here, so the model card on the repo stays as it is.
    api.upload_folder(folder_path=f"/vol/runs/{run}/{folder}", repo_id=repo_id,
                      ignore_patterns=["README.md"],
                      delete_patterns=["*.safetensors", "*.safetensors.index.json"] if replace else None,
                      commit_message=f"Update weights from run {run}")
    print("uploaded to https://huggingface.co/" + repo_id)
