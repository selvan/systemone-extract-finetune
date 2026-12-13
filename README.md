# Qwen3.5-9B System-1 Extract

[![v1 on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-v1-yellow)](https://huggingface.co/selvanhf/qwen3.5-9b-sys1-extract) [![v2 on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97-v2-yellow)](https://huggingface.co/selvanhf/qwen3.5-9b-sys1-extract-v2) ![License](https://img.shields.io/badge/license-Apache--2.0-blue)

A fine-tune of [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) that reads a messy document and returns **one JSON object that matches a JSON Schema you give it**. It was built in one day for the Interfaze *System One Extraction Challenge* (Bengaluru, 13 December 2026).

It works on three kinds of input, all given as text:

- **Text:** email threads (orders, quotations, cancellations, bookings)
- **Documents:** OCR text of invoices, bank and card statements, bills, payslips
- **Calls:** speaker-labelled transcripts of support calls, sales calls and meetings

Many answers are computed rather than copied, such as totals, counts, date differences and "largest item" fields.

## Models

| Version | Hugging Face | What changed |
|---|---|---|
| v1 | [selvanhf/qwen3.5-9b-sys1-extract](https://huggingface.co/selvanhf/qwen3.5-9b-sys1-extract) | first submission, scored 73.70% on the leaderboard |
| v2 | [selvanhf/qwen3.5-9b-sys1-extract-v2](https://huggingface.co/selvanhf/qwen3.5-9b-sys1-extract-v2) | same recipe plus extra Gemini call and meeting transcripts, aimed at the weakest area |

Both use the same prompt and code below. Change the repo id to switch between them.

## Results

Challenge leaderboard (hidden test set, scored by the organisers):

| Model | Overall score | Value accuracy | Text | Documents | Calls | Avg end-to-end time |
|---|---|---|---|---|---|---|
| v1 | **73.70%** | 64.9% | 82.7% | 66.4% | 42.6% | 12.1 s |
| v2 | submitted, score pending | | | | | |

The public practice set has 130 rows and is scored with the [SOB](https://github.com/InterfazeAI/sob) scorer:

| Model | Value accuracy | Text | Documents | Calls | JSON that passes the schema | Output tokens per answer |
|---|---|---|---|---|---|---|
| Qwen3.5-9B (base, thinking off) | 55.6% | 73.3% | 54.4% | 40.6% | 96.2% | 219 |
| v1 | 76.3%* | 87.4% | 74.3% | 70.1% | 100% | 148 |
| v2 | 78.8%* | 88.1% | 73.1% | 82.5% | 100% | 150 |

\* Both fine-tunes trained on the practice rows, so their practice accuracy is optimistic. Use the leaderboard numbers as the honest ones. The schema pass rate and the shorter answers held up on the hidden set for v1.

Value accuracy is an exact match on every leaf value. An answer that is not valid JSON, or that fails the schema, scores 0.

## Quick start

The model expects the exact prompt it was trained on. That means a fixed system prompt, then a user message with the context, the question and the schema, and **thinking turned off**.

```python
SYSTEM_PROMPT = (
    "Answer the question using only the provided context. "
    "Return a valid JSON object that strictly follows the given JSON schema. "
    "Do not output anything except the JSON object.\n\n"
    "Rules:\n"
    "- No explanations: Do not include reasoning, analysis, or any sentences outside the JSON.\n"
    "- No markdown: Do not wrap the JSON in code blocks or add formatting like ``` or 'json'.\n"
    "- No extra text: Do not add prefixes or suffixes such as 'Answer:' or 'Output:'.\n"
    "- Follow the schema exactly: Use only the keys defined in the schema and ensure correct data types.\n"
    "- Include all required fields: Every field listed as required in the schema must appear in the JSON.\n"
    "- If unknown, return null: If the context does not contain the answer, set the field value to null instead of guessing."
)

def build_messages(context: str, question: str, schema: dict) -> list[dict]:
    import json
    user = (
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Respond with JSON matching this schema:\n{json.dumps(schema, indent=2)}\n\n"
        f"Return ONLY the JSON object.\n\n"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]
```

### With vLLM (recommended, and the tested path)

Requires `vllm>=0.17.0`, because older versions don't support Qwen3.5.

```python
import json
from vllm import LLM, SamplingParams

llm = LLM(model="selvanhf/qwen3.5-9b-sys1-extract", max_model_len=32768)
tok = llm.get_tokenizer()

schema = {
    "type": "object",
    "properties": {
        "invoice_number": {"type": "string"},
        "total_amount": {"type": "number"},
        "line_count": {"type": "integer"},
    },
    "required": ["invoice_number", "total_amount", "line_count"],
    "additionalProperties": False,
}
messages = build_messages(context=open("invoice.txt").read(),
                          question="Extract the invoice number, grand total and number of line items.",
                          schema=schema)

prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                 enable_thinking=False)
out = llm.generate([prompt], SamplingParams(temperature=0, max_tokens=2048))
print(json.loads(out[0].outputs[0].text))
```

### With Transformers

```python
import json, torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

repo = "selvanhf/qwen3.5-9b-sys1-extract"
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForImageTextToText.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map="auto")

messages = build_messages(context, question, schema)
ids = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False,
                              return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=2048, do_sample=False)
print(json.loads(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)))
```

Qwen3.5 is a vision-language architecture, so it loads with `AutoModelForImageTextToText`. This fine-tune only trained the language part on text.

## Deploy as an API

vLLM serves an OpenAI-compatible endpoint on any GPU with about 24 GB or more of memory in bf16. Long documents need more.

```bash
vllm serve selvanhf/qwen3.5-9b-sys1-extract --max-model-len 32768
# or with Docker
docker run --gpus all -p 8000:8000 vllm/vllm-openai:latest \
  --model selvanhf/qwen3.5-9b-sys1-extract --max-model-len 32768
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
resp = client.chat.completions.create(
    model="selvanhf/qwen3.5-9b-sys1-extract",
    messages=build_messages(context, question, schema),
    temperature=0,
    max_tokens=2048,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
)
print(resp.choices[0].message.content)
```

If your application must always get schema-valid JSON, you can also pass the schema to vLLM's structured output (`response_format={"type": "json_schema", ...}`). That constrains decoding to the schema. The challenge scores were measured without it.

## Fine-tuning

### Recipe

| Setting | Value |
|---|---|
| Base | `Qwen/Qwen3.5-9B` (post-trained model, thinking off) |
| Method | bf16 LoRA with [Unsloth](https://github.com/unslothai/unsloth), merged to 16-bit |
| LoRA | rank 32, alpha 32, on q/k/v/o/gate/up/down |
| Optimiser | AdamW 8-bit, learning rate 1e-4, cosine schedule, 3% warm-up |
| Batch | 1 × 16 gradient accumulation |
| Epochs | 1 (about 210 steps) |
| Max sequence length | 32,768 tokens |
| Loss | on the JSON answer only (`completion_only_loss`) |
| Hardware | 1 × H100 80 GB on [Modal](https://modal.com) |

The answer target is compact JSON (`separators=(",", ":")`), with keys in the schema's order. That shortens outputs and speeds up inference. The training prompt is byte-for-byte the prompt the SOB harness sends.

### Data (v1: about 3,400 rows)

| Source | Rows | Notes |
|---|---|---|
| `interfaze-ai/sob` text (HotpotQA-based) | 1,000 | random sample of the train split |
| `interfaze-ai/sob` image and audio configs | ~1,300 | each row repeated 4 times |
| `interfaze-ai/system-one-extraction` practice set | 520 | 130 rows repeated 4 times |
| Synthetic (Gemini) | 596 | long, messy Indian business documents and calls |

The synthetic records were generated with Gemini across 14 document types: GST invoices, bank and card statements, POs, bills, payslips, challans, hospital bills, email threads, support calls, sales calls and meetings. At least 30% of fields are computed. Every record was answered a second time, independently, and kept only if both answers matched exactly. Of 800 attempts, 596 were kept. v2 adds a calls-only batch (`--modality audio`) that includes two meeting styles close to the practice calls: product-design meetings with roles, budgets and decisions, and status meetings with disfluencies and corrected figures.

For each source row, the target is the `ground_truth` if it passes the schema, otherwise `validated_output`. Rows with neither are dropped.

### Reproduce

The training scripts are in this repository, and the weights are on Hugging Face (see [Models](#models)). You need a Modal account, a Hugging Face token stored as the Modal secret `huggingface`, and optionally `GEMINI_API_KEY` for synthetic data.

```bash
pip install modal && modal setup

# 1. baseline score of the base model on the practice set
modal run modal_app.py::evaluate --max-model-len 32768

# 2. optional synthetic data (adds to /vol/data/synth.jsonl)
modal run modal_app.py::synth --n 800
modal run modal_app.py::synth --n 400 --modality audio   # calls only

# 3. build the training set
modal run modal_app.py::prep --tag final --sob-text 1000 --oversample-docs 4 --include-practice --synth
#    add --practice-holdout 4 to keep a quarter of the practice rows out for a fair score

# 4. train (LoRA, merge to 16-bit)
modal run --detach modal_app.py::train --data-tag final --run final --max-seq-len 32768

# 5. score the merged model
modal run modal_app.py::evaluate --model /vol/runs/final/merged --dev-tag final --max-model-len 32768

# 6. publish (creates a PUBLIC Hugging Face repo; README.md on the repo is left alone)
modal run modal_app.py::push --run final --repo-id <user>/<repo>
#    add --replace to update an existing repo and remove weight shards the new upload doesn't overwrite

# 7. back up data, eval results and adapters to your machine (see "Back up your work")
bash download_backup.sh
```

| File | What it does |
|---|---|
| `common.py` | the SOB prompt, target selection, compact JSON targets |
| `prep_data.py` | builds `train.jsonl` and `dev.jsonl` from SOB, the practice set and synthetic files |
| `synth_data.py` | Gemini generation with independent double-check |
| `train.py` | Unsloth LoRA training and 16-bit merge |
| `merge.py` | fallback merge with PEFT if the Unsloth merge fails to load |
| `eval_sob.py` | vLLM inference plus SOB's own scorer, per modality |
| `modal_app.py` | Modal functions for every step above |
| `download_backup.sh` | copies data, eval results and adapters from the Modal volume, with checksums |

To run without Modal, call the scripts directly on a GPU machine (`python prep_data.py ...`, `python train.py ...`). Use Python 3.12: Python 3.11 hits a CPython bug inside Unsloth's trainer (`AST constructor recursion depth mismatch`).

## Back up your work

Modal keeps everything on the volume `qwen-ft`: prepared data, Gemini records, eval results and every run's adapter and merged model. `download_backup.sh` copies it to your machine. It needs the `modal` CLI signed in (`modal setup`).

```bash
bash download_backup.sh                                   # data, evals, adapters of final2 and final3
bash download_backup.sh --runs "final2 final3 v1"         # pick which runs' adapters to fetch
bash download_backup.sh --with-merged                     # also the merged 16-bit models (~18 GB each)
bash download_backup.sh --hf-repo <user>/<dataset-repo>   # also upload to a private Hugging Face dataset repo
bash download_backup.sh --dest my-backup                  # choose the folder name
```

| Option | What it does |
|---|---|
| `--runs "a b"` | runs whose adapters to download, from `runs/` on the volume. Default `final2 final3` |
| `--with-merged` | also downloads each run's merged model. Large, and usually not needed since the adapter rebuilds it |
| `--hf-repo <user>/<repo>` | after downloading, uploads the backup to a Hugging Face dataset repo. A new repo is created private |
| `--dest <folder>` | output folder. Default `qwen-ft-backup-<date>-<time>` |

Each run writes a new folder, so an earlier backup is never overwritten. Anything missing from the volume is skipped with a note. The result looks like this:

```
qwen-ft-backup-20261213-174516/
├── data/
│   ├── synth.jsonl            # Gemini records
│   └── <tag>/train.jsonl, dev.jsonl
├── evals/                     # per-record scoring results
├── runs/
│   ├── final2/adapter/        # LoRA weights + tokenizer
│   └── final3/adapter/
└── SHA256SUMS                 # checksums of every file
```

A folder without `SHA256SUMS` didn't finish, and can be deleted.

**Check a copy** against its checksums:

```bash
cd qwen-ft-backup-20261213-174516
sha256sum -c SHA256SUMS            # macOS: shasum -a 256 -c SHA256SUMS
```

**Upload an existing backup** to Hugging Face. Do one folder per command, using the newer `hf` CLI (`pip install -U huggingface_hub`, then `hf auth login`):

```bash
hf upload <user>/<dataset-repo> qwen-ft-backup-20261213-174516 --repo-type dataset --private
```

Keep the dataset repo private if it holds the practice data or your Gemini records.

**Rebuild a full model** from a backed-up adapter:

```bash
python merge.py --base Qwen/Qwen3.5-9B --adapter qwen-ft-backup-20261213-174516/runs/final3/adapter --out merged-final3
```

## Limitations

- **Calls are the weakest area** (42.6% on the leaderboard for v1; v2 targets this). Meeting transcripts with long free-text lists are hard to match exactly, and very long calls can occasionally repeat an item until the token limit.
- Exact-match scoring is strict. Number formats, date formats and rounding must follow the question's wording.
- It was tuned for English and Indian business documents (GST, INR). Other formats may need more data.
- It only reads text. For scans or audio, run OCR or speech-to-text first.
- Practice-set scores are optimistic because those rows were in training.

## Licence and acknowledgements

- The weights are released under Apache-2.0, following the base model.
- Base model: [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) by the Qwen team.
- Benchmark, scorer and data: [SOB](https://github.com/InterfazeAI/sob) and the Interfaze practice set. See their dataset cards for terms.
- Training: Unsloth and TRL. Serving: vLLM. Compute: Modal credits from the Interfaze challenge.
