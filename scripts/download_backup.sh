#!/usr/bin/env bash
# Download the training data, eval results and LoRA adapters from the Modal volume "qwen-ft".
#
#   ./download_backup.sh                         # data + evals + adapters of final2 and final3
#   ./download_backup.sh --runs "final2 final3 v1"
#   ./download_backup.sh --with-merged           # also the merged 16-bit models (~18 GB each)
#   ./download_backup.sh --hf-repo <user>/sys1-extract-data   # also upload to a PRIVATE HF dataset repo
#
# Needs: the modal CLI signed in (modal setup). For --hf-repo also huggingface-cli signed in.
# Each run makes a new timestamped folder, so nothing already on disk is overwritten.
set -euo pipefail

VOLUME="qwen-ft"
RUNS="final2 final3"
WITH_MERGED=0
HF_REPO=""
DEST="qwen-ft-backup-$(date +%Y%m%d-%H%M%S)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --runs) RUNS="$2"; shift 2 ;;
    --with-merged) WITH_MERGED=1; shift ;;
    --hf-repo) HF_REPO="$2"; shift 2 ;;
    --dest) DEST="$2"; shift 2 ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 1 ;;
  esac
done

command -v modal >/dev/null || { echo "modal CLI not found: pip install modal && modal setup" >&2; exit 1; }
if [[ -e "$DEST" ]]; then echo "$DEST already exists, pick another --dest" >&2; exit 1; fi
mkdir -p "$DEST/runs"

exists() { modal volume ls "$VOLUME" "$1" >/dev/null 2>&1; }

fetch() {  # fetch <path on volume> <existing local folder to put it in>
  # modal volume get keeps the last part of the remote path (data/, adapter/) under the
  # local folder, but only when that folder already exists; otherwise it writes every
  # file to the same path and fails with "Is a directory".
  if exists "$1"; then
    echo "-> $1"
    mkdir -p "$2"
    modal volume get "$VOLUME" "$1" "$2/"
  else
    echo "   skip $1 (not on the volume)"
  fi
}

echo "Downloading from Modal volume '$VOLUME' into $DEST"
fetch data  "$DEST"          # synth.jsonl + every prepared train/dev set
fetch evals "$DEST"          # per-record scoring results

for run in $RUNS; do
  mkdir -p "$DEST/runs/$run"
  fetch "runs/$run/adapter" "$DEST/runs/$run"
  if [[ "$WITH_MERGED" == 1 ]]; then
    fetch "runs/$run/merged" "$DEST/runs/$run"
  fi
done

# Checksums, so a later copy can be checked against this one.
( cd "$DEST"
  if command -v sha256sum >/dev/null; then SUM="sha256sum"; else SUM="shasum -a 256"; fi
  find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 $SUM > SHA256SUMS )

echo
echo "Saved to $DEST:"
du -sh "$DEST"/* 2>/dev/null || true
[[ -f "$DEST/data/synth.jsonl" ]] && echo "synthetic records: $(wc -l < "$DEST/data/synth.jsonl")"

if [[ -n "$HF_REPO" ]]; then
  echo
  echo "Uploading to PRIVATE Hugging Face dataset repo $HF_REPO"
  huggingface-cli upload "$HF_REPO" "$DEST" . --repo-type dataset --private
fi
