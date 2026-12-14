#!/bin/bash
# Download everything the programs need. Safe to run again: finished files are kept.
set -eo pipefail
cd "$(dirname "$0")"
get() { [ -s "$2" ] || { mkdir -p "$(dirname "$2")"; echo "get $2"; curl -fL --retry 5 --progress-bar -o "$2.part" "$1"; mv "$2.part" "$2"; }; }
model() { for f in config.json tokenizer.json model.safetensors; do get "https://huggingface.co/$1/resolve/main/$f" "models/$(basename "$1")/$f"; done; }
python3 -m venv envs/py; envs/py/bin/pip install -q numpy pandas scikit-learn scipy matplotlib
B=https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit/resolve/main
get $B/train.csv data/resume/train.csv
get $B/test.csv data/resume/test.csv
envs/py/bin/python experiments/export.py
model BAAI/bge-small-en-v1.5
model cross-encoder/ms-marco-MiniLM-L6-v2
