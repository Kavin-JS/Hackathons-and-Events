#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "=========================================="
echo "AMLC26 - CachyOS/Linux Runner"
echo "=========================================="

if [[ ! -f "student_resource/dataset/train/train_source1.tsv" ]]; then
    echo "ERROR: Dataset not found."
    echo "Extract this package into the AMLC26 project root."
    exit 1
fi

if [[ ! -d ".venv" ]]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

echo
echo "Starting AMLC26 pipeline..."
echo "Keep the laptop plugged in and avoid memory-heavy applications."
echo

exec systemd-inhibit --what=sleep:idle --why="AMLC26 pipeline" \
    python code/business_entity_resolution/src/pipeline.py \
    --train-sample 200000 \
    --val-frac 0.15 \
    --max-cands 100 \
    --max-tok1 20
