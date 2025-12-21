#!/usr/bin/env bash
set -e

echo "======================================"
echo " PHASE 1 — DATA → MODEL PIPELINE START "
echo "======================================"

export PYTHONPATH=src

echo "[1/4] Downloading dataset..."
poetry run python src/data/download.py

echo "[2/4] Validating dataset..."
poetry run python src/data/validate.py

echo "[3/4] Preprocessing data..."
poetry run python src/data/preprocess.py

echo "[4/4] Training model..."
poetry run python src/training/train.py

echo "======================================"
echo " PHASE 1 COMPLETED SUCCESSFULLY ✅"
echo "======================================"


