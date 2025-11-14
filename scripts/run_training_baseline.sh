#!/usr/bin/env bash
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

CSV_PATH="data/processed/labeled_news.csv"

python -m src.models.baseline.train_baseline \
  --csv_path "$CSV_PATH" \
  --model_out data/models/baseline.joblib \
  --text_col text \
  --label_col label \
  --test_size 0.2