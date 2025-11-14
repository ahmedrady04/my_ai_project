#!/usr/bin/env bash
set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

echo "Running local transformer inference test..."
python -m src.models.transformer.infer_transformer

echo
echo "If FastAPI is running, test the API:"
echo "curl -X POST http://localhost:8000/predict -H 'Content-Type: application/json' -d '{\"text\": \"مصادر مجهولة تؤكد أن الحكومة ستسقط غدًا.\"}'"