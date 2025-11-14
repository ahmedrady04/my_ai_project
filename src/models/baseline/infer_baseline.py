# src/models/baseline/infer_baseline.py

from pathlib import Path
from typing import List, Dict, Any

import joblib

DEFAULT_MODEL_PATH = Path("data/models/baseline.joblib")


class BaselineFakeNewsDetector:
    def __init__(self, model_path: str = None):
        model_path = model_path or str(DEFAULT_MODEL_PATH)
        self.model_path = model_path
        self.pipeline = self._load_model()

    def _load_model(self):
        if not Path(self.model_path).exists():
            raise FileNotFoundError(
                f"Model file not found at {self.model_path}. "
                f"Train it first using train_baseline.py."
            )
        return joblib.load(self.model_path)

    def predict_one(self, text: str) -> Dict[str, Any]:
        label = self.pipeline.predict([text])[0]
        return {
            "label": label,
            "score": None,
            "risk_score": None,
        }

    def predict_batch(self, texts: List[str]) -> List[Dict[str, Any]]:
        preds = self.pipeline.predict(texts)
        outputs = []
        for text, label in zip(texts, preds):
            outputs.append(
                {
                    "text": text,
                    "label": label,
                    "score": None,
                    "risk_score": None,
                }
            )
        return outputs


if __name__ == "__main__":
    detector = BaselineFakeNewsDetector()
    example_text = "صرح مسؤول مجهول أن الحرب ستبدأ غدًا في جميع الدول المجاورة."
    result = detector.predict_one(example_text)
    print(result)