# src/models/transformer/infer_transformer.py

from pathlib import Path
from typing import List, Dict, Any, Optional
import json

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class TransformerMisinfoDetector:
    def __init__(self, model_dir: str = "data/models/arabic_news_transformer", device: Optional[str] = None):
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"Model directory {self.model_dir} not found. Train it first."
            )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model.to(self.device)
        self.model.eval()

        self.label2id = self.model.config.label2id
        self.id2label = self.model.config.id2label

        mapping_file = self.model_dir / "label_mapping.json"
        if mapping_file.exists():
            with open(mapping_file, "r", encoding="utf-8") as f:
                mapping = json.load(f)
            self.label2id = mapping.get("label2id", self.label2id)
            raw_id2label = mapping.get("id2label", self.id2label)
            self.id2label = {int(k): v for k, v in raw_id2label.items()}

        self.risk_weights = {
            "real": 0.0,
            "misleading": 0.6,
            "fake": 1.0,
            "propaganda": 1.0,
        }
        self.default_risk_weight = 0.5

    def _compute_risk_score(self, label_probs: Dict[str, float]) -> float:
        score = 0.0
        for label, prob in label_probs.items():
            w = self.risk_weights.get(label, self.default_risk_weight)
            score += prob * w
        return float(max(0.0, min(1.0, score)))

    def predict_one(self, text: str, max_length: int = 256) -> Dict[str, Any]:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding="max_length",
            max_length=max_length,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

        label_probs: Dict[str, float] = {}
        for idx, p in enumerate(probs):
            label_name = self.id2label.get(idx, str(idx))
            label_probs[label_name] = float(p)

        pred_idx = int(probs.argmax())
        pred_label = self.id2label.get(pred_idx, str(pred_idx))
        risk_score = self._compute_risk_score(label_probs)

        return {
            "label": pred_label,
            "probabilities": label_probs,
            "risk_score": risk_score,
            "raw_text": text,
        }

    def predict_batch(self, texts: List[str], max_length: int = 256) -> List[Dict[str, Any]]:
        return [self.predict_one(t, max_length=max_length) for t in texts]


if __name__ == "__main__":
    detector = TransformerMisinfoDetector()
    example_text = "مصادر مجهولة تؤكد أن الحكومة ستسقط غدًا بسبب مؤامرة كبرى من دول معادية."
    print(detector.predict_one(example_text))