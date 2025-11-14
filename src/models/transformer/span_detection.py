# src/models/transformer/span_detection.py

import argparse
import os
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)


# --------- Training ---------

def load_sentence_data(
    csv_path: str,
    text_col: str = "sentence",
    label_col: str = "label",
    test_size: float = 0.1,
    random_state: int = 42,
) -> Tuple[DatasetDict, Dict[str, int], Dict[int, str]]:
    df = pd.read_csv(csv_path)

    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(
            f"CSV must contain '{text_col}' and '{label_col}' columns. "
            f"Found: {list(df.columns)}"
        )

    df = df[[text_col, label_col]].dropna()
    df = df.rename(columns={text_col: "text", label_col: "label_str"})

    label_list = sorted(df["label_str"].unique().tolist())
    label2id = {lbl: i for i, lbl in enumerate(label_list)}
    id2label = {i: lbl for lbl, i in label2id.items()}
    df["label"] = df["label_str"].map(label2id)

    train_df, val_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["label_str"],
    )

    train_ds = Dataset.from_pandas(train_df[["text", "label"]].reset_index(drop=True))
    val_ds = Dataset.from_pandas(val_df[["text", "label"]].reset_index(drop=True))

    dataset = DatasetDict({"train": train_ds, "validation": val_ds})
    return dataset, label2id, id2label


def tokenize_sentence_datasets(dataset: DatasetDict, tokenizer, max_length: int = 128) -> DatasetDict:
    def preprocess_batch(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    tokenized = dataset.map(
        preprocess_batch,
        batched=True,
        remove_columns=["text"],
    )
    return tokenized


def span_compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def train_span_classifier(
    train_csv: str,
    base_model_name: str,
    output_dir: str,
    text_col: str = "sentence",
    label_col: str = "label",
    max_length: int = 128,
    batch_size: int = 8,
    num_epochs: float = 3.0,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    test_size: float = 0.1,
    seed: int = 42,
):
    print(f"[SPAN] Loading sentence-level data from {train_csv} ...")
    dataset, label2id, id2label = load_sentence_data(
        csv_path=train_csv,
        text_col=text_col,
        label_col=label_col,
        test_size=test_size,
        random_state=seed,
    )

    num_labels = len(label2id)
    print("[SPAN] Labels mapping:", label2id)

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_name,
        num_labels=num_labels,
        label2id=label2id,
        id2label=id2label,
    )

    tokenized = tokenize_sentence_datasets(dataset, tokenizer, max_length=max_length)

    training_args = TrainingArguments(
        output_dir=output_dir,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=num_epochs,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        logging_dir=os.path.join(output_dir, "logs"),
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        seed=seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        compute_metrics=span_compute_metrics,
    )

    print("[SPAN] Training span classifier ...")
    trainer.train()

    print("[SPAN] Evaluating best model ...")
    metrics = trainer.evaluate()
    print("[SPAN] Eval metrics:", metrics)

    print("[SPAN] Saving model & tokenizer to", output_dir)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save label mapping
    label_map_path = os.path.join(output_dir, "label_mapping.json")
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "label2id": label2id,
                "id2label": {str(k): v for k, v in id2label.items()},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print("[SPAN] Saved label mapping to", label_map_path)


def parse_train_args():
    parser = argparse.ArgumentParser(
        description="Train Arabic sentence-level propaganda span classifier."
    )
    parser.add_argument("--train_csv", type=str, required=True)
    parser.add_argument(
        "--base_model_name",
        type=str,
        default="aubmindlab/bert-base-arabertv02",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/models/arabic_span_classifier",
    )
    parser.add_argument("--text_col", type=str, default="sentence")
    parser.add_argument("--label_col", type=str, default="label")
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_epochs", type=float, default=3.0)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--test_size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# --------- Inference (span detection) ---------

import re
import torch
from pathlib import Path


@dataclass
class SpanPrediction:
    sentence: str
    label: str
    probabilities: Dict[str, float]
    start_char: int
    end_char: int
    risk_score: float


class PropagandaSpanDetector:
    """
    Detect propaganda-like sentences in a longer Arabic text.

    Assumes labels include at least one 'none' class for neutral sentences.
    """

    def __init__(self, model_dir: str = "data/models/arabic_span_classifier", device: str | None = None):
        self.model_dir = Path(model_dir)
        if not self.model_dir.exists():
            raise FileNotFoundError(
                f"Span model directory {self.model_dir} not found. Train it first."
            )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model.to(self.device)
        self.model.eval()

        # label mapping
        self.label2id = self.model.config.label2id
        self.id2label = self.model.config.id2label

        # try mapping file
        mapping_file = self.model_dir / "label_mapping.json"
        if mapping_file.exists():
            with open(mapping_file, "r", encoding="utf-8") as f:
                mapping = json.load(f)
            self.label2id = mapping.get("label2id", self.label2id)
            raw_id2label = mapping.get("id2label", self.id2label)
            self.id2label = {int(k): v for k, v in raw_id2label.items()}

        # which label is "none"/neutral?
        self.none_labels = {lbl for lbl in self.label2id.keys() if lbl.lower() in {"none", "neutral", "no_propaganda"}}

        # risk weight per sentence label (you can tweak)
        self.risk_weights = {
            "none": 0.0,
            "neutral": 0.0,
            "no_propaganda": 0.0,
            "fear_appeal": 0.9,
            "name_calling": 0.8,
            "loaded_language": 0.7,
        }
        self.default_risk_weight = 0.6

    # simple Arabic sentence splitter
    SENT_SPLIT_REGEX = re.compile(r"(?<=[\.!\؟\!؟])\s+")

    def _split_sentences(self, text: str) -> List[Tuple[str, int, int]]:
        """
        Split text into sentences and track character offsets.
        Returns list of (sentence, start_char, end_char).
        """
        text = text.strip()
        if not text:
            return []

        # We manually walk the string to track offsets after splitting
        parts = re.split(self.SENT_SPLIT_REGEX, text)
        sentences = []
        offset = 0

        for part in parts:
            sent = part.strip()
            if not sent:
                offset += len(part)
                continue

            # find this sentence from current offset onwards
            idx = text.find(sent, offset)
            if idx == -1:
                idx = offset
            start = idx
            end = idx + len(sent)
            sentences.append((sent, start, end))
            offset = end

        return sentences

    def _compute_risk(self, label_probs: Dict[str, float]) -> float:
        score = 0.0
        for lbl, p in label_probs.items():
            w = self.risk_weights.get(lbl, self.default_risk_weight)
            score += p * w
        return float(max(0.0, min(1.0, score)))

    def _predict_sentence(self, sentence: str, max_length: int = 128) -> Tuple[str, Dict[str, float], float]:
        inputs = self.tokenizer(
            sentence,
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
            lbl = self.id2label.get(idx, str(idx))
            label_probs[lbl] = float(p)

        pred_idx = int(probs.argmax())
        pred_label = self.id2label.get(pred_idx, str(pred_idx))
        risk = self._compute_risk(label_probs)
        return pred_label, label_probs, risk

    def analyze_article(
        self,
        text: str,
        max_length: int = 128,
        min_prob: float = 0.5,
        min_risk: float = 0.4,
    ) -> List[SpanPrediction]:
        """
        Analyze article text and return suspicious sentences as spans.

        Filters:
          - ignore sentences where predicted label is in none_labels
          - ignore if max probability < min_prob
          - ignore if sentence risk < min_risk
        """
        spans: List[SpanPrediction] = []
        sentences = self._split_sentences(text)

        for sent, start, end in sentences:
            if not sent.strip():
                continue

            label, probs, risk = self._predict_sentence(sent, max_length=max_length)

            max_prob = max(probs.values()) if probs else 0.0
            if label in self.none_labels:
                continue
            if max_prob < min_prob:
                continue
            if risk < min_risk:
                continue

            spans.append(
                SpanPrediction(
                    sentence=sent,
                    label=label,
                    probabilities=probs,
                    start_char=start,
                    end_char=end,
                    risk_score=risk,
                )
            )

        return spans


if __name__ == "__main__":
    # CLI training entrypoint
    args = parse_train_args()
    os.makedirs(args.output_dir, exist_ok=True)
    train_span_classifier(
        train_csv=args.train_csv,
        base_model_name=args.base_model_name,
        output_dir=args.output_dir,
        text_col=args.text_col,
        label_col=args.label_col,
        max_length=args.max_length,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        test_size=args.test_size,
        seed=args.seed,
    )