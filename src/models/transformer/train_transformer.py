# src/models/transformer/train_transformer.py

import argparse
import os
import json
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)


def load_data(
    csv_path: str,
    text_col: str = "text",
    label_col: str = "label",
    test_size: float = 0.1,
    random_state: int = 42,
) -> Tuple[DatasetDict, Dict[str, int], Dict[int, str]]:
    """
    Load labeled CSV and create HF DatasetDict with train/validation splits.
    """
    df = pd.read_csv(csv_path)

    if text_col not in df.columns or label_col not in df.columns:
        raise ValueError(
            f"CSV must contain '{text_col}' and '{label_col}'. "
            f"Found: {list(df.columns)}"
        )

    df = df[[text_col, label_col]].dropna()
    df = df.rename(columns={text_col: "text", label_col: "label_str"})

    # Map labels -> ids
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

    dataset_dict = DatasetDict(
        {
            "train": train_ds,
            "validation": val_ds,
        }
    )

    return dataset_dict, label2id, id2label


def tokenize_datasets(
    dataset: DatasetDict,
    tokenizer,
    max_length: int = 256,
) -> DatasetDict:
    """
    Tokenize text field for all splits.
    """

    def preprocess_batch(examples):
        # Do NOT aggressively normalize Arabic here; AraBERT was pretrained
        # on its own preprocessing. If you want, you can later plug in
        # arabert.preprocess.ArabertPreprocessor.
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


def compute_metrics(eval_pred):
    """
    Compute Accuracy, Precision, Recall, F1 (weighted).
    """
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)

    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )

    return {
        "accuracy": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def train_transformer(
    train_csv: str,
    base_model_name: str,
    output_dir: str,
    text_col: str = "text",
    label_col: str = "label",
    max_length: int = 256,
    batch_size: int = 8,
    num_epochs: float = 3.0,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    test_size: float = 0.1,
    seed: int = 42,
):
    print(f"[INFO] Loading data from {train_csv} ...")
    dataset, label2id, id2label = load_data(
        csv_path=train_csv,
        text_col=text_col,
        label_col=label_col,
        test_size=test_size,
        random_state=seed,
    )

    num_labels = len(label2id)
    print("[INFO] Labels mapping:", label2id)

    print(f"[INFO] Loading tokenizer & model: {base_model_name} ...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )

    print("[INFO] Tokenizing datasets ...")
    tokenized_datasets = tokenize_datasets(dataset, tokenizer, max_length=max_length)

    # Training arguments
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
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    print("[INFO] Starting training ...")
    trainer.train()

    print("[INFO] Evaluating best model on validation set ...")
    eval_metrics = trainer.evaluate()
    print("[RESULT] Eval metrics:", eval_metrics)

    print(f"[INFO] Saving final model & tokenizer to {output_dir} ...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Save label mapping explicitly (for convenience)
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
    print(f"[INFO] Saved label mapping to {label_map_path}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune an Arabic transformer (AraBERT) for news multi-class classification."
    )
    parser.add_argument(
        "--train_csv",
        type=str,
        required=True,
        help="Path to labeled CSV file.",
    )
    parser.add_argument(
        "--base_model_name",
        type=str,
        default="aubmindlab/bert-base-arabertv02",
        help="Base transformer model name (e.g., aubmindlab/bert-base-arabertv02).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/models/arabert_news_classifier",
        help="Directory to save fine-tuned model.",
    )
    parser.add_argument("--text_col", type=str, default="text")
    parser.add_argument("--label_col", type=str, default="label")
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_epochs", type=float, default=3.0)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--test_size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    train_transformer(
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