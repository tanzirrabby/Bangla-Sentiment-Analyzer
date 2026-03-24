import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


DEFAULT_ID2LABEL = {
    0: 'negative',
    1: 'neutral',
    2: 'positive',
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Fine-tune a transformer for Bangla sentiment classification')
    parser.add_argument('--train-file', type=str, required=True)
    parser.add_argument('--valid-file', type=str, required=True)
    parser.add_argument('--output-dir', type=str, required=True)
    parser.add_argument('--model-name', type=str, default='xlm-roberta-base')
    parser.add_argument('--num-labels', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--learning-rate', type=float, default=2e-5)
    parser.add_argument('--max-length', type=int, default=128)
    return parser.parse_args()


def load_dataframe(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {'text', 'label'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns in {path}: {missing}')
    return df[['text', 'label']].dropna()


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        'accuracy': accuracy_score(labels, preds),
        'f1_macro': f1_score(labels, preds, average='macro'),
    }


def main() -> None:
    args = parse_args()

    train_df = load_dataframe(args.train_file)
    valid_df = load_dataframe(args.valid_file)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    train_ds = Dataset.from_pandas(train_df)
    valid_ds = Dataset.from_pandas(valid_df)

    def tokenize(batch):
        return tokenizer(
            batch['text'],
            truncation=True,
            max_length=args.max_length,
        )

    train_ds = train_ds.map(tokenize, batched=True)
    valid_ds = valid_ds.map(tokenize, batched=True)

    train_ds = train_ds.rename_column('label', 'labels')
    valid_ds = valid_ds.rename_column('label', 'labels')

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=args.num_labels,
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_args = TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy='epoch',
        save_strategy='epoch',
        logging_strategy='steps',
        logging_steps=20,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model='f1_macro',
        greater_is_better=True,
        report_to='none',
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    id2label = {i: DEFAULT_ID2LABEL.get(i, f'class_{i}') for i in range(args.num_labels)}
    with (output_dir / 'label_mapping.json').open('w', encoding='utf-8') as fp:
        json.dump(id2label, fp, ensure_ascii=False, indent=2)

    print(f'Model and tokenizer saved to: {output_dir}')


if __name__ == '__main__':
    main()
