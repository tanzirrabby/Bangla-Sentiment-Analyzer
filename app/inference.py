import json
from pathlib import Path
from typing import List

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class SentimentInferenceService:
    def __init__(self, model_dir: str, max_length: int = 128):
        self.model_dir = Path(model_dir)
        self.max_length = max_length

        if not self.model_dir.exists():
            raise FileNotFoundError(
                f'Model directory not found: {self.model_dir}. '
                'Train the model first or point MODEL_DIR to a valid checkpoint.'
            )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
        self.model.eval()

        mapping_file = self.model_dir / 'label_mapping.json'
        if mapping_file.exists():
            self.id2label = {int(k): v for k, v in json.loads(mapping_file.read_text(encoding='utf-8')).items()}
        else:
            self.id2label = {0: 'negative', 1: 'neutral', 2: 'positive'}

    @torch.no_grad()
    def predict(self, text: str) -> dict:
        encoded = self.tokenizer(
            text,
            return_tensors='pt',
            truncation=True,
            padding=True,
            max_length=self.max_length,
        )

        output = self.model(**encoded)
        probs = torch.softmax(output.logits, dim=-1)[0]
        label_id = int(torch.argmax(probs).item())
        confidence = float(probs[label_id].item())

        return {
            'label': self.id2label.get(label_id, str(label_id)),
            'label_id': label_id,
            'confidence': round(confidence, 6),
        }

    def predict_batch(self, texts: List[str]) -> List[dict]:
        return [self.predict(t) for t in texts]
