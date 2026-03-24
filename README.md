# Bangla Sentiment Analyzer

A production-ready NLP text classification project for **Bangla sentiment analysis** using:

- **Python**
- **Hugging Face Transformers**
- **FastAPI**

This repository includes:

- Fine-tuning pipeline for transformer-based sentiment classification.
- Inference service with a real-time REST API.
- Support for social media posts, product reviews, and news text.

---

## Project Structure

```text
.
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── inference.py
│   ├── main.py
│   └── schemas.py
├── data/
│   ├── sample_train.csv
│   └── sample_valid.csv
├── models/                # model artifacts saved here after training
├── training/
│   ├── __init__.py
│   └── train.py
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Dataset Format

Training and validation CSV files must include these columns:

- `text`: Bangla sentence/document.
- `label`: sentiment class id.

Suggested label mapping:

- `0` = negative
- `1` = neutral
- `2` = positive

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Fine-Tune the Model

By default, training uses `xlm-roberta-base` (strong multilingual baseline for Bangla).

```bash
python -m training.train \
  --train-file data/sample_train.csv \
  --valid-file data/sample_valid.csv \
  --output-dir models/bangla-sentiment-xlmr \
  --model-name xlm-roberta-base \
  --num-labels 3 \
  --epochs 2 \
  --batch-size 8
```

Training outputs:

- Hugging Face model + tokenizer in `--output-dir`
- `label_mapping.json`

---

## Run FastAPI Inference Server

```bash
export MODEL_DIR=models/bangla-sentiment-xlmr
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## API Endpoints

### Health

```bash
curl http://127.0.0.1:8000/health
```

### Single prediction

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "এই ফোনটি দারুণ! ব্যাটারি ব্যাকআপ খুব ভালো।"}'
```

### Batch prediction

```bash
curl -X POST http://127.0.0.1:8000/predict-batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["খুব খারাপ সার্ভিস", "পণ্যটি মোটামুটি", "চমৎকার অভিজ্ঞতা"]}'
```

---

## Notes for Production

- Serve with gunicorn + uvicorn workers.
- Add request logging and auth if exposed publicly.
- Use a stronger Bangla model/checkpoint if available for your domain.
- Add dataset balancing and hyperparameter search for better accuracy.

