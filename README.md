# SMS Transaction Classifier

This repository contains a modular SMS transaction classification project with three model options:

- TF-IDF + Logistic Regression (`tfidf`)
- PyTorch CNN text classifier (`cnn`)
- HuggingFace BERT fine-tuning (`bert`)

Structure
- `config.py` — paths and hyperparameters
- `data/` — sample and user datasets
- `models/` — model implementations
- `training/` — dataset loaders and training script
- `evaluation/` — metrics and comparison tools

Quickstart

1. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

2. Prepare a CSV at `data/your_data.csv` with columns `text,label`. A small example is provided: `data/example_sms.csv`.

3. Train TF-IDF model:

```bash
python training/train.py --model tfidf --data data/example_sms.csv
```

4. Train CNN model (saves a persistent vocab to `models_saved/cnn_vocab.json`):

```bash
python training/train.py --model cnn --data data/example_sms.csv
```

5. Fine-tune BERT:

```bash
python training/train.py --model bert --data data/example_sms.csv
```

6. Compare saved model metrics:

```bash
python evaluation/compare_models.py
```

Notes
- The CNN uses a simple whitespace tokenizer and a saved JSON vocab. For production, replace with a tokenizer + pretrained embeddings.
- BERT uses the model from `config.py` (`distilbert-base-uncased` by default) and HuggingFace `Trainer`.
- Metrics saved under `models_saved/` include `*_metrics.json` for quick comparison.

If you want, I can add CI, unit tests, or convert the CNN pipeline to use `torchtext` or `huggingface/tokenizers` for better tokenization.
# NLP-Based SMS Transaction Classifier

Financial SMS classification pipeline comparing traditional ML and deep learning models.

## Models Implemented

- TF-IDF + Logistic Regression
- CNN for Text Classification
- Fine-tuned BERT (HuggingFace Transformers)

## Features

- Text preprocessing pipeline
- Tokenization & padding
- Model comparison framework
- F1-score evaluation
- Lightweight model compression

## Tech Stack

- PyTorch
- HuggingFace Transformers
- Scikit-learn
- Pandas
- NumPy

## Project Structure

models/ → TF-IDF, CNN, BERT  
training/ → model training pipeline  
evaluation/ → metrics & comparison  