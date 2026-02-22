import argparse
import json
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split

from sklearn.model_selection import train_test_split

from config import DATA_DIR, MODELS_DIR, RANDOM_SEED, BATCH_SIZE, MAX_SEQ_LEN, DEVICE, BERT_MODEL_NAME, EPOCHS, LR

from models.tfidf_model import TfidfLogistic
from models.cnn_text_model import TextCNN
from models.bert_model import BertHelper
from training.dataset import TextCSV, collate_for_cnn
from evaluation.metrics import compute_metrics


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_tfidf(args):
    csv = args.data
    ds = TextCSV(csv)
    texts = ds.texts
    labels = [list(ds.label_map.keys())[list(ds.label_map.values()).index(l)] for l in ds.encoded]
    X_train, X_val, y_train, y_val = train_test_split(texts, labels, test_size=0.2, random_state=RANDOM_SEED)

    model = TfidfLogistic()
    model.fit(X_train, y_train)
    preds = model.predict(X_val)

    metrics = compute_metrics(y_val, preds)
    out = MODELS_DIR / "tfidf_metrics.json"
    out.write_text(json.dumps(metrics, indent=2))
    model.save(MODELS_DIR / "tfidf.joblib")
    print("TF-IDF metrics:", metrics)


def train_cnn(args):
    csv = args.data
    ds = TextCSV(csv)
    # Use simple tokenization via PyTorch Dataset collate
    train_size = int(0.8 * len(ds))
    val_size = len(ds) - train_size
    train_ds, val_ds = random_split(ds, [train_size, val_size])

    # build persistent vocab from all texts and save it
    all_texts = ds.texts
    from training.dataset import build_vocab_from_texts, save_vocab
    vocab = build_vocab_from_texts(all_texts)
    vocab_path = MODELS_DIR / 'cnn_vocab.json'
    save_vocab(vocab, str(vocab_path))

    def collate_fn(batch):
        return collate_for_cnn(batch, vocab=vocab, max_len=MAX_SEQ_LEN)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    vocab_size = max(2, len(vocab))
    num_classes = len(ds.label_map)

    model = TextCNN(vocab_size=vocab_size, num_classes=num_classes)
    model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()

    for epoch in range(5):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

    # eval
    model.eval()
    y_true = []
    y_pred = []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(DEVICE)
            logits = model(xb)
            preds = logits.argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(yb.tolist())

    # map back to labels
    inv_map = {v: k for k, v in ds.label_map.items()}
    y_true_labels = [inv_map[i] for i in y_true]
    y_pred_labels = [inv_map[i] for i in y_pred]
    metrics = compute_metrics(y_true_labels, y_pred_labels)
    (MODELS_DIR / "cnn_metrics.json").write_text(json.dumps(metrics, indent=2))
    torch.save(model.state_dict(), MODELS_DIR / "cnn.pt")
    print("CNN metrics:", metrics)


def train_bert(args):
    from transformers import TrainingArguments, Trainer
    from datasets import Dataset

    csv = args.data
    df = __import__('pandas').read_csv(csv)
    # label mapping
    labels = sorted(df['label'].unique().tolist())
    label2id = {l: i for i, l in enumerate(labels)}
    df['label_id'] = df['label'].map(label2id)

    train_df, val_df = train_test_split(df, test_size=0.2, random_state=RANDOM_SEED)
    bert = BertHelper(model_name=BERT_MODEL_NAME, num_labels=len(labels))
    tokenizer = bert.get_tokenizer()

    def tokenize_fn(examples):
        return tokenizer(examples['text'], truncation=True, padding='max_length', max_length=MAX_SEQ_LEN)

    train_ds = Dataset.from_pandas(train_df[['text','label_id']]).rename_column('label_id','labels')
    val_ds = Dataset.from_pandas(val_df[['text','label_id']]).rename_column('label_id','labels')
    train_ds = train_ds.map(lambda x: tokenizer(x['text'], truncation=True, padding='max_length', max_length=MAX_SEQ_LEN), batched=True)
    val_ds = val_ds.map(lambda x: tokenizer(x['text'], truncation=True, padding='max_length', max_length=MAX_SEQ_LEN), batched=True)
    train_ds.set_format(type='torch', columns=['input_ids','attention_mask','labels'])
    val_ds.set_format(type='torch', columns=['input_ids','attention_mask','labels'])

    model = bert.get_model()

    training_args = TrainingArguments(
        output_dir=str(MODELS_DIR / 'bert'),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        evaluation_strategy='epoch',
        save_strategy='epoch',
        learning_rate=LR,
        logging_dir=str(MODELS_DIR / 'logs')
    )

    def compute_metrics_hf(p):
        preds = p.predictions.argmax(-1)
        labels = p.label_ids
        inv = {v:k for k,v in label2id.items()}
        y_true = [inv[int(l)] for l in labels]
        y_pred = [inv[int(p)] for p in preds]
        return compute_metrics(y_true, y_pred)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics_hf,
    )

    trainer.train()
    metrics = trainer.evaluate()
    (MODELS_DIR / "bert_metrics.json").write_text(json.dumps(metrics, indent=2))
    trainer.save_model(str(MODELS_DIR / 'bert'))
    print("BERT eval metrics saved.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help='CSV file with text,label columns')
    parser.add_argument('--model', choices=['tfidf','cnn','bert'], required=True)
    args = parser.parse_args()

    set_seed(RANDOM_SEED)

    if args.model == 'tfidf':
        train_tfidf(args)
    elif args.model == 'cnn':
        train_cnn(args)
    elif args.model == 'bert':
        train_bert(args)


if __name__ == '__main__':
    main()
