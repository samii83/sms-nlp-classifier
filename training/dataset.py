import json
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase
from typing import List, Optional, Dict


class TextCSV(Dataset):
    def __init__(self, csv_path: str, text_col: str = "text", label_col: str = "label", label_map: Optional[dict] = None):
        df = pd.read_csv(csv_path)
        if label_col not in df.columns:
            raise ValueError(f"Label column {label_col} not in CSV")
        self.texts = df[text_col].astype(str).tolist()
        self.labels = df[label_col].tolist()
        self.label_map = label_map or self._build_label_map(self.labels)
        self.encoded = [self.label_map[l] for l in self.labels]

    @staticmethod
    def _build_label_map(labels: List):
        uniq = sorted(list(set(labels)))
        return {v: i for i, v in enumerate(uniq)}

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx], self.encoded[idx]


def build_vocab_from_texts(texts: List[str], min_freq: int = 1, lower: bool = True) -> Dict[str, int]:
    freq = {}
    for t in texts:
        if lower:
            t = t.lower()
        for tok in t.split():
            freq[tok] = freq.get(tok, 0) + 1
    # reserve 0 for padding
    vocab = {"<pad>": 0, "<unk>": 1}
    for tok, c in sorted(freq.items(), key=lambda x: (-x[1], x[0])):
        if c >= min_freq and tok not in vocab:
            vocab[tok] = len(vocab)
    return vocab


def save_vocab(vocab: Dict[str, int], path: str):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)


def load_vocab(path: str) -> Dict[str, int]:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def collate_for_cnn(batch, vocab: Optional[Dict[str, int]] = None, max_len=128):
    texts, labels = zip(*batch)
    tokenized = [t.lower().split() for t in texts]
    if vocab is None:
        vocab = build_vocab_from_texts(texts)
    seqs = []
    unk = vocab.get('<unk>', 1)
    for tokens in tokenized:
        ids = [vocab.get(tok, unk) for tok in tokens]
        seqs.append(ids)
    # pad/truncate
    maxl = min(max(len(s) for s in seqs), max_len)
    padded = [s[:maxl] + [vocab.get('<pad>', 0)] * (maxl - len(s[:maxl])) for s in seqs]
    return torch.tensor(padded, dtype=torch.long), torch.tensor(labels, dtype=torch.long)
