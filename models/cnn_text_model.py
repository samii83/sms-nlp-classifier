import torch
import torch.nn as nn


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, num_classes=2, kernel_sizes=(3,4,5), num_filters=100, padding_idx=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.convs = nn.ModuleList([
            nn.Conv1d(in_channels=embed_dim, out_channels=num_filters, kernel_size=k)
            for k in kernel_sizes
        ])
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), num_classes)

    def forward(self, x):
        # x: (batch, seq_len)
        emb = self.embedding(x)  # (batch, seq_len, embed_dim)
        emb = emb.permute(0, 2, 1)  # (batch, embed_dim, seq_len)
        conv_outs = [torch.relu(conv(emb)) for conv in self.convs]
        pooled = [torch.max(c, dim=2)[0] for c in conv_outs]
        cat = torch.cat(pooled, dim=1)
        out = self.dropout(cat)
        logits = self.fc(out)
        return logits
