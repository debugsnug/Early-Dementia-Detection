# models.py
import torch
import torch.nn as nn
import math

# ------------------------------
# Positional Encoding
# ------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

# ------------------------------
# Transformer Encoder Only
# ------------------------------
class TransformerEncoderOnly(nn.Module):
    def __init__(self, embed_dim=384, nhead=8, num_layers=2, dim_feedforward=512, dropout=0.1):
        super().__init__()
        self.pos = PositionalEncoding(embed_dim)
        enc_layer = nn.TransformerEncoderLayer(embed_dim, nhead, dim_feedforward, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)
    
    def forward(self, x, seq_lens=None):
        x = self.pos(x)
        mask = None
        if seq_lens is not None:
            max_len = x.size(1)
            mask = torch.arange(max_len, device=x.device).unsqueeze(0) >= seq_lens.unsqueeze(1)
        out = self.encoder(x, src_key_padding_mask=mask)

        # Mean pooling
        if seq_lens is not None:
            mask_f = (~mask).unsqueeze(-1).float()
            pooled = (out * mask_f).sum(1) / seq_lens.unsqueeze(1).clamp(min=1).float()
        else:
            pooled = out.mean(1)
        return pooled  # shape: (batch, embed_dim)
