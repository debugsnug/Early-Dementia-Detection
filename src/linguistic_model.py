"""Linguistic Transformer Encoder over sentence embeddings."""

import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for sentence sequences."""

    def __init__(self, d_model: int, max_len: int = 500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TransformerEncoderOnly(nn.Module):
    """Transformer encoder over sentence-level embeddings."""

    def __init__(
        self,
        embed_dim: int = 384,
        nhead: int = 8,
        num_layers: int = 2,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.pos = PositionalEncoding(embed_dim)
        enc_layer = nn.TransformerEncoderLayer(
            embed_dim, nhead, dim_feedforward, dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers)

    def forward(
        self,
        x: torch.Tensor,
        seq_lens: torch.Tensor | None = None,
        return_sequence: bool = False,
    ):
        x = self.pos(x)
        mask = None
        if seq_lens is not None:
            max_len = x.size(1)
            mask = torch.arange(max_len, device=x.device).unsqueeze(0) >= seq_lens.unsqueeze(1)
            # Guard against all-masked rows (seq_len == 0) causing NaN in attention.
            all_masked = mask.all(dim=1)
            if all_masked.any():
                mask = mask.clone()
                mask[all_masked, 0] = False

        out = self.encoder(x, src_key_padding_mask=mask)
        if return_sequence:
            return out, mask

        if seq_lens is not None:
            mask_f = (~mask).unsqueeze(-1).float()
            pooled = (out * mask_f).sum(1) / mask_f.sum(1).clamp(min=1.0)
        else:
            pooled = out.mean(1)
        return pooled
