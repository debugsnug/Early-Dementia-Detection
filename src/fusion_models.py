"""Baseline and novel Temporal-Discourse Cross-Modal Attention (TD-CMA) fusion models."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.linguistic_model import PositionalEncoding


class UnimodalMLP(nn.Module):
    """Standard regularized MLP baseline for a single modality."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EarlyConcatMLP(nn.Module):
    """Baseline early-concatenation MLP (mirrors FinalClassifier in train_final_classifier.py)."""

    def __init__(self, acoustic_dim: int = 1024, ling_dim: int = 384, dropout: float = 0.5):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(acoustic_dim + ling_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, a: torch.Tensor, l: torch.Tensor) -> torch.Tensor:
        return self.layer(torch.cat([a, l], dim=-1))


class CrossAttentionBlock(nn.Module):
    """Residual Multi-Head Cross-Attention + FFN block."""

    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn_out, attn_weights = self.attn(
            q, k, k, key_padding_mask=key_padding_mask, need_weights=True
        )
        q = self.norm1(q + self.drop(attn_out))
        ff_out = self.ff(q)
        q = self.norm2(q + self.drop(ff_out))
        return q, attn_weights


class SingletonInteractionFusion(nn.Module):
    """Existing InteractionFusionModel baseline operating on pooled (B, 1, D) vectors."""

    def __init__(self, acoustic_dim: int = 1024, ling_dim: int = 384, hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.acoustic_proj = nn.Sequential(
            nn.Linear(acoustic_dim, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(dropout)
        )
        self.linguistic_proj = nn.Sequential(
            nn.Linear(ling_dim, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(dropout)
        )
        self.cross_attn_a2l = CrossAttentionBlock(128, heads=4)
        self.cross_attn_l2a = CrossAttentionBlock(128, heads=4)
        self.gate = nn.Sequential(nn.Linear(256, 128), nn.Sigmoid())
        self.classifier = nn.Sequential(
            nn.Linear(128, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, a: torch.Tensor, l: torch.Tensor) -> torch.Tensor:
        a_proj = self.acoustic_proj(a).unsqueeze(1)
        l_proj = self.linguistic_proj(l).unsqueeze(1)
        a_attn, _ = self.cross_attn_a2l(a_proj, l_proj)
        l_attn, _ = self.cross_attn_l2a(l_proj, a_proj)
        concat = torch.cat([a_attn.squeeze(1), l_attn.squeeze(1)], dim=1)
        gate = self.gate(concat)
        fused = gate * concat[:, :128] + (1 - gate) * concat[:, 128:]
        return self.classifier(fused)


class MaskedAttentionPooling(nn.Module):
    """Learned attention pooling over variable-length token sequences."""

    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(
        self, x: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.score(x).squeeze(-1)
        if padding_mask is not None:
            logits = logits.masked_fill(padding_mask, -1e9)
        weights = F.softmax(logits, dim=-1)
        pooled = torch.bmm(weights.unsqueeze(1), x).squeeze(1)
        return pooled, weights


class TemporalDiscourseCrossModalFusion(nn.Module):
    """
    TD-CMA: Prosodic-Discourse Temporal Cross-Modal Attention Fusion.

    Preserves 8 temporal prosodic-spectral acoustic segments (B, 8, 49) and
    contextualized sentence tokens (B, S<=30, 384) + psycholinguistic profile (B, 12),
    with bidirectional cross-modal attention, masked attention pooling,
    modality-reliability gating, and auxiliary unimodal supervision.
    """

    def __init__(
        self,
        prosodic_dim: int = 49,
        ling_dim: int = 384,
        psy_dim: int = 12,
        d_model: int = 48,
        heads: int = 4,
        dropout: float = 0.4,
        use_acoustic_seq: bool = True,
        use_ling_seq: bool = True,
        use_psy: bool = True,
        use_cross_attn: bool = True,
        use_gate: bool = True,
    ):
        super().__init__()
        self.use_acoustic_seq = use_acoustic_seq
        self.use_ling_seq = use_ling_seq
        self.use_psy = use_psy
        self.use_cross_attn = use_cross_attn
        self.use_gate = use_gate

        # 1. Acoustic temporal encoder: (B, 8, 49) -> (B, 8, d_model)
        self.acoustic_proj = nn.Sequential(
            nn.Linear(prosodic_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.acoustic_pos = nn.Parameter(torch.randn(1, 8, d_model) * 0.02)
        a_enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.acoustic_encoder = nn.TransformerEncoder(a_enc, num_layers=1, enable_nested_tensor=False)

        # 2. Linguistic discourse encoder: (B, S, 384) -> (B, S, d_model)
        self.ling_proj = nn.Sequential(
            nn.Linear(ling_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.ling_pos = PositionalEncoding(d_model, max_len=64)
        l_enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True,
        )
        self.ling_encoder = nn.TransformerEncoder(l_enc, num_layers=1, enable_nested_tensor=False)

        # Optional psycholinguistic context token prepended to linguistic sequence
        if self.use_psy:
            self.psy_proj = nn.Sequential(
                nn.Linear(psy_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )

        # 3. Bidirectional cross-modal attention
        if self.use_cross_attn:
            self.cross_a2l = CrossAttentionBlock(d_model, heads=heads, dropout=dropout)
            self.cross_l2a = CrossAttentionBlock(d_model, heads=heads, dropout=dropout)

        # 4. Sequence pooling + auxiliary unimodal heads
        self.pool_a = MaskedAttentionPooling(d_model)
        self.pool_l = MaskedAttentionPooling(d_model)
        self.aux_head_a = nn.Linear(d_model, 1)
        self.aux_head_l = nn.Linear(d_model, 1)

        # 5. Modality-reliability gating
        if self.use_gate:
            self.gate = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.Sigmoid())
            cls_in_dim = d_model
        else:
            cls_in_dim = d_model * 2

        self.classifier = nn.Sequential(
            nn.LayerNorm(cls_in_dim),
            nn.Dropout(dropout),
            nn.Linear(cls_in_dim, 32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        prosodic_seq: torch.Tensor,
        ling_seq: torch.Tensor,
        seq_lens: torch.Tensor,
        psy: torch.Tensor,
        return_aux: bool = False,
        return_attentions: bool = False,
    ):
        # Acoustic sequence
        a_seq = self.acoustic_encoder(self.acoustic_proj(prosodic_seq) + self.acoustic_pos)
        if not self.use_acoustic_seq:
            a_seq = a_seq.mean(dim=1, keepdim=True)

        # Linguistic sequence + mask
        max_s = ling_seq.size(1)
        ling_mask = torch.arange(max_s, device=ling_seq.device).unsqueeze(0) >= seq_lens.unsqueeze(1)
        all_masked = ling_mask.all(dim=1)
        if all_masked.any():
            ling_mask = ling_mask.clone()
            ling_mask[all_masked, 0] = False

        l_seq = self.ling_encoder(self.ling_pos(self.ling_proj(ling_seq)), src_key_padding_mask=ling_mask)

        if not self.use_ling_seq:
            mask_f = (~ling_mask).unsqueeze(-1).float()
            l_seq = ((l_seq * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)).unsqueeze(1)
            ling_mask_attn = torch.zeros((ling_seq.size(0), 1), dtype=torch.bool, device=ling_seq.device)
        else:
            ling_mask_attn = ling_mask

        if self.use_psy:
            psy_tok = self.psy_proj(psy).unsqueeze(1)
            l_seq = torch.cat([psy_tok, l_seq], dim=1)
            psy_mask = torch.zeros((ling_seq.size(0), 1), dtype=torch.bool, device=ling_seq.device)
            ling_mask_attn = torch.cat([psy_mask, ling_mask_attn], dim=1)

        # Bidirectional cross-modal attention
        attn_a2l, attn_l2a = None, None
        if self.use_cross_attn:
            a_ctx, attn_a2l = self.cross_a2l(a_seq, l_seq, key_padding_mask=ling_mask_attn)
            l_ctx, attn_l2a = self.cross_l2a(l_seq, a_seq, key_padding_mask=None)
        else:
            a_ctx, l_ctx = a_seq, l_seq

        z_a, w_a = self.pool_a(a_ctx, padding_mask=None)
        z_l, w_l = self.pool_l(l_ctx, padding_mask=ling_mask_attn)

        if self.use_gate:
            g = self.gate(torch.cat([z_a, z_l], dim=-1))
            fused = g * z_a + (1.0 - g) * z_l
        else:
            fused = torch.cat([z_a, z_l], dim=-1)

        logits = self.classifier(fused)
        if return_aux:
            return logits, self.aux_head_a(z_a), self.aux_head_l(z_l)
        if return_attentions:
            return logits, {"attn_a2l": attn_a2l, "attn_l2a": attn_l2a, "pool_a": w_a, "pool_l": w_l}
        return logits
