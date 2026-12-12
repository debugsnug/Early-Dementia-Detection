"""Dataset utilities with speaker ID extraction and leakage-free fold scaling."""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def load_multimodal_arrays(
    manifest_csv: str = "Additional (Core Utilities)/train_manifest_CORRECT.csv",
    acoustic_npy: str = "Acoustic Model/acoustic_vectors.npy",
    embeddings_npz: str = "Linguistic Model/embeddings.npz",
    transformer_npy: str = "Linguistic Model/transformer_features.npy",
    prosodic_temporal_npy: str = "results/prosodic_temporal.npy",
    prosodic_global_npy: str = "results/prosodic_global.npy",
    psycholinguistic_npy: str = "results/psycholinguistic.npy",
):
    """Load aligned acoustic, prosodic, linguistic, label, and speaker arrays."""
    manifest = pd.read_csv(manifest_csv)
    labels = manifest["label"].values.astype(np.int64)
    speakers = manifest["filename"].apply(lambda p: str(p).split("/")[1]).values

    acoustic = np.load(acoustic_npy).astype(np.float32)
    emb_data = np.load(embeddings_npz, allow_pickle=True)
    ling_seq = emb_data["embeddings"].astype(np.float32)
    seq_lens = emb_data["seq_lens"].astype(np.int64)
    ling_pooled = np.load(transformer_npy).astype(np.float32)

    data = {
        "acoustic": acoustic,
        "ling_seq": ling_seq,
        "seq_lens": seq_lens,
        "ling_pooled": ling_pooled,
        "labels": labels,
        "speakers": speakers,
    }

    if os.path.exists(prosodic_temporal_npy):
        data["prosodic_seq"] = np.load(prosodic_temporal_npy).astype(np.float32)
        data["prosodic_global"] = np.load(prosodic_global_npy).astype(np.float32)
        data["psy"] = np.load(psycholinguistic_npy).astype(np.float32)

    return data


def fit_fold_scalers(data: dict, train_idx):
    """Compute standardization statistics strictly on the training fold."""
    a_tr = data["acoustic"][train_idx]
    lp_tr = data["ling_pooled"][train_idx]
    ls_tr = data["ling_seq"][train_idx]
    sl_tr = data["seq_lens"][train_idx]

    stats = {
        "a_mean": a_tr.mean(axis=0, keepdims=True),
        "a_std": a_tr.std(axis=0, keepdims=True) + 1e-6,
        "lp_mean": lp_tr.mean(axis=0, keepdims=True),
        "lp_std": lp_tr.std(axis=0, keepdims=True) + 1e-6,
    }

    valid_vecs = [ls_tr[i, : max(1, int(sl_tr[i]))] for i in range(len(ls_tr))]
    stacked = np.concatenate(valid_vecs, axis=0)
    stats["ls_mean"] = stacked.mean(axis=0, keepdims=True)
    stats["ls_std"] = stacked.std(axis=0, keepdims=True) + 1e-6

    if "prosodic_seq" in data:
        ps_tr = data["prosodic_seq"][train_idx]  # (N, 8, 49)
        stats["ps_mean"] = ps_tr.mean(axis=(0, 1), keepdims=True)
        stats["ps_std"] = ps_tr.std(axis=(0, 1), keepdims=True) + 1e-6

        pg_tr = data["prosodic_global"][train_idx]
        stats["pg_mean"] = pg_tr.mean(axis=0, keepdims=True)
        stats["pg_std"] = pg_tr.std(axis=0, keepdims=True) + 1e-6

        psy_tr = data["psy"][train_idx]
        stats["psy_mean"] = psy_tr.mean(axis=0, keepdims=True)
        stats["psy_std"] = psy_tr.std(axis=0, keepdims=True) + 1e-6

    return stats


def apply_fold_scalers(data: dict, idx, stats: dict) -> dict:
    """Apply pre-computed training-fold standardization statistics."""
    a_norm = ((data["acoustic"][idx] - stats["a_mean"]) / stats["a_std"]).astype(np.float32)
    lp_norm = ((data["ling_pooled"][idx] - stats["lp_mean"]) / stats["lp_std"]).astype(np.float32)

    ls_raw = data["ling_seq"][idx]
    sl = data["seq_lens"][idx]
    ls_norm = np.zeros_like(ls_raw, dtype=np.float32)
    for i in range(len(ls_raw)):
        slen = int(sl[i])
        if slen > 0:
            ls_norm[i, :slen] = (ls_raw[i, :slen] - stats["ls_mean"]) / stats["ls_std"]

    out = {
        "acoustic": a_norm,
        "ling_seq": ls_norm,
        "seq_lens": sl,
        "ling_pooled": lp_norm,
        "labels": data["labels"][idx],
    }

    if "prosodic_seq" in data:
        out["prosodic_seq"] = ((data["prosodic_seq"][idx] - stats["ps_mean"]) / stats["ps_std"]).astype(np.float32)
        out["prosodic_global"] = ((data["prosodic_global"][idx] - stats["pg_mean"]) / stats["pg_std"]).astype(np.float32)
        out["psy"] = ((data["psy"][idx] - stats["psy_mean"]) / stats["psy_std"]).astype(np.float32)

    return out


class MultimodalDataset(Dataset):
    """PyTorch Dataset returning aligned multimodal tensors."""

    def __init__(self, split_dict: dict):
        self.acoustic = torch.from_numpy(split_dict["acoustic"]).float()
        self.ling_seq = torch.from_numpy(split_dict["ling_seq"]).float()
        self.seq_lens = torch.from_numpy(split_dict["seq_lens"]).long()
        self.ling_pooled = torch.from_numpy(split_dict["ling_pooled"]).float()
        self.labels = torch.from_numpy(split_dict["labels"]).float()
        self.has_rich = "prosodic_seq" in split_dict
        if self.has_rich:
            self.prosodic_seq = torch.from_numpy(split_dict["prosodic_seq"]).float()
            self.prosodic_global = torch.from_numpy(split_dict["prosodic_global"]).float()
            self.psy = torch.from_numpy(split_dict["psy"]).float()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        if self.has_rich:
            return (
                self.acoustic[idx],
                self.ling_seq[idx],
                self.seq_lens[idx],
                self.ling_pooled[idx],
                self.prosodic_seq[idx],
                self.prosodic_global[idx],
                self.psy[idx],
                self.labels[idx],
            )
        return (
            self.acoustic[idx],
            self.ling_seq[idx],
            self.seq_lens[idx],
            self.ling_pooled[idx],
            self.labels[idx],
        )
