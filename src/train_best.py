"""Train and export the final TD-CMA checkpoint and scaler statistics for inference."""

import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

from src.dataset import (
    MultimodalDataset,
    apply_fold_scalers,
    fit_fold_scalers,
    load_multimodal_arrays,
)
from src.fusion_models import TemporalDiscourseCrossModalFusion


def main(seed: int = 42, epochs: int = 35, patience: int = 8):
    os.makedirs("checkpoints", exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_multimodal_arrays()

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    tr_idx, va_idx = next(cv.split(data["acoustic"], data["labels"], groups=data["speakers"]))

    stats = fit_fold_scalers(data, tr_idx)
    tr_split = apply_fold_scalers(data, tr_idx, stats)
    va_split = apply_fold_scalers(data, va_idx, stats)

    tr_ds = MultimodalDataset(tr_split)
    va_ds = MultimodalDataset(va_split)
    tr_loader = DataLoader(tr_ds, batch_size=32, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=64, shuffle=False)

    model = TemporalDiscourseCrossModalFusion(use_gate=False).to(device)
    y_tr = data["labels"][tr_idx]
    pos_w = torch.tensor([(len(y_tr) - y_tr.sum()) / max(1, y_tr.sum())], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_auc = -1.0
    best_state = None
    wait = 0

    for _ in range(epochs):
        model.train()
        for _, ls, sl, _, ps, _, psy, y in tr_loader:
            ls, sl, ps, psy, y = ls.to(device), sl.to(device), ps.to(device), psy.to(device), y.to(device).unsqueeze(1)
            optimizer.zero_grad()
            logits, aux_a, aux_l = model(ps, ls, sl, psy, return_aux=True)
            loss = criterion(logits, y) + 0.3 * (criterion(aux_a, y) + criterion(aux_l, y))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        probs, targets = [], []
        with torch.no_grad():
            for _, ls, sl, _, ps, _, psy, y in va_loader:
                logits = model(ps.to(device), ls.to(device), sl.to(device), psy.to(device))
                probs.extend(torch.sigmoid(logits).cpu().numpy().flatten())
                targets.extend(y.numpy())
        val_auc = roc_auc_score(targets, probs)
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    torch.save(best_state, "checkpoints/td_cma_best.pt")
    np.savez("checkpoints/scaler_stats.npz", **stats)
    print(f"Saved checkpoints/td_cma_best.pt (Val ROC-AUC={best_auc:.4f}) and checkpoints/scaler_stats.npz")


if __name__ == "__main__":
    main()
