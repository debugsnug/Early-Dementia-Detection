"""Rigorous speaker-disjoint evaluation, ablation study, and leakage diagnostic."""

import json
import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from scipy.stats import ttest_rel, wilcoxon

from src.dataset import (
    MultimodalDataset,
    apply_fold_scalers,
    fit_fold_scalers,
    load_multimodal_arrays,
)
from src.fusion_models import (
    EarlyConcatMLP,
    SingletonInteractionFusion,
    TemporalDiscourseCrossModalFusion,
    UnimodalMLP,
)


SEEDS = [42, 123, 456]
N_FOLDS = 5
EPOCHS = 35
PATIENCE = 8
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-2
AUX_WEIGHT = 0.3


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(model_name: str):
    if model_name == "Acoustic-Only (SimpleCNN MLP)":
        return UnimodalMLP(1024)
    if model_name == "Acoustic-Only (Prosodic MLP)":
        return UnimodalMLP(98)
    if model_name == "Linguistic-Only (MLP)":
        return UnimodalMLP(384)
    if model_name == "Early Concat (FinalClassifier)":
        return EarlyConcatMLP()
    if model_name == "Singleton Cross-Attn (Existing)":
        return SingletonInteractionFusion()
    if model_name == "TD-CMA (Proposed)":
        return TemporalDiscourseCrossModalFusion()
    if model_name == "Ablation: w/o Acoustic Seq":
        return TemporalDiscourseCrossModalFusion(use_acoustic_seq=False)
    if model_name == "Ablation: w/o Ling Seq":
        return TemporalDiscourseCrossModalFusion(use_ling_seq=False)
    if model_name == "Ablation: w/o Psycholinguistic":
        return TemporalDiscourseCrossModalFusion(use_psy=False)
    if model_name == "Ablation: w/o Cross-Attn":
        return TemporalDiscourseCrossModalFusion(use_cross_attn=False)
    if model_name == "Ablation: w/o Gate":
        return TemporalDiscourseCrossModalFusion(use_gate=False)
    raise ValueError(f"Unknown model: {model_name}")


def is_td_cma(model_name: str) -> bool:
    return model_name.startswith("TD-CMA") or model_name.startswith("Ablation:")


def forward_model(model_name: str, model: nn.Module, batch, device: torch.device, train_aux: bool = False):
    a, ls, sl, lp, ps, pg, psy, _ = batch
    a, ls, sl, lp = a.to(device), ls.to(device), sl.to(device), lp.to(device)
    ps, pg, psy = ps.to(device), pg.to(device), psy.to(device)

    if model_name == "Acoustic-Only (SimpleCNN MLP)":
        return model(a)
    if model_name == "Acoustic-Only (Prosodic MLP)":
        return model(pg)
    if model_name == "Linguistic-Only (MLP)":
        return model(lp)
    if model_name in ("Early Concat (FinalClassifier)", "Singleton Cross-Attn (Existing)"):
        return model(a, lp)
    return model(ps, ls, sl, psy, return_aux=train_aux)


def train_and_eval_fold(model_name: str, data: dict, train_idx, val_idx, test_idx, seed: int, device: torch.device):
    set_seed(seed)
    stats = fit_fold_scalers(data, train_idx)
    tr_split = apply_fold_scalers(data, train_idx, stats)
    va_split = apply_fold_scalers(data, val_idx, stats)
    te_split = apply_fold_scalers(data, test_idx, stats)

    tr_ds = MultimodalDataset(tr_split)
    va_ds = MultimodalDataset(va_split)
    te_ds = MultimodalDataset(te_split)

    tr_loader = DataLoader(tr_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=(len(tr_ds) % BATCH_SIZE == 1))
    va_loader = DataLoader(va_ds, batch_size=64, shuffle=False)
    te_loader = DataLoader(te_ds, batch_size=64, shuffle=False)

    model = build_model(model_name).to(device)
    y_tr = data["labels"][train_idx]
    pos_w = torch.tensor([(len(y_tr) - y_tr.sum()) / max(1, y_tr.sum())], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_auc = -1.0
    best_state = None
    wait = 0
    td_flag = is_td_cma(model_name)

    for _ in range(EPOCHS):
        model.train()
        for batch in tr_loader:
            y = batch[-1].to(device).unsqueeze(1)
            optimizer.zero_grad()
            if td_flag:
                logits, aux_a, aux_l = forward_model(model_name, model, batch, device, train_aux=True)
                loss = criterion(logits, y) + AUX_WEIGHT * (criterion(aux_a, y) + criterion(aux_l, y))
            else:
                logits = forward_model(model_name, model, batch, device, train_aux=False)
                loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        va_probs, va_labels = [], []
        with torch.no_grad():
            for batch in va_loader:
                logits = forward_model(model_name, model, batch, device, train_aux=False)
                va_probs.extend(torch.sigmoid(logits).cpu().numpy().flatten())
                va_labels.extend(batch[-1].numpy())
        try:
            va_auc = roc_auc_score(va_labels, va_probs)
        except ValueError:
            va_auc = 0.5

        if va_auc > best_val_auc:
            best_val_auc = va_auc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    te_probs, te_labels = [], []
    with torch.no_grad():
        for batch in te_loader:
            logits = forward_model(model_name, model, batch, device, train_aux=False)
            te_probs.extend(torch.sigmoid(logits).cpu().numpy().flatten())
            te_labels.extend(batch[-1].numpy())

    te_probs = np.array(te_probs)
    te_labels = np.array(te_labels).astype(int)
    te_preds = (te_probs >= 0.5).astype(int)

    return {
        "roc_auc": float(roc_auc_score(te_labels, te_probs)),
        "pr_auc": float(average_precision_score(te_labels, te_probs)),
        "f1": float(f1_score(te_labels, te_preds, zero_division=0)),
        "acc": float(accuracy_score(te_labels, te_preds)),
        "precision": float(precision_score(te_labels, te_preds, zero_division=0)),
        "recall": float(recall_score(te_labels, te_preds, zero_division=0)),
    }


def run_protocol(model_names: list[str], data: dict, speaker_disjoint: bool, device: torch.device):
    results = {m: [] for m in model_names}
    for seed in SEEDS:
        if speaker_disjoint:
            outer_cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
            splits = list(outer_cv.split(data["acoustic"], data["labels"], groups=data["speakers"]))
        else:
            outer_cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
            splits = list(outer_cv.split(data["acoustic"], data["labels"]))

        for fold_id, (tr_full_idx, te_idx) in enumerate(splits):
            if speaker_disjoint:
                inner_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + fold_id)
                in_tr, in_va = next(
                    inner_cv.split(
                        data["acoustic"][tr_full_idx],
                        data["labels"][tr_full_idx],
                        groups=data["speakers"][tr_full_idx],
                    )
                )
            else:
                inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed + fold_id)
                in_tr, in_va = next(
                    inner_cv.split(data["acoustic"][tr_full_idx], data["labels"][tr_full_idx])
                )
            tr_idx = tr_full_idx[in_tr]
            va_idx = tr_full_idx[in_va]

            for m in model_names:
                metrics = train_and_eval_fold(m, data, tr_idx, va_idx, te_idx, seed + fold_id, device)
                results[m].append(metrics)
            print(f"  [seed={seed} fold={fold_id+1}/{N_FOLDS}] done", flush=True)
    return results


def run_linear_baselines(data: dict) -> dict:
    ling_mean = np.array(
        [data["ling_seq"][i, : max(1, int(data["seq_lens"][i]))].mean(0) for i in range(len(data["labels"]))]
    )
    x_map = {
        "Linear (Prosodic 98)": data["prosodic_global"],
        "Linear (Psycholinguistic 12)": data["psy"],
        "Linear (Linguistic MiniLM 384)": ling_mean,
        "Linear (Multimodal Concat)": np.concatenate([data["prosodic_global"], data["psy"], ling_mean], axis=1),
    }
    out = {}
    for name, X in x_map.items():
        runs = []
        for seed in SEEDS:
            cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
            for tr, te in cv.split(X, data["labels"], data["speakers"]):
                clf = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=0.05, max_iter=1000, class_weight="balanced"),
                )
                clf.fit(X[tr], data["labels"][tr])
                probs = clf.predict_proba(X[te])[:, 1]
                preds = (probs >= 0.5).astype(int)
                runs.append({
                    "roc_auc": float(roc_auc_score(data["labels"][te], probs)),
                    "pr_auc": float(average_precision_score(data["labels"][te], probs)),
                    "f1": float(f1_score(data["labels"][te], preds, zero_division=0)),
                    "acc": float(accuracy_score(data["labels"][te], preds)),
                })
        out[name] = runs
    return out


def summarize_results(results: dict) -> dict:
    summary = {}
    for m, runs in results.items():
        summary[m] = {}
        for k in runs[0].keys():
            vals = np.array([r[k] for r in runs])
            summary[m][k] = {"mean": float(vals.mean()), "std": float(vals.std()), "vals": vals.tolist()}
    return summary


def main():
    os.makedirs("results", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_multimodal_arrays()

    model_names = [
        "Acoustic-Only (SimpleCNN MLP)",
        "Acoustic-Only (Prosodic MLP)",
        "Linguistic-Only (MLP)",
        "Early Concat (FinalClassifier)",
        "Singleton Cross-Attn (Existing)",
        "TD-CMA (Proposed)",
        "Ablation: w/o Acoustic Seq",
        "Ablation: w/o Ling Seq",
        "Ablation: w/o Psycholinguistic",
        "Ablation: w/o Cross-Attn",
        "Ablation: w/o Gate",
    ]

    print("Running Speaker-Disjoint 5-Fold x 3-Seed Evaluation...", flush=True)
    sd_results = run_protocol(model_names, data, speaker_disjoint=True, device=device)
    lin_results = run_linear_baselines(data)
    sd_summary = summarize_results(sd_results)
    lin_summary = summarize_results(lin_results)

    print("\nRunning Clip-Level Leakage Diagnostic (StratifiedKFold)...", flush=True)
    leak_models = ["Singleton Cross-Attn (Existing)", "TD-CMA (Proposed)"]
    clip_results = run_protocol(leak_models, data, speaker_disjoint=False, device=device)
    clip_summary = summarize_results(clip_results)

    td_auc = np.array(sd_summary["TD-CMA (Proposed)"]["roc_auc"]["vals"])
    td_f1 = np.array(sd_summary["TD-CMA (Proposed)"]["f1"]["vals"])
    stat_tests = {}
    compare_pool = {**sd_summary, **lin_summary}
    for base in [
        "Acoustic-Only (SimpleCNN MLP)",
        "Acoustic-Only (Prosodic MLP)",
        "Linguistic-Only (MLP)",
        "Early Concat (FinalClassifier)",
        "Singleton Cross-Attn (Existing)",
        "Linear (Multimodal Concat)",
    ]:
        b_auc = np.array(compare_pool[base]["roc_auc"]["vals"])
        b_f1 = np.array(compare_pool[base]["f1"]["vals"])
        _, p_auc = ttest_rel(td_auc, b_auc)
        _, p_f1 = ttest_rel(td_f1, b_f1)
        try:
            _, w_auc = wilcoxon(td_auc, b_auc)
        except ValueError:
            w_auc = 1.0
        stat_tests[base] = {
            "auc_diff": float((td_auc - b_auc).mean()),
            "auc_ttest_p": float(p_auc),
            "auc_wilcoxon_p": float(w_auc),
            "f1_diff": float((td_f1 - b_f1).mean()),
            "f1_ttest_p": float(p_f1),
        }

    output = {
        "speaker_disjoint": sd_summary,
        "linear_baselines": lin_summary,
        "clip_level_leakage": clip_summary,
        "paired_tests_vs_td_cma": stat_tests,
    }
    with open("results/benchmark_results.json", "w") as f:
        json.dump(output, f, indent=2)

    print("\n=== Speaker-Disjoint Results (5-Fold x 3 Seeds, n=15 runs) ===")
    header = f"{'Model':<34} | {'ROC-AUC':<15} | {'PR-AUC':<15} | {'F1':<15} | {'Acc':<15}"
    print(header)
    print("-" * len(header))
    for m, s in {**sd_summary, **lin_summary}.items():
        print(
            f"{m:<34} | "
            f"{s['roc_auc']['mean']:.3f} +/- {s['roc_auc']['std']:.3f} | "
            f"{s['pr_auc']['mean']:.3f} +/- {s['pr_auc']['std']:.3f} | "
            f"{s['f1']['mean']:.3f} +/- {s['f1']['std']:.3f} | "
            f"{s['acc']['mean']:.3f} +/- {s['acc']['std']:.3f}"
        )

    print("\n=== Paired Statistical Tests (TD-CMA vs Baselines) ===")
    for base, st in stat_tests.items():
        print(
            f"vs {base:<32}: dAUC={st['auc_diff']:+.4f} "
            f"(p={st['auc_ttest_p']:.4e}, wilcoxon={st['auc_wilcoxon_p']:.4e}), "
            f"dF1={st['f1_diff']:+.4f} (p={st['f1_ttest_p']:.4e})"
        )

    print("\n=== Clip-Level Leakage Diagnostic ===")
    for m in leak_models:
        c = clip_summary[m]
        s = sd_summary[m]
        print(
            f"{m:<34}: Clip-Level AUC={c['roc_auc']['mean']:.3f} vs Speaker-Disjoint AUC={s['roc_auc']['mean']:.3f} "
            f"(Inflation: {c['roc_auc']['mean'] - s['roc_auc']['mean']:+.3f})"
        )


if __name__ == "__main__":
    main()
