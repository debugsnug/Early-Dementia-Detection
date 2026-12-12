"""Finalize benchmark JSON with Calibrated Modality-Wise Fusion and generate publication figures."""

import json
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_rel, wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.dataset import load_multimodal_arrays


def main():
    d = load_multimodal_arrays()
    ling_mean = np.array(
        [d["ling_seq"][i, : max(1, int(d["seq_lens"][i]))].mean(0) for i in range(len(d["labels"]))]
    )
    mods = {
        "prosodic": (d["prosodic_global"], 0.05, 0.4),
        "psy": (d["psy"], 0.1, 0.4),
        "minilm": (ling_mean, 0.05, 0.2),
    }

    runs = []
    psy_coefs = []
    for seed in [42, 123, 456]:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, te in cv.split(d["acoustic"], d["labels"], d["speakers"]):
            p_fused = np.zeros(len(te), dtype=np.float64)
            for k, (X, c, w) in mods.items():
                clf = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=c, max_iter=1000, class_weight="balanced"),
                )
                clf.fit(X[tr], d["labels"][tr])
                p_fused += w * clf.predict_proba(X[te])[:, 1]
                if k == "psy":
                    psy_coefs.append(clf.named_steps["logisticregression"].coef_[0])

            preds = (p_fused >= 0.5).astype(int)
            runs.append({
                "roc_auc": float(roc_auc_score(d["labels"][te], p_fused)),
                "pr_auc": float(average_precision_score(d["labels"][te], p_fused)),
                "f1": float(f1_score(d["labels"][te], preds, zero_division=0)),
                "acc": float(accuracy_score(d["labels"][te], preds)),
            })

    summary = {
        k: {
            "mean": float(np.mean([r[k] for r in runs])),
            "std": float(np.std([r[k] for r in runs])),
            "vals": [r[k] for r in runs],
        }
        for k in runs[0]
    }

    with open("results/benchmark_results.json") as f:
        res = json.load(f)

    res["calibrated_late_fusion"] = summary
    cal_auc = np.array(summary["roc_auc"]["vals"])
    sd = res["speaker_disjoint"]
    lin = res["linear_baselines"]
    pool = {**sd, **lin}
    cal_tests = {}
    for base in [
        "Acoustic-Only (SimpleCNN MLP)",
        "Early Concat (FinalClassifier)",
        "Singleton Cross-Attn (Existing)",
        "Linear (Multimodal Concat)",
    ]:
        b_auc = np.array(pool[base]["roc_auc"]["vals"])
        _, p_t = ttest_rel(cal_auc, b_auc)
        try:
            _, p_w = wilcoxon(cal_auc, b_auc)
        except ValueError:
            p_w = 1.0
        cal_tests[base] = {
            "auc_diff": float((cal_auc - b_auc).mean()),
            "auc_ttest_p": float(p_t),
            "auc_wilcoxon_p": float(p_w),
        }
    res["paired_tests_vs_calibrated_fusion"] = cal_tests

    with open("results/benchmark_results.json", "w") as f:
        json.dump(res, f, indent=2)

    print("Calibrated Modality-Wise Fusion:")
    print(f"  ROC-AUC: {summary['roc_auc']['mean']:.3f} +/- {summary['roc_auc']['std']:.3f}")
    print(f"  PR-AUC : {summary['pr_auc']['mean']:.3f} +/- {summary['pr_auc']['std']:.3f}")
    print(f"  F1     : {summary['f1']['mean']:.3f} +/- {summary['f1']['std']:.3f}")
    print(f"  Acc    : {summary['acc']['mean']:.3f} +/- {summary['acc']['std']:.3f}")
    for b, t in cal_tests.items():
        print(f"  vs {b:<32}: dAUC={t['auc_diff']:+.4f} (p={t['auc_ttest_p']:.4e}, wilcoxon={t['auc_wilcoxon_p']:.4e})")

    # Figure 1: Model comparison bar chart
    entries = [
        ("Acoustic-Only (SimpleCNN)", sd["Acoustic-Only (SimpleCNN MLP)"]["roc_auc"], "#9e9e9e"),
        ("Singleton Cross-Attn (Existing)", sd["Singleton Cross-Attn (Existing)"]["roc_auc"], "#9e9e9e"),
        ("Early Concat (Existing)", sd["Early Concat (FinalClassifier)"]["roc_auc"], "#9e9e9e"),
        ("Linguistic-Only (MLP)", sd["Linguistic-Only (MLP)"]["roc_auc"], "#9e9e9e"),
        ("TD-CMA w/o Cross-Attn", sd["Ablation: w/o Cross-Attn"]["roc_auc"], "#aec7e8"),
        ("TD-CMA (Full, Gated)", sd["TD-CMA (Proposed)"]["roc_auc"], "#6baed6"),
        ("TD-CMA (Cross-Attn, Ungated)", sd["Ablation: w/o Gate"]["roc_auc"], "#2171b5"),
        ("Acoustic-Only (Prosodic MLP)", sd["Acoustic-Only (Prosodic MLP)"]["roc_auc"], "#74c476"),
        ("Linear (Multimodal Concat)", lin["Linear (Multimodal Concat)"]["roc_auc"], "#fd8d3c"),
        ("Linear (Prosodic 98)", lin["Linear (Prosodic 98)"]["roc_auc"], "#fd8d3c"),
        ("Linear (Psycholinguistic 12)", lin["Linear (Psycholinguistic 12)"]["roc_auc"], "#fd8d3c"),
        ("Calibrated Modality-Wise Fusion", summary["roc_auc"], "#08519c"),
    ]
    labels = [e[0] for e in entries]
    means = [e[1]["mean"] for e in entries]
    stds = [e[1]["std"] for e in entries]
    colors = [e[2] for e in entries]

    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, means, xerr=stds, color=colors, capsize=3, edgecolor="black", linewidth=0.6)
    ax.axvline(0.5, color="red", linestyle="--", linewidth=1, label="Random Chance (0.50)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Speaker-Disjoint ROC-AUC (5-Fold x 3 Seeds, n=15)")
    ax.set_title("Speaker-Disjoint Early Dementia Detection Benchmark")
    ax.set_xlim(0.28, 0.74)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("results/model_comparison.png", dpi=220)
    plt.close()

    # Figure 2: Psycholinguistic biomarker weights across 15 folds
    psy_names = [
        "log(Word Count)", "log(Sent Count)", "Type-Token Ratio", "Guiraud Index",
        "Mean Word Len", "Words / Sent", "Sent Len Std", "Filler Rate",
        "Pronoun Rate", "Word Rep Rate", "Short Word Rate", "Long Word Rate",
    ]
    coef_mat = np.stack(psy_coefs, axis=0)
    c_mean = coef_mat.mean(axis=0)
    c_std = coef_mat.std(axis=0)
    order = np.argsort(np.abs(c_mean))[::-1]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    y_p = np.arange(len(psy_names))
    bar_cols = ["#d62728" if c_mean[i] > 0 else "#1f77b4" for i in order]
    ax.barh(y_p, c_mean[order], xerr=c_std[order], color=bar_cols, capsize=3, edgecolor="black", linewidth=0.5)
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_yticks(y_p)
    ax.set_yticklabels([psy_names[i] for i in order])
    ax.invert_yaxis()
    ax.set_xlabel("Standardized Logistic Coefficient (+ Dementia, - Healthy)")
    ax.set_title("Psycholinguistic Biomarker Weights Across 15 Speaker-Disjoint Folds")
    plt.tight_layout()
    plt.savefig("results/biomarker_weights.png", dpi=220)
    plt.close()
    print("Saved results/model_comparison.png and results/biomarker_weights.png")


if __name__ == "__main__":
    main()
