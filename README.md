# Early Dementia Detection: Multimodal Acoustic–Linguistic Fusion

A multimodal speech and language pipeline for early dementia detection, upgraded with **8-segment prosodic-spectral acoustic tokens**, **12-dim psycholinguistic/disfluency markers**, **Temporal-Discourse Cross-Modal Attention (`TD-CMA`)**, and **Calibrated Modality-Wise Log-Odds Fusion** under strict speaker-disjoint evaluation.

---

## Project Overview

1. **Acoustic Branch** (`src/extract_rich_features.py`, `src/acoustic_model.py`, `Acoustic Model/`): Extracts `8`-segment prosodic-spectral features (energy, pause ratio, pause transitions, spectral flux, band-energy ratios, MFCCs + deltas) from log-mel spectrograms (`(259, 8, 49)` and `(259, 98)`), replacing the overfitting 10-epoch `SimpleCNN` (`0.434` AUC -> `0.580` AUC).
2. **Linguistic Branch** (`src/extract_rich_features.py`, `src/linguistic_processing.py`, `Linguistic Model/`, `Transcribe/`): Uses Whisper (`base`) transcripts, `all-MiniLM-L6-v2` sentence sequences (`(259, 30, 384)`), and `12` psycholinguistic/disfluency markers (`(259, 12)`).
3. **Fusion Models** (`src/fusion_models.py`, `src/finalize_results.py`):
   - **TD-CMA**: Masked bidirectional cross-modal attention between `8` acoustic segments and `S <= 30` contextualized sentence tokens + psycholinguistic token, with auxiliary unimodal supervision.
   - **Calibrated Modality-Wise Fusion**: Per-modality L2-regularized log-odds fusion across Prosodic, Psycholinguistic, and MiniLM branches.

See [`PAPER_REPORT.md`](PAPER_REPORT.md) for the full methodology, related-work comparison, ablation study, speaker-leakage diagnostic, and limitations.

---

## Repository Structure

```text
.
├── app.py                          # Fixed Flask inference API (/predict)
├── requirements.txt                # Python dependencies
├── LICENSE                         # MIT License
├── PAPER_REPORT.md                 # Paper-ready methodology, results & limitations
├── src/
│   ├── extract_rich_features.py    # Prosodic-spectral & psycholinguistic extraction
│   ├── acoustic_model.py           # SimpleCNN baseline
│   ├── linguistic_model.py         # PositionalEncoding & TransformerEncoderOnly
│   ├── linguistic_processing.py    # Sentence splitting & MiniLM encoding
│   ├── fusion_models.py            # Baselines & TD-CMA architecture
│   ├── dataset.py                  # Speaker-disjoint data loader & fold-strict scaling
│   ├── evaluate.py                 # 5-fold StratifiedGroupKFold x 3-seed benchmark
│   ├── finalize_results.py         # Calibrated fusion, significance tests & figures
│   └── train_best.py               # Trains & exports TD-CMA inference checkpoint
├── results/
│   ├── benchmark_results.json      # Full numerical results & statistical tests
│   ├── model_comparison.png        # ROC-AUC comparison bar chart
│   └── biomarker_weights.png       # Psycholinguistic biomarker weights
├── checkpoints/                    # Saved TD-CMA weights & scaler stats
├── Acoustic Model/                 # Pretrained SimpleCNN weights & acoustic_vectors.npy
├── Linguistic Model/               # embeddings.npz, transformer_features.npy, weights
├── Fusion Model/                   # Original fusion training scripts
├── Transcribe/                     # Whisper transcription script & transcripts CSV
└── Additional (Core Utilities)/    # Original dataset/manifest utilities
```

---

## Setup & Installation

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### Data Note
Large raw audio (`Dataset/`) and mel-spectrogram (`Mel_spectogram/`) directories are excluded from Git via `.gitignore` (259 aligned samples across 134 speakers: 131 Dementia, 128 No-Dementia). Precomputed features (`results/prosodic_temporal.npy`, `results/prosodic_global.npy`, `results/psycholinguistic.npy`, `Acoustic Model/acoustic_vectors.npy`, `Linguistic Model/embeddings.npz`) and manifests (`Additional (Core Utilities)/train_manifest_CORRECT.csv`) are included so all benchmarks reproduce out of the box.

---

## Reproducing Experiments

```bash
python -u -m src.evaluate
python -m src.finalize_results
```

### Key Speaker-Disjoint Results (5-Fold × 3 Seeds, `n = 15` runs)

| Model | ROC-AUC | PR-AUC | F1 | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| Acoustic-Only (`SimpleCNN` MLP) | 0.434 ± 0.072 | 0.485 ± 0.096 | 0.458 ± 0.120 | 0.444 ± 0.067 |
| Singleton Cross-Attn (Existing) | 0.453 ± 0.086 | 0.502 ± 0.104 | 0.443 ± 0.082 | 0.455 ± 0.052 |
| Early Concat (`FinalClassifier`) | 0.457 ± 0.072 | 0.520 ± 0.099 | 0.504 ± 0.117 | 0.483 ± 0.066 |
| **TD-CMA (Cross-Attn, Ungated)** | **0.561 ± 0.074** | **0.601 ± 0.099** | 0.515 ± 0.098 | 0.526 ± 0.085 |
| Linear (Prosodic 98) | 0.580 ± 0.067 | 0.619 ± 0.077 | 0.535 ± 0.056 | 0.556 ± 0.043 |
| Linear (Psycholinguistic 12) | 0.589 ± 0.096 | 0.612 ± 0.128 | 0.538 ± 0.135 | 0.556 ± 0.081 |
| **Calibrated Modality-Wise Fusion** | **0.603 ± 0.056** | **0.629 ± 0.076** | 0.534 ± 0.081 | **0.559 ± 0.043** |

---

## Running Inference

```bash
python -m src.train_best
python app.py
```

Send a `POST` request with an audio file:
```bash
curl -X POST -F "audio=@path/to/sample.wav" http://localhost:5000/predict
```
