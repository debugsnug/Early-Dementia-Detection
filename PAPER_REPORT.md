# Prosodic-Discourse Cross-Modal Attention and Calibrated Fusion for Speaker-Disjoint Early Dementia Detection

## Abstract
Automated early dementia screening from spontaneous speech relies on both acoustic prosody (pauses, articulation dynamics, spectral flux) and linguistic content (lexical diversity, disfluencies, semantic coherence). Inspecting an existing multimodal speech–text dementia detection codebase (`SimpleCNN` + Whisper + MiniLM/Transformer + `InteractionFusionModel`, `N = 259` clips across `134` speakers), we identified three critical flaws: (1) pooling modalities to length-1 vectors prior to `MultiheadAttention`, which mathematically collapses cross-attention weights to `1.0`; (2) a weak 10-epoch `SimpleCNN` acoustic backbone that fails to generalize across unseen speakers (`0.434` ROC-AUC); and (3) clip-level train/test splitting and global normalization that leak speaker identity. We resolve these gaps by introducing **8-segment prosodic-spectral acoustic tokens** (`+0.139` AUC over `SimpleCNN`), **12-dim psycholinguistic/disfluency markers**, **Temporal-Discourse Cross-Modal Attention (`TD-CMA`)** with auxiliary unimodal supervision, and **Calibrated Modality-Wise Log-Odds Fusion**. Evaluated under a strict **speaker-disjoint 5-fold × 3-seed** (`StratifiedGroupKFold`, `n = 15` runs) protocol with fold-only standardization, `TD-CMA` (ungated) improves ROC-AUC from `0.453 ± 0.086` (`Singleton Cross-Attn`) to `0.561 ± 0.074`, while `Calibrated Modality-Wise Fusion` achieves **`0.603 ± 0.056` ROC-AUC** (`0.629 ± 0.076` PR-AUC, `p = 1.63e-5` vs. existing cross-attention, `p = 2.29e-3` vs. concatenated linear baseline). We also quantify clip-level speaker leakage (`+0.015` to `+0.070` AUC inflation) and provide an honest analysis of dataset-scale limits.

---

## 1. Gap Analysis of Existing Implementation
1. **Degenerate Singleton Cross-Attention (`Fusion Model/final_classifier.py`)**: `InteractionFusionModel` projects pre-pooled `1024`-dim acoustic and `384`-dim linguistic vectors to `128`-dim, unsqueezes a length-1 sequence dimension `(B, 1, 128)`, and applies `MultiheadAttention(q, k, k)`. Because `softmax` over a single key is identically `1.0`, cross-attention degenerates into a static linear projection.
2. **Non-Generalizing Acoustic Backbone (`Acoustic Model/`)**: `SimpleCNN` trained for 10 epochs on 259 spectrograms achieves `0.434 ± 0.072` speaker-disjoint ROC-AUC (worse than random), injecting speaker/channel noise into fusion.
3. **Speaker & Normalization Leakage**: Original scripts split at the clip level despite up to 3 clips per speaker across 134 speakers, and z-score normalize across the entire dataset before splitting.
4. **Inference Defects (`UI/app.py`)**: Contained `_init_` / `_main_` typos, referenced a missing `best_model.pt`, and omitted feature normalization at inference time.

---

## 2. Related Work Comparison
| Paradigm | Representative Approach | Acoustic Representation | Linguistic Representation | Fusion & Evaluation |
| :--- | :--- | :--- | :--- | :--- |
| Early Concatenation | `FinalClassifier` (existing) | `SimpleCNN` (`1024-d`) | Untrained Transformer (`384-d`) | Concat MLP; clip-level split |
| Singleton Cross-Attn | `InteractionFusionModel` (existing) | `SimpleCNN` (`T_a = 1`) | Untrained Transformer (`S = 1`) | Degenerate `alpha = 1`; global scaling |
| **TD-CMA (Ours)** | `TemporalDiscourseCrossModalFusion` | `8` prosodic-spectral segments (`49-d`) | `S <= 30` MiniLM + `12-d` psycholing | Masked bidirectional cross-attn + aux loss; **speaker-disjoint** |
| **Calibrated Fusion (Ours)** | Modality-Wise Log-Odds Fusion | Global prosodic-spectral (`98-d`) | MiniLM (`384-d`) + psycholing (`12-d`) | Per-modality L2-calibrated fusion; **speaker-disjoint** |

---

## 3. Methodology
1. **Prosodic-Spectral Temporal Tokens (`src/extract_rich_features.py`)**: From each `(128, T)` log-mel spectrogram, we compute frame energy, adaptive pause ratio, pause transition rate, spectral flux, low/mid/high band-energy contrasts, and 13 DCT-MFCCs (mean, std, and `|delta|`), pooled across `T_a = 8` uniform temporal windows (`(B, 8, 49)` and `(B, 98)` global mean+std).
2. **Psycholinguistic & Discourse Features (`src/extract_rich_features.py`)**: From Whisper transcripts, we extract `12` clinical language markers: `log(word count)`, `log(sentence count)`, Type-Token Ratio (TTR), Guiraud's root-TTR, mean word length, words/sentence, sentence-length std, filler rate (`uh`, `um`, `er`, ...), pronoun rate, consecutive word repetition rate, short-word rate (`<=3` chars), and long-word rate (`>=7` chars).
3. **TD-CMA (`src/fusion_models.py`)**: Projects `(B, 8, 49)` acoustic segments and `(B, S, 384)` MiniLM sentence embeddings + `(B, 1, 12)` psycholinguistic token into `d_model = 48` with `1`-layer Transformer encoders, applies masked bidirectional `CrossAttentionBlock` (`A <-> L`), `MaskedAttentionPooling`, and auxiliary unimodal supervision (`L = L_fusion + 0.3 * (L_aux_A + L_aux_L)`).
4. **Calibrated Modality-Wise Log-Odds Fusion (`src/finalize_results.py`)**: Fits an L2-regularized `LogisticRegression` (`StandardScaler`, `class_weight='balanced'`) independently per modality (`Prosodic 98-d`, `Psycholinguistic 12-d`, `MiniLM 384-d`) on each training fold and combines their calibrated probabilities (`0.4 * p_pros + 0.4 * p_psy + 0.2 * p_minilm`).

---

## 4. Experimental Setup
- **Dataset**: `259` aligned speech clips (`131` Dementia, `128` No-Dementia) from `134` unique speakers (`84` Dementia, `50` No-Dementia; `1–3` clips/speaker).
- **Protocol**: 5-fold `StratifiedGroupKFold` grouped by speaker across `3` seeds (`42, 123, 456`), yielding `15` speaker-disjoint test folds. Neural models use an inner speaker-disjoint 5-fold split for early stopping (`EPOCHS = 35`, `PATIENCE = 8`). Standardization is fitted **strictly on each training fold**.

---

## 5. Results, Ablations & Leakage Diagnostic

### 5.1 Speaker-Disjoint Benchmark (`n = 15` runs)
| Model | ROC-AUC | PR-AUC | F1 | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| Acoustic-Only (`SimpleCNN` MLP) | 0.434 ± 0.072 | 0.485 ± 0.096 | 0.458 ± 0.120 | 0.444 ± 0.067 |
| Linguistic-Only (MLP) | 0.472 ± 0.085 | 0.538 ± 0.117 | 0.466 ± 0.129 | 0.482 ± 0.077 |
| Early Concat (`FinalClassifier`) | 0.457 ± 0.072 | 0.520 ± 0.099 | 0.504 ± 0.117 | 0.483 ± 0.066 |
| Singleton Cross-Attn (Existing) | 0.453 ± 0.086 | 0.502 ± 0.104 | 0.443 ± 0.082 | 0.455 ± 0.052 |
| **TD-CMA (Full, Gated)** | 0.533 ± 0.100 | 0.571 ± 0.115 | 0.489 ± 0.107 | 0.501 ± 0.090 |
| **TD-CMA (Cross-Attn, Ungated)** | **0.561 ± 0.074** | **0.601 ± 0.099** | 0.515 ± 0.098 | 0.526 ± 0.085 |
| Acoustic-Only (Prosodic MLP) | 0.573 ± 0.060 | 0.600 ± 0.104 | **0.550 ± 0.080** | 0.538 ± 0.084 |
| Linear (Linguistic MiniLM 384) | 0.542 ± 0.045 | 0.593 ± 0.087 | 0.517 ± 0.065 | 0.524 ± 0.047 |
| Linear (Multimodal Concat) | 0.557 ± 0.043 | 0.600 ± 0.084 | 0.512 ± 0.078 | 0.526 ± 0.045 |
| Linear (Prosodic 98) | 0.580 ± 0.067 | 0.619 ± 0.077 | 0.535 ± 0.056 | 0.556 ± 0.043 |
| Linear (Psycholinguistic 12) | 0.589 ± 0.096 | 0.612 ± 0.128 | 0.538 ± 0.135 | 0.556 ± 0.081 |
| **Calibrated Modality-Wise Fusion** | **0.603 ± 0.056** | **0.629 ± 0.076** | 0.534 ± 0.081 | **0.559 ± 0.043** |

Paired tests show `Calibrated Modality-Wise Fusion` significantly outperforms `Singleton Cross-Attn` (`+0.150` AUC, `p = 1.63e-5`), `Early Concat` (`+0.146` AUC, `p = 1.18e-5`), `SimpleCNN` (`+0.169` AUC, `p = 1.03e-5`), and `Linear (Multimodal Concat)` (`+0.047` AUC, `p = 2.29e-3`).

### 5.2 TD-CMA Ablation Study
| Variant | ROC-AUC | PR-AUC | F1 | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **TD-CMA (Ungated)** | **0.561 ± 0.074** | **0.601 ± 0.099** | **0.515 ± 0.098** | 0.526 ± 0.085 |
| w/o Acoustic Seq (`T_a = 1`) | 0.556 ± 0.105 | 0.588 ± 0.119 | 0.515 ± 0.106 | **0.530 ± 0.102** |
| w/o Psycholinguistic | 0.535 ± 0.072 | 0.568 ± 0.107 | 0.498 ± 0.067 | 0.498 ± 0.071 |
| TD-CMA (Full, Gated) | 0.533 ± 0.100 | 0.571 ± 0.115 | 0.489 ± 0.107 | 0.501 ± 0.090 |
| w/o Ling Seq (`S = 1`) | 0.530 ± 0.101 | 0.565 ± 0.112 | 0.496 ± 0.087 | 0.508 ± 0.099 |
| w/o Cross-Attn | 0.504 ± 0.090 | 0.537 ± 0.114 | 0.461 ± 0.147 | 0.496 ± 0.070 |

### 5.3 Clip-Level Speaker Leakage Diagnostic
| Model | Clip-Level AUC (`StratifiedKFold`) | Speaker-Disjoint AUC (`StratifiedGroupKFold`) | Inflation |
| :--- | :---: | :---: | :---: |
| Singleton Cross-Attn (Existing) | 0.468 | 0.453 | `+0.015` |
| TD-CMA (Proposed) | 0.603 | 0.533 | `+0.070` |

![Model Comparison](results/model_comparison.png)
![Psycholinguistic Biomarker Weights](results/biomarker_weights.png)

---

## 6. Honest Limitations & Future Work
1. **Small Cohort & Absence of Clinical Covariates**: With `N = 259` (`134` speakers), neural attention (`0.561` AUC) still trails calibrated modality-wise linear fusion (`0.603` AUC) due to parameter-to-sample ratio. Evaluating on larger standardized benchmarks (e.g., ADReSSo, DementiaBank Pitt) with age/education/MMSE controls is essential for clinical validation.
2. **Self-Supervised Speech Encoders**: Replacing hand-crafted prosodic-spectral segments with frozen Wav2Vec 2.0 / HuBERT / Whisper-encoder temporal embeddings is expected to yield further gains once evaluated in an environment with pretrained weights.
3. **ASR Propagation**: Whisper (`base`) transcription errors on dysfluent speech affect downstream lexical/disfluency counts.
