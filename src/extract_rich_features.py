"""Extract temporal prosodic-spectral segment features (from Mel_spectogram) and psycholinguistic markers."""

import os
import re
import numpy as np
import pandas as pd
from scipy.fft import dct


N_SEGMENTS = 8
FILLERS = {"uh", "um", "er", "ah", "erm", "hmm", "like", "well"}
PRONOUNS = {
    "i", "me", "my", "mine", "we", "us", "our", "you", "your",
    "he", "him", "his", "she", "her", "they", "them", "their", "it", "its",
}


def resolve_mel_path(manifest_filename: str) -> str:
    parts = manifest_filename.split("/")
    cls_dir = "Dementia" if parts[0] == "DEMENTIA DS" else "No-Dementia"
    return os.path.join("Mel_spectogram", cls_dir, parts[1], parts[2])


def extract_mel_segments(mel_db: np.ndarray, n_segments: int = N_SEGMENTS) -> np.ndarray:
    """Extract 40-dim prosodic, pause, spectral-flux, band-energy, and MFCC features per temporal segment."""
    # mel_db shape: (128, T)
    if mel_db.shape[1] < n_segments * 2:
        mel_db = np.pad(mel_db, ((0, 0), (0, n_segments * 2 - mel_db.shape[1])), mode="edge")

    # Frame energy (mean dB across mel bands)
    frame_energy = mel_db.mean(axis=0)
    # Adaptive silence threshold: 12 dB below 75th percentile of frame energy
    sil_thr = np.percentile(frame_energy, 75) - 12.0
    is_pause = (frame_energy < sil_thr).astype(np.float32)

    # Spectral flux (frame-to-frame L2 norm of mel difference)
    diff = np.diff(mel_db, axis=1, prepend=mel_db[:, :1])
    flux = np.sqrt(np.mean(diff ** 2, axis=0))

    # Band energy ratios (low: 0-24, mid: 24-72, high: 72-128)
    low_e = mel_db[:24].mean(axis=0)
    mid_e = mel_db[24:72].mean(axis=0)
    high_e = mel_db[72:].mean(axis=0)

    # MFCCs via Type-II DCT along mel axis (keep 13 coefficients)
    mfcc = dct(mel_db, type=2, axis=0, norm="ortho")[:13]
    d_mfcc = np.diff(mfcc, axis=1, prepend=mfcc[:, :1])

    n_frames = mel_db.shape[1]
    edges = np.linspace(0, n_frames, n_segments + 1, dtype=int)
    segs = []
    for s in range(n_segments):
        a, b = edges[s], max(edges[s] + 1, edges[s + 1])
        fe_s = frame_energy[a:b]
        p_s = is_pause[a:b]
        fl_s = flux[a:b]
        lo_s, mi_s, hi_s = low_e[a:b], mid_e[a:b], high_e[a:b]
        m_s = mfcc[:, a:b]
        dm_s = d_mfcc[:, a:b]

        # Pause transition rate (number of speech<->pause transitions per frame)
        p_trans = float(np.mean(np.abs(np.diff(p_s)))) if len(p_s) > 1 else 0.0

        vec = np.concatenate([
            [
                float(np.mean(fe_s)),
                float(np.std(fe_s)),
                float(np.percentile(fe_s, 90) - np.percentile(fe_s, 10)),
                float(np.mean(p_s)),
                p_trans,
                float(np.mean(fl_s)),
                float(np.std(fl_s)),
                float(np.mean(lo_s - mi_s)),
                float(np.mean(mi_s - hi_s)),
                float(np.std(lo_s)),
            ],
            np.mean(m_s, axis=1),              # 13
            np.std(m_s, axis=1),               # 13
            np.mean(np.abs(dm_s), axis=1),     # 13
        ]).astype(np.float32)
        segs.append(np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0))

    return np.stack(segs, axis=0)  # (8, 49)


def extract_psycholinguistic(text: str) -> np.ndarray:
    """Extract 12-dim lexical diversity, disfluency, repetition, and syntactic complexity features."""
    text_clean = str(text).strip()
    words = re.findall(r"[a-zA-Z']+", text_clean.lower())
    n_words = len(words)
    sents = [s.strip() for s in re.split(r"[.!?]+", text_clean) if s.strip()]
    n_sents = max(1, len(sents))

    if n_words == 0:
        return np.zeros(12, dtype=np.float32)

    unique_words = len(set(words))
    ttr = unique_words / n_words
    guiraud = unique_words / np.sqrt(n_words)
    mean_word_len = float(np.mean([len(w) for w in words]))
    words_per_sent = n_words / n_sents
    sent_lens = [len(re.findall(r"[a-zA-Z']+", s)) for s in sents]
    sent_len_std = float(np.std(sent_lens)) if len(sent_lens) > 1 else 0.0

    filler_rate = sum(1 for w in words if w in FILLERS) / n_words
    pronoun_rate = sum(1 for w in words if w in PRONOUNS) / n_words
    rep_rate = sum(1 for i in range(1, n_words) if words[i] == words[i - 1]) / max(1, n_words - 1)
    short_word_rate = sum(1 for w in words if len(w) <= 3) / n_words
    long_word_rate = sum(1 for w in words if len(w) >= 7) / n_words

    return np.array([
        np.log1p(n_words),
        np.log1p(n_sents),
        ttr,
        guiraud,
        mean_word_len,
        words_per_sent,
        sent_len_std,
        filler_rate,
        pronoun_rate,
        rep_rate,
        short_word_rate,
        long_word_rate,
    ], dtype=np.float32)


def main():
    os.makedirs("results", exist_ok=True)
    manifest = pd.read_csv("Additional (Core Utilities)/train_manifest_CORRECT.csv")
    transcripts = pd.read_csv("Transcribe/transcripts_with_labels.csv")

    temporal_feats, global_feats, psy_feats = [], [], []
    n = len(manifest)
    for idx in range(n):
        mel_path = resolve_mel_path(manifest.iloc[idx]["filename"])
        mel_db = np.load(mel_path)
        seg_arr = extract_mel_segments(mel_db, N_SEGMENTS)
        temporal_feats.append(seg_arr)
        global_feats.append(np.concatenate([seg_arr.mean(axis=0), seg_arr.std(axis=0)]))
        psy_feats.append(extract_psycholinguistic(transcripts.iloc[idx]["transcript"]))

    temporal_arr = np.stack(temporal_feats, axis=0).astype(np.float32)
    global_arr = np.stack(global_feats, axis=0).astype(np.float32)
    psy_arr = np.stack(psy_feats, axis=0).astype(np.float32)

    np.save("results/prosodic_temporal.npy", temporal_arr)
    np.save("results/prosodic_global.npy", global_arr)
    np.save("results/psycholinguistic.npy", psy_arr)
    print("Saved:", temporal_arr.shape, global_arr.shape, psy_arr.shape)


if __name__ == "__main__":
    main()
