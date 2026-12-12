import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import nltk

# optional: download punkt if not present
try:
    nltk.data.find('tokenizers/punkt')
except Exception:
    nltk.download('punkt')

from nltk.tokenize import sent_tokenize

# ==== PATHS ====
CSV_PATH = r"/content/transcripts_with_labels.csv"  # update path
OUT_NPZ = r"/content/embeddings.npz"

# ==== MODEL AND CONFIG ====
MODEL_NAME = "all-MiniLM-L6-v2"
MAX_SEQ_LEN = 30    # max sentences per transcript
EMBED_DIM = 384     # all-MiniLM-L6-v2 -> 384

def sentence_split(text):
    try:
        sents = sent_tokenize(text)
        sents = [s.strip() for s in sents if len(s.strip()) > 0]
        if len(sents) == 0:
            sents = [t.strip() for t in text.split('.') if len(t.strip()) > 0]
        return sents
    except Exception:
        return [t.strip() for t in text.split('.') if len(t.strip()) > 0]

def pad_truncate(embs, max_len):
    """embs: (n_sent, dim). Return (max_len, dim)"""
    if len(embs) >= max_len:
        return embs[:max_len]
    else:
        pad_len = max_len - len(embs)
        pad = np.zeros((pad_len, embs.shape[1]), dtype=np.float32)
        return np.vstack([embs, pad])

def main():
    df = pd.read_csv(CSV_PATH)
    # expect columns: filepath, transcript, label
    transcripts = df['transcript'].astype(str).tolist()
    labels = df['label'].astype(str).tolist()
    filepaths = df['filepath'].astype(str).tolist()

    model = SentenceTransformer(MODEL_NAME)
    all_embs, seq_lens, meta = [], [], []

    for fp, txt, lab in tqdm(zip(filepaths, transcripts, labels), total=len(transcripts)):
        sents = sentence_split(txt)
        sents = sents[:MAX_SEQ_LEN]
        if len(sents) == 0:
            embs = np.zeros((MAX_SEQ_LEN, model.get_sentence_embedding_dimension()), dtype=np.float32)
            seq_lens.append(0)
        else:
            sent_embs = model.encode(sents, show_progress_bar=False, convert_to_numpy=True)
            sent_embs = pad_truncate(sent_embs, MAX_SEQ_LEN)
            embs = sent_embs.astype(np.float32)
            seq_lens.append(min(len(sents), MAX_SEQ_LEN))
        all_embs.append(embs)
        meta.append({"filepath": fp, "label": lab})

    # Stack into array: (N, MAX_SEQ_LEN, EMBED_DIM)
    arr = np.stack(all_embs, axis=0)
    labels_array = np.array(labels)
    filepaths_array = np.array(filepaths)
    seq_lens = np.array(seq_lens)

    # === SAVE FILE ===
    np.savez_compressed(OUT_NPZ,
                        embeddings=arr,
                        labels=labels_array,
                        filepaths=filepaths_array,
                        seq_lens=seq_lens)
    
    print(f"\n✅ Saved embeddings to: {OUT_NPZ}")
    print(f"📊 Embeddings shape: {arr.shape}")

    # === AUTO-DOWNLOAD (if running in Colab) ===
    try:
        from google.colab import files
        files.download(OUT_NPZ)
        print("⬇️ File downloaded successfully.")
    except ImportError:
        print("ℹ️ Running outside Colab — file saved locally only.")

if __name__ == "__main__":
    main()
