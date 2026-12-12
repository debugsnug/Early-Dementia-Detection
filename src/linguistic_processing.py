"""Text preprocessing and sentence-embedding tensor conversion for inference."""

import numpy as np
import torch

MODEL_NAME = "all-MiniLM-L6-v2"
MAX_SEQ_LEN = 30
EMBED_DIM = 384

_sentence_model = None


def _get_sentence_model():
    global _sentence_model
    if _sentence_model is None:
        from sentence_transformers import SentenceTransformer

        _sentence_model = SentenceTransformer(MODEL_NAME)
    return _sentence_model


def sentence_split(text: str) -> list[str]:
    """Split transcript text into non-empty sentences."""
    try:
        import nltk

        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            nltk.download("punkt", quiet=True)
        from nltk.tokenize import sent_tokenize

        sents = [s.strip() for s in sent_tokenize(text) if s.strip()]
        if sents:
            return sents
    except Exception:
        pass
    return [t.strip() for t in text.split(".") if t.strip()]


def pad_truncate_embeddings(embs: np.ndarray, max_len: int = MAX_SEQ_LEN) -> np.ndarray:
    """Pad or truncate (N_sent, D) sentence embeddings to (max_len, D)."""
    if len(embs) >= max_len:
        return embs[:max_len]
    pad_len = max_len - len(embs)
    padding = np.zeros((pad_len, EMBED_DIM), dtype=np.float32)
    return np.vstack([embs, padding])


def text_to_tensor(raw_text: str, device: str | torch.device):
    """Convert raw transcript string to (1, MAX_SEQ_LEN, EMBED_DIM) tensor and seq_lens."""
    sentences = sentence_split(raw_text)
    if not sentences:
        empty = np.zeros((1, MAX_SEQ_LEN, EMBED_DIM), dtype=np.float32)
        return torch.from_numpy(empty).to(device), torch.tensor([0], device=device)

    actual_seq_len = min(len(sentences), MAX_SEQ_LEN)
    model = _get_sentence_model()
    sent_embs = model.encode(sentences[:MAX_SEQ_LEN], show_progress_bar=False, convert_to_numpy=True)
    padded = pad_truncate_embeddings(sent_embs, MAX_SEQ_LEN).astype(np.float32)
    tensor = torch.from_numpy(padded).unsqueeze(0).to(device)
    seq_lens = torch.tensor([actual_seq_len], device=device)
    return tensor, seq_lens
