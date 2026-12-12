import torch
import numpy as np
from sentence_transformers import SentenceTransformer
import nltk

# This is a one-time download for the sentence tokenizer.
# It checks if 'punkt' is available and downloads it if not.
try:
    nltk.data.find('tokenizers/punkt')
except nltk.downloader.DownloadError:
    print("Downloading 'punkt' for sentence tokenization...")
    nltk.download('punkt')

from nltk.tokenize import sent_tokenize

# --- CONFIGURATION (Extracted from Person 4's files) ---
MODEL_NAME = "all-MiniLM-L6-v2"
MAX_SEQ_LEN = 30    # Max sentences per transcript
EMBED_DIM = 384     # Embedding dimension for this specific model

# --- LOAD THE SENTENCE TRANSFORMER MODEL ---
# This model is loaded once as a global variable when the app starts
# to avoid reloading it on every API call, which would be very slow.
print("Loading sentence transformer model (this may take a moment)...")
sentence_model = SentenceTransformer(MODEL_NAME)
print("✅ Sentence transformer model loaded.")


def sentence_split(text):
    """Splits text into a clean list of sentences."""
    try:
        sents = sent_tokenize(text)
        # Clean up sentences: remove extra whitespace and empty strings
        sents = [s.strip() for s in sents if len(s.strip()) > 0]
        if len(sents) == 0:
            # A fallback for text that might not have proper punctuation
            sents = [t.strip() for t in text.split('.') if len(t.strip()) > 0]
        return sents
    except Exception:
        # A more robust fallback if tokenization fails
        return [t.strip() for t in text.split('.') if len(t.strip()) > 0]

def pad_truncate_embeddings(embs, max_len):
    """Pads or truncates a list of sentence embeddings to a fixed length."""
    if len(embs) >= max_len:
        # If too long, cut it down
        return embs[:max_len]
    else:
        # If too short, add zero-padding at the end
        pad_len = max_len - len(embs)
        padding = np.zeros((pad_len, EMBED_DIM), dtype=np.float32)
        return np.vstack([embs, padding])

def text_to_tensor(raw_text, device):
    """
    This is the main function that converts a raw text string into a tensor
    that is ready to be fed into Person 4's Transformer model.
    """
    # 1. Split text into sentences
    sentences = sentence_split(raw_text)
    
    # Handle the case of an empty or silent audio transcript
    if not sentences:
        empty_embeddings = np.zeros((1, MAX_SEQ_LEN, EMBED_DIM), dtype=np.float32)
        # The model expects sequence lengths, so we return 0 for an empty input
        seq_lens = torch.tensor([0], device=device)
        return torch.from_numpy(empty_embeddings).to(device), seq_lens
        
    # Keep track of the actual number of sentences before padding
    actual_seq_len = len(sentences)

    # 2. Encode sentences into numerical embeddings
    sentence_embeddings = sentence_model.encode(
        sentences, 
        show_progress_bar=False, 
        convert_to_numpy=True
    )
    
    # 3. Pad or truncate the list of embeddings to ensure a fixed size
    padded_embeddings = pad_truncate_embeddings(sentence_embeddings, MAX_SEQ_LEN)
    
    # 4. Convert to a PyTorch tensor
    tensor = torch.from_numpy(padded_embeddings).float()
    
    # 5. Add a "batch" dimension to match the model's expected input shape [1, 30, 384]
    tensor = tensor.unsqueeze(0) 

    # The model also needs the original sequence length for its attention mask
    seq_lens = torch.tensor([min(actual_seq_len, MAX_SEQ_LEN)], device=device)
    
    return tensor.to(device), seq_lens

