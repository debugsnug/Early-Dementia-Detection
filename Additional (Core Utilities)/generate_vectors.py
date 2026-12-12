import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from model import SimpleCNN  # Import your model architecture
from dataset import SpectrogramDataset # Import your dataset loader

# --- CONFIGURATION ---
MODEL_WEIGHTS_FILE = "acoustic_cnn_weights.pth"

# This MUST be the manifest for the *ENTIRE* dataset
FULL_MANIFEST_FILE = "train_manifest_CORRECT.csv" 
SPECTROGRAM_DIR = "mel_spectrograms"

# We can use a larger batch size here since we aren't training
BATCH_SIZE = 32
# ---------------------

print("Preparing the vector factory...")

# Set device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# 1. Load the FULL dataset
# IMPORTANT: shuffle=False to keep the vectors in the same order as the CSV
full_dataset = SpectrogramDataset(csv_file=FULL_MANIFEST_FILE, 
                                  spectrogram_dir=SPECTROGRAM_DIR)

loader = DataLoader(dataset=full_dataset, 
                    batch_size=BATCH_SIZE, 
                    shuffle=False) # MUST be False

# 2. Load your model architecture and your saved weights
model = SimpleCNN().to(device)
model.load_state_dict(torch.load(MODEL_WEIGHTS_FILE))
model.eval() # Put model in evaluation mode (disables dropout, etc.)

print("Model loaded. Starting vector generation...")

all_vectors = []

# 3. Process all data and "extract" the vectors
with torch.no_grad(): # We don't need to calculate gradients
    for (data, targets) in loader:
        data = data.to(device)

        # This is where your model makes the vectors
        vectors = model.extract_features(data)

        # Move vectors to CPU and store them
        all_vectors.append(vectors.cpu().numpy())
        print(f"Processed a batch of {len(data)}... (vectors shape: {vectors.shape})")

# 4. Combine all the batches into one giant numpy array
final_vectors = np.concatenate(all_vectors, axis=0)

# 5. Save the "soldiers" to a file
np.save("acoustic_vectors.npy", final_vectors)

print("\n--- VICTORY! ---")
print(f"Successfully saved all vectors to 'acoustic_vectors.npy'")
print(f"Final vectors shape: {final_vectors.shape}")
print(f"This shape should be ({len(full_dataset)}, 1024)")