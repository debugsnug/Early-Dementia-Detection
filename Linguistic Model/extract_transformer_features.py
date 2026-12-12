import torch
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import os
from dataset_and_dataloader import TextEmbDataset, collate_fn
from models import TransformerEncoderOnly

# ------------------------------
# Paths
# ------------------------------
npz_path = r"/content/embeddings.npz"
output_dir = r"/content"  # change to your directory

# ------------------------------
# Dataset and DataLoader
# ------------------------------
dataset = TextEmbDataset(npz_path)
loader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collate_fn)

# ------------------------------
# Transformer Encoder Model
# ------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
model = TransformerEncoderOnly(embed_dim=384).to(device)
model.eval()

# ------------------------------
# Extract features
# ------------------------------
all_features, all_labels, all_files = [], [], []

with torch.no_grad():
    for embs, seq_lens, labels, filepaths in loader:
        embs, seq_lens = embs.to(device), seq_lens.to(device)
        feats = model(embs, seq_lens)  # (batch_size, 384)
        all_features.append(feats.cpu().numpy())
        all_labels.extend(labels.numpy())
        all_files.extend(filepaths)

all_features = np.vstack(all_features)

# ------------------------------
# Save features and labels
# ------------------------------
np.save(os.path.join(output_dir, "transformer_features.npy"), all_features)
np.save(os.path.join(output_dir, "transformer_labels.npy"), np.array(all_labels))

# Save CSV (optional)
df = pd.DataFrame(all_features)
df["label"] = all_labels
df["filepath"] = all_files
df.to_csv(os.path.join(output_dir, "transformer_features.csv"), index=False)

print("✅ Saved transformer features, labels, and CSV!")
print("Features shape:", all_features.shape)
