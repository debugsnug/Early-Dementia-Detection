import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset

# --- NEW ---
# We must force all spectrograms to be the same size.
# Let's set a target width (time steps).
# 6000 is a good choice (just over the 5944 from your error).
TARGET_WIDTH = 6000

class SpectrogramDataset(Dataset):
    """Custom Dataset for loading spectrograms."""

    def __init__(self, csv_file, spectrogram_dir, transform=None):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
            spectrogram_dir (string): Directory with all the spectrograms.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.labels_df = pd.read_csv(csv_file)
        self.spectrogram_dir = spectrogram_dir
        self.transform = transform

    def __len__(self):
        return len(self.labels_df)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        # Get the file path and label
        # This uses the 'filename' column which now has the relative path
        file_name = f"{self.spectrogram_dir}/{self.labels_df.iloc[idx, 0]}"
        label = self.labels_df.iloc[idx, 1]

        # Load the spectrogram
        spectrogram = np.load(file_name)

        # Add a channel dimension (PyTorch CNNs expect [C, H, W])
        spectrogram = np.expand_dims(spectrogram, axis=0)
        
        # --- NEW PADDING/TRUNCATING LOGIC ---
        
        # Get the current width (time dimension)
        current_width = spectrogram.shape[2]
        
        if current_width > TARGET_WIDTH:
            # If it's too long, truncate it (cut it off at the target width)
            spectrogram = spectrogram[:, :, :TARGET_WIDTH]
            
        elif current_width < TARGET_WIDTH:
            # If it's too short, pad it with zeros (silence)
            # 'pad_width' is a tuple of tuples: ((before, after), (before, after), (before, after))
            # We only want to pad the last dimension (width)
            pad_amount = TARGET_WIDTH - current_width
            # (0, 0) for channel, (0, 0) for height, (0, pad_amount) for width
            pad_width = ((0, 0), (0, 0), (0, pad_amount))
            spectrogram = np.pad(spectrogram, pad_width=pad_width, mode='constant', constant_values=0)
            
        # Now, every spectrogram will have the shape [1, 128, 6000]
        # --- END OF NEW LOGIC ---

        # Convert to torch tensor
        spectrogram = torch.from_numpy(spectrogram).float()
        label = torch.tensor(label).long()

        if self.transform:
            spectrogram = self.transform(spectrogram)

        return spectrogram, label