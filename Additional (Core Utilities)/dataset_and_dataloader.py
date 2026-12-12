# dataset_and_dataloader.py
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from sklearn.preprocessing import LabelEncoder

class TextEmbDataset(Dataset):
    def __init__(self, npz_path):
        data = np.load(npz_path, allow_pickle=True)
        self.embeddings = data["embeddings"]       # shape (N, S, D)
        self.labels_raw = data["labels"]           # string labels
        self.filepaths = data["filepaths"]
        self.seq_lens = data["seq_lens"]

        # Encode string labels to integers
        self.le = LabelEncoder()
        self.labels = self.le.fit_transform(self.labels_raw)

    def __len__(self):
        return len(self.embeddings)

    def __getitem__(self, idx):
        emb = torch.from_numpy(self.embeddings[idx]).float()
        seq_len = int(self.seq_lens[idx])
        label = int(self.labels[idx])
        filepath = str(self.filepaths[idx])
        return emb, seq_len, label, filepath

def collate_fn(batch):
    embs, seq_lens, labels, filepaths = zip(*batch)
    embs = torch.nn.utils.rnn.pad_sequence(embs, batch_first=True)
    seq_lens = torch.tensor(seq_lens)
    labels = torch.tensor(labels)
    return embs, seq_lens, labels, filepaths
