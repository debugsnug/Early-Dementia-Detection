# =========================================================
# IMPROVED TRY 7 - Cross-Attentive Residual Fusion (Direct File Path)
# =========================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, roc_auc_score
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
# =========================================================
# 1️⃣ Direct File Paths (edit these)
# =========================================================
# =========================================================
# 1️⃣ Direct File Paths (edit these)
# =========================================================
acoustic_file = "acoustic_vectors.npy"
linguistic_file = "transformer_features.npy" # This is Person 4's vector file
labels_file = "train_manifest_CORRECT.csv"   # The CSV with the labels

# =========================================================
# 2️⃣ Dataset
# =========================================================
class AcousticLinguisticDataset(Dataset):
    def __init__(self, acoustic_path, ling_path, labels_csv, augment=False):
        self.acoustic = np.load(acoustic_path)
        self.linguistic = np.load(ling_path)
        self.labels = pd.read_csv(labels_csv)['label'].values.astype(np.float32)
        self.augment = augment

        # Normalize
        self.acoustic = (self.acoustic - self.acoustic.mean(0)) / (self.acoustic.std(0) + 1e-8)
        self.linguistic = (self.linguistic - self.linguistic.mean(0)) / (self.linguistic.std(0) + 1e-8)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        a = self.acoustic[idx].astype(np.float32)
        l = self.linguistic[idx].astype(np.float32)
        y = np.float32(self.labels[idx])
        if self.augment:
            a += np.random.normal(0, 0.02, a.shape)
            l += np.random.normal(0, 0.01, l.shape)
        return torch.tensor(a), torch.tensor(l), torch.tensor(y)

# =========================================================
# 3️⃣ Data Split
# =========================================================
full_dataset = AcousticLinguisticDataset(acoustic_file, linguistic_file, labels_file, augment=True)
indices = np.arange(len(full_dataset))
train_idx, temp_idx = train_test_split(indices, test_size=0.3, random_state=42, stratify=full_dataset.labels)
val_idx, test_idx = train_test_split(temp_idx, test_size=0.33, random_state=42, stratify=full_dataset.labels[temp_idx])

train_set = Subset(full_dataset, train_idx)
val_set = Subset(full_dataset, val_idx)
test_set = Subset(full_dataset, test_idx)

train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
val_loader = DataLoader(val_set, batch_size=32, shuffle=False)
test_loader = DataLoader(test_set, batch_size=32, shuffle=False)

print(f"Train: {len(train_set)}, Val: {len(val_set)}, Test: {len(test_set)}")

# =========================================================
# 4️⃣ Model Definition (Cross-Attentive Fusion)
# =========================================================
class CrossAttentionBlock(nn.Module):
    def __init__(self, dim, heads=4, dropout=0.2):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim*2), nn.ReLU(), nn.Linear(dim*2, dim))
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, k):
        attn_out, _ = self.attn(q, k, k)
        q = q + self.drop(attn_out)
        q = self.norm1(q)
        ff_out = self.ff(q)
        q = q + self.drop(ff_out)
        return self.norm2(q)

class InteractionFusionModel(nn.Module):
    def __init__(self, acoustic_dim=1024, ling_dim=384, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.acoustic_proj = nn.Sequential(
            nn.Linear(acoustic_dim, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(dropout)
        )
        self.linguistic_proj = nn.Sequential(
            nn.Linear(ling_dim, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(dropout)
        )

        # Cross-attention layers
        self.cross_attn_a2l = CrossAttentionBlock(128, heads=4)
        self.cross_attn_l2a = CrossAttentionBlock(128, heads=4)

        # Gated fusion (residual)
        self.gate = nn.Sequential(nn.Linear(256, 128), nn.Sigmoid())

        self.classifier = nn.Sequential(
            nn.Linear(128, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, a, l):
        a_proj = self.acoustic_proj(a).unsqueeze(1)
        l_proj = self.linguistic_proj(l).unsqueeze(1)

        a_attn = self.cross_attn_a2l(a_proj, l_proj)
        l_attn = self.cross_attn_l2a(l_proj, a_proj)

        concat = torch.cat([a_attn.squeeze(1), l_attn.squeeze(1)], dim=1)
        gate = self.gate(concat)
        fused = gate * concat[:, :128] + (1 - gate) * concat[:, 128:]

        out = torch.sigmoid(self.classifier(fused))
        return out

# =========================================================
# 5️⃣ Training Setup
# =========================================================
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print("Using device:", device)
model = InteractionFusionModel().to(device)

labels_df = pd.read_csv(labels_file)
pos_weight = torch.tensor([(len(labels_df) - labels_df['label'].sum()) / labels_df['label'].sum()]).to(device)
criterion = nn.BCELoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=1e-3,
                                                steps_per_epoch=len(train_loader),
                                                epochs=100)

# =========================================================
# 6️⃣ Training Loop (Early Stopping)
# =========================================================
best_val_auc, patience, wait = 0, 15, 0

for epoch in range(100):
    model.train()
    total_loss = 0
    for a, l, y in train_loader:
        a, l, y = a.to(device), l.to(device), y.to(device).unsqueeze(1)
        optimizer.zero_grad()
        preds = model(a, l)
        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item() * a.size(0)
    avg_loss = total_loss / len(train_set)

    # Validation
    if (epoch + 1) % 5 == 0:
        model.eval()
        val_preds, val_labels = [], []
        with torch.no_grad():
            for a, l, y in val_loader:
                a, l = a.to(device), l.to(device)
                out = model(a, l).cpu().numpy()
                val_preds.extend(out.flatten())
                val_labels.extend(y.numpy())

        val_labels = np.array(val_labels)
        val_labels = (val_labels > 0.5).astype(int)
        try:
            val_auc = roc_auc_score(val_labels, val_preds)
        except ValueError:
            val_auc = 0.5

        print(f"Epoch [{epoch+1}/100] | Loss: {avg_loss:.4f} | Val AUC: {val_auc:.4f}")

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), "best_model.pt")
            wait = 0
        else:
            wait += 1
        if wait >= patience:
            print("⏸️ Early stopping triggered.")
            break

# =========================================================
# 7️⃣ Final Test Evaluation
# =========================================================
model.load_state_dict(torch.load("best_model.pt"))
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for a, l, y in test_loader:
        a, l = a.to(device), l.to(device)
        out = model(a, l).cpu().numpy()
        all_preds.extend(out.flatten())
        all_labels.extend(y.numpy())

all_labels = np.array(all_labels)
binary_preds = (np.array(all_preds) >= 0.5).astype(int)

acc = accuracy_score(all_labels, binary_preds)
f1 = f1_score(all_labels, binary_preds)
rec = recall_score(all_labels, binary_preds)
prec = precision_score(all_labels, binary_preds)
auc = roc_auc_score((all_labels > 0.5).astype(int), all_preds)

print("\n✅ Final Test Set Metrics:")
print(f"Accuracy:  {acc:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"Precision: {prec:.4f}")
print(f"AUC:       {auc:.4f}")


cm = confusion_matrix(all_labels, binary_preds)

# Change the colormap (e.g., 'Reds', 'Greens', 'Blues', 'viridis', 'plasma', etc.)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap='viridis') # Changed colormap to 'viridis'
plt.title('Confusion Matrix')
plt.show()

print("\n✅ Confusion Matrix generated.")
