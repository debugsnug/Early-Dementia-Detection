import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from tqdm import tqdm # For professional progress bars

# --- 1. CONFIGURATION (Edit these paths if needed) ---
ACOUSTIC_VECTORS_PATH = "acoustic_vectors.npy"
LINGUISTIC_VECTORS_PATH = "transformer_features.npy" # This is Person 4's feature file
MANIFEST_PATH = "train_manifest_CORRECT.csv"
OUTPUT_WEIGHTS_PATH = "final_classifier_weights.pth"

# Hyperparameters
LEARNING_RATE = 0.001
BATCH_SIZE = 32
EPOCHS = 100 # Maximum epochs to train for
ACOUSTIC_FEATURE_SIZE = 1024
LINGUISTIC_FEATURE_SIZE = 384
# ---------------------------------------------------

# --- 2. Combined Feature Dataset ---
class CombinedFeatureDataset(Dataset):
    def __init__(self, acoustic_feats, linguistic_feats, labels):
        self.acoustic_feats = acoustic_feats
        self.linguistic_feats = linguistic_feats
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        combined_features = np.concatenate(
            (self.acoustic_feats[idx], self.linguistic_feats[idx]), axis=0
        )
        return (
            torch.from_numpy(combined_features).float(),
            torch.tensor(self.labels[idx]).long()
        )

# --- 3. The Final Classifier Model ---
class FinalClassifier(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 2)
        )
    def forward(self, x):
        return self.layer(x)

# --- 4. Main Training & Evaluation Script ---
if __name__ == '__main__':
    print("--- Starting Final Model Training & Evaluation Pipeline ---")

    # Load data
    acoustic_vectors = np.load(ACOUSTIC_VECTORS_PATH)
    linguistic_vectors = np.load(LINGUISTIC_VECTORS_PATH)
    labels = pd.read_csv(MANIFEST_PATH)['label'].values

    # Create the full dataset
    full_dataset = CombinedFeatureDataset(acoustic_vectors, linguistic_vectors, labels)
    
    # Create robust Train / Validation / Test splits
    indices = list(range(len(full_dataset)))
    train_indices, temp_indices = train_test_split(indices, test_size=0.3, random_state=42, stratify=labels)
    val_indices, test_indices = train_test_split(temp_indices, test_size=0.5, random_state=42, stratify=labels[temp_indices])

    train_set = Subset(full_dataset, train_indices)
    val_set = Subset(full_dataset, val_indices)
    test_set = Subset(full_dataset, test_indices)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
    print(f"Data split: {len(train_set)} Train, {len(val_set)} Validation, {len(test_set)} Test")

    # Initialize model, loss, and optimizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = FinalClassifier(input_size=ACOUSTIC_FEATURE_SIZE + LINGUISTIC_FEATURE_SIZE).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # --- Training Loop with Early Stopping ---
    best_val_accuracy = 0.0
    patience = 15  # How many epochs to wait for improvement
    wait = 0

    print(f"\n--- Training for up to {EPOCHS} epochs (with early stopping) ---")
    for epoch in range(EPOCHS):
        model.train()
        loop = tqdm(train_loader, leave=True)
        for features, targets in loop:
            features, targets = features.to(device), targets.to(device)
            scores = model(features)
            loss = criterion(scores, targets)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loop.set_description(f"Epoch [{epoch+1}/{EPOCHS}]")
            loop.set_postfix(loss=loss.item())
        
        # Validation loop
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for features, targets in val_loader:
                features, targets = features.to(device), targets.to(device)
                scores = model(features)
                _, predicted = torch.max(scores.data, 1)
                total += targets.size(0)
                correct += (predicted == targets).sum().item()
        
        val_accuracy = 100 * correct / total
        print(f"Validation Accuracy: {val_accuracy:.2f}%")

        # Early stopping logic
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(model.state_dict(), OUTPUT_WEIGHTS_PATH)
            print(f"✅ New best model saved to '{OUTPUT_WEIGHTS_PATH}' with accuracy: {best_val_accuracy:.2f}%")
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"⏸️ Early stopping triggered after {patience} epochs with no improvement.")
                break
    
    # --- Final Evaluation on the Test Set ---
    print("\n--- Evaluating Best Model on the Unseen Test Set ---")
    model.load_state_dict(torch.load(OUTPUT_WEIGHTS_PATH))
    model.eval()
    
    all_targets = []
    all_predictions = []
    all_probabilities = []

    with torch.no_grad():
        for features, targets in test_loader:
            features, targets = features.to(device), targets.to(device)
            scores = model(features)
            probabilities = torch.softmax(scores, dim=1)[:, 1] # Probability of class 1 (Dementia)
            _, predicted = torch.max(scores.data, 1)
            
            all_targets.extend(targets.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())

    # Calculate and Print Final Metrics
    accuracy = accuracy_score(all_targets, all_predictions)
    precision = precision_score(all_targets, all_predictions)
    recall = recall_score(all_targets, all_predictions)
    f1 = f1_score(all_targets, all_predictions)
    auc = roc_auc_score(all_targets, all_probabilities)

    print("\n🏆 Final Test Set Performance:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  AUC-ROC:   {auc:.4f}")

    # Generate and Display Confusion Matrix
    print("\n📊 Generating Confusion Matrix...")
    cm = confusion_matrix(all_targets, all_predictions)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Healthy', 'Dementia'])
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix on Test Set")
    plt.show()

    print("\n--- Pipeline Complete ---")

