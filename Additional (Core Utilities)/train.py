import torch
from torch.utils.data import DataLoader
from dataset import SpectrogramDataset # from your dataset.py
from model import SimpleCNN # from your model.py
import torch.nn as nn
import torch.optim as optim

# --- Hyperparameters ---
LEARNING_RATE = 0.001
BATCH_SIZE = 4    # We set this to 4 to prevent memory errors
EPOCHS = 10

# --- Data Loading ---
# Make sure these filenames and paths are correct!
train_dataset = SpectrogramDataset(csv_file='train_manifest_CORRECT.csv', 
                                   spectrogram_dir='mel_spectrograms')
train_loader = DataLoader(dataset=train_dataset, 
                          batch_size=BATCH_SIZE, 
                          shuffle=True)

# --- Model, Loss, Optimizer ---
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

model = SimpleCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

print("--- Starting Standalone Training Test ---")

# --- Training Loop ---
for epoch in range(EPOCHS):
    running_loss = 0.0
    for batch_idx, (data, targets) in enumerate(train_loader):
        # Move data to the correct device
        data = data.to(device)
        targets = targets.to(device)

        # Forward pass
        scores = model(data)
        loss = criterion(scores, targets)
        running_loss += loss.item()

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    # Print the average loss for the epoch
    avg_loss = running_loss / len(train_loader)
    print(f"Epoch {epoch+1}/{EPOCHS}, Loss: {avg_loss:.4f}")

# --- THIS IS THE NEW CODE, ADDED AT THE END ---
# After all loops are finished

print("Standalone training complete! The model works. YES!")

# --- ADD THIS LINE ---
print("Saving trained model weights to 'acoustic_cnn_weights.pth'...")
torch.save(model.state_dict(), "acoustic_cnn_weights.pth")
print("Model saved!")