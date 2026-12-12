import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # Conv Layer 1
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Conv Layer 2
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Conv Layer 3
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # --- THIS IS THE NEW PART ---
        # Adaptive pooling layer to shrink the output to a fixed 4x4 size
        # This solves our memory error completely.
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))

        # --- THE FC LAYER IS NOW MUCH SMALLER ---
        # The input is now 64 (from conv3) * 4 * 4 = 1024
        self.fc1 = nn.Linear(64 * 4 * 4, 128) # <-- This is the new, correct size
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, 2) # 2 classes: Healthy and Dementia

    def forward(self, x):
        # Convolutional layers
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        
        # --- NEW POOLING STEP ---
        # x shape is now [batch_size, 64, 16, 750]
        x = self.avgpool(x)
        # x shape is now [batch_size, 64, 4, 4]
        
        # This is the feature vector Person 1 will need
        # It is now a safe, fixed size (1024)
        features = torch.flatten(x, 1) 
        
        # Classifier for your standalone test
        x = F.relu(self.fc1(features))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

    def extract_features(self, x):
        """A special method for Person 1 to get the CNN output before the classifier."""
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        
        # --- APPLY POOLING HERE TOO ---
        x = self.avgpool(x)
        
        features = torch.flatten(x, 1)
        return features
       