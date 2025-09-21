import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import numpy as np

from torch.utils.data import Dataset
from torch.utils.data import DataLoader

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.data.filter import filter_valid_patients, split_data
from scripts.interpolate.prep import form_training_triplets, prep_training_data

class BrainScanCNN(nn.Module):
    def __init__(self):
        super(BrainScanCNN, self).__init__()

        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels=2, out_channels=8, kernel_size=3, padding=1),
            nn.BatchNorm3d(8),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2),  # -> (8, 96, 112, 8)

            nn.Conv3d(8, 16, kernel_size=3, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2),  # -> (16, 48, 56, 4)

            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2),  # -> (32, 24, 28, 2)
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(32, 16, kernel_size=2, stride=2),  # (16, 48, 56, 4)
            nn.ReLU(),
            nn.ConvTranspose3d(16, 8, kernel_size=2, stride=2),   # (8, 96, 112, 8)
            nn.ReLU(),
            nn.ConvTranspose3d(8, 1, kernel_size=2, stride=2),    # (1, 192, 224, 16)
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

class BrainScanTripletDataset(Dataset):
    def __init__(self, X, y, transform=None):
        self.X = X
        self.y = y
        self.transform = transform

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]

        x = torch.tensor(x, dtype=torch.float32)  # (2, H, W, D)
        y = torch.tensor(y, dtype=torch.float32).unsqueeze(0)  # (1, H, W, D)

        if self.transform:
            x = self.transform(x)
            y = self.transform(y)

        return x, y
    
class EarlyStopping:
    def __init__(self, patience=5, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
    
def main():
    torch.manual_seed(42)
    np.random.seed(42)

    root = "/scratch/smadhan/lumiere/imaging/modified"
    patients = filter_valid_patients(root)
    train, val, test = split_data(patients)

    def train_model():
        train_triplets = form_training_triplets(root, train)
        X, y = prep_training_data(root, train_triplets)

        train_dataset = BrainScanTripletDataset(X, y)
        train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)    

        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        early_stopping = EarlyStopping(patience=5, min_delta=1e-4)
        
        criterion = nn.MSELoss()
        epochs = 30 
        model.train()

        for epoch in range(epochs):
            total_loss = 0.0

            for batch_idx, (inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(device), targets.to(device)

                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)
            print(f"Epoch {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")

            val_triplets = form_training_triplets(root, val)
            X_val, y_val = prep_training_data(root, val_triplets)

            val_dataset = BrainScanTripletDataset(X_val, y_val)
            val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False)

            model.eval()
            val_loss = 0.0

            with torch.no_grad():
                for inputs, targets in val_loader:
                    inputs, targets = inputs.to(device), targets.to(device)
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    val_loss += loss.item()

            avg_val_loss = val_loss / len(val_loader)
            print(f"\nValidation Loss: {avg_val_loss:.4f}")

            model.train()

            early_stopping(avg_val_loss)
            if early_stopping.early_stop:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break

        torch.save(model.state_dict(), "cnn_model.pt")
        print("Model saved as cnn_model.pt")

    model = BrainScanCNN()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_model()

if __name__ == "__main__":
    main()