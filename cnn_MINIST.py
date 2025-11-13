# cnn_mnist_in_the_wild.py
import os
import time
import json
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
from torch.optim import Adam
from torchvision import datasets, transforms

# -------------------------
# CNN baseline (paper-like)
# Conv1: 256 filters, 9x9, stride=1
# Conv2: 256 filters, 9x9, stride=2
# FC1: 1024
# FC2: 10 logits (CrossEntropy)
# -------------------------

class CNNBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=256, kernel_size=9, stride=1)  # -> 20x20
        self.conv2 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=9, stride=2)  # -> 6x6
        self.fc1 = nn.Linear(256 * 6 * 6, 1024)
        self.fc2 = nn.Linear(1024, 10)

    def forward(self, x: torch.Tensor):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        logits = self.fc2(x)  # (batch, 10)
        return logits


# -------------------------
# Trainer: logs exactly like CapsNet (per-batch JSONL)
# -------------------------
class Trainer:
    def __init__(self, epochs=10, batch_size=128, lr=1e-3, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.epochs = epochs
        self.batch_size = batch_size

        transform = transforms.ToTensor()
        self.train_loader = data.DataLoader(
            datasets.MNIST("./data", train=True, download=True, transform=transform),
            batch_size=batch_size, shuffle=True
        )
        self.val_loader = data.DataLoader(
            datasets.MNIST("./data", train=False, download=True, transform=transform),
            batch_size=batch_size, shuffle=False
        )

        self.model = CNNBaseline().to(self.device)
        self.optimizer = Adam(self.model.parameters(), lr=lr)
        self.criterion = nn.CrossEntropyLoss()  # CNN "in the wild" loss

        # Logging dir exactly like CapsNet convention
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.run_dir = f"./runs/cnn_mnist_{timestamp}"
        os.makedirs(self.run_dir, exist_ok=True)
        self.log_file = os.path.join(self.run_dir, "metrics.jsonl")

    def log(self, entry: dict):
        # ensure JSON serializable (convert numpy / torch types)
        with open(self.log_file, "a") as f:
            f.write(json.dumps(entry) + "\n")

    @staticmethod
    def accuracy_from_logits(logits: torch.Tensor, target: torch.Tensor) -> float:
        pred = logits.argmax(dim=1)
        return (pred == target).float().mean().item()

    def train(self):
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for batch_idx, (data_x, target) in enumerate(self.train_loader):
                t0 = time.time()
                data_x = data_x.to(self.device)
                target = target.to(self.device)

                logits = self.model(data_x)  # (batch, 10)
                loss = self.criterion(logits, target)
                acc = self.accuracy_from_logits(logits, target)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                batch_time = time.time() - t0

                # Log per-batch with same keys as CapsNet; recon_loss is null for CNN
                self.log({
                    "type": "train",
                    "epoch": epoch,
                    "batch": batch_idx,
                    "loss": float(loss.item()),
                    "acc": float(acc),
                    "batch_time": float(batch_time),
                    "recon_loss": None
                })

                if batch_idx % 100 == 0:
                    print(f"[Epoch {epoch}][Batch {batch_idx}/{len(self.train_loader)}] loss={loss.item():.4f} acc={acc:.4f} time={batch_time:.3f}s")

            # after epoch -> validate and log one val entry (same format as CapsNet)
            val_loss, val_acc = self.validate()
            self.log({
                "type": "val",
                "epoch": epoch,
                "loss": float(val_loss),
                "acc": float(val_acc),
                "recon_loss": None
            })

            print(f"Epoch {epoch}/{self.epochs} | Train last-batch loss={loss.item():.4f} acc={acc:.4f} | Val acc={val_acc:.4f} val_loss={val_loss:.4f}")

        # Save final model
        model_path = os.path.join(self.run_dir, f"model_epoch_{self.epochs}.pt")
        torch.save(self.model.state_dict(), model_path)
        print(f"✅ Modelo salvo em: {model_path}")
        print(f"📊 Métricas salvas em: {self.log_file}")

    def validate(self):
        self.model.eval()
        total_loss = 0.0
        total_acc = 0.0
        total_count = 0
        with torch.no_grad():
            for data_x, target in self.val_loader:
                data_x = data_x.to(self.device)
                target = target.to(self.device)

                logits = self.model(data_x)
                loss = self.criterion(logits, target)
                acc = self.accuracy_from_logits(logits, target)

                total_loss += loss.item() * data_x.size(0)
                total_acc += acc * data_x.size(0)
                total_count += data_x.size(0)

        if total_count == 0:
            return 0.0, 0.0
        return total_loss / total_count, total_acc / total_count


def main():
    print(f"CUDA available: {torch.cuda.is_available()}")
    trainer = Trainer(epochs=10, batch_size=128, lr=1e-3)
    trainer.train()


if __name__ == "__main__":
    main()
