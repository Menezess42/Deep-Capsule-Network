import os
import time
import json
from datetime import datetime
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as data
from torch.optim import Adam
from torchvision import datasets, transforms
from capsNets import Squash, Router, MarginLoss
# Implementação da CapsNet para MINIST

class MNISTCapsuleNetworkModel(nn.Module):
    '''
    Modelo para classificar MINIST digits
    '''
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(in_channels=1, out_channels=256, kernel_size=9, stride=1) # Primeira camada convolucional 256, 9x9 kernals convolucionais

        self.conv2 = nn.Conv2d(in_channels=256, out_channels=32 * 8, kernel_size=9, stride=2, padding=0)
        self.squash = Squash()
        # A segunda camada (PrimaryCapsule) é uma camada convolucional de cápsulas com 32 canais de cápsulas convolucionais 8D (8 características por cápsula). Ou seja, cada cápsula primária contém 8 unidades convolucionais com um kernel 9x9 e um stride de 2. Para implementar isso, cria-se uma camada convolucional com 32x8 canais e remodela-se e permuta-se a saída para obter as cápsulas com 8 características cada.

        self.digit_capsules = Router(32 * 6 * 6, 10, 8, 16, 3)
        # A camada de roteamento recebe as cápsulas primárias de 32x6x6 e produz 10 cápsulas. Cada uma das cápsulas primárias possui 8 características, enquanto as cápsulas de saída (cápsulas de dígitos) possuem 16 características. O algoritmo de roteamento é executado 3 vezes.

        self.decoder = nn.Sequential(
            nn.Linear(16 * 10, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, 784),
            nn.Sigmoid()
        ) 
        # Este é o decodificador mencionado no artigo. Ele utiliza as saídas das cápsulas de 10 dígitos, cada uma com 16 características, para reduzir a imagem. Em seguida, passa por camadas lineares de tamanho 512 e 1024com ativações ReLU.

    def forward(self, data: torch.Tensor):
        '''
        Os dados são as imagens MINIST, com formato [batch_size, 1, 28, 28]
        '''
        x = F.relu(self.conv1(data)) # Passa pela primeira camada de convolução. A saída desta camada tem o formato [batch_size, 256, 20, 20]

        x = self.conv2(x) # Passa pela segunda camada de convolução. A saída desta camada tem o formato [batc_size, 32*8,6,6]. Observee que esta camada tem um comprimento de passo de 2.

        caps = x.view(x.shape[0], 8, 32 * 6 * 6).permute(0, 2, 1) # Redimensionamento e permutação para obter as cápsulas

        caps = self.squash(caps) # aplica squash as cápsulas

        caps = self.digit_capsules(caps) # Passa elas pelo router para conseguir as digit caps. Tem formato [batch_size, 10, 16]

        with torch.no_grad():
            pred = (caps**2).sum(-1).argmax(-1) # A previsão da rede de cápsulas é a cápsula com o maior comprimento
            
            mask = torch.eye(10, device=data.device)[pred] # Cria uma máscara para ocultar todas as outras cápsulas

            reconstructions = self.decoder((caps * mask[:, :, None]).view(x.shape[0], -1)) # Mascara as cápsulas de dígitos para obeter apenas a cápsula que fez a previsão e passe-a pelo decodificador para obter a reconstrução.

            reconstructions = reconstructions.view(-1, 1, 28, 28)
            return caps, reconstructions, pred
            # Redimensiona a reconstrução para corresponder às dimensões da imagem


# ===================== TRAINING CONFIG =====================

class Trainer:
    def __init__(self, epochs=10, batch_size=128, lr=1e-3, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.epochs = epochs

        # Data
        transform = transforms.ToTensor()
        self.train_loader = data.DataLoader(
            datasets.MNIST("./data", train=True, download=True, transform=transform),
            batch_size=batch_size, shuffle=True
        )
        self.val_loader = data.DataLoader(
            datasets.MNIST("./data", train=False, download=True, transform=transform),
            batch_size=batch_size, shuffle=False
        )

        self.model = MNISTCapsuleNetworkModel().to(self.device)
        self.optimizer = Adam(self.model.parameters(), lr=lr)
        self.margin_loss = MarginLoss(n_labels=10)
        self.recon_loss = nn.MSELoss()

        # Logging
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.run_dir = f"./runs/capsnet_mnist_{timestamp}"
        os.makedirs(self.run_dir, exist_ok=True)
        self.log_file = os.path.join(self.run_dir, "metrics.jsonl")

    def log(self, data: dict):
        with open(self.log_file, "a") as f:
            f.write(json.dumps(data) + "\n")

    @staticmethod
    def accuracy(pred, target):
        return (pred == target).float().mean().item()

    # ---------------- TRAIN & VALIDATE ----------------

    def train(self):
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            train_loss_total, train_acc_total, train_count = 0, 0, 0
            for batch_idx, (data_, target) in enumerate(self.train_loader):
                start_time = time.time()

                data_, target = data_.to(self.device), target.to(self.device)

                caps, recon, pred = self.model(data_)

                loss = self.margin_loss(caps, target) + 0.0005 * self.recon_loss(recon, data_)
                acc = self.accuracy(pred, target)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                train_loss_total += loss.item()*len(data_)
                train_acc_total += acc * len(data_)
                train_count += len(data_)


                batch_time = time.time() - start_time

                self.log({
                    "type": "train",
                    "epoch": epoch,
                    "batch": batch_idx,
                    "loss": loss.item(),
                    "acc": acc,
                    "batch_time": batch_time
                })
                if batch_idx % 100 == 0:
                    print(f"[Epoch {epoch}][Batch {batch_idx}/{len(self.train_loader)}] loss={loss.item():.4f} time={batch_time:.3f}s")


            train_loss = train_loss_total/train_count
            train_acc = train_acc_total/train_count
            val_loss, val_acc = self.validate()
            self.log({
                "type": "val",
                "epoch": epoch,
                "loss": val_loss,
                "acc": val_acc
            })

            print(f"Epoch {epoch}/{self.epochs} | Train {train_acc*100:.2f}% | Test {val_acc*100:.2f}%")
            print(f"\tEpoch {epoch}/{self.epochs} | Last Train Loss={loss.item():.4f} | Last Train Acc={acc:.4f} | Val Loss={val_loss:.4f} | Val Acc={val_acc:.4f}")

        # Save model
        model_path = os.path.join(self.run_dir, f"model_epoch_{self.epochs}.pt")
        torch.save(self.model.state_dict(), model_path)
        print(f"✅ Modelo salvo em: {model_path}")
        print(f"📊 Métricas salvas em: {self.log_file}")

    def validate(self):
        self.model.eval()
        total_loss, total_acc, count = 0, 0, 0
        with torch.no_grad():
            for data_, target in self.val_loader:
                data_, target = data_.to(self.device), target.to(self.device)

                caps, recon, pred = self.model(data_)
                loss = self.margin_loss(caps, target) + 0.0005 * self.recon_loss(recon, data_)
                acc = self.accuracy(pred, target)

                total_loss += loss.item() * len(data_)
                total_acc += acc * len(data_)
                count += len(data_)

        return total_loss / count, total_acc / count


# ===================== RUN =====================

def main():
    print(f"Cuda: {torch.cuda.is_available()}")
    trainer = Trainer()
    trainer.train()

if __name__ == "__main__":
    main()
