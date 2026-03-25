import torch
import torch.nn as nn
import torch.optim as optim

from src.data_loader import get_loaders
from src.model import FourierNet, SimpleLinear, ThreeNonLinear
from src.engine import train_one_epoch, evaluate
from src.config_loader import cfg


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Project running on: {device}")
    train_loader, test_loader = get_loaders()
    model = FourierNet().to(device)

    optimizer = optim.Adam(model.parameters(), lr=cfg.training.learning_rate)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    for epoch in range(cfg.training.epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )

        val_loss, val_acc = evaluate(model, test_loader, criterion, device)

        print(f"Epoch [{epoch+1}/{cfg.training.epochs}]")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "best_spectral_model.pth")
            print("  *** New Best Model Saved ***")
        print("-" * 40)


if __name__ == "__main__":
    main()
