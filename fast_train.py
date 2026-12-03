import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from dataset import NUAADataset, get_transforms
from model import build_model, unfreeze_layers

def fast_fine_tune():
    raw_dir = r"c:\Users\Rudra\Desktop\spoof detection DL\raw"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running fast fine-tuning on device: {device}...")

    train_tf, test_tf = get_transforms(224)
    train_ds = NUAADataset(raw_dir, 'client_train_raw.txt', 'imposter_train_raw.txt', transform=train_tf)
    test_ds = NUAADataset(raw_dir, 'client_test_raw.txt', 'imposter_test_raw.txt', transform=test_tf)

    # Use a subset of 800 training images and 400 test images for quick CPU execution
    indices_train = list(range(0, len(train_ds), len(train_ds) // 800))
    indices_test = list(range(0, len(test_ds), len(test_ds) // 400))

    sub_train = Subset(train_ds, indices_train)
    sub_test = Subset(test_ds, indices_test)

    train_loader = DataLoader(sub_train, batch_size=32, shuffle=True)
    test_loader = DataLoader(sub_test, batch_size=32, shuffle=False)

    model = build_model('resnet50', num_classes=2, pretrained=True, freeze_backbone=False)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    for epoch in range(1, 3):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for imgs, lbls in train_loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, lbls)
            loss.backward()
            optimizer.step()

            _, preds = torch.max(outputs, 1)
            running_loss += loss.item() * imgs.size(0)
            correct += torch.sum(preds == lbls).item()
            total += imgs.size(0)

        print(f"Epoch {epoch} | Train Loss: {running_loss/total:.4f} | Train Acc: {correct/total*100:.2f}%")

    os.makedirs("./checkpoints", exist_ok=True)
    ckpt_path = "./checkpoints/best_resnet50_nuaa.pth"
    torch.save(model.state_dict(), ckpt_path)
    print(f"Saved fine-tuned checkpoint to: {ckpt_path}")

if __name__ == '__main__':
    fast_fine_tune()
