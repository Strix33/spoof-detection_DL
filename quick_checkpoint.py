import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from dataset import NUAADataset, get_transforms
from model import build_model

def make_quick_checkpoint():
    raw_dir = r"c:\Users\Rudra\Desktop\spoof detection DL\raw"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tf, _ = get_transforms(224)
    train_ds = NUAADataset(raw_dir, 'client_train_raw.txt', 'imposter_train_raw.txt', transform=train_tf)

    # Pick 20 real and 20 fake samples
    indices = list(range(0, 20)) + list(range(1743, 1763))
    sub_ds = Subset(train_ds, indices)
    loader = DataLoader(sub_ds, batch_size=10, shuffle=True)

    model = build_model('resnet50', num_classes=2, pretrained=True, freeze_backbone=False)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)

    print("Fast training 2 epochs on 40 samples...")
    for epoch in range(1, 3):
        model.train()
        for imgs, lbls in loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, lbls)
            loss.backward()
            optimizer.step()
        print(f"Done epoch {epoch}")

    os.makedirs("./checkpoints", exist_ok=True)
    ckpt_path = "./checkpoints/best_resnet50_nuaa.pth"
    torch.save(model.state_dict(), ckpt_path)
    print("Checkpoint saved successfully!")

if __name__ == '__main__':
    make_quick_checkpoint()
