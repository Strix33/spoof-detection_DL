import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

class NUAADataset(Dataset):
    """
    Dataset class for NUAA Imposterdb Face Anti-Spoofing Dataset.
    Labels:
        0 -> Client / Real Face
        1 -> Imposter / Spoof Face
    """
    def __init__(self, raw_dir, client_txt, imposter_txt, transform=None):
        self.raw_dir = raw_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []

        # Load Client (Real = 0)
        client_file = os.path.join(raw_dir, client_txt)
        if os.path.exists(client_file):
            with open(client_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    # Extract relative path after raw/
                    if 'raw/' in line:
                        rel_path = line.split('raw/')[-1]
                    else:
                        rel_path = line
                    full_path = os.path.normpath(os.path.join(raw_dir, rel_path))
                    if os.path.exists(full_path):
                        self.image_paths.append(full_path)
                        self.labels.append(0)

        # Load Imposter (Spoof = 1)
        imposter_file = os.path.join(raw_dir, imposter_txt)
        if os.path.exists(imposter_file):
            with open(imposter_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if 'raw/' in line:
                        rel_path = line.split('raw/')[-1]
                    else:
                        rel_path = line
                    full_path = os.path.normpath(os.path.join(raw_dir, rel_path))
                    if os.path.exists(full_path):
                        self.image_paths.append(full_path)
                        self.labels.append(1)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
            
        return image, label

def get_transforms(img_size=224):
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    val_test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return train_transform, val_test_transform

def create_dataloaders(raw_dir, batch_size=32, num_workers=0, img_size=224):
    train_tf, test_tf = get_transforms(img_size)

    train_dataset = NUAADataset(
        raw_dir=raw_dir,
        client_txt='client_train_raw.txt',
        imposter_txt='imposter_train_raw.txt',
        transform=train_tf
    )

    test_dataset = NUAADataset(
        raw_dir=raw_dir,
        client_txt='client_test_raw.txt',
        imposter_txt='imposter_test_raw.txt',
        transform=test_tf
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    return train_loader, test_loader, train_dataset, test_dataset
