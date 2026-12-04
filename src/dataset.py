"""
PyTorch Dataset and data transforms for forged document detection.
"""
import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image


# ImageNet normalization stats (used because we fine-tune an ImageNet-pretrained model)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class ForgedDocDataset(Dataset):
    """Loads (image, label) pairs from a CSV split file."""

    def __init__(self, csv_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # Some CASIA images have odd encodings; be robust
        try:
            img = Image.open(row["filepath"]).convert("RGB")
        except Exception:
            # Return a blank image on corrupt files (rare). Keeps training robust.
            img = Image.new("RGB", (224, 224))
        label = int(row["label"])
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def get_transforms(img_size=224, augment=False):
    """Return (train_tf, eval_tf) torchvision transform pipelines.

    If augment=False, train uses the same deterministic pipeline as eval.
    """
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    if augment:
        train_tf = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    else:
        train_tf = eval_tf

    return train_tf, eval_tf


def get_dataloaders(splits_dir, img_size=224, batch_size=32, num_workers=2, augment=False):
    """Build train/val/test DataLoaders."""
    train_tf, eval_tf = get_transforms(img_size, augment=augment)

    train_ds = ForgedDocDataset(os.path.join(splits_dir, "train.csv"), transform=train_tf)
    val_ds = ForgedDocDataset(os.path.join(splits_dir, "val.csv"), transform=eval_tf)
    test_ds = ForgedDocDataset(os.path.join(splits_dir, "test.csv"), transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=False)
    return train_loader, val_loader, test_loader
