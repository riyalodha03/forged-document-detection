"""
SMOKE TEST — Verifies the end-to-end pipeline on a tiny subset.

Runs in ~3-5 minutes on Intel Mac CPU. Does NOT produce real results; its only
purpose is to confirm that:
  1. The dataset is correctly placed in data/CASIA2/{Au,Tp}/
  2. PyTorch loads images OK
  3. The model trains without crashing
  4. Metrics compute correctly

Usage:
    python src/smoke_test.py
"""
import os
import sys
import time
from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.utils import set_seed, get_device
from src.prepare_data import scan_directory
from src.dataset import ForgedDocDataset, get_transforms
from src.model import build_model
from src.engine import evaluate
from torch.utils.data import DataLoader


def main():
    print("=" * 60)
    print("SMOKE TEST — Forged Document Detection Pipeline")
    print("=" * 60)

    # ---- Step 1: Check dataset ----
    print("\n[1/5] Checking dataset...")
    au_dir = "data/CASIA2/Au"
    tp_dir = "data/CASIA2/Tp"
    authentic = scan_directory(au_dir, 0)
    tampered = scan_directory(tp_dir, 1)
    if len(authentic) == 0 or len(tampered) == 0:
        print(f"  FAIL: Missing data. Found {len(authentic)} authentic, {len(tampered)} tampered.")
        print(f"  Expected at {au_dir} and {tp_dir}")
        sys.exit(1)
    print(f"  OK: {len(authentic)} authentic + {len(tampered)} tampered images found")

    # ---- Step 2: Tiny subsample ----
    print("\n[2/5] Creating tiny subsample (100 per class)...")
    set_seed(42)
    tiny = pd.DataFrame(authentic[:100] + tampered[:100])
    os.makedirs("data/splits_smoke", exist_ok=True)
    tiny_train = tiny.sample(frac=0.8, random_state=42)
    tiny_test = tiny.drop(tiny_train.index)
    train_csv = "data/splits_smoke/train.csv"
    test_csv = "data/splits_smoke/test.csv"
    tiny_train.to_csv(train_csv, index=False)
    tiny_test.to_csv(test_csv, index=False)
    print(f"  OK: Train={len(tiny_train)}, Test={len(tiny_test)}")

    # ---- Step 3: Build dataloaders & model ----
    print("\n[3/5] Building dataloaders and model...")
    train_tf, eval_tf = get_transforms(img_size=96, augment=False)
    train_ds = ForgedDocDataset(train_csv, transform=train_tf)
    test_ds = ForgedDocDataset(test_csv, transform=eval_tf)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)

    # Test one batch load
    imgs, lbls = next(iter(train_loader))
    print(f"  OK: Batch shape {imgs.shape}, labels {lbls[:5].tolist()}")

    device = get_device()
    print(f"  OK: Using device {device}")
    model = build_model(num_classes=2, pretrained=True, dropout=0.3).to(device)
    print(f"  OK: ResNet18 loaded")

    # ---- Step 4: Train 1 epoch ----
    print("\n[4/5] Training 1 epoch...")
    start = time.time()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for batch_idx, (images, labels) in enumerate(train_loader):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        if batch_idx == 0:
            print(f"  first batch loss: {loss.item():.4f}")
    print(f"  OK: 1 epoch done in {time.time()-start:.1f}s")

    # ---- Step 5: Evaluate ----
    print("\n[5/5] Evaluating on test set...")
    metrics = evaluate(model, test_loader, criterion, device)
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  F1-score: {metrics['f1']:.4f}")

    print("\n" + "=" * 60)
    print("SMOKE TEST PASSED ✓")
    print("Pipeline is working. You can now run the full fast training.")
    print("=" * 60)


if __name__ == "__main__":
    main()
