"""
Prepare dataset: scan CASIA2 folders (Au/ and Tp/) and create stratified
train/val/test splits saved as CSV files. Run this once before training.

Usage:
    python src/prepare_data.py                       # default config
    python src/prepare_data.py --config configs/fast.yaml
"""
import os
import sys
import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.utils import load_config, set_seed, ensure_dirs


VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def scan_directory(directory, label):
    """Scan a directory for image files and return list of (path, label) tuples."""
    records = []
    if not os.path.isdir(directory):
        print(f"WARNING: Directory not found: {directory}")
        return records
    for root, _, files in os.walk(directory):
        for fname in files:
            if Path(fname).suffix.lower() in VALID_EXTENSIONS:
                records.append({"filepath": os.path.join(root, fname), "label": label})
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    ensure_dirs(cfg)

    au_dir = os.path.join(cfg["data_dir"], cfg["authentic_dir"])
    tp_dir = os.path.join(cfg["data_dir"], cfg["tampered_dir"])

    print(f"Scanning {au_dir} ...")
    authentic = scan_directory(au_dir, 0)   # 0 = authentic
    print(f"  found {len(authentic)} authentic images")

    print(f"Scanning {tp_dir} ...")
    tampered = scan_directory(tp_dir, 1)    # 1 = tampered
    print(f"  found {len(tampered)} tampered images")

    if len(authentic) == 0 or len(tampered) == 0:
        print("\nERROR: One or both class folders are empty.")
        print("Please verify the dataset structure. Expected:")
        print(f"  {cfg['data_dir']}/{cfg['authentic_dir']}/")
        print(f"  {cfg['data_dir']}/{cfg['tampered_dir']}/")
        sys.exit(1)

    df = pd.DataFrame(authentic + tampered)

    # Optional subsampling for fast runs
    sub_frac = cfg.get("subsample_fraction", 1.0)
    if sub_frac < 1.0:
        df = df.groupby("label", group_keys=False)[df.columns.tolist()].apply(
            lambda g: g.sample(frac=sub_frac, random_state=cfg["seed"])
        ).reset_index(drop=True)
        print(f"\nSubsampled to {sub_frac*100:.0f}% -> {len(df)} images")

    print(f"\nTotal images: {len(df)}")
    print(f"Class distribution:\n{df['label'].value_counts()}")

    # Stratified split: first carve out test, then split remainder into train/val
    train_val, test = train_test_split(
        df,
        test_size=cfg["test_split"],
        stratify=df["label"],
        random_state=cfg["seed"],
    )
    # Val size relative to train_val
    val_rel = cfg["val_split"] / (1 - cfg["test_split"])
    train, val = train_test_split(
        train_val,
        test_size=val_rel,
        stratify=train_val["label"],
        random_state=cfg["seed"],
    )

    print(f"\nTrain: {len(train)} | Val: {len(val)} | Test: {len(test)}")

    splits_dir = cfg["splits_dir"]
    os.makedirs(splits_dir, exist_ok=True)
    train.to_csv(os.path.join(splits_dir, "train.csv"), index=False)
    val.to_csv(os.path.join(splits_dir, "val.csv"), index=False)
    test.to_csv(os.path.join(splits_dir, "test.csv"), index=False)

    # Save dataset stats (used later in the report)
    stats = {
        "total": len(df),
        "authentic": len(authentic),
        "tampered": len(tampered),
        "train_size": len(train),
        "val_size": len(val),
        "test_size": len(test),
        "class_balance_ratio": round(len(tampered) / len(authentic), 3),
    }
    import json
    with open(os.path.join(cfg["logs_dir"], "dataset_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\nSplits saved to {splits_dir}/")
    print(f"Stats saved to {cfg['logs_dir']}/dataset_stats.json")


if __name__ == "__main__":
    main()
