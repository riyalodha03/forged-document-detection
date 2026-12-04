"""
Train one of three model variants:
  - baseline  : ResNet18 pretrained, no augmentation, no weight decay
  - augmented : ResNet18 pretrained, with augmentation
  - optimized : ResNet18 pretrained, augmentation + weight decay + lr scheduler + early stopping

Usage:
    python src/train.py --variant baseline
    python src/train.py --variant augmented
    python src/train.py --variant optimized
"""
import argparse
import os
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.utils import load_config, set_seed, get_device, save_json, ensure_dirs
from src.dataset import get_dataloaders
from src.model import build_model, count_parameters
from src.engine import train_model, evaluate


VARIANT_CONFIGS = {
    "baseline":  {"augment": False, "weight_decay": 0.0,    "early_stopping": False},
    "augmented": {"augment": True,  "weight_decay": 0.0,    "early_stopping": False},
    "optimized": {"augment": True,  "weight_decay": 1e-4,   "early_stopping": True},
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=list(VARIANT_CONFIGS.keys()),
                        required=True, help="Which model variant to train")
    parser.add_argument("--config", default="configs/fast.yaml",
                        help="Path to YAML config (default: configs/fast.yaml)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(cfg["seed"])
    device = get_device()
    print(f"Device: {device}")
    print(f"Variant: {args.variant}")

    variant_cfg = VARIANT_CONFIGS[args.variant]
    # Override weight_decay in config
    cfg["weight_decay"] = variant_cfg["weight_decay"]

    # Data
    train_loader, val_loader, test_loader = get_dataloaders(
        cfg["splits_dir"],
        img_size=cfg["img_size"],
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
        augment=variant_cfg["augment"],
    )

    # Model
    model = build_model(
        num_classes=cfg["num_classes"],
        pretrained=cfg["pretrained"],
        dropout=cfg["dropout"],
    ).to(device)
    p = count_parameters(model)
    print(f"Model parameters: total={p['total']:,} | trainable={p['trainable']:,}")

    # Train
    start = time.time()
    history, best_val_metrics, best_state = train_model(
        model, train_loader, val_loader, device, cfg,
        early_stopping=variant_cfg["early_stopping"],
    )
    train_time = time.time() - start

    # Evaluate on test set using best validation weights
    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, nn.CrossEntropyLoss(), device)
    print(f"\n=== {args.variant} TEST RESULTS ===")
    for k, v in test_metrics.items():
        if k != "confusion_matrix":
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"  confusion_matrix: {test_metrics['confusion_matrix']}")
    print(f"  training time (s): {train_time:.1f}")

    # Save model weights
    model_path = os.path.join(cfg["models_dir"], f"{args.variant}.pt")
    torch.save(best_state, model_path)
    print(f"Model saved to {model_path}")

    # Save logs
    save_json({
        "variant": args.variant,
        "variant_config": variant_cfg,
        "base_config": cfg,
        "history": history,
        "best_val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "train_time_seconds": train_time,
        "parameters": p,
    }, os.path.join(cfg["logs_dir"], f"{args.variant}_results.json"))
    print(f"Results saved to {cfg['logs_dir']}/{args.variant}_results.json")


if __name__ == "__main__":
    main()
