"""
Sensitivity Analysis — matches Section 5.5 of the report template.

Vary one hyperparameter at a time while keeping all others fixed, using the
"optimized" variant as the reference configuration.

Parameters swept:
  - learning_rate:   {1e-4, 1e-3, 1e-2}
  - weight_decay:    {0, 1e-4, 1e-3}
"""
import os
import sys
import time
from pathlib import Path
import torch
import torch.nn as nn

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.utils import load_config, set_seed, get_device, save_json, ensure_dirs
from src.dataset import get_dataloaders
from src.model import build_model
from src.engine import train_model, evaluate


LEARNING_RATES = [1e-4, 1e-3, 1e-2]
WEIGHT_DECAYS = [0.0, 1e-4, 1e-3]


def run_config(cfg_overrides, base_cfg, device, tag):
    """Train/evaluate with a single hyperparameter override."""
    print(f"\n--- Sensitivity run: {tag} ---")
    cfg = dict(base_cfg)
    cfg.update(cfg_overrides)
    set_seed(cfg["seed"])

    train_loader, val_loader, test_loader = get_dataloaders(
        cfg["splits_dir"],
        img_size=cfg["img_size"],
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
        augment=True,  # keep augmentation on for the "optimized" base
    )

    model = build_model(
        num_classes=cfg["num_classes"],
        pretrained=True,
        dropout=cfg["dropout"],
    ).to(device)

    start = time.time()
    history, best_val, best_state = train_model(
        model, train_loader, val_loader, device, cfg,
        early_stopping=True, verbose=False,
    )
    train_time = time.time() - start

    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, nn.CrossEntropyLoss(), device)

    print(f"  Accuracy: {test_metrics['accuracy']:.4f} | F1: {test_metrics['f1']:.4f} "
          f"| time: {train_time:.1f}s")

    return {
        "tag": tag,
        "overrides": cfg_overrides,
        "history": history,
        "best_val_metrics": best_val,
        "test_metrics": test_metrics,
        "train_time_seconds": train_time,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/fast.yaml")
    args = parser.parse_args()
    base_cfg = load_config(args.config)
    ensure_dirs(base_cfg)
    device = get_device()
    print(f"Device: {device}")

    results = {"learning_rate": [], "weight_decay": []}

    # Sweep learning rate
    print(f"\n{'='*60}\nLearning Rate Sensitivity\n{'='*60}")
    for lr in LEARNING_RATES:
        result = run_config(
            {"learning_rate": lr, "weight_decay": 1e-4},
            base_cfg, device,
            tag=f"lr={lr}",
        )
        results["learning_rate"].append(result)

    # Sweep weight decay
    print(f"\n{'='*60}\nWeight Decay Sensitivity\n{'='*60}")
    for wd in WEIGHT_DECAYS:
        result = run_config(
            {"learning_rate": 1e-3, "weight_decay": wd},
            base_cfg, device,
            tag=f"wd={wd}",
        )
        results["weight_decay"].append(result)

    save_json(results, os.path.join(base_cfg["logs_dir"], "sensitivity_results.json"))
    print(f"\nSensitivity results saved to {base_cfg['logs_dir']}/sensitivity_results.json")


if __name__ == "__main__":
    main()
