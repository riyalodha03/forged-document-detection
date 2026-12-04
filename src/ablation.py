"""
Ablation Study — matches Section 5.4 of the report template.

We start from the "Proposed Optimized" model and systematically remove one
component at a time to measure its contribution.

Variants:
  - full           : ResNet18 + ImageNet pretrained + augmentation + weight decay + dropout
  - w/o_pretrain   : Same architecture but trained from scratch (random init)
  - w/o_augment    : No data augmentation
  - w/o_dropout    : Dropout probability = 0 in the head
  - baseline       : Re-use baseline.pt result (for reference)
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


ABLATION_VARIANTS = {
    "full":         {"pretrained": True,  "augment": True,  "dropout": 0.3, "weight_decay": 1e-4},
    "wo_pretrain":  {"pretrained": False, "augment": True,  "dropout": 0.3, "weight_decay": 1e-4},
    "wo_augment":   {"pretrained": True,  "augment": False, "dropout": 0.3, "weight_decay": 1e-4},
    "wo_dropout":   {"pretrained": True,  "augment": True,  "dropout": 0.0, "weight_decay": 1e-4},
}


def run_variant(name, variant_cfg, cfg, device):
    print(f"\n{'='*60}\nAblation variant: {name}\n{'='*60}")
    set_seed(cfg["seed"])

    train_loader, val_loader, test_loader = get_dataloaders(
        cfg["splits_dir"],
        img_size=cfg["img_size"],
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
        augment=variant_cfg["augment"],
    )

    model = build_model(
        num_classes=cfg["num_classes"],
        pretrained=variant_cfg["pretrained"],
        dropout=variant_cfg["dropout"],
    ).to(device)

    train_cfg = dict(cfg)
    train_cfg["weight_decay"] = variant_cfg["weight_decay"]

    start = time.time()
    history, best_val, best_state = train_model(
        model, train_loader, val_loader, device, train_cfg,
        early_stopping=True, verbose=True,
    )
    train_time = time.time() - start

    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, nn.CrossEntropyLoss(), device)

    print(f"\n{name} test accuracy: {test_metrics['accuracy']:.4f} | F1: {test_metrics['f1']:.4f}")

    return {
        "variant": name,
        "variant_config": variant_cfg,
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
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    device = get_device()
    print(f"Device: {device}")

    all_results = {}
    for name, variant_cfg in ABLATION_VARIANTS.items():
        result = run_variant(name, variant_cfg, cfg, device)
        all_results[name] = result

    save_json(all_results, os.path.join(cfg["logs_dir"], "ablation_results.json"))
    print(f"\nAll ablation results saved to {cfg['logs_dir']}/ablation_results.json")

    # Pretty summary
    print(f"\n{'='*60}\nAblation Summary\n{'='*60}")
    print(f"{'Variant':<20} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    for name, r in all_results.items():
        m = r["test_metrics"]
        print(f"{name:<20} {m['accuracy']:>10.4f} {m['precision']:>10.4f} "
              f"{m['recall']:>10.4f} {m['f1']:>10.4f}")


if __name__ == "__main__":
    main()
