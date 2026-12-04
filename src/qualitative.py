"""
Qualitative Results — Grad-CAM heatmaps showing WHERE the model looks when
classifying an image. Use the best "optimized" model.

Saves 8 figures (4 correct predictions, 4 failed) to results/figures/qualitative/.

Requires: pip install grad-cam
"""
import os
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from PIL import Image

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.utils import load_config, set_seed, get_device, ensure_dirs
from src.dataset import ForgedDocDataset, get_transforms, IMAGENET_MEAN, IMAGENET_STD
from src.model import build_model


def denormalize(img_tensor):
    """Reverse ImageNet normalization for display."""
    mean = np.array(IMAGENET_MEAN).reshape(3, 1, 1)
    std = np.array(IMAGENET_STD).reshape(3, 1, 1)
    img = img_tensor.cpu().numpy() * std + mean
    img = np.clip(img.transpose(1, 2, 0), 0, 1)
    return img


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/fast.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    ensure_dirs(cfg)
    set_seed(cfg["seed"])
    device = get_device()

    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
    except ImportError:
        print("ERROR: pytorch-grad-cam not installed. Run: pip install grad-cam")
        sys.exit(1)

    # Load best "optimized" model
    model_path = os.path.join(cfg["models_dir"], "optimized.pt")
    if not os.path.exists(model_path):
        print(f"ERROR: {model_path} not found. Run train.py --variant optimized first.")
        sys.exit(1)

    model = build_model(num_classes=2, pretrained=True, dropout=cfg["dropout"]).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # Target last conv block of ResNet for Grad-CAM
    target_layers = [model.layer4[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)

    # Load test dataset
    _, eval_tf = get_transforms(cfg["img_size"], augment=False)
    test_ds = ForgedDocDataset(os.path.join(cfg["splits_dir"], "test.csv"), transform=eval_tf)

    # Iterate test set, collect correct & failed predictions by class
    correct = {0: [], 1: []}
    failed = {0: [], 1: []}
    with torch.no_grad():
        for i in range(len(test_ds)):
            img, label = test_ds[i]
            logits = model(img.unsqueeze(0).to(device))
            pred = logits.argmax(dim=1).item()
            entry = (i, img, label, pred)
            if pred == label and len(correct[label]) < 2:
                correct[label].append(entry)
            elif pred != label and len(failed[label]) < 2:
                failed[label].append(entry)
            # Stop when we have enough samples
            if all(len(correct[c]) >= 2 for c in [0, 1]) and \
               all(len(failed[c]) >= 2 for c in [0, 1]):
                break

    samples = correct[0] + correct[1] + failed[0] + failed[1]
    titles = ["Authentic (correct)", "Authentic (correct)",
              "Tampered (correct)", "Tampered (correct)",
              "Authentic→Tampered (fail)", "Authentic→Tampered (fail)",
              "Tampered→Authentic (fail)", "Tampered→Authentic (fail)"]

    out_dir = os.path.join(cfg["figures_dir"], "qualitative")
    os.makedirs(out_dir, exist_ok=True)

    n = len(samples)
    if n == 0:
        print("No samples collected. Test set may be empty.")
        return

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    for ax, (i, img, label, pred), title in zip(axes, samples, titles[:n]):
        img_tensor = img.unsqueeze(0).to(device)
        grayscale_cam = cam(input_tensor=img_tensor, targets=None)[0]
        rgb_img = denormalize(img)
        visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)
        ax.imshow(visualization)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    out_path = os.path.join(cfg["figures_dir"], "qualitative_gradcam.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Grad-CAM visualization saved to {out_path}")


if __name__ == "__main__":
    main()
