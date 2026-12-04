"""Utility functions: config loading, seed setting, device selection, logging."""
import os
import json
import random
import yaml
import numpy as np
import torch


def load_config(path="configs/base.yaml"):
    """Load YAML config as dict."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed=42):
    """Set seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device():
    """Detect best available device. On Intel Mac, returns CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    # MPS (Apple Silicon) — Intel Macs fall through to CPU
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_json(data, path):
    """Save dict as JSON."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=str)


def load_json(path):
    with open(path, "r") as f:
        return json.load(f)


def ensure_dirs(config):
    """Make sure all output directories exist."""
    for key in ["results_dir", "models_dir", "figures_dir", "logs_dir", "splits_dir"]:
        if key in config:
            os.makedirs(config[key], exist_ok=True)
