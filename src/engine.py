"""
Training and evaluation engine. Contains the core train/eval loops used by
train.py, ablation.py, and sensitivity.py.
"""
import time
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss, running_correct, n = 0.0, 0, 0
    for images, labels in tqdm(loader, desc="train", leave=False):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        running_correct += (outputs.argmax(dim=1) == labels).sum().item()
        n += images.size(0)
    return running_loss / n, running_correct / n


@torch.no_grad()
def evaluate(model, loader, criterion, device, return_preds=False):
    model.eval()
    running_loss, n = 0.0, 0
    all_preds, all_probs, all_labels = [], [], []
    for images, labels in tqdm(loader, desc="eval", leave=False):
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        running_loss += loss.item() * images.size(0)
        n += images.size(0)
        probs = torch.softmax(outputs, dim=1)[:, 1]  # prob of "tampered"
        preds = outputs.argmax(dim=1)
        all_preds.append(preds.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    preds = np.concatenate(all_preds)
    probs = np.concatenate(all_probs)
    labels = np.concatenate(all_labels)

    metrics = compute_metrics(labels, preds, probs)
    metrics["loss"] = running_loss / n

    if return_preds:
        return metrics, preds, probs, labels
    return metrics


def compute_metrics(y_true, y_pred, y_prob=None):
    """Compute standard classification metrics. Uses 'binary' averaging for
    precision/recall/F1 so the reported number is specifically for the
    positive (tampered) class — the metric you care about in forgery detection.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }
    if y_prob is not None and len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = roc_auc_score(y_true, y_prob)
    cm = confusion_matrix(y_true, y_pred)
    metrics["confusion_matrix"] = cm.tolist()
    return metrics


def train_model(model, train_loader, val_loader, device, config,
                early_stopping=True, verbose=True):
    """Full training loop with optional early stopping.

    Returns:
        history: dict with per-epoch train/val loss & accuracy
        best_val_metrics: metrics of the best validation epoch
        best_state_dict: weights of the best epoch
    """
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config.get("weight_decay", 0.0),
    )
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "train_acc": [],
               "val_loss": [], "val_acc": [], "val_f1": []}
    best_val_f1 = -1.0
    best_val_metrics = None
    best_state = None
    patience_counter = 0

    for epoch in range(1, config["epochs"] + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_f1"].append(val_metrics["f1"])

        if verbose:
            print(f"Epoch {epoch:02d}/{config['epochs']} | "
                  f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                  f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
                  f"val_f1={val_metrics['f1']:.4f} | {time.time()-t0:.1f}s")

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_val_metrics = val_metrics
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if early_stopping and patience_counter >= config.get("early_stopping_patience", 4):
                if verbose:
                    print(f"Early stopping triggered at epoch {epoch}.")
                break

    return history, best_val_metrics, best_state
