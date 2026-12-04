# Detecting Forged Documents with Transfer Learning

Binary image classification that predicts whether an image is **authentic or tampered** (copy-move or splicing forgery). A **ResNet18** pretrained on ImageNet is fine-tuned on the **CASIA v2.0** dataset, and three model variants are compared through an ablation study and a sensitivity analysis.

*Course project, DTSC302 Machine Learning for Data Science II, FLAME University (April 2026). Riya Lodha with Neil Sonavane.*

## Results (held-out test set)

| Variant | What it adds | Accuracy |
|---|---|---|
| Baseline | Pretrained ResNet18, new classification head | 59.58% |
| Augmented | + flips, rotation, colour jitter | 62.90% |
| Optimised | + weight decay, LR schedule, dropout, early stopping | **65.01%** |

Optimised model: precision 56.31%, recall 61.34%, **F1 58.72%**.

- **Ablation:** ImageNet pretraining drives most of the performance (F1 0.587 with it vs 0.428 without).
- **Sensitivity:** sweeps over learning rate and weight decay.
- **Explainability:** Grad-CAM heat-maps show which image regions drive each prediction.
- **Constraint:** experiments ran on CPU (96×96 inputs, 3 epochs, 35% subsample). `configs/base.yaml` holds a full-quality setting (224×224, 10 epochs) for a GPU.

## Repository structure
```
configs/
  base.yaml        full-quality config (224×224, 10 epochs)
  fast.yaml        CPU-friendly config used in the experiments
src/
  utils.py         config loading, seeding, device detection
  prepare_data.py  scans the dataset, makes stratified train/val/test splits
  dataset.py       PyTorch Dataset and augmentation transforms
  model.py         ResNet18 with a binary classification head
  engine.py        training and evaluation loops
  train.py         trains one of the three variants
  ablation.py      ablation study
  sensitivity.py   learning-rate and weight-decay sweep
  qualitative.py   Grad-CAM visualisations
  smoke_test.py    quick end-to-end check
run_all.sh         runs the whole pipeline
docs/final-report.pdf
```

## How to run
```bash
pip install -r requirements.txt
# download CASIA v2.0 (available on Kaggle) into data/CASIA2/
python src/prepare_data.py --config configs/fast.yaml
python src/train.py --variant optimized --config configs/fast.yaml
python src/ablation.py --config configs/fast.yaml
```
Or run every step with `bash run_all.sh` (its last two report-formatting steps are not included here and can be skipped).

**Tools:** Python · PyTorch · torchvision · scikit-learn · Grad-CAM
