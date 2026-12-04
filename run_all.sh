#!/bin/bash
# Run the full pipeline end-to-end using the fast config.
# Estimated total runtime: 2-3.5 hours on Intel Mac CPU.
#
# Usage:
#   bash run_all.sh
#
# Skips steps whose output files already exist, so you can safely re-run
# after a crash or Ctrl+C.

set -e  # exit on first failure

CONFIG="configs/fast.yaml"
LOG_FILE="results/run_all.log"
mkdir -p results

echo "================================================================"
echo "  Forged Document Detection — Full Pipeline (fast config)"
echo "  Started at: $(date)"
echo "================================================================"

# Step 1: Prepare data
if [ ! -f "data/splits_fast/train.csv" ]; then
    echo ">>> [1/6] Preparing data splits..."
    python src/prepare_data.py --config $CONFIG 2>&1 | tee -a $LOG_FILE
else
    echo ">>> [1/6] Data splits already exist, skipping."
fi

# Step 2-4: Train three variants
for variant in baseline augmented optimized; do
    result_file="results/logs/${variant}_results.json"
    if [ ! -f "$result_file" ]; then
        echo ">>> Training variant: $variant"
        start=$(date +%s)
        python src/train.py --variant $variant --config $CONFIG 2>&1 | tee -a $LOG_FILE
        end=$(date +%s)
        echo "    -> $variant took $((end - start))s"
    else
        echo ">>> $variant already trained, skipping."
    fi
done

# Step 5: Ablation
if [ ! -f "results/logs/ablation_results.json" ]; then
    echo ">>> [5/6] Running ablation study..."
    python src/ablation.py --config $CONFIG 2>&1 | tee -a $LOG_FILE
else
    echo ">>> [5/6] Ablation already done, skipping."
fi

# Step 6: Sensitivity analysis
if [ ! -f "results/logs/sensitivity_results.json" ]; then
    echo ">>> [6/6] Running sensitivity analysis..."
    python src/sensitivity.py --config $CONFIG 2>&1 | tee -a $LOG_FILE
else
    echo ">>> [6/6] Sensitivity already done, skipping."
fi

# Step 7: Qualitative (Grad-CAM)
echo ">>> Generating Grad-CAM visualizations..."
python src/qualitative.py --config $CONFIG 2>&1 | tee -a $LOG_FILE || echo "  (Grad-CAM optional; continuing)"

# Step 8: Generate report assets (plots + LaTeX tables)
echo ">>> Generating report assets..."
python src/generate_report_assets.py --config $CONFIG 2>&1 | tee -a $LOG_FILE

# Step 9: Auto-fill report placeholders
echo ">>> Filling in report placeholders..."
python src/fill_report.py 2>&1 | tee -a $LOG_FILE

echo "================================================================"
echo "  DONE. Finished at: $(date)"
echo "  See: report/report.tex (ready to compile)"
echo "  See: results/figures/ for all plots"
echo "  See: results/tables/ for LaTeX tables"
echo "================================================================"
