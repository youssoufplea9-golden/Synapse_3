#!/usr/bin/env bash
# Full local pipeline. Tuned for a 4 GB GPU (RTX 2050): batch sizes are probed automatically with mixed precision.
# If CUDA runs out of memory anyway, add e.g. `--batch-size 8` to the training commands, or `--workers 0` on Windows.
set -euo pipefail
python scripts/download_datasets.py          # exit code 2 = manual step needed, see printed instructions
python -m ml.preprocessing.prepare_msd --size 160
python -m ml.training.train_segmentation
python -m ml.training.train_classifier --archs efficientnet_b0 resnet50 densenet121
python -m ml.evaluation.evaluate_segmentation
python -m ml.evaluation.evaluate_classifier
python scripts/inspect_datasets.py
echo "Done. Weights are in models/, metrics in reports/. Restart the backend to load them."
