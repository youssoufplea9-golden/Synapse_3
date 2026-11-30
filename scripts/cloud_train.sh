#!/usr/bin/env bash
# Kaggle / Google Colab training (use a GPU runtime). Run from a notebook cell:
#   !git clone <YOUR_REPO_URL> synapse && cd synapse && bash scripts/cloud_train.sh
# Then download models/ and reports/ (zip them) and copy them into your local checkout.
# Kaggle: enable Internet, add your Kaggle token as a secret if the dataset download asks for credentials.
set -euo pipefail
pip install -q -r requirements-ml.txt
bash scripts/train_all.sh
zip -qr synapse_artifacts.zip models reports data/processed/classification_splits.json data/processed/segmentation/splits.json
echo "Artifacts: $(pwd)/synapse_artifacts.zip"
