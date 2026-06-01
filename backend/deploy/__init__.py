"""Deploy — apply the selected model to fresh unannotated user data.

Resolves the latest M9b best_models.json (or a pinned --m9b-id), loads the
rank-1 classifier + (optionally) rank-1 sequence model, runs M6 preprocess
→ M7 features → inference → calibrated confidence on a folder of user CSVs,
emits per-user predictions.csv and a deploy manifest.

Usage:
    pipeline deploy --input <users-folder> --output <preds-folder>
"""
from backend.deploy.runner import deploy_predict

__all__ = ["deploy_predict"]
