"""M9 — evaluation + HPO recommendations.

Full implementation in `backend.m9.run` (statically lifted). Import:

    from backend.m9.run import (
        run_m9, _safe_predict_proba, infer_flf, infer_dlf, infer_seq,
        load_m8a_artifacts, load_m8b_artifacts,
        EMOTION_LABELS, AUX_COLS, xy_split,
    )

Deploy-specific helpers (load_m8a_classifier, load_m8b_sequence_model)
live in `backend.deploy.loaders`.
"""
