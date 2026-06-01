"""M9b — confidence + calibration.

Full implementation in `backend.m9b.run` (statically lifted). Import:

    from backend.m9b.run import (
        run_m9b, fit_platt, fit_isotonic, apply_calibrator,
        ...
    )

Deploy-specific helpers (load_best_models, confidence_metrics) live in
`backend.deploy.loaders`.
"""
