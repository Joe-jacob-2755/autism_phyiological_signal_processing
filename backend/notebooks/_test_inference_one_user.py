"""Single-user inference simulation — M8a + M8b on one held-out test user.

Loads the trained M8a RandomForest (feature-level fusion, 15 s window) and
M8b BiLSTM (15 s window) from the latest RUN-*, runs predictions on one
test user's pre-computed features and sequences, times the inference, and
reports accuracy.

Doubles as a smoke test for the device-detection plumbing added in
phase 1: each model auto-routes to CUDA -> DirectML -> CPU.

Usage:
    py -3 -X utf8 backend/notebooks/_test_inference_one_user.py
    USER_ID=user_009 py -3 -X utf8 backend/notebooks/_test_inference_one_user.py
    TORCH_DEVICE_OVERRIDE=cpu py -3 -X utf8 backend/notebooks/_test_inference_one_user.py

Selects the most-recent RUN-*/models/M8A-*/M8B-* by default; override with
RUN_ID=, M8A_ID=, M8B_ID=.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# ─────────────────── device helpers (mirror builders) ─────────────────


def _pick_torch_device():
    if os.environ.get("TORCH_DEVICE_OVERRIDE", "").lower() == "cpu":
        import torch
        return torch.device("cpu")
    try:
        import torch
        if torch.cuda.is_available():
            return torch.device("cuda")
    except Exception:
        pass
    try:
        import torch_directml
        if torch_directml.is_available():
            return torch_directml.device()
    except Exception:
        pass
    import torch
    return torch.device("cpu")


def _pick_ort_providers() -> list[str]:
    if os.environ.get("ORT_EP_OVERRIDE", "").lower() == "cpu":
        return ["CPUExecutionProvider"]
    try:
        import onnxruntime as ort
        avail = set(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]
    want = ["CUDAExecutionProvider", "DmlExecutionProvider",
            "CPUExecutionProvider"]
    return [p for p in want if p in avail] or ["CPUExecutionProvider"]


# ─────────────────── path resolvers ──────────────────────────────────


HERE = Path(__file__).resolve().parent
RUNS_ROOT = (HERE.parent / "data" / "runs").resolve()


def _latest(parent: Path, prefix: str) -> Path | None:
    if not parent.exists():
        return None
    cands = [p for p in parent.iterdir() if p.is_dir() and p.name.startswith(prefix)]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def _resolve_paths() -> dict:
    run_id = os.environ.get("RUN_ID")
    if run_id:
        run_root = RUNS_ROOT / run_id
    else:
        run_root = _latest(RUNS_ROOT, "RUN-")
    if run_root is None or not run_root.exists():
        raise SystemExit(f"No RUN-* found under {RUNS_ROOT}")

    m8a_id = os.environ.get("M8A_ID")
    if m8a_id:
        m8a_root = run_root / "models" / m8a_id
    else:
        m8a_root = _latest(run_root / "models", "M8A-")
    if m8a_root is None:
        raise SystemExit(f"No M8A-* found under {run_root}/models/")

    m8b_id = os.environ.get("M8B_ID")
    if m8b_id:
        m8b_root = run_root / "models" / m8b_id
    else:
        m8b_root = _latest(run_root / "models", "M8B-")
    if m8b_root is None:
        raise SystemExit(f"No M8B-* found under {run_root}/models/")

    user_id = os.environ.get("USER_ID", "user_014")
    user_root = run_root / user_id
    if not user_root.exists():
        raise SystemExit(f"User folder not found: {user_root}")
    fe_root = _latest(user_root / "features", "FE-")
    if fe_root is None:
        raise SystemExit(f"No FE-* found under {user_root}/features/")

    return {
        "run_root": run_root,
        "m8a_root": m8a_root,
        "m8b_root": m8b_root,
        "user_id": user_id,
        "user_root": user_root,
        "fe_root": fe_root,
    }


# ─────────────────── M8a inference (sklearn + joblib) ────────────────


def run_m8a_inference(paths: dict) -> dict:
    print("\n" + "=" * 72)
    print("M8a — RandomForest feature_level 15s (sklearn .joblib)")
    print("=" * 72)

    model_p = paths["m8a_root"] / "classifiers" / "feature_level" / \
              "RandomForest" / "15s" / "model.joblib"
    if not model_p.exists():
        raise SystemExit(f"M8a model not found: {model_p}")

    pipe = joblib.load(model_p)
    print(f"  pipe steps: {[s[0] for s in pipe.steps] if hasattr(pipe, 'steps') else type(pipe).__name__}")

    # M8a was trained on the post-fusion feature_level parquet (45 features
    # after RF-importance + correlation pruning), not the raw 85-col set.
    feat_p = paths["fe_root"] / "fusion" / "feature_level_15s.parquet"
    df = pd.read_parquet(feat_p)
    df = df[df.get("partition", "test") == "test"]
    aux = {"uid", "t_start", "t_end", "target_label", "event_id",
           "category", "partition"}
    feat_cols = [c for c in df.columns if c not in aux]
    # Align column order to what the trained pipeline expects.
    expected = getattr(pipe, "feature_names_in_", None)
    if expected is not None:
        feat_cols = [c for c in expected if c in df.columns]
    X = df[feat_cols]
    y = df["target_label"].astype(str).to_numpy()

    print(f"  user           : {paths['user_id']}")
    print(f"  windows (rows) : {len(X)}")
    print(f"  features       : {len(feat_cols)}")

    # Warmup
    _ = pipe.predict(X.iloc[:5])

    # Time predict_proba over the full set
    t0 = time.perf_counter()
    proba = pipe.predict_proba(X)
    t_proba = (time.perf_counter() - t0) * 1000.0
    classes = list(getattr(pipe, "classes_", []))

    # Time predict (label) over the full set
    t0 = time.perf_counter()
    y_pred = pipe.predict(X)
    t_pred = (time.perf_counter() - t0) * 1000.0

    # Per-row timing benchmark (warmup + 50 rows)
    sample = X.iloc[:1]
    for _ in range(5):
        pipe.predict_proba(sample)
    times: list[float] = []
    for i in range(min(50, len(X))):
        t0 = time.perf_counter()
        pipe.predict_proba(X.iloc[i:i + 1])
        times.append((time.perf_counter() - t0) * 1000.0)

    # Accuracy
    correct = int(np.sum(np.asarray(y_pred).astype(str) == y))
    acc = correct / max(len(y), 1)

    print(f"\n  predict_proba  : {t_proba:.1f} ms total ({t_proba/len(X):.2f} ms / window)")
    print(f"  predict        : {t_pred:.1f} ms total")
    print(f"  per-row p95    : {np.percentile(times, 95):.2f} ms")
    print(f"  per-row mean   : {np.mean(times):.2f} ms")
    print(f"\n  accuracy       : {correct}/{len(y)} = {acc:.3f}")
    print(f"  classes seen   : {classes}")

    # Top-3 most-confused: rows where y_pred != y_true
    wrong = np.where(np.asarray(y_pred).astype(str) != y)[0]
    if len(wrong) > 0:
        confusions = pd.Series(
            [f"{y[i]} -> {y_pred[i]}" for i in wrong]
        ).value_counts().head(5)
        print(f"\n  top-5 confusions:")
        for k, v in confusions.items():
            print(f"    {v:3d} x  {k}")

    return {
        "model": "RandomForest_feature_level_15s",
        "n_windows": len(X),
        "accuracy": acc,
        "t_predict_proba_ms": t_proba,
        "t_predict_ms": t_pred,
        "per_row_mean_ms": float(np.mean(times)),
        "per_row_p95_ms": float(np.percentile(times, 95)),
    }


# ─────────────────── M8b inference (PyTorch .pt) ─────────────────────


def run_m8b_inference(paths: dict) -> dict:
    print("\n" + "=" * 72)
    print("M8b — BiLSTM 15s (PyTorch .pt, device-aware)")
    print("=" * 72)

    import torch
    import torch.nn as nn
    device = _pick_torch_device()
    print(f"  torch device   : {device}")

    # Reinstantiate the BiLSTM head — same architecture as M8b's trainer.
    EMOTION_LABELS = ["Happy", "Anger", "Fear", "Sad", "Disgust", "Surprise",
                      "Hunger", "Thirst", "Toilet", "Tired", "SIB", "ATO", "GAB"]

    class BiLSTM(nn.Module):
        def __init__(self, n_features, hidden, n_layers, dropout):
            super().__init__()
            rnn_dropout = dropout if n_layers > 1 else 0.0
            self.rnn = nn.LSTM(n_features, hidden, num_layers=n_layers,
                               bidirectional=True, batch_first=True,
                               dropout=rnn_dropout)
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(2 * hidden, 64),
                nn.ReLU(),
                nn.Linear(64, len(EMOTION_LABELS)),
            )

        def forward(self, x):
            out, _ = self.rnn(x)
            return self.head(out[:, -1, :])

    ckpt_p = paths["m8b_root"] / "sequence_models" / "BiLSTM" / "15s" / "best.pt"
    if not ckpt_p.exists():
        print(f"  M8b checkpoint not found: {ckpt_p} — skipping.")
        return {"skipped": True}

    ckpt = joblib.load(ckpt_p)
    hp = ckpt.get("hparams", {})
    n_features = int(ckpt.get("n_features", 45))
    print(f"  hparams        : {hp}")
    print(f"  n_features     : {n_features}")

    model = BiLSTM(
        n_features=n_features,
        hidden=int(hp.get("hidden", 64)),
        n_layers=int(hp.get("n_layers", 1)),
        dropout=float(hp.get("dropout", 0.2)),
    )
    sd = {k: torch.from_numpy(np.asarray(v))
          for k, v in ckpt.get("state_dict", {}).items()}
    model.load_state_dict(sd)
    model = model.to(device).eval()

    scaler_mean = np.asarray(ckpt.get("scaler_mean", []), dtype=np.float32)
    scaler_std = np.asarray(ckpt.get("scaler_std", []), dtype=np.float32)
    scaler_std = np.where(scaler_std == 0, 1.0, scaler_std)

    # Load user sequences (3-min lookback, 15s steps)
    seq_p = paths["fe_root"] / "sequence_3min" / "sequences_15s.npz"
    data = np.load(seq_p, allow_pickle=True)
    X = data["X"].astype(np.float32)
    if scaler_mean.size:
        X = (X - scaler_mean) / scaler_std
    y_now = data["y_now"]                   # (n, 13) one-hot
    y_next = data["y_next1min"]             # (n, 13) one-hot

    print(f"  user           : {paths['user_id']}")
    print(f"  sequences      : {X.shape}  (n, lookback_steps, n_features)")

    # Warmup
    with torch.no_grad():
        _ = model(torch.from_numpy(X[:4]).to(device))

    # Time forward pass over the full set
    batch = 64
    t0 = time.perf_counter()
    out_chunks = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            batch_t = torch.from_numpy(X[i:i + batch]).to(device)
            logits = model(batch_t)
            proba = torch.sigmoid(logits).cpu().numpy()
            out_chunks.append(proba)
    proba = np.concatenate(out_chunks, axis=0)
    t_total = (time.perf_counter() - t0) * 1000.0

    # Per-batch latency benchmark
    times: list[float] = []
    for i in range(min(20, len(X) // batch)):
        t0 = time.perf_counter()
        batch_t = torch.from_numpy(X[i*batch:(i+1)*batch]).to(device)
        with torch.no_grad():
            model(batch_t)
        times.append((time.perf_counter() - t0) * 1000.0)

    # Multi-label accuracy (top-1 predicted vs argmax of y_now)
    pred_top1 = proba.argmax(axis=1)
    true_top1 = y_now.argmax(axis=1)
    correct = int(np.sum(pred_top1 == true_top1))
    acc = correct / max(len(true_top1), 1)

    # Per-class macro AUC-PR
    from sklearn.metrics import average_precision_score
    aps = []
    for c in range(y_now.shape[1]):
        col = y_now[:, c]
        if col.sum() == 0 or col.sum() == len(col):
            continue
        try:
            aps.append(float(average_precision_score(col, proba[:, c])))
        except Exception:
            continue
    macro_auc_pr = float(np.mean(aps)) if aps else float("nan")

    print(f"\n  forward total  : {t_total:.1f} ms ({t_total/len(X):.2f} ms / sequence)")
    print(f"  per-batch mean : {np.mean(times):.2f} ms ({batch} sequences)")
    print(f"  per-batch p95  : {np.percentile(times, 95):.2f} ms")
    print(f"\n  top-1 accuracy : {correct}/{len(true_top1)} = {acc:.3f}")
    print(f"  macro AUC-PR   : {macro_auc_pr:.3f}")

    return {
        "model": "BiLSTM_15s",
        "device": str(device),
        "n_sequences": len(X),
        "top1_accuracy": acc,
        "macro_auc_pr": macro_auc_pr,
        "t_forward_total_ms": t_total,
        "per_batch_mean_ms": float(np.mean(times)),
        "per_batch_p95_ms": float(np.percentile(times, 95)),
    }


# ─────────────────── ONNX inference (DML vs CPU EP) ─────────────────


def run_onnx_inference(paths: dict) -> dict:
    """Run M8b ONNX through each available EP and compare to native PyTorch."""
    print("\n" + "=" * 72)
    print("ONNX inference — M8b BiLSTM_15s.onnx through each EP")
    print("=" * 72)

    onnx_p = paths["m8b_root"] / "edge_exports" / "BiLSTM_15s.onnx"
    if not onnx_p.exists():
        print(f"  ONNX file not found: {onnx_p} — skipping.")
        print(f"  Re-run M8b training to regenerate (the export builder was just fixed).")
        return {"skipped": True, "reason": "no onnx file"}

    import onnxruntime as ort
    import torch
    import torch.nn as nn

    EMOTION_LABELS = ["Happy", "Anger", "Fear", "Sad", "Disgust", "Surprise",
                      "Hunger", "Thirst", "Toilet", "Tired", "SIB", "ATO", "GAB"]

    class BiLSTM(nn.Module):
        def __init__(self, n_features, hidden, n_layers, dropout):
            super().__init__()
            rd = dropout if n_layers > 1 else 0.0
            self.rnn = nn.LSTM(n_features, hidden, num_layers=n_layers,
                               bidirectional=True, batch_first=True, dropout=rd)
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(2 * hidden, 64), nn.ReLU(),
                nn.Linear(64, len(EMOTION_LABELS)),
            )

        def forward(self, x):
            out, _ = self.rnn(x)
            return self.head(out[:, -1, :])

    ckpt = joblib.load(paths["m8b_root"] / "sequence_models" / "BiLSTM" / "15s" / "best.pt")
    hp = ckpt["hparams"]
    model = BiLSTM(int(ckpt["n_features"]), int(hp["hidden"]),
                   int(hp["n_layers"]), float(hp["dropout"]))
    model.load_state_dict({k: torch.from_numpy(np.asarray(v))
                            for k, v in ckpt["state_dict"].items()})
    model.eval()
    scaler_mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
    scaler_std = np.where(np.asarray(ckpt["scaler_std"], dtype=np.float32) == 0,
                          1.0, ckpt["scaler_std"]).astype(np.float32)

    seq_p = paths["fe_root"] / "sequence_3min" / "sequences_15s.npz"
    data = np.load(seq_p, allow_pickle=True)
    X = (data["X"].astype(np.float32) - scaler_mean) / scaler_std

    # Native PyTorch CPU baseline (sigmoid'd)
    with torch.no_grad():
        # Warmup
        _ = model(torch.from_numpy(X[:4]))
        t0 = time.perf_counter()
        native_proba = torch.sigmoid(model(torch.from_numpy(X))).numpy()
        t_native = (time.perf_counter() - t0) * 1000.0

    print(f"  ONNX file      : {onnx_p.name} ({onnx_p.stat().st_size/1024:.1f} KB)")
    print(f"  X.shape        : {X.shape}")
    print()
    print(f"  {'EP':<48s}  {'mean ms':>10s}  {'p95 ms':>10s}  {'max_diff':>12s}")

    results = {}
    for ep_list in ([["DmlExecutionProvider", "CPUExecutionProvider"],
                     ["CPUExecutionProvider"]]):
        try:
            sess = ort.InferenceSession(str(onnx_p), providers=ep_list)
            used = sess.get_providers()
            # Warmup
            for _ in range(5):
                sess.run(None, {"X": X[:4]})
            # Per-batch timing on full set
            ts = []
            for _ in range(10):
                t0 = time.perf_counter()
                outs = sess.run(None, {"X": X})
                ts.append((time.perf_counter() - t0) * 1000.0)
            logits = outs[0]
            proba = 1.0 / (1.0 + np.exp(-logits))
            max_diff = float(np.max(np.abs(proba - native_proba)))
            mean_ms = float(np.mean(ts))
            p95_ms = float(np.percentile(ts, 95))
            print(f"  {','.join(used):<48s}  {mean_ms:>10.2f}  {p95_ms:>10.2f}  {max_diff:>12.2e}")
            results[",".join(used)] = {
                "mean_ms": mean_ms, "p95_ms": p95_ms,
                "max_diff_vs_native": max_diff,
            }
        except Exception as ex:
            print(f"  {','.join(ep_list):<48s}  FAILED: {str(ex)[:60]}")
            results[",".join(ep_list)] = {"error": str(ex)[:200]}

    print(f"  {'native PyTorch CPU':<48s}  {t_native:>10.2f}  {'—':>10s}  {0.0:>12.2e}")
    return {"native_pytorch_ms": t_native, "by_ep": results}


# ─────────────────── main ────────────────────────────────────────────


def main() -> int:
    print("=" * 72)
    print("Inference simulation — single user, both models")
    print("=" * 72)
    print(f"  ORT providers preferred = {_pick_ort_providers()}")

    paths = _resolve_paths()
    print(f"  RUN-     : {paths['run_root'].name}")
    print(f"  M8A-     : {paths['m8a_root'].name}")
    print(f"  M8B-     : {paths['m8b_root'].name}")
    print(f"  USER     : {paths['user_id']}")
    print(f"  FE-      : {paths['fe_root'].name}")

    m8a_result = run_m8a_inference(paths)
    m8b_result = run_m8b_inference(paths)
    onnx_result = run_onnx_inference(paths)

    print("\n" + "=" * 72)
    print("Summary (single-user, inference-only)")
    print("=" * 72)
    print(json.dumps({"M8a": m8a_result, "M8b": m8b_result,
                      "ONNX": onnx_result},
                     indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
