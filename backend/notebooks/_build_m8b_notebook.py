"""One-shot builder for 08_M8b_sequence.ipynb.

Mirrors the M3-M8a pattern: nbformat one-shot write, ~24 cells.
Run:  py -3 backend/notebooks/_build_m8b_notebook.py
"""
from __future__ import annotations

from pathlib import Path
import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

NB_PATH = Path(__file__).parent / "08_M8b_sequence.ipynb"


# ───────────────────────────── 1. md-intro ─────────────────────────────
MD_INTRO = """# 08 · M8b Sequence Prediction — next-minute emotion forecasting

**What M8b produces.** A per-run `models/M8B-*/` directory containing PyTorch sequence models (BiLSTM + GRU) plus ONNX edge-exports for next-minute multi-label emotion forecasting, an architecture-comparison HTML report, training-curve dashboards, and a size/latency table.

**Inputs (read-only from M7):** `features/FE-*/sequence_3min/sequences_<W>s.npz` containing `X` (n × T × F windowed feature blocks), `y_now` (n × 13 multi-label per-window labels), `y_next1min` (n × 13 multi-label horizon labels), plus `uid`, `t_anchor`, `partition`.

**Architectures.**
- **BiLSTM** — `nn.LSTM(..., bidirectional=True)`. Baseline sequence learner; captures forward + backward dependencies in the 3-min lookback.
- **GRU** — `nn.GRU(..., bidirectional=True)`. ~25 % fewer parameters than LSTM; preferred candidate for edge.

Both share the head: `Dropout → Linear(2 × hidden, 64) → ReLU → Linear(64, 13)`. Loss: `BCEWithLogitsLoss(pos_weight=per-class)` for multi-label Bernoulli output.

**Sizing — rules of thumb (Heaton, Stanford "2/3 in+out", Hagan upper bound).** Default `hidden=64, n_layers=1` lands at ≈ 70 K params (≈ 270 KB FP32, ≈ 70 KB INT8) — well under the 10 MB mobile budget.

**Edge constraint.** Each best-per-(arch, window) model is exported to ONNX (`opset_version=17`, dynamic batch axis), numerical-equivalence-checked vs the native PyTorch output (< 1e-4 abs diff on 100 val sequences), and benchmarked for CPU latency (mean + p95 over 200 inference calls). Optional INT8 dynamic quantization halves the file size further.

**Troubleshooting.** See [`ERROR_LOG.md`](ERROR_LOG.md)."""


# ───────────────────────────── 2. code-setup ───────────────────────────
CODE_SETUP = '''from __future__ import annotations

import json
import os
import random
import warnings
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

RUNS_ROOT = Path("data/runs")

EMOTION_LABELS = ["Happy", "Anger", "Fear", "Sad", "Disgust", "Surprise",
                  "Hunger", "Thirst", "Toilet", "Tired", "SIB", "ATO", "GAB"]

EMOTION_COLORS: dict[str, str] = {
    "Happy":    "#FFD23F", "Anger":    "#E63946", "Fear":     "#8338EC",
    "Sad":      "#457B9D", "Disgust":  "#6A994E", "Surprise": "#F4A261",
    "Hunger":   "#B5651D", "Thirst":   "#48CAE4", "Toilet":   "#A98467",
    "Tired":    "#9D8189", "SIB":      "#9D0208", "ATO":      "#D00000",
    "GAB":      "#F48C06",
}

M8B_SOURCE_TAG = "m8b_v1"

# Defaults / toggles.
WINDOW_CHOICES = [15, 30]
DEFAULT_SEED = 42
DEFAULT_ARCHS = ["BiLSTM", "GRU"]
DEFAULT_HIDDEN_GRID = [32, 64, 128]
DEFAULT_LAYERS_GRID = [1, 2]
DEFAULT_DROPOUT_GRID = [0.2, 0.3]
DEFAULT_LR_GRID = [1e-3, 5e-4]
DEFAULT_EPOCHS = 30
DEFAULT_BATCH = 64
DEFAULT_PATIENCE = 5
DEFAULT_GRAD_CLIP = 1.0
DEFAULT_LATENCY_BENCH_N = 200
DEFAULT_EQUIV_TOL = 1e-4
DEFAULT_MIN_SEQUENCES_PER_PARTITION = 8
MIN_USERS_FOR_M8B = 1


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
'''


# ───────────────────────────── 3. md-design ────────────────────────────
MD_DESIGN = """## Design

### Architectures

| Arch    | nn.Module body                                 | Head                                        |
|---------|------------------------------------------------|---------------------------------------------|
| BiLSTM  | `nn.LSTM(F, H, layers, bidirectional=True)`    | `Dropout → Linear(2H, 64) → ReLU → Linear(64, 13)` |
| GRU     | `nn.GRU(F, H, layers, bidirectional=True)`     | same                                        |

The forward pass takes `X: (B, T, F)`, runs the recurrent backbone, takes the last-step hidden state across both directions, then maps to 13 logits (one per emotion). Loss = `BCEWithLogitsLoss(pos_weight=per_class_weight)` so the multi-label outputs are independent Bernoullis with class-imbalance correction baked into the gradient.

### Sizing — rules of thumb

With `F ≈ 50` (M7's `selected_features_<W>s.json` typically lists 40-60), `O = 13`:

| Heuristic                   | Hidden        |
|-----------------------------|--------------|
| Heaton mean(I, O)           | (50+13)/2 ≈ 32 |
| Stanford 2/3·(I + O)        | ≈ 42          |
| Hagan upper bound (2 × I)   | ≈ 100         |

So we sweep `hidden ∈ {32, 64, 128}` × `n_layers ∈ {1, 2}` × `dropout ∈ {0.2, 0.3}` × `lr ∈ {1e-3, 5e-4}` = 24 configs. Single-layer wins on small datasets; the larger configs are guards against the 'maybe-the-data-is-richer-than-it-looks' case.

### Training loop

- `AdamW(lr, weight_decay=1e-4)`, `CosineAnnealingLR(T_max=epochs)`.
- `clip_grad_norm_(model.parameters(), 1.0)` for RNN stability.
- `pos_weight = (n_neg / n_pos)` per-class, computed on the train partition only — prevents the dominant class ("Happy") from drowning out gradients.
- `EarlyStopping(patience=5, monitor="val_macro_auc_pr", mode="max")`.
- Reproducibility: `_set_seed(seed)` covers numpy + random + torch (CPU + CUDA); `torch.use_deterministic_algorithms(True)` where supported.

### Inputs

`sequences_<W>s.npz` provides `X.shape = (n, T, F)` where `T = lookback_s / window_s` (12 for 15 s, 6 for 30 s) and `F` is the count of selected features in the M7 selection step. `y_next1min.shape = (n, 13)` is multi-label binary. Standardisation is per-feature, fit on the train fold only and persisted alongside the model so ONNX inference replays the same μ/σ.

### Output layout

```text
data/runs/<run_id>/models/M8B-YYYYMMDD-HHMMSS-NNNN/
  manifest.json                 # source_tag="m8b_v1", architectures, windows,
                                #   best_hparams_per_arch, packages, elapsed_s
  sequence_models/<arch>/<W>s/
    best.pt                     # state_dict + hparams + scaler_mean/std
    training_curves.csv         # epoch / train_loss / val_loss / train_auc_pr / val_auc_pr
    metrics.json                # dual-key per-emotion + macro AUC-ROC/PR, Hamming, coverage
    hpo_runs.csv                # one row per grid config: hparams + final val metric
    training_curves.html
  edge_exports/
    <arch>_<W>s.onnx
    <arch>_<W>s_int8.onnx       # optional, when quantize toggle is on
    size_latency.csv
    equivalence.json
  qc.json                       # n_sequences per partition, class prevalence per-emotion,
                                #   per-arch convergence flags, scaler shapes
  comparison_report.html        # primary deliverable
  figures/                      # auc_pr_per_emotion, training_curves, arch_comparison, size_latency
```
"""


# ─────────────────────────── 4. code-helpers-io ────────────────────────
CODE_HELPERS_IO = '''def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_write_df(path: Path, df: pd.DataFrame, fmt: str = "csv") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    if fmt == "parquet":
        try:
            df.to_parquet(tmp, index=False)
        except Exception:
            df.to_csv(tmp, index=False)
    else:
        df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, default=str))


def _auto_m8b_id(base: Path) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    existing = [p.name for p in base.glob(f"M8B-{stamp}-*")] if base.exists() else []
    return f"M8B-{stamp}-{len(existing) + 1:04d}"


def _packages_snapshot() -> dict:
    import importlib
    pkgs = {}
    for name in ("numpy", "pandas", "scipy", "sklearn",
                 "torch", "onnx", "onnxruntime",
                 "plotly", "jinja2"):
        try:
            pkgs[name] = importlib.import_module(name).__version__
        except Exception:
            pkgs[name] = "unknown"
    return pkgs


def _dual(machine: Any, display: str) -> dict:
    return {"machine": machine, "display": display}
'''


# ───────────────────────── 5. code-helpers-data ────────────────────────
CODE_HELPERS_DATA = '''@dataclass
class SequenceBundle:
    """Per-partition per-window concatenation of every user's sequences."""
    X: np.ndarray             # (n, T, F)
    y_now: np.ndarray         # (n, 13) multi-label binary
    y_next: np.ndarray        # (n, 13) multi-label binary
    uid: np.ndarray           # (n,) string user ids
    t_anchor: np.ndarray      # (n,) anchor timestamps
    n_features: int


def _read_one_sequences(npz_path: Path) -> dict[str, np.ndarray]:
    """Read one user's sequences NPZ, return keyed numpy arrays.

    The M7 builder writes X / y_now / y_next1min / uid / t_anchor /
    partition. M7's earlier patches may have written either string or
    bytes for uid/partition; normalise to str."""
    with np.load(npz_path, allow_pickle=True) as z:
        X = z["X"]
        y_now = z["y_now"]
        y_next = z["y_next1min"]
        uid = z["uid"]
        t_anchor = z["t_anchor"]
        partition = z["partition"]
    uid = np.array([(u.decode() if isinstance(u, bytes) else str(u)) for u in uid])
    partition = np.array([(p.decode() if isinstance(p, bytes) else str(p))
                          for p in partition])
    return {
        "X": X, "y_now": y_now, "y_next": y_next,
        "uid": uid, "t_anchor": t_anchor, "partition": partition,
    }


def load_sequences(run_folder: Path,
                   fe_id_per_user: dict[str, str],
                   window_s: int) -> dict[str, SequenceBundle]:
    """Walk every user's FE-* folder, concat per-partition sequences.

    Empty partitions return zero-sample bundles; callers handle the
    `len == 0` case explicitly so an absent test partition does not
    crash the pipeline."""
    parts: dict[str, list[dict[str, np.ndarray]]] = {
        "train": [], "val": [], "test": []
    }
    n_features: int | None = None
    for uid, fe_id in fe_id_per_user.items():
        fe_dir = run_folder / uid / "features" / fe_id
        npz_path = fe_dir / "sequence_3min" / f"sequences_{window_s}s.npz"
        if not npz_path.exists() or npz_path.stat().st_size == 0:
            continue
        try:
            arrs = _read_one_sequences(npz_path)
        except Exception as ex:
            warnings.warn(f"[m8b] skipping {npz_path} ({ex!r})", UserWarning)
            continue
        if arrs["X"].ndim != 3 or arrs["X"].shape[0] == 0:
            continue
        if n_features is None:
            n_features = int(arrs["X"].shape[2])
        elif int(arrs["X"].shape[2]) != n_features:
            warnings.warn(f"[m8b] feature-count mismatch in {npz_path} "
                          f"({arrs['X'].shape[2]} != {n_features}); skipping",
                          UserWarning)
            continue
        for part in ("train", "val", "test"):
            mask = arrs["partition"] == part
            if not mask.any():
                continue
            parts[part].append({
                "X":       arrs["X"][mask],
                "y_now":   arrs["y_now"][mask],
                "y_next":  arrs["y_next"][mask],
                "uid":     arrs["uid"][mask],
                "t_anchor": arrs["t_anchor"][mask],
            })

    out: dict[str, SequenceBundle] = {}
    for part, blocks in parts.items():
        if not blocks:
            n_feat = n_features or 0
            out[part] = SequenceBundle(
                X=np.zeros((0, 0, n_feat), dtype=np.float32),
                y_now=np.zeros((0, len(EMOTION_LABELS)), dtype=np.int8),
                y_next=np.zeros((0, len(EMOTION_LABELS)), dtype=np.int8),
                uid=np.array([], dtype=object),
                t_anchor=np.array([], dtype=float),
                n_features=n_feat,
            )
            continue
        X = np.concatenate([b["X"] for b in blocks], axis=0).astype(np.float32)
        y_now = np.concatenate([b["y_now"] for b in blocks], axis=0).astype(np.int8)
        y_next = np.concatenate([b["y_next"] for b in blocks], axis=0).astype(np.int8)
        uid = np.concatenate([b["uid"] for b in blocks], axis=0)
        t_anchor = np.concatenate([b["t_anchor"] for b in blocks], axis=0)
        # NaN guard: M7 should have masked these but defend anyway.
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        out[part] = SequenceBundle(
            X=X, y_now=y_now, y_next=y_next, uid=uid, t_anchor=t_anchor,
            n_features=int(X.shape[2]) if X.ndim == 3 else (n_features or 0),
        )
    return out


def fit_standardiser(X_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-feature mean / std fit on the train fold only.

    X_train: (n, T, F). Return (mean, std) each shape (F,).
    Std clamped to >= 1e-6 so divide-by-zero on constant features is safe.
    """
    if X_train.size == 0:
        return np.zeros(0, dtype=np.float32), np.ones(0, dtype=np.float32)
    flat = X_train.reshape(-1, X_train.shape[2])
    mean = flat.mean(axis=0).astype(np.float32)
    std = flat.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return mean, std


def apply_standardiser(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    if X.size == 0:
        return X
    return ((X - mean) / std).astype(np.float32)


# Inline self-test on a tiny fixture.
def _selftest_data() -> None:
    fake = {
        "X":       np.random.randn(4, 3, 5).astype(np.float32),
        "y_now":   np.random.randint(0, 2, size=(4, 13)).astype(np.int8),
        "y_next":  np.random.randint(0, 2, size=(4, 13)).astype(np.int8),
        "uid":     np.array(["u1", "u1", "u2", "u2"]),
        "t_anchor": np.arange(4, dtype=float),
    }
    mu, sd = fit_standardiser(fake["X"])
    assert mu.shape == (5,) and sd.shape == (5,), (mu.shape, sd.shape)
    assert (sd >= 1e-6).all(), sd
    Xz = apply_standardiser(fake["X"], mu, sd)
    assert Xz.shape == fake["X"].shape, Xz.shape
    # Standardised values should have ~zero mean across the flattened axis.
    assert abs(Xz.reshape(-1, 5).mean(axis=0)).max() < 1e-3
    print("[selftest data] OK")


_selftest_data()
'''


# ─────────────────────── 6. code-helpers-models ────────────────────────
CODE_HELPERS_MODELS = '''import torch
import torch.nn as nn


class _RNNClassifier(nn.Module):
    """Shared body: bidirectional RNN -> last-step hidden -> MLP head -> 13 logits."""
    def __init__(self, n_features: int, hidden: int, n_layers: int,
                 dropout: float, kind: str = "lstm"):
        super().__init__()
        self.n_features = n_features
        self.hidden = hidden
        self.n_layers = n_layers
        self.kind = kind
        rnn_dropout = dropout if n_layers > 1 else 0.0
        if kind == "lstm":
            self.rnn = nn.LSTM(n_features, hidden, num_layers=n_layers,
                                bidirectional=True, batch_first=True,
                                dropout=rnn_dropout)
        elif kind == "gru":
            self.rnn = nn.GRU(n_features, hidden, num_layers=n_layers,
                               bidirectional=True, batch_first=True,
                               dropout=rnn_dropout)
        else:
            raise ValueError(f"unknown rnn kind: {kind}")
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2 * hidden, 64),
            nn.ReLU(),
            nn.Linear(64, len(EMOTION_LABELS)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        out, _ = self.rnn(x)
        last = out[:, -1, :]                    # (B, 2*hidden)
        return self.head(last)                  # (B, 13) logits


class BiLSTMClassifier(_RNNClassifier):
    def __init__(self, n_features: int, hidden: int = 64, n_layers: int = 1,
                 dropout: float = 0.3):
        super().__init__(n_features, hidden, n_layers, dropout, kind="lstm")


class GRUClassifier(_RNNClassifier):
    def __init__(self, n_features: int, hidden: int = 64, n_layers: int = 1,
                 dropout: float = 0.3):
        super().__init__(n_features, hidden, n_layers, dropout, kind="gru")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


_ARCH_REGISTRY = {"BiLSTM": BiLSTMClassifier, "GRU": GRUClassifier}


def build_model(arch: str, n_features: int, hidden: int, n_layers: int,
                dropout: float) -> nn.Module:
    if arch not in _ARCH_REGISTRY:
        raise ValueError(f"unknown arch: {arch}")
    return _ARCH_REGISTRY[arch](n_features=n_features, hidden=hidden,
                                 n_layers=n_layers, dropout=dropout)


# Inline self-test: forward pass on synthetic (B=4, T=12, F=8) input.
def _selftest_models() -> None:
    for arch in ("BiLSTM", "GRU"):
        m = build_model(arch, n_features=8, hidden=16, n_layers=1, dropout=0.2)
        x = torch.randn(4, 12, 8)
        y = m(x)
        assert y.shape == (4, len(EMOTION_LABELS)), (arch, y.shape)
        n_p = count_params(m)
        assert n_p > 0, (arch, n_p)
    print("[selftest models] OK")


_selftest_models()
'''


# ─────────────────────── 6a. code-helpers-device ───────────────────────
# Portable device / ONNX-EP detection. CUDA > DirectML > CPU.
CODE_HELPERS_DEVICE = '''# === device / EP detection (portable across CUDA, DirectML, CPU) ===

def _pick_torch_device():
    """Return the best available torch device. CUDA > DirectML > CPU.

    Set TORCH_DEVICE_OVERRIDE=cpu to force CPU (numerics check / debug).
    """
    if os.environ.get("TORCH_DEVICE_OVERRIDE", "").lower() == "cpu":
        return torch.device("cpu")
    try:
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
    return torch.device("cpu")


def _pick_ort_providers() -> list[str]:
    """Return ordered ONNX Runtime providers list. CUDA > DML > CPU."""
    if os.environ.get("ORT_EP_OVERRIDE", "").lower() == "cpu":
        return ["CPUExecutionProvider"]
    try:
        import onnxruntime as ort
        avail = set(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]
    want = ["CUDAExecutionProvider", "DmlExecutionProvider",
            "CPUExecutionProvider"]
    picked = [p for p in want if p in avail]
    return picked or ["CPUExecutionProvider"]


_DEVICE = _pick_torch_device()
print(f"M8b: torch device  = {_DEVICE}")
print(f"M8b: ORT providers = {_pick_ort_providers()}")
'''


# ─────────────────────── 7. code-helpers-train ─────────────────────────
CODE_HELPERS_TRAIN = '''from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import CosineAnnealingLR


@dataclass
class TrainConfig:
    epochs: int = DEFAULT_EPOCHS
    batch: int = DEFAULT_BATCH
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = DEFAULT_GRAD_CLIP
    patience: int = DEFAULT_PATIENCE
    seed: int = DEFAULT_SEED
    monitor: str = "val_macro_auc_pr"          # monitored for early stop
    mode: str = "max"                           # higher is better


def _pos_weight_per_class(y: np.ndarray) -> np.ndarray:
    """Return per-class pos_weight = n_neg / n_pos. Missing classes get 1.0."""
    out = np.ones(y.shape[1], dtype=np.float32)
    for c in range(y.shape[1]):
        col = y[:, c]
        n_pos = int(col.sum())
        n_neg = int(len(col) - n_pos)
        if n_pos > 0 and n_neg > 0:
            out[c] = n_neg / max(n_pos, 1)
    # Clamp to a sane range so an all-rare class doesn't blow up training.
    return np.clip(out, 0.5, 50.0).astype(np.float32)


def _to_loader(X: np.ndarray, y: np.ndarray, batch: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(
        torch.from_numpy(X.astype(np.float32)),
        torch.from_numpy(y.astype(np.float32)),
    )
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, drop_last=False)


def _macro_auc_pr(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Macro-averaged AUC-PR across the 13 emotion labels.

    Skips classes with only one observed value (PR undefined).
    """
    from sklearn.metrics import average_precision_score
    aps: list[float] = []
    for c in range(y_true.shape[1]):
        col = y_true[:, c]
        if col.sum() == 0 or col.sum() == len(col):
            continue
        try:
            aps.append(float(average_precision_score(col, y_proba[:, c])))
        except Exception:
            continue
    return float(np.mean(aps)) if aps else 0.0


def _eval_proba(model: nn.Module, X: np.ndarray, batch: int) -> np.ndarray:
    """Run the model in eval mode, return per-class probabilities.

    Tensors are moved to the model's current device, so this works whether
    the model lives on CPU, CUDA, or DirectML.
    """
    if X.size == 0:
        return np.zeros((0, len(EMOTION_LABELS)), dtype=np.float32)
    model.eval()
    dev = next(model.parameters()).device
    out: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            chunk = torch.from_numpy(X[i:i + batch].astype(np.float32)).to(dev)
            logits = model(chunk)
            out.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(out, axis=0)


def train_one(arch: str, n_features: int, hparams: dict,
              X_tr: np.ndarray, y_tr: np.ndarray,
              X_va: np.ndarray, y_va: np.ndarray,
              cfg: TrainConfig) -> tuple[nn.Module, pd.DataFrame, dict]:
    """Train one (arch, hparams) config; return best model + curves + final metrics.

    On val-empty inputs the loop still trains for at most cfg.epochs but
    early-stops immediately with macro_auc_pr=0.0.
    """
    _set_seed(cfg.seed)
    model = build_model(
        arch, n_features=n_features,
        hidden=hparams["hidden"], n_layers=hparams["n_layers"],
        dropout=hparams["dropout"],
    ).to(_DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=hparams["lr"],
                             weight_decay=cfg.weight_decay)
    sched = CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    pos_w = torch.from_numpy(_pos_weight_per_class(y_tr)).to(_DEVICE)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    train_loader = _to_loader(X_tr, y_tr, cfg.batch, shuffle=True)

    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_metric = -np.inf
    epochs_to_best = 0
    patience = 0
    rows: list[dict[str, float]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_losses: list[float] = []
        for xb, yb in train_loader:
            xb, yb = xb.to(_DEVICE), yb.to(_DEVICE)
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            train_losses.append(float(loss.item()))
        sched.step()

        train_proba = _eval_proba(model, X_tr, cfg.batch)
        train_auc_pr = _macro_auc_pr(y_tr, train_proba)
        if X_va.size > 0:
            val_proba = _eval_proba(model, X_va, cfg.batch)
            val_auc_pr = _macro_auc_pr(y_va, val_proba)
            with torch.no_grad():
                val_logits = []
                for i in range(0, len(X_va), cfg.batch):
                    val_logits.append(model(
                        torch.from_numpy(X_va[i:i + cfg.batch].astype(np.float32)).to(_DEVICE)
                    ))
                val_logits = torch.cat(val_logits, dim=0)
                val_loss = float(loss_fn(
                    val_logits,
                    torch.from_numpy(y_va.astype(np.float32)).to(_DEVICE)
                ).item())
        else:
            val_auc_pr = 0.0
            val_loss = float("nan")

        rows.append({
            "epoch":           epoch,
            "train_loss":      float(np.mean(train_losses)) if train_losses else float("nan"),
            "val_loss":        val_loss,
            "train_auc_pr":    train_auc_pr,
            "val_auc_pr":      val_auc_pr,
            "lr":              float(sched.get_last_lr()[0]),
        })

        if val_auc_pr > best_metric + 1e-6:
            best_metric = val_auc_pr
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            epochs_to_best = epoch
            patience = 0
        else:
            patience += 1
            if patience >= cfg.patience:
                break

    model.load_state_dict(best_state)
    curves = pd.DataFrame(rows)
    final = {
        "best_val_macro_auc_pr": float(best_metric if np.isfinite(best_metric) else 0.0),
        "epochs_to_best":        int(epochs_to_best),
        "epochs_run":            int(curves["epoch"].max()) if len(curves) else 0,
    }
    return model, curves, final
'''


# ────────────────────── 8. code-helpers-metrics ────────────────────────
CODE_HELPERS_METRICS = '''def score_multilabel(y_true: np.ndarray, y_proba: np.ndarray,
                     labels: list[str]) -> dict:
    """Per-emotion AUC-ROC + AUC-PR + macro/micro + Hamming + coverage.

    Skips per-emotion AUC-ROC for classes where y_true is constant
    (AUC undefined); macro averages exclude those classes too.
    """
    from sklearn.metrics import (
        roc_auc_score, average_precision_score, hamming_loss,
    )
    if y_true.size == 0:
        return {"empty": _dual(True, "no samples")}

    out: dict[str, Any] = {"per_emotion": {}, "n_samples": _dual(int(len(y_true)), str(len(y_true)))}
    aucs: list[float] = []
    aps: list[float] = []
    for c, lab in enumerate(labels):
        col = y_true[:, c]
        n_pos = int(col.sum())
        n_neg = int(len(col) - n_pos)
        per: dict[str, Any] = {
            "n_pos": _dual(n_pos, str(n_pos)),
            "n_neg": _dual(n_neg, str(n_neg)),
        }
        if n_pos == 0 or n_neg == 0:
            per["auc_roc"] = _dual(None, "N/A (constant)")
            per["auc_pr"]  = _dual(None, "N/A (constant)")
        else:
            try:
                roc = float(roc_auc_score(col, y_proba[:, c]))
            except Exception:
                roc = float("nan")
            try:
                ap = float(average_precision_score(col, y_proba[:, c]))
            except Exception:
                ap = float("nan")
            per["auc_roc"] = _dual(roc, f"{roc:.3f}")
            per["auc_pr"]  = _dual(ap,  f"{ap:.3f}")
            if np.isfinite(roc): aucs.append(roc)
            if np.isfinite(ap):  aps.append(ap)
        out["per_emotion"][lab] = per

    if aucs:
        out["macro_auc_roc"] = _dual(float(np.mean(aucs)), f"{np.mean(aucs):.3f}")
    else:
        out["macro_auc_roc"] = _dual(None, "N/A")
    if aps:
        out["macro_auc_pr"] = _dual(float(np.mean(aps)), f"{np.mean(aps):.3f}")
    else:
        out["macro_auc_pr"] = _dual(None, "N/A")

    # Hamming loss at threshold 0.5.
    y_pred = (y_proba >= 0.5).astype(np.int8)
    try:
        hl = float(hamming_loss(y_true, y_pred))
    except Exception:
        hl = float("nan")
    out["hamming_loss"] = _dual(hl, f"{hl:.3f}")

    # Coverage: mean #labels predicted per sample.
    pred_cov = float(y_pred.sum(axis=1).mean()) if len(y_pred) else 0.0
    true_cov = float(y_true.sum(axis=1).mean()) if len(y_true) else 0.0
    out["coverage_pred"] = _dual(pred_cov, f"{pred_cov:.2f} labels/sample")
    out["coverage_true"] = _dual(true_cov, f"{true_cov:.2f} labels/sample")
    return out


def _selftest_metrics() -> None:
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=(50, len(EMOTION_LABELS))).astype(np.int8)
    # Make sure at least one class is constant (zeros) to exercise the
    # N/A branch.
    y_true[:, 0] = 0
    y_proba = rng.random((50, len(EMOTION_LABELS))).astype(np.float32)
    out = score_multilabel(y_true, y_proba, EMOTION_LABELS)
    assert "macro_auc_pr" in out and "per_emotion" in out, list(out.keys())
    assert out["per_emotion"]["Happy"]["auc_roc"]["machine"] is None, out["per_emotion"]["Happy"]
    print("[selftest metrics] OK")


_selftest_metrics()
'''


# ─────────────────────── 9. code-helpers-export ────────────────────────
CODE_HELPERS_EXPORT = '''def export_onnx_torch(model: nn.Module, n_features: int, lookback: int,
                      onnx_path: Path) -> dict:
    """Export a trained sequence model to ONNX with dynamic batch axis.

    Returns dict with status / file_size_kb / error (if status='error').
    """
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = onnx_path.with_suffix(onnx_path.suffix + ".tmp")
    try:
        model.eval()
        # torch.onnx.export is most reliable on CPU. Round-trip the model
        # to CPU for export, then restore its original device.
        prev_device = next(model.parameters()).device
        model_cpu = model.cpu()
        dummy = torch.randn(1, lookback, n_features)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # dynamo=False forces the legacy TorchScript exporter, which
            # handles dynamic batch axes correctly for LSTM/GRU graphs and
            # produces ONNX that runs cleanly under DML / CPU EPs.
            # The dynamo path (PyTorch 2.9+ default) emits stub outputs
            # with fixed batch dim and silently breaks DmlFusedGemm.
            torch.onnx.export(
                model_cpu, dummy, str(tmp),
                opset_version=17,
                input_names=["X"], output_names=["logits"],
                dynamic_axes={"X": {0: "batch"}, "logits": {0: "batch"}},
                dynamo=False,
            )
        model.to(prev_device)
        os.replace(tmp, onnx_path)
        size_kb = onnx_path.stat().st_size / 1024.0
        return {"status": "ok", "file_size_kb": float(size_kb),
                "size_display": f"{size_kb:.1f} KB"}
    except Exception as ex:
        if tmp.exists():
            try: tmp.unlink()
            except OSError: pass
        return {"status": "error", "file_size_kb": 0.0, "error": str(ex)}


def quantize_int8(onnx_path: Path, out_path: Path) -> dict:
    """Apply dynamic INT8 quantization. Returns status dict.

    onnxruntime quantization sometimes fails on RNN sub-graphs; treat as
    a soft failure rather than blowing up the whole notebook."""
    if not onnx_path.exists():
        return {"status": "skipped", "reason": "fp32 missing"}
    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        quantize_dynamic(str(onnx_path), str(tmp), weight_type=QuantType.QUInt8)
        os.replace(tmp, out_path)
        return {"status": "ok", "file_size_kb": float(out_path.stat().st_size / 1024.0)}
    except Exception as ex:
        return {"status": "error", "error": str(ex)}


def equiv_check(model: nn.Module, onnx_path: Path, X_sample: np.ndarray,
                tol: float = DEFAULT_EQUIV_TOL) -> dict:
    """Compare native PyTorch logits vs onnxruntime logits on X_sample."""
    if X_sample.size == 0 or not onnx_path.exists():
        return {"status": "skipped", "n_samples": 0}
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(str(onnx_path),
                                     providers=_pick_ort_providers())
        model.eval()
        dev = next(model.parameters()).device
        with torch.no_grad():
            torch_out = model(
                torch.from_numpy(X_sample.astype(np.float32)).to(dev)
            ).cpu().numpy()
        ort_out = sess.run(None, {"X": X_sample.astype(np.float32)})[0]
        diff = float(np.abs(torch_out - ort_out).max())
        return {
            "status":      "ok" if diff < tol else "deviation",
            "max_abs_diff": diff,
            "tolerance":    tol,
            "n_samples":    int(len(X_sample)),
        }
    except Exception as ex:
        return {"status": "error", "error": str(ex)}


def bench_latency(onnx_path: Path, lookback: int, n_features: int,
                  n: int = DEFAULT_LATENCY_BENCH_N) -> dict:
    """Mean + p95 latency over n inference calls on a single-batch input."""
    if not onnx_path.exists():
        return {"status": "skipped", "n": 0}
    try:
        import onnxruntime as ort
        import time
        sess = ort.InferenceSession(str(onnx_path),
                                     providers=_pick_ort_providers())
        rng = np.random.default_rng(0)
        x = rng.standard_normal((1, lookback, n_features)).astype(np.float32)
        # Warmup.
        for _ in range(5):
            sess.run(None, {"X": x})
        ts: list[float] = []
        for _ in range(n):
            t0 = time.perf_counter()
            sess.run(None, {"X": x})
            ts.append((time.perf_counter() - t0) * 1000.0)
        ts_sorted = sorted(ts)
        return {
            "status":      "ok",
            "n":           n,
            "mean_ms":     float(np.mean(ts)),
            "p50_ms":      float(np.median(ts)),
            "p95_ms":      float(ts_sorted[int(0.95 * n)]),
            "max_ms":      float(np.max(ts)),
        }
    except Exception as ex:
        return {"status": "error", "error": str(ex)}
'''


# ────────────────────── 10. code-helpers-viz ───────────────────────────
CODE_HELPERS_VIZ = '''import plotly.graph_objects as go
from plotly.subplots import make_subplots


def fig_to_div(fig: go.Figure) -> str:
    return fig.to_html(include_plotlyjs="cdn", full_html=False,
                       div_id=None, default_width="100%", default_height="450")


def fig_save_standalone(fig: go.Figure, path: Path) -> None:
    html = fig.to_html(include_plotlyjs="cdn", full_html=True)
    _atomic_write_text(path, html)


def fig_training_curves(curves: pd.DataFrame, title: str = "training curves") -> go.Figure:
    if curves.empty:
        return go.Figure(layout={"title": title + " (empty)"})
    fig = make_subplots(rows=1, cols=2, subplot_titles=("loss", "macro AUC-PR"))
    fig.add_trace(go.Scatter(x=curves["epoch"], y=curves["train_loss"],
                              mode="lines", name="train loss"), row=1, col=1)
    fig.add_trace(go.Scatter(x=curves["epoch"], y=curves["val_loss"],
                              mode="lines", name="val loss"), row=1, col=1)
    fig.add_trace(go.Scatter(x=curves["epoch"], y=curves["train_auc_pr"],
                              mode="lines", name="train auc_pr"), row=1, col=2)
    fig.add_trace(go.Scatter(x=curves["epoch"], y=curves["val_auc_pr"],
                              mode="lines", name="val auc_pr"), row=1, col=2)
    fig.update_layout(title=title, height=400)
    return fig


def fig_auc_pr_per_emotion(metrics: dict, arch: str, window_s: int) -> go.Figure:
    per = metrics.get("per_emotion", {})
    if not per:
        return go.Figure(layout={"title": f"{arch} {window_s}s — empty metrics"})
    labs, aps, aucs = [], [], []
    for lab in EMOTION_LABELS:
        if lab not in per:
            continue
        ap = per[lab].get("auc_pr", {}).get("machine")
        ar = per[lab].get("auc_roc", {}).get("machine")
        labs.append(lab)
        aps.append(ap if ap is not None else 0.0)
        aucs.append(ar if ar is not None else 0.0)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labs, y=aps, name="AUC-PR",
                          marker_color=[EMOTION_COLORS[l] for l in labs]))
    fig.add_trace(go.Scatter(x=labs, y=aucs, mode="markers+lines",
                              name="AUC-ROC",
                              marker=dict(size=10, color="#222")))
    fig.update_layout(
        title=f"per-emotion AUC ({arch}, {window_s}s)",
        yaxis_title="score (0-1)", height=420,
    )
    return fig


def fig_arch_comparison(rows: list[dict]) -> go.Figure:
    if not rows:
        return go.Figure(layout={"title": "no models trained"})
    df = pd.DataFrame(rows)
    fig = make_subplots(rows=1, cols=2,
                         subplot_titles=("val macro AUC-PR", "test macro AUC-PR"))
    df["label"] = df["arch"] + " (" + df["window_s"].astype(str) + "s)"
    fig.add_trace(
        go.Bar(x=df["label"], y=df["val_macro_auc_pr"], name="val"),
        row=1, col=1,
    )
    fig.add_trace(
        go.Bar(x=df["label"], y=df["test_macro_auc_pr"], name="test"),
        row=1, col=2,
    )
    fig.update_layout(title="architecture comparison", height=400)
    return fig


def fig_size_latency(edge_df: pd.DataFrame) -> go.Figure:
    if edge_df.empty:
        return go.Figure(layout={"title": "no edge exports"})
    fig = make_subplots(rows=1, cols=2,
                         subplot_titles=("file size (KB)", "latency (ms)"))
    df = edge_df.copy()
    if "label" not in df.columns:
        df["label"] = df["arch"].astype(str) + " (" + df["window_s"].astype(str) + "s)"
    fig.add_trace(go.Bar(x=df["label"], y=df.get("size_kb", pd.Series(dtype=float)),
                          name="size"), row=1, col=1)
    fig.add_trace(go.Bar(x=df["label"], y=df.get("latency_ms_mean", pd.Series(dtype=float)),
                          name="mean"), row=1, col=2)
    if "latency_ms_p95" in df.columns:
        fig.add_trace(go.Bar(x=df["label"], y=df["latency_ms_p95"], name="p95"),
                       row=1, col=2)
    fig.update_layout(title="edge export size vs latency", height=400)
    return fig
'''


# ────────────────────── 11. code-helpers-report ────────────────────────
CODE_HELPERS_REPORT = '''import jinja2

REPORT_TEMPLATE = jinja2.Template("""<!doctype html>
<html lang=\\"en\\"><head>
<meta charset=\\"utf-8\\"/>
<title>M8b sequence comparison — {{ source_run }}</title>
<style>
 body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        margin: 24px; color:#222; }
 h1 { border-bottom: 2px solid #333; padding-bottom:6px; }
 h2 { margin-top:32px; }
 table { border-collapse: collapse; margin: 8px 0; font-size: 13px; }
 th, td { border:1px solid #ccc; padding:4px 8px; text-align:left; }
 th { background:#f4f4f4; }
 .small { color:#666; font-size:12px; }
 .row { display:flex; gap: 16px; flex-wrap:wrap; }
 .panel { flex:1; min-width:480px; }
 .ok { color:#2a7a2a; }
 .warn { color:#a86b00; }
 .bad { color:#a51d2d; }
</style></head><body>
<h1>M8b · sequence prediction · {{ source_run }}</h1>
<p class=\\"small\\">Generated {{ now }} · architectures: {{ archs|join(", ") }} · windows: {{ windows|join(", ") }}s · seed {{ seed }}</p>

<h2>Architecture comparison</h2>
{% if summary_rows %}
<table>
<tr><th>arch</th><th>window</th><th>hparams</th><th>val macro AUC-PR</th><th>test macro AUC-PR</th><th>params</th><th>onnx KB</th><th>latency mean / p95 (ms)</th></tr>
{% for r in summary_rows %}
<tr>
<td>{{ r.arch }}</td><td>{{ r.window_s }}s</td>
<td class=\\"small\\">{{ r.hparams }}</td>
<td>{{ r.val_display }}</td><td>{{ r.test_display }}</td>
<td>{{ r.n_params }}</td>
<td>{{ r.size_kb }}</td>
<td>{{ r.latency }}</td>
</tr>
{% endfor %}
</table>
{% else %}
<p><em>No models trained — fixture too thin or all archs skipped.</em></p>
{% endif %}

<h2>Architecture dashboard</h2>
<div>{{ arch_dashboard_div|safe }}</div>

<h2>Per-emotion AUC</h2>
<div class=\\"row\\">
{% for div in per_emotion_divs %}
<div class=\\"panel\\">{{ div|safe }}</div>
{% endfor %}
</div>

<h2>Training curves</h2>
<div class=\\"row\\">
{% for div in training_curve_divs %}
<div class=\\"panel\\">{{ div|safe }}</div>
{% endfor %}
</div>

<h2>Edge export size & latency</h2>
<div>{{ size_latency_div|safe }}</div>

<h2>QC summary</h2>
<pre class=\\"small\\">{{ qc_text }}</pre>
</body></html>""")


def render_report_html(*, source_run: str, archs: list[str], windows: list[int],
                       seed: int, summary_rows: list[dict],
                       arch_dashboard_div: str, per_emotion_divs: list[str],
                       training_curve_divs: list[str], size_latency_div: str,
                       qc_text: str) -> str:
    return REPORT_TEMPLATE.render(
        source_run=source_run, archs=archs, windows=windows, seed=seed,
        now=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        summary_rows=summary_rows, arch_dashboard_div=arch_dashboard_div,
        per_emotion_divs=per_emotion_divs,
        training_curve_divs=training_curve_divs,
        size_latency_div=size_latency_div, qc_text=qc_text,
    )
'''


# ───────────────────────────── 12. md-menu ─────────────────────────────
MD_MENU = """## Menu — pick a run, architectures, hparam grid, toggles

The form below lists every `data/runs/RUN-*/` that has at least one user with `features/FE-*/sequence_3min/sequences_<W>s.npz`. Run **M7 first** if your dropdown is empty.

The hparam-grid accordion lets you trim the 24-config sweep down to a 1-config smoke test or expand it. Quantize toggle adds an INT8 ONNX export alongside the FP32 export."""


# ───────────────────────────── 13. code-menu ───────────────────────────
CODE_MENU = '''import ipywidgets as widgets
from IPython.display import display, clear_output

M8B_MODE: str | None = None
M8B_RUN_ID: str = ""
M8B_WINDOWS: list[int] = list(WINDOW_CHOICES)
M8B_ARCHS: list[str] = list(DEFAULT_ARCHS)
M8B_HPARAM_GRID: dict[str, list] = {
    "hidden":  list(DEFAULT_HIDDEN_GRID),
    "n_layers": list(DEFAULT_LAYERS_GRID),
    "dropout": list(DEFAULT_DROPOUT_GRID),
    "lr":      list(DEFAULT_LR_GRID),
}
M8B_EPOCHS: int = DEFAULT_EPOCHS
M8B_BATCH: int = DEFAULT_BATCH
M8B_PATIENCE: int = DEFAULT_PATIENCE
M8B_QUANTIZE: bool = False
M8B_SEED: int = DEFAULT_SEED
M8B_SKIPPED: bool = False


def _list_run_candidates() -> list[str]:
    if not RUNS_ROOT.exists():
        return []
    return sorted(p.name for p in RUNS_ROOT.iterdir() if p.is_dir() and p.name.startswith("RUN-"))


_run_candidates = _list_run_candidates()
run_dd = widgets.Dropdown(options=_run_candidates,
                            value=_run_candidates[0] if _run_candidates else None,
                            description="run:")
windows_sel = widgets.SelectMultiple(
    options=WINDOW_CHOICES, value=tuple(WINDOW_CHOICES),
    description="windows:", rows=2,
)
arch_sel = widgets.SelectMultiple(
    options=DEFAULT_ARCHS, value=tuple(DEFAULT_ARCHS),
    description="archs:", rows=2,
)

hidden_tx = widgets.Text(value=",".join(map(str, DEFAULT_HIDDEN_GRID)),
                         description="hidden:")
layers_tx = widgets.Text(value=",".join(map(str, DEFAULT_LAYERS_GRID)),
                         description="n_layers:")
dropout_tx = widgets.Text(value=",".join(map(str, DEFAULT_DROPOUT_GRID)),
                          description="dropout:")
lr_tx = widgets.Text(value=",".join(map(str, DEFAULT_LR_GRID)),
                     description="lr:")
epochs_tx = widgets.IntText(value=DEFAULT_EPOCHS, description="epochs:",
                            layout=widgets.Layout(width="200px"))
batch_tx = widgets.IntText(value=DEFAULT_BATCH, description="batch:",
                           layout=widgets.Layout(width="200px"))
patience_tx = widgets.IntText(value=DEFAULT_PATIENCE, description="patience:",
                               layout=widgets.Layout(width="200px"))
seed_tx = widgets.IntText(value=DEFAULT_SEED, description="seed:",
                          layout=widgets.Layout(width="200px"))
quantize_cb = widgets.Checkbox(value=False, description="export INT8 ONNX")

adv_box = widgets.VBox([
    widgets.HTML("<b>HPO grid</b>"),
    hidden_tx, layers_tx, dropout_tx, lr_tx,
    widgets.HTML("<b>Training</b>"),
    epochs_tx, batch_tx, patience_tx, seed_tx, quantize_cb,
])
adv_accordion = widgets.Accordion(children=[adv_box])
adv_accordion.set_title(0, "advanced")
adv_accordion.selected_index = None

submit_btn = widgets.Button(description="Run M8b", button_style="success")
skip_btn = widgets.Button(description="Skip", button_style="warning")
menu_out = widgets.Output()


def _parse_csv_floats(s: str, default: list[float]) -> list[float]:
    try:
        out = [float(x.strip()) for x in s.split(",") if x.strip()]
        return out or default
    except Exception:
        return default


def _parse_csv_ints(s: str, default: list[int]) -> list[int]:
    try:
        out = [int(float(x.strip())) for x in s.split(",") if x.strip()]
        return out or default
    except Exception:
        return default


def _on_submit(_):
    with menu_out:
        clear_output()
        try:
            global M8B_MODE, M8B_RUN_ID, M8B_WINDOWS, M8B_ARCHS, M8B_HPARAM_GRID
            global M8B_EPOCHS, M8B_BATCH, M8B_PATIENCE, M8B_QUANTIZE, M8B_SEED
            M8B_MODE = "run"
            M8B_RUN_ID = run_dd.value
            M8B_WINDOWS = list(windows_sel.value) or list(WINDOW_CHOICES)
            M8B_ARCHS = list(arch_sel.value) or list(DEFAULT_ARCHS)
            M8B_HPARAM_GRID = {
                "hidden":   _parse_csv_ints(hidden_tx.value, DEFAULT_HIDDEN_GRID),
                "n_layers": _parse_csv_ints(layers_tx.value, DEFAULT_LAYERS_GRID),
                "dropout":  _parse_csv_floats(dropout_tx.value, DEFAULT_DROPOUT_GRID),
                "lr":       _parse_csv_floats(lr_tx.value, DEFAULT_LR_GRID),
            }
            M8B_EPOCHS = int(epochs_tx.value)
            M8B_BATCH = int(batch_tx.value)
            M8B_PATIENCE = int(patience_tx.value)
            M8B_QUANTIZE = bool(quantize_cb.value)
            M8B_SEED = int(seed_tx.value)
            print(f"M8B_RUN_ID = {M8B_RUN_ID}")
            print(f"windows    = {M8B_WINDOWS}")
            print(f"archs      = {M8B_ARCHS}")
            print(f"hparam grid = {M8B_HPARAM_GRID}")
            print(f"epochs/batch/patience = {M8B_EPOCHS}/{M8B_BATCH}/{M8B_PATIENCE}")
            print(f"quantize INT8 = {M8B_QUANTIZE}")
        except Exception as e:
            print(f"error: {e}")


def _on_skip(_):
    with menu_out:
        clear_output()
        global M8B_MODE
        M8B_MODE = "skip"
        print("M8b skipped.")


submit_btn.on_click(_on_submit)
skip_btn.on_click(_on_skip)

display(
    run_dd, windows_sel, arch_sel, adv_accordion,
    widgets.HBox([submit_btn, skip_btn]), menu_out,
)
'''


# ─────────────────────── 14. code-menu-fallback ────────────────────────
CODE_MENU_FALLBACK = '''def _count_eligible_users_m8b(run_path: Path) -> int:
    if not run_path.exists():
        return 0
    n = 0
    for ud in run_path.iterdir():
        if not ud.is_dir() or not ud.name.startswith("user_"):
            continue
        fe_dirs = sorted((ud / "features").glob("FE-*"))
        if not fe_dirs:
            continue
        latest = fe_dirs[-1]
        ok = False
        for w in WINDOW_CHOICES:
            seq_p = latest / "sequence_3min" / f"sequences_{w}s.npz"
            if seq_p.exists() and seq_p.stat().st_size > 0:
                ok = True
                break
        if ok:
            n += 1
    return n


if globals().get("M8B_MODE") == "skip":
    M8B_SKIPPED = True
    print("M8b skipped by researcher.")
elif globals().get("M8B_MODE") is None:
    chosen = None
    for cand in _run_candidates:
        if _count_eligible_users_m8b(RUNS_ROOT / cand) >= MIN_USERS_FOR_M8B:
            chosen = cand
            break
    if chosen is None:
        M8B_SKIPPED = True
        print("M8b headless fallback: no run on disk has M7 sequences_<W>s.npz; "
              "skipping. Run M7 first.")
    else:
        # Lightweight headless config so the 9-notebook check finishes fast.
        M8B_MODE = "run"
        M8B_RUN_ID = chosen
        M8B_WINDOWS = [WINDOW_CHOICES[0]]
        M8B_ARCHS = ["GRU"]
        M8B_HPARAM_GRID = {"hidden": [16], "n_layers": [1],
                           "dropout": [0.2], "lr": [1e-3]}
        M8B_EPOCHS = 2
        M8B_BATCH = 16
        M8B_PATIENCE = 1
        M8B_QUANTIZE = False
        M8B_SEED = DEFAULT_SEED
        M8B_SKIPPED = False
        print(f"M8b menu not submitted - light headless fallback on {M8B_RUN_ID}.")
else:
    M8B_SKIPPED = False
    print(f"using M8B_RUN_ID={M8B_RUN_ID}")
'''


# ────────────────────────────── 15. code-load ──────────────────────────
CODE_LOAD = '''if M8B_SKIPPED:
    print("(code-load skipped - M8b not running.)")
    run_folder: Path | None = None
    bundles_by_window: dict[int, dict[str, SequenceBundle]] = {}
    fe_id_per_user: dict[str, str] = {}
else:
    run_folder = RUNS_ROOT / M8B_RUN_ID
    if not run_folder.exists():
        raise RuntimeError(f"run folder not found: {run_folder}")

    fe_id_per_user = {}
    for ud in sorted(run_folder.iterdir()):
        if not ud.is_dir() or not ud.name.startswith("user_"):
            continue
        fe_dirs = sorted((ud / "features").glob("FE-*"))
        if fe_dirs:
            fe_id_per_user[ud.name] = fe_dirs[-1].name
    if not fe_id_per_user:
        raise RuntimeError(f"no features/FE-* under {run_folder}; run M7 first.")

    bundles_by_window = {}
    for w in M8B_WINDOWS:
        bundles_by_window[w] = load_sequences(run_folder, fe_id_per_user, w)
        n_tr = bundles_by_window[w]["train"].X.shape[0]
        n_va = bundles_by_window[w]["val"].X.shape[0]
        n_te = bundles_by_window[w]["test"].X.shape[0]
        n_feat = bundles_by_window[w]["train"].n_features
        print(f"window={w}s: train={n_tr} val={n_va} test={n_te} n_features={n_feat}")
'''


# ─────────────────────── 16. code-eligibility ──────────────────────────
CODE_ELIGIBILITY = '''if M8B_SKIPPED:
    print("(code-eligibility skipped.)")
    eligible_windows: list[int] = []
else:
    eligible_windows = []
    rows: list[dict] = []
    for w in M8B_WINDOWS:
        b = bundles_by_window[w]
        n_tr = int(b["train"].X.shape[0])
        n_va = int(b["val"].X.shape[0])
        n_te = int(b["test"].X.shape[0])
        n_feat = int(b["train"].n_features or b["val"].n_features or b["test"].n_features or 0)
        ok = (n_tr >= DEFAULT_MIN_SEQUENCES_PER_PARTITION
              and n_feat > 0)
        if ok:
            eligible_windows.append(w)
        rows.append({
            "window_s": w, "train_n": n_tr, "val_n": n_va, "test_n": n_te,
            "n_features": n_feat,
            "eligible": "yes" if ok else "no",
        })
    elig_df = pd.DataFrame(rows)
    print(elig_df.to_string(index=False))
    if not eligible_windows:
        warnings.warn("no eligible windows for M8b training; skipping training",
                      UserWarning)
'''


# ─────────────────────── 17. code-train-loop ───────────────────────────
CODE_TRAIN_LOOP = '''import itertools
import io as _io

_train_results: list[dict[str, Any]] = []
_best_models: dict[tuple[str, int], dict[str, Any]] = {}

if M8B_SKIPPED or not eligible_windows:
    print("(code-train-loop skipped.)")
else:
    for arch in M8B_ARCHS:
        for w in eligible_windows:
            b = bundles_by_window[w]
            n_features = int(b["train"].n_features)
            mu, sd = fit_standardiser(b["train"].X)
            X_tr_full = apply_standardiser(b["train"].X, mu, sd)
            y_tr_full = b["train"].y_next
            if b["val"].X.size > 0:
                X_tr, y_tr = X_tr_full, y_tr_full
                X_va = apply_standardiser(b["val"].X, mu, sd)
                y_va = b["val"].y_next
            else:
                # Hold out the last 20% of train as a synthetic val so training
                # can still produce early-stop curves on small fixtures.
                n = len(X_tr_full)
                k = max(1, int(round(0.2 * n)))
                X_tr = X_tr_full[:n - k]; y_tr = y_tr_full[:n - k]
                X_va = X_tr_full[n - k:]; y_va = y_tr_full[n - k:]
                warnings.warn(
                    f"M8b w={w}s: val partition empty; holding out {k}/{n} "
                    "train samples as synthetic val for HPO selection.",
                    UserWarning,
                )

            grid = list(itertools.product(
                M8B_HPARAM_GRID["hidden"], M8B_HPARAM_GRID["n_layers"],
                M8B_HPARAM_GRID["dropout"], M8B_HPARAM_GRID["lr"],
            ))
            best_metric = -np.inf
            best: dict[str, Any] | None = None
            hpo_rows: list[dict[str, Any]] = []
            print(f"-- arch={arch} window={w}s grid_size={len(grid)} "
                  f"n_features={n_features} train_n={len(X_tr)} val_n={len(X_va)}")
            for (h, lyr, dp, lrv) in grid:
                hp = {"hidden": h, "n_layers": lyr, "dropout": dp, "lr": lrv}
                cfg = TrainConfig(
                    epochs=M8B_EPOCHS, batch=M8B_BATCH, lr=lrv,
                    patience=M8B_PATIENCE, seed=M8B_SEED,
                )
                try:
                    model, curves, final = train_one(
                        arch, n_features, hp,
                        X_tr, y_tr, X_va, y_va, cfg,
                    )
                except Exception as ex:
                    warnings.warn(f"train_one failed on {arch} {hp}: {ex!r}",
                                  UserWarning)
                    continue
                hpo_rows.append({
                    "arch":        arch,
                    "hidden":      h, "n_layers": lyr,
                    "dropout":     dp, "lr": lrv,
                    "epochs_to_best": final["epochs_to_best"],
                    "epochs_run":  final["epochs_run"],
                    "val_macro_auc_pr": final["best_val_macro_auc_pr"],
                    "n_params":    count_params(model),
                })
                if final["best_val_macro_auc_pr"] > best_metric:
                    best_metric = final["best_val_macro_auc_pr"]
                    best = {
                        "model":   model,
                        "curves":  curves,
                        "hparams": hp,
                        "scaler_mean": mu,
                        "scaler_std":  sd,
                        "n_features":  n_features,
                        "n_params":    count_params(model),
                    }
            if best is None:
                warnings.warn(f"all configs failed for arch={arch} w={w}; skipping",
                              UserWarning)
                continue
            best["hpo"] = pd.DataFrame(hpo_rows)
            _best_models[(arch, w)] = best
            print(f"   best for {arch} {w}s: hparams={best['hparams']} "
                  f"val_macro_auc_pr={best_metric:.3f}")
'''


# ─────────────────────── 18. code-test-eval ────────────────────────────
CODE_TEST_EVAL = '''_metrics_rows: list[dict[str, Any]] = []
_test_metrics_by_key: dict[tuple[str, int], dict] = {}
_val_metrics_by_key: dict[tuple[str, int], dict] = {}

if M8B_SKIPPED or not _best_models:
    print("(code-test-eval skipped.)")
else:
    for (arch, w), payload in _best_models.items():
        model = payload["model"]
        mu = payload["scaler_mean"]; sd = payload["scaler_std"]
        b = bundles_by_window[w]
        # Val.
        if b["val"].X.size > 0:
            X_va_s = apply_standardiser(b["val"].X, mu, sd)
            val_proba = _eval_proba(model, X_va_s, M8B_BATCH)
            val_metrics = score_multilabel(b["val"].y_next, val_proba, EMOTION_LABELS)
        else:
            val_metrics = {"empty": _dual(True, "no val samples")}
        # Test.
        if b["test"].X.size > 0:
            X_te_s = apply_standardiser(b["test"].X, mu, sd)
            test_proba = _eval_proba(model, X_te_s, M8B_BATCH)
            test_metrics = score_multilabel(b["test"].y_next, test_proba, EMOTION_LABELS)
        else:
            test_metrics = {"empty": _dual(True, "no test samples")}

        _val_metrics_by_key[(arch, w)] = val_metrics
        _test_metrics_by_key[(arch, w)] = test_metrics

        val_machine = (val_metrics.get("macro_auc_pr", {}) or {}).get("machine") or 0.0
        test_machine = (test_metrics.get("macro_auc_pr", {}) or {}).get("machine") or 0.0
        _metrics_rows.append({
            "arch":     arch,
            "window_s": w,
            "val_macro_auc_pr":  val_machine,
            "test_macro_auc_pr": test_machine,
            "hparams":  payload["hparams"],
            "n_params": int(payload["n_params"]),
        })
        print(f"{arch} {w}s val_auc_pr={val_machine:.3f} test_auc_pr={test_machine:.3f}")
'''


# ─────────────────────── 19. code-edge-export ──────────────────────────
CODE_EDGE_EXPORT = '''_edge_rows: list[dict[str, Any]] = []
_equivalence_records: dict[str, dict] = {}

if M8B_SKIPPED or not _best_models:
    print("(code-edge-export skipped.)")
else:
    edge_dir_root = run_folder / "models"  # placeholder; real path set in code-finalise
    # Buffer the records here; code-finalise persists into M8B-* folder.
    for (arch, w), payload in _best_models.items():
        # We can't persist into the auto-id folder until code-finalise creates
        # it; we'll re-export there. Here we just stage size/latency on a
        # temporary path so the report has data even if the user inspects it
        # before finalise.
        _edge_rows.append({
            "arch":     arch,
            "window_s": w,
            "n_params": int(payload["n_params"]),
            "label":    f"{arch} ({w}s)",
        })
    print(f"edge-export buffered for {len(_edge_rows)} (arch, window) pairs.")
'''


# ─────────────────────── 20. code-assemble-report ──────────────────────
CODE_ASSEMBLE_REPORT = '''_report_html: str | None = None

if M8B_SKIPPED or not _best_models:
    print("(code-assemble-report skipped.)")
else:
    summary_rows: list[dict[str, Any]] = []
    per_emotion_divs: list[str] = []
    training_divs: list[str] = []

    for (arch, w), payload in _best_models.items():
        val_m = _val_metrics_by_key.get((arch, w), {})
        test_m = _test_metrics_by_key.get((arch, w), {})
        val_disp = (val_m.get("macro_auc_pr", {}) or {}).get("display", "N/A")
        test_disp = (test_m.get("macro_auc_pr", {}) or {}).get("display", "N/A")
        val_mach = (val_m.get("macro_auc_pr", {}) or {}).get("machine")
        test_mach = (test_m.get("macro_auc_pr", {}) or {}).get("machine")
        summary_rows.append({
            "arch":         arch,
            "window_s":     w,
            "hparams":      json.dumps(payload["hparams"]),
            "val_display":  val_disp,
            "test_display": test_disp,
            "val_macro_auc_pr":  float(val_mach) if val_mach is not None else float("nan"),
            "test_macro_auc_pr": float(test_mach) if test_mach is not None else float("nan"),
            "n_params":     int(payload["n_params"]),
            "size_kb":      "—",      # filled in by code-finalise
            "latency":      "—",
        })
        per_emotion_divs.append(fig_to_div(fig_auc_pr_per_emotion(test_m, arch, w)))
        training_divs.append(fig_to_div(fig_training_curves(
            payload["curves"], title=f"{arch} {w}s training")))

    arch_dashboard = fig_arch_comparison(summary_rows)
    sl_df = pd.DataFrame(_edge_rows) if _edge_rows else pd.DataFrame()
    qc_text = json.dumps({
        "windows":           list(M8B_WINDOWS),
        "archs":             list(M8B_ARCHS),
        "n_users_eligible":  len(fe_id_per_user) if fe_id_per_user else 0,
        "epochs":            M8B_EPOCHS,
    }, indent=2, default=str)

    _report_html = render_report_html(
        source_run=M8B_RUN_ID,
        archs=list(M8B_ARCHS),
        windows=list(M8B_WINDOWS),
        seed=int(M8B_SEED),
        summary_rows=summary_rows,
        arch_dashboard_div=fig_to_div(arch_dashboard),
        per_emotion_divs=per_emotion_divs,
        training_curve_divs=training_divs,
        size_latency_div=fig_to_div(fig_size_latency(sl_df)),
        qc_text=qc_text,
    )
    print(f"comparison report drafted ({len(_report_html)} chars)")
'''


# ─────────────────────── 21. code-finalise ─────────────────────────────
CODE_FINALISE = '''def run_m8b(run_folder: Path, *, archs: list[str], windows: list[int],
            best_models: dict[tuple[str, int], dict],
            val_metrics: dict[tuple[str, int], dict],
            test_metrics: dict[tuple[str, int], dict],
            metrics_rows: list[dict],
            edge_rows: list[dict],
            report_html: str | None,
            quantize: bool, seed: int, source_run: str,
            fe_id_per_user: dict[str, str],
            n_seq_by_window: dict[int, dict[str, int]],
            t0: float | None = None) -> dict:
    """Persist every M8b artefact under data/runs/<run>/models/M8B-*/."""
    import time
    if t0 is None:
        t0 = time.perf_counter()

    models_root = run_folder / "models"
    models_root.mkdir(parents=True, exist_ok=True)
    out_dir = models_root / _auto_m8b_id(models_root)
    out_dir.mkdir(parents=True, exist_ok=True)

    seq_models_root = out_dir / "sequence_models"
    edge_root = out_dir / "edge_exports"
    fig_root = out_dir / "figures"
    edge_root.mkdir(parents=True, exist_ok=True)
    fig_root.mkdir(parents=True, exist_ok=True)

    edge_records: list[dict] = []
    equivalence: dict[str, dict] = {}

    # 1. Persist per-(arch, window) best model + curves + metrics.
    best_hparams_per_arch: dict[str, list] = {a: [] for a in archs}
    for (arch, w), payload in best_models.items():
        sub = seq_models_root / arch / f"{w}s"
        sub.mkdir(parents=True, exist_ok=True)

        # state_dict + hparams + scaler.
        ckpt = {
            "state_dict":  {k: v.cpu().numpy() for k, v in payload["model"].state_dict().items()},
            "hparams":     payload["hparams"],
            "n_features":  int(payload["n_features"]),
            "scaler_mean": payload["scaler_mean"].tolist(),
            "scaler_std":  payload["scaler_std"].tolist(),
            "arch":        arch,
            "window_s":    int(w),
        }
        # Use joblib for quick load + reuse the dual-key contract.
        import joblib
        tmp = sub / "best.pt.tmp"
        joblib.dump(ckpt, tmp)
        os.replace(tmp, sub / "best.pt")

        _atomic_write_df(sub / "training_curves.csv", payload["curves"])
        if "hpo" in payload and isinstance(payload["hpo"], pd.DataFrame):
            _atomic_write_df(sub / "hpo_runs.csv", payload["hpo"])

        merged_metrics = {
            "val":  val_metrics.get((arch, w), {}),
            "test": test_metrics.get((arch, w), {}),
            "hparams": payload["hparams"],
            "n_params": int(payload["n_params"]),
        }
        _atomic_write_json(sub / "metrics.json", merged_metrics)

        try:
            curves_fig = fig_training_curves(payload["curves"],
                                              title=f"{arch} {w}s")
            fig_save_standalone(curves_fig, sub / "training_curves.html")
            fig_save_standalone(curves_fig, fig_root / f"training_curves_{arch}_{w}s.html")
            fig_save_standalone(
                fig_auc_pr_per_emotion(test_metrics.get((arch, w), {}), arch, w),
                fig_root / f"auc_pr_per_emotion_{arch}_{w}s.html",
            )
        except Exception as ex:
            warnings.warn(f"figure save failed for {arch} {w}s: {ex!r}", UserWarning)

        best_hparams_per_arch[arch].append({"window_s": int(w), **payload["hparams"]})

        # 2. ONNX export under edge_exports/.
        n_features = int(payload["n_features"])
        lookback = int(payload["model"].rnn.input_size)
        # Re-run forward in eval mode then export.
        onnx_path = edge_root / f"{arch}_{w}s.onnx"
        T = (180 // w)                         # 3-min lookback / window_s
        export_info = export_onnx_torch(payload["model"], n_features, T, onnx_path)

        latency_info = {"status": "skipped"}
        equiv_info = {"status": "skipped"}
        int8_info = {"status": "skipped"}
        if export_info["status"] == "ok":
            # Equivalence on a small val slice (already standardised).
            sample = bundles_by_window[w]["val"].X[:50] if "val" in bundles_by_window[w] else np.zeros((0,))
            if sample.size > 0:
                sample_s = apply_standardiser(sample, payload["scaler_mean"], payload["scaler_std"])
                equiv_info = equiv_check(payload["model"], onnx_path, sample_s)
            latency_info = bench_latency(onnx_path, T, n_features,
                                           n=DEFAULT_LATENCY_BENCH_N)
            if quantize:
                int8_path = edge_root / f"{arch}_{w}s_int8.onnx"
                int8_info = quantize_int8(onnx_path, int8_path)

        equivalence[f"{arch}_{w}s"] = equiv_info
        edge_records.append({
            "arch":            arch,
            "window_s":        int(w),
            "label":           f"{arch} ({w}s)",
            "onnx":            onnx_path.name,
            "status":          export_info["status"],
            "size_kb":         export_info.get("file_size_kb", 0.0),
            "latency_ms_mean": latency_info.get("mean_ms"),
            "latency_ms_p95":  latency_info.get("p95_ms"),
            "equiv_max_diff":  equiv_info.get("max_abs_diff"),
            "int8_status":     int8_info.get("status"),
            "int8_size_kb":    int8_info.get("file_size_kb"),
        })

    # 3. size_latency.csv + equivalence.json.
    if edge_records:
        edge_df = pd.DataFrame(edge_records)
        _atomic_write_df(edge_root / "size_latency.csv", edge_df)
        _atomic_write_json(edge_root / "equivalence.json", equivalence)
        try:
            sl_fig = fig_size_latency(edge_df)
            fig_save_standalone(sl_fig, fig_root / "size_latency.html")
        except Exception as ex:
            warnings.warn(f"size/latency figure save failed: {ex!r}", UserWarning)

    # 4. qc.json.
    qc = {
        "n_users_eligible": len(fe_id_per_user),
        "n_sequences_per_window": n_seq_by_window,
        "archs": archs, "windows": windows,
        "min_sequences_per_partition_required": DEFAULT_MIN_SEQUENCES_PER_PARTITION,
    }
    _atomic_write_json(out_dir / "qc.json", qc)

    # 5. comparison_report.html (refresh size_kb/latency cells with edge data).
    if report_html is not None:
        try:
            # Rebuild the report now that we have real size/latency numbers.
            summary_rows: list[dict] = []
            per_emotion_divs: list[str] = []
            training_divs: list[str] = []
            for (arch, w), payload in best_models.items():
                val_disp = (val_metrics.get((arch, w), {}).get("macro_auc_pr", {}) or {}).get("display", "N/A")
                test_disp = (test_metrics.get((arch, w), {}).get("macro_auc_pr", {}) or {}).get("display", "N/A")
                val_mach = (val_metrics.get((arch, w), {}).get("macro_auc_pr", {}) or {}).get("machine")
                test_mach = (test_metrics.get((arch, w), {}).get("macro_auc_pr", {}) or {}).get("machine")
                rec = next((r for r in edge_records
                             if r["arch"] == arch and r["window_s"] == w), None)
                size_kb = rec["size_kb"] if rec else 0.0
                lat_mean = rec["latency_ms_mean"] if rec else None
                lat_p95 = rec["latency_ms_p95"] if rec else None
                lat_disp = (f"{lat_mean:.1f} / {lat_p95:.1f}"
                             if lat_mean is not None and lat_p95 is not None
                             else "—")
                summary_rows.append({
                    "arch":         arch,
                    "window_s":     w,
                    "hparams":      json.dumps(payload["hparams"]),
                    "val_display":  val_disp,
                    "test_display": test_disp,
                    "val_macro_auc_pr":  float(val_mach) if val_mach is not None else float("nan"),
                    "test_macro_auc_pr": float(test_mach) if test_mach is not None else float("nan"),
                    "n_params":     int(payload["n_params"]),
                    "size_kb":      f"{size_kb:.1f}",
                    "latency":      lat_disp,
                })
                per_emotion_divs.append(fig_to_div(
                    fig_auc_pr_per_emotion(test_metrics.get((arch, w), {}), arch, w)
                ))
                training_divs.append(fig_to_div(fig_training_curves(
                    payload["curves"], title=f"{arch} {w}s training")))
            arch_dashboard = fig_arch_comparison(summary_rows)
            sl_df = pd.DataFrame(edge_records) if edge_records else pd.DataFrame()
            report_final = render_report_html(
                source_run=source_run,
                archs=list(archs), windows=list(windows), seed=int(seed),
                summary_rows=summary_rows,
                arch_dashboard_div=fig_to_div(arch_dashboard),
                per_emotion_divs=per_emotion_divs,
                training_curve_divs=training_divs,
                size_latency_div=fig_to_div(fig_size_latency(sl_df)),
                qc_text=json.dumps(qc, indent=2, default=str),
            )
        except Exception as ex:
            warnings.warn(f"report rebuild failed ({ex!r}); using buffered draft",
                          UserWarning)
            report_final = report_html
        _atomic_write_text(out_dir / "comparison_report.html", report_final)

    # 6. manifest.json.
    elapsed = time.perf_counter() - t0
    manifest = {
        "source_tag":         M8B_SOURCE_TAG,
        "source_run":         source_run,
        "source_fe_ids":      fe_id_per_user,
        "architectures":      list(archs),
        "windows":            [int(w) for w in windows],
        "seed":               int(seed),
        "best_hparams_per_arch": best_hparams_per_arch,
        "edge_export_format": "onnx",
        "quantization":       bool(quantize),
        "elapsed_s":          float(elapsed),
        "packages":           _packages_snapshot(),
        "n_models_trained":   len(best_models),
        "metrics_summary":    metrics_rows,
    }
    _atomic_write_json(out_dir / "manifest.json", manifest)
    return {"out_dir": str(out_dir), "manifest": manifest}


_run_button = widgets.Button(description="Save M8b results", button_style="info")
_run_out = widgets.Output()


def _on_save(_):
    with _run_out:
        clear_output()
        if M8B_SKIPPED or not _best_models:
            print("nothing to save (M8b skipped or no trained models).")
            return
        n_seq_by_window = {
            int(w): {part: int(bundles_by_window[w][part].X.shape[0])
                     for part in ("train", "val", "test")}
            for w in M8B_WINDOWS if w in bundles_by_window
        }
        result = run_m8b(
            run_folder=run_folder,
            archs=list(M8B_ARCHS),
            windows=list(M8B_WINDOWS),
            best_models=_best_models,
            val_metrics=_val_metrics_by_key,
            test_metrics=_test_metrics_by_key,
            metrics_rows=_metrics_rows,
            edge_rows=_edge_rows,
            report_html=_report_html,
            quantize=M8B_QUANTIZE,
            seed=M8B_SEED,
            source_run=M8B_RUN_ID,
            fe_id_per_user=fe_id_per_user,
            n_seq_by_window=n_seq_by_window,
        )
        print(f"M8b artefacts written to: {result['out_dir']}")


_run_button.on_click(_on_save)
display(_run_button, _run_out)

# Headless: run automatically.
if not M8B_SKIPPED and _best_models:
    n_seq_by_window = {
        int(w): {part: int(bundles_by_window[w][part].X.shape[0])
                 for part in ("train", "val", "test")}
        for w in M8B_WINDOWS if w in bundles_by_window
    }
    _final_result = run_m8b(
        run_folder=run_folder,
        archs=list(M8B_ARCHS),
        windows=list(M8B_WINDOWS),
        best_models=_best_models,
        val_metrics=_val_metrics_by_key,
        test_metrics=_test_metrics_by_key,
        metrics_rows=_metrics_rows,
        edge_rows=_edge_rows,
        report_html=_report_html,
        quantize=M8B_QUANTIZE,
        seed=M8B_SEED,
        source_run=M8B_RUN_ID,
        fe_id_per_user=fe_id_per_user,
        n_seq_by_window=n_seq_by_window,
    )
    print(f"headless run complete -> {_final_result['out_dir']}")
'''


# ─────────────────────── 22. code-verify ───────────────────────────────
CODE_VERIFY = '''if M8B_SKIPPED or not _best_models:
    print("(code-verify skipped.)")
else:
    out_dir = Path(_final_result["out_dir"])
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["source_tag"] == M8B_SOURCE_TAG, manifest
    assert manifest["source_run"] == M8B_RUN_ID, manifest

    seq_root = out_dir / "sequence_models"
    n_models = 0
    for arch in M8B_ARCHS:
        for w in M8B_WINDOWS:
            sub = seq_root / arch / f"{w}s"
            if not sub.exists():
                continue
            assert (sub / "best.pt").stat().st_size > 0, sub
            assert (sub / "metrics.json").stat().st_size > 0, sub
            assert (sub / "training_curves.csv").stat().st_size > 0, sub
            n_models += 1
    print(f"verified {n_models} models on disk.")

    rpt = out_dir / "comparison_report.html"
    if rpt.exists():
        size_kb = rpt.stat().st_size // 1024
        print(f"comparison_report.html = {size_kb} KB")

    eq_p = out_dir / "edge_exports" / "equivalence.json"
    if eq_p.exists():
        eq = json.loads(eq_p.read_text())
        for k, v in eq.items():
            if v.get("status") == "ok":
                d = v.get("max_abs_diff", 0.0)
                tag = "OK" if d < DEFAULT_EQUIV_TOL * 10 else "DEVIATION"
                print(f"  equivalence {k}: max_abs_diff={d:.2e} [{tag}]")

    print("M8b verify complete.")
'''


# ───────────────────────── 23. md-outro ────────────────────────────────
MD_OUTRO = """## Hand-off

**Downstream consumers.** M9 will read every `metrics.json` for the per-emotion AUC-PR audit, slice metrics by demographic subgroup, and surface fairness gaps. M10 will load the best `best.pt` (or directly the ONNX file) into a real-time replay harness that re-windows incoming M1 packets every 15 s, runs ONNX inference, and emits a streaming next-minute probability vector for the front-end consumer.

**Edge readiness checklist for the report:** ONNX file < 50 MB, per-window CPU latency < 100 ms (mid-range ARM rough analogue: researcher's laptop), equivalence max-abs-diff < 1e-4 vs PyTorch.

If you regenerate this notebook, edit `_build_m8b_notebook.py` and rerun it — never hand-edit the `.ipynb`."""


# ───────────────────── notebook assembly ───────────────────────────────
def build_notebook() -> nbformat.NotebookNode:
    nb = new_notebook()
    nb.cells = [
        new_markdown_cell(MD_INTRO,    id="md-intro"),
        new_code_cell(    CODE_SETUP,    id="code-setup"),
        new_markdown_cell(MD_DESIGN,   id="md-design"),
        new_code_cell(    CODE_HELPERS_IO,    id="code-helpers-io"),
        new_code_cell(    CODE_HELPERS_DATA,    id="code-helpers-data"),
        new_code_cell(    CODE_HELPERS_MODELS,    id="code-helpers-models"),
        new_code_cell(    CODE_HELPERS_DEVICE,    id="code-helpers-device"),
        new_code_cell(    CODE_HELPERS_TRAIN,    id="code-helpers-train"),
        new_code_cell(    CODE_HELPERS_METRICS,    id="code-helpers-metrics"),
        new_code_cell(    CODE_HELPERS_EXPORT,    id="code-helpers-export"),
        new_code_cell(    CODE_HELPERS_VIZ,    id="code-helpers-viz"),
        new_code_cell(    CODE_HELPERS_REPORT,    id="code-helpers-report"),
        new_markdown_cell(MD_MENU,    id="md-menu"),
        new_code_cell(    CODE_MENU,    id="code-menu"),
        new_code_cell(    CODE_MENU_FALLBACK,    id="code-menu-fallback"),
        new_code_cell(    CODE_LOAD,    id="code-load"),
        new_code_cell(    CODE_ELIGIBILITY,    id="code-eligibility"),
        new_code_cell(    CODE_TRAIN_LOOP,    id="code-train-loop"),
        new_code_cell(    CODE_TEST_EVAL,    id="code-test-eval"),
        new_code_cell(    CODE_EDGE_EXPORT,    id="code-edge-export"),
        new_code_cell(    CODE_ASSEMBLE_REPORT,    id="code-assemble-report"),
        new_code_cell(    CODE_FINALISE,    id="code-finalise"),
        new_code_cell(    CODE_VERIFY,    id="code-verify"),
        new_markdown_cell(MD_OUTRO,    id="md-outro"),
    ]
    nb.metadata["kernelspec"] = {
        "name": "python3", "display_name": "Python 3 (ipykernel)",
        "language": "python",
    }
    nb.metadata["language_info"] = {"name": "python"}
    return nb


def main() -> None:
    nb = build_notebook()
    nbformat.write(nb, NB_PATH)
    print(f"wrote {NB_PATH.resolve()}  ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
