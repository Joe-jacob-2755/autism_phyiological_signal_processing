"""Three adapters that produce a `RunBundle`.

  from_run_id(run_id)        — open an existing RUN-* on disk
  from_synthetic(...)        — generate via M2, then open
  from_fresh_csvs(input_dir) — wrap a folder of {EDA,...}.csv files

Once a bundle exists, every downstream module accepts it identically.
"""
from __future__ import annotations

from pathlib import Path

from backend.core.paths import RUNS_ROOT, resolve_latest_run
from backend.ingest.bundle import RunBundle, UserRef


# ─── from_run_id ────────────────────────────────────────────────────────


def from_run_id(run_id: str | None = None,
                *, runs_root: Path | None = None) -> RunBundle:
    """Open an existing RUN-* folder. If `run_id` is None, uses the latest.

    Discovers per-user folders, M3 annotations (if any), M6 preprocessed
    overlays (if any), latest M7 features (if any), and detects whether
    labels are present.
    """
    root = runs_root or RUNS_ROOT
    if run_id is None:
        latest = resolve_latest_run(root)
        if latest is None:
            raise FileNotFoundError(f"No RUN-* under {root}")
        run_root = latest
        run_id = latest.name
    else:
        run_root = root / run_id
        if not run_root.exists():
            raise FileNotFoundError(run_root)

    users = _discover_users(run_root)
    has_labels = (run_root / "events.csv").exists() or (run_root / "events_m3.csv").exists()
    return RunBundle(run_id=run_id, run_root=run_root, source="run_id",
                     users=users, has_labels=has_labels)


# ─── from_synthetic ─────────────────────────────────────────────────────


def from_synthetic(
    *,
    n_users: int = 15,
    duration_s: int = 1800,
    events_per_user: int = 12,
    event_duration_s: int = 30,
    seed: int = 42,
    annotated: bool = True,
    runs_root: Path | None = None,
) -> RunBundle:
    """Generate a fresh synthetic run via M2, then return a bundle for it.

    Calls the M2 notebook headlessly with the given parameters (M2 has no
    builder yet, so we still go via nbclient for now). Once M2 is lifted to
    a pure function, this will be a direct call.
    """
    root = runs_root or RUNS_ROOT
    runs_before = _snapshot_runs(root)

    _run_m2_notebook(
        n_users=n_users,
        duration_s=duration_s,
        events_per_user=events_per_user,
        event_duration_s=event_duration_s,
        seed=seed,
        annotated=annotated,
    )

    runs_after = _snapshot_runs(root)
    new_runs = sorted(runs_after - runs_before)
    if not new_runs:
        raise RuntimeError("M2 did not produce a new RUN-* directory")
    new_run_id = new_runs[-1]
    return from_run_id(new_run_id, runs_root=root)


# ─── from_fresh_csvs ────────────────────────────────────────────────────


def from_fresh_csvs(input_dir: Path) -> RunBundle:
    """Wrap a folder of fresh user-* subfolders as a (label-less) RunBundle.

    Each `<input_dir>/user_<id>/` must contain at least one of {EDA, BVP,
    IBI, ST, ACC, RR}.csv. The bundle's run_root points at `input_dir`,
    which means downstream modules write their artefacts there too — be
    careful where you point this in production.
    """
    input_dir = Path(input_dir).resolve()
    if not input_dir.exists():
        raise FileNotFoundError(input_dir)
    users = _discover_users(input_dir)
    if not users:
        raise ValueError(f"No user_* subfolders found under {input_dir}")
    # Use the parent dir's name as a synthetic run_id (or fall back to a constant).
    return RunBundle(run_id=input_dir.name, run_root=input_dir,
                     source="fresh_csvs", users=users, has_labels=False)


# ─── internals ──────────────────────────────────────────────────────────


def _snapshot_runs(root: Path) -> set[str]:
    if not root.exists():
        return set()
    return {p.name for p in root.iterdir()
            if p.is_dir() and p.name.startswith("RUN-")}


def _discover_users(run_root: Path) -> list[UserRef]:
    """Walk a RUN-* directory and build UserRef entries for every user_*."""
    users: list[UserRef] = []
    if not run_root.exists():
        return users
    for child in sorted(run_root.iterdir()):
        if not (child.is_dir() and child.name.startswith("user_")):
            continue
        annotated_dir = child / "annotated" if (child / "annotated").exists() else None
        preprocessed_dir = child / "preprocessed" if (child / "preprocessed").exists() else None
        # Latest FE-*
        features_dir = None
        fe_root = child / "features"
        if fe_root.exists():
            fe_cands = [p for p in fe_root.iterdir()
                        if p.is_dir() and p.name.startswith("FE-")]
            if fe_cands:
                features_dir = max(fe_cands, key=lambda p: p.stat().st_mtime)
        # has_labels: any signal csv contains a 'target_label' column
        # (cheap heuristic — just check combined.csv if it exists)
        has_labels = False
        cmb = child / "combined.csv"
        if cmb.exists():
            try:
                with cmb.open("r", encoding="utf-8") as f:
                    header = f.readline().strip().split(",")
                has_labels = "target_label" in header
            except Exception:
                pass

        users.append(UserRef(
            user_id=child.name,
            user_root=child,
            raw_csv_dir=child,
            annotated_dir=annotated_dir,
            preprocessed_dir=preprocessed_dir,
            features_dir=features_dir,
            has_labels=has_labels,
        ))
    return users


def _run_m2_notebook(*, n_users: int, duration_s: int,
                     events_per_user: int, event_duration_s: int,
                     seed: int, annotated: bool) -> None:
    """Headless M2 invocation (M2 has no builder yet — nbclient path).

    Future-proof: when M2's `run_m2(...)` lands as a pure function in
    `backend.m2.run`, replace this body with a direct call.
    """
    import copy
    import nbformat
    from nbclient import NotebookClient
    from nbformat.v4 import new_code_cell

    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "02_M2_signal_generation.ipynb"
    if not nb_path.exists():
        raise FileNotFoundError(nb_path)
    nb = nbformat.read(nb_path, as_version=4)

    # Mirrors the override in `_research_agent.py:_override_m2()` — must
    # also define `M2_DEMOG_RESOLVERS` because the menu-fallback (which
    # would set it) only runs when `M2_MODE is None`, and we set it.
    override = (
        f'M2_MODE = {"annotated" if annotated else "run"!r}\n'
        f'M2_IS_ANNOTATED = {bool(annotated)}\n'
        f'M2_N_USERS = {int(n_users)}\n'
        f'M2_DURATION_S = {int(duration_s)}\n'
        f'M2_EVENTS_PER_USER = {int(events_per_user)}\n'
        f'M2_EVENT_DURATION_S = {int(event_duration_s)}\n'
        f'M2_SEED = {int(seed)}\n'
        f'\n'
        f'def _default_age_resolver(n, rng):\n'
        f'    return [int(x) for x in rng.integers(5, 16, size=n)]\n'
        f'\n'
        f'def _make_random_resolver(options, weights):\n'
        f'    def _resolver(n, rng):\n'
        f'        return list(rng.choice(options, size=n, p=weights))\n'
        f'    return _resolver\n'
        f'\n'
        f'M2_DEMOG_RESOLVERS = {{\n'
        f'    "age":           _default_age_resolver,\n'
        f'    "gender":        _make_random_resolver(GENDER_OPTIONS,    GENDER_WEIGHTS),\n'
        f'    "ethnicity":     _make_random_resolver(ETHNICITY_OPTIONS, ETHNICITY_WEIGHTS),\n'
        f'    "severity":      _make_random_resolver(SEVERITY_OPTIONS,  SEVERITY_WEIGHTS),\n'
        f'    "communication": _make_random_resolver(COMM_OPTIONS,      COMM_WEIGHTS),\n'
        f'}}\n'
        f'print(f"M2 OVERRIDE: {{M2_N_USERS}}u x {{M2_DURATION_S}}s annotated={{M2_IS_ANNOTATED}}")\n'
    )

    # Inject override after `code-menu`.
    after_idx = next(
        i for i, c in enumerate(nb.cells)
        if c.cell_type == "code" and c.id == "code-menu"
    ) + 1
    nb.cells.insert(after_idx, new_code_cell(override, id="code-test-override"))

    client = NotebookClient(
        copy.deepcopy(nb), timeout=3600, kernel_name="python3",
        allow_errors=False,
        resources={"metadata": {"path": str(nb_path.parent.parent)}},
    )
    client.execute()
