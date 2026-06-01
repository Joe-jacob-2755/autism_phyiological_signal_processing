"""Part 2 of the M5 EDA notebook one-shot builder.

Imports `main_part1` from `_build_m5_notebook.py` for cells 1-13, defines
the remaining cells 14-28 (analysis sections + finalise + verify), then
writes `05_M5_eda.ipynb`.

Run:  python backend/notebooks/_build_m5_notebook_part2.py

Removed once the notebook builds and runs cleanly headless.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

_HERE = Path(__file__).parent
_PART1_PATH = _HERE / "_build_m5_notebook.py"
_NB_PATH = _HERE / "05_M5_eda.ipynb"

_spec = importlib.util.spec_from_file_location("_build_m5_notebook_part1", _PART1_PATH)
_part1 = importlib.util.module_from_spec(_spec)
sys.modules["_build_m5_notebook_part1"] = _part1
# Avoid running the __main__ block by patching __name__.
_part1.__name__ = "_build_m5_notebook_part1"
_spec.loader.exec_module(_part1)
main_part1 = _part1.main_part1


# ─────────────────────── 14. md-descriptive ────────────────────────────
MD_DESCRIPTIVE = """## 4. Section A — Univariate / Descriptive

For every numeric signal we compute robust + classical statistics whole-run, per-user, per-emotion (event windows only), and per-demographic. We also audit:

- **Label balance** — count, total duration, rate per emotion. Chi² vs uniform tells us whether one class will dominate downstream models.
- **Signal validity** — share of samples inside CLAUDE.md's physiological spec range; longest NaN run; sample-rate consistency.
- **Demographic balance** — observed vs CLAUDE.md target proportions for gender / communication / severity. χ² + Cramér's V."""

# ────────────────────── 15. code-descriptive ───────────────────────────
CODE_DESCRIPTIVE = '''if M5_SKIPPED:
    print("(code-descriptive skipped — M5 not running.)")
    descriptive = {}
    label_counts = {}
    label_balance_df = pd.DataFrame()
    demographic_balance_df = pd.DataFrame()
    demographic_obs = {}
    demographic_chi = {}
    event_index_df = pd.DataFrame()
else:
    descriptive = {"per_signal": {}, "per_user": {}, "per_emotion": {},
                   "per_demographic": {}, "validity": {}}

    # ── A1: per-signal whole-run summary (concatenate users) ──────────
    for sig in COMBINED_NUMERIC_SIGNALS:
        col = SIGNAL_COLUMN[sig]
        chunks = [df[col] for df in combined_by_user.values() if col in df.columns]
        if not chunks:
            continue
        s = pd.concat(chunks, ignore_index=True)
        descriptive["per_signal"][sig] = summarise(s, unit=SIGNAL_SPECS[sig]["unit"])

    # ── A2: per-user × per-signal ────────────────────────────────────
    for uid, df in combined_by_user.items():
        descriptive["per_user"][uid] = {}
        for sig in COMBINED_NUMERIC_SIGNALS:
            col = SIGNAL_COLUMN[sig]
            if col in df.columns:
                descriptive["per_user"][uid][sig] = summarise(
                    df[col], unit=SIGNAL_SPECS[sig]["unit"])

    # ── Build event_index_df + per-emotion event window samples ───────
    event_rows = []
    samples_by_emotion: dict[str, dict[str, list[float]]] = {}
    for _, ev in events_df.iterrows():
        uid = ev["user_id"]
        if uid not in combined_by_user:
            continue
        df = combined_by_user[uid]
        s, e = float(ev["start_s"]), float(ev["end_s"])
        mask = (df["timestamp_s"] >= s) & (df["timestamp_s"] <= e)
        event_rows.append({
            "user_id": uid, "event_id": ev.get("event_id", ""),
            "emotion": ev["emotion"], "start_s": s, "end_s": e,
            "duration_s": e - s,
        })
        emo = ev["emotion"]
        bucket = samples_by_emotion.setdefault(emo, {sig: [] for sig in COMBINED_NUMERIC_SIGNALS})
        for sig in COMBINED_NUMERIC_SIGNALS:
            col = SIGNAL_COLUMN[sig]
            if col in df.columns:
                bucket[sig].extend(df.loc[mask, col].dropna().tolist())
    event_index_df = pd.DataFrame(event_rows)

    # ── A3: per-emotion × per-signal (event windows only) ─────────────
    for emo, by_sig in samples_by_emotion.items():
        descriptive["per_emotion"][emo] = {
            sig: summarise(pd.Series(vals), unit=SIGNAL_SPECS[sig]["unit"])
            for sig, vals in by_sig.items()
        }

    # ── A4: per-demographic × per-signal ─────────────────────────────
    if not participants_df.empty:
        for field in ("severity", "communication", "gender"):
            if field not in participants_df.columns:
                continue
            descriptive["per_demographic"][field] = {}
            for level, sub in participants_df.groupby(field):
                uids = sub["user_id"].tolist()
                descriptive["per_demographic"][field][level] = {}
                for sig in COMBINED_NUMERIC_SIGNALS:
                    col = SIGNAL_COLUMN[sig]
                    chunks = [combined_by_user[u][col]
                              for u in uids
                              if u in combined_by_user and col in combined_by_user[u].columns]
                    if not chunks:
                        continue
                    s = pd.concat(chunks, ignore_index=True)
                    descriptive["per_demographic"][field][level][sig] = summarise(
                        s, unit=SIGNAL_SPECS[sig]["unit"])

    # ── A5: label balance ────────────────────────────────────────────
    label_counts = events_df["emotion"].value_counts().to_dict() if not events_df.empty else {}
    rows = []
    for uid, sub in events_df.groupby("user_id") if not events_df.empty else []:
        for emo, evs in sub.groupby("emotion"):
            rows.append({
                "user_id": uid, "emotion": emo,
                "n_events": int(len(evs)),
                "total_duration_s": float((evs["end_s"] - evs["start_s"]).sum()),
            })
    label_balance_df = pd.DataFrame(rows)

    # ── A6: signal validity per signal/user ──────────────────────────
    for uid, df in combined_by_user.items():
        descriptive["validity"][uid] = {}
        for sig in COMBINED_NUMERIC_SIGNALS:
            col = SIGNAL_COLUMN[sig]
            spec = SIGNAL_SPECS[sig]
            if col not in df.columns:
                continue
            x = df[col].to_numpy(dtype=float)
            in_spec = (x >= spec["min"]) & (x <= spec["max"])
            n_valid = int(np.sum(in_spec & ~np.isnan(x)))
            n_total = int(x.size)
            isnan = np.isnan(x).astype(int)
            run_lengths = []
            cur = 0
            for v in isnan:
                if v: cur += 1
                else:
                    if cur > 0: run_lengths.append(cur)
                    cur = 0
            if cur > 0: run_lengths.append(cur)
            longest_nan = max(run_lengths) if run_lengths else 0
            descriptive["validity"][uid][sig] = {
                "pct_in_spec":   md(100.0 * n_valid / n_total if n_total else 0.0,
                                    f"{100.0 * n_valid / n_total if n_total else 0:.2f}%"),
                "longest_nan":   md(longest_nan),
                "n_total":       md(n_total),
            }

    # ── A7: demographic balance vs CLAUDE.md targets ─────────────────
    demographic_obs = {}
    demographic_chi = {}
    for field, target in DEMOGRAPHIC_TARGETS.items():
        if participants_df.empty or field not in participants_df.columns:
            continue
        counts = participants_df[field].value_counts().to_dict()
        n = sum(counts.values())
        demographic_obs[field] = {k: counts.get(k, 0) / n for k in target.keys()}
        demographic_chi[field] = chi2_uniform({k: counts.get(k, 0) for k in target.keys()})
    if demographic_obs:
        rows = []
        for field, obs in demographic_obs.items():
            for level, p in obs.items():
                rows.append({
                    "field": field, "level": level,
                    "observed": p,
                    "target": DEMOGRAPHIC_TARGETS[field].get(level, 0.0),
                })
        demographic_balance_df = pd.DataFrame(rows)
    else:
        demographic_balance_df = pd.DataFrame()

    print(f"descriptive: {len(descriptive['per_signal'])} signals, "
          f"{len(descriptive['per_user'])} users, "
          f"{len(descriptive['per_emotion'])} emotions, "
          f"{len(event_index_df)} events.")
'''

# ─────────────────────── 16. md-bivariate ──────────────────────────────
MD_BIVARIATE = """## 5. Section B — Bivariate

For every signal we test whether emotion class affects its distribution. We use **Kruskal–Wallis** to detect any difference across emotions, then **pairwise Mann–Whitney U** for which emotions differ — with **Benjamini–Hochberg FDR correction** so the family-wise q-values are honest. Effect sizes (rank-biserial r, Cliff's δ, eta²) are reported alongside p-values per Principle 6 of CLAUDE.md.

For demographics we use KS two-sample (more conservative than MWU on continuous physiology). For emotion-to-emotion structure we look at sequential transitions (Sankey-friendly) and overall co-occurrence."""

# ────────────────────── 17. code-bivariate ─────────────────────────────
CODE_BIVARIATE = '''if M5_SKIPPED:
    print("(code-bivariate skipped — M5 not running.)")
    bivariate = {}
    correlations = {}
    transition_counts = {}
else:
    bivariate = {"signal_x_emotion": {}, "signal_x_demographic": {},
                 "emotion_transitions": {}, "duration_x_emotion": {}}

    # ── B1: signal × signal (Pearson + Spearman matrix) ─────────────
    cat = pd.concat([df[[c for c in df.columns if c in [SIGNAL_COLUMN[s] for s in COMBINED_NUMERIC_SIGNALS]]]
                     for df in combined_by_user.values()],
                    ignore_index=True)
    cat = cat.rename(columns={v: k for k, v in SIGNAL_COLUMN.items() if k in COMBINED_NUMERIC_SIGNALS})
    cat = cat[[c for c in COMBINED_NUMERIC_SIGNALS if c in cat.columns]]
    pearson_df = cat.corr(method="pearson")
    spearman_df = cat.corr(method="spearman")
    correlations = {
        "pearson":  {a: {b: md(float(pearson_df.loc[a, b])) for b in pearson_df.columns}
                     for a in pearson_df.index},
        "spearman": {a: {b: md(float(spearman_df.loc[a, b])) for b in spearman_df.columns}
                     for a in spearman_df.index},
    }

    # ── B2: signal × emotion ─────────────────────────────────────────
    for sig in COMBINED_NUMERIC_SIGNALS:
        groups = {emo: np.asarray(samples_by_emotion[emo][sig], dtype=float)
                  for emo in samples_by_emotion
                  if sig in samples_by_emotion[emo]}
        groups = {k: v for k, v in groups.items() if v.size >= 3}
        if len(groups) < 2:
            continue
        kw = kw_per_signal(groups)
        try:
            _, levene_p = ss.levene(*groups.values(), center="median")
        except Exception:
            levene_p = float("nan")
        bivariate["signal_x_emotion"][sig] = {
            "kw": kw,
            "levene_p": md(float(levene_p), display=_fmt_pvalue(float(levene_p))),
            "pairwise": mwu_pairwise_with_fdr(groups),
        }

    # ── B3: signal × demographic (KS pairwise) ──────────────────────
    if not participants_df.empty:
        for field in ("severity", "communication", "gender"):
            if field not in participants_df.columns:
                continue
            bivariate["signal_x_demographic"][field] = {}
            level_to_uids = participants_df.groupby(field)["user_id"].apply(list).to_dict()
            for sig in COMBINED_NUMERIC_SIGNALS:
                col = SIGNAL_COLUMN[sig]
                groups = {}
                for level, uids in level_to_uids.items():
                    chunks = [combined_by_user[u][col].dropna().to_numpy()
                              for u in uids
                              if u in combined_by_user and col in combined_by_user[u].columns]
                    if chunks:
                        groups[level] = np.concatenate(chunks)
                if len(groups) >= 2:
                    bivariate["signal_x_demographic"][field][sig] = ks_pairwise(groups)

    # ── B4: emotion → emotion transitions ───────────────────────────
    transition_counts: dict[tuple[str, str], int] = {}
    for uid, sub in events_df.groupby("user_id") if not events_df.empty else []:
        order = sub.sort_values("start_s")["emotion"].tolist()
        for a, b in zip(order[:-1], order[1:]):
            transition_counts[(a, b)] = transition_counts.get((a, b), 0) + 1
    bivariate["emotion_transitions"] = {
        f"{a}->{b}": int(c) for (a, b), c in transition_counts.items()
    }

    # ── B5: duration × emotion (KW) ─────────────────────────────────
    if not events_df.empty:
        dur_groups = {emo: (sub["end_s"] - sub["start_s"]).to_numpy()
                      for emo, sub in events_df.groupby("emotion")}
        dur_groups = {k: v for k, v in dur_groups.items() if v.size >= 3}
        if len(dur_groups) >= 2:
            bivariate["duration_x_emotion"] = kw_per_signal(dur_groups)

    print(f"bivariate: {len(bivariate['signal_x_emotion'])} signal×emotion KW tests; "
          f"{sum(len(v) for v in bivariate['signal_x_demographic'].values())} demographic comparisons; "
          f"{len(transition_counts)} unique emotion transitions.")
'''

# ─────────────────────── 18. md-multivariate ───────────────────────────
MD_MULTIVARIATE = """## 6. Section C — Multivariate

We project per-event window-mean vectors (one row per event, one column per signal) into 2D via:

- **PCA** — linear, captures the directions of greatest variance. Loadings tell us which signals are doing the discriminating.
- **t-SNE** — non-linear, emphasises local cluster structure. Useful when emotions form non-convex blobs in feature space. Toggle off (`M5_ENABLE_TSNE = False`) on very small fixtures.

**Centroid-distance heatmap** in standardised space gives a quick read on how separable each emotion pair actually is."""

# ────────────────────── 19. code-multivariate ──────────────────────────
CODE_MULTIVARIATE = '''if M5_SKIPPED:
    print("(code-multivariate skipped — M5 not running.)")
    pca_result = None
    tsne_result = None
    centroid_distance = pd.DataFrame()
else:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    rows = []
    labels = []
    hovers = []
    for _, ev in event_index_df.iterrows():
        uid = ev["user_id"]
        df = combined_by_user.get(uid)
        if df is None:
            continue
        mask = (df["timestamp_s"] >= ev["start_s"]) & (df["timestamp_s"] <= ev["end_s"])
        feat = []
        for sig in COMBINED_NUMERIC_SIGNALS:
            col = SIGNAL_COLUMN[sig]
            v = float(df.loc[mask, col].mean()) if col in df.columns else float("nan")
            feat.append(v)
        rows.append(feat)
        labels.append(ev["emotion"])
        hovers.append(f"{uid} | {ev['emotion']} | {ev['start_s']:.1f}-{ev['end_s']:.1f}s")
    feat_arr = np.array(rows, dtype=float)
    valid = ~np.any(np.isnan(feat_arr), axis=1)
    feat_arr = feat_arr[valid]
    labels = [l for l, v in zip(labels, valid) if v]
    hovers = [h for h, v in zip(hovers, valid) if v]

    pca_result = None
    tsne_result = None
    if feat_arr.shape[0] >= 3 and feat_arr.shape[1] >= 2:
        scaled = StandardScaler().fit_transform(feat_arr)
        pca = PCA(n_components=2, random_state=M5_SEED)
        scores = pca.fit_transform(scaled)
        pca_result = {
            "scores": scores, "labels": labels,
            "explained": pca.explained_variance_ratio_,
            "loadings": pca.components_,
        }
        if M5_ENABLE_TSNE and feat_arr.shape[0] >= 5:
            try:
                perp = max(2, min(30, (feat_arr.shape[0] - 1) // 3))
                tsne = TSNE(n_components=2, random_state=M5_SEED,
                            perplexity=perp, init="pca", learning_rate="auto")
                emb = tsne.fit_transform(scaled)
                tsne_result = {"emb": emb, "labels": labels, "hovers": hovers}
            except Exception as e:
                print(f"t-SNE failed: {e}")

    # Per-emotion centroid distance in standardised feature space.
    if feat_arr.shape[0] >= 3:
        emo_to_rows = {}
        for emo, row in zip(labels, scaled):
            emo_to_rows.setdefault(emo, []).append(row)
        centroids = {emo: np.mean(rs, axis=0) for emo, rs in emo_to_rows.items()
                     if len(rs) >= 1}
        names = sorted(centroids)
        mat = np.zeros((len(names), len(names)))
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                mat[i, j] = float(np.linalg.norm(centroids[a] - centroids[b]))
        centroid_distance = pd.DataFrame(mat, index=names, columns=names)
    else:
        centroid_distance = pd.DataFrame()

    print(f"multivariate: PCA on {feat_arr.shape[0]} events × {feat_arr.shape[1]} feats; "
          f"t-SNE: {'on' if tsne_result is not None else 'off'}; "
          f"centroid matrix {centroid_distance.shape}.")
'''

# ─────────────────────── 20. md-temporal ───────────────────────────────
MD_TEMPORAL = """## 7. Section D — Temporal & Recovery

This section covers four classical temporal questions plus three recovery questions added on user request:

- **D1** event density across the session (per user histogram)
- **D2** drift — slope of a linear regression on `timestamp_s` per signal
- **D3** autocorrelation up to 60s lag
- **D4** Welch PSD per signal for spectral content

**Recovery dynamics** (per signal × per emotion × per user):

- **D5** Per-event return-to-baseline. Pre-event window (`W_pre = 30s`) defines a robust baseline (median + MAD). After `event_end` we walk a 5s rolling median and find the first time it stays inside `±1.5·MAD` for at least 10s. If no return within `W_post = 120s` we classify the event as `elevated_persistent`, `depressed_persistent`, `oscillating`, or `non_recovered`.
- **D6** Sustained shift. Late window (`event_end + 30..90s`) tested via Mann–Whitney U against the pre-event baseline samples. Effect size: rank-biserial r.
- **D7** Baseline-drift / re-baseline cadence. Sliding 5-min windows, gated by `|median − anchor| > k_drift·MAD_anchor` AND a Levene variance-equality rejection (p<0.05). Each trigger spawns a new anchor; the time between consecutive triggers is the **stationarity horizon** for that signal."""

# ────────────────────── 21. code-temporal ──────────────────────────────
CODE_TEMPORAL = '''import scipy.signal as sigp

# numpy emits "Mean of empty slice" / "All-NaN slice encountered" when a
# rolling slab has no valid data. We treat the resulting NaN as a valid
# "no recovery" signal downstream — silence the warning so the headless
# 5-notebook check stays clean.
warnings.filterwarnings("ignore", category=RuntimeWarning,
                        message="Mean of empty slice")
warnings.filterwarnings("ignore", category=RuntimeWarning,
                        message="All-NaN slice encountered")
warnings.filterwarnings("ignore", category=RuntimeWarning,
                        message="invalid value encountered")

if M5_SKIPPED:
    print("(code-temporal skipped — M5 not running.)")
    temporal = {}
    recovery_summary = {}
    recovery_emotion_summary = {}
    drift_summary = {}
    event_recovery_df = pd.DataFrame()
    baseline_drift_df = pd.DataFrame()
    psd_results = {}
else:
    temporal = {"drift_slope": {}, "autocorr": {}, "psd": {}}
    psd_results = {}

    # ── D2: drift slope (per user × per signal) ─────────────────────
    for uid, df in combined_by_user.items():
        temporal["drift_slope"][uid] = {}
        t = df["timestamp_s"].to_numpy(dtype=float)
        for sig in COMBINED_NUMERIC_SIGNALS:
            col = SIGNAL_COLUMN[sig]
            if col not in df.columns:
                continue
            y = df[col].to_numpy(dtype=float)
            mask = ~np.isnan(y)
            if mask.sum() < 10:
                continue
            slope, intercept = np.polyfit(t[mask], y[mask], 1)
            temporal["drift_slope"][uid][sig] = md(float(slope), f"{slope:.4e}/s")

    # ── D3: autocorr (run-level, signal-level) ──────────────────────
    for sig in COMBINED_NUMERIC_SIGNALS:
        col = SIGNAL_COLUMN[sig]
        chunks = [df[col].dropna().to_numpy() for df in combined_by_user.values() if col in df.columns]
        if not chunks:
            continue
        x = np.concatenate(chunks)
        if x.size < 64:
            continue
        x = x - np.mean(x)
        max_lag = min(60 * 64, x.size // 2)
        ac = np.array([float(np.corrcoef(x[:-k], x[k:])[0, 1])
                       for k in range(1, max_lag, max(1, max_lag // 60))])
        temporal["autocorr"][sig] = {"lag1": md(float(ac[0]) if ac.size else float("nan")),
                                     "lag10": md(float(ac[min(10, ac.size - 1)]) if ac.size else float("nan"))}

    # ── D4: Welch PSD per signal ────────────────────────────────────
    for sig in COMBINED_NUMERIC_SIGNALS:
        col = SIGNAL_COLUMN[sig]
        chunks = [df[col].dropna().to_numpy() for df in combined_by_user.values() if col in df.columns]
        if not chunks:
            continue
        x = np.concatenate(chunks)
        if x.size < 64:
            continue
        fs = 64.0  # combined.csv is at 64 Hz
        nper = min(256, x.size)
        try:
            f, P = sigp.welch(x, fs=fs, nperseg=nper)
            psd_results[sig] = (f, P)
            peak_idx = int(np.argmax(P))
            temporal["psd"][sig] = {
                "peak_hz":     md(float(f[peak_idx])),
                "peak_power":  md(float(P[peak_idx])),
            }
        except Exception:
            continue

    # ── D5/D6: per-event recovery + sustained shift ─────────────────
    rec_rows = []
    for _, ev in event_index_df.iterrows():
        uid = ev["user_id"]
        df = combined_by_user.get(uid)
        if df is None:
            continue
        t = df["timestamp_s"].to_numpy(dtype=float)
        for sig in COMBINED_NUMERIC_SIGNALS:
            col = SIGNAL_COLUMN[sig]
            if col not in df.columns:
                continue
            x = df[col].to_numpy(dtype=float)
            rec = recovery_time(t, x, ev["start_s"], ev["end_s"],
                                w_pre=DEFAULT_RECOVERY_W_PRE,
                                w_post=DEFAULT_RECOVERY_W_POST,
                                k=DEFAULT_RECOVERY_K)
            shift = sustained_shift(t, x, ev["end_s"],
                                    rec["baseline_pre"]["machine"],
                                    rec["mad_pre"]["machine"],
                                    late_window=DEFAULT_LATE_WINDOW,
                                    event_start=ev["start_s"])
            rec_rows.append({
                "user_id": uid, "event_id": ev.get("event_id", ""),
                "emotion": ev["emotion"], "signal": sig,
                "baseline_pre":    rec["baseline_pre"]["machine"],
                "mad_pre":         rec["mad_pre"]["machine"],
                "recovery_time_s": rec["recovery_time_s"]["machine"],
                "recovery_status": rec["recovery_status"]["machine"],
                "signed_effect":   rec["signed_effect"]["machine"],
                "late_shift":      shift["late_shift"]["machine"],
                "late_mwu_p":      shift["mwu_p"]["machine"],
                "late_effect_r":   shift["effect_size_r"]["machine"],
            })
    event_recovery_df = pd.DataFrame(rec_rows)

    # Aggregate per-user × per-signal.
    recovery_summary: dict = {}
    if not event_recovery_df.empty:
        for (uid, sig), grp in event_recovery_df.groupby(["user_id", "signal"]):
            n_total = int(len(grp))
            n_rec = int((grp["recovery_status"] == "recovered").sum())
            n_non = int(n_total - n_rec)
            mr = grp["recovery_time_s"].dropna()
            recovery_summary.setdefault(uid, {})[sig] = {
                "n_total":          md(n_total),
                "n_recovered":      md(n_rec),
                "n_non_recovered":  md(n_non),
                "median_recovery_s": md(float(mr.median()) if len(mr) else float("nan"),
                                        display=_fmt_metric(float(mr.median()) if len(mr) else float("nan"), "s")),
                "median_late_shift": md(float(grp["late_shift"].median())),
            }

    recovery_emotion_summary: dict = {}
    if not event_recovery_df.empty:
        for (emo, sig), grp in event_recovery_df.groupby(["emotion", "signal"]):
            mr = grp["recovery_time_s"].dropna()
            recovery_emotion_summary.setdefault(emo, {})[sig] = {
                "n_total":          md(int(len(grp))),
                "median_recovery_s": md(float(mr.median()) if len(mr) else float("nan"),
                                        display=_fmt_metric(float(mr.median()) if len(mr) else float("nan"), "s")),
                "median_late_shift": md(float(grp["late_shift"].median())),
            }

    # ── D7: baseline drift cadence ──────────────────────────────────
    drift_summary: dict = {}
    drift_rows = []
    for uid, df in combined_by_user.items():
        drift_summary[uid] = {}
        t = df["timestamp_s"].to_numpy(dtype=float)
        for sig in COMBINED_NUMERIC_SIGNALS:
            col = SIGNAL_COLUMN[sig]
            if col not in df.columns:
                continue
            x = df[col].to_numpy(dtype=float)
            bd = baseline_drift(t, x,
                                window_s=DEFAULT_DRIFT_WINDOW_S,
                                k_drift=DEFAULT_DRIFT_K,
                                levene_alpha=DEFAULT_DRIFT_LEVENE_ALPHA)
            drift_summary[uid][sig] = bd
            for r in bd["rebaselines"]:
                drift_rows.append({
                    "user_id": uid, "signal": sig,
                    "anchor_at_s":     r["anchor_at_s"]["machine"],
                    "rebaseline_at_s": r["rebaseline_at_s"]["machine"],
                    "horizon_s":       r["horizon_s"]["machine"],
                })
    baseline_drift_df = pd.DataFrame(drift_rows)

    print(f"temporal: drift slopes for {len(temporal['drift_slope'])} users; "
          f"PSD for {len(psd_results)} signals; "
          f"event_recovery rows: {len(event_recovery_df)}; "
          f"re-baseline events: {len(baseline_drift_df)}.")
'''

# ─────────────────────── 22. md-qualitative ────────────────────────────
MD_QUALITATIVE = """## 8. Section E — Qualitative narrative + quality flags

Auto-generated narrative cards translate the quantitative results into one-paragraph English summaries — per-user, per-emotion, run-level. Quality flags assign `info` / `warn` / `error` severity to specific issues (NaN%, label imbalance, poor recovery) with a recommended action."""

# ────────────────────── 23. code-qualitative ───────────────────────────
CODE_QUALITATIVE = '''if M5_SKIPPED:
    print("(code-qualitative skipped — M5 not running.)")
    user_narratives = {}
    emotion_narratives = {}
    run_narrative = ""
    flags = []
else:
    user_narratives = {}
    for u in eligible:
        uid = u["user_id"]
        n_events = int((events_df["user_id"] == uid).sum()) if not events_df.empty else 0
        user_narratives[uid] = narrative_per_user(
            uid, u.get("demographics", {}), descriptive,
            bivariate, recovery_summary, drift_summary, n_events,
        )

    emotion_narratives = {}
    for emo in label_counts:
        kw_for_emo = {sig: bivariate["signal_x_emotion"].get(sig, {}).get("kw", {})
                      for sig in COMBINED_NUMERIC_SIGNALS}
        kw_for_emo = {k: v for k, v in kw_for_emo.items() if v}
        n_users = events_df.loc[events_df["emotion"] == emo, "user_id"].nunique() \
                  if not events_df.empty else 0
        emotion_narratives[emo] = narrative_per_emotion(
            emo, int(label_counts[emo]), int(n_users), kw_for_emo,
            recovery_emotion_summary,
        )

    flags = quality_flags(descriptive, label_counts, recovery_summary, len(eligible))
    label_balance_chi = chi2_uniform(label_counts) if label_counts else {"p": md(float("nan"))}
    run_narrative = narrative_run(
        len(eligible), int(events_df.shape[0]),
        label_balance_chi, flags, split_manifest,
    )
    print(run_narrative)
    for f in flags[:5]:
        print(f"[{f['severity']:5s}] {f['code']:30s} {f['message']}")
'''

# ─────────────────────── 24. md-tests ──────────────────────────────────
MD_TESTS = """## 9. Section F — Statistical-test catalogue

Every test M5 runs is collected into one master table sorted by absolute effect size. Each row carries the test name, scope, statistic, p-value, FDR-corrected q-value (when applicable), and a categorical effect-size label (small / medium / large)."""

# ────────────────────── 25. code-tests ─────────────────────────────────
CODE_TESTS = '''def _label_effect(value: float, kind: str) -> str:
    v = abs(value) if value == value else 0.0
    if kind == "r":  # rank-biserial / Pearson r
        return "large" if v >= 0.5 else ("medium" if v >= 0.3 else ("small" if v >= 0.1 else "negligible"))
    if kind == "eta2":
        return "large" if v >= 0.14 else ("medium" if v >= 0.06 else ("small" if v >= 0.01 else "negligible"))
    if kind == "delta":
        return "large" if v >= 0.474 else ("medium" if v >= 0.33 else ("small" if v >= 0.147 else "negligible"))
    return "—"


if M5_SKIPPED:
    print("(code-tests skipped — M5 not running.)")
    tests_df = pd.DataFrame()
else:
    rows = []
    # KW (signal × emotion).
    for sig, payload in bivariate.get("signal_x_emotion", {}).items():
        kw = payload.get("kw", {})
        eta = kw.get("eta_squared", {}).get("machine", float("nan"))
        rows.append({
            "test": "KW", "scope": f"{sig} ~ emotion",
            "statistic": kw.get("H", {}).get("machine", float("nan")),
            "p":  kw.get("p", {}).get("machine", float("nan")),
            "q":  float("nan"),
            "effect_size": eta, "effect_label": _label_effect(eta, "eta2"),
        })
        # Pairwise MWU.
        for r in payload.get("pairwise", []):
            es = r["effect_size_r"]["machine"]
            rows.append({
                "test": "MWU", "scope": f"{sig}: {r['a']} vs {r['b']}",
                "statistic": r["U"]["machine"],
                "p":  r["p"]["machine"], "q": r["q"]["machine"],
                "effect_size": es, "effect_label": _label_effect(es, "r"),
            })
    # KS (signal × demographic).
    for field, by_sig in bivariate.get("signal_x_demographic", {}).items():
        for sig, pairs in by_sig.items():
            for r in pairs:
                d = r["cliffs_delta"]["machine"]
                rows.append({
                    "test": "KS", "scope": f"{sig} ~ {field}: {r['a']} vs {r['b']}",
                    "statistic": r["D"]["machine"],
                    "p":  r["p"]["machine"], "q": float("nan"),
                    "effect_size": d, "effect_label": _label_effect(d, "delta"),
                })
    # Pearson correlations between signals.
    for a, by in correlations.get("pearson", {}).items():
        for b, dual in by.items():
            if a >= b:
                continue
            r = dual["machine"]
            rows.append({
                "test": "Pearson", "scope": f"{a} × {b}",
                "statistic": r, "p": float("nan"), "q": float("nan"),
                "effect_size": r, "effect_label": _label_effect(r, "r"),
            })
    tests_df = pd.DataFrame(rows)
    if not tests_df.empty:
        tests_df = tests_df.sort_values(by="effect_size",
                                        key=lambda s: s.abs().fillna(0),
                                        ascending=False).reset_index(drop=True)
    print(f"tests catalogue: {len(tests_df)} rows.")
'''

# ─────────────────────── 26. md-report ─────────────────────────────────
MD_REPORT = """## 10. Section finalise — write the EDA report to disk

`run_eda(...)` is a pure function (no widgets) that takes the analysis dicts gathered above plus a config tuple, builds the figures, renders the HTML report, and atomically writes:

- `manifest.json` with `source_tag = "m5_v1"`, `source_run`, eligible users, packages, seed
- `report.html`
- `stats/{descriptive,bivariate,correlations,temporal,recovery,quality_flags}.json`
- `tables/{label_balance,demographic_balance,per_user_summary,event_index,event_recovery,baseline_drift}.csv`
- `figures/*.html` standalone for every interactive chart

In headless mode this cell auto-calls `run_eda()`. In interactive mode the researcher clicks "Save EDA report"."""

# ────────────────────── 27. code-finalise ──────────────────────────────
CODE_FINALISE = '''import sys
import time

def _auto_eda_id(eda_root: Path) -> str:
    eda_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    n = 1
    while (eda_root / f"EDA-{stamp}-{n:04d}").exists():
        n += 1
    return f"EDA-{stamp}-{n:04d}"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_csv(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, default=str))


def run_eda(*, run_folder: Path, eligible: list, descriptive: dict,
            bivariate: dict, correlations: dict, temporal: dict,
            event_recovery_df: pd.DataFrame, baseline_drift_df: pd.DataFrame,
            recovery_summary: dict, drift_summary: dict,
            label_balance_df: pd.DataFrame, demographic_balance_df: pd.DataFrame,
            event_index_df: pd.DataFrame, label_counts: dict,
            demographic_obs: dict, demographic_chi: dict,
            tests_df: pd.DataFrame, flags: list,
            user_narratives: dict, emotion_narratives: dict,
            run_narrative: str, combined_by_user: dict,
            events_df: pd.DataFrame, transition_counts: dict,
            pca_result, tsne_result, psd_results: dict,
            split_manifest: dict | None, seed: int,
            enable_tsne: bool) -> dict:
    """Pure entry point: builds figures, renders report, writes everything to disk.

    Returns the manifest dict that was written.
    """
    eda_root = run_folder / "eda"
    eda_id = _auto_eda_id(eda_root)
    out_dir = eda_root / eda_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stats").mkdir(exist_ok=True)
    (out_dir / "tables").mkdir(exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)
    started = time.time()

    # ── tables ───────────────────────────────────────────────────────
    _atomic_write_csv(out_dir / "tables" / "label_balance.csv", label_balance_df)
    _atomic_write_csv(out_dir / "tables" / "demographic_balance.csv", demographic_balance_df)
    _atomic_write_csv(out_dir / "tables" / "event_index.csv", event_index_df)
    _atomic_write_csv(out_dir / "tables" / "event_recovery.csv", event_recovery_df)
    _atomic_write_csv(out_dir / "tables" / "baseline_drift.csv", baseline_drift_df)
    pu_rows = []
    for u in eligible:
        uid = u["user_id"]
        n_ev = int((events_df["user_id"] == uid).sum()) if not events_df.empty else 0
        pu_rows.append({
            "user_id": uid, "duration_s": u["duration_s"],
            "n_events": n_ev,
            "is_annotated": True,
        })
    _atomic_write_csv(out_dir / "tables" / "per_user_summary.csv", pd.DataFrame(pu_rows))

    # ── stats JSON files ─────────────────────────────────────────────
    _atomic_write_json(out_dir / "stats" / "descriptive.json", descriptive)
    _atomic_write_json(out_dir / "stats" / "bivariate.json", bivariate)
    _atomic_write_json(out_dir / "stats" / "correlations.json", correlations)
    _atomic_write_json(out_dir / "stats" / "temporal.json", temporal)
    _atomic_write_json(out_dir / "stats" / "recovery.json", {
        "per_user_signal":     recovery_summary,
        "per_emotion_signal":  recovery_emotion_summary,
        "per_user_drift":      drift_summary,
    })
    _atomic_write_json(out_dir / "stats" / "quality_flags.json", flags)

    # ── figures (build then dump standalone + collect divs) ─────────
    fig_divs: dict[str, str] = {}

    # Per-signal box+violin / KDE.
    fig_box_violins: dict[str, str] = {}
    fig_kdes: dict[str, str] = {}
    fig_psds: dict[str, str] = {}
    fig_recovery_cdfs: dict[str, str] = {}
    for sig in COMBINED_NUMERIC_SIGNALS:
        if samples_by_emotion:
            grp = {emo: np.asarray(samples_by_emotion[emo].get(sig, []), dtype=float)
                   for emo in samples_by_emotion}
            grp = {k: v for k, v in grp.items() if v.size}
            if grp:
                fb = fig_box_violin(grp, sig)
                fk = fig_kde(grp, sig)
                fig_box_violins[sig] = fig_to_div(fb)
                fig_kdes[sig] = fig_to_div(fk)
                fig_save_standalone(fb, out_dir / "figures" / f"box_{sig}.html")
                fig_save_standalone(fk, out_dir / "figures" / f"kde_{sig}.html")
        if sig in psd_results:
            f, P = psd_results[sig]
            fp = fig_psd(f, P, sig)
            fig_psds[sig] = fig_to_div(fp)
            fig_save_standalone(fp, out_dir / "figures" / f"psd_{sig}.html")
        if not event_recovery_df.empty and (event_recovery_df["signal"] == sig).any():
            fc = fig_recovery_cdf(event_recovery_df, sig)
            fig_recovery_cdfs[sig] = fig_to_div(fc)
            fig_save_standalone(fc, out_dir / "figures" / f"recovery_cdf_{sig}.html")

    # Correlation heatmap.
    pearson_df = pd.DataFrame(
        [[correlations["pearson"][a][b]["machine"] for b in correlations["pearson"][a]]
         for a in correlations["pearson"]],
        index=list(correlations["pearson"]),
        columns=list(correlations["pearson"][next(iter(correlations["pearson"]))]),
    ) if correlations.get("pearson") else pd.DataFrame()
    spearman_df = pd.DataFrame(
        [[correlations["spearman"][a][b]["machine"] for b in correlations["spearman"][a]]
         for a in correlations["spearman"]],
        index=list(correlations["spearman"]),
        columns=list(correlations["spearman"][next(iter(correlations["spearman"]))]),
    ) if correlations.get("spearman") else pd.DataFrame()
    if not pearson_df.empty:
        fch = fig_corr_heatmap(pearson_df, spearman_df)
        fig_corr_heatmap_div = fig_to_div(fch)
        fig_save_standalone(fch, out_dir / "figures" / "correlation_heatmap.html")
    else:
        fig_corr_heatmap_div = "<p class='muted'>(no correlation data)</p>"

    # Sankey of emotion transitions.
    if transition_counts:
        fsa = fig_sankey(transition_counts)
        fig_sankey_div = fig_to_div(fsa)
        fig_save_standalone(fsa, out_dir / "figures" / "sankey_transitions.html")
    else:
        fig_sankey_div = "<p class='muted'>(no transitions)</p>"

    # PCA + t-SNE.
    if pca_result:
        fpc = fig_pca(pca_result["scores"], pca_result["labels"], pca_result["explained"])
        fig_pca_div = fig_to_div(fpc)
        fig_save_standalone(fpc, out_dir / "figures" / "pca_biplot.html")
    else:
        fig_pca_div = "<p class='muted'>(insufficient events for PCA)</p>"
    if tsne_result and enable_tsne:
        fts = fig_tsne(tsne_result["emb"], tsne_result["labels"], tsne_result["hovers"])
        fig_tsne_div = fig_to_div(fts)
        fig_save_standalone(fts, out_dir / "figures" / "tsne_embedding.html")
    else:
        fig_tsne_div = None

    # Sunburst.
    if not event_index_df.empty:
        fsu = fig_sunburst(event_index_df)
        fig_sunburst_div = fig_to_div(fsu)
        fig_save_standalone(fsu, out_dir / "figures" / "sunburst_categories.html")
    else:
        fig_sunburst_div = "<p class='muted'>(no events)</p>"

    # Demographic balance.
    if demographic_obs:
        fdb = fig_demographic_balance(demographic_obs, DEMOGRAPHIC_TARGETS)
        fig_db_div = fig_to_div(fdb)
        fig_save_standalone(fdb, out_dir / "figures" / "demographic_balance.html")
    else:
        fig_db_div = "<p class='muted'>(no participants.csv)</p>"

    # Per-user health gauges + timelines.
    fig_health_gauges: dict[str, str] = {}
    fig_timelines: dict[str, str] = {}
    for u in eligible:
        uid = u["user_id"]
        # Health score: simple composite 0–100 from validity %.
        v = descriptive.get("validity", {}).get(uid, {})
        if v:
            specs = [vv.get("pct_in_spec", {}).get("machine", 0.0) for vv in v.values()]
            score = float(np.mean(specs)) if specs else 0.0
        else:
            score = 0.0
        label = "OK" if score >= 80 else ("Warn" if score >= 50 else "Issue")
        fhg = fig_health_gauge(uid, score, label)
        fig_health_gauges[uid] = fig_to_div(fhg)
        fig_save_standalone(fhg, out_dir / "figures" / f"health_gauge_{uid}.html")
        if uid in combined_by_user:
            user_events = events_df[events_df["user_id"] == uid] if not events_df.empty else pd.DataFrame()
            ftl = fig_timeline(combined_by_user[uid], user_events, uid)
            fig_timelines[uid] = fig_to_div(ftl)
            fig_save_standalone(ftl, out_dir / "figures" / f"timeline_{uid}.html")

    # Tables → HTML.
    table_per_signal = _df_to_html(
        pd.DataFrame({
            sig: {k: v["display"] for k, v in stats.items()}
            for sig, stats in descriptive.get("per_signal", {}).items()
        }).T.reset_index().rename(columns={"index": "signal"})
    )
    table_label_balance = _df_to_html(label_balance_df)
    table_demographic_balance = _df_to_html(demographic_balance_df)
    drift_rows_summary = []
    for uid, by_sig in drift_summary.items():
        for sig, ds in by_sig.items():
            drift_rows_summary.append({
                "user_id": uid, "signal": sig,
                "n_rebaselines": ds["n_rebaselines"]["machine"],
                "mean_horizon_s": ds["mean_horizon_s"]["display"],
                "max_horizon_s":  ds["max_horizon_s"]["display"],
            })
    table_drift_summary = _df_to_html(pd.DataFrame(drift_rows_summary))
    if not tests_df.empty:
        td = tests_df.copy()
        td["p"] = td["p"].apply(_fmt_pvalue)
        td["q"] = td["q"].apply(_fmt_pvalue)
        td["effect_size"] = td["effect_size"].apply(lambda v: _fmt_metric(v, precision=3))
        table_tests = _df_to_html(td, max_rows=200)
    else:
        table_tests = "<p class='muted'>(no tests)</p>"

    # Manifest.
    pkg = lambda mod_name: getattr(__import__(mod_name), "__version__", "?")
    manifest = {
        "source_tag":    EDA_SOURCE_TAG,
        "eda_id":        eda_id,
        "source_run":    run_folder.name,
        "created_at":    datetime.now(timezone.utc).isoformat(),
        "seed":          seed,
        "enable_tsne":   bool(enable_tsne),
        "eligible_users": [u["user_id"] for u in eligible],
        "n_events":      int(len(event_index_df)),
        "split_present": split_manifest.get("split_id") if split_manifest else None,
        "packages": {
            "numpy":    pkg("numpy"),
            "pandas":   pkg("pandas"),
            "scipy":    pkg("scipy"),
            "sklearn":  pkg("sklearn"),
            "plotly":   pkg("plotly"),
            "jinja2":   pkg("jinja2"),
        },
        "config": {
            "recovery_w_pre":       DEFAULT_RECOVERY_W_PRE,
            "recovery_w_post":      DEFAULT_RECOVERY_W_POST,
            "recovery_k":           DEFAULT_RECOVERY_K,
            "drift_window_s":       DEFAULT_DRIFT_WINDOW_S,
            "drift_k":              DEFAULT_DRIFT_K,
            "drift_levene_alpha":   DEFAULT_DRIFT_LEVENE_ALPHA,
        },
        "elapsed_s":    None,   # filled in below
    }

    html = render_report(
        manifest=manifest, narrative_run=run_narrative,
        table_per_signal=table_per_signal,
        table_label_balance=table_label_balance,
        table_demographic_balance=table_demographic_balance,
        table_drift_summary=table_drift_summary,
        table_tests=table_tests,
        fig_corr_heatmap=fig_corr_heatmap_div,
        fig_box_violins=fig_box_violins, fig_kdes=fig_kdes,
        fig_sankey=fig_sankey_div,
        fig_pca=fig_pca_div, fig_tsne=fig_tsne_div,
        fig_sunburst=fig_sunburst_div,
        fig_demographic_balance=fig_db_div,
        fig_psds=fig_psds,
        fig_recovery_cdfs=fig_recovery_cdfs,
        user_ids=[u["user_id"] for u in eligible],
        user_narratives=user_narratives,
        fig_health_gauges=fig_health_gauges,
        fig_timelines=fig_timelines,
        emotion_names=list(emotion_narratives.keys()),
        emotion_narratives=emotion_narratives,
        flags=flags,
        n_events=int(len(event_index_df)),
    )
    _atomic_write_text(out_dir / "report.html", html)
    manifest["elapsed_s"] = round(time.time() - started, 3)
    _atomic_write_json(out_dir / "manifest.json", manifest)
    return manifest


if M5_SKIPPED:
    print("(code-finalise skipped — M5 not running.)")
    eda_manifest = None
else:
    save_btn = widgets.Button(description="Save EDA report",
                              button_style="primary", icon="save")
    fin_out = widgets.Output()
    eda_manifest = None

    def _do_save(_=None):
        global eda_manifest
        with fin_out:
            clear_output()
            eda_manifest = run_eda(
                run_folder=run_folder, eligible=eligible,
                descriptive=descriptive, bivariate=bivariate,
                correlations=correlations, temporal=temporal,
                event_recovery_df=event_recovery_df,
                baseline_drift_df=baseline_drift_df,
                recovery_summary=recovery_summary, drift_summary=drift_summary,
                label_balance_df=label_balance_df,
                demographic_balance_df=demographic_balance_df,
                event_index_df=event_index_df, label_counts=label_counts,
                demographic_obs=demographic_obs, demographic_chi=demographic_chi,
                tests_df=tests_df, flags=flags,
                user_narratives=user_narratives,
                emotion_narratives=emotion_narratives,
                run_narrative=run_narrative,
                combined_by_user=combined_by_user, events_df=events_df,
                transition_counts=transition_counts,
                pca_result=pca_result, tsne_result=tsne_result,
                psd_results=psd_results,
                split_manifest=split_manifest,
                seed=int(M5_SEED), enable_tsne=bool(M5_ENABLE_TSNE),
            )
            print(f"saved: {eda_manifest['eda_id']} "
                  f"(elapsed {eda_manifest['elapsed_s']}s)")
            print(f"-> {run_folder / 'eda' / eda_manifest['eda_id']}")

    save_btn.on_click(_do_save)
    display(save_btn, fin_out)

    if not sys.stdout.isatty():
        # Headless fallback — auto-save so the notebook completes end-to-end.
        _do_save()
'''

# ─────────────────────── 28. code-verify ───────────────────────────────
CODE_VERIFY = '''if M5_SKIPPED:
    print("(code-verify skipped — M5 not running.)")
else:
    if eda_manifest is None:
        print("(code-verify: no EDA report saved yet — click 'Save EDA report' above.)")
    else:
        eid = eda_manifest["eda_id"]
        out_dir = run_folder / "eda" / eid
        on_disk = json.loads((out_dir / "manifest.json").read_text())
        assert on_disk["source_tag"] == EDA_SOURCE_TAG, on_disk
        assert on_disk["source_run"] == run_folder.name, on_disk
        # Stats JSONs.
        for f in ("descriptive", "bivariate", "correlations", "temporal",
                  "recovery", "quality_flags"):
            p = out_dir / "stats" / f"{f}.json"
            assert p.exists() and p.stat().st_size > 0, p
        # Tables CSVs.
        for f in ("label_balance", "demographic_balance", "per_user_summary",
                  "event_index", "event_recovery", "baseline_drift"):
            p = out_dir / "tables" / f"{f}.csv"
            assert p.exists(), p
        # Report.
        rp = out_dir / "report.html"
        assert rp.exists() and rp.stat().st_size > 1000, f"report.html too small: {rp.stat().st_size}"
        # At least one figure standalone.
        figs = list((out_dir / "figures").glob("*.html"))
        assert len(figs) >= 1, "no figures emitted"
        # Schema sanity on descriptive.json.
        desc_disk = json.loads((out_dir / "stats" / "descriptive.json").read_text())
        for sig in descriptive.get("per_signal", {}):
            assert sig in desc_disk["per_signal"]
            assert "mean" in desc_disk["per_signal"][sig]
            assert "machine" in desc_disk["per_signal"][sig]["mean"]
            assert "display" in desc_disk["per_signal"][sig]["mean"]
        print(f"verify: ALL CHECKS PASSED")
        print(f"  manifest.source_tag = {on_disk['source_tag']}")
        print(f"  eligible_users      = {on_disk['eligible_users']}")
        print(f"  n_events            = {on_disk['n_events']}")
        print(f"  report.html         = {rp.stat().st_size:,} bytes")
        print(f"  figures             = {len(figs)} standalone .html file(s)")
        print(f"  elapsed             = {on_disk['elapsed_s']}s")
'''


def main() -> None:
    """Build 05_M5_eda.ipynb by combining part1 cells + analysis cells."""
    cells = main_part1()
    cells.extend([
        new_markdown_cell(MD_DESCRIPTIVE,    id="md-descriptive"),
        new_code_cell(CODE_DESCRIPTIVE,      id="code-descriptive"),
        new_markdown_cell(MD_BIVARIATE,      id="md-bivariate"),
        new_code_cell(CODE_BIVARIATE,        id="code-bivariate"),
        new_markdown_cell(MD_MULTIVARIATE,   id="md-multivariate"),
        new_code_cell(CODE_MULTIVARIATE,     id="code-multivariate"),
        new_markdown_cell(MD_TEMPORAL,       id="md-temporal"),
        new_code_cell(CODE_TEMPORAL,         id="code-temporal"),
        new_markdown_cell(MD_QUALITATIVE,    id="md-qualitative"),
        new_code_cell(CODE_QUALITATIVE,      id="code-qualitative"),
        new_markdown_cell(MD_TESTS,          id="md-tests"),
        new_code_cell(CODE_TESTS,            id="code-tests"),
        new_markdown_cell(MD_REPORT,         id="md-report"),
        new_code_cell(CODE_FINALISE,         id="code-finalise"),
        new_code_cell(CODE_VERIFY,           id="code-verify"),
    ])

    nb = new_notebook(cells=cells)
    nb.metadata.kernelspec = {
        "display_name": "Python 3 (ipykernel)",
        "language": "python",
        "name": "python3",
    }
    nb.metadata.language_info = {
        "name": "python",
        "mimetype": "text/x-python",
        "file_extension": ".py",
        "pygments_lexer": "ipython3",
    }

    tmp = _NB_PATH.with_suffix(_NB_PATH.suffix + ".tmp")
    nbformat.write(nb, tmp)
    import os
    os.replace(tmp, _NB_PATH)
    print(f"wrote {_NB_PATH} with {len(cells)} cells "
          f"({sum(1 for c in cells if c.cell_type == 'code')} code, "
          f"{sum(1 for c in cells if c.cell_type == 'markdown')} markdown).")


if __name__ == "__main__":
    main()
