"""Build a Word document summarising every test run by the M5 EDA notebook.

Output: docs/M5_Test_Breakdown.docx — a researcher-facing reference covering
every statistical hypothesis test, its scope, what it does mathematically,
the reason M5 includes it, what a significant vs non-significant result
implies, and the validation tests that guard the notebooks.
"""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL
from docx.shared import Pt, Cm

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "M5_Test_Breakdown.docx"
OUT.parent.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Test catalogue (every test code-tests assembles, plus validation tests)
# ---------------------------------------------------------------------------

STAT_TESTS = [
    # -----------------------------------------------------------------
    # 1. Univariate / Distributional
    # -----------------------------------------------------------------
    {
        "category": "1. Univariate / Distributional",
        "name": "Shapiro–Wilk normality test",
        "description": (
            "A goodness-of-fit test that compares the observed sample "
            "to the best-fitting normal distribution by computing the "
            "ratio of two estimators of variance — one based on order "
            "statistics, one on the sample variance. Returns a W "
            "statistic in (0, 1] (1 = perfect normality) and a p-value."
        ),
        "scope": "Per (signal, emotion) — run inside §B Bivariate to "
                 "decide whether to use a parametric or non-parametric "
                 "follow-up test.",
        "h0": "The signal samples drawn while the child is experiencing "
              "this emotion are normally distributed.",
        "h1": "The samples are not normally distributed.",
        "implementation": "scipy.stats.shapiro",
        "effect_size": "— (gatekeeper test only)",
        "reason": (
            "Most classical statistical tests (t-test, ANOVA, Pearson "
            "r) assume normality. Before we apply any of them we must "
            "verify that assumption holds; if it fails we fall back to "
            "rank-based, distribution-free alternatives (Kruskal–"
            "Wallis, Mann–Whitney U, Spearman ρ)."
        ),
        "implication": (
            "p < 0.05 → reject normality → use non-parametric tests "
            "downstream for that signal-emotion pair (this is the "
            "expected outcome for raw wearable signals, especially "
            "EDA). p ≥ 0.05 → cannot reject normality → parametric "
            "tests are admissible. A consistent rejection across "
            "every signal-emotion pair confirms that M5's default "
            "non-parametric posture is correct."
        ),
    },
    {
        "category": "1. Univariate / Distributional",
        "name": "Chi² goodness-of-fit (label balance vs uniform)",
        "description": (
            "Compares the observed frequency of each emotion class "
            "against an expected uniform frequency by summing "
            "(observed − expected)² / expected across classes. The "
            "resulting statistic follows a χ² distribution with "
            "k − 1 degrees of freedom."
        ),
        "scope": "One test per run, applied to the count of events per "
                 "emotion class.",
        "h0": "Events are distributed uniformly across the 13 target "
              "states (Happy, Anger, Fear, Sad, Disgust, Surprise, "
              "Hunger, Thirst, Toilet, Tired, SIB, ATO, GAB).",
        "h1": "Some emotions are over- or under-represented.",
        "implementation": "scipy.stats.chisquare",
        "effect_size": "Cramér's V (degree of imbalance, 0–1)",
        "reason": (
            "Class imbalance is the largest single failure mode for "
            "a clinical classifier — a model trained on data dominated "
            "by Happy / Tired will silently learn to predict those "
            "majority classes and miss the rare-but-critical behaviours "
            "(SIB, ATO). Detecting the imbalance now lets us either "
            "collect more events of the under-represented classes or "
            "apply class-weighting / SMOTE in M6/M8."
        ),
        "implication": (
            "p < 0.05 with V > 0.3 → meaningful imbalance; flag the "
            "run and recommend rebalancing before training. p ≥ 0.05 "
            "→ class counts are acceptably uniform. V close to 0 "
            "indicates a balanced design even if p is small (large "
            "samples can flag tiny imbalances as significant)."
        ),
    },
    {
        "category": "1. Univariate / Distributional",
        "name": "Chi² test of independence (demographic × emotion)",
        "description": (
            "Builds a contingency table of demographic group × "
            "emotion class and tests whether the joint distribution "
            "factorises into the marginal distributions. Same χ² "
            "statistic as goodness-of-fit but with "
            "(rows − 1)(cols − 1) degrees of freedom."
        ),
        "scope": "One contingency table per demographic field (severity, "
                 "verbal status, gender), tested against emotion counts.",
        "h0": "The probability of each emotion is independent of the "
              "demographic group.",
        "h1": "Emotion frequency depends on the demographic group.",
        "implementation": "scipy.stats.chi2_contingency",
        "effect_size": "Cramér's V",
        "reason": (
            "If only Severe-ASD non-verbal children produce SIB events "
            "in our dataset, the model will conflate severity with "
            "behaviour and will not generalise to the rest of the "
            "population. We need to know about that confound *before* "
            "training so we can either rebalance the design or include "
            "demographics as a feature."
        ),
        "implication": (
            "p < 0.05 → emotion class depends on the demographic group "
            "→ the dataset has a demographic confound; document it and "
            "stratify train/val/test by that field in M4. p ≥ 0.05 → "
            "no detectable dependence at this sample size; the model "
            "can be trained without per-demographic stratification."
        ),
    },

    # -----------------------------------------------------------------
    # 2. Bivariate (signal × emotion)
    # -----------------------------------------------------------------
    {
        "category": "2. Bivariate (signal × emotion)",
        "name": "Kruskal–Wallis H test",
        "description": (
            "A non-parametric one-way ANOVA on ranks. Pools all "
            "samples from k groups, ranks them, then tests whether "
            "the average rank in at least one group differs from the "
            "others. Returns an H statistic that is approximately "
            "χ²-distributed with k − 1 degrees of freedom under the "
            "null."
        ),
        "scope": "Per signal (EDA, BVP, IBI, ST, RR), comparing the "
                 "distributions of that signal across all emotions present.",
        "h0": "All emotion-conditioned distributions of this signal "
              "share the same median.",
        "h1": "At least one emotion has a different median.",
        "implementation": "scipy.stats.kruskal",
        "effect_size": "η² (eta-squared, % of variance explained by emotion)",
        "reason": (
            "This is the headline question of the entire pipeline: "
            "do the physiological signals actually carry information "
            "about the child's emotional state? If KW fails to reject, "
            "the labels and signals are uncorrelated and no classifier "
            "will succeed regardless of architecture — the problem is "
            "in the data, not the model."
        ),
        "implication": (
            "p < 0.05 with η² > 0.06 (medium effect) → at least one "
            "emotion shifts this signal meaningfully; downstream "
            "classifiers have signal to learn from. p < 0.05 with "
            "η² < 0.01 → statistically real but practically tiny — "
            "the signal alone won't be a strong feature. p ≥ 0.05 → "
            "no detectable emotion-driven differences in this signal; "
            "investigate labels (M3), sensor placement, or noise "
            "before training."
        ),
    },
    {
        "category": "2. Bivariate (signal × emotion)",
        "name": "Mann–Whitney U pairwise tests (with BH-FDR correction)",
        "description": (
            "For every pair (A, B) of emotions, ranks the combined "
            "samples and counts how many A-samples exceed how many "
            "B-samples. The U statistic measures stochastic dominance "
            "of one group over the other. Every p-value in the family "
            "is then corrected via Benjamini–Hochberg to control the "
            "false-discovery rate."
        ),
        "scope": "For each signal, every pair of emotions is tested. "
                 "The full family of p-values is then corrected with "
                 "Benjamini–Hochberg false-discovery-rate control.",
        "h0": "Distributions of the signal under emotion A and emotion B "
              "are equal (no shift).",
        "h1": "One emotion's distribution is stochastically larger.",
        "implementation": "scipy.stats.mannwhitneyu + "
                          "scipy.stats.false_discovery_control",
        "effect_size": "Rank-biserial r (–1…+1, sign indicates direction)",
        "reason": (
            "Where Kruskal–Wallis tells us *something* differs, MWU "
            "tells us *which pairs* differ. The pairwise discriminability "
            "matrix directly informs which emotion pairs the eventual "
            "classifier will be able to separate, and which are likely "
            "to be confused. BH-FDR is essential because with ~78 "
            "pairwise tests per signal at α = 0.05, the uncorrected "
            "expected false-positive count would be ~4."
        ),
        "implication": (
            "q < 0.05 with |r| > 0.3 → the two emotions differ "
            "appreciably on this signal — the classifier should be able "
            "to separate them. r > 0 → emotion A is stochastically "
            "larger than B; r < 0 → B larger than A. q ≥ 0.05 → after "
            "correction, the difference is not credible — the model "
            "may still discriminate using *other* signals or features."
        ),
    },
    {
        "category": "2. Bivariate (signal × emotion)",
        "name": "Levene test for variance equality",
        "description": (
            "Performs a one-way ANOVA on the absolute deviations from "
            "each group's median (Brown–Forsythe variant; robust to "
            "non-normality). A significant result means that at least "
            "one group's variance differs from the others."
        ),
        "scope": "Per signal, across all emotion groups.",
        "h0": "Variance of the signal is the same for every emotion.",
        "h1": "At least one emotion has a different variance.",
        "implementation": "scipy.stats.levene",
        "effect_size": "— (used as an assumption check)",
        "reason": (
            "Two emotions may have identical median EDA but very "
            "different variability (e.g. Surprise produces a brief "
            "spike, Tired produces a flat trace). Variance differences "
            "are themselves meaningful clinical features and they also "
            "warn us that any technique assuming homoscedasticity "
            "(LDA, simple z-thresholding) will be biased."
        ),
        "implication": (
            "p < 0.05 → variance differs across emotions → use rank- or "
            "quantile-based features in M7 rather than mean / std, and "
            "avoid LDA in M8. p ≥ 0.05 → variances comparable, "
            "homoscedasticity-assuming methods are admissible."
        ),
    },

    # -----------------------------------------------------------------
    # 3. Bivariate (signal × demographic)
    # -----------------------------------------------------------------
    {
        "category": "3. Bivariate (signal × demographic)",
        "name": "Two-sample Kolmogorov–Smirnov test",
        "description": (
            "Compares two empirical cumulative distribution functions "
            "and reports the maximum vertical distance between them "
            "(the D statistic). Sensitive to differences in location, "
            "scale, and shape — not just the mean."
        ),
        "scope": "Pairwise within each demographic field — e.g. EDA "
                 "of Severe vs Medium vs Low ASD, Male vs Female, etc.",
        "h0": "The two demographic groups draw the signal from the "
              "same underlying distribution.",
        "h1": "Their distributions differ in shape, location, or scale.",
        "implementation": "scipy.stats.ks_2samp",
        "effect_size": "Cliff's δ (–1…+1, vectorised via np.searchsorted)",
        "reason": (
            "We need to know whether the same physiological reading "
            "means the same thing across subgroups. If baseline EDA is "
            "systematically higher in Severe-ASD children, the "
            "classifier will confuse severity with arousal unless we "
            "either standardise per-user or include severity as a "
            "feature. KS is preferred over a t-test because it catches "
            "shape differences a mean comparison would miss."
        ),
        "implication": (
            "p < 0.05 with |δ| > 0.33 (medium) → demographic groups "
            "differ in this signal → either per-user normalise in M6 "
            "or include the demographic as an explicit feature. "
            "p ≥ 0.05 → no detectable subgroup difference; the signal "
            "can be used directly. δ near 0 with small p indicates a "
            "statistically real but tiny effect."
        ),
    },

    # -----------------------------------------------------------------
    # 4. Multivariate / Correlation
    # -----------------------------------------------------------------
    {
        "category": "4. Multivariate / Correlation",
        "name": "Pearson product-moment correlation",
        "description": (
            "Computes the covariance of two signals divided by the "
            "product of their standard deviations, giving a value in "
            "[−1, +1]. The associated p-value tests whether the "
            "estimate is consistent with zero population correlation. "
            "Assumes a roughly linear relationship and approximate "
            "normality of the residuals."
        ),
        "scope": "Every pair of the 8 numeric channels in combined.csv "
                 "(EDA, BVP, IBI, ST, ACC_X, ACC_Y, ACC_Z, RR).",
        "h0": "The two signals have zero linear correlation (r = 0).",
        "h1": "They are linearly related.",
        "implementation": "scipy.stats.pearsonr",
        "effect_size": "r itself (–1…+1) plus a 95 % confidence interval",
        "reason": (
            "Highly correlated channels are partially redundant — "
            "feeding both EDA and ST when they covary at r = 0.95 "
            "wastes a feature slot and risks collinearity in linear "
            "models. The Pearson matrix is the first input to the "
            "feature-selection step in M7."
        ),
        "implication": (
            "|r| > 0.7 → strong linear redundancy; consider dropping "
            "one channel or using PCA in M7. 0.3 < |r| < 0.7 → "
            "moderate redundancy; safe to keep both with regularised "
            "models. |r| < 0.3 → channels carry largely independent "
            "information. A wide 95 % CI signals an unstable estimate "
            "(short session, noisy data)."
        ),
    },
    {
        "category": "4. Multivariate / Correlation",
        "name": "Spearman rank correlation",
        "description": (
            "Ranks each signal and applies the Pearson formula to the "
            "ranks. Equivalent to Pearson correlation between the "
            "*orderings* of the two signals, so it captures any "
            "monotonic relationship — including non-linear ones — and "
            "is robust to outliers."
        ),
        "scope": "Every pair of the 8 numeric channels.",
        "h0": "There is no monotonic relationship between the two signals.",
        "h1": "They are monotonically related (not necessarily linearly).",
        "implementation": "scipy.stats.spearmanr",
        "effect_size": "ρ (rho)",
        "reason": (
            "Pearson misses non-linear monotonic structure (e.g. EDA "
            "accelerating as arousal increases). Comparing Pearson "
            "vs Spearman side-by-side flags signal pairs whose "
            "relationship is curved — useful information when deciding "
            "whether to add interaction or transformed features in M7."
        ),
        "implication": (
            "|ρ| substantially larger than |r| → relationship is "
            "monotonic but non-linear; consider log/sqrt transforms or "
            "a non-linear model. ρ ≈ r → relationship is "
            "well-approximated by a straight line. |ρ| ≈ 0 with "
            "|r| ≈ 0 → no monotonic dependence (a non-monotonic one "
            "may still exist — see Mutual Information)."
        ),
    },
    {
        "category": "4. Multivariate / Correlation",
        "name": "Mutual information",
        "description": (
            "Estimates the Kullback–Leibler divergence between the "
            "joint distribution p(X, Y) and the product of marginals "
            "p(X) p(Y). Captures any statistical dependence — linear, "
            "monotonic, or non-monotonic — and is zero if and only if "
            "the variables are independent. sklearn implements a "
            "k-nearest-neighbours estimator (Kraskov)."
        ),
        "scope": "Every pair of the 8 numeric channels.",
        "h0": "(implicit) The two channels are statistically independent — "
              "MI = 0.",
        "h1": "They share information (MI > 0).",
        "implementation": "sklearn.feature_selection.mutual_info_regression",
        "effect_size": "MI in nats (≥ 0; higher = stronger dependence)",
        "reason": (
            "MI is the broadest possible screen for dependence — it "
            "catches non-monotonic structure that Pearson and Spearman "
            "both miss. Two channels with low Pearson but high MI "
            "hide a relationship that tree-based models (RF, XGBoost) "
            "can exploit but linear models cannot."
        ),
        "implication": (
            "MI > 0 with low |r| and low |ρ| → non-monotonic "
            "dependence; prefer non-linear models in M8. MI ≈ 0 → "
            "channels are effectively independent. High MI together "
            "with high |r| or |ρ| → strong linear/monotonic "
            "dependence already captured by the simpler tests."
        ),
    },

    # -----------------------------------------------------------------
    # 5. Temporal — post-event recovery (§D5/D6)
    # -----------------------------------------------------------------
    {
        "category": "5. Temporal — post-event recovery (§D5/D6)",
        "name": "Kruskal–Wallis on recovery_time_s across emotions",
        "description": (
            "The recovery_time_s helper measures, for each event, how "
            "many seconds after event_end the rolling-median signal "
            "returns to within k × MAD of the pre-event baseline and "
            "stays there for ≥ 10 s. KW then tests whether these "
            "recovery times differ across emotion classes (same H "
            "statistic as the bivariate KW above)."
        ),
        "scope": "For each signal, the recovery time after every "
                 "labelled event is grouped by emotion class and "
                 "compared.",
        "h0": "The time taken for the signal to return to its pre-event "
              "baseline is the same regardless of which emotion the "
              "event was.",
        "h1": "Some emotions take systematically longer to settle from.",
        "implementation": "scipy.stats.kruskal",
        "effect_size": "η²",
        "reason": (
            "Recovery time is a clinically meaningful feature in its "
            "own right — a child whose EDA takes 60 s to settle from "
            "Anger but 8 s from Surprise has a different self-"
            "regulation profile. The result also drives the minimum "
            "inter-event spacing the data-collection protocol must "
            "enforce, since events spaced closer than the recovery "
            "time will contaminate one another."
        ),
        "implication": (
            "p < 0.05 with η² > 0.06 → recovery time depends on "
            "emotion; add it as a per-event feature in M7 and use the "
            "longest emotion's recovery time as the minimum spacing "
            "for future protocols. p ≥ 0.05 → recovery time is "
            "emotion-invariant; one global spacing rule suffices."
        ),
    },
    {
        "category": "5. Temporal — post-event recovery (§D5/D6)",
        "name": "Mann–Whitney U on late_shift (pre vs post-event)",
        "description": (
            "Compares the signal samples in the *late* window "
            "([event_end + 30 s, event_end + 90 s]) against the "
            "samples in the pre-event baseline window using the same "
            "rank-based U statistic as the bivariate MWU. Quantifies "
            "whether the signal has truly returned to baseline or is "
            "still shifted long after the event."
        ),
        "scope": "Per (signal × emotion): the late-window samples "
                 "30–90 s after the event end are compared with the "
                 "pre-event baseline window.",
        "h0": "The signal in the late window is drawn from the same "
              "distribution as the pre-event baseline (no sustained "
              "shift).",
        "h1": "The signal stays elevated or depressed long after the "
              "event ends.",
        "implementation": "scipy.stats.mannwhitneyu",
        "effect_size": "Rank-biserial r",
        "reason": (
            "Distinguishes a brief, transient response from a sustained "
            "physiological state change. This test directly answers "
            "the researcher question 'does the signal come back to "
            "baseline, or does it stay elevated?' — a primary outcome "
            "for caregiver-facing summaries and for distinguishing "
            "regulated vs dysregulated emotional responses."
        ),
        "implication": (
            "p < 0.05 with r > 0 → the signal is sustained-elevated "
            "after the event (e.g. EDA still up 90 s post-Anger); "
            "flag as poor recovery in the quality flags. p < 0.05 "
            "with r < 0 → sustained-depressed (rare; usually a sensor "
            "issue). p ≥ 0.05 → signal returned to baseline within "
            "the late window — healthy recovery."
        ),
    },

    # -----------------------------------------------------------------
    # 5b. Temporal — baseline drift (§D7)
    # -----------------------------------------------------------------
    {
        "category": "5. Temporal — baseline drift (§D7)",
        "name": "Levene drift gate (consecutive 5-min windows)",
        "description": (
            "Walks a sliding 5-minute window across the session. At "
            "each step, compares the current window's median + MAD "
            "against the most recent *anchor* window. A re-baseline "
            "event is logged only when (a) the median has drifted by "
            "more than k_drift × MAD_anchor *and* (b) Levene's "
            "variance test rejects equality at p < 0.05. This twin "
            "gate avoids false rebaselines from transient spikes."
        ),
        "scope": "Per (user, signal): a sliding 5-min window walks the "
                 "session; whenever the running window's median drifts "
                 "more than k_drift × MAD_anchor *and* Levene rejects "
                 "variance equality at p < 0.05, the anchor is "
                 "considered stale and a re-baseline event is logged.",
        "h0": "Variance of the signal in the new window equals variance "
              "in the anchor window (i.e. the baseline is still valid).",
        "h1": "Variance has changed — recompute the baseline.",
        "implementation": "scipy.stats.levene",
        "effect_size": "— (gating decision; the time-between-rebaselines "
                       "distribution is the actual reportable output)",
        "reason": (
            "Wrist-worn signals drift over a session as electrodes "
            "hydrate, the child moves, ambient temperature changes, "
            "etc. A baseline computed at minute 0 is no longer reliable "
            "at minute 30. This test answers 'how often does the "
            "system need to recompute its sense of normal?' — directly "
            "informing M6 preprocessing's segmentation strategy."
        ),
        "implication": (
            "Many rebaselines (mean horizon < 5 min) → the signal is "
            "highly non-stationary; M6 must use rolling baselines or "
            "differencing rather than a single session baseline. "
            "Few or no rebaselines (horizon > 20 min) → the session "
            "is reasonably stationary; a single per-user baseline is "
            "acceptable. The horizon distribution itself is a "
            "publishable result about wearable signal stability in "
            "this population."
        ),
    },

    # -----------------------------------------------------------------
    # 6. Multiple-comparison correction
    # -----------------------------------------------------------------
    {
        "category": "6. Multiple-comparison correction",
        "name": "Benjamini–Hochberg false-discovery-rate (BH-FDR)",
        "description": (
            "Sorts the family of m raw p-values ascending, then for "
            "each p₍ᵢ₎ computes the threshold (i / m) · α. Rejects "
            "every hypothesis with a p-value at or below the largest "
            "p₍ᵢ₎ that meets its threshold. The resulting q-values "
            "are the smallest α at which each hypothesis would be "
            "rejected."
        ),
        "scope": "Applied to every family of related p-values — pairwise "
                 "Mann–Whitney U across emotions, KS across demographic "
                 "pairs, etc.",
        "h0": "(meta-test) Among the rejected nulls, the expected "
              "proportion of false discoveries is at most α (default 0.05).",
        "h1": "—",
        "implementation": "scipy.stats.false_discovery_control "
                          "(method='bh')",
        "effect_size": "— (yields q-values rather than p-values)",
        "reason": (
            "Without correction, running ~78 pairwise tests at "
            "α = 0.05 produces an expected ~4 false discoveries. "
            "BH controls the *proportion* of false discoveries among "
            "rejections, which is much less conservative than "
            "Bonferroni and far better suited to an exploratory "
            "screen like M5."
        ),
        "implication": (
            "Always read q (not p) when interpreting M5 results. "
            "q < 0.05 → the result survives correction and is "
            "considered a real discovery. q ≥ 0.05 with p < 0.05 → "
            "the raw test was nominally significant but is likely a "
            "false positive given the size of the test family — do "
            "not act on it without independent confirmation."
        ),
    },
]


# ---------------------------------------------------------------------------
# Validation tests (the e2e checks that guard the notebook from regressing)
# ---------------------------------------------------------------------------

VALIDATION_TESTS = [
    {
        "name": "_test_m3_upload.py",
        "description": (
            "Headless nbclient run of 03_M3_annotation.ipynb against "
            "a freshly-stripped fixture, with probe cells injected "
            "around code-finalise to drive the per-file upload path."
        ),
        "what": "Drives the per-file upload path of the M3 annotation "
                "notebook end-to-end on a freshly stripped fixture.",
        "checks": [
            "3 events from a synthetic CSV land in events_m3.csv",
            "user_001/annotated/metadata.json sets is_annotated=True",
            "Original raw CSVs and metadata.json are NOT mutated",
        ],
        "reason": (
            "M3 is the only writer of labels; an undetected regression "
            "would silently corrupt the ground truth that every "
            "downstream module relies on. The non-mutation assertion "
            "guarantees M3 stays non-destructive — researchers can "
            "re-run annotation without losing the original signals."
        ),
        "implication": (
            "Pass → the upload path can be trusted in production. "
            "Fail → block the commit; investigate before any new run "
            "is annotated through the UI."
        ),
    },
    {
        "name": "_test_m3_folder.py",
        "description": (
            "Headless run of the M3 notebook with a tempdir containing "
            "4 sheets (one good, one duplicate, one ghost, one valid "
            "for the second user) wired through discover_event_files "
            "+ parse_event_folder + apply_manual_events."
        ),
        "what": "Drives the folder bulk-upload path: 4 files in a "
                "tempdir covering the parsed / duplicate / unmatched "
                "outcomes against a 2-user run.",
        "checks": [
            "5 events land in events_m3.csv (2 + 3, duplicate excluded)",
            "Both users gain an annotated/ subfolder with is_annotated=True",
            "Filename-to-uid matcher correctly rejects digit-boundary "
            "false positives (user_0011 ≠ user_001)",
            "Original events.csv + per-user CSVs unchanged",
        ],
        "reason": (
            "Real workflows involve receiving sheets from multiple "
            "raters and dropping them into a folder. Partial-success "
            "semantics (one bad sheet doesn't block another good one) "
            "is a usability requirement that this test pins."
        ),
        "implication": (
            "Pass → bulk upload is safe. Fail → the matching, "
            "deduplication, or partial-success behaviour has "
            "regressed and must be fixed before researchers use it on "
            "a real cohort."
        ),
    },
    {
        "name": "_test_m4_split.py",
        "description": (
            "Builds a 6-user fixture by cloning a 2-user run and "
            "round-robining the user folders, then runs the M4 "
            "splitter twice — once with random assignment, once with "
            "stratified — via headless nbclient with an injected "
            "code-test-override cell."
        ),
        "what": "Builds a 6-user fixture by cloning a 2-user run, then "
                "runs the M4 splitter twice — once with random "
                "assignment, once with stratified.",
        "checks": [
            "splits/SPLIT-* folder created with manifest.json",
            "7 global views (1 multimodal + 6 unimodal), each with "
            "train/val/test.csv",
            "42 per-user views (6 users × 7 views)",
            "Row conservation: train+val+test rows == source rows",
            "By-user split is disjoint",
            "Stratified pass emits the documented UserWarning",
        ],
        "reason": (
            "Data leakage between train and test sets is the most "
            "common silent failure in clinical ML. The disjoint-by-"
            "user assertion guarantees the model is evaluated on "
            "children it has never seen — the only valid measure of "
            "real-world performance."
        ),
        "implication": (
            "Pass → the splitter respects user boundaries and "
            "row conservation. Fail → there is potential for data "
            "leakage; do not train any model on the produced splits "
            "until the regression is fixed."
        ),
    },
    {
        "name": "_test_m5_eda.py",
        "description": (
            "Clones an annotated 2-user run into a throwaway fixture, "
            "injects a code-test-override after code-menu pinning "
            "M5_RUN_ID + seed + tsne flag, runs 05_M5_eda.ipynb "
            "headlessly, then re-reads every output artefact from "
            "disk and asserts the contract."
        ),
        "what": "Clones an annotated 2-user run, injects a test override "
                "after code-menu pinning M5_RUN_ID + seed + tsne flag, "
                "executes M5 headlessly via nbclient, then re-reads "
                "every artefact from disk.",
        "checks": [
            "manifest.json has source_tag == 'm5_v1', source_run, "
            "seed = 42, enable_tsne = True, packages + config blocks",
            "report.html > 50 KB (actual ≈ 4.3 MB)",
            "Every stats/*.json present + non-empty (descriptive, "
            "bivariate, correlations, temporal, recovery, "
            "quality_flags)",
            "descriptive.json has a per_signal entry for every "
            "combined-signal (EDA, BVP, IBI, ST, RR)",
            "bivariate.json has at least one Kruskal–Wallis row",
            "Every tables/*.csv present (6 files); per_user_summary "
            "row count == eligible-user count",
            "Every figures/*.html non-empty (≥ 30 files)",
        ],
        "reason": (
            "M5 is the gate before model training. If any reported "
            "number is wrong or any figure fails to render, "
            "downstream methodology decisions are made on bad "
            "evidence. The test re-reads from disk (not from in-"
            "memory state) so it catches serialization bugs, not "
            "just computation bugs."
        ),
        "implication": (
            "Pass → the M5 deliverables can be trusted as the basis "
            "for go/no-go decisions on a run. Fail → block the "
            "commit and treat any open EDA reports as suspect until "
            "the regression is identified."
        ),
    },
    {
        "name": "Inline self-tests in code-helpers-stats",
        "description": (
            "Assertion-based unit tests appended to the bottom of the "
            "code-helpers-stats notebook cell, executed every time "
            "the notebook runs. Because they run at notebook execute-"
            "time, a regression fails the headless 5-notebook check."
        ),
        "what": "Each pure-function helper (recovery_time, "
                "sustained_shift, baseline_drift, cliffs_delta, etc.) "
                "ships with assertion-based self-tests at the bottom "
                "of the cell, executed every time the notebook runs.",
        "checks": [
            "Recovery returns NaN when the post-window stays outside "
            "the band",
            "Cliff's δ on identical inputs returns 0",
            "Baseline-drift detector triggers on a constructed step-"
            "change series",
        ],
        "reason": (
            "These tests catch silent regressions in the analytical "
            "primitives before they propagate into the JSON outputs "
            "and HTML report. Failing here halts the notebook run "
            "rather than producing a quietly-wrong stats file."
        ),
        "implication": (
            "Pass → the stats helpers are behaving as documented. "
            "Fail → the notebook crashes loudly; do not trust any "
            "output from a run where these self-tests failed."
        ),
    },
]


# ---------------------------------------------------------------------------
# Document construction
# ---------------------------------------------------------------------------

def _set_cell(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    run = p.add_run(text)
    run.font.size = Pt(10)
    run.bold = bold
    cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP


def _add_test_table(doc: Document, t: dict) -> None:
    tbl = doc.add_table(rows=8, cols=2)
    tbl.style = "Light List Accent 1"
    tbl.autofit = False
    tbl.columns[0].width = Cm(4.5)
    tbl.columns[1].width = Cm(11.5)

    rows = [
        ("Description",                   t["description"]),
        ("Scope in M5",                   t["scope"]),
        ("Null hypothesis (H₀)",          t["h0"]),
        ("Alternative (H₁)",              t["h1"]),
        ("Implementation",                t["implementation"]),
        ("Effect size reported",          t["effect_size"]),
        ("Reason for the test",           t["reason"]),
        ("What the result implies",       t["implication"]),
    ]
    for i, (k, v) in enumerate(rows):
        _set_cell(tbl.rows[i].cells[0], k, bold=True)
        _set_cell(tbl.rows[i].cells[1], v)
    doc.add_paragraph()


def _add_validation_block(doc: Document, t: dict) -> None:
    h = doc.add_paragraph()
    r = h.add_run(t["name"])
    r.bold = True
    r.font.size = Pt(11)

    p_desc = doc.add_paragraph()
    p_desc.add_run("Description — ").bold = True
    p_desc.add_run(t["description"])

    p_what = doc.add_paragraph()
    p_what.add_run("What it does — ").bold = True
    p_what.add_run(t["what"])

    p_checks = doc.add_paragraph()
    p_checks.add_run("Assertions:").bold = True
    for c in t["checks"]:
        bullet = doc.add_paragraph(c, style="List Bullet")
        for run in bullet.runs:
            run.font.size = Pt(10)

    p_reason = doc.add_paragraph()
    p_reason.add_run("Reason for the test — ").bold = True
    p_reason.add_run(t["reason"])

    p_imp = doc.add_paragraph()
    p_imp.add_run("What pass / fail implies — ").bold = True
    p_imp.add_run(t["implication"])
    doc.add_paragraph()


def main() -> None:
    doc = Document()

    title = doc.add_heading(
        "M5 Exploratory Data Analysis — Test Breakdown", level=0
    )
    title.runs[0].font.size = Pt(20)

    sub = doc.add_paragraph()
    r = sub.add_run(
        "Autistic Children: Behavioural Analysis and Prediction\n"
        "Pipeline module M5 (Exploratory Data Analysis)\n"
        "Document generated: 2026-04-22"
    )
    r.italic = True
    r.font.size = Pt(11)

    doc.add_heading("1. Overview", level=1)
    doc.add_paragraph(
        "M5 is the gate between data acquisition and modelling. Before "
        "any classifier is trained on M1–M4 outputs, M5 answers four "
        "research questions empirically: (a) are the recorded signals "
        "in physiological range, (b) are the emotion labels balanced "
        "enough to learn from, (c) do the signals actually differ across "
        "emotions and demographic subgroups, and (d) does each "
        "physiological response return to baseline within the session — "
        "and how long does that recovery take?"
    )
    doc.add_paragraph(
        "Every numerical claim made in the eventual report is backed by "
        "a formal hypothesis test from the catalogue below. Effect sizes "
        "are reported alongside p-values throughout (Principle 6 of the "
        "project's CLAUDE.md), and every family of related tests is "
        "corrected for multiple comparisons using Benjamini–Hochberg "
        "FDR control."
    )

    doc.add_heading("2. Statistical-test catalogue", level=1)
    doc.add_paragraph(
        "Tests are grouped by the analytical question they answer. "
        "Each entry gives a plain-language description of the test, "
        "its scope in the M5 pipeline, the formal null and "
        "alternative hypotheses, the underlying scipy / sklearn "
        "implementation, the effect-size statistic reported alongside "
        "the p-value, the reason the test is included, and what a "
        "significant vs non-significant result implies for the next "
        "stage of the pipeline."
    )

    current_cat = None
    for t in STAT_TESTS:
        if t["category"] != current_cat:
            current_cat = t["category"]
            doc.add_heading(current_cat, level=2)
        doc.add_heading(t["name"], level=3)
        _add_test_table(doc, t)

    doc.add_page_break()

    doc.add_heading("3. Validation / regression tests", level=1)
    doc.add_paragraph(
        "Beyond the statistical tests run on the data, the notebooks "
        "themselves are guarded by a suite of end-to-end regression "
        "tests. These execute every notebook headlessly via nbclient on "
        "a controlled fixture, then re-read every output file from disk "
        "and assert the contract documented in the project plan. They "
        "run as part of the pre-commit headless check and must pass "
        "before any new commit lands."
    )

    for t in VALIDATION_TESTS:
        _add_validation_block(doc, t)

    doc.add_heading("4. Multiple-comparison strategy", level=1)
    doc.add_paragraph(
        "Across the catalogue M5 runs roughly: 5 Kruskal–Wallis tests "
        "(one per signal), ~78 pairwise Mann–Whitney comparisons per "
        "signal, 5 Levene tests, ~15 KS demographic comparisons, 28 "
        "correlation tests (8 channels choose 2, in three flavours), "
        "and a smaller family of recovery / drift tests. Without "
        "correction, the family-wise false-positive rate would exceed "
        "98 %. We use Benjamini–Hochberg FDR (rather than Bonferroni) "
        "because M5 is intentionally exploratory — controlling the "
        "*proportion* of false discoveries among rejections is the "
        "right standard for a screening step, while Bonferroni would "
        "be too conservative and obscure genuinely interesting "
        "signal-emotion relationships."
    )

    doc.add_heading("5. Reading the results", level=1)
    doc.add_paragraph(
        "Every numerical value M5 produces is written in the dual "
        "{machine, display} JSON contract: downstream code (M6, "
        "dashboards, the React frontend) reads .machine for raw "
        "computation, while the HTML report reads .display for human-"
        "readable formatting (units, precision, significance stars). "
        "A test result with status='ok' carries valid statistics; "
        "status='skipped — n<3' indicates a sample-size guard that "
        "prevented a misleading test on tiny groups."
    )
    doc.add_paragraph(
        "When interpreting the report, focus first on effect sizes "
        "(rank-biserial r, η², Cliff's δ, Cramér's V) — they tell you "
        "how *clinically* important a difference is, independently of "
        "how many samples were collected. A p-value of 0.001 with "
        "r = 0.05 is statistically certain but practically negligible; "
        "the converse (r = 0.7 with p = 0.08) often signals an "
        "underpowered but real effect that justifies collecting more "
        "data."
    )

    doc.save(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
