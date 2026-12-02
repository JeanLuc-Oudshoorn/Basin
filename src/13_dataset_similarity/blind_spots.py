"""Which real tables does the training generator never make?

A classifier learns to tell real tables from tables of the training
generator (`src/01_data_generation/generate_operational_data.py` as it is
now). It is trained on 10,000 real tables and 10,000 generated ones, and then
asked about the real tables it has not seen. The real tables it calls real
with the most confidence are those that look least like anything the
generator makes: its blind spots.

    python src/13_dataset_similarity/blind_spots.py real
    python src/13_dataset_similarity/blind_spots.py sample --name baseline
    python src/13_dataset_similarity/blind_spots.py fit --name baseline
    python src/13_dataset_similarity/blind_spots.py sheet --name baseline

`real` describes the real tables once: collection `real_v4` and the
anomaly-free SKAB recording, cut into tables the same way. The split into
training and held-out tables is fixed by a hash of the table name, so every
trial is judged on the same held-out tables.

`sample` draws tables as a generation run does: the trend-free quota, the
thinned, aggregated and sign-inverted copies, and the basic-shape tables at
their share of a production run.

`fit` trains LightGBM on balanced classes, three seeds, and reports how sure
it is that the held-out real tables are real: the mean and the 95th
percentile of that probability (lower is better: the generator then makes
tables like them). `sheet` draws the held-out real tables it is surest about.

Only the outcome is described, as float32 (what the model reads), and never
by its number of rows: real sources have lengths of their own, and a
classifier would learn those instead of shapes.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import hashlib
import json
import math
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
import pandas as pd
import series_features

ROOT = Path(__file__).resolve().parents[2]
GENERATION = ROOT / "src" / "01_data_generation"
OUTPUT = ROOT / "results" / "model" / "blind_spots"
COLLECTION = "real_v4"
SKAB = ROOT / "data" / "00_public" / "SKAB_anomaly-free.csv"
WINDOW = 512
LONGEST = 2048
TRAIN_REAL = 10_000
TRAIN_SYNTHETIC = 10_000
SEEDS = (7, 8, 9)
# Cycle lengths searched for an exact repetition.
LONGEST_REPEAT = 1024
START = perf_counter()


def log(message):
    print(f"[{perf_counter() - START:7.1f}s] {message}", flush=True)


def rank(text):
    return hashlib.sha256(f"blind_spots:{text}".encode()).hexdigest()


# --- descriptors -----------------------------------------------------------


def coarse_view(x):
    """The whole table in WINDOW points: means of blocks of up to four."""
    block = int(min(4, len(x) // WINDOW))
    part = x[-block * WINDOW :].reshape(WINDOW, block)
    with np.errstate(all="ignore"):
        observed = np.isfinite(part).sum(axis=1)
        total = np.nansum(part, axis=1)
    return np.where(observed > 0, total / np.maximum(observed, 1), np.nan)


def shape_facts(x):
    """Descriptors of exact shapes over the latest LONGEST points.

    exact_repeat     share of the moving points that repeat the value of one
                     cycle earlier to the last digit, for the best cycle
                     length (an exactly repeating cycle: 1)
    repeat_period    that cycle length, in points (0 without one)
    straight_share   share of the moving points on an exactly straight line
                     through their two neighbours (a ramp, a slope)
    flat_share_all   share of points equal to the previous one
    step_count       number of moves in a series that is otherwise flat,
                     per 1,000 points (a staircase, a single step)
    single_step      the largest change against the sum of all changes
                     (one jump and nothing else: 1)
    end_flat_run     length of the flat run at the end, as a share
    """
    y = x[-LONGEST:]
    y = y[np.isfinite(y)]
    n = len(y)
    names = (
        "exact_repeat",
        "repeat_period",
        "straight_share",
        "flat_share_all",
        "step_count",
        "single_step",
        "end_flat_run",
    )
    if n < 64:
        return dict.fromkeys(names, np.nan)
    change = np.diff(y)
    moving = change != 0
    flat = 1.0 - moving.mean()
    span = float(np.ptp(y))
    result = {"flat_share_all": float(flat)}
    last = np.flatnonzero(moving)
    # The flat run at the end: everything after the last move.
    result["end_flat_run"] = float((n - 1 - (last[-1] + 1)) / n if len(last) else 1.0)
    if moving.sum() < 2:
        result.update(
            exact_repeat=0.0,
            repeat_period=0.0,
            straight_share=0.0,
            step_count=float(moving.sum() * 1000 / n),
            single_step=1.0 if moving.sum() == 1 else 0.0,
        )
        return result
    best, period = 0.0, 0
    for lag in range(2, min(LONGEST_REPEAT, n // 2) + 1):
        later = moving[lag - 1 :]
        if not later.any():
            break
        share = float((y[lag:] == y[:-lag])[later].mean())
        if share > best + 1e-9:
            best, period = share, lag
    result["exact_repeat"] = best
    result["repeat_period"] = float(period if best > 0.5 else 0)
    bend = np.diff(change)
    tolerance = 1e-5 * max(span, 1e-12)
    straight = (np.abs(bend) <= tolerance) & moving[1:]
    result["straight_share"] = float(straight.sum() / max(1, moving[1:].sum()))
    result["step_count"] = float(moving.sum() * 1000 / n) if flat > 0.8 else np.nan
    size = np.abs(change)
    result["single_step"] = float(size.max() / size.sum())
    return result


SHORT = [f"short_{name}" for name in series_features.FEATURES]
COARSE = [f"coarse_{name}" for name in series_features.FEATURES]
SHAPE = [
    "exact_repeat",
    "repeat_period",
    "straight_share",
    "flat_share_all",
    "step_count",
    "single_step",
    "end_flat_run",
]
FEATURE_NAMES = SHORT + COARSE + ["short_season_period"] + SHAPE


def outcome_features(values):
    """Every descriptor of one outcome, or None for fewer than WINDOW rows."""
    x = np.asarray(values, dtype=np.float32).astype(np.float64)
    if len(x) < WINDOW:
        return None
    row = dict.fromkeys(FEATURE_NAMES, np.nan)
    short = series_features.describe(x[-WINDOW:])
    if short is not None:
        for name in series_features.FEATURES:
            row[f"short_{name}"] = short[name]
        row["short_season_period"] = short["season_period"]
    coarse = series_features.describe(coarse_view(x))
    if coarse is not None:
        for name in series_features.FEATURES:
            row[f"coarse_{name}"] = coarse[name]
    row.update(shape_facts(x))
    return row


def describe_outcomes(outcomes):
    rows = []
    for values in outcomes:
        found = outcome_features(values)
        rows.append(
            [np.nan] * len(FEATURE_NAMES)
            if found is None
            else [found[name] for name in FEATURE_NAMES]
        )
    return np.asarray(rows, dtype=np.float64).reshape(-1, len(FEATURE_NAMES))


def describe_parallel(outcomes, workers):
    blocks = [outcomes[i : i + 100] for i in range(0, len(outcomes), 100)]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(describe_outcomes, blocks))
    return pd.DataFrame(np.concatenate(parts), columns=FEATURE_NAMES)


# --- real tables -----------------------------------------------------------


def skab_tables():
    """The anomaly-free SKAB recording, cut and dealt like the other sources."""
    sys.path.insert(0, str(GENERATION))
    import real_data_tables as real

    frame = pd.read_csv(SKAB, sep=";")
    channels = [c for c in frame.columns if c != "datetime"]
    values = real._numeric(frame[channels]).to_numpy(dtype=np.float64)
    stretch = real.Stretch("skab", "anomaly-free", channels, values)
    rng = np.random.default_rng(0)
    tables = []
    for start, stop in real.pieces(len(values)):
        piece = values[start:stop]
        for number, (outcome, covariates) in enumerate(real.deal(stretch, piece, rng)):
            table = real.table_frame(piece, outcome, covariates)
            tables.append(
                (f"table_real_skab_{len(tables):06d}", "skab", channels[outcome], table)
            )
    return tables


def read_outcomes(paths):
    return [
        pd.read_parquet(path, columns=["outcome"])["outcome"].to_numpy(np.float32)
        for path in paths
    ]


def real(args):
    folder = OUTPUT / "real"
    folder.mkdir(parents=True, exist_ok=True)
    directory = ROOT / "data" / "01_real_tables" / COLLECTION
    listing = pd.read_parquet(directory / "tables.parquet")
    paths = [directory / "tables" / name / "data.parquet" for name in listing["table"]]
    blocks = [paths[i : i + 200] for i in range(0, len(paths), 200)]
    with ProcessPoolExecutor(args.workers) as pool:
        outcomes = [o for block in pool.map(read_outcomes, blocks) for o in block]
    log(f"real: read {len(outcomes):,} tables of {COLLECTION}")
    index = listing[["table", "source", "outcome", "rows"]].rename(
        columns={"outcome": "channel"}
    )
    skab = skab_tables()
    skab_folder = folder / "skab_tables"
    for name, source, channel, table in skab:
        target = skab_folder / name
        target.mkdir(parents=True, exist_ok=True)
        table.to_parquet(target / "data.parquet", index=False)
        outcomes.append(table["outcome"].to_numpy(np.float32))
    index = pd.concat(
        [
            index.assign(path=[str(p.relative_to(ROOT)) for p in paths]),
            pd.DataFrame(
                {
                    "table": [t[0] for t in skab],
                    "source": "skab",
                    "channel": [t[2] for t in skab],
                    "rows": [len(t[3]) for t in skab],
                    "path": [
                        str((skab_folder / t[0] / "data.parquet").relative_to(ROOT))
                        for t in skab
                    ],
                }
            ),
        ],
        ignore_index=True,
    )
    log(f"real: {len(skab)} SKAB tables")
    features = describe_parallel(outcomes, args.workers)
    usable = features[SHAPE[0]].notna() | features[SHORT[0]].notna()
    usable &= index["rows"].to_numpy() >= WINDOW
    index["usable"] = usable.to_numpy()
    # A fixed split: the same tables are held out in every trial.
    order = index.loc[index["usable"], "table"].map(rank).sort_values().index
    index["split"] = "unused"
    index.loc[order, "split"] = "holdout"
    index.loc[order[:TRAIN_REAL], "split"] = "train"
    index.to_parquet(folder / "index.parquet", index=False)
    features.to_parquet(folder / "features.parquet", index=False)
    log(f"real: splits {index['split'].value_counts().to_dict()}")


# --- generated tables ------------------------------------------------------

_GENERATOR = None


def worker_generator():
    global _GENERATOR
    if _GENERATOR is None:
        sys.path.insert(0, str(GENERATION))
        import generate_operational_data as runner
        from scm_generator import OperationalSCMGenerator

        unused = Path(tempfile.gettempdir()) / "basin_blind_spots_unused"
        settings = runner.generator_settings()
        # A trial may change settings without editing the runner, so that two
        # trials can be drawn side by side: a JSON object of settings.
        settings.update(json.loads(os.environ.get("BLIND_SPOT_SETTINGS", "{}")))
        _GENERATOR = OperationalSCMGenerator(unused, **settings)
    return _GENERATOR


def extra_copies(generator, model, frame):
    """The copies a generation run writes of a table, as (kind, outcome)."""
    from generation_runtime import aggregate_frame, coarsen_frame

    copies = []
    if len(frame) > 512 and generator.coarse_copy_probability:
        rng = np.random.default_rng(
            np.random.SeedSequence([model["observation_seed"], 0xC0A25E])
        )
        if rng.random() < generator.coarse_copy_probability:
            window = int(rng.integers(2, 6))
            offset = int(rng.integers(window))
            copies.append(("coarse", coarsen_frame(frame, window, offset)))
    if generator.sign_inversion_probability:
        rng = np.random.default_rng(
            np.random.SeedSequence([model["observation_seed"], 0x519A])
        )
        if rng.random() < generator.sign_inversion_probability:
            inverted = frame.copy()
            inverted["outcome"] = -inverted["outcome"]
            copies.append(("sign_inverted", inverted))
    if len(frame) > 512 and generator.aggregate_copy_probability:
        rng = np.random.default_rng(
            np.random.SeedSequence([model["observation_seed"], 0xA663])
        )
        if rng.random() < generator.aggregate_copy_probability:
            window = int(rng.integers(2, 6))
            statistic = str(rng.choice(["min", "max", "mean"]))
            copies.append(("aggregate", aggregate_frame(frame, window, statistic)))
    return [(kind, part["outcome"].to_numpy(np.float32)) for kind, part in copies]


def parameters(model):
    """The unit's or pattern's own parameters, as plain numbers, for relating a
    table's realism to what was drawn (`k_<name>`; lists give their mean)."""
    found = {}
    plant = model.get("plant", {})
    for key, value in plant.items():
        if key in ("exports", "companion", "seed", "family", "outcome_channel"):
            continue
        if isinstance(value, bool):
            found[f"k_{key}"] = float(value)
        elif isinstance(value, (int, float)):
            found[f"k_{key}"] = float(value)
        elif (
            isinstance(value, list)
            and value
            and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in value
            )
        ):
            found[f"k_{key}"] = float(np.mean(value))
            found[f"k_{key}_count"] = float(len(value))
        elif isinstance(value, str):
            found[f"k_{key}_text"] = value
        elif isinstance(value, dict) and key == "profile":
            found["k_profile_form"] = str(value.get("form", "knots"))
    outcome = model.get("outcome", {})
    found["k_outcome_white"] = float(outcome.get("white_noise_scale", 0.0))
    found["k_outcome_noise_scale"] = float(outcome.get("noise", {}).get("scale", 0.0))
    found["k_profile_name"] = str(model.get("noise_profile", {}).get("name", ""))
    return found


def sample_block(jobs):
    """[(outcome, facts)] for the tables of some seeds, copies included."""
    from generator_realism import table_facts

    generator = worker_generator()
    results = []
    for seed, trend_free in jobs:
        generator.rng = np.random.default_rng(seed)
        model, frame = generator._sample_accepted_model(trend_free)
        facts = table_facts(model, frame)
        facts.update(seed=str(seed), copy="original")
        facts.update(parameters(model))
        results.append((frame["outcome"].to_numpy(np.float32), facts))
        for kind, values in extra_copies(generator, model, frame):
            results.append((values, {**facts, "copy": kind, "rows": int(len(values))}))
    return results


def basic_tables(count, seed):
    """Basic-shape tables at their share of a production run."""
    sys.path.insert(0, str(GENERATION))
    import generate_operational_data as runner
    from basic_shapes import ALL_SHAPES, shape_table

    counts = runner.basic_table_counts()
    share = {k: v / runner.NUM_TABLES for k, v in counts.items()}
    rng = np.random.default_rng([seed, 0xBA51C])
    results = []
    for code, kind in enumerate(ALL_SHAPES):
        number = int(rng.binomial(count, share.get(kind, 0.0)))
        for i in range(number):
            frame, description = shape_table(
                kind, np.random.default_rng([seed, code, i, 0xBA51C])
            )
            facts = {"copy": "basic", "plant": f"basic_{kind}", "rows": len(frame)}
            results.append((frame["outcome"].to_numpy(np.float32), facts))
    return results


def sample(args):
    sys.path.insert(0, str(GENERATION))
    import generate_operational_data as runner

    folder = OUTPUT / "trials" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    seeds = rng.integers(0, 2**63, size=args.tables)
    profiles = np.zeros(args.tables, dtype=bool)
    profiles[: math.ceil(args.tables * runner.TREND_FREE_FRACTION)] = True
    rng.shuffle(profiles)
    jobs = [(int(s), bool(p)) for s, p in zip(seeds, profiles)]
    blocks = [jobs[i : i + 16] for i in range(0, len(jobs), 16)]
    outcomes, facts = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for done, block in enumerate(pool.map(sample_block, blocks), 1):
            for values, fact in block:
                outcomes.append(values)
                facts.append(fact)
            if done % 100 == 0:
                log(f"sample: {done * 16:,} of {args.tables:,} tables")
    for values, fact in basic_tables(args.tables, args.seed):
        outcomes.append(values)
        facts.append(fact)
    lengths = np.array([len(v) for v in outcomes])
    np.savez_compressed(
        folder / "outcomes.npz",
        values=np.concatenate(outcomes),
        lengths=lengths,
    )
    table = pd.DataFrame(facts)
    table["rows"] = lengths
    table.to_parquet(folder / "tables.parquet", index=False)
    log(f"sample: {len(outcomes):,} tables ({table['copy'].value_counts().to_dict()})")
    features = describe_parallel(outcomes, args.workers)
    features.to_parquet(folder / "features.parquet", index=False)
    log(f"sample: described, in {folder}")


def load_outcomes(folder):
    data = np.load(folder / "outcomes.npz")
    edges = np.concatenate([[0], np.cumsum(data["lengths"])])
    values = data["values"]
    return [values[a:b] for a, b in zip(edges[:-1], edges[1:])]


# --- classifier ------------------------------------------------------------


def classifier(seed, workers):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        importance_type="gain",
        n_jobs=workers,
        random_state=seed,
        verbose=-1,
    )


def fit(args):
    from sklearn.metrics import roc_auc_score

    folder = OUTPUT / "trials" / args.name
    index = pd.read_parquet(OUTPUT / "real" / "index.parquet")
    real_features = pd.read_parquet(OUTPUT / "real" / "features.parquet")
    features = pd.read_parquet(folder / "features.parquet")
    tables = pd.read_parquet(folder / "tables.parquet")
    usable = (tables["rows"].to_numpy() >= WINDOW) & features[
        SHAPE[0]
    ].notna().to_numpy()
    usable |= (tables["rows"].to_numpy() >= WINDOW) & features[
        SHORT[0]
    ].notna().to_numpy()
    own = np.flatnonzero(usable)
    order = np.random.default_rng(args.split_seed).permutation(own)
    # Disjoint halves of the generated tables, each trained against the same
    # real tables: which generated tables a classifier sees moves the measure
    # by about 0.002, and the mean over the halves halves that.
    halves = max(1, min(args.halves, len(order) // TRAIN_SYNTHETIC))
    train_real = np.flatnonzero((index["split"] == "train").to_numpy())
    test_real = np.flatnonzero((index["split"] == "holdout").to_numpy())
    real_scores = np.zeros(len(test_real))
    own_total, own_count = np.zeros(len(tables)), np.zeros(len(tables))
    gain = np.zeros(len(FEATURE_NAMES))
    per_half = []
    for half in range(halves):
        train_own = order[half * TRAIN_SYNTHETIC : (half + 1) * TRAIN_SYNTHETIC]
        others = np.setdiff1d(own, train_own)
        data = np.concatenate(
            [real_features.to_numpy()[train_real], features.to_numpy()[train_own]]
        )
        label = np.r_[np.ones(len(train_real)), np.zeros(len(train_own))]
        scores = np.zeros(len(test_real))
        for seed in SEEDS:
            model = classifier(seed + 100 * half, args.workers)
            model.fit(pd.DataFrame(data, columns=FEATURE_NAMES), label)
            scores += model.predict_proba(real_features.iloc[test_real][FEATURE_NAMES])[
                :, 1
            ] / len(SEEDS)
            own_total[others] += model.predict_proba(
                features.iloc[others][FEATURE_NAMES]
            )[:, 1] / len(SEEDS)
            own_count[others] += 1 / len(SEEDS)
            gain += model.feature_importances_ / len(SEEDS) / halves
        per_half.append(
            {
                "mean_p_real": float(scores.mean()),
                "p95_p_real": float(np.quantile(scores, 0.95)),
            }
        )
        real_scores += scores / halves
    test_own = own[own_count[own] > 0]
    own_scores = own_total[test_own] / own_count[test_own]
    auc = roc_auc_score(
        np.r_[np.ones(len(test_real)), np.zeros(len(test_own))],
        np.r_[real_scores, own_scores],
    )
    held = index.iloc[test_real].assign(p_real=real_scores)
    by_source = held.groupby("source")["p_real"].agg(["mean", "count"])
    result = {
        "name": args.name,
        "train": {
            "real": int(len(train_real)),
            "synthetic": TRAIN_SYNTHETIC,
            "halves": halves,
        },
        "holdout": {"real": int(len(test_real)), "synthetic": int(len(test_own))},
        "per_half": per_half,
        "mean_p_real": float(real_scores.mean()),
        "p95_p_real": float(np.quantile(real_scores, 0.95)),
        "median_p_real": float(np.median(real_scores)),
        "share_above_0_99": float((real_scores > 0.99).mean()),
        "mean_logit": float(
            np.mean(
                np.log(
                    np.clip(real_scores, 1e-6, 1 - 1e-6)
                    / np.clip(1 - real_scores, 1e-6, 1)
                )
            )
        ),
        "synthetic_mean_p_real": float(own_scores.mean()),
        "auc": float(auc),
        "by_source": {
            s: round(float(v), 4) for s, v in by_source["mean"].sort_values().items()
        },
        "top_features": {
            FEATURE_NAMES[i]: round(float(gain[i] / gain.sum()), 4)
            for i in np.argsort(gain)[::-1][:20]
        },
    }
    held.sort_values("p_real", ascending=False).to_parquet(
        folder / "holdout_real.parquet", index=False
    )
    tables.iloc[test_own].assign(p_real=own_scores).to_parquet(
        folder / "holdout_synthetic.parquet", index=False
    )
    (folder / "score.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with open(OUTPUT / "trials.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(result) + "\n")
    print(
        f"trial {args.name}: mean P(real) {result['mean_p_real']:.4f}, "
        f"p95 {result['p95_p_real']:.4f}, median {result['median_p_real']:.4f}, "
        f"above 0.99 {result['share_above_0_99']:.3f}, mean logit "
        f"{result['mean_logit']:.3f}, AUC {auc:.4f}"
    )
    print(
        "per half:",
        [f"{h['mean_p_real']:.4f}/{h['p95_p_real']:.4f}" for h in per_half],
    )
    print("by source:", result["by_source"])
    print("top features:", result["top_features"])


def explain(args):
    """What makes the surest held-out real tables look real.

    One classifier (the first seed) is trained again; for the chosen tables
    (the `count` surest, of `source` if given) it reports the mean
    contribution of every descriptor to the log-odds of being real, the
    tables' median value of it, and where that value lies among the
    generated tables (the share of generated tables below it).
    """
    folder = OUTPUT / "trials" / args.name
    index = pd.read_parquet(OUTPUT / "real" / "index.parquet")
    real_features = pd.read_parquet(OUTPUT / "real" / "features.parquet")
    features = pd.read_parquet(folder / "features.parquet")
    tables = pd.read_parquet(folder / "tables.parquet")
    usable = np.flatnonzero(
        (tables["rows"].to_numpy() >= WINDOW)
        & (features[SHAPE[0]].notna() | features[SHORT[0]].notna()).to_numpy()
    )
    order = np.random.default_rng(args.split_seed).permutation(usable)
    train_own = order[:TRAIN_SYNTHETIC]
    train_real = np.flatnonzero((index["split"] == "train").to_numpy())
    data = pd.DataFrame(
        np.concatenate(
            [real_features.to_numpy()[train_real], features.to_numpy()[train_own]]
        ),
        columns=FEATURE_NAMES,
    )
    label = np.r_[np.ones(len(train_real)), np.zeros(len(train_own))]
    model = classifier(SEEDS[0], args.workers).fit(data, label)
    held = pd.read_parquet(folder / "holdout_real.parquet")
    if args.source:
        held = held[held["source"] == args.source]
    chosen = held.iloc[args.skip : args.skip + args.count]
    position = index.reset_index().set_index("table").loc[chosen["table"], "index"]
    values = real_features.iloc[position.to_numpy()][FEATURE_NAMES]
    contribution = model.predict_proba(values, pred_contrib=True)
    mean = pd.Series(contribution[:, :-1].mean(axis=0), index=FEATURE_NAMES)
    generated = features.iloc[usable]
    rows = []
    for name in mean.sort_values(ascending=False).index[: args.top]:
        median = float(values[name].median())
        column = generated[name].dropna().to_numpy()
        below = float((column < median).mean()) if len(column) else np.nan
        real_all = real_features[name].dropna().to_numpy()
        rows.append(
            (
                name,
                round(float(mean[name]), 3),
                round(median, 4),
                round(below, 3),
                round(float(np.median(column)), 4) if len(column) else np.nan,
                round(float(np.median(real_all)), 4),
            )
        )
    print(
        pd.DataFrame(
            rows,
            columns=[
                "descriptor",
                "contribution",
                "chosen_median",
                "generated_below",
                "generated_median",
                "all_real_median",
            ],
        ).to_string(index=False)
    )


# --- pictures --------------------------------------------------------------


def sheet(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = OUTPUT / "trials" / args.name
    held = pd.read_parquet(folder / "holdout_real.parquet")
    if args.source:
        held = held[held["source"] == args.source]
    chosen = held.iloc[args.skip : args.skip + args.count]
    columns = 4
    rows = math.ceil(len(chosen) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 2.2 * rows))
    for axis, (_, item) in zip(np.ravel(axes), chosen.iterrows()):
        values = pd.read_parquet(ROOT / item["path"], columns=["outcome"])["outcome"]
        axis.plot(values.to_numpy(np.float32), lw=0.6)
        axis.set_title(
            f"{item['source']} {item['table'][-6:]} p={item['p_real']:.3f}\n"
            f"{str(item['channel'])[:40]}",
            fontsize=7,
        )
        axis.tick_params(labelsize=6)
    for axis in np.ravel(axes)[len(chosen) :]:
        axis.axis("off")
    figure.tight_layout()
    name = args.output or f"sheet_{args.source or 'all'}_{args.skip}.png"
    figure.savefig(folder / name, dpi=80)
    log(f"sheet: {folder / name}")


def synthetic_sheet(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = OUTPUT / "trials" / args.name
    outcomes = load_outcomes(folder)
    tables = pd.read_parquet(folder / "tables.parquet")
    rng = np.random.default_rng(args.skip)
    long_enough = np.flatnonzero(tables["rows"].to_numpy() >= WINDOW)
    chosen = rng.choice(long_enough, args.count, replace=False)
    columns = 4
    rows = math.ceil(len(chosen) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(5 * columns, 2.2 * rows))
    for axis, position in zip(np.ravel(axes), chosen):
        item = tables.iloc[position]
        axis.plot(outcomes[position], lw=0.6)
        axis.set_title(
            f"{item.get('plant', '')} {item.get('noise_profile', '')} "
            f"{item.get('trend', '')} {item.get('copy', '')}",
            fontsize=7,
        )
        axis.tick_params(labelsize=6)
    figure.tight_layout()
    name = args.output or f"synthetic_{args.skip}.png"
    figure.savefig(folder / name, dpi=80)
    log(f"sheet: {folder / name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "step",
        choices=("real", "sample", "fit", "explain", "sheet", "synthetic_sheet"),
    )
    parser.add_argument("--name", default="trial")
    parser.add_argument("--tables", type=int, default=25000)
    parser.add_argument("--halves", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--split-seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--source", default=None)
    parser.add_argument("--skip", type=int, default=0)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--output", default=None)
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()
    {
        "real": real,
        "sample": sample,
        "fit": fit,
        "explain": explain,
        "sheet": sheet,
        "synthetic_sheet": synthetic_sheet,
    }[args.step](args)


if __name__ == "__main__":
    main()
