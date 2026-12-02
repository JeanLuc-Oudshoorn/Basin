"""Train the parameter guide of the training generator from a blind-spot trial.

    python src/13_dataset_similarity/guide_train.py vectors --name T --seed 11
    python src/13_dataset_similarity/guide_train.py oof --name T
    python src/13_dataset_similarity/guide_train.py fit --name T

`vectors` rebuilds the causal model of every original table of trial T from
its seed (the sample's seeds and trend quota are reproducible) and stores its
parameter vector (parameter_guide.model_vector). `oof` gives every usable
generated table an out-of-fold P(real) (LightGBM, real training half against
the other folds of generated tables). `fit` trains a LightGBM regression from
the vector to the log-odds of that probability, reports how well it predicts
on tables it has not seen, and writes the guide to
src/01_data_generation/parameter_guide/guide.txt.

The trial must have been drawn with the generator as it is now.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from blind_spots import FEATURE_NAMES, GENERATION, OUTPUT, SHAPE, SHORT, WINDOW, log

GUIDE = GENERATION / "parameter_guide"


def rebuild(jobs):
    sys.path.insert(0, str(GENERATION))
    from blind_spots import worker_generator
    from parameter_guide import model_vector

    generator = worker_generator()
    rows = []
    for seed, trend_free in jobs:
        generator.rng = np.random.default_rng(seed)
        model, _ = generator._sample_accepted_model(trend_free)
        rows.append((str(seed), model_vector(model)))
    return rows


def vectors(args):
    sys.path.insert(0, str(GENERATION))
    import generate_operational_data as runner

    folder = OUTPUT / "trials" / args.name
    tables = pd.read_parquet(folder / "tables.parquet")
    rng = np.random.default_rng(args.seed)
    seeds = rng.integers(0, 2**63, size=args.tables)
    profiles = np.zeros(args.tables, dtype=bool)
    profiles[: math.ceil(args.tables * runner.TREND_FREE_FRACTION)] = True
    rng.shuffle(profiles)
    jobs = [(int(s), bool(p)) for s, p in zip(seeds, profiles)]
    blocks = [jobs[i : i + 50] for i in range(0, len(jobs), 50)]
    with ProcessPoolExecutor(args.workers) as pool:
        found = dict(row for part in pool.map(rebuild, blocks) for row in part)
    original = (tables["copy"] == "original").to_numpy()
    width = len(next(iter(found.values())))
    matrix = np.full((len(tables), width), np.nan)
    for i in np.flatnonzero(original):
        matrix[i] = found[str(tables["seed"].iloc[i])]
    np.save(folder / "guide_vectors.npy", matrix)
    log(f"vectors: {original.sum():,} originals rebuilt")


def oof(args):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blind_spot_measure import load_real, models

    folder = OUTPUT / "trials" / args.name
    index, real_features = load_real()
    tables = pd.read_parquet(folder / "tables.parquet")
    features = pd.read_parquet(folder / "features.parquet")
    usable = np.flatnonzero(
        (tables["rows"].to_numpy() >= WINDOW)
        & (features[SHAPE[0]].notna() | features[SHORT[0]].notna()).to_numpy()
    )
    real_train = np.flatnonzero((index["split"] == "train").to_numpy())
    folds = np.random.default_rng(7).integers(0, 5, len(usable))
    score = np.full(len(tables), np.nan)
    for fold in range(5):
        train, test = usable[folds != fold], usable[folds == fold]
        data = np.concatenate(
            [
                real_features.iloc[real_train][FEATURE_NAMES].to_numpy(),
                features.iloc[train][FEATURE_NAMES].to_numpy(),
            ]
        )
        label = np.r_[np.ones(len(real_train)), np.zeros(len(train))]
        model = models(args.workers)["lgbm"].fit(data, label)
        score[test] = model.predict_proba(
            features.iloc[test][FEATURE_NAMES].to_numpy()
        )[:, 1]
    np.save(folder / "guide_oof.npy", score)
    log(
        f"oof: {np.isfinite(score).sum():,} tables scored, mean {np.nanmean(score):.4f}"
    )


def near(args):
    """For every usable generated table, minus its distance to the nearest
    real training table, in the scale of the coverage measure (round 3): a
    model whose table lands close to real tables helps to cover them."""
    from blind_spot_measure import SEED, load_real
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import QuantileTransformer

    folder = OUTPUT / "trials" / args.name
    index, real = load_real()
    tables = pd.read_parquet(folder / "tables.parquet")
    features = pd.read_parquet(folder / "features.parquet")
    usable = np.flatnonzero(
        (tables["rows"].to_numpy() >= WINDOW)
        & (features[SHAPE[0]].notna() | features[SHORT[0]].notna()).to_numpy()
    )
    known = index["split"].isin(["train", "holdout"]).to_numpy()
    scale = QuantileTransformer(
        n_quantiles=500, output_distribution="uniform", random_state=SEED
    ).fit(real.loc[known, FEATURE_NAMES])

    def place(frame):
        return np.nan_to_num(scale.transform(frame[FEATURE_NAMES]), nan=-0.25)

    company = NearestNeighbors(n_jobs=args.workers).fit(
        place(real[(index["split"] == "train").to_numpy()])
    )
    score = np.full(len(tables), np.nan)
    score[usable] = -company.kneighbors(place(features.iloc[usable]), 1)[0][:, 0]
    np.save(folder / "guide_near.npy", score)
    log(
        f"near: {len(usable):,} tables, median distance {-np.nanmedian(score):.3f}, "
        f"within 1.162: {np.nanmean(score[usable] >= -1.162):.3f}"
    )


def fit(args):
    import lightgbm
    from scipy.stats import spearmanr

    sys.path.insert(0, str(GENERATION))
    from parameter_guide import FAMILIES

    # Several trials (comma-separated) drawn with the same generator may be
    # pooled; P(real) is standardised within each trial, as each has its own
    # classifier.
    parts = []
    for name in args.name.split(","):
        folder = OUTPUT / "trials" / name
        matrix = np.load(folder / "guide_vectors.npy")
        if args.target == "both":
            closeness = np.load(folder / "guide_near.npy")
            chance = np.clip(np.load(folder / "guide_oof.npy"), 1e-4, 1 - 1e-4)
            odds = np.log(chance / (1 - chance))
            keep = (
                np.isfinite(closeness)
                & np.isfinite(odds)
                & np.isfinite(matrix).any(axis=1)
            )
            odds = (odds[keep] - odds[keep].mean()) / odds[keep].std()
            parts.append((matrix[keep], closeness[keep], odds))
        else:
            score = np.load(folder / f"guide_{args.target}.npy")
            keep = np.isfinite(score) & np.isfinite(matrix).any(axis=1)
            parts.append((matrix[keep], score[keep], None))
    x = np.concatenate([part[0] for part in parts])
    if args.target == "both":
        # Closeness and P(real) with equal weight, in units of distance.
        closeness = np.concatenate([part[1] for part in parts])
        odds = np.concatenate([part[2] for part in parts])
        y = (closeness + closeness.std() * odds) / np.sqrt(2)
    elif args.target == "near":
        y = np.concatenate([part[1] for part in parts])
    else:
        p = np.clip(np.concatenate([part[1] for part in parts]), 1e-4, 1 - 1e-4)
        y = np.log(p / (1 - p))
    folds = np.random.default_rng(7).integers(0, 5, len(y))
    predicted = np.zeros(len(y))
    parameters = dict(
        objective="regression",
        learning_rate=0.05,
        num_leaves=31,
        min_data_in_leaf=40,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        verbose=-1,
        seed=7,
        num_threads=args.workers,
    )
    for fold in range(5):
        booster = lightgbm.train(
            parameters, lightgbm.Dataset(x[folds != fold], y[folds != fold]), 400
        )
        predicted[folds == fold] = booster.predict(x[folds == fold])
    rho = spearmanr(predicted, y).statistic
    r2 = 1 - np.mean((predicted - y) ** 2) / np.var(y)
    top = predicted >= np.quantile(predicted, 0.75)
    log(
        f"guide: {len(y):,} tables, out-of-fold Spearman {rho:.3f}, R2 {r2:.3f}; "
        f"mean target of the predicted best quarter {y[top].mean():.4f} "
        f"against {y.mean():.4f} overall"
    )
    booster = lightgbm.train(parameters, lightgbm.Dataset(x, y), 400)
    output = Path(args.output) if args.output else GUIDE
    output.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(output / "guide.txt"))
    quantiles = {
        str(q): float(np.quantile(predicted, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)
    }
    (output / "guide.json").write_text(
        json.dumps(
            {
                "trial": args.name,
                "target": args.target,
                "tables": int(len(y)),
                "spearman": float(rho),
                "r2": float(r2),
                "predicted_quantiles": quantiles,
                # Only the families it has seen (column 0 is the family's
                # code); a family added later is not judged by it.
                "families": [
                    family
                    for code, family in enumerate(FAMILIES)
                    if (x[:, 0] == code).any()
                ],
            },
            indent=2,
        )
    )
    for written in (output / "guide.txt", output / "guide.json"):
        # Line ends as the repository keeps them, whatever the platform.
        text = written.read_bytes().replace(b"\r\n", b"\n").rstrip(b"\n")
        written.write_bytes(text + b"\n")
    log(f"guide written to {output}; predicted log-odds quantiles {quantiles}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("vectors", "oof", "near", "fit"))
    parser.add_argument("--target", choices=("oof", "near", "both"), default="oof")
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--tables", type=int, default=50000)
    parser.add_argument("--workers", type=int, default=10)
    # Where `fit` writes the guide (default: the generator's own folder).
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    {"vectors": vectors, "oof": oof, "near": near, "fit": fit}[args.step](args)


if __name__ == "__main__":
    main()
