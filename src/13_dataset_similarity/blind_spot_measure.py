"""The blind-spot measure with every source of noise fixed, and its analysis.

blind_spots.py draws and describes the tables; this module judges them.

    python src/13_dataset_similarity/blind_spots.py sample --name T --tables 50000
    python src/13_dataset_similarity/blind_spot_measure.py split
    python src/13_dataset_similarity/blind_spot_measure.py fit --name T
    python src/13_dataset_similarity/blind_spot_measure.py analyze --name T

- Real tables: one fixed half for training, the other half held out, chosen
  by a hash of the table name (`split`, once).
- Generated tables: 40,000 for training and 10,000 held out as a synthetic
  test set, by a fixed permutation of the sample.
- Models: LightGBM and a random forest, each with one fixed seed. The classes
  get equal total weight, so that a probability of 0.5 still means "cannot
  tell"; with 40,000 against 12,000 the raw prior would pull every
  probability towards 0.23.
- Measure: the mean and the 95th percentile of P(real) on the held-out real
  tables, for both models; and how surely the synthetic test tables are
  called synthetic.

`analyze` explains the random forest: permutation importance on the held-out
tables, and SHAP values of the surest real and the surest synthetic tables.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from blind_spots import COLLECTION, FEATURE_NAMES, OUTPUT, SHAPE, SHORT, WINDOW, log

TRAIN_GENERATED = 40_000
TEST_GENERATED = 10_000
SEED = 7
SPLIT = OUTPUT / "real" / "split_half.parquet"
# A second split: by recording (source, stretch and channel), so that no
# recording has tables on both sides and a classifier cannot recognise one.
RECORDING_SPLIT = OUTPUT / "real" / "split_recording.parquet"


def split(args):
    index = pd.read_parquet(OUTPUT / "real" / "index.parquet")
    usable = index[index["usable"]].copy()
    usable["rank"] = usable["table"].map(
        lambda name: hashlib.sha256(f"half:{name}".encode()).hexdigest()
    )
    # A fixed threshold, not a cut at the middle: a table keeps its half when
    # tables are added to the collection (round 2, real_v4).
    usable["split"] = np.where(usable["rank"] < "8", "train", "holdout")
    usable[["table", "split"]].to_parquet(SPLIT, index=False)
    log(f"split: {usable['split'].value_counts().to_dict()}")
    listing = pd.read_parquet(
        Path(__file__).resolve().parents[2]
        / "data"
        / "01_real_tables"
        / COLLECTION
        / "tables.parquet",
        columns=["table", "stretch"],
    )
    usable = usable.merge(listing, on="table", how="left")
    recording = (
        usable["source"]
        + "|"
        + usable["stretch"].fillna("")
        + "|"
        + usable["channel"].astype(str)
    )
    rank = recording.map(lambda r: hashlib.sha256(f"rec:{r}".encode()).hexdigest())
    usable["split"] = np.where(rank < "8", "train", "holdout")
    usable[["table", "split"]].to_parquet(RECORDING_SPLIT, index=False)
    log(f"split by recording: {usable['split'].value_counts().to_dict()}")


def load_real():
    index = pd.read_parquet(OUTPUT / "real" / "index.parquet")
    features = pd.read_parquet(OUTPUT / "real" / "features.parquet")
    chosen = pd.read_parquet(SPLIT).set_index("table")["split"]
    index["split"] = index["table"].map(chosen).fillna("unused")
    return index, features


def load_generated(name):
    folder = OUTPUT / "trials" / name
    tables = pd.read_parquet(folder / "tables.parquet")
    features = pd.read_parquet(folder / "features.parquet")
    usable = np.flatnonzero(
        (tables["rows"].to_numpy() >= WINDOW)
        & (features[SHAPE[0]].notna() | features[SHORT[0]].notna()).to_numpy()
    )
    order = np.random.default_rng(SEED).permutation(usable)
    if len(order) < TRAIN_GENERATED + 2000:
        raise SystemExit(f"{name}: {len(order):,} usable generated tables; sample more")
    # 40,000 to train on; up to 10,000 of the rest are the synthetic test set.
    train = order[:TRAIN_GENERATED]
    test = order[TRAIN_GENERATED : TRAIN_GENERATED + TEST_GENERATED]
    return folder, tables, features, train, test


def models(workers):
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import RandomForestClassifier

    return {
        "lgbm": LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            class_weight="balanced",
            n_jobs=workers,
            random_state=SEED,
            verbose=-1,
        ),
        "forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced",
            n_jobs=workers,
            random_state=SEED,
        ),
    }


def training_data(index, real_features, features, train):
    real_train = np.flatnonzero((index["split"] == "train").to_numpy())
    data = pd.concat(
        [
            real_features.iloc[real_train][FEATURE_NAMES],
            features.iloc[train][FEATURE_NAMES],
        ],
        ignore_index=True,
    )
    label = np.r_[np.ones(len(real_train)), np.zeros(len(train))]
    return data, label


def fit(args):
    from sklearn.metrics import roc_auc_score

    index, real_features = load_real()
    folder, tables, features, train, test = load_generated(args.name)
    data, label = training_data(index, real_features, features, train)
    real_test = np.flatnonzero((index["split"] == "holdout").to_numpy())
    held = index.iloc[real_test][["table", "source", "channel", "path"]].copy()
    synthetic = tables.iloc[test].copy()
    result = {
        "name": args.name,
        "real_train": int(label.sum()),
        "generated_train": int(len(train)),
        "real_test": int(len(real_test)),
        "generated_test": int(len(test)),
    }
    for kind, model in models(args.workers).items():
        model.fit(data.to_numpy(), label)
        real_p = model.predict_proba(
            real_features.iloc[real_test][FEATURE_NAMES].to_numpy()
        )[:, 1]
        own_p = model.predict_proba(features.iloc[test][FEATURE_NAMES].to_numpy())[:, 1]
        held[f"p_{kind}"] = real_p
        synthetic[f"p_{kind}"] = own_p
        by_source = held.groupby("source")[f"p_{kind}"].mean().sort_values()
        result[kind] = {
            "mean": float(real_p.mean()),
            "p95": float(np.quantile(real_p, 0.95)),
            "median": float(np.median(real_p)),
            "above_0_99": float((real_p > 0.99).mean()),
            "synthetic_mean": float(own_p.mean()),
            "synthetic_below_0_01": float((own_p < 0.01).mean()),
            "auc": float(
                roc_auc_score(
                    np.r_[np.ones(len(real_p)), np.zeros(len(own_p))],
                    np.r_[real_p, own_p],
                )
            ),
            "by_source": {s: round(float(v), 4) for s, v in by_source.items()},
        }
        log(
            f"{args.name} {kind}: P(real|real) mean {result[kind]['mean']:.4f}, p95 "
            f"{result[kind]['p95']:.4f}, AUC {result[kind]['auc']:.4f}, "
            f"P(real|generated) mean {result[kind]['synthetic_mean']:.4f}, "
            f"obviously generated {result[kind]['synthetic_below_0_01']:.3f}"
        )
        print(f"  {kind} by source:", result[kind]["by_source"])
    # The second measure: real tables split by recording.
    by_recording = pd.read_parquet(RECORDING_SPLIT).set_index("table")["split"]
    side = index["table"].map(by_recording).fillna("unused").to_numpy()
    real_train, real_hold = (
        np.flatnonzero(side == "train"),
        np.flatnonzero(side == "holdout"),
    )
    data_r = pd.concat(
        [
            real_features.iloc[real_train][FEATURE_NAMES],
            features.iloc[train][FEATURE_NAMES],
        ],
        ignore_index=True,
    )
    label_r = np.r_[np.ones(len(real_train)), np.zeros(len(train))]
    for kind, model in models(args.workers).items():
        model.fit(data_r.to_numpy(), label_r)
        p_r = model.predict_proba(
            real_features.iloc[real_hold][FEATURE_NAMES].to_numpy()
        )[:, 1]
        result[kind]["by_recording"] = {
            "mean": float(p_r.mean()),
            "p95": float(np.quantile(p_r, 0.95)),
        }
        log(
            f"{args.name} {kind} split by recording: P(real|real) mean "
            f"{p_r.mean():.4f}, p95 {np.quantile(p_r, 0.95):.4f}"
        )
    held.to_parquet(folder / "measure_real.parquet", index=False)
    synthetic.to_parquet(folder / "measure_synthetic.parquet")
    (folder / "measure.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with open(OUTPUT / "measure.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(result) + "\n")


def coverage(args):
    """Round 3's measure: can the generator reach each real table at all?

    Every descriptor is mapped to its rank among the usable real tables
    (missing: -0.25), so the scale is the same for every trial. The yardstick
    is the distance at which real tables have real company: the median
    distance from a held-out real table to its nearest real training table.
    A held-out real table is covered when a generated training table lies
    within that distance of it. Real tables would cover half of the held-out
    tables by this rule; unlike P(real), the rule does not ask for more
    generated tables where a source has more sibling tables, and adding
    generated tables somewhere can never uncover a table. Reported per
    source, over all tables, and as the mean over sources (each source
    counts once), with the median distance to the nearest generated table.

    Beside it, the withheld-source score: P(real) of a source's held-out
    tables under a LightGBM whose real training half holds no table of that
    source (does unseen real data look generated?).
    """
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import QuantileTransformer

    index, real = load_real()
    folder, tables, features, train, _ = load_generated(args.name)
    usable = index["split"].isin(["train", "holdout"]).to_numpy()
    held = (index["split"] == "holdout").to_numpy()
    scale = QuantileTransformer(
        n_quantiles=500, output_distribution="uniform", random_state=SEED
    ).fit(real.loc[usable, FEATURE_NAMES])

    def place(frame):
        return np.nan_to_num(scale.transform(frame[FEATURE_NAMES]), nan=-0.25)

    z_held = place(real[held])
    company = NearestNeighbors(n_jobs=args.workers).fit(
        place(real[(index["split"] == "train").to_numpy()])
    )
    real_distance = company.kneighbors(z_held, 1)[0][:, 0]
    yardstick = float(np.median(real_distance))
    neighbours = NearestNeighbors(n_jobs=args.workers).fit(place(features.iloc[train]))
    distance, nearest = neighbours.kneighbors(z_held, 1)
    distance, nearest = distance[:, 0], nearest[:, 0]
    frame = index.loc[held, ["table", "source", "channel"]].copy()
    frame["distance"] = distance
    frame["covered"] = distance <= yardstick
    # For reference: what the real training tables themselves would cover.
    frame["covered_by_real"] = real_distance <= yardstick
    frame["nearest_plant"] = tables.iloc[train]["plant"].to_numpy()[nearest]
    # The withheld-source score.
    data, label = training_data(index, real, features, train)
    real_count = int(label.sum())
    train_source = index.loc[index["split"] == "train", "source"].to_numpy()
    frame["withheld"] = np.nan
    held_x = real.loc[held, FEATURE_NAMES].to_numpy()
    for source in frame["source"].unique():
        keep = np.r_[train_source != source, np.ones(len(data) - real_count, bool)]
        model = models(args.workers)["lgbm"].fit(data.to_numpy()[keep], label[keep])
        rows = (frame["source"] == source).to_numpy()
        frame.loc[rows, "withheld"] = model.predict_proba(held_x[rows])[:, 1]
    by_source = frame.groupby("source")["covered"].mean().sort_values()
    result = {
        "name": args.name,
        "coverage": float(frame["covered"].mean()),
        "coverage_by_source_mean": float(by_source.mean()),
        "coverage_by_source": {s: round(float(v), 4) for s, v in by_source.items()},
        "yardstick": yardstick,
        "real_reference_by_source": {
            s: round(float(v), 4)
            for s, v in frame.groupby("source")["covered_by_real"].mean().items()
        },
        "distance_median": float(frame["distance"].median()),
        "distance_by_source": {
            s: round(float(v), 3)
            for s, v in frame.groupby("source")["distance"].median().items()
        },
        "withheld_mean": float(frame["withheld"].mean()),
        "withheld_p95": float(frame["withheld"].quantile(0.95)),
        "withheld_by_source": {
            s: round(float(v), 4)
            for s, v in frame.groupby("source")["withheld"].mean().items()
        },
    }
    log(
        f"{args.name} coverage: {result['coverage']:.4f} of tables, "
        f"{result['coverage_by_source_mean']:.4f} mean over sources (within "
        f"{yardstick:.3f}; median distance {result['distance_median']:.3f}); withheld "
        f"source P(real) mean {result['withheld_mean']:.4f}, p95 "
        f"{result['withheld_p95']:.4f}"
    )
    print("  coverage by source:", result["coverage_by_source"])
    frame.to_parquet(folder / "coverage.parquet", index=False)
    (folder / "coverage.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    with open(OUTPUT / "coverage.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(result) + "\n")


def analyze(args):
    """Permutation importance and SHAP values of the random forest.

    The forest is trained again: with its fixed seed it is the one `fit` used.
    """
    import shap
    from sklearn.inspection import permutation_importance

    index, real_features = load_real()
    folder, tables, features, train, test = load_generated(args.name)
    data, label = training_data(index, real_features, features, train)
    forest = models(args.workers)["forest"].fit(data.to_numpy(), label)
    held = pd.read_parquet(folder / "measure_real.parquet")
    synthetic = pd.read_parquet(folder / "measure_synthetic.parquet")
    real_test = np.flatnonzero((index["split"] == "holdout").to_numpy())
    evaluation = pd.concat(
        [
            real_features.iloc[real_test][FEATURE_NAMES],
            features.iloc[test][FEATURE_NAMES],
        ],
        ignore_index=True,
    )
    label = np.r_[np.ones(len(real_test)), np.zeros(len(test))]
    rng = np.random.default_rng(SEED)
    chosen = rng.choice(
        len(label), min(len(label), args.permutation_rows), replace=False
    )
    importance = permutation_importance(
        forest,
        evaluation.to_numpy()[chosen],
        label[chosen],
        scoring="roc_auc",
        n_repeats=3,
        random_state=SEED,
        n_jobs=args.workers,
    )
    permutation = pd.Series(importance.importances_mean, index=FEATURE_NAMES)
    permutation.sort_values(ascending=False).to_frame("auc_drop").to_csv(
        folder / "permutation_importance.csv"
    )
    print("permutation importance (AUC drop):")
    print(permutation.sort_values(ascending=False).head(args.top).round(4).to_string())

    explainer = shap.TreeExplainer(forest)
    real_rows = held.sort_values("p_forest", ascending=False).head(args.count)
    position = index.reset_index().set_index("table").loc[real_rows["table"], "index"]
    real_x = real_features.iloc[position.to_numpy()][FEATURE_NAMES]
    own_rows = synthetic.sort_values("p_forest").head(args.count)
    own_x = features.loc[own_rows.index, FEATURE_NAMES]
    for title, x, rows in (
        ("surest real", real_x, real_rows),
        ("surest synthetic", own_x, own_rows),
    ):
        values = explainer.shap_values(x.to_numpy(), check_additivity=False)
        values = values[..., 1] if values.ndim == 3 else values[1]
        frame = pd.DataFrame(values, columns=FEATURE_NAMES)
        summary = pd.DataFrame(
            {
                "mean_shap": frame.mean(),
                "mean_abs": frame.abs().mean(),
                "median_value": x.median().to_numpy(),
                "real_median": real_features[FEATURE_NAMES].median().to_numpy(),
                "generated_median": features.iloc[train][FEATURE_NAMES]
                .median()
                .to_numpy(),
            }
        )
        order = summary["mean_shap"].abs().sort_values(ascending=False).index
        summary.loc[order].to_csv(folder / f"shap_{title.replace(' ', '_')}.csv")
        print(f"\nSHAP, {title} ({len(x)} tables):")
        print(summary.loc[order].head(args.top).round(4).to_string())
        group = "source" if "source" in rows else "plant"
        print(f"by {group}:", rows[group].value_counts().head(10).to_dict())
        if group == "source":
            for source, part in frame.groupby(rows["source"].to_numpy()):
                if len(part) >= 20:
                    top = part.mean().sort_values(ascending=False).head(6)
                    print(f"  {source} ({len(part)}):", top.round(3).to_dict())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("split", "fit", "coverage", "analyze"))
    parser.add_argument("--name", default="trial")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--permutation-rows", type=int, default=8000)
    args = parser.parse_args()
    {"split": split, "fit": fit, "coverage": coverage, "analyze": analyze}[args.step](
        args
    )


if __name__ == "__main__":
    main()
