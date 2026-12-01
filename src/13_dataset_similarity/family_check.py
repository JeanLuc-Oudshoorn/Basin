"""How close does one kind of generated table come to a group of real tables?

The inner loop before a trial: draw tables of one plant family or pattern
through the training generator (every table gets that family), describe them
as blind_spots.py does, and train a random forest to tell them from the
chosen real tables (training half only). An AUC near 0.5 means the family
makes tables like them; the descriptors that separate the two most say what
to change.

    python src/13_dataset_similarity/family_check.py --family daily_load \
        --sources electricity --tables 2000

`--setting NAME=VALUE` overrides a setting of generate_operational_data.py
for the draw (repeatable), e.g. `--setting RESOLUTION_PROBABILITY=0`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from blind_spots import FEATURE_NAMES, GENERATION, OUTPUT, describe_outcomes, log


def draw(seeds, family, overrides):
    sys.path.insert(0, str(GENERATION))
    import generate_operational_data as runner
    from scm_generator import OperationalSCMGenerator

    settings = runner.generator_settings()
    for key, value in overrides.items():
        settings[key] = value
    weights = dict.fromkeys(runner.PLANT_WEIGHTS, 0.0)
    weights[family] = 1.0
    settings.update(plant_weights=weights, plant_probability=1.0)
    generator = OperationalSCMGenerator("unused", **settings)
    outcomes = []
    for seed in seeds:
        generator.rng = np.random.default_rng(seed)
        model, frame = generator._sample_accepted_model(True)
        outcomes.append(frame["outcome"].to_numpy(np.float32))
    return describe_outcomes(outcomes), outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--family", required=True)
    parser.add_argument("--sources", required=True, help="comma-separated")
    parser.add_argument("--channels", default=None, help="comma-separated")
    parser.add_argument("--tables", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--setting", action="append", default=[])
    parser.add_argument("--plot", default=None)
    args = parser.parse_args()
    overrides = {}
    for item in args.setting:
        key, value = item.split("=", 1)
        overrides[key.lower()] = json.loads(value)
    seeds = list(range(args.seed, args.seed + args.tables))
    blocks = [seeds[i : i + 50] for i in range(0, len(seeds), 50)]
    with ProcessPoolExecutor(args.workers) as pool:
        parts = list(
            pool.map(partial(draw, family=args.family, overrides=overrides), blocks)
        )
    generated = pd.DataFrame(
        np.concatenate([p[0] for p in parts]), columns=FEATURE_NAMES
    )
    outcomes = [o for p in parts for o in p[1]]
    keep = generated["short_acf_1"].notna() | generated["exact_repeat"].notna()
    keep &= np.array([len(o) >= 512 for o in outcomes])
    generated = generated[keep.to_numpy()]
    index = pd.read_parquet(OUTPUT / "real" / "index.parquet")
    real = pd.read_parquet(OUTPUT / "real" / "features.parquet")
    split = pd.read_parquet(OUTPUT / "real" / "split_half.parquet").set_index("table")
    chosen = index["source"].isin(args.sources.split(","))
    if args.channels:
        chosen &= index["channel"].isin(args.channels.split(","))
    chosen &= index["table"].map(split["split"]).eq("train")
    target = real[chosen.to_numpy()]
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict

    data = pd.concat([target, generated])[FEATURE_NAMES].to_numpy()
    label = np.r_[np.ones(len(target)), np.zeros(len(generated))]
    forest = RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=5,
        class_weight="balanced",
        n_jobs=args.workers,
        random_state=7,
    )
    score = cross_val_predict(forest, data, label, cv=4, method="predict_proba")[:, 1]
    auc = roc_auc_score(label, score)
    forest.fit(data, label)
    importance = pd.Series(forest.feature_importances_, FEATURE_NAMES)
    top = importance.sort_values(ascending=False).index[:15]
    log(
        f"{args.family} vs {args.sources}: AUC {auc:.3f}; real P(real) mean "
        f"{score[label == 1].mean():.3f}, p95 {np.quantile(score[label == 1], 0.95):.3f}"
        f" ({len(target)} real, {len(generated)} generated)"
    )
    print(
        pd.DataFrame(
            {
                "importance": importance[top].round(3),
                "real_median": target[top].median().round(3),
                "generated_median": generated[top].median().round(3),
                "generated_q10": generated[top].quantile(0.1).round(3),
                "generated_q90": generated[top].quantile(0.9).round(3),
            }
        ).to_string()
    )
    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(4, 4, figsize=(20, 9))
        long_enough = [o for o in outcomes if len(o) >= 512]
        for axis, values in zip(np.ravel(axes)[:8], long_enough[:8]):
            axis.plot(values, lw=0.6)
            axis.set_title("generated", fontsize=8)
        rows = index[chosen].sample(8, random_state=1)
        for axis, (_, item) in zip(np.ravel(axes)[8:], rows.iterrows()):
            axis.plot(
                pd.read_parquet(ROOT_PATH / item["path"], columns=["outcome"])[
                    "outcome"
                ].to_numpy(np.float32),
                lw=0.6,
            )
            axis.set_title(
                f"real {item['source']} {str(item['channel'])[:30]}", fontsize=8
            )
        figure.tight_layout()
        figure.savefig(args.plot, dpi=55)


ROOT_PATH = Path(__file__).resolve().parents[2]

if __name__ == "__main__":
    main()
