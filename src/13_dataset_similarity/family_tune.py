"""Move the ranges of one tunable family towards a kind of real record.

A cross-entropy loop over the knobs of `operational_patterns.KNOBS[family]`:
draw tables of the family with knobs spread over the current ranges, train a
random forest to tell them from the chosen real tables (the training half
only), score every drawn table out of fold, and move each range towards the
knobs of the quarter that looks most real. The family's own tables are
drawn directly (pattern and stored resolution), with a gently varying
demand; the causal model around them is left out for speed.

    python src/13_dataset_similarity/family_tune.py --family metered_load \
        --sources electricity --rounds 8

A range never shrinks by more than a quarter per round (a cross-entropy
update with fixed quantiles shrinks ranges even without any signal). The
final ranges are printed and saved to results/model/blind_spots/tuning/.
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


def draw(seeds, family, knobs):
    sys.path.insert(0, str(GENERATION))
    import operational_patterns as patterns
    from measurement_layer import store_decimal

    patterns.KNOBS[family] = {name: tuple(value) for name, value in knobs.items()}
    outcomes, chosen = [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        rows = 2056 if rng.random() < 0.5 else int(rng.integers(512, 2057))
        length = rows + int(rng.integers(128, 600))
        spec = patterns.sample_pattern(rng, rows, family)
        spec["family"] = family
        drive = 1 + 0.3 * patterns._wander(rng, length, 300.0, 1.0)
        values, _ = patterns.simulate_pattern(spec, drive, rng)
        stored = spec.get("levels_stored", spec.get("levels"))
        if family in patterns.OWN_STORAGE and isinstance(stored, (int, float)):
            values = store_decimal(values, stored)
        outcomes.append(values[-rows:].astype(np.float32))
        chosen.append(dict(spec["knobs"]))
    return describe_outcomes(outcomes), chosen


def update(knobs, elite, everyone):
    """New ranges: towards the elite, never shrinking more than a quarter."""
    new = {}
    for name, (kind, low, high) in knobs.items():
        values = np.array([k[name] for k in elite], dtype=float)
        if kind == "prob":
            share = float(values.mean())
            new[name] = (
                kind,
                float(np.clip(0.5 * low + 0.5 * share, 0.02, 0.98)),
                None,
            )
            continue
        if kind == "log":
            values, lo, hi = np.log(values), np.log(low), np.log(high)
        else:
            lo, hi = float(low), float(high)
        q_low, q_high = np.quantile(values, [0.05, 0.95])
        width = hi - lo
        target_low, target_high = 0.5 * lo + 0.5 * q_low, 0.5 * hi + 0.5 * q_high
        if target_high - target_low < 0.75 * width:
            middle = (target_low + target_high) / 2
            target_low, target_high = middle - 0.375 * width, middle + 0.375 * width
        if kind == "log":
            target_low, target_high = np.exp(target_low), np.exp(target_high)
        if kind == "int":
            target_low, target_high = (
                round(target_low),
                max(round(target_low), round(target_high)),
            )
        new[name] = (kind, float(target_low), float(target_high))
    return new


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--family", required=True)
    parser.add_argument("--sources", required=True)
    parser.add_argument("--channels", default=None)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--tables", type=int, default=800)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    sys.path.insert(0, str(GENERATION))
    import operational_patterns as patterns
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import cross_val_predict

    knobs = {name: tuple(value) for name, value in patterns.KNOBS[args.family].items()}
    index = pd.read_parquet(OUTPUT / "real" / "index.parquet")
    real = pd.read_parquet(OUTPUT / "real" / "features.parquet")
    split = pd.read_parquet(OUTPUT / "real" / "split_half.parquet").set_index("table")
    chosen = index["source"].isin(args.sources.split(","))
    if args.channels:
        chosen &= index["channel"].isin(args.channels.split(","))
    chosen &= index["table"].map(split["split"]).eq("train")
    target = real[chosen.to_numpy()][FEATURE_NAMES]
    history = []
    for round_number in range(args.rounds + 1):
        seeds = list(
            range(round_number * 100_000, round_number * 100_000 + args.tables)
        )
        blocks = [seeds[i : i + 40] for i in range(0, len(seeds), 40)]
        with ProcessPoolExecutor(args.workers) as pool:
            parts = list(
                pool.map(partial(draw, family=args.family, knobs=knobs), blocks)
            )
        generated = pd.DataFrame(
            np.concatenate([p[0] for p in parts]), columns=FEATURE_NAMES
        )
        drawn = [k for p in parts for k in p[1]]
        data = pd.concat([target, generated]).to_numpy()
        label = np.r_[np.ones(len(target)), np.zeros(len(generated))]
        forest = RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=args.workers,
            random_state=7,
        )
        score = cross_val_predict(forest, data, label, cv=4, method="predict_proba")[
            :, 1
        ]
        auc = roc_auc_score(label, score)
        own = score[label == 0]
        history.append(
            {
                "round": round_number,
                "auc": float(auc),
                "generated_mean_p_real": float(own.mean()),
                "knobs": knobs,
            }
        )
        log(
            f"{args.family} round {round_number}: AUC {auc:.3f}, generated P(real) mean {own.mean():.3f}"
        )
        if round_number == args.rounds:
            break
        elite = [drawn[i] for i in np.argsort(own)[::-1][: len(own) // 4]]
        knobs = update(knobs, elite, drawn)
    best = min(history, key=lambda h: h["auc"])
    folder = OUTPUT / "tuning"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{args.family}.json").write_text(
        json.dumps({"best": best, "history": history}, indent=2)
    )
    log(f"best round {best['round']}: AUC {best['auc']:.3f}")
    for name, value in best["knobs"].items():
        print(f'        "{name}": {tuple(value)},')


if __name__ == "__main__":
    main()
