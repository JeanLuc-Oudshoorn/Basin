"""Fit the acceptance test of the annealing generator.

The annealing generator draws a table and then decides whether to keep it.
The decision is made by a chain of classifiers that this step fits:

1. `pool`: draw many candidate tables without the test and describe the
   latest 512 points of every outcome (the 56 descriptors).
2. `fit`: train a classifier to tell the benchmark series (operational
   benchmarks, IND-Eval, public datasets, each group counting a third) from
   the candidates. Its odds say how much more often a series with these
   descriptors occurs among the benchmark series than among the candidates.
   Weight every candidate by its odds, train the next classifier against the
   weighted candidates, multiply, and so on. A table is later kept with a
   chance of (product of the odds) / cap.

This is rejection sampling with a learned ratio of densities. The kept tables
are draws of the generator, simulated causal models every one; the test only
decides which draws are kept, and it has seen descriptors of the benchmark
series, not their values. Where the generator makes nothing like a benchmark
series, the test has nothing to keep: it shifts the mix, it does not invent.

    python src/13_dataset_similarity/annealing_filter.py pool --tables 200000
    python src/13_dataset_similarity/annealing_filter.py fit --rounds 3 --acceptance 0.05

The chain is written to `src/01_data_generation/annealing_filter/`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import annealing_realism
import generator_realism
import numpy as np
import pandas as pd
import series_features

ROOT = Path(__file__).resolve().parents[2]
GENERATION = ROOT / "src" / "01_data_generation"
OUTPUT = annealing_realism.OUTPUT
log = generator_realism.log
_GENERATOR = None


def draw_block(seeds):
    """(descriptors, system) of one unfiltered candidate per seed."""
    global _GENERATOR
    if _GENERATOR is None:
        sys.path.insert(0, str(GENERATION))
        from annealing_generator import AnnealingSCMGenerator

        _GENERATOR = AnnealingSCMGenerator(OUTPUT / "unused", realism_filter=False)
    windows, systems = [], []
    for seed in seeds:
        _GENERATOR.rng = np.random.default_rng(seed)
        model, frame = _GENERATOR._sample_accepted_model()
        windows.append(
            frame["outcome"].to_numpy(dtype=np.float32)[-generator_realism.POINTS :]
        )
        systems.append(model["system"])
    table = series_features.describe_many(np.stack(windows))
    return table[:, : len(series_features.FEATURES)].astype(np.float32), systems


def pool(args):
    seeds = [
        int(s) for s in np.random.default_rng(args.seed).integers(0, 2**63, args.tables)
    ]
    blocks = [seeds[start : start + 64] for start in range(0, len(seeds), 64)]
    features, systems = [], []
    with ProcessPoolExecutor(args.workers) as workers:
        for done, (table, names) in enumerate(workers.map(draw_block, blocks), 1):
            features.append(table)
            systems += names
            if done % 400 == 0:
                log(f"pool: {done * 64:,} of {args.tables:,} candidates")
    features = np.concatenate(features)
    keep = np.isfinite(features[:, 0])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    np.savez(
        OUTPUT / "pool.npz",
        features=features[keep],
        systems=np.array(systems)[keep],
        seeds=np.array(seeds, dtype=np.uint64)[keep],
    )
    log(f"pool: {int(keep.sum()):,} candidates described, in {OUTPUT / 'pool.npz'}")


def booster(seed, workers, trees):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=trees,
        learning_rate=0.06,
        num_leaves=31,
        min_child_samples=40,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_lambda=5.0,
        n_jobs=workers,
        random_state=seed,
        verbose=-1,
    )


def fit(args):
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    index, real_features, _ = generator_realism.load_reference()
    chosen, _, real_weights = annealing_realism.real_rows(index, real_features)
    names = list(series_features.FEATURES)
    real = real_features.loc[chosen, names].to_numpy(dtype=np.float32)
    saved = np.load(OUTPUT / "pool.npz")
    candidates, systems = saved["features"], saved["systems"]
    data = np.concatenate([real, candidates])
    label = np.arange(len(data)) < len(real)
    weights = np.full(len(candidates), 1.0 / len(candidates))
    product = np.ones(
        len(candidates)
    )  # Of the odds of every round, as the generator computes it.
    folder = GENERATION / "annealing_filter"
    folder.mkdir(exist_ok=True)
    for old in folder.glob("round_*.txt"):
        old.unlink()
    history = []
    for round_index in range(args.rounds):
        both = np.concatenate([real_weights, weights]) * len(data)
        # Out-of-fold odds of every candidate: a candidate is weighed by
        # classifiers that did not train on it.
        scores = np.zeros(len(data))
        folds = StratifiedKFold(4, shuffle=True, random_state=round_index)
        for train, test in folds.split(data, label):
            model = booster(round_index, args.workers, args.trees)
            model.fit(data[train], label[train], sample_weight=both[train])
            scores[test] = model.predict_proba(data[test])[:, 1]
        chance = np.clip(scores[~label], 1e-4, 1 - 1e-4)
        odds = chance / (1 - chance)
        auc = float(roc_auc_score(label, scores, sample_weight=both))
        final = booster(round_index, args.workers, args.trees)
        final.fit(data, label, sample_weight=both)
        stored = folder / f"round_{round_index}.txt"
        final.booster_.save_model(str(stored))
        stored.write_bytes(stored.read_bytes().replace(b"\r\n", b"\n"))
        product = product * odds
        weights = product / product.sum()
        effective = float(1.0 / (weights**2).sum())
        history.append(
            {"round": round_index, "auc_before": auc, "effective_candidates": effective}
        )
        log(
            f"fit: round {round_index}: candidates told from benchmark series with AUC "
            f"{auc:.4f}; after weighting, {effective:,.0f} candidates count"
        )
        if effective < args.minimum:
            log("fit: too few candidates count; stopping here")
            break
    rounds = len(history)
    # The cap: a table is kept with chance weight / cap, so that the wanted
    # share of the candidates is kept. Weights above the cap are always kept.
    raw = product / product.mean()
    low, high = 1e-9, float(raw.max())
    for _ in range(80):
        middle = np.sqrt(low * high)
        if np.minimum(1.0, raw / middle).mean() > args.acceptance:
            low = middle
        else:
            high = middle
    kept = np.minimum(1.0, raw / high)
    facts = {
        "rounds": rounds,
        # In units of the product of odds, which the generator computes.
        "cap": high * float(product.mean()),
        "acceptance": float(kept.mean()),
        "always_kept_share": float((raw >= high).mean()),
        "candidates": int(len(candidates)),
        "history": history,
    }
    by_system = pd.DataFrame({"system": systems, "kept": kept}).groupby("system")[
        "kept"
    ]
    facts["kept_by_system"] = {
        str(name): round(float(value), 4) for name, value in by_system.mean().items()
    }
    share = by_system.sum() / kept.sum()
    facts["share_of_kept"] = {
        str(name): round(float(value), 4) for name, value in share.items()
    }
    (folder / "filter.json").write_text(
        json.dumps(facts, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    # The candidates the test would keep, by the odds of classifiers that did
    # not train on them: a trial can redraw exactly these tables from their
    # seeds instead of drawing twenty candidates for every kept one.
    passed = np.random.default_rng(args.seed).random(len(kept)) < kept
    np.save(OUTPUT / "pool_kept.npy", saved["seeds"][passed])
    log(f"fit: {rounds} rounds, {facts['acceptance']:.1%} of the candidates kept")
    table = pd.DataFrame(
        {"kept": by_system.mean(), "share of kept": share}
    ).sort_values("share of kept", ascending=False)
    print(table.round(4).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("pool", "fit"))
    parser.add_argument("--tables", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--acceptance", type=float, default=0.05)
    parser.add_argument("--minimum", type=float, default=2000.0)
    args = parser.parse_args()
    {"pool": pool, "fit": fit}[args.step](args)


if __name__ == "__main__":
    main()
