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
   weighted candidates, multiply, and so on. A table later passes with a
   chance of (product of the odds) / cap. This is the first stage.
3. `second`: the same for the candidates the first stage keeps, on the
   Chronos-2 embedding of the outcome beside its descriptors. It needs a
   sample of those candidates with their embeddings (`annealing_realism.py
   sample --kept`, then `series_embeddings.py`). The candidates that pass
   both stages become a trial that `annealing_realism.py score` can judge.
4. `refine`: move what the generator draws towards what the test keeps.
   Every candidate remembers the system it came from and the value every
   knob was drawn at; every range is moved towards the values of the kept
   candidates, every chance towards how often they took it, and the mix of
   systems towards the mix among the kept. The next pool then holds more
   tables worth keeping, and the test has to reject less.

This is rejection sampling with a learned ratio of densities. The kept tables
are draws of the generator, simulated causal models every one; the test only
decides which draws are kept, and it has seen descriptors and embeddings of
the benchmark series, not their values. Where the generator makes nothing
like a benchmark series, the test has nothing to keep: it shifts the mix, it
does not invent.

    python src/13_dataset_similarity/annealing_filter.py pool --tables 200000
    python src/13_dataset_similarity/annealing_filter.py fit --acceptance 0.125
    python src/13_dataset_similarity/annealing_realism.py sample --kept --name kept --tables 26000
    python src/13_dataset_similarity/series_embeddings.py --windows <kept>/windows.npy --output <kept>/embeddings.npy
    python src/13_dataset_similarity/annealing_filter.py second --name kept --acceptance 0.4
    python src/13_dataset_similarity/annealing_realism.py score --name kept_second
    python src/13_dataset_similarity/annealing_filter.py refine

Both chains are written to `src/01_data_generation/annealing_filter/`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import gzip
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
FOLDS = 4  # Classifiers per round; each has not seen one part of the data.


def draw_block(seeds):
    """(descriptors, system, knob draws) of one unfiltered candidate per seed."""
    global _GENERATOR
    if _GENERATOR is None:
        sys.path.insert(0, str(GENERATION))
        from annealing_generator import AnnealingSCMGenerator

        _GENERATOR = AnnealingSCMGenerator(OUTPUT / "unused", realism_filter=False)
    windows, systems, drawn = [], [], []
    for seed in seeds:
        _GENERATOR.rng = np.random.default_rng(seed)
        draws = []
        model, frame = _GENERATOR._sample_accepted_model(draws=draws)
        drawn.append(list(draws))
        windows.append(
            frame["outcome"].to_numpy(dtype=np.float32)[-generator_realism.POINTS :]
        )
        systems.append(model["system"])
    table = series_features.describe_many(np.stack(windows))
    return table[:, : len(series_features.FEATURES)].astype(np.float32), systems, drawn


def pool(args):
    seeds = [
        int(s) for s in np.random.default_rng(args.seed).integers(0, 2**63, args.tables)
    ]
    blocks = [seeds[start : start + 64] for start in range(0, len(seeds), 64)]
    features, systems, drawn = [], [], []
    with ProcessPoolExecutor(args.workers) as workers:
        for done, (table, names, draws) in enumerate(
            workers.map(draw_block, blocks), 1
        ):
            features.append(table)
            systems += names
            drawn += draws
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
    with gzip.open(OUTPUT / "pool_draws.json.gz", "wt", encoding="utf-8") as handle:
        json.dump([draws for draws, kept in zip(drawn, keep) if kept], handle)
    log(f"pool: {int(keep.sum()):,} candidates described, in {OUTPUT / 'pool.npz'}")


def booster(seed, workers, trees, wide=False):
    """The classifier of one round; `wide` for the 768 numbers of an embedding."""
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=trees,
        learning_rate=0.06,
        num_leaves=15 if wide else 31,
        min_child_samples=40,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.3 if wide else 0.7,
        reg_lambda=5.0,
        n_jobs=workers,
        random_state=seed,
        verbose=-1,
    )


def chain(real, real_weights, candidates, args, prefix, wide, say):
    """Fit the rounds of one stage; (product of the odds per candidate, history).

    Every round trains FOLDS classifiers, each without one part of the data,
    and all of them are stored. Here a candidate is weighed by the one that
    did not train on it. The generator weighs a table by one of them, picked
    at random: a table it draws has been seen by none, and what it keeps is
    then what is measured here. One classifier trained on everything would
    make the same mistakes on every table, and those would be learnable.
    """
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    folder = GENERATION / "annealing_filter"
    folder.mkdir(exist_ok=True)
    data = np.concatenate([real, candidates])
    label = np.arange(len(data)) < len(real)
    weights = np.full(len(candidates), 1.0 / len(candidates))
    product, history = np.ones(len(candidates)), []
    for round_index in range(args.rounds):
        both = np.concatenate([real_weights, weights]) * len(data)
        scores = np.zeros(len(data))
        folds = StratifiedKFold(FOLDS, shuffle=True, random_state=round_index)
        for fold, (train, test) in enumerate(folds.split(data, label)):
            model = booster(round_index, args.workers, args.trees, wide)
            model.fit(data[train], label[train], sample_weight=both[train])
            scores[test] = model.predict_proba(data[test])[:, 1]
            text = model.booster_.model_to_string()
            stored = folder / f"{prefix}round_{round_index}_fold_{fold}.txt.gz"
            stored.write_bytes(gzip.compress(text.encode("utf-8"), mtime=0))
        chance = np.clip(scores[~label], 1e-4, 1 - 1e-4)
        auc = float(roc_auc_score(label, scores, sample_weight=both))
        product = product * chance / (1 - chance)
        weights = product / product.sum()
        history.append(
            {
                "round": round_index,
                "auc_before": auc,
                "effective_candidates": counting(weights),
            }
        )
        log(
            f"{say}: round {round_index}: told from benchmark series with AUC {auc:.4f}; "
            f"after weighting, {counting(weights):,.0f} candidates count"
        )
        if counting(weights) < args.minimum:
            log(f"{say}: too few candidates count; stopping here")
            break
    return product, history


def capped(product, acceptance):
    """(chance of being kept per candidate, cap) so that `acceptance` of them is kept."""
    raw = product / product.mean()
    low, high = 1e-9, float(raw.max())
    for _ in range(80):
        middle = np.sqrt(low * high)
        if np.minimum(1.0, raw / middle).mean() > acceptance:
            low = middle
        else:
            high = middle
    # The cap is in units of the product of odds, which the generator computes.
    return np.minimum(1.0, raw / high), high * float(product.mean())


def store_facts(name, kept, cap, candidates, history, more=None):
    facts = {
        "rounds": len(history),
        "folds": FOLDS,
        "cap": cap,
        "acceptance": float(kept.mean()),
        "always_kept_share": float((kept >= 1.0).mean()),
        "candidates": int(candidates),
        "history": history,
        **(more or {}),
    }
    (GENERATION / "annealing_filter" / name).write_text(
        json.dumps(facts, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return facts


def fit(args):
    """Fit the first stage on the descriptors of the pool."""
    index, real_features, _ = generator_realism.load_reference()
    chosen, _, real_weights = annealing_realism.real_rows(index, real_features)
    names = list(series_features.FEATURES)
    real = real_features.loc[chosen, names].to_numpy(dtype=np.float32)
    saved = np.load(OUTPUT / "pool.npz")
    candidates, systems = saved["features"][:, : len(names)], saved["systems"]
    folder = GENERATION / "annealing_filter"
    folder.mkdir(exist_ok=True)
    # A second stage belongs to the first stage it was fitted behind.
    for old in [*folder.glob("*round_*"), folder / "embedding.json"]:
        old.unlink(missing_ok=True)
    product, history = chain(real, real_weights, candidates, args, "", False, "fit")
    kept, cap = capped(product, args.acceptance)
    by_system = pd.DataFrame({"system": systems, "kept": kept}).groupby("system")[
        "kept"
    ]
    share = by_system.sum() / kept.sum()
    facts = store_facts(
        "filter.json",
        kept,
        cap,
        len(candidates),
        history,
        {
            "kept_by_system": {
                str(n): round(float(v), 4) for n, v in by_system.mean().items()
            },
            "share_of_kept": {str(n): round(float(v), 4) for n, v in share.items()},
        },
    )
    # The candidates the stage keeps, by classifiers that did not train on
    # them: a trial redraws exactly these tables from their seeds.
    passed = np.random.default_rng(args.seed).random(len(kept)) < kept
    np.save(OUTPUT / "pool_kept.npy", saved["seeds"][passed])
    # For refine: how much every candidate is wanted, in units of the cap.
    # Above 1 a candidate is always kept and still too rare: the generator
    # should draw more like it.
    np.save(OUTPUT / "pool_ratio.npy", product / cap)
    np.save(OUTPUT / "pool_weights.npy", np.minimum(product / cap, args.clip))
    log(
        f"fit: {facts['rounds']} rounds, {facts['acceptance']:.1%} of the candidates kept"
    )
    table = pd.DataFrame({"kept": by_system.mean(), "share of kept": share})
    print(table.sort_values("share of kept", ascending=False).round(4).to_string())


def second(args):
    """Fit the second stage on the candidates the first stage keeps.

    `--name` is a sample of those candidates (annealing_realism.py sample
    --kept) with its embeddings. The stage sees the embedding and, again,
    the descriptors: what the first stage left of a difference in them, it
    can still weigh. The candidates that pass, by classifiers that did not
    train on them, become the trial `<name>_second`.
    """
    index, real_features, real_vectors = generator_realism.load_reference()
    chosen, _, real_weights = annealing_realism.real_rows(index, real_features)
    names = list(series_features.FEATURES)
    real = np.concatenate(
        [
            real_vectors[chosen],
            real_features.loc[chosen, names].to_numpy(dtype=np.float32),
        ],
        axis=1,
    )
    source = OUTPUT / "trials" / args.name
    vectors = np.load(source / "embeddings.npy")
    described = pd.read_parquet(source / "features.parquet")[names].to_numpy(
        dtype=np.float32
    )
    usable = np.isfinite(vectors).all(axis=1) & np.isfinite(described[:, 0])
    candidates = np.concatenate([vectors, described], axis=1)[usable]
    for old in (GENERATION / "annealing_filter").glob("embedding_round_*"):
        old.unlink()
    product, history = chain(
        real, real_weights, candidates, args, "embedding_", True, "second"
    )
    kept, cap = capped(product, args.acceptance)
    facts = store_facts("embedding.json", kept, cap, len(candidates), history)
    passed = np.zeros(len(vectors), dtype=bool)
    passed[usable] = np.random.default_rng(args.seed).random(len(kept)) < kept
    target = OUTPUT / "trials" / f"{args.name}_second"
    target.mkdir(parents=True, exist_ok=True)
    np.save(target / "embeddings.npy", vectors[passed])
    np.save(target / "windows.npy", np.load(source / "windows.npy")[passed])
    for name in ("features.parquet", "tables.parquet"):
        pd.read_parquet(source / name)[passed].reset_index(drop=True).to_parquet(
            target / name
        )
    # For refine: how much every pool candidate is wanted after both stages,
    # in units of the caps. A candidate has an embedding only if the first
    # stage's draw kept it; one that was always kept there counts for its
    # full weight, so that what is wanted is not cut off at what was kept.
    seeds = np.load(source / "seeds.npy")
    pool_seeds = np.load(OUTPUT / "pool.npz")["seeds"]
    first = np.load(OUTPUT / "pool_ratio.npy")
    position = {int(seed): row for row, seed in enumerate(pool_seeds)}
    wanted, ratio = np.zeros(len(pool_seeds)), np.zeros(len(vectors))
    ratio[usable] = product / cap
    for seed, value in zip(seeds, ratio):
        row = position[int(seed)]
        wanted[row] = max(1.0, first[row]) * value
    np.save(OUTPUT / "pool_weights.npy", np.minimum(wanted, args.clip))
    log(
        f"second: {facts['rounds']} rounds, {facts['acceptance']:.1%} of the kept candidates "
        f"kept again: {int(passed.sum()):,} tables in trial {target.name}"
    )


def counting(weights):
    """How many equally weighted candidates these weights are worth."""
    weights = np.asarray(weights, dtype=float)
    return float(weights.sum() ** 2 / max((weights**2).sum(), 1e-300))


def refine(args):
    """Move the ranges of every system, and the mix of systems, towards what is wanted.

    A candidate counts for its weight in units of the cap, also above 1: a
    candidate that is always kept stands for tables the generator draws too
    rarely, and the ranges and the mix move towards those most.
    """
    sys.path.insert(0, str(GENERATION))
    import annealing_tuning
    from annealing_generator import BROAD, broad_knobs
    from annealing_systems import SETTINGS_FILE, SYSTEM_WEIGHTS

    systems = np.load(OUTPUT / "pool.npz")["systems"]
    kept = np.load(OUTPUT / "pool_weights.npy")
    with gzip.open(OUTPUT / "pool_draws.json.gz", "rt", encoding="utf-8") as handle:
        drawn = json.load(handle)
    settings = (
        json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        if SETTINGS_FILE.exists()
        else {}
    )
    rng = np.random.default_rng(args.seed)
    moved = 0
    for system in sorted(set(systems)):
        rows = np.flatnonzero(systems == system)
        if counting(kept[rows]) < args.enough:
            continue
        knobs = (
            broad_knobs() if system == BROAD else annealing_tuning.known_knobs(system)
        )
        values = {}
        for row in rows:
            for name, value in drawn[row]:
                found = values.setdefault(name, ([], []))
                found[0].append(value)
                found[1].append(kept[row])
        current = dict(settings.get(system, {}))
        for name, (found, weights) in values.items():
            weights = np.asarray(weights)
            if name not in knobs or counting(weights) < args.enough:
                continue
            # The kept candidates, as a sample: drawn by their chance of being kept.
            chosen = rng.choice(len(found), size=400, p=weights / weights.sum())
            kind, default = knobs[name]
            current[name] = annealing_tuning.moved(
                kind, default, current.get(name, default), [found[i] for i in chosen]
            )
            moved += 1
        settings[system] = current
    # The mix of systems: halfway to the mix among the kept candidates.
    total = sum(SYSTEM_WEIGHTS.values())
    mix = {}
    for system, weight in SYSTEM_WEIGHTS.items():
        share = float(kept[systems == system].sum() / kept.sum())
        mix[system] = max(0.002, 0.5 * weight / total + 0.5 * share)
    # A table of the main generator takes some twenty times as long to draw
    # as a system's: its share of the draws is held at `--broad-share`.
    others = sum(share for system, share in mix.items() if system != BROAD)
    mix[BROAD] = min(mix[BROAD], others * args.broad_share / (1 - args.broad_share))
    whole = sum(mix.values())
    mix = {system: round(100 * share / whole, 3) for system, share in mix.items()}
    settings["system_weights"] = mix
    SETTINGS_FILE.write_text(
        json.dumps(settings, indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    log(f"refine: {moved} ranges and chances moved; the mix of systems, in percent:")
    print(pd.Series(mix).sort_values(ascending=False).round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("pool", "fit", "second", "refine"))
    parser.add_argument(
        "--name", default=None, help="second: the sample of kept candidates"
    )
    parser.add_argument("--tables", type=int, default=200000)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument(
        "--acceptance",
        type=float,
        default=None,
        help="share of the candidates a stage keeps (fit: 0.125, second: 0.4)",
    )
    parser.add_argument("--minimum", type=float, default=300.0)
    parser.add_argument(
        "--enough",
        type=float,
        default=40.0,
        help="refine: kept candidates a system or knob needs before it is moved",
    )
    parser.add_argument(
        "--clip",
        type=float,
        default=20.0,
        help="the most one candidate counts for in refine, in units of the cap",
    )
    parser.add_argument(
        "--broad-share",
        type=float,
        default=0.3,
        help="refine: the largest share of the draws the main generator may get",
    )
    args = parser.parse_args()
    if args.acceptance is None:
        args.acceptance = 0.4 if args.step == "second" else 0.125
    {"pool": pool, "fit": fit, "second": second, "refine": refine}[args.step](args)


if __name__ == "__main__":
    main()
