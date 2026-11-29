"""How easily are the annealing generator's series told from the benchmark series?

One classifier (LightGBM) is trained to tell generated series from the real
series of the benchmarks taken together: the operational benchmarks,
IND-Eval and the public datasets, each group counting equally. It is scored
on series it was not trained on (five folds, three divisions, windows of one
recording in one fold); every real source is seen in training. The score is
the mean of the AUC on the descriptors and the AUC on the Chronos-2
embeddings: 1.0 means always told apart, 0.5 means not at all.

    python src/13_dataset_similarity/annealing_realism.py sample --name trial
    python src/13_dataset_similarity/series_embeddings.py --windows ... --output ...
    python src/13_dataset_similarity/annealing_realism.py score --name trial
    python src/13_dataset_similarity/annealing_realism.py tune --system solar_fine

`sample` draws through the generator, acceptance test and all, which takes
some twenty draws per table. `sample --kept` instead redraws the candidates
of the pool that the first stage of the test keeps (annealing_filter.py); the
second stage then makes a trial of those that pass it as well.

`tune` is the quick look while building one kind of system: a few hundred
tables of that system, without the acceptance test, against its counterpart
datasets (or `--datasets`), descriptors only, with the descriptors that tell
them apart.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import generator_realism
import numpy as np
import pandas as pd
import series_features

ROOT = Path(__file__).resolve().parents[2]
GENERATION = ROOT / "src" / "01_data_generation"
OUTPUT = ROOT / "results" / "model" / "annealing_generator"
REAL_GROUPS = ("operational", "ind_eval", "public")
POINTS = generator_realism.POINTS
log = generator_realism.log

_GENERATORS = {}


def worker_generator(tested=True):
    """The generator as it is used, or without its acceptance test."""
    if tested not in _GENERATORS:
        sys.path.insert(0, str(GENERATION))
        from annealing_generator import AnnealingSCMGenerator

        wanted = None if tested else False
        _GENERATORS[tested] = AnnealingSCMGenerator(
            OUTPUT / "unused", realism_filter=wanted
        )
    return _GENERATORS[tested]


def sample_block(jobs, system=None, tested=True):
    """(latest points or None, facts) of the tables of some seeds."""
    generator = worker_generator(tested)
    results = []
    for seed in jobs:
        generator.rng = np.random.default_rng(seed)
        model, frame = generator._sample_accepted_model(system=system)
        values = frame["outcome"].to_numpy(dtype=np.float32)
        facts = {
            "seed": str(seed),
            "system": model["system"],
            "outcome": str(model["outcome"])
            if isinstance(model["outcome"], str)
            else "outcome",
            "rows": len(frame),
            "covariates": frame.shape[1] - 2,
            "draws": generator.attempts,
        }
        results.append((values[-POINTS:] if len(values) >= POINTS else None, facts))
    return results


def draw(tables, seed, workers, system=None, tested=True):
    seeds = [int(s) for s in np.random.default_rng(seed).integers(0, 2**63, tables)]
    blocks = [seeds[start : start + 32] for start in range(0, tables, 32)]
    windows, facts = [], []
    with ProcessPoolExecutor(workers) as pool:
        for block in pool.map(
            partial(sample_block, system=system, tested=tested), blocks
        ):
            for values, fact in block:
                if values is not None:
                    windows.append(values)
                    facts.append(fact)
    return np.stack(windows), pd.DataFrame(facts)


def redraw(seeds, workers):
    """The tables of given seeds, drawn again without the acceptance test."""
    blocks = [seeds[start : start + 32] for start in range(0, len(seeds), 32)]
    windows, facts = [], []
    with ProcessPoolExecutor(workers) as pool:
        for block in pool.map(partial(sample_block, tested=False), blocks):
            for values, fact in block:
                windows.append(values)
                facts.append(fact)
    return np.stack(windows), pd.DataFrame(facts)


def sample(args):
    folder = OUTPUT / "trials" / args.name
    folder.mkdir(parents=True, exist_ok=True)
    if args.kept:
        # The candidates of the pool that the acceptance test keeps.
        seeds = [int(s) for s in np.load(OUTPUT / "pool_kept.npy")]
        chosen = np.random.default_rng(args.seed).permutation(len(seeds))[: args.tables]
        windows, facts = redraw([seeds[i] for i in chosen], args.workers)
        np.save(
            folder / "seeds.npy", np.array([seeds[i] for i in chosen], dtype=np.uint64)
        )
    else:
        windows, facts = draw(args.tables, args.seed, args.workers)
    np.save(folder / "windows.npy", windows)
    facts.to_parquet(folder / "tables.parquet", index=False)
    generator_realism.describe(windows, args.workers).to_parquet(
        folder / "features.parquet", index=False
    )
    log(f"sample: {len(windows):,} tables described, in {folder}")


def real_rows(index, features):
    """Rows of the real groups with a shape, and a weight that makes each group equal."""
    names = list(series_features.FEATURES)
    chosen = index["group"].isin(REAL_GROUPS).to_numpy()
    chosen = chosen & features[names[0]].notna().to_numpy()
    groups = index["group"].to_numpy()[chosen]
    sizes = pd.Series(groups).value_counts()
    weights = np.array([1.0 / (len(sizes) * sizes[g]) for g in groups])
    return chosen, groups, weights


def pooled_scores(real, real_weights, real_keys, own, seed, workers, wide):
    """Out-of-fold chance of being real, both sides with the same total weight."""
    from sklearn.model_selection import StratifiedGroupKFold

    data = np.concatenate([real, own])
    positive = np.arange(len(data)) < len(real)
    weights = np.concatenate([real_weights, np.full(len(own), 1.0 / len(own))])
    keys = np.concatenate([real_keys, [f"generated|{i}" for i in range(len(own))]])
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    scores, gain = np.zeros(len(data)), np.zeros(data.shape[1])
    for train, test in folds.split(data, positive, keys):
        model = generator_realism.classifier(seed, workers, wide)
        model.set_params(class_weight=None)
        model.fit(
            data[train], positive[train], sample_weight=weights[train] * len(train)
        )
        scores[test] = model.predict_proba(data[test])[:, 1]
        gain += model.feature_importances_ / 5
    return scores, positive, weights, gain


def score(args):
    from sklearn.metrics import roc_auc_score

    index, real_features, real_vectors = generator_realism.load_reference()
    folder = OUTPUT / "trials" / args.name
    features = pd.read_parquet(folder / "features.parquet")
    vectors = np.load(folder / "embeddings.npy")
    tables = pd.read_parquet(folder / "tables.parquet")
    names = list(series_features.FEATURES)
    shaped = features[names[0]].notna().to_numpy()
    chosen, groups, real_weights = real_rows(index, real_features)
    real_keys = index["key"].to_numpy()[chosen]
    datasets = index["dataset"].to_numpy()[chosen]
    result = {"name": args.name, "synthetic_series": int(shaped.sum())}
    told = np.zeros(int(shaped.sum()))
    real_score = np.zeros(int(chosen.sum()))
    for kind, real, own, wide in (
        (
            "descriptors",
            real_features.loc[chosen, names].to_numpy(),
            features.loc[shaped, names].to_numpy(),
            False,
        ),
        ("embeddings", real_vectors[chosen], vectors[shaped], True),
    ):
        runs = [
            pooled_scores(real, real_weights, real_keys, own, seed, args.workers, wide)
            for seed in generator_realism.SPLIT_SEEDS
        ]
        positive, weights = runs[0][1], runs[0][2]
        result[kind] = float(
            np.mean(
                [roc_auc_score(positive, run[0], sample_weight=weights) for run in runs]
            )
        )
        scores = np.mean([run[0] for run in runs], axis=0)
        real_score += scores[positive] / 2
        # A generated series' part in the AUC: the weighted share of real series above it.
        order = np.argsort(scores[positive])
        cumulative = np.cumsum(real_weights[order])
        below = np.searchsorted(
            scores[positive][order], scores[~positive], side="right"
        )
        told += (1 - np.concatenate([[0.0], cumulative])[below]) / 2
        if kind == "descriptors":
            gain = np.mean([run[3] for run in runs], axis=0)
            top = np.argsort(gain)[::-1][:10]
            result["top_descriptors"] = {
                names[i]: round(float(gain[i] / gain.sum()), 3) for i in top
            }
        result[f"{kind}_groups"] = {
            group: float(
                roc_auc_score(
                    np.concatenate(
                        [np.ones((groups == group).sum()), np.zeros((~positive).sum())]
                    ),
                    np.concatenate(
                        [scores[positive][groups == group], scores[~positive]]
                    ),
                )
            )
            for group in REAL_GROUPS
        }
        log(f"score: {kind} AUC {result[kind]:.4f}")
    result["score"] = (result["descriptors"] + result["embeddings"]) / 2
    result["groups"] = {
        g: (result["descriptors_groups"][g] + result["embeddings_groups"][g]) / 2
        for g in REAL_GROUPS
    }
    # Per real dataset: how surely its series are taken for real (1: always, 0.5: a coin).
    per_dataset = {}
    for dataset in np.unique(datasets):
        inside = datasets == dataset
        per_dataset[str(dataset)] = {
            "series": int(inside.sum()),
            "taken_for_real": round(float(real_score[inside].mean()), 3),
        }
    result["datasets"] = per_dataset
    kept = tables[shaped].reset_index(drop=True).assign(told=told)
    by_system = kept.groupby("system")["told"].agg(["mean", "size"])
    result["systems"] = {
        str(system): {"tables": int(row["size"]), "told": round(float(row["mean"]), 3)}
        for system, row in by_system.iterrows()
    }
    (folder / "score.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    kept.to_parquet(folder / "likeness.parquet", index=False)
    with open(OUTPUT / "trials.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(result) + "\n")
    print(summary(result))
    return result


def summary(result):
    groups = " | ".join(f"{g} {result['groups'][g]:.4f}" for g in REAL_GROUPS)
    lines = [
        f"trial {result['name']}: score {result['score']:.4f} "
        f"(descriptors {result['descriptors']:.4f}, embeddings {result['embeddings']:.4f}; "
        f"{result['synthetic_series']:,} generated series)",
        f"per group: {groups}",
        "systems (share of real series scoring above the system's tables; 0.5 is a coin):",
    ]
    for system, entry in sorted(
        result["systems"].items(), key=lambda kv: -kv[1]["told"]
    ):
        lines.append(f"  {system:24s} {entry['told']:.3f}  ({entry['tables']} tables)")
    lines.append(
        "datasets (mean chance the classifier gives a real series of being real):"
    )
    ordered = sorted(
        result["datasets"].items(), key=lambda kv: -kv[1]["taken_for_real"]
    )
    lines.append("  " + ", ".join(f"{d} {e['taken_for_real']:.2f}" for d, e in ordered))
    lines.append(
        "top descriptors: "
        + ", ".join(f"{k} {v}" for k, v in result["top_descriptors"].items())
    )
    return "\n".join(lines)


def tune(args):
    """One system against some real datasets, on descriptors, with what tells them apart."""
    from lightgbm import LGBMClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    index, real_features, _ = generator_realism.load_reference()
    names = list(series_features.FEATURES)
    sys.path.insert(0, str(GENERATION))
    import annealing_tuning
    from annealing_systems import TARGETS

    wanted = args.datasets.split(",") if args.datasets else TARGETS[args.system]
    args.datasets = ",".join(wanted)
    inside = annealing_tuning.target_rows(index, wanted)
    inside = inside & real_features[names[0]].notna().to_numpy()
    real = real_features.loc[inside]
    windows, facts = draw(
        args.tables, args.seed, args.workers, system=args.system, tested=False
    )
    own = generator_realism.describe(windows, args.workers)
    keep = own[names[0]].notna().to_numpy()
    if args.outcome:
        keep = keep & facts["outcome"].str.contains(args.outcome).to_numpy()
    own, windows = own[keep], windows[keep]
    data = np.concatenate([real[names].to_numpy(), own[names].to_numpy()])
    label = np.arange(len(data)) < len(real)
    scores, gain = np.zeros(len(data)), np.zeros(len(names))
    for train, test in StratifiedKFold(5, shuffle=True, random_state=0).split(
        data, label
    ):
        model = LGBMClassifier(
            n_estimators=150,
            learning_rate=0.08,
            class_weight="balanced",
            importance_type="gain",
            verbose=-1,
            min_child_samples=5,
        )
        model.fit(data[train], label[train])
        scores[test] = model.predict_proba(data[test])[:, 1]
        gain += model.feature_importances_
    print(
        f"{args.system} ({len(own)} tables) against {args.datasets} ({len(real)} series): AUC {roc_auc_score(label, scores):.4f}"
    )
    rows = []
    for i in np.argsort(gain)[::-1][: args.top]:
        name = names[i]
        rows.append(
            {
                "descriptor": name,
                "gain": gain[i] / gain.sum(),
                **{f"real_q{q}": real[name].quantile(q / 100) for q in (10, 50, 90)},
                **{f"own_q{q}": own[name].quantile(q / 100) for q in (10, 50, 90)},
            }
        )
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).set_index("descriptor").round(3).to_string())

    def periods(frame):
        return np.round(frame["season_period"].quantile([0.1, 0.5, 0.9]).to_numpy(), 0)

    print("cycle length q10/q50/q90: real", periods(real), "own", periods(own))
    if args.sheet:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        reference = np.load(
            generator_realism.OUTPUT / "reference" / "windows.npy", mmap_mode="r"
        )
        rows_real = np.flatnonzero(inside)
        rng = np.random.default_rng(1)
        figure, axes = plt.subplots(4, 6, figsize=(18, 6))
        for k in range(12):
            for row, source, colour in (
                (k // 6, reference[rng.choice(rows_real)], "#eb6834"),
                (2 + k // 6, windows[rng.integers(len(windows))], "#2a78d6"),
            ):
                axis = axes[row][k % 6]
                axis.plot(np.asarray(source), lw=0.6, color=colour)
                axis.set_xticks([])
                axis.set_yticks([])
        figure.tight_layout()
        figure.savefig(args.sheet, dpi=70)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("sample", "score", "tune"))
    parser.add_argument("--name", default="trial")
    parser.add_argument("--tables", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--system", default=None)
    parser.add_argument(
        "--kept",
        action="store_true",
        help="sample: redraw the pool candidates the acceptance test keeps",
    )
    parser.add_argument("--datasets", default="")
    parser.add_argument(
        "--outcome",
        default=None,
        help="tune: only tables whose outcome node contains this",
    )
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument(
        "--sheet", default=None, help="tune: write example series to this image"
    )
    args = parser.parse_args()
    if args.tables is None:
        args.tables = 600 if args.step == "tune" else 10000
    {"sample": sample, "score": score, "tune": tune}[args.step](args)


if __name__ == "__main__":
    main()
