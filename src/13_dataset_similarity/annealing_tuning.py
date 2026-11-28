"""Tune the knobs of the annealing generator's systems.

A system of `src/01_data_generation/annealing_systems.py` draws every random
choice through a named knob: a range or a chance. This step moves one knob at
a time and keeps the move when the system's recorded channels become harder
to tell from the benchmark series the system is the counterpart of
(`TARGETS`). "Harder to tell" is the AUC of a LightGBM classifier on the 56
descriptors, cross-validated, plus half the mean distance between the two
distributions of each descriptor (Kolmogorov-Smirnov). The second part gives
a direction while the classifier still tells every table apart. The same
seeds are used before and after a move, so that the tables differ only by
the knob.

What is fitted is the distribution a system draws its parameters from, to how
the benchmark series score on summary descriptors. No recorded value enters
a table: a table is still the simulation of a causal model drawn at random.

    python src/13_dataset_similarity/annealing_tuning.py --systems solar_site,metering --minutes 10
    python src/13_dataset_similarity/annealing_tuning.py --systems all --minutes 8

The kept ranges are written to `annealing_settings.json` beside the systems.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import generator_realism
import numpy as np
import series_features

ROOT = Path(__file__).resolve().parents[2]
GENERATION = ROOT / "src" / "01_data_generation"
sys.path.insert(0, str(GENERATION))
POINTS = generator_realism.POINTS
log = generator_realism.log


def draw_described(job):
    """The descriptors of the tables of some seeds, for one system and its settings."""
    seeds, system, settings = job
    from annealing_generator import AnnealingSCMGenerator

    generator = AnnealingSCMGenerator(ROOT / "unused", settings={system: settings})
    windows = []
    for seed in seeds:
        generator.rng = np.random.default_rng(seed)
        _, frame = generator._sample_accepted_model(system=system)
        windows.append(frame["outcome"].to_numpy(dtype=np.float32)[-POINTS:])
    return series_features.describe_many(np.stack(windows))


def known_knobs(system, draws=300):
    """Every knob the system reads, with its kind and default."""
    from annealing_systems import SYSTEMS, Knobs

    seen, rng = {}, np.random.default_rng(0)
    for _ in range(draws):
        SYSTEMS[system](Knobs(rng, system, settings={}, seen=seen))
    return seen


def proposal(rng, kind, default, current):
    """A moved range or chance for one knob, kept within sane limits of its default."""
    if kind == "p":
        logit = np.log(
            np.clip(current, 0.02, 0.98) / (1 - np.clip(current, 0.02, 0.98))
        )
        return float(
            np.clip(1 / (1 + np.exp(-(logit + rng.normal(0, 0.9)))), 0.01, 0.99)
        )
    if kind == "w":
        moved = dict(current)
        option = str(rng.choice(list(moved)))
        moved[option] = float(max(0.02, moved[option] * np.exp(rng.normal(0, 0.8))))
        return moved
    low, high = current
    base_low, base_high = default
    if kind == "n":
        low += int(rng.integers(-1, 2))
        high += int(rng.integers(-1, 2))
        floor = 1 if base_low >= 1 else 0
        low = int(np.clip(low, floor, base_high + 3))
        return [low, int(np.clip(high, low, base_high + 4))]
    if kind == "lu":
        shift, stretch = np.exp(rng.normal(0, 0.45)), np.exp(rng.normal(0, 0.35))
        low, high = low * shift / stretch, high * shift * stretch
        low = float(np.clip(low, base_low / 30, base_high * 30))
        high = float(np.clip(high, low * 1.05, base_high * 30))
        if base_high <= 1.0:  # Memories and shares stay below one.
            high = min(high, 0.97)
            low = min(low, high / 1.05)
        return [low, high]
    width = high - low
    centre = (low + high) / 2 + rng.normal(0, 0.3 * (base_high - base_low))
    width = max(1e-3, width * np.exp(rng.normal(0, 0.35)))
    low, high = centre - width / 2, centre + width / 2
    margin = 1.0 * (base_high - base_low)
    floor, ceiling = base_low - margin, base_high + margin
    if base_low >= 0:
        floor = 0.0
    if 0 <= base_low and base_high <= 1:
        ceiling = 0.99
    low = float(np.clip(low, floor, ceiling - 1e-3))
    return [low, float(np.clip(high, low + 1e-3, ceiling))]


def target_rows(index, targets):
    """Rows of the datasets a system is tuned against; "name:word" narrows by recording."""
    chosen = np.zeros(len(index), dtype=bool)
    for target in targets:
        dataset, _, word = target.partition(":")
        rows = (index["dataset"] == dataset).to_numpy()
        if word:
            rows = rows & index["key"].str.contains(word, regex=False).to_numpy()
        chosen |= rows
    return chosen


class Tuner:
    def __init__(self, system, pool, tables, workers, seed):
        from annealing_systems import SETTINGS, TARGETS

        self.system, self.pool, self.workers = system, pool, workers
        self.names = list(series_features.FEATURES)
        index, features, _ = generator_realism.load_reference()
        inside = target_rows(index, TARGETS[system])
        inside = inside & features[self.names[0]].notna().to_numpy()
        self.real = features.loc[inside, self.names].to_numpy()
        self.seeds = [
            int(s) for s in np.random.default_rng(seed).integers(0, 2**63, tables)
        ]
        self.fresh = [
            int(s) for s in np.random.default_rng(seed + 1).integers(0, 2**63, tables)
        ]
        self.knobs = known_knobs(system)
        self.settings = dict(SETTINGS.get(system, {}))

    def auc(self, settings, seeds=None):
        from lightgbm import LGBMClassifier
        from scipy.stats import ks_2samp
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedKFold

        seeds = self.seeds if seeds is None else seeds
        size = max(1, len(seeds) // self.workers)
        jobs = [
            (seeds[i : i + size], self.system, settings)
            for i in range(0, len(seeds), size)
        ]
        try:
            own = np.concatenate(list(self.pool.map(draw_described, jobs)))
        except (FloatingPointError, RuntimeError, ValueError, ZeroDivisionError):
            return 1.0  # A setting that cannot be simulated is no improvement.
        own = own[:, : len(self.names)]
        own = own[np.isfinite(own[:, 0])]
        data = np.concatenate([self.real, own])
        label = np.arange(len(data)) < len(self.real)
        scores = np.zeros(len(data))
        for train, test in StratifiedKFold(4, shuffle=True, random_state=0).split(
            data, label
        ):
            model = LGBMClassifier(
                n_estimators=120,
                learning_rate=0.1,
                class_weight="balanced",
                min_child_samples=10,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                n_jobs=6,
                random_state=0,
                verbose=-1,
            )
            model.fit(data[train], label[train])
            scores[test] = model.predict_proba(data[test])[:, 1]
        gaps = [
            ks_2samp(self.real[:, column], own[:, column]).statistic
            for column in range(own.shape[1])
        ]
        self.last = (float(roc_auc_score(label, scores)), float(np.mean(gaps)))
        return self.last[0] + 0.5 * self.last[1]

    def run(self, minutes, gain=0.002):
        rng = np.random.default_rng()
        start = perf_counter()
        before = self.auc(self.settings, self.fresh)
        before_parts = self.last
        best = self.auc(self.settings)
        names = list(self.knobs)
        tried = kept = 0
        while perf_counter() - start < minutes * 60:
            name = str(rng.choice(names))
            kind, default = self.knobs[name]
            current = self.settings.get(name, default)
            moved = proposal(rng, kind, default, current)
            trial = {**self.settings, name: moved}
            value = self.auc(trial)
            tried += 1
            if value < best - gain:
                self.settings, best, kept = trial, value, kept + 1
        after = self.auc(self.settings, self.fresh)
        log(
            f"{self.system}: {tried} moves tried, {kept} kept; on fresh tables AUC "
            f"{before_parts[0]:.4f} -> {self.last[0]:.4f}, descriptor distance "
            f"{before_parts[1]:.3f} -> {self.last[1]:.3f} ({len(self.real)} real series)"
        )
        return before, after


def main():
    from annealing_systems import SETTINGS_FILE

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--systems", default="all")
    parser.add_argument("--minutes", type=float, default=8.0)
    parser.add_argument("--tables", type=int, default=500)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    from annealing_systems import TARGETS

    systems = list(TARGETS) if args.systems == "all" else args.systems.split(",")
    with ProcessPoolExecutor(args.workers) as pool:
        for system in systems:
            tuner = Tuner(system, pool, args.tables, args.workers, args.seed)
            before, after = tuner.run(args.minutes)
            if after < before - 0.003:
                # Read again: another run may have written other systems meanwhile.
                saved = (
                    json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
                    if SETTINGS_FILE.exists()
                    else {}
                )
                saved[system] = tuner.settings
                SETTINGS_FILE.write_text(
                    json.dumps(saved, indent=1, sort_keys=True), encoding="utf-8"
                )
                log(f"{system}: settings saved")
            else:
                log(f"{system}: no gain on fresh tables; settings left as they were")


if __name__ == "__main__":
    main()
