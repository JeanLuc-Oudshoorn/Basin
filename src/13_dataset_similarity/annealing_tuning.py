"""Tune the knobs of the annealing generator's systems.

A system of `src/01_data_generation/annealing_systems.py` draws every random
choice through a named knob: a range or a chance. This step fits those
ranges and chances so that the system's recorded channels become hard to tell
from the reference series the system is the counterpart of (`TARGETS`).

One round: draw a few hundred tables with the current ranges and keep, for
every table, the value each knob was drawn at. Train a classifier (LightGBM
on the 56 descriptors, cross-validated) to tell the tables from the real
series. The tables the classifier finds most like real ones are the elite;
every range is moved towards the values the elite was drawn at, every chance
towards how often the elite took it. Repeat. This is the cross-entropy
method: no single table is fitted, the distribution the tables are drawn
from is.

What is fitted is the distribution a system draws its parameters from, to how
the reference series score on summary descriptors. No recorded value enters
a table: a table is still the simulation of a causal model drawn at random.

    python src/13_dataset_similarity/annealing_tuning.py --systems solar_site,metering --minutes 5
    python src/13_dataset_similarity/annealing_tuning.py --systems all --minutes 4

The fitted ranges are written to `annealing_settings.json` beside the systems.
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
ELITE, BLEND = 0.3, 0.5  # Share of tables that steer a round; how far a round moves.
FAILURES = (FloatingPointError, RuntimeError, ValueError, ZeroDivisionError)


def draw_described(job):
    """Descriptors and knob draws of the tables of some seeds, for one system."""
    seeds, system, settings = job
    from annealing_generator import AnnealingSCMGenerator

    generator = AnnealingSCMGenerator(
        ROOT / "unused", settings={system: settings}, realism_filter=False
    )
    windows, drawn = [], []
    for seed in seeds:
        generator.rng = np.random.default_rng(seed)
        draws = []
        _, frame = generator._sample_accepted_model(system=system, draws=draws)
        windows.append(frame["outcome"].to_numpy(dtype=np.float32)[-POINTS:])
        drawn.append(list(draws))
    return series_features.describe_many(np.stack(windows)), drawn


def known_knobs(system, draws=300):
    """Every knob the system reads, with its kind and default."""
    from annealing_systems import SYSTEMS, Knobs

    seen, rng = {}, np.random.default_rng(0)
    for _ in range(draws):
        SYSTEMS[system](Knobs(rng, system, settings={}, seen=seen))
    return seen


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


def limited(kind, default, low, high):
    """A range kept within sane limits of its default, and never empty."""
    base_low, base_high = default
    if kind == "n":
        floor = 1 if base_low >= 1 else 0
        low = int(np.clip(round(low), floor, base_high + 3))
        return [low, int(np.clip(round(high), low, base_high + 4))]
    if kind == "lu":
        low = float(np.clip(low, base_low / 30, base_high * 30))
        high = float(np.clip(high, low * 1.15, base_high * 30 * 1.15))
        if base_high <= 1.0:  # Memories and shares stay below one.
            high = min(high, 0.97)
            low = min(low, high / 1.15)
        return [low, high]
    margin = base_high - base_low
    floor, ceiling = base_low - margin, base_high + margin
    if base_low >= 0:
        floor = 0.0
    if 0 <= base_low and base_high <= 1:
        ceiling = 0.99
    width = max(0.03 * margin, 1e-4)
    low = float(np.clip(low, floor, ceiling - width))
    return [low, float(np.clip(high, low + width, ceiling))]


def moved(kind, default, current, elite):
    """A knob's range or chance, moved towards the values the elite tables drew."""
    if kind == "p":
        chance = (1 - BLEND) * current + BLEND * float(np.mean(elite))
        return float(np.clip(chance, 0.02, 0.98))
    if kind == "w":
        total = sum(current.values())
        return {
            option: max(
                0.01,
                (1 - BLEND) * weight / total
                + BLEND * float(np.mean([e == option for e in elite])),
            )
            for option, weight in current.items()
        }
    values = np.asarray(elite, dtype=float)
    low, high = current
    if kind == "lu":
        values, low, high = np.log(values), np.log(low), np.log(high)
    # The range the elite would fill if it were spread evenly over it: its 8%
    # and 92% quantiles, carried outwards by what lies beyond them. An elite
    # spread like the draws then leaves the range where it is; a range only
    # narrows where the elite does.
    inner = np.quantile(values, [0.08, 0.92])
    reach = (inner[1] - inner[0]) * 0.08 / 0.84
    low = (1 - BLEND) * low + BLEND * (inner[0] - reach)
    high = (1 - BLEND) * high + BLEND * (inner[1] + reach)
    if kind == "lu":
        low, high = float(np.exp(low)), float(np.exp(high))
    return limited(kind, default, low, high)


class Tuner:
    def __init__(self, system, pool, tables, workers, seed):
        from annealing_systems import SETTINGS, TARGETS

        self.system, self.pool, self.workers, self.tables = (
            system,
            pool,
            workers,
            tables,
        )
        self.names = list(series_features.FEATURES)
        index, features, _ = generator_realism.load_reference()
        inside = target_rows(index, TARGETS[system])
        inside = inside & features[self.names[0]].notna().to_numpy()
        self.real = features.loc[inside, self.names].to_numpy()
        self.rng = np.random.default_rng(seed)
        check = np.random.default_rng(seed + 1).integers(0, 2**63, tables)
        self.check = [int(s) for s in check]
        self.knobs = known_knobs(system)
        self.settings = dict(SETTINGS.get(system, {}))

    def sample(self, settings, seeds):
        size = max(1, len(seeds) // self.workers)
        jobs = [
            (seeds[i : i + size], self.system, settings)
            for i in range(0, len(seeds), size)
        ]
        parts = list(self.pool.map(draw_described, jobs))
        own = np.concatenate([part[0] for part in parts])[:, : len(self.names)]
        drawn = [draws for part in parts for draws in part[1]]
        keep = np.isfinite(own[:, 0])
        return own[keep], [d for d, k in zip(drawn, keep) if k]

    def judge(self, own, soft=False):
        """(AUC, mean descriptor distance, chance of being real per generated table)."""
        from lightgbm import LGBMClassifier
        from scipy.stats import ks_2samp
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import StratifiedKFold

        data = np.concatenate([self.real, own])
        label = np.arange(len(data)) < len(self.real)
        scores = np.zeros(len(data))
        folds = StratifiedKFold(4, shuffle=True, random_state=0)
        for train, test in folds.split(data, label):
            model = LGBMClassifier(
                # A soft classifier still grades tables when a sharp one
                # tells every table: it is the one that picks the elite.
                n_estimators=30 if soft else 120,
                num_leaves=4 if soft else 31,
                learning_rate=0.1,
                class_weight="balanced",
                min_child_samples=30 if soft else 10,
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
        return float(roc_auc_score(label, scores)), float(np.mean(gaps)), scores[~label]

    def measure(self, settings):
        """AUC and descriptor distance of settings, on the same tables every time."""
        try:
            own, _ = self.sample(settings, self.check)
        except FAILURES:
            return 1.0, 1.0
        auc, gap, _ = self.judge(own)
        return auc, gap

    def step(self, settings):
        """One round: new settings from the tables that look most real."""
        seeds = [int(s) for s in self.rng.integers(0, 2**63, self.tables)]
        own, drawn = self.sample(settings, seeds)
        _, _, scores = self.judge(own, soft=True)
        elite = scores >= np.quantile(scores, 1 - ELITE)
        values = {}
        for chosen, draws in zip(elite, drawn):
            if chosen:
                for name, value in draws:
                    values.setdefault(name, []).append(value)
        fresh = dict(settings)
        for name, found in values.items():
            if name not in self.knobs or len(found) < 12:
                continue
            kind, default = self.knobs[name]
            fresh[name] = moved(kind, default, settings.get(name, default), found)
        return fresh

    def run(self, minutes):
        start = perf_counter()
        before = self.measure(self.settings)
        best, best_value = self.settings, before[0] + 0.5 * before[1]
        settings, rounds = self.settings, 0
        while perf_counter() - start < minutes * 60:
            try:
                settings = self.step(settings)
            except FAILURES:
                settings = best  # A range that cannot be simulated: go back.
                continue
            rounds += 1
            if rounds % 3 == 0:
                auc, gap = self.measure(settings)
                if auc + 0.5 * gap < best_value:
                    best, best_value = settings, auc + 0.5 * gap
        self.settings = best
        after = self.measure(best)
        log(
            f"{self.system}: {rounds} rounds; AUC {before[0]:.4f} -> {after[0]:.4f}, "
            f"descriptor distance {before[1]:.3f} -> {after[1]:.3f} "
            f"({len(self.real)} real series)"
        )
        return before, after


def main():
    from annealing_systems import SETTINGS_FILE, TARGETS

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--systems", default="all")
    parser.add_argument("--minutes", type=float, default=4.0)
    parser.add_argument("--tables", type=int, default=500)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    systems = list(TARGETS) if args.systems == "all" else args.systems.split(",")
    with ProcessPoolExecutor(args.workers) as pool:
        for system in systems:
            tuner = Tuner(system, pool, args.tables, args.workers, args.seed)
            before, after = tuner.run(args.minutes)
            if after[0] + 0.5 * after[1] < before[0] + 0.5 * before[1] - 0.003:
                # Read again: another run may have written other systems meanwhile.
                saved = (
                    json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
                    if SETTINGS_FILE.exists()
                    else {}
                )
                saved[system] = tuner.settings
                SETTINGS_FILE.write_text(
                    json.dumps(saved, indent=1, sort_keys=True) + "\n",
                    encoding="utf-8",
                    newline="\n",
                )
                log(f"{system}: settings saved")
            else:
                log(f"{system}: no gain; settings left as they were")


if __name__ == "__main__":
    main()
