"""A second generator, for annealing: tables that imitate real recorded data.

The main generator (scm_generator.py) is broad on purpose. This one is
narrow on purpose. Every table is the record of one small system, drawn as a
structural causal model: a DAG whose nodes are clocks, latent drivers,
operating states and measured channels, each with a structural equation from
the library below and parameters drawn at random. The kinds of system
(annealing_systems.py) are chosen and tuned so that the measured channels
are hard to tell from real recorded series. The real series it is fitted to
are the reference series of stage 13: operational data, IND-Eval and the
public datasets (at present also the data Basin is benchmarked on). A share
of the draws are complete tables of the main generator.

A drawn table is kept or drawn again by an acceptance test (RealismFilter):
two chains of classifiers, fitted by src/13_dataset_similarity/
annealing_filter.py and stored in annealing_filter/, that estimate how much
more often a series like the table's target occurs among the reference series
than among the draws. With both stages about one draw in twenty is kept, and
the second stage needs the Chronos-2 model of the holdout stage; with the
first stage alone (acceptance="descriptors") one draw in eight is kept and
no other model is needed.

Nothing recorded enters a table. A model is a plain dictionary that can be
saved and replayed: `simulate(model)` gives the same table again.

    generator = AnnealingSCMGenerator(output_dir, seed=7)
    paths = generator.generate(1000)

It offers `_sample_accepted_model`, as the main generator does, so that the
annealing stage can draw from it.
"""

import hashlib
import json
import math
import os
import uuid
from datetime import date
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from scipy.signal import lfilter

try:
    from .annealing_systems import SETTINGS, SYSTEM_WEIGHTS, SYSTEMS, Knobs
    from .measurement_layer import _apply_artifacts
    from .operational_patterns import _profile_values
except ImportError:
    from annealing_systems import SETTINGS, SYSTEM_WEIGHTS, SYSTEMS, Knobs
    from measurement_layer import _apply_artifacts
    from operational_patterns import _profile_values

WARMUP = 160  # Rows simulated before the table starts, so that filters have settled.
# A share of the tables comes from the main generator, with nothing missing:
# it is broad where the systems of this file are narrow.
BROAD = "broad_process"
FILTER_FOLDER = Path(__file__).with_name("annealing_filter")
FILTER_POINTS = 512  # The acceptance test looks at the latest points of the outcome.
# How a drawn table is tested: both stages, the first alone, or not at all.
ACCEPTANCE = ("full", "descriptors", "off")


class RealismFilter:
    """The acceptance test: how much more like a real series than like a draw.

    Two stages, both fitted by src/13_dataset_similarity/annealing_filter.py.
    The first looks at the descriptors of the outcome: a chain of classifiers,
    each giving the odds that a series with these descriptors is a reference
    series and not a generated one, given the tables the classifiers before
    it let through. The product of the odds is the weight of the table, and
    the table goes on with a chance of weight / cap. The second stage does the
    same for the tables the first lets through, with the embedding a
    forecasting model (Chronos-2) gives the outcome beside the descriptors. Nothing recorded is copied:
    a kept table is a table the generator drew.
    """

    def __init__(self, folder=FILTER_FOLDER, embeddings=None, device="cpu"):
        import gzip

        import lightgbm

        def stage(name, prefix):
            """A stage as (cap, rounds of classifiers): one per fold of the fit."""
            facts = json.loads((folder / name).read_text(encoding="utf-8"))
            rounds = [
                [
                    lightgbm.Booster(
                        model_str=gzip.decompress(
                            (
                                folder / f"{prefix}round_{index}_fold_{fold}.txt.gz"
                            ).read_bytes()
                        ).decode("utf-8")
                    )
                    for fold in range(facts["folds"])
                ]
                for index in range(facts["rounds"])
            ]
            return float(facts["cap"]), rounds

        self.cap, self.rounds = stage("filter.json", "")
        fitted = (folder / "embedding.json").exists()
        self.second = None  # The second stage: on when fitted, unless switched off.
        if fitted if embeddings is None else embeddings:
            cap, rounds = stage("embedding.json", "embedding_")
            self.second = {"cap": cap, "rounds": rounds}
        self.device, self._model = device, None

    @staticmethod
    def _odds(rounds, features, rng):
        """The product over the rounds of the odds one classifier of the round gives.

        Which classifier is drawn per round. The fit stores one per fold of
        its data; a table is weighed as the fit weighed its candidates, by a
        classifier that has not seen it, and no single classifier's mistakes
        decide which tables are kept.
        """
        result = np.ones(len(features))
        for classifiers in rounds:
            chosen = classifiers[int(rng.integers(len(classifiers)))]
            # One thread: a table at a time, and the processes are the workers.
            # With its default every worker starts a thread per processor
            # for each single row, which made drawing two to three times slower.
            chance = np.clip(chosen.predict(features, num_threads=1), 1e-4, 1 - 1e-4)
            result *= chance / (1 - chance)
        return result

    def weights(self, features, rng):
        """First stage: the weight of tables by the descriptors of their outcome."""
        return self._odds(self.rounds, features, rng)

    def second_weights(self, seen, rng):
        """Second stage: the weight of tables by embedding and descriptors, side by side."""
        return self._odds(self.second["rounds"], seen, rng)

    def _load(self):
        if self._model is not None:
            return
        import torch
        from chronos import Chronos2Pipeline

        torch.set_num_threads(1)  # One table at a time; the workers are the processes.
        root = Path(__file__).resolve().parents[2]
        folder = os.environ.get("BASIN_ANNEALING_EMBEDDING_MODEL")
        try:
            if folder:
                self._model = Chronos2Pipeline.from_pretrained(
                    folder, device_map=self.device
                )
            else:
                config = json.loads(
                    (root / "configs" / "config.json").read_text(encoding="utf-8")
                )
                holdout = config["holdout"]
                cache = root / holdout["model_cache_dir"]
                if os.name == "nt":
                    # The holdout stage fills its cache in WSL, with links
                    # that Windows cannot follow: Windows keeps its own copy,
                    # downloaded at the first use.
                    cache = cache.with_name(cache.name + "_windows")
                self._model = Chronos2Pipeline.from_pretrained(
                    holdout["chronos"]["model_id"],
                    revision=holdout["chronos"]["revision"],
                    cache_dir=str(cache),
                    device_map=self.device,
                )
        except OSError as error:
            raise RuntimeError(
                "The second stage of the acceptance test needs the Chronos-2 model "
                "and could not load it. It is downloaded at the first use (on "
                "Windows into its own folder beside the holdout stage's cache), "
                "which needs a connection. Or set BASIN_ANNEALING_EMBEDDING_MODEL "
                "to a folder with the model's config.json and model.safetensors, "
                'or use the first stage alone (acceptance "descriptors").'
            ) from error

    def check_ready(self):
        """Fail now, not at the first table, when the second stage lacks its model."""
        if self.second is not None:
            self._load()
            self._model = None  # Each worker process loads its own.

    def embedding(self, values):
        """The Chronos-2 embedding of the latest points of an outcome, as one row.

        The model is the one the holdout stage compares Basin with
        (configs/config.json), or the folder BASIN_ANNEALING_EMBEDDING_MODEL
        names. It is loaded at the first table that reaches the second stage.
        """
        embeddings = _similarity_module("series_embeddings")
        self._load()
        window = np.asarray(values, dtype=np.float32)[None, :]
        return embeddings.embed_windows(window, self._model, batch_size=1)


def _similarity_module(name):
    """A module of the dataset-similarity stage, which holds descriptors and embeddings."""
    import importlib
    import sys

    folder = str(Path(__file__).resolve().parents[1] / "13_dataset_similarity")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    return importlib.import_module(name)


def outcome_view(frame):
    """(latest points of the outcome, their descriptors as one row), or (None, None)."""
    series_features = _similarity_module("series_features")
    values = frame["outcome"].to_numpy(dtype=np.float32)[-FILTER_POINTS:]
    found = series_features.describe(values)
    if found is None or len(values) < FILTER_POINTS:
        return None, None
    return values, np.array([[found[name] for name in series_features.FEATURES]])


def _coloured(rng, length, memory):
    """Unit-variance noise whose value remembers its last one."""
    noise = rng.normal(size=length)
    if memory:
        noise[0] /= math.sqrt(1 - memory**2)
        noise = lfilter([math.sqrt(1 - memory**2)], [1.0, -memory], noise)
    return noise


def eq_clock(p, parents, rng, n):
    """Position on a cycle: whole part the cycle number, fraction the phase."""
    return np.arange(n) / p["period"] + p["offset"]


def eq_profile(p, parents, rng, n):
    """A repeating shape between 0 and 1, read off the clock."""
    shape = _profile_values(p)
    return shape[((parents[0] % 1.0) * len(shape)).astype(int)]


def eq_arc(p, parents, rng, n):
    """Daylight: a rounded arc for part of the cycle, zero for the rest."""
    phase = parents[0] % 1.0
    fraction, power = max(0.05, p["day_fraction"]), max(0.05, p["power"])
    progress = np.clip(phase / fraction, 0, 1) ** max(0.2, 1 + p["skew"])
    return np.where(phase < fraction, np.sin(np.pi * progress) ** power, 0.0)


def eq_per_cycle(p, parents, rng, n):
    """One size for every cycle of the clock, with rest cycles if asked."""
    cycle = np.floor(parents[0]).astype(int)
    cycle = cycle - cycle.min()
    count = int(cycle.max()) + 1
    if p["law"] == "beta":
        sizes = rng.beta(max(0.05, p["a"]), max(0.05, p["b"]), count)
    elif p["law"] == "mixed":
        # Good cycles that are alike, and poor ones that each differ.
        # With a memory, good and poor cycles come in spells.
        turn = rng.normal(0, 1, count + 40)
        if p.get("spell"):
            keep = min(0.98, p["spell"])
            turn = lfilter([math.sqrt(1 - keep**2)], [1.0, -keep], turn)
        clear = float(np.clip(p["clear"], 0.001, 0.999))
        good = turn[40:] < NormalDist().inv_cdf(clear)
        poor = rng.beta(max(0.05, p["a"]), max(0.05, p["b"]), count)
        sizes = np.where(good, rng.uniform(min(p["clear_low"], 1.0), 1.0, count), poor)
    else:
        steps = rng.normal(0, p["spread"], count)
        if p.get("memory"):
            steps = lfilter([1.0], [1.0, -p["memory"]], steps)
        sizes = np.exp(steps)
    if p.get("rest_days"):
        resting = (np.arange(count) + p["shift"]) % p["week"] < p["rest_days"]
        sizes = np.where(resting, sizes * p["rest_factor"], sizes)
    return sizes[cycle]


def eq_noise(p, parents, rng, n):
    """An exogenous disturbance: its law, memory, and calm and busy stretches."""
    if p.get("tail"):
        tail = max(2.2, p["tail"])
        noise = rng.standard_t(tail, n) / math.sqrt(tail / (tail - 2))
        if p.get("memory"):
            memory = p["memory"]
            noise = lfilter([math.sqrt(1 - memory**2)], [1.0, -memory], noise)
    else:
        noise = _coloured(rng, n, p.get("memory", 0.0))
    if p.get("busy"):
        stretch = _coloured(rng, n, math.exp(-1 / p["busy_tau"]))
        noise = noise * np.exp(p["busy"] * stretch - p["busy"] ** 2 / 2)
    return p["scale"] * noise


def eq_steps(p, parents, rng, n):
    """A level that holds and then moves: recipe levels, free steps or a counter."""
    mean = p["dwell"]
    count = int(n / max(1.0, mean) * 4) + 8
    dwells = np.maximum(1, rng.lognormal(np.log(mean), p["dwell_spread"], count))
    starts = np.concatenate([[0], np.cumsum(dwells.astype(int))])
    while starts[-1] < n:
        starts = np.concatenate([starts, [starts[-1] + int(mean) + 1]])
    starts = starts[starts < n]
    if p["mode"] == "recipe":
        options = np.asarray(p["levels"])
        levels = options[rng.integers(0, len(options), len(starts))]
    elif p["mode"] == "counter":
        levels = np.cumsum(rng.lognormal(0.0, p["size_spread"], len(starts)))
    else:
        levels = np.cumsum(
            rng.normal(0, 1, len(starts))
            * rng.lognormal(0.0, p["size_spread"], len(starts))
        )
    index = np.searchsorted(starts, np.arange(n), side="right") - 1
    value = p["size"] * levels[index]
    if p.get("ramp") and len(starts) > 1:
        ends = np.concatenate([starts[1:], [n]])
        moving = ends - (p["ramp"] * (ends - starts)).astype(int)
        knots = np.sort(np.concatenate([starts, np.maximum(moving, starts + 1)]))
        value = np.interp(np.arange(n), knots, value[np.minimum(knots, n - 1)])
    return value


def eq_state(p, parents, rng, n):
    """Running or not: dwell times with jitter; a parent shortens the rests."""
    value = np.zeros(n)
    position, on = 0, bool(rng.random() < 0.5)
    while position < n:
        mean = p["on"] if on else p["off"]
        if parents and not on:
            mean = mean / float(np.clip(parents[0][position], 0.3, 3.0))
        duration = max(1, int(rng.lognormal(np.log(mean), p["jitter"])))
        value[position : position + duration] = float(on)
        position, on = position + duration, not on
    return value


def eq_sum(p, parents, rng, n):
    """A weighted sum of the parents and an offset."""
    value = np.full(n, float(p.get("offset", 0.0)))
    for weight, parent in zip(p["weights"], parents):
        value = value + weight * parent
    return value


def eq_product(p, parents, rng, n):
    """The product of the parents, times a gain."""
    value = np.full(n, float(p.get("gain", 1.0)))
    for parent in parents:
        value = value * parent
    return value


def eq_transform(p, parents, rng, n):
    """A fixed map of one parent: a limit, a floor, a bend."""
    x, kind = parents[0], p["kind"]
    if kind == "exp":
        return np.exp(np.clip(x, -20, 20))
    if kind == "tanh":
        return p.get("gain", 1.0) * np.tanh(x / p.get("width", 1.0))
    if kind == "floor":
        return np.maximum(x - p.get("threshold", 0.0), 0.0)
    if kind == "clip":
        return np.clip(x, p.get("low", -np.inf), p.get("high", np.inf))
    if kind == "power":
        return np.sign(x) * np.abs(x) ** p["power"]
    if kind == "quantise":
        return p["step"] * np.round(x / p["step"])
    if kind == "delay":
        lag = int(p["lag"])
        return np.concatenate([np.full(lag, x[0]), x[:-lag]]) if lag else x
    raise ValueError(f"Unknown transform: {kind}")


def eq_response(p, parents, rng, n):
    """A first-order answer to the parent, with its own speed up and down."""
    x = parents[0]
    up = math.exp(-1 / max(1e-3, p["tau_up"]))
    down = math.exp(-1 / max(1e-3, p["tau_down"]))
    if up == down:
        return lfilter([1 - up], [1.0, -up], x - x[0]) + x[0]
    value, current = np.empty(n), float(x[0])
    for index in range(n):
        keep = up if x[index] > current else down
        current = keep * current + (1 - keep) * x[index]
        value[index] = current
    return value


def eq_spikes(p, parents, rng, n):
    """Rare events with a heavy-tailed size that die away."""
    chance = p["rate"] * (np.clip(parents[0], 0, None) if parents else 1.0)
    hits = rng.random(n) < chance
    sizes = p["size"] * (rng.pareto(max(0.3, p["tail"]), n) + 0.3)
    if p.get("both"):
        sizes = sizes * rng.choice([-1.0, 1.0], n)
    value = hits * sizes
    if p.get("decay"):
        value = lfilter([1.0], [1.0, -math.exp(-1 / p["decay"])], value)
    return value


def eq_counts(p, parents, rng, n):
    """Events per interval around the parent's rate."""
    rate = np.clip(parents[0], 0, 1e6)
    if p.get("idle"):
        rate = rate * (rng.random(n) >= p["idle"])
    if p.get("clumping"):
        k = p["clumping"]
        return rng.negative_binomial(k, k / (k + rate)).astype(float)
    return rng.poisson(rate).astype(float)


def eq_relay(p, parents, rng, n):
    """A stored quantity held in a band by a unit that switches on and off.

    The demand (parent, around one) drains it; the unit refills it. Outputs:
    the level, and under `.status` whether the unit runs.
    """
    demand = parents[0] if parents else np.ones(n)
    jitter = rng.normal(0, p["band_jitter"], n)
    level, status = np.empty(n), np.empty(n)
    value, on, low, high = float(rng.uniform(0, 1)), bool(rng.random() < 0.5), 0.0, 1.0
    for index in range(n):
        if on and value >= high:
            on, low = False, jitter[index]
        elif not on and value <= low:
            on, high = True, 1 + jitter[index]
        drain = p["drain"] * max(0.05, demand[index])
        if p["leak"]:
            drain = drain * (0.3 + value) / 1.3
        value += (p["fill"] if on else 0.0) - drain
        level[index], status[index] = value, float(on)
    return {"": level, "status": status}


def eq_sample(p, parents, rng, n):
    """Logged every so many points: held, or joined by straight lines one interval late."""
    x, every = parents[0], int(p["every"])
    kept = np.arange(0, n, every)
    if p["join"] == "hold":
        return x[kept][np.arange(n) // every]
    return np.interp(np.arange(n) - every, kept, x[kept])


EQUATIONS = {
    "clock": eq_clock,
    "profile": eq_profile,
    "arc": eq_arc,
    "per_cycle": eq_per_cycle,
    "noise": eq_noise,
    "steps": eq_steps,
    "state": eq_state,
    "sum": eq_sum,
    "product": eq_product,
    "transform": eq_transform,
    "response": eq_response,
    "spikes": eq_spikes,
    "counts": eq_counts,
    "relay": eq_relay,
    "sample": eq_sample,
}


def check_model(model):
    """Every parent is defined before its child: the graph has no cycle."""
    known = set()
    for node in model["nodes"]:
        if node["equation"] not in EQUATIONS:
            raise ValueError(f"Unknown equation: {node['equation']}")
        for parent in node["parents"]:
            if parent.split(".")[0] not in known:
                raise ValueError(f"{node['name']} reads {parent} before it exists")
        if node["name"] in known:
            raise ValueError(f"Node defined twice: {node['name']}")
        known.add(node["name"])
    for name in [model["outcome"], *model["visible"]]:
        if name.split(".")[0] not in known:
            raise ValueError(f"Recorded node does not exist: {name}")


def bent(series, curve):
    """A reading converted to another unit by a curve: the steps are no longer equal.

    Counts from a converter lie on an even grid; after a square-root or
    thermocouple curve the grid is uneven. The curve never turns back.
    """
    low, high = np.percentile(series, [1, 99])
    span = high - low
    if span <= 0:
        return series
    position = (series - (low + high) / 2) / span
    return series + curve * span * position**2


def simulate(model):
    """The table of a model: time index, outcome, and the visible channels."""
    check_model(model)
    length = model["rows"] + WARMUP
    values = {}
    for index, node in enumerate(model["nodes"]):
        rng = np.random.default_rng([model["seed"], index])
        parents = [values[name] for name in node["parents"]]
        result = EQUATIONS[node["equation"]](node["params"], parents, rng, length)
        if isinstance(result, dict):
            for key, series in result.items():
                values[f"{node['name']}.{key}" if key else node["name"]] = series
        else:
            values[node["name"]] = result
    data = {"time_index": np.arange(model["rows"])}
    recorded = [("outcome", model["outcome"])] + [
        (f"covariate_{position:02d}", name)
        for position, name in enumerate(model["visible"])
    ]
    for position, (column, name) in enumerate(recorded):
        series = np.asarray(values[name], dtype=float)[WARMUP:]
        artifacts = model["recording"].get(name, [])
        known = [a for a in artifacts if a["kind"] != "bend"]
        if known:
            rng = np.random.default_rng([model["seed"], 10_000 + position])
            series = _apply_artifacts(series, known, rng)
        for artifact in artifacts:
            if artifact["kind"] == "bend":
                series = bent(series, artifact["curve"])
        data[column] = series
    frame = pd.DataFrame(data)
    if not np.isfinite(frame.to_numpy()).all():
        raise FloatingPointError("Non-finite values; inspect the model's parameters")
    return frame


def settings_digest():
    """A checksum of what decides the tables: the shares and the tuned knobs."""
    content = {"version": 1, "weights": SYSTEM_WEIGHTS, "settings": SETTINGS}
    digest = hashlib.sha256(json.dumps(content, sort_keys=True).encode())
    if FILTER_FOLDER.is_dir():  # The fitted acceptance test decides the tables too.
        for stored in sorted(FILTER_FOLDER.iterdir()):
            digest.update(stored.read_bytes())
    return digest.hexdigest()


# The knobs of the main-generator share, and the main generator's setting each one is.
BROAD_SETTINGS = {
    "plant": "plant_weights",
    "has_plant": "plant_probability",
    "trend_free": "trend_free_fraction",
    "noise_profile": "noise_profile_weights",
}


def broad_knobs():
    """(kind, default) of every knob of the main-generator share, as for a system."""
    import generate_operational_data as runner

    defaults = runner.generator_settings()
    return {
        knob: ("w" if isinstance(defaults[setting], dict) else "p", defaults[setting])
        for knob, setting in BROAD_SETTINGS.items()
    }


class AnnealingSCMGenerator:
    """Draws systems, simulates them, and writes tables like the main generator."""

    def __init__(
        self,
        output_dir,
        *,
        seed=7,
        min_rows=640,
        max_rows=2056,
        full_length_probability=0.5,
        system_weights=None,
        settings=None,
        save_scm=False,
        realism_filter=None,
        embedding_stage=None,
        embedding_device=None,
        acceptance=None,
    ):
        self.output_dir = Path(output_dir)
        self.rng = np.random.default_rng(seed)
        self.min_rows, self.max_rows = int(min_rows), int(max_rows)
        self.full_length_probability = float(full_length_probability)
        weights = dict(SYSTEM_WEIGHTS)
        for name, weight in (system_weights or {}).items():
            if (name not in SYSTEMS and name != BROAD) or weight < 0:
                raise ValueError(f"Invalid system weight: {name}={weight}")
            weights[name] = float(weight)
        if sum(weights.values()) <= 0:
            raise ValueError("At least one system needs a positive weight")
        self.system_weights = weights
        self.save_scm = bool(save_scm)
        # The annealing stage asks every generator which share of its tables
        # has no trend; this one does not draw tables by that.
        self.trend_free_fraction = 1.0
        # Ranges and chances that replace the defaults of annealing_systems.py;
        # None takes those of annealing_settings.json.
        self.settings = settings
        # The acceptance test: on when it has been fitted, unless switched off.
        # BASIN_ANNEALING_ACCEPTANCE=off draws without it, for tests and for
        # looking at what the generator makes before the test chooses.
        # BASIN_ANNEALING_ACCEPTANCE=descriptors uses the first stage alone:
        # no embeddings, 8 draws per kept table instead of 20.
        fitted = (FILTER_FOLDER / "filter.json").exists()
        mode = acceptance or os.environ.get("BASIN_ANNEALING_ACCEPTANCE", "full")
        if mode not in ACCEPTANCE:
            raise ValueError(f"acceptance must be one of {', '.join(ACCEPTANCE)}")
        if mode == "off":
            fitted = False
        if mode == "descriptors" and embedding_stage is None:
            embedding_stage = False
        wanted = fitted if realism_filter is None else realism_filter
        # Where the second stage computes embeddings: a processor unless the
        # caller or BASIN_ANNEALING_EMBEDDING_DEVICE says "cuda".
        device = embedding_device or os.environ.get(
            "BASIN_ANNEALING_EMBEDDING_DEVICE", "cpu"
        )
        self.filter = (
            RealismFilter(embeddings=embedding_stage, device=device) if wanted else None
        )
        self.attempts, self._main = 0, None

    def _broad_table(self, draws=None):
        """A table of the main generator, complete: nothing missing, no removed rows.

        Which kinds of table it draws most can be set like the knobs of a
        system (`broad_knobs`): the families of unit and pattern, how often a
        table has one, the share without a trend, the noise profiles.
        """
        if self._main is None:
            import generate_operational_data as runner
            from scm_generator import OperationalSCMGenerator

            chosen = (SETTINGS if self.settings is None else self.settings).get(
                BROAD, {}
            )
            settings = dict(
                runner.generator_settings(),
                missingness_probability=0.0,
                row_gap_probability=0.0,
                coarse_copy_probability=0.0,
                aggregate_copy_probability=0.0,
                sign_inversion_probability=0.0,
                min_rows=self.min_rows,
                # Its own lengths: uniform from min_rows, not the runner's mix.
                row_ranges=None,
            )
            for knob, setting in BROAD_SETTINGS.items():
                if knob in chosen:
                    settings[setting] = chosen[knob]
            self._main = OperationalSCMGenerator(self.output_dir, **settings)
        self._main.rng = self.rng
        trend_free = bool(self.rng.random() < self._main.trend_free_fraction)
        model, frame = self._main._sample_accepted_model(trend_free)
        model["system"] = BROAD
        if draws is not None:
            family = model.get("plant", {}).get("family")
            draws += [("trend_free", trend_free), ("has_plant", family is not None)]
            if family is not None:
                draws.append(("plant", str(family)))
            profile = model.get("noise_profile", {}).get("name")
            if profile is not None:
                draws.append(("noise_profile", str(profile)))
        return model, frame

    def sample_model(self, system=None, draws=None):
        r = self.rng
        rows = self.max_rows
        if r.random() >= self.full_length_probability:
            rows = int(r.integers(self.min_rows, self.max_rows + 1))
        if system is None:
            names = [n for n in self.system_weights if n != BROAD]
            chances = np.array([self.system_weights[n] for n in names])
            system = str(r.choice(names, p=chances / chances.sum()))
        model = SYSTEMS[system](Knobs(r, system, self.settings, draws=draws))
        model.update(
            version=1,
            generator="annealing",
            system=system,
            rows=rows,
            seed=int(r.integers(0, 2**63)),
        )
        model.setdefault("recording", {})
        return model

    def _sample_accepted_model(self, trend_free=None, system=None, draws=None):
        """(model, table); a table whose outcome never moves is drawn again.

        `draws`, a list, receives every (knob, drawn value) of the kept model.
        """
        self.attempts = 0
        for _ in range(50000):
            self.attempts += 1
            if draws is not None:
                draws.clear()
            if system is None:
                names = list(self.system_weights)
                chances = np.array([self.system_weights[n] for n in names])
                chosen = str(self.rng.choice(names, p=chances / chances.sum()))
            else:
                chosen = system
            if chosen == BROAD:
                model, frame = self._broad_table(draws)
            else:
                model = self.sample_model(chosen, draws)
                frame = simulate(model)
            outcome = frame["outcome"].to_numpy()
            if np.ptp(outcome) <= 1e-5 * max(1.0, abs(float(np.median(outcome)))):
                continue
            if self.filter is None:
                return model, frame
            values, features = outcome_view(frame)
            if features is None:
                continue
            weight = self.filter.weights(features, self.rng)[0]
            if self.rng.random() >= weight / self.filter.cap:
                continue
            if self.filter.second is not None:
                vector = self.filter.embedding(values)
                if not np.isfinite(vector).all():
                    continue
                seen = np.concatenate([vector, features], axis=1)
                weight = self.filter.second_weights(seen, self.rng)[0]
                if self.rng.random() >= weight / self.filter.second["cap"]:
                    continue
            return model, frame
        raise RuntimeError("Could not draw a table that passes the acceptance test")

    def _write_table(self, model, frame, directory):
        directory.mkdir(exist_ok=False)
        frame.to_parquet(
            directory / "data.parquet",
            engine="pyarrow",
            index=False,
            compression="zstd",
        )
        if self.save_scm:
            (directory / "scm.json").write_text(
                json.dumps(model, indent=2, allow_nan=False), encoding="utf-8"
            )

    def generate(self, num_tables=100):
        folder = self.output_dir / date.today().isoformat()
        folder.mkdir(parents=True, exist_ok=True)
        run, paths = uuid.uuid4().hex[:12], []
        for index in range(num_tables):
            model, frame = self._sample_accepted_model()
            directory = folder / f"table_{run}_{index:06d}"
            self._write_table(model, frame, directory)
            paths.append(directory)
        return paths
