"""A guide that steers which causal models are simulated, before simulating.

Drawing a causal model's parameters takes about 2 ms; simulating it takes
about 85 ms. A small LightGBM model predicts, from the parameters alone, how
real the resulting table will look (the log-odds of P(real | generated),
learned from the blind-spot measure). A drawn model is kept with a chance
that grows with that prediction, and redrawn otherwise, so that the tables
that are simulated lean towards the kinds real records hold. Every kind keeps
a floor chance: nothing becomes impossible.

`model_vector` turns a sampled model into numbers; it reads only the model,
so it works before simulation. The guide itself is a LightGBM text file.
"""

import json
import math
from pathlib import Path

import numpy as np

FAMILIES = (
    "none",
    "relay",
    "pid",
    "batch",
    "step_response",
    "totalizer",
    "stick_slip",
    "interlock",
    "coupled_storage",
    "rotating_machine",
    "held_value",
    "daily_load",
    "daylight",
    "duty_cycle",
    "random_walk",
    "smooth_drift",
    "counts",
    "staircase",
    "oscillation",
    "resource_use",
    "program_cycle",
    "setpoint_schedule",
    "metered_load",
    "coarse_reading",
    "solar_power",
    "rig_cycle",
    "empirical_profile",
    # Round 2 (appended, so earlier codes keep their meaning).
    "seasonal_meter",
    "cycle_counter",
    "vibration",
    "battery_cycler",
    "pressure_switch",
)
PROFILES = ("none", "clean", "low", "moderate", "noisy", "exact")
TRENDS = (
    "none",
    "linear",
    "accelerating",
    "decelerating",
    "broken",
    "multiplicative",
    "saturating",
    "exponential_wear",
    "onset",
    "logistic",
    "maintenance_sawtooth",
    "level_shifts",
)
OPERATIONS = ("none", "shutdown", "reset", "episode")
VOLATILITY = ("none", "growth", "cyclic", "regime", "bursts")
TOPOLOGIES = ("sparse", "fork", "diamond", "dense")
SHAPES = (
    "none",
    "harmonics",
    "sine",
    "pulse",
    "sawtooth",
    "triangle",
    "full_rectified",
    "half_rectified",
    "parabolic",
    "multi_peak",
    "random_spectrum",
)
NOISES = (
    "normal",
    "student_t",
    "laplace",
    "uniform",
    "skewed",
    "poisson",
    "beta",
    "weibull",
    "quantization",
    "perlin",
    "pink",
    "brown",
    "student_t_mixture",
    "normal_mixture",
    "heterogeneous_mixture",
    "contamination",
)
ARTIFACTS = (
    "damping",
    "noise",
    "quantize",
    "clip",
    "deadband",
    "hold",
    "stuck",
    "spikes",
    "dropout",
    "drift",
    "recalibration",
    "interpolated",
)
# Numeric parameters of the units and patterns that the vector carries
# (missing ones are NaN): the knobs with the most say over a table's look.
PLANT_KEYS = (
    "output_gain",
    "load_coupling",
    "load_width",
    "load_tau",
    "process_noise",
    "period",
    "noise",
    "noise_memory",
    "levels",
    "base",
    "day_spread",
    "drift",
    "power",
    "day_fraction",
    "on_time",
    "off_time",
    "dwell",
    "rate",
    "busy",
    "exact",
    "rest",
    "spike_decay",
    "timing_jitter",
    "level_jitter",
    "tau",
    "dither",
    "moves",
    "memory",
    "tail",
    "ramp_share",
    "cloud_depth",
    "cloud_share",
)
# Appended later (a guide reads the first num_feature() numbers it knows):
# the knobs of empirical_profile and the record it draws from.
EMPIRICAL_KEYS = (
    "profile_gain",
    "noise_gain",
    "tilt",
    "rank_map",
    "step_map",
    "slope_gain",
    "spread_gain",
    "load_gain",
)
SOURCES = (
    "mds",
    "3w",
    "electricity",
    "hydraulic",
    "neats",
    "metropt3",
    "tablet_compression",
    "kelmarsh",
    "solar",
    "tennessee_eastman",
    "boiler",
    "battery",
    "caster",
    "batadal",
    "pronto",
    "skab",
)


def _code(value, options):
    return float(options.index(value)) if value in options else -1.0


def _number(value):
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    if (
        isinstance(value, list)
        and value
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
    ):
        return float(np.mean(value))
    return math.nan


def model_vector(model):
    """The numbers that describe a sampled model, before it is simulated."""
    outcome = model.get("outcome", {})
    plant = model.get("plant", {})
    seasons = outcome.get("seasons", [])
    first = seasons[0] if seasons else {}
    observation = model.get("observation", {})
    artifacts = observation.get("artifacts", {}).get("outcome", [])
    kinds = {a["kind"] for a in artifacts}
    stored = next((a for a in artifacts if a["kind"] == "quantize"), {})
    vector = [
        _code(plant.get("family", "none"), FAMILIES),
        _code(model.get("noise_profile", {}).get("name", "none"), PROFILES),
        _code(outcome.get("trend", {}).get("kind", "none"), TRENDS),
        _code(outcome.get("operation", {}).get("mode", "none"), OPERATIONS),
        _code(outcome.get("volatility", {}).get("mode", "none"), VOLATILITY),
        _code(model.get("topology", "sparse"), TOPOLOGIES),
        _code(
            first.get("fourier", {}).get("family", "harmonics") if first else "none",
            SHAPES,
        ),
        _code(outcome.get("noise", {}).get("kind", "normal"), NOISES),
        float(model.get("rows", 0)),
        float(model.get("recorded_rows", model.get("rows", 0))),
        float(bool(model.get("trend_free", False))),
        float(len(seasons)),
        float(first.get("period", 0.0)),
        float(first.get("amplitude", 0.0)),
        float(outcome.get("white_noise_scale", 0.0)),
        float(outcome.get("noise", {}).get("scale", 0.0)),
        float(outcome.get("persistence", 0.0)),
        float(outcome.get("heteroskedasticity", 0.0)),
        float(len(outcome.get("edges", []))),
        float(sum(outcome.get("outcome_ar_weights", []))),
        float("wander" in outcome),
        float("ringing" in outcome),
        float(bool(outcome.get("event_parent"))),
        float(outcome.get("quantization_step", 0.0) > 0),
        float("sensor" in outcome),
        float(bool(observation.get("missing"))),
        float("row_gaps" in model),
        float(bool(observation.get("redundant"))),
        *[float(kind in kinds) for kind in ARTIFACTS],
        float(stored.get("levels", math.nan)),
        float(bool(stored.get("decimal"))),
        float(stored.get("dither", 0.0)),
        *[_number(plant.get(key)) for key in PLANT_KEYS],
        *[_number(plant.get(key)) for key in EMPIRICAL_KEYS],
        *_record(plant),
    ]
    return np.asarray(vector, dtype=np.float64)


def _record(plant):
    """The bank record an empirical_profile draws from (NaN otherwise)."""
    if plant.get("family") != "empirical_profile":
        return [math.nan] * 7
    try:
        from .operational_patterns import empirical_bank
    except ImportError:
        from operational_patterns import empirical_bank
    bank, entry = empirical_bank(), plant["entry"]
    return [
        float(bank["period"][entry]),
        float(bank["floor_share"][entry]),
        float(bank["levels"][entry]),
        float(bank["slope"][entry]),
        float(bank["remainder_sd"][entry]),
        float(bank["cycle_size"][entry]),
        _code(str(bank["sources"][entry]), SOURCES),
    ]


class ParameterGuide:
    """Keep a drawn model with a chance that grows with its predicted realism.

    chance = clip(exp(strength * (predicted log-odds - centre)), floor, 1)
    """

    def __init__(self, path, strength=1.0, centre=0.0, floor=0.1):
        import lightgbm

        self.booster = lightgbm.Booster(model_file=str(path))
        self.width = self.booster.num_feature()
        self.strength, self.centre, self.floor = strength, centre, floor
        # The families the guide was trained on (guide.json beside it); the
        # first guide knew all but empirical_profile.
        facts = Path(path).with_suffix(".json")
        known = json.loads(facts.read_text()) if facts.is_file() else {}
        self.families = set(
            known.get("families", FAMILIES[: FAMILIES.index("empirical_profile")])
        )

    def chance(self, model):
        # A family the guide was not trained on is not judged by it.
        if model.get("plant", {}).get("family", "none") not in self.families:
            return 1.0
        vector = model_vector(model)[: self.width]
        predicted = float(self.booster.predict(vector[None, :], num_threads=1)[0])
        return min(
            1.0,
            max(self.floor, math.exp(self.strength * (predicted - self.centre))),
        )
