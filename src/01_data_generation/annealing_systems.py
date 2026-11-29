"""The kinds of system the annealing generator draws.

A system is a function (knobs) -> model: a list of nodes in causal order
(name, structural equation, parents, parameters), the node that is recorded
as the outcome, the nodes recorded as covariates, and how each recorded node
is stored. The structure of a system varies from draw to draw (how many
units, which optional influences, which channel is the target) and so do all
parameters. The equations are those of annealing_generator.py.

Every random choice goes through a named knob: a range or a chance written
here as its default. `annealing_settings.json` can replace the range or the
chance of a knob; that file is written by the tuning step of
`src/13_dataset_similarity/annealing_realism.py`, which moves ranges until
the system's channels are hard to tell from the benchmark series the system
is the counterpart of (TARGETS). Ranges are set from how those series score
on summary descriptors, never from recorded values.
"""

import json
from pathlib import Path

import numpy as np

SETTINGS_FILE = Path(__file__).with_name("annealing_settings.json")
SETTINGS = (
    json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    if SETTINGS_FILE.exists()
    else {}
)


class Knobs:
    """Named random choices of one system; settings replace the defaults."""

    def __init__(self, rng, system, settings=None, seen=None, draws=None):
        self.rng, self.system = rng, system
        self.settings = (SETTINGS if settings is None else settings).get(system, {})
        self.seen = seen  # Filled with (kind, default) per knob when given.
        self.draws = draws  # Filled with (knob, drawn value) when given.

    def _drawn(self, name, value):
        if self.draws is not None:
            self.draws.append((name, value))
        return value

    def _value(self, name, kind, default):
        if self.seen is not None:
            self.seen.setdefault(name, (kind, default))
        return self.settings.get(name, default)

    def lu(self, name, low, high):
        """Log-uniform between the knob's bounds."""
        low, high = self._value(name, "lu", [low, high])
        return self._drawn(
            name, float(np.exp(self.rng.uniform(np.log(low), np.log(high))))
        )

    def u(self, name, low, high):
        """Uniform between the knob's bounds."""
        low, high = self._value(name, "u", [low, high])
        return self._drawn(name, float(self.rng.uniform(low, high)))

    def n(self, name, low, high):
        """A whole number between the knob's bounds, both included."""
        low, high = self._value(name, "n", [low, high])
        return self._drawn(
            name, int(self.rng.integers(int(round(low)), int(round(high)) + 1))
        )

    def p(self, name, probability):
        """True with the knob's chance."""
        return self._drawn(
            name, bool(self.rng.random() < self._value(name, "p", probability))
        )

    def memory(self, name, low, high):
        """How much a disturbance remembers: 1 minus a log-uniform draw."""
        return 1.0 - self.lu(name, low, high)

    def pick(self, name, weights):
        """One of the options, by the knob's weights."""
        weights = self._value(name, "w", dict(weights))
        options = list(weights)
        chances = np.array([max(0.0, weights[o]) for o in options], dtype=float)
        return self._drawn(
            name, options[int(self.rng.choice(len(options), p=chances / chances.sum()))]
        )


class Build:
    """Collects the nodes of one model in causal order."""

    def __init__(self, knobs):
        self.k, self.rng, self.nodes, self.recording = knobs, knobs.rng, [], {}

    def add(self, name, equation, parents=(), **params):
        self.nodes.append(
            {
                "name": name,
                "equation": equation,
                "parents": list(parents),
                "params": params,
            }
        )
        return name

    def noise(self, name, scale, *, prefix="", defaults=None):
        """A disturbance whose memory, tails and busy stretches are knobs."""
        k = self.k
        d = {
            "white": 0.4,
            "slow": (0.02, 0.6),
            "tail": 0.0,
            "busy": 0.0,
            **(defaults or {}),
        }
        return self.add(
            name,
            "noise",
            scale=scale,
            memory=0.0
            if k.p(prefix + "noise_white", d["white"])
            else k.memory(prefix + "noise_memory", *d["slow"]),
            tail=k.u(prefix + "noise_tail_weight", 2.5, 8)
            if k.p(prefix + "noise_heavy_tails", d["tail"])
            else 0.0,
            busy=k.u(prefix + "noise_busy_depth", 0.4, 1.3)
            if k.p(prefix + "noise_busy", d["busy"])
            else 0.0,
            busy_tau=k.lu(prefix + "noise_busy_tau", 10, 200),
        )

    def store(self, name, *, levels=None, damping=None, bend=None, hold=None):
        """How a recorded node is stored: resolution, response time, a bent scale."""
        artifacts = self.recording.setdefault(name, [])
        if damping:
            artifacts.append({"kind": "damping", "tau": float(damping)})
        if hold:
            artifacts.append({"kind": "hold", "every": int(hold)})
        if levels:
            artifacts.append(
                {
                    "kind": "quantize",
                    "levels": float(levels),
                    "phase": float(self.rng.uniform(0, 1)),
                }
            )
        if bend:
            artifacts.append({"kind": "bend", "curve": float(bend)})

    def grid(self, name, low, high, *, chance=0.8, bend=0.0, prefix=""):
        """Store a node at a drawn resolution, by the knobs of the system."""
        k = self.k
        if k.p(prefix + "stored_coarse", chance):
            curve = (
                k.u(prefix + "bend_size", -0.6, 0.6)
                if k.p(prefix + "bent_scale", bend)
                else None
            )
            self.store(name, levels=k.lu(prefix + "levels", low, high), bend=curve)

    def model(self, outcome, others, most=5):
        """The model with `outcome` as the target and some other channels visible."""
        r = self.rng
        others = [name for name in others if name != outcome]
        count = int(min(len(others), self.k.n("visible", 0, most)))
        chosen = list(r.choice(others, size=count, replace=False)) if count else []
        recording = {
            name: spec
            for name, spec in self.recording.items()
            if name in [outcome, *chosen]
        }
        return {
            "nodes": self.nodes,
            "outcome": str(outcome),
            "visible": [str(name) for name in chosen],
            "recording": recording,
        }


def shape(k, prefix, *, plateau=0.5, knots=(3, 8), smoothing=(0.01, 0.2), quiet=True):
    """Parameters of a repeating shape: knots joined by slopes or plateaus."""
    r = k.rng
    count = k.n(prefix + "_knots", *knots)
    values = r.uniform(0.15, 1.0, count)
    if quiet:
        values[int(r.integers(count))] = k.u(prefix + "_quiet_level", 0.0, 0.2)
    return {
        "positions": np.sort(r.uniform(0, 1, count)).tolist(),
        "values": values.tolist(),
        "hold": k.p(prefix + "_plateaus", plateau),
        "smoothing": k.u(prefix + "_smoothing", *smoothing),
    }


def clock(b, weights, name="clock"):
    """A clock whose cycle is a day at one of the common sampling rates."""
    period = float(b.k.pick("day_points", {str(p): w for p, w in weights.items()}))
    return b.add(name, "clock", period=period, offset=float(b.rng.uniform(0, 1)))


def choose(b, channels):
    return str(b.rng.choice(channels))


def metering(k):
    """Electricity meters of customers on one grid: a shared calendar and weather."""
    b = Build(k)
    clock(b, {96: 5, 24: 4, 48: 1, 7: 1, 144: 0.5})
    b.add("weather", "noise", scale=1.0, memory=k.memory("weather_memory", 0.002, 0.05))
    week = {
        "week": 7,
        "rest_days": k.n("rest_days", 0, 2),
        "shift": int(b.rng.integers(7)),
    }
    meters = []
    for i in range(k.n("meters", 2, 5)):
        habit = b.add(
            f"habit_{i}", "profile", ["clock"], **shape(k, "habit", plateau=0.6)
        )
        day = b.add(
            f"day_{i}",
            "per_cycle",
            ["clock"],
            law="lognormal",
            spread=k.lu("day_spread", 0.03, 0.4),
            memory=k.u("day_memory", 0, 0.8),
            rest_factor=k.u("rest_factor", 0.2, 1.1),
            **week,
        )
        use = b.add(f"use_{i}", "product", [habit, day], gain=1.0)
        jitter = b.noise(
            f"jitter_{i}",
            k.lu("jitter", 0.02, 0.6),
            defaults={"white": 0.5, "slow": (0.1, 0.8), "tail": 0.5},
        )
        scatter = b.add(f"scatter_{i}", "product", [use, jitter], gain=1.0)
        parts = [use, scatter, "weather"]
        weights = [1.0, 1.0, k.u("weather_weight", -0.15, 0.15)]
        if k.p("bursts", 0.3):
            parts.append(
                b.add(
                    f"burst_{i}",
                    "spikes",
                    rate=k.lu("burst_rate", 0.002, 0.05),
                    size=k.lu("burst_size", 0.2, 1.5),
                    tail=k.u("burst_tail", 1.5, 4),
                )
            )
            weights.append(1.0)
        raw = b.add(
            f"demand_{i}",
            "sum",
            parts,
            weights=weights,
            offset=k.u("base_load", 0.02, 0.6),
        )
        meter = b.add(f"meter_{i}", "transform", [raw], kind="floor", threshold=0.0)
        b.grid(meter, 15, 600, chance=0.85)
        meters.append(meter)
    return b.model(choose(b, meters), meters + ["weather"])


def solar_site(k):
    """Panels under one sky: the arc of the sun, clear and dull days, an inverter limit."""
    b = Build(k)
    clock(b, {24: 4, 144: 5, 96: 0.3, 48: 0.3, 288: 0.3})
    b.add(
        "sun",
        "arc",
        ["clock"],
        day_fraction=k.u("day_fraction", 0.33, 0.45),
        power=k.u("arc_power", 0.4, 1.3),
        skew=k.u("arc_skew", -0.15, 0.15),
    )
    # Most days are clear and alike; some are dull, each in its own way.
    b.add(
        "sky",
        "per_cycle",
        ["clock"],
        law="mixed",
        clear=k.u("clear_days", 0.5, 0.95),
        clear_low=k.u("clear_low", 0.85, 1.0),
        a=k.u("dull_a", 0.5, 3),
        b=k.u("dull_b", 1.0, 5),
    )
    b.add(
        "cloud",
        "noise",
        scale=k.u("cloud_swing", 0.5, 3),
        memory=k.memory("cloud_memory", 0.003, 0.15),
    )
    depth = k.u("cloud_depth", 0.0, 0.4) if k.p("clouds", 0.5) else 0.0
    b.add("shade", "transform", ["cloud"], kind="tanh", gain=depth, width=1.0)
    b.add("open", "sum", ["shade"], weights=[-1.0], offset=1.0 - depth)
    b.add("light", "product", ["sun", "sky", "open"], gain=1.0)
    panels = []
    for i in range(k.n("panels", 1, 5)):
        size = k.lu("panel_size", 0.5, 2.0)
        raw = b.add(f"yield_{i}", "product", ["light"], gain=size)
        if k.p("inverter_limit", 0.6):
            # The inverter is smaller than the panels: clear days are cut flat.
            raw = b.add(
                f"limit_{i}",
                "transform",
                [raw],
                kind="clip",
                low=0.0,
                high=size * k.u("limit_share", 0.45, 0.95),
            )
        panel = b.add(
            f"panel_{i}",
            "transform",
            [raw],
            kind="floor",
            threshold=size * k.u("wake_level", 0, 0.03),
        )
        b.grid(panel, 1000, 20000, chance=1.0)
        panels.append(panel)
    return b.model(choose(b, panels), panels + ["light"])


def tablet_press(k):
    """A tablet press: forces per tablet around a setting, coarse readings."""
    b = Build(k)
    moves = k.p("setting_moves", 0.4)
    b.add(
        "setting",
        "steps",
        dwell=k.lu("setting_dwell", 80, 1500) if moves else 1e6,
        dwell_spread=0.6,
        mode="walk",
        size=k.lu("setting_step", 0.3, 3),
        size_spread=0.5,
    )
    b.add(
        "powder",
        "noise",
        scale=k.lu("powder_swing", 0.05, 1.0),
        memory=k.memory("powder_memory", 0.003, 0.2),
    )
    channels = []
    for i in range(k.n("channels", 2, 5)):
        scatter = b.noise(
            f"scatter_{i}",
            1.0,
            defaults={"white": 0.7, "slow": (0.3, 0.9), "tail": 0.4},
        )
        force = b.add(
            f"force_{i}",
            "sum",
            ["setting", "powder", scatter],
            weights=[
                k.u("setting_weight", 0.3, 1.5),
                k.u("powder_weight", 0.2, 1.2),
                1.0,
            ],
            offset=0.0,
        )
        b.grid(force, 6, 60, chance=0.9)
        channels.append(force)
    return b.model(choose(b, channels), channels + ["setting"])


def caster_line(k):
    """A casting line: settings held for long, moved in steps and ramps; sensors that follow.

    Most channels of such a line are flows, pressures and levels held at a
    setting: what a window shows is the noise around it, and now and then
    the move to another setting.
    """
    b = Build(k)
    b.add(
        "setting",
        "steps",
        dwell=k.lu("dwell", 15, 6000),
        dwell_spread=k.lu("dwell_spread", 0.2, 1.0),
        mode=k.pick("setting_kind", {"walk": 0.45, "counter": 0.35, "recipe": 0.2}),
        levels=b.rng.uniform(-2, 2, k.n("recipe_levels", 2, 5)).tolist(),
        size=1.0,
        size_spread=k.lu("step_spread", 0.1, 1.0),
        ramp=k.u("ramp_share", 0.1, 0.9) if k.p("ramps", 0.6) else 0.0,
    )
    b.add(
        "drift",
        "noise",
        scale=k.lu("drift_swing", 0.05, 1.5),
        memory=k.memory("drift_memory", 0.002, 0.05),
    )
    channels = []
    for i in range(k.n("sensors", 2, 6)):
        tau = k.lu("lag", 1, 40)
        follow = b.add(
            f"follow_{i}",
            "response",
            ["setting"],
            tau_up=tau,
            tau_down=tau * k.lu("lag_asymmetry", 0.5, 2),
        )
        noise = b.noise(f"noise_{i}", k.lu("noise", 0.005, 1.5), defaults={"busy": 0.4})
        sensor = b.add(
            f"sensor_{i}",
            "sum",
            [follow, "drift", noise],
            weights=[
                float(b.rng.choice([-1, 1])) * k.lu("setting_weight", 0.03, 2),
                k.u("drift_weight", 0, 1) if k.p("drifts", 0.5) else 0.0,
                1.0,
            ],
            offset=0.0,
        )
        b.grid(sensor, 30, 3000, chance=0.8, bend=0.35)
        channels.append(sensor)
    return b.model(choose(b, channels), channels + ["setting"])


def microgrid(k):
    """A small grid: battery, generator and solar inverter power in whole units."""
    b = Build(k)
    b.add(
        "dispatch",
        "steps",
        dwell=k.lu("dwell", 20, 600),
        dwell_spread=k.lu("dwell_spread", 0.3, 1.0),
        mode="walk",
        size=k.lu("step", 0.5, 3),
        size_spread=k.lu("step_spread", 0.2, 0.9),
    )
    b.add(
        "load",
        "noise",
        scale=k.lu("load_swing", 0.3, 2.0),
        memory=k.memory("load_memory", 0.002, 0.1),
    )
    channels = []
    for i in range(k.n("units", 2, 5)):
        ripple = b.noise(
            f"ripple_{i}", k.lu("ripple", 0.1, 1.5), defaults={"white": 0.6}
        )
        power = b.add(
            f"power_{i}",
            "sum",
            ["dispatch", "load", ripple],
            weights=[k.u("dispatch_weight", 0, 1.5), k.u("load_weight", 0, 1.5), 1.0],
            offset=0.0,
        )
        b.grid(power, 3, 40, chance=1.0)
        channels.append(power)
    return b.model(choose(b, channels), channels + ["dispatch"])


def oil_well(k):
    """A producing well: slow pressures and temperatures, valves that step."""
    b = Build(k)
    b.add(
        "reservoir",
        "noise",
        scale=1.0,
        memory=k.memory("reservoir_memory", 0.0003, 0.01),
    )
    b.add(
        "valve",
        "steps",
        dwell=k.lu("valve_dwell", 100, 2000),
        dwell_spread=0.7,
        mode="recipe",
        levels=b.rng.uniform(-1, 1, k.n("valve_positions", 2, 3)).tolist(),
        size=1.0,
        size_spread=0.3,
    )
    channels = []
    for i in range(k.n("gauges", 2, 6)):
        tau = k.lu("valve_lag", 20, 600)
        flow = b.add(f"flow_{i}", "response", ["valve"], tau_up=tau, tau_down=tau)
        body = b.add(
            f"body_{i}",
            "response",
            ["reservoir"],
            tau_up=k.lu("body_lag", 5, 200),
            tau_down=k.lu("body_lag", 5, 200),
        )
        felt = k.u("valve_weight", -2, 2) if k.p("valve_felt", 0.5) else 0.0
        raw = b.add(f"state_{i}", "sum", [body, flow], weights=[1.0, felt], offset=0.0)
        if k.p("logged_rarely", 0.45):
            raw = b.add(
                f"logged_{i}",
                "sample",
                [raw],
                every=int(k.lu("log_interval", 8, 200)),
                join=k.pick("log_join", {"line": 0.8, "hold": 0.2}),
            )
        if k.p("hiss", 0.3):
            hiss = b.noise(f"hiss_{i}", k.lu("hiss_size", 0.0005, 0.02))
            raw = b.add(
                f"noisy_{i}", "sum", [raw, hiss], weights=[1.0, 1.0], offset=0.0
            )
        gauge = b.add(f"gauge_{i}", "sum", [raw], weights=[1.0], offset=0.0)
        b.grid(gauge, 200, 20000, chance=0.6)
        channels.append(gauge)
    if k.p("valve_recorded", 0.5):
        channels.append("valve")
    return b.model(choose(b, channels), channels)


def drilling_rig(k):
    """A drilling rig: work that stops for connections, noisy downhole channels."""
    b = Build(k)
    b.add(
        "working",
        "state",
        on=k.lu("work_time", 30, 600),
        off=k.lu("stop_time", 3, 80),
        jitter=k.lu("time_jitter", 0.2, 0.9),
    )
    b.add("depth", "noise", scale=1.0, memory=k.memory("depth_memory", 0.001, 0.03))
    channels = []
    for i in range(k.n("channels", 2, 6)):
        tau = k.lu("engage_lag", 0.5, 15)
        engaged = b.add(
            f"engaged_{i}",
            "response",
            ["working"],
            tau_up=tau,
            tau_down=tau * k.lu("release_ratio", 0.3, 3),
        )
        texture = b.noise(
            f"texture_{i}",
            k.lu("texture", 0.05, 1.0),
            defaults={"tail": 0.5, "busy": 0.5},
        )
        level = b.add(
            f"level_{i}",
            "sum",
            ["depth", texture],
            weights=[k.u("depth_weight", 0, 1.5), 1.0],
            offset=k.u("working_level", 1, 6),
        )
        parents = [level, engaged] if k.p("stops_felt", 0.6) else [level]
        raw = b.add(f"signal_{i}", "product", parents, gain=1.0)
        b.grid(raw, 40, 5000, chance=0.6)
        channels.append(raw)
    return b.model(choose(b, channels), channels + ["working"])


def air_compressor(k):
    """A compressor that fills a reservoir: pressure in a band, motor on and off."""
    b = Build(k)
    b.add(
        "demand",
        "noise",
        scale=k.u("demand_swing", 0.05, 0.4),
        memory=k.memory("demand_memory", 0.005, 0.1),
    )
    b.add("draw", "sum", ["demand"], weights=[1.0], offset=1.0)
    on, off = k.lu("run_time", 4, 120), k.lu("rest_time", 8, 400)
    b.add(
        "reservoir",
        "relay",
        ["draw"],
        fill=1 / on + 1 / off,
        drain=1 / off,
        leak=k.p("leak", 0.5),
        band_jitter=k.u("band_jitter", 0, 0.06),
    )
    channels = ["reservoir"]
    b.grid("reservoir", 40, 2000, chance=1.0)
    for i in range(k.n("channels", 1, 4)):
        kind = k.pick("channel_kind", {"current": 1, "pressure": 1, "temperature": 1})
        if kind == "current":
            ripple = b.noise(
                f"ripple_{i}", k.lu("ripple", 0.003, 0.08), defaults={"white": 0.7}
            )
            drive = b.add(
                f"drive_{i}",
                "response",
                ["reservoir.status"],
                tau_up=k.lu("motor_lag", 0.3, 3),
                tau_down=k.lu("motor_lag", 0.3, 3),
            )
            raw = b.add(
                f"amps_{i}",
                "sum",
                [drive, ripple],
                weights=[1.0, 1.0],
                offset=k.u("idle_current", 0, 0.3),
            )
        elif kind == "pressure":
            follow = b.add(
                f"line_{i}",
                "response",
                ["reservoir.status"],
                tau_up=k.lu("line_rise", 0.5, 20),
                tau_down=k.lu("line_fall", 0.5, 60),
            )
            raw = b.add(
                f"bar_{i}",
                "sum",
                [follow, "reservoir"],
                weights=[1.0, k.u("reservoir_weight", 0, 0.5)],
                offset=0.0,
            )
        else:
            raw = b.add(
                f"heat_{i}",
                "response",
                ["reservoir.status"],
                tau_up=k.lu("heat_lag", 20, 400),
                tau_down=k.lu("heat_lag", 20, 400),
            )
        b.grid(raw, 40, 2000, chance=1.0)
        channels.append(raw)
    return b.model(choose(b, channels), channels)


def periodic_telemetry(k):
    """A unit with a steady rhythm: a waveform whose size and base level wander."""
    b = Build(k)
    b.add(
        "clock",
        "clock",
        period=k.lu("period", 8, 140),
        offset=float(b.rng.uniform(0, 1)),
    )
    b.add(
        "size",
        "per_cycle",
        ["clock"],
        law="lognormal",
        spread=k.lu("size_spread", 0.02, 0.4),
        memory=k.u("size_memory", 0, 0.95),
    )
    b.add(
        "base",
        "noise",
        scale=k.lu("base_swing", 0.02, 0.8),
        memory=k.memory("base_memory", 0.002, 0.05),
    )
    channels = []
    for i in range(k.n("pickups", 1, 3)):
        wave = b.add(
            f"wave_{i}",
            "profile",
            ["clock"],
            **shape(
                k,
                "wave",
                plateau=0.25,
                knots=(2, 7),
                smoothing=(0.02, 0.3),
                quiet=False,
            ),
        )
        beat = b.add(
            f"beat_{i}", "product", [wave, "size"], gain=float(b.rng.choice([-1, 1]))
        )
        hiss = b.noise(f"hiss_{i}", k.lu("hiss", 0.005, 0.25), defaults={"white": 0.5})
        raw = b.add(
            f"pickup_{i}",
            "sum",
            [beat, "base", hiss],
            weights=[1.0, 1.0, 1.0],
            offset=0.0,
        )
        if k.p("damped", 0.4):
            b.store(raw, damping=k.lu("damping", 0.5, 3))
        b.grid(raw, 100, 5000, chance=0.6)
        channels.append(raw)
    return b.model(choose(b, channels), channels)


def control_rig(k):
    """A simulated control rig: smooth controlled variables, commands, rare upsets."""
    b = Build(k)
    b.add(
        "command",
        "steps",
        dwell=k.lu("dwell", 60, 1500),
        dwell_spread=0.8,
        mode="walk",
        size=k.lu("step", 0.3, 2),
        size_spread=0.6,
        ramp=k.u("ramp_share", 0, 1) if k.p("ramps", 0.6) else 0.0,
    )
    b.add("upset", "noise", scale=1.0, memory=k.memory("upset_memory", 0.003, 0.05))
    channels = []
    for i in range(k.n("readings", 2, 6)):
        tau = k.lu("lag", 2, 80)
        follow = b.add(f"follow_{i}", "response", ["command"], tau_up=tau, tau_down=tau)
        slow = b.add(
            f"slow_{i}",
            "response",
            ["upset"],
            tau_up=k.lu("upset_lag", 1, 30),
            tau_down=k.lu("upset_lag", 1, 30),
        )
        parts, weights = [follow, slow], [k.u("command_weight", 0, 1.5), 1.0]
        if k.p("kicks", 0.25):
            parts.append(
                b.add(
                    f"kick_{i}",
                    "spikes",
                    rate=k.lu("kick_rate", 0.002, 0.08),
                    size=k.lu("kick_size", 0.3, 3),
                    tail=k.u("kick_tail", 1.5, 4),
                    both=k.p("kick_both_ways", 0.3),
                    decay=k.lu("kick_decay", 1, 10)
                    if k.p("kick_lingers", 0.4)
                    else 0.0,
                )
            )
            weights.append(1.0)
        if k.p("hiss", 0.5):
            parts.append(b.noise(f"hiss_{i}", k.lu("hiss_size", 0.002, 0.1)))
            weights.append(1.0)
        channels.append(
            b.add(f"reading_{i}", "sum", parts, weights=weights, offset=0.0)
        )
    return b.model(choose(b, channels), channels + ["command"])


def service_telemetry(k):
    """A software service: a load that shifts with releases, noise that follows it."""
    b = Build(k)
    b.add(
        "release",
        "steps",
        dwell=k.lu("dwell", 80, 2000),
        dwell_spread=0.9,
        mode="walk",
        size=k.lu("step", 0.5, 4),
        size_spread=0.7,
    )
    b.add("traffic", "noise", scale=1.0, memory=k.memory("traffic_memory", 0.002, 0.1))
    channels = []
    for i in range(k.n("metrics", 1, 4)):
        hiss = b.noise(
            f"hiss_{i}", k.lu("hiss", 0.02, 0.8), defaults={"white": 0.5, "busy": 0.5}
        )
        parts = ["release", "traffic", hiss]
        weights = [k.u("release_weight", 0, 1.5), k.u("traffic_weight", 0, 1.5), 1.0]
        if k.p("bursts", 0.3):
            parts.append(
                b.add(
                    f"burst_{i}",
                    "spikes",
                    rate=k.lu("burst_rate", 0.002, 0.03),
                    size=k.lu("burst_size", 1, 8),
                    tail=k.u("burst_tail", 1.5, 4),
                    decay=k.lu("burst_decay", 1, 20)
                    if k.p("burst_lingers", 0.5)
                    else 0.0,
                )
            )
            weights.append(1.0)
        channels.append(b.add(f"metric_{i}", "sum", parts, weights=weights, offset=0.0))
    return b.model(choose(b, channels), channels)


def grid_area(k):
    """A bidding area: load with a daily and weekly rhythm, solar, wind, price."""
    b = Build(k)
    clock(b, {96: 5, 48: 4, 24: 2})
    b.add(
        "habit",
        "profile",
        ["clock"],
        **shape(k, "habit", plateau=0.1, knots=(3, 6), smoothing=(0.1, 0.3)),
    )
    b.add(
        "day",
        "per_cycle",
        ["clock"],
        law="lognormal",
        spread=k.lu("day_spread", 0.02, 0.15),
        memory=k.u("day_memory", 0.3, 0.9),
        week=7,
        rest_days=k.n("rest_days", 0, 2),
        rest_factor=k.u("rest_factor", 0.6, 0.95),
        shift=int(b.rng.integers(7)),
    )
    b.add(
        "season",
        "noise",
        scale=k.lu("season_swing", 0.03, 0.3),
        memory=k.memory("season_memory", 0.001, 0.01),
    )
    b.add(
        "sun",
        "arc",
        ["clock"],
        day_fraction=k.u("day_fraction", 0.3, 0.65),
        power=k.u("arc_power", 0.8, 2.0),
        skew=k.u("arc_skew", -0.1, 0.1),
    )
    b.add(
        "sky",
        "per_cycle",
        ["clock"],
        law="beta",
        a=k.u("clear_a", 1.5, 8),
        b=k.u("clear_b", 0.5, 3),
    )
    b.add(
        "gusts",
        "noise",
        scale=k.u("gust_swing", 0.5, 1.2),
        memory=k.memory("gust_memory", 0.003, 0.03),
    )
    b.add("wind", "transform", ["gusts"], kind="exp")
    channels = []
    for i in range(k.n("loads", 1, 3)):
        scatter = b.add(
            f"scatter_{i}",
            "noise",
            scale=k.lu("scatter", 0.003, 0.04),
            memory=k.memory("scatter_memory", 0.02, 0.5),
        )
        use = b.add(f"use_{i}", "product", ["habit", "day"], gain=1.0)
        load = b.add(
            f"load_{i}",
            "sum",
            [use, "season", scatter],
            weights=[1.0, 1.0, 1.0],
            offset=k.u("base_load", 0.5, 2),
        )
        b.grid(load, 500, 20000, chance=0.5)
        channels.append(load)
    for i in range(k.n("solar_fleets", 0, 2)):
        solar = b.add(
            f"solar_{i}", "product", ["sun", "sky"], gain=k.lu("fleet_size", 0.5, 2)
        )
        b.grid(solar, 200, 5000, chance=0.6, prefix="solar_")
        channels.append(solar)
    for i in range(k.n("wind_fleets", 0, 2)):
        turbine = b.add(
            f"wind_{i}",
            "response",
            ["wind"],
            tau_up=k.lu("wind_lag", 1, 8),
            tau_down=k.lu("wind_lag", 1, 8),
        )
        b.grid(turbine, 500, 20000, chance=0.5, prefix="wind_")
        channels.append(turbine)
    if k.p("price", 0.5):
        bids = b.add(
            "bids",
            "noise",
            scale=k.lu("bid_swing", 0.05, 0.4),
            memory=k.memory("bid_memory", 0.05, 0.6),
            tail=k.u("bid_tail", 2.5, 6),
        )
        channels.append(
            b.add(
                "price",
                "sum",
                [channels[0], "wind", bids],
                weights=[1.0, -k.u("wind_on_price", 0, 0.5), 1.0],
                offset=0.0,
            )
        )
    return b.model(choose(b, channels), channels)


def building(k):
    """A building: room temperatures and humidity that follow the day, appliances."""
    b = Build(k)
    clock(b, {144: 6, 24: 3, 96: 1})
    b.add(
        "outside",
        "profile",
        ["clock"],
        **shape(k, "outside", plateau=0.0, knots=(2, 4), smoothing=(0.2, 0.4)),
    )
    b.add(
        "front",
        "noise",
        scale=k.lu("front_swing", 0.3, 2),
        memory=k.memory("front_memory", 0.001, 0.02),
    )
    b.add(
        "heating",
        "state",
        on=k.lu("heating_on", 10, 200),
        off=k.lu("heating_off", 10, 300),
        jitter=k.lu("heating_jitter", 0.2, 0.8),
    )
    channels = []
    for i in range(k.n("rooms", 2, 6)):
        heated = k.u("heating_weight", 0, 1.5) if k.p("heated", 0.5) else 0.0
        mix = b.add(
            f"mix_{i}",
            "sum",
            ["outside", "front", "heating"],
            weights=[k.u("outside_weight", 0, 2), 1.0, heated],
            offset=0.0,
        )
        room = b.add(
            f"room_{i}",
            "response",
            [mix],
            tau_up=k.lu("room_lag", 3, 120),
            tau_down=k.lu("room_lag", 3, 120),
        )
        b.grid(room, 30, 1500, chance=1.0)
        channels.append(room)
    if k.p("appliances", 0.6):
        rate = b.add(
            "activity",
            "sum",
            ["outside"],
            weights=[k.u("activity_swing", 0.5, 3)],
            offset=k.u("activity_base", 0.1, 1),
        )
        plugs = b.add(
            "appliances",
            "spikes",
            [rate],
            rate=k.lu("plug_rate", 0.02, 0.2),
            size=k.lu("plug_size", 0.5, 3),
            tail=k.u("plug_tail", 1.2, 3),
            decay=k.lu("plug_decay", 0.5, 6),
        )
        b.grid(plugs, 10, 80, chance=1.0, prefix="plug_")
        channels.append(plugs)
    return b.model(choose(b, channels), channels)


def water_network(k):
    """A water network: tanks filled by pumps that switch, demand that follows the day."""
    b = Build(k)
    clock(b, {24: 8, 96: 1, 48: 1})
    b.add(
        "habit",
        "profile",
        ["clock"],
        **shape(k, "habit", plateau=0.2, knots=(3, 7), smoothing=(0.05, 0.25)),
    )
    b.add(
        "scatter",
        "noise",
        scale=k.lu("scatter", 0.02, 0.25),
        memory=k.u("scatter_memory", 0, 0.8),
    )
    b.add(
        "demand",
        "sum",
        ["habit", "scatter"],
        weights=[k.u("habit_weight", 0.5, 1.5), 1.0],
        offset=k.u("base_demand", 0.3, 1.0),
    )
    channels = ["demand"]
    for i in range(k.n("tanks", 1, 4)):
        on, off = k.lu("fill_time", 2, 30), k.lu("drain_time", 2, 40)
        tank = b.add(
            f"tank_{i}",
            "relay",
            ["demand"],
            fill=1 / on + 1 / off,
            drain=1 / off,
            leak=False,
            band_jitter=k.u("band_jitter", 0, 0.1),
        )
        ripple = b.noise(
            f"ripple_{i}", k.lu("ripple", 0.005, 0.1), defaults={"white": 0.6}
        )
        head = b.add(
            f"head_{i}",
            "sum",
            [ripple, tank],
            weights=[1.0, -k.u("head_loss", 0, 0.3)],
            offset=1.0,
        )
        pump = b.add(
            f"pump_{i}",
            "product",
            [f"{tank}.status", head],
            gain=k.lu("pump_size", 0.5, 3),
        )
        pressure = b.add(
            f"pressure_{i}",
            "sum",
            [tank, f"{tank}.status", ripple],
            weights=[
                k.u("level_on_pressure", 0.3, 1.5),
                k.u("pump_on_pressure", 0, 1),
                1.0,
            ],
            offset=0.0,
        )
        channels += [tank, pump, pressure]
    return b.model(choose(b, channels), channels)


def weather_station(k):
    """Weather over a site: slow fronts, a daily swing, wind that gusts."""
    b = Build(k)
    clock(b, {24: 4, 144: 3, 48: 1})
    b.add(
        "day",
        "profile",
        ["clock"],
        **shape(
            k, "day", plateau=0.0, knots=(2, 3), smoothing=(0.25, 0.45), quiet=False
        ),
    )
    b.add("front", "noise", scale=1.0, memory=k.memory("front_memory", 0.001, 0.02))
    channels = []
    for i in range(k.n("instruments", 2, 6)):
        local = b.add(
            f"local_{i}",
            "noise",
            scale=k.lu("local_swing", 0.1, 1.0),
            memory=k.memory("local_memory", 0.005, 0.1),
        )
        swing = k.u("day_weight", 0, 1.5) if k.p("daily_swing", 0.5) else 0.0
        mix = b.add(
            f"mix_{i}",
            "sum",
            ["front", local, "day"],
            weights=[k.u("front_weight", -1.5, 1.5), 1.0, swing],
            offset=0.0,
        )
        air = b.add(
            f"air_{i}",
            "response",
            [mix],
            tau_up=k.lu("lag", 1, 12),
            tau_down=k.lu("lag", 1, 12),
        )
        if k.p("speed_like", 0.3):
            air = b.add(f"speed_{i}", "transform", [air], kind="exp")
        b.grid(air, 300, 20000, chance=0.4)
        channels.append(air)
    return b.model(choose(b, channels), channels)


def service_counts(k):
    """Requests, rides, messages per interval: a daily rhythm, a mood, bursts."""
    b = Build(k)
    clock(b, {24: 6, 288: 2, 96: 1, 7: 1})
    b.add(
        "habit",
        "profile",
        ["clock"],
        **shape(k, "habit", plateau=0.2, knots=(3, 8), smoothing=(0.02, 0.2)),
    )
    b.add(
        "day",
        "per_cycle",
        ["clock"],
        law="lognormal",
        spread=k.lu("day_spread", 0.05, 0.5),
        memory=k.u("day_memory", 0, 0.8),
        week=7,
        rest_days=k.n("rest_days", 0, 2),
        rest_factor=k.u("rest_factor", 0.3, 1.2),
        shift=int(b.rng.integers(7)),
    )
    b.add(
        "mood",
        "noise",
        scale=k.lu("mood_swing", 0.1, 0.8),
        memory=k.memory("mood_memory", 0.005, 0.2),
    )
    b.add("lift", "transform", ["mood"], kind="exp")
    channels = []
    for i in range(k.n("counters", 1, 3)):
        depth = k.u("habit_depth", 0.3, 1.0)
        base = b.add(f"base_{i}", "sum", ["habit"], weights=[depth], offset=1 - depth)
        parts = [base, "day", "lift"]
        if k.p("surges", 0.35):
            surge = b.add(
                f"surge_{i}",
                "spikes",
                rate=k.lu("surge_rate", 0.002, 0.03),
                size=k.lu("surge_size", 2, 20),
                tail=k.u("surge_tail", 1.3, 3),
                decay=k.lu("surge_decay", 1, 10) if k.p("surge_lingers", 0.5) else 0.0,
            )
            parts.append(b.add(f"boost_{i}", "sum", [surge], weights=[1.0], offset=1.0))
        rate = b.add(f"rate_{i}", "product", parts, gain=k.lu("rate", 0.3, 300))
        channels.append(
            b.add(
                f"count_{i}",
                "counts",
                [rate],
                clumping=k.lu("clumping", 0.5, 20) if k.p("clumped", 0.5) else 0.0,
                idle=0.0,
            )
        )
    if k.p("mood_recorded", 0.5):
        b.grid("mood", 20, 100, chance=1.0, prefix="mood_")
        channels.append("mood")
    return b.model(choose(b, channels), channels)


def test_rig(k):
    """A pump test rig: vibration, current, pressure and temperature at steady running."""
    b = Build(k)
    b.add(
        "condition",
        "noise",
        scale=1.0,
        memory=k.memory("condition_memory", 0.002, 0.05),
    )
    channels = []
    for i in range(k.n("sensors", 3, 7)):
        hiss = b.noise(
            f"hiss_{i}", 1.0, defaults={"white": 0.5, "slow": (0.05, 0.8), "tail": 0.4}
        )
        sensor = b.add(
            f"sensor_{i}",
            "sum",
            ["condition", hiss],
            weights=[k.u("condition_weight", 0, 1.5), 1.0],
            offset=0.0,
        )
        b.grid(sensor, 10, 3000, chance=0.6)
        channels.append(sensor)
    return b.model(choose(b, channels), channels)


def transformer(k):
    """A transformer: loads of its feeders by the hour, oil temperature that follows."""
    b = Build(k)
    clock(b, {24: 8, 96: 2})
    b.add(
        "season",
        "noise",
        scale=k.lu("season_swing", 0.2, 1.0),
        memory=k.memory("season_memory", 0.002, 0.02),
    )
    feeders = []
    for i in range(k.n("feeders", 2, 5)):
        habit = b.add(
            f"habit_{i}", "profile", ["clock"], **shape(k, "habit", plateau=0.3)
        )
        day = b.add(
            f"day_{i}",
            "per_cycle",
            ["clock"],
            law="lognormal",
            spread=k.lu("day_spread", 0.05, 0.5),
            memory=k.u("day_memory", 0, 0.7),
        )
        jitter = b.noise(
            f"jitter_{i}",
            k.lu("jitter", 0.1, 0.8),
            defaults={"white": 0.6, "tail": 0.5},
        )
        use = b.add(f"use_{i}", "product", [habit, day], gain=1.0)
        feeder = b.add(
            f"feeder_{i}",
            "sum",
            [use, jitter, "season"],
            weights=[k.u("habit_weight", 0.3, 2), 1.0, k.u("season_weight", 0, 1)],
            offset=0.0,
        )
        b.grid(feeder, 40, 600, chance=1.0)
        feeders.append(feeder)
    total = b.add("total", "sum", feeders, weights=[1.0] * len(feeders), offset=0.0)
    oil = b.add(
        "oil",
        "response",
        [total],
        tau_up=k.lu("oil_lag", 3, 60),
        tau_down=k.lu("oil_lag", 3, 60),
    )
    hiss = b.noise(
        "oil_hiss", k.lu("oil_hiss", 0.02, 0.3), prefix="oil_", defaults={"white": 0.5}
    )
    warm = b.add(
        "oil_temperature",
        "sum",
        [oil, hiss, "season"],
        weights=[k.u("load_on_oil", 0.2, 1), 1.0, 1.0],
        offset=0.0,
    )
    b.grid(warm, 100, 800, chance=1.0, prefix="oil_")
    return b.model(choose(b, feeders + [warm]), feeders + [warm])


def _solar(k, period, day, levels, arc, ripple, memory, smooth, shadow):
    """Plants under one sky: the sun's arc, clear and dull days, broken cloud on dull days."""
    b = Build(k)
    b.add("clock", "clock", period=float(period), offset=float(b.rng.uniform(0, 1)))
    b.add(
        "sun",
        "arc",
        ["clock"],
        day_fraction=k.u("day_fraction", *day),
        power=k.u("arc_power", *arc),
        skew=k.u("arc_skew", -0.12, 0.08),
    )
    # Most days are clear and alike; the others are dull, each in its own way.
    b.add(
        "sky",
        "per_cycle",
        ["clock"],
        law="mixed",
        clear=k.u("clear_days", 0.35, 0.85),
        clear_low=k.u("clear_low", 0.8, 0.97),
        a=k.u("dull_a", 0.7, 2.5),
        b=k.u("dull_b", 0.7, 2.5),
        spell=k.u("spell_memory", 0.0, 0.9),
    )
    # Broken cloud drifts over: it comes in stretches, is deepest on dull days,
    # and passes smoothly, not from one reading to the next.
    b.add(
        "cloud",
        "noise",
        scale=k.lu("cloud_swing", 0.5, 6.0),
        memory=k.u("cloud_memory", *memory),
        busy=k.u("cloud_stretches", 0.3, 1.8),
        busy_tau=k.lu("cloud_stretch_length", period / 12, period),
    )
    passing = k.lu("cloud_passing", *smooth)
    b.add("drift", "response", ["cloud"], tau_up=passing, tau_down=passing)
    b.add("flicker", "transform", ["drift"], kind="tanh", gain=1.0, width=1.0)
    b.add("dullness", "sum", ["sky"], weights=[-1.0], offset=1.0)
    b.add(
        "veil",
        "product",
        ["flicker", "dullness"],
        gain=k.u("dull_day_chatter", 0.2, 1.2),
    )
    b.add(
        "open",
        "sum",
        ["veil", "flicker"],
        weights=[1.0, k.lu("clear_day_chatter", 0.002, 0.08)],
        offset=1.0,
    )
    parts = ["sun", "sky", "open"]
    if k.p("shadows", 0.7):
        # Single clouds: the output drops at once, stays down a while, and is back.
        b.add(
            "shadow",
            "state",
            on=k.lu("shadow_length", *shadow[:2]),
            off=k.lu("shadow_gap", *shadow[2:]),
            jitter=0.7,
        )
        depth = k.u("shadow_depth", 0.05, 0.8)
        parts.append(b.add("cover", "sum", ["shadow"], weights=[-depth], offset=1.0))
    # The season: the sun stands a little higher or lower as the weeks pass.
    b.add(
        "season",
        "noise",
        scale=k.lu("season_swing", 0.01, 0.25),
        memory=k.memory("season_memory", 0.0005, 0.01),
    )
    parts.append(b.add("height", "sum", ["season"], weights=[1.0], offset=1.0))
    b.add("light", "product", parts, gain=1.0)
    plants = []
    for i in range(k.n("plants", 1, 4)):
        size = k.lu("plant_size", 0.5, 2.0)
        haze = b.add(
            f"haze_{i}",
            "noise",
            scale=k.lu("ripple", *ripple),
            memory=k.u("ripple_memory", *memory),
        )
        thin = k.lu("ripple_passing", *smooth)
        soft = b.add(f"soft_{i}", "response", [haze], tau_up=thin, tau_down=thin)
        local = b.add(f"local_{i}", "sum", [soft], weights=[1.0], offset=1.0)
        raw = b.add(f"yield_{i}", "product", ["light"], gain=size)
        if k.p("inverter_limit", 0.85):
            # The inverter is smaller than the panels: clear days are cut flat.
            raw = b.add(
                f"limit_{i}",
                "transform",
                [raw],
                kind="clip",
                low=0.0,
                high=size * k.u("limit_share", 0.5, 0.95),
            )
        # What the plant delivers wavers a little around what the inverter passes.
        raw = b.add(f"output_{i}", "product", [raw, local], gain=1.0)
        plant = b.add(
            f"plant_{i}",
            "transform",
            [raw],
            kind="floor",
            threshold=size * k.lu("wake_level", 0.0005, 0.02),
        )
        b.store(plant, levels=k.lu("levels", *levels))
        plants.append(plant)
    return b.model(choose(b, plants), plants)


def solar_fine(k):
    """Solar plants read every ten minutes: three and a half days in a window."""
    return _solar(
        k,
        144,
        (0.35, 0.42),
        (300, 900),
        (0.4, 2.0),
        (0.01, 0.4),
        (0.3, 0.97),
        (1.0, 10.0),
        (1.0, 12.0, 6.0, 150.0),
    )


def solar_hourly(k):
    """Solar plants by the hour: ten lit hours a day, three weeks in a window."""
    return _solar(
        k,
        24,
        (0.385, 0.43),
        (1800, 6500),
        (0.5, 1.6),
        (0.01, 0.4),
        (0.0, 0.8),
        (0.15, 1.5),
        (1.0, 2.5, 3.0, 40.0),
    )


def site_demand(k):
    """The power demand of one site by the hour: a working day, a night, rest days."""
    b = Build(k)
    b.add("clock", "clock", period=24.0, offset=float(b.rng.uniform(0, 1)))
    # A flat night, a quick climb in the morning, a long day, a slower fall.
    night, climb = k.u("night_length", 0.15, 0.38), k.u("climb", 0.03, 0.12)
    end = k.u("fall_start", 0.75, 0.95)
    noon = (night + climb + end) / 2 + k.u("noon_shift", -0.08, 0.08)
    b.add(
        "habit",
        "profile",
        ["clock"],
        positions=[0.0, night, night + climb, noon - 0.07, noon, noon + 0.07, end],
        values=[
            0.0,
            k.u("night_slope", 0.0, 0.15),
            k.u("morning_level", 0.75, 1.1),
            1.0,
            1.0 - k.u("noon_dip", 0.0, 0.35),
            k.u("afternoon_level", 0.8, 1.15),
            k.u("late_level", 0.6, 1.1),
        ],
        hold=False,
        smoothing=k.u("habit_smoothing", 0.005, 0.08),
    )
    b.add(
        "day",
        "per_cycle",
        ["clock"],
        law="lognormal",
        spread=k.lu("day_spread", 0.02, 0.2),
        memory=k.u("day_memory", 0, 0.8),
        week=7,
        rest_days=k.n("rest_days", 1, 2),
        rest_factor=k.u("rest_factor", 0.3, 0.95),
        shift=int(b.rng.integers(7)),
    )
    b.add(
        "season",
        "noise",
        scale=k.lu("season_swing", 0.01, 0.3),
        memory=k.memory("season_memory", 0.002, 0.03),
    )
    channels = []
    for i in range(k.n("feeds", 1, 3)):
        use = b.add(f"use_{i}", "product", ["habit", "day"], gain=1.0)
        jitter = b.add(
            f"jitter_{i}",
            "noise",
            scale=k.lu("jitter", 0.02, 0.25),
            memory=k.u("jitter_memory", 0.0, 0.8),
        )
        scatter = b.add(f"scatter_{i}", "product", [use, jitter], gain=1.0)
        hum = b.add(
            f"hum_{i}",
            "noise",
            scale=k.lu("hum", 0.003, 0.08),
            memory=k.u("hum_memory", 0.0, 0.8),
        )
        feed = b.add(
            f"feed_{i}",
            "sum",
            [use, scatter, "season", hum],
            weights=[1.0, 1.0, 1.0, 1.0],
            offset=k.u("base_load", 0.3, 1.5),
        )
        b.grid(feed, 150, 3000, chance=0.5)
        channels.append(feed)
    return b.model(choose(b, channels), channels)


SYSTEMS = {
    "caster_line": caster_line,
    "periodic_telemetry": periodic_telemetry,
    "control_rig": control_rig,
    "service_telemetry": service_telemetry,
    "oil_well": oil_well,
    "metering": metering,
    "microgrid": microgrid,
    "air_compressor": air_compressor,
    "drilling_rig": drilling_rig,
    "solar_site": solar_site,
    "tablet_press": tablet_press,
    "water_network": water_network,
    "building": building,
    "grid_area": grid_area,
    "transformer": transformer,
    "weather_station": weather_station,
    "service_counts": service_counts,
    "test_rig": test_rig,
}
# The benchmark datasets a system is the counterpart of: what its knobs are tuned against.
TARGETS = {
    "caster_line": ["caster"],
    "periodic_telemetry": ["ucr"],
    "control_rig": ["cats"],
    "service_telemetry": ["cloud"],
    "oil_well": ["3w"],
    "metering": ["electricity"],
    "microgrid": ["mds"],
    "air_compressor": ["metropt3", "Metro_PT3_(AirCompressor)"],
    "drilling_rig": ["neats"],
    "solar_site": ["solar"],
    "tablet_press": ["tablet_compression"],
    "water_network": ["BATADAL_dataset03"],
    "building": ["energydata_complete"],
    "grid_area": ["time_series_15min_singleindex", "time_series_30min_singleindex"],
    "transformer": ["ETTh1"],
    "weather_station": ["Kelmarsh_era5"],
    "service_counts": [
        "ride_sharing_hour",
        "Twitter_volume_AAPL",
        "Twitter_volume_GOOG",
        "elb_request_count_8c0756",
    ],
    "test_rig": ["anomaly-free"],
}
# Shares of the systems, in percent: about the share of the benchmark series
# (operational benchmarks, IND-Eval and public datasets, each group counting
# a third) that a system is the counterpart of.
SYSTEM_WEIGHTS = {
    "caster_line": 13.9,
    "periodic_telemetry": 11.0,
    "control_rig": 5.3,
    "service_telemetry": 3.2,
    "oil_well": 5.3,
    "metering": 6.0,
    "microgrid": 5.3,
    "air_compressor": 4.4,
    "drilling_rig": 5.7,
    "solar_site": 4.9,
    "tablet_press": 5.4,
    "water_network": 4.6,
    "building": 4.6,
    "grid_area": 9.5,
    "transformer": 2.6,
    "weather_station": 2.6,
    "service_counts": 3.6,
    "test_rig": 2.2,
}


def orbit_thermal(k):
    """A unit on an orbit: warm in the sun, a sharp dip in every eclipse.

    The eclipse is short against the time the unit takes to cool, so the dip
    is a notch and not a floor; the unit warms again fast at first and then
    slowly, as its shell and its mass follow at their own speeds.
    """
    b = Build(k)
    b.add(
        "clock",
        "clock",
        period=k.u("orbit", 96, 100),
        offset=float(b.rng.uniform(0, 1)),
    )
    eclipse = k.u("eclipse_share", 0.06, 0.25)
    b.add(
        "sunlit",
        "profile",
        ["clock"],
        positions=[0.0, eclipse],
        values=[0.0, 1.0],
        hold=True,
        smoothing=k.u("edge", 0.005, 0.06),
    )
    b.add(
        "size",
        "per_cycle",
        ["clock"],
        law="lognormal",
        spread=k.lu("size_spread", 0.003, 0.08),
        memory=k.u("size_memory", 0, 0.9),
    )
    b.add(
        "base",
        "noise",
        scale=k.lu("base_swing", 0.003, 0.1),
        memory=k.memory("base_memory", 0.002, 0.05),
    )
    channels = []
    for i in range(k.n("units", 1, 4)):
        heat = b.add(f"heat_{i}", "product", ["sunlit", "size"], gain=1.0)
        shell = b.add(
            f"shell_{i}",
            "response",
            [heat],
            tau_up=k.lu("warm_lag", 1.5, 10),
            tau_down=k.lu("cool_lag", 3, 40),
        )
        slow = k.lu("mass_lag", 12, 80)
        mass = b.add(f"mass_{i}", "response", [heat], tau_up=slow, tau_down=slow)
        share = k.u("shell_share", 0.5, 0.97)
        wobble = b.add(
            f"wobble_{i}",
            "noise",
            scale=k.lu("wobble", 0.001, 0.05),
            memory=k.u("wobble_memory", 0.0, 0.97),
        )
        reading = b.add(
            f"reading_{i}",
            "sum",
            [shell, mass, "base", wobble],
            weights=[share, 1.0 - share, 1.0, 1.0],
            offset=0.0,
        )
        b.grid(reading, 120, 600, chance=0.5)
        channels.append(reading)
    return b.model(choose(b, channels), channels)


def air_temperature(k):
    """Air temperature by the hour: warmed fast by the sun, cooling slowly all night."""
    b = Build(k)
    b.add("clock", "clock", period=24.0, offset=float(b.rng.uniform(0, 1)))
    b.add(
        "sun",
        "arc",
        ["clock"],
        day_fraction=k.u("day_fraction", 0.35, 0.65),
        power=k.u("arc_power", 0.6, 2.0),
        skew=k.u("arc_skew", -0.3, 0.3),
    )
    # How much a day warms follows the weather: clear days swing wide.
    b.add(
        "swing",
        "per_cycle",
        ["clock"],
        law="lognormal",
        spread=k.lu("swing_spread", 0.15, 0.7),
        memory=k.u("swing_memory", 0.0, 0.9),
    )
    b.add(
        "front",
        "noise",
        scale=1.0,
        memory=k.memory("front_memory", 0.003, 0.06),
    )
    channels = []
    for i in range(k.n("stations", 1, 4)):
        warm = b.add(f"warm_{i}", "product", ["sun", "swing"], gain=1.0)
        air = b.add(
            f"mass_{i}",
            "response",
            [warm],
            tau_up=k.lu("warm_lag", 0.6, 4),
            tau_down=k.lu("cool_lag", 2, 14),
        )
        gust = b.add(
            f"gust_{i}",
            "noise",
            scale=k.lu("gust", 0.004, 0.08),
            memory=k.u("gust_memory", 0.0, 0.9),
        )
        reading = b.add(
            f"air_{i}",
            "sum",
            [air, "front", gust],
            weights=[1.0, k.lu("front_weight", 0.03, 0.6), 1.0],
            offset=0.0,
        )
        b.grid(reading, 120, 400, chance=0.4)
        channels.append(reading)
    return b.model(choose(b, channels), channels)


SYSTEMS.update(
    orbit_thermal=orbit_thermal,
    air_temperature=air_temperature,
    site_demand=site_demand,
)
# A target can be narrowed to the recordings whose name contains a word: "ucr:MARS".
TARGETS.update(
    orbit_thermal=["ucr:MARS"],
    air_temperature=["ucr:AirTemperature"],
    site_demand=["ucr:PowerDemand"],
    grid_area=[
        "time_series_15min_singleindex",
        "time_series_30min_singleindex",
        "ucr:powerdemand",
    ],
)
TARGETS.pop("periodic_telemetry")
SYSTEM_WEIGHTS.update(
    periodic_telemetry=1.0,
    orbit_thermal=3.5,
    air_temperature=4.1,
    site_demand=2.5,
    grid_area=10.4,
)
# Tables of the main generator (annealing_generator.BROAD): broad where the
# systems above are narrow, so that the acceptance test has something to keep
# for the benchmark series that no system is the counterpart of.
SYSTEM_WEIGHTS["broad_process"] = 25.0
SYSTEMS["solar_fine"] = solar_fine
TARGETS["solar_fine"] = ["solar:solar-10T"]
SYSTEM_WEIGHTS["solar_fine"] = 2.9
SYSTEMS["solar_hourly"] = solar_hourly
TARGETS["solar_hourly"] = ["solar:solar-H"]
SYSTEM_WEIGHTS["solar_hourly"] = 2.0
for _table in (SYSTEMS, TARGETS, SYSTEM_WEIGHTS):
    _table.pop("solar_site", None)
# The mix fitted by the acceptance test's refine step replaces the shares above.
SYSTEM_WEIGHTS.update(
    {
        name: float(weight)
        for name, weight in SETTINGS.get("system_weights", {}).items()
        if name in SYSTEM_WEIGHTS
    }
)
