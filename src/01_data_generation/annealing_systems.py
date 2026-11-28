"""The kinds of system the annealing generator draws.

A system is a function (rng, rows) -> model: a list of nodes in causal order
(name, structural equation, parents, parameters), the node that is recorded
as the outcome, the nodes recorded as covariates, and how each recorded node
is stored. The structure of a system varies from draw to draw (how many
units, which optional influences, which channel is the target) and so do all
parameters. The equations are those of annealing_generator.py.

The systems and the ranges of their parameters are chosen so that the
recorded channels resemble the benchmark series. They are set from summary
statistics of those series (how coarse the readings are, how long the cycles,
how much noise), never from recorded values.
"""

import numpy as np


def lu(rng, low, high):
    """Log-uniform draw."""
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))


def chance(rng, probability):
    return bool(rng.random() < probability)


class Build:
    """Collects the nodes of one model in causal order."""

    def __init__(self, rng):
        self.rng, self.nodes, self.recording = rng, [], {}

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

    def store(
        self, name, *, levels=None, damping=None, deadband=None, hold=None, noise=None
    ):
        """How a recorded node is stored: resolution, response time and the like."""
        artifacts = self.recording.setdefault(name, [])
        if damping:
            artifacts.append({"kind": "damping", "tau": float(damping)})
        if noise:
            artifacts.append({"kind": "noise", "fraction": float(noise)})
        if deadband:
            artifacts.append({"kind": "deadband", "fraction": float(deadband)})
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

    def model(self, outcome, others, max_visible=5):
        """The model with `outcome` as the target and some other channels visible."""
        r = self.rng
        others = [name for name in others if name != outcome]
        count = int(min(len(others), r.integers(0, max_visible + 1)))
        visible = list(r.choice(others, size=count, replace=False)) if count else []
        recording = {
            name: spec
            for name, spec in self.recording.items()
            if name in [outcome, *visible]
        }
        return {
            "nodes": self.nodes,
            "outcome": outcome,
            "visible": [str(name) for name in visible],
            "recording": recording,
        }


def profile(rng, *, plateau=0.5, knots=(3, 8), smoothing=(0.01, 0.2), quiet=True):
    """Parameters of a day's shape: knots, slopes or plateaus."""
    count = int(rng.integers(knots[0], knots[1] + 1))
    values = rng.uniform(0.15, 1.0, count)
    if quiet:
        values[int(rng.integers(count))] = rng.uniform(0.0, 0.2)
    return {
        "positions": np.sort(rng.uniform(0, 1, count)).tolist(),
        "values": values.tolist(),
        "hold": chance(rng, plateau),
        "smoothing": float(rng.uniform(*smoothing)),
    }


def day_length(rng, weights):
    lengths = list(weights)
    chances = np.array([weights[k] for k in lengths], dtype=float)
    return float(rng.choice(lengths, p=chances / chances.sum()))


def metering(r, rows):
    """Electricity meters of customers on one grid: a shared calendar and weather."""
    b = Build(r)
    period = day_length(r, {96: 5, 24: 4, 48: 1, 7: 1, 144: 0.5})
    b.add("clock", "clock", period=period, offset=float(r.uniform(0, 1)))
    b.add("weather", "noise", scale=1.0, memory=float(1 - lu(r, 0.002, 0.05)))
    week = {"week": 7, "rest_days": int(r.integers(0, 3)), "shift": int(r.integers(7))}
    meters = []
    for k in range(int(r.integers(2, 6))):
        shape = b.add(f"habit_{k}", "profile", ["clock"], **profile(r, plateau=0.6))
        size = b.add(
            f"day_{k}",
            "per_cycle",
            ["clock"],
            law="lognormal",
            spread=lu(r, 0.03, 0.4),
            memory=float(r.uniform(0, 0.8)),
            rest_factor=float(r.uniform(0.2, 1.1)),
            **week,
        )
        active = b.add(f"use_{k}", "product", [shape, size], gain=1.0)
        jitter = b.add(
            f"jitter_{k}",
            "noise",
            scale=lu(r, 0.02, 0.6),
            memory=0.0 if chance(r, 0.5) else float(r.uniform(0.2, 0.9)),
            tail=0.0 if chance(r, 0.5) else float(r.uniform(2.5, 6)),
        )
        noisy = b.add(f"scatter_{k}", "product", [active, jitter], gain=1.0)
        parts, weights = (
            [active, noisy, "weather"],
            [1.0, 1.0, float(r.uniform(-0.15, 0.15))],
        )
        if chance(r, 0.3):
            parts.append(
                b.add(
                    f"burst_{k}",
                    "spikes",
                    rate=lu(r, 0.002, 0.05),
                    size=lu(r, 0.2, 1.5),
                    tail=float(r.uniform(1.5, 4)),
                )
            )
            weights.append(1.0)
        raw = b.add(
            f"demand_{k}",
            "sum",
            parts,
            weights=weights,
            offset=float(r.uniform(0.02, 0.6)),
        )
        meter = b.add(f"meter_{k}", "transform", [raw], kind="floor", threshold=0.0)
        b.store(meter, levels=lu(r, 15, 600) if chance(r, 0.85) else None)
        meters.append(meter)
    return b.model(str(r.choice(meters)), meters + ["weather"])


def solar_site(r, rows):
    """Panels under one sky: the sun's arc, clear and dull days, passing clouds."""
    b = Build(r)
    period = day_length(r, {24: 5, 144: 5, 96: 1, 48: 0.5, 288: 0.5})
    b.add("clock", "clock", period=period, offset=float(r.uniform(0, 1)))
    b.add(
        "sun",
        "arc",
        ["clock"],
        day_fraction=float(r.uniform(0.3, 0.6)),
        power=float(r.uniform(0.6, 1.6)),
        skew=float(r.uniform(-0.15, 0.15)),
    )
    b.add(
        "sky",
        "per_cycle",
        ["clock"],
        law="beta",
        a=float(r.uniform(1.5, 10)),
        b=float(r.uniform(0.3, 2.0)),
    )
    b.add(
        "cloud",
        "noise",
        scale=float(r.uniform(0.5, 3)),
        memory=float(1 - lu(r, 0.01, 0.4)),
    )
    depth = float(r.uniform(0.0, 0.5))  # Half of what the thickest cloud takes away.
    b.add("shade", "transform", ["cloud"], kind="tanh", gain=depth, width=1.0)
    b.add("open", "sum", ["shade"], weights=[-1.0], offset=1.0 - depth)
    b.add("light", "product", ["sun", "sky", "open"], gain=1.0)
    panels = []
    for k in range(int(r.integers(1, 6))):
        raw = b.add(f"yield_{k}", "product", ["light"], gain=lu(r, 0.5, 2.0))
        if chance(r, 0.25):
            raw = b.add(
                f"limit_{k}",
                "transform",
                [raw],
                kind="clip",
                low=0.0,
                high=float(r.uniform(0.6, 1.5)),
            )
        panel = b.add(
            f"panel_{k}",
            "transform",
            [raw],
            kind="floor",
            threshold=float(r.uniform(0, 0.03)),
        )
        b.store(panel, levels=lu(r, 30, 800))
        panels.append(panel)
    return b.model(str(r.choice(panels)), panels + ["light"])


def tablet_press(r, rows):
    """A tablet press: forces per tablet around a setting, coarse readings."""
    b = Build(r)
    moves = chance(r, 0.4)
    b.add(
        "setting",
        "steps",
        dwell=lu(r, 80, 1500) if moves else 1e6,
        dwell_spread=0.6,
        mode="walk",
        size=lu(r, 0.3, 3),
        size_spread=0.5,
    )
    b.add(
        "powder", "noise", scale=lu(r, 0.05, 1.0), memory=float(1 - lu(r, 0.003, 0.2))
    )
    channels = []
    for k in range(int(r.integers(2, 6))):
        scatter = b.add(
            f"scatter_{k}",
            "noise",
            scale=1.0,
            memory=0.0 if chance(r, 0.7) else float(r.uniform(0.1, 0.7)),
            tail=0.0 if chance(r, 0.6) else float(r.uniform(3, 8)),
        )
        force = b.add(
            f"force_{k}",
            "sum",
            ["setting", "powder", scatter],
            weights=[float(r.uniform(0.3, 1.5)), float(r.uniform(0.2, 1.2)), 1.0],
            offset=0.0,
        )
        b.store(force, levels=lu(r, 6, 60) if chance(r, 0.9) else None)
        channels.append(force)
    return b.model(str(r.choice(channels)), channels + ["setting"])


def caster_line(r, rows):
    """A casting line: settings that move in steps and ramps, sensors that follow."""
    b = Build(r)
    b.add(
        "setting",
        "steps",
        dwell=lu(r, 15, 400),
        dwell_spread=lu(r, 0.2, 1.0),
        mode=str(r.choice(["walk", "counter", "recipe"], p=[0.45, 0.35, 0.2])),
        levels=r.uniform(-2, 2, int(r.integers(2, 6))).tolist(),
        size=1.0,
        size_spread=lu(r, 0.1, 1.0),
        ramp=0.0 if chance(r, 0.4) else float(r.uniform(0.1, 0.9)),
    )
    b.add(
        "drift", "noise", scale=lu(r, 0.05, 1.5), memory=float(1 - lu(r, 0.002, 0.05))
    )
    channels = []
    for k in range(int(r.integers(2, 7))):
        tau = lu(r, 1, 40)
        follow = b.add(
            f"follow_{k}",
            "response",
            ["setting"],
            tau_up=tau,
            tau_down=tau * lu(r, 0.5, 2),
        )
        noise = b.add(
            f"noise_{k}",
            "noise",
            scale=lu(r, 0.005, 0.6),
            memory=0.0 if chance(r, 0.4) else float(1 - lu(r, 0.02, 0.6)),
            busy=0.0 if chance(r, 0.6) else float(r.uniform(0.4, 1.2)),
            busy_tau=lu(r, 10, 200),
        )
        sensor = b.add(
            f"sensor_{k}",
            "sum",
            [follow, "drift", noise],
            weights=[
                float(r.choice([-1, 1]) * lu(r, 0.3, 2)),
                float(r.uniform(0, 1)),
                1.0,
            ],
            offset=0.0,
        )
        b.store(sensor, levels=lu(r, 30, 3000) if chance(r, 0.8) else None)
        channels.append(sensor)
    return b.model(str(r.choice(channels)), channels + ["setting"])


SYSTEMS = {
    "metering": metering,
    "solar_site": solar_site,
    "tablet_press": tablet_press,
    "caster_line": caster_line,
}


def noise_node(b, name, scale, *, white=0.4, slow=(0.02, 0.6), tail=0.0, busy=0.0):
    """A disturbance node with drawn memory."""
    r = b.rng
    return b.add(
        name,
        "noise",
        scale=scale,
        memory=0.0 if chance(r, white) else float(1 - lu(r, *slow)),
        tail=tail,
        busy=busy,
        busy_tau=lu(r, 10, 200),
    )


def microgrid(r, rows):
    """A small grid: battery, generator and solar inverter power in whole units."""
    b = Build(r)
    b.add(
        "dispatch",
        "steps",
        dwell=lu(r, 20, 600),
        dwell_spread=lu(r, 0.3, 1.0),
        mode="walk",
        size=lu(r, 0.5, 3),
        size_spread=lu(r, 0.2, 0.9),
    )
    b.add("load", "noise", scale=lu(r, 0.3, 2.0), memory=float(1 - lu(r, 0.002, 0.1)))
    channels = []
    for k in range(int(r.integers(2, 6))):
        ripple = noise_node(b, f"ripple_{k}", lu(r, 0.1, 1.5), white=0.6)
        power = b.add(
            f"power_{k}",
            "sum",
            ["dispatch", "load", ripple],
            weights=[float(r.uniform(0, 1.5)), float(r.uniform(0, 1.5)), 1.0],
            offset=0.0,
        )
        b.store(power, levels=lu(r, 3, 40))
        channels.append(power)
    return b.model(str(r.choice(channels)), channels + ["dispatch"])


def oil_well(r, rows):
    """A producing well: slow pressures and temperatures, valves that step."""
    b = Build(r)
    b.add("reservoir", "noise", scale=1.0, memory=float(1 - lu(r, 0.0003, 0.01)))
    b.add(
        "valve",
        "steps",
        dwell=lu(r, 100, 2000),
        dwell_spread=0.7,
        mode="recipe",
        levels=r.uniform(-1, 1, int(r.integers(2, 4))).tolist(),
        size=1.0,
        size_spread=0.3,
    )
    channels = []
    for k in range(int(r.integers(2, 7))):
        tau = lu(r, 20, 600)
        opened = b.add(f"flow_{k}", "response", ["valve"], tau_up=tau, tau_down=tau)
        smooth = b.add(
            f"body_{k}",
            "response",
            ["reservoir"],
            tau_up=lu(r, 5, 200),
            tau_down=lu(r, 5, 200),
        )
        raw = b.add(
            f"state_{k}",
            "sum",
            [smooth, opened],
            weights=[1.0, float(r.uniform(-2, 2)) if chance(r, 0.5) else 0.0],
            offset=0.0,
        )
        if chance(r, 0.45):
            raw = b.add(
                f"logged_{k}", "sample", [raw], every=int(lu(r, 8, 200)), join="line"
            )
        if chance(r, 0.3):
            raw = b.add(
                f"noisy_{k}",
                "sum",
                [raw, noise_node(b, f"hiss_{k}", lu(r, 0.0005, 0.02))],
                weights=[1.0, 1.0],
                offset=0.0,
            )
        channel = b.add(f"gauge_{k}", "sum", [raw], weights=[1.0], offset=0.0)
        b.store(channel, levels=lu(r, 200, 20000) if chance(r, 0.6) else None)
        channels.append(channel)
    if chance(r, 0.5):
        channels.append("valve")
    return b.model(str(r.choice(channels)), channels)


def drilling_rig(r, rows):
    """A drilling rig: work that stops for connections, noisy downhole channels."""
    b = Build(r)
    b.add(
        "working", "state", on=lu(r, 30, 600), off=lu(r, 3, 80), jitter=lu(r, 0.2, 0.9)
    )
    b.add("depth", "noise", scale=1.0, memory=float(1 - lu(r, 0.001, 0.03)))
    channels = []
    for k in range(int(r.integers(2, 7))):
        tau = lu(r, 0.5, 15)
        engaged = b.add(
            f"engaged_{k}",
            "response",
            ["working"],
            tau_up=tau,
            tau_down=tau * lu(r, 0.3, 3),
        )
        texture = noise_node(
            b,
            f"texture_{k}",
            lu(r, 0.05, 1.0),
            white=0.4,
            tail=0.0 if chance(r, 0.5) else float(r.uniform(2.5, 6)),
            busy=0.0 if chance(r, 0.5) else float(r.uniform(0.4, 1.3)),
        )
        level = b.add(
            f"level_{k}",
            "sum",
            ["depth", texture],
            weights=[float(r.uniform(0, 1.5)), 1.0],
            offset=float(r.uniform(1, 6)),
        )
        coupled = chance(r, 0.6)
        raw = b.add(
            f"signal_{k}", "product", [level, engaged] if coupled else [level], gain=1.0
        )
        b.store(raw, levels=lu(r, 40, 5000) if chance(r, 0.6) else None)
        channels.append(raw)
    return b.model(str(r.choice(channels)), channels + ["working"])


def air_compressor(r, rows):
    """A compressor that fills a reservoir: pressure in a band, motor on and off."""
    b = Build(r)
    b.add(
        "demand",
        "noise",
        scale=float(r.uniform(0.05, 0.4)),
        memory=float(1 - lu(r, 0.005, 0.1)),
    )
    b.add("draw", "sum", ["demand"], weights=[1.0], offset=1.0)
    on, off = lu(r, 4, 120), lu(r, 8, 400)
    b.add(
        "reservoir",
        "relay",
        ["draw"],
        fill=1 / on + 1 / off,
        drain=1 / off,
        leak=chance(r, 0.5),
        band_jitter=float(r.uniform(0, 0.06)),
    )
    channels = ["reservoir"]
    b.store("reservoir", levels=lu(r, 40, 2000))
    for k in range(int(r.integers(1, 5))):
        kind = str(r.choice(["current", "pressure", "temperature"]))
        if kind == "current":
            ripple = noise_node(b, f"ripple_{k}", lu(r, 0.003, 0.08), white=0.7)
            drive = b.add(
                f"drive_{k}",
                "response",
                ["reservoir.status"],
                tau_up=lu(r, 0.3, 3),
                tau_down=lu(r, 0.3, 3),
            )
            raw = b.add(
                f"amps_{k}",
                "sum",
                [drive, ripple],
                weights=[1.0, 1.0],
                offset=float(r.uniform(0, 0.3)),
            )
        elif kind == "pressure":
            follow = b.add(
                f"line_{k}",
                "response",
                ["reservoir.status"],
                tau_up=lu(r, 0.5, 20),
                tau_down=lu(r, 0.5, 60),
            )
            raw = b.add(
                f"bar_{k}",
                "sum",
                [follow, "reservoir"],
                weights=[1.0, float(r.uniform(0, 0.5))],
                offset=0.0,
            )
        else:
            raw = b.add(
                f"heat_{k}",
                "response",
                ["reservoir.status"],
                tau_up=lu(r, 20, 400),
                tau_down=lu(r, 20, 400),
            )
        b.store(raw, levels=lu(r, 40, 2000))
        channels.append(raw)
    return b.model(str(r.choice(channels)), channels)


def periodic_telemetry(r, rows):
    """A unit with a steady rhythm: a waveform whose size and base level wander."""
    b = Build(r)
    period = lu(r, 8, 140)
    b.add("clock", "clock", period=period, offset=float(r.uniform(0, 1)))
    b.add(
        "size",
        "per_cycle",
        ["clock"],
        law="lognormal",
        spread=lu(r, 0.02, 0.4),
        memory=float(r.uniform(0, 0.95)),
    )
    b.add("base", "noise", scale=lu(r, 0.02, 0.8), memory=float(1 - lu(r, 0.002, 0.05)))
    channels = []
    for k in range(int(r.integers(1, 4))):
        shape = b.add(
            f"wave_{k}",
            "profile",
            ["clock"],
            **profile(
                r, plateau=0.25, knots=(2, 7), smoothing=(0.02, 0.3), quiet=False
            ),
        )
        beat = b.add(
            f"beat_{k}", "product", [shape, "size"], gain=float(r.choice([-1, 1]))
        )
        hiss = noise_node(b, f"hiss_{k}", lu(r, 0.005, 0.25), white=0.5)
        raw = b.add(
            f"pickup_{k}",
            "sum",
            [beat, "base", hiss],
            weights=[1.0, 1.0, 1.0],
            offset=0.0,
        )
        b.store(
            raw,
            levels=lu(r, 100, 5000) if chance(r, 0.6) else None,
            damping=lu(r, 0.5, 3) if chance(r, 0.4) else None,
        )
        channels.append(raw)
    return b.model(str(r.choice(channels)), channels)


def control_rig(r, rows):
    """A simulated control rig: smooth controlled variables, commands, rare upsets."""
    b = Build(r)
    b.add(
        "command",
        "steps",
        dwell=lu(r, 60, 1500),
        dwell_spread=0.8,
        mode="walk",
        size=lu(r, 0.3, 2),
        size_spread=0.6,
        ramp=float(r.uniform(0, 1)) if chance(r, 0.6) else 0.0,
    )
    b.add("upset", "noise", scale=1.0, memory=float(1 - lu(r, 0.003, 0.05)))
    channels = []
    for k in range(int(r.integers(2, 7))):
        tau = lu(r, 2, 80)
        follow = b.add(f"follow_{k}", "response", ["command"], tau_up=tau, tau_down=tau)
        slow = b.add(
            f"slow_{k}",
            "response",
            ["upset"],
            tau_up=lu(r, 1, 30),
            tau_down=lu(r, 1, 30),
        )
        parts, weights = [follow, slow], [float(r.uniform(0, 1.5)), 1.0]
        if chance(r, 0.25):
            parts.append(
                b.add(
                    f"kick_{k}",
                    "spikes",
                    rate=lu(r, 0.002, 0.08),
                    size=lu(r, 0.3, 3),
                    tail=float(r.uniform(1.5, 4)),
                    both=chance(r, 0.3),
                    decay=0.0 if chance(r, 0.6) else lu(r, 1, 10),
                )
            )
            weights.append(1.0)
        if chance(r, 0.5):
            parts.append(noise_node(b, f"hiss_{k}", lu(r, 0.002, 0.1)))
            weights.append(1.0)
        channel = b.add(f"reading_{k}", "sum", parts, weights=weights, offset=0.0)
        channels.append(channel)
    return b.model(str(r.choice(channels)), channels + ["command"])


def service_telemetry(r, rows):
    """A software service: a load that shifts with releases, noise that follows it."""
    b = Build(r)
    b.add(
        "release",
        "steps",
        dwell=lu(r, 80, 2000),
        dwell_spread=0.9,
        mode="walk",
        size=lu(r, 0.5, 4),
        size_spread=0.7,
    )
    b.add("traffic", "noise", scale=1.0, memory=float(1 - lu(r, 0.002, 0.1)))
    channels = []
    for k in range(int(r.integers(1, 5))):
        hiss = noise_node(
            b,
            f"hiss_{k}",
            lu(r, 0.02, 0.8),
            white=0.5,
            busy=0.0 if chance(r, 0.5) else float(r.uniform(0.4, 1.2)),
        )
        parts, weights = (
            ["release", "traffic", hiss],
            [float(r.uniform(0, 1.5)), float(r.uniform(0, 1.5)), 1.0],
        )
        if chance(r, 0.3):
            parts.append(
                b.add(
                    f"burst_{k}",
                    "spikes",
                    rate=lu(r, 0.002, 0.03),
                    size=lu(r, 1, 8),
                    tail=float(r.uniform(1.5, 4)),
                    decay=0.0 if chance(r, 0.5) else lu(r, 1, 20),
                )
            )
            weights.append(1.0)
        channel = b.add(f"metric_{k}", "sum", parts, weights=weights, offset=0.0)
        channels.append(channel)
    return b.model(str(r.choice(channels)), channels)


def grid_area(r, rows):
    """A bidding area: load with a daily and weekly rhythm, solar, wind, price."""
    b = Build(r)
    period = day_length(r, {96: 5, 48: 4, 24: 2})
    b.add("clock", "clock", period=period, offset=float(r.uniform(0, 1)))
    b.add(
        "habit",
        "profile",
        ["clock"],
        **profile(r, plateau=0.1, knots=(3, 6), smoothing=(0.1, 0.3)),
    )
    b.add(
        "day",
        "per_cycle",
        ["clock"],
        law="lognormal",
        spread=lu(r, 0.02, 0.15),
        memory=float(r.uniform(0.3, 0.9)),
        week=7,
        rest_days=int(r.integers(0, 3)),
        rest_factor=float(r.uniform(0.6, 0.95)),
        shift=int(r.integers(7)),
    )
    b.add(
        "season", "noise", scale=lu(r, 0.03, 0.3), memory=float(1 - lu(r, 0.001, 0.01))
    )
    b.add(
        "sun",
        "arc",
        ["clock"],
        day_fraction=float(r.uniform(0.3, 0.65)),
        power=float(r.uniform(0.8, 2.0)),
        skew=float(r.uniform(-0.1, 0.1)),
    )
    b.add(
        "sky",
        "per_cycle",
        ["clock"],
        law="beta",
        a=float(r.uniform(1.5, 8)),
        b=float(r.uniform(0.5, 3)),
    )
    b.add(
        "gusts",
        "noise",
        scale=float(r.uniform(0.5, 1.2)),
        memory=float(1 - lu(r, 0.003, 0.03)),
    )
    b.add("wind", "transform", ["gusts"], kind="exp")
    channels = []
    for k in range(int(r.integers(1, 4))):
        scatter = b.add(
            f"scatter_{k}",
            "noise",
            scale=lu(r, 0.003, 0.04),
            memory=float(1 - lu(r, 0.02, 0.5)),
        )
        demand = b.add(f"use_{k}", "product", ["habit", "day"], gain=1.0)
        load = b.add(
            f"load_{k}",
            "sum",
            [demand, "season", scatter],
            weights=[1.0, 1.0, 1.0],
            offset=float(r.uniform(0.5, 2)),
        )
        b.store(load, levels=lu(r, 500, 20000) if chance(r, 0.5) else None)
        channels.append(load)
    for k in range(int(r.integers(0, 3))):
        solar = b.add(f"solar_{k}", "product", ["sun", "sky"], gain=lu(r, 0.5, 2))
        b.store(solar, levels=lu(r, 200, 5000) if chance(r, 0.6) else None)
        channels.append(solar)
    for k in range(int(r.integers(0, 3))):
        turbine = b.add(
            f"wind_{k}", "response", ["wind"], tau_up=lu(r, 1, 8), tau_down=lu(r, 1, 8)
        )
        b.store(turbine, levels=lu(r, 500, 20000) if chance(r, 0.5) else None)
        channels.append(turbine)
    if chance(r, 0.5):
        jumpy = b.add(
            "bids",
            "noise",
            scale=lu(r, 0.05, 0.4),
            memory=float(1 - lu(r, 0.05, 0.6)),
            tail=float(r.uniform(2.5, 6)),
        )
        price = b.add(
            "price",
            "sum",
            [channels[0], "wind", jumpy],
            weights=[1.0, float(-r.uniform(0, 0.5)), 1.0],
            offset=0.0,
        )
        channels.append(price)
    return b.model(str(r.choice(channels)), channels)


def building(r, rows):
    """A building: room temperatures and humidity that follow the day, appliances."""
    b = Build(r)
    period = day_length(r, {144: 6, 24: 3, 96: 1})
    b.add("clock", "clock", period=period, offset=float(r.uniform(0, 1)))
    b.add(
        "outside",
        "profile",
        ["clock"],
        **profile(r, plateau=0.0, knots=(2, 4), smoothing=(0.2, 0.4)),
    )
    b.add("front", "noise", scale=lu(r, 0.3, 2), memory=float(1 - lu(r, 0.001, 0.02)))
    b.add(
        "heating",
        "state",
        on=lu(r, 10, 200),
        off=lu(r, 10, 300),
        jitter=lu(r, 0.2, 0.8),
    )
    channels = []
    for k in range(int(r.integers(2, 7))):
        mix = b.add(
            f"mix_{k}",
            "sum",
            ["outside", "front", "heating"],
            weights=[
                float(r.uniform(0, 2)),
                1.0,
                float(r.uniform(0, 1.5)) if chance(r, 0.5) else 0.0,
            ],
            offset=0.0,
        )
        room = b.add(
            f"room_{k}", "response", [mix], tau_up=lu(r, 3, 120), tau_down=lu(r, 3, 120)
        )
        b.store(room, levels=lu(r, 30, 1500))
        channels.append(room)
    if chance(r, 0.6):
        rate = b.add(
            "activity",
            "sum",
            ["outside"],
            weights=[float(r.uniform(0.5, 3))],
            offset=float(r.uniform(0.1, 1)),
        )
        plugs = b.add(
            "appliances",
            "spikes",
            [rate],
            rate=lu(r, 0.02, 0.2),
            size=lu(r, 0.5, 3),
            tail=float(r.uniform(1.2, 3)),
            decay=lu(r, 0.5, 6),
        )
        b.store(plugs, levels=lu(r, 10, 80))
        channels.append(plugs)
    return b.model(str(r.choice(channels)), channels)


def water_network(r, rows):
    """A water network: tanks filled by pumps that switch, demand that follows the day."""
    b = Build(r)
    period = day_length(r, {24: 8, 96: 1, 48: 1})
    b.add("clock", "clock", period=period, offset=float(r.uniform(0, 1)))
    b.add(
        "habit",
        "profile",
        ["clock"],
        **profile(r, plateau=0.2, knots=(3, 7), smoothing=(0.05, 0.25)),
    )
    b.add("scatter", "noise", scale=lu(r, 0.02, 0.25), memory=float(r.uniform(0, 0.8)))
    b.add(
        "demand",
        "sum",
        ["habit", "scatter"],
        weights=[float(r.uniform(0.5, 1.5)), 1.0],
        offset=float(r.uniform(0.3, 1.0)),
    )
    channels = ["demand"]
    for k in range(int(r.integers(1, 5))):
        on, off = lu(r, 2, 30), lu(r, 2, 40)
        tank = b.add(
            f"tank_{k}",
            "relay",
            ["demand"],
            fill=1 / on + 1 / off,
            drain=1 / off,
            leak=False,
            band_jitter=float(r.uniform(0, 0.1)),
        )
        ripple = noise_node(b, f"ripple_{k}", lu(r, 0.005, 0.1), white=0.6)
        head = b.add(
            f"head_{k}",
            "sum",
            [ripple, tank],
            weights=[1.0, float(-r.uniform(0, 0.3))],
            offset=1.0,
        )
        pump = b.add(
            f"pump_{k}", "product", [f"{tank}.status", head], gain=lu(r, 0.5, 3)
        )
        pressure = b.add(
            f"pressure_{k}",
            "sum",
            [tank, f"{tank}.status", ripple],
            weights=[float(r.uniform(0.3, 1.5)), float(r.uniform(0, 1)), 1.0],
            offset=0.0,
        )
        channels += [tank, pump, pressure]
    return b.model(str(r.choice(channels)), channels)


def weather_station(r, rows):
    """Weather over a site: slow fronts, a daily swing, wind that gusts."""
    b = Build(r)
    period = day_length(r, {24: 4, 144: 3, 48: 1})
    b.add("clock", "clock", period=period, offset=float(r.uniform(0, 1)))
    b.add(
        "day",
        "profile",
        ["clock"],
        **profile(r, plateau=0.0, knots=(2, 3), smoothing=(0.25, 0.45), quiet=False),
    )
    b.add("front", "noise", scale=1.0, memory=float(1 - lu(r, 0.001, 0.02)))
    channels = []
    for k in range(int(r.integers(2, 7))):
        local = b.add(
            f"local_{k}",
            "noise",
            scale=lu(r, 0.1, 1.0),
            memory=float(1 - lu(r, 0.005, 0.1)),
        )
        mix = b.add(
            f"mix_{k}",
            "sum",
            ["front", local, "day"],
            weights=[
                float(r.uniform(-1.5, 1.5)),
                1.0,
                float(r.uniform(0, 1.5)) if chance(r, 0.5) else 0.0,
            ],
            offset=0.0,
        )
        smooth = b.add(
            f"air_{k}", "response", [mix], tau_up=lu(r, 1, 12), tau_down=lu(r, 1, 12)
        )
        if chance(r, 0.3):
            smooth = b.add(f"speed_{k}", "transform", [smooth], kind="exp")
        b.store(smooth, levels=lu(r, 300, 20000) if chance(r, 0.4) else None)
        channels.append(smooth)
    return b.model(str(r.choice(channels)), channels)


def service_counts(r, rows):
    """Requests, rides, messages per interval: a daily rhythm, weather, bursts."""
    b = Build(r)
    period = day_length(r, {24: 6, 288: 2, 96: 1, 7: 1})
    b.add("clock", "clock", period=period, offset=float(r.uniform(0, 1)))
    b.add(
        "habit",
        "profile",
        ["clock"],
        **profile(r, plateau=0.2, knots=(3, 8), smoothing=(0.02, 0.2)),
    )
    b.add(
        "day",
        "per_cycle",
        ["clock"],
        law="lognormal",
        spread=lu(r, 0.05, 0.5),
        memory=float(r.uniform(0, 0.8)),
        week=7,
        rest_days=int(r.integers(0, 3)),
        rest_factor=float(r.uniform(0.3, 1.2)),
        shift=int(r.integers(7)),
    )
    b.add("mood", "noise", scale=lu(r, 0.1, 0.8), memory=float(1 - lu(r, 0.005, 0.2)))
    b.add("lift", "transform", ["mood"], kind="exp")
    channels = []
    for k in range(int(r.integers(1, 4))):
        depth = float(r.uniform(0.3, 1.0))
        base = b.add(f"base_{k}", "sum", ["habit"], weights=[depth], offset=1 - depth)
        parts = [base, "day", "lift"]
        if chance(r, 0.35):
            surge = b.add(
                f"surge_{k}",
                "spikes",
                rate=lu(r, 0.002, 0.03),
                size=lu(r, 2, 20),
                tail=float(r.uniform(1.3, 3)),
                decay=0.0 if chance(r, 0.5) else lu(r, 1, 10),
            )
            parts.append(b.add(f"boost_{k}", "sum", [surge], weights=[1.0], offset=1.0))
        rate = b.add(f"rate_{k}", "product", parts, gain=lu(r, 0.3, 300))
        count = b.add(
            f"count_{k}",
            "counts",
            [rate],
            clumping=0.0 if chance(r, 0.5) else lu(r, 0.5, 20),
            idle=0.0,
        )
        channels.append(count)
    if chance(r, 0.5):
        b.store("mood", levels=lu(r, 20, 100))
        channels.append("mood")
    return b.model(str(r.choice(channels)), channels)


def test_rig(r, rows):
    """A pump test rig: vibration, current, pressure and temperature at steady running."""
    b = Build(r)
    b.add("condition", "noise", scale=1.0, memory=float(1 - lu(r, 0.002, 0.05)))
    channels = []
    for k in range(int(r.integers(3, 8))):
        hiss = noise_node(
            b,
            f"hiss_{k}",
            1.0,
            white=0.5,
            slow=(0.05, 0.8),
            tail=0.0 if chance(r, 0.6) else float(r.uniform(3, 8)),
        )
        channel = b.add(
            f"sensor_{k}",
            "sum",
            ["condition", hiss],
            weights=[float(r.uniform(0, 1.5)), 1.0],
            offset=0.0,
        )
        b.store(channel, levels=lu(r, 10, 3000) if chance(r, 0.6) else None)
        channels.append(channel)
    return b.model(str(r.choice(channels)), channels)


def transformer(r, rows):
    """A transformer: loads of its feeders by the hour, oil temperature that follows."""
    b = Build(r)
    period = day_length(r, {24: 8, 96: 2})
    b.add("clock", "clock", period=period, offset=float(r.uniform(0, 1)))
    b.add(
        "season", "noise", scale=lu(r, 0.2, 1.0), memory=float(1 - lu(r, 0.002, 0.02))
    )
    feeders = []
    for k in range(int(r.integers(2, 6))):
        shape = b.add(f"habit_{k}", "profile", ["clock"], **profile(r, plateau=0.3))
        day = b.add(
            f"day_{k}",
            "per_cycle",
            ["clock"],
            law="lognormal",
            spread=lu(r, 0.05, 0.5),
            memory=float(r.uniform(0, 0.7)),
        )
        jitter = noise_node(
            b,
            f"jitter_{k}",
            lu(r, 0.1, 0.8),
            white=0.6,
            tail=0.0 if chance(r, 0.5) else float(r.uniform(2.5, 6)),
        )
        use = b.add(f"use_{k}", "product", [shape, day], gain=1.0)
        feeder = b.add(
            f"feeder_{k}",
            "sum",
            [use, jitter, "season"],
            weights=[float(r.uniform(0.3, 2)), 1.0, float(r.uniform(0, 1))],
            offset=0.0,
        )
        b.store(feeder, levels=lu(r, 40, 600))
        feeders.append(feeder)
    total = b.add("total", "sum", feeders, weights=[1.0] * len(feeders), offset=0.0)
    oil = b.add("oil", "response", [total], tau_up=lu(r, 3, 60), tau_down=lu(r, 3, 60))
    hiss = noise_node(b, "oil_hiss", lu(r, 0.02, 0.3), white=0.5)
    warm = b.add(
        "oil_temperature",
        "sum",
        [oil, hiss, "season"],
        weights=[float(r.uniform(0.2, 1)), 1.0, 1.0],
        offset=0.0,
    )
    b.store(warm, levels=lu(r, 100, 800))
    return b.model(str(r.choice(feeders + [warm])), feeders + [warm])


SYSTEMS.update(
    microgrid=microgrid,
    oil_well=oil_well,
    drilling_rig=drilling_rig,
    air_compressor=air_compressor,
    periodic_telemetry=periodic_telemetry,
    control_rig=control_rig,
    service_telemetry=service_telemetry,
    grid_area=grid_area,
    building=building,
    water_network=water_network,
    weather_station=weather_station,
    service_counts=service_counts,
    test_rig=test_rig,
    transformer=transformer,
)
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
