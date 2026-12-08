"""Scores of the NASA benchmark: nMASE and nCRPS, per dataset and overall.

Per case (one forecast of 112 points):

- MASE: the mean absolute error of the point forecast (the 50% quantile),
  divided by the mean absolute step of the context. 1 means the forecast is
  as far off, on average, as the series moves from one point to the next.
- CRPS: the quality of the quantiles. The continuous ranked probability score
  is approximated, as GIFT-Eval and fev-bench do, by the quantile (pinball)
  loss averaged over the levels 0.1 to 0.9, times two. It rewards quantiles
  that are both narrow and right: too wide and too narrow bands both cost. It
  is divided by the same step size as the MASE (the "scaled quantile loss"),
  so that sensors with large and small numbers count alike; for a forecast
  without spread it equals the MASE.

Per dataset the scores of its cases are averaged. nMASE and nCRPS are that
average divided by the naive forecast's on the same cases: below 1 is better
than repeating the last value. The overall score is the geometric mean of the
datasets' nMASE and nCRPS, so every dataset counts the same, however many
cases it has. This is how GIFT-Eval ranks models (there against the seasonal
naive forecast; these datasets name no season).

Also kept: the weighted quantile loss (quantile loss summed over a dataset's
cases, divided by the summed absolute values; GIFT-Eval's own CRPS figure),
how often the truth falls between the 10% and 90% quantile (80% if the
quantiles are honest), and the spread of the per-case scores.
"""

import numpy as np
import pandas as pd

LEVELS = np.round(np.arange(1, 10) / 10, 1)
MEDIAN = 4
REFERENCE = "naive"
NAMES = {
    "basin": "Basin",
    "naive": "Naive (last value)",
    "holtwinters": "Holt-Winters",
    "autotheta": "AutoTheta",
    "autoarima": "AutoARIMA",
    "chronos2": "Chronos-2",
    "chronos3": "Chronos-3 small",
    "timestral": "Timestral",
    "timeh2o": "TimeH2O",
}
# The spread of the per-case scores: an easy, the middle and a difficult case.
QUANTILES = {"p10": 0.1, "median": 0.5, "p90": 0.9}


def score_case(values, context_length, quantiles):
    """The scores of one forecast; `quantiles` is [9 levels, horizon]."""
    values = np.asarray(values, dtype=float)
    context, target = values[:context_length], values[context_length:]
    quantiles = np.asarray(quantiles, dtype=float)
    scale = float(np.abs(np.diff(context)).mean())
    error = target - quantiles
    pinball = np.maximum(LEVELS[:, None] * error, (LEVELS[:, None] - 1) * error)
    # Twice the pinball loss, averaged over the levels: per step, in data units.
    loss = 2 * pinball.mean(axis=0)
    absolute = np.abs(error[MEDIAN])
    return {
        "mase": float(absolute.mean() / scale) if scale > 0 else np.nan,
        "crps": float(loss.mean() / scale) if scale > 0 else np.nan,
        "absolute_error": float(absolute.sum()),
        "quantile_loss": float(loss.sum()),
        "absolute_target": float(np.abs(target).sum()),
        "coverage_80": float(
            ((target >= quantiles[0]) & (target <= quantiles[-1])).mean()
        ),
    }


def score_model(cases, quantiles, seconds):
    """Per-case scores of one model; `quantiles` is [cases, 9, horizon]."""
    rows = [
        score_case(values, length, quantiles[i])
        for i, (values, length) in enumerate(
            zip(cases["values"], cases["context_length"])
        )
    ]
    frame = pd.DataFrame(rows)
    frame.insert(0, "case", cases["case"].to_numpy())
    frame["seconds"] = np.asarray(seconds, dtype=float)
    return frame


def geometric_mean(values):
    values = [v for v in values if v is not None and np.isfinite(v) and v > 0]
    return float(np.exp(np.mean(np.log(values)))) if values else None


def _or_worst(value):
    """A score for picking the best: a missing one loses."""
    return np.inf if value is None or not np.isfinite(value) else value


def _ratio(value, reference):
    if value is None or reference is None or not reference > 0:
        return None
    return float(value / reference)


def group_scores(frame, reference=None):
    """A model's scores over a group of cases (rows of `score_model`)."""
    valid = frame[np.isfinite(frame.mase)]
    weight = valid.absolute_target.sum()
    row = {
        "cases": int(len(valid)),
        "mase": float(valid.mase.mean()) if len(valid) else None,
        "crps": float(valid.crps.mean()) if len(valid) else None,
        "wql": float(valid.quantile_loss.sum() / weight) if weight > 0 else None,
        "coverage_80": float(valid.coverage_80.mean()) if len(valid) else None,
        **{
            f"mase_{name}": float(valid.mase.quantile(level)) if len(valid) else None
            for name, level in QUANTILES.items()
        },
        "latency_median_ms": float(1000 * valid.seconds.median())
        if len(valid)
        else None,
    }
    if reference is not None:
        base = reference.set_index("case").loc[valid.case]
        row["nmase"] = _ratio(row["mase"], base.mase.mean())
        row["ncrps"] = _ratio(row["crps"], base.crps.mean())
        row["nwql"] = _ratio(valid.quantile_loss.sum(), base.quantile_loss.sum())
        row["better_than_naive"] = (
            float((valid.mase.to_numpy() < base.mase.to_numpy()).mean())
            if len(valid)
            else None
        )
    return row


def latency(frame, cases):
    """How long single forecasts took, overall and by context length."""
    times = 1000 * frame.seconds.to_numpy()
    lengths = cases.set_index("case").loc[frame.case, "context_length"].to_numpy()
    return {
        "requests": int(len(times)),
        "mean_ms": float(times.mean()),
        "median_ms": float(np.median(times)),
        "p5_ms": float(np.percentile(times, 5)),
        "p95_ms": float(np.percentile(times, 95)),
        "max_ms": float(times.max()),
        "by_context_length": {
            str(int(n)): float(np.median(times[lengths == n]))
            for n in np.unique(lengths)
        },
    }


def summarise(cases, scored):
    """Scores by dataset, kind and context length, and overall.

    `scored` maps model -> the frame of `score_model`. Only cases with a
    defined score for every model are compared.
    """
    models = list(scored)
    defined = np.ones(len(cases), dtype=bool)
    for frame in scored.values():
        defined &= np.isfinite(frame.mase.to_numpy())
    kept = cases.loc[defined, ["case", "dataset", "kind", "context_length"]]
    scored = {m: f[defined].reset_index(drop=True) for m, f in scored.items()}
    reference = scored.get(REFERENCE)

    def by(column):
        result = {}
        for value, group in kept.groupby(column, sort=False):
            chosen = set(group.case)
            result[str(value)] = {
                m: group_scores(
                    f[f.case.isin(chosen)],
                    None
                    if reference is None
                    else reference[reference.case.isin(chosen)],
                )
                for m, f in scored.items()
            }
        return result

    datasets = by("dataset")
    overall = {}
    for m in models:
        everything = group_scores(scored[m], reference)
        overall[m] = {
            # Every dataset counts the same.
            "nmase": geometric_mean(datasets[d][m].get("nmase") for d in datasets),
            "ncrps": geometric_mean(datasets[d][m].get("ncrps") for d in datasets),
            "nwql": geometric_mean(datasets[d][m].get("nwql") for d in datasets),
            "datasets_best_nmase": sum(
                min(models, key=lambda k: _or_worst(datasets[d][k]["mase"])) == m
                for d in datasets
            ),
            # Every case counts the same.
            **{
                key: everything.get(key)
                for key in (
                    "cases",
                    "mase_p10",
                    "mase_median",
                    "mase_p90",
                    "coverage_80",
                    "better_than_naive",
                )
            },
        }
    return {
        "models": models,
        "cases": int(defined.sum()),
        "cases_without_a_score": int((~defined).sum()),
        "overall": overall,
        "by_dataset": datasets,
        "by_kind": by("kind"),
        "by_context_length": by("context_length"),
        "latency": {m: latency(f, cases) for m, f in scored.items()},
    }


def _number(value, digits=3):
    return "-" if value is None or not np.isfinite(value) else f"{value:.{digits}f}"


def _time(value):
    if value is None:
        return "-"
    return (
        f"{value:,.0f}"
        if value >= 100
        else f"{value:.1f}"
        if value >= 1
        else f"{value:.2f}"
    )


def leaderboard(
    results,
    titles,
    facts=None,
    name="NASA prognostics benchmark",
    about="datasets of the NASA Prognostics Data Repository",
):
    """Markdown: overall, per dataset, spread of the errors, latency."""
    overall = results["overall"]
    models = sorted(results["models"], key=lambda m: _or_worst(overall[m]["nmase"]))
    datasets = list(results["by_dataset"])

    heading = name

    def name(model):
        return NAMES.get(model, model)

    lines = [
        f"# {heading[:1].upper()}{heading[1:]}",
        "",
        f"{results['cases']:,} forecasts of 112 points on {len(datasets)} {about}. "
        "nMASE and nCRPS are a model's "
        "error divided by that of the naive forecast (last value carried "
        "forward) on the same cases: below 1 is better than naive. The overall "
        "figures are geometric means over the datasets, so every dataset counts "
        "the same. nCRPS judges the quantiles (10% to 90%).",
        "",
    ]
    lines += [f"- **{key}:** {value}" for key, value in (facts or {}).items()]
    lines += [
        "",
        "## Overall",
        "",
        "| Model | nMASE | nCRPS | Datasets won (MASE) | Better than naive | "
        "Truth within 10%-90% | Median latency (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in models:
        row = overall[m]
        better = None if m == REFERENCE else row.get("better_than_naive")
        cover = row.get("coverage_80")
        lines.append(
            f"| {name(m)} | {_number(row['nmase'])} | {_number(row['ncrps'])} | "
            f"{row['datasets_best_nmase']} of {len(datasets)} | "
            f"{'-' if better is None else f'{100 * better:.0f}%'} | "
            f"{'-' if cover is None else f'{100 * cover:.0f}%'} | "
            f"{_time(results['latency'][m]['median_ms'])} |"
        )
    lines += [
        "",
        '"Better than naive": share of all cases with a lower MASE than the '
        'naive forecast. "Truth within 10%-90%": 80% if the quantiles are '
        "honest; lower means bands that are too narrow.",
    ]
    for metric, title in (("nmase", "nMASE"), ("ncrps", "nCRPS")):
        lines += [
            "",
            f"## {title} per dataset",
            "",
            "| Dataset | Cases | " + " | ".join(name(m) for m in models) + " |",
            "|---|---|" + "---|" * len(models),
        ]
        for d in datasets:
            rows = results["by_dataset"][d]
            best = min(models, key=lambda m: _or_worst(rows[m].get(metric)))
            cells = [
                f"**{_number(rows[m].get(metric))}**"
                if m == best
                else _number(rows[m].get(metric))
                for m in models
            ]
            lines.append(
                f"| {titles.get(d, d)} | {rows[models[0]]['cases']} | "
                + " | ".join(cells)
                + " |"
            )
        cells = [_number(overall[m][metric]) for m in models]
        lines.append("| **All (geometric mean)** | | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Easy and difficult cases",
        "",
        "MASE of single cases, all datasets together, every case counting once: "
        "the case a tenth of the way up from the best (easy), the middle one, "
        "and the one a tenth from the worst (difficult).",
        "",
        "| Model | Easy (10th percentile) | Median | Difficult (90th percentile) |",
        "|---|---|---|---|",
    ]
    for m in models:
        row = overall[m]
        lines.append(
            f"| {name(m)} | {_number(row['mase_p10'], 2)} | "
            f"{_number(row['mase_median'], 2)} | {_number(row['mase_p90'], 2)} |"
        )
    for key, title, label in (
        ("by_kind", "By kind of table", "Kind"),
        ("by_context_length", "By context length", "Context points"),
    ):
        lines += [
            "",
            f"## {title} (nMASE)",
            "",
            f"| {label} | Cases | " + " | ".join(name(m) for m in models) + " |",
            "|---|---|" + "---|" * len(models),
        ]
        groups = results[key]
        order = sorted(groups, key=lambda g: int(g) if g.isdigit() else 0)
        for g in order:
            cells = [_number(groups[g][m].get("nmase")) for m in models]
            lines.append(
                f"| {g} | {groups[g][models[0]]['cases']} | " + " | ".join(cells) + " |"
            )
    lengths = sorted(
        {n for m in models for n in results["latency"][m]["by_context_length"]}, key=int
    )
    lines += [
        "",
        "## Latency of one forecast (ms)",
        "",
        "One case per call, one call at a time; the first call of every input "
        "shape is not counted.",
        "",
        "| Model | Median | 5th pct | 95th pct | "
        + " | ".join(f"Median at {n}" for n in lengths)
        + " |",
        "|---|---|---|---|" + "---|" * len(lengths),
    ]
    for m in sorted(models, key=lambda m: results["latency"][m]["median_ms"]):
        row = results["latency"][m]
        cells = [_time(row["by_context_length"].get(n)) for n in lengths]
        lines.append(
            f"| {name(m)} | {_time(row['median_ms'])} | {_time(row['p5_ms'])} | "
            f"{_time(row['p95_ms'])} | " + " | ".join(cells) + " |"
        )
    if results["cases_without_a_score"]:
        lines += [
            "",
            f"{results['cases_without_a_score']} cases are left out: a model's "
            "score is not defined for them.",
        ]
    return "\n".join(lines) + "\n"
