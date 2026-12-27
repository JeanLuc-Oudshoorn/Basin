"""Evaluate Medium (100-250M) & Large (>250M) published TSFMs + TimeH2O-v1 across val_add_v4, NASA (14), and OPS (16).

Caches every `(N, 9, 112)` float32 quantile prediction to `results/basin_220m/benchmark_cache/` on E:
and produces a unified 3-tier leaderboard (Tiny <30M, Medium 100-250M, Large >250M) plus exact
Spearman / Pearson rank correlations between `val_add_v4` (`all14`, `w`, `Group A`, `Group B`) and
both strictly held-out benchmarks (`NASA PCoE 14` & `Operational Sensor Benchmark 16`).

NOTE: Strictly evaluates published competitor models only (zero Basin-215M runs on NASA/OPS).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[2]
for sub in (
    "src/18_basin_220m",
    "src/15_basin_tiny",
    "src/14_nasa_benchmark",
    "src/05_model_training",
    "benchmarks/fakebench-ts/src",
):
    sys.path.insert(0, str(ROOT / sub))

from eval_utils_220m import summarize_nasa  # noqa: E402
from nasa_scoring import score_model  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CACHE_HF = ROOT / ".cache/huggingface"
VAL4_CACHE = ROOT / "results/basin_220m/val_add_v4_cache"
BENCH_CACHE = ROOT / "results/basin_220m/benchmark_cache"
TINY_CACHE = ROOT / "results/basin_next/nasa_latency"

BENCH_DIRS = {
    "val4": ROOT / "data/05_benchmarks/val_add_v4",
    "nasa": ROOT / "data/05_benchmarks/NASA_processed",
    "ops": ROOT / "data/05_benchmarks/OPS_processed",
}

MODEL_META = {
    "basin_tiny": {"label": "Basin-Tiny", "tier": "Tiny (<30M)", "params_m": 29.6},
    "timestral_28m": {
        "label": "Timestral-28M",
        "tier": "Tiny (<30M)",
        "params_m": 28.0,
    },
    "chronos3_tiny": {
        "label": "Chronos-3 tiny",
        "tier": "Tiny (<30M)",
        "params_m": 25.0,
    },
    "tsfm1_28m": {"label": "TSFM-1-28M", "tier": "Tiny (<30M)", "params_m": 26.9},
    "simons_25m": {"label": "Simons-25M", "tier": "Tiny (<30M)", "params_m": 25.1},
    "chronos3_small": {
        "label": "Chronos-3-small",
        "tier": "Medium (100-250M)",
        "params_m": 156.0,
    },
    "simons_178m": {
        "label": "Simons-178M",
        "tier": "Medium (100-250M)",
        "params_m": 178.0,
    },
    "timestral_209m": {
        "label": "Timestral-209M",
        "tier": "Medium (100-250M)",
        "params_m": 209.0,
    },
    "tsfm1_224m": {
        "label": "TSFM-1-224M",
        "tier": "Medium (100-250M)",
        "params_m": 224.0,
    },
    "timeh2o_v1": {
        "label": "TimeH2O-v1",
        "tier": "Medium (100-250M)",
        "params_m": None,
    },
    "simons_297m": {"label": "Simons-297M", "tier": "Large (>250M)", "params_m": 297.0},
    "chronos3_base": {
        "label": "Chronos-3-base",
        "tier": "Large (>250M)",
        "params_m": 473.0,
    },
}


def geometric_mean(values) -> float:
    arr = np.asarray(list(values), dtype=np.float64)
    return float(np.exp(np.mean(np.log(arr))))


def score_bench(
    bench: str,
    cases: pd.DataFrame,
    naive_df: pd.DataFrame,
    q: np.ndarray,
    sources_meta: dict | None = None,
) -> dict:
    rep = summarize_nasa(cases, q, naive_df)
    per_m = rep["per_dataset_nMASE"]
    if bench == "val4" and sources_meta is not None:
        grp_a = [k for k, v in sources_meta.items() if v["pair"] is None and k in per_m]
        grp_b = [
            k for k, v in sources_meta.items() if v["pair"] is not None and k in per_m
        ]
        ws = np.array([sources_meta[k]["weight"] for k in per_m], dtype=np.float64)
        rep["nMASE_all14"] = float(rep["nMASE"])
        rep["nCRPS_all14"] = float(rep["nCRPS"])
        rep["nMASE_w"] = float(
            np.exp((ws * np.log([per_m[k] for k in per_m])).sum() / ws.sum())
        )
        rep["nMASE_groupA"] = geometric_mean(per_m[k] for k in grp_a)
        rep["nMASE_groupB"] = geometric_mean(per_m[k] for k in grp_b)
    return rep


def run_batched_fakebench(
    cases: pd.DataFrame, model_kind: str, repo: str, rev: str | None, batch_size: int
) -> tuple[np.ndarray, float | None]:
    from fakebench_ts import models

    params_m = None
    if model_kind == "timestral":
        batched = models.timestral(
            model_id=repo,
            revision=rev,
            max_context=2048,
            device="cuda",
            cache_dir=str(CACHE_HF),
        )
    elif model_kind == "chronos3":
        batched = models.chronos3(
            model_id=repo,
            revision=rev,
            device="cuda",
            batch_size=batch_size,
            cache_dir=str(CACHE_HF),
        )
    elif model_kind == "timeh2o":
        # Load TimeH2O-v1 directly so we also log its exact parameter count!
        from fakebench_ts.models import QUANTILE_LEVELS
        from h2ofm import TimeH2O

        m_h2o = TimeH2O.from_pretrained(
            repo,
            revision=rev,
            device="cuda",
            cache_dir=str(CACHE_HF),
            batch_size=batch_size,
        )
        try:
            net = m_h2o._pipeline.model
            params_m = round(sum(p.numel() for p in net.parameters()) / 1e6, 2)
            print(f"  [TimeH2O-v1] Exact parameter count = {params_m:.2f}M", flush=True)
        except (AttributeError, TypeError) as exc:
            print(f"  [TimeH2O-v1] Parameter count unavailable: {exc}", flush=True)

        def _run_h2o(ctxs, horizon):
            results = m_h2o.forecast_many(
                np.asarray(ctxs, dtype=np.float32),
                horizon,
                quantile_levels=list(QUANTILE_LEVELS),
            )
            return np.stack([r.quantiles.T for r in results])

        _run_h2o.uses_covariates = False
        batched = _run_h2o
    else:
        raise ValueError(model_kind)

    takes = getattr(batched, "uses_covariates", False)
    counts = cases["covariates"].apply(len).to_numpy()
    lengths = cases["context_length"].to_numpy()
    values = cases["values"].to_numpy()
    cov_values = cases["covariate_values"].to_numpy()
    groups = cases.groupby([lengths, counts]).indices

    out = np.full((len(cases), 9, 112), np.nan, dtype=np.float32)
    t0 = time.time()
    done = 0
    for (length, count), members in sorted(groups.items()):
        bs = max(2, batch_size // 2) if (length >= 1024 or count >= 4) else batch_size
        for start in range(0, len(members), bs):
            part = members[start : start + bs]
            ctxs = [np.asarray(values[i][:length], dtype=np.float32) for i in part]
            if takes and count > 0:
                given = np.stack(
                    [
                        np.asarray(cov_values[i], dtype=np.float32).reshape(
                            count, length
                        )
                        for i in part
                    ]
                )
                q = batched(ctxs, 112, past_covariates=given)
            else:
                q = batched(ctxs, 112)
            out[part] = np.asarray(q, dtype=np.float32)
            done += len(part)
        if done % 800 < len(members) or done == len(cases):
            print(
                f"  [{repo}] {done}/{len(cases)} ({time.time() - t0:.1f}s)", flush=True
            )
    del batched
    gc.collect()
    torch.cuda.empty_cache()
    return out, params_m


def run_tsfm1_224m(cases: pd.DataFrame) -> tuple[np.ndarray, float]:
    import predictai_tsfm as tsfm
    from huggingface_hub import snapshot_download

    snap = Path(
        snapshot_download(  # nosec B615
            repo_id="CelMind/predict-ai-tsfm-1",
            cache_dir=str(CACHE_HF),
            allow_patterns=["tsfm-1-224m-v1/*"],
        )
    )
    model = tsfm.load_model(
        "tsfm-1-224m", checkpoint=snap / "tsfm-1-224m-v1", device="cuda"
    )

    counts = cases["covariates"].apply(len).to_numpy()
    lengths = cases["context_length"].to_numpy()
    values = cases["values"].to_numpy()
    cov_values = cases["covariate_values"].to_numpy()
    out = np.full((len(cases), 9, 112), np.nan, dtype=np.float32)
    t0 = time.time()
    for i in range(len(cases)):
        ln, cn = int(lengths[i]), int(counts[i])
        ctx = np.asarray(values[i][:ln], dtype=np.float32)
        if cn == 0:
            res = model.forecast(ctx, horizon=112)
        else:
            cov = np.asarray(cov_values[i], dtype=np.float32).reshape(cn, ln)
            res = model.forecast_panel(ctx[None], horizon=112, past_covariates=cov)
        out[i] = np.asarray(res.quantiles[0], dtype=np.float32).T
        if (i + 1) % 800 == 0 or i + 1 == len(cases):
            print(
                f"  [tsfm-1-224m] {i + 1}/{len(cases)} ({time.time() - t0:.1f}s)",
                flush=True,
            )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out, 224.0


def run_simons_model(
    cases: pd.DataFrame, repo_id: str, tag: str, batch_size: int = 8
) -> tuple[np.ndarray, float | None]:
    from huggingface_hub import snapshot_download
    from simons import Simons

    snap = snapshot_download(repo_id=repo_id, cache_dir=str(CACHE_HF))  # nosec B615
    model = Simons.from_pretrained(str(snap), device="cuda")
    counts = cases["covariates"].apply(len).to_numpy()
    lengths = cases["context_length"].to_numpy()
    values = cases["values"].to_numpy()
    cov_values = cases["covariate_values"].to_numpy()
    groups = cases.groupby([lengths, counts]).indices

    out = np.full((len(cases), 9, 112), np.nan, dtype=np.float32)
    t0 = time.time()
    done = 0
    for (length, count), members in sorted(groups.items()):
        bs = max(2, batch_size // 2) if (length >= 1024 or count >= 4) else batch_size
        for start in range(0, len(members), bs):
            part = members[start : start + bs]
            batch_arr = []
            for idx in part:
                ctx = np.asarray(values[idx][:length], dtype=np.float32)[None]
                if count > 0:
                    cov = np.asarray(cov_values[idx], dtype=np.float32).reshape(
                        count, length
                    )
                    batch_arr.append(np.vstack([ctx, cov]))
                else:
                    batch_arr.append(ctx)
            tens = torch.from_numpy(np.stack(batch_arr, axis=0)).to(DEVICE)
            with torch.inference_mode():
                q = model.forecast(tens, horizon=112)
            out[part] = q[:, 0].float().cpu().numpy().transpose(0, 2, 1)
            done += len(part)
        if done % 800 < len(members) or done == len(cases):
            print(
                f"  [{tag}] {done}/{len(cases)} ({time.time() - t0:.1f}s)", flush=True
            )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out, None


def get_cache_path(bench: str, model_name: str) -> Path:
    if bench == "val4":
        p = VAL4_CACHE / f"val4_{model_name}.npz"
        if p.exists():
            return p
    return BENCH_CACHE / bench / f"{bench}_{model_name}.npz"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--benches",
        nargs="+",
        default=["val4", "nasa", "ops"],
        choices=["val4", "nasa", "ops"],
    )
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "timestral_209m",
            "chronos3_small",
            "simons_178m",
            "tsfm1_224m",
            "timeh2o_v1",
            "simons_297m",
            "chronos3_base",
        ],
    )
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    BENCH_CACHE.mkdir(parents=True, exist_ok=True)
    summary_path = BENCH_CACHE / "all_tiers_benchmark_summary.json"
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path.exists()
        else {"meta": {}, "scores": {}}
    )

    for bench in args.benches:
        bdir = BENCH_DIRS[bench]
        cases = pd.read_parquet(bdir / "cases.parquet")
        smeta = (
            json.loads((bdir / "sources.json").read_text(encoding="utf-8"))
            if (bdir / "sources.json").exists()
            else None
        )
        ctxs = [
            np.asarray(v, dtype=np.float32)[:n]
            for v, n in zip(cases["values"], cases["context_length"])
        ]
        last = np.array([c[-1] for c in ctxs])
        naive_df = score_model(
            cases,
            np.repeat(np.repeat(last[:, None, None], 9, axis=1), 112, axis=2),
            np.zeros(len(cases)),
        )
        (BENCH_CACHE / bench).mkdir(parents=True, exist_ok=True)
        summary["scores"].setdefault(bench, {})

        # Pre-register runners
        runners = {
            "timestral_209m": lambda: run_batched_fakebench(
                cases,
                "timestral",
                "mistralai/Timestral-209M",
                "9874d252ab0aae16f7f7c999f98f98d6ad7d8365",
                args.batch_size,
            ),
            "chronos3_small": lambda: run_batched_fakebench(
                cases,
                "chronos3",
                "amazon/chronos-3-small",
                "807c03969daac1d7048aa2af2b7dadcee11d4747",
                args.batch_size,
            ),
            "chronos3_base": lambda: run_batched_fakebench(
                cases,
                "chronos3",
                "amazon/chronos-3-base",
                None,
                max(2, args.batch_size // 2),
            ),
            "timeh2o_v1": lambda: run_batched_fakebench(
                cases,
                "timeh2o",
                "h2oai/timeh2o-v1",
                "1310be782553943a4c520d2810a98ce8f56b2709",
                min(32, args.batch_size * 4),
            ),
            "tsfm1_224m": lambda: run_tsfm1_224m(cases),
            "simons_178m": lambda: run_simons_model(
                cases, "abel-lab/Simons-178M", "simons-178m", batch_size=args.batch_size
            ),
            "simons_297m": lambda: run_simons_model(
                cases,
                "abel-lab/Simons-297M",
                "simons-297m",
                batch_size=max(2, args.batch_size // 2),
            ),
        }

        # Run or load Medium/Large models
        for name in args.models:
            cpath = get_cache_path(bench, name)
            if cpath.exists():
                print(f"[CACHE HIT] {bench}/{name} -> {cpath.name}", flush=True)
                q = np.load(cpath)["quantiles"]
                pm = None
            else:
                print(
                    f"\n=== [{bench.upper()}] Running {name} ({len(cases)} cases) ===",
                    flush=True,
                )
                t0 = time.time()
                try:
                    q, pm = runners[name]()
                except Exception as exc:
                    print(
                        f"  [ERROR] {bench}/{name} failed: {type(exc).__name__}: {exc}",
                        flush=True,
                    )
                    continue
                np.savez_compressed(
                    cpath, quantiles=q.astype(np.float32), case=cases["case"].to_numpy()
                )
                print(
                    f"[SAVED] {bench}/{name} in {time.time() - t0:.1f}s -> {cpath}",
                    flush=True,
                )
            if pm is not None:
                summary["meta"][name] = {
                    "params_m": pm,
                    "tier": "Large (>250M)"
                    if pm > 250
                    else ("Medium (100-250M)" if pm >= 100 else "Tiny (<30M)"),
                }
            rep = score_bench(bench, cases, naive_df, q, smeta)
            summary["scores"][bench][name] = rep
            summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            extra = (
                f" | w={rep['nMASE_w']:.4f} A={rep['nMASE_groupA']:.4f} B={rep['nMASE_groupB']:.4f}"
                if bench == "val4"
                else ""
            )
            print(
                f"  >> [{bench.upper()}] {name:16s} | nMASE={rep['nMASE']:.4f}{extra} | nCRPS={rep['nCRPS']:.4f} | med={rep['median_case']:.4f}",
                flush=True,
            )

    # Also score cached Tiny models for complete 3-tier rank correlation!
    tiny_files = {
        "nasa": {
            "basin_tiny": TINY_CACHE / "full_basin_pytorch.npz",
            "timestral_28m": TINY_CACHE / "full_timestral_28m.npz",
            "chronos3_tiny": TINY_CACHE / "full_chronos3_tiny.npz",
            "tsfm1_28m": TINY_CACHE / "new4_tsfm1_28m.npz",
            "simons_25m": TINY_CACHE / "new4_simons_25m.npz",
        },
        "ops": {
            "basin_tiny": TINY_CACHE / "ops_basin_pytorch.npz",
            "timestral_28m": TINY_CACHE / "ops_timestral_28m.npz",
            "chronos3_tiny": TINY_CACHE / "ops_chronos3_tiny.npz",
            "tsfm1_28m": TINY_CACHE / "ops_tsfm1_28m.npz",
            "simons_25m": TINY_CACHE / "ops_simons_25m.npz",
        },
    }
    for bench, fmap in tiny_files.items():
        bdir = BENCH_DIRS[bench]
        cases = pd.read_parquet(bdir / "cases.parquet")
        ctxs = [
            np.asarray(v, dtype=np.float32)[:n]
            for v, n in zip(cases["values"], cases["context_length"])
        ]
        last = np.array([c[-1] for c in ctxs])
        naive_df = score_model(
            cases,
            np.repeat(np.repeat(last[:, None, None], 9, axis=1), 112, axis=2),
            np.zeros(len(cases)),
        )
        summary["scores"].setdefault(bench, {})
        for mname, fpath in fmap.items():
            if mname not in summary["scores"][bench] and fpath.exists():
                q = np.load(fpath)["quantiles"]
                summary["scores"][bench][mname] = score_bench(bench, cases, naive_df, q)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print unified 3-tier summary + Spearman/Pearson correlation!
    print("\n================ 3-TIER PUBLISHED BENCHMARK OVERVIEW ================")
    rows = []
    # Include known Tiny val4 scores from BASIN_TINY_BENCHMARK.md for complete correlation table
    tiny_val4_ref = {
        "basin_tiny": {
            "nMASE": 0.5372,
            "nMASE_w": 0.6244,
            "nMASE_groupA": 0.3688,
            "nMASE_groupB": 0.8871,
            "nCRPS": 0.4871,
        },
        "simons_25m": {
            "nMASE": 0.5703,
            "nMASE_w": 0.6537,
            "nMASE_groupA": 0.4053,
            "nMASE_groupB": 0.8991,
            "nCRPS": 0.4955,
        },
        "timestral_28m": {
            "nMASE": 0.5778,
            "nMASE_w": 0.6551,
            "nMASE_groupA": 0.4221,
            "nMASE_groupB": 0.8783,
            "nCRPS": 0.4993,
        },
        "tsfm1_28m": {
            "nMASE": 0.5897,
            "nMASE_w": 0.6667,
            "nMASE_groupA": 0.4339,
            "nMASE_groupB": 0.8878,
            "nCRPS": 0.5215,
        },
        "chronos3_tiny": {
            "nMASE": 0.6140,
            "nMASE_w": 0.6868,
            "nMASE_groupA": 0.4641,
            "nMASE_groupB": 0.8918,
            "nCRPS": 0.5527,
        },
    }
    for k, meta in MODEL_META.items():
        dyn = summary["meta"].get(k, {})
        tier = dyn.get("tier", meta["tier"])
        pm = dyn.get("params_m", meta["params_m"])
        v4 = summary["scores"].get("val4", {}).get(k) or tiny_val4_ref.get(k)
        na = summary["scores"].get("nasa", {}).get(k)
        op = summary["scores"].get("ops", {}).get(k)
        if not (v4 or na or op):
            continue
        rows.append(
            {
                "tier": tier,
                "model": meta["label"],
                "params_M": pm,
                "val4_all14": v4["nMASE"] if v4 else np.nan,
                "val4_w": v4.get("nMASE_w", np.nan) if v4 else np.nan,
                "val4_A": v4.get("nMASE_groupA", np.nan) if v4 else np.nan,
                "val4_B": v4.get("nMASE_groupB", np.nan) if v4 else np.nan,
                "NASA_nMASE": na["nMASE"] if na else np.nan,
                "NASA_nCRPS": na["nCRPS"] if na else np.nan,
                "OPS_nMASE": op["nMASE"] if op else np.nan,
                "OPS_nCRPS": op["nCRPS"] if op else np.nan,
            }
        )
    df_out = pd.DataFrame(rows)
    print(df_out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Rank correlation across ALL published models (excluding Basin-Tiny to measure unbiased proxy fidelity, AND including Basin-Tiny!)
    for label, sub in [
        ("ALL models (incl. Basin-Tiny)", df_out),
        (
            "PUBLISHED ONLY (unbiased proxy check)",
            df_out[df_out["model"] != "Basin-Tiny"],
        ),
    ]:
        print(f"\n--- Validation -> Benchmark Correlation [{label}] ---")
        for vx in ("val4_all14", "val4_w", "val4_A", "val4_B"):
            for ty in ("NASA_nMASE", "OPS_nMASE"):
                m = sub[[vx, ty]].dropna()
                if len(m) >= 4:
                    rho, p_s = spearmanr(m[vx], m[ty])
                    r, p_p = pearsonr(m[vx], m[ty])
                    print(
                        f"  {vx:11s} vs {ty:11s} (n={len(m):2d}): Spearman rho={rho:+.3f} (p={p_s:.3f}) | Pearson r={r:+.3f}"
                    )


if __name__ == "__main__":
    main()
