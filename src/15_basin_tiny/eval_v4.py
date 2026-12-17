"""Fast, comprehensive Dev Set v4 evaluator for BasinNext (WSL GPU).

Evaluates:
  - Single-pass with covariates (raw + guarded)
  - Single-pass without covariates (nocov) -> exact covariate gain!
  - Mirror average (sym: batched 2x pass)
  - Mirror + Trend-Differencing (sym_trend: like Chronos-3!)
  - Full Dev v4 (7,686 cases, 14 groups): nMASE, nCRPS, median_case, active11_nMASE
  - Strictly Unseen-20-Sources subset (2,531 cases, 14/14 groups): nMASE, median_case (100% zero-shot!)
  - Un-graphed single-request latency (ms) at context=256 and 1024 (NO CUDA graph replay!)
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/15_basin_tiny"))
sys.path.insert(0, str(ROOT / "src/14_nasa_benchmark"))
sys.path.insert(0, str(ROOT / "src/05_model_training"))

from guardrails import guard  # noqa: E402
from model import BasinNext, BasinNextConfig  # noqa: E402
from model_v3 import BasinNextV3, BasinNextV3Config  # noqa: E402
from model_v4 import BasinNextV4, BasinNextV4Config  # noqa: E402
from model_v5 import BasinNextV5, BasinNextV5Config  # noqa: E402
from model_v6 import BasinNextV6, BasinNextV6Config  # noqa: E402
from model_v7 import BasinNextV7, BasinNextV7Config  # noqa: E402
from model_v8 import BasinNextV8, BasinNextV8Config  # noqa: E402
from model_v9 import BasinNextV9, BasinNextV9Config  # noqa: E402
from model_v9_bidir import BasinNextV9Bidir, BasinNextV9BidirConfig  # noqa: E402
from nasa_cases import load_cases  # noqa: E402
from nasa_scoring import score_model  # noqa: E402


def load_basin_next_checkpoint(ckpt_path: str | Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)  # nosec B614 - loads this project's own checkpoints and data shards
    ver = ckpt.get("model_version", "v1")
    if ver == "v9_bidir":
        cfg = BasinNextV9BidirConfig(**ckpt["config"])
        model = BasinNextV9Bidir(cfg).to(device)
    elif ver == "v9":
        cfg = BasinNextV9Config(**ckpt["config"])
        model = BasinNextV9(cfg).to(device)
    elif ver == "v8":
        cfg = BasinNextV8Config(**ckpt["config"])
        model = BasinNextV8(cfg).to(device)
    elif ver == "v7":
        cfg = BasinNextV7Config(**ckpt["config"])
        model = BasinNextV7(cfg).to(device)
    elif ver == "v6":
        cfg = BasinNextV6Config(**ckpt["config"])
        model = BasinNextV6(cfg).to(device)
    elif ver == "v5":
        cfg = BasinNextV5Config(**ckpt["config"])
        model = BasinNextV5(cfg).to(device)
    elif ver == "v4":
        cfg = BasinNextV4Config(**ckpt["config"])
        model = BasinNextV4(cfg).to(device)
    elif ver == "v3":
        cfg = BasinNextV3Config(**ckpt["config"])
        model = BasinNextV3(cfg).to(device)
    else:
        cfg = BasinNextConfig(**ckpt["config"])
        model = BasinNext(cfg).to(device)
    state = ckpt.get("ema_state_dict") or ckpt["state_dict"]
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, ckpt


def is_trending_batch(
    ctx: torch.Tensor, min_r2: float = 0.7, min_obs: int = 8
) -> torch.Tensor:
    """Chronos-3 style trend detection on (B, L) target context."""
    obs = torch.isfinite(ctx)
    diffs = ctx[:, 1:] - ctx[:, :-1]
    enough = torch.isfinite(diffs).sum(dim=-1) >= min_obs
    w = obs.double()
    n = w.sum(dim=-1, keepdim=True).clamp_min(1.0)
    t = torch.arange(ctx.shape[-1], device=ctx.device, dtype=torch.float64)[None, :]
    y = ctx.double().nan_to_num(0.0)
    dt = (t - (w * t).sum(dim=-1, keepdim=True) / n) * w
    dy = (y - (w * y).sum(dim=-1, keepdim=True) / n) * w
    total = (dy * dy).sum(dim=-1)
    explained = (dt * dy).sum(dim=-1).square() / (dt * dt).sum(dim=-1).clamp_min(1e-12)
    linear = (total > 0) & (explained >= min_r2 * total)
    # Monotonic running total check
    valid_d = torch.isfinite(diffs)
    up = ((diffs >= 0) | ~valid_d).all(dim=-1)
    down = ((diffs <= 0) | ~valid_d).all(dim=-1)
    nonzero = ((diffs != 0) & valid_d).sum(dim=-1) * 2 >= valid_d.sum(dim=-1).clamp_min(
        1
    )
    return enough & (linear | ((up | down) & nonzero))


@torch.inference_mode()
def predict_batch(
    model: BasinNext,
    ctx_np: np.ndarray,  # (B, 1, L)
    cov_np: np.ndarray | None,  # (B, K, L) or None
    device: torch.device,
    *,
    mirror: bool = False,
    trend_diff: bool = False,
    use_bf16: bool = True,
) -> np.ndarray:
    """Return quantiles (B, 9, 112) float32."""
    b, _, l_len = ctx_np.shape
    x = torch.from_numpy(ctx_np).to(device=device, dtype=torch.float32)
    if cov_np is not None:
        cov = torch.from_numpy(cov_np).to(device=device, dtype=torch.float32)
        inp = torch.cat([x, cov], dim=1)  # (B, 1+K, L)
    else:
        inp = x
    v = inp.shape[1]
    roles = torch.zeros(b, v, dtype=torch.long, device=device)
    if v > 1:
        roles[:, 1:] = 1
    vmask = torch.ones(b, v, dtype=torch.bool, device=device)

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else torch.amp.autocast("cpu", enabled=False)
    )

    if mirror:
        inp_2 = torch.cat([inp, -inp], dim=0)
        roles_2 = torch.cat([roles, roles], dim=0)
        vmask_2 = torch.cat([vmask, vmask], dim=0)
        with amp_ctx:
            q2 = model(inp_2, roles=roles_2, var_mask=vmask_2)["quantiles"][
                :, 0
            ]  # (2B, 112, 9)
        q_fwd = q2[:b]
        q_rev = -q2[b:].flip(dims=[-1])
        q = 0.5 * (q_fwd + q_rev)
    else:
        with amp_ctx:
            q = model(inp, roles=roles, var_mask=vmask)["quantiles"][
                :, 0
            ]  # (B, 112, 9)

    if trend_diff and l_len >= 16:
        tr_mask = is_trending_batch(x[:, 0])
        if tr_mask.any():
            idx = torch.nonzero(tr_mask, as_tuple=False).squeeze(-1)
            sub_inp = inp[idx]
            # First-difference all channels (NaN at position 0)
            diff_inp = torch.cat(
                [
                    torch.full_like(sub_inp[..., :1], float("nan")),
                    sub_inp[..., 1:] - sub_inp[..., :-1],
                ],
                dim=-1,
            )
            sub_roles = roles[idx]
            sub_vmask = vmask[idx]
            if mirror:
                di2 = torch.cat([diff_inp, -diff_inp], dim=0)
                with amp_ctx:
                    dq2 = model(
                        di2,
                        roles=torch.cat([sub_roles, sub_roles], 0),
                        var_mask=torch.cat([sub_vmask, sub_vmask], 0),
                    )["quantiles"][:, 0]
                dq = 0.5 * (dq2[: len(idx)] - dq2[len(idx) :].flip(dims=[-1]))
            else:
                with amp_ctx:
                    dq = model(diff_inp, roles=sub_roles, var_mask=sub_vmask)[
                        "quantiles"
                    ][:, 0]
            # Cumulate differences from last observed value (Chronos-3 style)
            sub_x = x[idx, 0]  # (M, L)
            obs = torch.isfinite(sub_x)
            last_i = sub_x.shape[-1] - 1 - obs.flip(-1).int().argmax(dim=-1)
            start = sub_x.gather(-1, last_i[:, None]).nan_to_num(0.0)[
                :, :, None
            ]  # (M, 1, 1)
            med_i = model.median_idx
            med_d = dq[:, :, med_i : med_i + 1]  # (M, 112, 1)
            off = dq - med_d
            spread = (
                off.sum(dim=-2, keepdim=True).sign()
                * (off.square().cumsum(dim=-2)).sqrt()
            )
            q_cum = start + med_d.cumsum(dim=-2) + spread
            q[idx] = 0.5 * (q[idx] + q_cum)

    return q.permute(0, 2, 1).float().cpu().numpy()  # (B, 9, 112)


def guarded_all(
    q: np.ndarray,
    contexts: list[np.ndarray],
    *,
    reach: float = 4.0,
    hold: int | None = None,
) -> np.ndarray:
    out = np.empty_like(q)
    for i, c in enumerate(contexts):
        c_copy = np.array(c, dtype=np.float32, copy=True)
        out[i] = (
            guard(
                torch.from_numpy(np.ascontiguousarray(q[i].T))[None],
                torch.from_numpy(c_copy)[None],
                reach=reach,
                hold=hold,
            )[0]
            .numpy()
            .T
        )
    return out


def score_subset(
    cases: pd.DataFrame,
    q: np.ndarray,
    naive_df: pd.DataFrame,
    mask: np.ndarray | None = None,
):
    zero = np.zeros(len(cases))
    fr = score_model(cases, q, zero)
    groups = cases["dataset"].to_numpy()
    names = sorted(set(groups))
    saturated = {"mosfet_aging", "satellite_power", "turbofan"}
    logs_m, logs_c, logs_r, logs_act, per_m, per_r = [], [], [], [], {}, {}
    for g in names:
        sel = (groups == g) if mask is None else ((groups == g) & mask)
        idx = np.flatnonzero(sel)
        if len(idx) == 0:
            continue
        mase = fr["mase"].to_numpy()[idx]
        base = naive_df["mase"].to_numpy()[idx]
        crps = fr["crps"].to_numpy()[idx]
        base_c = naive_df["crps"].to_numpy()[idx]
        ratio = np.maximum(mase, 1e-6) / np.maximum(base, 1e-6)
        gm = float(mase.mean() / base.mean())
        gc = float(crps.mean() / base_c.mean())
        gr = float(np.median(ratio))
        logs_m.append(np.log(gm))
        logs_c.append(np.log(gc))
        logs_r.append(np.log(gr))
        if g not in saturated:
            logs_act.append(np.log(gm))
        per_m[g] = gm
        per_r[g] = gr
    return {
        "nMASE": float(np.exp(np.mean(logs_m))),
        "nCRPS": float(np.exp(np.mean(logs_c))),
        "median_case": float(np.exp(np.mean(logs_r))),
        "active11_nMASE": float(np.exp(np.mean(logs_act)))
        if logs_act
        else float("nan"),
        "per_group_nMASE": per_m,
        "per_group_median": per_r,
    }


@torch.inference_mode()
def benchmark_latency_ungraphed(
    model: BasinNext, device: torch.device
) -> dict[str, float]:
    """Measure single-request latency WITHOUT CUDA graph replay (fair comparison to Chronos-3/Timestral)."""
    results = {}
    for length in (256, 1024):
        for mode_name, mir in (("1pass", False), ("mirror", True)):
            x = np.random.randn(1, 1, length).astype(np.float32)
            cov = np.random.randn(1, 3, length).astype(np.float32)
            for _ in range(15):
                _ = predict_batch(model, x, cov, device, mirror=mir)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times = []
            for _ in range(60):
                t0 = time.perf_counter()
                _ = predict_batch(model, x, cov, device, mirror=mir)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1000.0)
            results[f"L{length}_{mode_name}_ms"] = float(np.median(times))
    return results


def evaluate_model_on_v4(
    model: BasinNext,
    device: torch.device,
    *,
    batch_size: int = 32,
    modes: tuple[str, ...] = ("raw", "nocov", "sym", "sym_trend"),
    save_prefix: Path | None = None,
    measure_latency: bool = True,
    apply_guard: bool = True,
) -> dict:
    model.eval()
    cases, _ = load_cases(ROOT / "data/05_benchmarks/development_v4")
    v4_meta = pd.read_parquet(
        ROOT / "results/model/dataset_similarity/development_v4/development_v4.parquet"
    )
    split = json.loads((ROOT / "experiments/neon/real_source_split.json").read_text())
    unseen_set = set(split["unseen_sources"])
    # Map case -> source via v4_meta or cases['source']
    if "source" in cases.columns:
        unseen_mask = cases["source"].isin(unseen_set).to_numpy()
    else:
        unseen_mask = v4_meta["source"].isin(unseen_set).to_numpy()

    counts = cases["covariates"].apply(len).to_numpy()
    lengths = cases["context_length"].to_numpy()
    values = cases["values"].to_numpy()
    cov_values = cases["covariate_values"].to_numpy()
    contexts = [np.asarray(v, dtype=np.float32)[:n] for v, n in zip(values, lengths)]
    zero = np.zeros(len(cases))
    last = np.array([c[-1] for c in contexts])
    naive_df = score_model(
        cases, np.repeat(np.repeat(last[:, None, None], 9, axis=1), 112, axis=2), zero
    )

    groups = cases.groupby([lengths, counts]).indices
    preds = {m: np.full((len(cases), 9, 112), np.nan, dtype=np.float32) for m in modes}

    t0 = time.time()
    for (length, count), members in sorted(groups.items()):
        for start in range(0, len(members), batch_size):
            part = members[start : start + batch_size]
            ctx_b = np.stack(
                [np.asarray(values[i][:length], dtype=np.float32) for i in part]
            )[:, None, :]
            cov_b = (
                np.stack(
                    [
                        np.asarray(cov_values[i], dtype=np.float32).reshape(
                            count, length
                        )
                        for i in part
                    ]
                )
                if count > 0
                else None
            )
            for mode in modes:
                if mode == "raw":
                    preds[mode][part] = predict_batch(
                        model, ctx_b, cov_b, device, mirror=False, trend_diff=False
                    )
                elif mode == "nocov":
                    preds[mode][part] = predict_batch(
                        model, ctx_b, None, device, mirror=False, trend_diff=False
                    )
                elif mode == "sym":
                    preds[mode][part] = predict_batch(
                        model, ctx_b, cov_b, device, mirror=True, trend_diff=False
                    )
                elif mode == "sym_trend":
                    preds[mode][part] = predict_batch(
                        model, ctx_b, cov_b, device, mirror=True, trend_diff=True
                    )
    elapsed = time.time() - t0

    report = {"eval_seconds": round(elapsed, 1), "modes": {}}
    for mode in modes:
        q_g = (
            guarded_all(preds[mode], contexts)
            if apply_guard
            else np.nan_to_num(preds[mode], nan=0.0, posinf=1e6, neginf=-1e6)
        )
        full_s = score_subset(cases, q_g, naive_df, mask=None)
        unseen_s = score_subset(cases, q_g, naive_df, mask=unseen_mask)
        report["modes"][mode] = {
            "full": {k: v for k, v in full_s.items() if not k.startswith("per_group")},
            "unseen20": {
                k: v for k, v in unseen_s.items() if not k.startswith("per_group")
            },
            "per_group_nMASE": full_s["per_group_nMASE"],
            "per_group_median": full_s["per_group_median"],
        }
        if save_prefix is not None:
            np.savez(
                f"{save_prefix}_{mode}.npz",
                quantiles=q_g,
                raw=preds[mode],
                case=cases["case"].to_numpy(),
            )

    if measure_latency:
        report["latency_ungraphed"] = benchmark_latency_ungraphed(model, device)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--modes", default="raw,nocov,sym,sym_trend")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--save-prefix", default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_basin_next_checkpoint(args.checkpoint, device)

    rep = evaluate_model_on_v4(
        model,
        device,
        batch_size=args.batch,
        modes=tuple(args.modes.split(",")),
        save_prefix=Path(args.save_prefix) if args.save_prefix else None,
    )
    print(
        f"Evaluated {args.checkpoint} in {rep['eval_seconds']}s | latency: {rep.get('latency_ungraphed')}"
    )
    rows = {}
    for m, d in rep["modes"].items():
        rows[m] = {
            "full_nMASE": d["full"]["nMASE"],
            "full_nCRPS": d["full"]["nCRPS"],
            "full_med": d["full"]["median_case"],
            "act11_nMASE": d["full"]["active11_nMASE"],
            "unseen_nMASE": d["unseen20"]["nMASE"],
            "unseen_med": d["unseen20"]["median_case"],
        }
    print(pd.DataFrame(rows).T.round(4).to_string())
    if "raw" in rep["modes"] and "nocov" in rep["modes"]:
        cov_gain_mase = (
            rep["modes"]["nocov"]["full"]["nMASE"]
            - rep["modes"]["raw"]["full"]["nMASE"]
        )
        cov_gain_med = (
            rep["modes"]["nocov"]["full"]["median_case"]
            - rep["modes"]["raw"]["full"]["median_case"]
        )
        cov_gain_unseen = (
            rep["modes"]["nocov"]["unseen20"]["median_case"]
            - rep["modes"]["raw"]["unseen20"]["median_case"]
        )
        print(
            f"Covariate gain (positive = covariates HELP): nMASE={cov_gain_mase:+.4f}, median={cov_gain_med:+.4f}, unseen_med={cov_gain_unseen:+.4f}"
        )


if __name__ == "__main__":
    main()
