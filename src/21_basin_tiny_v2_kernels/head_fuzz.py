"""The copy/trend head alone: random inputs of many shapes through the research head and the module's, bit for bit.

The head is where most of the launches are (about 800 small operations on float64/float32 tensors with sums, scans, matrix
products and softmax whose order of additions depends on shapes), so a restructured version is tested here, far faster and far
more sharply than through the whole model: a last-bit difference in a sum rarely shows in a forecast.

Inputs (per call): 1 to 6 series (mirror pairs are just more rows), 1 to 7 variates, 16 to 2,048 steps of random walks, waves,
steps, heavy tails, spikes and constants with gaps, leading gaps and scales from 1e-9 to 1e9 (the statistics come from the
module's own patch-feature stage, as in the forecast), random variate masks, random hidden states, and random monotone
41-quantile base forecasts. Every output of the feature extraction and the fused forecast must be identical.

    python head_fuzz.py --device cuda --n 500 --seed 1
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from parity import CKPT, load_module  # noqa: E402

NAMES = (
    "rel_out", "abs_last", "spr_out", "conf_out", "valid_u", "rel_mv_o", "spr_mv_o", "conf_mv_o", "valid_mv",
    "tr_paths", "tr_conf", "valid_tr", "self_check", "calm_feats",
)  # fmt: skip


def make_series(rng, n: int) -> np.ndarray:
    kind = int(rng.integers(0, 7))
    t = np.arange(n, dtype=np.float64)
    if kind == 0:
        x = np.cumsum(rng.standard_normal(n))
    elif kind == 1:
        x = np.sin(2 * np.pi * t / rng.uniform(5, 200)) + 0.1 * rng.standard_normal(n)
    elif kind == 2:
        x = np.repeat(rng.standard_normal(max(n // 20, 1)), 20)[:n]
        x = np.pad(x, (0, n - len(x)), mode="edge") + 0.05 * rng.standard_normal(n)
    elif kind == 3:
        x = np.cumsum(rng.standard_t(2.5, n))
    elif kind == 4:
        x = np.full(n, rng.standard_normal())
        x[rng.random(n) < 0.02] += rng.standard_normal() * 30
    elif kind == 5:
        x = np.round(np.cumsum(rng.standard_normal(n)) * 3.0)
    else:
        x = np.linspace(0, rng.uniform(1, 50), n) + 0.02 * rng.standard_normal(n)
    x = x * 10.0 ** rng.uniform(-9, 9) + rng.uniform(-1, 1) * 10.0 ** rng.uniform(-3, 9)
    if rng.random() < 0.5:
        x[rng.random(n) < rng.uniform(0, 0.3)] = np.nan
    if rng.random() < 0.2:
        x[: int(rng.integers(0, max(n // 3, 1)))] = np.nan
    if rng.random() < 0.1:
        x[-int(rng.integers(1, 8)) :] = np.nan
    return x.astype(np.float32)


def make_case(rng, mod, model, device, max_b=6):
    b = int(rng.integers(1, max_b + 1))
    v = int(rng.integers(1, 8))
    steps = 16 * int(
        rng.choice([1, 2, 3, 4, 7, 8, 9, 12, 16, 24, 32, 48, 64, 100, 128], p=None)
    )
    if rng.random() < 0.15:
        steps = 16 * int(rng.integers(1, 129))
    ctx = np.stack(
        [np.stack([make_series(rng, steps) for _ in range(v)]) for _ in range(b)]
    )  # (b, v, steps)
    t = torch.from_numpy(ctx).to(device)
    f = model._patch_features(t)
    if f.n_enc * 16 != steps:
        raise RuntimeError(f"{f.n_enc} patches for {steps} steps")
    loc = f.p_loc_c[..., -1]
    scale = f.p_scale_c[..., -1]
    vm = rng.random((b, v)) < 0.8
    vm[:, 0] = True
    vm_t = torch.from_numpy(vm).to(device)
    h = torch.from_numpy(
        (rng.standard_normal((b, v, 384)) * rng.uniform(0.3, 2.0)).astype(np.float32)
    ).to(device)
    z_last = torch.from_numpy(rng.uniform(-3, 3, (b, v)).astype(np.float32)).to(device)
    inc = torch.from_numpy(
        np.abs(rng.standard_normal((b, v, 112, 41)) * rng.uniform(0.01, 0.3)).astype(
            np.float32
        )
    ).to(device)
    drift = torch.from_numpy(
        np.cumsum(
            rng.standard_normal((b, v, 112, 1)) * rng.uniform(0, 0.2), axis=2
        ).astype(np.float32)
    ).to(device)
    base = (
        z_last[..., None, None]
        + drift
        + torch.cumsum(inc, dim=-1)
        - inc.sum(-1, keepdim=True) * 0.5
    )
    return dict(
        h=h,
        base=base,
        xd=f.xd,
        obs=f.obs,
        loc=loc,
        scale=scale,
        vm=vm_t,
        f=f,
        steps=steps,
        b=b,
        v=v,
    )


def same(a, b):
    if a.dtype == torch.bool:
        return bool(torch.equal(a, b))
    if a.dtype == torch.float64:
        return bool(torch.equal(a.view(torch.int64), b.view(torch.int64)))
    return bool(torch.equal(a.view(torch.int32), b.view(torch.int32)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--module", default=str(HERE / "basin_tiny_v2_pytorch.py"))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--max-b", type=int, default=6, help="largest number of series (rows) per call"
    )
    ap.add_argument(
        "--final-only",
        action="store_true",
        help="compare only the fused forecast, not the 14 feature outputs",
    )
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.6)
    import model_220m as m

    ck = torch.load(CKPT, map_location="cpu", weights_only=False)  # nosec B614 - this project's own checkpoint
    sd = ck["ema_state_dict"]
    ref = m.FastSurgicalCopyTrend(
        384, horizon=112, n_quantiles=41, median_idx=20, safe_quad_trend=True
    )
    ref.load_state_dict(
        {
            k[len("surgical_copy.") :]: v
            for k, v in sd.items()
            if k.startswith("surgical_copy.")
        }
    )
    ref = ref.to(device).eval()
    mod = load_module(Path(args.module))
    model = mod.load_model(CKPT, device)
    head = model.surgical_copy
    rng = np.random.default_rng(args.seed)
    n_ok = n_bad = 0
    bad_names: dict = {}
    t0 = time.time()
    with torch.inference_mode():
        for i in range(args.n):
            c = make_case(rng, mod, model, device, args.max_b)
            xd, obs, loc, scale, vm = c["xd"], c["obs"], c["loc"], c["scale"], c["vm"]
            target_only = c["v"] > 1
            ok = True
            if not args.final_only:
                fr = ref._extract_features(xd, obs, loc, scale, vm, target_only)
                fm = head._extract_features(
                    xd, obs, loc, scale, vm, target_only, pre=c["f"]
                )
                for name, a, bb in zip(NAMES, fr, fm):
                    if not same(a, bb):
                        ok = False
                        bad_names[name] = bad_names.get(name, 0) + 1
            out_r = ref(c["h"], c["base"], xd, obs, loc, scale, vm)
            out_m = head(c["h"], c["base"], xd, obs, loc, scale, vm, pre=c["f"])
            if not same(
                out_r[:, :1].contiguous(), out_m.contiguous()
            ):  # the research head also returns the other variates (base)
                ok = False
                bad_names["fused"] = bad_names.get("fused", 0) + 1
            if ok:
                n_ok += 1
            else:
                n_bad += 1
                if n_bad <= 5:
                    print(
                        f"  case {i}: b={c['b']} v={c['v']} steps={c['steps']} DIFFERS"
                    )
    print(
        f"head fuzz on {device}: {n_ok} of {n_ok + n_bad} random head calls identical in all compared tensors, {n_bad} differ"
        f" ({time.time() - t0:.0f}s)"
    )
    if bad_names:
        print("  differing outputs:", bad_names)
    sys.exit(0 if n_bad == 0 else 1)


if __name__ == "__main__":
    main()
