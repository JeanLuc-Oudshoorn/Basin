"""The feature stage alone: the research `_compute_causal_patch_features` / `_extract_local_boundary_inputs` against the module's.

Random contexts (1 to 6 series, 1 to 7 variates, 2 to 2,600 steps; walks, waves, steps, constants, spikes, gaps, leading gaps,
scales from 1e-9 to 1e9) go through both; every tensor of the stage must be identical in every raw bit: the patch features
(`patches`, `frame_stats`, `ctx_valid`), the statistics of the last patch, the last observed value, the boundary inputs.

    python features_fuzz.py --device cuda --n 500 --seed 1
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import research  # noqa: E402
from fuzz import add_gaps, make_series, random_length  # noqa: E402
from parity import CKPT, load_module  # noqa: E402


def same(a, b):
    if a.shape != b.shape:
        return False
    if a.dtype == torch.bool:
        return bool(torch.equal(a, b))
    if a.dtype == torch.float64:
        return bool(
            torch.equal(
                a.contiguous().view(torch.int64), b.contiguous().view(torch.int64)
            )
        )
    return bool(
        torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--module", default=str(HERE / "basin_tiny_v2_pytorch.py"))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.6)
    ref = research.load_model(CKPT, device)
    mod = load_module(Path(args.module))
    model = mod.load_model(CKPT, device)
    rng = np.random.default_rng(args.seed)
    n_ok = n_bad = 0
    bad_names: dict = {}
    t0 = time.time()
    with torch.inference_mode():
        for i in range(args.n):
            n = random_length(rng)
            b = int(rng.integers(1, 7))
            v = int(rng.integers(1, 8))
            ctx = np.stack(
                [
                    np.stack([add_gaps(rng, make_series(rng, n)) for _ in range(v)])
                    for _ in range(b)
                ]
            )
            t = torch.from_numpy(ctx).to(device)
            (
                patches,
                frame_stats,
                ctx_valid,
                p_loc,
                p_scale,
                p_mase,
                p_last_val,
                xd,
                obs,
                diffs_full,
                both_full,
                n_enc,
            ) = ref._compute_causal_patch_features(t)
            f = model._patch_features(t)
            got = {
                "patches": torch.cat(
                    (f.val_causal, f.diff_causal, f.val_local, f.obs_f, f.frame_stats),
                    dim=-1,
                ),
                "frame_stats": f.frame_stats,
                "ctx_valid": f.ctx_valid,
                "p_loc": f.p_loc_c[..., -1:].expand_as(f.p_loc_c),
                "p_scale": f.p_scale_c[..., -1:].expand_as(f.p_scale_c),
                "p_mase": f.p_mase_c[..., -1:].expand_as(f.p_mase_c),
                "p_last_val": f.p_last_val,
                "xd": f.xd,
                "obs": f.obs,
                "diffs_full": f.diffs_full,
                "both_full": f.both_full,
            }
            want = {
                "patches": patches, "frame_stats": frame_stats, "ctx_valid": ctx_valid, "p_loc": p_loc,
                "p_scale": p_scale, "p_mase": p_mase, "p_last_val": p_last_val, "xd": xd, "obs": obs,
                "diffs_full": diffs_full, "both_full": both_full,
            }  # fmt: skip
            ok = f.n_enc == n_enc
            for name in want:
                if not same(got[name], want[name]):
                    ok = False
                    bad_names[name] = bad_names.get(name, 0) + 1
            # the boundary inputs of the single origin (the last patch), as the forecast uses them
            ori = torch.tensor([n_enc - 1], dtype=torch.long, device=device)
            anc_loc = p_loc.index_select(2, ori)
            anc_scale = p_scale.index_select(2, ori)
            anc_mase = p_mase.index_select(2, ori)
            anc_last = p_last_val.index_select(2, ori)
            u_ref, ratio_ref, _ = ref._extract_local_boundary_inputs(
                xd,
                obs,
                diffs_full,
                both_full,
                anc_last,
                anc_scale,
                anc_mase,
                (n_enc,),
                k_win=32,
            )
            u_mod, ratio_mod = model._boundary_inputs(
                f, f.p_last_val[..., -1:], f.p_scale_c[..., -1:], f.p_mase_c[..., -1:]
            )
            for name, a, bb in (
                ("u_loc", u_mod, u_ref),
                ("ratio_loc", ratio_mod, ratio_ref),
            ):
                if not same(a, bb):
                    ok = False
                    bad_names[name] = bad_names.get(name, 0) + 1
            # z_last as the forecast forms it
            z_ref = torch.asinh(
                ((anc_last - anc_loc) / anc_scale.clamp_min(1e-12)).clamp(-1e5, 1e5)
            ).float()
            if ok:
                n_ok += 1
            else:
                n_bad += 1
                if n_bad <= 5:
                    print(f"  case {i}: b={b} v={v} L={n} DIFFERS")
            del z_ref
    print(
        f"features fuzz on {device}: {n_ok} of {n_ok + n_bad} random inputs identical in every compared tensor, {n_bad} differ"
        f" ({time.time() - t0:.0f}s)"
    )
    if bad_names:
        print("  differing tensors:", bad_names)
    sys.exit(0 if n_bad == 0 else 1)


if __name__ == "__main__":
    main()
