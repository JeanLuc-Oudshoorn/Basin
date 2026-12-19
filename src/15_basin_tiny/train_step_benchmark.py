"""Training-step throughput of the Basin-Tiny design (model_v9) at 30M and ~220M parameters.

Random-walk batches shaped like train_v9.py's (B series x V variates x 2048 steps, 4 forecast
origins per series), bf16 autocast, v9_multi_origin_loss, clip 1.0, fused AdamW, EMA update.
Only time and memory are meaningful. Used to compare GPUs for a larger model
(docs/model_training/GPU_CHOICE_220M_2026-12-19.md). No training job may be on the GPU.

    python src/15_basin_tiny/train_step_benchmark.py . --mem-gb 10.5 --out bench.json
    python src/15_basin_tiny/train_step_benchmark.py . --profile --batches 16x1,32x1,16x3 --steps 10

--profile adds the GPU busy time per step (torch.profiler; inflated when the profiler slows the GPU),
the number of kernel launches and of host-device synchronisation calls.
"""

import argparse
import json
import sys
import time
from dataclasses import fields

import torch

ap = argparse.ArgumentParser()
ap.add_argument("root", help="repository root")
ap.add_argument("--mem-gb", type=float, default=None)
ap.add_argument("--out", default=None)
ap.add_argument("--steps", type=int, default=20)
ap.add_argument("--only", default=None)
ap.add_argument("--profile", action="store_true")
ap.add_argument("--batches", default=None)
args = ap.parse_args()
sys.path.insert(0, f"{args.root}/src/15_basin_tiny")
from model_v9 import BasinNextV9, BasinNextV9Config, v9_multi_origin_loss  # noqa: E402

dev = torch.device("cuda")
if args.mem_gb:
    torch.cuda.set_per_process_memory_fraction(
        args.mem_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory
    )
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

base = json.load(open(f"{args.root}/results/basin_tiny_release/basin-tiny/config.json"))
names = {f.name for f in fields(BasinNextV9Config)}
base = {
    k: (tuple(v) if isinstance(v, list) else v) for k, v in base.items() if k in names
}
SIZES = {
    "tiny 384x12 (released)": {},
    "220M 1024x13": dict(d_model=1024, num_heads=16, d_ff=2752, num_layers=13),
}
# (series per batch, variates); 2048-step context, 4 origins as in train_v9 for long contexts
BATCHES = [(16, 1), (32, 1), (16, 3), (32, 3), (96, 1), (64, 3)]
if args.batches:
    BATCHES = [tuple(int(x) for x in b.split("x")) for b in args.batches.split(",")]
ORIGINS = [4, 24, 44, 64]
P, H, L = 32, 112, 2048


def run(name, over, b, v):
    torch.manual_seed(0)
    cfg = BasinNextV9Config(**{**base, **over})
    model = BasinNextV9(cfg).to(dev).train()
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), fused=True)
    ema = [p.detach().clone() for p in model.parameters()]
    full = torch.randn(b, v, L + H, device=dev).cumsum(-1)
    ctx = full[:, :, :L].contiguous()
    futs = torch.stack([full[:, :, s * P : s * P + H] for s in ORIGINS], 2).contiguous()
    roles = torch.ones(b, v, dtype=torch.long, device=dev)
    roles[:, 0] = 0
    vmask = torch.ones(b, v, dtype=torch.bool, device=dev)

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(ctx, roles=roles, var_mask=vmask, origins=ORIGINS)
            loss, _ = v9_multi_origin_loss(
                out, futs, roles, vmask, model.dense_levels, model.dense_med_idx
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema, list(model.parameters()), 1e-3)
        return loss

    row = dict(model=name, params_m=round(n_par / 1e6, 1), series=b, variates=v)
    try:
        for _ in range(3):
            step()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        for _ in range(args.steps):
            loss = step().detach()
        float(loss)
        torch.cuda.synchronize()
        s = (time.perf_counter() - t) / args.steps
        row.update(
            ms_per_step=round(1000 * s, 1),
            series_per_s=round(b / s, 1),
            peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
        )
        if args.profile:
            from torch.profiler import ProfilerActivity, profile

            with profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
            ) as prof:
                for _ in range(5):
                    step()
                torch.cuda.synchronize()
            ev = prof.key_averages()
            gpu_us = sum(e.self_device_time_total for e in ev) / 5
            syncs = (
                sum(
                    e.count
                    for e in ev
                    if e.key
                    in (
                        "cudaStreamSynchronize",
                        "cudaDeviceSynchronize",
                        "cudaMemcpyAsync",
                        "aten::item",
                        "aten::_local_scalar_dense",
                    )
                )
                / 5
            )
            launches = (
                sum(
                    e.count
                    for e in ev
                    if e.key
                    in (
                        "cudaLaunchKernel",
                        "cuLaunchKernel",
                        "cudaLaunchKernelExC",
                        "cuLaunchKernelEx",
                    )
                )
                / 5
            )
            row.update(
                gpu_busy_ms=round(gpu_us / 1000, 1),
                launches_per_step=round(launches),
                sync_like_calls_per_step=round(syncs),
            )
    except torch.OutOfMemoryError:
        row["error"] = "out of memory"
    torch.cuda.empty_cache()
    return row


rows = []
print(torch.cuda.get_device_name(0), torch.__version__, flush=True)
for name, over in SIZES.items():
    if args.only and args.only not in name:
        continue
    for b, v in BATCHES:
        r = run(name, over, b, v)
        rows.append(r)
        print(json.dumps(r), flush=True)
if args.out:
    json.dump(
        dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, rows=rows),
        open(args.out, "w"),
        indent=1,
    )
