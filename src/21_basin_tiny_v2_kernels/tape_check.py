"""Does the tape-compiled Triton model give the very bits of the pure model, and how big is the plan?

Every request is run three times (the first run builds the caches of its shape, the second records and compiles, the third
replays) and the replayed forecast is compared, raw bits, with the pure model's.

    python tape_check.py [--set parity] [--n 40] [--time]
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import requests_set  # noqa: E402
from parity import CKPT, load_module  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", default=str(HERE / "basin_tiny_v2_triton.py"))
    ap.add_argument("--set", default="parity")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--mem", action="store_true")
    ap.add_argument("--sections", nargs="*", default=[])
    ap.add_argument(
        "--show", action="store_true", help="print the replay source of the first plan"
    )
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.6)
    dev = torch.device("cuda")
    tri = load_module(Path(args.module), "m215_tri_tape")
    pure = tri.pt
    m_tri = tri.load_model(CKPT, dev)
    m_pure = pure.load_model(CKPT, dev)
    reqs = requests_set.load(args.set)[:: args.stride][: args.n]
    bad = 0
    stats = []
    t_compile = 0.0
    for name, ctx, cov in reqs:
        torch.cuda.reset_peak_memory_stats()
        want = pure.forecast_one(m_pure, dev, ctx, cov)
        peak_pure = torch.cuda.max_memory_allocated() / 2**20
        torch.cuda.reset_peak_memory_stats()
        tri.forecast_one(m_tri, dev, ctx, cov)
        t0 = time.time()
        tri.forecast_one(m_tri, dev, ctx, cov)
        t_compile += time.time() - t0
        peak_compile = torch.cuda.max_memory_allocated() / 2**20
        got = tri.forecast_one(m_tri, dev, ctx, cov)
        if args.mem:
            print(
                f"{name[:30]:30s} L={len(ctx):5d} K={0 if cov is None else cov.shape[0]} pure peak {peak_pure:7.0f} MB  trace+compile peak {peak_compile:7.0f} MB  now {torch.cuda.memory_allocated() / 2**20:7.0f} MB"
            )
        same = np.array_equal(got.view(np.int32), want.view(np.int32))
        bad += not same
        plans = [p for p in m_tri._plans.values() if not isinstance(p, str)]
        if not same:
            print(f"DIFFERENT: {name}")
        stats.append(plans[-1] if plans else None)
    ok = len(reqs) - bad
    print(
        f"{ok} of {len(reqs)} forecasts identical in every raw bit (compile + check of a new shape: {t_compile / len(reqs):.2f} s each)"
    )
    from collections import Counter

    print(
        "plans by kind:",
        dict(Counter(getattr(m_tri, "compile_log", []))),
        "errors:",
        getattr(m_tri, "compile_errors", [])[:3],
    )
    if hasattr(m_tri, "graph_stats"):  # the graph module: what its graphs did
        print(
            "graphs:",
            m_tri.graph_stats,
            "failures:",
            dict(list(m_tri.graph_failures.items())[:3]),
        )
    last = [p for p in m_tri._plans.values() if not isinstance(p, str)]
    if last:
        p = last[-1]
        print(
            f"last plan: {p.n_ops} traced ops -> {p.n_live} replayed ({p.n_const} constant, {p.n_views} views, {p.n_dead} dead); groups {p.stats.get('groups')} holding {p.stats.get('ops_in_groups')} ops"
        )
        print(
            "items by section:",
            dict(sorted(p.stats.get("by_section", {}).items(), key=lambda kv: -kv[1])),
        )
        for sec in args.sections:
            seq = [n for sname, n in p.stats.get("seq", []) if sname == sec]
            print(f"section {sec} ({len(seq)} items):", " ".join(seq[:60]))
        by = sorted(p.stats.get("by_op", {}).items(), key=lambda kv: -kv[1])
        print(
            "unfused operations:",
            ", ".join(f"{k.replace('aten.', '')} {v}" for k, v in by[:40]),
        )
        if args.show:
            print(p.source[:6000])
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
