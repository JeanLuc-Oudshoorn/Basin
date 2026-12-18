"""Unit tests of the Triton kernels of basin_tiny_triton.py against the pure PyTorch version, bit for bit, on the activations
of real forecast requests.

    python triton_unit.py lsum block            (WSL, NVIDIA GPU)
    python triton_unit.py all

lsum   the exact-order row sum against torch.sum for every row length / number of rows the kernels use
block  the blocks (time attention, group attention, feed-forward) of a forecast chained one after the other from the
       captured input of the first block, each block's output compared with the PyTorch block on the same request
       (the chain also exercises the residual add that is fused into the norm of the next block)

Each test captures the inputs and outputs of one part of the PyTorch model while it forecasts a set of requests, runs the
Triton replacement on the same inputs and compares the bits.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import requests_set  # noqa: E402
from parity import CKPT, load_module  # noqa: E402


def bits_equal(a: torch.Tensor, b: torch.Tensor) -> tuple[int, int]:
    """(number of elements whose bits differ, number of elements); NaN == NaN."""
    a, b = a.detach().contiguous(), b.detach().contiguous()
    assert a.shape == b.shape and a.dtype == b.dtype, (  # nosec B101 - test helper
        a.shape,
        b.shape,
        a.dtype,
        b.dtype,
    )
    ia = a.view(
        {
            torch.float32: torch.int32,
            torch.bfloat16: torch.int16,
            torch.float64: torch.int64,
        }[a.dtype]
    )
    ib = b.view(ia.dtype)
    bad = ia != ib
    if a.dtype.is_floating_point:
        bad &= ~(torch.isnan(a) & torch.isnan(b))
    return int(bad.sum()), a.numel()


class Capture:
    """Record (tag, args, result) of a method of the PyTorch model while it forecasts."""

    def __init__(self, clone: bool = True):
        self.calls = []
        self.clone = clone

    def wrap(self, obj, name, tag):
        orig = getattr(obj, name)

        def wrapped(*args, **kw):
            out = orig(*args, **kw)
            self.calls.append(
                (
                    tag,
                    tuple(
                        a.detach().clone() if (self.clone and torch.is_tensor(a)) else a
                        for a in args
                    ),
                    out,
                )
            )
            return out

        setattr(obj, name, wrapped)


def pick_requests(n: int):
    reqs = requests_set.load("parity")
    step = max(1, len(reqs) // n)
    return reqs[::step][:n]


def setup(device):
    pure = load_module(HERE / "basin_tiny_pytorch.py", "pure_under_test")
    tri = load_module(HERE / "basin_tiny_triton.py", "triton_under_test")
    model = pure.load_model(CKPT, device)
    tri._STREAM[0] = torch.cuda.current_stream().cuda_stream
    return pure, tri, model


def padded_bias(bias: torch.Tensor) -> torch.Tensor:
    """(R, 1, S, S) bf16 bias -> the same values as a view of a buffer whose key dimension is padded to 16 bytes."""
    r, _, s_len, _ = bias.shape
    buf = torch.empty(
        r, 1, s_len, (s_len + 7) // 8 * 8, dtype=bias.dtype, device=bias.device
    )
    buf[..., :s_len] = bias
    return buf[..., :s_len]


def test_lsum(args):
    """The exact-order row sum against torch.sum for the configurations the kernels use (the kernel sums two rows of a
    tensor that has `outputs` rows, so that torch picks the lane count of that many outputs)."""
    import triton.language as tl

    device = torch.device("cuda")
    pure, tri, model = setup(device)
    bad, total = [], 0
    for dtype in (torch.float32, torch.float64):
        for n in (
            4,
            8,
            16,
            20,
            32,
            40,
            56,
            64,
            96,
            100,
            112,
            124,
            128,
            132,
            160,
            192,
            224,
            256,
            384,
            512,
            1024,
            2048,
        ):
            for outputs in (2, 3, 4, 6, 8, 12, 16, 24, 48, 100):
                vec, lanes, chunks = tri.reduce_config(n, outputs)
                k_pad = 1
                while k_pad < chunks:
                    k_pad *= 2
                width = k_pad * lanes * (4 if vec else 1)
                x = (
                    torch.randn(outputs, n, dtype=torch.float64)
                    * 10.0 ** torch.randint(-2, 3, (outputs, 1))
                ).to(dtype)
                ref = x.to(device).sum(-1)[:2]
                xp = torch.zeros(2, width, dtype=dtype)
                xp[:, :n] = x[:2]
                got = torch.empty(2, dtype=dtype, device=device)
                tri._lsum_test_kernel[(1,)](
                    xp.to(device),
                    got,
                    R=2,
                    K=k_pad,
                    L=lanes,
                    VEC=vec,
                    N=width,
                    DT=tl.float32 if dtype == torch.float32 else tl.float64,
                    enable_fp_fusion=False,
                    num_warps=8,
                )
                nb, _ = bits_equal(got, ref)
                total += 1
                if nb:
                    bad.append((str(dtype)[6:], n, outputs, vec, lanes, k_pad))
    print(
        f"lsum: {total - len(bad)} of {total} (dtype, row length, outputs) cases bit-identical"
    )
    for b in bad[:20]:
        print("  differs:", b)
    return not bad


def chain_check(tri, model, device, calls_by_forecast, tw, gw, fw):
    """Each forecast's captured block calls (input of block 0, then the Triton blocks chained x2 + y) against the PyTorch blocks'
    outputs. Returns (blocks compared, blocks differing, forecasts whose v_first differs, shapes seen)."""
    n_blocks = len(model.blocks)
    bad_blocks, bad_v, total, shapes = 0, 0, 0, set()
    for calls in calls_by_forecast:
        x = calls[0][1][0].contiguous()
        b, v, s_len, d = x.shape
        grp = calls[0][1][6]
        n_enc = grp.n_enc
        m = b * v * s_len
        plan = tri.make_plan(b, v, n_enc, s_len - n_enc, device)
        cos, sin, mask, logn = calls[0][1][1:5]
        c = tri.SimpleNamespace(
            bias=padded_bias(mask).expand(b * v, 6, s_len, s_len),
            vbias=grp.vmask.expand(b * s_len, 6, v, v),
            cos=cos.reshape(s_len, 32).contiguous(),
            sin=sin.reshape(s_len, 32).contiguous(),
            ls=logn[0].reshape(m).contiguous(),
            cnt=grp.cnt,
            csm=grp.csm,
        )
        shapes.add((b, v, s_len))
        y = None
        for tag, call_args, out in calls[:n_blocks]:
            x, y = tri.block_forward(plan, tw[tag], gw.get(tag), fw[tag], c, x, y)
            got = (x + y.float().view_as(x)).contiguous()
            nb, n = bits_equal(got, out[0])
            total += 1
            if tag == 0:
                nv, _ = bits_equal(
                    plan.vfirst.view(b * v, s_len, 6, 64).transpose(1, 2), out[1]
                )
                bad_v += nv > 0
            if nb:
                bad_blocks += 1
                if bad_blocks <= 6:
                    print(
                        f"  block {tag} B={b} V={v} S={s_len}: {nb} of {n} values differ"
                    )
                break  # the later blocks of this forecast would start from a different input
    return total, bad_blocks, bad_v, shapes


def layer_weights(tri, model):
    tw = [tri.TimeAttnWeights(blk.time_attn, i) for i, blk in enumerate(model.blocks)]
    gw = {
        i: tri.GroupAttnWeights(blk.group_attn)
        for i, blk in enumerate(model.blocks)
        if blk.group_attn is not None
    }
    fw = [tri.FfnWeights(blk.ffn) for blk in model.blocks]
    return tw, gw, fw


def test_block(args):
    """The blocks of a forecast chained from the captured input of block 0 (x, then x2 + y of each block as the input of the
    next), each block's output against the PyTorch block's."""
    device = torch.device("cuda")
    pure, tri, model = setup(device)
    cap = Capture()
    n_blocks = len(model.blocks)
    for i, blk in enumerate(model.blocks):
        cap.wrap(blk, "forward", i)
    for name, ctx, cov in pick_requests(args.n):
        pure.forecast_one(model, device, ctx, cov)
    tw, gw, fw = layer_weights(tri, model)
    forecasts = [
        cap.calls[start : start + n_blocks]
        for start in range(0, len(cap.calls), n_blocks)
    ]
    total, bad_blocks, bad_v, shapes = chain_check(
        tri, model, device, forecasts, tw, gw, fw
    )
    print(
        f"block: {total - bad_blocks} of {total} block outputs bit-identical ({len(shapes)} shapes); v_first differing in {bad_v}"
    )
    return bad_blocks == 0 and bad_v == 0


def test_block_fuzz(args):
    """The same on random shapes: batches of 1 to 8 rows, 2 to 8 variates, 2 to 64 context patches (rows x tokens up to 1,024,
    the limit of the kernels), series with gaps, scale changes and masked variates."""
    import head_fuzz

    device = torch.device("cuda")
    pure, tri, model = setup(device)
    cap = Capture()
    n_blocks = len(model.blocks)
    for i, blk in enumerate(model.blocks):
        cap.wrap(blk, "forward", i)
    tw, gw, fw = layer_weights(tri, model)
    rng = np.random.default_rng(args.seed)
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16)
    bad_blocks, bad_v, total, shapes, runs = 0, 0, 0, set(), 0
    while runs < 4 * args.n:
        v = int(rng.integers(2, 9))
        b = int(rng.choice([1, 2, 2, 2, 3, 4, 6, 8]))
        max_enc = min(64, 1024 // (b * v) - 4)
        if max_enc < 2:
            continue
        n_enc = int(rng.integers(2, max_enc + 1))
        length = (
            n_enc * 32 - int(rng.integers(0, 32)) if rng.random() < 0.5 else n_enc * 32
        )
        if length < 33:
            continue
        x = head_fuzz.random_series(rng, b * v, length).reshape(b, v, length)
        gaps = rng.random((b, v, length)) < rng.choice([0.0, 0.0, 0.05, 0.3])
        x = np.where(gaps, np.nan, x).astype(np.float32)
        vm = None
        if rng.random() < 0.3:
            vm = rng.random((b, v)) > 0.25
            vm[:, 0] = True
            x[~vm] = np.nan
        runs += 1
        cap.calls.clear()
        with torch.inference_mode(), amp:
            model(torch.from_numpy(x).to(device), vm)
        calls = cap.calls[:n_blocks]
        if len(calls) < n_blocks:
            continue
        t, bb, bv, sh = chain_check(tri, model, device, [calls], tw, gw, fw)
        total += t
        bad_blocks += bb
        bad_v += bv
        shapes |= sh
    print(
        f"block fuzz: {total - bad_blocks} of {total} block outputs bit-identical ({len(shapes)} shapes); v_first differing in {bad_v}"
    )
    return bad_blocks == 0 and bad_v == 0


def strided_row(t: torch.Tensor) -> torch.Tensor:
    """t (B, ...) as row 0 of a (B, 2, ...) tensor, like the target-variate rows of the model (non-contiguous)."""
    big = torch.zeros((t.shape[0], 2, *t.shape[1:]), dtype=t.dtype, device=t.device)
    big[:, 0] = t
    return big[:, 0]


def test_trends(args):
    """The trend candidates (linear 32, damped linear 128, quadratic) with their hold-out gates."""
    device = torch.device("cuda")
    pure, tri, model = setup(device)
    sct = model.surgical_copy
    cap = Capture()
    cap.wrap(sct, "_compute_unchoked_trends", 0)
    for name, ctx, cov in pick_requests(args.n):
        pure.forecast_one(model, device, ctx, cov)
    bad, total, steps_seen = 0, 0, set()
    for _, (x, obs, loc, scale), out in cap.calls:
        if x.shape[1] < 64:  # shorter contexts run the PyTorch code
            continue
        got = tri.trends_forward(
            sct, strided_row(x), strided_row(obs), strided_row(loc), strided_row(scale)
        )
        names = ("paths", "conf", "valid")
        ok = True
        for nm, g, ref in zip(names, got, out):
            nb, n = (
                bits_equal(g, ref.contiguous())
                if g.dtype != torch.bool
                else (int((g != ref).sum()), g.numel())
            )
            if nb:
                ok = False
                if bad < 6:
                    print(
                        f"  steps={x.shape[1]} rows={x.shape[0]}: {nm}: {nb} of {n} differ"
                    )
        steps_seen.add(x.shape[1])
        total += 1
        bad += not ok
    print(
        f"trends: {total - bad} of {total} calls bit-identical ({len(steps_seen)} context lengths)"
    )
    return bad == 0


def random_trend_inputs(rng, rows: int, steps: int, device):
    """Rows of raw float64 values with gaps, trends, steps, constants, huge offsets and scales, all-missing rows."""
    x = torch.zeros(rows, steps, dtype=torch.float64)
    obs = torch.ones(rows, steps, dtype=torch.bool)
    for r in range(rows):
        kind = int(rng.integers(0, 9))
        scale = 10.0 ** float(rng.uniform(-8, 8))
        offset = float(rng.standard_normal()) * 10.0 ** float(rng.uniform(-3, 8))
        t = torch.arange(steps, dtype=torch.float64)
        if kind == 0:
            y = torch.cumsum(torch.from_numpy(rng.standard_normal(steps)), 0) * scale
        elif kind == 1:
            y = torch.from_numpy(rng.standard_normal(steps)) * scale
        elif kind == 2:
            y = (
                t * scale * float(rng.standard_normal())
                + torch.from_numpy(rng.standard_normal(steps)) * scale * 0.1
            )
        elif kind == 3:
            y = torch.full((steps,), 1.0, dtype=torch.float64) * scale
        elif kind == 4:
            y = (t > steps // 2).double() * scale
        elif kind == 5:
            y = (t / steps) ** 2 * scale * float(
                rng.standard_normal()
            ) + torch.from_numpy(rng.standard_normal(steps)) * scale * 0.01
        elif kind == 6:
            y = torch.sin(t / float(rng.uniform(2, 60))) * scale
        elif kind == 7:
            y = (
                torch.from_numpy(rng.standard_normal(steps))
                * scale
                * 10.0 ** torch.from_numpy(rng.uniform(-3, 3, steps))
            )
        else:
            y = torch.zeros(steps, dtype=torch.float64)
        x[r] = y + offset
        gap = float(rng.choice([0.0, 0.0, 0.05, 0.3, 0.9]))
        m = torch.from_numpy(rng.random(steps) >= gap)
        if rng.random() < 0.15:
            m[-int(rng.integers(1, 40)) :] = False  # the last values missing
        if rng.random() < 0.05:
            m[:] = False
        obs[r] = m
        x[r] = torch.where(m, x[r], torch.zeros((), dtype=torch.float64))
    loc = torch.where(
        obs.any(-1),
        (x * obs).sum(-1) / obs.sum(-1).clamp_min(1),
        torch.zeros(rows, dtype=torch.float64),
    )
    sc = (
        torch.where(obs, x - loc[:, None], torch.zeros((), dtype=torch.float64))
        .abs()
        .max(-1)
        .values
        * float(rng.uniform(0.1, 1.5))
    ).clamp_min(1e-12)
    return x.to(device), obs.to(device), loc.to(device), sc.to(device)


def test_trends_fuzz(args):
    """The trend stage on random series (wide dynamic range, gaps, constants, all-missing rows) against the PyTorch code."""
    import numpy as np

    device = torch.device("cuda")
    pure, tri, model = setup(device)
    sct = model.surgical_copy
    rng = np.random.default_rng(args.seed)
    bad, total = 0, 0
    for i in range(args.n * 25):
        steps = int(rng.choice([64, 96, 128, 160, 192, 256, 288, 512, 1024, 2048]))
        rows = int(rng.choice([1, 2, 2, 2, 3, 4, 6, 8]))
        x, obs, loc, sc = random_trend_inputs(rng, rows, steps, device)
        ref = sct._compute_unchoked_trends(x, obs, loc, sc)
        got = tri.trends_forward(sct, x, obs, loc, sc)
        ok = True
        for nm, g, r_ in zip(("paths", "conf", "valid"), got, ref):
            nb = (
                int((g != r_.contiguous()).sum())
                if g.dtype == torch.bool
                else bits_equal(g, r_.contiguous())[0]
            )
            if nb:
                ok = False
                if bad < 8:
                    print(
                        f"  case {i} steps={steps} rows={rows}: {nm}: {nb} values differ"
                    )
        total += 1
        bad += not ok
    print(f"trends fuzz: {total - bad} of {total} random cases bit-identical")
    return bad == 0


def deep_compare(a, b, path="out", bad=None):
    """Paths of the leaves of a and b (tensors, tuples, lists, namespaces, numbers) that are not bit-identical."""
    from types import SimpleNamespace

    bad = [] if bad is None else bad
    if torch.is_tensor(a):
        if not torch.is_tensor(b) or a.shape != b.shape or a.dtype != b.dtype:
            bad.append(
                f"{path}: {tuple(a.shape)} {a.dtype} vs {getattr(b, 'shape', None)} {getattr(b, 'dtype', None)}"
            )
        elif a.dtype == torch.bool or not a.dtype.is_floating_point:
            n = int((a != b).sum())
            if n:
                bad.append(f"{path}: {n} of {a.numel()} differ")
        else:
            n, tot = bits_equal(a, b)
            if n:
                bad.append(f"{path}: {n} of {tot} differ")
    elif isinstance(a, (tuple, list)):
        if len(a) != len(b):
            bad.append(f"{path}: length {len(a)} vs {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                deep_compare(x, y, f"{path}[{i}]", bad)
    elif isinstance(a, dict):
        for (
            k
        ) in b:  # the fields of the reference (the Triton dictionary may carry more)
            deep_compare(a[k], b[k], f"{path}[{k!r}]", bad)
    elif isinstance(a, SimpleNamespace):
        for k in vars(
            b
        ):  # the fields of the reference (the Triton namespace may carry more)
            deep_compare(getattr(a, k), getattr(b, k), f"{path}.{k}", bad)
    elif a != b and not (a != a and b != b):
        bad.append(f"{path}: {a} vs {b}")
    return bad


def test_stage(args, method):
    """One stage method of the copy/trend head: the Triton head against the PyTorch head on the captured arguments."""
    device = torch.device("cuda")
    pure, tri, model = setup(device)
    tmodel = tri.load_model(CKPT, device)
    sct, tsct = model.surgical_copy, tmodel.surgical_copy
    if method.startswith(
        "model."
    ):  # a method of the model rather than of the copy/trend head
        sct, tsct, method = model, tmodel, method[6:]
    cap = Capture(clone=False)
    cap.wrap(sct, method, 0)
    for name, ctx, cov in pick_requests(args.n):
        pure.forecast_one(model, device, ctx, cov)
    bad_calls, total = 0, 0
    for _, call_args, out in cap.calls:
        with torch.autocast(
            "cuda", dtype=torch.bfloat16
        ):  # the context of the forecast pipeline
            got = getattr(tsct, method)(*call_args)
        bad = deep_compare(got, out)
        total += 1
        if bad:
            bad_calls += 1
            if bad_calls <= 4:
                print(f"  call {total}: " + "; ".join(bad[:5]))
    print(f"{method}: {total - bad_calls} of {total} calls bit-identical")
    return bad_calls == 0


def test_pattern(args):
    """The pattern lookup (log-spaced windows, products, distances) against `_pattern_distances` of the PyTorch head."""
    device = torch.device("cuda")
    pure, tri, model = setup(device)
    sct = model.surgical_copy
    cap = Capture(clone=True)
    cap.wrap(sct, "_pattern_distances", 0)
    for name, ctx, cov in pick_requests(args.n):
        pure.forecast_one(model, device, ctx, cov)
    bad_calls, total = 0, 0
    for _, (y, obs_f), out in cap.calls:
        if y.shape[1] < 64:
            continue
        with torch.autocast("cuda", dtype=torch.bfloat16):
            got = tri.pattern_forward(sct, y, obs_f)
        names = ("relative", "extra", "level", "recent", "usable")
        bad = []
        for i, nm in enumerate(names):
            deep_compare(getattr(got, nm), out[i].contiguous(), nm, bad)
        total += 1
        if bad:
            bad_calls += 1
            if bad_calls <= 4:
                print(f"  rows={y.shape[0]} steps={y.shape[1]}: " + "; ".join(bad[:5]))
    print(f"pattern: {total - bad_calls} of {total} calls bit-identical")
    return bad_calls == 0


def _decode_triton(tri, tmodel, h_dec, z_last):
    """The Triton decode of decoder tokens h_dec (B, V, 1, 4, D) and last values z_last (B, V, 1)."""
    b, v = h_dec.shape[:2]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hlo = h_dec.reshape(-1, h_dec.shape[-1]).to(torch.bfloat16)
        return tri.decode_forward(tmodel, hlo, z_last, b, v)


def test_decode(args):
    """The decode of the head output into the 41 monotone quantiles (one kernel after the head's linear layers) on the decoder
    tokens and last values of real requests."""
    device = torch.device("cuda")
    pure, tri, model = setup(device)
    tmodel = tri.load_model(CKPT, device)
    cap = Capture(clone=False)
    cap.wrap(model, "_decode_asinh_quantiles", 0)
    for name, ctx, cov in pick_requests(args.n):
        pure.forecast_one(model, device, ctx, cov)
    bad_calls, total = 0, 0
    for _, (h_dec, z_last), out in cap.calls:
        got = _decode_triton(tri, tmodel, h_dec, z_last)
        bad = deep_compare(got, out[:, :, -1].contiguous())
        total += 1
        if bad:
            bad_calls += 1
            if bad_calls <= 4:
                print(f"  call {total}: " + "; ".join(bad[:5]))
    print(f"decode: {total - bad_calls} of {total} calls bit-identical")
    return bad_calls == 0


def test_decode_fuzz(args):
    """The decode on random decoder tokens whose scale ranges from tiny to huge (logits far into both tails of the softplus,
    sigmoid saturated), random last values and batch / variate counts."""
    device = torch.device("cuda")
    pure, tri, model = setup(device)
    tmodel = tri.load_model(CKPT, device)
    rng = np.random.default_rng(args.seed)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    bad_calls, total = 0, 0
    for _ in range(25 * args.n):
        b = int(rng.choice([1, 1, 2, 3, 5, 8]))
        v = int(rng.integers(2, 9))
        scale = float(10 ** rng.uniform(-2.5, 2.0))
        h = (torch.randn(b, v, 1, 4, 384, generator=gen) * scale).to(device)
        z = (
            torch.randn(b, v, 1, generator=gen) * 10 ** float(rng.uniform(-2, 1.5))
        ).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            want = model._decode_asinh_quantiles(h, z)[:, :, -1].contiguous()
        got = _decode_triton(tri, tmodel, h, z)
        bad = deep_compare(got, want)
        total += 1
        if bad:
            bad_calls += 1
            if bad_calls <= 4:
                print(f"  b={b} v={v} scale={scale:.3g}: " + "; ".join(bad[:5]))
    print(f"decode_fuzz: {total - bad_calls} of {total} calls bit-identical")
    return bad_calls == 0


def test_prelude(args):
    """The prelude kernels (attention bias, length scale, counts, clock table, token matrix) against the PyTorch operations they
    replace, on random validity masks (all-invalid rows, padding at the start, gaps) and shapes."""
    import math

    device = torch.device("cuda")
    pure, tri, model = setup(device)
    rng = np.random.default_rng(args.seed)
    hp = model.n_out_patches
    d = model.cfg.d_model
    ref = float(model.cfg.logn_ref_time)
    inv_ref = float(np.float32(1.0) / np.float32(ref))
    inv_lref = float(np.float32(1.0) / np.float32(math.log(ref)))
    bad_calls, total = 0, 0
    for _ in range(10 * args.n):
        b = int(rng.choice([1, 2, 3, 8]))
        v = int(rng.integers(2, 7))
        n_enc = int(rng.integers(2, 65))
        mode = int(rng.integers(0, 5))
        if mode == 0:
            valid_np = rng.random((b, v, n_enc)) < rng.choice([0.0, 0.1, 0.5, 0.9, 1.0])
        elif mode == 1:  # padding at the start
            valid_np = np.ones((b, v, n_enc), bool)
            for i in range(b):
                for j in range(v):
                    valid_np[i, j, : int(rng.integers(0, n_enc + 1))] = False
        else:
            valid_np = np.ones((b, v, n_enc), bool)
        valid = torch.from_numpy(valid_np).to(device)
        stat = model._static_for(b, v, n_enc, None, device)
        plan = stat.plan
        s, rows = n_enc + hp, b * v
        # the PyTorch operations of the forward
        key_valid = torch.cat((valid.view(rows, 1, 1, n_enc), stat.ones_dec), dim=-1)
        want_bias = pure._padded_bias_buffer(rows, s, model.ld, device)
        torch.where(key_valid | plan.diag, plan.static_bias, model.ninf, out=want_bias)
        cum_valid = valid.float().cumsum(dim=-1).clamp_min(1.0)
        n_eff = cum_valid.index_select(2, plan.full_idx)
        want_ls = (
            (1.0 + torch.log(n_eff / ref) / math.log(ref))
            .clamp(0.5, 2.0)
            .reshape(rows * s)
        )
        m_ctx = valid.float()[..., None]
        want_cnt = m_ctx.cumsum(dim=2).clamp_min(1.0)
        want_csm = plan.cs * m_ctx[None, ..., None]
        # the kernel
        bias = pure._padded_bias_buffer(rows, s, model.ld, device)
        ls = torch.empty(rows * s, dtype=torch.float32, device=device)
        cnt = torch.empty((b, v, n_enc), dtype=torch.float32, device=device)
        csm = torch.empty((2, b, v, n_enc, 32), dtype=torch.float32, device=device)
        k = tri._kernel(tri._k_masks, 4, 2, BS=tri._next_pow2(s), BI=16)
        k(
            (rows, tri._cdiv(s, 16)),
            valid.view(torch.uint8),
            plan.cs,
            bias,
            ls,
            cnt,
            csm,
            rows,
            s,
            n_enc,
            bias.stride(0),
            bias.stride(2),
            inv_ref,
            inv_lref,
        )
        bad = []
        deep_compare(bias, want_bias, "bias", bad)
        deep_compare(ls, want_ls, "ls", bad)
        deep_compare(cnt, want_cnt.squeeze(-1), "cnt", bad)
        deep_compare(
            csm.view(2, b, v, n_enc, 1, 32),
            want_csm.view(2, b, v, n_enc, 1, 32),
            "csm",
            bad,
        )
        # the token matrix; the encoder values span the float range, some origin summaries are bf16 subnormal
        xe = (
            torch.randn(b, v, n_enc, d, device=device)
            * torch.exp2(
                torch.randint(-20, 20, (b, v, n_enc, 1), device=device).float()
            )
        ).to(torch.bfloat16)
        ori = torch.randn(b, v, 1, d, device=device)
        ori = (
            ori * torch.where(torch.rand(b, v, 1, 1, device=device) < 0.3, 1e-38, 1.0)
        ).to(torch.bfloat16)
        want_x = torch.cat(
            [
                xe + stat.role_emb[:, :, None, :],
                (stat.x_dec_base + 0.25 * ori[:, :, :, None, :]).reshape(b, v, hp, d),
            ],
            dim=2,
        )
        x = torch.empty((b, v, s, d), dtype=torch.float32, device=device)
        tri._kernel(tri._k_embed, 4, 2, HP=hp)(
            (rows, s), xe, stat.role_emb, ori, stat.x_dec_base, x, n_enc, s
        )
        deep_compare(x, want_x, "x", bad)
        total += 1
        if bad:
            bad_calls += 1
            if bad_calls <= 4:
                print(f"  b={b} v={v} n_enc={n_enc} mode={mode}: " + "; ".join(bad[:5]))
    print(f"prelude: {total - bad_calls} of {total} cases bit-identical")
    return bad_calls == 0


def test_features_fuzz(args):
    """The features stage (causal per-patch statistics in float64, patch features) on random contexts: 1 to 8 rows, 1 to 8 variates,
    2 to 2,600 steps (the longest are cut to 2,048), gaps, NaN blocks, wide dynamic range, scale changes."""
    import head_fuzz

    device = torch.device("cuda")
    pure, tri, model = setup(device)
    tmodel = tri.load_model(CKPT, device)
    rng = np.random.default_rng(args.seed)
    amp = torch.amp.autocast("cuda", dtype=torch.bfloat16)
    bad_calls, total = 0, 0
    for _ in range(10 * args.n):
        b = int(rng.choice([1, 2, 2, 3, 4, 8]))
        v = int(rng.integers(1, 9))
        length = int(
            rng.choice(
                [
                    2,
                    5,
                    31,
                    33,
                    64,
                    100,
                    128,
                    129,
                    255,
                    256,
                    500,
                    1024,
                    2047,
                    2600,
                    rng.integers(2, 2600),
                ]
            )
        )
        x = head_fuzz.random_series(rng, b * v, length).reshape(b, v, length)
        gaps = rng.random((b, v, length)) < rng.choice([0.0, 0.0, 0.02, 0.3, 0.9])
        x = np.where(gaps, np.nan, x).astype(np.float32)
        if rng.random() < 0.2:
            x[..., : int(rng.integers(0, length))] = np.nan
        ctx = torch.from_numpy(x).to(device)
        with torch.inference_mode(), amp:
            want = model._compute_causal_patch_features(ctx)
            got = tri.features_forward(tmodel, ctx)
        bad = deep_compare(got, want)
        total += 1
        if bad:
            bad_calls += 1
            if bad_calls <= 4:
                print(f"  b={b} v={v} L={length}: " + "; ".join(bad[:4]))
    print(
        f"features fuzz: {total - bad_calls} of {total} random contexts bit-identical"
    )
    return bad_calls == 0


TESTS = {
    "lsum": test_lsum,
    "block": test_block,
    "trends": test_trends,
    "trends_fuzz": test_trends_fuzz,
    "pattern": test_pattern,
    "decode": test_decode,
    "decode_fuzz": test_decode_fuzz,
    "prelude": test_prelude,
    "block_fuzz": test_block_fuzz,
    "features_fuzz": test_features_fuzz,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tests", nargs="+")
    ap.add_argument(
        "--n",
        type=int,
        default=40,
        help="requests per test (the fuzz tests run 25 times this many cases)",
    )
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.4)
    names = list(TESTS) if args.tests == ["all"] else args.tests
    ok = True
    for name in names:
        if name.startswith("stage:"):
            ok &= bool(test_stage(args, name[6:]))
        else:
            ok &= bool(TESTS[name](args))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
