"""Unit tests of the Triton kernels of basin_tiny_triton.py against the pure PyTorch version, bit for bit, on the activations
of real forecast requests.

    python triton_unit.py ffn            (WSL, NVIDIA GPU)
    python triton_unit.py all

Each test captures the inputs and outputs of one part of the PyTorch model while it forecasts a set of requests, runs the
Triton replacement on the same inputs and compares the bits. A part is only used by the Triton model when its test passes.
"""

import argparse
import sys
from pathlib import Path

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
    """Record (call index, args, result) of a method of the PyTorch model while it forecasts."""

    def __init__(self):
        self.calls = []

    def wrap(self, obj, name, tag):
        orig = getattr(obj, name)

        def wrapped(*args, **kw):
            out = orig(*args, **kw)
            self.calls.append(
                (
                    tag,
                    tuple(
                        a.detach().clone() if torch.is_tensor(a) else a for a in args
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
    return pure, tri, model


def test_ffn(args):
    device = torch.device("cuda")
    pure, tri, model = setup(device)
    tri._STREAM[0] = torch.cuda.current_stream().cuda_stream
    cap = Capture()
    for i, blk in enumerate(model.blocks):
        cap.wrap(blk.ffn, "forward", i)
    for name, ctx, cov in pick_requests(args.n):
        pure.forecast_one(model, device, ctx, cov)
    bad_calls, total, shapes = 0, 0, set()
    for tag, call_args, out in cap.calls:
        x = call_args[0]
        flat = x.reshape(-1, 384)
        got = tri.ffn_forward(flat, model.blocks[tag].ffn).view_as(out)
        nb, n = bits_equal(got, out)
        shapes.add(flat.shape[0])
        total += 1
        if nb:
            bad_calls += 1
            if bad_calls <= 5:
                print(f"  layer {tag} M={flat.shape[0]}: {nb} of {n} values differ")
    print(
        f"ffn: {total - bad_calls} of {total} calls bit-identical ({len(shapes)} different row counts)"
    )
    return bad_calls == 0


def test_ffn_stages(args):
    """Where does a differing FFN call first differ: the norm statistic, the up-projection with SwiGLU, or the down-projection?"""
    import torch.nn.functional as F

    device = torch.device("cuda")
    pure, tri, model = setup(device)
    tri._STREAM[0] = torch.cuda.current_stream().cuda_stream
    cap = Capture()
    for i, blk in enumerate(model.blocks):
        cap.wrap(blk.ffn, "forward", i)
    for name, ctx, cov in pick_requests(args.n):
        pure.forecast_one(model, device, ctx, cov)
    counts = {"rstd": 0, "sw": 0, "down": 0, "calls": 0}
    shown = 0
    for tag, call_args, out in cap.calls:
        ffn = model.blocks[tag].ffn
        x = call_args[0].reshape(-1, 384)
        m = x.shape[0]
        # 1. statistic
        ref_r = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + ffn.eps).squeeze(-1)
        got_r = torch.empty(m, dtype=torch.float32, device=device)
        tri._kernel(tri._k_rstd_test, 4, 3, BM=16)(
            (triton_cdiv(m, 16),), x, got_r, m, ffn.eps
        )
        nb_r, _ = bits_equal(got_r, ref_r)
        # 2. up + swiglu
        h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + ffn.eps)
        gate, up = F.linear(pure._mul_to(h, ffn.norm_w, ffn.ld), ffn.w12_w).chunk(
            2, dim=-1
        )
        sw_ref = gate * F.silu(up)
        sw = torch.empty((m, 992), dtype=torch.bfloat16, device=device)
        tri._kernel(tri._k_ffn_up, 4, 3, BM=16, BN=32, BK=64)(
            (triton_cdiv(m, 16), 31), x, ffn.norm_w, ffn.w12_w, sw, m, ffn.eps
        )
        nb_s, _ = bits_equal(sw, sw_ref.contiguous())
        # 3. down from the reference swiglu output
        y_ref = x + F.linear(sw_ref.contiguous(), ffn.w3_w)
        y = torch.empty_like(x)
        tri._kernel(
            tri._k_ffn_down, 4, 3, SPLITK=tri._splitk_rows(m), BM=16, BN=32, BK=32
        )((triton_cdiv(m, 16), 12), sw_ref.contiguous(), ffn.w3_w, x, y, m)
        nb_d, _ = bits_equal(y, y_ref)
        counts["calls"] += 1
        counts["rstd"] += nb_r > 0
        counts["sw"] += nb_s > 0
        counts["down"] += nb_d > 0
        if (nb_r or nb_s or nb_d) and shown < 8:
            shown += 1
            print(f"  layer {tag} M={m}: rstd {nb_r}, sw {nb_s}, down {nb_d}")
    print("ffn stages:", counts)
    return counts["rstd"] + counts["sw"] + counts["down"] == 0


def triton_cdiv(a, b):
    return -(-a // b)


def padded_bias(bias: torch.Tensor) -> torch.Tensor:
    """(R, 1, S, S) bf16 bias -> the same values as a view of a buffer whose key dimension is padded to 16 bytes."""
    r, _, s_len, _ = bias.shape
    buf = torch.empty(
        r, 1, s_len, (s_len + 7) // 8 * 8, dtype=bias.dtype, device=bias.device
    )
    buf[..., :s_len] = bias
    return buf[..., :s_len]


def test_tattn(args):
    """The whole time-attention layer: norm + projection, q/k/v preparation, attention, gated output projection + residual."""
    device = torch.device("cuda")
    pure, tri, model = setup(device)
    tri._STREAM[0] = torch.cuda.current_stream().cuda_stream
    cap = Capture()
    for i, blk in enumerate(model.blocks):
        cap.wrap(blk.time_attn, "forward", i)
    for name, ctx, cov in pick_requests(args.n):
        pure.forecast_one(model, device, ctx, cov)
    weights = [
        tri.TimeAttnWeights(blk.time_attn, i) for i, blk in enumerate(model.blocks)
    ]
    bad_calls, bad_v, total = 0, 0, 0
    for tag, call_args, out in cap.calls:
        x, cos, sin, mask, logn, v_first_in = call_args[:6]
        x_ref, vf_ref = out
        r, s_len, d = x.shape
        m = r * s_len
        w = weights[tag]
        vfirst = torch.empty((m, 384), dtype=torch.bfloat16, device=device)
        if not w.layer0:
            vfirst.copy_(v_first_in.transpose(1, 2).reshape(m, 384))
        bias = padded_bias(mask).expand(r, 6, s_len, s_len)
        got = tri.time_attn_forward(
            w,
            x.reshape(m, d),
            bias,
            cos.reshape(s_len, 32).contiguous(),
            sin.reshape(s_len, 32).contiguous(),
            logn[0].reshape(m).contiguous(),
            vfirst,
            s_len,
        )
        nb, n = bits_equal(got.view_as(x_ref), x_ref)
        total += 1
        if w.layer0:
            nv, _ = bits_equal(vfirst.view(r, s_len, 6, 64).transpose(1, 2), vf_ref)
            bad_v += nv > 0
        if nb:
            bad_calls += 1
            if bad_calls <= 5:
                print(f"  layer {tag} R={r} S={s_len}: {nb} of {n} values differ")
    print(
        f"tattn: {total - bad_calls} of {total} calls bit-identical; layer-0 v_first differing in {bad_v} calls"
    )
    return bad_calls == 0 and bad_v == 0


def test_gattn(args):
    """The whole group-attention layer (phase, norm + projection, q/k rotation, attention over the variates, gated output)."""
    device = torch.device("cuda")
    pure, tri, model = setup(device)
    tri._STREAM[0] = torch.cuda.current_stream().cuda_stream
    cap = Capture()
    for i, blk in enumerate(model.blocks):
        if blk.group_attn is not None:
            cap.wrap(blk.group_attn, "forward", i)
    for name, ctx, cov in pick_requests(args.n):
        pure.forecast_one(model, device, ctx, cov)
    weights = {
        i: tri.GroupAttnWeights(blk.group_attn)
        for i, blk in enumerate(model.blocks)
        if blk.group_attn is not None
    }
    bad_calls, total, shapes = 0, 0, set()
    for tag, call_args, out in cap.calls:
        x, grp = call_args[:2]
        b, v, s_len, d = x.shape
        got = tri.group_attn_forward(
            weights[tag], x.contiguous(), grp.n_enc, grp.cnt, grp.csm, grp.vmask
        )
        nb, n = bits_equal(got, out)
        shapes.add((b, v, s_len))
        total += 1
        if nb:
            bad_calls += 1
            if bad_calls <= 5:
                print(f"  layer {tag} B={b} V={v} S={s_len}: {nb} of {n} values differ")
    print(
        f"gattn: {total - bad_calls} of {total} calls bit-identical ({len(shapes)} different shapes)"
    )
    return bad_calls == 0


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


TESTS = {
    "lsum": test_lsum,
    "ffn": test_ffn,
    "ffn_stages": test_ffn_stages,
    "tattn": test_tattn,
    "gattn": test_gattn,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tests", nargs="+")
    ap.add_argument("--n", type=int, default=40, help="requests per test")
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.4)
    names = list(TESTS) if args.tests == ["all"] else args.tests
    ok = True
    for name in names:
        ok &= bool(TESTS[name](args))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
