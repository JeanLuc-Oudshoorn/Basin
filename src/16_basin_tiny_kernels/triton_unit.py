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
    tw = [tri.TimeAttnWeights(blk.time_attn, i) for i, blk in enumerate(model.blocks)]
    gw = {
        i: tri.GroupAttnWeights(blk.group_attn)
        for i, blk in enumerate(model.blocks)
        if blk.group_attn is not None
    }
    fw = [tri.FfnWeights(blk.ffn) for blk in model.blocks]
    bad_blocks, bad_v, total, shapes = 0, 0, 0, set()
    for start in range(0, len(cap.calls), n_blocks):
        calls = cap.calls[start : start + n_blocks]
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
        for tag, call_args, out in calls:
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
    print(
        f"block: {total - bad_blocks} of {total} block outputs bit-identical ({len(shapes)} shapes); v_first differing in {bad_v}"
    )
    return bad_blocks == 0 and bad_v == 0


TESTS = {
    "lsum": test_lsum,
    "block": test_block,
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
