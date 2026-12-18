"""Find the summation order of torch's CUDA `x.pow(2).mean(-1)` for rows of 384 float32 values."""

import numpy as np
import torch

torch.cuda.set_per_process_memory_fraction(0.4)
dev = torch.device("cuda")
f32 = np.float32
rng = np.random.default_rng(0)


def tree_lanes(v, order="asc"):
    # v: (rows, L) lane values -> (rows,), shuffle-down tree: offset 1,2,4,... (asc) or L/2,...,1 (desc)
    v = v.copy()
    L = v.shape[1]
    offs = [1 << i for i in range(int(np.log2(L)))]
    if order == "desc":
        offs = offs[::-1]
    for o in offs:
        # lane i gets v[i] + v[i+o] (lanes beyond the end add 0 in effect: only lane 0 is read)
        shifted = np.zeros_like(v)
        shifted[:, : L - o] = v[:, o:]
        v = (v + shifted).astype(f32)
    return v[:, 0]


def cand_vec(q, lanes, vec=4, tree="asc", combine="seq"):
    rows, n = q.shape
    chunks = n // vec  # vectors per row
    acc = np.zeros((rows, lanes, vec), dtype=f32)
    # vector idx = lane + lanes*k
    for k in range(-(-chunks // lanes)):
        idx = np.arange(lanes) + lanes * k
        ok = idx < chunks
        for j in range(vec):
            vals = np.zeros((rows, lanes), dtype=f32)
            vals[:, ok] = q[:, idx[ok] * vec + j]
            acc[:, :, j] = (acc[:, :, j] + vals).astype(f32)
    if combine == "seq":
        v = acc[:, :, 0]
        for j in range(1, vec):
            v = (v + acc[:, :, j]).astype(f32)
    else:  # pairwise
        v = (
            (acc[:, :, 0] + acc[:, :, 1]).astype(f32)
            + (acc[:, :, 2] + acc[:, :, 3]).astype(f32)
        ).astype(f32)
    return tree_lanes(v, tree)


def cand_scalar(q, lanes, vt0=4, tree="asc"):
    rows, n = q.shape
    acc = np.zeros((rows, lanes, vt0), dtype=f32)
    stride = lanes
    # thread idx = lane; loop idx += stride*vt0 over full groups, then tail
    idx = np.arange(lanes)
    base = idx.copy()
    while True:
        full = base + (vt0 - 1) * stride < n
        if not full.any():
            break
        for i in range(vt0):
            pos = base + i * stride
            vals = np.where(
                (pos < n)[None, :] & full[None, :], q[:, np.minimum(pos, n - 1)], 0
            ).astype(f32)
            acc[:, :, i] = (acc[:, :, i] + vals).astype(f32)
        base = np.where(full, base + stride * vt0, base + 10**9)
    # tail
    base = np.where(base >= 10**9, np.arange(lanes) + 0, base)
    return None


for rows in (24, 48, 200):
    x = (
        rng.standard_normal((rows, 384)) * rng.choice([0.1, 1.0, 10.0], size=(rows, 1))
    ).astype(f32)
    xt = torch.from_numpy(x).to(dev)
    ref = xt.pow(2).mean(-1).cpu().numpy()
    q = (x * x).astype(f32)
    fac = f32(1) / f32(384)
    print(f"rows={rows}")
    for lanes in (32, 64):
        for tree in ("asc", "desc"):
            for comb in ("seq", "pair"):
                s = cand_vec(q, lanes, 4, tree, comb)
                got = (s * fac).astype(f32)
                print(
                    f"  vec4 lanes={lanes} tree={tree} combine={comb}: {np.sum(got.view(np.uint32) == ref.view(np.uint32))}/{rows} rows equal"
                )
