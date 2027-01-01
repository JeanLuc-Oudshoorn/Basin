"""Recursive FPRev reconstruction of MKL's float32 summation tree along K for F.linear(x[M,K], w[N,K]).
usage: fprev2.py K M N [K M N ...]   prints the spine structure as nested runs."""

import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(int(os.environ.get("NT", "6")))
BIG = np.float32(2.0**100)


def make_probe(K, M, N):
    w = torch.ones(N, K)

    def sizes(anchor, js):
        out = np.zeros(len(js), np.int64)
        for s in range(0, len(js), M):
            part = js[s : s + M]
            x = np.ones((M, K), np.float32)
            r = np.arange(len(part))
            x[r, anchor] = BIG
            x[r, part] = -BIG
            y = F.linear(torch.from_numpy(x), w).numpy()[: len(part), 0]
            out[s : s + len(part)] = np.rint(K - y).astype(np.int64)
        return out

    return sizes


def reconstruct(sizes, leaves):
    """returns nested: ('spine', anchor, [(size, subtree), ...]) ; leaf = int"""
    if len(leaves) == 1:
        return leaves[0]
    anchor = leaves[0]
    rest = np.array(leaves[1:])
    sz = sizes(anchor, rest)
    groups = {}
    for j, s in zip(rest.tolist(), sz.tolist()):
        groups.setdefault(s, []).append(j)
    levels = []
    for s in sorted(groups):
        g = groups[s]
        levels.append((s, g if len(g) == 1 else reconstruct(sizes, g)))
    return ("spine", anchor, levels)


def fmt(t, depth=0):
    if isinstance(t, int):
        return str(t)
    _, anchor, levels = t
    parts = []
    run = [anchor]
    for s, g in levels:
        if isinstance(g, list) and len(g) == 1:
            run.append(g[0])
        else:
            parts.append(("run", run))
            run = []
            parts.append(("sub", g))
    if run:
        parts.append(("run", run))
    out = []
    for kind, v in parts:
        if kind == "run":
            if len(v) > 0:
                out.append(
                    f"chain[{v[0]}..{v[-1]}]" if len(v) > 2 else "chain" + str(v)
                )
        else:
            out.append("+(" + fmt(v, depth + 1) + ")")
    return " ".join(out)


args = sys.argv[1:]
for a in range(0, len(args), 3):
    K, M, N = map(int, args[a : a + 3])
    sizes = make_probe(K, M, N)
    t = reconstruct(sizes, list(range(K)))
    print(f"K={K} M={M} N={N}: {fmt(t)}", flush=True)
