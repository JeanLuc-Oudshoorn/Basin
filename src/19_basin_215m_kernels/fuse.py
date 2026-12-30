"""Element-wise fusion for the tape compiler: runs of element-wise ATen operations become one generated Triton kernel.

A kernel computes every element of a group of operations from the same inputs with the same IEEE operations, in the same order,
as the separate ATen kernels (no fused multiply-add, division and square root rounded to nearest, the libdevice functions that
the CUDA kernels of PyTorch use). What is not exactly reproduced stays an ATen call.

The kernels are generated from the structure of a group (operations, data types, number of dimensions) and take sizes, strides
and constants as data, so one compiled kernel serves every shape of the same structure.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

# where the generated kernels are written (Triton needs their source in a file); BASIN_KERNEL_DIR overrides it
KERNEL_DIR = Path(
    os.environ.get("BASIN_KERNEL_DIR")
    or (Path(__file__).resolve().parent / "_generated")
)

TL = {
    torch.float32: "tl.float32",
    torch.float64: "tl.float64",
    torch.bool: "tl.int1",
    torch.int64: "tl.int64",
    torch.int32: "tl.int32",
}
FLOATS = (torch.float32, torch.float64)


@dataclass
class Operand:
    """An operand of a group operation: a register (earlier result of the group), a loaded tensor or a constant."""

    kind: str  # "reg" | "load" | "const"
    ref: int  # register id, load index or constant index
    dtype: torch.dtype
    cpu_scalar: bool = False  # a Python number or a CPU 0-dim tensor (PyTorch treats it differently in division)


@dataclass
class GOp:
    name: str
    args: list  # Operands
    out_dtype: torch.dtype
    attrs: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------------------------------
# What can be fused, and how an operation is written in Triton
# ---------------------------------------------------------------------------------------------------------------------
def _promote(*dts):
    out = dts[0]
    for d in dts[1:]:
        out = torch.promote_types(out, d)
    return out


# aten overload -> (kind, positional meaning)
BINARY = {
    "aten.mul.Tensor": "mul",
    "aten.mul.Scalar": "mul",
    "aten.add.Tensor": "add",
    "aten.add.Scalar": "add",
    "aten.sub.Tensor": "sub",
    "aten.sub.Scalar": "sub",
    "aten.div.Tensor": "div",
    "aten.div.Scalar": "div",
    "aten.maximum.default": "maximum",
    "aten.minimum.default": "minimum",
    "aten.gt.Tensor": "gt",
    "aten.gt.Scalar": "gt",
    "aten.ge.Tensor": "ge",
    "aten.ge.Scalar": "ge",
    "aten.lt.Tensor": "lt",
    "aten.lt.Scalar": "lt",
    "aten.le.Tensor": "le",
    "aten.le.Scalar": "le",
    "aten.eq.Tensor": "eq",
    "aten.eq.Scalar": "eq",
    "aten.ne.Tensor": "ne",
    "aten.ne.Scalar": "ne",
    "aten.__and__.Tensor": "and",
    "aten.bitwise_and.Tensor": "and",
    "aten.__or__.Tensor": "or",
    "aten.bitwise_or.Tensor": "or",
}
UNARY = {
    "aten.neg.default": "neg",
    "aten.abs.default": "abs",
    "aten.sqrt.default": "sqrt",
    "aten.rsqrt.default": "rsqrt",
    "aten.exp.default": "exp",
    "aten.log.default": "log",
    "aten.sigmoid.default": "sigmoid",
    "aten.silu.default": "silu",
    "aten.reciprocal.default": "reciprocal",
    "aten.square.default": "square",
    "aten.bitwise_not.default": "not",
}
COMPARES = {"gt", "ge", "lt", "le", "eq", "ne"}


def fusable_name(func) -> str | None:
    s = str(func)
    if s in BINARY or s in UNARY:
        return s
    if s in (
        "aten.where.self",
        "aten.where.ScalarSelf",
        "aten.where.ScalarOther",
        "aten.where.Scalar",
        "aten.clamp.default",
        "aten.clamp_min.default",
        "aten.clamp_max.default",
        "aten.rsub.Scalar",
        "aten.masked_fill.Scalar",
        "aten._to_copy.default",
        "aten.to.dtype",
        "aten.zeros_like.default",
        "aten.ones_like.default",
        "aten.cat.default",
        "aten.stack.default",
        "aten.flip.default",
        "aten.clone.default",
        "aten.contiguous.default",
        "aten.index_select.default",
    ):
        return s
    return None


# ---------------------------------------------------------------------------------------------------------------------
# Code generation
# ---------------------------------------------------------------------------------------------------------------------
def _cast(expr: str, src: torch.dtype, dst: torch.dtype) -> str:
    if src == dst:
        return expr
    return f"({expr}).to({TL[dst]})"


def _emit(op: GOp, a: list[str]) -> str:
    """Triton expression of one operation; `a` are the operand expressions already cast to the compute dtype."""
    n = op.name
    if n == "mul":
        return f"({a[0]} * {a[1]})"
    if n == "add":
        return f"({a[0]} + {a[1]})"
    if n == "sub":
        return f"({a[0]} - {a[1]})"
    if n == "rsub":
        return f"({a[1]} - {a[0]})"
    f64 = op.attrs.get("compute", op.out_dtype) == torch.float64
    if n == "div":
        return f"({a[0]} / {a[1]})" if f64 else f"tl.div_rn({a[0]}, {a[1]})"
    if (
        n == "divc"
    ):  # tensor / CPU scalar: multiplication by the reciprocal computed on the host
        return f"({a[0]} * {a[1]})"
    if n == "neg":
        return f"(-{a[0]})"
    if n == "abs":
        return f"tl.abs({a[0]})"
    if n == "sqrt":
        return f"tl.sqrt({a[0]})" if f64 else f"tl.sqrt_rn({a[0]})"
    if n == "rsqrt":
        return f"libdevice.rsqrt({a[0]})"
    if n == "exp":
        return f"libdevice.exp({a[0]})"
    if n == "log":
        return f"libdevice.log({a[0]})"
    if n == "sigmoid":
        return f"tl.div_rn(1.0, 1.0 + libdevice.exp(-{a[0]}))"
    if n == "silu":
        return f"tl.div_rn({a[0]}, 1.0 + libdevice.exp(-{a[0]}))"
    if n == "reciprocal":
        return f"(1.0 / {a[0]})" if f64 else f"tl.div_rn(1.0, {a[0]})"
    if n == "square":
        return f"({a[0]} * {a[0]})"
    if n == "not":
        return f"({a[0]} == 0)"
    if n in COMPARES:
        sym = {"gt": ">", "ge": ">=", "lt": "<", "le": "<=", "eq": "==", "ne": "!="}[n]
        return f"({a[0]} {sym} {a[1]})"
    if n == "and":
        return f"({a[0]} & {a[1]})"
    if n == "or":
        return f"({a[0]} | {a[1]})"
    if n == "maximum":  # NaN propagates
        return f"tl.where({a[0]} != {a[0]}, {a[0]}, tl.where({a[1]} != {a[1]}, {a[1]}, tl.maximum({a[0]}, {a[1]})))"
    if n == "minimum":
        return f"tl.where({a[0]} != {a[0]}, {a[0]}, tl.where({a[1]} != {a[1]}, {a[1]}, tl.minimum({a[0]}, {a[1]})))"
    if n == "where":
        return f"tl.where({a[0]}, {a[1]}, {a[2]})"
    if n == "clamp":  # min(max(x, lo), hi), NaN passes through; lo or hi may be absent
        inner = a[0]
        if op.attrs.get("has_min"):
            inner = f"tl.maximum({inner}, {a[1]})"
        if op.attrs.get("has_max"):
            hi = a[2] if op.attrs.get("has_min") else a[1]
            inner = f"tl.minimum({inner}, {hi})"
        return f"tl.where({a[0]} != {a[0]}, {a[0]}, {inner})"
    if n in ("cast", "copy"):
        return a[0]
    if n == "fill":
        return f"tl.full([BLOCK], {op.attrs['value']}, {TL[op.out_dtype]})"
    raise KeyError(n)


_NL = chr(10)


@dataclass(frozen=True)
class LoadInfo:
    """How a kernel reads one input: its type, the dimensions that carry a range condition `lo <= c < hi` (the parts of a
    concatenation; the values are data), and the dimension along which an index vector selects (index_select)."""

    dtype: torch.dtype
    rdims: tuple = ()
    gdim: int | None = None


def meta_width(nd: int, info: LoadInfo) -> int:
    return 1 + nd + (1 if info.gdim is not None else 0) + 2 * len(info.rdims)


def gen_source(
    nd: int,
    loads: list[LoadInfo],
    ops: list[GOp],
    outs: list[tuple[int, torch.dtype]],
    out_dtypes_reg: dict[int, torch.dtype],
    flat_layout: bool = False,
) -> str:
    """Source of one kernel. Kernel arguments: a pointer per load, a pointer per index vector, a pointer per output, `meta`
    (int64 sizes, strides, offsets), `kf` (float64 constants), `n` (elements), BLOCK."""
    ix_loads = [i for i, ld in enumerate(loads) if ld.gdim is not None]
    args = (
        [f"in{i}" for i in range(len(loads))]
        + [f"ix{i}" for i in ix_loads]
        + [f"out{j}" for j in range(len(outs))]
    )
    dns = ", ".join(f'"{a}"' for a in [*args, "meta", "kf", "n"])
    lines = [
        "import triton",
        "import triton.language as tl",
        "from triton.language.extra import libdevice",
        "",
        "",
        f"@triton.jit(do_not_specialize=[{dns}])",
    ]
    lines.append(f"def kern({', '.join(args)}, meta, kf, n, BLOCK: tl.constexpr):")
    lines.append("    pid = tl.program_id(0)")
    lines.append("    flat = pid * BLOCK + tl.arange(0, BLOCK)")
    lines.append("    ok = flat < n")
    lines.append("    rem = flat")
    for d in range(nd - 1, -1, -1) if not flat_layout else ():
        lines.append(f"    sz{d} = tl.load(meta + {d}).to(tl.int32)")
        lines.append(f"    c{d} = rem % sz{d}")
        lines.append(f"    rem = rem // sz{d}")
    base = nd
    for i, ld in enumerate(loads):
        lines.append(f"    off{i} = tl.load(meta + {base}).to(tl.int32)")
        if flat_layout:  # every input and output is a dense array in the layout of the group: no coordinates
            lines.append(f"    p{i} = off{i} + flat")
            lines.append(f"    m{i} = ok")
            base += meta_width(nd, ld)
            continue
        terms = " + ".join(
            f"c{d} * tl.load(meta + {base + 1 + d}).to(tl.int32)" for d in range(nd)
        )
        pos = base + 1 + nd
        expr = f"off{i} + {terms}"
        if ld.gdim is not None:
            lines.append(f"    g{i} = tl.load(ix{i} + c{ld.gdim}).to(tl.int32)")
            expr += f" + g{i} * tl.load(meta + {pos}).to(tl.int32)"
            pos += 1
        lines.append(f"    p{i} = {expr}")
        mask = "ok"
        for rd in ld.rdims:
            lines.append(f"    lo{i}_{rd} = tl.load(meta + {pos}).to(tl.int32)")
            lines.append(f"    hi{i}_{rd} = tl.load(meta + {pos + 1}).to(tl.int32)")
            mask += f" & (c{rd} >= lo{i}_{rd}) & (c{rd} < hi{i}_{rd})"
            pos += 2
        lines.append(f"    m{i} = {mask}")
        base += meta_width(nd, ld)
    out_base = base
    for j in range(len(outs)):
        if flat_layout:
            lines.append(f"    q{j} = flat")
            continue
        terms = " + ".join(
            f"c{d} * tl.load(meta + {out_base + j * nd + d}).to(tl.int32)"
            for d in range(nd)
        )
        lines.append(f"    q{j} = {terms}")
    for i, ld in enumerate(loads):
        lines.append(f"    x{i} = tl.load(in{i} + p{i}, mask=m{i}, other=0)")
    for k, op in enumerate(ops):
        if (
            op.name == "select"
        ):  # the parts of a concatenation: the part whose range holds the coordinate
            parts = [o.ref for o in op.args]
            dim = op.attrs["dim"]
            expr = f"x{parts[-1]}"
            for idx in reversed(parts[:-1]):
                expr = f"tl.where(c{dim} < hi{idx}_{dim}, x{idx}, {expr})"
            lines.append(f"    r{k} = {expr}")
            continue
        exprs = []
        for opd in op.args:
            if opd.kind == "reg":
                e = f"r{opd.ref}"
            elif opd.kind == "load":
                e = f"x{opd.ref}"
            else:
                e = f"tl.load(kf + {opd.ref})"
            exprs.append((e, opd.dtype))
        cdt = op.attrs.get("compute", op.out_dtype)
        cast_args = []
        for idx, (e, dt) in enumerate(exprs):
            if op.name in ("and", "or", "not"):
                cast_args.append(e if dt == torch.bool else f"({e} != 0)")
            elif op.name == "where" and idx == 0:
                cast_args.append(e if dt == torch.bool else f"({e} != 0)")
            else:
                cast_args.append(_cast(e, dt, cdt))
        lines.append(f"    r{k} = {_emit(op, cast_args)}")
    for j, (reg, dt) in enumerate(outs):
        lines.append(f"    tl.store(out{j} + q{j}, r{reg}.to({TL[dt]}), mask=ok)")
    return _NL.join(lines) + _NL


_MODULES: dict = {}


def load_kernel(source: str):
    """The compiled-on-demand Triton function of a generated source (cached on disk by content)."""
    key = hashlib.sha256(source.encode()).hexdigest()[:16]
    mod = _MODULES.get(key)
    if mod is None:
        KERNEL_DIR.mkdir(parents=True, exist_ok=True)
        path = KERNEL_DIR / f"k_{key}.py"
        if not path.exists():
            path.write_text(source)
        spec = importlib.util.spec_from_file_location(f"_tape_k_{key}", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        _MODULES[key] = mod
    return mod.kern


def host_reciprocal(value: float, dtype: torch.dtype) -> float:
    """1 / b in the compute type of the operation, as the CPU-scalar path of PyTorch's division forms it."""
    if dtype == torch.float32:
        return float(np.float32(1.0) / np.float32(value))
    return 1.0 / float(value)
