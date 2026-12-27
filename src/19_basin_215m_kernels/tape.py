"""A tape compiler for one forward pass of a PyTorch model whose control flow depends on shapes only.

`trace` records every ATen operation of a call (a `TorchDispatchMode`), `build` turns the record into a `Plan`:

  * views (`view`, `permute`, `slice`, ...) are not executed: every tensor is a geometry (shape, strides, offset) on the
    tensor that owns its storage, and an operation that needs a view gets it from one `as_strided` of the owner;
  * operations that depend on nothing but constants (weights, cached tables) are evaluated once, at trace time;
  * operations whose results nobody reads are dropped;
  * (see `fuse.py`) runs of element-wise operations become single Triton kernels;
  * the rest is replayed as straight-line Python (`exec`), one ATen call per operation, with nothing in between.

The replay executes the very ATen calls of the traced forward (same operations, same arguments, same shapes and strides), so
the bits are those of the traced forward; `Plan.check` compares them on the traced input to be sure.
"""

from __future__ import annotations

import math
import weakref
from collections import Counter
from dataclasses import dataclass, field

import torch
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode

REGION = [
    None
]  # a label that the model sets while it issues a group of operations that can be moved as a whole


class _C:
    """A non-tensor argument of an operation."""

    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v


class _Expr:
    """The Python expression for a tensor argument (used while rendering the call)."""

    __slots__ = ("s",)

    def __init__(self, s: str):
        self.s = s


@dataclass
class OpRec:
    func: object  # OpOverload
    leaves: list  # slot ints and _C
    spec: object  # pytree spec of (args, kwargs)
    out_leaves: list  # slot ints and _C
    out_spec: object
    writes: list  # slots the operation writes into
    is_view: bool
    region: object = None


class Tracer(TorchDispatchMode):
    """Records every ATen operation and gives each tensor object a slot."""

    def __init__(self, dynamic_inputs=(), keep_all: bool = False):
        super().__init__()
        self.keep_all = keep_all
        self.tensors: list = []  # slot -> the tensor, kept only if it may be a constant (or if keep_all)
        self.meta: list = []  # slot -> (shape, strides, offset, dtype, device, storage)
        self.cand: list[
            bool
        ] = []  # slot -> may be a constant (nothing but constants went into it)
        self.by_id: dict[int, int] = {}
        self.ops: list[OpRec] = []
        self.produced: set[int] = set()  # slots created by a traced operation
        for t in dynamic_inputs:  # what changes from call to call is never a constant
            self._slot(t, cand=False)
            self.tensors[-1] = t  # (the caller keeps it alive anyway)

    def _slot(self, t: torch.Tensor, cand: bool = True) -> int:
        """The slot of a tensor object (a new one for an object not seen yet). Tensors that cannot be constants are not
        kept alive: their object id is forgotten when they die, so that a new tensor with the same id gets a new slot."""
        sid = self.by_id.get(id(t))
        if sid is None:
            sid = len(self.meta)
            self.by_id[id(t)] = sid
            self.meta.append(
                (
                    tuple(t.shape),
                    tuple(t.stride()),
                    t.storage_offset(),
                    t.dtype,
                    t.device,
                    _storage(t),
                )
            )
            self.cand.append(cand)
            if cand or self.keep_all:
                self.tensors.append(t)
            else:
                self.tensors.append(None)
                weakref.finalize(t, _forget, self.by_id, id(t), sid)
        return sid

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        leaves, spec = pytree.tree_flatten((args, kwargs))
        enc = [self._slot(a) if isinstance(a, torch.Tensor) else _C(a) for a in leaves]
        # an output can be a constant only if nothing but constants went in and nothing is written
        ins_const = all(self.cand[x] for x in enc if isinstance(x, int))
        out = func(*args, **kwargs)
        oleaves, ospec = pytree.tree_flatten(out)
        oenc = []
        for o in oleaves:
            if isinstance(o, torch.Tensor):
                known = id(o) in self.by_id
                sid = self._slot(o, cand=ins_const)
                if not known:
                    self.produced.add(sid)
                oenc.append(sid)
            else:
                oenc.append(_C(o))
        # which arguments does the operation write into?
        writes = []
        schema = func._schema
        pos_args = schema.arguments
        flat_args, _ = pytree.tree_flatten((args, kwargs))
        # positional arguments in schema order, then keyword arguments by name
        by_name = {}
        for i, a in enumerate(args):
            if i < len(pos_args):
                by_name[pos_args[i].name] = a
        for k, v in kwargs.items():
            by_name[k] = v
        for a in pos_args:
            if a.alias_info is not None and a.alias_info.is_write:
                val = by_name.get(a.name)
                for leaf in pytree.tree_leaves(val):
                    if isinstance(leaf, torch.Tensor):
                        writes.append(self._slot(leaf))
        may_alias = (
            any(
                r.alias_info is not None and not r.alias_info.is_write
                for r in schema.returns
            )
            and not writes
        )
        # `to`, `contiguous`, ... may return a view or a copy: a view is what shares the storage of an argument
        is_view = False
        if may_alias:
            in_storage = {_storage(a) for a in leaves if isinstance(a, torch.Tensor)}
            outs_t = [o for o in oleaves if isinstance(o, torch.Tensor)]
            is_view = bool(outs_t) and all(_storage(o) in in_storage for o in outs_t)
        self.ops.append(OpRec(func, enc, spec, oenc, ospec, writes, is_view, REGION[0]))
        return out


@dataclass
class Plan:
    fn: object  # the replay function
    source: str
    n_ops: int
    n_live: int
    n_const: int
    n_views: int
    n_dead: int
    stats: dict = field(default_factory=dict)


def _forget(by_id: dict, key: int, sid: int):
    if by_id.get(key) == sid:
        del by_id[key]


def _storage(t: torch.Tensor) -> int:
    return t.untyped_storage().data_ptr()


def _render(node, names: dict) -> str:
    """Python source for a pytree whose leaves are _Expr / _C."""
    if isinstance(node, _Expr):
        return node.s
    if isinstance(node, _C):
        v = node.v
        if v is None or isinstance(v, (bool, int)):
            return repr(v)
        if isinstance(v, float) and math.isfinite(v):
            return repr(v)
        name = f"k{len(names)}"
        names[name] = v
        return name
    if isinstance(node, tuple):
        inner = ", ".join(_render(x, names) for x in node)
        return f"({inner},)" if len(node) == 1 else f"({inner})"
    if isinstance(node, list):
        return "[" + ", ".join(_render(x, names) for x in node) + "]"
    if isinstance(node, dict):
        return (
            "{"
            + ", ".join(f"{k!r}: {_render(v, names)}" for k, v in node.items())
            + "}"
        )
    raise TypeError(type(node))


def build(
    tr: Tracer,
    inputs: dict[str, torch.Tensor],
    outputs: list[torch.Tensor],
    fuse=None,
    debug=None,
    order=None,
) -> Plan:
    """The replay plan of a traced call. `inputs` maps the parameter names of the replay function to the traced input tensors;
    `outputs` are the tensors the call returned."""
    n = len(tr.meta)
    geom = [m[:4] for m in tr.meta]
    stor = [m[5] for m in tr.meta]
    input_slots = {}
    for name, t in inputs.items():
        sid = tr.by_id.get(id(t))
        if sid is None:
            raise ValueError(f"input {name} was never used by an operation")
        input_slots[sid] = name
    mutated = {stor[s] for op in tr.ops for s in op.writes}
    # owner: the slot whose operation created the storage (views point to their source)
    owner = list(range(n))
    for op in tr.ops:
        if op.is_view:
            for o in op.out_leaves:
                if isinstance(o, int):
                    src = next(
                        x
                        for x in op.leaves
                        if isinstance(x, int) and stor[x] == stor[o]
                    )
                    owner[o] = owner[src]
    # constants
    const = [False] * n
    for s in range(n):
        if s not in tr.produced and s not in input_slots:
            const[s] = stor[s] not in mutated
    op_const = [False] * len(tr.ops)
    for k, op in enumerate(tr.ops):
        ins = [x for x in op.leaves if isinstance(x, int)]
        c = (not op.writes) and all(const[s] for s in ins)
        op_const[k] = c
        for o in op.out_leaves:
            if isinstance(o, int):
                const[o] = c and stor[o] not in mutated
    # needed slots (backwards from the outputs and from the operations that write)
    out_slots = [tr.by_id[id(t)] for t in outputs]
    need_owner = {owner[s] for s in out_slots}
    keep = [False] * len(tr.ops)
    for k in range(len(tr.ops) - 1, -1, -1):
        op = tr.ops[k]
        if op_const[k] or op.is_view:
            continue
        outs = [o for o in op.out_leaves if isinstance(o, int)]
        if op.writes or any(owner[o] in need_owner for o in outs):
            keep[k] = True
            for x in op.leaves:
                if isinstance(x, int):
                    need_owner.add(owner[x])
            for w in op.writes:
                need_owner.add(owner[w])
    live = [k for k in range(len(tr.ops)) if keep[k]]

    if order is not None:
        live = order(tr, live, owner, const)
    items = [("op", k) for k in live]
    if fuse is not None:
        items = fuse.Grouper(tr, live, geom, owner, const, out_slots).items()

    def reads_of(item) -> list[int]:
        kind, x = item
        if kind == "op":
            return [s for s in tr.ops[x].leaves if isinstance(s, int)]
        return list(x.read_slots)

    last_use: dict[int, int] = {}
    for idx, item in enumerate(items):
        for x in reads_of(item):
            if not const[x]:
                last_use[owner[x]] = idx
    for sid in out_slots:
        last_use[owner[sid]] = len(items)  # returned
    names: dict = {}
    lines: list[str] = []
    defined = set(input_slots)  # owners that exist as variables in the replay function

    def base_of(sid: int) -> str:
        """Name of the tensor that owns the storage of slot `sid` inside the replay function."""
        o = owner[sid]
        if o in input_slots:
            return input_slots[o]
        if o in defined:
            return f"t{o}"
        nm = f"e{o}"  # a persistent external tensor (a cached buffer that the plan writes into)
        names[nm] = tr.tensors[o]
        return nm

    def access(sid: int) -> _Expr:
        """Expression for the tensor of slot `sid` inside the replay function."""
        if const[sid]:
            nm = f"c{sid}"
            names[nm] = tr.tensors[sid]
            return _Expr(nm)
        base = base_of(sid)
        if sid == owner[sid]:
            return _Expr(base)
        shape, strides, off, _ = geom[sid]
        return _Expr(f"{base}.as_strided({shape}, {strides}, {off})")

    def dying_after(idx: int, reads: list[int]) -> list[int]:
        return sorted(
            {
                owner[x]
                for x in reads
                if not const[x]
                and last_use.get(owner[x]) == idx
                and owner[x] in defined
                and owner[x] not in input_slots
            }
        )

    n_ops_live = 0
    n_groups = 0
    n_fused = 0
    for idx, item in enumerate(items):
        kind, x = item
        reads = reads_of(item)
        if kind == "group":
            spec = x
            run = fuse.GroupRun(spec, geom, owner, const, tr.meta, None)
            gname = f"G{n_groups}"
            names[gname] = run
            n_groups += 1
            n_fused += len(spec.ks)
            ins = ", ".join(
                f"c{s}" if const[s] else base_of(s) for s in spec.read_slots
            )
            for s in spec.read_slots:
                if const[s]:
                    names[f"c{s}"] = tr.tensors[s]
            outs = [sid for _, sid in spec.outs]
            lines.append(f"    ({', '.join(f't{o}' for o in outs)},) = {gname}({ins})")
            defined.update(outs)
            dying = dying_after(idx, reads)
            if dying:
                lines.append("    del " + ", ".join(f"t{o}" for o in dying))
                defined.difference_update(dying)
            if debug is not None:
                for o in outs:
                    if stor[o] not in mutated:
                        names["_dbg"] = debug
                        lines.append(f"    _dbg({spec.ks[-1]}, {o}, t{o})")
            continue
        k = x
        op = tr.ops[k]
        exprs = [access(v) if isinstance(v, int) else v for v in op.leaves]
        args, kwargs = pytree.tree_unflatten(exprs, op.spec)
        fname = f"f{k}"
        names[fname] = op.func
        parts = [_render(a, names) for a in args] + [
            f"{kk}={_render(v, names)}" for kk, v in kwargs.items()
        ]
        call = f"{fname}({', '.join(parts)})"
        outs = list(op.out_leaves)
        # an output that is a tensor we already know (in-place / out=) is not a new variable
        new_outs = {
            o
            for o in outs
            if isinstance(o, int)
            and o not in defined
            and owner[o] == o
            and not const[o]
        }
        n_ops_live += 1
        dying = dying_after(idx, reads)
        if not new_outs:
            lines.append(f"    {call}")
            if dying:
                lines.append("    del " + ", ".join(f"t{o}" for o in dying))
            defined.difference_update(dying)
            continue
        if len(outs) == 1:
            targets = [f"t{outs[0]}"]
        else:  # a tuple or list of results
            targets = [
                f"t{o}" if isinstance(o, int) and o in new_outs else "_" for o in outs
            ]
        lines.append(
            f"    {', '.join(targets)}{',' if len(targets) == 1 and len(outs) != 1 else ''} = {call}"
        )
        defined.update(new_outs)
        if dying:
            lines.append("    del " + ", ".join(f"t{o}" for o in dying))
            defined.difference_update(dying)
        if (
            debug is not None
        ):  # compare every new tensor with the traced one (debugging aid)
            for o in sorted(new_outs):
                if stor[o] not in mutated:
                    names["_dbg"] = debug
                    lines.append(f"    _dbg({k}, {o}, t{o})")
    if debug is not None and hasattr(debug, "final"):
        names["_dbg_final"] = debug.final
        lines.append("    _dbg_final(locals())")
    ret = ", ".join(access(s).s for s in out_slots)
    lines.append(f"    return ({ret},)")
    header = f"def replay({', '.join(input_slots.values())}):"
    src = "\n".join([header] + lines)
    ns = dict(names)
    exec(compile(src, "<tape>", "exec"), ns)  # nosec B102 - the source is generated from the trace above
    return Plan(
        fn=ns["replay"],
        source=src,
        n_ops=len(tr.ops),
        n_live=n_ops_live + n_groups,
        stats={
            "groups": n_groups,
            "ops_in_groups": n_fused,
            "by_op": dict(
                Counter(str(tr.ops[x].func) for kind, x in items if kind == "op")
            ),
        },
        n_const=sum(c for c, op in zip(op_const, tr.ops) if not op.is_view),
        n_views=sum(op.is_view for op in tr.ops),
        n_dead=len(tr.ops)
        - n_ops_live
        - sum(c for c, op in zip(op_const, tr.ops) if not op.is_view)
        - sum(op.is_view for op in tr.ops),
    )


def move_region(region: str, where: str):
    """An `order` function for `build`: move the operations tagged `region` to the start (`first`) of the plan, to just
    before the first operation outside the region that reads one of their results (`late`), or leave them (`asis`).
    A move that would put an operation before the producer of one of its inputs is not made."""

    def order(tr, live, owner, const):
        if where == "asis":
            return live
        tagged = [k for k in live if tr.ops[k].region == region]
        if not tagged:
            return live
        tagged_set = set(tagged)
        rest = [k for k in live if k not in tagged_set]
        produced_by = {}  # owner -> position in `live` of its producer
        for pos, k in enumerate(live):
            for o in tr.ops[k].out_leaves:
                if isinstance(o, int) and owner[o] == o:
                    produced_by[o] = pos
        written_late = {}  # owner -> last position that writes it
        for pos, k in enumerate(live):
            for w in tr.ops[k].writes:
                written_late[owner[w]] = pos
        # the earliest legal slot of the region: after the producers of everything it reads
        first_tag = min(live.index(k) for k in tagged)
        reads = {
            owner[x]
            for k in tagged
            for x in tr.ops[k].leaves
            if isinstance(x, int) and not const[x]
        }
        inside = {o for k in tagged for o in tr.ops[k].out_leaves if isinstance(o, int)}
        inside_owners = {owner[o] for o in inside}
        ext_reads = reads - inside_owners
        need_pos = max([produced_by.get(o, -1) for o in ext_reads] + [-1])
        mutated_reads = [o for o in ext_reads if o in written_late]
        if mutated_reads or need_pos >= first_tag:
            return live  # something the region reads is made at or after its first operation: leave it
        if where == "first":
            # right after the last producer of what it reads
            cut = need_pos + 1
            head_part = [k for k in rest if live.index(k) < cut] if cut > 0 else []
            tail_part = [k for k in rest if live.index(k) >= cut]
            return head_part + tagged + tail_part
        # late: just before the first outside operation that reads a result of the region
        out_owners = inside_owners
        for idx, k in enumerate(rest):
            if any(
                isinstance(x, int) and not const[x] and owner[x] in out_owners
                for x in tr.ops[k].leaves
            ):
                return rest[:idx] + tagged + rest[idx:]
        return rest + tagged

    return order
