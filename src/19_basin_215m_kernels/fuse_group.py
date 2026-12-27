"""Grouping of the live operations of a tape into fused element-wise kernels, and the launcher of such a kernel."""

from __future__ import annotations

from dataclasses import dataclass, field

import fuse
import torch
from fuse import FLOATS, GOp, Operand
from torch.utils import _pytree as pytree

STREAM = [0]  # handle of the stream the kernels run on, refreshed once per forward
MAX_GROUP = 48
BLOCK = 256
SUPPORTED_LOAD = (torch.float32, torch.float64, torch.bool, torch.int64, torch.int32)


def _bcast(a: tuple, b: tuple):
    """The right-aligned broadcast of two shapes, or None if they do not broadcast."""
    n = max(len(a), len(b))
    a2 = (1,) * (n - len(a)) + tuple(a)
    b2 = (1,) * (n - len(b)) + tuple(b)
    out = []
    for x, y in zip(a2, b2):
        if x == y or y == 1:
            out.append(x)
        elif x == 1:
            out.append(y)
        else:
            return None
    return tuple(out)


def _dense_strides(shape) -> tuple:
    """The strides of a contiguous (row-major) array of this shape."""
    out, acc = [], 1
    for n in reversed(shape):
        out.append(acc)
        acc *= max(n, 1)
    return tuple(reversed(out))


class _Slot:
    __slots__ = ("sid",)

    def __init__(self, sid: int):
        self.sid = sid


@dataclass
class Parsed:
    name: str
    operands: list  # ("t", sid) | ("s", value, dtype_or_type)
    out_sid: int
    out_dtype: torch.dtype
    compute: torch.dtype
    attrs: dict = field(default_factory=dict)


class Grouper:
    def __init__(self, tr, live, geom, owner, const, out_slots):
        self.tr, self.live, self.geom, self.owner, self.const = (
            tr,
            live,
            geom,
            owner,
            const,
        )
        self.out_slots = out_slots
        # the last position in `live` that reads each owner (a returned owner is read "after the end")
        self.last_read: dict[int, int] = {}
        for pos, k in enumerate(live):
            for x in tr.ops[k].leaves:
                if isinstance(x, int) and not const[x]:
                    self.last_read[owner[x]] = pos
        for s in out_slots:
            self.last_read[owner[s]] = len(live)

    # ------------------------------------------------------------------------------------------------------------
    def _cpu_scalar(self, sid: int) -> bool:
        if not self.const[sid]:
            return False
        t = self.tr.tensors[sid]
        return t.dim() == 0 and t.device.type == "cpu"

    def _operand(self, x):
        if isinstance(x, _Slot):
            if self._cpu_scalar(x.sid):
                t = self.tr.tensors[x.sid]
                return ("s", t.item(), t.dtype)
            return ("t", x.sid)
        if isinstance(x, (bool, int, float)):
            return ("s", x, type(x))
        return None

    def _tdt(self, sid: int):
        return self.geom[sid][3]

    def parse(self, k: int) -> Parsed | None:
        tr, geom = self.tr, self.geom
        op = tr.ops[k]
        name = fuse.fusable_name(op.func)
        if name is None:
            return None
        outs = [o for o in op.out_leaves if isinstance(o, int)]
        if len(outs) != 1 or self.owner[outs[0]] != outs[0] or self.const[outs[0]]:
            return None
        out = outs[0]
        odt = geom[out][3]
        if odt not in (torch.float32, torch.float64, torch.bool):
            return None
        vals = [_Slot(x) if isinstance(x, int) else x.v for x in op.leaves]
        args, kwargs = pytree.tree_unflatten(vals, op.spec)
        short = name.split(".")[1]
        a = [self._operand(x) for x in args]

        def tensor_dtypes():
            return [self._tdt(o[1]) for o in a if o is not None and o[0] == "t"]

        # ---- arithmetic with two operands
        if name in fuse.BINARY and fuse.BINARY[name] in ("mul", "add", "sub", "div"):
            kind = fuse.BINARY[name]
            if len(a) < 2 or a[0] is None or a[1] is None or odt not in FLOATS:
                return None
            if kind in ("add", "sub") and (
                kwargs.get("alpha", 1) != 1 or len(args) > 2
            ):
                return None
            if kind == "div":
                if a[1][0] == "s":
                    kind = "divc"
                    recip = fuse.host_reciprocal(a[1][1], odt)
                    return Parsed("divc", [a[0], ("s", recip, odt)], out, odt, odt)
                if a[0][0] == "s" and a[1][0] == "s":
                    return None
            if any(d not in SUPPORTED_LOAD for d in tensor_dtypes()):
                return None
            return Parsed(kind, a[:2], out, odt, odt)
        if name == "aten.rsub.Scalar":
            if (
                kwargs.get("alpha", 1) != 1
                or len(args) > 3
                or a[0] is None
                or a[1] is None
                or odt not in FLOATS
            ):
                return None
            return Parsed("rsub", a[:2], out, odt, odt)
        if name in fuse.BINARY and fuse.BINARY[name] in ("maximum", "minimum"):
            if (
                a[0] is None
                or a[1] is None
                or a[0][0] != "t"
                or a[1][0] != "t"
                or odt not in FLOATS
            ):
                return None
            return Parsed(fuse.BINARY[name], a[:2], out, odt, odt)
        if name in fuse.BINARY and fuse.BINARY[name] in fuse.COMPARES:
            if a[0] is None or a[1] is None or odt != torch.bool:
                return None
            tdts = tensor_dtypes()
            if not tdts or any(d not in FLOATS for d in tdts):
                return None  # float comparisons only
            cdt = torch.promote_types(tdts[0], tdts[-1]) if len(tdts) > 1 else tdts[0]
            for o in a[:2]:
                if o[0] == "s" and o[2] not in (
                    float,
                    int,
                    torch.float32,
                    torch.float64,
                ):
                    return None
            return Parsed(fuse.BINARY[name], a[:2], out, odt, cdt)
        if name in fuse.BINARY and fuse.BINARY[name] in ("and", "or"):
            if a[0] is None or a[1] is None or a[0][0] != "t" or a[1][0] != "t":
                return None
            if (
                self._tdt(a[0][1]) != torch.bool
                or self._tdt(a[1][1]) != torch.bool
                or odt != torch.bool
            ):
                return None
            return Parsed(fuse.BINARY[name], a[:2], out, odt, odt)
        # ---- unary
        if name in fuse.UNARY:
            u = fuse.UNARY[name]
            if a[0] is None or a[0][0] != "t":
                return None
            idt = self._tdt(a[0][1])
            if u == "not":
                return (
                    Parsed("not", a[:1], out, odt, odt)
                    if idt == torch.bool and odt == torch.bool
                    else None
                )
            if idt != odt or odt not in FLOATS:
                return None
            if odt == torch.float64 and u in ("exp", "log", "sigmoid", "silu", "rsqrt"):
                return None
            return Parsed(u, a[:1], out, odt, odt)
        # ---- where / masked_fill
        if short in ("where",) or name.startswith("aten.where"):
            if (
                a[0] is None
                or a[0][0] != "t"
                or odt not in FLOATS
                or len(a) < 3
                or a[1] is None
                or a[2] is None
            ):
                return None
            return Parsed("where", a[:3], out, odt, odt)
        if name == "aten.masked_fill.Scalar":
            if (
                a[0] is None
                or a[1] is None
                or a[2] is None
                or a[0][0] != "t"
                or a[1][0] != "t"
            ):
                return None
            if (
                self._tdt(a[1][1]) != torch.bool
                or self._tdt(a[0][1]) != odt
                or odt not in FLOATS
            ):
                return None
            return Parsed("where", [a[1], ("s", args[2], odt), a[0]], out, odt, odt)
        # ---- clamp
        if name in (
            "aten.clamp.default",
            "aten.clamp_min.default",
            "aten.clamp_max.default",
        ):
            if (
                a[0] is None
                or a[0][0] != "t"
                or odt not in FLOATS
                or self._tdt(a[0][1]) != odt
            ):
                return None
            if name == "aten.clamp.default":
                lo = args[1] if len(args) > 1 else kwargs.get("min")
                hi = args[2] if len(args) > 2 else kwargs.get("max")
            elif name == "aten.clamp_min.default":
                lo, hi = (args[1] if len(args) > 1 else kwargs.get("min")), None
            else:
                lo, hi = None, (args[1] if len(args) > 1 else kwargs.get("max"))
            ops = [a[0]]
            attrs = {}
            for v, key in ((lo, "has_min"), (hi, "has_max")):
                if v is None:
                    attrs[key] = False
                elif isinstance(v, (int, float)) and not isinstance(v, bool):
                    attrs[key] = True
                    ops.append(("s", v, odt))
                else:
                    return None
            if not (attrs["has_min"] or attrs["has_max"]):
                return None
            return Parsed("clamp", ops, out, odt, odt, attrs)
        # ---- casts
        if name in ("aten._to_copy.default", "aten.to.dtype"):
            dt = kwargs.get("dtype")
            if dt is None and len(args) > 1 and isinstance(args[1], torch.dtype):
                dt = args[1]
            if dt is None or dt != odt or a[0] is None or a[0][0] != "t":
                return None
            if self._tdt(a[0][1]) not in SUPPORTED_LOAD:
                return None
            extra = {
                k2: v
                for k2, v in kwargs.items()
                if k2 not in ("dtype",) and v is not None
            }
            if any(
                k2 in extra for k2 in ("device", "layout", "pin_memory")
            ) or kwargs.get("memory_format") not in (None, torch.preserve_format):
                return None
            return Parsed("cast", a[:1], out, odt, odt)
        if name in ("aten.zeros_like.default", "aten.ones_like.default"):
            if odt not in FLOATS:
                return None
            return Parsed(
                "fill", [], out, odt, odt, {"value": 0 if "zeros" in name else 1}
            )
        # ---- data movement: the same values, read from other places
        if name in ("aten.cat.default", "aten.stack.default"):
            parts = args[0]
            dim = args[1] if len(args) > 1 else kwargs.get("dim", 0)
            if not isinstance(dim, int) or not all(isinstance(q, _Slot) for q in parts):
                return None
            shape = geom[out][0]
            nd_out = len(shape)
            dim = dim % nd_out
            if odt not in FLOATS and odt != torch.bool:
                return None
            ops_l, lo = [], 0
            for q in parts:
                sid = q.sid
                if self._tdt(sid) != odt:
                    return None
                psh = geom[sid][0]
                if name == "aten.cat.default":
                    if len(psh) != nd_out:
                        return None
                    size = psh[dim]
                    if size == 0:
                        continue
                    tr_ = {"shift": ((dim, lo),), "ranges": ((dim, lo, lo + size),)}
                else:
                    if len(psh) != nd_out - 1:
                        return None
                    size = 1
                    tr_ = {"stack_dim": dim, "ranges": ((dim, lo, lo + 1),)}
                lo += size
                ops_l.append(("L", sid, tr_))
            if not ops_l or lo != shape[dim]:
                return None
            return Parsed("select", ops_l, out, odt, odt, {"dim": dim})
        if name == "aten.flip.default":
            dims = args[1] if len(args) > 1 else kwargs.get("dims")
            if (
                a[0] is None
                or a[0][0] != "t"
                or self._tdt(a[0][1]) != odt
                or odt not in FLOATS
            ):
                return None
            nd_out = len(geom[out][0])
            return Parsed(
                "copy",
                [("L", a[0][1], {"flip": tuple(sorted(d % nd_out for d in dims))})],
                out,
                odt,
                odt,
            )
        if name in ("aten.clone.default", "aten.contiguous.default"):
            if (
                a[0] is None
                or a[0][0] != "t"
                or self._tdt(a[0][1]) != odt
                or odt not in FLOATS
            ):
                return None
            return Parsed("copy", a[:1], out, odt, odt)
        if name == "aten.index_select.default":
            dim = args[1] if len(args) > 1 else kwargs.get("dim")
            idx = args[2] if len(args) > 2 else kwargs.get("index")
            if (
                a[0] is None
                or a[0][0] != "t"
                or not isinstance(idx, _Slot)
                or odt not in FLOATS
            ):
                return None
            if (
                self._tdt(a[0][1]) != odt
                or self._tdt(idx.sid) != torch.int64
                or geom[idx.sid][1] != (1,)
            ):
                return None
            nd_out = len(geom[out][0])
            return Parsed(
                "copy",
                [("L", a[0][1], {"gather": (idx.sid, dim % nd_out)})],
                out,
                odt,
                odt,
            )
        return None

    # ------------------------------------------------------------------------------------------------------------
    def items(self):
        """The live operations as a list of ("op", k) and ("group", Group)."""
        live = self.live
        result = []
        cur: list = []  # (pos, k, Parsed)
        cur_shape = None
        produced: set[int] = set()

        def flush():
            nonlocal cur, cur_shape, produced
            if len(cur) >= 2:
                result.append(("group", self._make_group(cur)))
            else:
                for pos, k, _ in cur:
                    result.append(("op", k))
            cur, cur_shape, produced = [], None, set()

        for pos, k in enumerate(live):
            p = self.parse(k)
            if p is None:
                flush()
                result.append(("op", k))
                continue
            shape = self.geom[p.out_sid][0]
            if len(shape) > 8 or 0 in shape:
                flush()
                result.append(("op", k))
                continue
            # operands that are views of a result of this group cannot be read from registers
            bad = False
            for o in p.operands:
                if o[0] == "t":
                    s = o[1]
                    if self.owner[s] != s and self.owner[s] in produced:
                        bad = True
                elif o[0] == "L":
                    if self.owner[o[1]] in produced:
                        bad = True
            joint = _bcast(cur_shape, shape) if cur else shape
            if cur and (
                joint is None or len(joint) > 8 or len(cur) >= MAX_GROUP or bad
            ):
                flush()
                joint = shape
            cur_shape = joint
            cur.append((pos, k, p))
            produced.add(p.out_sid)
        flush()
        return result

    def _make_group(self, cur):
        geom, owner = self.geom, self.owner
        shape = ()
        for _, _, p in cur:
            shape = _bcast(shape, geom[p.out_sid][0])
        nd = max(len(shape), 1)
        reg_of = {}  # slot -> register index
        loads: list[LoadSpec] = []
        load_of: dict = {}
        consts: list[float] = []
        gops: list[GOp] = []

        def load_index(ls: LoadSpec) -> int:
            if ls not in load_of:
                load_of[ls] = len(loads)
                loads.append(ls)
            return load_of[ls]

        for ridx, (pos, k, p) in enumerate(cur):
            opds = []
            lead = nd - max(
                len(geom[p.out_sid][0]), 1
            )  # dims that the group has in front of this operation's
            for o in p.operands:
                if o[0] == "t":
                    s = o[1]
                    if s in reg_of:
                        opds.append(Operand("reg", reg_of[s], geom[s][3]))
                    else:
                        opds.append(
                            Operand("load", load_index(LoadSpec(s)), geom[s][3])
                        )
                elif o[0] == "L":
                    t = o[2]
                    ls = LoadSpec(
                        o[1],
                        shift=tuple((d + lead, v) for d, v in t.get("shift", ())),
                        flip=tuple(d + lead for d in t.get("flip", ())),
                        ranges=tuple(
                            (d + lead, lo, hi) for d, lo, hi in t.get("ranges", ())
                        ),
                        stack_dim=t["stack_dim"] + lead if "stack_dim" in t else -1,
                        gather=(t["gather"][0], t["gather"][1] + lead)
                        if "gather" in t
                        else (),
                    )
                    opds.append(Operand("load", load_index(ls), geom[o[1]][3]))
                else:
                    consts.append(float(o[1]))
                    # the constants live in a float64 array; the kernel casts them to the compute type (round to nearest,
                    # as PyTorch converts a Python scalar to the type of the tensor it meets)
                    opds.append(
                        Operand(
                            "const", len(consts) - 1, torch.float64, cpu_scalar=True
                        )
                    )
            attrs = dict(p.attrs)
            if "dim" in attrs:
                attrs["dim"] += lead
            attrs["compute"] = p.compute
            gops.append(GOp(p.name, opds, p.out_dtype, attrs))
            reg_of[p.out_sid] = ridx
        group_last_pos = cur[-1][0]
        outs = []
        for ridx, (pos, k, p) in enumerate(cur):
            o = p.out_sid
            if self.last_read.get(owner[o], -1) > group_last_pos:
                outs.append((ridx, o))
        if not outs:  # nothing is needed outside: keep the last result (cannot happen for live operations)
            outs.append((len(cur) - 1, cur[-1][2].out_sid))
        return GroupSpec(
            ks=[k for _, k, _ in cur],
            shape=shape,
            nd=nd,
            gops=gops,
            loads=loads,
            consts=consts,
            outs=outs,
        )


@dataclass(frozen=True)
class LoadSpec:
    """One way of reading an input: the tensor, and how the coordinates of the group map onto it."""

    slot: int
    shift: tuple = ()  # ((dim, s), ...): coordinate c - s along dim (a part of a concatenation)
    flip: tuple = ()  # dims that are read backwards
    ranges: tuple = ()  # ((dim, lo, hi), ...): only lo <= c < hi is read
    stack_dim: int = -1  # a dim of the group that the input does not have
    gather: tuple = ()  # (index slot, dim): index_select


@dataclass
class GroupSpec:
    ks: list
    shape: tuple
    nd: int
    gops: list
    loads: list  # LoadSpec
    consts: list
    outs: list  # (register, slot)

    @property
    def read_slots(self) -> list:
        """The tensors the kernel gets: one per load, then one index vector per gathering load."""
        return [ls.slot for ls in self.loads] + [
            ls.gather[0] for ls in self.loads if ls.gather
        ]


class GroupRun:
    """The launcher of one group at replay: allocates the outputs, launches the kernel."""

    def __init__(self, spec: GroupSpec, geom, owner, const, meta_of, static=()):
        self.static = tuple(
            static
        )  # outputs that the caller provides (they live in the arena)
        nd = spec.nd
        shape = list(spec.shape) or [1]
        self.n = 1
        for s in shape:
            self.n *= s
        meta = list(shape)
        infos = []
        for ls in spec.loads:
            lshape, lstrides, loff, _ = geom[ls.slot]
            rel = 0 if const[ls.slot] else loff - geom[owner[ls.slot]][2]
            # which dim of the group does each dim of the input correspond to?
            if ls.stack_dim >= 0:
                dims = [d for d in range(nd) if d != ls.stack_dim][-len(lshape) :]
            else:
                dims = [nd - len(lshape) + i for i in range(len(lshape))]
            st = [0] * nd
            gdim = ls.gather[1] if ls.gather else None
            gstride = 0
            for i, d in enumerate(dims):
                stride = lstrides[i]
                if gdim is not None and d == gdim:
                    gstride = stride
                    continue
                if (
                    lshape[i] == 1
                    and shape[d] != 1
                    and not any(r[0] == d for r in ls.ranges)
                ):
                    continue  # broadcast
                if d in ls.flip:
                    rel += (lshape[i] - 1) * stride
                    stride = -stride
                st[d] = stride
            for d, sft in ls.shift:
                rel -= sft * st[d]
            meta += [rel] + st
            if ls.gather:
                meta.append(gstride)
            for d, lo, hi in ls.ranges:
                meta += [lo, hi]
            infos.append(
                fuse.LoadInfo(
                    geom[ls.slot][3],
                    rdims=tuple(r[0] for r in ls.ranges),
                    gdim=gdim,
                )
            )
        dev = meta_of[spec.outs[0][1]][4]  # the device of the first output
        self.out_specs = []
        for _, sid in spec.outs:
            oshape, ostrides, _, odt = geom[sid]
            st = [0] * nd
            for i in range(len(oshape)):
                d = nd - len(oshape) + i
                # an output that is smaller than the group is written by every element along the dims it lacks (the same value)
                st[d] = 0 if (oshape[i] == 1 and shape[d] != 1) else ostrides[i]
            meta += st
            self.out_specs.append((oshape, ostrides, odt))
        self.meta = torch.tensor(meta, dtype=torch.int64, device=dev)
        self.kf = torch.tensor(spec.consts or [0.0], dtype=torch.float64, device=dev)
        outs_dt = [(reg, geom[sid][3]) for reg, sid in spec.outs]
        # a group whose inputs and outputs are all dense arrays of the group's own shape needs no coordinates
        dense = [
            tuple(ls.shift) == ()
            and not ls.flip
            and not ls.ranges
            and ls.stack_dim < 0
            and not ls.gather
            and tuple(geom[ls.slot][0]) == tuple(shape)
            and tuple(geom[ls.slot][1]) == _dense_strides(shape)
            for ls in spec.loads
        ]
        dense_out = [
            tuple(geom[sid][0]) == tuple(shape)
            and tuple(geom[sid][1]) == _dense_strides(shape)
            for _, sid in spec.outs
        ]
        flat = (
            all(dense)
            and all(dense_out)
            and not any(g.name == "select" for g in spec.gops)
        )
        self.source = fuse.gen_source(
            nd, infos, spec.gops, outs_dt, {}, flat_layout=flat
        )
        self.fn = fuse.load_kernel(self.source)
        self.device = dev
        self.grid = ((self.n + BLOCK - 1) // BLOCK, 1, 1)
        self.run = None
        self.all_static = len(self.static) == len(self.out_specs)

    def _compile(self, args):
        ck = self.fn.warmup(
            *args,
            grid=self.grid,
            num_warps=4,
            num_stages=1,
            enable_fp_fusion=False,
            BLOCK=BLOCK,
        )
        ck._init_handles()
        self.run, self.func, self.pk = ck.run, ck.function, ck.packed_metadata

    def __call__(self, *ins):
        if self.all_static:  # every result goes to a buffer of the arena that the caller passes in: nothing to allocate
            args = (*ins, self.meta, self.kf, self.n)
            if self.run is None:
                self._compile(args)
            self.run(
                self.grid[0],
                1,
                1,
                STREAM[0],
                self.func,
                self.pk,
                None,
                None,
                None,
                *args,
            )
            return None
        n_given = len(self.static)
        if n_given:
            given = iter(ins[len(ins) - n_given :])
            ins = ins[: len(ins) - n_given]
            outs = [
                next(given)
                if j in self.static
                else torch.empty_strided(sh, st, dtype=dt, device=self.device)
                for j, (sh, st, dt) in enumerate(self.out_specs)
            ]
        else:
            outs = [
                torch.empty_strided(sh, st, dtype=dt, device=self.device)
                for sh, st, dt in self.out_specs
            ]
        args = (*ins, *outs, self.meta, self.kf, self.n)
        if self.run is None:
            self._compile(args)
        self.run(
            self.grid[0], 1, 1, STREAM[0], self.func, self.pk, None, None, None, *args
        )
        return outs
