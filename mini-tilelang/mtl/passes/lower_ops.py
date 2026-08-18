"""Pass 4：TileOp → 具体 IR（SPEC §5）。

这是「编译器只做调度决策，指令级优化外包给薄模板库」这条原则的兑现处——本 pass
把 copy/gemm/reduce/fill 展开成对 `tl::` 模板符号的调用序列，寄存器分配、指令
调度、循环展开全部交给 nvcc/ptxas。

copy 的四选一级联（裁剪自基线 copy_analysis.cc 的 12 选 1）：
  1. cp.async      —— G→S、最内维 16B 对齐且连续
  2. ldmatrix      —— S→F 且供 mma（在 lower_gemm 内部，不走通用 copy）
  3. 向量化 SIMT   —— 最内维连续且可 128-bit 合并
  4. 标量 SIMT     —— 其余，带边界谓词
"""

from __future__ import annotations

import dataclasses
import math
from typing import Dict, List, Optional, Sequence, Tuple

from .. import ir
from ..ir import (Alloc, Buffer, BufferRegion, Call, Cast, Const, CopyOp, Evaluate,
                  Expr, FillOp, For, GemmOp, IfThenElse, Load, ReduceOp, Select,
                  SeqStmt, Stmt, Store, Var, dtype_bytes, seq, wrap)
from ..layout import FragmentLayout, PaddedLayout, SharedLayout, SwizzleLayout
from . import simplify
from .simplify import divisible_by, simplify_expr


class LoweringError(RuntimeError):
    pass


@dataclasses.dataclass
class Ctx:
    threads: int
    warps_m: int
    warps_n: int
    tid: Var
    #: 生成唯一名字
    counter: List[int] = dataclasses.field(default_factory=lambda: [0])

    @property
    def warps(self) -> int:
        return self.threads // 32

    def name(self, p: str) -> str:
        self.counter[0] += 1
        return f"{p}{self.counter[0]}"


# ===========================================================================
# 索引工具
# ===========================================================================
def prod(xs) -> int:
    n = 1
    for x in xs:
        n *= x
    return n


def smem_index(buf: Buffer, coords: Sequence) -> Expr:
    """shared buffer 的元素偏移：前导维按行主序，末两维走 layout。"""
    lay: SharedLayout = buf.layout
    if lay is None:
        raise LoweringError(f"shared buffer {buf.name} 缺少 layout——Pass 2 未运行")
    lead, (i, j) = list(coords[:-2]), coords[-2:]
    off = lay.offset(i, j)
    if lead:
        lead_shape = list(buf.shape[:len(lead)])
        acc = wrap(0)
        for k, c in enumerate(lead):
            acc = acc * lead_shape[k] + wrap(c)
        off = acc * lay.size() + off
    return simplify_expr(off)


def global_index(buf: Buffer, coords: Sequence) -> Expr:
    strides = buf.strides if buf.strides is not None else buf.default_strides()
    acc = wrap(0)
    for c, s in zip(coords, strides):
        acc = acc + wrap(c) * wrap(s)
    return simplify_expr(acc)


def buf_index(buf: Buffer, coords: Sequence) -> Expr:
    if buf.scope == "shared":
        return smem_index(buf, coords)
    return global_index(buf, coords)


def region_coords(r: BufferRegion, local: Sequence,
                  dims: Optional[Sequence[int]] = None) -> List[Expr]:
    """把迭代坐标加到区域起点上。

    `dims` 指出迭代空间的第 k 维对应 buffer 的第几维——两侧的退化维（extent==1）
    位置未必相同：`Q[b, s0:s0+BM, h, :]` 的退化维在第 0、2 位，而 shared 侧的
    `Q_s` 补齐后退化维在第 0、1 位。用 dims 显式对齐，避免按位置盲配。
    """
    if dims is None:
        return [simplify_expr(wrap(s) + wrap(l)) for s, l in zip(r.starts, local)]
    out = [wrap(s) for s in r.starts]
    for k, d in enumerate(dims):
        out[d] = simplify_expr(out[d] + wrap(local[k]))
    return out


def iter_space(src: BufferRegion, dst: BufferRegion):
    """(迭代 extent, src 的对应维, dst 的对应维)，退化维已剔除。"""
    ss = [i for i, e in enumerate(src.extents) if e != 1]
    dd = [i for i, e in enumerate(dst.extents) if e != 1]
    if not ss:
        ss, dd = [len(src.extents) - 1], [len(dst.extents) - 1]
    ext = [src.extents[i] for i in ss]
    if ext != [dst.extents[i] for i in dd]:
        raise LoweringError(
            f"T.copy 两侧区域尺寸不等：{src.extents} vs {dst.extents}"
            "（SPEC §3.2：区域尺寸取 dst 的 shape）")
    return ext, ss, dd


def needs_bound(r: BufferRegion, d: int) -> bool:
    """第 d 维是否需要边界谓词。"""
    shape_d = r.buffer.shape[d]
    ext = r.extents[d]
    if not isinstance(shape_d, int):
        return True                       # 运行时维：必须查
    if shape_d % ext != 0:
        return True
    return not divisible_by(simplify_expr(wrap(r.starts[d])), ext)


# ===========================================================================
# 数值求值器：编译期核对布局对齐（不进入生成代码）
# ===========================================================================
def ev(e, env: Dict[str, int]) -> int:
    if isinstance(e, int):
        return e
    if isinstance(e, Const):
        return e.value
    if isinstance(e, Var):
        return env[e.name]
    if isinstance(e, ir.BinOp):
        a, b = ev(e.a, env), ev(e.b, env)
        return {"+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b,
                "//": lambda: a // b, "%": lambda: a % b, "^": lambda: a ^ b,
                "<<": lambda: a << b, ">>": lambda: a >> b}[e.op]()
    raise TypeError(f"无法数值求值：{e!r}")


def frag_local_map(src: FragmentLayout, dst: FragmentLayout, threads: int,
                   dims: Sequence[int]) -> List[int]:
    """src 的每个 local 下标映射到 dst 的哪个 local 下标（要求与 thread 无关）。

    与 thread 无关是「无需 shuffle」的充要条件；不成立时报错而非静默插 shuffle
    （SPEC §5 错误策略）。
    """
    table: Optional[List[int]] = None
    for t in range(threads):
        row = []
        for l in range(src.local_size):
            cs = [ev(c, {}) for c in src.coords(Const(l), Const(t))]
            sub = [Const(cs[d]) for d in dims]
            _, dl = dst.index_of(sub)
            row.append(ev(dl, {}))
        if table is None:
            table = row
        elif table != row:
            raise LoweringError(
                "fragment 之间的映射依赖线程号，v0.1 不支持（需要跨线程搬运）。"
                "请检查两个 fragment 的 warp 平铺是否一致——"
                "attention 的 online softmax 应使用 policy=FullRow（SPEC §10.3 M2）。")
    return table


# ===========================================================================
# copy
# ===========================================================================
def lower_copy(op: CopyOp, ctx: Ctx) -> Stmt:
    src, dst = _align_ranks(op.src, op.dst)
    ss, ds = src.buffer.scope, dst.buffer.scope
    iter_space(src, dst)                      # 尺寸一致性检查（退化维已剔除）
    op = CopyOp(src, dst, op.stage)

    if ds == "fragment" or ss == "fragment":
        return _copy_fragment(op, ctx)
    if ss == "global" and ds == "shared" and _cp_async_ok(src, dst):
        return _copy_cp_async(op, ctx)
    return _copy_simt(op, ctx)


def _squeeze(ext: Sequence[int]) -> List[int]:
    out = list(ext)
    while len(out) > 1 and out[0] == 1:
        out.pop(0)
    return out


def _align_ranks(src: BufferRegion, dst: BufferRegion):
    """左侧补 (start=0, extent=1) 使两个区域同秩。

    流水环形化会给 shared buffer 加一个 stage 前导维，而全局侧没有——这是唯一
    会出现秩不等的场合，在这里一次性抹平，下游按同秩处理。
    """
    ns, nd = len(src.extents), len(dst.extents)
    if ns < nd:
        src = _pad_region(src, nd - ns)
    elif nd < ns:
        dst = _pad_region(dst, ns - nd)
    return src, dst


def _pad_region(r: BufferRegion, k: int) -> BufferRegion:
    """给区域左补 k 个退化维；同时造一个同名的 buffer 视图使 rank 对齐。

    视图的 stride 为 0、shape 为 1，故所有下游计算（索引、边界、向量化）都自然
    退化成原来的形式；名字不变，codegen 生成的仍是同一个指针。
    """
    b = r.buffer
    st = b.strides or b.default_strides()
    view = Buffer(b.name, (1,) * k + tuple(b.shape), b.dtype, b.scope, b.layout,
                  (0,) * k + tuple(st))
    view.smem_offset = b.smem_offset
    return BufferRegion(view, [Const(0)] * k + list(r.starts),
                        [1] * k + list(r.extents))


def _cp_async_ok(src: BufferRegion, dst: BufferRegion) -> bool:
    """cp.async 可用性：最内维连续、16B 对齐。"""
    eb = dtype_bytes(src.buffer.dtype)
    vec = 16 // eb
    if src.extents[-1] % vec != 0 or dst.extents[-1] % vec != 0:
        return False
    st = src.buffer.strides or src.buffer.default_strides()
    inner = st[-1]
    if not (isinstance(inner, int) and inner == 1):
        return False
    # 每个 16B chunk 的全局起址须 16B 对齐 → 次内维 stride 必须是 vec 的倍数
    if len(st) >= 2:
        row_stride = st[-2]
        if not (isinstance(row_stride, int) and row_stride % vec == 0):
            return False
    if not divisible_by(simplify_expr(wrap(src.starts[-1])), vec):
        return False
    return True


def _thread_chunks(total: int, threads: int):
    """把 total 个工作项按 tid 步进分给 threads 个线程，返回 (每线程份数, 是否需尾谓词)。"""
    per = (total + threads - 1) // threads
    return per, (total % threads != 0)


def _copy_cp_async(op: CopyOp, ctx: Ctx) -> Stmt:
    src, dst = op.src, op.dst
    eb = dtype_bytes(src.buffer.dtype)
    vec = 16 // eb
    ext, sdims, ddims = iter_space(src, dst)
    inner = ext[-1]
    rows = prod(ext[:-1])
    cpr = inner // vec                      # 每行的 chunk 数
    total = rows * cpr
    per, tail = _thread_chunks(total, ctx.threads)

    stmts: List[Stmt] = []
    for u in range(per):
        cid = simplify_expr(ctx.tid + Const(u * ctx.threads))
        row_lin = cid // cpr
        col = (cid % cpr) * vec
        local = _unflatten(row_lin, ext[:-1]) + [col]
        s_coords = region_coords(src, local, sdims)
        d_coords = region_coords(dst, local, ddims)
        g_off = global_index(src.buffer, s_coords)
        s_off = smem_index(dst.buffer, d_coords)
        addr = Call("smem_addr", [Call("addr_of", [Load(dst.buffer, [s_off])])],
                    "uint32")
        gptr = Call("addr_of", [Load(src.buffer, [g_off])], src.buffer.dtype)

        # 边界：整段越界 → avail=0；最内维尾块 → avail=剩余字节
        avail = _avail_bytes(src, s_coords, vec, eb)
        if avail is None:
            body = Evaluate(Call(f"tl::cp_async<16>", [addr, gptr], "void"))
        else:
            body = Evaluate(Call(f"tl::cp_async_pred<16>", [addr, gptr, avail], "void"))
        if tail and u == per - 1:
            body = IfThenElse(cid < Const(total), body)
        stmts.append(body)

    if op.stage is None:
        # 独立的 G→S 拷贝（不在 T.Pipelined 里）：cp.async 是**异步**的，必须自己
        # 配 commit + wait，否则后面的 __syncthreads 只同步了线程、没同步数据搬运，
        # 读到的是尚未写入的 shared。流水内的拷贝由 Pass 3 统一插桩，不在此重复。
        stmts.append(Evaluate(Call("tl::cp_async_commit", [], "void")))
        stmts.append(Evaluate(Call("tl::cp_async_wait<0>", [], "void")))
    return simplify.simplify_stmt(seq(*stmts))


def _avail_bytes(src: BufferRegion, coords: List[Expr], vec: int,
                 eb: int) -> Optional[Expr]:
    """cp.async 的 src-size 操作数；None 表示无需谓词。"""
    conds = []
    for d in range(len(coords) - 1):
        if needs_bound(src, d):
            conds.append(wrap(coords[d]) < wrap(src.buffer.shape[d]))
    tail_expr = None
    d = len(coords) - 1
    if needs_bound(src, d):
        rem = wrap(src.buffer.shape[d]) - wrap(coords[d])
        tail_expr = Call("min", [rem, Const(vec)], "int32")
    if not conds and tail_expr is None:
        return None
    n_elems = tail_expr if tail_expr is not None else Const(vec)
    nbytes = simplify_expr(n_elems * Const(eb))
    if conds:
        c = conds[0]
        for x in conds[1:]:
            c = c & x
        nbytes = Select(c, nbytes, Const(0, "int32"))
    if tail_expr is not None:
        nbytes = Call("max", [nbytes, Const(0, "int32")], "int32")
    return simplify_expr(nbytes)


def _unflatten(lin: Expr, shape: Sequence[int]) -> List[Expr]:
    """线性下标 → 多维坐标（行主序）。最外维不取模（调用方保证不越界）。"""
    if not shape:
        return []
    shape = list(shape)
    out = []
    for i in range(len(shape)):
        if shape[i] == 1:
            out.append(Const(0))          # 退化维（流水的 stage 前导维等）
            continue
        stride = prod(shape[i + 1:])
        e = wrap(lin) if stride == 1 else wrap(lin) // stride
        if i > 0:
            e = e % shape[i]
        out.append(simplify_expr(e))
    return out


def _copy_simt(op: CopyOp, ctx: Ctx) -> Stmt:
    """向量化 / 标量 SIMT 拷贝（含谓词）。"""
    src, dst = op.src, op.dst
    ext, sdims, ddims = iter_space(src, dst)
    eb = dtype_bytes(dst.buffer.dtype)
    # 向量宽度：两侧最内维都连续且长度整除时才提升
    vec = 1
    # 注意：判据必须落在**各自 buffer 的**最内维上，而不是迭代空间的最后一维。
    # 秩对齐（_align_ranks）会在左侧补退化维，两者会错位——曾因此把行距 130 字节
    # 的 (128,65) 拷贝误判为可 16B 向量化，运行时报 misaligned address。
    si, di = sdims[-1], ddims[-1]
    if src.buffer.dtype == dst.buffer.dtype:
        for cand in (16 // eb, 8 // eb, 4 // eb):
            if cand >= 1 and ext[-1] % cand == 0 and _contig_inner(src) and _contig_inner(dst) \
                    and _row_stride_ok(src, cand) and _row_stride_ok(dst, cand) \
                    and divisible_by(simplify_expr(wrap(src.starts[si])), cand) \
                    and divisible_by(simplify_expr(wrap(dst.starts[di])), cand) \
                    and not needs_bound(src, si) and not needs_bound(dst, di):
                vec = cand
                break
    inner = ext[-1] // vec
    rows = prod(ext[:-1])
    total = rows * inner
    per, tail = _thread_chunks(total, ctx.threads)

    stmts: List[Stmt] = []
    for u in range(per):
        cid = simplify_expr(ctx.tid + Const(u * ctx.threads))
        local = _unflatten(cid // inner, ext[:-1]) + [(cid % inner) * vec]
        s_coords = region_coords(src, local, sdims)
        d_coords = region_coords(dst, local, ddims)
        val = Load(src.buffer, [buf_index(src.buffer, s_coords)], vec)
        pred = _in_bounds(src, s_coords)
        if vec == 1 and pred is not None:
            val = Select(pred, val, Const(0.0 if ir.is_float(src.buffer.dtype) else 0,
                                          src.buffer.dtype))
            pred = None
        st = Store(dst.buffer, [buf_index(dst.buffer, d_coords)], val, vec,
                   _in_bounds(dst, d_coords))
        if pred is not None:
            st = IfThenElse(pred, st)
        if tail and u == per - 1:
            st = IfThenElse(cid < Const(total), st)
        stmts.append(st)
    return simplify.simplify_stmt(seq(*stmts))


def _row_stride_ok(r: BufferRegion, vec: int) -> bool:
    """次内维的步长必须是 vec 的倍数，否则逐行起址不满足向量化的对齐要求。"""
    if r.buffer.scope != "global":
        return True
    st = r.buffer.strides or r.buffer.default_strides()
    for s in st[:-1]:
        if isinstance(s, int) and s != 0 and s % vec != 0:
            return False
        if not isinstance(s, int):
            return False
    return True


def _contig_inner(r: BufferRegion) -> bool:
    if r.buffer.scope == "shared":
        lay = r.buffer.layout
        # swizzle 后行内并非线性，但 16B chunk 内部连续
        return isinstance(lay, PaddedLayout) or (
            isinstance(lay, SwizzleLayout) and True)
    st = r.buffer.strides or r.buffer.default_strides()
    return isinstance(st[-1], int) and st[-1] == 1


def _in_bounds(r: BufferRegion, coords: Sequence[Expr]) -> Optional[Expr]:
    if r.buffer.scope != "global":
        return None
    conds = []
    for d, c in enumerate(coords):
        if needs_bound(r, d):
            conds.append(wrap(c) < wrap(r.buffer.shape[d]))
    if not conds:
        return None
    out = conds[0]
    for x in conds[1:]:
        out = out & x
    return simplify_expr(out)


def _copy_fragment(op: CopyOp, ctx: Ctx) -> Stmt:
    """涉及 fragment 的拷贝：按 fragment 的 local 下标遍历。"""
    src, dst = op.src, op.dst
    stmts: List[Stmt] = []
    if dst.buffer.scope == "fragment" and src.buffer.scope == "fragment":
        sl, dl = src.buffer.layout, dst.buffer.layout
        table = frag_local_map(sl, dl, ctx.threads, list(range(len(dst.extents))))
        for l in range(sl.local_size):
            v = Load(src.buffer, [Const(l)])
            stmts.append(Store(dst.buffer, [Const(table[l])],
                               v if src.buffer.dtype == dst.buffer.dtype
                               else Cast(dst.buffer.dtype, v)))
        return seq(*stmts)

    if dst.buffer.scope == "fragment":
        lay: FragmentLayout = dst.buffer.layout
        _, sdims, _ = iter_space(src, dst)
        for l in range(lay.local_size):
            local = lay.coords(Const(l), ctx.tid)
            s_coords = region_coords(src, local, sdims)
            val = Load(src.buffer, [buf_index(src.buffer, s_coords)])
            pred = _in_bounds(src, s_coords)
            if pred is not None:
                val = Select(pred, val, Const(0.0, src.buffer.dtype))
            if src.buffer.dtype != dst.buffer.dtype:
                val = Cast(dst.buffer.dtype, val)
            stmts.append(Store(dst.buffer, [Const(l)], val))
        return simplify.simplify_stmt(seq(*stmts))

    # src 是 fragment
    lay = src.buffer.layout
    ddims = [i for i, e in enumerate(dst.extents) if e != 1] or [len(dst.extents) - 1]
    ext = [dst.extents[i] for i in ddims]
    if len(ext) != len(lay.shape):
        raise LoweringError(
            f"fragment {src.buffer.name} 的维数 {len(lay.shape)} 与目标区域"
            f"{ext} 不匹配")
    for l in range(lay.local_size):
        local = lay.coords(Const(l), ctx.tid)
        d_coords = region_coords(dst, local, ddims)
        val = Load(src.buffer, [Const(l)])
        if src.buffer.dtype != dst.buffer.dtype:
            val = Cast(dst.buffer.dtype, val)
        pred = _in_bounds(dst, d_coords)
        # fragment 比目标区域大时（decode 把 G 个有效头 pad 到 block_H），
        # 只写回落在区域内的那些行——否则会踩到相邻头组的输出。
        for k, e in enumerate(ext):
            if lay.shape[k] > e:
                c = simplify_expr(wrap(local[k]) < Const(e))
                pred = c if pred is None else (pred & c)
        stmts.append(Store(dst.buffer, [buf_index(dst.buffer, d_coords)], val, 1,
                           simplify_expr(pred) if pred is not None else None))
    return simplify.simplify_stmt(seq(*stmts))


# ===========================================================================
# fill
# ===========================================================================
def lower_fill(op: FillOp, ctx: Ctx) -> Stmt:
    dst = op.dst
    if dst.buffer.scope == "fragment":
        lay: FragmentLayout = dst.buffer.layout
        return seq(*[Store(dst.buffer, [Const(l)], op.value)
                     for l in range(lay.local_size)])
    dims = [i for i, e in enumerate(dst.extents) if e != 1] or \
           [len(dst.extents) - 1]
    ext = [dst.extents[i] for i in dims]
    total = prod(ext)
    per, tail = _thread_chunks(total, ctx.threads)
    stmts = []
    for u in range(per):
        cid = simplify_expr(ctx.tid + Const(u * ctx.threads))
        local = _unflatten(cid, ext)
        coords = region_coords(dst, local, dims)
        st = Store(dst.buffer, [buf_index(dst.buffer, coords)], op.value, 1,
                   _in_bounds(dst, coords))
        if tail and u == per - 1:
            st = IfThenElse(cid < Const(total), st)
        stmts.append(st)
    return simplify.simplify_stmt(seq(*stmts))


# ===========================================================================
# reduce
# ===========================================================================
_IDENT = {"sum": 0.0, "max": float("-inf")}
_OPNAME = {"sum": "tl::SumOp", "max": "tl::MaxOp"}


def lower_reduce(op: ReduceOp, ctx: Ctx) -> Stmt:
    src, dst = op.src, op.dst
    if src.buffer.scope != "fragment" or dst.buffer.scope != "fragment":
        raise LoweringError("T.reduce_* 的两侧都必须是 fragment（SPEC §3.2）")
    sl: FragmentLayout = src.buffer.layout
    dl: FragmentLayout = dst.buffer.layout
    keep = [d for d in range(len(sl.shape)) if d != op.dim]
    table = frag_local_map(sl, dl, ctx.threads, keep)

    tmp = Buffer(ctx.name("_red"), (dl.local_size,), "float32", "local")
    stmts: List[Stmt] = []
    ident = Const(_IDENT[op.op], "float32")
    for l in range(dl.local_size):
        stmts.append(Store(tmp, [Const(l)], ident))
    # 线程内累加
    for l in range(sl.local_size):
        d = table[l]
        cur = Load(tmp, [Const(d)])
        v = Load(src.buffer, [Const(l)])
        if src.buffer.dtype != "float32":
            v = Cast("float32", v)
        acc = (cur + v) if op.op == "sum" else Call("max", [cur, v], "float32")
        stmts.append(Store(tmp, [Const(d)], acc))
    # 跨线程蝶形
    bits = sl.lane_bits_along(op.dim)
    if sl.warps_along(op.dim) > 1:
        raise LoweringError(
            f"归约轴（dim={op.dim}）跨 {sl.warps_along(op.dim)} 个 warp，"
            "v0.1 不支持跨 warp 归约。attention 请用 policy=FullRow 使归约轴"
            "落在单个 warp 内（SPEC §10.3 M2 交付物）。")
    if bits:
        for l in range(dl.local_size):
            stmts.append(Store(tmp, [Const(l)], Call(
                f"tl::warp_allreduce<{_OPNAME[op.op]}, {bits}>",
                [Load(tmp, [Const(l)])], "float32")))
    # 写回 dst
    for l in range(dl.local_size):
        v = Load(tmp, [Const(l)])
        if not op.clear:
            cur = Load(dst.buffer, [Const(l)])
            v = (cur + v) if op.op == "sum" else Call("max", [cur, v], "float32")
        stmts.append(Store(dst.buffer, [Const(l)], v))
    return Alloc(tmp, seq(*stmts))


# ===========================================================================
# gemm
# ===========================================================================
def lower_gemm(op: GemmOp, ctx: Ctx) -> Stmt:
    C = op.C
    cl: FragmentLayout = C.buffer.layout
    if cl is None:
        raise LoweringError("gemm 的 C 必须是已定 layout 的 fragment（SPEC §3.2）")
    BM, BN = C.extents[-2:]
    BK = op.A.extents[-2] if op.transpose_A else op.A.extents[-1]
    for r, nm in ((op.A, "A"), (op.B, "B"), (op.C, "C")):
        if any(e != 1 for e in r.extents[:-2]):
            raise LoweringError(f"gemm 的 {nm} 区域前导维必须为 1，实得 {r.extents}")

    # warp 平铺直接读自 C 的 fragment layout——policy 的差异（Square/FullRow）
    # 已经在 Pass 2 定 layout 时消解，Pass 4 不需要再认识 policy。
    wm, wn = cl.warps_along(0), cl.warps_along(1)
    if BM % (16 * wm) or BN % (8 * wn) or BK % 16:
        raise LoweringError(
            f"gemm tile ({BM},{BN},{BK}) 不满足 mma m16n8k16 的整除约束"
            f"（M%{16 * wm}==0, N%{8 * wn}==0, K%16==0）——SPEC §3.2")
    mt, nt = BM // (16 * wm), BN // (8 * wn)
    kt = BK // 16
    if nt % 2 and nt != 1:
        raise LoweringError(f"每 warp 的 n-tile 数 {nt} 须为偶数或 1（ldmatrix x4/x2 配对）")

    dt = op.B.buffer.dtype
    if dt not in ("float16", "bfloat16"):
        raise LoweringError(f"gemm 操作数 dtype 须为 fp16/bf16，实得 {dt}")
    if op.A.buffer.scope != "fragment" and op.A.buffer.dtype != dt:
        raise LoweringError(f"gemm 的 A/B dtype 不一致：{op.A.buffer.dtype} vs {dt}")
    mma = "tl::mma_m16n8k16_f16" if dt == "float16" else "tl::mma_m16n8k16_bf16"

    lane = ctx.tid % 32
    warp = ctx.tid // 32
    w_m = warp // wn
    w_n = warp % wn
    m_off = w_m * (mt * 16)
    n_off = w_n * (nt * 8)

    a_frag = Buffer(ctx.name("_a"), (mt * 4,), "uint32", "local")
    b_frag = Buffer(ctx.name("_b"), (nt * 2,), "uint32", "local")

    body: List[Stmt] = []
    if op.clear_accum:
        for l in range(cl.local_size):
            body.append(Store(C.buffer, [Const(l)], Const(0.0, "float32")))

    for kk in range(kt):
        k_base = kk * 16
        # ---- A ----
        if op.A.buffer.scope == "fragment":
            body.extend(_pack_a_from_fragment(op, ctx, a_frag, mt, kk))
        else:
            for mi in range(mt):
                body.append(_ldm_a(op, ctx, a_frag, mi, m_off + mi * 16, k_base, lane))
        # ---- B ----
        nj = 0
        while nj < nt:
            pair = 2 if nt - nj >= 2 else 1
            body.append(_ldm_b(op, ctx, b_frag, nj, n_off + nj * 8, k_base, lane, pair))
            nj += pair
        # ---- mma ----
        for mi in range(mt):
            for ni in range(nt):
                cptr = Call("addr_of", [Load(C.buffer, [Const((mi * nt + ni) * 4)])])
                aptr = Call("addr_of", [Load(a_frag, [Const(mi * 4)])])
                bptr = Call("addr_of", [Load(b_frag, [Const(ni * 2)])])
                body.append(Evaluate(Call(mma, [cptr, aptr, bptr], "void")))

    return Alloc(a_frag, Alloc(b_frag, simplify.simplify_stmt(seq(*body))))


def _ldm_addr(buf: Buffer, region: BufferRegion, row, col) -> Expr:
    coords = list(region.starts[:-2]) + [wrap(region.starts[-2]) + wrap(row),
                                         wrap(region.starts[-1]) + wrap(col)]
    off = smem_index(buf, coords)
    return Call("smem_addr", [Call("addr_of", [Load(buf, [off])])], "uint32")


def _ldm_a(op: GemmOp, ctx: Ctx, a_frag: Buffer, mi: int, m_base, k_base: int,
           lane: Expr) -> Stmt:
    """A 的一个 (16m × 16k) 分片 → 4 个寄存器。"""
    buf = op.A.buffer
    dptr = Call("addr_of", [Load(a_frag, [Const(mi * 4)])])
    if not op.transpose_A:
        # A 存 (M, K)，k 连续 → 非 trans
        row = wrap(m_base) + (lane % 8) + (lane // 8) % 2 * 8
        col = Const(k_base) + (lane // 16) * 8
        addr = _ldm_addr(buf, op.A, row, col)
        return Evaluate(Call("tl::ldmatrix_x4", [dptr, addr], "void"))
    # A 存 (K, M)，m 连续 → trans
    row = Const(k_base) + (lane % 8) + (lane // 16) * 8
    col = wrap(m_base) + (lane // 8) % 2 * 8
    addr = _ldm_addr(buf, op.A, row, col)
    return Evaluate(Call("tl::ldmatrix_x4_trans", [dptr, addr], "void"))


def _ldm_b(op: GemmOp, ctx: Ctx, b_frag: Buffer, nj: int, n_base, k_base: int,
           lane: Expr, pair: int) -> Stmt:
    buf = op.B.buffer
    dptr = Call("addr_of", [Load(b_frag, [Const(nj * 2)])])
    sfx = "x4" if pair == 2 else "x2"
    if not op.transpose_B:
        # B 存 (K, N)，n 连续、k 跨步 → trans
        if pair == 2:
            row = Const(k_base) + (lane % 8) + (lane // 8) % 2 * 8
            col = wrap(n_base) + (lane // 16) * 8
        else:
            row = Const(k_base) + (lane % 8) + (lane // 8) % 2 * 8
            col = wrap(n_base)
        addr = _ldm_addr(buf, op.B, row, col)
        return Evaluate(Call(f"tl::ldmatrix_{sfx}_trans", [dptr, addr], "void"))
    # B 存 (N, K)，k 连续 → 非 trans
    if pair == 2:
        row = wrap(n_base) + (lane % 8) + (lane // 16) * 8
        col = Const(k_base) + (lane // 8) % 2 * 8
    else:
        row = wrap(n_base) + (lane % 8)
        col = Const(k_base) + (lane // 8) % 2 * 8
    addr = _ldm_addr(buf, op.B, row, col)
    return Evaluate(Call(f"tl::ldmatrix_{sfx}", [dptr, addr], "void"))


def _pack_a_from_fragment(op: GemmOp, ctx: Ctx, a_frag: Buffer, mt: int,
                          kk: int) -> List[Stmt]:
    """A 来自寄存器（FA-2 的 P@V）。

    上一个 gemm 的 C 累加器布局与本次 A 操作数布局在寄存器级**逐一对应**，
    无需任何 shuffle：C 的相邻两个 n-tile（各 8 列）正好拼成 A 的一个 k16 分片。
    这是 online softmax 能全程留在寄存器里的原因。
    """
    A = op.A
    al: FragmentLayout = A.buffer.layout
    if al is None:
        raise LoweringError("作为 gemm 操作数的 fragment 必须已定 layout")
    nt_src = al.shape[1] // 8 // al.warps_along(1)
    if al.warps_along(1) != 1:
        raise LoweringError(
            "A 作为 fragment 时要求归约轴不跨 warp（policy=FullRow）——SPEC §10.3")
    out: List[Stmt] = []
    for mi in range(mt):
        base0 = (mi * nt_src + 2 * kk) * 4
        base1 = (mi * nt_src + 2 * kk + 1) * 4
        for r, (b, o) in enumerate([(base0, 0), (base0, 2), (base1, 0), (base1, 2)]):
            lo = Cast(op.B.buffer.dtype, Load(A.buffer, [Const(b + o)]))
            hi = Cast(op.B.buffer.dtype, Load(A.buffer, [Const(b + o + 1)]))
            out.append(Store(a_frag, [Const(mi * 4 + r)],
                             Call("tl::pack2", [lo, hi], "uint32")))
    return out


# ===========================================================================
# pass 驱动
# ===========================================================================
def run(func: ir.PrimFunc, ctx: Ctx) -> ir.PrimFunc:
    def fs(s):
        if isinstance(s, Evaluate) and isinstance(s.value, ir.TileOp):
            v = s.value
            if isinstance(v, CopyOp):
                return lower_copy(v, ctx)
            if isinstance(v, GemmOp):
                return lower_gemm(v, ctx)
            if isinstance(v, FillOp):
                return lower_fill(v, ctx)
            if isinstance(v, ReduceOp):
                return lower_reduce(v, ctx)
            if isinstance(v, ir.AsyncCommit):
                return Evaluate(Call("tl::cp_async_commit", [], "void"))
            if isinstance(v, ir.AsyncWait):
                return Evaluate(Call(f"tl::cp_async_wait<{v.n}>", [], "void"))
            if isinstance(v, ir.SyncThreads):
                return Evaluate(Call("__syncthreads", [], "void"))
            raise LoweringError(f"未知 TileOp：{type(v).__name__}")
        return s

    func.body = ir.map_stmt(func.body, fs)
    return func


def rewrite_shared_indices(func: ir.PrimFunc) -> ir.PrimFunc:
    """把 shared buffer 上「多维逻辑下标」的 Load/Store 统一改写成 layout 偏移。

    lower_copy / lower_gemm 生成的访问本来就走 `smem_index`，但 **parser 直接产生
    的**访问不会——`T.Parallel` 体内的 `S[i, j] = ...` 就是这种。若不在这里统一
    改写，codegen 会按默认 stride 展平，于是写入绕过了 swizzle 而读取（经 copy）
    走 swizzle，两边对不上：症状是「部分元素正确、部分错位」，极难从数值上反推。
    """
    def fe(e):
        if isinstance(e, Load) and e.buffer.scope == "shared" and len(e.indices) > 1:
            return Load(e.buffer, [smem_index(e.buffer, e.indices)], e.lanes)
        return e

    def fs(s):
        if isinstance(s, Store):
            idx = s.indices
            if s.buffer.scope == "shared" and len(idx) > 1:
                idx = [smem_index(s.buffer, idx)]
            return Store(s.buffer, [ir.map_expr(i, fe) for i in idx],
                         ir.map_expr(s.value, fe), s.lanes,
                         ir.map_expr(s.pred, fe) if s.pred is not None else None)
        if isinstance(s, IfThenElse):
            return IfThenElse(ir.map_expr(s.cond, fe), s.then_, s.else_)
        if isinstance(s, Evaluate) and isinstance(s.value, Expr):
            return Evaluate(ir.map_expr(s.value, fe))
        if isinstance(s, For):
            return For(s.var, ir.map_expr(s.extent, fe), s.kind, s.body,
                       s.num_stages, s.bind, ir.map_expr(s.begin, fe))
        return s

    func.body = ir.map_stmt(func.body, fs)
    return func
