"""Pass 6：shared memory 排布 + 同步插入（SPEC §5）。

两件事分处不同时机（都属本 pass 的职责）：

* `insert_sync` —— 在 **lower 之前**跑。此时 tile op 还是不透明节点，「谁读谁写
  哪个 buffer」一目了然（不变量 I1 的直接红利）；lower 之后要从成千上万条
  Load/Store 里反推同一件事，既慢又易错。
* `plan_smem`  —— 在 lower 之后跑，给每个 shared buffer 定字节偏移（不变量 I3），
  并按 §2.2 运行时查询到的上限校验总量。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set, Tuple

from .. import ir
from ..ir import (Alloc, Buffer, CopyOp, Evaluate, FillOp, For, GemmOp, IfThenElse,
                  KernelLaunch, ReduceOp, SeqStmt, Stmt, Store, SyncThreads)


class SmemOverflow(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# 同步插入
# ---------------------------------------------------------------------------
def _rw_sets(s: Stmt) -> Tuple[Set[str], Set[str]]:
    """(读到的 shared buffer 名, 写到的 shared buffer 名)。"""
    reads: Set[str] = set()
    writes: Set[str] = set()

    def add(r, to):
        if r.buffer.scope == "shared":
            to.add(r.buffer.name)

    for x in ir.post_order_stmts(s):
        if isinstance(x, Evaluate) and isinstance(x.value, ir.TileOp):
            v = x.value
            if isinstance(v, CopyOp):
                add(v.src, reads)
                add(v.dst, writes)
            elif isinstance(v, GemmOp):
                add(v.A, reads)
                add(v.B, reads)
            elif isinstance(v, FillOp):
                add(v.dst, writes)
            elif isinstance(v, ReduceOp):
                add(v.src, reads)
                add(v.dst, writes)
        elif isinstance(x, Store):
            if x.buffer.scope == "shared":
                writes.add(x.buffer.name)
            # 右值与下标里的 shared 读同样要记——`T.Parallel` 体内的
            # `Ys[i,j] = Xs[i,j] * 2` 就是这种形态，漏掉它会少插一次同步，
            # 表现为 grid 较大时才偶发的数值错误。
            for e in _iter_exprs(x.value):
                if isinstance(e, ir.Load) and e.buffer.scope == "shared":
                    reads.add(e.buffer.name)
            for i in x.indices:
                for e in _iter_exprs(i):
                    if isinstance(e, ir.Load) and e.buffer.scope == "shared":
                        reads.add(e.buffer.name)
        elif isinstance(x, IfThenElse):
            for e in _iter_exprs(x.cond):
                if isinstance(e, ir.Load) and e.buffer.scope == "shared":
                    reads.add(e.buffer.name)
        elif isinstance(x, Evaluate) and isinstance(x.value, ir.Expr):
            for e in _iter_exprs(x.value):
                if isinstance(e, ir.Load) and e.buffer.scope == "shared":
                    reads.add(e.buffer.name)
    return reads, writes


def _has_sync(s: Stmt) -> bool:
    return any(isinstance(x, Evaluate) and isinstance(x.value, SyncThreads)
               for x in ir.post_order_stmts(s))


def insert_sync(body: Stmt) -> Stmt:
    """在同一条语句序列里出现「写后读 / 读后写」同一 shared buffer 时插同步。

    保守起步（SPEC §11 风险表：cp.async 流水竞态用保守 sync 起步 + racecheck 进 CI）。
    已由 Pass 3 显式插过同步的位置不重复插。
    """
    def fs(s):
        if not isinstance(s, SeqStmt):
            return s
        out: List[Stmt] = []
        pending_r: Set[str] = set()
        pending_w: Set[str] = set()
        for st in s.stmts:
            r, w = _rw_sets(st)
            conflict = bool(w & (pending_r | pending_w)) or bool(r & pending_w)
            if conflict and out and not _has_sync(out[-1]) and not _has_sync(st):
                out.append(Evaluate(SyncThreads()))
                pending_r, pending_w = set(), set()
            out.append(st)
            pending_r |= r
            pending_w |= w
        return SeqStmt(out)

    return ir.map_stmt(body, fs)


# ---------------------------------------------------------------------------
# smem 排布
# ---------------------------------------------------------------------------
def _collect_shared(s: Stmt) -> List[Buffer]:
    out, seen = [], set()
    for x in ir.post_order_stmts(s):
        if isinstance(x, Alloc) and x.buffer.scope == "shared":
            if id(x.buffer) not in seen:
                seen.add(id(x.buffer))
                out.append(x.buffer)
    return out


def _top_level(body: Stmt) -> List[Stmt]:
    """剥掉 Alloc 外壳后的顶层语句序列。"""
    while isinstance(body, Alloc):
        body = body.body
    return list(body.stmts) if isinstance(body, SeqStmt) else [body]


def _touched(s: Stmt) -> Set[str]:
    """一条语句（含其全部子树）碰到的 shared buffer 名。

    以**名字**而非对象身份为键：秩对齐会给同一个 buffer 造视图对象（见
    lower_ops._pad_region），按身份统计会漏掉 cp.async 那一侧的写入，进而把仍然
    存活的 buffer 误判为已死、错误复用其内存。
    """
    out: Set[str] = set()
    for x in ir.post_order_stmts(s):
        if isinstance(x, Evaluate) and isinstance(x.value, ir.TileOp):
            for r in _regions(x.value):
                if r.buffer.scope == "shared":
                    out.add(r.buffer.name)
        if isinstance(x, Store):
            if x.buffer.scope == "shared":
                out.add(x.buffer.name)
            for e in _iter_exprs(x.value):
                if isinstance(e, ir.Load) and e.buffer.scope == "shared":
                    out.add(e.buffer.name)
            for i in x.indices:
                for e in _iter_exprs(i):
                    if isinstance(e, ir.Load) and e.buffer.scope == "shared":
                        out.add(e.buffer.name)
        elif isinstance(x, Evaluate) and isinstance(x.value, ir.Expr):
            for e in _iter_exprs(x.value):
                if isinstance(e, ir.Load) and e.buffer.scope == "shared":
                    out.add(e.buffer.name)
    return out


def _lifetimes(body: Stmt) -> Tuple[Dict[str, Tuple[int, int]], List[bool]]:
    """按**顶层语句**计生命周期：循环整体算一个点。

    这一点很要紧——循环体内「先写后读」的 buffer 跨迭代边界仍然存活，若按语句
    下标细算，K_s 与 V_s 会因为分别只在 gemm1 / gemm2 附近被读到而被判为互不重叠，
    从而共用同一段 shared，在卡上表现为随机数值错误。
    """
    top = _top_level(body)
    span: Dict[str, List[int]] = {}
    has_sync: List[bool] = []
    for i, st in enumerate(top):
        for n in _touched(st):
            if n in span:
                span[n][0] = min(span[n][0], i)
                span[n][1] = max(span[n][1], i)
            else:
                span[n] = [i, i]
        has_sync.append(_has_sync(st) or _is_sync(st))
    return {k: (v[0], v[1]) for k, v in span.items()}, has_sync


def _is_sync(s: Stmt) -> bool:
    return (isinstance(s, Evaluate)
            and (isinstance(s.value, SyncThreads)
                 or (isinstance(s.value, ir.Call) and s.value.name == "__syncthreads")))


def _regions(v):
    if isinstance(v, CopyOp):
        return [v.src, v.dst]
    if isinstance(v, GemmOp):
        return [v.A, v.B, v.C]
    if isinstance(v, FillOp):
        return [v.dst]
    if isinstance(v, ReduceOp):
        return [v.src, v.dst]
    return []


def _iter_exprs(e):
    if not isinstance(e, ir.Expr):
        return
    yield e
    for attr in ("a", "b", "x", "cond", "base"):
        sub = getattr(e, attr, None)
        if isinstance(sub, ir.Expr):
            yield from _iter_exprs(sub)
    for lst in ("args", "indices"):
        for sub in getattr(e, lst, []) or []:
            yield from _iter_exprs(sub)


def plan_smem(func: ir.PrimFunc, limit: int) -> ir.PrimFunc:
    """给 shared buffer 定偏移；生命周期不重叠者复用同一段。"""
    def fs(s):
        if not isinstance(s, KernelLaunch):
            return s
        bufs = _collect_shared(s.body)
        if not bufs:
            s.smem_bytes = 0
            return s
        spans, has_sync = _lifetimes(s.body)
        # 按体积降序装箱：大的先放，小的填空隙
        order = sorted(bufs, key=lambda b: -_bytes(b))
        placed: List[Tuple[int, int, Tuple[int, int]]] = []   # (off, end, span)
        total = 0
        need_sync_at: Set[int] = set()
        for b in order:
            n = _bytes(b)
            sp = spans.get(b.name, (0, 1 << 30))
            off, boundaries = 0, []
            while True:
                clash = None
                for (o, e, s2) in placed:
                    if off < e and o < off + n and _overlap(sp, s2):
                        clash = e
                        break
                if clash is None:
                    break
                off = _align(clash, 16)
            for (o, e, s2) in placed:
                if off < e and o < off + n:
                    # 复用了别人的空间：两段生命周期之间必须有一次 __syncthreads，
                    # 否则本 buffer 的首次写入可能与其他 warp 对前一个 buffer 的
                    # 读取并发（别名竞态，racecheck 会抓到）。
                    boundaries.append(max(sp[0], s2[0]))
            for bnd in boundaries:
                need_sync_at.add(bnd)
            b.smem_offset = off
            placed.append((off, off + n, sp))
            total = max(total, off + n)
        total = _align(total, 16)
        if need_sync_at:
            s.body = _insert_alias_sync(s.body, need_sync_at, has_sync)
        if total > limit:
            raise SmemOverflow(
                f"kernel {s.name!r} 需要 {total} 字节 shared memory，"
                f"超出目标架构上限 {limit} 字节（SPEC §5 Pass 6：排布总量超限须报错）。"
                "请减小 tile 尺寸或 num_stages。")
        s.smem_bytes = total
        return s

    func.body = ir.map_stmt(func.body, fs)
    return func


def _insert_alias_sync(body: Stmt, at: Set[int], has_sync: List[bool]) -> Stmt:
    """在指定的顶层语句之前插同步（该处已有同步则不重复插）。"""
    shell: List[Buffer] = []
    inner = body
    while isinstance(inner, Alloc):
        shell.append(inner.buffer)
        inner = inner.body
    top = list(inner.stmts) if isinstance(inner, SeqStmt) else [inner]
    out: List[Stmt] = []
    for i, st in enumerate(top):
        if i in at and not (has_sync[i] or (i > 0 and has_sync[i - 1])):
            out.append(Evaluate(ir.Call("__syncthreads", [], "void")))
        out.append(st)
    new: Stmt = SeqStmt(out)
    for b in reversed(shell):
        new = Alloc(b, new)
    return new


def _bytes(b: Buffer) -> int:
    lay = b.layout
    n = lay.size() if lay is not None and hasattr(lay, "size") else None
    if n is None:
        n = 1
        for x in b.shape:
            n *= x
    else:
        lead = 1
        for x in b.shape[:-2]:
            lead *= x
        n *= lead
    return _align(n * ir.dtype_bytes(b.dtype), 16)


def _align(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def _overlap(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return not (a[1] < b[0] or b[1] < a[0])
