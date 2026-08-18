"""Pass 5：线程绑定 + 向量化（SPEC §5）。

`T.Parallel` 的语义是「逐元素循环嵌套，映射到线程」。它有两种落法，取决于体内
碰到的是寄存器还是内存：

* **fragment 驱动**：体内访问 fragment 时，迭代空间就是该 fragment 的 local 下标
  空间——线程持有哪些元素由 Pass 2 定的布局说了算，Pass 5 只是把它展开。这条路径
  不产生任何跨线程搬运，也正因如此，参与同一个 Parallel 的多个 fragment 必须布局
  相容（否则报错，不静默插 shuffle）。
* **内存驱动**：全部操作数在 shared/global 时，把迭代空间摊平、按 threads 切分
  （尾数用谓词），最内层连续访问合并成 128-bit。

不变量 I3：本 pass 之后不再存在 kind='parallel' 的 For。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .. import ir
from ..ir import (Buffer, Const, Expr, For, IfThenElse, Load, SeqStmt, Stmt,
                  Store, Var, dtype_bytes, seq, wrap)
from ..layout import FragmentLayout
from . import lower_ops, simplify
from .simplify import divisible_by, simplify_expr


class BindError(RuntimeError):
    pass


def _peel(s: For) -> Tuple[List[Var], List[int], Stmt]:
    """剥出连续的 parallel 嵌套。"""
    vs, ext = [], []
    cur: Stmt = s
    while isinstance(cur, For) and cur.kind == "parallel":
        n = simplify.const_int(cur.extent)
        if n is None:
            raise BindError(
                "T.Parallel 的循环上界必须是编译期常量（SPEC §3.4：运行时标量只允许"
                "出现在 grid 表达式、循环上界与边界谓词——此处需要它在编译期已知"
                "以决定线程映射）。")
        vs.append(cur.var)
        ext.append(n)
        cur = cur.body
    return vs, ext, cur


def _frag_accesses(body: Stmt, vs: List[Var]) -> List[Tuple[Buffer, List[int]]]:
    """体内的 fragment 访问，及其索引用到的是哪几个 parallel 变量。"""
    out: List[Tuple[Buffer, List[int]]] = []
    seen = set()

    def visit_expr(e):
        if isinstance(e, Load) and e.buffer.scope == "fragment":
            record(e.buffer, e.indices)
        for sub in _children(e):
            visit_expr(sub)

    def record(buf, indices):
        dims = []
        for idx in indices:
            if not isinstance(idx, Var) or idx not in vs:
                raise BindError(
                    f"fragment {buf.name!r} 在 T.Parallel 体内的下标必须直接是"
                    f"循环变量（实得 {idx!r}）。v0.1 不支持对寄存器 tile 做重排"
                    "访问——它需要跨线程搬运（SPEC §3.2 T.Parallel：体内仅允许"
                    "逐元素读写与标量运算）。")
            dims.append(vs.index(idx))
        key = (id(buf), tuple(dims))
        if key not in seen:
            seen.add(key)
            out.append((buf, dims))

    for st in ir.post_order_stmts(body):
        if isinstance(st, Store):
            if st.buffer.scope == "fragment":
                record(st.buffer, st.indices)
            visit_expr(st.value)
            for i in st.indices:
                visit_expr(i)
        elif isinstance(st, ir.Evaluate) and isinstance(st.value, ir.Expr):
            visit_expr(st.value)
        elif isinstance(st, IfThenElse):
            visit_expr(st.cond)
    return out


def _children(e):
    for attr in ("a", "b", "x", "cond", "base"):
        sub = getattr(e, attr, None)
        if isinstance(sub, ir.Expr):
            yield sub
    for lst in ("args", "indices"):
        for sub in getattr(e, lst, []) or []:
            if isinstance(sub, ir.Expr):
                yield sub


def _rewrite_frag(body: Stmt, tables: Dict[Tuple[int, tuple], List[int]],
                  vs: List[Var], l: int) -> Stmt:
    """把 fragment 的多维下标换成 local 下标常量。"""
    def key_of(buf, indices):
        dims = tuple(vs.index(i) for i in indices)
        return (id(buf), dims)

    def fe(e):
        if isinstance(e, Load) and e.buffer.scope == "fragment":
            return Load(e.buffer, [Const(tables[key_of(e.buffer, e.indices)][l])])
        return e

    def fs(st):
        if isinstance(st, Store) and st.buffer.scope == "fragment":
            st = Store(st.buffer, [Const(tables[key_of(st.buffer, st.indices)][l])],
                       st.value, st.lanes, st.pred)
        if isinstance(st, Store):
            return Store(st.buffer, [ir.map_expr(i, fe) for i in st.indices],
                         ir.map_expr(st.value, fe), st.lanes,
                         ir.map_expr(st.pred, fe) if st.pred is not None else None)
        if isinstance(st, IfThenElse):
            return IfThenElse(ir.map_expr(st.cond, fe), st.then_, st.else_)
        if isinstance(st, ir.Evaluate) and isinstance(st.value, ir.Expr):
            return ir.Evaluate(ir.map_expr(st.value, fe))
        return st

    return ir.map_stmt(body, fs)


def lower_parallel(s: For, ctx: lower_ops.Ctx) -> Stmt:
    vs, ext, body = _peel(s)
    frags = _frag_accesses(body, vs)

    if frags:
        # ---- fragment 驱动 ----
        driver_buf, driver_dims = max(frags, key=lambda p: p[0].layout.local_size)
        drv: FragmentLayout = driver_buf.layout
        if list(driver_dims) != list(range(len(ext))):
            raise BindError(
                f"驱动 fragment {driver_buf.name!r} 只用到了 T.Parallel 的部分维度"
                f"{driver_dims}；v0.1 要求至少有一个 fragment 覆盖全部维度。")
        tables: Dict[Tuple[int, tuple], List[int]] = {}
        for buf, dims in frags:
            if id(buf) == id(driver_buf) and tuple(dims) == tuple(driver_dims):
                tables[(id(buf), tuple(dims))] = list(range(drv.local_size))
            else:
                tables[(id(buf), tuple(dims))] = lower_ops.frag_local_map(
                    drv, buf.layout, ctx.threads, dims)
        out: List[Stmt] = []
        for l in range(drv.local_size):
            coords = drv.coords(Const(l), ctx.tid)
            b = _rewrite_frag(body, tables, vs, l)
            b = ir.subst(b, {v: simplify_expr(c) for v, c in zip(vs, coords)})
            out.append(b)
        return simplify.simplify_stmt(seq(*out))

    # ---- 内存驱动 ----
    vec = _vector_width(body, ext)
    inner = ext[-1] // vec
    total = 1
    for e in ext[:-1]:
        total *= e
    total *= inner
    per = (total + ctx.threads - 1) // ctx.threads
    tail = total % ctx.threads != 0
    out = []
    for u in range(per):
        cid = simplify_expr(ctx.tid + Const(u * ctx.threads))
        coords = lower_ops._unflatten(cid, list(ext[:-1]) + [inner])
        coords[-1] = simplify_expr(coords[-1] * vec)
        b = ir.subst(body, {v: c for v, c in zip(vs, coords)})
        if vec > 1:
            b = _widen(b, vec)
        if tail and u == per - 1:
            b = IfThenElse(cid < Const(total), b)
        out.append(b)
    return simplify.simplify_stmt(seq(*out))


def _vector_width(body: Stmt, ext: Sequence[int]) -> int:
    """只对「单条纯拷贝」做 128-bit 合并；含标量运算时保持标量。"""
    stmts = body.stmts if isinstance(body, SeqStmt) else [body]
    if len(stmts) != 1 or not isinstance(stmts[0], Store):
        return 1
    st = stmts[0]
    if not isinstance(st.value, Load) or st.pred is not None:
        return 1
    if st.buffer.dtype != st.value.buffer.dtype:
        return 1
    if st.buffer.scope == "fragment" or st.value.buffer.scope == "fragment":
        return 1
    eb = dtype_bytes(st.buffer.dtype)
    for cand in (16 // eb, 8 // eb, 4 // eb):
        if cand > 1 and ext[-1] % cand == 0:
            return cand
    return 1


def _widen(b: Stmt, vec: int) -> Stmt:
    def fs(st):
        if isinstance(st, Store) and isinstance(st.value, Load):
            return Store(st.buffer, st.indices, Load(st.value.buffer,
                                                     st.value.indices, vec),
                         vec, st.pred)
        return st
    return ir.map_stmt(b, fs)


def run(func: ir.PrimFunc, ctx: lower_ops.Ctx) -> ir.PrimFunc:
    def fs(s):
        if isinstance(s, For) and s.kind == "parallel":
            return lower_parallel(s, ctx)
        return s

    # 自底向上重建会先处理内层 parallel；这里改为自顶向下找最外层的 parallel 头
    def walk(s: Stmt) -> Stmt:
        if isinstance(s, For) and s.kind == "parallel":
            return lower_parallel(s, ctx)
        if isinstance(s, For):
            return For(s.var, s.extent, s.kind, walk(s.body), s.num_stages,
                       s.bind, s.begin)
        if isinstance(s, SeqStmt):
            return SeqStmt([walk(x) for x in s.stmts])
        if isinstance(s, IfThenElse):
            return IfThenElse(s.cond, walk(s.then_),
                              walk(s.else_) if s.else_ is not None else None)
        if isinstance(s, ir.Alloc):
            return ir.Alloc(s.buffer, walk(s.body))
        if isinstance(s, ir.KernelLaunch):
            return ir.KernelLaunch(s.grid, s.threads, walk(s.body), s.name,
                                   s.smem_bytes)
        return s

    func.body = walk(func.body)
    return func
