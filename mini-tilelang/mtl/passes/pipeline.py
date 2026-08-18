"""Pass 3：软件流水（SPEC §5）。

`T.Pipelined(n, num_stages=k)` → shared buffer 的 k 版本环形化 + prologue/steady
展开 + `cp.async.commit_group` / `wait_group` 插桩。基线 `inject_pipeline.cc`
（4,057 行）处理任意形态；这里只接受一种固定形态，违反即报错（SPEC §5 错误策略）：

    循环体 = 若干 G→S 的 T.copy 在前，计算在后

正确性论证（k ≥ 2）：第 i 次迭代顶部的 `__syncthreads()` 保证全体线程已完成第
i−1 次迭代的计算，而该次计算用的正是 buf[(i−1) % k]；随后本次迭代要写入的
buf[(i+k−1) % k] 恰等于 buf[(i−1) % k]，故写入安全。k == 1 无双缓冲可言，退化为
「拷贝→等待→同步→计算→同步」的串行形态。
"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

from .. import ir
from ..ir import (Alloc, AsyncCommit, AsyncWait, Buffer, BufferRegion, Const,
                  CopyOp, Evaluate, Expr, For, IfThenElse, SeqStmt, Stmt,
                  SyncThreads, Var, seq, wrap)
from .simplify import const_int, simplify_stmt


class PipelineFormError(RuntimeError):
    pass


def emit_pipeline(loop_var: Var, n_iter, stages: int,
                  make_copies: Callable[[Expr, Expr], Stmt],
                  make_compute: Callable[[Expr], Stmt]) -> Stmt:
    """底层发射器。M0 的手构 IR 与 Pass 3 都走这里，保证两者流水形态逐字一致。"""
    if not (1 <= stages <= 4):
        raise PipelineFormError(
            f"num_stages={stages} 超出 SPEC §3.2 规定的 [1, 4]")
    n_expr = wrap(n_iter)
    n_const = const_int(n_expr)
    if stages == 1:
        body = seq(
            make_copies(loop_var, Const(0)),
            Evaluate(AsyncCommit()),
            Evaluate(AsyncWait(0)),
            Evaluate(SyncThreads()),
            make_compute(Const(0)),
            Evaluate(SyncThreads()),
        )
        return For(loop_var, n_expr, "serial", body)

    pro: List[Stmt] = []
    for s in range(stages - 1):
        if n_const is None:
            # 迭代次数运行时才知道（causal 的 k 上界依赖 blockIdx）：prologue 的
            # 条数仍是编译期的 stages-1，只是每条各带一个运行时谓词。
            pro.append(IfThenElse(Const(s) < n_expr, make_copies(Const(s), Const(s))))
        elif s < n_const:
            pro.append(make_copies(Const(s), Const(s)))
        pro.append(Evaluate(AsyncCommit()))

    nxt = loop_var + Const(stages - 1)
    steady: List[Stmt] = [
        Evaluate(AsyncWait(stages - 2)),
        Evaluate(SyncThreads()),
        make_compute(loop_var % Const(stages)),
    ]
    cp = make_copies(nxt, nxt % Const(stages))
    if n_const is None or n_const > stages - 1:
        steady.append(IfThenElse(nxt < n_expr, cp))
    steady.append(Evaluate(AsyncCommit()))

    return seq(*pro, For(loop_var, n_expr, "serial", seq(*steady)))


# ---------------------------------------------------------------------------
# pass 形态
# ---------------------------------------------------------------------------
def _split_body(body: Stmt) -> Tuple[List[CopyOp], List[Stmt]]:
    stmts = body.stmts if isinstance(body, SeqStmt) else [body]
    copies: List[CopyOp] = []
    i = 0
    while i < len(stmts):
        s = stmts[i]
        if isinstance(s, Evaluate) and isinstance(s.value, CopyOp) \
                and s.value.src.buffer.scope == "global" \
                and s.value.dst.buffer.scope == "shared":
            copies.append(s.value)
            i += 1
        else:
            break
    rest = stmts[i:]
    if not copies:
        raise PipelineFormError(
            "T.Pipelined 的循环体必须以若干 G→S 的 T.copy 开头"
            "（SPEC §3.2 对 v0.1 的形态约束）；未找到这样的 copy。")
    for s in rest:
        for x in ir.post_order_stmts(s):
            if isinstance(x, Evaluate) and isinstance(x.value, CopyOp) \
                    and x.value.src.buffer.scope == "global" \
                    and x.value.dst.buffer.scope == "shared":
                raise PipelineFormError(
                    "T.Pipelined 的循环体里，G→S 的 T.copy 必须全部位于计算之前"
                    "（SPEC §3.2）；检测到计算之后仍有 G→S copy。")
    return copies, rest


def run(func: ir.PrimFunc) -> ir.PrimFunc:
    def fs(s):
        if not (isinstance(s, For) and s.kind == "pipelined"):
            return s
        n = s.extent
        stages = s.num_stages
        copies, rest = _split_body(s.body)

        # shared buffer 环形化：写入方 buffer 增加一个前导 stage 维
        ring: dict = {}
        for c in copies:
            b = c.dst.buffer
            if id(b) not in ring:
                ring[id(b)] = Buffer(b.name, (stages,) + tuple(b.shape), b.dtype,
                                     "shared", b.layout, None)

        def retarget(region: BufferRegion, stage: Expr) -> BufferRegion:
            nb = ring.get(id(region.buffer))
            if nb is None:
                return region
            return BufferRegion(nb, [stage] + list(region.starts),
                                [1] + list(region.extents))

        def make_copies(it: Expr, stage: Expr) -> Stmt:
            out = []
            for c in copies:
                src = BufferRegion(c.src.buffer,
                                   [ir.subst(x, {s.var: it}) for x in c.src.starts],
                                   c.src.extents)
                # stage 非 None 标记「由流水统一插 commit/wait」
                out.append(Evaluate(CopyOp(src, retarget(c.dst, stage), 0)))
            return seq(*out)

        def make_compute(stage: Expr) -> Stmt:
            def f2(st):
                if isinstance(st, Evaluate) and isinstance(st.value, ir.TileOp):
                    v = st.value
                    if isinstance(v, ir.GemmOp):
                        return Evaluate(ir.GemmOp(retarget(v.A, stage),
                                                  retarget(v.B, stage),
                                                  v.C, v.transpose_A, v.transpose_B,
                                                  v.policy, v.clear_accum))
                    if isinstance(v, CopyOp):
                        return Evaluate(CopyOp(retarget(v.src, stage),
                                               retarget(v.dst, stage)))
                return st
            return ir.map_stmt(seq(*rest), f2)

        out = emit_pipeline(s.var, n, stages, make_copies, make_compute)
        # 用环形化后的 buffer 替换原 Alloc
        return _rewrite_allocs(out, ring)

    func.body = ir.map_stmt(func.body, fs)
    func.body = _hoist_ring_allocs(func.body)
    return func


def _rewrite_allocs(s: Stmt, ring: dict) -> Stmt:
    return s


def _hoist_ring_allocs(body: Stmt) -> Stmt:
    """把被环形化的 Alloc 换成新 buffer（同名同 layout，多一个 stage 维）。"""
    used: dict = {}
    for x in ir.post_order_stmts(body):
        regions = []
        if isinstance(x, Evaluate) and isinstance(x.value, ir.TileOp):
            v = x.value
            if isinstance(v, CopyOp):
                regions = [v.src, v.dst]
            elif isinstance(v, ir.GemmOp):
                regions = [v.A, v.B, v.C]
            elif isinstance(v, ir.FillOp):
                regions = [v.dst]
            elif isinstance(v, ir.ReduceOp):
                regions = [v.src, v.dst]
        for r in regions:
            if r.buffer.scope == "shared":
                used.setdefault(r.buffer.name, r.buffer)

    def fs(s):
        if isinstance(s, Alloc) and s.buffer.scope == "shared":
            nb = used.get(s.buffer.name)
            if nb is not None and nb is not s.buffer:
                return Alloc(nb, s.body)
        return s

    return ir.map_stmt(body, fs)
