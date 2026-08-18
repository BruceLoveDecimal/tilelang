"""Pass 1：常量折叠、仿射化简、if 下推（SPEC §5）。

本 pass 作为**公共工具**被其余 pass 反复调用——索引算术在 Pass 2/4/5 里层层
叠加，不随手化简会让生成的源码膨胀到 nvcc 也救不回来。
"""

from __future__ import annotations

import math
from typing import Optional

from .. import ir
from ..ir import BinOp, Cast, Call, Const, Expr, IfThenElse, Load, Ramp, Select, Var


# ---------------------------------------------------------------------------
# 表达式化简
# ---------------------------------------------------------------------------
def _c(e) -> Optional[int]:
    return e.value if isinstance(e, Const) and not isinstance(e.value, bool) else None


def simplify_expr(e: Expr) -> Expr:
    return ir.map_expr(e, _fold)


def _fold(e: Expr) -> Expr:
    if not isinstance(e, BinOp):
        if isinstance(e, Select):
            if isinstance(e.cond, Const):
                return e.a if e.cond.value else e.b
        if isinstance(e, Cast) and e.x.dtype == e.dtype:
            return e.x
        return e

    a, b, op = e.a, e.b, e.op
    ca, cb = _c(a), _c(b)

    # 双常量：直接算
    if ca is not None and cb is not None:
        try:
            v = {"+": lambda: ca + cb, "-": lambda: ca - cb, "*": lambda: ca * cb,
                 "//": lambda: ca // cb, "%": lambda: ca % cb,
                 "^": lambda: ca ^ cb, "<<": lambda: ca << cb,
                 ">>": lambda: ca >> cb}[op]()
            return Const(v, e.dtype)
        except (KeyError, ZeroDivisionError):
            pass
        if op in ("<", "<=", ">", ">=", "==", "!="):
            v = {"<": ca < cb, "<=": ca <= cb, ">": ca > cb, ">=": ca >= cb,
                 "==": ca == cb, "!=": ca != cb}[op]
            return Const(v, "bool")

    # 单位元 / 零元
    if op == "+":
        if ca == 0:
            return b
        if cb == 0:
            return a
    elif op == "-":
        if cb == 0:
            return a
    elif op == "*":
        if ca == 1:
            return b
        if cb == 1:
            return a
        if ca == 0 or cb == 0:
            return Const(0, e.dtype)
    elif op in ("//", "/"):
        if cb == 1:
            return a
        if ca == 0:
            return Const(0, e.dtype)
    elif op == "%":
        if cb == 1:
            return Const(0, e.dtype)
        if ca == 0:
            return Const(0, e.dtype)
        # x % n 当 x 可被 n 整除时为 0
        if cb is not None and divisible_by(a, cb):
            return Const(0, e.dtype)
    elif op == "^":
        if cb == 0:
            return a
        if ca == 0:
            return b
    elif op == "&&":
        if isinstance(a, Const):
            return b if a.value else Const(False, "bool")
        if isinstance(b, Const):
            return a if b.value else Const(False, "bool")
    elif op == "||":
        if isinstance(a, Const):
            return Const(True, "bool") if a.value else b
        if isinstance(b, Const):
            return Const(True, "bool") if b.value else a

    # (x * c1) // c2 与 (x * c1) % c2 —— tile 分解产生的主要冗余
    if op in ("//", "%") and cb is not None and cb > 0:
        if op == "%" and divisible_by(a, cb):
            return Const(0, e.dtype)
        if op == "//" and isinstance(a, BinOp) and a.op == "*":
            c1 = _c(a.b)
            if c1 is not None and c1 % cb == 0:
                return _fold(BinOp("*", a.a, Const(c1 // cb, e.dtype)))
        # (x % c1) % c2 → x % c2 当 c1 是 c2 的倍数
        if op == "%" and isinstance(a, BinOp) and a.op == "%":
            c1 = _c(a.b)
            if c1 is not None and c1 % cb == 0:
                return _fold(BinOp("%", a.a, Const(cb, e.dtype)))
        # (x % c1) // c2 → 0 当 c1 <= c2（取模结果恒小于除数）
        if op == "//" and isinstance(a, BinOp) and a.op == "%":
            c1 = _c(a.b)
            if c1 is not None and 0 < c1 <= cb:
                return Const(0, e.dtype)
    # (a + c1) + c2 → a + (c1+c2)
    if op == "+" and isinstance(b, Const) and isinstance(a, BinOp) and a.op == "+" \
            and isinstance(a.b, Const):
        return BinOp("+", a.a, Const(a.b.value + b.value, e.dtype))
    # (a * c1) * c2 → a * (c1*c2)
    if op == "*" and isinstance(b, Const) and isinstance(a, BinOp) and a.op == "*" \
            and isinstance(a.b, Const):
        return BinOp("*", a.a, Const(a.b.value * b.value, e.dtype))
    return e


def divisible_by(e: Expr, n: int) -> bool:
    """保守判定 e 是否恒为 n 的倍数。用于决定是否需要边界谓词与向量化宽度。"""
    if n == 1:
        return True
    if isinstance(e, Const):
        return isinstance(e.value, int) and e.value % n == 0
    if isinstance(e, BinOp):
        if e.op in ("+", "-"):
            return divisible_by(e.a, n) and divisible_by(e.b, n)
        if e.op == "*":
            ca, cb = _c(e.a), _c(e.b)
            if ca is not None and ca % n == 0:
                return True
            if cb is not None and cb % n == 0:
                return True
            if ca is not None:
                g = math.gcd(ca, n)
                return g > 1 and divisible_by(e.b, n // g)
            if cb is not None:
                g = math.gcd(cb, n)
                return g > 1 and divisible_by(e.a, n // g)
        if e.op == "//":
            return False
        if e.op == "%":
            cb = _c(e.b)
            return cb is not None and cb % n == 0 and divisible_by(e.a, n)
    return False


def affine(e) -> Optional[dict]:
    """把表达式归一成 {项 → 系数}（`None` 键是常数项）；非仿射返回 None。

    项以子表达式的**对象身份**为键——parser 对同一个源码变量恒返回同一个 Var
    对象，故 `bx*bm + bm` 与 `bx*bm` 里的 `bx` 是同一个键，相减能真正抵消。
    这是切片长度 `hi - lo` 能化成常量的基础。
    """
    e = ir.wrap(e) if not isinstance(e, Expr) else e
    if isinstance(e, Const):
        return {None: e.value} if isinstance(e.value, int) else None
    if isinstance(e, BinOp):
        if e.op in ("+", "-"):
            a, b = affine(e.a), affine(e.b)
            if a is None or b is None:
                return None
            out = dict(a)
            for k, v in b.items():
                out[k] = out.get(k, 0) + (v if e.op == "+" else -v)
            return out
        if e.op == "*":
            ca, cb = _c(e.a), _c(e.b)
            if cb is not None:
                a = affine(e.a)
                return None if a is None else {k: v * cb for k, v in a.items()}
            if ca is not None:
                b = affine(e.b)
                return None if b is None else {k: v * ca for k, v in b.items()}
            return {e: 1}
    return {e: 1}


def diff_const(hi, lo) -> Optional[int]:
    """hi - lo 若恒为常量则返回之，否则 None。"""
    a, b = affine(hi), affine(lo)
    if a is None or b is None:
        return None
    d = dict(a)
    for k, v in b.items():
        d[k] = d.get(k, 0) - v
    for k, v in d.items():
        if k is not None and v != 0:
            return None
    return d.get(None, 0)


def const_int(e) -> Optional[int]:
    e = simplify_expr(ir.wrap(e)) if not isinstance(e, int) else Const(e)
    return _c(e)


# ---------------------------------------------------------------------------
# 语句化简
# ---------------------------------------------------------------------------
def simplify_stmt(s):
    def fs(st):
        if isinstance(st, ir.Store):
            st = ir.Store(st.buffer, [simplify_expr(i) for i in st.indices],
                          simplify_expr(st.value), st.lanes,
                          simplify_expr(st.pred) if st.pred is not None else None)
            if isinstance(st.pred, Const):
                if st.pred.value:
                    st.pred = None
                else:
                    return ir.SeqStmt([])
            return st
        if isinstance(st, IfThenElse):
            c = simplify_expr(st.cond)
            if isinstance(c, Const):
                return st.then_ if c.value else (st.else_ or ir.SeqStmt([]))
            return IfThenElse(c, st.then_, st.else_)
        if isinstance(st, ir.For):
            ext = simplify_expr(st.extent)
            beg = simplify_expr(st.begin)
            cb, cbeg = _c(ext), _c(beg)
            if cb is not None and cbeg is not None:
                if cb <= cbeg:
                    return ir.SeqStmt([])
                if cb - cbeg == 1:
                    # 单次循环：直接替换变量
                    return ir.subst(st.body, {st.var: Const(cbeg)})
            return ir.For(st.var, ext, st.kind, st.body, st.num_stages, st.bind, beg)
        if isinstance(st, ir.Evaluate) and isinstance(st.value, Expr):
            return ir.Evaluate(simplify_expr(st.value))
        if isinstance(st, ir.SeqStmt):
            return ir.SeqStmt([x for x in st.stmts
                               if not (isinstance(x, ir.SeqStmt) and not x.stmts)])
        return st

    return ir.map_stmt(s, fs)


def run(func: ir.PrimFunc) -> ir.PrimFunc:
    func.body = simplify_stmt(func.body)
    return func
