"""Pass 0：Python AST → IR（SPEC §5）。

用标准库 `ast` 直接翻译，没有 TVM 那层 IRBuilder。关键设计是**双域求值**：
`expr()` 对每个节点要么返回 Python 值（编译期常量），要么返回 IR 表达式。两个
Python 值相遇就当场算掉——常量折叠、编译期 `if` 消解、tile 参数特化因此是同一
个机制的副产品，而不是三条单独的代码路径。

违反 SPEC 约束时一律报错并指出违反了哪一条（§5 错误策略），不静默降级。
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import ir, lang
from .passes import simplify as _simplify
from .ir import (Alloc, Buffer, BufferRegion, Call, Cast, Const, CopyOp, Evaluate,
                 Expr, FillOp, For, GemmOp, IfThenElse, KernelLaunch, Load,
                 PrimFunc, ReduceOp, SeqStmt, Stmt, Store, Var, seq, wrap)


class ParseError(RuntimeError):
    pass


def _err(node: ast.AST, msg: str) -> ParseError:
    line = getattr(node, "lineno", "?")
    return ParseError(f"[prim_func 第 {line} 行] {msg}")


class Region:
    """区域引用：buffer + 起点（+ 可选的显式尺寸）。"""
    def __init__(self, buf: Buffer, starts: List[Expr],
                 extents: Optional[List[int]] = None):
        self.buffer = buf
        self.starts = starts
        self.extents = extents

    def resolve(self, other: Optional["Region"]) -> BufferRegion:
        ext = self.extents
        if ext is None:
            ext = other.extents if other is not None else None
        if ext is None:
            raise ParseError(
                f"T.copy 无法确定区域尺寸：{self.buffer.name} 与对侧都只给了起点。"
                "至少一侧须是整个 shared/fragment buffer 或显式切片（SPEC §3.2）。")
        ext = list(ext)
        starts = list(self.starts)
        # 起点维数少于 buffer 维数时（如 A[i, j] 指向 (BM, BK) 的窗口），右侧补 0
        while len(starts) < len(self.buffer.shape):
            starts.append(Const(0))
        # extents 取自对侧，秩未必与本侧 buffer 一致（`T.copy(W[k], W_s)` 里 W 是
        # 1D 而 W_s 是 2D）。这里把两者对齐到**本侧 buffer 的秩**：多出来的前导
        # 退化维丢掉、缺的补 1。真正跨秩的对齐留给 Pass 4 的 _align_ranks。
        while len(ext) > len(starts) and ext[0] == 1:
            ext.pop(0)
        while len(ext) < len(starts):
            ext.insert(0, 1)
        if len(ext) != len(starts):
            raise ParseError(
                f"{self.buffer.name} 的区域尺寸 {ext} 无法对齐到 {len(starts)} 维"
                "（对侧给出的尺寸里有非退化的多余维）")
        return BufferRegion(self.buffer, starts, ext)


class Parser:
    def __init__(self, pf: lang.PrimFuncDef, env: Dict[str, Any], name: str):
        self.pf = pf
        self.env = dict(env)
        self.name = name
        self.buffers: Dict[str, Buffer] = {}
        self.scalars: Dict[str, Var] = {}
        self.locals: Dict[str, Any] = {}       # 循环变量与内联标量
        self.allocs: List[Buffer] = []
        self.threads: Optional[int] = None
        self.annotations: Dict[str, Any] = {}
        self.swizzle_panel: Optional[int] = None
        self.abi: List[Any] = []
        self.mutable: set = set()      # 需要真实存储的标量（见 _prescan）
        self.scalar_bufs: Dict[str, Buffer] = {}
        self._n = 0

    # -- 入口 --------------------------------------------------------------
    def parse(self) -> PrimFunc:
        src = textwrap.dedent(inspect.getsource(self.pf.fn))
        tree = ast.parse(src)
        fn = tree.body[0]
        if not isinstance(fn, ast.FunctionDef):
            raise ParseError("@T.prim_func 只能装饰普通函数")
        self._params(fn)
        self._prescan(fn)
        body = self.block(fn.body)
        launches = [x for x in ir.post_order_stmts(body)
                    if isinstance(x, KernelLaunch)]
        if not launches:
            raise ParseError("prim_func 内必须至少有一个 `with T.Kernel(...)` 块")
        self.func = PrimFunc(self.name, list(self.buffers.values()), body,
                             list(self.scalars.values()), self.abi)
        return self.func

    def _params(self, fn: ast.FunctionDef):
        for a in fn.args.args:
            if a.annotation is None:
                raise _err(a, f"参数 {a.arg} 缺少类型标注（需 T.Tensor(...) 或 T.int32）")
            spec = self.pyeval(a.annotation)
            if isinstance(spec, lang.Tensor):
                shape = tuple(self.scalars[s] if isinstance(s, str) and s in self.scalars
                              else s for s in spec.shape)
                shape = tuple(x if isinstance(x, (int, Var)) else x for x in shape)
                buf = Buffer(a.arg, shape, spec.dtype, "global")
                self.buffers[a.arg] = buf
                self.abi.append(buf)
            elif isinstance(spec, lang._Scalar):
                v = Var(a.arg, spec.dtype)
                self.scalars[a.arg] = v
                self.env[a.arg] = v
                self.abi.append(v)
            else:
                raise _err(a, f"参数 {a.arg} 的标注 {spec!r} 不是 T.Tensor 或 T.int32")

    def _prescan(self, fn: ast.FunctionDef):
        """标量默认内联（等价于 let 绑定），但两种情况必须落到真实存储：

        * 在循环体内被赋值——`m = T.max(m, x)` 这类累积，内联会让表达式自我引用；
        * 被赋值多次——内联会让后一次赋值悄悄改写前面已经用过的表达式。

        判据在 AST 上一次扫清，比在翻译过程中回溯要可靠。
        """
        counts: Dict[str, int] = {}
        in_loop: set = set()

        def walk(node, depth):
            for ch in ast.iter_child_nodes(node):
                d = depth + (1 if isinstance(node, (ast.For, ast.While)) else 0)
                if isinstance(ch, (ast.Assign, ast.AugAssign)):
                    tgts = ch.targets if isinstance(ch, ast.Assign) else [ch.target]
                    for t in tgts:
                        if isinstance(t, ast.Name):
                            counts[t.id] = counts.get(t.id, 0) + 1
                            if d > 0 or isinstance(ch, ast.AugAssign):
                                in_loop.add(t.id)
                walk(ch, d)

        walk(fn, 0)
        self.mutable = {n for n, c in counts.items() if c > 1 or n in in_loop}

    def fresh(self, p: str) -> str:
        self._n += 1
        return f"{p}{self._n}"

    # ===================================================================
    # 表达式：返回 Python 值或 IR 表达式
    # ===================================================================
    def pyeval(self, node: ast.AST) -> Any:
        """纯 Python 求值（用于标注、config 等编译期对象）。"""
        return eval(compile(ast.Expression(node), "<mtl>", "eval"),
                    {"T": lang, **self.env}, {})

    def expr(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value

        if isinstance(node, ast.Name):
            n = node.id
            if n in self.scalar_bufs:
                return Load(self.scalar_bufs[n], [Const(0)])
            if n in self.locals:
                return self.locals[n]
            if n in self.buffers:
                return self.buffers[n]
            if n in self.env:
                return self.env[n]
            raise _err(node, f"未定义的名字 {n!r}")

        if isinstance(node, ast.Attribute):
            return self.pyeval(node)

        if isinstance(node, ast.Tuple):
            return tuple(self.expr(e) for e in node.elts)
        if isinstance(node, ast.List):
            return [self.expr(e) for e in node.elts]
        if isinstance(node, ast.Dict):
            return {self.expr(k): self.expr(v)
                    for k, v in zip(node.keys, node.values)}

        if isinstance(node, ast.UnaryOp):
            v = self.expr(node.operand)
            if isinstance(node.op, ast.USub):
                return -v if isinstance(v, (int, float)) else Const(0, _dt(v)) - v
            if isinstance(node.op, ast.Not):
                return Call("!", [wrap(v)], "bool")
            raise _err(node, "不支持的一元运算")

        if isinstance(node, ast.BinOp):
            a, b = self.expr(node.left), self.expr(node.right)
            op = _BINOP.get(type(node.op))
            if op is None:
                raise _err(node, f"不支持的二元运算 {type(node.op).__name__}")
            if _is_py(a) and _is_py(b):
                return _PYOP[op](a, b)
            return ir.BinOp(op, wrap(a), wrap(b))

        if isinstance(node, ast.Compare):
            if len(node.ops) != 1:
                raise _err(node, "不支持链式比较")
            a, b = self.expr(node.left), self.expr(node.comparators[0])
            op = _CMP[type(node.ops[0])]
            if _is_py(a) and _is_py(b):
                return _PYOP[op](a, b)
            return ir.BinOp(op, wrap(a), wrap(b))

        if isinstance(node, ast.BoolOp):
            vals = [self.expr(v) for v in node.values]
            if all(_is_py(v) for v in vals):
                return all(vals) if isinstance(node.op, ast.And) else any(vals)
            op = "&&" if isinstance(node.op, ast.And) else "||"
            out = wrap(vals[0])
            for v in vals[1:]:
                out = ir.BinOp(op, out, wrap(v))
            return out

        if isinstance(node, ast.IfExp):
            c = self.expr(node.test)
            if isinstance(c, bool):
                return self.expr(node.body if c else node.orelse)
            return ir.Select(wrap(c), wrap(self.expr(node.body)),
                             wrap(self.expr(node.orelse)))

        if isinstance(node, ast.Subscript):
            return self.subscript(node)

        if isinstance(node, ast.Call):
            return self.call_expr(node)

        raise _err(node, f"不支持的表达式节点 {type(node).__name__}")

    def subscript(self, node: ast.Subscript):
        base = self.expr(node.value)
        idx = node.slice
        items = idx.elts if isinstance(idx, ast.Tuple) else [idx]
        if isinstance(base, Buffer):
            if any(isinstance(x, ast.Slice) for x in items):
                return self.region(node)
            indices = [wrap(self.expr(x)) for x in items]
            if len(indices) != len(base.shape):
                return self.region(node)
            return Load(base, indices)
        # Python 容器
        keys = [self.expr(x) for x in items]
        return base[keys[0]] if len(keys) == 1 else base[tuple(keys)]

    def region(self, node: ast.AST) -> Region:
        if isinstance(node, ast.Name):
            b = self.expr(node)
            if not isinstance(b, Buffer):
                raise _err(node, f"{node.id} 不是 buffer")
            return Region(b, [Const(0)] * len(b.shape), list(b.shape))
        if not isinstance(node, ast.Subscript):
            raise _err(node, "区域引用必须是 buffer 名或其下标/切片")
        base = self.expr(node.value)
        if not isinstance(base, Buffer):
            raise _err(node, "区域引用的基必须是 buffer")
        idx = node.slice
        items = idx.elts if isinstance(idx, ast.Tuple) else [idx]
        starts, ext, has_slice = [], [], False
        for d, x in enumerate(items):
            if isinstance(x, ast.Slice):
                has_slice = True
                lo = Const(0) if x.lower is None else wrap(self.expr(x.lower))
                hi = wrap(base.shape[d] if x.upper is None else self.expr(x.upper))
                starts.append(lo)
                n = _simplify.diff_const(hi, lo)
                if n is None:
                    raise _err(node,
                               "切片长度必须是编译期常量（SPEC §3.4：运行时标量不得"
                               "决定 tile 尺寸）。请写成 `x[i : i + BLOCK]` 这类"
                               "差分可消去的形式。")
                ext.append(n)
            else:
                starts.append(wrap(self.expr(x)))
                ext.append(1)
        return Region(base, starts, ext if has_slice else None)

    def call_expr(self, node: ast.Call):
        fname = _callee(node)
        args = [self.expr(a) for a in node.args]
        if fname in lang.SCALAR_INTRINSICS:
            if all(isinstance(a, (int, float)) for a in args) and fname in ("max", "min"):
                return getattr(lang, fname)(*args)
            dt = "float32"
            if fname in ("max", "min") and all(
                    _dt(a) in ("int32",) or isinstance(a, int) for a in args):
                dt = "int32"
            return Call(fname, [wrap(a) for a in args], dt)
        if fname == "ceildiv":
            return lang.ceildiv(*args)
        if fname == "infinity":
            return float("inf")
        if fname == "if_then_else":
            c, a, b = args
            if isinstance(c, bool):
                return a if c else b
            return ir.Select(wrap(c), wrap(a), wrap(b))
        if fname == "cast":
            dt, x = args
            return Cast(ir.norm_dtype(dt), wrap(x))
        if fname == "call_extern":
            dt, name, *rest = args
            return Call(name, [wrap(r) for r in rest], ir.norm_dtype(dt))
        # 其余：当作编译期 Python 调用（辅助函数返回常量）
        try:
            return self.pyeval(node)
        except Exception as e:
            raise _err(node, f"无法在编译期求值的调用 {fname!r}：{e}")

    # ===================================================================
    # 语句
    # ===================================================================
    def block(self, stmts: Sequence[ast.stmt]) -> Stmt:
        out: List[Stmt] = []
        for s in stmts:
            r = self.stmt(s)
            if r is not None:
                out.append(r)
        return seq(*out)

    def stmt(self, node: ast.stmt) -> Optional[Stmt]:
        if isinstance(node, ast.Pass):
            return None
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return None
        if isinstance(node, ast.Assign):
            return self.assign(node)
        if isinstance(node, ast.AugAssign):
            return self.aug_assign(node)
        if isinstance(node, ast.For):
            return self.for_(node)
        if isinstance(node, ast.With):
            return self.with_(node)
        if isinstance(node, ast.If):
            return self.if_(node)
        if isinstance(node, ast.Expr):
            return self.expr_stmt(node)
        if isinstance(node, ast.Return):
            raise _err(node, "prim_func 内不允许 return")
        raise _err(node, f"不支持的语句 {type(node).__name__}")

    # -- 赋值 -------------------------------------------------------------
    def assign(self, node: ast.Assign) -> Optional[Stmt]:
        if len(node.targets) != 1:
            raise _err(node, "不支持多目标赋值")
        tgt = node.targets[0]
        if isinstance(tgt, ast.Name):
            fname = _callee(node.value) if isinstance(node.value, ast.Call) else None
            if fname in ("alloc_shared", "alloc_fragment"):
                shape, dtype = self._alloc_args(node.value)
                scope = "shared" if fname == "alloc_shared" else "fragment"
                b = Buffer(tgt.id, shape, dtype, scope)
                self.buffers[tgt.id] = b
                self.allocs.append(b)
                return None
            v = self.expr(node.value)
            if isinstance(v, Region):
                raise _err(node, "不支持把区域切片赋给变量")
            if tgt.id in self.mutable:
                buf = self.scalar_bufs.get(tgt.id)
                if buf is None:
                    dt = v.dtype if isinstance(v, Expr) else (
                        "int32" if isinstance(v, int) and not isinstance(v, bool)
                        else "float32")
                    buf = Buffer(self.fresh(tgt.id + "_"), (1,), dt, "local")
                    self.scalar_bufs[tgt.id] = buf
                    self.allocs.append(buf)
                return Store(buf, [Const(0)], wrap(v))
            self.locals[tgt.id] = v
            return None
        if isinstance(tgt, ast.Subscript):
            base = self.expr(tgt.value)
            if not isinstance(base, Buffer):
                raise _err(node, "赋值目标必须是 buffer 元素")
            items = tgt.slice.elts if isinstance(tgt.slice, ast.Tuple) else [tgt.slice]
            indices = [wrap(self.expr(x)) for x in items]
            val = wrap(self.expr(node.value))
            return Store(base, indices, val)
        raise _err(node, "不支持的赋值目标")

    def aug_assign(self, node: ast.AugAssign) -> Stmt:
        op = _BINOP[type(node.op)]
        if isinstance(node.target, ast.Name):
            name = node.target.id
            rhs = self.expr(node.value)
            if name in self.scalar_bufs:
                buf = self.scalar_bufs[name]
                return Store(buf, [Const(0)],
                             ir.BinOp(op, Load(buf, [Const(0)]), wrap(rhs)))
            cur = self.locals.get(name)
            if cur is None:
                raise _err(node, f"{name} 未定义")
            if _is_py(cur) and _is_py(rhs):
                self.locals[name] = _PYOP[op](cur, rhs)
            else:
                self.locals[name] = ir.BinOp(op, wrap(cur), wrap(rhs))
            return None
        tgt = node.target
        base = self.expr(tgt.value)
        items = tgt.slice.elts if isinstance(tgt.slice, ast.Tuple) else [tgt.slice]
        indices = [wrap(self.expr(x)) for x in items]
        return Store(base, indices,
                     ir.BinOp(op, Load(base, indices), wrap(self.expr(node.value))))

    def _alloc_args(self, call: ast.Call) -> Tuple[tuple, str]:
        shape = self.expr(call.args[0])
        dtype = self.expr(call.args[1]) if len(call.args) > 1 else "float32"
        for kw in call.keywords:
            if kw.arg == "dtype":
                dtype = self.expr(kw.value)
        if not isinstance(shape, (tuple, list)):
            shape = (shape,)
        for s in shape:
            if not isinstance(s, int):
                raise _err(call,
                           "alloc 的 shape 必须是编译期常量——SPEC §3.4 明确规定运行时"
                           "标量不得出现在 alloc shape 与 tile 参数中（这是 layout / "
                           "流水 / 绑定决策只依赖编译期常量、从而不需要符号推理引擎"
                           "的前提）。")
        return tuple(shape), ir.norm_dtype(dtype)

    # -- 控制 -------------------------------------------------------------
    def for_(self, node: ast.For) -> Stmt:
        if not isinstance(node.iter, ast.Call):
            raise _err(node, "for 的迭代器必须是 T.Pipelined / T.Parallel / "
                             "T.serial / range")
        fname = _callee(node.iter)
        args = [self.expr(a) for a in node.iter.args]
        kw = {k.arg: self.expr(k.value) for k in node.iter.keywords}

        if fname == "Parallel":
            names = ([t.id for t in node.target.elts]
                     if isinstance(node.target, ast.Tuple) else [node.target.id])
            if len(names) != len(args):
                raise _err(node, f"T.Parallel 给了 {len(args)} 个范围但解包了 "
                                 f"{len(names)} 个变量")
            vs = [Var(self.fresh(n + "_")) for n in names]
            saved = {n: self.locals.get(n) for n in names}
            for n, v in zip(names, vs):
                self.locals[n] = v
            body = self.block(node.body)
            for n, v in saved.items():
                self.locals.pop(n, None) if v is None else self.locals.__setitem__(n, v)
            out = body
            for v, e in zip(reversed(vs), reversed(args)):
                out = For(v, wrap(e), "parallel", out)
            return out

        if fname in ("Pipelined", "serial", "range"):
            name = node.target.id
            v = Var(self.fresh(name + "_"))
            saved = self.locals.get(name)
            self.locals[name] = v
            body = self.block(node.body)
            if saved is None:
                self.locals.pop(name, None)
            else:
                self.locals[name] = saved
            if fname == "Pipelined":
                ns = kw.get("num_stages", 1)
                return For(v, wrap(args[0]), "pipelined", body, num_stages=ns)
            begin = Const(0)
            extent = args[0]
            if len(args) == 2:
                begin, extent = wrap(args[0]), args[1]
            return For(v, wrap(extent), "serial", body, begin=begin)

        raise _err(node, f"不支持的循环形式 T.{fname}")

    def with_(self, node: ast.With) -> Stmt:
        item = node.items[0]
        if _callee(item.context_expr) != "Kernel":
            raise _err(node, "with 语句只支持 T.Kernel")
        call = item.context_expr
        grid = [wrap(self.expr(a)) for a in call.args]
        threads = None
        for kw in call.keywords:
            if kw.arg == "threads":
                threads = self.expr(kw.value)
        if not isinstance(threads, int) or threads % 32 or threads <= 0:
            raise _err(node, f"T.Kernel 的 threads 必须是 32 的倍数且为编译期常量"
                             f"（实得 {threads!r}）——SPEC §3.2")
        # 同一 prim_func 内的多个块可以有各自的 threads（split-KV 的 partial 与
        # combine 形态差别很大）；Pass 2–5 逐块跑，见 mtl.compile_primfunc。
        if self.threads is None:
            self.threads = threads
        names = ([t.id for t in item.optional_vars.elts]
                 if isinstance(item.optional_vars, ast.Tuple)
                 else [item.optional_vars.id])
        for i, n in enumerate(names):
            self.locals[n] = Var(["_bx", "_by", "_bz"][i])
        outer_allocs = self.allocs
        self.allocs = []
        body = self.block(node.body)
        for b in reversed(self.allocs):
            body = Alloc(b, body)
        self.allocs = outer_allocs
        for n in names:
            self.locals.pop(n, None)
        return KernelLaunch(tuple(grid), threads, body, self.name)

    def if_(self, node: ast.If) -> Optional[Stmt]:
        c = self.expr(node.test)
        if isinstance(c, bool):
            # 编译期 if：在 parse 期消解（causal 开关、变体选择）
            return self.block(node.body if c else node.orelse)
        return IfThenElse(wrap(c), self.block(node.body),
                          self.block(node.orelse) if node.orelse else None)

    # -- tile op 语句 ------------------------------------------------------
    def expr_stmt(self, node: ast.Expr) -> Optional[Stmt]:
        if not isinstance(node.value, ast.Call):
            if isinstance(node.value, ast.Constant):
                return None                      # docstring
            raise _err(node, "表达式语句只能是 tile op 调用")
        call = node.value
        fname = _callee(call)
        A = call.args

        if fname == "copy":
            src = self.region(A[0])
            dst = self.region(A[1])
            return Evaluate(CopyOp(src.resolve(dst), dst.resolve(src)))

        if fname == "gemm":
            a, b, c = (self.region(x) for x in A[:3])
            kw = {k.arg: self.expr(k.value) for k in call.keywords}
            for i, k in enumerate(("transpose_A", "transpose_B", "policy")):
                if len(A) > 3 + i:
                    kw.setdefault(k, self.expr(A[3 + i]))
            ta = bool(kw.get("transpose_A", False))
            tb = bool(kw.get("transpose_B", False))
            pol = kw.get("policy", "Square")
            ca = c.resolve(None)
            ar = a.resolve(None)
            br = b.resolve(None)
            return Evaluate(GemmOp(ar, br, ca, ta, tb, pol,
                                   bool(kw.get("clear_accum", False))))

        if fname in ("fill", "clear"):
            dst = self.region(A[0]).resolve(None)
            v = wrap(self.expr(A[1])) if fname == "fill" else Const(0.0, "float32")
            if isinstance(v, Const) and isinstance(v.value, (int, float)):
                v = Const(float(v.value), dst.buffer.dtype
                          if dst.buffer.dtype != "float32" else "float32")
            return Evaluate(FillOp(dst, v))

        if fname in ("reduce_max", "reduce_sum"):
            src = self.region(A[0]).resolve(None)
            dst = self.region(A[1]).resolve(None)
            dim = self.expr(A[2]) if len(A) > 2 else 1
            kw = {k.arg: self.expr(k.value) for k in call.keywords}
            clear = bool(kw.get("clear", True))
            return Evaluate(ReduceOp(src, dst, int(dim),
                                     "max" if fname == "reduce_max" else "sum", clear))

        if fname == "annotate_layout":
            mapping = self.expr(A[0])
            for k, v in mapping.items():
                name = k.name if isinstance(k, Buffer) else str(k)
                self.annotations[name] = v
            return None

        if fname == "use_swizzle":
            self.swizzle_panel = int(self.expr(A[0]))
            return None

        if fname == "import_source":
            return None

        raise _err(node, f"未知 tile op：T.{fname}（15 原语见 SPEC §3.2）")


# ---------------------------------------------------------------------------
_BINOP = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "//",
          ast.Mod: "%", ast.Div: "/", ast.BitXor: "^", ast.LShift: "<<",
          ast.RShift: ">>", ast.BitAnd: "&", ast.BitOr: "|"}
_CMP = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==",
        ast.NotEq: "!="}
_PYOP = {"+": lambda a, b: a + b, "-": lambda a, b: a - b,
         "*": lambda a, b: a * b, "//": lambda a, b: a // b,
         "%": lambda a, b: a % b, "/": lambda a, b: a / b,
         "^": lambda a, b: a ^ b, "<<": lambda a, b: a << b,
         ">>": lambda a, b: a >> b, "&": lambda a, b: a & b,
         "|": lambda a, b: a | b,
         "<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
         ">": lambda a, b: a > b, ">=": lambda a, b: a >= b,
         "==": lambda a, b: a == b, "!=": lambda a, b: a != b}


def _is_py(v) -> bool:
    """是否是编译期 Python 值（两个 Python 值相遇就当场算掉——双域求值的核心）。"""
    return not isinstance(v, (Expr, Buffer, Region))


def _dt(v) -> str:
    return v.dtype if isinstance(v, Expr) else "int32"


def _callee(node: ast.AST) -> Optional[str]:
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


def parse(pf: lang.PrimFuncDef, name: Optional[str] = None) -> Parser:
    """取闭包 + 全局作为编译期环境，然后翻译。"""
    env: Dict[str, Any] = dict(getattr(pf, "scope", {}))
    try:
        cv = inspect.getclosurevars(pf.fn)
        env.update(cv.globals)
        env.update(cv.nonlocals)
        env.update(cv.builtins)
    except TypeError:
        pass
    p = Parser(pf, env, name or pf.__name__)
    p.parse()
    return p
