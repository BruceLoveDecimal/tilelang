"""DSL 表面：15 个原语（SPEC §3.2）。

这些符号绝大多数是**标记**——prim_func 的函数体不会被 Python 执行，而是被
`mtl/parser.py` 以 AST 形式翻译。少数纯标量工具（`ceildiv`/`infinity`）在
prim_func **之外**也会被 Python 直接调用（算 grid、算 shape），故给了真实现。

15 个原语的清点，与 SPEC §3.2 逐条对应：
  结构 2：Kernel、（一个 prim_func 内的多个顺序 Kernel 块）
  内存 3：alloc_shared、alloc_fragment、copy
  控制 4：Pipelined、Parallel、serial、编译期 if / if_then_else
  计算 4：gemm、fill/clear、reduce_max/reduce_sum、标量族
逃生舱 3（不计入 15）：annotate_layout、import_source/call_extern、use_swizzle
"""

from __future__ import annotations

import math
from typing import Any, Sequence


class _Marker:
    """只在 AST 里出现的标记；被 Python 直接调用即是用法错误。"""
    def __init__(self, name: str, hint: str = ""):
        self.name = name
        self.hint = hint

    def __call__(self, *a, **k):
        raise RuntimeError(
            f"T.{self.name} 只能出现在 @T.prim_func 的函数体内（它由 parser 翻译，"
            f"不在 Python 里执行）。{self.hint}")

    def __repr__(self):
        return f"T.{self.name}"


# ---------------------------------------------------------------------------
# 类型标注
# ---------------------------------------------------------------------------
class Tensor:
    """`A: T.Tensor((M, K), dtype)` —— global 张量参数。"""
    def __init__(self, shape: Sequence[Any], dtype: str = "float32"):
        self.shape = tuple(shape)
        self.dtype = dtype

    def __repr__(self):
        return f"T.Tensor({self.shape}, {self.dtype!r})"


class _Scalar:
    """`n: T.int32` —— 运行时标量参数（SPEC §3.4）。"""
    def __init__(self, dtype: str):
        self.dtype = dtype

    def __repr__(self):
        return f"T.{self.dtype}"


int32 = _Scalar("int32")
float32 = _Scalar("float32")


# ---------------------------------------------------------------------------
# 结构 / 内存 / 控制 / 计算
# ---------------------------------------------------------------------------
Kernel = _Marker("Kernel", "用法：with T.Kernel(gx[, gy[, gz]], threads=N) as (bx, by):")
alloc_shared = _Marker("alloc_shared")
alloc_fragment = _Marker("alloc_fragment")
copy = _Marker("copy")
Pipelined = _Marker("Pipelined", "用法：for k in T.Pipelined(n, num_stages=k):")
Parallel = _Marker("Parallel")
serial = _Marker("serial")
gemm = _Marker("gemm")
fill = _Marker("fill")
clear = _Marker("clear")
reduce_max = _Marker("reduce_max")
reduce_sum = _Marker("reduce_sum")
if_then_else = _Marker("if_then_else")

# 逃生舱（SPEC §3.3）
annotate_layout = _Marker("annotate_layout")
use_swizzle = _Marker("use_swizzle")
import_source = _Marker("import_source")
call_extern = _Marker("call_extern")

# 标量族（SPEC §3.2）——在 prim_func 内由 parser 翻译成设备端 intrinsic
exp2 = _Marker("exp2")
log2 = _Marker("log2")
rsqrt = _Marker("rsqrt")
abs = _Marker("abs")
cast = _Marker("cast")

SCALAR_INTRINSICS = {"exp2", "log2", "rsqrt", "max", "min", "abs"}


def max(a, b):  # noqa: A001 - 与 SPEC §3.2 的原语名一致
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a if a > b else b
    raise RuntimeError("T.max 在 prim_func 内由 parser 翻译；此处只支持编译期常量")


def min(a, b):  # noqa: A001
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a if a < b else b
    raise RuntimeError("T.min 在 prim_func 内由 parser 翻译；此处只支持编译期常量")


def ceildiv(a, b):
    """编译期与设备端同名；两处语义一致。"""
    if isinstance(a, int) and isinstance(b, int):
        return -(-a // b)
    from .ir import wrap
    return (wrap(a) + wrap(b) - 1) // wrap(b)


def infinity(dtype: str = "float32") -> float:
    return math.inf


class GemmWarpPolicy:
    Square = "Square"
    FullRow = "FullRow"
    FullCol = "FullCol"


# ---------------------------------------------------------------------------
# prim_func
# ---------------------------------------------------------------------------
class PrimFuncDef:
    """被装饰的函数体本身——不执行，只保存以供 parser 取 AST 与编译期环境。"""
    def __init__(self, fn, scope: dict):
        self.fn = fn
        self.scope = scope
        self.__name__ = fn.__name__
        self.annotations: dict = {}

    def __repr__(self):
        return f"<prim_func {self.__name__}>"


def prim_func(fn) -> PrimFuncDef:
    """快照**定义处**的作用域作为编译期环境。

    不能只靠 `inspect.getclosurevars`：参数标注（`T.Tensor(B_shape, dtype)`）在
    def 执行时就在外层求值完了，这些名字根本不会成为函数体的自由变量，闭包里查
    不到。tile 参数恰恰大量出现在标注里，故必须取定义处的 f_locals。
    """
    import sys as _sys
    fr = _sys._getframe(1)
    scope = dict(fr.f_globals)
    scope.update(fr.f_locals)
    return PrimFuncDef(fn, scope)
