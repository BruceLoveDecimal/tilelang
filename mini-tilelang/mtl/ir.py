"""IR 定义（SPEC §4）。

单文件、Python dataclass、节点 ~15 个。设计要点是不变量 I1：

    I1  tile op 在 Pass 4 之前保持 `Evaluate(TileOp)` 不透明节点
        ——「编译器不理解计算语义，只调度它」在 IR 层的对应物。

因此 TileOp 不是 Expr 的子类，也没有任何 pass 会去看它内部的算术；Pass 2/3 只
读它的 buffer 引用与方向，Pass 4 才第一次展开它。
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# ---------------------------------------------------------------------------
# dtype
# ---------------------------------------------------------------------------
#: SPEC §3.4：仅这几种。其余不支持。
DTYPES = {
    "float16": dict(bits=16, ctype="tl::fp16_t", torch="float16", is_float=True),
    "bfloat16": dict(bits=16, ctype="tl::bf16_t", torch="bfloat16", is_float=True),
    "float32": dict(bits=32, ctype="float", torch="float32", is_float=True),
    "int32": dict(bits=32, ctype="int", torch="int32", is_float=False),
    # uint32 只在 kernel 内部出现（mma/ldmatrix 的寄存器操作数），不作为参数 dtype
    "uint32": dict(bits=32, ctype="tl_u32", torch="int32", is_float=False),
    "uint8": dict(bits=8, ctype="tl_u8", torch="uint8", is_float=False),
    "bool": dict(bits=8, ctype="bool", torch="bool", is_float=False),
}

_DTYPE_ALIASES = {"fp16": "float16", "half": "float16", "bf16": "bfloat16",
                  "fp32": "float32", "float": "float32", "int": "int32"}


def norm_dtype(dt: str) -> str:
    dt = _DTYPE_ALIASES.get(dt, dt)
    if dt not in DTYPES:
        raise TypeError(
            f"dtype {dt!r} 不在 SPEC §3.4 的支持集 {sorted(DTYPES)} 内。"
        )
    return dt


def dtype_bits(dt: str) -> int:
    return DTYPES[norm_dtype(dt)]["bits"]


def dtype_bytes(dt: str) -> int:
    return dtype_bits(dt) // 8


def ctype(dt: str) -> str:
    return DTYPES[norm_dtype(dt)]["ctype"]


def is_float(dt: str) -> bool:
    return DTYPES[norm_dtype(dt)]["is_float"]


# ---------------------------------------------------------------------------
# 表达式
# ---------------------------------------------------------------------------
class Expr:
    dtype: str

    # 运算符重载让 pass 与 kernel 构造代码写起来接近数学式。
    def __add__(self, o): return BinOp("+", self, wrap(o))
    def __radd__(self, o): return BinOp("+", wrap(o), self)
    def __sub__(self, o): return BinOp("-", self, wrap(o))
    def __rsub__(self, o): return BinOp("-", wrap(o), self)
    def __mul__(self, o): return BinOp("*", self, wrap(o))
    def __rmul__(self, o): return BinOp("*", wrap(o), self)
    def __floordiv__(self, o): return BinOp("//", self, wrap(o))
    def __rfloordiv__(self, o): return BinOp("//", wrap(o), self)
    def __mod__(self, o): return BinOp("%", self, wrap(o))
    def __rmod__(self, o): return BinOp("%", wrap(o), self)
    def __truediv__(self, o): return BinOp("/", self, wrap(o))
    def __rtruediv__(self, o): return BinOp("/", wrap(o), self)
    def __neg__(self): return BinOp("-", Const(0, self.dtype), self)
    def __lt__(self, o): return BinOp("<", self, wrap(o))
    def __le__(self, o): return BinOp("<=", self, wrap(o))
    def __gt__(self, o): return BinOp(">", self, wrap(o))
    def __ge__(self, o): return BinOp(">=", self, wrap(o))
    def __and__(self, o): return BinOp("&&", self, wrap(o))
    def __or__(self, o): return BinOp("||", self, wrap(o))
    def __xor__(self, o): return BinOp("^", self, wrap(o))
    def __rshift__(self, o): return BinOp(">>", self, wrap(o))
    def __lshift__(self, o): return BinOp("<<", self, wrap(o))
    def eq(self, o): return BinOp("==", self, wrap(o))
    def ne(self, o): return BinOp("!=", self, wrap(o))

    def __hash__(self):
        return id(self)


def wrap(v) -> "Expr":
    if isinstance(v, Expr):
        return v
    if isinstance(v, bool):
        return Const(v, "bool")
    if isinstance(v, int):
        return Const(v, "int32")
    if isinstance(v, float):
        return Const(v, "float32")
    raise TypeError(f"无法作为 IR 表达式使用：{v!r} ({type(v).__name__})")


@dataclasses.dataclass(eq=False)
class Var(Expr):
    name: str
    dtype: str = "int32"

    def __repr__(self): return self.name


@dataclasses.dataclass(eq=False)
class Const(Expr):
    value: Any
    dtype: str = "int32"

    def __repr__(self): return repr(self.value)


@dataclasses.dataclass(eq=False)
class BinOp(Expr):
    op: str
    a: Expr
    b: Expr

    _CMP = {"<", "<=", ">", ">=", "==", "!=", "&&", "||"}

    def __post_init__(self):
        if self.op in self._CMP:
            self.dtype = "bool"
        elif self.a.dtype == "float32" or self.b.dtype == "float32":
            self.dtype = "float32"
        else:
            self.dtype = self.a.dtype

    def __repr__(self): return f"({self.a!r} {self.op} {self.b!r})"


@dataclasses.dataclass(eq=False)
class Cast(Expr):
    dtype: str
    x: Expr

    def __repr__(self): return f"cast<{self.dtype}>({self.x!r})"


@dataclasses.dataclass(eq=False)
class Load(Expr):
    buffer: "Buffer"
    indices: List[Expr]
    #: 向量宽度（元素数）。1 = 标量；Pass 5 可提升到 2/4/8。
    lanes: int = 1

    def __post_init__(self):
        self.dtype = self.buffer.dtype

    def __repr__(self):
        return f"{self.buffer.name}[{', '.join(map(repr, self.indices))}]"


@dataclasses.dataclass(eq=False)
class Call(Expr):
    name: str
    args: List[Expr]
    dtype: str = "float32"

    def __repr__(self): return f"{self.name}({', '.join(map(repr, self.args))})"


@dataclasses.dataclass(eq=False)
class Select(Expr):
    cond: Expr
    a: Expr
    b: Expr

    def __post_init__(self):
        self.dtype = self.a.dtype

    def __repr__(self): return f"({self.cond!r} ? {self.a!r} : {self.b!r})"


@dataclasses.dataclass(eq=False)
class Ramp(Expr):
    """连续向量地址：base, base+1, ..., base+lanes-1。Pass 5 向量化产物。"""
    base: Expr
    lanes: int

    def __post_init__(self):
        self.dtype = self.base.dtype


# ---------------------------------------------------------------------------
# Buffer
# ---------------------------------------------------------------------------
SCOPES = ("global", "shared", "fragment", "local")


@dataclasses.dataclass(eq=False)
class Buffer:
    name: str
    shape: Tuple[Any, ...]
    dtype: str
    scope: str
    layout: Optional[Any] = None       # Pass 2 填充：SwizzleLayout / PaddedLayout / Fragment
    strides: Optional[Tuple[Any, ...]] = None
    #: Pass 6 填充：shared buffer 在动态 smem arena 内的字节偏移（不变量 I3）
    smem_offset: Optional[int] = None

    def __post_init__(self):
        self.dtype = norm_dtype(self.dtype)
        assert self.scope in SCOPES, self.scope
        self.shape = tuple(self.shape)
        if self.scope in ("shared", "fragment"):
            # 不变量 I2：shared/fragment 的 shape 恒为编译期常量。
            for s in self.shape:
                if not isinstance(s, int):
                    raise TypeError(
                        f"buffer {self.name!r} 的 shape 含非常量项 {s!r}；"
                        "SPEC §3.4 规定运行时标量不得出现在 alloc shape 中"
                        "（这是不需要符号推理引擎的前提）。"
                    )

    @property
    def nbytes(self) -> int:
        n = 1
        for s in self.shape:
            n *= s
        return n * dtype_bytes(self.dtype)

    def default_strides(self):
        st, acc = [], 1
        for s in reversed(self.shape):
            st.append(acc)
            acc = acc * s if isinstance(acc, int) and isinstance(s, int) else BinOp("*", wrap(acc), wrap(s))
        return tuple(reversed(st))

    def __repr__(self):
        return f"Buffer({self.name}, {self.shape}, {self.dtype}, {self.scope})"


# ---------------------------------------------------------------------------
# 语句
# ---------------------------------------------------------------------------
class Stmt:
    pass


#: For.kind 取值。不变量 I3：Pass 5 之后不再存在 parallel/pipelined。
FOR_KINDS = ("serial", "parallel", "pipelined", "unroll", "vectorized", "thread")


@dataclasses.dataclass(eq=False)
class For(Stmt):
    var: Var
    extent: Expr
    kind: str
    body: Stmt
    #: pipelined 专用
    num_stages: int = 1
    #: thread 专用：绑定到哪个内建（threadIdx.x 等）
    bind: Optional[str] = None
    begin: Expr = dataclasses.field(default_factory=lambda: Const(0))

    def __post_init__(self):
        assert self.kind in FOR_KINDS, self.kind


@dataclasses.dataclass(eq=False)
class Store(Stmt):
    buffer: Buffer
    indices: List[Expr]
    value: Expr
    lanes: int = 1
    #: 谓词（越界写丢弃）
    pred: Optional[Expr] = None


@dataclasses.dataclass(eq=False)
class Alloc(Stmt):
    buffer: Buffer
    body: Stmt


@dataclasses.dataclass(eq=False)
class SeqStmt(Stmt):
    stmts: List[Stmt]

    def __post_init__(self):
        flat: List[Stmt] = []
        for s in self.stmts:
            if isinstance(s, SeqStmt):
                flat.extend(s.stmts)
            elif s is not None:
                flat.append(s)
        self.stmts = flat


@dataclasses.dataclass(eq=False)
class IfThenElse(Stmt):
    cond: Expr
    then_: Stmt
    else_: Optional[Stmt] = None


@dataclasses.dataclass(eq=False)
class Evaluate(Stmt):
    """不透明 tile op 载体（I1），或 Pass 4 之后的裸设备端调用。"""
    value: Any


@dataclasses.dataclass(eq=False)
class KernelLaunch(Stmt):
    grid: Tuple[Any, ...]
    threads: int
    body: Stmt
    name: str = "main"
    #: Pass 6 填充：动态 shared memory 总字节数
    smem_bytes: int = 0


@dataclasses.dataclass(eq=False)
class PrimFunc:
    name: str
    params: List[Buffer]          # global buffer 与运行时标量（用 ScalarParam 包裹）
    body: Stmt
    #: 运行时标量参数（SPEC §3.4）
    scalars: List[Var] = dataclasses.field(default_factory=list)
    #: 参数出现顺序（Buffer 或 Var 混排），决定 ABI
    abi: List[Any] = dataclasses.field(default_factory=list)


# ---------------------------------------------------------------------------
# Tile op（Pass 4 之前不透明）
# ---------------------------------------------------------------------------
class TileOp:
    pass


@dataclasses.dataclass(eq=False)
class BufferRegion:
    """buffer 的一块矩形区域。`starts` 可含运行时表达式，`extents` 恒为常量。"""
    buffer: Buffer
    starts: List[Expr]
    extents: List[int]

    @staticmethod
    def whole(buf: Buffer) -> "BufferRegion":
        return BufferRegion(buf, [Const(0)] * len(buf.shape), list(buf.shape))


@dataclasses.dataclass(eq=False)
class CopyOp(TileOp):
    src: BufferRegion
    dst: BufferRegion
    #: Pass 3 标注：属于流水的哪个 stage（None = 不在流水里）
    stage: Optional[int] = None


@dataclasses.dataclass(eq=False)
class GemmOp(TileOp):
    A: BufferRegion
    B: BufferRegion
    C: BufferRegion
    transpose_A: bool = False
    transpose_B: bool = False
    policy: str = "Square"
    clear_accum: bool = False


@dataclasses.dataclass(eq=False)
class FillOp(TileOp):
    dst: BufferRegion
    value: Expr


@dataclasses.dataclass(eq=False)
class ReduceOp(TileOp):
    src: BufferRegion
    dst: BufferRegion
    dim: int
    op: str          # "max" | "sum"
    clear: bool = True


@dataclasses.dataclass(eq=False)
class AsyncCommit(TileOp):
    pass


@dataclasses.dataclass(eq=False)
class AsyncWait(TileOp):
    n: int


@dataclasses.dataclass(eq=False)
class SyncThreads(TileOp):
    pass


# ---------------------------------------------------------------------------
# 遍历工具
# ---------------------------------------------------------------------------
def seq(*stmts) -> Stmt:
    flat = [s for s in stmts if s is not None]
    if len(flat) == 1:
        return flat[0]
    return SeqStmt(list(flat))


def post_order_stmts(s: Stmt):
    """深度优先枚举全部语句（含自身）。"""
    yield s
    if isinstance(s, For):
        yield from post_order_stmts(s.body)
    elif isinstance(s, SeqStmt):
        for x in s.stmts:
            yield from post_order_stmts(x)
    elif isinstance(s, IfThenElse):
        yield from post_order_stmts(s.then_)
        if s.else_ is not None:
            yield from post_order_stmts(s.else_)
    elif isinstance(s, Alloc):
        yield from post_order_stmts(s.body)
    elif isinstance(s, KernelLaunch):
        yield from post_order_stmts(s.body)


def map_stmt(s: Stmt, fn) -> Stmt:
    """自底向上重建语句树；fn 作用于重建后的节点。"""
    if isinstance(s, For):
        s = For(s.var, s.extent, s.kind, map_stmt(s.body, fn), s.num_stages,
                s.bind, s.begin)
    elif isinstance(s, SeqStmt):
        s = SeqStmt([map_stmt(x, fn) for x in s.stmts])
    elif isinstance(s, IfThenElse):
        s = IfThenElse(s.cond, map_stmt(s.then_, fn),
                       map_stmt(s.else_, fn) if s.else_ is not None else None)
    elif isinstance(s, Alloc):
        s = Alloc(s.buffer, map_stmt(s.body, fn))
    elif isinstance(s, KernelLaunch):
        s = KernelLaunch(s.grid, s.threads, map_stmt(s.body, fn), s.name,
                         s.smem_bytes)
    return fn(s)


def map_expr(e: Expr, fn) -> Expr:
    """自底向上重建表达式树。"""
    if isinstance(e, BinOp):
        e = BinOp(e.op, map_expr(e.a, fn), map_expr(e.b, fn))
    elif isinstance(e, Cast):
        e = Cast(e.dtype, map_expr(e.x, fn))
    elif isinstance(e, Load):
        e = Load(e.buffer, [map_expr(i, fn) for i in e.indices], e.lanes)
    elif isinstance(e, Call):
        e = Call(e.name, [map_expr(a, fn) for a in e.args], e.dtype)
    elif isinstance(e, Select):
        e = Select(map_expr(e.cond, fn), map_expr(e.a, fn), map_expr(e.b, fn))
    elif isinstance(e, Ramp):
        e = Ramp(map_expr(e.base, fn), e.lanes)
    return fn(e)


def subst(node, mapping: Dict[Var, Expr]):
    """变量替换。node 可为 Expr 或 Stmt。"""
    def fe(e):
        if isinstance(e, Var) and e in mapping:
            return mapping[e]
        return e

    def region(r: BufferRegion) -> BufferRegion:
        return BufferRegion(r.buffer, [map_expr(x, fe) for x in r.starts], r.extents)

    def fs(s):
        if isinstance(s, Store):
            return Store(s.buffer, [map_expr(i, fe) for i in s.indices],
                         map_expr(s.value, fe), s.lanes,
                         map_expr(s.pred, fe) if s.pred is not None else None)
        if isinstance(s, For):
            return For(s.var, map_expr(s.extent, fe), s.kind, s.body,
                       s.num_stages, s.bind, map_expr(s.begin, fe))
        if isinstance(s, IfThenElse):
            return IfThenElse(map_expr(s.cond, fe), s.then_, s.else_)
        if isinstance(s, Evaluate):
            v = s.value
            if isinstance(v, CopyOp):
                return Evaluate(CopyOp(region(v.src), region(v.dst), v.stage))
            if isinstance(v, GemmOp):
                return Evaluate(GemmOp(region(v.A), region(v.B), region(v.C),
                                       v.transpose_A, v.transpose_B, v.policy,
                                       v.clear_accum))
            if isinstance(v, FillOp):
                return Evaluate(FillOp(region(v.dst), map_expr(v.value, fe)))
            if isinstance(v, ReduceOp):
                return Evaluate(ReduceOp(region(v.src), region(v.dst), v.dim,
                                         v.op, v.clear))
            if isinstance(v, Expr):
                return Evaluate(map_expr(v, fe))
            return s
        if isinstance(s, KernelLaunch):
            return KernelLaunch(tuple(map_expr(wrap(g), fe) for g in s.grid),
                                s.threads, s.body, s.name, s.smem_bytes)
        return s

    if isinstance(node, Expr):
        return map_expr(node, fe)
    return map_stmt(node, fs)
