"""Pass 7：IR → CUDA C++ 源码（SPEC §5）。

**输出源码与架构无关**——架构差异只体现在编译标志（SPEC §5 pass 7 / §6）。
本文件不得根据 arch 产生任何分支，这是「一条指令路径」在 codegen 层的形式。

按需 include 用 need_* 旗标法：扫描生成过程中用到的模板符号，只 include 真正
需要的 header，减少 NVRTC 的编译时间。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set

from . import ir
from .ir import (Alloc, BinOp, Buffer, Call, Cast, Const, Evaluate, Expr, For,
                 IfThenElse, KernelLaunch, Load, PrimFunc, Ramp, Select, SeqStmt,
                 Stmt, Store, Var, ctype, dtype_bytes, is_float)

VEC_CTYPE = {16: "tl::vec16", 8: "tl::vec8", 4: "tl_u32", 2: "tl_u16"}

#: 内建标量函数 → 模板库符号。SPEC §3.2「标量族」。
INTRIN = {
    "exp2": "tl::exp2", "log2": "tl::log2", "rsqrt": "tl::rsqrt",
    "max": "tl::fmax", "min": "tl::fmin", "abs": "tl::fabs",
}


class CodegenError(RuntimeError):
    pass


class CudaCodegen:
    def __init__(self):
        self.lines: List[str] = []
        self.indent = 1
        self.needs: Set[str] = {"common"}
        self._tmp = 0

    # -- 小工具 -----------------------------------------------------------
    def emit(self, s: str = ""):
        self.lines.append(("  " * self.indent + s) if s else "")

    def tmp(self, prefix="_t") -> str:
        self._tmp += 1
        return f"{prefix}{self._tmp}"

    # ===================================================================
    # 表达式
    # ===================================================================
    def ex(self, e) -> str:
        e = ir.wrap(e) if not isinstance(e, Expr) else e

        if isinstance(e, Const):
            v = e.value
            if e.dtype == "bool":
                return "true" if v else "false"
            if isinstance(v, float):
                if v == float("inf"):
                    lit = "tl::infinity_f32()"
                elif v == float("-inf"):
                    lit = "(-tl::infinity_f32())"
                else:
                    lit = f"{v!r}f"
                if e.dtype in ("float16", "bfloat16"):
                    return f"tl::cvt<{ctype(e.dtype)}>({lit})"
                return lit
            # 半精度常量一律显式构造——整型字面量同样会造成重载二义：`0 - bf16`
            # 里内置的 arithmetic-arithmetic 与 cuda_bf16.h 的 operator- 都能匹配。
            # 一元负号会生成 Const(0, dtype)，正是这条路径。
            if e.dtype in ("float16", "bfloat16"):
                return f"tl::cvt<{ctype(e.dtype)}>({float(v)!r}f)"
            return str(int(v))

        if isinstance(e, Var):
            return e.name

        if isinstance(e, BinOp):
            # 混合精度的显式提升：`bf16 * float` 在 CUDA 里是二义的
            # （内置的 arithmetic*arithmetic 与 cuda_bf16.h 的 operator* 都能匹配），
            # nvcc/NVRTC 直接拒编。IR 层已经把结果 dtype 提升成 fp32，这里把窄边
            # 也显式转过去，让重载选择唯一。
            def _opnd(sub, other_dtype):
                txt = self.ex(sub)
                if sub.dtype != other_dtype and sub.dtype in ("float16", "bfloat16"):
                    self.needs.add("common")
                    return f"tl::cvt_f32({txt})"
                return txt

            a, b = _opnd(e.a, e.b.dtype), _opnd(e.b, e.a.dtype)
            op = e.op
            if op == "//":
                # 整数除法：IR 语义是 floor div，但索引算术恒非负，故与 C 的
                # 截断除法一致。非负性由生成器保证（所有索引来自 tile 分解）。
                op = "/"
            if op == "%":
                op = "%"
            return f"({a} {op} {b})"

        if isinstance(e, Cast):
            x = self.ex(e.x)
            if e.dtype == "float32":
                return f"tl::cvt_f32({x})"
            if e.dtype == "int32":
                return f"((int)({x}))"
            if e.dtype in ("float16", "bfloat16"):
                src_f32 = x if e.x.dtype == "float32" else f"tl::cvt_f32({x})"
                return f"tl::cvt<{ctype(e.dtype)}>({src_f32})"
            return f"(({ctype(e.dtype)})({x}))"

        if isinstance(e, Select):
            return f"({self.ex(e.cond)} ? {self.ex(e.a)} : {self.ex(e.b)})"

        if isinstance(e, Load):
            if e.lanes > 1:
                vt = VEC_CTYPE[e.lanes * dtype_bytes(e.dtype)]
                return f"(*(const {vt}*)(&{self.buf_ref(e.buffer, e.indices)}))"
            return self.buf_ref(e.buffer, e.indices)

        if isinstance(e, Call):
            return self.call(e)

        if isinstance(e, Ramp):
            raise CodegenError("Ramp 只应出现在向量化访存的索引位置")

        raise CodegenError(f"无法生成表达式：{e!r} ({type(e).__name__})")

    def call(self, e: Call) -> str:
        name, args = e.name, e.args
        if name == "addr_of":
            assert isinstance(args[0], Load)
            return f"(&{self.buf_ref(args[0].buffer, args[0].indices)})"
        if name == "smem_addr":
            self.needs.add("common")
            return f"tl::smem_addr({self.ex(args[0])})"
        if name == "raw":
            # 直接嵌入的源码片段（模板调用等），args[0] 是 Const(str)
            return args[0].value
        if name in ("max", "min") and e.dtype == "int32":
            # 整型 min/max 用三元式，避免走浮点 intrinsic（索引算术会被截断）
            a, b = self.ex(args[0]), self.ex(args[1])
            op = ">" if name == "max" else "<"
            return f"(({a}) {op} ({b}) ? ({a}) : ({b}))"
        if name in INTRIN:
            self.needs.add("common")
            return f"{INTRIN[name]}({', '.join(self.ex(a) for a in args)})"
        if name == "!":
            return f"(!{self.ex(args[0])})"
        if name.startswith("tl::mma"):
            self.needs.add("mma")
        elif name.startswith("tl::cp_async"):
            self.needs.add("copy")
        elif name.startswith("tl::ldmatrix"):
            self.needs.add("ldsm")
        elif name.startswith("tl::warp_allreduce") or name.startswith("tl::block_allreduce"):
            self.needs.add("reduce")
        return f"{name}({', '.join(self.ex(a) for a in args)})"

    # ===================================================================
    # buffer 访问
    # ===================================================================
    def buf_ref(self, buf: Buffer, indices: List[Expr]) -> str:
        idx = self.flat_index(buf, indices)
        return f"{buf.name}[{idx}]"

    def flat_index(self, buf: Buffer, indices: List[Expr]) -> str:
        if len(indices) == 1:
            return self.ex(indices[0])
        strides = buf.strides if buf.strides is not None else buf.default_strides()
        if len(indices) != len(strides):
            raise CodegenError(
                f"buffer {buf.name} 索引数 {len(indices)} 与 stride 数 {len(strides)} 不符"
            )
        terms = []
        for i, s in zip(indices, strides):
            if isinstance(s, int) and s == 1:
                terms.append(self.ex(i))
            elif isinstance(s, int) and s == 0:
                continue
            else:
                terms.append(f"({self.ex(i)} * {self.ex(ir.wrap(s))})")
        return " + ".join(terms) if terms else "0"

    # ===================================================================
    # 语句
    # ===================================================================
    def st(self, s: Stmt):
        if s is None:
            return

        if isinstance(s, SeqStmt):
            for x in s.stmts:
                self.st(x)
            return

        if isinstance(s, Store):
            self.gen_store(s)
            return

        if isinstance(s, For):
            self.gen_for(s)
            return

        if isinstance(s, IfThenElse):
            self.emit(f"if ({self.ex(s.cond)}) {{")
            self.indent += 1
            self.st(s.then_)
            self.indent -= 1
            if s.else_ is not None:
                self.emit("} else {")
                self.indent += 1
                self.st(s.else_)
                self.indent -= 1
            self.emit("}")
            return

        if isinstance(s, Alloc):
            self.gen_alloc(s)
            return

        if isinstance(s, Evaluate):
            v = s.value
            if isinstance(v, ir.TileOp):
                raise CodegenError(
                    f"codegen 收到未 lower 的 tile op {type(v).__name__}——"
                    "违反不变量 I1 的下游要求：Pass 4 必须已展开全部 TileOp"
                )
            self.emit(self.ex(v) + ";")
            return

        raise CodegenError(f"无法生成语句：{type(s).__name__}")

    def gen_store(self, s: Store):
        body_lines = []
        if s.lanes > 1:
            vt = VEC_CTYPE[s.lanes * dtype_bytes(s.buffer.dtype)]
            if not isinstance(s.value, Load) or s.value.lanes != s.lanes:
                raise CodegenError("向量化 Store 的右值必须是同宽的 Load")
            lhs = f"*({vt}*)(&{self.buf_ref(s.buffer, s.indices)})"
            rhs = f"*(const {vt}*)(&{self.buf_ref(s.value.buffer, s.value.indices)})"
            body_lines.append(f"{lhs} = {rhs};")
        else:
            val = s.value
            if val.dtype != s.buffer.dtype:
                val = Cast(s.buffer.dtype, val)
            body_lines.append(f"{self.buf_ref(s.buffer, s.indices)} = {self.ex(val)};")

        if s.pred is not None:
            self.emit(f"if ({self.ex(s.pred)}) {{")
            self.indent += 1
            for l in body_lines:
                self.emit(l)
            self.indent -= 1
            self.emit("}")
        else:
            for l in body_lines:
                self.emit(l)

    def gen_for(self, s: For):
        if s.kind in ("parallel", "pipelined"):
            raise CodegenError(
                f"codegen 收到 kind={s.kind} 的 For——违反不变量 I3："
                "Pass 5 之后不应再存在 parallel/pipelined 循环"
            )
        if s.kind == "thread":
            self.emit(f"const int {s.var.name} = {s.bind};")
            self.st(s.body)
            return
        ext = self.ex(s.extent)
        beg = self.ex(s.begin)
        if s.kind == "unroll":
            self.emit("#pragma unroll")
        v = s.var.name
        self.emit(f"for (int {v} = {beg}; {v} < {ext}; ++{v}) {{")
        self.indent += 1
        self.st(s.body)
        self.indent -= 1
        self.emit("}")

    def gen_alloc(self, s: Alloc):
        b = s.buffer
        if b.scope in ("fragment", "local"):
            n = b.layout.local_size if (b.scope == "fragment" and b.layout is not None) \
                else _prod(b.shape)
            self.emit(f"{ctype(b.dtype)} {b.name}[{n}];")
        elif b.scope == "shared":
            if b.smem_offset is None:
                raise CodegenError(
                    f"shared buffer {b.name} 没有字节偏移——Pass 6 未运行（不变量 I3）"
                )
            self.emit(
                f"{ctype(b.dtype)}* {b.name} = "
                f"({ctype(b.dtype)}*)(_smem + {b.smem_offset});"
            )
        else:
            raise CodegenError(f"不支持在 kernel 内分配 scope={b.scope} 的 buffer")
        self.st(s.body)


def _prod(xs):
    n = 1
    for x in xs:
        n *= x
    return n


# ===========================================================================
# 顶层：PrimFunc → 完整 .cu 源码
# ===========================================================================
_HEADER_ORDER = ["common", "mma", "copy", "ldsm", "reduce"]


def generate(func: PrimFunc) -> Dict[str, object]:
    """返回 {'source': str, 'kernels': [{'name','grid','threads','smem'}...]}。

    一个 prim_func 内的多个 `T.Kernel` 块生成多个 `__global__`，按序 launch
    （SPEC §3.2「结构」第二条，split-KV 的 partial+combine 惯用法必需）。
    """
    launches = _collect_launches(func.body)
    if not launches:
        raise CodegenError("prim_func 内没有 T.Kernel 块")

    cg = CudaCodegen()
    kernels = []
    bodies: List[str] = []

    for i, kl in enumerate(launches):
        cg.lines = []
        cg.indent = 1
        name = f"{func.name}_k{i}" if len(launches) > 1 else func.name
        params = _signature(func)
        cg.emit("const int _tid = (int)threadIdx.x;")
        cg.emit("const int _bx = (int)blockIdx.x;")
        cg.emit("const int _by = (int)blockIdx.y;")
        cg.emit("const int _bz = (int)blockIdx.z;")
        cg.emit("(void)_tid; (void)_bx; (void)_by; (void)_bz;")
        if kl.smem_bytes > 0:
            cg.emit("extern __shared__ __align__(16) tl_u8 _smem[];")
        cg.st(kl.body)
        body = "\n".join(cg.lines)
        sig = (f'extern "C" __global__ void __launch_bounds__({kl.threads}) '
               f"{name}({params}) {{\n{body}\n}}")
        bodies.append(sig)
        kernels.append(dict(name=name, grid=tuple(kl.grid), threads=kl.threads,
                            smem=kl.smem_bytes))

    includes = "\n".join(f'#include "{h}.cuh"' for h in _HEADER_ORDER
                         if h in cg.needs)
    src = ("// generated by mini-tilelang codegen (SPEC §5 pass 7)\n"
           "// 本文件与架构无关：架构差异只体现在编译标志。\n"
           f"{includes}\n\n" + "\n\n".join(bodies) + "\n")
    return dict(source=src, kernels=kernels, needs=sorted(cg.needs))


def _signature(func: PrimFunc) -> str:
    parts = []
    for p in func.abi:
        if isinstance(p, Buffer):
            parts.append(f"{ctype(p.dtype)}* __restrict__ {p.name}")
        elif isinstance(p, Var):
            parts.append(f"{ctype(p.dtype)} {p.name}")
        else:
            raise CodegenError(f"不支持的参数类型 {type(p).__name__}")
    return ", ".join(parts)


def _collect_launches(s: Stmt) -> List[KernelLaunch]:
    out: List[KernelLaunch] = []
    for x in ir.post_order_stmts(s):
        if isinstance(x, KernelLaunch):
            out.append(x)
    return out
