"""Layout 表示（SPEC §4 Buffer.layout / §5 Pass 2）。

两族：

* **shared layout** —— `SwizzleLayout`（128B/64B/32B 三档）与 `PaddedLayout`。
  决策树见 `choose_shared_layout`，规则移植自基线 `MakeGemmABLayout` 的级联。
  与基线的一处形式差异：基线把 swizzle 结果表达成 (tc, ts, index) 三维重排，
  mini 用「行主序 + panel 内 XOR 置换」表达。两者的 bank 行为完全等价——XOR 只在
  一个 128B/64B/32B panel **内部**置换 16B chunk，不跨 panel，故 panel 与 bank 的
  对应关系不变；而行主序让地址算术少一层除法，也让 cp.async 的目标地址更好算。

* **fragment layout** —— `FragmentLayout`，用「原子分解」表示寄存器 tile 在
  (warp, lane, local) 三个来源上的铺开方式。这是本编译器里唯一需要正反双向
  求值的映射：正向（坐标 → 线程+局部下标）供 reduce 与 S→F 拷贝，反向（局部
  下标 → 坐标）供 T.Parallel 与 F→G 拷贝。
"""

from __future__ import annotations

import dataclasses
import math
from typing import List, Optional, Sequence, Tuple

from . import ir
from .ir import Const, Expr, Var, wrap


# ===========================================================================
# shared layout
# ===========================================================================
class SharedLayout:
    rows: int
    cols: int

    def size(self) -> int:
        """分配的元素数。"""
        raise NotImplementedError

    def offset(self, i, j) -> Expr:
        raise NotImplementedError

    def desc(self) -> str:
        raise NotImplementedError


@dataclasses.dataclass
class PaddedLayout(SharedLayout):
    rows: int
    cols: int
    pad: int

    def size(self) -> int:
        return self.rows * (self.cols + self.pad)

    def offset(self, i, j) -> Expr:
        return wrap(i) * (self.cols + self.pad) + wrap(j)

    def desc(self) -> str:
        return f"Padded(pad={self.pad})"


@dataclasses.dataclass
class SwizzleLayout(SharedLayout):
    """行主序 + panel 内 XOR。

    vec    : 一个 16B chunk 的元素数（16-bit 元素为 8）
    chunks : 一个 panel 内的 chunk 数，8/4/2 分别对应 128B/64B/32B
    phase  : (i % 8) // (8 // chunks)，与基线 xor8x8/xor4x4/xor2x2 的取位一致
    """
    rows: int
    cols: int
    elem_bits: int
    chunks: int

    @property
    def vec(self) -> int:
        return 128 // self.elem_bits

    @property
    def panel(self) -> int:
        return self.vec * self.chunks

    def size(self) -> int:
        return self.rows * self.cols

    def offset(self, i, j) -> Expr:
        i, j = wrap(i), wrap(j)
        vec, panel = self.vec, self.panel
        phase = (i % 8) // (8 // self.chunks)
        if self.cols <= panel:
            # 整行只有一个 panel：省掉 panel 分解这一层除法
            return i * self.cols + ((j // vec) ^ phase) * vec + j % vec
        # j 的三段分解：panel 号 / panel 内 chunk 号 / chunk 内偏移
        return (i * self.cols + (j // panel) * panel
                + (((j % panel) // vec) ^ phase) * vec + j % vec)

    def offset_chunk(self, i, j_chunk_elems) -> Expr:
        """j 已知为 vec 的整数倍时的快路径（cp.async / ldmatrix 都满足）。"""
        return self.offset(i, j_chunk_elems)

    def desc(self) -> str:
        return f"Swizzle({self.chunks * self.vec * self.elem_bits // 8}B)"


def choose_shared_layout(rows: int, cols: int, dtype: str) -> SharedLayout:
    """SPEC §5 Pass 2 的 swizzle 决策树：128B → 64B → 32B → Padded。

    判据是最内维连续字节数与 16B chunk 的整除关系，与基线 `MakeGemmABLayout`
    的 `mat_continuous % (vector_size * {8,4,2})` 级联逐条对应。
    """
    bits = ir.dtype_bits(dtype)
    vec = 128 // bits
    if cols % (vec * 8) == 0:
        return SwizzleLayout(rows, cols, bits, 8)
    if cols % (vec * 4) == 0:
        return SwizzleLayout(rows, cols, bits, 4)
    if cols % (vec * 2) == 0:
        return SwizzleLayout(rows, cols, bits, 2)
    # 落到 padding：最内维是 256 bit 的整数倍时补 128 bit，打散 bank 冲突。
    pad = vec if (cols * bits) % 256 == 0 else 0
    return PaddedLayout(rows, cols, pad)


# ===========================================================================
# fragment layout
# ===========================================================================
@dataclasses.dataclass(frozen=True)
class FragAtom:
    """一个分解原子。

    src    : 'local' | 'lane' | 'warp'
    extent : 该原子的取值个数
    dim    : 贡献到逻辑坐标的哪一维
    stride : 该维上的步长
    """
    src: str
    extent: int
    dim: int
    stride: int
    #: stride==0 表示**冗余维**：该原子的多个取值持有同一份数据（例如 1D 行
    #: 统计量在 tid4 上被 4 条 lane 冗余持有）。冗余维不参与「铺满」校验，正向
    #: 求值时取第 0 个副本。


@dataclasses.dataclass
class FragmentLayout:
    shape: Tuple[int, ...]
    #: 每个 src 的原子按「低位在前」的混合进制排列
    atoms: Tuple[FragAtom, ...]
    threads: int

    def __post_init__(self):
        self.atoms = tuple(self.atoms)
        self.validate()

    # -- 基本量 ------------------------------------------------------------
    def _by_src(self, src: str) -> List[FragAtom]:
        return [a for a in self.atoms if a.src == src]

    @property
    def local_size(self) -> int:
        n = 1
        for a in self._by_src("local"):
            n *= a.extent
        return n

    @property
    def n_warps(self) -> int:
        n = 1
        for a in self._by_src("warp"):
            n *= a.extent
        return n

    def validate(self):
        """每一维必须被原子「嵌套整除」地铺满：stride 递增且首个为 1。"""
        for d, ext in enumerate(self.shape):
            ats = sorted([a for a in self.atoms if a.dim == d and a.stride != 0],
                         key=lambda a: a.stride)
            acc = 1
            for a in ats:
                if a.stride != acc:
                    raise ValueError(
                        f"fragment layout 第 {d} 维分解不连续：期望 stride={acc}，"
                        f"实得 {a.stride}（{a}）"
                    )
                acc *= a.extent
            if acc != ext:
                raise ValueError(
                    f"fragment layout 第 {d} 维覆盖 {acc} ≠ shape {ext}"
                )
        lane_n = 1
        for a in self._by_src("lane"):
            lane_n *= a.extent
        if lane_n != 32:
            raise ValueError(f"lane 原子乘积须为 32，实得 {lane_n}")
        if self.n_warps * 32 != self.threads:
            raise ValueError(
                f"warp 原子乘积 {self.n_warps} × 32 ≠ threads {self.threads}"
            )

    # -- 反向：(local, tid) → 坐标 ----------------------------------------
    def coords(self, local, tid) -> List[Expr]:
        local, tid = wrap(local), wrap(tid)
        lane = tid % 32
        warp = tid // 32
        src_expr = {"local": local, "lane": lane, "warp": warp}
        acc = {"local": 1, "lane": 1, "warp": 1}
        out = [wrap(0) for _ in self.shape]
        for a in self.atoms:
            idx = (src_expr[a.src] // acc[a.src]) % a.extent
            acc[a.src] *= a.extent
            out[a.dim] = out[a.dim] + idx * a.stride
        return out

    # -- 正向：坐标 → (thread, local) --------------------------------------
    def index_of(self, coords: Sequence) -> Tuple[Expr, Expr]:
        coords = [wrap(c) for c in coords]
        parts = {"local": wrap(0), "lane": wrap(0), "warp": wrap(0)}
        acc = {"local": 1, "lane": 1, "warp": 1}
        for a in self.atoms:
            if a.stride == 0:
                acc[a.src] *= a.extent      # 冗余维：取第 0 个副本
                continue
            idx = (coords[a.dim] // a.stride) % a.extent
            parts[a.src] = parts[a.src] + idx * acc[a.src]
            acc[a.src] *= a.extent
        thread = parts["warp"] * 32 + parts["lane"]
        return thread, parts["local"]

    # -- 归约辅助 ----------------------------------------------------------
    def lane_bits_along(self, dim: int) -> int:
        """沿 dim 变化的 lane bit 掩码，供 warp shuffle 蝶形（reduce.cuh）。"""
        bits, acc = 0, 1
        for a in self.atoms:
            if a.src == "lane":
                if a.dim == dim:
                    lo = int(math.log2(acc))
                    n = int(math.log2(a.extent))
                    for b in range(n):
                        bits |= 1 << (lo + b)
                acc *= a.extent
        return bits

    def warps_along(self, dim: int) -> int:
        n = 1
        for a in self.atoms:
            if a.src == "warp" and a.dim == dim:
                n *= a.extent
        return n

    def local_atoms_along(self, dim: int) -> List[Tuple[int, int]]:
        """沿 dim 的 local 原子 (在 local 编码里的权重, extent)。"""
        out, acc = [], 1
        for a in self.atoms:
            if a.src == "local":
                if a.dim == dim:
                    out.append((acc, a.extent))
                acc *= a.extent
        return out

    def desc(self) -> str:
        return (f"Fragment(shape={self.shape}, local={self.local_size}, "
                f"threads={self.threads})")


# ---------------------------------------------------------------------------
# mma m16n8k16 的三张标准布局（PTX ISA 定义，见 templates/mma.cuh 注释）
# ---------------------------------------------------------------------------
def mma_c_layout(block_m: int, block_n: int, warps_m: int, warps_n: int) -> FragmentLayout:
    """累加器 C（fp32）在 (block_m, block_n) 上的分布。

    warp 平铺 warps_m × warps_n，每个 warp 负责 (block_m/warps_m, block_n/warps_n)，
    warp 内再按 m16n8 atom 重复 mt × nt 次。
    """
    assert block_m % (16 * warps_m) == 0, (block_m, warps_m)
    assert block_n % (8 * warps_n) == 0, (block_n, warps_n)
    mt = block_m // (16 * warps_m)
    nt = block_n // (8 * warps_n)
    atoms = [
        # local，低位在前：c[0..3] = (n+0,m+0),(n+1,m+0),(n+0,m+8),(n+1,m+8)
        FragAtom("local", 2, 1, 1),
        FragAtom("local", 2, 0, 8),
        FragAtom("local", nt, 1, 8),
        FragAtom("local", mt, 0, 16),
        # lane：tid4 = lane%4 → 列，gid = lane/4 → 行
        FragAtom("lane", 4, 1, 2),
        FragAtom("lane", 8, 0, 1),
        # warp：w = wm*warps_n + wn
        FragAtom("warp", warps_n, 1, nt * 8),
        FragAtom("warp", warps_m, 0, mt * 16),
    ]
    return FragmentLayout((block_m, block_n), atoms, warps_m * warps_n * 32)


def mma_a_layout(block_m: int, block_k: int, warps_m: int, warps_n: int) -> FragmentLayout:
    """A 操作数（16-bit）在 (block_m, block_k) 上的分布。

    注意 A 沿 k 维**不被 warp 切分**（每个 warp 都要完整的 k），故 warps_n 这个
    原子挂在 k 维上是不合法的；这里让 warps_n 退化为在 m 维上重复读取——即所有
    n 方向的 warp 共享同一份 A 坐标。为保持 FragmentLayout 的「每维恰好铺满」
    不变量，只在 warps_n == 1 时构造 A fragment（FullRow policy）。
    """
    if warps_n != 1:
        raise ValueError(
            "A 作为 fragment 操作数要求 warp 沿 N 不切分（policy=FullRow）；"
            "SPEC §3.2 的 Square policy 下 A 必须来自 shared。"
        )
    assert block_m % (16 * warps_m) == 0
    assert block_k % 16 == 0
    mt = block_m // (16 * warps_m)
    kt = block_k // 16
    atoms = [
        FragAtom("local", 2, 1, 1),        # 寄存器内打包的 k 与 k+1
        FragAtom("local", 2, 0, 8),        # a[1]/a[3]：m + 8
        FragAtom("local", 2, 1, 8),        # a[2]/a[3]：k + 8
        FragAtom("local", kt, 1, 16),      # k-tile 重复
        FragAtom("local", mt, 0, 16),      # m-tile 重复
        FragAtom("lane", 4, 1, 2),         # tid4 → k 的 2 步
        FragAtom("lane", 8, 0, 1),         # gid  → m
        FragAtom("warp", warps_m, 0, mt * 16),
    ]
    return FragmentLayout((block_m, block_k), atoms, warps_m * 32)


def reduced_layout(src: FragmentLayout, dim: int) -> FragmentLayout:
    """src 沿 `dim` 归约之后的 1D 布局。

    把 src 的原子分解原样搬过来，只处理被归约掉的那一维：

    * 该维上的 **local** 原子直接丢弃——归约后每个线程在这一维只剩一个值，
      留着只会白占寄存器；
    * 该维上的 **lane / warp** 原子降为冗余维（stride=0）。它们不能丢：归约结果
      在这些 lane/warp 上是**广播**存在的（shuffle 蝶形之后人手一份），布局必须
      如实反映，否则正向求值会算出不存在的线程。

    这样得到的布局，在 mma 累加器上与手写的 `row_layout` 逐原子一致，同时又能处理
    `default_fragment` 这类非 gemm 来源——rmsnorm 的 `T.Parallel` 累加正是后者。
    """
    keep = [d for d in range(len(src.shape)) if d != dim]
    if len(keep) != 1:
        raise ValueError(f"只支持 2D 沿一维归约到 1D，实得 shape={src.shape} dim={dim}")
    atoms = []
    for a in src.atoms:
        if a.dim == dim:
            if a.src == "local":
                continue
            atoms.append(FragAtom(a.src, a.extent, 0, 0))
        else:
            atoms.append(FragAtom(a.src, a.extent, 0, a.stride))
    return FragmentLayout((src.shape[keep[0]],), tuple(atoms), src.threads)


def row_layout(block_m: int, warps_m: int, warps_n: int = 1) -> FragmentLayout:
    """1D 行统计量（online softmax 的 m/l）的分布：与 C 的行分布一致。

    每行由持有该行的 8 条 lane（gid 相同的那 4 条 × ...）冗余持有——具体地，
    C 布局里行只由 gid=lane/4 决定，故同一行被 tid4 的 4 条 lane 共同持有，
    reduce 后 4 条 lane 值相同，天然满足「广播」需求，无需额外 shuffle。
    """
    assert block_m % (16 * warps_m) == 0
    mt = block_m // (16 * warps_m)
    atoms = [
        FragAtom("local", 2, 0, 8),
        FragAtom("local", mt, 0, 16),
        FragAtom("lane", 4, 0, 0),          # 冗余维：4 条 lane 持同一行
        FragAtom("lane", 8, 0, 1),
        FragAtom("warp", warps_n, 0, 0),    # 冗余维：N 方向的 warp 持同一行
        FragAtom("warp", warps_m, 0, mt * 16),
    ]
    return FragmentLayout((block_m,), atoms, warps_m * warps_n * 32)


# ---------------------------------------------------------------------------
# T.annotate_layout 的用户侧表达（SPEC §3.3 逃生舱）
#
# 用户写 `T.annotate_layout({A_s: mtl.layout.Swizzle(64)})` 时还不知道 buffer 的
# shape 与 dtype——那要等 Pass 2。故这里只记「意图」，由 `resolve_annotation`
# 在 Pass 2 里连同 shape 一起实例化。
# ---------------------------------------------------------------------------
class LayoutIntent:
    def __init__(self, kind: str, arg: int):
        self.kind, self.arg = kind, arg

    def __repr__(self):
        return f"{self.kind}({self.arg})"


def Swizzle(bytes_per_panel: int) -> LayoutIntent:
    """bytes_per_panel ∈ {128, 64, 32}。"""
    if bytes_per_panel not in (128, 64, 32):
        raise ValueError("Swizzle 只支持 128/64/32 字节三档（SPEC §5 Pass 2）")
    return LayoutIntent("swizzle", bytes_per_panel)


def Padded(pad_elements: int) -> LayoutIntent:
    return LayoutIntent("padded", pad_elements)


def Linear() -> LayoutIntent:
    """不做任何重排的行主序。主要用于对照实验（例如量化 swizzle 的收益）。"""
    return LayoutIntent("padded", 0)


def resolve_annotation(intent, rows: int, cols: int, dtype: str) -> SharedLayout:
    if isinstance(intent, SharedLayout):
        return intent
    if not isinstance(intent, LayoutIntent):
        raise TypeError(f"无法识别的 layout 标注：{intent!r}")
    if intent.kind == "padded":
        return PaddedLayout(rows, cols, intent.arg)
    bits = ir.dtype_bits(dtype)
    chunks = intent.arg * 8 // 128
    vec = 128 // bits
    if cols % (vec * chunks) != 0:
        raise ValueError(
            f"手工指定的 Swizzle({intent.arg}B) 要求最内维是 {vec * chunks} 的倍数，"
            f"实得 {cols}（SPEC §3.3：逃生舱不豁免对齐约束）")
    return SwizzleLayout(rows, cols, bits, chunks)
