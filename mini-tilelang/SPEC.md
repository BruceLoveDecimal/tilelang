# Mini-TileLang 规格说明（SPEC）

| | |
|---|---|
| 版本 | v0.1（草案） |
| 状态 | 待评审 → 冻结后作为 M0–M3 的验收依据 |
| 日期 | 2026-08-17 |
| 目标架构 | sm_89（Ada）· sm_90（Hopper / **H20**）· sm_120（Blackwell / **RTX Pro 6000**） |
| 勘察基线 | tile-ai/tilelang `main@9c94f776`（文中行数与架构门控结论均为该基线实测） |
| 设计文档 | 蓝图（含完整推导）：https://claude.ai/code/artifact/19a3eeb9-b57f-435e-a14c-5552d922affd |

---

## 0. 一句话定义

Mini-TileLang 是一个**约 1 万行**的 tile-level GPU kernel DSL 与编译器：15 个语言原语、8 个编译 pass、约 1.5k 行 CUDA 指令模板、单一执行链（NVRTC → cubin → cuda-python），**一条指令路径覆盖三个部署目标**（sm_89 Ada / sm_90 Hopper·H20 / sm_120 Blackwell·RTX Pro 6000），最终交付物是**端到端 serving 一个 Qwen2.5-1.5B 级别的 GQA decoder 模型**。

设计原则（继承自 TileLang，是全部取舍的依据）：

> **编译器只做调度决策（layout / 流水 / 线程绑定），指令级优化外包给薄模板库和 nvcc。**

多目标支持的成本几乎为零，因为三块卡共享同一个 **sm_80 指令子集**（`mma.sync.m16n8k16` + `cp.async` + `ldmatrix` + warp shuffle）。差异被隔离在一张架构能力表和三份调优 config 表里，编译器主体（IR、8 个 pass、模板库）**逐字节相同**。详见 §2.2。

---

## 1. 目标与非目标

### 1.1 目标（normative）

- **G1 性能**：分架构设定，因为三块卡的对手不同（详见 §2.2 的推导）——

  | 指标 | sm_89 (Ada) | sm_90 (H20) | sm_120 (RTX Pro 6000) |
  |---|---|---|---|
  | bf16 GEMM 4096³ vs cuBLAS | ≥ **90%** | ≥ **75%**（v0.1）→ ≥ 90%（M4 加 wgmma） | ≥ **90%** |
  | FA-2 prefill（causal, GQA）vs flash-attn 2 | ≥ **85%** | ≥ **75%**（同上） | ≥ **85%** |
  | GQA decode（split-KV）vs FlashInfer | ≥ **80%** | ≥ **80%** | ≥ **80%** |

  H20 的 GEMM/prefill 门槛在 v0.1 主动放低：cuBLAS 在 Hopper 上走 wgmma，而 v0.1 的 mma.sync 路径拿不到 wgmma 的操作数直取 SMEM 优势。**decode 门槛不放低**——decode 是带宽瓶颈，与用哪条 MMA 指令基本无关，而 H20 的 4 TB/s 带宽正是它作为推理卡的价值所在。sm_120 无需放低，因为该架构本身就没有 wgmma（§2.2）。
- **G2 Serving**：单卡 bf16 跑通 Qwen2.5-1.5B-Instruct（或同构 Llama-3.2-1B/3B）：
  - greedy 解码输出与 HF transformers 对齐（见 §9.4 数值标准）；
  - 端到端 tokens/s 显著高于 HF eager，达 vLLM 的 60–80%。
- **G3 体量**：编译器 + 模板 + JIT 总量 ≤ 1.2 万行（不含 kernels/serving/tests）。
- **G4 兼容性**：TileLang 官方示例中的参考 kernel（§9.1 表内各项）经**机械修改**（改 import、eager 风格改 lazy 风格）后可在 mini 上编译运行。这提供了免费的测试语料与正确性基准。

### 1.2 非目标（normative，「不做清单」）

新需求默认先进此清单，评审后才可移出：

- 后端/架构：ROCm、Metal、CPU/LLVM、WebGPU；sm_70/75/80/100；CuTe DSL 执行链。（**支持** sm_89/90/120，见 §2.2；sm_80/A100 属「应当能跑但不作验收」——它是 sm_89 的同代，无额外工作量。）
- Hopper+ 机制：warp specialization、TMA/mbarrier/cluster、TMEM/tcgen05、PDL、L2 persistent 注解。**v0.1 一律不用**，即便目标卡具备该能力——这是「一条指令路径」原则的直接后果。TMA 与 wgmma 的引入次序见 §2.3。
- 语言面：eager 模式、scan/cumsum、sparse GEMM、im2col/conv、atomic 全集（仅保留可选 `atomic_add`）、reducer v2 体系、`T.Persistent`、多维线程绑定。
- 基础设施：TVM/tirx、z3、符号 shape IR、autotuner 框架与 carver、多 adapter、LSP/可视化工具链。
- 模型侧：训练与 backward、MoE、投机解码、多卡并行、paged KV（M4 可选）、continuous batching（扩展项）。

---

## 2. 系统架构

### 2.1 分层与代码预算

```
┌─────────────────────────────────────────────────────────────────┐
│ 声明层  Python DSL（15 原语）                                     │
│   用户显式管理 global → shared → fragment，声明数据流              │
├─────────────────────────────────────────────────────────────────┤
│ 决策层  编译器（纯 Python，8 pass）                                │
│   parse → simplify → infer_layout → pipeline → lower_tile_ops    │
│   → bind_threads/vectorize → plan_memory/sync → codegen           │
├─────────────────────────────────────────────────────────────────┤
│ 执行层  CUDA C++ 源码 + 指令模板（~1.5k 行 .cuh）+ NVRTC + 驱动API │
│   mma.sync / cp.async / ldmatrix 的 PTX 薄包装；寄存器分配交给编译器 │
└─────────────────────────────────────────────────────────────────┘
```

模块与代码预算：

| 模块 | 路径 | 预算（行） |
|---|---|---:|
| DSL + parser | `mtl/lang.py`, `mtl/parser.py` | ~1,000 |
| IR | `mtl/ir.py` | ~400 |
| Pass 1 simplify | `mtl/passes/simplify.py` | ~400 |
| Pass 2 layout | `mtl/passes/layout.py` | ~700 |
| Pass 3 pipeline | `mtl/passes/pipeline.py` | ~600 |
| Pass 4 lower_tile_ops | `mtl/passes/lower_ops.py` | ~1,200 |
| Pass 5 bind+vectorize | `mtl/passes/bind.py` | ~500 |
| Pass 6 memory+sync | `mtl/passes/memory.py` | ~500 |
| Pass 7 codegen | `mtl/codegen.py` | ~800 |
| JIT/runtime/tune | `mtl/jit.py` | ~600 |
| 指令模板 | `mtl/templates/*.cuh` | ~1,500 |
| 架构能力表 + config 表 | `mtl/arch.py` | ~200 |
| **合计** | | **~8,400**（余量至 G3 上限） |

### 2.2 架构支持矩阵（normative）

三个部署目标：

| 目标 | CC | 代表卡 | 显存 / 带宽（标称量级） | 定位 |
|---|---|---|---|---|
| **sm_89** | 8.9 | RTX 4090 / RTX 6000 Ada | 24–48 GB GDDR6X, ~1.0 TB/s | 开发与 CI 主力 |
| **sm_90** | 9.0 | **H20** | 96 GB HBM3, ~4.0 TB/s | 数据中心 serving 主力 |
| **sm_120** | 12.0 | **RTX Pro 6000 Blackwell**（GB202） | 96 GB GDDR7, ~1.8 TB/s | 工作站 serving |

**共同指令子集（v0.1 唯一使用的路径）**——全部为 sm_80 引入、在 sm_90/sm_120 上原生可用：

| 指令 | 起始 CC | sm_89 | sm_90 | sm_120 |
|---|---|---|---|---|
| `mma.sync.aligned.m16n8k16`（bf16/fp16 → fp32） | 8.0 | ✓ | ✓ | ✓ |
| `cp.async.ca/cg.shared.global` + commit/wait_group | 8.0 | ✓ | ✓ | ✓ |
| `ldmatrix.sync.aligned.m8n8.x1/x2/x4`（含 `.trans`） | 7.5 | ✓ | ✓ | ✓ |
| warp shuffle / `__syncthreads` | — | ✓ | ✓ | ✓ |

**各架构独占能力（v0.1 一律不用，列此以明确取舍边界）**：

| 能力 | sm_89 | sm_90 (H20) | sm_120 (RTX Pro 6000) | 备注 |
|---|---|---|---|---|
| `wgmma`（warpgroup MMA） | ✗ | ✓ | **✗** | 基线 `AllowWgmma` 要求 `TargetIsHopper`（major==9 && minor==0），**sm_120 被排除** |
| TMA（`cp.async.bulk.tensor`）/ mbarrier | ✗ | ✓ | ✓ | 基线 `have_tma`/`have_mbarrier` 门控为 `major >= 9`，含 sm_120 |
| warp specialization | ✗ | ✓ | 部分 | 依赖 TMA+mbarrier；基线的 WS pass 门控在 `have_tma` |
| tcgen05 / TMEM / 2SM | ✗ | ✗ | ✗ | 仅 sm_100（数据中心 Blackwell），三块目标卡均无 |
| 块缩放 MMA（MXFP4/NVFP4） | ✗ | ✗ | ✓ | 基线 `kCudaMMABlockScaled` 要求 `TargetIsSM120`；M4 量化的机会点 |

> **关键结论（决定了本次多目标扩展几乎免费）**：在 RTX Pro 6000（sm_120）上，TileLang 自己跑 bf16 GEMM 时 `SelectInst` 级联的落点就是 `kCudaMMA`——因为 wgmma 被 Hopper 门控排除、tcgen05 被 sm_100 门控排除。**mini 在 sm_120 上与 TileLang 走的是同一条指令路径，不存在结构性性能差距。** sm_89 同理。唯一存在天花板差距的是 H20，且差距仅限于 compute-bound 的 GEMM/prefill。

**架构差异的隔离面**——只有以下三处依赖架构，其余代码架构无关：

1. **编译 arch 标志**（`mtl/jit.py`）：`sm_89` / `sm_90` / `sm_120`。v0.1 使用**不带 `a` 后缀**的形式：`a` 后缀（`sm_90a`/`sm_120a`）用于启用 arch-accelerated 指令（wgmma、tcgen05），v0.1 一条都不用，而不带后缀可保留 PTX 前向兼容。M4 引入 wgmma 时 sm_90 才切到 `sm_90a`。（基线 `get_target_arch` 对 major≥9 无条件加 `a`，因为它要用这些指令。）
2. **shared memory 预算**：sm_89/sm_120 每 block 上限约 100 KB，sm_90 约 227 KB。**不硬编码**——运行时经驱动 API 查询 `MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`，用于过滤非法 config（H20 的大 smem 允许更大 tile 或更深 `num_stages`）。
3. **调优 config 表**：每 kernel × 每架构一张表（§7）。tile 尺寸、`num_stages`、`threads`、swizzle panel 因 smem 容量、SM 数、L2 容量、带宽/算力比而异。

### 2.3 H20 的特殊性与 M4 优先级

H20 的算力/带宽比约为 **35–40 FLOP/byte**（bf16 密集算力与 HBM3 带宽之比），而 H100 约为 **~295 FLOP/byte**——相差近一个数量级。这个数字有两个直接后果：

- **利好**：H20 上达到算力屋顶所需的算术强度极低，decode（本就带宽瓶颈）与中小 batch prefill 基本不受 MMA 指令选择影响。这是 decode 门槛不放低的依据。
- **约束**：大 shape 的 compute-bound GEMM 仍会暴露 mma.sync 与 wgmma 的差距（后者操作数直取 SMEM、省寄存器带宽与发射槽）。v0.1 预期落在 cuBLAS 的 75–85%，**须实测确认**，不作先验承诺。

因此 M4 的架构工作按此顺序（收益面从宽到窄）：

1. **TMA（`cp.async.bulk.tensor`）**——同时惠及 sm_90 与 sm_120，两块 serving 主力卡都受益，且省下 cp.async 的地址计算与寄存器占用。**优先级最高**。
2. **wgmma**——仅 H20 受益，但正是 H20 唯一有差距的地方；依赖 TMA 与 mbarrier 先行。
3. **warp specialization**——收益最不确定（基线自己的 decode 示例还在关闭它），最后考虑。
4. **sm_120 块缩放 MMA（MXFP4/NVFP4）**——量化路线，与上述正交。

---

## 3. 语言规范（DSL）

### 3.1 程序形态

仅支持 **lazy** 一种形态：被装饰函数返回 kernel 定义，调用点显式传入 torch tensor。

```python
import mini_tilelang as mtl
import mini_tilelang.lang as T

@mtl.jit(out_idx=[2])                      # out_idx: 由 runtime 预分配的输出参数下标
def matmul(M, N, K, block_M=128, block_N=128, block_K=32,
           num_stages=3, threads=128, dtype="bf16"):
    @T.prim_func
    def main(A: T.Tensor((M, K), dtype),
             B: T.Tensor((K, N), dtype),
             C: T.Tensor((M, N), dtype)):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bx, by):
            A_s = T.alloc_shared((block_M, block_K), dtype)
            B_s = T.alloc_shared((block_K, block_N), dtype)
            C_f = T.alloc_fragment((block_M, block_N), "float32")
            T.clear(C_f)
            for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(A[by * block_M, k * block_K], A_s)
                T.copy(B[k * block_K, bx * block_N], B_s)
                T.gemm(A_s, B_s, C_f)
            T.copy(C_f, C[by * block_M, bx * block_N])
    return main

kernel = matmul(4096, 4096, 4096)          # 编译（含首次 config 调优）
C = kernel(A, B)                           # torch tensor 进出
```

### 3.2 原语清单（15 个，normative）

**结构（2）**

| 原语 | 语义与约束 |
|---|---|
| `T.Kernel(gx[, gy[, gz]], threads=N) as (bx[, by[, bz]])` | 1–3 维 grid 启动域。`threads` 必须是 32 的倍数且为编译期常量。grid 表达式可含运行时标量（§3.4）。 |
| 一个 `prim_func` 内多个顺序 `T.Kernel` 块 | 依序生成多个 `__global__` kernel、按序 launch（同 stream，天然串行）。split-KV「partial + combine」惯用法必需。 |

**内存（3）**

| 原语 | 语义与约束 |
|---|---|
| `T.alloc_shared(shape, dtype)` | shared memory tile。shape 为编译期常量。布局（swizzle/padding）由 Pass 2 决定，用户不可见。 |
| `T.alloc_fragment(shape, dtype)` | 寄存器 tile，线程间分布由 Pass 2 决定。支持 2D 累加器与 1D 行统计量两种典型形态。 |
| `T.copy(src, dst)` | 层级间批量搬运。合法方向：G→S、S→F、F→S、F→G、S→G、F→F、G→F。源/目标可为 buffer 起点索引（区域尺寸取 dst 的 shape）或切片（如 `acc[:n, :]`）。越界读按 0 填充、越界写丢弃（Pass 4 生成谓词）。 |

**控制（4）**

| 原语 | 语义与约束 |
|---|---|
| `T.Pipelined(n, num_stages=k)` | 软件流水主循环。约束（v0.1）：循环体形如「若干 `T.copy`（G→S）在前、计算在后」；k ∈ [1, 4]。违反约束报编译错误而非静默降级。 |
| `T.Parallel(e0[, e1[, e2]])` | 线程映射的逐元素循环嵌套。体内仅允许逐元素读写与标量运算；不可嵌套 tile op。 |
| `T.serial(n)` | 顺序循环。 |
| 编译期 Python `if` / 运行时 `T.if_then_else(c, a, b)` | 前者在 trace/parse 期消解（causal 开关、变体选择）；后者生成设备端 select。 |

**计算（4）**

| 原语 | 语义与约束 |
|---|---|
| `T.gemm(A, B, C, transpose_A=False, transpose_B=False, policy=T.GemmWarpPolicy.Square)` | C += A·B。A/B ∈ shared 或 fragment，C ∈ fragment（fp32）。tile 尺寸须满足 mma m16n8k16 的整除约束（M%16==0, N%8==0, K%16==0）。policy ∈ {Square, FullRow, FullCol}，v0.1 实现 Square 与 FullRow。 |
| `T.fill(buf, v)` / `T.clear(buf)` | 初始化。`T.infinity(dtype)` / `-T.infinity(dtype)` 可作 v。 |
| `T.reduce_max(src, dst, dim, clear=True)` / `T.reduce_sum(src, dst, dim, clear=True)` | fragment 内沿 dim 归约到 1D fragment。跨线程部分由 warp shuffle 完成（Pass 4）。`clear=False` 表示与 dst 现值继续归约（online softmax 必需）。 |
| 标量族 | `exp2, log2, rsqrt, max, min, abs, cast, ceildiv, infinity`。作为表达式内建。数值路径约定：softmax 用 exp2/log2（乘 `log2(e)` 预缩放），与 TileLang/flash-attn 一致。 |

### 3.3 逃生舱（3 个，可选件，不计入 15）

| 原语 | 用途 | 交付期 |
|---|---|---|
| `T.annotate_layout({buf: layout})` | layout 推断失误时手工指定。layout 用 `mtl.layout.Swizzle(mode)` / `mtl.layout.Padded(pad)` 表达。 | M1 |
| `T.import_source(src)` + `T.call_extern(ret_dtype, fn, *args)` | 注入手写 CUDA（W4A16 的 LOP3 反量化等）。 | M4 |
| `T.use_swizzle(panel_size)` | threadblock 光栅化重映射（L2 命中）。实现约 50 行。 | M1 |

### 3.4 类型与动态维度

- dtype：`float16`、`bfloat16`、`float32`（累加）、`int32`（索引/标量）、`uint8`（mask）。其余不支持。
- **动态维度规则（本设计的关键简化）**：`prim_func` 参数可声明 `T.int32` 运行时标量（如 `seq_len`）。运行时标量**只允许**出现在：
  1. grid 表达式（host 侧求值）；
  2. 循环上界；
  3. 边界谓词 / `T.if_then_else` 条件 / 索引算术。
  
  **不允许**出现在 alloc shape 与 tile 参数中——因此 layout / 流水 / 绑定决策全部只依赖编译期常量，这是不需要符号推理引擎的前提。
- Tensor 参数的 shape 项可为 Python int（编译期特化）或已声明的运行时标量。

---

## 4. IR 规范

单文件 `mtl/ir.py`，Python dataclass，节点总数 ~15：

```
# 表达式（Expr）
Var(name, dtype)                     # 循环变量 / 线程索引 / 运行时标量参数
Const(value, dtype)
BinOp(op, a, b)                      # + - * // % min max 比较 逻辑
Cast(dtype, x)
Load(buffer, indices)
Call(name, args, dtype)              # 内建标量函数与设备 intrinsic
Select(cond, a, b)

# 语句（Stmt）
For(var, extent, kind, body)         # kind: serial|parallel|pipelined|unroll|vectorized|thread
Store(buffer, indices, value)
Alloc(buffer, body)                  # 作用域化分配
SeqStmt(stmts)
IfThenElse(cond, then_, else_)
Evaluate(TileOp)                     # copy|gemm|fill|reduce —— 不透明，Pass 4 前不展开
KernelLaunch(grid, threads, body)

# 实体
Buffer(name, shape, dtype, scope, layout=None, strides=None)
    # scope: global|shared|fragment|local
    # layout 由 Pass 2 填充：Swizzle(mode∈{128B,64B,32B}) | Padded(pad) | Fragment(thread_map)
```

不变量：

- I1：tile op 在 Pass 4 之前保持 `Evaluate(TileOp)` 不透明节点——「编译器不理解计算语义，只调度它」在 IR 层的对应。
- I2：`shared`/`fragment` buffer 的 shape 恒为 `Const`。
- I3：Pass 5 之后不再存在 `parallel`/`pipelined` kind 的 For；Pass 6 之后每个 shared buffer 有确定的字节偏移。

---

## 5. 编译管线规范（8 pass）

每个 pass 的对标文件指向 tilelang 基线，作为算法参考与行为对照。

| # | Pass | 输入→输出 | 要点 | 对标（实测行数） |
|---|---|---|---|---|
| 0 | parse | Python AST → IR | `ast` 模块直接翻译；tile 常量绑定；编译期 `if` 消解 | `tilelang/language/parser`（990）+ `ast/ir.py`（2,227） |
| 1 | simplify | IR → IR | 常量折叠、仿射化简、if 下推；作为公共工具反复调用 | `src/transform/simplify.cc` + `if_stmt_binding.cc` |
| 2 | infer_layout | IR → IR（layout 已填充） | **单向传播，无全局搜索**：gemm 操作数定 fragment 布局（m16n8k16 atom × warp 平铺）与 shared swizzle 需求；copy/Parallel 遵从。swizzle 决策树：128B→64B→32B→Padded（按最内维连续字节数整除关系选档） | `src/layout/gemm_layouts.cc`（1,029）；引擎 `layout_inference/`（2,630）被规则替代 |
| 3 | pipeline | IR → IR | `Pipelined(k)` → shared buffer k 版本环形化 + prologue/steady/epilogue 展开 + `cp.async.commit_group`/`wait_group` 插桩位点标注 | `inject_pipeline.cc`（4,057）+ `pipeline_planning.cc`（1,374）简化为固定形态 |
| 4 | lower_tile_ops | TileOp → 具体 IR | copy 四选一：`cp.async`（G→S、16B 对齐、连续）/ `ldmatrix`（S→F 供 mma）/ 向量化 SIMT / 标量 SIMT（带谓词）。gemm → warp 平铺循环 + `tl::mma_*` Call。reduce → 线程内累加 + shuffle 蝶形 Call。fill → SIMT store | `lower_tile_op.cc`（1,531）、`src/cuda/op/copy*.cc`（3,780）、`gemm_mma.py` |
| 5 | bind+vectorize | IR → IR | Parallel flatten → 按 threads 切分（尾数谓词）→ 最内层连续 128-bit 合并 | `loop_vectorize.cc` + `vectorize_loop.cc`（2,467） |
| 6 | memory+sync | IR → IR | shared 线性排布 + 生命周期不重叠复用（区间合并）；「写读转换 + 流水 stage 边界」插 `__syncthreads`，保守起步。**排布总量超过目标架构 smem 上限时报错**（上限按 §2.2 运行时查询，sm_90 ≫ sm_89/sm_120） | `merge_shared_memory_allocations.cc`（1,687）+ `thread_storage_sync.cc`（2,018） |
| 7 | codegen | IR → CUDA 源码 | `extern "C" __global__`、`__launch_bounds__`、dynamic smem、按需 `#include` 模板头（need_* 旗标法）。**输出源码与架构无关**，架构差异只体现在编译标志 | `codegen_cuda.cc`（6,220，单指令路径单 dtype 族后大幅缩水） |

错误策略：pass 遇到超出 v0.1 支持形态的输入必须**报错并指出违反的约束**（引用本 SPEC 条目），禁止静默降级或静默忽略。

---

## 6. 指令模板库规范（`mtl/templates/`，零外部依赖）

| Header | 预算 | 必须提供的符号（签名从简，实现期可调） |
|---|---:|---|
| `common.cuh` | ~300 | dtype 别名、`pack_half2/bf162`、`tl::exp2/log2/rsqrt` 标量包装、swizzle 地址辅助 |
| `mma.cuh` | ~200 | `tl::mma_m16n8k16_f32f16f16f32(float* c, const uint32_t* a, const uint32_t* b)`；bf16 同型变体。inline PTX，参考 CuTe atom 封装形式自写 |
| `copy.cuh` | ~150 | `tl::cp_async<Bytes∈{4,8,16}>(smem, gmem)` 与谓词版；`tl::cp_async_commit()`；`tl::cp_async_wait<N>()` |
| `ldsm.cuh` | ~120 | `tl::ldmatrix_x1/x2/x4(dst, smem_addr)` 与 `_trans` 变体 |
| `reduce.cuh` | ~100 | `tl::warp_allreduce<Op∈{Sum,Max}, Width>(x)` shuffle 蝶形 |

约束：

- 仅允许 `#include <cuda_fp16.h> / <cuda_bf16.h> / <cstdint>`。**禁止** include CUTLASS/CuTe——用到的 mma atom 以自写 PTX 形式内置。
- **模板库必须架构无关**：不得出现 `#if __CUDA_ARCH__` 分支或任何 arch 专属指令。全部符号在 sm_89/sm_90/sm_120 上以相同 PTX 编译。这是「一条指令路径」原则在模板层的可检查形式——CI 用三个 arch 标志各编一遍即可验证（§10）。M4 引入 TMA/wgmma 时，新增独立 header（`tma.cuh` / `wgmma.cuh`）并由 codegen 按目标架构择一 include，仍不在既有 header 内加分支。

---

## 7. JIT 与 Runtime 规范

- 编译：NVRTC（首选，仅需驱动；`--std=c++17 -default-device`），nvcc 作 fallback 与 CI 交叉验证。
- **架构标志**：由当前设备的 compute capability 决定 `-arch=sm_89 | sm_90 | sm_120`（v0.1 不带 `a` 后缀，理由见 §2.2）。未识别的 CC 拒绝编译并明确报错，不静默回退到近似架构。
- **架构能力查询**（`mtl/arch.py`）：启动时经驱动 API 读取 CC、SM 数、`MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`、L2 容量，构成 `ArchInfo`。供 Pass 6 校验 smem 预算、供调优过滤非法 config。硬件参数一律查询，不硬编码。
- 加载/调用：`cuda-python` 驱动 API（`cuModuleLoadData` / `cuLaunchKernel`）。参数 ABI：`void*` 指针（`tensor.data_ptr()`）+ `int32` 标量，按 `prim_func` 参数序打包。stream 取 `torch.cuda.current_stream()`。
- 输入校验：dtype/contiguous/device 不符时**显式报错**（不隐式转换）。
- 输出：`out_idx` 指定的参数由 runtime `torch.empty` 预分配（shape 由编译期常量与运行时标量求值）。
- 缓存：内存 dict + 磁盘（`~/.cache/mini-tilelang/`），键 = `(kernel名, config元组, dtype, arch, 模板库版本hash)`。arch 已在键内，三块卡的产物天然隔离。
- 调优协议：`@mtl.jit(configs=...)` 携带手写 config 表，**按架构分表**：
  ```python
  configs = {
      "sm_89":  [...],   # smem ≤ ~100KB：典型 num_stages 2–3
      "sm_90":  [...],   # smem ≤ ~227KB：可放更大 tile / num_stages 4
      "sm_120": [...],   # smem ≤ ~100KB：结构同 sm_89，SM 数与 L2 不同需单独实测
  }
  ```
  首调用取当前 arch 对应的表，逐个编译实测（可并行编译），取最优并落盘。缺失当前 arch 的表时回退到函数默认参数并告警。**禁止**跨架构复用调优结果。

---

## 8. 与 TileLang 的源码对应（移植地图）

| Mini 组件 | 移植/参考自（基线 `9c94f776`） | 方式 |
|---|---|---|
| swizzle 决策树 | `src/layout/gemm_layouts.cc:823` `MakeGemmABLayout` 级联 | 规则移植（约 20 行决策逻辑） |
| fragment 布局 | 同文件 `MakeGemmFragmentA/B/C`（8×4 / 8×8 atom 的 Repeat 组合） | 规则移植 |
| mma warp 平铺 | `tilelang/cuda/op/gemm/gemm_mma.py` + `mma_macro_generator.py`（1,238） | 算法参考，重写 |
| cp.async/ldsm 包装 | `src/tl_templates/cuda/copy.h`（284）、`ldsm.h`（195） | 精简移植 |
| copy 指令选择 | `src/cuda/op/copy_analysis.cc` 12 选 1 级联 | 裁剪为 4 选 1 |
| 流水变换 | `src/transform/inject_pipeline.cc` | 固定形态重写 |
| JIT 形态 | `tilelang/jit/adapter/nvrtc/`（注释明确「仅需驱动」）与 cython adapter 的 data_ptr 直传 | 思路移植，纯 Python |
| **架构门控事实**（§2.2 的依据） | `src/cuda/op/gemm.cc:90` `AllowWgmma`（要求 `TargetIsHopper`，故排除 sm_120）、`:80` `AllowTcgen5Mma`（要求 `TargetIsSm100`）、`:337` `SelectInst` 级联落点、`tilelang/contrib/nvcc.py` 的 `have_tma`/`have_mbarrier`（`major >= 9`）与 `get_target_arch`（`major >= 9` 加 `a` 后缀） | 已逐条核实，非推测 |
| 测试语料 | `examples/gemm`、`examples/flash_attention`、`examples/flash_decoding`、`examples/norm`、`examples/elementwise`、`examples/fusedmoe` | 机械修改后作为 §9 kernel 的参考实现与对拍基准 |

---

## 9. Serving 交付规范

### 9.1 Kernel 清单（7 个）

| # | Kernel | 签名要点 | 参考（基线示例，kernel 体行数） | 预估行数 |
|---|---|---|---|---:|
| K1 | `gemm(M,N,K, bias=None, act=None)` | bf16 in / fp32 acc / bf16 out；epilogue 支持 bias（Qwen QKV 需要）与 silu-mul | `examples/gemm/example_gemm.py`（21） | ~60 |
| K2 | `fa2_prefill(B,S,Hq,Hkv,D, causal=True)` | GQA = 头轴 `by // (Hq//Hkv)` 索引；online softmax（exp2 路径） | `examples/flash_attention/example_gqa_fwd_bshd.py`（63） | ~80 |
| K3 | `gqa_decode(B,S_max,Hq,Hkv,D, num_split)` | 双 `T.Kernel` 块：split-KV partial + LSE combine；`cache_seqlens` 运行时标量 | `examples/flash_decoding/example_gqa_decode.py`（124） | ~140 |
| K4 | `rmsnorm(hidden, weight, eps, residual=None)` | bf16、带 weight、可选 fused residual（基线示例是 fp32 无 weight 玩具版，**需增强**） | `examples/norm/rms_norm.py`（23） | ~40 |
| K5 | `rope_and_append(q, k, v, cos, sin, kv_cache, pos)` | half-rotate 形式；与 KV cache 写入合并（基线**无 RoPE kernel，需自写**） | 无 | ~50 |
| K6 | `silu_mul(gate, up)` | 若不并入 K1 epilogue；sigmoid 由 exp2 构造 | `examples/fusedmoe` 惯用法 | ~25 |
| K7 | `add_residual(x, r)` | 若不并入 K4 | `examples/elementwise`（21） | ~15 |

torch 负责：embedding 查表、最终 softmax、采样（greedy/top-p）。

### 9.2 KV cache

预分配连续布局 `[B, S_max, H_kv, D]`（K、V 各一），`cache_seqlens: int32[B]` 记录有效长度。paged（block_table gather，参考 `examples/deepseek_mla/example_mla_decode_paged.py`）列为 M4 扩展。

### 9.3 集成两阶段

- **阶段 A（kernel 注入）**：HF transformers 加载 Qwen2.5-1.5B，monkey-patch Attention/MLP/RMSNorm 的 forward → 逐 kernel 数值对拍与性能验证。
- **阶段 B（minimal engine，~1k 行）**：safetensors 加载、HF tokenizer、预分配 KV、prefill→decode 循环、static batch、greedy/top-p。

### 9.4 数值验收

- 逐 kernel：与 torch fp32 参考比较，bf16 门槛 `max_abs_err` 与 `cos_sim` 按算子设定（GEMM cos_sim ≥ 0.999；attention/softmax 类 ≥ 0.999；norm ≥ 0.9999）。全程 fp32 累加。
- 端到端：greedy 前 100 token 与 HF bf16 一致；如出现分歧，须能定位到 logits 差异并解释（bf16 归约顺序属可接受原因，kernel bug 不属于）。

---

## 10. 里程碑与验收门（1 人全职粗估）

| 阶段 | 周期 | 交付 | 验收门（不过不进下一阶段） |
|---|---|---|---|
| **M0 直通闭环** | 1–2 周 | 模板库 + codegen + JIT + `arch.py`；layout/流水**硬编码**的手构 IR GEMM | 主力卡 GEMM ≥ 80% cuBLAS；**三个 arch 标志各编译通过**（模板架构无关性的首次验证） |
| **M1 编译器成型** | 2–3 周 | 15 原语 + 8 pass 全通；按架构分表调优；`use_swizzle` | 主力卡 DSL 版 GEMM ≥ 90% cuBLAS；G4 的 GEMM 示例通过；**三卡数值一致** |
| **M2 Attention** | 2–3 周 | reduce/online-softmax 路径；K2 + K3 | 主力卡 prefill ≥ 85% flash-attn；decode 正确 + ≥ 80% FlashInfer；**三卡数值一致** |
| **M3 端到端** | 1–2 周 | K4–K7 + 阶段 A + 阶段 B；三卡 config 表定稿 | §9.4 全过；**三卡各出一份 tokens/s 报告**，且 §1.1 G1 分架构门槛全部达成 |
| **M4 可选** | — | 按 §2.3 次序：TMA（sm_90+sm_120）→ wgmma（sm_90）→ WS；正交项：W4A16、sm_120 块缩放 MMA、paged KV、persistent | 按需；wgmma 的验收是把 H20 的 GEMM/prefill 门槛从 75% 提到 90%/85% |

排序依据：执行层是性能天花板所在。M0 用硬编码 IR 先验证天花板，之后编译器的每一步都在逼近一个已知可达的数字，避免「编译器写完才发现模板不行」的返工。

**多架构工作方式**：日常开发只在一块「主力卡」上进行（CI 可得者为准，见 §13.3）。三卡验证在里程碑门做，而非每次提交——因为架构差异只在 §2.2 的三处隔离面，日常改动不会引入分歧。**唯一必须每次提交都跑的多架构检查是编译**（三个 arch 标志各编一遍，纯 CPU 侧，秒级），它守住的正是模板架构无关性这条最容易被无意破坏的不变量。

---

## 11. 风险登记

| 风险 | 对策 |
|---|---|
| layout 推断出错/覆盖不全 | `T.annotate_layout` 逃生舱；实证上目标 kernel 集在 TileLang 中零手动标注 |
| simplify 太弱、索引冗余 | 动态维度三处限定从源头压缩符号项；nvcc -O3 兜底；ncu 剖析驱动补规则 |
| cp.async 流水竞态/死锁 | 保守 sync 起步；`compute-sanitizer --tool racecheck` 进 CI |
| bf16 数值不齐 | 全程 fp32 累加；逐 kernel 对拍进测试 |
| **多架构分歧**：模板被无意引入 arch 分支，或三卡数值/性能不一致 | §6 的架构无关性约束 + 每次提交跑三 arch 编译检查（秒级、纯 CPU 侧）；里程碑门做三卡数值一致性验证 |
| **H20 上 wgmma 差距超预期**（实测远低于 75%） | 门槛本就标注「须实测确认」；若失守则触发 §13.4 的提前决策，把 TMA+wgmma 从 M4 提到 M2.5 |
| 范围蔓延（最大风险） | §1.2 不做清单是规范条文；spec 变更须走评审 |

---

## 12. 仓库布局（目标形态）

```
mini-tilelang/
  SPEC.md                  # 本文件
  mtl/
    __init__.py            # @mtl.jit
    lang.py                # T.* 原语表面
    parser.py              # Python AST → IR
    ir.py
    passes/
      simplify.py  layout.py  pipeline.py  lower_ops.py  bind.py  memory.py
    codegen.py
    jit.py                 # NVRTC + loader + cache + config 调优
    arch.py                # ArchInfo 查询 + 架构能力表（§2.2）
    templates/
      common.cuh  mma.cuh  copy.cuh  ldsm.cuh  reduce.cuh
  kernels/                 # K1–K7
    gemm.py  flash_attn.py  decode.py  rmsnorm.py  rope.py  elementwise.py
  serving/
    inject_hf.py           # 阶段 A
    engine.py              # 阶段 B
  tests/                   # 逐 kernel 对拍 + G4 兼容语料
  bench/                   # cuBLAS / flash-attn / FlashInfer 基准脚本
```

---

## 13. 未决问题（评审时定）

1. `T.gemm` 的 `policy` 默认值：Square 还是 FullRow（FA2 示例用 FullRow）？→ 倾向默认 Square、attention kernel 显式传 FullRow，与基线示例一致。
2. K1 的 silu-mul 做进 epilogue 还是独立 K6？→ M3 先独立（简单正确优先），epilogue 融合列为 M4 优化。
3. **主力开发卡选哪块**（§10）？→ 建议 sm_89（4090，最易得且与 sm_120 的 smem 预算同档），H20 与 RTX Pro 6000 在里程碑门验证。若 H20 是最终 serving 目标且可长期占用，则以 H20 为主力更省一轮调优。**待确认三块卡的实际可得性与占用时段。**
4. **H20 的 v0.1 GEMM 门槛 75% 是否可接受**，还是把 wgmma 从 M4 提前到 M2.5？→ 取决于 H20 上 serving 的实际 prefill/decode 配比：decode 主导则 75% 无关紧要，长 prompt prefill 主导则值得提前。**建议 M3 拿到真实 workload 剖析后再定，不预先决策。**
5. sm_120 的块缩放 MMA（MXFP4/NVFP4）是否纳入量化路线？→ 它是 RTX Pro 6000 独有的能力，但会引入架构分支，与「一条指令路径」冲突。若要做，须按 §6 约束走独立 header + codegen 择一 include。
