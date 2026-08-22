# Mini-TileLang 规格说明（SPEC）

| | |
|---|---|
| 版本 | v0.7（草案；变更见 §15） |
| 状态 | 待评审 → 冻结后作为 M0–M3 的验收依据 |
| 日期 | 2026-08-22 |
| 目标架构 | sm_89（Ada）· sm_90（Hopper / **H20**）· sm_120（Blackwell / **RTX Pro 6000**） |
| 勘察基线 | tile-ai/tilelang `main@9c94f776`（文中行数与架构门控结论均为该基线实测） |
| 设计文档 | [DESIGN.md](DESIGN.md)——本 SPEC 各项取舍的勘察证据与推导（样式化页面：https://claude.ai/code/artifact/19a3eeb9-b57f-435e-a14c-5552d922affd） |
| 交接文档 | [HANDOFF.md](HANDOFF.md)——当前进度、环境阻塞、下一步动作 |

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

| 目标 | CC | 代表卡 | SM 数 | 显存 / 带宽 | 定位 |
|---|---|---|---:|---|---|
| **sm_89** | 8.9 | RTX 4090 | 128 | 24 GB GDDR6X, ~1.0 TB/s | 兼容目标 + CI 副卡 |
| **sm_90** | 9.0 | **H20** | 78 | 96 GB HBM3, ~4.0 TB/s | 数据中心 serving 交付卡（仅里程碑门可用） |
| **sm_120** | 12.0 | **RTX 5090**（GB202） | 170 | 32 GB GDDR7, **1,792 GB/s** | **主力开发卡** |
| **sm_120** | 12.0 | **RTX Pro 6000 Blackwell**（同 GB202、同 CC） | 188 | 96 GB GDDR7 (ECC), **1,792 GB/s** | 工作站 serving 交付卡（里程碑门） |

**开发卡 / 交付卡分离（已决，v0.3）：日常开发用 RTX 5090，交付验收用 RTX Pro 6000 + H20。**

两块 sm_120 卡是同一颗 GB202 的不同切法，**compute capability 相同**，因此对编译器而言几乎无差别：指令集逐条相同、每 SM 的 shared memory 与寄存器上限相同、bank 结构相同——意味着 layout pass 的 swizzle 选档、pipeline pass 的 `num_stages` 合法性、Pass 6 的 smem 预算检查在两卡上给出**完全相同的答案**，整个编译器开发无差异。且**两卡带宽完全相同（1,792 GB/s）**，而 decode 是带宽瓶颈、也是 serving 热路径，故 decode 侧的调优结论可直接迁移。

选 5090 作主力的依据是**可用性优先**：一块可独占、随时可用的卡，其迭代频率价值远超 10.6% 的 SM 数差距。三处已知劣化及其处置：

| 劣化 | 影响 | 处置 |
|---|---|---|
| 显存 32 GB vs 96 GB | 对 M0–M3 **不 binding**（Qwen2.5-1.5B bf16 权重约 3 GB，最大 benchmark 8192³ GEMM 仅数百 MB）；仅限制未来 >14B 模型的实验 | 无需处置；扩到更大模型时改用 Pro 6000 |
| SM 数 170 vs 188 | grid 划分的 wave quantization 最优点不同，**调优表不可跨 SKU 复用** | §7 已规定调优选择按 `(arch, GPU 型号)` 落盘；M3 前在 Pro 6000 上重跑实测（10.4 前置条件），属重跑而非重新工程 |
| 无 ECC | 位翻转可能表现为一次无法复现的确定性门失败（M1-9/M2-7/M3-7） | 概率极低；确定性门连续失败且不可复现时，先在 Pro 6000（带 ECC）复验再排查代码 |

**其余角色**：**4090** 为 sm_89 兼容验证 + CI 副卡（M2 起参与）。**H20** 与 **Pro 6000** 均无日常开发权限，验证集中在里程碑门（§10），两者的窗口预约是 M3 的前置条件。

> 放弃的是 v0.2「开发卡 = 交付卡」那条理由。补偿它的是：两块 sm_120 卡同架构同带宽，日常开发仍发生在**交付架构**上，只是不在交付 SKU 上；SKU 差异被 §7 的按型号调优与 10.4 的交付前重跑覆盖。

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

- 仅允许 `#include <cuda_fp16.h> / <cuda_bf16.h>`。定宽整型**不得**经 `<cstdint>` 取得——NVRTC 不带 C++ 标准库头，实测三个 arch 一律 `catastrophic error: cannot open source file "cstdint"`；改在 `common.cuh` 内自定义别名（`typedef unsigned int uint32_t;` 等）。基线对此的处置是另备一份 `src/tl_templates/cuda/nvrtc_std.h` 垫片，mini 因用面极窄而选择直接自定义。**禁止** include CUTLASS/CuTe——用到的 mma atom 以自写 PTX 形式内置。
- **模板库必须架构无关**：不得出现 `#if __CUDA_ARCH__` 分支或任何 arch 专属指令。全部符号在 sm_89/sm_90/sm_120 上以相同 PTX 编译。这是「一条指令路径」原则在模板层的可检查形式——CI 用三个 arch 标志各编一遍即可验证（§10）。M4 引入 TMA/wgmma 时，新增独立 header（`tma.cuh` / `wgmma.cuh`）并由 codegen 按目标架构择一 include，仍不在既有 header 内加分支。

---

## 7. JIT 与 Runtime 规范

- 编译：NVRTC（首选；`--std=c++17 -default-device -I$CUDA_HOME/include`），nvcc 作 fallback 与 CI 交叉验证。NVRTC 免去调起 nvcc 子进程，但**并非「仅需驱动」**——`libnvrtc` 与 `cuda_bf16.h` 都来自 toolkit，缺 `-I$CUDA_HOME/include` 则 bf16 头找不到。
- **架构标志**：由当前设备的 compute capability 决定 `-arch=sm_89 | sm_90 | sm_120`（v0.1 不带 `a` 后缀，理由见 §2.2）。未识别的 CC 拒绝编译并明确报错，不静默回退到近似架构。
- **架构能力查询**（`mtl/arch.py`）：启动时经驱动 API 读取 CC、SM 数、`MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`、L2 容量，构成 `ArchInfo`。供 Pass 6 校验 smem 预算、供调优过滤非法 config。硬件参数一律查询，不硬编码。
- 加载/调用：`cuda-python` 驱动 API（`cuModuleLoadData` / `cuLaunchKernel`）。参数 ABI：`void*` 指针（`tensor.data_ptr()`）+ `int32` 标量，按 `prim_func` 参数序打包。stream 取 `torch.cuda.current_stream()`。
- 输入校验：dtype/contiguous/device 不符时**显式报错**（不隐式转换）。
- 输出：`out_idx` 指定的参数由 runtime `torch.empty` 预分配（shape 由编译期常量与运行时标量求值）。
- 缓存：内存 dict + 磁盘（`~/.cache/mini-tilelang/`），键 = `(kernel名, config元组, dtype, arch, 模板库版本hash)`。arch 已在键内，三块卡的产物天然隔离。**调优选择**（哪个 config 最优）另按 `(arch, GPU 型号)` 落盘——同 arch 不同 SKU（如 5090 与 RTX Pro 6000，SM 数与 L2 不同）不共享选择，只共享编译产物。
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

## 10. 里程碑与验收（normative）

### 10.0 验收框架（适用于所有里程碑）

每个里程碑是**一块独立可验收的交付物**：有自己的演示物、一键验收脚本、机器可读的验收报告。验收全项通过才进入下一阶段，无例外通道。

**判定规则**

- 每个里程碑的验收清单由若干**核对项**组成，每项有二值判定（pass/fail）与测量方法。**全项 pass = 里程碑通过**。
- 任何 fail 只有两条路：(a) 修复后重跑整个验收脚本（不允许只重跑失败项——修复可能破坏其他项）；(b) 书面修订本 SPEC 降低该门槛，修订须给出理由并记入 §15 变更记录。**不存在口头豁免与「先过去以后补」。**
- 验收报告（JSON + Markdown）由 `python -m mtl.accept --milestone MX` 一键生成，归档到仓库 `reports/` 目录（含日期、GPU 型号、driver/CUDA/torch/基线库版本、GPU 时钟快照）。报告入库是验收动作的一部分——没有报告 = 没有验收。

**性能测量协议（所有性能核对项统一）**

- CUDA events 计时；20 次 warmup 后取 100 次的中位数（报告同时记录 P50/P90）；mini 与基线在同一进程、同一 stream、同一输入张量上背靠背测量。
- 报告记录 `nvidia-smi` 时钟/温度快照与是否锁频；不强制锁频，但同一报告内 mini 与基线必须处于同一时钟条件（背靠背测量即保证）。
- **基线锁定**：torch（cuBLAS 入口 `torch.matmul`）、flash-attn、FlashInfer、vLLM 的版本在 M0 时 pin 进 `bench/requirements.lock`，全程不升级（升级 = SPEC 修订）。某基线官方不支持某卡时，以 torch SDPA（flash 后端）为替补基线并在报告中注明。

**数值判定协议（所有正确性核对项统一）**

- 参考实现一律 torch fp32；容差按 §9.4。GEMM 类另加：与 torch 同 dtype 结果 `assert_close(rtol=1e-2, atol=1e-2)`。
  - **实测警示（v0.6）**：这条容差在输出量级 ~1 时**低于 bf16 的表示步长**（|x|=1 处约 0.0039）。实测 bf16 1024³ GEMM：mini 对 fp32 真值的 max_abs 为 0.0156，而 `torch.matmul` 自己是 0.0268——**我们更接近真值**，两者相差超容差的只有 1,048,576 个元素里的 2 个。两个独立的 bf16 实现只是累加序不同，该判据不可能稳过。与 M3-2 属同一类问题：**判据紧过了 bf16 的噪声底**。是否放宽（例如 rtol/atol 改 2e-2，或改判「越界元素占比 < 1e-5」）留待评审，本 SPEC 未擅改阈值。
- **确定性**：同输入连跑 5 次，输出必须逐位相同（全部 kernel 无 atomics，此项理应免费成立；它抓的是未初始化内存与竞态）。
- **Sanitizer**：`compute-sanitizer --tool memcheck` 与 `--tool racecheck` 对验收集合的代表 kernel 全绿，作为独立核对项。

**多架构工作方式**

- 日常开发只在主力卡（RTX 5090，§2.2）上进行。**每次提交**必跑的多架构检查只有一项：三个 arch 标志（sm_89/90/120）各编译一遍（纯 CPU 侧，秒级），守住模板架构无关性。
- 里程碑门的跨卡要求逐级加码：M0–M1 主力卡 + 三 arch 编译；M2 加 4090（sm_89 实卡数值一致性）；M3 **四卡全查**——5090（开发基准）、Pro 6000 与 H20（两块交付卡，需重跑调优）、4090（兼容）。Pro 6000 与 H20 的窗口预约是 M3 的**前置条件**，未拿到卡则 M3 未通过。
- **性能门归属**：M0–M2 的性能核对项在主力卡（5090）上判定；§1.1 的 G1 分架构门槛在各自的交付卡上判定（sm_120 行以 **Pro 6000** 为准，M3 时测量）。

### 10.1 M0「直通闭环」——证明执行层天花板存在（1–2 周）

排序依据：执行层是性能天花板所在。M0 用硬编码 IR 先验证天花板，之后编译器的每一步都在逼近一个已知可达的数字，避免「编译器写完才发现模板不行」的返工。

- **交付物**：§14 环境搭建并固化（含 `bench/requirements.lock`）；`mtl/templates/*.cuh` 五件套、`mtl/ir.py`、`mtl/codegen.py`、`mtl/jit.py`、`mtl/arch.py`；一个 layout/流水/绑定全部**硬编码**的手构 IR GEMM。
- **演示物**：`python bench/m0_gemm.py` 打印 mini vs cuBLAS 的形状×性能表。
- **明确不在范围**：DSL/parser、8 个 pass、非整除形状（尾块谓词属 M1 的 copy lowering）。

| # | 核对项 | 判定 |
|---|---|---|
| M0-0 | 环境就绪（§14）：`nvcc -arch=sm_120` 与 NVRTC 同标志各编一个最小 kernel；torch 确认带 sm_120 SASS（非 PTX JIT 回退）；`ncu` 能取到 shared memory 计数器；三个基线库的 sm_120 可用性已确认并记录 | 全部通过；环境快照入 `bench/requirements.lock` |
| M0-1 | 正确性：bf16 与 fp16 GEMM，方阵 {1024, 2048, 4096, 8192}³（整除形状） | 数值判定协议全过 |
| M0-2 | 性能：4096³ bf16 于主力卡 | ≥ **80%** cuBLAS |
| M0-3 | 三 arch 编译：全部模板 + 生成源码经 NVRTC 以 sm_89/90/120 各编译 | 零错误零警告（`-Werror` 等价） |
| M0-4 | Sanitizer + 确定性（对 M0-1 集合） | 全绿 |
| M0-5 | 缓存闭环：新进程重跑 M0-2 | 命中磁盘缓存，零重编译 |

### 10.2 M1「编译器成型」——DSL 写的 GEMM 逼近手构天花板（2–3 周）

- **交付物**：15 原语 + parser + 8 pass 全通；按 `(arch, GPU 型号)` 分表的调优器；`use_swizzle` 与 `annotate_layout` 逃生舱。
- **演示物**：§3.1 的 matmul 示例原样运行；`python -m mtl.accept --milestone M1` 报告。

| # | 核对项 | 判定 |
|---|---|---|
| M1-1 | G4 语料：基线 `example_gemm.py` 机械修改后编译运行 | 数值判定协议全过 |
| M1-2 | 正确性网格：M/N/K ∈ {512, 1024, 2048, 4096} 全组合 × **非整除尾块**（各维 +1/+17/−1）× {fp16, bf16} × transpose_B ∈ {F, T} | 全过；越界读补 0 行为有专项测试 |
| M1-3 | 单元测试：copy 各方向往返恒等（G→S→F→S→G）、fill/clear、Parallel 逐元素、编译期 if 消解 | 全过 |
| M1-4 | Pass 不变量：§4 的 I1–I3 有断言测试；典型形状的 swizzle 选档有 golden 测试 | 全过 |
| M1-5 | 性能（方阵）：主力卡 {2048³, 8192³} ≥ **85%** cuBLAS，**4096³ ≥ 90%** | 达标 |
| M1-6 | 性能（模型真实形状）：Qwen2.5-1.5B 的 K1 实际调用形状（K/N 取自 qkv 2048×1536、o 1536×1536、gate_up 17920×1536、down 1536×8960、lm_head 151936×1536）。prefill 侧 M ∈ {2048, 8192} ≥ **80%** cuBLAS；decode 侧 M ∈ {1, 8, 16} ≥ **70%** cuBLAS（GEMV 形态，正式优化列 M4） | 达标 |
| M1-7 | Bank conflict：4096³ GEMM 主循环的 shared 访问经 ncu 剖析 | conflict 占访问数 < 1%（swizzle 生效的直接证据） |
| M1-8 | 编译错误质量：对 §3.2/§3.4 每条约束各有一个违例用例 | 报错并引用 SPEC 条目，零静默降级 |
| M1-9 | 三 arch 编译 + Sanitizer + 确定性（对 M1-2 抽样与 num_stages ∈ {1,2,3,4} 各一） | 全绿 |

### 10.3 M2「Attention」——online softmax 路径成立（2–3 周）

- **交付物**：reduce/online-softmax 全路径；K2（FA-2 prefill）+ K3（split-KV decode）；`GemmWarpPolicy.FullRow`。
- **演示物**：`python bench/m2_attn.py` 打印 prefill/decode vs 基线的形状×性能表。

| # | 核对项 | 判定 |
|---|---|---|
| M2-1 | prefill 正确性：S ∈ {128, 512, 1024, 4096} × D ∈ {64, 128} × causal ∈ {T, F} × 头配比 ∈ {MHA, GQA 12:2} × B ∈ {1, 8}，vs torch fp32 参考 | §9.4 全过（含 S 非 block 整除的尾块用例） |
| M2-2 | decode 正确性：`cache_seqlens` 随机（含边界 1 与 S_max）× num_split ∈ {1, 4, 16} | §9.4 全过 |
| M2-3 | **split 自洽**：同输入下 num_split=1 与 num_split∈{4,16} 的输出 | `assert_close(rtol=5e-3, atol=5e-3)`——LSE combine 正确性的独立证据 |
| M2-4 | prefill 性能：主力卡，S=4096, D=128, causal, Qwen 头配比 | ≥ **85%** 基线（flash-attn 2；不支持该卡则按协议以 SDPA-flash 替补并注明） |
| M2-5 | decode 性能：主力卡，S_max ∈ {4k, 16k}, B ∈ {1, 8, 32} | ≥ **80%** FlashInfer。**实测约束（v0.5）**：FlashInfer 0.6.17 的 decode 路径不支持 group_size=6，而 Qwen2.5-1.5B 恰是 12:2（实测支持 1/2/3/4/8）。故主判据在 **16:2（group 8）** 上测——本条只规定 S_max 与 B，未钉死头配比；Qwen 真实配比另以 flash-attn 的 `flash_attn_with_kvcache` 为替补基线单独出表并注明（§10.0 替补基线条款） |
| M2-6 | **sm_89 实卡一致性**：M2-1/M2-2 抽样 + M1-2 抽样于 4090 复跑 | 数值全过（首次第二架构实卡验证） |
| M2-7 | 三 arch 编译 + Sanitizer（racecheck 重点覆盖 pipeline×softmax 交叠）+ 确定性 | 全绿 |

### 10.4 M3「端到端」——serving 交付（1–2 周 + H20 窗口）

- **前置条件**（缺一不可，未满足 = M3 不能开始）：
  1. **H20 预约窗口到位**；
  2. **RTX Pro 6000 预约窗口到位**——它是 sm_120 的交付卡，§1.1 的 sm_120 行在其上判定；
  3. **在 Pro 6000 与 H20 上各重跑一次调优实测**，产出各自的 config 表（5090 的表因 SM 数不同不可直接复用，§2.2）。
- **交付物**：K4–K7、阶段 A 注入、阶段 B engine、四卡验收报告 + 三份交付 config 表（sm_89 / sm_90 / sm_120，后两者来自交付卡）。
- **演示物**：`python serving/demo.py --model Qwen2.5-1.5B-Instruct` 交互式生成正确文本。

| # | 核对项 | 判定 |
|---|---|---|
| M3-1 | K4–K7 逐 kernel 正确性（rmsnorm 含 fused residual；rope 含 KV append 位置正确性专项） | §9.4 全过 |
| M3-2 | e2e 贪心一致性：固定 20 条 prompt（长度 16–2048，含中英文），每条生成 100 token，vs HF bf16 | 逐位置 top-1 一致率 ≥ **99.5%**；任何分歧须给出 logits 级定位，归因只能是 bf16 归约序（kernel bug 不豁免）。**实测警示（v0.6）**：本条按「自由生成」度量时，一次分歧之后两条序列即彻底走散，于是「错了几次」与「错了多久」被混为一谈。对照实验——把 HF 换成另一种同样合法的 attention 实现（sdpa↔eager）与**它自己**比——只得 26.75%，低于 mini 的 67.40%。可见该阈值在自由生成度量下**不是任何独立 bf16 实现能稳过的**。可分离的度量是 teacher-forcing（喂同一段前缀，只比每个位置的 argmax），mini 实测 99.15%。判据是否改为 teacher-forced 留待评审，本 SPEC 未擅改阈值 |
| M3-3 | 困惑度：wikitext-2 512 样本切片，vs HF bf16 | 相对偏差 ≤ **0.5%** |
| M3-4 | G1 性能表：达成 §1.1 分架构门槛（GEMM/prefill/decode 全行） | 达标。**sm_90 行在 H20 实卡、sm_120 行在 Pro 6000 实卡测量**（非 5090 折算）；5090 结果另附作开发基准 |
| M3-5 | e2e 吞吐：各卡出报告，B ∈ {1, 8}，prefill 2048 + decode 256 | decode tokens/s ≥ **3×** HF eager（同卡）；≥ **60%** vLLM（同卡；vLLM 不支持该卡则记录并注明） |
| M3-6 | 长跑稳定性：B=8 连续生成 30 分钟 | 无 OOM/无错误/吞吐漂移 < 5% |
| M3-7 | 三 arch 编译 + Sanitizer + 确定性（全 kernel 集合） | 全绿 |

### 10.5 M4「可选扩展」（无固定周期）

按 §2.3 次序：TMA（sm_90+sm_120 双收）→ wgmma（仅 sm_90）→ WS；正交项：W4A16、sm_120 块缩放 MMA、paged KV、persistent。M4 每个子项立项时须先补一节 SPEC（含自己的验收清单），其中 wgmma 子项的验收即把 H20 的 GEMM/prefill 门槛从 75% 提到 90%/85%。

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
  tests/                   # 逐 kernel 对拍 + pass 不变量 + G4 兼容语料
  bench/                   # cuBLAS / flash-attn / FlashInfer 基准脚本 + requirements.lock
  accept/                  # 里程碑一键验收脚本（m0.py–m3.py）+ 测量/判定协议实现
  reports/                 # 验收报告归档（JSON + MD，按日期与 GPU 命名）
```

---

## 13. 未决问题（评审时定）

1. `T.gemm` 的 `policy` 默认值：Square 还是 FullRow（FA2 示例用 FullRow）？→ 倾向默认 Square、attention kernel 显式传 FullRow，与基线示例一致。
2. K1 的 silu-mul 做进 epilogue 还是独立 K6？→ M3 先独立（简单正确优先），epilogue 融合列为 M4 优化。
3. ~~主力开发卡选哪块？~~ **已决（v0.3，见 §2.2）**：开发卡与交付卡分离——5090 日常开发，Pro 6000 与 H20 为交付/门禁卡，4090 为 sm_89 兼容/CI 卡。
4. **H20 的 v0.1 GEMM 门槛 75% 是否可接受**，还是把 wgmma 从 M4 提前到 M2.5？→ 取决于 H20 上 serving 的实际 prefill/decode 配比：decode 主导则 75% 无关紧要，长 prompt prefill 主导则值得提前。**M3 的 H20 验收报告（10.4 M3-4/M3-5）拿到真实数据后再定，不预先决策。**
5. sm_120 的块缩放 MMA（MXFP4/NVFP4）是否纳入量化路线？→ 它是 RTX Pro 6000 独有的能力，但会引入架构分支，与「一条指令路径」冲突。若要做，须按 §6 约束走独立 header + codegen 择一 include。

---

## 14. 开发与验收环境（normative）

环境不达标会让验收门因外部原因失败（典型：散热不足导致 M3-6 的吞吐漂移超标、ncu 权限缺失导致 M1-7 无法测量）。**M0 的第一项工作是搭好并固化本节环境**，其快照写入每份验收报告。

### 14.1 软件栈下限

| 组件 | 要求 | 说明 |
|---|---|---|
| NVIDIA 驱动 | Blackwell 支持版本（r570+） | sm_120 的硬下限 |
| CUDA Toolkit | **≥ 12.8** | sm_120 支持的起点。NVRTC 随 toolkit 一同升级；nvcc 作 fallback 与交叉验证，故需完整 toolkit 而非仅驱动 |
| 验证方式 | `nvcc -arch=sm_120 -ptx` 与 NVRTC 同标志各编一个最小 kernel | **M0 的第一个检查点**，早于任何编码 |
| PyTorch | 带 **sm_120 SASS** 的 wheel（cu128 及以后） | **最常见的 Blackwell 陷阱**：默认 wheel 常是旧 CUDA 构建，运行时报 `no kernel image available for execution on the device`，或静默走 PTX JIT 导致首次调用极慢、性能数据失真 |
| cuda-python | 与 toolkit 匹配 | 驱动 API 绑定（§7 的加载与 launch） |
| Python | 3.10–3.12 | |
| OS | Linux（Ubuntu 22.04 / 24.04） | 不建议 Windows/WSL：WDDM 的 TDR 会杀掉长 kernel，且显存被系统预留、计时噪声更大 |

### 14.2 主机与 GPU 配置

- **GPU 不接显示器**（重要）：用核显或另一块廉价卡出显示。理由有三——桌面合成占用显存与时钟；kernel 挂死（开发期常态）会冻结整个桌面；显示负载给性能测量引入噪声。
- **供电与散热**：5090 TGP 575 W，需 ≥1000 W 电源、12V-2x6 供电、机箱风道充足。散热不足会让 M3-6 的「吞吐漂移 < 5%」因环境而非代码失败。
- **持久模式**：`nvidia-smi -pm 1`，避免空闲掉电导致首次测量偏慢。
- **锁频（强烈建议）**：`nvidia-smi -lgc <可持续频率>`。§10.0 的背靠背协议已消除大部分时钟漂移影响，但消费卡在 575 W 下的降频幅度大，锁频能显著降低 P50/P90 离散度。锁频与否须记入报告。
- **测量期独占**：验收测量期间无其他 GPU 负载。与 vLLM 对比时尤其注意——vLLM 默认按 `gpu_memory_utilization`（通常 0.9）预占显存，必须与 mini 的测量**分进程、分时段**跑。
  - **实测补注（v0.7）**：这条不是建议而是**前提**。实测 vLLM 0.27.1 与 mini 的engine 同时在卡上时，它的 EngineCore 直接初始化失败（不是变慢）。另外它的 EngineCore 需要 `ninja` 出现在 **PATH** 上——装进 venv/bin 不够，子进程看不到。

### 14.3 项目专属的一次性设置

- **ncu 性能计数器权限**（M1-7 的前置）：GeForce 卡默认限制非 admin 访问性能计数器。需设置内核模块参数 `NVreg_RestrictProfilingToAdminUsers=0` 并重启，或以 root 运行 ncu。**在 M0 期间就验证 `ncu` 能取到 shared memory 相关计数器**，不要等到 M1 验收当天。
  - **实测结论（v0.5）**：在 AutoDL 的**容器**实例上，`ncu` 报 `ERR_NVGPUCTRPERM`，且容器内即使是 root 也无法修改该参数——它由宿主机的内核模块参数控制。因此**「能取到计数器」是一项选机器时就要确认的硬约束**，而不是装完环境再调的开关。M1-7 在这类实例上无法测量（不是未达标，是测不了）；处置只有两条：换一台能取计数器的机器复跑，或按 §10.0 书面修订 M1-7 的判据。报告里可附「swizzle vs 强制线性布局」的加速比作补充证据，但它**不构成 M1-7 通过**——SPEC 要的是 conflict 占访问数的定量比例。
- **基线可用性预检**（M0 pin 版本时同步完成）：逐一确认 flash-attn / FlashInfer / vLLM 在 sm_120 上可用。任一不可用则按 §10.0 走 SDPA-flash 替补基线并在 `bench/requirements.lock` 旁记录原因——**这个确认要在 M0 做，因为 M2/M3 的性能门依赖它们**。
- **交付卡环境对齐**：Pro 6000 与 H20 的环境须与主力卡同版本（驱动、toolkit、torch、基线库）。版本不一致的跨卡性能对比无效。

### 14.4 无卡模式的能力边界（实测）

开发机（AutoDL Pro 实例）的无卡模式**不只是没有 GPU**，还有硬性资源限额，实测 `memory.max = 2 GB`、`cpu.max = 50000/100000`（**0.5 核**）。网络带宽不受限。这决定了它只适合做 I/O 密集的准备工作：

| 适合 | 不适合 |
|---|---|
| 下载模型权重、pip 包、预编译 wheel（网络不限速，3 GB 权重顺畅） | **从源码编译**（flash-attn 之类在 0.5 核上不可行，且单个 nvcc TU 就可能超 2 GB） |
| `nvcc` / NVRTC 编译小 kernel（M0-0 的三 arch 检查，秒级） | 任何 kernel 执行、性能测量、`ncu` 剖析、`compute-sanitizer` |
| 用 `cuobjdump --list-elf` 检查 wheel 内嵌 SASS 架构 | `torch.cuda.get_arch_list()`——无 GPU 时它短路返回 `[]`，**不能**用来判断 wheel 是否带 sm_120 |

最后一行是个陷阱：HANDOFF §8 把「torch wheel 不带 sm_120 SASS」列为头号坑，而无卡模式下最直觉的检查手段恰好失效。可靠替代是对 `libtorch_cuda.so` 跑 `cuobjdump --list-elf`，无需设备。判定时须计入 CUDA 的同主版本二进制兼容：为 sm_X.Y 编的 cubin 可在 X.Z（Z ≥ Y）上运行，故官方 wheel 不含 sm_89 cubin 而由 sm_86 覆盖，属正常而非缺失。

---

## 15. 变更记录

| 版本 | 日期 | 变更 |
|---|---|---|
| v0.7 | 2026-08-22 | **M3 阶段 B 实测记录**（依据 `reports/M3_20260822_*`）。① §14.2 补注 vLLM 的两条硬前提（分时段、ninja 在 PATH）。② §10.4 M3-B 的诊断口径与 M3-2 统一：自由生成之外必须给 teacher-forced 与逐步 logits cos，否则无法区分「判据紧过 bf16 噪声底」与「kernel 有偏差」。**未改动任何验收门槛**。 |
| v0.6 | 2026-08-21 | **M3 实现期的实测记录**（依据 `reports/M3_20260821_*`）。① §10.0 数值判定协议补注：`assert_close(rtol=1e-2, atol=1e-2)` 低于 bf16 噪声底，附 M0-1 的实测对照（mini 比 torch 更接近 fp32 真值）。② §10.4 M3-2 补注：自由生成度量下 HF 与自己比只有 26.75%，该阈值不可达；给出 teacher-forced 这一可分离的替代度量与实测值。**未改动任何验收门槛**——两处都如实记为未通过，处置留给评审。 |
| v0.5 | 2026-08-18 | **实现期实测驱动的修订**（依据：M0 全项通过、M1/M2 在 RTX 5090 上的实跑报告，见 `reports/M{0,1,2}_*`）。① §10.3 M2-5 补注 FlashInfer 0.6.17 不支持 group_size=6 的实测事实与替补基线处置。② §14.3 补注容器实例拿不到 GPU 性能计数器，并把「能取计数器」提升为选机器时的硬约束。**未改动任何验收门槛或性能指标**——M1-7 与 M2-6 按 §10.0 如实记为未通过，处置留给评审。 |
| v0.4 | 2026-08-17 | **实测驱动的修订**（依据：开发机 M0-0 首轮实跑，报告见 `reports/env_*.md`）。① §6 收紧模板 include 白名单：删去 `<cstdint>`——NVRTC 不带 C++ 标准库头，三 arch 一律 catastrophic error，定宽整型改为 `common.cuh` 内自定义别名。② §7 更正 NVRTC 描述：它免去 nvcc 子进程但**非「仅需驱动」**，必须给 `-I$CUDA_HOME/include` 才能找到 `cuda_bf16.h`；编译选项据此补全。③ §14.1 补充无卡模式的资源限额与其可做/不可做边界。**未改动任何验收门槛或性能指标。** |
| v0.1 | 2026-08-17 | 初稿：单架构（sm_80/89）设计 → 提交前扩展为三目标（sm_89/90/120），加入 §2.2 架构支持矩阵与 §2.3 H20 分析 |
| v0.3 | 2026-08-17 | ① **开发卡 / 交付卡分离**（§2.2）：日常开发改用 RTX 5090（可独占、随时可用优先于 10.6% 的 SM 数），RTX Pro 6000 与 H20 同为交付卡、仅里程碑门使用；两块 sm_120 卡同 CC 同带宽（1,792 GB/s），编译器开发无差异，三处劣化（显存 32/96 GB、SM 170/188、无 ECC）逐条给出处置。② §10.0/10.4/M3-4 相应更新：M3 升为四卡验证，sm_120 行改在 Pro 6000 实测，交付前须在两块交付卡上重跑调优。③ **新增 §14 开发与验收环境**：软件栈下限（CUDA ≥ 12.8、带 sm_120 SASS 的 torch wheel）、主机配置（不接显示器、供电散热、锁频、测量期独占）、一次性设置（ncu 计数器权限为 M1-7 前置、基线 sm_120 可用性预检）。原 §14 变更记录顺延为 §15 |
| v0.2 | 2026-08-17 | ① 主力开发卡裁决：RTX Pro 6000（§2.2），5090 为同架构替补，4090 降为 sm_89 兼容/CI 卡，§13.3 关闭。② §10 重写为强验收框架：统一测量/数值/Sanitizer 协议、无豁免判定规则、验收报告入库制；M0–M3 各自给出核对项清单（含模型真实形状性能门 M1-6、bank conflict 证据门 M1-7、split 自洽门 M2-3、e2e top-1 一致率与困惑度门 M3-2/3-3、长跑稳定性门 M3-6）；跨卡验证逐级加码（M2 起加 sm_89 实卡，M3 须 H20 实卡）。③ §7 调优选择按 (arch, GPU 型号) 落盘。④ §12 增加 accept/ 与 reports/ 目录 |
