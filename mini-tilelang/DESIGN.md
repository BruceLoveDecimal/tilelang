# Mini-TileLang 设计文档（推导与依据）

| | |
|---|---|
| 日期 | 2026-08-17 |
| 与 SPEC 的关系 | 本文是**为什么**，[SPEC.md](SPEC.md) 是**做什么**。规范性条文（原语清单、pass 定义、验收门）一律以 SPEC 为准；本文提供其背后的勘察证据与取舍推导 |
| 勘察基线 | tile-ai/tilelang `main@9c94f776`，行数为 `wc -l` 实测，架构门控为逐条读码核实 |
| 排版版本 | 同内容的样式化页面：https://claude.ai/code/artifact/19a3eeb9-b57f-435e-a14c-5552d922affd |

---

## 0. 核心主张

**TileLang 的性能不来自它的体量，而来自一条可以整体搬走的架构链**：

> 显式内存层级的 tile DSL → 少数几个调度 pass（layout / 流水线 / 线程绑定）→ 薄指令模板库 + nvcc

编译器只做**调度决策**，指令级优化外包给模板和 nvcc。Mini 化 = 原样保留这条链，把「多后端 × 多代架构 × 多执行链 × TVM 基础设施」的矩阵坍缩成一条单路径。

| 维度 | TileLang | Mini-TileLang |
|---|---|---|
| 自有代码量 | 22.6 万行（Python 7.9 万 + C++ 14.8 万），另背一个共同演化的 TVM fork | ~1 万行 |
| 编译 pass 调用 | ~84（CUDA 路径） | 8 |
| DSL 导出原语 | ~200 | 15 |
| 后端 × 执行链 | 5 × 5 | 1 × 1 |
| 目标架构 | sm_70…sm_120 六代 | 一条 sm_80 指令路径，覆盖 sm_89 / sm_90 / sm_120 三个部署目标 |

---

## 1. 性能从哪来：对 TileLang 的解剖

砍之前先确认什么不能砍。

### 1.1 三层解耦：mini 化可行的根本原因

TileLang 与 Triton 的本质分野：Triton 的编译器要亲自完成寄存器分配、指令选择，一路下降到 LLVM，MLIR 管线庞大且不可裁剪；TileLang 是 **source-to-source** 编译到 CUDA C++，指令级的事情交给「薄模板 + nvcc」。所以 TileLang 的编译器本质上只做三类调度决策，而这三类决策的规则是可移植的：

| 层 | 职责 | mini 的处理 |
|---|---|---|
| **声明层**（Tile DSL） | 用户显式管理 global → shared → fragment，声明数据流，不写线程/指令 | 保留 15 个原语 |
| **决策层**（调度 Pass） | Layout：swizzle 消 bank conflict；Pipeline：cp.async 多级流水；Binding：线程映射 + 128-bit 向量化 | 8 个 pass 全部服务此层 |
| **执行层**（模板 + nvcc） | `tl::mma_sync` / `cp.async` / `ldmatrix` 的 PTX 薄包装；寄存器分配与调度交给 nvcc | ~1.5k 行 header |

**佐证一**：GEMM 的 lowering 链如今是 `T.gemm` → C++ 40 行 FFI 垫片（`src/op/gemm.cc:198`）→ Python emitter（`tilelang/cuda/op/gemm/gemm_mma.py`）→ `T.ptx_mma` builtin → codegen 打印 `tl::mma_sync<...>`。**编译器从不「理解」矩阵乘**，它只负责选指令、排布局。

**佐证二**：对 CUTLASS 的依赖极窄——只用 CuTe 的 MMA atom（PTX 包装结构体）和数值类型；layout 代数是 TileLang 自己在 `src/layout/cute_layout.cc`（2,302 行）从头重写的，并不链接 CuTe 的 C++ layout 机制。把用到的几个 atom 抄进来，就是零外部依赖。

### 1.2 84 个 pass 的账本

CUDA 路径共约 84 次 pass 调用（~46 个 TileLang 自有 + ~18 个 stock TVM，其中 `Simplify` 重复跑 9 次）。分类记账后，真正扛性能的是很小的一撮：

| 类别 | 数量 | 代表（行数实测） | mini 处理 |
|---|---:|---|---|
| **性能核心** | ~7 | `inject_pipeline.cc`（4,057）、`pipeline_planning.cc`（1,374）、`layout_inference/`（1,288 + cost model 1,114）、`vectorize_loop.cc`+`loop_vectorize.cc`（2,467）、`storage_rewrite.cc`（1,993）、`merge_shared_memory_allocations.cc`（1,687） | 简化后移植 |
| **正确性骨架** | ~12 | `lower_tile_op.cc`（1,531）、`thread_storage_sync.cc`（2,018）、FlattenBuffer、SplitHostDevice、MakePackedAPI | 合并进 3 个 pass |
| Hopper 专属（sm90+） | 9 | `producer_consumer_ws.cc`（2,914）+ `materialize_ws_schedule.cc`（2,096）= 仅 warp specialization 就 5,010 行；TMA / mbarrier / PDL 系列 | 砍，留 M4 接口 |
| Blackwell 专属（sm100+） | 3 | `lower_shared_tmem.cc`（829）、tcgen05 fence、2SM MMA | 砍（三块目标卡均无） |
| 工程配套 / 校验器 / 兼容垫片 | ~15 | 各类 `Verify*`、LayoutVisual、legacy reducer 迁移、L2 persistent、persistent CTA | 砍 |
| 重复 Simplify / 胶水 | ~12 | Simplify ×9、RemoveNoOp、BindTarget… | 一个 ~400 行工具 |

### 1.3 Layout 系统的本质比它的实现小得多

推断引擎有 2.6k 行（worklist 固定点 + 三档推断强度 + cost model），但它产出的**规则本体**很紧凑：

- **Shared memory swizzle 只有三档 + 一个兜底**：32B / 64B / 128B bank swizzle，不满足整除条件就退化为 padding。`src/layout/gemm_layouts.cc:823` 的 `MakeGemmABLayout` 级联本质是二十行决策树。
- **Fragment 布局是组合出来的**：mma 的 8×4 / 8×8 基础 tile 经 `Fragment::Repeat` 拼成 warp 布局（同文件 `MakeGemmFragmentA/B/C`）。
- **实证**：仓库里所有 attention / decode / norm 示例**零** `T.annotate_layout`——自动规则在 serving kernel 集合上没有需要 cost model 仲裁的冲突场景。mini 因此用「gemm 定调、copy 遵从」的单向传播替代全局搜索。

### 1.4 实证：serving 六类 kernel 只用 15 个原语

对官方示例逐个统计 DSL 用面：

| 示例 | kernel 体行数 | 引入的新原语 |
|---|---:|---|
| `examples/gemm/example_gemm.py` | 21 | Kernel, alloc_shared, alloc_fragment, clear, Pipelined, copy, gemm |
| `examples/flash_attention/example_gqa_fwd_bshd.py` | 63 | fill/infinity, Parallel, reduce_max, reduce_sum, exp2, if_then_else |
| `examples/flash_decoding/example_gqa_decode.py` | 124 | （多 Kernel 块惯用法）—— 零新原语 |
| `examples/norm/rms_norm.py` | 23 | rsqrt, serial |
| `examples/elementwise/example_elementwise_add.py` | 21 | 零新原语 |
| `examples/fusedmoe`（SwiGLU 惯用法） | — | 零新原语（sigmoid 由 exp2 构造） |

并集恰好是 SPEC §3.2 的 15 个原语。GQA、causal mask、varlen、split-KV 全部由索引算术 + `T.if_then_else` 表达，不需要专用原语。

### 1.5 三块目标卡共享同一条指令路径

多目标支持之所以几乎免费，是因为核实了基线自己的架构门控（详见 SPEC §2.2）：

- `src/cuda/op/gemm.cc:90` 的 `AllowWgmma` 要求 `TargetIsHopper`（major==9 && minor==0）→ **sm_120 拿不到 wgmma**；
- `AllowTcgen5Mma` 要求 `TargetIsSm100` → sm_120 也拿不到 tcgen05；
- 因此 `SelectInst`（`:337`）级联在 sm_120 上 bf16 的落点就是 `kCudaMMA`。

**结论**：在 sm_120 卡上（RTX 5090 / RTX Pro 6000，同 GB202 同 CC），TileLang 自己和 mini 走的是同一条 mma.sync 路径，不存在结构性性能差距；sm_89 同理。唯一有天花板差距的是 H20，且仅限 compute-bound 的 GEMM/prefill——这是 SPEC §1.1 给 H20 单独设 75% 门槛的依据。

另一个门控事实改变了 M4 的优先级：`have_tma` / `have_mbarrier` 门控为 `major >= 9`，**sm_120 有 TMA**。所以 TMA 是 sm_90 + sm_120 双收，wgmma 只惠及 H20 —— M4 顺序因此定为 TMA → wgmma → WS。

---

## 2. 五个砍刀决策

每个决策：砍什么、凭什么敢砍、付出什么代价。这五刀决定了「10 万行 vs 1 万行」的差距。

### D1 抛弃 TVM，自研 ~15 节点的 mini-IR

- **砍掉**：整个 TVM 依赖。注意这不是普通依赖——TileLang 用的是**共同演化的 fork**（`github.com/TileLang/tvm`，自建 `tirx` 命名空间，Python 侧 352 处引用、C++ 侧 140 个文件；wheel 直接打包 fork 源码；z3 求解器在每次编译的关键路径上）。这是全项目最大的一块重量。
- **替代**：纯 Python 的 mini-IR（~15 种节点）+ ~400 行常量折叠/仿射化简。敢砍的前提是 D4。
- **代价**：失去成熟的算术化简与边界证明（用保守谓词兜底，冗余判断交给 nvcc 消除）；失去 TVM runtime/FFI（JIT 层自写 ~600 行）。

### D2 一条指令路径，三个部署目标

- **砍掉**：ROCm / Metal / CPU / WebGPU 四个后端（~1.1 万行 C++ 加各自方言）；sm_70/75/100 的架构路径；CuTe DSL 执行链。
- **保留**：`cp.async` + `ldmatrix` + `mma.sync (m16n8k16)` 这个 sm_80 子集，它在 sm_89 / sm_90 / sm_120 上原生可用（§1.5）。架构差异只隔离在三处：编译 arch 标志、smem 预算（运行时查询）、按架构分表的调优 config。编译器主体、IR、8 个 pass、模板库**逐字节相同**。
- **代价**：H20 上放弃 wgmma 带来的峰值（v0.1 预期 cuBLAS 的 75–85%，须实测确认）。缓解：模板库强制架构无关（禁 `#if __CUDA_ARCH__`），M4 加 TMA/wgmma 时走独立 header，是加实现而非改架构。

### D3 v0.1 放弃 Hopper 三件套：warp specialization / TMA / wgmma

- **砍掉**：WS 两个 pass（5,010 行）、TMA descriptor 与 mbarrier 全套语义，以及 copy 分析里的 12 选 1 指令级联（mini 只需 4 种：普通 / 向量化 / cp.async / ldmatrix）。
- **依据**：仓库自己的 decode 示例都在显式关闭 WS（`examples/flash_decoding/example_gqa_decode.py:44` 带着 `# TODO(lei): fix warp specialized pass`）；且这三者在三块目标卡上的收益面并不齐（sm_89 全无、sm_120 无 wgmma）。
- **代价**：H20 上放弃约 15–30% 的天花板。它是 M4 的可选扩展，不是核心。

### D4 动态 shape 降级：运行时标量 + 边界谓词，而非符号 IR

- **砍掉**：符号 shape 推理体系（`T.symbolic`、z3 证明、adapter 里的 `dynamic_symbolic_map` 反推机制）。
- **替代**：tile 尺寸 / stages / 线程数是编译期常量；`seq_len`、`batch` 等作为 **int32 内核参数**传入，**只允许**出现在 grid 计算、循环上界、边界谓词三处。这正是官方 varlen / decode 示例的实际写法。配合「按 config 特化 + 磁盘缓存」防止重编译爆炸。
- **代价**：每个 tile 配置编译一次（NVRTC 亚秒级）；不支持符号 stride 的奇异布局。

### D5 Autotuner 降级为「config 枚举 × 实测 × 缓存」

- **砍掉**：carver（5,799 行硬件感知搜索）、autotuner 框架（2,476 行）、分布式编译、调优数据库。
- **替代**：每 kernel 一张手写 config 表（按 arch 分表），首次调用并行编译 + 实测挑最优，按 `(arch, GPU 型号)` 落盘。官方示例本身就自带 `get_heuristic_config()` 手选配置，证明小表足够。
- **代价**：新 shape 首次调用有秒级 warmup；覆盖不到的奇异 shape 性能可能次优。

---

## 3. 架构概要

完整规范见 [SPEC.md](SPEC.md) §2–§7。要点：

- **8 个 pass**：parse → simplify → infer_layout → pipeline → lower_tile_ops → bind+vectorize → memory+sync → codegen。每个 pass 在 SPEC §5 里标注了对标的 tilelang 源文件与预算行数。
- **mini-IR**：~15 种节点。关键不变量是 tile op 在 Pass 4 之前保持 `Evaluate(TileOp)` **不透明节点**——这是「编译器不理解计算语义、只调度它」在 IR 层的直接对应。
- **模板库**：五个 header ~1.5k 行，仅允许 include `<cuda_fp16.h> / <cuda_bf16.h> / <cstdint>`，禁止 CUTLASS/CuTe，且**禁止任何 `#if __CUDA_ARCH__` 分支**（架构无关性是可机械检查的不变量）。
- **JIT**：NVRTC（仅需驱动）→ cubin → cuda-python 驱动 API；torch 侧传 `data_ptr()` + current stream。

---

## 4. Serving 路线

目标：单卡 bf16 跑通 Qwen2.5-1.5B-Instruct（或同构 Llama-3.2-1B/3B）——GQA + RMSNorm + RoPE + SwiGLU 的标准 decoder，结构上代表当代绝大多数开源 LLM。

**7 个 kernel，全部落在 15 原语内**（清单见 SPEC §9.1）。两处仓库空白需自己补：

- **RoPE kernel 在 TileLang 仓库中不存在**（grep `rope|rotary|freqs_cis` 只有 PyTorch 实现）——需自写 ~50 行，纯 `copy` + `Parallel`；
- **RMSNorm 示例是 fp32、无 weight、eps 硬编码的玩具版**——需增强为 bf16 + weight + 可选 fused residual。

两者都不需要新原语。embedding 查表、最终 softmax、采样用 torch（不在性能关键路径，写 kernel 是负收益）。

**集成两阶段**：阶段 A 用 HF transformers 做 kernel 注入（验数值、可随时 A/B 对拍）；阶段 B 写 ~1k 行 minimal engine（safetensors 加载、预分配 KV、prefill→decode 循环）拿无框架开销的 tokens/s。

**关于端到端参考**：TileLang 仓库有且仅有一个全模型推理栈——`examples/deepseek_v32/inference/`（DeepSeek-V3.2 671B，MLA + 稀疏 indexer + FP8），无 vLLM/SGLang 插件、无 Llama/Qwen 端到端脚本。所以阶段 B 没有可抄的模板，但也因此没有历史包袱。

---

## 5. 执行顺序

里程碑与验收门的规范定义见 [SPEC.md](SPEC.md) §10。这里只记排序依据：

**M0 先做执行层直通**（模板 + codegen + JIT，用 layout/流水硬编码的手构 IR 跑 GEMM 到 cuBLAS 80%），再做编译器（M1 GEMM ≥90% → M2 attention → M3 端到端）。

性能天花板在执行层。先用硬编码 IR 证明天花板存在，之后编译器的每一步都在逼近一个**已知可达**的数字——避免「编译器写完才发现模板不行」这类整轮返工。

---

## 附录 A：显式不做清单

- **后端 / 架构**：ROCm、Metal、CPU/LLVM、WebGPU；sm_70/75/100；CuTe DSL 执行链
- **Hopper+ 机制**：warp specialization、TMA / mbarrier / cluster、TMEM / tcgen05、PDL、L2 persistent
- **语言面**：eager 模式、scan / cumsum、sparse gemm、im2col / conv、atomic 全家桶（仅可选 `atomic_add`）、reducer v2 体系、`T.Persistent`、多维线程绑定
- **基础设施**：TVM / tirx、z3、符号 shape、autotuner 框架与 carver、多 adapter 矩阵、LSP / 可视化 / pass-diff 工具链
- **模型侧**：训练与 backward（serving 只要 forward——这一刀免掉了仓库里最重的一批 kernel）、MoE、投机解码、多卡并行

## 附录 B：勘察引用的关键文件索引

| 主题 | 文件（相对 tilelang 仓库根） |
|---|---|
| CUDA pass 管线定义 | `tilelang/cuda/pipeline.py`（84 次调用的完整顺序） |
| 软件流水 | `src/transform/inject_pipeline.cc` · `src/transform/pipeline_planning.cc` |
| Layout 推断与规则 | `src/transform/layout_inference/` · `src/layout/gemm_layouts.cc`（swizzle 三档 + fragment atom） |
| GEMM lowering 链 | `src/op/gemm.cc` → `tilelang/tileop/gemm/` → `tilelang/cuda/op/gemm/gemm_mma.py` → `tilelang/cuda/intrinsics/macro/mma_macro_generator.py` |
| **架构门控** | `src/cuda/op/gemm.cc:80,90,337`（`AllowTcgen5Mma` / `AllowWgmma` / `SelectInst`）· `tilelang/contrib/nvcc.py`（`have_tma` / `have_mbarrier` / `get_target_arch`） |
| Copy 指令选择 | `src/cuda/op/copy_analysis.cc`（12 种 CopyInst 级联）· `src/cuda/op/copy.cc` |
| 指令模板 | `src/tl_templates/cuda/`{`copy.h`, `ldsm.h`, `common.h`, `instruction/mma.h`} |
| Codegen | `src/cuda/codegen/codegen_cuda.cc`（6,220 行，按需 include 旗标机制） |
| JIT / adapter | `tilelang/jit/`（nvrtc 与 cython adapter 是 mini 的直接参考） |
| Serving kernel 范本 | `examples/gemm` · `examples/flash_attention` · `examples/flash_decoding` · `examples/norm` · `examples/fusedmoe` · `examples/deepseek_v32/inference/` |

## 附录 C：数据说明

行数均为对 `main@9c94f776` 的 `wc -l` 实测；架构门控结论为逐条读码核实（附录 B 已列出处），非推测。TVM fork 体量为估算量级（submodule 未检出）。SPEC §1.1 的性能门槛是设计目标而非实测承诺。

TileLang 自身演进很快——GEMM lowering 已从 C++ 模板迁移到 Python emitter，`engine/phase.py` 已被 per-backend `PassPipeline` 取代，`ctypes` 执行后端已移除——本文对标的是 `9c94f776` 的当前架构，而非历史文章中的描述。
