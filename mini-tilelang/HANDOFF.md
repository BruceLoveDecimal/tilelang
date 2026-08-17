# Mini-TileLang 交接文档

| | |
|---|---|
| 日期 | 2026-08-17 |
| 分支 | `feat/init`（远端 `origin` = `github.com/BruceLoveDecimal/tilelang`） |
| 阶段 | **设计完成，实现未开始**（M0 尚未启动） |
| 当前阻塞 | AutoDL 实例连不上，详见 §5 |

本文给接手者（新同事、或没有本次会话上下文的后续 session）。目标是读完这一篇就能接着干，不需要回看聊天记录。

---

## 1. 一分钟了解这个项目

在 `tile-ai/tilelang` 的 fork 里，用**约 1 万行**代码重写一个 tile-level GPU kernel DSL + 编译器（代号 mini-tilelang），保留 TileLang 的性能来源、砍掉它的工程体量，最终**端到端 serving 一个 Qwen2.5-1.5B 级别的 GQA decoder 模型**。

TileLang 本体自有代码约 22.6 万行，另外还背着一个共同演化的 TVM fork。mini 的目标是 ~1 万行，比例约 4%。之所以可能，是因为 TileLang 的性能来自一条可以整体搬走的架构链，而不是它的体量：

> 显式内存层级的 tile DSL → 少数几个调度 pass（layout / 流水 / 线程绑定）→ 薄指令模板库 + nvcc

**编译器只做调度决策，指令级优化外包给模板和 nvcc。** 这句话是全部取舍的依据，读代码或做决定时反复回到它。

---

## 2. 当前状态

### 已完成

| 产物 | 位置 | 说明 |
|---|---|---|
| 设计文档 | [`DESIGN.md`](DESIGN.md)（199 行） | **为什么**——对 TileLang `main@9c94f776` 的勘察证据、五个砍刀决策及其代价 |
| 规格说明 | [`SPEC.md`](SPEC.md) v0.3（589 行） | **做什么**——15 原语、8 pass、验收门、环境要求。规范性条文以此为准 |

分支上的提交（自 `9c94f776` 起）：

```
22fe0389  Spec v0.3: split dev card from delivery cards, add environment section
bff0c1fe  Add mini-tilelang design doc
ff1f716f  Spec v0.2: pick primary dev GPU, harden milestone acceptance
49791a6b  Add mini-tilelang v0.1 spec
```

### 未开始

**一行实现代码都还没写。** M0 未启动。`mtl/`、`kernels/`、`serving/`、`tests/`、`bench/`、`accept/`、`reports/` 目录均不存在（目标形态见 SPEC §12）。

### 阻塞中

AutoDL 实例环境未搭建——见 §5，这是接手后要处理的第一件事。

---

## 3. 文档怎么读

**先读 DESIGN.md，再读 SPEC.md。** 前者建立直觉（为什么这样砍），后者是契约（具体做什么、怎么算过）。两者冲突以 SPEC 为准。

如果时间很紧，最低限度读这四处：

1. `DESIGN.md` §1.1 三层解耦——理解为什么 mini 化可行
2. `SPEC.md` §3.2 原语清单——15 个原语是语言的全部
3. `SPEC.md` §5 编译管线——8 个 pass 各自干什么、对标 TileLang 哪个文件
4. `SPEC.md` §10 验收框架——每个里程碑怎么算通过

DESIGN.md 附录 B 是**勘察引用的文件索引**。TileLang 演进很快（GEMM lowering 已从 C++ 模板迁到 Python emitter、`engine/phase.py` 已被 per-backend pipeline 取代、`ctypes` 后端已移除），任何时候怀疑「文档里的结论还成立吗」，照索引去复核原文件。

---

## 4. 关键决策速览

不重复文档内容，只给指路和「别推翻它」的理由。

| 决策 | 结论 | 出处 | 备注 |
|---|---|---|---|
| 去 TVM | 自研 ~15 节点 mini-IR | DESIGN D1 | TileLang 用的是**共同演化的 fork**（自建 `tirx` 命名空间、z3 在每次编译关键路径上），不是普通依赖 |
| 单指令路径 | `mma.sync.m16n8k16` + `cp.async` + `ldmatrix`（sm_80 子集） | DESIGN D2 / SPEC §2.2 | 这一条路径覆盖 sm_89 / sm_90 / sm_120 三个目标 |
| 不用 Hopper 三件套 | v0.1 不用 WS / TMA / wgmma | DESIGN D3 | M4 顺序是 TMA → wgmma → WS，理由见下 |
| 动态 shape 降级 | 运行时 int32 标量，只许出现在三处 | SPEC §3.4 | **这是敢去掉 TVM/z3 的前提**，动它就得重新论证 D1 |
| Autotune 降级 | 手写 config 表 × 实测 × 落盘 | DESIGN D5 | 按 `(arch, GPU 型号)` 存，不跨 SKU 复用 |

**三条已核实的架构事实**（决定了多目标扩展几乎免费，出处见 DESIGN §1.5，均为读码核实非推测）：

- `src/cuda/op/gemm.cc:90` 的 `AllowWgmma` 要求 `TargetIsHopper`（major==9 && minor==0）→ **sm_120 拿不到 wgmma**，TileLang 自己在 5090/Pro 6000 上跑 bf16 也是走 `kCudaMMA`，与 mini 同一条路径，**不存在结构性性能差距**。
- `AllowTcgen5Mma` 要求 `TargetIsSm100` → 三块目标卡都没有 tcgen05。
- `have_tma` / `have_mbarrier` 门控是 `major >= 9` → **sm_120 有 TMA**。所以 TMA 是 sm_90 + sm_120 双收，wgmma 只惠及 H20——这就是 M4 把 TMA 排在 wgmma 前面的原因。

**唯一有性能天花板差距的是 H20**，且只在 compute-bound 的 GEMM/prefill。所以 SPEC §1.1 给 H20 单独设了 75% 门槛，而 decode 门槛三卡一律 80% 不降（decode 是带宽瓶颈，与用哪条 MMA 指令基本无关）。

---

## 5. 环境与基础设施（接手第一件事）

### 5.1 卡的分工

SPEC §2.2 定的是**开发卡与交付卡分离**：

| 卡 | arch | 角色 |
|---|---|---|
| **RTX 5090** | sm_120 | **主力开发卡**，日常全在这上面 |
| RTX Pro 6000 | sm_120 | 交付卡，仅 M3 里程碑门（sm_120 的性能门在它上面判定） |
| H20 | sm_90 | 交付卡，仅 M3 里程碑门 |
| RTX 4090 | sm_89 | 兼容验证 + CI 副卡，M2 起参与 |

选 5090 而非 Pro 6000 作主力是**可用性优先**：两卡同 GB202 同 CC 同带宽（1,792 GB/s），编译器开发无差异，一块能独占的卡比一块要排队的强卡更值。代价是显存 32 vs 96 GB（对 M0–M3 不 binding）、SM 170 vs 188（调优表不可跨 SKU，M3 前须在交付卡重跑）、无 ECC（确定性门失败且不可复现时，先去带 ECC 的卡复验）。

### 5.2 AutoDL 阻塞详情

目标实例 **`pro-7869c9cb1eb3`**，当前处于**无卡模式**。要在上面配 venv、下模型缓存、做环境准备。

**当前状况**：

- 本会话**没有 autodl-gpu 工具**——无 MCP 连接器、无 CLI（`autodl` / `autodl-gpu` / `adl` 均未安装）、MCP 注册表搜索无结果。
- `~/.ssh/config` 里有两条 AutoDL 记录，**均已失效**（连接超时）：
  - `autodl-t2` → `region-42.seetacloud.com:11945`
  - `autodl-t3` → `region-41.seetacloud.com:26980`
- 失效原因几乎可以肯定是 **AutoDL 每次开机重新分配 host:port**，这两条是上次开机留下的。

**接手需要拿到的两样东西**：

1. **当前 SSH 连接命令**（从 AutoDL 控制台复制，形如 `ssh -p <新端口> root@region-XX.seetacloud.com`），拿到后更新 `~/.ssh/config`。
2. **这台实例的 GPU 型号**——决定目标 arch。无卡模式下 `nvidia-smi` 不可用，问控制台或开卡后确认。**这件事必须早问**：如果实例不是 5090，SPEC §2.2 的卡分工要相应调整。

### 5.3 无卡模式能做什么、不能做什么

这个区分很重要，能决定哪些活现在就能干完、哪些必须等开卡（省钱也省时间）：

**无卡模式可以做**（CPU 侧）：

- 建 venv、装依赖（含 torch——安装不需要 GPU）
- **下载模型权重到数据盘**（这正是无卡模式最划算的用途）
- **`nvcc -arch=sm_120 -ptx` 编译测试**——nvcc 是 CPU 侧编译器，**无 GPU 也能跑**，所以 SPEC M0-0 的编译检查项在这里就能完成
- NVRTC 编译同理（编译是库调用，不需要设备）
- 写代码、跑纯 CPU 的单元测试

**必须等开卡**：

- 确认 torch wheel 真的带 sm_120 SASS（而非静默 PTX JIT）
- 任何 kernel 执行、性能测量
- `ncu` 剖析（M1-7 的 bank conflict 门）
- `compute-sanitizer`

### 5.4 AutoDL 环境要点（写脚本时注意）

- **大文件放 `/root/autodl-tmp`**（数据盘），系统盘 `/root` 只有 ~30 GB，torch 一个就 2.5 GB+，很容易撑爆。
- HuggingFace 下载在国内需要镜像：`export HF_ENDPOINT=https://hf-mirror.com`；或用 AutoDL 自带的 `source /etc/network_turbo`。
- torch 选 **cu128 及以后的 wheel**——它同时包含 sm_89 / sm_90 / sm_120 的 SASS，三个目标 arch 通吃。
- CUDA Toolkit 需 **≥ 12.8**（sm_120 支持起点），且要完整 toolkit 而非仅驱动（SPEC 要 nvcc 作 NVRTC 的交叉验证）。

完整环境规范见 **SPEC §14**，那一节是 normative 的，验收报告要记录环境快照。

---

## 6. 下一步：M0 的第一批动作

M0 的定位是**先证明执行层天花板存在**——用 layout/流水全部硬编码的手构 IR 跑通 GEMM 到 cuBLAS 80%，之后编译器的每一步都在逼近一个已知可达的数字。这个排序是有意的，避免「编译器写完才发现模板不行」的整轮返工。**不要跳过 M0 直接写 DSL。**

建议顺序：

1. **解阻塞**：拿到 SSH 连接方式 + 确认 GPU 型号（§5.2）。
2. **搭环境**（无卡模式即可完成大部分）：按 SPEC §14 配好，产出 `bench/requirements.lock`。
3. **M0-0 检查项**：`nvcc -arch=sm_120` 与 NVRTC 各编一个最小 kernel（无卡模式可做）；开卡后补 torch SASS 确认、ncu 计数器权限、三个基线库（flash-attn / FlashInfer / vLLM）的 sm_120 可用性。
   - **基线可用性务必在 M0 确认**：M2/M3 的性能门全建立在它们之上，等到 M2 才发现跑不起来就晚了。任一不可用则按 SPEC §10.0 换 SDPA-flash 替补并记录原因。
4. **写模板库**（`mtl/templates/*.cuh` 五件套，~1.5k 行）：`common.cuh` / `mma.cuh` / `copy.cuh` / `ldsm.cuh` / `reduce.cuh`。移植来源见 SPEC §8，注意 §6 的约束——**禁止 include CUTLASS/CuTe，禁止任何 `#if __CUDA_ARCH__` 分支**。
5. **写 codegen + JIT + arch.py**，用硬编码 IR 打通 GEMM。
6. 跑 M0 验收（SPEC §10.1，六个核对项）。

---

## 7. 需要人来定的事

SPEC §13 的未决问题里，这三条需要决策者而非实现者：

1. **实例 GPU 型号**（§5.2）——如果不是 5090，卡分工要改。**最紧急**。
2. **H20 的 v0.1 GEMM 门槛 75% 是否可接受**，还是把 wgmma 从 M4 提前？取决于 H20 上 serving 的真实 prefill/decode 配比：decode 主导则 75% 无关紧要，长 prompt prefill 主导则值得提前。SPEC 的立场是**等 M3 拿到真实数据再定，不预先决策**。
3. **sm_120 块缩放 MMA（MXFP4/NVFP4）是否纳入量化路线**——它是 Blackwell 独有能力，但会引入架构分支，与「一条指令路径」原则冲突。要做须按 SPEC §6 走独立 header + codegen 择一 include。

两条实现者可自行决定（SPEC §13.1 / §13.2 已给倾向）：`T.gemm` 的 `policy` 默认值、silu-mul 是否做进 GEMM epilogue。

---

## 8. 接手者陷阱清单

按踩中概率排序：

1. **torch wheel 不带 sm_120 SASS**——最常见的 Blackwell 坑。表现有两种：直接报 `no kernel image available for execution on the device`，或者更阴险的**静默 PTX JIT**——不报错，但首次调用极慢、性能数据全部失真。M0-0 必须显式验证。
2. **AutoDL 每次开机 host:port 变**——SSH 配置会反复失效，别怀疑是网络问题。
3. **ncu 计数器权限**——GeForce 卡默认限制非 admin 访问，需设 `NVreg_RestrictProfilingToAdminUsers=0` 并重启。M1-7 完全依赖它，**在 M0 就验证**，别等到 M1 验收当天。
4. **AutoDL 系统盘撑爆**——venv 和模型都往 `/root/autodl-tmp` 放。
5. **勘察结论有时效**——TileLang 演进很快，DESIGN.md 附录 B 给了每条结论的出处文件，怀疑就去复核。
6. **vLLM 预占显存**——对比测试时 vLLM 默认按 `gpu_memory_utilization`（通常 0.9）预占，必须和 mini 的测量**分进程分时段**跑。
7. **验收门无豁免**——SPEC §10.0 规定 fail 只有两条路：修复后**重跑整套**（不许只重跑失败项），或书面修订 SPEC 并记入变更记录。别开「先过去以后补」的口子。
8. **范围蔓延**——SPEC §1.2 的「不做清单」是规范条文不是建议。新需求默认先进清单，评审后才可移出。

---

## 9. 一句话总结

设计已经收敛且有据可查，实现从零开始。**接手后第一件事是解 AutoDL 阻塞（拿 SSH 连接方式 + 确认 GPU 型号），第二件事是按 SPEC §14 搭环境并在无卡模式下把能做的 M0-0 检查做完，然后从模板库开始写 M0。**
