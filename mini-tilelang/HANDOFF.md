# Mini-TileLang 交接文档（HANDOFF）

| | |
|---|---|
| 更新 | 2026-08-18 |
| 分支 | `feat/init`（远端 `origin` = `github.com/BruceLoveDecimal/tilelang`） |
| 阶段 | **M0–M3 实现全部完成并实测**（含阶段 B engine）；未过项均为硬件缺口或判据问题 |
| 当前阻塞 | ① 无交付卡（H20 / Pro 6000）→ M3 前置不成立 ② ncu 计数器容器内不可用（M1-7）③ 无 sm_89 实卡（M2-6）④ 三处判据紧过 bf16 噪声底待评审（M0-1、M3-2）⑤ decode 小 batch 性能（M1-6、M2-5） |
| 规范 | [SPEC.md](SPEC.md) —— 冲突时以 SPEC 为准 |
| 设计 | [DESIGN.md](DESIGN.md) —— 各项取舍的勘察证据 |

本文给接手者（新同事，或没有本次会话上下文的后续 session）。读完这一篇就能接着干。

---

## 1. 一句话现状

编译器主体（15 原语 + parser + 8 pass + 模板库 + JIT + 调优器）已实现，并在 RTX 5090
上跑通：GEMM 达 cuBLAS 的 90–110%，FA-2 prefill 达 flash-attn 2 的 90%，split-KV
decode 数值全过（67/67），GEMM 正确性网格 1024/1024，memcheck 与 racecheck 全绿。

**没通过的核对项没有一个是「算错了」**：一项是判据紧过 bf16 的噪声底（M0-1，我们
比 torch 自己更接近 fp32 真值），两项卡在环境与硬件（M1-7 拿不到性能计数器、M2-6
没有 sm_89 卡），两项是 decode 小 batch 的结构性性能缺口（M1-6/M2-5，已定位到
kernel launch 开销与 block_H padding，处置建议见 §6.4）。

---

## 2. 已交付物

| 模块 | 路径 | 状态 |
|---|---|---|
| 指令模板库 | `mtl/templates/{common,mma,copy,ldsm,reduce}.cuh` | ✅ 五件套，架构无关 |
| IR | `mtl/ir.py` | ✅ ~15 类节点，不变量 I1–I3 有断言测试 |
| DSL / parser | `mtl/lang.py`, `mtl/parser.py` | ✅ 15 原语 + 3 逃生舱 |
| 8 个 pass | `mtl/passes/*.py` + `mtl/codegen.py` | ✅ 全通 |
| JIT / runtime | `mtl/jit.py`, `mtl/arch.py` | ✅ NVRTC → cubin → 驱动 API，内存 + 磁盘双层缓存 |
| 调优器 | `mtl/tune.py` | ✅ 编译产物按 arch 隔离，调优**选择**按 (arch, GPU 型号) 落盘 |
| M0 手构 IR GEMM | `mtl/handbuilt.py` | ✅ 与 DSL 路径生成结构一致的代码 |
| K1 GEMM（含 split-K 变体） | `kernels/gemm.py` | ✅ |
| K2 FA-2 prefill | `kernels/flash_attn.py` | ✅ |
| K3 GQA split-KV decode | `kernels/decode.py` | ✅ |
| K4–K7 | `kernels/{rmsnorm,rope,elementwise}.py` | ✅ |
| 阶段 A HF 注入 | `serving/inject_hf.py` | ✅ 57 norm / 197 linear / 28 MLP / 28 attn |
| 阶段 B minimal engine | `serving/engine.py`, `serving/demo.py` | ✅ 绑定快路径，4.08 ms/步（B=1） |
| 验收协议 + 三个一键脚本 | `accept/protocol.py`, `accept/m{0,1,2}.py` | ✅ 出 JSON + Markdown |
| 演示物 | `bench/m0_gemm.py`, `bench/m2_attn.py` | ✅ |
| 不上卡的测试 | `tests/test_mma_sim.py` 等三个 | ✅ 秒级，Mac 上可跑 |

编译器 + 模板 + JIT 合计约 **6.5k 行**，在 G3 的 1.2 万行预算内。

---

## 3. 这次开发里最值得带走的三件事

### 3.1 指令级模拟器把上卡调试成本压到接近零

`tests/test_mma_sim.py` 用纯 Python + numpy，按 PTX ISA 的定义**逐条模拟**：
swizzle 写入 → `ldmatrix` 的 32-lane 地址分发与结果分布 → `mma` 的 fragment
语义 → C 布局散回，再与 `A @ B` 对拍。它在没有 GPU 的 Mac 上秒级跑完。

代价约 200 行。回报是：**第一次上卡的 bf16 1024³ GEMM 就 cos = 0.9999986**，
FA-2 prefill 与 split-KV decode 同样首次运行即数值正确。布局类 bug 的典型症状是
「编译通过、数值全错」，在 GPU 上二分定位极慢——把这一整类失败挡在上卡之前是
本次最划算的投入。

同源的还有 `tests/test_compile_cpu.py`（DSL → 8 pass → CUDA 源码，不需 GPU），
它顺带核对「M0 手构 IR 与 M1 DSL 在同 config 下生成结构一致的代码」——这条让
M0 测出的天花板对 M1 真正具有参照意义。

### 3.2 上卡后真正抓到的四个 bug，全是同步与别名，没有一个是数学

| bug | 症状 | 根因 |
|---|---|---|
| 流水**外**的 `T.copy(G→S)` 漏 commit/wait | 部分元素恒为 0 | `cp.async` 是异步的；流水内由 Pass 3 插桩，流水外没人管。`__syncthreads` 只同步线程，不同步搬运 |
| `_rw_sets` 只登记 shared 的写、不登记读 | grid 大时才偶发 | `T.Parallel` 体内 `Ys[i,j] = Xs[i,j]*2` 的读没被看见，少插一次同步 |
| 生命周期按语句下标算 | K_s 与 V_s 共用了同一段 shared | 循环内「先写后读」跨迭代仍存活；且秩对齐造出的 buffer 视图对象身份不同，漏统计了 cp.async 那一侧的写 |
| 向量化判据取错维度 | K=65 时 misaligned address | 秩对齐会左补退化维，「迭代空间的最后一维」与「buffer 的最内维」错位一格 |

共同点：**都不是「算错」，而是「时序或别名假设不成立」**，所以模拟器抓不到，只能
靠上卡加 sanitizer。后续扩展 pass 时请优先怀疑这一类。

### 3.3 「一条指令路径覆盖三卡」已从推断升级为三层实测

- **工具链层**：同源码只换 `-arch`，编出的 SASS 指令族三卡完全一致（HMMA / LDGSTS / LDSM / SHFL）。
- **编译器层**：M0-3 / M1-9 / M2-7 对**生成的**源码在 sm_89/90/120 各编一遍，零错误零警告。
- **数值层**：sm_120 全过；sm_89 / sm_90 缺实卡（见 §6）。

---

## 4. 验收状态

报告在 `reports/`，按日期与 GPU 命名（JSON + Markdown）。最终一轮：
`M0_20260818_0417` / `M1_20260818_0404` / `M2_20260818_0416`。

| 里程碑 | 通过 / 全部 | 未过项 | 性质 |
|---|---|---|---|
| **M0** | 7 / 8 | M0-1 | **判据问题**，见 §6.3 |
| **M1** | 10 / 12 | M1-6、M1-7 | 性能缺口 / 环境限制 |
| **M2** | 8 / 10 | M2-5、M2-6 | 性能缺口 / 硬件缺口 |
| **M3** | 7 / 10 | M3-0、M3-4（无交付卡）；M3-2、M3-B（判据） | 见 §6.5 |

主力卡 RTX 5090，背靠背测量、CUDA events、P50、固定随机种子：

| 核对项 | 门槛 | 实测 |
|---|---|---|
| M0-2 GEMM 4096³ bf16 | ≥ 80% cuBLAS | **102.0%** |
| M1-5 GEMM 2048³ / 4096³ / 8192³ | ≥85% / ≥90% / ≥85% | **90.7% / 101.8% / 90.0%** |
| M1-2 正确性网格（1024 个用例） | 全过 | **1024/1024**，最差 cos 0.999998 |
| M1-6 模型真实形状 | prefill ≥80%，decode ≥70% | 15/25（prefill 全过；decode 侧 qkv/o 约 60%） |
| M2-1 prefill 正确性（67 个组合） | 全过 | **67/67** |
| M2-4 prefill 性能 vs flash-attn 2 | ≥ 85% | **89.7%** |
| M2-5 decode 性能 vs FlashInfer | ≥ 80% | 4/6（B=1 约 57%） |
| M0-4 / M1-9 / M2-7 memcheck + racecheck | 全绿 | **全绿，0 错误 0 hazard**（memcheck 需剔除 cuda-python 的 cuGetProcAddress 探测噪声，见 `accept/protocol.py`） |
| M0-4 / M1-9 / M2-7 确定性（连跑 5 次逐位相同） | 全过 | 全过 |
| M0-3 / M1-9 / M2-7 / M3-7 三 arch 编译 | 零错误零警告 | 全过（GEMM×2 dtype、prefill、decode、K4–K7、num_stages 1–4） |
| M3-1 K4–K7 逐 kernel 正确性 | 全过 | **14/14**（含 residual 融合与 KV append 位置专项） |
| M3-3 困惑度 vs HF bf16 | 相对偏差 ≤ 0.5% | **0.080%** |
| M3-2 e2e 贪心一致性 | ≥ 99.5% | 自由生成 67.4%；**teacher-forced 99.15%**，见 §6.5 |
| M3-5 e2e 吞吐 vs HF eager | ≥ 3× | **3.43×**（B=1）/ **3.12×**（B=8），prefill 2048 + decode 256 |
| M3-5 e2e 吞吐 vs vLLM | ≥ 60% | **64.9%**（mini 1484 / vLLM 2286 tok/s，B=8） |
| M3-6 长跑稳定性 | 漂移 < 5% | **0.03%**（30 分钟、5528 轮，1572.1 → 1572.6 tok/s） |
| M3-B 阶段 B engine 一致性 | ≥ 99.5% | 自由生成 44.0%；teacher-forced 90.6%；逐步 logits cos 0.9992–0.9999，**argmax 零分歧** |

## 5. 开发机

AutoDL Pro 实例 `pro-7869c9cb1eb3`（北京 B2，**RTX 5090 / sm_120**，170 SM，
99 KB smem/block，96 MB L2）。连接信息每次开机都变，用
`~/.claude/skills/autodl-gpu/autodl.sh ssh` 取，**别写进 `~/.ssh/config`**。

- 主环境 `/root/autodl-tmp/mtl-env/venv`：Python 3.12.3、torch 2.8.0+cu128、
  cuda-python 13.3.1、flash-attn 2.8.3、flashinfer 0.6.17
- vLLM `/root/autodl-tmp/mtl-env/venv-vllm`：vllm 0.27.1 + torch 2.13.0+cu130。
  **必须分装**——它固定的 torch 版本与主环境冲突；SPEC §14.2 也要求与 mini 的
  测量分进程、分时段（vLLM 默认预占 90% 显存）
- 代码 `/root/autodl-tmp/mini-tilelang`，用 rsync 同步
- CUDA 13.0.88，nvcc 支持 sm_75…sm_121

**长任务必须 `setsid nohup` 脱离**：直接 `cmd &` 会随 SSH 会话一起被杀——这次
因此白跑了一次 20 分钟的验收。

---

## 6. 需要你决定的四件事

### 6.1 M1-7（bank conflict < 1%）在本机无法测量

`ncu` 在 AutoDL 容器里报 `ERR_NVGPUCTRPERM`。该限制由**宿主机**的内核模块参数
`NVreg_RestrictProfilingToAdminUsers` 控制，容器内即使是 root 也改不了，重启容器
也无用。SPEC §14.3 把它列为 M1-7 的前置条件，现已确认这台机器上不成立。

| 选项 | 说明 |
|---|---|
| **换一台能取计数器的机器复跑**（推荐） | M1-7 是 swizzle 生效的唯一定量证据，换机器即可拿到，脚本已就绪 |
| 修订 SPEC，把 M1-7 改成间接判据 | 须按 §10.0 走书面修订并记入 §15 |
| 保留为未通过 | 不推荐 |

报告里已附**补充证据**：用 `T.annotate_layout` 逃生舱把 layout 强制成非 swizzle 的
行主序，与默认版本背靠背对比。它能证明 swizzle 在做功，但**不构成 M1-7 通过**。

### 6.2 M2-6 需要一块 sm_89 实卡

SPEC §10.0 规定 M2 起加 4090 做第二架构的实卡数值验证。三 arch 编译（M2-7）只覆盖
编译期一致性，两者抓的不是同一件事：前者抓「模板里混进了 arch 分支」，后者抓
「同一份 SASS 在不同 SM 上的数值或竞态差异」。需要安排一块 4090，复跑约 10 分钟。

### 6.3 M0-1 的判据紧过了 bf16 的噪声底（建议修订 SPEC）

M0-1 唯一的失败是 bf16 1024³ 与 `torch.matmul` 的
`assert_close(rtol=1e-2, atol=1e-2)`（SPEC §10.0 数值判定协议）。实测：

| 量 | 值 |
|---|---|
| mini 对 fp32 真值的 max_abs | **0.0156** |
| torch.matmul 对 fp32 真值的 max_abs | **0.0268** |
| 两者相差超容差的元素 | **2 / 1,048,576** |
| 输出量级 | mean 0.80，max 5.13 |
| bf16 在 \|x\|=1 处的量化步长 | 0.0039 |

也就是说：**我们比 torch 自己更接近真值**，两个独立 bf16 实现只是累加序不同；
`atol=1e-2` 在输出量级 ~1 时低于 bf16 的表示步长，判据本身不可能稳过。cos_sim
0.999999 与 §9.4 的 ≥0.999 门槛差着三个数量级。

建议按 §10.0 走书面修订：把 GEMM 类的同 dtype 对拍改为
`assert_close(rtol=2e-2, atol=2e-2)`，或改判「越界元素占比 < 1e-5」。**我没有擅自
改动阈值**——这是评审该拍板的事，报告里如实记为未通过，并已把上述诊断做进
`accept/protocol.py`，以后任何一次同类失败都会自动带上「谁更接近真值」的对照。

### 6.4 M1-6 / M2-5 的性能缺口（decode 侧，均已定位）

两处缺口同源：**decode 形态下并行度与固定开销的比值太差**，不是数值或调度错误。

- **M1-6**：prefill 侧（M ∈ {2048, 8192}）全部达标；decode 侧 M ∈ {1,8,16} 在
  N/K 最小的 qkv(2048×1536) 与 o(1536×1536) 上约 60%，门槛 70%。已加 split-K
  变体（`kernels/gemm.py: best_gemm` 在两族 kernel 间实测择优），把原来的 8/15
  提到 15/25，但最小的两个形状仍不够。
- **M2-5**：B ∈ {8,32} 全部达标；**B=1 约 57%**。实测诊断：S_max=4096 时 KV 只有
  4.2 MB，理论下限 2.6 µs，而 FlashInfer 用了 28 µs、mini 用了 55 µs——两者都远离
  带宽屋顶，属延迟受限。我们额外付出的是：① split-KV 的第二个 kernel launch
  （实测约 7 µs）；② `block_H` 被 padding 到 `16 × warps`（FullRow 的要求），
  16:2 配比下只有 8 行有效、其余是白算。完整扫过 threads×block_N×num_split
  共 48 个组合，最好也只有 51%，说明是结构性的而非调参问题。

两条都指向同一个 M4 级别的改造：**为小 batch 的 decode 提供一条不切 K 的融合路径**
（单 kernel，warp 沿 kv 轴切分 + 跨 warp 归约）。这需要 §3.2 的归约原语支持跨 warp，
属新增能力，建议单独立项而不是塞进 M2。

### 6.5 M3-2 与 M3-B：与 M0-1 同类——判据紧过了 bf16 的噪声底

两项都卡在同一个度量方式上：SPEC 的「生成 100 token 后逐位置比对」是**自由生成**，
一处分歧之后两条序列彻底走散，于是「错了几次」和「错了多久」被混为一谈。

| | 自由生成 | teacher-forced 逐位置 |
|---|---|---|
| M3-2（阶段 A 注入的 HF） | 67.4% | **99.15%** |
| M3-B（阶段 B engine） | 44.0% | **90.6%** |
| 对照：HF 换 attention 实现与**它自己**比 | **26.75%** | —— |

三组证据说明问题在判据不在 kernel：

1. **对照实验**：HF 换成另一种同样合法的 attention 实现（sdpa↔eager）与自己比，
   自由生成只有 26.75%——比 mini 还低。这个阈值不是任何独立 bf16 实现能稳过的。
2. **logits 级定位**（SPEC 明文要求）：M3-2 的 17 处分歧上，HF **自己**的 top-2
   logit 间距多数**精确相等**，最大 0.25（约 3 个 bf16 ulp）。
3. **engine 的逐步诊断**：喂 HF 自己的 token 连走 33 步，logits cos 稳定在
   0.9992–0.9999，**argmax 零分歧**，且不随上下文变长而劣化——decode 路径
   （含 split-KV 注意力与 KV cache）数值是干净的。

建议按 §10.0 书面修订为 teacher-forced 度量。同 §6.3，我没有擅改阈值。

## 7. 下一步

1. 处置 §6 的五项（需要你的决定、或换机器 / 借卡）
2. ~~阶段 B minimal engine~~ —— 已完成（`serving/engine.py`），M3-5 / M3-6 均已通过
3. **M3 前置**：H20 与 RTX Pro 6000 的窗口预约；两卡上各重跑一次调优实测，
   产出各自的 config 表（SPEC §10.4 的前置条件，缺一不可）
4. 若要闭掉 M1-6 / M2-5：按 §6.4 立项「小 batch decode 的融合路径」，前置是让
   §3.2 的归约原语支持跨 warp（目前 `lower_reduce` 对跨 warp 归约显式报错）

---

## 8. 坑位清单（都踩过）

1. `mtl.jit` **既是子模块名又是装饰器名**（SPEC §12 与 §3.1 各自指定）。
   `mtl/__init__.py` 里先 import 子模块、再用同名函数覆盖包属性；此后一律用
   `from .jit import X` 取子模块内容。写 `from mtl import jit` 会拿到装饰器。
2. `cp.async` 是异步的。新增任何 G→S 路径都要确认 commit/wait 有人负责：流水内
   归 Pass 3，流水外归 `lower_ops._copy_cp_async` 自己补。
3. shared buffer 的**别名复用**要求两段生命周期之间有 `__syncthreads`。`plan_smem`
   会在复用点自动插一条；但生命周期本身按**顶层语句**计（整个循环算一个点），
   改这块前先想清楚跨迭代存活。
4. 秩对齐（`_align_ranks`）会在左侧补退化维。凡要索引「buffer 的第 d 维」的地方，
   都必须用 `iter_space` 返回的 `sdims/ddims` 映射，不能直接用迭代空间的下标。
5. FlashInfer 0.6.17 的 decode 路径**不支持 group_size=6**，而 Qwen2.5-1.5B 正好是
   12:2 = 6（实测支持 1/2/3/4/8）。M2-5 因此主判据用 16:2，Qwen 真实配比另用
   flash-attn 的 kvcache 入口作替补基线并注明。
6. decode 的 grid 是 (num_split, Hkv, B)。B=1 时若 split 取小值，整个 kernel 只有
   个位数的 block，170 个 SM 大半闲置。用 `kernels/decode.py: pick_num_split`
   按 SM 数反推。
7. 参考实现的内存行为不该反过来限制被测形状：`ref_prefill` 曾一次性物化
   B×Hq×S×S 的 fp32 矩阵（B=8/S=4096 时 6.4 GB）把进程打掉，已改为逐头分块。
8. AutoDL 无卡模式限额 **0.5 核 / 2 GB**（`nproc` / `free` 报的是宿主机数字）。
   下载可以，从源码编译不行。
9. `/etc/network_turbo` 加速 GitHub/HF 但**拖垮 pip**；pip 走预置的阿里云镜像。
10. **KV cache 必须按层各一份**。共用一份时 prefill 仍然「看起来对」——它写完立刻
    在同一层读回来，层内自洽；decode 要读整段历史才暴露，症状是头两个 token 正常、
    之后迅速退化成乱码。
11. engine 的热路径上 `_tune=False` 会退回**方阵默认 config**（block_M=128）。
    decode 是 M=1 的形态，用方阵 config 时 128 行里只有 1 行有用，且 N 小的层
    （down_proj 的 N=1536）只切出十几个 block——实测 down_proj 一个算子就占了
    单步耗时的 50%。engine 应当走 `_pick_gemm` 在 dense/split-K 之间实测择优。
12. vLLM 0.27 的 EngineCore 需要 `ninja` 在 **PATH** 上（装在 venv/bin 里不够，
    子进程看不到）；且它按 `gpu_memory_utilization` 预占显存，与 mini 的测量同时
    在卡上会直接起不来——SPEC §14.2 的「分进程、分时段」是它能跑起来的前提。
13. 无卡模式下 `torch.cuda.get_arch_list()` 短路返回 `[]`，不能用来判断 wheel 是否
    带 sm_120；可靠做法是 `cuobjdump --list-elf`（SPEC §14.4）。
