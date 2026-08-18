"""SPEC §10.0 的三套协议的唯一实现：性能测量、数值判定、确定性/Sanitizer。

三个里程碑的验收脚本都从这里取，保证「同一把尺子」——否则 M0 的 80% 与 M1 的
90% 不可比，跨里程碑的进展就失去意义。
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import platform
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]


# ===========================================================================
# 性能测量（SPEC §10.0「性能测量协议」）
# ===========================================================================
@dataclasses.dataclass
class Timing:
    p50: float          # 毫秒
    p90: float
    n: int

    def __repr__(self):
        return f"{self.p50:.4f}ms(P90 {self.p90:.4f})"


def bench(fn: Callable[[], Any], warmup: int = 20, iters: int = 100) -> Timing:
    """CUDA events 计时；20 次 warmup 后取 100 次的中位数，同时记录 P50/P90。"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    evs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
           for _ in range(iters)]
    for a, b in evs:
        a.record()
        fn()
        b.record()
    torch.cuda.synchronize()
    ts = sorted(a.elapsed_time(b) for a, b in evs)
    return Timing(p50=ts[len(ts) // 2], p90=ts[int(len(ts) * 0.9)], n=iters)


def compare(mine: Callable, base: Callable, warmup: int = 20, iters: int = 100):
    """背靠背测量：同进程、同 stream、同输入张量，消除时钟漂移的影响。"""
    tm = bench(mine, warmup, iters)
    tb = bench(base, warmup, iters)
    return tm, tb, (tb.p50 / tm.p50 if tm.p50 > 0 else 0.0)


def tflops(flop: float, ms: float) -> float:
    return flop / (ms * 1e-3) / 1e12


# ===========================================================================
# 数值判定（SPEC §9.4 / §10.0「数值判定协议」）
# ===========================================================================
#: 每类算子的 cos_sim 下限
COS_THRESHOLD = {"gemm": 0.999, "attention": 0.999, "norm": 0.9999,
                 "elementwise": 0.9999}


@dataclasses.dataclass
class NumResult:
    ok: bool
    cos: float
    max_abs: float
    rel: float
    detail: str = ""

    def __repr__(self):
        return (f"cos={self.cos:.6f} max_abs={self.max_abs:.4e} "
                f"rel={self.rel:.4e} {'OK' if self.ok else 'FAIL'}")


def numeric(got: torch.Tensor, ref_fp32: torch.Tensor, kind: str = "gemm",
            also_same_dtype: Optional[torch.Tensor] = None) -> NumResult:
    """与 torch fp32 参考比较；GEMM 类另加与 torch 同 dtype 结果的 assert_close。"""
    g = got.detach().float().flatten()
    r = ref_fp32.detach().float().flatten()
    cos = torch.nn.functional.cosine_similarity(g, r, dim=0).item()
    max_abs = (g - r).abs().max().item()
    denom = r.abs().max().item()
    rel = max_abs / denom if denom > 0 else max_abs
    ok = cos >= COS_THRESHOLD[kind] and not (
        torch.isnan(g).any() or torch.isinf(g).any())
    detail = ""
    if also_same_dtype is not None:
        try:
            torch.testing.assert_close(got, also_same_dtype, rtol=1e-2, atol=1e-2)
        except AssertionError as e:
            ok = False
            # 光说「和 torch 对不上」没法判断是谁错了：两个独立的低精度实现只是
            # 累加序不同，都会偏离 fp32 真值。把「各自离真值多远」「有多少元素越界」
            # 一并报出来，读报告的人才能区分「kernel 有 bug」与「判据紧过噪声底」。
            base = also_same_dtype.detach().float().flatten()
            d_mine = (g - r).abs()
            d_base = (base - r).abs()
            over = (got.detach().float() - also_same_dtype.detach().float()).abs() > (
                1e-2 + 1e-2 * also_same_dtype.detach().float().abs())
            detail = (
                f"与 torch 同 dtype 结果的 assert_close(rtol=1e-2, atol=1e-2) 失败："
                f"越界元素 {int(over.sum())}/{over.numel()}；"
                f"离 fp32 真值：mini max_abs={d_mine.max().item():.5f}，"
                f"torch max_abs={d_base.max().item():.5f}"
                f"（{'mini 更接近真值' if d_mine.max() <= d_base.max() else 'torch 更接近真值'}）"
                f"；{str(e)[:160]}")
    return NumResult(ok, cos, max_abs, rel, detail)


def determinism(fn: Callable[[], torch.Tensor], n: int = 5) -> bool:
    """同输入连跑 n 次，输出必须逐位相同。

    全部 kernel 无 atomics，此项理应免费成立；它抓的是未初始化内存与竞态。
    """
    ref = fn().clone()
    for _ in range(n - 1):
        cur = fn()
        if not torch.equal(ref, cur):
            return False
    return True


# ===========================================================================
# Sanitizer
# ===========================================================================
def compute_sanitizer(script: str, tool: str, args: Sequence[str] = (),
                      timeout: int = 1800) -> Dict[str, Any]:
    exe = os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin",
                       "compute-sanitizer")
    if not os.path.exists(exe):
        exe = "compute-sanitizer"
    cmd = [exe, f"--tool={tool}", "--error-exitcode=9", sys.executable, script, *args]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           cwd=str(ROOT))
    except FileNotFoundError:
        return dict(ok=False, reason="compute-sanitizer 不存在", tool=tool)
    except subprocess.TimeoutExpired:
        return dict(ok=False, reason=f"超时 {timeout}s", tool=tool)
    out = r.stdout + r.stderr
    tail = out[-4000:]
    # cuda-python 启动时用 cuGetProcAddress 逐个探测驱动里有无较新的符号，探不到
    # 是正常路径；但 memcheck 把每次失败的 CUDA API 调用都计为 error（实测一次启动
    # 30+ 条），足以淹没真正的信号。这里按内容剔除**这一类**探测，而不是用
    # `--report-api-errors no` 把所有 API 错误一起关掉——后者会连真的 launch 失败
    # 一起漏掉。
    probes = out.count("CUDA API call to cuGetProcAddress")
    if probes:
        n_err = 0
        for line in out.splitlines():
            if "ERROR SUMMARY:" in line:
                try:
                    n_err = int(line.split("ERROR SUMMARY:")[1].split()[0])
                except (IndexError, ValueError):
                    n_err = -1
        if n_err == probes:
            out += f"\n[protocol] 已剔除 {probes} 条 cuGetProcAddress 驱动探测；"\
                   f"其余错误 0 条\nERROR SUMMARY: 0 errors"
            tail = f"（已剔除 {probes} 条 cuGetProcAddress 驱动探测）" + tail[-2000:]
    # 两个工具的收尾格式不同：memcheck 打 "ERROR SUMMARY: N errors"，
    # racecheck 打 "RACECHECK SUMMARY: N hazards displayed (N errors, N warnings)"。
    # 只认前者会把干净的 racecheck 误判成失败。
    clean = ("ERROR SUMMARY: 0 errors" in out
             or "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)" in out)
    ok = clean if probes else (r.returncode == 0 and clean)
    return dict(ok=ok, tool=tool, returncode=r.returncode, tail=tail,
                api_probes_filtered=probes)


# ===========================================================================
# 环境快照（每份验收报告必带，SPEC §10.0）
# ===========================================================================
def _sh(cmd: Sequence[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=30).stdout.strip()
    except Exception:
        return ""


def env_snapshot() -> Dict[str, Any]:
    snap: Dict[str, Any] = dict(
        date=time.strftime("%Y-%m-%d %H:%M:%S"),
        host=platform.node(),
        os=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
    )
    try:
        snap["cuda_runtime"] = torch.version.cuda
        if torch.cuda.is_available():
            snap["gpu"] = torch.cuda.get_device_name(0)
            cc = torch.cuda.get_device_capability(0)
            snap["compute_capability"] = f"sm_{cc[0]}{cc[1]}"
            snap["torch_arch_list"] = torch.cuda.get_arch_list()
    except Exception as e:
        snap["gpu_error"] = str(e)
    snap["driver"] = _sh(["nvidia-smi", "--query-gpu=driver_version",
                          "--format=csv,noheader"])
    clocks = _sh(["nvidia-smi",
                  "--query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw,"
                  "clocks_throttle_reasons.active,persistence_mode",
                  "--format=csv,noheader"])
    snap["clocks"] = clocks
    snap["locked_clocks"] = _sh(["nvidia-smi", "--query-gpu=clocks.applications.gr",
                                 "--format=csv,noheader"])
    snap["nvcc"] = _sh(["nvcc", "--version"]).splitlines()[-1:] or [""]
    for pkg in ("flash_attn", "flashinfer", "vllm", "transformers", "cuda"):
        try:
            m = __import__(pkg)
            snap[f"pkg_{pkg}"] = getattr(m, "__version__", "?")
        except Exception:
            snap[f"pkg_{pkg}"] = None
    return snap


# ===========================================================================
# 报告（JSON + Markdown），SPEC §10.0：没有报告 = 没有验收
# ===========================================================================
@dataclasses.dataclass
class Check:
    id: str
    title: str
    passed: Optional[bool]        # None = 未执行（须给出 reason）
    detail: str = ""
    data: Dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def mark(self) -> str:
        return "✅ pass" if self.passed else ("❌ fail" if self.passed is False
                                             else "⏭️ 未执行")


class Report:
    def __init__(self, milestone: str):
        self.milestone = milestone
        self.checks: List[Check] = []
        self.tables: List[tuple] = []
        self.env = env_snapshot()
        self.t0 = time.time()

    def add(self, c: Check):
        self.checks.append(c)
        print(f"  [{c.mark}] {c.id} {c.title}"
              + (f"  — {c.detail}" if c.detail else ""))
        return c

    def table(self, title: str, header: Sequence[str], rows: Sequence[Sequence]):
        self.tables.append((title, list(header), [list(r) for r in rows]))

    @property
    def all_passed(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)

    def write(self, outdir: pathlib.Path = ROOT / "reports") -> pathlib.Path:
        outdir.mkdir(parents=True, exist_ok=True)
        gpu = (self.env.get("gpu") or "nogpu").replace(" ", "_")
        stamp = time.strftime("%Y%m%d_%H%M")
        base = outdir / f"{self.milestone}_{stamp}_{gpu}"
        payload = dict(milestone=self.milestone, env=self.env,
                       elapsed_s=round(time.time() - self.t0, 1),
                       all_passed=self.all_passed,
                       checks=[dataclasses.asdict(c) for c in self.checks],
                       tables=[dict(title=t, header=h, rows=r)
                               for t, h, r in self.tables])
        base.with_suffix(".json").write_text(json.dumps(payload, indent=1,
                                                        ensure_ascii=False))
        base.with_suffix(".md").write_text(self._markdown())
        return base

    def _markdown(self) -> str:
        e = self.env
        L = [f"# {self.milestone} 验收报告", "",
             "| | |", "|---|---|",
             f"| 日期 | {e['date']} |",
             f"| GPU | **{e.get('gpu', '—')}**（{e.get('compute_capability', '—')}） |",
             f"| 驱动 / CUDA | {e.get('driver', '—')} / {e.get('cuda_runtime', '—')} |",
             f"| torch | {e.get('torch')} |",
             f"| 基线库 | flash-attn {e.get('pkg_flash_attn')} · "
             f"FlashInfer {e.get('pkg_flashinfer')} · vLLM {e.get('pkg_vllm')} |",
             f"| 时钟快照 | `{e.get('clocks', '')}` |",
             f"| 锁频 | {e.get('locked_clocks') or '未锁'} |",
             f"| 耗时 | {round(time.time() - self.t0, 1)} s |",
             "",
             f"**结论：{'全项通过' if self.all_passed else '未通过'}**"
             f"（{sum(1 for c in self.checks if c.passed)}/{len(self.checks)}）",
             "", "## 核对项", "", "| # | 核对项 | 判定 | 说明 |", "|---|---|---|---|"]
        for c in self.checks:
            L.append(f"| {c.id} | {c.title} | {c.mark} | {c.detail} |")
        for title, header, rows in self.tables:
            L += ["", f"## {title}", "",
                  "| " + " | ".join(header) + " |",
                  "|" + "---|" * len(header)]
            for r in rows:
                L.append("| " + " | ".join(str(x) for x in r) + " |")
        L += ["", "---", "",
              "> 本报告由 `accept/` 一键脚本生成（SPEC §10.0：报告入库是验收动作的"
              "一部分——没有报告 = 没有验收）。任何 fail 只有两条路：修复后**重跑"
              "整个脚本**，或书面修订 SPEC 并记入 §15。"]
        return "\n".join(L) + "\n"


# ===========================================================================
# ncu：shared memory bank conflict（M1-7 的测量手段）
# ===========================================================================
NCU_METRICS = [
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
]


def ncu_bank_conflicts(script: str, args: Sequence[str] = (),
                       kernel_filter: str = "", timeout: int = 1800) -> Dict[str, Any]:
    """跑 ncu 取 shared 访问的冲突数与 wavefront 数，返回冲突占比。

    GeForce 卡默认限制非 admin 访问性能计数器；失败时把 ncu 的原话带回报告，
    这样「M1-7 没测成」与「M1-7 没达标」在报告里是两件不同的事（SPEC §14.3）。
    """
    exe = os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "ncu")
    if not os.path.exists(exe):
        exe = "ncu"
    cmd = [exe, "--csv", "--target-processes", "all", "--metrics",
           ",".join(NCU_METRICS)]
    if kernel_filter:
        cmd += ["--kernel-name", kernel_filter]
    cmd += [sys.executable, script, *args]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           cwd=str(ROOT))
    except FileNotFoundError:
        return dict(ok=False, reason="ncu 不存在（CUDA toolkit 未装全？）")
    except subprocess.TimeoutExpired:
        return dict(ok=False, reason=f"ncu 超时 {timeout}s")
    out = r.stdout + r.stderr
    if "ERR_NVGPUCTRPERM" in out or "insufficient permission" in out.lower():
        return dict(ok=False, permission=True, reason=(
            "ncu 无权访问性能计数器。GeForce 卡默认限制非 admin 访问，需设内核模块"
            "参数 NVreg_RestrictProfilingToAdminUsers=0 并重启，或以 root 运行"
            "（SPEC §14.3）。"), tail=out[-1500:])
    import csv as _csv
    import io as _io
    sums: Dict[str, float] = {}
    for line in out.splitlines():
        if not line.startswith('"'):
            continue
        try:
            row = next(_csv.reader(_io.StringIO(line)))
        except Exception:
            continue
        if len(row) < 3:
            continue
        name, val = row[-3], row[-1]
        if name in NCU_METRICS:
            try:
                sums[name] = sums.get(name, 0.0) + float(val.replace(",", ""))
            except ValueError:
                pass
    if not sums:
        return dict(ok=False, reason="未能从 ncu 输出解析出计数器", tail=out[-1500:])
    conf = sums.get(NCU_METRICS[0], 0) + sums.get(NCU_METRICS[1], 0)
    wave = sums.get(NCU_METRICS[2], 0) + sums.get(NCU_METRICS[3], 0)
    ratio = conf / wave if wave else 0.0
    return dict(ok=True, conflicts=conf, wavefronts=wave, ratio=ratio)
