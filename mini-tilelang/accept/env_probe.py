"""M0-0 环境探测与三 arch 编译检查（SPEC §10.1 / §14）。

产出 JSON + Markdown 快照，供验收报告与 bench/requirements.lock 使用。
无卡模式下可运行：需要 GPU 的项会标记为 skipped 而非 fail。

    python accept/env_probe.py --out reports/
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

# SPEC §2.2 的三个部署目标。
TARGET_ARCHS = ("sm_89", "sm_90", "sm_120")

# SPEC §2.2 共同指令子集的最小可编译样本：cp.async + ldmatrix(+trans) +
# mma.sync.m16n8k16(bf16→fp32) + warp shuffle。三个 arch 上都必须编得过，
# 且不得含任何 arch 分支——这是「一条指令路径」的可机械检查形式（SPEC §6）。
#
# 注意：不 include <cstdint>。NVRTC 不带 C++ 标准库头，实测三个 arch 全部
# catastrophic error；定宽类型改为自定义别名。<cuda_bf16.h> 则可用，前提是
# 给出 -I<cuda>/include。
ISA_PROBE_SRC = r"""
#include <cuda_bf16.h>

typedef unsigned int   u32_;
typedef unsigned char  u8_;

__global__ void isa_probe(const __nv_bfloat16* __restrict__ g,
                          float* __restrict__ out) {
  extern __shared__ __align__(16) u8_ smem[];
  const u32_ s_addr = static_cast<u32_>(__cvta_generic_to_shared(smem));

  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s_addr),
               "l"(g + threadIdx.x * 8));
  asm volatile("cp.async.commit_group;\n" ::);
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();

  u32_ a[4], b[2];
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(s_addr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(b[0]), "=r"(b[1])
               : "r"(s_addr));

  float c[4] = {0.f, 0.f, 0.f, 0.f};
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));

  float v = c[0];
  for (int off = 16; off > 0; off >>= 1)
    v += __shfl_xor_sync(0xffffffff, v, off);
  out[threadIdx.x] = v;
}
"""

# 期望在 SASS 里出现的指令族：张量核、cp.async、ldmatrix、shuffle。
EXPECTED_SASS = {"HMMA": "mma.sync", "LDGSTS": "cp.async", "LDSM": "ldmatrix", "SHFL": "shuffle"}


def _run(cmd: list[str] | str, **kw) -> tuple[int, str]:
    """跑一条命令，返回 (returncode, stdout+stderr)。找不到可执行文件不抛异常。"""
    try:
        p = subprocess.run(
            cmd,
            shell=isinstance(cmd, str),
            capture_output=True,
            text=True,
            timeout=kw.pop("timeout", 120),
            **kw,
        )
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except (OSError, subprocess.SubprocessError) as e:
        # 无卡模式下 nvidia-smi 存在但不可执行，抛的是 PermissionError。
        return 127, f"{type(e).__name__}: {e}"


def cuda_home() -> Path:
    for c in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if c and (Path(c) / "include" / "cuda_bf16.h").exists():
            return Path(c)
    nvcc = shutil.which("nvcc")
    if nvcc:
        return Path(nvcc).resolve().parent.parent
    return Path("/usr/local/cuda")


# --------------------------------------------------------------------------
# 环境事实收集
# --------------------------------------------------------------------------


def probe_host() -> dict:
    rc, uname = _run(["uname", "-r"])
    info = {
        "platform": platform.platform(),
        "kernel": uname.strip() if rc == 0 else None,
        "python": sys.version.split()[0],
        "python_exe": sys.executable,
        "cpu_count": os.cpu_count(),
    }
    try:
        osr = dict(
            line.split("=", 1)
            for line in Path("/etc/os-release").read_text().splitlines()
            if "=" in line
        )
        info["os"] = osr.get("PRETTY_NAME", "").strip('"')
    except OSError:
        info["os"] = None
    rc, out = _run(["free", "-g"])
    if rc == 0:
        m = re.search(r"Mem:\s+(\d+)", out)
        info["mem_gb"] = int(m.group(1)) if m else None
    rc, out = _run(["df", "-BG", "--output=size,avail", "/"])
    if rc == 0 and len(out.splitlines()) > 1:
        parts = out.splitlines()[1].split()
        info["disk_root"] = {"size": parts[0], "avail": parts[1]}
    return info


def probe_driver_gpu() -> dict:
    """驱动与 GPU。无卡模式下 nvidia-smi 不可用，属预期，标 available=False。"""
    d: dict = {"driver_version": None, "gpus": [], "available": False}
    try:
        txt = Path("/proc/driver/nvidia/version").read_text()
        m = re.search(r"Kernel Module\s+([\d.]+)", txt)
        d["driver_version"] = m.group(1) if m else txt.splitlines()[0]
    except OSError:
        pass
    rc, out = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,compute_cap,memory.total,driver_version",
            "--format=csv,noheader",
        ]
    )
    if rc == 0 and out.strip():
        d["available"] = True
        for line in out.strip().splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) >= 4:
                d["gpus"].append(
                    {"name": f[0], "compute_cap": f[1], "memory": f[2], "driver": f[3]}
                )
    else:
        d["note"] = "nvidia-smi 不可用（无卡模式属预期）"
    return d


def probe_cuda_toolkit() -> dict:
    ch = cuda_home()
    d: dict = {"cuda_home": str(ch)}
    nvcc = ch / "bin" / "nvcc"
    nvcc_path = str(nvcc) if nvcc.exists() else shutil.which("nvcc")
    d["nvcc_path"] = nvcc_path
    if nvcc_path:
        rc, out = _run([nvcc_path, "--version"])
        m = re.search(r"release ([\d.]+), V([\d.]+)", out)
        d["nvcc_version"] = m.group(2) if m else None
        rc, out = _run([nvcc_path, "--list-gpu-code"])
        d["nvcc_supported_sm"] = out.split() if rc == 0 else []
        d["targets_supported"] = {
            a: (a in d["nvcc_supported_sm"]) for a in TARGET_ARCHS
        }
    d["nvrtc_version"] = _nvrtc_version(ch)
    for tool in ("ncu", "compute-sanitizer", "nsys", "cuobjdump"):
        p = ch / "bin" / tool
        d[f"has_{tool.replace('-', '_')}"] = p.exists() or shutil.which(tool) is not None
    return d


def _load_nvrtc(ch: Path):
    for cand in (
        ch / "lib64" / "libnvrtc.so",
        Path("libnvrtc.so.13"),
        Path("libnvrtc.so.12"),
        Path("libnvrtc.so"),
    ):
        try:
            return ctypes.CDLL(str(cand))
        except OSError:
            continue
    return None


def _nvrtc_version(ch: Path) -> str | None:
    lib = _load_nvrtc(ch)
    if lib is None:
        return None
    major, minor = ctypes.c_int(), ctypes.c_int()
    if lib.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor)) != 0:
        return None
    return f"{major.value}.{minor.value}"


# --------------------------------------------------------------------------
# 三 arch 编译检查（M0-0 / M0-3 的核心）
# --------------------------------------------------------------------------


def check_nvcc_three_arch(ch: Path) -> dict:
    """nvcc 编译 ISA 探针到 cubin，并从 SASS 确认指令族真的落地。"""
    nvcc = shutil.which("nvcc") or str(ch / "bin" / "nvcc")
    cuobjdump = shutil.which("cuobjdump") or str(ch / "bin" / "cuobjdump")
    res: dict = {"compiler": "nvcc", "archs": {}}
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "isa_probe.cu"
        src.write_text(ISA_PROBE_SRC)
        for arch in TARGET_ARCHS:
            cubin = Path(td) / f"probe_{arch}.cubin"
            rc, out = _run([nvcc, f"-arch={arch}", "-cubin", "-o", str(cubin), str(src)])
            entry: dict = {"ok": rc == 0}
            if rc == 0:
                entry["cubin_bytes"] = cubin.stat().st_size
                rc2, sass = _run([cuobjdump, "-sass", str(cubin)])
                fams = sorted(
                    {
                        m.split(".")[0]
                        for m in re.findall(r"\b(?:HMMA|OMMA|BMMA|LDSM|LDGSTS|SHFL)[.\w]*", sass)
                    }
                )
                entry["sass_families"] = fams
                entry["sass_complete"] = all(k in fams for k in EXPECTED_SASS)
            else:
                entry["error"] = out.strip()[:600]
            res["archs"][arch] = entry
    res["ok"] = all(a.get("ok") and a.get("sass_complete") for a in res["archs"].values())
    return res


def check_nvrtc_three_arch(ch: Path) -> dict:
    """NVRTC（SPEC §7 首选编译器）编译同一份源码到 cubin。

    走 ctypes 直调，避免依赖 cuda-python 是否装好。
    """
    res: dict = {"compiler": "nvrtc", "archs": {}}
    lib = _load_nvrtc(ch)
    if lib is None:
        res["ok"] = False
        res["error"] = "libnvrtc 加载失败"
        return res

    lib.nvrtcGetErrorString.restype = ctypes.c_char_p
    for arch in TARGET_ARCHS:
        prog = ctypes.c_void_p()
        rc = lib.nvrtcCreateProgram(
            ctypes.byref(prog), ISA_PROBE_SRC.encode(), b"isa_probe.cu", 0, None, None
        )
        if rc != 0:
            res["archs"][arch] = {"ok": False, "error": "nvrtcCreateProgram failed"}
            continue
        opts = [
            f"--gpu-architecture={arch}".encode(),
            b"--std=c++17",
            b"-default-device",
            f"-I{ch}/include".encode(),
        ]
        arr = (ctypes.c_char_p * len(opts))(*opts)
        rc = lib.nvrtcCompileProgram(prog, len(opts), arr)
        log_sz = ctypes.c_size_t()
        lib.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
        log_buf = ctypes.create_string_buffer(log_sz.value + 1)
        lib.nvrtcGetProgramLog(prog, log_buf)
        log = log_buf.value.decode(errors="replace").strip()
        entry: dict = {"ok": rc == 0}
        if rc == 0:
            cs = ctypes.c_size_t()
            lib.nvrtcGetCUBINSize(prog, ctypes.byref(cs))
            entry["cubin_bytes"] = cs.value
            # SPEC M0-3 要求零错误零警告。
            entry["warnings"] = log or None
        else:
            entry["error"] = log[:600]
        res["archs"][arch] = entry
        lib.nvrtcDestroyProgram(ctypes.byref(prog))
    res["ok"] = all(a.get("ok") for a in res["archs"].values())
    res["no_warnings"] = all(not a.get("warnings") for a in res["archs"].values())
    return res


def cross_validate(nvcc_res: dict, nvrtc_res: dict) -> dict:
    """SPEC §7 要 nvcc 作 NVRTC 的交叉验证：同源同 arch 的 cubin 应当一致。"""
    out = {}
    for arch in TARGET_ARCHS:
        a, b = nvcc_res["archs"].get(arch, {}), nvrtc_res["archs"].get(arch, {})
        if a.get("ok") and b.get("ok"):
            out[arch] = {
                "nvcc_bytes": a["cubin_bytes"],
                "nvrtc_bytes": b["cubin_bytes"],
                "size_match": a["cubin_bytes"] == b["cubin_bytes"],
            }
    out["all_match"] = bool(out) and all(
        v["size_match"] for v in out.values() if isinstance(v, dict)
    )
    return out


# --------------------------------------------------------------------------
# Python 包与基线库
# --------------------------------------------------------------------------

# SPEC §10.0 要求 M0 pin 住这些基线并全程不升级。
BASELINE_PKGS = ("torch", "cuda-python", "transformers", "flash-attn", "flashinfer-python", "vllm")


def probe_packages() -> dict:
    import importlib.metadata as md

    d: dict = {"versions": {}}
    for name in BASELINE_PKGS:
        try:
            d["versions"][name] = md.version(name)
        except md.PackageNotFoundError:
            d["versions"][name] = None

    try:
        import torch

        # torch.cuda.get_arch_list() 在无 GPU 时短路返回 []，无卡模式下不可用；
        # 改从 libtorch_cuda.so 内嵌的 cubin 直接读，无需设备。
        sass, ptx = _so_archs(Path(torch.__file__).parent / "lib" / "libtorch_cuda.so")
        d["torch"] = {
            "version": torch.__version__,
            "cuda_build": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "arch_list_runtime": list(torch.cuda.get_arch_list()),
            "sass_archs": sass,
            "ptx_archs": ptx,
            "target_coverage": {a: _arch_covered(a, sass, ptx) for a in TARGET_ARCHS},
        }
    except ImportError:
        d["torch"] = None
    return d


def _so_archs(so: Path) -> tuple[list[str], list[str]]:
    """列出一个 .so 里内嵌的 cubin(SASS) 与 PTX 架构。不需要 GPU。"""
    if not so.exists():
        return [], []
    cuobj = shutil.which("cuobjdump") or str(cuda_home() / "bin" / "cuobjdump")
    rc, out = _run([cuobj, "--list-elf", str(so)], timeout=1200)
    sass = sorted({m for m in re.findall(r"sm_\d+", out)}, key=lambda s: int(s[3:]))
    rc, out = _run([cuobj, "--list-ptx", str(so)], timeout=1200)
    ptx = sorted({m for m in re.findall(r"compute_\d+", out)}, key=lambda s: int(s[8:]))
    return sass, ptx


def _arch_covered(arch: str, sass: list[str], ptx: list[str]) -> dict:
    """判断某目标架构是否被覆盖，区分三种情形。

    CUDA 的二进制兼容规则是同主版本内向上兼容：为 sm_X.Y 编的 cubin 可在
    compute capability X.Z (Z ≥ Y) 的设备上运行。所以 sm_89 由 sm_86 的 cubin
    覆盖是正常的，PyTorch 官方 wheel 即如此发布，不算缺失。
    """
    n = int(arch[3:])
    major, minor = n // 10, n % 10
    if arch in sass:
        return {"covered": True, "how": "native SASS"}
    compat = [
        s for s in sass if int(s[3:]) // 10 == major and int(s[3:]) % 10 <= minor
    ]
    if compat:
        return {"covered": True, "how": f"binary-compatible SASS ({max(compat)})"}
    if any(int(p[8:]) <= n for p in ptx):
        # HANDOFF §8 头号陷阱：只有 PTX 会静默 JIT，首次调用极慢且性能数据失真。
        return {"covered": False, "how": "PTX JIT only —— 性能数据会失真"}
    return {"covered": False, "how": "无覆盖，运行时将报 no kernel image"}


# --------------------------------------------------------------------------
# 报告
# --------------------------------------------------------------------------


def build_report() -> dict:
    ch = cuda_home()
    nvcc_res = check_nvcc_three_arch(ch)
    nvrtc_res = check_nvrtc_three_arch(ch)
    rep = {
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "spec_version": "v0.3",
        "host": probe_host(),
        "driver_gpu": probe_driver_gpu(),
        "cuda_toolkit": probe_cuda_toolkit(),
        "packages": probe_packages(),
        "compile_nvcc": nvcc_res,
        "compile_nvrtc": nvrtc_res,
        "cross_validate": cross_validate(nvcc_res, nvrtc_res),
    }
    rep["checks"] = evaluate_checks(rep)
    return rep


def evaluate_checks(r: dict) -> list[dict]:
    """把 M0-0 拆成二值核对项（SPEC §10.0 判定规则）。

    需要 GPU 的项在无卡模式下标 skipped，不计为 fail。
    """
    ct, pk = r["cuda_toolkit"], r["packages"]
    gpu_up = r["driver_gpu"]["available"]
    torch_info = pk.get("torch")

    def st(ok):
        return "pass" if ok else "fail"

    checks = [
        {
            "id": "M0-0.a",
            "desc": "CUDA Toolkit ≥ 12.8 且支持 sm_89/90/120",
            "status": st(
                ct.get("nvcc_version")
                and tuple(int(x) for x in ct["nvcc_version"].split(".")[:2]) >= (12, 8)
                and all(ct.get("targets_supported", {}).values())
            ),
            "detail": f"nvcc {ct.get('nvcc_version')}; targets {ct.get('targets_supported')}",
        },
        {
            "id": "M0-0.b",
            "desc": "nvcc 三 arch 编译 ISA 子集 + SASS 指令族落地",
            "status": st(r["compile_nvcc"].get("ok")),
            "detail": {
                a: (v.get("sass_families"), v.get("cubin_bytes"))
                for a, v in r["compile_nvcc"]["archs"].items()
            },
        },
        {
            "id": "M0-0.c",
            "desc": "NVRTC 三 arch 编译同源码，零警告",
            "status": st(r["compile_nvrtc"].get("ok") and r["compile_nvrtc"].get("no_warnings")),
            "detail": {a: v.get("cubin_bytes") for a, v in r["compile_nvrtc"]["archs"].items()},
        },
        {
            "id": "M0-0.d",
            "desc": "nvcc / NVRTC 产物交叉一致（SPEC §7 交叉验证）",
            "status": st(r["cross_validate"].get("all_match")),
            "detail": {k: v for k, v in r["cross_validate"].items() if k != "all_match"},
        },
        {
            "id": "M0-0.e",
            "desc": "torch wheel 覆盖 sm_89/90/120 的 SASS（非 PTX JIT 回退）",
            "status": st(
                torch_info and all(v["covered"] for v in torch_info["target_coverage"].values())
            ),
            "detail": {a: v["how"] for a, v in torch_info["target_coverage"].items()}
            if torch_info
            else "torch 未安装",
        },
        {
            "id": "M0-0.f",
            "desc": "ncu 可取性能计数器（M1-7 前置）",
            "status": "skipped" if not gpu_up else st(ct.get("has_ncu")),
            "detail": "无卡模式：ncu 存在性已确认，计数器权限须开卡后验"
            if not gpu_up
            else f"ncu present={ct.get('has_ncu')}",
        },
        {
            "id": "M0-0.g",
            "desc": "torch 实际可用 CUDA 设备",
            "status": "skipped" if not gpu_up else st(torch_info and torch_info["cuda_available"]),
            "detail": "无卡模式" if not gpu_up else str(r["driver_gpu"]["gpus"]),
        },
        {
            "id": "M0-0.h",
            "desc": "基线库 sm_120 可用性（flash-attn / FlashInfer / vLLM）",
            "status": "skipped"
            if not gpu_up
            else st(
                all(
                    pk["versions"].get(n)
                    for n in ("flash-attn", "flashinfer-python", "vllm")
                )
            ),
            "detail": {
                n: pk["versions"].get(n) for n in ("flash-attn", "flashinfer-python", "vllm")
            },
        },
    ]
    return checks


def to_markdown(r: dict) -> str:
    h, dg, ct, pk = r["host"], r["driver_gpu"], r["cuda_toolkit"], r["packages"]
    L = [
        "# Mini-TileLang 环境快照 / M0-0 检查报告",
        "",
        f"| 生成时间 | {r['generated_at']} |",
        "|---|---|",
        f"| SPEC 版本 | {r['spec_version']} |",
        f"| OS | {h.get('os')} ({h.get('kernel')}) |",
        f"| CPU / 内存 | {h.get('cpu_count')} 核 / {h.get('mem_gb')} GB |",
        f"| 系统盘 | {h.get('disk_root', {}).get('avail')} 可用 / {h.get('disk_root', {}).get('size')} |",
        f"| 驱动 | {dg.get('driver_version')} |",
        f"| GPU | {dg['gpus'] if dg['available'] else '无卡模式（未挂载 GPU）'} |",
        f"| CUDA Toolkit | nvcc {ct.get('nvcc_version')} / NVRTC {ct.get('nvrtc_version')} |",
        f"| Python | {h.get('python')} |",
        "",
        "## 核对项（SPEC §10.1 M0-0）",
        "",
        "| # | 核对项 | 判定 |",
        "|---|---|---|",
    ]
    icon = {"pass": "✅ pass", "fail": "❌ fail", "skipped": "⏭️ skipped"}
    for c in r["checks"]:
        L.append(f"| {c['id']} | {c['desc']} | {icon.get(c['status'], c['status'])} |")

    L += ["", "## 三 arch 编译明细", "", "| arch | nvcc cubin | NVRTC cubin | 一致 | SASS 指令族 |", "|---|---|---|---|---|"]
    for a in TARGET_ARCHS:
        n = r["compile_nvcc"]["archs"].get(a, {})
        v = r["compile_nvrtc"]["archs"].get(a, {})
        cv = r["cross_validate"].get(a, {})
        fmt = lambda e: f"{e['cubin_bytes']:,} B" if e.get("cubin_bytes") else "FAIL"
        L.append(
            f"| {a} | {fmt(n)} | {fmt(v)} "
            f"| {'✅' if cv.get('size_match') else '—'} | {' '.join(n.get('sass_families', []))} |"
        )

    L += ["", "## 包版本（SPEC §10.0 基线锁定）", "", "| 包 | 版本 |", "|---|---|"]
    for k, v in pk["versions"].items():
        L.append(f"| {k} | {v or '未安装'} |")
    if pk.get("torch"):
        t = pk["torch"]
        L += [
            "",
            f"**torch**：{t['version']}（CUDA {t['cuda_build']} 构建）",
            f"**内嵌 SASS**：`{' '.join(t['sass_archs']) or '无'}`",
            f"**内嵌 PTX**：`{' '.join(t['ptx_archs']) or '无'}`",
            "",
            "> HANDOFF §8 头号陷阱检查：wheel 若不覆盖目标架构会静默 PTX JIT，"
            "首次调用极慢且性能数据失真。各目标架构覆盖情况：",
            "",
            "| 目标 | 覆盖 | 方式 |",
            "|---|---|---|",
        ]
        for a, v in t["target_coverage"].items():
            L.append(f"| {a} | {'✅' if v['covered'] else '❌'} | {v['how']} |")

    failed = [c for c in r["checks"] if c["status"] == "fail"]
    skipped = [c for c in r["checks"] if c["status"] == "skipped"]
    L += [
        "",
        "## 结论",
        "",
        f"- 通过：{sum(1 for c in r['checks'] if c['status'] == 'pass')}"
        f" / 失败：{len(failed)} / 跳过（需开卡）：{len(skipped)}",
    ]
    if failed:
        L.append("- **失败项**：" + "、".join(c["id"] for c in failed))
    if skipped:
        L.append("- **待开卡验证**：" + "、".join(c["id"] for c in skipped))
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="M0-0 环境探测与三 arch 编译检查")
    ap.add_argument("--out", default="reports", help="报告输出目录")
    ap.add_argument("--tag", default=None, help="报告文件名标签（默认按日期+GPU）")
    args = ap.parse_args()

    rep = build_report()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gpu = (
        rep["driver_gpu"]["gpus"][0]["name"].replace(" ", "_")
        if rep["driver_gpu"]["available"]
        else "nogpu"
    )
    tag = args.tag or f"{datetime.now().strftime('%Y%m%d')}_{gpu}"
    (out / f"env_{tag}.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    md = to_markdown(rep)
    (out / f"env_{tag}.md").write_text(md)
    print(md)
    print(f"\n报告已写入 {out}/env_{tag}.{{json,md}}")
    return 1 if any(c["status"] == "fail" for c in rep["checks"]) else 0


if __name__ == "__main__":
    sys.exit(main())
