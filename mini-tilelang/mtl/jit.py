"""JIT 与 Runtime（SPEC §7）。

执行链：NVRTC → cubin → cuda-python 驱动 API（`cuModuleLoadData` / `cuLaunchKernel`）。
nvcc 作 fallback 与 CI 交叉验证。

三处架构相关之一在此：编译 arch 标志。其余（模板库、8 个 pass、codegen 输出）
一律架构无关。
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import json
import os
import pathlib
import subprocess
import tempfile
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import arch as _arch
from . import codegen, ir
from .arch import ArchInfo, cuda_check, get_arch

TEMPLATE_DIR = pathlib.Path(__file__).parent / "templates"
CACHE_DIR = pathlib.Path(os.environ.get(
    "MTL_CACHE_DIR", os.path.expanduser("~/.cache/mini-tilelang")))

_HEADER_NAMES = ["common.cuh", "mma.cuh", "copy.cuh", "ldsm.cuh", "reduce.cuh"]


@functools.lru_cache(maxsize=1)
def template_sources() -> Tuple[Tuple[str, str], ...]:
    return tuple((n, (TEMPLATE_DIR / n).read_text()) for n in _HEADER_NAMES)


@functools.lru_cache(maxsize=1)
def template_hash() -> str:
    h = hashlib.sha256()
    for n, s in template_sources():
        h.update(n.encode())
        h.update(s.encode())
    return h.hexdigest()[:16]


def cuda_home() -> str:
    for env in ("CUDA_HOME", "CUDA_PATH"):
        if os.environ.get(env):
            return os.environ[env]
    for cand in ("/usr/local/cuda", "/opt/cuda"):
        if os.path.isdir(cand):
            return cand
    return ""


# ===========================================================================
# NVRTC
# ===========================================================================
class CompileError(RuntimeError):
    pass


def nvrtc_options(arch: str, extra: Sequence[str] = ()) -> List[bytes]:
    """SPEC §7 的编译选项。

    `-I$CUDA_HOME/include` 不可省——NVRTC 免去 nvcc 子进程，但 `cuda_bf16.h`
    仍来自 toolkit（SPEC §7 的 v0.4 更正）。
    """
    opts = [f"--gpu-architecture={arch}", "--std=c++17", "-default-device"]
    ch = cuda_home()
    if ch:
        opts.append(f"-I{ch}/include")
    opts.extend(extra)
    return [o.encode() for o in opts]


def compile_nvrtc(src: str, arch: str, name: str = "mtl_kernel",
                  extra_opts: Sequence[str] = ()) -> bytes:
    drv, nvrtc = _arch._load_bindings()
    hdrs = template_sources()
    prog = cuda_check(nvrtc.nvrtcCreateProgram(
        src.encode(), f"{name}.cu".encode(), len(hdrs),
        [s.encode() for _, s in hdrs], [n.encode() for n, _ in hdrs]))
    opts = nvrtc_options(arch, extra_opts)
    err = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
    err = err[0] if isinstance(err, tuple) else err
    log_size = cuda_check(nvrtc.nvrtcGetProgramLogSize(prog))
    log = b""
    if log_size > 1:
        buf = b" " * log_size
        cuda_check(nvrtc.nvrtcGetProgramLog(prog, buf))
        log = buf.rstrip(b"\x00").strip()
    if int(err) != 0:
        raise CompileError(
            f"NVRTC 编译失败（arch={arch}）：\n{log.decode(errors='replace')}\n"
            f"---- 源码 ----\n{_numbered(src)}"
        )
    if log:
        # SPEC M0-3：三 arch 编译要求「零错误零警告」，故告警按错误处理。
        raise CompileError(
            f"NVRTC 产生告警（arch={arch}），按 SPEC M0-3「零警告」处理：\n"
            f"{log.decode(errors='replace')}"
        )
    size = cuda_check(nvrtc.nvrtcGetCUBINSize(prog))
    cubin = b" " * size
    cuda_check(nvrtc.nvrtcGetCUBIN(prog, cubin))
    nvrtc.nvrtcDestroyProgram(prog)
    return cubin


def compile_nvcc(src: str, arch: str, name: str = "mtl_kernel") -> bytes:
    """nvcc fallback / 交叉验证路径（SPEC §7）。"""
    ch = cuda_home()
    nvcc = os.path.join(ch, "bin", "nvcc") if ch else "nvcc"
    with tempfile.TemporaryDirectory() as td:
        cu = os.path.join(td, f"{name}.cu")
        out = os.path.join(td, f"{name}.cubin")
        with open(cu, "w") as f:
            f.write(src)
        for n, s in template_sources():
            with open(os.path.join(td, n), "w") as f:
                f.write(s)
        cmd = [nvcc, "-cubin", f"-arch={arch}", "-std=c++17", "-O3",
               "-Xcompiler", "-Wall", f"-I{td}", cu, "-o", out]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise CompileError(f"nvcc 编译失败（arch={arch}）：\n{r.stderr}\n"
                               f"---- 源码 ----\n{_numbered(src)}")
        if r.stderr.strip():
            raise CompileError(f"nvcc 产生告警（arch={arch}）：\n{r.stderr}")
        with open(out, "rb") as f:
            return f.read()


def _numbered(src: str) -> str:
    return "\n".join(f"{i + 1:4d} | {l}" for i, l in enumerate(src.splitlines()))


# ===========================================================================
# module / launch
# ===========================================================================
class LoadedModule:
    def __init__(self, cubin: bytes, kernels: List[dict]):
        drv, _ = _arch._load_bindings()
        self.drv = drv
        self.module = cuda_check(drv.cuModuleLoadData(cubin))
        self.funcs = {}
        for k in kernels:
            f = cuda_check(drv.cuModuleGetFunction(self.module, k["name"].encode()))
            if k["smem"] > 48 * 1024:
                cuda_check(drv.cuFuncSetAttribute(
                    f, drv.CUfunction_attribute
                    .CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, k["smem"]))
            self.funcs[k["name"]] = f

    def launch(self, name: str, grid: Tuple[int, int, int], threads: int,
               smem: int, args: List[Any], stream: int):
        drv = self.drv
        holders, ptrs = [], []
        for a in args:
            if isinstance(a, int) and a > 2 ** 31:
                c = ctypes.c_void_p(a)
            elif isinstance(a, PointerArg):
                c = ctypes.c_void_p(a.value)
            elif isinstance(a, float):
                c = ctypes.c_float(a)
            else:
                c = ctypes.c_int(int(a))
            holders.append(c)
            ptrs.append(ctypes.cast(ctypes.pointer(c), ctypes.c_void_p))
        arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
        cuda_check(drv.cuLaunchKernel(
            self.funcs[name], grid[0], grid[1], grid[2], threads, 1, 1,
            smem, stream, ctypes.addressof(arr), 0))


class PointerArg:
    __slots__ = ("value",)

    def __init__(self, value: int):
        self.value = value


# ===========================================================================
# host 侧表达式求值（grid / 输出 shape）
# ===========================================================================
def host_eval(e, env: Dict[str, int]):
    if isinstance(e, int):
        return e
    if isinstance(e, ir.Const):
        return e.value
    if isinstance(e, ir.Var):
        if e.name not in env:
            raise KeyError(f"grid/shape 表达式引用了未提供的运行时标量 {e.name!r}")
        return env[e.name]
    if isinstance(e, ir.BinOp):
        a, b = host_eval(e.a, env), host_eval(e.b, env)
        return {"+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b,
                "//": lambda: a // b, "%": lambda: a % b, "/": lambda: a // b,
                "<": lambda: a < b, ">": lambda: a > b}[e.op]()
    if isinstance(e, ir.Call) and e.name == "ceildiv":
        a, b = host_eval(e.args[0], env), host_eval(e.args[1], env)
        return -(-a // b)
    raise TypeError(f"无法在 host 侧求值：{e!r}")


# ===========================================================================
# 编译产物缓存（SPEC §7）
# ===========================================================================
def cache_key(kernel_name: str, config: dict, arch: str) -> str:
    payload = json.dumps(
        dict(kernel=kernel_name, config=_jsonable(config), arch=arch,
             templates=template_hash(), abi="v1"),
        sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:32]


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in sorted(x.items())}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (int, float, str, bool)) or x is None:
        return x
    return str(x)


class DiskCache:
    def __init__(self, root: pathlib.Path = CACHE_DIR):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[Tuple[bytes, dict]]:
        cb, mt = self.root / f"{key}.cubin", self.root / f"{key}.json"
        if cb.exists() and mt.exists():
            self.hits += 1
            return cb.read_bytes(), json.loads(mt.read_text())
        self.misses += 1
        return None

    def put(self, key: str, cubin: bytes, meta: dict):
        (self.root / f"{key}.cubin").write_bytes(cubin)
        (self.root / f"{key}.json").write_text(json.dumps(meta, indent=1))


_DISK = DiskCache()
_MEM: Dict[str, "CompiledKernel"] = {}


def cache_stats() -> dict:
    return dict(disk_hits=_DISK.hits, disk_misses=_DISK.misses,
                mem_entries=len(_MEM), dir=str(_DISK.root))


def reset_cache_stats():
    _DISK.hits = _DISK.misses = 0


# ===========================================================================
# CompiledKernel
# ===========================================================================
class CompiledKernel:
    """已编译产物 + 调用协议（SPEC §7 参数 ABI / 输入校验 / 输出预分配）。"""

    def __init__(self, func: ir.PrimFunc, gen: dict, cubin: bytes,
                 arch_info: ArchInfo, out_idx: Sequence[int], config: dict,
                 source: str):
        self.func = func
        self.gen = gen
        self.cubin = cubin
        self.arch_info = arch_info
        self.out_idx = list(out_idx)
        self.config = config
        self.source = source
        self._module: Optional[LoadedModule] = None

    @property
    def module(self) -> LoadedModule:
        if self._module is None:
            self._module = LoadedModule(self.cubin, self.gen["kernels"])
        return self._module

    # -- 调用 -------------------------------------------------------------
    def __call__(self, *args, out=None):
        import torch
        abi = self.func.abi
        inputs = list(args)
        n_in = len(abi) - len(self.out_idx)
        if len(inputs) != n_in:
            raise TypeError(
                f"{self.func.name} 需要 {n_in} 个输入参数（out_idx={self.out_idx} "
                f"由 runtime 预分配），实得 {len(inputs)}")

        env: Dict[str, int] = {}
        slots: List[Any] = [None] * len(abi)
        it = iter(inputs)
        for i, p in enumerate(abi):
            if i in self.out_idx:
                continue
            v = next(it)
            if isinstance(p, ir.Var):
                slots[i] = int(v)
                env[p.name] = int(v)
            else:
                self._check_tensor(p, v)
                slots[i] = v
                for dim, s in zip(p.shape, v.shape):
                    if isinstance(dim, ir.Var):
                        env.setdefault(dim.name, int(s))

        outs = []
        given = list(out) if isinstance(out, (list, tuple)) else (
            [out] if out is not None else [])
        for n, i in enumerate(self.out_idx):
            p = abi[i]
            if n < len(given):
                t = given[n]                      # 调用方自备缓冲：热路径省一次分配
            else:
                shape = tuple(host_eval(s, env) if not isinstance(s, int) else s
                              for s in p.shape)
                t = torch.empty(shape,
                                dtype=getattr(torch, ir.DTYPES[p.dtype]["torch"]),
                                device="cuda")
            slots[i] = t
            outs.append(t)

        launch_args = []
        for p, v in zip(abi, slots):
            if isinstance(p, ir.Var):
                launch_args.append(int(v))
            else:
                launch_args.append(PointerArg(v.data_ptr()))

        stream = torch.cuda.current_stream().cuda_stream
        for k in self.gen["kernels"]:
            g = [host_eval(x, env) for x in k["grid"]]
            while len(g) < 3:
                g.append(1)
            self.module.launch(k["name"], tuple(g), k["threads"], k["smem"],
                               launch_args, stream)
        if len(outs) == 1:
            return outs[0]
        return tuple(outs) if outs else None

    def bind(self, *args, out=None):
        """把一次调用的全部**主机侧**工作前移，返回一个只做 cuLaunchKernel 的闭包。

        decode 的热路径上每步要发 ~336 次 kernel，实测每次调用有约 39 µs 花在
        Python 上（参数校验、torch.empty、ctypes 数组构造、grid 求值），而这些
        GEMV kernel 本身只是个位数 µs——也就是说九成时间在解释器里。张量地址在
        decode 循环里是固定的（缓冲复用），所以这些工作只需做一次。

        返回 (launch, outputs)。调用 launch() 即发射；outputs 是同一批缓冲，
        内容原地更新。
        """
        import ctypes as _ct
        import torch

        abi = self.func.abi
        inputs = list(args)
        n_in = len(abi) - len(self.out_idx)
        if len(inputs) != n_in:
            raise TypeError(f"{self.func.name} 需要 {n_in} 个输入参数，实得 {len(inputs)}")

        env, slots = {}, [None] * len(abi)
        it = iter(inputs)
        for i, p in enumerate(abi):
            if i in self.out_idx:
                continue
            v = next(it)
            if isinstance(p, ir.Var):
                slots[i] = int(v)
                env[p.name] = int(v)
            else:
                self._check_tensor(p, v)
                slots[i] = v
                for dim, sz in zip(p.shape, v.shape):
                    if isinstance(dim, ir.Var):
                        env.setdefault(dim.name, int(sz))

        outs = []
        given = list(out) if isinstance(out, (list, tuple)) else (
            [out] if out is not None else [])
        for n, i in enumerate(self.out_idx):
            p = abi[i]
            if n < len(given):
                t = given[n]
            else:
                shape = tuple(host_eval(s, env) if not isinstance(s, int) else s
                              for s in p.shape)
                t = torch.empty(shape,
                                dtype=getattr(torch, ir.DTYPES[p.dtype]["torch"]),
                                device="cuda")
            slots[i] = t
            outs.append(t)

        holders, ptrs = [], []
        for p, v in zip(abi, slots):
            c = _ct.c_int(int(v)) if isinstance(p, ir.Var) else _ct.c_void_p(v.data_ptr())
            holders.append(c)
            ptrs.append(_ct.cast(_ct.pointer(c), _ct.c_void_p))
        arr = (_ct.c_void_p * len(ptrs))(*ptrs)
        arr_addr = _ct.addressof(arr)

        mod = self.module
        drv = mod.drv
        plan = []
        for k in self.gen["kernels"]:
            g = [host_eval(x, env) for x in k["grid"]]
            while len(g) < 3:
                g.append(1)
            plan.append((mod.funcs[k["name"]], tuple(g), k["threads"], k["smem"]))
        stream = torch.cuda.current_stream().cuda_stream

        def launch():
            for f, g, th, sm in plan:
                cuda_check(drv.cuLaunchKernel(f, g[0], g[1], g[2], th, 1, 1,
                                              sm, stream, arr_addr, 0))
            return outs

        # holders / arr 必须与闭包同寿命，否则地址悬空
        launch._keep = (holders, arr, plan, outs)
        return launch, outs

    def _check_tensor(self, p: ir.Buffer, v):
        import torch
        """SPEC §7：dtype/contiguous/device 不符时显式报错，不隐式转换。"""
        if not isinstance(v, torch.Tensor):
            raise TypeError(f"参数 {p.name} 需要 torch.Tensor，实得 {type(v).__name__}")
        want = getattr(torch, ir.DTYPES[p.dtype]["torch"])
        if v.dtype != want:
            raise TypeError(f"参数 {p.name} dtype 需为 {want}，实得 {v.dtype}"
                            "（SPEC §7 禁止隐式转换）")
        if not v.is_cuda:
            raise TypeError(f"参数 {p.name} 必须在 CUDA 设备上")
        if not v.is_contiguous():
            raise TypeError(f"参数 {p.name} 必须 contiguous")
        if len(v.shape) != len(p.shape):
            raise TypeError(f"参数 {p.name} 维数需为 {len(p.shape)}，实得 {len(v.shape)}")
        for d, (want_d, got_d) in enumerate(zip(p.shape, v.shape)):
            if isinstance(want_d, int) and want_d != int(got_d):
                raise TypeError(
                    f"参数 {p.name} 第 {d} 维需为 {want_d}，实得 {int(got_d)}")


def build(func: ir.PrimFunc, out_idx: Sequence[int] = (), config: dict = None,
          arch_info: Optional[ArchInfo] = None, use_cache: bool = True,
          device_index: int = 0) -> CompiledKernel:
    """codegen → NVRTC → 缓存 → CompiledKernel。"""
    config = config or {}
    arch_info = arch_info or get_arch(device_index)
    gen = codegen.generate(func)
    key = cache_key(func.name, dict(config, src=hashlib.sha256(
        gen["source"].encode()).hexdigest()[:16]), arch_info.arch)

    if use_cache and key in _MEM:
        return _MEM[key]
    cubin = None
    if use_cache:
        hit = _DISK.get(key)
        if hit is not None:
            cubin = hit[0]
    if cubin is None:
        cubin = compile_nvrtc(gen["source"], arch_info.arch, func.name)
        if use_cache:
            _DISK.put(key, cubin, dict(kernel=func.name, arch=arch_info.arch,
                                       config=_jsonable(config),
                                       templates=template_hash()))
    ck = CompiledKernel(func, gen, cubin, arch_info, out_idx, config, gen["source"])
    if use_cache:
        _MEM[key] = ck
    return ck
