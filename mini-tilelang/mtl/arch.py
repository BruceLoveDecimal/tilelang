"""架构能力查询与能力表（SPEC §2.2 / §7）。

硬件参数一律经驱动 API 查询，**不硬编码**——SPEC §7 的明文要求。本模块同时是
「架构差异的三处隔离面」之一（另两处是编译 arch 标志与调优 config 表）。
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Optional

# --------------------------------------------------------------------------
# cuda-python 的导入路径在 12.x → 13.x 之间搬过家，两条都试。
# --------------------------------------------------------------------------
_DRIVER = None
_NVRTC = None


def _load_bindings():
    global _DRIVER, _NVRTC
    if _DRIVER is not None:
        return _DRIVER, _NVRTC
    try:
        from cuda.bindings import driver as _d, nvrtc as _n  # cuda-python >= 12.8
    except ImportError:  # pragma: no cover - 老版本回退
        from cuda import cuda as _d, nvrtc as _n  # type: ignore
    _DRIVER, _NVRTC = _d, _n
    return _DRIVER, _NVRTC


def cuda_check(res):
    """驱动/NVRTC 调用的返回值检查。cuda-python 的约定是 (err, *values)。"""
    drv, nvrtc = _load_bindings()
    if isinstance(res, tuple):
        err, rest = res[0], res[1:]
    else:
        err, rest = res, ()
    if isinstance(err, drv.CUresult):
        if err != drv.CUresult.CUDA_SUCCESS:
            _, name = drv.cuGetErrorName(err)
            _, desc = drv.cuGetErrorString(err)
            raise RuntimeError(
                f"CUDA driver error {int(err)} {name.decode()}: {desc.decode()}"
            )
    elif isinstance(err, nvrtc.nvrtcResult):
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            raise RuntimeError(f"NVRTC error {int(err)}")
    if len(rest) == 0:
        return None
    if len(rest) == 1:
        return rest[0]
    return rest


# --------------------------------------------------------------------------
# ArchInfo
# --------------------------------------------------------------------------
#: v0.1 支持的三个部署目标（SPEC §2.2）。未列出的 CC 一律拒绝编译。
SUPPORTED_ARCHS = {
    (8, 9): "sm_89",
    (9, 0): "sm_90",
    (12, 0): "sm_120",
}


@dataclasses.dataclass(frozen=True)
class ArchInfo:
    cc_major: int
    cc_minor: int
    name: str  # GPU 型号，调优表按 (arch, 型号) 分键
    sm_count: int
    smem_per_block_optin: int  # 字节
    l2_bytes: int
    regs_per_block: int
    warp_size: int
    device_index: int

    @property
    def arch(self) -> str:
        """编译标志用的架构串。

        SPEC §2.2：v0.1 一律不带 `a` 后缀——`a` 后缀用于启用 arch-accelerated
        指令（wgmma/tcgen05），v0.1 一条都不用，不带后缀可保留 PTX 前向兼容。
        """
        key = (self.cc_major, self.cc_minor)
        if key not in SUPPORTED_ARCHS:
            raise RuntimeError(
                f"不支持的 compute capability sm_{self.cc_major}{self.cc_minor}。"
                f"SPEC §2.2 限定 v0.1 目标为 {sorted(SUPPORTED_ARCHS.values())}；"
                "拒绝静默回退到近似架构（SPEC §7）。"
            )
        return SUPPORTED_ARCHS[key]

    @property
    def tune_key(self) -> str:
        """调优选择的落盘键。SPEC §7：同 arch 不同 SKU 不共享选择。"""
        return f"{self.arch}::{self.name.replace(' ', '_')}"

    def describe(self) -> str:
        return (
            f"{self.name} ({self.arch}, {self.sm_count} SM, "
            f"smem/block(optin)={self.smem_per_block_optin // 1024} KB, "
            f"L2={self.l2_bytes // (1024 * 1024)} MB)"
        )


_CTX_HELD = None


def _ensure_context(device_index: int):
    """保证当前线程有 context。

    与 torch 同进程时优先复用 torch 的 primary context——否则 mini 的 module 与
    torch 的 tensor 会落在不同 context 上，指针不可互认。
    """
    global _CTX_HELD
    drv, _ = _load_bindings()
    cuda_check(drv.cuInit(0))
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.init()
            # torch 已建立 primary context；retain 它即可与之共享地址空间。
    except Exception:
        pass
    dev = cuda_check(drv.cuDeviceGet(device_index))
    ctx = cuda_check(drv.cuDevicePrimaryCtxRetain(dev))
    cuda_check(drv.cuCtxSetCurrent(ctx))
    _CTX_HELD = ctx
    return dev


@functools.lru_cache(maxsize=8)
def get_arch(device_index: int = 0) -> ArchInfo:
    drv, _ = _load_bindings()
    dev = _ensure_context(device_index)
    A = drv.CUdevice_attribute

    def attr(a):
        return int(cuda_check(drv.cuDeviceGetAttribute(a, dev)))

    name = cuda_check(drv.cuDeviceGetName(128, dev))
    if isinstance(name, bytes):
        # 驱动返回的是定长缓冲：第一个 NUL 之后是未初始化内容，必须按 NUL 截断
        # 而不是 rstrip（否则型号名里混进乱码，落盘调优键时会带上嵌入的空字节）。
        name = name.split(b"\x00", 1)[0].decode(errors="replace").strip()
    return ArchInfo(
        cc_major=attr(A.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR),
        cc_minor=attr(A.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR),
        name=name,
        sm_count=attr(A.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT),
        smem_per_block_optin=attr(
            A.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN
        ),
        l2_bytes=attr(A.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE),
        regs_per_block=attr(A.CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK),
        warp_size=attr(A.CU_DEVICE_ATTRIBUTE_WARP_SIZE),
        device_index=device_index,
    )


# --------------------------------------------------------------------------
# 架构能力表（SPEC §2.2「各架构独占能力」）。
#
# v0.1 一条都不用；列在这里是为了让「不用」是一个**显式决定**而非遗漏，并给 M4
# 留下唯一的接入点。任何 pass 想用 wgmma/TMA 都必须先过这张表。
# --------------------------------------------------------------------------
CAPABILITIES = {
    "sm_89": dict(wgmma=False, tma=False, mbarrier=False, warp_spec=False,
                  tcgen05=False, block_scaled_mma=False),
    "sm_90": dict(wgmma=True, tma=True, mbarrier=True, warp_spec=True,
                  tcgen05=False, block_scaled_mma=False),
    "sm_120": dict(wgmma=False, tma=True, mbarrier=True, warp_spec=True,
                   tcgen05=False, block_scaled_mma=True),
}

#: v0.1 实际启用的能力集合——空。SPEC §1.2「不做清单」在代码里的对应物。
ENABLED_CAPABILITIES: frozenset = frozenset()


def capability(arch: str, cap: str) -> bool:
    """能力查询。v0.1 的 ENABLED_CAPABILITIES 为空，故恒返回 False。"""
    if cap not in ENABLED_CAPABILITIES:
        return False
    return CAPABILITIES[arch][cap]


def all_target_archs() -> list:
    """三 arch 编译检查（SPEC §10.0「每次提交必跑」）的目标列表。"""
    return ["sm_89", "sm_90", "sm_120"]


def smem_limit(arch_info: Optional[ArchInfo], arch: Optional[str] = None) -> int:
    """Pass 6 的 shared memory 预算上限。

    有设备时用查询值；纯 CPU 侧的三 arch 编译检查没有设备，退回架构保守下限
    （sm_89/sm_120 约 100 KB、sm_90 约 227 KB，SPEC §2.2）。这个回退**只用于
    编译检查**，任何实跑路径都走查询值。
    """
    if arch_info is not None:
        return arch_info.smem_per_block_optin
    return {"sm_89": 99 * 1024, "sm_90": 227 * 1024, "sm_120": 99 * 1024}[arch]
