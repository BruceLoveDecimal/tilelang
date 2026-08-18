"""调优协议（SPEC §7）。

两条硬规则在此实现：

* **编译产物**按 `(kernel, config, dtype, arch, 模板库版本hash)` 缓存——arch 已在
  键内，三块卡的产物天然隔离（见 `jit.cache_key`）。
* **调优选择**（哪个 config 最优）另按 `(arch, GPU 型号)` 落盘——同 arch 不同 SKU
  （5090 与 RTX Pro 6000，SM 数与 L2 不同）不共享选择，只共享编译产物。
  **禁止**跨架构复用调优结果。
"""

from __future__ import annotations

import json
import pathlib
import time
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .arch import ArchInfo
from .jit import CACHE_DIR

SELECT_DIR = CACHE_DIR / "select"


def _path(arch_info: ArchInfo) -> pathlib.Path:
    SELECT_DIR.mkdir(parents=True, exist_ok=True)
    return SELECT_DIR / f"{arch_info.tune_key}.json"


def load_choice(arch_info: ArchInfo, key: str) -> Optional[list]:
    p = _path(arch_info)
    if not p.exists():
        return None
    return json.loads(p.read_text()).get(key)


def save_choice(arch_info: ArchInfo, key: str, cfg: Sequence, ms: float):
    p = _path(arch_info)
    db = json.loads(p.read_text()) if p.exists() else {}
    db[key] = list(cfg)
    db.setdefault("_meta", {})[key] = dict(ms=ms, at=time.strftime("%F %T"),
                                           gpu=arch_info.name, arch=arch_info.arch)
    p.write_text(json.dumps(db, indent=1, ensure_ascii=False))


def autotune(key: str, configs: Sequence, arch_info: ArchInfo,
             build: Callable[[Any], Any], measure: Callable[[Any, Any], float],
             reuse: bool = True, verbose: bool = False) -> Tuple[Any, Any, float]:
    """逐个编译实测取最优。返回 (kernel, config, ms)。

    编译失败或 smem 超限的 config 直接跳过（这正是 §7 说的「用 ArchInfo 过滤非法
    config」）；全部失败才报错。
    """
    from .handbuilt import GemmConfig  # 仅用于反序列化

    if reuse:
        saved = load_choice(arch_info, key)
        if saved is not None:
            for c in configs:
                if list(_astuple(c)) == list(saved):
                    return build(c), c, float("nan")

    best = (None, None, float("inf"))
    tried, skipped = 0, []
    for c in configs:
        try:
            k = build(c)
        except Exception as e:                      # smem 超限 / 约束不满足
            skipped.append((c, str(e).splitlines()[0][:120]))
            continue
        try:
            ms = measure(k, c)
        except Exception as e:
            skipped.append((c, f"实测失败：{str(e).splitlines()[0][:120]}"))
            continue
        tried += 1
        if verbose:
            print(f"    tune {key}: {_astuple(c)} → {ms:.4f} ms")
        if ms < best[2]:
            best = (k, c, ms)
    if best[0] is None:
        msg = "\n".join(f"  {_astuple(c)}: {r}" for c, r in skipped[:10])
        raise RuntimeError(f"{key} 的全部 {len(configs)} 个 config 都不可用：\n{msg}")
    save_choice(arch_info, key, _astuple(best[1]), best[2])
    return best


def _astuple(c):
    import dataclasses
    return dataclasses.astuple(c) if dataclasses.is_dataclass(c) else tuple(c)


def config_table_for(arch: str, table: Dict[str, list]) -> list:
    """SPEC §7：缺失当前 arch 的表时回退到函数默认参数并告警。"""
    if arch in table:
        return table[arch]
    warnings.warn(
        f"调优 config 表缺少 {arch} 的条目，回退到默认参数（SPEC §7）。"
        "这会让性能门失去意义，交付前必须在目标卡上补测。")
    return []
