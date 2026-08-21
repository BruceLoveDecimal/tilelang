"""阶段 A：把 mini 的 kernel 注入 HF transformers 的 Qwen2（SPEC §9.3）。

做法是 monkey-patch，而不是重写模型：这样参考实现（未注入的同一个模型）就在手边，
逐层对拍不需要另写一份 golden。注入覆盖面由 `patch_qwen2` 返回，报告里如实登记
——「哪些算子真的换成了 mini 的」必须可核查，否则 e2e 一致性说明不了任何事。

替换清单：
  Qwen2RMSNorm.forward   → K4 rmsnorm
  nn.Linear.forward      → K1 gemm（含 bias 的 QKV 走 matmul_bias）
  Qwen2MLP.forward       → K1 × 2 + K6 silu_mul
  attention 实现          → K2 fa2_prefill（prefill）
"""

from __future__ import annotations

import pathlib
import sys
from typing import Dict, List, Optional

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch                                        # noqa: E402
import torch.nn as nn                               # noqa: E402

from kernels.elementwise import silu_mul            # noqa: E402
from kernels.flash_attn import fa2_prefill          # noqa: E402
from kernels.gemm import best_gemm, matmul          # noqa: E402
from kernels.rmsnorm import rmsnorm                 # noqa: E402

_CACHE: Dict[tuple, object] = {}


def _gemm(M: int, N: int, K: int, dtype="bfloat16"):
    """按 (M,N,K) 取已编译的 kernel。B 存 (N,K)——nn.Linear 的 weight 正是这个布局，
    所以走 transpose_B 而不是先转置一份权重。"""
    key = (M, N, K, dtype)
    if key not in _CACHE:
        _CACHE[key] = matmul(M, N, K, dtype=dtype, trans_B=True, _tune=False)
    return _CACHE[key]


def _norm(M: int, N: int, dtype="bfloat16"):
    key = ("norm", M, N, dtype)
    if key not in _CACHE:
        _CACHE[key] = rmsnorm(M, N, dtype=dtype, _tune=False)
    return _CACHE[key]


def _silu(M: int, I: int, dtype="bfloat16"):
    key = ("silu", M, I, dtype)
    if key not in _CACHE:
        _CACHE[key] = silu_mul(M, I, dtype=dtype, _tune=False)
    return _CACHE[key]


def _prefill(B, S, Hq, Hkv, D, causal=True, dtype="bfloat16"):
    key = ("fa2", B, S, Hq, Hkv, D, causal, dtype)
    if key not in _CACHE:
        _CACHE[key] = fa2_prefill(B, S, Hq, Hkv, D, causal=causal, dtype=dtype,
                                  _tune=False)
    return _CACHE[key]


# ---------------------------------------------------------------------------
def _linear_forward(self, x):
    orig = x.shape
    x2 = x.reshape(-1, orig[-1]).contiguous()
    M, K = x2.shape
    N = self.weight.shape[0]
    y = _gemm(M, N, K)(x2, self.weight)
    if getattr(self, "bias", None) is not None:
        y = y + self.bias
    return y.reshape(*orig[:-1], N)


def _rmsnorm_forward(self, x):
    orig = x.shape
    x2 = x.reshape(-1, orig[-1]).contiguous()
    y = _norm(x2.shape[0], x2.shape[1])(x2, self.weight)
    return y.reshape(orig)


def _mlp_forward(self, x):
    orig = x.shape
    x2 = x.reshape(-1, orig[-1]).contiguous()
    M, K = x2.shape
    I = self.gate_proj.weight.shape[0]
    g = _gemm(M, I, K)(x2, self.gate_proj.weight)
    u = _gemm(M, I, K)(x2, self.up_proj.weight)
    gu = torch.cat([g, u], dim=1)          # K6 吃融合布局 (M, 2I)
    act = _silu(M, I)(gu)
    return _gemm(M, K, I)(act, self.down_proj.weight).reshape(orig)


def _mtl_attention(module, query, key, value, attention_mask=None,
                   scaling=None, dropout=0.0, **kwargs):
    """HF 的 attention interface：q/k/v 形状是 (B, H, S, D)。

    mini 的 K2 用 BSHD，故两侧各转置一次。只在 causal 且无自定义 mask 的 prefill
    路径上接管；其余情形退回 SDPA，并在 `ATTENTION_FALLBACKS` 里记一笔，报告要
    如实反映覆盖面。
    """
    B, Hq, S, D = query.shape
    Hkv = key.shape[1]
    if S == 1 or attention_mask is not None or Hq % Hkv:
        ATTENTION_FALLBACKS.append((tuple(query.shape), "SDPA"))
        out = torch.nn.functional.scaled_dot_product_attention(
            query, key.repeat_interleave(Hq // Hkv, 1),
            value.repeat_interleave(Hq // Hkv, 1), is_causal=(S > 1))
        return out.transpose(1, 2).contiguous(), None
    q = query.transpose(1, 2).contiguous()
    k = key.transpose(1, 2).contiguous()
    v = value.transpose(1, 2).contiguous()
    o = _prefill(B, S, Hq, Hkv, D)(q, k, v)
    return o, None


ATTENTION_FALLBACKS: List[tuple] = []


# ---------------------------------------------------------------------------
def patch_qwen2(model, what=("norm", "linear", "mlp", "attn")) -> Dict[str, int]:
    """就地替换，返回每类算子实际替换了多少处。

    数字本身就是证据：M3-2 的 e2e 一致性只有在「确实换掉了」的前提下才有意义，
    所以覆盖面必须随报告一起入库，而不是口头声称。
    """
    from transformers.models.qwen2 import modeling_qwen2 as mq

    counts = {k: 0 for k in ("norm", "linear", "mlp", "attn")}
    for m in model.modules():
        cls = type(m).__name__
        if "norm" in what and cls == "Qwen2RMSNorm":
            m.forward = _rmsnorm_forward.__get__(m)
            counts["norm"] += 1
        elif "mlp" in what and cls == "Qwen2MLP":
            m.forward = _mlp_forward.__get__(m)
            counts["mlp"] += 1
        elif "linear" in what and isinstance(m, nn.Linear):
            m.forward = _linear_forward.__get__(m)
            counts["linear"] += 1

    if "attn" in what:
        try:
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
            ALL_ATTENTION_FUNCTIONS["mtl"] = _mtl_attention
            model.config._attn_implementation = "mtl"
            for m in model.modules():
                if hasattr(m, "config"):
                    m.config._attn_implementation = "mtl"
            counts["attn"] = sum(1 for m in model.modules()
                                 if type(m).__name__ == "Qwen2Attention")
        except Exception as e:                       # pragma: no cover
            counts["attn"] = 0
            counts["attn_error"] = str(e)[:120]
    return counts


def load_model(path: str, dtype=torch.bfloat16, device="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype).to(device)
    model.eval()
    return model, tok
