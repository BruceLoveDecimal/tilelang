"""阶段 B：minimal engine（SPEC §9.3）。

与阶段 A（monkey-patch HF）的分工：阶段 A 证明**逐算子**替换后数值仍对得上，
阶段 B 证明**离开 HF 之后**这套 kernel 自己能跑成一个推理引擎——权重加载、KV
cache 预分配、prefill→decode 循环、采样，全部自己来。M3-5（吞吐）与 M3-6（长跑
稳定性）只有在阶段 B 上才有意义：挂在 HF 的 Module 树上测吞吐，测到的大半是 HF
的 Python 开销。

torch 负责的部分严格限定在 SPEC §9.1 列的三项：embedding 查表、最终 softmax、
采样。其余（norm / 全部 GEMM / rope + KV append / attention / silu-mul / residual）
一律走 mini 的 kernel。
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Dict, List, Optional, Sequence

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch                                            # noqa: E402

from kernels.decode import gqa_decode, pick_num_split   # noqa: E402
from kernels.elementwise import add_residual, silu_mul  # noqa: E402
from kernels.flash_attn import fa2_prefill              # noqa: E402
from kernels.gemm import (CONFIGS as GEMM_CONFIGS, SPLITK_CONFIGS,  # noqa: E402
                          matmul, matmul_bias, matmul_splitk)
from kernels.rmsnorm import rmsnorm                     # noqa: E402
from kernels.rope import (rope_and_append, rope_decode,  # noqa: E402
                          rope_decode_qkv)

BF = torch.bfloat16


class _KernelCache:
    """按形状缓存已编译 kernel。

    engine 的热路径上形状只有两三种（prefill 的 S、decode 的 B），但 JIT 的键里
    含形状，不缓存的话每步都要走一遍 parse+8 pass。
    """

    def __init__(self):
        self.d: Dict[tuple, object] = {}

    def get(self, key, build):
        if key not in self.d:
            self.d[key] = build()
        return self.d[key]


class Engine:
    def __init__(self, model_path: str, max_batch: int = 8, max_seq: int = 4096,
                 device: str = "cuda"):
        self.path = pathlib.Path(model_path)
        self.dev = device
        self.max_batch = max_batch
        self.max_seq = max_seq
        self.kc = _KernelCache()
        self._plans: Dict[int, tuple] = {}
        self._load()
        self._alloc_kv()
        self._rope_tables()

    # -- 权重 --------------------------------------------------------------
    def _load(self):
        cfg = json.loads((self.path / "config.json").read_text())
        self.cfg = cfg
        self.L = cfg["num_hidden_layers"]
        self.H = cfg["hidden_size"]
        self.Hq = cfg["num_attention_heads"]
        self.Hkv = cfg["num_key_value_heads"]
        self.D = self.H // self.Hq
        self.I = cfg["intermediate_size"]
        self.V = cfg["vocab_size"]
        self.eps = cfg.get("rms_norm_eps", 1e-6)
        self.theta = cfg.get("rope_theta", 1e6)
        self.tied = cfg.get("tie_word_embeddings", True)

        from safetensors.torch import load_file
        files = sorted(self.path.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"{self.path} 下没有 safetensors 权重")
        w: Dict[str, torch.Tensor] = {}
        for f in files:
            w.update(load_file(str(f), device=self.dev))
        self.w = {k: v.to(BF) if v.is_floating_point() else v for k, v in w.items()}
        # gate/up 融成一张 (2I, H)：MLP 从两次 GEMM + 一次 cat 变成一次 GEMM，
        # 且 silu_mul 本来就吃 (M, 2I) 的融合布局。原权重随即释放，总占用不变。
        for i in range(self.L):
            g = f"model.layers.{i}.mlp.gate_proj.weight"
            u = f"model.layers.{i}.mlp.up_proj.weight"
            self.w[f"gate_up.{i}"] = torch.cat([self.w[g], self.w[u]], 0).contiguous()
            del self.w[g], self.w[u]
            # qkv 同理融成一张 (Hq*D + 2*Hkv*D, H)
            a = f"model.layers.{i}.self_attn."
            self.w[f"qkv.{i}"] = torch.cat(
                [self.w[a + "q_proj.weight"], self.w[a + "k_proj.weight"],
                 self.w[a + "v_proj.weight"]], 0).contiguous()
        torch.cuda.empty_cache()
        self.embed = self.w["model.embed_tokens.weight"]
        self.lm_head = (self.embed if self.tied
                        else self.w["lm_head.weight"])

    def _alloc_kv(self):
        """预分配连续布局 [L, B, S_max, H_kv, D]（SPEC §9.2 的按层版本）。

        **每层各一份**。共用一份 cache 时 prefill 仍然「看起来对」——它写完立刻在
        同一层读回来，层内自洽；但 decode 要读整段历史，读到的是最后一层的 K/V，
        输出会在头两个 token 之后退化成乱码。这个 bug 只在 decode 暴露。
        """
        s = (self.L, self.max_batch, self.max_seq, self.Hkv, self.D)
        self.k_cache = torch.zeros(s, device=self.dev, dtype=BF)
        self.v_cache = torch.zeros(s, device=self.dev, dtype=BF)
        self.seqlens = torch.zeros(self.max_batch, device=self.dev,
                                   dtype=torch.int32)

    def _rope_tables(self):
        d = torch.arange(0, self.D, 2, device=self.dev).float()
        inv = 1.0 / (self.theta ** (d / self.D))
        t = torch.arange(self.max_seq, device=self.dev).float()
        emb = torch.cat([torch.outer(t, inv)] * 2, dim=-1)
        self.cos = emb.cos().contiguous()
        self.sin = emb.sin().contiguous()

    # -- kernel 取用 --------------------------------------------------------
    class _Gemm:
        """把 dense 与 split-K 两族包成同一个可 bind 的接口。

        split-K 多一个 fp32 部分和输出，调用方不该关心；这里统一成「最后一个输出
        就是结果」。
        """

        def __init__(self, kern, n_out, res_idx):
            self.kern, self.n_out, self.res_idx = kern, n_out, res_idx

        def __call__(self, *a, out=None):
            r = self.kern(*a, out=out)
            return r[self.res_idx] if isinstance(r, tuple) else r

        def bind(self, *a, out=None):
            return self.kern.bind(*a, out=out)

    def _pick_gemm(self, M, N, K):
        """按实测在 dense / split-K 之间择优（SPEC §7 的调优协议）。

        decode 的形态是 M 极小、N 或 K 很大。N 小时（如 down_proj 的 N=1536）
        按 N 切只有十几个 block，170 个 SM 大半闲着——必须沿 K 再切。选择结果按
        (arch, GPU 型号) 落盘，同一台机器第二次起就直接命中。
        """
        from accept.protocol import bench
        from mtl import tune as tunemod
        from mtl.arch import get_arch
        key = ("pg", M, N, K)
        if key in self.kc.d:
            return self.kc.d[key]
        ai = get_arch()
        a = torch.randn(M, K, device=self.dev, dtype=BF) / 8
        b = torch.randn(N, K, device=self.dev, dtype=BF) / 8
        cands = [("d", c) for c in GEMM_CONFIGS.get(ai.arch, [])
                 if c["block_M"] <= max(16, M) or M > 64]
        if M <= 64:
            cands += [("s", c) for c in SPLITK_CONFIGS[ai.arch]]
        if not cands:
            cands = [("d", dict(block_M=16, block_N=128, block_K=64,
                                num_stages=3, threads=64, epilogue="direct"))]

        def build(item):
            fam, cfg = item
            if fam == "d":
                return self._Gemm(matmul(M, N, K, trans_B=True, _tune=False, **cfg),
                                  1, 0)
            return self._Gemm(matmul_splitk(M, N, K, trans_B=True, _tune=False,
                                            **cfg), 2, 1)

        g, item, ms = tunemod.autotune(
            f"engine_gemm/{M}x{N}x{K}", cands, ai, build=build,
            measure=lambda kern, c: bench(lambda: kern(a, b), 3, 15).p50)
        self.kc.d[key] = g
        return g

    def _gemm(self, M, N, K):
        return self._pick_gemm(M, N, K)

    def _gemm_b(self, M, N, K):
        return self.kc.get(("gb", M, N, K),
                           lambda: matmul_bias(M, N, K, trans_B=True, _tune=False))

    def _norm(self, M, N):
        return self.kc.get(("n", M, N), lambda: rmsnorm(M, N, _tune=False))

    def _silu(self, M, I):
        return self.kc.get(("s", M, I), lambda: silu_mul(M, I, _tune=False))

    def _res(self, M, N):
        return self.kc.get(("r", M, N), lambda: add_residual(M, N, _tune=False))

    # -- 单层 ---------------------------------------------------------------
    def _layer(self, i: int, x: torch.Tensor, phase: str, pos=None, S=0, B=1):
        p = f"model.layers.{i}."
        M = x.shape[0]
        H, Hq, Hkv, D, I = self.H, self.Hq, self.Hkv, self.D, self.I

        h = self._norm(M, H)(x, self.w[p + "input_layernorm.weight"])
        q = self._gemm_b(M, Hq * D, H)(h, self.w[p + "self_attn.q_proj.weight"],
                                       self.qb[i])
        k = self._gemm_b(M, Hkv * D, H)(h, self.w[p + "self_attn.k_proj.weight"],
                                        self.kb[i])
        v = self._gemm_b(M, Hkv * D, H)(h, self.w[p + "self_attn.v_proj.weight"],
                                        self.vb[i])

        if phase == "prefill":
            q4 = q.view(B, S, Hq, D)
            k4 = k.view(B, S, Hkv, D)
            v4 = v.view(B, S, Hkv, D)
            rope = self.kc.get(("rp", B, S), lambda: rope_and_append(
                B, S, self.max_seq, Hq, Hkv, D, _tune=False))
            qr = rope(q4, k4, v4, self.cos, self.sin,
                      self.k_cache[i, :B], self.v_cache[i, :B])
            kr = self.k_cache[i, :B, :S].contiguous()
            vr = self.v_cache[i, :B, :S].contiguous()
            attn = self.kc.get(("fa", B, S), lambda: fa2_prefill(
                B, S, Hq, Hkv, D, causal=True, _tune=False))
            o = attn(qr, kr, vr).reshape(M, Hq * D)
        else:
            q3 = q.view(B, Hq, D)
            k3 = k.view(B, Hkv, D)
            v3 = v.view(B, Hkv, D)
            rope = self.kc.get(("rd", B), lambda: rope_decode(
                B, self.max_seq, Hq, Hkv, D, _tune=False))
            qr = rope(q3, k3, v3, self.cos, self.sin, pos,
                      self.k_cache[i, :B], self.v_cache[i, :B])
            ns = pick_num_split(B, Hkv, self.max_seq)
            dec = self.kc.get(("dc", B, ns), lambda: gqa_decode(
                B, self.max_seq, Hq, Hkv, D, num_split=ns, _tune=False))
            _, _, o3 = dec(qr, self.k_cache[i, :B], self.v_cache[i, :B],
                           self.seqlens[:B])
            o = o3.reshape(M, Hq * D)

        o = self._gemm(M, H, Hq * D)(o, self.w[p + "self_attn.o_proj.weight"])
        x = self._res(M, H)(x, o)

        h = self._norm(M, H)(x, self.w[p + "post_attention_layernorm.weight"])
        gu = self._gemm(M, 2 * I, H)(h, self.w[f"gate_up.{i}"])
        a = self._silu(M, I)(gu)
        d = self._gemm(M, H, I)(a, self.w[p + "mlp.down_proj.weight"])
        return self._res(M, H)(x, d)

    def _prep_bias(self):
        """q/k/v 的 bias 转成 fp32 供 matmul_bias（它在 fp32 累加器上加）。"""
        self.qb, self.kb, self.vb, self.qkvb = [], [], [], []
        for i in range(self.L):
            p = f"model.layers.{i}.self_attn."
            qb = self.w[p + "q_proj.bias"].float().contiguous()
            kb = self.w[p + "k_proj.bias"].float().contiguous()
            vb = self.w[p + "v_proj.bias"].float().contiguous()
            self.qb.append(qb); self.kb.append(kb); self.vb.append(vb)
            self.qkvb.append(torch.cat([qb, kb, vb]).contiguous())

    # -- 对外 ---------------------------------------------------------------
    @torch.no_grad()
    def prefill(self, ids: torch.Tensor) -> torch.Tensor:
        """ids: (B, S) int64。返回最后一个位置的 logits (B, V)。"""
        if not hasattr(self, "qb"):
            self._prep_bias()
        B, S = ids.shape
        assert B <= self.max_batch and S <= self.max_seq
        self.k_cache[:, :B].zero_()
        self.v_cache[:, :B].zero_()
        x = self.embed[ids.reshape(-1)].contiguous()          # torch：embedding 查表
        for i in range(self.L):
            x = self._layer(i, x, "prefill", S=S, B=B)
        x = self._norm(B * S, self.H)(x, self.w["model.norm.weight"])
        last = x.view(B, S, self.H)[:, -1].contiguous()
        self.seqlens[:B] = S
        return self._gemm(B, self.V, self.H)(last, self.lm_head)

    # -- decode 的绑定快路径 -------------------------------------------------
    def _build_decode_plan(self, B: int):
        """把一整步 decode 的 ~336 次 launch 全部前移绑定。

        decode 循环里张量地址是固定的（缓冲复用），变的只有**内容**。所以参数校验、
        输出分配、ctypes 数组构造、grid 求值都只需做一次；之后每步只剩
        cuLaunchKernel。实测这些主机侧工作占了单步耗时的九成。
        """
        H, Hq, Hkv, D, I, V = self.H, self.Hq, self.Hkv, self.D, self.I, self.V
        dev = self.dev
        z = lambda *sh, dt=BF: torch.zeros(sh, device=dev, dtype=dt)
        QD, KD = Hq * D, Hkv * D
        b = dict(x=z(B, H), xt=z(B, H), h=z(B, H), qkv=z(B, QD + 2 * KD),
                 qr=z(B, Hq, D),
                 o3=z(B, Hq, D), attn=z(B, H), gu=z(B, 2 * I), a=z(B, I),
                 d=z(B, H), logits=z(B, V), pos=z(B, dt=torch.int32))
        ns = pick_num_split(B, Hkv, self.max_seq)
        b["opart"] = z(B, ns, Hq, D, dt=torch.float32)
        b["lse"] = z(B, ns, Hq, dt=torch.float32)

        norm = self._norm(B, H)
        gqkv = self._gemm_b(B, QD + 2 * KD, H)
        rope = rope_decode_qkv(B, self.max_seq, Hq, Hkv, D, _tune=False)
        dec = gqa_decode(B, self.max_seq, Hq, Hkv, D, num_split=ns, _tune=False)
        go = self._gemm(B, H, Hq * D)
        res = self._res(B, H)
        ggu = self._gemm(B, 2 * I, H)
        silu = self._silu(B, I)
        gd = self._gemm(B, H, I)
        ghead = self._gemm(B, V, H)

        def gbind(g, *a, res_buf=None, tag=""):
            """dense 直接 bind；split-K 要补一个部分和缓冲，结果仍落在 res_buf。"""
            if g.n_out == 1:
                return g.bind(*a, out=res_buf)[0]
            ns_k = g.kern.func.abi[2].shape[0]
            key = ("cp", tag, ns_k, res_buf.shape)
            if key not in self.kc.d:
                self.kc.d[key] = torch.zeros((ns_k,) + tuple(res_buf.shape),
                                             device=dev, dtype=torch.float32)
            return g.bind(*a, out=[self.kc.d[key], res_buf])[0]

        steps = []
        for i in range(self.L):
            p = f"model.layers.{i}."
            kc, vc = self.k_cache[i, :B], self.v_cache[i, :B]
            steps += [
                norm.bind(b["x"], self.w[p + "input_layernorm.weight"],
                          out=b["h"])[0],
                gqkv.bind(b["h"], self.w[f"qkv.{i}"], self.qkvb[i],
                          out=b["qkv"])[0],
                rope.bind(b["qkv"], self.cos, self.sin, b["pos"], kc, vc,
                          out=b["qr"])[0],
                dec.bind(b["qr"], kc, vc, self.seqlens[:B],
                         out=[b["opart"], b["lse"], b["o3"]])[0],
                gbind(go, b["o3"].view(B, Hq * D),
                      self.w[p + "self_attn.o_proj.weight"],
                      res_buf=b["attn"], tag=f"o{i}"),
                res.bind(b["x"], b["attn"], out=b["xt"])[0],
                norm.bind(b["xt"], self.w[p + "post_attention_layernorm.weight"],
                          out=b["h"])[0],
                gbind(ggu, b["h"], self.w[f"gate_up.{i}"],
                      res_buf=b["gu"], tag=f"gu{i}"),
                silu.bind(b["gu"], out=b["a"])[0],
                gbind(gd, b["a"], self.w[p + "mlp.down_proj.weight"],
                      res_buf=b["d"], tag=f"dn{i}"),
                res.bind(b["xt"], b["d"], out=b["x"])[0],
            ]
        steps.append(norm.bind(b["x"], self.w["model.norm.weight"], out=b["h"])[0])
        steps.append(gbind(ghead, b["h"], self.lm_head,
                           res_buf=b["logits"], tag="head"))
        return b, steps

    @torch.no_grad()
    def decode_step_fast(self, tok: torch.Tensor) -> torch.Tensor:
        B = tok.shape[0]
        if not hasattr(self, "qb"):
            self._prep_bias()
        plan = self._plans.get(B)
        if plan is None:
            plan = self._plans[B] = self._build_decode_plan(B)
        b, steps = plan
        b["pos"].copy_(self.seqlens[:B])          # 写入位置 = 加一之前的长度
        self.seqlens[:B] += 1
        torch.index_select(self.embed, 0, tok, out=b["x"])   # torch：embedding 查表
        for f in steps:
            f()
        return b["logits"]

    @torch.no_grad()
    def decode_step(self, tok: torch.Tensor) -> torch.Tensor:
        """tok: (B,) int64，上一步产生的 token。返回 logits (B, V)。"""
        B = tok.shape[0]
        pos = self.seqlens[:B].clone()          # 新 token 的写入位置
        # 长度必须**先**加一：rope_decode 把这一步的 K/V 写在 pos 处，紧接着的
        # attention 用 cache_seqlens 决定看多长——不先加，当前 token 就看不到
        # 自己，输出会在头两个 token 之后迅速退化成乱码。
        self.seqlens[:B] += 1
        x = self.embed[tok].contiguous()
        for i in range(self.L):
            x = self._layer(i, x, "decode", pos=pos, B=B)
        x = self._norm(B, self.H)(x, self.w["model.norm.weight"])
        return self._gemm(B, self.V, self.H)(x, self.lm_head)

    @torch.no_grad()
    def generate(self, ids: torch.Tensor, max_new_tokens: int = 64,
                 greedy: bool = True, top_p: float = 0.9,
                 temperature: float = 1.0, fast: bool = True) -> torch.Tensor:
        logits = self.prefill(ids)
        out = []
        step = self.decode_step_fast if fast else self.decode_step
        for _ in range(max_new_tokens):
            nxt = self._sample(logits, greedy, top_p, temperature)
            out.append(nxt)
            logits = step(nxt)
        return torch.stack(out, dim=1)

    @staticmethod
    def _sample(logits, greedy, top_p, temperature):
        """torch 负责采样（SPEC §9.1）。"""
        if greedy:
            return logits.argmax(-1)
        p = torch.softmax(logits.float() / max(temperature, 1e-5), dim=-1)
        sp, idx = p.sort(dim=-1, descending=True)
        keep = (sp.cumsum(-1) - sp) < top_p
        sp = torch.where(keep, sp, torch.zeros_like(sp))
        sp = sp / sp.sum(-1, keepdim=True)
        pick = torch.multinomial(sp, 1)
        return idx.gather(-1, pick).squeeze(-1)
