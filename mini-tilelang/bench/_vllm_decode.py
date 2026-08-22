"""在独立 venv 里测 vLLM 的 decode 吞吐，结果以 VLLM_TPS=<n> 打到 stdout。

单独成脚本是因为 vLLM 固定 torch 2.13+cu13，与主环境的 2.8+cu128 冲突，必须分装
分进程；SPEC §14.2 也要求与 mini 的测量分时段（vLLM 默认预占 90% 显存）。
"""
import argparse, time

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--prefill", type=int, default=2048)
ap.add_argument("--decode", type=int, default=256)
ap.add_argument("--batch", type=int, default=8)
a = ap.parse_args()

from vllm import LLM, SamplingParams

llm = LLM(model=a.model, dtype="bfloat16", gpu_memory_utilization=0.85,
          max_model_len=a.prefill + a.decode + 16, enforce_eager=False)
sp = SamplingParams(temperature=0.0, max_tokens=a.decode, ignore_eos=True)
# vLLM 0.27 的 generate() 不再收 prompt_token_ids 关键字，改用 TokensPrompt 字典
prompts = [{"prompt_token_ids": list(range(1000, 1000 + a.prefill))}
           for _ in range(a.batch)]

llm.generate(prompts[:1], sampling_params=SamplingParams(
    temperature=0.0, max_tokens=4, ignore_eos=True))
t0 = time.time()
out = llm.generate(prompts, sampling_params=sp)
dt = time.time() - t0
n = sum(len(o.outputs[0].token_ids) for o in out)
print(f"VLLM_TPS={n / dt:.3f}")
