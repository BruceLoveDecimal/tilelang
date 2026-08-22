"""M3 演示物（SPEC §10.4）：交互式生成。

    python serving/demo.py --model /path/to/Qwen2.5-1.5B-Instruct
    python serving/demo.py --prompt "北京是中国的" --max-new 64
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch                                    # noqa: E402
from serving.engine import Engine               # noqa: E402

DEFAULT_MODEL = "/root/autodl-tmp/models/Qwen2.5-1.5B-Instruct"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--top-p", type=float, default=None,
                    help="给了就走 top-p 采样，否则贪心")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    t0 = time.time()
    eng = Engine(args.model, max_batch=1, max_seq=4096)
    print(f"[engine] 权重加载 + 预分配 KV 用时 {time.time() - t0:.1f}s "
          f"({eng.L} 层 / hidden {eng.H} / GQA {eng.Hq}:{eng.Hkv} / vocab {eng.V})")

    prompts = [args.prompt] if args.prompt else None
    while True:
        if prompts is None:
            try:
                p = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if not p:
                continue
        else:
            p = prompts[0]

        ids = tok(p, return_tensors="pt").input_ids.cuda()
        torch.cuda.synchronize()
        t0 = time.time()
        out = eng.generate(ids, max_new_tokens=args.max_new,
                           greedy=args.top_p is None,
                           top_p=args.top_p or 0.9)
        torch.cuda.synchronize()
        dt = time.time() - t0
        text = tok.decode(out[0].tolist(), skip_special_tokens=True)
        print(f"{p}{text}")
        print(f"[{args.max_new} token / {dt:.2f}s = "
              f"{args.max_new / dt:.1f} tok/s]")
        if prompts is not None:
            return


if __name__ == "__main__":
    main()
