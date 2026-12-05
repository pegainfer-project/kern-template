#!/usr/bin/env python3
"""Level 2 end-to-end serving & benchmark acceptance runner (e.g. GSM8K via lm-eval).

Usage:
  1. Start `kern-serve` for your manifest & checkpoint:
       kern-serve --manifest artifacts/manifests/sm_120a/serve.json \
                  --kernels artifacts/kernels/sm_120a \
                  --weights /path/to/checkpoint --port 8000
  2. Run task benchmark against the live OpenAI endpoint:
       python3 tests/e2e/run_eval.py --url http://127.0.0.1:8000/v1/chat/completions \
                                     --model <model-name> \
                                     --tasks gsm8k \
                                     --out results/gsm8k.json
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys


def resolve_lm_eval_cmd() -> list[str]:
    # Check sibling of sys.executable without .resolve() (uv venv python is a symlink).
    sibling = Path(sys.executable).parent / "lm_eval"
    if sibling.is_file():
        return [str(sibling)]
    on_path = shutil.which("lm_eval")
    if on_path:
        return [on_path]
    if importlib.util.find_spec("lm_eval") is not None:
        return [sys.executable, "-m", "lm_eval"]
    raise SystemExit(
        "`lm_eval` not found; install with `uv sync --extra eval` to run Level 2 benchmarks"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", default="gsm8k")
    ap.add_argument("--num-fewshot", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="0 = full benchmark")
    ap.add_argument("--concurrent", type=int, default=16)
    ap.add_argument("--out", default="results/eval.json")
    args = ap.parse_args()

    lm_eval_cmd = resolve_lm_eval_cmd()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    url = args.url.rstrip("/")
    if url.endswith("/v1"):
        url += "/chat/completions"
    model_args = (
        f"model={args.model},base_url={url},"
        f"num_concurrent={args.concurrent},tokenized_requests=False"
    )
    cmd = [
        *lm_eval_cmd,
        "--model", "local-chat-completions",
        "--model_args", model_args,
        "--tasks", args.tasks,
        "--num_fewshot", str(args.num_fewshot),
        "--apply_chat_template",
        "--output_path", str(out),
    ]
    if args.limit > 0:
        cmd.extend(["--limit", str(args.limit)])

    print("running:", " ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
