#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
性能基准测试入口（类似 SwiftLLM/LightLLM benchmark）。

用法:
  python examples/benchmark.py --model-path model_path/DeepSeek-R1-Distill-Qwen-7B --dataset data/testdata_tiny.json
  python -m examples.benchmark
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main() -> int:
    """委托给 routeinfra.examples.benchmark。"""
    from routeinfra.examples.benchmark import main as _main
    return _main()


if __name__ == "__main__":
    sys.exit(main())
