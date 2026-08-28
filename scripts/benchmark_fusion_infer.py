#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""FusionInfer 性能测试 - 委托给 examples.benchmark（向后兼容）。"""
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def main() -> int:
    from examples.benchmark import main as benchmark_main
    return benchmark_main()


if __name__ == "__main__":
    sys.exit(main())
