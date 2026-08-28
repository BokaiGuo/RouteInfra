#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
统一推理入口（委托 routeinfra-infer）。

用法:
  python examples/unified_infer.py --model <path> --dataset data/testdata.json --framework fusion_infer
  python -m examples.unified_infer --model <path> --dataset data/testdata.json
  或安装后: routeinfra-infer --model <path> --dataset data/testdata.json --framework fusion_infer
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from routeinfra.examples.unified_infer import main

if __name__ == "__main__":
    sys.exit(main())
