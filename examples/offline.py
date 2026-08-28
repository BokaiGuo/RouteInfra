#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
离线推理入口（委托 routeinfra-infer）。

用法:
  python examples/offline.py --model <path> [--dataset data/testdata.json]
  python -m examples.offline --model <path>
  或安装后: routeinfra-infer --model <path> --dataset data/testdata.json --framework fusion_infer
"""
import sys
from pathlib import Path

# 确保项目根目录在 path 中
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

# 委托给 routeinfra 统一推理
from routeinfra.examples.unified_infer import main

if __name__ == "__main__":
    sys.exit(main())
