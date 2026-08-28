# SPDX-License-Identifier: Apache-2.0
"""
RouteInfra CLI 入口。
"""

import sys


def main() -> int:
    """主入口：转发到 unified inference。"""
    from routeinfra.examples.unified_infer import main as unified_main
    return unified_main()


if __name__ == "__main__":
    sys.exit(main())
