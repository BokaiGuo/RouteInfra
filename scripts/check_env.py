#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
环境检查脚本

检查运行环境是否满足要求，包括：
- Python 版本
- 依赖包版本
- GPU 可用性
- CUDA 版本
- 系统资源
"""

import sys
import platform
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import psutil


def check_python_version() -> Tuple[bool, str]:
    """检查 Python 版本"""
    version = sys.version_info
    required = (3, 8)
    current = (version.major, version.minor)
    
    if current >= required:
        return True, f"Python {version.major}.{version.minor}.{version.micro}"
    else:
        return False, f"Python {version.major}.{version.minor}.{version.micro} (需要 >= {required[0]}.{required[1]})"


def check_package(package_name: str) -> Tuple[bool, str]:
    """检查包是否安装"""
    try:
        module = __import__(package_name)
        version = getattr(module, "__version__", "未知版本")
        return True, version
    except ImportError:
        return False, "未安装"


def check_gpu() -> Tuple[bool, Dict[str, any]]:
    """检查 GPU 可用性"""
    if not torch.cuda.is_available():
        return False, {"available": False, "count": 0, "devices": []}
    
    device_count = torch.cuda.device_count()
    devices = []
    for i in range(device_count):
        device_name = torch.cuda.get_device_name(i)
        memory_total = torch.cuda.get_device_properties(i).total_memory / 1024**3
        devices.append({
            "index": i,
            "name": device_name,
            "memory_gb": memory_total,
        })
    
    return True, {
        "available": True,
        "count": device_count,
        "devices": devices,
        "cuda_version": torch.version.cuda,
    }


def check_system_resources() -> Dict[str, any]:
    """检查系统资源"""
    cpu_count = psutil.cpu_count()
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage("/")
    
    return {
        "cpu_count": cpu_count,
        "memory_total_gb": memory.total / 1024**3,
        "memory_available_gb": memory.available / 1024**3,
        "memory_percent": memory.percent,
        "disk_total_gb": disk.total / 1024**3,
        "disk_free_gb": disk.free / 1024**3,
        "disk_percent": disk.percent,
    }


def check_required_packages() -> Dict[str, Tuple[bool, str]]:
    """检查必需的包"""
    required_packages = [
        "torch",
        "transformers",
        "tqdm",
        "pandas",
        "numpy",
    ]
    
    results = {}
    for package in required_packages:
        results[package] = check_package(package)
    
    return results


def main():
    """主函数"""
    print("=" * 60)
    print("环境检查")
    print("=" * 60)
    
    all_ok = True
    
    # 检查 Python 版本
    print("\n[1] Python 版本检查")
    ok, version = check_python_version()
    status = "✓" if ok else "✗"
    print(f"  {status} {version}")
    if not ok:
        all_ok = False
    
    # 检查系统信息
    print("\n[2] 系统信息")
    print(f"  操作系统: {platform.system()} {platform.release()}")
    print(f"  架构: {platform.machine()}")
    
    # 检查系统资源
    print("\n[3] 系统资源")
    resources = check_system_resources()
    print(f"  CPU 核心数: {resources['cpu_count']}")
    print(f"  内存: {resources['memory_total_gb']:.2f} GB "
          f"(可用: {resources['memory_available_gb']:.2f} GB)")
    print(f"  磁盘: {resources['disk_total_gb']:.2f} GB "
          f"(可用: {resources['disk_free_gb']:.2f} GB)")
    
    # 检查 GPU
    print("\n[4] GPU 检查")
    gpu_ok, gpu_info = check_gpu()
    if gpu_ok:
        print(f"  ✓ CUDA 可用 (版本: {gpu_info['cuda_version']})")
        print(f"  ✓ GPU 数量: {gpu_info['count']}")
        for device in gpu_info['devices']:
            print(f"    - GPU {device['index']}: {device['name']} "
                  f"({device['memory_gb']:.2f} GB)")
    else:
        print("  ✗ GPU 不可用")
        all_ok = False
    
    # 检查必需的包
    print("\n[5] 依赖包检查")
    packages = check_required_packages()
    for package, (ok, version) in packages.items():
        status = "✓" if ok else "✗"
        if ok:
            print(f"  {status} {package}: {version}")
        else:
            print(f"  {status} {package}: {version}")
            all_ok = False
    
    # 总结
    print("\n" + "=" * 60)
    if all_ok:
        print("✓ 环境检查通过")
        sys.exit(0)
    else:
        print("✗ 环境检查未通过，请修复上述问题")
        sys.exit(1)


if __name__ == "__main__":
    main()

