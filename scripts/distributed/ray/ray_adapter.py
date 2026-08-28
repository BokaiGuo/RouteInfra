#!/usr/bin/env python3
"""
Ray 适配器
将 Ray 分布式推理引擎集成到统一框架中
"""

from scripts.unified.unified_inference_framework import (
    BaseInferenceEngine,
    InferenceConfig,
    InferenceResult,
    ParallelStrategy
)
from scripts.distributed.ray.ray_inference_engine import RayDistributedInferenceEngine
import sys
import os
from typing import List, Tuple, Optional

# 添加项目根目录到路径（必须在导入项目模块之前）
sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), '../../../..')))


class RayInferenceEngine(BaseInferenceEngine):
    """Ray 分布式推理引擎适配器"""

    def __init__(self, config: InferenceConfig, num_actors: int = 1, ray_address: Optional[str] = None):
        """
        初始化 Ray 推理引擎

        Args:
            config: 推理配置
            num_actors: Actor 数量
            ray_address: Ray 集群地址
        """
        super().__init__(config)
        self.num_actors = num_actors
        self.ray_address = ray_address
        self.ray_engine = None

    def load_model(self) -> None:
        """加载模型（Ray 会在 Actor 中加载）"""
        # Ray 引擎会在需要时自动加载模型
        if self.ray_engine is None:
            self.ray_engine = RayDistributedInferenceEngine(
                config=self.config,
                num_actors=self.num_actors,
                ray_address=self.ray_address
            )
        print("✅ Ray 分布式引擎已准备就绪")

    def load_tokenizer(self) -> None:
        """加载 tokenizer（Ray 会在 Actor 中加载）"""
        # Tokenizer 会在 Actor 初始化时加载
        if self.ray_engine is None:
            self.load_model()
        print("✅ Tokenizer 将在 Actor 中加载")

    def run_inference(self, requests: List[Tuple[str, int, int]]) -> InferenceResult:
        """运行分布式推理"""
        if self.ray_engine is None:
            self.load_model()

        # 使用 Ray 引擎运行推理
        result = self.ray_engine.run_inference(requests)
        return result

    def cleanup(self) -> None:
        """清理资源"""
        if self.ray_engine:
            self.ray_engine.cleanup()
            self.ray_engine = None
        super().cleanup()
