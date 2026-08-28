#!/usr/bin/env python3
"""
Ray 分布式推理引擎
将现有推理引擎包装为 Ray Actor，支持分布式推理
"""

from scripts.unified.unified_inference_framework import (
    BaseInferenceEngine,
    InferenceConfig,
    InferenceResult,
    InferenceFramework,
    ParallelStrategy,
    UnifiedInferenceRunner
)
import ray
import torch
import time
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass, asdict
import sys
import os

# 添加项目根目录到路径（必须在导入项目模块之前）
sys.path.insert(0, os.path.abspath(os.path.join(
    os.path.dirname(__file__), '../../../..')))


@ray.remote(num_gpus=1)
class RayInferenceActor:
    """Ray Actor 包装的推理引擎"""

    def __init__(self, config_dict: Dict[str, Any], actor_id: int = 0):
        """
        初始化 Ray 推理 Actor

        Args:
            config_dict: 推理配置字典
            actor_id: Actor ID，用于标识不同的 Actor
        """
        self.actor_id = actor_id
        self.config = self._dict_to_config(config_dict)
        self.runner = None
        self.initialized = False

    def _dict_to_config(self, config_dict: Dict[str, Any]) -> InferenceConfig:
        """将字典转换为 InferenceConfig"""
        # 转换 framework 和 parallel_strategy
        if isinstance(config_dict.get('framework'), str):
            config_dict['framework'] = InferenceFramework(
                config_dict['framework'])
        if isinstance(config_dict.get('parallel_strategy'), str):
            config_dict['parallel_strategy'] = ParallelStrategy(
                config_dict['parallel_strategy'])

        return InferenceConfig(**config_dict)

    def initialize(self) -> bool:
        """初始化推理引擎"""
        try:
            print(f"[Actor {self.actor_id}] 初始化推理引擎...")
            self.runner = UnifiedInferenceRunner(self.config)
            self.initialized = True
            print(f"[Actor {self.actor_id}] 推理引擎初始化完成")
            return True
        except Exception as e:
            print(f"[Actor {self.actor_id}] 初始化失败: {e}")
            return False

    def run_inference_batch(self, requests: List[Tuple[str, int, int]]) -> Dict[str, Any]:
        """
        运行批量推理

        Args:
            requests: 推理请求列表，每个请求为 (prompt, input_len, output_len)

        Returns:
            推理结果字典
        """
        if not self.initialized:
            if not self.initialize():
                return {
                    'success': False,
                    'error': 'Failed to initialize inference engine',
                    'actor_id': self.actor_id
                }

        try:
            print(f"[Actor {self.actor_id}] 处理 {len(requests)} 个请求")
            result = self.runner.run_inference(requests)

            # 转换为可序列化的字典
            return {
                'success': True,
                'actor_id': self.actor_id,
                'elapsed_time': result.elapsed_time,
                'input_tokens': result.input_tokens,
                'output_tokens': result.output_tokens,
                'outputs': result.outputs,
                'memory_usage': result.memory_usage,
                'num_requests': len(requests)
            }
        except Exception as e:
            print(f"[Actor {self.actor_id}] 推理失败: {e}")
            import traceback
            traceback.print_exc()
            return {
                'success': False,
                'error': str(e),
                'actor_id': self.actor_id
            }

    def get_status(self) -> Dict[str, Any]:
        """获取 Actor 状态"""
        return {
            'actor_id': self.actor_id,
            'initialized': self.initialized,
            'gpu_available': torch.cuda.is_available(),
            'gpu_id': torch.cuda.current_device() if torch.cuda.is_available() else None
        }

    def cleanup(self):
        """清理资源"""
        if self.runner and self.runner.engine:
            self.runner.engine.cleanup()
        self.initialized = False


class RayDistributedInferenceEngine:
    """Ray 分布式推理引擎管理器"""

    def __init__(
        self,
        config: InferenceConfig,
        num_actors: int = 1,
        ray_address: Optional[str] = None
    ):
        """
        初始化 Ray 分布式推理引擎

        Args:
            config: 推理配置
            num_actors: Actor 数量（通常等于 GPU 数量）
            ray_address: Ray 集群地址（None 表示本地启动）
        """
        self.config = config
        self.num_actors = num_actors
        self.actors = []

        # 初始化 Ray（如果尚未初始化）
        if not ray.is_initialized():
            if ray_address:
                ray.init(address=ray_address)
            else:
                ray.init(ignore_reinit_error=True)

        print(f"🚀 Ray 集群已初始化")
        print(f"   - 可用资源: {ray.available_resources()}")
        print(f"   - 集群资源: {ray.cluster_resources()}")

    def create_actors(self) -> List[RayInferenceActor]:
        """创建推理 Actor"""
        print(f"📦 创建 {self.num_actors} 个推理 Actor...")

        # 将配置转换为字典
        config_dict = asdict(self.config)
        config_dict['framework'] = self.config.framework.value
        config_dict['parallel_strategy'] = self.config.parallel_strategy.value

        # 创建多个 Actor
        self.actors = [
            RayInferenceActor.remote(config_dict, actor_id=i)
            for i in range(self.num_actors)
        ]

        # 初始化所有 Actor
        print("🔧 初始化所有 Actor...")
        init_futures = [actor.initialize.remote() for actor in self.actors]
        init_results = ray.get(init_futures)

        successful = sum(init_results)
        print(f"✅ {successful}/{self.num_actors} 个 Actor 初始化成功")

        if successful == 0:
            raise RuntimeError("所有 Actor 初始化失败")

        return self.actors

    def run_inference(
        self,
        requests: List[Tuple[str, int, int]],
        batch_size: Optional[int] = None
    ) -> InferenceResult:
        """
        运行分布式推理

        Args:
            requests: 推理请求列表
            batch_size: 每个 Actor 的批次大小（None 表示自动分配）

        Returns:
            推理结果
        """
        if not self.actors:
            self.create_actors()

        # 将请求分配给不同的 Actor
        if batch_size is None:
            # 自动分配：将请求均匀分配给所有 Actor
            requests_per_actor = len(requests) // len(self.actors)
            remainder = len(requests) % len(self.actors)

            batches = []
            start_idx = 0
            for i, actor in enumerate(self.actors):
                # 前 remainder 个 Actor 多分配一个请求
                end_idx = start_idx + requests_per_actor + \
                    (1 if i < remainder else 0)
                batches.append((actor, requests[start_idx:end_idx]))
                start_idx = end_idx
        else:
            # 固定批次大小
            batches = []
            for i, actor in enumerate(self.actors):
                start_idx = i * batch_size
                end_idx = min(start_idx + batch_size, len(requests))
                if start_idx < len(requests):
                    batches.append((actor, requests[start_idx:end_idx]))

        # 并行执行所有批次
        print(f"🚀 在 {len(batches)} 个 Actor 上并行执行推理...")
        start_time = time.time()

        futures = [
            actor.run_inference_batch.remote(batch_requests)
            for actor, batch_requests in batches
        ]

        results = ray.get(futures)
        elapsed_time = time.time() - start_time

        # 合并结果
        all_outputs = []
        all_input_tokens = []
        all_output_tokens = []
        all_memory_usage = {}

        for result in results:
            if result.get('success'):
                all_outputs.extend(result.get('outputs', []))
                all_input_tokens.extend(result.get('input_tokens', []))
                all_output_tokens.extend(result.get('output_tokens', []))
                # 合并内存使用情况
                for key, value in result.get('memory_usage', {}).items():
                    all_memory_usage[key] = value

        # 创建 InferenceResult
        return InferenceResult(
            elapsed_time=elapsed_time,
            input_tokens=all_input_tokens,
            output_tokens=all_output_tokens,
            outputs=all_outputs,
            memory_usage=all_memory_usage,
            config=self.config
        )

    def get_actor_status(self) -> List[Dict[str, Any]]:
        """获取所有 Actor 的状态"""
        if not self.actors:
            return []

        futures = [actor.get_status.remote() for actor in self.actors]
        return ray.get(futures)

    def cleanup(self):
        """清理所有 Actor"""
        if self.actors:
            print("🧹 清理所有 Actor...")
            cleanup_futures = [actor.cleanup.remote() for actor in self.actors]
            ray.get(cleanup_futures)
            self.actors = []

        # 可选：关闭 Ray（通常保留以便后续使用）
        # ray.shutdown()
