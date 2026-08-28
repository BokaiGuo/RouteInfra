# SPDX-License-Identifier: Apache-2.0
"""
核心错误处理模块。

集中定义推理相关异常类型、重试与装饰器工具，供 CLI、tests 及工具层统一使用。
"""

from __future__ import annotations

import logging
import time
import traceback
from functools import wraps
from typing import Any, Callable, Optional, Tuple, Type

logger = logging.getLogger(__name__)


class InferenceError(Exception):
    """推理错误基类。"""


class ModelLoadError(InferenceError):
    """模型加载错误。"""


class InferenceTimeoutError(InferenceError):
    """推理超时错误。"""


class GPUOutOfMemoryError(InferenceError):
    """GPU 内存不足错误。"""


class InferenceErrorHandler:
    """推理错误处理器，提供统一的错误处理与重试逻辑。"""

    def __init__(self, max_retries: int = 3, retry_delay: float = 1.0):
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.logger = logger

    def handle_error(self, error: Exception, context: Optional[dict] = None) -> dict:
        error_info = {
            "error_type": type(error).__name__,
            "error_message": str(error),
            "traceback": traceback.format_exc(),
            "context": context or {},
        }

        if isinstance(error, GPUOutOfMemoryError):
            self.logger.error("GPU 内存不足，建议减少 batch_size 或 max_model_len")
            error_info["suggestion"] = "减少 batch_size 或 max_model_len"
        elif isinstance(error, InferenceTimeoutError):
            self.logger.error("推理超时，建议增加 timeout 或优化模型")
            error_info["suggestion"] = "增加 timeout 或优化模型"
        elif isinstance(error, ModelLoadError):
            self.logger.error("模型加载失败，请检查模型路径和配置")
            error_info["suggestion"] = "检查模型路径和配置"
        else:
            self.logger.error("未知错误: %s", error)

        return error_info

    def retry_on_failure(
        self,
        func: Callable,
        *args,
        retry_exceptions: Tuple[Type[Exception], ...] = (Exception,),
        **kwargs,
    ) -> Any:
        last_exception: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return func(*args, **kwargs)
            except retry_exceptions as exc:
                last_exception = exc
                if attempt < self.max_retries - 1:
                    self.logger.warning(
                        "第 %s 次尝试失败: %s，%s 秒后重试...",
                        attempt + 1,
                        exc,
                        self.retry_delay,
                    )
                    time.sleep(self.retry_delay * (attempt + 1))
                else:
                    self.logger.error("所有 %s 次尝试都失败了", self.max_retries)
                    raise
        if last_exception:
            raise last_exception

    def with_error_handling(self, context: Optional[dict] = None) -> Callable:
        def decorator(func: Callable) -> Callable:
            @wraps(func)
            def wrapper(*args, **kwargs):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    self.handle_error(exc, context)
                    raise

            return wrapper

        return decorator


def retry_on_failure(
    max_retries: int = 3,
    retry_delay: float = 1.0,
    retry_exceptions: Tuple[Type[Exception], ...] = (Exception,),
):
    """通用重试装饰器。"""

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            handler = InferenceErrorHandler(max_retries, retry_delay)
            return handler.retry_on_failure(
                func, *args, retry_exceptions=retry_exceptions, **kwargs
            )

        return wrapper

    return decorator


def handle_gpu_oom(func: Callable) -> Callable:
    """捕获并转化 GPU OOM 异常的装饰器。"""

    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                raise GPUOutOfMemoryError(f"GPU 内存不足: {exc}") from exc
            raise

    return wrapper


__all__ = [
    "InferenceError",
    "ModelLoadError",
    "InferenceTimeoutError",
    "GPUOutOfMemoryError",
    "InferenceErrorHandler",
    "retry_on_failure",
    "handle_gpu_oom",
]
