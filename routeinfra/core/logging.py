# SPDX-License-Identifier: Apache-2.0
"""
核心日志模块。

提供统一的 Logger 配置、JSON 格式输出以及性能日志工具，供 CLI、tests
和工具脚本复用，后续将取代 `utils.logger` 中的历史实现。
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional


class JSONFormatter(logging.Formatter):
    """JSON 格式的日志格式化器。"""

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        if record.exc_info:
            log_entry["exception"] = self.formatException(record.exc_info)

        if hasattr(record, "extra_fields"):
            log_entry.update(record.extra_fields)

        return json.dumps(log_entry, ensure_ascii=False)


def setup_logger(
    name: str,
    log_dir: Path = Path("logs"),
    level: int = logging.INFO,
    use_json: bool = False,
    log_to_file: bool = True,
    log_to_console: bool = True,
) -> logging.Logger:
    """创建并配置指定名称的 logger。

    Args:
        name: Logger name
        log_dir: Directory for log files
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        use_json: Use JSON formatter for structured logging
        log_to_file: Write logs to file
        log_to_console: Write logs to console

    Returns:
        Configured logger instance
    """

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False  # Prevent duplicate logs

    # 避免重复添加处理器
    if logger.handlers:
        return logger

    if log_to_file:
        log_dir.mkdir(parents=True, exist_ok=True)

    if log_to_file:
        log_file = log_dir / f"{name}_{datetime.now().strftime('%Y%m%d')}.log"
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_formatter = JSONFormatter() if use_json else logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

    if log_to_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_formatter = JSONFormatter() if use_json else logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """获取已配置的 logger，若不存在则创建默认配置。"""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger = setup_logger(name)
    return logger


def parse_log_level(level_str: str) -> int:
    """Parse log level string to logging constant.

    Args:
        level_str: Log level string (debug, info, warning, error, critical)

    Returns:
        logging level constant

    Raises:
        ValueError: If level string is invalid
    """
    level_map = {
        'debug': logging.DEBUG,
        'info': logging.INFO,
        'warning': logging.WARNING,
        'error': logging.ERROR,
        'critical': logging.CRITICAL,
    }
    level_str_lower = level_str.lower()
    if level_str_lower not in level_map:
        raise ValueError(
            f"Invalid log level: {level_str}. "
            f"Valid levels: {', '.join(level_map.keys())}"
        )
    return level_map[level_str_lower]


class PerformanceLogger:
    """性能指标日志记录器。"""

    def __init__(self, logger: logging.Logger):
        self.logger = logger
        self.metrics: dict[str, float | int | None] = {}

    def log_inference_metrics(
        self,
        elapsed_time: float,
        throughput: float,
        tokens_per_second: float,
        memory_used: Optional[float] = None,
        gpu_utilization: Optional[float] = None,
        **kwargs,
    ) -> None:
        metrics = {
            "elapsed_time": elapsed_time,
            "throughput": throughput,
            "tokens_per_second": tokens_per_second,
            "memory_used": memory_used,
            "gpu_utilization": gpu_utilization,
            **kwargs,
        }
        self.metrics.update(metrics)
        self.logger.info(f"性能指标: {json.dumps(metrics, ensure_ascii=False)}")

    def get_metrics(self) -> dict:
        return self.metrics.copy()


__all__ = ["JSONFormatter", "setup_logger", "get_logger", "parse_log_level", "PerformanceLogger"]
