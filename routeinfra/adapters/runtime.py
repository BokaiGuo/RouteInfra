# SPDX-License-Identifier: Apache-2.0
"""Executable runtime probes and managed OpenAI-compatible server processes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from routeinfra.contracts import ExecutionProfile, FailureCode, ModelVariant


class RuntimeProbeState(str, Enum):
    EXECUTABLE = "executable"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class RuntimeProbe:
    name: str
    state: RuntimeProbeState
    command: tuple[str, ...]
    detail: str
    failure_code: Optional[FailureCode] = None
    elapsed_ms: float = 0.0


def _failure_code(output: str) -> FailureCode:
    normalized = output.lower()
    abi_markers = ("undefined symbol", "abi", "failed to load", "incompatible")
    if any(marker in normalized for marker in abi_markers):
        return FailureCode.RUNTIME_ABI_MISMATCH
    return FailureCode.RUNTIME_UNHEALTHY


class CommandRuntimeAdapter:
    """A probe that proves a runtime command can execute successfully."""

    def __init__(self, *, name: str, probe_command: Sequence[str], timeout_s: float = 20.0) -> None:
        self.name = name
        self.probe_command = tuple(str(item) for item in probe_command)
        self.timeout_s = timeout_s

    def probe(self) -> RuntimeProbe:
        started = time.perf_counter()
        try:
            result = subprocess.run(
                self.probe_command,
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                env=dict(os.environ),
            )
        except FileNotFoundError as exc:
            return RuntimeProbe(
                name=self.name,
                state=RuntimeProbeState.UNAVAILABLE,
                command=self.probe_command,
                detail=str(exc),
                failure_code=FailureCode.RUNTIME_NOT_INSTALLED,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
        except subprocess.TimeoutExpired as exc:
            return RuntimeProbe(
                name=self.name,
                state=RuntimeProbeState.UNAVAILABLE,
                command=self.probe_command,
                detail=f"probe timed out after {exc.timeout}s",
                failure_code=FailureCode.RUNTIME_UNHEALTHY,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
        output = "\n".join(part for part in (result.stdout, result.stderr) if part).strip()
        detail = output[-4000:] or f"process exited with status {result.returncode}"
        if result.returncode == 0:
            return RuntimeProbe(
                name=self.name,
                state=RuntimeProbeState.EXECUTABLE,
                command=self.probe_command,
                detail=detail,
                elapsed_ms=(time.perf_counter() - started) * 1000.0,
            )
        return RuntimeProbe(
            name=self.name,
            state=RuntimeProbeState.UNAVAILABLE,
            command=self.probe_command,
            detail=detail,
            failure_code=_failure_code(output),
            elapsed_ms=(time.perf_counter() - started) * 1000.0,
        )


CommandFactory = Callable[[ModelVariant, ExecutionProfile, str, int], Sequence[str]]


def _runtime_environment(profile: ExecutionProfile) -> dict[str, str]:
    """Build a child-only environment from the selected execution profile."""
    environment = dict(os.environ)
    configured = profile.options.get("environment")
    if isinstance(configured, Mapping):
        environment.update({str(key): str(value) for key, value in configured.items()})
    if profile.engine == "vllm" and profile.options.get("attention_backend"):
        environment["VLLM_ATTENTION_BACKEND"] = str(profile.options["attention_backend"])
    return environment


class ManagedRuntimeAdapter(CommandRuntimeAdapter):
    """Lifecycle manager for one external OpenAI-compatible runtime process."""

    def __init__(
        self,
        *,
        name: str,
        probe_command: Sequence[str],
        command_factory: CommandFactory,
        timeout_s: float = 20.0,
    ) -> None:
        super().__init__(name=name, probe_command=probe_command, timeout_s=timeout_s)
        self.command_factory = command_factory
        self.process: Optional[subprocess.Popen[str]] = None
        self.endpoint: Optional[str] = None
        self.log_path: Optional[Path] = None
        self._log_handle = None

    def diagnostic_tail(self, max_bytes: int = 8000) -> str:
        """Return the managed server log tail for fail-closed receipts."""
        if self.log_path is None or not self.log_path.is_file():
            return ""
        try:
            with self.log_path.open("rb") as handle:
                handle.seek(0, 2)
                size = handle.tell()
                handle.seek(max(0, size - max_bytes))
                return handle.read(max_bytes).decode("utf-8", errors="replace").strip()
        except OSError:
            return ""

    def build_command(
        self,
        model: ModelVariant,
        profile: ExecutionProfile,
        host: str,
        port: int,
    ) -> tuple[str, ...]:
        return tuple(str(item) for item in self.command_factory(model, profile, host, port))

    def start(
        self,
        model: ModelVariant,
        profile: ExecutionProfile,
        *,
        host: str = "127.0.0.1",
        port: int,
        log_path: str | Path,
    ) -> None:
        if self.process is not None and self.process.poll() is None:
            raise RuntimeError(f"{self.name} is already running")
        command = self.build_command(model, profile, host, port)
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = self.log_path.open("a", encoding="utf-8")
        self.process = subprocess.Popen(
            command,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
            env=_runtime_environment(profile),
        )
        self.endpoint = f"http://{host}:{port}"

    def wait_ready(self, timeout_s: float = 300.0) -> None:
        if self.process is None or self.endpoint is None:
            raise RuntimeError(f"{self.name} has not been started")
        deadline = time.monotonic() + timeout_s
        opener = build_opener(ProxyHandler({}))
        last_error = ""
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                detail = f"{self.name} exited with status {self.process.returncode}"
                tail = self.diagnostic_tail()
                if tail:
                    detail += f"; server log tail:\n{tail}"
                raise RuntimeError(detail)
            try:
                with opener.open(f"{self.endpoint}/v1/models", timeout=1.0) as response:
                    if 200 <= response.status < 300:
                        return
            except (OSError, URLError) as exc:
                last_error = str(exc)
            time.sleep(0.1)
        raise TimeoutError(f"{self.name} readiness timed out: {last_error}")

    def generate_smoke(self, model_name: str, prompt: str = "Say OK") -> dict:
        if self.endpoint is None:
            raise RuntimeError(f"{self.name} has not been started")
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 2,
            "temperature": 0,
        }
        request = Request(
            f"{self.endpoint}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with build_opener(ProxyHandler({})).open(request, timeout=self.timeout_s) as response:
                result = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")
            except OSError:
                pass
            # Base-model tokenizers, such as GPT2, may have no chat template.
            # Retry the equivalent OpenAI completion request only for that
            # explicit protocol error; unrelated HTTP failures stay visible.
            if "chat template" not in detail.lower():
                raise
            completion_payload = {
                "model": model_name,
                "prompt": prompt,
                "max_tokens": 2,
                "temperature": 0,
            }
            completion_request = Request(
                f"{self.endpoint}/v1/completions",
                data=json.dumps(completion_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with build_opener(ProxyHandler({})).open(
                completion_request, timeout=self.timeout_s
            ) as response:
                result = json.loads(response.read().decode("utf-8"))
        if not isinstance(result, dict) or not result.get("choices"):
            raise RuntimeError(f"{self.name} returned no generated choices")
        return result

    def start_process(self, model_path: str, config: dict) -> Optional[subprocess.Popen]:
        """简化的进程启动接口，用于 receipt 生成工具。"""
        # 创建临时 ModelVariant 和 ExecutionProfile
        from routeinfra.contracts import ModelVariant, ExecutionProfile

        model = ModelVariant(
            model_id=model_path,
            variant_id=model_path.split('/')[-1] if '/' in model_path else model_path,
            dtype=config.get("dtype", "auto"),
        )

        profile = ExecutionProfile(
            engine=self.name,
            options=config,
        )

        import tempfile
        log_file = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.log')
        log_path = log_file.name
        log_file.close()

        self.start(
            model=model,
            profile=profile,
            host="127.0.0.1",
            port=config.get("port", 8000),
            log_path=log_path,
        )

        return self.process

    def check_readiness(self, base_url: str, timeout_s: float = 120.0) -> bool:
        """简化的就绪检查接口，用于 receipt 生成工具。"""
        self.endpoint = base_url
        try:
            self.wait_ready(timeout_s=timeout_s)
            return True
        except (TimeoutError, RuntimeError):
            return False

    def generate_smoke_test(
        self,
        base_url: str,
        model_id: str,
        prompt: str = "Hello",
        max_tokens: int = 10
    ) -> dict:
        """简化的烟测接口，用于 receipt 生成工具。"""
        self.endpoint = base_url
        try:
            result = self.generate_smoke(model_name=model_id, prompt=prompt)

            # 提取响应文本
            response_text = ""
            if result.get("choices"):
                choice = result["choices"][0]
                if "message" in choice:
                    response_text = choice["message"].get("content", "")
                elif "text" in choice:
                    response_text = choice["text"]

            return {
                "success": True,
                "response": response_text,
                "raw": result,
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
            }

    def chat(self, payload: dict, *, timeout_s: Optional[float] = None) -> dict:
        if self.endpoint is None:
            raise RuntimeError(f"{self.name} has not been started")
        request = Request(
            f"{self.endpoint}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with build_opener(ProxyHandler({})).open(
            request, timeout=timeout_s or self.timeout_s
        ) as response:
            result = json.loads(response.read().decode("utf-8"))
        if not isinstance(result, dict):
            raise RuntimeError(f"{self.name} returned a non-object chat response")
        return result

    def stop(self, timeout_s: float = 10.0) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5.0)
        self.process = None
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None


def _vllm_command(model: ModelVariant, profile: ExecutionProfile, host: str, port: int) -> Sequence[str]:
    options = profile.options
    command = [
        "vllm",
        "serve",
        str(options.get("model_path") or model.model_id),
        "--host",
        host,
        "--port",
        str(port),
        "--served-model-name",
        model.variant_id,
        "--dtype",
        model.dtype,
    ]
    if options.get("gpu_memory_utilization") is not None:
        command.extend(["--gpu-memory-utilization", str(options["gpu_memory_utilization"])])
    if options.get("max_model_len") is not None:
        command.extend(["--max-model-len", str(options["max_model_len"])])
    if options.get("tensor_parallel_size") is not None:
        command.extend(["--tensor-parallel-size", str(options["tensor_parallel_size"])])
    if options.get("pipeline_parallel_size") is not None:
        command.extend(["--pipeline-parallel-size", str(options["pipeline_parallel_size"])])
    if options.get("swap_space") is not None:
        command.extend(["--swap-space", str(options["swap_space"])])
    if options.get("cpu_offload_gb") is not None:
        command.extend(["--cpu-offload-gb", str(options["cpu_offload_gb"])])
    if options.get("quantization"):
        command.extend(["--quantization", str(options["quantization"])])
    if options.get("trust_remote_code"):
        command.append("--trust-remote-code")
    if options.get("enforce_eager"):
        command.append("--enforce-eager")
    if options.get("enable_prefix_caching") is False:
        command.append("--no-enable-prefix-caching")
    return command


def _sglang_command(model: ModelVariant, profile: ExecutionProfile, host: str, port: int) -> Sequence[str]:
    options = profile.options
    command = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(options.get("model_path") or model.model_id),
        "--host",
        host,
        "--port",
        str(port),
        "--served-model-name",
        model.variant_id,
        "--dtype",
        model.dtype,
    ]
    if options.get("gpu_memory_utilization") is not None:
        command.extend(["--mem-fraction-static", str(options["gpu_memory_utilization"])])
    if options.get("max_model_len") is not None:
        command.extend(["--context-length", str(options["max_model_len"])])
    if options.get("tensor_parallel_size") is not None:
        command.extend(["--tp-size", str(options["tensor_parallel_size"])])
    if options.get("pipeline_parallel_size") is not None:
        command.extend(["--pp-size", str(options["pipeline_parallel_size"])])
    if options.get("trust_remote_code"):
        command.append("--trust-remote-code")
    if options.get("enforce_eager"):
        command.append("--disable-cuda-graph")
    return command


def _trtllm_command(model: ModelVariant, profile: ExecutionProfile, host: str, port: int) -> Sequence[str]:
    options = profile.options
    return [
        "trtllm-serve",
        str(options.get("model_path") or model.model_id),
        "--host",
        host,
        "--port",
        str(port),
    ]


class VLLMRuntimeAdapter(ManagedRuntimeAdapter):
    def __init__(self) -> None:
        super().__init__(name="vllm", probe_command=["vllm", "serve", "--help"], command_factory=_vllm_command)


class SGLangRuntimeAdapter(ManagedRuntimeAdapter):
    def __init__(self) -> None:
        super().__init__(
            name="sglang",
            probe_command=[sys.executable, "-m", "sglang.launch_server", "--help"],
            command_factory=_sglang_command,
        )


class TensorRTLLMRuntimeAdapter(ManagedRuntimeAdapter):
    def __init__(self) -> None:
        super().__init__(
            name="tensorrt_llm",
            probe_command=["trtllm-serve", "--help"],
            command_factory=_trtllm_command,
        )


def builtin_runtime_adapters() -> dict[str, CommandRuntimeAdapter]:
    return {
        "fusion_infer": CommandRuntimeAdapter(
            name="fusion_infer",
            probe_command=[sys.executable, "-c", "import routeinfra.fusion_infer"],
        ),
        "vllm": VLLMRuntimeAdapter(),
        "sglang": SGLangRuntimeAdapter(),
        "tensorrt_llm": TensorRTLLMRuntimeAdapter(),
        "ollama": CommandRuntimeAdapter(name="ollama", probe_command=["ollama", "--version"]),
    }
