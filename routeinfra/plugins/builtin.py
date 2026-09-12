# SPDX-License-Identifier: Apache-2.0
"""Official-integration manifests for common open-source inference components.

These adapters deliberately stop at executable/package discovery. A model-specific
load-and-generate receipt is required before a plugin can participate in a verified
execution composition.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import socket
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from routeinfra.contracts import ExecutionProfile, FailureCode, ModelVariant
from routeinfra.evidence import classify_execution_failure

from .types import ComponentRole, DeviceSnapshot, PluginProbeResult, PluginState, RoutePluginManifest


class PluginLifecycleError(RuntimeError):
    """Structured failure raised by a plugin lifecycle operation."""

    def __init__(self, failure_code: FailureCode, detail: str) -> None:
        super().__init__(detail)
        self.failure_code = failure_code
        self.detail = detail


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@dataclass(frozen=True)
class BuiltinPlugin:
    manifest: RoutePluginManifest
    module_name: Optional[str] = None
    distribution: Optional[str] = None
    command: tuple[str, ...] = ()
    runtime_adapter_name: Optional[str] = None

    def capabilities(self) -> RoutePluginManifest:
        return self.manifest

    def health_check(self, device: DeviceSnapshot | None = None) -> PluginProbeResult:
        if self.runtime_adapter_name:
            from routeinfra.adapters import builtin_runtime_adapters

            runtime_probe = builtin_runtime_adapters()[self.runtime_adapter_name].probe()
            return PluginProbeResult(
                plugin_id=self.manifest.plugin_id,
                version=runtime_probe.name,
                state=(
                    PluginState.EXECUTABLE
                    if runtime_probe.failure_code is None
                    else PluginState.UNAVAILABLE
                ),
                checks={"executable": runtime_probe.failure_code is None},
                detail=runtime_probe.detail,
                failure_code=runtime_probe.failure_code,
            )
        return self.probe(device)

    def load(
        self,
        *,
        model: ModelVariant,
        profile: ExecutionProfile,
        device: DeviceSnapshot,
    ) -> Any:
        """Fail closed until an integration supplies model lifecycle hooks.

        A package import or command probe cannot establish that a component
        can load this exact model on this exact device. Official integrations
        may wrap this object and implement the same method after producing a
        model-specific capability receipt.
        """
        if not self.runtime_adapter_name:
            raise PluginLifecycleError(
                FailureCode.CAPABILITY_UNVERIFIED,
                f"plugin {self.manifest.plugin_id!r} has no generic model loader; "
                "use an official integration adapter",
            )
        from routeinfra.adapters import ManagedRuntimeAdapter, builtin_runtime_adapters

        adapter = builtin_runtime_adapters()[self.runtime_adapter_name]
        if not isinstance(adapter, ManagedRuntimeAdapter):
            raise PluginLifecycleError(
                FailureCode.RUNTIME_UNHEALTHY,
                f"runtime adapter {self.runtime_adapter_name!r} cannot manage a server process",
            )
        probe = adapter.probe()
        if probe.failure_code is not None:
            raise PluginLifecycleError(
                probe.failure_code,
                f"runtime probe failed: {probe.detail}",
            )
        options = profile.options
        host = str(options.get("host") or "127.0.0.1")
        port = int(options.get("port") or _free_port())
        log_path = Path(str(options.get("log_path") or f"./routeinfra-plugin-logs/{self.manifest.plugin_id}.log"))
        try:
            adapter.start(model, profile, host=host, port=port, log_path=log_path)
            adapter.wait_ready(float(options.get("load_timeout_s") or 300.0))
            adapter.generate_smoke(model.variant_id)
        except Exception as exc:
            adapter.stop()
            detail = f"{self.manifest.plugin_id} model load/generate failed: {type(exc).__name__}: {exc}"
            log_tail = adapter.diagnostic_tail()
            if log_tail:
                detail += f"\nserver log tail:\n{log_tail}"
            raise PluginLifecycleError(
                classify_execution_failure(RuntimeError(detail)),
                detail,
            ) from exc
        return adapter

    def unload(self, runtime: Any) -> None:
        close = getattr(runtime, "close", None) or getattr(runtime, "stop", None)
        if callable(close):
            close()

    def probe(self, device: DeviceSnapshot | None = None) -> PluginProbeResult:
        if device is not None and self.manifest.supported_devices:
            allowed = {item.lower() for item in self.manifest.supported_devices}
            if device.device_kind.lower() not in allowed:
                return PluginProbeResult(
                    plugin_id=self.manifest.plugin_id,
                    version=self.manifest.version,
                    state=PluginState.UNAVAILABLE,
                    failure_code=FailureCode.DEVICE_UNSUPPORTED,
                    detail=f"device kind {device.device_kind!r} is not supported",
                )

        checks: dict[str, bool] = {}
        version = self.manifest.version
        if self.module_name:
            checks["module"] = importlib.util.find_spec(self.module_name) is not None
            if not checks["module"]:
                return PluginProbeResult(
                    plugin_id=self.manifest.plugin_id,
                    version=version,
                    state=PluginState.UNAVAILABLE,
                    checks=checks,
                    failure_code=FailureCode.DEPENDENCY_MISSING,
                    detail=f"module {self.module_name!r} is not installed",
                )
        if self.distribution:
            try:
                version = importlib.metadata.version(self.distribution)
                checks["distribution"] = True
            except importlib.metadata.PackageNotFoundError:
                checks["distribution"] = False
                return PluginProbeResult(
                    plugin_id=self.manifest.plugin_id,
                    version=version,
                    state=PluginState.UNAVAILABLE,
                    checks=checks,
                    failure_code=FailureCode.DEPENDENCY_MISSING,
                    detail=f"distribution {self.distribution!r} is not installed",
                )
        if self.command:
            executable = shutil.which(self.command[0]) is not None
            checks["command"] = executable
            if not executable:
                return PluginProbeResult(
                    plugin_id=self.manifest.plugin_id,
                    version=version,
                    state=PluginState.UNAVAILABLE,
                    checks=checks,
                    failure_code=FailureCode.RUNTIME_NOT_INSTALLED,
                    detail=f"command {self.command[0]!r} is not installed",
                )
            try:
                result = subprocess.run(self.command, check=False, capture_output=True, text=True, timeout=10)
            except subprocess.TimeoutExpired:
                return PluginProbeResult(
                    plugin_id=self.manifest.plugin_id,
                    version=version,
                    state=PluginState.UNAVAILABLE,
                    checks=checks,
                    failure_code=FailureCode.RUNTIME_UNHEALTHY,
                    detail="executable probe timed out",
                )
            checks["executable"] = result.returncode == 0
            if result.returncode != 0:
                detail = (result.stdout + "\n" + result.stderr).strip()[-2000:]
                return PluginProbeResult(
                    plugin_id=self.manifest.plugin_id,
                    version=version,
                    state=PluginState.UNAVAILABLE,
                    checks=checks,
                    failure_code=FailureCode.RUNTIME_UNHEALTHY,
                    detail=detail or f"probe exited with status {result.returncode}",
                )
        return PluginProbeResult(
            plugin_id=self.manifest.plugin_id,
            version=version,
            state=PluginState.EXECUTABLE if self.command or self.module_name == "routeinfra" else PluginState.AVAILABLE,
            checks=checks,
            detail="discovered; model-specific execution receipt is still required",
        )


def _manifest(
    plugin_id: str,
    roles: Sequence[ComponentRole],
    *,
    version: str = "0",
    dependencies: Sequence[str] = (),
    commands: Sequence[str] = (),
    abi: Sequence[str] = (),
    drivers: Sequence[str] = (),
    topology: Optional[dict[str, Any]] = None,
    provides: Sequence[str] = (),
    requires: Sequence[str] = (),
    devices: Sequence[str] = (),
    runtimes: Sequence[str] = (),
    architectures: Sequence[str] = (),
    dtypes: Sequence[str] = (),
    layouts: Sequence[str] = (),
) -> RoutePluginManifest:
    return RoutePluginManifest(
        plugin_id=plugin_id,
        version=version,
        license="Apache-2.0",
        source_repository={
            "vllm": "https://github.com/vllm-project/vllm",
            "sglang": "https://github.com/sgl-project/sglang",
            "lmcache": "https://github.com/LMCache/LMCache",
            "flexkv": "https://github.com/taco-project/FlexKV",
            "mooncake": "https://github.com/kvcache-ai/Mooncake",
            "fusion_infer": "https://github.com/BokaiGuo/RouteInfra",
            "torch": "https://pytorch.org/",
            "cpu": "https://www.python.org/",
        }.get(plugin_id, "https://github.com/BokaiGuo/RouteInfra"),
        roles=tuple(roles),
        dependencies=tuple(dependencies),
        external_commands=tuple(commands),
        abi_requirements=tuple(abi),
        driver_requirements=tuple(drivers),
        topology_requirements=dict(topology or {}),
        provides_protocols=tuple(provides),
        requires_protocols=tuple(requires),
        supported_devices=tuple(devices),
        supported_runtimes=tuple(runtimes),
        supported_architectures=tuple(architectures),
        supported_dtypes=tuple(dtypes),
        supported_kv_layouts=tuple(layouts),
    )


def builtin_plugins() -> tuple[BuiltinPlugin, ...]:
    return (
        BuiltinPlugin(
            _manifest("fusion_infer", (ComponentRole.ENGINE, ComponentRole.SCHEDULER, ComponentRole.KV_STORE), runtimes=("fusion_infer",)),
            module_name="routeinfra.fusion_infer",
        ),
        BuiltinPlugin(
            _manifest(
                "vllm",
                (ComponentRole.ENGINE, ComponentRole.SCHEDULER),
                dependencies=("vllm",),
                commands=("vllm", "serve", "--help"),
                provides=("openai", "vllm_kv_connector"),
                runtimes=("vllm",),
            ),
            module_name="vllm",
            distribution="vllm",
            command=("vllm", "serve", "--help"),
            runtime_adapter_name="vllm",
        ),
        BuiltinPlugin(
            _manifest(
                "sglang",
                (ComponentRole.ENGINE, ComponentRole.SCHEDULER),
                dependencies=("sglang",),
                commands=("python", "-m", "sglang.launch_server", "--help"),
                provides=("openai", "sglang_kv_connector"),
                runtimes=("sglang",),
            ),
            module_name="sglang",
            distribution="sglang",
            runtime_adapter_name="sglang",
        ),
        BuiltinPlugin(
            _manifest("lmcache", (ComponentRole.KV_STORE,), dependencies=("lmcache",), provides=("kv_connector", "lmcache_serde"), runtimes=("vllm", "sglang")),
            module_name="lmcache",
            distribution="lmcache",
        ),
        BuiltinPlugin(
            _manifest("flexkv", (ComponentRole.KV_STORE, ComponentRole.KV_TRANSPORT), dependencies=("flexkv",), provides=("kv_connector", "flexkv_transport"), runtimes=("vllm", "sglang", "tensorrt_llm")),
            module_name="flexkv",
        ),
        BuiltinPlugin(
            _manifest("mooncake", (ComponentRole.KV_STORE, ComponentRole.KV_TRANSPORT), dependencies=("mooncake-transfer-engine",), provides=("mooncake_store", "mooncake_transfer"), devices=("cuda", "rocm", "cpu")),
            module_name="mooncake",
            distribution="mooncake-transfer-engine",
        ),
        BuiltinPlugin(
            _manifest("torch", (ComponentRole.KERNEL_PROVIDER,), provides=("torch", "kernel"), devices=("cuda", "rocm", "ascend", "cpu")),
            module_name="torch",
            distribution="torch",
        ),
        BuiltinPlugin(
            _manifest("cpu", (ComponentRole.DEVICE_BACKEND,), devices=("cpu",), provides=("cpu",)),
        ),
        BuiltinPlugin(
            _manifest("cuda", (ComponentRole.DEVICE_BACKEND,), devices=("cuda",), provides=("cuda", "nccl")),
            module_name="torch",
            distribution="torch",
        ),
        BuiltinPlugin(
            _manifest("rocm", (ComponentRole.DEVICE_BACKEND,), devices=("rocm",), provides=("rocm", "rccl")),
            module_name="torch",
            distribution="torch",
        ),
        BuiltinPlugin(
            _manifest("ascend", (ComponentRole.DEVICE_BACKEND,), devices=("ascend",), provides=("ascend",)),
            module_name="torch_npu",
            distribution="torch-npu",
        ),
    )


def builtin_plugin_registry():
    from .registry import PluginRegistry
    from .connectors import flexkv_connector_plugin

    registry = PluginRegistry()
    for plugin in builtin_plugins():
        if plugin.manifest.plugin_id == "flexkv":
            plugin = flexkv_connector_plugin(plugin)
        registry.register(plugin)
    return registry
