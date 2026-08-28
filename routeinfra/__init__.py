# SPDX-License-Identifier: Apache-2.0
"""RouteInfra evidence-gated routing and execution infrastructure.

FusionInfer, its KV control plane, and scheduler remain the first deep
research backend of the broader RouteInfra control plane.
"""

__version__ = "0.1.0"

from routeinfra.core.engines import EngineRunConfig, EngineRunResult, get_engine_class
from routeinfra.core.data import InferenceRequest, prepare_requests
from routeinfra.core.presets import merge_preset_extra, preset_choices, resolve_framework_selection
from routeinfra.fusion_infer.engine import FusionEngine, FusionEngineConfig, GenerateResult
from routeinfra.runtime import (
    AsyncFusionInferServer,
    AsyncRequestEvent,
    AsyncRequestHandle,
    AsyncRequestResult,
)
from routeinfra.routing import (
    DeviceInfo,
    EnvironmentSnapshot,
    ModelInfo,
    RouteDecision,
    RouteInfraRouter,
    RouteSelectionError,
    RuntimeInfo,
    WorkloadProfile,
    discover_environment,
    EvidenceRouter,
    LinearOfflineRanker,
    NoFeasiblePlan,
    RoutingCandidate,
    ShadowUCBPolicy,
)
from routeinfra.contracts import (
    CandidateAssessment,
    CapabilityReceipt,
    CapabilityState,
    ExecutionPlan,
    ExecutionProfile,
    FailureCode,
    ModelVariant,
    QualityReceipt,
    RouteReceipt,
    RouteRequest,
    SLOConstraints,
)
from routeinfra.control import ControllerService, PlanSigner, PlanVerificationError
from routeinfra.sdk import RouteInfraClient
from routeinfra.ir import RouteCompiler, RouteIRExecutor
from routeinfra.composition import (
    CompiledComposition,
    CompositionCompiler,
    PluginCandidate,
    discover_plugin_candidates,
)
from routeinfra.plugins import (
    BuiltinPlugin,
    ComponentBinding,
    ComponentRole,
    ComponentRoutePolicy,
    CompositionReceipt,
    DeviceCapabilityReceipt,
    DeviceSnapshot,
    ExecutionComposition,
    PluginProbe,
    PluginProbeResult,
    PluginLifecycleError,
    PluginCapabilityVerifier,
    OfficialConnectorPlugin,
    flexkv_connector_factory,
    flexkv_connector_plugin,
    PluginRegistry,
    PluginState,
    RouteInfraPlugin,
    RoutePluginManifest,
    builtin_plugin_registry,
    discover_device_capability,
    discover_device_snapshot,
)


def _is_missing_serve_dependency(exc: ModuleNotFoundError) -> bool:
    missing = exc.name or ""
    optional_modules = ("fastapi", "pydantic", "pydantic_core", "starlette", "uvicorn")
    return any(missing == module or missing.startswith(f"{module}.") for module in optional_modules)


_optional_serve_exports: list[str] = []
try:
    from routeinfra.serve import (
        OpenAIChatCompletionsPayload,
        OpenAIResponsesPayload,
        ServeGovernanceConfig,
        ServeRequestPayload,
        create_serving_app,
    )
except ModuleNotFoundError as exc:
    if not _is_missing_serve_dependency(exc):
        raise
else:
    _optional_serve_exports = [
        "OpenAIChatCompletionsPayload",
        "OpenAIResponsesPayload",
        "ServeGovernanceConfig",
        "ServeRequestPayload",
        "create_serving_app",
    ]

# Stable short aliases for the FusionInfer research runtime.
Engine = FusionEngine
EngineConfig = FusionEngineConfig

__all__ = [
    "__version__",
    "EngineRunConfig",
    "EngineRunResult",
    "get_engine_class",
    "InferenceRequest",
    "prepare_requests",
    "merge_preset_extra",
    "preset_choices",
    "resolve_framework_selection",
    "AsyncFusionInferServer",
    "AsyncRequestEvent",
    "AsyncRequestHandle",
    "AsyncRequestResult",
    "FusionEngine",
    "FusionEngineConfig",
    "GenerateResult",
    "Engine",
    "EngineConfig",
    "DeviceInfo",
    "EnvironmentSnapshot",
    "ModelInfo",
    "RouteDecision",
    "RouteInfraRouter",
    "RouteSelectionError",
    "RuntimeInfo",
    "WorkloadProfile",
    "discover_environment",
    "EvidenceRouter",
    "LinearOfflineRanker",
    "NoFeasiblePlan",
    "RoutingCandidate",
    "ShadowUCBPolicy",
    "CandidateAssessment",
    "CapabilityReceipt",
    "CapabilityState",
    "ExecutionPlan",
    "ExecutionProfile",
    "FailureCode",
    "ModelVariant",
    "QualityReceipt",
    "RouteReceipt",
    "RouteRequest",
    "SLOConstraints",
    "ControllerService",
    "PlanSigner",
    "PlanVerificationError",
    "RouteInfraClient",
    "RouteCompiler",
    "RouteIRExecutor",
    "CompiledComposition",
    "CompositionCompiler",
    "PluginCandidate",
    "discover_plugin_candidates",
    "BuiltinPlugin",
    "ComponentBinding",
    "ComponentRole",
    "ComponentRoutePolicy",
    "CompositionReceipt",
    "DeviceCapabilityReceipt",
    "DeviceSnapshot",
    "ExecutionComposition",
    "PluginProbe",
    "PluginProbeResult",
    "PluginLifecycleError",
    "PluginCapabilityVerifier",
    "OfficialConnectorPlugin",
    "flexkv_connector_factory",
    "flexkv_connector_plugin",
    "PluginRegistry",
    "PluginState",
    "RouteInfraPlugin",
    "RoutePluginManifest",
    "builtin_plugin_registry",
    "discover_device_capability",
    "discover_device_snapshot",
] + _optional_serve_exports
