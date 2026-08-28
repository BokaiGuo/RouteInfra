# RouteInfra Plugin Protocol / 插件协议

RouteInfra uses Python entry points for discovery and a versioned manifest for
compatibility. Discovery is intentionally local and read-only: RouteInfra does
not install packages, change drivers, or rewrite the host environment.

## Entry point

An external adapter can publish:

```toml
[project.entry-points."routeinfra.plugins"]
lmcache = "routeinfra_lmcache:plugin"
flexkv = "routeinfra_flexkv:plugin"
```

The object (or zero-argument factory) must expose a `RoutePluginManifest` and a
`probe(device)` method. The full lifecycle surface is:

```python
class RouteInfraPlugin:
    manifest: RoutePluginManifest

    def probe(self, device=None) -> PluginProbeResult: ...
    def health_check(self, device=None) -> PluginProbeResult: ...
    def capabilities(self) -> RoutePluginManifest: ...
    def load(self, *, model, profile, device): ...
    def unload(self, runtime) -> None: ...
```

Third-party plugins may expose only the discovery minimum while they are being
developed. Such a plugin is visible to `routeinfra-doctor`, but it cannot enter
a verified `ExecutionComposition` until model-specific load/generate evidence
is supplied.

After verification, callers should use
`PluginCapabilityVerifier.promote_probe(plugin, receipt)` when constructing a
`PluginCandidate`. This explicit promotion is what lets the composition
compiler distinguish a model-specific execution receipt from a package probe.

For KV or transport projects whose public API is connector-based, use
`OfficialConnectorPlugin` with an explicit factory. The factory receives the
exact model, profile, and device snapshot. It must reject missing endpoints,
layout metadata, or stub fallbacks; a connector package is not treated as a
local cache merely because initialization failed.

## Roles

Plugins declare one or more roles:

`engine`, `scheduler`, `kv_store`, `kv_transport`, `memory_tier`,
`kernel_provider`, `collective_provider`, and `device_backend`.

The declaration follows the project's public integration boundary. vLLM and
SGLang are initially `engine + scheduler`; LMCache and FlexKV are KV providers;
Mooncake is a KV store plus transport. RouteInfra does not claim single-operator
replacement for an engine unless that engine exposes a stable API for it.

## Evidence states

| State | Meaning |
| --- | --- |
| `available` | Manifest is known, but no executable check has passed. |
| `executable` | Package or command probe passed. |
| `verified` | Exact model, device, runtime, layout and composition executed successfully. |
| `experimental` | Explicitly allowed by policy, but not production evidence. |
| `unavailable` | A dependency, ABI, driver, protocol or runtime gate failed. |

Importability is never promoted to `verified`. A composition receipt is an
independent artifact; compatible component receipts cannot be combined by
inference.

## Manifest example

```python
RoutePluginManifest(
    plugin_id="lmcache",
    version="0.3.0",
    license="Apache-2.0",
    source_repository="https://github.com/LMCache/LMCache",
    roles=(ComponentRole.KV_STORE,),
    dependencies=("lmcache",),
    provides_protocols=("kv_connector", "lmcache_serde"),
    supported_runtimes=("vllm", "sglang"),
    supported_devices=("cuda", "rocm", "cpu"),
    failure_policy="fail_closed",
)
```

The manifest records dependency, command, ABI, driver and topology requirements
so that future adapters can reject a mismatch before a request is assigned.
The `DeviceSnapshot` fingerprint binds those checks to the current node rather
than to a generic machine class.
