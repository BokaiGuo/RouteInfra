# Migrating from AI Framework

RouteInfra intentionally uses a new namespace and command prefix. `import aiframework` and `aif-*` commands are not retained.

```bash
routeinfra-migrate old-config.yaml --output route-experiment.yaml
```

| Legacy framework | RouteInfra engine | RouteInfra profile |
| --- | --- | --- |
| `native_vllm` | `fusion_infer` | `native_vllm` |
| `vllm_style` / `vllm_flexkv` | `fusion_infer` | `vllm_style` |
| `sglang` | `fusion_infer` | `sglang` |
| `mooncake` | `fusion_infer` | `mooncake` |

These names represented FusionInfer presets. They do not migrate into external runtime claims. Environment variables now use `ROUTEINFRA_`. Benchmark schema v2, request metrics, KV events and random-seed behavior remain the research compatibility surfaces.
