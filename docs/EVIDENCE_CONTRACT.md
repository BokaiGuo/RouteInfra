# Evidence Contract

- `verified`: exact model/profile/device runtime completed required checks and the receipt is unexpired.
- `experimental`: implemented and bounded, but missing a production validation gate.
- `unavailable`: a structured failure prevents use in the observed environment.

A capability receipt binds node, device, runtime, exact model, profile, checks, metrics and validity. A verified receipt requires `load=true` and `generate=true`.

Cross-model and non-equivalent variants require a quality receipt with benchmark identity, dataset digest, normalized score and sample count. Missing or expired quality evidence is a hard rejection.

A route receipt records privacy-safe request features, every candidate, predicted metrics, rejection codes, the selected signed plan and an optional shadow plan. Raw prompts are excluded.

The repository currently proves contracts, in-process control flow, synthetic RouteIR graph parity, executable probes and existing FusionInfer tests. It does not yet prove a production Kubernetes cluster, repaired TensorRT-LLM runtime, released-model RouteIR parity, or universal cross-engine KV reuse.
