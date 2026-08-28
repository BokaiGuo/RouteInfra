# Contributing to RouteInfra

RouteInfra is licensed under Apache-2.0. Contributions are provided under that license.

```bash
pip install -e '.[dev,serve]'
pytest -q
```

Use tests before implementation for behavior changes. Keep runtime-specific dependencies optional and fail closed when unavailable.

Do not equate package import, command help, mock output or a fixture with real execution evidence. `verified` requires the exact device, runtime, model, tokenizer and profile in the receipt. Cross-engine KV remains `experimental` until tensor export/import and output equivalence are validated. Preserve negative results and do not persist raw prompts in Controller artifacts.

## Adding a component plugin

Start with a manifest and a contract test. Declare the narrowest truthful role:
vLLM/SGLang are engine and scheduler integrations; LMCache/FlexKV/Mooncake are
KV and transport integrations. Do not vend upstream source into RouteInfra.

The plugin must expose a read-only probe and record dependency, ABI, driver,
device, runtime, protocol, and topology requirements. A package probe may only
produce `available` or `executable`; `verified` requires a real model
load/generate receipt and an independent composition receipt. Update
[COMPATIBILITY_MATRIX.md](docs/COMPATIBILITY_MATRIX.md) when the public support
surface changes.

See [PLUGIN_PROTOCOL.md](docs/PLUGIN_PROTOCOL.md) for the entry-point and
lifecycle contract, and [RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md) for
promotion gates.
