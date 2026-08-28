# Contributing to RouteInfra

RouteInfra is licensed under Apache-2.0. Contributions are provided under that license.

```bash
pip install -e '.[dev,serve]'
pytest -q
```

Use tests before implementation for behavior changes. Keep runtime-specific dependencies optional and fail closed when unavailable.

Do not equate package import, command help, mock output or a fixture with real execution evidence. `verified` requires the exact device, runtime, model, tokenizer and profile in the receipt. Cross-engine KV remains `experimental` until tensor export/import and output equivalence are validated. Preserve negative results and do not persist raw prompts in Controller artifacts.
