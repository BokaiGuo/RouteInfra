# SPDX-License-Identifier: Apache-2.0
"""Bounded OpenAI-compatible planner; only allowlisted menu choices can run."""

from dataclasses import asdict
import json
import math

import httpx

from .serving_probe_policy import Decision, KEEP


class ServingPlanner:
    def __init__(self, url, model, *, max_tokens, seed, timeout_s, api_key=None):
        if not model or type(max_tokens) is not int or max_tokens < 1 or timeout_s <= 0:
            raise ValueError("invalid planner setup")
        self.url, self.model = url, model
        self.max_tokens, self.seed, self.timeout_s = max_tokens, seed, timeout_s
        self.headers = {} if api_key is None else {"Authorization": f"Bearer {api_key}"}
        self.calls = []

    async def __call__(self, view):
        menu = {"action": [KEEP, *sorted(view.allowed)], "probe": sorted(view.probes)}
        data = {"baseline": view.baseline, "observations": view.observations, "menu": menu,
                "probe_costs": {k: asdict(v) for k, v in view.probes.items()},
                "remaining_s": round(view.remaining_s, 3), "context": view.context,
                "dag": view.semantics}
        receipt = {"input_tokens": None, "output_tokens": None, "error": None}
        self.calls.append(receipt)
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s, headers=self.headers) as client:
                response = await client.post(self.url, json={
                    "model": self.model, "temperature": 0, "seed": self.seed,
                    "max_tokens": self.max_tokens, "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content":
                         "Select one allowed action or probe. Null observations are unavailable. "
                         "Return JSON with kind, key, estimate, hypothesis and a falsifier. "
                         "Keep both text fields brief and do not return reasoning traces."},
                        {"role": "user", "content": json.dumps(data, sort_keys=True, allow_nan=False)},
                    ],
                })
                response.raise_for_status()
            result = response.json()
            usage = result["usage"]
            receipt.update(input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"])
            if (type(receipt["input_tokens"]) is not int or receipt["input_tokens"] <= 0
                    or type(receipt["output_tokens"]) is not int
                    or not 0 < receipt["output_tokens"] <= self.max_tokens):
                raise ValueError("missing or violated token accounting")
            choice = result["choices"][0]
            if choice["finish_reason"] != "stop":
                raise ValueError("incomplete planner output")
            obj = json.loads(choice["message"]["content"])
            kind, key, estimate = obj["kind"], obj["key"], obj["estimate"]
            if (not isinstance(kind, str) or key not in menu.get(kind, ())
                    or type(estimate) not in (float, int) or not math.isfinite(estimate)
                    or not all(isinstance(obj[k], str) and 0 < len(obj[k]) <= 300
                               for k in ("hypothesis", "falsifier"))):
                raise ValueError("invalid planner choice")
            receipt.update({k: obj[k] for k in ("kind", "key", "hypothesis", "falsifier")})
            return Decision(kind, key, estimate)
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            receipt["error"] = type(exc).__name__
            raise ValueError("planner call failed") from exc
