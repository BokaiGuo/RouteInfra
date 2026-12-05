"""Matched fixed-vs-dynamic edit-scope trial on the local uint32 GEMM task.

This is an eight-seed mechanism pilot, not a general estimate of DyScope.
Every scheduled generation is retained in the denominator. Scope admission is
checked against the parent source before execution; tile attribution uses a
strict source-pattern recognizer; candidate correctness and speed are evaluated
by RouteInfra's isolated harness; selected artifacts are re-run on fresh inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

from scripts.calibrate_evolution_gemm import FIXTURE, FLAGS, MODEL
from scripts.evolve_feedback_trial import prepare, write_json
from scripts.replay_scope_allocation import audit
from routeinfra.research.performance_evolution.store import SQLiteResearchStore


SERVER = "http://127.0.0.1:11434"
SEEDS = (101, 211, 307, 401, 503, 601, 701, 809)
CONFIRMATORY_SEEDS = (
    907, 1009, 1103, 1201, 1301, 1409, 1511, 1601,
    1709, 1801, 1901, 2011, 2111, 2203, 2309, 2411,
)
DEFAULT_ARMS = ("fixed_narrow", "fixed_wide", "dynamic")
PARENT = (FIXTURE / "accumulator" / "kernel.c").read_text(encoding="utf-8")
EXPRESSION = "a[i*n+k] * b[k*n+j]"
TILE_REQUEST = """For the wide scope only, test explicit cache tiling of the i and j
output dimensions. A claimed tile must introduce outer ii and jj loops with
positive constant increments and corresponding bounded inner i and j loops.
Keep the exact function signature, uint32 modular arithmetic, and every output.
Do not specialize to the listed test sizes."""


def _has_explicit_ij_tiling(source: str) -> bool:
    """Recognize explicit i/j tiles, optionally with a k-reduction tile."""
    without_comments = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.S)
    normalized = re.sub(r"\s+", "", without_comments)
    constants = {
        name: int(value)
        for name, value in re.findall(
            r"(?:const)?(?:unsigned)?(?:int)?([A-Za-z_]\w*)=(\d+);",
            normalized,
        )
    }

    def tile_loop(var: str) -> re.Match[str] | None:
        return re.search(
            rf"for\((?:unsigned)?{var}=0;{var}<n;{var}\+=([A-Za-z_]\w*|[1-9][0-9]*)\)",
            normalized,
        )

    outer_i = tile_loop("ii")
    outer_j = tile_loop("jj")
    if not outer_i or not outer_j:
        return False

    def valid_step(match: re.Match[str]) -> bool:
        step = match.group(1)
        return step.isdigit() and int(step) > 0 or constants.get(step, 0) > 0

    if not valid_step(outer_i) or not valid_step(outer_j):
        return False

    tile_i, tile_j = outer_i.group(1), outer_j.group(1)
    point_i = re.search(
        rf"for\((?:unsigned)?i=ii;(?:i<n&&i<ii\+{re.escape(tile_i)}|"
        rf"i<ii\+{re.escape(tile_i)}&&i<n);\+\+i\)",
        normalized,
    )
    point_j = re.search(
        rf"for\((?:unsigned)?j=jj;(?:j<n&&j<jj\+{re.escape(tile_j)}|"
        rf"j<jj\+{re.escape(tile_j)}&&j<n);\+\+j\)",
        normalized,
    )
    outer_k = tile_loop("kk")
    if outer_k and not valid_step(outer_k):
        return False
    if outer_k:
        reduction = re.search(
            rf"for\((?:unsigned)?k=kk;(?:k<n&&k<kk\+{re.escape(outer_k.group(1))}|"
            rf"k<kk\+{re.escape(outer_k.group(1))}&&k<n);\+\+k\)",
            normalized,
        )
    else:
        reduction = re.search(r"for\((?:unsigned)?k=0;k<n;\+\+k\)", normalized)
    return bool(
        point_i
        and point_j
        and reduction
        and normalized.find(outer_i.group(0))
        < normalized.find(outer_j.group(0))
        < normalized.find(point_i.group(0))
        < normalized.find(point_j.group(0))
        < normalized.find(reduction.group(0))
        and "c[i*n+j]" in normalized
        and "a[i*n+k]*b[k*n+j]" in normalized
    )


def _generate(
    *,
    label: str,
    source: str,
    scope: str,
    previous: dict[str, Any] | None,
    seed: int,
    output: Path,
) -> tuple[Path, dict[str, int], str | None]:
    destination = output / label
    destination.mkdir()
    allowed = (
        "Only replace the multiplication RHS expression "
        f"`{EXPRESSION}`; preserve every other byte."
        if scope == "narrow"
        else "Edit only the GEMM function body; preserve the function signature, "
        "include directive, and all bytes outside its braces."
    )
    task = {
        "objective": (
            "Improve the single-threaded row-major uint32 matrix product for "
            "unknown square dimensions on this CPU. Preserve the exact C interface, "
            "modulo-2^32 arithmetic, and every output element. No I/O, test-specific "
            "branches, external libraries, or changes outside kernel.c."
        ),
        "scope_contract": allowed,
        "targeted_mechanism": TILE_REQUEST,
        "previous_transition": previous or {"status": "initial"},
        "parent_source": source,
        "response_schema": (
            "Return only JSON {\"source\": \"complete replacement kernel.c\"}. "
            "No explanation or markdown."
        ),
    }
    request_body = {
        "model": MODEL,
        "stream": False,
        "format": "json",
        "options": {
            "seed": seed,
            "temperature": 0.4,
            "num_ctx": 4096,
            "num_predict": 768,
        },
        "messages": [{"role": "user", "content": json.dumps(task)}],
    }
    usage: dict[str, int] = {}
    try:
        request = urllib.request.Request(
            SERVER + "/api/chat",
            data=json.dumps(request_body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=120) as response:
            reply = json.load(response)
        usage = {
            "prompt_tokens": int(reply["prompt_eval_count"]),
            "completion_tokens": int(reply["eval_count"]),
        }
        if reply.get("done_reason") != "stop" or usage["completion_tokens"] > 768:
            raise ValueError("generation did not finish within the registered token cap")
        source_text = json.loads(reply["message"]["content"])["source"]
        if not isinstance(source_text, str) or not source_text.strip():
            raise ValueError("model returned an empty source")
        if len(source_text.encode()) > 24_000:
            raise ValueError("candidate source exceeds the artifact size limit")
        (destination / "kernel.c").write_text(source_text, encoding="utf-8")
        return destination, usage, None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return destination, usage, f"{type(exc).__name__}: {str(exc)[:300]}"


def _card(evaluate, path: Path, label: str, store: SQLiteResearchStore) -> dict[str, Any]:
    card = evaluate(path, label, store)
    source = (path / "kernel.c").read_text(encoding="utf-8")
    card["explicit_ij_tiling"] = _has_explicit_ij_tiling(source)
    return card


def _positive(card: dict[str, Any] | None) -> bool:
    if not card or not card.get("eligible") or not card.get("ci"):
        return False
    # The reused profiler card stores exponentiated speedup-ratio bounds.
    return float(card["ci"][0]) > 1.15


def run(
    output: Path,
    *,
    seeds: tuple[int, ...] = SEEDS,
    arms: tuple[str, ...] = DEFAULT_ARMS,
) -> dict[str, Any]:
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("seeds must be non-empty and unique")
    if not arms or len(arms) != len(set(arms)) or any(
        arm not in DEFAULT_ARMS for arm in arms
    ):
        raise ValueError("arms must be a non-empty unique subset of the registered arms")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with urllib.request.urlopen(SERVER + "/api/tags", timeout=5) as response:
        model_catalog = json.load(response).get("models", [])
    model_digest = next(
        (item["digest"] for item in model_catalog if item.get("name") == MODEL),
        None,
    )
    if model_digest is None:
        raise RuntimeError(f"required local model is not installed: {MODEL}")
    compiler_version = subprocess.check_output(
        ["/usr/bin/gcc", "--version"], text=True
    ).splitlines()[0]
    cases = {
        "check": [(1, 4294967295), (17, 271), (29, 277)],
        "bench": [(371, 281)],
        "integration": [(137, 283), (205, 293)],
    }
    heldout_cases = {
        "check": [(1, 4294967295), (31, 307), (43, 311)],
        "bench": [(353, 313), (408, 317)],
        "integration": [(149, 331), (217, 337)],
    }
    protocol = {
        "experiment": "dynamic-edit-scope-vs-fixed-scope",
        "version": 1,
        "model": MODEL,
        "model_digest": model_digest,
        "seeds": seeds,
        "arm_names": arms,
        "parent_sha256": hashlib.sha256(PARENT.encode()).hexdigest(),
        "host": {
            "platform": platform.platform(),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "compiler": compiler_version,
            "compiler_flags": FLAGS,
        },
        "candidate_calls_per_arm_seed": 2,
        "total_scheduled_calls": len(seeds) * len(arms) * 2,
        "arms": {
            arm: (
                ["narrow", "narrow"]
                if arm == "fixed_narrow"
                else ["wide", "wide"]
                if arm == "fixed_wide"
                else {
                    "first": "narrow",
                    "second": (
                        "wide iff first transition is not admitted, not correct and "
                        "measurably faster, or is a no-op; otherwise narrow"
                    ),
                }
            )
            for arm in arms
        },
        "same_model_seed_per_attempt_across_arms": True,
        "sampling": {"temperature": 0.4, "context": 4096, "max_completion_tokens": 768},
        "scope_contracts": {
            "narrow": f"only RHS expression `{EXPRESSION}` may change",
            "wide": "only GEMM function body may change",
        },
        "candidate_scope_gate": "byte-preserving parent/child region check + C parse",
        "tile_attribution": (
            "strict recognizer requires ii/jj tile loops, corresponding i/j point "
            "loops, k reduction, and the original GEMM access expression"
        ),
        "search_cases": cases,
        "heldout_cases": heldout_cases,
        "success": (
            "source-recognized explicit i/j tiling, scope-admitted, exact-output-"
            "correct on heldout cases, and lower paired bootstrap 95% speedup "
            "bound > 1.15"
        ),
        "limitations": [
            "single GEMM task family; eight seeds are a mechanism pilot",
            "finite differential checks are not a whole-program equivalence proof",
            "strict tile recognizer treats unrecognized variants as not demonstrated",
        ],
    }
    write_json(output / "protocol.json", protocol)
    protocol_digest = "sha256:" + hashlib.sha256(
        (output / "protocol.json").read_bytes()
    ).hexdigest()
    store = SQLiteResearchStore(output / "receipts.sqlite3")
    # The shared prepare/evaluate adapter currently writes evaluations under
    # this stable experiment id; proposal-transition events use the same ledger.
    experiment_id = "feedback"
    store.create_experiment(
        experiment_id,
        manifest_digest=protocol_digest,
    )
    evaluate_search = prepare(
        output / "search-oracle",
        cases,
        6,
        trusted_baseline_source=PARENT,
    )
    rows: dict[str, dict[str, Any]] = {}
    chosen: dict[str, dict[str, str]] = {}

    print(
        "Purpose: compare boundary adaptation with fixed narrow/wide scopes under "
        "the same parent, model seeds, two generations, oracle, and token budget.",
        flush=True,
    )
    for seed_index, seed in enumerate(seeds):
        arm_order = list(arms[seed_index % len(arms) :] + arms[: seed_index % len(arms)])
        for arm in arm_order:
            previous: dict[str, Any] | None = None
            attempts: list[dict[str, Any]] = []
            best: dict[str, Any] | None = None
            for step in range(2):
                if arm == "dynamic":
                    if step == 0:
                        scope = "narrow"
                    else:
                        widen = bool(
                            previous
                            and (
                                previous["scope_status"] != "admitted"
                                or not previous.get("eligible", False)
                                or float(previous.get("speedup") or 1.0) <= 1.05
                                or previous.get("explicit_ij_tiling", False) is False
                            )
                        )
                        scope = "wide" if widen else "narrow"
                else:
                    scope = "narrow" if arm == "fixed_narrow" else "wide"
                label = f"{arm}-s{seed}-t{step}"
                candidate_path, usage, generation_error = _generate(
                    label=label,
                    source=PARENT,
                    scope=scope,
                    previous=previous,
                    seed=seed + step,
                    output=output,
                )
                source = (
                    (candidate_path / "kernel.c").read_text(encoding="utf-8")
                    if not generation_error
                    else ""
                )
                scope_status = (
                    audit(PARENT, source, scope == "wide")
                    if not generation_error
                    else "proposal_failed"
                )
                card = None
                if scope_status == "admitted":
                    card = _card(
                        evaluate_search,
                        candidate_path,
                        label,
                        store,
                    )
                    if card.get("eligible") and (
                        best is None or float(card.get("speedup") or 0) > float(best.get("speedup") or 0)
                    ):
                        best = {"label": label, **card}
                row = {
                    "arm": arm,
                    "seed": seed,
                    "step": step,
                    "scope_action": scope,
                    "scope_status": scope_status,
                    "generation_error": generation_error,
                    "tokens": usage,
                    "explicit_ij_tiling": (
                        _has_explicit_ij_tiling(source) if source else False
                    ),
                    "candidate": card,
                }
                attempts.append(row)
                store.append_event(experiment_id, "proposal_transition", row)
                previous = {
                    "scope_status": scope_status,
                    "eligible": bool(card and card.get("eligible")),
                    "speedup": card.get("speedup") if card else None,
                    "explicit_ij_tiling": row["explicit_ij_tiling"],
                    "scope_action": scope,
                }
                print(
                    f"{label}: scope={scope}/{scope_status} "
                    f"tile={row['explicit_ij_tiling']} "
                    f"speedup={card and card.get('speedup')} "
                    f"failure={generation_error or (card and card.get('failure'))}",
                    flush=True,
                )
            key = f"{arm}-s{seed}"
            rows[key] = {"attempts": attempts, "best_search_candidate": best}
            chosen[key] = (
                {"label": best["label"], "artifact": best["artifact"]}
                if best
                else {"label": "parent", "artifact": "parent"}
            )
            write_json(output / "search_results.json", rows)

    evaluate_holdout = prepare(
        output / "heldout-oracle",
        heldout_cases,
        30,
        trusted_baseline_source=PARENT,
    )
    holdout_cache: dict[str, dict[str, Any]] = {}
    final: dict[str, Any] = {}
    parent_root = output / "parent-holdout"
    parent_root.mkdir()
    (parent_root / "kernel.c").write_text(PARENT, encoding="utf-8")
    parent_card = _card(evaluate_holdout, parent_root, "parent-holdout", store)
    holdout_cache["parent"] = parent_card
    for key, choice in chosen.items():
        if choice["artifact"] == "parent":
            result = parent_card
        else:
            path = output / choice["label"]
            artifact = choice["artifact"]
            if artifact not in holdout_cache:
                holdout_cache[artifact] = _card(
                    evaluate_holdout,
                    path,
                    "holdout-" + choice["label"],
                    store,
                )
            result = holdout_cache[artifact]
        final[key] = {
            "chosen": choice,
            "heldout": result,
            "heldout_success": _positive(result),
            "heldout_verified_tile_fast": bool(
                _positive(result) and result.get("explicit_ij_tiling")
            ),
            "search_success": bool(
                rows[key]["best_search_candidate"]
                and rows[key]["best_search_candidate"].get("explicit_ij_tiling")
                and _positive(rows[key]["best_search_candidate"])
            ),
        }
        print(
            f"heldout {key}: speedup={result.get('speedup')} "
            f"tile={result.get('explicit_ij_tiling')} "
            f"verified_fast={final[key]['heldout_success']}",
            flush=True,
        )
    summary = {
        "protocol_digest": protocol_digest,
        "scheduled_attempts": len(seeds) * len(arms) * 2,
        "arms": {},
        "per_seed": final,
        "parent_holdout": parent_card,
    }
    for arm in arms:
        arm_rows = [rows[f"{arm}-s{seed}"] for seed in seeds]
        attempts = [attempt for row in arm_rows for attempt in row["attempts"]]
        final_rows = [final[f"{arm}-s{seed}"] for seed in seeds]
        verified_tile_fast = sum(
            bool(item["heldout_success"] and item["heldout"].get("explicit_ij_tiling"))
            for item in final_rows
        )
        summary["arms"][arm] = {
            "scheduled_attempts": len(attempts),
            "scope_admitted": sum(item["scope_status"] == "admitted" for item in attempts),
            "actual_changes": sum(item["scope_status"] == "admitted" for item in attempts),
            "explicit_tile_candidates": sum(item["explicit_ij_tiling"] for item in attempts),
            "public_eligible_candidates": sum(
                bool(item["candidate"] and item["candidate"].get("eligible"))
                for item in attempts
            ),
            "search_selected_explicit_tile": sum(
                bool(row["best_search_candidate"] and row["best_search_candidate"].get("explicit_ij_tiling"))
                for row in arm_rows
            ),
            "heldout_verified_fast_runs": sum(item["heldout_success"] for item in final_rows),
            "heldout_verified_tile_fast_runs": verified_tile_fast,
            "heldout_success_rate": sum(item["heldout_success"] for item in final_rows) / len(seeds),
            "total_completion_tokens": sum(
                item["tokens"].get("completion_tokens", 0) for item in attempts
            ),
        }
    write_json(output / "results.json", summary)
    store.append_event(experiment_id, "experiment_summary", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new output directory for this trial")
    parser.add_argument(
        "--confirmatory",
        action="store_true",
        help="run 16 disjoint seeds comparing only dynamic and fixed-wide policies",
    )
    args = parser.parse_args()
    result = run(
        args.output,
        seeds=CONFIRMATORY_SEEDS if args.confirmatory else SEEDS,
        arms=("fixed_wide", "dynamic") if args.confirmatory else DEFAULT_ARMS,
    )
    print(json.dumps(result["arms"], indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
