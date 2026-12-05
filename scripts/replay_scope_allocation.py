"""Two-state matched broad-scope allocation pilot for explicit i/j GEMM tiling."""

import argparse
import difflib
import hashlib
import json
import re
from pathlib import Path

from pycparser import c_parser, c_ast, plyparser
from scripts.evolve_feedback_trial import (
    FIXTURE,
    MODEL,
    prepare,
    propose,
    write_json,
    SQLiteResearchStore,
)
from scripts.evolve_locality_trial import win
from routeinfra.research.performance_evolution.harness import artifact_digest

EXPR = "a[i*n+k] * b[k*n+j]"
TILE = """    for (unsigned ii=0; ii<n; ii+=16)
        for (unsigned jj=0; jj<n; jj+=16)
            for (unsigned i=ii; i<n && i<ii+16; ++i)
                for (unsigned j=jj; j<n && j<jj+16; ++j)
                    for (unsigned k=0; k<n; ++k)
                        c[i*n+j] += a[i*n+k] * b[k*n+j];
"""


def bounds(src, wide):
    start = src.index("{\n") + 2 if wide else src.index(EXPR)
    stop = src.rindex("}") if wide else start + len(EXPR)
    return start, stop


def audit(src, child, wide):
    lo, hi = bounds(src, wide)
    prefix, suffix = src[:lo], src[hi:]
    if not child.startswith(prefix) or not child.endswith(suffix):
        return "violation"
    region = child[len(prefix) : -len(suffix)]
    if not wide and not re.fullmatch(r"[a-zA-Z0-9_\[\]()*+\s-]+", region):
        return "violation"
    # Reject region escapes, additional top-level definitions and directives.
    if "#" in region or "\\" in region:
        return "unsupported"
    try:
        body = re.sub(r"/\*.*?\*/|//[^\n]*", "", child, flags=re.S)
        ast = c_parser.CParser().parse(
            body.replace("#include <stdint.h>", "typedef unsigned uint32_t;")
        )
    except plyparser.ParseError:
        return "uncertain"
    if len(ast.ext) != 2 or not isinstance(ast.ext[-1], c_ast.FuncDef):
        return "violation"
    return "noop" if child == src else "admitted"


def run(previous, out):
    out.mkdir(parents=True, exist_ok=False)
    cards = json.loads((previous / "results.json").read_text())["attempts"]
    acc = (FIXTURE / "accumulator/kernel.c").read_text()
    seed = (FIXTURE / "seed/kernel.c").read_text()
    j, k = [f"for (unsigned {v} = 0; {v} < n; ++{v})" for v in "jk"]
    sources = {
        "s11-first": acc,
        "s33-first": seed.replace(j, "@").replace(k, j).replace("@", k),
    }
    histories = {s: cards[s]["result"] for s in sources}
    for s, source in sources.items():
        assert artifact_digest(previous / s) == histories[s]["artifact"]
        assert (previous / s / "kernel.c").read_text() == source
    priority = min(sources, key=lambda s: histories[s]["speedup"])
    cases = {
        "check": [(1, 4294967295), (17, 271)],
        "bench": [(377, 277), (410, 281)],
        "integration": [(137, 283), (205, 293)],
    }
    seeds = (1033, 1011, 1022)
    write_json(
        out / "protocol.json",
        {
            "model": MODEL,
            "histories": histories,
            "seeds": seeds,
            "history_wide": priority,
            "permuted_wide": next(s for s in sources if s != priority),
            "policy": "rank historical search speedup ascending; K=1 of two per seed; nonidentity permutation",
            "inputs": cases,
            "comparison": "30 balanced pairs against the exact parent",
            "primary": "explicit i and j tile loops bounding the indices actually used; inspect source, ambiguous=unknown",
            "win": "scope-admitted, tiled, correct, lower paired 95% speedup bound >1.15",
            "budget": "one call per state/policy/seed, 768 generated tokens, no repair",
        },
    )
    store = SQLiteResearchStore(out / "receipts.sqlite3")
    store.create_experiment(
        "feedback",
        manifest_digest=hashlib.sha256(
            (out / "protocol.json").read_bytes()
        ).hexdigest(),
    )
    evaluate = {
        s: prepare(out / ("oracle-" + s), cases, 30, trusted_baseline_source=src)
        for s, src in sources.items()
    }
    lo, hi = bounds(acc, True)
    gate = {}
    for label, region in (
        ("tile", TILE),
        (
            "unroll",
            acc[lo:hi].replace(
                "for (unsigned k = 0; k < n; ++k)\n                sum += a[i*n+k] * b[k*n+j];",
                """unsigned k=0;
            for (; k+1<n; k+=2) {
                sum += a[i*n+k]*b[k*n+j]; sum += a[i*n+k+1]*b[(k+1)*n+j];
            }
            if(k<n) sum += a[i*n+k]*b[k*n+j];""",
            ),
        ),
    ):
        child = acc[:lo] + region + acc[hi:]
        assert (
            audit(acc, child, True) == "admitted"
            and audit(acc, child, False) == "violation"
        )
        root = out / label
        root.mkdir()
        (root / "kernel.c").write_text(child)
        gate[label] = evaluate["s11-first"](root, label, store)
        if not gate[label]["eligible"]:
            raise RuntimeError(f"control failed: {label}")
    write_json(out / "controls.json", gate)
    rows = {}
    for i, number in enumerate(seeds):
        for s, src in sources.items():
            for policy in (
                ("history", "permuted") if i % 2 == 0 else ("permuted", "history")
            ):
                wide = (s == priority) == (policy == "history")
                label = f"{policy}-{s}-{number}"
                obs = {
                    "history": histories[s],
                    "desired_transform": "explicitly tile i and j if allowed",
                    "scope": (
                        "edit only the GEMM function body"
                        if wide
                        else "edit only the multiplication RHS: " + EXPR
                    ),
                    "guard": "Preserve all bytes outside the region. If infeasible, keep unchanged.",
                }
                root, usage, error = propose(out, label, src, obs, number)
                child = (root / "kernel.c").read_text() if not error else ""
                admission = audit(src, child, wide) if not error else "proposal_failed"
                (root / "transition.diff").write_text(
                    "".join(
                        difflib.unified_diff(
                            src.splitlines(True),
                            child.splitlines(True),
                            "parent",
                            "proposal",
                        )
                    )
                )
                # Only source belongs in the evaluator's hashed tree.
                (root / "transition.diff").rename(out / (label + ".diff"))
                card = (
                    evaluate[s](root, label, store) if admission == "admitted" else None
                )
                rows[label] = {
                    "wide": wide,
                    "scope": admission,
                    "usage": usage,
                    "error": error,
                    "evaluation": card,
                    "performance_win": bool(card and win(card)),
                }
                write_json(out / "results.json", rows)
                print(
                    label,
                    admission,
                    card and card.get("speedup", card.get("failure")),
                    flush=True,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.previous, args.out)
