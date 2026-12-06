import asyncio
from dataclasses import replace

from routeinfra.research.serving_crossover import MENU, Cell, Gate, assess_crossover
from routeinfra.research.serving_forks import ActionEvidence
from routeinfra.research.serving_probe_policy import Decision, KEEP
from routeinfra.research.serving_stage2_study import dag_inputs, run_case, short_window_gate, summarize
from routeinfra.research.token_serving_replay import TokenStage


def cells():
    for profile in (False, True):
        for state, exact in (("A", "schedule"), ("B", "kv")):
            for trial in range(3):
                for idx, action in enumerate(MENU):
                    queue = (1 if action == exact or state == "B" else 10) if profile else None
                    h2d = int(state == "B" and action != exact) if profile else None
                    yield Cell("f", state, action, trial, (idx - trial) % 3, "input", "output",
                               30, 90 if action == exact else 100, profile=profile,
                               queue_ms=queue, h2d_bytes=h2d, kernels=1 if profile else None,
                               admission=state == "A", cohort_digest="cohort")


def test_matrix_abstains_on_missing_or_nondiscriminative_holdout():
    rows = list(cells())
    assert assess_crossover(rows, families=["f"])["eligible"]
    dropped = assess_crossover(rows[:-1], families=["f", "new"])
    assert not dropped["eligible"]
    assert dropped["families"]["new"]["missing"]
    noisy = [replace(r, workflow_ms=103) if not r.profile and r.action == "kv" and r.state == "B"
             else r for r in rows]
    result = assess_crossover(noisy, families=["f"])
    assert not result["families"]["f"]["checks"]["orthogonal"]
    assert not assess_crossover(rows, families=["f"], gate=Gate(minimum_net_ms=10))["eligible"]


def test_h2d_and_token_parity_are_independent_requirements():
    rows = list(cells())
    bad = [replace(x, h2d_bytes=0) if x.profile and x.state == "B" else x for x in rows]
    assert not assess_crossover(bad, families=["f"])["families"]["f"]["checks"]["mechanism"]
    rows[0] = replace(rows[0], cohort_digest="wrong")
    assert not assess_crossover(rows, families=["f"])["families"]["f"]["checks"]["valid"]


def test_d_requires_confirmed_admissible_speedup_with_negative_net():
    assert short_window_gate({"kv": ActionEvidence(.1, (.2,), True)}, required_gain=.05)["eligible"]
    assert not short_window_gate({"kv": ActionEvidence(.1, (.2,), False)}, required_gain=.05)["eligible"]
    assert not short_window_gate({"kv": ActionEvidence(.1, (.01,), True)}, required_gain=.05)["eligible"]


def test_semantic_projection_has_no_recorded_model_tokens():
    trace = (
        TokenStage("first", input_ids=(999,), output_ids=(888,)),
        TokenStage("tool", ("first",), tool_wait_s=.5, tool_kind="lookup", declared_result_size="16"),
        TokenStage("resume", ("tool",), input_ids=(999,), output_ids=(888,)),
    )
    facts, edges = dag_inputs(trace, completed=("first",))
    assert facts["ready_stages"] == 1 and facts["next_declared_wait_s"] == .5
    assert facts["declared_future_result_size"] == 16
    assert edges[1]["parents"] == [0] and "999" not in str(edges)


def test_unqualified_case_never_invokes_policy():
    class Case:
        family = "f"

    out = asyncio.run(run_case(Case(), gate_receipt={"family": "f", "split": "holdout", "eligible": False},
                               planner=None, rule_factory=None, bandit_factory=None))
    assert summarize([out])["scheduled"] == 1
    assert summarize([out])["evaluated"] == 0


def test_study_tracks_pre_feedback_and_uses_all_baseline_comparisons():
    class Case:
        family = "f"

        async def prior(self, policy, **kwargs):
            return {"net_gain": 3}

        async def track1(self, policy, **kwargs):
            return {"net_gain_delta": 2, "action_flip": True}

        async def track2(self, policy, *, show_semantics):
            choice = await policy(None)
            return {"net_gain": choice.estimated_value + show_semantics}

    async def policy(_):
        return Decision("action", KEEP, 0)

    out = asyncio.run(run_case(Case(), gate_receipt={"family": "f", "split": "holdout", "eligible": True},
                               planner=policy, rule_factory=lambda _: policy, bandit_factory=lambda _: policy))
    report = summarize([out])
    assert report["round0_net"] == 3 and report["post_feedback_net"] == 2
    assert report["track2_net"] == dict(llm_metrics=0, llm_dag=1, rule=1, bandit=1,
                                        rule_metrics=0, bandit_metrics=0)


def test_http_planner_keeps_cost_receipt_on_out_of_menu_output(monkeypatch):
    import pytest

    pytest.importorskip("httpx")
    from routeinfra.research import serving_planner
    from routeinfra.research.serving_stage2 import View

    class Client:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url, *, json):
            assert json["max_tokens"] == 32
            return serving_planner.httpx.Response(200, request=serving_planner.httpx.Request("POST", url), json={
                "usage": {"prompt_tokens": 100, "completion_tokens": 32},
                "choices": [{"finish_reason": "stop", "message": {"content":
                    '{"kind":"action","key":"unknown","estimate":1,"hypothesis":"queue","falsifier":"kv"}'}}],
            })

    monkeypatch.setattr(serving_planner.httpx, "AsyncClient", Client)
    planner = serving_planner.ServingPlanner("http://localhost/v1/chat/completions", "test",
                                             max_tokens=32, seed=0, timeout_s=1)
    view = View("f", (), {}, {}, frozenset({"kv"}), {}, 1)
    with pytest.raises(ValueError, match="planner call failed"):
        asyncio.run(planner(view))
    assert planner.calls == [{"input_tokens": 100, "output_tokens": 32, "error": "ValueError"}]
