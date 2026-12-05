import asyncio
from contextlib import asynccontextmanager

import pytest

from routeinfra.research.serving_forks import Fork, Parent, Probe
from routeinfra.research.serving_probe_policy import Decision, KEEP, ProbeOption
from routeinfra.research.serving_stage2 import (
    PROBE_1, PROBE_2, MemoryBound, SameParentForkHarness, View, confirmation_evidence,
)
from routeinfra.research.serving_stage2_baselines import BanditRow, RuleTree, StateAwareLinUCB, StateEncoder


PARENT = Parent("config", "trace", "warmup", "state")
FITS = MemoryBound(10, 2, 2, 16, 2, (1, 17))
OVER = MemoryBound(9, 2, 2, 16, 2, (1, 17))


def harness(*, mismatch=False, mask_second=False):
    opened = []

    @asynccontextmanager
    async def factory(parent):
        assert parent == PARENT
        opened.append(len(opened) + 1)
        yield Fork(str(opened[-1]), Parent("", "", "", "") if mismatch else parent, None)

    async def measure(_):
        return {"queue": .9, "kv": .1}

    evidence = confirmation_evidence(((20, 13), (18, 15)), correctness_pass=True,
                                     slo_pass=True, memory_pass=True, off_path_costs=(2,))
    invalid = confirmation_evidence(((10, 1),), correctness_pass=False, slo_pass=True, memory_pass=True)
    h = SameParentForkHarness(
        factory, PARENT, family="held-out", context=(1,), probe_0={"remaining_workflows": 4},
        probes=(Probe(PROBE_1, .1, 1, measure), Probe(PROBE_2, .1, 2, measure)),
        memory={"prefill": FITS, "kv": FITS, "big": OVER},
        confirmation={"prefill": evidence, "kv": invalid, "big": evidence},
        wall_budget_s=1, decision_cap_s=.1, utility_per_decision_second=0,
        probe_memory={PROBE_2: OVER} if mask_second else None,
    )
    return h, opened


def test_track1_only_reveal_changes_and_uses_single_fork():
    h, opened = harness()
    seen = []

    async def choose(view):
        assert view.allowed == {"prefill", "kv"}
        assert not view.probes
        seen.append(view)
        return Decision("action", "prefill" if view.observations[PROBE_1] else KEEP, 0)

    result = asyncio.run(h.track1(choose, informed_first=False))
    assert opened == [1]
    assert seen[0].remaining_s == seen[1].remaining_s
    assert seen[0].baseline == seen[1].baseline
    assert seen[0].observations == {PROBE_1: None}
    assert result["action_flip"]
    assert result["arms"]["blind"]["net_gain"] == -1
    assert result["arms"]["informed"]["nde"] == 7 / 8
    assert result["net_gain_delta"] == 8


def test_track2_rejected_switch_pays_for_both_probes_on_distinct_forks():
    h, opened = harness()

    async def choose(view):
        assert "big" not in view.allowed
        return (Decision("probe", next(iter(view.probes)), 1) if view.probes else
                Decision("action", "kv", 2))

    result = asyncio.run(h.track2(choose))
    assert opened == [1, 2]
    assert result["accepted_action"] == KEEP
    assert result["net_gain"] == -3
    assert len(result["decisions"]) == 3
    assert result["memory_masked_actions"] == ["big"]


def test_wrong_parent_masked_probe_and_failed_purchase_are_audited():
    h, opened = harness(mismatch=True, mask_second=True)

    async def choose(view):
        assert PROBE_2 not in view.probes
        return (Decision("probe", PROBE_1, 1) if not view.observations else
                Decision("action", KEEP, 0))

    result = asyncio.run(h.track2(choose))
    assert opened == [1]
    assert result["probe_price"] == 1
    assert "parent mismatch" in result["probes"][0]["error"]
    assert result["memory_masked_probes"] == [PROBE_2]


def test_rule_tree_distinguishes_buy_use_feedback_and_do_not_pay():
    h, opened = harness()
    rule = RuleTree((("prefill", "queue", 3, 2), ("kv", "kv", 3, 2)), (5, 2))
    result = asyncio.run(h.track2(rule))
    assert result["choice"] == "prefill"
    assert opened == [1]
    stop = asyncio.run(rule(View("d", (), {"remaining_workflows": 0, "queue": .9}, {},
                                 frozenset({"prefill", "kv"}), {PROBE_1: ProbeOption(1, .1)}, 1)))
    assert stop.key == KEEP


def test_linucb_state_dependence_live_price_and_no_family_leak():
    encoder = StateEncoder((), ((PROBE_1, "queue"),))

    def view(signal, price=1, family="test"):
        return View(family, (signal,), {}, {PROBE_1: {"queue": signal}},
                    frozenset({"prefill", "rare"}), {PROBE_2: ProbeOption(price, .1)}, .5)

    rows = [BanditRow(family, kind, key, encoder(view(signal)), reward)
            for family in ("a", "b", "c")
            for signal in (0, 1)
            for kind, key, reward in (("action", "prefill", 10 * signal - 5), ("probe", PROBE_2, 2))]
    rows.append(BanditRow("a", "action", "rare", encoder(view(1)), 100))
    model = StateAwareLinUCB(tuple(rows), encoder, alpha=0, ridge=.01)
    assert asyncio.run(model(view(1))).key == "prefill"
    assert asyncio.run(model(view(0))).key == PROBE_2
    assert asyncio.run(model(view(0, 3))).key == KEEP
    with pytest.raises(ValueError, match="calibration"):
        asyncio.run(model(view(1, family="a")))


def test_confirmation_rejects_incomplete_inputs_and_counts_off_path_only():
    with pytest.raises(ValueError):
        confirmation_evidence((), correctness_pass=True, slo_pass=True, memory_pass=True)
    assert FITS.required_bytes() == 10
    evidence = confirmation_evidence(((10, 9),), correctness_pass=True, slo_pass=True,
                                     memory_pass=True, off_path_costs=(3,))
    assert evidence.service_delta == 1
    assert evidence.transition_costs == (3,)
