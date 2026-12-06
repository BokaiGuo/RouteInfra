import asyncio
import hashlib
from contextlib import asynccontextmanager

import pytest

from routeinfra.evidence.experiment_index import validate_manifest
from routeinfra.research.decision_evolution import (
    HOLD, BeliefPlanner, Choice, Cost, Kind, Observation, Option, Outcome,
    Scenario, Snapshot, Utility, View, Workflow, counterfactual_matrix, triplet,
)


PROBE = Choice(Kind.SENSE, "queue")
CHANGE = Choice(Kind.ACT, "schedule")
PARENT = Snapshot("parent", "calibration", ())
PRICES = Utility(10, 1, 3, 5, 1, 0)


def test_triplet_separates_information_and_probe_disturbance():
    forks = []

    class Env:
        probed = False

        async def restore(self, snapshot):
            return snapshot

        async def observe(self, choice):
            assert not self.probed and choice == PROBE
            self.probed = True
            return Observation("queue", Cost(0.25, 0.25))

        async def rollout(self, choice):
            duration = (0.5 if choice == CHANGE else 2) + 0.25 * self.probed
            return Outcome((Workflow("session", duration, 3, True),))

    @asynccontextmanager
    async def factory():
        env = Env()
        forks.append(env)
        yield env

    def policy(view):
        assert all(o.choice != PROBE for o in view.menu)
        return CHANGE if dict(view.observed).get(PROBE) == "queue" else HOLD

    result = asyncio.run(triplet(
        factory, PARENT, policy, (Option(PROBE, Cost(0.25)), Option(CHANGE, Cost(0))),
        utility=PRICES, wall_s=1, probe=PROBE, order=("blind", "no_probe", "informed"),
    ))
    assert len(forks) == 3
    assert (result["information"], result["probe_path"], result["end_to_end"]) == (1.5, -0.5, 1)
    assert result["action_flip"] and result["probe_path_same_action"]


def test_belief_planner_pays_only_for_useful_information():
    planner = BeliefPlanner((
        Scenario("queue", 1, ((PROBE, "queue"),), ((CHANGE, 2),)),
        Scenario("other", 1, ((PROBE, "other"),), ((CHANGE, -3),)),
    ), PRICES)
    actions = (Option(CHANGE, Cost(0)),)
    assert planner(View((), (), 2, actions + (Option(PROBE, Cost(1, 0.5)),))) == PROBE
    assert planner(View((), (), 2, actions + (Option(PROBE, Cost(1, 1.5)),))) == HOLD
    assert planner(View((), ((PROBE, "queue"),), 2, actions)) == CHANGE
    assert planner(View((), ((PROBE, "unseen"),), 2, actions)) == HOLD


def test_counterfactual_keeps_failure_and_refuses_incomplete_cohort():
    keep = (PARENT, HOLD, Outcome((Workflow("session", 1, 2, True),)))
    failed = (PARENT, CHANGE, Outcome((Workflow("session", 0.1, 2, False),)))
    result = counterfactual_matrix((keep, failed), (HOLD, CHANGE), utility=PRICES)
    cell = result[PARENT.digest]["cells"][CHANGE]
    assert cell["failures"] == cell["misses"] == 1
    assert cell["regret"] == pytest.approx(17.1)
    assert cell["nde"] is None
    with pytest.raises(ValueError, match="incomplete"):
        counterfactual_matrix((keep,), (HOLD, CHANGE), utility=PRICES)
    with pytest.raises(ValueError, match="cohort"):
        counterfactual_matrix((keep, (PARENT, CHANGE, Outcome((Workflow("other", 1, 2, True),)))),
                              (HOLD, CHANGE), utility=PRICES)


def test_manifest_detects_tampering_and_escape(tmp_path):
    files = {}
    for key in ("config", "raw"):
        path = tmp_path / key
        path.write_bytes(key.encode())
        files[key] = {"path": key, "sha256": hashlib.sha256(key.encode()).hexdigest()}
    data = dict(version=1, scope="measured", experiment="id", runtime="v1", model="m@1",
                device="device", workload="w", commit="d" * 40, files=files)
    assert validate_manifest(tmp_path, data)["scope"] == "measured"
    (tmp_path / "raw").write_text("changed")
    with pytest.raises(ValueError, match="digest mismatch"):
        validate_manifest(tmp_path, data)
    files["raw"]["path"] = "../raw"
    with pytest.raises(ValueError, match="under evidence root"):
        validate_manifest(tmp_path, data)
