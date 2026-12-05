import pytest

from routeinfra.research.serving_forks import ActionEvidence, decision_efficiency


def test_oracle_pays_physical_transition_and_rejects_inadmissible_action():
    menu = {"good": ActionEvidence(10, (2,), True),
            "unsafe": ActionEvidence(100, (), False)}
    assert decision_efficiency(menu, "good", (2,)) == {
        "net_gain": 6, "oracle_net_gain": 8, "oracle_action": "good", "regret": 2, "nde": .75}
    assert decision_efficiency(menu, "unsafe", (1,))["nde"] == -.125
    with pytest.raises(ValueError):
        decision_efficiency(menu, "unknown", ())


def test_no_opportunity_stays_in_absolute_metrics():
    result = decision_efficiency({"lose": ActionEvidence(10, (12,), True)}, None, (1,))
    assert result == {"net_gain": -1, "oracle_net_gain": 0, "oracle_action": None,
                      "regret": 1, "nde": None}
