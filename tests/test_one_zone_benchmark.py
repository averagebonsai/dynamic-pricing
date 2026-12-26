import json

import numpy as np
import pandas as pd

from dynamic_pricing.benchmark import run_one_zone_benchmark


def test_one_zone_payoffs_and_decision_trace(tmp_path):
    results = run_one_zone_benchmark(tmp_path, episodes=2, steps=3)
    monopoly = results["monopoly"]
    duopoly = results["duopoly"]
    assert len(monopoly) == 5
    assert len(duopoly) == 25
    nash = duopoly[duopoly["is_nash"]]
    assert len(nash) == 1
    assert monopoly.loc[monopoly["is_joint_optimum"], "firm_1_multiplier"].item() == 2.5
    assert nash["firm_1_multiplier"].item() == nash["firm_2_multiplier"].item() == 1.0
    joint_optimum = duopoly.loc[duopoly["is_joint_optimum"]]
    assert joint_optimum["firm_1_multiplier"].item() == joint_optimum["firm_2_multiplier"].item() == 2.5
    assert sorted(monopoly["firm_1_multiplier"].tolist()) == [0.5, 1.0, 1.5, 2.0, 2.5]
    assert (duopoly.loc[duopoly["firm_1_multiplier"] == 0.5, "firm_1_expected_profit"] == 0).all()
    np.testing.assert_allclose(
        duopoly["firm_1_expected_cost"], 5.0 * duopoly["firm_1_expected_rides"],
    )

    trace = pd.read_csv(tmp_path / "duopoly_decisions.csv")
    assert len(trace) == 12
    np.testing.assert_allclose(trace.operating_cost, trace.rides_served * 5.0)
    np.testing.assert_allclose(trace.profit, trace.gross_revenue - trace.operating_cost)
    np.testing.assert_allclose(trace.baseline_fare_total, trace.rides_served * 10)
    np.testing.assert_allclose(trace.offered_margin_multiple, trace.chosen_multiplier - 0.5)
    for row in trace.itertuples():
        probabilities = json.loads(row.selection_probabilities)
        np.testing.assert_allclose(sum(probabilities), 1.0)
        np.testing.assert_allclose(
            row.selected_weight_increment,
            0.1 * min(row.scaled_reward / probabilities[row.action_index], 50),
        )
